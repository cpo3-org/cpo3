//! Structural presolve. The map depends only on the matrices and cones.
//! Reapply it to new vectors without changing the reduced sparsity pattern.
mod structure;

use crate::{
    Cone, CscMatrix, Problem, Settings, SolverStatus, WarmStart,
    linear_algebra::{dot, norm},
    recovery::{Certificate, Measures},
    solution::Point,
};
use std::{ops::Range, time::Duration};

#[derive(Clone, Copy, Default)]
pub(crate) struct PresolveSummary {
    pub(crate) elapsed: Duration,
    pub(crate) rows_removed: usize,
    pub(crate) columns_removed: usize,
}

pub(crate) enum Outcome {
    Original,
    Reduced { problem: Problem, fixed: Point },
    Finished(SolverStatus, Point, Measures),
}

impl Outcome {
    pub(crate) fn apply(
        reduction: Option<&Reduction>,
        original: &Problem,
        settings: &Settings,
    ) -> Self {
        match reduction {
            Some(map) => map.apply(original, settings),
            None => Self::Original,
        }
    }
}

struct Pivot {
    row: usize,
    column: usize,
    value: f64,
}

enum Constant {
    Equality(usize),
    Bound(usize),
    Soc(Range<usize>),
}

/// Matrix-dependent plan. Applying new vectors never mutates the plan.
pub(crate) struct Reduction {
    p: Option<CscMatrix>,
    a: CscMatrix,
    cones: Vec<Cone>,
    rows: Vec<usize>,
    columns: Vec<usize>,
    pivots: Vec<Pivot>,
    constants: Vec<Constant>,
    independent: Vec<usize>,
}

impl Reduction {
    pub(crate) fn apply(&self, original: &Problem, settings: &Settings) -> Outcome {
        let mut fixed = Point {
            x: vec![0.0; original.variable_count()],
            y: vec![0.0; original.constraint_count()],
            s: original.b().to_vec(),
        };
        let Point { x, y, s } = &mut fixed;
        for &Pivot { row, column, value } in &self.pivots {
            x[column] = s[row] / value;
            for (i, a) in original.a().column(column) {
                s[i] -= a * x[column];
            }
            s[row] = 0.0;
        }
        if !x.iter().chain(s.iter()).all(|v| v.is_finite()) {
            return Outcome::Original;
        }

        // A constant block is either feasible with zero dual, or gives
        // a separating vector in the dual cone.
        for constant in &self.constants {
            match constant {
                Constant::Equality(i) if s[*i] != 0.0 => y[*i] = -s[*i].signum(),
                Constant::Bound(i) if s[*i] < 0.0 => y[*i] = 1.0,
                Constant::Soc(range) => {
                    let i = range.start;
                    let tail = i + 1..range.end;
                    let length = norm(&s[tail.clone()]);
                    if s[i] >= length {
                        continue;
                    }
                    y[i] = 1.0;
                    if length > 0.0 {
                        for k in tail {
                            y[k] = -s[k] / length;
                        }
                    }
                }
                _ => continue,
            }
            return self.infeasible(original, settings, fixed.y);
        }

        // Fixing variables shifts the remaining linear cost by P_RF x_F.
        let shifted;
        let c = if !self.pivots.is_empty()
            && self.pivots.len() < x.len()
            && let Some(mut px) = original.p_mul_opt(x)
        {
            for (v, &cost) in px.iter_mut().zip(original.c()) {
                *v += cost;
                if !v.is_finite() {
                    return Outcome::Original;
                }
            }
            shifted = px;
            &shifted
        } else {
            original.c()
        };
        for &j in &self.independent {
            match solve_scalar(original, j, c[j], &mut fixed) {
                Scalar::Solved => (),
                Scalar::Infeasible => return self.infeasible(original, settings, fixed.y),
                Scalar::Unbounded => {
                    let mut ray = vec![0.0; original.variable_count()];
                    ray[j] = -c[j].signum();
                    return Self::certificate(original, Certificate::dual(original, settings, ray));
                }
                Scalar::Overflow => return Outcome::Original,
            }
        }

        if self.columns.is_empty() {
            let measures = Measures::new(original, &mut fixed, Some(self));
            return if measures.is_solved(settings) {
                Outcome::Finished(SolverStatus::Solved, fixed, measures)
            } else {
                Outcome::Original
            };
        }
        let problem = Problem::from_validated(
            self.p.clone(),
            gather(c, &self.columns),
            self.a.clone(),
            gather(&fixed.s, &self.rows),
            self.cones.clone(),
        );
        Outcome::Reduced { problem, fixed }
    }

    fn infeasible(&self, original: &Problem, settings: &Settings, mut y: Vec<f64>) -> Outcome {
        self.restore_dual(original, &mut y, None);
        let slope = -dot(original.b(), &y);
        // Cancellation in b'y can turn redundant equations into an apparent
        // contradiction. Leave it to the solver if the sign is uncertain.
        let magnitude: f64 = original
            .b()
            .iter()
            .zip(&y)
            .map(|(b, v)| (b * v).abs())
            .sum();
        if !slope.is_finite() || slope <= f64::EPSILON.sqrt() * magnitude {
            return Outcome::Original;
        }
        Self::certificate(original, Certificate::primal(original, settings, y))
    }

    fn certificate(original: &Problem, certificate: Option<Certificate>) -> Outcome {
        let Some(certificate) = certificate else {
            return Outcome::Original;
        };
        let (status, point) = certificate.into_point(original);
        Outcome::Finished(status, point, Measures::nan())
    }

    pub(crate) fn reduce_warm_start(&self, warm: &WarmStart) -> WarmStart {
        WarmStart {
            x: gather(&warm.x, &self.columns),
            y: gather(&warm.y, &self.rows),
            s: gather(&warm.s, &self.rows),
        }
    }

    pub(crate) fn expand_point(&self, reduced: &Point, full: &mut Point) {
        scatter(&reduced.x, &self.columns, &mut full.x);
        scatter(&reduced.y, &self.rows, &mut full.y);
        scatter(&reduced.s, &self.rows, &mut full.s);
    }

    /// Back-substitute stationarity through the singleton equations in reverse.
    /// A primal infeasibility certificate has zero objective gradient.
    pub(crate) fn restore_dual(&self, original: &Problem, y: &mut [f64], px: Option<&[f64]>) {
        for &Pivot { row, column, value } in self.pivots.iter().rev() {
            let mut residual = px.map_or(0.0, |px| px[column] + original.c()[column]);
            for (i, a) in original.a().column(column) {
                if i != row {
                    residual += a * y[i];
                }
            }
            y[row] = -residual / value;
        }
    }

    pub(crate) fn expand_certificate(&self, original: &Problem, reduced: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; original.constraint_count()];
        scatter(reduced, &self.rows, &mut y);
        self.restore_dual(original, &mut y, None);
        y
    }

    pub(crate) fn expand_slack_ray(&self, original: &Problem, reduced: &[f64]) -> Vec<f64> {
        let mut s = vec![0.0; original.constraint_count()];
        scatter(reduced, &self.rows, &mut s);
        s
    }

    pub(crate) fn expand_ray(&self, original: &Problem, reduced: &[f64]) -> Vec<f64> {
        let mut x = vec![0.0; original.variable_count()];
        scatter(reduced, &self.columns, &mut x);
        x
    }
}

enum Scalar {
    Solved,
    Infeasible,
    Unbounded,
    Overflow,
}

/// Minimize a separable quadratic or linear objective over its own interval.
fn solve_scalar(original: &Problem, j: usize, c: f64, point: &mut Point) -> Scalar {
    let Point { x, y, s } = point;
    let mut lower = f64::NEG_INFINITY;
    let mut upper = f64::INFINITY;
    let mut lo = None;
    let mut hi = None;
    for (i, a) in original.a().column(j) {
        let bound = s[i] / a;
        if !bound.is_finite() {
            return Scalar::Overflow;
        }
        if a < 0.0 && bound > lower {
            lower = bound;
            lo = Some((i, a));
        } else if a > 0.0 && bound < upper {
            upper = bound;
            hi = Some((i, a));
        }
    }
    if lower > upper {
        y.fill(0.0);
        for (i, a) in [lo.unwrap(), hi.unwrap()] {
            y[i] = 1.0 / a.abs();
        }
        return Scalar::Infeasible;
    }

    let p = original.p().and_then(|p| p.get(j, j)).unwrap_or(0.0);
    let target = if p > 0.0 {
        -c / p
    } else if c == 0.0 {
        0.0
    } else if c > 0.0 {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    };
    x[j] = target.clamp(lower, upper);
    if !x[j].is_finite() {
        return if p == 0.0 {
            Scalar::Unbounded
        } else {
            Scalar::Overflow
        };
    }
    for (i, a) in original.a().column(j) {
        let slack = s[i] - a * x[j];
        if !slack.is_finite() {
            return Scalar::Overflow;
        }
        s[i] = slack.max(0.0);
    }
    let active = if target < lower {
        lo
    } else if target > upper {
        hi
    } else {
        None
    };
    if let Some((i, a)) = active {
        s[i] = 0.0;
        y[i] = (-(p * x[j] + c) / a).max(0.0);
        if !y[i].is_finite() {
            return Scalar::Overflow;
        }
    }
    Scalar::Solved
}

fn gather(values: &[f64], indices: &[usize]) -> Vec<f64> {
    indices.iter().map(|&i| values[i]).collect()
}

fn scatter(values: &[f64], indices: &[usize], out: &mut [f64]) {
    for (&i, &v) in indices.iter().zip(values) {
        out[i] = v;
    }
}
