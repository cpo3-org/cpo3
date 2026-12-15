//! cpo3's Ax+s=b convention at the standalone presolve boundary.
use crate::{
    Cone, CscMatrix, Problem, Settings, SolveError, SolverStatus, WarmStart,
    cone::{CompositeCone, ConeSide, PresolveForm},
    linear_algebra::matmul,
    recovery::{Certificate, Measures},
    solution::Point,
};
use ::presolve as native;
use std::time::Duration;

pub(crate) enum PresolveOutcome {
    Unchanged,
    Reduced(Box<Presolved>),
    Finished(SolverStatus, Point, Measures),
}

/// Presolve statistics shared by progress reporting and the final solution.
#[derive(Clone, Copy, Default)]
pub(crate) struct PresolveSummary {
    pub(crate) elapsed: Duration,
    pub(crate) rows_removed: usize,
    pub(crate) columns_removed: usize,
}

impl PresolveOutcome {
    fn solved(
        original: &Problem,
        settings: &Settings,
        x: Vec<f64>,
        mut y: Vec<f64>,
    ) -> Result<Self, SolveError> {
        let cone = CompositeCone::new(original)?;
        let ax = matmul(original.a(), &x);
        let mut s = Vec::new();
        cone.reconstruct_slack(original.b(), &ax, &mut s);
        cone.project(&mut y, ConeSide::Dual);
        let measures = Measures::new(original, &x, &y, &s, ax);
        // Presolve may have used a looser tolerance than the requested solve.
        if measures.is_solved(settings) {
            Ok(Self::Finished(
                SolverStatus::Solved,
                Point { x, y, s },
                measures,
            ))
        } else {
            Ok(Self::Unchanged)
        }
    }

    fn certificate(original: &Problem, certificate: Option<Certificate>) -> Self {
        let Some(certificate) = certificate else {
            return Self::Unchanged;
        };
        let (status, point) = certificate.into_point(original);
        Self::Finished(status, point, Measures::nan())
    }

    pub(crate) fn summary(&self, original: &Problem, elapsed: Duration) -> PresolveSummary {
        let (rows, columns) = match self {
            Self::Unchanged => original.dims(),
            Self::Reduced(reduced) => reduced.problem.dims(),
            Self::Finished(..) => (0, 0),
        };
        PresolveSummary {
            elapsed,
            rows_removed: original.constraint_count().saturating_sub(rows),
            columns_removed: original.variable_count().saturating_sub(columns),
        }
    }
}

pub(crate) struct Presolved {
    problem: Problem,
    postsolve: native::postsolve::Postsolve,
    map: native::problem::ConicMap,
}

/// Reusable native mapping and postsolve buffers for iteration recovery.
pub(crate) struct RecoveryWorkspace {
    dual: native::postsolve::PrimalCertificate,
    work: native::postsolve::Workspace,
    y: Vec<f64>,
}

impl RecoveryWorkspace {
    pub(crate) fn into_recovered_xy(self) -> (Vec<f64>, Vec<f64>) {
        (self.work.into_recovered_x(), self.y)
    }
}

fn export_matrix(matrix: &CscMatrix) -> native::matrix::CscMatrix {
    native::matrix::CscMatrix::from_parts(
        matrix.rows(),
        matrix.columns(),
        matrix.column_pointers().to_vec(),
        matrix.row_indices().to_vec(),
        matrix.values().to_vec(),
    )
}

fn import_matrix(matrix: native::matrix::CscMatrix) -> CscMatrix {
    let (rows, columns) = (matrix.rows(), matrix.columns());
    let (pointers, indices, values) = matrix.into_parts();
    CscMatrix::from_parts(rows, columns, pointers, indices, values)
}

impl From<&Problem> for native::Problem {
    fn from(p: &Problem) -> Self {
        let (rows, cones) = domains(p.b(), p.cones());
        native::Problem {
            p: p.p().map(export_matrix),
            c: p.c().to_vec(),
            c0: 0.0,
            a: export_matrix(p.a()),
            rows,
            variable_bounds: vec![],
            cones,
        }
    }
}

fn domains(
    b: &[f64],
    input_cones: &[Cone],
) -> (Vec<native::problem::Constraint>, Vec<native::problem::Cone>) {
    let mut rows = Vec::with_capacity(b.len());
    let mut cones = Vec::new();
    let mut offset = 0;
    for cone in input_cones {
        let n = cone.vector_dim();
        match cone.presolve_form() {
            PresolveForm::Equality => {
                rows.extend(b[offset..offset + n].iter().map(|&b| {
                    native::problem::Constraint::Linear(native::problem::Bounds::fixed(b))
                }))
            }
            PresolveForm::UpperBound => rows.extend(b[offset..offset + n].iter().map(|&b| {
                native::problem::Constraint::Linear(native::problem::Bounds {
                    lower: f64::NEG_INFINITY,
                    upper: b,
                })
            })),
            PresolveForm::Conic(native_cone) => {
                let block = cones.len();
                cones.push(native_cone);
                rows.extend(
                    b[offset..offset + n]
                        .iter()
                        .map(|&rhs| native::problem::Constraint::Cone { rhs, block }),
                );
            }
        }
        offset += n;
    }
    (rows, cones)
}

fn restore_dual(linear: &[usize], conic: &[usize], y: &[f64], w: &[f64]) -> Vec<f64> {
    let mut out = Vec::new();
    restore_dual_into(
        linear,
        conic,
        y.iter().copied(),
        w.iter().copied(),
        &mut out,
    );
    out
}

fn restore_dual_into(
    linear: &[usize],
    conic: &[usize],
    y: impl IntoIterator<Item = f64>,
    w: impl IntoIterator<Item = f64>,
    out: &mut Vec<f64>,
) {
    out.resize(linear.len() + conic.len(), 0.0);
    out.fill(0.0);
    for (&i, v) in linear.iter().zip(y) {
        out[i] = -v;
    }
    for (&i, v) in conic.iter().zip(w) {
        out[i] = v;
    }
}

fn original_dual(original: &Problem, y: &[f64], w: &[f64]) -> Vec<f64> {
    let mut y = y.iter();
    let mut w = w.iter();
    let mut out = Vec::with_capacity(original.constraint_count());
    for cone in original.cones() {
        let n = cone.vector_dim();
        match cone.presolve_form() {
            PresolveForm::Equality | PresolveForm::UpperBound => {
                out.extend(y.by_ref().take(n).map(|v| -v));
            }
            PresolveForm::Conic(_) => out.extend(w.by_ref().take(n).copied()),
        }
    }
    out
}

fn native_settings(original: &Problem, time_limit: Option<Duration>) -> native::Settings {
    let linear = original.p().is_none();
    // Global reduction searches must amortize their setup and matrix scans.
    // Keep small models on the existing inexpensive presolve path.
    let extended_lp = linear && original.variable_count() >= 1_000;
    let mut settings = native::Settings {
        time_limit: time_limit
            .unwrap_or(Duration::from_secs(60))
            .min(Duration::from_secs(60)),
        rules: native::settings::Rules {
            sparsification: linear,
            implied_free_equalities: extended_lp,
            bound_shift: false,
            lp_folding: extended_lp,
            ..native::settings::Rules::default()
        },
        ..native::Settings::default()
    };
    if linear {
        // Broaden bounded-variable substitution without risking Hessian fill.
        // Keep the default largest pivot and single attempt to bound growth and work.
        settings.equalities.require_free_variable = false;
        settings.equalities.min_column_length = 1;
        settings.equalities.max_row_length = 16;
        settings.equalities.max_column_length = 16;
        settings.equalities.cost_aware = true;
        settings.sparsification.allow_auxiliary_variables = false;
    }
    settings
}

pub(crate) fn presolve(
    original: &Problem,
    settings: &Settings,
) -> Result<PresolveOutcome, SolveError> {
    let result = native::Presolver::new(native_settings(original, settings.time_limit))
        .map_err(|error| SolveError::Numerical(error.to_string()))?
        .presolve(original.into());

    match result.outcome {
        native::Outcome::Unchanged(_) => Ok(PresolveOutcome::Unchanged),
        native::Outcome::Solved(p) => {
            let y = original_dual(original, &p.y, &p.conic_dual);
            PresolveOutcome::solved(original, settings, p.x, y)
        }
        native::Outcome::Infeasible(p) => {
            let y = original_dual(original, &p.y, &p.conic_dual);
            let cone = CompositeCone::new(original)?;
            Ok(PresolveOutcome::certificate(
                original,
                Certificate::primal(original, &cone, settings, y),
            ))
        }
        native::Outcome::Unbounded(c) => {
            let cone = CompositeCone::new(original)?;
            Ok(PresolveOutcome::certificate(
                original,
                Certificate::dual(original, &cone, settings, c.ray),
            ))
        }
        native::Outcome::Reduced(r) => {
            let reduced = Presolved::from_native(*r)?;
            if reduced.problem().variable_count() == 0 {
                let y = vec![0.0; reduced.problem.constraint_count()];
                let (x, y) = reduced.expand_point(&[], &y, reduced.problem.b());
                PresolveOutcome::solved(original, settings, x, y)
            } else {
                Ok(PresolveOutcome::Reduced(Box::new(reduced)))
            }
        }
    }
}

impl Presolved {
    fn from_native(r: native::result::ReducedProblem) -> Result<Self, SolveError> {
        let export = r.problem.into_conic();
        let p = export.problem;
        let cones = p
            .cones
            .iter()
            .map(|&c| {
                Cone::from_presolve(c).ok_or_else(|| {
                    SolveError::Unimplemented(format!("presolve emitted unsupported cone {c:?}"))
                })
            })
            .collect::<Result<_, _>>()?;
        let problem =
            Problem::from_validated(p.p.map(import_matrix), p.c, import_matrix(p.a), p.b, cones);
        Ok(Self {
            problem,
            map: export.map,
            postsolve: r.postsolve,
        })
    }

    pub(crate) fn problem(&self) -> &Problem {
        &self.problem
    }

    pub(crate) fn recovery_workspace(&self) -> RecoveryWorkspace {
        RecoveryWorkspace {
            dual: native::postsolve::PrimalCertificate {
                y: vec![0.0; self.map.linear_row_count()],
                z: vec![0.0; self.map.variable_count()],
                conic_dual: vec![0.0; self.map.conic_row_count()],
            },
            work: self.postsolve.workspace(),
            y: Vec::new(),
        }
    }

    pub(crate) fn expand_point(&self, x: &[f64], y: &[f64], s: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut workspace = self.recovery_workspace();
        self.expand_point_into(x, y, s, &mut workspace);
        workspace.into_recovered_xy()
    }

    pub(crate) fn expand_point_into<'a>(
        &'a self,
        x: &[f64],
        y: &[f64],
        s: &[f64],
        workspace: &'a mut RecoveryWorkspace,
    ) -> (&'a [f64], &'a [f64]) {
        let RecoveryWorkspace {
            dual,
            work,
            y: full_y,
        } = workspace;
        self.map
            .dual_into(y, &mut dual.y, &mut dual.z, &mut dual.conic_dual);
        let point = self.postsolve.recover_borrowed(
            native::postsolve::SolutionRef {
                x,
                y: &dual.y,
                z: &dual.z,
                conic_dual: &dual.conic_dual,
                conic_slack: &s[self.map.conic_offset()..],
            },
            work,
        );
        restore_dual_into(
            self.postsolve.original_linear_rows(),
            self.postsolve.original_conic_rows(),
            point.y(),
            point.conic_dual(),
            full_y,
        );
        (point.x(), full_y)
    }

    pub(crate) fn expand_ray(&self, x: &[f64]) -> Vec<f64> {
        self.postsolve.recover_primal_ray(x)
    }

    pub(crate) fn expand_certificate(&self, y: &[f64]) -> Vec<f64> {
        let p = self
            .postsolve
            .recover_primal_certificate(self.map.dual(y).as_ref());
        restore_dual(
            self.postsolve.original_linear_rows(),
            self.postsolve.original_conic_rows(),
            &p.y,
            &p.conic_dual,
        )
    }

    pub(crate) fn expand_s_into(
        &self,
        original: &Problem,
        cone: &CompositeCone,
        s: &[f64],
        ax: &[f64],
        full: &mut Vec<f64>,
    ) {
        // Keep surviving conic slacks from the iterate. Reconstruct the rest
        // from b - Ax, then project each assembled block once.
        full.clear();
        full.extend(original.b().iter().zip(ax).map(|(b, ax)| b - ax));
        let conic_start = self.map.conic_offset();
        for &(original, reduced) in self.postsolve.surviving_conic_coordinates() {
            full[self.postsolve.original_conic_rows()[original]] = s[conic_start + reduced];
        }
        cone.project(full, ConeSide::Primal);
    }

    pub(crate) fn reduce_warm_start(&self, cone: &CompositeCone, warm: &WarmStart) -> WarmStart {
        let y: Vec<_> = self
            .postsolve
            .original_linear_rows()
            .iter()
            .map(|&i| -warm.y[i])
            .collect();
        let z = vec![0.0; warm.x.len()];
        let conic_dual: Vec<_> = self
            .postsolve
            .original_conic_rows()
            .iter()
            .map(|&i| warm.y[i])
            .collect();
        let conic_slack: Vec<_> = self
            .postsolve
            .original_conic_rows()
            .iter()
            .map(|&i| warm.s[i])
            .collect();
        let p = self
            .postsolve
            .reduce_warm_start(native::postsolve::SolutionRef {
                x: &warm.x,
                y: &y,
                z: &z,
                conic_dual: &conic_dual,
                conic_slack: &conic_slack,
            });
        let mut y = self.map.warm_dual(&p);
        let ax = matmul(self.problem.a(), &p.x);
        let mut s = Vec::new();
        cone.reconstruct_slack(self.problem.b(), &ax, &mut s);
        cone.project(&mut y, ConeSide::Dual);
        WarmStart { x: p.x, y, s }
    }
}

#[cfg(test)]
mod tests {
    use crate::{Cone, CscMatrix, Problem};

    #[test]
    fn native_presolve_converts_cpo3_cones_and_recovers_original_coordinates() {
        let cases = [
            (
                Cone::SecondOrder(3),
                vec![0],
                vec![-1.0],
                vec![0., 1., 0.],
                1.0,
            ),
            (
                Cone::PositiveSemidefinite(2),
                vec![0],
                vec![-1.0],
                vec![0., 0., 1.],
                0.0,
            ),
            (
                Cone::PositiveSemidefinite(2),
                vec![1],
                vec![-1.0],
                vec![0., 0., 0.],
                0.0,
            ),
        ];
        for (cone, rows, values, b, expected) in cases {
            let a = CscMatrix::new(3, 1, vec![0, values.len()], rows, values).unwrap();
            let p = Problem::new(None, vec![1.0], a, b, vec![cone]).unwrap();
            let result = ::presolve::Presolver::default().presolve((&p).into());
            let ::presolve::Outcome::Solved(s) = result.outcome else {
                panic!("expected presolve solution")
            };
            assert!((s.x[0] - expected).abs() < 1e-7);
            assert_eq!(s.conic_dual.len(), 3);
            assert_eq!(s.conic_slack.len(), 3);
        }
    }
}
