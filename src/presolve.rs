//! cpo3's Ax+s=b convention at the standalone presolve boundary.
use crate::{
    Cone, Point, Problem,
    cone::{CompositeCone, CompositeConeError},
};
use ::presolve as native;
use std::time::Duration;

pub(crate) enum PresolveOutcome {
    Reduced(Box<Presolved>),
    Solved(Vec<f64>, Vec<f64>),
    Unchanged,
    PrimalInfeasible(Vec<f64>),
    DualInfeasible(Vec<f64>),
}
pub(crate) struct Presolved {
    problem: Problem,
    postsolve: native::postsolve::Postsolve,
    map: native::problem::ConicMap,
    original_rows: usize,
    original_columns: usize,
}
/// Reusable native mapping and postsolve buffers for iteration recovery.
pub(crate) struct RecoveryWorkspace {
    dual: native::postsolve::PrimalCertificate,
    work: native::postsolve::Workspace,
    conic_slack: Vec<f64>,
    y: Vec<f64>,
}

impl RecoveryWorkspace {
    pub(crate) fn into_recovered_xy(self) -> (Vec<f64>, Vec<f64>) {
        (self.work.into_recovered_x(), self.y)
    }
}

impl From<&Problem> for native::Problem {
    fn from(p: &Problem) -> Self {
        let (rows, cones) = domains(p.b(), p.cones());
        native::Problem {
            p: p.p().cloned().map(crate::CscMatrix::into_native),
            c: p.c().to_vec(),
            c0: 0.0,
            a: p.a().clone().into_native(),
            rows,
            variable_bounds: vec![],
            cones,
        }
    }
}
pub(crate) fn domains(
    b: &[f64],
    input_cones: &[Cone],
) -> (Vec<native::problem::Constraint>, Vec<native::problem::Cone>) {
    let mut rows = Vec::with_capacity(b.len());
    let mut cones = Vec::new();
    let mut offset = 0;
    for cone in input_cones {
        let n = cone.vector_dim();
        let rhs = &b[offset..offset + n];
        offset += n;
        let block_cone = match *cone {
            Cone::Zero(_) => {
                rows.extend(rhs.iter().map(|&b| {
                    native::problem::Constraint::Linear(native::problem::Bounds::fixed(b))
                }));
                continue;
            }
            Cone::Nonnegative(_) => {
                rows.extend(rhs.iter().map(|&b| {
                    native::problem::Constraint::Linear(native::problem::Bounds {
                        lower: f64::NEG_INFINITY,
                        upper: b,
                    })
                }));
                continue;
            }
            Cone::SecondOrder(n) => native::problem::Cone::SecondOrder(n),
            Cone::RotatedSecondOrder(n) => native::problem::Cone::RotatedSecondOrder(n),
            Cone::PositiveSemidefinite(order) => {
                native::problem::Cone::PositiveSemidefinite { order }
            }
        };
        let block = cones.len();
        cones.push(block_cone);
        rows.extend(
            rhs.iter()
                .map(|&rhs| native::problem::Constraint::Cone { rhs, block }),
        );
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
        match cone {
            Cone::Zero(_) | Cone::Nonnegative(_) => {
                out.extend(y.by_ref().take(n).map(|v| -v));
            }
            Cone::SecondOrder(_) | Cone::RotatedSecondOrder(_) | Cone::PositiveSemidefinite(_) => {
                out.extend(w.by_ref().take(n).copied())
            }
        }
    }
    out
}
pub(crate) fn presolve(
    original: &Problem,
    time_limit: Option<Duration>,
) -> Result<PresolveOutcome, native::InitError> {
    let linear = original.p().is_none();
    // Global reduction searches must amortize their setup and matrix scans.
    // Keep small models on the existing inexpensive presolve path.
    let extended_lp = linear && original.variable_count() >= 1_000;
    let polyhedral = original
        .cones()
        .iter()
        .all(|cone| matches!(cone, Cone::Zero(_) | Cone::Nonnegative(_)));
    let lorentz = !polyhedral
        && !original
            .cones()
            .iter()
            .any(|cone| matches!(cone, Cone::PositiveSemidefinite(_)));
    let mut settings = native::Settings {
        time_limit: time_limit
            .unwrap_or(Duration::from_secs(60))
            .min(Duration::from_secs(60)),
        rules: native::settings::Rules {
            sparsification: linear,
            implied_free_equalities: extended_lp,
            bound_shift: false,
            lp_folding: extended_lp,
            repeated_paths: polyhedral,
            covering_columns: polyhedral && extended_lp,
            soc_redundancy: lorentz,
            quadratic_residuals: lorentz,
            redundant_inequalities: lorentz,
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
    let result = native::Presolver::new(settings)?.presolve(original.into());
    Ok(match result.outcome {
        native::Outcome::Unchanged(_) => PresolveOutcome::Unchanged,
        native::Outcome::Solved(p) => {
            PresolveOutcome::Solved(p.x, original_dual(original, &p.y, &p.conic_dual))
        }
        native::Outcome::Infeasible(p) => {
            PresolveOutcome::PrimalInfeasible(original_dual(original, &p.y, &p.conic_dual))
        }
        native::Outcome::Unbounded(c) => PresolveOutcome::DualInfeasible(c.ray),
        native::Outcome::Reduced(r) => {
            let export = r.problem.into_conic();
            let p = export.problem;
            let cones = p
                .cones
                .into_iter()
                .map(|cone| match cone {
                    native::problem::Cone::Zero(n) => Cone::Zero(n),
                    native::problem::Cone::Nonnegative(n) => Cone::Nonnegative(n),
                    native::problem::Cone::SecondOrder(n) => Cone::SecondOrder(n),
                    native::problem::Cone::RotatedSecondOrder(n) => Cone::RotatedSecondOrder(n),
                    native::problem::Cone::PositiveSemidefinite { order } => {
                        Cone::PositiveSemidefinite(order)
                    }
                    _ => unreachable!("presolve introduced an unexpected cone type {cone:?}"),
                })
                .collect();
            let problem = Problem::from_validated(
                p.p.map(crate::CscMatrix::from_native),
                p.c,
                crate::CscMatrix::from_native(p.a),
                p.b,
                cones,
            );
            PresolveOutcome::Reduced(Box::new(Presolved {
                problem,
                map: export.map,
                postsolve: r.postsolve,
                original_rows: original.constraint_count(),
                original_columns: original.variable_count(),
            }))
        }
    })
}
impl Presolved {
    pub(crate) fn problem(&self) -> &Problem {
        &self.problem
    }
    pub(crate) fn rows_removed(&self) -> usize {
        self.original_rows
            .saturating_sub(self.problem.constraint_count())
    }
    pub(crate) fn columns_removed(&self) -> usize {
        self.original_columns
            .saturating_sub(self.problem.variable_count())
    }
    pub(crate) fn recovery_workspace(&self) -> RecoveryWorkspace {
        RecoveryWorkspace {
            dual: native::postsolve::PrimalCertificate {
                y: vec![0.0; self.map.linear_row_count()],
                z: vec![0.0; self.map.variable_count()],
                conic_dual: vec![0.0; self.map.conic_row_count()],
            },
            work: self.postsolve.workspace(),
            conic_slack: vec![0.0; self.postsolve.reduced_conic_dimension()],
            y: Vec::new(),
        }
    }

    pub(crate) fn expand_point(&self, x: &[f64], y: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut workspace = self.recovery_workspace();
        let (x, _) = self.expand_point_into(x, y, &mut workspace);
        let x = x.to_vec();
        (x, workspace.y)
    }

    pub(crate) fn expand_point_into<'a>(
        &'a self,
        x: &[f64],
        y: &[f64],
        workspace: &'a mut RecoveryWorkspace,
    ) -> (&'a [f64], &'a [f64]) {
        let RecoveryWorkspace {
            dual,
            work,
            conic_slack,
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
                conic_slack,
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
    pub(crate) fn expand_s_from_ax(
        &self,
        original: &Problem,
        cone: &CompositeCone,
        s: &[f64],
        ax: &[f64],
    ) -> Result<Vec<f64>, CompositeConeError> {
        let mut full = Vec::new();
        self.expand_s_into(original, cone, s, ax, &mut full)?;
        Ok(full)
    }

    pub(crate) fn expand_s_into(
        &self,
        original: &Problem,
        cone: &CompositeCone,
        s: &[f64],
        ax: &[f64],
        full: &mut Vec<f64>,
    ) -> Result<(), CompositeConeError> {
        let surviving = self.postsolve.surviving_conic_coordinates();
        if surviving.is_empty() {
            return cone.reconstruct_slack(original.b(), ax, full);
        }

        // Restore surviving coordinates before projecting. Together with b - Ax
        // on removed rows, they can lie outside the cone by the primal residual.
        full.clear();
        full.extend(original.b().iter().zip(ax).map(|(b, ax)| b - ax));
        let conic_start = self.map.conic_offset();
        for &(original, reduced) in surviving {
            full[self.postsolve.original_conic_rows()[original]] = s[conic_start + reduced];
        }
        cone.project_primal(full)
    }
    pub(crate) fn reduce_warm_start(
        &self,
        cone: &CompositeCone,
        warm: &Point,
    ) -> Result<Point, CompositeConeError> {
        let y: Vec<_> = self
            .postsolve
            .original_linear_rows()
            .iter()
            .map(|&i| -warm.y[i])
            .collect();
        let z = vec![0.0; self.original_columns];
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
        let ax = crate::linear_algebra::matmul(self.problem.a(), &p.x);
        let mut s = Vec::new();
        cone.reconstruct_slack(self.problem.b(), &ax, &mut s)?;
        cone.project_dual(&mut y)?;
        Ok(Point { x: p.x, y, s })
    }
}

#[cfg(test)]
mod tests {
    use crate::{Cone, CscMatrix, Problem};

    #[test]
    fn recovery_restores_surviving_psd_slack_before_projection() {
        // Presolve removes the singleton equality and keeps the 3x3 PSD block.
        let a = CscMatrix::new(
            7,
            2,
            vec![0, 1, 4],
            vec![0, 1, 3, 6],
            vec![1., -1., -1., -1.],
        )
        .unwrap();
        let problem = Problem::new(
            None,
            vec![0., 1.],
            a,
            vec![1., 0., 1., 0., 2., 3., 0.],
            vec![Cone::Zero(1), Cone::PositiveSemidefinite(3)],
        )
        .unwrap();
        let super::PresolveOutcome::Reduced(reduced) = super::presolve(&problem, None).unwrap()
        else {
            panic!("expected a reduced SDP");
        };
        // Any premature projection of the discarded b - Ax entries would fail.
        let mut ax = [f64::NAN; 7];
        ax[0] = 0.;
        let cone = super::CompositeCone::new(&problem);
        let slack = reduced
            .expand_s_from_ax(&problem, &cone, &[-1., 0., 2., 0., 0., 3.], &ax)
            .unwrap();
        assert_eq!(slack, [0., 0., 0., 2., 0., 0., 3.]);
    }

    #[test]
    fn native_presolve_recovers_second_order_cone_coordinates() {
        let a = CscMatrix::new(3, 1, vec![0, 1], vec![0], vec![-1.0]).unwrap();
        let p = Problem::new(
            None,
            vec![1.0],
            a,
            vec![0., 1., 0.],
            vec![Cone::SecondOrder(3)],
        )
        .unwrap();
        let result = ::presolve::Presolver::default().presolve((&p).into());
        let ::presolve::Outcome::Solved(s) = result.outcome else {
            panic!("expected presolve solution")
        };
        assert!((s.x[0] - 1.0).abs() < 1e-7);
        assert_eq!(s.conic_dual.len(), 3);
        assert_eq!(s.conic_slack.len(), 3);
    }
}
