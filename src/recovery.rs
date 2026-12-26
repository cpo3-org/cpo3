//! Recover unscaled points and evaluate stopping measures and infeasibility rays.

use crate::{
    Point, Problem, Settings, SolverStatus,
    central_path::state::State,
    chordal::Decomposition,
    cone::{CompositeCone, CompositeConeError},
    linear_algebra::{
        dot, matmul_into, matrix_products_into, matrix_transpose_mul, matrix_transpose_mul_into,
        norm, symmetric_mul_into,
    },
    presolve::{self, Presolved},
    ruiz::EquilibratedProblem,
};

// CPO3's floor when recovering homogeneous iterates and measuring rays.
const RECOVERY_EPS: f64 = 1e-15;

/// Three products already needed for original-coordinate stopping checks.
#[derive(Debug, Default)]
struct Products {
    ax: Vec<f64>,
    px: Vec<f64>,
    aty: Vec<f64>,
}

impl Products {
    fn update(&mut self, problem: &Problem, x: &[f64], y: &[f64]) {
        matrix_products_into(problem.a(), x, y, &mut self.ax, &mut self.aty);
        if let Some(p) = problem.p() {
            crate::linear_algebra::symmetric_mul_into(p, x, &mut self.px);
        } else {
            self.px.resize(problem.variable_count(), 0.0);
            self.px.fill(0.0);
        }
    }
}

/// Objective values and absolute residuals of `(x, y, s)` on `problem`.
#[derive(Debug)]
pub(crate) struct Measures {
    pub(crate) pobj: f64,
    pub(crate) dobj: f64,
    pub(crate) pres: f64,
    pub(crate) dres: f64,
    pub(crate) comp: f64,
    gap: f64,
    primal_scale: f64,
    dual_scale: f64,
    objective_scale: f64,
}

/// Norms of immutable data used in every stopping check.
#[derive(Clone, Copy)]
struct DataNorms {
    b: f64,
    c: f64,
}

impl DataNorms {
    fn new(problem: &Problem) -> Self {
        Self {
            b: infinity_norm(problem.b()),
            c: infinity_norm(problem.c()),
        }
    }
}

impl Measures {
    /// Evaluate a point using its already computed `Ax`.
    pub(crate) fn new(problem: &Problem, x: &[f64], y: &[f64], s: &[f64], ax: Vec<f64>) -> Self {
        let products = Products {
            ax,
            px: problem.p_mul(x),
            aty: matrix_transpose_mul(problem.a(), y),
        };
        Self::from_products(problem, x, y, s, &products, DataNorms::new(problem))
    }

    fn from_products(
        problem: &Problem,
        x: &[f64],
        y: &[f64],
        s: &[f64],
        products: &Products,
        norms: DataNorms,
    ) -> Self {
        let Products { ax, px, aty } = products;
        let (mut pres, mut ax_norm, mut s_norm) = (0.0_f64, 0.0_f64, 0.0_f64);
        for ((ax, s), b) in ax.iter().zip(s).zip(problem.b()) {
            let value = (ax + s - b).abs();
            pres = if pres.is_nan() || value.is_nan() {
                f64::NAN
            } else {
                pres.max(value)
            };
            ax_norm = ax_norm.max(ax.abs());
            s_norm = s_norm.max(s.abs());
        }
        let (mut dres, mut px_norm, mut aty_norm) = (0.0_f64, 0.0_f64, 0.0_f64);
        for ((px, aty), c) in px.iter().zip(aty).zip(problem.c()) {
            let value = (px + aty + c).abs();
            dres = if dres.is_nan() || value.is_nan() {
                f64::NAN
            } else {
                dres.max(value)
            };
            px_norm = px_norm.max(px.abs());
            aty_norm = aty_norm.max(aty.abs());
        }
        let quadratic = dot(x, px);
        let ctx = dot(problem.c(), x);
        let bty = dot(problem.b(), y);
        let pobj = 0.5 * quadratic + ctx;
        let dobj = -0.5 * quadratic - bty;
        Self {
            pobj,
            dobj,
            pres,
            dres,
            comp: dot(s, y).abs(),
            gap: (ctx + bty + quadratic).abs(),
            primal_scale: 1.0 + ax_norm.max(s_norm).max(norms.b),
            dual_scale: 1.0 + px_norm.max(aty_norm).max(norms.c),
            objective_scale: pobj.abs().min(dobj.abs()).max(1.0),
        }
    }

    pub(crate) fn nan() -> Self {
        Self {
            pobj: f64::NAN,
            dobj: f64::NAN,
            pres: f64::NAN,
            dres: f64::NAN,
            comp: f64::NAN,
            gap: f64::NAN,
            primal_scale: f64::NAN,
            dual_scale: f64::NAN,
            objective_scale: f64::NAN,
        }
    }

    // Equation-relative infinity-norm feasibility, with tol_feas used for both
    // the absolute and relative terms. Keep the absolute-or-relative gap test.
    fn score(&self, tol_feas: f64, gap_abs: f64, gap_rel: f64) -> f64 {
        let ratios = [
            self.pres / self.primal_scale / tol_feas,
            self.dres / self.dual_scale / tol_feas,
            (self.gap / gap_abs).min(self.gap / self.objective_scale / gap_rel),
        ];
        if ratios.iter().any(|ratio| !ratio.is_finite()) {
            return f64::INFINITY;
        }
        ratios.into_iter().fold(0.0, f64::max)
    }
}

/// Original-problem stopping measures and the homogeneous ratio for one iterate.
#[derive(Debug)]
pub(crate) struct ConvergenceMetrics {
    pub(crate) ktratio: f64,
    pub(crate) measures: Measures,
}

impl ConvergenceMetrics {
    /// The largest ratio of a stopping measure to its tolerance: below one is solved.
    pub(crate) fn stopping_score(&self, settings: &Settings) -> f64 {
        self.measures.score(
            settings.tol_feas,
            settings.tol_gap_abs,
            settings.tol_gap_rel,
        )
    }

    pub(crate) fn is_solved(&self, settings: &Settings) -> bool {
        self.stopping_score(settings) < 1.0
    }

    /// Preserve certificate-first precedence if approximate tests overlap.
    fn termination(
        &self,
        settings: &Settings,
        certificate: Option<Certificate>,
    ) -> Option<Termination> {
        certificate.map(Termination::Certificate).or_else(|| {
            self.is_solved(settings)
                .then_some(Termination::Point(SolverStatus::Solved))
        })
    }
}

/// An ordinary exit returns the current point or an identified certificate.
#[derive(Debug)]
pub(crate) enum Termination {
    Point(SolverStatus),
    Certificate(Certificate),
}

/// A ray that passed the corresponding infeasibility test.
#[derive(Debug)]
pub(crate) enum Certificate {
    Primal(Ray),
    Dual(Ray),
}

/// Homogeneous ray `(x, y, s)` in original units, with its objective slopes.
#[derive(Debug, Default)]
pub(crate) struct Ray {
    pub(crate) x: Vec<f64>,
    pub(crate) y: Vec<f64>,
    pub(crate) s: Vec<f64>,
    pub(crate) bty: f64,
    pub(crate) ctx: f64,
}

impl Ray {
    pub(crate) fn new(
        problem: &Problem,
        equilibrated: &EquilibratedProblem<'_>,
        x: &[f64],
        y: &[f64],
        s: &[f64],
    ) -> Self {
        let x = equilibrated.unscale_x(x);
        let y = equilibrated.unscale_y(y);
        let s = equilibrated.unscale_s(s);
        let bty = dot(problem.b(), &y);
        let ctx = dot(problem.c(), &x);
        Self { x, y, s, bty, ctx }
    }

    /// Lemma "tau_kappa_cond": a certificate once `kappa / tau` exceeds the
    /// gate and the ray's violations are negligible.
    pub(crate) fn into_certificate(
        self,
        problem: &Problem,
        settings: &Settings,
        ktratio: f64,
    ) -> Option<Certificate> {
        CertificateWorkspace {
            ray: self,
            ..Default::default()
        }
        .take_certificate(problem, settings, ktratio)
    }
}

/// Reuse candidate coordinates and matrix products until a certificate is accepted.
#[derive(Default)]
pub(crate) struct CertificateWorkspace {
    ray: Ray,
    products: Products,
}

impl CertificateWorkspace {
    /// Form and check the equality certificate candidate (r_x, -r_y, 0).
    pub(crate) fn certificate_from_residual(
        &mut self,
        problem: &Problem,
        equilibrated: &EquilibratedProblem<'_>,
        settings: &Settings,
        residual: &[f64],
    ) -> Option<Certificate> {
        let (rx, ry) = residual.split_at(problem.variable_count());
        equilibrated.unscale_x_into(rx, 1.0, &mut self.ray.x);
        equilibrated.unscale_y_into(ry, -1.0, &mut self.ray.y);
        self.ray.s.resize(problem.constraint_count(), 0.0);
        self.ray.s.fill(0.0);
        self.ray.bty = dot(problem.b(), &self.ray.y);
        self.ray.ctx = dot(problem.c(), &self.ray.x);
        // The residual supplies a candidate directly, without a homogeneous ratio gate.
        self.take_certificate(problem, settings, f64::INFINITY)
    }

    pub(crate) fn take_certificate(
        &mut self,
        problem: &Problem,
        settings: &Settings,
        ktratio: f64,
    ) -> Option<Certificate> {
        let ray = &self.ray;
        if ktratio <= settings.certificate_ktratio {
            return None;
        }
        if ray.bty < -settings.tol_infeas_abs {
            matrix_transpose_mul_into(problem.a(), &ray.y, &mut self.products.aty);
            let aty = &self.products.aty;
            let pinfeas = norm(aty) / ray.bty.abs().max(norm(&ray.y)).max(RECOVERY_EPS);
            if pinfeas < settings.tol_infeas_rel {
                return Some(Certificate::Primal(std::mem::take(&mut self.ray)));
            }
        }
        if ray.ctx < -settings.tol_infeas_abs {
            matmul_into(problem.a(), &ray.x, &mut self.products.ax);
            if let Some(p) = problem.p() {
                symmetric_mul_into(p, &ray.x, &mut self.products.px);
            } else {
                self.products.px.resize(problem.variable_count(), 0.0);
                self.products.px.fill(0.0);
            }
            let ax = &mut self.products.ax;
            let px = &self.products.px;
            let norm_x = norm(&ray.x);
            crate::linear_algebra::add_assign(ax, &ray.s);
            let violation = norm(ax);
            let dinfeas = (violation / ray.ctx.abs().max(norm_x + norm(&ray.s)).max(RECOVERY_EPS))
                .max(norm(px) / ray.ctx.abs().max(norm_x).max(RECOVERY_EPS));
            if dinfeas < settings.tol_infeas_rel {
                return Some(Certificate::Dual(std::mem::take(&mut self.ray)));
            }
        }
        None
    }
}

/// Fixed recovery context and reusable buffers for one solve.
pub(crate) struct Recovery<'a> {
    pub(crate) chordal: Option<&'a Decomposition>,
    problem: &'a Problem,
    equilibrated: &'a EquilibratedProblem<'a>,
    nu: usize,
    presolve: Option<PresolveRecovery<'a>>,
    products: Products,
    norms: DataNorms,
    point: Point,
    metrics: ConvergenceMetrics,
}

/// Original-data mapping and its buffers, present only after presolve reduction.
struct PresolveRecovery<'a> {
    problem: &'a Problem,
    presolved: &'a Presolved,
    cone: &'a CompositeCone,
    workspace: presolve::RecoveryWorkspace,
    slack: Vec<f64>,
}

impl<'a> Recovery<'a> {
    pub(crate) fn new(
        problem: &'a Problem,
        equilibrated: &'a EquilibratedProblem<'a>,
        cone: &CompositeCone,
        original: Option<(&'a Problem, &'a Presolved, &'a CompositeCone)>,
    ) -> Self {
        Self {
            problem,
            equilibrated,
            nu: cone.barrier_parameter(),
            chordal: None,
            presolve: original.map(|(problem, presolved, cone)| PresolveRecovery {
                problem,
                presolved,
                cone,
                workspace: presolved.recovery_workspace(),
                slack: Vec::new(),
            }),
            products: Products::default(),
            norms: DataNorms::new(original.map_or(problem, |(problem, _, _)| problem)),
            point: Point::default(),
            metrics: ConvergenceMetrics {
                ktratio: 0.0,
                measures: Measures::nan(),
            },
        }
    }

    pub(crate) fn update(
        &mut self,
        state: &State,
        sy: f64,
    ) -> Result<&ConvergenceMetrics, CompositeConeError> {
        self.update_coordinates(state.x(), state.y(), state.s(), state.tau(), sy)
    }

    /// Recover validated homogeneous coordinates without constructing an owned State.
    pub(crate) fn update_coordinates(
        &mut self,
        x: &[f64],
        y: &[f64],
        s: &[f64],
        tau: f64,
        sy: f64,
    ) -> Result<&ConvergenceMetrics, CompositeConeError> {
        let point = &mut self.point;
        // Keep the original denominator evaluation order.
        let ktratio = if self.nu == 0 {
            0.0
        } else {
            sy / (self.nu as f64 * tau * tau)
        };
        let inverse_tau = tau.max(RECOVERY_EPS).recip();
        self.equilibrated
            .unscale_x_into(x, inverse_tau, &mut point.x);
        self.equilibrated
            .unscale_y_into(y, inverse_tau, &mut point.y);
        self.equilibrated
            .unscale_s_into(s, inverse_tau, &mut point.s);

        if let Some(d) = self.chordal {
            d.recover(&mut point.x, &mut point.y, &mut point.s);
            // Presolve substitutions can use entries outside the extension.
            // Otherwise the stopping tests only need the specified entries.
            if self.presolve.is_some() {
                d.complete_dual(&mut point.y)?;
            }
        }
        let (problem, x, y, s) = match &mut self.presolve {
            Some(presolve) => {
                let (x, y) = presolve.presolved.expand_point_into(
                    &point.x,
                    &point.y,
                    &mut presolve.workspace,
                );
                self.products.update(presolve.problem, x, y);
                presolve.presolved.expand_s_into(
                    presolve.problem,
                    presolve.cone,
                    &point.s,
                    &self.products.ax,
                    &mut presolve.slack,
                )?;
                (presolve.problem, x, y, presolve.slack.as_slice())
            }
            None => {
                self.products.update(self.problem, &point.x, &point.y);
                (
                    self.problem,
                    point.x.as_slice(),
                    point.y.as_slice(),
                    point.s.as_slice(),
                )
            }
        };
        self.metrics = ConvergenceMetrics {
            measures: Measures::from_products(problem, x, y, s, &self.products, self.norms),
            ktratio,
        };
        Ok(&self.metrics)
    }

    pub(crate) fn termination_after_step(
        &self,
        state: &State,
        settings: &Settings,
    ) -> Result<Option<Termination>, CompositeConeError> {
        let ktratio = self.metrics.ktratio;
        let certificate = if ktratio > settings.certificate_ktratio {
            // Test rays in the same coordinates that presolve will receive.
            let mut ray = Ray::new(
                self.chordal.map_or(self.problem, |d| &d.problem),
                self.equilibrated,
                state.x(),
                state.y(),
                state.s(),
            );
            if let Some(d) = self.chordal {
                d.recover(&mut ray.x, &mut ray.y, &mut ray.s);
                d.complete_dual(&mut ray.y)?;
                ray.bty = dot(self.problem.b(), &ray.y);
                ray.ctx = dot(self.problem.c(), &ray.x);
            }
            ray.into_certificate(self.problem, settings, ktratio)
        } else {
            None
        };
        Ok(self.metrics.termination(settings, certificate))
    }

    pub(crate) fn presolve_mapping(&self) -> Option<(&Problem, &Presolved)> {
        self.presolve.as_ref().map(|p| (p.problem, p.presolved))
    }

    /// Return the original-coordinate point and the measures computed for it.
    pub(crate) fn into_point_and_measures(
        mut self,
    ) -> Result<(Point, Measures), CompositeConeError> {
        if let Some(presolve) = self.presolve {
            (self.point.x, self.point.y) = presolve.workspace.into_recovered_xy();
            self.point.s = presolve.slack;
        } else if let Some(d) = self.chordal {
            d.complete_dual(&mut self.point.y)?;
        }
        Ok((self.point, self.metrics.measures))
    }
}

fn infinity_norm(vector: &[f64]) -> f64 {
    faer::ColRef::from_slice(vector).norm_max()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear_algebra::matmul;
    use crate::ruiz::Equilibration;
    use crate::{Cone, CscMatrix, presolve::PresolveOutcome};

    fn lp(a: Vec<f64>, rows: usize, b: Vec<f64>, c: Vec<f64>) -> Problem {
        let columns = c.len();
        Problem::new(
            None,
            c,
            crate::linear_algebra::test_matrix(rows, columns, a).unwrap(),
            b,
            vec![Cone::Nonnegative(rows)],
        )
        .unwrap()
    }

    #[test]
    fn measures_use_infinity_norms_and_equation_scales() {
        let problem = Problem::new(
            Some(crate::linear_algebra::test_matrix(2, 2, vec![2.0, 0.0, 0.0, 4.0]).unwrap()),
            vec![-3.0, 2.0],
            crate::linear_algebra::test_matrix(2, 2, vec![1.0, 2.0, -3.0, 1.0]).unwrap(),
            vec![1.0, -2.0],
            vec![Cone::Nonnegative(2)],
        )
        .unwrap();
        let x = [1.0, 2.0];
        let ax = matmul(problem.a(), &x);
        let measures = Measures::new(&problem, &x, &[3.0, 4.0], &[5.0, 6.0], ax);
        assert_eq!(measures.pres, 9.0);
        assert_eq!(measures.dres, 20.0);
        assert_eq!(measures.primal_scale, 7.0);
        assert_eq!(measures.dual_scale, 11.0);
        assert_eq!(measures.pobj, 10.0);
        assert_eq!(measures.dobj, -4.0);
        assert_eq!(measures.gap, 14.0);
        assert_eq!(measures.objective_scale, 4.0);
        assert_eq!(measures.comp, 39.0);
    }

    #[test]
    fn large_nullspace_iterates_do_not_relax_stationarity() {
        let problem = lp(vec![1.0, -1.0], 2, vec![0.0, 0.0], vec![1e-4]);
        let small = Measures::new(
            &problem,
            &[0.0],
            &[1.0, 1.0],
            &[0.0, 0.0],
            matmul(problem.a(), &[0.0]),
        );
        let large = Measures::new(
            &problem,
            &[0.0],
            &[1e10, 1e10],
            &[0.0, 0.0],
            matmul(problem.a(), &[0.0]),
        );
        assert_eq!(small.dres, large.dres);
        assert_eq!(small.dual_scale, large.dual_scale);
        assert!(large.score(1e-8, 1e-8, 1e-8) > 1.0);
        let invalid = Measures::new(
            &problem,
            &[0.0],
            &[f64::NAN, 1.0],
            &[0.0, 0.0],
            matmul(problem.a(), &[0.0]),
        );
        assert_eq!(invalid.score(1e-8, 1e-8, 1e-8), f64::INFINITY);
    }

    #[test]
    fn presolved_acceptance_uses_original_equation_scales() {
        // Eliminating x0 from x0 + 1e6*x1 = 0 changes the objective scale
        // from 1 to 1e6. A stationarity defect of 1e-4 must not be hidden by it.
        let problem = Problem::new(
            Some(
                crate::linear_algebra::test_matrix(
                    3,
                    3,
                    vec![0.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0, 1.0, 2.0],
                )
                .unwrap(),
            ),
            vec![1.0, 0.0, 0.0],
            crate::linear_algebra::test_matrix(
                4,
                3,
                vec![1.0, 1e6, 0.0, 0.0, 1.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0],
            )
            .unwrap(),
            vec![0.0, 1.0, 0.0, 0.0],
            vec![Cone::Zero(1), Cone::Nonnegative(3)],
        )
        .unwrap();
        let PresolveOutcome::Reduced(presolved) = presolve::presolve(&problem, None).unwrap()
        else {
            panic!("expected singleton substitution");
        };
        assert_eq!(presolved.problem().variable_count(), 2);
        let cone = CompositeCone::new(presolved.problem());
        let Point { x, y, s } = presolved
            .reduce_warm_start(
                &cone,
                &Point {
                    x: vec![-1e6, 1.0, 0.0],
                    y: vec![-1.0, 1e6 - 2.0 + 1e-4, 0.0, 1e6 - 1.0 + 1e-4],
                    s: vec![0.0, 0.0, 1.0, 0.0],
                },
            )
            .unwrap();
        let settings = Settings {
            ruiz_iters: 0,
            ..Settings::default()
        };
        let scaling = Equilibration::default();
        let equilibrated = scaling.view(presolved.problem());
        let state = State::new(x, s, y, 1.0).unwrap();
        let sy = dot(state.s(), state.y());
        let mut reduced = Recovery::new(presolved.problem(), &equilibrated, &cone, None);
        assert!(reduced.update(&state, sy).unwrap().is_solved(&settings));

        let original_cone = CompositeCone::new(&problem);
        let mut recovery = Recovery::new(
            presolved.problem(),
            &equilibrated,
            &cone,
            Some((&problem, &presolved, &original_cone)),
        );
        for _ in 0..2 {
            let metrics = recovery.update(&state, sy).unwrap();
            assert!(!metrics.is_solved(&settings));
            assert!(metrics.measures.dres / metrics.measures.dual_scale > 1e-6);
        }
        let (point, _) = recovery.into_point_and_measures().unwrap();
        let (x, y) = presolved.expand_point(state.x(), state.y());
        let ax = matmul(problem.a(), &x);
        let s = presolved
            .expand_s_from_ax(&problem, &original_cone, state.s(), &ax)
            .unwrap();
        assert_eq!((point.x, point.y, point.s), (x, y, s));
    }

    #[test]
    fn cpo3_stopping_uses_gap_or_relative_gap_and_strict_feasibility() {
        let settings = Settings::default();
        let mut metrics = ConvergenceMetrics {
            ktratio: 0.0,
            measures: Measures {
                pobj: 1.0,
                dobj: 1.0,
                pres: 0.0,
                dres: 0.0,
                comp: 1e6,
                gap: 0.5e-8,
                primal_scale: 1.0,
                dual_scale: 1.0,
                objective_scale: 1.0,
            },
        };
        assert!(metrics.is_solved(&settings)); // No separate complementarity test.
        metrics.measures.gap = 2e-8;
        metrics.measures.comp = 0.0;
        assert!(!metrics.is_solved(&settings));
        metrics.measures.objective_scale = 4.0;
        assert!(metrics.is_solved(&settings)); // Relative gap alone passes.
        metrics.measures.pres = settings.tol_feas;
        assert!(!metrics.is_solved(&settings)); // Strict inequality.
        metrics.measures.primal_scale = 2.0;
        assert!(metrics.is_solved(&settings));
        metrics.ktratio = f64::INFINITY;
        assert!(metrics.is_solved(&settings)); // No solved-status homogeneous gate.
        let ray = Ray {
            x: vec![],
            y: vec![],
            s: vec![],
            bty: -1.0,
            ctx: 0.0,
        };
        assert!(matches!(
            metrics.termination(&settings, Some(Certificate::Primal(ray))),
            Some(Termination::Certificate(Certificate::Primal(_)))
        ));
        assert!(matches!(
            metrics.termination(&settings, None),
            Some(Termination::Point(SolverStatus::Solved))
        ));
        metrics.ktratio = 0.0;
        metrics.measures.dres = f64::NAN;
        assert!(!metrics.is_solved(&settings));
    }

    #[test]
    fn certificate_workspace_overwrites_rejected_candidates_and_transfers_accepted_ray() {
        let problem = Problem::new(
            None,
            vec![-2.0],
            CscMatrix::zeros(1, 1).unwrap(),
            vec![2.0],
            vec![Cone::Zero(1)],
        )
        .unwrap();
        for ruiz_iters in [0, 5] {
            let settings = Settings {
                ruiz_iters,
                ..Settings::default()
            };
            let scaling =
                Equilibration::new(&problem, &CompositeCone::new(&problem), &settings).unwrap();
            let equilibrated = scaling.view(&problem);
            let mut workspace = CertificateWorkspace::default();
            for residual in [[-1.0, -2.0], [-3.0, -1.0]] {
                assert!(
                    workspace
                        .certificate_from_residual(&problem, &equilibrated, &settings, &residual)
                        .is_none()
                );
            }
            let Some(Certificate::Primal(primal)) = workspace.certificate_from_residual(
                &problem,
                &equilibrated,
                &settings,
                &[0.0, 1.0],
            ) else {
                panic!("expected a primal certificate");
            };
            let Some(Certificate::Dual(dual)) = workspace.certificate_from_residual(
                &problem,
                &equilibrated,
                &settings,
                &[1.0, 0.0],
            ) else {
                panic!("expected a dual certificate");
            };
            assert!(
                workspace
                    .certificate_from_residual(&problem, &equilibrated, &settings, &[-2.0, -3.0])
                    .is_none()
            );
            assert_eq!(primal.y, equilibrated.unscale_y(&[-1.0]));
            assert_eq!(dual.x, equilibrated.unscale_x(&[1.0]));
            assert_eq!(primal.s, [0.0]);
            assert_eq!(dual.s, [0.0]);
            assert_eq!(primal.bty, 2.0 * primal.y[0]);
            assert_eq!(dual.ctx, -2.0 * dual.x[0]);
        }
    }

    #[test]
    fn cpo3_dual_certificate_uses_supplied_slack_and_sum_of_norms() {
        let problem = lp(vec![-1.0], 1, vec![0.0], vec![-1.0]);
        let scaling = Equilibration::default();
        let equilibrated = scaling.view(&problem);
        let settings = Settings::default();
        let ray = Ray::new(&problem, &equilibrated, &[1.0], &[0.0], &[2.0]);
        assert!(
            ray.into_certificate(&problem, &settings, f64::INFINITY)
                .is_none()
        );
        let ray = Ray::new(&problem, &equilibrated, &[1.0], &[0.0], &[2.0]);
        assert!(matches!(
            ray.into_certificate(
                &problem,
                &Settings {
                    tol_infeas_rel: 0.34,
                    ..settings.clone()
                },
                f64::INFINITY
            ),
            Some(Certificate::Dual(_))
        ));
        let ray = Ray::new(&problem, &equilibrated, &[1.0], &[0.0], &[1.0]);
        assert!(
            ray.into_certificate(&problem, &settings, settings.certificate_ktratio)
                .is_none()
        );
        let ray = Ray::new(&problem, &equilibrated, &[1.0], &[0.0], &[1.0]);
        let Some(Certificate::Dual(ray)) = ray.into_certificate(&problem, &settings, f64::INFINITY)
        else {
            panic!("expected a dual infeasibility certificate");
        };
        assert_eq!(ray.s, vec![1.0]);
    }

    #[test]
    fn recovery_uses_the_tracked_slack() {
        let problem = Problem::new(
            Some(CscMatrix::identity(1).unwrap()),
            vec![0.0],
            CscMatrix::identity(1).unwrap(),
            vec![1.0],
            vec![Cone::Nonnegative(1)],
        )
        .unwrap();
        let scaling = Equilibration::default();
        let equilibrated = scaling.view(&problem);
        let state = State::new(vec![0.25], vec![0.5], vec![1.0], 1.0).unwrap();

        let cone = CompositeCone::new(&problem);
        let mut recovery = Recovery::new(&problem, &equilibrated, &cone, None);
        let metrics = recovery.update(&state, dot(state.s(), state.y())).unwrap();
        // The equality-derived slack would be b - A x = 0.75.
        assert_eq!(metrics.measures.pres, 0.25);
        let (point, _) = recovery.into_point_and_measures().unwrap();
        assert_eq!(point.s, [0.5]);
    }
}
