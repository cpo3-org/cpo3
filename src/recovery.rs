//! Recover unscaled points and evaluate stopping measures and infeasibility rays.

use crate::{
    Problem, Settings, SolverStatus,
    central_path::state::State,
    cone::{CompositeCone, ConeSide},
    linear_algebra::{
        dot, matmul_into, matrix_products_into, matrix_transpose_mul, matrix_transpose_mul_into,
        norm, symmetric_mul_into,
    },
    presolve::{self, Presolved},
    ruiz::EquilibratedProblem,
    solution::Point,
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
        if let Some(p) = problem.p() {
            symmetric_mul_into(p, x, &mut self.px);
        } else {
            self.px.resize(problem.variable_count(), 0.0);
            self.px.fill(0.0);
        }
        matrix_products_into(problem.a(), x, y, &mut self.ax, &mut self.aty);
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
    pub(crate) fn is_solved(&self, settings: &Settings) -> bool {
        self.score(
            settings.tol_feas,
            settings.tol_gap_abs,
            settings.tol_gap_rel,
        ) < 1.0
    }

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
        self.measures.is_solved(settings)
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

/// Validated, normalized rays in the original problem coordinates.
#[derive(Debug)]
pub(crate) enum Certificate {
    Primal(Vec<f64>),
    Dual { x: Vec<f64>, s: Vec<f64> },
}

impl Certificate {
    /// Validate the recovered multipliers against the original constraints.
    pub(crate) fn primal(
        problem: &Problem,
        cone: &CompositeCone,
        settings: &Settings,
        mut y: Vec<f64>,
    ) -> Option<Self> {
        cone.project(&mut y, ConeSide::Dual);
        CertificateWorkspace {
            y,
            ..Default::default()
        }
        .check_primal(problem, settings)
    }

    /// A recession direction has homogeneous slack, independent of b.
    pub(crate) fn dual(
        problem: &Problem,
        cone: &CompositeCone,
        settings: &Settings,
        x: Vec<f64>,
    ) -> Option<Self> {
        let mut s = crate::linear_algebra::matmul(problem.a(), &x);
        for v in &mut s {
            *v = -*v;
        }
        cone.project(&mut s, ConeSide::Primal);
        CertificateWorkspace {
            x,
            s,
            ..Default::default()
        }
        .check_dual(problem, settings)
    }

    pub(crate) fn into_point(self, problem: &Problem) -> (SolverStatus, Point) {
        match self {
            Self::Primal(y) => (
                SolverStatus::PrimalInfeasible,
                Point {
                    x: vec![f64::NAN; problem.variable_count()],
                    y,
                    s: vec![f64::NAN; problem.constraint_count()],
                },
            ),
            Self::Dual { x, s } => (
                SolverStatus::DualInfeasible,
                Point {
                    x,
                    y: vec![f64::NAN; problem.constraint_count()],
                    s,
                },
            ),
        }
    }
}

/// Scratch for equality residuals and homogeneous rays.
#[derive(Default)]
pub(crate) struct CertificateWorkspace<'a> {
    original: Option<(&'a Problem, &'a Presolved, &'a CompositeCone)>,
    x: Vec<f64>,
    y: Vec<f64>,
    s: Vec<f64>,
    products: Products,
}

impl CertificateWorkspace<'_> {
    pub(crate) fn certificate_from_residual(
        &mut self,
        problem: &Problem,
        equilibrated: &EquilibratedProblem<'_>,
        settings: &Settings,
        residual: &[f64],
    ) -> Option<Certificate> {
        let (rx, ry) = residual.split_at(problem.variable_count());
        equilibrated.unscale_x_into(rx, 1.0, &mut self.x);
        equilibrated.unscale_y_into(ry, -1.0, &mut self.y);
        self.s.resize(problem.constraint_count(), 0.0);
        self.s.fill(0.0);
        self.check(problem, settings)
    }

    fn check(&mut self, problem: &Problem, settings: &Settings) -> Option<Certificate> {
        let certificate = self
            .check_primal(problem, settings)
            .or_else(|| self.check_dual(problem, settings))?;
        let Some((original, reduced, cone)) = self.original else {
            return Some(certificate);
        };
        // Postsolve changes the coordinates and can amplify residuals.
        match certificate {
            Certificate::Primal(y) => {
                Certificate::primal(original, cone, settings, reduced.expand_certificate(&y))
            }
            Certificate::Dual { x, .. } => {
                Certificate::dual(original, cone, settings, reduced.expand_ray(&x))
            }
        }
    }

    fn check_primal(&mut self, problem: &Problem, settings: &Settings) -> Option<Certificate> {
        let slope = -dot(problem.b(), &self.y);
        if !slope.is_finite() || slope <= settings.tol_infeas_abs {
            return None;
        }
        let mut valid = |y: &[f64], slope: f64| {
            matrix_transpose_mul_into(problem.a(), y, &mut self.products.aty);
            let scale = slope.max(norm(y)).max(RECOVERY_EPS);
            scale.is_finite() && norm(&self.products.aty) / scale < settings.tol_infeas_rel
        };
        if !valid(&self.y, slope) {
            return None;
        }
        // Normalization can lose cancellation in A'y. Verify the returned ray too.
        if slope != 1.0 {
            for v in &mut self.y {
                *v /= slope;
            }
            if !valid(&self.y, 1.0)
                || (dot(problem.b(), &self.y) + 1.0).abs() > settings.tol_infeas_rel
            {
                return None;
            }
        }
        Some(Certificate::Primal(std::mem::take(&mut self.y)))
    }

    fn check_dual(&mut self, problem: &Problem, settings: &Settings) -> Option<Certificate> {
        let slope = -dot(problem.c(), &self.x);
        if !slope.is_finite() || slope <= settings.tol_infeas_abs {
            return None;
        }
        let mut valid = |x: &[f64], s: &[f64], slope: f64| {
            let norm_x = norm(x);
            let scale = slope.max(norm_x + norm(s)).max(RECOVERY_EPS);
            matmul_into(problem.a(), x, &mut self.products.ax);
            crate::linear_algebra::add_assign(&mut self.products.ax, s);
            let residual = norm(&self.products.ax) / scale;
            if !scale.is_finite() || !residual.is_finite() || residual >= settings.tol_infeas_rel {
                return false;
            }
            let Some(p) = problem.p() else { return true };
            symmetric_mul_into(p, x, &mut self.products.px);
            norm(&self.products.px) / slope.max(norm_x).max(RECOVERY_EPS) < settings.tol_infeas_rel
        };
        if !valid(&self.x, &self.s, slope) {
            return None;
        }
        if slope != 1.0 {
            for v in self.x.iter_mut().chain(&mut self.s) {
                *v /= slope;
            }
            if !valid(&self.x, &self.s, 1.0)
                || (dot(problem.c(), &self.x) + 1.0).abs() > settings.tol_infeas_rel
            {
                return None;
            }
        }
        Some(Certificate::Dual {
            x: std::mem::take(&mut self.x),
            s: std::mem::take(&mut self.s),
        })
    }
}

/// Fixed recovery context and reusable buffers for one solve.
pub(crate) struct Recovery<'a> {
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
pub(crate) struct PresolveRecovery<'a> {
    problem: &'a Problem,
    presolved: &'a Presolved,
    cone: &'a CompositeCone,
    workspace: presolve::RecoveryWorkspace,
    slack: Vec<f64>,
}

impl<'a> PresolveRecovery<'a> {
    pub(crate) fn new(
        problem: &'a Problem,
        presolved: &'a Presolved,
        cone: &'a CompositeCone,
    ) -> Self {
        Self {
            problem,
            presolved,
            cone,
            workspace: presolved.recovery_workspace(),
            slack: Vec::new(),
        }
    }
}

impl<'a> Recovery<'a> {
    pub(crate) fn new(
        problem: &'a Problem,
        equilibrated: &'a EquilibratedProblem<'a>,
        cone: &CompositeCone,
        presolve: Option<PresolveRecovery<'a>>,
    ) -> Self {
        Self {
            problem,
            equilibrated,
            nu: cone.barrier_parameter(),
            norms: DataNorms::new(presolve.as_ref().map_or(problem, |p| p.problem)),
            presolve,
            products: Products::default(),
            point: Point {
                x: Vec::new(),
                y: Vec::new(),
                s: Vec::new(),
            },
            metrics: ConvergenceMetrics {
                ktratio: 0.0,
                measures: Measures::nan(),
            },
        }
    }

    pub(crate) fn update(&mut self, state: &State, sy: f64) -> &ConvergenceMetrics {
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
    ) -> &ConvergenceMetrics {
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

        let (problem, x, y, s) = match &mut self.presolve {
            Some(presolve) => {
                let (x, y) = presolve.presolved.expand_point_into(
                    &point.x,
                    &point.y,
                    &point.s,
                    &mut presolve.workspace,
                );
                self.products.update(presolve.problem, x, y);
                presolve.presolved.expand_s_into(
                    presolve.problem,
                    presolve.cone,
                    &point.s,
                    &self.products.ax,
                    &mut presolve.slack,
                );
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
        &self.metrics
    }

    pub(crate) fn certificates(&self) -> CertificateWorkspace<'a> {
        CertificateWorkspace {
            original: self
                .presolve
                .as_ref()
                .map(|p| (p.problem, p.presolved, p.cone)),
            ..Default::default()
        }
    }

    pub(crate) fn termination_after_step(
        &self,
        state: &State,
        settings: &Settings,
    ) -> Option<Termination> {
        let certificate = if self.metrics.ktratio > settings.certificate_ktratio {
            CertificateWorkspace {
                x: self.equilibrated.unscale_x(state.x()),
                y: self.equilibrated.unscale_y(state.y()),
                s: self.equilibrated.unscale_s(state.s()),
                ..self.certificates()
            }
            .check(self.problem, settings)
        } else {
            None
        };
        self.metrics.termination(settings, certificate)
    }

    /// Return the point or certificate and its measures in original coordinates.
    pub(crate) fn finish(mut self, termination: Termination) -> (SolverStatus, Point, Measures) {
        match termination {
            Termination::Point(status) => {
                if let Some(presolve) = self.presolve {
                    (self.point.x, self.point.y) = presolve.workspace.into_recovered_xy();
                    self.point.s = presolve.slack;
                }
                (status, self.point, self.metrics.measures)
            }
            Termination::Certificate(certificate) => {
                let original = self.presolve.as_ref().map_or(self.problem, |p| p.problem);
                let (status, point) = certificate.into_point(original);
                (status, point, Measures::nan())
            }
        }
    }
}

fn infinity_norm(vector: &[f64]) -> f64 {
    faer::ColRef::from_slice(vector).norm_max()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cone, CscMatrix, WarmStart, linear_algebra::matmul, presolve::PresolveOutcome};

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
        let point = Point {
            x: vec![1.0, 2.0],
            y: vec![3.0, 4.0],
            s: vec![5.0, 6.0],
        };
        let measures = Measures::new(
            &problem,
            &point.x,
            &point.y,
            &point.s,
            matmul(problem.a(), &point.x),
        );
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
        let measures = |y| {
            let point = Point {
                x: vec![0.0],
                y,
                s: vec![0.0, 0.0],
            };
            Measures::new(
                &problem,
                &point.x,
                &point.y,
                &point.s,
                matmul(problem.a(), &point.x),
            )
        };
        let small = measures(vec![1.0, 1.0]);
        let large = measures(vec![1e10, 1e10]);
        assert_eq!(small.dres, large.dres);
        assert_eq!(small.dual_scale, large.dual_scale);
        assert!(large.score(1e-8, 1e-8, 1e-8) > 1.0);
        let invalid = measures(vec![f64::NAN, 1.0]);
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
        let PresolveOutcome::Reduced(presolved) =
            presolve::presolve(&problem, &Settings::default()).unwrap()
        else {
            panic!("expected singleton substitution");
        };
        assert_eq!(presolved.problem().variable_count(), 2);
        let cone = CompositeCone::new(presolved.problem()).unwrap();
        let WarmStart { x, y, s } = presolved.reduce_warm_start(
            &cone,
            &WarmStart {
                x: vec![-1e6, 1.0, 0.0],
                y: vec![-1.0, 1e6 - 2.0 + 1e-4, 0.0, 1e6 - 1.0 + 1e-4],
                s: vec![0.0, 0.0, 1.0, 0.0],
            },
        );
        let settings = Settings {
            ruiz_iters: 0,
            ..Settings::default()
        };
        let scaling =
            crate::ruiz::Equilibration::new(presolved.problem(), &cone, &settings).unwrap();
        let equilibrated = scaling.view(presolved.problem());
        let state = State::new(x, s, y, 1.0).unwrap();
        let sy = dot(state.s(), state.y());
        let mut reduced = Recovery::new(presolved.problem(), &equilibrated, &cone, None);
        assert!(reduced.update(&state, sy).is_solved(&settings));

        let original_cone = CompositeCone::new(&problem).unwrap();
        let mut recovery = Recovery::new(
            presolved.problem(),
            &equilibrated,
            &cone,
            Some(PresolveRecovery::new(&problem, &presolved, &original_cone)),
        );
        for _ in 0..2 {
            let metrics = recovery.update(&state, sy);
            assert!(!metrics.is_solved(&settings));
            assert!(metrics.measures.dres / metrics.measures.dual_scale > 1e-6);
        }
        let (_, point, _) = recovery.finish(Termination::Point(SolverStatus::Solved));
        let (x, y) = presolved.expand_point(state.x(), state.y(), state.s());
        let ax = matmul(problem.a(), &x);
        let mut s = Vec::new();
        presolved.expand_s_into(&problem, &original_cone, state.s(), &ax, &mut s);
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
        assert!(matches!(
            metrics.termination(&settings, Some(Certificate::Primal(vec![]))),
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
            let scaling = crate::ruiz::Equilibration::new(
                &problem,
                &crate::cone::CompositeCone::new(&problem).unwrap(),
                &settings,
            )
            .unwrap();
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
            let Some(Certificate::Dual { x, s }) = workspace.certificate_from_residual(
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
            assert_eq!(primal, [-0.5]);
            assert_eq!(x, [0.5]);
            assert_eq!(s, [0.0]);
        }
    }

    #[test]
    fn cpo3_dual_certificate_uses_supplied_slack_and_sum_of_norms() {
        let problem = lp(vec![-1.0], 1, vec![0.0], vec![-1.0]);
        let mut candidate = CertificateWorkspace {
            x: vec![1.0],
            y: vec![0.0],
            s: vec![2.0],
            ..Default::default()
        };
        assert!(candidate.check(&problem, &Settings::default()).is_none());
        let loose = Settings {
            tol_infeas_rel: 0.34,
            ..Settings::default()
        };
        let Some(Certificate::Dual { s, .. }) = candidate.check(&problem, &loose) else {
            panic!("expected a dual infeasibility certificate");
        };
        assert_eq!(s, vec![2.0]);
    }

    #[test]
    fn homogeneous_ray_requires_strict_ratio_gate() {
        let problem = lp(vec![-1.0], 1, vec![0.0], vec![-1.0]);
        let cone = CompositeCone::new(&problem).unwrap();
        let scaling = crate::ruiz::Equilibration::default();
        let equilibrated = scaling.view(&problem);
        let mut recovery = Recovery::new(&problem, &equilibrated, &cone, None);
        let settings = Settings::default();
        let state = State::new(vec![1.0], vec![1.0], vec![1.0], 1.0).unwrap();
        recovery.update(&state, settings.certificate_ktratio);
        assert!(recovery.termination_after_step(&state, &settings).is_none());
        recovery.update(&state, settings.certificate_ktratio + 1.0);
        assert!(matches!(
            recovery.termination_after_step(&state, &settings),
            Some(Termination::Certificate(Certificate::Dual { .. }))
        ));
    }

    #[test]
    fn reject_inaccurate_direct_certificate() {
        let p = Problem::new(
            None,
            vec![0.0],
            crate::linear_algebra::test_matrix(2, 1, vec![7e9, 17e9]).unwrap(),
            vec![0.0, -1.0],
            vec![Cone::Zero(1), Cone::Nonnegative(1)],
        )
        .unwrap();
        let y = vec![-17.0 / 7.0, 1.0];
        let mut candidate = CertificateWorkspace {
            y,
            ..Default::default()
        };
        assert!(candidate.check_primal(&p, &Settings::default()).is_none());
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
        let scaling = crate::ruiz::Equilibration::default();
        let equilibrated = scaling.view(&problem);
        let state = State::new(vec![0.25], vec![0.5], vec![1.0], 1.0).unwrap();

        let cone = CompositeCone::new(&problem).unwrap();
        let mut recovery = Recovery::new(&problem, &equilibrated, &cone, None);
        let metrics = recovery.update(&state, dot(state.s(), state.y()));
        // The equality-derived slack would be b - A x = 0.75.
        assert_eq!(metrics.measures.pres, 0.25);
        let (_, point, _) = recovery.finish(Termination::Point(SolverStatus::Solved));
        assert_eq!(point.s, [0.5]);
    }
}
