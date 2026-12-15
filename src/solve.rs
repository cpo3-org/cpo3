use std::time::Duration;
use std::time::Instant;

use thiserror::Error;

use crate::{
    Problem, Settings, Solution, SolutionInfo, SolverStatus,
    central_path::{
        init::{self, WarmStart},
        kkt_solver::KktCache,
        mehrotra::{self, MehrotraError, Step, StepParameters},
        state::{State, StateError},
    },
    cone::{CompositeCone, CompositeConeError},
    io::progress::{IterationRecord, ProgressReporter},
    linear_algebra::{dot, matrix_mul},
    linear_solvers::KktSettings,
    presolve::{self, PresolveOutcome, Presolved},
    recovery::{ConvergenceMetrics, Measures, Recovery, Termination},
    ruiz::EquilibratedProblem,
    solution::{Point, build_solution},
};

/// Exceptional failures that prevent a solution object from being returned.
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum SolveError {
    #[error("invalid solver setting: {0}")]
    InvalidSetting(&'static str),
    #[error("not implemented: {0}")]
    Unimplemented(String),
    #[error("numerical solver failure: {0}")]
    Numerical(String),
}

impl From<StateError> for SolveError {
    fn from(error: StateError) -> Self {
        Self::Numerical(error.to_string())
    }
}

impl From<CompositeConeError> for SolveError {
    fn from(error: CompositeConeError) -> Self {
        match error {
            CompositeConeError::UnsupportedCone { block, name } => {
                Self::Unimplemented(format!("{name} cone in block {block}"))
            }
            error => Self::Numerical(error.to_string()),
        }
    }
}

impl From<MehrotraError> for SolveError {
    fn from(error: MehrotraError) -> Self {
        Self::Numerical(error.to_string())
    }
}

/// Solve a validated conic quadratic problem.
pub fn solve(problem: &Problem, settings: &Settings) -> Result<Solution, SolveError> {
    solve_from(problem, settings, None)
}

/// Solve from an optional warm start in original units.
pub fn solve_from(
    problem: &Problem,
    settings: &Settings,
    warm_start: Option<&WarmStart>,
) -> Result<Solution, SolveError> {
    settings.validate()?;
    validate_warm_start(problem, warm_start)?;

    let log = ProgressReporter::new(settings.verbose);
    let started = Instant::now();
    let mut ctx = Context {
        problem,
        settings,
        started,
        presolve_time: Duration::ZERO,
    };
    if !settings.presolve {
        return ctx.solve_core(warm_start, None, None, log);
    }

    let presolve_outcome = presolve::presolve(problem, settings.time_limit)
        .map_err(|error| SolveError::Numerical(error.to_string()))?;
    ctx.presolve_time = started.elapsed();

    match presolve_outcome {
        PresolveOutcome::Solved(x, y) => ctx.on_solved(x, y, log),
        PresolveOutcome::PrimalInfeasible(y) => Ok(ctx.on_primal_infeasible(y, log)),
        PresolveOutcome::DualInfeasible(x) => Ok(ctx.on_dual_infeasible(x, log)),
        PresolveOutcome::Unchanged => ctx.on_unchanged(warm_start, log),
        PresolveOutcome::Reduced(r) => ctx.on_reduced(&r, warm_start, log),
    }
}

struct Context<'a> {
    problem: &'a Problem,
    settings: &'a Settings,
    started: Instant,
    presolve_time: Duration,
}

impl Context<'_> {
    fn on_solved(
        &self,
        x: Vec<f64>,
        y: Vec<f64>,
        log: ProgressReporter,
    ) -> Result<Solution, SolveError> {
        let ax = matrix_mul(self.problem.a(), &x);
        let mut s = Vec::new();
        let cone_layout = CompositeCone::new(self.problem)?;
        cone_layout.reconstruct_slack(self.problem.b(), &ax, &mut s);
        Ok(self.solution_from_presolve(SolverStatus::Solved, Point { x, y, s }, log))
    }

    fn on_primal_infeasible(&self, y: Vec<f64>, log: ProgressReporter) -> Solution {
        let cert = Point::primal_infeasibility_certificate(self.problem, y);
        self.solution_from_presolve(SolverStatus::PrimalInfeasible, cert, log)
    }

    fn on_dual_infeasible(&self, x: Vec<f64>, log: ProgressReporter) -> Solution {
        let cert = Point::dual_infeasibility_certificate(self.problem, x);
        self.solution_from_presolve(SolverStatus::DualInfeasible, cert, log)
    }

    fn on_unchanged(
        &self,
        warm_start: Option<&WarmStart>,
        log: ProgressReporter,
    ) -> Result<Solution, SolveError> {
        self.solve_core(warm_start, Some((0, 0)), None, log)
    }

    fn on_reduced(
        &self,
        presolved: &Presolved,
        warm_start: Option<&WarmStart>,
        log: ProgressReporter,
    ) -> Result<Solution, SolveError> {
        let cone_layout = CompositeCone::new(self.problem)?;
        if presolved.problem().variable_count() == 0 {
            let (x, y) = presolved.expand_point(&[], &[]);
            let ax = matrix_mul(self.problem.a(), &x);
            let s = presolved.expand_s_from_ax(self.problem, &cone_layout, &[], &ax);
            return Ok(self.solution_from_presolve(SolverStatus::Solved, Point { x, y, s }, log));
        }

        let reduced_ctx = Context {
            problem: presolved.problem(),
            ..*self
        };
        reduced_ctx.solve_core(
            warm_start,
            Some((presolved.rows_removed(), presolved.columns_removed())),
            Some((self.problem, presolved, &cone_layout)),
            log,
        )
    }

    /// Build the solution and report zero solver iterations when presolve determines the result.
    fn solution_from_presolve(
        &self,
        status: SolverStatus,
        point: Point,
        log: ProgressReporter,
    ) -> Solution {
        let measures = if status == SolverStatus::Solved {
            let ax = matrix_mul(self.problem.a(), &point.x);
            Measures::new(self.problem, &point.x, &point.y, &point.s, ax)
        } else {
            Measures::nan()
        };
        let info = SolutionInfo {
            solve_time: self.started.elapsed(),
            presolve_rows_removed: self.problem.constraint_count(),
            presolve_columns_removed: self.problem.variable_count(),
            ..SolutionInfo::new(self.settings, None, self.presolve_time)
        };
        let solution = Solution::new(status, point, measures, info);
        log.report_presolve_result(self.problem, self.settings, &solution);
        solution
    }
}

fn validate_warm_start(
    problem: &Problem,
    warm_start: Option<&WarmStart>,
) -> Result<(), SolveError> {
    if let Some(warm) = warm_start {
        if warm.x.len() != problem.variable_count()
            || warm.y.len() != problem.constraint_count()
            || warm.s.len() != problem.constraint_count()
        {
            return Err(SolveError::InvalidSetting(
                "warm start dimensions do not match the problem",
            ));
        }
        if !warm
            .x
            .iter()
            .chain(&warm.y)
            .chain(&warm.s)
            .all(|v| v.is_finite())
        {
            return Err(SolveError::InvalidSetting("warm start must be finite"));
        }
    }
    Ok(())
}

impl Context<'_> {
    /// Solve the context's problem as given, without presolve.
    fn solve_core(
        &self,
        warm_start: Option<&WarmStart>,
        presolve_summary: Option<(usize, usize)>,
        original: Option<(&Problem, &Presolved, &CompositeCone)>,
        log: ProgressReporter,
    ) -> Result<Solution, SolveError> {
        self.solve_core_with(
            warm_start,
            presolve_summary,
            original,
            log,
            mehrotra::predictor_corrector_step,
        )
    }

    /// `solve_core` with the interior-point step as a parameter, so that
    /// tests can make steps fail or lose accuracy.
    fn solve_core_with(
        &self,
        warm_start: Option<&WarmStart>,
        presolve_summary: Option<(usize, usize)>,
        original: Option<(&Problem, &Presolved, &CompositeCone)>,
        mut log: ProgressReporter,
        mut take_step: impl FnMut(
            &Problem,
            &CompositeCone,
            &State,
            &KktSettings,
            &Settings,
            &mut KktCache,
        ) -> Result<Step, MehrotraError>,
    ) -> Result<Solution, SolveError> {
        let problem = self.problem;
        let settings = self.settings;
        let started = self.started;

        let cone_layout = &CompositeCone::new(problem)?;
        let equilibrated = EquilibratedProblem::new(problem, cone_layout, settings)?;
        let mut recovery = Recovery::new(problem, &equilibrated, cone_layout, original);

        if cone_layout.barrier_parameter() == 0 {
            return self.solve_equality_only(
                &equilibrated,
                recovery,
                warm_start,
                presolve_summary,
                log,
            );
        }

        let reduced_warm_start = match (original, warm_start) {
            (Some((_, presolved, _)), Some(warm)) => {
                Some(presolved.reduce_warm_start(cone_layout, warm))
            }
            _ => None,
        };
        let warm_start = reduced_warm_start.as_ref().or(warm_start);

        let kkt_settings = KktSettings::from(settings);
        let mut kkt_cache = KktCache::new();
        let (mut state, init_report) = init::initial_state(
            cone_layout,
            &equilibrated,
            warm_start,
            settings,
            &kkt_settings,
            &mut kkt_cache,
        )?;
        let mut iteration = 0;
        let diagnostics = StepDiagnostics::new(cone_layout, &state, None);
        let metrics = recovery.update(&state, diagnostics.sy);
        let mut last_score = metrics.stopping_score(settings);
        let mut best = BestIterate::new(&state, diagnostics.sy, last_score);

        log.header(problem, settings, presolve_summary);
        log.iteration(metrics.iteration_record(iteration, started.elapsed(), diagnostics));

        let termination = if metrics.is_solved(settings) {
            Termination::Point(SolverStatus::Solved)
        } else {
            loop {
                if iteration == settings.max_iters {
                    break Termination::Point(SolverStatus::MaxIterations);
                }
                if time_limit_reached(started, settings.time_limit) {
                    break Termination::Point(SolverStatus::TimeLimit);
                }

                // Restore ||(x, y, tau)|| = sqrt(nu + 1) before evaluating
                // complementarity, scaling s by the same factor. A failed
                // normalization leaves the state unchanged.
                let step = state
                    .normalize_sphere(cone_layout)
                    .map_err(MehrotraError::from)
                    .and_then(|()| {
                        take_step(
                            equilibrated.problem(),
                            cone_layout,
                            &state,
                            &kkt_settings,
                            settings,
                            &mut kkt_cache,
                        )
                    });
                let step = match step {
                    Ok(step) => step,
                    Err(error) => {
                        let breakdown = error.is_breakdown();
                        let error = SolveError::from(error);
                        log.failure(iteration + 1, &error.to_string());
                        if breakdown {
                            break Termination::Point(SolverStatus::NumericalError);
                        }
                        return Err(error);
                    }
                };

                state = step.state;
                iteration += 1;

                let diagnostics = StepDiagnostics::new(cone_layout, &state, Some(step.parameters));
                let metrics = recovery.update(&state, diagnostics.sy);
                log.iteration(metrics.iteration_record(iteration, started.elapsed(), diagnostics));

                if let Some(termination) =
                    metrics.termination_after_step(problem, &equilibrated, &state, settings)
                {
                    break termination;
                }
                last_score = metrics.stopping_score(settings);
                best.consider(&state, diagnostics.sy, last_score, iteration);
            }
        };

        // Only a strictly better earlier iterate replaces the last one.
        if matches!(
            termination,
            Termination::Point(
                SolverStatus::MaxIterations
                    | SolverStatus::TimeLimit
                    | SolverStatus::NumericalError
            )
        ) && best.score < last_score
        {
            recovery.update(&best.state, best.sy);
            log.best_iterate(best.iteration);
        }

        let info = SolutionInfo {
            iters: iteration,
            linear_algebra: kkt_cache.stats(),
            ..SolutionInfo::new(settings, Some(init_report), self.presolve_time)
        };
        let solution = build_solution(termination, recovery, info, self.started);
        log.finish(&solution);
        Ok(solution)
    }

    fn solve_equality_only(
        &self,
        equilibrated: &EquilibratedProblem<'_>,
        mut recovery: Recovery<'_>,
        warm_start: Option<&WarmStart>,
        presolve_summary: Option<(usize, usize)>,
        mut log: ProgressReporter,
    ) -> Result<Solution, SolveError> {
        let settings = Settings {
            linear_solver: crate::LinearSolver::Faer,
            ..self.settings.clone()
        };
        log.header(self.problem, &settings, presolve_summary);
        let mut info = SolutionInfo::new(&settings, None, self.presolve_time);
        info.warm_start_used = warm_start.map(|_| false);
        let termination = crate::equality::solve(
            self.problem,
            equilibrated,
            &settings,
            &mut recovery,
            self.started,
            &mut info,
        )
        .inspect_err(|error| log.failure(info.iters, &error.to_string()))?;
        let solution = build_solution(termination, recovery, info, self.started);
        log.finish(&solution);
        Ok(solution)
    }
}

/// The iterate with the lowest stopping score so far.
///
/// Once the iterates reach the accuracy that the KKT solves allow, further
/// steps can make every measure worse, so a limit or a numerical breakdown
/// returns this iterate rather than the last one.
struct BestIterate {
    state: State,
    /// sᵀy of `state`, for recomputing its homogeneous ratio.
    sy: f64,
    score: f64,
    iteration: usize,
}

impl BestIterate {
    fn new(state: &State, sy: f64, score: f64) -> Self {
        Self {
            state: state.clone(),
            sy,
            score,
            iteration: 0,
        }
    }

    /// Keep `state` if its score is strictly lower; a tie keeps the earlier iterate.
    fn consider(&mut self, state: &State, sy: f64, score: f64, iteration: usize) {
        if score < self.score {
            self.state.assign_from(state);
            self.sy = sy;
            self.score = score;
            self.iteration = iteration;
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct StepDiagnostics {
    /// Keep the numerator to preserve recovery's division order.
    sy: f64,
    mu: f64,
    tau: f64,
    parameters: Option<StepParameters>,
}

impl StepDiagnostics {
    fn new(geometry: &CompositeCone, state: &State, parameters: Option<StepParameters>) -> Self {
        let nu = geometry.barrier_parameter();
        let sy = if nu == 0 {
            0.0
        } else {
            dot(state.s(), state.y())
        };
        Self {
            sy,
            mu: if nu == 0 { 0.0 } else { sy / nu as f64 },
            tau: state.tau(),
            parameters,
        }
    }
}

impl ConvergenceMetrics {
    fn iteration_record(
        &self,
        iteration: usize,
        elapsed: Duration,
        diagnostics: StepDiagnostics,
    ) -> IterationRecord {
        IterationRecord {
            iteration,
            elapsed,
            mu: diagnostics.mu,
            tau: diagnostics.tau,
            sigma: diagnostics.parameters.map(|p| p.sigma),
            alpha_aff: diagnostics.parameters.map(|p| p.alpha_affine),
            alpha: diagnostics.parameters.map(|p| p.alpha),
            pobj: self.measures.pobj,
            dobj: self.measures.dobj,
            pres: self.measures.pres,
            dres: self.measures.dres,
            comp: self.measures.comp,
        }
    }
}

pub(crate) fn time_limit_reached(started: Instant, time_limit: Option<Duration>) -> bool {
    time_limit.is_some_and(|limit| started.elapsed() >= limit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cone, CscMatrix};
    use approx::assert_relative_eq;

    #[test]
    fn the_core_keeps_time_already_spent_in_presolve() {
        let problem = lp(vec![1.0, -1.0], 2, vec![2.0, 0.0], vec![-1.0]);
        let settings = Settings {
            time_limit: Some(Duration::from_secs(1)),
            ..Settings::default()
        };
        let presolve_time = Duration::from_secs(2);
        let started = Instant::now() - presolve_time;
        let ctx = Context {
            problem: &problem,
            settings: &settings,
            started,
            presolve_time,
        };
        let reporter = ProgressReporter::new(settings.verbose);
        let result = ctx.solve_core(None, Some((0, 0)), None, reporter).unwrap();
        assert_eq!(result.status(), SolverStatus::TimeLimit);
        assert_eq!(result.info().iters, 0);
        assert_eq!(result.info().presolve_time, presolve_time);
        assert!(result.info().solve_time >= presolve_time);
    }

    /// min -sum(x) subject to ||x|| <= 1, with optimum x = 1 / sqrt(dim).
    fn ball(dim: usize) -> Problem {
        let rows = (1..=dim).collect();
        let columns = (0..dim).collect();
        Problem::new(
            None,
            vec![-1.0; dim],
            CscMatrix::from_triplets(dim + 1, dim, rows, columns, vec![-1.0; dim]).unwrap(),
            std::iter::once(1.0).chain(vec![0.0; dim]).collect(),
            vec![Cone::SecondOrder(dim + 1)],
        )
        .unwrap()
    }

    #[test]
    fn second_order_cones_solve_in_dense_and_expanded_layouts() {
        // Rotating the 2D ball preserves its optimum and gives the SOC four
        // affine entries, so it uses dense storage alongside the sparse cases.
        let rotated = Problem::new(
            None,
            vec![-1.0; 2],
            crate::linear_algebra::test_matrix(3, 2, vec![0.0, 0.0, -0.6, 0.8, -0.8, -0.6])
                .unwrap(),
            vec![1.0, 0.0, 0.0],
            vec![Cone::SecondOrder(3)],
        )
        .unwrap();
        for problem in [1, 2, 3, 5, 12].into_iter().map(ball).chain([rotated]) {
            let dim = problem.variable_count();
            for presolve in [false, true] {
                for cvxopt_init in [false, true] {
                    let settings = Settings {
                        presolve,
                        cvxopt_init,
                        ..Settings::default()
                    };
                    let solution = solve(&problem, &settings).unwrap();
                    assert_eq!(solution.status(), SolverStatus::Solved, "{dim}");
                    let root = (dim as f64).sqrt();
                    for x in solution.x() {
                        assert!((x - 1.0 / root).abs() < 1e-6, "{dim}: {:?}", solution.x());
                    }
                    assert!((solution.info().pobj + root).abs() < 1e-6);
                    assert!((solution.y()[0] - root).abs() < 1e-5);
                }
            }
        }
    }

    /// A deterministic generator for random test data.
    struct Lcg(u64);

    impl Lcg {
        fn uniform(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }

        fn normal(&mut self) -> f64 {
            let (u, v) = (self.uniform().max(1e-300), self.uniform());
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        }
    }

    /// The projection of `z` onto the second-order cone.
    fn project_soc(z: &[f64]) -> Vec<f64> {
        let norm = z[1..].iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm <= z[0] {
            return z.to_vec();
        }
        if norm <= -z[0] {
            return vec![0.0; z.len()];
        }
        let scale = 0.5 * (z[0] + norm);
        std::iter::once(scale)
            .chain(z[1..].iter().map(|v| v * scale / norm))
            .collect()
    }

    #[test]
    fn random_mixed_cone_programs_reach_their_known_optimum() {
        // Optimal (x*, s*, y*) by construction: s* = proj(z), y* = proj(-z)
        // per block, b = A x* + s*, c = -(P x* + A' y*).
        for seed in 0..12_u64 {
            let mut rng = Lcg(seed + 1);
            let cones = vec![
                Cone::Zero(2),
                Cone::Nonnegative(4),
                Cone::SecondOrder(3),
                Cone::SecondOrder(2),
                Cone::SecondOrder(6),
                Cone::SecondOrder(11),
            ];
            let m: usize = cones.iter().map(Cone::vector_dim).sum();
            let n = 8;
            let mut a = vec![0.0; m * n];
            for (index, value) in a.iter_mut().enumerate() {
                if rng.uniform() < 0.5 || index % n == (index / n) % n {
                    *value = rng.normal();
                }
            }
            let (mut s, mut y) = (vec![0.0; m], vec![0.0; m]);
            let mut row = 0;
            for cone in &cones {
                let dim = cone.vector_dim();
                let mut z = (0..dim).map(|_| rng.normal()).collect::<Vec<_>>();
                match cone {
                    Cone::Zero(_) => y[row..row + dim].copy_from_slice(&z),
                    Cone::Nonnegative(_) => {
                        for i in 0..dim {
                            s[row + i] = z[i].max(0.0);
                            y[row + i] = (-z[i]).max(0.0);
                        }
                    }
                    _ => {
                        let tail = z[1..].iter().map(|v| v * v).sum::<f64>().sqrt();
                        z[0] += [-1.0, 0.0, 1.0][(seed % 3) as usize] * tail;
                        s[row..row + dim].copy_from_slice(&project_soc(&z));
                        let negated = z.iter().map(|v| -v).collect::<Vec<_>>();
                        y[row..row + dim].copy_from_slice(&project_soc(&negated));
                    }
                }
                row += dim;
            }
            let x = (0..n).map(|_| rng.normal()).collect::<Vec<_>>();
            let quadratic = seed % 2 == 1;
            let p = quadratic.then(|| CscMatrix::identity(n).unwrap());
            let b = (0..m)
                .map(|i| (0..n).map(|j| a[i * n + j] * x[j]).sum::<f64>() + s[i])
                .collect::<Vec<_>>();
            let c = (0..n)
                .map(|j| {
                    let px = if quadratic { x[j] } else { 0.0 };
                    -(px + (0..m).map(|i| a[i * n + j] * y[i]).sum::<f64>())
                })
                .collect::<Vec<_>>();
            let quadratic_value = if quadratic {
                0.5 * x.iter().map(|v| v * v).sum::<f64>()
            } else {
                0.0
            };
            let objective = quadratic_value + c.iter().zip(&x).map(|(c, x)| c * x).sum::<f64>();
            let problem = Problem::new(
                p,
                c,
                crate::linear_algebra::test_matrix(m, n, a).unwrap(),
                b,
                cones,
            )
            .unwrap();
            for presolve in [false, true] {
                let settings = Settings {
                    presolve,
                    ..Settings::default()
                };
                let solution = solve(&problem, &settings).unwrap();
                assert_eq!(solution.status(), SolverStatus::Solved, "seed {seed}");
                assert_relative_eq!(solution.info().pobj, objective, max_relative = 1e-6);
            }
        }
    }

    /// A bounded, strictly feasible LP that takes several iterations:
    /// b = A x0 + 1 and c = -A' y0 with y0 > 0.
    fn random_lp(seed: u64) -> Problem {
        let (rows, columns) = (12, 6);
        let mut rng = Lcg(seed);
        let a = (0..rows * columns)
            .map(|_| rng.normal())
            .collect::<Vec<_>>();
        let x0 = (0..columns).map(|_| rng.normal()).collect::<Vec<_>>();
        let y0 = (0..rows).map(|_| 0.5 + rng.uniform()).collect::<Vec<_>>();
        let b = (0..rows)
            .map(|i| {
                1.0 + (0..columns)
                    .map(|j| a[i * columns + j] * x0[j])
                    .sum::<f64>()
            })
            .collect();
        let c = (0..columns)
            .map(|j| -(0..rows).map(|i| a[i * columns + j] * y0[i]).sum::<f64>())
            .collect();
        lp(a, rows, b, c)
    }

    /// Run the core loop with `take_step` in place of the Mehrotra step.
    fn solve_with_steps(
        problem: &Problem,
        settings: &Settings,
        take_step: impl FnMut(
            &Problem,
            &CompositeCone,
            &State,
            &KktSettings,
            &Settings,
            &mut KktCache,
        ) -> Result<Step, MehrotraError>,
    ) -> Result<Solution, SolveError> {
        let ctx = Context {
            problem,
            settings,
            started: Instant::now(),
            presolve_time: Duration::ZERO,
        };
        ctx.solve_core_with(None, None, None, ProgressReporter::new(false), take_step)
    }

    /// Mehrotra steps for the first `good` calls; afterwards call number
    /// `call` returns `after(call, first)`, with `first` the state it was
    /// first given (so `back_to(first)` returns to the starting point).
    fn degrading_steps(
        good: usize,
        mut after: impl FnMut(usize, &State) -> Result<Step, MehrotraError>,
    ) -> impl FnMut(
        &Problem,
        &CompositeCone,
        &State,
        &KktSettings,
        &Settings,
        &mut KktCache,
    ) -> Result<Step, MehrotraError> {
        let mut calls = 0;
        let mut first: Option<State> = None;
        move |problem, geometry, state, kkt, settings, cache| {
            calls += 1;
            let first = first.get_or_insert_with(|| state.clone());
            if calls <= good {
                mehrotra::predictor_corrector_step(problem, geometry, state, kkt, settings, cache)
            } else {
                after(calls, first)
            }
        }
    }

    fn back_to(state: &State) -> Result<Step, MehrotraError> {
        Ok(Step {
            state: state.clone(),
            parameters: StepParameters {
                sigma: 1.0,
                alpha_affine: 0.0,
                alpha: 0.0,
            },
        })
    }

    fn settings_with(max_iters: usize) -> Settings {
        Settings {
            max_iters,
            presolve: false,
            threads: 1,
            ..Settings::default()
        }
    }

    #[test]
    fn limits_return_the_best_iterate_rather_than_the_last() {
        let problem = random_lp(7);
        let reference = solve(&problem, &settings_with(3)).unwrap();
        assert_eq!(reference.status(), SolverStatus::MaxIterations);
        assert_eq!(reference.info().iters, 3);

        // Iterates 4 and 5 return to the starting point, which scores worse
        // than iterate 3: the solve must return iterate 3.
        let solution = solve_with_steps(
            &problem,
            &settings_with(5),
            degrading_steps(3, |_, first| back_to(first)),
        )
        .unwrap();
        assert_eq!(solution.status(), SolverStatus::MaxIterations);
        assert_eq!(solution.info().iters, 5);
        assert_eq!(solution.x(), reference.x());
        assert_eq!(solution.y(), reference.y());
        assert_eq!(solution.s(), reference.s());
        assert_eq!(solution.info().pobj, reference.info().pobj);
        assert_eq!(solution.info().dres, reference.info().dres);

        // With nothing better than the last iterate, the last one is returned.
        let unchanged = solve_with_steps(
            &problem,
            &settings_with(3),
            mehrotra::predictor_corrector_step,
        )
        .unwrap();
        assert_eq!(unchanged.x(), reference.x());
    }

    #[test]
    fn the_time_limit_also_returns_the_best_iterate() {
        let problem = random_lp(7);
        let reference = solve(&problem, &settings_with(2)).unwrap();
        let limit = Duration::from_millis(200);
        let settings = Settings {
            time_limit: Some(limit),
            ..settings_with(100)
        };
        // The third step returns to the start and uses up the time budget.
        let solution = solve_with_steps(
            &problem,
            &settings,
            degrading_steps(2, |_, first| {
                std::thread::sleep(limit + Duration::from_millis(50));
                back_to(first)
            }),
        )
        .unwrap();
        assert_eq!(solution.status(), SolverStatus::TimeLimit);
        assert_eq!(solution.info().iters, 3);
        assert_eq!(solution.x(), reference.x());
        assert_eq!(solution.s(), reference.s());
    }

    #[test]
    fn numerical_breakdowns_stop_with_the_best_iterate() {
        let problem = random_lp(7);
        let reference = solve(&problem, &settings_with(2)).unwrap();
        let breakdown = || {
            MehrotraError::from(crate::central_path::resolvent::ResolventError::Kkt(
                crate::central_path::kkt_solver::KktError::LinearSystem(
                    crate::linear_solvers::LinearSystemError::NonFiniteRightHandSide,
                ),
            ))
        };
        // Two good steps, one back to the start, then a failed step.
        let solution = solve_with_steps(
            &problem,
            &settings_with(100),
            degrading_steps(2, |call, first| {
                if call == 3 {
                    back_to(first)
                } else {
                    Err(breakdown())
                }
            }),
        )
        .unwrap();
        assert_eq!(solution.status(), SolverStatus::NumericalError);
        assert_eq!(solution.info().iters, 3);
        assert_eq!(solution.x(), reference.x());
        assert_eq!(solution.y(), reference.y());
        assert_eq!(solution.info().pobj, reference.info().pobj);

        // A failed first step returns the starting point, as a zero time limit does.
        let start = solve(
            &problem,
            &Settings {
                time_limit: Some(Duration::ZERO),
                ..settings_with(100)
            },
        )
        .unwrap();
        assert_eq!(start.info().iters, 0);
        let first = solve_with_steps(
            &problem,
            &settings_with(100),
            degrading_steps(0, |_, _| Err(breakdown())),
        )
        .unwrap();
        assert_eq!(first.status(), SolverStatus::NumericalError);
        assert_eq!(first.info().iters, 0);
        assert_eq!(first.x(), start.x());

        // Errors that are not numerical breakdowns are still errors.
        let invalid = solve_with_steps(
            &problem,
            &settings_with(100),
            degrading_steps(1, |_, _| {
                Err(MehrotraError::State(StateError::IncorrectLength {
                    variable: "x",
                    expected: 1,
                    actual: 2,
                }))
            }),
        );
        assert!(matches!(invalid, Err(SolveError::Numerical(_))));
    }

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
}
