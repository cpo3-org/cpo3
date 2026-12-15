//! Interior-point iteration, stopping tests, and best-iterate recovery.

use std::time::Duration;

use super::{
    init,
    kkt_solver::KktCache,
    mehrotra::{self, MehrotraError, Step, StepParameters},
    state::State,
};
use crate::{
    SolutionInfo, SolveError, SolverStatus,
    cone::CompositeCone,
    driver::{Context, time_limit_reached},
    io::progress::{IterationRecord, ProgressReporter},
    linear_algebra::dot,
    linear_solvers::KktSettings,
    recovery::{ConvergenceMetrics, Recovery, Termination},
    ruiz::EquilibratedProblem,
};

pub(crate) fn solve(
    ctx: &Context<'_>,
    cone: &CompositeCone,
    equilibrated: &EquilibratedProblem<'_>,
    kkt_cache: &mut KktCache,
    recovery: &mut Recovery<'_>,
    log: &mut ProgressReporter,
) -> Result<(Termination, SolutionInfo), SolveError> {
    solve_with(ctx, cone, equilibrated, kkt_cache, recovery, log, |_| None)
}

/// Tests can substitute a step to exercise breakdowns and deteriorating iterates.
/// Returning `None` uses the ordinary predictor-corrector step.
fn solve_with(
    ctx: &Context<'_>,
    cone: &CompositeCone,
    equilibrated: &EquilibratedProblem<'_>,
    kkt_cache: &mut KktCache,
    recovery: &mut Recovery<'_>,
    log: &mut ProgressReporter,
    mut override_step: impl FnMut(&State) -> Option<Result<Step, MehrotraError>>,
) -> Result<(Termination, SolutionInfo), SolveError> {
    let problem = ctx.problem;
    let settings = ctx.settings;
    let started = ctx.started;
    let kkt_settings = KktSettings::from(settings);
    let (mut state, init_report) = init::initial_state(
        cone,
        equilibrated,
        ctx.warm_start,
        settings,
        &kkt_settings,
        kkt_cache,
    )?;
    let mut take_step = |state: &State| {
        override_step(state).unwrap_or_else(|| {
            mehrotra::predictor_corrector_step(
                equilibrated.problem(),
                cone,
                state,
                &kkt_settings,
                settings,
                kkt_cache,
            )
        })
    };
    let mut iteration = 0;
    let diagnostics = StepDiagnostics::new(cone, &state, None);
    let metrics = recovery.update(&state, diagnostics.sy);
    let mut last_score = metrics.stopping_score(settings);
    let mut best = BestIterate::new(&state, diagnostics.sy, last_score);

    log.header(problem, settings, ctx.presolve_summary);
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
                .normalize_sphere(cone)
                .map_err(MehrotraError::from)
                .and_then(|()| take_step(&state));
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

            let diagnostics = StepDiagnostics::new(cone, &state, Some(step.parameters));
            let metrics = recovery.update(&state, diagnostics.sy);
            log.iteration(metrics.iteration_record(iteration, started.elapsed(), diagnostics));

            if let Some(termination) =
                metrics.termination_after_step(problem, equilibrated, &state, settings)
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
            SolverStatus::MaxIterations | SolverStatus::TimeLimit | SolverStatus::NumericalError
        )
    ) && best.score < last_score
    {
        recovery.update(&best.state, best.sy);
        log.best_iterate(best.iteration);
    }

    let info = SolutionInfo {
        iters: iteration,
        linear_algebra: kkt_cache.stats(),
        ..SolutionInfo::new(settings, Some(init_report), ctx.presolve_time)
    };
    Ok((termination, info))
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
    fn new(cone: &CompositeCone, state: &State, parameters: Option<StepParameters>) -> Self {
        let nu = cone.barrier_parameter();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Cone, CscMatrix, Problem, Settings, Solution, Solver, central_path::state::StateError,
        ruiz::Equilibration, solution::build_solution,
    };
    use approx::assert_relative_eq;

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
            let solution = Solver::new(problem, Settings::default())
                .unwrap()
                .solve()
                .unwrap();
            assert_eq!(solution.status(), SolverStatus::Solved, "seed {seed}");
            assert_relative_eq!(solution.info().pobj, objective, max_relative = 1e-6);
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

    /// Run `good` regular steps, then supply the call index and initial state
    /// to the test for each remaining step.
    fn solve_with_steps(
        problem: &Problem,
        settings: &Settings,
        good: usize,
        mut after: impl FnMut(usize, &State) -> Result<Step, MehrotraError>,
    ) -> Result<Solution, SolveError> {
        let ctx = Context::new(problem, settings, None).unwrap();
        let cone = CompositeCone::new(problem);
        let scaling = Equilibration::new(problem, &cone, settings).unwrap();
        let equilibrated = scaling.view(problem);
        let mut recovery = Recovery::new(problem, &equilibrated, &cone, None);
        let mut first = None;
        let mut calls = 0;
        let (termination, info) = solve_with(
            &ctx,
            &cone,
            &equilibrated,
            &mut KktCache::new(),
            &mut recovery,
            &mut ProgressReporter::new(false),
            |state| {
                calls += 1;
                let first = first.get_or_insert_with(|| state.clone());
                (calls > good).then(|| after(calls, first))
            },
        )?;
        Ok(build_solution(termination, recovery, info, ctx.started))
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
            threads: 1,
            ..Settings::default()
        }
    }

    #[test]
    fn limits_return_the_best_iterate_rather_than_the_last() {
        let problem = random_lp(7);
        let reference = Solver::new(problem.clone(), settings_with(3))
            .unwrap()
            .solve()
            .unwrap();
        assert_eq!(reference.status(), SolverStatus::MaxIterations);
        assert_eq!(reference.info().iters, 3);

        // Iterates 4 and 5 return to the starting point, which scores worse
        // than iterate 3: the solve must return iterate 3.
        let solution =
            solve_with_steps(&problem, &settings_with(5), 3, |_, first| back_to(first)).unwrap();
        assert_eq!(solution.status(), SolverStatus::MaxIterations);
        assert_eq!(solution.info().iters, 5);
        assert_eq!(solution.x(), reference.x());
        assert_eq!(solution.y(), reference.y());
        assert_eq!(solution.s(), reference.s());
        assert_eq!(solution.info().pobj, reference.info().pobj);
        assert_eq!(solution.info().dres, reference.info().dres);

        // With nothing better than the last iterate, the last one is returned.
        let unchanged =
            solve_with_steps(&problem, &settings_with(3), 3, |_, first| back_to(first)).unwrap();
        assert_eq!(unchanged.x(), reference.x());
    }

    #[test]
    fn the_time_limit_also_returns_the_best_iterate() {
        let problem = random_lp(7);
        let reference = Solver::new(problem.clone(), settings_with(2))
            .unwrap()
            .solve()
            .unwrap();
        let limit = Duration::from_millis(200);
        let settings = Settings {
            time_limit: Some(limit),
            ..settings_with(100)
        };
        // The third step returns to the start and uses up the time budget.
        let solution = solve_with_steps(&problem, &settings, 2, |_, first| {
            std::thread::sleep(limit + Duration::from_millis(50));
            back_to(first)
        })
        .unwrap();
        assert_eq!(solution.status(), SolverStatus::TimeLimit);
        assert_eq!(solution.info().iters, 3);
        assert_eq!(solution.x(), reference.x());
        assert_eq!(solution.s(), reference.s());
    }

    #[test]
    fn numerical_breakdowns_stop_with_the_best_iterate() {
        let problem = random_lp(7);
        let reference = Solver::new(problem.clone(), settings_with(2))
            .unwrap()
            .solve()
            .unwrap();
        let breakdown = || {
            MehrotraError::from(crate::central_path::resolvent::ResolventError::Kkt(
                crate::central_path::kkt_solver::KktError::LinearSystem(
                    crate::linear_solvers::LinearSystemError::NonFiniteRightHandSide,
                ),
            ))
        };
        // Two good steps, one back to the start, then a failed step.
        let solution = solve_with_steps(&problem, &settings_with(100), 2, |call, first| {
            if call == 3 {
                back_to(first)
            } else {
                Err(breakdown())
            }
        })
        .unwrap();
        assert_eq!(solution.status(), SolverStatus::NumericalError);
        assert_eq!(solution.info().iters, 3);
        assert_eq!(solution.x(), reference.x());
        assert_eq!(solution.y(), reference.y());
        assert_eq!(solution.info().pobj, reference.info().pobj);

        // A failed first step returns the starting point, as a zero time limit does.
        let start = Solver::new(
            problem.clone(),
            Settings {
                time_limit: Some(Duration::ZERO),
                ..settings_with(100)
            },
        )
        .unwrap()
        .solve()
        .unwrap();
        assert_eq!(start.info().iters, 0);
        let first =
            solve_with_steps(&problem, &settings_with(100), 0, |_, _| Err(breakdown())).unwrap();
        assert_eq!(first.status(), SolverStatus::NumericalError);
        assert_eq!(first.info().iters, 0);
        assert_eq!(first.x(), start.x());

        // Errors that are not numerical breakdowns are still errors.
        let invalid = solve_with_steps(&problem, &settings_with(100), 1, |_, _| {
            Err(MehrotraError::State(StateError::IncorrectLength {
                variable: "x",
                expected: 1,
                actual: 2,
            }))
        });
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
