//! Per-solve setup, presolve outcome handling, and algorithm selection.

use crate::{
    Problem, Settings, Solution, SolutionInfo, SolveError, SolverStatus, WarmStart,
    central_path::{iteration, kkt_solver::KktCache},
    cone::CompositeCone,
    equality::EqualityCache,
    io::progress::ProgressReporter,
    presolve::{Outcome, PresolveSummary, Reduction},
    recovery::{Measures, PresolveRecovery, Recovery, Termination},
    ruiz::{EquilibratedProblem, Equilibration},
    solution::Point,
};
use std::time::{Duration, Instant};

/// Reusable state for one fixed problem structure.
struct Workspace {
    cone: CompositeCone,
    scaling: Equilibration,
    kkt: KktCache,
    equality: EqualityCache,
}

impl Workspace {
    fn new(problem: &Problem, settings: &Settings) -> Result<Self, SolveError> {
        let cone = CompositeCone::new(problem)?;
        let scaling = Equilibration::new(problem, &cone, settings)?;
        Ok(Self {
            cone,
            scaling,
            kkt: KktCache::new(),
            equality: EqualityCache::default(),
        })
    }

    /// Compute the scaling before touching the cached factors. On error
    /// the active workspace is still ready for its previous problem.
    fn prepare(
        slot: &mut Option<Box<Self>>,
        problem: &Problem,
        settings: &Settings,
        matrices_changed: bool,
    ) -> Result<(), SolveError> {
        let Some(workspace) = slot else {
            *slot = Some(Box::new(Self::new(problem, settings)?));
            return Ok(());
        };
        let scaling = Equilibration::new(problem, &workspace.cone, settings)?;
        if matrices_changed || !workspace.scaling.same_matrix_scaling(&scaling) {
            workspace.kkt.refresh(scaling.view(problem).problem());
            workspace.equality.invalidate();
        }
        workspace.scaling = scaling;
        Ok(())
    }
}

/// Structural analysis is tied to the matrices. A vector update can change
/// the outcome, including a temporary fallback to the original problem.
pub(crate) struct Prepared {
    presolve: bool,
    reduction: Option<Reduction>,
    outcome: Outcome,
    original: Option<Box<Workspace>>,
    reduced: Option<Box<Workspace>>,
}

impl Prepared {
    pub(crate) fn new(
        original: &Problem,
        settings: &Settings,
        presolve: bool,
    ) -> Result<(Self, Duration), SolveError> {
        let started = Instant::now();
        let reduction = if presolve {
            Reduction::new(original)
        } else {
            None
        };
        let outcome = Outcome::apply(reduction.as_ref(), original, settings);
        let elapsed = started.elapsed();
        let mut prepared = Self {
            presolve,
            reduction,
            outcome: Outcome::Original,
            original: None,
            reduced: None,
        };
        prepared.install(outcome, original, settings, false)?;
        Ok((prepared, elapsed))
    }

    pub(crate) fn update(
        &mut self,
        original: &Problem,
        settings: &Settings,
        matrices_changed: bool,
    ) -> Result<(), SolveError> {
        if self.presolve && matrices_changed {
            *self = Self::new(original, settings, true)?.0;
            return Ok(());
        }
        let next = Outcome::apply(self.reduction.as_ref(), original, settings);
        self.install(next, original, settings, matrices_changed)
    }

    fn install(
        &mut self,
        next: Outcome,
        original: &Problem,
        settings: &Settings,
        matrices_changed: bool,
    ) -> Result<(), SolveError> {
        match &next {
            Outcome::Original => {
                Workspace::prepare(&mut self.original, original, settings, matrices_changed)?
            }
            Outcome::Reduced { problem, .. } => {
                Workspace::prepare(&mut self.reduced, problem, settings, false)?;
                // Discard the temporary full-size workspace after fallback.
                self.original = None;
            }
            Outcome::Finished(..) => (),
        }
        self.outcome = next;
        Ok(())
    }

    fn summary(&self, original: &Problem, elapsed: Duration) -> Option<PresolveSummary> {
        if !self.presolve {
            return None;
        }
        let (m, n) = match &self.outcome {
            Outcome::Original => original.dims(),
            Outcome::Reduced { problem, .. } => problem.dims(),
            Outcome::Finished(..) => (0, 0),
        };
        Some(PresolveSummary {
            elapsed,
            rows_removed: original.constraint_count() - m,
            columns_removed: original.variable_count() - n,
        })
    }
}

/// State for one invocation. Only one-shot solves include preparation in the clock.
pub(crate) struct Context<'a> {
    pub(crate) problem: &'a Problem,
    pub(crate) settings: &'a Settings,
    pub(crate) warm_start: Option<&'a WarmStart>,
    pub(crate) started: Instant,
    pub(crate) presolve_summary: Option<PresolveSummary>,
}

impl<'a> Context<'a> {
    pub(crate) fn new(
        problem: &'a Problem,
        settings: &'a Settings,
        warm_start: Option<&'a WarmStart>,
    ) -> Result<Self, SolveError> {
        if let Some(warm) = warm_start {
            warm.validate(problem)?;
        }
        Ok(Self {
            problem,
            settings,
            warm_start,
            started: Instant::now(),
            presolve_summary: None,
        })
    }

    pub(crate) fn run(
        mut self,
        prepared: &mut Prepared,
        presolve_time: Duration,
    ) -> Result<Solution, SolveError> {
        let original = self.problem;
        self.presolve_summary = prepared.summary(original, presolve_time);
        let (problem, fixed) = match &prepared.outcome {
            Outcome::Finished(status, point, measures) => {
                return Ok(self.finish_presolve(*status, point.clone(), measures.clone()));
            }
            Outcome::Original => {
                return self.run_inner(
                    prepared
                        .original
                        .as_deref_mut()
                        .expect("prepared original problem"),
                    None,
                );
            }
            Outcome::Reduced { problem, fixed } => (problem, fixed),
        };
        let workspace = prepared
            .reduced
            .as_deref_mut()
            .expect("prepared reduced problem");
        let reduction = prepared.reduction.as_ref().expect("reduction map");
        let recovery = PresolveRecovery::new(original, reduction, fixed);
        let mut ctx = Context { problem, ..self };
        let mut reduced_warm;
        if workspace.cone.barrier_parameter() != 0
            && let Some(warm) = ctx.warm_start
        {
            reduced_warm = reduction.reduce_warm_start(warm);
            workspace.cone.project_primal(&mut reduced_warm.s);
            workspace.cone.project_dual(&mut reduced_warm.y);
            ctx.warm_start = Some(&reduced_warm);
        }
        ctx.run_inner(workspace, Some(recovery))
    }

    fn run_inner(
        self,
        workspace: &mut Workspace,
        presolve: Option<PresolveRecovery<'_>>,
    ) -> Result<Solution, SolveError> {
        let mut log = ProgressReporter::new(self.settings.verbose);
        let cone = &workspace.cone;
        let equilibrated = workspace.scaling.view(self.problem);
        let mut recovery = Recovery::new(self.problem, &equilibrated, cone, presolve);

        let (termination, info) = if cone.barrier_parameter() == 0 {
            self.solve_equality_only(
                &mut workspace.equality,
                &equilibrated,
                &mut recovery,
                &mut log,
            )?
        } else {
            workspace.kkt.begin_solve();
            iteration::solve(
                &self,
                cone,
                &equilibrated,
                &mut workspace.kkt,
                &mut recovery,
                &mut log,
            )?
        };
        let (status, point, measures) = recovery.finish(termination);
        let solution = Solution::new(status, point, measures, info, self.started);
        log.finish(&solution);
        Ok(solution)
    }

    fn finish_presolve(&self, status: SolverStatus, point: Point, measures: Measures) -> Solution {
        let info = SolutionInfo::new(self.settings, None, self.presolve_summary);
        let solution = Solution::new(status, point, measures, info, self.started);
        let mut log = ProgressReporter::new(self.settings.verbose);
        log.header(self.problem, self.settings, self.presolve_summary);
        log.finish(&solution);
        solution
    }

    fn solve_equality_only(
        &self,
        equality: &mut EqualityCache,
        equilibrated: &EquilibratedProblem<'_>,
        recovery: &mut Recovery<'_>,
        log: &mut ProgressReporter,
    ) -> Result<(Termination, SolutionInfo), SolveError> {
        let settings = Settings {
            linear_solver: crate::LinearSolver::Faer,
            ..self.settings.clone()
        };
        log.header(self.problem, &settings, self.presolve_summary);
        let mut info = SolutionInfo::new(&settings, None, self.presolve_summary);
        info.warm_start_used = self.warm_start.map(|_| false);
        let termination = equality
            .solve(
                self.problem,
                equilibrated,
                &settings,
                recovery,
                self.started,
                &mut info,
            )
            .inspect_err(|error| log.failure(info.iters, &error.to_string()))?;
        Ok((termination, info))
    }
}

pub(crate) fn time_limit_reached(started: Instant, time_limit: Option<Duration>) -> bool {
    time_limit.is_some_and(|limit| started.elapsed() >= limit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Cone;

    #[test]
    fn the_core_keeps_time_already_spent_in_presolve() {
        let problem = Problem::new(
            None,
            vec![-1.0],
            crate::linear_algebra::test_matrix(2, 1, vec![1.0, -1.0]).unwrap(),
            vec![2.0, 0.0],
            vec![Cone::Nonnegative(2)],
        )
        .unwrap();
        let settings = Settings {
            time_limit: Some(Duration::from_secs(1)),
            ..Settings::default()
        };
        let presolve_time = Duration::from_secs(2);
        let mut ctx = Context::new(&problem, &settings, None).unwrap();
        ctx.started -= presolve_time;
        let mut workspace = Workspace::new(&problem, &settings).unwrap();
        ctx.presolve_summary = Some(PresolveSummary {
            elapsed: presolve_time,
            ..Default::default()
        });
        let result = ctx.run_inner(&mut workspace, None).unwrap();
        assert_eq!(result.status(), SolverStatus::TimeLimit);
        assert_eq!(result.info().iters, 0);
        assert_eq!(result.info().presolve_time, presolve_time);
        assert!(result.info().solve_time >= presolve_time);
    }
}
