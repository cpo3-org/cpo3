//! Reusable workspace, per-solve setup, and algorithm selection.

use crate::{
    Problem, Settings, Solution, SolutionInfo, SolveError, WarmStart,
    central_path::{iteration, kkt_solver::KktCache},
    cone::CompositeCone,
    equality::EqualityCache,
    io::progress::ProgressReporter,
    presolve::{self, PresolveOutcome, PresolveSummary, Presolved},
    recovery::{PresolveRecovery, Recovery, Termination},
    ruiz::{EquilibratedProblem, Equilibration},
};
use std::time::{Duration, Instant};

/// Reusable state for one fixed problem structure.
pub(crate) struct Workspace {
    cone: CompositeCone,
    scaling: Equilibration,
    kkt: KktCache,
    equality: EqualityCache,
}

impl Workspace {
    pub(crate) fn new(problem: &Problem, settings: &Settings) -> Result<Self, SolveError> {
        let cone = CompositeCone::new(problem)?;
        let scaling = Equilibration::new(problem, &cone, settings)?;
        Ok(Self {
            cone,
            scaling,
            kkt: KktCache::new(),
            equality: EqualityCache::default(),
        })
    }

    pub(crate) fn update(
        &mut self,
        problem: &Problem,
        settings: &Settings,
        matrices_changed: bool,
    ) -> Result<(), SolveError> {
        // A failed equilibration must leave the current problem and factors usable.
        let scaling = Equilibration::new(problem, &self.cone, settings)?;
        if matrices_changed || !self.scaling.same_matrix_scaling(&scaling) {
            self.kkt.refresh(scaling.view(problem).problem());
            self.equality.invalidate();
        }
        self.scaling = scaling;
        Ok(())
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

    pub(crate) fn run_once(mut self, presolve: bool) -> Result<Solution, SolveError> {
        let problem = self.problem;
        let outcome = if presolve {
            let outcome = presolve::presolve(problem, self.settings)?;
            self.presolve_summary = Some(outcome.summary(problem, self.started.elapsed()));
            outcome
        } else {
            PresolveOutcome::Unchanged
        };
        match outcome {
            PresolveOutcome::Unchanged => {
                let mut workspace = Workspace::new(problem, self.settings)?;
                self.run(&mut workspace)
            }
            PresolveOutcome::Reduced(reduced) => self.run_reduced(&reduced),
            PresolveOutcome::Finished(status, point, measures) => {
                let mut info = SolutionInfo::new(self.settings, None, self.presolve_summary);
                info.warm_start_used = self.warm_start.map(|_| false);
                let solution = Solution::new(status, point, measures, info, self.started);
                let mut log = ProgressReporter::new(self.settings.verbose);
                log.header(problem, self.settings, self.presolve_summary);
                log.finish(&solution);
                Ok(solution)
            }
        }
    }

    fn run_reduced(self, reduced: &Presolved) -> Result<Solution, SolveError> {
        let original_cone = CompositeCone::new(self.problem)?;
        let mut workspace = Workspace::new(reduced.problem(), self.settings)?;
        let recovery = PresolveRecovery::new(self.problem, reduced, &original_cone);
        let mut ctx = Context {
            problem: reduced.problem(),
            ..self
        };
        let reduced_warm;
        if workspace.cone.barrier_parameter() != 0
            && let Some(warm) = ctx.warm_start
        {
            reduced_warm = reduced.reduce_warm_start(&workspace.cone, warm);
            ctx.warm_start = Some(&reduced_warm);
        }
        ctx.run_inner(&mut workspace, Some(recovery))
    }

    pub(crate) fn run(self, workspace: &mut Workspace) -> Result<Solution, SolveError> {
        self.run_inner(workspace, None)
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
    use crate::{Cone, SolverStatus};

    #[test]
    fn one_shot_time_limit_includes_setup() {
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
        let setup_time = Duration::from_secs(2);
        let mut ctx = Context::new(&problem, &settings, None).unwrap();
        ctx.started -= setup_time;
        let mut workspace = Workspace::new(&problem, &settings).unwrap();
        let result = ctx.run(&mut workspace).unwrap();
        assert_eq!(result.status(), SolverStatus::TimeLimit);
        assert_eq!(result.info().iters, 0);
        assert!(result.info().solve_time >= setup_time);
    }
}
