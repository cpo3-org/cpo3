//! Per-solve setup, presolve outcome handling, and algorithm selection.

use std::time::{Duration, Instant};

use crate::{
    Problem, Settings, Solution, SolutionInfo, SolveError, SolverStatus, WarmStart,
    central_path::{iteration, kkt_solver::KktCache},
    cone::CompositeCone,
    io::progress::ProgressReporter,
    linear_algebra::matmul,
    presolve::{self, PresolveOutcome, Presolved},
    recovery::{Measures, Recovery},
    ruiz::EquilibratedProblem,
    solution::{Point, build_solution},
};

pub(crate) struct Context<'a> {
    pub(crate) problem: &'a Problem,
    pub(crate) settings: &'a Settings,
    pub(crate) warm_start: Option<&'a WarmStart>,
    pub(crate) started: Instant,
    pub(crate) presolve_time: Duration,
    pub(crate) presolve_summary: Option<(usize, usize)>,
}

impl<'a> Context<'a> {
    pub(crate) fn new(
        problem: &'a Problem,
        settings: &'a Settings,
        warm_start: Option<&'a WarmStart>,
    ) -> Self {
        Self {
            problem,
            settings,
            warm_start,
            started: Instant::now(),
            presolve_time: Duration::ZERO,
            presolve_summary: None,
        }
    }

    pub(crate) fn run(mut self, log: ProgressReporter) -> Result<Solution, SolveError> {
        if !self.settings.presolve {
            return self.solve_core(None, log);
        }
        let presolve_outcome = presolve::presolve(self.problem, self.settings.time_limit)
            .map_err(|error| SolveError::Numerical(error.to_string()))?;
        self.presolve_time = self.started.elapsed();
        match presolve_outcome {
            PresolveOutcome::Solved(x, y) => self.on_solved(x, y, log),
            PresolveOutcome::PrimalInfeasible(y) => Ok(self.on_primal_infeasible(y, log)),
            PresolveOutcome::DualInfeasible(x) => Ok(self.on_dual_infeasible(x, log)),
            PresolveOutcome::Unchanged => {
                self.presolve_summary = Some((0, 0));
                self.solve_core(None, log)
            }
            PresolveOutcome::Reduced(r) => self.on_reduced(&r, log),
        }
    }

    fn on_solved(
        &self,
        x: Vec<f64>,
        y: Vec<f64>,
        log: ProgressReporter,
    ) -> Result<Solution, SolveError> {
        let ax = matmul(self.problem.a(), &x);
        let mut s = Vec::new();
        let cone = CompositeCone::new(self.problem)?;
        cone.reconstruct_slack(self.problem.b(), &ax, &mut s);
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

    fn on_reduced(
        &self,
        presolved: &Presolved,
        log: ProgressReporter,
    ) -> Result<Solution, SolveError> {
        let cone = CompositeCone::new(self.problem)?;
        if presolved.problem().variable_count() == 0 {
            let (x, y) = presolved.expand_point(&[], &[]);
            let ax = matmul(self.problem.a(), &x);
            let s = presolved.expand_s_from_ax(self.problem, &cone, &[], &ax);
            return Ok(self.solution_from_presolve(SolverStatus::Solved, Point { x, y, s }, log));
        }

        let reduced_ctx = Context {
            problem: presolved.problem(),
            presolve_summary: Some((presolved.rows_removed(), presolved.columns_removed())),
            ..*self
        };
        reduced_ctx.solve_core(Some((self.problem, presolved, &cone)), log)
    }

    /// Build the solution and report zero solver iterations when presolve determines the result.
    fn solution_from_presolve(
        &self,
        status: SolverStatus,
        point: Point,
        log: ProgressReporter,
    ) -> Solution {
        let measures = if status == SolverStatus::Solved {
            let ax = matmul(self.problem.a(), &point.x);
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

    /// Solve the context's problem as given, without presolve.
    fn solve_core(
        &self,
        original: Option<(&Problem, &Presolved, &CompositeCone)>,
        mut log: ProgressReporter,
    ) -> Result<Solution, SolveError> {
        let cone = &CompositeCone::new(self.problem)?;
        let equilibrated = EquilibratedProblem::new(self.problem, cone, self.settings)?;
        let mut recovery = Recovery::new(self.problem, &equilibrated, cone, original);
        if cone.barrier_parameter() == 0 {
            return self.solve_equality_only(&equilibrated, recovery, log);
        }
        let reduced_warm_start = match (original, self.warm_start) {
            (Some((_, presolved, _)), Some(warm)) => Some(presolved.reduce_warm_start(cone, warm)),
            _ => None,
        };
        let ctx = Context {
            warm_start: reduced_warm_start.as_ref().or(self.warm_start),
            ..*self
        };
        let mut kkt_cache = KktCache::new();
        let (termination, info) = iteration::solve(
            &ctx,
            cone,
            &equilibrated,
            &mut kkt_cache,
            &mut recovery,
            &mut log,
        )?;
        let solution = build_solution(termination, recovery, info, self.started);
        log.finish(&solution);
        Ok(solution)
    }

    fn solve_equality_only(
        &self,
        equilibrated: &EquilibratedProblem<'_>,
        mut recovery: Recovery<'_>,
        mut log: ProgressReporter,
    ) -> Result<Solution, SolveError> {
        let settings = Settings {
            linear_solver: crate::LinearSolver::Faer,
            ..self.settings.clone()
        };
        log.header(self.problem, &settings, self.presolve_summary);
        let mut info = SolutionInfo::new(&settings, None, self.presolve_time);
        info.warm_start_used = self.warm_start.map(|_| false);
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
        let mut ctx = Context::new(&problem, &settings, None);
        ctx.started -= presolve_time;
        ctx.presolve_time = presolve_time;
        ctx.presolve_summary = Some((0, 0));
        let result = ctx
            .solve_core(None, ProgressReporter::new(settings.verbose))
            .unwrap();
        assert_eq!(result.status(), SolverStatus::TimeLimit);
        assert_eq!(result.info().iters, 0);
        assert_eq!(result.info().presolve_time, presolve_time);
        assert!(result.info().solve_time >= presolve_time);
    }
}
