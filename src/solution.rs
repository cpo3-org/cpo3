//! Solution types and construction of solver results.

use std::time::{Duration, Instant};

use crate::{
    LinearSolver, Settings, central_path::init, linear_solvers::LinearAlgebraStats,
    presolve::PresolveSummary, recovery::Measures,
};

/// An ordinary solver termination status.
///
/// `MaxIterations`, `TimeLimit` and `NumericalError` return the interior-point
/// iterate with the lowest stopping score, which need not be the last one.
/// Numerical failures before the first iterate exists return `SolveError` instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SolverStatus {
    Solved,
    PrimalInfeasible,
    DualInfeasible,
    MaxIterations,
    TimeLimit,
    /// An interior-point step failed numerically, for example because no
    /// clamp of the KKT factorization gave finite directions.
    NumericalError,
}

impl SolverStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Solved => "solved",
            Self::PrimalInfeasible => "primal_infeasible",
            Self::DualInfeasible => "dual_infeasible",
            Self::MaxIterations => "max_iterations",
            Self::TimeLimit => "time_limit",
            Self::NumericalError => "numerical_error",
        }
    }
}

/// Summary information for a completed solve.
#[derive(Clone, Debug)]
pub struct SolutionInfo {
    pub iters: usize,
    pub solve_time: Duration,
    pub pobj: f64,
    pub dobj: f64,
    pub pres: f64,
    pub dres: f64,
    pub comp: f64,
    pub linear_solver: LinearSolver,
    /// Whether a supplied warm start was used; `None` when none was supplied.
    pub warm_start_used: Option<bool>,
    /// `Some(true)` when the CVXOPT-style point started the solve and
    /// `Some(false)` for the canonical point, including after a fallback;
    /// `None` when an accepted warm start was used or no interior-point
    /// iterate was formed.
    pub cvxopt_init_used: Option<bool>,
    /// Constraints and variables removed by presolve.
    pub presolve_rows_removed: usize,
    pub presolve_columns_removed: usize,
    /// Presolve duration for a one-shot solve. Reusable solvers prepare outside the solve and report zero.
    pub presolve_time: Duration,
    /// Linear-algebra counters over the solve.
    pub linear_algebra: LinearAlgebraStats,
}

impl SolutionInfo {
    pub(crate) fn new(
        settings: &Settings,
        init_report: Option<init::InitReport>,
        presolve: Option<PresolveSummary>,
    ) -> Self {
        let presolve = presolve.unwrap_or_default();
        let (warm_start_used, cvxopt_init_used) = match init_report {
            Some(init) => (
                init.warm_start_supplied
                    .then_some(init.start == init::InitialStart::Warm),
                match init.start {
                    init::InitialStart::Canonical => Some(false),
                    init::InitialStart::Cvxopt => Some(true),
                    init::InitialStart::Warm => None,
                },
            ),
            None => (None, None),
        };
        Self {
            iters: 0,
            solve_time: Duration::ZERO,
            pobj: f64::NAN,
            dobj: f64::NAN,
            pres: f64::NAN,
            dres: f64::NAN,
            comp: f64::NAN,
            linear_solver: settings.linear_solver,
            warm_start_used,
            cvxopt_init_used,
            presolve_rows_removed: presolve.rows_removed,
            presolve_columns_removed: presolve.columns_removed,
            presolve_time: presolve.elapsed,
            linear_algebra: LinearAlgebraStats::default(),
        }
    }

    fn set_measures(&mut self, measures: Measures) {
        self.pobj = measures.pobj;
        self.dobj = measures.dobj;
        self.pres = measures.pres;
        self.dres = measures.dres;
        self.comp = measures.comp;
    }
}

// A result and a warm start share the same original-coordinate vectors.
pub(crate) use crate::WarmStart as Point;

/// Solver result vectors and termination information.
#[derive(Clone, Debug)]
pub struct Solution {
    status: SolverStatus,
    point: Point,
    pub(crate) info: SolutionInfo,
}

impl Solution {
    pub(crate) fn new(
        status: SolverStatus,
        point: Point,
        measures: Measures,
        mut info: SolutionInfo,
        started: Instant,
    ) -> Self {
        info.solve_time = started.elapsed();
        info.set_measures(measures);
        Self {
            status,
            point,
            info,
        }
    }

    pub fn status(&self) -> SolverStatus {
        self.status
    }

    /// Borrow the final iterate in original coordinates, or `None` for an infeasibility certificate.
    pub fn warm_start(&self) -> Option<&crate::WarmStart> {
        match self.status {
            SolverStatus::PrimalInfeasible | SolverStatus::DualInfeasible => None,
            _ => Some(&self.point),
        }
    }

    pub fn x(&self) -> &[f64] {
        &self.point.x
    }

    pub fn y(&self) -> &[f64] {
        &self.point.y
    }

    pub fn s(&self) -> &[f64] {
        &self.point.s
    }

    pub fn info(&self) -> &SolutionInfo {
        &self.info
    }
}
