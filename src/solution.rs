//! Solution types and construction of solver results.

use std::time::{Duration, Instant};

use crate::{
    LinearSolver, Problem, Settings, SolveError,
    central_path::init,
    linear_algebra::matmul,
    linear_solvers::LinearAlgebraStats,
    presolve::Presolved,
    recovery::{Certificate, Measures, Recovery, Termination},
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
    /// Presolve duration, excluding core solve and postsolve.
    pub presolve_time: Duration,
    /// Linear-algebra counters over the solve.
    pub linear_algebra: LinearAlgebraStats,
}

impl SolutionInfo {
    pub(crate) fn new(
        settings: &Settings,
        init_report: Option<init::InitReport>,
        presolve_time: Duration,
    ) -> Self {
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
            presolve_rows_removed: 0,
            presolve_columns_removed: 0,
            presolve_time,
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

/// Primal variables, dual variables, and slacks in problem coordinates.
/// Both [`crate::solve_from`] and [`crate::Solver::solve_from`] accept a point as a warm start.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Point {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub s: Vec<f64>,
}

impl Point {
    pub(crate) fn primal_infeasibility_certificate(problem: &Problem, y: Vec<f64>) -> Self {
        Self {
            x: vec![f64::NAN; problem.variable_count()],
            y,
            s: vec![f64::NAN; problem.constraint_count()],
        }
    }

    pub(crate) fn dual_infeasibility_certificate(problem: &Problem, x: Vec<f64>) -> Self {
        let s = matmul(problem.a(), &x).into_iter().map(|v| -v).collect();
        Self {
            x,
            y: vec![f64::NAN; problem.constraint_count()],
            s,
        }
    }
}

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
    ) -> Self {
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

    /// Borrow the returned point in original coordinates, or `None` for an infeasibility certificate.
    pub fn point(&self) -> Option<&Point> {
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

/// Build the final point or certificate in the original problem's coordinates.
pub(crate) fn build_solution(
    termination: Termination,
    recovery: Recovery<'_>,
    info: SolutionInfo,
    started: Instant,
) -> Result<Solution, SolveError> {
    let original = recovery.presolve_mapping();
    let (rows_removed, columns_removed) = original.map_or((0, 0), |(_, presolved)| {
        (presolved.rows_removed(), presolved.columns_removed())
    });
    let (status, point, measures) = match termination {
        Termination::Point(status) => {
            let (point, measures) = recovery.into_point_and_measures()?;
            (status, point, measures)
        }
        Termination::Certificate(certificate) => {
            let (status, point) = build_certificate(certificate, original);
            (status, point, Measures::nan())
        }
    };
    let info = SolutionInfo {
        solve_time: started.elapsed(),
        presolve_rows_removed: rows_removed,
        presolve_columns_removed: columns_removed,
        ..info
    };
    Ok(Solution::new(status, point, measures, info))
}

/// Normalize in solve coordinates before expanding a reduced certificate.
fn build_certificate(
    certificate: Certificate,
    original: Option<(&Problem, &Presolved)>,
) -> (SolverStatus, Point) {
    let scaled = |v: &[f64], slope: f64| v.iter().map(|e| e / slope.abs()).collect::<Vec<_>>();
    match certificate {
        Certificate::Primal(ray) => {
            let y = scaled(&ray.y, ray.bty);
            let point = match original {
                Some((problem, presolved)) => Point::primal_infeasibility_certificate(
                    problem,
                    presolved.expand_certificate(&y),
                ),
                None => Point {
                    x: vec![f64::NAN; ray.x.len()],
                    y,
                    s: vec![f64::NAN; ray.s.len()],
                },
            };
            (SolverStatus::PrimalInfeasible, point)
        }
        Certificate::Dual(ray) => {
            let x = scaled(&ray.x, ray.ctx);
            let point = match original {
                Some((problem, presolved)) => {
                    Point::dual_infeasibility_certificate(problem, presolved.expand_ray(&x))
                }
                None => Point {
                    x,
                    y: vec![f64::NAN; ray.y.len()],
                    s: scaled(&ray.s, ray.ctx),
                },
            };
            (SolverStatus::DualInfeasible, point)
        }
    }
}
