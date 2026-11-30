//! Solution types and construction of solver results.

use std::time::{Duration, Instant};

use crate::{
    LinearSolver, Problem, Settings,
    central_path::init,
    cone::CompositeCone,
    linear_algebra::matrix_mul,
    linear_solvers::LinearAlgebraStats,
    presolve::Presolved,
    recovery::{Certificate, Measures, RecoveredSolution},
};

/// An ordinary solver termination status. Numerical failures return `SolveError` instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SolverStatus {
    Solved,
    PrimalInfeasible,
    DualInfeasible,
    MaxIterations,
    TimeLimit,
}

impl SolverStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Solved => "solved",
            Self::PrimalInfeasible => "primal_infeasible",
            Self::DualInfeasible => "dual_infeasible",
            Self::MaxIterations => "max_iterations",
            Self::TimeLimit => "time_limit",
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

pub(crate) struct Point {
    pub(crate) x: Vec<f64>,
    pub(crate) y: Vec<f64>,
    pub(crate) s: Vec<f64>,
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
        let s = matrix_mul(problem.a(), &x)
            .into_iter()
            .map(|v| -v)
            .collect();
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
    x: Vec<f64>,
    y: Vec<f64>,
    s: Vec<f64>,
    pub(crate) info: SolutionInfo,
}

impl Solution {
    fn new(
        status: SolverStatus,
        Point { x, y, s }: Point,
        measures: Measures,
        mut info: SolutionInfo,
    ) -> Self {
        info.set_measures(measures);
        Self {
            status,
            x,
            y,
            s,
            info,
        }
    }

    pub fn status(&self) -> SolverStatus {
        self.status
    }

    pub fn x(&self) -> &[f64] {
        &self.x
    }

    pub fn y(&self) -> &[f64] {
        &self.y
    }

    pub fn s(&self) -> &[f64] {
        &self.s
    }

    pub fn info(&self) -> &SolutionInfo {
        &self.info
    }
}

/// Map a solution of the presolved problem back to `problem`.
pub(crate) fn expand_solution(
    problem: &Problem,
    geometry: &CompositeCone,
    presolved: &Presolved,
    reduced: Solution,
    started: Instant,
) -> Solution {
    let mut info = reduced.info;
    let Point { x, y, s } = match reduced.status {
        SolverStatus::PrimalInfeasible => {
            let y = presolved.expand_certificate(&reduced.y);
            Point::primal_infeasibility_certificate(problem, y)
        }
        SolverStatus::DualInfeasible => {
            let x = presolved.expand_ray(&reduced.x);
            Point::dual_infeasibility_certificate(problem, x)
        }
        _ => {
            let (x, y) = presolved.expand_point(&reduced.x, &reduced.y);
            let ax = matrix_mul(problem.a(), &x);
            let s = presolved.expand_s_from_ax(problem, geometry, &reduced.s, &ax);
            let measures = Measures::new(problem, &x, &y, &s, ax);
            info.set_measures(measures);
            Point { x, y, s }
        }
    };
    Solution {
        status: reduced.status,
        x,
        y,
        s,
        info: SolutionInfo {
            solve_time: started.elapsed(),
            presolve_rows_removed: presolved.rows_removed(),
            presolve_columns_removed: presolved.columns_removed(),
            ..info
        },
    }
}

/// A solution decided by presolve alone.
pub(crate) fn direct_solution(
    problem: &Problem,
    status: SolverStatus,
    point: Point,
    info: SolutionInfo,
    started: Instant,
) -> Solution {
    let measures = if status == SolverStatus::Solved {
        let ax = matrix_mul(problem.a(), &point.x);
        Measures::new(problem, &point.x, &point.y, &point.s, ax)
    } else {
        Measures::nan()
    };
    let info = SolutionInfo {
        solve_time: started.elapsed(),
        ..info
    };
    Solution::new(status, point, measures, info)
}

pub(crate) fn build_solution(
    status: SolverStatus,
    recovered: RecoveredSolution,
    info: SolutionInfo,
) -> Solution {
    Solution::new(
        status,
        Point {
            x: recovered.x,
            y: recovered.y,
            s: recovered.s,
        },
        recovered.measures,
        info,
    )
}

/// Package a certificate: the ray scaled to unit slope, the other side NaN.
pub(crate) fn build_certificate(certificate: Certificate, info: SolutionInfo) -> Solution {
    let nan = |len: usize| vec![f64::NAN; len];
    let scaled = |v: &[f64], slope: f64| v.iter().map(|e| e / slope.abs()).collect::<Vec<_>>();
    let (status, point) = match certificate {
        Certificate::Primal(ray) => (
            SolverStatus::PrimalInfeasible,
            Point {
                x: nan(ray.x.len()),
                y: scaled(&ray.y, ray.bty),
                s: nan(ray.s.len()),
            },
        ),
        Certificate::Dual(ray) => (
            SolverStatus::DualInfeasible,
            Point {
                x: scaled(&ray.x, ray.ctx),
                y: nan(ray.y.len()),
                s: scaled(&ray.s, ray.ctx),
            },
        ),
    };
    Solution::new(status, point, Measures::nan(), info)
}
