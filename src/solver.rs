//! Public solve entry points and the state retained between solves.

use thiserror::Error;

use crate::{
    Point, Problem, ProblemError, Settings, Solution, Update,
    central_path::{mehrotra::MehrotraError, state::StateError},
    cone::CompositeConeError,
    driver::{Context, Workspace},
};

/// Exceptional failures that prevent a solution object from being returned.
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum SolveError {
    #[error(transparent)]
    Problem(#[from] ProblemError),
    #[error("invalid solver setting: {0}")]
    InvalidSetting(&'static str),
    #[error("numerical solver failure: {0}")]
    Numerical(String),
}

impl From<CompositeConeError> for SolveError {
    fn from(error: CompositeConeError) -> Self {
        Self::Numerical(error.to_string())
    }
}

impl From<StateError> for SolveError {
    fn from(error: StateError) -> Self {
        Self::Numerical(error.to_string())
    }
}

impl From<MehrotraError> for SolveError {
    fn from(error: MehrotraError) -> Self {
        Self::Numerical(error.to_string())
    }
}

/// A reusable solver for a fixed sparsity pattern and cone layout.
/// Updates preserve the symbolic analysis and recompute Ruiz scaling.
/// Only the one-shot functions [`solve`] and [`solve_from`] run presolve.
///
/// ```
/// # use cpo3::{Solver, Problem, Update, Settings, Cone, CscMatrix};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # let problem = Problem::new(None, vec![-1.0], CscMatrix::identity(1)?,
/// #     vec![1.0], vec![Cone::Nonnegative(1)])?;
/// let mut solver = Solver::new(problem, Settings::default())?;
/// let first = solver.solve()?;
/// assert_eq!(first.info().linear_algebra.symbolic_factorizations, 1);
/// solver.update(Update { b: Some(vec![1.01]), ..Default::default() })?;
/// let start = first.point().ok_or("expected a solution point")?;
/// let next = solver.solve_from(start)?;
/// assert_eq!(next.info().warm_start_used, Some(true));
/// assert_eq!(next.info().linear_algebra.symbolic_factorizations, 0);
/// # Ok(())
/// # }
/// ```
pub struct Solver {
    problem: Problem,
    settings: Settings,
    workspace: Workspace,
}

impl Solver {
    /// Prepare the problem using the same settings for construction and updates.
    pub fn new(problem: Problem, settings: Settings) -> Result<Self, SolveError> {
        settings.validate()?;
        let workspace = Workspace::new(&problem, &settings)?;
        Ok(Self {
            problem,
            settings,
            workspace,
        })
    }

    /// Replace data in original coordinates and recompute Ruiz scaling.
    /// Construct a new solver if a new nonzero in b falls outside the
    /// chordal extension of a decomposed PSD block.
    /// If preparation fails, the previous data and workspace remain usable.
    pub fn update(&mut self, update: Update) -> Result<(), SolveError> {
        let matrices_changed = update.p.is_some() || update.a.is_some();
        if !matrices_changed && update.b.is_none() && update.c.is_none() {
            return Ok(());
        }
        let next = self.problem.updated(update)?;
        self.workspace
            .update(&next, &self.settings, matrices_changed)?;
        self.problem = next;
        Ok(())
    }

    /// Cold solve using the prepared problem.
    pub fn solve(&mut self) -> Result<Solution, SolveError> {
        Context::new(&self.problem, &self.settings, None).run(&mut self.workspace)
    }

    /// Solve from a warm start in original coordinates.
    pub fn solve_from(&mut self, warm_start: &Point) -> Result<Solution, SolveError> {
        validate_warm_start(&self.problem, warm_start)?;
        Context::new(&self.problem, &self.settings, Some(warm_start)).run(&mut self.workspace)
    }
}

/// Solve a problem with presolve. Use [`Solver`] to skip presolve.
pub fn solve(problem: &Problem, settings: &Settings) -> Result<Solution, SolveError> {
    settings.validate()?;
    Context::new(problem, settings, None).run_once()
}

/// Solve with presolve from a warm start in the original problem coordinates.
pub fn solve_from(
    problem: &Problem,
    settings: &Settings,
    warm_start: &Point,
) -> Result<Solution, SolveError> {
    settings.validate()?;
    validate_warm_start(problem, warm_start)?;
    Context::new(problem, settings, Some(warm_start)).run_once()
}

fn validate_warm_start(problem: &Problem, warm: &Point) -> Result<(), SolveError> {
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
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cone, CscMatrix, SolverStatus};
    use approx::assert_relative_eq;
    /// min -sum(x) subject to ‖x‖ <= 1, with optimum x = 1 / sqrt(dim).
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
    fn small_sdp_recovers_the_primal_and_dual_optima() {
        use std::f64::consts::SQRT_2;

        // min t subject to S = [[t, 1], [1, 2]] ⪰ 0. The Schur complement
        // gives t* = 1/2. Stationarity fixes Y₀₀ = 1, and S Y = 0 fixes the rest.
        let problem = Problem::new(
            None,
            vec![1.0],
            CscMatrix::from_triplets(3, 1, vec![0], vec![0], vec![-1.0]).unwrap(),
            vec![0.0, SQRT_2, 2.0],
            vec![Cone::PositiveSemidefinite(2)],
        )
        .unwrap();
        for linear_solver in [
            crate::LinearSolver::Faer,
            crate::LinearSolver::Accelerate,
            crate::LinearSolver::Cholmod,
            crate::LinearSolver::Pardiso,
        ]
        .into_iter()
        .filter(|s| s.is_available())
        {
            for presolve in [false, true] {
                let settings = Settings {
                    linear_solver,
                    ..Settings::default()
                };
                let sol = if presolve {
                    solve(&problem, &settings).unwrap()
                } else {
                    Solver::new(problem.clone(), settings)
                        .unwrap()
                        .solve()
                        .unwrap()
                };
                let info = sol.info();
                assert_eq!(
                    sol.status(),
                    SolverStatus::Solved,
                    "{linear_solver:?}, presolve={presolve}"
                );
                if !presolve {
                    assert!(info.linear_algebra.factorizations > 0);
                }
                assert!((sol.x()[0] - 0.5).abs() < 1e-7);
                assert!((info.pobj - 0.5).abs() < 1e-7 && (info.dobj - 0.5).abs() < 1e-7);
                for (s, expected) in sol.s().iter().zip([0.5, SQRT_2, 2.0]) {
                    assert!((s - expected).abs() < 1e-7);
                }
                for (y, expected) in sol.y().iter().zip([1.0, -0.5 * SQRT_2, 0.25]) {
                    assert!((y - expected).abs() < 1e-4);
                }
            }
        }
    }

    #[test]
    fn second_order_cones_solve_with_sparse_and_dense_affine_maps() {
        // Rotating the 2D ball preserves its optimum and fills both tail rows.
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
            for cvxopt_init in [false, true] {
                let settings = Settings {
                    cvxopt_init,
                    ..Settings::default()
                };
                let solution = Solver::new(problem.clone(), settings)
                    .unwrap()
                    .solve()
                    .unwrap();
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

    #[test]
    fn update_preserves_the_problem_error() {
        let mut solver = Solver::new(ball(2), Settings::default()).unwrap();
        let result = solver.update(Update {
            a: Some(CscMatrix::zeros(3, 2).unwrap()),
            ..Update::default()
        });
        assert_eq!(
            result,
            Err(SolveError::Problem(ProblemError::PatternMismatch("A")))
        );
    }

    #[test]
    fn reuse_matches_cold_solves_after_soc_updates() {
        for dim in [2, 12] {
            let settings = Settings {
                cvxopt_init: true,
                ..Settings::default()
            };
            let mut problem = ball(dim);
            let mut solver = Solver::new(problem.clone(), settings.clone()).unwrap();
            let first = solver.solve().unwrap();
            assert_eq!(first.info().linear_algebra.symbolic_factorizations, 1);

            for scale in [2.0, 0.5, 1.0] {
                let mut a = problem.a().clone();
                a.values_mut().fill(-scale);
                let mut b = problem.b().to_vec();
                b[0] = 3.0 * scale;
                let c = vec![-scale; dim];
                solver
                    .update(Update {
                        a: Some(a.clone()),
                        b: Some(b.clone()),
                        c: Some(c.clone()),
                        ..Update::default()
                    })
                    .unwrap();
                problem = Problem::new(None, c, a, b, problem.cones().to_vec()).unwrap();
                let fresh = Solver::new(problem.clone(), settings.clone())
                    .unwrap()
                    .solve()
                    .unwrap();
                let reused = solver.solve().unwrap();
                assert_eq!(reused.status(), SolverStatus::Solved);
                assert_eq!(reused.info().iters, fresh.info().iters);
                assert_eq!(reused.info().linear_algebra.symbolic_factorizations, 0);
                assert_eq!(
                    reused.info().linear_algebra.factorizations,
                    fresh.info().linear_algebra.factorizations
                );
                assert_relative_eq!(reused.x(), fresh.x(), epsilon = 1e-10);
                assert_relative_eq!(reused.y(), fresh.y(), epsilon = 1e-10);
                assert_relative_eq!(reused.s(), fresh.s(), epsilon = 1e-10);
            }
        }
    }
}
