//! Public solve entry points and the state retained between solves.

use thiserror::Error;

use crate::{
    Problem, ProblemError, Settings, Solution, Update, WarmStart,
    central_path::{mehrotra::MehrotraError, state::StateError},
    cone::CompositeConeError,
    driver::{Context, Prepared},
};

/// Exceptional failures that prevent a solution object from being returned.
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum SolveError {
    #[error(transparent)]
    Problem(#[from] ProblemError),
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

/// A reusable solver for a fixed sparsity pattern and cone layout.
/// By default, all updates preserve symbolic analysis. With [`Solver::with_presolve`],
/// vector updates reuse the reduction and matrix updates rebuild it immediately.
/// A numerical fallback to the full problem may require its own symbolic analysis.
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
/// let next = solver.solve_from(first.warm_start())?;
/// assert_eq!(next.info().warm_start_used, Some(true));
/// assert_eq!(next.info().linear_algebra.symbolic_factorizations, 0);
/// # Ok(())
/// # }
/// ```
pub struct Solver {
    problem: Problem,
    settings: Settings,
    prepared: Prepared,
}

impl Solver {
    /// Prepare the problem without presolve. Set `settings.ruiz_iters = 0` to disable equilibration.
    pub fn new(problem: Problem, settings: Settings) -> Result<Self, SolveError> {
        Self::prepare(problem, settings, false)
    }

    /// Apply structural presolve before equilibration and repeat it after changes to A or P.
    pub fn with_presolve(problem: Problem, settings: Settings) -> Result<Self, SolveError> {
        Self::prepare(problem, settings, true)
    }

    fn prepare(problem: Problem, settings: Settings, presolve: bool) -> Result<Self, SolveError> {
        settings.validate()?;
        let (prepared, _) = Prepared::new(&problem, &settings, presolve)?;
        Ok(Self {
            problem,
            settings,
            prepared,
        })
    }

    /// Replace data in original coordinates and recompute Ruiz scaling.
    /// If preparation fails, the previous data and workspace remain usable.
    pub fn update(&mut self, update: Update) -> Result<(), SolveError> {
        let matrices_changed = update.p.is_some() || update.a.is_some();
        if !matrices_changed && update.b.is_none() && update.c.is_none() {
            return Ok(());
        }
        let next = self.problem.updated(update)?;
        self.prepared
            .update(&next, &self.settings, matrices_changed)?;
        self.problem = next;
        Ok(())
    }

    /// Cold solve using the prepared problem.
    pub fn solve(&mut self) -> Result<Solution, SolveError> {
        self.solve_from(None)
    }

    /// Solve from an optional warm start in original coordinates.
    pub fn solve_from(&mut self, warm_start: Option<&WarmStart>) -> Result<Solution, SolveError> {
        let ctx = Context::new(&self.problem, &self.settings, warm_start)?;
        ctx.run(&mut self.prepared, std::time::Duration::ZERO)
    }
}

/// Solve a validated conic quadratic problem. Pass `true` to run presolve.
pub fn solve(
    problem: &Problem,
    settings: &Settings,
    presolve: bool,
) -> Result<Solution, SolveError> {
    solve_from(problem, settings, None, presolve)
}

/// Solve from an optional warm start in original units. Pass `true` to run presolve.
pub fn solve_from(
    problem: &Problem,
    settings: &Settings,
    warm_start: Option<&WarmStart>,
    presolve: bool,
) -> Result<Solution, SolveError> {
    settings.validate()?;
    let ctx = Context::new(problem, settings, warm_start)?;
    let (mut prepared, presolve_time) = Prepared::new(problem, settings, presolve)?;
    ctx.run(&mut prepared, presolve_time)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cone, CscMatrix, SolverStatus};
    use approx::assert_relative_eq;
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
                        cvxopt_init,
                        ..Settings::default()
                    };
                    let solution = solve(&problem, &settings, presolve).unwrap();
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
                let fresh = solve(&problem, &settings, false).unwrap();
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
