//! Public solve entry points.

use crate::{
    Problem, Settings, Solution, WarmStart,
    central_path::{mehrotra::MehrotraError, state::StateError},
    cone::CompositeConeError,
    driver::Context,
    io::progress::ProgressReporter,
};
use thiserror::Error;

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
    Context::new(problem, settings, warm_start).run(log)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cone, CscMatrix, SolverStatus};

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
}
