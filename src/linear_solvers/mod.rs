//! Factorization adapters used by the optimization algorithm.

#[cfg(all(feature = "accelerate", target_os = "macos"))]
mod accelerate;
mod backend;
#[cfg(feature = "cholmod")]
mod cholmod;
mod factorization;
mod faer;
#[cfg(feature = "pardiso")]
mod pardiso;
mod refinement;

pub(crate) use factorization::Factorization;
pub(crate) use refinement::{RefinementWorkspace, refine_with};

use std::fmt;
use thiserror::Error;

use crate::Settings;

#[cfg(any(feature = "cholmod", feature = "pardiso"))]
fn library_error(error: libloading::Error) -> String {
    use std::error::Error;
    error.source().unwrap_or(&error).to_string()
}

/// Linear-system implementation used by the numerical solver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LinearSolver {
    #[default]
    Faer,
    Accelerate,
    Cholmod,
    Pardiso,
}

impl LinearSolver {
    /// Whether this build and runtime provide the selected backend.
    pub fn is_available(self) -> bool {
        match self {
            Self::Faer => true,
            #[cfg(feature = "cholmod")]
            Self::Cholmod => cholmod::available(),
            #[cfg(not(feature = "cholmod"))]
            Self::Cholmod => false,
            #[cfg(all(feature = "accelerate", target_os = "macos"))]
            Self::Accelerate => accelerate::available(),
            #[cfg(not(all(feature = "accelerate", target_os = "macos")))]
            Self::Accelerate => false,
            #[cfg(feature = "pardiso")]
            Self::Pardiso => pardiso::available(),
            #[cfg(not(feature = "pardiso"))]
            Self::Pardiso => false,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Faer => "faer",
            Self::Accelerate => "accelerate",
            Self::Cholmod => "cholmod",
            Self::Pardiso => "pardiso",
        }
    }
}

impl fmt::Display for LinearSolver {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// How KKT systems are factorized and solved.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct KktSettings {
    pub(crate) linear_solver: LinearSolver,
    pub(crate) threads: usize,
    /// Fail a solve whose refinement diverges or stalls; otherwise return the
    /// best iterate seen.
    pub(crate) strict_refinement: bool,
    /// Fold nonnegative singleton rows of `A` into the `(1,1)` block.
    pub(crate) eliminate_bound_rows: bool,
    pub(crate) refine_iters: usize,
    pub(crate) refine_tol: f64,
}

impl KktSettings {
    #[cfg(test)]
    pub(crate) fn new(linear_solver: LinearSolver) -> Self {
        Self::from(&Settings {
            linear_solver,
            ..Settings::default()
        })
    }
}

impl From<&Settings> for KktSettings {
    fn from(settings: &Settings) -> Self {
        Self {
            linear_solver: settings.linear_solver,
            threads: settings.threads,
            strict_refinement: false,
            eliminate_bound_rows: settings.eliminate_bounds,
            refine_iters: settings.refine_iters,
            refine_tol: settings.refine_tol,
        }
    }
}

/// Linear-algebra counters accumulated over one solve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LinearAlgebraStats {
    /// Symbolic analyses performed during this solve, excluding reused analyses.
    pub symbolic_factorizations: usize,
    /// Numeric factorization attempts, including failures.
    pub factorizations: usize,
    /// Initial linear solves attempted for KKT right-hand sides, including failures.
    /// Includes initialization, retries, and equality-only LSMR preconditioner
    /// applications, but excludes refinement corrections.
    pub primary_solves: usize,
    /// Correction linear solves attempted by iterative refinement, including failures.
    /// Excludes the initial solve for each right-hand side and residual evaluations.
    pub refinement_solves: usize,
    /// Iterations of the equality-only preconditioned KKT least-squares solve.
    pub lsmr_iterations: usize,
    /// Refinements that failed (strict stall/divergence, or singular).
    pub refinement_failures: usize,
}

impl LinearAlgebraStats {
    pub(crate) fn absorb(&mut self, other: Self) {
        self.symbolic_factorizations += other.symbolic_factorizations;
        self.factorizations += other.factorizations;
        self.primary_solves += other.primary_solves;
        self.refinement_solves += other.refinement_solves;
        self.lsmr_iterations += other.lsmr_iterations;
        self.refinement_failures += other.refinement_failures;
    }
}
pub(crate) fn validate_rhs(dim: usize, rhs: &[f64]) -> Result<(), LinearSystemError> {
    if rhs.len() != dim {
        return Err(LinearSystemError::InvalidRightHandSide {
            expected: dim,
            actual: rhs.len(),
        });
    }
    if !all_finite(rhs) {
        return Err(LinearSystemError::NonFiniteRightHandSide);
    }
    Ok(())
}

fn all_finite(values: &[f64]) -> bool {
    // Scan the full slice so the compiler can vectorize the finite checks.
    values.iter().fold(true, |finite, x| finite & x.is_finite())
}

fn validate_solution(solution: &[f64]) -> Result<(), LinearSystemError> {
    if !all_finite(solution) {
        return Err(LinearSystemError::Singular);
    }
    Ok(())
}

#[derive(Clone, Debug, Error, PartialEq)]
pub(crate) enum LinearSystemError {
    #[error("linear-system backend unavailable: {0}")]
    Unavailable(String),
    #[error("linear-system matrix must be square, received {rows} by {columns}")]
    NotSquare { rows: usize, columns: usize },
    #[error("linear-system matrix must not be empty")]
    Empty,
    #[error("linear-system matrix must store only its upper triangle")]
    NotUpperTriangle,
    #[error("linear-system matrix is singular")]
    Singular,
    #[error("iterative refinement diverged (best backward error {0:.1e})")]
    RefinementDiverged(f64),
    #[error("linear-system factorization failed: {0}")]
    Factorization(String),
    #[error("right-hand side must have length {expected}, received {actual}")]
    InvalidRightHandSide { expected: usize, actual: usize },
    #[error("right-hand side must contain only finite values")]
    NonFiniteRightHandSide,
    #[error("linear-system solution must have length {expected}, received {actual}")]
    InvalidSolutionDimension { expected: usize, actual: usize },
}

impl LinearSystemError {
    /// Failures eligible for retry with different numerical solve parameters.
    pub(crate) fn is_numerical(&self) -> bool {
        match self {
            Self::Singular
            | Self::RefinementDiverged(_)
            | Self::Factorization(_)
            | Self::NonFiniteRightHandSide => true,
            Self::Unavailable(_)
            | Self::NotSquare { .. }
            | Self::Empty
            | Self::NotUpperTriangle
            | Self::InvalidRightHandSide { .. }
            | Self::InvalidSolutionDimension { .. } => false,
        }
    }
}
