//! Backend-owned factorization and feedback from shared iterative refinement.

use super::LinearSystemError;
use crate::CscMatrix;

pub(super) trait LinearSolverBackend {
    /// Analyze the sparsity pattern once. Each row has an expected pivot sign
    /// (+1 or -1) in assembled order, including any cone expansion rows.
    /// The backend applies its own permutation to these signs.
    fn analyze(
        matrix: CscMatrix,
        variable_positions: &[usize],
        signs: &[i8],
        threads: usize,
    ) -> Result<Self, LinearSystemError>
    where
        Self: Sized;

    /// Clear per-solve regularization while retaining the symbolic analysis.
    fn reset_regularization(&mut self);

    /// Factor the current matrix using the backend's stabilization strategy.
    /// Entries follow the order of `variable_positions` supplied to `analyze`.
    fn factorize(&mut self, entries: &[f64]) -> Result<(), LinearSystemError>;

    /// Apply the current factors to one or more column-major right-hand sides.
    fn solve_in_place(&mut self, rhs: &mut [f64], columns: usize) -> Result<(), LinearSystemError>;

    /// Observe one right-hand side after shared refinement. The caller owns
    /// the retry budget and decides whether a requested retry is available.
    fn observe_refinement(&mut self, _report: &RefinementReport) -> RefinementAction {
        RefinementAction::Accept
    }
}

/// Backward errors are measured against the original shifted KKT system.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct RefinementReport {
    pub(super) initial_error: f64,
    /// Error at the last evaluated iterate, before any best-iterate fallback.
    pub(super) final_error: f64,
    /// Number of correction solves, excluding the initial solve.
    pub(super) iterations: usize,
    pub(super) status: RefinementStatus,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RefinementStatus {
    Converged,
    Stalled,
    Diverged,
    IterationLimit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub(super) enum RefinementAction {
    /// Keep the shared refinement loop's outcome, including any error.
    Accept,
    /// Request a fresh factorization of the same system and a retry.
    Refactor,
}
