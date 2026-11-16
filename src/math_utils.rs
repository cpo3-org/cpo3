//! Small numerical helpers shared across the solver.

/// Euclidean (L2) norm of `x`.
pub(crate) fn norm(x: &[f64]) -> f64 {
    faer::ColRef::from_slice(x).norm_l2()
}
