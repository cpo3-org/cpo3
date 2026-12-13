//! Homogeneous state and spherical normalization.

use crate::linear_algebra::dot;
use thiserror::Error;

use super::resolvent::TrialPoint;
use crate::{
    Problem,
    cone::{CompositeCone, CompositeConeError, INTERIOR_FLOOR},
};

#[derive(Clone, Debug, Error, PartialEq)]
pub(crate) enum StateError {
    #[error("homogeneous {variable} has length {actual}, expected {expected}")]
    IncorrectLength {
        variable: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("homogeneous state entries must be finite")]
    NonFiniteState,
    #[error("homogeneous tau must be finite and strictly positive")]
    NonPositiveTau,
    #[error("{variable} is not in the relative interior of its cone")]
    NonInteriorPoint { variable: &'static str },
    #[error(transparent)]
    CompositeCone(#[from] CompositeConeError),
    #[error("an embedding calculation produced a non-finite value")]
    NonFiniteResult,
}

impl StateError {
    /// Failures of the arithmetic on an iterate, as opposed to an invalid
    /// state layout (a bug).
    pub(crate) fn is_breakdown(&self) -> bool {
        match self {
            Self::NonFiniteState
            | Self::NonPositiveTau
            | Self::NonInteriorPoint { .. }
            | Self::NonFiniteResult => true,
            Self::CompositeCone(error) => error.is_breakdown(),
            Self::IncorrectLength { .. } => false,
        }
    }
}

/// Embedding point u = (x, y, τ), with x and y stored in one buffer.
/// A trial can have τ = 0. Accepted states require τ > 0.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct EmbeddingPoint {
    pub(super) xy: Vec<f64>,
    pub(super) x_len: usize,
    pub(super) tau: f64,
}

impl EmbeddingPoint {
    pub(super) fn x(&self) -> &[f64] {
        &self.xy[..self.x_len]
    }

    pub(super) fn y(&self) -> &[f64] {
        &self.xy[self.x_len..]
    }

    fn y_mut(&mut self) -> &mut [f64] {
        &mut self.xy[self.x_len..]
    }
}

/// The current embedding point and its slack.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct State {
    pub(super) embedding: EmbeddingPoint,
    s: Vec<f64>,
}

impl State {
    pub(crate) fn new(x: Vec<f64>, s: Vec<f64>, y: Vec<f64>, tau: f64) -> Result<Self, StateError> {
        let x_len = x.len();
        let mut xy = x;
        xy.extend(y);
        Self::from_parts(EmbeddingPoint { xy, x_len, tau }, s)
    }

    /// Adopt an accepted KKT point and floor its cone components in place.
    fn from_step(
        embedding: EmbeddingPoint,
        s: Vec<f64>,
        geometry: &CompositeCone,
    ) -> Result<Self, StateError> {
        let mut state = Self::from_parts(embedding, s)?;
        geometry.floor_interior(&mut state.s, state.embedding.y_mut());
        Ok(state)
    }

    fn from_parts(embedding: EmbeddingPoint, s: Vec<f64>) -> Result<Self, StateError> {
        if !embedding.tau.is_finite() || embedding.tau <= 0.0 {
            return Err(StateError::NonPositiveTau);
        }
        if !embedding.xy.iter().chain(&s).all(|value| value.is_finite()) {
            return Err(StateError::NonFiniteState);
        }
        Ok(Self { embedding, s })
    }

    /// Overwrite this state with `other`, reusing its buffers.
    pub(crate) fn assign_from(&mut self, other: &Self) {
        self.embedding.xy.clone_from(&other.embedding.xy);
        self.embedding.x_len = other.embedding.x_len;
        self.embedding.tau = other.embedding.tau;
        self.s.clone_from(&other.s);
    }

    pub(crate) fn x(&self) -> &[f64] {
        self.embedding.x()
    }

    pub(crate) fn s(&self) -> &[f64] {
        &self.s
    }

    pub(crate) fn y(&self) -> &[f64] {
        self.embedding.y()
    }

    pub(crate) fn tau(&self) -> f64 {
        self.embedding.tau
    }

    /// Move a fraction `alpha` toward the trial, reusing its buffers for the next iterate.
    pub(super) fn step_toward(
        &self,
        trial: TrialPoint,
        alpha: f64,
        geometry: &CompositeCone,
    ) -> Result<Self, StateError> {
        let mut embedding = trial.embedding;
        let (x_next, y_next) = embedding.xy.split_at_mut(embedding.x_len);
        let mut s_next = trial.s;

        interpolate(self.x(), x_next, alpha);
        interpolate(self.s(), &mut s_next, alpha);
        interpolate(self.y(), y_next, alpha);
        embedding.tau = damped_tau(self.tau(), embedding.tau, alpha)?;

        Self::from_step(embedding, s_next, geometry)
    }

    /// Normalize all homogeneous coordinates using the floored sphere norm.
    /// Validate the scale before mutating so failure leaves the state intact.
    // Paper: eq:iterate_normalisation; scale s along with u = (x, y, tau).
    pub(crate) fn normalize_sphere(&mut self, cg: &CompositeCone) -> Result<(), StateError> {
        let nu = cg.barrier_parameter();
        let embedding = &mut self.embedding;
        let norm = faer::ColRef::from_slice(&embedding.xy)
            .norm_l2()
            .hypot(embedding.tau);
        let scale = if norm.is_infinite() {
            // Preserve representable normalized coordinates even if the norm
            // exceeds f64::MAX. This exceptional path needs scaled squares.
            let maximum = faer::ColRef::from_slice(&embedding.xy)
                .norm_max()
                .max(embedding.tau);
            let sum = embedding
                .xy
                .iter()
                .map(|v| (v / maximum).powi(2))
                .sum::<f64>()
                + (embedding.tau / maximum).powi(2);
            ((nu as f64 + 1.0) / sum).sqrt() / maximum
        } else {
            (nu as f64 + 1.0).sqrt() / norm.max(1e-15_f64.sqrt())
        };
        if !scale.is_finite() || scale <= 0.0 {
            return Err(StateError::NonFiniteResult);
        }
        if !(embedding.tau * scale).is_finite()
            || !embedding
                .xy
                .iter()
                .chain(&self.s)
                .fold(true, |finite, value| finite & (value * scale).is_finite())
        {
            return Err(StateError::NonFiniteResult);
        }
        crate::linear_algebra::scale(&mut embedding.xy, scale);
        crate::linear_algebra::scale(&mut self.s, scale);
        cg.floor_interior(&mut self.s, embedding.y_mut());
        embedding.tau = (embedding.tau * scale).max(INTERIOR_FLOOR);
        Ok(())
    }

    /// Duality measure `mu = <s, y> / nu`, zero when the cone has no barrier.
    pub(crate) fn duality_measure(&self, geometry: &CompositeCone) -> f64 {
        let nu = geometry.barrier_parameter();
        if nu == 0 {
            return 0.0;
        }
        dot(&self.s, self.y()) / nu as f64
    }

    pub(crate) fn validate(
        &self,
        problem: &Problem,
        geometry: &CompositeCone,
    ) -> Result<(), StateError> {
        if self.x().len() != problem.variable_count() {
            return Err(StateError::IncorrectLength {
                variable: "x",
                expected: problem.variable_count(),
                actual: self.x().len(),
            });
        }
        if self.s.len() != problem.constraint_count() {
            return Err(StateError::IncorrectLength {
                variable: "s",
                expected: problem.constraint_count(),
                actual: self.s.len(),
            });
        }
        if self.y().len() != problem.constraint_count() {
            return Err(StateError::IncorrectLength {
                variable: "y",
                expected: problem.constraint_count(),
                actual: self.y().len(),
            });
        }
        if !geometry.is_primal_interior(&self.s)? {
            return Err(StateError::NonInteriorPoint { variable: "s" });
        }
        if !geometry.is_dual_interior(self.y())? {
            return Err(StateError::NonInteriorPoint { variable: "y" });
        }
        Ok(())
    }
}

fn interpolate(current: &[f64], target: &mut [f64], alpha: f64) {
    for (&current, target) in current.iter().zip(target) {
        *target = alpha.mul_add(*target - current, current);
    }
}

fn damped_tau(current: f64, target: f64, alpha: f64) -> Result<f64, StateError> {
    let tau = current + alpha * (target - current);
    // Check before flooring, since max would mask a NaN.
    if !tau.is_finite() {
        return Err(StateError::NonFiniteResult);
    }
    Ok(tau.max(INTERIOR_FLOOR))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Cone;

    #[test]
    fn damped_tau_handles_zero_candidates_and_rejects_nonfinite_updates() {
        assert!((damped_tau(1.0, 0.0, 0.99).unwrap() - 0.01).abs() < 1e-15);
        assert_eq!(damped_tau(INTERIOR_FLOOR, 0.0, 0.99), Ok(INTERIOR_FLOOR));
        assert_eq!(damped_tau(1.0, 0.0, 1.0), Ok(INTERIOR_FLOOR));
        for candidate in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                damped_tau(1.0, candidate, 0.99),
                Err(StateError::NonFiniteResult)
            );
        }
    }

    #[test]
    fn constructors_validate_before_flooring() {
        let geometry = crate::cone::test_geometry(vec![Cone::Nonnegative(1)]);
        for (x, s, y, tau, error) in [
            (0.0, 0.0, 0.0, 0.0, StateError::NonPositiveTau),
            (0.0, 0.0, 0.0, f64::NAN, StateError::NonPositiveTau),
            (0.0, 0.0, 0.0, f64::INFINITY, StateError::NonPositiveTau),
            (f64::INFINITY, 0.0, 0.0, 1.0, StateError::NonFiniteState),
            (0.0, f64::NAN, 0.0, 1.0, StateError::NonFiniteState),
            (0.0, 0.0, f64::NAN, 1.0, StateError::NonFiniteState),
        ] {
            assert_eq!(
                State::new(vec![x], vec![s], vec![y], tau),
                Err(error.clone())
            );
            assert_eq!(
                State::from_step(
                    EmbeddingPoint {
                        xy: vec![x, y],
                        x_len: 1,
                        tau
                    },
                    vec![s],
                    &geometry
                ),
                Err(error)
            );
        }
        let initial = State::new(vec![0.0], vec![0.0], vec![0.0], 1.0).unwrap();
        assert_eq!((initial.s(), initial.y()), (&[0.0][..], &[0.0][..]));
        let embedding = EmbeddingPoint {
            xy: vec![0.0; 2],
            x_len: 1,
            tau: 1.0,
        };
        let accepted = State::from_step(embedding, vec![0.0], &geometry).unwrap();
        assert_eq!(accepted.s(), [INTERIOR_FLOOR]);
        assert_eq!(accepted.y(), [INTERIOR_FLOOR]);
    }

    #[test]
    fn sphere_projection_preserves_the_projective_solution_and_cone_geometry() {
        let problem = test_problem();
        let geometry = CompositeCone::new(&problem).unwrap();
        let original = State::new(vec![3.0, -4.0], vec![0.0, 7.0], vec![-2.0, 5.0], 0.5).unwrap();
        let mut state = original.clone();
        state.normalize_sphere(&geometry).unwrap();
        let norm_squared =
            dot(state.x(), state.x()) + dot(state.y(), state.y()) + state.tau().powi(2);
        assert!((norm_squared - (geometry.barrier_parameter() + 1) as f64).abs() < 1e-14);
        for (before, after) in original
            .x()
            .iter()
            .chain(original.y())
            .chain(original.s())
            .zip(state.x().iter().chain(state.y()).chain(state.s()))
        {
            assert!((before / original.tau() - after / state.tau()).abs() < 1e-13);
        }
        let old_gap = original.duality_measure(&geometry) / original.tau().powi(2);
        let new_gap = state.duality_measure(&geometry) / state.tau().powi(2);
        assert!((old_gap - new_gap).abs() < 1e-12);
        state.validate(&problem, &geometry).unwrap();
    }

    #[test]
    fn sphere_projection_handles_extreme_scales_and_the_norm_floor() {
        let geometry = crate::cone::test_geometry(vec![Cone::Zero(2), Cone::Nonnegative(1)]);
        let mut underflow = State::new(
            vec![1e300, 1e-300],
            vec![0.0, 0.0, 1e-300],
            vec![-1e-300, 1e-300, 1e-300],
            1e-300,
        )
        .unwrap();
        underflow.normalize_sphere(&geometry).unwrap();
        assert_eq!(underflow.x()[1], 0.0);
        assert_eq!(underflow.s(), [0.0, 0.0, INTERIOR_FLOOR]);
        assert_eq!(underflow.y(), [0.0, 0.0, INTERIOR_FLOOR]);
        assert_eq!(underflow.tau(), INTERIOR_FLOOR);

        let unconstrained = crate::cone::test_geometry(vec![]);
        let mut tiny = State::new(vec![], vec![], vec![], 1e-300).unwrap();
        tiny.normalize_sphere(&unconstrained).unwrap();
        assert_eq!(tiny.tau(), INTERIOR_FLOOR);
        for magnitude in [1e-7, 1.0, 1e300] {
            let mut state =
                State::new(vec![3.0 * magnitude], vec![], vec![], 4.0 * magnitude).unwrap();
            state.normalize_sphere(&unconstrained).unwrap();
            assert!((state.x()[0] - 0.6).abs() < 1e-14);
            assert!((state.tau() - 0.8).abs() < 1e-14);
        }
    }

    #[test]
    fn overflowing_slack_scaling_leaves_the_state_unchanged() {
        let geometry = crate::cone::test_geometry(vec![Cone::Nonnegative(1)]);
        let original = State::new(vec![], vec![1e308], vec![1e-300], 1e-300).unwrap();
        let mut state = original.clone();
        assert!(state.normalize_sphere(&geometry).is_err());
        assert_eq!(state, original);
    }

    fn test_problem() -> Problem {
        Problem::new(
            Some(crate::linear_algebra::test_matrix(2, 2, vec![2.0, 0.5, 0.5, 1.0]).unwrap()),
            vec![0.5, -1.0],
            crate::linear_algebra::test_matrix(2, 2, vec![1.0, -2.0, 3.0, 0.25]).unwrap(),
            vec![1.5, -0.75],
            vec![Cone::Zero(1), Cone::Nonnegative(1)],
        )
        .unwrap()
    }
}
