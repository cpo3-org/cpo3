//! Modified Mehrotra iteration (`alg:ipm`, `subsec:mehrotra` in the paper).
//!
//! A step forms the cone scaling H_k with H_k y_k = s_k (diag(s_k / y_k) on the
//! nonnegative orthant), shares one shifted KKT factorization,
//! probes with target zero, then solves at sigma * mu_k with the full predictor
//! as surrogate and the second-order complementarity correction. The centering
//! rule is sigma = (1 - alpha_affine)^3. Numerical retries wrap this same step.

use thiserror::Error;

use super::{
    kkt_solver::KktCache,
    resolvent::{Resolvent, ResolventError},
    state::{State, StateError},
};

use crate::{
    Problem,
    cone::{CompositeCone, CompositeConeError, ConeScaling, StepFractions},
    linear_solvers::KktSettings,
    settings::Settings,
};

#[derive(Clone, Debug, Error, PartialEq)]
pub(crate) enum MehrotraError {
    #[error(transparent)]
    State(#[from] StateError),
    #[error(transparent)]
    CompositeCone(#[from] CompositeConeError),
    #[error(transparent)]
    Resolvent(#[from] ResolventError),
    #[error("the duality measure {0} must be finite")]
    InvalidDualityMeasure(f64),
}

impl MehrotraError {
    /// Failures eligible for another step with a larger diagonal clamp.
    fn is_numerical(&self) -> bool {
        match self {
            Self::Resolvent(error) => error.is_numerical(),
            Self::State(_) | Self::CompositeCone(_) | Self::InvalidDualityMeasure(_) => false,
        }
    }

    /// Failures of the arithmetic, after which the solve stops with its best
    /// iterate. The others (an unavailable backend, invalid dimensions) are
    /// returned as errors.
    pub(crate) fn is_breakdown(&self) -> bool {
        match self {
            Self::Resolvent(error) => error.is_numerical(),
            Self::State(error) => error.is_breakdown(),
            Self::CompositeCone(error) => error.is_breakdown(),
            Self::InvalidDualityMeasure(_) => true,
        }
    }
}

/// One accepted outer iterate and the scalars that produced it.
pub(crate) struct Step {
    pub(crate) state: State,
    pub(crate) parameters: StepParameters,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct StepParameters {
    pub(crate) sigma: f64,
    pub(crate) alpha_affine: f64,
    pub(crate) alpha: f64,
}

/// One outer iteration, sharing a factorization unless a numerical retry is needed.
pub(crate) fn predictor_corrector_step(
    problem: &Problem,
    geometry: &CompositeCone,
    state: &State,
    kkt: &KktSettings,
    settings: &Settings,
    cache: &mut KktCache,
) -> Result<Step, MehrotraError> {
    debug_assert!(geometry.barrier_parameter() > 0);
    // Complementarity in the current spherical coordinates.
    let mu_k = state.duality_measure(geometry);
    if !mu_k.is_finite() {
        return Err(MehrotraError::InvalidDualityMeasure(mu_k));
    }
    // Near the cone boundary, cancellation in sᵀy can erase a positive KKT shift.
    let mu_k = f64::max(mu_k, f64::EPSILON);
    debug_assert_eq!(state.x().len(), problem.variable_count());
    let scaling = geometry.scaling(state.s(), state.y())?;
    with_clamp_retries(kkt, mu_k, cache, |kkt, cache| {
        let mut resolvent = Resolvent::factor(problem, state, &scaling, mu_k, kkt, cache)?;

        let (predictor, ds_p, dy_p) = resolvent
            .solve_trial(&state.embedding, 0.0, None)?
            .into_steps(state);
        let alpha_affine = step_size(state, geometry, &ds_p, &dy_p, StepFractions::UNIT)?;
        let sigma = (1.0 - alpha_affine).powi(3);

        let delta = second_order_correction(&scaling, state, &ds_p, &dy_p);
        let corrector = resolvent.solve_trial(&predictor, sigma * mu_k, Some(delta))?;
        let ds_c = step_to(state.s(), &corrector.s);
        let dy_c = step_to(state.y(), corrector.embedding.y());
        let step_fractions = StepFractions {
            default: settings.step_fraction,
            second_order: settings.soc_step_fraction,
        };
        let alpha = step_size(state, geometry, &ds_c, &dy_c, step_fractions)?;
        let next_state = state.step_toward(corrector, alpha, geometry)?;
        Ok(Step {
            state: next_state,
            parameters: StepParameters {
                sigma,
                alpha_affine,
                alpha,
            },
        })
    })
}

fn step_to(current: &[f64], trial: &[f64]) -> Vec<f64> {
    trial
        .iter()
        .zip(current)
        .map(|(trial, current)| trial - current)
        .collect()
}

fn step_size(
    state: &State,
    geometry: &CompositeCone,
    ds: &[f64],
    dy: &[f64],
    step_fractions: StepFractions,
) -> Result<f64, CompositeConeError> {
    let p_step = geometry.step_length(state.s(), ds, step_fractions)?;
    let d_step = geometry.step_length(state.y(), dy, step_fractions)?;
    let alpha = f64::min(p_step, d_step);
    Ok(alpha)
}

fn second_order_correction(
    scaling: &ConeScaling<'_>,
    state: &State,
    ds: &[f64],
    dy: &[f64],
) -> Vec<f64> {
    let mut delta = vec![-0.0; dy.len()];
    scaling.correction(state.y(), ds, dy, &mut delta);
    delta
}

/// Retry numerical failures with a larger diagonal clamp, keeping K(mu)
/// as the target. Accepted steps adjust the clamp using refinement diagnostics;
/// a numerical retry prevents immediate relaxation.
fn with_clamp_retries<T>(
    kkt: &KktSettings,
    mu: f64,
    cache: &mut KktCache,
    mut attempt: impl FnMut(&KktSettings, &mut KktCache) -> Result<T, MehrotraError>,
) -> Result<T, MehrotraError> {
    let starting_floor = cache.clamp.start_step(kkt.diagonal_floor);
    let before = cache.stats();
    let mut trial = *kkt;
    trial.strict_refinement = false;
    trial.diagonal_floor = starting_floor;
    loop {
        let result = attempt(&trial, cache);
        cache.finish_step(result.is_ok());
        match result {
            Err(error) if error.is_numerical() => {
                // h_i is nonnegative at an interior point. Also account for
                // negative primal diagonals rather than assuming convex input.
                let limit = cache.nonbinding_floor_limit(mu);
                let Some(next) = cache.clamp.retry(limit) else {
                    return Err(error);
                };
                trial.diagonal_floor = next;
            }
            Ok(step) => {
                let after = cache.stats();
                cache.clamp.accepted_step(starting_floor, before, after);
                return Ok(step);
            }
            Err(error) => return Err(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cone, CscMatrix, LinearSolver};

    #[test]
    fn predictor_corrector_step_matches_scalar_qp() {
        // Minimize x²/2 subject to x + s = 0, s ≥ 0.
        let identity = CscMatrix::identity(1).unwrap();
        let problem = Problem::new(
            Some(identity.clone()),
            vec![0.0],
            identity,
            vec![0.0],
            vec![Cone::Nonnegative(1)],
        )
        .unwrap();
        let geometry = CompositeCone::new(&problem).unwrap();
        let state = State::new(vec![6.0], vec![1.0], vec![1.0], 3.0).unwrap();
        let settings = Settings {
            step_fraction: 0.5,
            ..Settings::default()
        };
        let mut cache = KktCache::new();
        let step = predictor_corrector_step(
            &problem,
            &geometry,
            &state,
            &KktSettings::new(LinearSolver::Faer),
            &settings,
            &mut cache,
        )
        .unwrap();

        // The affine trial (x, s, y, τ) = (2, -1, 2, 4) gives α_aff = 1/2,
        // target μ = 1/8 and δ = -Δs Δy / y = 2.
        let tol = 1e-12;
        assert!((step.parameters.alpha_affine - 0.5).abs() < tol);
        assert!((step.parameters.sigma - 0.125).abs() < tol);
        assert_eq!(step.parameters.alpha, 0.5);
        assert_eq!(cache.stats().factorizations, 1);
        assert_eq!(cache.stats().primary_solves, 3);

        // Undo the half step and check the corrector point against its four equations.
        let x = 2.0 * step.state.x()[0] - state.x()[0];
        let s = 2.0 * step.state.s()[0] - state.s()[0];
        let y = 2.0 * step.state.y()[0] - state.y()[0];
        let tau = 2.0 * step.state.tau() - state.tau();
        assert!((2.0 * x + y - 7.0 / 4.0).abs() < tol);
        assert!((x - 2.0 * y + 39.0 / 8.0).abs() < tol);
        assert!((s + y - 25.0 / 8.0).abs() < tol);
        assert!(tau > 0.0 && (tau * (tau - 3.5) - x * x - 0.125).abs() < tol);
    }

    #[test]
    fn step_size_respects_each_cone_on_both_sides() {
        let geometry = crate::cone::test_geometry(vec![Cone::Nonnegative(1), Cone::SecondOrder(2)]);
        let base = vec![1.0, 2.0, 0.0];
        let state = State::new(vec![], base.clone(), base, 1.0).unwrap();
        let fractions = StepFractions {
            default: 0.75,
            second_order: 0.5,
        };
        let zero = [0.0; 3];
        // In each case one block reaches its boundary at 1/2.
        for (direction, expected) in [([-2.0, 0.0, 0.0], 0.375), ([0.0, -4.0, 0.0], 0.25)] {
            for (ds, dy) in [(&direction, &zero), (&zero, &direction)] {
                let alpha = step_size(&state, &geometry, ds, dy, fractions).unwrap();
                assert!((alpha - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn breakdowns_are_arithmetic_failures_not_invalid_layouts() {
        use crate::{central_path::kkt_solver::KktError, linear_solvers::LinearSystemError};
        let kkt = |error| MehrotraError::from(ResolventError::Kkt(KktError::LinearSystem(error)));
        for error in [
            kkt(LinearSystemError::NonFiniteRightHandSide),
            kkt(LinearSystemError::Singular),
            kkt(LinearSystemError::RefinementDiverged(1.0)),
            MehrotraError::from(ResolventError::InvalidTauPolynomial),
            MehrotraError::State(StateError::NonFiniteResult),
            MehrotraError::State(StateError::NonPositiveTau),
            MehrotraError::State(StateError::NonInteriorPoint { variable: "s" }),
            MehrotraError::CompositeCone(CompositeConeError::NonFiniteInput { argument: "s" }),
            MehrotraError::InvalidDualityMeasure(f64::NAN),
        ] {
            assert!(error.is_breakdown(), "{error:?}");
        }
        for error in [
            kkt(LinearSystemError::Unavailable("pardiso".into())),
            kkt(LinearSystemError::InvalidRightHandSide {
                expected: 1,
                actual: 2,
            }),
            MehrotraError::State(StateError::IncorrectLength {
                variable: "x",
                expected: 1,
                actual: 2,
            }),
            MehrotraError::CompositeCone(CompositeConeError::UnsupportedCone {
                block: 0,
                name: "psd",
            }),
        ] {
            assert!(!error.is_breakdown(), "{error:?}");
        }
    }

    #[test]
    fn clamp_retries_only_numerical_errors_and_stops_at_the_limit() {
        let settings = KktSettings::new(LinearSolver::Faer);
        for (error, expected_final_floor) in [
            (
                MehrotraError::from(ResolventError::InvalidTauPolynomial),
                1e-4,
            ),
            (
                MehrotraError::State(StateError::NonFiniteResult),
                settings.diagonal_floor,
            ),
        ] {
            let mut floor = 0.0;
            let result: Result<(), _> =
                with_clamp_retries(&settings, 1e-14, &mut KktCache::new(), |trial, _| {
                    assert!(trial.diagonal_floor > floor);
                    floor = trial.diagonal_floor;
                    Err(error.clone())
                });
            assert_eq!(result, Err(error));
            assert_eq!(floor, expected_final_floor);
        }
    }
}
