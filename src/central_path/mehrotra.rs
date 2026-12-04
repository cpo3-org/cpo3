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
    #[error("the duality measure {0} must be finite and strictly positive")]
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
    if !mu_k.is_finite() || mu_k <= 0.0 {
        return Err(MehrotraError::InvalidDualityMeasure(mu_k));
    }
    debug_assert_eq!(state.x().len(), problem.variable_count());
    let scaling = geometry.scaling(state.s(), state.y())?;
    with_clamp_retries(kkt, mu_k, cache, |kkt, cache| {
        let mut resolvent = Resolvent::factor(problem, state, &scaling, mu_k, kkt, cache)?;

        let (predictor, ds_p, dy_p) = resolvent.solve_trial(state, 0.0, None)?.into_steps(state);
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
    use crate::{
        Cone, LinearSolver, Problem,
        central_path::resolvent::SurrogatePoint,
        linear_algebra::{dot, matrix_mul, matrix_transpose_mul},
        linear_solvers::LinearSystemError,
    };

    const TOLERANCE: f64 = 1e-12;

    #[test]
    fn adaptive_clamp_retries_then_relaxes_without_changing_mu() {
        for mu in [0.0, 1e-14, 1e-3] {
            let settings = KktSettings::new(LinearSolver::Faer);
            let mut cache = KktCache::new();
            let mut floors = Vec::new();
            with_clamp_retries(&settings, mu, &mut cache, |trial, _| {
                assert!(!trial.strict_refinement);
                floors.push(trial.diagonal_floor);
                if floors.len() < 3 {
                    Err(ResolventError::InvalidTauPolynomial.into())
                } else {
                    Ok(())
                }
            })
            .unwrap();
            assert_eq!(floors.len(), 3);
            assert!((floors[0] - 1e-12).abs() < 1e-25);
            assert!((floors[2] - 1e-10).abs() < 1e-23);
            assert_eq!(cache.clamp.floor(), floors[2]);
            with_clamp_retries(&settings, mu, &mut cache, |trial, _| {
                assert_eq!(trial.diagonal_floor, floors[2]);
                Ok(())
            })
            .unwrap();
            assert_eq!(cache.clamp.floor(), floors[2] / 10.0);
            let mut fresh = KktCache::new();
            with_clamp_retries(&settings, mu, &mut fresh, |trial, _| {
                assert_eq!(trial.diagonal_floor, 1e-12);
                Ok(())
            })
            .unwrap();
            assert_eq!(fresh.clamp.floor(), 1e-13);
        }
    }

    #[test]
    fn adaptive_clamp_is_bounded_and_skips_nonnumerical_failures() {
        let settings = KktSettings::new(LinearSolver::Faer);
        let mut cache = KktCache::new();
        let error = MehrotraError::Resolvent(LinearSystemError::Singular.into());
        let mut floors = Vec::new();
        let result: Result<(), _> = with_clamp_retries(&settings, 1e-14, &mut cache, |trial, _| {
            floors.push(trial.diagonal_floor);
            Err(error.clone())
        });
        assert_eq!(result, Err(error));
        assert_eq!(*floors.last().unwrap(), 1e-4);
        assert!(floors.len() <= 10);
        assert!(floors.windows(2).all(|w| w[1] > w[0]));
        for (error, numerical) in [
            (LinearSystemError::Singular, true),
            (LinearSystemError::RefinementDiverged(1.0), true),
            (LinearSystemError::Factorization("failed".into()), true),
            (LinearSystemError::NonFiniteRightHandSide, true),
            (
                LinearSystemError::InvalidRightHandSide {
                    expected: 2,
                    actual: 1,
                },
                false,
            ),
            (LinearSystemError::Empty, false),
        ] {
            for wrapped in [
                ResolventError::LinearSystem(error.clone()),
                ResolventError::Kkt(crate::central_path::kkt_solver::KktError::LinearSystem(
                    error.clone(),
                )),
            ] {
                let error = MehrotraError::Resolvent(wrapped);
                let mut count = 0;
                let result = with_clamp_retries(&settings, 1e-14, &mut KktCache::new(), |_, _| {
                    count += 1;
                    if count == 1 {
                        Err(error.clone())
                    } else {
                        Ok(())
                    }
                });
                assert_eq!(count, if numerical { 2 } else { 1 }, "{error:?}");
                assert_eq!(result, if numerical { Ok(()) } else { Err(error) });
            }
        }
    }

    #[test]
    fn finite_inaccurate_refinement_retains_clamp_without_retry() {
        let problem = Problem::new(
            None,
            vec![-1.0],
            crate::CscMatrix::zeros(1, 1).unwrap(),
            vec![0.0],
            vec![Cone::Nonnegative(1)],
        )
        .unwrap();
        let state = State::new(vec![0.0], vec![1.0], vec![1.0], 1.0).unwrap();
        let geometry = CompositeCone::new(&problem).unwrap();
        // The unit scaling H = 1 of the single nonnegative row.
        let scaling = geometry.identity_scaling();
        let settings = KktSettings {
            refine_iters: 0,
            ..KktSettings::new(LinearSolver::Faer)
        };
        let mut cache = KktCache::new();
        cache.clamp.start_step(1e-8);
        let mut calls = 0;
        with_clamp_retries(&settings, 1e-14, &mut cache, |trial, cache| {
            calls += 1;
            let mut resolvent = Resolvent::factor(&problem, &state, &scaling, 1e-14, trial, cache)?;
            resolvent.solve_trial(&state, 0.0, None)?;
            Ok(())
        })
        .unwrap();
        assert!(cache.stats().refinement_settled > 0);
        assert_eq!(calls, 1);
        assert_eq!(cache.clamp.floor(), 1e-8);
    }

    #[test]
    fn trial_satisfies_point_equations_for_independent_surrogate_target_and_offset() {
        for (problem, pure_centering, target_fraction) in [
            (quadratic_problem(), false, 0.25),
            (linear_problem(), true, 1.0),
            (quadratic_problem(), false, 0.0),
        ] {
            let geometry = CompositeCone::new(&problem).unwrap();
            let state = interior_state(&problem);
            let mu = state.duality_measure(&geometry);
            let scaling = geometry.scaling(state.s(), state.y()).unwrap();
            let mut cache = KktCache::new();
            let mut resolvent = Resolvent::factor(
                &problem,
                &state,
                &scaling,
                mu,
                &KktSettings::new(LinearSolver::Faer),
                &mut cache,
            )
            .unwrap();
            let (predictor, ds_p, dy_p) = resolvent
                .solve_trial(&state, 0.0, None)
                .unwrap()
                .into_steps(&state);
            let (surrogate, delta, correction) = if pure_centering {
                (
                    SurrogatePoint::from(&state),
                    vec![0.0; state.y().len()],
                    None,
                )
            } else {
                let delta = second_order_correction(&scaling, &state, &ds_p, &dy_p);
                assert!(delta.iter().any(|&entry| entry != 0.0));
                (SurrogatePoint::from(&predictor), delta.clone(), Some(delta))
            };
            let target = target_fraction * mu;
            let mut y_inverse = vec![0.0; problem.constraint_count()];
            scaling.centering_target(state.y(), 1.0, &mut y_inverse);
            let weight = mu - target;
            let rx = surrogate.x.iter().map(|x| weight * x).collect::<Vec<_>>();
            let ry = surrogate
                .y
                .iter()
                .enumerate()
                .map(|(i, y)| weight * y + state.s()[i] + target * y_inverse[i] + delta[i])
                .collect::<Vec<_>>();
            let r_tau = weight * surrogate.tau;
            let trial = resolvent
                .solve_trial(surrogate, target, correction)
                .unwrap();
            let point = trial.embedding;
            let slack = trial.s;
            // Check the point-coordinate equations independently of RHS assembly.
            let px = problem.p_mul(point.x());
            let aty = matrix_transpose_mul(problem.a(), point.y());
            let ax = matrix_mul(problem.a(), point.x());
            for i in 0..problem.variable_count() {
                assert_close(
                    px[i] + mu * point.x()[i] + aty[i] + problem.c()[i] * point.tau,
                    rx[i],
                );
            }
            for i in 0..problem.constraint_count() {
                assert_close(
                    slack[i],
                    target * y_inverse[i] + delta[i]
                        - scaling.kkt_diagonal()[i] * (point.y()[i] - state.y()[i]),
                );
                assert_close(
                    ax[i]
                        - (scaling.kkt_diagonal()[i] + mu) * point.y()[i]
                        - problem.b()[i] * point.tau,
                    -ry[i],
                );
            }
            let q = dot(problem.c(), point.x()) + dot(problem.b(), point.y());
            assert_close(
                mu * point.tau * point.tau
                    - r_tau * point.tau
                    - q * point.tau
                    - dot(point.x(), &px),
                target,
            );
        }
    }

    #[test]
    fn predictor_corrector_share_one_factorization_and_three_solves() {
        let problem = quadratic_problem();
        let geometry = CompositeCone::new(&problem).unwrap();
        let mut state = interior_state(&problem);
        state.normalize_sphere(&geometry).unwrap();
        let mut cache = KktCache::new();
        let result = predictor_corrector_step(
            &problem,
            &geometry,
            &state,
            &KktSettings::new(LinearSolver::Faer),
            &Settings::default(),
            &mut cache,
        )
        .unwrap();
        assert_eq!(cache.stats().factorizations, 1);
        assert_eq!(cache.stats().primary_solves, 3);
        let parameters = result.parameters;
        assert_eq!(parameters.sigma, (1.0 - parameters.alpha_affine).powi(3));
    }

    fn quadratic_problem() -> Problem {
        Problem::new(
            Some(crate::linear_algebra::test_matrix(2, 2, vec![2.0, 0.5, 0.5, 1.0]).unwrap()),
            vec![0.5, -1.0],
            crate::linear_algebra::test_matrix(3, 2, vec![1.0, -2.0, 3.0, 0.25, -1.0, 1.0])
                .unwrap(),
            vec![1.5, -0.75, 2.0],
            vec![Cone::Zero(1), Cone::Nonnegative(2)],
        )
        .unwrap()
    }

    fn linear_problem() -> Problem {
        Problem::new(
            None,
            vec![1.0, 2.0],
            crate::linear_algebra::test_matrix(2, 2, vec![1.0, 1.0, -1.0, 2.0]).unwrap(),
            vec![1.0, 0.5],
            vec![Cone::Nonnegative(2)],
        )
        .unwrap()
    }

    fn interior_state(problem: &Problem) -> State {
        let s = problem
            .cones()
            .iter()
            .flat_map(|cone| match cone {
                Cone::Zero(dim) => vec![0.0; *dim],
                _ => (0..cone.vector_dim())
                    .map(|index| 0.5 + 0.25 * index as f64)
                    .collect(),
            })
            .collect::<Vec<_>>();
        let y = (0..problem.constraint_count())
            .map(|index| 1.5 - 0.25 * index as f64)
            .collect();
        let x = (0..problem.variable_count())
            .map(|index| 0.3 * (index as f64 + 1.0))
            .collect();
        State::new(x, s, y, 0.8).unwrap()
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= TOLERANCE * (1.0 + actual.abs().max(expected.abs())),
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn step_size_applies_each_block_fraction_on_both_sides() {
        let geometry = crate::cone::test_geometry(vec![Cone::Nonnegative(1), Cone::SecondOrder(2)]);
        let base = vec![1.0, 2.0, 0.0];
        let state = State::new(vec![], base.clone(), base, 1.0).unwrap();
        let interior = [1.0, 1.0, 0.0];
        let both_limited = [-2.0, -2.0 / 0.8, 0.0];
        let soc_limited = [1.0, -2.0 / 0.8, 0.0];
        for (direction, default, second_order, expected) in [
            (both_limited, 1.0, 1.0, 0.5),
            (both_limited, 0.999, 0.99, 0.999 * 0.5),
            (both_limited, 0.999, 0.5, 0.5 * 0.8),
            (soc_limited, 0.999, 0.99, 0.99 * 0.8),
            (soc_limited, 0.5, 0.99, 0.5),
        ] {
            let fractions = StepFractions {
                default,
                second_order,
            };
            for (ds, dy) in [(&direction, &interior), (&interior, &direction)] {
                assert_close(
                    step_size(&state, &geometry, ds, dy, fractions).unwrap(),
                    expected,
                );
            }
        }
    }

    #[test]
    fn predictor_correction_and_boundary_follow_affine_complementarity() {
        for problem in [quadratic_problem(), linear_problem()] {
            let geometry = CompositeCone::new(&problem).unwrap();
            let state = interior_state(&problem);
            let mu = state.duality_measure(&geometry);
            let scaling = geometry.scaling(state.s(), state.y()).unwrap();
            let mut cache = KktCache::new();
            let mut resolvent = Resolvent::factor(
                &problem,
                &state,
                &scaling,
                mu,
                &KktSettings::new(LinearSolver::Faer),
                &mut cache,
            )
            .unwrap();
            let (predictor, ds_p, dy_p) = resolvent
                .solve_trial(&state, 0.0, None)
                .unwrap()
                .into_steps(&state);
            let alpha_affine =
                step_size(&state, &geometry, &ds_p, &dy_p, StepFractions::UNIT).unwrap();
            let delta = second_order_correction(&scaling, &state, &ds_p, &dy_p);
            let mut boundary: f64 = 1.0;
            for (index, &correction) in delta.iter().enumerate() {
                let (s, y) = (state.s()[index], state.y()[index]);
                if s == 0.0 {
                    // Equality rows have no complementarity correction or boundary.
                    assert_eq!(correction, 0.0);
                    continue;
                }
                let dy = predictor.y()[index] - y;
                // Linearized complementarity: y * ds + s * y_affine = 0.
                let ds = -s * predictor.y()[index] / y;
                assert_close(ds_p[index], ds);
                assert_close(dy_p[index], dy);
                assert_close(correction, -(ds * dy) / y);
                if ds < 0.0 {
                    boundary = boundary.min(-s / ds);
                }
                if dy < 0.0 {
                    boundary = boundary.min(-y / dy);
                }
            }
            assert_close(alpha_affine, boundary);
            assert!(alpha_affine > 0.0 && alpha_affine <= 1.0);
            let step = predictor_corrector_step(
                &problem,
                &geometry,
                &state,
                &KktSettings::new(LinearSolver::Faer),
                &Settings::default(),
                &mut KktCache::new(),
            )
            .unwrap();
            assert!((0.0..=1.0).contains(&step.parameters.sigma));
            assert_close(step.parameters.sigma, (1.0 - boundary).powi(3));
        }
    }

    #[test]
    fn corrector_slack_carries_the_second_order_correction() {
        for problem in [quadratic_problem(), linear_problem()] {
            let geometry = CompositeCone::new(&problem).unwrap();
            let state = interior_state(&problem);
            let mu = state.duality_measure(&geometry);
            let scaling = geometry.scaling(state.s(), state.y()).unwrap();
            let mut cache = KktCache::new();
            let mut resolvent = Resolvent::factor(
                &problem,
                &state,
                &scaling,
                mu,
                &KktSettings::new(LinearSolver::Faer),
                &mut cache,
            )
            .unwrap();
            let (predictor, ds_p, dy_p) = resolvent
                .solve_trial(&state, 0.0, None)
                .unwrap()
                .into_steps(&state);
            let alpha = step_size(&state, &geometry, &ds_p, &dy_p, StepFractions::UNIT).unwrap();
            let target_mu = (1.0 - alpha).powi(3) * mu;
            let delta = second_order_correction(&scaling, &state, &ds_p, &dy_p);
            let expected: Vec<_> = (0..problem.constraint_count())
                .map(|index| {
                    if problem.cones()[0] == Cone::Zero(1) && index == 0 {
                        return 0.0;
                    }
                    let (s, y) = (state.s()[index], state.y()[index]);
                    let ds = -s * predictor.y()[index] / y;
                    let dy = predictor.y()[index] - y;
                    s * y + target_mu - ds * dy
                })
                .collect();
            let correction_allocation = delta.as_ptr();
            let trial = resolvent
                .solve_trial(&predictor, target_mu, Some(delta))
                .unwrap();
            let corrector = &trial.embedding;
            let slack = &trial.s;
            assert_eq!(slack.as_ptr(), correction_allocation);
            // A zero centering target can place the trial on the boundary.
            // The accepted (damped) iterate is tested separately for interiority.
            assert!(corrector.tau.is_finite() && corrector.tau >= 0.0);
            for (index, expected) in expected.into_iter().enumerate() {
                let lhs = slack[index] * state.y()[index] + state.s()[index] * corrector.y()[index];
                assert_close(lhs, expected);
            }
            let xy_allocation = corrector.xy.as_ptr();
            let next = state.step_toward(trial, 0.5, &geometry).unwrap();
            assert_eq!(next.x().as_ptr(), xy_allocation);
            assert_eq!(next.s().as_ptr(), correction_allocation);
        }
    }

    #[test]
    fn steps_stay_interior() {
        for problem in [quadratic_problem(), linear_problem()] {
            let geometry = CompositeCone::new(&problem).unwrap();
            let mut state = interior_state(&problem);
            let mut cache = KktCache::new();
            for _ in 0..5 {
                state.normalize_sphere(&geometry).unwrap();
                let result = predictor_corrector_step(
                    &problem,
                    &geometry,
                    &state,
                    &KktSettings::new(LinearSolver::Faer),
                    &Settings::default(),
                    &mut cache,
                )
                .unwrap();
                let parameters = result.parameters;
                assert!(parameters.alpha > 0.0 && parameters.alpha <= 1.0);
                assert!(parameters.alpha_affine > 0.0 && parameters.alpha_affine <= 1.0);
                assert!((0.0..=1.0).contains(&parameters.sigma));
                result.state.validate(&problem, &geometry).unwrap();
                assert!(geometry.is_dual_interior(result.state.y()).unwrap());
                assert!(result.state.tau() > 0.0);
                state = result.state;
            }
        }
    }

    #[test]
    fn step_rejects_invalid_duality_measure_before_factorization() {
        let problem = linear_problem();
        let geometry = CompositeCone::new(&problem).unwrap();
        for (slack, dual, expected_mu) in [
            (0.0, 1.0, 0.0),
            (-1.0, 1.0, -1.0),
            (f64::MAX, 2.0, f64::INFINITY),
        ] {
            let state = State::new(vec![0.0; 2], vec![slack; 2], vec![dual; 2], 1.0).unwrap();
            let mut cache = KktCache::new();
            assert_eq!(
                predictor_corrector_step(
                    &problem,
                    &geometry,
                    &state,
                    &KktSettings::new(LinearSolver::Faer),
                    &Settings::default(),
                    &mut cache,
                )
                .err(),
                Some(MehrotraError::InvalidDualityMeasure(expected_mu))
            );
            assert_eq!(cache.stats().factorizations, 0);
        }
    }

    #[test]
    fn accurate_steps_relax_to_a_positive_nonbinding_floor() {
        let settings = KktSettings::new(LinearSolver::Faer);
        let mut cache = KktCache::new();
        for _ in 0..30 {
            with_clamp_retries(&settings, 1e-3, &mut cache, |trial, _| {
                assert!(trial.diagonal_floor > 0.0);
                assert!(trial.diagonal_floor < 1e-3);
                Ok(())
            })
            .unwrap();
        }
        assert_eq!(cache.clamp.floor(), 1e-20);
    }
}
