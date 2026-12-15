//! Shared iterative refinement and backward error.

use super::{
    KktSettings, LinearAlgebraStats, LinearSystemError,
    backend::{RefinementReport, RefinementStatus},
    validate_solution,
};

// Per-pass contraction factor above which refinement may stop (no halving
// over two passes).
const STALL_RATE: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Reused by all right-hand sides and correction passes of a solve.
#[derive(Default)]
pub(crate) struct RefinementWorkspace {
    pub(super) report: Option<RefinementReport>,
    residual: Vec<f64>,
    denominator: Vec<f64>,
    correction: Vec<f64>,
    best: Vec<f64>,
    // Allocated only if unit corrections stall.
    projection: Vec<f64>,
}

/// Refine against an implicit matrix. The initial callback writes the residual
/// and its fixed normalizer; correction solves overwrite reusable storage.
#[allow(clippy::too_many_arguments)]
pub(crate) fn refine_with(
    rhs: &[f64],
    mut solution: Vec<f64>,
    settings: &KktSettings,
    workspace: &mut RefinementWorkspace,
    mut residual_into: impl FnMut(&[f64], &[f64], &mut [f64]),
    mut initialize: impl FnMut(&[f64], &[f64], &mut [f64], &mut [f64]),
    mut solve_correction: impl FnMut(&[f64], &mut Vec<f64>) -> Result<(), LinearSystemError>,
    stats: &mut LinearAlgebraStats,
) -> Result<Vec<f64>, LinearSystemError> {
    workspace.report = None;
    if solution.len() != rhs.len() {
        return Err(LinearSystemError::InvalidSolutionDimension {
            expected: rhs.len(),
            actual: solution.len(),
        });
    }
    // Even with no correction budget, evaluate the target residual before
    // applying the strict or best-effort acceptance rule.
    let strict = settings.strict_refinement;
    let RefinementWorkspace {
        report,
        residual,
        denominator,
        correction,
        best,
        projection,
    } = workspace;
    residual.resize(rhs.len(), 0.0);
    denominator.resize(rhs.len(), 0.0);
    initialize(&solution, rhs, residual, denominator);
    let initial_error = backward_error(residual, denominator);
    let report = report.insert(RefinementReport {
        initial_error,
        final_error: initial_error,
        iterations: 0,
        // A failed correction or a nonfinite update also exits as divergence.
        status: RefinementStatus::Diverged,
    });
    let mut best_error: Option<f64> = None;
    let mut errors = [f64::INFINITY; 2];
    let mut minimize = false;
    loop {
        let iteration = report.iterations;
        let error = report.final_error;
        let improved = match best_error {
            Some(best) if !error.is_finite() || error > 10.0 * best => {
                break;
            }
            Some(best) => error < best,
            None => true,
        };
        if error <= settings.refine_tol {
            validate_solution(&solution)?;
            report.status = RefinementStatus::Converged;
            return Ok(solution);
        }
        // Strict refinement needs only the best error: failure never returns
        // a saved iterate. Best-effort mode keeps the original swap scheme.
        if improved {
            if !strict {
                // Keep the iterate by ownership, including the initial one.
                // The previous best buffer becomes the next update destination.
                std::mem::swap(best, &mut solution);
            }
            best_error = Some(error);
        }
        if iteration == settings.refine_iters {
            report.status = RefinementStatus::IterationLimit;
            break;
        }
        if iteration >= 2 {
            let rate = (error / errors[0]).sqrt();
            let remaining = i32::try_from(settings.refine_iters - iteration).unwrap_or(i32::MAX);
            if rate.is_nan()
                || (rate > STALL_RATE && error * rate.powi(remaining) > settings.refine_tol)
            {
                // Once unit steps stall, try minimizing along the next
                // correction. A second stall goes back to the backend.
                if minimize || correction.iter().all(|&v| v == 0.0) {
                    report.status = RefinementStatus::Stalled;
                    break;
                }
                minimize = true;
            }
        }
        errors = [errors[1], error];
        report.iterations = iteration + 1;
        stats.refinement_solves += 1;
        solve_correction(residual, correction)?;
        if correction.len() != rhs.len() {
            return Err(LinearSystemError::InvalidSolutionDimension {
                expected: rhs.len(),
                actual: correction.len(),
            });
        }
        if minimize
            && !minimize_residual(
                correction,
                residual,
                denominator,
                projection,
                &mut residual_into,
            )
        {
            report.status = RefinementStatus::Stalled;
            break;
        }
        if !strict && improved {
            // After a best-effort swap, `solution` is the stale output buffer.
            solution.resize(rhs.len(), 0.0);
            crate::linear_algebra::binary_into(
                &mut solution,
                best,
                correction,
                |base, correction| base + correction,
            );
        } else {
            crate::linear_algebra::add_assign(&mut solution, correction);
        }
        if validate_solution(&solution).is_err() {
            break;
        }
        residual_into(&solution, rhs, residual);
        report.final_error = backward_error(residual, denominator);
    }
    settle_refinement(best_error, strict, best, solution, stats)
}

/// Minimize sum_i (r_i - alpha (K p)_i)^2 / d_i along the correction p.
/// Reuse r as scratch. The caller recomputes the true residual after the update.
fn minimize_residual(
    step: &mut [f64],
    residual: &mut [f64],
    denominator: &[f64],
    scratch: &mut Vec<f64>,
    residual_into: &mut impl FnMut(&[f64], &[f64], &mut [f64]),
) -> bool {
    use crate::linear_algebra::{dot, scale, stable_norm};
    if scratch.len() != 2 * step.len() {
        scratch.clear();
        scratch.resize(2 * step.len(), 0.0);
    }
    let (image, zero) = scratch.split_at_mut(step.len());
    residual_into(step, zero, image);
    // Limit the weight of rows below working precision.
    let floor =
        (denominator.iter().copied().fold(0.0_f64, f64::max) * f64::EPSILON).max(f64::MIN_POSITIVE);
    for i in 0..step.len() {
        let weight = denominator[i].max(floor).sqrt();
        image[i] = -image[i] / weight;
        residual[i] /= weight;
    }
    let norm = stable_norm(image.iter().copied());
    if !norm.is_finite() || norm == 0.0 {
        return false;
    }
    for i in 0..step.len() {
        image[i] /= norm;
        step[i] /= norm;
    }
    scale(step, dot(image, residual));
    true
}

fn settle_refinement(
    best_error: Option<f64>,
    strict: bool,
    best: &mut Vec<f64>,
    mut solution: Vec<f64>,
    stats: &mut LinearAlgebraStats,
) -> Result<Vec<f64>, LinearSystemError> {
    match best_error {
        Some(error) if !strict && error.is_finite() => {
            // Return the best iterate and retain the unused allocation.
            std::mem::swap(best, &mut solution);
            validate_solution(&solution)?;
            Ok(solution)
        }
        Some(error) => {
            stats.refinement_failures += 1;
            Err(LinearSystemError::RefinementDiverged(error))
        }
        None => {
            stats.refinement_failures += 1;
            Err(LinearSystemError::Singular)
        }
    }
}

fn backward_error(residual: &[f64], denominator: &[f64]) -> f64 {
    residual
        .iter()
        .zip(denominator)
        .map(|(residual, denominator)| {
            if !residual.is_finite() || !denominator.is_finite() {
                f64::INFINITY
            } else if *denominator == 0.0 {
                if *residual == 0.0 { 0.0 } else { f64::INFINITY }
            } else {
                residual.abs() / denominator
            }
        })
        .fold(0.0_f64, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Settings;
    #[test]
    fn refinement_corrects_a_componentwise_inaccurate_solution() {
        let mut stats = LinearAlgebraStats::default();
        let solution = refine_with(
            &[1e12, 1.0],
            vec![1.0, 0.0],
            &KktSettings::from(&Settings::default()),
            &mut RefinementWorkspace::default(),
            |x, b, r| {
                r[0] = b[0] - 1e12 * x[0];
                r[1] = b[1] - x[1];
            },
            |x, b, r, d| {
                r[0] = b[0] - 1e12 * x[0];
                r[1] = b[1] - x[1];
                d[0] = b[0].abs() + (1e12 * x[0]).abs();
                d[1] = b[1].abs() + x[1].abs();
            },
            |r, out| {
                out.clear();
                out.extend([r[0] / 1e12, r[1]]);
                Ok(())
            },
            &mut stats,
        )
        .unwrap();
        assert_eq!(solution, vec![1.0, 1.0]);
        assert_eq!(stats.refinement_solves, 1);
    }

    #[test]
    fn refinement_counts_failed_corrections_and_successful_retries() {
        let mut stats = LinearAlgebraStats::default();
        let mut workspace = RefinementWorkspace::default();
        // Failed correction, successful retry, then an already accurate initial point.
        for (fail, initial, solves) in [(true, 0.0, 1), (false, 0.0, 2), (false, 1.0, 2)] {
            let result = refine_with(
                &[1.0],
                vec![initial],
                &KktSettings::from(&Settings::default()),
                &mut workspace,
                |x, b, r| r[0] = b[0] - x[0],
                |x, b, r, d| {
                    r[0] = b[0] - x[0];
                    d[0] = b[0].abs() + x[0].abs();
                },
                |r, out| {
                    if fail {
                        return Err(LinearSystemError::Singular);
                    }
                    out.clear();
                    out.extend_from_slice(r);
                    Ok(())
                },
                &mut stats,
            );
            let report = workspace.report.unwrap();
            assert_eq!(report.initial_error, 1.0 - initial);
            assert_eq!(report.final_error, if fail { 1.0 } else { 0.0 });
            assert_eq!(report.iterations, usize::from(initial == 0.0));
            assert_eq!(
                report.status,
                if fail {
                    RefinementStatus::Diverged
                } else {
                    RefinementStatus::Converged
                }
            );
            if fail {
                assert_eq!(result, Err(LinearSystemError::Singular));
            } else {
                assert_eq!(result.unwrap(), vec![1.0]);
            }
            assert_eq!(stats.refinement_solves, solves);
        }
    }

    #[test]
    fn refinement_minimizes_an_oscillating_correction_within_budget() {
        // K = 1 and M = 1/2 give Richardson iterates 0, 2, 0, ...
        // Minimizing along p = 2r takes the half step to x = 1.
        for (initial, budget, expected, solves) in [
            (1.0 - 1e-9, 3, 1.0 - 1e-9, 0),
            (0.0, 2, 0.0, 2),
            (0.0, 3, 1.0, 3),
        ] {
            let mut stats = LinearAlgebraStats::default();
            let result = refine_with(
                &[1.0],
                vec![initial],
                &KktSettings {
                    refine_iters: budget,
                    ..KktSettings::from(&Settings::default())
                },
                &mut RefinementWorkspace::default(),
                |x, b, r| r[0] = b[0] - x[0],
                |x, b, r, d| {
                    r[0] = b[0] - x[0];
                    d[0] = b[0].abs() + x[0].abs();
                },
                |r, out| {
                    out.clear();
                    out.push(2.0 * r[0]);
                    Ok(())
                },
                &mut stats,
            )
            .unwrap();
            assert_eq!(result, vec![expected]);
            assert_eq!(stats.refinement_solves, solves);
        }
    }

    #[test]
    fn refinement_stops_once_the_rate_cannot_reach_tolerance() {
        for strict in [false, true] {
            let mut stats = LinearAlgebraStats::default();
            let mut workspace = RefinementWorkspace::default();
            let result = refine_with(
                &[1.0],
                vec![0.0],
                &KktSettings {
                    strict_refinement: strict,
                    ..KktSettings::from(&Settings::default())
                },
                &mut workspace,
                |x, b, r| r[0] = b[0] - x[0],
                |x, b, r, d| {
                    r[0] = b[0] - x[0];
                    d[0] = b[0].abs() + x[0].abs();
                },
                |_, out| {
                    out.clear();
                    out.push(0.0);
                    Ok(())
                },
                &mut stats,
            );
            let report = workspace.report.unwrap();
            assert_eq!(report.status, RefinementStatus::Stalled);
            assert_eq!(report.iterations, stats.refinement_solves);
            if strict {
                assert_eq!(result, Err(LinearSystemError::RefinementDiverged(1.0)));
            } else {
                assert_eq!(result.unwrap(), vec![0.0]);
            }
            assert_eq!(stats.refinement_solves, 2);
            assert_eq!(stats.refinement_failures, usize::from(strict));
        }
    }

    #[test]
    fn zero_correction_budget_still_evaluates_target_residual() {
        for strict in [false, true] {
            let mut stats = LinearAlgebraStats::default();
            let mut workspace = RefinementWorkspace::default();
            let result = refine_with(
                &[1.0],
                vec![0.5],
                &KktSettings {
                    strict_refinement: strict,
                    refine_iters: 0,
                    ..KktSettings::from(&Settings::default())
                },
                &mut workspace,
                |_, _, _| unreachable!(),
                |x, b, r, d| {
                    r[0] = b[0] - x[0];
                    d[0] = b[0].abs() + x[0].abs();
                },
                |_, _| unreachable!(),
                &mut stats,
            );
            let report = workspace.report.unwrap();
            assert_eq!(report.status, RefinementStatus::IterationLimit);
            assert_eq!(report.iterations, stats.refinement_solves);
            if strict {
                assert_eq!(
                    result,
                    Err(LinearSystemError::RefinementDiverged(1.0 / 3.0))
                );
            } else {
                assert_eq!(result.unwrap(), vec![0.5]);
            }
            assert_eq!(stats.refinement_solves, 0);
            assert_eq!(stats.refinement_failures, usize::from(strict));
        }
    }

    #[test]
    fn refinement_keeps_the_best_iterate_when_it_diverges() {
        for strict in [false, true] {
            let mut stats = LinearAlgebraStats::default();
            let mut workspace = RefinementWorkspace::default();
            let result = refine_with(
                &[1.0],
                vec![0.9],
                &KktSettings {
                    strict_refinement: strict,
                    ..KktSettings::from(&Settings::default())
                },
                &mut workspace,
                |x, b, r| r[0] = b[0] - x[0],
                |x, b, r, d| {
                    r[0] = b[0] - x[0];
                    d[0] = b[0].abs() + x[0].abs();
                },
                |_, out| {
                    out.clear();
                    out.push(100.0);
                    Ok(())
                },
                &mut stats,
            );
            let report = workspace.report.unwrap();
            assert_eq!(report.status, RefinementStatus::Diverged);
            assert_eq!(report.iterations, stats.refinement_solves);
            assert!(report.final_error > 10.0 * report.initial_error);
            if strict {
                assert!(matches!(
                    result,
                    Err(LinearSystemError::RefinementDiverged(_))
                ));
            } else {
                assert_eq!(result.unwrap(), vec![0.9]);
            }
        }
    }

    #[test]
    fn nonfinite_refinement_preserves_the_best_iterate_and_counts_the_exit() {
        for strict in [false, true] {
            // MAX overflows the next residual; INFINITY overflows the iterate itself.
            for correction in [f64::MAX, f64::INFINITY] {
                let mut stats = LinearAlgebraStats::default();
                let result = refine_with(
                    &[1.0],
                    vec![0.0],
                    &KktSettings {
                        strict_refinement: strict,
                        ..KktSettings::from(&Settings::default())
                    },
                    &mut RefinementWorkspace::default(),
                    |x, b, r| r[0] = b[0] - 2.0 * x[0],
                    |x, b, r, d| {
                        r[0] = b[0] - 2.0 * x[0];
                        d[0] = b[0].abs() + (2.0 * x[0]).abs();
                    },
                    |_, out| {
                        out.clear();
                        out.push(correction);
                        Ok(())
                    },
                    &mut stats,
                );
                if strict {
                    assert_eq!(result, Err(LinearSystemError::RefinementDiverged(1.0)));
                } else {
                    assert_eq!(result.unwrap(), vec![0.0]);
                }
                assert_eq!(
                    stats,
                    LinearAlgebraStats {
                        refinement_solves: 1,
                        refinement_failures: usize::from(strict),
                        ..LinearAlgebraStats::default()
                    }
                );
            }
        }
    }
}
