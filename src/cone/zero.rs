//! The zero cone `{0}` of equality rows. Its dual cone is the whole space.

use super::{BlockScaling, CompositeConeError, ConeKernel, ConeSide, ScalingShape};

/// Equality rows: the slack is exactly zero and the multiplier is free.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ZeroCone;

impl ConeKernel for ZeroCone {
    fn barrier_parameter(&self) -> usize {
        0
    }

    fn scaling_shape(&self) -> ScalingShape {
        ScalingShape::Zero
    }

    fn is_primal_interior(&self, s: &[f64]) -> bool {
        s.iter().all(|entry| *entry == 0.0)
    }

    fn is_dual_interior(&self, y: &[f64]) -> bool {
        y.iter().all(|entry| entry.is_finite())
    }

    fn unit_point(&self, out: &mut [f64]) {
        out.fill(0.0);
    }

    fn identity_scaling(&self, diagonal: &mut [f64], _data: &mut [f64]) {
        diagonal.fill(0.0);
    }

    fn margin(&self, _v: &[f64]) -> Result<f64, CompositeConeError> {
        Ok(f64::INFINITY)
    }

    fn unit_shift(&self, v: &mut [f64], _alpha: f64, side: ConeSide) {
        if side == ConeSide::Primal {
            v.fill(0.0);
        }
    }

    fn reconstruct_slack(
        &self,
        _b: &[f64],
        _ax: &[f64],
        out: &mut [f64],
    ) -> Result<(), CompositeConeError> {
        out.fill(0.0);
        Ok(())
    }

    fn project_dual(&self, _y: &mut [f64]) -> Result<(), CompositeConeError> {
        Ok(())
    }

    fn floor_interior(
        &self,
        s: &mut [f64],
        _y: &mut [f64],
        _floor: f64,
    ) -> Result<(), CompositeConeError> {
        s.fill(0.0);
        Ok(())
    }

    fn update_scaling(
        &self,
        _s: &[f64],
        _y: &[f64],
        diagonal: &mut [f64],
        _data: &mut [f64],
    ) -> Result<(), CompositeConeError> {
        diagonal.fill(0.0);
        Ok(())
    }

    fn centering_target(&self, _scaling: BlockScaling<'_>, _y: &[f64], _mu: f64, out: &mut [f64]) {
        out.fill(0.0);
    }

    fn correction(
        &self,
        _scaling: BlockScaling<'_>,
        _y: &[f64],
        _ds: &[f64],
        _dy: &[f64],
        _out: &mut [f64],
    ) {
    }

    fn step_length(&self, _v: &[f64], dv: &[f64]) -> Result<f64, CompositeConeError> {
        if dv.iter().all(|value| value.is_finite()) {
            Ok(1.0)
        } else {
            Err(CompositeConeError::NonFiniteInput { argument: "dv" })
        }
    }

    fn accumulate_local_score(&self, _y: &[f64], mu: f64, residual: &mut [f64], sum: &mut f64) {
        for residual in residual {
            *sum += *residual * *residual / mu;
        }
    }
}
