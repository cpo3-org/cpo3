//! The Lorentz cone `{(t, x) : ‖x‖ <= t}` is self-dual, with
//! barrier `F(s) = -log(s_0^2 - ‖s_1‖^2) / 2` and barrier parameter 1.
//!
//! For the rotated cone, Q(u, v, z) = ((u+v)/√2, (u−v)/√2, z) maps the block
//! isometrically to this cone. We store w and λ in that basis and apply
//! Qᵀ H Q to the original rows of the problem.

mod ordinary;
mod rotated;
mod scaling;

use super::{BlockScaling, CompositeConeError, ConeKernel, ConeSide, ScalingShape, StepFractions};
use crate::linear_algebra::dot;
use scaling::Nt;

pub(super) type SecondOrderCone = LorentzCone<Ordinary>;
pub(super) type RotatedSecondOrderCone = LorentzCone<Rotated>;

#[derive(Debug)]
pub(super) struct LorentzCone<C>(C);

#[derive(Debug)]
pub(super) struct Ordinary;

#[derive(Debug)]
pub(super) enum Rotated {
    Dense,
    Expanded,
}

impl SecondOrderCone {
    pub(super) fn for_block(dim: usize) -> &'static Self {
        debug_assert!(dim >= 2);
        &Self(Ordinary)
    }
}

impl RotatedSecondOrderCone {
    pub(super) fn for_block(dim: usize) -> &'static Self {
        const DENSE_MAX_DIM: usize = 4;
        debug_assert!(dim >= 3);
        if dim <= DENSE_MAX_DIM {
            &Self(Rotated::Dense)
        } else {
            &Self(Rotated::Expanded)
        }
    }
}

/// Operations that depend on the coordinates of a Lorentz cone.
/// Evaluate the determinant and boundary tests directly in the input basis
/// to preserve small coordinates that a change of basis can round away.
trait LorentzCoordinates: std::fmt::Debug + Sync {
    fn determinant(x: &[f64]) -> f64;
    fn is_interior(x: &[f64]) -> bool;
    fn margin(x: &[f64]) -> f64;
    fn shift(x: &mut [f64], alpha: f64);
    fn floor_margin(x: &mut [f64], floor: f64);
    fn project(x: &mut [f64]);
    fn step_length(x: &[f64], dx: &[f64]) -> f64;

    // Components in the ordinary SOC basis, without a temporary vector.
    fn axis(x: &[f64]) -> f64;
    fn tail(x: &[f64]) -> impl Iterator<Item = f64>;
    fn tail_dot(x: &[f64], y: &[f64]) -> f64;

    /// Tail norm and the two Jordan eigenvalues of an interior point.
    fn spectrum(x: &[f64]) -> (f64, f64, f64);

    /// Borrow x directly or write its SOC coordinates into scratch.
    fn in_soc_basis<'a>(x: &'a [f64], scratch: &'a mut [f64]) -> &'a [f64];
    /// Convert from the ordinary SOC basis to the input basis in place.
    fn from_soc_basis(x: &mut [f64]);

    /// Write scale times the Jordan conjugate of x in the input basis.
    fn scaled_conjugate(x: &[f64], scale: f64, out: &mut [f64]);
    /// Apply H, or |H| to |x| for the refinement error bound.
    fn mul_scaling<const ABS: bool>(nt: Nt<'_>, x: &[f64], out: &mut [f64]);

    // Only KKT storage depends on the layout selected for this block.
    fn scaling_shape(&self) -> ScalingShape;
    fn write_diagonal(&self, nt: &Nt<'_>, diagonal: &mut [f64]);
    fn write_coupling(&self, nt: Nt<'_>, off_diagonal: &mut [f64], expansion_diagonal: &mut [f64]);
}

/// `x ∘ y`.
fn circ(x: &[f64], y: &[f64], out: &mut [f64]) {
    out[0] = dot(x, y);
    let (x0, y0) = (x[0], y[0]);
    for ((out, &xi), &yi) in out[1..].iter_mut().zip(&x[1..]).zip(&y[1..]) {
        *out = x0 * yi + y0 * xi;
    }
}

fn quadratic_step(a: f64, b: f64, c: f64, alpha_max: f64) -> f64 {
    if a == 0.0 {
        return if b < 0.0 {
            alpha_max.min(-c / b)
        } else {
            alpha_max
        };
    }
    let d = b * b - 4.0 * a * c;
    if (a > 0.0 && b > 0.0) || d < 0.0 {
        return alpha_max;
    }
    if c == 0.0 {
        return if a >= 0.0 { alpha_max } else { 0.0 };
    }
    let t = if b >= 0.0 {
        -b - d.sqrt()
    } else {
        -b + d.sqrt()
    };
    let positive = |root: f64| if root < 0.0 { f64::INFINITY } else { root };
    alpha_max.min(positive(2.0 * c / t).min(positive(t / (2.0 * a))))
}

impl<C: LorentzCoordinates> ConeKernel for LorentzCone<C> {
    fn barrier_parameter(&self, _dim: usize) -> usize {
        1
    }

    fn scaling_shape(&self) -> ScalingShape {
        self.0.scaling_shape()
    }

    fn step_fraction(&self, fractions: StepFractions) -> f64 {
        // Stepping closer to the boundary shrinks one eigenvalue of s or y,
        // and the cone's whole NT scaling, by the same factor: the next
        // scaling is badly centred and later steps stay short (67 iterations
        // against 14 on a medium random SOCP at 0.999 instead of 0.99).
        fractions.second_order
    }

    fn rectify_row_scaling(&self, scales: &mut [f64]) {
        // A common positive scale preserves both cone types.
        let mean = scales.iter().sum::<f64>() / scales.len() as f64;
        scales.fill(mean);
    }

    fn is_primal_interior(&self, s: &[f64]) -> bool {
        C::is_interior(s)
    }

    fn is_dual_interior(&self, y: &[f64]) -> bool {
        self.is_primal_interior(y)
    }

    fn unit_point(&self, out: &mut [f64]) {
        out.fill(0.0);
        self.unit_shift(out, 1.0, ConeSide::Primal);
    }

    fn identity_scaling(&self, diagonal: &mut [f64], data: &mut [f64]) {
        let mut e = vec![0.0; diagonal.len()];
        e[0] = 1.0;
        Nt {
            eta: 1.0,
            w: &e,
            lambda: &e,
        }
        .write(&self.0, diagonal, data);
    }

    fn margin(&self, v: &[f64]) -> f64 {
        C::margin(v)
    }

    fn unit_shift(&self, v: &mut [f64], alpha: f64, _side: ConeSide) {
        C::shift(v, alpha);
    }

    fn reconstruct_slack(&self, b: &[f64], ax: &[f64], out: &mut [f64]) {
        for ((out, b), ax) in out.iter_mut().zip(b).zip(ax) {
            *out = b - ax;
        }
        C::project(out);
    }

    fn project_dual(&self, y: &mut [f64]) {
        C::project(y);
    }

    fn floor_interior(&self, s: &mut [f64], y: &mut [f64], floor: f64) {
        C::floor_margin(s, floor);
        C::floor_margin(y, floor);
    }

    fn scaling_len(&self, dim: usize) -> usize {
        1 + 2 * dim
    }

    fn update_scaling(&self, s: &[f64], y: &[f64], diagonal: &mut [f64], data: &mut [f64]) {
        scaling::update(&self.0, s, y, diagonal, data);
    }

    fn mul_scaling(&self, scaling: BlockScaling<'_>, v: &[f64], out: &mut [f64]) {
        C::mul_scaling::<false>(Nt::new(scaling.data), v, out);
    }

    fn abs_mul_scaling(&self, scaling: BlockScaling<'_>, v: &[f64], out: &mut [f64]) {
        C::mul_scaling::<true>(Nt::new(scaling.data), v, out);
    }

    fn write_kkt_coupling(
        &self,
        scaling: BlockScaling<'_>,
        off_diagonal: &mut [f64],
        expansion_diagonal: &mut [f64],
    ) {
        self.0
            .write_coupling(Nt::new(scaling.data), off_diagonal, expansion_diagonal);
    }

    fn centering_target(&self, y: &[f64], mu: f64, out: &mut [f64]) {
        C::scaled_conjugate(y, mu / C::determinant(y), out);
    }

    fn correction(
        &self,
        scaling: BlockScaling<'_>,
        y: &[f64],
        ds: &[f64],
        dy: &[f64],
        out: &mut [f64],
    ) {
        let nt = Nt::new(scaling.data);
        let dim = y.len();
        // shift = (W^{-1} ds) ∘ (W dy), the affine complementarity residual.
        let (mut scaled_ds, mut scaled_dy, mut shift) =
            (vec![0.0; dim], vec![0.0; dim], vec![0.0; dim]);
        nt.mul_w_inverse(C::in_soc_basis(ds, &mut shift), &mut scaled_ds);
        nt.mul_w(C::in_soc_basis(dy, &mut shift), &mut scaled_dy);
        circ(&scaled_ds, &scaled_dy, &mut shift);
        // out = -W (lambda \ shift), by Clarabel's more stable rearrangement
        // in terms of y.
        let (lambda, w, eta) = (nt.lambda, nt.w, nt.eta);
        let lambda1_shift1 = dot(&lambda[1..], &shift[1..]);
        let w1_shift1 = dot(&w[1..], &shift[1..]);
        let c = (lambda[0] * shift[0] - lambda1_shift1) / C::determinant(y);
        let y = C::in_soc_basis(y, &mut scaled_ds);
        out[0] = c * y[0] + eta * w1_shift1;
        let ratio = w1_shift1 / (1.0 + w[0]);
        for (((out, &yi), &shift_i), &wi) in out[1..]
            .iter_mut()
            .zip(&y[1..])
            .zip(&shift[1..])
            .zip(&w[1..])
        {
            *out = -c * yi + eta * (shift_i + ratio * wi);
        }
        for out in out.iter_mut() {
            *out = -*out / lambda[0];
        }
        C::from_soc_basis(out);
    }

    fn step_length(&self, v: &[f64], dv: &[f64]) -> Result<f64, CompositeConeError> {
        if !dv.iter().all(|value| value.is_finite()) {
            return Err(CompositeConeError::NonFiniteInput { argument: "dv" });
        }
        Ok(C::step_length(v, dv))
    }

    fn accumulate_local_score(&self, y: &[f64], mu: f64, residual_out: &mut [f64], sum: &mut f64) {
        // r <- r - mu y^{-1}, then add r' (mu (I + P(y)^{-1}))^{-1} r using
        // the eigenvalues of P(y): lambda_k^2 on (1, +-y_1 / ‖y_1‖) / sqrt(2)
        // for lambda = y_0 +- ‖y_1‖, and det(y) on the complement.
        let mut target = vec![0.0; y.len()];
        self.centering_target(y, mu, &mut target);
        for (r, t) in residual_out.iter_mut().zip(&target) {
            *r -= t;
        }
        let r = &*residual_out;
        let (n, l1, l2) = C::spectrum(y);
        let cross = C::tail_dot(y, r);
        let r1sq = C::tail_dot(r, r);
        let r0 = C::axis(r);
        let det = l1 * l2;
        let along = if n > 0.0 { cross / n } else { 0.0 };
        let perpendicular = (r1sq - along * along).max(0.0);
        let weight = |eigenvalue: f64| eigenvalue / (eigenvalue + 1.0);
        let plus = 0.5 * (r0 + along) * (r0 + along);
        let minus = 0.5 * (r0 - along) * (r0 - along);
        *sum +=
            (plus * weight(l1 * l1) + minus * weight(l2 * l2) + perpendicular * weight(det)) / mu;
    }
}
