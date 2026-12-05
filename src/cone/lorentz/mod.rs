//! The Lorentz cone `{(t, x) : ‖x‖ <= t}` is self-dual, with
//! barrier `F(s) = -log(s_0^2 - ‖s_1‖^2) / 2` and barrier parameter 1.
//!
//! For the rotated cone, Q(u, v, z) = ((u+v)/√2, (u−v)/√2, z) maps the block
//! isometrically to this cone. We store w and λ in that basis and apply
//! Qᵀ H Q to the original rows of the problem.

mod layout;
mod scaling;

use std::f64::consts::FRAC_1_SQRT_2;

use super::{BlockScaling, CompositeConeError, ConeKernel, ConeSide, ScalingShape, StepFractions};
use crate::linear_algebra::{dot, norm};
use layout::Layout;
use scaling::NtScaling;

#[derive(Clone, Copy, Debug)]
enum Coordinates {
    Ordinary,
    Rotated,
}

#[derive(Debug)]
pub(super) struct LorentzCone {
    coordinates: Coordinates,
    layout: Layout,
}

impl LorentzCone {
    const DENSE_MAX_DIM: usize = 4;

    pub(super) fn ordinary(dim: usize) -> &'static Self {
        debug_assert!(dim >= 2);
        &Self {
            coordinates: Coordinates::Ordinary,
            layout: Layout::Expanded,
        }
    }

    pub(super) fn rotated(dim: usize) -> &'static Self {
        debug_assert!(dim >= 3);
        if dim <= Self::DENSE_MAX_DIM {
            &Self {
                coordinates: Coordinates::Rotated,
                layout: Layout::Dense,
            }
        } else {
            &Self {
                coordinates: Coordinates::Rotated,
                layout: Layout::Expanded,
            }
        }
    }

    // The orthogonal change of basis Q is its own inverse.
    fn soc_heads(&self, x: &[f64]) -> (f64, f64) {
        match self.coordinates {
            Coordinates::Ordinary => (x[0], x[1]),
            Coordinates::Rotated => ((x[0] + x[1]) * FRAC_1_SQRT_2, (x[0] - x[1]) * FRAC_1_SQRT_2),
        }
    }

    fn change_basis(&self, x: &mut [f64]) {
        (x[0], x[1]) = self.soc_heads(x);
    }

    fn in_soc_basis<'a>(&self, x: &'a [f64], scratch: &'a mut [f64]) -> &'a [f64] {
        match self.coordinates {
            Coordinates::Ordinary => x,
            Coordinates::Rotated => {
                scratch.copy_from_slice(x);
                self.change_basis(scratch);
                scratch
            }
        }
    }

    // Work in the input coordinates. Applying Q first can erase the smaller head.
    fn determinant(&self, x: &[f64]) -> f64 {
        match self.coordinates {
            Coordinates::Ordinary => {
                let n = norm(&x[1..]);
                (x[0] - n) * (x[0] + n)
            }
            Coordinates::Rotated => (2.0 * x[0]).mul_add(x[1], -dot(&x[2..], &x[2..])),
        }
    }

    fn is_interior(&self, x: &[f64]) -> bool {
        match self.coordinates {
            Coordinates::Ordinary => x.iter().all(|a| a.is_finite()) && x[0] > norm(&x[1..]),
            Coordinates::Rotated => {
                x[0] > 0.0
                    && x[1] > 0.0
                    && x.iter().all(|a| a.is_finite())
                    && self.determinant(x) > 0.0
            }
        }
    }

    fn shift(&self, x: &mut [f64], alpha: f64) {
        match self.coordinates {
            Coordinates::Ordinary => x[0] += alpha,
            Coordinates::Rotated => {
                x[0] += alpha * FRAC_1_SQRT_2;
                x[1] += alpha * FRAC_1_SQRT_2;
            }
        }
    }

    /// Move strictly inside the cone even when rounding absorbs the requested shift.
    fn interior_margin(&self, v: &[f64]) -> f64 {
        match self.coordinates {
            Coordinates::Ordinary => v[0] - norm(&v[1..]),
            Coordinates::Rotated => {
                let (t, d) = self.soc_heads(v);
                let r = d.hypot(norm(&v[2..]));
                if t > 0.0 {
                    self.determinant(v) / (t + r)
                } else {
                    t - r
                }
            }
        }
    }

    fn floor_margin(&self, x: &mut [f64], floor: f64) {
        match self.coordinates {
            Coordinates::Ordinary => {
                let n = norm(&x[1..]);
                let margin = x[0] - n;
                if margin.is_nan() || margin < floor {
                    x[0] = n + floor;
                }
                if !(self.determinant(x) > 0.0 && x[0] > 0.0) {
                    x[0] = x[0].max(n.next_up());
                }
            }
            Coordinates::Rotated => {
                let gap = self.interior_margin(x);
                if gap < floor {
                    self.shift(x, floor - gap);
                    // Rounding can absorb the shift or cancel the smaller coordinate.
                    if self.determinant(x) <= 0.0 || x[0] <= 0.0 || x[1] <= 0.0 {
                        let small = usize::from(x[1] < x[0]);
                        let large = 1 - small;
                        x[large] = x[large].max(floor * FRAC_1_SQRT_2);
                        let boundary = 0.5 * dot(&x[2..], &x[2..]) / x[large];
                        x[small] = (boundary + floor * FRAC_1_SQRT_2).max(boundary.next_up());
                    }
                }
            }
        }
    }

    fn write_centering_target(&self, y: &[f64], mu: f64, out: &mut [f64]) {
        let scale = mu / self.determinant(y);
        // The Jordan conjugate negates the tail and swaps the two rotated heads.
        let first_tail = match self.coordinates {
            Coordinates::Ordinary => {
                out[0] = scale * y[0];
                1
            }
            Coordinates::Rotated => {
                out[0] = scale * y[1];
                out[1] = scale * y[0];
                2
            }
        };
        for (out, y) in out[first_tail..].iter_mut().zip(&y[first_tail..]) {
            *out = -scale * y;
        }
    }

    fn project(&self, x: &mut [f64]) {
        match self.coordinates {
            Coordinates::Ordinary => {
                let n = norm(&x[1..]);
                if n <= x[0] {
                    return;
                }
                if n <= -x[0] {
                    x.fill(0.0);
                    return;
                }
                let scale = 0.5 * (x[0] + n);
                x[0] = scale;
                for value in &mut x[1..] {
                    *value *= scale / n;
                }
            }
            Coordinates::Rotated => {
                let det = self.determinant(x);
                if det >= 0.0 {
                    if x[0] >= 0.0 && x[1] >= 0.0 {
                        return;
                    }
                    if x[0] <= 0.0 && x[1] <= 0.0 {
                        x.fill(0.0);
                        return;
                    }
                }
                // Project (t, d, z) to scale * (r, d, z) in the SOC basis. Recover
                // the smaller coordinate from 2uv = ‖z‖² instead of subtracting r and |d|.
                let (t, d) = self.soc_heads(x);
                let r = d.hypot(norm(&x[2..]));
                let sum = if t < 0.0 { -det / (r - t) } else { t + r };
                if sum <= 0.0 {
                    x.fill(0.0);
                    return;
                }
                let scale = 0.5 * sum / r;
                let large = usize::from(d < 0.0);
                x[large] = scale * (r + d.abs()) * FRAC_1_SQRT_2;
                for value in &mut x[2..] {
                    *value *= scale;
                }
                x[1 - large] = 0.5 * dot(&x[2..], &x[2..]) / x[large];
            }
        }
    }

    /// Limit the step by the nonnegative heads and the first root of det(x + α dx).
    fn boundary_step(&self, x: &[f64], dx: &[f64]) -> f64 {
        let mut limit = 1.0_f64;
        let b = match self.coordinates {
            Coordinates::Ordinary => {
                if x[0] >= 0.0 && dx[0] < 0.0 {
                    limit = limit.min(-x[0] / dx[0]);
                }
                2.0 * (x[0] * dx[0] - dot(&x[1..], &dx[1..]))
            }
            Coordinates::Rotated => {
                for i in 0..2 {
                    if dx[i] < 0.0 {
                        limit = limit.min(-x[i] / dx[i]);
                    }
                }
                2.0 * (x[0] * dx[1] + x[1] * dx[0] - dot(&x[2..], &dx[2..]))
            }
        };
        quadratic_step(self.determinant(dx), b, self.determinant(x).max(0.0), limit)
    }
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

impl ConeKernel for LorentzCone {
    fn barrier_parameter(&self, _dim: usize) -> usize {
        1
    }

    fn scaling_shape(&self) -> ScalingShape {
        self.layout.shape()
    }

    fn rectify_row_scaling(&self, scales: &mut [f64]) {
        super::kernel::uniform_row_scaling(scales);
    }

    fn is_primal_interior(&self, s: &[f64]) -> bool {
        self.is_interior(s)
    }

    fn is_dual_interior(&self, y: &[f64]) -> bool {
        self.is_interior(y)
    }

    fn unit_point(&self, out: &mut [f64]) {
        out.fill(0.0);
        self.unit_shift(out, 1.0, ConeSide::Primal);
    }

    fn identity_scaling(&self, diagonal: &mut [f64], data: &mut [f64]) {
        let nt = NtScaling::identity(data);
        self.write_diagonal(&nt, diagonal);
    }

    fn margin(&self, v: &[f64]) -> Result<f64, CompositeConeError> {
        Ok(self.interior_margin(v))
    }

    fn unit_shift(&self, v: &mut [f64], alpha: f64, _side: ConeSide) {
        self.shift(v, alpha);
    }

    fn reconstruct_slack(
        &self,
        b: &[f64],
        ax: &[f64],
        out: &mut [f64],
    ) -> Result<(), CompositeConeError> {
        for ((out, b), ax) in out.iter_mut().zip(b).zip(ax) {
            *out = b - ax;
        }
        self.project(out);
        Ok(())
    }

    fn project_dual(&self, y: &mut [f64]) -> Result<(), CompositeConeError> {
        self.project(y);
        Ok(())
    }

    fn floor_interior(
        &self,
        s: &mut [f64],
        y: &mut [f64],
        floor: f64,
    ) -> Result<(), CompositeConeError> {
        self.floor_margin(s, floor);
        self.floor_margin(y, floor);
        Ok(())
    }

    fn scaling_len(&self, dim: usize) -> usize {
        NtScaling::storage_len(dim)
    }

    fn update_scaling(
        &self,
        s: &[f64],
        y: &[f64],
        diagonal: &mut [f64],
        data: &mut [f64],
    ) -> Result<(), CompositeConeError> {
        let nt = NtScaling::update(self, s, y, data);
        self.write_diagonal(&nt, diagonal);
        Ok(())
    }

    fn mul_scaling(&self, scaling: BlockScaling<'_>, v: &[f64], out: &mut [f64]) {
        NtScaling::from_slice(scaling.data).mul_h::<false>(self.coordinates, v, out);
    }

    fn abs_mul_scaling(&self, scaling: BlockScaling<'_>, v: &[f64], out: &mut [f64]) {
        NtScaling::from_slice(scaling.data).mul_h::<true>(self.coordinates, v, out);
    }

    fn write_kkt_coupling(
        &self,
        scaling: BlockScaling<'_>,
        off_diagonal: &mut [f64],
        expansion_diagonal: &mut [f64],
    ) {
        let nt = NtScaling::from_slice(scaling.data);
        self.write_coupling(&nt, off_diagonal, expansion_diagonal);
    }

    fn centering_target(&self, _scaling: BlockScaling<'_>, y: &[f64], mu: f64, out: &mut [f64]) {
        self.write_centering_target(y, mu, out);
    }

    fn correction(
        &self,
        scaling: BlockScaling<'_>,
        y: &[f64],
        ds: &[f64],
        dy: &[f64],
        out: &mut [f64],
    ) {
        let nt = NtScaling::from_slice(scaling.data);
        let dim = y.len();
        // shift = (W^{-1} ds) ∘ (W dy), the affine complementarity residual.
        let (mut scaled_ds, mut scaled_dy, mut shift) =
            (vec![0.0; dim], vec![0.0; dim], vec![0.0; dim]);
        nt.mul_w_inverse(self.in_soc_basis(ds, &mut shift), &mut scaled_ds);
        nt.mul_w(self.in_soc_basis(dy, &mut shift), &mut scaled_dy);
        circ(&scaled_ds, &scaled_dy, &mut shift);

        let det_y = self.determinant(y);
        let y_soc = self.in_soc_basis(y, &mut scaled_ds);
        nt.apply_correction(y_soc, det_y, &shift, out);
        self.change_basis(out);
    }

    fn step_fraction(&self, fractions: StepFractions) -> f64 {
        // Stepping closer to the boundary shrinks one eigenvalue of s or y,
        // and the cone's whole NT scaling, by the same factor: the next
        // scaling is badly centred and later steps stay short (67 iterations
        // against 14 on a medium random SOCP at 0.999 instead of 0.99).
        fractions.second_order
    }

    fn step_length(&self, v: &[f64], dv: &[f64]) -> Result<f64, CompositeConeError> {
        if !dv.iter().all(|value| value.is_finite()) {
            return Err(CompositeConeError::NonFiniteInput { argument: "dv" });
        }
        Ok(self.boundary_step(v, dv))
    }

    fn accumulate_local_score(&self, y: &[f64], mu: f64, residual_out: &mut [f64], sum: &mut f64) {
        // r <- r - mu y^{-1}, then add r' (mu (I + P(y)^{-1}))^{-1} r using
        // the eigenvalues of P(y): lambda_k^2 on (1, +-y_1 / ‖y_1‖) / sqrt(2)
        // for lambda = y_0 +- ‖y_1‖, and det(y) on the complement.
        let mut target = vec![0.0; y.len()];
        self.write_centering_target(y, mu, &mut target);
        for (r, t) in residual_out.iter_mut().zip(&target) {
            *r -= t;
        }
        let r = &*residual_out;
        let (y0, y1) = self.soc_heads(y);
        let (r0, r1) = self.soc_heads(r);
        let (tail_norm, lambda_minus, cross, r1sq) = match self.coordinates {
            Coordinates::Ordinary => {
                let n = norm(&y[1..]);
                (n, y0 - n, dot(&y[1..], &r[1..]), dot(&r[1..], &r[1..]))
            }
            Coordinates::Rotated => {
                let n = y1.hypot(norm(&y[2..]));
                (
                    n,
                    self.determinant(y) / (y0 + n),
                    y1 * r1 + dot(&y[2..], &r[2..]),
                    r1 * r1 + dot(&r[2..], &r[2..]),
                )
            }
        };
        let lambda_plus = y0 + tail_norm;
        let det = lambda_plus * lambda_minus;
        let along = if tail_norm > 0.0 {
            cross / tail_norm
        } else {
            0.0
        };
        let perpendicular = (r1sq - along * along).max(0.0);
        let weight = |eigenvalue: f64| eigenvalue / (eigenvalue + 1.0);
        let plus = 0.5 * (r0 + along) * (r0 + along);
        let minus = 0.5 * (r0 - along) * (r0 - along);
        *sum += (plus * weight(lambda_plus * lambda_plus)
            + minus * weight(lambda_minus * lambda_minus)
            + perpendicular * weight(det))
            / mu;
    }
}

#[cfg(test)]
#[allow(
    clippy::needless_range_loop,
    reason = "dense reference formulas read most clearly with indices"
)]
mod tests {
    use super::*;
    use approx::{assert_abs_diff_eq, assert_relative_eq};

    pub(super) fn dense_h(eta: f64, w: &[f64]) -> Vec<Vec<f64>> {
        let n = w.len();
        (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        let j_ij = if i != j {
                            0.0
                        } else if i == 0 {
                            1.0
                        } else {
                            -1.0
                        };
                        eta * eta * (2.0 * w[i] * w[j] - j_ij)
                    })
                    .collect()
            })
            .collect()
    }

    pub(super) fn inverse(x: &[f64]) -> Vec<f64> {
        let r = LorentzCone::ordinary(x.len()).determinant(x);
        let mut out = x.iter().map(|x| -x / r).collect::<Vec<_>>();
        out[0] = x[0] / r;
        out
    }

    /// Interior pairs of different dimensions.
    pub(super) fn pairs() -> Vec<(Vec<f64>, Vec<f64>)> {
        vec![
            (vec![2.0, 1.0], vec![1.5, -0.5]),
            (vec![3.0, 1.0, -2.0], vec![1.0, 0.2, 0.3]),
            (vec![1.0, 0.1, 0.2, -0.3], vec![5.0, -4.0, 1.0, 2.0]),
            (
                vec![4.0, 1.0, -1.0, 2.0, 0.5, -3.0],
                vec![1.0, 0.3, 0.1, -0.2, 0.4, 0.0],
            ),
            (vec![1.0, 0.0, 0.0, 0.0, 0.0], vec![2.0, 0.0, 0.0, 0.0, 0.0]),
        ]
    }

    pub(super) fn scaling_for(cone: &LorentzCone, s: &[f64], y: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut diagonal = vec![0.0; s.len()];
        let mut data = vec![0.0; cone.scaling_len(s.len())];
        cone.update_scaling(s, y, &mut diagonal, &mut data).unwrap();
        (diagonal, data)
    }

    #[test]
    fn centering_target_is_the_jordan_inverse() {
        for (_, y) in pairs() {
            let cone = LorentzCone::ordinary(y.len());
            let mut out = vec![0.0; y.len()];
            cone.write_centering_target(&y, 2.0, &mut out);
            let mut product = vec![0.0; y.len()];
            circ(&y, &out, &mut product);
            let mut expected = vec![0.0; y.len()];
            expected[0] = 2.0;
            assert_abs_diff_eq!(product, expected, epsilon = 1e-14);
        }
    }

    #[test]
    fn step_length_reaches_the_boundary() {
        let cone = LorentzCone::ordinary(3);
        let x = [2.0, 1.0, 0.0];
        // Along -x the boundary is the origin, beyond the unit step.
        assert_eq!(cone.boundary_step(&x, &[-1.0, -0.5, 0.0]), 1.0);
        // Moving x_1 by +2 reaches ‖x_1‖ = x_0 after alpha = 1/2.
        assert!((cone.boundary_step(&x, &[0.0, 2.0, 0.0]) - 0.5).abs() < 1e-15);
        // A shrinking x_0 meets the boundary where 2 - 2a = 1.
        let alpha = cone.boundary_step(&x, &[-2.0, 0.0, 0.0]);
        assert!((alpha - 0.5).abs() < 1e-15);
        // Every root is checked against the boundary condition.
        for (s, y) in pairs() {
            let cone = LorentzCone::ordinary(s.len());
            let dv = y.iter().map(|v| -3.0 * v).collect::<Vec<_>>();
            let alpha = cone.boundary_step(&s, &dv);
            let point = s
                .iter()
                .zip(&dv)
                .map(|(s, d)| s + alpha * d)
                .collect::<Vec<_>>();
            if alpha < 1.0 {
                assert_abs_diff_eq!(
                    cone.determinant(&point),
                    0.0,
                    epsilon = 1e-10 * (1.0 + dot(&point, &point))
                );
            } else {
                assert!(cone.determinant(&point) >= 0.0);
            }
        }
    }

    #[test]
    fn projection_and_flooring_reach_the_cone() {
        let cone = LorentzCone::ordinary(3);
        let mut inside = vec![2.0, 1.0, 1.0];
        cone.project(&mut inside);
        assert_eq!(inside, [2.0, 1.0, 1.0]);
        let mut polar = vec![-2.0, 1.0, 1.0];
        cone.project(&mut polar);
        assert_eq!(polar, [0.0, 0.0, 0.0]);
        let mut outside = vec![0.0, 3.0, 4.0];
        cone.project(&mut outside);
        assert_relative_eq!(outside[..], [2.5, 1.5, 2.0], max_relative = 1e-15);
        for floor in [1e-32, 1e-3] {
            let mut v = vec![5.0, 3.0, 4.0];
            cone.floor_margin(&mut v, floor);
            assert!(cone.is_interior(&v));
            // The margin is the floor, up to the rounding of 5 + floor.
            assert!(v[0] > 5.0 && v[0] - 5.0 <= floor + 1e-15);
        }
    }

    #[test]
    fn local_score_matches_the_dense_barrier_hessian() {
        for (_, y) in pairs() {
            let n = y.len();
            let cone = LorentzCone::ordinary(n);
            let mu = 0.7;
            let mut residual_out = (0..n).map(|i| 0.4 - 0.3 * i as f64).collect::<Vec<_>>();
            let initial = residual_out.clone();
            let mut sum = 0.0;
            cone.accumulate_local_score(&y, mu, &mut residual_out, &mut sum);
            // r = r0 - mu y^{-1}; weight mu (I + P(y^{-1})).
            let y_inv = inverse(&y);
            let r = initial
                .iter()
                .zip(&y_inv)
                .map(|(r, t)| r - mu * t)
                .collect::<Vec<_>>();
            assert_relative_eq!(residual_out, r, max_relative = 1e-14);
            let det = cone.determinant(&y);
            let mut m = dense_h(1.0, &y_inv);
            for i in 0..n {
                for j in 0..n {
                    // P(y^{-1}) = 2 y^{-1} y^{-1}' - det(y^{-1}) J.
                    let j_ij = if i != j {
                        0.0
                    } else if i == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    m[i][j] = mu
                        * (2.0 * y_inv[i] * y_inv[j] - j_ij / det + if i == j { 1.0 } else { 0.0 });
                }
            }
            let solution = solve_dense(m, r.clone());
            let expected = dot(&r, &solution);
            assert_relative_eq!(sum, expected, max_relative = 1e-12);
        }
    }

    fn solve_dense(mut m: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
        let n = b.len();
        for k in 0..n {
            for i in k + 1..n {
                let factor = m[i][k] / m[k][k];
                for j in k..n {
                    m[i][j] -= factor * m[k][j];
                }
                b[i] -= factor * b[k];
            }
        }
        for k in (0..n).rev() {
            for j in k + 1..n {
                b[k] -= m[k][j] * b[j];
            }
            b[k] /= m[k][k];
        }
        b
    }

    #[test]
    fn rotated_projection_and_step_length() {
        let cone = LorentzCone::rotated(3);
        let mut x = [0.0, 0.0, 2.0];
        cone.project_dual(&mut x).unwrap();
        assert_abs_diff_eq!(
            x.as_slice(),
            &[FRAC_1_SQRT_2, FRAC_1_SQRT_2, 1.0][..],
            epsilon = 1e-14
        );
        let mut polar = [-2., -3., 1.];
        cone.project_dual(&mut polar).unwrap();
        assert_eq!(polar, [0.; 3]);

        let point = [1., 2., 1.];
        assert_abs_diff_eq!(
            cone.boundary_step(&point, &[0., 0., 2.]),
            0.5,
            epsilon = 1e-14
        );
        assert_abs_diff_eq!(
            cone.boundary_step(&point, &[-1.5, 0., 0.]),
            0.5,
            epsilon = 1e-14
        );
        let mut boundary = [1., 2., 2.];
        cone.floor_margin(&mut boundary, 1e-32);
        assert!(cone.is_interior(&boundary));
    }

    #[test]
    fn unequal_heads_retain_the_small_coordinate() {
        let cone = LorentzCone::rotated(3);
        let mut x = [1e-20, 1e20, 1.0];
        assert!(cone.is_interior(&x));
        cone.project(&mut x);
        assert_eq!(x, [1e-20, 1e20, 1.0]);
        assert_abs_diff_eq!(
            cone.boundary_step(&x, &[-1e-20, 0., 0.]),
            0.5,
            epsilon = 1e-14
        );
        let mut outside = [-1e20, 1.0, 1.0];
        cone.floor_margin(&mut outside, 1e-32);
        assert!(cone.is_interior(&outside));
        let mut skew = [0., 1e20, 1.];
        cone.project(&mut skew);
        assert_abs_diff_eq!(skew[0], 5e-21, epsilon = 1e-35);
    }
}
