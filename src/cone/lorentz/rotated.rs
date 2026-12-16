//! Rotated Lorentz cone in the original (u, v, z) coordinates.
//! The orthogonal map Q interchanges this cone and the ordinary SOC.
//! Only local vectors change basis, never A or b.

use std::f64::consts::FRAC_1_SQRT_2;

use super::{LorentzCoordinates, Nt, Rotated, ScalingShape, quadratic_step};
use crate::linear_algebra::{dot, norm};

fn difference(x: &[f64]) -> f64 {
    (x[0] - x[1]) * FRAC_1_SQRT_2
}

impl LorentzCoordinates for Rotated {
    // Computing the determinant after applying Q can erase the smaller head.
    fn determinant(x: &[f64]) -> f64 {
        (2.0 * x[0]).mul_add(x[1], -dot(&x[2..], &x[2..]))
    }

    fn is_interior(x: &[f64]) -> bool {
        x[0] > 0.0 && x[1] > 0.0 && x.iter().all(|a| a.is_finite()) && Self::determinant(x) > 0.0
    }

    fn margin(x: &[f64]) -> f64 {
        let t = Self::axis(x);
        let r = difference(x).hypot(norm(&x[2..]));
        if t > 0.0 {
            Self::determinant(x) / (t + r)
        } else {
            t - r
        }
    }

    fn shift(x: &mut [f64], alpha: f64) {
        x[0] += alpha * FRAC_1_SQRT_2;
        x[1] += alpha * FRAC_1_SQRT_2;
    }

    fn floor_margin(x: &mut [f64], floor: f64) {
        let gap = Self::margin(x);
        if gap < floor {
            Self::shift(x, floor - gap);
            // Rounding can absorb the shift or cancel the smaller coordinate.
            if Self::determinant(x) <= 0.0 || x[0] <= 0.0 || x[1] <= 0.0 {
                let small = usize::from(x[1] < x[0]);
                let large = 1 - small;
                x[large] = x[large].max(floor * FRAC_1_SQRT_2);
                let boundary = 0.5 * dot(&x[2..], &x[2..]) / x[large];
                x[small] = (boundary + floor * FRAC_1_SQRT_2).max(boundary.next_up());
            }
        }
    }

    fn project(x: &mut [f64]) {
        let det = Self::determinant(x);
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
        let t = Self::axis(x);
        let d = difference(x);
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

    fn step_length(x: &[f64], dx: &[f64]) -> f64 {
        let mut limit = 1.0_f64;
        for i in 0..2 {
            if dx[i] < 0.0 {
                limit = limit.min(-x[i] / dx[i]);
            }
        }
        let b = 2.0 * (x[0] * dx[1] + x[1] * dx[0] - dot(&x[2..], &dx[2..]));
        quadratic_step(
            Self::determinant(dx),
            b,
            Self::determinant(x).max(0.0),
            limit,
        )
    }

    fn axis(x: &[f64]) -> f64 {
        (x[0] + x[1]) * FRAC_1_SQRT_2
    }

    fn tail(x: &[f64]) -> impl Iterator<Item = f64> {
        std::iter::once(difference(x)).chain(x[2..].iter().copied())
    }

    fn tail_dot(x: &[f64], y: &[f64]) -> f64 {
        difference(x) * difference(y) + dot(&x[2..], &y[2..])
    }

    fn spectrum(x: &[f64]) -> (f64, f64, f64) {
        let n = difference(x).hypot(norm(&x[2..]));
        let large = Self::axis(x) + n;
        (n, large, Self::determinant(x) / large)
    }

    fn in_soc_basis<'a>(x: &'a [f64], scratch: &'a mut [f64]) -> &'a [f64] {
        scratch.copy_from_slice(x);
        // Q is its own inverse.
        Self::from_soc_basis(scratch);
        scratch
    }

    fn from_soc_basis(x: &mut [f64]) {
        (x[0], x[1]) = (Self::axis(x), difference(x));
    }

    fn scaled_conjugate(x: &[f64], scale: f64, out: &mut [f64]) {
        out[0] = scale * x[1];
        out[1] = scale * x[0];
        for (out, x) in out[2..].iter_mut().zip(&x[2..]) {
            *out = -scale * x;
        }
    }

    // H = η²(2ww' - J), where J(u,v,z) = (v,u,-z). The top-left
    // block has diagonal (2u², 2v²) and off-diagonal 2uv - 1 = ‖z‖².
    fn mul_scaling<const ABS: bool>(nt: Nt<'_>, x: &[f64], out: &mut [f64]) {
        let (u, v, zz) = heads(nt.w);
        let val = |a: f64| if ABS { a.abs() } else { a };
        let (a, b) = (val(x[0]), val(x[1]));
        let z = &nt.w[2..];
        let zx = if ABS {
            z.iter().zip(&x[2..]).map(|(w, x)| (w * x).abs()).sum()
        } else {
            dot(z, &x[2..])
        };
        let eta2 = nt.eta * nt.eta;
        out[0] = eta2 * (2.0 * u * (u * a + zx) + zz * b);
        out[1] = eta2 * (2.0 * v * (v * b + zx) + zz * a);
        let c = 2.0 * (u * a + v * b + zx);
        for ((out, &w), &x) in out[2..].iter_mut().zip(z).zip(&x[2..]) {
            *out = eta2 * c.mul_add(val(w), val(x));
        }
    }

    fn scaling_shape(&self) -> ScalingShape {
        match self {
            Self::Dense => ScalingShape::Dense,
            Self::Expanded => ScalingShape::Expanded { rank: 2 },
        }
    }

    fn write_diagonal(&self, nt: &Nt<'_>, diagonal: &mut [f64]) {
        let eta2 = nt.eta * nt.eta;
        if matches!(self, Self::Expanded) {
            diagonal.fill(eta2);
            return;
        }
        let w = nt.w;
        let (u, v, _) = heads(w);
        diagonal[0] = eta2 * (2.0 * u * u);
        diagonal[1] = eta2 * (2.0 * v * v);
        for (d, &w) in diagonal[2..].iter_mut().zip(&w[2..]) {
            *d = eta2 * (2.0 * w).mul_add(w, 1.0);
        }
    }

    fn write_coupling(&self, nt: Nt<'_>, off_diagonal: &mut [f64], expansion_diagonal: &mut [f64]) {
        match self {
            Self::Dense => write_dense(nt, off_diagonal),
            Self::Expanded => nt.write_expansion::<Self>(off_diagonal, expansion_diagonal),
        }
    }
}

// The stored w is in SOC coordinates. Recover the smaller head from
// 2uv = 1 + ‖z‖² to avoid subtracting nearly equal components.
fn heads(w: &[f64]) -> (f64, f64, f64) {
    let zz = dot(&w[2..], &w[2..]);
    let large = (w[0] + w[1].abs()) * FRAC_1_SQRT_2;
    let small = (1.0 + zz) / (2.0 * large);
    if w[1] >= 0.0 {
        (large, small, zz)
    } else {
        (small, large, zz)
    }
}

fn write_dense(nt: Nt<'_>, off_diagonal: &mut [f64]) {
    let eta2 = nt.eta * nt.eta;
    let (u, v, zz) = heads(nt.w);
    off_diagonal[0] = -eta2 * zz;
    for j in 2..nt.w.len() {
        let start = j * (j - 1) / 2;
        let c = -2.0 * eta2 * nt.w[j];
        off_diagonal[start] = c * u;
        off_diagonal[start + 1] = c * v;
        for i in 2..j {
            off_diagonal[start + i] = c * nt.w[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        BlockScaling, ConeKernel, LorentzCone, RotatedSecondOrderCone, SecondOrderCone,
    };
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn projection_and_step_length() {
        let cone = RotatedSecondOrderCone::for_block(3);
        let mut x = [0.0, 0.0, 2.0];
        cone.project_dual(&mut x);
        assert_abs_diff_eq!(
            x.as_slice(),
            &[FRAC_1_SQRT_2, FRAC_1_SQRT_2, 1.0][..],
            epsilon = 1e-14
        );
        let mut polar = [-2., -3., 1.];
        cone.project_dual(&mut polar);
        assert_eq!(polar, [0.; 3]);

        let point = [1., 2., 1.];
        assert_abs_diff_eq!(
            Rotated::step_length(&point, &[0., 0., 2.]),
            0.5,
            epsilon = 1e-14
        );
        assert_abs_diff_eq!(
            Rotated::step_length(&point, &[-1.5, 0., 0.]),
            0.5,
            epsilon = 1e-14
        );
        let mut boundary = [1., 2., 2.];
        Rotated::floor_margin(&mut boundary, 1e-32);
        assert!(Rotated::is_interior(&boundary));
    }

    #[test]
    fn unequal_heads_retain_the_small_coordinate() {
        let mut x = [1e-20, 1e20, 1.0];
        assert!(Rotated::is_interior(&x));
        Rotated::project(&mut x);
        assert_eq!(x, [1e-20, 1e20, 1.0]);
        assert_abs_diff_eq!(
            Rotated::step_length(&x, &[-1e-20, 0., 0.]),
            0.5,
            epsilon = 1e-14
        );
        let mut outside = [-1e20, 1.0, 1.0];
        Rotated::floor_margin(&mut outside, 1e-32);
        assert!(Rotated::is_interior(&outside));
        let mut skew = [0., 1e20, 1.];
        Rotated::project(&mut skew);
        assert_abs_diff_eq!(skew[0], 5e-21, epsilon = 1e-35);
    }

    #[test]
    fn scaling_matches_the_ordinary_cone_in_both_layouts() {
        let s = [3., 2., 1., -2.];
        let y = [1., 4., -0.5, 1.];
        let mut qs = s;
        let mut qy = y;
        Rotated::from_soc_basis(&mut qs);
        Rotated::from_soc_basis(&mut qy);
        let soc = SecondOrderCone::for_block(4);
        let (mut d, mut data) = ([0.; 4], [0.; 9]);
        soc.update_scaling(&qs, &qy, &mut d, &mut data);
        let reference = BlockScaling {
            diagonal: &d,
            data: &data,
        };
        let mut residual = s;
        let mut expected_residual = qs;
        let (mut score, mut expected_score) = (0.0, 0.0);
        let rotated = RotatedSecondOrderCone::for_block(4);
        rotated.accumulate_local_score(&y, 0.5, &mut residual, &mut score);
        soc.accumulate_local_score(&qy, 0.5, &mut expected_residual, &mut expected_score);
        Rotated::from_soc_basis(&mut expected_residual);
        assert_abs_diff_eq!(score, expected_score, epsilon = 1e-12);
        assert_abs_diff_eq!(
            residual.as_slice(),
            expected_residual.as_slice(),
            epsilon = 1e-13
        );

        for layout in [Rotated::Expanded, Rotated::Dense] {
            let cone = LorentzCone(layout);
            let (mut diagonal, mut data) = ([0.; 4], [0.; 9]);
            cone.update_scaling(&s, &y, &mut diagonal, &mut data);
            let block = BlockScaling {
                diagonal: &diagonal,
                data: &data,
            };
            let mut out = [0.; 4];
            cone.mul_scaling(block, &y, &mut out);
            assert_abs_diff_eq!(out.as_slice(), s.as_slice(), epsilon = 1e-13);

            let (off, extra) = cone.scaling_shape().coupling_len(4);
            let (mut e, mut g) = (vec![0.; off], vec![0.; extra]);
            cone.write_kkt_coupling(block, &mut e, &mut g);
            for j in 0..4 {
                let mut basis = [0.; 4];
                basis[j] = 1.;
                cone.abs_mul_scaling(block, &basis, &mut out);
                Rotated::from_soc_basis(&mut basis);
                let mut column = [0.; 4];
                soc.mul_scaling(reference, &basis, &mut column);
                Rotated::from_soc_basis(&mut column);
                for i in 0..=j {
                    let mut entry = if i == j { diagonal[i] } else { 0. };
                    if g.is_empty() && i != j {
                        entry = -e[j * (j - 1) / 2 + i];
                    }
                    for (col, &pivot) in e.as_chunks::<4>().0.iter().zip(&g) {
                        entry += col[i] * col[j] / pivot;
                    }
                    assert_abs_diff_eq!(entry, column[i], epsilon = 1e-13);
                    assert_abs_diff_eq!(out[i], column[i].abs(), epsilon = 1e-13);
                }
            }
            let mut expected = [0.; 4];
            soc.correction(reference, &qy, &qy, &qs, &mut expected);
            Rotated::from_soc_basis(&mut expected);
            cone.correction(block, &y, &y, &s, &mut out);
            assert_abs_diff_eq!(out.as_slice(), expected.as_slice(), epsilon = 1e-12);
        }
    }
}
