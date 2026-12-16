//! Ordinary Lorentz coordinates (t, x).

use super::{LorentzCoordinates, Nt, Ordinary, ScalingShape, quadratic_step};
use crate::linear_algebra::{dot, norm};

impl LorentzCoordinates for Ordinary {
    /// `x_0^2 - ‖x_1‖^2`, factored to avoid cancellation.
    fn determinant(x: &[f64]) -> f64 {
        let n = norm(&x[1..]);
        (x[0] - n) * (x[0] + n)
    }

    // Check that `v` is strictly interior, i.e. `v_0 > ‖v_1‖` and finite.
    fn is_interior(v: &[f64]) -> bool {
        v.iter().all(|x| x.is_finite()) && v[0] > norm(&v[1..])
    }

    fn margin(x: &[f64]) -> f64 {
        x[0] - norm(&x[1..])
    }

    fn shift(x: &mut [f64], alpha: f64) {
        x[0] += alpha;
    }

    /// Raise `v_0` so that `v_0 - ‖v_1‖ >= floor`, and strictly interior even
    /// when the floor is below the rounding of `‖v_1‖`.
    fn floor_margin(v: &mut [f64], floor: f64) {
        let n = norm(&v[1..]);
        let margin = v[0] - n;
        if margin.is_nan() || margin < floor {
            v[0] = n + floor;
        }
        if !(Self::determinant(v) > 0.0 && v[0] > 0.0) {
            v[0] = v[0].max(n.next_up());
        }
    }

    /// Project `v` onto the second-order cone in place.
    fn project(v: &mut [f64]) {
        let n = norm(&v[1..]);
        if n <= v[0] {
            return;
        }
        if n <= -v[0] {
            v.fill(0.0);
            return;
        }
        let scale = 0.5 * (v[0] + n);
        v[0] = scale;
        for value in &mut v[1..] {
            *value *= scale / n;
        }
    }

    /// The largest `alpha` in `[0, 1]` with `x + alpha dx` in the cone, for
    /// an interior `x`, following Clarabel's cancellation-safe roots.
    fn step_length(x: &[f64], dx: &[f64]) -> f64 {
        let mut alpha_max: f64 = 1.0;
        if x[0] >= 0.0 && dx[0] < 0.0 {
            alpha_max = alpha_max.min(-x[0] / dx[0]);
        }
        // Smallest positive root of ‖x_1 + alpha dx_1‖^2 = (x_0 + alpha dx_0)^2.
        let a = Self::determinant(dx);
        let b = 2.0 * (x[0] * dx[0] - dot(&x[1..], &dx[1..]));
        quadratic_step(a, b, Self::determinant(x).max(0.0), alpha_max)
    }

    fn axis(x: &[f64]) -> f64 {
        x[0]
    }

    fn tail(x: &[f64]) -> impl Iterator<Item = f64> {
        x[1..].iter().copied()
    }

    fn tail_dot(x: &[f64], y: &[f64]) -> f64 {
        dot(&x[1..], &y[1..])
    }

    fn spectrum(x: &[f64]) -> (f64, f64, f64) {
        let n = norm(&x[1..]);
        (n, x[0] + n, x[0] - n)
    }

    fn in_soc_basis<'a>(x: &'a [f64], _scratch: &'a mut [f64]) -> &'a [f64] {
        x
    }

    fn from_soc_basis(_x: &mut [f64]) {}

    fn scaled_conjugate(x: &[f64], scale: f64, out: &mut [f64]) {
        out[0] = scale * x[0];
        for (out, x) in out[1..].iter_mut().zip(&x[1..]) {
            *out = -scale * x;
        }
    }

    fn mul_scaling<const ABS: bool>(nt: Nt<'_>, v: &[f64], out: &mut [f64]) {
        if ABS {
            // |H| = eta^2 (2 |w| |w|' + I) off the corner, and H_00 =
            // eta^2 (2 w_0^2 - 1) > 0 since w_0 >= 1, so this is exact.
            let c = 2.0 * nt.w.iter().zip(v).map(|(w, v)| (w * v).abs()).sum::<f64>();
            let eta2 = nt.eta * nt.eta;
            out[0] = eta2 * (c * nt.w[0].abs() - v[0].abs());
            for ((out, &w), &v) in out[1..].iter_mut().zip(&nt.w[1..]).zip(&v[1..]) {
                *out = eta2 * (c * w.abs() + v.abs());
            }
        } else {
            let c = 2.0 * dot(nt.w, v);
            let eta2 = nt.eta * nt.eta;
            out[0] = eta2 * c.mul_add(nt.w[0], -v[0]);
            for ((out, &w), &v) in out[1..].iter_mut().zip(&nt.w[1..]).zip(&v[1..]) {
                *out = eta2 * c.mul_add(w, v);
            }
        }
    }

    fn scaling_shape(&self) -> ScalingShape {
        ScalingShape::Expanded { rank: 2 }
    }

    fn write_diagonal(&self, nt: &Nt<'_>, diagonal: &mut [f64]) {
        diagonal.fill(nt.eta * nt.eta);
    }

    fn write_coupling(&self, nt: Nt<'_>, off_diagonal: &mut [f64], expansion_diagonal: &mut [f64]) {
        nt.write_expansion::<Self>(off_diagonal, expansion_diagonal);
    }
}

#[cfg(test)]
#[allow(
    clippy::needless_range_loop,
    reason = "dense reference formulas read most clearly with indices"
)]
mod tests {
    use super::super::{BlockScaling, ConeKernel, SecondOrderCone, circ};
    use super::*;
    use approx::{assert_abs_diff_eq, assert_relative_eq};

    fn dense_h(eta: f64, w: &[f64]) -> Vec<Vec<f64>> {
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

    fn mul(matrix: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
        matrix.iter().map(|row| dot(row, v)).collect()
    }

    fn inverse(x: &[f64]) -> Vec<f64> {
        let r = Ordinary::determinant(x);
        let mut out = x.iter().map(|x| -x / r).collect::<Vec<_>>();
        out[0] = x[0] / r;
        out
    }

    /// Interior pairs of different dimensions.
    fn pairs() -> Vec<(Vec<f64>, Vec<f64>)> {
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

    fn scaling_for(s: &[f64], y: &[f64]) -> (&'static SecondOrderCone, Vec<f64>, Vec<f64>) {
        let cone = SecondOrderCone::for_block(s.len());
        let mut diagonal = vec![0.0; s.len()];
        let mut data = vec![0.0; cone.scaling_len(s.len())];
        cone.update_scaling(s, y, &mut diagonal, &mut data);
        (cone, diagonal, data)
    }

    #[test]
    fn nesterov_todd_scaling_satisfies_both_identities() {
        for (s, y) in pairs() {
            let (cone, diagonal, data) = scaling_for(&s, &y);
            let block = BlockScaling {
                diagonal: &diagonal,
                data: &data,
            };
            let nt = Nt::new(&data);
            let h = dense_h(nt.eta, nt.w);
            // H y = s and H s^{-1} = y^{-1}, through both the dense matrix
            // and the matrix-free product.
            assert_relative_eq!(mul(&h, &y), s, max_relative = 1e-12);
            assert_abs_diff_eq!(mul(&h, &inverse(&s)), inverse(&y), epsilon = 1e-12);
            let mut product = vec![0.0; s.len()];
            cone.mul_scaling(block, &y, &mut product);
            assert_relative_eq!(product, s, max_relative = 1e-12);
            // lambda = W y = W^{-1} s.
            let mut wy = vec![0.0; s.len()];
            nt.mul_w(&y, &mut wy);
            assert_relative_eq!(wy[..], nt.lambda, max_relative = 1e-12);
            nt.mul_w_inverse(&s, &mut wy);
            assert_relative_eq!(wy[..], nt.lambda, max_relative = 1e-12);
            // |H| |v| is exact.
            let v = (0..s.len()).map(|i| (i as f64) - 1.5).collect::<Vec<_>>();
            cone.abs_mul_scaling(block, &v, &mut product);
            let exact = h
                .iter()
                .map(|row| row.iter().zip(&v).map(|(h, v)| (h * v).abs()).sum::<f64>())
                .collect::<Vec<_>>();
            assert_relative_eq!(product, exact, max_relative = 1e-12);
        }
    }

    #[test]
    fn kkt_blocks_reproduce_the_scaling() {
        for (s, y) in pairs() {
            let (cone, diagonal, data) = scaling_for(&s, &y);
            let block = BlockScaling {
                diagonal: &diagonal,
                data: &data,
            };
            let nt = Nt::new(&data);
            let h = dense_h(nt.eta, nt.w);
            let n = s.len();
            let (off, expansion) = cone.scaling_shape().coupling_len(n);
            let (mut off_diagonal, mut expansion_diagonal) = (vec![0.0; off], vec![0.0; expansion]);
            cone.write_kkt_coupling(block, &mut off_diagonal, &mut expansion_diagonal);
            // Rebuild H from the stored entries: -(D + E G^{-1} E') = -H.
            let mut rebuilt = vec![vec![0.0; n]; n];
            for i in 0..n {
                rebuilt[i][i] = diagonal[i];
            }
            assert_eq!(cone.scaling_shape(), ScalingShape::Expanded { rank: 2 });
            for k in 0..2 {
                let e = &off_diagonal[k * n..(k + 1) * n];
                for i in 0..n {
                    for j in 0..n {
                        rebuilt[i][j] += e[i] * e[j] / expansion_diagonal[k];
                    }
                }
            }
            // Quasi-definiteness: D - v v' (the negative expansion
            // column alone) is positive definite, checked on its
            // diagonal-dominant Schur form via Cholesky.
            let e = &off_diagonal[..n];
            let mut m = vec![vec![0.0; n]; n];
            for i in 0..n {
                for j in 0..n {
                    m[i][j] = e[i] * e[j] / expansion_diagonal[0];
                }
                m[i][i] += diagonal[i];
            }
            assert!(cholesky_succeeds(m));
            for (row, expected) in rebuilt.iter().zip(&h) {
                assert_relative_eq!(row, expected, max_relative = 1e-12);
            }
        }
    }

    fn cholesky_succeeds(mut m: Vec<Vec<f64>>) -> bool {
        let n = m.len();
        for k in 0..n {
            if m[k][k] <= 0.0 {
                return false;
            }
            let pivot = m[k][k].sqrt();
            for i in k..n {
                m[i][k] /= pivot;
            }
            for j in k + 1..n {
                for i in j..n {
                    m[i][j] -= m[i][k] * m[j][k];
                }
            }
        }
        true
    }

    #[test]
    fn identity_scaling_is_the_identity() {
        for n in [2, 4, 5, 7] {
            let cone = SecondOrderCone::for_block(n);
            let mut diagonal = vec![0.0; n];
            let mut data = vec![0.0; cone.scaling_len(n)];
            cone.identity_scaling(&mut diagonal, &mut data);
            assert_eq!(diagonal[0], 1.0);
            let block = BlockScaling {
                diagonal: &diagonal,
                data: &data,
            };
            let v = (0..n).map(|i| i as f64 + 1.0).collect::<Vec<_>>();
            let mut product = vec![0.0; n];
            cone.mul_scaling(block, &v, &mut product);
            assert_relative_eq!(product, v, max_relative = 1e-15);
        }
    }

    #[test]
    fn correction_matches_the_jordan_algebra_definition() {
        for (s, y) in pairs() {
            let (cone, diagonal, data) = scaling_for(&s, &y);
            let block = BlockScaling {
                diagonal: &diagonal,
                data: &data,
            };
            let nt = Nt::new(&data);
            let n = s.len();
            let ds = (0..n).map(|i| 0.3 * i as f64 - 0.7).collect::<Vec<_>>();
            let dy = (0..n)
                .map(|i| 0.5 - 0.2 * (i * i) as f64)
                .collect::<Vec<_>>();
            let mut out = vec![0.0; n];
            cone.correction(block, &y, &ds, &dy, &mut out);
            // -W (lambda \ ((W^{-1} ds) ∘ (W dy))), with lambda \ x the
            // solution z of lambda ∘ z = x, i.e. Arw(lambda)^{-1} x.
            let (mut a, mut b, mut shift) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            nt.mul_w_inverse(&ds, &mut a);
            nt.mul_w(&dy, &mut b);
            circ(&a, &b, &mut shift);
            let lambda = nt.lambda;
            let r = Ordinary::determinant(lambda);
            let v = dot(&lambda[1..], &shift[1..]);
            let mut z = vec![0.0; n];
            z[0] = (lambda[0] * shift[0] - v) / r;
            let c1 = (v / lambda[0] - shift[0]) / r;
            for i in 1..n {
                z[i] = c1 * lambda[i] + shift[i] / lambda[0];
            }
            let mut check = vec![0.0; n];
            circ(lambda, &z, &mut check);
            assert_relative_eq!(check, shift, max_relative = 1e-12);
            let mut expected = vec![0.0; n];
            nt.mul_w(&z, &mut expected);
            for value in &mut expected {
                *value = -*value;
            }
            assert_relative_eq!(out, expected, max_relative = 1e-11);
        }
    }

    #[test]
    fn centering_target_is_the_jordan_inverse() {
        for (_, y) in pairs() {
            let cone = SecondOrderCone::for_block(y.len());
            let mut out = vec![0.0; y.len()];
            cone.centering_target(&y, 2.0, &mut out);
            let mut product = vec![0.0; y.len()];
            circ(&y, &out, &mut product);
            let mut expected = vec![0.0; y.len()];
            expected[0] = 2.0;
            assert_abs_diff_eq!(product, expected, epsilon = 1e-14);
        }
    }

    #[test]
    fn step_length_reaches_the_boundary() {
        let x = [2.0, 1.0, 0.0];
        // Along -x the boundary is the origin, beyond the unit step.
        assert_eq!(Ordinary::step_length(&x, &[-1.0, -0.5, 0.0]), 1.0);
        // Moving x_1 by +2 reaches ‖x_1‖ = x_0 after alpha = 1/2.
        assert!((Ordinary::step_length(&x, &[0.0, 2.0, 0.0]) - 0.5).abs() < 1e-15);
        // A shrinking x_0 meets the boundary where 2 - 2a = 1.
        let alpha = Ordinary::step_length(&x, &[-2.0, 0.0, 0.0]);
        assert!((alpha - 0.5).abs() < 1e-15);
        // Every root is checked against the boundary condition.
        for (s, y) in pairs() {
            let dv = y.iter().map(|v| -3.0 * v).collect::<Vec<_>>();
            let alpha = Ordinary::step_length(&s, &dv);
            let point = s
                .iter()
                .zip(&dv)
                .map(|(s, d)| s + alpha * d)
                .collect::<Vec<_>>();
            if alpha < 1.0 {
                assert_abs_diff_eq!(
                    Ordinary::determinant(&point),
                    0.0,
                    epsilon = 1e-10 * (1.0 + dot(&point, &point))
                );
            } else {
                assert!(Ordinary::determinant(&point) >= 0.0);
            }
        }
    }

    #[test]
    fn projection_and_flooring_reach_the_cone() {
        let mut inside = vec![2.0, 1.0, 1.0];
        Ordinary::project(&mut inside);
        assert_eq!(inside, [2.0, 1.0, 1.0]);
        let mut polar = vec![-2.0, 1.0, 1.0];
        Ordinary::project(&mut polar);
        assert_eq!(polar, [0.0, 0.0, 0.0]);
        let mut outside = vec![0.0, 3.0, 4.0];
        Ordinary::project(&mut outside);
        assert_relative_eq!(outside[..], [2.5, 1.5, 2.0], max_relative = 1e-15);
        for floor in [1e-32, 1e-3] {
            let mut v = vec![5.0, 3.0, 4.0];
            Ordinary::floor_margin(&mut v, floor);
            assert!(Ordinary::is_interior(&v));
            // The margin is the floor, up to the rounding of 5 + floor.
            assert!(v[0] > 5.0 && v[0] - 5.0 <= floor + 1e-15);
        }
    }

    #[test]
    fn local_score_matches_the_dense_barrier_hessian() {
        for (_, y) in pairs() {
            let n = y.len();
            let cone = SecondOrderCone::for_block(n);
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
            let det = Ordinary::determinant(&y);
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
}
