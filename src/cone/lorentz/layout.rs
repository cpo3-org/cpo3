//! KKT storage for the Lorentz scaling H, expressed in the input coordinates.

use super::{Coordinates, LorentzCone, NtScaling, ScalingShape};
use crate::linear_algebra::norm;

#[derive(Clone, Copy, Debug)]
pub(super) enum Layout {
    Expanded,
    Dense,
}

impl Layout {
    pub(super) fn shape(self) -> ScalingShape {
        match self {
            Self::Expanded => ScalingShape::Expanded { rank: 2 },
            Self::Dense => ScalingShape::Dense,
        }
    }
}

impl LorentzCone {
    pub(super) fn write_diagonal(&self, nt: &NtScaling<'_>, diagonal: &mut [f64]) {
        let eta2 = nt.eta * nt.eta;
        if matches!(self.layout, Layout::Expanded) {
            diagonal.fill(eta2);
            return;
        }

        let w = nt.w;
        let first_tail = match self.coordinates {
            Coordinates::Ordinary => {
                diagonal[0] = eta2 * (2.0 * w[0]).mul_add(w[0], -1.0);
                1
            }
            Coordinates::Rotated => {
                let (u, v, _) = nt.rotated_heads();
                diagonal[0] = eta2 * (2.0 * u * u);
                diagonal[1] = eta2 * (2.0 * v * v);
                2
            }
        };
        for (d, &wi) in diagonal[first_tail..].iter_mut().zip(&w[first_tail..]) {
            *d = eta2 * (2.0 * wi).mul_add(wi, 1.0);
        }
    }

    pub(super) fn write_coupling(
        &self,
        nt: &NtScaling<'_>,
        off_diagonal: &mut [f64],
        expansion_diagonal: &mut [f64],
    ) {
        match self.layout {
            Layout::Expanded => self.write_expansion(nt, off_diagonal, expansion_diagonal),
            Layout::Dense => self.write_dense(nt, off_diagonal),
        }
    }

    /// Store the strict upper triangle of −H by column.
    fn write_dense(&self, nt: &NtScaling<'_>, off_diagonal: &mut [f64]) {
        let eta2 = nt.eta * nt.eta;
        let w = nt.w;
        let (a, b) = match self.coordinates {
            Coordinates::Ordinary => {
                off_diagonal[0] = -2.0 * eta2 * w[1] * w[0];
                (w[0], w[1])
            }
            Coordinates::Rotated => {
                let (u, v, zz) = nt.rotated_heads();
                off_diagonal[0] = -eta2 * zz; // 2uv − 1 = ‖z‖²
                (u, v)
            }
        };
        for j in 2..w.len() {
            let start = j * (j - 1) / 2;
            let c = -2.0 * eta2 * w[j];
            off_diagonal[start] = c * a;
            off_diagonal[start + 1] = c * b;
            for i in 2..j {
                off_diagonal[start + i] = c * w[i];
            }
        }
    }

    fn write_expansion(
        &self,
        nt: &NtScaling<'_>,
        off_diagonal: &mut [f64],
        expansion_diagonal: &mut [f64],
    ) {
        let eta2 = nt.eta * nt.eta;
        // The first column holds -eta^2 v with
        // diagonal -eta^2, the second -eta^2 u with diagonal eta^2, so
        // eliminating them adds eta^2 (u u' - v v') to the stored eta^2 I.
        let (v, u) = off_diagonal.split_at_mut(nt.w.len());
        expansion_vectors(nt.w, u, v);
        // Q I Q' = I, so only the two expansion columns change basis.
        self.change_basis(u);
        self.change_basis(v);
        for value in off_diagonal.iter_mut() {
            *value *= -eta2;
        }
        expansion_diagonal.copy_from_slice(&[-eta2, eta2]);
    }
}

/// The vectors `u` and `v` of `H = eta^2 (I + u u' - v v')`.
fn expansion_vectors(w: &[f64], u: &mut [f64], v: &mut [f64]) {
    let r = norm(&w[1..]);
    if r == 0.0 {
        u.fill(0.0);
        v.fill(0.0);
        return;
    }
    let sum = w[0] + r;
    u[0] = (r * sum).sqrt();
    v[0] = (r / sum).sqrt();
    // The w_hat components, without forming w_1 / r for tiny r.
    let (u_scale, v_scale) = ((sum / r).sqrt(), -(r * sum).sqrt().recip());
    for ((u, v), &w) in u[1..].iter_mut().zip(&mut v[1..]).zip(&w[1..]) {
        *u = u_scale * w;
        *v = v_scale * w;
    }
}

#[cfg(test)]
#[allow(
    clippy::needless_range_loop,
    reason = "dense reference formulas read most clearly with indices"
)]
mod tests {
    use super::super::{
        BlockScaling, ConeKernel,
        tests::{dense_h, pairs, scaling_for},
    };
    use super::*;
    use approx::{assert_abs_diff_eq, assert_relative_eq};

    #[test]
    fn dense_kkt_blocks_reproduce_the_scaling() {
        let cone = LorentzCone {
            coordinates: Coordinates::Ordinary,
            layout: Layout::Dense,
        };
        assert_eq!(cone.scaling_shape(), ScalingShape::Dense);
        for (s, y) in pairs() {
            let n = s.len();
            let (diagonal, data) = scaling_for(&cone, &s, &y);
            let block = BlockScaling {
                diagonal: &diagonal,
                data: &data,
            };
            let mut off_diagonal = vec![0.0; n * (n - 1) / 2];
            cone.write_kkt_coupling(block, &mut off_diagonal, &mut []);

            let nt = NtScaling::from_slice(&data);
            let h = dense_h(nt.eta, nt.w);
            let mut entries = off_diagonal.into_iter();
            for j in 0..n {
                assert_relative_eq!(diagonal[j], h[j][j], max_relative = 1e-12);
                for i in 0..j {
                    assert_relative_eq!(entries.next().unwrap(), -h[i][j], max_relative = 1e-12);
                }
            }
        }
    }

    #[test]
    fn expanded_kkt_blocks_reproduce_the_scaling() {
        let cone = LorentzCone {
            coordinates: Coordinates::Ordinary,
            layout: Layout::Expanded,
        };
        assert_eq!(cone.scaling_shape(), ScalingShape::Expanded { rank: 2 });
        for (s, y) in pairs() {
            let (diagonal, data) = scaling_for(&cone, &s, &y);
            let block = BlockScaling {
                diagonal: &diagonal,
                data: &data,
            };
            let nt = NtScaling::from_slice(&data);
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
    fn dense_head_coupling_retains_a_small_tail() {
        // For opposite tails ±t, H₀₁ = t² / (2 - t²), even when 2uv rounds to 1.
        let t = 1e-10;
        let cone = LorentzCone::rotated(3);
        let (diagonal, data) = scaling_for(&cone, &[1., 1., t], &[1., 1., -t]);
        let block = BlockScaling {
            diagonal: &diagonal,
            data: &data,
        };
        let mut off_diagonal = [0.; 3];
        cone.write_kkt_coupling(block, &mut off_diagonal, &mut []);
        assert_relative_eq!(
            -off_diagonal[0],
            t * t / (2.0 - t * t),
            epsilon = 0.0,
            max_relative = 1e-14
        );
    }

    #[test]
    fn rotated_scaling_matches_the_ordinary_cone_in_both_layouts() {
        let s = [3., 2., 1., -2.];
        let y = [1., 4., -0.5, 1.];
        let rotated = LorentzCone::rotated(4);
        let mut qs = s;
        let mut qy = y;
        rotated.change_basis(&mut qs);
        rotated.change_basis(&mut qy);
        let soc = LorentzCone::ordinary(4);
        let (mut d, mut data) = ([0.; 4], [0.; 9]);
        soc.update_scaling(&qs, &qy, &mut d, &mut data).unwrap();
        let reference = BlockScaling {
            diagonal: &d,
            data: &data,
        };
        let mut residual = s;
        let mut expected_residual = qs;
        let (mut score, mut expected_score) = (0.0, 0.0);
        rotated.accumulate_local_score(&y, 0.5, &mut residual, &mut score);
        soc.accumulate_local_score(&qy, 0.5, &mut expected_residual, &mut expected_score);
        rotated.change_basis(&mut expected_residual);
        assert_abs_diff_eq!(score, expected_score, epsilon = 1e-12);
        assert_abs_diff_eq!(
            residual.as_slice(),
            expected_residual.as_slice(),
            epsilon = 1e-13
        );

        for layout in [Layout::Expanded, Layout::Dense] {
            let cone = LorentzCone {
                coordinates: Coordinates::Rotated,
                layout,
            };
            let (mut diagonal, mut data) = ([0.; 4], [0.; 9]);
            cone.update_scaling(&s, &y, &mut diagonal, &mut data)
                .unwrap();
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
                rotated.change_basis(&mut basis);
                let mut column = [0.; 4];
                soc.mul_scaling(reference, &basis, &mut column);
                rotated.change_basis(&mut column);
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
            rotated.change_basis(&mut expected);
            cone.correction(block, &y, &y, &s, &mut out);
            assert_abs_diff_eq!(out.as_slice(), expected.as_slice(), epsilon = 1e-12);
        }
    }
}
