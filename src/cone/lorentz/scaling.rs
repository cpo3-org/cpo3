//! The scaling is Nesterov–Todd, following Clarabel's `socone.rs`: `W = W'`
//! with `W y = W^{-1} s = lambda`, stored as a scalar `eta` and a vector `w`
//! with `w' J w = 1`, so that `H = W^2 = eta^2 (2 w w' - J)` for
//! `J = diag(1, -I)`. In the Jordan algebra with identity `e = (1, 0)`,
//! `x ∘ y = (x'y, x_0 y_1 + y_0 x_1)` and `x^{-1} = J x / (x' J x)`.

use std::f64::consts::FRAC_1_SQRT_2;

use super::{Coordinates, LorentzCone};
use crate::linear_algebra::dot;

/// The data of one block's scaling: `eta`, `w` and `lambda`.
pub(super) struct NtScaling<'a> {
    pub(super) eta: f64,
    pub(super) w: &'a [f64],
    pub(super) lambda: &'a [f64],
}

impl<'a> NtScaling<'a> {
    pub(super) fn storage_len(dim: usize) -> usize {
        1 + 2 * dim
    }

    pub(super) fn from_slice(data: &'a [f64]) -> Self {
        let (vectors, dim) = (&data[1..], (data.len() - 1) / 2);
        Self {
            eta: data[0],
            w: &vectors[..dim],
            lambda: &vectors[dim..],
        }
    }

    fn parts_mut(data: &mut [f64]) -> (&mut f64, &mut [f64], &mut [f64]) {
        let (eta, vectors) = data.split_first_mut().unwrap();
        let (w, lambda) = vectors.split_at_mut(vectors.len() / 2);
        (eta, w, lambda)
    }

    pub(super) fn identity(data: &'a mut [f64]) -> Self {
        data.fill(0.0);
        let (eta, w, lambda) = Self::parts_mut(data);
        *eta = 1.0;
        w[0] = 1.0;
        lambda[0] = 1.0;
        Self::from_slice(data)
    }

    /// In §III-C.2 of the [ECOS paper], our `s` and `y` are the paper's s and z.
    /// All indexed components below refer to the ordinary SOC basis, i.e. Qs
    /// and Qy for rotated cones. We store the normalized scaling point w̄ in `w`.
    ///
    /// [ECOS paper]: https://web.stanford.edu/~boyd/papers/pdf/ecos_ecc.pdf
    pub(super) fn update(cone: &LorentzCone, s: &[f64], y: &[f64], data: &'a mut [f64]) -> Self {
        let (eta, w, lambda) = Self::parts_mut(data);
        let y_scale = cone.determinant(y).sqrt();
        let s_scale = cone.determinant(s).sqrt();
        *eta = (s_scale / y_scale).sqrt(); // Eq. (7)
        let (s0, s1) = cone.soc_heads(s);
        let (y0, y1) = cone.soc_heads(y);
        let s0 = s0 / s_scale;
        let y0 = y0 / y_scale;

        // With s̄ = s / s_scale and ȳ = y / y_scale, ECOS divides
        // u := (s̄₀ + ȳ₀, s̄₁ − ȳ₁) by w_scale := 2γ just before eq. (7).
        // The factor 2γ is chosen so that w̄₀² - w̄₁ᵀw̄₁ = 1.
        // Thus, w_scale² = u₀² − u₁ᵀu₁ = 2(1 + s̄ᵀȳ).
        // The clamp enforces s̄ᵀȳ ≥ 1 if roundoff puts it below that bound.
        let w_scale = (2.0 * (1.0 + (dot(s, y) / s_scale / y_scale).max(1.0))).sqrt();
        let gamma = 0.5 * w_scale;

        // Reused quantities, computed once
        let cs = (gamma + y0) / s_scale;
        let cy = (gamma + s0) / y_scale;
        let denominator = s0 + y0 + w_scale;
        let root = (s_scale * y_scale).sqrt();

        // Eq. (14), with y₀ the axis and y₁ the tail:
        // λ₀ = η (w̄₀ y₀ + ζ)
        //
        // Substitute ζ = w̄₁ᵀ y₁, then w̄ = u / (2γ).
        //    = η (w̄₀ y₀ + w̄₁ᵀ y₁)
        //    = η [(s̄₀ + ȳ₀) y₀ + (s̄₁ − ȳ₁)ᵀ y₁] / (2γ)
        //
        // Use y = y_scale * ȳ and collect the dot products.
        //    = η y_scale [(s̄₀ + ȳ₀) ȳ₀ + (s̄₁ − ȳ₁)ᵀ ȳ₁] / (2γ)
        //    = η y_scale [(s̄₀ ȳ₀ + s̄₁ᵀ ȳ₁) + (ȳ₀² − ȳ₁ᵀ ȳ₁)] / (2γ)
        //
        // Use ȳ₀² − ȳ₁ᵀ ȳ₁ = 1, then 1 + s̄ᵀȳ = 2γ².
        //    = η y_scale (s̄ᵀȳ + 1) / (2γ)
        //    = η y_scale (2γ²) / (2γ)
        //
        // Use η * y_scale = √(s_scale * y_scale) = root.
        //    = γ root.
        lambda[0] = gamma * root;

        // Store w and λ in the ordinary SOC basis in both layouts.
        let tail =
            std::iter::once((s1, y1)).chain(s[2..].iter().copied().zip(y[2..].iter().copied()));
        for (i, (si, yi)) in (1..).zip(tail) {
            w[i] = (si / s_scale - yi / y_scale) / w_scale;

            // Eq. (14), i ≥ 1:
            // λᵢ = η [yᵢ + (y₀ + ζ / (1 + w̄₀)) w̄ᵢ]
            //
            // Substitute ζ from the λ₀ derivation.
            //    = η [yᵢ + (y₀ + (γ y_scale − w̄₀ y₀) / (1 + w̄₀)) w̄ᵢ]
            //    = η [yᵢ + ((y₀ + γ y_scale) / (1 + w̄₀)) w̄ᵢ]
            //
            // Use y = y_scale * ȳ, then substitute w̄ᵢ = (s̄ᵢ − ȳᵢ) / (2γ).
            //    = η y_scale [ȳᵢ + ((ȳ₀ + γ) / (1 + w̄₀)) w̄ᵢ]
            //    = η y_scale [ȳᵢ + (γ + ȳ₀)(s̄ᵢ − ȳᵢ) / (2γ(1 + w̄₀))]
            //
            // Use root = √(s_scale * y_scale) and D = 2γ(1 + w̄₀) = 2γ + s̄₀ + ȳ₀.
            //    = root * [ȳᵢ + (γ + ȳ₀)(s̄ᵢ − ȳᵢ) / D]
            //    = root * [(γ + ȳ₀)s̄ᵢ + (D − γ − ȳ₀)ȳᵢ] / D
            //    = root * [(γ + ȳ₀)s̄ᵢ + (γ + s̄₀)ȳᵢ] / D
            //    = root * [((γ + ȳ₀) / s_scale) sᵢ + ((γ + s̄₀) / y_scale) yᵢ] / D
            //    = ((cs * si + cy * yi) / denominator) * root.
            lambda[i] = ((cs * si + cy * yi) / denominator) * root;
        }
        w[0] = (1.0 + dot(&w[1..], &w[1..])).sqrt(); // Force w̄₀² - w̄₁ᵀw̄₁ = 1
        Self::from_slice(data)
    }

    /// The stored w is in SOC coordinates. Recover the smaller head from
    /// 2uv = 1 + ‖z‖² to avoid subtracting nearly equal components.
    pub(super) fn rotated_heads(&self) -> (f64, f64, f64) {
        let w = self.w;
        let zz = dot(&w[2..], &w[2..]);
        let large = (w[0] + w[1].abs()) * FRAC_1_SQRT_2;
        let small = (1.0 + zz) / (2.0 * large);
        if w[1] >= 0.0 {
            (large, small, zz)
        } else {
            (small, large, zz)
        }
    }

    /// Apply H = η²(2wwᵀ − J), or |H| to |x| for the refinement error bound.
    pub(super) fn mul_h<const ABS: bool>(
        &self,
        coordinates: Coordinates,
        x: &[f64],
        out: &mut [f64],
    ) {
        let eta2 = self.eta * self.eta;
        match coordinates {
            Coordinates::Ordinary => {
                if ABS {
                    // |H| = eta^2 (2 |w| |w|' + I) off the corner, and H_00 =
                    // eta^2 (2 w_0^2 - 1) > 0 since w_0 >= 1, so this is exact.
                    let c = 2.0
                        * self
                            .w
                            .iter()
                            .zip(x)
                            .map(|(w, x)| (w * x).abs())
                            .sum::<f64>();
                    out[0] = eta2 * (c * self.w[0].abs() - x[0].abs());
                    for ((out, &w), &x) in out[1..].iter_mut().zip(&self.w[1..]).zip(&x[1..]) {
                        *out = eta2 * (c * w.abs() + x.abs());
                    }
                } else {
                    let c = 2.0 * dot(self.w, x);
                    out[0] = eta2 * c.mul_add(self.w[0], -x[0]);
                    for ((out, &w), &x) in out[1..].iter_mut().zip(&self.w[1..]).zip(&x[1..]) {
                        *out = eta2 * c.mul_add(w, x);
                    }
                }
            }
            Coordinates::Rotated => {
                // J swaps u and v. Evaluate the off-diagonal as 2uv − 1 = ‖z‖².
                let (u, v, zz) = self.rotated_heads();
                let val = |a: f64| if ABS { a.abs() } else { a };
                let (a, b) = (val(x[0]), val(x[1]));
                let z = &self.w[2..];
                let zx = if ABS {
                    z.iter().zip(&x[2..]).map(|(w, x)| (w * x).abs()).sum()
                } else {
                    dot(z, &x[2..])
                };
                out[0] = eta2 * (2.0 * u * (u * a + zx) + zz * b);
                out[1] = eta2 * (2.0 * v * (v * b + zx) + zz * a);
                let c = 2.0 * (u * a + v * b + zx);
                for ((out, &w), &x) in out[2..].iter_mut().zip(z).zip(&x[2..]) {
                    *out = eta2 * c.mul_add(val(w), val(x));
                }
            }
        }
    }

    /// `out = W x` by ECOS equation (14).
    pub(super) fn mul_w(&self, x: &[f64], out: &mut [f64]) {
        let zeta = dot(&self.w[1..], &x[1..]);
        let c = x[0] + zeta / (1.0 + self.w[0]);
        out[0] = self.eta * (self.w[0] * x[0] + zeta);
        for ((out, &w), &x) in out[1..].iter_mut().zip(&self.w[1..]).zip(&x[1..]) {
            *out = self.eta * (c * w + x);
        }
    }

    /// `out = W^{-1} x` by ECOS equation (15).
    pub(super) fn mul_w_inverse(&self, x: &[f64], out: &mut [f64]) {
        let zeta = dot(&self.w[1..], &x[1..]);
        let c = -x[0] + zeta / (1.0 + self.w[0]);
        out[0] = (self.w[0] * x[0] - zeta) / self.eta;
        for ((out, &w), &x) in out[1..].iter_mut().zip(&self.w[1..]).zip(&x[1..]) {
            *out = (c * w + x) / self.eta;
        }
    }

    /// Compute -W (λ \ shift) in the ordinary SOC basis using Clarabel's
    /// rearrangement. Evaluate det(y) in the original coordinates first.
    pub(super) fn apply_correction(&self, y: &[f64], det_y: f64, shift: &[f64], out: &mut [f64]) {
        let (lambda, w, eta) = (self.lambda, self.w, self.eta);
        let lambda1_shift1 = dot(&lambda[1..], &shift[1..]);
        let w1_shift1 = dot(&w[1..], &shift[1..]);
        let c = (lambda[0] * shift[0] - lambda1_shift1) / det_y;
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
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        BlockScaling, ConeKernel, circ,
        tests::{dense_h, inverse, pairs, scaling_for},
    };
    use super::*;
    use approx::{assert_abs_diff_eq, assert_relative_eq};

    fn mul(matrix: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
        matrix.iter().map(|row| dot(row, v)).collect()
    }

    #[test]
    fn nesterov_todd_scaling_satisfies_both_identities() {
        for (s, y) in pairs() {
            let cone = LorentzCone::ordinary(s.len());
            let (diagonal, data) = scaling_for(&cone, &s, &y);
            let block = BlockScaling {
                diagonal: &diagonal,
                data: &data,
            };
            let nt = NtScaling::from_slice(&data);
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
    fn identity_scaling_is_the_identity() {
        for n in [2, 4, 5, 7] {
            let cone = LorentzCone::ordinary(n);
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
            let cone = LorentzCone::ordinary(s.len());
            let (diagonal, data) = scaling_for(&cone, &s, &y);
            let block = BlockScaling {
                diagonal: &diagonal,
                data: &data,
            };
            let nt = NtScaling::from_slice(&data);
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
            let r = cone.determinant(lambda);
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
}
