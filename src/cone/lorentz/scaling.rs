//! The scaling is Nesterov–Todd, following Clarabel's `socone.rs`: `W = W'`
//! with `W y = W^{-1} s = lambda`, stored as a scalar `eta` and a vector `w`
//! with `w' J w = 1`, so that `H = W^2 = eta^2 (2 w w' - J)` for
//! `J = diag(1, -I)`. In the Jordan algebra with identity `e = (1, 0)`,
//! `x ∘ y = (x'y, x_0 y_1 + y_0 x_1)` and `x^{-1} = J x / (x' J x)`.

use super::LorentzCoordinates;
use crate::linear_algebra::{dot, norm};

/// The data of one block's scaling: `eta`, `w` and `lambda`.
pub(super) struct Nt<'a> {
    pub(super) eta: f64,
    pub(super) w: &'a [f64],
    pub(super) lambda: &'a [f64],
}

impl<'a> Nt<'a> {
    pub(super) fn new(data: &'a [f64]) -> Self {
        let (vectors, dim) = (&data[1..], (data.len() - 1) / 2);
        Self {
            eta: data[0],
            w: &vectors[..dim],
            lambda: &vectors[dim..],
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

    /// Store the KKT diagonal in the input basis and w and λ in the SOC basis.
    pub(super) fn write(
        &self,
        coords: &impl LorentzCoordinates,
        diagonal: &mut [f64],
        data: &mut [f64],
    ) {
        coords.write_diagonal(self, diagonal);
        let (scalar, vectors) = data.split_at_mut(1);
        scalar[0] = self.eta;
        let (w_out, lambda_out) = vectors.split_at_mut(self.w.len());
        w_out.copy_from_slice(self.w);
        lambda_out.copy_from_slice(self.lambda);
    }

    pub(super) fn write_expansion<C: LorentzCoordinates>(
        &self,
        off_diagonal: &mut [f64],
        expansion_diagonal: &mut [f64],
    ) {
        let eta2 = self.eta * self.eta;
        // The first column holds -eta^2 v with
        // diagonal -eta^2, the second -eta^2 u with diagonal eta^2, so
        // eliminating them adds eta^2 (u u' - v v') to the stored eta^2 I.
        let (v, u) = off_diagonal.split_at_mut(self.w.len());
        expansion_vectors(self.w, u, v);
        // Q I Q' = I, so only the two expansion columns change basis.
        C::from_soc_basis(u);
        C::from_soc_basis(v);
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

/// In §III-C.2 of the [ECOS paper], our `s` and `y` are the paper's s and z.
/// We store the normalized scaling point w̄ in `w`.
///
/// [ECOS paper]: https://web.stanford.edu/~boyd/papers/pdf/ecos_ecc.pdf
pub(super) fn update<C: LorentzCoordinates>(
    coords: &C,
    s: &[f64],
    y: &[f64],
    diagonal: &mut [f64],
    data: &mut [f64],
) {
    let y_scale = C::determinant(y).sqrt();
    let s_scale = C::determinant(s).sqrt();
    let eta = (s_scale / y_scale).sqrt(); // Eq. (7)
    let s0 = C::axis(s) / s_scale;
    let y0 = C::axis(y) / y_scale;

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

    let mut w = vec![0.0; s.len()]; // w̄ in ECOS notation, §III-C.2
    let mut lambda = vec![0.0; s.len()]; // λ = W^{-1} s = W z

    // Eq. (14), with y₀ = y[0] and y₁ = y[1..]:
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
    for (i, (si, yi)) in (1..).zip(C::tail(s).zip(C::tail(y))) {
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
        //    = ((cs * s[i] + cy * y[i]) / denominator) * root.
        lambda[i] = ((cs * si + cy * yi) / denominator) * root;
    }
    w[0] = (1.0 + dot(&w[1..], &w[1..])).sqrt(); // Force w̄₀² - w̄₁ᵀw̄₁ = 1
    Nt {
        eta,
        w: &w,
        lambda: &lambda,
    }
    .write(coords, diagonal, data);
}
