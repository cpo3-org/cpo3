//! Geometry of the self-dual cone of positive-semidefinite matrices.
//! Its identity is I, its barrier is -log det(X), and its barrier parameter
//! is the matrix order. Packed Euclidean inner products equal trace products.

use std::f64::consts::SQRT_2;

use faer::{Col, Mat, MatRef, Side};

use super::CompositeConeError;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PositiveSemidefiniteCone {
    order: usize,
}

/// Nesterov–Todd factors at one interior pair. In scaled coordinates,
/// Rᵀ Y R = Λ = R⁻¹ S R⁻ᵀ.
pub(super) struct NtScaling {
    r: Mat<f64>,
    r_inv: Mat<f64>,
    lambda: Col<f64>,
}

impl PositiveSemidefiniteCone {
    pub(super) fn new(order: usize) -> Self {
        debug_assert!(order > 0);
        Self { order }
    }

    pub(super) fn barrier_parameter(&self) -> usize {
        self.order
    }

    pub(super) fn rectify_row_scaling(&self, scales: &mut [f64]) {
        super::kernel::uniform_row_scaling(scales);
    }

    fn unpack(&self, v: &[f64], argument: &'static str) -> Result<Mat<f64>, CompositeConeError> {
        if !v.iter().all(|x| x.is_finite()) {
            return Err(CompositeConeError::NonFiniteInput { argument });
        }
        let mut matrix = Mat::zeros(self.order, self.order);
        let mut k = 0;
        for j in 0..self.order {
            for i in 0..j {
                let x = v[k] / SQRT_2;
                matrix[(i, j)] = x;
                matrix[(j, i)] = x;
                k += 1;
            }
            matrix[(j, j)] = v[k];
            k += 1;
        }
        debug_assert_eq!(k, v.len());
        Ok(matrix)
    }

    fn pack(&self, matrix: MatRef<'_, f64>, v: &mut [f64]) {
        let mut k = 0;
        for j in 0..self.order {
            for i in 0..j {
                v[k] = SQRT_2 * matrix[(i, j)];
                k += 1;
            }
            v[k] = matrix[(j, j)];
            k += 1;
        }
        debug_assert_eq!(k, v.len());
    }

    pub(super) fn is_interior(&self, v: &[f64]) -> bool {
        self.unpack(v, "v")
            .is_ok_and(|x| x.llt(Side::Lower).is_ok())
    }

    pub(super) fn unit_point(&self, v: &mut [f64]) {
        v.fill(0.0);
        self.unit_shift(v, 1.0);
    }

    pub(super) fn unit_shift(&self, v: &mut [f64], alpha: f64) {
        let mut col = v;
        for j in 0..self.order {
            let (entries, rest) = col.split_at_mut(j + 1);
            entries[j] += alpha;
            col = rest;
        }
    }

    /// The largest t for which X - tI is positive semidefinite.
    pub(super) fn margin(&self, v: &[f64]) -> Result<f64, CompositeConeError> {
        smallest_eigenvalue(self.unpack(v, "v")?.as_ref())
    }

    /// Frobenius projection onto the closed cone, Q max(Λ, 0) Qᵀ.
    pub(super) fn project(&self, v: &mut [f64]) -> Result<(), CompositeConeError> {
        let x = self.unpack(v, "v")?;
        let eigen = x.self_adjoint_eigen(Side::Lower).map_err(|_| EIGEN_ERROR)?;
        let lambda = eigen.S().column_vector();
        if !lambda.is_all_finite() {
            return Err(EIGEN_ERROR);
        }
        if lambda[0] >= 0.0 {
            return Ok(());
        }
        let q = eigen.U();
        let scaled = Mat::from_fn(self.order, self.order, |i, j| {
            q[(i, j)] * lambda[j].max(0.0)
        });
        self.pack((&scaled * q.transpose()).as_ref(), v);
        Ok(())
    }

    /// Shift by a multiple of I if the smallest eigenvalue is below the floor.
    pub(super) fn floor_interior(
        &self,
        v: &mut [f64],
        floor: f64,
    ) -> Result<(), CompositeConeError> {
        let mut shifted = self.unpack(v, "v")?;
        for j in 0..self.order {
            shifted[(j, j)] -= floor;
        }
        if shifted.llt(Side::Lower).is_err() {
            let deficit = (-smallest_eigenvalue(shifted.as_ref())?).max(0.0);
            // A tiny floor can round away when added to an O(1) diagonal.
            let scale = v.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
            self.unit_shift(v, deficit + scale * (self.order as f64 * f64::EPSILON));
        }
        Ok(())
    }

    /// Largest α in [0, 1] with X + α ΔX positive semidefinite, starting at X ≻ 0.
    pub(super) fn step_length(&self, v: &[f64], dv: &[f64]) -> Result<f64, CompositeConeError> {
        let x = self.unpack(v, "v")?;
        let mut direction = self.unpack(dv, "dv")?;
        let chol = x.llt(Side::Lower).map_err(|_| {
            CompositeConeError::PsdGeometry("step must start at a positive-definite matrix")
        })?;

        // X = LLᵀ. By congruence the boundary is where I + α L⁻¹ ΔX L⁻ᵀ is singular.
        let l = chol.L();
        l.solve_lower_triangular_in_place(direction.as_mut());
        l.solve_lower_triangular_in_place(direction.transpose_mut());
        let min = smallest_eigenvalue(direction.as_ref())?;
        Ok(if min < -1.0 { -1.0 / min } else { 1.0 })
    }

    /// Compute the PSD scaling as in Vandenberghe, *The CVXOPT linear and
    /// quadratic cone program solvers*, [§4.3](https://www.seas.ucla.edu/~vandenbe/publications/coneprog.pdf#page=10).
    pub(super) fn update_scaling(
        &self,
        s: &[f64],
        y: &[f64],
    ) -> Result<NtScaling, CompositeConeError> {
        let s_chol = self
            .unpack(s, "s")?
            .llt(Side::Lower)
            .map_err(|_| CompositeConeError::PsdGeometry("scaling requires positive-definite S"))?;
        let y_chol = self
            .unpack(y, "y")?
            .llt(Side::Lower)
            .map_err(|_| CompositeConeError::PsdGeometry("scaling requires positive-definite Y"))?;
        let (ls, ly) = (s_chol.L(), y_chol.L());

        // L_yᵀ L_s = U Λ Vᵀ. The singular values are the scaled point.
        let product = ly.transpose() * ls;
        if !product.is_all_finite() {
            return Err(CompositeConeError::PsdGeometry(
                "non-finite Cholesky product",
            ));
        }
        let svd = product
            .svd()
            .map_err(|_| CompositeConeError::PsdGeometry("scaling SVD failed"))?;
        let lambda = svd.S().column_vector().to_owned();
        if !lambda.iter().all(|&v| v.is_finite() && v > 0.0) {
            return Err(CompositeConeError::PsdGeometry(
                "invalid scaling singular value",
            ));
        }
        let inv_sqrt = Col::from_fn(self.order, |i| lambda[i].sqrt().recip());

        // R = L_s V Λ⁻¹ᐟ² and R⁻¹ = Λ⁻¹ᐟ² Uᵀ L_yᵀ.
        let r = (ls * svd.V()) * inv_sqrt.as_diagonal();
        let r_inv = inv_sqrt.as_diagonal() * (svd.U().transpose() * ly.transpose());
        if !r.is_all_finite() || !r_inv.is_all_finite() {
            return Err(CompositeConeError::PsdGeometry("non-finite scaling factor"));
        }
        Ok(NtScaling { r, r_inv, lambda })
    }

    /// Apply H = Wᵀ W to a packed direction, with W[X] = Rᵀ X R.
    pub(super) fn mul_scaling(
        &self,
        nt: &NtScaling,
        v: &[f64],
        out: &mut [f64],
    ) -> Result<(), CompositeConeError> {
        let x = self.unpack(v, "v")?;
        let wx = nt.r.transpose() * &x * &nt.r;
        let hx = &nt.r * wx * nt.r.transpose();
        self.pack(hx.as_ref(), out);
        if !out.iter().all(|v| v.is_finite()) {
            return Err(CompositeConeError::PsdGeometry(
                "non-finite scaling product",
            ));
        }
        Ok(())
    }
}

const EIGEN_ERROR: CompositeConeError =
    CompositeConeError::PsdGeometry("symmetric eigendecomposition failed");

fn smallest_eigenvalue(x: MatRef<'_, f64>) -> Result<f64, CompositeConeError> {
    if !x.is_all_finite() {
        return Err(EIGEN_ERROR);
    }
    let values = x
        .self_adjoint_eigenvalues(Side::Lower)
        .map_err(|_| EIGEN_ERROR)?;
    let min = values[0];
    if min.is_finite() {
        Ok(min)
    } else {
        Err(EIGEN_ERROR)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_preserves_the_trace_inner_product() {
        let cone = PositiveSemidefiniteCone::new(3);
        let s = faer::mat![[1., 2., -4.], [2., 5., 1.], [-4., 1., 6.]];
        let y = faer::mat![[2., -1., 0.5], [-1., 4., 2.], [0.5, 2., -2.]];
        let mut packed_s = [0.; 6];
        let mut packed_y = [0.; 6];
        cone.pack(s.as_ref(), &mut packed_s);
        cone.pack(y.as_ref(), &mut packed_y);
        assert_eq!(packed_s, [1., 2. * SQRT_2, 5., -4. * SQRT_2, SQRT_2, 6.]);
        assert_eq!(cone.unpack(&packed_s, "s").unwrap(), s);
        let trace = (&s * &y).diagonal().column_vector().iter().sum::<f64>();
        assert!((crate::linear_algebra::dot(&packed_s, &packed_y) - trace).abs() < 1e-14);
    }

    #[test]
    fn projection_clips_the_spectrum_in_presolve_coordinates() {
        let cone = PositiveSemidefiniteCone::new(3);
        // X₀₂ = X₂₀ = 2 and X₁₁ = -3. Its only positive eigenvalue is 2,
        // with unit eigenvector (1, 0, 1)/√2.
        let mut v = [0., 0., -3., 2. * SQRT_2, 0., 0.];
        cone.project(&mut v).unwrap();
        for (actual, expected) in v.into_iter().zip([1., 0., 0., SQRT_2, 0., 1.]) {
            assert!((actual - expected).abs() < 1e-14);
        }
        let mut v = [-2., 0., -1., 0., 0., 0.];
        cone.project(&mut v).unwrap();
        assert_eq!(v, [0.; 6]);
    }

    #[test]
    fn interior_is_strict_positive_definiteness() {
        let cone = PositiveSemidefiniteCone::new(2);
        let mut v = [2., SQRT_2, 2.];
        assert!(cone.is_interior(&v));
        assert!((cone.margin(&v).unwrap() - 1.).abs() < 1e-14);
        let original = v;
        cone.project(&mut v).unwrap();
        assert_eq!(v, original);
        assert!(cone.is_interior(&[1., 0., 1e-100]));
        assert!(!cone.is_interior(&[1., SQRT_2, 1.])); // rank one
        assert!(!cone.is_interior(&[1., 2. * SQRT_2, 1.])); // indefinite
        assert!(!cone.is_interior(&[1., f64::NAN, 1.]));
    }

    #[test]
    fn identity_shifts_reach_the_interior() {
        let cone = PositiveSemidefiniteCone::new(3);
        let mut v = [9.; 6];
        cone.unit_point(&mut v);
        assert_eq!(v, [1., 0., 1., 0., 0., 1.]);
        assert_eq!(cone.barrier_parameter(), 3);
        cone.floor_interior(&mut v, 0.1).unwrap();
        assert_eq!(v, [1., 0., 1., 0., 0., 1.]);

        v[3] = SQRT_2;
        cone.floor_interior(&mut v, super::super::INTERIOR_FLOOR)
            .unwrap();
        assert!(cone.is_interior(&v));
        assert_eq!(v[3], SQRT_2);
        cone.floor_interior(&mut v, 0.25).unwrap();
        assert!((cone.margin(&v).unwrap() - 0.25).abs() < 1e-14);
        let mut scales = [1., 2., 3., 4., 5., 6.];
        cone.rectify_row_scaling(&mut scales);
        assert_eq!(scales, [3.5; 6]);
    }

    #[test]
    fn step_hits_the_first_singular_matrix() {
        let cone = PositiveSemidefiniteCone::new(2);
        // X = [[4, 2], [2, 2]], ΔX = [[0, -4], [-4, -4]].
        // At α = 1/2 the off-diagonals vanish and the second diagonal hits zero.
        let v = [4., 2. * SQRT_2, 2.];
        let dv = [0., -4. * SQRT_2, -4.];
        assert!((cone.step_length(&v, &dv).unwrap() - 0.5).abs() < 1e-14);
        assert_eq!(cone.step_length(&v, &[0.; 3]).unwrap(), 1.);
        assert_eq!(cone.step_length(&v, &v).unwrap(), 1.);
        assert_eq!(cone.step_length(&v, &[0., 0., -0.5]).unwrap(), 1.);
        assert!(cone.step_length(&[0.; 3], &dv).is_err());
        assert!(cone.step_length(&v, &[0., f64::INFINITY, 0.]).is_err());
    }

    #[test]
    fn nt_scaling_maps_a_noncommuting_pair_to_the_same_diagonal() {
        let cone = PositiveSemidefiniteCone::new(3);
        // Choose G ≻ 0 and Y ≻ 0, then set S = G Y G so the expected H is known.
        let g = faer::mat![[2., 1., 0.], [1., 2., 1.], [0., 1., 2.]];
        let y = faer::mat![[3., 1., 0.], [1., 2., 0.], [0., 0., 1.]];
        let s = &g * &y * &g;
        assert_ne!(&s * &y, &y * &s);
        let mut packed_s = [0.; 6];
        let mut packed_y = [0.; 6];
        cone.pack(s.as_ref(), &mut packed_s);
        cone.pack(y.as_ref(), &mut packed_y);
        let nt = cone.update_scaling(&packed_s, &packed_y).unwrap();

        let mut lambda = Mat::zeros(3, 3);
        lambda
            .diagonal_mut()
            .column_vector_mut()
            .copy_from(&nt.lambda);
        let dual_scaled = nt.r.transpose() * &y * &nt.r;
        let primal_scaled = &nt.r_inv * &s * nt.r_inv.transpose();
        assert!((dual_scaled - &lambda).norm_max() < 1e-12);
        assert!((primal_scaled - &lambda).norm_max() < 1e-12);
        assert!((&nt.r_inv * &nt.r - Mat::<f64>::identity(3, 3)).norm_max() < 1e-12);
        assert!((&nt.r * nt.r.transpose() - &g).norm_max() < 1e-12);

        let mut out = [0.; 6];
        cone.mul_scaling(&nt, &packed_y, &mut out).unwrap();
        assert!((cone.unpack(&out, "out").unwrap() - &s).norm_max() < 1e-12);
        let direction = [0., 0., -1., SQRT_2, 0., 0.];
        let x = cone.unpack(&direction, "direction").unwrap();
        cone.mul_scaling(&nt, &direction, &mut out).unwrap();
        assert!((cone.unpack(&out, "out").unwrap() - &g * x * &g).norm_max() < 1e-12);
    }

    #[test]
    fn nt_scaling_requires_two_interior_points() {
        let cone = PositiveSemidefiniteCone::new(2);
        let identity = [1., 0., 1.];
        let boundary = [1., 0., 0.];
        assert!(cone.update_scaling(&boundary, &identity).is_err());
        assert!(cone.update_scaling(&identity, &boundary).is_err());
    }
}
