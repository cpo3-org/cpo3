//! Geometry of the self-dual cone of positive-semidefinite matrices.
//! Its identity is I, its barrier is -log det(X), and its barrier parameter
//! is the matrix order. Packed Euclidean inner products equal trace products.

use std::f64::consts::SQRT_2;

use faer::{Col, Mat, MatMut, MatRef, Side};

use super::{BlockScaling, CompositeConeError, ConeKernel, ConeSide, ScalingShape};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PositiveSemidefiniteCone {
    order: usize,
}

/// Nesterov–Todd factors at one interior pair. In scaled coordinates,
/// Rᵀ Y R = Λ = R⁻¹ S R⁻ᵀ.
struct NtScaling {
    r: Mat<f64>,
    r_inv: Mat<f64>,
    lambda: Col<f64>,
}

/// Views into the block's scaling workspace, in column-major order.
struct ScalingRef<'a> {
    r: MatRef<'a, f64>,
    r_inv: MatRef<'a, f64>,
    g: MatRef<'a, f64>,
    lambda: &'a [f64],
}

impl<'a> ScalingRef<'a> {
    fn new(n: usize, data: &'a [f64]) -> Self {
        let (r, rest) = data.split_at(n * n);
        let (r_inv, rest) = rest.split_at(n * n);
        let (g, lambda) = rest.split_at(n * n);
        Self {
            r: MatRef::from_column_major_slice(r, n, n),
            r_inv: MatRef::from_column_major_slice(r_inv, n, n),
            g: MatRef::from_column_major_slice(g, n, n),
            lambda,
        }
    }
}

impl PositiveSemidefiniteCone {
    pub(super) fn new(order: usize) -> Self {
        debug_assert!(order > 0);
        Self { order }
    }

    fn unpack_finite(&self, v: &[f64]) -> Result<Mat<f64>, CompositeConeError> {
        if !v.iter().all(|x| x.is_finite()) {
            return Err(CompositeConeError::NonFiniteInput { argument: "v" });
        }
        Ok(self.unpack_matrix(v))
    }

    fn unpack_matrix(&self, v: &[f64]) -> Mat<f64> {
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
        matrix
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

    fn is_interior(&self, v: &[f64]) -> bool {
        self.unpack_finite(v)
            .is_ok_and(|x| x.llt(Side::Lower).is_ok())
    }

    fn shift_identity(&self, v: &mut [f64], alpha: f64) {
        let mut col = v;
        for j in 0..self.order {
            let (entries, rest) = col.split_at_mut(j + 1);
            entries[j] += alpha;
            col = rest;
        }
    }

    /// Frobenius projection onto the closed cone, Q max(Λ, 0) Qᵀ.
    fn project(&self, v: &mut [f64]) -> Result<(), CompositeConeError> {
        let x = self.unpack_finite(v)?;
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
        let mut projected = &scaled * q.transpose();
        // X₊ − X is PSD, so each projected diagonal is at least the original.
        for i in 0..self.order {
            projected[(i, i)] = projected[(i, i)].max(x[(i, i)]);
        }
        self.pack(projected.as_ref(), v);
        Ok(())
    }

    /// Shift by a multiple of I if the smallest eigenvalue is below the floor.
    fn floor_eigenvalues(&self, v: &mut [f64], floor: f64) -> Result<(), CompositeConeError> {
        let mut shifted = self.unpack_finite(v)?;
        for j in 0..self.order {
            shifted[(j, j)] -= floor;
        }
        if shifted.llt(Side::Lower).is_err() {
            let deficit = (-smallest_eigenvalue(shifted.as_ref())?).max(0.0);
            // A tiny floor can round away when added to an O(1) diagonal.
            let scale = v.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
            self.shift_identity(v, deficit + scale * (self.order as f64 * f64::EPSILON));
        }
        Ok(())
    }

    /// Compute the PSD scaling as in Vandenberghe, *The CVXOPT linear and
    /// quadratic cone program solvers*, [§4.3](https://www.seas.ucla.edu/~vandenbe/publications/coneprog.pdf#page=10).
    fn nt_scaling(&self, s: &[f64], y: &[f64]) -> Result<NtScaling, CompositeConeError> {
        let s_chol = self
            .unpack_matrix(s)
            .llt(Side::Lower)
            .map_err(|_| CompositeConeError::PsdGeometry("scaling requires positive-definite S"))?;
        let y_chol = self
            .unpack_matrix(y)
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

    /// Each diagonal of X + α ΔX must remain nonnegative despite rounding.
    fn diagonal_step_bound(&self, v: &[f64], dv: &[f64]) -> f64 {
        let mut limit = 1.0_f64;
        for j in 0..self.order {
            let k = j * (j + 1) / 2 + j;
            if -dv[k] > v[k] {
                limit = limit.min(v[k] / -dv[k]);
            }
        }
        limit
    }

    /// Apply W[X] = Rᵀ X R to a packed dual direction.
    fn scale_dual(&self, r: MatRef<'_, f64>, v: &[f64]) -> Mat<f64> {
        r.transpose() * self.unpack_matrix(v) * r
    }

    /// Apply H = Wᵀ W to a packed direction.
    fn apply_h(&self, r: MatRef<'_, f64>, v: &[f64], out: &mut [f64]) {
        let wx = self.scale_dual(r, v);
        self.pack((r * wx * r.transpose()).as_ref(), out);
    }
}

impl ConeKernel for PositiveSemidefiniteCone {
    fn barrier_parameter(&self, _dim: usize) -> usize {
        self.order
    }

    fn rectify_row_scaling(&self, scales: &mut [f64]) {
        super::kernel::uniform_row_scaling(scales);
    }

    fn unit_point(&self, v: &mut [f64]) {
        v.fill(0.0);
        self.shift_identity(v, 1.0);
    }

    /// The largest t for which X - tI is positive semidefinite.
    fn margin(&self, v: &[f64]) -> Result<f64, CompositeConeError> {
        let x = self.unpack_matrix(v);
        let minimum = smallest_eigenvalue(x.as_ref())?;
        // Each diagonal is a Rayleigh quotient and bounds λ_min from above.
        Ok((0..self.order).fold(minimum, |bound, i| bound.min(x[(i, i)])))
    }

    /// Largest α in [0, 1] with X + α ΔX positive semidefinite, starting at X ≻ 0.
    fn step_length(&self, v: &[f64], dv: &[f64]) -> Result<f64, CompositeConeError> {
        let x = self.unpack_matrix(v);
        let mut direction = self.unpack_matrix(dv);
        let chol = x.llt(Side::Lower).map_err(|_| {
            CompositeConeError::PsdGeometry("step must start at a positive-definite matrix")
        })?;

        let limit = self.diagonal_step_bound(v, dv);

        // X = LLᵀ. By congruence the boundary is where I + α L⁻¹ ΔX L⁻ᵀ is singular.
        let l = chol.L();
        l.solve_lower_triangular_in_place(direction.as_mut());
        l.solve_lower_triangular_in_place(direction.transpose_mut());
        let min = smallest_eigenvalue(direction.as_ref())?;
        Ok(if min < -1.0 {
            limit.min(-1.0 / min)
        } else {
            limit
        })
    }

    fn affine_step_length(
        &self,
        scaling: BlockScaling<'_>,
        s: &[f64],
        y: &[f64],
        ds: &[f64],
        dy: &[f64],
    ) -> Result<f64, CompositeConeError> {
        // Only ΔY enters the eigensolve, so check ΔS separately.
        if !ds.iter().all(|v| v.is_finite()) {
            return Err(CompositeConeError::NonFiniteInput { argument: "ds" });
        }
        // In NT coordinates ΔS̄ = −Λ − ΔȲ. With D = Λ⁻¹ᐟ² ΔȲ Λ⁻¹ᐟ²,
        // both I + αD and I − α(I + D) must be positive semidefinite.
        let nt = ScalingRef::new(self.order, scaling.data);
        let inv_sqrt = Col::from_fn(self.order, |i| nt.lambda[i].sqrt().recip());
        let t = nt.r * inv_sqrt.as_diagonal();
        let d = t.transpose() * self.unpack_matrix(dy) * t;
        let (min, max) = eigenvalue_bounds(d.as_ref())?;
        let alpha = 1.0 / 1.0_f64.max(-min).max(1.0 + max);
        Ok(alpha
            .min(self.diagonal_step_bound(s, ds))
            .min(self.diagonal_step_bound(y, dy)))
    }

    fn scaling_shape(&self) -> ScalingShape {
        ScalingShape::Dense
    }

    fn is_primal_interior(&self, s: &[f64]) -> bool {
        self.is_interior(s)
    }

    fn is_dual_interior(&self, y: &[f64]) -> bool {
        self.is_interior(y)
    }

    fn unit_shift(&self, v: &mut [f64], alpha: f64, _side: ConeSide) {
        self.shift_identity(v, alpha);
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
        self.project(out)
    }

    fn project_dual(&self, y: &mut [f64]) -> Result<(), CompositeConeError> {
        self.project(y)
    }

    fn floor_interior(
        &self,
        s: &mut [f64],
        y: &mut [f64],
        floor: f64,
    ) -> Result<(), CompositeConeError> {
        self.floor_eigenvalues(s, floor)?;
        self.floor_eigenvalues(y, floor)
    }

    fn scaling_len(&self, _dim: usize) -> usize {
        3 * self.order * self.order + self.order
    }

    fn identity_scaling(&self, diagonal: &mut [f64], data: &mut [f64]) {
        diagonal.fill(1.0);
        let n = self.order;
        let (matrices, lambda) = data.split_at_mut(3 * n * n);
        for matrix in matrices.chunks_exact_mut(n * n) {
            matrix.fill(0.0);
            matrix.iter_mut().step_by(n + 1).for_each(|v| *v = 1.0);
        }
        lambda.fill(1.0);
    }

    fn update_scaling(
        &self,
        s: &[f64],
        y: &[f64],
        diagonal: &mut [f64],
        data: &mut [f64],
    ) -> Result<(), CompositeConeError> {
        let nt = self.nt_scaling(s, y)?;
        // H[X] = WᵀW[X] = G X G, with G = R Rᵀ.
        let g = &nt.r * nt.r.transpose();
        let n = self.order;
        let (matrices, lambda) = data.split_at_mut(3 * n * n);
        for (dst, src) in matrices.chunks_exact_mut(n * n).zip([&nt.r, &nt.r_inv, &g]) {
            MatMut::from_column_major_slice_mut(dst, n, n).copy_from(src);
        }
        faer::ColMut::from_slice_mut(lambda).copy_from(&nt.lambda);
        for (dst, (i, j)) in diagonal.iter_mut().zip(upper_triangle(n)) {
            *dst = h_entry(g.as_ref(), (i, j), (i, j));
        }
        if !diagonal.iter().all(|v| v.is_finite()) {
            return Err(CompositeConeError::PsdGeometry("non-finite KKT diagonal"));
        }
        Ok(())
    }

    fn write_kkt_coupling(
        &self,
        scaling: BlockScaling<'_>,
        off_diagonal: &mut [f64],
        _expansion: &mut [f64],
    ) {
        let g = ScalingRef::new(self.order, scaling.data).g;
        let mut entries = off_diagonal.iter_mut();
        for (column, kl) in upper_triangle(self.order).enumerate() {
            for ij in upper_triangle(self.order).take(column) {
                *entries.next().unwrap() = -h_entry(g, ij, kl);
            }
        }
    }

    fn mul_scaling(&self, scaling: BlockScaling<'_>, v: &[f64], out: &mut [f64]) {
        self.apply_h(ScalingRef::new(self.order, scaling.data).r, v, out);
    }

    fn accumulate_shifted_quadratic_form(
        &self,
        scaling: BlockScaling<'_>,
        shift: f64,
        v: &[f64],
        sum: &mut f64,
        _product: &mut Vec<f64>,
    ) {
        // vᵀHv = ‖Rᵀ V R‖²_F. The squared norm avoids cancellation near the PSD boundary.
        let r = ScalingRef::new(self.order, scaling.data).r;
        *sum += self.scale_dual(r, v).squared_norm_l2();
        for &value in v {
            *sum += (shift * value) * value;
        }
    }

    fn abs_mul_scaling(&self, scaling: BlockScaling<'_>, v: &[f64], out: &mut [f64]) {
        // Entrywise |G| |X| |G| bounds the absolute packed product.
        let g = ScalingRef::new(self.order, scaling.data).g;
        let abs_g = Mat::from_fn(self.order, self.order, |i, j| g[(i, j)].abs());
        let x = self.unpack_matrix(v);
        let abs_x = Mat::from_fn(self.order, self.order, |i, j| x[(i, j)].abs());
        self.pack((&abs_g * abs_x * &abs_g).as_ref(), out);
    }

    fn centering_target(&self, scaling: BlockScaling<'_>, _y: &[f64], mu: f64, out: &mut [f64]) {
        // Rᵀ Y R = Λ gives μ Y⁻¹ = R (μ Λ⁻¹) Rᵀ.
        let nt = ScalingRef::new(self.order, scaling.data);
        let weights = Col::from_fn(self.order, |i| mu / nt.lambda[i]);
        self.pack(
            (nt.r * weights.as_diagonal() * nt.r.transpose()).as_ref(),
            out,
        );
    }

    fn correction(
        &self,
        scaling: BlockScaling<'_>,
        _y: &[f64],
        ds: &[f64],
        dy: &[f64],
        out: &mut [f64],
    ) {
        let nt = ScalingRef::new(self.order, scaling.data);
        let ds = nt.r_inv * self.unpack_matrix(ds) * nt.r_inv.transpose();
        let dy = self.scale_dual(nt.r, dy);
        // In scaled coordinates Λ Z + Z Λ = -(ΔS ΔY + ΔY ΔS).
        let product = ds * dy;
        let z = Mat::from_fn(self.order, self.order, |i, j| {
            -(product[(i, j)] + product[(j, i)]) / (nt.lambda[i] + nt.lambda[j])
        });
        self.pack((nt.r * z * nt.r.transpose()).as_ref(), out);
    }

    fn accumulate_local_score(&self, y: &[f64], mu: f64, residual: &mut [f64], sum: &mut f64) {
        // In Y's eigenbasis the barrier Hessian multiplies entry ij by 1/(dᵢ dⱼ).
        let Ok(eigen) = self.unpack_matrix(y).self_adjoint_eigen(Side::Lower) else {
            *sum = f64::INFINITY;
            return;
        };
        let q = eigen.U();
        let d = eigen.S().column_vector();
        if !d.iter().all(|&v| v > 0.0 && v.is_finite()) {
            *sum = f64::INFINITY;
            return;
        }
        let mut r = q.transpose() * self.unpack_matrix(residual) * q;
        for i in 0..self.order {
            r[(i, i)] -= mu / d[i];
        }
        for j in 0..self.order {
            for i in 0..self.order {
                let weight = 1.0 / (1.0 + d[i].recip() / d[j]);
                *sum += r[(i, j)] * (weight * r[(i, j)]) / mu;
            }
        }
        self.pack((q * r * q.transpose()).as_ref(), residual);
    }
}

fn upper_triangle(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(|j| (0..=j).map(move |i| (i, j)))
}

/// Entry of X ↦ G X G in the orthonormal packed basis.
fn h_entry(g: MatRef<'_, f64>, (i, j): (usize, usize), (k, l): (usize, usize)) -> f64 {
    match (i == j, k == l) {
        (true, true) => g[(i, k)].powi(2),
        (true, false) => SQRT_2 * (g[(i, k)] * g[(i, l)]),
        (false, true) => SQRT_2 * (g[(i, k)] * g[(j, k)]),
        (false, false) => {
            // The two products can nearly cancel. Recover both product errors
            // with FMA and the addition error with TwoSum before rounding.
            let (a, b) = (g[(i, k)], g[(j, l)]);
            let (c, d) = (g[(i, l)], g[(j, k)]);
            let ab = a * b;
            let cd = c * d;
            let sum = ab + cd;
            let z = sum - ab;
            let sum_error = (ab - (sum - z)) + (cd - z);
            let product_error = a.mul_add(b, -ab) + c.mul_add(d, -cd);
            sum + (sum_error + product_error)
        }
    }
}

const EIGEN_ERROR: CompositeConeError =
    CompositeConeError::PsdGeometry("symmetric eigendecomposition failed");

fn smallest_eigenvalue(x: MatRef<'_, f64>) -> Result<f64, CompositeConeError> {
    Ok(eigenvalue_bounds(x)?.0)
}

fn eigenvalue_bounds(x: MatRef<'_, f64>) -> Result<(f64, f64), CompositeConeError> {
    // Scaling a finite step direction can overflow before the eigensolve.
    if !x.is_all_finite() {
        return Err(EIGEN_ERROR);
    }
    let values = x
        .self_adjoint_eigenvalues(Side::Lower)
        .map_err(|_| EIGEN_ERROR)?;
    let (min, max) = (values[0], values[x.nrows() - 1]);
    if min.is_finite() && max.is_finite() {
        Ok((min, max))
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
        assert_eq!(cone.unpack_matrix(&packed_s), s);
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
    fn projection_preserves_diagonal_lower_bounds() {
        // The leading block is positive definite. Only the last eigenvalue is clipped.
        let mut v = [1., -2. * SQRT_2, 5., 0., 0., -10.];
        PositiveSemidefiniteCone::new(3).project(&mut v).unwrap();
        assert!(v[0] >= 1. && v[2] >= 5.);
    }

    #[test]
    fn margin_respects_the_smallest_diagonal() {
        let cone = PositiveSemidefiniteCone::new(3);
        let margin = cone.margin(&[4., -SQRT_2, 5., 0., 0., 3.]).unwrap();
        assert!(margin <= 3.);
        assert!(cone.margin(&[4., f64::NAN, 5., 0., 0., 3.]).is_err());
    }

    #[test]
    fn step_respects_the_diagonal_boundary() {
        let cone = PositiveSemidefiniteCone::new(2);
        let alpha = cone.step_length(&[3., 0., 1.], &[-4., 0., 0.]).unwrap();
        assert!(alpha <= 0.75);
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
        assert_eq!(cone.barrier_parameter(6), 3);
        cone.floor_eigenvalues(&mut v, 0.1).unwrap();
        assert_eq!(v, [1., 0., 1., 0., 0., 1.]);

        v[3] = SQRT_2;
        cone.floor_eigenvalues(&mut v, super::super::INTERIOR_FLOOR)
            .unwrap();
        assert!(cone.is_interior(&v));
        assert_eq!(v[3], SQRT_2);
        cone.floor_eigenvalues(&mut v, 0.25).unwrap();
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
    fn finite_psd_inputs_can_overflow_after_scaling() {
        let cone = PositiveSemidefiniteCone::new(1);
        // Both the transformed direction and R⁴ have magnitude 1e400.
        assert_eq!(cone.step_length(&[1e-200], &[-1e200]), Err(EIGEN_ERROR));
        assert_eq!(
            cone.update_scaling(&[1e200], &[1e-200], &mut [0.], &mut [0.; 4]),
            Err(CompositeConeError::PsdGeometry("non-finite KKT diagonal"))
        );
    }

    #[test]
    fn affine_step_matches_both_boundary_checks() {
        let geometry = super::super::test_cone(vec![super::super::Cone::PositiveSemidefinite(2)]);
        let s = [3., -SQRT_2, 2.];
        let y = [2., SQRT_2, 2.];
        let scaling = geometry.scaling(&s, &y).unwrap();
        let cone = PositiveSemidefiniteCone::new(2);
        // A primal limit, a dual limit, and a full step for noncommuting S and Y.
        for dy in [
            [1., SQRT_2, 1.],
            [-3., -3. * SQRT_2, -3.],
            y.map(|v| -0.5 * v),
        ] {
            let mut ds = [0.; 3];
            scaling.mul(&dy, &mut ds);
            for (v, current) in ds.iter_mut().zip(s) {
                *v = -*v - current;
            }
            let primal = cone.step_length(&s, &ds).unwrap();
            let dual = cone.step_length(&y, &dy).unwrap();
            let alpha = scaling.affine_step_length(&s, &y, &ds, &dy).unwrap();
            assert!((alpha - primal.min(dual)).abs() < 1e-13);
        }
        let invalid = [0., f64::INFINITY, 0.];
        for (ds, dy) in [(invalid, [0.; 3]), ([0.; 3], invalid)] {
            assert!(scaling.affine_step_length(&s, &y, &ds, &dy).is_err());
        }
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
        let nt = cone.nt_scaling(&packed_s, &packed_y).unwrap();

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
        cone.apply_h(nt.r.as_ref(), &packed_y, &mut out);
        assert!((cone.unpack_matrix(&out) - &s).norm_max() < 1e-12);
        let direction = [0., 0., -1., SQRT_2, 0., 0.];
        let x = cone.unpack_matrix(&direction);
        cone.apply_h(nt.r.as_ref(), &direction, &mut out);
        assert!((cone.unpack_matrix(&out) - &g * x * &g).norm_max() < 1e-12);
    }

    #[test]
    fn shifted_quadratic_form_preserves_small_terms_near_the_psd_boundary() {
        let geometry = super::super::test_cone(vec![super::super::Cone::PositiveSemidefinite(2)]);
        let a = 2.0_f64.powi(28);
        let s = [a, SQRT_2 * a, a + 1.0];
        let y = [1.0 + a.recip(), -SQRT_2, 1.0];
        let scaling = geometry.scaling(&s, &y).unwrap();
        let shift = 0.25;
        let form =
            |initial| scaling.shifted_quadratic_form(initial, shift, scaling.kkt_diagonal(), &y);

        // Y = S⁻¹ and Hy = s, so yᵀHy = tr(YS) = 2 despite individual terms of order a.
        let quadratic = form(0.0);
        let expected = 2.0 + shift * (y[0] * y[0] + 3.0);
        assert!((quadratic - expected).abs() < 1e-6);
        let initial = a.recip();
        assert!((form(initial) - quadratic - initial).abs() < 1e-14);
    }

    #[test]
    fn packed_kkt_entry_preserves_cancelling_products() {
        // -1 + (1 + t)(1 - t) = -t², but the second product rounds to 1.
        let t = 2.0_f64.powi(-27);
        let g = faer::mat![[1., 1. - t, 1. + t], [1. - t, 6., -1.], [1. + t, -1., 6.],];
        assert_eq!(h_entry(g.as_ref(), (0, 1), (0, 2)), -t * t);
    }

    #[test]
    fn dense_kkt_entries_match_the_packed_scaling_operator() {
        let geometry = super::super::test_cone(vec![super::super::Cone::PositiveSemidefinite(3)]);
        let s = [3.0, -SQRT_2, 2.0, 0.0, 0.5 * SQRT_2, 1.0];
        let y = [2.0, SQRT_2, 2.0, -0.5 * SQRT_2, 0.0, 3.0];
        let scaling = geometry.scaling(&s, &y).unwrap();
        let (mut off, mut expansion) = (Vec::new(), Vec::new());
        scaling.write_kkt_coupling(&mut off, &mut expansion);
        assert_eq!(off.len(), 15);
        assert!(expansion.is_empty());
        let mut off = off.into_iter();
        for j in 0..6 {
            let mut basis = [0.0; 6];
            basis[j] = 1.0;
            let mut column = [0.0; 6];
            scaling.mul(&basis, &mut column);
            assert!((scaling.kkt_diagonal()[j] - column[j]).abs() < 1e-12);
            for &h in &column[..j] {
                assert!((off.next().unwrap() + h).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn corrector_solves_the_scaled_complementarity_equation() {
        // S = Y gives W = I. Λ = diag(2, 1), ΔS = diag(1, 0), and
        // ΔY has ones off diagonal. Thus (Λ Z + Z Λ)₀₁ = 3 Z₀₁ = -1.
        let geometry = super::super::test_cone(vec![super::super::Cone::PositiveSemidefinite(2)]);
        let y = [2.0, 0.0, 1.0];
        let scaling = geometry.scaling(&y, &y).unwrap();
        let mut z = [0.0; 3];
        scaling.correction(&y, &[1.0, 0.0, 0.0], &[0.0, SQRT_2, 0.0], &mut z);
        for (actual, expected) in z.into_iter().zip([0.0, -SQRT_2 / 3.0, 0.0]) {
            assert!((actual - expected).abs() < 1e-14);
        }
    }

    #[test]
    fn nt_scaling_requires_two_interior_points() {
        let cone = PositiveSemidefiniteCone::new(2);
        let identity = [1., 0., 1.];
        let boundary = [1., 0., 0.];
        assert!(cone.nt_scaling(&boundary, &identity).is_err());
        assert!(cone.nt_scaling(&identity, &boundary).is_err());
    }
}
