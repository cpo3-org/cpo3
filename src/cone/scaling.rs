//! The scaling `H` of the product cone at one iterate.

use std::ops::Range;

use super::{BlockScaling, CompositeCone, CompositeConeError};

/// The scaling `H`, with `H y = s` and `H s^{-1} = y^{-1}`, of every cone
/// block at one interior iterate.
///
/// The diagonal that the KKT matrix stores for `H` is kept for all rows; see
/// [`super::ScalingShape`]. Blocks with a non-diagonal `H` keep further data
/// alongside.
#[derive(Debug)]
pub(crate) struct ConeScaling<'a> {
    cone: &'a CompositeCone,
    diagonal: Vec<f64>,
    data: Vec<f64>,
    /// Whether any block stores KKT entries off the diagonal.
    coupled: bool,
}

impl<'a> ConeScaling<'a> {
    fn allocate(cone: &'a CompositeCone) -> Self {
        let (data_len, coupled) = cone.scaling_storage();
        Self {
            cone,
            diagonal: vec![0.0; cone.dim()],
            data: vec![0.0; data_len],
            coupled,
        }
    }

    /// Compute the scaling at an interior pair `(s, y)`.
    pub(super) fn new(
        cone: &'a CompositeCone,
        s: &[f64],
        y: &[f64],
    ) -> Result<Self, CompositeConeError> {
        cone.ensure_length("s", s)?;
        cone.ensure_length("y", y)?;
        debug_assert!(cone.is_primal_interior(s).unwrap_or(false));
        debug_assert!(cone.is_dual_interior(y).unwrap_or(false));
        let mut scaling = Self::allocate(cone);
        for (rows, data, kernel) in cone.scaling_blocks() {
            kernel.update_scaling(
                &s[rows.clone()],
                &y[rows.clone()],
                &mut scaling.diagonal[rows],
                &mut scaling.data[data],
            )?;
        }
        Ok(scaling)
    }

    /// Compute the scaling at the Jordan identity of the product cone.
    pub(super) fn identity(cone: &'a CompositeCone) -> Self {
        let mut scaling = Self::allocate(cone);
        for (rows, data, kernel) in cone.scaling_blocks() {
            kernel.identity_scaling(&mut scaling.diagonal[rows], &mut scaling.data[data]);
        }
        scaling
    }

    pub(crate) fn cone(&self) -> &'a CompositeCone {
        self.cone
    }

    /// The diagonal `D` that the KKT matrix stores for `H`: the diagonal of
    /// `H`, except on expanded blocks. Zero on equality rows.
    pub(crate) fn kkt_diagonal(&self) -> &[f64] {
        &self.diagonal
    }

    /// Whether any block stores KKT entries off the diagonal.
    pub(crate) fn is_coupled(&self) -> bool {
        self.coupled
    }

    /// Overwrite the rows of coupled blocks in `dy` with those of `exact`.
    /// Diagonal blocks keep their values, so their arithmetic is unchanged.
    pub(crate) fn adopt_coupled_rows(&self, dy: &mut [f64], exact: &[f64]) {
        for (rows, _, kernel) in self.cone.scaling_blocks() {
            if kernel.scaling_shape().is_coupled() {
                dy[rows.clone()].copy_from_slice(&exact[rows]);
            }
        }
    }

    /// Write the KKT entries of every coupled block beyond its diagonal, in
    /// block order, as laid out by [`CompositeCone::kkt_couplings`].
    pub(crate) fn write_kkt_coupling(
        &self,
        off_diagonal: &mut Vec<f64>,
        expansion_diagonal: &mut Vec<f64>,
    ) {
        off_diagonal.clear();
        expansion_diagonal.clear();
        if !self.coupled {
            return;
        }
        for (rows, block_data, kernel) in self.cone.scaling_blocks() {
            let (off, expansion) = kernel.scaling_shape().coupling_len(rows.len());
            if off == 0 && expansion == 0 {
                continue;
            }
            let (off_start, expansion_start) = (off_diagonal.len(), expansion_diagonal.len());
            off_diagonal.resize(off_start + off, 0.0);
            expansion_diagonal.resize(expansion_start + expansion, 0.0);
            kernel.write_kkt_coupling(
                self.block(rows, block_data),
                &mut off_diagonal[off_start..],
                &mut expansion_diagonal[expansion_start..],
            );
        }
    }

    /// Visit each row of -(H + shift I) v and, when requested, its
    /// normalization for refinement. Diagonal blocks use d = D + shift.
    pub(crate) fn visit_shifted_product(
        &self,
        shift: f64,
        d: &[f64],
        v: &[f64],
        normalize: bool,
        mut visit: impl FnMut(usize, f64, f64),
    ) {
        let diagonal_rows = |rows: Range<usize>, visit: &mut dyn FnMut(usize, f64, f64)| {
            for i in rows {
                let term = -d[i] * v[i];
                visit(i, term, term.abs());
            }
        };
        if !self.coupled {
            diagonal_rows(0..v.len(), &mut visit);
            return;
        }
        let (mut product, mut magnitude) = (Vec::new(), Vec::new());
        for (rows, block_data, kernel) in self.cone.scaling_blocks() {
            if !kernel.scaling_shape().is_coupled() {
                diagonal_rows(rows, &mut visit);
                continue;
            }
            let block = self.block(rows.clone(), block_data);
            product.resize(rows.len(), 0.0);
            kernel.mul_scaling(block, &v[rows.clone()], &mut product);
            if normalize {
                magnitude.resize(rows.len(), 0.0);
                kernel.abs_mul_scaling(block, &v[rows.clone()], &mut magnitude);
            }
            for (offset, i) in rows.enumerate() {
                let value = -shift.mul_add(v[i], product[offset]);
                // Scale by the actual block product, just as for a diagonal
                // block. Cancellation can make this tiny. Limit the extra
                // accuracy demanded to half the working digits.
                let scale = if normalize {
                    let bound = shift.mul_add(v[i].abs(), magnitude[offset]);
                    value.abs().max(f64::EPSILON.sqrt() * bound)
                } else {
                    value.abs()
                };
                visit(i, value, scale);
            }
        }
    }

    /// `initial + v' (H + shift I) v`, with `d = D + shift` on diagonal blocks.
    /// Multiplying the nonnegative weight first avoids an intermediate square
    /// overflowing or underflowing when the weighted square is representable.
    pub(crate) fn shifted_quadratic_form(
        &self,
        initial: f64,
        shift: f64,
        d: &[f64],
        v: &[f64],
    ) -> f64 {
        if !self.coupled {
            return v.iter().zip(d).fold(initial, |sum, (&value, &weight)| {
                sum + (weight * value) * value
            });
        }
        let mut sum = initial;
        let mut product = Vec::new();
        for (rows, block_data, kernel) in self.cone.scaling_blocks() {
            if !kernel.scaling_shape().is_coupled() {
                for i in rows {
                    sum += (d[i] * v[i]) * v[i];
                }
                continue;
            }
            kernel.accumulate_shifted_quadratic_form(
                self.block(rows.clone(), block_data),
                shift,
                &v[rows],
                &mut sum,
                &mut product,
            );
        }
        sum
    }

    /// Write `H v`.
    #[cfg(test)]
    pub(crate) fn mul(&self, v: &[f64], out: &mut [f64]) {
        for (rows, block_data, kernel) in self.cone.scaling_blocks() {
            kernel.mul_scaling(
                self.block(rows.clone(), block_data),
                &v[rows.clone()],
                &mut out[rows],
            );
        }
    }

    /// Write the centering target `mu y^{-1}`; zero on equality rows.
    pub(crate) fn centering_target(&self, y: &[f64], mu: f64, out: &mut [f64]) {
        if mu == 0.0 {
            out.fill(0.0);
            return;
        }
        for (rows, data, kernel) in self.cone.scaling_blocks() {
            kernel.centering_target(
                self.block(rows.clone(), data),
                &y[rows.clone()],
                mu,
                &mut out[rows],
            );
        }
    }

    /// Largest affine step that keeps both sides of every block feasible.
    pub(crate) fn affine_step_length(
        &self,
        s: &[f64],
        y: &[f64],
        ds: &[f64],
        dy: &[f64],
    ) -> Result<f64, CompositeConeError> {
        self.cone.ensure_length("ds", ds)?;
        self.cone.ensure_length("dy", dy)?;
        let mut alpha = 1.0_f64;
        for (rows, data, kernel) in self.cone.scaling_blocks() {
            alpha = alpha.min(kernel.affine_step_length(
                self.block(rows.clone(), data),
                &s[rows.clone()],
                &y[rows.clone()],
                &ds[rows.clone()],
                &dy[rows],
            )?);
        }
        Ok(alpha)
    }

    /// Write the Mehrotra second-order correction for the affine slack and
    /// dual displacements; equality rows of `out` are left unchanged.
    pub(crate) fn correction(&self, y: &[f64], ds: &[f64], dy: &[f64], out: &mut [f64]) {
        for (rows, block_data, kernel) in self.cone.scaling_blocks() {
            kernel.correction(
                self.block(rows.clone(), block_data),
                &y[rows.clone()],
                &ds[rows.clone()],
                &dy[rows.clone()],
                &mut out[rows],
            );
        }
    }

    fn block(&self, rows: Range<usize>, data: Range<usize>) -> BlockScaling<'_> {
        BlockScaling {
            diagonal: &self.diagonal[rows],
            data: &self.data[data],
        }
    }
}
