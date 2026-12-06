//! The contract each cone implementation fulfils: [`ConeKernel`], the
//! [`ScalingShape`] of its block in the KKT system, and the [`BlockScaling`]
//! view through which it reads its part of a [`ConeScaling`](super::ConeScaling).

use super::CompositeConeError;

/// A common positive multiplier preserves every cone block under Ruiz row scaling.
pub(super) fn uniform_row_scaling(scales: &mut [f64]) {
    let mean = scales.iter().sum::<f64>() / scales.len() as f64;
    scales.fill(mean);
}

/// Fractions of the step to each block's boundary that an iteration takes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StepFractions {
    /// For blocks without their own fraction, such as the nonnegative cone.
    pub(crate) default: f64,
    /// For second-order cone blocks.
    pub(crate) second_order: f64,
}

#[cfg(test)]
impl StepFractions {
    pub(crate) const UNIT: Self = Self {
        default: 1.0,
        second_order: 1.0,
    };
}

/// Which member of the primal–dual pair a vector belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConeSide {
    Primal,
    Dual,
}

/// Structure of a block's scaling matrix in the KKT system.
///
/// The KKT matrix stores `-(D + shift I)` on the block's diagonal, where `D`
/// is the block's
/// [`ConeScaling::kkt_diagonal`](super::ConeScaling::kkt_diagonal). Only
/// `Dense` and `Expanded` blocks store further entries, written by
/// [`ConeKernel::write_kkt_coupling`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScalingShape {
    /// Identically zero, as for equality rows.
    Zero,
    /// Diagonal, with strictly positive entries at interior points.
    Diagonal,
    /// A dense `H`, stored as the full upper triangle of its block; `D` is
    /// the diagonal of `H`.
    Dense,
    /// `H = D + sum_k e_k e_k' / g_k` with a diagonal `D`. The KKT matrix
    /// appends `rank` rows and columns, the `k`-th holding `e_k` against the
    /// block's rows and `g_k` on its diagonal, so that eliminating them
    /// restores `-(H + shift I)`. Expansion columns with `g_k > 0` are factored
    /// with the primal variables, so `D + shift I` minus the terms with
    /// `g_k < 0` must stay positive definite for the system to be
    /// quasi-definite.
    Expanded { rank: usize },
}

impl ScalingShape {
    /// Whether the KKT matrix stores entries of this block off its diagonal.
    pub(crate) fn is_coupled(self) -> bool {
        matches!(self, Self::Dense | Self::Expanded { .. })
    }

    /// Numbers of off-diagonal and expansion-diagonal KKT entries stored for
    /// a block of `dim` rows.
    pub(crate) fn coupling_len(self, dim: usize) -> (usize, usize) {
        match self {
            Self::Zero | Self::Diagonal => (0, 0),
            Self::Dense => (dim * dim.saturating_sub(1) / 2, 0),
            Self::Expanded { rank } => (rank * dim, rank),
        }
    }
}

/// One block's view of a [`ConeScaling`](super::ConeScaling): the stored
/// diagonal of its `H` and the further data written by
/// [`ConeKernel::update_scaling`].
#[derive(Clone, Copy)]
pub(super) struct BlockScaling<'a> {
    pub(super) diagonal: &'a [f64],
    pub(super) data: &'a [f64],
}

/// The operations the interior-point method needs from one cone block.
///
/// Every slice argument covers exactly this block's rows;
/// [`CompositeCone`](super::CompositeCone) checks lengths and splits
/// product-cone vectors before calling these.
/// `F` is the cone's barrier and `F*` the barrier of its dual cone.
pub(super) trait ConeKernel: std::fmt::Debug + Sync {
    /// Contribution to the barrier parameter `nu` of the product cone.
    fn barrier_parameter(&self, dim: usize) -> usize;

    /// Structure of this block's scaling in the KKT system.
    fn scaling_shape(&self) -> ScalingShape;

    /// Make one Ruiz pass's cumulative row scales of this block admissible:
    /// the cone must be invariant under the row scaling. Separable cones
    /// accept any positive scales.
    fn rectify_row_scaling(&self, _scales: &mut [f64]) {}

    /// Whether `s` lies in the relative interior of the primal cone.
    fn is_primal_interior(&self, s: &[f64]) -> bool;

    /// Whether `y` lies in the interior of the dual cone.
    fn is_dual_interior(&self, y: &[f64]) -> bool;

    /// The unit point `e` of the canonical start: `-∇F(e) = e`, and
    /// `<e, e>` equals the barrier parameter.
    fn unit_point(&self, out: &mut [f64]);

    /// The scaling used by the CVXOPT-style start: the identity on cone rows.
    /// Writes the diagonal and further data as [`ConeKernel::update_scaling`].
    fn identity_scaling(&self, diagonal: &mut [f64], data: &mut [f64]);

    /// The largest `t` with `v - t e` in the closed cone, or `+∞` when the
    /// cone imposes no margin.
    fn margin(&self, v: &[f64]) -> Result<f64, CompositeConeError>;

    /// Shift `v` by `alpha e` towards the interior of the cone on `side`. A
    /// cone without an interior projects onto itself instead.
    fn unit_shift(&self, v: &mut [f64], alpha: f64, side: ConeSide);

    /// Write the slack for a given `Ax`: `b - Ax` projected onto the primal cone.
    fn reconstruct_slack(
        &self,
        b: &[f64],
        ax: &[f64],
        out: &mut [f64],
    ) -> Result<(), CompositeConeError>;

    /// Project `y` onto the dual cone.
    fn project_dual(&self, y: &mut [f64]) -> Result<(), CompositeConeError>;

    /// Move `s` and `y` at least `floor` inside the primal and dual cones.
    fn floor_interior(
        &self,
        s: &mut [f64],
        y: &mut [f64],
        floor: f64,
    ) -> Result<(), CompositeConeError>;

    /// Length of this block's scaling data beyond the diagonal of `H`.
    fn scaling_len(&self, _dim: usize) -> usize {
        0
    }

    /// Compute the scaling `H`, with `H y = s` and `H s^{-1} = y^{-1}`, at an
    /// interior pair: write the diagonal `D` that the KKT matrix stores for
    /// `H` (see [`ScalingShape`]) and the block's further data. Blocks without
    /// a barrier have `H = 0`.
    fn update_scaling(
        &self,
        s: &[f64],
        y: &[f64],
        diagonal: &mut [f64],
        data: &mut [f64],
    ) -> Result<(), CompositeConeError>;

    /// Write `H v`. The default applies a diagonal `H`.
    fn mul_scaling(&self, scaling: BlockScaling<'_>, v: &[f64], out: &mut [f64]) {
        for ((out, h), v) in out.iter_mut().zip(scaling.diagonal).zip(v) {
            *out = h * v;
        }
    }

    /// Add this coupled block's vᵀ(H + shift I)v to the running sum.
    fn accumulate_shifted_quadratic_form(
        &self,
        scaling: BlockScaling<'_>,
        shift: f64,
        v: &[f64],
        sum: &mut f64,
        product: &mut Vec<f64>,
    ) {
        product.resize(v.len(), 0.0);
        self.mul_scaling(scaling, v, product);
        for (&value, &hv) in v.iter().zip(product.iter()) {
            *sum += shift.mul_add(value, hv) * value;
        }
    }

    /// Bound `|H| |v|` componentwise to guard against cancellation when
    /// scaling KKT residuals. The default applies a diagonal `H` exactly.
    fn abs_mul_scaling(&self, scaling: BlockScaling<'_>, v: &[f64], out: &mut [f64]) {
        for ((out, h), v) in out.iter_mut().zip(scaling.diagonal).zip(v) {
            *out = h.abs() * v.abs();
        }
    }

    /// Write the KKT entries of a coupled block beyond its stored diagonal;
    /// they do not depend on the shift. A `Dense` block writes `-H_ij` for
    /// `i < j`, column by column, into `off_diagonal`. An `Expanded` block
    /// writes each `e_k` into `off_diagonal` and each `g_k` into
    /// `expansion_diagonal`. Other blocks store nothing.
    fn write_kkt_coupling(
        &self,
        _scaling: BlockScaling<'_>,
        _off_diagonal: &mut [f64],
        _expansion_diagonal: &mut [f64],
    ) {
    }

    /// Write the centering target `mu y^{-1}` of linearized complementarity.
    fn centering_target(&self, scaling: BlockScaling<'_>, y: &[f64], mu: f64, out: &mut [f64]);

    /// Write the Mehrotra second-order correction, in slack coordinates, for
    /// the affine displacements `ds` and `dy`. `out` starts at `-0.0`, the
    /// exact additive identity; blocks without complementarity leave it.
    fn correction(
        &self,
        scaling: BlockScaling<'_>,
        y: &[f64],
        ds: &[f64],
        dy: &[f64],
        out: &mut [f64],
    );

    /// The fraction of the step to this block's boundary that an iteration
    /// takes, chosen from the configured `fractions`.
    fn step_fraction(&self, fractions: StepFractions) -> f64 {
        fractions.default
    }

    /// The largest step in `[0, 1]` from the interior point `v` along `dv`
    /// that stays in the cone. Non-finite displacements are an error.
    fn step_length(&self, v: &[f64], dv: &[f64]) -> Result<f64, CompositeConeError>;

    /// Common boundary step for the affine predictor, where ds = −s − H dy.
    fn affine_step_length(
        &self,
        _scaling: BlockScaling<'_>,
        s: &[f64],
        y: &[f64],
        ds: &[f64],
        dy: &[f64],
    ) -> Result<f64, CompositeConeError> {
        Ok(self.step_length(s, ds)?.min(self.step_length(y, dy)?))
    }

    /// Complete the warm-start dual residual `r <- r + mu ∇F*(y)` and add
    /// `r' (mu (I + ∇²F*(y)))^{-1} r` to `sum`.
    fn accumulate_local_score(&self, y: &[f64], mu: f64, residual: &mut [f64], sum: &mut f64);
}
