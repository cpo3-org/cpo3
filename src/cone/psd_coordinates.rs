use super::{ConeScaling, PositiveSemidefiniteCone};
use crate::{Cone, CscMatrix, Problem};
use faer::Mat;
use std::ops::Range;

/// KKT coordinates for PSD blocks. For R = U Σ Vᵀ, H[X] = (RRᵀ) X (RRᵀ)
/// multiplies entry (i, j) of Uᵀ X U by (σᵢ σⱼ)². These weights stay
/// nonnegative even when forming the same operator in the original packed
/// basis would round away its smallest eigenvalues. If Q is the resulting
/// orthogonal map on packed matrices and D = diag(hᵢ + ρ), substitute
/// y = Q D⁻¹ᐟ² u. The transformed KKT blocks are D⁻¹ᐟ² Qᵀ A and −I.
pub(crate) struct PsdCoordinates<'a> {
    blocks: Vec<(Range<usize>, Mat<f64>)>,
    root: Vec<f64>,
    pub(crate) problem: Problem,
    pub(crate) scaling: ConeScaling<'a>,
    /// Dual parts of the two KKT columns, retained until H Δy is reconstructed.
    pub(crate) shared_dual: Vec<f64>,
    pub(crate) base_dual: Vec<f64>,
}

impl<'a> PsdCoordinates<'a> {
    pub(crate) fn new(problem: &Problem, scaling: &ConeScaling<'a>, shift: f64) -> Option<Self> {
        if !problem
            .cones()
            .iter()
            .any(|c| matches!(c, Cone::PositiveSemidefinite(n) if *n > 1))
        {
            return None;
        }
        let mut rotated = scaling.clone();
        rotated.principal_rows = vec![false; problem.constraint_count()];
        let mut roots = vec![1.0; problem.constraint_count()];
        let mut blocks = Vec::new();
        for ((rows, range, _), cone) in scaling.geometry().scaling_blocks().zip(problem.cones()) {
            let Cone::PositiveSemidefinite(n) = *cone else {
                continue;
            };
            if n <= 1 {
                continue;
            }
            let r = PositiveSemidefiniteCone::scaling_factor(n, &scaling.data[range]);
            // Keep the original KKT representation if the change of basis
            // cannot be computed or its coefficients do not fit in f64.
            let svd = r.svd().ok()?;
            let u = svd.U();
            let sigma = svd.S().column_vector();
            let weights = (0..n).flat_map(|j| (0..=j).map(move |i| (sigma[i] * sigma[j]).powi(2)));
            for (dst, weight) in rotated.diagonal[rows.clone()].iter_mut().zip(weights) {
                *dst = weight;
            }
            for i in rows.clone() {
                roots[i] = (rotated.diagonal[i] + shift).sqrt();
                if !roots[i].is_normal() {
                    return None;
                }
            }
            rotated.principal_rows[rows.clone()].fill(true);
            blocks.push((rows, u.to_owned()));
        }
        let a = Self::rotate_matrix(&blocks, &roots, problem.a());
        let mut b = problem.b().to_vec();
        for (rows, u) in &blocks {
            PositiveSemidefiniteCone::change_basis(u.as_ref(), &mut b[rows.clone()]);
            for i in rows.clone() {
                b[i] /= roots[i];
            }
        }
        if !a.values().iter().chain(&b).all(|v| v.is_finite()) {
            return None;
        }
        let problem = Problem::from_validated(
            problem.p().cloned(),
            problem.c().to_vec(),
            a,
            b,
            problem.cones().to_vec(),
        );
        Some(Self {
            blocks,
            root: roots,
            problem,
            scaling: rotated,
            shared_dual: Vec::new(),
            base_dual: Vec::new(),
        })
    }

    /// Keep a fixed CSC pattern across iterations. Only block-columns that
    /// contain entries in A can acquire new entries under the rotation.
    fn rotate_matrix(
        blocks: &[(Range<usize>, Mat<f64>)],
        roots: &[f64],
        a: &CscMatrix,
    ) -> CscMatrix {
        let mut pointers = vec![0];
        let mut indices = Vec::new();
        let mut values = Vec::new();
        for j in 0..a.columns() {
            let entries = a.column_pointers()[j]..a.column_pointers()[j + 1];
            let (rows, column) = (&a.row_indices()[entries.clone()], &a.values()[entries]);
            let mut at = 0;
            for (range, u) in blocks {
                let lo = at + rows[at..].partition_point(|r| *r < range.start);
                indices.extend_from_slice(&rows[at..lo]);
                values.extend_from_slice(&column[at..lo]);
                at = lo + rows[lo..].partition_point(|r| *r < range.end);
                if lo == at {
                    continue;
                }
                let mut block = vec![0.0; range.len()];
                for k in lo..at {
                    block[rows[k] - range.start] = column[k];
                }
                PositiveSemidefiniteCone::change_basis(u.as_ref(), &mut block);
                indices.extend(range.clone());
                values.extend(block.iter().zip(&roots[range.clone()]).map(|(x, d)| x / d));
            }
            indices.extend_from_slice(&rows[at..]);
            values.extend_from_slice(&column[at..]);
            pointers.push(values.len());
        }
        CscMatrix::from_parts(a.rows(), a.columns(), pointers, indices, values)
    }

    /// Congruence divides each physical diagonal by hᵢ + ρ, including its clamp.
    pub(crate) fn normalize_diagonal(&self, diagonal: &mut [f64], clamped: Option<&mut [f64]>) {
        if let Some(clamped) = clamped {
            for (rows, _) in &self.blocks {
                for i in rows.clone() {
                    clamped[i] /= diagonal[i];
                }
            }
        }
        for (rows, _) in &self.blocks {
            diagonal[rows.clone()].fill(1.0);
        }
    }

    fn transform_column(&self, column: &[f64], scale: impl Fn(f64, f64) -> f64) -> Vec<f64> {
        let mut result = column.to_vec();
        let dual = &mut result[self.problem.variable_count()..];
        for (rows, u) in &self.blocks {
            PositiveSemidefiniteCone::change_basis(u.as_ref(), &mut dual[rows.clone()]);
            for i in rows.clone() {
                dual[i] = scale(dual[i], self.root[i]);
            }
        }
        result
    }

    pub(crate) fn rhs(&self, rhs: &[f64]) -> Vec<f64> {
        self.transform_column(rhs, |value, root| value / root)
    }

    pub(crate) fn seed(&self, seed: &[f64]) -> Vec<f64> {
        self.transform_column(seed, |value, root| value * root)
    }

    pub(crate) fn restore_rows(&self, values: &mut [f64]) {
        for (rows, u) in &self.blocks {
            for i in rows.clone() {
                values[i] /= self.root[i];
            }
            PositiveSemidefiniteCone::change_basis(u.transpose(), &mut values[rows.clone()]);
        }
    }

    /// Apply H before rotating the solved column combination back. Forming it
    /// from an already rounded physical Δy can amplify a one-ULP error by ‖H‖.
    pub(crate) fn mul_step(&mut self, dy: &[f64], delta_tau: f64, out: &mut [f64]) {
        for (i, base) in self.base_dual.iter_mut().enumerate() {
            *base = if self.scaling.principal_rows[i] {
                delta_tau.mul_add(self.shared_dual[i], *base) / self.root[i]
            } else {
                dy[i]
            };
        }
        self.scaling.mul(&self.base_dual, out);
        for (range, u) in &self.blocks {
            PositiveSemidefiniteCone::change_basis(u.transpose(), &mut out[range.clone()]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cone::CompositeCone;
    use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

    #[test]
    fn small_psd_direction_survives_kkt_scaling_and_slack_recovery() {
        // S and Y commute with opposite large eigendirections. In the
        // (1, -1) direction H has weight (1-c)/(1+c), next to its reciprocal.
        let c = 1.0 - 2.0_f64.powi(-30);
        let a = CscMatrix::from_triplets(4, 1, vec![0, 3], vec![0, 0], vec![1.0, 2.0]).unwrap();
        let mixed = Problem::new(
            None,
            vec![1.0],
            a,
            vec![1.0, 0.0, 0.0, 2.0],
            vec![Cone::PositiveSemidefinite(2), Cone::Nonnegative(1)],
        )
        .unwrap();
        let geometry = CompositeCone::new(&mixed).unwrap();
        let scaling = geometry
            .scaling(&[1.0, c * SQRT_2, 1.0, 1.0], &[1.0, -c * SQRT_2, 1.0, 1.0])
            .unwrap();
        let mut psd = PsdCoordinates::new(&mixed, &scaling, 1.0).unwrap();
        assert_eq!(psd.problem.a().row_indices(), &[0, 1, 2, 3]);
        assert_eq!(psd.problem.a().values(), psd.problem.b());
        let low = (0..3)
            .min_by(|&a, &b| psd.scaling.diagonal[a].total_cmp(&psd.scaling.diagonal[b]))
            .unwrap();
        psd.base_dual = vec![0.0; 4];
        psd.shared_dual = vec![0.0; 4];
        psd.shared_dual[low] = psd.root[low];
        let mut hdy = [0.0; 4];
        psd.mul_step(&[0.0, 0.0, 0.0, 2.0], 1.0, &mut hdy);
        let h = (1.0 - c) / (1.0 + c);
        for (actual, expected) in hdy[..3].iter().zip([0.5 * h, -FRAC_1_SQRT_2 * h, 0.5 * h]) {
            assert!((actual - expected).abs() < 1e-5 * h);
        }
        assert_eq!(hdy[3], 2.0);
    }
}
