//! FAER factorization adapter.

use super::{
    LinearSystemError,
    backend::{LinearSolverBackend, RefinementAction, RefinementReport, RefinementStatus},
    factorization::TriangleSource,
};
use crate::CscMatrix;
use ::faer::{
    Conj, MatMut, Par, Side,
    dyn_stack::{MemBuffer, MemStack, StackReq},
    linalg::cholesky::ldlt::factor::LdltRegularization,
    sparse::{SparseColMatRef, SymbolicSparseColMat, linalg::cholesky as sparse_cholesky},
};

// Empirical ceiling on the perturbation in equilibrated coordinates.
const MAX_THRESHOLD: f64 = 1e-3;

fn strong_threshold() -> f64 {
    f64::EPSILON.sqrt()
}

// The geometric mean of machine precision and the stronger pivot floor.
fn weak_threshold() -> f64 {
    f64::EPSILON.powf(0.75)
}

pub(super) struct FaerFactorization {
    /// Pivot threshold for the next numeric factorization. Zero disables replacement.
    threshold: f64,
    /// Pivot threshold used by the current factors.
    factored_threshold: f64,
    /// Expected pivot signs in Faer's elimination order.
    signs: Vec<i8>,
    dim: usize,
    pattern: SymbolicSparseColMat<usize>,
    /// Variable-entry slots in the permuted triangle.
    pub(super) source: TriangleSource,
    pub(super) values: Vec<f64>,
    symbolic: sparse_cholesky::SymbolicCholesky<usize>,
    factor_values: Vec<f64>,
    scratch: MemBuffer,
    parallelism: Par,
}

impl LinearSolverBackend for FaerFactorization {
    fn analyze(
        matrix: CscMatrix,
        variable_positions: &[usize],
        signs: &[i8],
        threads: usize,
    ) -> Result<Self, LinearSystemError> {
        debug_assert_eq!(signs.len(), matrix.rows());
        debug_assert!(signs.iter().all(|&sign| matches!(sign, -1 | 1)));
        let symbolic = sparse_cholesky::factorize_symbolic_cholesky(
            matrix.as_faer().symbolic(),
            Side::Upper,
            sparse_cholesky::SymmetricOrdering::Amd,
            sparse_cholesky::CholeskySymbolicParams::default(),
        )
        .map_err(|error| LinearSystemError::Factorization(format!("Faer symbolic: {error:?}")))?;
        let dim = matrix.rows();
        let (column_pointers, row_indices, values) = matrix.into_parts();
        let pattern =
            SymbolicSparseColMat::new_checked(dim, dim, column_pointers, None, row_indices);
        // Faer's simplicial factorization and triangular solves are sequential.
        // Querying Rayon's thread count would start a pool they never use.
        let parallelism = match symbolic.raw() {
            sparse_cholesky::SymbolicCholeskyRaw::Simplicial(_) => Par::Seq,
            sparse_cholesky::SymbolicCholeskyRaw::Supernodal(_) if threads == 1 => Par::Seq,
            sparse_cholesky::SymbolicCholeskyRaw::Supernodal(_) => Par::rayon(threads),
        };
        let factor_values = vec![0.0; symbolic.len_val()];
        let numeric_scratch = match symbolic.raw() {
            sparse_cholesky::SymbolicCholeskyRaw::Simplicial(_) => {
                sparse_cholesky::simplicial::factorize_simplicial_numeric_ldlt_scratch::<usize, f64>(
                    dim,
                )
            }
            sparse_cholesky::SymbolicCholeskyRaw::Supernodal(raw) => {
                sparse_cholesky::supernodal::factorize_supernodal_numeric_ldlt_scratch::<usize, f64>(
                    raw,
                    parallelism,
                    Default::default(),
                )
            }
        };
        let scratch_requirement = StackReq::any_of(&[
            numeric_scratch,
            symbolic.solve_in_place_scratch::<f64>(2, parallelism),
        ]);
        let scratch = MemBuffer::try_new(scratch_requirement).map_err(|_| {
            LinearSystemError::Factorization("Faer scratch allocation failed".to_owned())
        })?;
        let mut factorization = Self {
            threshold: 0.0,
            factored_threshold: 0.0,
            signs: Vec::new(),
            dim,
            pattern,
            source: TriangleSource::default(),
            values: Vec::new(),
            symbolic,
            factor_values,
            scratch,
            parallelism,
        };
        let values = factorization.permute_input(&values, variable_positions, signs);
        factorization.values = values;
        Ok(factorization)
    }

    fn reset_regularization(&mut self) {
        self.threshold = 0.0;
        self.factored_threshold = 0.0;
    }

    fn factorize(&mut self, entries: &[f64]) -> Result<(), LinearSystemError> {
        self.source.gather(entries, &mut self.values);
        let matrix = SparseColMatRef::new(self.pattern.as_ref(), &self.values);
        let stack = MemStack::new(&mut self.scratch);
        // KKT updates store the diagonal first. Large varying off-diagonals
        // can lose a small pivot to cancellation even with a small residual.
        // Once a floor is active, let factorization and refinement drive escalation.
        if self.threshold == 0.0
            && entries
                .iter()
                .skip(self.dim)
                .any(|v| v.abs() >= strong_threshold().recip())
        {
            self.threshold = strong_threshold();
        }
        self.factored_threshold = self.threshold;
        let regularization = LdltRegularization {
            dynamic_regularization_signs: Some(&self.signs),
            dynamic_regularization_delta: self.threshold,
            dynamic_regularization_epsilon: self.threshold,
        };
        match self.symbolic.raw() {
            sparse_cholesky::SymbolicCholeskyRaw::Simplicial(raw) => {
                sparse_cholesky::simplicial::factorize_simplicial_numeric_ldlt(
                    &mut self.factor_values,
                    matrix,
                    regularization,
                    raw,
                    stack,
                )
            }
            sparse_cholesky::SymbolicCholeskyRaw::Supernodal(raw) => {
                sparse_cholesky::supernodal::factorize_supernodal_numeric_ldlt(
                    &mut self.factor_values,
                    matrix,
                    regularization,
                    raw,
                    self.parallelism,
                    stack,
                    Default::default(),
                )
            }
        }
        .map_err(|error| LinearSystemError::Factorization(format!("Faer numeric: {error:?}")))?;
        if self.threshold > 0.0 {
            // Faer can replace an overflowed pivot and still return success.
            // Reserve a √n margin for accumulated roundoff in elimination.
            // This growth heuristic can trigger a retry before a solve overflows.
            let scale = self.values.iter().map(|x| x.abs()).fold(1.0, f64::max);
            let limit = scale / ((self.dim as f64).sqrt() * f64::EPSILON);
            if self
                .factor_values
                .iter()
                .any(|x| !x.is_finite() || x.abs() > limit)
            {
                return Err(LinearSystemError::Singular);
            }
        }
        Ok(())
    }

    fn observe_refinement(&mut self, report: &RefinementReport) -> RefinementAction {
        if report.iterations == 0
            || self.values.len() == self.dim
            || self.threshold >= strong_threshold()
        {
            return RefinementAction::Accept;
        }
        // Stalling near attainable precision does not justify changing the
        // factors. The cube-root cutoff is an empirical backward-error guard.
        // Raise the floor at most once per factorization, even for paired solves.
        let poor_solve = self.threshold == self.factored_threshold
            && report.initial_error >= f64::EPSILON.cbrt();
        self.threshold = match report.status {
            RefinementStatus::Diverged if poor_solve || !report.final_error.is_finite() => {
                strong_threshold()
            }
            RefinementStatus::Stalled | RefinementStatus::IterationLimit if poor_solve => {
                if self.threshold == 0.0 {
                    weak_threshold()
                } else {
                    strong_threshold()
                }
            }
            _ => return RefinementAction::Accept,
        };
        RefinementAction::Refactor
    }

    fn solve_in_place(
        &mut self,
        vector: &mut [f64],
        columns: usize,
    ) -> Result<(), LinearSystemError> {
        let factor = sparse_cholesky::LdltRef::new(&self.symbolic, &self.factor_values);
        let view = MatMut::from_column_major_slice_mut(vector, self.dim, columns);
        let stack = MemStack::new(&mut self.scratch);
        factor.solve_in_place_with_conj(Conj::No, view, self.parallelism, stack);
        Ok(())
    }
}

impl FaerFactorization {
    // Faer writes replaced pivots as exactly ±threshold. Its supernodal
    // replacement count can omit negative pivots, so inspect D directly.
    fn has_pivot_at_threshold(&self) -> bool {
        match self.symbolic.raw() {
            sparse_cholesky::SymbolicCholeskyRaw::Simplicial(raw) => raw.col_ptr()[..self.dim]
                .iter()
                .any(|&i| self.factor_values[i].abs() == self.threshold),
            sparse_cholesky::SymbolicCholeskyRaw::Supernodal(raw) => {
                let factor =
                    sparse_cholesky::supernodal::SupernodalLdltRef::new(raw, &self.factor_values);
                (0..raw.n_supernodes()).any(|s| {
                    let block = factor.supernode(s).val();
                    (0..block.ncols()).any(|i| block[(i, i)].abs() == self.threshold)
                })
            }
        }
    }

    /// Retry numeric LDLᵀ using the cached pattern, permutation and workspace.
    pub(super) fn refactor_entries(
        &mut self,
        entries: &[f64],
        factorizations: &mut usize,
    ) -> Result<(), LinearSystemError> {
        // Drop an unused floor unless refinement requested a stronger one.
        if self.threshold > 0.0
            && self.threshold == self.factored_threshold
            && !self.has_pivot_at_threshold()
        {
            self.threshold = 0.0;
        }
        loop {
            *factorizations += 1;
            match self.factorize(entries) {
                // A diagonal matrix has no elimination updates to stabilize.
                Err(error) if self.values.len() > self.dim && self.threshold < MAX_THRESHOLD => {
                    // Move quickly past zero pivots and weak floors. If
                    // elimination finished but growth was excessive, approach
                    // the strong floor gradually to limit the perturbation.
                    let mut next = 10.0 * self.threshold;
                    if matches!(error, LinearSystemError::Singular) && next >= strong_threshold() {
                        next = 2.0 * self.threshold;
                    }
                    self.threshold = next.clamp(weak_threshold(), MAX_THRESHOLD);
                }
                result => return result,
            }
        }
    }

    pub(super) fn dim(&self) -> usize {
        self.dim
    }

    /// Cache the input layout expected by Faer's numeric kernel. Preserve the
    /// entry order of its unsorted permutation to preserve floating-point sums.
    fn permute_input(
        &mut self,
        values: &[f64],
        variable_positions: &[usize],
        signs: &[i8],
    ) -> Vec<f64> {
        let perm = self.symbolic.perm().expect("AMD supplies a permutation");
        let (forward, inverse) = perm.arrays();
        self.signs = forward.iter().map(|&i| signs[i]).collect();
        let upper = matches!(
            self.symbolic.raw(),
            sparse_cholesky::SymbolicCholeskyRaw::Simplicial(_)
        );
        let coordinates = |row: usize, column: usize| {
            let (row, column) = (inverse[row], inverse[column]);
            if upper {
                (row.min(column), row.max(column))
            } else {
                (row.max(column), row.min(column))
            }
        };
        let mut pointers = vec![0; self.dim + 1];
        for column in 0..self.dim {
            for &row in &self.pattern.row_idx()
                [self.pattern.col_ptr()[column]..self.pattern.col_ptr()[column + 1]]
            {
                pointers[coordinates(row, column).1 + 1] += 1;
            }
        }
        for column in 0..self.dim {
            pointers[column + 1] += pointers[column];
        }
        let mut next = pointers[..self.dim].to_vec();
        let mut rows = vec![0; values.len()];
        let mut permuted = vec![0.0; values.len()];
        let mut slots = vec![0; values.len()];
        for column in 0..self.dim {
            for position in self.pattern.col_ptr()[column]..self.pattern.col_ptr()[column + 1] {
                let (new_row, new_column) = coordinates(self.pattern.row_idx()[position], column);
                let slot = next[new_column];
                next[new_column] += 1;
                rows[slot] = new_row;
                permuted[slot] = values[position];
                slots[position] = slot;
            }
        }
        self.pattern =
            SymbolicSparseColMat::new_unsorted_checked(self.dim, self.dim, pointers, None, rows);
        self.source = TriangleSource::new(variable_positions, Some(slots));
        permuted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_pivot_retry_preserves_input_and_uses_the_expected_sign() {
        for sign in [-1_i8, 1] {
            let d = f64::from(sign);
            let matrix =
                CscMatrix::from_triplets(2, 2, vec![0, 0, 1], vec![0, 1, 1], vec![d, d, d])
                    .unwrap();
            let mut factor = FaerFactorization::analyze(matrix, &[0, 2], &[sign, sign], 1).unwrap();
            let mut count = 0;
            for expected in [2, 3] {
                factor.refactor_entries(&[d, d], &mut count).unwrap();
                assert_eq!(count, expected);
                assert_eq!(factor.values, [d; 3]);
                assert!(factor.factor_values.contains(&(d * weak_threshold())));
            }
        }
    }

    // Reproduces the excessive factor growth seen in Orca's scp-approach
    // on shot10/sub-000.json, where a refinement solve overflowed.
    #[test]
    fn excessive_finite_growth_retries_with_a_larger_pivot() {
        // The second pivot grows like a² / δ. Choose a so that its growth
        // relative to the input lies between 1/(√2 ε) and 1/ε.
        let delta = weak_threshold();
        let a = 0.75 * delta / f64::EPSILON;
        let matrix =
            CscMatrix::from_triplets(2, 2, vec![0, 0, 1], vec![0, 1, 1], vec![delta, a, -delta])
                .unwrap();
        let mut factor = FaerFactorization::analyze(matrix, &[0, 2], &[1, -1], 1).unwrap();
        factor.threshold = delta;
        let mut count = 0;
        factor
            .refactor_entries(&[delta, -delta], &mut count)
            .unwrap();
        assert_eq!(count, 2);
        assert!(factor.threshold > delta);
    }

    #[test]
    fn refinement_feedback_only_changes_the_next_factorization() {
        let matrix =
            CscMatrix::from_triplets(2, 2, vec![0, 0, 1], vec![0, 1, 1], vec![1.0, 1.0, -1.0])
                .unwrap();
        for (status, threshold, final_error, expected) in [
            (RefinementStatus::Stalled, 0.0, 0.1, weak_threshold()),
            (RefinementStatus::Diverged, 0.0, 5.0, strong_threshold()),
            (
                RefinementStatus::Diverged,
                weak_threshold(),
                f64::INFINITY,
                strong_threshold(),
            ),
            // Poor finite solves must also escalate from a weak floor.
            (
                RefinementStatus::Diverged,
                weak_threshold(),
                5.0,
                strong_threshold(),
            ),
            (
                RefinementStatus::Stalled,
                weak_threshold(),
                0.1,
                strong_threshold(),
            ),
        ] {
            let mut factor =
                FaerFactorization::analyze(matrix.clone(), &[0, 2], &[1, -1], 1).unwrap();
            factor.threshold = threshold;
            factor.factorize(&[1.0, -1.0]).unwrap();
            let original = factor.factor_values.clone();
            let report = RefinementReport {
                initial_error: 0.1,
                final_error,
                iterations: 2,
                status,
            };
            assert_eq!(
                factor.observe_refinement(&report),
                RefinementAction::Refactor
            );
            assert_eq!(factor.factor_values, original);
            assert_eq!(factor.observe_refinement(&report), RefinementAction::Accept);
            factor.refactor_entries(&[1.0, -1.0], &mut 0).unwrap();
            assert_eq!(factor.threshold, expected);
        }
    }

    #[test]
    fn unused_floor_does_not_replace_a_later_small_pivot() {
        let tiny = f64::EPSILON;
        let matrix =
            CscMatrix::from_triplets(2, 2, vec![0, 0, 1], vec![0, 1, 1], vec![1.0, tiny, -1.0])
                .unwrap();
        let mut factor = FaerFactorization::analyze(matrix, &[0, 2], &[1, -1], 1).unwrap();
        let mut count = 0;
        factor.threshold = strong_threshold();
        factor.refactor_entries(&[1.0, -1.0], &mut count).unwrap();
        factor.refactor_entries(&[tiny, -1.0], &mut count).unwrap();

        let mut rhs = [tiny, tiny];
        factor.solve_in_place(&mut rhs, 1).unwrap();
        assert!((rhs[0] - 1.0).abs() < 1e-12);
        assert!(rhs[1].abs() < 1e-12);
        assert_eq!(count, 2);
    }

    #[test]
    fn disabled_pivot_replacement_preserves_tiny_signed_pivots() {
        let matrix =
            CscMatrix::from_triplets(2, 2, vec![0, 1], vec![0, 1], vec![1e-20, -1e-20]).unwrap();
        let mut factor = FaerFactorization::analyze(matrix, &[], &[1, -1], 3).unwrap();
        factor.factorize(&[]).unwrap();
        assert_eq!(factor.parallelism, Par::Seq);
        let mut rhs = vec![1e-20, 1e-20];
        factor.solve_in_place(&mut rhs, 1).unwrap();
        assert!((rhs[0] - 1.0).abs() < 1e-12);
        assert!((rhs[1] + 1.0).abs() < 1e-12);
    }

    fn dense_upper_triangle(n: usize, off_diagonal: f64) -> CscMatrix {
        CscMatrix::from_triplets(
            n,
            n,
            (0..n).flat_map(|column| 0..=column).collect(),
            (0..n)
                .flat_map(|column| std::iter::repeat_n(column, column + 1))
                .collect(),
            (0..n)
                .flat_map(|column| {
                    (0..=column).map(move |row| if row == column { 2.0 } else { off_diagonal })
                })
                .collect(),
        )
        .unwrap()
    }

    #[test]
    fn negative_supernodal_pivots_keep_the_floor() {
        let n = 128;
        let matrix = dense_upper_triangle(n, f64::EPSILON);
        let positions = super::super::factorization::diagonal_positions(&matrix);
        let mut factor = FaerFactorization::analyze(matrix, &positions, &vec![-1; n], 1).unwrap();
        let mut count = 0;
        factor.threshold = strong_threshold();
        let diagonal = vec![-weak_threshold(); n];
        for _ in 0..2 {
            factor.refactor_entries(&diagonal, &mut count).unwrap();
            assert_eq!(factor.factored_threshold, strong_threshold());
        }
        assert_eq!(count, 2);
    }

    #[test]
    fn configured_threads_apply_to_supernodal_factorization_and_solves() {
        let n = 128;
        let matrix = dense_upper_triangle(n, 0.001);
        for threads in [0, 1, 2, 3] {
            let positions = super::super::factorization::diagonal_positions(&matrix);
            let mut factor =
                FaerFactorization::analyze(matrix.clone(), &positions, &vec![1; n], threads)
                    .unwrap();
            factor.factorize(&vec![2.0; n]).unwrap();
            assert!(matches!(
                factor.symbolic.raw(),
                sparse_cholesky::SymbolicCholeskyRaw::Supernodal(_)
            ));
            assert_eq!(
                factor.parallelism,
                if threads == 1 {
                    Par::Seq
                } else {
                    Par::rayon(threads)
                }
            );
            for diagonal in [2.0, 3.0] {
                factor.factorize(&vec![diagonal; n]).unwrap();
                for columns in [1, 2] {
                    let mut rhs = vec![diagonal + 0.001 * (n - 1) as f64; n * columns];
                    factor.solve_in_place(&mut rhs, columns).unwrap();
                    assert!(rhs.iter().all(|value| (value - 1.0).abs() < 1e-12));
                }
            }
        }
    }

    #[test]
    fn cached_permutation_matches_faer_for_both_numeric_kernels() {
        for dense in [false, true] {
            let n: usize = if dense { 128 } else { 8 };
            let mut rows = Vec::new();
            let mut columns = Vec::new();
            let mut values = Vec::new();
            let signs: Vec<i8> = (0..n).map(|i| if i < n / 2 { 1 } else { -1 }).collect();
            for column in 0..n {
                for (row, &sign) in signs.iter().enumerate() {
                    if dense || row.abs_diff(column) <= 1 {
                        rows.push(row);
                        columns.push(column);
                        values.push(if row == column {
                            2.0 * f64::from(sign)
                        } else {
                            0.001 * (1 + (row.min(column) + 3 * row.max(column)) % 7) as f64
                        });
                    }
                }
            }
            let matrix = crate::linear_algebra::take_upper_triangle(
                CscMatrix::from_triplets(n, n, rows, columns, values).unwrap(),
            );
            let mut factor = FaerFactorization::analyze(matrix.clone(), &[], &signs, 1).unwrap();

            assert_eq!(
                matches!(
                    factor.symbolic.raw(),
                    sparse_cholesky::SymbolicCholeskyRaw::Supernodal(_)
                ),
                dense
            );
            let (pointers, rows, values) = matrix.into_parts();
            let pattern = SymbolicSparseColMat::new_checked(n, n, pointers, None, rows);
            let mut reference = vec![0.0; factor.factor_values.len()];
            let mut scratch = MemBuffer::new(
                factor
                    .symbolic
                    .factorize_numeric_ldlt_scratch::<f64>(factor.parallelism, Default::default()),
            );
            // Force replacements in both kernels and compare with Faer's
            // high-level path, which applies the permutation to signs itself.
            for threshold in [0.0, 3.0] {
                factor.threshold = threshold;
                factor.factorize(&[]).unwrap();
                factor
                    .symbolic
                    .factorize_numeric_ldlt(
                        &mut reference,
                        SparseColMatRef::new(pattern.as_ref(), &values),
                        Side::Upper,
                        LdltRegularization {
                            dynamic_regularization_signs: Some(&signs),
                            dynamic_regularization_delta: threshold,
                            dynamic_regularization_epsilon: threshold,
                        },
                        factor.parallelism,
                        MemStack::new(&mut scratch),
                        Default::default(),
                    )
                    .unwrap();
                assert_eq!(factor.factor_values, reference);
            }
        }
    }
}
