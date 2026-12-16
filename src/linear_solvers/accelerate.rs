//! Apple Accelerate sparse LDLᵀ with retained symbolic analysis and workspaces.

use std::{ffi::c_void, ptr::NonNull};

use super::{
    LinearSystemError,
    backend::{LinearSolverBackend, RefinementAction, RefinementReport, RefinementStatus},
    factorization::TriangleSource,
};
use crate::CscMatrix;

unsafe extern "C" {
    fn cpo3_accelerate_available() -> bool;
    fn cpo3_accelerate_new(
        n: i32,
        columns: *mut i64,
        rows: *mut i32,
        status: *mut i32,
    ) -> *mut c_void;
    fn cpo3_accelerate_free(factor: *mut c_void);
    fn cpo3_accelerate_factor(factor: *mut c_void, values: *mut f64) -> i32;
    fn cpo3_accelerate_solve(factor: *mut c_void, columns: i32, rhs: *mut f64) -> i32;
}

pub(super) fn available() -> bool {
    // SAFETY: This only queries the running OS version.
    unsafe { cpo3_accelerate_available() }
}

pub(super) struct AccelerateFactorization {
    handle: NonNull<c_void>,
    // The C handle borrows these buffers until Drop; their allocations never move.
    _columns: Vec<i64>,
    _rows: Vec<i32>,
    pub(super) values: Vec<f64>,
    pub(super) source: TriangleSource,
    dim: usize,
    floor: f64,
    positive_only: bool,
}

// SAFETY: The handle owns its symbolic/numeric factors and work buffers.
// The borrowed CSC arrays move with it and their allocations stay fixed.
// Access to the handle remains exclusive across thread transfers.
unsafe impl Send for AccelerateFactorization {}

impl LinearSolverBackend for AccelerateFactorization {
    fn analyze(
        matrix: CscMatrix,
        variable_positions: &[usize],
        _signs: &[i8],
        threads: usize,
    ) -> Result<Self, LinearSystemError> {
        if threads != 0 {
            return Err(LinearSystemError::Unavailable(
                "Accelerate supports only threads=0; its sparse solver has no per-solve thread cap"
                    .into(),
            ));
        }
        if !available() {
            return Err(LinearSystemError::Unavailable(
                "Accelerate requires macOS 13 or later".into(),
            ));
        }
        let dim = matrix.rows();
        let n = i32::try_from(dim).map_err(|_| {
            LinearSystemError::Factorization("Accelerate matrix dimension exceeds i32".into())
        })?;
        // Accelerate reads the CSC values in place.
        let source = TriangleSource::new(variable_positions, None);
        let mut columns = matrix
            .column_pointers()
            .iter()
            .map(|&v| v as i64)
            .collect::<Vec<_>>();
        let mut rows = matrix
            .row_indices()
            .iter()
            .map(|&v| v as i32)
            .collect::<Vec<_>>();
        let mut status = 0;
        // SAFETY: Validated upper CSC; all indices fit i32 after checking dim.
        // Column offsets fit i64 because Rust allocations cannot exceed isize::MAX.
        let handle =
            unsafe { cpo3_accelerate_new(n, columns.as_mut_ptr(), rows.as_mut_ptr(), &mut status) };
        let handle = NonNull::new(handle).ok_or_else(|| error(status))?;
        let values = matrix.into_parts().2;
        Ok(Self {
            handle,
            _columns: columns,
            _rows: rows,
            values,
            source,
            dim,
            floor: 0.0,
            positive_only: false,
        })
    }

    fn reset_regularization(&mut self) {
        self.floor = 0.0;
        self.positive_only = false;
    }

    fn factorize(&mut self, entries: &[f64]) -> Result<(), LinearSystemError> {
        self.source.gather(entries, &mut self.values);
        // SBK pivots within supernodes and exposes no dynamic pivot bound.
        // On retry protect only the diagonal of the factorization. KKT
        // updates list its entries before any off-diagonal cone couplings.
        if self.floor > 0.0 {
            for &slot in self.source.entries.iter().take(self.dim) {
                let x = self.values[slot];
                if !self.positive_only || x > 0.0 {
                    self.values[slot] = x.abs().max(self.floor).copysign(x);
                }
            }
        }
        // SAFETY: The live handle and its fixed CSC buffers remain owned by self.
        let status =
            unsafe { cpo3_accelerate_factor(self.handle.as_ptr(), self.values.as_mut_ptr()) };
        match status {
            // SparseFactorizationFailed or SparseMatrixIsSingular.
            -1 | -2 => Err(LinearSystemError::Singular),
            _ => check(status),
        }
    }

    fn observe_refinement(&mut self, report: &RefinementReport) -> RefinementAction {
        if self.floor == 0.0
            && self.values.len() > self.dim
            && report.iterations > 0
            && report.status != RefinementStatus::Converged
        {
            // If the largest diagonal in a coupled KKT system is positive,
            // stabilize that block first. Flooring small negative entries
            // can distort the constraint equations and stall refinement.
            // Decide once, before the retry changes either block.
            if self.source.entries.len() > self.dim {
                let (mut positive, mut negative) = (0.0_f64, 0.0_f64);
                for &slot in self.source.entries.iter().take(self.dim) {
                    let x = self.values[slot];
                    positive = positive.max(x);
                    negative = negative.max(-x);
                }
                self.positive_only = positive > negative;
            }
            self.floor = f64::EPSILON.sqrt();
            return RefinementAction::Refactor;
        }
        RefinementAction::Accept
    }

    fn solve_in_place(&mut self, rhs: &mut [f64], columns: usize) -> Result<(), LinearSystemError> {
        // SAFETY: The dispatcher validates n * columns entries; columns is one or two.
        check(unsafe {
            cpo3_accelerate_solve(self.handle.as_ptr(), columns as i32, rhs.as_mut_ptr())
        })
    }
}

impl AccelerateFactorization {
    pub(super) fn dim(&self) -> usize {
        self.dim
    }

    /// SBK can report success yet produce a nonfinite triangular solve.
    /// Handle that breakdown exactly like a singular numeric factor.
    pub(super) fn retry_singular(&mut self) -> bool {
        if self.values.len() == self.dim || self.floor >= f64::EPSILON.cbrt() {
            return false;
        }
        self.positive_only = false;
        self.floor = if self.floor == 0.0 {
            f64::EPSILON.sqrt()
        } else {
            f64::EPSILON.cbrt()
        };
        true
    }

    pub(super) fn refactor_entries(
        &mut self,
        entries: &[f64],
        factorizations: &mut usize,
    ) -> Result<(), LinearSystemError> {
        *factorizations += 1;
        match self.factorize(entries) {
            Err(LinearSystemError::Singular) if self.retry_singular() => {
                *factorizations += 1;
                self.factorize(entries)
            }
            result => result,
        }
    }
}

impl Drop for AccelerateFactorization {
    fn drop(&mut self) {
        // SAFETY: The handle is uniquely owned and its borrowed buffers are still live.
        unsafe { cpo3_accelerate_free(self.handle.as_ptr()) };
    }
}

fn error(status: i32) -> LinearSystemError {
    LinearSystemError::Factorization(format!("Accelerate returned status {status}"))
}

fn check(status: i32) -> Result<(), LinearSystemError> {
    if status == 0 {
        Ok(())
    } else {
        Err(error(status))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coupled_retry_selects_which_diagonals_to_protect() {
        if !available() {
            return;
        }
        let floor = f64::EPSILON.sqrt();
        for (positive, expected) in [(2e-12, -1e-12), (1e-12, -floor)] {
            let matrix = CscMatrix::new(
                2,
                2,
                vec![0, 1, 3],
                vec![0, 0, 1],
                vec![positive, 1.0, -1e-12],
            )
            .unwrap();
            let mut factor =
                AccelerateFactorization::analyze(matrix, &[0, 2, 1], &[1, -1], 0).unwrap();
            let entries = [positive, -1e-12, 1.0];
            factor.factorize(&entries).unwrap();
            let report = RefinementReport {
                initial_error: 1.0,
                final_error: 0.9,
                iterations: 2,
                status: RefinementStatus::Stalled,
            };
            assert_eq!(
                factor.observe_refinement(&report),
                RefinementAction::Refactor
            );
            factor.factorize(&entries).unwrap();
            assert_eq!(factor.values, [floor, 1.0, expected]);

            assert!(factor.retry_singular());
            factor.factorize(&entries).unwrap();
            assert_eq!(factor.values[2], -f64::EPSILON.cbrt());
        }
    }

    #[test]
    fn stalled_refinement_protects_the_diagonal_once() {
        if !available() {
            return;
        }
        let matrix =
            CscMatrix::new(2, 2, vec![0, 1, 3], vec![0, 0, 1], vec![4.0, 1.0, -2.0]).unwrap();
        let mut factor = AccelerateFactorization::analyze(matrix, &[0, 2], &[1, -1], 0).unwrap();
        let mut count = 0;
        factor.refactor_entries(&[4.0, -2.0], &mut count).unwrap();
        let mut report = RefinementReport {
            initial_error: 1e-6,
            final_error: 1e-6,
            iterations: 0,
            status: RefinementStatus::IterationLimit,
        };
        assert_eq!(factor.observe_refinement(&report), RefinementAction::Accept);
        report.iterations = 2;
        report.status = RefinementStatus::Stalled;
        assert_eq!(
            factor.observe_refinement(&report),
            RefinementAction::Refactor
        );
        factor.refactor_entries(&[4.0, -2.0], &mut count).unwrap();
        assert_eq!(factor.observe_refinement(&report), RefinementAction::Accept);
        let mut rhs = [6.0, -3.0];
        factor.solve_in_place(&mut rhs, 1).unwrap();
        approx::assert_abs_diff_eq!(rhs.as_slice(), &[1.0, 2.0][..], epsilon = 1e-12);
    }

    #[test]
    fn repeated_refactors_solve_after_diagonal_sign_changes() {
        if !available() {
            return;
        }
        // Include scalar factors (bound elimination can leave a 1x1 KKT matrix)
        // and sign changes on a retained symbolic factorization.
        for dim in [1, 2, 3] {
            let positions = (0..dim).collect::<Vec<_>>();
            let mut factor = AccelerateFactorization::analyze(
                CscMatrix::identity(dim).unwrap(),
                &positions,
                &vec![1; dim],
                0,
            )
            .unwrap();
            let mut count = 0;
            factor
                .refactor_entries(&vec![1.0; dim], &mut count)
                .unwrap();
            for pass in 0..6 {
                let diagonal: Vec<_> = (0..dim)
                    .map(|i| if (i + pass) % 2 == 0 { 2.0 } else { -3.0 })
                    .collect();
                factor.refactor_entries(&diagonal, &mut count).unwrap();
                let mut rhs = diagonal;
                factor.solve_in_place(&mut rhs, 1).unwrap();
                for x in rhs {
                    assert!((x - 1.0).abs() < 1e-12);
                }
            }
            assert_eq!(count, 7);
        }
    }

    #[test]
    fn repeated_refactors_solve_with_one_and_two_by_two_pivots() {
        if !available() {
            return;
        }
        // Tiny diagonals force a 2x2 pivot; later updates exercise both
        // positive and negative definite matrices with the same sparsity.
        let matrix =
            CscMatrix::new(2, 2, vec![0, 1, 3], vec![0, 0, 1], vec![1e-12, 1.0, -1e-12]).unwrap();
        let mut factor = AccelerateFactorization::analyze(matrix, &[0, 2], &[1, -1], 0).unwrap();
        let mut count = 0;
        factor
            .refactor_entries(&[1e-12, -1e-12], &mut count)
            .unwrap();
        for diagonal in [
            [1e-12, -1e-12],
            [3.0, -2.0],
            [-1e-12, 1e-12],
            [-2.0, -3.0],
            [4.0, 2.0],
            [1e-12, -1e-12],
        ] {
            factor.refactor_entries(&diagonal, &mut count).unwrap();
            let mut rhs = [
                diagonal[0] + 2.0,
                1.0 + 2.0 * diagonal[1],
                3.0 * diagonal[0] - 1.0,
                3.0 - diagonal[1],
            ];
            factor.solve_in_place(&mut rhs, 2).unwrap();
            for (x, expected) in rhs.into_iter().zip([1.0, 2.0, 3.0, -1.0]) {
                assert!((x - expected).abs() < 1e-12);
            }
        }
        assert_eq!(count, 7);
    }
}
