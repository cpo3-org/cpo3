//! Intel oneMKL PARDISO, loaded at runtime with an explicit 64-bit integer ABI.

use std::{ffi::c_void, path::PathBuf, sync::OnceLock};

use libloading::Library;

use super::{
    LinearSystemError,
    backend::{LinearSolverBackend, RefinementAction, RefinementReport, RefinementStatus},
    factorization::TriangleSource,
    library_error,
};
use crate::CscMatrix;
use ::faer::{
    dyn_stack::{MemBuffer, MemStack},
    sparse::linalg::amd,
};

type Pardiso = unsafe extern "C" fn(
    *mut *mut c_void,
    *const i64,
    *const i64,
    *const i64,
    *const i64,
    *const i64,
    *const f64,
    *const i64,
    *const i64,
    *mut i64,
    *const i64,
    *mut i64,
    *const i64,
    *mut f64,
    *mut f64,
    *mut i64,
);
type SetThreads = unsafe extern "C" fn(i32) -> i32;

struct Mkl {
    _library: Library,
    pardiso: Pardiso,
    set_threads: SetThreads,
}

impl Mkl {
    fn load() -> Result<Self, String> {
        let names: &[&str] = if cfg!(target_os = "windows") {
            &["mkl_rt.3.dll", "mkl_rt.2.dll", "mkl_rt.dll"]
        } else if cfg!(target_os = "macos") {
            &["libmkl_rt.2.dylib", "libmkl_rt.dylib"]
        } else {
            &["libmkl_rt.so.3", "libmkl_rt.so.2", "libmkl_rt.so"]
        };
        let paths = if let Some(path) = std::env::var_os("CPO3_MKL_RT") {
            vec![PathBuf::from(path)]
        } else {
            let mut paths = Vec::new();
            if let Some(root) = std::env::var_os("MKLROOT") {
                for directory in ["lib", "lib/intel64", "bin", "bin/intel64"] {
                    paths.extend(
                        names
                            .iter()
                            .map(|name| PathBuf::from(&root).join(directory).join(name)),
                    );
                }
            }
            paths.extend(names.iter().map(PathBuf::from));
            paths
        };
        let mut last_error = String::new();
        for path in paths {
            // SAFETY: Load the user-installed MKL runtime and retain it for the
            // lifetime of the function pointers. pardiso_64 always uses i64,
            // independently of MKL_INTERFACE_LAYER.
            let loaded = unsafe {
                Library::new(&path).and_then(|library| {
                    let pardiso = *library.get::<Pardiso>(b"pardiso_64\0")?;
                    // The lowercase header name is a macro for this C symbol;
                    // the exported lowercase symbol uses Fortran's pointer ABI.
                    let set_threads = *library.get::<SetThreads>(b"MKL_Set_Num_Threads_Local\0")?;
                    Ok(Self {
                        _library: library,
                        pardiso,
                        set_threads,
                    })
                })
            };
            match loaded {
                Ok(mkl) => return Ok(mkl),
                Err(error) => last_error = format!("{}: {}", path.display(), library_error(error)),
            }
        }
        Err(format!(
            "Intel MKL runtime unavailable; set CPO3_MKL_RT to its shared library before starting the process ({last_error})"
        ))
    }
}

fn mkl() -> Result<&'static Mkl, LinearSystemError> {
    static MKL: OnceLock<Result<Mkl, String>> = OnceLock::new();
    MKL.get_or_init(Mkl::load)
        .as_ref()
        .map_err(|error| LinearSystemError::Unavailable(error.clone()))
}

pub(super) fn available() -> bool {
    mkl().is_ok()
}

fn amd_ordering(matrix: &CscMatrix) -> Result<Vec<i64>, LinearSystemError> {
    let n = matrix.rows();
    let mut order = vec![0_usize; n];
    let mut inverse = vec![0_usize; n];
    let mut scratch = MemBuffer::try_new(amd::order_scratch::<usize>(n, matrix.values().len()))
        .map_err(|_| LinearSystemError::Factorization("could not allocate AMD workspace".into()))?;
    amd::order(
        &mut order,
        &mut inverse,
        matrix.as_faer().symbolic(),
        amd::Control {
            aggressive: false,
            ..Default::default()
        },
        MemStack::new(&mut scratch),
    )
    .map_err(|e| LinearSystemError::Factorization(format!("AMD ordering failed: {e:?}")))?;
    Ok(order.into_iter().map(|j| j as i64).collect())
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Regularization {
    None,
    Negative,
    Both,
}

pub(super) struct PardisoFactorization {
    permutation: Vec<i64>,
    expected_positive: i64,
    coupled: bool,
    regularization: Regularization,
    mkl: &'static Mkl,
    handle: [*mut c_void; 64],
    iparm: [i64; 64],
    n: i64,
    pointers: Vec<i64>,
    indices: Vec<i64>,
    pub(super) values: Vec<f64>,
    pub(super) source: TriangleSource,
    scratch: Vec<f64>,
    threads: i32,
}

// SAFETY: The PARDISO handle belongs to one factorization, and the MKL
// thread-local setting is installed and restored within each call.
// Access to the handle remains exclusive across thread transfers.
unsafe impl Send for PardisoFactorization {}

impl LinearSolverBackend for PardisoFactorization {
    fn analyze(
        matrix: CscMatrix,
        variable_positions: &[usize],
        signs: &[i8],
        threads: usize,
    ) -> Result<Self, LinearSystemError> {
        let mkl = mkl()?;
        let threads = i32::try_from(threads)
            .map_err(|_| LinearSystemError::Unavailable("PARDISO threads must fit i32".into()))?;
        let n = matrix.rows();
        debug_assert_eq!(signs.len(), n);
        let permutation = amd_ordering(&matrix)?;
        // PARDISO expects upper CSR, the transpose of our upper CSC. Include
        // every diagonal slot, even a structural zero, as required by MKL.
        let mut pointers = vec![0_i64; n + 1];
        for &row in matrix.row_indices() {
            pointers[row + 1] += 1;
        }
        for row in 0..n {
            if matrix.get(row, row).is_none() {
                pointers[row + 1] += 1;
            }
        }
        for row in 0..n {
            pointers[row + 1] += pointers[row];
        }
        let mut next = pointers[..n]
            .iter()
            .map(|&v| v as usize)
            .collect::<Vec<_>>();
        let nnz = pointers[n] as usize;
        let mut indices = vec![0; nnz];
        let mut values = vec![0.0; nnz];
        for (row, next_slot) in next.iter_mut().enumerate() {
            let slot = *next_slot;
            indices[slot] = row as i64;
            values[slot] = matrix.get(row, row).unwrap_or(0.0);
            *next_slot += 1;
        }
        // The CSR slot of each CSC position; the diagonal leads each row.
        let mut slots = vec![0; matrix.values().len()];
        for column in 0..n {
            let range = matrix.column_pointers()[column]..matrix.column_pointers()[column + 1];
            for ((slot_of, &row), &value) in slots[range.clone()]
                .iter_mut()
                .zip(&matrix.row_indices()[range.clone()])
                .zip(&matrix.values()[range])
            {
                if row == column {
                    *slot_of = pointers[row] as usize;
                    continue;
                }
                let slot = next[row];
                indices[slot] = column as i64;
                values[slot] = value;
                *slot_of = slot;
                next[row] += 1;
            }
        }
        let source = TriangleSource::new(variable_positions, Some(slots));
        let mut iparm = [0; 64];
        iparm[0] = 1; // Explicit controls.
        iparm[4] = 1; // Use our zero-based AMD permutation.
        iparm[7] = 0; // cpo3 performs and counts iterative refinement.
        iparm[9] = 13; // Relative pivot perturbation of 1e-13.
        iparm[20] = 3; // Bunch-Kaufman, without automatic refinement after perturbed pivots.
        iparm[26] = 1; // Check CSR during analysis.
        iparm[34] = 1; // Zero-based indices.
        // Scaling/matching stay disabled: symbolic analysis must remain valid
        // across diagonal updates, and Ruiz already scales the problem.
        let mut factor = Self {
            expected_positive: signs.iter().filter(|&&sign| sign > 0).count() as i64,
            permutation,
            // KKT updates list all diagonals before any cone couplings.
            coupled: variable_positions.len() > n,
            regularization: Regularization::None,
            mkl,
            handle: [std::ptr::null_mut(); 64],
            iparm,
            n: n as i64,
            pointers,
            indices,
            values,
            source,
            scratch: Vec::new(),
            threads,
        };
        factor.call(11, 1, &mut 0.0, &mut 0.0)?;
        Ok(factor)
    }

    fn reset_regularization(&mut self) {
        self.regularization = Regularization::None;
        self.iparm[9] = 13;
    }

    fn factorize(&mut self, entries: &[f64]) -> Result<(), LinearSystemError> {
        self.source.gather(entries, &mut self.values);
        if self.regularization != Regularization::None {
            // Each upper CSR row starts with its diagonal. Only the factor
            // changes, so refinement still targets the original KKT system.
            let floor = f64::EPSILON.sqrt();
            for &slot in &self.pointers[..self.n as usize] {
                let x = &mut self.values[slot as usize];
                if *x < 0.0 || (self.regularization == Regularization::Both && *x > 0.0) {
                    *x = x.abs().max(floor).copysign(*x);
                }
            }
        }
        self.call(22, 1, &mut 0.0, &mut 0.0)
    }

    fn observe_refinement(&mut self, report: &RefinementReport) -> RefinementAction {
        // Stalled refinement can still return an accurate iterate. Retry
        // only when the corrections diverge and MKL reports suspect pivots.
        if report.iterations > 0
            && report.status == RefinementStatus::Diverged
            && (self.iparm[13] > 0 || self.iparm[21] != self.expected_positive)
            && self.enable_regularization()
        {
            return RefinementAction::Refactor;
        }
        RefinementAction::Accept
    }

    fn solve_in_place(&mut self, rhs: &mut [f64], columns: usize) -> Result<(), LinearSystemError> {
        self.scratch.resize(rhs.len(), 0.0);
        let output = self.scratch.as_mut_ptr();
        self.call(33, columns as i64, rhs.as_mut_ptr(), output)?;
        rhs.copy_from_slice(&self.scratch);
        Ok(())
    }
}

impl PardisoFactorization {
    pub(super) fn dim(&self) -> usize {
        self.n as usize
    }

    fn enable_regularization(&mut self) -> bool {
        // Protect both sides for coupled blocks or unexpected inertia.
        // Otherwise preserve the original positive diagonal.
        let next = if self.coupled || self.iparm[21] != self.expected_positive {
            Regularization::Both
        } else {
            Regularization::Negative
        };
        if self.regularization >= next || self.values.len() == self.dim() {
            return false;
        }
        // Switch once to a relative pivot threshold near sqrt(machine epsilon).
        // PARDISO takes the negative base-10 exponent.
        self.iparm[9] = 8;
        self.regularization = next;
        true
    }

    fn call(
        &mut self,
        phase: i64,
        columns: i64,
        rhs: *mut f64,
        out: *mut f64,
    ) -> Result<(), LinearSystemError> {
        let mut error = 0;
        // SAFETY: All arrays have the documented PARDISO sizes and remain live
        // throughout the synchronous call. Only phases 11/22/33/-1 are used.
        // The solve dispatcher validates both RHS dimensions. MKL's local
        // thread setting is restored before returning, including on errors.
        unsafe {
            let previous = (self.mkl.set_threads)(self.threads);
            (self.mkl.pardiso)(
                self.handle.as_mut_ptr(),
                &1,
                &1,
                &-2,
                &phase,
                &self.n,
                self.values.as_ptr(),
                self.pointers.as_ptr(),
                self.indices.as_ptr(),
                self.permutation.as_mut_ptr(),
                &columns,
                self.iparm.as_mut_ptr(),
                &0,
                rhs,
                out,
                &mut error,
            );
            (self.mkl.set_threads)(previous);
        }
        match error {
            0 => Ok(()),
            -4 => Err(LinearSystemError::Singular),
            _ => Err(LinearSystemError::Factorization(format!(
                "PARDISO phase {phase} returned error {error}"
            ))),
        }
    }

    pub(super) fn refactor_entries(
        &mut self,
        entries: &[f64],
        factorizations: &mut usize,
    ) -> Result<(), LinearSystemError> {
        *factorizations += 1;
        match self.factorize(entries) {
            Err(LinearSystemError::Singular) if self.enable_regularization() => {
                *factorizations += 1;
                self.factorize(entries)
            }
            result => result,
        }
    }
}

impl Drop for PardisoFactorization {
    fn drop(&mut self) {
        let _ = self.call(-1, 1, &mut 0.0, &mut 0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_requires_divergence_and_suspect_pivots() {
        if !available() {
            return;
        }
        let mut report = RefinementReport {
            initial_error: 1.0,
            final_error: 0.9,
            iterations: 2,
            status: RefinementStatus::Stalled,
        };
        let tiny = f64::EPSILON;
        let floor = tiny.sqrt();
        for (positions, positive, perturbed, expected) in
            [(&[0, 2][..], 1, 1, tiny), (&[0, 2, 1][..], 0, 0, floor)]
        {
            let entries = &[tiny, -tiny, 1.0][..positions.len()];
            let matrix = CscMatrix::from_triplets(
                2,
                2,
                vec![0, 0, 1],
                vec![0, 1, 1],
                vec![tiny, 1.0, -tiny],
            )
            .unwrap();
            let mut factor = PardisoFactorization::analyze(matrix, positions, &[1, -1], 1).unwrap();
            factor.factorize(entries).unwrap();
            // Simulate MKL's diagnostics independently of its choice of pivots.
            factor.iparm[21] = 1;
            factor.iparm[13] = 0;
            assert_eq!(factor.observe_refinement(&report), RefinementAction::Accept);
            factor.iparm[21] = positive;
            factor.iparm[13] = perturbed;
            report.status = RefinementStatus::Converged;
            assert_eq!(factor.observe_refinement(&report), RefinementAction::Accept);
            report.status = RefinementStatus::Stalled;
            assert_eq!(factor.observe_refinement(&report), RefinementAction::Accept);
            report.status = RefinementStatus::Diverged;
            assert_eq!(
                factor.observe_refinement(&report),
                RefinementAction::Refactor
            );
            assert_eq!(factor.observe_refinement(&report), RefinementAction::Accept);
            factor.factorize(entries).unwrap();
            assert_eq!(factor.iparm[9], 8);
            assert_eq!(factor.values, [expected, 1.0, -floor]);

            if expected == tiny {
                // A later inertia mismatch can require two-sided protection.
                factor.iparm[21] = 0;
                assert_eq!(
                    factor.observe_refinement(&report),
                    RefinementAction::Refactor
                );
                factor.factorize(entries).unwrap();
                assert_eq!(factor.values, [floor, 1.0, -floor]);
            }
            factor.reset_regularization();
            factor.factorize(entries).unwrap();
            assert_eq!(factor.iparm[9], 13);
            assert_eq!(factor.values, [tiny, 1.0, -tiny]);
        }
    }
}
