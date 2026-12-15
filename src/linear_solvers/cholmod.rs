//! Runtime-loaded CHOLMOD simplicial LDLᵀ with retained analysis and solve workspace.

use std::{ffi::c_void, path::PathBuf, ptr::NonNull, sync::OnceLock};

use libloading::Library;

use super::{
    LinearSystemError,
    backend::{LinearSolverBackend, RefinementAction, RefinementReport, RefinementStatus},
    factorization::TriangleSource,
    library_error,
};
use crate::CscMatrix;

// Must match Cpo3CholmodApi in cholmod.c. CHOLMOD structs stay opaque to Rust.
#[repr(C)]
struct Api {
    start: unsafe extern "C" fn(*mut c_void) -> i32,
    finish: unsafe extern "C" fn(*mut c_void) -> i32,
    analyze: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void,
    factorize: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> i32,
    solve2: unsafe extern "C" fn(
        i32,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
        *mut c_void,
    ) -> i32,
    free_dense: unsafe extern "C" fn(*mut *mut c_void, *mut c_void) -> i32,
    free_factor: unsafe extern "C" fn(*mut *mut c_void, *mut c_void) -> i32,
}

struct Cholmod {
    _library: Library,
    api: Api,
}

impl Cholmod {
    fn load() -> Result<Self, String> {
        let names: &[&str] = if cfg!(target_os = "windows") {
            &["cholmod.dll", "libcholmod.dll"]
        } else if cfg!(target_os = "macos") {
            &["libcholmod.5.dylib", "libcholmod.dylib"]
        } else {
            &["libcholmod.so.5", "libcholmod.so"]
        };
        let paths = if let Some(path) = std::env::var_os("CPO3_CHOLMOD") {
            vec![PathBuf::from(path)]
        } else {
            let mut paths = Vec::new();
            if let Some(prefix) = std::env::var_os("CONDA_PREFIX") {
                let directory = if cfg!(target_os = "windows") {
                    "Library/bin"
                } else {
                    "lib"
                };
                paths.extend(
                    names
                        .iter()
                        .map(|name| PathBuf::from(&prefix).join(directory).join(name)),
                );
            }
            paths.extend(names.iter().map(PathBuf::from));
            if cfg!(target_os = "macos") {
                for directory in [
                    "/opt/homebrew/opt/suite-sparse/lib",
                    "/usr/local/opt/suite-sparse/lib",
                    "/usr/local/lib",
                    "/opt/local/lib",
                ] {
                    paths.extend(names.iter().map(|name| PathBuf::from(directory).join(name)));
                }
            }
            paths
        };
        let mut load_error = String::new();
        let mut incompatible = None;
        for path in paths {
            // SAFETY: Load a user-installed library and retain it while its
            // symbols are in use. Check its version before passing any structs.
            let library = match unsafe { Library::new(&path) } {
                Ok(library) => library,
                Err(error) => {
                    load_error = format!("{}: {}", path.display(), library_error(error));
                    continue;
                }
            };
            match Self::from_library(library) {
                Ok(cholmod) => return Ok(cholmod),
                Err(error) => incompatible = Some(format!("{}: {error}", path.display())),
            }
        }
        Err(format!(
            "CHOLMOD runtime unavailable; install SuiteSparse with CHOLMOD 5.2.x or 5.3.x, or set CPO3_CHOLMOD to its shared library before starting the process ({})",
            incompatible.unwrap_or(load_error)
        ))
    }

    fn from_library(library: Library) -> Result<Self, String> {
        // SAFETY: The version function only writes three ints; unlike the
        // remaining API it does not depend on CHOLMOD's struct layouts.
        // 5.2 restored the ABI broken in 5.1; 5.3 retains those layouts.
        // Reject other series before calling start or exchanging structs.
        unsafe {
            let version = library
                .get::<unsafe extern "C" fn(*mut i32) -> i32>(b"cholmod_version\0")
                .map_err(library_error)?;
            let mut runtime = [0; 3];
            version(runtime.as_mut_ptr());
            if !matches!(runtime, [5, 2..=3, _]) {
                return Err(format!(
                    "unsupported CHOLMOD version {}.{}.{}; expected 5.2.x or 5.3.x",
                    runtime[0], runtime[1], runtime[2]
                ));
            }
            let api = (|| -> Result<Api, libloading::Error> {
                Ok(Api {
                    start: *library.get(b"cholmod_l_start\0")?,
                    finish: *library.get(b"cholmod_l_finish\0")?,
                    analyze: *library.get(b"cholmod_l_analyze\0")?,
                    factorize: *library.get(b"cholmod_l_factorize\0")?,
                    solve2: *library.get(b"cholmod_l_solve2\0")?,
                    free_dense: *library.get(b"cholmod_l_free_dense\0")?,
                    free_factor: *library.get(b"cholmod_l_free_factor\0")?,
                })
            })()
            .map_err(library_error)?;
            Ok(Self {
                _library: library,
                api,
            })
        }
    }
}

fn cholmod() -> Result<&'static Cholmod, LinearSystemError> {
    static CHOLMOD: OnceLock<Result<Cholmod, String>> = OnceLock::new();
    CHOLMOD
        .get_or_init(Cholmod::load)
        .as_ref()
        .map_err(|error| LinearSystemError::Unavailable(error.clone()))
}

pub(super) fn available() -> bool {
    cholmod().is_ok()
}

unsafe extern "C" {
    fn cpo3_cholmod_new(
        api: *const Api,
        n: usize,
        columns: *mut i64,
        rows: *mut i64,
        values: *mut f64,
        threads: i32,
        status: *mut i32,
    ) -> *mut c_void;
    fn cpo3_cholmod_free(solver: *mut c_void);
    fn cpo3_cholmod_factor(solver: *mut c_void, bound: f64, min_pivot: *mut f64) -> i32;
    fn cpo3_cholmod_solve(solver: *mut c_void, columns: usize, rhs: *mut f64) -> i32;
}

#[derive(Clone, Copy, PartialEq)]
enum Regularization {
    None,
    Pivots,
    PivotsAndPositiveDiagonal,
}

pub(super) struct CholmodFactorization {
    handle: NonNull<c_void>,
    // The C handle borrows these fixed buffers until Drop.
    _columns: Vec<i64>,
    _rows: Vec<i64>,
    pub(super) values: Vec<f64>,
    pub(super) source: TriangleSource,
    dim: usize,
    // Once enabled, keep using dbound but recompute its size at each KKT update.
    regularization: Regularization,
    bound: f64,
    min_pivot: f64,
}

// SAFETY: Each handle owns a private cholmod_common and all of its factors.
// Its borrowed CSC buffers move with it without changing their addresses.
// Access to the handle remains exclusive across thread transfers.
unsafe impl Send for CholmodFactorization {}

impl LinearSolverBackend for CholmodFactorization {
    fn analyze(
        matrix: CscMatrix,
        variable_positions: &[usize],
        signs: &[i8],
        threads: usize,
    ) -> Result<Self, LinearSystemError> {
        // CHOLMOD bounds the magnitude of D using the computed pivot signs.
        // It has no input for the expected signs of the quasi-definite system.
        debug_assert_eq!(signs.len(), matrix.rows());
        let cholmod = cholmod()?;
        let threads = i32::try_from(threads)
            .map_err(|_| LinearSystemError::Unavailable("CHOLMOD threads must fit i32".into()))?;
        let dim = matrix.rows();
        // CHOLMOD reads the CSC values in place.
        let source = TriangleSource::new(variable_positions, None);
        let (columns, rows, mut values) = matrix.into_parts();
        let mut columns = columns.into_iter().map(|v| v as i64).collect::<Vec<_>>();
        let mut rows = rows.into_iter().map(|v| v as i64).collect::<Vec<_>>();
        let mut status = 0;
        // SAFETY: Validated upper CSC. Rust allocations are bounded by isize::MAX,
        // so indices fit i64. All borrowed allocations are retained until Drop.
        // The API and loaded library live in the process-wide OnceLock.
        let handle = unsafe {
            cpo3_cholmod_new(
                &cholmod.api,
                dim,
                columns.as_mut_ptr(),
                rows.as_mut_ptr(),
                values.as_mut_ptr(),
                threads,
                &mut status,
            )
        };
        let handle = NonNull::new(handle).ok_or_else(|| error(status))?;
        Ok(Self {
            handle,
            _columns: columns,
            _rows: rows,
            values,
            source,
            dim,
            regularization: Regularization::None,
            bound: 0.0,
            min_pivot: f64::INFINITY,
        })
    }

    fn reset_regularization(&mut self) {
        self.regularization = Regularization::None;
        self.bound = 0.0;
        self.min_pivot = f64::INFINITY;
    }

    fn factorize(&mut self, entries: &[f64]) -> Result<(), LinearSystemError> {
        self.source.gather(entries, &mut self.values);
        if self.regularization == Regularization::PivotsAndPositiveDiagonal {
            for &slot in self.source.entries.iter().take(self.dim) {
                let x = &mut self.values[slot];
                if *x > 0.0 {
                    *x = x.max(f64::EPSILON.sqrt());
                }
            }
        }
        // A diagonal system has no elimination error to repair.
        self.bound = if self.values.len() == self.dim {
            0.0
        } else {
            pivot_bound(entries, self.dim)
        };
        self.factor_numeric()
    }

    fn observe_refinement(&mut self, report: &RefinementReport) -> RefinementAction {
        // Activate protection only when dbound can change a pivot.
        if self.regularization == Regularization::None
            && self.min_pivot < self.bound
            && report.iterations > 0
            && report.status != RefinementStatus::Converged
        {
            // In a coupled system dbound can become much smaller than
            // √ε. Protect the positive block separately while keeping
            // the scale-sensitive bound for the remaining pivots.
            self.regularization = if self.source.entries.len() > self.dim {
                Regularization::PivotsAndPositiveDiagonal
            } else {
                Regularization::Pivots
            };
            return RefinementAction::Refactor;
        }
        RefinementAction::Accept
    }

    fn solve_in_place(&mut self, rhs: &mut [f64], columns: usize) -> Result<(), LinearSystemError> {
        // SAFETY: The dispatcher validates dim * columns entries; columns is one or two.
        check(unsafe { cpo3_cholmod_solve(self.handle.as_ptr(), columns, rhs.as_mut_ptr()) })
    }
}

// KKT updates list diagonals first, then the changing cone couplings.
// Large couplings can coexist with accurately resolved reciprocal pivots.
// Use the geometric mean of eps and the reciprocal coupling scale,
// with a machine-precision floor in the equilibrated coordinates.
fn pivot_bound(entries: &[f64], dim: usize) -> f64 {
    let scale = entries
        .iter()
        .skip(dim)
        .fold(1.0_f64, |scale, v| scale.max(v.abs()));
    (f64::EPSILON.sqrt() / scale.sqrt()).max(f64::EPSILON)
}

impl CholmodFactorization {
    pub(super) fn dim(&self) -> usize {
        self.dim
    }

    fn factor_numeric(&mut self) -> Result<(), LinearSystemError> {
        let bound = if self.regularization == Regularization::None {
            0.0
        } else {
            self.bound
        };
        // SAFETY: The handle, its CSC buffers and the pivot output are live
        // and uniquely owned for the duration of the call.
        check(unsafe { cpo3_cholmod_factor(self.handle.as_ptr(), bound, &mut self.min_pivot) })
    }

    pub(super) fn refactor_entries(
        &mut self,
        entries: &[f64],
        factorizations: &mut usize,
    ) -> Result<(), LinearSystemError> {
        *factorizations += 1;
        match self.factorize(entries) {
            Err(LinearSystemError::Singular)
                if self.regularization == Regularization::None && self.bound > 0.0 =>
            {
                self.regularization = Regularization::Pivots;
                *factorizations += 1;
                self.factor_numeric()
            }
            result => result,
        }
    }
}

impl Drop for CholmodFactorization {
    fn drop(&mut self) {
        // SAFETY: The handle is uniquely owned and its borrowed buffers are still live.
        unsafe { cpo3_cholmod_free(self.handle.as_ptr()) };
    }
}

fn error(status: i32) -> LinearSystemError {
    if status == 1 {
        LinearSystemError::Singular
    } else {
        LinearSystemError::Factorization(format!("CHOLMOD returned status {status}"))
    }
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
    fn coupled_retry_separates_the_positive_floor_from_dbound() {
        if !available() {
            return;
        }
        let matrix =
            CscMatrix::new(2, 2, vec![0, 1, 3], vec![0, 0, 1], vec![1e-12, 4.0, -1e-12]).unwrap();
        let mut factor = CholmodFactorization::analyze(matrix, &[0, 2, 1], &[1, -1], 1).unwrap();
        let entries = [1e-12, -1e-12, 4.0];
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
        let floor = f64::EPSILON.sqrt();
        assert_eq!(factor.bound, floor / 2.0);
        assert_eq!(factor.values, [floor, 4.0, -1e-12]);
    }

    #[test]
    fn pivot_bound_scales_only_with_changing_off_diagonals() {
        let bound = f64::EPSILON.sqrt();
        assert_eq!(pivot_bound(&[1e20, -1.0], 2), bound);
        assert_eq!(pivot_bound(&[1e20, -1.0, -4.0], 2), bound / 2.0);
        assert_eq!(pivot_bound(&[1.0, -1.0, 1e20], 2), f64::EPSILON);
    }

    #[test]
    fn refactor_recovers_after_a_zero_pivot() {
        if !available() {
            return;
        }
        let mut factor =
            CholmodFactorization::analyze(CscMatrix::identity(2).unwrap(), &[0, 1], &[1, 1], 1)
                .unwrap();
        let mut count = 0;
        factor.refactor_entries(&[1.0, 1.0], &mut count).unwrap();
        assert!(matches!(
            factor.refactor_entries(&[1.0, 0.0], &mut count),
            Err(LinearSystemError::Singular)
        ));
        factor.refactor_entries(&[2.0, -3.0], &mut count).unwrap();
        let mut rhs = [4.0, 6.0];
        factor.solve_in_place(&mut rhs, 1).unwrap();
        assert_eq!(rhs, [2.0, -2.0]);
        assert_eq!(count, 3);
    }

    #[test]
    fn zero_pivot_retries_once_with_cholmods_bound() {
        if !available() {
            return;
        }
        let matrix =
            CscMatrix::from_triplets(2, 2, vec![0, 0, 1], vec![0, 1, 1], vec![1.0; 3]).unwrap();
        let mut factor = CholmodFactorization::analyze(matrix, &[0, 2], &[1, 1], 1).unwrap();
        let mut count = 0;
        factor.refactor_entries(&[1.0, 1.0], &mut count).unwrap();
        assert_eq!(count, 2);
        assert_eq!(factor.min_pivot, f64::EPSILON.sqrt());
        assert_eq!(factor.values, [1.0; 3]);
        factor.refactor_entries(&[1.0, 1.0], &mut count).unwrap();
        assert_eq!(count, 3);
    }

    #[test]
    fn refinement_only_retries_when_the_bound_can_change_a_pivot() {
        if !available() {
            return;
        }
        let matrix =
            CscMatrix::from_triplets(2, 2, vec![0, 0, 1], vec![0, 1, 1], vec![1.0, 1e-12, -1.0])
                .unwrap();
        let mut factor = CholmodFactorization::analyze(matrix, &[0, 2], &[1, -1], 1).unwrap();
        let mut report = RefinementReport {
            initial_error: 1.0,
            final_error: 0.9,
            iterations: 2,
            status: RefinementStatus::Stalled,
        };
        factor.factorize(&[1.0, -1.0]).unwrap();
        assert_eq!(factor.observe_refinement(&report), RefinementAction::Accept);
        factor.factorize(&[1.0, -1e-12]).unwrap();
        report.status = RefinementStatus::Converged;
        assert_eq!(factor.observe_refinement(&report), RefinementAction::Accept);
        report.status = RefinementStatus::IterationLimit;
        report.iterations = 0;
        assert_eq!(factor.observe_refinement(&report), RefinementAction::Accept);
        report.status = RefinementStatus::Diverged;
        report.iterations = 1;
        assert_eq!(
            factor.observe_refinement(&report),
            RefinementAction::Refactor
        );
        assert_eq!(factor.observe_refinement(&report), RefinementAction::Accept);
        factor.factorize(&[1.0, -1e-12]).unwrap();
        assert_eq!(factor.min_pivot, f64::EPSILON.sqrt());
        let mut rhs = [0.0, 1.0];
        factor.solve_in_place(&mut rhs, 1).unwrap();
        assert!(rhs[1] < 0.0);
    }
}
