//! Python result types and conversion of previous solutions into warm starts.

use std::borrow::Cow;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyAny};

use super::array_slice;
use crate::{Solution, SolutionInfo, WarmStart};

/// Summary information for a completed solve.
#[pyclass(name = "SolutionInfo", module = "cpo3.bindings", frozen)]
pub(super) struct PySolutionInfo {
    inner: SolutionInfo,
}

#[pymethods]
impl PySolutionInfo {
    #[getter]
    fn iters(&self) -> usize {
        self.inner.iters
    }

    #[getter]
    fn solve_time(&self) -> f64 {
        self.inner.solve_time.as_secs_f64()
    }

    #[getter]
    fn pobj(&self) -> f64 {
        self.inner.pobj
    }

    #[getter]
    fn dobj(&self) -> f64 {
        self.inner.dobj
    }

    #[getter]
    fn pres(&self) -> f64 {
        self.inner.pres
    }

    #[getter]
    fn dres(&self) -> f64 {
        self.inner.dres
    }

    #[getter]
    fn comp(&self) -> f64 {
        self.inner.comp
    }

    #[getter]
    fn warm_start_used(&self) -> Option<bool> {
        self.inner.warm_start_used
    }

    /// Whether the CVXOPT-style point started the solve.
    ///
    /// ``False`` covers the canonical point, including after a fallback;
    /// ``None`` when an accepted warm start was used or no interior-point
    /// iterate was formed.
    #[getter]
    fn cvxopt_init_used(&self) -> Option<bool> {
        self.inner.cvxopt_init_used
    }

    #[getter]
    fn presolve_rows_removed(&self) -> usize {
        self.inner.presolve_rows_removed
    }

    #[getter]
    fn presolve_columns_removed(&self) -> usize {
        self.inner.presolve_columns_removed
    }

    #[getter]
    fn presolve_time(&self) -> f64 {
        self.inner.presolve_time.as_secs_f64()
    }

    /// Initial linear solves attempted for KKT right-hand sides.
    ///
    /// Includes initialization, internal retries, and equality-only LSMR
    /// preconditioner applications, but excludes refinement.
    #[getter]
    fn primary_solves(&self) -> usize {
        self.inner.linear_algebra.primary_solves
    }

    /// Iterations of the equality-only LSMR fallback.
    #[getter]
    fn lsmr_iterations(&self) -> usize {
        self.inner.linear_algebra.lsmr_iterations
    }

    /// Correction linear solves attempted, including internally failed attempts.
    ///
    /// Excludes the initial solve for each right-hand side and residual checks.
    #[getter]
    fn refinement_solves(&self) -> usize {
        self.inner.linear_algebra.refinement_solves
    }

    #[getter]
    fn refinement_failures(&self) -> usize {
        self.inner.linear_algebra.refinement_failures
    }

    #[getter]
    fn symbolic_factorizations(&self) -> usize {
        self.inner.linear_algebra.symbolic_factorizations
    }

    #[getter]
    fn factorizations(&self) -> usize {
        self.inner.linear_algebra.factorizations
    }

    #[getter]
    fn linear_solver<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        py.import("cpo3.settings")?
            .getattr("LinearSolver")?
            .call1((self.inner.linear_solver.as_str(),))
    }
}

/// Solver result vectors and termination information.
#[pyclass(name = "Solution", module = "cpo3.bindings", frozen)]
pub(super) struct PySolution {
    pub(super) inner: Solution,
}

#[pymethods]
impl PySolution {
    #[getter]
    fn status<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        py.import("cpo3.solver")?
            .getattr("SolverStatus")?
            .call1((self.inner.status().as_str(),))
    }

    #[getter]
    fn x<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.x().to_vec().into_pyarray(py)
    }

    #[getter]
    fn y<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.y().to_vec().into_pyarray(py)
    }

    #[getter]
    fn s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.s().to_vec().into_pyarray(py)
    }

    #[getter]
    fn info(&self) -> PySolutionInfo {
        PySolutionInfo {
            inner: self.inner.info().clone(),
        }
    }
}

type PyPoint<'py> = (
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
);

/// Frozen solutions own immutable Rust vectors. Tuple inputs need an owned
/// copy before releasing the GIL because the NumPy buffers may be mutable.
pub(super) fn warm_start_from_python<'a>(
    point: &'a Bound<'_, PyAny>,
) -> PyResult<Cow<'a, WarmStart>> {
    if let Ok(solution) = point.cast::<PySolution>() {
        return solution
            .get()
            .inner
            .warm_start()
            .map(Cow::Borrowed)
            .ok_or_else(|| {
                PyValueError::new_err("an infeasibility certificate cannot be used as a warm start")
            });
    }
    let (x, y, s): PyPoint<'_> = point.extract()?;
    Ok(Cow::Owned(WarmStart {
        x: array_slice(&x, "warm_start x")?.to_vec(),
        y: array_slice(&y, "warm_start y")?.to_vec(),
        s: array_slice(&s, "warm_start s")?.to_vec(),
    }))
}
