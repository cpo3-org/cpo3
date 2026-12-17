mod settings;
mod solution;

use solution::{PySolution, PySolutionInfo};

#[cfg(feature = "io")]
use std::path::PathBuf;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
#[cfg(feature = "io")]
use pyo3::exceptions::PyOSError;
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyAny,
};

use crate::{
    Cone, CscMatrix, LinearSolver, Point, Problem, SolveError, Solver, Update, solve, solve_from,
};

type PyCscParts<'py> = (
    usize,
    usize,
    PyReadonlyArray1<'py, usize>,
    PyReadonlyArray1<'py, usize>,
    PyReadonlyArray1<'py, f64>,
);

type PyWarmStart<'py> = (
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
);

/// Copy borrowed NumPy buffers directly into the final Rust-owned matrix.
fn matrix_from_parts(parts: PyCscParts<'_>) -> PyResult<CscMatrix> {
    let (rows, columns, pointers, indices, values) = parts;
    CscMatrix::new(
        rows,
        columns,
        array_slice(&pointers, "CSC column pointers")?.to_vec(),
        array_slice(&indices, "CSC row indices")?.to_vec(),
        array_slice(&values, "CSC values")?.to_vec(),
    )
    .map_err(|error| PyValueError::new_err(error.to_string()))
}

fn matrix_parts(py: Python<'_>, matrix: &CscMatrix) -> PyResult<Py<PyAny>> {
    use pyo3::IntoPyObjectExt;
    (
        matrix.rows(),
        matrix.columns(),
        matrix.column_pointers().to_vec().into_pyarray(py),
        matrix.row_indices().to_vec().into_pyarray(py),
        matrix.values().to_vec().into_pyarray(py),
    )
        .into_py_any(py)
}

fn array_slice<'a, T: numpy::Element>(
    array: &'a PyReadonlyArray1<'_, T>,
    name: &str,
) -> PyResult<&'a [T]> {
    array
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be contiguous")))
}

#[pyclass(name = "_Problem", module = "cpo3.bindings", frozen)]
pub(crate) struct PyProblem {
    inner: Problem,
}

#[pymethods]
impl PyProblem {
    #[new]
    #[pyo3(signature = (p, c, a, b, cones))]
    fn new(
        p: Option<PyCscParts<'_>>,
        c: PyReadonlyArray1<'_, f64>,
        a: PyCscParts<'_>,
        b: PyReadonlyArray1<'_, f64>,
        cones: Vec<(String, usize)>,
    ) -> PyResult<Self> {
        let p = p.map(matrix_from_parts).transpose()?;
        let a = matrix_from_parts(a)?;
        let c = array_slice(&c, "c")?.to_vec();
        let b = array_slice(&b, "b")?.to_vec();
        let cones = cones
            .into_iter()
            .map(|(name, dim)| parse_cone(&name, dim))
            .collect::<PyResult<Vec<_>>>()?;
        let inner = Problem::new(p, c, a, b, cones)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self { inner })
    }

    #[getter]
    fn variable_count(&self) -> usize {
        self.inner.variable_count()
    }

    #[getter]
    fn constraint_count(&self) -> usize {
        self.inner.constraint_count()
    }

    #[getter]
    fn b<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.b().to_vec().into_pyarray(py)
    }

    #[getter]
    fn c<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.c().to_vec().into_pyarray(py)
    }

    /// `(rows, columns, pointers, indices, values)` for a CSC matrix.
    fn _a_parts(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        matrix_parts(py, self.inner.a())
    }

    fn _p_parts(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner.p().map(|p| matrix_parts(py, p)).transpose()
    }

    #[getter]
    fn cones(&self) -> Vec<(&'static str, usize)> {
        self.inner
            .cones()
            .iter()
            .map(|cone| (cone.name(), cone.parameter()))
            .collect()
    }
}

fn parse_linear_solver(value: &str) -> PyResult<LinearSolver> {
    match value {
        "faer" => Ok(LinearSolver::Faer),
        "accelerate" => Ok(LinearSolver::Accelerate),
        "cholmod" => Ok(LinearSolver::Cholmod),
        "pardiso" => Ok(LinearSolver::Pardiso),
        _ => Err(PyValueError::new_err(format!(
            "unknown linear solver {value:?}"
        ))),
    }
}

#[pyfunction(name = "_linear_solver_available")]
fn linear_solver_available(name: &str) -> PyResult<bool> {
    Ok(parse_linear_solver(name)?.is_available())
}

fn parse_cone(name: &str, dim: usize) -> PyResult<Cone> {
    match name {
        "zero" => Ok(Cone::Zero(dim)),
        "nonnegative" => Ok(Cone::Nonnegative(dim)),
        "second_order" => Ok(Cone::SecondOrder(dim)),
        "rotated_second_order" => Ok(Cone::RotatedSecondOrder(dim)),
        "positive_semidefinite" => Ok(Cone::PositiveSemidefinite(dim)),
        _ => Err(PyValueError::new_err(format!("unknown cone type {name:?}"))),
    }
}

/// Copy the mutable NumPy buffers before releasing the GIL.
fn warm_start_from_python((x, y, s): PyWarmStart<'_>) -> PyResult<Point> {
    Ok(Point {
        x: array_slice(&x, "warm_start x")?.to_vec(),
        y: array_slice(&y, "warm_start y")?.to_vec(),
        s: array_slice(&s, "warm_start s")?.to_vec(),
    })
}

fn solve_error(error: SolveError) -> PyErr {
    match error {
        SolveError::Problem(error) => PyValueError::new_err(error.to_string()),
        SolveError::InvalidSetting(error) => PyValueError::new_err(error),
        error => PyRuntimeError::new_err(error.to_string()),
    }
}

#[pyfunction(name = "_solve")]
#[pyo3(signature = (problem, settings, *, warm_start = None))]
fn solve_py(
    py: Python<'_>,
    problem: &PyProblem,
    settings: &Bound<'_, PyAny>,
    warm_start: Option<PyWarmStart<'_>>,
) -> PyResult<PySolution> {
    let settings = settings::from_python(settings)?;
    let problem = &problem.inner;
    let warm = warm_start.map(warm_start_from_python).transpose()?;
    let inner = py
        .detach(move || match warm.as_ref() {
            Some(start) => solve_from(problem, &settings, start),
            None => solve(problem, &settings),
        })
        .map_err(solve_error)?;
    Ok(PySolution { inner })
}

/// Serialize operations on the same instance while allowing independent
/// solvers to run concurrently without the GIL.
#[pyclass(name = "_Solver", module = "cpo3.bindings", frozen)]
struct PySolver {
    inner: std::sync::Mutex<Solver>,
}

impl PySolver {
    fn with_solver<T: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut Solver) -> PyResult<T> + Send,
    ) -> PyResult<T> {
        py.detach(|| {
            let mut solver = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("solver lock poisoned"))?;
            f(&mut solver)
        })
    }
}

#[pymethods]
impl PySolver {
    #[new]
    fn new(py: Python<'_>, problem: &PyProblem, settings: &Bound<'_, PyAny>) -> PyResult<Self> {
        let settings = settings::from_python(settings)?;
        let problem = &problem.inner;
        let solver = py
            .detach(|| Solver::new(problem.clone(), settings))
            .map_err(solve_error)?;
        Ok(Self {
            inner: std::sync::Mutex::new(solver),
        })
    }

    #[pyo3(signature = (p, c, a, b))]
    fn update(
        &self,
        py: Python<'_>,
        p: Option<PyCscParts<'_>>,
        c: Option<PyReadonlyArray1<'_, f64>>,
        a: Option<PyCscParts<'_>>,
        b: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<()> {
        let update = Update {
            p: p.map(matrix_from_parts).transpose()?,
            c: c.as_ref()
                .map(|v| array_slice(v, "c").map(<[_]>::to_vec))
                .transpose()?,
            a: a.map(matrix_from_parts).transpose()?,
            b: b.as_ref()
                .map(|v| array_slice(v, "b").map(<[_]>::to_vec))
                .transpose()?,
        };
        self.with_solver(py, |solver| solver.update(update).map_err(solve_error))
    }

    #[pyo3(signature = (*, warm_start=None))]
    fn solve(&self, py: Python<'_>, warm_start: Option<PyWarmStart<'_>>) -> PyResult<PySolution> {
        let warm = warm_start.map(warm_start_from_python).transpose()?;
        self.with_solver(py, |solver| {
            let inner = match warm.as_ref() {
                Some(start) => solver.solve_from(start),
                None => solver.solve(),
            }
            .map_err(solve_error)?;
            Ok(PySolution { inner })
        })
    }
}

#[cfg(feature = "io")]
#[pyfunction(name = "_read_cbf")]
fn read_cbf_py(py: Python<'_>, path: PathBuf) -> PyResult<PyProblem> {
    wrap_read(py.detach(move || crate::cbf::read(path)))
}

#[cfg(feature = "io")]
#[pyfunction(name = "_read_sdpa")]
fn read_sdpa_py(py: Python<'_>, path: PathBuf) -> PyResult<PyProblem> {
    wrap_read(py.detach(move || crate::sdpa::read(path)))
}

#[cfg(feature = "io")]
fn wrap_read(result: std::io::Result<Problem>) -> PyResult<PyProblem> {
    match result {
        Ok(inner) => Ok(PyProblem { inner }),
        Err(err) if err.kind() == std::io::ErrorKind::InvalidData => {
            Err(PyValueError::new_err(err.to_string()))
        }
        Err(err) => Err(PyOSError::new_err(err.to_string())),
    }
}

#[cfg(feature = "io")]
#[pyfunction(name = "_read_mps")]
#[pyo3(signature = (path, *, first_named_set = false))]
fn read_mps_py(py: Python<'_>, path: PathBuf, first_named_set: bool) -> PyResult<PyProblem> {
    let options = crate::io::mps::MpsOptions { first_named_set };
    match py.detach(move || crate::io::mps::read_with(path, options)) {
        Ok(inner) => Ok(PyProblem { inner }),
        Err(error @ crate::io::mps::MpsError::Read { .. }) => {
            Err(PyOSError::new_err(error.to_string()))
        }
        Err(error) => Err(PyValueError::new_err(error.to_string())),
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    settings::register(module)?;
    module.add_function(wrap_pyfunction!(linear_solver_available, module)?)?;
    module.add_class::<PyProblem>()?;
    module.add_class::<PySolver>()?;
    module.add_class::<PySolution>()?;
    module.add_class::<PySolutionInfo>()?;
    module.add_function(wrap_pyfunction!(solve_py, module)?)?;
    #[cfg(feature = "io")]
    {
        module.add_function(wrap_pyfunction!(read_cbf_py, module)?)?;
        module.add_function(wrap_pyfunction!(read_mps_py, module)?)?;
        module.add_function(wrap_pyfunction!(read_sdpa_py, module)?)?;
    }
    Ok(())
}
