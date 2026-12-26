//! A sparse interior-point solver for convex conic quadratic programs.
//!
//! Solve `min ½ xᵀPx + cᵀx` subject to `Ax + s = b`, with positive
//! semidefinite `P` and slack `s` in a product of zero, nonnegative,
//! ordinary and rotated second-order, and positive-semidefinite cones.
//! The API is experimental.
//!
//! # Example
//!
//! ```
//! use cpo3::{Cone, CscMatrix, Problem, Settings, SolverStatus, solve};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let problem = Problem::new(
//!     Some(CscMatrix::identity(2)?),
//!     vec![-1.0, -2.0],
//!     CscMatrix::identity(2)?,
//!     vec![3.0, 4.0],
//!     vec![Cone::Nonnegative(2)],
//! )?;
//! let solution = solve(&problem, &Settings::default())?;
//! assert_eq!(solution.status(), SolverStatus::Solved);
//! for (actual, expected) in solution.x().iter().zip([1.0, 2.0]) {
//!     assert!((actual - expected).abs() < 1e-5);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! Check [`Solution::status`] before interpreting the returned vectors.
//! [`solve`] and [`solve_from`] always run presolve. [`Solver`] skips presolve
//! and reuses symbolic analysis across fixed-pattern [updates](Update).
//! Pass a [`Point`] from [`Solution::point`] to [`Solver::solve_from`] for a warm start.
//!
//! # Features
//!
//! The default build uses Faer and needs no external numerical libraries.
//! - `io` enables MPS, QPS, CBF and sparse SDPA input for continuous LPs, SOCPs and SDPs, including gzip files.
//! - `accelerate`: Apple Accelerate on macOS 13 or later; requires `threads = 0`.
//! - `cholmod`: CHOLMOD 5.2.x or 5.3.x headers at build time and a compatible
//!   shared library at runtime.
//! - `pardiso`: Intel oneMKL shared runtime, loaded when selecting PARDISO.
//! - `python`: build the Python extension (normally managed by maturin).
//!
//! Select a backend using [`Settings::linear_solver`]. Optional runtime libraries
//! are not bundled. See the [README](https://github.com/cpo3-org/cpo3#optional-factorization-backends)
//! for installation and runtime discovery. Equality-only problems use Faer.

mod central_path;
mod chordal;
mod cone;
mod driver;
mod equality;
mod io;
mod linear_algebra;
mod linear_solvers;
mod presolve;
mod problem;
mod recovery;
mod ruiz;
mod settings;
mod solution;
mod solver;

#[cfg(feature = "python")]
mod python;

pub use cone::Cone;
#[cfg(feature = "io")]
pub use io::{cbf, mps, sdpa};
pub use linear_algebra::{CscMatrix, MatrixError};
pub use linear_solvers::{LinearAlgebraStats, LinearSolver};
pub use problem::{Problem, ProblemError, Update};
pub use settings::Settings;
pub use solution::{Point, Solution, SolutionInfo, SolverStatus};
pub use solver::{SolveError, Solver, solve, solve_from};

#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
#[pymodule]
#[pyo3(name = "bindings")]
fn python_module(module: &Bound<'_, PyModule>) -> PyResult<()> {
    python::register(module)
}
