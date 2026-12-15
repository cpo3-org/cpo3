<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cpo3-org/.github/main/assets/logo-dark.png">
    <img src="https://raw.githubusercontent.com/cpo3-org/.github/main/assets/logo-light.png" alt="cpo³ — sparse optimization solver" width="320">
  </picture>
</p>

<p align="center">
  A sparse interior-point solver for convex linear and quadratic programs.
</p>

<p align="center">
  <a href="https://pypi.org/project/cpo3/"><img src="https://img.shields.io/pypi/v/cpo3?color=527a9a" alt="PyPI"></a>
  <a href="https://crates.io/crates/cpo3"><img src="https://img.shields.io/crates/v/cpo3?color=527a9a" alt="crates.io"></a>
  <a href="https://arxiv.org/abs/2611.18403"><img src="https://img.shields.io/badge/arXiv-2611.18403-b31b1b" alt="arXiv"></a>
  <a href="https://github.com/cpo3-org/cpo3/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
</p>

<p align="center">
  <a href="https://cpo3-org.github.io/">Documentation</a> ·
  <a href="https://github.com/cpo3-org/cpo3/blob/main/CHANGELOG.md">Changelog</a>
</p>

cpo3 solves convex optimization problems of the form

```text
minimize      ½ xᵀ P x + cᵀ x
subject to    Ax + s = b,  s ∈ K
```
where `P` is symmetric positive semidefinite and `K` is a product of the
following cone blocks:

| Cone         | Description                        |
|--------------|------------------------------------|
| Zero         | `{ s ∈ ℝⁿ : s = 0 }`               |
| Nonnegative  | `{ s ∈ ℝⁿ : sᵢ ≥ 0 for all i }`    |
| Second-order | `{ (t, z) ∈ ℝ × ℝⁿ⁻¹ : ‖z‖₂ ≤ t }` |

Zero-cone rows represent equalities `Ax = b`, and nonnegative-cone rows
represent inequalities `Ax ≤ b`.

cpo3 computes predictor–corrector steps from a strongly monotone central path
equation. It handles quadratic objectives directly and detects primal and dual
infeasibility through a homogeneous embedding.

In the paper's [benchmark results](https://arxiv.org/pdf/2611.18403#page=41),
cpo3 returned verified solutions for **640 of 675 problems**, the highest count
among all tested open-source and commercial solvers. It also recorded the lowest
penalized shifted geometric mean runtime among the tested open-source solvers.

> [!NOTE]
> cpo3 is under active development. Feedback and contributions are welcome.

## Quick start

### Python

Requires Python 3.10 or later.

```sh
python -m pip install cpo3==0.0.1
```

Solve a quadratic program with the constraint `x[0] + x[1] <= 4`.

```python
import cpo3
import numpy as np
import scipy as sp

problem = cpo3.Problem(
    P=sp.sparse.eye(2, format="csc"),
    c=np.array([-1.0, -2.0]),
    A=sp.sparse.csc_matrix([[1.0, 1.0]]),
    b=np.array([4.0]),
    cones=[cpo3.NonnegativeCone(1)],
)
solution = cpo3.solve(problem)
print(solution.status)

if solution.status == cpo3.SolverStatus.SOLVED:
    print(solution.x)  # approximately [1.0, 2.0]
```

### Repeated solves

Use `Solver` to reuse symbolic factorization and workspaces across problems
with the same dimensions, cones, and sparse matrix patterns. By default,
`cpo3.Solver` skips presolve and `cpo3.solve` runs it.

```python
solver = cpo3.Solver(problem, presolve=True, equilibrate=True)
first = solver.solve()
print(first.info.symbolic_factorizations)  # 1

solver.update(b=[4.01], c=[-1.0, -2.01])
second = solver.solve(warm_start=first)
print(second.info.symbolic_factorizations)  # 0
print(second.info.warm_start_used)  # True
```

`update()` accepts any subset of `P`, `c`, `A`, and `b` in original coordinates.
Supply the full symmetric `P`. Preserve stored zeros in both matrices to allow
coefficients to cross zero. Create a new solver for a different sparsity pattern.

Structural presolve removes constant constraints, fixes variables from singleton
equalities, and solves independent variables with simple bounds. Enable it with
`cpo3.Solver(problem, presolve=True)` or `Solver::with_presolve` in Rust.
Updates to `b` or `c` reuse the structural reduction and its symbolic analysis.
If rounding makes a reduction unreliable, the solver can fall back to the full
problem, which may need its own symbolic analysis. With presolve enabled,
updating `A` or `P` rebuilds the reduction and discards symbolic analysis.

Ruiz equilibration runs at construction and after every data update, including
changes to `b` or `c`. Set `equilibrate=False` on the constructor or set
`ruiz_iters=0` in the settings to disable it. Each solve starts cold unless
given a previous solution or an `(x, y, s)` tuple in original coordinates.
Infeasibility certificates cannot serve as warm starts.

The time limit and reported solve time cover each call to `solve()`. For a
reusable solver, this excludes construction and updates. For `cpo3.solve`,
it includes presolve and equilibration.

### Rust

Requires Rust 1.91 or later. Add to `Cargo.toml`:

```toml
[dependencies]
cpo3 = "0.0.1"
```

### Further reading

The [getting-started guide](https://cpo3-org.github.io/getting-started/)
includes complete Python and Rust examples, with details on constructing problem
data and interpreting solver results.

cpo3 includes the Faer backend by default, with no external numerical libraries
required. For Accelerate, CHOLMOD, or PARDISO support, or to build from source, see
the [installation guide](https://cpo3-org.github.io/installation/).

## Roadmap

Planned extensions to the solver include:

- [ ] Additional cones, including second-order and positive semidefinite cones.
- [ ] Iterative linear solvers.
- [ ] GPU support.

## Citation

If you use cpo3 in your research, please cite our [paper](https://arxiv.org/abs/2611.18403):

```bibtex
@misc{cpo3,
  title         = {Strongly Monotone Central Path Equations for Quadratic Cone Programs},
  author        = {Michael Cummins and Matteo Santamaria and Brendan O'Donoghue},
  year          = {2026},
  eprint        = {2611.18403},
  archivePrefix = {arXiv},
  primaryClass  = {math.OC},
  url           = {https://arxiv.org/abs/2611.18403}
}
```
