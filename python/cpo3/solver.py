"""Solving entry point and result types."""

from enum import Enum
from typing import TypeAlias

import numpy as np
import numpy.typing as npt
from scipy import sparse

from . import bindings
from .bindings import Solution
from .problem import Problem, _matrix_parts, _vector
from .settings import Settings


class SolverStatus(str, Enum):
    """Termination outcomes.

    ``MAX_ITERATIONS``, ``TIME_LIMIT`` and ``NUMERICAL_ERROR`` return the
    interior-point iterate with the lowest stopping score, which need not be
    the last one. ``NUMERICAL_ERROR`` means a step failed numerically after
    the iterations started; a numerical failure before the first iterate
    raises RuntimeError.
    """

    SOLVED = "solved"
    PRIMAL_INFEASIBLE = "primal_infeasible"
    DUAL_INFEASIBLE = "dual_infeasible"
    MAX_ITERATIONS = "max_iterations"
    TIME_LIMIT = "time_limit"
    NUMERICAL_ERROR = "numerical_error"


_Point: TypeAlias = tuple[
    npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]
]


def _warm_start(point: Solution | _Point | None) -> Solution | _Point | None:
    if point is None or isinstance(point, Solution):
        return point
    x, y, s = point
    return (
        np.ascontiguousarray(x, dtype=np.float64).ravel(),
        np.ascontiguousarray(y, dtype=np.float64).ravel(),
        np.ascontiguousarray(s, dtype=np.float64).ravel(),
    )


def _settings(settings: Settings | None) -> Settings:
    if settings is None:
        return Settings()
    if not isinstance(settings, Settings):
        raise TypeError("settings must be a cpo3.Settings")
    return settings


class Solver:
    """Reusable solver owning a copy of the original problem.

    Structural presolve is off by default. With presolve=True, updates to b
    and c reuse the reduction and its symbolic analysis. A numerical fallback
    to the full problem may need a separate symbolic analysis. Updating A or
    P with presolve enabled rebuilds the reduction and discards the analysis.

    Ruiz equilibration runs at construction and on every data update.
    Set equilibrate=False or settings.ruiz_iters=0 to disable it.
    """

    __slots__ = ("_native",)

    def __init__(
        self,
        problem: Problem,
        *,
        settings: Settings | None = None,
        presolve: bool = False,
        equilibrate: bool = True,
    ):
        if not isinstance(problem, Problem):
            raise TypeError("Solver requires a cpo3.Problem")
        self._native = bindings._Solver(
            problem._native,
            _settings(settings),
            presolve=presolve,
            equilibrate=equilibrate,
        )

    def update(
        self,
        *,
        P: sparse.spmatrix | sparse.sparray | None = None,
        c: npt.ArrayLike | None = None,
        A: sparse.spmatrix | sparse.sparray | None = None,
        b: npt.ArrayLike | None = None,
    ) -> None:
        """Replace selected data in original coordinates.

        None leaves a field unchanged. Supply the full symmetric P. Both
        matrices must keep their sparsity patterns, including stored zeros.
        Invalid data raises ValueError. Numerical failures during preparation
        raise RuntimeError. A failed update leaves the previous problem intact.
        """
        self._native.update(
            None if P is None else _matrix_parts(P, "P"),
            None if c is None else _vector(c, "c"),
            None if A is None else _matrix_parts(A, "A"),
            None if b is None else _vector(b, "b"),
        )

    def solve(self, *, warm_start: Solution | _Point | None = None) -> Solution:
        """Solve the prepared problem with a cold start by default.

        Pass an earlier Solution or an (x, y, s) tuple in original coordinates
        to request a warm start. Infeasibility certificates are rejected.
        """
        return self._native.solve(warm_start=_warm_start(warm_start))


def solve(
    problem: Problem,
    *,
    settings: Settings | None = None,
    presolve: bool = True,
    warm_start: Solution | _Point | None = None,
) -> Solution:
    """Solve a previously constructed problem.

    Presolve runs by default. Pass ``presolve=False`` to skip it.

    ``warm_start`` is a previous Solution or an ``(x, y, s)`` tuple in original
    units. Infeasibility certificates are rejected. The solver screens three
    interior candidates and uses the best if its local residual score is at
    most 100. With ``settings.force_warm_start=True``, the solver uses the best
    finite candidate regardless of score. All-equality problems skip warm
    screening.
    Omit it or pass ``None`` for a cold solve.
    """

    if not isinstance(problem, Problem):
        raise TypeError("solve() requires a cpo3.Problem")
    return bindings._solve(
        problem._native,
        _settings(settings),
        presolve=presolve,
        warm_start=_warm_start(warm_start),
    )
