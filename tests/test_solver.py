import os
import sys
from dataclasses import dataclass

import cpo3
import numpy as np
import pytest
from scipy import sparse


@dataclass
class Case:
    problem: cpo3.Problem
    x: list[float]
    y: list[float]
    s: list[float]
    objective: float


@pytest.fixture
def lp() -> Case:
    # min x, subject to x >= 1.
    return Case(
        cpo3.Problem(
            P=None,
            c=[1.0],
            A=sparse.csc_matrix([[-1.0]]),
            b=[-1.0],
            cones=[cpo3.NonnegativeCone(1)],
        ),
        x=[1.0],
        y=[1.0],
        s=[0.0],
        objective=1.0,
    )


@pytest.fixture
def bounded_qp() -> Case:
    # min x²/2 - 2x, subject to x <= 1 (active bound).
    return Case(
        cpo3.Problem(
            P=sparse.eye(1, format="csc"),
            c=[-2.0],
            A=sparse.csc_matrix([[1.0]]),
            b=[1.0],
            cones=[cpo3.NonnegativeCone(1)],
        ),
        x=[1.0],
        y=[1.0],
        s=[0.0],
        objective=-1.5,
    )


@pytest.fixture
def inactive_qp() -> Case:
    # min x²/2 - 3x, subject to x >= 0 (inactive bound).
    return Case(
        cpo3.Problem(
            P=sparse.eye(1, format="csc"),
            c=[-3.0],
            A=sparse.csc_matrix([[-1.0]]),
            b=[0.0],
            cones=[cpo3.NonnegativeCone(1)],
        ),
        x=[3.0],
        y=[0.0],
        s=[3.0],
        objective=-4.5,
    )


@pytest.fixture
def mixed_qp() -> Case:
    # min x²/2, subject to x = 3 and x >= 0.
    return Case(
        cpo3.Problem(
            P=sparse.eye(1, format="csc"),
            c=[0.0],
            A=sparse.csc_matrix([[1.0], [-1.0]]),
            b=[3.0, 0.0],
            cones=[cpo3.ZeroCone(1), cpo3.NonnegativeCone(1)],
        ),
        x=[3.0],
        y=[-3.0, 0.0],
        s=[0.0, 3.0],
        objective=4.5,
    )


@pytest.fixture
def coupled_qp() -> Case:
    return Case(
        cpo3.Problem(
            P=sparse.csc_matrix([[2.0, 1.0], [1.0, 2.0]]),
            c=[-5.0, -5.0],
            A=sparse.csc_matrix([[1.0, 0.0], [1.0, 1.0]]),
            b=[0.5, 2.0],
            cones=[cpo3.NonnegativeCone(2)],
        ),
        x=[0.5, 1.5],
        y=[1.0, 1.5],
        s=[0.0, 0.0],
        objective=-6.75,
    )


@pytest.fixture
def equality_qp() -> Case:
    # min x²/2, subject to x = 2.
    return Case(
        cpo3.Problem(
            P=sparse.eye(1, format="csc"),
            c=[0.0],
            A=sparse.csc_matrix([[1.0]]),
            b=[2.0],
            cones=[cpo3.ZeroCone(1)],
        ),
        x=[2.0],
        y=[-2.0],
        s=[0.0],
        objective=2.0,
    )


def linear_solvers() -> list[cpo3.LinearSolver]:
    return [solver for solver in cpo3.LinearSolver if solver.is_available()]


@pytest.mark.skipif(os.environ.get("CI") != "true", reason="checks the CI build")
def test_linear_solvers_in_ci() -> None:
    platform_solver = {
        "darwin": cpo3.LinearSolver.ACCELERATE,
        "linux": cpo3.LinearSolver.PARDISO,
        "win32": cpo3.LinearSolver.PARDISO,
    }[sys.platform]
    expected = {cpo3.LinearSolver.FAER, cpo3.LinearSolver.CHOLMOD, platform_solver}
    assert set(linear_solvers()) == expected


def assert_solution(case: Case, solution: cpo3.Solution) -> None:
    assert solution.status is cpo3.SolverStatus.SOLVED
    for actual, expected in [
        (solution.x, case.x),
        (solution.y, case.y),
        (solution.s, case.s),
    ]:
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
    assert solution.info.pobj == pytest.approx(case.objective, rel=2e-6, abs=2e-6)
    assert solution.info.dobj == pytest.approx(case.objective, rel=2e-6, abs=2e-6)
    # Check the original equations independently of the reported residuals.
    p = case.problem
    px = np.zeros_like(solution.x) if p.P is None else p.P @ solution.x
    np.testing.assert_allclose(p.A @ solution.x + solution.s, p.b, rtol=0, atol=1e-7)
    np.testing.assert_allclose(px + p.A.T @ solution.y + p.c, 0, rtol=0, atol=1e-7)
    assert abs(solution.s @ solution.y) < 2e-6
    assert solution.info.pres < 1e-7
    assert solution.info.dres < 1e-7
    assert solution.info.comp < 2e-6


@pytest.mark.parametrize(
    "name,cvxopt_init",
    [
        ("lp", False),
        ("bounded_qp", False),
        ("inactive_qp", False),
        ("mixed_qp", False),
        ("lp", True),
        ("coupled_qp", True),
    ],
)
@pytest.mark.parametrize("linear_solver", linear_solvers())
def test_numerical_solve(
    request: pytest.FixtureRequest,
    name: str,
    linear_solver: cpo3.LinearSolver,
    cvxopt_init: bool,
) -> None:
    case = request.getfixturevalue(name)
    settings = cpo3.Settings(
        threads=0 if linear_solver is cpo3.LinearSolver.ACCELERATE else 1,
        linear_solver=linear_solver,
        cvxopt_init=cvxopt_init,
    )
    solution = cpo3.Solver(case.problem, settings=settings).solve()
    assert_solution(case, solution)
    assert solution.info.linear_solver is linear_solver
    assert solution.info.factorizations > 0
    assert solution.info.primary_solves > 0
    assert solution.info.iters > 0
    assert solution.info.cvxopt_init_used is cvxopt_init


@pytest.mark.parametrize("one_shot", [False, True], ids=["reusable", "one-shot"])
@pytest.mark.parametrize("eliminate_bounds", [False, True])
@pytest.mark.parametrize("linear_solver", linear_solvers())
def test_bound_elimination(
    coupled_qp: Case,
    linear_solver: cpo3.LinearSolver,
    eliminate_bounds: bool,
    one_shot: bool,
) -> None:
    settings = cpo3.Settings(
        eliminate_bounds=eliminate_bounds,
        threads=0 if linear_solver is cpo3.LinearSolver.ACCELERATE else 1,
        linear_solver=linear_solver,
    )
    solution = (
        cpo3.solve(coupled_qp.problem, settings=settings)
        if one_shot
        else cpo3.Solver(coupled_qp.problem, settings=settings).solve()
    )
    assert_solution(coupled_qp, solution)
    assert solution.info.linear_solver is linear_solver
    assert solution.info.factorizations > 0
    assert solution.info.primary_solves > 0


def test_equality_solver_bypasses_initialization(equality_qp: Case) -> None:
    settings = cpo3.Settings(
        threads=1,
        linear_solver=cpo3.LinearSolver.PARDISO,
        cvxopt_init=True,
    )
    solution = cpo3.Solver(equality_qp.problem, settings=settings).solve()
    assert_solution(equality_qp, solution)
    assert solution.info.linear_solver is cpo3.LinearSolver.FAER
    assert solution.info.cvxopt_init_used is None
    assert solution.info.factorizations == 1
    assert solution.info.primary_solves == 1
    assert solution.info.refinement_solves == 0
    assert solution.info.lsmr_iterations == 0
    assert solution.info.iters == 1


@pytest.mark.parametrize("one_shot", [False, True], ids=["reusable", "one-shot"])
@pytest.mark.parametrize("primal", [False, True], ids=["dual", "primal"])
def test_infeasibility_certificates(primal: bool, one_shot: bool) -> None:
    p = cpo3.Problem(
        P=None,
        c=[1] if primal else [-1],
        A=sparse.csc_matrix([[1], [-1]] if primal else [[-1]]),
        b=[-1, 0] if primal else [0],
        cones=[cpo3.NonnegativeCone(2 if primal else 1)],
    )
    settings = cpo3.Settings(threads=1)
    s = (
        cpo3.solve(p, settings=settings)
        if one_shot
        else cpo3.Solver(p, settings=settings).solve()
    )
    assert (s.info.iters == 0) == one_shot
    assert (s.info.factorizations == 0) == one_shot
    assert s.info.presolve_rows_removed == (p.constraint_count if one_shot else 0)
    assert s.info.presolve_columns_removed == (p.variable_count if one_shot else 0)
    assert np.isnan(s.info.pobj) and np.isnan(s.info.dobj)
    if primal:
        assert s.status is cpo3.SolverStatus.PRIMAL_INFEASIBLE
        assert np.all(np.isnan(s.x))
        assert p.b @ s.y == pytest.approx(-1, abs=1e-6)
        np.testing.assert_allclose(p.A.T @ s.y, 0, rtol=0, atol=1e-6)
        assert np.all(s.y >= 0)
    else:
        assert s.status is cpo3.SolverStatus.DUAL_INFEASIBLE
        assert np.all(np.isnan(s.y))
        assert p.c @ s.x == pytest.approx(-1, abs=1e-6)
        np.testing.assert_allclose(p.A @ s.x + s.s, 0, rtol=0, atol=1e-6)


def test_equality_chain() -> None:
    # min ||x||²/2, subject to x_i - x_(i+1) = 1: a centered ramp.
    n = 100
    problem = cpo3.Problem(
        P=sparse.eye(n, format="csc"),
        c=np.zeros(n),
        A=sparse.diags([1.0, -1.0], [0, 1], shape=(n - 1, n), format="csc"),
        b=np.ones(n - 1),
        cones=[cpo3.ZeroCone(n - 1)],
    )
    solution = cpo3.Solver(problem, settings=cpo3.Settings(threads=1)).solve()
    assert solution.status is cpo3.SolverStatus.SOLVED
    np.testing.assert_allclose(
        solution.x, (n - 1) / 2 - np.arange(n), rtol=0, atol=1e-6
    )
    assert solution.info.factorizations == 1
    assert solution.info.primary_solves > 0
    assert solution.info.pres <= 2e-8
    assert solution.info.dres <= 1e-8


def test_initial_optimality_takes_precedence_over_timeout() -> None:
    p = cpo3.Problem(
        P=sparse.eye(1, format="csc"),
        c=[0.0],
        A=sparse.eye(1, format="csc"),
        b=[0.0],
        cones=[cpo3.ZeroCone(1)],
    )
    s = cpo3.Solver(p, settings=cpo3.Settings(threads=1, time_limit=0.0)).solve()
    assert s.status is cpo3.SolverStatus.SOLVED
    assert s.info.iters == 0
    assert s.info.factorizations == 0
    np.testing.assert_array_equal(s.x, [0.0])


@pytest.mark.parametrize("linear_solver", linear_solvers())
def test_warm_start_screening_and_forcing(linear_solver: cpo3.LinearSolver) -> None:
    p = cpo3.Problem(
        P=None,
        c=[1, 1],
        A=sparse.csc_matrix([[-1, -1], [-1, 0], [0, -1]]),
        b=[-1, 0, 0],
        cones=[cpo3.NonnegativeCone(3)],
    )
    settings = cpo3.Settings(
        threads=0 if linear_solver is cpo3.LinearSolver.ACCELERATE else 1,
        linear_solver=linear_solver,
    )
    solver = cpo3.Solver(p, settings=settings)
    cold = solver.solve()
    assert cold.info.warm_start_used is None
    assert cold.info.cvxopt_init_used is False
    again = solver.solve(warm_start=cold.point)
    assert again.status is cpo3.SolverStatus.SOLVED
    assert again.info.warm_start_used is True
    assert again.info.cvxopt_init_used is None

    junk = (np.array([1e6, -1e6]), np.array([-1, 1e-9, 5e3]), np.array([1e3, -7, 1e-9]))
    rejected = solver.solve(warm_start=junk)
    assert rejected.status is cpo3.SolverStatus.SOLVED
    assert rejected.info.warm_start_used is False
    assert rejected.info.cvxopt_init_used is False

    forced = cpo3.Settings(
        threads=settings.threads,
        linear_solver=linear_solver,
        force_warm_start=True,
    )
    forced_solver = cpo3.Solver(p, settings=forced)
    used = forced_solver.solve(warm_start=junk)
    assert used.status is cpo3.SolverStatus.SOLVED
    assert used.info.warm_start_used is True
    assert used.info.cvxopt_init_used is None
    without_warm = forced_solver.solve()
    assert without_warm.status is cpo3.SolverStatus.SOLVED
    assert without_warm.info.warm_start_used is None
    with pytest.raises(ValueError, match="warm start"):
        solver.solve(warm_start=(np.zeros(1), np.zeros(3), np.zeros(3)))


@pytest.mark.parametrize("ruiz_iters", [0, 10])
@pytest.mark.parametrize("linear_solver", linear_solvers())
def test_3d_soc_linear_program(
    ruiz_iters: int, linear_solver: cpo3.LinearSolver
) -> None:
    # Minimize 20x subject to sqrt(x² + 120²) <= 122.
    # The feasible interval is [-22, 22], so the minimizer is -22.
    problem = cpo3.Problem(
        P=None,
        c=[20.0],
        A=sparse.csc_matrix([[0.0], [1.0], [0.0]]),
        b=[122.0, 0.0, 120.0],
        cones=[cpo3.SecondOrderCone(3)],
    )
    settings = cpo3.Settings(
        ruiz_iters=ruiz_iters,
        linear_solver=linear_solver,
        max_iters=20,
    )
    solution = cpo3.Solver(problem, settings=settings).solve()
    assert solution.status == cpo3.SolverStatus.SOLVED
    assert solution.x[0] == pytest.approx(-22.0, abs=1e-6, rel=0)


@pytest.mark.parametrize("ruiz_iters", [0, 10])
@pytest.mark.parametrize("linear_solver", linear_solvers())
def test_2d_soc_linear_program(
    ruiz_iters: int, linear_solver: cpo3.LinearSolver
) -> None:
    # Minimize 50x subject to 300 + x >= |300|, so the minimizer is 0.
    problem = cpo3.Problem(
        P=None,
        c=[50.0],
        A=sparse.csc_matrix([[-1.0], [0.0]]),
        b=[300.0, 300.0],
        cones=[cpo3.SecondOrderCone(2)],
    )
    settings = cpo3.Settings(
        ruiz_iters=ruiz_iters,
        linear_solver=linear_solver,
        max_iters=20,
    )
    solution = cpo3.Solver(problem, settings=settings).solve()
    assert solution.status == cpo3.SolverStatus.SOLVED
    assert solution.x[0] == pytest.approx(0.0, abs=1e-6, rel=0)


@pytest.mark.parametrize("one_shot", [False, True], ids=["reusable", "one-shot"])
@pytest.mark.parametrize("primal", [False, True])
def test_mixed_cone_certificates(primal: bool, one_shot: bool) -> None:
    p = cpo3.Problem(
        P=None,
        c=[1, 0 if primal else -1, 0],
        A=sparse.csc_matrix([[1, 0, 0], [1, 1 if primal else -1, 1], [0, -1, -1]]),
        b=[1, 0, -1],
        cones=[cpo3.ZeroCone(1), cpo3.NonnegativeCone(2)],
    )
    result = cpo3.solve(p) if one_shot else cpo3.Solver(p).solve()
    if not one_shot:
        assert result.info.factorizations > 0
    if primal:
        assert result.status is cpo3.SolverStatus.PRIMAL_INFEASIBLE
        assert p.b @ result.y == pytest.approx(-1, abs=1e-6)
        np.testing.assert_allclose(p.A.T @ result.y, 0, atol=1e-6)
        assert np.all(result.y[1:] >= 0)
    else:
        assert result.status is cpo3.SolverStatus.DUAL_INFEASIBLE
        assert p.c @ result.x == pytest.approx(-1, abs=1e-6)
        np.testing.assert_allclose(p.A @ result.x + result.s, 0, atol=1e-6)
        assert result.s[0] == 0
        assert np.all(result.s[1:] >= 0)


@pytest.mark.parametrize("one_shot", [False, True], ids=["reusable", "one-shot"])
def test_redundant_bound_does_not_prove_infeasibility(one_shot: bool) -> None:
    p = cpo3.Problem(
        P=None,
        c=[0, 0],
        A=sparse.csc_matrix([[19, 0], [13, 13], [15, 15]]),
        b=[1, 0, 0],
        cones=[cpo3.ZeroCone(2), cpo3.NonnegativeCone(1)],
    )
    result = cpo3.solve(p) if one_shot else cpo3.Solver(p).solve()
    assert result.status is cpo3.SolverStatus.SOLVED
    np.testing.assert_allclose(result.x, [1 / 19, -1 / 19], atol=1e-7)


@pytest.mark.parametrize("one_shot", [False, True], ids=["reusable", "one-shot"])
def test_small_curvature_does_not_imply_dual_infeasibility(one_shot: bool) -> None:
    p = cpo3.Problem(
        P=sparse.csc_matrix([[200, -1e-4], [-1e-4, 1e-10]]),
        c=[0, 0],
        A=sparse.csc_matrix([[1, 0], [0, -1], [0, 0]]),
        b=[1e4, 0, 0],
        cones=[cpo3.ZeroCone(1), cpo3.SecondOrderCone(2)],
    )
    result = cpo3.solve(p) if one_shot else cpo3.Solver(p).solve()
    assert result.status is cpo3.SolverStatus.SOLVED
    np.testing.assert_allclose(result.x, [1e4, 1e10], rtol=1e-7)
