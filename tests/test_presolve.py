import cpo3
import numpy as np
import pytest
from scipy import sparse


@pytest.mark.parametrize("fixed_variable", [False, True])
def test_metadata_and_original_coordinates(fixed_variable: bool) -> None:
    p = cpo3.Problem(
        P=sparse.csc_matrix(
            [[2, 1, 0], [1, 2, 0], [0, 0, 1]] if fixed_variable else [[2, 1], [1, 2]]
        ),
        c=[-1, -1, 0] if fixed_variable else [-1, -1],
        A=sparse.csc_matrix(
            [[1, 1, 0], [-1, 1, 0], [0, 0, 1]] if fixed_variable else [[1, 1], [-1, 1]]
        ),
        b=[4, 1, 2] if fixed_variable else [4, 1],
        cones=[cpo3.NonnegativeCone(2)]
        + ([cpo3.ZeroCone(1)] if fixed_variable else []),
    )
    s = cpo3.solve(p, settings=cpo3.Settings(threads=1))
    assert s.status is cpo3.SolverStatus.SOLVED
    np.testing.assert_allclose(
        s.x, [1 / 3, 1 / 3] + ([2] if fixed_variable else []), rtol=0, atol=1e-6
    )
    assert s.info.presolve_rows_removed == int(fixed_variable)
    assert s.info.presolve_columns_removed == int(fixed_variable)
    assert s.info.factorizations > 0
    assert s.info.solve_time >= s.info.presolve_time

    if fixed_variable:
        warm = cpo3.solve(p, presolve=True, warm_start=s.point)
        assert warm.info.warm_start_used
        np.testing.assert_allclose(warm.x, s.x, atol=1e-6)


def test_one_shot_presolve_is_optional_and_reusable_solver_skips_it() -> None:
    p = cpo3.Problem(
        P=None,
        c=[1.0],
        A=sparse.csc_matrix([[-1.0]]),
        b=[-1.0],
        cones=[cpo3.NonnegativeCone(1)],
    )
    solved = cpo3.solve(p)
    assert solved.status is cpo3.SolverStatus.SOLVED
    assert solved.info.iters == solved.info.factorizations == 0
    assert (
        solved.info.presolve_columns_removed == solved.info.presolve_rows_removed == 1
    )

    direct = cpo3.solve(p, presolve=False)
    solver = cpo3.Solver(p)
    reused = solver.solve()
    for result in (direct, reused):
        assert result.info.presolve_time == 0
        assert (
            result.info.presolve_rows_removed
            == result.info.presolve_columns_removed
            == 0
        )
        assert result.info.symbolic_factorizations == 1
        assert result.status is cpo3.SolverStatus.SOLVED
        np.testing.assert_allclose(result.x, solved.x, atol=1e-7)
    for x, y in zip(direct.point, reused.point, strict=True):
        np.testing.assert_array_equal(x, y)
    solver.update(b=[-2.0])
    updated = solver.solve()
    assert updated.info.symbolic_factorizations == 0
    np.testing.assert_allclose(updated.x, [2.0], atol=1e-7)


@pytest.mark.parametrize("primal", [True, False], ids=["primal", "dual"])
def test_soc_certificate_after_equality_elimination(primal: bool) -> None:
    # The equality fixes x0 at 1. The remaining SOC requires a numerical solve.
    rows = (
        [[1, -1, -1], [1, 2, 0], [0, 0, 2]]
        if primal
        else [[1, -2, 0], [1, 1, 0], [0, 0, 1]]
    )
    p = cpo3.Problem(
        P=None,
        c=[0, 0, 0] if primal else [1, 0, -2],
        A=sparse.csc_matrix([[1, 0, 0], *rows]),
        b=[1, 1, 0, 0],
        cones=[cpo3.ZeroCone(1), cpo3.SecondOrderCone(3)],
    )
    result = cpo3.solve(p)
    assert result.info.presolve_columns_removed == 1
    assert result.info.iters > 0
    if primal:
        assert result.status is cpo3.SolverStatus.PRIMAL_INFEASIBLE
        assert p.b @ result.y == pytest.approx(-1)
        np.testing.assert_allclose(p.A.T @ result.y, 0, atol=1e-7)
        assert result.y[1] >= np.linalg.norm(result.y[2:]) - 1e-12
    else:
        assert result.status is cpo3.SolverStatus.DUAL_INFEASIBLE
        assert p.c @ result.x == pytest.approx(-1)
        np.testing.assert_allclose(p.A @ result.x + result.s, 0, atol=1e-7)
        assert result.s[0] == 0
        assert result.s[1] >= np.linalg.norm(result.s[2:]) - 1e-12
