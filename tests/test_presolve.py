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


@pytest.mark.parametrize("presolve", [False, True])
@pytest.mark.parametrize("primal", [False, True], ids=["dual", "primal"])
def test_infeasibility_certificates(presolve: bool, primal: bool) -> None:
    p = cpo3.Problem(
        P=None,
        c=[1] if primal else [-1],
        A=sparse.csc_matrix([[1], [-1]] if primal else [[-1]]),
        b=[-1, 0] if primal else [0],
        cones=[cpo3.NonnegativeCone(2 if primal else 1)],
    )
    s = cpo3.solve(p, presolve=presolve, settings=cpo3.Settings(threads=1))
    assert (s.info.iters == 0) == presolve
    assert (s.info.factorizations == 0) == presolve
    assert s.info.presolve_rows_removed == (p.constraint_count if presolve else 0)
    assert s.info.presolve_columns_removed == (p.variable_count if presolve else 0)
    assert s.info.cvxopt_init_used is (None if presolve else False)
    assert np.isnan(s.info.pobj) and np.isnan(s.info.dobj)
    assert s.info.solve_time >= s.info.presolve_time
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


def test_cascading_equalities_and_independent_bounds() -> None:
    # x0 fixes x1, leaving a scalar QP in x2 with a shifted cost and bound.
    p = cpo3.Problem(
        P=sparse.csc_matrix([[1, 0, 0], [0, 2, 1], [0, 1, 2]]),
        c=[1, 2, -10],
        A=sparse.csc_matrix([[1, 0, 0], [1, 2, 0], [0, 1, 1], [0, 0, -1]]),
        b=[1, 5, 3, 0],
        cones=[cpo3.ZeroCone(2), cpo3.NonnegativeCone(2)],
    )
    solver = cpo3.Solver(p, presolve=True)
    for cost, x2 in [(-10, 1), (-3, 0.5), (1, 0)]:
        c = np.array([1, 2, cost])
        solver.update(c=c)
        result = solver.solve()
        assert result.status is cpo3.SolverStatus.SOLVED
        assert result.info.factorizations == 0
        np.testing.assert_allclose(result.x, [1, 2, x2])
        np.testing.assert_allclose(p.A @ result.x + result.s, p.b)
        assert p.P is not None
        px = p.P @ result.x
        np.testing.assert_allclose(px + c + p.A.T @ result.y, 0, atol=1e-12)
        assert np.all(result.y[2:] >= 0)
        assert result.s @ result.y == 0
        assert result.info.pobj == pytest.approx(result.x @ (0.5 * px + c))
        assert result.info.dobj == pytest.approx(result.info.pobj)


def test_constant_soc_after_elimination() -> None:
    p = cpo3.Problem(
        P=None,
        c=[1],
        A=sparse.csc_matrix([[1], [-1], [0], [0]]),
        b=[5, 0, 3, 4],
        cones=[cpo3.ZeroCone(1), cpo3.SecondOrderCone(3)],
    )
    solver = cpo3.Solver(p, presolve=True)
    result = solver.solve()
    assert result.status is cpo3.SolverStatus.SOLVED
    assert result.info.factorizations == 0
    np.testing.assert_allclose(result.s, [0, 5, 3, 4])

    b = np.array([4, 0, 3, 4])
    solver.update(b=b)
    cert = solver.solve()
    assert cert.status is cpo3.SolverStatus.PRIMAL_INFEASIBLE
    assert cert.y[1] >= np.linalg.norm(cert.y[2:]) - 1e-12
    assert b @ cert.y == pytest.approx(-1)
    np.testing.assert_allclose(p.A.T @ cert.y, 0, atol=1e-12)


def test_independent_lp_updates_change_status() -> None:
    p = cpo3.Problem(
        P=None,
        c=[1],
        A=sparse.csc_matrix([[-2]]),
        b=[-4],
        cones=[cpo3.NonnegativeCone(1)],
    )
    solver = cpo3.Solver(p, presolve=True)
    np.testing.assert_allclose(solver.solve().x, [2])
    solver.update(c=[-3])
    ray = solver.solve()
    assert ray.status is cpo3.SolverStatus.DUAL_INFEASIBLE
    np.testing.assert_allclose(ray.x, [1 / 3])
    np.testing.assert_allclose(ray.s, [2 / 3])
    solver.update(b=[-6], c=[2])
    np.testing.assert_allclose(solver.solve().x, [3])


@pytest.mark.parametrize("primal", [False, True])
def test_certificates_from_reduced_solve(primal: bool) -> None:
    # Eliminating x0 leaves two coupled constraints for the interior-point solver.
    p = cpo3.Problem(
        P=None,
        c=[1, 0 if primal else -1, 0],
        A=sparse.csc_matrix([[1, 0, 0], [1, 1 if primal else -1, 1], [0, -1, -1]]),
        b=[1, 0, -1],
        cones=[cpo3.ZeroCone(1), cpo3.NonnegativeCone(2)],
    )
    result = cpo3.solve(p)
    assert result.info.presolve_columns_removed == 1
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


def test_redundant_bound_does_not_prove_infeasibility() -> None:
    # Substitution leaves a negative slack of about one ulp in the last row.
    p = cpo3.Problem(
        P=None,
        c=[0, 0],
        A=sparse.csc_matrix([[19, 0], [13, 13], [15, 15]]),
        b=[1, 0, 0],
        cones=[cpo3.ZeroCone(2), cpo3.NonnegativeCone(1)],
    )
    result = cpo3.solve(p)
    assert result.status is cpo3.SolverStatus.SOLVED
    np.testing.assert_allclose(result.x, [1 / 19, -1 / 19], atol=1e-7)


def test_dual_ray_uses_original_cost_and_hessian() -> None:
    # Fixing x0 changes c1 from 0 to -1. The reduced candidate [1] has a
    # negative slope, but its lift [0, 1] has zero slope and nonzero Px.
    p = cpo3.Problem(
        P=sparse.csc_matrix([[200, -1e-4], [-1e-4, 1e-10]]),
        c=[0, 0],
        A=sparse.csc_matrix([[1, 0], [0, -1], [0, 0]]),
        b=[1e4, 0, 0],
        cones=[cpo3.ZeroCone(1), cpo3.SecondOrderCone(2)],
    )
    result = cpo3.solve(p)
    assert result.info.presolve_columns_removed == 1
    assert result.status is cpo3.SolverStatus.SOLVED
    np.testing.assert_allclose(result.x, [1e4, 1e10], rtol=1e-7)
