import cpo3
import numpy as np
import pytest
from scipy import sparse


def path_problem() -> cpo3.Problem:
    # Minimize t with a tridiagonal PSD slack, diagonal t and off-diagonal 1.
    i, j = np.tril_indices(6)
    return cpo3.Problem(
        P=None,
        A=sparse.csc_matrix(-np.eye(6)[i, j, None]),
        b=np.sqrt(2.0) * (i == j + 1),
        c=[1.0],
        cones=[cpo3.PositiveSemidefiniteCone(6)],
    )


def check_psd(v: np.ndarray) -> None:
    x = np.zeros((6, 6))
    x[np.tril_indices(6)] = v / np.sqrt(2.0)
    x = x + x.T
    x[np.diag_indices(6)] = v[[0, 2, 5, 9, 14, 20]]
    assert np.linalg.eigvalsh(x)[0] >= -1e-8


def test_chordal_updates_and_completion() -> None:
    p = path_problem()
    solver = cpo3.Solver(p)
    first = solver.solve()
    assert first.status is cpo3.SolverStatus.SOLVED
    assert first.info.symbolic_factorizations == 1
    assert first.x[0] == pytest.approx(2 * np.cos(np.pi / 7), abs=1e-7)
    check_psd(first.y)
    check_psd(first.s)
    assert abs(first.y[-6]) > 0.01  # completed dual entry outside the path
    warm = solver.solve(warm_start=first.point)
    assert warm.info.warm_start_used
    assert warm.info.symbolic_factorizations == 0

    b = p.b.copy()
    b[-6] = 1.0
    with pytest.raises(ValueError, match="chordal decomposition"):
        solver.update(b=b, c=[-1.0])
    unchanged = solver.solve()
    np.testing.assert_allclose(unchanged.x, first.x)
    assert unchanged.info.symbolic_factorizations == 0

    dense = cpo3.Solver(p, settings=cpo3.Settings(chordal_decomposition=False))
    dense.update(b=b)
    assert dense.solve().status is cpo3.SolverStatus.SOLVED


def test_stored_zeros_and_quadratic_updates() -> None:
    p = path_problem()
    a = p.A
    # One path edge is present only as a stored zero at construction.
    b = p.b.copy()
    b[1] = 0.0
    a = sparse.csc_matrix(
        (np.insert(a.data, 1, 0.0), np.insert(a.indices, 1, 1), [0, 7]), shape=a.shape
    )
    solver = cpo3.Solver(
        cpo3.Problem(P=sparse.eye(1), c=[1.0], A=a, b=b, cones=p.cones)
    )
    assert solver.solve().status is cpo3.SolverStatus.SOLVED
    a.data[1] = 0.1
    q = cpo3.Problem(P=2 * sparse.eye(1), c=[2.0], A=a, b=p.b, cones=p.cones)
    solver.update(A=q.A, P=q.P, b=q.b, c=q.c)
    result = solver.solve()
    dense = cpo3.Solver(q, settings=cpo3.Settings(chordal_decomposition=False)).solve()
    assert result.status is dense.status is cpo3.SolverStatus.SOLVED
    np.testing.assert_allclose(result.x, dense.x, atol=1e-7)
    assert result.info.symbolic_factorizations == 0


def test_chordal_after_presolve() -> None:
    p = path_problem()
    # Presolve eliminates the first variable before chordal conversion.
    q = cpo3.Problem(
        P=None,
        c=[1.0, 1.0],
        A=sparse.block_diag([[[1.0]], p.A]),
        b=np.r_[3.0, p.b],
        cones=[cpo3.ZeroCone(1), *p.cones],
    )
    first = cpo3.solve(q)
    assert first.info.presolve_columns_removed == 1
    for sol in [first, cpo3.solve(q, warm_start=first.point)]:
        assert sol.status is cpo3.SolverStatus.SOLVED
        np.testing.assert_allclose(sol.x, [3.0, 2 * np.cos(np.pi / 7)], atol=1e-7)
        np.testing.assert_allclose(q.A.T @ sol.y, -q.c, atol=1e-7)
        check_psd(sol.y[1:])
        check_psd(sol.s[1:])


def test_chordal_certificates() -> None:
    p = path_problem()
    q = cpo3.Problem(
        P=None,
        c=p.c,
        A=sparse.vstack([[[1.0]], p.A]),
        b=np.r_[0.0, p.b],
        cones=[cpo3.ZeroCone(1), *p.cones],
    )
    cert = cpo3.Solver(q).solve()
    assert cert.status is cpo3.SolverStatus.PRIMAL_INFEASIBLE
    np.testing.assert_allclose(q.A.T @ cert.y, 0.0, atol=1e-7)
    assert q.b @ cert.y == pytest.approx(-1.0)
    check_psd(cert.y[1:])
    solver = cpo3.Solver(p)
    solver.update(c=[-1.0])
    ray = solver.solve()
    assert ray.status is cpo3.SolverStatus.DUAL_INFEASIBLE
    np.testing.assert_allclose(p.A @ ray.x + ray.s, 0.0, atol=1e-7)
    np.testing.assert_allclose(ray.x, [1.0])
    check_psd(ray.s)
