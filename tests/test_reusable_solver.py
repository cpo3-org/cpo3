import cpo3
import numpy as np
import pytest
from scipy import sparse


def qp() -> cpo3.Problem:
    return cpo3.Problem(
        P=sparse.csc_matrix([[2.0, 1.0], [1.0, 2.0]]),
        c=[-5.0, -5.0],
        A=sparse.csc_matrix([[1.0, 0.0], [1.0, 1.0]]),
        b=[0.5, 2.0],
        cones=[cpo3.NonnegativeCone(2)],
    )


def check_point(actual: cpo3.Solution, fresh: cpo3.Solution) -> None:
    assert actual.status == fresh.status == cpo3.SolverStatus.SOLVED
    for a, b in [(actual.x, fresh.x), (actual.y, fresh.y), (actual.s, fresh.s)]:
        np.testing.assert_allclose(a, b, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("backend", [s for s in cpo3.LinearSolver if s.is_available()])
@pytest.mark.parametrize("eliminate", [True, False])
@pytest.mark.parametrize("ruiz_iters", [0, 2])
def test_matrix_updates(
    backend: cpo3.LinearSolver, eliminate: bool, ruiz_iters: int
) -> None:
    settings = cpo3.Settings(
        linear_solver=backend,
        eliminate_bounds=eliminate,
        ruiz_iters=ruiz_iters,
    )
    p = qp()
    solver = cpo3.Solver(p, settings=settings)
    first = solver.solve()
    assert first.info.symbolic_factorizations == 1
    # Update a singleton, a general row, and both parts of P. Stored zeros
    # must survive both the solve and a round trip through Problem.P.
    for t in [0.0, 0.5, 1.0]:
        A = p.A
        P = p.P
        assert P is not None
        A.data[:] = [1.5, t, 1.25]
        P.data[:] = [2.5, t, t, 2.0]
        q = cpo3.Problem(P=P, c=[-6, -5], A=A, b=[0.8, 2.5], cones=p.cones)
        solver.update(A=q.A, P=q.P)
        solver.update(b=q.b, c=q.c)
        expected = cpo3.solve(q, settings=settings, presolve=False)
        result = solver.solve()
        check_point(result, expected)
        assert result.info.symbolic_factorizations == 0
        assert result.info.factorizations == expected.info.factorizations
        assert result.info.primary_solves == expected.info.primary_solves
    np.testing.assert_allclose(first.x, [0.5, 1.5], atol=1e-6)
    np.testing.assert_array_equal(p.b, [0.5, 2.0])


def test_warm_starts_are_explicit() -> None:
    solver = cpo3.Solver(qp())
    first = solver.solve()
    point = first.point
    for actual, expected in zip(point, (first.x, first.y, first.s), strict=True):
        np.testing.assert_array_equal(actual, expected)
    solver.update(b=[0.6, 2.0])
    with pytest.raises(TypeError, match=r"solution\.point"):
        solver.solve(warm_start=first)  # ty: ignore[invalid-argument-type]
    result = solver.solve(warm_start=point)
    assert result.info.warm_start_used
    np.testing.assert_allclose(result.x, [0.6, 1.4], atol=1e-6)
    cold = solver.solve()
    assert cold.info.warm_start_used is None
    assert cold.info.symbolic_factorizations == 0


def test_invalid_update_is_atomic() -> None:
    solver = cpo3.Solver(qp())
    expected = solver.solve()
    with pytest.raises(ValueError, match="pattern"):
        solver.update(c=[1.0, 3.0], A=sparse.eye(2))
    with pytest.raises(ValueError, match="pattern"):
        solver.update(P=sparse.eye(2))
    with pytest.raises(ValueError, match="symmetric"):
        solver.update(P=sparse.csc_matrix([[1.0, 1.0], [2.0, 1.0]]))
    with pytest.raises(ValueError, match="length"):
        solver.update(b=[1.0])
    with pytest.raises(ValueError, match="finite"):
        solver.update(c=[np.nan, 1.0])
    check_point(solver.solve(), expected)


def test_soc_rhs_updates() -> None:
    p = cpo3.Problem(
        P=None,
        c=[20.0],
        A=sparse.csc_matrix([[0.0], [0.0], [1.0], [0.0]]),
        b=[1.0, 122.0, 0.0, 120.0],
        cones=[cpo3.NonnegativeCone(1), cpo3.SecondOrderCone(3)],
    )
    fresh = cpo3.solve(p, presolve=False)
    np.testing.assert_allclose(fresh.x, [-22.0], atol=1e-5)
    assert fresh.s[0] == pytest.approx(1.0)

    solver = cpo3.Solver(p)
    first = solver.solve()
    check_point(first, fresh)
    assert first.info.symbolic_factorizations == 1

    solver.update(b=[2.0, 125.0, 0.0, 120.0])
    updated = solver.solve()
    assert updated.info.symbolic_factorizations == 0
    np.testing.assert_allclose(updated.x, [-35.0], atol=1e-5)
    assert updated.s[0] == pytest.approx(2.0)

    solver.update(b=p.b)
    restored = solver.solve()
    assert restored.info.symbolic_factorizations == 0
    np.testing.assert_allclose(restored.x, [-22.0], atol=1e-5)


def test_cost_updates_change_the_active_bound() -> None:
    # x0 fixes x1, leaving a scalar QP in x2 with a shifted cost and bound.
    p = cpo3.Problem(
        P=sparse.csc_matrix([[1, 0, 0], [0, 2, 1], [0, 1, 2]]),
        c=[1, 2, -10],
        A=sparse.csc_matrix([[1, 0, 0], [1, 2, 0], [0, 1, 1], [0, 0, -1]]),
        b=[1, 5, 3, 0],
        cones=[cpo3.ZeroCone(2), cpo3.NonnegativeCone(2)],
    )
    solver = cpo3.Solver(p)
    for cost, x2 in [(-10, 1), (-3, 0.5), (1, 0)]:
        c = np.array([1, 2, cost])
        solver.update(c=c)
        result = solver.solve()
        assert result.status is cpo3.SolverStatus.SOLVED
        np.testing.assert_allclose(result.x, [1, 2, x2], atol=1e-7)
        np.testing.assert_allclose(p.A @ result.x + result.s, p.b, atol=1e-7)
        assert p.P is not None
        px = p.P @ result.x
        np.testing.assert_allclose(px + c + p.A.T @ result.y, 0, atol=1e-7)
        assert np.all(result.y[2:] >= 0)
        assert abs(result.s @ result.y) < 1e-7
        assert result.info.pobj == pytest.approx(result.x @ (0.5 * px + c))
        assert result.info.dobj == pytest.approx(result.info.pobj)


def test_soc_update_from_boundary_to_infeasible() -> None:
    p = cpo3.Problem(
        P=None,
        c=[1],
        A=sparse.csc_matrix([[1], [-1], [0], [0]]),
        b=[5, 0, 3, 4],
        cones=[cpo3.ZeroCone(1), cpo3.SecondOrderCone(3)],
    )
    solver = cpo3.Solver(p)
    result = solver.solve()
    assert result.status is cpo3.SolverStatus.SOLVED
    np.testing.assert_allclose(result.s, [0, 5, 3, 4], atol=1e-7)

    b = np.array([4, 0, 3, 4])
    solver.update(b=b)
    cert = solver.solve()
    assert cert.status is cpo3.SolverStatus.PRIMAL_INFEASIBLE
    assert cert.info.symbolic_factorizations == 0
    assert cert.y[1] >= np.linalg.norm(cert.y[2:]) - 1e-12
    assert b @ cert.y == pytest.approx(-1)
    np.testing.assert_allclose(p.A.T @ cert.y, 0, atol=1e-7)


def test_symbolic_reuse_across_status_changes() -> None:
    p = cpo3.Problem(
        P=None,
        c=[1.0],
        A=sparse.csc_matrix([[-1.0]]),
        b=[-1.0],
        cones=[cpo3.NonnegativeCone(1)],
    )
    solver = cpo3.Solver(p)
    first = solver.solve()
    assert first.info.symbolic_factorizations == 1
    with pytest.raises(ValueError):
        solver.update(b=[np.inf])
    check_point(solver.solve(), first)
    solver.update(c=[-1.0], b=[0.0])
    infeasible = solver.solve()
    assert infeasible.status == cpo3.SolverStatus.DUAL_INFEASIBLE
    assert infeasible.info.symbolic_factorizations == 0
    solver.update(c=[2.0], b=[-3.0])
    with pytest.raises(ValueError, match="certificate"):
        _ = infeasible.point
    solution = solver.solve()
    assert solution.status == cpo3.SolverStatus.SOLVED
    assert solution.info.symbolic_factorizations == 0
    np.testing.assert_allclose(solution.x, [3.0], atol=1e-6)


@pytest.mark.parametrize("ruiz_iters", [0, 2])
def test_equality_factor_reuse_and_scaling(ruiz_iters: int) -> None:
    p = cpo3.Problem(
        P=sparse.eye(1),
        c=[1.0],
        A=sparse.csc_matrix([[2.0]]),
        b=[10.0],
        cones=[cpo3.ZeroCone(1)],
    )
    solver = cpo3.Solver(p, settings=cpo3.Settings(ruiz_iters=ruiz_iters))
    assert solver.solve().info.factorizations == 1
    solver.update()
    assert solver.solve().info.factorizations == 0

    solver.update(b=[20.0])
    updated = solver.solve()
    np.testing.assert_allclose(updated.x, [10.0], atol=1e-7)
    assert updated.info.factorizations == int(ruiz_iters > 0)
    assert updated.info.symbolic_factorizations == 0
    assert solver.solve().info.factorizations == 0

    solver.update(c=[50.0])
    updated = solver.solve()
    assert updated.info.factorizations == int(ruiz_iters > 0)
    assert updated.info.symbolic_factorizations == 0
    np.testing.assert_allclose(updated.y, [-30.0], atol=1e-7)

    solver.update(A=sparse.csc_matrix([[4.0]]))
    solver.update(c=[2.0])
    changed = solver.solve()
    np.testing.assert_allclose(changed.x, [5.0], atol=1e-7)
    assert changed.info.factorizations == 1
    assert changed.info.symbolic_factorizations == 0


def fixed_qp() -> cpo3.Problem:
    # An equality fixes x0, which also appears in two inequalities.
    return cpo3.Problem(
        P=sparse.csc_matrix([[2, 1, 0], [1, 2, 1], [0, 1, 2]]),
        c=[-1, -5, -5],
        A=sparse.csc_matrix([[1, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 1]]),
        b=[0, 1, 0.5, 2],
        cones=[cpo3.ZeroCone(1), cpo3.NonnegativeCone(3)],
    )


def test_symbolic_reuse_across_vector_updates() -> None:
    p = fixed_qp()
    settings = cpo3.Settings()
    solver = cpo3.Solver(p, settings=settings)
    first = solver.solve()
    assert first.info.symbolic_factorizations == 1
    warm = solver.solve(warm_start=first.point)
    assert warm.info.warm_start_used
    check_point(warm, first)

    # A new RHS contradicts the fixed variable's upper bound.
    b = np.array([1.1, 1, 0.5, 2])
    solver.update(b=b)
    cert = solver.solve()
    assert cert.status is cpo3.SolverStatus.PRIMAL_INFEASIBLE
    assert np.linalg.norm(p.A.T @ cert.y) < settings.tol_infeas_rel * np.linalg.norm(
        cert.y
    )
    assert np.all(cert.y[1:] >= 0)
    assert b @ cert.y == pytest.approx(-1)
    assert cert.info.symbolic_factorizations == 0

    q = cpo3.Problem(P=p.P, c=[-1, -6, -5], A=p.A, b=[0.2, 1, 0.5, 2], cones=p.cones)
    solver.update(b=q.b)
    solver.update(c=q.c)
    result = solver.solve()
    check_point(result, cpo3.solve(q, presolve=False))
    assert result.info.symbolic_factorizations == 0


def test_symbolic_reuse_when_equality_coefficient_becomes_zero() -> None:
    p = fixed_qp()
    solver = cpo3.Solver(p)
    first = solver.solve()
    with pytest.raises(ValueError, match="pattern"):
        solver.update(A=sparse.csc_matrix(p.A.shape))
    assert solver.solve().info.symbolic_factorizations == 0

    # A stored zero preserves the sparsity pattern of the equality row.
    for coefficient in [1e-12, 0.0, 1.0]:
        A = p.A
        A.data[0] = coefficient
        solver.update(A=A)
        result = solver.solve()
        assert result.status is cpo3.SolverStatus.SOLVED
        assert result.info.symbolic_factorizations == 0
        if coefficient == 0:
            np.testing.assert_allclose(result.x, [-0.25, 0.75, 1.25], atol=1e-6)
        elif coefficient == 1:
            check_point(result, first)

    assert p.P is not None
    solver.update(P=2 * p.P)
    updated = solver.solve()
    assert updated.info.symbolic_factorizations == 0
    q = cpo3.Problem(P=2 * p.P, c=p.c, A=p.A, b=p.b, cones=p.cones)
    check_point(updated, cpo3.solve(q, presolve=False))
    assert solver.solve().info.symbolic_factorizations == 0


def test_ruiz_scales_tiny_entries_without_intermediate_overflow() -> None:
    # Each factor is about 1e160. Their product overflows, but the scaled
    # coefficient is about one. Exercise both constructor and update.
    p = cpo3.Problem(
        P=None,
        c=[0.0],
        A=sparse.csc_matrix([[1e-320]]),
        b=[0.0],
        cones=[cpo3.ZeroCone(1)],
    )
    solver = cpo3.Solver(p)
    assert solver.solve().status is cpo3.SolverStatus.SOLVED
    solver.update(A=sparse.eye(1))
    solver.update(A=p.A)
    assert solver.solve().status is cpo3.SolverStatus.SOLVED


def test_failed_equilibration_leaves_previous_problem_ready() -> None:
    p = cpo3.Problem(
        P=None, c=[-1, 0], A=sparse.eye(2), b=[2, 0], cones=[cpo3.SecondOrderCone(2)]
    )
    settings = cpo3.Settings(ruiz_iters=1)
    solver = cpo3.Solver(p, settings=settings)
    first = solver.solve()
    # The shared SOC row scale makes the second scaled entry exceed f64::MAX.
    a = sparse.diags([1e-320, 1e308])
    invalid = cpo3.Problem(P=None, c=p.c, A=a, b=[0, 0], cones=p.cones)
    with pytest.raises(RuntimeError, match="non-finite scaled matrix"):
        cpo3.Solver(invalid, settings=settings)
    with pytest.raises(RuntimeError, match="non-finite scaled matrix"):
        solver.update(A=a, b=[0, 0])
    restored = solver.solve()
    check_point(restored, first)
    assert restored.info.symbolic_factorizations == 0


def test_reuse_numeric_factors_when_only_homogeneous_scale_changes() -> None:
    p = cpo3.Problem(
        P=sparse.eye(1),
        c=[0],
        A=sparse.csc_matrix([[100]]),
        b=[1],
        cones=[cpo3.ZeroCone(1)],
    )
    solver = cpo3.Solver(p)
    assert solver.solve().info.factorizations == 1
    for rhs in [2, -2]:
        solver.update(b=[rhs])
        result = solver.solve()
        np.testing.assert_allclose(result.x, [rhs / 100], atol=1e-9)
        assert result.info.factorizations == 0
