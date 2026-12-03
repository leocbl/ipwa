import numpy as np
import pytest

from ipwa.ieq import solve_ieq


def test_solve_ieq_bemporad_mpc_grid():
    '''
    Based on Example 7.1 from (Bemporad et. al, 2002). The conversion
    from QP-MPC to ramp-based implicit representation is described in
    (Valmorbida, Hovd, 2023).
    '''
    H = np.array([[1.5064, 0.4838], [0.4838, 1.5258]])
    F = np.array([[9.6652, 5.2115], [7.0732, -7.0879]])
    G = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    W = np.array([2, 2, 2, 2])
    E = np.zeros((4, 2))

    S = E + G @ np.linalg.solve(H, F)

    C = -S
    D = np.eye(4) - G @ np.linalg.solve(H, G.T)
    e = -W.reshape(-1, 1)
    grid = np.linspace(-1.5, 1.5, 31)  # Grid of test points
    x = np.array(np.meshgrid(grid, grid)).reshape(2, -1)

    y, r, c, error = solve_ieq(x, C, D, e)

    np.testing.assert_array_equal(r, np.maximum(y, 0))
    np.testing.assert_array_equal(c, np.maximum(-y, 0))
    residual = np.linalg.norm(y - (C @ x + D @ r + e), axis=0)
    np.testing.assert_allclose(error, residual, atol=1e-13, rtol = 0.0)
    assert residual.max() < 1e-6


def test_solve_ieq_scalar_explicit_equation():
    y, r, c, error = solve_ieq([[-2, 0, 3]], [[2]], [[0]], [1])

    np.testing.assert_array_equal(y, [[-3, 1, 7]])
    np.testing.assert_array_equal(r, [[0, 1, 7]])
    np.testing.assert_array_equal(c, [[3, 0, 0]])
    np.testing.assert_array_equal(error, [0, 0, 0])


def test_solve_ieq_scalar_implicit_equation():
    y, r, c, error = solve_ieq([[-2, 3]], [[1]], [[0.5]], [0])

    np.testing.assert_allclose(y, [[-2, 6]], atol=1e-8, rtol = 0.0)
    np.testing.assert_allclose(r, [[0, 6]], atol=1e-8, rtol = 0.0)
    np.testing.assert_allclose(c, [[2, 0]], atol=1e-8, rtol = 0.0)
    np.testing.assert_allclose(error, [0, 0], atol=1e-8, rtol = 0.0)


def test_solve_ieq_empty_batch():
    y, r, c, error = solve_ieq(np.empty((1, 0)), [[1]], [[0.5]], [0])

    assert y.shape == r.shape == c.shape == (1, 0)
    assert error.shape == (0,)


@pytest.mark.parametrize(
    ("x", "C", "D", "e", "name"),
    [
        ([1], [[1]], [[0]], [0], "x"),
        ([[1]], [[1, 2]], [[0]], [0], "C"),
        ([[1]], [[1]], [0], [0], "D"),
        ([[1]], [[1]], [[0]], [0, 0], "e"),
    ],
)
def test_solve_ieq_incompatible_shapes(x, C, D, e, name):
    with pytest.raises(ValueError, match=f"^{name} must"):
        solve_ieq(x, C, D, e)
