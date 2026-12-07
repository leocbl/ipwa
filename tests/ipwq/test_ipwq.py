import numpy as np
import pytest

from ipwa import ipwq
from ipwa.ipwq import ipwq_eval


def test_ipwq_eval_single_state():
    H = [[2, 3, 0], [3, 4, 5], [0, 5, 6]]
    # y = x + 0.5 * ramp(y) + 1 gives ramp(y) = 6 at x = 2.
    value = ipwq_eval(H, [[1]], [[0.5]], [[1]], [2])

    assert isinstance(value, float)
    assert value == pytest.approx(366.0)


@pytest.mark.parametrize("trajectory", [False, True])
def test_ipwq_eval_batch(trajectory, monkeypatch):
    guesses = []
    solve_ieq = ipwq.solve_ieq

    def record_guess(x, C, D, e, *, z0):
        assert x.shape == (2, 1)
        guesses.append(None if z0 is None else z0.copy())
        return solve_ieq(x, C, D, e, z0=z0)

    monkeypatch.setattr(ipwq, "solve_ieq", record_guess)
    states = [[2, 1], [-1, 3], [1, 2]]
    x = np.array(states).T if trajectory else states
    values = ipwq_eval(np.eye(4), [[1, 0]], [[0.5]], [0], x)

    np.testing.assert_allclose(values, [22, 11, 10])
    assert len(guesses) == 3
    assert guesses[0] is None
    np.testing.assert_allclose(guesses[1], [4])
    np.testing.assert_allclose(guesses[2], [0], atol=1e-9)


@pytest.mark.parametrize("residual", [2e-6, np.nan, np.inf])
def test_ipwq_eval_rejects_invalid_residual(monkeypatch, residual):
    errors = iter([1e-6, residual])

    def solve_with_residual(x, C, D, e, z0=None):
        return None, np.zeros((1, 1)), None, np.array([next(errors)])

    monkeypatch.setattr(ipwq, "solve_ieq", solve_with_residual)
    with pytest.raises(RuntimeError, match="state 1: residual .* tolerance"):
        ipwq.ipwq_eval(np.eye(3), [[1]], [[0]], [0], [[0], [1]], tol=1e-6)


@pytest.mark.parametrize("tol", [-1, np.nan, np.inf, [1e-6]])
def test_ipwq_eval_rejects_invalid_tolerance(tol):
    with pytest.raises(ValueError, match="tol"):
        ipwq.ipwq_eval(np.eye(3), [[1]], [[0]], [0], [0], tol=tol)


def test_ipwq_eval_empty_batch():
    values = ipwq_eval(np.eye(3), [[1]], [[0.5]], [0], [])

    assert values.shape == (0,)


def test_ipwq_eval_rejects_incompatible_h():
    with pytest.raises(ValueError, match="H must have shape"):
        ipwq_eval(np.eye(2), [[1]], [[0]], [0], [1])
