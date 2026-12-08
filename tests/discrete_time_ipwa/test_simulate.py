import numpy as np
import pytest

from ipwa import ieq
from ipwa import discrete_time_ipwa


def test_simulate_implicit_trajectory_and_warm_start(monkeypatch):
    guesses = []
    solve_lcp = ieq.solve_lcp_fischer

    def record_guess(M, q, *, z0, **kwargs):
        guesses.append(None if z0 is None else z0.copy())
        return solve_lcp(M, q, z0=z0, **kwargs)

    monkeypatch.setattr(ieq, "solve_lcp_fischer", record_guess)
    system = discrete_time_ipwa.DiscreteTimePWA([[1]], [[-0.5]], [[1]], [[0.5]], [2], [1])

    trajectory, time = system.simulate([-2], 3)

    np.testing.assert_allclose(trajectory, [[-2, 0, 1, 1]], atol=1e-9, rtol=0.0)
    np.testing.assert_array_equal(time, [0, 1, 2, 3])
    assert np.issubdtype(time.dtype, np.integer)
    assert guesses[0] is None
    np.testing.assert_allclose(guesses[1:], [[0], [2]], atol=1e-9, rtol=0.0)

    system.simulate([-2], 1)
    assert guesses[-1] is None


def test_simulate_vector_state_with_sampling_period():
    system = discrete_time_ipwa.DiscreteTimePWA(
        np.eye(2), [[1], [-1]], [[1, 1]], [[0]], [[1], [2]], [[0]], T=0.25
    )

    trajectory, time = system.simulate([[1], [0]], 2)

    np.testing.assert_array_equal(trajectory, [[1, 3, 8], [0, 1, -1]])
    np.testing.assert_array_equal(time, [0, 0.25, 0.5])


def test_simulate_zero_steps_and_solver_failure():
    system = discrete_time_ipwa.DiscreteTimePWA([[1]], [[1]], [[1]], [[1]], [0], [0])

    trajectory, time = system.simulate([1], 0)

    np.testing.assert_array_equal(trajectory, [[1]])
    np.testing.assert_array_equal(time, [0])
    with pytest.raises(RuntimeError, match="failed at step 0"):
        system.simulate([1], 1)


def test_simulate_rejects_invalid_arguments():
    with pytest.raises(ValueError, match="B must have shape"):
        discrete_time_ipwa.DiscreteTimePWA([[1]], [[1], [2]], [[1]], [[0]], [0], [0])
    with pytest.raises(ValueError, match="T must be a positive scalar"):
        discrete_time_ipwa.DiscreteTimePWA([[1]], [[1]], [[1]], [[0]], [0], [0], T=0)

    system = discrete_time_ipwa.DiscreteTimePWA([[1]], [[1]], [[1]], [[0]], [0], [0])
    with pytest.raises(ValueError, match="x0 must have shape"):
        system.simulate([1, 2], 1)
    with pytest.raises(ValueError, match="steps must be nonnegative"):
        system.simulate([1], -1)
    with pytest.raises(TypeError, match="steps must be an integer"):
        system.simulate([1], 1.5)


@pytest.mark.parametrize(
    "residual, tol, accepted",
    [
        (1e-9, 1e-8, True),
        (1e-8, 1e-8, True),
        (1e-7, 1e-8, False),
        (1e-7, 1e-6, True),
        (0.0, 0.0, True),
        (1e-15, 0.0, False),
        (np.nan, 1e-8, False),
        (np.inf, 1e-8, False),
    ],
)
def test_simulate_residual_tolerance(monkeypatch, residual, tol, accepted):
    solve_ieq = discrete_time_ipwa.solve_ieq

    def mock_solve_ieq(*args, **kwargs):
        y, r, info, _ = solve_ieq(*args, **kwargs)
        return y, r, info, np.array([residual])

    monkeypatch.setattr(discrete_time_ipwa, "solve_ieq", mock_solve_ieq)

    system = discrete_time_ipwa.DiscreteTimePWA([[1]], [[1]], [[1]], [[0]], [0], [0])

    if accepted:
        trajectory, time = system.simulate([1], 1, tol=tol)

        np.testing.assert_allclose(
            trajectory, [[1, 2]], atol=1e-9, rtol=0.0
        )
        np.testing.assert_array_equal(time, [0, 1])
    else:
        with pytest.raises(RuntimeError, match="failed at step 0: residual"):
            system.simulate([1], 1, tol=tol)
