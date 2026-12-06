import numpy as np
import pytest

from ipwa import ieq
from ipwa.discrete_time_ipwa import DiscreteTimePWA


def test_simulate_implicit_trajectory_and_warm_start(monkeypatch):
    guesses = []
    solve_lcp = ieq.solve_lcp_fischer

    def record_guess(M, q, *, z0, **kwargs):
        guesses.append(None if z0 is None else z0.copy())
        return solve_lcp(M, q, z0=z0, **kwargs)

    monkeypatch.setattr(ieq, "solve_lcp_fischer", record_guess)
    system = DiscreteTimePWA([[1]], [[-0.5]], [[1]], [[0.5]], [2], [1])

    trajectory, time = system.simulate([-2], 3)

    np.testing.assert_allclose(trajectory, [[-2, 0, 1, 1]], atol=1e-9, rtol=0.0)
    np.testing.assert_array_equal(time, [0, 1, 2, 3])
    assert np.issubdtype(time.dtype, np.integer)
    assert guesses[0] is None
    np.testing.assert_allclose(guesses[1:], [[0], [2]], atol=1e-9, rtol=0.0)

    system.simulate([-2], 1)
    assert guesses[-1] is None


def test_simulate_vector_state_with_sampling_period():
    system = DiscreteTimePWA(
        np.eye(2), [[1], [-1]], [[1, 1]], [[0]], [[1], [2]], [[0]], T=0.25
    )

    trajectory, time = system.simulate([[1], [0]], 2)

    np.testing.assert_array_equal(trajectory, [[1, 3, 8], [0, 1, -1]])
    np.testing.assert_array_equal(time, [0, 0.25, 0.5])


def test_simulate_zero_steps_and_solver_failure():
    system = DiscreteTimePWA([[1]], [[1]], [[1]], [[1]], [0], [0])

    trajectory, time = system.simulate([1], 0)

    np.testing.assert_array_equal(trajectory, [[1]])
    np.testing.assert_array_equal(time, [0])
    with pytest.raises(RuntimeError, match="failed at step 0"):
        system.simulate([1], 1)


def test_simulate_rejects_invalid_arguments():
    with pytest.raises(ValueError, match="B must have shape"):
        DiscreteTimePWA([[1]], [[1], [2]], [[1]], [[0]], [0], [0])
    with pytest.raises(ValueError, match="T must be a positive scalar"):
        DiscreteTimePWA([[1]], [[1]], [[1]], [[0]], [0], [0], T=0)

    system = DiscreteTimePWA([[1]], [[1]], [[1]], [[0]], [0], [0])
    with pytest.raises(ValueError, match="x0 must have shape"):
        system.simulate([1, 2], 1)
    with pytest.raises(ValueError, match="steps must be nonnegative"):
        system.simulate([1], -1)
    with pytest.raises(TypeError, match="steps must be an integer"):
        system.simulate([1], 1.5)
