"""Numerical tests for the Fischer LCP algorithm."""

import pytest
import numpy as np
from numpy.testing import assert_allclose

from ipwa.lcp.lcp_fischer import solve_lcp_fischer


# Default tolerance used in the tests
TOL = 1e-8


def assert_lcp_solution(M, q, w, z, tol=TOL):
    """Verify that the returned vectors satisfy the LCP conditions."""

    M = np.atleast_2d(np.asarray(M, dtype=float))
    q = np.asarray(q, dtype=float).reshape(-1)
    n = q.size

    # Verify the output types, dimensions, and data types
    assert isinstance(w, np.ndarray)
    assert isinstance(z, np.ndarray)

    assert w.shape == (n,)
    assert z.shape == (n,)

    assert w.dtype == np.float64
    assert z.dtype == np.float64

    # Verify that the solution contains only finite values
    assert np.all(np.isfinite(w))
    assert np.all(np.isfinite(z))

    # Verify the linear equation
    assert_allclose(w, M @ z + q, atol=tol, rtol=0.0)

    # Verify nonnegativity within the specified tolerance
    assert np.all(w >= -tol)
    assert np.all(z >= -tol)

    # Verify the natural residual
    residual = np.max(np.abs(np.minimum(z, w)))
    assert residual <= tol


# ============================================================
# UNIQUE SOLUTION
# ============================================================


@pytest.mark.parametrize(
    "M, q, expected_w, expected_z",
    [
        # Scalar LCP with a positive solution
        (
            [[2.0]],
            [-4.0],
            [0.0],
            [2.0],
        ),

        # Scalar LCP with a zero solution
        (
            [[2.0]],
            [4.0],
            [4.0],
            [0.0],
        ),

        # Scalar LCP with a degenerate solution
        (
            [[2.0]],
            [0.0],
            [0.0],
            [0.0],
        ),

        # Identity matrix with positive and zero components
        (
            np.eye(3),
            [-1.0, 2.0, -3.0],
            [0.0, 2.0, 0.0],
            [1.0, 0.0, 3.0],
        ),

        # Positive definite diagonal matrix
        (
            [[2.0, 0.0],
             [0.0, 3.0]],
            [-4.0, -9.0],
            [0.0, 0.0],
            [2.0, 3.0],
        ),

        # Symmetric positive definite matrix
        (
            [[2.0, -1.0],
             [-1.0, 2.0]],
            [-1.0, -1.0],
            [0.0, 0.0],
            [1.0, 1.0],
        ),

        # Nonsymmetric P-matrix
        (
            [[2.0, -1.0],
             [1.0, 2.0]],
            [-1.0, -3.0],
            [0.0, 0.0],
            [1.0, 1.0],
        ),

        # Positive definite matrix with an active constraint
        (
            [[2.0, 1.0],
             [1.0, 2.0]],
            [-2.0, 1.0],
            [0.0, 2.0],
            [1.0, 0.0],
        ),

        # Degenerate solution with zero complementary components
        (
            np.eye(3),
            [-1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ),
    ],
)
def test_lcp_fischer_unique_solution(M, q, expected_w, expected_z):
    """Test LCPs with a unique solution."""

    w, z = solve_lcp_fischer(M, q, tol=TOL)

    assert_lcp_solution(M, q, w, z)

    # Check the computed solution against the analytical solution
    assert_allclose(w, expected_w, atol=10 * TOL, rtol=0.0)
    assert_allclose(z, expected_z, atol=10 * TOL, rtol=0.0)


# ============================================================
# MULTIPLE DISCRETE SOLUTIONS
# ============================================================


@pytest.mark.parametrize(
    "z0, expected_w, expected_z",
    [
        # Initial guess near the first solution
        (
            [0.9, 0.1],
            [0.0, 1.0],
            [1.0, 0.0],
        ),

        # Initial guess near the second solution
        (
            [0.1, 0.9],
            [1.0, 0.0],
            [0.0, 1.0],
        ),

        # Symmetric initial guess near the third solution
        (
            [0.5, 0.5],
            [0.0, 0.0],
            [1.0 / 3.0, 1.0 / 3.0],
        ),
    ],
)
def test_lcp_fischer_multiple_discrete_solutions(z0, expected_w, expected_z):
    """Test an LCP with three distinct solutions."""

    M = np.array([
        [1.0, 2.0],
        [2.0, 1.0],
    ])

    q = np.array([-1.0, -1.0])

    w, z = solve_lcp_fischer(M, q, z0=z0, tol=TOL)

    assert_lcp_solution(M, q, w, z)

    # Verify that the initial guess leads to the expected solution
    assert_allclose(w, expected_w, atol=10 * TOL, rtol=0.0)
    assert_allclose(z, expected_z, atol=10 * TOL, rtol=0.0)


@pytest.mark.parametrize(
    "z0, expected_z",
    [
        ([0.1], [0.0]),
        ([0.9], [1.0]),
    ],
)
def test_lcp_fischer_scalar_multiple_solutions(z0, expected_z):
    """Test a scalar LCP with two distinct solutions."""

    M = np.array([[-1.0]])
    q = np.array([1.0])

    w, z = solve_lcp_fischer(M, q, z0=z0, tol=TOL)

    assert_lcp_solution(M, q, w, z)

    assert_allclose(z, expected_z, atol=10 * TOL, rtol=0.0)


# ============================================================
# INFINITELY MANY SOLUTIONS
# ============================================================


@pytest.mark.parametrize(
    "z0",
    [
        [0.0, 0.0],
        [0.2, 0.8],
        [0.8, 0.2],
        [0.5, 0.5],
        [1.0, 1.0],
        [1.0, 0.0],
        [0.0, 1.0],
    ],
)
def test_lcp_fischer_bounded_continuous_solution_set(z0):
    """Test an LCP with a bounded continuous solution set."""

    M = np.array([
        [1.0, 1.0],
        [1.0, 1.0],
    ])

    q = np.array([-1.0, -1.0])

    w, z = solve_lcp_fischer(M, q, z0=z0, tol=TOL)

    assert_lcp_solution(M, q, w, z)

    # Every nonnegative vector satisfying z[0] + z[1] = 1
    # is a solution of this LCP
    assert_allclose(np.sum(z), 1.0, atol=10 * TOL, rtol=0.0)

    assert_allclose(w, [0.0, 0.0], atol=10 * TOL, rtol=0.0)


@pytest.mark.parametrize(
    "z0",
    [
        [0.0, 0.0],
        [1.0, 2.0],
        [10.0, 20.0],
        [100.0, 200.0],
    ],
)
def test_lcp_fischer_unbounded_continuous_solution_set(z0):
    """Test an LCP with an unbounded continuous solution set."""

    M = np.zeros((2, 2))
    q = np.zeros(2)

    w, z = solve_lcp_fischer(M, q, z0=z0, tol=TOL)

    assert_lcp_solution(M, q, w, z)

    # Every nonnegative vector is a solution of this LCP
    assert_allclose(w, [0.0, 0.0], atol=TOL, rtol=0.0)

    # The initial guess is already a valid solution
    assert_allclose(z, z0, atol=TOL, rtol=0.0)


@pytest.mark.parametrize("z0", [[0.0, 0.0], [2.0, 5.0]])
def test_partially_unbounded_solution_set(z0):
    """Test an LCP with one fixed and one free component."""

    M = np.array([
        [1.0, 0.0],
        [0.0, 0.0],
    ])

    q = np.array([-1.0, 0.0])

    w, z = solve_lcp_fischer(M, q, z0=z0, tol=TOL)

    assert_lcp_solution(M, q, w, z)

    # The first component must be equal to one
    assert_allclose(z[0], 1.0, atol=10 * TOL, rtol=0.0)

    # The second component can be any nonnegative value
    assert z[1] >= -TOL


# ============================================================
# NO SOLUTION
# ============================================================


@pytest.mark.parametrize(
    "M, q",
    [
        # The complementary variable is always negative
        (
            [[0.0]],
            [-1.0],
        ),

        # The complementary variable is negative for every
        # nonnegative solution vector
        (
            [[-1.0]],
            [-1.0],
        ),

        # Inconsistent two-dimensional LCP
        (
            [[0.0, 0.0],
             [0.0, 0.0]],
            [-1.0, -1.0],
        ),
    ],
)
def test_lcp_fischer_no_solution(M, q):
    """Test LCPs that have no feasible solution."""

    # The solver is expected to report nonconvergence.
    # A RuntimeError is not a mathematical certificate of infeasibility.
    with pytest.raises(RuntimeError, match="failed to converge"):
        solve_lcp_fischer(M, q, tol=TOL, max_iter=30)


# ============================================================
# CONVERGENCE AND NONCONVERGENCE
# ============================================================


def test_lcp_fischer_initial_guess_is_exact_solution():
    """Verify immediate convergence from an exact initial solution."""

    M = np.eye(2)
    q = np.array([-1.0, -2.0])
    z0 = np.array([1.0, 2.0])

    w, z = solve_lcp_fischer(M, q, z0=z0, tol=TOL, max_iter=1)

    assert_lcp_solution(M, q, w, z)

    assert_allclose(z, z0, atol=TOL, rtol=0.0)


def test_lcp_fischer_maximum_iterations_reached():
    """Verify that insufficient iterations raise RuntimeError."""

    M = np.eye(2)
    q = np.array([-10.0, -20.0])

    with pytest.raises(RuntimeError, match="failed to converge"):
        solve_lcp_fischer(M, q, z0=[0.0, 0.0], tol=1e-12, max_iter=1)


def test_lcp_fischer_stationary_point_without_complementarity():
    """Test stagnation at a stationary point that is not a solution."""

    M = np.array([[-1.0]])
    q = np.array([1.0])

    # This LCP has two solutions: z = 0 and z = 1.
    # At z = 0.5, the merit function has a stationary point
    # that does not satisfy complementarity.
    with pytest.raises(RuntimeError, match="failed to converge"):
        solve_lcp_fischer(M, q, z0=[0.5], tol=TOL, max_iter=20)


@pytest.mark.parametrize("tol", [1e-3, 1e-6, 1e-8, 1e-10])
def test_lcp_fischer_convergence_tolerance(tol):
    """Verify that the requested convergence tolerance is satisfied."""

    M = np.eye(2)
    q = np.array([-2.0, -3.0])

    w, z = solve_lcp_fischer(M, q, z0=[0.0, 0.0], tol=tol)

    assert_lcp_solution(M, q, w, z, tol=tol)


# ============================================================
# INVALID PROBLEM DIMENSIONS
# ============================================================


@pytest.mark.parametrize(
    "M, q",
    [
        # Empty problem
        (
            np.empty((0, 0)),
            [],
        ),

        # Nonsquare matrix
        (
            [[1.0, 2.0, 3.0],
             [4.0, 5.0, 6.0]],
            [1.0, 2.0],
        ),

        # Matrix larger than the constant vector
        (
            np.eye(3),
            [1.0, 2.0],
        ),

        # Constant vector larger than the matrix
        (
            np.eye(2),
            [1.0, 2.0, 3.0],
        ),

        # Empty constant vector
        (
            np.eye(2),
            [],
        ),

        # Three-dimensional coefficient array
        (
            np.ones((2, 2, 2)),
            [1.0, 2.0],
        ),
    ],
)
def test_lcp_fischer_invalid_problem_dimensions(M, q):
    """Verify that incompatible problem dimensions are rejected."""

    with pytest.raises(ValueError):
        solve_lcp_fischer(M, q)


# ============================================================
# NONFINITE INPUT VALUES
# ============================================================


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_lcp_fischer_nonfinite_matrix(invalid_value):
    """Verify that nonfinite matrix entries are rejected."""

    M = np.eye(2)
    M[0, 0] = invalid_value

    q = np.array([-1.0, -1.0])

    with pytest.raises(ValueError, match="finite"):
        solve_lcp_fischer(M, q)


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_lcp_fischer_nonfinite_constant_vector(invalid_value):
    """Verify that nonfinite constant vector entries are rejected."""

    M = np.eye(2)
    q = np.array([-1.0, invalid_value])

    with pytest.raises(ValueError, match="finite"):
        solve_lcp_fischer(M, q)


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_lcp_fischer_nonfinite_initial_guess(invalid_value):
    """Verify that nonfinite initial guesses are rejected."""

    M = np.eye(2)
    q = np.array([-1.0, -1.0])
    z0 = np.array([1.0, invalid_value])

    with pytest.raises(ValueError, match="finite"):
        solve_lcp_fischer(M, q, z0=z0)


# ============================================================
# INVALID SOLVER PARAMETERS
# ============================================================


@pytest.mark.parametrize(
    "tol",
    [
        0.0,
        -1.0,
        -1e-6,
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_lcp_fischer_invalid_tolerance(tol):
    """Verify that invalid numerical tolerances are rejected."""

    M = np.eye(2)
    q = np.array([-1.0, -1.0])

    with pytest.raises(ValueError, match="Tolerance"):
        solve_lcp_fischer(M, q, tol=tol)


@pytest.mark.parametrize(
    "max_iter",
    [
        0,
        -1,
        -100,
        1.5,
        10.0,
        np.nan,
        np.inf,
        "100",
        None,
        False,
    ],
)
def test_lcp_fischer_invalid_max_iter(max_iter):
    """Verify that invalid iteration limits are rejected."""

    M = np.eye(2)
    q = np.array([-1.0, -1.0])

    with pytest.raises(ValueError, match="max_iter"):
        solve_lcp_fischer(M, q, max_iter=max_iter)


@pytest.mark.parametrize(
    "z0",
    [
        [],
        [1.0],
        [1.0, 2.0, 3.0],
    ],
)
def test_lcp_fischer_invalid_initial_guess_dimension(z0):
    """Verify that incompatible initial guess dimensions are rejected."""

    M = np.eye(2)
    q = np.array([-1.0, -1.0])

    with pytest.raises(ValueError, match="dimension of z0"):
        solve_lcp_fischer(M, q, z0=z0)


# ============================================================
# INITIAL GUESS
# ============================================================


def test_lcp_fischer_default_initial_guess():
    """Verify that the default initial guess is a vector of ones."""

    M = np.zeros((3, 3))
    q = np.zeros(3)

    w, z = solve_lcp_fischer(M, q, tol=TOL)

    assert_lcp_solution(M, q, w, z)

    assert_allclose(z, np.ones(3), atol=TOL, rtol=0.0)


def test_lcp_fischer_initial_guess_projection():
    """Verify projection onto the nonnegative orthant."""

    M = np.zeros((3, 3))
    q = np.zeros(3)

    z0 = np.array([-1.0, 2.0, -3.0])

    w, z = solve_lcp_fischer(M, q, z0=z0, tol=TOL)

    assert_lcp_solution(M, q, w, z)

    # Negative components must be projected onto zero
    assert_allclose(z, [0.0, 2.0, 0.0], atol=TOL, rtol=0.0)


# ============================================================
# SUPPORTED INPUT FORMATS
# ============================================================


@pytest.mark.parametrize(
    "M, q, z0",
    [
        # Python lists
        (
            [[1.0, 0.0], [0.0, 1.0]],
            [-2.0, -3.0],
            [0.0, 0.0],
        ),

        # Python tuples
        (
            ((1.0, 0.0), (0.0, 1.0)),
            (-2.0, -3.0),
            (0.0, 0.0),
        ),

        # NumPy arrays
        (
            np.eye(2),
            np.array([-2.0, -3.0]),
            np.zeros(2),
        ),

        # Column vectors
        (
            np.eye(2),
            np.array([[-2.0], [-3.0]]),
            np.array([[0.0], [0.0]]),
        ),

        # Row vectors
        (
            np.eye(2),
            np.array([[-2.0, -3.0]]),
            np.array([[0.0, 0.0]]),
        ),

        # Integer arrays
        (
            np.eye(2, dtype=int),
            np.array([-2, -3], dtype=int),
            np.zeros(2, dtype=int),
        ),

        # Single-precision arrays
        (
            np.eye(2, dtype=np.float32),
            np.array([-2.0, -3.0], dtype=np.float32),
            np.zeros(2, dtype=np.float32),
        ),
    ],
)
def test_lcp_fischer_supported_input_formats(M, q, z0):
    """Verify support for different array-like input formats."""

    w, z = solve_lcp_fischer(M, q, z0=z0, tol=TOL)

    assert_lcp_solution(M, q, w, z)

    assert_allclose(z, [2.0, 3.0], atol=10 * TOL, rtol=0.0)


def test_lcp_fischer_scalar_input():
    """Verify support for scalar one-dimensional problems."""

    M = 2.0
    q = -4.0

    w, z = solve_lcp_fischer(M, q, tol=TOL)

    assert_lcp_solution(M, q, w, z)

    assert_allclose(z, [2.0], atol=10 * TOL, rtol=0.0)


@pytest.mark.parametrize("max_iter", [100, np.int32(100), np.int64(100)])
def test_lcp_fischer_integer_iteration_limit(max_iter):
    """Verify support for Python and NumPy integer iteration limits."""

    M = np.eye(2)
    q = np.array([-2.0, -3.0])

    w, z = solve_lcp_fischer(M, q, tol=TOL, max_iter=max_iter)

    assert_lcp_solution(M, q, w, z)


# ============================================================
# INPUT ARRAY PRESERVATION
# ============================================================


def test_lcp_fischer_input_arrays_are_not_modified():
    """Verify that the solver does not modify the input arrays."""

    M = np.eye(2)
    q = np.array([-2.0, -3.0])
    z0 = np.array([-1.0, 0.0])

    # Store independent copies of the original inputs
    M_original = M.copy()
    q_original = q.copy()
    z0_original = z0.copy()

    w, z = solve_lcp_fischer(M, q, z0=z0, tol=TOL)

    assert_lcp_solution(M, q, w, z)

    # Verify exact preservation of the original input arrays
    np.testing.assert_array_equal(M, M_original)
    np.testing.assert_array_equal(q, q_original)
    np.testing.assert_array_equal(z0, z0_original)


# ============================================================
# DISPLAY OPTION
# ============================================================


def test_lcp_fischer_display_enabled(capsys):
    """Verify that iteration information is printed when requested."""

    M = np.eye(2)
    q = np.array([-2.0, -3.0])

    w, z = solve_lcp_fischer(M, q, z0=[0.0, 0.0], tol=TOL, display=True)

    assert_lcp_solution(M, q, w, z)

    # Capture the standard output
    captured = capsys.readouterr()

    # Verify that all iteration fields are displayed
    assert "Iteration:" in captured.out
    assert "Residual:" in captured.out
    assert "Merit:" in captured.out
    assert "Ratio:" in captured.out
    assert "Mu:" in captured.out


def test_lcp_fischer_display_disabled(capsys):
    """Verify that no iteration information is printed by default."""

    M = np.eye(2)
    q = np.array([-2.0, -3.0])

    w, z = solve_lcp_fischer(M, q, z0=[0.0, 0.0], tol=TOL, display=False)

    assert_lcp_solution(M, q, w, z)

    captured = capsys.readouterr()

    assert captured.out == ""
    assert captured.err == ""


# ============================================================
# LEAST-SQUARES FALLBACK
# ============================================================


def test_lcp_fischer_least_squares_fallback(monkeypatch):
    """Verify the fallback when the direct linear solver fails."""

    def failing_solve(*args, **kwargs):
        """Simulate a failure of the direct linear solver."""
        raise np.linalg.LinAlgError("Simulated linear solver failure.")

    # Replace the direct linear solver with a failing implementation
    monkeypatch.setattr(np.linalg, "solve", failing_solve)

    M = np.eye(2)
    q = np.array([-2.0, -3.0])

    # The LCP solver must use the least-squares fallback
    w, z = solve_lcp_fischer(M, q, z0=[0.0, 0.0], tol=TOL)

    assert_lcp_solution(M, q, w, z)

    assert_allclose(z, [2.0, 3.0], atol=10 * TOL, rtol=0.0)