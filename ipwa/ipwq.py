"""Tools to evaluate piecewise quadratic functions in the ramp-based implicit representation."""

import numpy as np
import cvxpy as cp
from numpy.typing import ArrayLike

from .ieq import _finite_array, solve_ieq


def ipwq_eval(
    H: ArrayLike,
    Ch: ArrayLike,
    Dh: ArrayLike,
    eh: ArrayLike,
    x: ArrayLike,
    tol: float = 1e-8,
) -> float | np.ndarray:
    """
    Evaluate the piecewise quadratic function
    
    h(x) = w.T @ H @ w

    with
    
    w = [1, x, ramp(y)]
    y = Ch @ x + Dh @ ramp(y) + eh

    Parameters
    ----------
    H : array_like, shape (1 + n + m, 1 + n + m)
        Quadratic coefficient matrix.
    Ch : array_like, shape (m, n)
        State coefficient matrix in the implicit equation.
    Dh : array_like, shape (m, m)
        Ramp coefficient matrix in the implicit equation.
    eh : array_like, shape (m,) or (m, 1)
        Offset in the implicit equation.
    x : array_like
        A single point of shape (n,), a list of p point of shape
        (p, n), or a NumPy list of shape (n, p) with points
        in columns. An empty list represents zero points.
    tol : float, optional
        Maximum accepted Euclidean norm of the implicit equation residual.
        Must be finite and nonnegative. Default is 1e-8.

    Returns
    -------
    value : float or ndarray of shape (p,)
        Function value for a single input vector, or one value per
        points in the order supplied for a batch evaluation.

    Raises
    ------
    TypeError
        If an input is not real numeric data.
    ValueError
        If an input has an incompatible shape or contains nonfinite values.
    RuntimeError
        If the LCP solver fails to converge at a point, or if the residual
        is nonfinite or exceeds tol.
    """
    H = _finite_array(H, "H")
    Ch = _finite_array(Ch, "Ch")
    Dh = _finite_array(Dh, "Dh")
    eh = _finite_array(eh, "eh")
    states = _finite_array(x, "x")
    tolerance = _finite_array(tol, "tol")
    
    if tolerance.ndim != 0 or tolerance < 0:
        raise ValueError("tol must be a finite nonnegative scalar")
    if Ch.ndim != 2:
        raise ValueError("Ch must have shape (m, n)")
    m, n = Ch.shape
    size = 1 + n + m
    if H.shape != (size, size):
        raise ValueError("H must have shape (1 + n + m, 1 + n + m)")

    single = states.ndim == 1
    if isinstance(x, (list, tuple)) and len(x) == 0:
        single = False
        states = np.empty((n, 0))
    elif single:
        states = states[:, None]
    elif states.ndim == 2 and not isinstance(x, np.ndarray):
        states = states.T
    if states.ndim != 2 or states.shape[0] != n:
        raise ValueError("x must contain state vectors of length n")

    values = np.empty(states.shape[1])
    z0 = None
    for index, state in enumerate(states.T):
        try:
            _, ramps, _, error = solve_ieq(state[:, None], Ch, Dh, eh, z0=z0)
        except RuntimeError as exc:
            raise RuntimeError(f"Implicit equation failed at state {index}: {exc}") from exc
        residual = error[0]
        if not np.isfinite(residual) or residual > tolerance:
            raise RuntimeError(
                f"Implicit equation failed at state {index}: "
                f"residual {residual} is nonfinite or exceeds tolerance {tol}"
            )
        z0 = ramps[:, 0]
        w = np.concatenate(([1.0], state, z0))
        values[index] = w @ H @ w
    return float(values[0]) if single else values


def _matrix_expression(
    value: ArrayLike | cp.Expression,
    name: str,
    *,
    shape: tuple[int, int] | None = None,
    symmetric: bool = True,
) -> cp.Expression:
    """
    Validate matrix data and return a real affine CVXPY expression.

    Validate numerical matrix data or symbolic CVXPY expressions with
    optional shape and symmetry requirements. Numerical inputs are converted
    to CVXPY constants, while existing CVXPY expressions are preserved.

    Parameters
    ----------
    value : ArrayLike or cp.Expression
        Matrix data to be validated. CVXPY expressions must be real and
        affine. Numerical inputs must contain finite values only.
    name : str
        Name of the argument being validated, used in error messages.
    shape : tuple of int or None, optional
        Required matrix shape, specified as (number of rows, number of
        columns). If None (default), any nonempty two-dimensional matrix
        is accepted.
    symmetric : bool, optional
        Whether to require the matrix to be square and symmetric.
        The default is True.

    Returns
    -------
    cp.Expression
        Validated matrix expression. If `value` is already a CVXPY
        expression, the original expression is returned. Otherwise,
        the numerical data are converted to a CVXPY constant.

    Raises
    ------
    ValueError
        If any of the following conditions holds:

        - The CVXPY expression is not real or affine.
        - No shape is specified and the input is not a nonempty
        two-dimensional matrix.
        - The input shape does not match the specified shape.
        - The available numerical data contain non-finite values.
        - Symmetry is required but the matrix is not square.
        - Symmetry is required but the matrix is not symmetric.

    Examples
    --------
    Validate a numerical matrix and convert it to a CVXPY constant:

    >>> A = np.eye(3)
    >>> matrix = _matrix_expression(A, "A")
    >>> isinstance(matrix, cp.Constant)
    True

    Validate a symmetric decision variable:

    >>> X = cp.Variable((3, 3), symmetric=True)
    >>> matrix = _matrix_expression(X, "X")
    >>> matrix is X
    True

    Validate an affine matrix expression with a prescribed shape:

    >>> X = cp.Variable((3, 3))
    >>> A = np.eye(3)
    >>> matrix = _matrix_expression(2 * X + A, "matrix", shape=(3, 3), symmetric=False)
    >>> matrix.shape
    (3, 3)
    """
    if isinstance(value, cp.Expression):
        matrix = value
        if not matrix.is_real() or not matrix.is_affine():
            raise ValueError(f"{name} must be a real affine expression")
        numeric = matrix.value if matrix.is_constant() and not matrix.parameters() else None
    else:
        numeric = _finite_array(value, name)
        matrix = None

    actual_shape = matrix.shape if matrix is not None else numeric.shape
    if shape is None and (len(actual_shape) != 2 or 0 in actual_shape):
        raise ValueError(f"{name} must be a nonempty matrix")
    if shape is not None and actual_shape != shape:
        raise ValueError(f"{name} must have shape {shape}")

    if numeric is not None:
        if hasattr(numeric, "toarray"):
            numeric = numeric.toarray()
        if not np.all(np.isfinite(numeric)):
            raise ValueError(f"{name} must contain finite values")

    if symmetric:
        if actual_shape[0] != actual_shape[1]:
            raise ValueError(f"{name} must be square")
        if numeric is not None:
            is_symmetric = np.allclose(numeric, numeric.T, rtol=1e-9, atol=1e-12)
        else:
            is_symmetric = matrix.is_symmetric()
        if not is_symmetric:
            raise ValueError(f"{name} must be symmetric")

    return matrix if matrix is not None else cp.Constant(numeric)