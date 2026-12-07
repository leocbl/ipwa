"""Tools to evaluate piecewise quadratic functions in the ramp-based implicit representation."""

import numpy as np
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
