"""Tools to solve the implicit equation in the ramp-based implicit representation."""

import numpy as np
from numpy.typing import ArrayLike

from .lcp.lcp_fischer import solve_lcp_fischer


def ramp(x: ArrayLike) -> tuple[np.ndarray | np.float64, np.ndarray | np.float64]:
    """
    Decompose a real-valued array into complementary nonnegative parts.

    Parameters
    ----------
    x : array_like
        Finite real integer or floating-point data representable in float64.
        Scalars and arrays of any shape, including empty arrays, are supported.

    Returns
    -------
    r : numpy.ndarray or numpy.float64
        Positive part of the input, defined elementwise as r = max(x, 0).

    c : numpy.ndarray or numpy.float64
        Complementary part of the input, defined elementwise as c = max(-x, 0).

    Raises
    ------
    TypeError
        If the input is not a supported real numeric array.

    ValueError
        If the input contains NaN or infinite values.

    Notes
    -----
    For every element, the returned arrays satisfy:
        x = r - c
        r >= 0
        c >= 0
        r * c = 0

    The float64 outputs preserve the shape of the input.

    Examples
    --------
    >>> r, c = ramp([-2.0, 0.0, 3.0])
    >>> r
    array([0., 0., 3.])
    >>> c
    array([2., 0., 0.])
    """
    x = _finite_array(x, "x")
    r = np.maximum(x, 0.0)
    return r, r - x


def solve_ieq(
    x: ArrayLike,
    C: ArrayLike,
    D: ArrayLike,
    e: ArrayLike,
    *,
    display: bool = False,
    z0: ArrayLike | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve the implicit equation y = C @ x + D @ ramp(y) + e.

    Parameters
    ----------
    x : array_like, shape (n, p)
        Input points, with one point per column (total of p points).
    C : array_like, shape (m, n)
        Input coefficient matrix.
    D : array_like, shape (m, m)
        Ramp coefficient matrix.
    e : array_like, shape (m,) or (m, 1)
        Constant vector (shared by all p points).
    display : bool, optional
        If True, display LCP solver iterations.
    z0 : array_like, shape (m,), optional
        Initial guess for the ramp vector in each LCP solve.

    Returns
    -------
    y : ndarray, shape (m, p)
        Solution at each input point.
    r : ndarray, shape (m, p)
        Positive part of the solution (i.e. ramp(y)).
    c : ndarray, shape (m, p)
        Complementary part of the solution (i.e. ramp(y) - y).
    error : ndarray, shape (p,)
        Euclidean norm of the equation residual at each p point.

    Raises
    ------
    TypeError
        If the inputs are not real numeric arrays or display is not boolean.
    ValueError
        If the array shapes are incompatible or the inputs are not finite.
    RuntimeError
        If the LCP solver fails to converge for an input point.

    Notes
    -----
    The implicit equation appears in the ramp-based implicit representation
    introduced in (Groff, Valmorbida, Gomes da Silva Jr., 2019), later
    expanded in (Groff, Valmorbida, Gomes da Silva Jr., 2023).

    Examples
    --------
    Solve an explicit affine equation with three input points:

    >>> x = np.array([[-1.0, 0.0, 1.0]])
    >>> C = np.array([[2.0]])
    >>> D = np.array([[0.0]])
    >>> e = np.array([1.0])
    >>> y, r, c, error = solve_ieq(x, C, D, e)
    >>> y
    array([[-1.,  1.,  3.]])
    >>> r
    array([[0., 1., 3.]])
    >>> c
    array([[1., 0., 0.]])
    >>> error
    array([0., 0., 0.])

    Solve a scalar implicit equation with a nonzero ramp coefficient:

    >>> x = np.array([[-2.0, 0.0, 2.0]])
    >>> C = np.array([[1.0]])
    >>> D = np.array([[0.5]])
    >>> e = np.array([0.0])
    >>> y, r, c, error = solve_ieq(x, C, D, e)
    >>> np.allclose(y, [[-2.0, 0.0, 4.0]])
    True
    >>> bool(np.all(error < 1e-8))
    True

    Solve a coupled system of two implicit equations:

    >>> x = np.array([[1.0, -1.0], [2.0, -2.0]])
    >>> C = np.eye(2)
    >>> D = np.array([[0.0, 0.5], [0.5, 0.0]])
    >>> e = np.zeros(2)
    >>> y, r, c, error = solve_ieq(x, C, D, e)
    >>> np.allclose(y, [[8.0 / 3.0, -1.0], [10.0 / 3.0, -2.0]])
    True
    >>> bool(np.all(error < 1e-8))
    True
    """
    if not isinstance(display, (bool, np.bool_)):
        raise TypeError("display must be boolean")

    x = _finite_array(x, "x")
    C = _finite_array(C, "C")
    D = _finite_array(D, "D")
    e = _finite_array(e, "e")

    if x.ndim != 2:
        raise ValueError("x must be a matrix with one point per column")
    if C.ndim != 2 or C.shape[1] != x.shape[0]:
        raise ValueError("C must have shape (m, n) for x of shape (n, p)")
    m = C.shape[0]
    if D.shape != (m, m):
        raise ValueError("D must have shape (m, m)")
    if e.shape not in ((m,), (m, 1)):
        raise ValueError("e must have shape (m,) or (m, 1)")

    affine = C @ x + e.reshape(m, 1)
    if not np.any(D):
        r, c = ramp(affine)
        return affine, r, c, np.zeros(x.shape[1])

    M = np.eye(m) - D
    y = np.empty_like(affine)
    for index, column in enumerate(affine.T):
        try:
            w, z = solve_lcp_fischer(M, -column, z0=z0, tol=1e-9, display=display)
        except RuntimeError as exc:
            raise RuntimeError(f"LCP failed at input column {index}: {exc}") from exc
        y[:, index] = ramp(z)[0] - ramp(w)[0]

    r, c = ramp(y)
    error = np.linalg.norm(y - (affine + D @ r), axis=0)
    return y, r, c, error


def _finite_array(value: ArrayLike, name: str) -> np.ndarray:
    """
    Convert real numeric data to a finite float64 array.

    Parameters
    ----------
    value : array_like
        Real integer or floating-point data representable in float64.
        Scalars and arrays of any shape, including empty arrays,
        are supported.
    name : str
        Name of the input used in validation error messages.

    Returns
    -------
    array : ndarray
        Finite float64 array with the same shape as the input.
        Scalar inputs are returned as zero-dimensional arrays.

    Raises
    ------
    TypeError
        If the input is not a supported real numeric array.
    ValueError
        If the input contains NaN or infinite values, or if its
        conversion to float64 produces nonfinite values.

    Notes
    -----
    Boolean, complex, string, and object arrays are not supported.
    A copy is avoided whenever possible.
    """
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be a real numeric array")
    array = array.astype(np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array
