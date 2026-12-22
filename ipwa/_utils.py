"""Tools to assert expressions."""

import numpy as np
import cvxpy as cp
from numpy.typing import ArrayLike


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