"""Build CVXPY constraints for sufficient conditions for matrix copositivity."""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations_with_replacement, product
from math import comb
from numbers import Integral

import cvxpy as cp
import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import coo_matrix

from ._utils import _matrix_expression


def _homogeneous_monomials(k: int, degree: int) -> tuple[tuple[int, ...], ...]:
    """Enumerate all homogeneous exponent tuples via variable multisets."""
    exponents = []
    for indices in combinations_with_replacement(range(k), degree):
        alpha = [0] * k
        for index in indices:
            alpha[index] += 1
        exponents.append(tuple(alpha))
    return tuple(exponents)


def _multinomial(exponents: tuple[int, ...]) -> int:
    """Compute the expansion coefficient for a power of a sum."""
    remaining = sum(exponents)
    coefficient = 1
    for exponent in exponents:
        coefficient *= comb(remaining, exponent)
        remaining -= exponent
    return coefficient


def _coefficient_operators(k: int, degree: int):
    """Build sparse maps taking full row-major matrix vectors to coefficients.

    Given the parity formulation, only even exponent tuples are needed because
    both factors of each basis product have the same parity.
    """
    basis = _homogeneous_monomials(k, degree + 2)
    
    groups = defaultdict(list)
    for alpha in basis:
        groups[tuple(exponent % 2 for exponent in alpha)].append(alpha)
    bases = tuple(tuple(group) for group in groups.values())
    exponents = tuple(tuple(2 * a for a in alpha) for alpha in basis)

    coefficient_rows = {alpha: row for row, alpha in enumerate(exponents)}

    gram_rows = []
    for block in bases:
        for alpha, beta in product(block, repeat=2):
            gamma = tuple(a + b for a, b in zip(alpha, beta))
            gram_rows.append(coefficient_rows[gamma])
    gram_columns = np.arange(len(gram_rows))
    gram_operator = coo_matrix(
        (np.ones(len(gram_rows)), (gram_rows, gram_columns)),
        shape=(len(exponents), len(gram_rows)),
    ).tocsr()

    matrix_rows = []
    matrix_columns = []
    matrix_weights = []
    for alpha in _homogeneous_monomials(k, degree):
        weight = _multinomial(alpha)
        doubled = [2 * a for a in alpha]
        for i, j in product(range(k), repeat=2):
            doubled[i] += 2
            doubled[j] += 2
            matrix_rows.append(coefficient_rows[tuple(doubled)])
            matrix_columns.append(i * k + j)
            matrix_weights.append(weight)
            doubled[i] -= 2
            doubled[j] -= 2
    matrix_operator = coo_matrix(
        (np.asarray(matrix_weights, dtype=float), (matrix_rows, matrix_columns)),
        shape=(len(exponents), k * k),
    ).tocsr()
    return bases, exponents, gram_operator, matrix_operator


def copositivity_constraint(
    M: ArrayLike | cp.Expression,
    *,
    degree: int = 0,
) -> tuple[dict, list[cp.Constraint]]:
    """Build a sufficient certificate of copositivity for a symmetric matrix.

    The certificate is selected according to the relaxation degree.
    Degree zero imposes elementwise nonnegativity, whereas positive
    degrees impose a sum-of-squares (SOS) certificate.

    Parameters
    ----------
    M : array_like or cvxpy.Expression, shape (k, k)
        Finite real symmetric data or a real symmetric affine expression.
        To supply a structurally symmetric expression that CVXPY cannot
        recognize as such, use ``cvxpy.symmetric_wrap``.
    degree : int, optional
        Nonnegative integer selecting the copositivity certificate.
        - degree = 0: impose elementwise nonnegativity of M.
        - degree >= 1: impose an SOS certificate, using degree as
          the exponent of the squared Euclidean norm in the
          copositivity polynomial. See (Parrilo, 2000).

        The default is 0.

    Returns
    -------
    variables : dict
        Contains the input matrix expression under ``M``.

        For positive degrees, also contains:

        - ``gram_matrices``: tuple of symmetric Gram matrix variables.
        - ``monomial_bases``: tuple of monomial exponent bases, in the
          same order as the Gram matrices.
        - ``coefficient_exponents``: exponent vectors defining the
          coefficient matching order.
        - ``gram_coefficients``: affine expression containing the
          coefficients of the Gram matrix polynomial.
        - ``polynomial_coefficients``: affine expression containing
          the coefficients of the copositivity polynomial.
    constraints : list of cvxpy.Constraint
        Certificate constraints to include in an optimization problem.

    Raises
    ------
    TypeError
        If degree is not an integer or the input data are not real
        numeric arrays.

    ValueError
        If degree is negative, formulation is invalid, or the matrix
        is empty, nonsymmetric, nonfinite, nonaffine, or nonsquare.
    """
    if isinstance(degree, bool) or not isinstance(degree, Integral):
        raise TypeError("degree must be an integer")
    if degree < 0:
        raise ValueError("degree must be nonnegative")

    matrix = _matrix_expression(M, "M", symmetric=True)
    variables = {"M": matrix}

    # Degree zero: elementwise nonnegativity certificate.
    if degree == 0:
        return variables, [matrix >= 0]

    # Positive degrees: sum-of-squares certificate.
    k = matrix.shape[0]

    # Construct the coefficient operators
    bases, exponents, gram_operator, matrix_operator = (
        _coefficient_operators(k, degree)
    )

    # Parity formulation: one Gram matrix per nonempty parity class.
    # Dense formulation: one Gram matrix for the complete basis.
    grams = tuple(
        cp.Variable((len(block), len(block)), symmetric=True)
        for block in bases
    )

    # Construct the polynomial coefficient expressions.
    gram_vector = cp.hstack([
        cp.vec(gram, order="C")
        for gram in grams
    ])

    gram_coefficients = gram_operator @ gram_vector

    polynomial_coefficients = matrix_operator @ cp.vec(matrix, order="C")

    # Store the Gram matrices, monomial bases, and coefficient
    # expressions for subsequent inspection.
    variables.update(
        gram_matrices=grams,
        monomial_bases=bases,
        coefficient_exponents=exponents,
        gram_coefficients=gram_coefficients,
        polynomial_coefficients=polynomial_coefficients,
    )

    constraints = [gram >> 0 for gram in grams]

    constraints.append(gram_coefficients == polynomial_coefficients)

    return variables, constraints
