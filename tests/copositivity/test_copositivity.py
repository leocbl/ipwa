"""Analytical and numerical checks for the copositivity constraint builders."""

from collections import defaultdict
from itertools import combinations, product
from math import comb

import cvxpy as cp
import numpy as np
import pytest
from scipy.sparse import issparse

from ipwa.copositivity import (
    _coefficient_operators,
    _homogeneous_monomials,
    _multinomial,
    copositivity_constraint,
)


@pytest.fixture
def solve_sdp():
    """Return a solver callable for open-source SDP validation."""
    available = cp.installed_solvers()
    if "CLARABEL" in available:
        return lambda problem: problem.solve(
            solver=cp.CLARABEL,
            max_threads=1,
            tol_gap_abs=1e-7,
            tol_gap_rel=1e-7,
            tol_feas=1e-7,
        )
    pytest.skip("CLARABEL is not installed")


""" (Diananda, 1962) """
HORN = np.array([
    [1, -1, 1, 1, -1],
    [-1, 1, -1, 1, 1],
    [1, -1, 1, -1, 1],
    [1, 1, -1, 1, -1],
    [-1, 1, 1, -1, 1],
], dtype=float)

# The same absolute and relative limits apply to all numerical SOS certificates.
CERTIFICATE_ATOL = 1e-7
CERTIFICATE_RTOL = 1e-7


def multiply(left, right):
    """Multiply sparse polynomial dictionaries by direct convolution."""
    result = defaultdict(float)
    for a, c_a in left.items():
        for b, c_b in right.items():
            result[tuple(i + j for i, j in zip(a, b))] += c_a * c_b
    return dict(result)


def target_polynomial(matrix, degree):
    """Construct the target by polynomial multiplication with no multinomials."""
    size = matrix.shape[0]
    units = tuple(map(tuple, 2 * np.eye(size, dtype=int)))
    result = defaultdict(float)
    for (i, j), coefficient in np.ndenumerate(matrix):
        result[tuple(a + b for a, b in zip(units[i], units[j]))] += coefficient
    for _ in range(degree):
        result = multiply(result, dict.fromkeys(units, 1.0))
    return result


def gram_polynomial(bases, matrices):
    """Build coefficients by multiplying each pair of Gram monomials."""
    result = defaultdict(float)
    for basis, matrix in zip(bases, matrices, strict=True):
        for (i, j), coefficient in np.ndenumerate(matrix):
            result[tuple(a + b for a, b in zip(basis[i], basis[j]))] += coefficient
    return result


def assert_certificate(result, matrix, degree, *, label=""):
    """Validate Gram PSD, coefficients, and direct values independently."""
    matrices = [gram.value for gram in result["gram_matrices"]]
    bases = result["monomial_bases"]
    min_eigenvalue = np.inf
    for gram in matrices:
        assert gram is not None and np.isfinite(gram).all()
        np.testing.assert_allclose(gram, gram.T, atol=CERTIFICATE_ATOL)
        eigenvalues = np.linalg.eigvalsh(gram)
        min_eigenvalue = min(min_eigenvalue, eigenvalues[0])
        assert eigenvalues[0] >= -(
            CERTIFICATE_ATOL + CERTIFICATE_RTOL * np.max(np.abs(eigenvalues))
        )
    target = target_polynomial(matrix, degree)
    represented = gram_polynomial(bases, matrices)
    error = max(abs(target.get(a, 0) - represented.get(a, 0))
                for a in target.keys() | represented.keys())
    if label:
        print(f"{label}: min_eigenvalue={min_eigenvalue:.4e}, residual_inf={error:.4e}")
    assert error <= CERTIFICATE_ATOL + CERTIFICATE_RTOL * max(map(abs, target.values()))
    np.testing.assert_allclose(
        result["polynomial_coefficients"].value,
        [target.get(a, 0) for a in result["coefficient_exponents"]],
        atol=CERTIFICATE_ATOL, rtol=CERTIFICATE_RTOL,
    )
    np.testing.assert_allclose(
        result["gram_coefficients"].value,
        [represented.get(a, 0) for a in result["coefficient_exponents"]],
        atol=CERTIFICATE_ATOL, rtol=CERTIFICATE_RTOL,
    )
    for point in np.random.default_rng(791).uniform(-1, 1, (8, len(matrix))):
        squared = point**2
        expected = (squared @ matrix @ squared) * squared.sum()**degree
        actual = 0.0
        for basis, gram in zip(bases, matrices, strict=True):
            monomials = np.prod(point ** np.asarray(basis), axis=1)
            actual += monomials @ gram @ monomials
        evaluation_scale = sum(abs(c) * np.prod(np.abs(point)**a) for a, c in target.items())
        assert abs(actual - expected) <= CERTIFICATE_ATOL + CERTIFICATE_RTOL * evaluation_scale


@pytest.mark.parametrize("size,degree", [(1, 3), (2, 0), (3, 1), (4, 4)])
def test_homogeneous_monomials(size, degree):
    basis = _homogeneous_monomials(size, degree)
    assert len(basis) == comb(size + degree - 1, degree)
    assert set(basis) == {
        exponents for exponents in product(range(degree + 1), repeat=size)
        if sum(exponents) == degree
    }


def test_monomial_multiplication_and_multinomial():
    assert multiply({(2, 0): 3, (1, 1): 2}, {(0, 1): 4}) == {
        (2, 1): 12, (1, 2): 8,
    }
    assert _multinomial((0, 0, 0)) == 1
    assert _multinomial((2, 1, 2)) == 30


def test_coefficient_operators():
    bases, exponents, gram_operator, matrix_operator = _coefficient_operators(3, 1)
    assert issparse(gram_operator) and issparse(matrix_operator)
    assert sum(map(len, bases)) == comb(5, 3)
    classes = [{tuple(np.array(exp) % 2) for exp in basis} for basis in bases]
    assert all(len(group) == 1 for group in classes)
    assert len(set.union(*classes)) == len(bases)
    assert sum(len(b) * (len(b) + 1) // 2 for b in bases) < comb(11, 2)
    rng = np.random.default_rng(12)
    matrix = rng.normal(size=(3, 3))
    grams = [rng.normal(size=(len(b), len(b))) for b in bases]
    expected = target_polynomial(matrix, 1)
    actual = gram_polynomial(bases, grams)
    assert set(expected) | set(actual) <= set(exponents)
    np.testing.assert_allclose(
        matrix_operator @ matrix.ravel(), [expected.get(a, 0) for a in exponents],
    )
    np.testing.assert_allclose(
        gram_operator @ np.concatenate([gram.ravel() for gram in grams]),
        [actual.get(a, 0) for a in exponents],
    )


@pytest.mark.parametrize(
    "matrix,error",
    [
        (np.ones((2, 3)), ValueError),
        (np.zeros((0, 0)), ValueError),
        (np.array([[1, 0], [1, 1]]), ValueError),
        (np.array([[np.inf]]), ValueError),
        (np.array([["a"]]), TypeError),
        (cp.Variable((2, 2)), ValueError),
        (cp.square(cp.Variable((2, 2), symmetric=True)), ValueError),
    ],
)
def test_invalid_matrix(matrix, error):
    with pytest.raises(error):
        copositivity_constraint(matrix)


@pytest.mark.parametrize("degree", [-1, 0.5, "1", True])
def test_invalid_degree(degree):
    with pytest.raises((TypeError, ValueError)):
        copositivity_constraint(np.eye(2), degree)


ANALYTICAL_CASES = [
    pytest.param(np.eye(2), True, True, id="identity"),
    pytest.param(-np.eye(2), False, False, id="negative-identity"),
    pytest.param(np.array([[1, -1], [-1, 1]]), False, True, id="rank-one-psd"),
    pytest.param(np.array([[1, -2], [-2, 1]]), False, False, id="negative-at-ones"),
    pytest.param(np.array([[0, 1], [1, 0]]), True, True, id="nonnegative-indefinite"),
]


@pytest.mark.parametrize("matrix,elementwise,copositive", ANALYTICAL_CASES)
@pytest.mark.parametrize("degree", [0, 1, 2])
def test_analytical_cases(matrix, elementwise, copositive, degree, solve_sdp):
    result, constraints = copositivity_constraint(matrix, degree=degree)
    problem = cp.Problem(cp.Minimize(0), constraints)
    assert problem.is_dcp()
    solve_sdp(problem)
    feasible = elementwise if degree == 0 else copositive
    if feasible:
        assert problem.status == cp.OPTIMAL
        if degree == 0:
            assert np.min(matrix) >= 0
        else:
            assert_certificate(result, matrix, degree)
    else:
        assert problem.status == cp.INFEASIBLE


def test_exact_horn_certificate_and_degree_uplift():
    # The DNN dual witness separates H from the PSD plus nonnegative cone.
    witness = np.eye(5) + 0.6 * (HORN < 0)
    assert np.linalg.eigvalsh(witness).min() > 0
    assert np.sum(HORN * witness) < 0

    # Each polynomial below is squared, hence gives an exact PSD certificate.
    units = tuple(map(tuple, np.eye(5, dtype=int)))
    squares = [
        {tuple(a + 2 * b for a, b in zip(u, v)): HORN[i, j]
         for j, v in enumerate(units)}
        for i, u in enumerate(units)
    ]
    squares.extend(
        {tuple(sum(terms) for terms in zip(*(units[i] for i in indices))): 2}
        for indices in combinations(range(5), 3)
        if sum(HORN[i, j] < 0 for i, j in combinations(indices, 2)) == 1
    )
    cert = defaultdict(float)
    for square in squares:
        for exponent, coefficient in multiply(square, square).items():
            cert[exponent] += coefficient
    target = target_polynomial(HORN, 1)
    assert all(cert.get(a, 0) == target.get(a, 0) for a in cert.keys() | target.keys())
    # Multiplying each square by each w_i² yields the next-degree certificate.
    lifted = multiply(cert, {tuple(2 * e for e in u): 1 for u in units})
    target = target_polynomial(HORN, 2)
    assert all(lifted.get(a, 0) == target.get(a, 0) for a in lifted.keys() | target.keys())


def check_horn(solve, degree):
    """Check Horn feasibility and validate every feasible numerical certificate."""
    result, constraints = copositivity_constraint(HORN, degree=degree)
    problem = cp.Problem(cp.Minimize(0), constraints)
    assert problem.is_dcp()
    solve(problem)
    if degree > 0:
        assert problem.status == cp.OPTIMAL
        assert_certificate(result, HORN, degree, label=f"Horn r={degree}")
    else:
        assert problem.status == cp.INFEASIBLE


@pytest.mark.parametrize("degree", [0, 1, 2])
def test_horn(degree, solve_sdp):
    check_horn(solve_sdp, degree)


def test_shared_affine_matrix_optimum(solve_sdp):
    """Validate copositivity constraints sharing an affine matrix expression."""
    x = cp.Variable()
    matrix = cp.symmetric_wrap(cp.bmat([[1, x], [x, 1]]))
    result, constraints = copositivity_constraint(matrix, degree=0)
    higher, higher_constraints = copositivity_constraint(matrix, degree=1)
    assert result["M"] is matrix and higher["M"] is matrix
    assert "gram_matrices" not in result
    assert "gram_matrices" in higher
    problem = cp.Problem(cp.Minimize(x), constraints + higher_constraints + [matrix >> 0])
    assert problem.is_dcp()
    solve_sdp(problem)
    assert problem.status == cp.OPTIMAL
    assert problem.value == pytest.approx(0, abs=CERTIFICATE_ATOL)
    assert np.min(matrix.value) >= -CERTIFICATE_ATOL
    assert np.linalg.eigvalsh(matrix.value).min() >= -CERTIFICATE_ATOL
    assert_certificate(higher, matrix.value, 1)


@pytest.mark.parametrize("degree", [0, 1, 2])
def test_degree_2_separator(degree, solve_sdp):
    """Validate a copositive matrix requiring SOS degree 2.

    (Shen, Zhong, 2026, Appendix A)
    """
    matrix = np.array([
        [   79,  1204,  -296,  -296,   304],
        [ 1204, 19204,  4804, -4796, -4796],
        [ -296,  4804,  1204,  1204, -1196],
        [ -296, -4796,  1204,  1204,  1204],
        [  304, -4796, -1196,  1204,  1204],
    ], dtype=float) / 1200

    result, constraints = copositivity_constraint(matrix, degree=degree)

    problem = cp.Problem(cp.Minimize(0), constraints)

    assert problem.is_dcp()
    solve_sdp(problem)

    if degree >= 2:
        assert problem.status == cp.OPTIMAL
        assert_certificate(result, matrix, degree, label=f"SoS degree-2 separator r={degree}")
    else:
        assert problem.status == cp.INFEASIBLE
