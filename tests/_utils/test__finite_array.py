"""Tests for the internal finite array validation function."""

import numpy as np
import pytest

from ipwa._utils import _finite_array


@pytest.mark.parametrize(
    "value",
    [
        1,
        1.5,
        -2.0,
        0,
        [1, 2, 3],
        [1.0, -2.0, 3.0],
        (1, 2, 3),
        [[1, 2], [3, 4]],
        np.zeros((2, 3, 4)),
        np.array([1, 2], dtype=np.int32),
        np.array([1, 2], dtype=np.int64),
        np.array([1, 2], dtype=np.uint64),
        np.array([1, 2], dtype=np.float16),
        np.array([1, 2], dtype=np.float32),
        np.array([1, 2], dtype=np.float64),
    ],
)
def test_finite_array_valid_input(value):
    """Check conversion of valid real numeric inputs."""
    result = _finite_array(value, "x")

    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float64
    assert result.shape == np.shape(value)
    assert np.all(np.isfinite(result))

    np.testing.assert_array_equal(
        result, np.asarray(value, dtype=np.float64)
    )


@pytest.mark.parametrize(
    "value",
    [
        [],
        (),
        np.empty(0),
        np.empty((0, 3)),
        np.empty((3, 0)),
        np.empty((2, 0, 3)),
    ],
)
def test_finite_array_empty_input(value):
    """Check support for empty arrays."""
    result = _finite_array(value, "x")

    assert result.dtype == np.float64
    assert result.shape == np.shape(value)
    assert result.size == 0


@pytest.mark.parametrize(
    "value",
    [
        1,
        1.5,
        np.int64(2),
        np.float32(3.5),
        np.array(4.0),
    ],
)
def test_finite_array_scalar_input(value):
    """Check that scalar inputs produce zero-dimensional arrays."""
    result = _finite_array(value, "x")

    assert isinstance(result, np.ndarray)
    assert result.ndim == 0
    assert result.shape == ()
    assert result.dtype == np.float64
    assert result.item() == float(value)


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        np.bool_(True),
        [True, False],
        1 + 2j,
        1 + 0j,
        [1 + 2j, 3 + 4j],
        "1.0",
        ["1", "2"],
        b"123",
        None,
        {"a": 1},
        np.array([1, 2], dtype=object),
        np.array([], dtype=bool),
        np.array([], dtype=complex),
        np.array(["2025-01-01"], dtype="datetime64[D]"),
        np.array([1], dtype="timedelta64[D]"),
    ],
)
def test_finite_array_invalid_type(value):
    """Check rejection of unsupported data types."""
    with pytest.raises(TypeError, match="^x must be a real numeric array$"):
        _finite_array(value, "x")


@pytest.mark.parametrize(
    "value",
    [
        np.nan,
        np.inf,
        -np.inf,
        [1.0, np.nan],
        [1.0, np.inf],
        [1.0, -np.inf],
        [[1.0, 2.0], [3.0, np.nan]],
        np.array([np.nan], dtype=np.float32),
        np.array([np.inf], dtype=np.float64),
    ],
)
def test_finite_array_nonfinite_input(value):
    """Check rejection of NaN and infinite values."""
    with pytest.raises(ValueError, match="^x must contain only finite values$"):
        _finite_array(value, "x")


@pytest.mark.parametrize("name", ["x", "C", "D", "e"])
def test_finite_array_type_error_message(name):
    """Check that type errors identify the input parameter."""
    with pytest.raises(TypeError, match=rf"^{name} must be a real numeric array$"):
        _finite_array("invalid", name)


@pytest.mark.parametrize("name", ["x", "C", "D", "e"])
def test_finite_array_value_error_message(name):
    """Check that value errors identify the input parameter."""
    with pytest.raises(ValueError, match=rf"^{name} must contain only finite values$"):
        _finite_array(np.nan, name)


def test_finite_array_preserves_input():
    """Check that validation does not modify the original input."""
    value = np.array([1, -2, 3], dtype=np.int32)
    original = value.copy()

    _finite_array(value, "x")

    np.testing.assert_array_equal(value, original)
    assert value.dtype == original.dtype


def test_finite_array_float64_limits():
    """Check support for extreme finite float64 values."""
    limits = np.finfo(np.float64)

    value = np.array([
        limits.max,
        -limits.max,
        limits.tiny,
        -limits.tiny,
        0.0,
    ])

    result = _finite_array(value, "x")

    np.testing.assert_array_equal(result, value)


@pytest.mark.skipif(
    np.finfo(np.longdouble).max <= np.finfo(np.float64).max,
    reason="longdouble has no extended exponent range",
)
def test_finite_array_conversion_overflow():
    """Check rejection of values overflowing during conversion."""
    value = np.array(
        [np.finfo(np.longdouble).max],
        dtype=np.longdouble,
    )

    assert np.all(np.isfinite(value))

    with np.errstate(over="ignore"):
        with pytest.raises(ValueError, match="^x must contain only finite values$"):
            _finite_array(value, "x")