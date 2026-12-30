"""Small shared parsing and shape helpers."""

from __future__ import annotations

import numpy as np

from ._lib import (
    OP_C,
    OP_J,
    OP_N,
    OP_T,
    COL_MAJOR,
    ROW_MAJOR,
    normalize_dtype,
)
from ._array import asarray, result_array, to_numpy


def parse_uplo(value):
    if isinstance(value, bool):
        return "U" if value else "L"
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("u", "upper", "up"):
            return "U"
        if v in ("l", "lower", "lo"):
            return "L"
    raise ValueError(f"uplo must be 'U'/'upper' or 'L'/'lower', got {value!r}")


def parse_op(value):
    """Parse a BLAS operation flag into JABR_OP_N/T/J/C."""
    if value is None:
        return OP_N
    if isinstance(value, (int, np.integer)):
        value = int(value)
        if value in (OP_N, OP_T, OP_J, OP_C):
            return value
        raise ValueError(f"invalid operation flag {value}")
    if isinstance(value, str):
        v = value.strip().upper()
        if v in ("N", "NO", "NONE", "IDENTITY"):
            return OP_N
        if v in ("T", "TRANSPOSE"):
            return OP_T
        if v in ("J", "CONJ", "CONJUGATE"):
            return OP_J
        if v in ("C", "H", "HERMITIAN", "CONJTRANSPOSE", "ADJOINT"):
            return OP_C
    raise ValueError(f"trans must be one of 'N', 'T', 'C', 'J', got {value!r}")


def parse_diag(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("n", "nonunit", "non-unit", "general"):
            return False
        if v in ("u", "unit", "unitdiagonal", "unit-diagonal"):
            return True
    raise ValueError(f"diag must be 'N'/'nonunit' or 'U'/'unit', got {value!r}")


def parse_side(value):
    if isinstance(value, bool):
        return "L" if value else "R"
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("l", "left"):
            return "L"
        if v in ("r", "right"):
            return "R"
    raise ValueError(f"side must be 'L'/'left' or 'R'/'right', got {value!r}")


def op_shape(shape, op):
    if op in (OP_N, OP_J):
        return shape
    return (shape[1], shape[0])


def op_transpose_apply(arr, op):
    """Not a copy-free kernel: used only for small Python-side setup."""
    if op in (OP_N, OP_J):
        return np.conjugate(arr) if op == OP_J else arr
    if op == OP_T:
        return arr.T
    return np.conjugate(arr.T)


def asym(row, col, value, dtype):
    return np.asarray(value, dtype=dtype)[()]


def make_c_order(arr):
    return result_array(np.ascontiguousarray(arr))


def _normalize_rhs(b, dtype, expected_rows):
    """Convert a vector/matrix RHS to a row-major 2-D working array.

    Returns ``(work, is_vector, result_dtype)``.
    """
    dt = normalize_dtype(dtype)
    arr = to_numpy(b)
    if arr is None:
        raise TypeError("right-hand side cannot be None")
    if arr.ndim == 1:
        if arr.shape[0] != expected_rows:
            raise ValueError(
                f"right-hand side has length {arr.shape[0]}, expected {expected_rows}"
            )
        work = np.empty((expected_rows, 1), dtype=dt, order="C")
        np.copyto(work[:, 0], arr)
        return work, True, dt
    if arr.ndim == 2:
        if arr.shape[0] != expected_rows:
            raise ValueError(
                f"right-hand side has {arr.shape[0]} rows, expected {expected_rows}"
            )
        work = np.empty((expected_rows, arr.shape[1]), dtype=dt, order="C")
        np.copyto(work, arr)
        return work, False, dt
    raise ValueError("right-hand side must be a vector or a 2-D matrix")


def _extract_result(work, rows, is_vector):
    out = np.ascontiguousarray(work[:rows, :])
    if is_vector:
        return result_array(np.ascontiguousarray(out[:, 0]))
    return result_array(out)


def _copy_back_rhs(original, work, rows):
    """Write a solved working array back into a user-owned RHS array."""
    dest = to_numpy(original)
    if dest is None or not isinstance(dest, np.ndarray):
        raise TypeError("right-hand side must be a NumPy-compatible array")
    if not dest.flags.writeable:
        raise ValueError("in-place solve requires a writable right-hand side")
    if dest.ndim == 1:
        if work.shape[0] < rows:
            raise ValueError("internal dimension error")
        if rows != dest.shape[0]:
            # QR's ldiv leaves rows below the leading solution untouched.
            pass
        np.copyto(dest[:rows], work[:rows, 0])
    elif dest.ndim == 2:
        np.copyto(dest[:rows, :], work[:rows, :])
    else:
        raise ValueError("right-hand side must be a vector or a 2-D matrix")
    return original
