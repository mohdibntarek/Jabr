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
from ._errors import InvalidArgument


def has_caller_storage(value, orig):
    """Whether ``value`` owns storage an in-place update must reach.

    A writable ndarray (or an object NumPy views without copying, such as a
    CPU tensor or memoryview) is updated in place; lists, tuples and read-only
    arrays have no caller storage to update, so a new result is returned.
    """
    return (
        isinstance(orig, np.ndarray)
        and orig.flags.writeable
        and not isinstance(value, (list, tuple))
    )


def inplace_dtype_error(name, what, orig, dtype):
    dtype = np.dtype(dtype)
    have = orig.dtype if orig.dtype.isnative else f"non-native {orig.dtype}"
    return InvalidArgument(
        f"{name}: {what} has dtype {have} but the operation works in {dtype} "
        f"(promoted from the other operands, alpha/beta or dtype=); {what} is "
        "updated in place, so it cannot be converted without losing the update "
        f"or narrowing the result. Pass {what}.astype({dtype.name!r}) (or "
        "matching operand dtypes) and use the returned array"
    )


def check_inplace_dtype(value, dtype, name, what):
    """Raise unless an in-place operand with caller storage has ``dtype``."""
    orig = to_numpy(value)
    if orig is None:
        return
    if has_caller_storage(value, orig) and (
        orig.dtype != np.dtype(dtype) or not orig.dtype.isnative
    ):
        raise inplace_dtype_error(name, what, orig, dtype)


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


def _overlaps(a, b):
    b = to_numpy(b)
    return b is not None and isinstance(b, np.ndarray) and np.shares_memory(a, b)


def check_out(out, shape, dtype, name, avoid=()):
    """Validate a caller ``out=`` array and return it as an ndarray view.

    ``out`` must be a writable array of exactly ``shape`` and the result dtype
    (native byte order); libjabr writes it directly, so Jabr neither casts the
    result (NumPy's ``same_kind`` would narrow f64 into f32) nor computes in a
    temporary. An ``out`` overlapping one of ``avoid`` (the inputs) raises,
    since the C ABI forbids outputs aliasing inputs. The layout itself is
    checked by the descriptor when the call is made.
    """
    dtype = np.dtype(dtype)
    if isinstance(out, (list, tuple)):
        raise TypeError(f"{name}: out must be an array, got {type(out).__name__}")
    if getattr(out, "_jabr_structured", False):
        # to_numpy() of a structured view is a new dense copy: writing it
        # would leave the view's storage untouched.
        raise InvalidArgument(
            f"{name}: out is a {type(out).__name__} view, which has no dense "
            "storage of its values to write and Jabr never updates a hidden "
            "copy; pass a plain array"
        )
    target = to_numpy(out)
    if target is None or not isinstance(target, np.ndarray):
        raise TypeError(f"{name}: out must be an array")
    if tuple(target.shape) != tuple(shape):
        raise ValueError(f"{name}: out must have shape {tuple(shape)}")
    if not target.flags.writeable:
        raise ValueError(f"{name}: out array is read-only")
    if target.dtype != dtype or not target.dtype.isnative:
        have = target.dtype if target.dtype.isnative else f"non-native {target.dtype}"
        raise InvalidArgument(
            f"{name}: out has dtype {have} but the result has dtype {dtype}; "
            "libjabr writes out directly and Jabr never casts results (no "
            f"same_kind narrowing). Pass out=np.empty({tuple(shape)}, "
            f"dtype={dtype.name!r}) (or matching operand dtypes/dtype=) and "
            "convert explicitly afterwards if needed"
        )
    for v in avoid:
        if v is not None and _overlaps(target, v):
            raise InvalidArgument(
                f"{name}: out overlaps an input; libjabr requires outputs not to "
                "alias inputs and Jabr never copies silently. Pass a separate out "
                "array (or copy the input explicitly first)"
            )
    return target


def out_result(out, target):
    """What an ``out=`` call returns: ``out`` itself when it is an ndarray."""
    return out if isinstance(out, np.ndarray) else result_array(target)
