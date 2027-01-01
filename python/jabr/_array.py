"""NumPy-facing array helpers and the ``jabr.ndarray`` subclass.

All Jabr operations accept NumPy arrays (and array-like objects from common
linear algebra libraries) and return row-major (C-contiguous) arrays by
default.  ``jabr.array``/``jabr.asarray`` return a thin ``numpy.ndarray``
subclass whose ``@`` operator dispatches to Jabr's Zig kernels.
"""

from __future__ import annotations

import numpy as np

from ._lib import (
    _DTYPE_TO_TAG,
    SUPPORTED_DTYPES,
    normalize_dtype,
    promote_dtype,
    promote_complex_scalar,
)


class ndarray(np.ndarray):
    """A NumPy ndarray whose ``@`` uses Jabr's Zig kernels.

    It is a real ``numpy.ndarray`` subclass, so it interoperates directly with
    NumPy, SciPy and other libraries (``torch.from_numpy``, ``np.asarray``,
    ``scipy.linalg``, ...).
    """

    __array_priority__ = 20

    def __new__(
        cls, shape, dtype=float, buffer=None, offset=0, strides=None, order=None
    ):
        return np.ndarray.__new__(
            cls,
            shape,
            dtype=dtype,
            buffer=buffer,
            offset=offset,
            strides=strides,
            order=order,
        )

    def __matmul__(self, other):
        from .linalg import matmul

        return matmul(self, other)

    def __rmatmul__(self, other):
        from .linalg import matmul

        return matmul(other, self)

    @property
    def H(self):
        """Conjugate transpose (Hermitian adjoint), as a row-major Jabr array."""
        # np.asarray(order="C") keeps 0-D arrays 0-D (ascontiguousarray
        # would promote them to shape (1,)).
        result = np.asarray(np.conjugate(self.T), order="C")
        return result.view(ndarray)

    def to_numpy(self, copy=False):
        """Return a plain ``numpy.ndarray`` (shares memory unless copy=True)."""
        arr = self.view(np.ndarray)
        if copy or not arr.flags.c_contiguous:
            return np.array(arr, copy=True, order="C")
        return arr

    def __repr__(self):
        return np.asarray(self).__repr__()


def _from_numpy(arr):
    """View a NumPy array as a :class:`ndarray` without copying."""
    if isinstance(arr, ndarray):
        return arr
    if isinstance(arr, np.ndarray):
        return arr.view(ndarray)
    return np.asarray(arr).view(ndarray)


def to_numpy(x):
    """Convert an array-like input to a plain NumPy ndarray.

    * NumPy arrays are returned as-is (zero copy).
    * CPU PyTorch tensors are viewed through ``Tensor.numpy()`` (zero copy;
      ``requires_grad`` tensors are detached, which shares storage). CUDA
      tensors and lazy conjugation/negation views would need a copy, so they
      raise :class:`InvalidArgument` naming the explicit conversion.
    * SciPy sparse matrices/arrays are densified with ``toarray()``.
    * CuPy (device) arrays raise: call ``.get()`` explicitly.
    * Everything else goes through ``numpy.asarray`` (JAX arrays, Python
      lists, memoryviews, ``array.array``, ...).
    """
    if isinstance(x, np.matrix):
        return np.asarray(x)
    if isinstance(x, np.ndarray):
        return x
    if x is None:
        return None
    if getattr(x, "_jabr_structured", False):
        return x.to_numpy()
    mod = type(x).__module__ or ""
    top = mod.split(".", 1)[0]
    if top == "torch":
        from ._errors import InvalidArgument

        device = getattr(x, "device", None)
        if device is not None and getattr(device, "type", "cpu") != "cpu":
            raise InvalidArgument(
                f"torch tensor lives on {device}; libjabr reads host memory and "
                "Jabr never copies silently (an in-place update would be lost). "
                "Move it explicitly with t.cpu() (and copy results back with "
                "t.copy_(...))"
            )
        if hasattr(x, "is_conj") and x.is_conj():
            raise InvalidArgument(
                "torch tensor is a lazy conjugate view; materializing it needs a "
                "copy (an in-place update would be lost) and Jabr never copies "
                "silently. Call t.resolve_conj() explicitly"
            )
        if hasattr(x, "is_neg") and x.is_neg():
            raise InvalidArgument(
                "torch tensor is a lazy negation view; materializing it needs a "
                "copy (an in-place update would be lost) and Jabr never copies "
                "silently. Call t.resolve_neg() explicitly"
            )
        return x.detach().numpy()
    if top == "cupy" and hasattr(x, "get"):
        from ._errors import InvalidArgument

        raise InvalidArgument(
            "CuPy arrays live in device memory; libjabr reads host memory and "
            "Jabr never copies silently. Copy explicitly with x.get()"
        )
    if mod.startswith("scipy.sparse") and hasattr(x, "toarray"):
        return np.asarray(x.toarray())
    if hasattr(x, "toarray") and not isinstance(x, np.ndarray):
        return np.asarray(x.toarray())
    return np.asarray(x)


def _native(arr):
    """Return ``arr`` if it has native byte order, else raise (never copies)."""
    if arr.dtype.isnative:
        return arr
    from ._errors import InvalidArgument

    raise InvalidArgument(
        f"operand has non-native byte order ({arr.dtype.str}); libjabr reads "
        "native-endian memory and Jabr never copies silently. Convert "
        "explicitly with x.astype(x.dtype.newbyteorder('='))"
    )


def _check_cast(arr, dt):
    """Refuse a complex -> real conversion: it would drop the imaginary parts
    (NumPy only warns), and Jabr never narrows silently."""
    if dt is not None and arr.dtype.kind == "c" and np.dtype(dt).kind != "c":
        raise TypeError(
            f"cannot convert complex values to real dtype {np.dtype(dt).name}: the "
            "imaginary parts would be discarded; pass a complex dtype, or take "
            "x.real explicitly"
        )


def _as_working(x, dtype=None):
    """Convert input to an ndarray of ``dtype`` (if given); non-native byte
    order raises instead of being converted."""
    arr = to_numpy(x)
    if arr is None:
        raise TypeError("expected an array-like value, got None")
    arr = _native(arr)
    if dtype is not None:
        dt = normalize_dtype(dtype)
        if arr.dtype != dt:
            _check_cast(arr, dt)
            arr = np.asarray(arr, dtype=dt)
    return arr


_ORDERS = ("C", "F", "A", "K", "c", "f", "a", "k")


def asarray(obj, dtype=None, order=None, copy=None):
    """Convert to a :class:`jabr.ndarray` (a ``numpy.ndarray`` subclass).

    Mirrors ``numpy.asarray`` (including the ``copy`` keyword in NumPy 2):
    ``copy=True`` always copies, ``copy=False`` raises if a copy would be
    needed, and ``copy=None`` copies only when required.  Torch CPU tensors,
    SciPy sparse matrices and other array-like inputs are accepted.
    """
    if order is not None and order not in _ORDERS:
        raise ValueError(f"unsupported order {order!r}; use 'C', 'F', 'A' or 'K'")
    if copy is False and isinstance(obj, (list, tuple)):
        raise ValueError("asarray(copy=False): a copy is required for list/tuple input")
    if copy is False and (
        getattr(obj, "_jabr_structured", False)
        or (type(obj).__module__ or "").split(".", 1)[0] == "scipy"
    ):
        # Structured views and SciPy sparse matrices are materialized into a
        # new dense array, which copy=False forbids.
        raise ValueError(
            f"asarray(copy=False): a copy is required to densify {type(obj).__name__}"
        )
    arr = to_numpy(obj)
    if arr is None:
        raise TypeError("asarray() does not accept None")
    if dtype is not None:
        dt = normalize_dtype(dtype)
        _check_cast(arr, dt)
    else:
        dt = None
    if copy is True:
        arr = np.array(arr, dtype=dt, order=order or "K", copy=True)
    elif copy is False:
        new = np.asarray(arr, dtype=dt)
        if new is not arr:
            # A dtype conversion is a copy even though numpy does not say so.
            raise ValueError("asarray(copy=False): a copy is required")
        arr = new
        if order is not None:
            if order in ("C", "c") and not arr.flags.c_contiguous:
                raise ValueError("asarray(copy=False): a copy is required")
            if order in ("F", "f") and not arr.flags.f_contiguous:
                raise ValueError("asarray(copy=False): a copy is required")
    else:
        # np.asarray(order=...) keeps 0-D arrays 0-D, unlike
        # np.ascontiguousarray/np.asfortranarray.
        arr = np.asarray(arr, dtype=dt, order=order.upper() if order else None)
    if not arr.dtype.isnative:
        if copy is False:
            raise ValueError(
                "asarray(copy=False): a copy is required to convert non-native "
                "byte order"
            )
        arr = arr.astype(arr.dtype.newbyteorder("="))
    return _from_numpy(arr)


def array(obj, dtype=None, copy=True, order="K"):
    """Create a :class:`jabr.ndarray` (NumPy ``array`` syntax)."""
    if order not in _ORDERS:
        raise ValueError(f"unsupported order {order!r}; use 'C', 'F', 'A' or 'K'")
    arr = to_numpy(obj)
    if arr is None:
        raise TypeError("array() does not accept None")
    if dtype is not None:
        dt = normalize_dtype(dtype)
        _check_cast(arr, dt)
    else:
        dt = None
    out = np.array(arr, dtype=dt, copy=copy, order=order)
    if not out.dtype.isnative:
        out = out.astype(out.dtype.newbyteorder("="))
    return _from_numpy(out)


def result_array(arr):
    """Wrap a newly created NumPy array as a :class:`ndarray` view."""
    return _from_numpy(np.asarray(arr))


def check_dtype(arr, dtype):
    """Validate that an internal numpy array has the expected dtype."""
    if arr.dtype != dtype:
        raise TypeError(f"internal error: expected dtype {dtype}, got {arr.dtype}")


def prepare_operands(*operands, dtype=None, complex_scalars=()):
    """Convert arrays and choose a common dtype for a Jabr operation.

    Returns ``(dtype, converted_arrays)``.  All returned arrays are native
    byte order arrays of ``dtype``; no copy is made when already matching.
    """
    arrs = [_as_working(x) for x in operands]
    dt = promote_dtype(arrs, dtype=dtype)
    for value in complex_scalars:
        dt = promote_complex_scalar(dt, value)
    out = []
    for arr in arrs:
        if arr.dtype != dt or not arr.dtype.isnative:
            _check_cast(arr, dt)
            arr = np.asarray(arr, dtype=dt)
        out.append(arr)
    return dt, out
