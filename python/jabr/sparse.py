"""Sparse CSC input handling for the sparse direct factorizations.

The C ABI consumes 0-based compressed sparse columns with strictly ascending
row indices inside every column (canonical form).  :class:`SparseCSC` wraps
NumPy arrays of the exact ABI types without copying them; anything that would
need a copy or a reorder is an error naming the explicit conversion
(:func:`canonicalize_csc` or :func:`as_sparse_csc`).
"""

from __future__ import annotations

import numpy as np

from ._array import to_numpy
from ._errors import DimensionMismatch, InvalidArgument
from ._lib import promote_dtype

_INDEX_DTYPES = (np.dtype(np.intp), np.dtype(np.uintp))
_CANON_HINT = (
    "convert it with jabr.canonicalize_csc(...) (sorts rows and sums duplicates "
    "into new arrays)"
)


def _check_shape(shape):
    if isinstance(shape, (int, np.integer)) and not isinstance(shape, bool):
        n = int(shape)
        if n < 0:
            raise ValueError("shape dimensions must be non-negative")
        return n, n
    if isinstance(shape, (tuple, list)) and len(shape) == 2:
        rows, cols = shape
        if any(
            isinstance(v, bool) or not isinstance(v, (int, np.integer))
            for v in (rows, cols)
        ):
            raise TypeError("shape dimensions must be integers")
        rows, cols = int(rows), int(cols)
        if rows < 0 or cols < 0:
            raise ValueError("shape dimensions must be non-negative")
        return rows, cols
    raise TypeError("shape must be an (rows, cols) pair or a square dimension")


def _check_csc(data, indices, indptr, rows, cols, where, canonical=True):
    """Validate 1-D CSC arrays (structure and, optionally, canonical order)."""
    if data.ndim != 1 or indices.ndim != 1 or indptr.ndim != 1:
        raise ValueError(f"{where}: CSC arrays must be 1-D")
    if indptr.size != cols + 1:
        raise DimensionMismatch(
            f"{where}: colptr must have ncol + 1 = {cols + 1} entries, got {indptr.size}"
        )
    if indices.size != data.size:
        raise DimensionMismatch(
            f"{where}: rowval and values must have the same length "
            f"({indices.size} != {data.size})"
        )
    ptr = indptr.astype(np.int64, copy=False)
    row = indices.astype(np.int64, copy=False)
    if int(ptr[0]) != 0:
        raise InvalidArgument(f"{where}: colptr must start at 0 (0-based indices)")
    if np.any(ptr[1:] < ptr[:-1]):
        raise InvalidArgument(f"{where}: colptr must be non-decreasing")
    if int(ptr[-1]) != row.size:
        raise InvalidArgument(
            f"{where}: colptr must end at nnz={row.size}, got {int(ptr[-1])}"
        )
    if row.size and (np.any(row < 0) or np.any(row >= rows)):
        raise InvalidArgument(
            f"{where}: row indices must lie in [0, {rows}), got range "
            f"[{int(row.min())}, {int(row.max())}]"
        )
    if canonical and row.size > 1:
        # Within a column rows must strictly increase; column starts are free.
        step_ok = row[1:] > row[:-1]
        starts = ptr[1:-1]
        starts = starts[(starts > 0) & (starts < row.size)]
        step_ok[starts - 1] = True
        if not np.all(step_ok):
            p = int(np.flatnonzero(~step_ok)[0]) + 1
            j = int(np.searchsorted(ptr, p, side="right")) - 1
            raise InvalidArgument(
                f"{where}: row indices in column {j} are not strictly ascending "
                f"(unsorted or duplicate); {_CANON_HINT}"
            )


def _exact_array(x, what, where, kinds):
    """Return ``x`` itself when it is a contiguous 1-D ndarray of an ABI type."""
    if not isinstance(x, np.ndarray):
        raise TypeError(
            f"{where}: {what} must be a NumPy array (got {type(x).__name__}); "
            f"convert explicitly, e.g. np.asarray({what}, dtype="
            f"{'np.intp' if kinds == 'index' else 'np.float64'}), or use "
            "jabr.canonicalize_csc(...)"
        )
    if kinds == "index":
        if x.dtype not in _INDEX_DTYPES:
            raise TypeError(
                f"{where}: {what} must have dtype intp (C size_t), got {x.dtype}; "
                f"convert explicitly with np.asarray({what}, dtype=np.intp) or use "
                "jabr.canonicalize_csc(...)"
            )
    elif x.dtype.kind not in "fc" or not x.dtype.isnative:
        raise TypeError(
            f"{where}: {what} must be a native-endian float or complex array, got "
            f"{x.dtype}; convert explicitly with {what}.astype(np.float64)"
        )
    if x.ndim != 1 or not x.flags.c_contiguous:
        raise ValueError(
            f"{where}: {what} must be a contiguous 1-D array; pass "
            f"np.ascontiguousarray({what}) explicitly"
        )
    return x


def canonicalize_csc(data, indices=None, indptr=None, shape=None):
    """Return a canonical :class:`SparseCSC` built from any CSC input.

    Accepts ``(data, indices, indptr, shape)`` array-likes, a SciPy sparse
    matrix/array or a :class:`SparseCSC`.  Each column's row indices are sorted
    (values permuted along) and duplicate row indices are summed, like SciPy's
    ``sum_duplicates``; indices are converted to ``intp``.  The inputs are never
    modified; the result owns new arrays.
    """
    if indices is None and indptr is None and shape is None:
        a = data
        if isinstance(a, SparseCSC):
            data, indices, indptr, shape = a.data, a.indices, a.indptr, a.shape
        elif _is_scipy_sparse(a):
            csc = a.tocsc()
            data, indices, indptr, shape = csc.data, csc.indices, csc.indptr, csc.shape
        else:
            raise TypeError(
                "canonicalize_csc expects (data, indices, indptr, shape), a SciPy "
                "sparse matrix/array or a jabr.SparseCSC"
            )
    rows, cols = _check_shape(shape)
    data = np.asarray(data)
    if data.dtype.kind not in "biufc":
        raise TypeError(f"unsupported sparse value dtype {data.dtype!r}")
    # An empty list/tuple carries no dtype (NumPy would make it float64):
    # read it as an empty index array.
    indices, indptr = (
        np.empty(0, dtype=np.intp)
        if isinstance(x, (list, tuple)) and len(x) == 0
        else np.asarray(x)
        for x in (indices, indptr)
    )
    for x, what in ((indices, "indices"), (indptr, "indptr")):
        if not np.issubdtype(x.dtype, np.integer):
            raise TypeError(f"canonicalize_csc: {what} must have an integer dtype")
    _check_csc(data, indices, indptr, rows, cols, "canonicalize_csc", canonical=False)
    ptr = indptr.astype(np.intp)
    row = indices.astype(np.intp)
    col = np.repeat(np.arange(cols, dtype=np.intp), np.diff(ptr))
    order = np.lexsort((row, col))
    row, col, val = row[order], col[order], data[order]
    if val.dtype.kind in "biu":
        # Sum in float64: np.add.reduceat would OR booleans and could overflow
        # narrow integers.
        val = val.astype(np.float64)
    if row.size:
        keep = np.ones(row.size, dtype=bool)
        keep[1:] = (row[1:] != row[:-1]) | (col[1:] != col[:-1])
        starts = np.flatnonzero(keep)
        val = np.add.reduceat(val, starts)
        row, col = row[starts], col[starts]
    new_ptr = np.zeros(cols + 1, dtype=np.intp)
    np.cumsum(np.bincount(col, minlength=cols), out=new_ptr[1:])
    val = np.ascontiguousarray(val)
    if not val.dtype.isnative:
        val = val.astype(val.dtype.newbyteorder("="))
    return SparseCSC(val, np.ascontiguousarray(row), new_ptr, (rows, cols))


class SparseCSC:
    """Lightweight 0-based compressed sparse column matrix.

    Parameters
    ----------
    data : array-like
        One-dimensional array of nonzero values.
    indices : array-like
        One-dimensional integer array of 0-based row indices.
    indptr : array-like
        One-dimensional integer array of 0-based column pointers with
        ``ncol + 1`` entries.
    shape : (int, int) or int
        Matrix shape; an integer creates a square matrix.

    The arrays are wrapped without copying, so they must be contiguous 1-D
    NumPy arrays of the ABI types (``intp`` indices, float or complex values)
    and must stay unmodified while the matrix is used; other inputs raise
    :class:`TypeError` naming the explicit conversion.  Row indices must be
    strictly ascending within each column: unsorted or duplicate rows raise
    :class:`jabr.InvalidArgument`; convert such input with
    :func:`jabr.canonicalize_csc`.  ``values``,
    ``rowval`` and ``colptr`` are aliases for ``data``, ``indices`` and
    ``indptr`` respectively.
    """

    def __init__(
        self,
        data=None,
        indices=None,
        indptr=None,
        shape=None,
        *,
        values=None,
        rowval=None,
        colptr=None,
        rows=None,
        cols=None,
        nrow=None,
        ncol=None,
    ):
        if (
            isinstance(data, (tuple, list))
            and len(data) == 3
            and indptr is None
            and (
                indices is None
                or (
                    shape is None
                    and isinstance(indices, (int, np.integer, tuple, list))
                )
            )
        ):
            if indices is not None:
                shape = indices
            data, indices, indptr = data
        if data is None:
            data = values
        if indices is None:
            indices = rowval
        if indptr is None:
            indptr = colptr
        if data is None or indices is None or indptr is None:
            raise TypeError("SparseCSC requires values, rowval and colptr")
        if shape is None:
            if nrow is not None:
                rows = nrow
            if ncol is not None:
                cols = ncol
            if rows is None or cols is None:
                raise TypeError("SparseCSC requires shape or rows/cols")
            rows, cols = _check_shape((rows, cols))
        else:
            rows, cols = _check_shape(shape)
        data = _exact_array(data, "data", "SparseCSC", "value")
        row = _exact_array(indices, "indices", "SparseCSC", "index")
        ptr = _exact_array(indptr, "indptr", "SparseCSC", "index")
        _check_csc(data, row, ptr, rows, cols, "SparseCSC")
        self.data = data
        self.indices = row
        self.indptr = ptr
        self.rows = rows
        self.cols = cols
        self.shape = (rows, cols)

    @property
    def values(self):
        return self.data

    @property
    def rowval(self):
        return self.indices

    @property
    def colptr(self):
        return self.indptr

    @property
    def nnz(self):
        return int(self.data.size)

    @property
    def dtype(self):
        return self.data.dtype

    def toarray(self):
        """Convert to a dense NumPy array."""
        out = np.zeros(self.shape, dtype=self.data.dtype)
        for j in range(self.cols):
            start = int(self.indptr[j])
            end = int(self.indptr[j + 1])
            if end > start:
                out[self.indices[start:end], j] = self.data[start:end]
        return out

    def __repr__(self):
        return f"SparseCSC(shape={self.shape}, nnz={self.nnz}, dtype={self.dtype.name})"


def _is_scipy_sparse(a):
    mod = type(a).__module__ or ""
    if mod.startswith("scipy.sparse"):
        return True
    return (
        hasattr(a, "tocsc")
        and hasattr(a, "format")
        and hasattr(a, "shape")
        and hasattr(a, "dtype")
    )


def _dense_to_csc(arr):
    rows, cols = int(arr.shape[0]), int(arr.shape[1])
    nz_rows, nz_cols = np.nonzero(arr)
    if nz_rows.size == 0:
        return (
            np.empty(0, dtype=arr.dtype),
            np.empty(0, dtype=np.intp),
            np.zeros(cols + 1, dtype=np.intp),
        )
    order = np.lexsort((nz_rows, nz_cols))
    row = nz_rows[order].astype(np.intp, copy=False)
    col = nz_cols[order]
    values = arr[row, col]
    counts = np.bincount(col, minlength=cols)
    ptr = np.empty(cols + 1, dtype=np.intp)
    ptr[0] = 0
    np.cumsum(counts, out=ptr[1:])
    return values, row, ptr


def _prepare_sparse(a, dtype=None):
    """Return a validated :class:`SparseCSC` for a factorization, zero-copy.

    Accepts a :class:`SparseCSC` or a canonical SciPy CSC matrix/array whose
    arrays already have the ABI types.  Anything that would need a copy (dense
    arrays, CSR/COO, 32-bit indices) or a reorder raises, naming
    :func:`as_sparse_csc` / :func:`canonicalize_csc`.  An explicit ``dtype``
    different from the values' dtype converts the values (requested copy).
    """
    if isinstance(a, SparseCSC):
        where = "sparse factorization"
        data = _exact_array(a.data, "data", where, "value")
        row = _exact_array(a.indices, "indices", where, "index")
        ptr = _exact_array(a.indptr, "indptr", where, "index")
        rows, cols = a.rows, a.cols
    elif _is_scipy_sparse(a):
        fmt = getattr(a, "format", None)
        where = f"sparse factorization of a SciPy {fmt} matrix"
        if fmt != "csc":
            raise TypeError(
                f"{where}: only CSC is passed without a copy; convert explicitly with "
                "jabr.as_sparse_csc(A) (or A.tocsc())"
            )
        if a.indices.dtype not in _INDEX_DTYPES or a.indptr.dtype not in _INDEX_DTYPES:
            raise TypeError(
                f"{where}: index arrays have dtype {a.indices.dtype}, not intp "
                "(C size_t); convert explicitly with jabr.as_sparse_csc(A)"
            )
        rows, cols = int(a.shape[0]), int(a.shape[1])
        data = _exact_array(a.data, "data", where, "value")
        row = _exact_array(a.indices, "indices", where, "index")
        ptr = _exact_array(a.indptr, "indptr", where, "index")
        try:
            _check_csc(data, row, ptr, rows, cols, where)
        except InvalidArgument as err:
            raise InvalidArgument(
                f"{err} (or call A.sum_duplicates() / A.sort_indices())"
            ) from None
    else:
        raise TypeError(
            "sparse factorizations take a jabr.SparseCSC or a SciPy CSC matrix "
            f"with intp indices (got {type(a).__name__}); convert explicitly with "
            "jabr.as_sparse_csc(A)"
        )
    _check_csc(data, row, ptr, rows, cols, "sparse factorization")
    dt = promote_dtype([data], dtype=dtype)
    if data.dtype.kind == "c" and dt.kind != "c":
        raise TypeError(f"cannot convert complex sparse values to real dtype {dt.name}")
    if dt != data.dtype:
        if dtype is None:
            raise TypeError(
                f"sparse values of dtype {data.dtype} are not supported by libjabr "
                "as is; pass dtype=... to convert them explicitly"
            )
        data = data.astype(dt)
    obj = SparseCSC.__new__(SparseCSC)
    obj.data = data
    obj.indices = row
    obj.indptr = ptr
    obj.rows = int(rows)
    obj.cols = int(cols)
    obj.shape = (obj.rows, obj.cols)
    return obj


def as_sparse_csc(a, dtype=None):
    """Explicitly convert sparse or dense input to a new :class:`SparseCSC`.

    Dense arrays keep their nonzeros; SciPy matrices/arrays of any format are
    converted with ``tocsc()`` and ``intp`` indices (a copy).  Non-canonical
    SciPy input (unsorted or duplicate rows) is rejected: use
    :func:`canonicalize_csc`.  ``dtype`` converts the values.
    """
    if isinstance(a, SparseCSC):
        rows, cols = a.shape
        data, row, ptr = a.data, a.indices, a.indptr
    elif _is_scipy_sparse(a):
        csc = a.tocsc()
        rows, cols = int(csc.shape[0]), int(csc.shape[1])
        data, row, ptr = csc.data, csc.indices, csc.indptr
    else:
        arr = to_numpy(a)
        if not isinstance(arr, np.ndarray) or arr.ndim != 2:
            raise TypeError(
                "as_sparse_csc expects a SciPy sparse matrix/array, a jabr.SparseCSC "
                "or a 2-D dense array"
            )
        if arr.dtype.kind not in "biufc":
            raise TypeError(f"unsupported sparse value dtype {arr.dtype!r}")
        rows, cols = int(arr.shape[0]), int(arr.shape[1])
        data, row, ptr = _dense_to_csc(arr)
    data = np.asarray(data)
    _check_csc(data, np.asarray(row), np.asarray(ptr), rows, cols, "as_sparse_csc")
    dt = promote_dtype([data], dtype=dtype)
    if data.dtype.kind == "c" and dt.kind != "c":
        raise TypeError(f"cannot convert complex sparse values to real dtype {dt.name}")
    return SparseCSC(
        np.array(data, dtype=dt.newbyteorder("=") if not dt.isnative else dt),
        np.array(row, dtype=np.intp),
        np.array(ptr, dtype=np.intp),
        (rows, cols),
    )
