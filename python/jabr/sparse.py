"""Sparse CSC input handling for the sparse direct factorizations.

The C ABI consumes 0-based compressed sparse columns with strictly sorted
row indices inside every column.  This module defines a small dependency-free
:class:`SparseCSC` container and normalizes SciPy sparse matrices/arrays,
dense array-likes and built-in CSC inputs into that canonical form.
"""

from __future__ import annotations

import numpy as np

from ._array import to_numpy
from ._errors import InvalidArgument
from ._lib import promote_dtype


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


def _canonicalize_csc(data, indices, indptr, rows, cols):
    """Validate CSC structure and sort/coalesce columns into canonical form."""
    data = np.asarray(data)
    indices = np.asarray(indices)
    indptr = np.asarray(indptr)
    if data.ndim != 1:
        raise ValueError("CSC values must be a 1-D array")
    if indices.ndim != 1:
        raise ValueError("CSC row indices must be a 1-D array")
    if indptr.ndim != 1:
        raise ValueError("CSC column pointers must be a 1-D array")
    if not np.issubdtype(indices.dtype, np.integer):
        raise TypeError("CSC row indices must have an integer dtype")
    if not np.issubdtype(indptr.dtype, np.integer):
        raise TypeError("CSC column pointers must have an integer dtype")
    if indptr.size != cols + 1:
        raise ValueError(
            f"CSC colptr must have ncol + 1 = {cols + 1} entries, got {indptr.size}"
        )
    if indices.size != data.size:
        raise ValueError(
            f"CSC rowval and values must have the same length "
            f"({indices.size} != {data.size})"
        )
    row = np.asarray(indices, dtype=np.int64).ravel()
    ptr = np.asarray(indptr, dtype=np.int64).ravel()
    if int(ptr[0]) != 0:
        raise InvalidArgument(
            "CSC colptr must start at 0 (0-based indices are required)"
        )
    if np.any(ptr[1:] < ptr[:-1]):
        raise InvalidArgument("CSC colptr must be non-decreasing")
    if int(ptr[-1]) != row.size:
        raise InvalidArgument(
            f"CSC colptr must end at nnz={row.size}, got {int(ptr[-1])}"
        )
    if row.size:
        if np.any(row < 0) or np.any(row >= rows):
            raise InvalidArgument(
                f"CSC row indices must lie in [0, {rows}), got range "
                f"[{int(row.min())}, {int(row.max())}]"
            )

    need_sort = False
    for j in range(cols):
        start = int(ptr[j])
        end = int(ptr[j + 1])
        if end - start > 1:
            seg = row[start:end]
            if np.any(seg[1:] <= seg[:-1]):
                need_sort = True
                break

    if need_sort:
        new_data = []
        new_rows = []
        new_ptr = np.empty(cols + 1, dtype=np.int64)
        new_ptr[0] = 0
        total = 0
        for j in range(cols):
            start = int(ptr[j])
            end = int(ptr[j + 1])
            if end > start:
                seg_rows = row[start:end]
                seg_data = data[start:end]
                order = np.argsort(seg_rows, kind="stable")
                sorted_rows = seg_rows[order]
                sorted_data = seg_data[order]
                keep = np.empty(sorted_rows.size, dtype=bool)
                keep[0] = True
                keep[1:] = sorted_rows[1:] != sorted_rows[:-1]
                starts = np.flatnonzero(keep)
                uniq_rows = sorted_rows[starts]
                if uniq_rows.size == sorted_rows.size:
                    uniq_data = sorted_data
                else:
                    uniq_data = np.add.reduceat(sorted_data, starts)
                new_rows.append(uniq_rows)
                new_data.append(uniq_data)
                total += int(uniq_rows.size)
            new_ptr[j + 1] = total
        data = np.concatenate(new_data) if new_data else np.empty(0, dtype=data.dtype)
        row = np.concatenate(new_rows) if new_rows else np.empty(0, dtype=np.int64)
        ptr = new_ptr

    return (
        np.ascontiguousarray(data),
        np.ascontiguousarray(row, dtype=np.intp),
        np.ascontiguousarray(ptr, dtype=np.intp),
    )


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

    The structure is validated and each column is canonicalized to strictly
    ascending row indices (duplicate entries are summed).  ``values``,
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
        data, row, ptr = _canonicalize_csc(data, indices, indptr, rows, cols)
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
    """Normalize sparse (or dense) input to a canonical :class:`SparseCSC`.

    SciPy sparse matrices/arrays are imported and converted to CSC lazily,
    and their dtype is promoted with the same rules as dense operands.
    """
    if isinstance(a, SparseCSC):
        rows, cols = a.rows, a.cols
        data, indices, indptr = a.data, a.indices, a.indptr
    elif _is_scipy_sparse(a):
        import scipy.sparse as sp

        if not sp.issparse(a):
            raise TypeError("expected a SciPy sparse matrix or array")
        csc = a.tocsc()
        rows, cols = int(csc.shape[0]), int(csc.shape[1])
        data, indices, indptr = csc.data, csc.indices, csc.indptr
    else:
        arr = to_numpy(a)
        if arr is None:
            raise TypeError("sparse factorization input cannot be None")
        if not isinstance(arr, np.ndarray) or arr.ndim != 2:
            raise TypeError(
                "expected a SciPy sparse matrix/array, a jabr.SparseCSC, or "
                "a 2-D dense array"
            )
        if arr.dtype.kind not in "biufc":
            raise TypeError(f"unsupported sparse value dtype {arr.dtype!r}")
        rows, cols = int(arr.shape[0]), int(arr.shape[1])
        data, indices, indptr = _dense_to_csc(arr)

    if data.dtype.kind not in "biufc":
        raise TypeError(f"unsupported sparse value dtype {data.dtype!r}")
    if not data.dtype.isnative:
        data = data.astype(data.dtype.newbyteorder("="))
    data, row, ptr = _canonicalize_csc(data, indices, indptr, rows, cols)

    dt = promote_dtype([data], dtype=dtype)
    if data.dtype.kind == "c" and dt.kind != "c":
        raise TypeError(f"cannot convert complex sparse values to real dtype {dt.name}")
    data = np.ascontiguousarray(data.astype(dt, copy=False))
    if not data.dtype.isnative:
        data = np.ascontiguousarray(data.astype(data.dtype.newbyteorder("=")))
    obj = SparseCSC.__new__(SparseCSC)
    obj.data = data
    obj.indices = np.ascontiguousarray(row, dtype=np.intp)
    obj.indptr = np.ascontiguousarray(ptr, dtype=np.intp)
    obj.rows = int(rows)
    obj.cols = int(cols)
    obj.shape = (obj.rows, obj.cols)
    return obj


def as_sparse_csc(a, dtype=None):
    """Convert sparse or dense input to a canonical 0-based :class:`SparseCSC`."""
    return _prepare_sparse(a, dtype=dtype)
