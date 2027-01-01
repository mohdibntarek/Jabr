"""Structured matrix views and packed storage for the Jabr Python wrapper.

These lightweight wrappers carry the structure metadata (symmetric, Hermitian,
triangular/unitary-diagonal, or packed one-triangle storage) that the Zig BLAS
and factorization kernels consume, so structured operands can be passed
directly to ``jabr.matmul``/``@``, ``jabr.solve``, ``jabr.cholesky``,
``jabr.ldlt``, the BLAS routines and the factorization classes.

``to_numpy()`` always materializes the full dense logical matrix as a new
row-major array; the underlying ``data`` buffer is kept zero-copy.
"""

from __future__ import annotations

import operator

import numpy as np

from ._lib import OP_C, OP_J, OP_N, OP_T
from ._util import parse_uplo


def _conjugated_view(view):
    """The same dense symmetric/Hermitian view over conjugated storage; a real
    matrix is its own conjugate.

    For complex data the result views a conjugated copy, so later writes to
    the original array do not show through it (for real data it is the view
    itself, which does share storage)."""
    if not np.iscomplexobj(view.data):
        return view
    return type(view)(np.conjugate(view.data), view.uplo)


def _base_matrix(data, *, copy=False):
    from ._array import _native, to_numpy

    arr = to_numpy(data)
    if arr is None:
        raise TypeError("structured matrix data cannot be None")
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(
            f"structured matrix data must be square, got shape {arr.shape}"
        )
    _native(arr)
    if copy:
        arr = np.array(arr, copy=True, order="K")
    return arr


def _mirror(dense, uplo, hermitian):
    data = np.asarray(dense)
    n = data.shape[0]
    dtype = data.dtype
    out = np.zeros((n, n), dtype=dtype, order="C")
    if uplo == "U":
        rows, cols = np.triu_indices(n)
    else:
        rows, cols = np.tril_indices(n)
    vals = data[rows, cols]
    out[rows, cols] = vals
    off = rows != cols
    mirror_vals = np.conjugate(vals[off]) if hermitian else vals[off]
    out[cols[off], rows[off]] = mirror_vals
    if hermitian and n:
        diag = np.diag_indices(n)
        if np.iscomplexobj(out):
            out[diag] = np.real(out[diag])
    return out


def _triangle_dense(data, uplo, unit_diagonal=False):
    dense = np.triu(data) if uplo == "U" else np.tril(data)
    if unit_diagonal and dense.shape[0]:
        diag = np.diag_indices(dense.shape[0])
        dense[diag] = 1
    return np.ascontiguousarray(dense)


def _pack_from_dense(a, uplo):
    n = a.shape[0]
    rows, cols = np.triu_indices(n) if uplo == "U" else np.tril_indices(n)
    order = np.lexsort((rows, cols))
    rows = rows[order]
    cols = cols[order]
    return np.ascontiguousarray(a[rows, cols])


def _unpack_to_dense(packed, n, uplo, hermitian=False, mirror=True):
    out = np.zeros((n, n), dtype=packed.dtype, order="C")
    if n == 0:
        return out
    rows, cols = np.triu_indices(n) if uplo == "U" else np.tril_indices(n)
    order = np.lexsort((rows, cols))
    rows = rows[order]
    cols = cols[order]
    vals = packed[: rows.size]
    out[rows, cols] = vals
    if mirror:
        off = rows != cols
        out[cols[off], rows[off]] = np.conjugate(vals[off]) if hermitian else vals[off]
    if hermitian:
        diag = np.diag_indices(n)
        if np.iscomplexobj(out):
            out[diag] = np.real(out[diag])
    return out


def _structured_array_base(data, copy=False):
    from ._array import _native, to_numpy

    arr = to_numpy(data)
    if arr is None:
        raise TypeError("packed matrix data cannot be None")
    _native(arr)
    if copy:
        arr = np.array(arr, copy=True, order="K")
    return arr


def _dimension(n):
    # operator.index accepts Python and NumPy integers but not 2.5 (which
    # int() would silently truncate).
    try:
        return operator.index(n)
    except TypeError:
        raise TypeError(f"matrix dimension n must be an integer, got {n!r}") from None


def _packed_data(data, n, uplo, *, copy=False):
    from ._array import to_numpy

    arr = _structured_array_base(data, copy=copy)
    if arr.ndim == 2:
        if arr.shape[0] != arr.shape[1]:
            raise ValueError(
                f"packed matrix input from a dense array must be square, got {arr.shape}"
            )
        if n is not None and _dimension(n) != arr.shape[0]:
            raise ValueError(f"n={n} does not match dense matrix shape {arr.shape}")
        n = int(arr.shape[0])
        packed = _pack_from_dense(arr, uplo)
        need = n * (n + 1) // 2
        return packed[:need], n
    if arr.ndim != 1:
        raise ValueError("packed storage must be a 1-D array or a square dense matrix")
    if n is None:
        # Infer n from n(n+1)/2 <= len < (n+1)(n+2)/2.
        length = int(arr.shape[0])
        n = 0
        while (n + 1) * (n + 2) // 2 <= length:
            n += 1
        if n * (n + 1) // 2 != length:
            raise ValueError(
                f"cannot infer n from packed length {length}; pass n explicitly"
            )
    n = _dimension(n)
    if n < 0:
        raise ValueError("matrix dimension n must be >= 0")
    need = n * (n + 1) // 2
    if arr.shape[0] < need:
        raise ValueError(
            f"packed storage needs at least {need} elements, got {arr.shape[0]}"
        )
    return arr[:need], n


class _StructuredBase:
    _jabr_structured = True

    def __matmul__(self, other):
        from .linalg import matmul

        return matmul(self, other)

    def __rmatmul__(self, other):
        from .linalg import matmul

        return matmul(other, self)

    def __array__(self, dtype=None, copy=None):
        # A structured view has no dense buffer of its logical values, so the
        # NumPy 2 protocol's copy=False (never copy) cannot be honoured.
        if copy is False:
            raise ValueError(
                f"{type(self).__name__} has no dense buffer of its values; "
                "converting it always copies (use copy=None or to_numpy())"
            )
        arr = self.to_numpy()
        if dtype is not None:
            from ._array import _check_cast

            _check_cast(arr, np.dtype(dtype))
            arr = arr.astype(dtype, copy=False)
        return arr

    def __getitem__(self, key):
        return self.to_numpy()[key]

    @property
    def ndim(self):
        return 2

    @property
    def size(self):
        return self.shape[0] * self.shape[1]

    def to_numpy(self, copy=False):
        raise NotImplementedError

    def solve(self, b, **kwargs):
        from .linalg import solve

        return solve(self, b, **kwargs)


class Symmetric(_StructuredBase):
    """Symmetric matrix view reading one triangle of ``data``."""

    kind = "symmetric"
    hermitian = False
    is_packed = False
    unit_diagonal = False
    transposed = False
    conjugated = False

    def __init__(self, data, uplo="U", *, copy=False):
        self.data = _base_matrix(data, copy=copy)
        self.uplo = parse_uplo(uplo)

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def shape(self):
        return self.data.shape

    @property
    def T(self):
        return self

    def conj(self):
        return _conjugated_view(self)

    @property
    def H(self):
        # Symmetric: A^H = conj(A^T) = conj(A).
        return _conjugated_view(self)

    def to_numpy(self, copy=False):
        return _mirror(self.data, self.uplo, False)


class Hermitian(_StructuredBase):
    """Hermitian matrix view reading one triangle of ``data``."""

    kind = "hermitian"
    hermitian = True
    is_packed = False
    unit_diagonal = False
    transposed = False
    conjugated = False

    def __init__(self, data, uplo="U", *, copy=False):
        self.data = _base_matrix(data, copy=copy)
        self.uplo = parse_uplo(uplo)

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def shape(self):
        return self.data.shape

    @property
    def T(self):
        # Hermitian: A^T = conj(A), again Hermitian.
        return _conjugated_view(self)

    def conj(self):
        return _conjugated_view(self)

    @property
    def H(self):
        return self

    def to_numpy(self, copy=False):
        return _mirror(self.data, self.uplo, True)


class Triangular(_StructuredBase):
    """Triangular view over one triangle of a dense matrix."""

    kind = "triangular"
    hermitian = False
    is_packed = False

    def __init__(
        self,
        data,
        uplo="U",
        unit_diagonal=False,
        *,
        transposed=False,
        conjugated=False,
        copy=False,
    ):
        self.data = _base_matrix(data, copy=copy)
        self.uplo = parse_uplo(uplo)
        self.unit_diagonal = bool(unit_diagonal)
        self.transposed = bool(transposed)
        self.conjugated = bool(conjugated)

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def shape(self):
        return self.data.shape

    @property
    def op_flag(self):
        if self.transposed and self.conjugated:
            return OP_C
        if self.transposed:
            return OP_T
        if self.conjugated:
            return OP_J
        return OP_N

    def _derive(self, *, transposed, conjugated):
        obj = object.__new__(type(self))
        obj.__dict__.update(self.__dict__)
        obj.transposed = transposed
        obj.conjugated = conjugated
        return obj

    @property
    def T(self):
        return self._derive(transposed=not self.transposed, conjugated=self.conjugated)

    @property
    def H(self):
        return self._derive(
            transposed=not self.transposed, conjugated=not self.conjugated
        )

    def conj(self):
        return self._derive(transposed=self.transposed, conjugated=not self.conjugated)

    def to_numpy(self, copy=False):
        arr = _triangle_dense(self.data, self.uplo, self.unit_diagonal)
        if self.transposed:
            arr = arr.T
        if self.conjugated:
            arr = np.conjugate(arr)
        return np.ascontiguousarray(arr)


class UpperTriangular(Triangular):
    """Upper-triangular view (``diag='N'`` by default)."""

    def __init__(
        self,
        data,
        unit_diagonal=False,
        *,
        transposed=False,
        conjugated=False,
        copy=False,
    ):
        super().__init__(
            data,
            "U",
            unit_diagonal,
            transposed=transposed,
            conjugated=conjugated,
            copy=copy,
        )


class LowerTriangular(Triangular):
    """Lower-triangular view (``diag='N'`` by default)."""

    def __init__(
        self,
        data,
        unit_diagonal=False,
        *,
        transposed=False,
        conjugated=False,
        copy=False,
    ):
        super().__init__(
            data,
            "L",
            unit_diagonal,
            transposed=transposed,
            conjugated=conjugated,
            copy=copy,
        )


class UnitUpperTriangular(UpperTriangular):
    """Upper-triangular view with an implicit unit diagonal."""

    def __init__(self, data, *, transposed=False, conjugated=False, copy=False):
        super().__init__(
            data,
            unit_diagonal=True,
            transposed=transposed,
            conjugated=conjugated,
            copy=copy,
        )


class UnitLowerTriangular(LowerTriangular):
    """Lower-triangular view with an implicit unit diagonal."""

    def __init__(self, data, *, transposed=False, conjugated=False, copy=False):
        super().__init__(
            data,
            unit_diagonal=True,
            transposed=transposed,
            conjugated=conjugated,
            copy=copy,
        )


class _PackedBase(_StructuredBase):
    is_packed = True

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def shape(self):
        return (self.n, self.n)

    def _conjugated(self):
        # Same kind and triangle, with conjugated storage; a real matrix is
        # its own conjugate. Complex data is copied, so later writes to the
        # original storage do not show through the result (see
        # _conjugated_view).
        if not np.iscomplexobj(self.data):
            return self
        return type(self)(np.conjugate(self.data), self.n, self.uplo)


class PackedSymmetric(_PackedBase):
    """Column-packed symmetric matrix (BLAS packed order)."""

    kind = "packed_symmetric"
    hermitian = False
    unit_diagonal = False
    transposed = False
    conjugated = False

    def __init__(self, data, n=None, uplo="U", *, copy=False):
        self.uplo = parse_uplo(uplo)
        self.data, self.n = _packed_data(data, n, self.uplo, copy=copy)

    @property
    def T(self):
        return self

    def conj(self):
        return self._conjugated()

    @property
    def H(self):
        # Symmetric: A^H = conj(A^T) = conj(A).
        return self._conjugated()

    def to_numpy(self, copy=False):
        return _unpack_to_dense(self.data, self.n, self.uplo, False)


class PackedHermitian(_PackedBase):
    """Column-packed Hermitian matrix (BLAS packed order)."""

    kind = "packed_hermitian"
    hermitian = True
    unit_diagonal = False
    transposed = False
    conjugated = False

    def __init__(self, data, n=None, uplo="U", *, copy=False):
        self.uplo = parse_uplo(uplo)
        self.data, self.n = _packed_data(data, n, self.uplo, copy=copy)

    @property
    def T(self):
        # Hermitian: A^T = conj(A), again Hermitian.
        return self._conjugated()

    def conj(self):
        return self._conjugated()

    @property
    def H(self):
        return self

    def to_numpy(self, copy=False):
        return _unpack_to_dense(self.data, self.n, self.uplo, True)


class PackedTriangular(_PackedBase):
    """Column-packed triangular matrix (BLAS packed order)."""

    kind = "packed_triangular"
    hermitian = False

    def __init__(
        self,
        data,
        n=None,
        uplo="U",
        unit_diagonal=False,
        *,
        transposed=False,
        conjugated=False,
        copy=False,
    ):
        self.uplo = parse_uplo(uplo)
        self.data, self.n = _packed_data(data, n, self.uplo, copy=copy)
        self.unit_diagonal = bool(unit_diagonal)
        self.transposed = bool(transposed)
        self.conjugated = bool(conjugated)

    @property
    def op_flag(self):
        if self.transposed and self.conjugated:
            return OP_C
        if self.transposed:
            return OP_T
        if self.conjugated:
            return OP_J
        return OP_N

    def _derive(self, *, transposed, conjugated):
        obj = object.__new__(type(self))
        obj.__dict__.update(self.__dict__)
        obj.transposed = transposed
        obj.conjugated = conjugated
        return obj

    @property
    def T(self):
        return self._derive(transposed=not self.transposed, conjugated=self.conjugated)

    @property
    def H(self):
        return self._derive(
            transposed=not self.transposed, conjugated=not self.conjugated
        )

    def conj(self):
        return self._derive(transposed=self.transposed, conjugated=not self.conjugated)

    def to_numpy(self, copy=False):
        arr = _unpack_to_dense(self.data, self.n, self.uplo, False, mirror=False)
        if self.unit_diagonal and self.n:
            diag = np.diag_indices(self.n)
            arr[diag] = 1
        if self.transposed:
            arr = arr.T
        if self.conjugated:
            arr = np.conjugate(arr)
        return np.ascontiguousarray(arr)


def is_structured(x):
    return getattr(x, "_jabr_structured", False) is True


def structured_info(x):
    """Return the structured wrapper if ``x`` is one, else None."""
    return x if is_structured(x) else None


def triangular_like(x):
    return isinstance(x, (Triangular, PackedTriangular))


def symmetric_like(x):
    return isinstance(x, (Symmetric, Hermitian, PackedSymmetric, PackedHermitian))


def packed_like(x):
    return isinstance(x, (PackedSymmetric, PackedHermitian, PackedTriangular))
