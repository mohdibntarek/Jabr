"""Julia ``LinearAlgebra``-inspired Python API for Jabr.

This module complements the NumPy-style top-level API with Julia conventions:
``cholesky``/``ldlt``/``bunchkaufman``/``lu``/``qr``/``lq`` return factor
objects, ``dot`` conjugates its first argument, structured views are
first-class, and ``Matrix`` supports Julia-style ``*`` (matrix product,
instead of NumPy's elementwise ``*``) and ``/`` (right solve).  Python has no
``\\`` operator syntax, so use ``solve(A, b)``, ``A.solve(b)`` or
``F.solve(b)`` instead.

``eigen``/``eigvals``/``svd``/``svdvals`` follow Julia: ``eigen`` returns an
:class:`EigenFactor` (Hermitian solver for ``Symmetric``/``Hermitian`` views or
``hermitian=True``, general solver otherwise) and ``svd`` a thin
:class:`SVDFactor` unless ``full=True``.  Only algorithms implemented by
Jabr's Zig kernels are exposed (no Schur or generalized eigenproblems).
"""

from __future__ import annotations

import numpy as np

from . import blas, factorizations, linalg
from ._array import asarray, ndarray, result_array, to_numpy
from ._errors import DimensionMismatch, InvalidArgument, LinAlgError
from ._lib import _load_library
from .factorizations import (
    CholeskyFactor,
    EigenFactor,
    LDLTFactor,
    LQFactor,
    LUFactor,
    QRFactor,
    SVDFactor,
    TriangularFactor,
)
from .linalg import (
    det,
    inv,
    logabsdet,
    logdet,
    mul,
    norm,
    normalize,
    opnorm,
    rdiv,
    ldiv,
    solve,
    solve_triangular,
    tr,
)
from .structured import (
    Hermitian,
    LowerTriangular,
    PackedHermitian,
    PackedSymmetric,
    PackedTriangular,
    Symmetric,
    Triangular,
    UnitLowerTriangular,
    UnitUpperTriangular,
    UpperTriangular,
    is_structured,
)


class Matrix(ndarray):
    """A ``jabr.ndarray`` with Julia-style ``*`` matrix multiplication.

    NumPy ``*`` is elementwise; this subclass uses ``*`` for matrix/vector
    products (and scalar scaling), matching Julia.  Use ``np.asarray(A)`` or
    ``A.to_numpy()`` when elementwise NumPy operations are desired.
    """

    def __new__(cls, data, dtype=None, copy=False):
        # Arrays are wrapped zero-copy by default (copy=False raises if a
        # conversion would be needed); a list/tuple has no storage to share,
        # so it is always materialized as a new array.
        if copy is False and isinstance(data, (list, tuple)):
            copy = True
        arr = asarray(data, dtype=dtype, copy=copy)
        return arr.view(cls)

    @property
    def T(self):
        return np.asarray(self).T.view(type(self))

    @property
    def H(self):
        arr = np.asarray(np.conjugate(np.asarray(self).T), order="C")
        return arr.view(type(self))

    def _matrix_mul(self, other):
        res = linalg.matmul(self, other)
        if isinstance(res, np.ndarray):
            return res.view(type(self))
        return res

    def __mul__(self, other):
        if np.isscalar(other) or isinstance(other, np.generic):
            return result_array(np.asarray(self) * other).view(type(self))
        if getattr(other, "_jabr_structured", False) or isinstance(
            other, (np.ndarray, list, tuple)
        ):
            arr = to_numpy(other)
            if isinstance(arr, np.ndarray) and arr.ndim == 0:
                return result_array(np.asarray(self) * arr.item()).view(type(self))
            return self._matrix_mul(other)
        return NotImplemented

    def __rmul__(self, other):
        if np.isscalar(other) or isinstance(other, np.generic):
            return result_array(other * np.asarray(self)).view(type(self))
        if getattr(other, "_jabr_structured", False) or isinstance(
            other, (np.ndarray, list, tuple)
        ):
            arr = to_numpy(other)
            if isinstance(arr, np.ndarray) and arr.ndim == 0:
                return result_array(arr.item() * np.asarray(self)).view(type(self))
            res = linalg.matmul(other, self)
            if isinstance(res, np.ndarray):
                return res.view(type(self))
            return res
        return NotImplemented

    def __matmul__(self, other):
        res = linalg.matmul(self, other)
        if isinstance(res, np.ndarray):
            return res.view(type(self))
        return res

    def __rmatmul__(self, other):
        res = linalg.matmul(other, self)
        if isinstance(res, np.ndarray):
            return res.view(type(self))
        return res

    def __truediv__(self, other):
        if np.isscalar(other) or isinstance(other, np.generic):
            return result_array(np.asarray(self) / other).view(type(self))
        work = np.array(np.asarray(self), copy=True, order="C")
        res = rdiv(work, other)
        return asarray(res).view(type(self))

    def solve(self, b, **kwargs):
        return solve(self, b, **kwargs)

    def ldiv(self, b, **kwargs):
        return ldiv(self, b, **kwargs)


def cholesky(A, *, check=True, threads=None, workspace=None, dtype=None):
    """Factor ``A = L*L.H`` (returns a :class:`CholeskyFactor`)."""
    return CholeskyFactor(
        A, check=check, threads=threads, workspace=workspace, dtype=dtype
    )


def ldlt(
    A,
    *,
    uplo="U",
    pivot=True,
    hermitian=None,
    check=True,
    threads=None,
    workspace=None,
    dtype=None,
):
    """``L*D*L.H`` factorization (returns an :class:`LDLTFactor`)."""
    return LDLTFactor(
        A,
        uplo=uplo,
        pivot=pivot,
        hermitian=hermitian,
        check=check,
        threads=threads,
        workspace=workspace,
        dtype=dtype,
    )


def bunchkaufman(
    A, *, uplo="U", hermitian=None, check=True, threads=None, workspace=None, dtype=None
):
    """Bunch-Kaufman factorization (pivoted :class:`LDLTFactor`)."""
    return LDLTFactor(
        A,
        uplo=uplo,
        pivot=True,
        hermitian=hermitian,
        check=check,
        threads=threads,
        workspace=workspace,
        dtype=dtype,
    )


def lu(A, *, check=True, threads=None, workspace=None, dtype=None):
    """LU factorization (returns an :class:`LUFactor`)."""
    return LUFactor(A, check=check, threads=threads, workspace=workspace, dtype=dtype)


def qr(
    A,
    *,
    pivot=False,
    full=False,
    threads=None,
    workspace=None,
    dtype=None,
):
    """Householder QR factorization (returns a :class:`QRFactor`).

    QR never fails on a rank-deficient matrix, so there is no ``check``
    option (it used to be accepted and ignored).
    """
    return QRFactor(
        A,
        pivot=pivot,
        full=full,
        threads=threads,
        workspace=workspace,
        dtype=dtype,
    )


def lq(A, *, threads=None, workspace=None, dtype=None):
    """LQ factorization (returns an :class:`LQFactor`)."""
    return LQFactor(A, threads=threads, workspace=workspace, dtype=dtype)


def eigen(A, *, uplo="U", hermitian=None, threads=None, workspace=None, dtype=None):
    """Eigendecomposition (returns an :class:`EigenFactor`).

    ``Symmetric``/``Hermitian`` views (and packed ones) or ``hermitian=True``
    use the Hermitian solver (real ascending values, orthonormal vectors);
    other matrices use the general solver (complex eigenpairs).
    """
    return EigenFactor(
        A,
        uplo=uplo,
        hermitian=hermitian,
        threads=threads,
        workspace=workspace,
        dtype=dtype,
    )


def eigvals(A, *, uplo="U", hermitian=None, threads=None, workspace=None, dtype=None):
    """Eigenvalues only (same solver choice as :func:`eigen`)."""
    return EigenFactor(
        A,
        uplo=uplo,
        hermitian=hermitian,
        vectors=False,
        threads=threads,
        workspace=workspace,
        dtype=dtype,
    ).values


def svd(A, *, full=False, threads=None, workspace=None, dtype=None):
    """Singular value decomposition (returns an :class:`SVDFactor`, thin by default)."""
    return SVDFactor(A, full=full, threads=threads, workspace=workspace, dtype=dtype)


def svdvals(A, *, threads=None, workspace=None, dtype=None):
    """Singular values only, descending."""
    return SVDFactor(
        A, vectors=False, threads=threads, workspace=workspace, dtype=dtype
    ).S


def factorize(
    A,
    *,
    assume_a=None,
    uplo="U",
    lower=False,
    pivot=True,
    check=True,
    threads=None,
    workspace=None,
    dtype=None,
):
    """Choose and return a factor object for ``A`` (Julia ``factorize``)."""
    return linalg.factorize(
        A,
        assume_a=assume_a,
        uplo=uplo,
        lower=lower,
        pivot=pivot,
        check=check,
        threads=threads,
        workspace=workspace,
        dtype=dtype,
    )


def dot(x, y, out=None):
    """Julia-style dot product, conjugating the first argument."""
    return linalg.vdot(x, y, out=out)


def _scale_inplace(X, alpha, name):
    if getattr(X, "_jabr_structured", False):
        raise InvalidArgument(
            f"{name}: a {type(X).__name__} view has no dense storage of its "
            "values to scale in place and Jabr never updates a hidden copy; "
            "scale the underlying array"
        )
    arr = to_numpy(X)
    if isinstance(X, np.ndarray) and arr is not None and arr.flags.writeable:
        dt = np.result_type(arr.dtype, alpha)
        if dt != arr.dtype:
            raise InvalidArgument(
                f"{name}: scaling a {arr.dtype} array by {alpha!r} gives {dt}; the "
                "array is updated in place and Jabr never narrows results. Pass "
                f"X.astype({dt.name!r}) and use the returned array"
            )
        np.multiply(arr, alpha, out=arr)
        return X
    return result_array(np.asarray(arr) * alpha)


def _trmm_inplace(T, X, side, name, threads, workspace, dtype):
    if not isinstance(T, Triangular):
        raise InvalidArgument(
            f"{name}: an in-place product with a general (non-triangular) matrix "
            "overwrites an operand it still reads, so it would need a hidden "
            "temporary and Jabr never copies silently. Use X = A @ X (a new "
            "result) or jabr.mul(C, A, B) with a separate C; a Triangular view "
            "is multiplied in place"
        )
    return blas.trmm(
        T.data,
        X,
        side=side,
        uplo=T.uplo,
        trans_a=T.op_flag,
        diag="U" if T.unit_diagonal else "N",
        out=X,
        threads=threads,
        workspace=workspace,
        dtype=dtype,
    )


def lmul(A, B, *, threads=None, workspace=None, dtype=None):
    """In-place left multiply/scale ``B <- A*B`` (Julia ``lmul!``).

    ``A`` must be a scalar or a :class:`Triangular` view (multiplied in place
    with TRMM); a general matrix raises, since the product would need a
    temporary.
    """
    if np.isscalar(A) or isinstance(A, np.generic):
        return _scale_inplace(B, A, "lmul")
    return _trmm_inplace(A, B, "L", "lmul", threads, workspace, dtype)


def rmul(A, B, *, threads=None, workspace=None, dtype=None):
    """In-place right multiply/scale ``A <- A*B`` (Julia ``rmul!``).

    ``B`` must be a scalar or a :class:`Triangular` view (see :func:`lmul`).
    """
    if np.isscalar(B) or isinstance(B, np.generic):
        return _scale_inplace(A, B, "rmul")
    return _trmm_inplace(B, A, "R", "rmul", threads, workspace, dtype)


def transpose(A):
    """Transpose of a matrix or structured view."""
    if isinstance(A, (Symmetric, Hermitian)):
        return A.T
    if isinstance(A, (Triangular, PackedTriangular)):
        return A.T
    return asarray(A).T


def adjoint(A):
    """Conjugate transpose (Hermitian adjoint) of a matrix or view."""
    if isinstance(A, (Symmetric, Hermitian)):
        return A.H
    if isinstance(A, (Triangular, PackedTriangular)):
        return A.H
    return asarray(A).H


def issymmetric(A, atol=1e-8, rtol=1e-5):
    if isinstance(A, Symmetric):
        return True
    arr = to_numpy(A)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        return False
    return bool(np.allclose(arr, arr.T, atol=atol, rtol=rtol))


def ishermitian(A, atol=1e-8, rtol=1e-5):
    if isinstance(A, Hermitian):
        return True
    arr = to_numpy(A)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        return False
    return bool(np.allclose(arr, arr.conj().T, atol=atol, rtol=rtol))


def istriu(A, atol=1e-8, rtol=1e-5):
    arr = np.asarray(to_numpy(A))
    if arr.ndim != 2:
        return False
    return bool(np.allclose(arr, np.triu(arr), atol=atol, rtol=rtol))


def istril(A, atol=1e-8, rtol=1e-5):
    arr = np.asarray(to_numpy(A))
    if arr.ndim != 2:
        return False
    return bool(np.allclose(arr, np.tril(arr), atol=atol, rtol=rtol))


def isdiag(A, atol=1e-8, rtol=1e-5):
    arr = np.asarray(to_numpy(A))
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        return False
    return bool(np.allclose(arr, np.diag(np.diagonal(arr)), atol=atol, rtol=rtol))


def isposdef(A):
    # Load the library first, so load and configuration errors propagate.
    _load_library()
    if isinstance(A, (Symmetric, Hermitian, PackedSymmetric, PackedHermitian)):
        # Symmetric/Hermitian by construction. A complex symmetric one is
        # Hermitian (as Julia checks, by value) only when its stored values
        # are real.
        data = A.data
        source = A
        if np.iscomplexobj(data) and not A.hermitian:
            dense = np.asarray(A)
            if np.any(dense.imag != 0):
                return False
            source = dense
    else:
        # Like Julia's isposdef, any other matrix (including triangular
        # views) must be exactly Hermitian, since Cholesky reads only one
        # triangle; a NaN is never equal to itself.
        arr = to_numpy(A)
        if arr is None or arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            return False
        if not np.array_equal(arr, arr.conj().T):
            return False
        source = arr
    try:
        F = CholeskyFactor(source)
    except LinAlgError:
        return False
    return F.issuccess()


__all__ = [
    "Matrix",
    "Symmetric",
    "Hermitian",
    "UpperTriangular",
    "LowerTriangular",
    "UnitUpperTriangular",
    "UnitLowerTriangular",
    "PackedSymmetric",
    "PackedHermitian",
    "PackedTriangular",
    "CholeskyFactor",
    "LDLTFactor",
    "LUFactor",
    "QRFactor",
    "LQFactor",
    "EigenFactor",
    "SVDFactor",
    "TriangularFactor",
    "cholesky",
    "ldlt",
    "bunchkaufman",
    "lu",
    "qr",
    "lq",
    "eigen",
    "eigvals",
    "svd",
    "svdvals",
    "factorize",
    "solve",
    "solve_triangular",
    "inv",
    "det",
    "logdet",
    "logabsdet",
    "tr",
    "norm",
    "normalize",
    "opnorm",
    "dot",
    "mul",
    "ldiv",
    "rdiv",
    "lmul",
    "rmul",
    "transpose",
    "adjoint",
    "issymmetric",
    "ishermitian",
    "istriu",
    "istril",
    "isdiag",
    "isposdef",
]
