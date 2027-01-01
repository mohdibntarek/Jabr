"""Dense and sparse factorizations backed by the Zig ``libjabr`` kernels.

Factor constructors mirror the Zig/Julia API::

    F = jabr.CholeskyFactor(A)       # or LDLTFactor, LUFactor, QRFactor, LQFactor
    x = F.solve(b)
    E = jabr.EigenFactor(A)           # or SVDFactor: eigen/singular values and vectors
    F.ldiv(x)                         # in-place solve
    A2 = F.reconstruct()
    d = F.det()

Sparse CSC inputs (SciPy sparse matrices/arrays, :class:`jabr.SparseCSC`, or a
dense matrix) are supported by ``SparseCholeskyFactor``,
``SparseLDLTFactor``, ``SparseLUFactor`` and ``SparseQRFactor``; these own an
opaque C handle and provide ``solve``/``ldiv``, context-manager cleanup and
``close()``.

All user-facing arrays are row-major (C-contiguous), all permutation/pivot
arrays are 0-based, and dense factor solves use the Zig TRSM kernels.
"""

from __future__ import annotations

import threading

import numpy as np

from . import _capi
from ._array import _native as _capi_native, prepare_operands, result_array, to_numpy
from ._errors import DimensionMismatch, InvalidArgument, SingularError
from ._lib import (
    OP_C,
    OP_J,
    OP_N,
    OP_T,
    check_threads,
    loaded_library,
    normalize_dtype,
    resolve_workspace,
)
from .sparse import _prepare_sparse
from ._util import (
    _copy_back_rhs,
    check_inplace_dtype,
    check_out,
    _extract_result,
    _normalize_rhs,
    parse_op,
    parse_uplo,
)


def _prepare_factor_input(a, dtype=None):
    from .structured import is_structured

    struct = a if is_structured(a) else None
    if struct is not None:
        dense = to_numpy(struct)
        dt, [arr] = prepare_operands(dense, dtype=dtype)
    else:
        dt, [arr] = prepare_operands(a, dtype=dtype)
    if arr.ndim != 2:
        raise ValueError("factorization input must be a 2-D matrix")
    return dt, arr, struct


def _check_multiply_dtype(dtype):
    return normalize_dtype(dtype)


def _factor_trans_op(trans):
    return parse_op(trans)


def _conj_trick_needed(op, hermitian, complex_dtype):
    if not complex_dtype:
        return False
    if hermitian:
        # A^H = A; A^T = conj(A), and conj(A) = A^T (same as op J on A).
        return op in (OP_T, OP_J)
    # Complex symmetric (A^T = A); A^H = conj(A).
    return op in (OP_C, OP_J)


def _ldiv_target(x, out, dtype):
    """The array ``ldiv`` writes: ``x`` itself (in place) or ``out``.

    Solving in place works in the factor's dtype, so an ``x`` of another dtype
    would be narrowed (or widened from a narrowed solve) when the solution is
    copied back; that is an error instead. ``out`` must have exactly the
    factor's dtype (no casting of the solution).
    """
    src = to_numpy(x)
    if out is None:
        if isinstance(x, (list, tuple)):
            raise TypeError(
                "ldiv solves in place and a list cannot be updated; pass an "
                "array, or use solve() for a new result"
            )
        check_inplace_dtype(x, dtype, "ldiv", "x")
        return x
    if src is None:
        raise TypeError("right-hand side cannot be None")
    check_out(out, src.shape, dtype, "ldiv", avoid=() if out is x else ())
    return out


def _apply_qr_reflector(y, idx, data, tau):
    """Apply Householder reflector ``idx`` in place to rows ``idx:`` of y."""
    t = tau[idx]
    if t == 0:
        return
    m = y.shape[0]
    v = np.empty(m - idx, dtype=y.dtype)
    v[0] = 1
    if m - idx > 1:
        v[1:] = data[idx + 1 :, idx]
    sub = y[idx:, :]
    w = t * (np.conjugate(v) @ sub)
    sub -= np.outer(v, w)


def _tri_solve(ws, a, work, upper, op_a, unit, threads=1):
    """Solve op(a) * x = work in place with a single Zig TRSM call."""
    _capi.trsm(
        ws,
        a,
        work,
        ws._info.dtype.type(1),
        upper=upper,
        op_a=op_a,
        unit=unit,
        side_left=True,
        threads=threads,
    )


class _FactorBase:
    kind = "factor"

    @property
    def dtype(self):
        return self._dtype

    @property
    def shape(self):
        return self._shape

    @property
    def size(self):
        return self._shape[0] * self._shape[1]

    def issuccess(self):
        return self.info == 0

    def __repr__(self):
        return (
            f"{type(self).__name__}(shape={self._shape}, dtype={self._dtype.name}, "
            f"info={self.info})"
        )


class CholeskyFactor(_FactorBase):
    """Cholesky factorization ``A = L @ L.H`` (lower factor ``L``)."""

    kind = "cholesky"

    def __init__(
        self, a, *, uplo="U", check=True, threads=None, workspace=None, dtype=None
    ):
        dt, arr, struct = _prepare_factor_input(a, dtype=dtype)
        if arr.shape[0] != arr.shape[1]:
            raise DimensionMismatch(
                f"Cholesky input must be square, got shape {arr.shape}"
            )
        ws = resolve_workspace(workspace, dt)
        if struct is not None:
            from .structured import (
                Hermitian,
                PackedHermitian,
                PackedSymmetric,
                Symmetric,
            )

            if not isinstance(
                struct, (Symmetric, Hermitian, PackedSymmetric, PackedHermitian)
            ):
                raise TypeError(
                    "CholeskyFactor requires a symmetric/Hermitian view or a packed "
                    "symmetric/Hermitian matrix"
                )
            if not struct.is_packed:
                _, [arr] = prepare_operands(struct.data, dtype=dt)
            uplo = struct.uplo
            herm = struct.hermitian
            if np.iscomplexobj(arr) and not herm:
                raise ValueError(
                    "complex Cholesky requires a Hermitian input (use Hermitian(...) "
                    "or a complex LDLT factorization for complex symmetric matrices)"
                )
        else:
            herm = True
        upper = parse_uplo(uplo) == "U"
        threads = check_threads(threads)
        raw, info = _capi.cholesky_factor(
            ws, arr, upper=upper, herm=herm, check=bool(check), threads=threads
        )
        self._dtype = dt
        self._shape = (int(arr.shape[0]), int(arr.shape[1]))
        self._data = np.ascontiguousarray(raw)
        self.info = int(info)
        self.uplo = "U" if upper else "L"
        self._workspace = ws

    @property
    def factors(self):
        """Compact factor storage as a row-major array."""
        return result_array(self._data.copy(order="C"))

    @property
    def L(self):
        """Lower-triangular Cholesky factor, row-major."""
        return result_array(np.ascontiguousarray(np.tril(self._data)))

    @property
    def U(self):
        """Upper-triangular factor ``L.H``, row-major."""
        L = self.L
        return result_array(np.ascontiguousarray(np.conjugate(L).T))

    def _solve_work(self, work, ws, threads, trans="N"):
        op = parse_op(trans)
        conj_hack = _conj_trick_needed(op, True, np.iscomplexobj(self._data))
        if conj_hack:
            np.conjugate(work, out=work)
        _tri_solve(
            ws, self._data, work, upper=False, op_a=OP_N, unit=False, threads=threads
        )
        _tri_solve(
            ws, self._data, work, upper=False, op_a=OP_C, unit=False, threads=threads
        )
        if conj_hack:
            np.conjugate(work, out=work)

    def solve(self, b, *, trans="N", threads=None, workspace=None):
        parse_op(trans)
        ws = resolve_workspace(workspace or self._workspace, self._dtype)
        threads = check_threads(threads)
        n = self._shape[0]
        work, is_vec, _ = _normalize_rhs(b, self._dtype, n)
        self._solve_work(work, ws, threads, trans)
        return _extract_result(work, n, is_vec)

    def ldiv(self, x, *, out=None, trans="N", threads=None, workspace=None):
        parse_op(trans)
        ws = resolve_workspace(workspace or self._workspace, self._dtype)
        threads = check_threads(threads)
        n = self._shape[0]
        work, is_vec, _ = _normalize_rhs(x, self._dtype, n)
        self._solve_work(work, ws, threads, trans)
        target = _ldiv_target(x, out, self._dtype)
        _copy_back_rhs(target, work, n)
        return target

    def reconstruct(self):
        from .linalg import matmul

        L = self.L
        return matmul(L, np.conjugate(L).T)

    def det(self):
        d = np.asarray(1, dtype=self._dtype)
        diag = np.diag(self._data)
        for value in diag:
            d = d * value
        return np.asarray(d * d, dtype=self._dtype)[()]


class LDLTFactor(_FactorBase):
    """Symmetric/Hermitian ``L D L.H`` (Bunch-Kaufman or unpivoted LDLT)."""

    kind = "ldlt"

    def __init__(
        self,
        a,
        *,
        uplo="U",
        pivot=True,
        hermitian=None,
        check=True,
        threads=None,
        workspace=None,
        dtype=None,
    ):
        dt, arr, struct = _prepare_factor_input(a, dtype=dtype)
        if arr.shape[0] != arr.shape[1]:
            raise DimensionMismatch(f"LDLT input must be square, got shape {arr.shape}")
        ws = resolve_workspace(workspace, dt)
        if struct is not None:
            from .structured import (
                Hermitian,
                PackedHermitian,
                PackedSymmetric,
                Symmetric,
            )

            if not isinstance(
                struct, (Symmetric, Hermitian, PackedSymmetric, PackedHermitian)
            ):
                raise TypeError(
                    "LDLTFactor requires a symmetric/Hermitian view or a packed "
                    "symmetric/Hermitian matrix"
                )
            if not struct.is_packed:
                _, [arr] = prepare_operands(struct.data, dtype=dt)
            uplo = struct.uplo
            if hermitian is None:
                hermitian = struct.hermitian
        elif hermitian is None:
            hermitian = np.iscomplexobj(arr)
        upper = parse_uplo(uplo) == "U"
        herm = bool(hermitian)
        threads = check_threads(threads)
        L, D, perm, block2, info = _capi.ldlt_factor(
            ws,
            arr,
            upper=upper,
            herm=herm,
            pivot=bool(pivot),
            check=bool(check),
            threads=threads,
        )
        self._dtype = dt
        self._shape = (int(arr.shape[0]), int(arr.shape[1]))
        self._Lraw = np.ascontiguousarray(L)
        self._D = np.ascontiguousarray(D)
        self._perm = np.asarray(perm, dtype=np.intp)
        self._block2 = np.asarray(block2, dtype=bool)
        self._herm = herm
        self.info = int(info)
        self.uplo = "U" if upper else "L"
        self._workspace = ws

    @property
    def L(self):
        n = self._shape[0]
        L = np.tril(self._Lraw, -1)
        idx = np.arange(n)
        L[idx, idx] = 1
        return result_array(np.ascontiguousarray(L))

    @property
    def D(self):
        return result_array(self._D.copy(order="C"))

    @property
    def p(self):
        """0-based permutation (``A[p, p] = L @ D @ L.H``)."""
        return self._perm.copy()

    perm = p

    @property
    def block2(self):
        return self._block2.copy()

    @property
    def hermitian(self):
        return self._herm

    def _solve_d(self, work):
        D = self._D
        n = self._shape[0]
        herm = self._herm
        dtype = self._dtype
        k = 0
        while k < n:
            if self._block2[k]:
                a = D[k, k]
                c = D[k + 1, k + 1]
                b = D[k + 1, k]
                bbar = np.conjugate(b) if herm else b
                y1 = work[k, :].copy()
                y2 = work[k + 1, :].copy()
                if b == 0:
                    if a == 0 or c == 0:
                        raise SingularError(
                            "LDLT solve: singular 2x2 block", info=k + 1
                        )
                    work[k, :] = y1 / a
                    work[k + 1, :] = y2 / c
                else:
                    pp = a / b
                    qq = c / bbar
                    den = pp * qq - dtype.type(1)
                    if den == 0:
                        raise SingularError(
                            "LDLT solve: singular 2x2 block", info=k + 1
                        )
                    t = dtype.type(1) / den
                    work[k, :] = t * (qq * (y1 / b) - y2 / b)
                    work[k + 1, :] = t * (pp * (y2 / bbar) - y1 / bbar)
                k += 2
            else:
                d = D[k, k]
                if d == 0:
                    raise SingularError("LDLT solve: singular pivot", info=k + 1)
                work[k, :] = work[k, :] / d
                k += 1

    def _solve_work(self, work, ws, threads, trans="N"):
        op = parse_op(trans)
        conj_hack = _conj_trick_needed(op, self._herm, np.iscomplexobj(self._Lraw))
        if conj_hack:
            work = np.conjugate(work)
        n = self._shape[0]
        perm = self._perm
        permuted = not np.array_equal(perm, np.arange(n))
        if permuted:
            work = work[perm, :].copy(order="C")
        _tri_solve(
            ws, self._Lraw, work, upper=False, op_a=OP_N, unit=True, threads=threads
        )
        self._solve_d(work)
        _tri_solve(
            ws,
            self._Lraw,
            work,
            upper=False,
            op_a=OP_C if self._herm else OP_T,
            unit=True,
            threads=threads,
        )
        if permuted:
            out = np.empty_like(work)
            out[perm, :] = work
            work = out
        if conj_hack:
            work = np.conjugate(work)
        return work

    def solve(self, b, *, trans="N", threads=None, workspace=None):
        parse_op(trans)
        ws = resolve_workspace(workspace or self._workspace, self._dtype)
        threads = check_threads(threads)
        n = self._shape[0]
        work, is_vec, _ = _normalize_rhs(b, self._dtype, n)
        work = self._solve_work(work, ws, threads, trans)
        return _extract_result(work, n, is_vec)

    def ldiv(self, x, *, out=None, trans="N", threads=None, workspace=None):
        parse_op(trans)
        ws = resolve_workspace(workspace or self._workspace, self._dtype)
        threads = check_threads(threads)
        n = self._shape[0]
        work, is_vec, _ = _normalize_rhs(x, self._dtype, n)
        work = self._solve_work(work, ws, threads, trans)
        target = _ldiv_target(x, out, self._dtype)
        _copy_back_rhs(target, work, n)
        return target

    def reconstruct(self):
        from .linalg import matmul

        L = self.L
        LD = matmul(L, self.D)
        A = matmul(LD, np.conjugate(L).T if self._herm else L.T)
        n = self._shape[0]
        out = np.empty((n, n), dtype=self._dtype, order="C")
        out[np.ix_(self._perm, self._perm)] = A
        return result_array(out)

    def det(self):
        D = self._D
        n = self._shape[0]
        d = np.asarray(1, dtype=self._dtype)
        k = 0
        while k < n:
            if self._block2[k]:
                a = D[k, k]
                c = D[k + 1, k + 1]
                b1 = D[k + 1, k]
                b2 = D[k, k + 1]
                d = d * (a * c - b1 * b2)
                k += 2
            else:
                d = d * D[k, k]
                k += 1
        return np.asarray(d, dtype=self._dtype)[()]


class LUFactor(_FactorBase):
    """LU factorization with partial pivoting (``A[p, :] = L @ U``)."""

    kind = "lu"

    def __init__(self, a, *, check=True, threads=None, workspace=None, dtype=None):
        dt, arr, _ = _prepare_factor_input(a, dtype=dtype)
        ws = resolve_workspace(workspace, dt)
        threads = check_threads(threads)
        raw, piv, info = _capi.lu_factor(ws, arr, check=bool(check), threads=threads)
        m, n = int(arr.shape[0]), int(arr.shape[1])
        k = min(m, n)
        self._dtype = dt
        self._shape = (m, n)
        self._data = np.ascontiguousarray(raw)
        self._piv = np.asarray(piv, dtype=np.intp)
        p = np.arange(m, dtype=np.intp)
        for i in range(k):
            q = int(self._piv[i])
            if q < 0 or q >= m:
                raise ValueError(f"LU returned an invalid pivot {q} at step {i}")
            p[i], p[q] = p[q], p[i]
        self._p = p
        self.info = int(info)
        self._workspace = ws

    @property
    def factors(self):
        return result_array(self._data.copy(order="C"))

    @property
    def p(self):
        """0-based row permutation: ``A[p, :] = L @ U``."""
        return self._p.copy()

    perm = p

    @property
    def ipiv(self):
        """0-based row swaps performed at each factorization step."""
        return self._piv.copy()

    piv = ipiv

    @property
    def L(self):
        m, n = self._shape
        k = min(m, n)
        L = np.tril(self._data[:, :k], -1)
        idx = np.arange(k)
        L[idx, idx] = 1
        return result_array(np.ascontiguousarray(L))

    @property
    def U(self):
        m, n = self._shape
        k = min(m, n)
        return result_array(np.ascontiguousarray(np.triu(self._data[:k, :])))

    def _solve_work(self, work, ws, threads, trans="N"):
        m, n = self._shape
        if m != n:
            raise DimensionMismatch(
                f"LU solve requires a square factor, got shape {self._shape}"
            )
        op = parse_op(trans)
        if op == OP_N:
            for i in range(n):
                q = int(self._piv[i])
                if q != i:
                    work[[i, q], :] = work[[q, i], :]
            _tri_solve(
                ws,
                self._data,
                work,
                upper=False,
                op_a=OP_N,
                unit=True,
                threads=threads,
            )
            _tri_solve(
                ws,
                self._data,
                work,
                upper=True,
                op_a=OP_N,
                unit=False,
                threads=threads,
            )
            return work
        if op == OP_J:
            for i in range(n):
                q = int(self._piv[i])
                if q != i:
                    work[[i, q], :] = work[[q, i], :]
            _tri_solve(
                ws,
                self._data,
                work,
                upper=False,
                op_a=OP_J,
                unit=True,
                threads=threads,
            )
            _tri_solve(
                ws,
                self._data,
                work,
                upper=True,
                op_a=OP_J,
                unit=False,
                threads=threads,
            )
            return work
        _tri_solve(
            ws,
            self._data,
            work,
            upper=True,
            op_a=op,
            unit=False,
            threads=threads,
        )
        _tri_solve(
            ws,
            self._data,
            work,
            upper=False,
            op_a=op,
            unit=True,
            threads=threads,
        )
        out = np.empty_like(work)
        out[self._p, :] = work
        return out

    def solve(self, b, *, trans="N", threads=None, workspace=None):
        parse_op(trans)
        ws = resolve_workspace(workspace or self._workspace, self._dtype)
        threads = check_threads(threads)
        m, n = self._shape
        if m != n:
            raise DimensionMismatch(
                f"LU solve requires a square factor, got shape {self._shape}"
            )
        work, is_vec, _ = _normalize_rhs(b, self._dtype, n)
        work = self._solve_work(work, ws, threads, trans)
        return _extract_result(work, n, is_vec)

    def ldiv(self, x, *, out=None, trans="N", threads=None, workspace=None):
        parse_op(trans)
        ws = resolve_workspace(workspace or self._workspace, self._dtype)
        threads = check_threads(threads)
        m, n = self._shape
        if m != n:
            raise DimensionMismatch(
                f"LU solve requires a square factor, got shape {self._shape}"
            )
        work, is_vec, _ = _normalize_rhs(x, self._dtype, n)
        work = self._solve_work(work, ws, threads, trans)
        target = _ldiv_target(x, out, self._dtype)
        _copy_back_rhs(target, work, n)
        return target

    def reconstruct(self):
        from .linalg import matmul

        m, n = self._shape
        LU = matmul(self.L, self.U)
        out = np.empty((m, n), dtype=self._dtype, order="C")
        out[self._p, :] = LU
        return result_array(out)

    def det(self):
        m, n = self._shape
        if m != n:
            raise DimensionMismatch(
                f"LU determinant requires a square factor, got shape {self._shape}"
            )
        d = np.asarray(1, dtype=self._dtype)
        for value in np.diag(self._data):
            d = d * value
        # Parity of the row permutation.
        p = self._p
        parity = 0
        for i in range(p.size):
            for j in range(i + 1, p.size):
                if p[i] > p[j]:
                    parity ^= 1
        if parity:
            d = -d
        return np.asarray(d, dtype=self._dtype)[()]


class QRFactor(_FactorBase):
    """Householder QR factorization (``A[:, p] = Q @ R``)."""

    kind = "qr"

    def __init__(
        self, a, *, pivot=False, full=False, threads=None, workspace=None, dtype=None
    ):
        dt, arr, _ = _prepare_factor_input(a, dtype=dtype)
        ws = resolve_workspace(workspace, dt)
        threads = check_threads(threads)
        raw, tau, piv, info = _capi.qr_factor(
            ws, arr, pivot=bool(pivot), threads=threads
        )
        self._init_from_parts(
            np.ascontiguousarray(raw),
            np.asarray(tau, dtype=dt),
            np.asarray(piv, dtype=np.intp),
            int(arr.shape[0]),
            int(arr.shape[1]),
            bool(pivot),
            bool(full),
            int(info),
            ws,
            dt,
            tuple(int(x) for x in arr.shape),
        )

    @classmethod
    def _from_parts(cls, data, tau, piv, m, n, pivoted, full, info, ws, dtype):
        obj = cls.__new__(cls)
        obj._init_from_parts(
            np.ascontiguousarray(data),
            np.asarray(tau, dtype=dtype),
            np.asarray(piv, dtype=np.intp),
            m,
            n,
            pivoted,
            full,
            info,
            ws,
            dtype,
            (m, n),
        )
        return obj

    def _init_from_parts(
        self, data, tau, piv, m, n, pivoted, full, info, ws, dtype, shape
    ):
        self._data = data
        self._tau = tau
        self._piv = piv
        self._m = m
        self._n = n
        self._pivoted = pivoted
        self._full = full
        self.info = info
        self._workspace = ws
        self._dtype = dtype
        self._shape = shape

    @property
    def factors(self):
        return result_array(self._data.copy(order="C"))

    @property
    def tau(self):
        return self._tau.copy()

    @property
    def p(self):
        """0-based column permutation (identity when unpivoted)."""
        return self._piv.copy()

    perm = p

    @property
    def pivoted(self):
        return self._pivoted

    @property
    def full(self):
        return self._full

    @property
    def R(self):
        """Upper-triangular factor, ``k x n`` with ``k = min(m, n)``; with
        ``full=True`` it is ``m x n`` (zero rows below ``k``) so ``Q @ R``
        conforms."""
        k = min(self._m, self._n)
        rows = self._m if self._full else k
        R = np.zeros((rows, self._n), dtype=self._dtype, order="C")
        R[:k, :] = np.triu(self._data[:k, :])
        return result_array(R)

    @property
    def Q(self):
        k = min(self._m, self._n)
        cols = self._m if self._full else k
        Q = np.eye(self._m, cols, dtype=self._dtype, order="C")
        for idx in range(k - 1, -1, -1):
            _apply_qr_reflector(Q, idx, self._data, self._tau)
        return result_array(np.ascontiguousarray(Q))

    def _apply_qh(self, work):
        k = min(self._m, self._n)
        for idx in range(k):
            _apply_qr_reflector(work, idx, self._data, self._tau)

    def _apply_q(self, work):
        k = min(self._m, self._n)
        for idx in range(k - 1, -1, -1):
            _apply_qr_reflector(work, idx, self._data, self._tau)

    def _solve_work(self, work, ws, threads, trans="N"):
        m, n = self._m, self._n
        op = parse_op(trans)
        if op == OP_J:
            if not np.iscomplexobj(self._data):
                return self._solve_work(work, ws, threads, "N")
            # conj(A) x = b  <=>  A conj(x) = conj(b) (also in the least-squares
            # sense, since conjugation preserves norms).
            work = self._solve_work(np.conjugate(work), ws, threads, "N")
            return np.conjugate(work)
        if op == OP_N:
            if m < n:
                raise DimensionMismatch(
                    f"QR solve requires rows >= cols, got shape {self._shape}"
                )
            self._apply_qh(work)
            top = work[:n, :]
            r = self._data[:n, :n]
            _tri_solve(ws, r, top, upper=True, op_a=OP_N, unit=False, threads=threads)
            k = n
            if self._pivoted:
                tmp = np.empty((k, work.shape[1]), dtype=self._dtype, order="C")
                tmp[self._piv[:k], :] = work[:k, :]
                work[:k, :] = tmp
            return work
        if m != n:
            raise DimensionMismatch(
                f"transposed QR solves require a square factor, got shape {self._shape}"
            )
        conj_hack = op == OP_T
        if conj_hack:
            work = np.conjugate(work)
        # A P = Q R, so A^H x = b  <=>  R^H (Q^H x) = P^T b = b[p]; x = Q y.
        if self._pivoted:
            work[:n, :] = work[self._piv[:n], :]
        r = self._data[:n, :n]
        _tri_solve(ws, r, work, upper=True, op_a=OP_C, unit=False, threads=threads)
        self._apply_q(work)
        if conj_hack:
            work = np.conjugate(work)
        return work

    def solve(self, b, *, trans="N", threads=None, workspace=None):
        parse_op(trans)
        ws = resolve_workspace(workspace or self._workspace, self._dtype)
        threads = check_threads(threads)
        m, n = self._m, self._n
        untransposed = self._untransposed(trans)
        if untransposed and m < n:
            raise DimensionMismatch(
                f"QR solve requires rows >= cols, got shape {self._shape}"
            )
        if not untransposed and m != n:
            raise DimensionMismatch(
                f"transposed QR solves require a square factor, got shape {self._shape}"
            )
        work, is_vec, _ = _normalize_rhs(b, self._dtype, m)
        work = self._solve_work(work, ws, threads, trans)
        return _extract_result(work, n if untransposed else m, is_vec)

    def _untransposed(self, trans):
        # 'J' (conj(A) x = b) has the shape of the plain solve.
        op = parse_op(trans)
        return op in (OP_N, OP_J)

    def ldiv(self, x, *, out=None, trans="N", threads=None, workspace=None):
        parse_op(trans)
        ws = resolve_workspace(workspace or self._workspace, self._dtype)
        threads = check_threads(threads)
        m, n = self._m, self._n
        untransposed = self._untransposed(trans)
        if untransposed and m < n:
            raise DimensionMismatch(
                f"QR solve requires rows >= cols, got shape {self._shape}"
            )
        if not untransposed and m != n:
            raise DimensionMismatch(
                f"transposed QR solves require a square factor, got shape {self._shape}"
            )
        work, is_vec, _ = _normalize_rhs(x, self._dtype, m)
        work = self._solve_work(work, ws, threads, trans)
        target = _ldiv_target(x, out, self._dtype)
        _copy_back_rhs(target, work, n if untransposed else m)
        return target

    def reconstruct(self):
        from .linalg import matmul

        m, n = self._m, self._n
        k = min(m, n)
        Q = np.eye(m, k, dtype=self._dtype, order="C")
        for idx in range(k - 1, -1, -1):
            _apply_qr_reflector(Q, idx, self._data, self._tau)
        R = np.triu(self._data[:k, :])
        A = matmul(Q, R)
        if self._pivoted:
            out = np.empty((m, n), dtype=self._dtype, order="C")
            out[:, self._piv] = A
            return result_array(out)
        return result_array(np.ascontiguousarray(A))

    def det(self):
        m, n = self._m, self._n
        if m != n:
            raise DimensionMismatch(
                f"QR determinant requires a square factor, got shape {self._shape}"
            )
        d = np.asarray(1, dtype=self._dtype)
        neg = False
        for i in range(n):
            d = d * self._data[i, i]
            if self._tau[i] != 0:
                neg = not neg
        if self._pivoted:
            p = self._piv
            parity = 0
            for i in range(p.size):
                for j in range(i + 1, p.size):
                    if p[i] > p[j]:
                        parity ^= 1
            if parity:
                neg = not neg
        if neg:
            d = -d
        return np.asarray(d, dtype=self._dtype)[()]


class LQFactor(_FactorBase):
    """LQ factorization ``A = L @ Q`` (computed from the QR of ``A.H``)."""

    kind = "lq"

    def __init__(self, a, *, threads=None, workspace=None, dtype=None):
        dt, arr, _ = _prepare_factor_input(a, dtype=dtype)
        ws = resolve_workspace(workspace, dt)
        threads = check_threads(threads)
        m, n = int(arr.shape[0]), int(arr.shape[1])
        At = np.ascontiguousarray(np.conjugate(arr.T))
        raw, tau, piv, info = _capi.qr_factor(ws, At, pivot=False, threads=threads)
        data = np.ascontiguousarray(raw)
        k = min(m, n)
        self._dtype = dt
        self._shape = (m, n)
        self._m = m
        self._n = n
        self._qr = QRFactor._from_parts(
            data,
            tau,
            piv,
            n,
            m,
            False,
            True,
            int(info),
            ws,
            dt,
        )
        self.info = int(info)
        self._workspace = ws

    @property
    def factors(self):
        return self._qr.factors

    @property
    def qr(self):
        return self._qr

    @property
    def L(self):
        m, n = self._m, self._n
        k = min(m, n)
        R = np.triu(self._qr._data[:k, :])
        L = np.conjugate(R.T)
        return result_array(np.ascontiguousarray(L))

    @property
    def Q(self):
        m, n = self._m, self._n
        k = min(m, n)
        Qt = self._qr.Q  # n x n (full)
        Q = np.conjugate(Qt).T[:k, :]
        return result_array(np.ascontiguousarray(Q))

    def _solve_impl(self, b_work, ws, threads):
        m, n = self._m, self._n
        if m > n:
            raise DimensionMismatch(
                f"LQ solve requires rows <= cols, got shape {self._shape}"
            )
        nrhs = b_work.shape[1]
        work = np.zeros((n, nrhs), dtype=self._dtype, order="C")
        work[:m, :] = b_work
        # L is the m x m lower triangular factor (m <= n).
        k = min(m, n)
        R = np.triu(self._qr._data[:k, :][:, :k])
        Lmat = np.conjugate(R.T)
        # Solve L y = b using L lower directly.
        _tri_solve(
            ws, Lmat, work[:m, :], upper=False, op_a=OP_N, unit=False, threads=threads
        )
        # x = Q.H y = Q_t [y; 0], via reversed reflectors of the QR of A^H.
        for idx in range(k - 1, -1, -1):
            _apply_qr_reflector(work, idx, self._qr._data, self._qr._tau)
        return work

    def _solve_transposed(self, op, b, ws, threads):
        m, n = self._m, self._n
        if m != n:
            raise DimensionMismatch(
                f"transposed LQ solves require a square factor, got shape {self._shape}"
            )
        A = self.reconstruct()
        if op == OP_T:
            M = np.ascontiguousarray(np.asarray(A).T)
        elif op == OP_C:
            M = np.ascontiguousarray(np.asarray(A).conj().T)
        elif op == OP_J:
            M = np.ascontiguousarray(np.asarray(A).conj())
        else:
            raise AssertionError("unreachable")
        F = LUFactor(M, threads=threads, workspace=ws)
        return F.solve(b, threads=threads, workspace=ws)

    def solve(self, b, *, trans="N", threads=None, workspace=None):
        parse_op(trans)
        ws = resolve_workspace(workspace or self._workspace, self._dtype)
        threads = check_threads(threads)
        m, n = self._m, self._n
        op = parse_op(trans)
        if op != OP_N:
            return self._solve_transposed(op, b, ws, threads)
        if m > n:
            raise DimensionMismatch(
                f"LQ solve requires rows <= cols, got shape {self._shape}"
            )
        work, is_vec, _ = _normalize_rhs(b, self._dtype, m)
        work = self._solve_impl(work, ws, threads)
        return _extract_result(work, n, is_vec)

    def ldiv(self, x, *, out=None, trans="N", threads=None, workspace=None):
        parse_op(trans)
        ws = resolve_workspace(workspace or self._workspace, self._dtype)
        threads = check_threads(threads)
        m, n = self._m, self._n
        op = parse_op(trans)
        target = _ldiv_target(x, out, self._dtype)
        if op != OP_N:
            result = self._solve_transposed(op, x, ws, threads)
            np.copyto(to_numpy(target), np.asarray(result))
            return target
        if m > n:
            raise DimensionMismatch(
                f"LQ solve requires rows <= cols, got shape {self._shape}"
            )
        work, is_vec, _ = _normalize_rhs(x, self._dtype, n)
        work = self._solve_impl(work[:m, :], ws, threads)
        _copy_back_rhs(target, work, n)
        return target

    def reconstruct(self):
        from .linalg import matmul

        return matmul(self.L, self.Q)

    def det(self):
        m, n = self._m, self._n
        if m != n:
            raise DimensionMismatch(
                f"LQ determinant requires a square factor, got shape {self._shape}"
            )
        L = self.L
        d = np.asarray(1, dtype=self._dtype)
        neg = False
        for i in range(n):
            d = d * L[i, i]
            if self._qr._tau[i] != 0:
                neg = not neg
        if neg:
            d = -d
        return np.asarray(d, dtype=self._dtype)[()]


def _eigen_input(a, uplo, hermitian, dtype):
    """Prepare an eigen input and decide between the Hermitian and general paths."""
    if hermitian is not None and not isinstance(hermitian, (bool, np.bool_)):
        raise TypeError(f"hermitian must be None, True or False, got {hermitian!r}")
    dt, arr, struct = _prepare_factor_input(a, dtype=dtype)
    if arr.shape[0] != arr.shape[1]:
        raise DimensionMismatch(f"eigen input must be square, got shape {arr.shape}")
    upper = parse_uplo(uplo) == "U"
    if struct is not None:
        from .structured import symmetric_like

        if symmetric_like(struct):
            upper = struct.uplo == "U"
            sym_view = bool(getattr(struct, "hermitian", False)) or not np.iscomplexobj(
                arr
            )
            if hermitian is None:
                hermitian = sym_view
            elif hermitian and not sym_view:
                # A complex Symmetric view mirrors its triangle without
                # conjugation; the Hermitian solver would silently read it
                # as conj-mirrored and return a wrong decomposition.
                raise ValueError(
                    "hermitian=True on a complex Symmetric (non-Hermitian) view; "
                    "use hermitian=False or a Hermitian view"
                )
    return dt, arr, upper, bool(hermitian)


class EigenFactor(_FactorBase):
    """Eigendecomposition ``A @ vectors == vectors @ diag(values)``.

    Symmetric/Hermitian inputs (``Symmetric``/``Hermitian`` views, packed
    symmetric/Hermitian matrices, or ``hermitian=True``) give real ascending
    eigenvalues and orthonormal eigenvectors; other inputs use the general
    solver and give complex eigenpairs.
    """

    kind = "eigen"

    def __init__(
        self,
        a,
        *,
        uplo="U",
        hermitian=None,
        vectors=True,
        threads=None,
        workspace=None,
        dtype=None,
    ):
        dt, arr, upper, herm = _eigen_input(a, uplo, hermitian, dtype)
        ws = resolve_workspace(workspace, dt)
        threads = check_threads(threads)
        if herm:
            values, vecs, info = _capi.eigen_sym(
                ws,
                arr,
                upper=upper,
                herm=True,
                vectors=bool(vectors),
                threads=threads,
            )
        else:
            values, vecs, info = _capi.eigen_general(
                ws, arr, vectors=bool(vectors), threads=threads
            )
        self._values = values
        self._vectors = None if vecs is None else np.ascontiguousarray(vecs)
        self._hermitian = herm
        self.info = int(info)
        self._workspace = ws
        self._dtype = dt
        self._shape = (int(arr.shape[0]), int(arr.shape[1]))

    @property
    def values(self):
        """Eigenvalues (real ascending if Hermitian, complex otherwise)."""
        return result_array(self._values.copy())

    @property
    def vectors(self):
        """Eigenvectors as columns, row-major."""
        if self._vectors is None:
            raise ValueError("eigenvectors were not computed (vectors=False)")
        return result_array(self._vectors.copy())

    @property
    def hermitian(self):
        return self._hermitian

    def __iter__(self):
        """Unpack as ``values, vectors = F``."""
        yield self.values
        yield self.vectors

    def reconstruct(self):
        from .linalg import matmul, solve

        V = self._vectors
        if V is None:
            raise ValueError("eigenvectors were not computed (vectors=False)")
        VD = V * self._values[np.newaxis, :]
        if self._hermitian:
            return matmul(VD, np.conjugate(V).T)
        # A = V D V^-1, so A^T solves V^T X = (V D)^T.
        return result_array(np.ascontiguousarray(np.asarray(solve(V.T, VD.T)).T))


class SVDFactor(_FactorBase):
    """Singular value decomposition ``A == U @ diag(S) @ Vt`` (``S`` descending).

    Thin factors by default (``U`` is ``m x k``, ``Vt`` is ``k x n`` with
    ``k = min(m, n)``); ``full=True`` gives square orthogonal/unitary factors.
    """

    kind = "svd"

    def __init__(
        self, a, *, full=False, vectors=True, threads=None, workspace=None, dtype=None
    ):
        dt, arr, _ = _prepare_factor_input(a, dtype=dtype)
        ws = resolve_workspace(workspace, dt)
        threads = check_threads(threads)
        U, S, Vt, info = _capi.svd_factor(
            ws, arr, full=bool(full), vectors=bool(vectors), threads=threads
        )
        self._U = None if U is None else np.ascontiguousarray(U)
        self._S = S
        self._Vt = None if Vt is None else np.ascontiguousarray(Vt)
        self._full = bool(full)
        self.info = int(info)
        self._workspace = ws
        self._dtype = dt
        self._shape = (int(arr.shape[0]), int(arr.shape[1]))

    def _need(self, x):
        if x is None:
            raise ValueError("singular vectors were not computed (vectors=False)")
        return x

    @property
    def U(self):
        """Left singular vectors, row-major."""
        return result_array(self._need(self._U).copy())

    @property
    def S(self):
        """Singular values, descending."""
        return result_array(self._S.copy())

    @property
    def Vt(self):
        """Adjoint of the right singular vectors, row-major."""
        return result_array(self._need(self._Vt).copy())

    @property
    def V(self):
        """Right singular vectors (``Vt.conj().T``), row-major."""
        return result_array(np.ascontiguousarray(np.conjugate(self._need(self._Vt)).T))

    @property
    def full(self):
        return self._full

    def __iter__(self):
        """Unpack as ``U, S, Vt = F``."""
        yield self.U
        yield self.S
        yield self.Vt

    def reconstruct(self):
        from .linalg import matmul

        U = self._need(self._U)
        Vt = self._need(self._Vt)
        k = self._S.shape[0]
        return matmul(U[:, :k] * self._S[np.newaxis, :].astype(self._dtype), Vt[:k, :])


class TriangularFactor(_FactorBase):
    """Factor wrapper returned by :func:`factorize` for triangular views."""

    kind = "triangular"

    def __init__(self, view):
        from .structured import PackedTriangular, Triangular

        if not isinstance(view, (Triangular, PackedTriangular)):
            raise TypeError("TriangularFactor requires a triangular view")
        self.view = view
        self._shape = view.shape
        self._dtype = np.dtype(view.dtype)
        self.info = 0
        self._workspace = None

    @property
    def factors(self):
        return result_array(self.view.to_numpy())

    @property
    def triangular(self):
        return self.view

    @property
    def L(self):
        arr = self.view.to_numpy()
        return result_array(np.ascontiguousarray(np.tril(arr)))

    @property
    def U(self):
        arr = self.view.to_numpy()
        return result_array(np.ascontiguousarray(np.triu(arr)))

    def solve(self, b, *, trans="N", threads=None, workspace=None):
        from .linalg import _structured_triangular_solve

        return _structured_triangular_solve(
            self.view, b, trans=trans, threads=threads, workspace=workspace
        )

    def ldiv(self, x, *, out=None, trans="N", threads=None, workspace=None):
        from .linalg import _structured_triangular_ldiv

        return _structured_triangular_ldiv(
            self.view, x, out=out, trans=trans, threads=threads, workspace=workspace
        )

    def reconstruct(self):
        return result_array(self.view.to_numpy())

    def det(self):
        arr = self.view.to_numpy()
        d = np.asarray(1, dtype=self._dtype)
        for i in range(self._shape[0]):
            d = d * arr[i, i]
        return np.asarray(d, dtype=self._dtype)[()]


def _check_sparse_options(dtype, workspace, threads):
    if workspace is not None:
        resolve_workspace(workspace, dtype)
    if threads is not None:
        check_threads(threads)


class _SparseFactorBase(_FactorBase):
    """Base class for sparse direct factorizations owning a C handle."""

    kind = "sparse"

    def _init_sparse(self, csc, typ, handle, info, kind):
        self._dtype = csc.dtype
        self._shape = (int(csc.rows), int(csc.cols))
        self._rows = int(csc.rows)
        self._cols = int(csc.cols)
        self._type = typ
        self._handle = int(handle)
        self._closed = False
        self._lock = threading.RLock()
        self.kind = kind
        self.info = int(info)

    @property
    def rows(self):
        return self._rows

    @property
    def cols(self):
        return self._cols

    @property
    def closed(self):
        return self._closed

    def _check_open(self):
        if getattr(self, "_closed", True) or not getattr(self, "_handle", 0):
            raise InvalidArgument("the sparse factor is closed")

    def close(self):
        """Release the underlying C factor handle (idempotent)."""
        lock = getattr(self, "_lock", None)
        if lock is None:
            return
        with lock:
            if self._closed:
                return
            handle = self._handle
            self._handle = 0
            self._closed = True
        if handle:
            try:
                _capi.sparse_factor_free(self._type, handle)
            except Exception:
                pass

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        try:
            handle = getattr(self, "_handle", 0)
            if handle and not getattr(self, "_closed", True):
                self.close()
        except Exception:
            pass

    def __repr__(self):
        state = ", closed=True" if self._closed else ""
        return (
            f"{type(self).__name__}(shape={self._shape}, "
            f"dtype={self._dtype.name}, info={self.info}{state})"
        )

    def _columns(self, arr, length, what, writable):
        """Contiguous column views of a 1-D/2-D array (never copies).

        The sparse solve ABI takes contiguous vectors, so each column must be
        contiguous (a 1-D contiguous vector, or a 2-D array with unit row
        stride such as Fortran order); anything else raises.
        """
        if arr.ndim not in (1, 2):
            raise ValueError("right-hand side must be a vector or a 2-D matrix")
        if arr.shape[0] != length:
            raise ValueError(f"{what} has {arr.shape[0]} rows, expected {length}")
        _capi._check_native_aligned(arr, writable, what)
        item = arr.dtype.itemsize
        if arr.size and arr.shape[0] > 1 and arr.strides[0] != item:
            hint = (
                "np.ascontiguousarray(b)" if arr.ndim == 1 else "np.asfortranarray(b)"
            )
            raise InvalidArgument(
                f"sparse solve: {what} has row stride {arr.strides[0]} bytes, but "
                "the sparse solve ABI needs contiguous columns and Jabr never "
                f"copies silently; pass {hint} explicitly"
                + (" and copy the result back" if writable else "")
            )
        if arr.ndim == 1:
            return [arr]
        return [arr[:, j] for j in range(arr.shape[1])]

    def _rhs(self, b):
        """``b`` as an array of the factor dtype (a list or another dtype is
        converted into a new array, the layout of a caller array is kept)."""
        arr = to_numpy(b)
        if arr is None:
            raise TypeError("right-hand side cannot be None")
        if isinstance(b, (list, tuple)) or arr.dtype != self._dtype:
            if arr.dtype.kind == "c" and self._dtype.kind != "c":
                raise TypeError(
                    f"cannot solve a complex right-hand side with a {self._dtype} "
                    "factor"
                )
            arr = _capi_native(arr)
            arr = np.asarray(arr, dtype=self._dtype, order="F")
            if arr.ndim == 2 and not arr.flags.f_contiguous:
                arr = np.asfortranarray(arr)
        return arr

    def _solve_into(self, b, dest):
        bcols = self._columns(b, self._rows, "right-hand side", False)
        if dest.ndim != b.ndim or (b.ndim == 2 and dest.shape[1] != b.shape[1]):
            raise ValueError("out must have the right-hand side's shape")
        dcols = self._columns(dest, dest.shape[0], "out", True)
        with self._lock:
            self._check_open()
            if self._cols:
                for bc, xc in zip(bcols, dcols):
                    _capi.sparse_factor_solve(
                        self._type, self._handle, bc, xc[: self._cols]
                    )

    def solve(self, b, *, trans="N", workspace=None, threads=None):
        if parse_op(trans) != OP_N:
            raise NotImplementedError("sparse factor solves only support trans='N'")
        _check_sparse_options(self._dtype, workspace, threads)
        arr = self._rhs(b)
        shape = (self._cols,) if arr.ndim == 1 else (self._cols, arr.shape[1])
        # A new result: column-major so each solution column is contiguous.
        dest = np.empty(shape, dtype=self._dtype, order="F")
        self._solve_into(arr, dest)
        return result_array(dest)

    def ldiv(self, x, *, out=None, trans="N", workspace=None, threads=None):
        if parse_op(trans) != OP_N:
            raise NotImplementedError("sparse factor solves only support trans='N'")
        _check_sparse_options(self._dtype, workspace, threads)
        target = _ldiv_target(x, out, self._dtype)
        dest = to_numpy(target)
        if dest is None or not isinstance(dest, np.ndarray):
            raise TypeError("right-hand side must be a NumPy-compatible array")
        if not dest.flags.writeable:
            raise ValueError("in-place solve requires a writable right-hand side")
        if dest.dtype != self._dtype:
            raise InvalidArgument(
                f"ldiv: out has dtype {dest.dtype} but the solution has dtype "
                f"{self._dtype}; Jabr never casts results. Pass an out of dtype "
                f"{self._dtype.name!r}"
            )
        arr = self._rhs(x)
        if out is None and self._rows != self._cols:
            raise InvalidArgument(
                "ldiv: an in-place solve of a non-square sparse QR would need a "
                "temporary (the solution is shorter than x) and Jabr never copies "
                "silently; pass out= (the solution fills its first cols rows) or "
                "use solve()"
            )
        if out is not None and np.shares_memory(dest, arr):
            raise InvalidArgument(
                "ldiv: out overlaps x; pass out=None to solve in place or a "
                "separate out array (Jabr never copies silently)"
            )
        self._solve_into(arr, dest)
        return target


class SparseCholeskyFactor(_SparseFactorBase):
    """Sparse Cholesky factorization ``A = L @ L.H`` from CSC input.

    Only the lower triangle (diagonal included) of ``a`` is read;
    strictly-upper entries are ignored.
    """

    kind = "sparse_cholesky"

    def __init__(self, a, *, check=True, workspace=None, threads=None, dtype=None):
        csc = _prepare_sparse(a, dtype=dtype)
        if csc.rows != csc.cols:
            raise DimensionMismatch(
                f"Sparse Cholesky input must be square, got shape {csc.shape}"
            )
        _check_sparse_options(csc.dtype, workspace, threads)
        typ = loaded_library().get_type(csc.dtype)
        handle, info = _capi.sparse_cholesky_factor(typ, csc, check=bool(check))
        try:
            self._init_sparse(csc, typ, handle, info, self.kind)
        except Exception:
            _capi.sparse_factor_free(typ, handle)
            raise
        self.check = bool(check)


class SparseLDLTFactor(_SparseFactorBase):
    """Sparse unpivoted LDLT factorization ``A = L D L.H`` from CSC input.

    Only the lower triangle (diagonal included) of ``a`` is read;
    strictly-upper entries are ignored.
    """

    kind = "sparse_ldlt"

    def __init__(self, a, *, workspace=None, threads=None, dtype=None):
        csc = _prepare_sparse(a, dtype=dtype)
        if csc.rows != csc.cols:
            raise DimensionMismatch(
                f"Sparse LDLT input must be square, got shape {csc.shape}"
            )
        _check_sparse_options(csc.dtype, workspace, threads)
        typ = loaded_library().get_type(csc.dtype)
        handle, info = _capi.sparse_ldlt_factor(typ, csc)
        try:
            self._init_sparse(csc, typ, handle, info, self.kind)
        except Exception:
            _capi.sparse_factor_free(typ, handle)
            raise


class SparseLUFactor(_SparseFactorBase):
    """Sparse LU factorization with partial pivoting from CSC input."""

    kind = "sparse_lu"

    def __init__(self, a, *, workspace=None, threads=None, dtype=None):
        csc = _prepare_sparse(a, dtype=dtype)
        if csc.rows != csc.cols:
            raise DimensionMismatch(
                f"Sparse LU input must be square, got shape {csc.shape}"
            )
        _check_sparse_options(csc.dtype, workspace, threads)
        typ = loaded_library().get_type(csc.dtype)
        handle, info = _capi.sparse_lu_factor(typ, csc)
        try:
            self._init_sparse(csc, typ, handle, info, self.kind)
        except Exception:
            _capi.sparse_factor_free(typ, handle)
            raise


class SparseQRFactor(_SparseFactorBase):
    """Sparse Householder QR factorization from CSC input (``rows >= cols``)."""

    kind = "sparse_qr"

    def __init__(self, a, *, workspace=None, threads=None, dtype=None):
        csc = _prepare_sparse(a, dtype=dtype)
        if csc.rows < csc.cols:
            raise DimensionMismatch(
                f"Sparse QR requires rows >= cols, got shape {csc.shape}"
            )
        _check_sparse_options(csc.dtype, workspace, threads)
        typ = loaded_library().get_type(csc.dtype)
        handle, info = _capi.sparse_qr_factor(typ, csc)
        try:
            self._init_sparse(csc, typ, handle, info, self.kind)
        except Exception:
            _capi.sparse_factor_free(typ, handle)
            raise
