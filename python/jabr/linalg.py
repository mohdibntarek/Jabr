"""NumPy-style linear algebra on top of the Zig ``libjabr`` kernels.

Functions accept NumPy arrays and other common array-like objects, return
row-major arrays (``jabr.ndarray``, a viable ``numpy.ndarray`` subclass), and
use 0-based pivots/permutations throughout.  The module name mirrors
``numpy.linalg``; aliases such as ``jabr.matmul``, ``jabr.solve``,
``jabr.cholesky`` and ``jabr.qr`` are available at package level.
"""

from __future__ import annotations

import numpy as np

from . import _capi
from ._array import (
    asarray,
    prepare_operands,
    result_array,
    to_numpy,
)
from ._errors import DimensionMismatch
from ._lib import (
    OP_C,
    OP_N,
    OP_T,
    check_threads,
    normalize_dtype,
    resolve_workspace,
)
from ._util import parse_op, parse_uplo
from .factorizations import (
    CholeskyFactor,
    LDLTFactor,
    LQFactor,
    LUFactor,
    QRFactor,
)


def _matmul_2d(a, b, dtype, alpha=1, beta=0, out=None, threads=1, workspace=None):
    m, k = a.shape
    kb, n = b.shape
    if k != kb:
        raise DimensionMismatch(f"matmul dimension mismatch: ({m}, {k}) @ ({kb}, {n})")
    ws = resolve_workspace(workspace, dtype)
    threads = check_threads(threads)
    if out is None:
        target = (
            np.zeros((m, n), dtype=dtype, order="C")
            if beta != 0
            else np.empty((m, n), dtype=dtype, order="C")
        )
        finish = lambda: result_array(target)
        work = target
    else:
        target = to_numpy(out)
        if target is None or target.ndim != 2 or target.shape != (m, n):
            raise ValueError(f"out must have shape {(m, n)}")
        if not target.flags.writeable:
            raise ValueError("out array is read-only")
        need_temp = (
            target.dtype != dtype
            or not target.dtype.isnative
            or np.shares_memory(target, a)
            or np.shares_memory(target, b)
        )
        if not need_temp:
            work = target
            finish = lambda: (
                out if isinstance(out, np.ndarray) else result_array(target)
            )
        else:
            work = np.empty((m, n), dtype=dtype, order="C")
            if beta != 0:
                np.copyto(work, target)

            def finish():
                np.copyto(target, work)
                return out if isinstance(out, np.ndarray) else result_array(target)

    _capi.gemm(
        ws,
        work,
        a,
        b,
        alpha,
        beta,
        op_a=OP_N,
        op_b=OP_N,
        threads=threads,
    )
    return finish()


def _matmul_1d_2d(a, b, dtype, alpha=1, out=None, threads=1, workspace=None):
    # a is 1-D length k, b is (k, n): result_j = sum_i a_i b[i, j]
    k = a.shape[0]
    if b.shape[0] != k:
        raise DimensionMismatch(f"matmul dimension mismatch: ({k},) @ {b.shape}")
    n = b.shape[1]
    ws = resolve_workspace(workspace, dtype)
    y = np.zeros(n, dtype=dtype, order="C")
    if alpha != 1:
        x = np.asarray(a, dtype=dtype) * dtype.type(alpha)
    else:
        x = np.asarray(a, dtype=dtype)
    _capi.gemv(ws, b, x, y, 1, 0, op_a=OP_T)
    if out is not None:
        target = to_numpy(out)
        if target.shape != (n,):
            raise ValueError(f"out must have shape {(n,)}")
        np.copyto(target, y)
        return target if isinstance(out, np.ndarray) else result_array(target)
    return result_array(y)


def _matmul_2d_1d(a, b, dtype, alpha=1, out=None, threads=1, workspace=None):
    # a is (m, k), b is 1-D length k: result_i = sum_j a[i, j] b_j
    m, k = a.shape
    if b.shape[0] != k:
        raise DimensionMismatch(
            f"matmul dimension mismatch: {a.shape} @ ({b.shape[0]},)"
        )
    ws = resolve_workspace(workspace, dtype)
    y = np.zeros(m, dtype=dtype, order="C")
    x = np.asarray(b, dtype=dtype)
    if alpha != 1:
        x = x * dtype.type(alpha)
    _capi.gemv(ws, a, x, y, 1, 0, op_a=OP_N)
    if out is not None:
        target = to_numpy(out)
        if target.shape != (m,):
            raise ValueError(f"out must have shape {(m,)}")
        np.copyto(target, y)
        return target if isinstance(out, np.ndarray) else result_array(target)
    return result_array(y)


def matmul(
    a, b, out=None, *, alpha=1, beta=0, threads=None, workspace=None, dtype=None
):
    """Matrix product ``alpha * a @ b + beta * out`` using Zig GEMM/GEMV.

    Supports the same 1-D/2-D shape rules as ``numpy.matmul`` plus batched
    broadcasting over leading dimensions (each 2-D slice runs on libjabr).
    ``out``, when supplied, is updated in place and returned.
    """
    a_dt, b_dt = to_numpy(a), to_numpy(b)
    if a_dt is None or b_dt is None:
        raise TypeError("matmul() cannot use None")
    if isinstance(alpha, complex) or isinstance(beta, complex):
        from ._lib import promote_complex_scalar

        dt = prepare_operands(a_dt, b_dt, dtype=dtype)[0]
        dt = promote_complex_scalar(dt, alpha)
        dt = promote_complex_scalar(dt, beta)
        _, [aa, bb] = prepare_operands(a_dt, b_dt, dtype=dt)
        alpha = np.asarray(alpha, dtype=dt)[()]
        beta = np.asarray(beta, dtype=dt)[()]
    else:
        dt, [aa, bb] = prepare_operands(a_dt, b_dt, dtype=dtype)
    threads = check_threads(threads)
    if aa.ndim == 0 or bb.ndim == 0:
        raise ValueError("matmul: input operands must have at least one dimension")
    if aa.ndim == 1 and bb.ndim == 1:
        if aa.shape[0] != bb.shape[0]:
            raise DimensionMismatch(
                f"matmul dimension mismatch: {aa.shape} @ {bb.shape}"
            )
        ws = resolve_workspace(workspace, dt)
        value = _capi.dot(ws, aa, bb, conjugate=False) * dt.type(alpha)
        if out is not None:
            target = to_numpy(out)
            if target.shape != ():
                raise ValueError("out must be a scalar array for 1-D @ 1-D")
            target[...] = value
            return target if isinstance(out, np.ndarray) else result_array(target)
        return value
    if aa.ndim == 1 and bb.ndim == 2:
        if beta != 0 and out is not None:
            raise ValueError("beta cannot be combined with out for vector @ matrix")
        if beta != 0 and out is None:
            pass
        return _matmul_1d_2d(
            aa, bb, dt, alpha=alpha, out=out, threads=threads, workspace=workspace
        )
    if aa.ndim == 2 and bb.ndim == 1:
        return _matmul_2d_1d(
            aa, bb, dt, alpha=alpha, out=out, threads=threads, workspace=workspace
        )
    if aa.ndim == 2 and bb.ndim == 2:
        return _matmul_2d(
            aa,
            bb,
            dt,
            alpha=alpha,
            beta=beta,
            out=out,
            threads=threads,
            workspace=workspace,
        )
    # Batched matmul: broadcast leading dimensions and loop over 2-D slices.
    if aa.ndim < 2 or bb.ndim < 2:
        raise ValueError("matmul: batched inputs must have at least 2 dimensions")
    try:
        batch = np.broadcast_shapes(aa.shape[:-2], bb.shape[:-2])
    except ValueError as exc:
        raise DimensionMismatch(
            f"matmul batch dimensions do not broadcast: {exc}"
        ) from None
    a_exp = np.broadcast_to(aa, batch + aa.shape[-2:])
    b_exp = np.broadcast_to(bb, batch + bb.shape[-2:])
    m, k = a_exp.shape[-2:]
    kb, n = b_exp.shape[-2:]
    if k != kb:
        raise DimensionMismatch(f"matmul dimension mismatch: ({m}, {k}) @ ({kb}, {n})")
    if out is None:
        result = np.empty(batch + (m, n), dtype=dt, order="C")
        if beta != 0:
            result.fill(0)
    else:
        target = to_numpy(out)
        if target.shape != batch + (m, n):
            raise ValueError(f"out must have shape {batch + (m, n)}")
        if not target.flags.writeable:
            raise ValueError("out array is read-only")
        result = np.array(target, dtype=dt, order="C", copy=True)
    for idx in np.ndindex(*batch):
        a_slice = a_exp[idx]
        b_slice = b_exp[idx]
        if not a_slice.flags.c_contiguous or not a_slice.flags.f_contiguous:
            a_slice = np.ascontiguousarray(a_slice)
        if not b_slice.flags.c_contiguous or not b_slice.flags.f_contiguous:
            b_slice = np.ascontiguousarray(b_slice)
        r = _matmul_2d(
            a_slice,
            b_slice,
            dt,
            alpha=alpha,
            beta=beta if out is not None else 0,
            out=result[idx] if out is not None else None,
            threads=threads,
            workspace=workspace,
        )
        if out is None:
            result[idx] = r
    if out is not None:
        np.copyto(to_numpy(out), result)
        return out if isinstance(out, np.ndarray) else result_array(result)
    return result_array(result)


def dot(a, b, out=None):
    """NumPy-style dot product (no conjugation), using Zig dotu/GEMM."""
    a_np, b_np = to_numpy(a), to_numpy(b)
    if a_np is None or b_np is None:
        raise TypeError("dot() cannot use None")
    if a_np.ndim == 1 and b_np.ndim == 1:
        dt, [aa, bb] = prepare_operands(a_np, b_np)
        ws = resolve_workspace(None, dt)
        value = _capi.dot(ws, aa, bb, conjugate=False)
        if out is not None:
            target = to_numpy(out)
            target[...] = value
            return target if isinstance(out, np.ndarray) else result_array(target)
        return value
    if a_np.ndim <= 2 and b_np.ndim <= 2:
        return matmul(a_np, b_np, out=out)
    return result_array(np.ascontiguousarray(np.dot(a_np, b_np)))


def vdot(a, b, out=None):
    """NumPy-style vdot: conjugate the first argument, flatten both."""
    a_np, b_np = to_numpy(a), to_numpy(b)
    if a_np is None or b_np is None:
        raise TypeError("vdot() cannot use None")
    a_flat = np.ascontiguousarray(a_np).reshape(-1)
    b_flat = np.ascontiguousarray(b_np).reshape(-1)
    if a_flat.size != b_flat.size:
        raise DimensionMismatch(
            f"vdot dimension mismatch: {a_np.shape} vs {b_np.shape}"
        )
    dt, [aa, bb] = prepare_operands(a_flat, b_flat)
    ws = resolve_workspace(None, dt)
    value = _capi.dot(ws, aa, bb, conjugate=True)
    if out is not None:
        target = to_numpy(out)
        target[...] = value
        return target if isinstance(out, np.ndarray) else result_array(target)
    return value


def outer(a, b, out=None):
    """Outer product ``a[:, None] * b[None, :]`` computed via Zig GER."""
    a_np, b_np = to_numpy(a), to_numpy(b)
    if a_np is None or b_np is None:
        raise TypeError("outer() cannot use None")
    a_flat = a_np.reshape(-1)
    b_flat = b_np.reshape(-1)
    dt, [aa, bb] = prepare_operands(a_flat, b_flat)
    m, n = aa.shape[0], bb.shape[0]
    ws = resolve_workspace(None, dt)
    c = np.zeros((m, n), dtype=dt, order="C")
    _capi.ger(ws, c, aa, bb, dt.type(1), conj_y=False)
    if out is not None:
        target = to_numpy(out)
        if target.shape != (m, n):
            raise ValueError(f"out must have shape {(m, n)}")
        np.copyto(target, c)
        return target if isinstance(out, np.ndarray) else result_array(target)
    return result_array(c)


def norm(x, ord=None, axis=None, keepdims=False):
    """Vector/matrix norm using Zig ``nrm2`` where NumPy semantics agree.

    ``ord=None`` or ``2`` on vectors and ``ord='fro'`` on matrices use the
    overflow-safe Zig Euclidean norm.  1 and infinity norms are computed with
    NumPy's elementwise reductions; orders requiring an SVD (spectral/nuclear
    matrix norms) are not implemented by Jabr.
    """
    arr = to_numpy(x)
    if arr is None:
        raise TypeError("norm() cannot use None")
    if axis is not None:
        # Let NumPy handle axis-wise norms (uses absolute-value reductions).
        if ord in (None, 2) and arr.dtype.kind in "fc":
            return np.linalg.norm(
                np.asarray(arr),
                ord=2 if axis is not None else None,
                axis=axis,
                keepdims=keepdims,
            )
        return np.linalg.norm(np.asarray(arr), ord=ord, axis=axis, keepdims=keepdims)
    if arr.ndim == 0:
        return np.abs(arr).item()
    if arr.ndim == 1:
        if ord in (None, 2):
            dt, [aa] = prepare_operands(arr)
            ws = resolve_workspace(None, dt)
            value = _capi.nrm2(ws, aa)
        elif ord == 1:
            value = np.sum(np.abs(arr))
        elif ord == np.inf:
            value = np.max(np.abs(arr)) if arr.size else 0.0
        elif ord == -np.inf:
            value = np.min(np.abs(arr)) if arr.size else 0.0
        else:
            value = np.linalg.norm(np.asarray(arr), ord=ord)
        return (
            np.asarray(
                value, dtype=arr.real.dtype if np.iscomplexobj(arr) else arr.dtype
            )[()]
            if not keepdims
            else np.asarray([value])
        )
    if arr.ndim == 2:
        if ord in (None, "fro", "f"):
            flat = np.ascontiguousarray(arr).reshape(-1)
            dt, [aa] = prepare_operands(flat)
            ws = resolve_workspace(None, dt)
            value = _capi.nrm2(ws, aa)
        elif ord == 1:
            value = np.max(np.sum(np.abs(arr), axis=0)) if arr.size else 0.0
        elif ord == np.inf:
            value = np.max(np.sum(np.abs(arr), axis=1)) if arr.size else 0.0
        elif ord in (-1, -np.inf):
            value = (
                np.min(np.sum(np.abs(arr), axis=0))
                if ord == -1
                else np.min(np.sum(np.abs(arr), axis=1))
            )
        else:
            raise NotImplementedError(
                f"matrix norm order {ord!r} needs an SVD, which Jabr does not implement"
            )
        return value
    raise ValueError("norm expects a vector or a 2-D matrix")


def solve(
    a,
    b,
    *,
    assume_a=None,
    lower=False,
    check=True,
    threads=None,
    workspace=None,
    dtype=None,
):
    """Solve ``a @ x = b`` (LU by default, Cholesky for ``assume_a='pos'``)."""
    a_np, b_np = to_numpy(a), to_numpy(b)
    if a_np is None or b_np is None:
        raise TypeError("solve() cannot use None")
    if b_np.ndim not in (1, 2):
        raise ValueError("b must be a vector or a 2-D matrix")
    if assume_a in (None, "gen", "general", "lu"):
        dt, [aa, bb] = prepare_operands(a_np, b_np, dtype=dtype)
        ws = resolve_workspace(workspace, dt)
        F = LUFactor(aa, check=check, threads=threads, workspace=ws, dtype=dt)
        return F.solve(bb, threads=threads, workspace=ws)
    if assume_a in ("pos", "positive definite", "positive", "cholesky", "spd"):
        dt, [aa, bb] = prepare_operands(a_np, b_np, dtype=dtype)
        ws = resolve_workspace(workspace, dt)
        uplo = "L" if lower else "U"
        F = CholeskyFactor(
            aa, uplo=uplo, check=check, threads=threads, workspace=ws, dtype=dt
        )
        return F.solve(bb, threads=threads, workspace=ws)
    raise ValueError(
        f"unsupported assume_a={assume_a!r}; use None/'gen' or 'pos'/'spd'"
    )


def inv(a, *, check=True, threads=None, workspace=None, dtype=None):
    """Matrix inverse via LU solve."""
    arr = to_numpy(a)
    if arr is None:
        raise TypeError("inv() cannot use None")
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise DimensionMismatch(f"inv requires a square matrix, got {arr.shape}")
    dt, [aa] = prepare_operands(arr, dtype=dtype)
    n = arr.shape[0]
    eye = np.eye(n, dtype=dt, order="C")
    F = LUFactor(aa, check=check, threads=threads, workspace=workspace, dtype=dt)
    return F.solve(eye, threads=threads, workspace=workspace)


def det(a, *, check=True, threads=None, workspace=None, dtype=None):
    """Determinant via LU factorization."""
    arr = to_numpy(a)
    if arr is None:
        raise TypeError("det() cannot use None")
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise DimensionMismatch(f"det requires a square matrix, got {arr.shape}")
    dt, [aa] = prepare_operands(arr, dtype=dtype)
    F = LUFactor(aa, check=check, threads=threads, workspace=workspace, dtype=dt)
    return F.det()


def slogdet(a, *, check=True, threads=None, workspace=None, dtype=None):
    """Sign and log-absolute-determinant via LU factorization."""
    arr = to_numpy(a)
    if arr is None:
        raise TypeError("slogdet() cannot use None")
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise DimensionMismatch(f"slogdet requires a square matrix, got {arr.shape}")
    dt, [aa] = prepare_operands(arr, dtype=dtype)
    F = LUFactor(aa, check=check, threads=threads, workspace=workspace, dtype=dt)
    diag = np.diag(F.factors)
    if np.any(diag == 0):
        sign = dt.type(0)
        return sign, np.asarray(-np.inf, dtype=aa.real.dtype)[()]
    logabs = np.sum(np.log(np.abs(diag)))
    prod = np.asarray(1, dtype=dt)
    for value in diag:
        prod = prod * value
    p = F.p
    parity = 0
    for i in range(p.size):
        for j in range(i + 1, p.size):
            if p[i] > p[j]:
                parity ^= 1
    if parity:
        prod = -prod
    if prod == 0:
        sign = dt.type(0)
    else:
        sign = prod / np.abs(prod)
    return sign, np.asarray(logabs, dtype=aa.real.dtype)[()]


def cholesky(
    a, lower=True, *, uplo="U", check=True, threads=None, workspace=None, dtype=None
):
    """Cholesky factor as an array (``L`` by default, or ``U = L.H``)."""
    F = CholeskyFactor(
        a,
        uplo=uplo,
        check=check,
        threads=threads,
        workspace=workspace,
        dtype=dtype,
    )
    return F.L if lower else F.U


def qr(a, mode="reduced", *, pivot=False, threads=None, workspace=None, dtype=None):
    """QR factorization returning ``(Q, R)`` (or ``(Q, R, p)`` if pivoted).

    ``mode`` is ``'reduced'``, ``'complete'``, or ``'r'``.  With
    ``pivot=True`` the third item is the 0-based column permutation ``p`` (so
    ``a[:, p] == Q @ R``).  ``mode='r'`` returns only ``R`` when unpivoted.
    """
    if mode not in ("reduced", "complete", "r"):
        raise ValueError("qr mode must be 'reduced', 'complete' or 'r'")
    full = mode == "complete"
    F = QRFactor(
        a,
        pivot=pivot,
        full=full,
        threads=threads,
        workspace=workspace,
        dtype=dtype,
    )
    m, n = F._m, F._n
    if mode == "r":
        R = np.triu(F.factors[: min(m, n), :])
        if full and m > n:
            pad = np.zeros((m, n), dtype=F.dtype, order="C")
            pad[:n, :] = R
            R = pad
        else:
            R = np.ascontiguousarray(R)
        return result_array(R)
    Q = F.Q
    if mode == "complete":
        if m > n:
            R = np.zeros((m, n), dtype=F.dtype, order="C")
            R[:n, :] = np.triu(F.factors[:n, :])
            R = result_array(R)
        else:
            R = F.R
    else:
        R = F.R
    if pivot:
        return Q, R, F.p
    return Q, R


def lu(a, *, check=True, threads=None, workspace=None, dtype=None):
    """LU factorization returning ``(P, L, U)`` with ``a == P @ L @ U``."""
    F = LUFactor(a, check=check, threads=threads, workspace=workspace, dtype=dtype)
    m, n = F._shape
    P = np.zeros((m, m), dtype=F.dtype, order="C")
    P[F.p, np.arange(m)] = 1
    return result_array(P), F.L, F.U


def lq(a, *, threads=None, workspace=None, dtype=None):
    """LQ factorization returning ``(L, Q)`` with ``a == L @ Q``."""
    F = LQFactor(a, threads=threads, workspace=workspace, dtype=dtype)
    return F.L, F.Q


def ldlt(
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
    """LDLT factorization returning ``(L, D, p)``.

    ``p`` is the 0-based permutation satisfying ``a[p, p] == L @ D @ L.H``
    (or ``L @ D @ L.T`` for complex symmetric input with ``hermitian=False``).
    """
    F = LDLTFactor(
        a,
        uplo=uplo,
        pivot=pivot,
        hermitian=hermitian,
        check=check,
        threads=threads,
        workspace=workspace,
        dtype=dtype,
    )
    return F.L, F.D, F.p


def ldl(
    a,
    *,
    lower=True,
    hermitian=None,
    check=True,
    threads=None,
    workspace=None,
    dtype=None,
):
    """SciPy-style alias for :func:`ldlt` (same 0-based permutation)."""
    uplo = "L" if lower else "U"
    return ldlt(
        a,
        uplo=uplo,
        pivot=True,
        hermitian=hermitian,
        check=check,
        threads=threads,
        workspace=workspace,
        dtype=dtype,
    )


def solve_triangular(
    a,
    b,
    lower=False,
    trans="N",
    unit_diagonal=False,
    *,
    threads=None,
    workspace=None,
    dtype=None,
):
    """Solve a triangular system with the Zig TRSM kernel.

    Accepts the same ``lower``/``trans``/``unit_diagonal`` keywords as
    ``scipy.linalg.solve_triangular`` (trans may be 0/'N', 1/'T', 2/'C').
    """
    a_np, b_np = to_numpy(a), to_numpy(b)
    if a_np is None or b_np is None:
        raise TypeError("solve_triangular() cannot use None")
    if a_np.ndim != 2 or a_np.shape[0] != a_np.shape[1]:
        raise DimensionMismatch(f"a must be square, got {a_np.shape}")
    dt, [aa, bb] = prepare_operands(a_np, b_np, dtype=dtype)
    ws = resolve_workspace(workspace, dt)
    threads = check_threads(threads)
    n = a_np.shape[0]
    if trans in (2, "C", "c"):
        op = OP_C
    else:
        op = parse_op(trans)
    if bb.ndim == 1:
        if bb.shape[0] != n:
            raise DimensionMismatch(f"b must have length {n}, got {bb.shape[0]}")
        work = np.empty((n, 1), dtype=dt, order="C")
        np.copyto(work[:, 0], bb)
        is_vec = True
    elif bb.ndim == 2:
        if bb.shape[0] != n:
            raise DimensionMismatch(f"b must have {n} rows, got {bb.shape[0]}")
        work = np.empty((n, bb.shape[1]), dtype=dt, order="C")
        np.copyto(work, bb)
        is_vec = False
    else:
        raise ValueError("b must be a vector or 2-D matrix")
    _capi.trsm(
        ws,
        aa,
        work,
        dt.type(1),
        upper=not lower,
        op_a=op,
        unit=bool(unit_diagonal),
        side_left=True,
        threads=threads,
    )
    if is_vec:
        return result_array(np.ascontiguousarray(work[:, 0]))
    return result_array(np.ascontiguousarray(work))


# ---------------------------------------------------------------------------
# SciPy-compatible factor/solve pairs
# ---------------------------------------------------------------------------


def lu_factor(a, *, check=True, threads=None, workspace=None, dtype=None):
    """SciPy-style compact LU: returns ``(lu, piv)`` with 0-based pivots.

    ``piv`` holds the row swapped with row ``i`` at step ``i`` (``i`` from 0
    to ``min(m, n) - 1``); ``lu`` is the compact row-major ``L\\U`` matrix.
    """
    F = LUFactor(a, check=check, threads=threads, workspace=workspace, dtype=dtype)
    return F.factors, F.ipiv


def lu_solve(lu_and_piv, b, *, trans="N", threads=None, workspace=None):
    """Solve from the ``(lu, piv)`` pair returned by :func:`lu_factor`."""
    lu_arr, piv = lu_and_piv
    lu_np = to_numpy(lu_arr)
    piv_np = np.asarray(piv, dtype=np.intp)
    if lu_np is None or lu_np.ndim != 2:
        raise TypeError("lu must be a 2-D array")
    m, n = lu_np.shape
    if m != n:
        raise DimensionMismatch("lu_solve requires a square compact LU matrix")
    dt = normalize_dtype(lu_np.dtype)
    ws = resolve_workspace(workspace, dt)
    threads = check_threads(threads)
    # Recreate an LUFactor view without refactoring.
    F = LUFactor.__new__(LUFactor)
    F._dtype = dt
    F._shape = (m, n)
    F._data = np.ascontiguousarray(lu_np)
    F._piv = piv_np.copy()
    p = np.arange(m, dtype=np.intp)
    for i in range(min(m, n)):
        q = int(F._piv[i])
        p[i], p[q] = p[q], p[i]
    F._p = p
    F.info = 0
    F._workspace = ws
    if trans in ("N", "n", 0, None):
        return F.solve(b, threads=threads, workspace=ws)
    # Transposed solves: solve U^T L^T P x = b or U^H L^H P x = b.
    op = OP_C if trans in ("C", "c", "H", "h", 2) else OP_T
    work, is_vec, _ = _normalize_rhs_linear(b, dt, n)
    # Apply P after solving transposed factors: P x = (LU)^-T b.
    _capi.trsm(
        ws,
        F._data,
        work,
        dt.type(1),
        upper=True,
        op_a=op,
        unit=False,
        side_left=True,
        threads=threads,
    )
    _capi.trsm(
        ws,
        F._data,
        work,
        dt.type(1),
        upper=False,
        op_a=op,
        unit=True,
        side_left=True,
        threads=threads,
    )
    if not np.array_equal(p, np.arange(m)):
        out = np.empty_like(work)
        out[p, :] = work
        work = out
    from ._util import _extract_result

    return _extract_result(work, n, is_vec)


def _normalize_rhs_linear(b, dtype, rows):
    from ._util import _normalize_rhs

    return _normalize_rhs(b, dtype, rows)


def cho_factor(
    a, lower=False, *, uplo=None, check=True, threads=None, workspace=None, dtype=None
):
    """SciPy-style Cholesky: returns ``(c, lower)`` for :func:`cho_solve`.

    The default ``lower=False`` returns the upper factor ``U``; ``lower=True``
    returns the lower factor ``L``.  The full n x n array is returned with the
    unused triangle zeroed.
    """
    in_uplo = uplo if uplo is not None else ("L" if lower else "U")
    F = CholeskyFactor(
        a,
        uplo=in_uplo,
        check=check,
        threads=threads,
        workspace=workspace,
        dtype=dtype,
    )
    c = F.L if lower else F.U
    return c, bool(lower)


def cho_solve(cho_and_lower, b, *, threads=None, workspace=None):
    """Solve from the ``(c, lower)`` pair returned by :func:`cho_factor`."""
    c_arr, lower = cho_and_lower
    c_np = to_numpy(c_arr)
    if c_np is None or c_np.ndim != 2 or c_np.shape[0] != c_np.shape[1]:
        raise ValueError("c must be a square 2-D array")
    lower = bool(lower)
    dt = normalize_dtype(c_np.dtype)
    ws = resolve_workspace(workspace, dt)
    threads = check_threads(threads)
    n = c_np.shape[0]
    work, is_vec, _ = _normalize_rhs_linear(b, dt, n)
    # c stores L (lower) or U = L.H (upper).
    if lower:
        # Solve L y = b, then L.H x = y.
        _capi.trsm(
            ws,
            c_np,
            work,
            dt.type(1),
            upper=False,
            op_a=OP_N,
            unit=False,
            side_left=True,
            threads=threads,
        )
        _capi.trsm(
            ws,
            c_np,
            work,
            dt.type(1),
            upper=False,
            op_a=OP_C,
            unit=False,
            side_left=True,
            threads=threads,
        )
    else:
        # U = L.H; solve U.H y = b, then U x = y.
        _capi.trsm(
            ws,
            c_np,
            work,
            dt.type(1),
            upper=True,
            op_a=OP_C,
            unit=False,
            side_left=True,
            threads=threads,
        )
        _capi.trsm(
            ws,
            c_np,
            work,
            dt.type(1),
            upper=True,
            op_a=OP_N,
            unit=False,
            side_left=True,
            threads=threads,
        )
    from ._util import _extract_result

    return _extract_result(work, n, is_vec)
