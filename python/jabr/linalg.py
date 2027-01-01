"""NumPy-style linear algebra on top of the Zig ``libjabr`` kernels.

Functions accept NumPy arrays and other common array-like objects, return
row-major arrays (``jabr.ndarray``, a viable ``numpy.ndarray`` subclass), and
use 0-based pivots/permutations throughout.  The module name mirrors
``numpy.linalg``; aliases such as ``jabr.matmul``, ``jabr.solve``,
``jabr.cholesky`` and ``jabr.qr`` are available at package level.
"""

from __future__ import annotations

import copy

import numpy as np

from . import _capi
from ._array import (
    asarray,
    prepare_operands,
    result_array,
    to_numpy,
)
from ._errors import DimensionMismatch, InvalidArgument, SingularError
from ._lib import (
    OP_C,
    OP_J,
    OP_N,
    OP_T,
    check_threads,
    normalize_dtype,
    resolve_workspace,
)
from ._util import (
    _overlaps,
    check_inplace_dtype,
    check_out,
    out_result,
    parse_op,
    parse_uplo,
)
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
        work = check_out(out, (m, n), dtype, "matmul", avoid=(a, b))
        finish = lambda: out_result(out, work)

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


def _vector_out_start(out, length, dtype, beta):
    """Return ``(target, y)``: the validated ``out`` (or None) and the vector
    libjabr writes (``out`` itself, or a new zeroed result)."""
    if out is None:
        return None, np.zeros(length, dtype=dtype, order="C")
    target = check_out(out, (length,), dtype, "matmul")
    if beta == 0:
        target[...] = 0
    return target, target


def _vector_out_finish(out, target, y):
    if target is None:
        return result_array(y)
    return out_result(out, target)


def _matmul_1d_2d(a, b, dtype, alpha=1, beta=0, out=None, threads=1, workspace=None):
    # a is 1-D length k, b is (k, n): result_j = sum_i a_i b[i, j]
    k = a.shape[0]
    if b.shape[0] != k:
        raise DimensionMismatch(f"matmul dimension mismatch: ({k},) @ {b.shape}")
    n = b.shape[1]
    ws = resolve_workspace(workspace, dtype)
    target, y = _vector_out_start(out, n, dtype, beta)
    if target is not None and (_overlaps(target, a) or _overlaps(target, b)):
        check_out(out, (n,), dtype, "matmul", avoid=(a, b))
    x = np.asarray(a, dtype=dtype)
    _capi.gemv(ws, b, x, y, dtype.type(alpha), dtype.type(beta), op_a=OP_T)
    return _vector_out_finish(out, target, y)


def _matmul_2d_1d(a, b, dtype, alpha=1, beta=0, out=None, threads=1, workspace=None):
    # a is (m, k), b is 1-D length k: result_i = sum_j a[i, j] b_j
    m, k = a.shape
    if b.shape[0] != k:
        raise DimensionMismatch(
            f"matmul dimension mismatch: {a.shape} @ ({b.shape[0]},)"
        )
    ws = resolve_workspace(workspace, dtype)
    target, y = _vector_out_start(out, m, dtype, beta)
    if target is not None and (_overlaps(target, a) or _overlaps(target, b)):
        check_out(out, (m,), dtype, "matmul", avoid=(a, b))
    x = np.asarray(b, dtype=dtype)
    _capi.gemv(ws, a, x, y, dtype.type(alpha), dtype.type(beta), op_a=OP_N)
    return _vector_out_finish(out, target, y)


def _structured_finish(result, out, beta, dtype):
    arr = np.asarray(result, dtype=dtype)
    if out is None:
        return result_array(np.ascontiguousarray(arr))
    target = check_out(out, arr.shape, dtype, "matmul")
    if beta != 0:
        arr = arr + dtype.type(beta) * target
    np.copyto(target, arr)
    return out_result(out, target)


def _structured_scale(res, alpha, dtype):
    arr = np.asarray(res, dtype=dtype)
    if alpha != 1:
        arr = arr * dtype.type(alpha)
    return arr


def _matmul_structured(a, b, *, out, alpha, beta, threads, workspace, dtype):
    from . import blas as B
    from .structured import (
        Hermitian,
        PackedHermitian,
        PackedSymmetric,
        PackedTriangular,
        Symmetric,
        Triangular,
        is_structured,
    )

    a_struct = a if is_structured(a) else None
    b_struct = b if is_structured(b) else None
    raw_a = a_struct.data if a_struct is not None else to_numpy(a)
    raw_b = b_struct.data if b_struct is not None else to_numpy(b)
    if raw_a is None or raw_b is None:
        raise TypeError("matmul() cannot use None")
    if np.iscomplexobj(alpha) or np.iscomplexobj(beta):
        from ._lib import promote_complex_scalar

        dt = prepare_operands(raw_a, raw_b, dtype=dtype)[0]
        dt = promote_complex_scalar(dt, alpha)
        dt = promote_complex_scalar(dt, beta)
    else:
        dt = prepare_operands(raw_a, raw_b, dtype=dtype)[0]
    threads = check_threads(threads)

    if a_struct is not None and b_struct is not None:
        if isinstance(a_struct, (Triangular, PackedTriangular)):
            b = b_struct.to_numpy()
            b_struct = None
        elif isinstance(b_struct, (Triangular, PackedTriangular)):
            a = a_struct.to_numpy()
            a_struct = None
        elif isinstance(
            a_struct, (Symmetric, Hermitian, PackedSymmetric, PackedHermitian)
        ):
            b = b_struct.to_numpy()
            b_struct = None
        else:
            return matmul(
                a_struct.to_numpy(),
                b_struct.to_numpy(),
                out=out,
                alpha=alpha,
                beta=beta,
                threads=threads,
                workspace=workspace,
                dtype=dt,
            )

    if a_struct is not None and b_struct is None:
        b_np = to_numpy(b)
        if b_np.ndim == 1:
            if isinstance(a_struct, (Symmetric, Hermitian)):
                res = B.symv(
                    a_struct.data,
                    b_np,
                    uplo=a_struct.uplo,
                    hermitian=a_struct.hermitian,
                    alpha=alpha,
                    workspace=workspace,
                    dtype=dt,
                )
            elif isinstance(a_struct, (PackedSymmetric, PackedHermitian)):
                res = B.spmv(
                    a_struct.data,
                    a_struct.n,
                    b_np,
                    uplo=a_struct.uplo,
                    hermitian=a_struct.hermitian,
                    alpha=alpha,
                    workspace=workspace,
                    dtype=dt,
                )
            elif isinstance(a_struct, Triangular):
                x = np.array(np.asarray(b_np, dtype=dt), copy=True, order="C")
                res = B.trmv(
                    a_struct.data,
                    x,
                    uplo=a_struct.uplo,
                    trans=a_struct.op_flag,
                    diag="U" if a_struct.unit_diagonal else "N",
                    workspace=workspace,
                    dtype=dt,
                )
                res = _structured_scale(res, alpha, dt)
            else:
                x = np.array(np.asarray(b_np, dtype=dt), copy=True, order="C")
                res = B.tpmv(
                    a_struct.data,
                    a_struct.n,
                    x,
                    uplo=a_struct.uplo,
                    trans=a_struct.op_flag,
                    diag="U" if a_struct.unit_diagonal else "N",
                    workspace=workspace,
                    dtype=dt,
                )
                res = _structured_scale(res, alpha, dt)
            return _structured_finish(res, out, beta, dt)
        if b_np.ndim != 2:
            raise ValueError("matmul operands must have at most 2 dimensions")
        if isinstance(a_struct, (Symmetric, Hermitian)):
            res = B.symm(
                a_struct.data,
                b_np,
                side="L",
                uplo=a_struct.uplo,
                hermitian=a_struct.hermitian,
                alpha=alpha,
                beta=0,
                threads=threads,
                workspace=workspace,
                dtype=dt,
            )
        elif isinstance(a_struct, (PackedSymmetric, PackedHermitian)):
            res = B.spmm(
                a_struct.data,
                a_struct.n,
                b_np,
                side="L",
                uplo=a_struct.uplo,
                hermitian=a_struct.hermitian,
                alpha=alpha,
                beta=0,
                workspace=workspace,
                dtype=dt,
            )
        elif isinstance(a_struct, Triangular):
            res = B.trmm(
                a_struct.data,
                b_np,
                side="L",
                uplo=a_struct.uplo,
                trans_a=a_struct.op_flag,
                diag="U" if a_struct.unit_diagonal else "N",
                alpha=alpha,
                out=None,
                threads=threads,
                workspace=workspace,
                dtype=dt,
            )
        else:
            res = B.tpmm(
                a_struct.data,
                a_struct.n,
                b_np,
                alpha=alpha,
                uplo=a_struct.uplo,
                trans_a=a_struct.op_flag,
                diag="U" if a_struct.unit_diagonal else "N",
                side="L",
                workspace=workspace,
                dtype=dt,
            )
        return _structured_finish(res, out, beta, dt)

    if a_struct is None and b_struct is not None:
        a_np = to_numpy(a)
        if a_np.ndim == 1:
            if isinstance(b_struct, (Symmetric, Hermitian)):
                res = B.symv(
                    b_struct.data,
                    a_np,
                    uplo=b_struct.uplo,
                    hermitian=b_struct.hermitian,
                    conj_a=b_struct.hermitian,
                    alpha=alpha,
                    workspace=workspace,
                    dtype=dt,
                )
            elif isinstance(b_struct, (PackedSymmetric, PackedHermitian)):
                res = B.spmv(
                    b_struct.data,
                    b_struct.n,
                    a_np,
                    uplo=b_struct.uplo,
                    hermitian=b_struct.hermitian,
                    conj_a=b_struct.hermitian,
                    alpha=alpha,
                    workspace=workspace,
                    dtype=dt,
                )
            elif isinstance(b_struct, Triangular):
                x = np.array(np.asarray(a_np, dtype=dt), copy=True, order="C")
                target = b_struct.T
                res = B.trmv(
                    b_struct.data,
                    x,
                    uplo=b_struct.uplo,
                    trans=target.op_flag,
                    diag="U" if b_struct.unit_diagonal else "N",
                    workspace=workspace,
                    dtype=dt,
                )
                res = _structured_scale(res, alpha, dt)
            else:
                x = np.array(np.asarray(a_np, dtype=dt), copy=True, order="C")
                target = b_struct.T
                res = B.tpmv(
                    b_struct.data,
                    b_struct.n,
                    x,
                    uplo=b_struct.uplo,
                    trans=target.op_flag,
                    diag="U" if b_struct.unit_diagonal else "N",
                    workspace=workspace,
                    dtype=dt,
                )
                res = _structured_scale(res, alpha, dt)
            return _structured_finish(res, out, beta, dt)
        if a_np.ndim != 2:
            raise ValueError("matmul operands must have at most 2 dimensions")
        if isinstance(b_struct, (Symmetric, Hermitian)):
            res = B.symm(
                b_struct.data,
                a_np,
                side="R",
                uplo=b_struct.uplo,
                hermitian=b_struct.hermitian,
                alpha=alpha,
                beta=0,
                threads=threads,
                workspace=workspace,
                dtype=dt,
            )
        elif isinstance(b_struct, (PackedSymmetric, PackedHermitian)):
            res = B.spmm(
                b_struct.data,
                b_struct.n,
                a_np,
                side="R",
                uplo=b_struct.uplo,
                hermitian=b_struct.hermitian,
                alpha=alpha,
                beta=0,
                workspace=workspace,
                dtype=dt,
            )
        elif isinstance(b_struct, Triangular):
            res = B.trmm(
                b_struct.data,
                a_np,
                side="R",
                uplo=b_struct.uplo,
                trans_a=b_struct.op_flag,
                diag="U" if b_struct.unit_diagonal else "N",
                alpha=alpha,
                out=None,
                threads=threads,
                workspace=workspace,
                dtype=dt,
            )
        else:
            res = B.tpmm(
                b_struct.data,
                b_struct.n,
                a_np,
                alpha=alpha,
                uplo=b_struct.uplo,
                trans_a=b_struct.op_flag,
                diag="U" if b_struct.unit_diagonal else "N",
                side="R",
                workspace=workspace,
                dtype=dt,
            )
        return _structured_finish(res, out, beta, dt)

    raise AssertionError("unreachable")


def matmul(
    a, b, out=None, *, alpha=1, beta=0, threads=None, workspace=None, dtype=None
):
    """Matrix product ``alpha * a @ b + beta * out`` using Zig GEMM/GEMV.

    Supports the same 1-D/2-D shape rules as ``numpy.matmul`` plus batched
    broadcasting over leading dimensions (each 2-D slice runs on libjabr).
    Structured and packed views dispatch to Zig SYMM/HEMM, TRMM, SPMM/TPMM or
    SYMV/SPMV/TRMV/TPMV kernels.  ``out``, when supplied, is updated in place
    and returned.
    """
    from .structured import is_structured

    if is_structured(a) or is_structured(b):
        return _matmul_structured(
            a,
            b,
            out=out,
            alpha=alpha,
            beta=beta,
            threads=threads,
            workspace=workspace,
            dtype=dtype,
        )
    a_dt, b_dt = to_numpy(a), to_numpy(b)
    if a_dt is None or b_dt is None:
        raise TypeError("matmul() cannot use None")
    # np.iscomplexobj also catches NumPy complex64 scalars, which are not
    # Python ``complex`` instances (their imaginary part was dropped).
    if np.iscomplexobj(alpha) or np.iscomplexobj(beta):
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
            target = check_out(out, (), dt, "matmul")
            if beta != 0:
                value = value + dt.type(beta) * target[()]
            target[...] = value
            return out_result(out, target)
        return value
    if aa.ndim == 1 and bb.ndim == 2:
        return _matmul_1d_2d(
            aa,
            bb,
            dt,
            alpha=alpha,
            beta=beta,
            out=out,
            threads=threads,
            workspace=workspace,
        )
    if aa.ndim == 2 and bb.ndim == 1:
        return _matmul_2d_1d(
            aa,
            bb,
            dt,
            alpha=alpha,
            beta=beta,
            out=out,
            threads=threads,
            workspace=workspace,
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
    else:
        result = check_out(out, batch + (m, n), dt, "matmul", avoid=(aa, bb))
    for idx in np.ndindex(*batch):
        # Each slice is a 2-D view passed to libjabr as-is (no copies); a
        # slice the C ABI cannot describe raises InvalidArgument.
        _matmul_2d(
            a_exp[idx],
            b_exp[idx],
            dt,
            alpha=alpha,
            beta=beta if out is not None else 0,
            out=result[idx],
            threads=threads,
            workspace=workspace,
        )
    if out is not None:
        return out_result(out, result)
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
            target = check_out(out, (), dt, "dot")
            target[...] = value
            return out_result(out, target)
        return value
    if a_np.ndim <= 2 and b_np.ndim <= 2:
        return matmul(a_np, b_np, out=out)
    return result_array(np.ascontiguousarray(np.dot(a_np, b_np)))


def _flat_view(arr, name, what):
    """``arr`` flattened in C order without copying (raises if impossible)."""
    if arr.ndim == 1:
        return arr
    flat = arr.view()
    try:
        flat.shape = (-1,)
    except AttributeError:
        raise InvalidArgument(
            f"{name}: {what} of shape {arr.shape} and strides {arr.strides} cannot "
            "be flattened in C order without a copy, and Jabr never copies "
            f"silently; pass np.ascontiguousarray({what}) explicitly"
        ) from None
    return flat


def vdot(a, b, out=None):
    """NumPy-style vdot: conjugate the first argument, flatten both."""
    a_np, b_np = to_numpy(a), to_numpy(b)
    if a_np is None or b_np is None:
        raise TypeError("vdot() cannot use None")
    a_flat = _flat_view(a_np, "vdot", "a")
    b_flat = _flat_view(b_np, "vdot", "b")
    if a_flat.size != b_flat.size:
        raise DimensionMismatch(
            f"vdot dimension mismatch: {a_np.shape} vs {b_np.shape}"
        )
    dt, [aa, bb] = prepare_operands(a_flat, b_flat)
    ws = resolve_workspace(None, dt)
    value = _capi.dot(ws, aa, bb, conjugate=True)
    if out is not None:
        target = check_out(out, (), dt, "vdot")
        target[...] = value
        return out_result(out, target)
    return value


def outer(a, b, out=None):
    """Outer product ``a[:, None] * b[None, :]`` computed via Zig GER."""
    a_np, b_np = to_numpy(a), to_numpy(b)
    if a_np is None or b_np is None:
        raise TypeError("outer() cannot use None")
    a_flat = _flat_view(a_np, "outer", "a")
    b_flat = _flat_view(b_np, "outer", "b")
    dt, [aa, bb] = prepare_operands(a_flat, b_flat)
    m, n = aa.shape[0], bb.shape[0]
    ws = resolve_workspace(None, dt)
    if out is None:
        c = np.zeros((m, n), dtype=dt, order="C")
    else:
        c = check_out(out, (m, n), dt, "outer", avoid=(aa, bb))
        c[...] = 0
    _capi.ger(ws, c, aa, bb, dt.type(1), conj_y=False)
    if out is not None:
        return out_result(out, c)
    return result_array(c)


def _as_inexact(arr):
    """Cast integer/bool input to float64 before taking a norm, like NumPy
    (object arrays are left as-is, as in ``numpy.linalg.norm``)."""
    if np.issubdtype(arr.dtype, np.inexact) or arr.dtype == np.object_:
        return arr
    return arr.astype(np.float64)


def _vector_norm_axis(arr, ord, axis, keepdims):
    absx = np.abs(arr)
    if ord in (None, 2):
        value = np.sqrt(np.sum(absx * absx, axis=axis, keepdims=keepdims))
    elif ord == 1:
        value = np.sum(absx, axis=axis, keepdims=keepdims)
    elif ord == np.inf:
        value = np.max(absx, axis=axis, keepdims=keepdims, initial=0)
    elif ord == -np.inf:
        value = np.min(absx, axis=axis, keepdims=keepdims)
    elif ord == 0:
        value = np.count_nonzero(arr, axis=axis, keepdims=keepdims)
    elif isinstance(ord, (int, float, np.number)):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            value = np.sum(absx**ord, axis=axis, keepdims=keepdims) ** (1.0 / ord)
    else:
        raise ValueError(f"invalid norm order {ord!r} for vectors")
    return np.asarray(value, dtype=arr.real.dtype)


def _matrix_norm_axis(arr, ord, axis, keepdims):
    if ord in (None, "fro", "f"):
        value = np.sqrt(np.sum(np.abs(arr) ** 2, axis=axis, keepdims=keepdims))
    elif ord in (1, -1, np.inf, -np.inf):
        a0, a1 = (ax % arr.ndim for ax in axis)
        if a0 == a1:
            raise ValueError(f"invalid matrix norm axis {axis!r}")
        # 1-norms sum over rows (axis a0) then reduce columns; inf-norms the reverse.
        inner, outer = (a0, a1) if ord in (1, -1) else (a1, a0)
        sums = np.sum(np.abs(arr), axis=inner, keepdims=True)
        if ord in (1, np.inf):
            value = np.max(sums, axis=outer, keepdims=True, initial=0)
        else:
            value = np.min(sums, axis=outer, keepdims=True)
        if not keepdims:
            value = np.squeeze(value, axis=(a0, a1))
    elif ord in (2, -2, "nuc"):
        a0, a1 = (ax % arr.ndim for ax in axis)
        if a0 == a1:
            raise ValueError(f"invalid matrix norm axis {axis!r}")
        moved = np.moveaxis(arr, (a0, a1), (-2, -1))
        batch = moved.shape[:-2]
        value = np.empty(batch, dtype=arr.real.dtype)
        for idx in np.ndindex(*batch):
            value[idx] = _svd_norm(moved[idx], ord)
        if keepdims:
            value = np.expand_dims(value, axis=tuple(sorted((a0, a1))))
    else:
        raise ValueError(f"invalid matrix norm order {ord!r}")
    return np.asarray(value, dtype=arr.real.dtype)


def _svd_norm(mat, ord):
    """Spectral (2/-2) or nuclear norm of one matrix from Jabr's ``svdvals``."""
    rdt = np.asarray(mat).real.dtype
    if mat.size == 0:
        if ord == -2:
            # As numpy.linalg.norm: the min over no singular values has no
            # identity, while the max (ord=2) and the sum (nuc) start at 0.
            raise ValueError("norm ord=-2 of an empty matrix (no singular values)")
        return np.asarray(0.0, dtype=rdt)[()]
    s = np.asarray(svdvals(mat))
    if ord == 2:
        value = s[0]
    elif ord == -2:
        value = s[-1]
    else:
        value = np.sum(s)
    return np.asarray(value, dtype=rdt)[()]


def norm(x, ord=None, axis=None, keepdims=False):
    """Vector/matrix norms in the style of ``numpy.linalg.norm``/``opnorm``.

    Vector 2-norms and matrix Frobenius norms use the overflow-safe Zig
    ``nrm2`` kernel.  1, -1, infinity, -infinity, zero and arbitrary real
    p-norms use NumPy elementwise reductions (no host BLAS/LAPACK).  Matrix
    spectral (2/-2) and nuclear ('nuc') norms use Jabr's singular values
    (:func:`svdvals`).
    """
    arr = to_numpy(x)
    if arr is None:
        raise TypeError("norm() cannot use None")
    arr = _as_inexact(np.asarray(arr))
    if axis is not None:
        if isinstance(axis, tuple):
            if len(axis) == 2:
                return _matrix_norm_axis(arr, ord, axis, keepdims)
            if len(axis) == 1:
                return _vector_norm_axis(arr, ord, axis[0], keepdims)
            raise ValueError(f"invalid norm axis {axis!r}")
        if ord in (None, 2) and arr.ndim == 1:
            if axis not in (0, -1):
                raise getattr(np, "exceptions", np).AxisError(axis, 1)
            dt, [aa] = prepare_operands(arr)
            ws = resolve_workspace(None, dt)
            value = _capi.nrm2(ws, aa)
            return np.asarray([value], dtype=arr.real.dtype) if keepdims else value
        return _vector_norm_axis(arr, ord, axis, keepdims)
    if arr.ndim == 0:
        value = np.abs(arr)
        return value if keepdims else value.item()
    if arr.ndim == 1:
        if arr.size == 0 and ord in (None, 2):
            value = np.asarray(0.0, dtype=arr.real.dtype)
        elif ord in (None, 2):
            dt, [aa] = prepare_operands(arr)
            ws = resolve_workspace(None, dt)
            value = _capi.nrm2(ws, aa)
        else:
            value = _vector_norm_axis(arr, ord, 0, False)
        if keepdims:
            return np.asarray(value, dtype=arr.real.dtype).reshape((1,))
        return np.asarray(value, dtype=arr.real.dtype)[()]
    if arr.ndim == 2:
        if ord in (None, "fro", "f"):
            dt, [aa] = prepare_operands(arr)
            ws = resolve_workspace(None, dt)
            src = aa.T if aa.flags.f_contiguous and not aa.flags.c_contiguous else aa
            flat = src.view()
            try:
                flat.shape = (-1,)
                value = _capi.nrm2(ws, flat)
            except AttributeError:
                # Strided matrix: one zero-copy nrm2 per row (no copy of the
                # caller data), then the 2-norm of the row norms.
                rows = np.array([_capi.nrm2(ws, row) for row in src])
                rdt = np.dtype(rows.dtype)
                value = _capi.nrm2(resolve_workspace(None, rdt), rows)
        # Empty inputs follow NumPy 2: a max over nonnegative values starts
        # at 0, while a min over an empty axis raises (no identity).
        elif ord == 1:
            value = np.max(np.sum(np.abs(arr), axis=0), initial=0)
        elif ord == -1:
            value = np.min(np.sum(np.abs(arr), axis=0))
        elif ord == np.inf:
            value = np.max(np.sum(np.abs(arr), axis=1), initial=0)
        elif ord == -np.inf:
            value = np.min(np.sum(np.abs(arr), axis=1))
        elif ord in (2, -2, "nuc"):
            value = _svd_norm(arr, ord)
        else:
            raise ValueError(f"invalid matrix norm order {ord!r}")
        value = np.asarray(value, dtype=arr.real.dtype)
        if keepdims:
            return value.reshape((1, 1))
        return value[()]
    # ndim > 2 without an axis: like NumPy, only the flattened 2-norm is defined.
    if ord is None:
        value = norm(arr.reshape(-1))
        return np.reshape(value, (1,) * arr.ndim) if keepdims else value
    raise ValueError(
        "norm with an explicit ord on an array with ndim > 2 needs a 1- or 2-tuple axis"
    )


def normalize(x, ord=None, axis=None):
    """Return ``x / norm(x, ord, axis)`` (Julia ``normalize`` style)."""
    arr = np.asarray(to_numpy(x))
    if arr is None:
        raise TypeError("normalize() cannot use None")
    n = norm(arr, ord=ord, axis=axis)
    return result_array(np.ascontiguousarray(arr / n))


def opnorm(a, p=2):
    """Operator norm of a matrix (Julia ``opnorm``): 2 (default), 1, inf.

    The 2-norm is the largest singular value (Jabr's :func:`svdvals`).
    """
    arr = to_numpy(a)
    if arr is None:
        raise TypeError("opnorm() cannot use None")
    if arr.ndim != 2:
        raise ValueError("opnorm expects a 2-D matrix")
    return norm(arr, ord=p)


def tr(a):
    """Trace of a square matrix (sum of diagonal entries)."""
    arr = to_numpy(a)
    if arr is None:
        raise TypeError("tr() cannot use None")
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise DimensionMismatch(f"tr requires a square matrix, got {arr.shape}")
    return np.trace(arr)


def _structured_triangular_solve(
    view,
    b,
    *,
    trans="N",
    threads=None,
    workspace=None,
    dtype=None,
):
    from . import blas as B
    from .structured import PackedTriangular, Triangular

    if not isinstance(view, (Triangular, PackedTriangular)):
        raise TypeError("expected a triangular structured view")
    b_np = to_numpy(b)
    if b_np is None:
        raise TypeError("right-hand side cannot be None")
    dt, [adata, bw] = prepare_operands(view.data, b_np, dtype=dtype)
    n = view.shape[0]
    if bw.ndim == 1:
        if bw.shape[0] != n:
            raise DimensionMismatch(
                f"right-hand side has length {bw.shape[0]}, expected {n}"
            )
        work = np.array(bw[:, None], dtype=dt, order="C", copy=True)
        is_vec = True
    elif bw.ndim == 2:
        if bw.shape[0] != n:
            raise DimensionMismatch(
                f"right-hand side has {bw.shape[0]} rows, expected {n}"
            )
        work = np.array(bw, dtype=dt, order="C", copy=True)
        is_vec = False
    else:
        raise ValueError("right-hand side must be a vector or a 2-D matrix")
    op = view.op_flag ^ parse_op(trans)
    if isinstance(view, PackedTriangular):
        res = B.tpsm(
            adata,
            view.n,
            work,
            alpha=1,
            uplo=view.uplo,
            trans_a=op,
            diag="U" if view.unit_diagonal else "N",
            side="L",
            out=None,
            workspace=workspace,
            dtype=dt,
        )
        work = np.asarray(res, dtype=dt)
    else:
        ws = resolve_workspace(workspace, dt)
        threads = check_threads(threads)
        _capi.trsm(
            ws,
            adata,
            work,
            dt.type(1),
            upper=view.uplo == "U",
            op_a=op,
            unit=view.unit_diagonal,
            side_left=True,
            threads=threads,
        )
    if is_vec:
        return result_array(np.ascontiguousarray(work[:, 0]))
    return result_array(np.ascontiguousarray(work))


def _structured_triangular_ldiv(
    view,
    x,
    *,
    out=None,
    trans="N",
    threads=None,
    workspace=None,
    dtype=None,
):
    result = _structured_triangular_solve(
        view, x, trans=trans, threads=threads, workspace=workspace, dtype=dtype
    )
    target = x if out is None else out
    src = to_numpy(x)
    dest = to_numpy(target)
    if dest is None or dest.shape != src.shape:
        raise ValueError(f"out must have shape {src.shape}")
    if not dest.flags.writeable:
        raise ValueError("output array is read-only")
    result = np.asarray(result)
    if out is None:
        check_inplace_dtype(x, result.dtype, "ldiv", "x")
    else:
        check_out(out, result.shape, result.dtype, "ldiv")
    np.copyto(dest, result)
    return target


def solve(
    a,
    b,
    *,
    assume_a=None,
    trans="N",
    lower=False,
    check=True,
    threads=None,
    workspace=None,
    dtype=None,
):
    """Solve ``op(A) @ x = b`` (LU by default, Cholesky for ``assume_a='pos'``).

    Supports dense matrices, triangular/packed-triangular views (via TRSM/
    TPSM), and symmetric/Hermitian/packed views (via LDLT or Cholesky).
    ``trans`` may be ``'N'``, ``'T'``, ``'C'`` or ``'J'``.
    """
    from .structured import is_structured, triangular_like

    parse_op(trans)
    _check_assume_a(assume_a)
    if is_structured(a):
        if triangular_like(a):
            return _structured_triangular_solve(
                a,
                b,
                trans=trans,
                threads=threads,
                workspace=workspace,
                dtype=dtype,
            )
        if assume_a in ("pos", "positive definite", "positive", "cholesky", "spd"):
            F = CholeskyFactor(
                a,
                check=check,
                threads=threads,
                workspace=workspace,
                dtype=dtype,
            )
        else:
            F = LDLTFactor(
                a,
                pivot=True,
                check=check,
                threads=threads,
                workspace=workspace,
                dtype=dtype,
            )
        return F.solve(b, trans=trans, threads=threads, workspace=workspace)
    a_np, b_np = to_numpy(a), to_numpy(b)
    if a_np is None or b_np is None:
        raise TypeError("solve() cannot use None")
    if b_np.ndim not in (1, 2):
        raise ValueError("b must be a vector or a 2-D matrix")
    if assume_a in (None, "gen", "general", "lu"):
        dt, [aa, bb] = prepare_operands(a_np, b_np, dtype=dtype)
        ws = resolve_workspace(workspace, dt)
        F = LUFactor(aa, check=check, threads=threads, workspace=ws, dtype=dt)
        return F.solve(bb, trans=trans, threads=threads, workspace=ws)
    if assume_a in ("pos", "positive definite", "positive", "cholesky", "spd"):
        dt, [aa, bb] = prepare_operands(a_np, b_np, dtype=dtype)
        ws = resolve_workspace(workspace, dt)
        uplo = "L" if lower else "U"
        F = CholeskyFactor(
            aa, uplo=uplo, check=check, threads=threads, workspace=ws, dtype=dt
        )
        return F.solve(bb, trans=trans, threads=threads, workspace=ws)
    if assume_a in ("sym", "symmetric", "her", "hermitian", "ldlt"):
        dt, [aa, bb] = prepare_operands(a_np, b_np, dtype=dtype)
        ws = resolve_workspace(workspace, dt)
        F = LDLTFactor(
            aa,
            uplo="L" if lower else "U",
            hermitian=_assume_hermitian(assume_a),
            check=check,
            threads=threads,
            workspace=ws,
            dtype=dt,
        )
        return F.solve(bb, trans=trans, threads=threads, workspace=ws)
    raise ValueError(
        "unsupported assume_a="
        f"{assume_a!r}; use None/'gen', 'pos'/'spd', or 'sym'/'her'"
    )


def mul(c, a, b, *, alpha=1, beta=0, threads=None, workspace=None, dtype=None):
    """In-place ``C <- alpha*A*B + beta*C`` (Julia ``mul!``-style)."""
    from .structured import is_structured

    if is_structured(c):
        raise TypeError("mul output C must be a dense writable matrix")
    result = matmul(
        a,
        b,
        out=c,
        alpha=alpha,
        beta=beta,
        threads=threads,
        workspace=workspace,
        dtype=dtype,
    )
    return c if isinstance(c, np.ndarray) else result


def _scale_by(result, alpha):
    """``alpha * result`` in the result's dtype (complex alpha promotes a real
    result to the matching complex dtype, never to float64)."""
    from ._lib import promote_complex_scalar

    arr = np.asarray(result)
    dt = promote_complex_scalar(arr.dtype, alpha)
    return arr.astype(dt, copy=False) * dt.type(alpha)


def _write_result(target_obj, result, inplace=None):
    """Write ``result`` into ``target_obj``; ``inplace`` names the operation
    when the target is the overwritten input (``out=None``), which must then
    already have the result's dtype instead of being silently narrowed."""
    if inplace is not None and isinstance(target_obj, (list, tuple)):
        # A list has no storage to update: return a new array at the result
        # (possibly promoted) dtype.
        return result_array(np.array(result, order="C"))
    dest = to_numpy(target_obj)
    if dest is None:
        raise TypeError("output cannot be None")
    if not dest.flags.writeable:
        raise ValueError("output array is read-only")
    arr = np.asarray(result)
    if inplace is not None:
        check_inplace_dtype(target_obj, arr.dtype, inplace[0], inplace[1])
    else:
        check_out(target_obj, arr.shape, arr.dtype, "out")
    if arr.shape != dest.shape:
        raise ValueError(f"out must have shape {arr.shape}, got {dest.shape}")
    np.copyto(dest, arr)
    return target_obj if isinstance(target_obj, np.ndarray) else result_array(dest)


def ldiv(
    a,
    b,
    *,
    out=None,
    alpha=1,
    trans="N",
    threads=None,
    workspace=None,
    dtype=None,
):
    """In-place/out-of-place left division: solve ``op(A) X = alpha B``.

    With ``out=None``, ``b`` is overwritten and returned; otherwise the
    solution is written to ``out`` (which may alias ``b``).  Triangular views
    dispatch to TRSM/TPSM, symmetric/Hermitian views to LDLT, and dense
    matrices to LU.  Julia spells this operation ``ldiv!(A, B)``; Python
    cannot use ``!`` in identifiers.
    """
    from .structured import (
        is_structured,
        symmetric_like,
        triangular_like,
    )

    parse_op(trans)
    target = b if out is None else out
    inplace = ("ldiv", "b") if out is None else None
    if is_structured(a) and triangular_like(a):
        result = _structured_triangular_solve(
            a,
            b,
            trans=trans,
            threads=threads,
            workspace=workspace,
            dtype=dtype,
        )
        if alpha != 1:
            result = _scale_by(result, alpha)
        return _write_result(target, result, inplace)
    if is_structured(a) and symmetric_like(a):
        F = LDLTFactor(
            a,
            pivot=True,
            threads=threads,
            workspace=workspace,
            dtype=dtype,
        )
        result = F.solve(b, trans=trans, threads=threads, workspace=workspace)
        if alpha != 1:
            result = _scale_by(result, alpha)
        return _write_result(target, result, inplace)
    a_np, b_np = to_numpy(a), to_numpy(b)
    dt, [aa, bb] = prepare_operands(a_np, b_np, dtype=dtype)
    ws = resolve_workspace(workspace, dt)
    F = LUFactor(aa, threads=threads, workspace=ws, dtype=dt)
    result = F.solve(bb, trans=trans, threads=threads, workspace=ws)
    if alpha != 1:
        result = _scale_by(result, alpha)
    return _write_result(target, result, inplace)


def rdiv(
    x,
    a,
    *,
    out=None,
    alpha=1,
    trans="N",
    threads=None,
    workspace=None,
    dtype=None,
):
    """In-place/out-of-place right division: solve ``X * op(A) = alpha B``.

    ``x`` is the numerator and ``a`` the right divisor (Julia spells this
    ``rdiv!(A, B)``).  ``out=None`` overwrites and returns ``x``; otherwise
    writes the result to ``out``.  Triangular views dispatch to TRSM/TPSM.
    """
    from . import blas as B
    from .structured import (
        PackedTriangular,
        Triangular,
        is_structured,
        symmetric_like,
        triangular_like,
    )

    op_t = parse_op(trans)
    target = x if out is None else out
    inplace = ("rdiv", "x") if out is None else None
    x_np = to_numpy(x)
    if x_np is None:
        raise TypeError("rdiv() cannot use None")
    if x_np.ndim not in (1, 2):
        raise ValueError("x must be a vector or a 2-D matrix")
    if is_structured(a) and triangular_like(a):
        from ._lib import promote_complex_scalar

        dt, [adata, xw] = prepare_operands(a.data, x_np, dtype=dtype)
        # A complex alpha on real operands promotes the result: solve in the
        # real dtype and scale afterwards, rather than casting alpha to real.
        scale_after = promote_complex_scalar(dt, alpha) != dt
        tri_alpha = 1 if scale_after else alpha
        n = a.shape[0]
        is_vec = xw.ndim == 1
        if is_vec:
            if xw.shape[0] != n:
                raise DimensionMismatch(
                    f"right-hand side has length {xw.shape[0]}, expected {n}"
                )
            work = np.array(xw[None, :], dtype=dt, order="C", copy=True)
        else:
            if xw.shape[1] != n:
                raise DimensionMismatch(
                    f"right-hand side has {xw.shape[1]} columns, expected {n}"
                )
            work = np.array(xw, dtype=dt, order="C", copy=True)
        combined = a.op_flag ^ op_t
        if isinstance(a, PackedTriangular):
            res = B.tpsm(
                adata,
                a.n,
                work,
                alpha=tri_alpha,
                uplo=a.uplo,
                trans_a=combined,
                diag="U" if a.unit_diagonal else "N",
                side="R",
                out=None,
                workspace=workspace,
                dtype=dt,
            )
            res_np = np.asarray(res, dtype=dt)
        else:
            ws = resolve_workspace(workspace, dt)
            th = check_threads(threads)
            res_np = np.array(work, dtype=dt, order="C", copy=True)
            _capi.trsm(
                ws,
                adata,
                res_np,
                dt.type(tri_alpha),
                upper=a.uplo == "U",
                op_a=combined,
                unit=a.unit_diagonal,
                side_left=False,
                threads=th,
            )
        if scale_after:
            res_np = _scale_by(res_np, alpha)
        if is_vec:
            res_np = res_np[0, :]
        return _write_result(target, res_np, inplace)
    # General solve: transpose X * op(A) = alpha B to op(A)^T X^T = alpha B^T.
    a_np = to_numpy(a)
    dt, [aa, xx] = prepare_operands(a_np, x_np, dtype=dtype)
    if aa.ndim != 2 or aa.shape[0] != aa.shape[1]:
        raise DimensionMismatch(f"a must be square, got {aa.shape}")
    n = aa.shape[0]
    is_vec = xx.ndim == 1
    if is_vec:
        if xx.shape[0] != n:
            raise DimensionMismatch(f"x has length {xx.shape[0]}, expected {n}")
        xt = np.ascontiguousarray(xx[:, None])
    else:
        if xx.shape[1] != n:
            raise DimensionMismatch(f"x has {xx.shape[1]} columns, expected {n}")
        xt = np.ascontiguousarray(xx.T)
    mapped = op_t ^ OP_T
    if is_structured(a) and symmetric_like(a):
        F = LDLTFactor(
            a,
            pivot=True,
            threads=threads,
            workspace=workspace,
            dtype=dt,
        )
    else:
        ws = resolve_workspace(workspace, dt)
        F = LUFactor(aa, threads=threads, workspace=ws, dtype=dt)
    sol = np.asarray(
        F.solve(xt, trans=mapped, threads=threads, workspace=workspace),
        dtype=dt,
    )
    if alpha != 1:
        sol = _scale_by(sol, alpha)
    if is_vec:
        result = sol[:, 0]
    else:
        result = np.ascontiguousarray(sol.T)
    return _write_result(target, result, inplace)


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


def det(a, *, check=False, threads=None, workspace=None, dtype=None):
    """Determinant via LU factorization.

    A singular matrix has determinant zero (as in Julia and NumPy), so the LU
    singularity check is off by default.
    """
    arr = to_numpy(a)
    if arr is None:
        raise TypeError("det() cannot use None")
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise DimensionMismatch(f"det requires a square matrix, got {arr.shape}")
    dt, [aa] = prepare_operands(arr, dtype=dtype)
    F = LUFactor(aa, check=check, threads=threads, workspace=workspace, dtype=dt)
    return F.det()


def _unit(z):
    """``z / |z|`` elementwise, with infinite components treated as +-1 (and the
    finite components of an infinite value as 0), so an infinite pivot keeps
    its sign instead of giving ``inf / inf = nan``."""
    if not np.iscomplexobj(z):
        return np.sign(z)
    re, im = z.real, z.imag
    inf = np.isinf(re) | np.isinf(im)

    def _inf_unit(x):
        return np.where(np.isinf(x), np.sign(x), np.where(np.isnan(x), x, 0))

    re = np.where(inf, _inf_unit(re), re)
    im = np.where(inf, _inf_unit(im), im)
    # Scale by the larger component first, so a finite pivot whose modulus
    # overflows (1.5e308+1.5e308j) still has a direction.
    big = np.maximum(np.abs(re), np.abs(im))
    scale = np.where((big > 0) & np.isfinite(big), big, 1)
    re, im = re / scale, im / scale
    w = re + 1j * im
    return (w / np.abs(w)).astype(z.dtype)


def slogdet(a, *, check=False, threads=None, workspace=None, dtype=None):
    """Sign and log-absolute-determinant via LU factorization."""
    arr = to_numpy(a)
    if arr is None:
        raise TypeError("slogdet() cannot use None")
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise DimensionMismatch(f"slogdet requires a square matrix, got {arr.shape}")
    dt, [aa] = prepare_operands(arr, dtype=dtype)
    F = LUFactor(aa, check=check, threads=threads, workspace=workspace, dtype=dt)
    diag = np.diag(F.factors)
    # A NaN pivot (NaN input) makes the result undefined, even when another
    # pivot is zero (as in Julia, where -Inf + NaN is NaN).
    # A zero pivot with an infinite one is NaN too (-Inf + Inf, as in Julia).
    # "Infinite" means an infinite modulus, which finite complex parts can
    # reach (1e308+1e308j); complex64 is widened as for log|det| below.
    wide = diag.astype(np.complex128) if diag.dtype == np.complex64 else diag
    infinite = np.isinf(np.abs(wide))
    if np.any(np.isnan(diag)) or (np.any(diag == 0) and np.any(infinite)):
        nan = complex(np.nan, np.nan) if np.iscomplexobj(diag) else np.nan
        return dt.type(nan), np.asarray(np.nan, dtype=aa.real.dtype)[()]
    if np.any(diag == 0):
        sign = dt.type(0)
        return sign, np.asarray(-np.inf, dtype=aa.real.dtype)[()]
    # Widen complex64 so a finite pivot's modulus cannot overflow float32.
    if diag.dtype == np.complex64:
        diag = diag.astype(np.complex128)
    absdiag = np.abs(diag)
    logabs = np.sum(np.log(absdiag))
    # Multiply unit-modulus pivot signs rather than the pivots themselves: the
    # product of the pivots over- or underflows long before log|det| does.
    sign = np.prod(_unit(diag))
    if np.iscomplexobj(sign):
        sign = sign / np.abs(sign)
    # Permutation parity from its cycle decomposition.
    p = np.asarray(F.p)
    seen = np.zeros(p.size, dtype=bool)
    cycles = 0
    for start in range(p.size):
        if not seen[start]:
            cycles += 1
            k = start
            while not seen[k]:
                seen[k] = True
                k = int(p[k])
    if (p.size - cycles) % 2:
        sign = -sign
    return dt.type(sign), np.asarray(logabs, dtype=aa.real.dtype)[()]


def logabsdet(a, *, check=False, threads=None, workspace=None, dtype=None):
    """Julia-style log-absolute-determinant: returns ``(logabs, sign)``.

    This is the reverse tuple order of NumPy's ``slogdet`` ``(sign, logabs)``.
    """
    sign, logabs = slogdet(
        a, check=check, threads=threads, workspace=workspace, dtype=dtype
    )
    return logabs, sign


def logdet(a, *, check=False, threads=None, workspace=None, dtype=None):
    """Julia-style log-determinant (``log(abs(det))`` for positive real det).

    Raises ``ValueError`` when a real matrix has a negative determinant, as
    Julia's ``logdet`` raises ``DomainError``; use ``logabsdet`` or a complex
    dtype in that case.
    """
    dt, [arr] = prepare_operands(a, dtype=dtype)
    logabs, sign = logabsdet(
        arr, check=check, threads=threads, workspace=workspace, dtype=dt
    )
    if sign == 0:
        # As in Julia, a complex matrix's logdet is complex even when singular.
        if np.iscomplexobj(arr):
            return np.asarray(complex(-np.inf, 0.0), dtype=dt)[()]
        return np.asarray(-np.inf, dtype=arr.real.dtype)[()]
    if np.iscomplexobj(arr):
        return np.asarray(logabs + np.log(sign), dtype=dt)[()]
    if np.real(sign) < 0:
        raise ValueError(
            "logdet: determinant is negative; use logabsdet or a complex dtype"
        )
    return np.asarray(logabs, dtype=arr.real.dtype)[()]


def bunchkaufman(
    a,
    *,
    uplo="U",
    hermitian=None,
    check=True,
    threads=None,
    workspace=None,
    dtype=None,
):
    """Bunch-Kaufman LDLT factorization (``LDLTFactor`` with pivoting)."""
    return LDLTFactor(
        a,
        uplo=uplo,
        pivot=True,
        hermitian=hermitian,
        check=check,
        threads=threads,
        workspace=workspace,
        dtype=dtype,
    )


_ASSUME_A_VALUES = (
    None,
    "gen",
    "general",
    "lu",
    "pos",
    "positive definite",
    "positive",
    "cholesky",
    "spd",
    "sym",
    "symmetric",
    "her",
    "hermitian",
    "ldlt",
)


def _check_assume_a(assume_a):
    """Reject unsupported ``assume_a`` values up front, for dense and
    structured inputs alike."""
    if assume_a not in _ASSUME_A_VALUES:
        raise ValueError(
            "unsupported assume_a="
            f"{assume_a!r}; use None/'gen', 'pos'/'spd', or 'sym'/'her'"
        )


def _assume_hermitian(assume_a):
    """LDLT symmetry for ``assume_a``: ``'sym'`` is (complex) symmetric and
    ``'her'`` Hermitian, as in SciPy; ``'ldlt'`` keeps the default (Hermitian
    for complex input). Real matrices do not distinguish them."""
    if assume_a in ("her", "hermitian"):
        return True
    if assume_a in ("sym", "symmetric"):
        return False
    return None


def factorize(
    a,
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
    """Choose a factorization for ``a`` and return the factor object.

    Dense matrices use LU (or Cholesky/LDLT with ``assume_a='pos'``/``'sym'``/
    ``'her'``); triangular views return a :class:`TriangularFactor`;
    symmetric/Hermitian and packed symmetric/Hermitian views use LDLT.
    """
    from .structured import (
        is_structured,
        packed_like,
        symmetric_like,
        triangular_like,
    )

    _check_assume_a(assume_a)
    if is_structured(a):
        if triangular_like(a):
            return TriangularFactor(a)
        if symmetric_like(a) or packed_like(a):
            if assume_a in ("pos", "positive definite", "positive", "cholesky", "spd"):
                return CholeskyFactor(
                    a,
                    check=check,
                    threads=threads,
                    workspace=workspace,
                    dtype=dtype,
                )
            return LDLTFactor(
                a,
                pivot=pivot,
                check=check,
                threads=threads,
                workspace=workspace,
                dtype=dtype,
            )
    if assume_a in ("pos", "positive definite", "positive", "cholesky", "spd"):
        return CholeskyFactor(
            a,
            uplo="L" if lower else uplo,
            check=check,
            threads=threads,
            workspace=workspace,
            dtype=dtype,
        )
    if assume_a in ("sym", "symmetric", "her", "hermitian", "ldlt"):
        return LDLTFactor(
            a,
            uplo="L" if lower else uplo,
            pivot=pivot,
            hermitian=_assume_hermitian(assume_a),
            check=check,
            threads=threads,
            workspace=workspace,
            dtype=dtype,
        )
    if assume_a not in (None, "gen", "general", "lu"):
        raise ValueError(f"unsupported assume_a={assume_a!r}")
    return LUFactor(a, check=check, threads=threads, workspace=workspace, dtype=dtype)


def cholesky(
    a,
    lower=None,
    *,
    upper=None,
    uplo="U",
    check=True,
    threads=None,
    workspace=None,
    dtype=None,
):
    """Cholesky factor as an array (``L`` by default, or ``U = L.H``).

    ``upper=True`` (NumPy 2) or ``lower=False`` (SciPy) returns ``U``;
    contradictory ``lower``/``upper`` raise.
    """
    if upper is not None and lower is not None and bool(upper) == bool(lower):
        raise ValueError(f"cholesky: contradictory lower={lower!r} and upper={upper!r}")
    if upper is not None:
        lower = not upper
    elif lower is None:
        lower = True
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
    ``a[:, p] == Q @ R``).  ``mode='r'`` returns only ``R`` when unpivoted and
    ``(R, p)`` when pivoted.
    """
    if mode not in ("reduced", "complete", "r"):
        raise ValueError("qr mode must be 'reduced', 'complete' or 'r'")
    F = QRFactor(
        a,
        pivot=pivot,
        full=mode == "complete",
        threads=threads,
        workspace=workspace,
        dtype=dtype,
    )
    R = F.R
    if mode == "r":
        return (R, F.p) if pivot else R
    Q = F.Q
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


def _stacked(fn, a):
    """Apply a per-matrix function over the leading dimensions of a NumPy stack.

    ``numpy.linalg`` broadcasts its decompositions over ``(..., M, N)`` input;
    ``fn`` handles one matrix and returns an array or a tuple of arrays, which
    are stacked back with the batch shape in front.
    """
    arr = _as_stack(a)
    if arr is None:
        return fn(a)
    a = arr
    batch = a.shape[:-2]
    core = a.shape[-2:]
    if any(d == 0 for d in batch):
        # No matrices to visit; run one placeholder to learn the output shapes.
        probe = fn(np.zeros(core, dtype=a.dtype))
        parts = probe if isinstance(probe, tuple) else (probe,)
        out = tuple(
            result_array(np.empty(batch + np.shape(p), dtype=np.asarray(p).dtype))
            for p in parts
        )
        return out if isinstance(probe, tuple) else out[0]
    results = [fn(a[idx]) for idx in np.ndindex(*batch)]
    first = results[0]
    if isinstance(first, tuple):
        return tuple(
            result_array(
                np.stack([np.asarray(r[k]) for r in results]).reshape(
                    batch + np.shape(first[k])
                )
            )
            for k in range(len(first))
        )
    return result_array(
        np.stack([np.asarray(r) for r in results]).reshape(batch + np.shape(first))
    )


def _as_stack(a):
    """``a`` as a NumPy array when it is a stack of matrices (ndim > 2), else None.

    Accepts anything ``to_numpy`` does (nested lists, array-likes), as
    ``numpy.linalg`` and :func:`matrix_rank` do.
    """
    if isinstance(a, np.ndarray):
        return a if a.ndim > 2 else None
    arr = to_numpy(a)
    if arr is None:
        return None
    arr = np.asarray(arr)
    return arr if arr.ndim > 2 else None


def eig(a, *, threads=None, workspace=None, dtype=None):
    """General eigendecomposition ``(w, v)`` with ``a @ v == v * w``.

    Like ``numpy.linalg.eig`` (NumPy >= 2.6): complex eigenvalues ``w`` and
    eigenvectors as the columns of ``v``, also for real input. Stacked
    ``(..., M, M)`` input is decomposed per matrix.
    """

    def one(m):
        F = EigenFactor(
            m, hermitian=False, threads=threads, workspace=workspace, dtype=dtype
        )
        return F.values, F.vectors

    return _stacked(one, a)


def eigvals(a, *, threads=None, workspace=None, dtype=None):
    """Complex eigenvalues of a general matrix, like ``numpy.linalg.eigvals``."""

    def one(m):
        F = EigenFactor(
            m,
            hermitian=False,
            vectors=False,
            threads=threads,
            workspace=workspace,
            dtype=dtype,
        )
        return F.values

    return _stacked(one, a)


def eigh(a, UPLO="L", *, threads=None, workspace=None, dtype=None):
    """Symmetric/Hermitian eigendecomposition ``(w, v)``, like ``numpy.linalg.eigh``.

    Reads the ``UPLO`` triangle (``'L'`` default, as NumPy); ``w`` is real and
    ascending and ``v`` has orthonormal columns.
    """

    def one(m):
        F = EigenFactor(
            m,
            uplo=UPLO,
            hermitian=True,
            threads=threads,
            workspace=workspace,
            dtype=dtype,
        )
        return F.values, F.vectors

    return _stacked(one, a)


def eigvalsh(a, UPLO="L", *, threads=None, workspace=None, dtype=None):
    """Real ascending eigenvalues of a symmetric/Hermitian matrix."""

    def one(m):
        F = EigenFactor(
            m,
            uplo=UPLO,
            hermitian=True,
            vectors=False,
            threads=threads,
            workspace=workspace,
            dtype=dtype,
        )
        return F.values

    return _stacked(one, a)


def svd(
    a, full_matrices=True, compute_uv=True, *, threads=None, workspace=None, dtype=None
):
    """Singular value decomposition, like ``numpy.linalg.svd``.

    Returns ``(U, S, Vh)`` with ``a == U[:, :k] @ diag(S) @ Vh[:k, :]`` and
    ``S`` descending (``full_matrices=False`` gives thin factors), or just
    ``S`` when ``compute_uv=False``.
    """
    if not compute_uv:
        return svdvals(a, threads=threads, workspace=workspace, dtype=dtype)

    def one(m):
        F = SVDFactor(
            m,
            full=bool(full_matrices),
            threads=threads,
            workspace=workspace,
            dtype=dtype,
        )
        return F.U, F.S, F.Vt

    return _stacked(one, a)


def svdvals(a, *, threads=None, workspace=None, dtype=None):
    """Singular values, descending (per matrix for stacked input)."""

    def one(m):
        F = SVDFactor(
            m, vectors=False, threads=threads, workspace=workspace, dtype=dtype
        )
        return F.S

    return _stacked(one, a)


def cond(a, p=None):
    """Condition number: 2-norm ratio of singular values by default.

    Other ``p`` (1, -1, inf, -inf, 'fro') use ``norm(a, p) * norm(inv(a), p)``.
    An exactly zero smallest singular value (including the 0/0 of an all-zero
    matrix), or an exactly singular matrix for the other ``p``, gives ``inf``,
    as in ``numpy.linalg.cond``. Stacked input gives one value per matrix.
    """
    if _as_stack(a) is not None:
        return _stacked(lambda m: np.asarray(cond(m, p)), a)
    if p is None or p in (2, -2):
        s = np.asarray(svdvals(a))
        if s.size == 0:
            raise ValueError("cond of an empty matrix")
        with np.errstate(divide="ignore", invalid="ignore"):
            r = s[0] / s[-1] if p in (None, 2) else s[-1] / s[0]
        if np.isnan(r) and not np.isnan(s).any():
            r = np.asarray(np.inf, dtype=s.dtype)[()]
        return r
    shape = a.shape if hasattr(a, "shape") else np.shape(to_numpy(a))
    if 0 in tuple(shape):
        # As numpy.linalg.cond, for every p (not only the spectral ones).
        raise ValueError("cond of an empty matrix")
    try:
        ainv = inv(a)
    except SingularError:
        return np.inf
    return norm(a, ord=p) * norm(ainv, ord=p)


def matrix_rank(a, tol=None):
    """Numerical rank: singular values above ``tol`` (NumPy's default tolerance)."""
    if tol is not None and np.any(np.isnan(np.asarray(tol, dtype=float))):
        raise ValueError("matrix_rank: tol is NaN")
    arr = np.asarray(to_numpy(a))
    if arr.ndim < 2:
        return int(not np.all(arr == 0))
    if arr.ndim > 2:
        # Stacked input: one rank per matrix, like numpy.linalg.matrix_rank.
        batch = arr.shape[:-2]
        tols = None if tol is None else np.broadcast_to(np.asarray(tol), batch)
        out = np.empty(batch, dtype=np.intp)
        for idx in np.ndindex(*batch):
            out[idx] = matrix_rank(arr[idx], None if tols is None else tols[idx])
        return out
    s = np.asarray(svdvals(arr))
    if s.size == 0:
        return 0
    if tol is None:
        tol = s[0] * max(arr.shape) * np.finfo(s.dtype).eps
    return int(np.count_nonzero(s > tol))


def pinv(a, rcond=None, *, threads=None, workspace=None, dtype=None):
    """Moore-Penrose pseudo-inverse from Jabr's SVD (NumPy's default ``rcond=1e-15``)."""
    if rcond is None:
        rcond = 1e-15
    if np.any(np.isnan(np.asarray(rcond, dtype=float))):
        raise ValueError("pinv: rcond is NaN")
    stack = _as_stack(a)
    if stack is not None:
        a = stack
        batch = a.shape[:-2]
        rc = np.broadcast_to(np.asarray(rcond), batch)
        it = iter(np.ndindex(*batch))

        def one(m):
            # The empty-batch probe gets no index; any rcond gives its shape.
            idx = next(it, None)
            r = 1e-15 if idx is None else rc[idx]
            return pinv(m, r, threads=threads, workspace=workspace, dtype=dtype)

        return _stacked(one, a)
    F = SVDFactor(a, full=False, threads=threads, workspace=workspace, dtype=dtype)
    s = np.asarray(F._S)
    cutoff = rcond * (s[0] if s.size else 0)
    inv_s = np.where(s > cutoff, 1 / np.where(s > cutoff, s, 1), 0).astype(s.dtype)
    Vs = np.conjugate(F._Vt).T * inv_s[np.newaxis, :].astype(F.dtype)
    return matmul(Vs, np.conjugate(F._U).T)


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
    lower=None,
    trans="N",
    unit_diagonal=None,
    *,
    threads=None,
    workspace=None,
    dtype=None,
):
    """Solve a triangular system with the Zig TRSM kernel.

    Accepts the same ``lower``/``trans``/``unit_diagonal`` keywords as
    ``scipy.linalg.solve_triangular`` (trans may be 0/'N', 1/'T', 2/'C';
    ``lower`` and ``unit_diagonal`` default to false). Triangular/packed-
    triangular views dispatch with their own uplo/unit/op metadata; an
    explicit ``lower`` contradicting the view raises, as does
    ``unit_diagonal=False`` on a unit-diagonal view (``True`` treats the
    diagonal as ones).
    """
    from .structured import is_structured, triangular_like

    trans_arg = "C" if trans in (2, "C", "c") else trans
    if is_structured(a):
        if not triangular_like(a):
            raise TypeError("solve_triangular requires a triangular view")
        # The triangle as seen (a transposed view of an upper factor is lower).
        view_lower = (a.uplo == "L") != bool(getattr(a, "transposed", False))
        if lower is not None and bool(lower) != view_lower:
            raise InvalidArgument(
                f"solve_triangular: lower={lower!r} contradicts the "
                f"{'lower' if view_lower else 'upper'} triangular view"
            )
        if unit_diagonal is not None and not unit_diagonal and a.unit_diagonal:
            raise InvalidArgument(
                "solve_triangular: unit_diagonal=False contradicts the "
                "unit-diagonal view"
            )
        if unit_diagonal and not a.unit_diagonal:
            # As trsm's diag="U": treat the view's diagonal as ones.
            a = copy.copy(a)
            a.unit_diagonal = True
        return _structured_triangular_solve(
            a,
            b,
            trans=trans_arg,
            threads=threads,
            workspace=workspace,
            dtype=dtype,
        )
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
        upper=not bool(lower),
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
    piv_raw = np.asarray(piv)
    # An empty list (dtype float64) is the pivots of a 0x0 matrix.
    if piv_raw.size and piv_raw.dtype.kind not in "iu":
        raise TypeError(f"piv must hold integers, got dtype {piv_raw.dtype}")
    piv_np = piv_raw.astype(np.intp)
    if lu_np is None or lu_np.ndim != 2:
        raise TypeError("lu must be a 2-D array")
    m, n = lu_np.shape
    if m != n:
        raise DimensionMismatch("lu_solve requires a square compact LU matrix")
    if trans in ("N", "n", 0, None):
        op = None
    elif trans in ("T", "t", 1):
        op = OP_T
    elif trans in ("C", "c", "H", "h", 2):
        op = OP_C
    else:
        raise InvalidArgument(
            f"trans must be 'N', 'T' or 'C' (or 0, 1, 2), got {trans!r}"
        )
    # NumPy would wrap a negative pivot to the last rows and silently solve a
    # different system, so the pivots are checked like lu_factor's output.
    if piv_np.ndim != 1 or piv_np.shape[0] != min(m, n):
        raise DimensionMismatch(
            f"piv must be a 1-D array of {min(m, n)} pivots, got shape {piv_np.shape}"
        )
    for i, q in enumerate(piv_np):
        if not i <= q < m:
            raise InvalidArgument(
                f"piv[{i}] = {int(q)} is not a valid 0-based pivot (it must be in [{i}, {m}))"
            )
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
    if op is None:
        return F.solve(b, threads=threads, workspace=ws)
    # Transposed solves: solve U^T L^T P x = b or U^H L^H P x = b.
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
