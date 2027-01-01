"""BLAS levels 1–3 and packed routines backed by Zig ``libjabr``.

The signatures are Pythonic (keyword options, NumPy arrays), while following
BLAS semantics: matrices are row-major in the Python API, vectors may have a
negative stride, ``uplo``/``trans``/``diag``/``side`` accept the usual BLAS
letters, and rank updates use the Zig/UPLO convention of writing only the
selected triangle.  Pivots and indices in the surrounding package are 0-based.
"""

from __future__ import annotations

import numpy as np

from . import _capi
from ._array import prepare_operands, result_array, to_numpy
from ._errors import DimensionMismatch, InvalidArgument
from ._lib import (
    OP_C,
    OP_J,
    OP_N,
    OP_T,
    check_threads,
    promote_complex_scalar,
    resolve_workspace,
)
from ._util import (
    check_inplace_dtype,
    check_out,
    out_result,
    has_caller_storage,
    inplace_dtype_error,
    op_shape,
    parse_diag,
    parse_op,
    parse_side,
    parse_uplo,
)


def _ensure_workspace(workspace, dtype):
    return resolve_workspace(workspace, dtype)


def _prepare_arrays(*operands, dtype=None, complex_scalars=()):
    arrs = []
    for op in operands:
        arr = to_numpy(op)
        if arr is None:
            raise TypeError("expected an array-like value, got None")
        arrs.append(arr)
    dt = None
    from ._array import _as_working
    from ._lib import promote_dtype

    work = [_as_working(a) for a in arrs]
    dt = promote_dtype(work, dtype=dtype)
    for value in complex_scalars:
        dt = promote_complex_scalar(dt, value)
    converted = []
    for arr in work:
        if arr.dtype != dt or not arr.dtype.isnative:
            arr = np.asarray(arr, dtype=dt)
        converted.append(arr)
    return dt, converted


def _is_complex_scalar(value):
    return isinstance(value, complex) or np.iscomplexobj(value)


def _mutable(value, dtype, ndim, name, what):
    """Return ``(array, finish)`` for an in-place operand.

    A caller array is passed to libjabr as-is (strided layouts are handled by
    the descriptor); one whose dtype or byte order differs from the working
    dtype raises :class:`InvalidArgument` and is left untouched, instead of
    silently computing in a converted copy and narrowing it back.
    """
    orig = to_numpy(value)
    if orig is None:
        raise TypeError("expected an array-like value, got None")
    if orig.ndim != ndim:
        kind = "vector" if ndim == 1 else "matrix"
        raise ValueError(f"expected a {ndim}-D {kind}, got {orig.ndim}-D")
    if has_caller_storage(value, orig):
        if orig.dtype != dtype or not orig.dtype.isnative:
            raise inplace_dtype_error(name, what, orig, dtype)
        return orig, lambda: orig
    work = np.array(orig, dtype=dtype, order="C", copy=True)
    return work, lambda: result_array(work)


def _mutable_vec(value, dtype, name, what):
    """Return ``(c_array, finish)`` for an in-place vector operand."""
    return _mutable(value, dtype, 1, name, what)


def _mutable_mat(value, dtype, name, what):
    """Return ``(c_array, finish)`` for an in-place matrix operand."""
    return _mutable(value, dtype, 2, name, what)


def _same_view(a, b):
    """Whether two arrays are exactly the same elements (same start, shape,
    strides and dtype), so copying one into the other is a no-op. Merely
    overlapping views (``x.T``, a shifted slice) need the copy, which NumPy
    makes overlap-safe."""
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and a.strides == b.strides
        and a.__array_interface__["data"][0] == b.__array_interface__["data"][0]
    )


def _copy_x_into_out(work, xw, name):
    """Seed an ``out=`` array with ``x`` for an in-place triangular kernel.

    ``out=x`` (the same view) computes in place with no copy; a distinct
    ``out`` receives ``x`` (the kernel's output buffer); an ``out`` that merely
    overlaps ``x`` would need a hidden temporary, so it raises.
    """
    if _same_view(work, xw):
        return
    if np.shares_memory(work, xw):
        raise InvalidArgument(
            f"{name}: out partially overlaps x; pass out=x to compute in place "
            "or a separate out array (Jabr never copies silently)"
        )
    np.copyto(work, xw)


def _matrix_out(out, shape, dtype, *, copy_existing=True, avoid=(), name="out"):
    """Return ``(work, finish)`` for a 2-D output array.

    ``out`` is written by libjabr directly: it must have exactly the result
    dtype and a layout the C ABI can describe, and must not overlap ``avoid``
    (the inputs); otherwise :class:`InvalidArgument` is raised (no temporary
    and no casting). ``copy_existing`` is kept for call-site documentation:
    the kernel reads ``out``'s existing values in place.
    """
    if out is None:
        work = np.empty(shape, dtype=dtype, order="C")
        return work, lambda: result_array(work)
    target = check_out(out, shape, dtype, name, avoid=avoid)
    return target, lambda: out_result(out, target)


# ---------------------------------------------------------------------------
# Level 1
# ---------------------------------------------------------------------------


def dotu(x, y, *, workspace=None, dtype=None):
    """Unconjugated dot product ``sum(x*y)`` (NumPy ``dot`` semantics)."""
    dt, [xw, yw] = _prepare_arrays(x, y, dtype=dtype)
    ws = _ensure_workspace(workspace, dt)
    return _capi.dot(ws, xw, yw, conjugate=False)


def dot(x, y, *, workspace=None, dtype=None):
    """Alias for :func:`dotu` (unconjugated inner product)."""
    return dotu(x, y, workspace=workspace, dtype=dtype)


def dotc(x, y, *, workspace=None, dtype=None):
    """Conjugated dot product ``sum(conj(x)*y)``."""
    dt, [xw, yw] = _prepare_arrays(x, y, dtype=dtype)
    ws = _ensure_workspace(workspace, dt)
    return _capi.dot(ws, xw, yw, conjugate=True)


def nrm2(x, *, workspace=None, dtype=None):
    """Overflow-safe Euclidean norm of a vector."""
    dt, [xw] = _prepare_arrays(x, dtype=dtype)
    ws = _ensure_workspace(workspace, dt)
    return _capi.nrm2(ws, xw)


def asum(x, *, workspace=None, dtype=None):
    """BLAS asum: ``sum(|re(x)| + |im(x)|)``."""
    dt, [xw] = _prepare_arrays(x, dtype=dtype)
    ws = _ensure_workspace(workspace, dt)
    return _capi.asum(ws, xw)


def iamax(x, *, workspace=None, dtype=None):
    """0-based index of the largest ``|re| + |im|`` element, or -1 if empty."""
    dt, [xw] = _prepare_arrays(x, dtype=dtype)
    ws = _ensure_workspace(workspace, dt)
    r = _capi.iamax(ws, xw)
    return r - 1 if r > 0 else -1


def axpy(alpha, x, y, *, workspace=None, dtype=None):
    """``y <- alpha*x + y`` in place (returns the modified/new ``y``)."""
    dt, [xw, _] = _prepare_arrays(x, y, dtype=dtype, complex_scalars=(alpha,))
    yw, finish = _mutable_vec(y, dt, "axpy", "y")
    ws = _ensure_workspace(workspace, dt)
    _capi.axpy(ws, dt.type(alpha), xw, yw)
    return finish()


def axpby(alpha, x, beta, y, *, workspace=None, dtype=None):
    """``y <- alpha*x + beta*y`` in place."""
    dt, [xw, _] = _prepare_arrays(x, y, dtype=dtype, complex_scalars=(alpha, beta))
    yw, finish = _mutable_vec(y, dt, "axpby", "y")
    ws = _ensure_workspace(workspace, dt)
    _capi.axpby(ws, dt.type(alpha), xw, dt.type(beta), yw)
    return finish()


def scal(alpha, x, *, workspace=None, dtype=None):
    """``x <- alpha*x`` in place."""
    dt, _ = _prepare_arrays(x, dtype=dtype, complex_scalars=(alpha,))
    xw, finish = _mutable_vec(x, dt, "scal", "x")
    ws = _ensure_workspace(workspace, dt)
    _capi.scal(ws, dt.type(alpha), xw)
    return finish()


def copy(x, y=None, *, workspace=None, dtype=None):
    """Copy vector ``x`` to ``y`` (or return a new array if ``y`` is None)."""
    if y is None:
        dt, [xw] = _prepare_arrays(x, dtype=dtype)
        ws = _ensure_workspace(workspace, dt)
        out = np.empty_like(xw, order="C")
        _capi.copy(ws, xw, out)
        return result_array(out)
    dt, [xw, _] = _prepare_arrays(x, y, dtype=dtype)
    ws = _ensure_workspace(workspace, dt)
    yw, finish = _mutable_vec(y, dt, "copy", "y")
    _capi.copy(ws, xw, yw)
    return finish()


def swap(x, y, *, workspace=None, dtype=None):
    """Swap the contents of vectors ``x`` and ``y`` in place."""
    dt, [xw0, yw0] = _prepare_arrays(x, y, dtype=dtype)
    xw, fx = _mutable_vec(x, dt, "swap", "x")
    yw, fy = _mutable_vec(y, dt, "swap", "y")
    ws = _ensure_workspace(workspace, dt)
    _capi.swap(ws, xw, yw)
    return fx(), fy()


def rot(x, y, c, s, *, workspace=None, dtype=None):
    """Apply a plane rotation ``(x, y) <- (c*x + s*y, c*y - conj(s)*x)``."""
    dt, _ = _prepare_arrays(x, y, dtype=dtype, complex_scalars=(s,))
    xw, fx = _mutable_vec(x, dt, "rot", "x")
    yw, fy = _mutable_vec(y, dt, "rot", "y")
    ws = _ensure_workspace(workspace, dt)
    _capi.rot(ws, xw, yw, c, dt.type(s))
    return fx(), fy()


def rotg(a, b, *, workspace=None, dtype=None):
    """Construct a Givens rotation; returns ``(r, c, s)``."""
    dt, _ = _prepare_arrays(np.asarray([a, b]), dtype=dtype)
    ws = _ensure_workspace(workspace, dt)
    return _capi.rotg(ws, dt.type(a), dt.type(b))


def rotm(x, y, param, *, workspace=None, dtype=None):
    """Apply a modified Givens rotation (real types only)."""
    # The working dtype comes from x and y (not a float64 placeholder), so
    # float32 vectors rotate in place in float32.
    dt, _ = _prepare_arrays(x, y, dtype=dtype)
    if np.iscomplexobj(np.empty(0, dtype=dt)):
        raise TypeError("rotm is only defined for real types")
    xw, fx = _mutable_vec(x, dt, "rotm", "x")
    yw, fy = _mutable_vec(y, dt, "rotm", "y")
    ws = _ensure_workspace(workspace, dt)
    _capi.rotm(ws, xw, yw, param)
    return fx(), fy()


def rotmg(d1, d2, x1, y1, *, workspace=None, dtype=None):
    """Construct a modified Givens rotation; returns ``(d1, d2, x1, param)``."""
    dt, _ = _prepare_arrays(np.asarray([d1, d2, x1, y1]), dtype=dtype)
    if np.iscomplexobj(np.empty(0, dtype=dt)):
        raise TypeError("rotmg is only defined for real types")
    ws = _ensure_workspace(workspace, dt)
    d1o, d2o, x1o, param = _capi.rotmg(ws, d1, d2, x1, y1)
    real_dt = np.zeros(0, dtype=dt).real.dtype
    return d1o, d2o, x1o, np.asarray(param, dtype=real_dt)


# ---------------------------------------------------------------------------
# Level 2
# ---------------------------------------------------------------------------


def gemv(
    a,
    x,
    *,
    alpha=1,
    beta=0,
    y=None,
    trans="N",
    workspace=None,
    threads=None,
    dtype=None,
):
    """``y <- alpha*op(A)*x + beta*y``."""
    operands = [a, x] if y is None else [a, x, y]
    dt, converted = _prepare_arrays(
        *operands, dtype=dtype, complex_scalars=(alpha, beta)
    )
    aw, xw = converted[0], converted[1]
    op = parse_op(trans)
    ws = _ensure_workspace(workspace, dt)
    result_len = op_shape(aw.shape, op)[0]
    if y is None:
        yw = np.zeros(result_len, dtype=dt, order="C")
        finish = lambda: result_array(yw)
    else:
        yw, finish = _mutable_vec(y, dt, "gemv", "y")
    _capi.gemv(ws, aw, xw, yw, dt.type(alpha), dt.type(beta), op_a=op)
    return finish()


def gbmv(
    ab, m, kl, ku, x, *, alpha=1, beta=0, y=None, trans="N", workspace=None, dtype=None
):
    """Band matrix-vector product ``y <- alpha*op(A)*x + beta*y``."""
    operands = [ab, x] if y is None else [ab, x, y]
    dt, converted = _prepare_arrays(
        *operands, dtype=dtype, complex_scalars=(alpha, beta)
    )
    abw, xw = converted[0], converted[1]
    op = parse_op(trans)
    n = abw.shape[1]
    result_len = m if op in (OP_N, OP_J) else n
    ws = _ensure_workspace(workspace, dt)
    if y is None:
        yw = np.zeros(result_len, dtype=dt, order="C")
        finish = lambda: result_array(yw)
    else:
        yw, finish = _mutable_vec(y, dt, "gbmv", "y")
    _capi.gbmv(
        ws,
        abw,
        int(m),
        int(kl),
        int(ku),
        xw,
        yw,
        dt.type(alpha),
        dt.type(beta),
        op_a=op,
    )
    return finish()


def symv(
    a,
    x,
    *,
    alpha=1,
    beta=0,
    y=None,
    uplo="U",
    hermitian=None,
    conj_a=False,
    workspace=None,
    dtype=None,
):
    """Symmetric/Hermitian matrix-vector product."""
    operands = [a, x] if y is None else [a, x, y]
    dt, converted = _prepare_arrays(
        *operands, dtype=dtype, complex_scalars=(alpha, beta)
    )
    aw, xw = converted[0], converted[1]
    upper = parse_uplo(uplo) == "U"
    if hermitian is None:
        hermitian = np.iscomplexobj(aw)
    ws = _ensure_workspace(workspace, dt)
    if y is None:
        yw = np.zeros(xw.shape[0], dtype=dt, order="C")
        finish = lambda: result_array(yw)
    else:
        yw, finish = _mutable_vec(y, dt, "symv", "y")
    _capi.symv(
        ws,
        aw,
        xw,
        yw,
        dt.type(alpha),
        dt.type(beta),
        upper=upper,
        herm=bool(hermitian),
        conj_a=bool(conj_a),
    )
    return finish()


def hemv(a, x, **kwargs):
    """Hermitian matrix-vector product (``hermitian=True``)."""
    kwargs["hermitian"] = True
    return symv(a, x, **kwargs)


def sbmv(
    ab,
    k,
    x,
    *,
    alpha=1,
    beta=0,
    y=None,
    uplo="U",
    hermitian=None,
    conj_a=False,
    workspace=None,
    dtype=None,
):
    """Symmetric/Hermitian band matrix-vector product."""
    operands = [ab, x] if y is None else [ab, x, y]
    dt, converted = _prepare_arrays(
        *operands, dtype=dtype, complex_scalars=(alpha, beta)
    )
    abw, xw = converted[0], converted[1]
    upper = parse_uplo(uplo) == "U"
    if hermitian is None:
        hermitian = np.iscomplexobj(abw)
    ws = _ensure_workspace(workspace, dt)
    if y is None:
        yw = np.zeros(xw.shape[0], dtype=dt, order="C")
        finish = lambda: result_array(yw)
    else:
        yw, finish = _mutable_vec(y, dt, "sbmv", "y")
    _capi.sbmv(
        ws,
        abw,
        int(k),
        xw,
        yw,
        dt.type(alpha),
        dt.type(beta),
        upper=upper,
        herm=bool(hermitian),
        conj_a=bool(conj_a),
    )
    return finish()


def spmv(
    ap,
    n,
    x,
    *,
    alpha=1,
    beta=0,
    y=None,
    uplo="U",
    hermitian=None,
    conj_a=False,
    workspace=None,
    dtype=None,
):
    """Packed symmetric/Hermitian matrix-vector product."""
    operands = [ap, x] if y is None else [ap, x, y]
    dt, converted = _prepare_arrays(
        *operands, dtype=dtype, complex_scalars=(alpha, beta)
    )
    apw, xw = converted[0], converted[1]
    upper = parse_uplo(uplo) == "U"
    if hermitian is None:
        hermitian = np.iscomplexobj(apw)
    ws = _ensure_workspace(workspace, dt)
    if y is None:
        yw = np.zeros(int(n), dtype=dt, order="C")
        finish = lambda: result_array(yw)
    else:
        yw, finish = _mutable_vec(y, dt, "spmv", "y")
    _capi.spmv(
        ws,
        apw,
        int(n),
        xw,
        yw,
        dt.type(alpha),
        dt.type(beta),
        upper=upper,
        herm=bool(hermitian),
        conj_a=bool(conj_a),
    )
    return finish()


def trmv(a, x, *, uplo="U", trans="N", diag="N", workspace=None, dtype=None):
    """Triangular matrix-vector product ``x <- op(A)*x`` in place."""
    dt, [aw, _] = _prepare_arrays(a, x, dtype=dtype)
    xw, finish = _mutable_vec(x, dt, "trmv", "x")
    ws = _ensure_workspace(workspace, dt)
    _capi.trmv(
        ws,
        aw,
        xw,
        upper=parse_uplo(uplo) == "U",
        op_a=parse_op(trans),
        unit=parse_diag(diag),
    )
    return finish()


def trsv(a, x, *, uplo="U", trans="N", diag="N", workspace=None, dtype=None):
    """Triangular solve ``op(A)*x <- x`` in place."""
    dt, [aw, _] = _prepare_arrays(a, x, dtype=dtype)
    xw, finish = _mutable_vec(x, dt, "trsv", "x")
    ws = _ensure_workspace(workspace, dt)
    _capi.trsv(
        ws,
        aw,
        xw,
        upper=parse_uplo(uplo) == "U",
        op_a=parse_op(trans),
        unit=parse_diag(diag),
    )
    return finish()


def tbmv(ab, k, x, *, uplo="U", trans="N", diag="N", workspace=None, dtype=None):
    """Band triangular matrix-vector product in place."""
    dt, [abw, _] = _prepare_arrays(ab, x, dtype=dtype)
    xw, finish = _mutable_vec(x, dt, "tbmv", "x")
    ws = _ensure_workspace(workspace, dt)
    _capi.tbmv(
        ws,
        abw,
        int(k),
        xw,
        upper=parse_uplo(uplo) == "U",
        op_a=parse_op(trans),
        unit=parse_diag(diag),
    )
    return finish()


def tbsv(ab, k, x, *, uplo="U", trans="N", diag="N", workspace=None, dtype=None):
    """Band triangular solve in place."""
    dt, [abw, _] = _prepare_arrays(ab, x, dtype=dtype)
    xw, finish = _mutable_vec(x, dt, "tbsv", "x")
    ws = _ensure_workspace(workspace, dt)
    _capi.tbsv(
        ws,
        abw,
        int(k),
        xw,
        upper=parse_uplo(uplo) == "U",
        op_a=parse_op(trans),
        unit=parse_diag(diag),
    )
    return finish()


def tpmv(ap, n, x, *, uplo="U", trans="N", diag="N", workspace=None, dtype=None):
    """Packed triangular matrix-vector product in place."""
    dt, [apw, _] = _prepare_arrays(ap, x, dtype=dtype)
    xw, finish = _mutable_vec(x, dt, "tpmv", "x")
    ws = _ensure_workspace(workspace, dt)
    _capi.tpmv(
        ws,
        apw,
        int(n),
        xw,
        upper=parse_uplo(uplo) == "U",
        op_a=parse_op(trans),
        unit=parse_diag(diag),
    )
    return finish()


def tpsv(ap, n, x, *, uplo="U", trans="N", diag="N", workspace=None, dtype=None):
    """Packed triangular solve in place."""
    dt, [apw, _] = _prepare_arrays(ap, x, dtype=dtype)
    xw, finish = _mutable_vec(x, dt, "tpsv", "x")
    ws = _ensure_workspace(workspace, dt)
    _capi.tpsv(
        ws,
        apw,
        int(n),
        xw,
        upper=parse_uplo(uplo) == "U",
        op_a=parse_op(trans),
        unit=parse_diag(diag),
    )
    return finish()


def ger(a, x, y, *, alpha=1, conj_y=False, workspace=None, dtype=None):
    """Rank-1 update ``A <- A + alpha*x*y.T`` (or ``y.H`` if conj_y)."""
    dt, [aw0, xw, yw] = _prepare_arrays(a, x, y, dtype=dtype, complex_scalars=(alpha,))
    aw, finish = _mutable_mat(a, dt, "ger", "a")
    ws = _ensure_workspace(workspace, dt)
    _capi.ger(ws, aw, xw, yw, dt.type(alpha), conj_y=bool(conj_y))
    return finish()


def geru(a, x, y, **kwargs):
    kwargs.setdefault("conj_y", False)
    return ger(a, x, y, **kwargs)


def gerc(a, x, y, **kwargs):
    kwargs.setdefault("conj_y", True)
    return ger(a, x, y, **kwargs)


def syr(a, x, *, alpha=1, uplo="U", hermitian=False, workspace=None, dtype=None):
    """Rank-1 symmetric/Hermitian update of one triangle of ``a``."""
    dt, [aw0, xw] = _prepare_arrays(a, x, dtype=dtype, complex_scalars=(alpha,))
    aw, finish = _mutable_mat(a, dt, "syr", "a")
    ws = _ensure_workspace(workspace, dt)
    if hermitian and _is_complex_scalar(alpha) and complex(alpha).imag != 0:
        raise ValueError("Hermitian rank-1 update requires a real alpha")
    _capi.syr(
        ws, aw, xw, dt.type(alpha), upper=parse_uplo(uplo) == "U", herm=bool(hermitian)
    )
    return finish()


def her(a, x, **kwargs):
    kwargs["hermitian"] = True
    return syr(a, x, **kwargs)


def spr(ap, n, x, *, alpha=1, uplo="U", hermitian=False, workspace=None, dtype=None):
    """Packed symmetric/Hermitian rank-1 update of ``ap`` in place."""
    dt, [apw, xw] = _prepare_arrays(ap, x, dtype=dtype, complex_scalars=(alpha,))
    check_inplace_dtype(ap, dt, "spr", "ap")
    ws = _ensure_workspace(workspace, dt)
    if hermitian and _is_complex_scalar(alpha) and complex(alpha).imag != 0:
        raise ValueError("Hermitian rank-1 update requires a real alpha")
    _capi.spr(
        ws,
        apw,
        int(n),
        xw,
        dt.type(alpha),
        upper=parse_uplo(uplo) == "U",
        herm=bool(hermitian),
    )
    return result_array(apw)


def herp(ap, n, x, **kwargs):
    kwargs["hermitian"] = True
    return spr(ap, n, x, **kwargs)


def syr2(a, x, y, *, alpha=1, uplo="U", hermitian=False, workspace=None, dtype=None):
    """Rank-2 symmetric/Hermitian update of one triangle of ``a``."""
    dt, [aw0, xw, yw] = _prepare_arrays(a, x, y, dtype=dtype, complex_scalars=(alpha,))
    aw, finish = _mutable_mat(a, dt, "syr2", "a")
    ws = _ensure_workspace(workspace, dt)
    _capi.syr2(
        ws,
        aw,
        xw,
        yw,
        dt.type(alpha),
        upper=parse_uplo(uplo) == "U",
        herm=bool(hermitian),
    )
    return finish()


def her2(a, x, y, **kwargs):
    kwargs["hermitian"] = True
    return syr2(a, x, y, **kwargs)


def spr2(
    ap, n, x, y, *, alpha=1, uplo="U", hermitian=False, workspace=None, dtype=None
):
    """Packed symmetric/Hermitian rank-2 update of ``ap`` in place."""
    dt, [apw, xw, yw] = _prepare_arrays(ap, x, y, dtype=dtype, complex_scalars=(alpha,))
    check_inplace_dtype(ap, dt, "spr2", "ap")
    ws = _ensure_workspace(workspace, dt)
    _capi.spr2(
        ws,
        apw,
        int(n),
        xw,
        yw,
        dt.type(alpha),
        upper=parse_uplo(uplo) == "U",
        herm=bool(hermitian),
    )
    return result_array(apw)


def her2p(ap, n, x, y, **kwargs):
    kwargs["hermitian"] = True
    return spr2(ap, n, x, y, **kwargs)


# ---------------------------------------------------------------------------
# Level 3
# ---------------------------------------------------------------------------


def gemm(
    a,
    b,
    *,
    alpha=1,
    beta=0,
    trans_a="N",
    trans_b="N",
    out=None,
    threads=None,
    workspace=None,
    dtype=None,
):
    """``C <- alpha*op(A)*op(B) + beta*C`` (NumPy-style ``@`` with options)."""
    dt, [aw, bw] = _prepare_arrays(a, b, dtype=dtype, complex_scalars=(alpha, beta))
    opa, opb = parse_op(trans_a), parse_op(trans_b)
    sa, sb = op_shape(aw.shape, opa), op_shape(bw.shape, opb)
    if sa[1] != sb[0]:
        raise DimensionMismatch(f"gemm dimension mismatch: {sa} x {sb}")
    shape = (sa[0], sb[1])
    ws = _ensure_workspace(workspace, dt)
    threads = check_threads(threads)
    # C is not read when beta == 0, so out need not be copied in.
    work, finish = _matrix_out(
        out, shape, dt, copy_existing=beta != 0, avoid=(to_numpy(a), to_numpy(b))
    )
    if out is None and beta != 0:
        work.fill(0)
    _capi.gemm(
        ws,
        work,
        aw,
        bw,
        dt.type(alpha),
        dt.type(beta),
        op_a=opa,
        op_b=opb,
        threads=threads,
    )
    return finish()


def gemmt(
    a,
    b,
    *,
    alpha=1,
    beta=0,
    trans_a="N",
    trans_b="N",
    uplo="U",
    out=None,
    threads=None,
    workspace=None,
    dtype=None,
):
    """One triangle of ``alpha*op(A)*op(B) + beta*C``."""
    dt, [aw, bw] = _prepare_arrays(a, b, dtype=dtype, complex_scalars=(alpha, beta))
    opa, opb = parse_op(trans_a), parse_op(trans_b)
    sa, sb = op_shape(aw.shape, opa), op_shape(bw.shape, opb)
    if sa[1] != sb[0] or sa[0] != sb[1]:
        raise DimensionMismatch(f"gemmt needs square C, got {sa} x {sb}")
    shape = (sa[0], sa[0])
    ws = _ensure_workspace(workspace, dt)
    threads = check_threads(threads)
    work, finish = _matrix_out(
        out,
        shape,
        dt,
        copy_existing=True,
        avoid=(to_numpy(a), to_numpy(b)),
    )
    if out is None:
        work.fill(0)
    _capi.gemmt(
        ws,
        work,
        aw,
        bw,
        dt.type(alpha),
        dt.type(beta),
        upper=parse_uplo(uplo) == "U",
        op_a=opa,
        op_b=opb,
        threads=threads,
    )
    return finish()


def _rankk_common(
    a,
    b,
    *,
    alpha,
    beta,
    trans_a,
    trans_b,
    uplo,
    hermitian,
    out,
    threads,
    workspace,
    dtype,
):
    operands = [a] if b is None else [a, b]
    dt, converted = _prepare_arrays(
        *operands, dtype=dtype, complex_scalars=(alpha, beta)
    )
    aw = converted[0]
    opa = parse_op(trans_a)
    sa = op_shape(aw.shape, opa)
    if b is not None:
        bw = converted[1]
        opb = parse_op(trans_b)
        sb = op_shape(bw.shape, opb)
        if sa != sb:
            raise DimensionMismatch(f"rank-k operand shapes differ: {sa} vs {sb}")
    else:
        bw = None
        opb = OP_N
    n = sa[0]
    if hermitian and _is_complex_scalar(beta) and complex(beta).imag != 0:
        raise ValueError("Hermitian rank-k update requires a real beta")
    if (
        hermitian
        and b is None
        and _is_complex_scalar(alpha)
        and complex(alpha).imag != 0
    ):
        raise ValueError("HERK requires a real alpha")
    ws = _ensure_workspace(workspace, dt)
    threads = check_threads(threads)
    shape = (n, n)
    work, finish = _matrix_out(
        out,
        shape,
        dt,
        copy_existing=True,
        avoid=(to_numpy(a), to_numpy(b) if b is not None else None),
    )
    if out is None:
        work.fill(0)
    _capi.rankk(
        ws,
        work,
        aw,
        bw,
        dt.type(alpha),
        dt.type(beta),
        upper=parse_uplo(uplo) == "U",
        herm=bool(hermitian),
        op_a=opa,
        op_b=opb,
        threads=threads,
    )
    return finish()


def syrk(
    a,
    *,
    alpha=1,
    beta=0,
    trans="N",
    uplo="U",
    out=None,
    threads=None,
    workspace=None,
    dtype=None,
):
    """Symmetric rank-k update ``C <- alpha*op(A)*op(A).T + beta*C``."""
    return _rankk_common(
        a,
        None,
        alpha=alpha,
        beta=beta,
        trans_a=trans,
        trans_b="N",
        uplo=uplo,
        hermitian=False,
        out=out,
        threads=threads,
        workspace=workspace,
        dtype=dtype,
    )


def herk(
    a,
    *,
    alpha=1,
    beta=0,
    trans="N",
    uplo="U",
    out=None,
    threads=None,
    workspace=None,
    dtype=None,
):
    """Hermitian rank-k update ``C <- alpha*op(A)*op(A).H + beta*C``."""
    return _rankk_common(
        a,
        None,
        alpha=alpha,
        beta=beta,
        trans_a=trans,
        trans_b="N",
        uplo=uplo,
        hermitian=True,
        out=out,
        threads=threads,
        workspace=workspace,
        dtype=dtype,
    )


def syr2k(
    a,
    b,
    *,
    alpha=1,
    beta=0,
    trans_a="N",
    trans_b="N",
    uplo="U",
    out=None,
    threads=None,
    workspace=None,
    dtype=None,
):
    """Symmetric rank-2k update."""
    return _rankk_common(
        a,
        b,
        alpha=alpha,
        beta=beta,
        trans_a=trans_a,
        trans_b=trans_b,
        uplo=uplo,
        hermitian=False,
        out=out,
        threads=threads,
        workspace=workspace,
        dtype=dtype,
    )


def her2k(
    a,
    b,
    *,
    alpha=1,
    beta=0,
    trans_a="N",
    trans_b="N",
    uplo="U",
    out=None,
    threads=None,
    workspace=None,
    dtype=None,
):
    """Hermitian rank-2k update."""
    return _rankk_common(
        a,
        b,
        alpha=alpha,
        beta=beta,
        trans_a=trans_a,
        trans_b=trans_b,
        uplo=uplo,
        hermitian=True,
        out=out,
        threads=threads,
        workspace=workspace,
        dtype=dtype,
    )


def symm(
    a,
    b,
    *,
    side="L",
    uplo="U",
    hermitian=False,
    conj_a=False,
    alpha=1,
    beta=0,
    trans_b="N",
    out=None,
    threads=None,
    workspace=None,
    dtype=None,
):
    """Symmetric/Hermitian matrix-matrix product ``SYMM``/``HEMM``."""
    dt, [aw, bw] = _prepare_arrays(a, b, dtype=dtype, complex_scalars=(alpha, beta))
    opb = parse_op(trans_b)
    sb = op_shape(bw.shape, opb)
    side_left = parse_side(side) == "L"
    if side_left:
        if aw.shape[0] != aw.shape[1] or sb[0] != aw.shape[1]:
            raise DimensionMismatch(
                f"symm dimension mismatch: A {aw.shape}, op(B) {sb}"
            )
        shape = (aw.shape[0], sb[1])
    else:
        if aw.shape[0] != aw.shape[1] or sb[1] != aw.shape[0]:
            raise DimensionMismatch(
                f"symm dimension mismatch: A {aw.shape}, op(B) {sb}"
            )
        shape = (sb[0], aw.shape[1])
    ws = _ensure_workspace(workspace, dt)
    threads = check_threads(threads)
    work, finish = _matrix_out(
        out,
        shape,
        dt,
        copy_existing=beta != 0,
        avoid=(to_numpy(a), to_numpy(b)),
    )
    if out is None:
        work.fill(0)
    _capi.symm(
        ws,
        work,
        aw,
        bw,
        dt.type(alpha),
        dt.type(beta),
        upper=parse_uplo(uplo) == "U",
        herm=bool(hermitian),
        conj_a=bool(conj_a),
        op_b=opb,
        side_left=side_left,
        threads=threads,
    )
    return finish()


def hemm(a, b, **kwargs):
    kwargs["hermitian"] = True
    return symm(a, b, **kwargs)


def _trmm_solve(
    fn_name, a, x, *, side, uplo, trans_a, diag, alpha, out, threads, workspace, dtype
):
    dt, [aw, xw] = _prepare_arrays(a, x, dtype=dtype, complex_scalars=(alpha,))
    x_np = to_numpy(x)
    if x_np is None or xw.ndim != 2:
        raise ValueError("x for trmm/trsm must be a 2-D matrix")
    side_left = parse_side(side) == "L"
    n = aw.shape[0]
    if side_left:
        if xw.shape[0] != n:
            raise DimensionMismatch(
                f"trmm/trsm dimension mismatch: A {aw.shape}, X {xw.shape}"
            )
    else:
        if xw.shape[1] != n:
            raise DimensionMismatch(
                f"trmm/trsm dimension mismatch: A {aw.shape}, X {xw.shape}"
            )
    ws = _ensure_workspace(workspace, dt)
    threads = check_threads(threads)
    if out is None:
        work = np.array(xw, dtype=dt, order="C", copy=True)
        finish = lambda: result_array(work)
    else:
        work, finish = _matrix_out(
            out, xw.shape, dt, copy_existing=False, avoid=(to_numpy(a),)
        )
        _copy_x_into_out(work, xw, fn_name)
    fn = getattr(_capi, fn_name)
    fn(
        ws,
        aw,
        work,
        dt.type(alpha),
        upper=parse_uplo(uplo) == "U",
        op_a=parse_op(trans_a),
        unit=parse_diag(diag),
        side_left=side_left,
        threads=threads,
    )
    return finish()


def trmm(
    a,
    x,
    *,
    side="L",
    uplo="U",
    trans_a="N",
    diag="N",
    alpha=1,
    out=None,
    threads=None,
    workspace=None,
    dtype=None,
):
    """Triangular matrix-matrix product; returns a new array unless ``out``."""
    return _trmm_solve(
        "trmm",
        a,
        x,
        side=side,
        uplo=uplo,
        trans_a=trans_a,
        diag=diag,
        alpha=alpha,
        out=out,
        threads=threads,
        workspace=workspace,
        dtype=dtype,
    )


def trsm(
    a,
    x,
    *,
    side="L",
    uplo="U",
    trans_a="N",
    diag="N",
    alpha=1,
    out=None,
    threads=None,
    workspace=None,
    dtype=None,
):
    """Triangular solve with a matrix RHS; returns a new array unless ``out``."""
    return _trmm_solve(
        "trsm",
        a,
        x,
        side=side,
        uplo=uplo,
        trans_a=trans_a,
        diag=diag,
        alpha=alpha,
        out=out,
        threads=threads,
        workspace=workspace,
        dtype=dtype,
    )


def spmm(
    ap,
    n,
    b,
    *,
    uplo="U",
    hermitian=False,
    conj_a=False,
    alpha=1,
    beta=0,
    side="L",
    out=None,
    workspace=None,
    dtype=None,
):
    """Packed symmetric/Hermitian matrix-matrix product."""
    dt, [apw, bw] = _prepare_arrays(ap, b, dtype=dtype, complex_scalars=(alpha, beta))
    side_left = parse_side(side) == "L"
    n = int(n)
    if side_left:
        if bw.shape[0] != n:
            raise DimensionMismatch(f"spmm: B has {bw.shape[0]} rows, expected {n}")
        shape = (n, bw.shape[1])
    else:
        if bw.shape[1] != n:
            raise DimensionMismatch(f"spmm: B has {bw.shape[1]} cols, expected {n}")
        shape = (bw.shape[0], n)
    ws = _ensure_workspace(workspace, dt)
    work, finish = _matrix_out(
        out, shape, dt, copy_existing=beta != 0, avoid=(to_numpy(b),)
    )
    if out is None:
        work.fill(0)
    _capi.spmm(
        ws,
        apw,
        n,
        bw,
        work,
        dt.type(alpha),
        dt.type(beta),
        upper=parse_uplo(uplo) == "U",
        herm=bool(hermitian),
        conj_a=bool(conj_a),
        side_left=side_left,
    )
    return finish()


def _packed_tri(
    fn_name, ap, n, x, *, alpha, uplo, trans_a, diag, side, out, workspace, dtype
):
    dt, [apw, xw] = _prepare_arrays(ap, x, dtype=dtype, complex_scalars=(alpha,))
    if xw.ndim != 2:
        raise ValueError("x for tpmm/tpsm must be a 2-D matrix")
    n = int(n)
    side_left = parse_side(side) == "L"
    if side_left and xw.shape[0] != n:
        raise DimensionMismatch(f"{fn_name}: X has {xw.shape[0]} rows, expected {n}")
    if not side_left and xw.shape[1] != n:
        raise DimensionMismatch(f"{fn_name}: X has {xw.shape[1]} cols, expected {n}")
    ws = _ensure_workspace(workspace, dt)
    if out is None:
        work = np.array(xw, dtype=dt, order="C", copy=True)
        finish = lambda: result_array(work)
    else:
        work, finish = _matrix_out(out, xw.shape, dt, copy_existing=False, avoid=(ap,))
        _copy_x_into_out(work, xw, fn_name)
    fn = getattr(_capi, fn_name)
    fn(
        ws,
        apw,
        n,
        work,
        dt.type(alpha),
        upper=parse_uplo(uplo) == "U",
        op_a=parse_op(trans_a),
        unit=parse_diag(diag),
        side_left=side_left,
    )
    return finish()


def tpmm(
    ap,
    n,
    x,
    *,
    alpha=1,
    uplo="U",
    trans_a="N",
    diag="N",
    side="L",
    out=None,
    workspace=None,
    dtype=None,
):
    """Packed triangular matrix-matrix product."""
    return _packed_tri(
        "tpmm",
        ap,
        n,
        x,
        alpha=alpha,
        uplo=uplo,
        trans_a=trans_a,
        diag=diag,
        side=side,
        out=out,
        workspace=workspace,
        dtype=dtype,
    )


def tpsm(
    ap,
    n,
    x,
    *,
    alpha=1,
    uplo="U",
    trans_a="N",
    diag="N",
    side="L",
    out=None,
    workspace=None,
    dtype=None,
):
    """Packed triangular matrix-matrix solve."""
    return _packed_tri(
        "tpsm",
        ap,
        n,
        x,
        alpha=alpha,
        uplo=uplo,
        trans_a=trans_a,
        diag=diag,
        side=side,
        out=out,
        workspace=workspace,
        dtype=dtype,
    )
