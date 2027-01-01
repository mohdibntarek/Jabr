"""Descriptor marshaling and raw calls into ``libjabr``.

These helpers accept NumPy arrays already converted to the workspace's dtype
and build zero-copy row-major/column-major matrix descriptors and strided
vectors. Nothing is ever copied: a layout the C ABI cannot describe raises
:class:`InvalidArgument` naming the explicit conversion the caller can do.
"""

from __future__ import annotations

import ctypes

import numpy as np

from ._errors import InvalidArgument, JabrError
from ._lib import (
    COL_MAJOR,
    CMatrix,
    CSparseCSC,
    CVector,
    OP_C,
    OP_J,
    OP_N,
    OP_T,
    ROW_MAJOR,
    STATUS_INVALID_ARGUMENT,
    check_threads,
    raise_status,
)


def _data_ptr(arr):
    return int(arr.ctypes.data)


def _role(writable):
    return "output/in-place operand" if writable else "operand"


def _fix_hint(writable):
    if writable:
        return (
            "; it is updated in place, so pass an array with a describable "
            "layout (e.g. work = np.ascontiguousarray(x)), call with it and "
            "copy the result back yourself"
        )
    return "; pass np.ascontiguousarray(x) explicitly"


def _check_native_aligned(arr, writable, kind):
    """Raise InvalidArgument for storage libjabr cannot read in place."""
    if not arr.dtype.isnative:
        raise InvalidArgument(
            f"{kind} {_role(writable)} has non-native byte order ({arr.dtype.str}); "
            "libjabr reads native-endian memory and Jabr never copies silently. "
            "Convert explicitly with x.astype(x.dtype.newbyteorder('='))"
            + (" and copy the result back" if writable else "")
        )
    if arr.size and _data_ptr(arr) % arr.dtype.alignment != 0:
        raise InvalidArgument(
            f"{kind} {_role(writable)} is not aligned to its {arr.dtype} element "
            f"size ({arr.dtype.alignment} bytes); libjabr needs aligned elements "
            "and Jabr never copies silently" + _fix_hint(writable)
        )


class _MatArg:
    """Matrix descriptor over a NumPy array, never copying.

    The C ABI describes a matrix whose elements are contiguous along one axis
    (row-major or column-major) with a positive leading dimension in whole
    elements that is at least that axis' length. Anything else (both strides
    non-unit, negative/zero strides, overlapping rows or columns, byte strides
    that are not whole elements, misaligned data, non-native byte order)
    raises :class:`InvalidArgument` naming the explicit conversion.
    """

    def __init__(self, arr, dtype, writable=False, force_layout=None):
        if not isinstance(arr, np.ndarray):
            arr = np.asarray(arr)
        if arr.ndim != 2:
            raise ValueError(f"expected a 2-D matrix, got {arr.ndim}-D")
        if arr.dtype != dtype:
            raise TypeError(f"expected dtype {dtype}, got {arr.dtype}")
        if writable and not arr.flags.writeable:
            raise ValueError("output array is read-only")
        _check_native_aligned(arr, writable, "matrix")
        self.arr = arr
        rows, cols = arr.shape
        if arr.size == 0:
            layout = COL_MAJOR if force_layout == COL_MAJOR else ROW_MAJOR
            ld = max(1, cols) if layout == ROW_MAJOR else max(1, rows)
            self.desc = CMatrix(None, rows, cols, ld, layout)
            return
        itemsize = arr.dtype.itemsize
        st0, st1 = arr.strides
        # A stride along an axis of length 1 is never used: pick the value
        # that makes the descriptor valid.
        if rows == 1:
            st0 = cols * itemsize if st1 == itemsize else itemsize
        if cols == 1:
            st1 = rows * itemsize if st0 == itemsize else itemsize
        row_ok = st1 == itemsize and st0 % itemsize == 0 and st0 >= cols * itemsize
        col_ok = st0 == itemsize and st1 % itemsize == 0 and st1 >= rows * itemsize
        if force_layout == COL_MAJOR:
            if not col_ok:
                raise JabrError("internal error: expected a column-major buffer")
            layout, ld = COL_MAJOR, st1 // itemsize
        elif row_ok:
            layout, ld = ROW_MAJOR, st0 // itemsize
        elif col_ok:
            layout, ld = COL_MAJOR, st1 // itemsize
        else:
            raise InvalidArgument(
                f"matrix {_role(writable)} of shape {arr.shape} has strides "
                f"{arr.strides} (bytes, itemsize {itemsize}) that libjabr cannot "
                "describe: one axis must have unit stride and the other a "
                "positive whole-element stride at least as long as that axis "
                "(row- or column-major with a leading dimension; transposed "
                "views are fine). Negative, zero (broadcast) or doubly-strided "
                "layouts would need a copy, and Jabr never copies silently"
                + _fix_hint(writable)
            )
        self.desc = CMatrix(_data_ptr(arr), rows, cols, ld, layout)


def _size_t_view(idx, what):
    """View a validated contiguous intp/uintp index array as size_t, no copy."""
    if idx.dtype not in (np.dtype(np.intp), np.dtype(np.uintp)) or not (
        idx.ndim == 1 and idx.flags.c_contiguous
    ):
        raise TypeError(f"sparse {what} must be a contiguous 1-D intp array")
    # Indices were checked to be non-negative, so the bits are identical.
    return idx if idx.dtype == np.uintp else idx.view(np.uintp)


class _SparseArg:
    """CSC descriptor over a canonical sparse matrix (borrowing its buffers)."""

    def __init__(self, csc, dtype):
        if csc.dtype != dtype:
            raise TypeError(f"expected sparse dtype {dtype}, got {csc.dtype}")
        data = csc.data
        _check_native_aligned(data, False, "sparse values")
        if not (data.ndim == 1 and (data.flags.c_contiguous or data.size <= 1)):
            raise InvalidArgument(
                "sparse values must be a contiguous 1-D array; Jabr never "
                "copies silently, pass np.ascontiguousarray(data) explicitly"
            )
        colptr = _size_t_view(csc.colptr, "colptr")
        rowval = _size_t_view(csc.rowval, "rowval")
        self._data = data
        self._colptr = colptr
        self._rowval = rowval
        self.rows = int(csc.rows)
        self.cols = int(csc.cols)
        self.nnz = int(data.size)
        self.desc = CSparseCSC(
            int(data.ctypes.data) if self.nnz else None,
            colptr.ctypes.data_as(ctypes.POINTER(ctypes.c_size_t)),
            rowval.ctypes.data_as(ctypes.POINTER(ctypes.c_size_t)),
            self.rows,
            self.cols,
            self.nnz,
        )


def _typed_ptr(arr, info):
    if arr.size:
        return arr.ctypes.data_as(ctypes.POINTER(info.ctype))
    dummy = info.ctype()
    return ctypes.cast(ctypes.pointer(dummy), ctypes.POINTER(info.ctype))


class _VecArg:
    """Vector descriptor over a 1-D NumPy array (BLAS signed stride, no copy).

    Any nonzero whole-element stride, including a negative one, is passed
    directly. Zero (broadcast) strides, byte strides that are not whole
    elements, misaligned data and non-native byte order raise
    :class:`InvalidArgument`.
    """

    def __init__(self, arr, dtype, writable=False):
        if not isinstance(arr, np.ndarray):
            arr = np.asarray(arr)
        if arr.ndim != 1:
            raise ValueError(f"expected a 1-D vector, got {arr.ndim}-D")
        if arr.dtype != dtype:
            raise TypeError(f"expected dtype {dtype}, got {arr.dtype}")
        if writable and not arr.flags.writeable:
            raise ValueError("output array is read-only")
        _check_native_aligned(arr, writable, "vector")
        self.arr = arr
        n = int(arr.shape[0])
        if n == 0:
            self.desc = CVector(None, 0, 1)
            return
        itemsize = arr.dtype.itemsize
        stride = int(arr.strides[0])
        if n == 1:
            self.desc = CVector(_data_ptr(arr), 1, 1)
            return
        if stride == 0 or stride % itemsize != 0:
            raise InvalidArgument(
                f"vector {_role(writable)} has stride {stride} bytes (itemsize "
                f"{itemsize}); libjabr needs a nonzero whole-element stride. "
                "Zero (broadcast) or fractional strides would need a copy, and "
                "Jabr never copies silently" + _fix_hint(writable)
            )
        inc = stride // itemsize
        data = _data_ptr(arr)
        if inc < 0:
            # The C ABI expects data at the lowest-addressed element for a
            # negative stride; NumPy's ctypes.data points at logical 0.
            data += (n - 1) * stride
        self.desc = CVector(data, n, inc)


class _PackArg:
    """Contiguous packed-vector buffer (flat array of one triangle), no copy."""

    def __init__(self, arr, dtype, n, writable=False):
        if not isinstance(arr, np.ndarray):
            arr = np.asarray(arr)
        if arr.ndim != 1:
            raise ValueError("packed storage must be a 1-D array")
        if arr.dtype != dtype:
            raise TypeError(f"expected dtype {dtype}, got {arr.dtype}")
        if writable and not arr.flags.writeable:
            raise ValueError("packed output array is read-only")
        need = n * (n + 1) // 2
        if arr.size < need:
            raise ValueError(
                f"packed storage needs at least {need} elements, got {arr.size}"
            )
        _check_native_aligned(arr, writable, "packed")
        if not (arr.strides[0] == arr.dtype.itemsize or arr.size <= 1):
            raise InvalidArgument(
                f"packed {_role(writable)} has stride {arr.strides[0]} bytes; "
                "packed storage must be contiguous and Jabr never copies "
                "silently" + _fix_hint(writable)
            )
        self.arr = arr
        self.ptr = ctypes.c_void_p(_data_ptr(arr))


def _scalar_arg(info, value):
    return info.scalar(value)


def _real_scalar_arg(info, value):
    return info.real_scalar(value)


# Placeholder for the workspace handle in ``_call_status`` arguments.  The real
# pointer is read under the workspace lock, after checking it is still open,
# so a concurrent ``Workspace.close()`` cannot hand a freed handle to libjabr.
_WS = object()


def _call_status(ws, fn, *args, what="jabr", info=0):
    with ws._lock:
        ws._check_open()
        status = fn(*(ws._ptr if a is _WS else a for a in args))
    raise_status(status, what, info=info)


def _read_real_array(info, c_array):
    raw = ctypes.string_at(ctypes.addressof(c_array), ctypes.sizeof(c_array))
    return np.frombuffer(raw, dtype=info.real_dtype).copy()


# ---------------------------------------------------------------------------
# Level 3 and dense matrix-matrix
# ---------------------------------------------------------------------------


def gemm(ws, c, a, b, alpha, beta, op_a=OP_N, op_b=OP_N, threads=1):
    info = ws._info
    dtype = info.dtype
    threads = check_threads(threads)
    ca = _MatArg(c, dtype, writable=True)
    aa = _MatArg(a, dtype)
    ba = _MatArg(b, dtype)
    al = _scalar_arg(info, alpha)
    be = _scalar_arg(info, beta)
    _call_status(
        ws,
        ws._api.gemm,
        _WS,
        ctypes.byref(ca.desc),
        ctypes.byref(aa.desc),
        int(op_a),
        ctypes.byref(ba.desc),
        int(op_b),
        ctypes.byref(al),
        ctypes.byref(be),
        threads,
        what="gemm",
    )


def gemmt(ws, c, a, b, alpha, beta, upper=True, op_a=OP_N, op_b=OP_N, threads=1):
    info = ws._info
    dtype = info.dtype
    threads = check_threads(threads)
    ca = _MatArg(c, dtype, writable=True)
    aa = _MatArg(a, dtype)
    ba = _MatArg(b, dtype)
    al = _scalar_arg(info, alpha)
    be = _scalar_arg(info, beta)
    _call_status(
        ws,
        ws._api.gemmt,
        _WS,
        ctypes.byref(ca.desc),
        int(bool(upper)),
        ctypes.byref(aa.desc),
        int(op_a),
        ctypes.byref(ba.desc),
        int(op_b),
        ctypes.byref(al),
        ctypes.byref(be),
        threads,
        what="gemmt",
    )


def rankk(
    ws, c, a, b, alpha, beta, upper=True, herm=False, op_a=OP_N, op_b=OP_N, threads=1
):
    info = ws._info
    dtype = info.dtype
    threads = check_threads(threads)
    ca = _MatArg(c, dtype, writable=True)
    aa = _MatArg(a, dtype)
    ba = None if b is None else _MatArg(b, dtype)
    al = _scalar_arg(info, alpha)
    be = _scalar_arg(info, beta)
    _call_status(
        ws,
        ws._api.rankk,
        _WS,
        ctypes.byref(ca.desc),
        int(bool(upper)),
        int(bool(herm)),
        ctypes.byref(aa.desc),
        int(op_a),
        None if ba is None else ctypes.byref(ba.desc),
        int(op_b),
        ctypes.byref(al),
        ctypes.byref(be),
        threads,
        what="rankk",
    )


def symm(
    ws,
    c,
    a,
    b,
    alpha,
    beta,
    upper=True,
    herm=False,
    conj_a=False,
    op_b=OP_N,
    side_left=True,
    threads=1,
):
    info = ws._info
    dtype = info.dtype
    threads = check_threads(threads)
    ca = _MatArg(c, dtype, writable=True)
    aa = _MatArg(a, dtype)
    ba = _MatArg(b, dtype)
    al = _scalar_arg(info, alpha)
    be = _scalar_arg(info, beta)
    _call_status(
        ws,
        ws._api.symm,
        _WS,
        ctypes.byref(ca.desc),
        ctypes.byref(aa.desc),
        int(bool(upper)),
        int(bool(herm)),
        int(bool(conj_a)),
        ctypes.byref(ba.desc),
        int(op_b),
        ctypes.byref(al),
        ctypes.byref(be),
        int(bool(side_left)),
        threads,
        what="symm",
    )


def _tri_raw(ws, fn_name, a, x, alpha, upper, op_a, unit, side_left, threads):
    info = ws._info
    dtype = info.dtype
    threads = check_threads(threads)
    aa = _MatArg(a, dtype)
    xa = _MatArg(x, dtype, writable=True)
    al = _scalar_arg(info, alpha)
    fn = getattr(ws._api, fn_name)
    _call_status(
        ws,
        fn,
        _WS,
        ctypes.byref(aa.desc),
        int(bool(upper)),
        int(op_a),
        int(bool(unit)),
        ctypes.byref(xa.desc),
        ctypes.byref(al),
        int(bool(side_left)),
        threads,
        what=fn_name,
    )


def trmm(ws, a, x, alpha, upper=True, op_a=OP_N, unit=False, side_left=True, threads=1):
    _tri_raw(ws, "trmm", a, x, alpha, upper, op_a, unit, side_left, threads)


def trsm(ws, a, x, alpha, upper=True, op_a=OP_N, unit=False, side_left=True, threads=1):
    _tri_raw(ws, "trsm", a, x, alpha, upper, op_a, unit, side_left, threads)


# ---------------------------------------------------------------------------
# Level 1
# ---------------------------------------------------------------------------


def dot(ws, x, y, conjugate=False):
    info = ws._info
    dtype = info.dtype
    xa = _VecArg(x, dtype)
    ya = _VecArg(y, dtype)
    out = info.ctype()
    fn = ws._api.dotc if conjugate else ws._api.dotu
    _call_status(
        ws,
        fn,
        ctypes.byref(xa.desc),
        ctypes.byref(ya.desc),
        ctypes.byref(out),
        what="dotc" if conjugate else "dotu",
    )
    return info.read_scalar(out)


def nrm2(ws, x):
    info = ws._info
    xa = _VecArg(x, info.dtype)
    out = info.real_ctype()
    _call_status(
        ws, ws._api.nrm2, ctypes.byref(xa.desc), ctypes.byref(out), what="nrm2"
    )
    return info.read_real_scalar(out)


def asum(ws, x):
    info = ws._info
    xa = _VecArg(x, info.dtype)
    out = info.real_ctype()
    _call_status(
        ws, ws._api.asum, ctypes.byref(xa.desc), ctypes.byref(out), what="asum"
    )
    return info.read_real_scalar(out)


def iamax(ws, x):
    info = ws._info
    xa = _VecArg(x, info.dtype)
    out = ctypes.c_size_t(0)
    _call_status(
        ws, ws._api.iamax, ctypes.byref(xa.desc), ctypes.byref(out), what="iamax"
    )
    return int(out.value)


def axpy(ws, alpha, x, y):
    info = ws._info
    xa = _VecArg(x, info.dtype)
    ya = _VecArg(y, info.dtype, writable=True)
    al = _scalar_arg(info, alpha)
    _call_status(
        ws,
        ws._api.axpy,
        ctypes.byref(al),
        ctypes.byref(xa.desc),
        ctypes.byref(ya.desc),
        what="axpy",
    )


def axpby(ws, alpha, x, beta, y):
    info = ws._info
    xa = _VecArg(x, info.dtype)
    ya = _VecArg(y, info.dtype, writable=True)
    al = _scalar_arg(info, alpha)
    be = _scalar_arg(info, beta)
    _call_status(
        ws,
        ws._api.axpby,
        ctypes.byref(al),
        ctypes.byref(xa.desc),
        ctypes.byref(be),
        ctypes.byref(ya.desc),
        what="axpby",
    )


def scal(ws, alpha, x):
    info = ws._info
    xa = _VecArg(x, info.dtype, writable=True)
    al = _scalar_arg(info, alpha)
    _call_status(ws, ws._api.scal, ctypes.byref(al), ctypes.byref(xa.desc), what="scal")


def copy(ws, x, y):
    info = ws._info
    xa = _VecArg(x, info.dtype)
    ya = _VecArg(y, info.dtype, writable=True)
    _call_status(
        ws, ws._api.copy, ctypes.byref(xa.desc), ctypes.byref(ya.desc), what="copy"
    )


def swap(ws, x, y):
    info = ws._info
    xa = _VecArg(x, info.dtype, writable=True)
    ya = _VecArg(y, info.dtype, writable=True)
    _call_status(
        ws, ws._api.swap, ctypes.byref(xa.desc), ctypes.byref(ya.desc), what="swap"
    )


def rot(ws, x, y, c, s):
    info = ws._info
    xa = _VecArg(x, info.dtype, writable=True)
    ya = _VecArg(y, info.dtype, writable=True)
    cc = _real_scalar_arg(info, c)
    ss = _scalar_arg(info, s)
    _call_status(
        ws,
        ws._api.rot,
        ctypes.byref(xa.desc),
        ctypes.byref(ya.desc),
        ctypes.byref(cc),
        ctypes.byref(ss),
        what="rot",
    )


def rotg(ws, a, b):
    info = ws._info
    a_s = _scalar_arg(info, a)
    b_s = _scalar_arg(info, b)
    c_s = info.real_scalar(0.0)
    s_s = info.scalar(0.0)
    _call_status(
        ws,
        ws._api.rotg,
        ctypes.byref(a_s),
        ctypes.byref(b_s),
        ctypes.byref(c_s),
        ctypes.byref(s_s),
        what="rotg",
    )
    return info.read_scalar(a_s), info.read_real_scalar(c_s), info.read_scalar(s_s)


def rotm(ws, x, y, param):
    info = ws._info
    if info.is_complex:
        raise TypeError("rotm is only defined for real types")
    xa = _VecArg(x, info.dtype, writable=True)
    ya = _VecArg(y, info.dtype, writable=True)
    vals = np.asarray(param, dtype=info.real_dtype).ravel()
    if vals.size != 5:
        raise ValueError("rotm param must have 5 entries")
    arr_type = info.real_ctype * 5
    carr = arr_type()
    ctypes.memmove(
        ctypes.addressof(carr),
        vals.ctypes.data,
        5 * info.real_dtype.itemsize,
    )
    _call_status(
        ws,
        ws._api.rotm,
        ctypes.byref(xa.desc),
        ctypes.byref(ya.desc),
        carr,
        what="rotm",
    )


def rotmg(ws, d1, d2, x1, y1):
    info = ws._info
    if info.is_complex:
        raise TypeError("rotmg is only defined for real types")
    d1_s = info.real_scalar(d1)
    d2_s = info.real_scalar(d2)
    x1_s = info.real_scalar(x1)
    y1_s = info.real_scalar(y1)
    param = (info.real_ctype * 5)()
    _call_status(
        ws,
        ws._api.rotmg,
        ctypes.byref(d1_s),
        ctypes.byref(d2_s),
        ctypes.byref(x1_s),
        ctypes.byref(y1_s),
        param,
        what="rotmg",
    )
    return (
        info.read_real_scalar(d1_s),
        info.read_real_scalar(d2_s),
        info.read_real_scalar(x1_s),
        _read_real_array(info, param),
    )


# ---------------------------------------------------------------------------
# Level 2
# ---------------------------------------------------------------------------


def gemv(ws, a, x, y, alpha, beta, op_a=OP_N):
    info = ws._info
    aa = _MatArg(a, info.dtype)
    xa = _VecArg(x, info.dtype)
    ya = _VecArg(y, info.dtype, writable=True)
    al = _scalar_arg(info, alpha)
    be = _scalar_arg(info, beta)
    _call_status(
        ws,
        ws._api.gemv,
        ctypes.byref(aa.desc),
        int(op_a),
        ctypes.byref(xa.desc),
        ctypes.byref(ya.desc),
        ctypes.byref(al),
        ctypes.byref(be),
        what="gemv",
    )


def gbmv(ws, ab, m, kl, ku, x, y, alpha, beta, op_a=OP_N):
    info = ws._info
    aba = _MatArg(ab, info.dtype)
    xa = _VecArg(x, info.dtype)
    ya = _VecArg(y, info.dtype, writable=True)
    al = _scalar_arg(info, alpha)
    be = _scalar_arg(info, beta)
    _call_status(
        ws,
        ws._api.gbmv,
        ctypes.byref(aba.desc),
        ctypes.c_size_t(m),
        ctypes.c_size_t(kl),
        ctypes.c_size_t(ku),
        int(op_a),
        ctypes.byref(xa.desc),
        ctypes.byref(ya.desc),
        ctypes.byref(al),
        ctypes.byref(be),
        what="gbmv",
    )


def symv(ws, a, x, y, alpha, beta, upper=True, herm=False, conj_a=False):
    info = ws._info
    aa = _MatArg(a, info.dtype)
    xa = _VecArg(x, info.dtype)
    ya = _VecArg(y, info.dtype, writable=True)
    al = _scalar_arg(info, alpha)
    be = _scalar_arg(info, beta)
    _call_status(
        ws,
        ws._api.symv,
        ctypes.byref(aa.desc),
        int(bool(upper)),
        int(bool(herm)),
        int(bool(conj_a)),
        ctypes.byref(xa.desc),
        ctypes.byref(ya.desc),
        ctypes.byref(al),
        ctypes.byref(be),
        what="symv",
    )


def sbmv(ws, ab, k, x, y, alpha, beta, upper=True, herm=False, conj_a=False):
    info = ws._info
    aba = _MatArg(ab, info.dtype)
    xa = _VecArg(x, info.dtype)
    ya = _VecArg(y, info.dtype, writable=True)
    al = _scalar_arg(info, alpha)
    be = _scalar_arg(info, beta)
    _call_status(
        ws,
        ws._api.sbmv,
        ctypes.byref(aba.desc),
        ctypes.c_size_t(k),
        int(bool(upper)),
        int(bool(herm)),
        int(bool(conj_a)),
        ctypes.byref(xa.desc),
        ctypes.byref(ya.desc),
        ctypes.byref(al),
        ctypes.byref(be),
        what="sbmv",
    )


def spmv(ws, ap, n, x, y, alpha, beta, upper=True, herm=False, conj_a=False):
    info = ws._info
    pa = _PackArg(ap, info.dtype, n)
    xa = _VecArg(x, info.dtype)
    ya = _VecArg(y, info.dtype, writable=True)
    al = _scalar_arg(info, alpha)
    be = _scalar_arg(info, beta)
    _call_status(
        ws,
        ws._api.spmv,
        pa.ptr,
        ctypes.c_size_t(n),
        int(bool(upper)),
        int(bool(herm)),
        int(bool(conj_a)),
        ctypes.byref(xa.desc),
        ctypes.byref(ya.desc),
        ctypes.byref(al),
        ctypes.byref(be),
        what="spmv",
    )


def _tri_vec(ws, fn_name, a, x, upper, op_a, unit):
    info = ws._info
    aa = _MatArg(a, info.dtype)
    xa = _VecArg(x, info.dtype, writable=True)
    fn = getattr(ws._api, fn_name)
    _call_status(
        ws,
        fn,
        ctypes.byref(aa.desc),
        int(bool(upper)),
        int(op_a),
        int(bool(unit)),
        ctypes.byref(xa.desc),
        what=fn_name,
    )


def trmv(ws, a, x, upper=True, op_a=OP_N, unit=False):
    _tri_vec(ws, "trmv", a, x, upper, op_a, unit)


def trsv(ws, a, x, upper=True, op_a=OP_N, unit=False):
    _tri_vec(ws, "trsv", a, x, upper, op_a, unit)


def _tri_vec_band(ws, fn_name, ab, k, x, upper, op_a, unit):
    info = ws._info
    aba = _MatArg(ab, info.dtype)
    xa = _VecArg(x, info.dtype, writable=True)
    fn = getattr(ws._api, fn_name)
    _call_status(
        ws,
        fn,
        ctypes.byref(aba.desc),
        ctypes.c_size_t(k),
        int(bool(upper)),
        int(op_a),
        int(bool(unit)),
        ctypes.byref(xa.desc),
        what=fn_name,
    )


def tbmv(ws, ab, k, x, upper=True, op_a=OP_N, unit=False):
    _tri_vec_band(ws, "tbmv", ab, k, x, upper, op_a, unit)


def tbsv(ws, ab, k, x, upper=True, op_a=OP_N, unit=False):
    _tri_vec_band(ws, "tbsv", ab, k, x, upper, op_a, unit)


def _tri_vec_packed(ws, fn_name, ap, n, x, upper, op_a, unit):
    info = ws._info
    pa = _PackArg(ap, info.dtype, n)
    xa = _VecArg(x, info.dtype, writable=True)
    fn = getattr(ws._api, fn_name)
    _call_status(
        ws,
        fn,
        pa.ptr,
        ctypes.c_size_t(n),
        int(bool(upper)),
        int(op_a),
        int(bool(unit)),
        ctypes.byref(xa.desc),
        what=fn_name,
    )


def tpmv(ws, ap, n, x, upper=True, op_a=OP_N, unit=False):
    _tri_vec_packed(ws, "tpmv", ap, n, x, upper, op_a, unit)


def tpsv(ws, ap, n, x, upper=True, op_a=OP_N, unit=False):
    _tri_vec_packed(ws, "tpsv", ap, n, x, upper, op_a, unit)


def ger(ws, a, x, y, alpha, conj_y=False):
    info = ws._info
    aa = _MatArg(a, info.dtype, writable=True)
    xa = _VecArg(x, info.dtype)
    ya = _VecArg(y, info.dtype)
    al = _scalar_arg(info, alpha)
    _call_status(
        ws,
        ws._api.ger,
        ctypes.byref(aa.desc),
        ctypes.byref(xa.desc),
        ctypes.byref(ya.desc),
        ctypes.byref(al),
        int(bool(conj_y)),
        what="ger",
    )


def syr(ws, a, x, alpha, upper=True, herm=False):
    info = ws._info
    aa = _MatArg(a, info.dtype, writable=True)
    xa = _VecArg(x, info.dtype)
    al = _scalar_arg(info, alpha)
    _call_status(
        ws,
        ws._api.syr,
        ctypes.byref(aa.desc),
        int(bool(upper)),
        int(bool(herm)),
        ctypes.byref(xa.desc),
        ctypes.byref(al),
        what="syr",
    )


def spr(ws, ap, n, x, alpha, upper=True, herm=False):
    info = ws._info
    pa = _PackArg(ap, info.dtype, n, writable=True)
    xa = _VecArg(x, info.dtype)
    al = _scalar_arg(info, alpha)
    _call_status(
        ws,
        ws._api.spr,
        pa.ptr,
        ctypes.c_size_t(n),
        int(bool(upper)),
        int(bool(herm)),
        ctypes.byref(xa.desc),
        ctypes.byref(al),
        what="spr",
    )


def syr2(ws, a, x, y, alpha, upper=True, herm=False):
    info = ws._info
    aa = _MatArg(a, info.dtype, writable=True)
    xa = _VecArg(x, info.dtype)
    ya = _VecArg(y, info.dtype)
    al = _scalar_arg(info, alpha)
    _call_status(
        ws,
        ws._api.syr2,
        ctypes.byref(aa.desc),
        int(bool(upper)),
        int(bool(herm)),
        ctypes.byref(xa.desc),
        ctypes.byref(ya.desc),
        ctypes.byref(al),
        what="syr2",
    )


def spr2(ws, ap, n, x, y, alpha, upper=True, herm=False):
    info = ws._info
    pa = _PackArg(ap, info.dtype, n, writable=True)
    xa = _VecArg(x, info.dtype)
    ya = _VecArg(y, info.dtype)
    al = _scalar_arg(info, alpha)
    _call_status(
        ws,
        ws._api.spr2,
        pa.ptr,
        ctypes.c_size_t(n),
        int(bool(upper)),
        int(bool(herm)),
        ctypes.byref(xa.desc),
        ctypes.byref(ya.desc),
        ctypes.byref(al),
        what="spr2",
    )


# ---------------------------------------------------------------------------
# Packed matrix-matrix
# ---------------------------------------------------------------------------


def spmm(
    ws, ap, n, b, c, alpha, beta, upper=True, herm=False, conj_a=False, side_left=True
):
    info = ws._info
    pa = _PackArg(ap, info.dtype, n)
    ba = _MatArg(b, info.dtype)
    ca = _MatArg(c, info.dtype, writable=True)
    al = _scalar_arg(info, alpha)
    be = _scalar_arg(info, beta)
    _call_status(
        ws,
        ws._api.spmm,
        pa.ptr,
        ctypes.c_size_t(n),
        int(bool(upper)),
        int(bool(herm)),
        int(bool(conj_a)),
        ctypes.byref(ba.desc),
        ctypes.byref(ca.desc),
        ctypes.byref(al),
        ctypes.byref(be),
        int(bool(side_left)),
        what="spmm",
    )


def _tri_pm(ws, fn_name, ap, n, x, alpha, upper, op_a, unit, side_left):
    info = ws._info
    pa = _PackArg(ap, info.dtype, n)
    xa = _MatArg(x, info.dtype, writable=True)
    al = _scalar_arg(info, alpha)
    fn = getattr(ws._api, fn_name)
    _call_status(
        ws,
        fn,
        pa.ptr,
        ctypes.c_size_t(n),
        int(bool(upper)),
        int(op_a),
        int(bool(unit)),
        ctypes.byref(xa.desc),
        ctypes.byref(al),
        int(bool(side_left)),
        what=fn_name,
    )


def tpmm(ws, ap, n, x, alpha, upper=True, op_a=OP_N, unit=False, side_left=True):
    _tri_pm(ws, "tpmm", ap, n, x, alpha, upper, op_a, unit, side_left)


def tpsm(ws, ap, n, x, alpha, upper=True, op_a=OP_N, unit=False, side_left=True):
    _tri_pm(ws, "tpsm", ap, n, x, alpha, upper, op_a, unit, side_left)


# ---------------------------------------------------------------------------
# Dense factorizations
# ---------------------------------------------------------------------------


def cholesky_factor(ws, a, upper=True, herm=True, check=True, threads=1):
    info = ws._info
    dtype = info.dtype
    threads = check_threads(threads)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("cholesky input must be a square matrix")
    n = int(a.shape[0])
    aa = _MatArg(a, dtype)
    out = np.empty((n, n), dtype=dtype, order="F")
    la = _MatArg(out, dtype, writable=True, force_layout=COL_MAJOR)
    info_out = ctypes.c_size_t(0)
    with ws._lock:
        ws._check_open()
        status = ws._api.cholesky_factor(
            ws._ptr,
            ctypes.byref(aa.desc),
            ctypes.byref(la.desc),
            int(bool(upper)),
            int(bool(herm)),
            int(bool(check)),
            threads,
            ctypes.byref(info_out),
        )
    raise_status(status, "cholesky_factor", info=int(info_out.value))
    return out, int(info_out.value)


def lu_factor(ws, a, check=True, threads=1):
    info = ws._info
    dtype = info.dtype
    threads = check_threads(threads)
    if a.ndim != 2:
        raise ValueError("LU input must be a 2-D matrix")
    m, n = int(a.shape[0]), int(a.shape[1])
    k = min(m, n)
    aa = _MatArg(a, dtype)
    out = np.empty((m, n), dtype=dtype, order="F")
    oa = _MatArg(out, dtype, writable=True, force_layout=COL_MAJOR)
    piv = np.zeros(k, dtype=np.uintp)
    info_out = ctypes.c_size_t(0)
    status = None
    with ws._lock:
        ws._check_open()
        status = ws._api.lu_factor_0b(
            ws._ptr,
            ctypes.byref(aa.desc),
            ctypes.byref(oa.desc),
            piv.ctypes.data_as(ctypes.POINTER(ctypes.c_size_t)),
            int(bool(check)),
            threads,
            ctypes.byref(info_out),
        )
    raise_status(status, "lu_factor", info=int(info_out.value))
    return out, piv.astype(np.intp, copy=True), int(info_out.value)


def qr_factor(ws, a, pivot=False, threads=1):
    info = ws._info
    dtype = info.dtype
    threads = check_threads(threads)
    if a.ndim != 2:
        raise ValueError("QR input must be a 2-D matrix")
    m, n = int(a.shape[0]), int(a.shape[1])
    k = min(m, n)
    aa = _MatArg(a, dtype)
    out = np.empty((m, n), dtype=dtype, order="F")
    oa = _MatArg(out, dtype, writable=True, force_layout=COL_MAJOR)
    tau = np.zeros(k, dtype=dtype)
    piv = np.zeros(n, dtype=np.uintp)
    info_out = ctypes.c_size_t(0)
    status = None
    with ws._lock:
        ws._check_open()
        status = ws._api.qr_factor_0b(
            ws._ptr,
            ctypes.byref(aa.desc),
            ctypes.byref(oa.desc),
            tau.ctypes.data_as(ctypes.POINTER(info.ctype)),
            piv.ctypes.data_as(ctypes.POINTER(ctypes.c_size_t)),
            int(bool(pivot)),
            threads,
            ctypes.byref(info_out),
        )
    raise_status(status, "qr_factor", info=int(info_out.value))
    return out, tau, piv.astype(np.intp, copy=True), int(info_out.value)


def ldlt_factor(ws, a, upper=True, herm=True, pivot=True, check=True, threads=1):
    info = ws._info
    dtype = info.dtype
    threads = check_threads(threads)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("LDLT input must be a square matrix")
    n = int(a.shape[0])
    aa = _MatArg(a, dtype)
    L = np.empty((n, n), dtype=dtype, order="F")
    D = np.empty((n, n), dtype=dtype, order="F")
    la = _MatArg(L, dtype, writable=True, force_layout=COL_MAJOR)
    da = _MatArg(D, dtype, writable=True, force_layout=COL_MAJOR)
    perm = np.zeros(n, dtype=np.uintp)
    block2 = np.zeros(n, dtype=np.uint8)
    info_out = ctypes.c_size_t(0)
    fn = ws._api.ldlt_factor_0b if pivot else ws._api.ldlt_unpivoted_factor_0b
    status = None
    with ws._lock:
        ws._check_open()
        status = fn(
            ws._ptr,
            ctypes.byref(aa.desc),
            ctypes.byref(la.desc),
            ctypes.byref(da.desc),
            perm.ctypes.data_as(ctypes.POINTER(ctypes.c_size_t)),
            block2.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
            int(bool(upper)),
            int(bool(herm)),
            int(bool(check)),
            threads,
            ctypes.byref(info_out),
        )
    raise_status(status, "ldlt_factor", info=int(info_out.value))
    return (
        L,
        D,
        perm.astype(np.intp, copy=True),
        block2.astype(bool, copy=True),
        int(info_out.value),
    )


# ---------------------------------------------------------------------------
# Sparse direct factorizations
# ---------------------------------------------------------------------------


def _sparse_factor(typ, name, csc, extra=()):
    info = typ.info
    sa = _SparseArg(csc, info.dtype)
    out = ctypes.c_void_p()
    info_out = ctypes.c_size_t(0)
    fn = getattr(typ.api, name)
    status = fn(
        ctypes.byref(sa.desc),
        *extra,
        ctypes.byref(out),
        ctypes.byref(info_out),
    )
    if status == STATUS_INVALID_ARGUMENT:
        # The CSC structure was validated in Python, so the library rejected
        # the values or (Cholesky/LDLT) upper-triangle-only storage.
        raise InvalidArgument(
            f"{name}: invalid argument (the values contain NaN or Inf, or a "
            "Cholesky/LDLT input stores only its strict upper triangle)"
        )
    raise_status(status, name, info=int(info_out.value))
    if not out.value:
        raise JabrError(f"{name} returned a null factor handle")
    return int(out.value), int(info_out.value)


def sparse_cholesky_factor(typ, csc, check=True):
    return _sparse_factor(typ, "sparse_cholesky_factor", csc, (int(bool(check)),))


def sparse_ldlt_factor(typ, csc):
    return _sparse_factor(typ, "sparse_ldlt_factor", csc)


def sparse_lu_factor(typ, csc):
    return _sparse_factor(typ, "sparse_lu_factor", csc)


def sparse_qr_factor(typ, csc):
    return _sparse_factor(typ, "sparse_qr_factor", csc)


def sparse_factor_solve(typ, handle, b, x):
    info = typ.info
    if not handle:
        raise JabrError("the sparse factor handle is closed")
    if not isinstance(b, np.ndarray) or not isinstance(x, np.ndarray):
        raise TypeError("sparse solve buffers must be NumPy arrays")
    if b.ndim != 1 or x.ndim != 1:
        raise ValueError("sparse solve buffers must be 1-D")
    if b.dtype != info.dtype or x.dtype != info.dtype:
        raise TypeError(f"sparse solve buffers must have dtype {info.dtype}")
    if not b.flags.c_contiguous or not x.flags.c_contiguous:
        raise ValueError("sparse solve buffers must be contiguous")
    status = typ.api.sparse_factor_solve(
        ctypes.c_void_p(int(handle)),
        _typed_ptr(b, info),
        _typed_ptr(x, info),
    )
    raise_status(status, "sparse_factor_solve")


def sparse_factor_free(typ, handle):
    if handle:
        typ.api.sparse_factor_free(ctypes.c_void_p(int(handle)))


# ---------------------------------------------------------------------------
# Spectral decompositions
# ---------------------------------------------------------------------------


def eigen_sym(ws, a, upper=True, herm=True, vectors=True, threads=1):
    """Symmetric/Hermitian eigenpairs: real ascending values and vectors."""
    info = ws._info
    dtype = info.dtype
    threads = check_threads(threads)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("eigen input must be a square matrix")
    n = int(a.shape[0])
    aa = _MatArg(a, dtype)
    values = np.zeros(n, dtype=info.real_dtype)
    vecs = np.empty((n, n), dtype=dtype, order="F") if vectors else None
    va = (
        _MatArg(vecs, dtype, writable=True, force_layout=COL_MAJOR) if vectors else None
    )
    info_out = ctypes.c_size_t(0)
    with ws._lock:
        ws._check_open()
        status = ws._api.eigen_sym(
            ws._ptr,
            ctypes.byref(aa.desc),
            values.ctypes.data_as(ctypes.POINTER(info.real_ctype)),
            ctypes.byref(va.desc) if va is not None else None,
            int(bool(upper)),
            int(bool(herm)),
            threads,
            ctypes.byref(info_out),
        )
    raise_status(status, "eigen", info=int(info_out.value))
    return values, vecs, int(info_out.value)


def eigen_general(ws, a, vectors=True, threads=1):
    """General eigenpairs: complex values and (optionally) complex vectors."""
    info = ws._info
    dtype = info.dtype
    threads = check_threads(threads)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("eigen input must be a square matrix")
    if ws._api.eigen_general is None:
        if dtype == np.longdouble:
            hint = (
                "convert the input explicitly with a.astype(np.clongdouble) to "
                "use the complex long-double kernel, or use a symmetric matrix (eigh)"
            )
        else:
            hint = (
                f"NumPy has no complex {dtype.name}; convert the input to float32 "
                "or float64, or use a symmetric matrix (eigh)"
            )
        raise TypeError(
            f"general (non-symmetric) eigen of a real {dtype.name} matrix is not "
            f"provided; {hint}"
        )
    n = int(a.shape[0])
    cdtype = np.result_type(dtype, np.complex64)
    aa = _MatArg(a, dtype)
    values = np.zeros(n, dtype=cdtype)
    vecs = np.empty((n, n), dtype=cdtype, order="F") if vectors else None
    # The vectors descriptor only carries a pointer and strides, so the complex
    # output array is described directly (real inputs write complex outputs).
    va = (
        _MatArg(vecs, cdtype, writable=True, force_layout=COL_MAJOR)
        if vectors
        else None
    )
    info_out = ctypes.c_size_t(0)
    with ws._lock:
        ws._check_open()
        status = ws._api.eigen_general(
            ws._ptr,
            ctypes.byref(aa.desc),
            ctypes.c_void_p(_data_ptr(values)) if n else None,
            ctypes.byref(va.desc) if va is not None else None,
            threads,
            ctypes.byref(info_out),
        )
    raise_status(status, "eigen", info=int(info_out.value))
    return values, vecs, int(info_out.value)


def svd_factor(ws, a, full=False, vectors=True, threads=1):
    """Singular value decomposition ``a = U @ diag(s) @ Vt`` (s descending)."""
    info = ws._info
    dtype = info.dtype
    threads = check_threads(threads)
    if a.ndim != 2:
        raise ValueError("SVD input must be a 2-D matrix")
    m, n = int(a.shape[0]), int(a.shape[1])
    k = min(m, n)
    aa = _MatArg(a, dtype)
    s = np.zeros(k, dtype=info.real_dtype)
    U = Vt = ua = vta = None
    if vectors:
        U = np.empty((m, m if full else k), dtype=dtype, order="F")
        Vt = np.empty((n if full else k, n), dtype=dtype, order="F")
        ua = _MatArg(U, dtype, writable=True, force_layout=COL_MAJOR)
        vta = _MatArg(Vt, dtype, writable=True, force_layout=COL_MAJOR)
    info_out = ctypes.c_size_t(0)
    with ws._lock:
        ws._check_open()
        status = ws._api.svd_factor(
            ws._ptr,
            ctypes.byref(aa.desc),
            ctypes.byref(ua.desc) if ua is not None else None,
            s.ctypes.data_as(ctypes.POINTER(info.real_ctype)),
            ctypes.byref(vta.desc) if vta is not None else None,
            int(bool(full)),
            threads,
            ctypes.byref(info_out),
        )
    raise_status(status, "svd", info=int(info_out.value))
    return U, s, Vt, int(info_out.value)
