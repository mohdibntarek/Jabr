"""Mojo bindings to Jabr's native Zig matrix algebra library (libjabr).

The high-level API uses double precision (Float64 / f64). Both a Julia
LinearAlgebra-style workspace/factor API and a NumPy-style module
(`jabr_numpy`) are provided. Full C ABI access for all scalar types is
available through `native/include/jabr.h`.
"""

from std.ffi import (
    c_double,
    c_int,
    c_size_t,
    external_call,
)
from std.memory import MutOpaquePointer
from std.os import abort


@fieldwise_init
struct JabrMatrixDesc:
    """C ABI jabr_matrix descriptor (column- or row-major)."""

    var data: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var rows: UInt
    var cols: UInt
    var ld: UInt
    var layout: c_int


@fieldwise_init
struct JabrVectorDesc:
    """C ABI jabr_vector descriptor."""

    var data: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var len: UInt
    var inc: Int


@fieldwise_init
struct JabrSparseCSC:
    """C ABI jabr_sparse_csc descriptor (0-based compressed sparse columns)."""

    var data: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var colptr: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var rowval: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var rows: UInt
    var cols: UInt
    var nnz: UInt


comptime JABR_NO_CONVERGENCE = c_int(7)


# Every status error ends with this marker, so `is_no_convergence` checks the
# numeric code rather than the wording of the message.
comptime _NO_CONVERGENCE_TAG = "[jabr status 7]"


def _check(op: String, status: c_int, info: Int = 0) raises:
    if status == JABR_NO_CONVERGENCE:
        raise Error(
            "jabr.", op, ": no convergence (info ", info, ") ", _NO_CONVERGENCE_TAG
        )
    if status != 0:
        raise Error(
            "jabr.", op, ": status ", status, " (info ", info, ") [jabr status ", status, "]"
        )


def is_no_convergence(e: Error) -> Bool:
    """Return True when `e` reports that an eigen/SVD iteration did not converge."""
    return String(e).endswith(_NO_CONVERGENCE_TAG)


def _col_desc(data: List[Float64], rows: Int, cols: Int) -> JabrMatrixDesc:
    return JabrMatrixDesc(
        data=_ptr_of(data), rows=UInt(rows), cols=UInt(cols), ld=UInt(rows), layout=c_int(1)
    )


def _ptr_of(data: List[Float64]) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
    return MutOpaquePointer[MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(data.unsafe_ptr())
    )


def _shape_matches(n: Int, rows: Int, cols: Int) -> Bool:
    # n == rows * cols without computing the product, which could wrap.
    if cols == 0 or rows == 0:
        return n == 0
    return n % cols == 0 and n // cols == rows

def _size_fits(rows: Int, cols: Int) -> Bool:
    # rows * cols fits in an Int (for rows, cols >= 0), checked by division
    # because the product itself could wrap.
    return rows == 0 or cols <= Int.MAX // rows


def _check_shape(op: String, rows: Int, cols: Int) raises:
    if rows < 0 or cols < 0:
        raise Error(op, ": negative dimensions")
    if not _size_fits(rows, cols):
        raise Error(op, ": ", rows, "x", cols, " overflows the element count")


def _uint_ptr_of(data: List[UInt]) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
    return MutOpaquePointer[MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(data.unsafe_ptr())
    )


def _mat_desc(
    data: List[Float64], rows: Int, cols: Int, layout: c_int = c_int(0)
) raises -> JabrMatrixDesc:
    # `rows`, `cols` and `data` are public fields, so re-check that the shape
    # describes memory the list actually owns before handing it to libjabr.
    if rows < 0 or cols < 0:
        raise Error("Matrix: negative dimensions")
    if not _shape_matches(len(data), rows, cols):
        raise Error(
            "Matrix: ", len(data), " values for a ", rows, "x", cols, " matrix"
        )
    var ld = cols if layout == c_int(0) else rows
    return JabrMatrixDesc(
        data=_ptr_of(data),
        rows=UInt(rows),
        cols=UInt(cols),
        ld=UInt(ld),
        layout=layout,
    )


def _vec_desc(data: List[Float64]) -> JabrVectorDesc:
    return JabrVectorDesc(data=_ptr_of(data), len=UInt(len(data)), inc=1)


def _zeros(count: Int) -> List[Float64]:
    var out = List[Float64]()
    for _ in range(count):
        out.append(0.0)
    return out^


def _copy_list(values: List[Float64]) -> List[Float64]:
    var out = List[Float64]()
    for v in values:
        out.append(v)
    return out^


struct SparseCSC:
    """Compressed sparse column matrix with 0-based indices.

    The sparse factorizations pass the lists to libjabr in place (no copy)
    and require canonical input: row indices strictly ascending within each
    column. Unsorted or duplicate rows raise an error naming
    `sparse_canonicalize`, which returns a sorted copy with duplicates summed.
    """

    var rows: Int
    var cols: Int
    var nnz: Int
    var colptr: List[UInt]
    var rowval: List[UInt]
    var data: List[Float64]

    def __init__(
        out self,
        rows: Int,
        cols: Int,
        var colptr: List[UInt],
        var rowval: List[UInt],
        var data: List[Float64],
    ):
        self.rows = rows
        self.cols = cols
        self.nnz = len(data)
        self.colptr = colptr^
        self.rowval = rowval^
        self.data = data^


def _sparse_desc(a: SparseCSC) -> JabrSparseCSC:
    return JabrSparseCSC(
        data=_ptr_of(a.data),
        colptr=_uint_ptr_of(a.colptr),
        rowval=_uint_ptr_of(a.rowval),
        rows=UInt(a.rows),
        cols=UInt(a.cols),
        nnz=UInt(a.nnz),
    )


struct Matrix:
    """Dense row-major double-precision matrix."""

    var rows: Int
    var cols: Int
    var data: List[Float64]

    def __init__(out self, rows: Int, cols: Int):
        # Aborts on negative sizes or an overflowing rows * cols; `zeros`,
        # `ones`, `eye` and the 3-argument constructor raise a catchable
        # Error instead.
        if rows < 0 or cols < 0:
            abort("Matrix: negative dimensions")
        if not _size_fits(rows, cols):
            abort("Matrix: rows * cols overflows")
        self.rows = rows
        self.cols = cols
        self.data = _zeros(rows * cols)

    def __init__(
        out self, rows: Int, cols: Int, values: List[Float64]
    ) raises:
        # Native calls trust rows/cols, so the buffer must match the shape.
        if rows < 0 or cols < 0:
            raise Error("Matrix: negative dimensions")
        if not _shape_matches(len(values), rows, cols):
            raise Error(
                "Matrix: ", len(values), " values for a ", rows, "x", cols, " matrix"
            )
        self.rows = rows
        self.cols = cols
        self.data = _copy_list(values)

    def _index(self, i: Int, j: Int) -> Int:
        # A column index past `cols` would silently address the next row.
        if i < 0 or i >= self.rows or j < 0 or j >= self.cols:
            abort("Matrix index out of bounds")
        return i * self.cols + j

    def __getitem__(self, i: Int, j: Int) -> Float64:
        return self.data[self._index(i, j)]

    def __setitem__(mut self, i: Int, j: Int, value: Float64):
        self.data[self._index(i, j)] = value

    def _checked(self, i: Int, j: Int) raises -> Int:
        if i < 0 or i >= self.rows or j < 0 or j >= self.cols:
            raise Error(
                "Matrix: index (", i, ", ", j, ") out of bounds for ",
                self.rows, "x", self.cols,
            )
        return i * self.cols + j

    # `m[i, j]` aborts on a bad index like `List`; `get`/`set` raise instead.
    def get(self, i: Int, j: Int) raises -> Float64:
        return self.data[self._checked(i, j)]

    def set(mut self, i: Int, j: Int, value: Float64) raises:
        self.data[self._checked(i, j)] = value

    def flat(self, i: Int) -> Float64:
        return self.data[i]

    def size(self) -> Int:
        return self.rows * self.cols

    def copy(self) -> Matrix:
        var out = Matrix(self.rows, self.cols)
        out.data = _copy_list(self.data)
        return out^

    def transpose(self) -> Matrix:
        var out = Matrix(self.cols, self.rows)
        for i in range(self.rows):
            for j in range(self.cols):
                out[j, i] = self[i, j]
        return out^

    def adjoint(self) -> Matrix:
        return self.transpose()

    def conjugate(self) -> Matrix:
        return self.copy()

    def norm(self) raises -> Float64:
        var ws = Workspace(1)
        return ws.nrm2(self.data)

    def trace(self) raises -> Float64:
        if self.rows != self.cols:
            raise Error("Trace: matrix must be square")
        var s = 0.0
        for i in range(self.rows):
            s += self[i, i]
        return s


def zeros(rows: Int, cols: Int) raises -> Matrix:
    _check_shape("zeros", rows, cols)
    return Matrix(rows, cols)


def ones(rows: Int, cols: Int) raises -> Matrix:
    # Checked before the product bounds the fill loop.
    _check_shape("ones", rows, cols)
    var data = List[Float64]()
    for _ in range(rows * cols):
        data.append(1.0)
    return Matrix(rows, cols, data)


def eye(n: Int) raises -> Matrix:
    if n < 0:
        raise Error("eye: negative dimension")
    _check_shape("eye", n, n)
    var out = Matrix(n, n)
    for i in range(n):
        out[i, i] = 1.0
    return out^


def array(rows: List[List[Float64]]) raises -> Matrix:
    var nrows = len(rows)
    if nrows == 0:
        return Matrix(0, 0)
    var ncols = len(rows[0])
    var data = List[Float64]()
    for row in rows:
        if len(row) != ncols:
            raise Error("array: ragged matrix")
        for v in row:
            data.append(v)
    return Matrix(nrows, ncols, data)


def from_flat(values: List[Float64], rows: Int, cols: Int) raises -> Matrix:
    return Matrix(rows, cols, values)


def sparse_from_dense(a: Matrix) -> SparseCSC:
    """Build a 0-based CSC matrix from a dense Matrix, skipping exact zeros."""
    var colptr = List[UInt]()
    var rowval = List[UInt]()
    var data = List[Float64]()
    colptr.append(0)
    for j in range(a.cols):
        for i in range(a.rows):
            var value = a[i, j]
            if value != 0.0:
                rowval.append(UInt(i))
                data.append(value)
        colptr.append(UInt(len(data)))
    return SparseCSC(a.rows, a.cols, colptr^, rowval^, data^)^



# Pointers are non-nullable, so an empty Optional models the null handle that
# libjabr overwrites through its address.
comptime WSHandle = Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]


struct Workspace:
    """A libjabr workspace for double-precision matrices."""

    var handle: WSHandle

    def __init__(out self, max_threads: Int = 1) raises:
        # A negative count is an error, as in the other bindings; 0 means 1.
        if max_threads < 0:
            raise Error("Workspace: max_threads must be >= 0, got ", max_threads)
        var threads = max_threads
        if threads < 1:
            threads = 1
        self.handle = None
        var status = external_call["jabr_f64_workspace_create", c_int](
            c_size_t(threads), Pointer(to=self.handle)
        )
        _check("NewWorkspace", status)
        if not self.handle:
            raise Error("jabr.NewWorkspace: libjabr returned a null workspace")

    def __deinit__(deinit self):
        if self.handle:
            external_call["jabr_f64_workspace_destroy", NoneType](
                self.handle.value()
            )

    def max_threads(self) raises -> Int:
        return Int(
            external_call["jabr_f64_workspace_max_threads", c_size_t](
                self.handle.value()
            )
        )

    def gemm(
        self,
        a: Matrix,
        b: Matrix,
        alpha: Float64 = 1.0,
        beta: Float64 = 0.0,
        op_a: Int = 0,
        op_b: Int = 0,
        threads: Int = 1,
    ) raises -> Matrix:
        # Bit 0 of an op code transposes (OP_T, OP_C); bit 1 only conjugates.
        var ta = (op_a & 1) != 0
        var tb = (op_b & 1) != 0
        var m = a.cols if ta else a.rows
        var k = a.rows if ta else a.cols
        var k2 = b.cols if tb else b.rows
        var n = b.rows if tb else b.cols
        if k != k2:
            raise Error("gemm: inner dimensions do not match")
        var c = Matrix(m, n)
        var cd = _mat_desc(c.data, m, n)
        var ad = _mat_desc(a.data, a.rows, a.cols)
        var bd = _mat_desc(b.data, b.rows, b.cols)
        var al = c_double(alpha)
        var be = c_double(beta)
        var status = external_call["jabr_f64_gemm", c_int](
            self.handle.value(),
            Pointer(to=cd),
            Pointer(to=ad),
            c_int(op_a),
            Pointer(to=bd),
            c_int(op_b),
            Pointer(to=al),
            Pointer(to=be),
            c_size_t(threads),
        )
        _ = len(a.data)
        _ = len(b.data)
        _check("gemm", status)
        return c^

    def mul(self, a: Matrix, b: Matrix) raises -> Matrix:
        return self.gemm(a, b)

    def dot(self, x: List[Float64], y: List[Float64]) raises -> Float64:
        if len(x) != len(y):
            raise Error("dot: vector lengths do not match")
        var xd = _vec_desc(x)
        var yd = _vec_desc(y)
        var out = c_double(0.0)
        var status = external_call["jabr_f64_dotu", c_int](
            Pointer(to=xd), Pointer(to=yd), Pointer(to=out)
        )
        _ = len(x)
        _ = len(y)
        _check("dot", status)
        return Float64(out)

    def dotc(self, x: List[Float64], y: List[Float64]) raises -> Float64:
        if len(x) != len(y):
            raise Error("dotc: vector lengths do not match")
        var xd = _vec_desc(x)
        var yd = _vec_desc(y)
        var out = c_double(0.0)
        var status = external_call["jabr_f64_dotc", c_int](
            Pointer(to=xd), Pointer(to=yd), Pointer(to=out)
        )
        _ = len(x)
        _ = len(y)
        _check("dotc", status)
        return Float64(out)

    def nrm2(self, x: List[Float64]) raises -> Float64:
        var xd = _vec_desc(x)
        var out = c_double(0.0)
        var status = external_call["jabr_f64_nrm2", c_int](
            Pointer(to=xd), Pointer(to=out)
        )
        _ = len(x)
        _check("nrm2", status)
        return Float64(out)

    def asum(self, x: List[Float64]) raises -> Float64:
        var xd = _vec_desc(x)
        var out = c_double(0.0)
        var status = external_call["jabr_f64_asum", c_int](
            Pointer(to=xd), Pointer(to=out)
        )
        _ = len(x)
        _check("asum", status)
        return Float64(out)

    def iamax(self, x: List[Float64]) raises -> Int:
        var xd = _vec_desc(x)
        var out = c_size_t(0)
        var status = external_call["jabr_f64_iamax", c_int](
            Pointer(to=xd), Pointer(to=out)
        )
        _ = len(x)
        _check("iamax", status)
        return Int(out)

    def scal(self, alpha: Float64, x: List[Float64]) raises -> List[Float64]:
        var out = _copy_list(x)
        var xd = _vec_desc(out)
        var al = c_double(alpha)
        var status = external_call["jabr_f64_scal", c_int](
            Pointer(to=al), Pointer(to=xd)
        )
        _ = len(out)
        _check("scal", status)
        return out^

    def axpy(self, alpha: Float64, x: List[Float64], y: List[Float64]) raises -> List[Float64]:
        if len(x) != len(y):
            raise Error("axpy: vector lengths do not match")
        var out = _copy_list(y)
        var xd = _vec_desc(x)
        var yd = _vec_desc(out)
        var al = c_double(alpha)
        var status = external_call["jabr_f64_axpy", c_int](
            Pointer(to=al), Pointer(to=xd), Pointer(to=yd)
        )
        _ = len(x)
        _ = len(out)
        _check("axpy", status)
        return out^

    def axpby(
        self, alpha: Float64, x: List[Float64], beta: Float64, y: List[Float64]
    ) raises -> List[Float64]:
        if len(x) != len(y):
            raise Error("axpby: vector lengths do not match")
        var out = _copy_list(y)
        var xd = _vec_desc(x)
        var yd = _vec_desc(out)
        var al = c_double(alpha)
        var be = c_double(beta)
        var status = external_call["jabr_f64_axpby", c_int](
            Pointer(to=al), Pointer(to=xd), Pointer(to=be), Pointer(to=yd)
        )
        _ = len(x)
        _ = len(out)
        _check("axpby", status)
        return out^

    def rotg(self, a: Float64, b: Float64) raises -> Tuple[Float64, Float64, Float64]:
        var aa = c_double(a)
        var bb = c_double(b)
        var c = c_double(0.0)
        var s = c_double(0.0)
        var status = external_call["jabr_f64_rotg", c_int](
            Pointer(to=aa), Pointer(to=bb), Pointer(to=c), Pointer(to=s)
        )
        _check("rotg", status)
        return (Float64(aa), Float64(c), Float64(s))

    def gemv(
        self,
        a: Matrix,
        x: List[Float64],
        alpha: Float64 = 1.0,
        beta: Float64 = 0.0,
        op_a: Int = 0,
    ) raises -> List[Float64]:
        var ta = (op_a & 1) != 0
        var m = a.cols if ta else a.rows
        var n = a.rows if ta else a.cols
        if len(x) != n:
            raise Error("gemv: vector length does not match matrix")
        var y = _zeros(m)
        var ad = _mat_desc(a.data, a.rows, a.cols)
        var xd = _vec_desc(x)
        var yd = _vec_desc(y)
        var al = c_double(alpha)
        var be = c_double(beta)
        var status = external_call["jabr_f64_gemv", c_int](
            Pointer(to=ad),
            c_int(op_a),
            Pointer(to=xd),
            Pointer(to=yd),
            Pointer(to=al),
            Pointer(to=be),
        )
        _ = len(a.data)
        _ = len(x)
        _ = len(y)
        _check("gemv", status)
        return y^

    def trsm(
        self,
        a: Matrix,
        x: Matrix,
        alpha: Float64 = 1.0,
        upper: Bool = True,
        op_a: Int = 0,
        unit: Bool = False,
        side_left: Bool = True,
        threads: Int = 1,
    ) raises -> Matrix:
        var out = x.copy()
        var ad = _mat_desc(a.data, a.rows, a.cols)
        var xd = _mat_desc(out.data, out.rows, out.cols)
        var al = c_double(alpha)
        var status = external_call["jabr_f64_trsm", c_int](
            self.handle.value(),
            Pointer(to=ad),
            c_int(1 if upper else 0),
            c_int(op_a),
            c_int(1 if unit else 0),
            Pointer(to=xd),
            Pointer(to=al),
            c_int(1 if side_left else 0),
            c_size_t(threads),
        )
        _ = len(a.data)
        _ = len(out.data)
        _check("trsm", status)
        return out^

    def trmm(
        self,
        a: Matrix,
        x: Matrix,
        alpha: Float64 = 1.0,
        upper: Bool = True,
        op_a: Int = 0,
        unit: Bool = False,
        side_left: Bool = True,
        threads: Int = 1,
    ) raises -> Matrix:
        var out = x.copy()
        var ad = _mat_desc(a.data, a.rows, a.cols)
        var xd = _mat_desc(out.data, out.rows, out.cols)
        var al = c_double(alpha)
        var status = external_call["jabr_f64_trmm", c_int](
            self.handle.value(),
            Pointer(to=ad),
            c_int(1 if upper else 0),
            c_int(op_a),
            c_int(1 if unit else 0),
            Pointer(to=xd),
            Pointer(to=al),
            c_int(1 if side_left else 0),
            c_size_t(threads),
        )
        _ = len(a.data)
        _ = len(out.data)
        _check("trmm", status)
        return out^

    def cholesky(self, a: Matrix) raises -> CholeskyFactor:
        if a.rows != a.cols:
            raise Error("Cholesky: input must be square")
        var n = a.rows
        var raw = Matrix(n, n)
        var ad = _mat_desc(a.data, n, n)
        var rawd = JabrMatrixDesc(
            data=_ptr_of(raw.data), rows=UInt(n), cols=UInt(n), ld=UInt(n), layout=c_int(1)
        )
        var info = c_size_t(0)
        var status = external_call["jabr_f64_cholesky_factor", c_int](
            self.handle.value(),
            Pointer(to=ad),
            Pointer(to=rawd),
            c_int(1),
            c_int(1),
            c_int(1),
            c_size_t(1),
            Pointer(to=info),
        )
        _ = len(a.data)
        _ = len(raw.data)
        _check("Cholesky", status, Int(info))
        return CholeskyFactor(_col_to_row(raw), n, Int(info))^

    def lu(self, a: Matrix, check: Bool = True) raises -> LUFactor:
        """LU factorization; with `check=False` a singular matrix is not an error."""
        var m = a.rows
        var n = a.cols
        var k = m if m < n else n
        var raw = Matrix(m, n)
        var ad = _mat_desc(a.data, m, n)
        var rawd = JabrMatrixDesc(
            data=_ptr_of(raw.data), rows=UInt(m), cols=UInt(n), ld=UInt(m), layout=c_int(1)
        )
        var cpiv = List[UInt]()
        for _ in range(k if k > 0 else 1):
            cpiv.append(0)
        var info = c_size_t(0)
        var status = external_call["jabr_f64_lu_factor_0b", c_int](
            self.handle.value(),
            Pointer(to=ad),
            Pointer(to=rawd),
            cpiv.unsafe_ptr(),
            c_int(1) if check else c_int(0),
            c_size_t(1),
            Pointer(to=info),
        )
        _ = len(a.data)
        _ = len(raw.data)
        _ = len(cpiv)
        _check("LU", status, Int(info))
        var pivots = List[Int]()
        var perm = List[Int]()
        for i in range(m):
            perm.append(i)
        for i in range(k):
            var q = Int(cpiv[i])
            # An out-of-range pivot is an error, as in the other bindings;
            # it is never silently skipped (solves swap rows by it).
            if q < 0 or q >= m:
                raise Error("LU: libjabr returned invalid pivot ", q, " at step ", i)
            pivots.append(q)
            var tmp = perm[i]
            perm[i] = perm[q]
            perm[q] = tmp
        return LUFactor(_col_to_row(raw), pivots^, perm^, m, n, Int(info))^

    def qr(self, a: Matrix, pivot: Bool = False) raises -> QRFactor:
        var m = a.rows
        var n = a.cols
        var k = m if m < n else n
        var raw = Matrix(m, n)
        var ad = _mat_desc(a.data, m, n)
        var rawd = JabrMatrixDesc(
            data=_ptr_of(raw.data), rows=UInt(m), cols=UInt(n), ld=UInt(m), layout=c_int(1)
        )
        var tau = _zeros(k if k > 0 else 1)
        var cpiv = List[UInt]()
        for _ in range(n if n > 0 else 1):
            cpiv.append(0)
        var info = c_size_t(0)
        var status = external_call["jabr_f64_qr_factor_0b", c_int](
            self.handle.value(),
            Pointer(to=ad),
            Pointer(to=rawd),
            tau.unsafe_ptr(),
            cpiv.unsafe_ptr(),
            c_int(1 if pivot else 0),
            c_size_t(1),
            Pointer(to=info),
        )
        _ = len(a.data)
        _ = len(raw.data)
        _ = len(tau)
        _ = len(cpiv)
        _check("QR", status, Int(info))
        var tau_vals = List[Float64]()
        var piv_vals = List[Int]()
        for i in range(k):
            tau_vals.append(tau[i])
        for i in range(n):
            piv_vals.append(Int(cpiv[i]))
        return QRFactor(_col_to_row(raw), tau_vals^, piv_vals^, m, n, pivot, Int(info))^

    def ldlt(self, a: Matrix, unpivoted: Bool = False) raises -> LDLTFactor:
        if a.rows != a.cols:
            raise Error("LDLT: input must be square")
        var n = a.rows
        var lraw = Matrix(n, n)
        var draw = Matrix(n, n)
        var ad = _mat_desc(a.data, n, n)
        var ld = JabrMatrixDesc(
            data=_ptr_of(lraw.data), rows=UInt(n), cols=UInt(n), ld=UInt(n), layout=c_int(1)
        )
        var dd = JabrMatrixDesc(
            data=_ptr_of(draw.data), rows=UInt(n), cols=UInt(n), ld=UInt(n), layout=c_int(1)
        )
        var cperm = List[UInt]()
        var cblock = List[UInt8]()
        for _ in range(n if n > 0 else 1):
            cperm.append(0)
            cblock.append(0)
        var info = c_size_t(0)
        var status: c_int
        if unpivoted:
            status = external_call["jabr_f64_ldlt_unpivoted_factor_0b", c_int](
                self.handle.value(),
                Pointer(to=ad),
                Pointer(to=ld),
                Pointer(to=dd),
                cperm.unsafe_ptr(),
                cblock.unsafe_ptr(),
                c_int(1),
                c_int(0),
                c_int(1),
                c_size_t(1),
                Pointer(to=info),
            )
        else:
            status = external_call["jabr_f64_ldlt_factor_0b", c_int](
                self.handle.value(),
                Pointer(to=ad),
                Pointer(to=ld),
                Pointer(to=dd),
                cperm.unsafe_ptr(),
                cblock.unsafe_ptr(),
                c_int(1),
                c_int(0),
                c_int(1),
                c_size_t(1),
                Pointer(to=info),
            )
        _ = len(a.data)
        _ = len(lraw.data)
        _ = len(draw.data)
        _ = len(cperm)
        _ = len(cblock)
        _check("LDLT", status, Int(info))
        var perm = List[Int]()
        var block2 = List[Bool]()
        for i in range(n):
            perm.append(Int(cperm[i]))
            block2.append(cblock[i] != 0)
        return LDLTFactor(
            _col_to_row(lraw), _col_to_row(draw), perm^, block2^, n, Int(info)
        )^

    def lq(self, a: Matrix) raises -> LQFactor:
        var qr_factor = self.qr(a.transpose(), False)
        return LQFactor(qr_factor^, a.rows, a.cols)^

    def sparse_cholesky(self, a: SparseCSC, check: Bool = True) raises -> SparseFactor:
        _ = self
        return _sparse_cholesky_impl(a, check)^

    def sparse_ldlt(self, a: SparseCSC) raises -> SparseFactor:
        _ = self
        return _sparse_ldlt_impl(a)^

    def sparse_lu(self, a: SparseCSC) raises -> SparseFactor:
        _ = self
        return _sparse_lu_impl(a)^

    def sparse_qr(self, a: SparseCSC) raises -> SparseFactor:
        _ = self
        return _sparse_qr_impl(a)^

    def eigen_sym(self, a: Matrix, lower: Bool = False) raises -> SymEigenFactor:
        """Symmetric eigendecomposition; reads the upper triangle unless `lower`."""
        return self._eigen_sym(a, lower, True)

    def eigvals_sym(self, a: Matrix, lower: Bool = False) raises -> List[Float64]:
        """Ascending eigenvalues of a symmetric matrix (no eigenvectors)."""
        return self._eigen_sym(a, lower, False).values()

    def _eigen_sym(self, a: Matrix, lower: Bool, want_vectors: Bool) raises -> SymEigenFactor:
        if a.rows != a.cols:
            raise Error("eigen_sym: input must be square")
        var n = a.rows
        var ad = _mat_desc(a.data, n, n)
        var values = _zeros(n if n > 0 else 1)
        # Values-only calls pass NULL vectors, so skip the n*n buffer.
        var vn = n if want_vectors else 0
        var vraw = Matrix(vn, vn)
        var vd = _col_desc(vraw.data, vn, vn)
        var vptr = 0  # optional descriptor address; 0 is passed as NULL
        if want_vectors:
            vptr = Int(Pointer(to=vd))
        var info = c_size_t(0)
        var status = external_call["jabr_f64_eigen_sym", c_int](
            self.handle.value(),
            Pointer(to=ad),
            values.unsafe_ptr(),
            vptr,
            c_int(0 if lower else 1),
            c_int(1),
            c_size_t(1),
            Pointer(to=info),
        )
        _ = len(a.data)
        _ = len(values)
        _ = len(vraw.data)
        _ = vd.rows
        _check("eigen_sym", status, Int(info))
        var w = List[Float64]()
        for i in range(n):
            w.append(values[i])
        return SymEigenFactor(w^, _col_to_row(vraw), n, want_vectors, Int(info))

    def eigen(self, a: Matrix) raises -> EigenFactor:
        """General (nonsymmetric) eigendecomposition with complex results."""
        return self._eigen(a, True)

    def eigvals(self, a: Matrix) raises -> Tuple[List[Float64], List[Float64]]:
        """Complex eigenvalues of a general matrix as (real parts, imaginary parts)."""
        var f = self._eigen(a, False)
        return (f.values_re(), f.values_im())

    def _eigen(self, a: Matrix, want_vectors: Bool) raises -> EigenFactor:
        if a.rows != a.cols:
            raise Error("eigen: input must be square")
        var n = a.rows
        var ad = _mat_desc(a.data, n, n)
        # Complex outputs are interleaved (re, im) jabr_c64 values.
        var values = _zeros(2 * n if n > 0 else 2)
        # Values-only calls pass NULL vectors, so skip the 2*n*n buffer.
        var vn = n if want_vectors else 0
        var vraw = _zeros(2 * vn * vn if vn > 0 else 2)
        var vd = _col_desc(vraw, vn, vn)
        var vptr = 0  # optional descriptor address; 0 is passed as NULL
        if want_vectors:
            vptr = Int(Pointer(to=vd))
        var info = c_size_t(0)
        var status = external_call["jabr_f64_eigen_general", c_int](
            self.handle.value(),
            Pointer(to=ad),
            values.unsafe_ptr(),
            vptr,
            c_size_t(1),
            Pointer(to=info),
        )
        _ = len(a.data)
        _ = len(values)
        _ = len(vraw)
        _ = vd.rows
        _check("eigen", status, Int(info))
        var wre = List[Float64]()
        var wim = List[Float64]()
        for i in range(n):
            wre.append(values[2 * i])
            wim.append(values[2 * i + 1])
        var vre = Matrix(vn, vn)
        var vim = Matrix(vn, vn)
        if want_vectors:
            for j in range(n):
                for i in range(n):
                    vre[i, j] = vraw[2 * (j * n + i)]
                    vim[i, j] = vraw[2 * (j * n + i) + 1]
        return EigenFactor(wre^, wim^, vre^, vim^, n, want_vectors, Int(info))

    def svd(self, a: Matrix, full: Bool = False) raises -> SVDFactor:
        """Singular value decomposition A = U*diag(S)*Vt (thin unless `full`)."""
        return self._svd(a, full, True)

    def svdvals(self, a: Matrix) raises -> List[Float64]:
        """Descending singular values (no singular vectors)."""
        return self._svd(a, False, False).s()

    def _svd(self, a: Matrix, full: Bool, want_vectors: Bool) raises -> SVDFactor:
        var m = a.rows
        var n = a.cols
        var k = m if m < n else n
        var ucols = m if full else k
        var vtrows = n if full else k
        var ad = _mat_desc(a.data, m, n)
        var s = _zeros(k if k > 0 else 1)
        # Values-only calls pass NULL U/Vt, so skip those buffers.
        var um = m if want_vectors else 0
        var uc = ucols if want_vectors else 0
        var vr = vtrows if want_vectors else 0
        var vc = n if want_vectors else 0
        var uraw = Matrix(um, uc)
        var vtraw = Matrix(vr, vc)
        var ud = _col_desc(uraw.data, um, uc)
        var vtd = _col_desc(vtraw.data, vr, vc)
        var uptr = 0  # optional descriptor address; 0 is passed as NULL
        var vtptr = 0  # optional descriptor address; 0 is passed as NULL
        if want_vectors:
            uptr = Int(Pointer(to=ud))
            vtptr = Int(Pointer(to=vtd))
        var info = c_size_t(0)
        var status = external_call["jabr_f64_svd_factor", c_int](
            self.handle.value(),
            Pointer(to=ad),
            uptr,
            s.unsafe_ptr(),
            vtptr,
            c_int(1 if full else 0),
            c_size_t(1),
            Pointer(to=info),
        )
        _ = len(a.data)
        _ = len(s)
        _ = len(uraw.data)
        _ = len(vtraw.data)
        _ = ud.rows
        _ = vtd.rows
        _check("svd", status, Int(info))
        var sv = List[Float64]()
        for i in range(k):
            sv.append(s[i])
        return SVDFactor(
            _col_to_row(uraw), sv^, _col_to_row(vtraw), m, n, full, want_vectors, Int(info)
        )

    def solve(self, a: Matrix, b: Matrix) raises -> Matrix:
        if a.rows != a.cols:
            raise Error("Solve: matrix must be square")
        var factor = self.lu(a)
        return factor.solve_mat(b)^

    def solve_vec(self, a: Matrix, b: List[Float64]) raises -> List[Float64]:
        if a.rows != a.cols:
            raise Error("Solve: matrix must be square")
        var factor = self.lu(a)
        return factor.solve_vec(b)^

    def inv(self, a: Matrix) raises -> Matrix:
        if a.rows != a.cols:
            raise Error("Inv: matrix must be square")
        var factor = self.lu(a)
        return factor.solve_mat(eye(a.rows))^

    def det(self, a: Matrix) raises -> Float64:
        if a.rows != a.cols:
            raise Error("Det: matrix must be square")
        # A singular matrix has determinant zero (LinearAlgebra.det).
        var factor = self.lu(a, check=False)
        return factor.det()

    def solve_triangular(
        self, a: Matrix, b: Matrix, lower: Bool = False
    ) raises -> Matrix:
        return self.trsm(a, b, 1.0, not lower, 0, False, True, 1)^

    def solve_triangular_vec(
        self, a: Matrix, b: List[Float64], lower: Bool = False
    ) raises -> List[Float64]:
        if a.rows != a.cols or len(b) != a.rows:
            raise Error("solve_triangular: dimension mismatch")
        var bm = Matrix(a.rows, 1, b)
        var xm = self.trsm(a, bm, 1.0, not lower, 0, False, True, 1)
        var out = _zeros(a.rows)
        for i in range(a.rows):
            out[i] = xm[i, 0]
        return out^


def _col_to_row(raw: Matrix) -> Matrix:
    """Convert column-major C factor output stored in a flat Matrix buffer."""
    var nrows = raw.rows
    var ncols = raw.cols
    var out = Matrix(nrows, ncols)
    for j in range(ncols):
        for i in range(nrows):
            out[i, j] = raw.data[j * nrows + i]
    return out^


def _apply_reflector(
    mut y: Matrix, idx: Int, data: Matrix, tau: List[Float64]
):
    var t = tau[idx]
    if t == 0.0:
        return
    var nr = y.rows - idx
    if nr <= 0:
        return
    var v = _zeros(nr)
    v[0] = 1.0
    for i in range(1, nr):
        v[i] = data[idx + i, idx]
    var w = _zeros(y.cols)
    for j in range(y.cols):
        var s = 0.0
        for i in range(nr):
            s += v[i] * y[idx + i, j]
        w[j] = t * s
    for i in range(nr):
        for j in range(y.cols):
            y[idx + i, j] = y[idx + i, j] - v[i] * w[j]


comptime SparseFactorHandle = Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]


struct SparseFactor:
    """Opaque handle to a native sparse direct factorization."""

    var handle: SparseFactorHandle
    # Private: they size the buffers passed to the native solve, so changing
    # them would let it read or write out of bounds. Use rows() and cols().
    var _rows: Int
    var _cols: Int
    var info_count: Int

    def __init__(
        out self,
        var handle: SparseFactorHandle,
        rows: Int,
        cols: Int,
        info_count: Int,
    ):
        self.handle = handle^
        self._rows = rows
        self._cols = cols
        self.info_count = info_count

    def __deinit__(deinit self):
        if self.handle:
            external_call["jabr_f64_sparse_factor_free", NoneType](
                self.handle.value()
            )

    def free(mut self):
        """Release the native factor handle (idempotent)."""
        if self.handle:
            external_call["jabr_f64_sparse_factor_free", NoneType](
                self.handle.value()
            )
            self.handle = None

    def rows(self) -> Int:
        return self._rows

    def cols(self) -> Int:
        return self._cols

    def success(self) -> Bool:
        if self.handle:
            return self.info_count == 0
        return False

    def info(self) -> Int:
        return self.info_count

    def solve_vec(self, b: List[Float64]) raises -> List[Float64]:
        if not self.handle:
            raise Error("Sparse.solve: factor has been freed")
        if len(b) != self._rows:
            raise Error("Sparse.solve: wrong RHS length")
        var x = _zeros(self._cols)
        if self._cols == 0:
            return x^
        var status = external_call["jabr_f64_sparse_factor_solve", c_int](
            self.handle.value(), b.unsafe_ptr(), x.unsafe_ptr()
        )
        _ = len(b)
        _ = len(x)
        _check("sparse_solve", status, self.info_count)
        return x^

    def solve_mat(self, b: Matrix) raises -> Matrix:
        if not self.handle:
            raise Error("Sparse.solve: factor has been freed")
        if b.rows != self._rows:
            raise Error("Sparse.solve: wrong RHS rows")
        var out = Matrix(self._cols, b.cols)
        for j in range(b.cols):
            var col = _zeros(self._rows)
            for i in range(self._rows):
                col[i] = b[i, j]
            var x = self.solve_vec(col)
            for i in range(self._cols):
                out[i, j] = x[i]
        return out^


def _validate_sparse_csc(op: String, a: SparseCSC) raises:
    if a.rows < 0 or a.cols < 0:
        raise Error(op, ": negative dimensions")
    if len(a.colptr) != a.cols + 1:
        raise Error(op, ": colptr length must be cols + 1")
    if len(a.rowval) != a.nnz or len(a.data) != a.nnz:
        raise Error(op, ": rowval/data length must match nnz")


def _sparse_sift(
    mut r: List[UInt], mut v: List[Float64], base: Int, start: Int, hi: Int
):
    # Max-heap sift-down on the 1-based heap r[base + 1 .. base + hi].
    var root = start
    while 2 * root <= hi:
        var child = 2 * root
        if child < hi and r[base + child - 1] < r[base + child]:
            child += 1
        if r[base + root - 1] >= r[base + child - 1]:
            return
        var tr = r[base + root - 1]
        r[base + root - 1] = r[base + child - 1]
        r[base + child - 1] = tr
        var tv = v[base + root - 1]
        v[base + root - 1] = v[base + child - 1]
        v[base + child - 1] = tv
        root = child


def _validate_sparse_structure(op: String, a: SparseCSC, canonical: Bool) raises:
    _validate_sparse_csc(op, a)
    if Int(a.colptr[0]) != 0 or Int(a.colptr[a.cols]) != a.nnz:
        raise Error(op, ": colptr must start at 0 and end at nnz")
    for j in range(a.cols):
        var cs = Int(a.colptr[j])
        var ce = Int(a.colptr[j + 1])
        if ce < cs or ce > a.nnz:
            raise Error(op, ": colptr must be non-decreasing")
        for p in range(cs, ce):
            if a.rowval[p] >= UInt(a.rows):
                raise Error(op, ": row index out of range")
            if canonical and p > cs and a.rowval[p] <= a.rowval[p - 1]:
                raise Error(
                    op,
                    ": row indices in column ",
                    j,
                    " are not strictly ascending (unsorted or duplicate);",
                    " convert the input with sparse_canonicalize first",
                )


def sparse_canonicalize(a: SparseCSC) raises -> SparseCSC:
    """Return a canonical copy of `a`: each column's rows sorted ascending
    (values permuted along) and duplicate rows summed. `a` is not modified."""
    _validate_sparse_structure("sparse_canonicalize", a, False)
    var rowval = List[UInt]()
    for r in a.rowval:
        rowval.append(r)
    var data = _copy_list(a.data)
    var colptr = List[UInt]()
    colptr.append(UInt(0))
    var out_rows = List[UInt]()
    var out_data = List[Float64]()
    for j in range(a.cols):
        var cs = Int(a.colptr[j])
        var ce = Int(a.colptr[j + 1])
        var n = ce - cs
        var k = n // 2
        while k >= 1:
            _sparse_sift(rowval, data, cs, k, n)
            k -= 1
        var last = n
        while last >= 2:
            var tr = rowval[cs]
            rowval[cs] = rowval[cs + last - 1]
            rowval[cs + last - 1] = tr
            var tv = data[cs]
            data[cs] = data[cs + last - 1]
            data[cs + last - 1] = tv
            _sparse_sift(rowval, data, cs, 1, last - 1)
            last -= 1
        for p in range(cs, ce):
            if p > cs and rowval[p] == rowval[p - 1]:
                out_data[len(out_data) - 1] += data[p]
            else:
                out_rows.append(rowval[p])
                out_data.append(data[p])
        colptr.append(UInt(len(out_rows)))
    return SparseCSC(a.rows, a.cols, colptr^, out_rows^, out_data^)


def _check_sparse_factor(op: String, status: c_int, info: Int) raises:
    # The CSC structure was validated above, so status 4 means libjabr
    # rejected the values or (Cholesky/LDLT) upper-triangle-only storage.
    if status == c_int(4):
        raise Error(
            "jabr.",
            op,
            ": status 4 (the values contain NaN or Inf, or a Cholesky/LDLT",
            " input stores only its strict upper triangle) [jabr status 4]",
        )
    _check(op, status, info)


def _sparse_cholesky_impl(a: SparseCSC, check: Bool = True) raises -> SparseFactor:
    _validate_sparse_structure("sparse_cholesky", a, True)
    var desc = _sparse_desc(a)
    var handle: SparseFactorHandle = None
    var info = c_size_t(0)
    var status = external_call["jabr_f64_sparse_cholesky_factor", c_int](
        Pointer(to=desc),
        c_int(1 if check else 0),
        Pointer(to=handle),
        Pointer(to=info),
    )
    _ = len(a.data)
    _ = len(a.colptr)
    _ = len(a.rowval)
    _check_sparse_factor("sparse_cholesky", status, Int(info))
    if handle:
        return SparseFactor(handle^, a.rows, a.cols, Int(info))^
    raise Error("sparse_cholesky: library returned a null factor")


def sparse_cholesky(a: SparseCSC, check: Bool = True) raises -> SparseFactor:
    """Sparse Cholesky factorization of a symmetric positive-definite CSC matrix.

    Only the lower triangle (diagonal included) is read; upper entries are ignored.
    """
    return _sparse_cholesky_impl(a, check)^


def _sparse_ldlt_impl(a: SparseCSC) raises -> SparseFactor:
    _validate_sparse_structure("sparse_ldlt", a, True)
    var desc = _sparse_desc(a)
    var handle: SparseFactorHandle = None
    var info = c_size_t(0)
    var status = external_call["jabr_f64_sparse_ldlt_factor", c_int](
        Pointer(to=desc), Pointer(to=handle), Pointer(to=info)
    )
    _ = len(a.data)
    _ = len(a.colptr)
    _ = len(a.rowval)
    _check_sparse_factor("sparse_ldlt", status, Int(info))
    if handle:
        return SparseFactor(handle^, a.rows, a.cols, Int(info))^
    raise Error("sparse_ldlt: library returned a null factor")


def sparse_ldlt(a: SparseCSC) raises -> SparseFactor:
    """Sparse LDL^T factorization of a symmetric CSC matrix.

    Only the lower triangle (diagonal included) is read; upper entries are ignored.
    """
    return _sparse_ldlt_impl(a)^


def _sparse_lu_impl(a: SparseCSC) raises -> SparseFactor:
    _validate_sparse_structure("sparse_lu", a, True)
    var desc = _sparse_desc(a)
    var handle: SparseFactorHandle = None
    var info = c_size_t(0)
    var status = external_call["jabr_f64_sparse_lu_factor", c_int](
        Pointer(to=desc), Pointer(to=handle), Pointer(to=info)
    )
    _ = len(a.data)
    _ = len(a.colptr)
    _ = len(a.rowval)
    _check_sparse_factor("sparse_lu", status, Int(info))
    if handle:
        return SparseFactor(handle^, a.rows, a.cols, Int(info))^
    raise Error("sparse_lu: library returned a null factor")


def sparse_lu(a: SparseCSC) raises -> SparseFactor:
    """Sparse LU factorization of a CSC matrix."""
    return _sparse_lu_impl(a)^


def _sparse_qr_impl(a: SparseCSC) raises -> SparseFactor:
    _validate_sparse_structure("sparse_qr", a, True)
    if a.rows < a.cols:
        raise Error("sparse_qr: input must have rows >= cols")
    var desc = _sparse_desc(a)
    var handle: SparseFactorHandle = None
    var info = c_size_t(0)
    var status = external_call["jabr_f64_sparse_qr_factor", c_int](
        Pointer(to=desc), Pointer(to=handle), Pointer(to=info)
    )
    _ = len(a.data)
    _ = len(a.colptr)
    _ = len(a.rowval)
    _check_sparse_factor("sparse_qr", status, Int(info))
    if handle:
        return SparseFactor(handle^, a.rows, a.cols, Int(info))^
    raise Error("sparse_qr: library returned a null factor")


def sparse_qr(a: SparseCSC) raises -> SparseFactor:
    """Sparse QR factorization of a CSC matrix (requires rows >= cols)."""
    return _sparse_qr_impl(a)^


struct CholeskyFactor:
    """Cholesky factorization A = L*L^T."""

    var data: Matrix
    var n: Int
    var info: Int

    def __init__(out self, var data: Matrix, n: Int, info: Int):
        self.data = data^
        self.n = n
        self.info = info

    def success(self) -> Bool:
        return self.info == 0

    def factors(self) -> Matrix:
        return self.data.copy()

    def l(self) raises -> Matrix:
        var out = Matrix(self.n, self.n)
        for i in range(self.n):
            for j in range(i + 1):
                out[i, j] = self.data[i, j]
        return out^

    def u(self) raises -> Matrix:
        return self.l()^.transpose()

    def solve_mat(self, b: Matrix) raises -> Matrix:
        if b.rows != self.n:
            raise Error("Cholesky.solve: wrong RHS rows")
        var ws = Workspace(1)
        var y = ws.trsm(self.data, b, 1.0, False, 0, False, True, 1)
        return ws.trsm(self.data, y, 1.0, False, 1, False, True, 1)^

    def solve_vec(self, b: List[Float64]) raises -> List[Float64]:
        if len(b) != self.n:
            raise Error("Cholesky.solve: wrong RHS length")
        var bm = Matrix(self.n, 1, b)
        var xm = self.solve_mat(bm)
        var out = _zeros(self.n)
        for i in range(self.n):
            out[i] = xm[i, 0]
        return out^

    def reconstruct(self) raises -> Matrix:
        var lmat = self.l()
        var ws = Workspace(1)
        return ws.gemm(lmat, lmat.transpose())^

    def det(self) -> Float64:
        var d = 1.0
        for i in range(self.n):
            d *= self.data[i, i]
        return d * d


struct LUFactor:
    """LU factorization with partial pivoting: A[p,:] = L*U."""

    var data: Matrix
    var pivots: List[Int]
    var permutation: List[Int]
    var m: Int
    var n: Int
    var info: Int

    def __init__(
        out self,
        var data: Matrix,
        var pivots: List[Int],
        var permutation: List[Int],
        m: Int,
        n: Int,
        info: Int,
    ):
        self.data = data^
        self.pivots = pivots^
        self.permutation = permutation^
        self.m = m
        self.n = n
        self.info = info

    def success(self) -> Bool:
        return self.info == 0

    def factors(self) -> Matrix:
        return self.data.copy()

    def p(self) -> List[Int]:
        return _copy_ints(self.permutation)

    def ipiv(self) -> List[Int]:
        return _copy_ints(self.pivots)

    def l(self) raises -> Matrix:
        var k = self.m if self.m < self.n else self.n
        var out = Matrix(self.m, k)
        for i in range(self.m):
            for j in range(k):
                if i == j:
                    out[i, j] = 1.0
                elif i > j:
                    out[i, j] = self.data[i, j]
        return out^

    def u(self) raises -> Matrix:
        var k = self.m if self.m < self.n else self.n
        var out = Matrix(k, self.n)
        for i in range(k):
            for j in range(i, self.n):
                out[i, j] = self.data[i, j]
        return out^

    def solve_mat(self, b: Matrix) raises -> Matrix:
        if self.m != self.n:
            raise Error("LU.solve: factor must be square")
        if b.rows != self.n:
            raise Error("LU.solve: wrong RHS rows")
        var work = b.copy()
        for i in range(self.n):
            var q = self.pivots[i]
            if q != i:
                for j in range(work.cols):
                    var tmp = work[i, j]
                    work[i, j] = work[q, j]
                    work[q, j] = tmp
        var ws = Workspace(1)
        var y = ws.trsm(self.data, work, 1.0, False, 0, True, True, 1)
        return ws.trsm(self.data, y, 1.0, True, 0, False, True, 1)^

    def solve_vec(self, b: List[Float64]) raises -> List[Float64]:
        if self.m != self.n or len(b) != self.n:
            raise Error("LU.solve: dimension mismatch")
        var bm = Matrix(self.n, 1, b)
        var xm = self.solve_mat(bm)
        var out = _zeros(self.n)
        for i in range(self.n):
            out[i] = xm[i, 0]
        return out^

    def reconstruct(self) raises -> Matrix:
        var ws = Workspace(1)
        var lu = ws.gemm(self.l(), self.u())
        var out = Matrix(self.m, self.n)
        for i in range(self.m):
            for j in range(self.n):
                out[self.permutation[i], j] = lu[i, j]
        return out^

    def det(self) raises -> Float64:
        if self.m != self.n:
            raise Error("LU.det: factor must be square")
        var d = 1.0
        for i in range(self.n):
            d *= self.data[i, i]
        var parity = 0
        for i in range(self.m):
            for j in range(i + 1, self.m):
                if self.permutation[i] > self.permutation[j]:
                    parity = 1 - parity
        return -d if parity != 0 else d


def _copy_ints(values: List[Int]) -> List[Int]:
    var out = List[Int]()
    for v in values:
        out.append(v)
    return out^


struct QRFactor:
    """Householder QR factorization A[:,p] = Q*R."""

    var data: Matrix
    var tau_values: List[Float64]
    var pivots: List[Int]
    var m: Int
    var n: Int
    var pivoted: Bool
    var info: Int

    def __init__(
        out self,
        var data: Matrix,
        var tau_values: List[Float64],
        var pivots: List[Int],
        m: Int,
        n: Int,
        pivoted: Bool,
        info: Int,
    ):
        self.data = data^
        self.tau_values = tau_values^
        self.pivots = pivots^
        self.m = m
        self.n = n
        self.pivoted = pivoted
        self.info = info

    def success(self) -> Bool:
        return self.info == 0

    def factors(self) -> Matrix:
        return self.data.copy()

    def tau(self) -> List[Float64]:
        return _copy_list(self.tau_values)

    def p(self) -> List[Int]:
        return _copy_ints(self.pivots)

    def r(self) raises -> Matrix:
        var k = self.m if self.m < self.n else self.n
        var out = Matrix(k, self.n)
        for i in range(k):
            for j in range(i, self.n):
                out[i, j] = self.data[i, j]
        return out^

    def _q_cols(self, cols: Int) raises -> Matrix:
        var q = Matrix(self.m, cols)
        var both = cols if cols < self.m else self.m
        for i in range(both):
            q[i, i] = 1.0
        var k = self.m if self.m < self.n else self.n
        for idx in range(k - 1, -1, -1):
            _apply_reflector(q, idx, self.data, self.tau_values)
        return q^

    def q(self) raises -> Matrix:
        var k = self.m if self.m < self.n else self.n
        return self._q_cols(k)^

    def q_full(self) raises -> Matrix:
        return self._q_cols(self.m)^

    def solve_mat(self, b: Matrix) raises -> Matrix:
        if self.m < self.n:
            raise Error("QR.solve: requires rows >= cols")
        if b.rows != self.m:
            raise Error("QR.solve: wrong RHS rows")
        var work = b.copy()
        for idx in range(self.n):
            _apply_reflector(work, idx, self.data, self.tau_values)
        var top = Matrix(self.n, work.cols)
        for i in range(self.n):
            for j in range(work.cols):
                top[i, j] = work[i, j]
        var rmat = Matrix(self.n, self.n)
        for i in range(self.n):
            for j in range(self.n):
                rmat[i, j] = self.data[i, j]
        var ws = Workspace(1)
        var solved = ws.trsm(rmat, top, 1.0, True, 0, False, True, 1)
        if self.pivoted:
            var tmp = Matrix(self.n, work.cols)
            for i in range(self.n):
                var p = self.pivots[i]
                for j in range(work.cols):
                    tmp[p, j] = solved[i, j]
            return tmp^
        return solved^

    def solve_vec(self, b: List[Float64]) raises -> List[Float64]:
        if len(b) != self.m:
            raise Error("QR.solve: wrong RHS length")
        var bm = Matrix(self.m, 1, b)
        var xm = self.solve_mat(bm)
        var out = _zeros(self.n)
        for i in range(self.n):
            out[i] = xm[i, 0]
        return out^

    def reconstruct(self) raises -> Matrix:
        var k = self.m if self.m < self.n else self.n
        var q = self._q_cols(k)
        var ws = Workspace(1)
        var a = ws.gemm(q, self.r())
        if not self.pivoted:
            return a^
        var out = Matrix(self.m, self.n)
        for i in range(self.m):
            for j in range(self.n):
                out[i, self.pivots[j]] = a[i, j]
        return out^

    def det(self) raises -> Float64:
        if self.m != self.n:
            raise Error("QR.det: factor must be square")
        var d = 1.0
        var neg = False
        for i in range(self.n):
            d *= self.data[i, i]
            if self.tau_values[i] != 0.0:
                neg = not neg
        if self.pivoted:
            var parity = 0
            for i in range(self.n):
                for j in range(i + 1, self.n):
                    if self.pivots[i] > self.pivots[j]:
                        parity = 1 - parity
            if parity != 0:
                neg = not neg
        return -d if neg else d


struct LDLTFactor:
    """Symmetric LDL^T factorization with optional Bunch-Kaufman pivoting."""

    var lraw: Matrix
    var d: Matrix
    var permutation: List[Int]
    var block_flags: List[Bool]
    var n: Int
    var info: Int

    def __init__(
        out self,
        var lraw: Matrix,
        var d: Matrix,
        var permutation: List[Int],
        var block_flags: List[Bool],
        n: Int,
        info: Int,
    ):
        self.lraw = lraw^
        self.d = d^
        self.permutation = permutation^
        self.block_flags = block_flags^
        self.n = n
        self.info = info

    def success(self) -> Bool:
        return self.info == 0

    def d_matrix(self) -> Matrix:
        return self.d.copy()

    def p(self) -> List[Int]:
        return _copy_ints(self.permutation)

    def block2(self) -> List[Bool]:
        var out = List[Bool]()
        for v in self.block_flags:
            out.append(v)
        return out^

    def l(self) raises -> Matrix:
        var out = Matrix(self.n, self.n)
        for i in range(self.n):
            out[i, i] = 1.0
            for j in range(i):
                out[i, j] = self.lraw[i, j]
        return out^

    def _is_permuted(self) -> Bool:
        for i in range(self.n):
            if self.permutation[i] != i:
                return True
        return False

    def _solve_d(self, mut work: Matrix) raises:
        var k = 0
        while k < self.n:
            if self.block_flags[k]:
                var a = self.d[k, k]
                var c = self.d[k + 1, k + 1]
                var b = self.d[k + 1, k]
                if b == 0.0:
                    if a == 0.0 or c == 0.0:
                        raise Error("LDLT.solve: singular 2x2 block")
                    for j in range(work.cols):
                        work[k, j] = work[k, j] / a
                        work[k + 1, j] = work[k + 1, j] / c
                else:
                    var pp = a / b
                    var qq = c / b
                    var den = pp * qq - 1.0
                    if den == 0.0:
                        raise Error("LDLT.solve: singular 2x2 block")
                    var t = 1.0 / den
                    for j in range(work.cols):
                        var y1 = work[k, j]
                        var y2 = work[k + 1, j]
                        work[k, j] = t * (qq * (y1 / b) - y2 / b)
                        work[k + 1, j] = t * (pp * (y2 / b) - y1 / b)
                k += 2
            else:
                var dv = self.d[k, k]
                if dv == 0.0:
                    raise Error("LDLT.solve: singular pivot")
                for j in range(work.cols):
                    work[k, j] = work[k, j] / dv
                k += 1

    def solve_mat(self, b: Matrix) raises -> Matrix:
        if b.rows != self.n:
            raise Error("LDLT.solve: wrong RHS rows")
        var work = b.copy()
        var permuted = self._is_permuted()
        if permuted:
            var pw = Matrix(self.n, work.cols)
            for i in range(self.n):
                for j in range(work.cols):
                    pw[i, j] = work[self.permutation[i], j]
            work = pw^
        var ws = Workspace(1)
        var y = ws.trsm(self.l(), work, 1.0, False, 0, True, True, 1)
        self._solve_d(y)
        var z = ws.trsm(self.l(), y, 1.0, False, 1, True, True, 1)
        if permuted:
            var out = Matrix(self.n, work.cols)
            for i in range(self.n):
                for j in range(work.cols):
                    out[self.permutation[i], j] = z[i, j]
            return out^
        return z^

    def solve_vec(self, b: List[Float64]) raises -> List[Float64]:
        if len(b) != self.n:
            raise Error("LDLT.solve: wrong RHS length")
        var bm = Matrix(self.n, 1, b)
        var xm = self.solve_mat(bm)
        var out = _zeros(self.n)
        for i in range(self.n):
            out[i] = xm[i, 0]
        return out^

    def reconstruct(self) raises -> Matrix:
        var lmat = self.l()
        var ws = Workspace(1)
        var ld = ws.gemm(lmat, self.d)
        var a = ws.gemm(ld, lmat.transpose())
        var out = Matrix(self.n, self.n)
        for i in range(self.n):
            for j in range(self.n):
                out[self.permutation[i], self.permutation[j]] = a[i, j]
        return out^

    def det(self) -> Float64:
        var res = 1.0
        var k = 0
        while k < self.n:
            if self.block_flags[k]:
                var a = self.d[k, k]
                var c = self.d[k + 1, k + 1]
                var b1 = self.d[k + 1, k]
                var b2 = self.d[k, k + 1]
                res *= a * c - b1 * b2
                k += 2
            else:
                res *= self.d[k, k]
                k += 1
        return res


struct LQFactor:
    """LQ factorization A = L*Q, computed from the QR factorization of A^T."""

    var qr: QRFactor
    var m: Int
    var n: Int

    def __init__(out self, var qr: QRFactor, m: Int, n: Int):
        self.qr = qr^
        self.m = m
        self.n = n

    def success(self) -> Bool:
        return self.qr.success()

    def l(self) raises -> Matrix:
        var k = self.m if self.m < self.n else self.n
        var rmat = self.qr.r()
        var out = Matrix(self.m, k)
        for i in range(self.m):
            for j in range(k):
                if i >= j:
                    out[i, j] = rmat[j, i]
        return out^

    def q(self) raises -> Matrix:
        var k = self.m if self.m < self.n else self.n
        var qt = self.qr.q_full()
        var out = Matrix(k, self.n)
        for i in range(k):
            for j in range(self.n):
                out[i, j] = qt[j, i]
        return out^

    def solve_mat(self, b: Matrix) raises -> Matrix:
        if self.m > self.n:
            raise Error("LQ.solve: requires rows <= cols")
        if b.rows != self.m:
            raise Error("LQ.solve: wrong RHS rows")
        var k = self.m
        var work = Matrix(self.n, b.cols)
        for i in range(self.m):
            for j in range(b.cols):
                work[i, j] = b[i, j]
        var rmat = self.qr.r()
        var lmat = Matrix(k, k)
        for i in range(k):
            for j in range(i + 1):
                lmat[i, j] = rmat[j, i]
        var top = Matrix(k, b.cols)
        for i in range(k):
            for j in range(b.cols):
                top[i, j] = work[i, j]
        var ws = Workspace(1)
        var solved = ws.trsm(lmat, top, 1.0, False, 0, False, True, 1)
        for i in range(k):
            for j in range(b.cols):
                work[i, j] = solved[i, j]
        for idx in range(k - 1, -1, -1):
            _apply_reflector(work, idx, self.qr.data, self.qr.tau_values)
        return work^

    def solve_vec(self, b: List[Float64]) raises -> List[Float64]:
        if len(b) != self.m:
            raise Error("LQ.solve: wrong RHS length")
        var bm = Matrix(self.m, 1, b)
        var xm = self.solve_mat(bm)
        var out = _zeros(self.n)
        for i in range(self.n):
            out[i] = xm[i, 0]
        return out^

    def reconstruct(self) raises -> Matrix:
        var ws = Workspace(1)
        return ws.gemm(self.l(), self.q())^

    def det(self) raises -> Float64:
        if self.m != self.n:
            raise Error("LQ.det: factor must be square")
        var lmat = self.l()
        var d = 1.0
        var neg = False
        for i in range(self.n):
            d *= lmat[i, i]
            if self.qr.tau_values[i] != 0.0:
                neg = not neg
        return -d if neg else d


struct SymEigenFactor:
    """Symmetric eigendecomposition A = V*diag(values)*V^T (ascending values)."""

    var w: List[Float64]
    var vecs: Matrix
    var n: Int
    var has_vectors: Bool
    var info: Int

    def __init__(
        out self, var w: List[Float64], var vecs: Matrix, n: Int, has_vectors: Bool, info: Int
    ):
        self.w = w^
        self.vecs = vecs^
        self.n = n
        self.has_vectors = has_vectors
        self.info = info

    def success(self) -> Bool:
        return self.info == 0

    def hermitian(self) -> Bool:
        return True

    def values(self) -> List[Float64]:
        return _copy_list(self.w)

    def vectors(self) raises -> Matrix:
        if not self.has_vectors:
            raise Error("SymEigenFactor: eigenvectors were not computed")
        return self.vecs.copy()

    def reconstruct(self) raises -> Matrix:
        var v = self.vectors()
        var vw = v.copy()
        for i in range(self.n):
            for j in range(self.n):
                vw[i, j] = v[i, j] * self.w[j]
        var ws = Workspace(1)
        return ws.gemm(vw, v.transpose())


struct EigenFactor:
    """General eigendecomposition A = V*diag(values)*inv(V) with complex results.

    Complex values and vectors are returned as separate real and imaginary parts.
    """

    var wre: List[Float64]
    var wim: List[Float64]
    var vre: Matrix
    var vim: Matrix
    var n: Int
    var has_vectors: Bool
    var info: Int

    def __init__(
        out self,
        var wre: List[Float64],
        var wim: List[Float64],
        var vre: Matrix,
        var vim: Matrix,
        n: Int,
        has_vectors: Bool,
        info: Int,
    ):
        self.wre = wre^
        self.wim = wim^
        self.vre = vre^
        self.vim = vim^
        self.n = n
        self.has_vectors = has_vectors
        self.info = info

    def success(self) -> Bool:
        return self.info == 0

    def hermitian(self) -> Bool:
        return False

    def values_re(self) -> List[Float64]:
        return _copy_list(self.wre)

    def values_im(self) -> List[Float64]:
        return _copy_list(self.wim)

    def vectors_re(self) raises -> Matrix:
        if not self.has_vectors:
            raise Error("EigenFactor: eigenvectors were not computed")
        return self.vre.copy()

    def vectors_im(self) raises -> Matrix:
        if not self.has_vectors:
            raise Error("EigenFactor: eigenvectors were not computed")
        return self.vim.copy()

    def reconstruct(self) raises -> Tuple[Matrix, Matrix]:
        """Return (real, imaginary) parts of V*diag(values)*inv(V)."""
        if not self.has_vectors:
            raise Error("EigenFactor: eigenvectors were not computed")
        var n = self.n
        # Solve X*V = V*diag(w), i.e. V^T X^T = (V*diag(w))^T, by complex
        # Gaussian elimination with partial pivoting on [V^T | (V*diag(w))^T].
        var are = Matrix(n, n)
        var aim = Matrix(n, n)
        var bre = Matrix(n, n)
        var bim = Matrix(n, n)
        for i in range(n):
            for j in range(n):
                are[i, j] = self.vre[j, i]
                aim[i, j] = self.vim[j, i]
                # (V*diag(w))^T[i, j] = V[j, i] * w[i]
                bre[i, j] = self.vre[j, i] * self.wre[i] - self.vim[j, i] * self.wim[i]
                bim[i, j] = self.vre[j, i] * self.wim[i] + self.vim[j, i] * self.wre[i]
        for col in range(n):
            var piv = col
            var best = are[col, col] * are[col, col] + aim[col, col] * aim[col, col]
            for r in range(col + 1, n):
                var mag = are[r, col] * are[r, col] + aim[r, col] * aim[r, col]
                if mag > best:
                    best = mag
                    piv = r
            if best == 0.0:
                raise Error("EigenFactor.reconstruct: eigenvector matrix is singular")
            if piv != col:
                for j in range(n):
                    var t = are[col, j]
                    are[col, j] = are[piv, j]
                    are[piv, j] = t
                    t = aim[col, j]
                    aim[col, j] = aim[piv, j]
                    aim[piv, j] = t
                    t = bre[col, j]
                    bre[col, j] = bre[piv, j]
                    bre[piv, j] = t
                    t = bim[col, j]
                    bim[col, j] = bim[piv, j]
                    bim[piv, j] = t
            var pr = are[col, col]
            var pi = aim[col, col]
            for r in range(col + 1, n):
                # f = A[r, col] / A[col, col]
                var fr = (are[r, col] * pr + aim[r, col] * pi) / best
                var fi = (aim[r, col] * pr - are[r, col] * pi) / best
                for j in range(col, n):
                    are[r, j] -= fr * are[col, j] - fi * aim[col, j]
                    aim[r, j] -= fr * aim[col, j] + fi * are[col, j]
                for j in range(n):
                    bre[r, j] -= fr * bre[col, j] - fi * bim[col, j]
                    bim[r, j] -= fr * bim[col, j] + fi * bre[col, j]
        for col in range(n - 1, -1, -1):
            var pr = are[col, col]
            var pi = aim[col, col]
            var mag = pr * pr + pi * pi
            for j in range(n):
                var sr = bre[col, j]
                var si = bim[col, j]
                for k in range(col + 1, n):
                    sr -= are[col, k] * bre[k, j] - aim[col, k] * bim[k, j]
                    si -= are[col, k] * bim[k, j] + aim[col, k] * bre[k, j]
                bre[col, j] = (sr * pr + si * pi) / mag
                bim[col, j] = (si * pr - sr * pi) / mag
        # B now holds X^T; transpose back.
        return (bre.transpose(), bim.transpose())


struct SVDFactor:
    """Singular value decomposition A = U*diag(S)*Vt (descending S)."""

    var u_data: Matrix
    var s_data: List[Float64]
    var vt_data: Matrix
    var m: Int
    var n: Int
    var full_matrices: Bool
    var has_vectors: Bool
    var info: Int

    def __init__(
        out self,
        var u_data: Matrix,
        var s_data: List[Float64],
        var vt_data: Matrix,
        m: Int,
        n: Int,
        full_matrices: Bool,
        has_vectors: Bool,
        info: Int,
    ):
        self.u_data = u_data^
        self.s_data = s_data^
        self.vt_data = vt_data^
        self.m = m
        self.n = n
        self.full_matrices = full_matrices
        self.has_vectors = has_vectors
        self.info = info

    def success(self) -> Bool:
        return self.info == 0

    def full(self) -> Bool:
        return self.full_matrices

    def s(self) -> List[Float64]:
        return _copy_list(self.s_data)

    def u(self) raises -> Matrix:
        if not self.has_vectors:
            raise Error("SVDFactor: singular vectors were not computed")
        return self.u_data.copy()

    def vt(self) raises -> Matrix:
        if not self.has_vectors:
            raise Error("SVDFactor: singular vectors were not computed")
        return self.vt_data.copy()

    def v(self) raises -> Matrix:
        return self.vt().transpose()

    def reconstruct(self) raises -> Matrix:
        var u = self.u()
        var vt = self.vt()
        var k = len(self.s_data)
        var us = Matrix(self.m, k)
        var vk = Matrix(k, self.n)
        for i in range(self.m):
            for j in range(k):
                us[i, j] = u[i, j] * self.s_data[j]
        for i in range(k):
            for j in range(self.n):
                vk[i, j] = vt[i, j]
        var ws = Workspace(1)
        return ws.gemm(us, vk)


def load() raises:
    """Ensure libjabr is linked and its ABI version is compatible."""
    var v = external_call["jabr_version", c_int]()
    if v != 4:
        raise Error("libjabr ABI version ", v, "; expected 4")


def jabr_version() raises -> Int:
    return Int(external_call["jabr_version", c_int]())


def jabr_has_type(tag: StringLiteral) raises -> Bool:
    return external_call["jabr_has_type", c_int](tag.as_c_string_span()) != 0


def jabr_scalar_size(tag: StringLiteral) raises -> Int:
    return Int(external_call["jabr_scalar_size", c_size_t](tag.as_c_string_span()))


def jabr_scalar_align(tag: StringLiteral) raises -> Int:
    return Int(external_call["jabr_scalar_align", c_size_t](tag.as_c_string_span()))
