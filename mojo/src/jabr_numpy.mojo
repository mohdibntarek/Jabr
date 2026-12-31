"""NumPy-style API for Jabr's Mojo bindings."""

from std.math import inf, log

from jabr import (
    Matrix,
    Workspace,
    EigenFactor,
    LDLTFactor,
    _zeros,
    array as _array,
    eye as _eye,
    from_flat as _from_flat,
    ones as _ones,
    zeros as _zeros_matrix,
)


def zeros(rows: Int, cols: Int) raises -> Matrix:
    return _zeros_matrix(rows, cols)


def ones(rows: Int, cols: Int) raises -> Matrix:
    return _ones(rows, cols)


def eye(n: Int) raises -> Matrix:
    return _eye(n)


def array(rows: List[List[Float64]]) raises -> Matrix:
    return _array(rows)


def array_flat(values: List[Float64], rows: Int, cols: Int) raises -> Matrix:
    return _from_flat(values, rows, cols)


def matmul(a: Matrix, b: Matrix) raises -> Matrix:
    var ws = Workspace(1)
    return ws.gemm(a, b)


def matmul_vec(a: Matrix, x: List[Float64]) raises -> List[Float64]:
    var ws = Workspace(1)
    return ws.gemv(a, x)


def dot_mat(a: Matrix, b: Matrix) raises -> Matrix:
    return matmul(a, b)


def dot(x: List[Float64], y: List[Float64]) raises -> Float64:
    var ws = Workspace(1)
    return ws.dot(x, y)


def vdot(x: List[Float64], y: List[Float64]) raises -> Float64:
    var ws = Workspace(1)
    return ws.dotc(x, y)


def outer(x: List[Float64], y: List[Float64]) raises -> Matrix:
    var out = Matrix(len(x), len(y))
    for i in range(len(x)):
        for j in range(len(y)):
            out[i, j] = x[i] * y[j]
    return out^


def norm(x: List[Float64]) raises -> Float64:
    var ws = Workspace(1)
    return ws.nrm2(x)


def norm_mat(a: Matrix) raises -> Float64:
    var ws = Workspace(1)
    return ws.nrm2(a.data)


def trace(a: Matrix) raises -> Float64:
    if a.rows != a.cols:
        raise Error("trace: matrix must be square")
    var s = 0.0
    for i in range(a.rows):
        s += a[i, i]
    return s


def solve(a: Matrix, b: Matrix) raises -> Matrix:
    var ws = Workspace(1)
    return ws.solve(a, b)


def solve_vec(a: Matrix, b: List[Float64]) raises -> List[Float64]:
    var ws = Workspace(1)
    return ws.solve_vec(a, b)


def inv(a: Matrix) raises -> Matrix:
    var ws = Workspace(1)
    return ws.inv(a)


def det(a: Matrix) raises -> Float64:
    var ws = Workspace(1)
    return ws.det(a)


def slogdet(a: Matrix) raises -> Tuple[Float64, Float64]:
    if a.rows != a.cols:
        raise Error("slogdet: matrix must be square")
    var ws = Workspace(1)
    # A singular matrix has sign 0 and log|det| = -inf rather than an error.
    var factor = ws.lu(a, check=False)
    var sign = 1.0
    var logabs = 0.0
    var zero = False
    for i in range(a.rows):
        var d = factor.data[i, i]
        # A NaN pivot (NaN input) has an undefined sign and log-determinant,
        # even when another pivot is zero (as in Julia).
        if d != d:
            return (d, d)
        if d == 0.0:
            zero = True
            continue
        var ad = d if d >= 0.0 else -d
        logabs += log(ad)
        if d < 0.0:
            sign = -sign
    if zero:
        # A zero pivot with an infinite one is NaN too (-Inf + Inf, as in Julia).
        if logabs > 0.0 and logabs * 0.0 != 0.0:  # logabs is +inf
            var nan = logabs - logabs
            return (nan, nan)
        return (0.0, log(Float64(0.0)))  # -inf
    var parity = 0
    for i in range(a.rows):
        for j in range(i + 1, a.rows):
            if factor.permutation[i] > factor.permutation[j]:
                parity = 1 - parity
    if parity != 0:
        sign = -sign
    return (sign, logabs)


def cholesky(a: Matrix, lower: Bool = True) raises -> Matrix:
    var ws = Workspace(1)
    var factor = ws.cholesky(a)
    if lower:
        return factor.l()
    return factor.u()


def qr(a: Matrix) raises -> Tuple[Matrix, Matrix]:
    var ws = Workspace(1)
    var factor = ws.qr(a, False)
    return (factor.q()^, factor.r()^)


def qr_pivoted(a: Matrix) raises -> Tuple[Matrix, Matrix, List[Int]]:
    var ws = Workspace(1)
    var factor = ws.qr(a, True)
    return (factor.q()^, factor.r()^, factor.p()^)


def lu(a: Matrix) raises -> Tuple[Matrix, Matrix, Matrix]:
    var ws = Workspace(1)
    var factor = ws.lu(a)
    var perm = factor.p()
    var p = Matrix(a.rows, a.rows)
    for i in range(a.rows):
        p[perm[i], i] = 1.0
    return (p^, factor.l()^, factor.u()^)


def lq(a: Matrix) raises -> Tuple[Matrix, Matrix]:
    var ws = Workspace(1)
    var factor = ws.lq(a)
    return (factor.l()^, factor.q()^)


def ldlt(a: Matrix) raises -> LDLTFactor:
    var ws = Workspace(1)
    return ws.ldlt(a, False)


def solve_triangular(a: Matrix, b: Matrix, lower: Bool = False) raises -> Matrix:
    var ws = Workspace(1)
    return ws.solve_triangular(a, b, lower)


def solve_triangular_vec(
    a: Matrix, b: List[Float64], lower: Bool = False
) raises -> List[Float64]:
    var ws = Workspace(1)
    return ws.solve_triangular_vec(a, b, lower)


def eig(a: Matrix) raises -> EigenFactor:
    """General eigendecomposition with complex results (numpy.linalg.eig)."""
    var ws = Workspace(1)
    return ws.eigen(a)


def eigvals(a: Matrix) raises -> Tuple[List[Float64], List[Float64]]:
    """Complex eigenvalues as (re, im) lists (numpy.linalg.eigvals)."""
    var ws = Workspace(1)
    return ws.eigvals(a)


def eigh(a: Matrix, lower: Bool = True) raises -> Tuple[List[Float64], Matrix]:
    """Symmetric eigenpairs (w, v) with real ascending w; reads the lower
    triangle by default (numpy.linalg.eigh, UPLO="L")."""
    var ws = Workspace(1)
    var f = ws.eigen_sym(a, lower)
    return (f.values(), f.vectors())


def eigvalsh(a: Matrix, lower: Bool = True) raises -> List[Float64]:
    """Real ascending eigenvalues (numpy.linalg.eigvalsh, UPLO="L")."""
    var ws = Workspace(1)
    return ws.eigvals_sym(a, lower)


def svd(a: Matrix, full_matrices: Bool = True) raises -> Tuple[Matrix, List[Float64], Matrix]:
    """SVD factors (u, s, vh) with descending s; square u and vh unless
    `full_matrices` is False (numpy.linalg.svd)."""
    var ws = Workspace(1)
    var f = ws.svd(a, full_matrices)
    return (f.u(), f.s(), f.vt())


def svdvals(a: Matrix) raises -> List[Float64]:
    """Singular values in descending order (numpy.linalg.svdvals)."""
    var ws = Workspace(1)
    return ws.svdvals(a)


def cond(a: Matrix) raises -> Float64:
    """2-norm condition number s[0]/s[k-1]; +inf when s[k-1] is exactly zero (numpy.linalg.cond)."""
    var s = svdvals(a)
    if len(s) == 0:
        raise Error("cond: empty matrix")
    var smin = s[len(s) - 1]
    if smin == 0.0:
        return inf[DType.float64]()
    return s[0] / smin


def _eps_f64() -> Float64:
    return 2.220446049250313e-16


def matrix_rank(a: Matrix, tol: Float64 = -1.0) raises -> Int:
    """Number of singular values above `tol`; a negative tol selects
    s[0]*max(m, n)*eps (numpy.linalg.matrix_rank). A NaN tol raises."""
    if tol != tol:
        raise Error("matrix_rank: tol is NaN")
    var s = svdvals(a)
    if len(s) == 0:
        return 0
    var mn = a.rows if a.rows > a.cols else a.cols
    var t = tol if tol >= 0.0 else s[0] * Float64(mn) * _eps_f64()
    var r = 0
    for v in s:
        if v > t:
            r += 1
    return r


def pinv(a: Matrix, rcond: Float64 = -1.0) raises -> Matrix:
    """Moore-Penrose pseudo-inverse via the thin SVD; singular values at or
    below rcond*s[0] are dropped, and a negative rcond selects NumPy's default
    1e-15 (numpy.linalg.pinv). A NaN rcond raises."""
    if rcond != rcond:
        raise Error("pinv: rcond is NaN")
    var ws = Workspace(1)
    var f = ws.svd(a, False)
    var s = f.s()
    var rc = rcond if rcond >= 0.0 else 1.0e-15
    var cutoff = (s[0] if len(s) > 0 else 0.0) * rc
    var v = f.v()
    for j in range(len(s)):
        var scale = 1.0 / s[j] if s[j] > cutoff else 0.0
        for i in range(v.rows):
            v[i, j] = v[i, j] * scale
    return ws.gemm(v, f.u().transpose())
