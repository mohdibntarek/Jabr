"""NumPy-style API for Jabr's Mojo bindings."""

from std.math import log

from jabr import (
    Matrix,
    Workspace,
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
    var factor = ws.lu(a)
    var sign = 1.0
    var logabs = 0.0
    for i in range(a.rows):
        var d = factor.data[i, i]
        if d == 0.0:
            return (0.0, -1.0e308)
        var ad = d if d >= 0.0 else -d
        logabs += log(ad)
        if d < 0.0:
            sign = -sign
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
