import Foundation

/// NumPy-style static API for double-precision matrices.
public enum NumPy {
    public static func zeros(_ rows: Int, _ cols: Int) -> Matrix {
        Matrix.zeros(rows, cols)
    }

    public static func ones(_ rows: Int, _ cols: Int) -> Matrix {
        Matrix.ones(rows, cols)
    }

    public static func eye(_ n: Int) -> Matrix {
        Matrix.eye(n)
    }

    public static func array(_ values: [[Double]]) -> Matrix {
        Matrix.array(values)
    }

    public static func array(flat: [Double], rows: Int, cols: Int) -> Matrix {
        Matrix(flat: flat, rows: rows, cols: cols)
    }

    public static func matmul(_ a: Matrix, _ b: Matrix) throws -> Matrix {
        let ws = try Workspace(maxThreads: 1)
        return try ws.mul(a, b)
    }

    public static func matmul(_ a: Matrix, _ x: [Double]) throws -> [Double] {
        let ws = try Workspace(maxThreads: 1)
        var y = [Double](repeating: 0.0, count: a.rows)
        try ws.gemv(a, x, &y)
        return y
    }

    public static func dot(_ a: Matrix, _ b: Matrix) throws -> Matrix {
        try matmul(a, b)
    }

    public static func dot(_ x: [Double], _ y: [Double]) throws -> Double {
        let ws = try Workspace(maxThreads: 1)
        return try ws.dot(x, y)
    }

    public static func vdot(_ x: [Double], _ y: [Double]) throws -> Double {
        let ws = try Workspace(maxThreads: 1)
        return try ws.dotc(x, y)
    }

    public static func outer(_ x: [Double], _ y: [Double]) -> Matrix {
        var out = Matrix(rows: x.count, cols: y.count)
        for i in 0..<x.count {
            for j in 0..<y.count {
                out[i, j] = x[i] * y[j]
            }
        }
        return out
    }

    public static func norm(_ x: [Double]) throws -> Double {
        let ws = try Workspace(maxThreads: 1)
        return try ws.nrm2(x)
    }

    public static func norm(_ a: Matrix) throws -> Double {
        let ws = try Workspace(maxThreads: 1)
        return try ws.nrm2(a.data)
    }

    public static func trace(_ a: Matrix) throws -> Double {
        guard a.rows == a.cols else {
            throw JabrError(message: "Trace: matrix must be square", status: 2)
        }
        var sum = 0.0
        for i in 0..<a.rows {
            sum += a[i, i]
        }
        return sum
    }

    public static func solve(_ a: Matrix, _ b: Matrix) throws -> Matrix {
        let ws = try Workspace(maxThreads: 1)
        return try ws.solve(a, b)
    }

    public static func solve(_ a: Matrix, _ b: [Double]) throws -> [Double] {
        let ws = try Workspace(maxThreads: 1)
        return try ws.solve(a, b)
    }

    public static func inv(_ a: Matrix) throws -> Matrix {
        let ws = try Workspace(maxThreads: 1)
        return try ws.inv(a)
    }

    public static func det(_ a: Matrix) throws -> Double {
        let ws = try Workspace(maxThreads: 1)
        return try ws.det(a)
    }

    public static func slogdet(_ a: Matrix) throws -> (sign: Double, logabsdet: Double) {
        guard a.rows == a.cols else {
            throw JabrError(message: "slogdet: matrix must be square", status: 2)
        }
        let ws = try Workspace(maxThreads: 1)
        // No singularity check: the LU runs past a zero pivot, so every pivot
        // is inspected and a NaN pivot wins over a zero one (as in Julia).
        let f = try ws.lu(a, check: false)
        var sign = 1.0
        var logabs = 0.0
        var zero = false
        let factors = f.factors()
        for i in 0..<a.rows {
            let d = factors[i, i]
            // A NaN pivot (NaN input) has an undefined sign and log-determinant.
            if d.isNaN { return (Double.nan, Double.nan) }
            let ad = abs(d)
            if ad == 0.0 {
                zero = true
                continue
            }
            logabs += log(ad)
            if d < 0.0 { sign = -sign }
        }
        // A zero pivot with an infinite one is NaN too (-Inf + Inf, as in Julia).
        if zero && logabs == Double.infinity { return (Double.nan, Double.nan) }
        if zero { return (0.0, -Double.infinity) }
        let p = f.P()
        var parity = 0
        for i in 0..<p.count {
            for j in (i + 1)..<p.count where p[i] > p[j] {
                parity ^= 1
            }
        }
        if parity != 0 { sign = -sign }
        return (sign, logabs)
    }

    public static func cholesky(_ a: Matrix, lower: Bool = true) throws -> Matrix {
        let ws = try Workspace(maxThreads: 1)
        let factor = try ws.cholesky(a)
        return lower ? factor.L() : factor.U()
    }

    public static func qr(_ a: Matrix) throws -> (q: Matrix, r: Matrix) {
        let ws = try Workspace(maxThreads: 1)
        let factor = try ws.qr(a)
        return (factor.Q(), factor.R())
    }

    public static func qrPivoted(_ a: Matrix) throws -> (q: Matrix, r: Matrix, p: [Int]) {
        let ws = try Workspace(maxThreads: 1)
        let factor = try ws.qr(a, pivot: true)
        return (factor.Q(), factor.R(), factor.P())
    }

    public static func lu(_ a: Matrix) throws -> (p: Matrix, l: Matrix, u: Matrix) {
        let ws = try Workspace(maxThreads: 1)
        let factor = try ws.lu(a)
        let perm = factor.P()
        var p = Matrix(rows: a.rows, cols: a.rows)
        for i in 0..<perm.count {
            p[perm[i], i] = 1.0
        }
        return (p, factor.L(), factor.U())
    }

    public static func lq(_ a: Matrix) throws -> (l: Matrix, q: Matrix) {
        let ws = try Workspace(maxThreads: 1)
        let factor = try ws.lq(a)
        return (factor.L(), factor.Q())
    }

    public static func ldlt(_ a: Matrix) throws -> LDLTFactor {
        let ws = try Workspace(maxThreads: 1)
        return try ws.ldlt(a)
    }

    /// Complex eigenpairs (numpy.linalg.eig), with complex values and vectors
    /// split into real and imaginary parts.
    public static func eig(_ a: Matrix) throws -> EigenFactor {
        let ws = try Workspace(maxThreads: 1)
        return try ws.eigen(a)
    }

    /// Complex eigenvalues as (re, im) arrays (numpy.linalg.eigvals).
    public static func eigvals(_ a: Matrix) throws -> (re: [Double], im: [Double]) {
        let ws = try Workspace(maxThreads: 1)
        return try ws.eigvals(a)
    }

    /// Symmetric eigenpairs with real ascending w; reads the lower triangle by
    /// default (numpy.linalg.eigh, UPLO="L").
    public static func eigh(_ a: Matrix, lower: Bool = true) throws -> (w: [Double], v: Matrix) {
        let ws = try Workspace(maxThreads: 1)
        let f = try ws.eigenSym(a, lower: lower)
        return try (f.values(), f.vectors())
    }

    /// Real ascending eigenvalues (numpy.linalg.eigvalsh, UPLO="L").
    public static func eigvalsh(_ a: Matrix, lower: Bool = true) throws -> [Double] {
        let ws = try Workspace(maxThreads: 1)
        return try ws.eigvalsSym(a, lower: lower)
    }

    /// SVD factors with descending s; square u and vh unless
    /// `fullMatrices` is false (numpy.linalg.svd).
    public static func svd(_ a: Matrix, fullMatrices: Bool = true) throws
        -> (u: Matrix, s: [Double], vh: Matrix)
    {
        let ws = try Workspace(maxThreads: 1)
        let f = try ws.svd(a, full: fullMatrices)
        return try (f.U(), f.S(), f.Vt())
    }

    /// Singular values in descending order (numpy.linalg.svdvals).
    public static func svdvals(_ a: Matrix) throws -> [Double] {
        let ws = try Workspace(maxThreads: 1)
        return try ws.svdvals(a)
    }

    /// 2-norm condition number s[0]/s[k-1]; +infinity when s[k-1] is exactly zero
    /// (numpy.linalg.cond).
    public static func cond(_ a: Matrix) throws -> Double {
        let s = try svdvals(a)
        guard let smax = s.first, let smin = s.last else {
            throw JabrError(message: "cond: empty matrix")
        }
        return smin == 0 ? Double.infinity : smax / smin
    }

    /// Number of singular values above `tol`; a negative tol selects
    /// s[0]*max(m, n)*eps (numpy.linalg.matrix_rank).
    public static func matrixRank(_ a: Matrix, tol: Double = -1) throws -> Int {
        guard !tol.isNaN else { throw JabrError(message: "matrixRank: tol is NaN", status: 4) }
        let s = try svdvals(a)
        guard let smax = s.first else { return 0 }
        let t = tol < 0 ? smax * Double(max(a.rows, a.cols)) * Double.ulpOfOne : tol
        return s.filter { $0 > t }.count
    }

    /// Moore-Penrose pseudo-inverse via the thin SVD; singular values at or
    /// below rcond*s[0] are dropped, and a negative rcond selects NumPy's
    /// default 1e-15 (numpy.linalg.pinv).
    public static func pinv(_ a: Matrix, rcond: Double = -1) throws -> Matrix {
        guard !rcond.isNaN else { throw JabrError(message: "pinv: rcond is NaN", status: 4) }
        let ws = try Workspace(maxThreads: 1)
        let f = try ws.svd(a, full: false)
        let s = f.S()
        let rc = rcond < 0 ? 1e-15 : rcond
        let cutoff = (s.first ?? 0) * rc
        var v = try f.V()
        for j in 0..<s.count {
            let scale = s[j] > cutoff ? 1.0 / s[j] : 0.0
            for i in 0..<v.rows {
                v[i, j] *= scale
            }
        }
        return try ws.mul(v, try f.U().transpose)
    }

    public static func solveTriangular(_ a: Matrix, _ b: Matrix,
                                       lower: Bool = false) throws -> Matrix {
        let ws = try Workspace(maxThreads: 1)
        return try ws.solveTriangular(a, b, lower: lower)
    }

    public static func solveTriangular(_ a: Matrix, _ b: [Double],
                                       lower: Bool = false) throws -> [Double] {
        let ws = try Workspace(maxThreads: 1)
        return try ws.solveTriangular(a, b, lower: lower)
    }
}
