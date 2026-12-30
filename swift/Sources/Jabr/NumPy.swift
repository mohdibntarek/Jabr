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
        let f: LUFactor
        do {
            f = try ws.lu(a)
        } catch let e as JabrError where e.isSingular {
            return (0.0, -Double.infinity)
        } catch {
            throw error
        }
        var sign = 1.0
        var logabs = 0.0
        let factors = f.factors()
        for i in 0..<a.rows {
            let d = factors[i, i]
            let ad = abs(d)
            if ad == 0.0 {
                return (0.0, -Double.infinity)
            }
            logabs += log(ad)
            if d < 0.0 { sign = -sign }
        }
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
