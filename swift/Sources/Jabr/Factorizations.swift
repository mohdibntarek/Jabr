import Foundation

/// Cholesky factorization A = L*L^T.
public struct CholeskyFactor {
    internal let ws: Workspace
    internal let data: Matrix
    public let n: Int
    public let info: Int

    internal init(workspace: Workspace, data: Matrix, n: Int, info: Int) {
        self.ws = workspace
        self.data = data
        self.n = n
        self.info = info
    }

    public var success: Bool { info == 0 }

    public func factors() -> Matrix { data.clone() }

    public func L() -> Matrix {
        var out = Matrix(rows: n, cols: n)
        for i in 0..<n {
            for j in 0...i {
                out[i, j] = data[i, j]
            }
        }
        return out
    }

    public func U() -> Matrix { L().transpose }

    private func solveWork(_ work: inout Matrix) throws {
        try ws.trsm(data, &work, alpha: 1.0, upper: false, opA: .N,
                    unit: false, sideLeft: true, threads: 1)
        try ws.trsm(data, &work, alpha: 1.0, upper: false, opA: .T,
                    unit: false, sideLeft: true, threads: 1)
    }

    public func solve(_ b: Matrix) throws -> Matrix {
        guard b.rows == n else {
            throw JabrError(message: "Cholesky.Solve: wrong RHS rows", status: 2)
        }
        var work = b.clone()
        try solveWork(&work)
        return work
    }

    public func solve(_ b: [Double]) throws -> [Double] {
        guard b.count == n else {
            throw JabrError(message: "Cholesky.Solve: wrong RHS length", status: 2)
        }
        var work = Matrix(rows: n, cols: 1)
        for i in 0..<n {
            work[i, 0] = b[i]
        }
        try solveWork(&work)
        return (0..<n).map { work[$0, 0] }
    }

    public func reconstruct() throws -> Matrix {
        let l = L()
        return try ws.mul(l, l.transpose)
    }

    public func det() -> Double {
        var d = 1.0
        for i in 0..<n {
            d *= data[i, i]
        }
        return d * d
    }
}

/// LU factorization with partial pivoting: A[p,:] = L*U.
public struct LUFactor {
    internal let ws: Workspace
    internal let data: Matrix
    internal let pivots: [Int]
    internal let permutation: [Int]
    public let m: Int
    public let n: Int
    public let info: Int

    internal init(workspace: Workspace, data: Matrix, pivots: [Int],
                  permutation: [Int], m: Int, n: Int, info: Int) {
        self.ws = workspace
        self.data = data
        self.pivots = pivots
        self.permutation = permutation
        self.m = m
        self.n = n
        self.info = info
    }

    public var success: Bool { info == 0 }

    public func factors() -> Matrix { data.clone() }
    public func P() -> [Int] { permutation }
    public func IPiv() -> [Int] { pivots }

    public func L() -> Matrix {
        let k = min(m, n)
        var out = Matrix(rows: m, cols: k)
        for i in 0..<m {
            for j in 0..<k {
                if i == j {
                    out[i, j] = 1.0
                } else if i > j {
                    out[i, j] = data[i, j]
                }
            }
        }
        return out
    }

    public func U() -> Matrix {
        let k = min(m, n)
        var out = Matrix(rows: k, cols: n)
        for i in 0..<k {
            for j in i..<n {
                out[i, j] = data[i, j]
            }
        }
        return out
    }

    private func solveWork(_ work: inout Matrix) throws {
        guard m == n else {
            throw JabrError(message: "LU.Solve: factor must be square", status: 2)
        }
        let n = self.n
        for i in 0..<n {
            let q = pivots[i]
            if q != i {
                for j in 0..<work.cols {
                    let tmp = work[i, j]
                    work[i, j] = work[q, j]
                    work[q, j] = tmp
                }
            }
        }
        try ws.trsm(data, &work, alpha: 1.0, upper: false, opA: .N,
                    unit: true, sideLeft: true, threads: 1)
        try ws.trsm(data, &work, alpha: 1.0, upper: true, opA: .N,
                    unit: false, sideLeft: true, threads: 1)
    }

    public func solve(_ b: Matrix) throws -> Matrix {
        guard m == n else {
            throw JabrError(message: "LU.Solve: factor must be square", status: 2)
        }
        guard b.rows == n else {
            throw JabrError(message: "LU.Solve: wrong RHS rows", status: 2)
        }
        var work = b.clone()
        try solveWork(&work)
        return work
    }

    public func solve(_ b: [Double]) throws -> [Double] {
        guard m == n else {
            throw JabrError(message: "LU.Solve: factor must be square", status: 2)
        }
        guard b.count == n else {
            throw JabrError(message: "LU.Solve: wrong RHS length", status: 2)
        }
        var work = Matrix(rows: n, cols: 1)
        for i in 0..<n {
            work[i, 0] = b[i]
        }
        try solveWork(&work)
        return (0..<n).map { work[$0, 0] }
    }

    public func reconstruct() throws -> Matrix {
        let lu = try ws.mul(L(), U())
        var out = Matrix(rows: m, cols: n)
        for i in 0..<m {
            for j in 0..<n {
                out[permutation[i], j] = lu[i, j]
            }
        }
        return out
    }

    public func det() throws -> Double {
        guard m == n else {
            throw JabrError(message: "LU.Det: factor must be square", status: 2)
        }
        var d = 1.0
        for i in 0..<n {
            d *= data[i, i]
        }
        var parity = 0
        for i in 0..<permutation.count {
            for j in (i + 1)..<permutation.count where permutation[i] > permutation[j] {
                parity ^= 1
            }
        }
        return parity != 0 ? -d : d
    }
}

/// Householder QR factorization A[:,p] = Q*R.
public struct QRFactor {
    internal let ws: Workspace
    internal let data: Matrix
    internal let tauValues: [Double]
    internal let pivots: [Int]
    public let m: Int
    public let n: Int
    internal let pivotedFlag: Bool
    public let info: Int

    internal init(workspace: Workspace, data: Matrix, tau: [Double],
                  pivots: [Int], m: Int, n: Int, pivoted: Bool, info: Int) {
        self.ws = workspace
        self.data = data
        self.tauValues = tau
        self.pivots = pivots
        self.m = m
        self.n = n
        self.pivotedFlag = pivoted
        self.info = info
    }

    public var success: Bool { info == 0 }
    public func pivoted() -> Bool { pivotedFlag }
    public func factors() -> Matrix { data.clone() }
    public func tau() -> [Double] { tauValues }
    public func P() -> [Int] { pivots }

    public func R() -> Matrix {
        let k = min(m, n)
        var out = Matrix(rows: k, cols: n)
        for i in 0..<k {
            for j in i..<n {
                out[i, j] = data[i, j]
            }
        }
        return out
    }

    internal static func applyReflector(_ y: inout Matrix, idx: Int,
                                       data: Matrix, tau: [Double]) {
        let t = tau[idx]
        if t == 0.0 { return }
        let nr = y.rows - idx
        if nr <= 0 { return }
        var v = [Double](repeating: 0.0, count: nr)
        v[0] = 1.0
        if nr > 1 {
            for i in 1..<nr {
                v[i] = data[idx + i, idx]
            }
        }
        var w = [Double](repeating: 0.0, count: y.cols)
        for j in 0..<y.cols {
            var sum = 0.0
            for i in 0..<nr {
                sum += v[i] * y[idx + i, j]
            }
            w[j] = t * sum
        }
        for i in 0..<nr {
            for j in 0..<y.cols {
                y[idx + i, j] -= v[i] * w[j]
            }
        }
    }

    private func qCols(_ cols: Int) -> Matrix {
        var q = Matrix(rows: m, cols: cols)
        for i in 0..<min(cols, m) {
            q[i, i] = 1.0
        }
        let k = min(m, n)
        if k > 0 {
            for idx in stride(from: k - 1, through: 0, by: -1) {
                QRFactor.applyReflector(&q, idx: idx, data: data, tau: tauValues)
            }
        }
        return q
    }

    public func Q() -> Matrix { qCols(min(m, n)) }
    public func QFull() -> Matrix { qCols(m) }

    private func solveWork(_ work: inout Matrix) throws -> Matrix {
        guard m >= n else {
            throw JabrError(message: "QR.Solve: requires rows >= cols", status: 2)
        }
        for idx in 0..<n {
            QRFactor.applyReflector(&work, idx: idx, data: data, tau: tauValues)
        }
        var top = Matrix(rows: n, cols: work.cols)
        for i in 0..<n {
            for j in 0..<work.cols {
                top[i, j] = work[i, j]
            }
        }
        var r = Matrix(rows: n, cols: n)
        for i in 0..<n {
            for j in 0..<n {
                r[i, j] = data[i, j]
            }
        }
        try ws.trsm(r, &top, alpha: 1.0, upper: true, opA: .N,
                    unit: false, sideLeft: true, threads: 1)
        if pivotedFlag {
            var tmp = Matrix(rows: n, cols: work.cols)
            for i in 0..<n {
                let p = pivots[i]
                guard p >= 0 && p < n else {
                    throw JabrError(message: "QR.Solve: invalid permutation")
                }
                for j in 0..<work.cols {
                    tmp[p, j] = top[i, j]
                }
            }
            return tmp
        }
        return top
    }

    public func solve(_ b: Matrix) throws -> Matrix {
        guard b.rows == m else {
            throw JabrError(message: "QR.Solve: wrong RHS rows", status: 2)
        }
        var work = b.clone()
        return try solveWork(&work)
    }

    public func solve(_ b: [Double]) throws -> [Double] {
        guard b.count == m else {
            throw JabrError(message: "QR.Solve: wrong RHS length", status: 2)
        }
        var work = Matrix(rows: m, cols: 1)
        for i in 0..<m {
            work[i, 0] = b[i]
        }
        let out = try solveWork(&work)
        return (0..<n).map { out[$0, 0] }
    }

    public func reconstruct() throws -> Matrix {
        let k = min(m, n)
        let q = qCols(k)
        let r = R()
        let a = try ws.mul(q, r)
        if !pivotedFlag {
            return a
        }
        var out = Matrix(rows: m, cols: n)
        for i in 0..<m {
            for j in 0..<n {
                out[i, pivots[j]] = a[i, j]
            }
        }
        return out
    }

    public func det() throws -> Double {
        guard m == n else {
            throw JabrError(message: "QR.Det: factor must be square", status: 2)
        }
        var d = 1.0
        var neg = false
        for i in 0..<n {
            d *= data[i, i]
            if tauValues[i] != 0.0 {
                neg.toggle()
            }
        }
        if pivotedFlag {
            var parity = 0
            for i in 0..<pivots.count {
                for j in (i + 1)..<pivots.count where pivots[i] > pivots[j] {
                    parity ^= 1
                }
            }
            if parity != 0 { neg.toggle() }
        }
        return neg ? -d : d
    }
}

/// Symmetric LDL^T factorization with optional Bunch-Kaufman pivoting.
public struct LDLTFactor {
    internal let ws: Workspace
    internal let lraw: Matrix
    internal let d: Matrix
    internal let permutation: [Int]
    internal let blockFlags: [Bool]
    public let n: Int
    public let info: Int

    internal init(workspace: Workspace, lraw: Matrix, d: Matrix,
                  permutation: [Int], block2: [Bool], n: Int, info: Int) {
        self.ws = workspace
        self.lraw = lraw
        self.d = d
        self.permutation = permutation
        self.blockFlags = block2
        self.n = n
        self.info = info
    }

    public var success: Bool { info == 0 }
    public var hermitian: Bool { false }

    public func D() -> Matrix { d.clone() }
    public func P() -> [Int] { permutation }
    public func block2() -> [Bool] { blockFlags }

    public func L() -> Matrix {
        var out = Matrix(rows: n, cols: n)
        for i in 0..<n {
            out[i, i] = 1.0
            for j in 0..<i {
                out[i, j] = lraw[i, j]
            }
        }
        return out
    }

    private func isPermuted() -> Bool {
        for i in 0..<n where permutation[i] != i {
            return true
        }
        return false
    }

    private func solveD(_ work: inout Matrix) throws {
        var k = 0
        while k < n {
            if blockFlags[k] {
                let a = d[k, k]
                let c = d[k + 1, k + 1]
                let b = d[k + 1, k]
                if b == 0.0 {
                    if a == 0.0 || c == 0.0 {
                        throw JabrError(message: "LDLT.Solve: singular 2x2 block",
                                        status: 5, info: k + 1)
                    }
                    for j in 0..<work.cols {
                        work[k, j] /= a
                        work[k + 1, j] /= c
                    }
                } else {
                    let pp = a / b
                    let qq = c / b
                    let den = pp * qq - 1.0
                    if den == 0.0 {
                        throw JabrError(message: "LDLT.Solve: singular 2x2 block",
                                        status: 5, info: k + 1)
                    }
                    let t = 1.0 / den
                    for j in 0..<work.cols {
                        let y1 = work[k, j]
                        let y2 = work[k + 1, j]
                        work[k, j] = t * (qq * (y1 / b) - y2 / b)
                        work[k + 1, j] = t * (pp * (y2 / b) - y1 / b)
                    }
                }
                k += 2
            } else {
                let dv = d[k, k]
                if dv == 0.0 {
                    throw JabrError(message: "LDLT.Solve: singular pivot",
                                    status: 5, info: k + 1)
                }
                for j in 0..<work.cols {
                    work[k, j] /= dv
                }
                k += 1
            }
        }
    }

    private func solveWork(_ b: Matrix) throws -> Matrix {
        var work = b.clone()
        let permuted = isPermuted()
        if permuted {
            var pw = Matrix(rows: n, cols: work.cols)
            for i in 0..<n {
                for j in 0..<work.cols {
                    pw[i, j] = work[permutation[i], j]
                }
            }
            work = pw
        }
        try ws.trsm(lraw, &work, alpha: 1.0, upper: false, opA: .N,
                    unit: true, sideLeft: true, threads: 1)
        try solveD(&work)
        try ws.trsm(lraw, &work, alpha: 1.0, upper: false, opA: .T,
                    unit: true, sideLeft: true, threads: 1)
        if permuted {
            var out = Matrix(rows: n, cols: work.cols)
            for i in 0..<n {
                for j in 0..<work.cols {
                    out[permutation[i], j] = work[i, j]
                }
            }
            return out
        }
        return work
    }

    public func solve(_ b: Matrix) throws -> Matrix {
        guard b.rows == n else {
            throw JabrError(message: "LDLT.Solve: wrong RHS rows", status: 2)
        }
        return try solveWork(b)
    }

    public func solve(_ b: [Double]) throws -> [Double] {
        guard b.count == n else {
            throw JabrError(message: "LDLT.Solve: wrong RHS length", status: 2)
        }
        var bm = Matrix(rows: n, cols: 1)
        for i in 0..<n {
            bm[i, 0] = b[i]
        }
        let out = try solveWork(bm)
        return (0..<n).map { out[$0, 0] }
    }

    public func reconstruct() throws -> Matrix {
        let l = L()
        let ld = try ws.mul(l, d)
        let a = try ws.mul(ld, l.transpose)
        var out = Matrix(rows: n, cols: n)
        for i in 0..<n {
            for j in 0..<n {
                out[permutation[i], permutation[j]] = a[i, j]
            }
        }
        return out
    }

    public func det() -> Double {
        var result = 1.0
        var k = 0
        while k < n {
            if blockFlags[k] {
                let a = d[k, k]
                let c = d[k + 1, k + 1]
                let b1 = d[k + 1, k]
                let b2 = d[k, k + 1]
                result *= a * c - b1 * b2
                k += 2
            } else {
                result *= d[k, k]
                k += 1
            }
        }
        return result
    }
}

/// LQ factorization A = L*Q, computed from the QR factorization of A^T.
public struct LQFactor {
    internal let ws: Workspace
    public let m: Int
    public let n: Int
    internal let qr: QRFactor
    public let info: Int

    internal init(workspace: Workspace, m: Int, n: Int, qr: QRFactor) {
        self.ws = workspace
        self.m = m
        self.n = n
        self.qr = qr
        self.info = qr.info
    }

    public var success: Bool { info == 0 }
    public func factors() -> Matrix { qr.factors() }
    public func qrFactor() -> QRFactor { qr }

    public func L() -> Matrix {
        let k = min(m, n)
        let r = qr.R()
        var out = Matrix(rows: m, cols: k)
        for i in 0..<m {
            for j in 0..<k where i >= j {
                out[i, j] = r[j, i]
            }
        }
        return out
    }

    public func Q() -> Matrix {
        let k = min(m, n)
        let qt = qr.QFull()
        var out = Matrix(rows: k, cols: n)
        for i in 0..<k {
            for j in 0..<n {
                out[i, j] = qt[j, i]
            }
        }
        return out
    }

    private func solveImpl(_ b: Matrix) throws -> Matrix {
        guard m <= n else {
            throw JabrError(message: "LQ.Solve: requires rows <= cols", status: 2)
        }
        let k = m
        var work = Matrix(rows: n, cols: b.cols)
        for i in 0..<m {
            for j in 0..<b.cols {
                work[i, j] = b[i, j]
            }
        }
        let r = qr.R()
        var lmat = Matrix(rows: k, cols: k)
        for i in 0..<k {
            for j in 0...i {
                lmat[i, j] = r[j, i]
            }
        }
        var top = Matrix(rows: k, cols: b.cols)
        for i in 0..<k {
            for j in 0..<b.cols {
                top[i, j] = work[i, j]
            }
        }
        try ws.trsm(lmat, &top, alpha: 1.0, upper: false, opA: .N,
                    unit: false, sideLeft: true, threads: 1)
        for i in 0..<k {
            for j in 0..<b.cols {
                work[i, j] = top[i, j]
            }
        }
        if k > 0 {
            for idx in stride(from: k - 1, through: 0, by: -1) {
                QRFactor.applyReflector(&work, idx: idx, data: qr.data, tau: qr.tauValues)
            }
        }
        return work
    }

    public func solve(_ b: Matrix) throws -> Matrix {
        guard b.rows == m else {
            throw JabrError(message: "LQ.Solve: wrong RHS rows", status: 2)
        }
        return try solveImpl(b)
    }

    public func solve(_ b: [Double]) throws -> [Double] {
        guard b.count == m else {
            throw JabrError(message: "LQ.Solve: wrong RHS length", status: 2)
        }
        var bm = Matrix(rows: m, cols: 1)
        for i in 0..<m {
            bm[i, 0] = b[i]
        }
        let out = try solveImpl(bm)
        return (0..<n).map { out[$0, 0] }
    }

    public func reconstruct() throws -> Matrix {
        return try ws.mul(L(), Q())
    }

    public func det() throws -> Double {
        guard m == n else {
            throw JabrError(message: "LQ.Det: factor must be square", status: 2)
        }
        let l = L()
        var d = 1.0
        var neg = false
        for i in 0..<n {
            d *= l[i, i]
            if qr.tauValues[i] != 0.0 {
                neg.toggle()
            }
        }
        return neg ? -d : d
    }
}
