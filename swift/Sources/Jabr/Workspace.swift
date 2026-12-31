import Foundation
import CJabrShim

private func constVec<R>(_ values: [Double], _ body: (UnsafeMutableRawPointer?, Int) throws -> R) rethrows -> R {
    let count = values.count
    return try values.withUnsafeBufferPointer { buf in
        let ptr: UnsafeMutableRawPointer? = buf.baseAddress.map {
            UnsafeMutableRawPointer(mutating: UnsafeRawPointer($0))
        }
        return try body(ptr, count)
    }
}

private func mutVec<R>(_ values: inout [Double], _ body: (UnsafeMutableRawPointer?, Int) throws -> R) rethrows -> R {
    let count = values.count
    return try values.withUnsafeMutableBufferPointer { buf in
        let ptr: UnsafeMutableRawPointer? = buf.baseAddress.map {
            UnsafeMutableRawPointer($0)
        }
        return try body(ptr, count)
    }
}

/// A libjabr workspace for double-precision matrices.
public final class Workspace {
    internal let ptr: OpaquePointer

    public init(maxThreads: Int = max(1, ProcessInfo.processInfo.activeProcessorCount)) throws {
        try Loader.ensureLibrary()
        let n = max(1, maxThreads)
        var out: OpaquePointer? = nil
        let status = jabr_swift_f64_workspace_create(n, &out)
        try Native.check("NewWorkspace", status)
        guard let p = out else {
            throw JabrError(message: "libjabr returned a null workspace")
        }
        self.ptr = p
    }

    deinit {
        jabr_swift_f64_workspace_destroy(ptr)
    }

    public var maxThreads: Int {
        Int(jabr_swift_f64_workspace_max_threads(ptr))
    }

    // MARK: Level 3 BLAS

    public func gemm(_ c: inout Matrix, _ a: Matrix, _ b: Matrix,
                     alpha: Double = 1.0, beta: Double = 0.0,
                     opA: Op = .N, opB: Op = .N, threads: Int = 1) throws {
        try a.withRawData { ap, ar, ac in
            try b.withRawData { bp, br, bc in
                try c.withRawMutableData { cp, cr, cc in
                    var cd = Native.matrixDesc(cp, rows: cr, cols: cc)
                    var ad = Native.matrixDesc(ap, rows: ar, cols: ac)
                    var bd = Native.matrixDesc(bp, rows: br, cols: bc)
                    let st = jabr_swift_f64_gemm(ptr, &cd, &ad, opA.rawValue, &bd,
                                                 opB.rawValue, alpha, beta, threads)
                    try Native.check("gemm", st)
                }
            }
        }
    }

    public func gemmt(_ c: inout Matrix, _ a: Matrix, _ b: Matrix,
                      alpha: Double = 1.0, beta: Double = 0.0, upper: Bool = true,
                      opA: Op = .N, opB: Op = .N, threads: Int = 1) throws {
        try a.withRawData { ap, ar, ac in
            try b.withRawData { bp, br, bc in
                try c.withRawMutableData { cp, cr, cc in
                    var cd = Native.matrixDesc(cp, rows: cr, cols: cc)
                    var ad = Native.matrixDesc(ap, rows: ar, cols: ac)
                    var bd = Native.matrixDesc(bp, rows: br, cols: bc)
                    let st = jabr_swift_f64_gemmt(ptr, &cd, Native.i32(upper), &ad,
                                                  opA.rawValue, &bd, opB.rawValue,
                                                  alpha, beta, threads)
                    try Native.check("gemmt", st)
                }
            }
        }
    }

    public func rankk(_ c: inout Matrix, _ a: Matrix, _ b: Matrix? = nil,
                      alpha: Double = 1.0, beta: Double = 0.0,
                      upper: Bool = true, hermitian: Bool = false,
                      opA: Op = .N, opB: Op = .N, threads: Int = 1) throws {
        try a.withRawData { ap, ar, ac in
            try c.withRawMutableData { cp, cr, cc in
                var cd = Native.matrixDesc(cp, rows: cr, cols: cc)
                var ad = Native.matrixDesc(ap, rows: ar, cols: ac)
                if let b = b {
                    try b.withRawData { bp, br, bc in
                        var bd = Native.matrixDesc(bp, rows: br, cols: bc)
                        let st = jabr_swift_f64_rankk(ptr, &cd, Native.i32(upper),
                                                      Native.i32(hermitian), &ad,
                                                      opA.rawValue, &bd, opB.rawValue,
                                                      alpha, beta, threads)
                        try Native.check("rankk", st)
                    }
                } else {
                    let st = jabr_swift_f64_rankk(ptr, &cd, Native.i32(upper),
                                                  Native.i32(hermitian), &ad,
                                                  opA.rawValue, nil, opB.rawValue,
                                                  alpha, beta, threads)
                    try Native.check("rankk", st)
                }
            }
        }
    }

    public func symm(_ c: inout Matrix, _ a: Matrix, _ b: Matrix,
                     alpha: Double = 1.0, beta: Double = 0.0,
                     upper: Bool = true, hermitian: Bool = false,
                     conjA: Bool = false, opB: Op = .N, sideLeft: Bool = true,
                     threads: Int = 1) throws {
        try a.withRawData { ap, ar, ac in
            try b.withRawData { bp, br, bc in
                try c.withRawMutableData { cp, cr, cc in
                    var cd = Native.matrixDesc(cp, rows: cr, cols: cc)
                    var ad = Native.matrixDesc(ap, rows: ar, cols: ac)
                    var bd = Native.matrixDesc(bp, rows: br, cols: bc)
                    let st = jabr_swift_f64_symm(ptr, &cd, &ad, Native.i32(upper),
                                                 Native.i32(hermitian), Native.i32(conjA),
                                                 &bd, opB.rawValue, alpha, beta,
                                                 Native.i32(sideLeft), threads)
                    try Native.check("symm", st)
                }
            }
        }
    }

    public func trmm(_ a: Matrix, _ x: inout Matrix, alpha: Double = 1.0,
                     upper: Bool = true, opA: Op = .N, unit: Bool = false,
                     sideLeft: Bool = true, threads: Int = 1) throws {
        try a.withRawData { ap, ar, ac in
            try x.withRawMutableData { xp, xr, xc in
                var ad = Native.matrixDesc(ap, rows: ar, cols: ac)
                var xd = Native.matrixDesc(xp, rows: xr, cols: xc)
                let st = jabr_swift_f64_trmm(ptr, &ad, Native.i32(upper),
                                             opA.rawValue, Native.i32(unit), &xd,
                                             alpha, Native.i32(sideLeft), threads)
                try Native.check("trmm", st)
            }
        }
    }

    public func trsm(_ a: Matrix, _ x: inout Matrix, alpha: Double = 1.0,
                     upper: Bool = true, opA: Op = .N, unit: Bool = false,
                     sideLeft: Bool = true, threads: Int = 1) throws {
        try a.withRawData { ap, ar, ac in
            try x.withRawMutableData { xp, xr, xc in
                var ad = Native.matrixDesc(ap, rows: ar, cols: ac)
                var xd = Native.matrixDesc(xp, rows: xr, cols: xc)
                let st = jabr_swift_f64_trsm(ptr, &ad, Native.i32(upper),
                                             opA.rawValue, Native.i32(unit), &xd,
                                             alpha, Native.i32(sideLeft), threads)
                try Native.check("trsm", st)
            }
        }
    }

    // MARK: Level 1 BLAS

    public func dot(_ x: [Double], _ y: [Double]) throws -> Double {
        try constVec(x) { xp, xn in
            try constVec(y) { yp, yn in
                var xd = Native.vectorDesc(xp, len: xn)
                var yd = Native.vectorDesc(yp, len: yn)
                var out = 0.0
                let st = jabr_swift_f64_dot(&xd, &yd, &out)
                try Native.check("dot", st)
                return out
            }
        }
    }

    public func dotc(_ x: [Double], _ y: [Double]) throws -> Double {
        try constVec(x) { xp, xn in
            try constVec(y) { yp, yn in
                var xd = Native.vectorDesc(xp, len: xn)
                var yd = Native.vectorDesc(yp, len: yn)
                var out = 0.0
                let st = jabr_swift_f64_dotc(&xd, &yd, &out)
                try Native.check("dotc", st)
                return out
            }
        }
    }

    public func nrm2(_ x: [Double]) throws -> Double {
        try constVec(x) { xp, xn in
            var xd = Native.vectorDesc(xp, len: xn)
            var out = 0.0
            let st = jabr_swift_f64_nrm2(&xd, &out)
            try Native.check("nrm2", st)
            return out
        }
    }

    public func asum(_ x: [Double]) throws -> Double {
        try constVec(x) { xp, xn in
            var xd = Native.vectorDesc(xp, len: xn)
            var out = 0.0
            let st = jabr_swift_f64_asum(&xd, &out)
            try Native.check("asum", st)
            return out
        }
    }

    public func iamax(_ x: [Double]) throws -> Int {
        try constVec(x) { xp, xn in
            var xd = Native.vectorDesc(xp, len: xn)
            var out = 0
            let st = jabr_swift_f64_iamax(&xd, &out)
            try Native.check("iamax", st)
            return out
        }
    }

    public func axpy(_ alpha: Double, _ x: [Double], _ y: inout [Double]) throws {
        try constVec(x) { xp, xn in
            try mutVec(&y) { yp, yn in
                var xd = Native.vectorDesc(xp, len: xn)
                var yd = Native.vectorDesc(yp, len: yn)
                let st = jabr_swift_f64_axpy(alpha, &xd, &yd)
                try Native.check("axpy", st)
            }
        }
    }

    public func axpby(_ alpha: Double, _ x: [Double], _ beta: Double,
                      _ y: inout [Double]) throws {
        try constVec(x) { xp, xn in
            try mutVec(&y) { yp, yn in
                var xd = Native.vectorDesc(xp, len: xn)
                var yd = Native.vectorDesc(yp, len: yn)
                let st = jabr_swift_f64_axpby(alpha, &xd, beta, &yd)
                try Native.check("axpby", st)
            }
        }
    }

    public func scal(_ alpha: Double, _ x: inout [Double]) throws {
        try mutVec(&x) { xp, xn in
            var xd = Native.vectorDesc(xp, len: xn)
            let st = jabr_swift_f64_scal(alpha, &xd)
            try Native.check("scal", st)
        }
    }

    public func copy(_ x: [Double], _ y: inout [Double]) throws {
        try constVec(x) { xp, xn in
            try mutVec(&y) { yp, yn in
                var xd = Native.vectorDesc(xp, len: xn)
                var yd = Native.vectorDesc(yp, len: yn)
                let st = jabr_swift_f64_copy(&xd, &yd)
                try Native.check("copy", st)
            }
        }
    }

    public func swap(_ x: inout [Double], _ y: inout [Double]) throws {
        try mutVec(&x) { xp, xn in
            try mutVec(&y) { yp, yn in
                var xd = Native.vectorDesc(xp, len: xn)
                var yd = Native.vectorDesc(yp, len: yn)
                let st = jabr_swift_f64_swap(&xd, &yd)
                try Native.check("swap", st)
            }
        }
    }

    public func rot(_ x: inout [Double], _ y: inout [Double],
                    _ c: Double, _ s: Double) throws {
        try mutVec(&x) { xp, xn in
            try mutVec(&y) { yp, yn in
                var xd = Native.vectorDesc(xp, len: xn)
                var yd = Native.vectorDesc(yp, len: yn)
                let st = jabr_swift_f64_rot(&xd, &yd, c, s)
                try Native.check("rot", st)
            }
        }
    }

    public func rotg(_ a: Double, _ b: Double) throws -> (r: Double, c: Double, s: Double) {
        var aa = a
        var c = 0.0
        var s = 0.0
        let st = jabr_swift_f64_rotg(&aa, b, &c, &s)
        try Native.check("rotg", st)
        return (aa, c, s)
    }

    // MARK: Level 2 BLAS

    public func gemv(_ a: Matrix, _ x: [Double], _ y: inout [Double],
                     alpha: Double = 1.0, beta: Double = 0.0,
                     opA: Op = .N) throws {
        try a.withRawData { ap, ar, ac in
            try constVec(x) { xp, xn in
                try mutVec(&y) { yp, yn in
                    var ad = Native.matrixDesc(ap, rows: ar, cols: ac)
                    var xd = Native.vectorDesc(xp, len: xn)
                    var yd = Native.vectorDesc(yp, len: yn)
                    let st = jabr_swift_f64_gemv(&ad, opA.rawValue, &xd, &yd,
                                                 alpha, beta)
                    try Native.check("gemv", st)
                }
            }
        }
    }

    public func symv(_ a: Matrix, _ x: [Double], _ y: inout [Double],
                     alpha: Double = 1.0, beta: Double = 0.0,
                     upper: Bool = true, hermitian: Bool = false,
                     conjA: Bool = false) throws {
        try a.withRawData { ap, ar, ac in
            try constVec(x) { xp, xn in
                try mutVec(&y) { yp, yn in
                    var ad = Native.matrixDesc(ap, rows: ar, cols: ac)
                    var xd = Native.vectorDesc(xp, len: xn)
                    var yd = Native.vectorDesc(yp, len: yn)
                    let st = jabr_swift_f64_symv(&ad, Native.i32(upper),
                                                 Native.i32(hermitian),
                                                 Native.i32(conjA), &xd, &yd,
                                                 alpha, beta)
                    try Native.check("symv", st)
                }
            }
        }
    }

    public func trmv(_ a: Matrix, _ x: inout [Double],
                     upper: Bool = true, opA: Op = .N, unit: Bool = false) throws {
        try a.withRawData { ap, ar, ac in
            try mutVec(&x) { xp, xn in
                var ad = Native.matrixDesc(ap, rows: ar, cols: ac)
                var xd = Native.vectorDesc(xp, len: xn)
                let st = jabr_swift_f64_trmv(&ad, Native.i32(upper),
                                             opA.rawValue, Native.i32(unit), &xd)
                try Native.check("trmv", st)
            }
        }
    }

    public func trsv(_ a: Matrix, _ x: inout [Double],
                     upper: Bool = true, opA: Op = .N, unit: Bool = false) throws {
        try a.withRawData { ap, ar, ac in
            try mutVec(&x) { xp, xn in
                var ad = Native.matrixDesc(ap, rows: ar, cols: ac)
                var xd = Native.vectorDesc(xp, len: xn)
                let st = jabr_swift_f64_trsv(&ad, Native.i32(upper),
                                             opA.rawValue, Native.i32(unit), &xd)
                try Native.check("trsv", st)
            }
        }
    }

    public func ger(_ a: inout Matrix, _ x: [Double], _ y: [Double],
                    alpha: Double = 1.0, conjY: Bool = false) throws {
        try constVec(x) { xp, xn in
            try constVec(y) { yp, yn in
                try a.withRawMutableData { ap, ar, ac in
                    var ad = Native.matrixDesc(ap, rows: ar, cols: ac)
                    var xd = Native.vectorDesc(xp, len: xn)
                    var yd = Native.vectorDesc(yp, len: yn)
                    let st = jabr_swift_f64_ger(&ad, &xd, &yd, alpha,
                                                Native.i32(conjY))
                    try Native.check("ger", st)
                }
            }
        }
    }

    public func syr(_ a: inout Matrix, _ x: [Double], alpha: Double = 1.0,
                    upper: Bool = true, hermitian: Bool = false) throws {
        try constVec(x) { xp, xn in
            try a.withRawMutableData { ap, ar, ac in
                var ad = Native.matrixDesc(ap, rows: ar, cols: ac)
                var xd = Native.vectorDesc(xp, len: xn)
                let st = jabr_swift_f64_syr(&ad, Native.i32(upper),
                                            Native.i32(hermitian), &xd, alpha)
                try Native.check("syr", st)
            }
        }
    }

    public func syr2(_ a: inout Matrix, _ x: [Double], _ y: [Double],
                     alpha: Double = 1.0, upper: Bool = true,
                     hermitian: Bool = false) throws {
        try constVec(x) { xp, xn in
            try constVec(y) { yp, yn in
                try a.withRawMutableData { ap, ar, ac in
                    var ad = Native.matrixDesc(ap, rows: ar, cols: ac)
                    var xd = Native.vectorDesc(xp, len: xn)
                    var yd = Native.vectorDesc(yp, len: yn)
                    let st = jabr_swift_f64_syr2(&ad, Native.i32(upper),
                                                 Native.i32(hermitian), &xd, &yd,
                                                 alpha)
                    try Native.check("syr2", st)
                }
            }
        }
    }

    // MARK: LinearAlgebra-style API

    public func mul(_ a: Matrix, _ b: Matrix) throws -> Matrix {
        guard a.cols == b.rows else {
            throw JabrError(message: "Mul: inner dimensions do not match (\(a.rows)x\(a.cols) * \(b.rows)x\(b.cols))", status: 2)
        }
        var c = Matrix(rows: a.rows, cols: b.cols)
        try gemm(&c, a, b)
        return c
    }

    public func cholesky(_ a: Matrix) throws -> CholeskyFactor {
        guard a.rows == a.cols else {
            throw JabrError(message: "Cholesky: input must be square", status: 2)
        }
        let n = a.rows
        var raw = [Double](repeating: 0.0, count: max(1, n * n))
        var info = 0
        var st: Int32 = 0
        a.withRawData { ap, _, _ in
            raw.withUnsafeMutableBufferPointer { rb in
                var ad = Native.matrixDesc(ap, rows: n, cols: n)
                var ld = Native.matrixDesc(rb.baseAddress.map { UnsafeMutableRawPointer($0) },
                                           rows: n, cols: n, layout: 1)
                st = jabr_swift_f64_cholesky_factor(ptr, &ad, &ld, 1, 1, 1, 1, &info)
            }
        }
        try Native.check("Cholesky", st, info: info)
        return CholeskyFactor(workspace: self,
                              data: Matrix.fromColumnMajor(raw, rows: n, cols: n, ld: n),
                              n: n, info: info)
    }

    /// LU factorization; with `check: false` a singular matrix is not an error.
    public func lu(_ a: Matrix, check: Bool = true) throws -> LUFactor {
        let m = a.rows
        let n = a.cols
        let k = min(m, n)
        var raw = [Double](repeating: 0.0, count: max(1, m * n))
        var piv = [Int](repeating: 0, count: max(1, k))
        var info = 0
        var st: Int32 = 0
        a.withRawData { ap, ar, ac in
            raw.withUnsafeMutableBufferPointer { rb in
                piv.withUnsafeMutableBufferPointer { pb in
                    var ad = Native.matrixDesc(ap, rows: ar, cols: ac)
                    var od = Native.matrixDesc(rb.baseAddress.map { UnsafeMutableRawPointer($0) },
                                               rows: m, cols: n, layout: 1)
                    st = jabr_swift_f64_lu_factor_0b(ptr, &ad, &od, pb.baseAddress!,
                                                     check ? 1 : 0, 1, &info)
                }
            }
        }
        try Native.check("LU", st, info: info)
        var pivots = [Int]()
        pivots.reserveCapacity(k)
        for i in 0..<k {
            let q = piv[i]
            guard q >= 0 && q < m else {
                throw JabrError(message: "LU returned an invalid pivot")
            }
            pivots.append(q)
        }
        var perm = Array(0..<m)
        for i in 0..<k {
            perm.swapAt(i, pivots[i])
        }
        return LUFactor(workspace: self,
                        data: Matrix.fromColumnMajor(raw, rows: m, cols: n, ld: m),
                        pivots: pivots, permutation: perm, m: m, n: n, info: info)
    }

    public func qr(_ a: Matrix, pivot: Bool = false) throws -> QRFactor {
        let m = a.rows
        let n = a.cols
        let k = min(m, n)
        var raw = [Double](repeating: 0.0, count: max(1, m * n))
        var tau = [Double](repeating: 0.0, count: max(1, k))
        var piv = [Int](repeating: 0, count: max(1, n))
        var info = 0
        var st: Int32 = 0
        a.withRawData { ap, ar, ac in
            raw.withUnsafeMutableBufferPointer { rb in
                tau.withUnsafeMutableBufferPointer { tb in
                    piv.withUnsafeMutableBufferPointer { pb in
                        var ad = Native.matrixDesc(ap, rows: ar, cols: ac)
                        var od = Native.matrixDesc(rb.baseAddress.map { UnsafeMutableRawPointer($0) },
                                                   rows: m, cols: n, layout: 1)
                        st = jabr_swift_f64_qr_factor_0b(ptr, &ad, &od,
                                                         tb.baseAddress!, pb.baseAddress!,
                                                         Native.i32(pivot), 1, &info)
                    }
                }
            }
        }
        try Native.check("QR", st, info: info)
        let tauValues = Array(tau.prefix(k))
        let pivValues = Array(piv.prefix(n))
        return QRFactor(workspace: self,
                        data: Matrix.fromColumnMajor(raw, rows: m, cols: n, ld: m),
                        tau: tauValues, pivots: pivValues, m: m, n: n,
                        pivoted: pivot, info: info)
    }

    public func ldlt(_ a: Matrix, unpivoted: Bool = false) throws -> LDLTFactor {
        guard a.rows == a.cols else {
            throw JabrError(message: "LDLT: input must be square", status: 2)
        }
        let n = a.rows
        var lraw = [Double](repeating: 0.0, count: max(1, n * n))
        var draw = [Double](repeating: 0.0, count: max(1, n * n))
        var perm = [Int](repeating: 0, count: max(1, n))
        var block = [UInt8](repeating: 0, count: max(1, n))
        var info = 0
        var st: Int32 = 0
        a.withRawData { ap, _, _ in
            lraw.withUnsafeMutableBufferPointer { lb in
                draw.withUnsafeMutableBufferPointer { db in
                    perm.withUnsafeMutableBufferPointer { pb in
                        block.withUnsafeMutableBufferPointer { bb in
                            var ad = Native.matrixDesc(ap, rows: n, cols: n)
                            var ld = Native.matrixDesc(lb.baseAddress.map { UnsafeMutableRawPointer($0) },
                                                       rows: n, cols: n, layout: 1)
                            var dd = Native.matrixDesc(db.baseAddress.map { UnsafeMutableRawPointer($0) },
                                                       rows: n, cols: n, layout: 1)
                            if unpivoted {
                                st = jabr_swift_f64_ldlt_unpivoted_factor_0b(
                                    ptr, &ad, &ld, &dd, pb.baseAddress!, bb.baseAddress!,
                                    1, 0, 1, 1, &info)
                            } else {
                                st = jabr_swift_f64_ldlt_factor_0b(
                                    ptr, &ad, &ld, &dd, pb.baseAddress!, bb.baseAddress!,
                                    1, 0, 1, 1, &info)
                            }
                        }
                    }
                }
            }
        }
        try Native.check("LDLT", st, info: info)
        let permValues = Array(perm.prefix(n))
        let blockValues = block.prefix(n).map { $0 != 0 }
        return LDLTFactor(workspace: self,
                          lraw: Matrix.fromColumnMajor(lraw, rows: n, cols: n, ld: n),
                          d: Matrix.fromColumnMajor(draw, rows: n, cols: n, ld: n),
                          permutation: permValues, block2: Array(blockValues),
                          n: n, info: info)
    }

    public func lq(_ a: Matrix) throws -> LQFactor {
        let qrFactor = try qr(a.transpose, pivot: false)
        return LQFactor(workspace: self, m: a.rows, n: a.cols, qr: qrFactor)
    }

    // MARK: Sparse direct factorizations

    public func sparseCholesky(_ a: SparseMatrix, check: Bool = true) throws -> SparseCholeskyFactor {
        try SparseCholeskyFactor(a, check: check)
    }

    public func sparseLdlt(_ a: SparseMatrix) throws -> SparseLDLTFactor {
        try SparseLDLTFactor(a)
    }

    public func sparseLu(_ a: SparseMatrix) throws -> SparseLUFactor {
        try SparseLUFactor(a)
    }

    public func sparseQr(_ a: SparseMatrix) throws -> SparseQRFactor {
        try SparseQRFactor(a)
    }

    public func solve(_ a: Matrix, _ b: Matrix) throws -> Matrix {
        guard a.rows == a.cols else {
            throw JabrError(message: "Solve: matrix must be square", status: 2)
        }
        return try lu(a).solve(b)
    }

    public func solve(_ a: Matrix, _ b: [Double]) throws -> [Double] {
        guard a.rows == a.cols else {
            throw JabrError(message: "Solve: matrix must be square", status: 2)
        }
        return try lu(a).solve(b)
    }

    public func inv(_ a: Matrix) throws -> Matrix {
        guard a.rows == a.cols else {
            throw JabrError(message: "Inv: matrix must be square", status: 2)
        }
        return try lu(a).solve(Matrix.eye(a.rows))
    }

    public func det(_ a: Matrix) throws -> Double {
        guard a.rows == a.cols else {
            throw JabrError(message: "Det: matrix must be square", status: 2)
        }
        // A singular matrix has determinant zero (LinearAlgebra.det).
        return try lu(a, check: false).det()
    }

    public func solveTriangular(_ a: Matrix, _ b: Matrix,
                                lower: Bool = false, op: Op = .N,
                                unit: Bool = false) throws -> Matrix {
        var x = b
        try trsm(a, &x, alpha: 1.0, upper: !lower, opA: op, unit: unit,
                 sideLeft: true, threads: 1)
        return x
    }

    public func solveTriangular(_ a: Matrix, _ b: [Double],
                                lower: Bool = false, op: Op = .N,
                                unit: Bool = false) throws -> [Double] {
        guard a.rows == a.cols else {
            throw JabrError(message: "solveTriangular: matrix must be square", status: 2)
        }
        guard b.count == a.rows else {
            throw JabrError(message: "solveTriangular: wrong length", status: 2)
        }
        var work = Matrix(rows: a.rows, cols: 1)
        for i in 0..<a.rows {
            work[i, 0] = b[i]
        }
        try trsm(a, &work, alpha: 1.0, upper: !lower, opA: op, unit: unit,
                 sideLeft: true, threads: 1)
        return (0..<a.rows).map { work[$0, 0] }
    }
}
