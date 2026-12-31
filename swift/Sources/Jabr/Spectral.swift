import CJabrShim
import Foundation

/// Symmetric eigendecomposition A = V*diag(values)*V^T with real ascending
/// eigenvalues and orthonormal eigenvectors.
public struct SymEigenFactor {
    internal let ws: Workspace
    internal let w: [Double]
    internal let v: Matrix?

    public var hermitian: Bool { true }

    /// Real eigenvalues in ascending order.
    public func values() -> [Double] { w }

    /// Orthonormal eigenvectors; column j pairs with values()[j].
    public func vectors() throws -> Matrix {
        guard let v = v else {
            throw JabrError(message: "Eigen: eigenvectors were not computed")
        }
        return v.clone()
    }

    /// Rebuilds V*diag(values)*V^T.
    public func reconstruct() throws -> Matrix {
        let vecs = try vectors()
        var vd = vecs.clone()
        for i in 0..<vd.rows {
            for j in 0..<vd.cols {
                vd[i, j] *= w[j]
            }
        }
        return try ws.mul(vd, vecs.transpose)
    }
}

/// General eigendecomposition A = V*diag(w)*inv(V). Eigenvalues and
/// eigenvectors are complex and exposed as separate real and imaginary parts;
/// conjugate pairs are adjacent with the positive imaginary part first, and
/// each eigenvector column has unit 2-norm.
public struct EigenFactor {
    internal let wr: [Double]
    internal let wi: [Double]
    internal let vr: Matrix?
    internal let vi: Matrix?

    public var hermitian: Bool { false }

    /// Real parts of the eigenvalues.
    public func valuesRe() -> [Double] { wr }

    /// Imaginary parts of the eigenvalues.
    public func valuesIm() -> [Double] { wi }

    /// Real parts of the eigenvectors (columns).
    public func vectorsRe() throws -> Matrix { try requireVectors().re }

    /// Imaginary parts of the eigenvectors (columns).
    public func vectorsIm() throws -> Matrix { try requireVectors().im }

    private func requireVectors() throws -> (re: Matrix, im: Matrix) {
        guard let vr = vr, let vi = vi else {
            throw JabrError(message: "Eigen: eigenvectors were not computed")
        }
        return (vr.clone(), vi.clone())
    }

    /// Rebuilds V*diag(w)*inv(V) in complex arithmetic (partially pivoted
    /// Gaussian elimination on V^T X^T = (V diag(w))^T). For a real input the
    /// imaginary part is rounding error.
    public func reconstruct() throws -> (re: Matrix, im: Matrix) {
        let (vr, vi) = try requireVectors()
        let n = wr.count
        var mr = [[Double]](repeating: [Double](repeating: 0, count: n), count: n)
        var mi = mr, br = mr, bi = mr
        for i in 0..<n {
            for j in 0..<n {
                let ar = vr[j, i], ai = vi[j, i]
                mr[i][j] = ar
                mi[i][j] = ai
                br[i][j] = ar * wr[i] - ai * wi[i]
                bi[i][j] = ar * wi[i] + ai * wr[i]
            }
        }
        for c in 0..<n {
            var p = c
            for r in (c + 1)..<max(c + 1, n)
            where hypot(mr[r][c], mi[r][c]) > hypot(mr[p][c], mi[p][c]) {
                p = r
            }
            if mr[p][c] == 0 && mi[p][c] == 0 {
                throw JabrError(message: "Eigen.reconstruct: singular eigenvector matrix",
                                status: 5, info: c + 1)
            }
            mr.swapAt(c, p); mi.swapAt(c, p); br.swapAt(c, p); bi.swapAt(c, p)
            let den = mr[c][c] * mr[c][c] + mi[c][c] * mi[c][c]
            for r in (c + 1)..<max(c + 1, n) {
                let fr = (mr[r][c] * mr[c][c] + mi[r][c] * mi[c][c]) / den
                let fi = (mi[r][c] * mr[c][c] - mr[r][c] * mi[c][c]) / den
                for j in c..<n {
                    let (xr, xi) = (mr[c][j], mi[c][j])
                    mr[r][j] -= fr * xr - fi * xi
                    mi[r][j] -= fr * xi + fi * xr
                }
                for j in 0..<n {
                    let (xr, xi) = (br[c][j], bi[c][j])
                    br[r][j] -= fr * xr - fi * xi
                    bi[r][j] -= fr * xi + fi * xr
                }
            }
        }
        for c in stride(from: n - 1, through: 0, by: -1) {
            let den = mr[c][c] * mr[c][c] + mi[c][c] * mi[c][c]
            for j in 0..<n {
                var sr = br[c][j], si = bi[c][j]
                for k in (c + 1)..<max(c + 1, n) {
                    sr -= mr[c][k] * br[k][j] - mi[c][k] * bi[k][j]
                    si -= mr[c][k] * bi[k][j] + mi[c][k] * br[k][j]
                }
                br[c][j] = (sr * mr[c][c] + si * mi[c][c]) / den
                bi[c][j] = (si * mr[c][c] - sr * mi[c][c]) / den
            }
        }
        var xr = Matrix(rows: n, cols: n), xi = Matrix(rows: n, cols: n)
        for i in 0..<n {
            for j in 0..<n {
                xr[i, j] = br[j][i]
                xi[i, j] = bi[j][i]
            }
        }
        return (xr, xi)
    }
}

/// Singular value decomposition A = U*diag(S)*Vt with descending singular
/// values. The thin form has k = min(m, n) columns in U and rows in Vt; the
/// full form makes both square.
public struct SVDFactor {
    internal let ws: Workspace
    internal let u: Matrix?
    internal let s: [Double]
    internal let vt: Matrix?
    public let full: Bool

    public func U() throws -> Matrix { try require(u).clone() }

    /// Singular values in descending order.
    public func S() -> [Double] { s }

    public func Vt() throws -> Matrix { try require(vt).clone() }

    /// Right singular vectors (Vt transposed).
    public func V() throws -> Matrix { try require(vt).transpose }

    private func require(_ m: Matrix?) throws -> Matrix {
        guard let m = m else {
            throw JabrError(message: "SVD: singular vectors were not computed")
        }
        return m
    }

    /// Rebuilds U[:, :k]*diag(S)*Vt[:k, :].
    public func reconstruct() throws -> Matrix {
        let uu = try require(u)
        let vv = try require(vt)
        let k = s.count
        var us = Matrix(rows: uu.rows, cols: k)
        for i in 0..<uu.rows {
            for j in 0..<k {
                us[i, j] = uu[i, j] * s[j]
            }
        }
        var vk = Matrix(rows: k, cols: vv.cols)
        for i in 0..<k {
            for j in 0..<vv.cols {
                vk[i, j] = vv[i, j]
            }
        }
        return try ws.mul(us, vk)
    }
}

extension Workspace {
    /// Symmetric eigendecomposition reading the upper triangle unless `lower`.
    public func eigenSym(_ a: Matrix, lower: Bool = false) throws -> SymEigenFactor {
        try eigenSymImpl(a, lower: lower, vectors: true)
    }

    /// Real ascending eigenvalues of a symmetric matrix.
    public func eigvalsSym(_ a: Matrix, lower: Bool = false) throws -> [Double] {
        try eigenSymImpl(a, lower: lower, vectors: false).values()
    }

    private func eigenSymImpl(_ a: Matrix, lower: Bool, vectors: Bool) throws -> SymEigenFactor {
        guard a.rows == a.cols else {
            throw JabrError(message: "Eigen: input must be square", status: 2)
        }
        let n = a.rows
        var w = [Double](repeating: 0.0, count: max(1, n))
        // Values-only calls pass nil vectors, so skip the n*n buffer.
        var vraw = [Double](repeating: 0.0, count: vectors ? max(1, n * n) : 1)
        var info = 0
        var st: Int32 = 0
        a.withRawData { ap, ar, ac in
            w.withUnsafeMutableBufferPointer { wb in
                vraw.withUnsafeMutableBufferPointer { vb in
                    var ad = Native.matrixDesc(ap, rows: ar, cols: ac)
                    var vd = Native.matrixDesc(vb.baseAddress.map { UnsafeMutableRawPointer($0) },
                                               rows: n, cols: n, layout: 1)
                    if vectors {
                        st = jabr_swift_f64_eigen_sym(ptr, &ad, wb.baseAddress!, &vd,
                                                      Native.i32(!lower), 1, &info)
                    } else {
                        st = jabr_swift_f64_eigen_sym(ptr, &ad, wb.baseAddress!, nil,
                                                      Native.i32(!lower), 1, &info)
                    }
                }
            }
        }
        try Native.check("Eigen", st, info: info)
        return SymEigenFactor(ws: self, w: Array(w.prefix(n)),
                              v: vectors ? Matrix.fromColumnMajor(vraw, rows: n, cols: n, ld: n)
                                         : nil)
    }

    /// General eigendecomposition with complex eigenvalues and eigenvectors.
    public func eigen(_ a: Matrix) throws -> EigenFactor {
        try eigenImpl(a, vectors: true)
    }

    /// Complex eigenvalues as (re, im) arrays.
    public func eigvals(_ a: Matrix) throws -> (re: [Double], im: [Double]) {
        let f = try eigenImpl(a, vectors: false)
        return (f.valuesRe(), f.valuesIm())
    }

    private func eigenImpl(_ a: Matrix, vectors: Bool) throws -> EigenFactor {
        guard a.rows == a.cols else {
            throw JabrError(message: "Eigen: input must be square", status: 2)
        }
        let n = a.rows
        var w = [Double](repeating: 0.0, count: max(1, 2 * n))
        var vraw = [Double](repeating: 0.0, count: vectors ? max(1, 2 * n * n) : 1)
        var info = 0
        var st: Int32 = 0
        a.withRawData { ap, ar, ac in
            w.withUnsafeMutableBufferPointer { wb in
                vraw.withUnsafeMutableBufferPointer { vb in
                    var ad = Native.matrixDesc(ap, rows: ar, cols: ac)
                    var vd = Native.matrixDesc(vb.baseAddress.map { UnsafeMutableRawPointer($0) },
                                               rows: n, cols: n, layout: 1)
                    if vectors {
                        st = jabr_swift_f64_eigen_general(ptr, &ad, wb.baseAddress!, &vd, 1, &info)
                    } else {
                        st = jabr_swift_f64_eigen_general(ptr, &ad, wb.baseAddress!, nil, 1, &info)
                    }
                }
            }
        }
        try Native.check("Eigen", st, info: info)
        let wr = (0..<n).map { w[2 * $0] }
        let wi = (0..<n).map { w[2 * $0 + 1] }
        guard vectors else {
            return EigenFactor(wr: wr, wi: wi, vr: nil, vi: nil)
        }
        var vr = Matrix(rows: n, cols: n), vi = Matrix(rows: n, cols: n)
        for j in 0..<n {
            for i in 0..<n {
                vr[i, j] = vraw[2 * (j * n + i)]
                vi[i, j] = vraw[2 * (j * n + i) + 1]
            }
        }
        return EigenFactor(wr: wr, wi: wi, vr: vr, vi: vi)
    }

    /// Singular value decomposition; thin unless `full`.
    public func svd(_ a: Matrix, full: Bool = false) throws -> SVDFactor {
        try svdImpl(a, full: full, vectors: true)
    }

    /// Singular values in descending order.
    public func svdvals(_ a: Matrix) throws -> [Double] {
        try svdImpl(a, full: false, vectors: false).S()
    }

    private func svdImpl(_ a: Matrix, full: Bool, vectors: Bool) throws -> SVDFactor {
        let m = a.rows, n = a.cols, k = min(m, n)
        let ucols = full ? m : k, vrows = full ? n : k
        var s = [Double](repeating: 0.0, count: max(1, k))
        // Values-only calls pass nil U/Vt, so skip those buffers.
        var uraw = [Double](repeating: 0.0, count: vectors ? max(1, m * ucols) : 1)
        var vraw = [Double](repeating: 0.0, count: vectors ? max(1, vrows * n) : 1)
        var info = 0
        var st: Int32 = 0
        a.withRawData { ap, ar, ac in
            s.withUnsafeMutableBufferPointer { sb in
                uraw.withUnsafeMutableBufferPointer { ub in
                    vraw.withUnsafeMutableBufferPointer { vb in
                        var ad = Native.matrixDesc(ap, rows: ar, cols: ac)
                        var ud = Native.matrixDesc(ub.baseAddress.map { UnsafeMutableRawPointer($0) },
                                                   rows: m, cols: ucols, layout: 1)
                        var vd = Native.matrixDesc(vb.baseAddress.map { UnsafeMutableRawPointer($0) },
                                                   rows: vrows, cols: n, layout: 1)
                        if vectors {
                            st = jabr_swift_f64_svd_factor(ptr, &ad, &ud, sb.baseAddress!, &vd,
                                                           Native.i32(full), 1, &info)
                        } else {
                            st = jabr_swift_f64_svd_factor(ptr, &ad, nil, sb.baseAddress!, nil,
                                                           Native.i32(full), 1, &info)
                        }
                    }
                }
            }
        }
        try Native.check("SVD", st, info: info)
        return SVDFactor(
            ws: self,
            u: vectors ? Matrix.fromColumnMajor(uraw, rows: m, cols: ucols, ld: m) : nil,
            s: Array(s.prefix(k)),
            vt: vectors ? Matrix.fromColumnMajor(vraw, rows: vrows, cols: n, ld: vrows) : nil,
            full: full)
    }
}
