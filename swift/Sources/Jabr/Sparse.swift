import Foundation
import CJabrShim

/// Compressed sparse column matrix with 0-based indices and Double values.
/// The initializer stores the caller's arrays as is (Swift arrays are
/// copy-on-write, and `Int` has the layout of C's `size_t`, so libjabr reads
/// them without a copy). Input must be canonical: row indices strictly
/// ascending within each column. Unsorted or duplicate row indices are a
/// precondition failure, like the other structural checks; convert such input
/// with `SparseMatrix.canonicalize(rows:cols:colptr:rowval:values:)`, which
/// sorts each column and sums duplicates into new arrays.
public struct SparseMatrix: Equatable {
    public let rows: Int
    public let cols: Int
    public let colptr: [Int]
    public let rowval: [Int]
    public let values: [Double]

    public init(rows: Int, cols: Int, colptr: [Int], rowval: [Int], values: [Double]) {
        SparseMatrix.check(rows: rows, cols: cols, colptr: colptr, rowval: rowval,
                           nvalues: values.count, canonical: true)
        self.rows = rows
        self.cols = cols
        self.colptr = colptr
        self.rowval = rowval
        self.values = values
    }

    private static func check(rows: Int, cols: Int, colptr: [Int], rowval: [Int],
                              nvalues: Int, canonical: Bool) {
        precondition(rows >= 0 && cols >= 0, "negative matrix dimensions")
        precondition(colptr.count == cols + 1, "colptr must have cols + 1 entries")
        precondition(colptr[0] == 0, "colptr[0] must be 0")
        precondition(rowval.count == nvalues, "rowval and values length mismatch")
        precondition(colptr[cols] == nvalues, "colptr[cols] must equal nnz")
        var prev = 0
        for j in 0..<cols {
            let start = colptr[j]
            let end = colptr[j + 1]
            precondition(start == prev && end >= start && end <= rowval.count,
                         "colptr must be nondecreasing and bounded by nnz")
            prev = end
            for p in start..<end {
                let r = rowval[p]
                precondition(r >= 0 && r < rows, "row index out of range")
                precondition(!canonical || p == start || r > rowval[p - 1],
                             "row indices in column \(j) are not strictly ascending (unsorted or duplicate); " +
                             "convert the input with SparseMatrix.canonicalize(rows:cols:colptr:rowval:values:)")
            }
        }
    }

    /// Builds a canonical matrix from possibly non-canonical CSC arrays: each
    /// column's row indices are sorted (values permuted along) and duplicate
    /// row indices are summed. The inputs are not modified.
    public static func canonicalize(rows: Int, cols: Int, colptr: [Int], rowval: [Int],
                                    values: [Double]) -> SparseMatrix {
        check(rows: rows, cols: cols, colptr: colptr, rowval: rowval,
              nvalues: values.count, canonical: false)
        var cp = [0]
        cp.reserveCapacity(cols + 1)
        var rv = [Int]()
        var vx = [Double]()
        rv.reserveCapacity(rowval.count)
        vx.reserveCapacity(values.count)
        for j in 0..<cols {
            let order = (colptr[j]..<colptr[j + 1]).sorted { rowval[$0] < rowval[$1] }
            var k = 0
            while k < order.count {
                let r = rowval[order[k]]
                var v = 0.0
                while k < order.count && rowval[order[k]] == r {
                    v += values[order[k]]
                    k += 1
                }
                rv.append(r)
                vx.append(v)
            }
            cp.append(rv.count)
        }
        return SparseMatrix(rows: rows, cols: cols, colptr: cp, rowval: rv, values: vx)
    }

    /// Builds a sparse CSC matrix from a dense matrix, dropping explicit zeros.
    public init(_ matrix: Matrix) {
        var cp = [0]
        cp.reserveCapacity(matrix.cols + 1)
        var rv = [Int]()
        var vx = [Double]()
        for j in 0..<matrix.cols {
            for i in 0..<matrix.rows {
                let v = matrix[i, j]
                if v != 0.0 {
                    rv.append(i)
                    vx.append(v)
                }
            }
            cp.append(vx.count)
        }
        self.init(rows: matrix.rows, cols: matrix.cols, colptr: cp, rowval: rv, values: vx)
    }

    public static func fromDense(_ matrix: Matrix) -> SparseMatrix {
        SparseMatrix(matrix)
    }

    public var nnz: Int { values.count }

    public subscript(_ i: Int, _ j: Int) -> Double {
        precondition(i >= 0 && i < rows && j >= 0 && j < cols, "matrix index out of range")
        var lo = colptr[j]
        var hi = colptr[j + 1]
        while lo < hi {
            let mid = (lo + hi) / 2
            let r = rowval[mid]
            if r == i { return values[mid] }
            if r < i { lo = mid + 1 } else { hi = mid }
        }
        return 0.0
    }

    public func toDense() -> Matrix {
        var out = Matrix(rows: rows, cols: cols)
        for j in 0..<cols {
            for p in colptr[j]..<colptr[j + 1] {
                out[rowval[p], j] = values[p]
            }
        }
        return out
    }

    internal func withCSC<R>(_ body: (UnsafePointer<jabr_sparse_csc>) throws -> R) rethrows -> R {
        try colptr.withUnsafeBufferPointer { cp in
            try rowval.withUnsafeBufferPointer { rv in
                try values.withUnsafeBufferPointer { vx in
                    var desc = jabr_sparse_csc(
                        data: vx.baseAddress.map { UnsafeRawPointer($0) },
                        colptr: cp.baseAddress,
                        rowval: rv.baseAddress,
                        rows: rows,
                        cols: cols,
                        nnz: values.count)
                    return try body(&desc)
                }
            }
        }
    }
}

/// Base class for sparse direct factorizations backed by opaque native handles.
public class SparseFactor {
    internal let opName: String
    /// Number of RHS rows accepted by `solve`; equals the factor row count.
    public let rows: Int
    /// Number of solution rows returned by `solve`; equals the factor column count.
    public let cols: Int
    public let info: Int
    private var handle: UnsafeMutableRawPointer?

    internal init(handle: UnsafeMutableRawPointer, rows: Int, cols: Int,
                  info: Int, opName: String) {
        self.handle = handle
        self.rows = rows
        self.cols = cols
        self.info = info
        self.opName = opName
    }

    deinit {
        if let h = handle {
            jabr_swift_f64_sparse_factor_free(h)
        }
    }

    // SparseMatrix validated the CSC structure, so status 4 means libjabr
    // rejected the values or (Cholesky/LDLT) upper-triangle-only storage.
    internal static func checkFactor(_ op: String, _ status: Int32, info: Int) throws {
        if status == 4 {
            throw JabrError(
                message: "jabr.\(op): status 4 (the values contain NaN or Inf, or a Cholesky/LDLT " +
                    "input stores only its strict upper triangle)",
                status: 4)
        }
        try Native.check(op, status, info: info)
    }

    public var success: Bool { info == 0 }

    public var isClosed: Bool { handle == nil }

    /// Releases the native factor handle; safe to call more than once.
    public func destroy() {
        guard let h = handle else { return }
        handle = nil
        jabr_swift_f64_sparse_factor_free(h)
    }

    /// Alias for `destroy()`.
    public func close() { destroy() }

    internal func requireHandle() throws -> UnsafeMutableRawPointer {
        guard let h = handle else {
            throw JabrError(message: "jabr: sparse factor is closed")
        }
        return h
    }

    public func solve(_ b: [Double]) throws -> [Double] {
        guard b.count == rows else {
            throw JabrError(message: "\(opName).Solve: wrong RHS length", status: 2)
        }
        let h = try requireHandle()
        var x = [Double](repeating: 0.0, count: cols)
        if rows == 0 || cols == 0 {
            return x
        }
        let st: Int32 = b.withUnsafeBufferPointer { bp in
            x.withUnsafeMutableBufferPointer { xp in
                jabr_swift_f64_sparse_factor_solve(
                    UnsafeRawPointer(h),
                    UnsafeRawPointer(bp.baseAddress!),
                    UnsafeMutableRawPointer(xp.baseAddress!))
            }
        }
        try Native.check("\(opName).Solve", st)
        return x
    }

    /// Solves column-wise for all columns of `b`.
    public func solve(_ b: Matrix) throws -> Matrix {
        guard b.rows == rows else {
            throw JabrError(message: "\(opName).Solve: wrong RHS rows", status: 2)
        }
        let h = try requireHandle()
        var out = Matrix(rows: cols, cols: b.cols)
        if rows == 0 || cols == 0 || b.cols == 0 {
            return out
        }
        var input = [Double](repeating: 0.0, count: rows)
        var output = [Double](repeating: 0.0, count: cols)
        for j in 0..<b.cols {
            for i in 0..<rows {
                input[i] = b[i, j]
            }
            let st: Int32 = input.withUnsafeBufferPointer { bp in
                output.withUnsafeMutableBufferPointer { xp in
                    jabr_swift_f64_sparse_factor_solve(
                        UnsafeRawPointer(h),
                        UnsafeRawPointer(bp.baseAddress!),
                        UnsafeMutableRawPointer(xp.baseAddress!))
                }
            }
            try Native.check("\(opName).Solve", st)
            for i in 0..<cols {
                out[i, j] = output[i]
            }
        }
        return out
    }

    /// Solves column-wise for all columns of a row-major array.
    public func solve(_ b: [[Double]]) throws -> [[Double]] {
        let nrhs = b.isEmpty ? 0 : b[0].count
        for row in b where row.count != nrhs {
            throw JabrError(message: "\(opName).Solve: ragged RHS", status: 2)
        }
        var rhs = Matrix(rows: b.count, cols: nrhs)
        for i in 0..<b.count {
            for j in 0..<nrhs {
                rhs[i, j] = b[i][j]
            }
        }
        return try solve(rhs).toRows()
    }
}

/// Sparse Cholesky factorization of a symmetric positive definite CSC matrix.
/// Only the lower triangle (diagonal included) is read; upper entries are ignored.
public final class SparseCholeskyFactor: SparseFactor {
    public init(_ matrix: SparseMatrix, check: Bool = true) throws {
        try Loader.ensureLibrary()
        var out: UnsafeMutableRawPointer? = nil
        var infoVal = 0
        let st: Int32 = matrix.withCSC { desc in
            jabr_swift_f64_sparse_cholesky_factor(desc, Native.i32(check), &out, &infoVal)
        }
        if st != 0 {
            if let h = out {
                jabr_swift_f64_sparse_factor_free(h)
            }
            try SparseFactor.checkFactor("SparseCholesky", st, info: infoVal)
        }
        guard let h = out else {
            throw JabrError(message: "libjabr returned a null sparse Cholesky factor")
        }
        super.init(handle: h, rows: matrix.rows, cols: matrix.cols,
                   info: infoVal, opName: "SparseCholesky")
    }
}

/// Sparse LDL^T factorization of a symmetric CSC matrix.
/// Only the lower triangle (diagonal included) is read; upper entries are ignored.
public final class SparseLDLTFactor: SparseFactor {
    public init(_ matrix: SparseMatrix) throws {
        try Loader.ensureLibrary()
        var out: UnsafeMutableRawPointer? = nil
        var infoVal = 0
        let st: Int32 = matrix.withCSC { desc in
            jabr_swift_f64_sparse_ldlt_factor(desc, &out, &infoVal)
        }
        if st != 0 {
            if let h = out {
                jabr_swift_f64_sparse_factor_free(h)
            }
            try SparseFactor.checkFactor("SparseLDLT", st, info: infoVal)
        }
        guard let h = out else {
            throw JabrError(message: "libjabr returned a null sparse LDLT factor")
        }
        super.init(handle: h, rows: matrix.rows, cols: matrix.cols,
                   info: infoVal, opName: "SparseLDLT")
    }
}

/// Sparse LU factorization of a square CSC matrix.
public final class SparseLUFactor: SparseFactor {
    public init(_ matrix: SparseMatrix) throws {
        try Loader.ensureLibrary()
        var out: UnsafeMutableRawPointer? = nil
        var infoVal = 0
        let st: Int32 = matrix.withCSC { desc in
            jabr_swift_f64_sparse_lu_factor(desc, &out, &infoVal)
        }
        if st != 0 {
            if let h = out {
                jabr_swift_f64_sparse_factor_free(h)
            }
            try SparseFactor.checkFactor("SparseLU", st, info: infoVal)
        }
        guard let h = out else {
            throw JabrError(message: "libjabr returned a null sparse LU factor")
        }
        super.init(handle: h, rows: matrix.rows, cols: matrix.cols,
                   info: infoVal, opName: "SparseLU")
    }
}

/// Sparse Householder QR factorization of a tall or square CSC matrix.
public final class SparseQRFactor: SparseFactor {
    public init(_ matrix: SparseMatrix) throws {
        guard matrix.rows >= matrix.cols else {
            throw JabrError(message: "SparseQR: input must have rows >= cols", status: 2)
        }
        try Loader.ensureLibrary()
        var out: UnsafeMutableRawPointer? = nil
        var infoVal = 0
        let st: Int32 = matrix.withCSC { desc in
            jabr_swift_f64_sparse_qr_factor(desc, &out, &infoVal)
        }
        if st != 0 {
            if let h = out {
                jabr_swift_f64_sparse_factor_free(h)
            }
            try SparseFactor.checkFactor("SparseQR", st, info: infoVal)
        }
        guard let h = out else {
            throw JabrError(message: "libjabr returned a null sparse QR factor")
        }
        super.init(handle: h, rows: matrix.rows, cols: matrix.cols,
                   info: infoVal, opName: "SparseQR")
    }
}
