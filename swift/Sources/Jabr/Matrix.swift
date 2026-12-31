import Foundation

/// Dense row-major double-precision matrix.
public struct Matrix: Equatable, CustomStringConvertible {
    public let rows: Int
    public let cols: Int
    /// Row-major elements. Read-only outside the module: native calls trust
    /// `rows`/`cols`, so the buffer length must always match the shape (use
    /// the subscript to modify elements).
    public internal(set) var data: [Double]

    public init(rows: Int, cols: Int) {
        precondition(rows >= 0 && cols >= 0, "negative matrix dimensions")
        self.rows = rows
        self.cols = cols
        self.data = [Double](repeating: 0.0, count: rows * cols)
    }

    public init(rows: Int, cols: Int, values: [Double]) {
        precondition(rows >= 0 && cols >= 0, "negative matrix dimensions")
        precondition(values.count == rows * cols, "data length mismatch")
        self.rows = rows
        self.cols = cols
        self.data = values
    }

    public init(_ values: [[Double]]) {
        let r = values.count
        let c = r == 0 ? 0 : values[0].count
        precondition(values.allSatisfy { $0.count == c }, "ragged matrix")
        self.rows = r
        self.cols = c
        var flat = [Double]()
        flat.reserveCapacity(r * c)
        for row in values {
            flat.append(contentsOf: row)
        }
        self.data = flat
    }

    public init(flat: [Double], rows: Int, cols: Int) {
        self.init(rows: rows, cols: cols, values: flat)
    }

    public static func zeros(_ rows: Int, _ cols: Int) -> Matrix {
        Matrix(rows: rows, cols: cols)
    }

    public static func ones(_ rows: Int, _ cols: Int) -> Matrix {
        Matrix(rows: rows, cols: cols, values: [Double](repeating: 1.0, count: rows * cols))
    }

    public static func eye(_ n: Int) -> Matrix {
        var m = Matrix(rows: n, cols: n)
        for i in 0..<n {
            m[i, i] = 1.0
        }
        return m
    }

    public static func array(_ values: [[Double]]) -> Matrix {
        Matrix(values)
    }

    public var size: Int { rows * cols }

    public subscript(_ i: Int, _ j: Int) -> Double {
        get {
            precondition(i >= 0 && i < rows && j >= 0 && j < cols, "matrix index out of range")
            return data[i * cols + j]
        }
        set {
            precondition(i >= 0 && i < rows && j >= 0 && j < cols, "matrix index out of range")
            data[i * cols + j] = newValue
        }
    }

    public func flat(_ index: Int) -> Double {
        data[index]
    }

    public func toRows() -> [[Double]] {
        var result = [[Double]]()
        result.reserveCapacity(rows)
        for i in 0..<rows {
            result.append(Array(data[(i * cols)..<((i + 1) * cols)]))
        }
        return result
    }

    public func clone() -> Matrix {
        Matrix(rows: rows, cols: cols, values: data)
    }

    public var transpose: Matrix {
        var out = Matrix(rows: cols, cols: rows)
        for i in 0..<rows {
            for j in 0..<cols {
                out[j, i] = self[i, j]
            }
        }
        return out
    }

    public var adjoint: Matrix { transpose }

    public var conjugate: Matrix { clone() }

    public func norm() throws -> Double { try NumPy.norm(self) }

    public func trace() throws -> Double { try NumPy.trace(self) }

    public var description: String {
        "Matrix(\(rows)x\(cols), \(toRows()))"
    }

    internal static func fromColumnMajor(_ buffer: [Double], rows: Int, cols: Int, ld: Int) -> Matrix {
        var out = Matrix(rows: rows, cols: cols)
        for j in 0..<cols {
            for i in 0..<rows {
                out[i, j] = buffer[j * ld + i]
            }
        }
        return out
    }

    internal func withRawData<R>(_ body: (UnsafeMutableRawPointer?, Int, Int) throws -> R) rethrows -> R {
        precondition(data.count == rows * cols, "matrix data length does not match its shape")
        return try data.withUnsafeBufferPointer { buf in
            let ptr: UnsafeMutableRawPointer? = buf.baseAddress.map {
                UnsafeMutableRawPointer(mutating: UnsafeRawPointer($0))
            }
            return try body(ptr, rows, cols)
        }
    }

    internal mutating func withRawMutableData<R>(_ body: (UnsafeMutableRawPointer?, Int, Int) throws -> R) rethrows -> R {
        precondition(data.count == rows * cols, "matrix data length does not match its shape")
        return try data.withUnsafeMutableBufferPointer { buf in
            let ptr: UnsafeMutableRawPointer? = buf.baseAddress.map {
                UnsafeMutableRawPointer($0)
            }
            return try body(ptr, rows, cols)
        }
    }
}
