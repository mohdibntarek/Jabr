//! Native matrix types for the Jabr kernels.
//!
//! `Matrix(T, layout)` is a mutable strided matrix over a slice and
//! `ConstMatrix(T, layout)` its read-only companion; `layout` is a comptime
//! `Layout` (`.row_major` or `.col_major`), so every kernel call resolves the
//! storage orientation at compile time. The aliases `RowMajorMatrix`,
//! `ColMajorMatrix`, `ConstRowMajorMatrix` and `ConstColMajorMatrix` name the
//! four combinations; `MatrixView`/`ConstMatrixView` (row-major) are kept for
//! compatibility.
//!
//! A matrix value is a view: it never owns memory implicitly. `alloc`,
//! `zeros` and `dupe` take an explicit `std.mem.Allocator` and the caller
//! releases the buffer with `free` using the same allocator.
//!
//! Zero-copy operand views mirror Julia's LinearAlgebra wrappers:
//!   * `transpose()` reads the same buffer in the opposite layout;
//!   * `conj()` and `adjoint()` mark the operand as conjugated;
//!   * `lower()`, `upper()`, `unitLower()`, `unitUpper()` select a triangle;
//!   * `symmetric(uplo)`, `hermitian(uplo)` read one stored triangle.
//! The `jabr.Blas3(T)` sugar (`mul`, `lmul`, `rmul`, `ldiv`, `rdiv`, and the
//! BLAS-named `gemm`, `syrk`, ... functions) dispatches on these types.

const std = @import("std");
const jabr = @import("jabr.zig");

const Layout = jabr.Layout;
const Uplo = jabr.Uplo;
const Diag = jabr.Diag;
const Error = jabr.Error;

/// Whether `elems` elements of `E` fit the signed address space: every
/// pointer offset into a buffer must stay within `maxInt(isize)` bytes. The
/// C ABI validates foreign descriptors with this before forming slices.
pub fn fitsAddressSpace(comptime E: type, elems: usize) bool {
    const bytes = std.math.mul(usize, elems, @sizeOf(E)) catch return false;
    return bytes <= std.math.maxInt(isize);
}

/// Whether a `rows × cols` descriptor with leading dimension `ld` spans an
/// addressable byte range. Zero-extent descriptors still bound `ld`: a
/// kernel may form `j * ld` offsets for `j < outer` even when no element is
/// read. A nonzero extent with `ld` below the inner extent is reported by
/// the kernels as a dimension mismatch, so it passes here.
pub fn descriptorFits(comptime E: type, rows: usize, cols: usize, ld: usize, layout: Layout) bool {
    const outer = if (layout == .row_major) rows else cols;
    const inner = if (layout == .row_major) cols else rows;
    if (outer == 0) return true;
    if (inner == 0) {
        const off = std.math.mul(usize, outer - 1, ld) catch return false;
        return fitsAddressSpace(E, off);
    }
    if (ld < inner) return true;
    const len = requiredLen(rows, cols, ld, layout) catch return false;
    return fitsAddressSpace(E, len);
}

/// Elements a strided `rows × cols` matrix spans in its buffer.
pub fn requiredLen(rows: usize, cols: usize, ld: usize, layout: Layout) Error!usize {
    if (rows == 0 or cols == 0) return 0;
    const outer = if (layout == .row_major) rows else cols;
    const inner = if (layout == .row_major) cols else rows;
    if (ld < inner) return error.DimensionMismatch;
    const span = std.math.mul(usize, outer - 1, ld) catch return error.DimensionMismatch;
    return std.math.add(usize, span, inner) catch return error.DimensionMismatch;
}

inline fn flipUplo(u: Uplo) Uplo {
    return if (u == .lower) .upper else .lower;
}

fn MatrixImpl(comptime T: type, comptime layout_: Layout, comptime is_const: bool) type {
    const Data = if (is_const) []const T else []T;
    return struct {
        data: Data,
        rows: usize,
        cols: usize,
        /// Leading dimension in elements: the row stride (row-major) or
        /// column stride (column-major).
        ld: usize,

        const Self = @This();

        /// Element type.
        pub const Scalar = T;
        /// Storage order (comptime).
        pub const layout: Layout = layout_;
        /// Whether the value can be written through.
        pub const is_mutable = !is_const;
        /// The same storage read in the opposite layout.
        pub const Transposed = MatrixImpl(T, layout_.flip(), is_const);
        /// Read-only variant of this type.
        pub const Const = MatrixImpl(T, layout_, true);

        /// Dense view (`ld = cols` for row-major, `rows` for column-major).
        pub fn init(data: Data, rows: usize, cols: usize) Error!Self {
            return initWithLd(data, rows, cols, if (layout_ == .row_major) cols else rows);
        }

        /// View with an explicit leading dimension.
        pub fn initWithLd(data: Data, rows: usize, cols: usize, ld: usize) Error!Self {
            const inner = if (layout_ == .row_major) cols else rows;
            if (ld < inner) return error.DimensionMismatch;
            const need = try requiredLen(rows, cols, ld, layout_);
            if (data.len < need) return error.DimensionMismatch;
            return .{ .data = data, .rows = rows, .cols = cols, .ld = ld };
        }

        /// Allocate an uninitialized dense matrix; release with `free`.
        pub fn alloc(allocator: std.mem.Allocator, rows: usize, cols: usize) Error!Self {
            if (is_const) @compileError("alloc needs a mutable matrix type");
            const len = std.math.mul(usize, rows, cols) catch return error.OutOfMemory;
            const data = allocator.alloc(T, len) catch return error.OutOfMemory;
            return .{ .data = data, .rows = rows, .cols = cols, .ld = if (layout_ == .row_major) cols else rows };
        }

        /// Allocate a zero-filled dense matrix; release with `free`.
        pub fn zeros(allocator: std.mem.Allocator, rows: usize, cols: usize) Error!Self {
            const m = try alloc(allocator, rows, cols);
            @memset(m.data, zeroOf());
            return m;
        }

        /// Copy into a newly allocated dense matrix with the same layout.
        pub fn dupe(self: Self, allocator: std.mem.Allocator) Error!MatrixImpl(T, layout_, false) {
            const M = MatrixImpl(T, layout_, false);
            const out = try M.alloc(allocator, self.rows, self.cols);
            out.copyFrom(self) catch unreachable;
            return out;
        }

        /// Release a buffer obtained from `alloc`, `zeros` or `dupe`.
        pub fn free(self: Self, allocator: std.mem.Allocator) void {
            allocator.free(self.data);
        }

        inline fn index(self: Self, i: usize, j: usize) usize {
            return if (layout_ == .row_major) i * self.ld + j else j * self.ld + i;
        }

        /// Element `(i, j)` (0-based), bounds-checked.
        pub fn at(self: Self, i: usize, j: usize) Error!T {
            if (i >= self.rows or j >= self.cols) return error.DimensionMismatch;
            return self.data[self.index(i, j)];
        }

        /// Element `(i, j)` (0-based); asserts in safe builds.
        pub fn get(self: Self, i: usize, j: usize) T {
            std.debug.assert(i < self.rows and j < self.cols);
            return self.data[self.index(i, j)];
        }

        /// Store `v` at `(i, j)` (0-based); asserts in safe builds.
        pub fn set(self: Self, i: usize, j: usize, v: T) void {
            if (is_const) @compileError("set needs a mutable matrix");
            std.debug.assert(i < self.rows and j < self.cols);
            self.data[self.index(i, j)] = v;
        }

        /// Set every element to `v`.
        pub fn fill(self: Self, v: T) void {
            if (is_const) @compileError("fill needs a mutable matrix");
            var i: usize = 0;
            while (i < self.rows) : (i += 1) {
                var j: usize = 0;
                while (j < self.cols) : (j += 1) self.data[self.index(i, j)] = v;
            }
        }

        /// Copy the logical values of `src` (any matrix type of the same
        /// size and scalar; layouts may differ). `src` must not overlap.
        pub fn copyFrom(self: Self, src: anytype) Error!void {
            if (is_const) @compileError("copyFrom needs a mutable matrix");
            if (src.rows != self.rows or src.cols != self.cols) return error.DimensionMismatch;
            var i: usize = 0;
            while (i < self.rows) : (i += 1) {
                var j: usize = 0;
                while (j < self.cols) : (j += 1) self.data[self.index(i, j)] = src.get(i, j);
            }
        }

        /// Zero-copy submatrix starting at 0-based `(r0, c0)` that keeps `ld`.
        pub fn sub(self: Self, r0: usize, c0: usize, rows: usize, cols: usize) Error!Self {
            if (r0 > self.rows or rows > self.rows - r0) return error.DimensionMismatch;
            if (c0 > self.cols or cols > self.cols - c0) return error.DimensionMismatch;
            const need = try requiredLen(rows, cols, self.ld, layout_);
            if (need == 0) return .{ .data = self.data[0..0], .rows = rows, .cols = cols, .ld = self.ld };
            const off = self.index(r0, c0);
            if (off > self.data.len or need > self.data.len - off) return error.DimensionMismatch;
            return .{ .data = self.data[off .. off + need], .rows = rows, .cols = cols, .ld = self.ld };
        }

        /// Zero-copy view of row `i` as a strided vector.
        pub fn row(self: Self, i: usize) Error!VectorImpl(T, is_const) {
            if (i >= self.rows) return error.DimensionMismatch;
            if (self.cols == 0) return .{ .data = self.data[0..0], .len = 0 };
            const off = self.index(i, 0);
            const inc: usize = if (layout_ == .row_major) 1 else self.ld;
            return .{ .data = self.data[off .. off + (self.cols - 1) * inc + 1], .len = self.cols, .inc = @intCast(inc) };
        }
        /// Zero-copy view of column `j` as a strided vector.
        pub fn col(self: Self, j: usize) Error!VectorImpl(T, is_const) {
            if (j >= self.cols) return error.DimensionMismatch;
            if (self.rows == 0) return .{ .data = self.data[0..0], .len = 0 };
            const off = self.index(0, j);
            const inc: usize = if (layout_ == .row_major) self.ld else 1;
            return .{ .data = self.data[off .. off + (self.rows - 1) * inc + 1], .len = self.rows, .inc = @intCast(inc) };
        }

        /// Zero-copy transpose: the same buffer in the opposite layout.
        pub fn transpose(self: Self) Transposed {
            return .{ .data = self.data, .rows = self.cols, .cols = self.rows, .ld = self.ld };
        }

        /// Read-only view of the same storage.
        pub fn asConst(self: Self) Const {
            return .{ .data = self.data, .rows = self.rows, .cols = self.cols, .ld = self.ld };
        }

        /// Conjugated operand view (identity for real scalars).
        pub fn conj(self: Self) Conj(T, layout_) {
            return .{ .parent = self.asConst() };
        }

        /// Conjugate transpose (`transpose` for real scalars).
        pub fn adjoint(self: Self) Conj(T, layout_.flip()) {
            return .{ .parent = self.asConst().transpose() };
        }

        /// Zero-copy view of the lower triangle (non-unit diagonal).
        pub fn lower(self: Self) Triangular(T, layout_) {
            return .{ .parent = self.asConst(), .uplo = .lower, .diag = .non_unit };
        }
        /// Zero-copy view of the upper triangle (non-unit diagonal).
        pub fn upper(self: Self) Triangular(T, layout_) {
            return .{ .parent = self.asConst(), .uplo = .upper, .diag = .non_unit };
        }
        /// Zero-copy view of the strict lower triangle with an implicit unit diagonal.
        pub fn unitLower(self: Self) Triangular(T, layout_) {
            return .{ .parent = self.asConst(), .uplo = .lower, .diag = .unit };
        }
        /// Zero-copy view of the strict upper triangle with an implicit unit diagonal.
        pub fn unitUpper(self: Self) Triangular(T, layout_) {
            return .{ .parent = self.asConst(), .uplo = .upper, .diag = .unit };
        }

        /// Symmetric matrix read from triangle `uplo`.
        pub fn symmetric(self: Self, uplo: Uplo) Symmetric(T, layout_) {
            return .{ .parent = self.asConst(), .uplo = uplo, .hermitian = false };
        }

        /// Hermitian matrix read from triangle `uplo` (diagonal taken as real).
        pub fn hermitian(self: Self, uplo: Uplo) Symmetric(T, layout_) {
            return .{ .parent = self.asConst(), .uplo = uplo, .hermitian = true };
        }

        fn zeroOf() T {
            return @import("scalar_ops.zig").ScalarOps(T).zero();
        }
    };
}

/// Mutable strided matrix over `[]T` in the comptime `layout`.
pub fn Matrix(comptime T: type, comptime layout: Layout) type {
    return MatrixImpl(T, layout, false);
}

/// Read-only strided matrix over `[]const T` in the comptime `layout`.
pub fn ConstMatrix(comptime T: type, comptime layout: Layout) type {
    return MatrixImpl(T, layout, true);
}

/// Mutable row-major matrix: element `(i, j)` at `data[i * ld + j]`.
pub fn RowMajorMatrix(comptime T: type) type {
    return Matrix(T, .row_major);
}
/// Mutable column-major matrix: element `(i, j)` at `data[j * ld + i]`.
pub fn ColMajorMatrix(comptime T: type) type {
    return Matrix(T, .col_major);
}
/// Read-only row-major matrix.
pub fn ConstRowMajorMatrix(comptime T: type) type {
    return ConstMatrix(T, .row_major);
}
/// Read-only column-major matrix.
pub fn ConstColMajorMatrix(comptime T: type) type {
    return ConstMatrix(T, .col_major);
}

fn DataScalar(comptime D: type) type {
    const ptr = switch (@typeInfo(D)) {
        .pointer => |p| p,
        else => @compileError("expected a slice or pointer to an array, got " ++ @typeName(D)),
    };
    return switch (@typeInfo(ptr.child)) {
        .array => |a| a.child,
        else => ptr.child,
    };
}

fn DataIsConst(comptime D: type) bool {
    _ = DataScalar(D); // reject non-pointer data with a clear message
    return @typeInfo(D).pointer.attrs.@"const";
}

fn DataSlice(comptime D: type) type {
    return if (DataIsConst(D)) []const DataScalar(D) else []DataScalar(D);
}

fn dataSlice(data: anytype) DataSlice(@TypeOf(data)) {
    const D = @TypeOf(data);
    if (@typeInfo(D).pointer.size == .slice) return data;
    return data[0..];
}

fn MatrixForData(comptime D: type, comptime layout: Layout) type {
    return if (DataIsConst(D)) ConstMatrix(DataScalar(D), layout) else Matrix(DataScalar(D), layout);
}

fn VectorForData(comptime D: type) type {
    return if (DataIsConst(D)) ConstVector(DataScalar(D)) else Vector(DataScalar(D));
}

/// Zero-copy row-major matrix over a slice or array, with `ld = cols`.
/// The scalar type and mutability are inferred from `data`.
pub fn rowMajor(data: anytype, rows: usize, cols: usize) Error!MatrixForData(@TypeOf(data), .row_major) {
    return MatrixForData(@TypeOf(data), .row_major).init(dataSlice(data), rows, cols);
}

/// Zero-copy row-major matrix over a slice or array with explicit `ld`.
pub fn rowMajorWithLd(data: anytype, rows: usize, cols: usize, ld: usize) Error!MatrixForData(@TypeOf(data), .row_major) {
    return MatrixForData(@TypeOf(data), .row_major).initWithLd(dataSlice(data), rows, cols, ld);
}

/// Zero-copy column-major matrix over a slice or array, with `ld = rows`.
/// The scalar type and mutability are inferred from `data`.
pub fn colMajor(data: anytype, rows: usize, cols: usize) Error!MatrixForData(@TypeOf(data), .col_major) {
    return MatrixForData(@TypeOf(data), .col_major).init(dataSlice(data), rows, cols);
}

/// Zero-copy column-major matrix over a slice or array with explicit `ld`.
pub fn colMajorWithLd(data: anytype, rows: usize, cols: usize, ld: usize) Error!MatrixForData(@TypeOf(data), .col_major) {
    return MatrixForData(@TypeOf(data), .col_major).initWithLd(dataSlice(data), rows, cols, ld);
}

/// Zero-copy contiguous vector over a slice or array. The scalar type and
/// mutability are inferred from `data`.
pub fn vector(data: anytype) VectorForData(@TypeOf(data)) {
    return VectorForData(@TypeOf(data)).init(dataSlice(data));
}

/// Strided vector over a slice with BLAS semantics: `data` starts at the
/// lowest-addressed element, `inc` is the signed stride between consecutive
/// logical elements (a negative `inc` walks the slice backwards, so logical
/// element 0 is the last one in memory). Like matrices, vectors never own
/// memory implicitly.
fn VectorImpl(comptime T: type, comptime is_const: bool) type {
    return struct {
        data: Data,
        len: usize,
        inc: isize = 1,

        const Self = @This();
        /// Slice type of `data`.
        pub const Data = if (is_const) []const T else []T;
        /// Element type.
        pub const Scalar = T;
        /// Whether the value can be written through.
        pub const is_mutable = !is_const;
        /// Read-only variant of this type.
        pub const Const = VectorImpl(T, true);

        /// Elements a vector of `len` elements with stride `inc` spans.
        pub fn spanLen(len: usize, inc: isize) Error!usize {
            if (len == 0) return 0;
            if (inc == 0) return error.InvalidArgument;
            const step: usize = @abs(inc);
            const span = std.math.mul(usize, len - 1, step) catch return error.DimensionMismatch;
            return span + 1;
        }

        /// Contiguous vector over the whole slice.
        pub fn init(data: Data) Self {
            return .{ .data = data, .len = data.len, .inc = 1 };
        }

        /// Whether a `len`-element vector with stride `inc` spans an
        /// addressable byte range (`inc == 0` with `len > 0` does not).
        pub fn spanFits(len: usize, inc: isize) bool {
            const span = spanLen(len, inc) catch return false;
            return fitsAddressSpace(T, span);
        }

        /// `len` elements with stride `inc` (validated against `data`).
        pub fn initStrided(data: Data, len: usize, inc: isize) Error!Self {
            if (data.len < try spanLen(len, inc)) return error.DimensionMismatch;
            return .{ .data = data, .len = len, .inc = inc };
        }

        /// Allocate an uninitialized contiguous vector; release with `free`.
        pub fn alloc(allocator: std.mem.Allocator, len: usize) Error!VectorImpl(T, false) {
            const d = allocator.alloc(T, len) catch return error.OutOfMemory;
            return .{ .data = d, .len = len, .inc = 1 };
        }
        /// Allocate a zero-filled contiguous vector; release with `free`.
        pub fn zeros(allocator: std.mem.Allocator, len: usize) Error!VectorImpl(T, false) {
            const v = try alloc(allocator, len);
            @memset(v.data, std.mem.zeroes(T));
            return v;
        }
        /// Release a buffer obtained from `alloc`/`zeros`.
        pub fn free(self: Self, allocator: std.mem.Allocator) void {
            allocator.free(self.data);
        }

        pub inline fn index(self: Self, i: usize) usize {
            if (self.inc > 0) return i * @as(usize, @intCast(self.inc));
            // `@abs`, not negation: `-inc` overflows for `minInt(isize)`.
            return (self.len - 1 - i) * @as(usize, @abs(self.inc));
        }
        /// Element `i` (0-based, logical order; bounds are debug-asserted).
        pub fn get(self: Self, i: usize) T {
            std.debug.assert(i < self.len);
            return self.data[self.index(i)];
        }
        /// Write element `i` (0-based, logical order).
        pub fn set(self: Self, i: usize, v: T) void {
            if (is_const) @compileError("set needs a mutable vector");
            std.debug.assert(i < self.len);
            self.data[self.index(i)] = v;
        }
        /// Set every element to `v`.
        pub fn fill(self: Self, v: T) void {
            if (is_const) @compileError("fill needs a mutable vector");
            var i: usize = 0;
            while (i < self.len) : (i += 1) self.data[self.index(i)] = v;
        }
        /// Read-only view of the same storage.
        pub fn asConst(self: Self) Const {
            return .{ .data = self.data, .len = self.len, .inc = self.inc };
        }
        /// Zero-copy reversed view.
        pub fn reverse(self: Self) Self {
            return .{ .data = self.data, .len = self.len, .inc = -self.inc };
        }
    };
}

/// Mutable strided vector (see `VectorImpl`).
pub fn Vector(comptime T: type) type {
    return VectorImpl(T, false);
}
/// Read-only strided vector.
pub fn ConstVector(comptime T: type) type {
    return VectorImpl(T, true);
}

/// Conjugated view of a matrix (from `conj()`/`adjoint()`).
pub fn Conj(comptime T: type, comptime layout: Layout) type {
    return struct {
        parent: ConstMatrix(T, layout),

        const Self = @This();
        /// Element type.
        pub const Scalar = T;

        /// Transpose (still conjugated): zero-copy.
        pub fn transpose(self: Self) Conj(T, layout.flip()) {
            return .{ .parent = self.parent.transpose() };
        }
        /// Undo the conjugation: the parent matrix.
        pub fn conj(self: Self) ConstMatrix(T, layout) {
            return self.parent;
        }
        /// Conjugate transpose: the transposed parent, zero-copy.
        pub fn adjoint(self: Self) ConstMatrix(T, layout.flip()) {
            return self.parent.transpose();
        }
        /// Logical element `(i, j)` (0-based).
        pub fn get(self: Self, i: usize, j: usize) T {
            return @import("scalar_ops.zig").ScalarOps(T).conj(self.parent.get(i, j));
        }
    };
}

/// Triangular view: the `uplo` triangle of `parent` (optionally conjugated),
/// with a unit diagonal when `diag == .unit`.
pub fn Triangular(comptime T: type, comptime layout: Layout) type {
    return struct {
        parent: ConstMatrix(T, layout),
        uplo: Uplo,
        diag: Diag,
        conjugated: bool = false,

        const Self = @This();
        /// Element type.
        pub const Scalar = T;

        /// Transpose: the opposite triangle of the transposed parent, zero-copy.
        pub fn transpose(self: Self) Triangular(T, layout.flip()) {
            return .{ .parent = self.parent.transpose(), .uplo = flipUplo(self.uplo), .diag = self.diag, .conjugated = self.conjugated };
        }
        /// Elementwise conjugate (toggles `conjugated`), zero-copy.
        pub fn conj(self: Self) Self {
            var r = self;
            r.conjugated = !self.conjugated;
            return r;
        }
        /// Conjugate transpose, zero-copy.
        pub fn adjoint(self: Self) Triangular(T, layout.flip()) {
            return self.transpose().conj();
        }
        /// Logical element `(i, j)` (0-based): zero outside the triangle.
        pub fn get(self: Self, i: usize, j: usize) T {
            const o = @import("scalar_ops.zig").ScalarOps(T);
            const v = if (i == j)
                (if (self.diag == .unit) o.one() else self.parent.get(i, i))
            else if ((self.uplo == .lower) == (i > j))
                self.parent.get(i, j)
            else
                return o.zero();
            return if (self.conjugated) o.conj(v) else v;
        }
    };
}

/// (rows, cols) of a dense matrix, a view over one, or a packed matrix.
fn squareDim(src: anytype) [2]usize {
    const S = @TypeOf(src);
    if (@hasField(S, "rows")) return .{ src.rows, src.cols };
    if (@hasField(S, "n")) return .{ src.n, src.n };
    if (@hasField(S, "parent")) return squareDim(src.parent);
    @compileError("packFrom: unsupported source type " ++ @typeName(S));
}

/// Symmetric (`hermitian = false`) or Hermitian view read from triangle
/// `uplo` of `parent`, optionally conjugated.
pub fn Symmetric(comptime T: type, comptime layout: Layout) type {
    return struct {
        parent: ConstMatrix(T, layout),
        uplo: Uplo,
        hermitian: bool,
        conjugated: bool = false,

        const Self = @This();
        /// Element type.
        pub const Scalar = T;

        /// Sᵀ = S; Hᵀ = conj(H).
        pub fn transpose(self: Self) Self {
            return if (self.hermitian) self.conj() else self;
        }
        /// Elementwise conjugate (toggles `conjugated`), zero-copy.
        pub fn conj(self: Self) Self {
            var r = self;
            r.conjugated = !self.conjugated;
            return r;
        }
        /// Hᴴ = H; Sᴴ = conj(S).
        pub fn adjoint(self: Self) Self {
            return if (self.hermitian) self else self.conj();
        }
        /// Logical element `(i, j)` (0-based), mirrored from the stored
        /// triangle (conjugated for Hermitian views).
        pub fn get(self: Self, i: usize, j: usize) T {
            const o = @import("scalar_ops.zig").ScalarOps(T);
            var v: T = undefined;
            if (i == j) {
                v = self.parent.get(i, i);
                if (self.hermitian) v = o.realPart(v);
            } else if ((self.uplo == .lower) == (i > j)) {
                v = self.parent.get(i, j);
            } else {
                v = self.parent.get(j, i);
                if (self.hermitian) v = o.conj(v);
            }
            return if (self.conjugated) o.conj(v) else v;
        }
    };
}

/// Structure of a packed matrix.
pub const PackedKind = enum { symmetric, hermitian, triangular };

/// Number of stored elements of a packed `n × n` triangle, `n(n+1)/2`;
/// `error.DimensionMismatch` when that overflows `usize` (reachable on
/// 32-bit targets such as wasm32).
pub fn packedLen(n: usize) Error!usize {
    const np1 = std.math.add(usize, n, 1) catch return error.DimensionMismatch;
    const twice = std.math.mul(usize, n, np1) catch return error.DimensionMismatch;
    return twice / 2;
}

/// Whether packed `n × n` storage of `E` (`n(n+1)/2` elements) spans an
/// addressable byte range.
pub fn packedFits(comptime E: type, n: usize) bool {
    const len = packedLen(n) catch return false;
    return fitsAddressSpace(E, len);
}

/// Packed matrix storing one triangle of an `n × n` matrix contiguously:
/// `kind` is `.symmetric`, `.hermitian` or `.triangular` (with `diag`).
/// With `layout == .col_major` the triangle is packed column by column
/// (BLAS/LAPACK `xSPMV` order); with `.row_major` row by row. `transpose()`
/// is zero-copy (it flips layout and triangle), `conj()`/`adjoint()` mark
/// the value conjugated. Like dense matrices, packed values never own
/// memory implicitly (`alloc`/`zeros`/`dupe` take an allocator, `free`
/// releases it).
fn PackedImpl(comptime T: type, comptime kind_: PackedKind, comptime layout_: Layout, comptime is_const: bool) type {
    return struct {
        data: Data,
        n: usize,
        uplo: Uplo,
        diag: Diag = .non_unit,
        conjugated: bool = false,

        const Self = @This();
        /// Slice type of `data`.
        pub const Data = if (is_const) []const T else []T;
        /// Element type.
        pub const Scalar = T;
        /// Structure: symmetric, Hermitian or triangular.
        pub const packed_kind: PackedKind = kind_;
        /// Storage order (comptime).
        pub const layout: Layout = layout_;
        /// Whether the value can be written through.
        pub const is_mutable = !is_const;
        /// Read-only variant of this type.
        pub const Const = PackedImpl(T, kind_, layout_, true);
        /// Type of `transpose()`: the other packing order.
        pub const Transposed = PackedImpl(T, kind_, layout_.flip(), is_const);

        /// View `data` (at least `packedLen(n)` elements) as a packed matrix.
        pub fn init(data: Data, n: usize, uplo: Uplo) Error!Self {
            const len = try packedLen(n);
            if (data.len < len) return error.DimensionMismatch;
            return .{ .data = data[0..len], .n = n, .uplo = uplo };
        }
        /// Triangular only: `init` with an explicit diagonal kind.
        pub fn initDiag(data: Data, n: usize, uplo: Uplo, diag: Diag) Error!Self {
            if (kind_ != .triangular) @compileError("initDiag is for packed triangular matrices");
            var r = try init(data, n, uplo);
            r.diag = diag;
            return r;
        }
        /// Allocate uninitialized packed storage for an `n × n` matrix; release with `free`.
        pub fn alloc(allocator: std.mem.Allocator, n: usize, uplo: Uplo) Error!PackedImpl(T, kind_, layout_, false) {
            const len = packedLen(n) catch return error.OutOfMemory;
            const d = allocator.alloc(T, len) catch return error.OutOfMemory;
            return .{ .data = d, .n = n, .uplo = uplo };
        }
        /// Allocate zero-filled packed storage; release with `free`.
        pub fn zeros(allocator: std.mem.Allocator, n: usize, uplo: Uplo) Error!PackedImpl(T, kind_, layout_, false) {
            const r = try alloc(allocator, n, uplo);
            @memset(r.data, std.mem.zeroes(T));
            return r;
        }
        /// Deep copy into newly allocated storage.
        pub fn dupe(self: Self, allocator: std.mem.Allocator) Error!PackedImpl(T, kind_, layout_, false) {
            const d = allocator.dupe(T, self.data) catch return error.OutOfMemory;
            return .{ .data = d, .n = self.n, .uplo = self.uplo, .diag = self.diag, .conjugated = self.conjugated };
        }
        /// Release storage obtained from `alloc`/`zeros`/`dupe`.
        pub fn free(self: Self, allocator: std.mem.Allocator) void {
            allocator.free(self.data);
        }

        inline fn stored(self: Self, i: usize, j: usize) bool {
            return if (self.uplo == .upper) i <= j else i >= j;
        }
        /// Buffer position of the stored element `(i, j)` (in the triangle).
        pub fn index(self: Self, i: usize, j: usize) usize {
            std.debug.assert(self.stored(i, j));
            // Column-major packing of `uplo`; row-major packing of a triangle
            // is the column-major packing of the transpose.
            const up = self.uplo == .upper;
            const r, const c, const u = if (layout_ == .col_major) .{ i, j, up } else .{ j, i, !up };
            return if (u) r + c * (c + 1) / 2 else r + c * (2 * self.n - c - 1) / 2;
        }

        /// Logical element `(i, j)` of the full matrix (0-based).
        pub fn get(self: Self, i: usize, j: usize) T {
            std.debug.assert(i < self.n and j < self.n);
            const o = @import("scalar_ops.zig").ScalarOps(T);
            var v: T = undefined;
            switch (kind_) {
                .triangular => {
                    if (i == j and self.diag == .unit) return o.one();
                    if (!self.stored(i, j)) return o.zero();
                    v = self.data[self.index(i, j)];
                },
                .symmetric => v = if (self.stored(i, j)) self.data[self.index(i, j)] else self.data[self.index(j, i)],
                .hermitian => {
                    if (self.stored(i, j)) {
                        v = self.data[self.index(i, j)];
                        if (i == j) v = o.realPart(v);
                    } else v = o.conj(self.data[self.index(j, i)]);
                },
            }
            return if (self.conjugated) o.conj(v) else v;
        }

        /// Store `v` at `(i, j)`, which must lie in the stored triangle.
        pub fn set(self: Self, i: usize, j: usize, v: T) void {
            if (is_const) @compileError("set needs a mutable packed matrix");
            std.debug.assert(i < self.n and j < self.n and self.stored(i, j));
            self.data[self.index(i, j)] = v;
        }

        /// Copy triangle `uplo` of a square matrix: any jabr matrix value
        /// with `get(i, j)` (dense matrix, view or packed matrix).
        pub fn packFrom(self: Self, src: anytype) Error!void {
            if (is_const) @compileError("packFrom needs a mutable packed matrix");
            const d = squareDim(src);
            if (d[0] != self.n or d[1] != self.n) return error.DimensionMismatch;
            var j: usize = 0;
            while (j < self.n) : (j += 1) {
                var i: usize = 0;
                while (i < self.n) : (i += 1) {
                    if (self.stored(i, j)) self.data[self.index(i, j)] = src.get(i, j);
                }
            }
        }

        /// Read-only view of the same storage.
        pub fn asConst(self: Self) Const {
            return .{ .data = self.data, .n = self.n, .uplo = self.uplo, .diag = self.diag, .conjugated = self.conjugated };
        }
        /// Zero-copy transpose: the same buffer read in the other packing
        /// order with the other triangle is exactly the transposed matrix
        /// (for a Hermitian matrix that is its conjugate).
        pub fn transpose(self: Self) Transposed {
            return .{ .data = self.data, .n = self.n, .uplo = flipUplo(self.uplo), .diag = self.diag, .conjugated = self.conjugated };
        }
        /// Elementwise conjugate (toggles `conjugated`), zero-copy.
        pub fn conj(self: Self) Self {
            var r = self;
            r.conjugated = !self.conjugated;
            return r;
        }
        /// Conjugate transpose: zero-copy (transpose plus a conjugation mark).
        pub fn adjoint(self: Self) Transposed {
            return self.transpose().conj();
        }
    };
}

/// Mutable packed symmetric matrix (see `PackedImpl`).
pub fn PackedSymmetric(comptime T: type, comptime layout: Layout) type {
    return PackedImpl(T, .symmetric, layout, false);
}
/// Mutable packed Hermitian matrix (real diagonal).
pub fn PackedHermitian(comptime T: type, comptime layout: Layout) type {
    return PackedImpl(T, .hermitian, layout, false);
}
/// Mutable packed triangular matrix (optionally unit diagonal via `diag`).
pub fn PackedTriangular(comptime T: type, comptime layout: Layout) type {
    return PackedImpl(T, .triangular, layout, false);
}
/// Read-only packed symmetric matrix.
pub fn ConstPackedSymmetric(comptime T: type, comptime layout: Layout) type {
    return PackedImpl(T, .symmetric, layout, true);
}
/// Read-only packed Hermitian matrix.
pub fn ConstPackedHermitian(comptime T: type, comptime layout: Layout) type {
    return PackedImpl(T, .hermitian, layout, true);
}
/// Read-only packed triangular matrix.
pub fn ConstPackedTriangular(comptime T: type, comptime layout: Layout) type {
    return PackedImpl(T, .triangular, layout, true);
}

/// Check that `get(i, j)` can read every logical element of a matrix, view
/// or packed value: dense storage covers its strided span, packed storage
/// holds `packedLen(n)` elements, and a symmetric/Hermitian view, which
/// mirrors one triangle, is square.
pub fn checkReadable(x: anytype) Error!void {
    switch (comptime kindOf(@TypeOf(x))) {
        .dense => {
            const need = try requiredLen(x.rows, x.cols, x.ld, @TypeOf(x).layout);
            if (x.data.len < need) return error.DimensionMismatch;
        },
        .conj, .triangular => try checkReadable(x.parent),
        .symmetric => {
            try checkReadable(x.parent);
            if (x.parent.rows != x.parent.cols) return error.DimensionMismatch;
        },
        .packed_triangular, .packed_symmetric => {
            if (x.data.len < try packedLen(x.n)) return error.DimensionMismatch;
        },
    }
}

/// Operand kind of a matrix-like type, used by the sugar dispatch.
pub const Kind = enum { dense, conj, triangular, symmetric, packed_triangular, packed_symmetric };

/// Operand kind of a jabr matrix, view or packed type (compile error otherwise).
pub fn kindOf(comptime X: type) Kind {
    if (@typeInfo(X) != .@"struct") @compileError("expected a jabr matrix or view, got " ++ @typeName(X));
    if (@hasDecl(X, "packed_kind")) return if (X.packed_kind == .triangular) .packed_triangular else .packed_symmetric;
    if (@hasField(X, "data") and @hasDecl(X, "layout") and @hasDecl(X, "Transposed")) return .dense;
    if (@hasField(X, "parent") and @hasField(X, "diag")) return .triangular;
    if (@hasField(X, "parent") and @hasField(X, "hermitian")) return .symmetric;
    if (@hasField(X, "parent")) return .conj;
    @compileError("expected a jabr matrix or view, got " ++ @typeName(X));
}
