//! High-level dense factorizations for native Zig matrices.
//!
//! Mirrors the Julia-facing API: constructors (`cholesky`, `ldlt`, `lu`,
//! `qr`, `lq`) take any dense matrix or structured view and return factor
//! objects with zero-copy accessors (`L`, `U`, `D`, `R`), allocating `Q`,
//! solves (`ldiv` in place, `solve` allocating), reconstruction and
//! determinants. The raw descriptor-level kernels live in
//! `factorizations.zig`; the C ABI used by Julia calls those directly.

const std = @import("std");
const jabr = @import("jabr.zig");
const mat = @import("matrix.zig");
const raw = @import("factorizations.zig");
const FactorOps = @import("factor_ops.zig").FactorOps;

const Uplo = jabr.Uplo;
const Error = jabr.Error;

/// Options of `cholesky`.
pub const CholeskyOptions = struct {
    /// Triangle of the input read as its symmetric/Hermitian data.
    uplo: Uplo = .upper,
    /// Return `error.NotPositiveDefinite` on a non-positive pivot.
    check: bool = true,
    threads: usize = 1,
};

/// Options of `ldlt` / `bunchkaufman`.
pub const LdltOptions = struct {
    uplo: Uplo = .upper,
    /// Bunch-Kaufman 1x1/2x2 pivoting (`false` = unpivoted).
    pivot: bool = true,
    check: bool = true,
    threads: usize = 1,
};

/// Options of `lu`.
pub const LuOptions = struct {
    check: bool = true,
    threads: usize = 1,
};

/// Options of `qr`.
pub const QrOptions = struct {
    /// Expose a full `m x m` `Q` instead of the thin `m x min(m,n)` one.
    full: bool = false,
    /// Column pivoting (Businger-Golub).
    pivot: bool = false,
    threads: usize = 1,
};

/// Options of `lq`.
pub const LqOptions = struct {
    threads: usize = 1,
};

/// Options of factor solves (`ldiv`, `solve`).
pub const FactorSolveOptions = struct {
    threads: usize = 1,
    /// Needed by in-place `ldiv` only when a temporary is required (a
    /// permuted LDL^T factor, pivoted QR, or a strided vector right-hand
    /// side). Allocating `solve` takes the allocator as an explicit argument.
    allocator: ?std.mem.Allocator = null,
};

const FactorKind = enum { cholesky, ldlt, lu, qr, lq };

fn isVectorLike(comptime X: type) bool {
    return @hasField(X, "inc") and @hasField(X, "len");
}

fn isMatrixLike(comptime X: type) bool {
    return @hasField(X, "rows") and @hasField(X, "cols") and @hasField(X, "ld") and @hasDecl(X, "layout");
}

/// Result type of `F.solve(...)`: a `Vector(T)` for a vector right-hand side,
/// otherwise a column-major `ColMajorMatrix(T)`.
pub fn SolveResult(comptime T: type, comptime B: type) type {
    if (isVectorLike(B)) return mat.Vector(T);
    return mat.ColMajorMatrix(T);
}

fn checkScalar(comptime T: type, comptime X: type, comptime what: []const u8) void {
    if (X.Scalar != T)
        @compileError(what ++ " has scalar " ++ @typeName(X.Scalar) ++ ", expected " ++ @typeName(T));
}

fn dimsOf(x: anytype) [2]usize {
    const X = @TypeOf(x);
    if (@hasField(X, "rows") and @hasField(X, "cols")) return .{ x.rows, x.cols };
    if (@hasField(X, "n")) return .{ x.n, x.n };
    if (@hasField(X, "parent")) return dimsOf(x.parent);
    @compileError("cannot determine dimensions of " ++ @typeName(X));
}

fn validateMatrix(x: anytype) Error!void {
    const X = @TypeOf(x);
    if (comptime !isMatrixLike(X)) @compileError("expected a jabr matrix, got " ++ @typeName(X));
    const need = try mat.requiredLen(x.rows, x.cols, x.ld, X.layout);
    if (x.data.len < need) return error.DimensionMismatch;
}

fn denseRef(comptime T: type, x: anytype) jabr.Blas3(T).MatRef {
    const X = @TypeOf(x);
    if (comptime !isMatrixLike(X))
        @compileError("expected a dense matrix, got " ++ @typeName(X));
    return .{ .ptr = x.data.ptr, .rows = x.rows, .cols = x.cols, .ld = x.ld, .layout = X.layout };
}

fn denseMut(comptime T: type, x: anytype) jabr.Blas3(T).MatMut {
    const X = @TypeOf(x);
    if (comptime !isMatrixLike(X))
        @compileError("expected a dense matrix, got " ++ @typeName(X));
    return .{ .ptr = x.data.ptr, .rows = x.rows, .cols = x.cols, .ld = x.ld, .layout = X.layout };
}

/// Materialize any jabr matrix/view/packed value (its logical `get(i, j)`
/// values) into a new dense column-major matrix.
fn materialize(comptime T: type, allocator: std.mem.Allocator, src: anytype) Error!mat.ColMajorMatrix(T) {
    // A non-square symmetric view would read past its parent.
    try mat.checkReadable(src);
    const d = dimsOf(src);
    const out = try mat.ColMajorMatrix(T).alloc(allocator, d[0], d[1]);
    errdefer out.free(allocator);
    var i: usize = 0;
    while (i < d[0]) : (i += 1) {
        var j: usize = 0;
        while (j < d[1]) : (j += 1) out.set(i, j, src.get(i, j));
    }
    return out;
}

fn FactorInput(comptime T: type) type {
    const B = jabr.Blas3(T);
    return struct {
        ref: B.MatRef,
        upper: bool,
        herm: bool,
    };
}

/// Normalize a symmetric/Hermitian input for Cholesky/LDLT. The caller owns
/// `temp` and frees it with the same allocator.
fn normalizeSym(
    comptime T: type,
    allocator: std.mem.Allocator,
    a: anytype,
    uplo: Uplo,
    temp: *?mat.ColMajorMatrix(T),
) Error!FactorInput(T) {
    const X = @TypeOf(a);
    checkScalar(T, X, "symmetric factorization input");
    const kind = comptime mat.kindOf(X);
    switch (kind) {
        .dense => {
            try validateMatrix(a);
            return .{ .ref = denseRef(T, a), .upper = uplo == .upper, .herm = true };
        },
        .symmetric => {
            if (a.conjugated) {
                temp.* = try materialize(T, allocator, a);
                return .{ .ref = denseRef(T, temp.*.?), .upper = a.uplo == .upper, .herm = a.hermitian };
            }
            try validateMatrix(a.parent);
            return .{ .ref = denseRef(T, a.parent), .upper = a.uplo == .upper, .herm = a.hermitian };
        },
        .packed_symmetric => {
            temp.* = try materialize(T, allocator, a);
            return .{
                .ref = denseRef(T, temp.*.?),
                .upper = a.uplo == .upper,
                .herm = X.packed_kind == .hermitian,
            };
        },
        .conj => {
            temp.* = try materialize(T, allocator, a);
            return .{ .ref = denseRef(T, temp.*.?), .upper = uplo == .upper, .herm = true };
        },
        else => @compileError("cholesky/ldlt input must be a dense matrix, symmetric/Hermitian view, or packed symmetric/Hermitian matrix; got " ++ @typeName(X)),
    }
}

/// Normalize any matrix-like input for LU/QR/LQ: dense matrices are used
/// zero-copy; other views are materialized into `temp` (caller frees).
fn normalizeDense(
    comptime T: type,
    allocator: std.mem.Allocator,
    x: anytype,
    temp: *?mat.ColMajorMatrix(T),
) Error!jabr.Blas3(T).MatRef {
    const X = @TypeOf(x);
    checkScalar(T, X, "factorization input");
    if (comptime mat.kindOf(X) == .dense) {
        try validateMatrix(x);
        return denseRef(T, x);
    }
    temp.* = try materialize(T, allocator, x);
    return denseRef(T, temp.*.?);
}

// ---------------------------------------------------------------------------
// Internal RHS wrapper
// ---------------------------------------------------------------------------

fn Rhs(comptime T: type) type {
    const B = jabr.Blas3(T);
    return struct {
        mat: B.MatMut,

        const Self = @This();

        inline fn rows(self: Self) usize {
            return self.mat.rows;
        }
        inline fn cols(self: Self) usize {
            return self.mat.cols;
        }
        inline fn get(self: Self, i: usize, j: usize) T {
            return self.mat.ptr[if (self.mat.layout == .row_major) i * self.mat.ld + j else j * self.mat.ld + i];
        }
        inline fn set(self: Self, i: usize, j: usize, v: T) void {
            self.mat.ptr[if (self.mat.layout == .row_major) i * self.mat.ld + j else j * self.mat.ld + i] = v;
        }
        /// Leading `n` rows as a contiguous-strided subview (works in both
        /// layouts because rows/columns are the outer dimension in one of them
        /// and the leading slice in the other).
        inline fn topRows(self: Self, n: usize) B.MatMut {
            return .{ .ptr = self.mat.ptr, .rows = n, .cols = self.mat.cols, .ld = self.mat.ld, .layout = self.mat.layout };
        }
        fn swapRows(self: Self, r1: usize, r2: usize) void {
            if (r1 == r2) return;
            var j: usize = 0;
            while (j < self.cols()) : (j += 1) {
                const a = self.get(r1, j);
                self.set(r1, j, self.get(r2, j));
                self.set(r2, j, a);
            }
        }
    };
}

fn solveTri(
    comptime T: type,
    ws: *jabr.Blas3(T).Workspace,
    t: anytype,
    x: jabr.Blas3(T).MatMut,
    threads: usize,
) Error!void {
    const B = jabr.Blas3(T);
    const p = t.parent;
    const ref = B.MatRef{
        .ptr = p.data.ptr,
        .rows = p.rows,
        .cols = p.cols,
        .ld = p.ld,
        .layout = @TypeOf(p).layout,
    };
    return B.triStrided(ws, ref, t.uplo == .upper, false, t.conjugated, t.diag == .unit, x, FactorOps(T).one(), true, false, threads);
}

fn permIsIdentity(p: []const usize) bool {
    for (p, 0..) |v, i| if (v != i) return false;
    return true;
}

fn permParity(p: []const usize) usize {
    // Parity of the number of inversions; no allocation needed.
    var parity: usize = 0;
    var i: usize = 0;
    while (i < p.len) : (i += 1) {
        var j = i + 1;
        while (j < p.len) : (j += 1) {
            if (p[i] > p[j]) parity ^= 1;
        }
    }
    return parity;
}

/// Apply Householder reflector `idx` of a compact column-major QR factor
/// `qf` (`v[0] = 1` implicit, `v[1..]` below the diagonal) to rows
/// `idx..qf.rows` of every column of `y` (`y.rows == qf.rows`).
fn applyReflector(comptime T: type, qf: mat.ColMajorMatrix(T), idx: usize, tau: T, y: jabr.Blas3(T).MatMut) void {
    const ops = FactorOps(T);
    if (ops.isZero(tau)) return;
    const m = qf.rows;
    const len = m - idx;
    const v_tail = qf.data.ptr + idx * qf.ld + idx + 1;
    if (y.layout == .col_major) {
        raw.applyHouseholderCols(T, v_tail, len, tau, y.ptr + idx, y.ld, y.cols);
        return;
    }
    // Row-major target: columns are strided, so use the scalar loop.
    var col: usize = 0;
    while (col < y.cols) : (col += 1) {
        var s = y.ptr[idx * y.ld + col];
        var r: usize = 1;
        while (r < len) : (r += 1) s = ops.add(s, ops.mul(ops.conj(v_tail[r - 1]), y.ptr[(idx + r) * y.ld + col]));
        const w = ops.mul(tau, s);
        y.ptr[idx * y.ld + col] = ops.sub(y.ptr[idx * y.ld + col], w);
        r = 1;
        while (r < len) : (r += 1) {
            const at = (idx + r) * y.ld + col;
            y.ptr[at] = ops.sub(y.ptr[at], ops.mul(w, v_tail[r - 1]));
        }
    }
}

fn solveCore(comptime F: type, self: F, ws: *jabr.Blas3(F.Scalar).Workspace, rhs: *Rhs(F.Scalar), allocator_opt: ?std.mem.Allocator, threads: usize) Error!void {
    const T = F.Scalar;
    const ops = FactorOps(T);
    switch (comptime F.kind) {
        .cholesky => {
            // A failed factorization (`check = false`) holds garbage past the
            // failed pivot; solving with it would return a wrong answer.
            if (self.info != 0) return error.NotPositiveDefinite;
            const L = self.L();
            try solveTri(T, ws, L, rhs.mat, threads);
            try solveTri(T, ws, L.adjoint(), rhs.mat, threads);
        },
        .lu => {
            if (self.m != self.n) return error.DimensionMismatch;
            // A failed factorization (`check = false`) has a zero pivot: the
            // solve would return Inf/NaN instead of an answer.
            if (self.info != 0) return error.Singular;
            var k: usize = 0;
            while (k < @min(self.m, self.n)) : (k += 1) {
                const pvt = self.ipiv[k];
                if (pvt != k) rhs.swapRows(k, pvt);
            }
            try solveTri(T, ws, self.L(), rhs.mat, threads);
            try solveTri(T, ws, self.U(), rhs.mat, threads);
        },
        .ldlt => {
            // A failed factorization (`check = false`) holds a partial factor.
            if (self.info != 0) return error.Singular;
            const n = self.Lmat.rows;
            const nrhs = rhs.cols();
            const permuted = !permIsIdentity(self.p);
            if (permuted and allocator_opt == null) return error.AllocatorRequired;
            const allocator = allocator_opt orelse ws.allocator;
            var buf: ?mat.ColMajorMatrix(T) = null;
            defer if (buf) |m| m.free(allocator);
            if (permuted) {
                buf = try mat.ColMajorMatrix(T).alloc(allocator, n, nrhs);
                var i: usize = 0;
                while (i < n) : (i += 1) {
                    var j: usize = 0;
                    while (j < nrhs) : (j += 1) buf.?.set(i, j, rhs.get(self.p[i], j));
                }
                i = 0;
                while (i < n) : (i += 1) {
                    var j: usize = 0;
                    while (j < nrhs) : (j += 1) rhs.set(i, j, buf.?.get(i, j));
                }
            }
            try solveTri(T, ws, self.L(), rhs.mat, threads);
            // Solve the 1x1/2x2 block diagonal D in place.
            var k: usize = 0;
            while (k < n) {
                if (self.block2[k]) {
                    const a = self.Dmat.get(k, k);
                    const c = self.Dmat.get(k + 1, k + 1);
                    const b = self.Dmat.get(k + 1, k);
                    const bbar = if (self.herm) ops.conj(b) else b;
                    var col: usize = 0;
                    while (col < nrhs) : (col += 1) {
                        const y1 = rhs.get(k, col);
                        const y2 = rhs.get(k + 1, col);
                        if (ops.isZero(b)) {
                            if (ops.isZero(a) or ops.isZero(c)) return error.Singular;
                            rhs.set(k, col, ops.div(y1, a));
                            rhs.set(k + 1, col, ops.div(y2, c));
                        } else {
                            const pp = ops.div(a, b);
                            const qq = ops.div(c, bbar);
                            const tden = ops.sub(ops.mul(pp, qq), ops.one());
                            if (ops.isZero(tden)) return error.Singular;
                            const t = ops.div(ops.one(), tden);
                            rhs.set(k, col, ops.mul(t, ops.sub(ops.mul(qq, ops.div(y1, b)), ops.div(y2, b))));
                            rhs.set(k + 1, col, ops.mul(t, ops.sub(ops.mul(pp, ops.div(y2, bbar)), ops.div(y1, bbar))));
                        }
                    }
                    k += 2;
                } else {
                    const d = self.Dmat.get(k, k);
                    if (ops.isZero(d)) return error.Singular;
                    var col: usize = 0;
                    while (col < nrhs) : (col += 1) rhs.set(k, col, ops.div(rhs.get(k, col), d));
                    k += 1;
                }
            }
            try solveTri(T, ws, if (self.herm) self.L().adjoint() else self.L().transpose(), rhs.mat, threads);
            if (permuted) {
                var i: usize = 0;
                while (i < n) : (i += 1) {
                    var j: usize = 0;
                    while (j < nrhs) : (j += 1) buf.?.set(self.p[i], j, rhs.get(i, j));
                }
                i = 0;
                while (i < n) : (i += 1) {
                    var j: usize = 0;
                    while (j < nrhs) : (j += 1) rhs.set(i, j, buf.?.get(i, j));
                }
            }
        },
        .qr => {
            if (self.m < self.n) return error.DimensionMismatch;
            // Check before touching `rhs` so an error leaves it unchanged.
            if (self.pivoted and allocator_opt == null) return error.AllocatorRequired;
            const k = self.n;
            // An exactly zero R pivot (rank-deficient A) would make the
            // triangular solve return Inf/NaN as if it had succeeded; report
            // it like the sparse QR does. QR is not rank revealing, so a
            // numerically (but not exactly) singular R is not detected.
            {
                var i: usize = 0;
                while (i < k) : (i += 1) if (ops.isZero(self.data.get(i, i))) return error.Singular;
            }
            const nrhs = rhs.cols();
            // rhs <- Q^H rhs = H_k ... H_1 rhs.
            var idx: usize = 0;
            while (idx < k) : (idx += 1) applyReflector(T, self.data, idx, self.tau[idx], rhs.mat);
            const r_parent = try mat.ConstMatrix(T, .col_major).initWithLd(self.data.data, k, k, self.data.ld);
            try solveTri(T, ws, r_parent.upper(), rhs.topRows(k), threads);
            if (self.pivoted) {
                const allocator = allocator_opt orelse return error.AllocatorRequired;
                const tmp = try mat.ColMajorMatrix(T).alloc(allocator, k, nrhs);
                defer tmp.free(allocator);
                var i: usize = 0;
                while (i < k) : (i += 1) {
                    var j: usize = 0;
                    while (j < nrhs) : (j += 1) tmp.set(self.p[i], j, rhs.get(i, j));
                }
                i = 0;
                while (i < k) : (i += 1) {
                    var j: usize = 0;
                    while (j < nrhs) : (j += 1) rhs.set(i, j, tmp.get(i, j));
                }
            }
        },
        .lq => {
            if (self.m > self.n) return error.DimensionMismatch;
            // An exactly zero L pivot (rank-deficient A), as for QR.
            {
                var i: usize = 0;
                while (i < self.m) : (i += 1) if (ops.isZero(self.qr.data.get(i, i))) return error.Singular;
            }
            const n = self.n;
            const nrhs = rhs.cols();
            try solveTri(T, ws, self.L(), rhs.topRows(self.m), threads);
            // Minimum-norm solution x = Q^H y = Q_t [y; 0]: clear the rows
            // below `m` and apply the reflectors of Q_t to all n rows.
            {
                var r = self.m;
                while (r < n) : (r += 1) {
                    var col: usize = 0;
                    while (col < nrhs) : (col += 1) rhs.set(r, col, ops.zero());
                }
            }
            var step: usize = self.qr.tau.len;
            while (step > 0) {
                step -= 1;
                applyReflector(T, self.qr.data, step, self.qr.tau[step], rhs.mat);
            }
        },
    }
}

fn rhsRows(comptime F: type, self: F) usize {
    return switch (comptime F.kind) {
        .cholesky => self.data.rows,
        .ldlt => self.Lmat.rows,
        .lu => self.m,
        .qr => self.m,
        .lq => self.m,
    };
}

fn workRows(comptime F: type, self: F) usize {
    return switch (comptime F.kind) {
        .cholesky => self.data.rows,
        .ldlt => self.Lmat.rows,
        .lu => self.m,
        .qr => self.m,
        .lq => self.n,
    };
}

fn solutionRows(comptime F: type, self: F) usize {
    return switch (comptime F.kind) {
        .cholesky => self.data.rows,
        .ldlt => self.Lmat.rows,
        .lu => self.m,
        .qr => self.n,
        .lq => self.n,
    };
}

fn validateSolveShape(comptime F: type, self: F) Error!void {
    switch (comptime F.kind) {
        .cholesky => {
            if (self.data.rows != self.data.cols) return error.DimensionMismatch;
        },
        .ldlt => {
            if (self.Lmat.rows != self.Lmat.cols) return error.DimensionMismatch;
        },
        .lu => {
            if (self.m != self.n) return error.DimensionMismatch;
        },
        .qr => {
            if (self.m < self.n) return error.DimensionMismatch;
        },
        .lq => {
            if (self.m > self.n) return error.DimensionMismatch;
        },
    }
}

fn readRhs(comptime T: type, b: anytype, i: usize, j: usize) T {
    const B = @TypeOf(b);
    if (comptime isVectorLike(B)) {
        if (B.Scalar != T) @compileError("right-hand side scalar type mismatch");
        return b.get(i);
    } else {
        if (comptime !isMatrixLike(B)) @compileError("right-hand side must be a matrix or vector, got " ++ @typeName(B));
        if (B.Scalar != T) @compileError("right-hand side scalar type mismatch");
        return b.get(i, j);
    }
}

fn rhsDims(b: anytype) [2]usize {
    const B = @TypeOf(b);
    if (comptime isVectorLike(B)) {
        return .{ b.len, 1 };
    } else {
        if (comptime !isMatrixLike(B)) @compileError("right-hand side must be a matrix or vector, got " ++ @typeName(B));
        return .{ b.rows, b.cols };
    }
}

fn solveAlloc(
    comptime F: type,
    self: F,
    ws: *jabr.Blas3(F.Scalar).Workspace,
    allocator: std.mem.Allocator,
    b: anytype,
    opts: FactorSolveOptions,
) Error!SolveResult(F.Scalar, @TypeOf(b)) {
    const T = F.Scalar;
    const B = @TypeOf(b);
    try validateSolveShape(F, self);
    const bd = rhsDims(b);
    if (bd[0] != rhsRows(F, self)) return error.DimensionMismatch;
    const nrhs = bd[1];
    const wr = workRows(F, self);
    const sr = solutionRows(F, self);
    const work = try mat.ColMajorMatrix(T).alloc(allocator, wr, nrhs);
    errdefer work.free(allocator);
    {
        var i: usize = 0;
        while (i < wr) : (i += 1) {
            var j: usize = 0;
            while (j < nrhs) : (j += 1) {
                const v = if (i < bd[0]) readRhs(T, b, i, j) else FactorOps(T).zero();
                work.set(i, j, v);
            }
        }
    }
    const wm = denseMut(T, work);
    var rhs = Rhs(T){ .mat = wm };
    try solveCore(F, self, ws, &rhs, allocator, opts.threads);

    if (comptime isVectorLike(B)) {
        const out = try mat.Vector(T).alloc(allocator, sr);
        var i: usize = 0;
        while (i < sr) : (i += 1) out.set(i, work.get(i, 0));
        work.free(allocator);
        return out;
    } else {
        if (sr == wr) return work;
        const out = try mat.ColMajorMatrix(T).alloc(allocator, sr, nrhs);
        errdefer out.free(allocator);
        var i: usize = 0;
        while (i < sr) : (i += 1) {
            var j: usize = 0;
            while (j < nrhs) : (j += 1) out.set(i, j, work.get(i, j));
        }
        work.free(allocator);
        return out;
    }
}

fn ldivInPlace(
    comptime F: type,
    self: F,
    ws: *jabr.Blas3(F.Scalar).Workspace,
    x: anytype,
    opts: FactorSolveOptions,
) Error!void {
    const T = F.Scalar;
    const X = @TypeOf(x);
    try validateSolveShape(F, self);
    // Like Julia's `ldiv!`, `x` has `max(m, n)` rows: the right-hand side is
    // read from its leading `m` rows and the solution is written to its
    // leading `n` rows (a tall QR leaves residual data below them; a wide LQ
    // ignores the rows below `m` on input).
    const wr = workRows(F, self);

    if (comptime isVectorLike(X)) {
        checkScalar(T, X, "ldiv right-hand side");
        if (!X.is_mutable) @compileError("ldiv needs a mutable right-hand side");
        if (x.len != wr) return error.DimensionMismatch;
        if (x.inc == 1) {
            var rhs = Rhs(T){ .mat = .{ .ptr = x.data.ptr, .rows = x.len, .cols = 1, .ld = @max(x.len, 1), .layout = .col_major } };
            try solveCore(F, self, ws, &rhs, opts.allocator, opts.threads);
            return;
        }
        // Stage a strided vector through a contiguous work column.
        const allocator = opts.allocator orelse return error.AllocatorRequired;
        const work = try mat.ColMajorMatrix(T).alloc(allocator, wr, 1);
        defer work.free(allocator);
        var i: usize = 0;
        while (i < wr) : (i += 1) work.set(i, 0, x.get(i));
        var rhs = Rhs(T){ .mat = denseMut(T, work) };
        try solveCore(F, self, ws, &rhs, opts.allocator, opts.threads);
        i = 0;
        while (i < wr) : (i += 1) x.set(i, work.get(i, 0));
    } else {
        if (comptime !isMatrixLike(X)) @compileError("ldiv right-hand side must be a matrix or vector, got " ++ @typeName(X));
        if (comptime mat.kindOf(X) != .dense or !X.is_mutable)
            @compileError("ldiv right-hand side must be a mutable dense matrix or vector, got " ++ @typeName(X));
        checkScalar(T, X, "ldiv right-hand side");
        try validateMatrix(x);
        if (x.rows != wr) return error.DimensionMismatch;
        var rhs = Rhs(T){ .mat = denseMut(T, x) };
        try solveCore(F, self, ws, &rhs, opts.allocator, opts.threads);
    }
}

// ---------------------------------------------------------------------------
// Factor types
// ---------------------------------------------------------------------------

/// Cholesky factor of a symmetric positive-definite matrix (`A = L*L^H`).
pub fn CholeskyFactor(comptime T: type) type {
    const B = jabr.Blas3(T);
    return struct {
        /// Lower-triangular factor storage (`n x n`, column-major).
        data: mat.ColMajorMatrix(T),
        /// 0 on success, else the 1-based failed pivot (with `check = false`).
        info: usize = 0,
        /// Stored factor triangle (always `.lower`).
        uplo: Uplo = .lower,

        pub const Scalar = T;
        pub const kind: FactorKind = .cholesky;

        const Self = @This();
        const Workspace = B.Workspace;

        /// Logical dimensions `{ n, n }`.
        pub fn size(self: Self) [2]usize {
            return .{ self.data.rows, self.data.cols };
        }
        /// Whether the factorization completed successfully.
        pub fn issuccess(self: Self) bool {
            return self.info == 0;
        }
        /// Compact factor storage.
        pub fn factors(self: Self) mat.ConstMatrix(T, .col_major) {
            return self.data.asConst();
        }
        /// Zero-copy lower-triangular factor `L`.
        pub fn L(self: Self) mat.Triangular(T, .col_major) {
            return self.data.asConst().lower();
        }
        /// Zero-copy upper-triangular factor `U = L^H`.
        pub fn U(self: Self) mat.Triangular(T, .row_major) {
            return self.L().adjoint();
        }
        /// Solve `A X = B` in place (`X` is a mutable matrix or vector).
        pub fn ldiv(self: Self, ws: *Workspace, x: anytype, opts: FactorSolveOptions) Error!void {
            return ldivInPlace(Self, self, ws, x, opts);
        }
        /// Allocating solve: returns `A \ b` as a vector or column-major matrix.
        pub fn solve(self: Self, ws: *Workspace, allocator: std.mem.Allocator, b: anytype, opts: FactorSolveOptions) Error!SolveResult(T, @TypeOf(b)) {
            return solveAlloc(Self, self, ws, allocator, b, opts);
        }
        /// Reconstruct `L * L^H` (or `L * L^T`) as a column-major matrix.
        pub fn reconstruct(self: Self, allocator: std.mem.Allocator) Error!mat.ColMajorMatrix(T) {
            return reconstructFactor(Self, self, allocator);
        }
        /// Determinant of the factored matrix.
        pub fn det(self: Self) Error!T {
            return detFactor(Self, self);
        }
        /// Release factor storage allocated by the constructor.
        pub fn free(self: Self, allocator: std.mem.Allocator) void {
            self.data.free(allocator);
        }
    };
}

/// Bunch-Kaufman or unpivoted `L*D*L^H` factorization.
pub fn LdltFactor(comptime T: type) type {
    const B = jabr.Blas3(T);
    return struct {
        /// Unit-lower factor storage (`n x n`, column-major).
        Lmat: mat.ColMajorMatrix(T),
        /// Block-diagonal D storage (`n x n`, column-major; zero outside blocks).
        Dmat: mat.ColMajorMatrix(T),
        /// 0-based permutation: `A[p, p] = L * D * L^H`.
        p: []usize,
        /// `block2[k]` marks the first row of a 2x2 block.
        block2: []bool,
        /// 0 on success, else the 1-based failed pivot.
        info: usize = 0,
        /// Input triangle read (`.lower` or `.upper`).
        uplo: Uplo = .upper,
        /// Hermitian (`true`) or complex-symmetric (`false`) semantics.
        herm: bool = true,
        /// Bunch-Kaufman pivoting: a failed pivot then means a singular
        /// matrix (a zero pivot column); without pivoting it does not.
        pivoted: bool = true,

        pub const Scalar = T;
        pub const kind: FactorKind = .ldlt;

        const Self = @This();
        const Workspace = B.Workspace;

        pub fn size(self: Self) [2]usize {
            return .{ self.Lmat.rows, self.Lmat.cols };
        }
        pub fn issuccess(self: Self) bool {
            return self.info == 0;
        }
        /// Zero-copy unit-lower triangular factor `L`.
        pub fn L(self: Self) mat.Triangular(T, .col_major) {
            return self.Lmat.asConst().unitLower();
        }
        /// Zero-copy block-diagonal factor `D`.
        pub fn D(self: Self) mat.ConstMatrix(T, .col_major) {
            return self.Dmat.asConst();
        }
        pub fn ldiv(self: Self, ws: *Workspace, x: anytype, opts: FactorSolveOptions) Error!void {
            return ldivInPlace(Self, self, ws, x, opts);
        }
        pub fn solve(self: Self, ws: *Workspace, allocator: std.mem.Allocator, b: anytype, opts: FactorSolveOptions) Error!SolveResult(T, @TypeOf(b)) {
            return solveAlloc(Self, self, ws, allocator, b, opts);
        }
        pub fn reconstruct(self: Self, allocator: std.mem.Allocator) Error!mat.ColMajorMatrix(T) {
            return reconstructFactor(Self, self, allocator);
        }
        pub fn det(self: Self) Error!T {
            return detFactor(Self, self);
        }
        pub fn free(self: Self, allocator: std.mem.Allocator) void {
            self.Lmat.free(allocator);
            self.Dmat.free(allocator);
            allocator.free(self.p);
            allocator.free(self.block2);
        }
    };
}

/// LU factorization with partial pivoting (`A[p, :] = L * U`).
pub fn LuFactor(comptime T: type) type {
    const B = jabr.Blas3(T);
    return struct {
        /// Compact `L\U` storage (`m x n`, column-major).
        data: mat.ColMajorMatrix(T),
        /// 0-based row permutation: row `i` of the factor comes from row `p[i]`.
        p: []usize,
        /// 0-based row swaps performed at each step.
        ipiv: []usize,
        m: usize,
        n: usize,
        info: usize = 0,

        pub const Scalar = T;
        pub const kind: FactorKind = .lu;

        const Self = @This();
        const Workspace = B.Workspace;

        pub fn size(self: Self) [2]usize {
            return .{ self.m, self.n };
        }
        pub fn issuccess(self: Self) bool {
            return self.info == 0;
        }
        pub fn factors(self: Self) mat.ConstMatrix(T, .col_major) {
            return self.data.asConst();
        }
        /// Zero-copy unit-lower triangular factor `L` (`m x min(m,n)`).
        pub fn L(self: Self) mat.Triangular(T, .col_major) {
            const k = @min(self.m, self.n);
            const parent = mat.ConstMatrix(T, .col_major).initWithLd(self.data.data, self.m, k, self.data.ld) catch unreachable;
            return parent.unitLower();
        }
        /// Zero-copy upper-triangular factor `U` (`min(m,n) x n`).
        pub fn U(self: Self) mat.Triangular(T, .col_major) {
            const k = @min(self.m, self.n);
            const parent = mat.ConstMatrix(T, .col_major).initWithLd(self.data.data, k, self.n, self.data.ld) catch unreachable;
            return parent.upper();
        }
        pub fn ldiv(self: Self, ws: *Workspace, x: anytype, opts: FactorSolveOptions) Error!void {
            return ldivInPlace(Self, self, ws, x, opts);
        }
        pub fn solve(self: Self, ws: *Workspace, allocator: std.mem.Allocator, b: anytype, opts: FactorSolveOptions) Error!SolveResult(T, @TypeOf(b)) {
            return solveAlloc(Self, self, ws, allocator, b, opts);
        }
        pub fn reconstruct(self: Self, allocator: std.mem.Allocator) Error!mat.ColMajorMatrix(T) {
            return reconstructFactor(Self, self, allocator);
        }
        pub fn det(self: Self) Error!T {
            return detFactor(Self, self);
        }
        pub fn free(self: Self, allocator: std.mem.Allocator) void {
            self.data.free(allocator);
            allocator.free(self.p);
            allocator.free(self.ipiv);
        }
    };
}

/// Householder QR factorization (`A[:, p] = Q * R`).
pub fn QrFactor(comptime T: type) type {
    const B = jabr.Blas3(T);
    return struct {
        /// Compact reflector/R storage (`m x n`, column-major).
        data: mat.ColMajorMatrix(T),
        /// Householder scale factors (`min(m, n)`).
        tau: []T,
        /// 0-based column permutation `p[j]` (identity when unpivoted).
        p: []usize,
        m: usize,
        n: usize,
        full: bool = false,
        pivoted: bool = false,
        info: usize = 0,

        pub const Scalar = T;
        pub const kind: FactorKind = .qr;

        const Self = @This();
        const Workspace = B.Workspace;

        pub fn size(self: Self) [2]usize {
            return .{ self.m, self.n };
        }
        pub fn issuccess(self: Self) bool {
            return self.info == 0;
        }
        pub fn factors(self: Self) mat.ConstMatrix(T, .col_major) {
            return self.data.asConst();
        }
        /// Zero-copy upper-triangular factor `R` (`min(m,n) x n`).
        pub fn R(self: Self) mat.Triangular(T, .col_major) {
            const k = @min(self.m, self.n);
            const parent = mat.ConstMatrix(T, .col_major).initWithLd(self.data.data, k, self.n, self.data.ld) catch unreachable;
            return parent.upper();
        }
        /// Materialize `Q` (`m x m` when `full`, else `m x min(m,n)`).
        pub fn Q(self: Self, allocator: std.mem.Allocator) Error!mat.ColMajorMatrix(T) {
            return qrQ(Self, self, allocator, self.full);
        }
        /// Least-squares solve in place: `x` has `m` rows holding `b`; the
        /// solution is written to its leading `n` rows.
        pub fn ldiv(self: Self, ws: *Workspace, x: anytype, opts: FactorSolveOptions) Error!void {
            return ldivInPlace(Self, self, ws, x, opts);
        }
        pub fn solve(self: Self, ws: *Workspace, allocator: std.mem.Allocator, b: anytype, opts: FactorSolveOptions) Error!SolveResult(T, @TypeOf(b)) {
            return solveAlloc(Self, self, ws, allocator, b, opts);
        }
        pub fn reconstruct(self: Self, allocator: std.mem.Allocator) Error!mat.ColMajorMatrix(T) {
            return reconstructFactor(Self, self, allocator);
        }
        pub fn det(self: Self) Error!T {
            return detFactor(Self, self);
        }
        pub fn free(self: Self, allocator: std.mem.Allocator) void {
            self.data.free(allocator);
            allocator.free(self.tau);
            allocator.free(self.p);
        }
    };
}

/// LQ factorization (`A = L * Q`) computed from the QR of the adjoint.
pub fn LqFactor(comptime T: type) type {
    const B = jabr.Blas3(T);
    const Qr = QrFactor(T);
    return struct {
        /// QR factorization of `A^H` (`n x m`).
        qr: Qr,
        m: usize,
        n: usize,

        pub const Scalar = T;
        pub const kind: FactorKind = .lq;

        const Self = @This();
        const Workspace = B.Workspace;

        pub fn size(self: Self) [2]usize {
            return .{ self.m, self.n };
        }
        pub fn issuccess(self: Self) bool {
            return self.qr.info == 0;
        }
        pub fn factors(self: Self) mat.ConstMatrix(T, .col_major) {
            return self.qr.factors();
        }
        /// Zero-copy lower-trapezoidal factor `L = R^H` (`m x min(m,n)`).
        pub fn L(self: Self) mat.Triangular(T, .row_major) {
            const k = @min(self.m, self.n);
            const parent = mat.ConstMatrix(T, .col_major).initWithLd(self.qr.data.data, k, self.m, self.qr.data.ld) catch unreachable;
            return parent.upper().adjoint();
        }
        /// Materialize the `k x n` orthonormal factor `Q`, `k = min(m,n)`.
        pub fn Q(self: Self, allocator: std.mem.Allocator) Error!mat.ColMajorMatrix(T) {
            return lqQ(Self, self, allocator);
        }
        /// Minimum-norm solve in place: `x` has `n` rows with `b` in the
        /// leading `m`; the rows below are ignored on input and overwritten.
        pub fn ldiv(self: Self, ws: *Workspace, x: anytype, opts: FactorSolveOptions) Error!void {
            return ldivInPlace(Self, self, ws, x, opts);
        }
        pub fn solve(self: Self, ws: *Workspace, allocator: std.mem.Allocator, b: anytype, opts: FactorSolveOptions) Error!SolveResult(T, @TypeOf(b)) {
            return solveAlloc(Self, self, ws, allocator, b, opts);
        }
        pub fn reconstruct(self: Self, allocator: std.mem.Allocator) Error!mat.ColMajorMatrix(T) {
            return reconstructFactor(Self, self, allocator);
        }
        pub fn det(self: Self) Error!T {
            return detFactor(Self, self);
        }
        pub fn free(self: Self, allocator: std.mem.Allocator) void {
            self.qr.free(allocator);
        }
    };
}

// ---------------------------------------------------------------------------
// Constructors
// ---------------------------------------------------------------------------

/// Dense Cholesky factorization of `a`.
pub fn cholesky(comptime T: type, ws: *jabr.Blas3(T).Workspace, allocator: std.mem.Allocator, a: anytype, opts: CholeskyOptions) Error!CholeskyFactor(T) {
    var temp: ?mat.ColMajorMatrix(T) = null;
    defer if (temp) |m| m.free(allocator);
    const inp = try normalizeSym(T, allocator, a, opts.uplo, &temp);
    if (inp.ref.rows != inp.ref.cols) return error.DimensionMismatch;
    const n = inp.ref.rows;
    const f = try mat.ColMajorMatrix(T).alloc(allocator, n, n);
    errdefer f.free(allocator);
    var info: usize = 0;
    try raw.choleskyFactor(T, ws, inp.ref, denseMut(T, f), inp.upper, inp.herm, opts.check, opts.threads, &info);
    return .{ .data = f, .info = info, .uplo = .lower };
}

/// Dense `L*D*L^H` factorization; Bunch-Kaufman pivoting when `opts.pivot`.
pub fn ldlt(comptime T: type, ws: *jabr.Blas3(T).Workspace, allocator: std.mem.Allocator, a: anytype, opts: LdltOptions) Error!LdltFactor(T) {
    var temp: ?mat.ColMajorMatrix(T) = null;
    defer if (temp) |m| m.free(allocator);
    const inp = try normalizeSym(T, allocator, a, opts.uplo, &temp);
    if (inp.ref.rows != inp.ref.cols) return error.DimensionMismatch;
    const n = inp.ref.rows;
    const f = try mat.ColMajorMatrix(T).alloc(allocator, n, n);
    errdefer f.free(allocator);
    const D = try mat.ColMajorMatrix(T).alloc(allocator, n, n);
    errdefer D.free(allocator);
    const perm = try allocator.alloc(usize, n);
    errdefer allocator.free(perm);
    const blk8 = try allocator.alloc(u8, n);
    defer allocator.free(blk8);
    const blk = try allocator.alloc(bool, n);
    errdefer allocator.free(blk);
    var info: usize = 0;
    try raw.ldltFactor(T, .zero, ws, inp.ref, denseMut(T, f), denseMut(T, D), perm, blk8, inp.upper, inp.herm, opts.pivot, opts.check, opts.threads, &info);
    for (blk8, 0..) |v, i| blk[i] = v != 0;
    return .{
        .Lmat = f,
        .Dmat = D,
        .p = perm,
        .block2 = blk,
        .info = info,
        .uplo = if (inp.upper) .upper else .lower,
        .herm = inp.herm,
        .pivoted = opts.pivot,
    };
}

/// Alias for `ldlt` with pivoting enabled.
pub fn bunchkaufman(comptime T: type, ws: *jabr.Blas3(T).Workspace, allocator: std.mem.Allocator, a: anytype, opts: LdltOptions) Error!LdltFactor(T) {
    var o = opts;
    o.pivot = true;
    return ldlt(T, ws, allocator, a, o);
}

/// Dense LU factorization with partial pivoting.
pub fn lu(comptime T: type, ws: *jabr.Blas3(T).Workspace, allocator: std.mem.Allocator, a: anytype, opts: LuOptions) Error!LuFactor(T) {
    var temp: ?mat.ColMajorMatrix(T) = null;
    defer if (temp) |m| m.free(allocator);
    const ref = try normalizeDense(T, allocator, a, &temp);
    const m = ref.rows;
    const n = ref.cols;
    const kdim = @min(m, n);
    const f = try mat.ColMajorMatrix(T).alloc(allocator, m, n);
    errdefer f.free(allocator);
    const ipiv = try allocator.alloc(usize, kdim);
    errdefer allocator.free(ipiv);
    const p = try allocator.alloc(usize, m);
    errdefer allocator.free(p);
    var info: usize = 0;
    try raw.luFactor(T, .zero, ws, ref, denseMut(T, f), ipiv, opts.check, opts.threads, &info);
    for (0..m) |i| p[i] = i;
    for (0..kdim) |i| {
        const pivrow = ipiv[i];
        if (pivrow >= m) return error.InvalidArgument;
        const t = p[i];
        p[i] = p[pivrow];
        p[pivrow] = t;
    }
    return .{ .data = f, .p = p, .ipiv = ipiv, .m = m, .n = n, .info = info };
}

/// Dense Householder QR factorization.
pub fn qr(comptime T: type, ws: *jabr.Blas3(T).Workspace, allocator: std.mem.Allocator, a: anytype, opts: QrOptions) Error!QrFactor(T) {
    var temp: ?mat.ColMajorMatrix(T) = null;
    defer if (temp) |m| m.free(allocator);
    const ref = try normalizeDense(T, allocator, a, &temp);
    const m = ref.rows;
    const n = ref.cols;
    const kdim = @min(m, n);
    const f = try mat.ColMajorMatrix(T).alloc(allocator, m, n);
    errdefer f.free(allocator);
    const tau = try allocator.alloc(T, kdim);
    errdefer allocator.free(tau);
    @memset(tau, FactorOps(T).zero());
    const p = try allocator.alloc(usize, n);
    errdefer allocator.free(p);
    var info: usize = 0;
    try raw.qrFactor(T, .zero, ws, ref, denseMut(T, f), tau, p, opts.pivot, opts.threads, &info);
    return .{ .data = f, .tau = tau, .p = p, .m = m, .n = n, .full = opts.full, .pivoted = opts.pivot, .info = info };
}

/// Dense LQ factorization (`A = L * Q`) from the QR of `A^H`.
pub fn lq(comptime T: type, ws: *jabr.Blas3(T).Workspace, allocator: std.mem.Allocator, a: anytype, opts: LqOptions) Error!LqFactor(T) {
    const ops = FactorOps(T);
    var temp: ?mat.ColMajorMatrix(T) = null;
    defer if (temp) |m| m.free(allocator);
    const ref = try normalizeDense(T, allocator, a, &temp);
    const m = ref.rows;
    const n = ref.cols;
    // Build A^H (n x m, column-major) and factor it in place.
    const At = try mat.ColMajorMatrix(T).alloc(allocator, n, m);
    errdefer At.free(allocator);
    {
        const ldAt = At.ld;
        if (ref.layout == .row_major) {
            var j: usize = 0;
            while (j < m) : (j += 1) {
                const src = ref.ptr + j * ref.ld;
                const dst = At.data.ptr + j * ldAt;
                var i: usize = 0;
                while (i < n) : (i += 1) dst[i] = ops.conj(src[i]);
            }
        } else {
            // Blocked conjugate transpose, 32x32 tiles keep both source and
            // destination streams cache-resident.
            const B: usize = 32;
            var ib: usize = 0;
            while (ib < n) : (ib += B) {
                const ie = @min(ib + B, n);
                var jb: usize = 0;
                while (jb < m) : (jb += B) {
                    const je = @min(jb + B, m);
                    var j = jb;
                    while (j < je) : (j += 1) {
                        const src = ref.ptr + j + ib * ref.ld;
                        const dst = At.data.ptr + j * ldAt;
                        var i = ib;
                        while (i < ie) : (i += 1) {
                            dst[i] = ops.conj(src[(i - ib) * ref.ld]);
                        }
                    }
                }
            }
        }
    }
    const kdim = @min(n, m);
    const tau = try allocator.alloc(T, kdim);
    errdefer allocator.free(tau);
    @memset(tau, ops.zero());
    const p = try allocator.alloc(usize, m);
    errdefer allocator.free(p);
    var info: usize = 0;
    try raw.qrFactor(T, .zero, ws, denseRef(T, At), denseMut(T, At), tau, p, false, opts.threads, &info);
    return .{
        .qr = .{ .data = At, .tau = tau, .p = p, .m = n, .n = m, .full = false, .pivoted = false, .info = info },
        .m = m,
        .n = n,
    };
}

// ---------------------------------------------------------------------------
// Factor accessors, solves, reconstruction, determinants
// ---------------------------------------------------------------------------

fn qrQ(comptime F: type, self: F, allocator: std.mem.Allocator, full: bool) Error!mat.ColMajorMatrix(T_of(F)) {
    const T = F.Scalar;
    const ops = FactorOps(T);
    const m = self.m;
    const n = self.n;
    const kdim = @min(m, n);
    const cols = if (full) m else kdim;
    const Q = try mat.ColMajorMatrix(T).alloc(allocator, m, cols);
    errdefer Q.free(allocator);
    {
        var i: usize = 0;
        while (i < m) : (i += 1) {
            var j: usize = 0;
            while (j < cols) : (j += 1) Q.set(i, j, if (i == j) ops.one() else ops.zero());
        }
    }
    // Q = H_1 ... H_k * I: apply the reflectors in reverse order.
    var step: usize = kdim;
    while (step > 0) {
        step -= 1;
        applyReflector(T, self.data, step, self.tau[step], denseMut(T, Q));
    }
    return Q;
}

fn T_of(comptime F: type) type {
    return F.Scalar;
}

fn lqQ(comptime F: type, self: F, allocator: std.mem.Allocator) Error!mat.ColMajorMatrix(T_of(F)) {
    const T = F.Scalar;
    const ops = FactorOps(T);
    const Qt = try qrQ(QrFactor(T), self.qr, allocator, true);
    defer Qt.free(allocator);
    const qrows = @min(self.m, self.n);
    const Q = try mat.ColMajorMatrix(T).alloc(allocator, qrows, self.n);
    errdefer Q.free(allocator);
    var i: usize = 0;
    while (i < qrows) : (i += 1) {
        var j: usize = 0;
        while (j < self.n) : (j += 1) Q.set(i, j, ops.conj(Qt.get(j, i)));
    }
    return Q;
}

fn reconstructFactor(comptime F: type, self: F, allocator: std.mem.Allocator) Error!mat.ColMajorMatrix(T_of(F)) {
    const T = F.Scalar;
    const ops = FactorOps(T);
    switch (comptime F.kind) {
        .cholesky => {
            const n = self.data.rows;
            const out = try mat.ColMajorMatrix(T).alloc(allocator, n, n);
            errdefer out.free(allocator);
            const L = self.L();
            var j: usize = 0;
            while (j < n) : (j += 1) {
                var i: usize = 0;
                while (i < n) : (i += 1) {
                    var s = ops.zero();
                    const lim = @min(i, j) + 1;
                    var k: usize = 0;
                    while (k < lim) : (k += 1) {
                        s = ops.mulAdd(L.get(i, k), ops.conj(L.get(j, k)), s);
                    }
                    out.set(i, j, s);
                }
            }
            return out;
        },
        .ldlt => {
            const n = self.Lmat.rows;
            const out = try mat.ColMajorMatrix(T).alloc(allocator, n, n);
            errdefer out.free(allocator);
            const LD = try mat.ColMajorMatrix(T).alloc(allocator, n, n);
            defer LD.free(allocator);
            var i: usize = 0;
            while (i < n) : (i += 1) {
                var j: usize = 0;
                while (j < n) : (j += 1) {
                    var s = ops.zero();
                    var l: usize = 0;
                    while (l < n) : (l += 1) {
                        const liv = if (i == l) ops.one() else if (i > l) self.Lmat.get(i, l) else ops.zero();
                        if (!ops.isZero(liv)) s = ops.mulAdd(liv, self.Dmat.get(l, j), s);
                    }
                    LD.set(i, j, s);
                }
            }
            i = 0;
            while (i < n) : (i += 1) {
                var j: usize = 0;
                while (j < n) : (j += 1) {
                    var s = ops.zero();
                    var l: usize = 0;
                    while (l < n) : (l += 1) {
                        const ljv = if (j == l) ops.one() else if (j > l) self.Lmat.get(j, l) else ops.zero();
                        const adj = if (self.herm) ops.conj(ljv) else ljv;
                        if (!ops.isZero(adj)) s = ops.mulAdd(LD.get(i, l), adj, s);
                    }
                    out.set(self.p[i], self.p[j], s);
                }
            }
            return out;
        },
        .lu => {
            const m = self.m;
            const n = self.n;
            const kdim = @min(m, n);
            const out = try mat.ColMajorMatrix(T).alloc(allocator, m, n);
            errdefer out.free(allocator);
            const L = self.L();
            const U = self.U();
            var j: usize = 0;
            while (j < n) : (j += 1) {
                var i: usize = 0;
                while (i < m) : (i += 1) {
                    var s = ops.zero();
                    var l: usize = 0;
                    while (l < kdim) : (l += 1) s = ops.mulAdd(L.get(i, l), U.get(l, j), s);
                    out.set(self.p[i], j, s);
                }
            }
            return out;
        },
        .qr => {
            const m = self.m;
            const n = self.n;
            const kdim = @min(m, n);
            const Q = try qrQ(F, self, allocator, false);
            defer Q.free(allocator);
            const out = try mat.ColMajorMatrix(T).alloc(allocator, m, n);
            errdefer out.free(allocator);
            const R = self.R();
            var j: usize = 0;
            while (j < n) : (j += 1) {
                var i: usize = 0;
                while (i < m) : (i += 1) {
                    var s = ops.zero();
                    var l: usize = 0;
                    while (l < kdim) : (l += 1) s = ops.mulAdd(Q.get(i, l), R.get(l, j), s);
                    if (self.pivoted) out.set(i, self.p[j], s) else out.set(i, j, s);
                }
            }
            return out;
        },
        .lq => {
            const m = self.m;
            const n = self.n;
            const kdim = @min(m, n);
            const Q = try lqQ(F, self, allocator);
            defer Q.free(allocator);
            const out = try mat.ColMajorMatrix(T).alloc(allocator, m, n);
            errdefer out.free(allocator);
            const L = self.L();
            var j: usize = 0;
            while (j < n) : (j += 1) {
                var i: usize = 0;
                while (i < m) : (i += 1) {
                    var s = ops.zero();
                    var l: usize = 0;
                    while (l < kdim) : (l += 1) s = ops.mulAdd(L.get(i, l), Q.get(l, j), s);
                    out.set(i, j, s);
                }
            }
            return out;
        },
    }
}

fn detFactor(comptime F: type, self: F) Error!F.Scalar {
    const T = F.Scalar;
    const ops = FactorOps(T);
    switch (comptime F.kind) {
        .cholesky => {
            if (self.info != 0) return error.NotPositiveDefinite;
            var d = ops.one();
            var i: usize = 0;
            const n = self.data.rows;
            while (i < n) : (i += 1) d = ops.mul(d, self.data.get(i, i));
            return ops.mul(d, d);
        },
        .ldlt => {
            // A failed unpivoted factor is a partial factorization of a
            // matrix that need not be singular: its D does not give the
            // determinant. (A failed pivoted one has a zero pivot column, so
            // the matrix is singular and the product 0 is right.)
            if (self.info != 0 and !self.pivoted) return error.Singular;
            const n = self.Lmat.rows;
            var d = ops.one();
            var k: usize = 0;
            while (k < n) {
                if (self.block2[k]) {
                    const a = self.Dmat.get(k, k);
                    const c = self.Dmat.get(k + 1, k + 1);
                    const b1 = self.Dmat.get(k + 1, k);
                    const b2 = self.Dmat.get(k, k + 1);
                    d = ops.mul(d, ops.sub(ops.mul(a, c), ops.mul(b1, b2)));
                    k += 2;
                } else {
                    d = ops.mul(d, self.Dmat.get(k, k));
                    k += 1;
                }
            }
            return d;
        },
        .lu => {
            if (self.m != self.n) return error.DimensionMismatch;
            const n = self.n;
            var d = ops.one();
            var i: usize = 0;
            while (i < n) : (i += 1) d = ops.mul(d, self.data.get(i, i));
            if (permParity(self.p) == 1) d = ops.neg(d);
            return d;
        },
        .qr => {
            if (self.m != self.n) return error.DimensionMismatch;
            const n = self.n;
            var d = ops.one();
            var neg = false;
            var i: usize = 0;
            while (i < n) : (i += 1) {
                d = ops.mul(d, self.data.get(i, i));
                if (!ops.isZero(self.tau[i])) neg = !neg;
            }
            if (self.pivoted and permParity(self.p) == 1) neg = !neg;
            if (neg) d = ops.neg(d);
            return d;
        },
        .lq => {
            if (self.m != self.n) return error.DimensionMismatch;
            const n = self.n;
            const L = self.L();
            var d = ops.one();
            var neg = false;
            var i: usize = 0;
            while (i < n) : (i += 1) {
                d = ops.mul(d, L.get(i, i));
                if (!ops.isZero(self.qr.tau[i])) neg = !neg;
            }
            if (neg) d = ops.neg(d);
            return d;
        },
    }
}
