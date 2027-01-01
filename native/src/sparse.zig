//! Comptime-generic sparse direct factorizations.
//!
//! Matrices are compressed sparse columns with either 0-based or 1-based
//! indices selected at comptime (`IndexBase`).  All numeric operations go
//! through `FactorOps(T)`, so built-in floats, complex types and custom scalar
//! types implementing the scalar protocol share the same kernels.

const std = @import("std");
const builtin = @import("builtin");
const factor_ops = @import("factor_ops.zig");
const fact = @import("factorizations.zig");
const FactorOps = factor_ops.FactorOps;

pub const IndexBase = enum { zero, one };

pub inline fn encodeIndex(comptime base: IndexBase, i: usize) usize {
    return if (base == .one) i + 1 else i;
}

pub inline fn decodeIndex(comptime base: IndexBase, i: usize) usize {
    return if (base == .one) i - 1 else i;
}

pub fn SparseMatrixView(comptime T: type) type {
    return struct {
        rows: usize,
        cols: usize,
        colptr: []const usize,
        rowval: []const usize,
        nzval: []const T,
    };
}

pub fn SparseMatrix(comptime T: type) type {
    return struct {
        rows: usize,
        cols: usize,
        colptr: []usize,
        rowval: []usize,
        nzval: []T,

        pub fn deinit(self: *@This(), allocator: std.mem.Allocator) void {
            allocator.free(self.colptr);
            allocator.free(self.rowval);
            allocator.free(self.nzval);
            self.* = undefined;
        }

        pub fn view(self: *const @This()) SparseMatrixView(T) {
            return .{
                .rows = self.rows,
                .cols = self.cols,
                .colptr = self.colptr,
                .rowval = self.rowval,
                .nzval = self.nzval,
            };
        }
    };
}

fn realFromF64(comptime T: type, x: f64) T {
    const ops = FactorOps(T);
    const R = ops.RealScalar;
    return ops.fromReal(@as(R, @floatCast(x)));
}

fn validateCsc(comptime T: type, mat: SparseMatrixView(T), comptime base: IndexBase) !void {
    if (mat.colptr.len != mat.cols + 1) return error.DimensionMismatch;
    if (mat.rowval.len != mat.nzval.len) return error.DimensionMismatch;
    const zero = encodeIndex(base, 0);
    if (mat.cols > 0 or mat.rows > 0) {
        if (mat.colptr[0] != zero) return error.InvalidArgument;
    }
    var prev = mat.colptr[0];
    var j: usize = 0;
    while (j < mat.cols) : (j += 1) {
        const cs = mat.colptr[j];
        const ce = mat.colptr[j + 1];
        if (cs != prev or ce < cs) return error.InvalidArgument;
        prev = ce;
        var last_row: usize = 0;
        var first = true;
        var p = decodeIndex(base, cs);
        const pe = decodeIndex(base, ce);
        while (p < pe) : (p += 1) {
            if (p >= mat.rowval.len) return error.InvalidArgument;
            const r = decodeIndex(base, mat.rowval[p]);
            if (r >= mat.rows) return error.InvalidArgument;
            if (!first and r <= last_row) return error.InvalidArgument;
            last_row = r;
            first = false;
        }
    }
    if (mat.cols > 0 and decodeIndex(base, mat.colptr[mat.cols]) > mat.rowval.len)
        return error.InvalidArgument;
    if (mat.cols == 0 and decodeIndex(base, mat.colptr[0]) != 0) return error.InvalidArgument;
}

inline fn colStart(comptime base: IndexBase, cp: []const usize, j: usize) usize {
    return decodeIndex(base, cp[j]);
}
inline fn colEnd(comptime base: IndexBase, cp: []const usize, j: usize) usize {
    return decodeIndex(base, cp[j + 1]);
}

const Symbolic = struct {
    n: usize,
    parent: []usize,
    Lp: []usize,
    Li: []usize,

    fn deinit(self: *@This(), allocator: std.mem.Allocator) void {
        allocator.free(self.parent);
        allocator.free(self.Lp);
        allocator.free(self.Li);
        self.* = undefined;
    }
};

fn eliminationTree(allocator: std.mem.Allocator, n: usize, cp: []const usize, rv: []const usize, comptime base: IndexBase) ![]usize {
    const parent = try allocator.alloc(usize, n);
    errdefer allocator.free(parent);
    @memset(parent, n);
    const ancestor = try allocator.alloc(usize, n);
    defer allocator.free(ancestor);
    @memset(ancestor, n);
    var k: usize = 0;
    while (k < n) : (k += 1) {
        const ps = colStart(base, cp, k);
        const pe = colEnd(base, cp, k);
        var p = ps;
        while (p < pe) : (p += 1) {
            var i = decodeIndex(base, rv[p]);
            if (i >= k) continue;
            while (i < k and ancestor[i] != k) {
                const next = ancestor[i];
                ancestor[i] = k;
                if (next == n) parent[i] = k;
                i = next;
                if (i == n) break;
            }
        }
    }
    return parent;
}

fn symbolicFactor(comptime T: type, allocator: std.mem.Allocator, mat: SparseMatrixView(T), comptime base: IndexBase) !Symbolic {
    const n = mat.rows;
    if (n != mat.cols) return error.DimensionMismatch;
    const parent = try eliminationTree(allocator, n, mat.colptr, mat.rowval, base);
    errdefer allocator.free(parent);
    const head = try allocator.alloc(usize, n);
    defer allocator.free(head);
    @memset(head, n);
    const nextsib = try allocator.alloc(usize, n);
    defer allocator.free(nextsib);
    @memset(nextsib, n);
    var c = n;
    while (c > 0) {
        c -= 1;
        const par = parent[c];
        if (par < n) {
            nextsib[c] = head[par];
            head[par] = c;
        }
    }
    const marked = try allocator.alloc(usize, n);
    defer allocator.free(marked);
    @memset(marked, n);
    var stack: std.ArrayListUnmanaged(usize) = .empty;
    defer stack.deinit(allocator);
    var li: std.ArrayListUnmanaged(usize) = .empty;
    errdefer li.deinit(allocator);
    const lp = try allocator.alloc(usize, n + 1);
    errdefer allocator.free(lp);
    lp[0] = 0;
    var k: usize = 0;
    while (k < n) : (k += 1) {
        stack.clearRetainingCapacity();
        marked[k] = k;
        try stack.append(allocator, k);
        var p = colStart(base, mat.colptr, k);
        const pe = colEnd(base, mat.colptr, k);
        while (p < pe) : (p += 1) {
            const i = decodeIndex(base, mat.rowval[p]);
            if (i > k and marked[i] != k) {
                marked[i] = k;
                try stack.append(allocator, i);
            }
        }
        var ch = head[k];
        while (ch < n) {
            var q = lp[ch];
            while (q < lp[ch + 1]) : (q += 1) {
                const i = li.items[q];
                if (i > k and marked[i] != k) {
                    marked[i] = k;
                    try stack.append(allocator, i);
                }
            }
            ch = nextsib[ch];
        }
        std.mem.sort(usize, stack.items, {}, std.sort.asc(usize));
        try li.appendSlice(allocator, stack.items);
        lp[k + 1] = li.items.len;
    }
    const li_owned = try li.toOwnedSlice(allocator);
    return .{ .n = n, .parent = parent, .Lp = lp, .Li = li_owned };
}

fn allocIdentityPerm(allocator: std.mem.Allocator, n: usize, comptime base: IndexBase) ![]usize {
    const p = try allocator.alloc(usize, n);
    for (p, 0..) |*v, i| v.* = encodeIndex(base, i);
    return p;
}

fn checkSquareCsc(comptime T: type, mat: SparseMatrixView(T), comptime base: IndexBase) !usize {
    try validateCsc(T, mat, base);
    if (mat.rows != mat.cols) return error.DimensionMismatch;
    return mat.rows;
}

/// Full Hermitian matrix built from the lower triangle (diagonal included) of
/// a validated square CSC matrix; strictly-upper stored entries are ignored.
/// Cholesky/LDLT read only the lower triangle (like the native f64 backend),
/// while the symbolic analysis needs the mirrored upper pattern.
fn hermitianFromLower(comptime T: type, comptime base: IndexBase, allocator: std.mem.Allocator, mat: SparseMatrixView(T)) !SparseMatrix(T) {
    const ops = FactorOps(T);
    const n = mat.cols;
    // cnt[c] = entries of output column c (mirrors + diagonal + lower).
    const cp = try allocator.alloc(usize, n + 1);
    errdefer allocator.free(cp);
    @memset(cp, 0);
    var has_upper = false;
    var has_lower = false;
    for (0..n) |c| {
        var p = colStart(base, mat.colptr, c);
        const pe = colEnd(base, mat.colptr, c);
        while (p < pe) : (p += 1) {
            const r = decodeIndex(base, mat.rowval[p]);
            if (r < c) {
                has_upper = true;
                continue;
            }
            cp[c + 1] += 1;
            if (r > c) {
                has_lower = true;
                cp[r + 1] += 1;
            }
        }
    }
    // Only the lower triangle is read; an upper-only input would silently
    // factor its diagonal.
    if (has_upper and !has_lower) return error.InvalidArgument;
    for (1..n + 1) |i| cp[i] += cp[i - 1];
    const nnz = cp[n];
    const rv = try allocator.alloc(usize, nnz);
    errdefer allocator.free(rv);
    const xv = try allocator.alloc(T, nnz);
    errdefer allocator.free(xv);
    const fill = try allocator.dupe(usize, cp[0..n]);
    defer allocator.free(fill);
    // Mirrors first: source columns are visited in ascending order, so the
    // mirrored rows (< c) land ascending and before the diagonal/lower rows.
    for (0..n) |c| {
        var p = colStart(base, mat.colptr, c);
        const pe = colEnd(base, mat.colptr, c);
        while (p < pe) : (p += 1) {
            const r = decodeIndex(base, mat.rowval[p]);
            if (r <= c) continue;
            rv[fill[r]] = encodeIndex(base, c);
            xv[fill[r]] = ops.conj(mat.nzval[p]);
            fill[r] += 1;
        }
    }
    for (0..n) |c| {
        var p = colStart(base, mat.colptr, c);
        const pe = colEnd(base, mat.colptr, c);
        while (p < pe) : (p += 1) {
            const r = decodeIndex(base, mat.rowval[p]);
            if (r < c) continue;
            rv[fill[c]] = mat.rowval[p];
            xv[fill[c]] = mat.nzval[p];
            fill[c] += 1;
        }
    }
    for (cp) |*v| v.* = encodeIndex(base, v.*);
    return .{ .rows = n, .cols = n, .colptr = cp, .rowval = rv, .nzval = xv };
}

// ---------------------------------------------------------------------------
// Sparse Cholesky (simplicial left-looking)
// ---------------------------------------------------------------------------

pub fn CholeskyFactor(comptime T: type, comptime base: IndexBase) type {
    return struct {
        n: usize,
        Lp: []usize,
        Li: []usize,
        Lx: []T,
        p: []usize,
        /// `check = false` only: 1-based column of the first non-positive
        /// pivot (replaced by `sqrt(abs(d))`); 0 when every pivot was positive.
        info: usize = 0,

        pub fn deinit(self: *@This(), allocator: std.mem.Allocator) void {
            allocator.free(self.Lp);
            allocator.free(self.Li);
            allocator.free(self.Lx);
            allocator.free(self.p);
            self.* = undefined;
        }

        pub fn nnz(self: *const @This()) usize {
            return self.Lx.len;
        }

        pub fn solve(self: *const @This(), x: []T) !void {
            const ops = FactorOps(T);
            if (x.len != self.n) return error.DimensionMismatch;
            try forwardSolve(T, base, self.Lp, self.Li, self.Lx, x, false, false);
            try backwardSolveH(T, base, self.Lp, self.Li, self.Lx, x, false);
            _ = ops;
        }
    };
}

pub fn choleskyFactor(
    comptime T: type,
    comptime base: IndexBase,
    allocator: std.mem.Allocator,
    input: SparseMatrixView(T),
    check: bool,
) !CholeskyFactor(T, base) {
    const n = try checkSquareCsc(T, input, base);
    var full = try hermitianFromLower(T, base, allocator, input);
    defer full.deinit(allocator);
    const mat = full.view();
    const ops = FactorOps(T);
    const Rops = FactorOps(ops.RealScalar);
    var sym = try symbolicFactor(T, allocator, mat, base);
    defer sym.deinit(allocator);

    // Row-oriented view of the symbolic factor.
    const rowptr = try allocator.alloc(usize, n + 1);
    defer allocator.free(rowptr);
    @memset(rowptr, 0);
    for (sym.Li) |r| rowptr[r + 1] += 1;
    for (1..n + 1) |i| rowptr[i] += rowptr[i - 1];
    const nnzL = sym.Li.len;
    const rowcols = try allocator.alloc(usize, nnzL);
    defer allocator.free(rowcols);
    const rowpos = try allocator.alloc(usize, nnzL);
    defer allocator.free(rowpos);
    const fill = try allocator.dupe(usize, rowptr);
    defer allocator.free(fill);
    var j: usize = 0;
    while (j < n) : (j += 1) {
        var q = sym.Lp[j];
        while (q < sym.Lp[j + 1]) : (q += 1) {
            const r = sym.Li[q];
            const fp = fill[r];
            rowcols[fp] = j;
            rowpos[fp] = q;
            fill[r] = fp + 1;
        }
    }

    const Lx = try allocator.alloc(T, nnzL);
    errdefer allocator.free(Lx);
    const x = try allocator.alloc(T, n);
    defer allocator.free(x);
    @memset(x, ops.zero());

    var info: usize = 0;
    var k: usize = 0;
    while (k < n) : (k += 1) {
        var p = colStart(base, mat.colptr, k);
        const pe = colEnd(base, mat.colptr, k);
        while (p < pe) : (p += 1) {
            const i = decodeIndex(base, mat.rowval[p]);
            if (i >= k) x[i] = mat.nzval[p];
        }
        var q = rowptr[k];
        while (q < rowptr[k + 1]) : (q += 1) {
            const jj = rowcols[q];
            if (jj >= k) continue;
            const pstart = rowpos[q];
            const lkj = Lx[pstart];
            if (ops.isZero(lkj)) continue;
            const c = ops.mul(ops.conj(lkj), ops.one());
            var pp = pstart;
            while (pp < sym.Lp[jj + 1]) : (pp += 1) {
                const r = sym.Li[pp];
                x[r] = ops.sub(x[r], ops.mul(Lx[pp], c));
            }
        }
        const r_val = ops.realVal(x[k]);
        var d: ops.RealScalar = undefined;
        if (Rops.ltReal(Rops.zero(), r_val)) {
            d = Rops.sqrtVal(r_val);
        } else if (check) {
            return error.NotPositiveDefinite;
        } else {
            if (info == 0) info = k + 1;
            d = Rops.sqrtVal(Rops.absVal(r_val));
        }
        const df = ops.fromReal(d);
        var qq = sym.Lp[k];
        while (qq < sym.Lp[k + 1]) : (qq += 1) {
            const r = sym.Li[qq];
            if (r == k) {
                Lx[qq] = df;
            } else {
                Lx[qq] = ops.div(x[r], df);
            }
            x[r] = ops.zero();
        }
    }

    const Lp_out = try encodePointerArray(allocator, sym.Lp, base);
    errdefer allocator.free(Lp_out);
    const Li_out = try encodeIndexArray(allocator, sym.Li, base);
    errdefer allocator.free(Li_out);
    const p_out = try allocIdentityPerm(allocator, n, base);
    return .{ .n = n, .Lp = Lp_out, .Li = Li_out, .Lx = Lx, .p = p_out, .info = info };
}

fn encodePointerArray(allocator: std.mem.Allocator, src: []const usize, comptime base: IndexBase) ![]usize {
    const out = try allocator.alloc(usize, src.len);
    for (src, 0..) |v, i| out[i] = encodeIndex(base, v);
    return out;
}
fn encodeIndexArray(allocator: std.mem.Allocator, src: []const usize, comptime base: IndexBase) ![]usize {
    return encodePointerArray(allocator, src, base);
}

// ---------------------------------------------------------------------------
// Sparse LDLT (simplicial unpivoted)
// ---------------------------------------------------------------------------

pub fn LdltFactor(comptime T: type, comptime base: IndexBase) type {
    return struct {
        n: usize,
        Lp: []usize,
        Li: []usize,
        Lx: []T,
        D: []T,
        p: []usize,

        pub fn deinit(self: *@This(), allocator: std.mem.Allocator) void {
            allocator.free(self.Lp);
            allocator.free(self.Li);
            allocator.free(self.Lx);
            allocator.free(self.D);
            allocator.free(self.p);
            self.* = undefined;
        }

        pub fn nnz(self: *const @This()) usize {
            return self.Lx.len + self.n;
        }

        pub fn solve(self: *const @This(), x: []T) !void {
            const ops = FactorOps(T);
            if (x.len != self.n) return error.DimensionMismatch;
            try forwardSolve(T, base, self.Lp, self.Li, self.Lx, x, true, false);
            for (0..self.n) |i| {
                if (ops.isZero(self.D[i])) return error.Singular;
                x[i] = ops.div(x[i], self.D[i]);
            }
            try backwardSolveH(T, base, self.Lp, self.Li, self.Lx, x, true);
        }
    };
}

pub fn ldltFactor(
    comptime T: type,
    comptime base: IndexBase,
    allocator: std.mem.Allocator,
    input: SparseMatrixView(T),
) !LdltFactor(T, base) {
    const n = try checkSquareCsc(T, input, base);
    var full = try hermitianFromLower(T, base, allocator, input);
    defer full.deinit(allocator);
    const mat = full.view();
    const ops = FactorOps(T);
    var sym = try symbolicFactor(T, allocator, mat, base);
    defer sym.deinit(allocator);

    const rowptr = try allocator.alloc(usize, n + 1);
    defer allocator.free(rowptr);
    @memset(rowptr, 0);
    for (sym.Li) |r| rowptr[r + 1] += 1;
    for (1..n + 1) |i| rowptr[i] += rowptr[i - 1];
    const nnzL = sym.Li.len;
    const rowcols = try allocator.alloc(usize, nnzL);
    defer allocator.free(rowcols);
    const rowpos = try allocator.alloc(usize, nnzL);
    defer allocator.free(rowpos);
    const fill = try allocator.dupe(usize, rowptr);
    defer allocator.free(fill);
    var j: usize = 0;
    while (j < n) : (j += 1) {
        var q = sym.Lp[j];
        while (q < sym.Lp[j + 1]) : (q += 1) {
            const r = sym.Li[q];
            const fp = fill[r];
            rowcols[fp] = j;
            rowpos[fp] = q;
            fill[r] = fp + 1;
        }
    }

    const Lx = try allocator.alloc(T, nnzL);
    errdefer allocator.free(Lx);
    const D = try allocator.alloc(T, n);
    errdefer allocator.free(D);
    const x = try allocator.alloc(T, n);
    defer allocator.free(x);
    @memset(x, ops.zero());

    var k: usize = 0;
    while (k < n) : (k += 1) {
        var p = colStart(base, mat.colptr, k);
        const pe = colEnd(base, mat.colptr, k);
        while (p < pe) : (p += 1) {
            const i = decodeIndex(base, mat.rowval[p]);
            if (i >= k) x[i] = mat.nzval[p];
        }
        var q = rowptr[k];
        while (q < rowptr[k + 1]) : (q += 1) {
            const jj = rowcols[q];
            if (jj >= k) continue;
            const pstart = rowpos[q];
            const lkj = Lx[pstart];
            if (ops.isZero(lkj)) continue;
            const c = ops.mul(D[jj], ops.conj(lkj));
            var pp = pstart;
            while (pp < sym.Lp[jj + 1]) : (pp += 1) {
                const r = sym.Li[pp];
                x[r] = ops.sub(x[r], ops.mul(Lx[pp], c));
            }
        }
        const dreal = ops.realVal(x[k]);
        const dval = ops.fromReal(dreal);
        if (ops.isZero(dval)) return error.Singular;
        D[k] = dval;
        var qq = sym.Lp[k];
        while (qq < sym.Lp[k + 1]) : (qq += 1) {
            const r = sym.Li[qq];
            if (r == k) {
                Lx[qq] = ops.one();
            } else {
                Lx[qq] = ops.div(x[r], dval);
            }
            x[r] = ops.zero();
        }
    }

    const Lp_out = try encodePointerArray(allocator, sym.Lp, base);
    errdefer allocator.free(Lp_out);
    const Li_out = try encodeIndexArray(allocator, sym.Li, base);
    errdefer allocator.free(Li_out);
    const p_out = try allocIdentityPerm(allocator, n, base);
    return .{ .n = n, .Lp = Lp_out, .Li = Li_out, .Lx = Lx, .D = D, .p = p_out };
}

fn forwardSolve(comptime T: type, comptime base: IndexBase, lp: []const usize, li: []const usize, lx: []const T, x: []T, unit_diag: bool, trans: bool) !void {
    _ = trans;
    const ops = FactorOps(T);
    const n = x.len;
    var j: usize = 0;
    while (j < n) : (j += 1) {
        const s = colStart(base, lp, j);
        const e = colEnd(base, lp, j);
        if (!unit_diag) {
            var diag_pos: ?usize = null;
            var p = s;
            while (p < e) : (p += 1) {
                const r = decodeIndex(base, li[p]);
                if (r == j) {
                    diag_pos = p;
                    break;
                }
            }
            const dp = diag_pos orelse return error.InvalidArgument;
            if (ops.isZero(lx[dp])) return error.Singular;
            x[j] = ops.div(x[j], lx[dp]);
        }
        var p = s;
        while (p < e) : (p += 1) {
            const r = decodeIndex(base, li[p]);
            if (r <= j) continue;
            x[r] = ops.sub(x[r], ops.mul(lx[p], x[j]));
        }
    }
}

fn backwardSolveH(comptime T: type, comptime base: IndexBase, lp: []const usize, li: []const usize, lx: []const T, x: []T, unit_diag: bool) !void {
    const ops = FactorOps(T);
    const n = x.len;
    var jj: usize = n;
    while (jj > 0) {
        jj -= 1;
        const j = jj;
        const s = colStart(base, lp, j);
        const e = colEnd(base, lp, j);
        var acc = x[j];
        var diag_val: ?T = null;
        var p = s;
        while (p < e) : (p += 1) {
            const r = decodeIndex(base, li[p]);
            if (r > j) {
                acc = ops.sub(acc, ops.mul(ops.conj(lx[p]), x[r]));
            } else if (r == j) {
                diag_val = lx[p];
            }
        }
        if (!unit_diag) {
            const dv = diag_val orelse return error.InvalidArgument;
            if (ops.isZero(dv)) return error.Singular;
            acc = ops.div(acc, ops.conj(dv));
        }
        x[j] = acc;
    }
}

// ---------------------------------------------------------------------------
// Sparse LU (Gilbert-Peierls left-looking with partial pivoting)
// ---------------------------------------------------------------------------

pub fn LuFactor(comptime T: type, comptime base: IndexBase) type {
    _ = base;
    return struct {
        n: usize,
        Lp: []usize,
        Li: []usize,
        Lx: []T,
        Up: []usize,
        Ui: []usize,
        Ux: []T,
        p: []usize,
        ip: []usize,

        pub fn deinit(self: *@This(), allocator: std.mem.Allocator) void {
            allocator.free(self.Lp);
            allocator.free(self.Li);
            allocator.free(self.Lx);
            allocator.free(self.Up);
            allocator.free(self.Ui);
            allocator.free(self.Ux);
            allocator.free(self.p);
            allocator.free(self.ip);
            self.* = undefined;
        }
    };
}

pub fn luFactor(
    comptime T: type,
    comptime base: IndexBase,
    allocator: std.mem.Allocator,
    mat: SparseMatrixView(T),
) !LuFactor(T, base) {
    const n = try checkSquareCsc(T, mat, base);
    const ops = FactorOps(T);
    const zr = FactorOps(ops.RealScalar).zero();
    const zT = ops.zero();

    var Lp_l: std.ArrayListUnmanaged(usize) = .empty;
    errdefer Lp_l.deinit(allocator);
    var Li_l: std.ArrayListUnmanaged(usize) = .empty;
    errdefer Li_l.deinit(allocator);
    var Lx_l: std.ArrayListUnmanaged(T) = .empty;
    errdefer Lx_l.deinit(allocator);
    var Up_l: std.ArrayListUnmanaged(usize) = .empty;
    errdefer Up_l.deinit(allocator);
    var Ui_l: std.ArrayListUnmanaged(usize) = .empty;
    errdefer Ui_l.deinit(allocator);
    var Ux_l: std.ArrayListUnmanaged(T) = .empty;
    errdefer Ux_l.deinit(allocator);

    try Lp_l.append(allocator, 0);
    try Up_l.append(allocator, 0);

    const pinv = try allocator.alloc(usize, n);
    defer allocator.free(pinv);
    @memset(pinv, n);
    const p = try allocator.alloc(usize, n);
    defer allocator.free(p);
    const x = try allocator.alloc(T, n);
    defer allocator.free(x);
    @memset(x, zT);
    const marked = try allocator.alloc(usize, n);
    defer allocator.free(marked);
    @memset(marked, n);
    const stack = try allocator.alloc(usize, n);
    defer allocator.free(stack);
    const dfs = try allocator.alloc(usize, n);
    defer allocator.free(dfs);
    const dfs_pos = try allocator.alloc(usize, n);
    defer allocator.free(dfs_pos);
    const xmark = try allocator.alloc(usize, n);
    defer allocator.free(xmark);
    @memset(xmark, n);
    const pattern = try allocator.alloc(usize, n);
    defer allocator.free(pattern);

    var k: usize = 0;
    while (k < n) : (k += 1) {
        var np: usize = 0;
        var c = colStart(base, mat.colptr, k);
        const ce = colEnd(base, mat.colptr, k);
        while (c < ce) : (c += 1) {
            const i = decodeIndex(base, mat.rowval[c]);
            x[i] = ops.add(x[i], mat.nzval[c]);
            if (xmark[i] != k) {
                xmark[i] = k;
                pattern[np] = i;
                np += 1;
            }
        }
        var top: usize = n;
        c = colStart(base, mat.colptr, k);
        while (c < ce) : (c += 1) {
            const i = decodeIndex(base, mat.rowval[c]);
            if (pinv[i] != n) {
                top = gpReach(pinv[i], Lp_l.items, Li_l.items, pinv, marked, stack, dfs, dfs_pos, top, k);
            }
        }
        var j: usize = top;
        while (j < n) : (j += 1) {
            const J = stack[j];
            const pi = p[J];
            const xj = x[pi];
            if (ops.isZero(xj)) continue;
            const ls = Lp_l.items[J];
            const le = Lp_l.items[J + 1];
            var q = ls + 1;
            while (q < le) : (q += 1) {
                const r = Li_l.items[q];
                x[r] = ops.sub(x[r], ops.mul(Lx_l.items[q], xj));
                if (xmark[r] != k) {
                    xmark[r] = k;
                    pattern[np] = r;
                    np += 1;
                }
            }
        }
        var ipiv: ?usize = null;
        var amax = zr;
        var idx: usize = 0;
        while (idx < np) : (idx += 1) {
            const r = pattern[idx];
            if (pinv[r] != n) continue;
            const t = FactorOps(T).absVal(x[r]);
            if (FactorOps(ops.RealScalar).ltReal(amax, t)) {
                amax = t;
                ipiv = r;
            }
        }
        const pivrow = ipiv orelse return error.Singular;
        const pivot = x[pivrow];
        if (ops.isZero(pivot)) return error.Singular;
        pinv[pivrow] = k;
        p[k] = pivrow;
        try Li_l.append(allocator, pivrow);
        try Lx_l.append(allocator, ops.one());
        idx = 0;
        while (idx < np) : (idx += 1) {
            const r = pattern[idx];
            const v = x[r];
            if (ops.isZero(v)) continue;
            const pi = pinv[r];
            if (pi != n) {
                try Ui_l.append(allocator, pi);
                try Ux_l.append(allocator, v);
            } else {
                try Li_l.append(allocator, r);
                try Lx_l.append(allocator, ops.div(v, pivot));
            }
        }
        try Up_l.append(allocator, Ui_l.items.len);
        try Lp_l.append(allocator, Li_l.items.len);
        idx = 0;
        while (idx < np) : (idx += 1) x[pattern[idx]] = zT;
    }
    // convert L row indices to pivot order
    for (Li_l.items) |*r| r.* = pinv[r.*];

    const Lp_out = try encodePointerArray(allocator, Lp_l.items, base);
    errdefer allocator.free(Lp_out);
    const Li_out = try encodeIndexArray(allocator, Li_l.items, base);
    errdefer allocator.free(Li_out);
    const Lx_out = try Lx_l.toOwnedSlice(allocator);
    errdefer allocator.free(Lx_out);
    const Up_out = try encodePointerArray(allocator, Up_l.items, base);
    errdefer allocator.free(Up_out);
    const Ui_out = try encodeIndexArray(allocator, Ui_l.items, base);
    errdefer allocator.free(Ui_out);
    const Ux_out = try Ux_l.toOwnedSlice(allocator);
    errdefer allocator.free(Ux_out);
    // clearAndFree keeps the lists valid for the errdefers above.
    Lp_l.clearAndFree(allocator);
    Li_l.clearAndFree(allocator);
    Up_l.clearAndFree(allocator);
    Ui_l.clearAndFree(allocator);
    const p_out = try allocator.alloc(usize, n);
    errdefer allocator.free(p_out);
    for (p, 0..) |v, i| p_out[i] = encodeIndex(base, v);
    const ip_out = try allocator.alloc(usize, n);
    for (p, 0..) |v, i| ip_out[v] = encodeIndex(base, i);
    return .{
        .n = n,
        .Lp = Lp_out,
        .Li = Li_out,
        .Lx = Lx_out,
        .Up = Up_out,
        .Ui = Ui_out,
        .Ux = Ux_out,
        .p = p_out,
        .ip = ip_out,
    };
}

/// Depth-first reach from column J of the partial L (Gilbert-Peierls). Uses
/// an explicit stack (`dfs`/`dfs_pos`) so deep elimination chains cannot
/// overflow the native call stack. Finished columns are pushed onto
/// `stack[top..]` in topological order.
fn gpReach(J: usize, Lp: []const usize, Li: []const usize, pinv: []const usize, marked: []usize, stack: []usize, dfs: []usize, dfs_pos: []usize, top_in: usize, k: usize) usize {
    if (marked[J] == k) return top_in;
    var top = top_in;
    var depth: usize = 0;
    dfs[0] = J;
    marked[J] = k;
    dfs_pos[0] = Lp[J] + 1;
    while (true) {
        const col = dfs[depth];
        var q = dfs_pos[depth];
        var descended = false;
        while (q < Lp[col + 1]) : (q += 1) {
            const r = Li[q];
            const child = pinv[r];
            if (child == pinv.len or marked[child] == k) continue;
            dfs_pos[depth] = q + 1;
            depth += 1;
            dfs[depth] = child;
            marked[child] = k;
            dfs_pos[depth] = Lp[child] + 1;
            descended = true;
            break;
        }
        if (descended) continue;
        top -= 1;
        stack[top] = col;
        if (depth == 0) break;
        depth -= 1;
    }
    return top;
}

// Public solve helpers for LU factors (permuted row convention).
pub fn luSolve(
    comptime T: type,
    comptime base: IndexBase,
    f: *const LuFactor(T, base),
    b: []const T,
    x: []T,
) !void {
    const ops = FactorOps(T);
    if (b.len != f.n or x.len != f.n) return error.DimensionMismatch;
    // gather permuted RHS: y[i] = b[p[i]]
    for (0..f.n) |i| {
        const pi = decodeIndex(base, f.p[i]);
        x[i] = b[pi];
    }
    try forwardSolve(T, base, f.Lp, f.Li, f.Lx, x, true, false);
    // upper solve (column-oriented): solve x[j], then update earlier rows.
    var jj: usize = f.n;
    while (jj > 0) {
        jj -= 1;
        const j = jj;
        const s = colStart(base, f.Up, j);
        const e = colEnd(base, f.Up, j);
        var diag_val: ?T = null;
        var p = s;
        while (p < e) : (p += 1) {
            const r = decodeIndex(base, f.Ui[p]);
            if (r == j) {
                diag_val = f.Ux[p];
                break;
            }
        }
        const dv = diag_val orelse return error.InvalidArgument;
        if (ops.isZero(dv)) return error.Singular;
        x[j] = ops.div(x[j], dv);
        p = s;
        while (p < e) : (p += 1) {
            const r = decodeIndex(base, f.Ui[p]);
            if (r < j) x[r] = ops.sub(x[r], ops.mul(f.Ux[p], x[j]));
        }
    }
}

// ---------------------------------------------------------------------------
// Sparse Householder QR (generic scalar, natural column ordering)
// ---------------------------------------------------------------------------

pub fn QrFactor(comptime T: type, comptime base: IndexBase) type {
    return struct {
        m: usize,
        n: usize,
        Vp: []usize,
        Vi: []usize,
        Vx: []T,
        tau: []T,
        Rp: []usize,
        Ri: []usize,
        Rx: []T,

        pub fn deinit(self: *@This(), allocator: std.mem.Allocator) void {
            allocator.free(self.Vp);
            allocator.free(self.Vi);
            allocator.free(self.Vx);
            allocator.free(self.tau);
            allocator.free(self.Rp);
            allocator.free(self.Ri);
            allocator.free(self.Rx);
            self.* = undefined;
        }

        pub fn solve(self: *const @This(), allocator: std.mem.Allocator, b: []const T, x: []T) !void {
            const ops = FactorOps(T);
            if (b.len != self.m or x.len != self.n) return error.DimensionMismatch;
            const y = try allocator.alloc(T, self.m);
            defer allocator.free(y);
            @memcpy(y, b);
            // Q^H b = H_0 ... H_{k-1} b? Q = H_0 H_1 ...; apply H_0 first then ...
            var j: usize = 0;
            while (j < self.n) : (j += 1) {
                const s = colStart(base, self.Vp, j);
                const e = colEnd(base, self.Vp, j);
                var dot = ops.zero();
                var p = s;
                while (p < e) : (p += 1) {
                    const r = decodeIndex(base, self.Vi[p]);
                    dot = ops.add(dot, ops.mul(ops.conj(self.Vx[p]), y[r]));
                }
                dot = ops.mul(ops.conj(self.tau[j]), dot);
                if (!ops.isZero(dot)) {
                    p = s;
                    while (p < e) : (p += 1) {
                        const r = decodeIndex(base, self.Vi[p]);
                        y[r] = ops.sub(y[r], ops.mul(self.Vx[p], dot));
                    }
                }
            }
            // back substitution R x = y[0:n], column-oriented
            var jj: usize = self.n;
            while (jj > 0) {
                jj -= 1;
                const col = jj;
                const s = colStart(base, self.Rp, col);
                const e = colEnd(base, self.Rp, col);
                var diag_val: ?T = null;
                var p = s;
                while (p < e) : (p += 1) {
                    const r = decodeIndex(base, self.Ri[p]);
                    if (r == col) {
                        diag_val = self.Rx[p];
                        break;
                    }
                }
                const dv = diag_val orelse return error.InvalidArgument;
                if (ops.isZero(dv)) return error.Singular;
                x[col] = ops.div(y[col], dv);
                p = s;
                while (p < e) : (p += 1) {
                    const r = decodeIndex(base, self.Ri[p]);
                    if (r < col) y[r] = ops.sub(y[r], ops.mul(self.Rx[p], x[col]));
                }
            }
        }
    };
}

pub fn qrFactor(
    comptime T: type,
    comptime base: IndexBase,
    allocator: std.mem.Allocator,
    mat: SparseMatrixView(T),
) !QrFactor(T, base) {
    const ops = FactorOps(T);
    try validateCsc(T, mat, base);
    const m = mat.rows;
    const n = mat.cols;
    if (m < n) return error.DimensionMismatch;
    var Vp_l: std.ArrayListUnmanaged(usize) = .empty;
    errdefer Vp_l.deinit(allocator);
    var Vi_l: std.ArrayListUnmanaged(usize) = .empty;
    errdefer Vi_l.deinit(allocator);
    var Vx_l: std.ArrayListUnmanaged(T) = .empty;
    errdefer Vx_l.deinit(allocator);
    var Rp_l: std.ArrayListUnmanaged(usize) = .empty;
    errdefer Rp_l.deinit(allocator);
    var Ri_l: std.ArrayListUnmanaged(usize) = .empty;
    errdefer Ri_l.deinit(allocator);
    var Rx_l: std.ArrayListUnmanaged(T) = .empty;
    errdefer Rx_l.deinit(allocator);
    const tau = try allocator.alloc(T, n);
    errdefer allocator.free(tau);
    try Vp_l.append(allocator, 0);
    try Rp_l.append(allocator, 0);
    const x = try allocator.alloc(T, m);
    defer allocator.free(x);

    var k: usize = 0;
    while (k < n) : (k += 1) {
        @memset(x, ops.zero());
        var p = colStart(base, mat.colptr, k);
        const pe = colEnd(base, mat.colptr, k);
        while (p < pe) : (p += 1) {
            const r = decodeIndex(base, mat.rowval[p]);
            x[r] = ops.add(x[r], mat.nzval[p]);
        }
        // apply previous reflectors H_j to x
        var j: usize = 0;
        while (j < k) : (j += 1) {
            const vs = Vp_l.items[j];
            const ve = Vp_l.items[j + 1];
            var dot = ops.zero();
            var q = vs;
            while (q < ve) : (q += 1) {
                const r = Vi_l.items[q];
                dot = ops.add(dot, ops.mul(ops.conj(Vx_l.items[q]), x[r]));
            }
            dot = ops.mul(tau[j], dot);
            if (!ops.isZero(dot)) {
                q = vs;
                while (q < ve) : (q += 1) {
                    const r = Vi_l.items[q];
                    x[r] = ops.sub(x[r], ops.mul(Vx_l.items[q], dot));
                }
            }
        }
        // Store the upper part of R(:,k) before modifying x for the reflector.
        var rr: usize = 0;
        while (rr < k) : (rr += 1) {
            if (!ops.isZero(x[rr])) {
                try Ri_l.append(allocator, rr);
                try Rx_l.append(allocator, x[rr]);
            }
        }
        // compute scaled norm over x[k:m]
        const R = ops.RealScalar;
        const Rops = FactorOps(R);
        var scale = Rops.zero();
        var i: usize = k;
        while (i < m) : (i += 1) {
            const t = ops.absVal(x[i]);
            if (Rops.ltReal(scale, t)) scale = t;
        }
        var nrm = Rops.zero();
        if (!Rops.isZero(scale)) {
            // Divide when 1/scale would overflow (a column below floatMin):
            // multiplying by an infinite reciprocal made R[k,k] infinite.
            const tiny = if (comptime @typeInfo(R) == .float) scale < std.math.floatMin(R) else false;
            const invs = Rops.div(Rops.one(), scale);
            var ss = Rops.zero();
            i = k;
            while (i < m) : (i += 1) {
                const yv = if (tiny) ops.div(x[i], ops.fromReal(scale)) else ops.mul(x[i], ops.fromReal(invs));
                ss = Rops.add(ss, ops.abs2Real(yv));
            }
            nrm = Rops.mul(scale, Rops.sqrtVal(ss));
        }
        // An exactly zero column below the diagonal gives R[k,k] == 0: report
        // it at factor time like the native f64 path (the C ABI documents
        // `JABR_SINGULAR` from the constructor).
        if (Rops.isZero(nrm)) return error.Singular;
        var sigma: T = ops.zero();
        var tk: T = ops.zero();
        {
            const alpha = x[k];
            const mag = ops.absVal(alpha);
            if (Rops.isZero(mag)) {
                sigma = ops.fromReal(nrm);
            } else {
                const sign = fact.factUnitPhase(T, alpha, mag);
                sigma = ops.neg(ops.mul(sign, ops.fromReal(nrm)));
            }
            const beta = ops.sub(alpha, sigma);
            x[k] = ops.one();
            i = k + 1;
            while (i < m) : (i += 1) x[i] = ops.div(x[i], beta);
            var vv = Rops.one();
            i = k + 1;
            while (i < m) : (i += 1) vv = Rops.add(vv, ops.abs2Real(x[i]));
            const two = Rops.add(Rops.one(), Rops.one());
            const tau_r = Rops.div(two, vv);
            tk = ops.fromReal(tau_r);
        }
        tau[k] = tk;
        // R diagonal entry in column k.
        try Ri_l.append(allocator, k);
        try Rx_l.append(allocator, sigma);
        try Rp_l.append(allocator, Ri_l.items.len);
        // Store V column k (unit diagonal at row k + nonzero tail).
        x[k] = ops.one();
        i = k;
        while (i < m) : (i += 1) {
            const v = if (i == k) ops.one() else x[i];
            if (!ops.isZero(v)) {
                try Vi_l.append(allocator, i);
                try Vx_l.append(allocator, v);
            }
        }
        try Vp_l.append(allocator, Vi_l.items.len);
    }
    const Vp_out = try encodePointerArray(allocator, Vp_l.items, base);
    errdefer allocator.free(Vp_out);
    const Vi_out = try encodeIndexArray(allocator, Vi_l.items, base);
    errdefer allocator.free(Vi_out);
    const Rp_out = try encodePointerArray(allocator, Rp_l.items, base);
    errdefer allocator.free(Rp_out);
    const Ri_out = try encodeIndexArray(allocator, Ri_l.items, base);
    errdefer allocator.free(Ri_out);
    // clearAndFree keeps the lists valid for the errdefers above.
    Vp_l.clearAndFree(allocator);
    Vi_l.clearAndFree(allocator);
    Rp_l.clearAndFree(allocator);
    Ri_l.clearAndFree(allocator);
    const Vx_out = try Vx_l.toOwnedSlice(allocator);
    errdefer allocator.free(Vx_out);
    const Rx_out = try Rx_l.toOwnedSlice(allocator);
    return .{
        .m = m,
        .n = n,
        .Vp = Vp_out,
        .Vi = Vi_out,
        .Vx = Vx_out,
        .tau = tau,
        .Rp = Rp_out,
        .Ri = Ri_out,
        .Rx = Rx_out,
    };
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

const Quad = struct {
    v: f64,
    pub const Base = f64;
    pub fn zero() @This() {
        return .{ .v = 0 };
    }
    pub fn one() @This() {
        return .{ .v = 1 };
    }
    pub fn add(a: @This(), b: @This()) @This() {
        return .{ .v = a.v + b.v };
    }
    pub fn sub(a: @This(), b: @This()) @This() {
        return .{ .v = a.v - b.v };
    }
    pub fn mul(a: @This(), b: @This()) @This() {
        return .{ .v = a.v * b.v };
    }
    pub fn div(a: @This(), b: @This()) @This() {
        return .{ .v = a.v / b.v };
    }
    pub fn mulAdd(a: @This(), b: @This(), c: @This()) @This() {
        return .{ .v = a.v * b.v + c.v };
    }
    pub fn neg(a: @This()) @This() {
        return .{ .v = -a.v };
    }
    pub fn isZero(a: @This()) bool {
        return a.v == 0;
    }
    pub fn isOne(a: @This()) bool {
        return a.v == 1;
    }
    pub fn absVal(a: @This()) f64 {
        return @abs(a.v);
    }
    pub fn sqrtVal(a: f64) f64 {
        return @sqrt(a);
    }
    pub fn realVal(a: @This()) f64 {
        return a.v;
    }
    pub fn fromReal(a: f64) @This() {
        return .{ .v = a };
    }
    pub fn conj(a: @This()) @This() {
        return a;
    }
    pub fn realPart(a: @This()) @This() {
        return a;
    }
    pub fn lt(a: f64, b: f64) bool {
        return a < b;
    }
};

fn buildLaplacian(comptime T: type, comptime base: IndexBase, allocator: std.mem.Allocator, n: usize) !SparseMatrix(T) {
    const N = n * n;
    var I: std.ArrayListUnmanaged(usize) = .empty;
    defer I.deinit(allocator);
    var J: std.ArrayListUnmanaged(usize) = .empty;
    defer J.deinit(allocator);
    var V: std.ArrayListUnmanaged(T) = .empty;
    defer V.deinit(allocator);
    const ops = FactorOps(T);
    var jj0: usize = 0;
    while (jj0 < n) : (jj0 += 1) {
        var ii0: usize = 0;
        while (ii0 < n) : (ii0 += 1) {
            const k = jj0 * n + ii0;
            try I.append(allocator, k);
            try J.append(allocator, k);
            try V.append(allocator, realFromF64(T, 4));
            if (ii0 > 0) {
                try I.append(allocator, k);
                try J.append(allocator, k - 1);
                try V.append(allocator, ops.neg(ops.one()));
            }
            if (ii0 + 1 < n) {
                try I.append(allocator, k);
                try J.append(allocator, k + 1);
                try V.append(allocator, ops.neg(ops.one()));
            }
            if (jj0 > 0) {
                try I.append(allocator, k);
                try J.append(allocator, k - n);
                try V.append(allocator, ops.neg(ops.one()));
            }
            if (jj0 + 1 < n) {
                try I.append(allocator, k);
                try J.append(allocator, k + n);
                try V.append(allocator, ops.neg(ops.one()));
            }
        }
    }
    // sort triplets by (col, row) with simple insertion/counting via std.sort
    const Trip = struct { r: usize, c: usize, v: T };
    var trips = try allocator.alloc(Trip, I.items.len);
    defer allocator.free(trips);
    for (I.items, J.items, V.items, 0..) |r, c, v, idx| trips[idx] = .{ .r = r, .c = c, .v = v };
    std.mem.sort(Trip, trips, {}, struct {
        fn less(_: void, a: Trip, b: Trip) bool {
            if (a.c != b.c) return a.c < b.c;
            return a.r < b.r;
        }
    }.less);
    const cp = try allocator.alloc(usize, N + 1);
    errdefer allocator.free(cp);
    @memset(cp, 0);
    for (trips) |t| cp[t.c + 1] += 1;
    for (1..N + 1) |i| cp[i] += cp[i - 1];
    const rv = try allocator.alloc(usize, trips.len);
    errdefer allocator.free(rv);
    const xv = try allocator.alloc(T, trips.len);
    errdefer allocator.free(xv);
    // encode colptr/rowval in selected base
    for (0..N + 1) |i| cp[i] = encodeIndex(base, cp[i]);
    for (trips, 0..) |t, idx| {
        rv[idx] = encodeIndex(base, t.r);
        xv[idx] = t.v;
    }
    return .{ .rows = N, .cols = N, .colptr = cp, .rowval = rv, .nzval = xv };
}

test "sparse cholesky generic scalar and index bases" {
    if (@typeInfo(f64) != .float) return;
    const types = .{ f64, Quad };
    inline for (types) |T| {
        inline for (.{ IndexBase.zero, IndexBase.one }) |base| {
            const allocator = testing.allocator;
            var A = try buildLaplacian(T, base, allocator, 3);
            defer A.deinit(allocator);
            var F = try choleskyFactor(T, base, allocator, A.view(), true);
            defer F.deinit(allocator);
            const n = A.rows;
            var b = try allocator.alloc(T, n);
            defer allocator.free(b);
            var x = try allocator.alloc(T, n);
            defer allocator.free(x);
            const ops = FactorOps(T);
            for (0..n) |i| {
                b[i] = realFromF64(T, @floatFromInt(i + 1));
                x[i] = b[i];
            }
            try F.solve(x);
            // residual A*x - b via sparse matvec
            var maxerr: f64 = 0;
            for (0..n) |row| {
                var s = ops.zero();
                for (0..n) |col| {
                    const cs = decodeIndex(base, A.colptr[col]);
                    const ce = decodeIndex(base, A.colptr[col + 1]);
                    var p = cs;
                    while (p < ce) : (p += 1) {
                        if (decodeIndex(base, A.rowval[p]) == row) s = ops.add(s, ops.mul(A.nzval[p], x[col]));
                    }
                }
                const r = ops.absVal(ops.sub(s, b[row]));
                if (r > maxerr) maxerr = r;
            }
            try testing.expect(maxerr < 1e-10);
        }
    }
}

test "sparse ldlt lu qr f64 index bases" {
    if (@typeInfo(f64) != .float) return;
    inline for (.{ IndexBase.zero, IndexBase.one }) |base| {
        const allocator = testing.allocator;
        var A = try buildLaplacian(f64, base, allocator, 3);
        defer A.deinit(allocator);
        const n = 9;
        const b = [_]f64{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        // LDLT
        var Fl = try ldltFactor(f64, base, allocator, A.view());
        defer Fl.deinit(allocator);
        var x: [9]f64 = undefined;
        @memcpy(&x, &b);
        try Fl.solve(&x);
        var err: f64 = 0;
        for (0..n) |row| {
            var s: f64 = 4 * x[row];
            if (row >= 3) s -= x[row - 3];
            if (row + 3 < n) s -= x[row + 3];
            if (row % 3 > 0) s -= x[row - 1];
            if (row % 3 < 2) s -= x[row + 1];
            err = @max(err, @abs(s - b[row]));
        }
        try testing.expect(err < 1e-10);
        // LU
        var Flu = try luFactor(f64, base, allocator, A.view());
        defer Flu.deinit(allocator);
        var y: [9]f64 = undefined;
        try luSolve(f64, base, &Flu, &b, &y);
        try testing.expectApproxEqAbs(@as(f64, 0), y[0] - x[0], 1e-10);
        // QR
        var Fq = try qrFactor(f64, base, allocator, A.view());
        defer Fq.deinit(allocator);
        var z: [9]f64 = undefined;
        try Fq.solve(allocator, &b, &z);
        var qerr: f64 = 0;
        for (0..n) |row| {
            var s: f64 = 4 * z[row];
            if (row >= 3) s -= z[row - 3];
            if (row + 3 < n) s -= z[row + 3];
            if (row % 3 > 0) s -= z[row - 1];
            if (row % 3 < 2) s -= z[row + 1];
            qerr = @max(qerr, @abs(s - b[row]));
        }
        try testing.expect(qerr < 1e-10);
    }
}

test "sparse cholesky/ldlt read the lower triangle" {
    const allocator = testing.allocator;
    var A = try buildLaplacian(f64, .zero, allocator, 3);
    defer A.deinit(allocator);
    const n = A.rows;
    // Lower-triangle-only copy of A.
    var cp: [10]usize = undefined;
    var rv: [64]usize = undefined;
    var xv: [64]f64 = undefined;
    var k: usize = 0;
    cp[0] = 0;
    for (0..n) |j| {
        for (A.colptr[j]..A.colptr[j + 1]) |p| {
            if (A.rowval[p] < j) continue;
            rv[k] = A.rowval[p];
            xv[k] = A.nzval[p];
            k += 1;
        }
        cp[j + 1] = k;
    }
    const low = SparseMatrixView(f64){ .rows = n, .cols = n, .colptr = cp[0 .. n + 1], .rowval = rv[0..k], .nzval = xv[0..k] };
    const b = [_]f64{ 1, -2, 3, 0.5, 5, -6, 7, 8, 9 };
    var Fc = try choleskyFactor(f64, .zero, allocator, low, true);
    defer Fc.deinit(allocator);
    var Fl = try ldltFactor(f64, .zero, allocator, low);
    defer Fl.deinit(allocator);
    var Flu = try luFactor(f64, .zero, allocator, A.view());
    defer Flu.deinit(allocator);
    var xs: [3][9]f64 = .{ b, b, undefined };
    try Fc.solve(&xs[0]);
    try Fl.solve(&xs[1]);
    try luSolve(f64, .zero, &Flu, &b, &xs[2]);
    for (xs) |x| {
        for (0..n) |row| {
            var s: f64 = 0;
            for (0..n) |col| {
                for (A.colptr[col]..A.colptr[col + 1]) |p| {
                    if (A.rowval[p] == row) s += A.nzval[p] * x[col];
                }
            }
            try testing.expectApproxEqAbs(b[row], s, 1e-12);
        }
    }
}

test "sparse qr reports a zero R pivot at factor time" {
    const allocator = testing.allocator;
    // 3x2 with an empty second column: R[1,1] == 0.
    const cp = [_]usize{ 0, 2, 2 };
    const rv = [_]usize{ 0, 2 };
    const xv = [_]f64{ 1, 2 };
    const a = SparseMatrixView(f64){ .rows = 3, .cols = 2, .colptr = &cp, .rowval = &rv, .nzval = &xv };
    try testing.expectError(error.Singular, qrFactor(f64, .zero, allocator, a));
}

/// Dense column-major test matrices (`re`/`im`, `m×n`) converted to CSC for
/// the generic path (`T`) or the fastsparse f64 path, plus dense products.
const CrossCheck = struct {
    const C64 = @import("complex.zig").Complex(f64);
    const nmax = 24;

    fn scalar(comptime T: type, re: f64, im: f64) T {
        if (comptime T == C64 or T == @import("complex.zig").Complex(f32)) {
            return .{ .re = @floatCast(re), .im = @floatCast(im) };
        }
        return @floatCast(re);
    }

    fn parts(comptime T: type, z: T) [2]f64 {
        if (comptime @typeInfo(T) == .float) return .{ z, 0 };
        return .{ z.re, z.im };
    }

    /// CSC of the dense matrix; `lower` keeps only rows >= column.
    fn csc(comptime T: type, allocator: std.mem.Allocator, m: usize, n: usize, re: []const f64, im: []const f64, lower: bool) !SparseMatrix(T) {
        var nnz: usize = 0;
        for (0..n) |c| for (0..m) |r| {
            if ((re[r + c * m] != 0 or im[r + c * m] != 0) and (!lower or r >= c)) nnz += 1;
        };
        const cp = try allocator.alloc(usize, n + 1);
        errdefer allocator.free(cp);
        const rv = try allocator.alloc(usize, nnz);
        errdefer allocator.free(rv);
        const xv = try allocator.alloc(T, nnz);
        var k: usize = 0;
        cp[0] = 0;
        for (0..n) |c| {
            for (0..m) |r| {
                if ((re[r + c * m] != 0 or im[r + c * m] != 0) and (!lower or r >= c)) {
                    rv[k] = r;
                    xv[k] = scalar(T, re[r + c * m], im[r + c * m]);
                    k += 1;
                }
            }
            cp[c + 1] = k;
        }
        return .{ .rows = m, .cols = n, .colptr = cp, .rowval = rv, .nzval = xv };
    }

    /// Real `2m×2n` embedding [Re -Im; Im Re] of a complex matrix.
    fn embed(m: usize, n: usize, re: []const f64, im: []const f64, out: []f64) void {
        const mm = 2 * m;
        for (0..n) |c| for (0..m) |r| {
            const a = re[r + c * m];
            const b = im[r + c * m];
            out[r + c * mm] = a;
            out[(r + m) + c * mm] = b;
            out[r + (c + n) * mm] = -b;
            out[(r + m) + (c + n) * mm] = a;
        };
    }

    /// Reference f64 solve: the fastsparse backend of the C ABI when libc is
    /// linked (`zig test -lc`), else the generic f64 path (the complex
    /// results are then still checked against their real embedding).
    fn refSolve(comptime kind: enum { lu, chol, ldlt, qr }, a: *const SparseMatrix(f64), b: []const f64, x: []f64) !void {
        if (comptime builtin.link_libc) {
            const fastapi = @import("fastsparse/api.zig");
            const fa = std.heap.c_allocator;
            const v: fastapi.View = .{ .rows = a.rows, .cols = a.cols, .colptr = a.colptr, .rowval = a.rowval, .nzval = a.nzval };
            var f = try switch (kind) {
                .lu => fastapi.lu(fa, v),
                .chol => fastapi.cholesky(fa, v, true),
                .ldlt => fastapi.ldlt(fa, v),
                .qr => fastapi.qr(fa, v),
            };
            defer f.deinit();
            try f.solve(b, x);
        } else {
            const allocator = testing.allocator;
            switch (kind) {
                .lu => {
                    var f = try luFactor(f64, .zero, allocator, a.view());
                    defer f.deinit(allocator);
                    try luSolve(f64, .zero, &f, b, x);
                },
                .chol, .ldlt => {
                    @memcpy(x, b);
                    if (kind == .chol) {
                        var f = try choleskyFactor(f64, .zero, allocator, a.view(), true);
                        defer f.deinit(allocator);
                        try f.solve(x);
                    } else {
                        var f = try ldltFactor(f64, .zero, allocator, a.view());
                        defer f.deinit(allocator);
                        try f.solve(x);
                    }
                },
                .qr => {
                    var f = try qrFactor(f64, .zero, allocator, a.view());
                    defer f.deinit(allocator);
                    try f.solve(allocator, b, x);
                },
            }
        }
    }

    /// Random sparse dense-stored matrix with `density` fill.
    fn random(rnd: std.Random, m: usize, n: usize, density: f64, re: []f64, im: []f64, complex: bool) void {
        for (0..m * n) |k| {
            re[k] = 0;
            im[k] = 0;
            if (rnd.float(f64) < density) {
                re[k] = rnd.float(f64) * 2 - 1;
                if (complex) im[k] = rnd.float(f64) * 2 - 1;
            }
        }
    }

    /// out = Aᴴ·A + shift·I (`n×n`, from the `m×n` complex A).
    fn gram(m: usize, n: usize, re: []const f64, im: []const f64, shift: f64, ore: []f64, oim: []f64) void {
        for (0..n) |i| for (0..n) |j| {
            var sr: f64 = 0;
            var si: f64 = 0;
            for (0..m) |r| {
                // conj(A[r,i]) * A[r,j]
                const ar = re[r + i * m];
                const ai = -im[r + i * m];
                sr += ar * re[r + j * m] - ai * im[r + j * m];
                si += ar * im[r + j * m] + ai * re[r + j * m];
            }
            ore[i + j * n] = sr + (if (i == j) shift else 0);
            oim[i + j * n] = si;
        };
    }

    /// max |A·x - b| for the dense complex `m×n` A.
    fn residual(comptime T: type, m: usize, n: usize, re: []const f64, im: []const f64, x: []const T, b: []const T) f64 {
        var worst: f64 = 0;
        for (0..m) |r| {
            var sr: f64 = 0;
            var si: f64 = 0;
            for (0..n) |c| {
                const xv = parts(T, x[c]);
                sr += re[r + c * m] * xv[0] - im[r + c * m] * xv[1];
                si += re[r + c * m] * xv[1] + im[r + c * m] * xv[0];
            }
            const bv = parts(T, b[r]);
            worst = @max(worst, @max(@abs(sr - bv[0]), @abs(si - bv[1])));
        }
        return worst;
    }
};

test "sparse generic path: f64/f32/complex agree with the f64 reference and the real embedding" {
    const C64 = CrossCheck.C64;
    const C32 = @import("complex.zig").Complex(f32);
    const allocator = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xc0ffee);
    const rnd = prng.random();
    const nm = CrossCheck.nmax;
    var re: [4 * nm * nm]f64 = undefined;
    var im: [4 * nm * nm]f64 = undefined;
    var are: [4 * nm * nm]f64 = undefined;
    var aim: [4 * nm * nm]f64 = undefined;
    var emb: [4 * nm * nm]f64 = undefined;
    const zeros: [4 * nm * nm]f64 = @splat(0);
    var trial: usize = 0;
    while (trial < 40) : (trial += 1) {
        const n = rnd.intRangeAtMost(usize, 1, nm / 2);
        const m = n + rnd.intRangeAtMost(usize, 0, 4);
        // Right-hand sides (complex; the real runs use the real part).
        var bre: [2 * nm]f64 = undefined;
        var bim: [2 * nm]f64 = undefined;
        for (0..2 * nm) |k| {
            bre[k] = rnd.float(f64) * 2 - 1;
            bim[k] = rnd.float(f64) * 2 - 1;
        }
        var bz: [nm]C64 = undefined;
        for (0..nm) |k| bz[k] = .{ .re = bre[k], .im = bim[k] };
        var bemb: [2 * nm]f64 = undefined;

        // ---- LU: unsymmetric, zero diagonal, a hidden permutation keeps it
        // nonsingular so partial pivoting must leave the diagonal. ----
        CrossCheck.random(rnd, n, n, 0.3, &are, &aim, true);
        var perm: [nm]usize = undefined;
        for (0..n) |k| perm[k] = k;
        rnd.shuffle(usize, perm[0..n]);
        for (0..n) |k| {
            are[perm[k] + k * n] = 3 + rnd.float(f64);
            if (n > 1 and perm[k] != k) {
                are[k + k * n] = 0;
                aim[k + k * n] = 0;
            }
        }
        {
            var Ar = try CrossCheck.csc(f64, allocator, n, n, &are, &zeros, false);
            defer Ar.deinit(allocator);
            var Fg = try luFactor(f64, .zero, allocator, Ar.view());
            defer Fg.deinit(allocator);
            var xg: [nm]f64 = undefined;
            try luSolve(f64, .zero, &Fg, bre[0..n], xg[0..n]);
            var xf: [nm]f64 = undefined;
            try CrossCheck.refSolve(.lu, &Ar, bre[0..n], xf[0..n]);
            for (0..n) |k| try testing.expectApproxEqAbs(xf[k], xg[k], 1e-9 * (1 + @abs(xf[k])));
            // f32
            var A32 = try CrossCheck.csc(f32, allocator, n, n, &are, &zeros, false);
            defer A32.deinit(allocator);
            var F32 = try luFactor(f32, .zero, allocator, A32.view());
            defer F32.deinit(allocator);
            var b32: [nm]f32 = undefined;
            var x32: [nm]f32 = undefined;
            for (0..n) |k| b32[k] = @floatCast(bre[k]);
            try luSolve(f32, .zero, &F32, b32[0..n], x32[0..n]);
            for (0..n) |k| try testing.expectApproxEqAbs(xf[k], x32[k], 1e-2 * (1 + @abs(xf[k])));
            // complex: compare with the fast LU of the real embedding
            var Ac = try CrossCheck.csc(C64, allocator, n, n, &are, &aim, false);
            defer Ac.deinit(allocator);
            var Fc = try luFactor(C64, .zero, allocator, Ac.view());
            defer Fc.deinit(allocator);
            var xc: [nm]C64 = undefined;
            try luSolve(C64, .zero, &Fc, bz[0..n], xc[0..n]);
            CrossCheck.embed(n, n, &are, &aim, &emb);
            var Ae = try CrossCheck.csc(f64, allocator, 2 * n, 2 * n, &emb, &zeros, false);
            defer Ae.deinit(allocator);
            for (0..n) |k| {
                bemb[k] = bre[k];
                bemb[k + n] = bim[k];
            }
            var xe: [2 * nm]f64 = undefined;
            try CrossCheck.refSolve(.lu, &Ae, bemb[0 .. 2 * n], xe[0 .. 2 * n]);
            for (0..n) |k| {
                try testing.expectApproxEqAbs(xe[k], xc[k].re, 1e-8 * (1 + @abs(xe[k])));
                try testing.expectApproxEqAbs(xe[k + n], xc[k].im, 1e-8 * (1 + @abs(xe[k + n])));
            }
            // complex f32 residual
            var Ac32 = try CrossCheck.csc(C32, allocator, n, n, &are, &aim, false);
            defer Ac32.deinit(allocator);
            var Fc32 = try luFactor(C32, .zero, allocator, Ac32.view());
            defer Fc32.deinit(allocator);
            var bz32: [nm]C32 = undefined;
            var xz32: [nm]C32 = undefined;
            for (0..n) |k| bz32[k] = .{ .re = @floatCast(bre[k]), .im = @floatCast(bim[k]) };
            try luSolve(C32, .zero, &Fc32, bz32[0..n], xz32[0..n]);
            for (0..n) |k| {
                try testing.expectApproxEqAbs(xc[k].re, xz32[k].re, 1e-2 * (1 + @abs(xc[k].re)));
                try testing.expectApproxEqAbs(xc[k].im, xz32[k].im, 1e-2 * (1 + @abs(xc[k].im)));
            }
        }

        // ---- Cholesky / LDLᴴ on a Hermitian positive definite Aᴴ·A + I, and
        // unpivoted LDLᴴ on the quasi-definite [H Bᴴ; B -H]. ----
        CrossCheck.random(rnd, m, n, 0.35, &re, &im, true);
        var hre: [nm * nm]f64 = undefined;
        var him: [nm * nm]f64 = undefined;
        CrossCheck.gram(m, n, &re, &im, 1, &hre, &him);
        inline for (.{ false, true }) |indefinite| {
            const nn = if (indefinite) 2 * n else n;
            if (indefinite) {
                // [H Bᴴ; B -H] with B = the leading n×n block of the m×n A.
                for (0..nn * nn) |k| {
                    are[k] = 0;
                    aim[k] = 0;
                }
                for (0..n) |i| for (0..n) |j| {
                    are[i + j * nn] = hre[i + j * n];
                    aim[i + j * nn] = him[i + j * n];
                    are[(i + n) + (j + n) * nn] = -hre[i + j * n];
                    aim[(i + n) + (j + n) * nn] = -him[i + j * n];
                    are[(i + n) + j * nn] = re[i + j * m];
                    aim[(i + n) + j * nn] = im[i + j * m];
                    are[j + (i + n) * nn] = re[i + j * m];
                    aim[j + (i + n) * nn] = -im[i + j * m];
                };
            } else {
                @memcpy(are[0 .. n * n], hre[0 .. n * n]);
                @memcpy(aim[0 .. n * n], him[0 .. n * n]);
            }
            // real part only (symmetric), generic vs fast
            var Ar = try CrossCheck.csc(f64, allocator, nn, nn, &are, &zeros, true);
            defer Ar.deinit(allocator);
            var xf: [2 * nm]f64 = undefined;
            var xg: [2 * nm]f64 = undefined;
            if (!indefinite) {
                try CrossCheck.refSolve(.chol, &Ar, bre[0..nn], xf[0..nn]);
                var Fg = try choleskyFactor(f64, .zero, allocator, Ar.view(), true);
                defer Fg.deinit(allocator);
                @memcpy(xg[0..nn], bre[0..nn]);
                try Fg.solve(xg[0..nn]);
                for (0..nn) |k| try testing.expectApproxEqAbs(xf[k], xg[k], 1e-9 * (1 + @abs(xf[k])));
            }
            {
                try CrossCheck.refSolve(.ldlt, &Ar, bre[0..nn], xf[0..nn]);
                var Fg = try ldltFactor(f64, .zero, allocator, Ar.view());
                defer Fg.deinit(allocator);
                @memcpy(xg[0..nn], bre[0..nn]);
                try Fg.solve(xg[0..nn]);
                for (0..nn) |k| try testing.expectApproxEqAbs(xf[k], xg[k], 1e-8 * (1 + @abs(xf[k])));
                var A32 = try CrossCheck.csc(f32, allocator, nn, nn, &are, &zeros, true);
                defer A32.deinit(allocator);
                var F32 = try ldltFactor(f32, .zero, allocator, A32.view());
                defer F32.deinit(allocator);
                var x32: [2 * nm]f32 = undefined;
                for (0..nn) |k| x32[k] = @floatCast(bre[k]);
                try F32.solve(x32[0..nn]);
                for (0..nn) |k| try testing.expectApproxEqAbs(xf[k], x32[k], 1e-2 * (1 + @abs(xf[k])));
            }
            // complex Hermitian: residual against the full matrix and the
            // fast LDLᵀ of the real symmetric embedding.
            var Ac = try CrossCheck.csc(C64, allocator, nn, nn, &are, &aim, true);
            defer Ac.deinit(allocator);
            CrossCheck.embed(nn, nn, &are, &aim, &emb);
            var Ae = try CrossCheck.csc(f64, allocator, 2 * nn, 2 * nn, &emb, &zeros, true);
            defer Ae.deinit(allocator);
            var bz2: [2 * nm]C64 = undefined;
            for (0..nn) |k| {
                bz2[k] = .{ .re = bre[k], .im = bim[k] };
                bemb[k] = bre[k];
                bemb[k + nn] = bim[k];
            }
            var xe: [4 * nm]f64 = undefined;
            var bemb2: [4 * nm]f64 = undefined;
            @memcpy(bemb2[0 .. 2 * nn], bemb[0 .. 2 * nn]);
            try CrossCheck.refSolve(.ldlt, &Ae, bemb2[0 .. 2 * nn], xe[0 .. 2 * nn]);
            var xc: [2 * nm]C64 = undefined;
            inline for (.{ false, true }) |use_chol| {
                if (!(use_chol and indefinite)) {
                    @memcpy(xc[0..nn], bz2[0..nn]);
                    if (use_chol) {
                        var Fc = try choleskyFactor(C64, .zero, allocator, Ac.view(), true);
                        defer Fc.deinit(allocator);
                        try Fc.solve(xc[0..nn]);
                    } else {
                        var Fc = try ldltFactor(C64, .zero, allocator, Ac.view());
                        defer Fc.deinit(allocator);
                        try Fc.solve(xc[0..nn]);
                    }
                    try testing.expect(CrossCheck.residual(C64, nn, nn, &are, &aim, xc[0..nn], bz2[0..nn]) < 1e-9);
                    for (0..nn) |k| {
                        try testing.expectApproxEqAbs(xe[k], xc[k].re, 1e-8 * (1 + @abs(xe[k])));
                        try testing.expectApproxEqAbs(xe[k + nn], xc[k].im, 1e-8 * (1 + @abs(xe[k + nn])));
                    }
                }
            }
        }

        // ---- QR least squares on the m×n A (m >= n). ----
        {
            // Full column rank: add a scaled identity block on top.
            for (0..n) |k| re[k + k * m] += 4;
            var Ar = try CrossCheck.csc(f64, allocator, m, n, &re, &zeros, false);
            defer Ar.deinit(allocator);
            var xf: [nm]f64 = undefined;
            try CrossCheck.refSolve(.qr, &Ar, bre[0..m], xf[0..n]);
            var Fg = try qrFactor(f64, .zero, allocator, Ar.view());
            defer Fg.deinit(allocator);
            var xg: [nm]f64 = undefined;
            try Fg.solve(allocator, bre[0..m], xg[0..n]);
            for (0..n) |k| try testing.expectApproxEqAbs(xf[k], xg[k], 1e-9 * (1 + @abs(xf[k])));
            var A32 = try CrossCheck.csc(f32, allocator, m, n, &re, &zeros, false);
            defer A32.deinit(allocator);
            var F32 = try qrFactor(f32, .zero, allocator, A32.view());
            defer F32.deinit(allocator);
            var b32: [nm]f32 = undefined;
            var x32: [nm]f32 = undefined;
            for (0..m) |k| b32[k] = @floatCast(bre[k]);
            try F32.solve(allocator, b32[0..m], x32[0..n]);
            for (0..n) |k| try testing.expectApproxEqAbs(xf[k], x32[k], 1e-2 * (1 + @abs(xf[k])));
            // complex least squares == real least squares of the embedding
            var Ac = try CrossCheck.csc(C64, allocator, m, n, &re, &im, false);
            defer Ac.deinit(allocator);
            var Fc = try qrFactor(C64, .zero, allocator, Ac.view());
            defer Fc.deinit(allocator);
            var bzm: [nm]C64 = undefined;
            for (0..m) |k| bzm[k] = .{ .re = bre[k], .im = bim[k] };
            var xc: [nm]C64 = undefined;
            try Fc.solve(allocator, bzm[0..m], xc[0..n]);
            CrossCheck.embed(m, n, &re, &im, &emb);
            var Ae = try CrossCheck.csc(f64, allocator, 2 * m, 2 * n, &emb, &zeros, false);
            defer Ae.deinit(allocator);
            for (0..m) |k| {
                bemb[k] = bre[k];
                bemb[k + m] = bim[k];
            }
            var xe: [2 * nm]f64 = undefined;
            try CrossCheck.refSolve(.qr, &Ae, bemb[0 .. 2 * m], xe[0 .. 2 * n]);
            for (0..n) |k| {
                try testing.expectApproxEqAbs(xe[k], xc[k].re, 1e-8 * (1 + @abs(xe[k])));
                try testing.expectApproxEqAbs(xe[k + n], xc[k].im, 1e-8 * (1 + @abs(xe[k + n])));
            }
        }
    }
}

// Subnormal columns in the generic sparse QR: 1/scale overflowed for a
// column below 1/floatMax (R[k,k] came out infinite), and a subnormal
// complex diagonal over a normal column got a phase off unit modulus, so
// |R[k,k]| missed the column norm by ~4%.
test "sparse qr: subnormal columns and diagonals" {
    const allocator = testing.allocator;
    const C32 = @import("complex.zig").Complex(f32);
    const C64 = @import("complex.zig").Complex(f64);
    inline for (.{ f32, f64, C32, C64 }) |T| {
        const ops = FactorOps(T);
        const R = ops.RealScalar;
        const tm = std.math.floatTrueMin(R);
        const mk = struct {
            fn f(re: R, im: R) T {
                return if (comptime R == T) re else .{ .re = re, .im = im };
            }
        }.f;
        // Column 0 = [3 tm, 4 tm] (norm 5 tm); column 1 = [(3 tm, 6 tm), 1, 0.5i]
        // (norm sqrt(1.25) for complex, [3 tm, 1, 0.5] for real).
        const cp = [_]usize{ 0, 2, 5 };
        const rv = [_]usize{ 0, 1, 0, 1, 2 };
        const xv = [_]T{ mk(3 * tm, 0), mk(4 * tm, 0), mk(3 * tm, 6 * tm), mk(1, 0), if (comptime R == T) 0.5 else mk(0, 0.5) };
        // Separate 3x1 matrices so each column is factored first.
        const a0 = SparseMatrixView(T){ .rows = 2, .cols = 1, .colptr = cp[0..2], .rowval = rv[0..2], .nzval = xv[0..2] };
        const cp1 = [_]usize{ 0, 3 };
        const a1 = SparseMatrixView(T){ .rows = 3, .cols = 1, .colptr = &cp1, .rowval = rv[2..5], .nzval = xv[2..5] };
        var f0 = try qrFactor(T, .zero, allocator, a0);
        defer f0.deinit(allocator);
        try testing.expectEqual(5 * tm, ops.absVal(f0.Rx[0]));
        var f1 = try qrFactor(T, .zero, allocator, a1);
        defer f1.deinit(allocator);
        const want = @sqrt(@as(R, 1.25));
        try testing.expectApproxEqRel(want, ops.absVal(f1.Rx[0]), 4 * std.math.floatEps(R));
    }
}
