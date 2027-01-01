//! Structured sparse LU in Zig: multifrontal, left-looking supernodal, and
//! KLU-style block-triangular-form (BTF) variants with partial pivoting.
//!
//! Clean-room sources (AGENTS.md): the user's own Jabr Julia sources
//! (`Jabr/Direct/lu/{multifrontal,supernodal,btf,
//! gilbert_peierls}.jl`, the shared symbolic helpers in
//! `Direct/symbolic/elimination_tree.jl` + `Direct/ordering/amd.jl`) and
//! published algorithms:
//!   * T. A. Davis, "Direct Methods for Sparse Linear Systems", SIAM 2006
//!     (Ch. 4 etree/supernodes, Ch. 6 Gilbert–Peierls reach, Ch. 6/7 LU
//!     multifrontal/supernodal and BTF/KLU).
//!   * T. A. Davis & E. Palamadai Natarajan, "Algorithm 907: KLU, a direct
//!     sparse solver for circuit simulation problems", ACM TOMS 37(3), 2010
//!     (BTF + per-block AMD + block substitution).
//!   * J. W. Demmel, S. C. Eisenstat, J. R. Gilbert, X. S. Li & J. W. H. Liu,
//!     "A supernodal approach to sparse partial pivoting", SIAM J. Matrix
//!     Anal. Appl. 20(3), 1999 (LU supernodes / partial pivoting).
//!   * J. R. Gilbert & T. Peierls, "Sparse partial pivoting in time
//!     proportional to arithmetic operations", SIAM J. Sci. Stat. Comput. 9(5),
//!     1988.
//! No copyleft solver source is read, translated, or restructured.
//!
//! Conventions mirror the Julia reference and `src/chol.zig`: in-memory
//! indices are 1-based (`index 0` is a dummy slot) and the matrix type is
//! `src/matrices.zig::Mat`; only factor outputs (`Csc`) are built with the same
//! 1-based layout for direct dump conversion.
//!
//! # Type parameterization
//!
//! Every stored index array (`Csc.colptr`/`rowval`, `Btf`/`LuFactor`/`KluFactor`
//! permutations, `LuSupernodes` partitions, `Block.blkiq`) uses the configured
//! `types.Index` width and every stored value array (`nzval`, `R`/`C`, scalar
//! scratch) uses `types.Real`, selected by `build.zig` (`-Dreal=f32|f64`,
//! `-Dindex=i32|i64`); `Idx`/`Real` below are those aliases and `ix()` converts
//! a signed stored index to a `usize` slice position. Purely local positional
//! scratch (frontier row/column offsets, Tarjan indices, matching arrays) stays
//! `usize` because it never crosses a stored-structure boundary.
//!
//! SIMD: 4-wide `@Vector(4, Real)` rank-1 trailing updates in the dense tall LU
//! (`tallLu`) and a SIMD dense GEMM in the supernodal gather
//! (`denseGemmSub`). Threading: optional deterministic subtree parallelism for
//! the multifrontal/supernodal assembly trees and for the independent KLU BTF
//! blocks (`Options.threads`); each worker owns its scratch and produces
//! bitwise-identical output to the serial path.

const std = @import("std");
const builtin = @import("builtin");
const matrices = @import("matrices.zig");
const symbolic = @import("symbolic.zig");
const dense_core = @import("dense_core.zig");
const ord_extra = @import("ord_extra.zig");
const types = @import("types.zig");
const blas3 = @import("blas3.zig");
const supernodal = @import("supernodal.zig");
const thread_pool = @import("thread_pool.zig");
const spin_pool = @import("spin_pool.zig");

/// BLAS-3 core for the configured value type (blocked LU trailing updates).
const Blas = blas3.Blas3(Real);

pub const Allocator = std.mem.Allocator;

/// Configured sparse index type (`types.Index`) used by every stored index
/// array (CSC pointers/rows, permutations, BTF block offsets), matching
/// `src/symbolic.zig` / `src/matrices.zig`.
pub const Idx = types.Index;
/// Configured value type (`types.Real`) used by every stored value array and
/// by the incomplete-LU tolerance.
pub const Real = types.Real;

/// A configured `Idx` value as a slice position: stored indices are positive
/// while Zig slice positions are `usize` and the configured `Idx` is signed.
inline fn ix(j: Idx) usize {
    return @intCast(j);
}

/// Reusable per-thread arena for single-thread multifrontal/supernodal LU
/// temporaries (fronts, contribution blocks, per-supernode output lists).
/// Mirrors Julia's task-local Bumper scratch buffer retained across calls:
/// resetting with `.retain_capacity` avoids re-faulting megabytes of temporary
/// storage for every factorization. Final factor arrays still use the
/// caller-supplied allocator.
threadlocal var lu_temp_arena_state: ?std.heap.ArenaAllocator = null;

fn luTempArena() std.mem.Allocator {
    if (lu_temp_arena_state == null) {
        lu_temp_arena_state = std.heap.ArenaAllocator.init(@import("alloc.zig").smp);
    }
    const a = &lu_temp_arena_state.?;
    _ = a.reset(.retain_capacity);
    return a.allocator();
}

/// Process-warm arenas for returned factor arrays on the C-allocator path.
/// A live factor holds its arena until `deinit`; concurrent factors simply
/// acquire a fresh c_allocator arena. Non-C allocators bypass the pools and
/// own/free each exact slice as before (std.testing.allocator accounting is
/// unchanged).
var g_lu_factor_pool: supernodal.ArenaPool = .{};
var g_klu_factor_pool: supernodal.ArenaPool = .{};

const LuFactorArena = struct {
    caller: Allocator,
    arena: ?std.heap.ArenaAllocator = null,
    use_pool: bool = false,
    moved: bool = false,

    fn init(caller: Allocator, pool_factor: bool) LuFactorArena {
        const use_pool = pool_factor and supernodal.RealPool.isCAllocator(caller);
        if (!use_pool) return .{ .caller = caller };
        return .{ .caller = caller, .arena = g_lu_factor_pool.acquire(caller, true), .use_pool = true };
    }

    fn alloc(self: *LuFactorArena) Allocator {
        if (self.arena) |*a| return a.allocator();
        return self.caller;
    }

    fn releaseOnError(self: *LuFactorArena) void {
        if (self.moved) return;
        if (self.arena) |*a| {
            g_lu_factor_pool.release(a, true);
            self.arena = null;
        }
    }

    fn take(self: *LuFactorArena) ?std.heap.ArenaAllocator {
        self.moved = true;
        const a = self.arena;
        self.arena = null;
        return a;
    }
};

const RowPair = struct { r: Idx, v: Real };

fn rowPairLess(_: void, a: RowPair, b: RowPair) bool {
    return a.r < b.r;
}

/// Sort one column segment `[start, start+len)` by ascending row with the
/// same adaptive strategy as Julia `_sort_column!`: insertion sort for short or
/// nearly-ordered columns, counting sort when the row span is compact, and a
/// comparison sort otherwise. `counts` has length >= n+1, `buf` length >= len.
fn sortColumnAdaptive(
    rowval: []Idx,
    nzval: []Real,
    start: usize,
    len: usize,
    counts: []usize,
    buf: []RowPair,
) void {
    if (len <= 1) return;
    {
        var si: usize = 1;
        while (si < len) : (si += 1) {
            if (rowval[start + si - 1] > rowval[start + si]) break;
        }
        if (si == len) return;
    }
    if (len <= 64) {
        var i: usize = 1;
        while (i < len) : (i += 1) {
            const kr = rowval[start + i];
            const kv = nzval[start + i];
            var p = i;
            while (p > 0 and rowval[start + p - 1] > kr) : (p -= 1) {
                rowval[start + p] = rowval[start + p - 1];
                nzval[start + p] = nzval[start + p - 1];
            }
            rowval[start + p] = kr;
            nzval[start + p] = kv;
        }
        return;
    }
    const budget: usize = 2 * (len - 1);
    var shifts: usize = 0;
    var bailed = false;
    var i: usize = 1;
    while (i < len) : (i += 1) {
        const kr = rowval[start + i];
        const kv = nzval[start + i];
        var p = i;
        while (p > 0 and rowval[start + p - 1] > kr) : (p -= 1) {
            rowval[start + p] = rowval[start + p - 1];
            nzval[start + p] = nzval[start + p - 1];
            shifts += 1;
        }
        rowval[start + p] = kr;
        nzval[start + p] = kv;
        if (shifts > budget) {
            bailed = true;
            break;
        }
    }
    if (!bailed) return;
    var lo: usize = ix(rowval[start]);
    var hi: usize = lo;
    for (1..len) |t| {
        const r = ix(rowval[start + t]);
        if (r < lo) lo = r;
        if (r > hi) hi = r;
    }
    const span = hi - lo + 1;
    if (span <= 4 * len and counts.len >= span) {
        @memset(counts[0..span], 0);
        for (0..len) |t| counts[ix(rowval[start + t]) - lo] += 1;
        var acc: usize = 0;
        for (0..span) |t| {
            const c = counts[t];
            counts[t] = acc;
            acc += c;
        }
        for (0..len) |t| {
            const r = rowval[start + t];
            const pos = counts[ix(r) - lo];
            buf[pos] = .{ .r = r, .v = nzval[start + t] };
            counts[ix(r) - lo] = pos + 1;
        }
        for (0..len) |t| {
            rowval[start + t] = buf[t].r;
            nzval[start + t] = buf[t].v;
        }
        return;
    }
    for (0..len) |t| buf[t] = .{ .r = rowval[start + t], .v = nzval[start + t] };
    std.mem.sort(RowPair, buf[0..len], {}, rowPairLess);
    for (0..len) |t| {
        rowval[start + t] = buf[t].r;
        nzval[start + t] = buf[t].v;
    }
}

/// Sort every column of a 1-based CSC by ascending row using the adaptive
/// per-column sorter above.
fn sortCscColumnsByRow(
    allocator: Allocator,
    rowval: []Idx,
    nzval: []Real,
    colptr: []const Idx,
    n: usize,
) !void {
    var max_len: usize = 0;
    var c: usize = 0;
    while (c < n) : (c += 1) {
        const len = ix(colptr[c + 1]) - ix(colptr[c]);
        if (len > max_len) max_len = len;
    }
    if (max_len <= 1) return;
    const scratch_opt: ?[]RowPair = if (max_len > 64) try allocator.alloc(RowPair, max_len) else null;
    defer if (scratch_opt) |scratch| allocator.free(scratch);
    const counts_opt: ?[]usize = if (max_len > 64) try allocator.alloc(usize, n + 1) else null;
    defer if (counts_opt) |counts| allocator.free(counts);
    c = 0;
    while (c < n) : (c += 1) {
        const start = ix(colptr[c] - 1);
        const end = ix(colptr[c + 1] - 1);
        const len = end - start;
        if (len <= 1) continue;
        sortColumnAdaptive(
            rowval,
            nzval,
            start,
            len,
            if (counts_opt) |counts| counts else &.{},
            if (scratch_opt) |scratch| scratch else &.{},
        );
    }
}

const V4 = @Vector(4, Real);

/// 1-based CSC matrix (same layout as `matrices.Mat`, configured `Idx`).
pub const Csc = struct {
    n: usize,
    /// colptr[0] == 1; column k (1-based) spans [colptr[k-1]-1, colptr[k]-1).
    colptr: []Idx,
    /// 1-based row indices.
    rowval: []Idx,
    /// Values aligned with `rowval`.
    nzval: []Real,

    pub fn nnz(self: *const Csc) usize {
        return self.nzval.len;
    }

    pub fn deinit(self: *Csc, allocator: Allocator) void {
        allocator.free(self.colptr);
        allocator.free(self.rowval);
        allocator.free(self.nzval);
        self.* = undefined;
    }

    /// Dense column-major copy (row-major index = (j-1)*n + (i-1)).
    pub fn toDense(self: *const Csc, allocator: Allocator) ![]Real {
        const d = try allocator.alloc(Real, self.n * self.n);
        @memset(d, 0);
        var j: usize = 1;
        while (j <= self.n) : (j += 1) {
            var p: usize = ix(self.colptr[j - 1] - 1);
            const end: usize = ix(self.colptr[j] - 1);
            while (p < end) : (p += 1) {
                d[(j - 1) * self.n + (ix(self.rowval[p]) - 1)] = self.nzval[p];
            }
        }
        return d;
    }
};

pub fn toUsize(v: u64) !usize {
    return std.math.cast(usize, v) orelse error.SizeOverflow;
}

/// Growable buffer with a fixed initial capacity, allocated from a (possibly
/// arena) allocator; `free` is a no-op for arenas and explicit otherwise.
fn Grow(comptime T: type) type {
    return struct {
        allocator: Allocator,
        items: []T,
        len: usize = 0,

        const Self = @This();

        fn init(allocator: Allocator, cap: usize) !Self {
            return .{ .allocator = allocator, .items = try allocator.alloc(T, @max(cap, 1)) };
        }

        fn zero() Self {
            return .{ .allocator = undefined, .items = &.{}, .len = 0 };
        }

        fn deinit(self: *Self) void {
            if (self.items.len > 0) self.allocator.free(self.items);
        }

        fn append(self: *Self, v: T) !void {
            if (self.len == self.items.len) {
                self.items = try self.allocator.realloc(self.items, 2 * self.items.len);
            }
            self.items[self.len] = v;
            self.len += 1;
        }

        fn ensureCap(self: *Self, cap: usize) !void {
            if (cap <= self.items.len) return;
            var c = @max(self.items.len, 1);
            while (c < cap) c *= 2;
            self.items = try self.allocator.realloc(self.items, c);
        }

        fn appendSlice(self: *Self, xs: []const T) !void {
            if (xs.len == 0) return;
            if (self.len + xs.len > self.items.len) {
                var cap = @max(self.items.len, 1);
                while (cap < self.len + xs.len) cap *= 2;
                self.items = try self.allocator.realloc(self.items, cap);
            }
            @memcpy(self.items[self.len .. self.len + xs.len], xs);
            self.len += xs.len;
        }
    };
}

fn invPerm1(allocator: Allocator, p: []const Idx, n: usize) ![]Idx {
    const ip = try allocator.alloc(Idx, n + 1);
    @memset(ip, 0);
    var i: usize = 1;
    while (i <= n) : (i += 1) ip[ix(p[i])] = @intCast(i);
    return ip;
}

/// Build a 1-based CSC from COO triplets (1-based `Idx` rows/columns, `Real`
/// values): stable counting sort by column, then per-column sort by row with
/// duplicate summing and exact-zero dropping. Port of
/// `Jabr._csc_from_coo` (sparse.jl).
pub fn cscFromCoo(
    allocator: Allocator,
    n: usize,
    I: []const Idx,
    J: []const Idx,
    V: []const Real,
) !Csc {
    std.debug.assert(I.len == J.len and J.len == V.len);
    const k = I.len;
    const colptr = try allocator.alloc(usize, n + 1);
    errdefer allocator.free(colptr);
    @memset(colptr, 0);

    for (J) |j| colptr[ix(j)] += 1; // counts, 0 is dummy
    var s: usize = 1;
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const c = colptr[j];
        colptr[j] = s;
        s += c;
    }

    const rowval = try allocator.alloc(Idx, k);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(Real, k);
    errdefer allocator.free(nzval);
    const fillptr = try allocator.alloc(usize, n + 1);
    defer allocator.free(fillptr);
    @memcpy(fillptr, colptr);

    var t: usize = 0;
    while (t < k) : (t += 1) {
        const jj = ix(J[t]);
        const idx = fillptr[jj];
        rowval[idx - 1] = I[t];
        nzval[idx - 1] = V[t];
        fillptr[jj] += 1;
    }

    // Adaptive per-column sort (insertion for short sparse-LU columns, RowPair
    // sort for wide columns) then duplicate combine into the compact output.
    var max_len: usize = 0;
    j = 1;
    while (j <= n) : (j += 1) {
        const c0 = colptr[j];
        const c1 = if (j < n) colptr[j + 1] else k + 1;
        if (c1 - c0 > max_len) max_len = c1 - c0;
    }
    const scratch_opt: ?[]RowPair = if (max_len > 64) try allocator.alloc(RowPair, max_len) else null;
    defer if (scratch_opt) |scratch| allocator.free(scratch);
    const counts_opt: ?[]usize = if (max_len > 64) try allocator.alloc(usize, n + 1) else null;
    defer if (counts_opt) |counts| allocator.free(counts);
    const out_ptr = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(out_ptr);
    const out_row = try allocator.alloc(Idx, k);
    errdefer allocator.free(out_row);
    const out_val = try allocator.alloc(Real, k);
    errdefer allocator.free(out_val);

    var w: usize = 0;
    j = 1;
    while (j <= n) : (j += 1) {
        out_ptr[j - 1] = @intCast(w + 1);
        const c0 = colptr[j];
        const c1 = if (j < n) colptr[j + 1] else k + 1;
        const len = c1 - c0;
        if (len == 0) continue;
        const start = c0 - 1;
        if (len > 1) {
            sortColumnAdaptive(
                rowval,
                nzval,
                start,
                len,
                if (counts_opt) |counts| counts else &.{},
                if (scratch_opt) |scratch| scratch else &.{},
            );
        }
        var qq: usize = 0;
        while (qq < len) {
            const r = rowval[start + qq];
            var v = nzval[start + qq];
            qq += 1;
            while (qq < len and rowval[start + qq] == r) : (qq += 1) v += nzval[start + qq];
            if (v != 0) {
                out_row[w] = r;
                out_val[w] = v;
                w += 1;
            }
        }
    }
    out_ptr[n] = @intCast(w + 1);

    allocator.free(colptr);
    allocator.free(rowval);
    allocator.free(nzval);
    const real_row = try allocator.realloc(out_row, w);
    errdefer allocator.free(real_row);
    const real_val = try allocator.realloc(out_val, w);
    errdefer allocator.free(real_val);
    return .{ .n = n, .colptr = out_ptr, .rowval = real_row, .nzval = real_val };
}

/// Build a 1-based CSC from COO triplets whose (row, column) pairs are
/// already unique (factor output): counting sort by column then adaptive
/// per-column sort, matching Julia `_csc_from_coo_nodup`.
pub fn cscFromCooNodup(
    allocator: Allocator,
    n: usize,
    I: []const Idx,
    J: []const Idx,
    V: []const Real,
) !Csc {
    std.debug.assert(I.len == J.len and J.len == V.len);
    const k = I.len;
    const colptr = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(colptr);
    @memset(colptr, 0);
    for (J) |j| colptr[ix(j)] += 1; // counts at slots 1..n
    var s: usize = 1;
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const c = @as(usize, @intCast(colptr[j]));
        colptr[j] = @intCast(s);
        s += c;
    }
    const rowval = try allocator.alloc(Idx, k);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(Real, k);
    errdefer allocator.free(nzval);
    var t: usize = 0;
    while (t < k) : (t += 1) {
        const jj = ix(J[t]);
        const pos = ix(colptr[jj]);
        rowval[pos - 1] = I[t];
        nzval[pos - 1] = V[t];
        colptr[jj] += 1;
    }
    colptr[0] = 1;
    if (k > 1) sortCscColumnsByRow(allocator, rowval, nzval, colptr, n) catch |e| return e;
    return .{ .n = n, .colptr = colptr, .rowval = rowval, .nzval = nzval };
}

// ---------------------------------------------------------------------------
// Symbolic helpers for LU (port of Direct/lu/multifrontal.jl +
// Direct/qr/householder.jl::etree_ata)
// ---------------------------------------------------------------------------

fn mcolptr(m: *const matrices.Mat, k: usize) [2]usize {
    // 1-based column k -> 0-based positions [start, end).
    return .{ @intCast(m.colptr[k - 1] - 1), @intCast(m.colptr[k] - 1) };
}

/// Column elimination tree of AᴴA computed directly from A (Liu 1990;
/// `etree_ata` in `Direct/qr/householder.jl`). 1-based, len n+1, 0 = root.
pub fn etreeAta(allocator: Allocator, m: *const matrices.Mat) ![]Idx {
    const n = try toUsize(m.n);
    const parent = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(parent);
    @memset(parent, 0);
    const ancestor = try allocator.alloc(usize, n + 1);
    defer allocator.free(ancestor);
    @memset(ancestor, 0);
    const prev = try allocator.alloc(usize, n + 1);
    defer allocator.free(prev);
    @memset(prev, 0);

    var k: usize = 1;
    while (k <= n) : (k += 1) {
        const se = mcolptr(m, k);
        var p = se[0];
        while (p < se[1]) : (p += 1) {
            const r: usize = @intCast(m.rowval[p]);
            var i = prev[r];
            while (i != 0 and i < k) {
                const inext = ancestor[i];
                ancestor[i] = k;
                if (inext == 0) parent[i] = @intCast(k);
                i = inext;
            }
            prev[r] = k;
        }
    }
    return parent;
}

const Children = struct {
    ptr: []usize, // len n+2, 1-based CSR pointers
    list: []usize, // 1-based children

    fn deinit(self: *Children, allocator: Allocator) void {
        allocator.free(self.ptr);
        allocator.free(self.list);
    }
};

fn etreeChildren(allocator: Allocator, parent: []const Idx, n: usize) !Children {
    const cnt = try allocator.alloc(usize, n + 1);
    defer allocator.free(cnt);
    @memset(cnt, 0);
    var c: usize = 1;
    while (c <= n) : (c += 1) {
        if (parent[c] != 0) cnt[ix(parent[c])] += 1;
    }
    // ptr is a 0-based CSR: children of node p are list[ptr[p]..ptr[p+1]].
    const ptr = try allocator.alloc(usize, n + 2);
    errdefer allocator.free(ptr);
    ptr[1] = 0;
    c = 1;
    while (c <= n) : (c += 1) ptr[c + 1] = ptr[c] + cnt[c];
    const list = try allocator.alloc(usize, ptr[n + 1]);
    errdefer allocator.free(list);
    const fill = try allocator.dupe(usize, ptr);
    defer allocator.free(fill);
    c = 1;
    while (c <= n) : (c += 1) {
        if (parent[c] != 0) {
            list[fill[ix(parent[c])]] = c;
            fill[ix(parent[c])] += 1;
        }
    }
    return .{ .ptr = ptr, .list = list };
}

/// Postordering of an elimination tree (`postorder` in elimination_tree.jl).
/// 1-based, len n+1, index 0 a dummy. Uses linked child lists (head/nextsib)
/// like Julia to avoid a CSR allocation.
pub fn postorder(allocator: Allocator, parent: []const Idx, n: usize) ![]Idx {
    const head = try allocator.alloc(Idx, n + 1);
    defer allocator.free(head);
    @memset(head, 0);
    const nextsib = try allocator.alloc(Idx, n + 1);
    defer allocator.free(nextsib);
    @memset(nextsib, 0);
    var c: usize = n;
    while (c > 0) : (c -= 1) {
        const p = parent[c];
        if (p == 0) continue;
        nextsib[c] = head[ix(p)];
        head[ix(p)] = @intCast(c);
    }
    const post = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(post);
    @memset(post, 0);
    const stack = try allocator.alloc(Idx, n + 1);
    defer allocator.free(stack);
    var sp: usize = 0;
    var r: usize = n;
    while (r > 0) : (r -= 1) {
        if (parent[r] == 0) {
            stack[sp] = @intCast(r);
            sp += 1;
        }
    }
    var k: usize = 1;
    while (sp > 0) {
        const node: usize = @intCast(stack[sp - 1]);
        const ch = head[node];
        if (ch != 0) {
            head[node] = nextsib[@intCast(ch)];
            stack[sp] = ch;
            sp += 1;
        } else {
            sp -= 1;
            post[k] = @intCast(node);
            k += 1;
        }
    }
    return post;
}

/// `_etree_pos`: pos[j] = postorder position, subsize[j] = subtree size.
fn etreePos(allocator: Allocator, parent: []const Idx, n: usize) !struct { pos: []usize, subsize: []usize } {
    const post = try postorder(allocator, parent, n);
    defer allocator.free(post);
    const pos = try allocator.alloc(usize, n + 1);
    errdefer allocator.free(pos);
    @memset(pos, 0);
    var k: usize = 1;
    while (k <= n) : (k += 1) pos[ix(post[k])] = k;
    const subsize = try allocator.alloc(usize, n + 1);
    errdefer allocator.free(subsize);
    @memset(subsize, 1);
    subsize[0] = 0;
    k = 1;
    while (k <= n) : (k += 1) {
        const j = ix(post[k]);
        const p = parent[j];
        if (p != 0) subsize[ix(p)] += subsize[j];
    }
    return .{ .pos = pos, .subsize = subsize };
}

/// O(1) strict-ancestor test by postorder interval containment.
inline fn isAncestor(pos: []const usize, subsize: []const usize, a: usize, x: usize) bool {
    const px = pos[x];
    return px < pos[a] and px >= pos[a] - subsize[a] + 1;
}

/// `_lu_colcounts`: colcount[j] = 1 + sum over etree children.
pub fn luColcounts(allocator: Allocator, parent: []const Idx, n: usize) ![]Idx {
    var ch = try etreeChildren(allocator, parent, n);
    defer ch.deinit(allocator);
    const post = try postorder(allocator, parent, n);
    defer allocator.free(post);
    const colcount = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(colcount);
    @memset(colcount, 1);
    colcount[0] = 0;
    var k: usize = 1;
    while (k <= n) : (k += 1) {
        const j = ix(post[k]);
        var q = ch.ptr[j];
        while (q < ch.ptr[j + 1]) : (q += 1) colcount[j] += colcount[ch.list[q]];
    }
    return colcount;
}

pub const LuSupernodes = struct {
    n: usize,
    /// 1-based first/last column of each supernode, len ns (0-based slice).
    first: []Idx,
    last: []Idx,
    /// col -> 1-based supernode id, len n+1.
    col2sup: []Idx,
    ns: usize,

    pub fn deinit(self: *LuSupernodes, allocator: Allocator) void {
        allocator.free(self.first);
        allocator.free(self.last);
        allocator.free(self.col2sup);
        self.* = undefined;
    }
};

/// `_lu_supernodes`: maximal etree chains amalgamated to `supernode_min`.
pub fn luSupernodes(
    allocator: Allocator,
    parent: []const Idx,
    n: usize,
    supernode_min: usize,
) !LuSupernodes {
    const colcount = try luColcounts(allocator, parent, n);
    defer allocator.free(colcount);

    var cf: Grow(usize) = try Grow(usize).init(allocator, 8);
    defer cf.deinit();
    var cl: Grow(usize) = try Grow(usize).init(allocator, 8);
    defer cl.deinit();
    var k: usize = 1;
    while (k <= n) {
        try cf.append(k);
        var l = k;
        while (l < n and parent[l] == @as(Idx, @intCast(l + 1))) l += 1;
        try cl.append(l);
        k = l + 1;
    }
    const nc = cf.len;
    var sf: Grow(usize) = try Grow(usize).init(allocator, nc);
    defer sf.deinit();
    var sl: Grow(usize) = try Grow(usize).init(allocator, nc);
    defer sl.deinit();
    var i: usize = 0;
    while (i < nc) {
        try sf.append(cf.items[i]);
        var l = cl.items[i];
        while (i + 1 < nc and l - sf.items[sf.len - 1] + 1 < supernode_min and
            parent[cl.items[i]] != 0 and
            parent[cl.items[i]] <= @as(Idx, @intCast(cl.items[i + 1])) and
            colcount[cl.items[i]] >= colcount[cl.items[i + 1]])
        {
            i += 1;
            l = cl.items[i];
        }
        try sl.append(l);
        i += 1;
    }
    const ns = sf.len;
    const col2sup = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(col2sup);
    @memset(col2sup, 0);
    var s: usize = 0;
    while (s < ns) : (s += 1) {
        var c = sf.items[s];
        while (c <= sl.items[s]) : (c += 1) col2sup[c] = @intCast(s + 1);
    }
    const first = try allocator.alloc(Idx, ns);
    errdefer allocator.free(first);
    const last = try allocator.alloc(Idx, ns);
    errdefer allocator.free(last);
    for (sf.items[0..ns], 0..) |v, t| first[t] = @intCast(v);
    for (sl.items[0..ns], 0..) |v, t| last[t] = @intCast(v);
    return .{
        .n = n,
        .first = first,
        .last = last,
        .col2sup = col2sup,
        .ns = ns,
    };
}

// ---------------------------------------------------------------------------
// LU column ordering (`_lu_order` in Direct/ordering.jl + `_lu_natfill`)
// ---------------------------------------------------------------------------

/// Pattern of A ∪ Aᵀ with duplicates (O(nnz), unsorted); port of
/// `_sympattern_dirty`.
fn symPatternDirty(allocator: Allocator, m: *const matrices.Mat) !matrices.Mat {
    const n = try toUsize(m.n);
    const rowcnt = try allocator.alloc(usize, n + 1);
    defer allocator.free(rowcnt);
    @memset(rowcnt, 0);
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const se = mcolptr(m, j);
        var p = se[0];
        while (p < se[1]) : (p += 1) rowcnt[@intCast(m.rowval[p])] += 1;
    }
    // 0-based offsets into a flat row list: column j gets its own entries plus
    // one entry per row i with a nonzero in column j (the transpose part).
    const off = try allocator.alloc(usize, n + 1);
    defer allocator.free(off);
    off[0] = 0;
    j = 1;
    while (j <= n) : (j += 1) {
        const se = mcolptr(m, j);
        off[j] = off[j - 1] + (se[1] - se[0]) + rowcnt[j];
    }
    const total = off[n];
    const rowval = try allocator.alloc(Idx, total);
    errdefer allocator.free(rowval);
    const fill = try allocator.dupe(usize, off);
    defer allocator.free(fill);
    j = 1;
    while (j <= n) : (j += 1) {
        const se = mcolptr(m, j);
        var p = se[0];
        while (p < se[1]) : (p += 1) {
            rowval[fill[j - 1]] = m.rowval[p];
            fill[j - 1] += 1;
        }
    }
    j = 1;
    while (j <= n) : (j += 1) {
        const se = mcolptr(m, j);
        var p = se[0];
        while (p < se[1]) : (p += 1) {
            const i: usize = @intCast(m.rowval[p]);
            rowval[fill[i - 1]] = @intCast(j);
            fill[i - 1] += 1;
        }
    }
    const colptr = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(colptr);
    j = 0;
    while (j <= n) : (j += 1) colptr[j] = @intCast(off[j] + 1);
    const nzval = try allocator.alloc(Real, total);
    errdefer allocator.free(nzval);
    @memset(nzval, 1.0);
    return .{
        .dim = m.dim,
        .N = m.N,
        .n = m.n,
        .nnz = @intCast(total),
        .colptr = colptr,
        .rowval = rowval,
        .nzval = nzval,
    };
}

/// Clean symmetric pattern A ∪ Aᵀ with unit values (for AMD); port of
/// `_structural_sym`.
fn structuralSym(allocator: Allocator, m: *const matrices.Mat) !matrices.Mat {
    const n = try toUsize(m.n);
    const nnz = try toUsize(m.nnz);
    // Transpose pattern At: scanning columns ascending keeps each column of At
    // sorted by row, matching Julia `_structural_sym_deg`.
    const rcnt = try allocator.alloc(usize, n);
    defer allocator.free(rcnt);
    @memset(rcnt, 0);
    var p: usize = 0;
    while (p < nnz) : (p += 1) rcnt[ix(m.rowval[p]) - 1] += 1;
    const atp = try allocator.alloc(usize, n + 1);
    defer allocator.free(atp);
    var acc: usize = 0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        atp[i] = acc;
        acc += rcnt[i];
    }
    atp[n] = acc;
    const ati = try allocator.alloc(Idx, nnz);
    defer allocator.free(ati);
    const cur = try allocator.dupe(usize, atp);
    defer allocator.free(cur);
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const se = mcolptr(m, j);
        var q = se[0];
        while (q < se[1]) : (q += 1) {
            const r = ix(m.rowval[q]) - 1;
            ati[cur[r]] = @intCast(j);
            cur[r] += 1;
        }
    }
    // Merge A[:, j] and At[:, j] (both sorted) and deduplicate.
    const colptr = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(colptr);
    const rowval = try allocator.alloc(Idx, 2 * nnz);
    errdefer allocator.free(rowval);
    colptr[0] = 1;
    var w: usize = 0;
    j = 1;
    while (j <= n) : (j += 1) {
        const se = mcolptr(m, j);
        var pa = se[0];
        const pae = se[1];
        var pb = atp[j - 1];
        const pbe = atp[j];
        var last: Idx = 0;
        while (pa < pae or pb < pbe) {
            var r: Idx = undefined;
            if (pb >= pbe or (pa < pae and m.rowval[pa] < ati[pb])) {
                r = m.rowval[pa];
                pa += 1;
            } else if (pa >= pae or ati[pb] < m.rowval[pa]) {
                r = ati[pb];
                pb += 1;
            } else {
                r = m.rowval[pa];
                pa += 1;
                pb += 1;
            }
            if (last == 0 or r != last) {
                rowval[w] = r;
                w += 1;
                last = r;
            }
        }
        colptr[j] = @intCast(w + 1);
    }
    const rv = try allocator.realloc(rowval, w);
    errdefer allocator.free(rv);
    const nz = try allocator.alloc(Real, w);
    errdefer allocator.free(nz);
    @memset(nz, 1.0);
    return .{
        .dim = m.dim,
        .N = m.N,
        .n = m.n,
        .nnz = @intCast(w),
        .colptr = colptr,
        .rowval = rv,
        .nzval = nz,
    };
}

/// `_lu_natfill`: nnz of the Cholesky factor of A ∪ Aᵀ (natural order).
fn luNatfill(allocator: Allocator, m: *const matrices.Mat, n: usize) !usize {
    if (n == 0) return 0;
    if (m.nnz >= (m.n * m.n) / 2) return n * n;
    var g = try symPatternDirty(allocator, m);
    defer g.deinit(allocator);
    return symbolic.fillCount(allocator, &g);
}

/// Natural-order symbolic fill estimate used by auto method selection.
pub fn naturalFill(allocator: Allocator, m: *const matrices.Mat) !usize {
    return luNatfill(allocator, m, try toUsize(m.n));
}

/// Symmetric permutation `Ap = A[p,p]` (port of `_permute_sym`), 1-based `p`.
pub fn permuteSym(
    allocator: Allocator,
    m: *const matrices.Mat,
    p: []const Idx,
) !matrices.Mat {
    const n = try toUsize(m.n);
    const nnz = try toUsize(m.nnz);
    const ip = try allocator.alloc(usize, n + 1);
    defer allocator.free(ip);
    @memset(ip, 0);
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const old = ix(p[j]);
        if (old < 1 or old > n or ip[old] != 0) return error.BadPermutation;
        ip[old] = j;
    }
    const colptr = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(colptr);
    const rowval = try allocator.alloc(Idx, nnz);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(Real, nnz);
    errdefer allocator.free(nzval);
    colptr[0] = 1;
    var pos: usize = 1;
    j = 1;
    while (j <= n) : (j += 1) {
        const c = ix(p[j]);
        const se = mcolptr(m, c);
        var k = se[0];
        while (k < se[1]) : (k += 1) {
            rowval[pos - 1] = @intCast(ip[ix(m.rowval[k])]);
            nzval[pos - 1] = m.nzval[k];
            pos += 1;
        }
        colptr[j] = @intCast(pos);
    }
    try sortCscColumnsByRow(allocator, rowval, nzval, colptr, n);
    return .{
        .dim = m.dim,
        .N = m.N,
        .n = m.n,
        .nnz = m.nnz,
        .colptr = colptr,
        .rowval = rowval,
        .nzval = nzval,
    };
}

/// `_fill_of`: symbolic fill of the sym pattern `G` under permutation `p`.
fn fillOf(allocator: Allocator, g: *const matrices.Mat, p: []const Idx) !usize {
    const n = try toUsize(g.n);
    // Direct elimination tree + reach count of the permuted pattern
    // B = A[p,p] without materializing or sorting B (Julia `_fill_of`).
    const ip = try allocator.alloc(usize, n + 1);
    defer allocator.free(ip);
    @memset(ip, 0);
    var k: usize = 1;
    while (k <= n) : (k += 1) ip[ix(p[k])] = k;
    const parent = try allocator.alloc(usize, n + 1);
    defer allocator.free(parent);
    @memset(parent, 0);
    const ancestor = try allocator.alloc(usize, n + 1);
    defer allocator.free(ancestor);
    @memset(ancestor, 0);
    const colbuf = try allocator.alloc(usize, n);
    defer allocator.free(colbuf);
    k = 1;
    while (k <= n) : (k += 1) {
        const c: usize = ix(p[k]);
        const se = mcolptr(g, c);
        var nb: usize = 0;
        var q = se[0];
        while (q < se[1]) : (q += 1) {
            const r = ip[ix(g.rowval[q])];
            if (r < k) {
                colbuf[nb] = r;
                nb += 1;
            }
        }
        std.mem.sort(usize, colbuf[0..nb], {}, std.sort.asc(usize));
        for (colbuf[0..nb]) |r0| {
            var inext = r0;
            while (ancestor[inext] != 0) {
                const inext2 = ancestor[inext];
                ancestor[inext] = k;
                inext = inext2;
            }
            if (inext != k) {
                parent[inext] = k;
                ancestor[inext] = k;
            }
        }
    }
    const mark = try allocator.alloc(usize, n + 1);
    defer allocator.free(mark);
    @memset(mark, 0);
    var total: usize = n;
    k = 1;
    while (k <= n) : (k += 1) {
        const se = mcolptr(g, ix(p[k]));
        var q = se[0];
        while (q < se[1]) : (q += 1) {
            var j = ip[ix(g.rowval[q])];
            if (j >= k) continue;
            while (j != 0 and j < k and mark[j] != k) {
                mark[j] = k;
                total += 1;
                j = parent[j];
            }
        }
    }
    return total;
}

pub const LuOrderFill = struct {
    q: []Idx,
    natfill: usize,
};

/// Fill-reducing column ordering plus the natural-order symbolic fill
/// estimate. The natural fill is computed once here and reused by automatic
/// method selection and the sparse numeric kernel's capacity hint.
pub fn luOrderWithFill(allocator: Allocator, m: *const matrices.Mat) !LuOrderFill {
    const n = try toUsize(m.n);
    const p = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(p);
    @memset(p, 0);
    var j: usize = 1;
    while (j <= n) : (j += 1) p[j] = @intCast(j);
    if (n == 0) return .{ .q = p, .natfill = 0 };
    if (m.nnz >= (m.n * m.n) / 2) return .{ .q = p, .natfill = n * n };
    const nfill = try luNatfill(allocator, m, n);
    if (nfill <= 2 * try toUsize(m.nnz) + n) return .{ .q = p, .natfill = nfill };
    var g = try structuralSym(allocator, m);
    defer g.deinit(allocator);
    var amd_perm = try ord_extra.amdFaithful(allocator, &g, true);
    defer amd_perm.deinit(allocator);
    const pa = try allocator.alloc(Idx, n + 1);
    defer allocator.free(pa);
    @memset(pa, 0);
    j = 1;
    while (j <= n) : (j += 1) pa[j] = @intCast(amd_perm.p[j]);
    if (try fillOf(allocator, &g, pa) < nfill) {
        @memcpy(p, pa);
    }
    return .{ .q = p, .natfill = nfill };
}

/// Fill-reducing column ordering for LU (`_lu_order`): natural when already
/// good, AMD on `A ∪ Aᵀ` otherwise, with the natural-fill heuristic.
pub fn luOrder(allocator: Allocator, m: *const matrices.Mat) ![]Idx {
    return (try luOrderWithFill(allocator, m)).q;
}

/// Apply a column permutation (`_permute_columns`): result[r,k] = S[r,q[k]].
pub fn permuteColumns(
    allocator: Allocator,
    m: *const matrices.Mat,
    q: []const Idx,
) !matrices.Mat {
    const n = try toUsize(m.n);
    const nnz = try toUsize(m.nnz);
    const colptr = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(colptr);
    const rowval = try allocator.alloc(Idx, nnz);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(Real, nnz);
    errdefer allocator.free(nzval);
    colptr[0] = 1;
    var k: usize = 1;
    while (k <= n) : (k += 1) {
        const c = ix(q[k]);
        const se = mcolptr(m, c);
        colptr[k] = colptr[k - 1] + @as(Idx, @intCast(se[1] - se[0]));
    }
    k = 1;
    while (k <= n) : (k += 1) {
        const c = ix(q[k]);
        const se = mcolptr(m, c);
        var p = se[0];
        while (p < se[1]) : (p += 1) {
            const pos: usize = ix(colptr[k - 1] - 1) + (p - se[0]);
            rowval[pos] = m.rowval[p];
            nzval[pos] = m.nzval[p];
        }
    }
    return .{
        .dim = m.dim,
        .N = m.N,
        .n = m.n,
        .nnz = m.nnz,
        .colptr = colptr,
        .rowval = rowval,
        .nzval = nzval,
    };
}

/// Fused `(R·A·C)[:, q]` in one pass (Julia `_scale_permute_columns`):
/// combines sum scaling and the LU column permutation into a single copy.
pub fn scalePermuteColumns(
    allocator: Allocator,
    m: *const matrices.Mat,
    R: []const Real,
    C: []const Real,
    q: []const Idx,
) !matrices.Mat {
    const n = try toUsize(m.n);
    const nnz = try toUsize(m.nnz);
    if (isIdentityPermIdx(q, n)) return scaleMatrix(allocator, m, R, C);
    const colptr = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(colptr);
    const rowval = try allocator.alloc(Idx, nnz);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(Real, nnz);
    errdefer allocator.free(nzval);
    colptr[0] = 1;
    var k: usize = 1;
    while (k <= n) : (k += 1) {
        const c = ix(q[k]);
        const se = mcolptr(m, c);
        colptr[k] = colptr[k - 1] + @as(Idx, @intCast(se[1] - se[0]));
    }
    k = 1;
    while (k <= n) : (k += 1) {
        const c = ix(q[k]);
        const cj = C[c];
        const se = mcolptr(m, c);
        var p = se[0];
        while (p < se[1]) : (p += 1) {
            const r = ix(m.rowval[p]);
            const pos: usize = ix(colptr[k - 1] - 1) + (p - se[0]);
            rowval[pos] = m.rowval[p];
            nzval[pos] = m.nzval[p] * R[r] * cj;
        }
    }
    return .{
        .dim = m.dim,
        .N = m.N,
        .n = m.n,
        .nnz = m.nnz,
        .colptr = colptr,
        .rowval = rowval,
        .nzval = nzval,
    };
}

fn isIdentityPermIdx(q: []const Idx, n: usize) bool {
    if (q.len != n + 1) return false;
    var k: usize = 1;
    while (k <= n) : (k += 1) {
        if (ix(q[k]) != k) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// BTF: maximum transversal, Tarjan SCCs, Dulmage–Mendelsohn
// (`btf.jl`, Davis & Palamadai Natarajan 2010 / Davis 2006 Ch. 6-7)
// ---------------------------------------------------------------------------

const Matching = struct {
    /// 1-based; imatch[i] = column matched to row i (0 = unmatched).
    imatch: []usize,
    jmatch: []usize,
};

fn matchingTry(
    rowlist: []const usize,
    rowptr: []const usize,
    jmatch: []usize,
    imatch: []usize,
    u: usize,
    visited: []bool,
) bool {
    var q = rowptr[u];
    while (q < rowptr[u + 1]) : (q += 1) {
        const v = rowlist[q];
        if (!visited[v]) {
            visited[v] = true;
            if (jmatch[v] == 0 or matchingTry(rowlist, rowptr, jmatch, imatch, jmatch[v], visited)) {
                jmatch[v] = u;
                imatch[u] = v;
                return true;
            }
        }
    }
    return false;
}

/// Kuhn augmenting-path maximum matching with greedy initialization
/// (`_max_matching`).
fn maxMatching(allocator: Allocator, m: *const matrices.Mat) !Matching {
    const n = try toUsize(m.n);
    var rowptr: Grow(usize) = try Grow(usize).init(allocator, n + 2);
    defer rowptr.deinit();
    try rowptr.append(1);
    var cnt = try allocator.alloc(usize, n + 1);
    defer allocator.free(cnt);
    @memset(cnt, 0);
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const se = mcolptr(m, j);
        var p = se[0];
        while (p < se[1]) : (p += 1) cnt[@intCast(m.rowval[p])] += 1;
    }
    var s: usize = 1;
    var i: usize = 1;
    while (i <= n) : (i += 1) {
        try rowptr.append(s);
        s += cnt[i];
    }
    try rowptr.append(s);
    const rowlist = try allocator.alloc(usize, s - 1);
    defer allocator.free(rowlist);
    const fill = try allocator.alloc(usize, n + 1);
    defer allocator.free(fill);
    @memcpy(fill, rowptr.items[0 .. n + 1]);
    j = 1;
    while (j <= n) : (j += 1) {
        const se = mcolptr(m, j);
        var p = se[0];
        while (p < se[1]) : (p += 1) {
            const r: usize = @intCast(m.rowval[p]);
            rowlist[fill[r] - 1] = j;
            fill[r] += 1;
        }
    }
    // 1-based rowptr for the recursion (offset by one)
    const rp = try allocator.alloc(usize, n + 2);
    defer allocator.free(rp);
    i = 0;
    while (i <= n) : (i += 1) rp[i] = rowptr.items[i];
    rp[n + 1] = s;
    i = 0;
    while (i <= n) : (i += 1) rp[i] += 0; // values already 1-based positions
    // convert to 0-based slices for matchingTry
    const rp0 = try allocator.alloc(usize, n + 2);
    defer allocator.free(rp0);
    i = 0;
    while (i <= n + 1) : (i += 1) rp0[i] = rp[i] - 1;

    const imatch = try allocator.alloc(usize, n + 1);
    errdefer allocator.free(imatch);
    const jmatch = try allocator.alloc(usize, n + 1);
    errdefer allocator.free(jmatch);
    @memset(imatch, 0);
    @memset(jmatch, 0);
    i = 1;
    while (i <= n) : (i += 1) {
        var q = rp0[i];
        while (q < rp0[i + 1]) : (q += 1) {
            const c = rowlist[q];
            if (jmatch[c] == 0) {
                jmatch[c] = i;
                imatch[i] = c;
                break;
            }
        }
    }
    const visited = try allocator.alloc(bool, n + 1);
    defer allocator.free(visited);
    i = 1;
    while (i <= n) : (i += 1) {
        if (imatch[i] == 0) {
            @memset(visited, false);
            _ = matchingTry(rowlist, rp0, jmatch, imatch, i, visited);
        }
    }
    return .{ .imatch = imatch, .jmatch = jmatch };
}

const SccCtx = struct {
    adj_ptr: []const usize,
    adj_list: []const usize,
    index: []usize,
    lowlink: []usize,
    onstack: []bool,
    stack: []usize,
    stack_len: usize = 0,
    counter: usize = 1,
    comps: []usize,
    comp_len: usize = 0,
    comp_start: []usize,
    ncomp: usize = 0,
};

fn sccVisit(ctx: *SccCtx, v: usize) void {
    ctx.index[v] = ctx.counter;
    ctx.lowlink[v] = ctx.counter;
    ctx.counter += 1;
    ctx.stack[ctx.stack_len] = v;
    ctx.stack_len += 1;
    ctx.onstack[v] = true;
    var q = ctx.adj_ptr[v];
    while (q < ctx.adj_ptr[v + 1]) : (q += 1) {
        const w = ctx.adj_list[q];
        if (ctx.index[w] == 0) {
            sccVisit(ctx, w);
            ctx.lowlink[v] = @min(ctx.lowlink[v], ctx.lowlink[w]);
        } else if (ctx.onstack[w]) {
            ctx.lowlink[v] = @min(ctx.lowlink[v], ctx.index[w]);
        }
    }
    if (ctx.lowlink[v] == ctx.index[v]) {
        ctx.comp_start[ctx.ncomp] = ctx.comp_len;
        while (true) {
            ctx.stack_len -= 1;
            const w = ctx.stack[ctx.stack_len];
            ctx.onstack[w] = false;
            ctx.comps[ctx.comp_len] = w;
            ctx.comp_len += 1;
            if (w == v) break;
        }
        ctx.ncomp += 1;
    }
}

const Scc = struct {
    /// Components in Tarjan order (sinks first), flat.
    comps: []usize,
    /// start offsets (0-based) into `comps`, len ncomp+1.
    start: []usize,
    ncomp: usize,
};

fn strongComponents(allocator: Allocator, n: usize, adj_ptr: []const usize, adj_list: []const usize) !Scc {
    const index = try allocator.alloc(usize, n + 1);
    defer allocator.free(index);
    @memset(index, 0);
    const lowlink = try allocator.alloc(usize, n + 1);
    defer allocator.free(lowlink);
    const onstack = try allocator.alloc(bool, n + 1);
    defer allocator.free(onstack);
    @memset(onstack, false);
    const stack = try allocator.alloc(usize, n + 1);
    defer allocator.free(stack);
    const comps = try allocator.alloc(usize, n);
    const start = try allocator.alloc(usize, n + 1);
    var ctx = SccCtx{
        .adj_ptr = adj_ptr,
        .adj_list = adj_list,
        .index = index,
        .lowlink = lowlink,
        .onstack = onstack,
        .stack = stack,
        .comps = comps,
        .comp_start = start,
    };
    var v: usize = 1;
    while (v <= n) : (v += 1) {
        if (index[v] == 0) sccVisit(&ctx, v);
    }
    start[ctx.ncomp] = ctx.comp_len;
    return .{ .comps = comps, .start = start, .ncomp = ctx.ncomp };
}

pub const Btf = struct {
    n: usize,
    /// p[new] = old row (1-based); q[new] = old column (1-based).
    p: []Idx,
    q: []Idx,
    /// 0-based offsets into `q` of the square diagonal blocks, len nblocks+1.
    blk_start: []Idx,
    nblocks: usize,

    pub fn deinit(self: *Btf, allocator: Allocator) void {
        allocator.free(self.p);
        allocator.free(self.q);
        allocator.free(self.blk_start);
        self.* = undefined;
    }
};

/// `_btf`: block upper-triangular form via maximum transversal + SCCs.
/// Errors with `error.StructurallySingular` when no perfect matching exists.
pub fn btf(allocator: Allocator, m: *const matrices.Mat) !Btf {
    const n = try toUsize(m.n);
    const mm = try maxMatching(allocator, m);
    defer allocator.free(mm.imatch);
    defer allocator.free(mm.jmatch);
    var i: usize = 1;
    while (i <= n) : (i += 1) {
        if (mm.imatch[i] == 0) return error.StructurallySingular;
    }
    // directed graph on columns: edge imatch[row] -> col for each A[row,col].
    const count = try allocator.alloc(usize, n + 1);
    defer allocator.free(count);
    @memset(count, 0);
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const se = mcolptr(m, j);
        var p = se[0];
        while (p < se[1]) : (p += 1) count[mm.imatch[@intCast(m.rowval[p])]] += 1;
    }
    // 0-based CSR with 1-based nodes: adj_ptr[v]..adj_ptr[v+1], len n+2.
    const adj_ptr = try allocator.alloc(usize, n + 2);
    errdefer allocator.free(adj_ptr);
    adj_ptr[1] = 0;
    i = 1;
    while (i <= n) : (i += 1) adj_ptr[i + 1] = adj_ptr[i] + count[i];
    const adj_list = try allocator.alloc(usize, adj_ptr[n + 1]);
    errdefer allocator.free(adj_list);
    const fill = try allocator.dupe(usize, adj_ptr);
    defer allocator.free(fill);
    j = 1;
    while (j <= n) : (j += 1) {
        const se = mcolptr(m, j);
        var p = se[0];
        while (p < se[1]) : (p += 1) {
            const u = mm.imatch[@intCast(m.rowval[p])];
            adj_list[fill[u]] = j;
            fill[u] += 1;
        }
    }
    const sc = try strongComponents(allocator, n, adj_ptr, adj_list);
    defer allocator.free(sc.comps);
    defer allocator.free(sc.start);
    defer allocator.free(adj_ptr);
    defer allocator.free(adj_list);

    const p = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(p);
    const q = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(q);
    const blk_start = try allocator.alloc(Idx, sc.ncomp + 1);
    errdefer allocator.free(blk_start);
    var pos: usize = 1;
    var c: usize = 0;
    while (c < sc.ncomp) : (c += 1) {
        blk_start[c] = @intCast(pos - 1);
        // comps are sinks-first; reverse to topological (sources first)
        const src = sc.ncomp - 1 - c;
        const c0 = sc.start[src];
        const c1 = sc.start[src + 1];
        var w: usize = c0;
        while (w < c1) : (w += 1) {
            q[pos] = @intCast(sc.comps[w]);
            p[pos] = @intCast(mm.jmatch[ix(q[pos])]);
            pos += 1;
        }
    }
    blk_start[sc.ncomp] = @intCast(n);
    return .{ .n = n, .p = p, .q = q, .blk_start = blk_start, .nblocks = sc.ncomp };
}

/// `_permute_rows_cols`: B = A[p,q] with sorted rows per column.
pub fn permuteRowsCols(
    allocator: Allocator,
    m: *const matrices.Mat,
    p: []const Idx,
    q: []const Idx,
) !matrices.Mat {
    const n = try toUsize(m.n);
    const nnz = try toUsize(m.nnz);
    const ip = try invPerm1(allocator, p, n);
    defer allocator.free(ip);
    const colptr = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(colptr);
    const rowval = try allocator.alloc(Idx, nnz);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(Real, nnz);
    errdefer allocator.free(nzval);
    colptr[0] = 1;
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const c = ix(q[j]);
        const se = mcolptr(m, c);
        colptr[j] = colptr[j - 1] + @as(Idx, @intCast(se[1] - se[0]));
    }
    j = 1;
    while (j <= n) : (j += 1) {
        const c = ix(q[j]);
        const se = mcolptr(m, c);
        var k = se[0];
        while (k < se[1]) : (k += 1) {
            const pos: usize = ix(colptr[j - 1] - 1) + (k - se[0]);
            rowval[pos] = ip[ix(m.rowval[k])];
            nzval[pos] = m.nzval[k];
        }
    }
    try sortCscColumnsByRow(allocator, rowval, nzval, colptr, n);
    return .{
        .dim = m.dim,
        .N = m.N,
        .n = m.n,
        .nnz = m.nnz,
        .colptr = colptr,
        .rowval = rowval,
        .nzval = nzval,
    };
}

/// Diagonal block [first0+1, last0] (1-based) re-indexed to 1..w.
pub fn blockSubmatrix(
    allocator: Allocator,
    m: *const matrices.Mat,
    first0: usize,
    last0: usize,
) !matrices.Mat {
    const n = try toUsize(m.n);
    if (first0 == 0 and last0 == n) {
        return cloneMat(allocator, m);
    }
    const w = last0 - first0;
    var I: Grow(Idx) = try Grow(Idx).init(allocator, 16);
    defer I.deinit();
    var J: Grow(Idx) = try Grow(Idx).init(allocator, 16);
    defer J.deinit();
    var V: Grow(Real) = try Grow(Real).init(allocator, 16);
    defer V.deinit();
    var j: usize = first0 + 1;
    while (j <= last0) : (j += 1) {
        const se = mcolptr(m, j);
        var p = se[0];
        while (p < se[1]) : (p += 1) {
            const i: usize = @intCast(m.rowval[p]);
            if (i > first0 and i <= last0) {
                try I.append(@intCast(i - first0));
                try J.append(@intCast(j - first0));
                try V.append(m.nzval[p]);
            }
        }
    }
    const c = try cscFromCoo(allocator, w, I.items[0..I.len], J.items[0..J.len], V.items[0..V.len]);
    defer allocator.free(c.colptr);
    defer allocator.free(c.rowval);
    defer allocator.free(c.nzval);
    return .{
        .dim = 0,
        .N = 0,
        .n = w,
        .nnz = c.nzval.len,
        .colptr = try allocator.dupe(Idx, c.colptr),
        .rowval = try allocator.dupe(Idx, c.rowval),
        .nzval = try allocator.dupe(Real, c.nzval),
    };
}

fn cloneMat(allocator: Allocator, m: *const matrices.Mat) !matrices.Mat {
    return .{
        .dim = m.dim,
        .N = m.N,
        .n = m.n,
        .nnz = m.nnz,
        .colptr = try allocator.dupe(Idx, m.colptr),
        .rowval = try allocator.dupe(Idx, m.rowval),
        .nzval = try allocator.dupe(Real, m.nzval),
    };
}

// ---------------------------------------------------------------------------
// Dense kernels (SIMD panel updates)
// ---------------------------------------------------------------------------

/// Dense tall LU with partial pivoting over the leading `npiv` columns of the
/// `nr x nc` column-major matrix `f` (leading dimension `ldf`). Port of the
/// generic `_tall_lu!` in multifrontal.jl: with `full` the pivot is the largest
/// |entry| over rows k..nr (dynamic pivoting, SuperLU-style), otherwise over
/// rows k..npiv (within the diagonal block). `rows` (1-based global `Idx`) is
/// permuted so its first npiv entries are the pivot rows. Each trailing entry
/// gets one fused multiply-add, identical to the Julia scalar path.
pub fn tallLu(
    comptime simd: bool,
    f: []Real,
    ldf: usize,
    nr: usize,
    nc: usize,
    rows: []Idx,
    npiv: usize,
    full: bool,
) !void {
    return tallLuImpl(simd, f, ldf, nr, nc, rows, npiv, full, .{}, 0, npiv, nc);
}

/// Threaded variant of `tallLu`: the pivot search, row swap and column scaling
/// stay serial; per pivot the independent trailing-column rank-1 updates are
/// chunked (each column keeps the ascending pivot order), so `f`/`rows` are
/// bitwise identical for any thread count. `threads = 1` is the serial path.
pub fn tallLuThreaded(
    comptime simd: bool,
    f: []Real,
    ldf: usize,
    nr: usize,
    nc: usize,
    rows: []Idx,
    npiv: usize,
    full: bool,
    opts: dense_core.ThreadOptions,
) !void {
    return tallLuImpl(simd, f, ldf, nr, nc, rows, npiv, full, opts, 0, npiv, nc);
}

const TallTrailingCtx = struct {
    f: []Real,
    ldf: usize,
    k: usize,
    nr: usize,
};

/// One trailing-column rank-1 update `f[:, j] -= f[:, k]·u`.
fn tallLuTrailingCol(comptime simd: bool, f: []Real, ldf: usize, k: usize, nr: usize, j: usize) void {
    const u = f[k + j * ldf];
    if (simd) {
        var m: usize = k + 1;
        while (m + 4 <= nr) : (m += 4) {
            const lv: V4 = f[m + k * ldf ..][0..4].*;
            const cur: V4 = f[m + j * ldf ..][0..4].*;
            f[m + j * ldf ..][0..4].* = @mulAdd(V4, -lv, @as(V4, @splat(u)), cur);
        }
        while (m < nr) : (m += 1) {
            f[m + j * ldf] = @mulAdd(Real, -f[m + k * ldf], u, f[m + j * ldf]);
        }
    } else {
        var m: usize = k + 1;
        while (m < nr) : (m += 1) {
            f[m + j * ldf] = @mulAdd(Real, -f[m + k * ldf], u, f[m + j * ldf]);
        }
    }
}

fn tallLuTrailingSimdRun(ctx: *TallTrailingCtx, lo: usize, hi: usize) void {
    var t: usize = lo;
    while (t < hi) : (t += 1) tallLuTrailingCol(true, ctx.f, ctx.ldf, ctx.k, ctx.nr, ctx.k + 1 + t);
}

fn tallLuTrailingScalarRun(ctx: *TallTrailingCtx, lo: usize, hi: usize) void {
    var t: usize = lo;
    while (t < hi) : (t += 1) tallLuTrailingCol(false, ctx.f, ctx.ldf, ctx.k, ctx.nr, ctx.k + 1 + t);
}

fn tallLuImpl(
    comptime simd: bool,
    f: []Real,
    ldf: usize,
    nr: usize,
    nc: usize,
    rows: []Idx,
    npiv: usize,
    full: bool,
    opts: dense_core.ThreadOptions,
    piv_begin: usize,
    piv_end: usize,
    update_end: usize,
) !void {
    if (nr < npiv) return error.SingularPivot;
    const hi = if (full) nr else npiv;
    var k: usize = piv_begin;
    while (k < piv_end) : (k += 1) {
        var piv = k;
        var amax = @abs(f[k + k * ldf]);
        var i: usize = k + 1;
        while (i < hi) : (i += 1) {
            const t = @abs(f[i + k * ldf]);
            if (t > amax) {
                amax = t;
                piv = i;
            }
        }
        if (amax == 0) return error.SingularPivot;
        if (piv != k) {
            var j: usize = 0;
            while (j < nc) : (j += 1) {
                const tmp = f[k + j * ldf];
                f[k + j * ldf] = f[piv + j * ldf];
                f[piv + j * ldf] = tmp;
            }
            const tr = rows[k];
            rows[k] = rows[piv];
            rows[piv] = tr;
        }
        const pivot = f[k + k * ldf];
        if (simd) {
            var m: usize = k + 1;
            while (m + 4 <= nr) : (m += 4) {
                const cur: V4 = f[m + k * ldf ..][0..4].*;
                f[m + k * ldf ..][0..4].* = cur / @as(V4, @splat(pivot));
            }
            while (m < nr) : (m += 1) f[m + k * ldf] /= pivot;
        } else {
            var m: usize = k + 1;
            while (m < nr) : (m += 1) f[m + k * ldf] /= pivot;
        }
        const end = @min(update_end, nc);
        const ncols = if (end > k + 1) end - k - 1 else 0;
        if (ncols == 0) continue;
        const work = ncols * (nr - k - 1);
        const nchunks = dense_core.chunksForDims(work, @max(nr, nc), ncols, opts);
        if (nchunks <= 1) {
            var j: usize = k + 1;
            while (j < end) : (j += 1) tallLuTrailingCol(simd, f, ldf, k, nr, j);
        } else {
            var ctx = TallTrailingCtx{ .f = f, .ldf = ldf, .k = k, .nr = nr };
            if (simd) {
                dense_core.runChunked(TallTrailingCtx, &ctx, ncols, nchunks, tallLuTrailingSimdRun, opts.stats);
            } else {
                dense_core.runChunked(TallTrailingCtx, &ctx, ncols, nchunks, tallLuTrailingScalarRun, opts.stats);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Blocked (LAPACK dgetrf-style) partial-pivoting LU
// ---------------------------------------------------------------------------

/// Panel width of the blocked dense LU (LAPACK `dgetrf`'s `NB`). Measured
/// best on the `conv2d_*`/`bandunsym_*` fronts for both types (`LUQR_BLAS3.md`);
/// 128/256 panels were consistently slower.
pub const blocked_nb: usize = 16;

/// Floor of the estimated multiply-add count below which the blocked path is
/// not worth its packing overhead when the workspace has to be allocated for
/// this factorization (measured in `LUQR_BLAS3.md`; the ~20 MB packed-panel
/// buffers plus their page faults cost ~9 ms on the reference host, so the
/// internal-allocation path starts at fronts that save more than that).
pub const blocked_min_work: usize = 1 << 20;

/// Same gate when the caller supplies a reused workspace (the CLI `--bench`
/// loop): the allocation is outside the timed region and only per-front
/// packing overhead remains, so the blocked path wins from much smaller
/// fronts.
pub const blocked_min_work_shared: usize = 1 << 12;

/// True when a `nr×nc` frontal matrix with `npiv` pivots should take the
/// blocked path. Requires at least two panels and a substantial trailing
/// update; small/medium fronts keep the allocation-free scalar/SIMD path.
pub fn blockedWorthwhile(nr: usize, nc: usize, npiv: usize, nb: usize, min_work: usize) bool {
    if (npiv <= nb or nr < 2 * nb or nc < 2 * nb) return false;
    const work = npiv * nr * nc;
    return work >= min_work;
}

/// Persistent workspace of the blocked dense LU: one `blas3` packed-panel
/// workspace (created once per factorization driver) plus the row-major `L11`
/// panel pack reused by the `trsm` solve.
pub const BlockedLuWorkspace = struct {
    nb: usize,
    blas_ws: Blas.Workspace,
    panel: []Real,
    /// Row-major `p×n2` pack of the panel's `U12` block. `blas3`'s `trsm` is
    /// row-major (and has no transpose/right-side variant), so the
    /// column-major block is gathered before the solve and scattered back.
    xbuf: []Real,

    pub fn init(allocator: Allocator, nb: usize, max_threads: usize) !BlockedLuWorkspace {
        var blas_ws = try Blas.Workspace.init(allocator, max_threads);
        errdefer blas_ws.deinit();
        const panel = try allocator.alloc(Real, nb * nb);
        errdefer allocator.free(panel);
        const xbuf = try allocator.alloc(Real, 0);
        return .{ .nb = nb, .blas_ws = blas_ws, .panel = panel, .xbuf = xbuf };
    }

    pub fn deinit(self: *BlockedLuWorkspace) void {
        const allocator = self.blas_ws.allocator;
        allocator.free(self.panel);
        allocator.free(self.xbuf);
        self.blas_ws.deinit();
        self.* = undefined;
    }

    /// Ensure the `U12` pack has room for `len` reals and return it.
    pub fn ensureX(self: *BlockedLuWorkspace, len: usize) ![]Real {
        if (self.xbuf.len < len) {
            self.xbuf = try self.blas_ws.allocator.realloc(self.xbuf, len);
        }
        return self.xbuf[0..len];
    }
};

/// Blocked partial-pivoting LU over the leading `npiv` columns of the
/// `nr×nc` column-major matrix `f` (`ldf` leading dimension), LAPACK
/// `dgetrf`-style:
///
///   * the panel `[k, k+p)` is factored column by column (per-column partial
///     pivoting over rows `k..hi`, full-row interchanges, rank-1 updates
///     restricted to the panel) — pivots, `rows`, and every panel entry are
///     bitwise identical to `tallLuImpl`;
///   * the panel's `L11` is packed row-major with an explicit unit diagonal
///     and applied to `A12` with `blas3`'s blocked `trsmLower` (solve
///     `U12 = L11⁻¹ A12`);
///   * the trailing block is updated with one `blas3` `gemmNn`
///     (`F22 -= L21·U12`), using the column-major storage reinterpreted as
///     the row-major operands of the operand-transposed gemm.
///
/// Only the panel columns reproduce `tallLuImpl` bitwise; the trailing values
/// are mathematically identical but reassociated (tolerance-level factor
/// values, as documented in `LUQR_BLAS3.md`).
pub fn tallLuBlocked(
    comptime simd: bool,
    f: []Real,
    ldf: usize,
    nr: usize,
    nc: usize,
    rows: []Idx,
    npiv: usize,
    full: bool,
    ws: *BlockedLuWorkspace,
    opts: dense_core.ThreadOptions,
) !void {
    if (nr < npiv) return error.SingularPivot;
    const nb = ws.nb;
    var k: usize = 0;
    while (k < npiv) {
        const p = @min(nb, npiv - k);
        // Factor the panel; all `nc` columns take the row interchanges so the
        // trailing block is already permuted, but rank-1 updates stop at the
        // panel edge.
        try tallLuImpl(simd, f, ldf, nr, nc, rows, npiv, full, opts, k, k + p, k + p);
        const cend = k + p;
        k += p;
        if (cend >= nc) continue; // no trailing columns to update
        const n2 = nc - cend;
        const m2 = nr - cend;
        // Pack L11 (p×p row-major, unit diagonal) for the blocked trsm.
        const panel = ws.panel[0 .. p * p];
        {
            var i: usize = 0;
            while (i < p) : (i += 1) {
                var j: usize = 0;
                while (j < i) : (j += 1) panel[i * p + j] = f[(k - p + i) + (k - p + j) * ldf];
                panel[i * p + i] = 1;
                j = i + 1;
                while (j < p) : (j += 1) panel[i * p + j] = 0;
            }
        }
        // U12 = L11⁻¹ A12: gather the panel rows × trailing columns into the
        // row-major `p×n2` pack, solve, and scatter back.
        const xb = try ws.ensureX(p * n2);
        {
            var c: usize = 0;
            while (c < n2) : (c += 1) {
                const src = (k - p) + (cend + c) * ldf;
                const dst = c;
                var i: usize = 0;
                while (i < p) : (i += 1) xb[i * n2 + dst] = f[src + i];
            }
        }
        try Blas.trsmLower(
            &ws.blas_ws,
            panel,
            p,
            xb,
            n2,
            p,
            n2,
            1,
            opts.threads,
            opts.min_elems,
        );
        {
            var c: usize = 0;
            while (c < n2) : (c += 1) {
                const dst = (k - p) + (cend + c) * ldf;
                const src = c;
                var i: usize = 0;
                while (i < p) : (i += 1) f[dst + i] = xb[i * n2 + src];
            }
        }
        // F22 -= L21·U12, with the column-major blocks reinterpreted as the
        // row-major operands of gemmNn (F22ᵀ = n2×m2, U12ᵀ = n2×p,
        // L21ᵀ = p×m2).
        if (m2 > 0) {
            const c_base = cend + cend * ldf;
            const a_base = (k - p) + cend * ldf;
            const b_base = cend + (k - p) * ldf;
            try Blas.gemmNn(
                &ws.blas_ws,
                f[c_base .. c_base + (n2 - 1) * ldf + m2],
                ldf,
                f[a_base .. a_base + (n2 - 1) * ldf + p],
                ldf,
                f[b_base .. b_base + (p - 1) * ldf + m2],
                ldf,
                n2,
                m2,
                p,
                -1,
                1,
                opts.threads,
                opts.min_elems,
            );
        }
    }
}

/// F[ridx[i], cidx[j]] -= sum_k Ld[i,k] * Ud[k,j] with 4-wide SIMD over the
/// dense rows (the supernodal left-looking gather).
pub fn denseGemmSub(
    g: []Real,
    f: []Real,
    ldf: usize,
    ridx: []const Idx,
    cidx: []const Idx,
    ld: []const Real,
    ldd: usize,
    wd: usize,
    ud: []const Real,
    ldu: usize,
) void {
    return denseGemmSubImpl(g, f, ldf, ridx, cidx, ld, ldd, wd, ud, ldu, .{});
}

/// Threaded variant of `denseGemmSub`: the dense product and the scatter are
/// chunked over independent output columns `j` (each keeps its ascending `k`
/// reduction), so `g`/`f` are bitwise identical for any thread count.
/// `threads = 1` is the serial path.
pub fn denseGemmSubThreaded(
    g: []Real,
    f: []Real,
    ldf: usize,
    ridx: []const Idx,
    cidx: []const Idx,
    ld: []const Real,
    ldd: usize,
    wd: usize,
    ud: []const Real,
    ldu: usize,
    opts: dense_core.ThreadOptions,
) void {
    return denseGemmSubImpl(g, f, ldf, ridx, cidx, ld, ldd, wd, ud, ldu, opts);
}

const DenseGemmCtx = struct {
    g: []Real,
    f: []Real,
    ldf: usize,
    ridx: []const Idx,
    cidx: []const Idx,
    ld: []const Real,
    ldd: usize,
    wd: usize,
    ud: []const Real,
    ldu: usize,
    nr: usize,
};

/// Dense-product chunk: columns `j` of `G = Ld·Ud`, each fully owned.
fn denseGemmProdRun(ctx: *DenseGemmCtx, lo: usize, hi: usize) void {
    var j: usize = lo;
    while (j < hi) : (j += 1) {
        var k: usize = 0;
        while (k < ctx.wd) : (k += 1) {
            const u = ctx.ud[k + j * ctx.ldu];
            var i: usize = 0;
            while (i + 4 <= ctx.nr) : (i += 4) {
                const lv: V4 = ctx.ld[i + k * ctx.ldd ..][0..4].*;
                const cur: V4 = ctx.g[i + j * ctx.nr ..][0..4].*;
                ctx.g[i + j * ctx.nr ..][0..4].* = @mulAdd(V4, lv, @as(V4, @splat(u)), cur);
            }
            while (i < ctx.nr) : (i += 1) {
                ctx.g[i + j * ctx.nr] = @mulAdd(Real, ctx.ld[i + k * ctx.ldd], u, ctx.g[i + j * ctx.nr]);
            }
        }
    }
}

/// Scatter chunk: columns `j` of `f`, each fully owned.
fn denseGemmScatterRun(ctx: *DenseGemmCtx, lo: usize, hi: usize) void {
    var j: usize = lo;
    while (j < hi) : (j += 1) {
        const base = ix(ctx.cidx[j]) * ctx.ldf;
        var i: usize = 0;
        while (i < ctx.nr) : (i += 1) {
            ctx.f[ix(ctx.ridx[i]) + base] -= ctx.g[i + j * ctx.nr];
        }
    }
}

fn denseGemmSubImpl(
    g: []Real,
    f: []Real,
    ldf: usize,
    ridx: []const Idx,
    cidx: []const Idx,
    ld: []const Real,
    ldd: usize,
    wd: usize,
    ud: []const Real,
    ldu: usize,
    opts: dense_core.ThreadOptions,
) void {
    const nr = ridx.len;
    const nc = cidx.len;
    if (nr == 0 or nc == 0) return;
    @memset(g[0 .. nr * nc], 0);
    var ctx = DenseGemmCtx{
        .g = g,
        .f = f,
        .ldf = ldf,
        .ridx = ridx,
        .cidx = cidx,
        .ld = ld,
        .ldd = ldd,
        .wd = wd,
        .ud = ud,
        .ldu = ldu,
        .nr = nr,
    };

    // dense G = Ld * Ud (SIMD over the contiguous Ld/rows dimension)
    const prod_work = nr * nc * wd;
    const max_side = @max(nr, nc);
    const prod_chunks = dense_core.chunksForDims(prod_work, max_side, nc, opts);
    if (prod_chunks <= 1) {
        denseGemmProdRun(&ctx, 0, nc);
    } else {
        dense_core.runChunked(DenseGemmCtx, &ctx, nc, prod_chunks, denseGemmProdRun, opts.stats);
    }

    // scatter-subtract into the frontal matrix
    const scatter_work = nr * nc;
    const scatter_chunks = dense_core.chunksForDims(scatter_work, max_side, nc, opts);
    if (scatter_chunks <= 1) {
        denseGemmScatterRun(&ctx, 0, nc);
    } else {
        dense_core.runChunked(DenseGemmCtx, &ctx, nc, scatter_chunks, denseGemmScatterRun, opts.stats);
    }
}

// ---------------------------------------------------------------------------
// Gilbert–Peierls left-looking sparse LU (port of gilbert_peierls.jl)
// ---------------------------------------------------------------------------

const GpFrame = struct { node: usize, q: usize, end: usize };

fn gpReachIter(
    j0: usize,
    lp: []const Idx,
    li: []const Idx,
    pinv: []const Idx,
    marked: []usize,
    stack: []usize,
    frames: []GpFrame,
    top_in: usize,
    k: usize,
) usize {
    const j = j0;
    if (marked[j] == k) return top_in;
    marked[j] = k;
    var top = top_in;
    var depth: usize = 0;
    var node: usize = j0;
    var jj: usize = j;
    var q: usize = ix(lp[jj - 1]) + 1;
    var end: usize = ix(lp[jj]);
    while (true) {
        var descended = false;
        while (q < end) : (q += 1) {
            const r = ix(li[q - 1]);
            const pj = pinv[r];
            if (pj != 0) {
                const j2: usize = @intCast(pj);
                if (marked[j2] != k) {
                    frames[depth] = .{ .node = node, .q = q + 1, .end = end };
                    depth += 1;
                    node = j2;
                    jj = j2;
                    marked[jj] = k;
                    q = ix(lp[jj - 1]) + 1;
                    end = ix(lp[jj]);
                    descended = true;
                    break;
                }
            }
        }
        if (descended) continue;
        stack[top] = node;
        top -= 1;
        if (depth == 0) break;
        depth -= 1;
        const fr = frames[depth];
        node = fr.node;
        jj = node;
        q = fr.q;
        end = fr.end;
    }
    return top;
}

fn growLuArrays(
    allocator: Allocator,
    row: *[]Idx,
    val: *[]Real,
    cap: *usize,
    need: usize,
) !void {
    if (need <= cap.*) return;
    const newcap = @max(need, cap.* * 2 + 64);
    row.* = try allocator.realloc(row.*, newcap);
    val.* = try allocator.realloc(val.*, newcap);
    cap.* = newcap;
}

fn shiftedAlloc(comptime T: type, sa: std.mem.Allocator, len: usize, sets: usize) ![]T {
    const per_line = 64 / @sizeOf(T);
    const shift = sets * per_line;
    const raw = try sa.alloc(T, len + shift);
    return raw[shift .. shift + len];
}

const CoreLu = struct {
    L: Csc,
    U: Csc,
    p: []Idx,
};

fn finishCoreLu(
    allocator: Allocator,
    fac_alloc: Allocator,
    n: usize,
    core: CoreLu,
    attach_placeholders: bool,
    fa: *LuFactorArena,
) !LuFactor {
    var cleanup = true;
    defer if (cleanup) {
        var l = core.L;
        l.deinit(fac_alloc);
        var u = core.U;
        u.deinit(fac_alloc);
        fac_alloc.free(core.p);
    };
    const ip = try invPerm1(fac_alloc, core.p, n);
    errdefer fac_alloc.free(ip);
    var rones: []Real = @constCast(&[_]Real{});
    var cones: []Real = @constCast(&[_]Real{});
    var qperm: []Idx = @constCast(&[_]Idx{});
    var iqperm: []Idx = @constCast(&[_]Idx{});
    if (attach_placeholders) {
        rones = try allocator.alloc(Real, n + 1);
        errdefer allocator.free(rones);
        @memset(rones, 1.0);
        cones = try allocator.alloc(Real, n + 1);
        errdefer allocator.free(cones);
        @memset(cones, 1.0);
        qperm = try identityPerm(allocator, n);
        errdefer allocator.free(qperm);
        iqperm = try identityPerm(allocator, n);
    }
    const arena = fa.take();
    cleanup = false;
    return .{
        .n = n,
        .L = core.L,
        .U = core.U,
        .p = core.p,
        .ip = ip,
        .q = qperm,
        .iq = iqperm,
        .R = rones,
        .C = cones,
        .arena = arena,
    };
}

const BlockDiagInfo = struct { max_block: usize, cap_l: usize };

fn detectBlockDiagonal(m: *const matrices.Mat, n: usize) ?BlockDiagInfo {
    const max_block: usize = 64;
    var b0: usize = 0;
    var blocks: usize = 0;
    var cap_l: usize = 1;
    var max_m: usize = 0;
    while (b0 < n) {
        var end = b0;
        var nnzb: usize = 0;
        var j = b0;
        while (j <= end and j < n) : (j += 1) {
            const c0: usize = @intCast(m.colptr[j] - 1);
            const c1: usize = @intCast(m.colptr[j + 1] - 1);
            nnzb += c1 - c0;
            var p = c0;
            while (p < c1) : (p += 1) {
                const r: usize = @intCast(m.rowval[p] - 1);
                if (r < b0 or r >= n) return null;
                if (r > end) {
                    end = r;
                    if (end - b0 + 1 > max_block) return null;
                }
            }
        }
        const bm = end - b0 + 1;
        if (bm == 0) return null;
        if (nnzb * 2 < bm * bm) return null;
        if (bm > max_m) max_m = bm;
        blocks += 1;
        cap_l += bm * (bm + 1) / 2;
        b0 = end + 1;
    }
    if (blocks < 2) return null;
    return .{ .max_block = max_m, .cap_l = cap_l };
}

fn blockDiagonalLu(allocator: Allocator, m: *const matrices.Mat, tol: Real) !?CoreLu {
    if (tol > 0) return null;
    const n = try toUsize(m.n);
    const nnz = try toUsize(m.nnz);
    if (m.colptr.len != n + 1 or m.rowval.len != nnz) return error.BadMatrix;
    const info = detectBlockDiagonal(m, n) orelse return null;

    const sa = luTempArena();
    const fmax = try sa.alloc(Real, info.max_block * info.max_block);
    const row_id = try sa.alloc(Idx, info.max_block);

    const Lp = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(Lp);
    const Up = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(Up);
    const p = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(p);
    var Li = try allocator.alloc(Idx, info.cap_l);
    errdefer allocator.free(Li);
    var Lx = try allocator.alloc(Real, info.cap_l);
    errdefer allocator.free(Lx);
    var Ui = try allocator.alloc(Idx, info.cap_l);
    errdefer allocator.free(Ui);
    var Ux = try allocator.alloc(Real, info.cap_l);
    errdefer allocator.free(Ux);
    Lp[0] = 1;
    Up[0] = 1;
    p[0] = 0;
    var li_len: usize = 0;
    var ui_len: usize = 0;
    const Vec = @Vector(4, Real);

    var b0: usize = 0;
    while (b0 < n) {
        var end = b0;
        var j = b0;
        while (j <= end and j < n) : (j += 1) {
            const c0: usize = @intCast(m.colptr[j] - 1);
            const c1: usize = @intCast(m.colptr[j + 1] - 1);
            var q = c0;
            while (q < c1) : (q += 1) {
                const r: usize = @intCast(m.rowval[q] - 1);
                if (r > end) end = r;
            }
        }
        const bm = end - b0 + 1;
        const f = fmax[0 .. bm * bm];
        @memset(f, 0);
        j = b0;
        while (j <= end) : (j += 1) {
            const c0: usize = @intCast(m.colptr[j] - 1);
            const c1: usize = @intCast(m.colptr[j + 1] - 1);
            const lc = j - b0;
            var q = c0;
            while (q < c1) : (q += 1) {
                const r: usize = @intCast(m.rowval[q] - 1);
                f[(r - b0) + lc * bm] = m.nzval[q];
            }
        }
        var rq: usize = 0;
        while (rq < bm) : (rq += 1) row_id[rq] = @intCast(b0 + rq + 1);

        var k: usize = 0;
        while (k < bm) : (k += 1) {
            var piv = k;
            var amax = @abs(f[k * bm + k]);
            var ii: usize = k + 1;
            while (ii < bm) : (ii += 1) {
                const a = @abs(f[k * bm + ii]);
                if (a > amax) {
                    amax = a;
                    piv = ii;
                }
            }
            if (amax == 0 or !std.math.isFinite(amax)) return error.SingularPivot;
            if (piv != k) {
                var jj: usize = 0;
                while (jj < bm) : (jj += 1) {
                    const tmp = f[jj * bm + k];
                    f[jj * bm + k] = f[jj * bm + piv];
                    f[jj * bm + piv] = tmp;
                }
                const tr = row_id[k];
                row_id[k] = row_id[piv];
                row_id[piv] = tr;
            }
            const pivot = f[k * bm + k];
            if (pivot == 0 or !std.math.isFinite(pivot)) return error.SingularPivot;
            const inv = 1.0 / pivot;
            ii = k + 1;
            while (ii < bm) : (ii += 1) f[k * bm + ii] *= inv;
            var jc: usize = k + 1;
            while (jc < bm) : (jc += 1) {
                const u = f[jc * bm + k];
                if (u == 0) continue;
                const dst = f[jc * bm + k + 1 .. jc * bm + bm];
                const src = f[k * bm + k + 1 .. k * bm + bm];
                const av: Vec = @splat(u);
                var t: usize = 0;
                while (t + 4 <= dst.len) : (t += 4) {
                    const dv: Vec = dst[t..][0..4].*;
                    const sv: Vec = src[t..][0..4].*;
                    dst[t..][0..4].* = dv - sv * av;
                }
                while (t < dst.len) : (t += 1) dst[t] -= src[t] * u;
            }
        }
        k = 0;
        while (k < bm) : (k += 1) {
            const col1: usize = b0 + k + 1;
            p[col1] = row_id[k];
            Li[li_len] = @intCast(col1);
            Lx[li_len] = 1.0;
            li_len += 1;
            var ir: usize = k + 1;
            while (ir < bm) : (ir += 1) {
                const lv = f[k * bm + ir];
                if (lv != 0) {
                    Li[li_len] = @intCast(b0 + ir + 1);
                    Lx[li_len] = lv;
                    li_len += 1;
                }
            }
            Lp[col1] = @intCast(li_len + 1);
            ir = 0;
            while (ir <= k) : (ir += 1) {
                const uv = f[k * bm + ir];
                if (uv != 0) {
                    Ui[ui_len] = @intCast(b0 + ir + 1);
                    Ux[ui_len] = uv;
                    ui_len += 1;
                }
            }
            Up[col1] = @intCast(ui_len + 1);
        }
        b0 = end + 1;
    }
    Li = try allocator.realloc(Li, li_len);
    Lx = try allocator.realloc(Lx, li_len);
    Ui = try allocator.realloc(Ui, ui_len);
    Ux = try allocator.realloc(Ux, ui_len);
    return .{
        .L = Csc{ .n = n, .colptr = Lp, .rowval = Li, .nzval = Lx },
        .U = Csc{ .n = n, .colptr = Up, .rowval = Ui, .nzval = Ux },
        .p = p,
    };
}

fn gilbertPeierlsCore(
    allocator: Allocator,
    m: *const matrices.Mat,
    tol: Real,
    hint: usize,
) !CoreLu {
    const n = try toUsize(m.n);
    const nnz = try toUsize(m.nnz);
    const hint_cap = if (hint > 0) (hint + 1) >> 1 else 0;
    const init_cap = @max(nnz + n + 8, @max(2 * n + 8, hint_cap + 2));
    const lp = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(lp);
    const up = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(up);
    var li_cap = init_cap;
    var li = try allocator.alloc(Idx, li_cap);
    errdefer allocator.free(li);
    var lx = try allocator.alloc(Real, li_cap);
    errdefer allocator.free(lx);
    var ui_cap = init_cap;
    var ui = try allocator.alloc(Idx, ui_cap);
    errdefer allocator.free(ui);
    var ux = try allocator.alloc(Real, ui_cap);
    errdefer allocator.free(ux);
    lp[0] = 1;
    up[0] = 1;
    var li_len: usize = 0;
    var ui_len: usize = 0;

    const sa = luTempArena();
    const pinv = try shiftedAlloc(Idx, sa, n + 1, 1);
    @memset(pinv, 0);
    const p = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(p);
    @memset(p, 0);
    const x = try shiftedAlloc(Real, sa, n + 1, 2);
    @memset(x, 0);
    const marked = try shiftedAlloc(usize, sa, n + 1, 3);
    @memset(marked, 0);
    const xmark = try shiftedAlloc(usize, sa, n + 1, 4);
    @memset(xmark, 0);
    const stack = try shiftedAlloc(usize, sa, n + 1, 5);
    const pattern = try shiftedAlloc(usize, sa, n + 1, 6);
    const frames = try sa.alloc(GpFrame, n + 1);

    var k: usize = 1;
    while (k <= n) : (k += 1) {
        var np: usize = 0;
        const se = mcolptr(m, k);
        var c = se[0];
        while (c < se[1]) : (c += 1) {
            const i: usize = @intCast(m.rowval[c]);
            x[i] += m.nzval[c];
            if (xmark[i] != k) {
                xmark[i] = k;
                np += 1;
                pattern[np] = i;
            }
        }
        var top: usize = n;
        c = se[0];
        while (c < se[1]) : (c += 1) {
            const i: usize = @intCast(m.rowval[c]);
            if (pinv[i] != 0) {
                const pj = ix(pinv[i]);
                if (marked[pj] != k) {
                    top = gpReachIter(pj, lp, li, pinv, marked, stack, frames, top, k);
                }
            }
        }
        var j = top + 1;
        while (j <= n) : (j += 1) {
            const jj = stack[j];
            const i = ix(p[jj]);
            const xj = x[i];
            if (xj == 0) continue;
            var q = ix(lp[jj - 1]) + 1;
            const end = ix(lp[jj]);
            while (q < end) : (q += 1) {
                const r = ix(li[q - 1]);
                x[r] -= lx[q - 1] * xj;
                if (xmark[r] != k) {
                    xmark[r] = k;
                    np += 1;
                    pattern[np] = r;
                }
            }
        }
        var ipiv: usize = 0;
        var amax: Real = 0;
        var jp: usize = 1;
        while (jp <= np) : (jp += 1) {
            const i = pattern[jp];
            if (pinv[i] != 0) continue;
            const t = @abs(x[i]);
            if (t > amax) {
                amax = t;
                ipiv = i;
            }
        }
        if (ipiv == 0) return error.SingularPivot;
        const pivot = x[ipiv];
        if (pivot == 0) return error.SingularPivot;

        try growLuArrays(allocator, &ui, &ux, &ui_cap, ui_len + np + 2);
        try growLuArrays(allocator, &li, &lx, &li_cap, li_len + np + 2);

        // Mark the pivot first, then emit U and L in one pass over the
        // nonzero pattern (U entries for pivotal rows in pattern order, the
        // diagonal appended last; L unit diagonal first, then the multipliers).
        pinv[ipiv] = @intCast(k);
        p[k] = @intCast(ipiv);
        li[li_len] = @intCast(ipiv);
        lx[li_len] = 1.0;
        li_len += 1;
        jp = 1;
        while (jp <= np) : (jp += 1) {
            const i = pattern[jp];
            const v = x[i];
            if (v == 0 or i == ipiv) continue;
            const pi = pinv[i];
            if (pi != 0) {
                ui[ui_len] = pi;
                ux[ui_len] = v;
                ui_len += 1;
            } else {
                const lv = v / pivot;
                if (tol <= 0 or @abs(lv) > tol) {
                    li[li_len] = @intCast(i);
                    lx[li_len] = lv;
                    li_len += 1;
                }
            }
        }
        ui[ui_len] = @intCast(k);
        ux[ui_len] = pivot;
        ui_len += 1;
        up[k] = @intCast(ui_len + 1);
        lp[k] = @intCast(li_len + 1);

        jp = 1;
        while (jp <= np) : (jp += 1) x[pattern[jp]] = 0;
    }

    // L row indices to pivot order
    var q: usize = 0;
    while (q < li_len) : (q += 1) li[q] = pinv[ix(li[q])];

    li = try allocator.realloc(li, li_len);
    lx = try allocator.realloc(lx, li_len);
    ui = try allocator.realloc(ui, ui_len);
    ux = try allocator.realloc(ux, ui_len);
    return .{
        .L = Csc{ .n = n, .colptr = lp, .rowval = li, .nzval = lx },
        .U = Csc{ .n = n, .colptr = up, .rowval = ui, .nzval = ux },
        .p = p,
    };
}

/// Gilbert-Peierls LU with partial pivoting. Input must already be scaled and
/// column-permuted; `q` is stored unchanged in the result.
pub fn gilbertPeierlsLu(
    allocator: Allocator,
    m: *const matrices.Mat,
    tol: Real,
) !LuFactor {
    return gilbertPeierlsLuEx(allocator, m, tol, true, true, 0);
}

/// Gilbert-Peierls LU variant that can omit placeholder `q`/`iq`/`R`/`C`
/// allocations when the caller attaches the resolved ordering and scaling.
pub fn gilbertPeierlsLuEx(
    allocator: Allocator,
    m: *const matrices.Mat,
    tol: Real,
    attach_placeholders: bool,
    pool_factor: bool,
    hint: usize,
) !LuFactor {
    const n = try toUsize(m.n);
    if (m.colptr.len != n + 1) return error.BadMatrix;
    if (m.rowval.len != try toUsize(m.nnz)) return error.BadMatrix;
    var fa = LuFactorArena.init(allocator, pool_factor);
    defer fa.releaseOnError();
    const fac_alloc = fa.alloc();
    const core = if (try blockDiagonalLu(fac_alloc, m, tol)) |b|
        b
    else
        try gilbertPeierlsCore(fac_alloc, m, tol, hint);
    return finishCoreLu(allocator, fac_alloc, n, core, attach_placeholders, &fa);
}

fn identityPerm(allocator: Allocator, n: usize) ![]Idx {
    const p = try allocator.alloc(Idx, n + 1);
    var j: usize = 0;
    while (j <= n) : (j += 1) p[j] = @intCast(j);
    return p;
}

// ---------------------------------------------------------------------------
// Factor types and options
// ---------------------------------------------------------------------------

pub const Method = enum { multifrontal, supernodal, gilbert_peierls, klu };
pub const Pivot = enum { full, within };
pub const Ordering = enum { natural, amd };

pub const max_effective_threads: usize = 4;

pub const Options = struct {
    method: Method = .multifrontal,
    pivot: Pivot = .full,
    /// Optional override of the dense supernode width cap (0 = automatic).
    max_width_override: usize = 0,
    /// Column ordering for multifrontal/supernodal (KLU orders per block).
    ordering: Ordering = .natural,
    supernode_min: usize = 16,
    /// Drop L entries with |l| <= tol when tol > 0 (incomplete LU).
    tol: Real = 0.0,
    /// Sum scaling (KLU's default; Curtis–Reid equilibration): R·A·C.
    scale: bool = true,
    /// Deterministic subtree/block parallelism (1 = serial).
    threads: usize = 1,
    /// Work gate for the intra-front kernels (multiply-add estimate); below it
    /// the dense front updates run serial.
    min_elems: usize = dense_core.min_parallel_elems,
    /// Dimension gate for the intra-front kernels: a front whose larger side
    /// is below this stays serial even when `min_elems` is cleared (a 320²
    /// dense front has plenty of elements but too few columns to amortize a
    /// spawn). `1` disables the gate (tests).
    min_side: usize = dense_core.min_parallel_side,
    /// Take the blocked BLAS-3 dense LU path when the front is large enough
    /// (`blockedWorthwhile`); default on, `--no-blocked` disables it.
    blocked: bool = true,
    /// Blocked-path panel width (LAPACK `dgetrf`'s `NB`); `0` = build default.
    blocked_nb: usize = 0,
    /// Blocked-path work gate override (tests/tuning); `0` = build default.
    blocked_min_work: usize = 0,
    /// Optional caller-owned blocked-LU workspace, created once and reused
    /// across factorizations (the CLI `--bench` loop does this so the ~20 MB
    /// packed-panel buffers are paid outside the timed region). Only honored
    /// when the factorization runs a single frontal worker; with subtree
    /// threads each worker lazily allocates its own.
    blocked_ws: ?*BlockedLuWorkspace = null,
    /// Pool factor array storage in one process-warm arena on the C-allocator
    /// path (internal: disabled when a KLU block copies the factor slices into
    /// the enclosing KLU factor).
    pool_factor: bool = true,
    /// Internal: when false, omit the placeholder identity `q`/`iq`/`R`/`C`
    /// allocations. The caller (`api_helpers.luFactorize`) immediately replaces
    /// them with the analysis permutation and scaling arrays, so allocating
    /// temporary placeholders only to free them is pure overhead. Standalone
    /// callers keep the default `true` and receive self-contained arrays.
    attach_placeholders: bool = true,
    /// Optional precomputed column permutation (1-based, len n+1) overriding
    /// ordering selection. Used by pattern caches to skip ordering analysis.
    q_override: ?[]const Idx = null,
};

/// Sparse LU factor `A[p, q] = L·U` with unit lower `L` and upper `U`, both CSC
/// with rows in pivot order; `R`/`C` are the sum-scaling diagonals of
/// `Â = R·A·C` (`R`/`C` are length n+1, index 0 dummy).
pub const LuFactor = struct {
    n: usize,
    L: Csc,
    U: Csc,
    p: []Idx,
    ip: []Idx,
    q: []Idx,
    iq: []Idx,
    R: []Real,
    C: []Real,
    /// Pooled backing arena for L/U/p/ip on the C-allocator path (null for
    /// workspaces/tests/non-C allocators). q/iq/R/C always stay individually
    /// owned because callers replace/free those slots directly.
    arena: ?std.heap.ArenaAllocator = null,

    pub fn deinit(self: *LuFactor, allocator: Allocator) void {
        if (self.arena) |*a| {
            g_lu_factor_pool.release(a, true);
            allocator.free(self.q);
            allocator.free(self.iq);
            allocator.free(self.R);
            allocator.free(self.C);
            self.* = undefined;
            return;
        }
        self.L.deinit(allocator);
        self.U.deinit(allocator);
        allocator.free(self.p);
        allocator.free(self.ip);
        allocator.free(self.q);
        allocator.free(self.iq);
        allocator.free(self.R);
        allocator.free(self.C);
        self.* = undefined;
    }

    /// Solve `A x = b` (sum scaling + row pivot + L/U triangular solves +
    /// column un-permutation + column scaling), writing to `x`; `bp` must have
    /// length at least `n + 1`. `b` and `x` may alias.
    pub fn solveInto(
        self: *const LuFactor,
        b: []const Real,
        x: []Real,
        noalias bp: []Real,
    ) !void {
        return self.solveParts(b, x, bp, self.R, self.C);
    }

    fn solveParts(
        self: *const LuFactor,
        b: []const Real,
        x: []Real,
        noalias bp: []Real,
        noalias row_scale: []const Real,
        noalias col_scale: []const Real,
    ) !void {
        const n = self.n;
        if (b.len != n or x.len != n) return error.DimensionMismatch;
        if (bp.len < n + 1) return error.BadWorkspace;
        // Fuse row scaling into the permutation gather and column scaling
        // into the inverse-permutation scatter (one pass each, alias-safe
        // because the intermediate `bp` is distinct from `b`/`x`).
        var i: usize = 1;
        while (i <= n) : (i += 1) {
            const row: usize = ix(self.p[i]) - 1;
            bp[i] = b[row] * row_scale[row + 1];
        }
        // forward: L y = bp (unit diagonal is the first entry of each column)
        const Lp = self.L.colptr;
        const Li = self.L.rowval;
        const Lx = self.L.nzval;
        const Up = self.U.colptr;
        const Ui = self.U.rowval;
        const Ux = self.U.nzval;
        var j: usize = 1;
        while (j <= n) : (j += 1) {
            const yj = bp[j];
            const p0: usize = @intCast(Lp[j - 1]);
            const p1: usize = @intCast(Lp[j] - 1);
            var p = p0;
            while (p < p1) : (p += 1) {
                bp[@intCast(Li[p])] -= Lx[p] * yj;
            }
        }
        // backward: U x = bp (diagonal is the last entry of each column)
        j = n;
        while (j >= 1) : (j -= 1) {
            const plast: usize = @intCast(Up[j] - 2);
            bp[j] /= Ux[plast];
            const xj = bp[j];
            const p0: usize = @intCast(Up[j - 1] - 1);
            var p = p0;
            while (p < plast) : (p += 1) {
                bp[@intCast(Ui[p])] -= Ux[p] * xj;
            }
        }
        j = 1;
        while (j <= n) : (j += 1) {
            const col: usize = ix(self.q[j]) - 1;
            x[col] = bp[j] * col_scale[col + 1];
        }
    }

    /// Solve `A x = b` in place (port of `ldiv!(F::LuFactor, b)`).
    pub fn solve(self: *const LuFactor, allocator: Allocator, b: []Real) !void {
        const n = self.n;
        if (b.len != n) return error.DimensionMismatch;
        const bp = try allocator.alloc(Real, n + 1);
        defer allocator.free(bp);
        const tmp = try allocator.alloc(Real, n);
        defer allocator.free(tmp);
        try self.solveInto(b, tmp, bp);
        @memcpy(b, tmp);
    }

    pub fn nnzL(self: *const LuFactor) usize {
        return self.L.nnz();
    }

    pub fn nnzU(self: *const LuFactor) usize {
        return self.U.nnz();
    }
};

/// One KLU BTF diagonal block: local factor of `Bk[:, pcol]`.
pub const Block = struct {
    n: usize,
    L: Csc,
    U: Csc,
    p: []Idx,
    ip: []Idx,
    /// local inverse column permutation (1-based), len n+1.
    blkiq: []Idx,

    pub fn deinit(self: *Block, allocator: Allocator) void {
        // `blkiq` is owned by the enclosing KluFactor (it is shared between the
        // block and `KluFactor.blkiq`), so it is freed there.
        self.L.deinit(allocator);
        self.U.deinit(allocator);
        allocator.free(self.p);
        allocator.free(self.ip);
        self.* = undefined;
    }
};

/// KLU-style BTF LU factor: `A[p,q]` is block upper-triangular, each diagonal
/// block factored as `L·U`, and `offB` stores the strictly-upper-block
/// coupling used by block back-substitution.
pub const KluFactor = struct {
    n: usize,
    blocks: []Block,
    /// 0-based offsets into `blk_cols`, len nblocks+1.
    blk_start: []Idx,
    /// global B indices (1-based) of the block positions concatenated.
    blk_cols: []Idx,
    offB: Csc,
    p: []Idx,
    q: []Idx,
    iq: []Idx,
    blkiq: [][]Idx,
    R: []Real,
    C: []Real,
    /// Pooled backing arena for blocks/blk_start/blk_cols/offB/p/q/iq on the
    /// single-thread C-allocator path; `blkiq` and `R`/`C` stay caller-owned.
    arena: ?std.heap.ArenaAllocator = null,

    pub fn deinit(self: *KluFactor, allocator: Allocator) void {
        if (self.arena) |*a| {
            g_klu_factor_pool.release(a, true);
            for (self.blkiq) |iq| allocator.free(iq);
            allocator.free(self.blkiq);
            allocator.free(self.R);
            allocator.free(self.C);
            self.* = undefined;
            return;
        }
        for (self.blocks) |*blk| blk.deinit(allocator);
        allocator.free(self.blocks);
        allocator.free(self.blk_start);
        allocator.free(self.blk_cols);
        self.offB.deinit(allocator);
        allocator.free(self.p);
        allocator.free(self.q);
        allocator.free(self.iq);
        for (self.blkiq) |iq| allocator.free(iq);
        allocator.free(self.blkiq);
        allocator.free(self.R);
        allocator.free(self.C);
        self.* = undefined;
    }

    /// Block back-substitution over `A x = b` writing to `x`; `work` must
    /// have length at least `5 * (n + 1)` (partitioned into `bp`, `w`, `z`,
    /// `rhs`, and per-block scratch). `b` and `x` may alias.
    pub fn solveInto(
        self: *const KluFactor,
        b: []const Real,
        x: []Real,
        noalias work: []Real,
    ) !void {
        return self.solveParts(b, x, work, self.R, self.C);
    }

    fn solveParts(
        self: *const KluFactor,
        b: []const Real,
        x: []Real,
        noalias work: []Real,
        noalias row_scale: []const Real,
        noalias col_scale: []const Real,
    ) !void {
        const n = self.n;
        if (b.len != n or x.len != n) return error.DimensionMismatch;
        const stride = n + 1;
        if (work.len < 5 * stride) return error.BadWorkspace;
        const bp = work[0..stride];
        const w = work[stride .. 2 * stride];
        const z = work[2 * stride .. 3 * stride];
        const rhs = work[3 * stride .. 4 * stride];
        const blkbp = work[4 * stride .. 5 * stride];
        @memset(w, 0);
        @memset(z, 0);
        var i: usize = 1;
        while (i <= n) : (i += 1) {
            const row: usize = ix(self.p[i]) - 1;
            bp[i] = b[row] * row_scale[row + 1];
        }
        var k: usize = self.blocks.len;
        while (k >= 1) : (k -= 1) {
            const start = ix(self.blk_start[k - 1]);
            const len = ix(self.blk_start[k]) - start;
            var jj: usize = 0;
            while (jj < len) : (jj += 1) {
                const c = ix(self.blk_cols[start + jj]);
                rhs[jj] = bp[c] - w[c];
            }
            const blk = &self.blocks[k - 1];
            try solveBlockInto(blk, rhs[0..len], blkbp[0 .. len + 1]);
            jj = 0;
            while (jj < len) : (jj += 1) {
                z[ix(self.blk_cols[start + jj])] = rhs[ix(self.blkiq[k - 1][jj + 1]) - 1];
            }
            jj = 0;
            while (jj < len) : (jj += 1) {
                const c = ix(self.blk_cols[start + jj]);
                const zj = z[c];
                if (zj == 0) continue;
                var q = ix(self.offB.colptr[c - 1]);
                const end = ix(self.offB.colptr[c]);
                while (q < end) : (q += 1) w[ix(self.offB.rowval[q - 1])] += self.offB.nzval[q - 1] * zj;
            }
        }
        i = 1;
        while (i <= n) : (i += 1) x[i - 1] = z[ix(self.iq[i])] * col_scale[i];
    }

    /// Block back-substitution over `A x = b`, port of `ldiv!(F::KluFactor, b)`.
    pub fn solve(self: *const KluFactor, allocator: Allocator, b: []Real) !void {
        const n = self.n;
        if (b.len != n) return error.DimensionMismatch;
        const work = try allocator.alloc(Real, 5 * (n + 1));
        defer allocator.free(work);
        const tmp = try allocator.alloc(Real, n);
        defer allocator.free(tmp);
        try self.solveInto(b, tmp, work);
        @memcpy(b, tmp);
    }

    pub fn nnzL(self: *const KluFactor) usize {
        var s: usize = 0;
        for (self.blocks) |blk| s += blk.L.nnz();
        return s;
    }

    pub fn nnzU(self: *const KluFactor) usize {
        var s: usize = self.offB.nnz();
        for (self.blocks) |blk| s += blk.U.nnz();
        return s;
    }
};

/// Local solve of one KLU block (unit-lower L, upper U, q = identity),
/// writing in place into `b` using caller scratch `bp` of length >= n + 1.
pub fn solveBlockInto(blk: *const Block, b: []Real, bp: []Real) !void {
    const n = blk.n;
    if (b.len != n) return error.DimensionMismatch;
    if (bp.len < n + 1) return error.BadWorkspace;
    // x = b[p]
    var i: usize = 1;
    while (i <= n) : (i += 1) bp[i] = b[ix(blk.p[i]) - 1];
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const yj = bp[j];
        var q = ix(blk.L.colptr[j - 1]) + 1;
        const end = ix(blk.L.colptr[j]);
        while (q < end) : (q += 1) bp[ix(blk.L.rowval[q - 1])] -= blk.L.nzval[q - 1] * yj;
    }
    j = n;
    while (j >= 1) : (j -= 1) {
        const qlast = ix(blk.U.colptr[j] - 1);
        bp[j] /= blk.U.nzval[qlast - 1];
        const xj = bp[j];
        var q = ix(blk.U.colptr[j - 1]);
        while (q < qlast) : (q += 1) bp[ix(blk.U.rowval[q - 1])] -= blk.U.nzval[q - 1] * xj;
    }
    i = 1;
    while (i <= n) : (i += 1) b[i - 1] = bp[i];
}

/// Local solve of one KLU block allocating its permutation scratch.
pub fn solveBlock(blk: *const Block, allocator: Allocator, b: []Real) !void {
    const n = blk.n;
    if (b.len != n) return error.DimensionMismatch;
    const bp = try allocator.alloc(Real, n + 1);
    defer allocator.free(bp);
    try solveBlockInto(blk, b, bp);
}

pub const Factor = union(enum) {
    lu: LuFactor,
    klu: KluFactor,

    pub fn deinit(self: *Factor, allocator: Allocator) void {
        switch (self.*) {
            .lu => |*f| f.deinit(allocator),
            .klu => |*f| f.deinit(allocator),
        }
        self.* = undefined;
    }

    pub fn solve(self: *const Factor, allocator: Allocator, b: []Real) !void {
        switch (self.*) {
            .lu => |*f| try f.solve(allocator, b),
            .klu => |*f| try f.solve(allocator, b),
        }
    }

    pub fn n(self: *const Factor) usize {
        return switch (self.*) {
            .lu => |f| f.n,
            .klu => |f| f.n,
        };
    }

    pub fn nnzL(self: *const Factor) usize {
        return switch (self.*) {
            .lu => |f| f.nnzL(),
            .klu => |f| f.nnzL(),
        };
    }

    pub fn nnzU(self: *const Factor) usize {
        return switch (self.*) {
            .lu => |f| f.nnzU(),
            .klu => |f| f.nnzU(),
        };
    }
};

// ---------------------------------------------------------------------------
// Shared LU symbolic analysis: etree of AᴴA, supernodes, assembly tree
// ---------------------------------------------------------------------------

const LuSym = struct {
    n: usize,
    /// Exact A^T A Cholesky off-diagonal fill (sum of column counts minus n),
    /// a close estimate of each LU factor's nnz used to size output lists.
    fill_est: usize,
    parent: []Idx,
    pos: []usize,
    subsize: []usize,
    sup: LuSupernodes,
    /// 0-based parent supernode, `ns` sentinel for a root.
    sub_parent: []usize,
    children_ptr: []usize,
    children_list: []usize,
    /// leftmost[r] = first nonzero column of row r (n+1 sentinel).
    leftmost: []usize,
    /// Row-wise CSR of A (0-based columns), `aptr` len n+1.
    aptr: []usize,
    acol: []usize,
    /// Values aligned with `acol`.
    aval: []Real,
    /// Rows bucketed by the postorder position of their leftmost column:
    /// bucket p (1..n) spans `rb_ptr[p]..rb_ptr[p+1]` in `rb_list`.
    rb_ptr: []usize,
    rb_list: []Idx,

    fn deinit(self: *LuSym, allocator: Allocator) void {
        if (self.parent.len > 0) allocator.free(self.parent);
        if (self.pos.len > 0) allocator.free(self.pos);
        if (self.subsize.len > 0) allocator.free(self.subsize);
        if (self.sup.first.len > 0) self.sup.deinit(allocator);
        if (self.sub_parent.len > 0) allocator.free(self.sub_parent);
        if (self.children_ptr.len > 0) allocator.free(self.children_ptr);
        if (self.children_list.len > 0) allocator.free(self.children_list);
        if (self.leftmost.len > 0) allocator.free(self.leftmost);
        if (self.aptr.len > 0) allocator.free(self.aptr);
        if (self.acol.len > 0) allocator.free(self.acol);
        if (self.aval.len > 0) allocator.free(self.aval);
        if (self.rb_ptr.len > 0) allocator.free(self.rb_ptr);
        if (self.rb_list.len > 0) allocator.free(self.rb_list);
        self.* = undefined;
    }
};

/// Exact column counts of the Cholesky factor of A^T A (faer
/// `ghost_column_counts_aat` / Davis row-subtree algorithm). `parent` is the
/// 1-based column etree of A^T A (`etreeAta`); the matrix is already in its
/// final column permutation, so row -> new column mapping is the identity.
/// Returns counts indexed by 1-based column (len n+1, index 0 dummy).
fn columnCountsAta(
    allocator: Allocator,
    rowptr: []const usize,
    rowcol: []const usize,
    parent: []const Idx,
    n: usize,
) ![]Idx {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const scratch = arena_state.allocator();

    const et = try scratch.alloc(isize, n);
    for (0..n) |j| {
        const p = parent[j + 1];
        et[j] = if (p == 0) -1 else @as(isize, @intCast(p)) - 1;
    }
    const post = try postorder(scratch, parent, n);
    const post0 = try scratch.alloc(usize, n);
    for (0..n) |rank| post0[rank] = ix(post[rank + 1]) - 1;
    const post_inv = try scratch.alloc(usize, n);
    for (0..n) |rank| post_inv[post0[rank]] = rank;

    const next = try scratch.alloc(isize, n);
    @memset(next, -1);
    const head = try scratch.alloc(isize, n);
    @memset(head, -1);
    for (0..n) |r| {
        const p0 = rowptr[r];
        const p1 = rowptr[r + 1];
        if (p0 == p1) continue;
        var min_rank: usize = post_inv[rowcol[p0]];
        for (rowcol[p0 + 1 .. p1]) |c| {
            const rk = post_inv[c];
            if (rk < min_rank) min_rank = rk;
        }
        const rr: isize = @intCast(r);
        next[r] = head[min_rank];
        head[min_rank] = rr;
    }

    const first = try scratch.alloc(isize, n);
    @memset(first, -1);
    const max_first = try scratch.alloc(isize, n);
    @memset(max_first, -1);
    const prev_leaf = try scratch.alloc(isize, n);
    @memset(prev_leaf, -1);
    const ancestor = try scratch.alloc(usize, n);
    for (0..n) |i| ancestor[i] = i;
    const delta = try scratch.alloc(i64, n);
    @memset(delta, 0);

    for (0..n) |rank| {
        var pk = post0[rank];
        delta[pk] = if (first[pk] == -1) 1 else 0;
        while (first[pk] == -1) {
            first[pk] = @intCast(rank);
            const p = et[pk];
            if (p < 0) break;
            pk = @intCast(p);
        }
    }
    for (0..n) |rank| {
        const pk = post0[rank];
        const p = et[pk];
        if (p >= 0) delta[@intCast(p)] -= 1;
        var jj = head[rank];
        head[rank] = -1;
        while (jj != -1) {
            const row_i: usize = @intCast(jj);
            for (rowcol[rowptr[row_i]..rowptr[row_i + 1]]) |i_node| {
                if (i_node <= pk or first[pk] <= max_first[i_node]) continue;
                max_first[i_node] = first[pk];
                const j_prev = prev_leaf[i_node];
                prev_leaf[i_node] = @intCast(pk);
                var lca: isize = -1;
                if (j_prev != -1) {
                    var lc: usize = @intCast(j_prev);
                    while (lc != ancestor[lc]) lc = ancestor[lc];
                    lca = @intCast(lc);
                    var node: usize = @intCast(j_prev);
                    while (node != lc) {
                        const nx = ancestor[node];
                        ancestor[node] = lc;
                        node = nx;
                    }
                }
                delta[pk] += 1;
                if (lca != -1) delta[@intCast(lca)] -= 1;
            }
            jj = next[row_i];
        }
        if (p >= 0) ancestor[pk] = @intCast(p);
    }
    for (0..n) |k| {
        const p = et[k];
        if (p >= 0) delta[@intCast(p)] += delta[k];
    }
    const out = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(out);
    out[0] = 0;
    for (0..n) |k| {
        if (delta[k] < 0) return error.BadSetup;
        out[k + 1] = @intCast(delta[k]);
    }
    return out;
}

/// Supernode partition for supernodal LU from the exact Cholesky(A^T A)
/// column counts, matching faer's fundamental supernode rule:
/// `parent[j] == j+1`, `child_count[j+1] == 1`, and
/// `colcount[j] == colcount[j+1] + 1`. Returned in the 1-based `LuSupernodes`
/// layout used by the existing frontal infrastructure.
fn supernodeCap(n: usize) usize {
    // Split very wide over-estimated A^T A supernodes on larger matrices to
    // trade dense zero-fill for a better sparsity/precision balance.
    return if (n >= 1024) 48 else 0;
}

fn luSupernodesFromStarts(
    allocator: Allocator,
    starts: []const usize,
    parent: []const Idx,
    colcount: []const Idx,
    n: usize,
    supernode_min: usize,
    max_width: usize,
    parent_chain: bool,
) !LuSupernodes {
    var merged: Grow(usize) = try Grow(usize).init(allocator, starts.len);
    defer merged.deinit();
    try merged.append(0);
    var i: usize = 0;
    if (parent_chain) {
        // Relaxed/fundamental chain amalgamation (multifrontal supernodes):
        // only merge parent/child neighbours with compatible column counts.
        while (i + 1 < starts.len) {
            const b0 = starts[i];
            var e = starts[i + 1];
            var next = i + 1;
            while (next + 1 < starts.len and e - b0 < supernode_min) {
                const e2 = starts[next + 1];
                const p = parent[e];
                if (p == 0) break;
                if (@as(usize, @intCast(p)) > e2) break;
                if (colcount[e] < colcount[e + 1]) break;
                e = e2;
                next += 1;
            }
            if (max_width > 0 and e - b0 > max_width) {
                var bb = b0;
                while (bb < e) : (bb += max_width) try merged.append(@min(bb + max_width, e));
            } else {
                try merged.append(e);
            }
            i = next;
        }
    } else {
        // Supernodal LU amalgamation: merge consecutive postorder neighbours
        // up to a small bounded width, trading modest dense zero-fill for less
        // per-supernode overhead.
        const amalg_target: usize = @min(supernode_min, 4);
        while (i + 1 < starts.len) {
            const b0 = starts[i];
            var e = starts[i + 1];
            var next = i + 1;
            while (next + 1 < starts.len and e - b0 < amalg_target) {
                e = starts[next + 1];
                next += 1;
            }
            if (max_width > 0 and e - b0 > max_width) {
                var bb = b0;
                while (bb < e) : (bb += max_width) try merged.append(@min(bb + max_width, e));
            } else {
                try merged.append(e);
            }
            i = next;
        }
    }
    const ns = merged.len - 1;
    const first = try allocator.alloc(Idx, ns);
    errdefer allocator.free(first);
    const last = try allocator.alloc(Idx, ns);
    errdefer allocator.free(last);
    const col2sup = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(col2sup);
    @memset(col2sup, 0);
    var s: usize = 0;
    while (s < ns) : (s += 1) {
        const b0 = merged.items[s];
        const e0 = merged.items[s + 1];
        first[s] = @intCast(b0 + 1);
        last[s] = @intCast(e0);
        var c: usize = b0;
        while (c < e0) : (c += 1) col2sup[c + 1] = @intCast(s + 1);
    }
    return .{ .n = n, .first = first, .last = last, .col2sup = col2sup, .ns = ns };
}

fn faerLuSupernodes(
    allocator: Allocator,
    parent: []const Idx,
    n: usize,
    relax: bool,
    supernode_min: usize,
    fill_est: *usize,
    max_width_override: usize,
    rowptr: []const usize,
    rowcol: []const usize,
) !LuSupernodes {
    if (n == 0) return error.BadMatrix;
    const colcount = try columnCountsAta(allocator, rowptr, rowcol, parent, n);
    defer allocator.free(colcount);
    var count_sum: usize = 0;
    var ci: usize = 1;
    while (ci <= n) : (ci += 1) count_sum += ix(colcount[ci]);
    fill_est.* = if (count_sum > n) count_sum - n else 0;

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const scratch = arena_state.allocator();

    const et = try scratch.alloc(isize, n);
    for (0..n) |j| {
        const p = parent[j + 1];
        et[j] = if (p == 0) -1 else @as(isize, @intCast(p)) - 1;
    }
    const child_count = try scratch.alloc(usize, n);
    @memset(child_count, 0);
    for (0..n) |j| {
        const p = et[j];
        if (p >= 0) child_count[@intCast(p)] += 1;
    }

    // Fundamental supernode starts (0-based column offsets).
    var starts: Grow(usize) = try Grow(usize).init(scratch, 32);
    try starts.append(0);
    var j_prev: usize = 0;
    while (j_prev + 1 < n) : (j_prev += 1) {
        const jc = j_prev + 1;
        const same = et[j_prev] == @as(isize, @intCast(jc)) and
            child_count[jc] == 1 and
            colcount[j_prev + 1] == colcount[jc + 1] + 1;
        if (!same) try starts.append(jc);
    }
    try starts.append(n);
    const nf = starts.len - 1;

    if (!relax) {
        return luSupernodesFromStarts(
            allocator,
            starts.items[0 .. nf + 1],
            parent,
            colcount,
            n,
            supernode_min,
            if (max_width_override != 0) max_width_override else supernodeCap(n),
            false,
        );
    }

    // Fundamental supernode etree, sizes and degrees.
    const col2fund = try scratch.alloc(usize, n);
    for (0..nf) |s| {
        var c = starts.items[s];
        while (c < starts.items[s + 1]) : (c += 1) col2fund[c] = s;
    }
    const super_etree = try scratch.alloc(isize, nf);
    for (0..nf) |s| {
        const last = starts.items[s + 1] - 1;
        const p = et[last];
        super_etree[s] = if (p < 0) -1 else @intCast(col2fund[@intCast(p)]);
    }
    const sizes = try scratch.alloc(usize, nf);
    const degrees = try scratch.alloc(usize, nf);
    const group_start = try scratch.alloc(usize, nf);
    for (0..nf) |s| {
        sizes[s] = starts.items[s + 1] - starts.items[s];
        group_start[s] = starts.items[s];
        degrees[s] = @intCast(colcount[starts.items[s + 1]] - 1);
    }

    // faer's relaxed supernode merging: only adjacent fundamental supernode
    // child/parent pairs (child + 1 == parent), gated by the zero-fill
    // fraction cutoffs (4, 100%), (16, 80%), (48, 10%), (>48, 5%).
    const child_head = try scratch.alloc(isize, nf);
    @memset(child_head, -1);
    const child_next = try scratch.alloc(isize, nf);
    @memset(child_next, -1);
    for (0..nf) |s| {
        const p = super_etree[s];
        if (p >= 0) {
            child_next[s] = child_head[@intCast(p)];
            child_head[@intCast(p)] = @intCast(s);
        }
    }
    const num_zeros = try scratch.alloc(usize, nf);
    @memset(num_zeros, 0);
    const merge_parents = try scratch.alloc(isize, nf);
    @memset(merge_parents, -1);
    const last_merged = try scratch.alloc(isize, nf);
    @memset(last_merged, -1);

    const cutoff_size = [_]usize{ 4, 16, 48, std.math.maxInt(usize) };
    const cutoff_zero = [_]f64{ 1.0, 0.8, 0.1, 0.05 };

    var par: usize = 0;
    while (par < nf) : (par += 1) {
        while (true) {
            var merging_child: ?usize = null;
            var best_new_zeros: usize = 0;
            var best_merged_zeros: usize = 0;
            var largest_mergable_size: usize = 0;
            var child_opt = child_head[par];
            while (child_opt != -1) {
                const ch: usize = @intCast(child_opt);
                child_opt = child_next[ch];
                if (ch + 1 != par) continue;
                if (merge_parents[ch] != -1) continue;
                const par_size = sizes[par];
                const ch_size = sizes[ch];
                if (ch_size == 0 or ch_size < largest_mergable_size) continue;
                const pdeg = degrees[par];
                const cdeg = degrees[ch];
                const pz = num_zeros[par];
                const cz = num_zeros[ch];
                const raw_new: i128 = (@as(i128, @intCast(par_size)) +
                    @as(i128, @intCast(pdeg)) - @as(i128, @intCast(cdeg))) *
                    @as(i128, @intCast(ch_size));
                if (raw_new < 0) continue;
                const new_zeros: usize = @intCast(raw_new);
                var status: ?usize = null;
                if (new_zeros == 0) {
                    status = pz + cz;
                } else {
                    const total_zeros = new_zeros + pz + cz;
                    const combined = ch_size + par_size;
                    const expanded: u128 = (@as(u128, combined) * @as(u128, combined + 1)) / 2 +
                        @as(u128, pdeg) * @as(u128, combined);
                    const expanded_f: f64 = @floatFromInt(expanded);
                    const total_f: f64 = @floatFromInt(total_zeros);
                    for (cutoff_size, cutoff_zero) |cs, cz_frac| {
                        if (cs >= combined and expanded_f * cz_frac >= total_f) {
                            status = total_zeros;
                            break;
                        }
                    }
                }
                const merged = status orelse continue;
                const proposed = merged - (pz + cz);
                if (ch_size > largest_mergable_size or proposed < best_new_zeros) {
                    merging_child = ch;
                    best_new_zeros = proposed;
                    best_merged_zeros = merged;
                    largest_mergable_size = ch_size;
                }
            }
            if (merging_child) |ch| {
                sizes[par] += sizes[ch];
                group_start[par] = group_start[ch];
                sizes[ch] = 0;
                num_zeros[par] = best_merged_zeros;
                merge_parents[ch] = if (last_merged[par] != -1) last_merged[par] else @intCast(par);
                last_merged[par] = if (last_merged[ch] != -1) last_merged[ch] else @intCast(ch);
            } else break;
        }
    }

    // Compress to the relaxed partition and amalgamate to `supernode_min`.
    var ns: usize = 0;
    for (0..nf) |s| {
        if (sizes[s] > 0) ns += 1;
    }
    const relaxed_starts = try scratch.alloc(usize, ns + 1);
    var out_s: usize = 0;
    relaxed_starts[0] = 0;
    for (0..nf) |s| {
        if (sizes[s] == 0) continue;
        out_s += 1;
        relaxed_starts[out_s] = group_start[s] + sizes[s];
    }
    return luSupernodesFromStarts(
        allocator,
        relaxed_starts,
        parent,
        colcount,
        n,
        supernode_min,
        0,
        true,
    );
}

const SymScope = enum { full, supernodal, supernodal_legacy };

/// Process-wide bounded cache of the lightweight supernodal symbolic plan
/// (pattern -> AᵀA supernode partition + row-CSR pattern). Values are rebuilt
/// from the current matrix on every hit, so only pattern-derived data is ever
/// reused. Entries are validated against a full copy of the pattern.
const LuSymCacheEntry = struct {
    n: usize,
    nnz: usize,
    supernode_min: usize,
    max_width: usize,
    pattern_hash: u64,
    colptr: []Idx,
    rowval: []Idx,
    fill_est: usize,
    ns: usize,
    sup_first: []Idx,
    sup_last: []Idx,
    sup_col2sup: []Idx,
    aptr: []usize,
    acol: []usize,
    /// Source CSC entry -> row-CSR `aval` slot for value refresh on hits.
    gather: []u32,

    fn deinit(self: *LuSymCacheEntry) void {
        const ca = @import("alloc.zig").smp;
        ca.free(self.colptr);
        ca.free(self.rowval);
        ca.free(self.sup_first);
        ca.free(self.sup_last);
        ca.free(self.sup_col2sup);
        ca.free(self.aptr);
        ca.free(self.acol);
        ca.free(self.gather);
        ca.destroy(self);
    }
};

var lu_sym_cache: [2]?*LuSymCacheEntry = .{ null, null };
var lu_sym_cache_next: usize = 0;
var lu_sym_cache_lock: std.atomic.Mutex = .unlocked;

fn lockLuSymCache() void {
    while (!lu_sym_cache_lock.tryLock()) std.atomic.spinLoopHint();
}

fn luSymPatternHash(
    n: usize,
    nnz: usize,
    supernode_min: usize,
    max_width: usize,
    colptr: []const Idx,
    rowval: []const Idx,
) u64 {
    var h = std.hash.Wyhash.init(0x517cc1b727220a95);
    h.update(std.mem.sliceAsBytes(colptr));
    h.update(std.mem.sliceAsBytes(rowval));
    h.update(std.mem.asBytes(&n));
    h.update(std.mem.asBytes(&nnz));
    h.update(std.mem.asBytes(&supernode_min));
    h.update(std.mem.asBytes(&max_width));
    return h.final();
}

fn lookupLuSymCache(
    a: *const matrices.Mat,
    n: usize,
    nnz: usize,
    supernode_min: usize,
    max_width: usize,
    hash: u64,
) ?*LuSymCacheEntry {
    for (lu_sym_cache) |maybe| {
        const e = maybe orelse continue;
        if (e.n != n or e.nnz != nnz or e.supernode_min != supernode_min or
            e.max_width != max_width or e.pattern_hash != hash) continue;
        if (e.colptr.len != a.colptr.len or e.rowval.len != a.rowval.len) continue;
        if (!std.mem.eql(Idx, e.colptr, a.colptr)) continue;
        if (!std.mem.eql(Idx, e.rowval, a.rowval)) continue;
        return e;
    }
    return null;
}

fn storeLuSymCache(
    a: *const matrices.Mat,
    sym: *const LuSym,
    n: usize,
    nnz: usize,
    supernode_min: usize,
    max_width: usize,
    hash: u64,
) void {
    const ca = @import("alloc.zig").smp;
    const entry = ca.create(LuSymCacheEntry) catch return;
    entry.* = .{
        .n = n,
        .nnz = nnz,
        .supernode_min = supernode_min,
        .max_width = max_width,
        .pattern_hash = hash,
        .colptr = &.{},
        .rowval = &.{},
        .fill_est = sym.fill_est,
        .ns = sym.sup.ns,
        .sup_first = &.{},
        .sup_last = &.{},
        .sup_col2sup = &.{},
        .aptr = &.{},
        .acol = &.{},
        .gather = &.{},
    };
    entry.colptr = ca.dupe(Idx, a.colptr) catch {
        entry.deinit();
        return;
    };
    entry.rowval = ca.dupe(Idx, a.rowval) catch {
        entry.deinit();
        return;
    };
    entry.sup_first = ca.dupe(Idx, sym.sup.first) catch {
        entry.deinit();
        return;
    };
    entry.sup_last = ca.dupe(Idx, sym.sup.last) catch {
        entry.deinit();
        return;
    };
    entry.sup_col2sup = ca.dupe(Idx, sym.sup.col2sup) catch {
        entry.deinit();
        return;
    };
    entry.aptr = ca.dupe(usize, sym.aptr) catch {
        entry.deinit();
        return;
    };
    entry.acol = ca.dupe(usize, sym.acol) catch {
        entry.deinit();
        return;
    };
    const gather = ca.alloc(u32, nnz) catch {
        entry.deinit();
        return;
    };
    const fill = ca.dupe(usize, entry.aptr) catch {
        ca.free(gather);
        entry.deinit();
        return;
    };
    defer ca.free(fill);
    var gp: usize = 0;
    while (gp < nnz) : (gp += 1) {
        const r: usize = @intCast(a.rowval[gp]);
        const dst = fill[r];
        fill[r] = dst + 1;
        gather[gp] = @intCast(dst);
    }
    entry.gather = gather;
    if (lu_sym_cache[lu_sym_cache_next]) |old| old.deinit();
    lu_sym_cache[lu_sym_cache_next] = entry;
    lu_sym_cache_next = (lu_sym_cache_next + 1) % lu_sym_cache.len;
}

fn analyzeLuSupernodalCached(
    allocator: Allocator,
    a: *const matrices.Mat,
    supernode_min: usize,
    max_width_override: usize,
) !LuSym {
    const n = try toUsize(a.n);
    const nnz = try toUsize(a.nnz);
    const cacheable = n >= 256 and n <= 20000 and nnz <= 500_000 and a.colptr.len == n + 1;
    if (cacheable) {
        const hash = luSymPatternHash(n, nnz, supernode_min, max_width_override, a.colptr, a.rowval);
        const Hit = struct {
            fill_est: usize,
            ns: usize,
            sup_first: []Idx,
            sup_last: []Idx,
            sup_col2sup: []Idx,
            aptr: []usize,
            acol: []usize,
            aval: []Real,
        };
        var hit: ?Hit = null;
        {
            lockLuSymCache();
            defer lu_sym_cache_lock.unlock();
            if (lookupLuSymCache(a, n, nnz, supernode_min, max_width_override, hash)) |e| {
                const sup_first = try allocator.dupe(Idx, e.sup_first);
                errdefer allocator.free(sup_first);
                const sup_last = try allocator.dupe(Idx, e.sup_last);
                errdefer allocator.free(sup_last);
                const sup_col2sup = try allocator.dupe(Idx, e.sup_col2sup);
                errdefer allocator.free(sup_col2sup);
                const aptr = try allocator.dupe(usize, e.aptr);
                errdefer allocator.free(aptr);
                const acol = try allocator.dupe(usize, e.acol);
                errdefer allocator.free(acol);
                const aval = try allocator.alloc(Real, nnz);
                errdefer allocator.free(aval);
                for (a.nzval, 0..) |v, p| aval[e.gather[p]] = v;
                hit = .{
                    .fill_est = e.fill_est,
                    .ns = e.ns,
                    .sup_first = sup_first,
                    .sup_last = sup_last,
                    .sup_col2sup = sup_col2sup,
                    .aptr = aptr,
                    .acol = acol,
                    .aval = aval,
                };
            }
        }
        if (hit) |h| {
            return .{
                .n = n,
                .fill_est = h.fill_est,
                .parent = &.{},
                .pos = &.{},
                .subsize = &.{},
                .sup = .{
                    .n = n,
                    .first = h.sup_first,
                    .last = h.sup_last,
                    .col2sup = h.sup_col2sup,
                    .ns = h.ns,
                },
                .sub_parent = &.{},
                .children_ptr = &.{},
                .children_list = &.{},
                .leftmost = &.{},
                .aptr = h.aptr,
                .acol = h.acol,
                .aval = h.aval,
                .rb_ptr = &.{},
                .rb_list = &.{},
            };
        }
        var sym = try analyzeLu(allocator, a, supernode_min, false, max_width_override, true);
        lockLuSymCache();
        storeLuSymCache(a, &sym, n, nnz, supernode_min, max_width_override, hash);
        lu_sym_cache_lock.unlock();
        return sym;
    }
    return analyzeLu(allocator, a, supernode_min, false, max_width_override, true);
}

fn analyzeLu(
    allocator: Allocator,
    a: *const matrices.Mat,
    supernode_min: usize,
    relax_nodes: bool,
    max_width_override: usize,
    lean_supernodal: bool,
) !LuSym {
    const n = try toUsize(a.n);
    const parent = try etreeAta(allocator, a);
    errdefer allocator.free(parent);

    // Build the row CSR of A once: it feeds the A^T A column counts and the
    // supernodal/frontal row patterns (multifrontal also needs `leftmost`).
    const aptr = try allocator.alloc(usize, n + 2);
    errdefer allocator.free(aptr);
    @memset(aptr, 0);
    const leftmost = try allocator.alloc(usize, if (lean_supernodal) 0 else n + 1);
    errdefer allocator.free(leftmost);
    if (!lean_supernodal) @memset(leftmost, n + 1);
    const nnz = try toUsize(a.nnz);
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const se = mcolptr(a, j);
        var p = se[0];
        while (p < se[1]) : (p += 1) {
            const r: usize = @intCast(a.rowval[p]);
            if (!lean_supernodal) {
                if (j < leftmost[r]) leftmost[r] = j;
            }
            aptr[r] += 1;
        }
    }
    var acc: usize = 0;
    var i: usize = 0;
    while (i <= n) : (i += 1) {
        const c = aptr[i];
        aptr[i] = acc;
        acc += c;
    }
    aptr[n + 1] = acc;
    std.debug.assert(acc == nnz);
    const acol = try allocator.alloc(usize, nnz);
    errdefer allocator.free(acol);
    const aval = try allocator.alloc(Real, nnz);
    errdefer allocator.free(aval);
    const afill = try allocator.dupe(usize, aptr);
    defer allocator.free(afill);
    j = 1;
    while (j <= n) : (j += 1) {
        const se = mcolptr(a, j);
        var p = se[0];
        while (p < se[1]) : (p += 1) {
            const r: usize = @intCast(a.rowval[p]);
            const dst = afill[r];
            acol[dst] = j - 1; // 0-based column
            aval[dst] = a.nzval[p];
            afill[r] = dst + 1;
        }
    }

    var fill_est: usize = 0;
    var sup = try faerLuSupernodes(
        allocator,
        parent,
        n,
        relax_nodes,
        supernode_min,
        &fill_est,
        max_width_override,
        aptr[1 .. n + 2],
        acol,
    );
    errdefer sup.deinit(allocator);
    if (lean_supernodal) {
        const empty_u = @constCast(&[_]usize{});
        const empty_i = @constCast(&[_]Idx{});
        return .{
            .n = n,
            .fill_est = fill_est,
            .parent = parent,
            .pos = empty_u,
            .subsize = empty_u,
            .sup = sup,
            .sub_parent = empty_u,
            .children_ptr = empty_u,
            .children_list = empty_u,
            .leftmost = leftmost,
            .aptr = aptr,
            .acol = acol,
            .aval = aval,
            .rb_ptr = empty_u,
            .rb_list = empty_i,
        };
    }
    const pp = try etreePos(allocator, parent, n);
    errdefer allocator.free(pp.pos);
    errdefer allocator.free(pp.subsize);
    const ns = sup.ns;

    const sub_parent = try allocator.alloc(usize, ns + 1);
    errdefer allocator.free(sub_parent);
    @memset(sub_parent, ns);
    var s: usize = 0;
    while (s < ns) : (s += 1) {
        const pc = parent[ix(sup.last[s])];
        if (pc != 0) sub_parent[s] = ix(sup.col2sup[ix(pc)]) - 1;
    }
    // children CSR (children in ascending s)
    const count = try allocator.alloc(usize, ns + 1);
    defer allocator.free(count);
    @memset(count, 0);
    s = 0;
    while (s < ns) : (s += 1) {
        if (sub_parent[s] != ns) count[sub_parent[s]] += 1;
    }
    const children_ptr = try allocator.alloc(usize, ns + 1);
    errdefer allocator.free(children_ptr);
    var off: usize = 0;
    s = 0;
    while (s < ns) : (s += 1) {
        children_ptr[s] = off;
        off += count[s];
    }
    children_ptr[ns] = off;
    const children_list = try allocator.alloc(usize, off);
    errdefer allocator.free(children_list);
    const fill = try allocator.alloc(usize, ns + 1);
    defer allocator.free(fill);
    @memcpy(fill, children_ptr);
    s = 0;
    while (s < ns) : (s += 1) {
        if (sub_parent[s] != ns) {
            children_list[fill[sub_parent[s]]] = s;
            fill[sub_parent[s]] += 1;
        }
    }

    // Bucket rows by the postorder position of their leftmost column, so a
    // supernode's external rows are exactly the active rows in the contiguous
    // subtree interval of its last column (Julia `rows_by_pos`).
    const rb_ptr = try allocator.alloc(usize, n + 2);
    errdefer allocator.free(rb_ptr);
    @memset(rb_ptr, 0);
    var r: usize = 1;
    while (r <= n) : (r += 1) {
        const lm = leftmost[r];
        if (lm >= 1 and lm <= n) rb_ptr[pp.pos[lm] + 1] += 1;
    }
    var q: usize = 1;
    while (q <= n) : (q += 1) rb_ptr[q + 1] += rb_ptr[q];
    const rb_list = try allocator.alloc(Idx, rb_ptr[n + 1]);
    errdefer allocator.free(rb_list);
    const rb_fill = try allocator.dupe(usize, rb_ptr);
    defer allocator.free(rb_fill);
    r = 1;
    while (r <= n) : (r += 1) {
        const lm = leftmost[r];
        if (lm >= 1 and lm <= n) {
            const dst = rb_fill[pp.pos[lm]];
            rb_list[dst] = @intCast(r);
            rb_fill[pp.pos[lm]] = dst + 1;
        }
    }

    return .{
        .n = n,
        .fill_est = fill_est,
        .parent = parent,
        .pos = pp.pos,
        .subsize = pp.subsize,
        .sup = sup,
        .sub_parent = sub_parent,
        .children_ptr = children_ptr,
        .children_list = children_list,
        .leftmost = leftmost,
        .aptr = aptr,
        .acol = acol,
        .aval = aval,
        .rb_ptr = rb_ptr,
        .rb_list = rb_list,
    };
}

// ---------------------------------------------------------------------------
// Multifrontal LU
// ---------------------------------------------------------------------------

const Contrib = struct {
    nr: usize,
    nc: usize,
    data: []Real,
};

const SOut = struct {
    lr: Grow(Idx),
    lc: Grow(Idx),
    lv: Grow(Real),
    ur: Grow(Idx),
    uc: Grow(Idx),
    uv: Grow(Real),

    fn init(allocator: Allocator) !SOut {
        return initCap(allocator, 8);
    }

    fn initCap(allocator: Allocator, cap: usize) !SOut {
        const c = @max(cap, 8);
        return .{
            .lr = try Grow(Idx).init(allocator, c),
            .lc = try Grow(Idx).init(allocator, c),
            .lv = try Grow(Real).init(allocator, c),
            .ur = try Grow(Idx).init(allocator, c),
            .uc = try Grow(Idx).init(allocator, c),
            .uv = try Grow(Real).init(allocator, c),
        };
    }

    fn deinit(self: *SOut) void {
        self.lr.deinit();
        self.lc.deinit();
        self.lv.deinit();
        self.ur.deinit();
        self.uc.deinit();
        self.uv.deinit();
    }
};

const MfCtx = struct {
    a: *const matrices.Mat,
    sym: *const LuSym,
    pivot_full: bool,
    tol: Real,
    contrib: []?Contrib,
    extrows: [][]Idx,
    ccols: [][]Idx,
    p: []Idx,
    pinv: []Idx,
    kernels: dense_core.ThreadOptions,
    blocked: bool,
    blocked_nb: usize,
    blocked_min_work: usize,
};

const MfScratch = struct {
    allocator: Allocator,
    out: ?*SOut = null,
    cpos: []usize,
    rpos: []usize,
    cmark: []usize,
    rmark: []usize,
    rows: Grow(Idx),
    cols: Grow(Idx),
    ebuf: Grow(Idx),
    cbuf: Grow(Idx),
    ridx: Grow(Idx),
    ridx_d: Grow(usize),
    cidx: Grow(Idx),
    cidx_d: Grow(usize),
    gemm: Grow(Real),
    /// Reusable dense front / U-panel value buffers for the serial worker.
    /// Reusing one hot buffer per worker instead of bump-allocating a fresh
    /// front from the retained arena per supernode keeps the working set small
    /// (the arena otherwise accumulates the sum of all frontal sizes per call).
    fbuf: []Real = &.{},
    ubuf: []Real = &.{},
    ipiv32: []i32,
    ipiv64: []i64,
    blk: ?BlockedLuWorkspace = null,
    ext_blk: ?*BlockedLuWorkspace = null,

    /// Ensure `buf` holds at least `need` values. Growth deliberately uses a
    /// fresh allocation (not realloc) because the buffer contents are always
    /// re-zeroed by the caller, so copying the old payload is wasted work.
    fn ensureBuf(allocator: Allocator, buf: *[]Real, need: usize) ![]Real {
        if (buf.len < need) {
            const cap = @max(need, @max(@as(usize, 64), buf.len * 2));
            if (buf.len > 0) allocator.free(buf.*);
            buf.* = try allocator.alloc(Real, cap);
        }
        return buf.*[0..need];
    }

    fn init(allocator: Allocator, n: usize) !MfScratch {
        const cpos = try allocator.alloc(usize, n + 1);
        errdefer allocator.free(cpos);
        const rpos = try allocator.alloc(usize, n + 1);
        errdefer allocator.free(rpos);
        @memset(cpos, 0);
        @memset(rpos, 0);
        const cmark = try allocator.alloc(usize, n + 1);
        errdefer allocator.free(cmark);
        const rmark = try allocator.alloc(usize, n + 1);
        errdefer allocator.free(rmark);
        @memset(cmark, 0);
        @memset(rmark, 0);
        const ipiv32 = try allocator.alloc(i32, n + 1);
        errdefer allocator.free(ipiv32);
        const ipiv64 = try allocator.alloc(i64, n + 1);
        errdefer allocator.free(ipiv64);
        return .{
            .allocator = allocator,
            .cpos = cpos,
            .rpos = rpos,
            .cmark = cmark,
            .rmark = rmark,
            .ipiv32 = ipiv32,
            .ipiv64 = ipiv64,
            .rows = try Grow(Idx).init(allocator, 8),
            .cols = try Grow(Idx).init(allocator, 8),
            .ebuf = try Grow(Idx).init(allocator, 8),
            .cbuf = try Grow(Idx).init(allocator, 8),
            .ridx = try Grow(Idx).init(allocator, 8),
            .ridx_d = try Grow(usize).init(allocator, 8),
            .cidx = try Grow(Idx).init(allocator, 8),
            .cidx_d = try Grow(usize).init(allocator, 8),
            .gemm = try Grow(Real).init(allocator, 8),
        };
    }

    fn deinit(self: *MfScratch, allocator: Allocator) void {
        allocator.free(self.cpos);
        allocator.free(self.rpos);
        allocator.free(self.cmark);
        allocator.free(self.rmark);
        allocator.free(self.ipiv32);
        allocator.free(self.ipiv64);
        if (self.fbuf.len > 0) allocator.free(self.fbuf);
        if (self.ubuf.len > 0) allocator.free(self.ubuf);
        self.rows.deinit();
        self.cols.deinit();
        self.ebuf.deinit();
        self.cbuf.deinit();
        self.ridx.deinit();
        self.ridx_d.deinit();
        self.cidx.deinit();
        self.cidx_d.deinit();
        self.gemm.deinit();
        if (self.blk) |*b| b.deinit();
    }

    /// Lazily allocate (and then reuse) the blocked-LU workspace of this
    /// scratch owner.
    fn blockedWorkspace(self: *MfScratch, allocator: Allocator, nb: usize, threads: usize) !*BlockedLuWorkspace {
        if (self.ext_blk) |w| return w;
        if (self.blk == null) {
            self.blk = try BlockedLuWorkspace.init(allocator, nb, threads);
        }
        return &self.blk.?;
    }
};

/// Active diagonal rows, external rows, and contributing columns of supernode
/// `s` (shared by multifrontal and supernodal): `rows` gets the active rows,
/// `cols` the frontal columns; `cbuf` the (sorted, unique) contributing
/// columns C.
fn frontalGeometry(
    sym: *const LuSym,
    pinv: []const Idx,
    ccols: []const []Idx,
    sc: *MfScratch,
    s: usize,
) !void {
    const sf = ix(sym.sup.first[s]);
    const sl = ix(sym.sup.last[s]);
    sc.rows.len = 0;
    sc.ebuf.len = 0;
    sc.cols.len = 0;
    sc.cbuf.len = 0;

    var r: usize = sf;
    while (r <= sl) : (r += 1) {
        if (pinv[r] == 0) try sc.rows.append(@intCast(r));
    }
    // External active rows: rows whose leftmost column's postorder position
    // lies in the subtree interval of `sl`, scanned via `rows_by_pos`.
    const lo_pos = sym.pos[sl] - sym.subsize[sl] + 1;
    const hi_pos = sym.pos[sl];
    var pp = lo_pos;
    while (pp <= hi_pos) : (pp += 1) {
        var bi = sym.rb_ptr[pp];
        const bend = sym.rb_ptr[pp + 1];
        while (bi < bend) : (bi += 1) {
            const rr: usize = ix(sym.rb_list[bi]);
            if (rr >= sf and rr <= sl) continue;
            if (pinv[rr] != 0) continue;
            try sc.ebuf.append(@intCast(rr));
        }
    }
    std.mem.sort(Idx, sc.ebuf.items[0..sc.ebuf.len], {}, std.sort.asc(Idx));
    try sc.rows.appendSlice(sc.ebuf.items[0..sc.ebuf.len]);

    // Contributing columns (> sl) touched by the active rows' A pattern and
    // by the children's fronts. Every such column is an ancestor of `sl` in
    // the column etree; including the full strict-ancestor chain (as the old
    // Julia prototype did) is an O(n) superset on deep etrees and made the
    // frontal matrices dense in the column direction.
    for (sc.rows.items[0..sc.rows.len]) |rr| {
        var q = sym.aptr[ix(rr)];
        while (q < sym.aptr[ix(rr) + 1]) : (q += 1) {
            const j = sym.acol[q] + 1;
            if (j > sl) try sc.cbuf.append(@intCast(j));
        }
    }
    var ci = sym.children_ptr[s];
    while (ci < sym.children_ptr[s + 1]) : (ci += 1) {
        const cs = sym.children_list[ci];
        for (ccols[cs]) |c| {
            if (ix(c) > sl) try sc.cbuf.append(c);
        }
    }
    std.mem.sort(Idx, sc.cbuf.items[0..sc.cbuf.len], {}, std.sort.asc(Idx));
    var w: usize = 0;
    var q2: usize = 0;
    while (q2 < sc.cbuf.len) : (q2 += 1) {
        if (w == 0 or sc.cbuf.items[q2] != sc.cbuf.items[w - 1]) {
            sc.cbuf.items[w] = sc.cbuf.items[q2];
            w += 1;
        }
    }
    sc.cbuf.len = w;

    var c = sf;
    while (c <= sl) : (c += 1) try sc.cols.append(@intCast(c));
    try sc.cols.appendSlice(sc.cbuf.items[0..sc.cbuf.len]);
}

/// Host LAPACK tall-front LU fast path (port of Julia's `_tall_lu!` for
/// `StridedMatrix{T<:BlasFloat}`): `getrf` on the leading `npiv` columns,
/// manual row swaps on the trailing columns and `rows`, a unit-lower `trsm`
/// for the top U block, an upper-triangular `trsm` for the external L rows
/// (when `!full`), and a `gemm` for the trailing Schur complement.
/// Returns `false` only when the host BLAS/LAPACK symbols are unavailable.
/// Work gate for routing a dense frontal LU panel through the host LAPACK
/// `getrf`/`trsm`/`gemm` sequence. Below this the per-call foreign-call and
/// thread-policy guard overhead dominates the tiny LAPACK operations; the
/// native SIMD/blocked panels win (shared by multifrontal/legacy/supernodal).
inline fn hostFrontWorthwhile(nr: usize, nc: usize, npiv: usize) bool {
    if (npiv < 8) return false;
    const work: u128 = @as(u128, nr) * @as(u128, nc) * @as(u128, npiv);
    return work >= (1 << 16);
}

fn tryHostTallLu(
    f: []Real,
    ldf: usize,
    nr: usize,
    nc: usize,
    rows: []Idx,
    npiv: usize,
    full: bool,
    sc: *MfScratch,
) !bool {
    if (npiv == 0) return true;
    if (!dense_core.hostTallLuAvailable()) return false;
    if (nr < npiv) return error.SingularPivot;
    const hi = if (full) nr else npiv;
    const use64 = dense_core.hostBlasIsIlp64();
    if (use64) {
        if (!dense_core.tryGetrf64(f, hi, npiv, ldf, sc.ipiv64[0..npiv])) return error.SingularPivot;
    } else {
        if (!dense_core.tryGetrf32(f, hi, npiv, ldf, sc.ipiv32[0..npiv])) return error.SingularPivot;
    }
    var k: usize = 0;
    while (k < npiv) : (k += 1) {
        const pk: usize = if (use64) @intCast(sc.ipiv64[k]) else @intCast(sc.ipiv32[k]);
        if (pk == 0 or pk > hi) return error.SingularPivot;
        const p = pk - 1;
        if (p != k) {
            var j: usize = npiv;
            while (j < nc) : (j += 1) {
                const ok = k + j * ldf;
                const op = p + j * ldf;
                const tmp = f[ok];
                f[ok] = f[op];
                f[op] = tmp;
            }
            const tr = rows[k];
            rows[k] = rows[p];
            rows[p] = tr;
        }
    }
    k = 0;
    while (k < npiv) : (k += 1) {
        const x = f[k + k * ldf];
        if (!std.math.isFinite(x) or x == 0) return error.SingularPivot;
    }
    if (nc > npiv) {
        if (!dense_core.tryTrsmCol(
            true,
            true,
            false,
            true,
            npiv,
            nc - npiv,
            1.0,
            f,
            ldf,
            f[npiv * ldf ..],
            ldf,
        )) return error.SingularPivot;
    }
    if (nr > npiv) {
        if (!full) {
            if (!dense_core.tryTrsmCol(
                false,
                false,
                false,
                false,
                nr - npiv,
                npiv,
                1.0,
                f,
                ldf,
                f[npiv..],
                ldf,
            )) return error.SingularPivot;
        }
        if (nc > npiv) {
            if (!dense_core.tryGemmCol(
                false,
                false,
                nr - npiv,
                nc - npiv,
                npiv,
                -1.0,
                f[npiv..],
                ldf,
                f[npiv * ldf ..],
                ldf,
                1.0,
                f[npiv + npiv * ldf ..],
                ldf,
            )) return error.SingularPivot;
        }
    }
    return true;
}

fn mfOne(ctx: *MfCtx, sc: *MfScratch, s: usize) !void {
    const sym = ctx.sym;
    const sf = ix(sym.sup.first[s]);
    const sl = ix(sym.sup.last[s]);
    const w = sl - sf + 1;

    try frontalGeometry(sym, ctx.pinv, ctx.ccols, sc, s);
    const rows = sc.rows.items[0..sc.rows.len];
    const ncolC = sc.cbuf.len;
    const cols = sc.cols.items[0..sc.cols.len];
    const nr = rows.len;
    const nc = cols.len;
    const stamp = s + 1;

    const f = try MfScratch.ensureBuf(sc.allocator, &sc.fbuf, nr * nc);
    @memset(f, 0);

    for (rows, 0..) |r, i| {
        sc.rpos[ix(r)] = i;
        sc.rmark[ix(r)] = stamp;
    }
    for (cols, 0..) |c, j| {
        sc.cpos[ix(c)] = j;
        sc.cmark[ix(c)] = stamp;
    }

    // assemble A (only rows whose first nonzero is in this supernode; flowed
    // rows arrive through the children's contribution blocks)
    for (rows, 0..) |r, ri| {
        const lm = sym.leftmost[ix(r)];
        if (lm < sf or lm > sl) continue;
        var q = sym.aptr[ix(r)];
        while (q < sym.aptr[ix(r) + 1]) : (q += 1) {
            const c = sym.acol[q] + 1;
            if (sc.cmark[c] == stamp) f[ri + sc.cpos[c] * nr] = sym.aval[q];
        }
    }
    // extend-add children
    var ci = sym.children_ptr[s];
    while (ci < sym.children_ptr[s + 1]) : (ci += 1) {
        const cs = sym.children_list[ci];
        const cm = ctx.contrib[cs] orelse continue;
        const ec = ctx.extrows[cs];
        const cc = ctx.ccols[cs];
        const nce = ec.len;
        if (nce == 0) continue;
        // Precompute the parent row position of every child trailing row once
        // per child instead of re-checking/re-mapping for every column.
        try sc.ridx_d.ensureCap(nce);
        const rmap = sc.ridx_d.items[0..nce];
        var all_rows = true;
        for (ec, 0..) |r, ri| {
            if (sc.rmark[ix(r)] != stamp) {
                all_rows = false;
                break;
            }
            rmap[ri] = sc.rpos[ix(r)];
        }
        if (all_rows) {
            // Fast path when the mapped parent rows form a contiguous run:
            // vectorize the dense add.
            var contiguous = nce >= 4;
            const base = rmap[0];
            if (contiguous) {
                var ri: usize = 0;
                while (ri < nce) : (ri += 1) {
                    if (rmap[ri] != base + ri) {
                        contiguous = false;
                        break;
                    }
                }
            }
            for (cc, 0..) |c, cj| {
                if (sc.cmark[ix(c)] != stamp) continue;
                const colbase = sc.cpos[ix(c)] * nr;
                const src = cm.data[cj * cm.nr ..][0..nce];
                if (contiguous) {
                    const dst = f[colbase + base ..][0..nce];
                    var ri: usize = 0;
                    while (ri + 4 <= nce) : (ri += 4) {
                        const dv: V4 = dst[ri..][0..4].*;
                        const sv: V4 = src[ri..][0..4].*;
                        dst[ri..][0..4].* = dv + sv;
                    }
                    while (ri < nce) : (ri += 1) dst[ri] += src[ri];
                } else {
                    const dstbase = f[colbase..];
                    var ri: usize = 0;
                    while (ri < nce) : (ri += 1) {
                        dstbase[rmap[ri]] += src[ri];
                    }
                }
            }
        } else {
            for (cc, 0..) |c, cj| {
                if (sc.cmark[ix(c)] != stamp) continue;
                const jpos = sc.cpos[ix(c)];
                for (ec, 0..) |r, ri| {
                    if (sc.rmark[ix(r)] != stamp) continue;
                    f[sc.rpos[ix(r)] + jpos * nr] += cm.data[ri + cj * cm.nr];
                }
            }
        }
    }

    const bmin = if (ctx.blocked_min_work > 0)
        ctx.blocked_min_work
    else if (sc.ext_blk != null)
        blocked_min_work_shared
    else
        blocked_min_work;
    const nb = if (sc.ext_blk) |xw| xw.nb else if (ctx.blocked_nb > 0) ctx.blocked_nb else blocked_nb;
    // An explicitly supplied shared workspace or forced work gate asks for the
    // pure-Zig blocked panel path; otherwise a single-thread host LAPACK getrf
    // is preferred for fronts large enough to amortize the LAPACK call.
    const prefer_blocked = ctx.blocked and (sc.ext_blk != null or ctx.blocked_min_work > 0) and
        blockedWorthwhile(nr, nc, w, nb, bmin);
    // Keep the host LAPACK front path selected by front work, not by the
    // requested thread count: serial and threaded runs then take the same
    // numeric front kernel and stay bitwise identical.
    const use_host = !prefer_blocked and hostFrontWorthwhile(nr, nc, w);
    const host_done = if (use_host)
        try tryHostTallLu(f, nr, nr, nc, rows, w, ctx.pivot_full, sc)
    else
        false;
    if (!host_done) {
        if (ctx.blocked and blockedWorthwhile(nr, nc, w, nb, bmin)) {
            const bws = try sc.blockedWorkspace(sc.allocator, nb, ctx.kernels.threads);
            try tallLuBlocked(true, f, nr, nr, nc, rows, w, ctx.pivot_full, bws, ctx.kernels);
        } else {
            try tallLuThreaded(true, f, nr, nr, nc, rows, w, ctx.pivot_full, ctx.kernels);
        }
    }
    const out = sc.out.?;
    // Reserve worst-case per-front output counts once (w*nr L entries,
    // w*nc U entries), then emit with unchecked writes instead of a per-entry
    // capacity branch on all six growable buffers.
    try out.lr.ensureCap(out.lr.len + w * nr);
    try out.lc.ensureCap(out.lc.len + w * nr);
    try out.lv.ensureCap(out.lv.len + w * nr);
    try out.ur.ensureCap(out.ur.len + w * nc);
    try out.uc.ensureCap(out.uc.len + w * nc);
    try out.uv.ensureCap(out.uv.len + w * nc);
    {
        var lr_len = out.lr.len;
        var lc_len = out.lc.len;
        var lv_len = out.lv.len;
        var ur_len = out.ur.len;
        var uc_len = out.uc.len;
        var uv_len = out.uv.len;
        const lr_items = out.lr.items;
        const lc_items = out.lc.items;
        const lv_items = out.lv.items;
        const ur_items = out.ur.items;
        const uc_items = out.uc.items;
        const uv_items = out.uv.items;
        var kk: usize = 0;
        while (kk < w) : (kk += 1) {
            const k = sf + kk;
            lr_items[lr_len] = rows[kk];
            lr_len += 1;
            lc_items[lc_len] = @intCast(k);
            lc_len += 1;
            lv_items[lv_len] = 1.0;
            lv_len += 1;
            var i = kk + 1;
            while (i < nr) : (i += 1) {
                const lv = f[i + kk * nr];
                if (lv != 0 and (ctx.tol <= 0 or @abs(lv) > ctx.tol)) {
                    lr_items[lr_len] = rows[i];
                    lr_len += 1;
                    lc_items[lc_len] = @intCast(k);
                    lc_len += 1;
                    lv_items[lv_len] = lv;
                    lv_len += 1;
                }
            }
            var jj = kk;
            while (jj < nc) : (jj += 1) {
                const uv = f[kk + jj * nr];
                if (uv != 0) {
                    ur_items[ur_len] = rows[kk];
                    ur_len += 1;
                    uc_items[uc_len] = cols[jj];
                    uc_len += 1;
                    uv_items[uv_len] = uv;
                    uv_len += 1;
                }
            }
            ctx.p[k] = rows[kk];
            ctx.pinv[ix(rows[kk])] = @intCast(k);
        }
        out.lr.len = lr_len;
        out.lc.len = lc_len;
        out.lv.len = lv_len;
        out.ur.len = ur_len;
        out.uc.len = uc_len;
        out.uv.len = uv_len;
    }

    ctx.extrows[s] = try sc.allocator.dupe(Idx, rows[w..]);
    ctx.ccols[s] = try sc.allocator.dupe(Idx, sc.cbuf.items[0..ncolC]);
    if (nr > w and ncolC > 0) {
        const bnr = nr - w;
        const bnc = nc - w;
        const data = try sc.allocator.alloc(Real, bnr * bnc);
        var j: usize = 0;
        while (j < bnc) : (j += 1) {
            const src = f[(w + (w + j) * nr)..][0..bnr];
            const dst = data[j * bnr ..][0..bnr];
            @memcpy(dst, src);
        }
        ctx.contrib[s] = .{ .nr = bnr, .nc = bnc, .data = data };
    } else {
        ctx.contrib[s] = null;
    }
}

const MfParallelJob = struct {
    ctx: *MfCtx,
    lists: []const []usize,
    outs: []SOut,
    out_cap: usize,
    main_alloc: Allocator,
    ext_blk: ?*BlockedLuWorkspace = null,
    actual: @import("atomic.zig").Value(usize) = @import("atomic.zig").Value(usize).init(0),
    errs: []?anyerror,
};

fn mfParallelRun(raw: *const anyopaque, worker: usize, nworkers: usize) void {
    const job: *MfParallelJob = @ptrCast(@alignCast(@constCast(raw)));
    job.actual.store(nworkers, .release);
    // Worker 0 is the caller, whose retained arena already holds the symbolic
    // workspace; pool workers get their own persistent thread-local arena so
    // repeated calls retain capacity and never contend on one allocator.
    const alloc = if (worker == 0) job.main_alloc else luTempArena();
    job.outs[worker] = SOut.initCap(alloc, job.out_cap) catch |err| {
        job.errs[worker] = err;
        return;
    };
    var sc = MfScratch.init(alloc, job.ctx.sym.n) catch |err| {
        job.errs[worker] = err;
        return;
    };
    defer sc.deinit(alloc);
    sc.ext_blk = job.ext_blk;
    sc.out = &job.outs[worker];
    var li = worker;
    while (li < job.lists.len) : (li += nworkers) {
        for (job.lists[li]) |s| {
            mfOne(job.ctx, &sc, s) catch |err| {
                job.errs[worker] = err;
                return;
            };
        }
    }
}

fn countRoots(sub_parent: []const usize, ns: usize) usize {
    var c: usize = 0;
    var s: usize = 0;
    while (s < ns) : (s += 1) {
        if (sub_parent[s] == ns) c += 1;
    }
    return c;
}

/// Partition nodes into per-worker lists by top-level subtree (deterministic).
/// Roots are numbered in ascending supernode order and assigned round-robin
/// across workers, so every returned list is non-empty when `nthreads <=
/// number of roots`.
fn partitionSubtrees(
    allocator: Allocator,
    sub_parent: []const usize,
    ns: usize,
    nthreads: usize,
) ![][]usize {
    const nt = @max(@min(nthreads, ns), 1);
    const root = try allocator.alloc(usize, ns);
    defer allocator.free(root);
    var s: usize = ns;
    while (s >= 1) : (s -= 1) {
        const i = s - 1;
        root[i] = if (sub_parent[i] == ns) i else root[sub_parent[i]];
    }
    const root_ord = try allocator.alloc(usize, ns);
    defer allocator.free(root_ord);
    @memset(root_ord, 0);
    var ordinal: usize = 0;
    s = 0;
    while (s < ns) : (s += 1) {
        if (sub_parent[s] == ns) {
            root_ord[s] = ordinal;
            ordinal += 1;
        }
    }
    const counts = try allocator.alloc(usize, nt);
    defer allocator.free(counts);
    @memset(counts, 0);
    s = 0;
    while (s < ns) : (s += 1) counts[root_ord[root[s]] % nt] += 1;
    const start = try allocator.alloc(usize, nt + 1);
    defer allocator.free(start);
    start[0] = 0;
    var i: usize = 0;
    while (i < nt) : (i += 1) start[i + 1] = start[i] + counts[i];
    const flat = try allocator.alloc(usize, ns);
    defer allocator.free(flat);
    const fill = try allocator.dupe(usize, start);
    defer allocator.free(fill);
    s = 0;
    while (s < ns) : (s += 1) {
        const w = root_ord[root[s]] % nt;
        flat[fill[w]] = s;
        fill[w] += 1;
    }
    const lists = try allocator.alloc([]usize, nt);
    errdefer allocator.free(lists);
    i = 0;
    while (i < nt) : (i += 1) lists[i] = try allocator.dupe(usize, flat[start[i]..start[i + 1]]);
    return lists;
}

/// Build the final CSC factor from one or more per-worker COO outputs. Every
/// column is owned by exactly one elimination-tree root, hence exactly one
/// worker, so concatenating in worker order preserves the canonical CSC order
/// after the per-column row sort.
fn cscFromOutsNodup(
    allocator: Allocator,
    n: usize,
    outs: []const SOut,
    pinv: []const Idx,
    comptime is_l: bool,
) !Csc {
    var total: usize = 0;
    for (outs) |*o| {
        const rows = if (is_l) &o.lr else &o.ur;
        total += rows.len;
    }
    const colptr = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(colptr);
    @memset(colptr, 0);
    for (outs) |*o| {
        const cols = if (is_l) &o.lc else &o.uc;
        for (cols.items[0..cols.len]) |j| colptr[ix(j)] += 1;
    }
    var s: usize = 1;
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const c = @as(usize, @intCast(colptr[j]));
        colptr[j] = @intCast(s);
        s += c;
    }
    const rowval = try allocator.alloc(Idx, total);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(Real, total);
    errdefer allocator.free(nzval);
    var t: usize = 0;
    for (outs) |*o| {
        const rows = if (is_l) &o.lr else &o.ur;
        const cols = if (is_l) &o.lc else &o.uc;
        const vals = if (is_l) &o.lv else &o.uv;
        for (
            rows.items[0..rows.len],
            cols.items[0..cols.len],
            vals.items[0..vals.len],
        ) |r, c, v| {
            const jj = ix(c);
            const pos = ix(colptr[jj]);
            rowval[pos - 1] = pinv[ix(r)];
            nzval[pos - 1] = v;
            colptr[jj] += 1;
            t += 1;
        }
    }
    std.debug.assert(t == total);
    colptr[0] = 1;
    if (total > 1) sortCscColumnsByRow(allocator, rowval, nzval, colptr, n) catch |e| return e;
    return .{ .n = n, .colptr = colptr, .rowval = rowval, .nzval = nzval };
}

/// Multifrontal LU: dense frontal assembly + tall LU + extend-add (port of
/// `multifrontal_lu`). `aq` must be scaled and column-permuted; the returned
/// factor has identity q/R/C placeholders (the caller fills them).
pub fn multifrontalLu(
    allocator: Allocator,
    aq: *const matrices.Mat,
    options: Options,
) !LuFactor {
    // Full-pivoting multifrontal shares the compressed sparse-panel frontal
    // engine with supernodalLU: the legacy dense-frontal formulation
    // materializes the union of every active row's A-pattern columns as dense
    // fronts (O(10-100x more floating-point work and memory traffic on 2-D/3-D
    // grids). The compressed engine keeps identical API/solve semantics while
    // eliminating the dense zero-column blow-up. Confined pivoting
    // (`:within`) still uses the legacy within-block kernel below.
    if (options.pivot == .full) return supernodalLuFaer(allocator, aq, options);
    const n = try toUsize(aq.n);
    if (n == 0) return error.BadMatrix;
    const nt = if (comptime builtin.single_threaded) 1 else @min(@max(options.threads, 1), max_effective_threads);
    // The retained thread-local arena is also the worker-0 arena in parallel
    // mode; pool workers use their own persistent thread-local arena.
    const tmp = luTempArena();
    var sym = try analyzeLu(tmp, aq, options.supernode_min, true, options.max_width_override, false);
    defer sym.deinit(tmp);
    const ns = sym.sup.ns;

    const contrib = try tmp.alloc(?Contrib, ns);
    defer tmp.free(contrib);
    @memset(contrib, null);
    const extrows = try tmp.alloc([]Idx, ns);
    defer tmp.free(extrows);
    const ccols = try tmp.alloc([]Idx, ns);
    defer tmp.free(ccols);
    for (extrows) |*e| e.* = &.{};
    for (ccols) |*c| c.* = &.{};
    var fa = LuFactorArena.init(allocator, options.pool_factor);
    defer fa.releaseOnError();
    const fac_alloc = fa.alloc();
    const p = try fac_alloc.alloc(Idx, n + 1);
    errdefer fac_alloc.free(p);
    @memset(p, 0);
    const pinv = try tmp.alloc(Idx, n + 1);
    defer tmp.free(pinv);
    @memset(pinv, 0);

    // Decide outer subtree parallelism from the real top-level root count and
    // a conservative estimate of the dense frontal work before allocating
    // partition/output lists or waking any pool worker.
    const roots = countRoots(sym.sub_parent, ns);
    const work_est: usize = n *| sym.fill_est;
    const min_subtree_work: usize = 1 << 23; // ~8M estimated flops
    const want_parallel = nt > 1 and ns > 0 and roots > 1 and work_est >= min_subtree_work;
    var lists: [][]usize = &.{};
    var parallel = false;
    if (want_parallel) {
        const req = @min(nt, roots);
        lists = try partitionSubtrees(tmp, sym.sub_parent, ns, req);
        parallel = lists.len > 1;
    }

    const out_hint = @min(@max(64, @min(@max(sym.fill_est, sym.n), 4 * try toUsize(aq.nnz))), 2_000_000);
    var shared_out_arr: [1]SOut = undefined;
    var outs: []SOut = &.{};
    if (!parallel) {
        shared_out_arr[0] = try SOut.initCap(tmp, out_hint);
    } else {
        outs = try tmp.alloc(SOut, lists.len);
    }

    // Single-subtree/insufficient-work fast path keeps the historical serial
    // schedule; intra-front kernels only see >1 thread when there is enough
    // work for their own per-front gates.
    const intra_threads: usize = if (nt > 1 and work_est >= (1 << 20)) nt else 1;
    var ctx = MfCtx{
        .a = aq,
        .sym = &sym,
        .pivot_full = options.pivot == .full,
        .tol = options.tol,
        .contrib = contrib,
        .extrows = extrows,
        .ccols = ccols,
        .p = p,
        .pinv = pinv,
        .kernels = .{ .threads = if (parallel) 1 else intra_threads, .min_elems = options.min_elems, .min_side = options.min_side },
        .blocked = options.blocked,
        .blocked_nb = options.blocked_nb,
        .blocked_min_work = options.blocked_min_work,
    };

    var actual_workers: usize = 1;
    if (!parallel) {
        var sc = MfScratch.init(tmp, n) catch |err| return err;
        defer sc.deinit(tmp);
        sc.ext_blk = options.blocked_ws;
        sc.out = &shared_out_arr[0];
        var s: usize = 0;
        while (s < ns) : (s += 1) try mfOne(&ctx, &sc, s);
    } else {
        const errs = try tmp.alloc(?anyerror, lists.len);
        @memset(errs, null);
        const job = try tmp.create(MfParallelJob);
        job.* = .{
            .ctx = &ctx,
            .lists = lists,
            .outs = outs,
            .out_cap = @max(64, out_hint / lists.len),
            .main_alloc = tmp,
            .ext_blk = options.blocked_ws,
            .errs = errs,
        };
        // Keep concurrent host LAPACK/BLAS fronts single-threaded so N Zig
        // workers do not multiply the ambient OpenBLAS thread team.
        var host_guard = dense_core.hostBlasSingleBegin();
        defer host_guard.end();
        const pool = thread_pool.get(lists.len);
        pool.run(.{ .ctx = @ptrCast(job), .runFn = mfParallelRun });
        actual_workers = @max(job.actual.load(.acquire), 1);
        for (job.errs[0..@min(actual_workers, job.errs.len)]) |maybe| {
            if (maybe) |err| return err;
        }
    }

    var L: Csc = undefined;
    var U: Csc = undefined;
    if (!parallel) {
        L = try cscFromOutsNodup(fac_alloc, n, shared_out_arr[0..1], pinv, true);
    } else {
        L = try cscFromOutsNodup(fac_alloc, n, outs[0..actual_workers], pinv, true);
    }
    errdefer {
        var ltmp = L;
        ltmp.deinit(fac_alloc);
    }
    if (!parallel) {
        U = try cscFromOutsNodup(fac_alloc, n, shared_out_arr[0..1], pinv, false);
    } else {
        U = try cscFromOutsNodup(fac_alloc, n, outs[0..actual_workers], pinv, false);
    }
    const ip = try invPerm1(fac_alloc, p, n);
    const q = if (options.attach_placeholders) try identityPerm(allocator, n) else @constCast(&[_]Idx{});
    const iq = if (options.attach_placeholders) try identityPerm(allocator, n) else @constCast(&[_]Idx{});
    var ones: []Real = @constCast(&[_]Real{});
    if (options.attach_placeholders) {
        ones = try allocator.alloc(Real, n + 1);
        @memset(ones, 1.0);
    }
    return .{
        .n = n,
        .L = L,
        .U = U,
        .p = p,
        .ip = ip,
        .q = q,
        .iq = iq,
        .R = ones,
        .C = if (options.attach_placeholders) try allocator.dupe(Real, ones) else @constCast(&[_]Real{}),
        .arena = fa.take(),
    };
}

// ---------------------------------------------------------------------------
// Supernodal LU (left-looking panels)
// ---------------------------------------------------------------------------

const SnpCtx = struct {
    a: *const matrices.Mat,
    sym: *const LuSym,
    pivot_full: bool,
    tol: Real,
    Ld: []?[]Real,
    Ud: []?[]Real,
    rows_s: []?[]Idx,
    cols_s: []?[]Idx,
    ccols: [][]Idx,
    desc_ptr: []usize,
    desc_list: []usize,
    p: []Idx,
    pinv: []Idx,
    kernels: dense_core.ThreadOptions,
    blocked: bool,
    blocked_nb: usize,
    blocked_min_work: usize,
};

fn descendantsCsr(allocator: Allocator, sym: *const LuSym) !struct { ptr: []usize, list: []usize } {
    const ns = sym.sup.ns;
    const count = try allocator.alloc(usize, ns);
    defer allocator.free(count);
    @memset(count, 0);
    var s: usize = 0;
    while (s < ns) : (s += 1) {
        var ci = sym.children_ptr[s];
        while (ci < sym.children_ptr[s + 1]) : (ci += 1) {
            const c = sym.children_list[ci];
            count[s] += 1 + count[c];
        }
    }
    const ptr = try allocator.alloc(usize, ns + 1);
    errdefer allocator.free(ptr);
    var off: usize = 0;
    s = 0;
    while (s < ns) : (s += 1) {
        ptr[s] = off;
        off += count[s];
    }
    ptr[ns] = off;
    const list = try allocator.alloc(usize, off);
    errdefer allocator.free(list);
    s = 0;
    while (s < ns) : (s += 1) {
        var pos = ptr[s];
        var ci = sym.children_ptr[s];
        while (ci < sym.children_ptr[s + 1]) : (ci += 1) {
            const c = sym.children_list[ci];
            list[pos] = c;
            pos += 1;
            @memcpy(list[pos .. pos + count[c]], list[ptr[c] .. ptr[c] + count[c]]);
            pos += count[c];
        }
    }
    return .{ .ptr = ptr, .list = list };
}

fn snpOne(ctx: *SnpCtx, sc: *MfScratch, s: usize) !void {
    const sym = ctx.sym;
    const sf = ix(sym.sup.first[s]);
    const sl = ix(sym.sup.last[s]);
    const w = sl - sf + 1;

    try frontalGeometry(sym, ctx.pinv, ctx.ccols, sc, s);
    const rows = sc.rows.items[0..sc.rows.len];
    const cols = sc.cols.items[0..sc.cols.len];
    const nr = rows.len;
    const nc = cols.len;
    const stamp = s + 1;

    const f = try MfScratch.ensureBuf(sc.allocator, &sc.fbuf, nr * nc);
    @memset(f, 0);
    for (rows, 0..) |r, i| {
        sc.rpos[ix(r)] = i;
        sc.rmark[ix(r)] = stamp;
    }
    for (cols, 0..) |c, j| {
        sc.cpos[ix(c)] = j;
        sc.cmark[ix(c)] = stamp;
    }
    // assemble all of A (descendant updates reduce the flowed rows)
    for (rows, 0..) |r, ri| {
        var q = sym.aptr[ix(r)];
        while (q < sym.aptr[ix(r) + 1]) : (q += 1) {
            const c = sym.acol[q] + 1;
            if (sc.cmark[c] == stamp) f[ri + sc.cpos[c] * nr] = sym.aval[q];
        }
    }

    // left-looking gather of all descendants' L·U updates
    var di = ctx.desc_ptr[s];
    while (di < ctx.desc_ptr[s + 1]) : (di += 1) {
        const d = ctx.desc_list[di];
        const ld = ctx.Ld[d] orelse continue;
        const ud = ctx.Ud[d] orelse continue;
        const rd = ctx.rows_s[d].?;
        const cd = ctx.cols_s[d].?;
        const wd = ix(sym.sup.last[d]) - ix(sym.sup.first[d]) + 1;
        sc.ridx.len = 0;
        sc.ridx_d.len = 0;
        sc.cidx.len = 0;
        sc.cidx_d.len = 0;
        var i: usize = 0;
        while (i < rd.len) : (i += 1) {
            if (sc.rmark[ix(rd[i])] == stamp) {
                try sc.ridx.append(@intCast(sc.rpos[ix(rd[i])]));
                try sc.ridx_d.append(i);
            }
        }
        i = 0;
        while (i < cd.len) : (i += 1) {
            if (sc.cmark[ix(cd[i])] == stamp) {
                try sc.cidx.append(@intCast(sc.cpos[ix(cd[i])]));
                try sc.cidx_d.append(i);
            }
        }
        const nrr = sc.ridx.len;
        const ncc = sc.cidx.len;
        if (nrr == 0 or ncc == 0) continue;
        // gather the selected local rows contiguously for the SIMD GEMM
        const lg = try sc.allocator.alloc(Real, nrr * wd);
        defer sc.allocator.free(lg);
        const ug = try sc.allocator.alloc(Real, wd * ncc);
        defer sc.allocator.free(ug);
        var k: usize = 0;
        while (k < wd) : (k += 1) {
            var ii: usize = 0;
            while (ii < nrr) : (ii += 1) {
                lg[ii + k * nrr] = ld[sc.ridx_d.items[ii] + k * rd.len];
            }
            var jj: usize = 0;
            while (jj < ncc) : (jj += 1) {
                ug[k + jj * wd] = ud[k + sc.cidx_d.items[jj] * wd];
            }
        }
        try sc.gemm.ensureCap(nrr * ncc);
        const gslice = sc.gemm.items[0 .. nrr * ncc];
        var gathered = false;
        if (dense_core.tryGemmCol(false, false, nrr, ncc, wd, 1.0, lg, nrr, ug, wd, 0.0, gslice, nrr)) {
            gathered = true;
            var jc: usize = 0;
            while (jc < ncc) : (jc += 1) {
                const base = ix(sc.cidx.items[jc]) * nr;
                var ir: usize = 0;
                while (ir < nrr) : (ir += 1) {
                    f[ix(sc.ridx.items[ir]) + base] -= gslice[ir + jc * nrr];
                }
            }
        }
        if (!gathered) {
            denseGemmSubThreaded(
                gslice,
                f,
                nr,
                sc.ridx.items[0..nrr],
                sc.cidx.items[0..ncc],
                lg,
                nrr,
                wd,
                ug,
                wd,
                ctx.kernels,
            );
        }
    }

    const bmin = if (ctx.blocked_min_work > 0)
        ctx.blocked_min_work
    else if (sc.ext_blk != null)
        blocked_min_work_shared
    else
        blocked_min_work;
    const nb = if (sc.ext_blk) |xw| xw.nb else if (ctx.blocked_nb > 0) ctx.blocked_nb else blocked_nb;
    const prefer_blocked = ctx.blocked and (sc.ext_blk != null or ctx.blocked_min_work > 0) and
        blockedWorthwhile(nr, nc, w, nb, bmin);
    const host_done = if (!prefer_blocked and hostFrontWorthwhile(nr, nc, w))
        try tryHostTallLu(f, nr, nr, nc, rows, w, ctx.pivot_full, sc)
    else
        false;
    if (!host_done) {
        if (ctx.blocked and blockedWorthwhile(nr, nc, w, nb, bmin)) {
            const bws = try sc.blockedWorkspace(sc.allocator, nb, ctx.kernels.threads);
            try tallLuBlocked(true, f, nr, nr, nc, rows, w, ctx.pivot_full, bws, ctx.kernels);
        } else {
            try tallLuThreaded(true, f, nr, nr, nc, rows, w, ctx.pivot_full, ctx.kernels);
        }
    }

    const out = sc.out.?;
    try out.lr.ensureCap(out.lr.len + w * nr);
    try out.lc.ensureCap(out.lc.len + w * nr);
    try out.lv.ensureCap(out.lv.len + w * nr);
    try out.ur.ensureCap(out.ur.len + w * nc);
    try out.uc.ensureCap(out.uc.len + w * nc);
    try out.uv.ensureCap(out.uv.len + w * nc);
    {
        var lr_len = out.lr.len;
        var lc_len = out.lc.len;
        var lv_len = out.lv.len;
        var ur_len = out.ur.len;
        var uc_len = out.uc.len;
        var uv_len = out.uv.len;
        const lr_items = out.lr.items;
        const lc_items = out.lc.items;
        const lv_items = out.lv.items;
        const ur_items = out.ur.items;
        const uc_items = out.uc.items;
        const uv_items = out.uv.items;
        var kk: usize = 0;
        while (kk < w) : (kk += 1) {
            const k = sf + kk;
            lr_items[lr_len] = rows[kk];
            lr_len += 1;
            lc_items[lc_len] = @intCast(k);
            lc_len += 1;
            lv_items[lv_len] = 1.0;
            lv_len += 1;
            var i = kk + 1;
            while (i < nr) : (i += 1) {
                const lv = f[i + kk * nr];
                if (lv != 0 and (ctx.tol <= 0 or @abs(lv) > ctx.tol)) {
                    lr_items[lr_len] = rows[i];
                    lr_len += 1;
                    lc_items[lc_len] = @intCast(k);
                    lc_len += 1;
                    lv_items[lv_len] = lv;
                    lv_len += 1;
                }
            }
            var jj = kk;
            while (jj < nc) : (jj += 1) {
                const uv = f[kk + jj * nr];
                if (uv != 0) {
                    ur_items[ur_len] = rows[kk];
                    ur_len += 1;
                    uc_items[uc_len] = cols[jj];
                    uc_len += 1;
                    uv_items[uv_len] = uv;
                    uv_len += 1;
                }
            }
            ctx.p[k] = rows[kk];
            ctx.pinv[ix(rows[kk])] = @intCast(k);
        }
        out.lr.len = lr_len;
        out.lc.len = lc_len;
        out.lv.len = lv_len;
        out.ur.len = ur_len;
        out.uc.len = uc_len;
        out.uv.len = uv_len;
    }

    // Keep the dense blocks for the descendants' gather: Ld = F[1:nr, 1:w]
    // (already contiguous with leading dimension nr) and Ud = F[1:w, 1:nc]
    // (top-left submatrix, re-packed to leading dimension w). Tree roots are
    // never descendants of a later supernode, so they are not retained
    // (matching Julia `supernodal_lu`).
    if (sym.parent[sl] != 0) {
        const ld_copy = try sc.allocator.dupe(Real, f[0 .. nr * w]);
        ctx.Ld[s] = ld_copy;
        const ud_copy = try sc.allocator.alloc(Real, w * nc);
        var jc: usize = 0;
        while (jc < nc) : (jc += 1) {
            var ir: usize = 0;
            while (ir < w) : (ir += 1) ud_copy[ir + jc * w] = f[ir + jc * nr];
        }
        ctx.Ud[s] = ud_copy;
        ctx.rows_s[s] = try sc.allocator.dupe(Idx, rows);
        ctx.cols_s[s] = try sc.allocator.dupe(Idx, cols);
        ctx.ccols[s] = try sc.allocator.dupe(Idx, sc.cbuf.items[0..sc.cbuf.len]);
    }
}

const SnpParallelJob = struct {
    ctx: *SnpCtx,
    lists: []const []usize,
    outs: []SOut,
    out_cap: usize,
    main_alloc: Allocator,
    ext_blk: ?*BlockedLuWorkspace = null,
    actual: @import("atomic.zig").Value(usize) = @import("atomic.zig").Value(usize).init(0),
    errs: []?anyerror,
};

fn snpParallelRun(raw: *const anyopaque, worker: usize, nworkers: usize) void {
    const job: *SnpParallelJob = @ptrCast(@alignCast(@constCast(raw)));
    job.actual.store(nworkers, .release);
    const alloc = if (worker == 0) job.main_alloc else luTempArena();
    job.outs[worker] = SOut.initCap(alloc, job.out_cap) catch |err| {
        job.errs[worker] = err;
        return;
    };
    var sc = MfScratch.init(alloc, job.ctx.sym.n) catch |err| {
        job.errs[worker] = err;
        return;
    };
    defer sc.deinit(alloc);
    sc.ext_blk = job.ext_blk;
    sc.out = &job.outs[worker];
    var li = worker;
    while (li < job.lists.len) : (li += nworkers) {
        for (job.lists[li]) |s| {
            snpOne(job.ctx, &sc, s) catch |err| {
                job.errs[worker] = err;
                return;
            };
        }
    }
}

// ---------------------------------------------------------------------------
// Supernodal LU: faer-style compressed contribution panels
// ---------------------------------------------------------------------------

const FaerContrib = struct {
    vals: []Real = &.{},
    active: []i32 = &.{},
    active_count: usize = 0,
    empty: bool = true,

    /// Contribution blocks live in the general-purpose allocator, not the
    /// temporary arena: an arena cannot reclaim individual blocks, so keeping
    /// every consumed block until the factorization ends made peak memory
    /// grow with the sum of all contribution blocks (gigabytes for a few
    /// thousand columns with heavy fill). libc malloc (when linked) recycles
    /// the released blocks instead of re-faulting fresh pages.
    const block_alloc = if (builtin.link_libc) std.heap.c_allocator else @import("alloc.zig").smp;

    /// Mark the block consumed and return its storage.
    fn release(self: *FaerContrib) void {
        self.empty = true;
        if (self.vals.len != 0) block_alloc.free(self.vals);
        if (self.active.len != 0) block_alloc.free(self.active);
        self.vals = &.{};
        self.active = &.{};
    }
};

const UEntry = struct { r: u32, c: u32, v: Real };
const Match = struct { di: usize, pos: usize };

fn densePanelLuSmall(f: []Real, nr: usize, w: usize, rows: []Idx) !void {
    var k: usize = 0;
    while (k < w) : (k += 1) {
        if (k >= nr) return error.SingularPivot;
        var p = k;
        var amax: Real = @abs(f[k + k * nr]);
        var i = k + 1;
        while (i < nr) : (i += 1) {
            const v = @abs(f[i + k * nr]);
            if (v > amax) {
                amax = v;
                p = i;
            }
        }
        if (!(amax > 0)) return error.SingularPivot;
        if (p != k) {
            var j: usize = 0;
            while (j < w) : (j += 1) {
                const a = f[k + j * nr];
                f[k + j * nr] = f[p + j * nr];
                f[p + j * nr] = a;
            }
            const tr = rows[k];
            rows[k] = rows[p];
            rows[p] = tr;
        }
        const piv = f[k + k * nr];
        if (piv == 0 or !std.math.isFinite(piv)) return error.SingularPivot;
        const inv = 1.0 / piv;
        i = k + 1;
        while (i < nr) : (i += 1) f[i + k * nr] *= inv;
        var j: usize = k + 1;
        while (j < w) : (j += 1) {
            const u = f[k + j * nr];
            if (u == 0) continue;
            i = k + 1;
            while (i < nr) : (i += 1) f[i + j * nr] -= f[i + k * nr] * u;
        }
    }
}

const PanelGemmCtx = struct {
    dst: []Real,
    m: usize,
    k: usize,
    a: []const Real,
    lda: usize,
    b: []const Real,
    ldb: usize,
    b_trans: bool,
    active: ?[]i32 = null,
};

inline fn panelGemmB(ctx: *const PanelGemmCtx, kk: usize, j: usize) Real {
    return if (ctx.b_trans) ctx.b[kk * ctx.ldb + j] else ctx.b[kk + j * ctx.ldb];
}

fn panelGemmSmallMFixed(comptime M: usize, ctx: *const PanelGemmCtx, lo: usize, hi: usize) void {
    const k = ctx.k;
    const lda = ctx.lda;
    const ldb = ctx.ldb;
    const a = ctx.a;
    const b = ctx.b;
    const dst = ctx.dst;
    var j = lo;
    while (j + 4 <= hi) : (j += 4) {
        var acc: [M]V4 = undefined;
        inline for (0..M) |i| acc[i] = @splat(0);
        var kk: usize = 0;
        while (kk < k) : (kk += 1) {
            const bv: V4 = b[kk * ldb + j ..][0..4].*;
            const ap = a[kk * lda ..];
            inline for (0..M) |i| {
                acc[i] = @mulAdd(V4, @as(V4, @splat(ap[i])), bv, acc[i]);
            }
        }
        inline for (0..M) |i| {
            inline for (0..4) |t| {
                dst[(j + t) * M + i] = acc[i][t];
            }
        }
    }
    while (j < hi) : (j += 1) {
        inline for (0..M) |i| {
            var acc: Real = 0;
            var kk: usize = 0;
            while (kk < k) : (kk += 1) {
                acc = @mulAdd(Real, a[kk * lda + i], b[kk * ldb + j], acc);
            }
            dst[j * M + i] = acc;
        }
    }
}

inline fn nz4(v: V4) i32 {
    const z: V4 = @splat(0);
    const m = v != z;
    return @as(i32, @intFromBool(m[0])) + @as(i32, @intFromBool(m[1])) +
        @as(i32, @intFromBool(m[2])) + @as(i32, @intFromBool(m[3]));
}

fn panelGemmCols(ctx: *PanelGemmCtx, lo: usize, hi: usize) void {
    if (ctx.active != null) {
        panelGemmColsImpl(true, ctx, lo, hi);
    } else {
        panelGemmColsImpl(false, ctx, lo, hi);
    }
}

fn panelGemmColsImpl(comptime count_active: bool, ctx: *PanelGemmCtx, lo: usize, hi: usize) void {
    if (ctx.b_trans and ctx.m < 4) {
        if (ctx.m == 1) {
            panelGemmSmallMFixed(1, ctx, lo, hi);
        } else if (ctx.m == 2) {
            panelGemmSmallMFixed(2, ctx, lo, hi);
        } else {
            panelGemmSmallMFixed(3, ctx, lo, hi);
        }
        if (count_active) {
            const active = ctx.active.?;
            var jj = lo;
            while (jj < hi) : (jj += 1) {
                var cnt: i32 = 0;
                const out = ctx.dst[jj * ctx.m .. (jj + 1) * ctx.m];
                for (out) |v| if (v != 0) {
                    cnt += 1;
                };
                active[jj] = cnt;
            }
        }
        return;
    }
    if (ctx.b_trans and ctx.m >= 4) {
        const active: ?[]i32 = if (count_active) ctx.active else null;
        const m = ctx.m;
        const k = ctx.k;
        const lda = ctx.lda;
        const dst = ctx.dst;
        const a = ctx.a;
        var j = lo;
        while (j + 8 <= hi) : (j += 8) {
            var counts: [8]i32 = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
            var i: usize = 0;
            while (i + 4 <= m) : (i += 4) {
                var c0: V4 = @splat(0);
                var c1: V4 = @splat(0);
                var c2: V4 = @splat(0);
                var c3: V4 = @splat(0);
                var c4: V4 = @splat(0);
                var c5: V4 = @splat(0);
                var c6: V4 = @splat(0);
                var c7: V4 = @splat(0);
                var kk: usize = 0;
                while (kk < k) : (kk += 1) {
                    const av: V4 = a[kk * lda + i ..][0..4].*;
                    c0 = @mulAdd(V4, av, @as(V4, @splat(panelGemmB(ctx, kk, j + 0))), c0);
                    c1 = @mulAdd(V4, av, @as(V4, @splat(panelGemmB(ctx, kk, j + 1))), c1);
                    c2 = @mulAdd(V4, av, @as(V4, @splat(panelGemmB(ctx, kk, j + 2))), c2);
                    c3 = @mulAdd(V4, av, @as(V4, @splat(panelGemmB(ctx, kk, j + 3))), c3);
                    c4 = @mulAdd(V4, av, @as(V4, @splat(panelGemmB(ctx, kk, j + 4))), c4);
                    c5 = @mulAdd(V4, av, @as(V4, @splat(panelGemmB(ctx, kk, j + 5))), c5);
                    c6 = @mulAdd(V4, av, @as(V4, @splat(panelGemmB(ctx, kk, j + 6))), c6);
                    c7 = @mulAdd(V4, av, @as(V4, @splat(panelGemmB(ctx, kk, j + 7))), c7);
                }
                dst[(j + 0) * m + i ..][0..4].* = c0;
                dst[(j + 1) * m + i ..][0..4].* = c1;
                dst[(j + 2) * m + i ..][0..4].* = c2;
                dst[(j + 3) * m + i ..][0..4].* = c3;
                dst[(j + 4) * m + i ..][0..4].* = c4;
                dst[(j + 5) * m + i ..][0..4].* = c5;
                dst[(j + 6) * m + i ..][0..4].* = c6;
                dst[(j + 7) * m + i ..][0..4].* = c7;
                if (count_active) {
                    counts[0] += nz4(c0);
                    counts[1] += nz4(c1);
                    counts[2] += nz4(c2);
                    counts[3] += nz4(c3);
                    counts[4] += nz4(c4);
                    counts[5] += nz4(c5);
                    counts[6] += nz4(c6);
                    counts[7] += nz4(c7);
                }
            }
            while (i < m) : (i += 1) {
                inline for (0..8) |t| {
                    var acc: Real = 0;
                    var kk: usize = 0;
                    while (kk < k) : (kk += 1) {
                        acc = @mulAdd(Real, a[kk * lda + i], panelGemmB(ctx, kk, j + t), acc);
                    }
                    dst[(j + t) * m + i] = acc;
                    if (count_active and acc != 0) counts[t] += 1;
                }
            }
            if (count_active) {
                inline for (0..8) |t| active.?[j + t] = counts[t];
            }
        }
        while (j + 4 <= hi) : (j += 4) {
            var counts: [4]i32 = .{ 0, 0, 0, 0 };
            var i: usize = 0;
            while (i + 4 <= m) : (i += 4) {
                var c0: V4 = @splat(0);
                var c1: V4 = @splat(0);
                var c2: V4 = @splat(0);
                var c3: V4 = @splat(0);
                var kk: usize = 0;
                while (kk < k) : (kk += 1) {
                    const av: V4 = a[kk * lda + i ..][0..4].*;
                    c0 = @mulAdd(V4, av, @as(V4, @splat(panelGemmB(ctx, kk, j + 0))), c0);
                    c1 = @mulAdd(V4, av, @as(V4, @splat(panelGemmB(ctx, kk, j + 1))), c1);
                    c2 = @mulAdd(V4, av, @as(V4, @splat(panelGemmB(ctx, kk, j + 2))), c2);
                    c3 = @mulAdd(V4, av, @as(V4, @splat(panelGemmB(ctx, kk, j + 3))), c3);
                }
                dst[(j + 0) * m + i ..][0..4].* = c0;
                dst[(j + 1) * m + i ..][0..4].* = c1;
                dst[(j + 2) * m + i ..][0..4].* = c2;
                dst[(j + 3) * m + i ..][0..4].* = c3;
                if (count_active) {
                    counts[0] += nz4(c0);
                    counts[1] += nz4(c1);
                    counts[2] += nz4(c2);
                    counts[3] += nz4(c3);
                }
            }
            while (i < m) : (i += 1) {
                inline for (0..4) |t| {
                    var acc: Real = 0;
                    var kk: usize = 0;
                    while (kk < k) : (kk += 1) {
                        acc = @mulAdd(Real, a[kk * lda + i], panelGemmB(ctx, kk, j + t), acc);
                    }
                    dst[(j + t) * m + i] = acc;
                    if (count_active and acc != 0) counts[t] += 1;
                }
            }
            if (count_active) {
                inline for (0..4) |t| active.?[j + t] = counts[t];
            }
        }
        while (j < hi) : (j += 1) {
            const out = dst[j * m .. (j + 1) * m];
            var cnt: i32 = 0;
            var ir: usize = 0;
            while (ir + 4 <= m) : (ir += 4) {
                var acc: V4 = @splat(0);
                var kk: usize = 0;
                while (kk < k) : (kk += 1) {
                    const av: V4 = a[kk * lda + ir ..][0..4].*;
                    acc = @mulAdd(V4, av, @as(V4, @splat(panelGemmB(ctx, kk, j))), acc);
                }
                out[ir..][0..4].* = acc;
                if (count_active) cnt += nz4(acc);
            }
            while (ir < m) : (ir += 1) {
                var acc: Real = 0;
                var kk: usize = 0;
                while (kk < k) : (kk += 1) {
                    acc = @mulAdd(Real, a[kk * lda + ir], panelGemmB(ctx, kk, j), acc);
                }
                out[ir] = acc;
                if (count_active and acc != 0) cnt += 1;
            }
            if (count_active) active.?[j] = cnt;
        }
        return;
    }
    var j = lo;
    if (ctx.k <= 8) {
        while (j < hi) : (j += 1) {
            const out = ctx.dst[j * ctx.m .. (j + 1) * ctx.m];
            var i: usize = 0;
            while (i + 4 <= ctx.m) : (i += 4) {
                var acc: V4 = @splat(0);
                var kk: usize = 0;
                while (kk < ctx.k) : (kk += 1) {
                    const bv: V4 = @splat(panelGemmB(ctx, kk, j));
                    const av: V4 = ctx.a[kk * ctx.lda + i ..][0..4].*;
                    acc = @mulAdd(V4, av, bv, acc);
                }
                out[i..][0..4].* = acc;
            }
            while (i < ctx.m) : (i += 1) {
                var acc: Real = 0;
                var kk: usize = 0;
                while (kk < ctx.k) : (kk += 1) {
                    acc = @mulAdd(Real, ctx.a[kk * ctx.lda + i], panelGemmB(ctx, kk, j), acc);
                }
                out[i] = acc;
            }
        }
        return;
    }
    while (j < hi) : (j += 1) {
        const out = ctx.dst[j * ctx.m .. (j + 1) * ctx.m];
        @memset(out, 0);
        var kk: usize = 0;
        while (kk < ctx.k) : (kk += 1) {
            const bv = panelGemmB(ctx, kk, j);
            if (bv == 0) continue;
            const ac = ctx.a[kk * ctx.lda .. kk * ctx.lda + ctx.m];
            const bvec: V4 = @splat(bv);
            var i: usize = 0;
            while (i + 4 <= ctx.m) : (i += 4) {
                const dv: V4 = out[i..][0..4].*;
                const av: V4 = ac[i..][0..4].*;
                out[i..][0..4].* = @mulAdd(V4, av, bvec, dv);
            }
            while (i < ctx.m) : (i += 1) out[i] = @mulAdd(Real, ac[i], bv, out[i]);
        }
    }
}

fn panelGemmSub(
    dst: []Real,
    m: usize,
    n: usize,
    k: usize,
    a: []const Real,
    lda: usize,
    b: []const Real,
    ldb: usize,
    b_trans: bool,
    opts: dense_core.ThreadOptions,
    active: ?[]i32,
) void {
    if (m == 0 or n == 0 or k == 0) return;
    const work: u128 = @as(u128, m) * @as(u128, n) * @as(u128, k);
    // The panel-GEMM shape (small k, column-major panel times row-major WY
    // block) is faster on the shared native 8-column SIMD micro-kernel than a
    // per-front host GEMM call; keep host BLAS only for the non-transposed
    // fallback form.
    if (!b_trans and work >= 8192 and
        dense_core.tryGemmCol(false, b_trans, m, n, k, 1.0, a, lda, b, ldb, 0.0, dst, m))
    {
        return;
    }
    var ctx = PanelGemmCtx{ .dst = dst, .m = m, .k = k, .a = a, .lda = lda, .b = b, .ldb = ldb, .b_trans = b_trans, .active = active };
    var nchunks: usize = 1;
    if (opts.threads > 1 and n >= 2 and work >= 4096 and spin_pool.current() != null) {
        nchunks = @min(@min(opts.threads, n), dense_core.max_threads);
        while (nchunks > 1 and work / nchunks < 2048) nchunks -= 1;
    }
    dense_core.runChunked(PanelGemmCtx, &ctx, n, nchunks, panelGemmCols, opts.stats);
}

const MatchRun = struct { di: usize, pos: usize, len: usize };

inline fn mergeColumnRuns(
    dc_vals: []Real,
    c_vals: []Real,
    c_active: []i32,
    dcols: []const usize,
    dj: usize,
    runs: []const MatchRun,
    nract: usize,
    nrd: usize,
    col_map: []const isize,
) usize {
    const sj = col_map[dcols[dj]];
    if (sj < 0) return 0;
    const sj_u: usize = @intCast(sj);
    const sjw = sj_u * nract;
    const dc_col = dc_vals[dj * nrd .. (dj + 1) * nrd];
    var taken: usize = 0;
    var delta: i32 = 0;
    const zero_v: V4 = @splat(0);
    for (runs) |run| {
        const db = run.di;
        const cb = sjw + run.pos;
        var p: usize = 0;
        while (p + 4 <= run.len) : (p += 4) {
            const va: V4 = dc_col[db + p ..][0..4].*;
            const old: V4 = c_vals[cb + p ..][0..4].*;
            const nv: V4 = old + va;
            c_vals[cb + p ..][0..4].* = nv;
            dc_col[db + p ..][0..4].* = zero_v;
            inline for (0..4) |lane| {
                if (va[lane] != 0) {
                    taken += 1;
                    if (old[lane] == 0) delta += 1;
                    if (nv[lane] == 0) delta -= 1;
                }
            }
        }
        while (p < run.len) : (p += 1) {
            const v = dc_col[db + p];
            if (v == 0) continue;
            dc_col[db + p] = 0;
            taken += 1;
            const old = c_vals[cb + p];
            const nv = old + v;
            c_vals[cb + p] = nv;
            if (old == 0) delta += 1;
            if (nv == 0) delta -= 1;
        }
    }
    if (taken != 0) c_active[sj_u] += delta;
    return taken;
}

const ContribMergeCtx = struct {
    dc_vals: []Real,
    dc_active: []i32,
    dcols: []const usize,
    runs: []const MatchRun,
    nruns: usize,
    nract: usize,
    nrd: usize,
    c_vals: []Real,
    c_active: []i32,
    st: usize,
    col_global_to_local: []const isize,
    zero_count: *@import("atomic.zig").Value(usize),
};

fn contribMergeCols(ctx: *ContribMergeCtx, lo: usize, hi: usize) void {
    var t = lo;
    while (t < hi) : (t += 1) {
        const dj = ctx.st + t;
        if (ctx.dc_active[dj] <= 0) continue;
        const taken = mergeColumnRuns(
            ctx.dc_vals,
            ctx.c_vals,
            ctx.c_active,
            ctx.dcols,
            dj,
            ctx.runs[0..ctx.nruns],
            ctx.nract,
            ctx.nrd,
            ctx.col_global_to_local,
        );
        if (taken != 0) {
            ctx.dc_active[dj] -= @intCast(taken);
            if (ctx.dc_active[dj] == 0) _ = ctx.zero_count.fetchAdd(1, .monotonic);
        }
    }
}

const USubCtx = struct {
    c_vals: []Real,
    c_active: []i32,
    dcols: []const usize,
    scratch_match: []const Match,
    nm: usize,
    nrd: usize,
    s_U: []Real,
    ncols: usize,
    st: usize,
    col_global_to_local: []const isize,
    zero_count: *@import("atomic.zig").Value(usize),
};

fn uSubCols(ctx: *USubCtx, lo: usize, hi: usize) void {
    var t = lo;
    while (t < hi) : (t += 1) {
        const dj = ctx.st + t;
        if (ctx.c_active[dj] <= 0) continue;
        const c0 = ctx.dcols[dj];
        const sj = ctx.col_global_to_local[c0];
        if (sj < 0) continue;
        const sj_u: usize = @intCast(sj);
        var taken: usize = 0;
        for (ctx.scratch_match[0..ctx.nm]) |m| {
            const fi = m.di + dj * ctx.nrd;
            const val = ctx.c_vals[fi];
            if (val == 0) continue;
            ctx.c_vals[fi] = 0;
            ctx.s_U[m.pos * ctx.ncols + sj_u] -= val;
            taken += 1;
        }
        if (taken != 0) {
            ctx.c_active[dj] -= @intCast(taken);
            if (ctx.c_active[dj] == 0) _ = ctx.zero_count.fetchAdd(1, .monotonic);
        }
    }
}

const PanelSolveCtx = struct {
    f: []const Real,
    lda: usize,
    w: usize,
    x: []Real,
    ncols: usize,
    counts: ?[]i32 = null,
};

fn panelSolveCols(ctx: *PanelSolveCtx, lo: usize, hi: usize) void {
    const w = ctx.w;
    const ncols = ctx.ncols;
    const len = hi - lo;
    const x = ctx.x;
    const f = ctx.f;
    var i: usize = 0;
    while (i < w) : (i += 1) {
        const xrow = x[i * ncols + lo .. i * ncols + hi];
        var q: usize = 0;
        while (q < i) : (q += 1) {
            const coeff = f[i + q * ctx.lda];
            if (coeff == 0) continue;
            const xq = x[q * ncols + lo .. q * ncols + hi];
            const ncoeff: V4 = @splat(-coeff);
            var j: usize = 0;
            while (j + 8 <= len) : (j += 8) {
                const cur0: V4 = xrow[j..][0..4].*;
                const src0: V4 = xq[j..][0..4].*;
                const cur1: V4 = xrow[j + 4 ..][0..4].*;
                const src1: V4 = xq[j + 4 ..][0..4].*;
                xrow[j..][0..4].* = @mulAdd(V4, ncoeff, src0, cur0);
                xrow[j + 4 ..][0..4].* = @mulAdd(V4, ncoeff, src1, cur1);
            }
            if (j + 4 <= len) {
                const cur: V4 = xrow[j..][0..4].*;
                const src: V4 = xq[j..][0..4].*;
                xrow[j..][0..4].* = @mulAdd(V4, ncoeff, src, cur);
                j += 4;
            }
            const V2 = @Vector(2, Real);
            if (j + 2 <= len) {
                const ncoeff2: V2 = @splat(-coeff);
                const cur2: V2 = xrow[j..][0..2].*;
                const src2: V2 = xq[j..][0..2].*;
                xrow[j..][0..2].* = @mulAdd(V2, ncoeff2, src2, cur2);
                j += 2;
            }
            while (j < len) : (j += 1) {
                xrow[j] = @mulAdd(Real, -coeff, xq[j], xrow[j]);
            }
        }
    }
    if (ctx.counts) |counts| {
        var jj = lo;
        while (jj < hi) : (jj += 1) counts[jj] = 0;
        var ii: usize = 0;
        while (ii < w) : (ii += 1) {
            const row = x[ii * ncols + lo .. ii * ncols + hi];
            var j: usize = 0;
            while (j < len) : (j += 1) {
                if (row[j] != 0) counts[lo + j] += 1;
            }
        }
    }
}

const UEmitCtx = struct {
    s_U: []const Real,
    ncols: usize,
    w: usize,
    scols: []const usize,
    counts: []const i32,
    offsets: []const usize,
    items: []UEntry,
    base: usize,
    s_begin: usize,
};

fn uEmitCols(ctx: *UEmitCtx, lo: usize, hi: usize) void {
    var jc = lo;
    while (jc < hi) : (jc += 1) {
        const cnt: usize = @intCast(ctx.counts[jc]);
        if (cnt == 0) continue;
        var pos = ctx.base + ctx.offsets[jc];
        const col1: Idx = @intCast(ctx.scols[jc] + 1);
        var kk: usize = 0;
        while (kk < ctx.w) : (kk += 1) {
            const uv = ctx.s_U[kk * ctx.ncols + jc];
            if (uv != 0) {
                ctx.items[pos] = .{ .r = @intCast(ctx.s_begin + kk + 1), .c = @intCast(col1), .v = uv };
                pos += 1;
            }
        }
    }
}

/// Solve unit-lower `L·X = B` in place for row-major `X` (`w × ncols`, leading
/// dimension `ncols`) with `L` stored column-major (unit diagonal, leading
/// dimension `lda`). Vectorized across the independent right-hand sides so the
/// per-column floating-point reduction order is unchanged.
fn panelSolveUnitLowerRowMajor(
    f: []const Real,
    lda: usize,
    w: usize,
    x: []Real,
    ncols: usize,
    opts: dense_core.ThreadOptions,
    counts: ?[]i32,
) void {
    if (w == 0 or ncols == 0) return;
    var ctx = PanelSolveCtx{ .f = f, .lda = lda, .w = w, .x = x, .ncols = ncols, .counts = counts };
    const work = w *| w *| ncols / 2;
    var nchunks: usize = 1;
    if (opts.threads > 1 and ncols >= 4 and work >= 4096 and spin_pool.current() != null) {
        nchunks = @min(@min(opts.threads, ncols), dense_core.max_threads);
        while (nchunks > 1 and work / nchunks < 2048) nchunks -= 1;
    }
    dense_core.runChunked(PanelSolveCtx, &ctx, ncols, nchunks, panelSolveCols, opts.stats);
}

fn lowerBoundUsize(a: []const usize, key: usize) usize {
    var lo: usize = 0;
    var hi: usize = a.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (a[mid] < key) lo = mid + 1 else hi = mid;
    }
    return lo;
}

fn supernodalLuFaer(
    allocator: Allocator,
    aq: *const matrices.Mat,
    options: Options,
) !LuFactor {
    const n = try toUsize(aq.n);
    if (n == 0) return error.BadMatrix;
    if (n > std.math.maxInt(u32)) return error.SizeOverflow;
    const tmp = luTempArena();
    var sym = try analyzeLuSupernodalCached(tmp, aq, options.supernode_min, options.max_width_override);
    defer sym.deinit(tmp);
    const ns = sym.sup.ns;
    if (ns == 0) return error.BadMatrix;
    const nt = if (comptime builtin.single_threaded) 1 else @min(@max(options.threads, 1), max_effective_threads);
    const work_est: usize = n *| sym.fill_est;
    const spool = if (nt > 1 and work_est >= (1 << 20)) spin_pool.begin(nt) else null;
    defer spin_pool.end(spool);
    var hb_guard = if (spool != null) dense_core.hostBlasSingleBegin() else dense_core.HostBlasSingleGuard{ .done = true };
    defer if (spool != null) hb_guard.end();
    const kernels = dense_core.ThreadOptions{
        .threads = if (spool != null) nt else 1,
        .min_elems = options.min_elems,
        .min_side = options.min_side,
    };
    const row_perm = try tmp.alloc(usize, n);
    const row_perm_inv = try tmp.alloc(usize, n);
    for (0..n) |i| {
        row_perm[i] = i;
        row_perm_inv[i] = i;
    }
    const row_global_to_local = try tmp.alloc(isize, n);
    const col_global_to_local = try tmp.alloc(isize, n);
    @memset(row_global_to_local, -1);
    @memset(col_global_to_local, -1);
    const n_words = (n + 63) / 64;
    const row_bits = try tmp.alloc(u64, n_words);
    const col_bits = try tmp.alloc(u64, n_words);
    const super_visited = try tmp.alloc(usize, ns);
    @memset(super_visited, 0);

    const u_compress_cols = try tmp.alloc(std.ArrayListUnmanaged(usize), ns);
    for (u_compress_cols) |*l| l.* = .empty;
    const l_compress_rows = try tmp.alloc(std.ArrayListUnmanaged(usize), n);
    for (l_compress_rows) |*l| l.* = .empty;
    const contrib_rows = try tmp.alloc([]Idx, ns);
    const u_cols = try tmp.alloc([]usize, ns);
    const contrib = try tmp.alloc(FaerContrib, ns);
    for (0..ns) |i| {
        contrib_rows[i] = &.{};
        u_cols[i] = &.{};
        contrib[i] = .{};
    }
    defer for (contrib) |*c| c.release();

    const scratch_rows = try tmp.alloc(Idx, n);
    const scratch_cols = try tmp.alloc(usize, n);
    const scratch_match = try tmp.alloc(Match, n);
    const match_runs = try tmp.alloc(MatchRun, n);
    const scratch_d = try tmp.alloc(usize, n);
    const u_emit_counts = try tmp.alloc(i32, n + 1);
    const u_emit_offs = try tmp.alloc(usize, n + 1);
    var sc = try MfScratch.init(tmp, n);
    defer sc.deinit(tmp);
    sc.ext_blk = options.blocked_ws;

    // Larger matrices often have factor nnz above 4*nnz(A); give the
    // direct-pooled L buffers enough headroom to avoid a mid-factor growth
    // copy, while keeping the smaller arena footprint for small/medium cases.
    const out_mult: usize = if (n >= 4096) 8 else 4;
    const out_hint = @min(@max(64, @min(@max(sym.fill_est, sym.n), out_mult * try toUsize(aq.nnz))), 2_000_000);
    var fa = LuFactorArena.init(allocator, options.pool_factor);
    defer fa.releaseOnError();
    const fac_alloc = fa.alloc();
    const l_alloc = if (fa.use_pool) fac_alloc else tmp;
    var l_rows_g = try Grow(Idx).init(l_alloc, out_hint);
    var l_vals_g = try Grow(Real).init(l_alloc, out_hint);
    var u_entries = try Grow(UEntry).init(tmp, out_hint);
    const l_colptr = try fac_alloc.alloc(Idx, n + 1);
    var l_colptr_live = true;
    errdefer if (l_colptr_live) fac_alloc.free(l_colptr);
    @memset(l_colptr, 0);
    l_colptr[0] = 1;
    const u_col_counts = try tmp.alloc(usize, n + 1);
    @memset(u_col_counts, 0);

    var s: usize = 0;
    while (s < ns) : (s += 1) {
        const s_begin = ix(sym.sup.first[s]) - 1;
        const s_end: usize = ix(sym.sup.last[s]);
        const w = s_end - s_begin;
        if (w == 0) continue;
        const visit_stamp1 = s + 1;

        // 1. Active row set: A entries in the supernode columns plus rows
        //    from overlapping previous contribution blocks.
        @memset(row_bits, 0);
        var nr: usize = 0;
        var j0 = s_begin;
        while (j0 < s_end) : (j0 += 1) {
            const se = mcolptr(aq, j0 + 1);
            var p = se[0];
            while (p < se[1]) : (p += 1) {
                const orig0: usize = @intCast(aq.rowval[p] - 1);
                if (row_perm_inv[orig0] < s_begin) continue;
                const wd = orig0 >> 6;
                const bit: u64 = @as(u64, 1) << @intCast(orig0 & 63);
                if ((row_bits[wd] & bit) == 0) {
                    row_bits[wd] |= bit;
                    nr += 1;
                }
            }
        }
        for (u_compress_cols[s].items) |d| {
            if (contrib[d].empty) continue;
            const dc = u_cols[d];
            const st = lowerBoundUsize(dc, s_begin);
            if (st < dc.len and dc[st] < s_end) {
                for (contrib_rows[d]) |ri| {
                    const orig0 = ix(ri);
                    if (row_perm_inv[orig0] < s_begin) continue;
                    const wd = orig0 >> 6;
                    const bit: u64 = @as(u64, 1) << @intCast(orig0 & 63);
                    if ((row_bits[wd] & bit) == 0) {
                        row_bits[wd] |= bit;
                        nr += 1;
                    }
                }
            }
        }
        if (nr < w) return error.SingularPivot;
        var row_count: usize = 0;
        for (row_bits, 0..) |bits_in, wd| {
            var b = bits_in;
            while (b != 0) {
                const bit_pos: usize = @ctz(b);
                const orig0 = wd * 64 + bit_pos;
                if (orig0 < n) {
                    scratch_rows[row_count] = @intCast(orig0);
                    row_count += 1;
                }
                b &= b - 1;
            }
        }
        const rows = scratch_rows[0..row_count];
        for (rows, 0..) |ri, idx| row_global_to_local[ix(ri)] = @intCast(idx);

        // 2. Assemble the L panel f (nr x w, column-major) from A.
        const f = try MfScratch.ensureBuf(tmp, &sc.fbuf, nr * w);
        @memset(f, 0);
        j0 = s_begin;
        while (j0 < s_end) : (j0 += 1) {
            const se = mcolptr(aq, j0 + 1);
            const jc = j0 - s_begin;
            var p = se[0];
            while (p < se[1]) : (p += 1) {
                const orig0: usize = @intCast(aq.rowval[p] - 1);
                if (row_perm_inv[orig0] < s_begin) continue;
                const ri = row_global_to_local[orig0];
                if (ri < 0) continue;
                f[@as(usize, @intCast(ri)) + jc * nr] += aq.nzval[p];
            }
        }

        // 3. Subtract contributions that overlap this supernode's columns.
        for (u_compress_cols[s].items) |d| {
            var c = &contrib[d];
            if (c.empty) continue;
            const dc = u_cols[d];
            const d_rows = contrib_rows[d];
            const nrd = d_rows.len;
            const st = lowerBoundUsize(dc, s_begin);
            const mid = lowerBoundUsize(dc, s_end);
            if (st >= mid) continue;
            var nm: usize = 0;
            var di: usize = 0;
            while (di < nrd) : (di += 1) {
                const orig0 = ix(d_rows[di]);
                if (row_perm_inv[orig0] < s_begin) continue;
                const rl = row_global_to_local[orig0];
                if (rl < 0) continue;
                scratch_match[nm] = .{ .di = di, .pos = @intCast(rl) };
                nm += 1;
            }
            if (nm == 0) continue;
            var dj = st;
            while (dj < mid) : (dj += 1) {
                if (c.active[dj] <= 0) continue;
                const col0 = dc[dj];
                const sj = col0 - s_begin;
                var taken: usize = 0;
                for (scratch_match[0..nm]) |m| {
                    const fi = m.di + dj * nrd;
                    const val = c.vals[fi];
                    if (val == 0) continue;
                    c.vals[fi] = 0;
                    f[m.pos + sj * nr] -= val;
                    taken += 1;
                }
                c.active[dj] -= @intCast(taken);
                if (c.active[dj] == 0) c.active_count -= 1;
            }
            if (c.active_count == 0) c.release();
        }

        // 4. Dense tall LU factorization of the panel with partial pivoting.
        const panel_work = nr * w * w;
        const bmin = if (options.blocked_min_work > 0)
            options.blocked_min_work
        else if (sc.ext_blk != null)
            blocked_min_work_shared
        else
            blocked_min_work;
        const nb = if (sc.ext_blk) |xw| xw.nb else if (options.blocked_nb > 0) options.blocked_nb else blocked_nb;
        // Large panels use host LAPACK `?getrf` (the same kernel Julia's
        // supernodal `_tall_lu!` uses for the `:full` path); below the size
        // gate the call overhead dominates and the Zig dense kernels win.
        // Keeping the host path independent of `kernels.threads` preserves the
        // serial/threaded bitwise-equality contract for the panel factor.
        const prefer_blocked = options.blocked and (sc.ext_blk != null or options.blocked_min_work > 0) and
            blockedWorthwhile(nr, w, w, nb, bmin);
        var panel_factored = false;
        // Require a minimum panel width as well as total work: very narrow tall
        // panels are better served by the Zig rank-1 kernel even when
        // nr*w^2 clears the work threshold.
        if (!prefer_blocked and hostFrontWorthwhile(nr, w, w)) {
            panel_factored = try tryHostTallLu(f, nr, nr, w, rows, w, true, &sc);
        }
        if (!panel_factored) {
            if (options.blocked and blockedWorthwhile(nr, w, w, nb, bmin)) {
                const bws = try sc.blockedWorkspace(tmp, nb, nt);
                try tallLuBlocked(true, f, nr, nr, w, rows, w, true, bws, kernels);
            } else if ((w >= 8 and panel_work >= 4096) or
                (w >= 3 and nr >= 16 and panel_work >= 256))
            {
                try tallLuThreaded(true, f, nr, nr, w, rows, w, true, kernels);
            } else {
                try densePanelLuSmall(f, nr, w, rows);
            }
        }
        // Dense pivoting reorders the row ids in `rows`; refresh the local
        // mapping so the contribution/U-panel stages address the new order.
        for (rows, 0..) |ri, idx| row_global_to_local[ix(ri)] = @intCast(idx);

        // 5. Update the global row permutation: the first w rows are pivots.
        var k: usize = 0;
        while (k < w) : (k += 1) {
            const orig = ix(rows[k]);
            const kk = row_perm_inv[orig];
            const target = s_begin + k;
            if (kk != target) {
                const other = row_perm[target];
                row_perm[target] = orig;
                row_perm_inv[orig] = target;
                row_perm[kk] = other;
                row_perm_inv[other] = kk;
            }
        }

        // 6. Emit internal U entries and unit-diagonal/subdiagonal L entries.
        try l_rows_g.ensureCap(l_rows_g.len + w * nr);
        try l_vals_g.ensureCap(l_vals_g.len + w * nr);
        try u_entries.ensureCap(u_entries.len + (w * (w + 1)) / 2);
        {
            const lr_items = l_rows_g.items;
            const lv_items = l_vals_g.items;
            var lr_len = l_rows_g.len;
            var lv_len = l_vals_g.len;
            const ue_items = u_entries.items;
            var ue_len = u_entries.len;
            k = 0;
            while (k < w) : (k += 1) {
                const col1: Idx = @intCast(s_begin + k + 1);
                l_colptr[ix(col1) - 1] = @intCast(lr_len + 1);
                lr_items[lr_len] = rows[k] + 1;
                lr_len += 1;
                lv_items[lv_len] = 1.0;
                lv_len += 1;
                var i = k + 1;
                while (i < nr) : (i += 1) {
                    const lv = f[i + k * nr];
                    if (lv != 0 and (options.tol <= 0 or @abs(lv) > options.tol)) {
                        lr_items[lr_len] = rows[i] + 1;
                        lr_len += 1;
                        lv_items[lv_len] = lv;
                        lv_len += 1;
                    }
                }
                l_colptr[ix(col1)] = @intCast(lr_len + 1);
                var j: usize = 0;
                var ucount: usize = 0;
                while (j <= k) : (j += 1) {
                    const uv = f[j + k * nr];
                    if (uv != 0) {
                        ue_items[ue_len] = .{ .r = @intCast(s_begin + j + 1), .c = @intCast(col1), .v = uv };
                        ue_len += 1;
                        ucount += 1;
                    }
                }
                u_col_counts[ix(col1)] += ucount;
            }
            l_rows_g.len = lr_len;
            l_vals_g.len = lv_len;
            u_entries.len = ue_len;
        }

        // 7. U panel columns (> s_end) affected by the pivot rows.
        @memset(col_bits, 0);
        var ncols: usize = 0;
        var ndlist: usize = 0;
        k = 0;
        while (k < w) : (k += 1) {
            const pivot_orig = ix(rows[k]);
            const rp0 = sym.aptr[pivot_orig + 1];
            const rp1 = sym.aptr[pivot_orig + 2];
            for (sym.acol[rp0..rp1]) |c0| {
                if (c0 < s_end) continue;
                const wd = c0 >> 6;
                const bit: u64 = @as(u64, 1) << @intCast(c0 & 63);
                if ((col_bits[wd] & bit) == 0) {
                    col_bits[wd] |= bit;
                    ncols += 1;
                }
            }
            for (l_compress_rows[pivot_orig].items) |d| {
                if (super_visited[d] == visit_stamp1) continue;
                super_visited[d] = visit_stamp1;
                if (contrib[d].empty) continue;
                scratch_d[ndlist] = d;
                ndlist += 1;
                const dc = u_cols[d];
                const st = lowerBoundUsize(dc, s_end);
                for (dc[st..]) |c0| {
                    const wd = c0 >> 6;
                    const bit: u64 = @as(u64, 1) << @intCast(c0 & 63);
                    if ((col_bits[wd] & bit) == 0) {
                        col_bits[wd] |= bit;
                        ncols += 1;
                    }
                }
            }
        }
        {
            var col_count: usize = 0;
            for (col_bits, 0..) |bits_in, wd| {
                var b = bits_in;
                while (b != 0) {
                    const bit_pos: usize = @ctz(b);
                    const c0 = wd * 64 + bit_pos;
                    if (c0 < n) {
                        scratch_cols[col_count] = c0;
                        col_count += 1;
                    }
                    b &= b - 1;
                }
            }
            ncols = col_count;
        }
        const scols = scratch_cols[0..ncols];
        for (scols, 0..) |c0, idx| col_global_to_local[c0] = @intCast(idx);
        for (scols) |c0| {
            const j_node = ix(sym.sup.col2sup[c0 + 1]) - 1;
            if (j_node > s) {
                const lst = &u_compress_cols[j_node];
                if (lst.items.len == 0 or lst.items[lst.items.len - 1] != s) try lst.append(tmp, s);
            }
        }

        const s_U = try MfScratch.ensureBuf(tmp, &sc.ubuf, @max(@as(usize, 1), w * ncols));
        @memset(s_U, 0);
        // Assemble A for pivot rows in the external columns.
        k = 0;
        while (k < w) : (k += 1) {
            const pivot_orig = ix(rows[k]);
            const rp0 = sym.aptr[pivot_orig + 1];
            const rp1 = sym.aptr[pivot_orig + 2];
            var q = rp0;
            while (q < rp1) : (q += 1) {
                const c0 = sym.acol[q];
                if (c0 < s_end) continue;
                const idx = col_global_to_local[c0];
                if (idx < 0) continue;
                s_U[k * ncols + @as(usize, @intCast(idx))] += sym.aval[q];
            }
        }
        // Apply updates from prior contributions to the pivot rows.
        var dl: usize = 0;
        while (dl < ndlist) : (dl += 1) {
            const d = scratch_d[dl];
            var c = &contrib[d];
            if (c.empty) continue;
            const dc = u_cols[d];
            const d_rows = contrib_rows[d];
            const nrd = d_rows.len;
            const st = lowerBoundUsize(dc, s_end);
            if (st >= dc.len) continue;
            var nm: usize = 0;
            var di: usize = 0;
            while (di < nrd) : (di += 1) {
                const orig0 = ix(d_rows[di]);
                const pi = row_perm_inv[orig0];
                if (pi < s_begin or pi >= s_end) continue;
                const s_i = row_global_to_local[orig0];
                if (s_i < 0 or @as(usize, @intCast(s_i)) >= w) continue;
                scratch_match[nm] = .{ .di = di, .pos = @intCast(s_i) };
                nm += 1;
            }
            if (nm == 0) continue;
            const usub_cnt = dc.len - st;
            if (usub_cnt > 0) {
                const uwork = usub_cnt *| nm;
                var uchunks: usize = 1;
                if (kernels.threads > 1 and usub_cnt >= 2 and uwork >= 4096 and spin_pool.current() != null) {
                    uchunks = @min(@min(kernels.threads, usub_cnt), dense_core.max_threads);
                    while (uchunks > 1 and uwork / uchunks < 2048) uchunks -= 1;
                }
                if (uchunks > 1) {
                    var zero_count = @import("atomic.zig").Value(usize).init(0);
                    var uctx = USubCtx{
                        .c_vals = c.vals,
                        .c_active = c.active,
                        .dcols = dc,
                        .scratch_match = scratch_match,
                        .nm = nm,
                        .nrd = nrd,
                        .s_U = s_U,
                        .ncols = ncols,
                        .st = st,
                        .col_global_to_local = col_global_to_local,
                        .zero_count = &zero_count,
                    };
                    dense_core.runChunked(USubCtx, &uctx, usub_cnt, uchunks, uSubCols, kernels.stats);
                    const z = zero_count.load(.monotonic);
                    c.active_count -|= z;
                } else {
                    var dj = st;
                    while (dj < dc.len) : (dj += 1) {
                        if (c.active[dj] <= 0) continue;
                        const c0 = dc[dj];
                        const sj = col_global_to_local[c0];
                        if (sj < 0) continue;
                        const sj_u: usize = @intCast(sj);
                        var taken: usize = 0;
                        for (scratch_match[0..nm]) |m| {
                            const fi = m.di + dj * nrd;
                            const val = c.vals[fi];
                            if (val == 0) continue;
                            c.vals[fi] = 0;
                            s_U[m.pos * ncols + sj_u] -= val;
                            taken += 1;
                        }
                        c.active[dj] -= @intCast(taken);
                        if (c.active[dj] == 0) c.active_count -= 1;
                    }
                }
            }
            if (c.active_count == 0) c.release();
        }
        if (ncols > 0) {
            const par_uemit = kernels.threads > 1 and ncols >= 4 and w *| ncols >= 2048 and spin_pool.current() != null;
            panelSolveUnitLowerRowMajor(
                f,
                nr,
                w,
                s_U,
                ncols,
                kernels,
                if (par_uemit) u_emit_counts else null,
            );
            if (par_uemit) {
                var total: usize = 0;
                var jc0: usize = 0;
                while (jc0 < ncols) : (jc0 += 1) {
                    u_emit_offs[jc0] = total;
                    total += @intCast(u_emit_counts[jc0]);
                }
                try u_entries.ensureCap(u_entries.len + total);
                const base_len = u_entries.len;
                var ectx = UEmitCtx{
                    .s_U = s_U,
                    .ncols = ncols,
                    .w = w,
                    .scols = scols,
                    .counts = u_emit_counts[0..ncols],
                    .offsets = u_emit_offs[0..ncols],
                    .items = u_entries.items,
                    .base = base_len,
                    .s_begin = s_begin,
                };
                dense_core.runChunked(UEmitCtx, &ectx, ncols, @min(@min(kernels.threads, ncols), dense_core.max_threads), uEmitCols, kernels.stats);
                u_entries.len = base_len + total;
                jc0 = 0;
                while (jc0 < ncols) : (jc0 += 1) {
                    if (u_emit_counts[jc0] > 0) {
                        u_col_counts[@as(usize, @intCast(scols[jc0] + 1))] += @intCast(u_emit_counts[jc0]);
                    }
                }
            } else {
                try u_entries.ensureCap(u_entries.len + w * ncols);
                const ue_items = u_entries.items;
                var ue_len = u_entries.len;
                k = 0;
                while (k < w) : (k += 1) {
                    const r1: Idx = @intCast(s_begin + k + 1);
                    const row = s_U[k * ncols .. (k + 1) * ncols];
                    var jc: usize = 0;
                    while (jc < ncols) : (jc += 1) {
                        const uv = row[jc];
                        if (uv != 0) {
                            const col1: Idx = @intCast(scols[jc] + 1);
                            ue_items[ue_len] = .{ .r = @intCast(r1), .c = @intCast(col1), .v = uv };
                            ue_len += 1;
                            u_col_counts[ix(col1)] += 1;
                        }
                    }
                }
                u_entries.len = ue_len;
            }
        }

        // 8. Build this supernode's contribution block and merge leftovers
        //    from earlier contribution blocks in the same external columns.
        const nract = nr - w;
        if (nract > 0 and ncols > 0) {
            var c = &contrib[s];
            c.empty = false;
            c.vals = try FaerContrib.block_alloc.alloc(Real, nract * ncols);
            c.active = try FaerContrib.block_alloc.alloc(i32, ncols);

            panelGemmSub(c.vals, nract, ncols, w, f[w..], nr, s_U[0 .. w * ncols], ncols, true, kernels, c.active);
            c.active_count = 0;
            var act_j: usize = 0;
            while (act_j < ncols) : (act_j += 1) {
                if (c.active[act_j] > 0) c.active_count += 1;
            }

            for (u_compress_cols[s].items) |d| {
                var dc = &contrib[d];
                if (dc.empty) continue;
                const dcols = u_cols[d];
                const drows = contrib_rows[d];
                const nrd = drows.len;
                const st = lowerBoundUsize(dcols, s_end);
                if (st >= dcols.len) continue;
                var nm: usize = 0;
                var di: usize = 0;
                while (di < nrd) : (di += 1) {
                    const orig0 = ix(drows[di]);
                    const rl = row_global_to_local[orig0];
                    if (rl < 0 or @as(usize, @intCast(rl)) < w) continue;
                    scratch_match[nm] = .{ .di = di, .pos = @as(usize, @intCast(rl)) - w };
                    nm += 1;
                }
                if (nm == 0) continue;
                var nruns: usize = 0;
                {
                    var tt: usize = 0;
                    while (tt < nm) {
                        const di0 = scratch_match[tt].di;
                        const pos0 = scratch_match[tt].pos;
                        var rl: usize = 1;
                        while (tt + rl < nm and scratch_match[tt + rl].di == di0 + rl and
                            scratch_match[tt + rl].pos == pos0 + rl) : (rl += 1)
                        {}
                        match_runs[nruns] = .{ .di = di0, .pos = pos0, .len = rl };
                        nruns += 1;
                        tt += rl;
                    }
                }
                const cnt = dcols.len - st;
                if (cnt > 0) {
                    const mwork = cnt *| nm;
                    var mchunks: usize = 1;
                    if (kernels.threads > 1 and cnt >= 2 and mwork >= 4096 and spin_pool.current() != null) {
                        mchunks = @min(@min(kernels.threads, cnt), dense_core.max_threads);
                        while (mchunks > 1 and mwork / mchunks < 2048) mchunks -= 1;
                    }
                    if (mchunks > 1) {
                        var zero_count = @import("atomic.zig").Value(usize).init(0);
                        var mctx = ContribMergeCtx{
                            .dc_vals = dc.vals,
                            .dc_active = dc.active,
                            .dcols = dcols,
                            .runs = match_runs,
                            .nruns = nruns,
                            .nract = nract,
                            .nrd = nrd,
                            .c_vals = c.vals,
                            .c_active = c.active,
                            .st = st,
                            .col_global_to_local = col_global_to_local,
                            .zero_count = &zero_count,
                        };
                        dense_core.runChunked(ContribMergeCtx, &mctx, cnt, mchunks, contribMergeCols, kernels.stats);
                        const z = zero_count.load(.monotonic);
                        dc.active_count -|= z;
                    } else {
                        var dj = st;
                        while (dj < dcols.len) : (dj += 1) {
                            if (dc.active[dj] <= 0) continue;
                            const taken = mergeColumnRuns(
                                dc.vals,
                                c.vals,
                                c.active,
                                dcols,
                                dj,
                                match_runs[0..nruns],
                                nract,
                                nrd,
                                col_global_to_local,
                            );
                            if (taken != 0) {
                                dc.active[dj] -= @intCast(taken);
                                if (dc.active[dj] == 0) dc.active_count -= 1;
                            }
                        }
                    }
                }
                if (dc.active_count == 0) dc.release();
            }
            {
                var c_act: usize = 0;
                for (c.active) |a| {
                    if (a > 0) c_act += 1;
                }
                c.active_count = c_act;
            }
            if (c.active_count == 0) c.release();
        }

        // 9. Record active rows / U columns for later contribution consumers.
        if (nract > 0) contrib_rows[s] = try tmp.dupe(Idx, rows[w..nr]);
        if (ncols > 0) u_cols[s] = try tmp.dupe(usize, scols);
        for (rows[w..nr]) |ri| {
            const orig0 = ix(ri);
            if (row_perm_inv[orig0] >= s_end) {
                try l_compress_rows[orig0].append(tmp, s);
            }
        }

        // Reset the per-supernode global-to-local maps.
        for (rows) |ri| row_global_to_local[ix(ri)] = -1;
        for (scols) |c0| col_global_to_local[c0] = -1;
    }
    // Assemble canonical L CSC without a per-column comparison sort: bucket
    // the emitted entries by original row, then stream rows in final pivot
    // order into each column's reserved slots (rows land already sorted).
    // Dense patterns already have compact row spans where the existing
    // counting sort is cheaper, so keep that path there.
    const l_nnz = l_rows_g.len;
    const dense_pattern = @as(u128, aq.nnz) * 2 >= @as(u128, aq.n) * @as(u128, aq.n);
    const narrow_l = !dense_pattern and n <= std.math.maxInt(u32) and l_nnz <= std.math.maxInt(u32);
    const L = blk: {
        const rowval = try fac_alloc.alloc(Idx, l_nnz);
        errdefer fac_alloc.free(rowval);
        const nzval = try fac_alloc.alloc(Real, l_nnz);
        errdefer fac_alloc.free(nzval);
        if (!narrow_l) {
            for (l_rows_g.items[0..l_nnz]) |*r| r.* = @intCast(row_perm_inv[ix(r.*) - 1] + 1);
            if (l_nnz > 1) try sortCscColumnsByRow(tmp, l_rows_g.items[0..l_nnz], l_vals_g.items[0..l_nnz], l_colptr, n);
            @memcpy(rowval, l_rows_g.items[0..l_nnz]);
            @memcpy(nzval, l_vals_g.items[0..l_nnz]);
        } else {
            const lrows_emit = l_rows_g.items[0..l_nnz];
            const lvals_emit = l_vals_g.items[0..l_nnz];
            const rowcnt = try tmp.alloc(u32, n);
            @memset(rowcnt, 0);
            for (lrows_emit) |r| rowcnt[ix(r) - 1] += 1;
            const rowptr = try tmp.alloc(u32, n + 1);
            rowptr[0] = 0;
            for (0..n) |ri| rowptr[ri + 1] = rowptr[ri] + rowcnt[ri];
            const row_col = try tmp.alloc(u32, l_nnz);
            const row_val = try tmp.alloc(Real, l_nnz);
            const rfill = try tmp.alloc(u32, n);
            @memcpy(rfill, rowptr[0..n]);
            var col0: usize = 0;
            while (col0 < n) : (col0 += 1) {
                var pp: usize = ix(l_colptr[col0]) - 1;
                const pend: usize = ix(l_colptr[col0 + 1]) - 1;
                while (pp < pend) : (pp += 1) {
                    const orig = ix(lrows_emit[pp]) - 1;
                    const dst = rfill[orig];
                    rfill[orig] = dst + 1;
                    row_col[dst] = @intCast(col0 + 1);
                    row_val[dst] = lvals_emit[pp];
                }
            }
            const cursor = try tmp.alloc(u32, n);
            col0 = 0;
            while (col0 < n) : (col0 += 1) cursor[col0] = @intCast(ix(l_colptr[col0]) - 1);
            var pivpos: usize = 1;
            while (pivpos <= n) : (pivpos += 1) {
                const orig = row_perm[pivpos - 1];
                var q: usize = rowptr[orig];
                const qend: usize = rowptr[orig + 1];
                while (q < qend) : (q += 1) {
                    const c: usize = row_col[q] - 1;
                    const dst = cursor[c];
                    cursor[c] = dst + 1;
                    rowval[dst] = @intCast(pivpos);
                    nzval[dst] = row_val[q];
                }
            }
        }
        l_colptr_live = false;
        break :blk Csc{ .n = n, .colptr = l_colptr, .rowval = rowval, .nzval = nzval };
    };
    errdefer {
        var lt = L;
        lt.deinit(fac_alloc);
    }
    const U = blk: {
        const u_colptr = try fac_alloc.alloc(Idx, n + 1);
        errdefer fac_alloc.free(u_colptr);
        @memset(u_colptr, 0);
        const u_nnz = u_entries.len;
        var sacc: usize = 1;
        var jj: usize = 1;
        while (jj <= n) : (jj += 1) {
            const ccount = u_col_counts[jj];
            u_colptr[jj] = @intCast(sacc);
            sacc += ccount;
        }

        const rowval = try fac_alloc.alloc(Idx, u_nnz);
        errdefer fac_alloc.free(rowval);
        const nzval = try fac_alloc.alloc(Real, u_nnz);
        errdefer fac_alloc.free(nzval);
        for (u_entries.items[0..u_nnz]) |e| {
            const cj: usize = @intCast(e.c);
            const pos = ix(u_colptr[cj]);
            rowval[pos - 1] = @intCast(e.r);
            nzval[pos - 1] = e.v;
            u_colptr[cj] += 1;
        }
        u_colptr[0] = 1;
        break :blk Csc{ .n = n, .colptr = u_colptr, .rowval = rowval, .nzval = nzval };
    };

    const p = try fac_alloc.alloc(Idx, n + 1);
    errdefer fac_alloc.free(p);
    p[0] = 0;
    for (0..n) |i| p[i + 1] = @intCast(row_perm[i] + 1);
    const ip = try invPerm1(fac_alloc, p, n);
    const q = if (options.attach_placeholders) try identityPerm(allocator, n) else @constCast(&[_]Idx{});
    const iq = if (options.attach_placeholders) try identityPerm(allocator, n) else @constCast(&[_]Idx{});
    var ones: []Real = @constCast(&[_]Real{});
    if (options.attach_placeholders) {
        ones = try allocator.alloc(Real, n + 1);
        @memset(ones, 1.0);
    }
    return .{
        .n = n,
        .L = L,
        .U = U,
        .p = p,
        .ip = ip,
        .q = q,
        .iq = iq,
        .R = ones,
        .C = if (options.attach_placeholders) try allocator.dupe(Real, ones) else @constCast(&[_]Real{}),
        .arena = fa.take(),
    };
}

/// Public supernodal LU entry: faer-style compressed sparse panels for full
/// pivoting; the legacy frontal implementation remains for `pivot = :within`.
pub fn supernodalLu(
    allocator: Allocator,
    aq: *const matrices.Mat,
    options: Options,
) !LuFactor {
    if (options.pivot == .within) return supernodalLuLegacy(allocator, aq, options);
    return supernodalLuFaer(allocator, aq, options);
}

/// Left-looking supernodal LU (port of `supernodal_lu`): assemble the frontal,
/// gather descendant L·U updates (SIMD GEMM), dense tall LU with partial
/// pivoting.
fn supernodalLuLegacy(
    allocator: Allocator,
    aq: *const matrices.Mat,
    options: Options,
) !LuFactor {
    const n = try toUsize(aq.n);
    if (n == 0) return error.BadMatrix;
    const nt = if (comptime builtin.single_threaded) 1 else @min(@max(options.threads, 1), max_effective_threads);
    const tmp = luTempArena();
    var sym = try analyzeLu(tmp, aq, options.supernode_min, false, options.max_width_override, false);
    defer sym.deinit(tmp);
    const ns = sym.sup.ns;

    const desc = try descendantsCsr(tmp, &sym);
    defer tmp.free(desc.ptr);
    defer tmp.free(desc.list);
    const Ld = try tmp.alloc(?[]Real, ns);
    @memset(Ld, null);
    const Ud = try tmp.alloc(?[]Real, ns);
    @memset(Ud, null);
    const rows_s = try tmp.alloc(?[]Idx, ns);
    @memset(rows_s, null);
    const cols_s = try tmp.alloc(?[]Idx, ns);
    @memset(cols_s, null);
    const ccols = try tmp.alloc([]Idx, ns);
    for (ccols) |*c| c.* = &.{};
    var fa = LuFactorArena.init(allocator, options.pool_factor);
    defer fa.releaseOnError();
    const fac_alloc = fa.alloc();
    const p = try fac_alloc.alloc(Idx, n + 1);
    errdefer fac_alloc.free(p);
    @memset(p, 0);
    const pinv = try tmp.alloc(Idx, n + 1);
    defer tmp.free(pinv);
    @memset(pinv, 0);

    const roots = countRoots(sym.sub_parent, ns);
    const work_est: usize = n *| sym.fill_est;
    const min_subtree_work: usize = 1 << 23;
    const want_parallel = nt > 1 and ns > 0 and roots > 1 and work_est >= min_subtree_work;
    var lists: [][]usize = &.{};
    var parallel = false;
    if (want_parallel) {
        const req = @min(nt, roots);
        lists = try partitionSubtrees(tmp, sym.sub_parent, ns, req);
        parallel = lists.len > 1;
    }

    const out_hint = @min(@max(64, @min(@max(sym.fill_est, sym.n), 4 * try toUsize(aq.nnz))), 2_000_000);
    var shared_out_arr: [1]SOut = undefined;
    var outs: []SOut = &.{};
    if (!parallel) {
        shared_out_arr[0] = try SOut.initCap(tmp, out_hint);
    } else {
        outs = try tmp.alloc(SOut, lists.len);
    }

    const intra_threads: usize = if (nt > 1 and work_est >= (1 << 20)) nt else 1;
    var ctx = SnpCtx{
        .a = aq,
        .sym = &sym,
        .pivot_full = options.pivot == .full,
        .tol = options.tol,
        .Ld = Ld,
        .Ud = Ud,
        .rows_s = rows_s,
        .cols_s = cols_s,
        .ccols = ccols,
        .desc_ptr = desc.ptr,
        .desc_list = desc.list,
        .p = p,
        .pinv = pinv,
        .kernels = .{ .threads = if (parallel) 1 else intra_threads, .min_elems = options.min_elems, .min_side = options.min_side },
        .blocked = options.blocked,
        .blocked_nb = options.blocked_nb,
        .blocked_min_work = options.blocked_min_work,
    };

    var actual_workers: usize = 1;
    if (!parallel) {
        var sc = MfScratch.init(tmp, n) catch |err| return err;
        defer sc.deinit(tmp);
        sc.ext_blk = options.blocked_ws;
        sc.out = &shared_out_arr[0];
        var s: usize = 0;
        while (s < ns) : (s += 1) try snpOne(&ctx, &sc, s);
    } else {
        const errs = try tmp.alloc(?anyerror, lists.len);
        @memset(errs, null);
        const job = try tmp.create(SnpParallelJob);
        job.* = .{
            .ctx = &ctx,
            .lists = lists,
            .outs = outs,
            .out_cap = @max(64, out_hint / lists.len),
            .main_alloc = tmp,
            .ext_blk = options.blocked_ws,
            .errs = errs,
        };
        var host_guard = dense_core.hostBlasSingleBegin();
        defer host_guard.end();
        const pool = thread_pool.get(lists.len);
        pool.run(.{ .ctx = @ptrCast(job), .runFn = snpParallelRun });
        actual_workers = @max(job.actual.load(.acquire), 1);
        for (job.errs[0..@min(actual_workers, job.errs.len)]) |maybe| {
            if (maybe) |err| return err;
        }
    }

    var L: Csc = undefined;
    var U: Csc = undefined;
    if (!parallel) {
        L = try cscFromOutsNodup(fac_alloc, n, shared_out_arr[0..1], pinv, true);
    } else {
        L = try cscFromOutsNodup(fac_alloc, n, outs[0..actual_workers], pinv, true);
    }
    errdefer {
        var ltmp = L;
        ltmp.deinit(fac_alloc);
    }
    if (!parallel) {
        U = try cscFromOutsNodup(fac_alloc, n, shared_out_arr[0..1], pinv, false);
    } else {
        U = try cscFromOutsNodup(fac_alloc, n, outs[0..actual_workers], pinv, false);
    }
    const ip = try invPerm1(fac_alloc, p, n);
    const q = if (options.attach_placeholders) try identityPerm(allocator, n) else @constCast(&[_]Idx{});
    const iq = if (options.attach_placeholders) try identityPerm(allocator, n) else @constCast(&[_]Idx{});
    var ones: []Real = @constCast(&[_]Real{});
    if (options.attach_placeholders) {
        ones = try allocator.alloc(Real, n + 1);
        @memset(ones, 1.0);
    }
    return .{
        .n = n,
        .L = L,
        .U = U,
        .p = p,
        .ip = ip,
        .q = q,
        .iq = iq,
        .R = ones,
        .C = if (options.attach_placeholders) try allocator.dupe(Real, ones) else @constCast(&[_]Real{}),
        .arena = fa.take(),
    };
}

// ---------------------------------------------------------------------------
// KLU: per-block AMD, block factorization, block solve
// ---------------------------------------------------------------------------

/// Per-block fill-reducing orderings (pattern-only, reusable across values):
/// `blkiq[k] = invperm(_lu_order(Bk))` — port of `_klu_block_amd`.
pub fn kluBlockAmd(
    allocator: Allocator,
    b: *const matrices.Mat,
    blk_start: []const Idx,
) ![][]Idx {
    const nb = blk_start.len - 1;
    const out = try allocator.alloc([]Idx, nb);
    errdefer allocator.free(out);
    var k: usize = 0;
    while (k < nb) : (k += 1) {
        const first0 = ix(blk_start[k]);
        const last0 = ix(blk_start[k + 1]);
        const full = first0 == 0 and last0 == try toUsize(b.n);
        var bk_owned: ?matrices.Mat = null;
        if (!full) bk_owned = try blockSubmatrix(allocator, b, first0, last0);
        defer if (bk_owned) |*m| m.deinit(allocator);
        const bk: *const matrices.Mat = if (bk_owned) |*m| m else b;
        const p = try luOrder(allocator, bk);
        defer allocator.free(p);
        const w = try toUsize(bk.n);
        out[k] = try invPerm1(allocator, p, w);
    }
    return out;
}

/// Symmetric pattern+value test (`_is_symmetric_roundoff` in Julia), used by
/// KLU's SPD-block fast path. Columns are sorted so each mirrored entry is
/// found with a binary search.
fn isSymmetricRoundoff(m: *const matrices.Mat) !bool {
    const n = try toUsize(m.n);
    if (try toUsize(m.nnz) != m.rowval.len or try toUsize(m.nnz) != m.nzval.len) return false;
    const scale: Real = 64.0 * std.math.floatEps(Real);
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const sej = mcolptr(m, j);
        var p = sej[0];
        while (p < sej[1]) : (p += 1) {
            const i: usize = @intCast(m.rowval[p]);
            if (i < 1 or i > n) return false;
            const sei = mcolptr(m, i);
            var lo = sei[0];
            var hi = sei[1];
            var found: usize = undefined;
            var hit = false;
            while (lo < hi) {
                const mid = lo + (hi - lo) / 2;
                const r: usize = @intCast(m.rowval[mid]);
                if (r == j) {
                    found = mid;
                    hit = true;
                    break;
                } else if (r < j) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if (!hit) return false;
            const a = m.nzval[p];
            const b = m.nzval[found];
            if (a != b) {
                const ab = @max(@abs(a), @abs(b));
                if (@abs(a - b) > scale * ab) return false;
            }
        }
    }
    return true;
}

/// `_klu_block_lu`: dense-frontal multifrontal for large ill-structured blocks,
/// supernodal for symmetric SPD blocks (the the Julia `_klu_block_lu` Cholesky fast
/// path), Gilbert–Peierls otherwise (small blocks and incomplete LU).
fn kluBlockLu(
    allocator: Allocator,
    bkp: *const matrices.Mat,
    bk: *const matrices.Mat,
    tol: Real,
    threads: usize,
) !LuFactor {
    const n = try toUsize(bkp.n);
    const nnz = try toUsize(bkp.nnz);
    if (tol <= 0 and n >= 64 and nnz * 8 >= n * (n + 1)) {
        return multifrontalLu(allocator, bkp, .{
            .method = .multifrontal,
            .pivot = .full,
            .supernode_min = 16,
            .tol = tol,
            .threads = threads,
            .pool_factor = false,
        });
    }
    if (tol <= 0 and n >= 64 and try isSymmetricRoundoff(bk)) {
        if (supernodalLu(allocator, bkp, .{
            .method = .supernodal,
            .pivot = .full,
            .supernode_min = 16,
            .tol = tol,
            .threads = threads,
            .scale = false,
            .pool_factor = false,
        })) |f| {
            return f;
        } else |err| {
            if (err != error.SingularPivot) return err;
        }
    }
    // Like the branches above, never pool: the caller moves L/U/p/ip into a
    // KLU `Block` that frees them individually with `allocator`.
    return gilbertPeierlsLuEx(allocator, bkp, tol, true, false, 0);
}

const KluWorker = struct {
    b: *const matrices.Mat,
    blk_start: []const Idx,
    blkiq: [][]Idx,
    blocks: []Block,
    tol: Real,
    threads: usize,
    allocator: Allocator,
    /// Allocator for the block's returned factor slices. On the single-thread
    /// C-allocator path this is the enclosing KLU factor arena; multiple
    /// workers never share an arena because threaded KLU disables pooling.
    factor_alloc: Allocator,
    list: []const usize,
    err: ?anyerror = null,
};

fn kluWorkerRun(wk: *KluWorker) void {
    for (wk.list) |k| {
        kluOneBlock(wk, k) catch |err| {
            wk.err = err;
            return;
        };
    }
}

const KluParallelJob = struct {
    b: *const matrices.Mat,
    blk_start: []const Idx,
    blkiq: [][]Idx,
    blocks: []Block,
    tol: Real,
    allocator: Allocator,
    factor_alloc: Allocator,
    lists: []const []usize,
    actual: @import("atomic.zig").Value(usize) = @import("atomic.zig").Value(usize).init(0),
    errs: []?anyerror,
};

fn kluParallelRun(raw: *const anyopaque, worker: usize, nworkers: usize) void {
    const job: *KluParallelJob = @ptrCast(@alignCast(@constCast(raw)));
    job.actual.store(nworkers, .release);
    var wk = KluWorker{
        .b = job.b,
        .blk_start = job.blk_start,
        .blkiq = job.blkiq,
        .blocks = job.blocks,
        .tol = job.tol,
        .threads = 1,
        .allocator = job.allocator,
        .factor_alloc = job.factor_alloc,
        .list = undefined,
    };
    var li = worker;
    while (li < job.lists.len) : (li += nworkers) {
        for (job.lists[li]) |k| {
            kluOneBlock(&wk, k) catch |err| {
                job.errs[worker] = err;
                return;
            };
        }
    }
}

fn kluOneBlock(wk: *KluWorker, k: usize) !void {
    const allocator = wk.allocator;
    const start = ix(wk.blk_start[k]);
    const end = ix(wk.blk_start[k + 1]);
    const full = start == 0 and end == try toUsize(wk.b.n);
    var bk_owned: ?matrices.Mat = null;
    if (!full) bk_owned = try blockSubmatrix(allocator, wk.b, start, end);
    defer if (bk_owned) |*m| m.deinit(allocator);
    const bk: *const matrices.Mat = if (bk_owned) |*m| m else wk.b;
    const w = try toUsize(bk.n);
    const pcol = try invPerm1(allocator, wk.blkiq[k], w);
    defer allocator.free(pcol);
    var ident = true;
    var qq: usize = 1;
    while (qq <= w) : (qq += 1) {
        if (pcol[qq] != @as(Idx, @intCast(qq))) {
            ident = false;
            break;
        }
    }
    var bkp_owned: ?matrices.Mat = null;
    if (!ident) bkp_owned = try permuteColumns(allocator, bk, pcol);
    defer if (bkp_owned) |*m| m.deinit(allocator);
    const bkp: *const matrices.Mat = if (bkp_owned) |*m| m else bk;
    const factor_alloc = wk.factor_alloc;
    const f = try kluBlockLu(factor_alloc, bkp, bk, wk.tol, wk.threads);
    factor_alloc.free(f.q);
    factor_alloc.free(f.iq);
    factor_alloc.free(f.R);
    factor_alloc.free(f.C);
    wk.blocks[k] = .{
        .n = w,
        .L = f.L,
        .U = f.U,
        .p = f.p,
        .ip = f.ip,
        .blkiq = wk.blkiq[k],
    };
}

/// Numeric KLU phase given the reusable BTF and per-block orderings; `b` is
/// `A[p,q]` (already scaled).
pub fn kluFactorize(
    allocator: Allocator,
    b: *const matrices.Mat,
    bt: *const Btf,
    blkiq: [][]Idx,
    options: Options,
) !KluFactor {
    const n = try toUsize(b.n);
    const nb = bt.nblocks;
    const nt = if (comptime builtin.single_threaded) 1 else @min(@max(options.threads, 1), max_effective_threads);
    const nnz_b = try toUsize(b.nnz);

    // Estimate per-block numeric work from the diagonal-block sizes and
    // nonzero counts. Spawning/joining workers for tiny blocks (e.g. dense
    // 8x8 block-diagonal matrices) costs far more than the factorization;
    // only spool the persistent pool once the total block work justifies it.
    // The explicit single-thread path skips the scan entirely.
    var parallel = false;
    if (nt > 1 and nb > 1) {
        var total_work: usize = 0;
        var max_block_work: usize = 0;
        const diag_nnz = try allocator.alloc(usize, nb);
        defer allocator.free(diag_nnz);
        @memset(diag_nnz, 0);
        var kk: usize = 0;
        while (kk < nb) : (kk += 1) {
            const s0 = ix(bt.blk_start[kk]);
            const e0 = ix(bt.blk_start[kk + 1]);
            var jj = s0 + 1;
            while (jj <= e0) : (jj += 1) {
                const se = mcolptr(b, jj);
                var p = se[0];
                while (p < se[1]) : (p += 1) {
                    const r: usize = @intCast(b.rowval[p]);
                    if (r >= s0 + 1 and r <= e0) diag_nnz[kk] += 1;
                }
            }
        }
        kk = 0;
        while (kk < nb) : (kk += 1) {
            const w = ix(bt.blk_start[kk + 1]) - ix(bt.blk_start[kk]);
            const bw = w *| diag_nnz[kk];
            total_work +|= bw;
            if (bw > max_block_work) max_block_work = bw;
        }
        const min_klu_parallel_work: usize = 1 << 17;
        parallel = total_work >= min_klu_parallel_work and
            max_block_work >= (min_klu_parallel_work / 4);
    }

    // A factor arena is only safe when a single worker allocates from it;
    // threaded factorization keeps independent caller-allocated slices.
    // Tiny many-block factors (e.g. 32 dense 8x8 blocks) spend more on
    // nested scratch-arena bookkeeping than the per-slice malloc/free they
    // replace, so only pool once the factor scale justifies it.
    const pool_large = @as(u128, n) * @as(u128, nnz_b) >= (1 << 20);
    var fa = LuFactorArena.init(allocator, options.pool_factor and !parallel and pool_large);
    defer fa.releaseOnError();
    const fac_alloc = fa.alloc();
    const blocks = try fac_alloc.alloc(Block, nb);
    errdefer fac_alloc.free(blocks);

    if (!parallel) {
        var wk = KluWorker{
            .b = b,
            .blk_start = bt.blk_start,
            .blkiq = blkiq,
            .blocks = blocks,
            .tol = options.tol,
            .threads = if (nt > 1) nt else 1,
            .allocator = allocator,
            .factor_alloc = fac_alloc,
            .list = undefined,
        };
        var all = try allocator.alloc(usize, nb);
        defer allocator.free(all);
        var k: usize = 0;
        while (k < nb) : (k += 1) all[k] = k;
        wk.list = all;
        kluWorkerRun(&wk);
        if (wk.err) |err| return err;
    } else {
        const nt2 = @min(nt, nb);
        const lists = try allocator.alloc([]usize, nt2);
        for (lists, 0..) |*lst, i| {
            var count: usize = 0;
            var k = i;
            while (k < nb) : (k += nt2) count += 1;
            lst.* = try allocator.alloc(usize, count);
            var pos: usize = 0;
            k = i;
            while (k < nb) : (k += nt2) {
                lst.*[pos] = k;
                pos += 1;
            }
        }
        defer {
            for (lists) |lst| allocator.free(lst);
            allocator.free(lists);
        }
        const errs = try allocator.alloc(?anyerror, nt2);
        defer allocator.free(errs);
        @memset(errs, null);
        var job = KluParallelJob{
            .b = b,
            .blk_start = bt.blk_start,
            .blkiq = blkiq,
            .blocks = blocks,
            .tol = options.tol,
            .allocator = allocator,
            .factor_alloc = fac_alloc,
            .lists = lists,
            .errs = errs,
        };
        var host_guard = dense_core.hostBlasSingleBegin();
        defer host_guard.end();
        const pool = thread_pool.get(nt2);
        pool.run(.{ .ctx = @ptrCast(&job), .runFn = kluParallelRun });
        const actual = @max(job.actual.load(.acquire), 1);
        for (errs[0..@min(actual, errs.len)]) |maybe| {
            if (maybe) |err| return err;
        }
    }

    // strictly upper-block coupling
    var oi: Grow(Idx) = try Grow(Idx).init(allocator, 16);
    defer oi.deinit();
    var oj: Grow(Idx) = try Grow(Idx).init(allocator, 16);
    defer oj.deinit();
    var ov: Grow(Real) = try Grow(Real).init(allocator, 16);
    defer ov.deinit();
    const blkind = try allocator.alloc(usize, n + 1);
    defer allocator.free(blkind);
    @memset(blkind, 0);
    var k2: usize = 0;
    while (k2 < nb) : (k2 += 1) {
        var jj = ix(bt.blk_start[k2]) + 1;
        const jend = ix(bt.blk_start[k2 + 1]);
        while (jj <= jend) : (jj += 1) blkind[jj] = k2 + 1;
    }
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const kj = blkind[j];
        const se = mcolptr(b, j);
        var p = se[0];
        while (p < se[1]) : (p += 1) {
            const i: usize = @intCast(b.rowval[p]);
            if (blkind[i] < kj) {
                try oi.append(@intCast(i));
                try oj.append(@intCast(j));
                try ov.append(b.nzval[p]);
            }
        }
    }
    const offB = try cscFromCoo(fac_alloc, n, oi.items[0..oi.len], oj.items[0..oj.len], ov.items[0..ov.len]);
    errdefer {
        var tmp = offB;
        tmp.deinit(fac_alloc);
    }
    const q = try fac_alloc.dupe(Idx, bt.q);
    errdefer fac_alloc.free(q);
    const p = try fac_alloc.dupe(Idx, bt.p);
    errdefer fac_alloc.free(p);
    const iq = try invPerm1(fac_alloc, q, n);
    errdefer fac_alloc.free(iq);
    // block positions in the B index space (1..n); the diagonal blocks occupy
    // the contiguous position ranges [blk_start[k]+1, blk_start[k+1]].
    const blk_cols = try fac_alloc.alloc(Idx, n);
    errdefer fac_alloc.free(blk_cols);
    for (blk_cols, 0..) |*c, idx| c.* = @intCast(idx + 1);
    const blk_start2 = try fac_alloc.dupe(Idx, bt.blk_start);
    errdefer fac_alloc.free(blk_start2);
    const ones = try allocator.alloc(Real, n + 1);
    @memset(ones, 1.0);
    return .{
        .n = n,
        .blocks = blocks,
        .blk_start = blk_start2,
        .blk_cols = blk_cols,
        .offB = offB,
        .p = p,
        .q = q,
        .iq = iq,
        .blkiq = blkiq,
        .R = ones,
        .C = try allocator.dupe(Real, ones),
        .arena = fa.take(),
    };
}

/// Numeric KLU factorization from a reusable pattern analysis (BTF ordering
/// and per-block column orders), with sum scaling and the caller-owned
/// scaling arrays attached to the factor.
pub fn kluFactorizeScaled(
    allocator: Allocator,
    mat: *const matrices.Mat,
    bt: *const Btf,
    blkiq_src: []const []Idx,
) !KluFactor {
    const sc = try luScale(allocator, mat);
    const R = sc.R;
    errdefer allocator.free(R);
    const C = sc.C;
    errdefer allocator.free(C);
    var scaled = try scaleMatrix(allocator, mat, R, C);
    defer scaled.deinit(allocator);
    var bperm = try permuteRowsCols(allocator, &scaled, bt.p, bt.q);
    defer bperm.deinit(allocator);
    const blkiq = try allocator.alloc([]Idx, blkiq_src.len);
    var built: usize = 0;
    errdefer {
        for (blkiq[0..built]) |x| allocator.free(x);
        allocator.free(blkiq);
    }
    while (built < blkiq_src.len) : (built += 1) {
        blkiq[built] = try allocator.dupe(Idx, blkiq_src[built]);
    }
    var kf = try kluFactorize(allocator, &bperm, bt, blkiq, .{
        .tol = 0,
        .scale = false,
        .threads = 1,
    });
    allocator.free(kf.R);
    allocator.free(kf.C);
    kf.R = R;
    kf.C = C;
    return kf;
}

// ---------------------------------------------------------------------------
// Sum scaling (Curtis-Reid; KLU default) - `_lu_scale`/`_scale_matrix`
// ---------------------------------------------------------------------------

pub const Scaling = struct { R: []Real, C: []Real };

pub fn luScale(allocator: Allocator, m: *const matrices.Mat) !Scaling {
    const n = try toUsize(m.n);
    const R = try allocator.alloc(Real, n + 1);
    errdefer allocator.free(R);
    const C = try allocator.alloc(Real, n + 1);
    errdefer allocator.free(C);
    @memset(R, 1.0);
    @memset(C, 1.0);
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const se = mcolptr(m, j);
        var s: Real = 0;
        var p = se[0];
        while (p < se[1]) : (p += 1) s += @abs(m.nzval[p]);
        if (s != 0) C[j] = 1.0 / s;
    }
    const rowsum = try luTempArena().alloc(Real, n + 1);
    @memset(rowsum, 0);
    j = 1;
    while (j <= n) : (j += 1) {
        const se = mcolptr(m, j);
        var p = se[0];
        while (p < se[1]) : (p += 1) rowsum[@intCast(m.rowval[p])] += @abs(m.nzval[p]);
    }
    var i: usize = 1;
    while (i <= n) : (i += 1) {
        if (rowsum[i] != 0) R[i] = 1.0 / rowsum[i];
    }
    return .{ .R = R, .C = C };
}

pub fn scaleMatrix(allocator: Allocator, m: *const matrices.Mat, R: []const Real, C: []const Real) !matrices.Mat {
    const n = try toUsize(m.n);
    const nnz = try toUsize(m.nnz);
    const colptr = try allocator.dupe(Idx, m.colptr);
    errdefer allocator.free(colptr);
    const rowval = try allocator.dupe(Idx, m.rowval);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(Real, nnz);
    errdefer allocator.free(nzval);
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const se = mcolptr(m, j);
        var p = se[0];
        while (p < se[1]) : (p += 1) {
            const i: usize = @intCast(m.rowval[p]);
            nzval[p] = m.nzval[p] * R[i] * C[j];
        }
    }
    return .{ .dim = m.dim, .N = m.N, .n = m.n, .nnz = m.nnz, .colptr = colptr, .rowval = rowval, .nzval = nzval };
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

pub fn factorize(
    allocator: Allocator,
    mat: *const matrices.Mat,
    options: Options,
) !Factor {
    const n = try toUsize(mat.n);
    if (n == 0) return error.BadMatrix;
    if (mat.colptr.len != n + 1) return error.BadMatrix;
    if (mat.rowval.len != mat.nzval.len) return error.BadMatrix;

    var R: []Real = undefined;
    var C: []Real = undefined;
    if (options.scale) {
        const sc = try luScale(allocator, mat);
        R = sc.R;
        C = sc.C;
    } else {
        R = try allocator.alloc(Real, n + 1);
        errdefer allocator.free(R);
        C = try allocator.alloc(Real, n + 1);
        errdefer allocator.free(C);
        @memset(R, 1.0);
        @memset(C, 1.0);
    }
    errdefer allocator.free(R);
    errdefer allocator.free(C);

    if (options.method == .klu) {
        var scaled: ?matrices.Mat = null;
        defer if (scaled) |*mm| mm.deinit(allocator);
        if (options.scale) scaled = try scaleMatrix(allocator, mat, R, C);
        const s: *const matrices.Mat = if (scaled) |*mm| mm else mat;
        var bt = try btf(allocator, s);
        defer bt.deinit(allocator);
        var bperm = try permuteRowsCols(allocator, s, bt.p, bt.q);
        defer bperm.deinit(allocator);
        const blkiq = try kluBlockAmd(allocator, &bperm, bt.blk_start);
        errdefer {
            for (blkiq) |x| allocator.free(x);
            allocator.free(blkiq);
        }
        var kf = try kluFactorize(allocator, &bperm, &bt, blkiq, options);
        allocator.free(kf.R);
        allocator.free(kf.C);
        kf.R = R;
        kf.C = C;
        return .{ .klu = kf };
    }

    const q = if (options.q_override) |qo| blk: {
        if (qo.len != n + 1) return error.BadPermutation;
        break :blk try allocator.dupe(Idx, qo);
    } else switch (options.ordering) {
        .natural => try identityPerm(allocator, n),
        .amd => try luOrder(allocator, mat),
    };
    errdefer allocator.free(q);
    var aq_owned: ?matrices.Mat = null;
    defer if (aq_owned) |*mm| mm.deinit(allocator);
    var aq: *const matrices.Mat = undefined;
    if (options.scale) {
        aq_owned = try scalePermuteColumns(allocator, mat, R, C, q);
        aq = &aq_owned.?;
    } else if (isIdentityPermIdx(q, n)) {
        aq = mat;
    } else {
        aq_owned = try permuteColumns(allocator, mat, q);
        aq = &aq_owned.?;
    }
    var fopts = options;
    fopts.attach_placeholders = false;
    var lu = switch (options.method) {
        .multifrontal => try multifrontalLu(allocator, aq, fopts),
        .supernodal => try supernodalLu(allocator, aq, fopts),
        .gilbert_peierls => try gilbertPeierlsLuEx(allocator, aq, options.tol, false, options.pool_factor, 0),
        .klu => unreachable,
    };
    errdefer {
        var tmp = lu;
        tmp.deinit(allocator);
    }
    const iq = try invPerm1(allocator, q, n);
    lu.q = q;
    lu.iq = iq;
    lu.R = R;
    lu.C = C;
    return .{ .lu = lu };
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

fn matFromCoo(allocator: Allocator, n: usize, i: []const Idx, j: []const Idx, v: []const Real) !matrices.Mat {
    var c = try cscFromCoo(allocator, n, i, j, v);
    return .{
        .dim = 0,
        .N = 0,
        .n = n,
        .nnz = c.nnz(),
        .colptr = c.colptr,
        .rowval = c.rowval,
        .nzval = c.nzval,
    };
}

/// Row-major dense -> Mat (zeros dropped).
fn matFromDense(allocator: Allocator, n: usize, mrow: []const Real) !matrices.Mat {
    var i: Grow(Idx) = try Grow(Idx).init(allocator, n * n);
    defer i.deinit();
    var j: Grow(Idx) = try Grow(Idx).init(allocator, n * n);
    defer j.deinit();
    var v: Grow(Real) = try Grow(Real).init(allocator, n * n);
    defer v.deinit();
    var r: usize = 0;
    while (r < n) : (r += 1) {
        var c: usize = 0;
        while (c < n) : (c += 1) {
            const x = mrow[r * n + c];
            if (x != 0) {
                try i.append(@intCast(r + 1));
                try j.append(@intCast(c + 1));
                try v.append(x);
            }
        }
    }
    return matFromCoo(allocator, n, i.items[0..i.len], j.items[0..j.len], v.items[0..v.len]);
}

/// y = M x for a 1-based CSC Mat.
pub fn matMulVec(allocator: Allocator, m: *const matrices.Mat, x: []const Real) ![]Real {
    const n = try toUsize(m.n);
    const y = try allocator.alloc(Real, n);
    @memset(y, 0);
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const se = mcolptr(m, j);
        const xc = x[j - 1];
        if (xc == 0) continue;
        var p = se[0];
        while (p < se[1]) : (p += 1) y[ix(m.rowval[p] - 1)] += m.nzval[p] * xc;
    }
    return y;
}

/// y = M x for a 1-based CSC Csc.
pub fn cscMulVec(allocator: Allocator, c: *const Csc, x: []const Real) ![]Real {
    const y = try allocator.alloc(Real, c.n);
    @memset(y, 0);
    var j: usize = 1;
    while (j <= c.n) : (j += 1) {
        const xc = x[j - 1];
        var p: usize = ix(c.colptr[j - 1] - 1);
        const end = ix(c.colptr[j] - 1);
        while (p < end) : (p += 1) y[ix(c.rowval[p] - 1)] += c.nzval[p] * xc;
    }
    return y;
}

fn splitmixX(allocator: Allocator, n: usize) ![]Real {
    const x = try allocator.alloc(Real, n);
    var state: u64 = 0x0000000000C0FFEE;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        state +%= 0x9E3779B97F4A7C15;
        var z = state;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        z = z ^ (z >> 31);
        const bits = z >> 11;
        x[i] = @floatCast(2.0 * @as(f64, @floatFromInt(bits)) / 9007199254740992.0 - 1.0);
    }
    return x;
}

fn norm2(v: []const Real) Real {
    var s: Real = 0;
    for (v) |x| s += x * x;
    return @sqrt(s);
}

/// Relative solve residual ||A x - b|| / ||b|| with b = A·x_true.
fn solveResidual(allocator: Allocator, a: *const matrices.Mat, f: *const Factor, xt: []const Real) !Real {
    const b = try matMulVec(allocator, a, xt);
    defer allocator.free(b);
    const x = try allocator.dupe(Real, b);
    defer allocator.free(x);
    f.solve(allocator, x) catch |err| return err;
    const ax = try matMulVec(allocator, a, x);
    defer allocator.free(ax);
    var diff = try allocator.alloc(Real, b.len);
    defer allocator.free(diff);
    for (b, ax, 0..) |bb, aa, i| diff[i] = aa - bb;
    const nb = norm2(b);
    return if (nb == 0) norm2(diff) else norm2(diff) / nb;
}

/// Roundoff guard for the configured real type (tests only): a tolerance that
/// is meaningful in f64 is far below f32 roundoff, so relax it in f32 builds.
fn resTol(comptime f64_tol: f64) Real {
    return if (Real == f32) @floatCast(@max(f64_tol * 1e6, 1e-5)) else @floatCast(f64_tol);
}

fn expectResidual(allocator: Allocator, a: *const matrices.Mat, f: *const Factor, tol: Real) !void {
    const xt = try splitmixX(allocator, a.n);
    defer allocator.free(xt);
    const r = try solveResidual(allocator, a, f, xt);
    try std.testing.expect(r <= tol);
}

fn permEqual(a: []const Idx, b: []const Idx) bool {
    return std.mem.eql(Idx, a, b);
}

fn cscDenseEqual(allocator: Allocator, x: *const Csc, y: *const Csc, tol: Real) !bool {
    const dx = try x.toDense(allocator);
    defer allocator.free(dx);
    const dy = try y.toDense(allocator);
    defer allocator.free(dy);
    var maxd: Real = 0;
    var maxy: Real = 0;
    for (dx, dy) |a, b| {
        maxd = @max(maxd, @abs(a - b));
        maxy = @max(maxy, @abs(b));
    }
    return maxd <= tol * @max(maxy, 1.0);
}

test "tallLU: SIMD and scalar agree bitwise, pivoting swaps rows" {
    const nr = 4;
    const nc = 4;
    // column-major, leading dimension nr
    var f0 = [_]Real{
        0, 2, 1, 5, // column 0
        3, 4, 0, 1, // column 1
        1.5, 2, 7, 3, // column 2
        2, 1, 2, 9, // column 3
    };
    var f1 = f0;
    var rows0 = [_]Idx{ 1, 2, 3, 4 };
    var rows1 = [_]Idx{ 1, 2, 3, 4 };
    try tallLu(false, f0[0..], nr, nr, nc, &rows0, 3, true);
    try tallLu(true, f1[0..], nr, nr, nc, &rows1, 3, true);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(f0[0..]), std.mem.sliceAsBytes(f1[0..]));
    try std.testing.expectEqualSlices(Idx, &rows1, &rows0);
    try std.testing.expect(rows0[0] == 4); // |5| beats |0| in column 0
}

test "cscFromCoo: sorting, duplicates and exact-zero dropping" {
    const allocator = std.testing.allocator;
    const i = [_]Idx{ 2, 1, 2 };
    const j = [_]Idx{ 1, 1, 1 };
    const v = [_]Real{ 1.0, 2.0, -1.0 };
    var c = try cscFromCoo(allocator, 2, &i, &j, &v);
    defer c.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), c.nnz());
    try std.testing.expectEqual(@as(Idx, 1), c.rowval[0]);
    try std.testing.expectEqual(@as(Real, 2.0), c.nzval[0]);
}

test "etreeAta and LU supernodes on a banded matrix" {
    const allocator = std.testing.allocator;
    // tridiagonal-ish unsymmetric 4x4
    var a = try matFromDense(allocator, 4, &[_]Real{
        4, 1, 0, 0,
        2, 4, 1, 0,
        0, 2, 4, 1,
        0, 0, 2, 4,
    });
    defer a.deinit(allocator);
    const parent = try etreeAta(allocator, &a);
    defer allocator.free(parent);
    // chain: parent[k] = k+1 except root
    try std.testing.expectEqual(@as(Idx, 2), parent[1]);
    try std.testing.expectEqual(@as(Idx, 3), parent[2]);
    try std.testing.expectEqual(@as(Idx, 4), parent[3]);
    try std.testing.expectEqual(@as(Idx, 0), parent[4]);
    var sup = try luSupernodes(allocator, parent, 4, 16);
    defer sup.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), sup.ns);
    try std.testing.expectEqual(@as(Idx, 1), sup.first[0]);
    try std.testing.expectEqual(@as(Idx, 4), sup.last[0]);
}

test "BTF: reducible block upper-triangular matrix" {
    const allocator = std.testing.allocator;
    const n = 5;
    var a = try matFromCoo(allocator, n, &[_]Idx{
        1, 2, 1, 2, 1, 3, 4, 5, 3, 4, 5, 3, 4, 5,
    }, &[_]Idx{
        1, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5,
    }, &[_]Real{
        4, 2, 1, 3, 1, 5, 1, 2, 1, 4, 1, 1, 1, 3,
    });
    defer a.deinit(allocator);
    var bt = try btf(allocator, &a);
    defer bt.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 2), bt.nblocks);
    try std.testing.expectEqual(@as(Idx, 0), bt.blk_start[0]);
    try std.testing.expectEqual(@as(Idx, 2), bt.blk_start[1]);
    try std.testing.expectEqual(@as(Idx, 5), bt.blk_start[2]);
    var seen = [_]bool{ false, false, false, false, false, false };
    for (bt.q[1..]) |x| {
        try std.testing.expect(x >= 1 and x <= n and !seen[ix(x)]);
        seen[ix(x)] = true;
    }
}

test "BTF: structurally singular matrix errors" {
    const allocator = std.testing.allocator;
    var a = try matFromDense(allocator, 3, &[_]Real{
        1, 0, 0,
        0, 0, 0,
        0, 0, 1,
    });
    defer a.deinit(allocator);
    try std.testing.expectError(error.StructurallySingular, btf(allocator, &a));
}

test "Gilbert–Peierls: LU residual and solve" {
    const allocator = std.testing.allocator;
    var a = try matFromDense(allocator, 4, &[_]Real{
        4, 1, 0, 2,
        2, 4, 1, 0,
        0, 2, 4, 1,
        1, 0, 2, 4,
    });
    defer a.deinit(allocator);
    var fac = Factor{ .lu = try gilbertPeierlsLu(allocator, &a, 0.0) };
    defer fac.deinit(allocator);
    try expectResidual(allocator, &a, &fac, resTol(1e-12));
}

test "Gilbert–Peierls: block-diagonal dense fast path and pivoting" {
    const allocator = std.testing.allocator;
    var a = try matFromDense(allocator, 8, &[_]Real{
        0, 3, 1, 0, 0, 0, 0, 0,
        2, 1, 0, 1, 0, 0, 0, 0,
        1, 0, 4, 2, 0, 0, 0, 0,
        0, 1, 2, 5, 0, 0, 0, 0,
        0, 0, 0, 0, 5, 1, 0, 2,
        0, 0, 0, 0, 1, 6, 2, 0,
        0, 0, 0, 0, 0, 2, 7, 1,
        0, 0, 0, 0, 2, 0, 1, 8,
    });
    defer a.deinit(allocator);
    var fac = Factor{ .lu = try gilbertPeierlsLu(allocator, &a, 0.0) };
    defer fac.deinit(allocator);
    try expectResidual(allocator, &a, &fac, resTol(1e-12));
}

test "multifrontal: LU residual, pivots and singular error" {
    const allocator = std.testing.allocator;
    var a = try matFromDense(allocator, 8, &[_]Real{
        4, 1, 0, 0, 2, 0, 0, 0,
        2, 4, 1, 0, 0, 1, 0, 0,
        0, 2, 4, 1, 0, 0, 1, 0,
        0, 0, 2, 4, 1, 0, 0, 1,
        1, 0, 0, 2, 4, 1, 0, 0,
        0, 1, 0, 0, 2, 4, 1, 0,
        0, 0, 1, 0, 0, 2, 4, 1,
        0, 0, 0, 1, 0, 0, 2, 4,
    });
    defer a.deinit(allocator);
    var f = try factorize(allocator, &a, .{ .method = .multifrontal, .ordering = .natural, .scale = false });
    defer f.deinit(allocator);
    try expectResidual(allocator, &a, &f, resTol(1e-12));

    // numerically singular (zero column) -> singular pivot error
    var z = try matFromDense(allocator, 3, &[_]Real{
        1, 0, 2,
        0, 0, 1,
        2, 0, 4,
    });
    defer z.deinit(allocator);
    try std.testing.expectError(error.SingularPivot, factorize(allocator, &z, .{ .method = .multifrontal, .scale = false }));
}

test "supernodal: LU residual on banded and 2D stencil matrices" {
    const allocator = std.testing.allocator;
    var a = try matFromDense(allocator, 6, &[_]Real{
        4, 1, 0, 0, 0, 2,
        2, 4, 1, 0, 0, 0,
        0, 2, 4, 1, 0, 0,
        1, 0, 2, 4, 1, 0,
        0, 1, 0, 2, 4, 1,
        0, 0, 1, 0, 2, 4,
    });
    defer a.deinit(allocator);
    var f = try factorize(allocator, &a, .{ .method = .supernodal, .ordering = .natural, .scale = false, .supernode_min = 2 });
    defer f.deinit(allocator);
    try expectResidual(allocator, &a, &f, resTol(1e-12));

    // 4x4 2D convection–diffusion stencil (n = 16): multiple supernodes
    const N = 4;
    const n = N * N;
    const ii = try allocator.alloc(usize, 0);
    _ = ii;
    var ib: Grow(Idx) = try Grow(Idx).init(allocator, 128);
    defer ib.deinit();
    var jb: Grow(Idx) = try Grow(Idx).init(allocator, 128);
    defer jb.deinit();
    var vb: Grow(Real) = try Grow(Real).init(allocator, 128);
    defer vb.deinit();
    var y: usize = 0;
    while (y < N) : (y += 1) {
        var x: usize = 0;
        while (x < N) : (x += 1) {
            const j = y * N + x;
            try ib.append(@intCast(j + 1));
            try jb.append(@intCast(j + 1));
            try vb.append(4.0);
            if (x > 0) {
                try ib.append(@intCast(j));
                try jb.append(@intCast(j + 1));
                try vb.append(-1.2);
            }
            if (x + 1 < N) {
                try ib.append(@intCast(j + 2));
                try jb.append(@intCast(j + 1));
                try vb.append(-0.8);
            }
            if (y > 0) {
                try ib.append(@intCast(j - N + 1));
                try jb.append(@intCast(j + 1));
                try vb.append(-0.9);
            }
            if (y + 1 < N) {
                try ib.append(@intCast(j + N + 1));
                try jb.append(@intCast(j + 1));
                try vb.append(-1.1);
            }
        }
    }
    var s = try matFromCoo(allocator, n, ib.items[0..ib.len], jb.items[0..jb.len], vb.items[0..vb.len]);
    defer s.deinit(allocator);
    var fs = try factorize(allocator, &s, .{ .method = .supernodal, .ordering = .natural, .scale = false, .supernode_min = 2 });
    defer fs.deinit(allocator);
    try expectResidual(allocator, &s, &fs, resTol(1e-12));
}

test "multifrontal and supernodal agree with Gilbert–Peierls" {
    const allocator = std.testing.allocator;
    var a = try matFromDense(allocator, 6, &[_]Real{
        5, 1, 0, 0, 2, 0,
        2, 5, 1, 0, 0, 1,
        0, 2, 5, 1, 0, 0,
        0, 0, 2, 5, 1, 0,
        1, 0, 0, 2, 5, 1,
        0, 1, 0, 0, 2, 5,
    });
    defer a.deinit(allocator);
    var gp = try gilbertPeierlsLu(allocator, &a, 0.0);
    defer gp.deinit(allocator);
    var mf = try factorize(allocator, &a, .{ .method = .multifrontal, .ordering = .natural, .scale = false });
    defer mf.deinit(allocator);
    var sn = try factorize(allocator, &a, .{ .method = .supernodal, .ordering = .natural, .scale = false });
    defer sn.deinit(allocator);
    try std.testing.expect(try cscDenseEqual(allocator, &gp.L, &mf.lu.L, resTol(1e-12)));
    try std.testing.expect(try cscDenseEqual(allocator, &gp.U, &mf.lu.U, resTol(1e-12)));
    try std.testing.expect(try cscDenseEqual(allocator, &gp.L, &sn.lu.L, resTol(1e-12)));
    try std.testing.expect(try cscDenseEqual(allocator, &gp.U, &sn.lu.U, resTol(1e-12)));
}

test "KLU: BTF blocks, natural block ordering, solve residual" {
    const allocator = std.testing.allocator;
    // 7x7 block upper triangular: blocks (2,3,2) + couplings
    const I = [_]Idx{
        1, 2, 1, 2, 3, 3, 4, 5, 5, 6, 7, 6, 7,
    };
    const J = [_]Idx{
        1, 1, 2, 2, 3, 4, 4, 5, 6, 5, 6, 7, 7,
    };
    const V = [_]Real{
        4, 2, 1, 3, 1.5, 1, 5, 1, 2, 2, 1, 3, 4,
    };
    var a = try matFromCoo(allocator, 7, &I, &J, &V);
    defer a.deinit(allocator);
    var bt = try btf(allocator, &a);
    defer bt.deinit(allocator);
    // SCCs in the BTF order produced by reversing Tarjan's sink-first output:
    // {5,6,7}, {3}, {4}, {1,2} (sizes 3,1,1,2)
    try std.testing.expectEqual(@as(usize, 4), bt.nblocks);
    try std.testing.expectEqualSlices(Idx, &[_]Idx{ 0, 3, 4, 5, 7 }, bt.blk_start);
    var f = try factorize(allocator, &a, .{ .method = .klu, .scale = false });
    defer f.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 4), f.klu.blocks.len);
    try expectResidual(allocator, &a, &f, resTol(1e-12));
}

test "threading: serial and threaded factors are bitwise identical" {
    const allocator = std.testing.allocator;
    // block diagonal with a small coupling -> several top-level subtrees
    const n = 9;
    const vals = try allocator.alloc(Real, n * n);
    defer allocator.free(vals);
    @memset(vals, 0);
    var b: usize = 0;
    while (b < 3) : (b += 1) {
        const o = b * 3;
        vals[(o + 0) * n + o + 0] = 4;
        vals[(o + 1) * n + o + 0] = 2;
        vals[(o + 0) * n + o + 1] = 1;
        vals[(o + 1) * n + o + 1] = 4;
        vals[(o + 2) * n + o + 1] = 2;
        vals[(o + 1) * n + o + 2] = 1;
        vals[(o + 2) * n + o + 2] = 4;
    }
    var a = try matFromDense(allocator, n, vals);
    defer a.deinit(allocator);
    var f1 = try factorize(allocator, &a, .{ .method = .multifrontal, .scale = false, .threads = 1, .supernode_min = 1 });
    defer f1.deinit(allocator);
    var f4 = try factorize(allocator, &a, .{ .method = .multifrontal, .scale = false, .threads = 4, .supernode_min = 1 });
    defer f4.deinit(allocator);
    try std.testing.expect(permEqual(f1.lu.p, f4.lu.p));
    try std.testing.expect(f1.lu.L.nnz() == f4.lu.L.nnz());
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(f1.lu.L.rowval), std.mem.sliceAsBytes(f4.lu.L.rowval));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(f1.lu.L.nzval), std.mem.sliceAsBytes(f4.lu.L.nzval));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(f1.lu.U.rowval), std.mem.sliceAsBytes(f4.lu.U.rowval));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(f1.lu.U.nzval), std.mem.sliceAsBytes(f4.lu.U.nzval));

    var s1 = try factorize(allocator, &a, .{ .method = .supernodal, .scale = false, .threads = 1, .supernode_min = 1 });
    defer s1.deinit(allocator);
    var s4 = try factorize(allocator, &a, .{ .method = .supernodal, .scale = false, .threads = 4, .supernode_min = 1 });
    defer s4.deinit(allocator);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(s1.lu.L.nzval), std.mem.sliceAsBytes(s4.lu.L.nzval));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(s1.lu.U.nzval), std.mem.sliceAsBytes(s4.lu.U.nzval));

    // KLU with tiny blocks stays on the serial fast path and must match the
    // explicit single-thread path bitwise.
    var k1 = try factorize(allocator, &a, .{ .method = .klu, .scale = false, .threads = 1 });
    defer k1.deinit(allocator);
    var k4 = try factorize(allocator, &a, .{ .method = .klu, .scale = false, .threads = 4 });
    defer k4.deinit(allocator);
    try std.testing.expectEqual(k1.klu.blocks.len, k4.klu.blocks.len);
    for (k1.klu.blocks, k4.klu.blocks) |b1, b4| {
        try std.testing.expectEqual(b1.n, b4.n);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(b1.L.rowval), std.mem.sliceAsBytes(b4.L.rowval));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(b1.L.nzval), std.mem.sliceAsBytes(b4.L.nzval));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(b1.U.rowval), std.mem.sliceAsBytes(b4.U.rowval));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(b1.U.nzval), std.mem.sliceAsBytes(b4.U.nzval));
        try std.testing.expectEqualSlices(Idx, b1.p, b4.p);
        try std.testing.expectEqualSlices(Idx, b1.ip, b4.ip);
    }
}

test "partitionSubtrees uses root ordinals and leaves no empty worker" {
    const allocator = std.testing.allocator;
    // Roots are supernodes 0 and 4 (both even), previously mapped to the same
    // worker (`root % nt`), leaving worker 1 empty.
    const ns = 5;
    const sub_parent = [_]usize{ ns, 2, 3, 4, ns };
    const lists = try partitionSubtrees(allocator, &sub_parent, ns, 2);
    defer {
        for (lists) |lst| allocator.free(lst);
        allocator.free(lists);
    }
    try std.testing.expectEqual(@as(usize, 2), lists.len);
    try std.testing.expect(lists[0].len > 0);
    try std.testing.expect(lists[1].len > 0);
    try std.testing.expect(lists[0].len + lists[1].len == ns);
    // Deterministic postorder within each list.
    for (lists) |lst| {
        var i: usize = 1;
        while (i < lst.len) : (i += 1) try std.testing.expect(lst[i - 1] < lst[i]);
    }
}

test "multifrontal/supernodal multi-root parallel path matches serial" {
    const allocator = std.testing.allocator;
    const bs = 160;
    const nb = 4;
    const n = bs * nb;
    const vals = try allocator.alloc(Real, n * n);
    defer allocator.free(vals);
    @memset(vals, 0);
    var bb: usize = 0;
    while (bb < nb) : (bb += 1) {
        const o = bb * bs;
        var r: usize = 0;
        while (r < bs) : (r += 1) {
            var c: usize = 0;
            while (c < bs) : (c += 1) {
                const v = @as(Real, @floatFromInt((r * 7 + c * 13 + bb * 5) % 11)) * 0.01 - 0.05;
                vals[(o + r) * n + (o + c)] = if (r == c) 8.0 else v;
            }
        }
    }
    var a = try matFromDense(allocator, n, vals);
    defer a.deinit(allocator);
    inline for (.{ .{ .method = .multifrontal, .pivot = .full }, .{ .method = .supernodal, .pivot = .within } }) |cfg| {
        var f1 = try factorize(allocator, &a, .{
            .method = cfg.method,
            .pivot = cfg.pivot,
            .ordering = .natural,
            .scale = false,
            .supernode_min = 16,
            .threads = 1,
        });
        defer f1.deinit(allocator);
        var f4 = try factorize(allocator, &a, .{
            .method = cfg.method,
            .pivot = cfg.pivot,
            .ordering = .natural,
            .scale = false,
            .supernode_min = 16,
            .threads = 4,
        });
        defer f4.deinit(allocator);
        try std.testing.expectEqualSlices(Idx, f1.lu.p, f4.lu.p);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(f1.lu.L.rowval), std.mem.sliceAsBytes(f4.lu.L.rowval));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(f1.lu.L.nzval), std.mem.sliceAsBytes(f4.lu.L.nzval));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(f1.lu.U.rowval), std.mem.sliceAsBytes(f4.lu.U.rowval));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(f1.lu.U.nzval), std.mem.sliceAsBytes(f4.lu.U.nzval));
        try expectResidual(allocator, &a, &f4, resTol(1e-10));
    }
}

test "KLU: parallel block path matches serial and solves" {
    const allocator = std.testing.allocator;
    const bs = 48;
    const nb = 4;
    const n = bs * nb;
    const vals = try allocator.alloc(Real, n * n);
    defer allocator.free(vals);
    @memset(vals, 0);
    var bb: usize = 0;
    while (bb < nb) : (bb += 1) {
        const o = bb * bs;
        var r: usize = 0;
        while (r < bs) : (r += 1) {
            var c: usize = 0;
            while (c < bs) : (c += 1) {
                const v = @as(Real, @floatFromInt((r * 7 + c * 13 + bb * 3) % 11)) * 0.01 - 0.05;
                vals[(o + r) * n + (o + c)] = if (r == c) 8.0 else v;
            }
        }
    }
    var a = try matFromDense(allocator, n, vals);
    defer a.deinit(allocator);
    var k1 = try factorize(allocator, &a, .{ .method = .klu, .scale = false, .threads = 1 });
    defer k1.deinit(allocator);
    var k4 = try factorize(allocator, &a, .{ .method = .klu, .scale = false, .threads = 4 });
    defer k4.deinit(allocator);
    try std.testing.expectEqual(k1.klu.blocks.len, k4.klu.blocks.len);
    for (k1.klu.blocks, k4.klu.blocks) |b1, b4| {
        try std.testing.expectEqual(b1.n, b4.n);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(b1.L.rowval), std.mem.sliceAsBytes(b4.L.rowval));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(b1.L.nzval), std.mem.sliceAsBytes(b4.L.nzval));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(b1.U.rowval), std.mem.sliceAsBytes(b4.U.rowval));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(b1.U.nzval), std.mem.sliceAsBytes(b4.U.nzval));
        try std.testing.expectEqualSlices(Idx, b1.p, b4.p);
    }
    try expectResidual(allocator, &a, &k4, resTol(1e-10));
}

test "scaling path and AMD ordering" {
    const allocator = std.testing.allocator;
    var a = try matFromDense(allocator, 6, &[_]Real{
        4, 1, 0, 0, 2, 0,
        2, 4, 1, 0, 0, 1,
        0, 2, 4, 1, 0, 0,
        0, 0, 2, 4, 1, 0,
        1, 0, 0, 2, 4, 1,
        0, 1, 0, 0, 2, 4,
    });
    defer a.deinit(allocator);
    var f = try factorize(allocator, &a, .{ .method = .multifrontal, .ordering = .amd, .scale = true });
    defer f.deinit(allocator);
    const xt = try splitmixX(allocator, 6);
    defer allocator.free(xt);
    const r = try solveResidual(allocator, &a, &f, xt);
    try std.testing.expect(r <= resTol(1e-12));
}

test "SIMD evidence: denseGemmSub matches a scalar reference" {
    // F is 4x3 column-major (ldf = 4); update rows {0,1,2,3} x cols {0,1,2}
    // with Ld (4x2, ldd=4) and Ud (2x3, ldu=2): the 4-wide vector loop fires.
    const ldf = 4;
    const wd = 2;
    const ncc = 3;
    var f = [_]Real{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    var ref = f;
    const ridx = [_]Idx{ 0, 1, 2, 3 };
    const cidx = [_]Idx{ 0, 1, 2 };
    const ld = [_]Real{ 1, 0.5, -1, 2, 0.25, 1, 0.75, -0.5 };
    const ud = [_]Real{ 0.5, 1, -1, 2, 1.5, -0.5 };
    var g = [_]Real{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    denseGemmSub(&g, &f, ldf, &ridx, &cidx, &ld, 4, wd, &ud, wd);
    // scalar reference: dense G accumulation (one FMA per entry) then subtract
    var gref = [_]Real{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    for (0..ncc) |j| {
        for (0..wd) |k| {
            const u = ud[k + j * wd];
            for (0..ridx.len) |i| {
                gref[i + j * ridx.len] = @mulAdd(Real, ld[i + k * 4], u, gref[i + j * ridx.len]);
            }
        }
    }
    for (0..ncc) |j| {
        for (0..ridx.len) |i| {
            ref[ix(ridx[i]) + ix(cidx[j]) * ldf] -= gref[i + j * ridx.len];
        }
    }
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&f), std.mem.sliceAsBytes(&ref));
    std.debug.print("SIMD_EVIDENCE kernels=tallLu-rank1-update,denseGemmSub width=4 fma=1\n", .{});
}

test "LU ordering: natural for banded, AMD path runs" {
    const allocator = std.testing.allocator;
    var a = try matFromDense(allocator, 4, &[_]Real{
        4, 1, 0, 0,
        2, 4, 1, 0,
        0, 2, 4, 1,
        0, 0, 2, 4,
    });
    defer a.deinit(allocator);
    const p = try luOrder(allocator, &a);
    defer allocator.free(p);
    try std.testing.expectEqualSlices(Idx, &[_]Idx{ 0, 1, 2, 3, 4 }, p);
}

test "KLU: scaling path solve residual" {
    const allocator = std.testing.allocator;
    const I = [_]Idx{ 1, 2, 1, 2, 3, 3, 4, 5, 5, 6, 7, 6, 7 };
    const J = [_]Idx{ 1, 1, 2, 2, 3, 4, 4, 5, 6, 5, 6, 7, 7 };
    const V = [_]Real{ 4, 2, 1, 3, 1.5, 1, 5, 1, 2, 2, 1, 3, 4 };
    var a = try matFromCoo(allocator, 7, &I, &J, &V);
    defer a.deinit(allocator);
    var f = try factorize(allocator, &a, .{ .method = .klu, .scale = true });
    defer f.deinit(allocator);
    try expectResidual(allocator, &a, &f, resTol(1e-12));
}

test "KLU: per-block AMD ordering and solve" {
    const allocator = std.testing.allocator;
    // a 4x4 convection-diffusion block (AMD reduces its natural fill) plus a
    // 2x2 dense block and two couplings; row-diagonally dominant.
    const N = 12;
    const nb = N * N;
    const n = nb + 2;
    var ib: Grow(Idx) = try Grow(Idx).init(allocator, 256);
    defer ib.deinit();
    var jb: Grow(Idx) = try Grow(Idx).init(allocator, 256);
    defer jb.deinit();
    var vb: Grow(Real) = try Grow(Real).init(allocator, 256);
    defer vb.deinit();
    const rowsum = try allocator.alloc(Real, n);
    defer allocator.free(rowsum);
    @memset(rowsum, 0);
    var y: usize = 0;
    while (y < N) : (y += 1) {
        var x: usize = 0;
        while (x < N) : (x += 1) {
            const j = y * N + x + 1;
            if (x > 0) {
                try ib.append(@intCast(j));
                try jb.append(@intCast(j - 1));
                try vb.append(-1.3);
                rowsum[j - 1] += 1.3;
            }
            if (x + 1 < N) {
                try ib.append(@intCast(j));
                try jb.append(@intCast(j + 1));
                try vb.append(-0.7);
                rowsum[j - 1] += 0.7;
            }
            if (y > 0) {
                try ib.append(@intCast(j));
                try jb.append(@intCast(j - N));
                try vb.append(-0.9);
                rowsum[j - 1] += 0.9;
            }
            if (y + 1 < N) {
                try ib.append(@intCast(j));
                try jb.append(@intCast(j + N));
                try vb.append(-1.1);
                rowsum[j - 1] += 1.1;
            }
        }
    }
    const offd = [_]struct { r: usize, c: usize, v: Real }{
        .{ .r = nb + 2, .c = nb + 1, .v = -0.5 },
        .{ .r = nb + 1, .c = nb + 2, .v = 0.25 },
        .{ .r = 2, .c = nb + 1, .v = 0.3 },
        .{ .r = 3, .c = nb + 2, .v = -0.4 },
    };
    for (offd) |e| {
        try ib.append(@intCast(e.r));
        try jb.append(@intCast(e.c));
        try vb.append(e.v);
        rowsum[e.r - 1] += @abs(e.v);
    }
    var i: usize = 1;
    while (i <= n) : (i += 1) {
        try ib.append(@intCast(i));
        try jb.append(@intCast(i));
        try vb.append(rowsum[i - 1] + 1.0 + 0.1 * @as(Real, @floatFromInt(i)));
    }
    var a = try matFromCoo(allocator, n, ib.items[0..ib.len], jb.items[0..jb.len], vb.items[0..vb.len]);
    defer a.deinit(allocator);

    // the sparse block must actually choose AMD
    var bk = try blockSubmatrix(allocator, &a, 0, nb);
    defer bk.deinit(allocator);
    const ord = try luOrder(allocator, &bk);
    defer allocator.free(ord);
    var is_ident = true;
    var j: usize = 1;
    while (j <= nb) : (j += 1) {
        if (ord[j] != j) is_ident = false;
    }
    try std.testing.expect(!is_ident);

    var f = try factorize(allocator, &a, .{ .method = .klu, .scale = false });
    defer f.deinit(allocator);
    try expectResidual(allocator, &a, &f, resTol(1e-10));
    try std.testing.expect(f.klu.blocks.len >= 2);
}

test "1x1 matrix factors and solves with every method" {
    const allocator = std.testing.allocator;
    var a = try matFromDense(allocator, 1, &[_]Real{0.25});
    defer a.deinit(allocator);
    inline for (.{ .multifrontal, .supernodal, .klu }) |method| {
        var f = try factorize(allocator, &a, .{ .method = method, .scale = true });
        defer f.deinit(allocator);
        try expectResidual(allocator, &a, &f, resTol(1e-12));
    }
}

// ---------------------------------------------------------------------------
// Intra-front threading tests
// ---------------------------------------------------------------------------

fn expectSameBytes(got: []const u8, want: []const u8) !void {
    try std.testing.expectEqualSlices(u8, want, got);
}

test "tallLu: threaded trailing updates are bitwise identical to serial" {
    const allocator = std.testing.allocator;
    const nr = 256;
    const nc = 224;
    const ldf = nr;
    const f = try allocator.alloc(Real, nr * nc);
    defer allocator.free(f);
    var state: u64 = 0x9E3779B97F4A7C15;
    for (0..nc) |j| {
        for (0..nr) |i| {
            state = state *% 6364136223846793005 +% 1442695040888963407;
            const rnd = @as(Real, @floatFromInt(state >> 11)) / 9007199254740992.0 - 0.5;
            f[i + j * ldf] = rnd + (if (i == j) @as(Real, 6.0) else 0.0);
        }
    }
    const f1 = try allocator.dupe(Real, f);
    defer allocator.free(f1);
    const f4 = try allocator.dupe(Real, f);
    defer allocator.free(f4);
    var rows1: [nc]Idx = undefined;
    var rows4: [nc]Idx = undefined;
    for (0..nc) |j| {
        rows1[j] = @intCast(j + 1);
        rows4[j] = @intCast(j + 1);
    }

    try tallLu(true, f1, ldf, nr, nc, &rows1, nc, true);
    var stats = dense_core.SpawnStats{};
    try tallLuThreaded(true, f4, ldf, nr, nc, &rows4, nc, true, .{
        .threads = 4,
        .min_elems = 1,
        .min_side = 1,
        .stats = &stats,
    });
    try std.testing.expect(stats.spawned_threads > 0);
    try expectSameBytes(std.mem.sliceAsBytes(f4), std.mem.sliceAsBytes(f1));
    try std.testing.expectEqualSlices(Idx, &rows1, &rows4);

    // Dimension gate: the default `min_parallel_side` is above this front's
    // larger side, so even with the element gate disabled nothing spawns.
    const f7 = try allocator.dupe(Real, f);
    defer allocator.free(f7);
    var rows7: [nc]Idx = undefined;
    for (0..nc) |j| rows7[j] = @intCast(j + 1);
    stats = .{};
    try tallLuThreaded(true, f7, ldf, nr, nc, &rows7, nc, true, .{
        .threads = 4,
        .min_elems = 1,
        .stats = &stats,
    });
    try std.testing.expectEqual(@as(u64, 0), stats.spawned_threads);
    try expectSameBytes(std.mem.sliceAsBytes(f7), std.mem.sliceAsBytes(f1));

    // Gate: below the threshold nothing spawns and the bytes still match.
    const f5 = try allocator.dupe(Real, f);
    defer allocator.free(f5);
    var rows5: [nc]Idx = undefined;
    for (0..nc) |j| rows5[j] = @intCast(j + 1);
    stats = .{};
    try tallLuThreaded(true, f5, ldf, nr, nc, &rows5, nc, true, .{
        .threads = 4,
        .min_elems = std.math.maxInt(usize),
        .min_side = 1,
        .stats = &stats,
    });
    try std.testing.expectEqual(@as(u64, 0), stats.spawned_threads);
    try expectSameBytes(std.mem.sliceAsBytes(f5), std.mem.sliceAsBytes(f1));

    // `threads = 1` never spawns.
    const f6 = try allocator.dupe(Real, f);
    defer allocator.free(f6);
    var rows6: [nc]Idx = undefined;
    for (0..nc) |j| rows6[j] = @intCast(j + 1);
    stats = .{};
    try tallLuThreaded(true, f6, ldf, nr, nc, &rows6, nc, true, .{ .threads = 1, .min_elems = 1, .stats = &stats });
    try std.testing.expectEqual(@as(u64, 0), stats.spawned_threads);
    try expectSameBytes(std.mem.sliceAsBytes(f6), std.mem.sliceAsBytes(f1));
}

test "denseGemmSub: threaded gather is bitwise identical to serial" {
    const allocator = std.testing.allocator;
    const nr = 192;
    const nc = 160;
    const wd = 64;
    const ldf = nr;
    const ridx = try allocator.alloc(Idx, nr);
    defer allocator.free(ridx);
    const cidx = try allocator.alloc(Idx, nc);
    defer allocator.free(cidx);
    for (ridx, 0..) |*r, i| r.* = @intCast(i);
    for (cidx, 0..) |*c, j| c.* = @intCast(j);
    const ld = try allocator.alloc(Real, nr * wd);
    defer allocator.free(ld);
    const ud = try allocator.alloc(Real, wd * nc);
    defer allocator.free(ud);
    var state: u64 = 0xD1B54A32D192ED03;
    for (ld) |*x| {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        x.* = @as(Real, @floatFromInt(state >> 11)) / 9007199254740992.0 - 0.5;
    }
    for (ud) |*x| {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        x.* = @as(Real, @floatFromInt(state >> 11)) / 9007199254740992.0 - 0.5;
    }
    const f0 = try allocator.alloc(Real, nr * ldf);
    defer allocator.free(f0);
    for (f0, 0..) |*x, i| x.* = @as(Real, @floatFromInt(i % 13)) * 0.25;
    const g1 = try allocator.alloc(Real, nr * nc);
    defer allocator.free(g1);
    const g4 = try allocator.alloc(Real, nr * nc);
    defer allocator.free(g4);
    const f1 = try allocator.dupe(Real, f0);
    defer allocator.free(f1);
    const f4 = try allocator.dupe(Real, f0);
    defer allocator.free(f4);

    denseGemmSub(g1, f1, ldf, ridx, cidx, ld, nr, wd, ud, wd);
    var stats = dense_core.SpawnStats{};
    denseGemmSubThreaded(g4, f4, ldf, ridx, cidx, ld, nr, wd, ud, wd, .{
        .threads = 4,
        .min_elems = 1,
        .min_side = 1,
        .stats = &stats,
    });
    try std.testing.expect(stats.spawned_threads > 0);
    try expectSameBytes(std.mem.sliceAsBytes(g4), std.mem.sliceAsBytes(g1));
    try expectSameBytes(std.mem.sliceAsBytes(f4), std.mem.sliceAsBytes(f1));

    // Dimension gate: default `min_parallel_side` keeps this small front
    // serial even with the element gate disabled.
    const g6 = try allocator.alloc(Real, nr * nc);
    defer allocator.free(g6);
    const f6 = try allocator.dupe(Real, f0);
    defer allocator.free(f6);
    stats = .{};
    denseGemmSubThreaded(g6, f6, ldf, ridx, cidx, ld, nr, wd, ud, wd, .{
        .threads = 4,
        .min_elems = 1,
        .stats = &stats,
    });
    try std.testing.expectEqual(@as(u64, 0), stats.spawned_threads);
    try expectSameBytes(std.mem.sliceAsBytes(g6), std.mem.sliceAsBytes(g1));
    try expectSameBytes(std.mem.sliceAsBytes(f6), std.mem.sliceAsBytes(f1));

    // Gate: below the threshold no spawns, same bytes.
    const g5 = try allocator.alloc(Real, nr * nc);
    defer allocator.free(g5);
    const f5 = try allocator.dupe(Real, f0);
    defer allocator.free(f5);
    stats = .{};
    denseGemmSubThreaded(g5, f5, ldf, ridx, cidx, ld, nr, wd, ud, wd, .{
        .threads = 4,
        .min_elems = std.math.maxInt(usize),
        .min_side = 1,
        .stats = &stats,
    });
    try std.testing.expectEqual(@as(u64, 0), stats.spawned_threads);
    try expectSameBytes(std.mem.sliceAsBytes(g5), std.mem.sliceAsBytes(g1));
    try expectSameBytes(std.mem.sliceAsBytes(f5), std.mem.sliceAsBytes(f1));
}

test "threading: single-subtree intra-front factors are bitwise identical" {
    // A dense matrix has a chain etree: exactly one top-level subtree, so the
    // outer subtree partition has a single worker and the intra-front kernels
    // own the thread budget. `supernode_min = 8` gives many supernodes.
    const allocator = std.testing.allocator;
    const n = 96;
    const rowmaj = try allocator.alloc(Real, n * n);
    defer allocator.free(rowmaj);
    var state: u64 = 0xABCDEF0123456789;
    for (0..n) |r| {
        for (0..n) |c| {
            state = state *% 6364136223846793005 +% 1442695040888963407;
            rowmaj[r * n + c] = @as(Real, @floatFromInt(state >> 11)) / 9007199254740992.0 - 0.5;
        }
        rowmaj[r * n + r] += 4.0;
    }
    var a = try matFromDense(allocator, n, rowmaj);
    defer a.deinit(allocator);

    inline for (.{ .multifrontal, .supernodal }) |method| {
        var f1 = try factorize(allocator, &a, .{
            .method = method,
            .ordering = .natural,
            .scale = false,
            .supernode_min = 8,
            .threads = 1,
        });
        defer f1.deinit(allocator);
        var f4 = try factorize(allocator, &a, .{
            .method = method,
            .ordering = .natural,
            .scale = false,
            .supernode_min = 8,
            .threads = 4,
            .min_elems = 1,
            .min_side = 1,
        });
        defer f4.deinit(allocator);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(f1.lu.L.nzval), std.mem.sliceAsBytes(f4.lu.L.nzval));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(f1.lu.U.nzval), std.mem.sliceAsBytes(f4.lu.U.nzval));
        try std.testing.expectEqualSlices(Idx, f1.lu.L.rowval, f4.lu.L.rowval);
        try std.testing.expectEqualSlices(Idx, f1.lu.U.rowval, f4.lu.U.rowval);
        try std.testing.expectEqualSlices(Idx, f1.lu.p, f4.lu.p);
        // Numeric sanity: the threaded factor still solves A x = b.
        try expectResidual(allocator, &a, &f4, resTol(1e-10));
    }
}

test "blocked tall LU: panel bitwise, trailing tolerance, pivots exact" {
    const allocator = std.testing.allocator;
    const nr = 24;
    const nc = 20;
    const npiv = 16;
    const nb = 4;
    const a = try allocator.alloc(Real, nr * nc);
    defer allocator.free(a);
    const ref = try allocator.alloc(Real, nr * nc);
    defer allocator.free(ref);
    const rows_b = try allocator.alloc(Idx, nr);
    defer allocator.free(rows_b);
    const rows_r = try allocator.alloc(Idx, nr);
    defer allocator.free(rows_r);

    var state: u64 = 0x1234567890ABCDEF;
    for (0..nc) |j| {
        for (0..nr) |i| {
            state = state *% 6364136223846793005 +% 1442695040888963407;
            a[i + j * nr] = @as(Real, @floatFromInt(state >> 11)) / 9007199254740992.0 - 0.5;
        }
        a[j + j * nr] += 8.0;
    }
    // Force a few interchanges (entries above the diagonal larger than the
    // running diagonal) to exercise the swap path.
    a[19 + 0 * nr] += 12.0;
    a[3 + 2 * nr] += 9.0;
    a[10 + 5 * nr] += 11.0;

    inline for (.{ true, false }) |full| {
        @memcpy(ref, a);
        for (rows_b, 0..) |*p, i| p.* = @intCast(i);
        @memcpy(rows_r, rows_b);
        try tallLu(true, ref, nr, nr, nc, rows_r, npiv, full);
        var ws = try BlockedLuWorkspace.init(allocator, nb, 1);
        defer ws.deinit();
        try tallLuBlocked(true, a, nr, nr, nc, rows_b, npiv, full, &ws, .{ .threads = 1, .min_elems = 1, .min_side = 1 });
        try std.testing.expectEqualSlices(Idx, rows_r, rows_b);
        // Leading panel columns are produced by the identical pivoting /
        // rank-1 sequence: bitwise equality.
        for (0..nb) |j| {
            try std.testing.expectEqualSlices(Real, ref[j * nr .. (j + 1) * nr], a[j * nr .. (j + 1) * nr]);
        }
        // The rest is reassociated (trsm + gemm) but within roundoff.
        var maxd: Real = 0;
        var maxv: Real = 0;
        for (ref, a) |x, y| {
            maxd = @max(maxd, @abs(x - y));
            maxv = @max(maxv, @abs(x));
        }
        try std.testing.expect(maxd <= resTol(1e-12) * @max(maxv, 1));
    }
}

test "blocked LU integration: multifrontal/supernodal residuals with forced blocking" {
    const allocator = std.testing.allocator;
    const n = 40;
    const rowmaj = try allocator.alloc(Real, n * n);
    defer allocator.free(rowmaj);
    var state: u64 = 0x0BADCAFE12345678;
    for (0..n) |r| {
        for (0..n) |c| {
            state = state *% 6364136223846793005 +% 1442695040888963407;
            rowmaj[r * n + c] = @as(Real, @floatFromInt(state >> 11)) / 9007199254740992.0 - 0.5;
        }
        rowmaj[r * n + r] += 6.0;
    }
    var a = try matFromDense(allocator, n, rowmaj);
    defer a.deinit(allocator);
    inline for (.{ .multifrontal, .supernodal }) |method| {
        var f = try factorize(allocator, &a, .{
            .method = method,
            .ordering = .natural,
            .scale = false,
            .supernode_min = 8,
            .blocked = true,
            .blocked_nb = 8,
            .blocked_min_work = 1,
        });
        defer f.deinit(allocator);
        try expectResidual(allocator, &a, &f, resTol(1e-10));
    }
}
