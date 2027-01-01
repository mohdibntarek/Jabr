//! Structured sparse Householder QR: multifrontal, left-looking supernodal,
//! and rank-revealing (Businger–Golub) factorizations.
//!
//! Clean-room note: this file is implemented from the user's own Jabr
//! sources (`Jabr/Direct/qr/{householder,multifrontal,
//! supernodal,rank_revealing,qoperator}.jl`, all proprietary) and the
//! published literature:
//!   * George & Heath (1980); Liu (1990) — column elimination tree of AᴴA and
//!     the left-looking / multifrontal Householder methods; Davis, *Direct
//!     Methods for Sparse Linear Systems* (Ch. 5) and Davis (2011) for the
//!     multifrontal row permutation.
//!   * Golub & Van Loan, *Matrix Computations* §5.4.1 — Businger–Golub
//!     column-pivoted (rank-revealing) Householder QR.
//! No copyleft source was read or referenced.
//!
//! Storage mirrors the Julia implementation's `QrFactor`:
//!   * `V` — sparse Householder-vector factor, `V[k,k] = 1`, rows sorted.
//!   * `R` — sparse factor, thin `n×n` (or `m×n` when `full`).
//!   * `tau` — reflection scalars (`H_k = I - tau_k v_k v_kᵀ`).
//!   * `q`/`iq` — column permutation and its inverse; `iprow` — inverse row
//!     permutation (V lives in the `iprow`-permuted row space; identity for
//!     the supernodal and rank-revealing backends, non-trivial for the
//!     multifrontal backend). `pinv` is its inverse (`pinv[old] = new`).
//!   * `rtol`, `full`, `rank_revealing` — as in the Julia implementation's `QrFactor`.
//!
//! All in-memory indices are 1-based (index 0 is a dummy slot) exactly like
//! `src/symbolic.zig`. Serialized dumps written by `cli_qr_structured.zig`
//! are 0-based little-endian words.
//!
//! Type parameterization: stored values use the configured `types.Real`; every
//! stored index array (V/R CSC, `q`/`iq`/`pinv`/`iprow`, the symbolic
//! etree/postorder) uses the configured `types.Index`. The `cscFromTriplets`
//! builder accepts the raw external 0-based words as `u64` and converts them
//! (with a `types.fitsIndex` guard) into `Idx` storage. Algorithm-internal
//! scratch and loop counters stay `usize` and convert at the point of use.
//!
//! SIMD: the dense frontal/panel kernels (Householder rank-1 updates, dot
//! products over contiguous supports) use `@Vector(4, Real)` with scalar
//! tails; the sparse gather/scatter paths stay scalar. Threading: the
//! rank-revealing column updates and the supernodal intra-panel trailing
//! updates are chunked over fixed column ranges (deterministic: each column
//! owns its data, no reductions, results are bitwise identical to serial).

const std = @import("std");
const builtin = @import("builtin");
const symbolic = @import("symbolic.zig");
const types = @import("types.zig");
const blas3 = @import("blas3.zig");
const dense_core = @import("dense_core.zig");
const supernodal = @import("supernodal.zig");
const host_blas = @import("host_blas.zig");
const spin_pool = @import("spin_pool.zig");

/// Process-warm arena for returned structured-QR factor arrays on the
/// C-allocator path. A live factor owns its arena until `Factor.deinit`;
/// non-C allocators bypass the pool and free each slice individually.
var g_qr_struct_factor_pool: supernodal.ArenaPool = .{};

/// The arena pool that owns structured-QR factor arenas (exposed so the C ABI
/// adapter can adopt a structured factor's arena and return it to this pool).
pub fn factorArenaPool() *supernodal.ArenaPool {
    return &g_qr_struct_factor_pool;
}

const FactorArena = struct {
    caller: std.mem.Allocator,
    arena: ?std.heap.ArenaAllocator = null,
    moved: bool = false,

    fn init(caller: std.mem.Allocator) FactorArena {
        if (!supernodal.RealPool.isCAllocator(caller)) return .{ .caller = caller };
        return .{ .caller = caller, .arena = g_qr_struct_factor_pool.acquire(caller, true) };
    }

    fn alloc(self: *FactorArena) std.mem.Allocator {
        if (self.arena) |*a| return a.allocator();
        return self.caller;
    }

    fn releaseOnError(self: *FactorArena) void {
        if (self.moved) return;
        if (self.arena) |*a| {
            g_qr_struct_factor_pool.release(a, true);
            self.arena = null;
        }
    }

    fn take(self: *FactorArena) ?std.heap.ArenaAllocator {
        self.moved = true;
        const a = self.arena;
        self.arena = null;
        return a;
    }
};

/// BLAS-3 core for the configured value type (compact-WY frontal updates).
const Blas = blas3.Blas3(Real);

/// Configured index width (`types.Index`) used by every stored index array
/// (V/R CSC, `q`/`iq`/`pinv`/`iprow`, etree and postorder), matching
/// `src/symbolic.zig`.
pub const Idx = types.Index;

/// Configured value type (`types.Real`) used by every stored value/scratch
/// array and by the rank-revealing tolerance.
pub const Real = types.Real;

/// A configured `Idx` value as a slice position (all stored indices are
/// positive; the configured `Idx` is signed while Zig slice positions are
/// `usize`).
inline fn ix(j: Idx) usize {
    return @intCast(j);
}

pub const max_threads: usize = 64;

/// Work gate (multiply-adds) for the frontal Householder trailing update.
pub const min_front_elems: usize = 1 << 13;
/// Work gate (reflector applications) for the matrix `applyQ`.
pub const min_applyq_elems: usize = 1 << 13;

pub const Error = error{
    DimensionMismatch,
    BadMatrix,
    SizeOverflow,
};

// ---------------------------------------------------------------------------
// CSC storage (same layout as `matrices.Mat`: 1-based pointers/rows)
// ---------------------------------------------------------------------------

/// Sparse CSC matrix. `colptr` has length `n+1` and holds 1-based pointers:
/// `colptr[0] == 1` and column `j` (1-based) spans the 0-based positions
/// `colptr[j-1]-1 .. colptr[j]-1` of `rowval`/`nzval`. Rows are 1-based and
/// ascending inside every column.
pub const Csc = struct {
    m: usize,
    n: usize,
    colptr: []Idx,
    rowval: []Idx,
    nzval: []Real,

    pub fn deinit(self: *Csc, allocator: std.mem.Allocator) void {
        allocator.free(self.colptr);
        allocator.free(self.rowval);
        allocator.free(self.nzval);
        self.* = undefined;
    }

    pub fn nnz(self: *const Csc) usize {
        return self.rowval.len;
    }

    pub fn colStart(self: *const Csc, j: usize) usize {
        return @intCast(self.colptr[j - 1] - 1);
    }

    pub fn colEnd(self: *const Csc, j: usize) usize {
        return @intCast(self.colptr[j] - 1);
    }

    pub fn colRows(self: *const Csc, j: usize) []const Idx {
        return self.rowval[self.colStart(j)..self.colEnd(j)];
    }

    pub fn colVals(self: *const Csc, j: usize) []const Real {
        return self.nzval[self.colStart(j)..self.colEnd(j)];
    }
};

fn validateCsc(mat: *const Csc) !void {
    if (mat.m < mat.n) return error.DimensionMismatch;
    if (mat.n == 0) return;
    if (mat.colptr.len != mat.n + 1) return error.BadMatrix;
    if (mat.rowval.len != mat.nzval.len) return error.BadMatrix;
    if (mat.colptr[0] != 1) return error.BadMatrix;
    var j: usize = 0;
    while (j < mat.n) : (j += 1) {
        if (mat.colptr[j] > mat.colptr[j + 1]) return error.BadMatrix;
    }
    const nnz: Idx = @intCast(mat.rowval.len);
    if (mat.colptr[mat.n] != nnz + 1) return error.BadMatrix;
    for (mat.rowval) |r| {
        if (r == 0 or r > mat.m) return error.BadMatrix;
    }
}

/// Reusable per-thread arena for structured QR transient fronts / scratch.
/// Mirrors Julia's task-local Bumper scratch retained across calls (resetting
/// with `.retain_capacity` keeps the pre-heated chunk and avoids re-faulting
/// every front page for each factorization).
threadlocal var qr_structured_arena_state: ?std.heap.ArenaAllocator = null;

fn qrStructuredArena() std.mem.Allocator {
    if (qr_structured_arena_state == null) {
        qr_structured_arena_state = std.heap.ArenaAllocator.init(@import("alloc.zig").smp);
    }
    const a = &qr_structured_arena_state.?;
    _ = a.reset(.retain_capacity);
    return a.allocator();
}

/// Separate retained arena for the symbolic phase (`qrSymbolic`/`etreeAta`),
/// so the numeric backend's `qrStructuredArena` reset cannot invalidate the
/// tree/count arrays it reuses throughout the factorization.
threadlocal var qr_symbolic_arena_state: ?std.heap.ArenaAllocator = null;

fn qrSymbolicArena() std.mem.Allocator {
    if (qr_symbolic_arena_state == null) {
        qr_symbolic_arena_state = std.heap.ArenaAllocator.init(@import("alloc.zig").smp);
    }
    const a = &qr_symbolic_arena_state.?;
    _ = a.reset(.retain_capacity);
    return a.allocator();
}

// ---------------------------------------------------------------------------
// Assembly helpers
// ---------------------------------------------------------------------------

const CooEntry = struct { r: Idx, v: Real };

fn cooLessR(_: void, a: CooEntry, b: CooEntry) bool {
    return a.r < b.r;
}

/// Build a `Csc` from 1-based COO triplets: counting sort by column, rows
/// sorted and duplicate rows summed, exact zeros dropped — the same semantics
/// as the Julia implementation's `_csc_from_coo`.
fn cscFromCoo1(
    allocator: std.mem.Allocator,
    m: usize,
    n: usize,
    rows: []const Idx,
    cols: []const Idx,
    vals: []const Real,
) !Csc {
    if (rows.len != cols.len or rows.len != vals.len) return error.BadMatrix;
    const k = rows.len;

    const cnt = try allocator.alloc(usize, n + 2);
    defer allocator.free(cnt);
    @memset(cnt, 0);
    for (cols) |j| {
        if (j == 0 or j > n) return error.BadMatrix;
        cnt[@intCast(j)] += 1;
    }
    const off = try allocator.alloc(usize, n + 2);
    defer allocator.free(off);
    var acc: usize = 0;
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        off[j] = acc;
        acc += cnt[j];
    }
    off[n + 1] = acc;

    const fill = try allocator.alloc(usize, n + 2);
    defer allocator.free(fill);
    @memcpy(fill[0 .. n + 2], off[0 .. n + 2]);

    const entries = try allocator.alloc(CooEntry, k);
    defer allocator.free(entries);
    for (rows, 0..) |r, t| {
        if (r == 0 or r > m) return error.BadMatrix;
        const p = fill[@intCast(cols[t])];
        entries[p] = .{ .r = r, .v = vals[t] };
        fill[@intCast(cols[t])] += 1;
    }

    var outrow = std.ArrayListUnmanaged(Idx).empty;
    defer outrow.deinit(allocator);
    var outval = std.ArrayListUnmanaged(Real).empty;
    defer outval.deinit(allocator);
    try outrow.ensureTotalCapacity(allocator, k);
    try outval.ensureTotalCapacity(allocator, k);

    const colptr = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(colptr);
    colptr[0] = 1;
    j = 1;
    while (j <= n) : (j += 1) {
        const s = off[j];
        const e = off[j] + cnt[j];
        std.mem.sort(CooEntry, entries[s..e], {}, cooLessR);
        var p = s;
        while (p < e) {
            const r = entries[p].r;
            var v = entries[p].v;
            p += 1;
            while (p < e and entries[p].r == r) : (p += 1) v += entries[p].v;
            if (v != 0) {
                outrow.appendAssumeCapacity(r);
                outval.appendAssumeCapacity(v);
            }
        }
        if (!types.fitsIndex(Idx, outrow.items.len + 1)) return error.SizeOverflow;
        colptr[j] = @intCast(outrow.items.len + 1);
    }

    const rv = try outrow.toOwnedSlice(allocator);
    errdefer allocator.free(rv);
    const nv = try outval.toOwnedSlice(allocator);
    errdefer allocator.free(nv);
    return .{ .m = m, .n = n, .colptr = colptr, .rowval = rv, .nzval = nv };
}

/// Build a `Csc` from unique, nonzero COO triplets (factor outputs): counting
/// sort by column then adaptive per-column sort, matching Julia
/// `_csc_from_coo_nodup`.
fn cscFromCooNodup(
    allocator: std.mem.Allocator,
    m: usize,
    n: usize,
    rows: []const Idx,
    cols: []const Idx,
    vals: []const Real,
) !Csc {
    if (rows.len != cols.len or rows.len != vals.len) return error.BadMatrix;
    const k = rows.len;
    const colptr = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(colptr);
    @memset(colptr, 0);
    for (cols) |j| {
        if (j == 0 or j > n) return error.BadMatrix;
        colptr[@intCast(j)] += 1;
    }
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
    for (rows, 0..) |r, t| {
        if (r == 0 or r > m) return error.BadMatrix;
        const jj: usize = @intCast(cols[t]);
        const pos: usize = @intCast(colptr[jj]);
        rowval[pos - 1] = r;
        nzval[pos - 1] = vals[t];
        colptr[jj] += 1;
    }
    colptr[0] = 1;
    // Adaptive per-column insertion sort for short columns, insertion-with-
    // budget then counting / comparison sort for long columns (Julia
    // `_sort_column!`).
    var max_len: usize = 0;
    j = 1;
    while (j <= n) : (j += 1) {
        const c0: usize = @intCast(colptr[j - 1] - 1);
        const c1: usize = @intCast(colptr[j] - 1);
        if (c1 - c0 > max_len) max_len = c1 - c0;
    }
    if (max_len > 64) {
        const entries = try allocator.alloc(RowValPair, max_len);
        defer allocator.free(entries);
        const counts = try allocator.alloc(usize, m + 1);
        defer allocator.free(counts);
        j = 1;
        while (j <= n) : (j += 1) {
            const start: usize = @intCast(colptr[j - 1] - 1);
            const len: usize = @intCast(colptr[j] - colptr[j - 1]);
            sortColumnAdaptive1(rowval, nzval, start, len, counts, entries);
        }
    } else {
        j = 1;
        while (j <= n) : (j += 1) {
            const start: usize = @intCast(colptr[j - 1] - 1);
            const len: usize = @intCast(colptr[j] - colptr[j - 1]);
            sortColumnAdaptive1(rowval, nzval, start, len, &.{}, &.{});
        }
    }
    return .{ .m = m, .n = n, .colptr = colptr, .rowval = rowval, .nzval = nzval };
}

const RowValPair = struct { r: Idx, v: Real };

fn sortColumnAdaptive1(
    rowval: []Idx,
    nzval: []Real,
    start: usize,
    len: usize,
    counts: []usize,
    buf: []RowValPair,
) void {
    if (len <= 1) return;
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
    var lo: usize = @intCast(rowval[start]);
    var hi = lo;
    for (1..len) |t| {
        const r: usize = @intCast(rowval[start + t]);
        if (r < lo) lo = r;
        if (r > hi) hi = r;
    }
    const span = hi - lo + 1;
    if (span <= 4 * len and counts.len >= span) {
        @memset(counts[0..span], 0);
        for (0..len) |t| counts[@as(usize, @intCast(rowval[start + t])) - lo] += 1;
        var acc: usize = 0;
        for (0..span) |t| {
            const c = counts[t];
            counts[t] = acc;
            acc += c;
        }
        for (0..len) |t| {
            const r = rowval[start + t];
            const pos = counts[@as(usize, @intCast(r)) - lo];
            buf[pos] = .{ .r = r, .v = nzval[start + t] };
            counts[@as(usize, @intCast(r)) - lo] = pos + 1;
        }
        for (0..len) |t| {
            rowval[start + t] = buf[t].r;
            nzval[start + t] = buf[t].v;
        }
        return;
    }
    for (0..len) |t| buf[t] = .{ .r = rowval[start + t], .v = nzval[start + t] };
    std.mem.sort(RowValPair, buf[0..len], {}, struct {
        fn less(_: void, a: RowValPair, b: RowValPair) bool {
            return a.r < b.r;
        }
    }.less);
    for (0..len) |t| {
        rowval[start + t] = buf[t].r;
        nzval[start + t] = buf[t].v;
    }
}

/// Public builder from raw 0-based triplets (the CLI/driver format): the input
/// `rows0`/`cols0` are the external zero-based words (always `u64`), converted
/// and bounds-checked into the configured `Idx` storage; `vals` uses the
/// configured `Real`.
pub fn cscFromTriplets(
    allocator: std.mem.Allocator,
    m: usize,
    n: usize,
    rows0: []const u64,
    cols0: []const u64,
    vals: []const Real,
) !Csc {
    if (rows0.len != cols0.len or rows0.len != vals.len) return error.BadMatrix;
    const rows = try allocator.alloc(Idx, rows0.len);
    defer allocator.free(rows);
    const cols = try allocator.alloc(Idx, cols0.len);
    defer allocator.free(cols);
    for (rows0, cols0, 0..) |r, c, t| {
        if (r + 1 > m or c + 1 > n) return error.BadMatrix;
        if (!types.fitsIndex(Idx, r + 1) or !types.fitsIndex(Idx, c + 1)) return error.SizeOverflow;
        rows[t] = @intCast(r + 1);
        cols[t] = @intCast(c + 1);
    }
    return cscFromCoo1(allocator, m, n, rows, cols, vals);
}

fn invertPermutation1(allocator: std.mem.Allocator, p: []const Idx, n: usize) ![]Idx {
    const ip = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(ip);
    @memset(ip, 0);
    var i: usize = 1;
    while (i <= n) : (i += 1) {
        const v = p[i];
        if (v < 1 or v > n or ip[ix(v)] != 0) return error.BadMatrix;
        ip[ix(v)] = @intCast(i);
    }
    return ip;
}

fn sortUnique(list: *std.ArrayListUnmanaged(Idx)) void {
    std.mem.sort(Idx, list.items, {}, std.sort.asc(Idx));
    if (list.items.len == 0) return;
    var w: usize = 1;
    var i: usize = 1;
    while (i < list.items.len) : (i += 1) {
        if (list.items[i] != list.items[w - 1]) {
            list.items[w] = list.items[i];
            w += 1;
        }
    }
    list.items = list.items[0..w];
}

// ---------------------------------------------------------------------------
// Symbolic QR analysis: column elimination tree of AᴴA + postorder
// ---------------------------------------------------------------------------
//
// Port of `etree_ata` and `postorder` from the user's own
// `Direct/qr/householder.jl` / `Direct/symbolic/elimination_tree.jl`
// (Liu 1990 path compression). `src/symbolic.zig` keeps its postorder
// private, so the same published algorithm is reproduced here for the
// column etree.

pub const SymbolicQr = struct {
    m: usize,
    n: usize,
    /// 1-based elimination-tree parent (len n+1, index 0 dummy; 0 = root).
    parent: []Idx,
    /// 1-based postordering (len n+1, index 0 dummy).
    post: []Idx,
    /// Structural R column counts (`qr_etree_counts`): 1-based, index 0 dummy.
    colcount: []Idx,
    /// Lower-Cholesky column counts of CᴴC (R row counts), 1-based.
    ccL: []Idx,
    /// Sum of `colcount` — upper bound on nnz(R), formula upper bound on nnz(V).
    fill_est: usize,

    pub fn deinit(self: *SymbolicQr, allocator: std.mem.Allocator) void {
        allocator.free(self.parent);
        allocator.free(self.post);
        allocator.free(self.colcount);
        allocator.free(self.ccL);
        self.* = undefined;
    }
};

/// `parent[k]` is the first off-diagonal nonzero of column k of the Cholesky
/// factor of AᴴA, computed from the pattern of A alone (Liu 1990).
fn etreeAta(allocator: std.mem.Allocator, mat: *const Csc) ![]Idx {
    const n = mat.n;
    const m = mat.m;

    const parent = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(parent);
    @memset(parent, 0);

    const ancestor = try allocator.alloc(Idx, n + 1);
    defer allocator.free(ancestor);
    @memset(ancestor, 0);

    const prev = try allocator.alloc(Idx, m + 1);
    defer allocator.free(prev);
    @memset(prev, 0);

    var k: usize = 1;
    while (k <= n) : (k += 1) {
        var p = mat.colStart(k);
        const e = mat.colEnd(k);
        while (p < e) : (p += 1) {
            const r: usize = @intCast(mat.rowval[p]);
            var i: usize = @intCast(prev[r]);
            while (i != 0 and i < k) {
                const inext: usize = @intCast(ancestor[i]);
                ancestor[i] = @intCast(k);
                if (inext == 0) parent[i] = @intCast(k);
                i = inext;
            }
            prev[r] = @intCast(k);
        }
    }
    return parent;
}

const Csr = struct {
    ptr: []usize,
    data: []Idx,
};

/// Children lists of an elimination tree, ascending child ids (mirrors
/// `etree_children`).
fn childrenCsr(allocator: std.mem.Allocator, parent: []const Idx, n: usize) !Csr {
    const ptr = try allocator.alloc(usize, n + 2);
    errdefer allocator.free(ptr);
    @memset(ptr, 0);
    var c: usize = 1;
    while (c <= n) : (c += 1) {
        const p = parent[c];
        if (p != 0) ptr[@intCast(p)] += 1;
    }
    var acc: usize = 0;
    var k: usize = 1;
    while (k <= n) : (k += 1) {
        const cnt = ptr[k];
        ptr[k] = acc;
        acc += cnt;
    }
    ptr[n + 1] = acc;

    const data = try allocator.alloc(Idx, acc);
    errdefer allocator.free(data);
    const fill = try allocator.alloc(usize, n + 2);
    defer allocator.free(fill);
    @memcpy(fill[0 .. n + 2], ptr[0 .. n + 2]);
    c = 1;
    while (c <= n) : (c += 1) {
        const p = parent[c];
        if (p != 0) {
            data[fill[@intCast(p)]] = @intCast(c);
            fill[@intCast(p)] += 1;
        }
    }
    return .{ .ptr = ptr, .data = data };
}

fn postorderFromParent(allocator: std.mem.Allocator, parent: []const Idx, n: usize) ![]Idx {
    // Linked child lists (head/nextsib) matching Julia `postorder`, avoiding
    // the CSR children allocation.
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
        nextsib[c] = head[@intCast(p)];
        head[@intCast(p)] = @intCast(c);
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
    std.debug.assert(k == n + 1);
    return post;
}

/// Symbolic QR phase: column elimination tree of `mat`, R column counts and
/// lower-Cholesky column counts of CᴴC (Julia `qr_symbolic` /
/// `qr_etree_counts`), and the etree postordering.
/// `mat` must be m×n with m ≥ n.
pub fn qrSymbolic(allocator: std.mem.Allocator, mat: *const Csc) !SymbolicQr {
    try validateCsc(mat);
    const m = mat.m;
    const n = mat.n;
    const parent = try etreeAta(allocator, mat);
    errdefer allocator.free(parent);
    const colcount = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(colcount);
    const ccL = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(ccL);
    @memset(colcount, 1);
    @memset(ccL, 1);
    colcount[0] = 0;
    ccL[0] = 0;
    const firstcol = try allocator.alloc(Idx, m + 1);
    defer allocator.free(firstcol);
    @memset(firstcol, 0);
    var k: usize = 1;
    while (k <= n) : (k += 1) {
        var p = mat.colStart(k);
        const e = mat.colEnd(k);
        while (p < e) : (p += 1) {
            const r: usize = @intCast(mat.rowval[p]);
            if (firstcol[r] == 0) firstcol[r] = @intCast(k);
        }
    }
    const mark = try allocator.alloc(Idx, n + 1);
    defer allocator.free(mark);
    @memset(mark, 0);
    k = 1;
    while (k <= n) : (k += 1) {
        var cnt: usize = 0;
        var p = mat.colStart(k);
        const e = mat.colEnd(k);
        while (p < e) : (p += 1) {
            var j = firstcol[@intCast(mat.rowval[p])];
            while (j != 0 and ix(j) < k and mark[ix(j)] != @as(Idx, @intCast(k))) {
                mark[ix(j)] = @intCast(k);
                cnt += 1;
                ccL[ix(j)] += 1;
                j = parent[ix(j)];
            }
        }
        colcount[k] += @intCast(cnt);
    }
    var fill_est: usize = 0;
    k = 1;
    while (k <= n) : (k += 1) fill_est += ix(colcount[k]);
    const post = try postorderFromParent(allocator, parent, n);
    errdefer allocator.free(post);
    return .{ .m = m, .n = n, .parent = parent, .post = post, .colcount = colcount, .ccL = ccL, .fill_est = fill_est };
}

// ---------------------------------------------------------------------------
// Multifrontal row permutation (Davis 2011, §6) — port of `qr_pinv`
// ---------------------------------------------------------------------------

fn qrPinv(
    allocator: std.mem.Allocator,
    leftmost: []const Idx,
    parent: []const Idx,
    m: usize,
    n: usize,
) ![]Idx {
    const head = try allocator.alloc(Idx, n + 1);
    defer allocator.free(head);
    @memset(head, 0);
    const tail = try allocator.alloc(Idx, n + 1);
    defer allocator.free(tail);
    @memset(tail, 0);
    const nextrow = try allocator.alloc(Idx, m + 1);
    defer allocator.free(nextrow);
    @memset(nextrow, 0);

    var i: usize = 1;
    while (i <= m) : (i += 1) {
        const k: usize = @intCast(leftmost[i]);
        if (k >= 1 and k <= n) {
            if (head[k] == 0) {
                head[k] = @intCast(i);
                tail[k] = @intCast(i);
            } else {
                nextrow[ix(tail[k])] = @intCast(i);
                tail[k] = @intCast(i);
            }
        }
    }
    const pinv = try allocator.alloc(Idx, m + 1);
    errdefer allocator.free(pinv);
    @memset(pinv, 0);

    var k: usize = 1;
    while (k <= n) : (k += 1) {
        if (head[k] == 0) continue;
        const row = head[k];
        head[k] = nextrow[ix(row)];
        if (head[k] == 0) tail[k] = 0;
        pinv[ix(row)] = @intCast(k);
        const pa: usize = @intCast(parent[k]);
        if (pa != 0 and head[k] != 0) {
            nextrow[ix(tail[k])] = head[pa];
            head[pa] = head[k];
            if (tail[pa] == 0) tail[pa] = tail[k];
            head[k] = 0;
            tail[k] = 0;
        }
    }

    var unassigned = std.ArrayListUnmanaged(Idx).empty;
    defer unassigned.deinit(allocator);
    i = 1;
    while (i <= m) : (i += 1) {
        if (pinv[i] == 0) try unassigned.append(allocator, @intCast(i));
    }
    const used = try allocator.alloc(bool, n + 1);
    defer allocator.free(used);
    @memset(used, false);
    i = 1;
    while (i <= m) : (i += 1) {
        const p = pinv[i];
        if (p >= 1 and p <= n) used[ix(p)] = true;
    }
    var idx: usize = 0;
    k = 1;
    while (k <= n) : (k += 1) {
        if (!used[k] and idx < unassigned.items.len) {
            pinv[ix(unassigned.items[idx])] = @intCast(k);
            idx += 1;
        }
    }
    var nextpos: Idx = @intCast(n + 1);
    while (idx < unassigned.items.len) : (idx += 1) {
        pinv[ix(unassigned.items[idx])] = nextpos;
        nextpos += 1;
    }
    return pinv;
}

// ---------------------------------------------------------------------------
// Householder kernels
// ---------------------------------------------------------------------------

const HH = struct { sigma: Real, tau: Real };

/// Overflow/underflow-safe Euclidean norm (two-pass max scaling).
fn scaledNormSlice(x: []const Real) Real {
    var scale: Real = 0;
    for (x) |v| {
        const a = @abs(v);
        if (std.math.isNan(a)) return a;
        if (a > scale) scale = a;
    }
    if (scale == 0) return 0;
    if (!std.math.isFinite(scale)) return scale;
    const invs = 1.0 / scale;
    var s: Real = 0;
    for (x) |v| {
        const y = v * invs;
        s = @mulAdd(Real, y, y, s);
    }
    return scale * @sqrt(s);
}

fn scaledNormRange(x: []const Real, a: usize, b: usize) Real {
    return scaledNormSlice(x[a .. b + 1]);
}

fn scaledNormSup(x: []const Real, sup: []const usize) Real {
    var scale: Real = 0;
    for (sup) |r| {
        const av = @abs(x[r]);
        if (std.math.isNan(av)) return av;
        if (av > scale) scale = av;
    }
    if (scale == 0) return 0;
    if (!std.math.isFinite(scale)) return scale;
    const invs = 1.0 / scale;
    var s: Real = 0;
    for (sup) |r| {
        const y = x[r] * invs;
        s = @mulAdd(Real, y, y, s);
    }
    return scale * @sqrt(s);
}

/// Householder reflection `H = I - τ v vᵀ` with `H x[a..b] = σ e₁`,
/// `x[a..b]` overwritten by `v` (`v[a] = 1`). 0-based inclusive range; exact
/// port of the Julia implementation's `householder!`.
fn householderAt(x: []Real, a: usize, b: usize) HH {
    const nrm = scaledNormRange(x, a, b);
    var i = a;
    if (nrm == 0) {
        x[a] = 1;
        return .{ .sigma = 0, .tau = 0 };
    }
    const alpha = x[a];
    const sigma = if (alpha == 0) nrm else -(alpha / @abs(alpha)) * nrm;
    const beta = alpha - sigma;
    const inv_beta = 1 / beta;
    x[a] = 1;
    i = a + 1;
    while (i <= b) : (i += 1) x[i] *= inv_beta;
    return .{ .sigma = sigma, .tau = 1 + @abs(alpha) / nrm };
}

/// Support-aware Householder; `sup` holds 0-based row indices (sorted), every
/// entry of `x` outside `sup` is structurally zero. Port of
/// `householder_support!`.
fn householderSupportAt(x: []Real, k0: usize, sup: []const usize) HH {
    const nrm = scaledNormSup(x, sup);
    if (nrm == 0) {
        x[k0] = 1;
        return .{ .sigma = 0, .tau = 0 };
    }
    const alpha = x[k0];
    const sigma = if (alpha == 0) nrm else -(alpha / @abs(alpha)) * nrm;
    const beta = alpha - sigma;
    const inv_beta = 1 / beta;
    x[k0] = 1;
    for (sup) |r| {
        if (r > k0) x[r] *= inv_beta;
    }
    return .{ .sigma = sigma, .tau = 1 + @abs(alpha) / nrm };
}

pub const Stats = struct {
    /// Dense-panel elements processed with 4-wide vectors / scalar tails.
    vector_elems: u64 = 0,
    scalar_elems: u64 = 0,
    /// Worker threads successfully spawned by the deterministic chunked
    /// kernels (recorded on the calling thread; 0 means serial execution).
    spawned_threads: u64 = 0,
};

fn countDense(stats: ?*Stats, len: usize) void {
    if (stats) |s| {
        s.vector_elems += @intCast((len / 4) * 4);
        s.scalar_elems += @intCast(len % 4);
    }
}

/// `dst -= src * alpha` over contiguous slices, 4-wide SIMD with scalar tail.
inline fn axpySub(dst: []Real, src: []const Real, alpha: Real) void {
    std.debug.assert(dst.len == src.len);
    const V4 = @Vector(4, Real);
    const av: V4 = @splat(alpha);
    var i: usize = 0;
    while (i + 4 <= dst.len) : (i += 4) {
        const dv: V4 = dst[i..][0..4].*;
        const sv: V4 = src[i..][0..4].*;
        dst[i..][0..4].* = @mulAdd(V4, -sv, av, dv);
    }
    while (i < dst.len) : (i += 1) dst[i] -= src[i] * alpha;
}

/// Contiguous dot product, 4-wide SIMD with scalar tail.
inline fn dotContig(a: []const Real, b: []const Real) Real {
    std.debug.assert(a.len == b.len);
    const V4 = @Vector(4, Real);
    var acc: V4 = @splat(0);
    var i: usize = 0;
    while (i + 4 <= a.len) : (i += 4) {
        const av: V4 = a[i..][0..4].*;
        const bv: V4 = b[i..][0..4].*;
        acc = @mulAdd(V4, av, bv, acc);
    }
    var s: Real = acc[0] + acc[1] + acc[2] + acc[3];
    while (i < a.len) : (i += 1) s += a[i] * b[i];
    return s;
}

/// Dot product over a sparse support (0-based rows), vectorizing contiguous
/// runs of length ≥ 4.
fn supportDot(a: []const Real, b: []const Real, sup: []const usize, stats: ?*Stats) Real {
    const V4 = @Vector(4, Real);
    var acc: Real = 0;
    var i: usize = 0;
    while (i < sup.len) {
        if (i + 4 <= sup.len and sup[i + 3] == sup[i] + 3) {
            const av: V4 = a[sup[i]..][0..4].*;
            const bv: V4 = b[sup[i]..][0..4].*;
            acc += @reduce(.Add, av * bv);
            if (stats) |s| s.vector_elems += 4;
            i += 4;
        } else {
            acc += a[sup[i]] * b[sup[i]];
            if (stats) |s| s.scalar_elems += 1;
            i += 1;
        }
    }
    return acc;
}

/// `dst -= src * alpha` over a sparse support (0-based rows).
fn supportAxpy(dst: []Real, src: []const Real, alpha: Real, sup: []const usize, stats: ?*Stats) void {
    const V4 = @Vector(4, Real);
    const av: V4 = @splat(alpha);
    var i: usize = 0;
    while (i < sup.len) {
        if (i + 4 <= sup.len and sup[i + 3] == sup[i] + 3) {
            const dv: V4 = dst[sup[i]..][0..4].*;
            const sv: V4 = src[sup[i]..][0..4].*;
            dst[sup[i]..][0..4].* = @mulAdd(V4, -sv, av, dv);
            if (stats) |s| s.vector_elems += 4;
            i += 4;
        } else {
            dst[sup[i]] -= src[sup[i]] * alpha;
            if (stats) |s| s.scalar_elems += 1;
            i += 1;
        }
    }
}

/// Apply `H_k` stored in `V` column `k` to the 1-based vector `y`.
inline fn applyReflectorCol(V: *const Csc, k: usize, tau: Real, y: []Real) void {
    const p0 = V.colStart(k);
    const p1 = V.colEnd(k);
    var s: Real = 0;
    var p = p0;
    while (p < p1) : (p += 1) s += V.nzval[p] * y[ix(V.rowval[p])];
    s *= tau;
    p = p0;
    while (p < p1) : (p += 1) y[ix(V.rowval[p])] -= V.nzval[p] * s;
}

/// Apply a reflector given as parallel row/value slices to the 0-based vector
/// `y0` (used by the supernodal backend while V is still being assembled).
inline fn applyReflector0(vrow: []const Idx, vval: []const Real, tau: Real, y0: []Real) void {
    var s: Real = 0;
    for (vrow, vval) |r, v| s += v * y0[ix(r) - 1];
    s *= tau;
    for (vrow, vval) |r, v| y0[ix(r) - 1] -= v * s;
}

/// Apply `H₁…H_n` (`rev = false`, i.e. Qᴴ) or `H_n…H₁` (`rev = true`, Q) to
/// the 1-based vector `y` in the (possibly row-permuted) V space.
fn applyReflectorsVec(f: *const Factor, y: []Real, rev: bool) void {
    if (rev) {
        var k = f.n;
        while (k >= 1) : (k -= 1) applyReflectorCol(&f.V, k, f.tau[k], y);
    } else {
        var k: usize = 1;
        while (k <= f.n) : (k += 1) applyReflectorCol(&f.V, k, f.tau[k], y);
    }
}

/// Dense trailing-block update `cols -= v * (tau vᵀ cols)`.
fn applyHouseholderDense(
    v: []const Real,
    cols: []Real,
    ncols: usize,
    nr: usize,
    tau: Real,
    stats: ?*Stats,
) void {
    var c: usize = 0;
    while (c < ncols) : (c += 1) {
        const col = cols[c * nr .. (c + 1) * nr];
        const w = tau * dotContig(v, col);
        axpySub(col, v, w);
        countDense(stats, nr);
    }
}

/// Context of the threaded dense frontal update: each trailing column owns its
/// dot product and rank-1 update, so the chunked result is bitwise identical
/// to `applyHouseholderDense`.
const FrontUpdate = struct {
    v: []const Real,
    cols: []Real,
    nr: usize,
    tau: Real,
    stats: ?*Stats,
};

fn frontUpdateRun(ctx: *FrontUpdate, lo: usize, hi: usize) void {
    var c: usize = lo;
    while (c < hi) : (c += 1) {
        const col = ctx.cols[c * ctx.nr .. (c + 1) * ctx.nr];
        const w = ctx.tau * dotContig(ctx.v, col);
        axpySub(col, ctx.v, w);
        countDense(ctx.stats, ctx.nr);
    }
}

// ---------------------------------------------------------------------------
// Deterministic chunked work sharing
// ---------------------------------------------------------------------------

/// Run `workerFn(ctx, lo, hi)` on disjoint contiguous ranges (half-open
/// `[lo, hi)`) of `n_items`, using up to `nchunks_in` workers. The partition
/// is fixed (`chunk = ceil(n_items / nchunks)`), each item is owned by exactly
/// one chunk, and no reduction crosses chunks, so the numeric result is
/// independent of the thread count. The calling thread executes chunk 0 and
/// joins the spawned workers.
fn ChunkedEntry(comptime Ctx: type, comptime workerFn: fn (*Ctx, usize, usize) void) type {
    return struct {
        fn run(ctx: *Ctx, lo: usize, hi: usize) void {
            host_blas.enterParallelRegion();
            defer host_blas.leaveParallelRegion();
            workerFn(ctx, lo, hi);
        }
    };
}

fn runChunked(
    comptime Ctx: type,
    ctx: *Ctx,
    n_items: usize,
    nchunks_in: usize,
    comptime workerFn: fn (*Ctx, usize, usize) void,
    stats: ?*Stats,
) void {
    if (nchunks_in <= 1 or n_items == 0) {
        workerFn(ctx, 0, n_items);
        return;
    }
    if (comptime builtin.single_threaded) {
        workerFn(ctx, 0, n_items);
    } else {
        if (spin_pool.current()) |pool| {
            const nchunks_sp = @min(nchunks_in, n_items);
            const chunk_sp = (n_items + nchunks_sp - 1) / nchunks_sp;
            const Wrap = struct {
                ctx: *Ctx,
                n_items: usize,
                chunk: usize,
                worker_fn: *const fn (*Ctx, usize, usize) void,
                fn run(raw: *const anyopaque, worker: usize, nworkers: usize) void {
                    _ = nworkers;
                    const s: *const @This() = @ptrCast(@alignCast(raw));
                    const lo = worker * s.chunk;
                    if (lo >= s.n_items) return;
                    const hi = @min(lo + s.chunk, s.n_items);
                    host_blas.enterParallelRegion();
                    defer host_blas.leaveParallelRegion();
                    s.worker_fn(s.ctx, lo, hi);
                }
            };
            var wctx = Wrap{ .ctx = ctx, .n_items = n_items, .chunk = chunk_sp, .worker_fn = workerFn };
            pool.run(.{ .ctx = @ptrCast(&wctx), .runFn = Wrap.run });
            return;
        }
        const Entry = ChunkedEntry(Ctx, workerFn);
        host_blas.enterParallelRegion();
        defer host_blas.leaveParallelRegion();
        const nchunks = @min(nchunks_in, n_items);
        const chunk = (n_items + nchunks - 1) / nchunks;
        var handles: [max_threads]std.Thread = undefined;
        var nspawned: usize = 0;
        var c: usize = 1;
        while (c < nchunks) : (c += 1) {
            const lo = c * chunk;
            if (lo >= n_items) break;
            const hi = @min(lo + chunk, n_items);
            const h = std.Thread.spawn(.{}, Entry.run, .{ ctx, lo, hi }) catch {
                Entry.run(ctx, lo, hi);
                continue;
            };
            handles[nspawned] = h;
            nspawned += 1;
        }
        if (stats) |s| s.spawned_threads += @intCast(nspawned);
        Entry.run(ctx, 0, @min(chunk, n_items));
        for (handles[0..nspawned]) |h| h.join();
    }
}

// ---------------------------------------------------------------------------
// Factor
// ---------------------------------------------------------------------------

pub const Method = enum { multifrontal, supernodal, rank_revealing };

pub const Options = struct {
    /// Rank-revealing relative tolerance (stored on the factor; `rtol = 0`
    /// gives exact rank detection, as in Julia).
    rtol: Real = 0.0,
    /// Full (`m×n`) vs thin (`n×n`) R.
    full: bool = false,
    /// Requested worker count for the deterministic chunked kernels.
    threads: usize = 1,
    /// Opt-in for the structured QR frontal-update workers (multifrontal
    /// supernode updates). Measured in `data/th_quiet/`: 0.28-0.99x of serial
    /// in the shipped ReleaseFast build, so this is **off by default** and
    /// only tests/experiments enable it. `applyQMat` is a separate kernel and
    /// keeps using `threads`.
    threaded_fronts: bool = false,
    /// Compact-WY blocked frontal update in the supernodal backend (gated by
    /// `wyWorthwhile`). Measured **off** by default: on the `lap2d_*` fronts
    /// the dense-m gemm waste on the triangular part of `V` makes it
    /// 1.1-4.5x slower than the sparse rank-1 path (`LUQR_BLAS3.md`).
    wy: bool = false,
    /// WY panel width (0 = `wy_nb_default`; clamped to `wy_max_nb`).
    wy_nb: usize = 0,
    /// WY work-gate override (0 = `wy_min_work_default`).
    wy_min_work: usize = 0,
    /// Optional caller-owned WY workspace, created once and reused across
    /// factorizations (the CLI `--bench` loop) so the packed-panel buffers are
    /// paid outside the timed region.
    wy_ws: ?*WyWorkspace = null,
    /// Optional SIMD coverage counters.
    stats: ?*Stats = null,
};

pub const Factor = struct {
    m: usize,
    n: usize,
    V: Csc,
    R: Csc,
    /// 1-based reflection scalars, len n+1 (index 0 dummy).
    tau: []Real,
    /// 1-based column permutation q[new] = old, len n+1.
    q: []Idx,
    /// Inverse column permutation, len n+1.
    iq: []Idx,
    /// `pinv[old] = new` (row permutation), len m+1.
    pinv: []Idx,
    /// `iprow[new] = old` (inverse row permutation), len m+1.
    iprow: []Idx,
    rtol: Real,
    full: bool,
    rank_revealing: bool,
    /// Pooled backing arena for V/R/tau/permutations on the C-allocator path;
    /// null for non-C allocators, which own/free every slice directly.
    arena: ?std.heap.ArenaAllocator = null,

    pub fn deinit(self: *Factor, allocator: std.mem.Allocator) void {
        if (self.arena) |*a| {
            g_qr_struct_factor_pool.release(a, true);
            self.* = undefined;
            return;
        }
        self.V.deinit(allocator);
        self.R.deinit(allocator);
        allocator.free(self.tau);
        allocator.free(self.q);
        allocator.free(self.iq);
        allocator.free(self.pinv);
        allocator.free(self.iprow);
        self.* = undefined;
    }

    /// Diagonal entry `R[j,j]` (0 when structurally absent, e.g. a dropped
    /// exact-zero pivot).
    pub fn diagEntry(self: *const Factor, j: usize) Real {
        const s = self.R.colStart(j);
        const e = self.R.colEnd(j);
        if (e > s and self.R.rowval[e - 1] == j) return self.R.nzval[e - 1];
        var p = s;
        while (p < e) : (p += 1) {
            if (self.R.rowval[p] == j) return self.R.nzval[p];
        }
        return 0;
    }

    pub fn diagMax(self: *const Factor) Real {
        var dmax: Real = 0;
        var j: usize = 1;
        while (j <= self.n) : (j += 1) {
            const a = @abs(self.diagEntry(j));
            if (a > dmax) dmax = a;
        }
        return dmax;
    }

    /// `rtol · max|diag(R)|` (`0` when `rtol ≤ 0`), the Julia `_qr_rthresh`.
    pub fn rthresh(self: *const Factor) Real {
        if (self.rtol <= 0) return 0;
        return self.rtol * self.diagMax();
    }

    /// Numerical rank: columns with `|R[j,j]| > rthresh` (`rank(F::QrFactor)`).
    pub fn rank(self: *const Factor) usize {
        const thr = self.rthresh();
        var cnt: usize = 0;
        var j: usize = 1;
        while (j <= self.n) : (j += 1) {
            if (@abs(self.diagEntry(j)) > thr) cnt += 1;
        }
        return cnt;
    }

    /// Least-squares solve `min ||A x - b||`; `b` has length m, `x` length n.
    /// Port of `_qr_solve!` including the rank-revealing threshold rule.
    pub fn solve(self: *const Factor, allocator: std.mem.Allocator, b: []const Real, x: []Real) !void {
        if (b.len != self.m or x.len != self.n) return error.DimensionMismatch;
        const y = try allocator.alloc(Real, self.m + 1);
        defer allocator.free(y);
        y[0] = 0;
        var i: usize = 1;
        while (i <= self.m) : (i += 1) y[i] = b[ix(self.iprow[i]) - 1];

        applyReflectorsVec(self, y, false); // y = Qᴴ b

        const thr = self.rthresh();
        var j = self.n;
        while (j >= 1) : (j -= 1) {
            const d = self.diagEntry(j);
            if (@abs(d) <= thr) {
                y[j] = 0;
            } else {
                y[j] /= d;
            }
            const yj = y[j];
            const s = self.R.colStart(j);
            const e = self.R.colEnd(j);
            var p = s;
            while (p < e) : (p += 1) {
                const r = self.R.rowval[p];
                if (r != j) y[ix(r)] -= self.R.nzval[p] * yj;
            }
        }
        var k: usize = 1;
        while (k <= self.n) : (k += 1) x[ix(self.q[k]) - 1] = y[k];
    }

    /// In-place `b = Q b` (`rev = true`) or `b = Qᴴ b` (`rev = false`) with
    /// the row permutation, as `lmul!` on the Julia implementation's `SparseQRQ`.
    pub fn applyQ(self: *const Factor, allocator: std.mem.Allocator, b: []Real, rev: bool) !void {
        if (b.len != self.m) return error.DimensionMismatch;
        const y = try allocator.alloc(Real, self.m + 1);
        defer allocator.free(y);
        applyQColumn(self, y, b, rev);
    }

    /// One column of `applyQ`: permute into `y`, apply the reflectors in place
    /// (`y` must hold at least `m+1` entries and is consumed as scratch), then
    /// un-permute back into `b`.
    fn applyQColumn(self: *const Factor, y: []Real, b: []Real, rev: bool) void {
        y[0] = 0;
        var i: usize = 1;
        while (i <= self.m) : (i += 1) y[i] = b[ix(self.iprow[i]) - 1];
        applyReflectorsVec(self, y, rev);
        i = 1;
        while (i <= self.m) : (i += 1) b[i - 1] = y[ix(self.pinv[i])];
    }

    /// In-place `B = Q B` (`rev = true`) or `B = Qᴴ B` (`rev = false`) for every
    /// of the `ncols` columns of `B` (`m×ncols`, column-major). The columns are
    /// independent and each keeps the serial reflector order, so `B` is bitwise
    /// identical for any `threads`; `threads = 1` is the serial path.
    pub fn applyQMat(
        self: *const Factor,
        allocator: std.mem.Allocator,
        B: []Real,
        ncols: usize,
        rev: bool,
        threads: usize,
        stats: ?*Stats,
    ) !void {
        if (B.len < self.m * ncols) return error.DimensionMismatch;
        if (ncols == 0) return;
        const nt = @min(@max(threads, 1), max_threads);
        const y = try allocator.alloc(Real, (self.m + 1) * ncols);
        defer allocator.free(y);
        var ctx = ApplyQMatCtx{ .f = self, .B = B, .y = y, .rev = rev };
        const work = self.m * self.n * ncols;
        const nchunks = if (nt > 1 and ncols >= 2 and ncols >= 2 * nt and work >= min_applyq_elems)
            nt
        else
            1;
        if (nchunks <= 1) {
            applyQMatRun(&ctx, 0, ncols);
            return;
        }
        runChunked(ApplyQMatCtx, &ctx, ncols, nchunks, applyQMatRun, stats);
    }

    /// Max |A[:,q] − Q R| / max|A| over all entries (dense comparison).
    pub fn reconstructionResidual(
        self: *const Factor,
        allocator: std.mem.Allocator,
        mat: *const Csc,
    ) !Real {
        const y = try allocator.alloc(Real, self.m + 1);
        defer allocator.free(y);
        const acol = try allocator.alloc(Real, self.m);
        defer allocator.free(acol);
        const qcol = try allocator.alloc(Real, self.m);
        defer allocator.free(qcol);

        var maxdiff: Real = 0;
        var scale: Real = 0;
        var j: usize = 1;
        while (j <= self.n) : (j += 1) {
            @memset(acol, 0);
            const src = ix(self.q[j]);
            var p = mat.colStart(src);
            const e = mat.colEnd(src);
            while (p < e) : (p += 1) acol[ix(mat.rowval[p]) - 1] = mat.nzval[p];

            @memset(y, 0);
            p = self.R.colStart(j);
            const re = self.R.colEnd(j);
            while (p < re) : (p += 1) y[ix(self.R.rowval[p])] = self.R.nzval[p];
            applyReflectorsVec(self, y, true);

            @memset(qcol, 0);
            var i: usize = 1;
            while (i <= self.m) : (i += 1) qcol[ix(self.iprow[i]) - 1] = y[i];

            i = 0;
            while (i < self.m) : (i += 1) {
                const diff = @abs(qcol[i] - acol[i]);
                if (diff > maxdiff) maxdiff = diff;
                const av = @abs(acol[i]);
                if (av > scale) scale = av;
            }
        }
        if (scale == 0) return maxdiff;
        return maxdiff / scale;
    }

    /// Max |Qᵀ Q − I| for the economy Q (m×n), computed by applying the
    /// reflectors to unit vectors (no row permutation needed: Q is
    /// orthogonal in V space).
    pub fn orthogonalityError(self: *const Factor, allocator: std.mem.Allocator) !Real {
        const Q = try allocator.alloc(Real, self.m * self.n);
        defer allocator.free(Q);
        const y = try allocator.alloc(Real, self.m + 1);
        defer allocator.free(y);
        var j: usize = 1;
        while (j <= self.n) : (j += 1) {
            @memset(y, 0);
            y[j] = 1;
            applyReflectorsVec(self, y, true);
            var i: usize = 1;
            while (i <= self.m) : (i += 1) Q[(j - 1) * self.m + i - 1] = y[i];
        }
        var err: Real = 0;
        var c1: usize = 1;
        while (c1 <= self.n) : (c1 += 1) {
            var c2: usize = 1;
            while (c2 <= self.n) : (c2 += 1) {
                var g: Real = 0;
                var i: usize = 0;
                while (i < self.m) : (i += 1) g += Q[(c1 - 1) * self.m + i] * Q[(c2 - 1) * self.m + i];
                const delta: Real = if (c1 == c2) 1.0 else 0.0;
                const d = @abs(g - delta);
                if (d > err) err = d;
            }
        }
        return err;
    }
};

const ApplyQMatCtx = struct {
    f: *const Factor,
    B: []Real,
    y: []Real,
    rev: bool,
};

fn applyQMatRun(ctx: *ApplyQMatCtx, lo: usize, hi: usize) void {
    const m = ctx.f.m;
    var c: usize = lo;
    while (c < hi) : (c += 1) {
        const bcol = ctx.B[c * m .. (c + 1) * m];
        const y = ctx.y[c * (m + 1) .. (c + 1) * (m + 1)];
        Factor.applyQColumn(ctx.f, y, bcol, ctx.rev);
    }
}

// ---------------------------------------------------------------------------
// Multifrontal QR (port of Direct/qr/multifrontal.jl)
// ---------------------------------------------------------------------------

pub fn qrMultifrontal(
    allocator: std.mem.Allocator,
    mat: *const Csc,
    opts: Options,
) !Factor {
    try validateCsc(mat);
    const sym_a = qrSymbolicArena();
    const parent = try etreeAta(sym_a, mat);
    defer sym_a.free(parent);
    return qrMultifrontalImpl(allocator, mat, parent, opts);
}

const MfReach = struct {
    rptr: []usize,
    ridx: []usize,
};

fn mfSortAsc(xs: []usize) void {
    if (xs.len <= 32) {
        var i: usize = 1;
        while (i < xs.len) : (i += 1) {
            const v = xs[i];
            var j = i;
            while (j > 0 and xs[j - 1] > v) : (j -= 1) xs[j] = xs[j - 1];
            xs[j] = v;
        }
        return;
    }
    std.mem.sort(usize, xs, {}, std.sort.asc(usize));
}

inline fn mfBitsSetRange(bits: []u64, start: usize, len: usize) void {
    if (len == 0) return;
    const end = start + len;
    const w0 = start >> 6;
    const w1 = (end - 1) >> 6;
    const lo: u6 = @intCast(start & 63);
    const hi: u6 = @intCast((end - 1) & 63);
    const mask_l = ~@as(u64, 0) << lo;
    const mask_r = ~@as(u64, 0) >> @intCast(@as(u6, 63) - hi);
    if (w0 == w1) {
        bits[w0] |= mask_l & mask_r;
    } else {
        bits[w0] |= mask_l;
        if (w1 > w0 + 1) @memset(bits[w0 + 1 .. w1], ~@as(u64, 0));
        bits[w1] |= mask_r;
    }
}

inline fn mfDotRun(y: []const Real, base: usize, v: []const Real) Real {
    const VL = 4;
    const Vec = @Vector(VL, Real);
    if (v.len < VL) {
        var s: Real = 0;
        for (v, 0..) |vi, i| s += vi * y[base + i];
        return s;
    }
    var acc0: Vec = @splat(0);
    var acc1: Vec = @splat(0);
    var i: usize = 0;
    while (i + 2 * VL <= v.len) : (i += 2 * VL) {
        const a0: Vec = v[i..][0..VL].*;
        const b0: Vec = y[base + i ..][0..VL].*;
        acc0 = @mulAdd(Vec, a0, b0, acc0);
        const a1: Vec = v[i + VL ..][0..VL].*;
        const b1: Vec = y[base + i + VL ..][0..VL].*;
        acc1 = @mulAdd(Vec, a1, b1, acc1);
    }
    while (i + VL <= v.len) : (i += VL) {
        const a: Vec = v[i..][0..VL].*;
        const b: Vec = y[base + i ..][0..VL].*;
        acc0 = @mulAdd(Vec, a, b, acc0);
    }
    var s = @reduce(.Add, acc0 + acc1);
    while (i < v.len) : (i += 1) s += v[i] * y[base + i];
    return s;
}

inline fn mfAxpyRun(y: []Real, base: usize, v: []const Real, s: Real) void {
    const VL = 4;
    const Vec = @Vector(VL, Real);
    if (v.len < VL) {
        for (v, 0..) |vi, i| y[base + i] -= s * vi;
        return;
    }
    const sv: Vec = @splat(-s);
    var i: usize = 0;
    while (i + 2 * VL <= v.len) : (i += 2 * VL) {
        const yv0: Vec = y[base + i ..][0..VL].*;
        const vv0: Vec = v[i..][0..VL].*;
        const yv1: Vec = y[base + i + VL ..][0..VL].*;
        const vv1: Vec = v[i + VL ..][0..VL].*;
        const out0: [VL]Real = @mulAdd(Vec, sv, vv0, yv0);
        const out1: [VL]Real = @mulAdd(Vec, sv, vv1, yv1);
        y[base + i ..][0..VL].* = out0;
        y[base + i + VL ..][0..VL].* = out1;
    }
    while (i + VL <= v.len) : (i += VL) {
        const yv: Vec = y[base + i ..][0..VL].*;
        const vv: Vec = v[i..][0..VL].*;
        const out: [VL]Real = @mulAdd(Vec, sv, vv, yv);
        y[base + i ..][0..VL].* = out;
    }
    while (i < v.len) : (i += 1) y[base + i] -= s * v[i];
}

const MfRowMapCtx = struct {
    mat: *const Csc,
    pinv: []const Idx,
    prows: []u32,
};

fn mfRowMapRun(ctx: *MfRowMapCtx, lo: usize, hi: usize) void {
    var k = lo;
    while (k < hi) : (k += 1) {
        const j = k + 1;
        const s = ctx.mat.colStart(j);
        const e = ctx.mat.colEnd(j);
        var p = s;
        while (p < e) : (p += 1) {
            const r = ix(ctx.mat.rowval[p]);
            ctx.prows[p] = @intCast(ix(ctx.pinv[r]) - 1);
        }
    }
}

pub fn qrMultifrontalWithSymbolic(
    allocator: std.mem.Allocator,
    mat: *const Csc,
    sym: *const SymbolicQr,
    opts: Options,
) !Factor {
    try validateCsc(mat);
    if (sym.n != mat.n or sym.m != mat.m) return error.BadMatrix;
    return qrMultifrontalImpl(allocator, mat, sym.parent, opts);
}

fn qrMultifrontalImpl(
    allocator: std.mem.Allocator,
    mat: *const Csc,
    parent: []const Idx,
    opts: Options,
) !Factor {
    const m = mat.m;
    const n = mat.n;
    const req_nt = @min(@max(opts.threads, 1), spin_pool.max_workers);
    const spool_mf = if (req_nt > 1 and opts.threaded_fronts and m >= 256 and mat.nnz() >= 1024)
        spin_pool.begin(req_nt)
    else
        null;
    defer spin_pool.end(spool_mf);
    const U = u32;
    const NONE: U = std.math.maxInt(U);
    if (n >= NONE or m >= NONE) return error.SizeOverflow;

    const arena = qrStructuredArena();
    var fa = FactorArena.init(allocator);
    defer fa.releaseOnError();
    const fac_alloc = fa.alloc();

    // --- row permutation (Davis 2011, §6) ---
    const leftmost = try arena.alloc(Idx, m + 1);
    @memset(leftmost, @intCast(n + 1));
    var k: usize = 1;
    while (k <= n) : (k += 1) {
        var p = mat.colStart(k);
        const e = mat.colEnd(k);
        while (p < e) : (p += 1) {
            const r = ix(mat.rowval[p]);
            if (@as(Idx, @intCast(k)) < leftmost[r]) leftmost[r] = @intCast(k);
        }
    }
    const pinv = try qrPinv(arena, leftmost, parent, m, n);
    const iprow = try fac_alloc.alloc(Idx, m + 1);
    errdefer fac_alloc.free(iprow);
    @memset(iprow, 0);
    {
        var old: usize = 1;
        while (old <= m) : (old += 1) iprow[ix(pinv[old])] = @intCast(old);
    }

    // --- symbolic reach lists (flat CSR) from the column etree ---
    const firstcol = try arena.alloc(U, m);
    @memset(firstcol, NONE);
    k = 1;
    while (k <= n) : (k += 1) {
        var p = mat.colStart(k);
        const e = mat.colEnd(k);
        const ku: U = @intCast(k - 1);
        while (p < e) : (p += 1) {
            const r = ix(mat.rowval[p]) - 1;
            if (firstcol[r] == NONE) firstcol[r] = ku;
        }
    }
    const mark = try arena.alloc(U, n);
    @memset(mark, NONE);
    const rptr = try arena.alloc(usize, n + 1);
    rptr[0] = 0;
    var ridx_list: std.ArrayListUnmanaged(usize) = .empty;
    try ridx_list.ensureTotalCapacity(arena, @max(mat.nnz() * 2, n * 8));
    for (0..n) |kk| {
        const start = ridx_list.items.len;
        const jcol = kk + 1;
        var p = mat.colStart(jcol);
        const e = mat.colEnd(jcol);
        const ku: U = @intCast(kk);
        while (p < e) : (p += 1) {
            const r = ix(mat.rowval[p]) - 1;
            var j = firstcol[r];
            while (j != NONE and j < ku and mark[j] != ku) {
                mark[j] = ku;
                try ridx_list.append(arena, j);
                const pj = parent[j + 1];
                if (pj == 0) break;
                j = @intCast(ix(pj) - 1);
            }
        }
        mfSortAsc(ridx_list.items[start..]);
        rptr[kk + 1] = ridx_list.items.len;
    }
    const ridx = ridx_list.items;

    // --- map original rows to V-space row positions (0-based) ---
    const nnz = mat.nnz();
    const prows = try arena.alloc(U, nnz);
    var map_ctx = MfRowMapCtx{ .mat = mat, .pinv = pinv, .prows = prows };
    const req_threads = @min(opts.threads, max_threads);
    const map_chunks = if (opts.threaded_fronts and req_threads > 1 and nnz >= min_front_elems and
        n >= 4 and n >= 2 * req_threads)
        req_threads
    else
        1;
    runChunked(MfRowMapCtx, &map_ctx, n, map_chunks, mfRowMapRun, opts.stats);

    // --- output storage ---
    var vi: std.ArrayListUnmanaged(Idx) = .empty;
    errdefer vi.deinit(fac_alloc);
    var vx: std.ArrayListUnmanaged(Real) = .empty;
    errdefer vx.deinit(fac_alloc);
    var ri: std.ArrayListUnmanaged(Idx) = .empty;
    errdefer ri.deinit(fac_alloc);
    var rx: std.ArrayListUnmanaged(Real) = .empty;
    errdefer rx.deinit(fac_alloc);
    const fill_est = n + rptr[n];
    const est = @max(nnz, fill_est);
    try vi.ensureTotalCapacity(fac_alloc, est);
    try vx.ensureTotalCapacity(fac_alloc, est);
    try ri.ensureTotalCapacity(fac_alloc, fill_est);
    try rx.ensureTotalCapacity(fac_alloc, fill_est);

    const vp = try fac_alloc.alloc(Idx, n + 1);
    errdefer fac_alloc.free(vp);
    const rp = try fac_alloc.alloc(Idx, n + 1);
    errdefer fac_alloc.free(rp);
    const tau = try fac_alloc.alloc(Real, n + 1);
    errdefer fac_alloc.free(tau);
    @memset(tau, 0);

    const x = try arena.alloc(Real, m);
    @memset(x, 0);
    const words = (m + 63) / 64;
    const bits = try arena.alloc(u64, words);
    const sup_buf = try arena.alloc(usize, m + 1);
    const run_ptr = try arena.alloc(usize, n + 1);
    var run_rows: std.ArrayListUnmanaged(usize) = .empty;
    var run_lens: std.ArrayListUnmanaged(usize) = .empty;
    try run_rows.ensureTotalCapacity(arena, @max(n * 2, 16));
    try run_lens.ensureTotalCapacity(arena, @max(n * 2, 16));

    vp[0] = 1;
    rp[0] = 1;
    run_ptr[0] = 0;

    @memset(bits, 0);
    for (0..n) |kk| {
        const jcol = kk + 1;
        {
            const s = mat.colStart(jcol);
            const e = mat.colEnd(jcol);
            var p = s;
            while (p < e) : (p += 1) {
                const r = prows[p];
                bits[r >> 6] |= @as(u64, 1) << @intCast(r & 63);
                x[r] = mat.nzval[p];
            }
        }
        bits[kk >> 6] |= @as(u64, 1) << @intCast(kk & 63);

        const r_start = rptr[kk];
        const r_end = rptr[kk + 1];
        for (ridx[r_start..r_end]) |j| {
            const jp0 = ix(vp[j]) - 1;
            const jp1 = ix(vp[j + 1]) - 1;
            const rj0 = run_ptr[j];
            const rj1 = run_ptr[j + 1];
            const rr = run_rows.items;
            const rl = run_lens.items;
            const vxi = vx.items;
            var p = jp0;
            var ri_i = rj0;
            var dot: Real = 0;
            while (ri_i < rj1) : (ri_i += 1) {
                const r0 = rr[ri_i];
                const len = rl[ri_i];
                mfBitsSetRange(bits, r0, len);
                dot += mfDotRun(x, r0, vxi[p .. p + len]);
                p += len;
            }
            const s = tau[j + 1] * dot;
            if (s != 0) {
                p = jp0;
                ri_i = rj0;
                while (ri_i < rj1) : (ri_i += 1) {
                    const r0 = rr[ri_i];
                    const len = rl[ri_i];
                    mfAxpyRun(x, r0, vxi[p .. p + len], s);
                    p += len;
                }
            }
            std.debug.assert(p == jp1);
        }

        const reach_len = r_end - r_start;
        try ri.ensureUnusedCapacity(fac_alloc, 2 + reach_len);
        try rx.ensureUnusedCapacity(fac_alloc, 2 + reach_len);
        var rpos = ri.items.len;
        const ri_alloc = ri.allocatedSlice();
        const rx_alloc = rx.allocatedSlice();
        var sup_len: usize = 0;
        var wi: usize = 0;
        while (wi < words) : (wi += 1) {
            var w = bits[wi];
            bits[wi] = 0;
            while (w != 0) {
                const bit: usize = @intCast(@ctz(w));
                const r = (wi << 6) + bit;
                w &= w - 1;
                if (r < kk) {
                    const v = x[r];
                    if (v != 0) {
                        ri_alloc[rpos] = @intCast(r + 1);
                        rx_alloc[rpos] = v;
                        rpos += 1;
                    }
                    x[r] = 0;
                } else {
                    sup_buf[sup_len] = r;
                    sup_len += 1;
                }
            }
        }

        const sup = sup_buf[0..sup_len];
        const nrm = scaledNormSup(x, sup);
        const alpha = x[kk];
        var sigma: Real = 0;
        var tauk: Real = 0;
        var inv_beta: Real = 0;
        if (nrm != 0) {
            sigma = if (alpha == 0) nrm else -(alpha / @abs(alpha)) * nrm;
            const beta = alpha - sigma;
            inv_beta = 1 / beta;
            tauk = 1 + @abs(alpha) / nrm;
        }
        tau[jcol] = tauk;
        ri_alloc[rpos] = @intCast(jcol);
        rx_alloc[rpos] = sigma;
        rpos += 1;
        ri.items.len = rpos;
        rx.items.len = rpos;
        rp[kk + 1] = @intCast(rpos + 1);

        try vi.ensureUnusedCapacity(fac_alloc, sup_len);
        try vx.ensureUnusedCapacity(fac_alloc, sup_len);
        var vpos = vi.items.len;
        const vi_alloc = vi.allocatedSlice();
        const vx_alloc = vx.allocatedSlice();
        vi_alloc[vpos] = @intCast(jcol);
        vx_alloc[vpos] = 1;
        vpos += 1;
        x[kk] = 0;

        var run_start_row: usize = kk;
        var run_cur_len: usize = 1;
        if (nrm != 0) {
            for (sup_buf[1..sup_len]) |r| {
                const v = x[r] * inv_beta;
                x[r] = 0;
                if (v == 0) continue;
                vi_alloc[vpos] = @intCast(r + 1);
                vx_alloc[vpos] = v;
                vpos += 1;
                if (r == run_start_row + run_cur_len) {
                    run_cur_len += 1;
                } else {
                    try run_rows.append(arena, run_start_row);
                    try run_lens.append(arena, run_cur_len);
                    run_start_row = r;
                    run_cur_len = 1;
                }
            }
        } else {
            for (sup_buf[1..sup_len]) |r| x[r] = 0;
        }
        try run_rows.append(arena, run_start_row);
        try run_lens.append(arena, run_cur_len);
        vi.items.len = vpos;
        vx.items.len = vpos;
        vp[kk + 1] = @intCast(vpos + 1);
        run_ptr[kk + 1] = run_rows.items.len;
    }

    var V = Csc{
        .m = m,
        .n = n,
        .colptr = vp,
        .rowval = try vi.toOwnedSlice(fac_alloc),
        .nzval = try vx.toOwnedSlice(fac_alloc),
    };
    errdefer V.deinit(fac_alloc);
    const rrows = try ri.toOwnedSlice(fac_alloc);
    errdefer fac_alloc.free(rrows);
    const rvals = try rx.toOwnedSlice(fac_alloc);
    errdefer fac_alloc.free(rvals);
    var R = Csc{
        .m = if (opts.full) m else n,
        .n = n,
        .colptr = rp,
        .rowval = rrows,
        .nzval = rvals,
    };
    errdefer R.deinit(fac_alloc);

    const q = try fac_alloc.alloc(Idx, n + 1);
    errdefer fac_alloc.free(q);
    const iq = try fac_alloc.alloc(Idx, n + 1);
    errdefer fac_alloc.free(iq);
    q[0] = 0;
    iq[0] = 0;
    {
        var j: usize = 1;
        while (j <= n) : (j += 1) {
            q[j] = @intCast(j);
            iq[j] = @intCast(j);
        }
    }
    const pinv_f = try fac_alloc.alloc(Idx, m + 1);
    errdefer fac_alloc.free(pinv_f);
    @memcpy(pinv_f, pinv[0 .. m + 1]);
    pinv_f[0] = 0;

    return .{
        .m = m,
        .n = n,
        .V = V,
        .R = R,
        .tau = tau,
        .q = q,
        .iq = iq,
        .pinv = pinv_f,
        .iprow = iprow,
        .rtol = opts.rtol,
        .full = opts.full,
        .rank_revealing = false,
        .arena = fa.take(),
    };
}

// ---------------------------------------------------------------------------
// Left-looking supernodal QR (port of Direct/qr/supernodal.jl)
// ---------------------------------------------------------------------------

const Reach = struct {
    vstart: []usize,
    vlist: []Idx,
    rstart: []usize,
    rlist: []Idx,
};

/// Port of `qr_reach`: `vrows[k]` = sorted support rows (1-based, including
/// the diagonal k) of the Householder vector H_k; `reach[k]` = earlier
/// Householders (columns < k) touching column k, ascending. Uses the column
/// elimination tree (`parent`, 1-based) with first-column path compression so
/// the symbolic reach is O(nnz + nnz(V/R)) instead of scanning all j < k.
fn qrReach(allocator: std.mem.Allocator, mat: *const Csc, parent: []const Idx) !Reach {
    const m = mat.m;
    const n = mat.n;

    const vstart = try allocator.alloc(usize, n + 2);
    @memset(vstart, 0);
    const rstart = try allocator.alloc(usize, n + 2);
    @memset(rstart, 0);
    const firstcol = try allocator.alloc(usize, m + 1);
    @memset(firstcol, 0);
    var kc: usize = 1;
    while (kc <= n) : (kc += 1) {
        var p = mat.colStart(kc);
        const e = mat.colEnd(kc);
        while (p < e) : (p += 1) {
            const r = ix(mat.rowval[p]);
            if (firstcol[r] == 0) firstcol[r] = kc;
        }
    }
    const mark = try allocator.alloc(usize, n + 1);
    @memset(mark, 0);
    const rowmark = try allocator.alloc(usize, m + 1);
    @memset(rowmark, 0);
    const colpat = try allocator.alloc(usize, m);

    var vlist = std.ArrayListUnmanaged(Idx).empty;
    var rlist = std.ArrayListUnmanaged(Idx).empty;

    var stamp: usize = 0;
    var k: usize = 1;
    while (k <= n) : (k += 1) {
        stamp += 1;
        rstart[k] = rlist.items.len;
        {
            var p = mat.colStart(k);
            const e = mat.colEnd(k);
            while (p < e) : (p += 1) {
                const r = ix(mat.rowval[p]);
                var j = firstcol[r];
                while (j != 0 and j < k and mark[j] != stamp) {
                    mark[j] = stamp;
                    try rlist.append(allocator, @intCast(j));
                    j = ix(parent[j]);
                }
            }
        }
        const rs = rstart[k];
        const re = rlist.items.len;
        if (re - rs > 1) {
            std.mem.sort(Idx, rlist.items[rs..re], {}, std.sort.asc(Idx));
        }
        rstart[k + 1] = re;

        vstart[k] = vlist.items.len;
        var npat: usize = 0;
        {
            var p = mat.colStart(k);
            const e = mat.colEnd(k);
            while (p < e) : (p += 1) {
                const r = ix(mat.rowval[p]);
                if (r > k and rowmark[r] != stamp) {
                    rowmark[r] = stamp;
                    colpat[npat] = r;
                    npat += 1;
                }
            }
        }
        for (rlist.items[rs..re]) |jr| {
            const j = ix(jr);
            var t = vstart[j];
            const te = vstart[j + 1];
            while (t < te) : (t += 1) {
                const r = ix(vlist.items[t]);
                if (r > k and rowmark[r] != stamp) {
                    rowmark[r] = stamp;
                    colpat[npat] = r;
                    npat += 1;
                }
            }
        }
        if (npat > 1) {
            std.mem.sort(usize, colpat[0..npat], {}, std.sort.asc(usize));
        }
        try vlist.append(allocator, @intCast(k));
        for (colpat[0..npat]) |r| try vlist.append(allocator, @intCast(r));
        vstart[k + 1] = vlist.items.len;
    }

    return .{
        .vstart = vstart,
        .vlist = try vlist.toOwnedSlice(allocator),
        .rstart = rstart,
        .rlist = try rlist.toOwnedSlice(allocator),
    };
}

const SupUpdate = struct {
    x: []const Real,
    X: []Real,
    m: usize,
    tau: Real,
    sup: []const usize,
    stats: ?*Stats,
};

fn supUpdateRun(ctx: *SupUpdate, lo: usize, hi: usize) void {
    var c = lo;
    while (c < hi) : (c += 1) {
        const col = ctx.X[c * ctx.m .. (c + 1) * ctx.m];
        const dot = supportDot(ctx.x, col, ctx.sup, ctx.stats);
        const s = dot * ctx.tau;
        if (s != 0) supportAxpy(col, ctx.x, s, ctx.sup, ctx.stats);
    }
}

// ---------------------------------------------------------------------------
// Blocked compact-WY frontal update (LAPACK larft/larfb structure)
// ---------------------------------------------------------------------------

/// WY panel width for the supernodal frontal update.
pub const wy_nb_default: usize = 16;

/// Hard cap on the WY panel width (stack scratch in `wyPanelT`).
pub const wy_max_nb: usize = 64;

/// Work floor (`m · ncols · b` multiply-add estimate) below which the compact
/// WY application is not worth its dense passes; the sparse rank-1 path wins
/// on narrow/sparse fronts.
pub const wy_min_work_default: usize = 1 << 15;

/// True when a panel of `b` reflectors starting at local column `c0` (0-based)
/// should be applied with compact WY to the `w - c0 - b` trailing columns.
pub fn wyWorthwhile(m: usize, w: usize, c0: usize, b: usize, min_work: usize) bool {
    if (b < 4) return false;
    const ncols = w - (c0 + b);
    if (ncols == 0) return false;
    const work = m * ncols * b;
    return work >= min_work;
}

/// Caller-owned compact-WY scratch (reused across supernodes/factorizations).
pub const WyWorkspace = struct {
    nb: usize,
    blas_ws: Blas.Workspace,
    t: []Real,
    wt: []Real,
    scr: []Real,
    /// Requested worker count used to create `blas_ws` (pool compatibility).
    req_threads: usize = 0,

    pub fn init(allocator: std.mem.Allocator, nb: usize, threads_max: usize) !WyWorkspace {
        var blas_ws = try Blas.Workspace.init(allocator, threads_max);
        errdefer blas_ws.deinit();
        const t = try allocator.alloc(Real, nb * nb);
        errdefer allocator.free(t);
        const wt = try allocator.alloc(Real, 0);
        errdefer allocator.free(wt);
        const scr = try allocator.alloc(Real, nb);
        return .{ .nb = nb, .blas_ws = blas_ws, .t = t, .wt = wt, .scr = scr, .req_threads = threads_max };
    }

    pub fn deinit(self: *WyWorkspace) void {
        const allocator = self.blas_ws.allocator;
        allocator.free(self.t);
        allocator.free(self.wt);
        allocator.free(self.scr);
        self.blas_ws.deinit();
        self.* = undefined;
    }

    fn ensureWt(self: *WyWorkspace, len: usize) ![]Real {
        if (self.wt.len < len) self.wt = try self.blas_ws.allocator.realloc(self.wt, len);
        return self.wt[0..len];
    }
};

/// Process-wide warm slot for `WyWorkspace` on the C-allocator path. The
/// workspace holds multi-MB packed BLAS panels that are expensive to
/// re-fault; concurrent users simply allocate a fresh workspace.
const WyWorkspaceSlot = struct {
    ws: *WyWorkspace,
    nb: usize,
    req_threads: usize,
};
var g_wy_pool_mutex: std.Io.Mutex = .init;
var g_wy_pool_slot: ?WyWorkspaceSlot = null;

fn wyPoolIo() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}

fn wyWorkspaceDestroy(ws: *WyWorkspace) void {
    const alloc = ws.blas_ws.allocator;
    ws.deinit();
    alloc.destroy(ws);
}

fn acquireWyWorkspace(allocator: std.mem.Allocator, nb: usize, threads_max: usize) !*WyWorkspace {
    if (supernodal.RealPool.isCAllocator(allocator)) {
        var stale: ?*WyWorkspace = null;
        g_wy_pool_mutex.lockUncancelable(wyPoolIo());
        if (g_wy_pool_slot) |slot| {
            g_wy_pool_slot = null;
            if (slot.nb == nb and slot.req_threads == threads_max) {
                g_wy_pool_mutex.unlock(wyPoolIo());
                return slot.ws;
            }
            stale = slot.ws;
        }
        g_wy_pool_mutex.unlock(wyPoolIo());
        if (stale) |ws| wyWorkspaceDestroy(ws);
    }
    const ptr = try allocator.create(WyWorkspace);
    errdefer allocator.destroy(ptr);
    ptr.* = try WyWorkspace.init(allocator, nb, threads_max);
    return ptr;
}

fn releaseWyWorkspace(ws: *WyWorkspace) void {
    if (!supernodal.RealPool.isCAllocator(ws.blas_ws.allocator)) {
        wyWorkspaceDestroy(ws);
        return;
    }
    var stale: ?*WyWorkspace = null;
    g_wy_pool_mutex.lockUncancelable(wyPoolIo());
    if (g_wy_pool_slot) |slot| stale = slot.ws;
    g_wy_pool_slot = .{ .ws = ws, .nb = ws.nb, .req_threads = ws.req_threads };
    g_wy_pool_mutex.unlock(wyPoolIo());
    if (stale) |old| wyWorkspaceDestroy(old);
}

/// Compact WY factor `H_p0...H_{p0+b-1} = I - V T V^T` (LAPACK `dlarft`
/// recurrence) for the panel stored in the dense front `x` (column-major
/// `m×w`, leading dimension `m`). `c0` is the 0-based local index of the first
/// panel column; `tau_off` the 1-based global column of that panel (`tau` is
/// indexed by global column). `t` is the row-major `b×b` output (upper
/// triangle).
fn wyPanelT(
    x: []const Real,
    m: usize,
    c0: usize,
    b: usize,
    tau: []const Real,
    tau_off: usize,
    t: []Real,
) void {
    var y: [wy_max_nb]Real = undefined;
    var z: [wy_max_nb]Real = undefined;
    t[0] = tau[tau_off];
    var i: usize = 1;
    while (i < b) : (i += 1) {
        const tau_i = tau[tau_off + i];
        // y_j = v_jᵀ v_i (rows below v_i's diagonal are the only contributors).
        const r0 = tau_off + i - 1; // 0-based diagonal row of v_i
        var j: usize = 0;
        while (j < i) : (j += 1) {
            var dot: Real = 0;
            var r = r0;
            while (r < m) : (r += 1) dot += x[(c0 + j) * m + r] * x[(c0 + i) * m + r];
            y[j] = dot;
        }
        // z = T11 · y  (T11 upper triangular: T[j,l] nonzero for l >= j).
        j = 0;
        while (j < i) : (j += 1) {
            var acc: Real = 0;
            var l: usize = j;
            while (l < i) : (l += 1) acc += t[j * b + l] * y[l];
            z[j] = acc;
        }
        j = 0;
        while (j < i) : (j += 1) t[j * b + i] = -tau_i * z[j];
        t[i * b + i] = tau_i;
    }
}

/// Apply the compact WY panel `V` (columns `c0..c0+b-1` of the dense front `x`)
/// to the trailing columns `c0+b..w-1`: `C ← C - V·T·Vᵀ·C`, with the row-major
/// operand-transposed `gemmTn`/`gemmNn` of `blas3`.
fn wyApply(
    ws: *WyWorkspace,
    x: []Real,
    m: usize,
    w: usize,
    c0: usize,
    b: usize,
    tau: []const Real,
    tau_off: usize,
    threads: usize,
) !void {
    const ncols = w - (c0 + b);
    if (ncols == 0) return;
    const t = ws.t[0 .. b * b];
    wyPanelT(x, m, c0, b, tau, tau_off, t);
    const vt = x[c0 * m .. (c0 + b) * m]; // b×m row-major view of Vᵀ
    const ct = x[(c0 + b) * m .. w * m]; // ncols×m row-major view of Cᵀ
    const wt = try ws.ensureWt(ncols * b);
    // Wt = Cᵀ·V  (ncols×b), i.e. (VᵀC)ᵀ.
    try Blas.gemmTn(&ws.blas_ws, wt, b, ct, m, vt, m, ncols, b, m, 1, 0, threads, wy_min_work_default);
    // Wt ← Wt·Tᵀ (Tᵀ lower triangular).
    var r: usize = 0;
    while (r < ncols) : (r += 1) {
        const row = wt[r * b .. (r + 1) * b];
        @memcpy(ws.scr[0..b], row);
        // Wt ← Wt·T with T upper: Wt_new[·,j] = Σ_{l≤j} Wt[·,l]·T[l,j].
        var j: usize = 0;
        while (j < b) : (j += 1) {
            var acc: Real = 0;
            var l: usize = 0;
            while (l <= j) : (l += 1) acc += ws.scr[l] * t[l * b + j];
            row[j] = acc;
        }
    }
    // Cᵀ ← Cᵀ - Wt·Vᵀ.
    try Blas.gemmNn(&ws.blas_ws, ct, m, wt, b, vt, m, ncols, m, b, -1, 1, threads, wy_min_work_default);
}

pub fn qrSupernodal(
    allocator: std.mem.Allocator,
    mat: *const Csc,
    opts: Options,
) !Factor {
    const sym_a = qrSymbolicArena();
    var sym = try qrSymbolic(sym_a, mat);
    defer sym.deinit(sym_a);
    return qrSupernodalWithSymbolic(allocator, mat, &sym, opts);
}

pub fn qrSupernodalWithSymbolic(
    allocator: std.mem.Allocator,
    mat: *const Csc,
    sym: *const SymbolicQr,
    opts: Options,
) !Factor {
    try validateCsc(mat);
    const m = mat.m;
    const n = mat.n;
    if (sym.n != n or sym.m != m) return error.BadMatrix;
    const req_nt_sn = @min(@max(opts.threads, 1), spin_pool.max_workers);
    const spool_sn = if (req_nt_sn > 1 and opts.threaded_fronts and m >= 256 and mat.nnz() >= 1024)
        spin_pool.begin(req_nt_sn)
    else
        null;
    defer spin_pool.end(spool_sn);

    const arena = qrStructuredArena();
    var fa = FactorArena.init(allocator);
    defer fa.releaseOnError();
    const fac_alloc = fa.alloc();

    const reach = try qrReach(arena, mat, sym.parent);

    // --- supernodes: maximal etree chains parent[k] == k+1 ---
    var sup_first = std.ArrayListUnmanaged(Idx).empty;
    var sup_last = std.ArrayListUnmanaged(Idx).empty;
    var k: usize = 1;
    while (k <= n) {
        try sup_first.append(arena, @intCast(k));
        var l = k;
        while (l < n and sym.parent[l] == @as(Idx, @intCast(l + 1))) l += 1;
        try sup_last.append(arena, @intCast(l));
        k = l + 1;
    }
    const ns = sup_first.items.len;

    // V is emitted directly in column order (supernodes are processed in
    // increasing column order and each column's rows are appended ascending),
    // so no COO round-trip / counting-sort pass is needed: `vstart[k]` is the
    // 0-based start of column k and the payload is already CSC row/value data.
    var vcoo_r = std.ArrayListUnmanaged(Idx).empty;
    var vcoo_v = std.ArrayListUnmanaged(Real).empty;
    {
        const est = @max(mat.nnz(), sym.fill_est);
        try vcoo_r.ensureTotalCapacity(arena, est);
        try vcoo_v.ensureTotalCapacity(arena, est);
    }
    const vstart = try arena.alloc(usize, n + 2);
    @memset(vstart, 0);
    vstart[1] = 0;

    var rcoo_r = std.ArrayListUnmanaged(Idx).empty;
    var rcoo_c = std.ArrayListUnmanaged(Idx).empty;
    var rcoo_v = std.ArrayListUnmanaged(Real).empty;
    {
        const est = @max(sym.fill_est, 1);
        try rcoo_r.ensureTotalCapacity(arena, est);
        try rcoo_c.ensureTotalCapacity(arena, est);
        try rcoo_v.ensureTotalCapacity(arena, est);
    }

    const tau = try fac_alloc.alloc(Real, n + 1);
    errdefer fac_alloc.free(tau);
    @memset(tau, 0);

    const sup0 = try arena.alloc(usize, m + 1);

    // Reusable dense supernode workspace (`m x max_w`) plus an active-row set
    // for each supernode. The historical code allocated and zeroed `m * w`
    // values per supernode (summing to `m * n` per factorization) and scanned
    // all rows `< k` for every upper-R column. On sparse grids the active rows
    // are a small fraction of `m`, so clearing and scanning only the union of
    // A rows and reach supports removes the O(m*n) zero-fill and O(n^2) upper
    // scans while preserving the exact row-sorted emission order.
    var max_w: usize = 1;
    for (sup_first.items, sup_last.items) |sf0, sl0| {
        const ww = @as(usize, @intCast(sl0)) - @as(usize, @intCast(sf0)) + 1;
        if (ww > max_w) max_w = ww;
    }
    const x_total = std.math.mul(usize, m, max_w) catch return error.SizeOverflow;
    const Xbuf = try arena.alloc(Real, x_total);
    const row_mark = try arena.alloc(usize, m);
    @memset(row_mark, 0);
    const active_buf = try arena.alloc(usize, m);

    // WY scratch is constant-width and reused across all supernodes (and the
    // caller can pass a process-warm workspace via `opts.wy_ws`).
    const wy_min_work = if (opts.wy_min_work > 0) opts.wy_min_work else wy_min_work_default;
    const wy_nb = @min(if (opts.wy_nb > 0) opts.wy_nb else wy_nb_default, wy_max_nb);
    var wy_ws: ?*WyWorkspace = opts.wy_ws;
    var wy_owned = false;
    defer if (wy_owned) releaseWyWorkspace(wy_ws.?);

    var s: usize = 0;
    while (s < ns) : (s += 1) {
        const f: usize = @intCast(sup_first.items[s]);
        const l: usize = @intCast(sup_last.items[s]);
        const w = l - f + 1;
        const X = Xbuf[0 .. m * w];
        const stamp = s + 1;

        // Active row set: all rows touched by A columns, reach supports and
        // external reflector supports for this supernode.
        var nactive: usize = 0;
        {
            var kk0: usize = f;
            while (kk0 <= l) : (kk0 += 1) {
                var p = mat.colStart(kk0);
                const e = mat.colEnd(kk0);
                while (p < e) : (p += 1) {
                    const r0 = ix(mat.rowval[p]) - 1;
                    if (row_mark[r0] != stamp) {
                        row_mark[r0] = stamp;
                        active_buf[nactive] = r0;
                        nactive += 1;
                    }
                }
                var t = reach.vstart[kk0];
                const te = reach.vstart[kk0 + 1];
                while (t < te) : (t += 1) {
                    const r0 = ix(reach.vlist[t]) - 1;
                    if (row_mark[r0] != stamp) {
                        row_mark[r0] = stamp;
                        active_buf[nactive] = r0;
                        nactive += 1;
                    }
                }
                t = reach.rstart[kk0];
                const rte = reach.rstart[kk0 + 1];
                while (t < rte) : (t += 1) {
                    const j = ix(reach.rlist[t]);
                    if (j >= f) continue;
                    var tj = reach.vstart[j];
                    const tje = reach.vstart[j + 1];
                    while (tj < tje) : (tj += 1) {
                        const r0 = ix(reach.vlist[tj]) - 1;
                        if (row_mark[r0] != stamp) {
                            row_mark[r0] = stamp;
                            active_buf[nactive] = r0;
                            nactive += 1;
                        }
                    }
                }
            }
            if (nactive > 1) mfSortAsc(active_buf[0..nactive]);
        }
        const active = active_buf[0..nactive];
        if (opts.wy) {
            @memset(X, 0);
        } else {
            var ccol: usize = 0;
            while (ccol < w) : (ccol += 1) {
                const base = ccol * m;
                for (active) |r0| X[base + r0] = 0;
            }
        }

        // scatter C[:, f:l] and apply the external descendants (j < f)
        var kk: usize = 1;
        while (kk <= w) : (kk += 1) {
            const kcol = f + kk - 1;
            {
                var p = mat.colStart(kcol);
                const e = mat.colEnd(kcol);
                while (p < e) : (p += 1) {
                    X[(kk - 1) * m + ix(mat.rowval[p]) - 1] = mat.nzval[p];
                }
            }
            var t = reach.rstart[kcol];
            const te = reach.rstart[kcol + 1];
            while (t < te) : (t += 1) {
                const j: usize = @intCast(reach.rlist[t]);
                if (j >= f) break;
                applyReflector0(
                    vcoo_r.items[vstart[j]..vstart[j + 1]],
                    vcoo_v.items[vstart[j]..vstart[j + 1]],
                    tau[j],
                    X[(kk - 1) * m .. kk * m],
                );
            }
        }

        // factor the block: each Householder updates the trailing columns of
        // its compact-WY panel; the panel's combined reflectors are applied to
        // the remaining columns of the supernode by `wyApply`.
        kk = 1;
        while (kk <= w) {
            const panel_try = @min(wy_nb, w - kk + 1);
            const panel_ok = opts.wy and panel_try >= 4 and
                wyWorthwhile(m, w, kk - 1, panel_try, wy_min_work);
            const panel_b = if (panel_ok) panel_try else 1;
            const panel_start = kk;
            const panel_end = kk + panel_b - 1;
            // Single-column panels keep the original all-the-way trailing
            // update; multi-column panels stop at the panel edge and hand the
            // rest to `wyApply`.
            const upd_end = if (panel_b > 1) panel_end else w;
            // With compact WY the panel's reflector vectors must stay in `X`
            // (the sequential path moves them to `vcoo` and zeroes the
            // columns); they are collected into `vcoo` either way.
            const keep_v = panel_b > 1;
            while (kk <= panel_end) : (kk += 1) {
                const kcol = f + kk - 1;

                // upper part of R(:,kcol) (rows < kcol): only active rows can
                // be nonzero, and they are already sorted ascending.
                {
                    const lim = kcol - 1;
                    for (active) |r0| {
                        if (r0 >= lim) break;
                        const v = X[(kk - 1) * m + r0];
                        if (v != 0) {
                            try rcoo_r.append(arena, @intCast(r0 + 1));
                            try rcoo_c.append(arena, @intCast(kcol));
                            try rcoo_v.append(arena, v);
                            X[(kk - 1) * m + r0] = 0;
                        }
                    }
                }

                const nsup = reach.vstart[kcol + 1] - reach.vstart[kcol];
                {
                    var t = reach.vstart[kcol];
                    var q: usize = 0;
                    while (t < reach.vstart[kcol + 1]) : (t += 1) {
                        sup0[q] = @intCast(reach.vlist[t] - 1);
                        q += 1;
                    }
                }
                const hh = householderSupportAt(X[(kk - 1) * m ..], kcol - 1, sup0[0..nsup]);
                tau[kcol] = hh.tau;
                try rcoo_r.append(arena, @intCast(kcol));
                try rcoo_c.append(arena, @intCast(kcol));
                try rcoo_v.append(arena, hh.sigma);

                // apply H_k to the trailing columns of this panel (dense)
                if (kk < upd_end) {
                    const ncols = upd_end - kk;
                    const req_threads = @min(opts.threads, max_threads);
                    const nchunks = if (req_threads > 1 and opts.threaded_fronts and ncols >= 4 and ncols >= req_threads * 2)
                        req_threads
                    else
                        1;
                    var uctx = SupUpdate{
                        .x = X[(kk - 1) * m .. kk * m],
                        .X = X[kk * m ..],
                        .m = m,
                        .tau = hh.tau,
                        .sup = sup0[0..nsup],
                        .stats = if (nchunks == 1) opts.stats else null,
                    };
                    runChunked(SupUpdate, &uctx, ncols, nchunks, supUpdateRun, opts.stats);
                }

                // store v_k in V(:,kcol) (v[kcol] == 1 by construction)
                try vcoo_r.append(arena, @intCast(kcol));
                try vcoo_v.append(arena, X[(kk - 1) * m + kcol - 1]);
                if (!keep_v) X[(kk - 1) * m + kcol - 1] = 0;
                var t = reach.vstart[kcol];
                while (t < reach.vstart[kcol + 1]) : (t += 1) {
                    const rr: usize = @intCast(reach.vlist[t]);
                    if (rr > kcol) {
                        const v = X[(kk - 1) * m + rr - 1];
                        if (v != 0) {
                            try vcoo_r.append(arena, @intCast(rr));
                            try vcoo_v.append(arena, v);
                            if (!keep_v) X[(kk - 1) * m + rr - 1] = 0;
                        }
                    }
                }
                vstart[kcol + 1] = vcoo_r.items.len;
            }
            if (panel_b > 1) {
                if (wy_ws == null) {
                    wy_ws = try acquireWyWorkspace(allocator, wy_nb, @min(opts.threads, max_threads));
                    wy_owned = true;
                }
                try wyApply(
                    wy_ws.?,
                    X,
                    m,
                    w,
                    panel_start - 1,
                    panel_b,
                    tau,
                    f + panel_start - 1,
                    @min(opts.threads, max_threads),
                );
            }
        }
    }

    // --- assemble V (already column-ordered CSC) and R ---
    const v_nnz = vcoo_r.items.len;
    const v_colptr = try fac_alloc.alloc(Idx, n + 1);
    errdefer fac_alloc.free(v_colptr);
    var vj: usize = 0;
    while (vj <= n) : (vj += 1) {
        if (!types.fitsIndex(Idx, vstart[vj + 1] + 1)) return error.SizeOverflow;
        v_colptr[vj] = @intCast(vstart[vj + 1] + 1);
    }
    const v_rowval = try fac_alloc.alloc(Idx, v_nnz);
    errdefer fac_alloc.free(v_rowval);
    const v_nzval = try fac_alloc.alloc(Real, v_nnz);
    errdefer fac_alloc.free(v_nzval);
    @memcpy(v_rowval, vcoo_r.items);
    @memcpy(v_nzval, vcoo_v.items);
    var V = Csc{ .m = m, .n = n, .colptr = v_colptr, .rowval = v_rowval, .nzval = v_nzval };
    errdefer V.deinit(fac_alloc);
    var R = try cscFromCooNodup(
        fac_alloc,
        if (opts.full) m else n,
        n,
        rcoo_r.items,
        rcoo_c.items,
        rcoo_v.items,
    );
    errdefer R.deinit(fac_alloc);

    // supernodal backend has no row permutation
    const q = try fac_alloc.alloc(Idx, n + 1);
    errdefer fac_alloc.free(q);
    q[0] = 0;
    k = 1;
    while (k <= n) : (k += 1) q[k] = @intCast(k);
    const iq = try invertPermutation1(fac_alloc, q, n);
    errdefer fac_alloc.free(iq);
    const pinv = try fac_alloc.alloc(Idx, m + 1);
    errdefer fac_alloc.free(pinv);
    const iprow = try fac_alloc.alloc(Idx, m + 1);
    errdefer fac_alloc.free(iprow);
    @memset(pinv, 0);
    @memset(iprow, 0);
    var ii: usize = 1;
    while (ii <= m) : (ii += 1) {
        pinv[ii] = @intCast(ii);
        iprow[ii] = @intCast(ii);
    }

    return .{
        .m = m,
        .n = n,
        .V = V,
        .R = R,
        .tau = tau,
        .q = q,
        .iq = iq,
        .pinv = pinv,
        .iprow = iprow,
        .rtol = opts.rtol,
        .full = opts.full,
        .rank_revealing = false,
        .arena = fa.take(),
    };
}

// ---------------------------------------------------------------------------
// Rank-revealing QR (Businger–Golub, port of Direct/qr/rank_revealing.jl)
// ---------------------------------------------------------------------------

const Tail = struct {
    rows: std.ArrayListUnmanaged(Idx) = .empty,
    vals: std.ArrayListUnmanaged(Real) = .empty,
};

const REntry = struct { i: Idx, v: Real };

const RRCtx = struct {
    k: usize,
    m: usize,
    x: []const Real,
    /// 1-based sorted Householder support rows (starts with `k`).
    vsup: []const usize,
    tauk: Real,
    tails: []Tail,
    rcols: []std.ArrayListUnmanaged(REntry),
    cnorms: []Real,
    ds: [][]Real,
    /// Per-chunk scratch tail buffers, swapped with `tails[j]` each update so
    /// the sorted-merge rebuild performs no per-column sort or allocation
    /// churn (matches Julia's `workrows`/`workvals` reuse).
    works: []Tail,
    chunk: usize,
    wa: std.mem.Allocator,
    /// Per-pivot support stamp: a remaining column whose tail does not touch
    /// any current Householder support row (including pivot row k) is
    /// unchanged by H_k and can be skipped entirely.
    vmark: []usize,
    vstamp: usize,
};

fn rrUpdateRun(ctx: *RRCtx, lo: usize, hi: usize) void {
    const alloc = ctx.wa;
    const widx = if (ctx.chunk == 0) 0 else lo / ctx.chunk;
    const d = ctx.ds[widx];
    const work = &ctx.works[widx];
    var idx = lo;
    while (idx < hi) : (idx += 1) {
        const j = ctx.k + 1 + idx;
        const tail = &ctx.tails[j];
        // Fast unchanged-column skip: if the sparse tail has no row in the
        // current reflector support (`vsup`, which includes row k), H_k acts
        // as the identity on this column, so R(k,j)=0 and both the tail and
        // its norm stay exactly as they were.
        var touched = false;
        for (tail.rows.items) |rr| {
            if (ctx.vmark[ix(rr)] == ctx.vstamp) {
                touched = true;
                break;
            }
        }
        if (!touched) continue;
        for (tail.rows.items, tail.vals.items) |r, v| d[ix(r)] = v;

        var dot: Real = 0;
        for (ctx.vsup) |r| dot += ctx.x[r] * d[r];
        const td = ctx.tauk * dot;
        const rkj = d[ctx.k] - td;
        if (rkj != 0) {
            ctx.rcols[j].append(alloc, .{ .i = @intCast(ctx.k), .v = rkj }) catch @panic("qr_structured: OOM");
        }
        for (ctx.vsup) |r| d[r] -= td * ctx.x[r];

        // Rebuild the tail from rows > k of the sorted union of the old tail
        // and `vsup` in one linear merge. This replaces the per-column
        // collect + sort + allocation of the old port; both inputs are sorted
        // ascending and deduped.
        work.rows.clearRetainingCapacity();
        work.vals.clearRetainingCapacity();
        const old_r = tail.rows.items;
        const vr = ctx.vsup;
        var it: usize = 0;
        const nt = old_r.len;
        var iv: usize = 0;
        const nv = vr.len;
        while (it < nt or iv < nv) {
            const r_old: usize = if (it < nt) ix(old_r[it]) else std.math.maxInt(usize);
            const r_v: usize = if (iv < nv) vr[iv] else std.math.maxInt(usize);
            const r: usize = @min(r_old, r_v);
            if (r_old == r) it += 1;
            if (r_v == r) iv += 1;
            while (it < nt and ix(old_r[it]) == r) it += 1;
            while (iv < nv and vr[iv] == r) iv += 1;
            const val = d[r];
            d[r] = 0;
            if (r > ctx.k and val != 0) {
                work.rows.append(alloc, @intCast(r)) catch @panic("qr_structured: OOM");
                work.vals.append(alloc, val) catch @panic("qr_structured: OOM");
            }
        }
        // Zero the pivot row on any path where it was not part of the union
        // (it always is, since vsup starts with k, but keep the invariant
        // explicit and cheap).
        d[ctx.k] = 0;

        // Swap the rebuilt tail into place; the old tail storage becomes this
        // chunk's reusable scratch for the next column.
        const old_rows_list = tail.rows;
        const old_vals_list = tail.vals;
        tail.rows = work.rows;
        tail.vals = work.vals;
        work.rows = old_rows_list;
        work.vals = old_vals_list;

        // Recompute instead of the cancellation-prone norm downdate.
        if (tail.vals.items.len == 0) {
            ctx.cnorms[j] = 0;
        } else {
            ctx.cnorms[j] = scaledNormSlice(tail.vals.items);
        }
    }
}

pub fn qrRankRevealing(
    allocator: std.mem.Allocator,
    mat: *const Csc,
    opts: Options,
) !Factor {
    try validateCsc(mat);
    const m = mat.m;
    const n = mat.n;
    const req_nt_rr = @min(@max(opts.threads, 1), spin_pool.max_workers);
    const spool_rr = if (req_nt_rr > 1 and m >= 256 and mat.nnz() >= 1024)
        spin_pool.begin(req_nt_rr)
    else
        null;
    defer spin_pool.end(spool_rr);
    // All per-step scratch (tail lists, work buffers, R-column accumulators,
    // COO assembly) is short-lived; allocate it from one local arena so the
    // many small growable lists never hit the caller allocator individually.
    // Only the returned factor and its tau/permutation arrays use the
    // pooled factor arena (`fac_alloc`).
    const wa = qrStructuredArena();
    var fa = FactorArena.init(allocator);
    defer fa.releaseOnError();
    const fac_alloc = fa.alloc();

    const tails = try wa.alloc(Tail, n + 1);
    for (tails) |*t| t.* = .{};
    defer {
        for (tails) |*t| {
            t.rows.deinit(wa);
            t.vals.deinit(wa);
        }
        wa.free(tails);
    }
    const rcols = try wa.alloc(std.ArrayListUnmanaged(REntry), n + 1);
    for (rcols) |*rc| rc.* = .empty;
    defer {
        for (rcols) |*rc| rc.deinit(wa);
        wa.free(rcols);
    }

    const q = try fac_alloc.alloc(Idx, n + 1);
    errdefer fac_alloc.free(q);
    q[0] = 0;
    var j: usize = 1;
    while (j <= n) : (j += 1) q[j] = @intCast(j);

    const cnorms = try wa.alloc(Real, n + 1);
    defer wa.free(cnorms);
    @memset(cnorms, 0);
    j = 1;
    while (j <= n) : (j += 1) {
        const s0 = mat.colStart(j);
        const e0 = mat.colEnd(j);
        const cnt = e0 - s0;
        tails[j].rows = try std.ArrayListUnmanaged(Idx).initCapacity(wa, cnt);
        tails[j].vals = try std.ArrayListUnmanaged(Real).initCapacity(wa, cnt);
        var p = s0;
        while (p < e0) : (p += 1) {
            tails[j].rows.appendAssumeCapacity(mat.rowval[p]);
            tails[j].vals.appendAssumeCapacity(mat.nzval[p]);
        }
        cnorms[j] = scaledNormSlice(tails[j].vals.items);
    }

    const x = try wa.alloc(Real, m + 1);
    defer wa.free(x);
    @memset(x, 0);
    // 1-based sorted support of the current Householder vector. Building it
    // from the pivot tail's sparse pattern avoids the old O(m) scan of `x`
    // at every step.
    const vsup = try wa.alloc(usize, m + 1);
    defer wa.free(vsup);
    const vmark = try wa.alloc(usize, m + 1);
    defer wa.free(vmark);
    @memset(vmark, 0);
    var vstamp: usize = 0;

    const nthreads = if (opts.threads > 1) @min(opts.threads, max_threads) else 1;
    const ds = try wa.alloc([]Real, nthreads);
    defer {
        for (ds) |d| wa.free(d);
        wa.free(ds);
    }
    for (ds) |*d| {
        d.* = try wa.alloc(Real, m + 1);
        @memset(d.*, 0);
    }
    const works = try wa.alloc(Tail, nthreads);
    for (works) |*w| w.* = .{};
    defer {
        for (works) |*w| {
            w.rows.deinit(wa);
            w.vals.deinit(wa);
        }
        wa.free(works);
    }

    const tau = try fac_alloc.alloc(Real, n + 1);
    errdefer fac_alloc.free(tau);
    @memset(tau, 0);

    var vcoo_r = std.ArrayListUnmanaged(Idx).empty;
    defer vcoo_r.deinit(wa);
    var vcoo_c = std.ArrayListUnmanaged(Idx).empty;
    defer vcoo_c.deinit(wa);
    var vcoo_v = std.ArrayListUnmanaged(Real).empty;
    defer vcoo_v.deinit(wa);
    var rcoo_r = std.ArrayListUnmanaged(Idx).empty;
    defer rcoo_r.deinit(wa);
    var rcoo_c = std.ArrayListUnmanaged(Idx).empty;
    defer rcoo_c.deinit(wa);
    var rcoo_v = std.ArrayListUnmanaged(Real).empty;
    defer rcoo_v.deinit(wa);

    var k: usize = 1;
    while (k <= n) : (k += 1) {
        // 1. pivot: remaining column of largest norm
        var p = k;
        var jj = k + 1;
        while (jj <= n) : (jj += 1) {
            if (cnorms[jj] > cnorms[p]) p = jj;
        }
        if (p != k) {
            const tq = q[k];
            q[k] = q[p];
            q[p] = tq;
            const tt = tails[k];
            tails[k] = tails[p];
            tails[p] = tt;
            const tc = rcols[k];
            rcols[k] = rcols[p];
            rcols[p] = tc;
            const tn = cnorms[k];
            cnorms[k] = cnorms[p];
            cnorms[p] = tn;
        }

        // 2. scatter the pivot tail and form H_k over its sparse support
        //    (rows >= k, sorted ascending; `k` is always included even when
        //    the pivot column has no stored diagonal entry).
        for (tails[k].rows.items, tails[k].vals.items) |r, v| x[ix(r)] = v;
        var nsup: usize = 1;
        vsup[0] = k;
        for (tails[k].rows.items) |r| {
            const ru = ix(r);
            if (ru > k) {
                vsup[nsup] = ru;
                nsup += 1;
            }
        }
        const hh = householderSupportAt(x, k, vsup[0..nsup]);
        tau[k] = hh.tau;
        try rcols[k].append(wa, .{ .i = @intCast(k), .v = hh.sigma });

        // 4. apply H_k to all remaining columns and rebuild their tails/norms
        vstamp += 1;
        for (vsup[0..nsup]) |rr| vmark[rr] = vstamp;
        const remaining = n - k;
        var ctx = RRCtx{
            .k = k,
            .m = m,
            .x = x,
            .vsup = vsup[0..nsup],
            .tauk = hh.tau,
            .tails = tails,
            .rcols = rcols,
            .cnorms = cnorms,
            .ds = ds,
            .works = works,
            .chunk = 0,
            .wa = wa,
            .vmark = vmark,
            .vstamp = vstamp,
        };
        if (nthreads > 1 and remaining >= 8 and remaining >= nthreads * 2) {
            const nchunks = @min(nthreads, remaining);
            ctx.chunk = (remaining + nchunks - 1) / nchunks;
            runChunked(RRCtx, &ctx, remaining, nchunks, rrUpdateRun, opts.stats);
        } else {
            ctx.chunk = 0;
            runChunked(RRCtx, &ctx, remaining, 1, rrUpdateRun, opts.stats);
        }

        // 5. store v_k in V (v[k] == 1 by construction)
        try vcoo_r.append(wa, @intCast(k));
        try vcoo_c.append(wa, @intCast(k));
        try vcoo_v.append(wa, x[k]);
        var t: usize = 1;
        while (t < nsup) : (t += 1) {
            try vcoo_r.append(wa, @intCast(vsup[t]));
            try vcoo_c.append(wa, @intCast(k));
            try vcoo_v.append(wa, x[vsup[t]]);
        }

        // 6. reset the Householder-vector scratch
        t = 0;
        while (t < nsup) : (t += 1) x[vsup[t]] = 0;
        for (tails[k].rows.items) |rr| x[ix(rr)] = 0;
    }

    // assemble R (rows appended in increasing order per column)
    j = 1;
    while (j <= n) : (j += 1) {
        for (rcols[j].items) |e| {
            try rcoo_r.append(wa, e.i);
            try rcoo_c.append(wa, @intCast(j));
            try rcoo_v.append(wa, e.v);
        }
    }

    var V = try cscFromCooNodup(fac_alloc, m, n, vcoo_r.items, vcoo_c.items, vcoo_v.items);
    errdefer V.deinit(fac_alloc);
    var R = try cscFromCooNodup(
        fac_alloc,
        if (opts.full) m else n,
        n,
        rcoo_r.items,
        rcoo_c.items,
        rcoo_v.items,
    );
    errdefer R.deinit(fac_alloc);

    // q already holds the pivot permutation; build the inverses
    const iq = try invertPermutation1(fac_alloc, q, n);
    errdefer fac_alloc.free(iq);
    const pinv = try fac_alloc.alloc(Idx, m + 1);
    errdefer fac_alloc.free(pinv);
    const iprow = try fac_alloc.alloc(Idx, m + 1);
    errdefer fac_alloc.free(iprow);
    @memset(pinv, 0);
    @memset(iprow, 0);
    var i: usize = 1;
    while (i <= m) : (i += 1) {
        pinv[i] = @intCast(i);
        iprow[i] = @intCast(i);
    }

    return .{
        .m = m,
        .n = n,
        .V = V,
        .R = R,
        .tau = tau,
        .q = q,
        .iq = iq,
        .pinv = pinv,
        .iprow = iprow,
        .rtol = opts.rtol,
        .full = opts.full,
        .rank_revealing = true,
        .arena = fa.take(),
    };
}

/// Dispatch over the three backends.
pub fn qr(allocator: std.mem.Allocator, mat: *const Csc, method: Method, opts: Options) !Factor {
    return switch (method) {
        .multifrontal => qrMultifrontal(allocator, mat, opts),
        .supernodal => qrSupernodal(allocator, mat, opts),
        .rank_revealing => qrRankRevealing(allocator, mat, opts),
    };
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

/// Round-off guard for the brute-force test matrices, scaled to the configured
/// `Real`: 256 machine epsilons (f64 ≈ 5.7e-14, f32 ≈ 3.1e-5). The test values
/// are O(1), so the observed errors sit well below this; the algorithmic
/// rank-revealing `rtol` passed to the factor is deliberately *not* scaled.
fn rguard() Real {
    return 256 * std.math.floatEps(Real);
}

test "configured types: V/R, permutations and symbolic arrays use Real/Index" {
    const allocator = testing.allocator;
    var a = try tall5x3(allocator);
    defer a.deinit(allocator);
    try testing.expectEqual(Real, @TypeOf(a.nzval[0]));
    try testing.expectEqual(Idx, @TypeOf(a.colptr[0]));
    try testing.expectEqual(Idx, @TypeOf(a.rowval[0]));

    var sym = try qrSymbolic(allocator, &a);
    defer sym.deinit(allocator);
    try testing.expectEqual(Idx, @TypeOf(sym.parent[0]));
    try testing.expectEqual(Idx, @TypeOf(sym.post[0]));

    var f = try qrMultifrontal(allocator, &a, .{});
    defer f.deinit(allocator);
    try testing.expectEqual(Real, @TypeOf(f.tau[0]));
    try testing.expectEqual(Real, @TypeOf(f.V.nzval[0]));
    try testing.expectEqual(Real, @TypeOf(f.R.nzval[0]));
    try testing.expectEqual(Idx, @TypeOf(f.V.colptr[0]));
    try testing.expectEqual(Idx, @TypeOf(f.V.rowval[0]));
    try testing.expectEqual(Idx, @TypeOf(f.q[0]));
    try testing.expectEqual(Idx, @TypeOf(f.iq[0]));
    try testing.expectEqual(Idx, @TypeOf(f.pinv[0]));
    try testing.expectEqual(Idx, @TypeOf(f.iprow[0]));
    try testing.expectEqual(Real, @TypeOf(f.rthresh()));
}

fn buildCsc(
    allocator: std.mem.Allocator,
    m: usize,
    n: usize,
    rows: []const u64,
    cols: []const u64,
    vals: []const Real,
) !Csc {
    return cscFromTriplets(allocator, m, n, rows, cols, vals);
}

fn tall5x3(allocator: std.mem.Allocator) !Csc {
    return buildCsc(
        allocator,
        5,
        3,
        &[_]u64{ 0, 1, 0, 1, 2, 1, 2, 3 },
        &[_]u64{ 0, 0, 1, 1, 1, 2, 2, 2 },
        &[_]Real{ 2, 1, 1, 3, 1, 1, 2, 1 },
    );
}

fn chain5x5(allocator: std.mem.Allocator) !Csc {
    return buildCsc(
        allocator,
        5,
        5,
        &[_]u64{ 0, 1, 1, 2, 2, 3, 3, 4, 4 },
        &[_]u64{ 0, 0, 1, 1, 2, 2, 3, 3, 4 },
        &[_]Real{ 4, 1, 3, 1, 3, 1, 3, 1, 2 },
    );
}

fn tridiag4(allocator: std.mem.Allocator) !Csc {
    return buildCsc(
        allocator,
        4,
        4,
        &[_]u64{ 0, 1, 0, 1, 2, 1, 2, 3, 2, 3 },
        &[_]u64{ 0, 0, 1, 1, 1, 2, 2, 2, 3, 3 },
        &[_]Real{ 2, -1, -1, 2, -1, -1, 2, -1, -1, 2 },
    );
}

fn zerocol5x4(allocator: std.mem.Allocator) !Csc {
    // columns 0..2 independent, column 3 exactly zero
    return buildCsc(
        allocator,
        5,
        4,
        &[_]u64{ 0, 1, 1, 2, 2, 3 },
        &[_]u64{ 0, 0, 1, 1, 2, 2 },
        &[_]Real{ 1, 1, 1, 2, 1, 1 },
    );
}

fn perm6x4(allocator: std.mem.Allocator) !Csc {
    return buildCsc(
        allocator,
        6,
        4,
        &[_]u64{ 1, 2, 5, 0, 1, 0, 2, 3, 3, 4, 5 },
        &[_]u64{ 0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 3 },
        &[_]Real{ 2, 1, 1, 1, -1, 1, 2, 3, 1, 2, 1 },
    );
}

fn banded12x10(allocator: std.mem.Allocator) !Csc {
    var rows: [64]u64 = undefined;
    var cols: [64]u64 = undefined;
    var vals: [64]Real = undefined;
    var t: usize = 0;
    var j: usize = 0;
    while (j < 10) : (j += 1) {
        var i = j;
        while (i < 12 and i <= j + 3) : (i += 1) {
            rows[t] = @intCast(i);
            cols[t] = @intCast(j);
            vals[t] = 1.0 + @as(Real, @floatFromInt((i * 7 + j * 13) % 5)) / 5.0;
            t += 1;
        }
    }
    return buildCsc(allocator, 12, 10, rows[0..t], cols[0..t], vals[0..t]);
}

fn denseR(f: *const Factor, allocator: std.mem.Allocator) ![]Real {
    const nn = f.n;
    const out = try allocator.alloc(Real, nn * nn);
    @memset(out, 0);
    var j: usize = 1;
    while (j <= nn) : (j += 1) {
        const s = f.R.colStart(j);
        const e = f.R.colEnd(j);
        var p = s;
        while (p < e) : (p += 1) {
            out[(j - 1) * nn + ix(f.R.rowval[p]) - 1] = f.R.nzval[p];
        }
    }
    return out;
}

test "qrSymbolic: chain etree and postorder" {
    const allocator = testing.allocator;
    var a = try chain5x5(allocator);
    defer a.deinit(allocator);
    var sym = try qrSymbolic(allocator, &a);
    defer sym.deinit(allocator);
    try testing.expectEqual(@as(usize, 5), sym.n);
    try testing.expectEqualSlices(Idx, &[_]Idx{ 0, 2, 3, 4, 5, 0 }, sym.parent);
    // postorder is a permutation with children before parents
    var seen: [6]bool = @splat(false);
    var i: usize = 1;
    while (i <= 5) : (i += 1) {
        const node: usize = @intCast(sym.post[i]);
        try testing.expect(node >= 1 and node <= 5);
        try testing.expect(!seen[node]);
        seen[node] = true;
    }
}

test "multifrontal: tall reconstruction and orthogonality" {
    const allocator = testing.allocator;
    var a = try tall5x3(allocator);
    defer a.deinit(allocator);
    var f = try qrMultifrontal(allocator, &a, .{});
    defer f.deinit(allocator);
    const rec = try f.reconstructionResidual(allocator, &a);
    try testing.expect(rec < rguard());
    const orth = try f.orthogonalityError(allocator);
    try testing.expect(orth < rguard());
}

test "supernodal: tall reconstruction and orthogonality" {
    const allocator = testing.allocator;
    var a = try tall5x3(allocator);
    defer a.deinit(allocator);
    var f = try qrSupernodal(allocator, &a, .{});
    defer f.deinit(allocator);
    const rec = try f.reconstructionResidual(allocator, &a);
    try testing.expect(rec < rguard());
    const orth = try f.orthogonalityError(allocator);
    try testing.expect(orth < rguard());
}

test "multifrontal and supernodal agree on R" {
    const allocator = testing.allocator;
    var a = try chain5x5(allocator);
    defer a.deinit(allocator);
    var fm = try qrMultifrontal(allocator, &a, .{});
    defer fm.deinit(allocator);
    var fs = try qrSupernodal(allocator, &a, .{});
    defer fs.deinit(allocator);
    const r1 = try denseR(&fm, allocator);
    defer allocator.free(r1);
    const r2 = try denseR(&fs, allocator);
    defer allocator.free(r2);
    var j: usize = 0;
    while (j < r1.len) : (j += 1) {
        try testing.expect(@abs(r1[j] - r2[j]) < rguard());
    }
}

test "multifrontal: non-identity row permutation reconstructs" {
    const allocator = testing.allocator;
    var a = try perm6x4(allocator);
    defer a.deinit(allocator);
    var f = try qrMultifrontal(allocator, &a, .{});
    defer f.deinit(allocator);
    var nonidentity = false;
    var i: usize = 1;
    while (i <= 6) : (i += 1) {
        if (f.pinv[i] != @as(Idx, @intCast(i))) nonidentity = true;
    }
    try testing.expect(nonidentity);
    const rec = try f.reconstructionResidual(allocator, &a);
    try testing.expect(rec < rguard());
    const orth = try f.orthogonalityError(allocator);
    try testing.expect(orth < rguard());
}

test "rank-revealing: exact zero column gives exact rank" {
    const allocator = testing.allocator;
    var a = try zerocol5x4(allocator);
    defer a.deinit(allocator);
    var f = try qrRankRevealing(allocator, &a, .{ .rtol = 0 });
    defer f.deinit(allocator);
    try testing.expectEqual(@as(usize, 3), f.rank());
    try testing.expect(f.diagEntry(4) == 0);
    // |diag(R)| is (approximately) non-increasing
    var j: usize = 2;
    while (j <= 4) : (j += 1) {
        try testing.expect(@abs(f.diagEntry(j)) <= @abs(f.diagEntry(j - 1)) + rguard());
    }
    const rec = try f.reconstructionResidual(allocator, &a);
    try testing.expect(rec < rguard());
    const orth = try f.orthogonalityError(allocator);
    try testing.expect(orth < rguard());
}

test "rank-revealing: rtol rank with tiny perturbation" {
    const allocator = testing.allocator;
    var rows2 = [_]u64{ 0, 1, 1, 2, 2, 3, 4 };
    var cols2 = [_]u64{ 0, 0, 1, 1, 2, 2, 3 };
    var vals2 = [_]Real{ 1, 1, 1, 2, 1, 1, 1e-13 };
    var b = try buildCsc(allocator, 5, 4, &rows2, &cols2, &vals2);
    defer b.deinit(allocator);
    var f0 = try qrRankRevealing(allocator, &b, .{ .rtol = 0 });
    defer f0.deinit(allocator);
    try testing.expectEqual(@as(usize, 4), f0.rank());
    var f1 = try qrRankRevealing(allocator, &b, .{ .rtol = 1e-6 });
    defer f1.deinit(allocator);
    try testing.expectEqual(@as(usize, 3), f1.rank());
}

test "solves: least squares residual for tall and square" {
    const allocator = testing.allocator;
    var tall = try tall5x3(allocator);
    defer tall.deinit(allocator);
    var ft = try qrMultifrontal(allocator, &tall, .{});
    defer ft.deinit(allocator);
    var b = [_]Real{ 1, -2, 3, 0.5, -1 };
    var x: [3]Real = @splat(0);
    try ft.solve(allocator, &b, &x);
    // normal-equation residual Aᵀ(Ax−b) ≈ 0
    var r: [5]Real = @splat(0);
    var j: usize = 1;
    while (j <= 3) : (j += 1) {
        const s = tall.colStart(j);
        const e = tall.colEnd(j);
        var p = s;
        while (p < e) : (p += 1) r[ix(tall.rowval[p]) - 1] += tall.nzval[p] * x[j - 1];
    }
    var i: usize = 0;
    while (i < 5) : (i += 1) r[i] -= b[i];
    var ner: Real = 0;
    j = 1;
    while (j <= 3) : (j += 1) {
        var g: Real = 0;
        const s = tall.colStart(j);
        const e = tall.colEnd(j);
        var p = s;
        while (p < e) : (p += 1) g += tall.nzval[p] * r[ix(tall.rowval[p]) - 1];
        if (@abs(g) > ner) ner = @abs(g);
    }
    try testing.expect(ner < rguard());

    var sq = try tridiag4(allocator);
    defer sq.deinit(allocator);
    var fs = try qrSupernodal(allocator, &sq, .{});
    defer fs.deinit(allocator);
    var b2 = [_]Real{ 1, 2, 3, 4 };
    var x2: [4]Real = @splat(0);
    try fs.solve(allocator, &b2, &x2);
    var res: Real = 0;
    j = 1;
    while (j <= 4) : (j += 1) {
        var s: Real = 0;
        const p0 = sq.colStart(j);
        const p1 = sq.colEnd(j);
        var p = p0;
        while (p < p1) : (p += 1) s += sq.nzval[p] * x2[ix(sq.rowval[p]) - 1];
        res += @abs(s - b2[j - 1]);
    }
    try testing.expect(res < rguard());
}

test "full=true: R is m×n and reconstructs" {
    const allocator = testing.allocator;
    var a = try tall5x3(allocator);
    defer a.deinit(allocator);
    var f = try qrSupernodal(allocator, &a, .{ .full = true });
    defer f.deinit(allocator);
    try testing.expectEqual(@as(usize, 5), f.R.m);
    try testing.expectEqual(@as(usize, 3), f.R.n);
    const rec = try f.reconstructionResidual(allocator, &a);
    try testing.expect(rec < rguard());
}

test "threaded rank-revealing is bitwise identical to serial" {
    const allocator = testing.allocator;
    var a = try banded12x10(allocator);
    defer a.deinit(allocator);
    var f1 = try qrRankRevealing(allocator, &a, .{ .threads = 1 });
    defer f1.deinit(allocator);
    var f4 = try qrRankRevealing(allocator, &a, .{ .threads = 4 });
    defer f4.deinit(allocator);
    try testing.expectEqualSlices(Idx, f1.q, f4.q);
    try testing.expectEqualSlices(Real, f1.tau, f4.tau);
    try testing.expectEqualSlices(Idx, f1.V.colptr, f4.V.colptr);
    try testing.expectEqualSlices(Idx, f1.V.rowval, f4.V.rowval);
    try testing.expectEqualSlices(Real, f1.V.nzval, f4.V.nzval);
    try testing.expectEqualSlices(Idx, f1.R.colptr, f4.R.colptr);
    try testing.expectEqualSlices(Idx, f1.R.rowval, f4.R.rowval);
    try testing.expectEqualSlices(Real, f1.R.nzval, f4.R.nzval);
}

test "applyQ: Q followed by Qᴴ is the identity (non-trivial iprow)" {
    const allocator = testing.allocator;
    var a = try perm6x4(allocator);
    defer a.deinit(allocator);
    var f = try qrMultifrontal(allocator, &a, .{});
    defer f.deinit(allocator);
    const v = [_]Real{ 0.3, -1.2, 2.5, 0.7, -0.4, 1.1 };
    var w = v;
    try f.applyQ(allocator, &w, true); // w = Q v
    try f.applyQ(allocator, &w, false); // w = Qᴴ w
    for (v, w) |x, y| try testing.expect(@abs(x - y) < rguard());
}

test "error paths: wide matrix and bad CSC" {
    const allocator = testing.allocator;
    var wide = try buildCsc(allocator, 3, 4, &[_]u64{0}, &[_]u64{0}, &[_]Real{1});
    defer wide.deinit(allocator);
    try testing.expectError(error.DimensionMismatch, qrSymbolic(allocator, &wide));

    var a = try tridiag4(allocator);
    defer a.deinit(allocator);
    const save = a.colptr[2];
    a.colptr[2] = 99;
    try testing.expectError(error.BadMatrix, qrSymbolic(allocator, &a));
    a.colptr[2] = save;

    // solve dimension mismatch
    var f = try qrMultifrontal(allocator, &a, .{});
    defer f.deinit(allocator);
    var shortb = [_]Real{1};
    var x: [4]Real = @splat(0);
    try testing.expectError(error.DimensionMismatch, f.solve(allocator, &shortb, &x));
}

// ---------------------------------------------------------------------------
// Threading tests
// ---------------------------------------------------------------------------

/// Dense `m×n` CSC with deterministic entries (the chain etree gives one
/// frontal update per column, i.e. wide multifrontal fronts).
fn denseCsc(allocator: std.mem.Allocator, m: usize, n: usize, seed: u64) !Csc {
    const rows = try allocator.alloc(u64, m * n);
    defer allocator.free(rows);
    const cols = try allocator.alloc(u64, m * n);
    defer allocator.free(cols);
    const vals = try allocator.alloc(Real, m * n);
    defer allocator.free(vals);
    var state = seed;
    var t: usize = 0;
    var j: usize = 0;
    while (j < n) : (j += 1) {
        var i: usize = 0;
        while (i < m) : (i += 1) {
            state = state *% 6364136223846793005 +% 1442695040888963407;
            const rnd = @as(Real, @floatFromInt(state >> 11)) / 9007199254740992.0 - 0.5;
            rows[t] = i;
            cols[t] = j;
            vals[t] = rnd + (if (i == j) @as(Real, 2.0) else 0.0);
            t += 1;
        }
    }
    return buildCsc(allocator, m, n, rows, cols, vals);
}

fn expectFactorSame(a: *const Factor, b: *const Factor) !void {
    try std.testing.expectEqual(a.m, b.m);
    try std.testing.expectEqual(a.n, b.n);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(a.tau), std.mem.sliceAsBytes(b.tau));
    try std.testing.expectEqualSlices(Idx, a.V.colptr, b.V.colptr);
    try std.testing.expectEqualSlices(Idx, a.V.rowval, b.V.rowval);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(a.V.nzval), std.mem.sliceAsBytes(b.V.nzval));
    try std.testing.expectEqualSlices(Idx, a.R.colptr, b.R.colptr);
    try std.testing.expectEqualSlices(Idx, a.R.rowval, b.R.rowval);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(a.R.nzval), std.mem.sliceAsBytes(b.R.nzval));
    try std.testing.expectEqualSlices(Idx, a.iprow, b.iprow);
    try std.testing.expectEqualSlices(Idx, a.pinv, b.pinv);
}

test "multifrontal threading: frontal updates are bitwise identical" {
    const allocator = testing.allocator;
    const m = 128;
    const n = 80;
    var a = try denseCsc(allocator, m, n, 0x5EED1234);
    defer a.deinit(allocator);

    var st1 = Stats{};
    var f1 = try qrMultifrontal(allocator, &a, .{ .threads = 1, .stats = &st1 });
    defer f1.deinit(allocator);
    try testing.expectEqual(@as(u64, 0), st1.spawned_threads);

    var st4 = Stats{};
    var f4 = try qrMultifrontal(allocator, &a, .{ .threads = 4, .threaded_fronts = true, .stats = &st4 });
    defer f4.deinit(allocator);
    try testing.expect(st4.spawned_threads > 0);
    try expectFactorSame(&f4, &f1);

    // The threaded factor still reconstructs and is orthogonal.
    try testing.expect((try f4.reconstructionResidual(allocator, &a)) < rguard());
    try testing.expect((try f4.orthogonalityError(allocator)) < rguard());

    // Below the front gate (tiny tall matrix): no spawns even at threads = 4.
    var small = try tall5x3(allocator);
    defer small.deinit(allocator);
    var st_small = Stats{};
    var f_small = try qrMultifrontal(allocator, &small, .{ .threads = 4, .stats = &st_small });
    defer f_small.deinit(allocator);
    try testing.expectEqual(@as(u64, 0), st_small.spawned_threads);
}

test "applyQMat: threaded matrix apply is bitwise identical to serial" {
    const allocator = testing.allocator;
    const m = 128;
    const n = 80;
    const ncols = 8;
    var a = try denseCsc(allocator, m, n, 0x5EED5678);
    defer a.deinit(allocator);
    var f = try qrMultifrontal(allocator, &a, .{ .threads = 1 });
    defer f.deinit(allocator);

    const B0 = try allocator.alloc(Real, m * ncols);
    defer allocator.free(B0);
    var state: u64 = 0xF00DBA5E;
    for (B0) |*v| {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        v.* = @as(Real, @floatFromInt(state >> 11)) / 9007199254740992.0 - 0.5;
    }

    inline for (.{ true, false }) |rev| {
        // Serial reference: one `applyQ` call per column.
        const B_ref = try allocator.dupe(Real, B0);
        defer allocator.free(B_ref);
        var c: usize = 0;
        while (c < ncols) : (c += 1) {
            try f.applyQ(allocator, B_ref[c * m .. (c + 1) * m], rev);
        }

        const B1 = try allocator.dupe(Real, B0);
        defer allocator.free(B1);
        var st1 = Stats{};
        try f.applyQMat(allocator, B1, ncols, rev, 1, &st1);
        try testing.expectEqual(@as(u64, 0), st1.spawned_threads);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(B_ref), std.mem.sliceAsBytes(B1));

        const B4 = try allocator.dupe(Real, B0);
        defer allocator.free(B4);
        var st4 = Stats{};
        try f.applyQMat(allocator, B4, ncols, rev, 4, &st4);
        try testing.expect(st4.spawned_threads > 0);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(B_ref), std.mem.sliceAsBytes(B4));
    }

    // Gate: a single column never spawns (ncols < 2).
    const Bs = try allocator.dupe(Real, B0[0..m]);
    defer allocator.free(Bs);
    var stg = Stats{};
    try f.applyQMat(allocator, Bs, 1, true, 4, &stg);
    try testing.expectEqual(@as(u64, 0), stg.spawned_threads);
}

test "supernodal: compact-WY panel matches the sequential path" {
    const allocator = testing.allocator;
    var a = try banded12x10(allocator);
    defer a.deinit(allocator);

    var f0 = try qrSupernodal(allocator, &a, .{ .wy = false });
    defer f0.deinit(allocator);
    var f1 = try qrSupernodal(allocator, &a, .{
        .wy = true,
        .wy_nb = 8,
        .wy_min_work = 1,
    });
    defer f1.deinit(allocator);

    // The WY panel reassociates the frontal update, so compare numerically:
    // both factors must reconstruct A and agree on R within roundoff.
    try testing.expect(try f0.reconstructionResidual(allocator, &a) < rguard());
    try testing.expect(try f1.reconstructionResidual(allocator, &a) < rguard());
    const r0 = try denseR(&f0, allocator);
    defer allocator.free(r0);
    const r1 = try denseR(&f1, allocator);
    defer allocator.free(r1);
    var scale: Real = 0;
    for (r0) |v| scale = @max(scale, @abs(v));
    for (r0, r1) |x, y| {
        try testing.expect(@abs(x - y) <= 1e3 * rguard() * @max(scale, 1));
    }

    // Caller-owned workspace branch (reused across factorizations).
    var ws = try WyWorkspace.init(allocator, 8, 1);
    defer ws.deinit();
    var f2 = try qrSupernodal(allocator, &a, .{
        .wy = true,
        .wy_nb = 8,
        .wy_min_work = 1,
        .wy_ws = &ws,
    });
    defer f2.deinit(allocator);
    try testing.expect(try f2.reconstructionResidual(allocator, &a) < rguard());
}

test "compact-WY panel T factors H_1..H_b = I - V T V^T" {
    const allocator = testing.allocator;
    const m = 24;
    const b = 6;
    const x = try allocator.alloc(Real, m * b);
    defer allocator.free(x);
    var state: u64 = 0xFEED1234;
    for (x) |*v| {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        v.* = @as(Real, @floatFromInt(state >> 11)) / 9007199254740992.0 - 0.5;
    }
    // Generate b unit-diagonal Householder vectors from the dense columns and
    // apply them sequentially to a reference copy (the dense counterpart of
    // the supernodal frontal update).
    const ref = try allocator.alloc(Real, m * b);
    defer allocator.free(ref);
    @memcpy(ref, x);
    const tau = try allocator.alloc(Real, b + 1);
    defer allocator.free(tau);
    var k: usize = 0;
    while (k < b) : (k += 1) {
        const hh = householderAt(ref[k * m ..], k, m - 1);
        tau[k + 1] = hh.tau;
        var j: usize = k + 1;
        while (j < b) : (j += 1) {
            const col = ref[j * m .. (j + 1) * m];
            const v = ref[k * m .. (k + 1) * m];
            var s: Real = 0;
            var r: usize = k;
            while (r < m) : (r += 1) s += v[r] * col[r];
            s *= hh.tau;
            r = k;
            while (r < m) : (r += 1) col[r] -= v[r] * s;
        }
    }
    // V columns for the WY form: the factorized `ref` columns, with the R part
    // zeroed and the unit diagonal restored.
    @memcpy(x, ref);
    k = 0;
    while (k < b) : (k += 1) {
        var r: usize = 0;
        while (r < k) : (r += 1) x[k * m + r] = 0;
        x[k * m + k] = 1;
    }
    const ws = try allocator.alloc(WyWorkspace, 1);
    defer allocator.free(ws);
    ws[0] = try WyWorkspace.init(allocator, b, 1);
    defer ws[0].deinit();

    // `x` already holds the unit-diagonal reflector vectors; form T and apply.
    const T = try allocator.alloc(Real, b * b);
    defer allocator.free(T);
    @memset(T, 0);
    var kk: usize = 0;
    const xcopy = try allocator.dupe(Real, x);
    defer allocator.free(xcopy);
    wyPanelT(xcopy, m, 0, b, tau, 1, T);
    // (I - V T Vᵀ) must equal H_1...H_b: check on a dense probe.
    const probe = try allocator.alloc(Real, m);
    defer allocator.free(probe);
    const out_ref = try allocator.alloc(Real, m);
    defer allocator.free(out_ref);
    const out_wy = try allocator.alloc(Real, m);
    defer allocator.free(out_wy);
    state = 0x1122334455667788;
    for (probe) |*v| {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        v.* = @as(Real, @floatFromInt(state >> 11)) / 9007199254740992.0 - 0.5;
    }
    @memcpy(out_ref, probe);
    // Sequential application of the true reflectors (left-to-right).
    kk = 0;
    while (kk < b) : (kk += 1) {
        var s: Real = 0;
        var r: usize = kk;
        while (r < m) : (r += 1) s += xcopy[kk * m + r] * out_ref[r];
        s *= tau[kk + 1];
        r = kk;
        while (r < m) : (r += 1) out_ref[r] -= xcopy[kk * m + r] * s;
    }
    // WY application to the probe: C = probe as a 1-column trailing block.
    const front = try allocator.alloc(Real, m * (b + 1));
    defer allocator.free(front);
    @memcpy(front[0 .. m * b], xcopy);
    @memcpy(front[m * b ..][0..m], probe);
    try wyApply(&ws[0], front, m, b + 1, 0, b, tau, 1, 1);
    @memcpy(out_wy, front[m * b ..][0..m]);
    for (out_ref, out_wy) |p, q| {
        try testing.expect(@abs(p - q) <= 1e3 * rguard() * @max(@abs(p), 1));
    }
}
