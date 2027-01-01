//! qr_core.zig -- Householder QR and LQ core (WS7).
//!
//! Clean-room: this module was implemented from the user's own Jabr Julia
//! sources (`Jabr/Direct/qr/{householder,simplicial,dense,lq,
//! qoperator}.jl`, which are the user's code, and the `_permute_columns`
//! helper in `Direct/Direct.jl`) plus published algorithms:
//!
//!   * G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed.,
//!     Sec. 5.2 (Householder QR, implicit Q operator, least-squares solve).
//!   * A. George and M. T. Heath, "Solution of sparse linear least squares
//!     problems using Givens rotations", Linear Algebra Appl. 34 (1980)
//!     (left-looking sparse Householder structure and update).
//!   * T. A. Davis, *Direct Methods for Sparse Linear Systems*, Ch. 5.
//!
//! No copyleft source was read, copied, translated, or adapted.
//!
//! Conventions
//! -----------
//! * All in-memory indices in this module are **0-based** (`colptr[0] == 0`).
//!   The CLI converts only at the file boundary; the on-disk dumps are the
//!   same 0-based little-endian words as `src/io.zig` writes.
//! * The column permutation `q` is stored so that `Aq[:, k] == A[:, q[k]]`
//!   (`q` and its inverse `iq` are both kept; `iq[q[k]] == k`).
//! * `Options.perm` is an optional 0-based explicit column permutation
//!   (`p[new] = old`, length `n`, validated by `checkPermutation`); when
//!   present it takes precedence over `Options.ordering` everywhere
//!   (`resolvePerm`, `qr`, `qrWide`, `lqOptions`). `Ordering.perm` means
//!   "caller must supply `Options.perm`" and returns `error.MissingPermutation`
//!   otherwise. Rank-revealing dense/structured entry points take the initial
//!   order through their callers (the C ABI composes `initial_perm ∘ pivot`).
//! * `V` is CSC (`m x n`) with the unit diagonal stored explicitly
//!   (`V[k, k] == 1`); `R` is CSC upper triangular (`n x n`, or `m x n` when
//!   `full`, matching the the Julia `QrFactor` layout).
//! * The Householder convention is exactly the Julia implementation's `householder!`:
//!   `H = I - tau v v^T`, `v[k] = 1`, `H x = sigma e_k`, with
//!   `sigma = -(alpha/|alpha|) * ||x||` (and `sigma = +||x||` when the pivot
//!   `alpha` is exactly zero), `tau = 2 / (1 + ||v_tail||^2)`.
//!
//! Type parameterization
//! ---------------------
//! Stored values use the configured `types.Real`; every stored index array
//! (CSC `colptr`/`rowval`, the `V`/`R` factors, `q`/`iq`/`iprow` and explicit
//! permutations) uses the configured `types.Index`. Loop counters, the
//! ephemeral symbolic `Reach` scratch, and the support lists passed to the
//! Householder generator stay `usize`. The aliases `Real`/`Idx` are
//! re-exported for drivers; `types.Index` is signed, so stored indices are
//! converted to slice positions at the point of use.
//!
//! SIMD
//! ----
//! `applyReflectorDense`/`dotDense`/`axpyDense` are 4-wide `@Vector(4, Real)`
//! kernels; `sparseApply` splits a CSC reflector column into maximal
//! **contiguous row runs** and dispatches each run of length >= 4 to the same
//! kernels (short or scattered runs stay scalar). This is the "panel apply
//! where contiguous" requirement: the dense-backed reflector columns (dense
//! method) are one contiguous run, and banded sparse factors have long runs.

const std = @import("std");
const types = @import("types.zig");
const matrices = @import("matrices.zig");
const ord_extra = @import("ord_extra.zig");
const blas3 = @import("blas3.zig");
const dense_core = @import("dense_core.zig");
const supernodal = @import("supernodal.zig");
const spin_pool = @import("spin_pool.zig");

/// Process-warm arenas for returned QR/LQ factor arrays on the C-allocator
/// path. A live factor holds its arena until `deinit`; concurrent factors get
/// a fresh arena. Non-C allocators bypass the pools and keep exact per-slice
/// ownership/free so `std.testing.allocator` accounting is unchanged.
var g_qr_factor_pool: supernodal.ArenaPool = .{};
var g_lq_factor_pool: supernodal.ArenaPool = .{};

const FactorArena = struct {
    caller: std.mem.Allocator,
    pool: *supernodal.ArenaPool,
    arena: ?std.heap.ArenaAllocator = null,
    moved: bool = false,

    fn init(caller: std.mem.Allocator, pool: *supernodal.ArenaPool) FactorArena {
        if (!supernodal.RealPool.isCAllocator(caller)) return .{ .caller = caller, .pool = pool };
        return .{ .caller = caller, .pool = pool, .arena = pool.acquire(caller, true) };
    }

    fn alloc(self: *FactorArena) std.mem.Allocator {
        if (self.arena) |*a| return a.allocator();
        return self.caller;
    }

    fn releaseOnError(self: *FactorArena) void {
        if (self.moved) return;
        if (self.arena) |*a| {
            self.pool.release(a, true);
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

/// Native BLAS-3 core used by the supernodal compact-WY trailing updates.
const Blas = blas3.Blas3(Real);

/// Configured value type (`types.Real`) used by every value array and by the
/// rank-revealing tolerance.
pub const Real = types.Real;

/// Configured index type (`types.Index`) used by sparse CSC storage, the
/// `V`/`R` factors and the `q`/`iq`/`iprow` permutations.
pub const Idx = types.Index;

/// A configured `Idx` value as a slice position (all stored indices are
/// non-negative; the configured `Idx` is signed while Zig slice positions are
/// `usize`).
inline fn ix(j: Idx) usize {
    return @intCast(j);
}

/// SIMD lane count for the dense Householder kernels (AVX2 baseline).
pub const VL = 4;
const Vec = @Vector(VL, Real);

/// Borrowed 0-based CSC matrix view.
pub const Csc = struct {
    /// Number of rows.
    m: usize,
    /// Number of columns.
    n: usize,
    /// Column pointers, length `n + 1`, `colptr[0] == 0`.
    colptr: []const Idx,
    /// Row indices, length `nnz`, ascending inside every column.
    rowval: []const Idx,
    /// Values aligned with `rowval`.
    nzval: []const Real,

    pub fn nnz(self: Csc) usize {
        return self.rowval.len;
    }
};

/// Owned CSC matrix (returned by the permutation/transpose helpers).
pub const OwnedCsc = struct {
    allocator: std.mem.Allocator,
    m: usize,
    n: usize,
    colptr: []Idx,
    rowval: []Idx,
    nzval: []Real,

    pub fn deinit(self: *OwnedCsc) void {
        self.allocator.free(self.colptr);
        self.allocator.free(self.rowval);
        self.allocator.free(self.nzval);
        self.* = undefined;
    }

    pub fn view(self: *const OwnedCsc) Csc {
        return .{
            .m = self.m,
            .n = self.n,
            .colptr = self.colptr,
            .rowval = self.rowval,
            .nzval = self.nzval,
        };
    }
};

/// QR backend selection (the Julia `qr(...; method = ...)`). `auto` mirrors the Julia implementation's
/// density choice: `dense` when the stored pattern is at least half full
/// (`nnz >= m·n/2`), `simplicial` otherwise.
pub const Method = enum { simplicial, supernodal, dense, auto };

/// Column ordering selection. `colamd` is the fill-reducing hook (AMD on the
/// column-intersection graph, `Direct/ordering/colamd.jl`).
pub const Ordering = enum { natural, perm, colamd };

/// Householder reflection result.
pub const Householder = struct {
    /// Diagonal entry of `R` (`sigma`); the returned `v` has `v[k] = 1`.
    sigma: Real,
    /// Reflection scalar (`tau`); `tau == 0` marks a structurally empty tail.
    tau: Real,
};

// ---------------------------------------------------------------------------
// Householder generation (the Julia convention)
// ---------------------------------------------------------------------------

/// Overflow/underflow-safe Euclidean norm (two-pass max scaling).
fn scaledNorm2(v: []const Real) Real {
    var scale: Real = 0;
    for (v) |x| {
        const ax = @abs(x);
        if (std.math.isNan(ax)) return ax;
        if (ax > scale) scale = ax;
    }
    if (scale == 0) return 0;
    if (!std.math.isFinite(scale)) return scale;
    const inv = 1 / scale;
    var s: Real = 0;
    for (v) |x| {
        const y = x * inv;
        s = @mulAdd(Real, y, y, s);
    }
    return scale * @sqrt(s);
}

fn scaledNormSupport(x: []const Real, sup: []const usize) Real {
    var scale: Real = 0;
    for (sup) |r| {
        const ax = @abs(x[r]);
        if (std.math.isNan(ax)) return ax;
        if (ax > scale) scale = ax;
    }
    if (scale == 0) return 0;
    if (!std.math.isFinite(scale)) return scale;
    const inv = 1 / scale;
    var s: Real = 0;
    for (sup) |r| {
        const y = x[r] * inv;
        s = @mulAdd(Real, y, y, s);
    }
    return scale * @sqrt(s);
}

/// In-place Householder reflection of `x[a..b]` (Julia `householder!(x, a, b)`,
/// 0-based here): computes `H = I - tau v v^T`, `v[a] = 1`, with
/// `H x[a:b] = sigma e_1`. The tail `x[a+1..b]` is overwritten with `v`.
pub fn householder(x: []Real, a: usize, b: usize) Householder {
    std.debug.assert(a < b and b <= x.len);
    const nrm = scaledNorm2(x[a..b]);
    if (nrm == 0) {
        x[a] = 1;
        return .{ .sigma = 0, .tau = 0 };
    }
    const alpha = x[a];
    const sigma = if (alpha == 0) nrm else -(alpha / @abs(alpha)) * nrm;
    const beta = alpha - sigma;
    x[a] = 1;
    var vv: Real = 1;
    for (x[a + 1 .. b]) |*v| {
        const y = v.* / beta;
        v.* = y;
        vv += y * y;
    }
    return .{ .sigma = sigma, .tau = 2 / vv };
}

/// Support-aware Householder reflection: identical to `householder(x, k, x.len)`
/// when the entries of `x[k..]` outside the sorted support `sup` (which must
/// contain `k` and only rows >= `k`) are structurally zero.
pub fn householderSupport(x: []Real, k: usize, sup: []const usize) Householder {
    const nrm = scaledNormSupport(x, sup);
    if (nrm == 0) {
        x[k] = 1;
        return .{ .sigma = 0, .tau = 0 };
    }
    const alpha = x[k];
    const sigma = if (alpha == 0) nrm else -(alpha / @abs(alpha)) * nrm;
    const beta = alpha - sigma;
    x[k] = 1;
    for (sup) |r| {
        if (r > k) x[r] /= beta;
    }
    var vv: Real = 1;
    for (sup) |r| {
        if (r > k) vv += x[r] * x[r];
    }
    return .{ .sigma = sigma, .tau = 2 / vv };
}

// ---------------------------------------------------------------------------
// SIMD kernels and reflector application
// ---------------------------------------------------------------------------

inline fn permIsIdentity(p: []const Idx) bool {
    for (p, 0..) |v, k| {
        if (ix(v) != k) return false;
    }
    return true;
}

/// Dot product with a 4-wide SIMD accumulator and a scalar tail.
pub inline fn dotDense(noalias v: []const Real, noalias y: []const Real) Real {
    std.debug.assert(v.len == y.len);
    var acc0: Vec = @splat(0);
    var acc1: Vec = @splat(0);
    var i: usize = 0;
    if (v.len >= 2 * VL) {
        while (i + 2 * VL <= v.len) : (i += 2 * VL) {
            const a0: Vec = v[i..][0..VL].*;
            const b0: Vec = y[i..][0..VL].*;
            acc0 = @mulAdd(Vec, a0, b0, acc0);
            const a1: Vec = v[i + VL ..][0..VL].*;
            const b1: Vec = y[i + VL ..][0..VL].*;
            acc1 = @mulAdd(Vec, a1, b1, acc1);
        }
    }
    while (i + VL <= v.len) : (i += VL) {
        const a: Vec = v[i..][0..VL].*;
        const b: Vec = y[i..][0..VL].*;
        acc0 += a * b;
    }
    var s = @reduce(.Add, acc0 + acc1);
    while (i < v.len) : (i += 1) s += v[i] * y[i];
    return s;
}

/// `y -= s * v` with a 4-wide SIMD main loop and a scalar tail.
pub inline fn axpyDense(noalias y: []Real, noalias v: []const Real, s: Real) void {
    std.debug.assert(y.len == v.len);
    var i: usize = 0;
    if (y.len >= 2 * VL) {
        const sv: Vec = @splat(-s);
        while (i + 2 * VL <= y.len) : (i += 2 * VL) {
            const yv0: Vec = y[i..][0..VL].*;
            const vv0: Vec = v[i..][0..VL].*;
            const yv1: Vec = y[i + VL ..][0..VL].*;
            const vv1: Vec = v[i + VL ..][0..VL].*;
            const out0: [VL]Real = @mulAdd(Vec, sv, vv0, yv0);
            const out1: [VL]Real = @mulAdd(Vec, sv, vv1, yv1);
            y[i..][0..VL].* = out0;
            y[i + VL ..][0..VL].* = out1;
        }
    }
    const sv = @as(Vec, @splat(s));
    while (i + VL <= y.len) : (i += VL) {
        var yv: Vec = y[i..][0..VL].*;
        const vv: Vec = v[i..][0..VL].*;
        yv -= sv * vv;
        const out: [VL]Real = yv;
        y[i..][0..VL].* = out;
    }
    while (i < y.len) : (i += 1) y[i] -= s * v[i];
}

/// Apply a contiguous Householder reflector to `y`: `y -= tau * (v^T y) v`.
/// `v[0] == 1` and `y.len == v.len` (the tails are aligned).
pub fn applyReflectorDense(tau: Real, noalias v: []const Real, noalias y: []Real) void {
    const s = tau * dotDense(v, y);
    axpyDense(y, v, s);
}

/// Dot product over a maximal contiguous run `vi[p..] == vi[p] + i`.
inline fn dotRun(vi: []const Idx, noalias vx: []const Real, noalias y: []const Real) Real {
    std.debug.assert(vi.len == vx.len and vi.len > 0);
    const base = ix(vi[0]);
    if (vi.len <= 2 * VL) {
        // Scattered/short runs dominate sparse Q factors; avoid the vector
        // setup/reduction overhead on short runs.
        var s: Real = 0;
        for (vx, 0..) |v, i| s += v * y[base + i];
        return s;
    }
    var acc: Vec = @splat(0);
    var i: usize = 0;
    while (i + VL <= vi.len) : (i += VL) {
        const a: Vec = vx[i..][0..VL].*;
        const b: Vec = y[base + i ..][0..VL].*;
        acc += a * b;
    }
    var s = @reduce(.Add, acc);
    while (i < vi.len) : (i += 1) s += vx[i] * y[base + i];
    return s;
}

/// `y[run] -= s * vx` over a maximal contiguous run.
inline fn axpyRun(vi: []const Idx, noalias vx: []const Real, s: Real, noalias y: []Real) void {
    std.debug.assert(vi.len == vx.len and vi.len > 0);
    const base = ix(vi[0]);
    if (vi.len <= 2 * VL) {
        for (vx, 0..) |v, i| y[base + i] -= s * v;
        return;
    }
    const sv: Vec = @splat(s);
    var i: usize = 0;
    while (i + VL <= vi.len) : (i += VL) {
        var yv: Vec = y[base + i ..][0..VL].*;
        const vv: Vec = vx[i..][0..VL].*;
        yv -= sv * vv;
        const out: [VL]Real = yv;
        y[base + i ..][0..VL].* = out;
    }
    while (i < vi.len) : (i += 1) y[base + i] -= s * vx[i];
}

/// Apply one sparse Householder column (`vi`/`vx` of a CSC reflector) to `y`,
/// vectorizing contiguous row spans and falling back to scalar scatter for
/// gapped supports. Inlined so the per-reflector call overhead does not
/// dominate small-factor solves.
inline fn sparseApply(vi: []const Idx, noalias vx: []const Real, tau: Real, noalias y: []Real) void {
    if (vi.len == 0 or tau == 0) return;
    const base = ix(vi[0]);
    const last = ix(vi[vi.len - 1]);
    if (last >= base and last - base + 1 == vi.len) {
        var s = dotRun(vi, vx, y);
        s *= tau;
        if (s != 0) axpyRun(vi, vx, s, y);
        return;
    }
    // Gapped support: every gap would split the contiguous runs, and the
    // run-dispatch overhead exceeds the two-pass scalar reflector kernel.
    var s: Real = 0;
    for (vi, vx) |r, v| s += v * y[ix(r)];
    s *= tau;
    if (s != 0) {
        for (vi, vx) |r, v| y[ix(r)] -= v * s;
    }
}

// ---------------------------------------------------------------------------
// QR factor
// ---------------------------------------------------------------------------

/// Householder QR factor of an `m x n` matrix (`m >= n`), mirroring the Julia implementation's
/// `QrFactor`: `Aq = Q R`, `Q = H_0 H_1 ... H_{n-1}`, `H_k = I - tau[k] v_k v_k^T`.
pub const QrFactor = struct {
    allocator: std.mem.Allocator,
    m: usize,
    n: usize,
    /// `full` declares `R` as `m x n` (the stored values are unchanged).
    full: bool,
    /// `true` for the dense backend (V/R are packed dense-backed CSC).
    dense_storage: bool,
    /// V CSC, length `n + 1`, unit diagonal stored explicitly.
    vp: []Idx,
    vi: []Idx,
    vx: []Real,
    /// R CSC upper (n x n, or declared m x n when `full`).
    rp: []Idx,
    ri: []Idx,
    rx: []Real,
    /// Reflection scalars.
    tau: []Real,
    /// Column permutation: `Aq[:, k] = A[:, q[k]]` (0-based).
    q: []Idx,
    /// Inverse permutation.
    iq: []Idx,
    /// V-space row permutation: `iprow[p]` is the original row at V-space
    /// position `p` (identity for the dense backend; the qr_pinv row
    /// permutation for the simplicial backend).
    iprow: []Idx,
    /// Scratch buffer (length `m`) used to apply the row permutation around
    /// the in-place Householder sweep without per-call allocation.
    work: []Real,
    /// Rank-revealing tolerance (`0` = exact rank).
    rtol: Real,
    /// Rank-revealing column pivoting flag (never set by these backends).
    rank_revealing: bool,
    /// Original allocation lengths for `ri`/`rx` when they were trimmed in
    /// place after R compaction (0 = use the slice length).
    ri_alloc_len: usize = 0,
    rx_alloc_len: usize = 0,
    /// Cached permutation identity flags for the solve gather/scatter fast paths.
    q_identity: bool = false,
    iprow_identity: bool = false,
    /// Dense backend only: `vi`/`ri` point at immutable row-pattern buffers
    /// shared across dense factorizations (not owned by this factor).
    dense_vi_shared: bool = false,
    dense_ri_shared: bool = false,
    /// Pooled backing arena for all owned factor arrays on the C-allocator
    /// path (null for non-C allocators and non-pooled internal factors, which
    /// own/free each slice individually).
    arena: ?std.heap.ArenaAllocator = null,
    /// Pool that owns `arena` when it came from another module's retained
    /// arena (null = `g_qr_factor_pool`). Keeps structured factors adopted by
    /// the C ABI returning their arena to the originating pool.
    arena_pool: ?*supernodal.ArenaPool = null,

    pub fn deinit(self: *QrFactor) void {
        if (self.arena) |*a| {
            const pool = self.arena_pool orelse &g_qr_factor_pool;
            pool.release(a, true);
            self.* = undefined;
            return;
        }
        self.allocator.free(self.vp);
        if (!self.dense_vi_shared) self.allocator.free(self.vi);
        self.allocator.free(self.vx);
        self.allocator.free(self.rp);
        if (self.dense_ri_shared) {
            // Shared dense row pattern; not owned.
        } else if (self.ri_alloc_len != 0) {
            self.allocator.free(self.ri.ptr[0..self.ri_alloc_len]);
        } else {
            self.allocator.free(self.ri);
        }
        if (self.rx_alloc_len != 0) {
            self.allocator.free(self.rx.ptr[0..self.rx_alloc_len]);
        } else {
            self.allocator.free(self.rx);
        }
        self.allocator.free(self.tau);
        self.allocator.free(self.q);
        self.allocator.free(self.iq);
        self.allocator.free(self.iprow);
        self.allocator.free(self.work);
        self.* = undefined;
    }

    /// Nonzeros stored in V plus nonzeros stored in R (the Julia `factor_nnz`).
    pub fn factorNnz(self: *const QrFactor) usize {
        return self.vi.len + self.ri.len;
    }

    /// Diagonal entry `R[j, j]` (present in both backends; 0 if numerically
    /// dropped, which the pure structural simplicial storage never does).
    pub fn diagonal(self: *const QrFactor, j: usize) Real {
        const p0 = ix(self.rp[j]);
        const p1 = ix(self.rp[j + 1]);
        if (self.dense_storage) {
            if (p1 > p0) return self.rx[p1 - 1];
            return 0;
        }
        // Sorted columns store the upper-triangular diagonal as the last entry.
        if (p1 > p0 and self.ri[p1 - 1] == j) return self.rx[p1 - 1];
        return self.rEntry(j, j);
    }

    /// `R[i, j]` (0 when structurally absent).
    pub fn rEntry(self: *const QrFactor, i: usize, j: usize) Real {
        const p0 = ix(self.rp[j]);
        const p1 = ix(self.rp[j + 1]);
        if (self.dense_storage) {
            if (i <= j and p0 + i < p1) return self.rx[p0 + i];
            return 0;
        }
        for (self.ri[p0..p1], p0..) |row, p| {
            if (row == i) return self.rx[p];
        }
        return 0;
    }

    /// Rank-revealing threshold `rtol * max_j |R[j,j]|` (`0` when `rtol <= 0`),
    /// matching the Julia `_qr_rthresh`.
    pub fn threshold(self: *const QrFactor) Real {
        if (self.rtol <= 0) return 0;
        var dmax: Real = 0;
        for (0..self.n) |j| {
            const a = @abs(self.diagonal(j));
            if (a > dmax) dmax = a;
        }
        return self.rtol * dmax;
    }

    /// Numerical rank: number of `|R[j,j]| > rtol * max|diag(R)|` entries
    /// (the Julia `rank(::QrFactor)`); exact for `rtol = 0`.
    pub fn rank(self: *const QrFactor) usize {
        const th = self.threshold();
        var r: usize = 0;
        for (0..self.n) |j| {
            if (@abs(self.diagonal(j)) > th) r += 1;
        }
        return r;
    }
};

/// Fast elimination-tree symbolic reach of the sparse QR of `A[:, q]`
/// (George & Heath 1980; Liu 1990; Davis 2006). `reach[k]` is the ascending
/// list of earlier Householder columns whose reflection reaches column `k`
/// (the structural nonzeros of row `k` of `R` below the diagonal);
/// `colcount[k] = 1 + reach[k].len`; `parent` is the column etree of AᴴA.
pub const Reach = struct {
    allocator: std.mem.Allocator,
    reach: []std.ArrayList(usize),
    colcount: []usize,
    parent: []i64,

    pub fn deinit(self: *Reach) void {
        for (self.reach) |*l| l.deinit(self.allocator);
        self.allocator.free(self.reach);
        self.allocator.free(self.colcount);
        self.allocator.free(self.parent);
        self.* = undefined;
    }
};

pub const ReachCounts = struct {
    allocator: std.mem.Allocator,
    parent: []i64,
    colcount: []usize,
    ccL: []usize,

    pub fn deinit(self: *ReachCounts) void {
        self.allocator.free(self.parent);
        self.allocator.free(self.colcount);
        self.allocator.free(self.ccL);
        self.* = undefined;
    }
};

/// Bounded thread-safe pattern-keyed cache for COLAMD column permutations
/// and count-only QR symbolic analyses. Repeated factorizations of the same
/// sparsity pattern (time stepping, nonlinear iterations, optimization loops)
/// otherwise rerun the graph ordering and etree/count passes on every call.
const QrPermCacheEntry = struct {
    m: usize,
    n: usize,
    nnz: usize,
    hash: u64,
    colptr: []Idx,
    rowval: []Idx,
    q: []Idx,

    fn deinit(self: *QrPermCacheEntry) void {
        const ca = @import("alloc.zig").smp;
        ca.free(self.colptr);
        ca.free(self.rowval);
        ca.free(self.q);
        ca.destroy(self);
    }
};

var qr_perm_cache: [2]?*QrPermCacheEntry = .{ null, null };
var qr_perm_cache_next: usize = 0;

const QrCountsCacheEntry = struct {
    m: usize,
    n: usize,
    nnz: usize,
    hash: u64,
    colptr: []Idx,
    rowval: []Idx,
    q: []Idx,
    parent: []i64,
    colcount: []usize,
    ccL: []usize,

    fn deinit(self: *QrCountsCacheEntry) void {
        const ca = @import("alloc.zig").smp;
        ca.free(self.colptr);
        ca.free(self.rowval);
        ca.free(self.q);
        ca.free(self.parent);
        ca.free(self.colcount);
        ca.free(self.ccL);
        ca.destroy(self);
    }
};

var qr_counts_cache: [2]?*QrCountsCacheEntry = .{ null, null };
var qr_counts_cache_next: usize = 0;
var qr_cache_lock: std.atomic.Mutex = .unlocked;

fn lockQrCache() void {
    while (!qr_cache_lock.tryLock()) std.atomic.spinLoopHint();
}

fn unlockQrCache() void {
    qr_cache_lock.unlock();
}

fn qrPatternHash(m: usize, n: usize, nnz: usize, colptr: []const Idx, rowval: []const Idx, q: ?[]const Idx) u64 {
    var h = std.hash.Wyhash.init(0x517cc1b727220a95);
    h.update(std.mem.sliceAsBytes(colptr));
    h.update(std.mem.sliceAsBytes(rowval));
    if (q) |qq| h.update(std.mem.sliceAsBytes(qq));
    h.update(std.mem.asBytes(&m));
    h.update(std.mem.asBytes(&n));
    h.update(std.mem.asBytes(&nnz));
    return h.final();
}

fn lookupQrPermCache(allocator: std.mem.Allocator, a: Csc, hash: u64) !?[]Idx {
    if (a.colptr.len != a.n + 1 or a.rowval.len != a.nnz()) return null;
    lockQrCache();
    defer unlockQrCache();
    for (qr_perm_cache) |maybe| {
        const e = maybe orelse continue;
        if (e.m != a.m or e.n != a.n or e.nnz != a.nnz() or e.hash != hash) continue;
        if (!std.mem.eql(Idx, e.colptr, a.colptr)) continue;
        if (!std.mem.eql(Idx, e.rowval, a.rowval)) continue;
        return try allocator.dupe(Idx, e.q);
    }
    return null;
}

fn storeQrPermCache(a: Csc, q: []const Idx, hash: u64) void {
    const ca = @import("alloc.zig").smp;
    const e = ca.create(QrPermCacheEntry) catch return;
    e.* = .{
        .m = a.m,
        .n = a.n,
        .nnz = a.nnz(),
        .hash = hash,
        .colptr = &.{},
        .rowval = &.{},
        .q = &.{},
    };
    e.colptr = ca.dupe(Idx, a.colptr) catch {
        e.deinit();
        return;
    };
    e.rowval = ca.dupe(Idx, a.rowval) catch {
        e.deinit();
        return;
    };
    e.q = ca.dupe(Idx, q) catch {
        e.deinit();
        return;
    };
    lockQrCache();
    const slot = qr_perm_cache_next % qr_perm_cache.len;
    qr_perm_cache_next += 1;
    const old = qr_perm_cache[slot];
    qr_perm_cache[slot] = e;
    unlockQrCache();
    if (old) |oe| oe.deinit();
}

fn lookupQrCountsCache(
    allocator: std.mem.Allocator,
    a: Csc,
    q: []const Idx,
    hash: u64,
) !?ReachCounts {
    if (a.colptr.len != a.n + 1 or a.rowval.len != a.nnz() or q.len != a.n) return null;
    lockQrCache();
    defer unlockQrCache();
    for (qr_counts_cache) |maybe| {
        const e = maybe orelse continue;
        if (e.m != a.m or e.n != a.n or e.nnz != a.nnz() or e.hash != hash) continue;
        if (!std.mem.eql(Idx, e.colptr, a.colptr)) continue;
        if (!std.mem.eql(Idx, e.rowval, a.rowval)) continue;
        if (!std.mem.eql(Idx, e.q, q)) continue;
        const parent = try allocator.dupe(i64, e.parent);
        errdefer allocator.free(parent);
        const colcount = try allocator.dupe(usize, e.colcount);
        errdefer allocator.free(colcount);
        const ccL = try allocator.dupe(usize, e.ccL);
        return .{ .allocator = allocator, .parent = parent, .colcount = colcount, .ccL = ccL };
    }
    return null;
}

fn storeQrCountsCache(a: Csc, q: []const Idx, parent: []const i64, colcount: []const usize, ccL: []const usize, hash: u64) void {
    const ca = @import("alloc.zig").smp;
    const e = ca.create(QrCountsCacheEntry) catch return;
    e.* = .{
        .m = a.m,
        .n = a.n,
        .nnz = a.nnz(),
        .hash = hash,
        .colptr = &.{},
        .rowval = &.{},
        .q = &.{},
        .parent = &.{},
        .colcount = &.{},
        .ccL = &.{},
    };
    e.colptr = ca.dupe(Idx, a.colptr) catch {
        e.deinit();
        return;
    };
    e.rowval = ca.dupe(Idx, a.rowval) catch {
        e.deinit();
        return;
    };
    e.q = ca.dupe(Idx, q) catch {
        e.deinit();
        return;
    };
    e.parent = ca.dupe(i64, parent) catch {
        e.deinit();
        return;
    };
    e.colcount = ca.dupe(usize, colcount) catch {
        e.deinit();
        return;
    };
    e.ccL = ca.dupe(usize, ccL) catch {
        e.deinit();
        return;
    };
    lockQrCache();
    const slot = qr_counts_cache_next % qr_counts_cache.len;
    qr_counts_cache_next += 1;
    const old = qr_counts_cache[slot];
    qr_counts_cache[slot] = e;
    unlockQrCache();
    if (old) |oe| oe.deinit();
}

/// Count-only symbolic QR phase (port of Julia's `qr_etree_counts`): computes
/// the column elimination tree of AᴴA, the R column counts and the lower
/// Cholesky column counts `ccL` in one pass without allocating or sorting the
/// per-column reach lists. The supernodal backend only needs these counts.
fn qrCountsOnly(allocator: std.mem.Allocator, a: Csc, q: []const Idx) !ReachCounts {
    const m = a.m;
    const n = a.n;
    const U = u32;
    const NONE: U = std.math.maxInt(U);
    if (n >= NONE or m >= NONE) return error.SizeOverflow;
    const chash = qrPatternHash(m, n, a.nnz(), a.colptr, a.rowval, q);
    if (try lookupQrCountsCache(allocator, a, q, chash)) |hit| return hit;
    const parent = try allocator.alloc(i64, n);
    errdefer allocator.free(parent);
    const ancestor = try allocator.alloc(U, n);
    defer allocator.free(ancestor);
    const prev = try allocator.alloc(U, m);
    defer allocator.free(prev);
    const firstcol = try allocator.alloc(U, m);
    defer allocator.free(firstcol);
    @memset(parent, -1);
    @memset(ancestor, NONE);
    @memset(prev, NONE);
    @memset(firstcol, NONE);

    for (0..n) |k| {
        const src = ix(q[k]);
        const ku: U = @intCast(k);
        for (ix(a.colptr[src])..ix(a.colptr[src + 1])) |p| {
            const r = ix(a.rowval[p]);
            if (firstcol[r] == NONE) firstcol[r] = ku;
            var i = prev[r];
            while (i != NONE and i < ku) {
                const inext = ancestor[i];
                ancestor[i] = ku;
                if (inext == NONE) parent[i] = @intCast(k);
                i = inext;
            }
            prev[r] = ku;
        }
    }

    const colcount = try allocator.alloc(usize, n);
    errdefer allocator.free(colcount);
    const ccL = try allocator.alloc(usize, n);
    errdefer allocator.free(ccL);
    @memset(colcount, 1);
    @memset(ccL, 1);
    const mark = try allocator.alloc(U, n);
    defer allocator.free(mark);
    @memset(mark, NONE);

    for (0..n) |k| {
        const src = ix(q[k]);
        const ku: U = @intCast(k);
        var cnt: usize = 0;
        for (ix(a.colptr[src])..ix(a.colptr[src + 1])) |p| {
            const r = ix(a.rowval[p]);
            var j = firstcol[r];
            while (j != NONE and j < ku and mark[j] != ku) {
                mark[j] = ku;
                cnt += 1;
                ccL[j] += 1;
                const pj = parent[j];
                if (pj < 0) break;
                j = @intCast(pj);
            }
        }
        colcount[k] += cnt;
    }

    storeQrCountsCache(a, q, parent, colcount, ccL, chash);
    return .{ .allocator = allocator, .parent = parent, .colcount = colcount, .ccL = ccL };
}

pub fn qrReach(allocator: std.mem.Allocator, a: Csc, q: []const Idx) !Reach {
    const m = a.m;
    const n = a.n;
    const parent = try allocator.alloc(i64, n);
    errdefer allocator.free(parent);
    const sh_ancestor = try ShiftedSlice(i64).alloc(allocator, n, 1);
    defer sh_ancestor.free(allocator);
    const ancestor = sh_ancestor.slice;
    const sh_prev = try ShiftedSlice(i64).alloc(allocator, m, 2);
    defer sh_prev.free(allocator);
    const prev = sh_prev.slice;
    @memset(parent, -1);
    @memset(ancestor, -1);
    @memset(prev, -1);

    // Column etree of AᴴA for the column order q (Liu 1990 path compression).
    for (0..n) |k| {
        const src = ix(q[k]);
        for (ix(a.colptr[src])..ix(a.colptr[src + 1])) |p| {
            const r = ix(a.rowval[p]);
            var i = prev[r];
            while (i != -1 and i < @as(i64, @intCast(k))) {
                const inext = ancestor[@intCast(i)];
                ancestor[@intCast(i)] = @intCast(k);
                if (inext == -1) parent[@intCast(i)] = @intCast(k);
                i = inext;
            }
            prev[r] = @intCast(k);
        }
    }

    const sh_firstcol = try ShiftedSlice(i64).alloc(allocator, m, 3);
    defer sh_firstcol.free(allocator);
    const firstcol = sh_firstcol.slice;
    @memset(firstcol, -1);
    for (0..n) |k| {
        const src = ix(q[k]);
        for (ix(a.colptr[src])..ix(a.colptr[src + 1])) |p| {
            const r = ix(a.rowval[p]);
            if (firstcol[r] == -1) firstcol[r] = @intCast(k);
        }
    }

    const reach = try allocator.alloc(std.ArrayList(usize), n);
    errdefer allocator.free(reach);
    for (reach) |*l| l.* = .empty;
    errdefer {
        for (reach) |*l| l.deinit(allocator);
    }
    const colcount = try allocator.alloc(usize, n);
    errdefer allocator.free(colcount);
    const sh_mark = try ShiftedSlice(i64).alloc(allocator, n, 4);
    defer sh_mark.free(allocator);
    const mark = sh_mark.slice;
    @memset(mark, -1);

    for (0..n) |k| {
        const src = ix(q[k]);
        const stamp: i64 = @intCast(k);
        for (ix(a.colptr[src])..ix(a.colptr[src + 1])) |p| {
            const r = ix(a.rowval[p]);
            var j = firstcol[r];
            while (j != -1 and j < @as(i64, @intCast(k)) and mark[@intCast(j)] != stamp) {
                mark[@intCast(j)] = stamp;
                try reach[k].append(allocator, @intCast(j));
                j = parent[@intCast(j)];
            }
        }
        std.mem.sort(usize, reach[k].items, {}, std.sort.asc(usize));
        colcount[k] = 1 + reach[k].items.len;
    }
    return .{
        .allocator = allocator,
        .reach = reach,
        .colcount = colcount,
        .parent = parent,
    };
}

/// Over-allocated scratch slice shifted by whole 64-byte cache-line groups so
/// equal-sized arrays do not all share the same 4 KiB page offset (and L1 set)
/// when the allocator returns page-aligned blocks.
fn ShiftedSlice(comptime T: type) type {
    return struct {
        raw: []T,
        slice: []T,
        fn alloc(allocator: std.mem.Allocator, len: usize, sets: usize) !@This() {
            const shift = sets * (64 / @sizeOf(T));
            const raw = try allocator.alloc(T, len + shift);
            return .{ .raw = raw, .slice = raw[shift .. shift + len] };
        }
        fn free(self: @This(), allocator: std.mem.Allocator) void {
            allocator.free(self.raw);
        }
    };
}

/// Port of `qr_pinv` (Davis 2011, §6): row permutation `pinv[old] = new`
/// assigning a pivot row to each column while propagating the remaining rows
/// up the elimination tree; rows beyond `n` fill the trailing positions.
fn qrPinvQr(
    allocator: std.mem.Allocator,
    leftmost: []const i64,
    parent: []const i64,
    m: usize,
    n: usize,
) ![]Idx {
    const head = try allocator.alloc(i64, n);
    defer allocator.free(head);
    const tail = try allocator.alloc(i64, n);
    defer allocator.free(tail);
    const nextrow = try allocator.alloc(i64, m);
    defer allocator.free(nextrow);
    @memset(head, -1);
    @memset(tail, -1);
    @memset(nextrow, -1);

    for (0..m) |i| {
        const k = leftmost[i];
        if (k >= 0 and k < @as(i64, @intCast(n))) {
            const kk: usize = @intCast(k);
            if (head[kk] == -1) {
                head[kk] = @intCast(i);
                tail[kk] = @intCast(i);
            } else {
                nextrow[@intCast(tail[kk])] = @intCast(i);
                tail[kk] = @intCast(i);
            }
        }
    }

    const pinv = try allocator.alloc(Idx, m);
    errdefer allocator.free(pinv);
    @memset(pinv, -1);
    for (0..n) |k| {
        if (head[k] == -1) continue;
        const i = head[k];
        head[k] = nextrow[@intCast(i)];
        if (head[k] == -1) tail[k] = -1;
        pinv[@intCast(i)] = @intCast(k);
        const pa = parent[k];
        if (pa != -1 and head[k] != -1) {
            const pk: usize = @intCast(pa);
            nextrow[@intCast(tail[k])] = head[pk];
            head[pk] = head[k];
            if (tail[pk] == -1) tail[pk] = tail[k];
            head[k] = -1;
            tail[k] = -1;
        }
    }

    const used_pos = try allocator.alloc(bool, n);
    defer allocator.free(used_pos);
    @memset(used_pos, false);
    const unassigned = try allocator.alloc(usize, m);
    defer allocator.free(unassigned);
    var nun: usize = 0;
    for (0..m) |i| {
        const p = pinv[i];
        if (p < 0) {
            unassigned[nun] = i;
            nun += 1;
        } else if (p < @as(Idx, @intCast(n))) {
            used_pos[@intCast(p)] = true;
        }
    }
    var idx: usize = 0;
    for (0..n) |k| {
        if (!used_pos[k] and idx < nun) {
            pinv[unassigned[idx]] = @intCast(k);
            idx += 1;
        }
    }
    var nextpos: usize = n;
    while (idx < nun) : (idx += 1) {
        pinv[unassigned[idx]] = @intCast(nextpos);
        nextpos += 1;
    }
    return pinv;
}

fn allocPerm(allocator: std.mem.Allocator, m: usize, n: usize, q: []const Idx) !struct {
    q: []Idx,
    iq: []Idx,
    iprow: []Idx,
} {
    const qo = try allocator.alloc(Idx, n);
    errdefer allocator.free(qo);
    const iq = try allocator.alloc(Idx, n);
    errdefer allocator.free(iq);
    const ip = try allocator.alloc(Idx, m);
    errdefer allocator.free(ip);
    for (q, 0..) |v, i| qo[i] = v;
    for (q, 0..) |v, i| iq[ix(v)] = @intCast(i);
    for (0..m) |i| ip[i] = @intCast(i);
    return .{ .q = qo, .iq = iq, .iprow = ip };
}

fn checkPermutation(allocator: std.mem.Allocator, q: []const Idx, n: usize) !void {
    if (q.len != n) return error.BadPermutation;
    const seen = try allocator.alloc(bool, n);
    defer allocator.free(seen);
    @memset(seen, false);
    for (q) |v| {
        if (v >= n or seen[ix(v)]) return error.BadPermutation;
        seen[ix(v)] = true;
    }
}

const FlatReach = struct {
    parent: []i64,
    colcount: []usize,
    rptr: []usize,
    ridx: []usize,
};

fn sortUsizeAsc(xs: []usize) void {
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

/// Symbolic reach lists of the column-etree in flat CSR form. Scratch arrays
/// are carved from `arena` (the retained per-thread QR workspace).
fn qrReachFlat(arena: std.mem.Allocator, a: Csc, q: []const Idx) !FlatReach {
    const m = a.m;
    const n = a.n;
    const parent = try arena.alloc(i64, n);
    const ancestor = try arena.alloc(i64, n);
    const prev = try arena.alloc(i64, m);
    const firstcol = try arena.alloc(i64, m);
    @memset(parent, -1);
    @memset(ancestor, -1);
    @memset(prev, -1);
    @memset(firstcol, -1);

    for (0..n) |k| {
        const src = ix(q[k]);
        const kk: i64 = @intCast(k);
        for (ix(a.colptr[src])..ix(a.colptr[src + 1])) |p| {
            const r = ix(a.rowval[p]);
            if (firstcol[r] == -1) firstcol[r] = kk;
            var i = prev[r];
            while (i != -1 and i < kk) {
                const inext = ancestor[@intCast(i)];
                ancestor[@intCast(i)] = kk;
                if (inext == -1) parent[@intCast(i)] = kk;
                i = inext;
            }
            prev[r] = kk;
        }
    }

    const mark = try arena.alloc(i64, n);
    @memset(mark, -1);
    const colcount = try arena.alloc(usize, n);
    const rptr = try arena.alloc(usize, n + 1);
    rptr[0] = 0;

    var ridx: std.ArrayList(usize) = .empty;
    try ridx.ensureTotalCapacity(arena, @max(a.nnz() * 2, n * 8));
    for (0..n) |k| {
        const src = ix(q[k]);
        const kk: i64 = @intCast(k);
        const start = ridx.items.len;
        for (ix(a.colptr[src])..ix(a.colptr[src + 1])) |p| {
            const r = ix(a.rowval[p]);
            var j = firstcol[r];
            while (j != -1 and j < kk and mark[@intCast(j)] != kk) {
                mark[@intCast(j)] = kk;
                try ridx.append(arena, @intCast(j));
                j = parent[@intCast(j)];
            }
        }
        sortUsizeAsc(ridx.items[start..]);
        colcount[k] = 1 + (ridx.items.len - start);
        rptr[k + 1] = ridx.items.len;
    }
    return .{
        .parent = parent,
        .colcount = colcount,
        .rptr = rptr,
        .ridx = ridx.items,
    };
}

/// Set a contiguous range of bits `[start, start + len)` in a dense row bitset.
inline fn bitsSetRange(bits: []u64, start: usize, len: usize) void {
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

inline fn dotRunAt(y: []const Real, base: usize, v: []const Real) Real {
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

inline fn axpyRunAt(y: []Real, base: usize, v: []const Real, s: Real) void {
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

/// Sparse left-looking Householder QR with dynamic `R` structure (Julia
/// `simplicial_qr`): row-permuted (Davis 2011) and driven by the fast etree
/// symbolic reach. The Householder vectors live in the `iprow`-permuted row
/// space; R rows are the permuted pivot positions.
fn simplicialQr(
    allocator: std.mem.Allocator,
    a: Csc,
    q: []const Idx,
    full: bool,
    threads: usize,
) !QrFactor {
    _ = threads;
    const m = a.m;
    const n = a.n;
    const arena_state = qrFrontArena();
    const arena = arena_state.allocator();
    var fa = FactorArena.init(allocator, &g_qr_factor_pool);
    defer fa.releaseOnError();
    const fac_alloc = fa.alloc();
    const info = try qrReachFlat(arena, a, q);

    const leftmost = try arena.alloc(i64, m);
    @memset(leftmost, @intCast(n));
    for (0..n) |k| {
        const src = ix(q[k]);
        for (ix(a.colptr[src])..ix(a.colptr[src + 1])) |p| {
            const r = ix(a.rowval[p]);
            if (@as(i64, @intCast(k)) < leftmost[r]) leftmost[r] = @intCast(k);
        }
    }
    const pinv = try qrPinvQr(arena, leftmost, info.parent, m, n);
    const iprow = try fac_alloc.alloc(Idx, m);
    errdefer fac_alloc.free(iprow);
    for (0..m) |i| iprow[@intCast(pinv[i])] = @intCast(i);

    var vi: std.ArrayList(Idx) = .empty;
    errdefer vi.deinit(fac_alloc);
    var vx: std.ArrayList(Real) = .empty;
    errdefer vx.deinit(fac_alloc);
    var ri: std.ArrayList(Idx) = .empty;
    errdefer ri.deinit(fac_alloc);
    var rx: std.ArrayList(Real) = .empty;
    errdefer rx.deinit(fac_alloc);
    var fill_est: usize = 0;
    for (info.colcount) |c| fill_est += c;
    const est = @max(a.nnz(), fill_est);
    try vi.ensureTotalCapacity(fac_alloc, est);
    try vx.ensureTotalCapacity(fac_alloc, est);
    try ri.ensureTotalCapacity(fac_alloc, fill_est);
    try rx.ensureTotalCapacity(fac_alloc, fill_est);

    const vp = try fac_alloc.alloc(Idx, n + 1);
    errdefer fac_alloc.free(vp);
    const rp = try fac_alloc.alloc(Idx, n + 1);
    errdefer fac_alloc.free(rp);
    const tau = try fac_alloc.alloc(Real, n);
    errdefer fac_alloc.free(tau);
    const x = try arena.alloc(Real, m);
    @memset(x, 0);

    const words = (m + 63) / 64;
    const bits = try arena.alloc(u64, words);
    const sup_buf = try arena.alloc(usize, m + 1);
    const run_ptr = try arena.alloc(usize, n + 1);
    var run_rows: std.ArrayList(usize) = .empty;
    var run_lens: std.ArrayList(usize) = .empty;
    try run_rows.ensureTotalCapacity(arena, @max(n * 2, 16));
    try run_lens.ensureTotalCapacity(arena, @max(n * 2, 16));

    vp[0] = 0;
    rp[0] = 0;
    run_ptr[0] = 0;
    @memset(bits, 0);
    for (0..n) |k| {
        const src = ix(q[k]);
        const col0 = ix(a.colptr[src]);
        const col1 = ix(a.colptr[src + 1]);
        var col_max: Real = 0;
        for (col0..col1) |p| {
            const av = @abs(a.nzval[p]);
            if (av > col_max) col_max = av;
        }
        var orig_nrm: Real = 0;
        if (col_max != 0) {
            if (std.math.isFinite(col_max)) {
                var ss: Real = 0;
                for (col0..col1) |p| {
                    const y = a.nzval[p] / col_max;
                    ss = @mulAdd(Real, y, y, ss);
                }
                orig_nrm = col_max * @sqrt(ss);
            } else {
                orig_nrm = col_max;
            }
        }
        for (col0..col1) |p| {
            const r = ix(pinv[ix(a.rowval[p])]);
            bits[r >> 6] |= @as(u64, 1) << @intCast(r & 63);
            x[r] = a.nzval[p];
        }
        bits[k >> 6] |= @as(u64, 1) << @intCast(k & 63);

        const r_start = info.rptr[k];
        const r_end = info.rptr[k + 1];
        for (info.ridx[r_start..r_end]) |j| {
            const jp0 = ix(vp[j]);
            const jp1 = ix(vp[j + 1]);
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
                bitsSetRange(bits, r0, len);
                dot += dotRunAt(x, r0, vxi[p .. p + len]);
                p += len;
            }
            const s = tau[j] * dot;
            if (s != 0) {
                p = jp0;
                ri_i = rj0;
                while (ri_i < rj1) : (ri_i += 1) {
                    const r0 = rr[ri_i];
                    const len = rl[ri_i];
                    axpyRunAt(x, r0, vxi[p .. p + len], s);
                    p += len;
                }
            }
            std.debug.assert(p == jp1);
        }

        try ri.ensureUnusedCapacity(fac_alloc, info.colcount[k]);
        try rx.ensureUnusedCapacity(fac_alloc, info.colcount[k]);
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
                if (r < k) {
                    const v = x[r];
                    if (v != 0) {
                        ri_alloc[rpos] = @intCast(r);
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
        var nrm = scaledNormSupport(x, sup);
        if (orig_nrm > 0 and nrm <= @as(Real, 16) * std.math.floatEps(Real) * orig_nrm) nrm = 0;
        const alpha = x[k];
        var sigma: Real = 0;
        var tauk: Real = 0;
        var inv_beta: Real = 0;
        if (nrm != 0) {
            sigma = if (alpha == 0) nrm else -(alpha / @abs(alpha)) * nrm;
            const beta = alpha - sigma;
            inv_beta = 1 / beta;
            tauk = 1 + @abs(alpha) / nrm;
        }
        tau[k] = tauk;
        ri_alloc[rpos] = @intCast(k);
        rx_alloc[rpos] = sigma;
        rpos += 1;
        ri.items.len = rpos;
        rx.items.len = rpos;
        rp[k + 1] = @intCast(rpos);

        try vi.ensureUnusedCapacity(fac_alloc, sup_len);
        try vx.ensureUnusedCapacity(fac_alloc, sup_len);
        var vpos = vi.items.len;
        const vi_alloc = vi.allocatedSlice();
        const vx_alloc = vx.allocatedSlice();
        vi_alloc[vpos] = @intCast(k);
        vx_alloc[vpos] = 1;
        vpos += 1;
        x[k] = 0;

        var run_start_row: usize = k;
        var run_cur_len: usize = 1;
        if (nrm != 0) {
            for (sup_buf[1..sup_len]) |r| {
                const v = x[r] * inv_beta;
                x[r] = 0;
                if (v == 0) continue;
                vi_alloc[vpos] = @intCast(r);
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
        vp[k + 1] = @intCast(vpos);
        run_ptr[k + 1] = run_rows.items.len;
    }

    const qo = try fac_alloc.alloc(Idx, n);
    errdefer fac_alloc.free(qo);
    const iq = try fac_alloc.alloc(Idx, n);
    errdefer fac_alloc.free(iq);
    for (q, 0..) |v, i| {
        qo[i] = v;
        iq[ix(v)] = @intCast(i);
    }

    const work = try fac_alloc.alloc(Real, m);
    errdefer fac_alloc.free(work);
    @memset(work, 0);

    return .{
        .allocator = allocator,
        .m = m,
        .n = n,
        .full = full,
        .dense_storage = false,
        .vp = vp,
        .vi = try vi.toOwnedSlice(fac_alloc),
        .vx = try vx.toOwnedSlice(fac_alloc),
        .rp = rp,
        .ri = try ri.toOwnedSlice(fac_alloc),
        .rx = try rx.toOwnedSlice(fac_alloc),
        .tau = tau,
        .q = qo,
        .iq = iq,
        .iprow = iprow,
        .work = work,
        .rtol = 0,
        .rank_revealing = false,
        .arena = fa.take(),
    };
}

/// Dense Householder QR (unblocked, same reflector convention as the Julia implementation's
/// `_unblocked_qr!`), storing V/R in the packed dense-backed CSC layout of the
/// the Julia `dense_qr` backend.
/// Dense LAPACK `geqp3` fast path for rank-revealing QR (port of Julia's
/// `_rank_revealing_qr_dense`): materializes `A` column-major, runs host
/// `geqp3`, and packs the result into the same dense-backed V/R layout as
/// `denseQr`. Returns `error.Unsupported` when the host LAPACK symbol is
/// unavailable.
const DensePatSlot = struct {
    m: usize = 0,
    n: usize = 0,
    vi: ?[]Idx = null,
    ri: ?[]Idx = null,
};

/// Bounded per-thread cache of the deterministic dense V/R row-index
/// patterns. Dense factors of the same shape share these immutable buffers,
/// eliminating two large per-call allocations/copies (and their page faults).
threadlocal var dense_pat_cache: [4]DensePatSlot = .{ .{}, .{}, .{}, .{} };
threadlocal var dense_pat_bytes: usize = 0;

const DensePat = struct {
    vi: []Idx,
    ri: []Idx,
    shared: bool,
};

fn denseRowPatterns(
    allocator: std.mem.Allocator,
    m: usize,
    n: usize,
) !DensePat {
    for (&dense_pat_cache) |*slot| {
        if (slot.m == m and slot.n == n) {
            return .{ .vi = slot.vi.?, .ri = slot.ri.?, .shared = true };
        }
    }
    const vcount = n * m - n * (n - 1) / 2;
    const rcount = n * (n + 1) / 2;
    const total_bytes = (vcount + rcount) * @sizeOf(Idx);
    const cache_limit: usize = 256 * 1024 * 1024;
    if (total_bytes <= cache_limit and dense_pat_bytes + total_bytes <= cache_limit) {
        for (&dense_pat_cache) |*slot| {
            if (slot.m != 0) continue;
            const vi = try std.heap.c_allocator.alloc(Idx, vcount);
            errdefer std.heap.c_allocator.free(vi);
            const ri = try std.heap.c_allocator.alloc(Idx, rcount);
            var vpos: usize = 0;
            for (0..n) |k| {
                vi[vpos] = @intCast(k);
                vpos += 1;
                for (k + 1..m) |r| {
                    vi[vpos] = @intCast(r);
                    vpos += 1;
                }
            }
            var rpos: usize = 0;
            for (0..n) |k| {
                for (0..k + 1) |r| {
                    ri[rpos] = @intCast(r);
                    rpos += 1;
                }
            }
            slot.* = .{ .m = m, .n = n, .vi = vi, .ri = ri };
            dense_pat_bytes += total_bytes;
            return .{ .vi = vi, .ri = ri, .shared = true };
        }
    }
    const vi = try allocator.alloc(Idx, vcount);
    errdefer allocator.free(vi);
    const ri = try allocator.alloc(Idx, rcount);
    var vpos: usize = 0;
    for (0..n) |k| {
        vi[vpos] = @intCast(k);
        vpos += 1;
        for (k + 1..m) |r| {
            vi[vpos] = @intCast(r);
            vpos += 1;
        }
    }
    var rpos: usize = 0;
    for (0..n) |k| {
        for (0..k + 1) |r| {
            ri[rpos] = @intCast(r);
            rpos += 1;
        }
    }
    return .{ .vi = vi, .ri = ri, .shared = false };
}

pub fn rankRevealingDense(
    allocator: std.mem.Allocator,
    a: Csc,
    opts: Options,
) !QrFactor {
    if (a.m < a.n) return error.DimensionMismatch;
    if (a.n == 0) return error.EmptyMatrix;
    if (!dense_core.lapackQrPivotAvailable()) return error.Unsupported;
    const m = a.m;
    const n = a.n;
    const arena = qrFrontArena().allocator();
    var fa = FactorArena.init(allocator, &g_qr_factor_pool);
    defer fa.releaseOnError();
    const fac_alloc = fa.alloc();
    const work = try arena.alloc(Real, m * n);
    @memset(work, 0);
    for (0..n) |j| {
        for (ix(a.colptr[j])..ix(a.colptr[j + 1])) |p| {
            const r = ix(a.rowval[p]);
            work[j * m + r] += a.nzval[p];
        }
    }
    const tau = try fac_alloc.alloc(Real, n);
    errdefer fac_alloc.free(tau);
    @memset(tau, 0);
    const ilp64 = dense_core.hostBlasIsIlp64();
    // LAPACK `geqp3` requires the minimum workspace 3*n+1, while the blocked
    // kernel uses a much larger optimal panel workspace; n*64+16 mirrors the
    // existing `geqrf` allocation and avoids serializing the trailing update.
    const lwork: usize = @max(3 * n + 16, n * 64);
    const lapack_work = try arena.alloc(Real, lwork);
    var ok = false;
    var jpvt32: []i32 = &.{};
    var jpvt64: []i64 = &.{};
    if (ilp64) {
        jpvt64 = try arena.alloc(i64, n);
        // JPVT is zero-initialized for full column pivoting (nonzero entries
        // would fix those columns at the front and disable the pivoting).
        @memset(jpvt64, 0);
        ok = dense_core.tryGeqp3_64(work, m, n, m, jpvt64, tau, lapack_work);
    } else {
        jpvt32 = try arena.alloc(i32, n);
        @memset(jpvt32, 0);
        ok = dense_core.tryGeqp3_32(work, m, n, m, jpvt32, tau, lapack_work);
    }
    if (!ok) return error.Unsupported;
    const q = try fac_alloc.alloc(Idx, n);
    errdefer fac_alloc.free(q);
    for (0..n) |k| {
        const pj = if (ilp64) jpvt64[k] else jpvt32[k];
        if (pj < 1 or pj > @as(i64, @intCast(n))) return error.BadMatrix;
        q[k] = @intCast(pj - 1);
    }
    const iq = try fac_alloc.alloc(Idx, n);
    errdefer fac_alloc.free(iq);
    for (0..n) |k| iq[ix(q[k])] = @intCast(k);
    const iprow = try fac_alloc.alloc(Idx, m);
    errdefer fac_alloc.free(iprow);
    for (0..m) |i| iprow[i] = @intCast(i);

    const vp = try fac_alloc.alloc(Idx, n + 1);
    errdefer fac_alloc.free(vp);
    const rp = try fac_alloc.alloc(Idx, n + 1);
    errdefer fac_alloc.free(rp);
    const vcount = n * m - n * (n - 1) / 2;
    const rcount = n * (n + 1) / 2;
    const pat = try denseRowPatterns(fac_alloc, m, n);
    errdefer if (!pat.shared) {
        fac_alloc.free(pat.vi);
        fac_alloc.free(pat.ri);
    };
    const vx = try fac_alloc.alloc(Real, vcount);
    errdefer fac_alloc.free(vx);
    const rx = try fac_alloc.alloc(Real, rcount);
    errdefer fac_alloc.free(rx);
    var vpos: usize = 0;
    var rpos: usize = 0;
    for (0..n) |k| {
        vp[k] = @intCast(vpos);
        rp[k] = @intCast(rpos);
        vx[vpos] = 1;
        vpos += 1;
        const vcnt = m - k - 1;
        if (vcnt > 0) {
            @memcpy(vx[vpos..][0..vcnt], work[k * m + k + 1 .. k * m + m]);
            vpos += vcnt;
        }
        const rcnt = k + 1;
        @memcpy(rx[rpos..][0..rcnt], work[k * m .. k * m + rcnt]);
        rpos += rcnt;
    }
    vp[n] = @intCast(vpos);
    rp[n] = @intCast(rpos);
    const qwork = try fac_alloc.alloc(Real, m);
    errdefer fac_alloc.free(qwork);
    @memset(qwork, 0);
    return .{
        .allocator = allocator,
        .m = m,
        .n = n,
        .full = opts.full,
        .dense_storage = true,
        .vp = vp,
        .vi = pat.vi,
        .vx = vx,
        .rp = rp,
        .ri = pat.ri,
        .rx = rx,
        .tau = tau,
        .q = q,
        .iq = iq,
        .iprow = iprow,
        .work = qwork,
        .rtol = opts.rtol,
        .rank_revealing = true,
        .dense_vi_shared = pat.shared,
        .dense_ri_shared = pat.shared,
        .q_identity = permIsIdentity(q),
        .iprow_identity = permIsIdentity(iprow),
        .arena = fa.take(),
    };
}

/// Blocked compact-WY dense Householder QR using host BLAS-3 GEMM for the
/// trailing update (mirrors Julia's `_blocked_qr!` + `_larft!`/`_larfb!`, with
/// all panel/scratch buffers carved from the retained QR arena).
fn denseQrBlockedHost(
    work: []Real,
    m: usize,
    n: usize,
    tau: []Real,
    arena: std.mem.Allocator,
) !void {
    const bs: usize = 32;
    const vunit = try arena.alloc(Real, m * bs);
    const wbuf = try arena.alloc(Real, bs * n);
    const w2buf = try arena.alloc(Real, bs * n);
    var tmat: [64 * 64]Real = undefined;
    var z: [64]Real = undefined;
    var i: usize = 0;
    while (i < n) {
        const ib = @min(bs, n - i);
        var j: usize = 0;
        while (j < ib) : (j += 1) {
            const c = i + j;
            const lo = i + j;
            const col = work[c * m + lo .. c * m + m];
            const hh = householder(col, 0, col.len);
            tau[c] = hh.tau;
            var cc = c + 1;
            while (cc < i + ib) : (cc += 1) {
                const y = work[cc * m + lo .. cc * m + m];
                const s = hh.tau * dotDense(col, y);
                if (s != 0) axpyDense(y, col, s);
            }
            col[0] = hh.sigma;
        }
        if (i + ib < n) {
            const rows = m - i;
            const ncols = n - (i + ib);
            const v = vunit[0 .. rows * ib];
            @memset(v, 0);
            var jj: usize = 0;
            while (jj < ib) : (jj += 1) {
                v[jj + jj * rows] = 1;
                const c = i + jj;
                const len = rows - jj - 1;
                if (len > 0) {
                    const src = work[c * m + i + jj + 1 .. c * m + m];
                    const dst = v[jj + 1 + jj * rows .. rows + jj * rows];
                    @memcpy(dst, src[0..len]);
                }
            }
            const T = tmat[0..];
            @memset(T, 0);
            T[0] = tau[i];
            var ci: usize = 1;
            while (ci < ib) : (ci += 1) {
                const tj = tau[i + ci];
                var l: usize = 0;
                while (l < ci) : (l += 1) {
                    var dot: Real = v[ci + l * rows];
                    if (rows > ci + 1) {
                        dot += dotDense(
                            v[ci + 1 + l * rows .. rows + l * rows],
                            v[ci + 1 + ci * rows .. rows + ci * rows],
                        );
                    }
                    z[l] = dot;
                }
                l = 0;
                while (l < ci) : (l += 1) {
                    var acc: Real = 0;
                    var q: usize = l;
                    while (q < ci) : (q += 1) acc = @mulAdd(Real, T[l + q * ib], z[q], acc);
                    z[l] = acc;
                }
                l = 0;
                while (l < ci) : (l += 1) T[l + ci * ib] = -tj * z[l];
                T[ci + ci * ib] = tj;
            }
            const W = wbuf[0 .. ib * ncols];
            const W2 = w2buf[0 .. ib * ncols];
            const cslice = work[i + (i + ib) * m ..];
            var ok = dense_core.tryGemmCol(true, false, ib, ncols, rows, 1.0, v, rows, cslice, m, 0.0, W, ib);
            if (ok) ok = dense_core.tryGemmCol(true, false, ib, ncols, ib, 1.0, T, ib, W, ib, 0.0, W2, ib);
            if (ok) ok = dense_core.tryGemmCol(false, false, rows, ncols, ib, -1.0, v, rows, W2, ib, 1.0, cslice, m);
            if (!ok) {
                var t: usize = 0;
                while (t < ncols) : (t += 1) {
                    const cc = i + ib + t;
                    const y = work[cc * m + i .. cc * m + m];
                    var l: usize = 0;
                    while (l < ib) : (l += 1) {
                        var s: Real = 0;
                        var r = l;
                        while (r < rows) : (r += 1) s = @mulAdd(Real, v[r + l * rows], y[r], s);
                        W[l] = s;
                    }
                    l = 0;
                    while (l < ib) : (l += 1) {
                        var s: Real = 0;
                        var q: usize = 0;
                        while (q <= l) : (q += 1) s = @mulAdd(Real, T[q + l * ib], W[q], s);
                        W2[l] = s;
                    }
                    var r: usize = 0;
                    while (r < rows) : (r += 1) {
                        var s: Real = 0;
                        var l2: usize = 0;
                        while (l2 < ib and l2 <= r) : (l2 += 1) s = @mulAdd(Real, v[r + l2 * rows], W2[l2], s);
                        y[r] -= s;
                    }
                }
            }
        }
        i += ib;
    }
}

fn denseQr(
    allocator: std.mem.Allocator,
    a: Csc,
    q: []const Idx,
    full: bool,
    threads: usize,
) !QrFactor {
    const m = a.m;
    const n = a.n;
    const arena = qrFrontArena().allocator();
    var fa = FactorArena.init(allocator, &g_qr_factor_pool);
    defer fa.releaseOnError();
    const fac_alloc = fa.alloc();
    const work = try arena.alloc(Real, m * n);
    @memset(work, 0);

    // Materialize the permuted matrix column-major.
    for (0..n) |k| {
        const src = ix(q[k]);
        for (ix(a.colptr[src])..ix(a.colptr[src + 1])) |p| {
            work[k * m + ix(a.rowval[p])] = a.nzval[p];
        }
    }

    const tau = try fac_alloc.alloc(Real, n);
    errdefer fac_alloc.free(tau);
    var qr_done = false;
    if (dense_core.hostGemmAvailable()) {
        try denseQrBlockedHost(work, m, n, tau, arena);
        qr_done = true;
    } else if (dense_core.lapackQrAvailable()) {
        const lwork = @max(@as(usize, 1), n * 64);
        const qr_work = try arena.alloc(Real, lwork);
        qr_done = dense_core.tryGeqrf(work, m, n, m, tau, qr_work);
    }
    if (!qr_done) {
        if (n <= dense_core.NB_QR) {
            // Small panels: keep the historical unblocked reflector loop so
            // exact-zero tail entries (rank detection with rtol = 0) are
            // preserved bit-for-bit with the previous behavior.
            for (0..n) |k| {
                const col = work[k * m .. (k + 1) * m];
                const hh = householder(col, k, m);
                tau[k] = hh.tau;
                // Apply H_k to the trailing panel; `col[k]` is still the unit pivot.
                for (k + 1..n) |j| {
                    applyReflectorDense(hh.tau, col[k..m], work[j * m + k .. j * m + m]);
                }
                col[k] = hh.sigma;
            }
        } else {
            // Fall back to the shared blocked compact-WY QR kernel (`NB_QR = 32`,
            // matching Julia's `dense_qr` -> `_blocked_qr!`). Previously this
            // called an unblocked Level-2 loop even though `dense_core.qr` was
            // already available, making the fallback O(mn²) memory-bound.
            try dense_core.qrBlockedOpts(work, m, n, tau, dense_core.NB_QR, .{
                .threads = @min(@max(threads, 1), dense_core.max_threads),
            });
        }
    } else {
        // LAPACK `geqrf` returns tau = 0 and leaves alpha unchanged when the
        // subdiagonal tail is zero, whereas Jabr's `householder` convention
        // (used by the simplicial/supernodal/fast-dense ports) uses
        // sigma = -alpha, tau = 2. Insert the equivalent row-k sign flip so
        // dense R/V/tau match the other backends (and Julia's `dense_qr`) for
        // diagonal/zero-tail columns; solve/rank are unaffected either way.
        for (0..n) |col| {
            if (tau[col] == 0 and work[col * m + col] != 0) {
                tau[col] = 2;
                for (col..n) |cc| work[cc * m + col] = -work[cc * m + col];
            }
        }
    }

    const vp = try fac_alloc.alloc(Idx, n + 1);
    errdefer fac_alloc.free(vp);
    const rp = try fac_alloc.alloc(Idx, n + 1);
    errdefer fac_alloc.free(rp);
    const vcount = n * m - n * (n - 1) / 2;
    const rcount = n * (n + 1) / 2;
    const pat = try denseRowPatterns(fac_alloc, m, n);
    errdefer if (!pat.shared) {
        fac_alloc.free(pat.vi);
        fac_alloc.free(pat.ri);
    };
    const vx = try fac_alloc.alloc(Real, vcount);
    errdefer fac_alloc.free(vx);
    const rx = try fac_alloc.alloc(Real, rcount);
    errdefer fac_alloc.free(rx);

    var vpos: usize = 0;
    var rpos: usize = 0;
    for (0..n) |k| {
        vp[k] = @intCast(vpos);
        rp[k] = @intCast(rpos);
        // V: [1; v_k] over rows k..m-1.
        vx[vpos] = 1;
        vpos += 1;
        const vcnt = m - k - 1;
        if (vcnt > 0) {
            @memcpy(vx[vpos..][0..vcnt], work[k * m + k + 1 .. k * m + m]);
            vpos += vcnt;
        }
        // R: rows 0..k (dense-backed upper triangle).
        const rcnt = k + 1;
        @memcpy(rx[rpos..][0..rcnt], work[k * m .. k * m + rcnt]);
        rpos += rcnt;
    }
    vp[n] = @intCast(vpos);
    rp[n] = @intCast(rpos);

    const perm = try allocPerm(fac_alloc, m, n, q);
    errdefer fac_alloc.free(perm.q);
    errdefer fac_alloc.free(perm.iq);
    errdefer fac_alloc.free(perm.iprow);
    const qwork = try fac_alloc.alloc(Real, m);
    errdefer fac_alloc.free(qwork);
    @memset(qwork, 0);

    return .{
        .allocator = allocator,
        .m = m,
        .n = n,
        .full = full,
        .dense_storage = true,
        .vp = vp,
        .vi = pat.vi,
        .vx = vx,
        .rp = rp,
        .ri = pat.ri,
        .rx = rx,
        .tau = tau,
        .q = perm.q,
        .iq = perm.iq,
        .iprow = perm.iprow,
        .work = qwork,
        .rtol = 0,
        .rank_revealing = false,
        .dense_vi_shared = pat.shared,
        .dense_ri_shared = pat.shared,
        .arena = fa.take(),
    };
}

// ---------------------------------------------------------------------------
// Supernodal multifrontal QR (row-permuted, fundamental supernodes, WY panels)
// ---------------------------------------------------------------------------

const QrEntry = struct { row: Idx, val: Real };

fn qrEntryLess(_: void, a: QrEntry, b: QrEntry) bool {
    return a.row < b.row;
}

const QrCsc = struct {
    ptr: []Idx,
    row: []Idx,
    val: []Real,
};

/// Zero-based COO -> CSC with each column's rows sorted ascending. The QR
/// factor columns have unique row indices, so no duplicate summation is needed.
fn qrCooToCsc(
    allocator: std.mem.Allocator,
    n: usize,
    rr: []const Idx,
    cc: []const Idx,
    vv: []const Real,
) !QrCsc {
    const counts = try allocator.alloc(usize, n);
    defer allocator.free(counts);
    @memset(counts, 0);
    for (cc) |c| counts[ix(c)] += 1;
    const ptr = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(ptr);
    ptr[0] = 0;
    var acc: usize = 0;
    for (0..n) |j| {
        acc += counts[j];
        ptr[j + 1] = @intCast(acc);
    }
    const nnz = acc;
    const row = try allocator.alloc(Idx, nnz);
    errdefer allocator.free(row);
    const val = try allocator.alloc(Real, nnz);
    errdefer allocator.free(val);
    const cursor = try allocator.alloc(usize, n);
    defer allocator.free(cursor);
    for (0..n) |j| cursor[j] = ix(ptr[j]);
    for (0..rr.len) |t| {
        const c = ix(cc[t]);
        const pos = cursor[c];
        row[pos] = rr[t];
        val[pos] = vv[t];
        cursor[c] = pos + 1;
    }
    var maxlen: usize = 0;
    for (0..n) |j| {
        const len = ix(ptr[j + 1]) - ix(ptr[j]);
        if (len > maxlen) maxlen = len;
    }
    if (maxlen > 1) {
        const tmp = try allocator.alloc(QrEntry, maxlen);
        defer allocator.free(tmp);
        for (0..n) |j| {
            const s0 = ix(ptr[j]);
            const e0 = ix(ptr[j + 1]);
            const len = e0 - s0;
            if (len <= 1) continue;
            var sorted = true;
            for (1..len) |t| {
                if (row[s0 + t - 1] > row[s0 + t]) {
                    sorted = false;
                    break;
                }
            }
            if (sorted) continue;
            for (0..len) |t| {
                tmp[t] = .{ .row = row[s0 + t], .val = val[s0 + t] };
            }
            std.mem.sort(QrEntry, tmp[0..len], {}, qrEntryLess);
            for (0..len) |t| {
                row[s0 + t] = tmp[t].row;
                val[s0 + t] = tmp[t].val;
            }
        }
    }
    return .{ .ptr = ptr, .row = row, .val = val };
}

inline fn qrPutRSafe(
    allocator: std.mem.Allocator,
    rrow: []Idx,
    rval: []Real,
    rcur: []usize,
    rp: []const Idx,
    orow: *std.ArrayListUnmanaged(Idx),
    ocol: *std.ArrayListUnmanaged(Idx),
    oval: *std.ArrayListUnmanaged(Real),
    row: Idx,
    col: Idx,
    val: Real,
) !void {
    const c = ix(col);
    const pos = rcur[c];
    if (pos < ix(rp[c + 1])) {
        rrow[pos] = row;
        rval[pos] = val;
        rcur[c] = pos + 1;
    } else {
        try orow.append(allocator, row);
        try ocol.append(allocator, col);
        try oval.append(allocator, val);
    }
}

/// Sort each column of a 0-based CSC by ascending row when needed (in place).
fn sortQrColumnsIfNeeded(
    allocator: std.mem.Allocator,
    ptr: []const Idx,
    row: []Idx,
    val: []Real,
    n: usize,
) !void {
    var maxlen: usize = 0;
    for (0..n) |j| {
        const len = ix(ptr[j + 1]) - ix(ptr[j]);
        if (len > maxlen) maxlen = len;
    }
    if (maxlen <= 1) return;
    const tmp = try allocator.alloc(QrEntry, maxlen);
    defer allocator.free(tmp);
    for (0..n) |j| {
        const s0 = ix(ptr[j]);
        const e0 = ix(ptr[j + 1]);
        const len = e0 - s0;
        if (len <= 1) continue;
        var sorted = true;
        for (s0 + 1..e0) |t| {
            if (row[t - 1] > row[t]) {
                sorted = false;
                break;
            }
        }
        if (sorted) continue;
        for (0..len) |t| tmp[t] = .{ .row = row[s0 + t], .val = val[s0 + t] };
        std.mem.sort(QrEntry, tmp[0..len], {}, qrEntryLess);
        for (0..len) |t| {
            row[s0 + t] = tmp[t].row;
            val[s0 + t] = tmp[t].val;
        }
    }
}

const QrSuperFront = struct {
    data: []Real,
    nr: usize,
    nc: usize,
    w: usize,
};

/// Reusable per-thread arena for the supernodal QR frontal matrices. The
/// fronts are large (millions of doubles for medium 2-D grids), so returning
/// their memory to the OS after every factorization makes the next call
/// re-fault every page in `@memset(F, 0)`. Julia's Bumper scratch buffer is
/// task-local and retained across calls; this mirrors that behavior by
/// resetting an arena with `.retain_capacity` (one pre-heated chunk reused).
threadlocal var qr_front_arena: ?std.heap.ArenaAllocator = null;

fn qrFrontArena() *std.heap.ArenaAllocator {
    if (qr_front_arena == null) {
        qr_front_arena = std.heap.ArenaAllocator.init(@import("alloc.zig").smp);
    }
    const a = &qr_front_arena.?;
    _ = a.reset(.retain_capacity);
    return a;
}

const ZeroFrontCtx = struct {
    F: []Real,
};

fn zeroFrontRun(ctx: *ZeroFrontCtx, lo: usize, hi: usize) void {
    @memset(ctx.F[lo..hi], 0);
}

const SupChildAddCtx = struct {
    F: []Real,
    nr: usize,
    Cf: []const Real,
    cfnr: usize,
    wc: usize,
    ncr: usize,
    ncc: usize,
    rmap: []const usize,
    ccols: []const Idx,
    cpos: []const usize,
    contiguous: bool,
    base: usize,
};

fn supChildAddCols(ctx: *SupChildAddCtx, lo: usize, hi: usize) void {
    const V4 = @Vector(4, Real);
    var ci = lo;
    while (ci < hi) : (ci += 1) {
        const j = ix(ctx.ccols[ctx.wc + ci]);
        const src = ctx.Cf[(ctx.wc + ci) * ctx.cfnr + ctx.wc .. (ctx.wc + ci) * ctx.cfnr + ctx.cfnr];
        if (ctx.contiguous) {
            const dst = ctx.F[ctx.cpos[j] * ctx.nr + ctx.base ..][0..ctx.ncr];
            var ri: usize = 0;
            while (ri + 4 <= ctx.ncr) : (ri += 4) {
                const dv: V4 = dst[ri..][0..4].*;
                const sv: V4 = src[ri..][0..4].*;
                dst[ri..][0..4].* = dv + sv;
            }
            while (ri < ctx.ncr) : (ri += 1) dst[ri] += src[ri];
        } else {
            const dst = ctx.F[ctx.cpos[j] * ctx.nr .. ctx.cpos[j] * ctx.nr + ctx.nr];
            var ri: usize = 0;
            while (ri < ctx.ncr) : (ri += 1) {
                dst[ctx.rmap[ri]] += src[ri];
            }
        }
    }
}

const SupApplyCtx = struct {
    F: []Real,
    nr: usize,
    col: usize,
    first: usize,
    tau: Real,
};

fn supApplyCols(ctx: *SupApplyCtx, lo: usize, hi: usize) void {
    const x = ctx.F[ctx.col * ctx.nr + ctx.col .. ctx.col * ctx.nr + ctx.nr];
    var t = lo;
    while (t < hi) : (t += 1) {
        const cc = ctx.first + t;
        const y = ctx.F[cc * ctx.nr + ctx.col .. cc * ctx.nr + ctx.nr];
        const ss = ctx.tau * dotDense(x, y);
        if (ss != 0) axpyDense(y, x, ss);
    }
}

const SupPanelColCtx = struct {
    F: []Real,
    nr: usize,
    kk: usize,
    b: usize,
    first: usize,
    tmat: *const [8 * 8]Real,
};

/// Four simultaneous dot products against the same trailing vector `y`,
/// keeping the two-accumulator / leftover-VL / scalar-tail reduction order of
/// `dotDense` per column.
inline fn supDot4(
    v0: []const Real,
    v1: []const Real,
    v2: []const Real,
    v3: []const Real,
    y: []const Real,
    out: *[4]Real,
) void {
    const len = y.len;
    var a00: Vec = @splat(0);
    var a01: Vec = @splat(0);
    var a10: Vec = @splat(0);
    var a11: Vec = @splat(0);
    var a20: Vec = @splat(0);
    var a21: Vec = @splat(0);
    var a30: Vec = @splat(0);
    var a31: Vec = @splat(0);
    var i: usize = 0;
    if (len >= 2 * VL) {
        while (i + 2 * VL <= len) : (i += 2 * VL) {
            const y0: Vec = y[i..][0..VL].*;
            const y1: Vec = y[i + VL ..][0..VL].*;
            a00 = @mulAdd(Vec, v0[i..][0..VL].*, y0, a00);
            a01 = @mulAdd(Vec, v0[i + VL ..][0..VL].*, y1, a01);
            a10 = @mulAdd(Vec, v1[i..][0..VL].*, y0, a10);
            a11 = @mulAdd(Vec, v1[i + VL ..][0..VL].*, y1, a11);
            a20 = @mulAdd(Vec, v2[i..][0..VL].*, y0, a20);
            a21 = @mulAdd(Vec, v2[i + VL ..][0..VL].*, y1, a21);
            a30 = @mulAdd(Vec, v3[i..][0..VL].*, y0, a30);
            a31 = @mulAdd(Vec, v3[i + VL ..][0..VL].*, y1, a31);
        }
    }
    while (i + VL <= len) : (i += VL) {
        const y0: Vec = y[i..][0..VL].*;
        a00 += v0[i..][0..VL].* * y0;
        a10 += v1[i..][0..VL].* * y0;
        a20 += v2[i..][0..VL].* * y0;
        a30 += v3[i..][0..VL].* * y0;
    }
    var s0 = @reduce(.Add, a00 + a01);
    var s1 = @reduce(.Add, a10 + a11);
    var s2 = @reduce(.Add, a20 + a21);
    var s3 = @reduce(.Add, a30 + a31);
    while (i < len) : (i += 1) {
        const yv = y[i];
        s0 += v0[i] * yv;
        s1 += v1[i] * yv;
        s2 += v2[i] * yv;
        s3 += v3[i] * yv;
    }
    out[0] = s0;
    out[1] = s1;
    out[2] = s2;
    out[3] = s3;
}

fn supPanelCols(ctx: *SupPanelColCtx, lo: usize, hi: usize) void {
    var t = lo;
    while (t < hi) : (t += 1) {
        const cc = ctx.first + t;
        const y = ctx.F[cc * ctx.nr + ctx.kk .. cc * ctx.nr + ctx.nr];
        if (ctx.b == 8) {
            const nr = ctx.nr;
            const kk = ctx.kk;
            const m = nr - kk;
            var vs: [8][]const Real = undefined;
            for (0..8) |i| {
                const base = (kk + i) * nr + kk;
                vs[i] = ctx.F[base .. base + m];
            }
            var wbuf: [8]Real = undefined;
            var wa: [4]Real = undefined;
            var wb: [4]Real = undefined;
            supDot4(vs[0], vs[1], vs[2], vs[3], y, &wa);
            supDot4(vs[4], vs[5], vs[6], vs[7], y, &wb);
            wbuf[0..4].* = wa;
            wbuf[4..8].* = wb;
            var zbuf: [8]Real = undefined;
            for (0..8) |i| {
                var zi: Real = 0;
                for (0..i + 1) |q0| {
                    const tt = ctx.tmat[q0 * 8 + i];
                    if (tt != 0) zi += tt * wbuf[q0];
                }
                zbuf[i] = zi;
            }
            var any_zero = false;
            for (zbuf) |z| {
                if (z == 0) any_zero = true;
            }
            if (any_zero) {
                for (0..8) |i| {
                    if (zbuf[i] != 0) axpyDense(y, vs[i], zbuf[i]);
                }
            } else {
                var ri: usize = 0;
                while (ri + 2 * VL <= m) : (ri += 2 * VL) {
                    var y0: Vec = y[ri..][0..VL].*;
                    var y1: Vec = y[ri + VL ..][0..VL].*;
                    inline for (0..8) |iv| {
                        const zn: Vec = @splat(-zbuf[iv]);
                        y0 = @mulAdd(Vec, zn, vs[iv][ri..][0..VL].*, y0);
                        y1 = @mulAdd(Vec, zn, vs[iv][ri + VL ..][0..VL].*, y1);
                    }
                    y[ri..][0..VL].* = y0;
                    y[ri + VL ..][0..VL].* = y1;
                }
                while (ri + VL <= m) : (ri += VL) {
                    var y0: Vec = y[ri..][0..VL].*;
                    inline for (0..8) |iv| {
                        const zn: Vec = @splat(-zbuf[iv]);
                        y0 = @mulAdd(Vec, zn, vs[iv][ri..][0..VL].*, y0);
                    }
                    y[ri..][0..VL].* = y0;
                }
                while (ri < m) : (ri += 1) {
                    var yv = y[ri];
                    inline for (0..8) |iv| {
                        yv -= zbuf[iv] * vs[iv][ri];
                    }
                    y[ri] = yv;
                }
            }
            continue;
        }
        var wbuf: [8]Real = undefined;
        var zbuf: [8]Real = undefined;
        for (0..ctx.b) |i| {
            const vvec = ctx.F[(ctx.kk + i) * ctx.nr + ctx.kk .. (ctx.kk + i) * ctx.nr + ctx.nr];
            wbuf[i] = dotDense(vvec, y);
        }
        for (0..ctx.b) |i| {
            var zi: Real = 0;
            for (0..i + 1) |q0| {
                const tt = ctx.tmat[q0 * ctx.b + i];
                if (tt != 0) zi += tt * wbuf[q0];
            }
            zbuf[i] = zi;
        }
        for (0..ctx.b) |i| {
            if (zbuf[i] != 0) {
                const vvec = ctx.F[(ctx.kk + i) * ctx.nr + ctx.kk .. (ctx.kk + i) * ctx.nr + ctx.nr];
                axpyDense(y, vvec, zbuf[i]);
            }
        }
    }
}

const SupREmitCtx = struct {
    F: []const Real,
    nr: usize,
    w: usize,
    f: usize,
    first: usize,
    cset: []const usize,
    rcur: []usize,
    rp: []const Idx,
    rrow: []Idx,
    rval: []Real,
};

fn supREmitCols(ctx: *SupREmitCtx, lo: usize, hi: usize) void {
    var t = lo;
    while (t < hi) : (t += 1) {
        const ci = ctx.first + t;
        const cidx = ctx.cset[ci];
        const fbase = ci * ctx.nr;
        var pos = ctx.rcur[cidx];
        const lim = ix(ctx.rp[cidx + 1]);
        for (0..ctx.w) |rloc| {
            const v = ctx.F[fbase + rloc];
            if (v != 0) {
                if (pos < lim) {
                    ctx.rrow[pos] = @intCast(ctx.f + rloc);
                    ctx.rval[pos] = v;
                    pos += 1;
                }
            }
        }
        ctx.rcur[cidx] = pos;
    }
}

fn supernodalQr(
    allocator: std.mem.Allocator,
    a: Csc,
    q: []const Idx,
    full: bool,
    threads: usize,
) !QrFactor {
    const m = a.m;
    const n = a.n;
    const arena_state = qrFrontArena();
    const arena = arena_state.allocator();
    var fa = FactorArena.init(allocator, &g_qr_factor_pool);
    defer fa.releaseOnError();
    const fac_alloc = fa.alloc();

    const nt = @min(@max(threads, 1), spin_pool.max_workers);
    const spool = if (nt > 1 and m >= 256 and a.nnz() >= 1024) spin_pool.begin(nt) else null;
    defer spin_pool.end(spool);
    const kthreads: usize = if (spool != null) nt else 1;

    var reach_info = try qrCountsOnly(arena, a, q);
    defer reach_info.deinit();
    const parent = reach_info.parent;
    const ccL = reach_info.ccL;

    // Fundamental supernodes: parent[k]==k+1 and ccL[k]==ccL[k+1]+1.
    var fund_first = std.ArrayListUnmanaged(usize).empty;
    defer fund_first.deinit(arena);
    var fund_last = std.ArrayListUnmanaged(usize).empty;
    defer fund_last.deinit(arena);
    var k: usize = 0;
    while (k < n) {
        const f = k;
        var l = k;
        while (l + 1 < n and parent[l] == @as(i64, @intCast(l + 1)) and
            ccL[l] == ccL[l + 1] + 1) : (l += 1)
        {}
        try fund_first.append(arena, f);
        try fund_last.append(arena, l);
        k = l + 1;
    }
    // Amalgamate adjacent fundamental blocks along direct parent links to a
    // minimum width. A small width keeps tiny banded fronts (e.g. tall/wide
    // sparse factors) from being padded into dense 48-column supernodes, while
    // still amortizing symbolic/front overhead on larger 2-D grids.
    const qr_supernode_min: usize = 8;
    var sup_first = std.ArrayListUnmanaged(usize).empty;
    defer sup_first.deinit(arena);
    var sup_last = std.ArrayListUnmanaged(usize).empty;
    defer sup_last.deinit(arena);
    var ii: usize = 0;
    while (ii < fund_first.items.len) {
        const f0 = fund_first.items[ii];
        var l0 = fund_last.items[ii];
        while (l0 - f0 + 1 < qr_supernode_min and ii + 1 < fund_first.items.len and
            parent[l0] == @as(i64, @intCast(fund_first.items[ii + 1])))
        {
            ii += 1;
            l0 = fund_last.items[ii];
        }
        try sup_first.append(arena, f0);
        try sup_last.append(arena, l0);
        ii += 1;
    }
    const ns = sup_first.items.len;

    const col2sup = try arena.alloc(usize, n);
    for (0..ns) |s| {
        for (sup_first.items[s]..sup_last.items[s] + 1) |j| col2sup[j] = s;
    }
    const tree_parent = try arena.alloc(i64, ns);
    for (0..ns) |s| {
        const pa = parent[sup_last.items[s]];
        tree_parent[s] = if (pa < 0) -1 else @intCast(col2sup[@intCast(pa)]);
    }
    const sup_children = try arena.alloc(std.ArrayListUnmanaged(usize), ns);
    for (sup_children) |*l| l.* = .empty;
    for (0..ns) |s| {
        if (tree_parent[s] >= 0) {
            try sup_children[@intCast(tree_parent[s])].append(arena, s);
        }
    }
    // Row permutation pinv (original -> V-space) and its inverse iprow.
    const leftmost = try arena.alloc(i64, m);
    defer arena.free(leftmost);
    @memset(leftmost, @intCast(n));
    for (0..n) |k0| {
        const src = ix(q[k0]);
        for (ix(a.colptr[src])..ix(a.colptr[src + 1])) |p| {
            const r = ix(a.rowval[p]);
            if (@as(i64, @intCast(k0)) < leftmost[r]) leftmost[r] = @intCast(k0);
        }
    }
    const pinv = try qrPinvQr(arena, leftmost, parent, m, n);
    defer arena.free(pinv);
    const iprow = try fac_alloc.alloc(Idx, m);
    errdefer fac_alloc.free(iprow);
    for (0..m) |i| iprow[@intCast(pinv[i])] = @intCast(i);

    // At = transpose(C_perm): CSC with m columns (permuted rows), n rows (column
    // order positions), entries sorted by column position.
    const at_counts = try arena.alloc(usize, m);
    @memset(at_counts, 0);
    var nnz: usize = 0;
    for (0..n) |k0| {
        const src = ix(q[k0]);
        for (ix(a.colptr[src])..ix(a.colptr[src + 1])) |p| {
            const pr = ix(pinv[ix(a.rowval[p])]);
            at_counts[pr] += 1;
            nnz += 1;
        }
    }
    const at_ptr = try arena.alloc(usize, m + 1);
    at_ptr[0] = 0;
    for (0..m) |r0| at_ptr[r0 + 1] = at_ptr[r0] + at_counts[r0];
    const at_row = try arena.alloc(Idx, nnz);
    const at_val = try arena.alloc(Real, nnz);
    {
        const cur = try arena.alloc(usize, m);
        @memcpy(cur, at_ptr[0..m]);
        for (0..n) |k0| {
            const src = ix(q[k0]);
            for (ix(a.colptr[src])..ix(a.colptr[src + 1])) |p| {
                const pr = ix(pinv[ix(a.rowval[p])]);
                const pos = cur[pr];
                at_row[pos] = @intCast(k0);
                at_val[pos] = a.nzval[p];
                cur[pr] = pos + 1;
            }
        }
    }
    const leftmost_perm = try arena.alloc(usize, m);
    for (0..m) |r0| {
        leftmost_perm[r0] = if (at_ptr[r0] < at_ptr[r0 + 1])
            ix(at_row[at_ptr[r0]])
        else
            n;
    }

    // Exact CSR of rows owned by each supernode (built in two passes instead
    // of per-supernode ArrayList growth, avoiding hundreds of small arena
    // allocations/copies per factorization).
    const own_count = try arena.alloc(usize, ns);
    @memset(own_count, 0);
    for (0..m) |r0| {
        const lm = leftmost_perm[r0];
        if (lm < n) own_count[col2sup[lm]] += 1;
    }
    const own_ptr = try arena.alloc(usize, ns + 1);
    own_ptr[0] = 0;
    for (0..ns) |s| own_ptr[s + 1] = own_ptr[s] + own_count[s];
    const own_rows = try arena.alloc(usize, own_ptr[ns]);
    const own_fill = try arena.alloc(usize, ns);
    @memcpy(own_fill, own_ptr[0..ns]);
    for (0..m) |r0| {
        const lm = leftmost_perm[r0];
        if (lm < n) {
            const s0 = col2sup[lm];
            const pos = own_fill[s0];
            own_rows[pos] = r0;
            own_fill[s0] = pos + 1;
        }
    }

    const rows_s = try arena.alloc([]Idx, ns);
    const cols_s = try arena.alloc([]Idx, ns);
    const fronts = try arena.alloc(QrSuperFront, ns);

    // These four per-column/per-row indirection arrays are the hottest state
    // in the front loop; stagger them across cache sets (see ShiftedSlice).
    const sh_cpos = try ShiftedSlice(usize).alloc(arena, n, 1);
    defer sh_cpos.free(arena);
    const cpos = sh_cpos.slice;
    const sh_rpos = try ShiftedSlice(usize).alloc(arena, m, 2);
    defer sh_rpos.free(arena);
    const rpos = sh_rpos.slice;
    const sh_cmark = try ShiftedSlice(i64).alloc(arena, n, 3);
    defer sh_cmark.free(arena);
    const cmark = sh_cmark.slice;
    const sh_rmark = try ShiftedSlice(i64).alloc(arena, m, 4);
    defer sh_rmark.free(arena);
    const rmark = sh_rmark.slice;
    @memset(cmark, -1);
    @memset(rmark, -1);

    const tau = try fac_alloc.alloc(Real, n);
    errdefer fac_alloc.free(tau);
    @memset(tau, 0);

    var cset = std.ArrayListUnmanaged(usize).empty;
    defer cset.deinit(arena);
    try cset.ensureTotalCapacity(arena, n);
    var rset = std.ArrayListUnmanaged(usize).empty;
    defer rset.deinit(arena);
    try rset.ensureTotalCapacity(arena, m);
    var rmap = std.ArrayListUnmanaged(usize).empty;
    defer rmap.deinit(arena);
    try rmap.ensureTotalCapacity(arena, m);

    // Direct column-ordered V/R emission (matches Julia's supernodal_qr):
    // V columns are emitted in ascending column order (supernodes are visited
    // in ascending column index), so no COO round-trip or column sorting is
    // needed. R uses exact per-column capacities from the symbolic colcounts
    // with an overflow COO path for rank-deficient factors.
    var fill_est: usize = 0;
    for (reach_info.colcount) |c| fill_est += c;
    // Symbolic column counts (`ccL`) estimate nnz(V) (rows >= n of a tall
    // input are not counted; the exact need is reserved per supernode
    // below); reserving the estimate once up front prevents the
    // per-supernode worst-case `w*nr` capacity requests from repeatedly
    // growing/copying the V buffers (arena realloc cannot extend in place
    // once later front allocations sit above them).
    var v_est: usize = 0;
    for (reach_info.ccL) |c| v_est += c;
    const est = @max(@max(nnz, fill_est), @max(n, v_est));
    const vp = try fac_alloc.alloc(Idx, n + 1);
    errdefer fac_alloc.free(vp);
    @memset(vp, 0);
    var vi = std.ArrayListUnmanaged(Idx).empty;
    errdefer vi.deinit(fac_alloc);
    var vx = std.ArrayListUnmanaged(Real).empty;
    errdefer vx.deinit(fac_alloc);
    try vi.ensureTotalCapacity(fac_alloc, est);
    try vx.ensureTotalCapacity(fac_alloc, est);
    const rp = try fac_alloc.alloc(Idx, n + 1);
    errdefer fac_alloc.free(rp);
    rp[0] = 0;
    for (0..n) |j| rp[j + 1] = rp[j] + @as(Idx, @intCast(reach_info.colcount[j]));
    const rcap: usize = @intCast(rp[n]);
    const rrow = try fac_alloc.alloc(Idx, rcap);
    errdefer fac_alloc.free(rrow);
    const rval = try fac_alloc.alloc(Real, rcap);
    errdefer fac_alloc.free(rval);
    const sh_rcur = try ShiftedSlice(usize).alloc(arena, n, 5);
    defer sh_rcur.free(arena);
    const rcur = sh_rcur.slice;
    for (0..n) |j| rcur[j] = ix(rp[j]);
    var orow = std.ArrayListUnmanaged(Idx).empty;
    var ocol = std.ArrayListUnmanaged(Idx).empty;
    var oval = std.ArrayListUnmanaged(Real).empty;
    defer {
        orow.deinit(arena);
        ocol.deinit(arena);
        oval.deinit(arena);
    }

    const NB: usize = 8;
    var tmat: [NB * NB]Real = undefined;
    var gbuf: [NB]Real = undefined;
    var wbuf: [NB]Real = undefined;
    var zbuf: [NB]Real = undefined;

    // Lazily allocate the packed-BLAS workspace: it is only needed by the
    // no-host-BLAS compact-WY fallback. Eagerly allocating its multi-MB packed
    // panels on every factorization was pure overhead when host LAPACK/BLAS
    // (the common Julia path) handles the fronts.
    var blas_ws: ?Blas.Workspace = null;
    defer if (blas_ws) |*w| w.deinit();
    var wt_buf: []Real = try arena.alloc(Real, 0);
    defer arena.free(wt_buf);
    var qr_work: []Real = try arena.alloc(Real, 0);
    defer arena.free(qr_work);

    for (0..ns) |s| {
        const f = sup_first.items[s];
        const l = sup_last.items[s];
        const w = l - f + 1;
        const stamp: i64 = @intCast(s);

        // --- columns: leading f..l, then trailing columns ---
        cset.clearRetainingCapacity();
        for (f..l + 1) |j| {
            cmark[j] = stamp;
            cset.appendAssumeCapacity(j);
        }
        for (f..l + 1) |r0| {
            if (leftmost_perm[r0] >= f) {
                for (at_ptr[r0]..at_ptr[r0 + 1]) |p| {
                    const j = ix(at_row[p]);
                    if (cmark[j] != stamp) {
                        cmark[j] = stamp;
                        cset.appendAssumeCapacity(j);
                    }
                }
            }
        }
        for (own_rows[own_ptr[s]..own_ptr[s + 1]]) |r0| {
            if (r0 <= l) continue;
            for (at_ptr[r0]..at_ptr[r0 + 1]) |p| {
                const j = ix(at_row[p]);
                if (cmark[j] != stamp) {
                    cmark[j] = stamp;
                    cset.appendAssumeCapacity(j);
                }
            }
        }
        for (sup_children[s].items) |c| {
            const wc = sup_last.items[c] - sup_first.items[c] + 1;
            const ccols = cols_s[c];
            for (wc..ccols.len) |ci| {
                const j = ix(ccols[ci]);
                if (cmark[j] != stamp) {
                    cmark[j] = stamp;
                    cset.appendAssumeCapacity(j);
                }
            }
        }
        const nc = cset.items.len;
        for (cset.items, 0..) |j, idx| cpos[j] = idx;

        // --- rows: pivot rows f..l first, then trailing rows ---
        rset.clearRetainingCapacity();
        for (f..l + 1) |j| {
            rmark[j] = stamp;
            rset.appendAssumeCapacity(j);
        }
        for (own_rows[own_ptr[s]..own_ptr[s + 1]]) |r0| {
            if (rmark[r0] != stamp) {
                rmark[r0] = stamp;
                rset.appendAssumeCapacity(r0);
            }
        }
        for (sup_children[s].items) |c| {
            const wc = sup_last.items[c] - sup_first.items[c] + 1;
            const crows = rows_s[c];
            for (wc..crows.len) |ri| {
                const r0 = ix(crows[ri]);
                if (rmark[r0] != stamp) {
                    rmark[r0] = stamp;
                    rset.appendAssumeCapacity(r0);
                }
            }
        }
        const nr = rset.items.len;
        if (nr > w) std.mem.sort(usize, rset.items[w..], {}, std.sort.asc(usize));
        for (rset.items, 0..) |r0, idx| rpos[r0] = idx;

        // --- assemble dense frontal ---
        const F = try arena.alloc(Real, nr * nc);
        const front_elems = nr * nc;
        if (kthreads > 1 and front_elems >= (1 << 14)) {
            const zchunks = @min(kthreads, @max(@as(usize, 1), front_elems / 4096));
            if (zchunks > 1) {
                var zctx = ZeroFrontCtx{ .F = F };
                dense_core.runChunked(ZeroFrontCtx, &zctx, front_elems, zchunks, zeroFrontRun, null);
            } else {
                @memset(F, 0);
            }
        } else {
            @memset(F, 0);
        }
        for (f..l + 1) |r0| {
            if (leftmost_perm[r0] >= f) {
                const ridx = rpos[r0];
                for (at_ptr[r0]..at_ptr[r0 + 1]) |p| {
                    const j = ix(at_row[p]);
                    if (cmark[j] == stamp) F[cpos[j] * nr + ridx] = at_val[p];
                }
            }
        }
        for (own_rows[own_ptr[s]..own_ptr[s + 1]]) |r0| {
            if (r0 <= l) continue;
            const ridx = rpos[r0];
            for (at_ptr[r0]..at_ptr[r0 + 1]) |p| {
                const j = ix(at_row[p]);
                if (cmark[j] == stamp) F[cpos[j] * nr + ridx] = at_val[p];
            }
        }
        for (sup_children[s].items) |c| {
            const wc = sup_last.items[c] - sup_first.items[c] + 1;
            const crows = rows_s[c];
            const ccols = cols_s[c];
            const Cf = fronts[c];
            const ncr = Cf.nr - wc;
            const ncc = Cf.nc - wc;
            if (ncr == 0 or ncc == 0) continue;
            rmap.clearRetainingCapacity();
            for (0..ncr) |ri| {
                rmap.appendAssumeCapacity(rpos[ix(crows[wc + ri])]);
            }
            const rmi = rmap.items;
            var contiguous = ncr >= 4;
            const base = rmi[0];
            if (contiguous) {
                var ri: usize = 0;
                while (ri < ncr) : (ri += 1) {
                    if (rmi[ri] != base + ri) {
                        contiguous = false;
                        break;
                    }
                }
            }
            const add_work = ncr *| ncc;
            if (kthreads > 1 and ncc >= 4 and add_work >= 2048) {
                var actx = SupChildAddCtx{
                    .F = F,
                    .nr = nr,
                    .Cf = Cf.data,
                    .cfnr = Cf.nr,
                    .wc = wc,
                    .ncr = ncr,
                    .ncc = ncc,
                    .rmap = rmi,
                    .ccols = ccols,
                    .cpos = cpos,
                    .contiguous = contiguous,
                    .base = base,
                };
                dense_core.runChunked(SupChildAddCtx, &actx, ncc, @min(kthreads, ncc), supChildAddCols, null);
            } else {
                const V4 = @Vector(4, Real);
                for (0..ncc) |ci| {
                    const j = ix(ccols[wc + ci]);
                    const src = Cf.data[(wc + ci) * Cf.nr + wc .. (wc + ci) * Cf.nr + Cf.nr];
                    if (contiguous) {
                        const dst = F[cpos[j] * nr + base ..][0..ncr];
                        var ri: usize = 0;
                        while (ri + 4 <= ncr) : (ri += 4) {
                            const dv: V4 = dst[ri..][0..4].*;
                            const sv: V4 = src[ri..][0..4].*;
                            dst[ri..][0..4].* = dv + sv;
                        }
                        while (ri < ncr) : (ri += 1) dst[ri] += src[ri];
                    } else {
                        const dst = F[cpos[j] * nr .. cpos[j] * nr + nr];
                        var ri: usize = 0;
                        while (ri < ncr) : (ri += 1) {
                            dst[rmi[ri]] += src[ri];
                        }
                    }
                }
            }
        }

        // --- Householder factorization of the leading w columns ---
        // Native floats use host LAPACK blocked QR + Qᵀ trailing update when
        // available (matching Julia's supernodal_qr); otherwise fall back to
        // the compact-WY blocked Householder path below.
        // The blocked compact-WY path with host BLAS-3 GEMM is faster than
        // separate LAPACK geqrf/ormqr calls on the small fronts typical of
        // sparse 2-D grids; use LAPACK only when no host GEMM is available.
        const use_lapack = kthreads <= 1 and dense_core.lapackQrAvailable() and nr >= w and
            (w >= 48 or !dense_core.hostGemmAvailable());
        if (use_lapack) {
            const ncols_work = @max(w, nc - w);
            const need = @max(32 * ncols_work, 1);
            if (qr_work.len < need) {
                arena.free(qr_work);
                qr_work = try arena.alloc(Real, need);
            }
            if (!dense_core.tryGeqrf(F[0 .. nr * w], nr, w, nr, tau[f .. f + w], qr_work))
                return error.Unsupported;
            if (w < nc) {
                if (!dense_core.tryOrmqr(
                    true,
                    nr,
                    nc - w,
                    w,
                    F[0 .. nr * w],
                    nr,
                    tau[f .. f + w],
                    F[w * nr ..],
                    nr,
                    qr_work,
                )) return error.Unsupported;
            }
            // Zero-tail columns: LAPACK leaves tau = 0 for a nonzero diagonal
            // with zero subdiagonal; flip the pivot row to match Jabr's
            // householder convention (`sigma = -alpha`, `tau = 2`).
            for (0..w) |col| {
                const gcol = f + col;
                if (tau[gcol] == 0 and F[col * nr + col] != 0) {
                    tau[gcol] = 2;
                    for (col..nc) |cc| F[cc * nr + col] = -F[cc * nr + col];
                }
            }
            // Leading R entries (upper triangle incl. diagonal). Hoist the
            // per-column R cursor so the dense scan is a tight contiguous loop.
            for (0..w) |col| {
                const grow = f + col;
                const ccol: Idx = @intCast(grow);
                const fcol = F[col * nr .. col * nr + col + 1];
                var pos = rcur[grow];
                const lim = ix(rp[grow + 1]);
                for (fcol, 0..) |v, rr0| {
                    if (v != 0) {
                        if (pos < lim) {
                            rrow[pos] = @intCast(f + rr0);
                            rval[pos] = v;
                            pos += 1;
                        } else {
                            try orow.append(arena, @intCast(f + rr0));
                            try ocol.append(arena, ccol);
                            try oval.append(arena, v);
                        }
                    }
                }
                rcur[grow] = pos;
            }
        } else {
            var kk: usize = 0;
            while (kk < w) {
                const b = @min(NB, w - kk);
                const pen = kk + b;
                for (0..b) |j| {
                    const col = kk + j;
                    const grow = f + col;
                    const ccol: Idx = @intCast(grow);
                    var pos = rcur[grow];
                    const lim = ix(rp[grow + 1]);
                    for (0..col) |rr0| {
                        const v = F[col * nr + rr0];
                        if (v != 0) {
                            if (pos < lim) {
                                rrow[pos] = @intCast(f + rr0);
                                rval[pos] = v;
                                pos += 1;
                            } else {
                                try orow.append(arena, @intCast(f + rr0));
                                try ocol.append(arena, ccol);
                                try oval.append(arena, v);
                            }
                        }
                    }
                    for (kk..col) |r0| F[col * nr + r0] = 0;
                    const x = F[col * nr + col .. col * nr + nr];
                    const hh = householder(x, 0, x.len);
                    tau[grow] = hh.tau;
                    if (hh.sigma != 0) {
                        if (pos < lim) {
                            rrow[pos] = ccol;
                            rval[pos] = hh.sigma;
                            pos += 1;
                        } else {
                            try orow.append(arena, ccol);
                            try ocol.append(arena, ccol);
                            try oval.append(arena, hh.sigma);
                        }
                    }
                    rcur[grow] = pos;
                    if (j + 1 < b) {
                        const ncol_in = pen - col - 1;
                        if (kthreads > 1 and ncol_in >= 4 and ncol_in *| (nr - col) >= 1024) {
                            var actx = SupApplyCtx{ .F = F, .nr = nr, .col = col, .first = col + 1, .tau = hh.tau };
                            dense_core.runChunked(SupApplyCtx, &actx, ncol_in, @min(kthreads, ncol_in), supApplyCols, null);
                        } else {
                            for (col + 1..pen) |cc| {
                                const y = F[cc * nr + col .. cc * nr + nr];
                                const ss = hh.tau * dotDense(x, y);
                                if (ss != 0) axpyDense(y, x, ss);
                            }
                        }
                    }
                }
                if (b == 1) {
                    const col = kk;
                    if (col + 1 < nc) {
                        const tj = tau[f + col];
                        if (tj != 0) {
                            const ncol_out = nc - col - 1;
                            if (kthreads > 1 and ncol_out >= 4 and ncol_out *| (nr - col) >= 2048) {
                                var actx = SupApplyCtx{ .F = F, .nr = nr, .col = col, .first = col + 1, .tau = tj };
                                dense_core.runChunked(SupApplyCtx, &actx, ncol_out, @min(kthreads, ncol_out), supApplyCols, null);
                            } else {
                                const x = F[col * nr + col .. col * nr + nr];
                                for (col + 1..nc) |cc| {
                                    const y = F[cc * nr + col .. cc * nr + nr];
                                    const ss = tj * dotDense(x, y);
                                    if (ss != 0) axpyDense(y, x, ss);
                                }
                            }
                        }
                    }
                } else {
                    for (0..NB * NB) |t| tmat[t] = 0;
                    for (0..b) |j| {
                        const tj = tau[f + kk + j];
                        tmat[j * b + j] = tj;
                        if (j > 0) {
                            const vj = F[(kk + j) * nr + kk .. (kk + j) * nr + nr];
                            for (0..j) |i| {
                                const vvec = F[(kk + i) * nr + kk .. (kk + i) * nr + nr];
                                gbuf[i] = dotDense(vvec, vj);
                            }
                            for (0..j) |i| {
                                var hi: Real = 0;
                                for (0..j) |q0| {
                                    const tt = tmat[i * b + q0];
                                    if (tt != 0) hi += tt * gbuf[q0];
                                }
                                tmat[i * b + j] = -tj * hi;
                            }
                        }
                    }
                    if (pen < nc) {
                        const ncols = nc - pen;
                        const mwork = nr - kk;
                        const work_est = ncols * mwork * b;
                        if (kthreads > 1 and work_est >= 2048) {
                            var pctx = SupPanelColCtx{
                                .F = F,
                                .nr = nr,
                                .kk = kk,
                                .b = b,
                                .first = pen,
                                .tmat = &tmat,
                            };
                            dense_core.runChunked(SupPanelColCtx, &pctx, ncols, @min(kthreads, ncols), supPanelCols, null);
                        } else if (b >= 4 and work_est >= (1 << 12)) {
                            // BLAS-3 compact-WY update directly on the column-major
                            // front views (zero transpose copies):
                            //   Wt = Cᵀ V; Wt ← Wt T; Cᵀ ← Cᵀ - Wt Vᵀ.
                            // Row-major Cᵀ/V views are just slices of F with
                            // leading dimension `nr`; BLAS-3 packs strided operands.
                            if (wt_buf.len < ncols * b) {
                                arena.free(wt_buf);
                                wt_buf = try arena.alloc(Real, ncols * b);
                            }
                            const vt = F[kk * nr + kk ..];
                            const ct = F[pen * nr + kk ..];
                            const wt = wt_buf[0 .. ncols * b];
                            if (!dense_core.tryGemmRowMajor(true, ncols, b, mwork, 1, ct, nr, vt, nr, 0, wt, b)) {
                                if (blas_ws == null) blas_ws = try Blas.Workspace.init(allocator, 1);
                                try Blas.gemmTn(&blas_ws.?, wt, b, ct, nr, vt, nr, ncols, b, mwork, 1, 0, 1, 1 << 12);
                            }
                            // Apply the upper-triangular compact-WY T in place; walk
                            // j0 downward so row[q0] (q0 < j0) is still the old value.
                            for (0..ncols) |r0| {
                                const row = wt[r0 * b .. (r0 + 1) * b];
                                var j0: usize = b;
                                while (j0 > 0) {
                                    j0 -= 1;
                                    var acc: Real = 0;
                                    for (0..j0 + 1) |q0| acc += row[q0] * tmat[q0 * b + j0];
                                    row[j0] = acc;
                                }
                            }
                            if (!dense_core.tryGemmRowMajor(false, ncols, mwork, b, -1, wt, b, vt, nr, 1, ct, nr)) {
                                if (blas_ws == null) blas_ws = try Blas.Workspace.init(allocator, 1);
                                try Blas.gemmNn(&blas_ws.?, ct, nr, wt, b, vt, nr, ncols, mwork, b, -1, 1, 1, 1 << 12);
                            }
                        } else {
                            for (pen..nc) |cc| {
                                const y = F[cc * nr + kk .. cc * nr + nr];
                                for (0..b) |i| {
                                    const vvec = F[(kk + i) * nr + kk .. (kk + i) * nr + nr];
                                    wbuf[i] = dotDense(vvec, y);
                                }
                                for (0..b) |i| {
                                    var zi: Real = 0;
                                    for (0..i + 1) |q0| {
                                        const tt = tmat[q0 * b + i];
                                        if (tt != 0) zi += tt * wbuf[q0];
                                    }
                                    zbuf[i] = zi;
                                }
                                for (0..b) |i| {
                                    if (zbuf[i] != 0) {
                                        const vvec = F[(kk + i) * nr + kk .. (kk + i) * nr + nr];
                                        axpyDense(y, vvec, zbuf[i]);
                                    }
                                }
                            }
                        }
                    }
                }
                kk += b;
            }
        }

        // --- store V (columns of the supernode) ---
        // Reserve this supernode's exact V support. The symbolic `ccL`
        // counts only cover rows < n (the Cholesky pattern of AᵀA), so they
        // undercount Householder vectors reaching the extra rows of a tall
        // matrix; count the emitted entries instead.
        var v_bound: usize = 0;
        for (0..w) |col| {
            v_bound += 1;
            for (F[col * nr + col + 1 .. (col + 1) * nr]) |v| {
                if (v != 0) v_bound += 1;
            }
        }
        try vi.ensureUnusedCapacity(fac_alloc, v_bound);
        try vx.ensureUnusedCapacity(fac_alloc, v_bound);
        {
            var vpos = vi.items.len;
            const vi_alloc = vi.allocatedSlice();
            const vx_alloc = vx.allocatedSlice();
            const rset_items = rset.items;
            for (0..w) |col| {
                const grow = f + col;
                vi_alloc[vpos] = @intCast(grow);
                vx_alloc[vpos] = 1;
                vpos += 1;
                const fcol = F[col * nr .. (col + 1) * nr];
                for (col + 1..nr) |ridx| {
                    const v = fcol[ridx];
                    if (v != 0) {
                        vi_alloc[vpos] = @intCast(rset_items[ridx]);
                        vx_alloc[vpos] = v;
                        vpos += 1;
                    }
                }
                vp[grow + 1] = @intCast(vpos);
            }
            vi.items.len = vpos;
            vx.items.len = vpos;
        }

        // --- store R entries in the supernode's rows for trailing columns ---
        // Traverse the trailing front block column-major (contiguous F columns)
        // and hoist the R cursor per target column.
        if (kthreads > 1 and nc > w and (nc - w) >= 4 and (nc - w) *| w >= 1024) {
            var all_fit = true;
            for (w..nc) |ci| {
                const cidx = cset.items[ci];
                if (rcur[cidx] + w > ix(rp[cidx + 1])) {
                    all_fit = false;
                    break;
                }
            }
            if (all_fit) {
                var rctx = SupREmitCtx{
                    .F = F,
                    .nr = nr,
                    .w = w,
                    .f = f,
                    .first = w,
                    .cset = cset.items,
                    .rcur = rcur,
                    .rp = rp,
                    .rrow = rrow,
                    .rval = rval,
                };
                dense_core.runChunked(SupREmitCtx, &rctx, nc - w, @min(kthreads, nc - w), supREmitCols, null);
            } else {
                for (w..nc) |ci| {
                    const ccol: Idx = @intCast(cset.items[ci]);
                    const cidx = ix(ccol);
                    const fbase = ci * nr;
                    var pos = rcur[cidx];
                    const lim = ix(rp[cidx + 1]);
                    for (0..w) |rloc| {
                        const v = F[fbase + rloc];
                        if (v != 0) {
                            if (pos < lim) {
                                rrow[pos] = @intCast(f + rloc);
                                rval[pos] = v;
                                pos += 1;
                            } else {
                                try orow.append(arena, @intCast(f + rloc));
                                try ocol.append(arena, ccol);
                                try oval.append(arena, v);
                            }
                        }
                    }
                    rcur[cidx] = pos;
                }
            }
        } else {
            for (w..nc) |ci| {
                const ccol: Idx = @intCast(cset.items[ci]);
                const cidx = ix(ccol);
                const fbase = ci * nr;
                var pos = rcur[cidx];
                const lim = ix(rp[cidx + 1]);
                for (0..w) |rloc| {
                    const v = F[fbase + rloc];
                    if (v != 0) {
                        if (pos < lim) {
                            rrow[pos] = @intCast(f + rloc);
                            rval[pos] = v;
                            pos += 1;
                        } else {
                            try orow.append(arena, @intCast(f + rloc));
                            try ocol.append(arena, ccol);
                            try oval.append(arena, v);
                        }
                    }
                }
                rcur[cidx] = pos;
            }
        }

        // Save the front and row/column lists for this supernode's parent.
        const cs = try arena.alloc(Idx, nc);
        for (cset.items, 0..) |v, i| cs[i] = @intCast(v);
        cols_s[s] = cs;
        const rs = try arena.alloc(Idx, nr);
        for (rset.items, 0..) |v, i| rs[i] = @intCast(v);
        rows_s[s] = rs;
        fronts[s] = .{ .data = F, .nr = nr, .nc = nc, .w = w };
    }

    const vrow = try vi.toOwnedSlice(fac_alloc);
    errdefer fac_alloc.free(vrow);
    const vval = try vx.toOwnedSlice(fac_alloc);
    errdefer fac_alloc.free(vval);
    try sortQrColumnsIfNeeded(arena, vp, vrow, vval, n);
    const V = QrCsc{ .ptr = vp, .row = vrow, .val = vval };
    var R: QrCsc = undefined;
    var r_alloc_len: usize = 0;
    if (orow.items.len == 0) {
        var compact = false;
        for (0..n) |j| {
            if (rcur[j] != ix(rp[j + 1])) {
                compact = true;
                break;
            }
        }
        if (compact) {
            // Compact in place: the packed destination starts are always <= the
            // original per-column starts, so moving each column left with a
            // forward copy is safe. Keeping the original allocations avoids
            // reallocating/re-faulting ~7 MB of R storage every call; the
            // trimmed slice lengths are restored from `r_alloc_len` in deinit.
            const raw_len = rrow.len;
            var old_start: usize = 0;
            var dst: usize = 0;
            for (0..n) |j| {
                const old_next = ix(rp[j + 1]);
                const len = rcur[j] - old_start;
                if (len > 0 and dst != old_start) {
                    std.mem.copyForwards(Idx, rrow[dst .. dst + len], rrow[old_start .. old_start + len]);
                    std.mem.copyForwards(Real, rval[dst .. dst + len], rval[old_start .. old_start + len]);
                }
                dst += len;
                rp[j + 1] = @intCast(dst);
                old_start = old_next;
            }
            r_alloc_len = raw_len;
            const rrow_trim = rrow[0..dst];
            const rval_trim = rval[0..dst];
            try sortQrColumnsIfNeeded(arena, rp, rrow_trim, rval_trim, n);
            R = .{ .ptr = rp, .row = rrow_trim, .val = rval_trim };
        } else {
            try sortQrColumnsIfNeeded(arena, rp, rrow, rval, n);
            R = .{ .ptr = rp, .row = rrow, .val = rval };
        }
    } else {
        // Rare rank-deficient overflow: rebuild via the sorted COO path.
        var cr = std.ArrayListUnmanaged(Idx).empty;
        defer cr.deinit(arena);
        var cc = std.ArrayListUnmanaged(Idx).empty;
        defer cc.deinit(arena);
        var cv = std.ArrayListUnmanaged(Real).empty;
        defer cv.deinit(arena);
        for (0..n) |j| {
            for (ix(rp[j])..rcur[j]) |p| {
                try cr.append(arena, rrow[p]);
                try cc.append(arena, @intCast(j));
                try cv.append(arena, rval[p]);
            }
        }
        try cr.appendSlice(arena, orow.items);
        try cc.appendSlice(arena, ocol.items);
        try cv.appendSlice(arena, oval.items);
        fac_alloc.free(rp);
        fac_alloc.free(rrow);
        fac_alloc.free(rval);
        R = try qrCooToCsc(fac_alloc, n, cr.items, cc.items, cv.items);
    }
    errdefer {
        fac_alloc.free(V.ptr);
        fac_alloc.free(V.row);
        fac_alloc.free(V.val);
        fac_alloc.free(R.ptr);
        fac_alloc.free(R.row);
        fac_alloc.free(R.val);
    }

    const qo = try fac_alloc.alloc(Idx, n);
    errdefer fac_alloc.free(qo);
    const iq = try fac_alloc.alloc(Idx, n);
    errdefer fac_alloc.free(iq);
    for (q, 0..) |v, i| {
        qo[i] = v;
        iq[ix(v)] = @intCast(i);
    }
    const work = try fac_alloc.alloc(Real, m);
    errdefer fac_alloc.free(work);
    @memset(work, 0);

    return .{
        .allocator = allocator,
        .m = m,
        .n = n,
        .full = full,
        .dense_storage = false,
        .vp = V.ptr,
        .vi = V.row,
        .vx = V.val,
        .rp = R.ptr,
        .ri = R.row,
        .rx = R.val,
        .tau = tau,
        .q = qo,
        .iq = iq,
        .iprow = iprow,
        .work = work,
        .rtol = 0,
        .rank_revealing = false,
        .ri_alloc_len = r_alloc_len,
        .rx_alloc_len = r_alloc_len,
        .arena = fa.take(),
    };
}

pub const Options = struct {
    method: Method = .simplicial,
    ordering: Ordering = .natural,
    /// Explicit column permutation (takes precedence, like the Julia implementation's `perm`).
    perm: ?[]const Idx = null,
    rtol: Real = 0.0,
    full: bool = false,
    /// Requested worker count for the Supernodal front kernels.
    threads: usize = 1,
};

/// Build the 0-based column permutation for `opts`.
pub fn resolvePerm(allocator: std.mem.Allocator, a: Csc, opts: Options) ![]Idx {
    const n = a.n;
    if (opts.perm) |p| {
        try checkPermutation(allocator, p, n);
        const q = try allocator.alloc(Idx, n);
        @memcpy(q, p);
        return q;
    }
    switch (opts.ordering) {
        .natural => {
            const q = try allocator.alloc(Idx, n);
            for (0..n) |i| q[i] = @intCast(i);
            return q;
        },
        .perm => return error.MissingPermutation,
        .colamd => return colamdPerm(allocator, a),
    }
}

/// COLAMD column ordering: convert the borrowed 0-based `Csc` into the
/// 1-based `matrices.Mat` the shared ordering port consumes, run it, and
/// return the 0-based `q[new] = old`.
fn colamdPerm(allocator: std.mem.Allocator, a: Csc) ![]Idx {
    const n = a.n;
    const nnz = a.nnz();
    // Worst-case upper-triangular R fill n(n+1)/2 within the natural-order
    // early-out threshold means COLAMD returns the identity; skip building the
    // 1-based matrix copy (dense-backed QR/LU ordering fast path).
    const n128: u128 = @intCast(n);
    const max_natfill: u128 = n128 * (n128 + 1) / 2;
    if (max_natfill <= 2 * @as(u128, @intCast(nnz)) + @as(u128, @intCast(n))) {
        const q = try allocator.alloc(Idx, n);
        for (0..n) |k| q[k] = @intCast(k);
        return q;
    }
    // Julia `_qr_narrow_banded` early-out: `bw^2 <= n` means the natural-order
    // R fill is already small, so COLAMD returns the identity. Restrict this
    // shortcut to small/medium patterns: beyond `n > 1024` the native COLAMD
    // ordering finds substantially lower fill than natural order on 2-D grids
    // (e.g. lap2d N>=60), so keep it enabled there.
    if (n <= 1024 and a.m >= n) {
        var narrow = true;
        var j: usize = 0;
        outer: while (j < n) : (j += 1) {
            for (ix(a.colptr[j])..ix(a.colptr[j + 1])) |p| {
                const r = ix(a.rowval[p]);
                const d = if (r >= j) r - j else j - r;
                const d128: u128 = @intCast(d);
                if (d128 * d128 > @as(u128, @intCast(n))) {
                    narrow = false;
                    break :outer;
                }
            }
        }
        if (narrow) {
            const q = try allocator.alloc(Idx, n);
            for (0..n) |k| q[k] = @intCast(k);
            return q;
        }
    }
    const phash = qrPatternHash(a.m, a.n, nnz, a.colptr, a.rowval, null);
    if (try lookupQrPermCache(allocator, a, phash)) |hit| return hit;
    var mat = matrices.Mat{
        .dim = 0,
        .N = 0,
        .n = @intCast(n),
        .nnz = @intCast(nnz),
        .colptr = try allocator.alloc(Idx, n + 1),
        .rowval = try allocator.alloc(Idx, nnz),
        // COLAMD only reads the sparsity pattern; borrow the values instead of
        // copying `nnz` reals on every ordering call.
        .nzval = @constCast(a.nzval),
    };
    defer allocator.free(mat.colptr);
    defer allocator.free(mat.rowval);
    for (a.colptr, 0..) |v, i| mat.colptr[i] = v + 1;
    for (a.rowval, 0..) |v, i| mat.rowval[i] = v + 1;
    var perm = try ord_extra.colamd(allocator, &mat);
    defer perm.deinit(allocator);
    const q = try allocator.alloc(Idx, n);
    for (0..n) |k| q[k] = perm.p[k + 1] - 1;
    storeQrPermCache(a, q, phash);
    return q;
}

/// the Julia implementation's `:auto` choice, restricted to the **sparse** backend (NODENSE): the
/// simplicial Householder kernel always. The dense backend (`denseQr`) is never
/// auto-selected so a sparse input cannot be materialized as a dense `m x n`
/// factor; request it explicitly with `method = .dense`.
pub fn autoMethod(a: Csc) Method {
    // Matches Julia's `_auto_qr_method`: large sparse patterns with at least
    // 4·n nonzeros (2-D/3-D grids) take the compact-WY supernodal backend.
    // Square dense patterns benefit from the supernodal BLAS-3 fronts from a
    // slightly smaller size (e.g. n=120 dense indefinite); rectangular and
    // banded/low-fill patterns stay on the simplicial kernel.
    if (a.m == a.n and a.n >= 96 and
        @as(u128, a.nnz()) * 2 >= @as(u128, a.n) * @as(u128, a.n)) return .supernodal;
    if (a.n >= 128 and a.nnz() >= 4 * a.n) return .supernodal;
    return .simplicial;
}

/// Factor `Aq` (`Aq[:,k] = A[:,q[k]]`) as `Aq = Q R`.
pub fn qr(allocator: std.mem.Allocator, a: Csc, opts: Options) !QrFactor {
    if (a.m < a.n) return error.DimensionMismatch;
    if (a.n == 0) return error.EmptyMatrix;
    // the Julia implementation's `:auto` picks the dense backend for at least half-dense patterns
    // and skips the (cubic-guard) COLAMD ordering in that case.
    const auto_dense = opts.method == .auto and autoMethod(a) == .dense;
    const method: Method = if (opts.method == .auto)
        autoMethod(a)
    else
        opts.method;
    const eff = if (auto_dense) Options{
        .method = method,
        .ordering = .natural,
        .perm = opts.perm,
        .rtol = opts.rtol,
        .full = opts.full,
        .threads = opts.threads,
    } else opts;
    const q = try resolvePerm(allocator, a, eff);
    defer allocator.free(q);
    var f = switch (method) {
        .simplicial => try simplicialQr(allocator, a, q, opts.full, opts.threads),
        .supernodal => try supernodalQr(allocator, a, q, opts.full, opts.threads),
        .dense => try denseQr(allocator, a, q, opts.full, opts.threads),
        .auto => unreachable,
    };
    f.rtol = opts.rtol;
    f.q_identity = permIsIdentity(f.q);
    f.iprow_identity = permIsIdentity(f.iprow);
    return f;
}

/// Wide-matrix QR (`m < n`). A square/tall Householder `qr` does not exist for
/// a wide operand; the complete orthogonal factorization is the LQ
/// `A = L Q` (computed as the QR of `Aᵀ`), whose transpose reads as a wide
/// "Q R" with `Q_w = Qᵀ` (orthonormal rows) and `R_w = Lᵀ`. `lqSolve` returns
/// the minimum-norm least-squares solution. Errors on `m >= n` (use `qr`).
pub fn qrWide(allocator: std.mem.Allocator, a: Csc, opts: Options) !LqFactor {
    if (a.m >= a.n) return error.DimensionMismatch;
    if (a.n == 0) return error.EmptyMatrix;
    var eff = opts;
    // A column reordering of A is a row reordering of A^T; it does not reduce
    // the fill of the thin LQ factor, so :colamd is treated as :natural unless
    // an explicit permutation is supplied (matches the Julia `wide_qr`).
    if (eff.perm == null and eff.ordering == .colamd) eff.ordering = .natural;
    return lqOptions(allocator, a, eff);
}

// ---------------------------------------------------------------------------
// Sparse matrix helpers
// ---------------------------------------------------------------------------

/// `out[:, k] = a[:, q[k]]` (the Julia `_permute_columns`).
pub fn permuteColumns(allocator: std.mem.Allocator, a: Csc, q: []const Idx) !OwnedCsc {
    try checkPermutation(allocator, q, a.n);
    const colptr = try allocator.alloc(Idx, a.n + 1);
    errdefer allocator.free(colptr);
    colptr[0] = 0;
    for (0..a.n) |k| {
        const src = ix(q[k]);
        colptr[k + 1] = colptr[k] + (a.colptr[src + 1] - a.colptr[src]);
    }
    const nnz = ix(colptr[a.n]);
    const rowval = try allocator.alloc(Idx, nnz);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(Real, nnz);
    errdefer allocator.free(nzval);
    for (0..a.n) |k| {
        const src = ix(q[k]);
        const s0 = ix(a.colptr[src]);
        const s1 = ix(a.colptr[src + 1]);
        const len = s1 - s0;
        @memcpy(rowval[ix(colptr[k])..][0..len], a.rowval[s0..s1]);
        @memcpy(nzval[ix(colptr[k])..][0..len], a.nzval[s0..s1]);
    }
    return .{
        .allocator = allocator,
        .m = a.m,
        .n = a.n,
        .colptr = colptr,
        .rowval = rowval,
        .nzval = nzval,
    };
}

/// Sparse transpose (row indices stay ascending inside every output column).
pub fn transpose(allocator: std.mem.Allocator, a: Csc) !OwnedCsc {
    const m = a.m;
    const n = a.n;
    const rowcount = try allocator.alloc(Idx, m + 1);
    errdefer allocator.free(rowcount);
    @memset(rowcount, 0);
    for (a.rowval) |r| rowcount[ix(r) + 1] += 1;
    for (0..m) |i| rowcount[i + 1] += rowcount[i];
    const nnz = a.rowval.len;
    const rowval = try allocator.alloc(Idx, nnz);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(Real, nnz);
    errdefer allocator.free(nzval);
    const pos = try allocator.alloc(Idx, m);
    defer allocator.free(pos);
    @memcpy(pos, rowcount[0..m]);
    for (0..n) |j| {
        for (ix(a.colptr[j])..ix(a.colptr[j + 1])) |p| {
            const i = ix(a.rowval[p]);
            rowval[ix(pos[i])] = @intCast(j);
            nzval[ix(pos[i])] = a.nzval[p];
            pos[i] += 1;
        }
    }
    return .{
        .allocator = allocator,
        .m = n,
        .n = m,
        .colptr = rowcount,
        .rowval = rowval,
        .nzval = nzval,
    };
}

/// Dense column-major `m x n` materialization of a CSC matrix.
pub fn toDense(allocator: std.mem.Allocator, a: Csc) ![]Real {
    const out = try allocator.alloc(Real, a.m * a.n);
    @memset(out, 0);
    for (0..a.n) |j| {
        for (ix(a.colptr[j])..ix(a.colptr[j + 1])) |p| {
            out[j * a.m + ix(a.rowval[p])] = a.nzval[p];
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Q operator (qoperator.jl)
// ---------------------------------------------------------------------------

/// Apply `H_k` to `y` (length `m`).
pub inline fn applyReflector(f: *const QrFactor, k: usize, y: []Real) void {
    if (f.tau[k] == 0) return;
    const p0 = ix(f.vp[k]);
    const p1 = ix(f.vp[k + 1]);
    if (f.dense_storage) {
        // The dense-backed column k covers rows k..m-1 contiguously.
        applyReflectorDense(f.tau[k], f.vx[p0..p1], y[ix(f.vi[p0])..][0 .. p1 - p0]);
    } else if (p1 - p0 <= 2) {
        const vi = f.vi[p0..p1];
        const vx = f.vx[p0..p1];
        var s: Real = 0;
        for (vi, vx) |r, v| s += v * y[ix(r)];
        s *= f.tau[k];
        if (s != 0) {
            for (vi, vx) |r, v| y[ix(r)] -= v * s;
        }
    } else {
        sparseApply(f.vi[p0..p1], f.vx[p0..p1], f.tau[k], y);
    }
}

/// Apply the Householder product `Q_perm`/`Q_perm^T` directly in V-space
/// (`y.len == m`), without the row-permutation wrapper.
fn applyQPermVec(f: *const QrFactor, y: []Real, rev: bool) void {
    const n = f.n;
    const tau = f.tau;
    const vp = f.vp;
    const vi = f.vi;
    const vx = f.vx;
    if (f.dense_storage) {
        if (rev) {
            var k = n;
            while (k > 0) {
                k -= 1;
                const t = tau[k];
                if (t == 0) continue;
                const p0 = ix(vp[k]);
                const p1 = ix(vp[k + 1]);
                applyReflectorDense(t, vx[p0..p1], y[ix(vi[p0])..][0 .. p1 - p0]);
            }
        } else {
            for (0..n) |k| {
                const t = tau[k];
                if (t == 0) continue;
                const p0 = ix(vp[k]);
                const p1 = ix(vp[k + 1]);
                applyReflectorDense(t, vx[p0..p1], y[ix(vi[p0])..][0 .. p1 - p0]);
            }
        }
        return;
    }
    if (rev) {
        var k = n;
        while (k > 0) {
            k -= 1;
            const t = tau[k];
            if (t == 0) continue;
            const p0 = ix(vp[k]);
            const p1 = ix(vp[k + 1]);
            if (p1 - p0 <= 2) {
                var s: Real = 0;
                for (vi[p0..p1], vx[p0..p1]) |r, v| s += v * y[ix(r)];
                s *= t;
                if (s != 0) for (vi[p0..p1], vx[p0..p1]) |r, v| {
                    y[ix(r)] -= v * s;
                };
            } else {
                sparseApply(vi[p0..p1], vx[p0..p1], t, y);
            }
        }
    } else {
        for (0..n) |k| {
            const t = tau[k];
            if (t == 0) continue;
            const p0 = ix(vp[k]);
            const p1 = ix(vp[k + 1]);
            if (p1 - p0 <= 2) {
                var s: Real = 0;
                for (vi[p0..p1], vx[p0..p1]) |r, v| s += v * y[ix(r)];
                s *= t;
                if (s != 0) for (vi[p0..p1], vx[p0..p1]) |r, v| {
                    y[ix(r)] -= v * s;
                };
            } else {
                sparseApply(vi[p0..p1], vx[p0..p1], t, y);
            }
        }
    }
}

/// Public `Q` operator: `Q = P^{-1} Q_perm` with `iprow` the V-space row
/// permutation (`(P b)[p] = b[iprow[p]]`), so `Q R = A[:, q]` and
/// `Q^T b = Q_perm^T P b`. `rev = true` applies `Q`, `rev = false` `Q^T`.
pub fn applyQVec(f: *const QrFactor, y: []Real, rev: bool) void {
    std.debug.assert(y.len == f.m);
    if (f.iprow_identity) {
        applyQPermVec(f, y, rev);
        return;
    }
    const buf = f.work;
    if (rev) {
        @memcpy(buf[0..f.m], y);
        applyQPermVec(f, buf[0..f.m], true);
        for (0..f.m) |p| y[ix(f.iprow[p])] = buf[p];
    } else {
        for (0..f.m) |p| buf[p] = y[ix(f.iprow[p])];
        applyQPermVec(f, buf[0..f.m], false);
        @memcpy(y, buf[0..f.m]);
    }
}

/// Apply `Q`/`Q^T` to every column of a column-major `m x ncols` matrix.
pub fn applyQMat(f: *const QrFactor, y: []Real, ncols: usize, rev: bool) void {
    std.debug.assert(y.len == f.m * ncols);
    for (0..ncols) |c| applyQVec(f, y[c * f.m .. (c + 1) * f.m], rev);
}

/// Dense column-major `m x cols` matrix of the first `cols` columns of `Q`
/// (`Q e_c` for `c < cols`), built with the stored reflectors and row
/// permutation.
pub fn buildQ(allocator: std.mem.Allocator, f: *const QrFactor, cols: usize) ![]Real {
    std.debug.assert(cols <= f.m);
    const out = try allocator.alloc(Real, f.m * cols);
    @memset(out, 0);
    for (0..cols) |c| {
        out[c * f.m + c] = 1;
        applyQVec(f, out[c * f.m .. (c + 1) * f.m], true);
    }
    return out;
}

/// Least-squares / minimum-norm solve `min ||Aq x - b||` for the factor:
/// `y = Q^T b`, back-substitute `R y[0..n]`, scatter `x[q[k]] = y[k]`.
pub fn solve(allocator: std.mem.Allocator, f: *const QrFactor, b: []const Real) ![]Real {
    if (b.len != f.m) return error.DimensionMismatch;
    const y = try allocator.alloc(Real, f.m);
    var y_owned = true;
    defer if (y_owned) allocator.free(y);
    for (0..f.m) |p| y[p] = b[ix(f.iprow[p])];
    applyQPermVec(f, y, false);

    const th = f.threshold();
    // Rank-deficient rank-revealing / rtol solves use the Moore–Penrose
    // pseudoinverse of R (minimum-norm solution), matching the Julia `_qr_solve!`.
    if (f.rank_revealing or f.rtol > 0) {
        var deficient = false;
        for (0..f.n) |j| {
            if (@abs(f.diagonal(j)) <= th) {
                deficient = true;
                break;
            }
        }
        if (deficient) {
            const R = try allocator.alloc(Real, f.n * f.n);
            defer allocator.free(R);
            @memset(R, 0);
            for (0..f.n) |j| {
                for (0..f.n) |i| R[i + j * f.n] = f.rEntry(i, j);
            }
            const z = try allocator.alloc(Real, f.n);
            defer allocator.free(z);
            try dense_core.densePinvSolve(allocator, R, f.n, f.rtol, y[0..f.n], z);
            const x = try allocator.alloc(Real, f.n);
            for (0..f.n) |k| x[ix(f.q[k])] = z[k];
            return x;
        }
    }
    if (f.dense_storage) {
        // Dense-backed R: column j stores rows 0..j contiguously with the
        // diagonal at the last position (no per-column diagonal search).
        var j = f.n;
        while (j > 0) {
            j -= 1;
            const p0 = ix(f.rp[j]);
            const p1 = ix(f.rp[j + 1]);
            const d = if (p1 > p0 and f.ri[p1 - 1] == j) f.rx[p1 - 1] else 0;
            if (@abs(d) <= th) {
                y[j] = 0;
            } else {
                y[j] /= d;
            }
            const yj = y[j];
            if (yj != 0) {
                var p = p0;
                while (p < p1) : (p += 1) {
                    const i = f.ri[p];
                    if (i == j) continue;
                    y[ix(i)] -= f.rx[p] * yj;
                }
            }
        }
    } else {
        // Upper-triangular columns are row-sorted, so a present diagonal is
        // the last stored entry; an absent trailing diagonal means R[j,j]=0.
        var j = f.n;
        while (j > 0) {
            j -= 1;
            const p0 = ix(f.rp[j]);
            const p1 = ix(f.rp[j + 1]);
            const has_diag = p1 > p0 and f.ri[p1 - 1] == j;
            const d = if (has_diag) f.rx[p1 - 1] else 0;
            if (!has_diag or @abs(d) <= th) {
                y[j] = 0;
            } else {
                y[j] /= d;
            }
            const yj = y[j];
            if (yj != 0) {
                const pend = if (has_diag) p1 - 1 else p1;
                var p = p0;
                while (p < pend) : (p += 1) {
                    y[ix(f.ri[p])] -= f.rx[p] * yj;
                }
            }
        }
    }
    var ident = true;
    for (0..f.n) |k| {
        if (ix(f.q[k]) != k) {
            ident = false;
            break;
        }
    }
    if (ident) {
        if (f.m == f.n) {
            y_owned = false;
            return y;
        }
        if (allocator.resize(y, f.n)) {
            y_owned = false;
            return y.ptr[0..f.n];
        }
    }
    const x = try allocator.alloc(Real, f.n);
    for (0..f.n) |k| x[ix(f.q[k])] = y[k];
    return x;
}

/// In-place-output QR least-squares solve writing directly into `x` (`len n`)
/// using caller scratch `work` (`len m`). `b` and `x` may alias. Preserves the
/// rank-revealing Moore–Penrose fallback (which allocates its dense `R`/`z`
/// only on the rare deficient path).
pub fn solveInto(
    allocator: std.mem.Allocator,
    f: *const QrFactor,
    b: []const Real,
    x: []Real,
    noalias work: []Real,
) !void {
    if (b.len != f.m or x.len != f.n) return error.DimensionMismatch;
    if (work.len < f.m) return error.BadWorkspace;
    const y = work[0..f.m];
    if (f.iprow_identity) {
        @memcpy(y, b[0..f.m]);
    } else {
        for (0..f.m) |p| y[p] = b[ix(f.iprow[p])];
    }
    applyQPermVec(f, y, false);

    const th = f.threshold();
    if (f.rank_revealing or f.rtol > 0) {
        var deficient = false;
        for (0..f.n) |j| {
            if (@abs(f.diagonal(j)) <= th) {
                deficient = true;
                break;
            }
        }
        if (deficient) {
            const R = try allocator.alloc(Real, f.n * f.n);
            defer allocator.free(R);
            @memset(R, 0);
            for (0..f.n) |j| {
                for (0..f.n) |i| R[i + j * f.n] = f.rEntry(i, j);
            }
            const z = try allocator.alloc(Real, f.n);
            defer allocator.free(z);
            try dense_core.densePinvSolve(allocator, R, f.n, f.rtol, y[0..f.n], z);
            if (f.q_identity) {
                @memcpy(x[0..f.n], z[0..f.n]);
            } else {
                for (0..f.n) |k| x[ix(f.q[k])] = z[k];
            }
            return;
        }
    }
    if (f.dense_storage) {
        var j = f.n;
        while (j > 0) {
            j -= 1;
            const p0 = ix(f.rp[j]);
            const p1 = ix(f.rp[j + 1]);
            const has_diag = p1 > p0 and f.ri[p1 - 1] == j;
            const d = if (has_diag) f.rx[p1 - 1] else 0;
            if (!has_diag or @abs(d) <= th) {
                y[j] = 0;
            } else {
                y[j] /= d;
            }
            const yj = y[j];
            if (yj != 0) {
                const pend = if (has_diag) p1 - 1 else p1;
                if (pend > p0 and f.ri[p0] == 0) {
                    axpyDense(y[0 .. pend - p0], f.rx[p0..pend], yj);
                } else {
                    var p = p0;
                    while (p < pend) : (p += 1) {
                        y[ix(f.ri[p])] -= f.rx[p] * yj;
                    }
                }
            }
        }
    } else {
        var j = f.n;
        while (j > 0) {
            j -= 1;
            const p0 = ix(f.rp[j]);
            const p1 = ix(f.rp[j + 1]);
            const has_diag = p1 > p0 and f.ri[p1 - 1] == j;
            const d = if (has_diag) f.rx[p1 - 1] else 0;
            if (!has_diag or @abs(d) <= th) {
                y[j] = 0;
            } else {
                y[j] /= d;
            }
            const yj = y[j];
            if (yj != 0) {
                const pend = if (has_diag) p1 - 1 else p1;
                if (pend > p0) {
                    const r0 = ix(f.ri[p0]);
                    const rlast = ix(f.ri[pend - 1]);
                    const len = pend - p0;
                    if (rlast >= r0 and rlast - r0 + 1 == len and r0 <= y.len - len) {
                        axpyDense(y[r0 .. r0 + len], f.rx[p0..pend], yj);
                        continue;
                    }
                }
                var p = p0;
                while (p < pend) : (p += 1) {
                    y[ix(f.ri[p])] -= f.rx[p] * yj;
                }
            }
        }
    }
    if (f.q_identity) {
        @memcpy(x[0..f.n], y[0..f.n]);
    } else {
        for (0..f.n) |k| x[ix(f.q[k])] = y[k];
    }
}

// ---------------------------------------------------------------------------
// LQ (`lq.jl`: LQ of a wide matrix via QR of its transpose)
// ---------------------------------------------------------------------------

/// LQ factor `A = L Q` of an `m x n` matrix with `m <= n`: `L` is `m x m`
/// lower triangular and `Q` is `m x n` with orthonormal rows. Computed as the
/// QR of `A^T` (the Julia `lq`), so `L = R^T` and `Q` is the first `m` rows of the
/// QR `Q` operator of `A^T`.
pub const LqFactor = struct {
    allocator: std.mem.Allocator,
    m: usize,
    n: usize,
    qr: QrFactor,
    /// 0-based column permutation of the original wide matrix: the QR factor
    /// `qr` is of `A[:, q]^T` (`q.len == n`).
    q: []Idx,
    /// Inverse of `q`: `iq[q[k]] = k`.
    iq: []Idx,
    /// Cached identity flag for the LQ column permutation.
    q_identity: bool = false,
    /// Pooled backing arena for the outer `q`/`iq` on the C-allocator path;
    /// null for non-C allocators, which own/free both slices directly.
    arena: ?std.heap.ArenaAllocator = null,

    pub fn deinit(self: *LqFactor) void {
        self.qr.deinit();
        if (self.arena) |*a| {
            g_lq_factor_pool.release(a, true);
            self.* = undefined;
            return;
        }
        self.allocator.free(self.q);
        self.allocator.free(self.iq);
        self.* = undefined;
    }

    pub fn rank(self: *const LqFactor) usize {
        return self.qr.rank();
    }

    /// `L[i, j]` (`i >= j`), 0 above the diagonal.
    pub fn lEntry(self: *const LqFactor, i: usize, j: usize) Real {
        if (i < j) return 0;
        return self.qr.rEntry(j, i);
    }
};

pub fn lq(allocator: std.mem.Allocator, a: Csc, method: Method) !LqFactor {
    return lqOptions(allocator, a, .{ .method = method, .ordering = .natural });
}

pub fn lqOptions(allocator: std.mem.Allocator, a: Csc, opts: Options) !LqFactor {
    if (a.m > a.n) return error.DimensionMismatch;
    if (a.m == 0) return error.EmptyMatrix;
    const n = a.n;
    var la = FactorArena.init(allocator, &g_lq_factor_pool);
    defer la.releaseOnError();
    const lqa = la.alloc();
    const q = try lqa.alloc(Idx, n);
    errdefer lqa.free(q);
    if (opts.perm) |p| {
        try checkPermutation(allocator, p, n);
        @memcpy(q, p);
    } else if (opts.ordering == .perm) {
        return error.MissingPermutation;
    } else {
        for (0..n) |k| q[k] = @intCast(k);
    }
    const iq = try lqa.alloc(Idx, n);
    errdefer lqa.free(iq);
    for (q, 0..) |src, k| iq[ix(src)] = @intCast(k);

    var ap_owned: ?OwnedCsc = null;
    defer if (ap_owned) |*ap| ap.deinit();
    var ause = a;
    if (opts.perm != null) {
        var ident = true;
        for (q, 0..) |src, k| {
            if (ix(src) != k) {
                ident = false;
                break;
            }
        }
        if (!ident) {
            ap_owned = try permuteColumns(allocator, a, q);
            ause = ap_owned.?.view();
        }
    }
    var at = try transpose(allocator, ause);
    defer at.deinit();
    const f = try qr(allocator, at.view(), .{
        .method = opts.method,
        .ordering = .natural,
        .rtol = opts.rtol,
        .full = opts.full,
        .threads = opts.threads,
    });
    return .{
        .allocator = allocator,
        .m = a.m,
        .n = a.n,
        .qr = f,
        .q = q,
        .iq = iq,
        .q_identity = permIsIdentity(q),
        .arena = la.take(),
    };
}

/// Minimum-norm solve `A x = b` for the wide LQ factor:
/// `z = L \ b`, then `x = Q^T [z; 0]` (the Julia `ldiv!(::LqFactor, ...)`).
pub fn lqSolve(allocator: std.mem.Allocator, f: *const LqFactor, b: []const Real) ![]Real {
    if (b.len != f.m) return error.DimensionMismatch;
    const x = try allocator.alloc(Real, f.n);
    errdefer allocator.free(x);
    @memset(x, 0);
    @memcpy(x[0..f.m], b);
    const th = f.qr.threshold();
    // Forward substitution for L = R^T: row j of L is column j of R
    // (`L[j,i] = R[i,j]` for i < j), and R is stored CSC by columns, so each
    // RHS row j is one contiguous scan of column j of R: O(nnz(R)) total.
    const R = &f.qr;
    for (0..f.m) |j| {
        var s: Real = 0;
        var d: Real = 0;
        for (ix(R.rp[j])..ix(R.rp[j + 1])) |p| {
            const i = ix(R.ri[p]);
            if (i == j) {
                d = R.rx[p];
            } else if (i < j) {
                s += R.rx[p] * x[i];
            }
        }
        if (@abs(d) <= th) {
            x[j] = 0;
        } else {
            x[j] = (x[j] - s) / d;
        }
    }
    applyQVec(&f.qr, x, true);
    // The factor is of C = A[:, q]; scatter x_C back into A's column order.
    if (f.q_identity) return x;
    const out = try allocator.alloc(Real, f.n);
    errdefer allocator.free(out);
    for (f.q, 0..) |dst, k| out[ix(dst)] = x[k];
    allocator.free(x);
    return out;
}

/// In-place-output minimum-norm wide LQ solve writing directly into `x`
/// (`len f.n`) using caller scratch `work` (`len f.n`, used only when the
/// column permutation is non-identity). `b` and `x` may alias.
pub fn lqSolveInto(
    f: *const LqFactor,
    b: []const Real,
    x: []Real,
    noalias work: []Real,
) !void {
    if (b.len != f.m or x.len != f.n) return error.DimensionMismatch;
    if (x.ptr != b.ptr) {
        @memset(x, 0);
        @memcpy(x[0..f.m], b);
    } else if (x.len > f.m) {
        // Aliasing B/X: keep the m shared entries and zero only the tail.
        @memset(x[f.m..], 0);
    }
    const th = f.qr.threshold();
    const R = &f.qr;
    for (0..f.m) |j| {
        var s: Real = 0;
        var d: Real = 0;
        for (ix(R.rp[j])..ix(R.rp[j + 1])) |p| {
            const i = ix(R.ri[p]);
            if (i == j) {
                d = R.rx[p];
            } else if (i < j) {
                s += R.rx[p] * x[i];
            }
        }
        if (@abs(d) <= th) {
            x[j] = 0;
        } else {
            x[j] = (x[j] - s) / d;
        }
    }
    applyQVec(&f.qr, x, true);
    if (f.q_identity) return;
    if (work.len < f.n) return error.BadWorkspace;
    for (f.q, 0..) |dst, k| work[ix(dst)] = x[k];
    @memcpy(x, work[0..f.n]);
}

/// Dense column-major `m x m` lower-triangular `L` of the LQ factor.
pub fn lqDenseL(allocator: std.mem.Allocator, f: *const LqFactor) ![]Real {
    const out = try allocator.alloc(Real, f.m * f.m);
    @memset(out, 0);
    // L[i,j] = R[j,i] for i >= j: stream R column i (CSC) into L row j.
    const R = &f.qr;
    for (0..f.m) |col| {
        for (ix(R.rp[col])..ix(R.rp[col + 1])) |p| {
            const row = ix(R.ri[p]);
            if (row <= col) out[row * f.m + col] = R.rx[p];
        }
    }
    return out;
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

test "configured types: Csc, V/R and permutations use Real/Index" {
    const allocator = testing.allocator;
    const vals = [_]Real{
        2, 1, 0,
        1, 3, 1,
        0, 2, 4,
        1, 0, 2,
        3, 1, -1,
    };
    var tm = try makeCsc(allocator, 5, 3, &vals);
    defer tm.deinit(allocator);
    try testing.expectEqual(Real, @TypeOf(tm.a.nzval[0]));
    try testing.expectEqual(Idx, @TypeOf(tm.a.colptr[0]));
    try testing.expectEqual(Idx, @TypeOf(tm.a.rowval[0]));

    var f = try qr(allocator, tm.a, .{ .method = .simplicial });
    defer f.deinit();
    try testing.expectEqual(Real, @TypeOf(f.vx[0]));
    try testing.expectEqual(Real, @TypeOf(f.rx[0]));
    try testing.expectEqual(Real, @TypeOf(f.tau[0]));
    try testing.expectEqual(Idx, @TypeOf(f.vp[0]));
    try testing.expectEqual(Idx, @TypeOf(f.vi[0]));
    try testing.expectEqual(Idx, @TypeOf(f.rp[0]));
    try testing.expectEqual(Idx, @TypeOf(f.ri[0]));
    try testing.expectEqual(Idx, @TypeOf(f.q[0]));
    try testing.expectEqual(Idx, @TypeOf(f.iq[0]));
    try testing.expectEqual(Idx, @TypeOf(f.iprow[0]));
    try testing.expectEqual(Real, @TypeOf(f.threshold()));
}

const TestCsc = struct {
    a: Csc,
    colptr: []Idx,
    rowval: []Idx,
    nzval: []Real,

    fn deinit(self: *TestCsc, allocator: std.mem.Allocator) void {
        allocator.free(self.colptr);
        allocator.free(self.rowval);
        allocator.free(self.nzval);
        self.* = undefined;
    }
};

/// Build a CSC from a row-major dense array, storing only nonzero entries.
fn makeCsc(allocator: std.mem.Allocator, m: usize, n: usize, vals: []const Real) !TestCsc {
    std.debug.assert(vals.len == m * n);
    const colptr = try allocator.alloc(Idx, n + 1);
    errdefer allocator.free(colptr);
    var nnz: usize = 0;
    for (0..m) |i| {
        for (0..n) |j| {
            if (vals[i * n + j] != 0) nnz += 1;
        }
    }
    const rowval = try allocator.alloc(Idx, nnz);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(Real, nnz);
    errdefer allocator.free(nzval);
    var pos: usize = 0;
    colptr[0] = 0;
    for (0..n) |j| {
        for (0..m) |i| {
            const v = vals[i * n + j];
            if (v != 0) {
                rowval[pos] = @intCast(i);
                nzval[pos] = v;
                pos += 1;
            }
        }
        colptr[j + 1] = @intCast(pos);
    }
    return .{
        .a = .{ .m = m, .n = n, .colptr = colptr, .rowval = rowval, .nzval = nzval },
        .colptr = colptr,
        .rowval = rowval,
        .nzval = nzval,
    };
}

/// Dense column-major `m x n` matrix of the permuted input `Aq`, q 0-based.
fn denseAq(allocator: std.mem.Allocator, a: Csc, q: ?[]const Idx) ![]Real {
    const out = try allocator.alloc(Real, a.m * a.n);
    @memset(out, 0);
    for (0..a.n) |k| {
        const src = if (q) |qq| ix(qq[k]) else k;
        for (ix(a.colptr[src])..ix(a.colptr[src + 1])) |p| {
            out[k * a.m + ix(a.rowval[p])] = a.nzval[p];
        }
    }
    return out;
}

fn norm2(x: []const Real) Real {
    return scaledNorm2(x);
}

/// ||A - Qthin R||_F / ||A||_F for a factor whose q maps A to Aq.
fn reconstructionResidual(
    allocator: std.mem.Allocator,
    f: *const QrFactor,
    a: Csc,
) !Real {
    const aq = try denseAq(allocator, a, f.q);
    defer allocator.free(aq);
    const qthin = try buildQ(allocator, f, f.n);
    defer allocator.free(qthin);
    var num: Real = 0;
    var den: Real = 0;
    for (0..f.n) |j| {
        for (0..f.m) |i| {
            var qr_ij: Real = 0;
            for (0..f.n) |k| {
                const rkj = f.rEntry(k, j);
                if (rkj != 0) qr_ij += qthin[k * f.m + i] * rkj;
            }
            const diff = aq[j * f.m + i] - qr_ij;
            num += diff * diff;
            den += aq[j * f.m + i] * aq[j * f.m + i];
        }
    }
    if (den == 0) return 0;
    return @sqrt(num / den);
}

/// ||Qthin^T Qthin - I||_F for the first n columns of Q.
fn orthogonalityResidual(allocator: std.mem.Allocator, f: *const QrFactor) !Real {
    const qthin = try buildQ(allocator, f, f.n);
    defer allocator.free(qthin);
    var s: Real = 0;
    for (0..f.n) |i| {
        for (0..f.n) |j| {
            var dot: Real = 0;
            for (0..f.m) |r| dot += qthin[i * f.m + r] * qthin[j * f.m + r];
            const d = dot - (if (i == j) @as(Real, 1) else 0);
            s += d * d;
        }
    }
    return @sqrt(s);
}

/// Dense normal-equations solve (Gaussian elimination with partial pivoting),
/// used only as an independent test oracle.
fn gaussSolve(allocator: std.mem.Allocator, a_in: []const Real, b_in: []const Real, n: usize) ![]Real {
    const a = try allocator.dupe(Real, a_in);
    defer allocator.free(a);
    const b = try allocator.dupe(Real, b_in);
    defer allocator.free(b);
    for (0..n) |col| {
        var piv = col;
        for (col + 1..n) |r| {
            if (@abs(a[r * n + col]) > @abs(a[piv * n + col])) piv = r;
        }
        if (piv != col) {
            for (0..n) |j| std.mem.swap(Real, &a[col * n + j], &a[piv * n + j]);
            std.mem.swap(Real, &b[col], &b[piv]);
        }
        const d = a[col * n + col];
        for (col + 1..n) |r| {
            const f = a[r * n + col] / d;
            for (col..n) |j| a[r * n + j] -= f * a[col * n + j];
            b[r] -= f * b[col];
        }
    }
    const x = try allocator.alloc(Real, n);
    var i = n;
    while (i > 0) {
        i -= 1;
        var s = b[i];
        for (i + 1..n) |j| s -= a[i * n + j] * x[j];
        x[i] = s / a[i * n + i];
    }
    return x;
}

fn qrVec(allocator: std.mem.Allocator, f: *const QrFactor, x: []const Real) ![]Real {
    const y = try allocator.dupe(Real, x);
    applyQVec(f, y, true);
    return y;
}

test "householder: zero tail, sign convention, orthogonality" {
    var x = [_]Real{ 3, 4, 0 };
    const hh = householder(&x, 0, 3);
    // sigma = -sign(3)*5, v = [1; x_tail/(3-(-5))] = [1, 0.5, 0].
    try testing.expectApproxEqAbs(@as(Real, -5), hh.sigma, rguard());
    try testing.expectApproxEqAbs(@as(Real, 1), x[0], 0);
    try testing.expectApproxEqAbs(@as(Real, 0.5), x[1], rguard());
    // tau = 2 / (1 + 0.25) = 1.6
    try testing.expectApproxEqAbs(@as(Real, 1.6), hh.tau, rguard());
    // H x = sigma e1.
    var y = [_]Real{ 3, 4, 0 };
    applyReflectorDense(hh.tau, &x, &y);
    try testing.expectApproxEqAbs(@as(Real, -5), y[0], rguard());
    try testing.expectApproxEqAbs(@as(Real, 0), y[1], rguard());
    try testing.expectApproxEqAbs(@as(Real, 0), y[2], rguard());

    // Exactly zero vector -> sigma = tau = 0, v = e1.
    var z = [_]Real{ 0, 0, 0 };
    const hz = householder(&z, 0, 3);
    try testing.expectEqual(@as(Real, 0), hz.sigma);
    try testing.expectEqual(@as(Real, 0), hz.tau);
    try testing.expectEqual(@as(Real, 1), z[0]);
}

test "simplicial QR: tall reconstruction, orthogonality, rank, solve" {
    const allocator = testing.allocator;
    // 5x3 full-rank tall matrix (row-major input).
    const vals = [_]Real{
        1,  2,  -1,
        3,  -1, 2,
        0,  4,  1,
        2,  1,  0.5,
        -2, 3,  1.5,
    };
    var tm = try makeCsc(allocator, 5, 3, &vals);
    defer tm.deinit(allocator);

    var f = try qr(allocator, tm.a, .{ .method = .simplicial });
    defer f.deinit();
    try testing.expectEqual(@as(usize, 3), f.rank());

    const resid = try reconstructionResidual(allocator, &f, tm.a);
    try testing.expect(resid <= rguard());
    const ortho = try orthogonalityResidual(allocator, &f);
    try testing.expect(ortho <= rguard());

    // Least-squares vs the normal equations.
    const b = [_]Real{ 1, -2, 0.5, 3, 1 };
    const xqr = try solve(allocator, &f, &b);
    defer allocator.free(xqr);
    var g: [9]Real = @splat(0);
    var gb: [3]Real = @splat(0);
    for (0..5) |i| {
        for (0..3) |j| {
            gb[j] += vals[i * 3 + j] * b[i];
            for (0..3) |k| g[j * 3 + k] += vals[i * 3 + j] * vals[i * 3 + k];
        }
    }
    const xne = try gaussSolve(allocator, &g, &gb, 3);
    defer allocator.free(xne);
    for (0..3) |i| {
        try testing.expectApproxEqRel(xne[i], xqr[i], rguard());
    }
    // The QR residual is at least as good as the normal-equations one.
    var rqr: Real = 0;
    var rne: Real = 0;
    for (0..5) |i| {
        var ax: Real = 0;
        var nx: Real = 0;
        for (0..3) |j| {
            ax += vals[i * 3 + j] * xqr[j];
            nx += vals[i * 3 + j] * xne[j];
        }
        rqr += (ax - b[i]) * (ax - b[i]);
        rne += (nx - b[i]) * (nx - b[i]);
    }
    try testing.expect(@sqrt(rqr) <= @sqrt(rne) + rguard());
}

test "dense QR: reconstruction, orthogonality and same rank/solve as simplicial" {
    const allocator = testing.allocator;
    const vals = [_]Real{
        2, 1, 0,
        1, 3, 1,
        0, 2, 4,
        1, 0, 2,
        3, 1, -1,
    };
    var tm = try makeCsc(allocator, 5, 3, &vals);
    defer tm.deinit(allocator);
    var fs = try qr(allocator, tm.a, .{ .method = .simplicial });
    defer fs.deinit();
    var fd = try qr(allocator, tm.a, .{ .method = .dense });
    defer fd.deinit();
    try testing.expectEqual(fs.rank(), fd.rank());
    try testing.expectEqual(@as(usize, 3), fd.rank());
    try testing.expect(try reconstructionResidual(allocator, &fd, tm.a) <= rguard());
    try testing.expect(try orthogonalityResidual(allocator, &fd) <= rguard());

    const b = [_]Real{ 1, 1, 1, 1, 1 };
    const xs = try solve(allocator, &fs, &b);
    defer allocator.free(xs);
    const xd = try solve(allocator, &fd, &b);
    defer allocator.free(xd);
    for (0..3) |i| try testing.expectApproxEqAbs(xs[i], xd[i], rguard());
}

test "rank-deficient QR (duplicate columns)" {
    const allocator = testing.allocator;
    // Columns 1 and 2 are exact copies -> structural/numerical rank 2.
    const vals = [_]Real{
        1, 1, 2,
        2, 2, -1,
        3, 3, 0,
        4, 4, 1,
    };
    var tm = try makeCsc(allocator, 4, 3, &vals);
    defer tm.deinit(allocator);
    var f = try qr(allocator, tm.a, .{ .method = .simplicial });
    defer f.deinit();
    try testing.expectEqual(@as(usize, 2), f.rank());
    try testing.expectEqual(@as(Real, 0), f.diagonal(1));
    try testing.expect(try reconstructionResidual(allocator, &f, tm.a) <= rguard());

    var fd = try qr(allocator, tm.a, .{ .method = .dense });
    defer fd.deinit();
    try testing.expectEqual(@as(usize, 2), fd.rank());

    // Minimum-norm least squares still solves the consistent system.
    const b = [_]Real{ 1, 2, 3, 4 };
    const x = try solve(allocator, &f, &b);
    defer allocator.free(x);
    var r: Real = 0;
    var bn: Real = 0;
    for (0..4) |i| {
        var ax: Real = 0;
        for (0..3) |j| ax += vals[i * 3 + j] * x[j];
        r += (ax - b[i]) * (ax - b[i]);
        bn += b[i] * b[i];
    }
    try testing.expect(@sqrt(r) / @sqrt(bn) <= rguard());
}

test "QR with explicit column permutation" {
    const allocator = testing.allocator;
    const vals = [_]Real{
        1, 2, 3, 4,
        5, 6, 7, 8,
        9, 1, 2, 3,
        4, 5, 6, 7,
    };
    var tm = try makeCsc(allocator, 4, 4, &vals);
    defer tm.deinit(allocator);
    const q = [_]Idx{ 2, 0, 3, 1 };
    var f = try qr(allocator, tm.a, .{ .method = .simplicial, .perm = &q });
    defer f.deinit();
    for (0..4) |k| try testing.expectEqual(q[k], f.q[k]);
    for (0..4) |k| try testing.expectEqual(k, ix(f.iq[ix(f.q[k])]));
    try testing.expect(try reconstructionResidual(allocator, &f, tm.a) <= rguard());

    // permuteColumns must match the factor's internal Aq.
    var pc = try permuteColumns(allocator, tm.a, &q);
    defer pc.deinit();
    const d1 = try toDense(allocator, pc.view());
    defer allocator.free(d1);
    const d2 = try denseAq(allocator, tm.a, &q);
    defer allocator.free(d2);
    for (d1, d2) |u, v| try testing.expectEqual(u, v);
}

test "LQ: reconstruction, row orthonormality, solve" {
    const allocator = testing.allocator;
    const vals = [_]Real{
        1,  2, 3,  4, 5,
        -1, 0, 1,  2, 0.5,
        2,  1, -1, 0, 3,
    };
    var tm = try makeCsc(allocator, 3, 5, &vals);
    defer tm.deinit(allocator);
    var f = try lq(allocator, tm.a, .simplicial);
    defer f.deinit();
    try testing.expectEqual(@as(usize, 3), f.rank());

    // A = L Q with Q's rows orthonormal: ||A - L Q|| / ||A||.
    const l = try lqDenseL(allocator, &f);
    defer allocator.free(l);
    const qfull = try buildQ(allocator, &f.qr, f.m); // n x m
    defer allocator.free(qfull);
    var num: Real = 0;
    var den: Real = 0;
    for (0..3) |i| {
        for (0..5) |j| {
            var lq_ij: Real = 0;
            for (0..3) |k| lq_ij += l[k * 3 + i] * qfull[j + k * f.qr.m];
            const diff = vals[i * 5 + j] - lq_ij;
            num += diff * diff;
            den += vals[i * 5 + j] * vals[i * 5 + j];
        }
    }
    try testing.expect(@sqrt(num / den) <= rguard());

    // Rows of Q are orthonormal.
    var onum: Real = 0;
    for (0..3) |i| {
        for (0..3) |j| {
            var dot: Real = 0;
            for (0..5) |c| dot += qfull[c + i * f.qr.m] * qfull[c + j * f.qr.m];
            const d = dot - (if (i == j) @as(Real, 1) else 0);
            onum += d * d;
        }
    }
    try testing.expect(@sqrt(onum) <= rguard());

    // Minimum-norm solve: consistent b = A z has residual ~ 0.
    const z = [_]Real{ 0.5, -1, 2, 1, 0.25 };
    var b: [3]Real = @splat(0);
    for (0..3) |i| {
        for (0..5) |j| b[i] += vals[i * 5 + j] * z[j];
    }
    const x = try lqSolve(allocator, &f, &b);
    defer allocator.free(x);
    var r: Real = 0;
    var bn: Real = 0;
    for (0..3) |i| {
        var ax: Real = 0;
        for (0..5) |j| ax += vals[i * 5 + j] * x[j];
        r += (ax - b[i]) * (ax - b[i]);
        bn += b[i] * b[i];
    }
    try testing.expect(@sqrt(r) / @sqrt(bn) <= rguard());
}

test "SIMD and scalar reflector kernels agree; sparse runs use the dense path" {
    const allocator = testing.allocator;
    // Dense 9-wide reflector: vector main loop + scalar tail.
    const v = [_]Real{ 1, 0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8 };
    var y_simd = [_]Real{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    var y_ref = y_simd;
    const tau0: Real = 1.3;
    applyReflectorDense(tau0, &v, &y_simd);
    // Scalar reference.
    var s: Real = 0;
    for (&v, &y_ref) |vv, yy| s += vv * yy;
    s *= tau0;
    for (&v, &y_ref) |vv, *yy| yy.* -= vv * s;
    for (&y_simd, &y_ref) |a, b| try testing.expectApproxEqAbs(a, b, rguard());

    // Sparse run detection: rows 0,1,2 (run) + row 5 (scattered).
    const vp = [_]usize{ 0, 4 };
    const vi = [_]Idx{ 0, 1, 2, 5 };
    const vx = [_]Real{ 1, 0.5, -0.25, 0.75 };
    var z_simd = [_]Real{ 1, 2, 3, 4, 5, 6 };
    var z_ref = z_simd;
    sparseApply(&vi, &vx, 0.9, &z_simd);
    var s2: Real = 0;
    for (&vi, &vx) |idx, vv| s2 += vv * z_ref[ix(idx)];
    s2 *= 0.9;
    for (&vi, &vx) |idx, vv| z_ref[ix(idx)] -= vv * s2;
    for (&z_simd, &z_ref) |a, b| try testing.expectApproxEqAbs(a, b, rguard());

    _ = allocator;
    _ = vp;
}

test "transpose round-trip" {
    const allocator = testing.allocator;
    const vals = [_]Real{
        1, 0, 2,
        0, 3, 0,
        4, 0, 5,
    };
    var tm = try makeCsc(allocator, 3, 3, &vals);
    defer tm.deinit(allocator);
    var t1 = try transpose(allocator, tm.a);
    defer t1.deinit();
    var t2 = try transpose(allocator, t1.view());
    defer t2.deinit();
    const d1 = try toDense(allocator, tm.a);
    defer allocator.free(d1);
    const d2 = try toDense(allocator, t2.view());
    defer allocator.free(d2);
    for (d1, d2) |u, v| try testing.expectEqual(u, v);
}

test "qr: colamd ordering hook and auto density choice" {
    const allocator = testing.allocator;
    const m = 60;
    const n = 24;
    // Square pattern for the colamd hook (banded + a few far entries so it is
    // neither narrow-banded nor dense).
    const sq = try allocator.alloc(Real, n * n);
    defer allocator.free(sq);
    @memset(sq, 0);
    var state: u64 = 0x5EEDC0DE;
    for (0..n) |j| {
        sq[j * n + j] = 5 + @as(Real, @floatFromInt(j % 3));
        if (j + 1 < n) sq[j * n + j + 1] = -1;
        for (0..3) |_| {
            state = state *% 6364136223846793005 +% 1442695040888963407;
            const i = (state >> 33) % n;
            sq[i * n + j] += @as(Real, @floatFromInt((state >> 11) % 5)) - 2;
        }
    }
    var tsq = try makeCsc(allocator, n, n, sq);
    defer tsq.deinit(allocator);
    var f0 = try qr(allocator, tsq.a, .{ .method = .simplicial, .ordering = .natural });
    defer f0.deinit();
    var f1 = try qr(allocator, tsq.a, .{ .method = .simplicial, .ordering = .colamd });
    defer f1.deinit();
    try testing.expect(try reconstructionResidual(allocator, &f0, tsq.a) <= rguard());
    try testing.expect(try reconstructionResidual(allocator, &f1, tsq.a) <= rguard());
    var seen = try allocator.alloc(bool, n);
    defer allocator.free(seen);
    @memset(seen, false);
    for (0..n) |k| {
        const v = f1.q[k];
        try testing.expect(v < n and !seen[ix(v)]);
        seen[ix(v)] = true;
    }

    // Rectangular patterns: colamd is explicitly unsupported (natural order
    // remains); `:auto` is always simplicial (NODENSE), even for a full pattern
    // (the dense kernel requires an explicit `method = .dense`).
    const vals = try allocator.alloc(Real, m * n);
    defer allocator.free(vals);
    @memset(vals, 0);
    state = 0x5EEDC0DE;
    for (0..n) |j| {
        vals[j * n + j] = 5;
        for (0..3) |_| {
            state = state *% 6364136223846793005 +% 1442695040888963407;
            const i = (state >> 33) % m;
            vals[i * n + j] += @as(Real, @floatFromInt((state >> 11) % 5)) - 2;
        }
    }
    var tm = try makeCsc(allocator, m, n, vals);
    defer tm.deinit(allocator);
    // Rectangular COLAMD is supported (the row-indexed scratch is sized by
    // the matrix row count, not the column count).
    var fc = try qr(allocator, tm.a, .{ .method = .simplicial, .ordering = .colamd });
    defer fc.deinit();
    try testing.expect(try reconstructionResidual(allocator, &fc, tm.a) <= rguard());
    try testing.expectEqual(Method.simplicial, autoMethod(tm.a));
    const dense = try allocator.alloc(Real, m * n);
    defer allocator.free(dense);
    for (dense, 0..) |*v, t| v.* = @floatFromInt(t % 7);
    var td = try makeCsc(allocator, m, n, dense);
    defer td.deinit(allocator);
    try testing.expectEqual(Method.simplicial, autoMethod(td.a));
    var f2 = try qr(allocator, td.a, .{ .method = .auto });
    defer f2.deinit();
    try testing.expect(try reconstructionResidual(allocator, &f2, td.a) <= rguard());
}

test "dense QR: large blocked panel and zero-tail sign convention" {
    const allocator = testing.allocator;
    const m = 44;
    const n = 36;
    const vals = try allocator.alloc(Real, m * n);
    defer allocator.free(vals);
    for (0..m) |i| {
        for (0..n) |j| {
            var v: Real = @as(Real, @floatFromInt((i * 17 + j * 29) % 7)) / 100.0 - 0.03;
            if (i == j) v += 4.0;
            vals[i * n + j] = v;
        }
    }
    var tm = try makeCsc(allocator, m, n, vals);
    defer tm.deinit(allocator);
    var f = try qr(allocator, tm.a, .{ .method = .dense });
    defer f.deinit();
    try testing.expectEqual(n, f.rank());
    try testing.expect(try reconstructionResidual(allocator, &f, tm.a) <= rguard());
    try testing.expect(try orthogonalityResidual(allocator, &f) <= rguard());

    // Zero-tail columns (diagonal matrix) must follow the Jabr sign
    // convention sigma = -alpha / tau = 2 in both the LAPACK and fallback paths.
    const diag_values = [_]Real{ 2, -3, 0, 5, 1 };
    var dv: [25]Real = @splat(0);
    for (0..5) |k| dv[k * 5 + k] = diag_values[k];
    var td = try makeCsc(allocator, 5, 5, &dv);
    defer td.deinit(allocator);
    var fs = try qr(allocator, td.a, .{ .method = .simplicial });
    defer fs.deinit();
    var fd = try qr(allocator, td.a, .{ .method = .dense });
    defer fd.deinit();
    for (0..5) |k| {
        try testing.expectApproxEqAbs(fs.diagonal(k), fd.diagonal(k), rguard());
        try testing.expectApproxEqAbs(-diag_values[k], fd.diagonal(k), rguard());
    }
}

test "rankRevealingDense: zero columns are pivoted last" {
    const allocator = testing.allocator;
    const m = 12;
    const n = 8;
    var vals: [m * n]Real = @splat(0);
    for (0..m) |i| {
        for (0..n) |j| {
            if (j == 2 or j == 5) continue;
            vals[i * n + j] = if (i == j) 4.0 else 0.2 * @as(Real, @floatFromInt((i + 3 * j) % 5 + 1));
        }
    }
    var tm = try makeCsc(allocator, m, n, &vals);
    defer tm.deinit(allocator);
    var f = rankRevealingDense(allocator, tm.a, .{ .rtol = 0 }) catch |e| switch (e) {
        error.Unsupported => return,
        else => return e,
    };
    defer f.deinit();
    try testing.expectEqual(@as(usize, 6), f.rank());
    // The two structurally zero columns (2 and 5) must be pivoted to the end.
    const last2 = [_]Idx{ f.q[6], f.q[7] };
    try testing.expect((last2[0] == 2 and last2[1] == 5) or (last2[0] == 5 and last2[1] == 2));
    var seen: [n]bool = @splat(false);
    for (0..n) |k| {
        const v = f.q[k];
        try testing.expect(v < n and !seen[ix(v)]);
        seen[ix(v)] = true;
    }
    try testing.expect(try reconstructionResidual(allocator, &f, tm.a) <= rguard());
}

test "supernodal QR: dense tall reconstruction" {
    const allocator = testing.allocator;
    const m = 30;
    const n = 20;
    var vals: [m * n]Real = undefined;
    for (0..m) |i| {
        for (0..n) |j| {
            vals[i * n + j] = @as(Real, @floatFromInt((i * 7 + j * 13) % 11)) / 10.0 +
                (if (i == j) @as(Real, 5.0) else 0.0);
        }
    }
    var tm = try makeCsc(allocator, m, n, &vals);
    defer tm.deinit(allocator);
    var q: [n]Idx = undefined;
    for (0..n) |i| q[i] = @intCast(i);
    var f = try supernodalQr(allocator, tm.a, &q, false, 1);
    defer f.deinit();
    const rr = try reconstructionResidual(allocator, &f, tm.a);
    try testing.expect(rr <= rguard());
}

test "supernodal QR: sparse reconstruction and solve" {
    const allocator = testing.allocator;
    const m = 12;
    const n = 8;
    var vals: [m * n]Real = undefined;
    for (0..m) |i| {
        for (0..n) |j| {
            vals[i * n + j] = if (i == j) 5.0 else if ((i + 2 * j) % 5 == 0) 0.5 else 0;
        }
    }
    var tm = try makeCsc(allocator, m, n, &vals);
    defer tm.deinit(allocator);
    const q = [_]Idx{ 0, 1, 2, 3, 4, 5, 6, 7 };
    var f = try supernodalQr(allocator, tm.a, &q, false, 1);
    defer f.deinit();
    const rr = try reconstructionResidual(allocator, &f, tm.a);
    try testing.expect(rr <= rguard());
    const b = [_]Real{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const x = try solve(allocator, &f, &b);
    defer allocator.free(x);
    for (x) |v| try testing.expect(std.math.isFinite(v));
}
