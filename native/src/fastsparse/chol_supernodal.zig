//! Left-looking supernodal Cholesky / LDLᵀ (Ng & Peyton gather form).
//!
//! Ported from the user's own Jabr sources (clean-room permitted):
//!   * `Direct/cholesky/ngpeyton.jl` — `_ngpeyton_factorize`,
//!     `_ngpeyton_supernode!` (Chol), `_ngpeyton_ldlt_supernode!` (LDLᵀ).
//!   * `Direct/common/types.jl` — `_supernodal_buffers`/`_diag_view`/`_off_view`
//!     (flat packed `diag`/`offdiag` blocks), `_diag_lower!`, `_offdiag_block!`.
//!   * `Direct/dense.jl` — `chol_lower!`, `ldl_lower!`, `offdiag_solve!`,
//!     `offdiag_solve_ldl!`, `symm_rankk_update!` (generic kernels).
//!
//! Layout mirrors the Julia implementation exactly: the factor uses the *fundamental* supernode
//! partition (`fund_first/fund_last/fund_col2super`, as `_ngpeyton_factorize`
//! does), stores only `L` (no Schur-complement blocks), packs the diagonal and
//! off-diagonal blocks into flat buffers with `diagptr`/`offptr`, and keeps `D`
//! on the LDLᵀ diagonal blocks (the Julia implementation's `LdltFactor` has no separate D vector).
//!
//! Contiguous columns/rows take the SIMD `@Vector(vw, Real)` kernels (`vw` = 4 f64 / 8 f32)
//! (`axpySub`/`scaleInPlace` over the leading dimension); slices that do not map
//! contiguously fall back to scalar gather/scatter loops, exactly like the
//! `cols_contig`/`rows_contig` branches in `ngpeyton.jl`.
//!
//! Parallelism: supernodes are level-scheduled from `setup.levels` (the
//! assembly-tree level buckets). Supernodes in one bucket are independent and
//! each writes only its own blocks, so the threaded and serial factors are
//! bitwise identical. Zig 0.17 no longer ships `std.Thread.Pool`, so the level
//! workers are plain `std.Thread.spawn`/`join` tasks (one contiguous chunk per
//! worker per level); `Options.threads <= 1` keeps the serial level loop.
//!
//! Spawns are gated by two work estimates (`levelWork`): the whole driver
//! only engages when the total work in multi-panel levels clears
//! `Options.min_parallel_elems`, and an individual level is only split when
//! its own work clears `Options.min_level_elems`. BENCH-MT showed the ungated
//! scheduler wins only on huge problems and regresses on every small/medium
//! case, and the TH-E A/B found that the lap2d_256 win lives in the same
//! sub-3M level-work band that causes the elast2d_64 regression, so the
//! per-level gate alone cannot separate them; the defaults are tuned on the
//! measured six-case axes (THREADING.md §9.6).
//!
//! Values are not required to be bitwise identical to Julia's BLAS kernels
//! (summation order differs); the cross-checks accept 1e-12 relative.

const std = @import("std");
const builtin = @import("builtin");
const symbolic = @import("symbolic.zig");
const supernodal = @import("supernodal.zig");
const matrices = @import("matrices.zig");
const io_helpers = @import("io.zig");
const types = @import("types.zig");
const dense_core = @import("dense_core.zig");
const cpuconfig = @import("cpuconfig.zig");
const thread_pool = @import("thread_pool.zig");
const spin_pool = @import("spin_pool.zig");

/// Configured sparse index type (public pattern/factor index arrays).
const Idx = symbolic.Idx;

/// Configured scalar type (`f64`/`f32` from `-Dreal`).
const Real = types.Real;
/// SIMD lane count: 4 f64 lanes or 8 f32 lanes (AVX2).
const vw: usize = if (@sizeOf(Real) == 4) 8 else 4;

/// Packed BLAS-3 front kernels (column-major adapter over `blas3.zig`).
const Front = dense_core.RealFront(Real);

var g_super_vals_pool: supernodal.RealPool = .{};
var g_super_meta_pool: supernodal.U64Pool = .{};
var g_super_scratch_pool: supernodal.RealPool = .{};

fn frontIo() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}

/// Shape gate for the packed rank-k updates: wide-enough panels with enough
/// `m·n·k` work to repay the packing.
fn blasRankkGate(len_r: usize, len_c: usize, k: usize) bool {
    return k >= dense_core.blas3_min_k and len_c >= 8 and
        len_r * len_c * k >= dense_core.blas3_min_work;
}

/// Shape gate for the packed diagonal factorization.
fn blasFactorGate(w: usize) bool {
    return w >= 32;
}

/// Minimum `m·w²` multiply-add work before routing an off-diagonal solve
/// through host BLAS `trsm`. Width alone (`> _BLAS_MIN`) is not enough: on
/// small/medium panels the host dispatch and mutex overhead exceeds the SIMD
/// scalar triangular solve, while large fronts still get BLAS-3 `trsm`.
pub const blas_solve_min_work: u128 = 4096;

/// Shape/work gate for the packed off-diagonal solve (`m·w²` work).
pub fn blasSolveWorthwhile(m: usize, w: usize) bool {
    if (m == 0 or w <= dense_core.BLAS_MIN) return false;
    const work = @as(u128, m) * @as(u128, w) * @as(u128, w);
    return work >= blas_solve_min_work;
}

fn blasSolveGate(m: usize, w: usize) bool {
    return blasSolveWorthwhile(m, w);
}

pub const Style = enum { chol, ldlt };

/// Coverage of the gather loop's contiguous/scatter paths (`--stats`).
pub const SuperStats = struct {
    supernodes: u64 = 0,
    contrib_triples: u64 = 0,
    contig_diag: u64 = 0,
    scatter_diag: u64 = 0,
    contig_off: u64 = 0,
    scatter_off: u64 = 0,
    /// `true` when the level-scheduled threaded driver ran (`Options.threads > 1`
    /// and the problem was large enough to be worth splitting).
    threaded: bool = false,
    /// Levels whose estimated work cleared `Options.min_level_elems` and were
    /// actually split across workers.
    spawned_levels: u64 = 0,
    /// Largest worker count used on any spawned level (1 when none spawned).
    max_chunks: usize = 1,

    pub fn add(self: *SuperStats, other: SuperStats) void {
        self.supernodes += other.supernodes;
        self.contrib_triples += other.contrib_triples;
        self.contig_diag += other.contig_diag;
        self.scatter_diag += other.scatter_diag;
        self.contig_off += other.contig_off;
        self.scatter_off += other.scatter_off;
        self.spawned_levels += other.spawned_levels;
        self.max_chunks = @max(self.max_chunks, other.max_chunks);
    }
};

pub const FactorOptions = struct {
    /// Positive-definiteness check for Cholesky (`check=false` takes `sqrt(|·|)`).
    check: bool = true,
    /// Worker threads for the level-scheduled driver; `<= 1` runs serially.
    threads: usize = 1,
    /// Estimated multiply-add work a level bucket must reach before its
    /// supernodes are split across workers. Levels below the gate run on the
    /// calling thread (same order, bitwise identical).
    min_level_elems: usize = default_min_level_elems,
    /// Estimated multiply-add work in all multi-panel levels (the spawnable
    /// work) required before the threaded driver engages at all. Below the
    /// gate the whole factorization runs the historical serial loop. Tuned by
    /// the TH-E interleaved A/B (`data/thE/AB_GATES.md`).
    min_parallel_elems: usize = default_min_parallel_elems,
    /// On `error.NotPositiveDefinite`/`error.SingularPivot`, receives the 1-based
    /// failing column (the minimum column over all workers when threaded).
    pivot_out: ?*u64 = null,
    /// Optional gather-loop coverage counters (summed over workers).
    stats: ?*SuperStats = null,
};

/// Default per-level spawn gate: a level needs at least this much estimated
/// work before it pays to split it. The 4 Mi work gate is the supernodal
pub const default_min_level_elems: usize = 1 << 16;

/// Default whole-problem spawn gate. The TH-E A/B
/// (`data/thE/AB_GATES.md`) shows the level scheduler only wins on huge
/// problems: the total spawnable (multi-panel level) work is 112M/157M on the
/// winning lap2d_256/lap3d_24 but 0.14M–15M on the regressing
/// lap3d_16/elast2d_64/elast3d_8/randspd_2000, and the winning lap2d_256 work
/// lives in sub-3M levels that also cause the elast2d_64 regression, so a
/// per-level threshold cannot separate them. 64M sits 4.5× above the largest
/// disabled spawnable work and 1.7× below the smallest enabled one.
pub const default_min_parallel_elems: usize = blk: {
    // Cache-aware work gate: ~32 L2 capacities of scalar work; clamped to
    // 2–16 Mi elements so tiny fronts stay serial and huge fronts always
    // parallelize. Derived from the comptime-probed cache geometry.
    const want = (cpuconfig.caches().l2 / @sizeOf(Real)) * 32;
    break :blk std.math.clamp(want, 1 << 21, 1 << 24);
};

pub const SupernodalFactor = struct {
    n: u64,
    ns: usize,
    style: Style,
    /// 1-based supernode boundaries, len ns+1 (index 0 dummy).
    firstcol: []Idx,
    lastcol: []Idx,
    /// External rows per supernode (copied from the setup).
    extrows: supernodal.Packed,
    /// Flat packed blocks: supernode j owns `diag[diagptr[j]..diagptr[j+1]]`
    /// (w×w, column-major; LDLᵀ keeps D on its diagonal) and
    /// `offdiag[offptr[j]..offptr[j+1]]` (m×w, column-major).
    diag: []Real,
    offdiag: []Real,
    /// Backing allocation for the `diag`/`offdiag` views above.
    vals: []Real,
    pooled: bool = false,
    /// Backing allocation for the compact index metadata slices above.
    meta: []u64,
    meta_pooled: bool = false,
    /// 1-based packed offsets, len ns+2 (index 0 dummy), configured width.
    diagptr: []Idx,
    offptr: []Idx,
    /// 1-based permutation p[new] = old, len n+1 (index 0 dummy).
    p: []Idx,
    ip: []Idx,

    pub fn dBlock(self: *const SupernodalFactor, j: usize) []Real {
        return self.diag[@intCast(self.diagptr[j])..@intCast(self.diagptr[j + 1])];
    }

    pub fn oBlock(self: *const SupernodalFactor, j: usize) []Real {
        return self.offdiag[@intCast(self.offptr[j])..@intCast(self.offptr[j + 1])];
    }

    pub fn width(self: *const SupernodalFactor, j: usize) usize {
        return @intCast(self.lastcol[j] - self.firstcol[j] + 1);
    }

    pub fn deinit(self: *SupernodalFactor, allocator: std.mem.Allocator) void {
        if (self.pooled) {
            g_super_vals_pool.release(std.heap.c_allocator, self.vals, true);
        } else {
            allocator.free(self.vals);
        }
        g_super_meta_pool.release(allocator, self.meta, self.meta_pooled);
        self.* = undefined;
    }
};

fn toUsize(v: u64) !usize {
    return std.math.cast(usize, v) orelse error.SizeOverflow;
}

// ---------------------------------------------------------------------------
// Dense helpers (column-major blocks, 1-based logical indices)
// ---------------------------------------------------------------------------

/// `M[r, c]` for a column-major block with `ld` rows and 1-based logical indices.
inline fn at(M: []const Real, ld: usize, r: usize, c: usize) Real {
    return M[(c - 1) * ld + (r - 1)];
}

inline fn col(M: []Real, ld: usize, c: usize) []Real {
    return M[(c - 1) * ld .. c * ld];
}

inline fn colConst(M: []const Real, ld: usize, c: usize) []const Real {
    return M[(c - 1) * ld .. c * ld];
}

/// `dst -= src * alpha`, 4-wide SIMD with a scalar tail.
inline fn axpySub(dst: []Real, src: []const Real, alpha: Real) void {
    std.debug.assert(dst.len == src.len);
    const V = @Vector(vw, Real);
    const av: V = @splat(alpha);
    var i: usize = 0;
    while (i + vw <= dst.len) : (i += vw) {
        const dv: V = dst[i..][0..vw].*;
        const sv: V = src[i..][0..vw].*;
        dst[i..][0..vw].* = @mulAdd(V, -sv, av, dv);
    }
    while (i < dst.len) : (i += 1) dst[i] -= src[i] * alpha;
}

inline fn scaleInPlace(dst: []Real, alpha: Real) void {
    const V = @Vector(vw, Real);
    const av: V = @splat(alpha);
    var i: usize = 0;
    while (i + vw <= dst.len) : (i += vw) {
        const dv: V = dst[i..][0..vw].*;
        dst[i..][0..vw].* = dv * av;
    }
    while (i < dst.len) : (i += 1) dst[i] *= alpha;
}

fn lowerBound(E: []const Idx, value: Idx) usize {
    var lo: usize = 0;
    var hi: usize = E.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (E[mid] < value) lo = mid + 1 else hi = mid;
    }
    return lo; // 0-based position; len when absent
}

inline fn dScaleAt(Dd_d: ?[]const Real, wd: usize, k: usize) Real {
    return if (Dd_d) |D| at(D, wd, k, k) else 1.0;
}

// ---------------------------------------------------------------------------
// Block loads from the (permuted) sparse matrix
// ---------------------------------------------------------------------------

/// Lower triangle of A[f..l, f..l] into D (w×w). D must be zeroed.
fn diagLower(D: []Real, w: usize, mat: *const matrices.Mat, f: usize, l: usize) void {
    var jj: usize = 1;
    while (jj <= w) : (jj += 1) {
        const c = f + jj - 1;
        var p: usize = @intCast(mat.colptr[c - 1] - 1);
        const end: usize = @intCast(mat.colptr[c] - 1);
        while (p < end) : (p += 1) {
            const i: usize = @intCast(mat.rowval[p]);
            if (i < c) continue;
            if (i > l) break;
            D[(jj - 1) * w + (i - f)] = mat.nzval[p];
        }
    }
}

/// A[E, f..l] into D (m×w); rows absent from E are skipped. Both the matrix
/// column and `E` are sorted, so a single advancing cursor replaces the
/// per-entry binary search (port of Julia `_offdiag_block!`).
fn offdiagBlock(D: []Real, m: usize, w: usize, mat: *const matrices.Mat, E: []const Idx, f: usize, l: usize) void {
    if (m == 0) return;
    const elast: usize = @intCast(E[m - 1]);
    var jj: usize = 1;
    while (jj <= w) : (jj += 1) {
        const c = f + jj - 1;
        var p: usize = @intCast(mat.colptr[c - 1] - 1);
        const end: usize = @intCast(mat.colptr[c] - 1);
        var idx: usize = 0;
        while (p < end) : (p += 1) {
            const i: usize = @intCast(mat.rowval[p]);
            if (i <= l) continue;
            if (i > elast) break;
            while (idx < m and @as(usize, @intCast(E[idx])) < i) idx += 1;
            if (idx < m and @as(usize, @intCast(E[idx])) == i) {
                D[(jj - 1) * m + idx] = mat.nzval[p];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Dense panel kernels
// ---------------------------------------------------------------------------

/// In-place dense Cholesky of a w×w block; `f` is the global first column.
/// Column updates run over the contiguous leading dimension (SIMD); the pivot
/// reduction is the scalar fallback.
fn cholLower(D: []Real, w: usize, f: usize, check: bool, pivot: *u64) !void {
    var j: usize = 1;
    while (j <= w) : (j += 1) {
        var d = at(D, w, j, j);
        var k: usize = 1;
        while (k < j) : (k += 1) {
            const v = at(D, w, j, k);
            d -= v * v;
        }
        if (d > 0) {
            d = @sqrt(d);
        } else if (check) {
            pivot.* = @intCast(f + j - 1);
            return error.NotPositiveDefinite;
        } else {
            d = @sqrt(@abs(d));
        }
        D[(j - 1) * w + (j - 1)] = d;
        k = 1;
        while (k < j) : (k += 1) {
            const ljk = at(D, w, j, k);
            axpySub(col(D, w, j)[j..], col(D, w, k)[j..], ljk);
        }
        scaleInPlace(col(D, w, j)[j..], 1.0 / d);
    }
}

/// In-place unpivoted LDLᵀ: unit lower L, D on the diagonal.
fn ldlLower(D: []Real, w: usize, f: usize, pivot: *u64) !void {
    var j: usize = 1;
    while (j <= w) : (j += 1) {
        var d = at(D, w, j, j);
        var k: usize = 1;
        while (k < j) : (k += 1) {
            const v = at(D, w, j, k);
            d -= v * v * at(D, w, k, k);
        }
        D[(j - 1) * w + (j - 1)] = d;
        if (d == 0.0) {
            pivot.* = @intCast(f + j - 1);
            return error.SingularPivot;
        }
        k = 1;
        while (k < j) : (k += 1) {
            const akk = at(D, w, k, k);
            const ajk = at(D, w, j, k);
            axpySub(col(D, w, j)[j..], col(D, w, k)[j..], akk * ajk);
        }
        scaleInPlace(col(D, w, j)[j..], 1.0 / d);
    }
}

/// `X <- X / Ldᵀ` (Ld lower triangular), SIMD over each column.
fn offdiagSolve(X: []Real, m: usize, w: usize, Ld: []const Real) void {
    var j: usize = 1;
    while (j <= w) : (j += 1) {
        var k: usize = 1;
        while (k < j) : (k += 1) {
            const ljk = at(Ld, w, j, k);
            if (ljk != 0.0) axpySub(col(X, m, j), col(X, m, k), ljk);
        }
        scaleInPlace(col(X, m, j), 1.0 / at(Ld, w, j, j));
    }
}

/// `X <- X / (D Ldᵀ)` (unit-lower Ld, D on its diagonal).
fn offdiagSolveLdl(X: []Real, m: usize, w: usize, Ld: []const Real) void {
    var j: usize = 1;
    while (j <= w) : (j += 1) {
        var k: usize = 1;
        while (k < j) : (k += 1) {
            const ljk = at(Ld, w, j, k);
            if (ljk != 0.0) axpySub(col(X, m, j), col(X, m, k), ljk);
        }
    }
    j = 1;
    while (j <= w) : (j += 1) {
        scaleInPlace(col(X, m, j), 1.0 / at(Ld, w, j, j));
    }
}

// ---------------------------------------------------------------------------
// Gather-update kernels
//
// All update blocks `A` are `ld × wd` column-major (leading dimension `ld` = the
// row count); conflating `ld` with the column count `wd` silently indexes the
// wrong rows (found and fixed during P2b validation).
// ---------------------------------------------------------------------------

/// `M[c0..c0+len-1, c0..c0+len-1] -= US diag(d) USᵀ` (lower triangle), where
/// `US = A[a0+1..a0+len, :]` (0-based row offset `a0`) of the `ld×wd` block `A`.
fn rankkLowerSub(M: []Real, n: usize, c0: usize, len: usize, A: []const Real, ld: usize, wd: usize, a0: usize, Dd_d: ?[]const Real) void {
    var k: usize = 1;
    while (k <= wd) : (k += 1) {
        const dk = dScaleAt(Dd_d, wd, k);
        var c: usize = 1;
        while (c <= len) : (c += 1) {
            const ack = at(A, ld, a0 + c, k) * dk;
            if (ack == 0.0) continue;
            const colidx = c0 + c - 1;
            const dst = M[(colidx - 1) * n + (c0 + c - 2) .. (colidx - 1) * n + (c0 + len - 1)];
            const src = A[(k - 1) * ld + a0 + (c - 1) .. (k - 1) * ld + a0 + len];
            axpySub(dst, src, ack);
        }
    }
}

/// `M[r0..r0+lenR-1, c0..c0+lenC-1] -= UT diag(d) USᵀ`, where `UT` (`US`) are
/// rows `rA0..` (`sA0..`) of the `ld×wd` column-major block `A` (0-based offsets).
fn rankkOffSub(M: []Real, n: usize, r0: usize, lenR: usize, c0: usize, lenC: usize, A: []const Real, ld: usize, wd: usize, rA0: usize, sA0: usize, Dd_d: ?[]const Real) void {
    var k: usize = 1;
    while (k <= wd) : (k += 1) {
        const dk = dScaleAt(Dd_d, wd, k);
        var c: usize = 1;
        while (c <= lenC) : (c += 1) {
            const us = at(A, ld, sA0 + c, k) * dk;
            if (us == 0.0) continue;
            const colidx = c0 + c - 1;
            const dst = M[(colidx - 1) * n + (r0 - 1) .. (colidx - 1) * n + (r0 + lenR - 1)];
            const src = A[(k - 1) * ld + rA0 .. (k - 1) * ld + rA0 + lenR];
            axpySub(dst, src, us);
        }
    }
}

/// Pack rows `[row0, row0+rows)` (0-based) of the column-major `ld × k` block
/// `src`, scaled column `kk` by the diagonal entry `D[kk, kk]` of the
/// descendant LDLᵀ diagonal block, into the `rows × k` column-major buffer
/// `dst`. This forms `S·diag(D)` for the weighted BLAS-3 update
/// `C -= T·diag(D)·Sᵀ` (or `S·diag(D)·Sᵀ` for the diagonal block).
fn packWeightedRows(
    src: []const Real,
    ld: usize,
    row0: usize,
    rows: usize,
    k: usize,
    D: []const Real,
    dst: []Real,
) void {
    var kk: usize = 0;
    while (kk < k) : (kk += 1) {
        const d = D[kk * k + kk];
        const out_col = dst[kk * rows ..][0..rows];
        const in_col = src[row0 + kk * ld ..];
        var r: usize = 0;
        while (r < rows) : (r += 1) out_col[r] = in_col[r] * d;
    }
}

/// Non-contiguous diagonal update: scatter each `(Ed[r1], Ed[r2])` pair
/// (scalar fallback, as `ngpeyton.jl` does).
fn scatterLower(comptime style: Style, Dd: []Real, w: usize, f: usize, Ud: []const Real, ld: usize, wd: usize, Ed: []const Idx, a: usize, b: usize, Dd_d: []const Real) void {
    var r2: usize = a;
    while (r2 <= b) : (r2 += 1) {
        var r1 = r2;
        while (r1 <= b) : (r1 += 1) {
            var s: Real = 0;
            var k: usize = 1;
            while (k <= wd) : (k += 1) {
                const dk: Real = if (style == .ldlt) at(Dd_d, wd, k, k) else 1.0;
                s += at(Ud, ld, r1, k) * dk * at(Ud, ld, r2, k);
            }
            const rr: usize = @intCast(Ed[r1 - 1] - @as(Idx, @intCast(f)) + 1);
            const cc: usize = @intCast(Ed[r2 - 1] - @as(Idx, @intCast(f)) + 1);
            Dd[(cc - 1) * w + (rr - 1)] -= s;
        }
    }
}

/// Non-contiguous off-diagonal update with membership filtering (scalar).
fn scatterOff(comptime style: Style, Doff: []Real, m: usize, E: []const Idx, f: usize, Ud: []const Real, ld: usize, wd: usize, Ed: []const Idx, a: usize, b: usize, Dd_d: []const Real) void {
    var epos: usize = 0;
    var ii: usize = b + 1;
    while (ii <= Ed.len) : (ii += 1) {
        const r = Ed[ii - 1];
        // `Ed` is sorted and `E` is sorted: advancing the cursor avoids a
        // binary search per trailing descendant row.
        while (epos < m and E[epos] < r) epos += 1;
        if (!(epos < m and E[epos] == r)) continue;
        const pi = epos;
        var jj: usize = a;
        while (jj <= b) : (jj += 1) {
            var s: Real = 0;
            var k: usize = 1;
            while (k <= wd) : (k += 1) {
                const dk: Real = if (style == .ldlt) at(Dd_d, wd, k, k) else 1.0;
                s += at(Ud, ld, ii, k) * dk * at(Ud, ld, jj, k);
            }
            // The slice may be non-contiguous: map the global column directly.
            const c: usize = @intCast(Ed[jj - 1] - @as(Idx, @intCast(f)) + 1);
            Doff[(c - 1) * m + pi] -= s;
        }
    }
}

// ---------------------------------------------------------------------------
// Intra-supernode parallel gather/scatter helpers
// ---------------------------------------------------------------------------
//
// Contribution updates write disjoint destination columns for distinct source
// columns/rows, and each element keeps the serial k-ascending reduction order,
// so chunking over those independent indices is bitwise identical to the
// serial loop. They reuse the active spin-pool phase when present.

const RankkLowerColsCtx = struct {
    M: []Real,
    n: usize,
    c0: usize,
    len: usize,
    A: []const Real,
    ld: usize,
    wd: usize,
    a0: usize,
    Dd_d: ?[]const Real,
};

fn rankkLowerColsRun(ctx: *RankkLowerColsCtx, lo: usize, hi: usize) void {
    var ci: usize = lo;
    while (ci < hi) : (ci += 1) {
        const c = ci + 1;
        var k: usize = 1;
        while (k <= ctx.wd) : (k += 1) {
            const dk = dScaleAt(ctx.Dd_d, ctx.wd, k);
            const ack = at(ctx.A, ctx.ld, ctx.a0 + c, k) * dk;
            if (ack == 0.0) continue;
            const colidx = ctx.c0 + c - 1;
            const dst = ctx.M[(colidx - 1) * ctx.n + (ctx.c0 + c - 2) .. (colidx - 1) * ctx.n + (ctx.c0 + ctx.len - 1)];
            const src = ctx.A[(k - 1) * ctx.ld + ctx.a0 + (c - 1) .. (k - 1) * ctx.ld + ctx.a0 + ctx.len];
            axpySub(dst, src, ack);
        }
    }
}

fn rankkLowerSubMt(
    M: []Real,
    n: usize,
    c0: usize,
    len: usize,
    A: []const Real,
    ld: usize,
    wd: usize,
    a0: usize,
    Dd_d: ?[]const Real,
    threads: usize,
) void {
    if (threads <= 1 or len < 2) {
        rankkLowerSub(M, n, c0, len, A, ld, wd, a0, Dd_d);
        return;
    }
    const work = len * wd * len;
    const opts = dense_core.ThreadOptions{ .threads = threads };
    const nchunks = dense_core.chunksFor(work, len, opts);
    if (nchunks <= 1) {
        rankkLowerSub(M, n, c0, len, A, ld, wd, a0, Dd_d);
        return;
    }
    var ctx = RankkLowerColsCtx{
        .M = M,
        .n = n,
        .c0 = c0,
        .len = len,
        .A = A,
        .ld = ld,
        .wd = wd,
        .a0 = a0,
        .Dd_d = Dd_d,
    };
    dense_core.runChunked(RankkLowerColsCtx, &ctx, len, nchunks, rankkLowerColsRun, null);
}

const RankkOffColsCtx = struct {
    M: []Real,
    n: usize,
    r0: usize,
    lenR: usize,
    c0: usize,
    lenC: usize,
    A: []const Real,
    ld: usize,
    wd: usize,
    rA0: usize,
    sA0: usize,
    Dd_d: ?[]const Real,
};

fn rankkOffColsRun(ctx: *RankkOffColsCtx, lo: usize, hi: usize) void {
    var ci: usize = lo;
    while (ci < hi) : (ci += 1) {
        const c = ci + 1;
        var k: usize = 1;
        while (k <= ctx.wd) : (k += 1) {
            const dk = dScaleAt(ctx.Dd_d, ctx.wd, k);
            const us = at(ctx.A, ctx.ld, ctx.sA0 + c, k) * dk;
            if (us == 0.0) continue;
            const colidx = ctx.c0 + c - 1;
            const dst = ctx.M[(colidx - 1) * ctx.n + (ctx.r0 - 1) .. (colidx - 1) * ctx.n + (ctx.r0 + ctx.lenR - 1)];
            const src = ctx.A[(k - 1) * ctx.ld + ctx.rA0 .. (k - 1) * ctx.ld + ctx.rA0 + ctx.lenR];
            axpySub(dst, src, us);
        }
    }
}

fn rankkOffSubMt(
    M: []Real,
    n: usize,
    r0: usize,
    lenR: usize,
    c0: usize,
    lenC: usize,
    A: []const Real,
    ld: usize,
    wd: usize,
    rA0: usize,
    sA0: usize,
    Dd_d: ?[]const Real,
    threads: usize,
) void {
    if (threads <= 1 or lenC < 2) {
        rankkOffSub(M, n, r0, lenR, c0, lenC, A, ld, wd, rA0, sA0, Dd_d);
        return;
    }
    const work = lenC * wd * lenR;
    const opts = dense_core.ThreadOptions{ .threads = threads };
    const nchunks = dense_core.chunksFor(work, lenC, opts);
    if (nchunks <= 1) {
        rankkOffSub(M, n, r0, lenR, c0, lenC, A, ld, wd, rA0, sA0, Dd_d);
        return;
    }
    var ctx = RankkOffColsCtx{
        .M = M,
        .n = n,
        .r0 = r0,
        .lenR = lenR,
        .c0 = c0,
        .lenC = lenC,
        .A = A,
        .ld = ld,
        .wd = wd,
        .rA0 = rA0,
        .sA0 = sA0,
        .Dd_d = Dd_d,
    };
    dense_core.runChunked(RankkOffColsCtx, &ctx, lenC, nchunks, rankkOffColsRun, null);
}

const ScatterLowerCtx = struct {
    ldlt: bool,
    Dd: []Real,
    w: usize,
    f: usize,
    Ud: []const Real,
    ld: usize,
    wd: usize,
    Ed: []const Idx,
    a: usize,
    b: usize,
    Dd_d: []const Real,
};

fn scatterLowerRun(ctx: *ScatterLowerCtx, lo: usize, hi: usize) void {
    var ri: usize = lo;
    while (ri < hi) : (ri += 1) {
        const r2 = ctx.a + ri;
        var r1 = r2;
        while (r1 <= ctx.b) : (r1 += 1) {
            var s: Real = 0;
            var k: usize = 1;
            while (k <= ctx.wd) : (k += 1) {
                const dk: Real = if (ctx.ldlt) at(ctx.Dd_d, ctx.wd, k, k) else 1.0;
                s += at(ctx.Ud, ctx.ld, r1, k) * dk * at(ctx.Ud, ctx.ld, r2, k);
            }
            const rr: usize = @intCast(ctx.Ed[r1 - 1] - @as(Idx, @intCast(ctx.f)) + 1);
            const cc: usize = @intCast(ctx.Ed[r2 - 1] - @as(Idx, @intCast(ctx.f)) + 1);
            ctx.Dd[(cc - 1) * ctx.w + (rr - 1)] -= s;
        }
    }
}

fn scatterLowerMt(
    comptime style: Style,
    Dd: []Real,
    w: usize,
    f: usize,
    Ud: []const Real,
    ld: usize,
    wd: usize,
    Ed: []const Idx,
    a: usize,
    b: usize,
    Dd_d: []const Real,
    threads: usize,
) void {
    const ncols = if (b >= a) b - a + 1 else 0;
    const work = ncols * ncols * wd / 2;
    if (threads <= 1 or ncols < 2 or work < dense_core.min_parallel_elems) {
        scatterLower(style, Dd, w, f, Ud, ld, wd, Ed, a, b, Dd_d);
        return;
    }
    var ctx = ScatterLowerCtx{
        .ldlt = style == .ldlt,
        .Dd = Dd,
        .w = w,
        .f = f,
        .Ud = Ud,
        .ld = ld,
        .wd = wd,
        .Ed = Ed,
        .a = a,
        .b = b,
        .Dd_d = Dd_d,
    };
    const opts = dense_core.ThreadOptions{ .threads = threads };
    const nchunks = dense_core.chunksFor(work, ncols, opts);
    if (nchunks <= 1) {
        scatterLower(style, Dd, w, f, Ud, ld, wd, Ed, a, b, Dd_d);
        return;
    }
    dense_core.runChunked(ScatterLowerCtx, &ctx, ncols, nchunks, scatterLowerRun, null);
}

const ScatterOffCtx = struct {
    ldlt: bool,
    Doff: []Real,
    m: usize,
    E: []const Idx,
    f: usize,
    Ud: []const Real,
    ld: usize,
    wd: usize,
    Ed: []const Idx,
    a: usize,
    b: usize,
    Dd_d: []const Real,
};

fn scatterOffRun(ctx: *ScatterOffCtx, lo: usize, hi: usize) void {
    var row: usize = ctx.b + 1 + lo;
    const row_end = ctx.b + 1 + hi;
    while (row < row_end) : (row += 1) {
        const r = ctx.Ed[row - 1];
        const pi = lowerBound(ctx.E, r);
        if (!(pi < ctx.m and ctx.E[pi] == r)) continue;
        var jj: usize = ctx.a;
        while (jj <= ctx.b) : (jj += 1) {
            var s: Real = 0;
            var k: usize = 1;
            while (k <= ctx.wd) : (k += 1) {
                const dk: Real = if (ctx.ldlt) at(ctx.Dd_d, ctx.wd, k, k) else 1.0;
                s += at(ctx.Ud, ctx.ld, row, k) * dk * at(ctx.Ud, ctx.ld, jj, k);
            }
            const c: usize = @intCast(ctx.Ed[jj - 1] - @as(Idx, @intCast(ctx.f)) + 1);
            ctx.Doff[(c - 1) * ctx.m + pi] -= s;
        }
    }
}

fn scatterOffMt(
    comptime style: Style,
    Doff: []Real,
    m: usize,
    E: []const Idx,
    f: usize,
    Ud: []const Real,
    ld: usize,
    wd: usize,
    Ed: []const Idx,
    a: usize,
    b: usize,
    Dd_d: []const Real,
    threads: usize,
) void {
    if (b >= Ed.len) return;
    const rows = Ed.len - b;
    const ncols = if (b >= a) b - a + 1 else 0;
    const work = rows * ncols * wd;
    if (threads <= 1 or rows < 2 or work < dense_core.min_parallel_elems) {
        scatterOff(style, Doff, m, E, f, Ud, ld, wd, Ed, a, b, Dd_d);
        return;
    }
    var ctx = ScatterOffCtx{
        .ldlt = style == .ldlt,
        .Doff = Doff,
        .m = m,
        .E = E,
        .f = f,
        .Ud = Ud,
        .ld = ld,
        .wd = wd,
        .Ed = Ed,
        .a = a,
        .b = b,
        .Dd_d = Dd_d,
    };
    const opts = dense_core.ThreadOptions{ .threads = threads };
    const nchunks = dense_core.chunksFor(work, rows, opts);
    if (nchunks <= 1) {
        scatterOff(style, Doff, m, E, f, Ud, ld, wd, Ed, a, b, Dd_d);
        return;
    }
    dense_core.runChunked(ScatterOffCtx, &ctx, rows, nchunks, scatterOffRun, null);
}

// ---------------------------------------------------------------------------
// One supernode step
// ---------------------------------------------------------------------------

/// Process-lifetime pool of packed BLAS workspaces. A fresh
/// `Front.Workspace` is multi-MB; eager init/free per factorization penalized
/// small/medium cases even when host LAPACK/BLAS handled every front and the
/// packed workspace was never touched. Pooled workspaces use the stable page
/// allocator (never the caller/test allocator), are acquired lazily on first
/// factorization, and are reused across calls.
const WorkspacePool = struct {
    const capacity = 16;
    const Slot = struct {
        ws: ?Front.Workspace = null,
        threads: usize = 0,
        in_use: bool = false,
    };

    mutex: std.Io.Mutex = .init,
    slots: [capacity]Slot = .{
        .{}, .{}, .{}, .{},
        .{}, .{}, .{}, .{},
        .{}, .{}, .{}, .{},
        .{}, .{}, .{}, .{},
    },

    fn acquire(self: *WorkspacePool, threads_in: usize) ?FrontWorkspaceLease {
        const req = @max(threads_in, 1);
        self.mutex.lockUncancelable(frontIo());
        for (&self.slots, 0..) |*slot, idx| {
            if (!slot.in_use and slot.ws != null and slot.threads >= req) {
                slot.in_use = true;
                self.mutex.unlock(frontIo());
                return .{ .pool = self, .slot_index = idx, .ws = &slot.ws.?, .owned = false };
            }
        }
        for (&self.slots, 0..) |*slot, idx| {
            if (!slot.in_use and slot.ws == null) {
                slot.in_use = true;
                self.mutex.unlock(frontIo());
                const ws = Front.initWorkspace(@import("alloc.zig").page, req) catch {
                    self.mutex.lockUncancelable(frontIo());
                    slot.in_use = false;
                    self.mutex.unlock(frontIo());
                    return null;
                };
                self.mutex.lockUncancelable(frontIo());
                slot.ws = ws;
                slot.threads = req;
                self.mutex.unlock(frontIo());
                return .{ .pool = self, .slot_index = idx, .ws = &slot.ws.?, .owned = false };
            }
        }
        self.mutex.unlock(frontIo());
        const owned_ws = @import("alloc.zig").page.create(Front.Workspace) catch return null;
        owned_ws.* = Front.initWorkspace(@import("alloc.zig").page, req) catch {
            @import("alloc.zig").page.destroy(owned_ws);
            return null;
        };
        return .{ .pool = self, .slot_index = 0, .ws = owned_ws, .owned = true };
    }

    fn release(self: *WorkspacePool, lease: *FrontWorkspaceLease) void {
        if (lease.owned) {
            lease.ws.deinit();
            @import("alloc.zig").page.destroy(lease.ws);
        } else {
            self.mutex.lockUncancelable(frontIo());
            self.slots[lease.slot_index].in_use = false;
            self.mutex.unlock(frontIo());
        }
    }
};

var g_workspace_pool: WorkspacePool = .{};

/// Checked-out workspace from the process pool; release exactly once.
pub const FrontWorkspaceLease = struct {
    pool: *WorkspacePool,
    slot_index: usize,
    ws: *Front.Workspace,
    owned: bool,

    pub fn release(self: *FrontWorkspaceLease) void {
        self.pool.release(self);
        self.* = undefined;
    }
};

pub fn acquireFrontWorkspace(threads: usize) ?FrontWorkspaceLease {
    return g_workspace_pool.acquire(threads);
}

/// Shared packed BLAS-3 state of one factorization. `lock` serializes the
/// BLAS calls of the level-scheduled workers (the workspace is shared, the
/// per-worker `scratch` passed to `stepSupernode` is not).
const FrontCtx = struct {
    ws: *Front.Workspace,
    lock: *std.Io.Mutex,
};

const StepInput = struct {
    mat: *const matrices.Mat,
    exrows: *const supernodal.Packed,
    setup: *const supernodal.ContributingSetup,
    diag: []Real,
    offdiag: []Real,
    diagptr: []const Idx,
    offptr: []const Idx,
    check: bool,
    /// Packed-BLAS-3 state; null keeps the historical kernels everywhere.
    front: ?FrontCtx = null,
    /// Worker count handed to packed BLAS-3 front kernels (1 on parallel
    /// level workers; the requested thread count on serial root fronts).
    blas_threads: usize = 1,
    /// Work gate for the packed BLAS-3 threading.
    blas_min_panel: usize = std.math.maxInt(usize),
    /// Per-worker pack scratch length (`wmax²`).
    scratch_len: usize = 0,
};

fn frontLock(f: FrontCtx) void {
    f.lock.lockUncancelable(frontIo());
}

fn frontUnlock(f: FrontCtx) void {
    f.lock.unlock(frontIo());
}

fn stepSupernode(
    comptime style: Style,
    j: usize,
    in: *const StepInput,
    scratch: []Real,
    st: ?*SuperStats,
    pivot: *u64,
) !void {
    const setup = in.setup;
    const f: usize = @intCast(setup.firstcol[j]);
    const l: usize = @intCast(setup.lastcol[j]);
    const w = l - f + 1;
    const E = in.exrows.row(j);
    const m = E.len;

    const Dd = in.diag[@intCast(in.diagptr[j])..@intCast(in.diagptr[j + 1])];
    const Doff = in.offdiag[@intCast(in.offptr[j])..@intCast(in.offptr[j + 1])];
    const n_total: usize = @intCast(in.mat.n);
    // Single-supernode fully-dense matrix (e.g. a dense SPD input): the lower
    // triangle is already stored contiguously in canonical row order, so copy
    // it directly instead of zeroing the whole w×w block and scanning every
    // column entry by entry.
    const dense_full = f == 1 and l == n_total and w == n_total and m == 0 and
        setup.contrib.row(j).len == 0 and
        in.mat.nnz == @as(u64, @intCast(n_total * n_total));
    if (dense_full) {
        var jj: usize = 0;
        while (jj < w) : (jj += 1) {
            const start: usize = @intCast(in.mat.colptr[jj] - 1);
            const src = start + jj;
            const dst = jj * w + jj;
            const len = w - jj;
            @memcpy(Dd[dst .. dst + len], in.mat.nzval[src .. src + len]);
        }
    } else {
        @memset(Dd, 0);
        @memset(Doff, 0);
        diagLower(Dd, w, in.mat, f, l);
        offdiagBlock(Doff, m, w, in.mat, E, f, l);
    }
    if (st) |s| s.supernodes += 1;

    const triples = setup.contrib.row(j);
    var q: usize = 0;
    while (q < triples.len) : (q += 3) {
        const d: usize = @intCast(triples[q]);
        const a: usize = @intCast(triples[q + 1]);
        const b: usize = @intCast(triples[q + 2]);
        const Ed = in.exrows.row(d);
        const md = Ed.len;
        const wd: usize = @intCast(setup.lastcol[d] - setup.firstcol[d] + 1);
        const Ud = in.offdiag[@intCast(in.offptr[d])..@intCast(in.offptr[d + 1])];
        const Dd_d = in.diag[@intCast(in.diagptr[d])..@intCast(in.diagptr[d + 1])];

        const len = b - a + 1;
        const pos_first: usize = @intCast(Ed[a - 1] - setup.firstcol[j] + 1);
        const pos_last: usize = @intCast(Ed[b - 1] - setup.firstcol[j] + 1);
        const cols_contig = (len == pos_last - pos_first + 1);
        if (st) |s| s.contrib_triples += 1;

        // Diagonal-block update: Dd -= US · diag(D_d) · USᵀ.
        if (cols_contig) {
            if (st) |s| s.contig_diag += 1;
            var did_diag = false;
            if (style == .chol and in.front != null and
                blasRankkGate(len, len, wd) and scratch.len >= len * wd)
            {
                const fc = in.front.?;
                const ok = blk: {
                    frontLock(fc);
                    defer frontUnlock(fc);
                    Front.rankK(fc.ws, scratch, Dd, w, pos_first - 1, len, Ud, md, a - 1, wd, -1, in.blas_threads, in.blas_min_panel) catch break :blk false;
                    break :blk true;
                };
                if (ok) did_diag = true;
            } else if (style == .ldlt and in.blas_threads <= 1 and dense_core.hostGemmAvailable() and
                len * wd >= 1024 and scratch.len >= len * wd)
            {
                // Julia's `_ngpeyton_ldlt_supernode!` forms `US·diag(D)` and
                // applies the weighted rank-k update with a BLAS-3 gemm once
                // `len·wd >= 1024`; match that path (lower triangle only is
                // consumed by the diagonal factor, the upper part of Dd is
                // never read).
                packWeightedRows(Ud, md, a - 1, len, wd, Dd_d, scratch);
                const c_off = (pos_first - 1) * w + (pos_first - 1);
                if (dense_core.tryGemmNtUpdate(
                    Ud[a - 1 ..],
                    md,
                    scratch[0 .. len * wd],
                    len,
                    Dd[c_off..],
                    w,
                    len,
                    len,
                    wd,
                    -1,
                    1,
                )) did_diag = true;
            }
            if (!did_diag) rankkLowerSubMt(Dd, w, pos_first, len, Ud, md, wd, a - 1, if (style == .ldlt) Dd_d else null, in.blas_threads);
        } else {
            if (st) |s| s.scatter_diag += 1;
            scatterLowerMt(style, Dd, w, f, Ud, md, wd, Ed, a, b, Dd_d, in.blas_threads);
        }

        // Off-diagonal update: Doff -= UT · diag(D_d) · USᵀ, where UT are the
        // descendant rows that also lie in this supernode's external rows E.
        if (b >= Ed.len) continue;
        const p_off0 = lowerBound(E, Ed[b]);
        const p_end0 = lowerBound(E, Ed[Ed.len - 1]);
        const rows = Ed.len - b;
        const rows_contig = p_off0 < m and E[p_off0] == Ed[b] and
            p_end0 < m and E[p_end0] == Ed[Ed.len - 1] and
            p_end0 - p_off0 + 1 == rows;
        if (cols_contig and rows_contig) {
            if (st) |s| s.contig_off += 1;
            var did_off = false;
            if (style == .chol and in.front != null and
                blasRankkGate(rows, len, wd) and scratch.len >= len * wd)
            {
                const fc = in.front.?;
                const ok = blk: {
                    frontLock(fc);
                    defer frontUnlock(fc);
                    Front.gemmNt(fc.ws, scratch, Doff, m, p_off0, rows, pos_first - 1, len, Ud, md, b, Ud, md, a - 1, wd, -1, in.blas_threads, in.blas_min_panel) catch break :blk false;
                    break :blk true;
                };
                if (ok) did_off = true;
            } else if (style == .ldlt and in.blas_threads <= 1 and dense_core.hostGemmAvailable() and
                rows * wd >= 1024 and scratch.len >= len * wd)
            {
                // `Doff -= UT · diag(D) · USᵀ`: A = UT (rows × wd),
                // B = US·diag(D) (len × wd), C = Doff[p_off.., pos_first..].
                packWeightedRows(Ud, md, a - 1, len, wd, Dd_d, scratch);
                const c_off = (pos_first - 1) * m + p_off0;
                if (dense_core.tryGemmNtUpdate(
                    Ud[b..],
                    md,
                    scratch[0 .. len * wd],
                    len,
                    Doff[c_off..],
                    m,
                    rows,
                    len,
                    wd,
                    -1,
                    1,
                )) did_off = true;
            }
            if (!did_off) rankkOffSubMt(Doff, m, p_off0 + 1, rows, pos_first, len, Ud, md, wd, b, a - 1, if (style == .ldlt) Dd_d else null, in.blas_threads);
        } else {
            if (st) |s| s.scatter_off += 1;
            scatterOffMt(style, Doff, m, E, f, Ud, md, wd, Ed, a, b, Dd_d, in.blas_threads);
        }
    }

    if (style == .chol and in.front != null and in.check and
        blasFactorGate(w) and scratch.len >= w * w)
    {
        const fc = in.front.?;
        const lp = scratch[0 .. w * w];
        var pivot_local: usize = 0;
        var inplace_fail = false;
        frontLock(fc);
        var ok = false;
        var factored_ok = false;
        if (Front.potrfC(fc.ws, lp, Dd, w, w, in.blas_threads, in.blas_min_panel, &pivot_local)) |_| {
            factored_ok = true;
            if (m == 0) {
                ok = true;
            } else if (blasSolveGate(m, w)) {
                if (Front.solveLowerC(fc.ws, lp, Dd, w, Doff, m, m, w, in.blas_threads, in.blas_min_panel)) |_| {
                    ok = true;
                } else |_| {}
            }
        } else |err| {
            if (err == error.NotPositiveDefinite and pivot_local != 0) inplace_fail = true;
        }
        frontUnlock(fc);
        if (inplace_fail) {
            pivot.* = @intCast(f + pivot_local - 1);
            return error.NotPositiveDefinite;
        }
        if (ok) return;
        if (factored_ok) {
            if (m > 0) offdiagSolve(Doff, m, w, Dd);
            return;
        }
        // Non-PD via the scratch-only fallback (or an allocation failure):
        // `Dd` is untouched on that path, so the scalar kernel below reports
        // the failing column.
    }
    if (style == .ldlt) {
        // Dense diagonal block: Julia's `ldl_lower!` switches to the blocked
        // BLAS-3 LDLᵀ for width > 32 (panels of 32 with gemm/trsm updates);
        // port that through the shared front kernel.
        var blocked_ldlt = false;
        if (in.front != null and w > 32 and dense_core.hostGemmAvailable() and
            scratch.len >= @max(@as(usize, 32 * 32), (w - 32) * 32))
        {
            var piv_local: usize = 0;
            var spd_done = false;
            if (scratch.len >= w * w and dense_core.lowerDiagPositive(Dd, w)) {
                spd_done = dense_core.tryPotrfToLdltLower(scratch[0 .. w * w], Dd, w);
            }
            if (spd_done) {
                blocked_ldlt = true;
            } else {
                const fc = in.front.?;
                frontLock(fc);
                const res = Front.ldlBlocked(fc.ws, scratch, Dd, w, &piv_local);
                frontUnlock(fc);
                if (res) |_| {
                    blocked_ldlt = true;
                } else |err| {
                    if (err == error.SingularPivot and piv_local != 0) {
                        pivot.* = @intCast(f + piv_local - 1);
                        return error.SingularPivot;
                    }
                    return err;
                }
            }
        }
        if (!blocked_ldlt) try ldlLower(Dd, w, f, pivot);
        if (m > 0) {
            // Route the unit-lower solve through `trsm`:
            // `Doff <- Doff (D Lᵀ)⁻¹ = (Doff L⁻ᵀ) diag(1/D)`, matching
            // `offdiag_solve_ldl!`'s `rdiv!` path.
            var solved = false;
            if (in.front != null and blasSolveGate(m, w) and scratch.len >= w * w) {
                const fc = in.front.?;
                frontLock(fc);
                if (Front.solveLowerUnitC(fc.ws, scratch, Dd, w, Doff, m, m, w, in.blas_threads, in.blas_min_panel)) |_| {
                    solved = true;
                } else |_| {}
                frontUnlock(fc);
                if (solved) {
                    var jj: usize = 1;
                    while (jj <= w) : (jj += 1) scaleInPlace(col(Doff, m, jj), 1.0 / at(Dd, w, jj, jj));
                }
            }
            if (!solved) offdiagSolveLdl(Doff, m, w, Dd);
        }
    } else {
        try cholLower(Dd, w, f, in.check, pivot);
        if (m > 0) {
            // Use the packed host `trsm` for large enough off-diagonal solves
            // (width > 4 and work clearing the dispatch gate); tiny/narrow
            // panels keep the SIMD scalar kernel.
            var solved = false;
            if (in.front != null and blasSolveGate(m, w) and scratch.len >= w * w) {
                const fc = in.front.?;
                frontLock(fc);
                if (Front.solveLowerC(fc.ws, scratch, Dd, w, Doff, m, m, w, in.blas_threads, in.blas_min_panel)) |_| {
                    solved = true;
                } else |_| {}
                frontUnlock(fc);
            }
            if (!solved) offdiagSolve(Doff, m, w, Dd);
        }
    }
}

// ---------------------------------------------------------------------------
// Level-scheduled threaded driver
// ---------------------------------------------------------------------------

fn LevelDriver(comptime style: Style) type {
    return struct {
        const Job = struct {
            input: *const StepInput,
            level: []const Idx,
            start: usize,
            end: usize,
            stats: *SuperStats,
            err_pivot: *@import("atomic.zig").Value(u64),
            err_flag: *@import("atomic.zig").Value(u32),
            /// This worker's private pack scratch (shared BLAS workspace is
            /// serialized by `input.front.?.lock`).
            scratch: []Real,
            /// Optional shared level cursor for the persistent worker pool;
            /// when set, workers grab indices dynamically until the level ends.
            next: ?*@import("atomic.zig").Value(usize) = null,
            /// Per-worker packed-BLAS front state (private workspace + pack
            /// scratch); null falls back to the shared `input.front`.
            front: ?FrontCtx = null,
        };

        /// Process one contiguous chunk (`start..end`) of a level bucket in
        /// increasing supernode order, or grab individual indices from `next`.
        /// Independent of every other chunk, so the factor values cannot depend
        /// on the scheduling.
        fn runChunk(job: *const Job) void {
            var in_local = job.input.*;
            if (job.front) |fc| in_local.front = fc;
            if (job.next != null) in_local.blas_threads = 1;
            const input = &in_local;
            if (job.next) |cursor| {
                while (true) {
                    if (job.err_flag.load(.acquire) != 0) return;
                    const t = cursor.fetchAdd(1, .monotonic);
                    if (t >= job.level.len) return;
                    const j: usize = @intCast(job.level[t]);
                    var pk: u64 = 0;
                    stepSupernode(style, j, input, job.scratch, job.stats, &pk) catch {
                        job.err_flag.store(1, .release);
                        if (pk != 0) _ = job.err_pivot.fetchMin(pk, .monotonic);
                        return;
                    };
                }
            }
            var t = job.start;
            while (t < job.end) : (t += 1) {
                const j: usize = @intCast(job.level[t]);
                var pk: u64 = 0;
                stepSupernode(style, j, input, job.scratch, job.stats, &pk) catch {
                    job.err_flag.store(1, .release);
                    if (pk != 0) _ = job.err_pivot.fetchMin(pk, .monotonic);
                };
            }
        }

        const PoolCtx = struct {
            jobs: []Job,
            next: *@import("atomic.zig").Value(usize),
        };

        fn poolRun(raw: *const anyopaque, worker: usize, nworkers: usize) void {
            _ = nworkers;
            const ctx: *const PoolCtx = @ptrCast(@alignCast(raw));
            runChunk(&ctx.jobs[worker]);
        }
    };
}

/// Estimated multiply-adds for one supernode step: the diagonal factor
/// (`w³/6`), the off-diagonal triangular solve (`m·w²/2`), and the gather
/// updates from every contributing descendant (`len²·wd` diagonal +
/// `rows·len·wd` off-diagonal, the exact loop bounds of `rankkLowerSub` /
/// `rankkOffSub` and their scatter fallbacks). Only a monotone level-work
/// proxy is needed: the gate compares it against a measured spawn cost.
fn supernodeWork(
    j: usize,
    setup: *const supernodal.ContributingSetup,
    exrows: *const supernodal.Packed,
) u128 {
    const f: u128 = @intCast(setup.firstcol[j]);
    const l: u128 = @intCast(setup.lastcol[j]);
    const w = l - f + 1;
    const m: u128 = @intCast(exrows.row(j).len);
    var work: u128 = w * w * w / 6 + m * w * w / 2;
    const triples = setup.contrib.row(j);
    var q: usize = 0;
    while (q < triples.len) : (q += 3) {
        const d: usize = @intCast(triples[q]);
        const a: u128 = @intCast(triples[q + 1]);
        const b: u128 = @intCast(triples[q + 2]);
        const Ed = exrows.row(d);
        const md: u128 = @intCast(Ed.len);
        const wd: u128 = @intCast(setup.lastcol[d] - setup.firstcol[d] + 1);
        const len = b - a + 1;
        work += len * len * wd;
        if (b < md) work += (md - b) * len * wd;
    }
    return work;
}

/// `supernodeWork` summed over one level bucket.
fn levelWork(
    level: []const Idx,
    setup: *const supernodal.ContributingSetup,
    exrows: *const supernodal.Packed,
) u128 {
    var total: u128 = 0;
    for (level) |jv| total += supernodeWork(@intCast(jv), setup, exrows);
    return total;
}

/// `levelWork` summed over every multi-panel level: the work the level
/// scheduler can actually split (single-panel levels are sequential).
fn parallelWork(
    setup: *const supernodal.ContributingSetup,
    exrows: *const supernodal.Packed,
) u128 {
    var total: u128 = 0;
    var r: usize = 1;
    while (r <= setup.levels.rowCount()) : (r += 1) {
        const lvl = setup.levels.row(r);
        if (lvl.len >= 2) total += levelWork(lvl, setup, exrows);
    }
    return total;
}

fn runThreaded(
    comptime style: Style,
    allocator: std.mem.Allocator,
    input: *const StepInput,
    setup: *const supernodal.ContributingSetup,
    opts: FactorOptions,
    pivot_out: *u64,
) !void {
    const Driver = LevelDriver(style);
    const maxlevel = setup.levels.rowCount();
    const nthreads = @max(@as(usize, 1), opts.threads);

    const chunk_stats = try allocator.alloc(SuperStats, nthreads);
    defer allocator.free(chunk_stats);
    const jobs = try allocator.alloc(Driver.Job, nthreads);
    defer allocator.free(jobs);
    const use_pool = supernodal.RealPool.isCAllocator(allocator);
    const scratch_all = try g_super_scratch_pool.acquire(allocator, nthreads * @max(input.scratch_len, 1), use_pool);
    defer g_super_scratch_pool.release(allocator, scratch_all, use_pool);
    // One private packed-BLAS workspace per level worker; the old shared
    // workspace + mutex serialized every host/front call across workers.
    const WorkerFront = struct {
        lease: ?FrontWorkspaceLease = null,
        lock: std.Io.Mutex = .init,
    };
    const worker_fronts = try allocator.alloc(WorkerFront, nthreads);
    defer {
        for (worker_fronts) |*wf| if (wf.lease) |*lease| lease.release();
        allocator.free(worker_fronts);
    }
    for (worker_fronts) |*wf| wf.* = .{};
    for (worker_fronts) |*wf| wf.lease = acquireFrontWorkspace(1);

    var total = SuperStats{};
    var err_pivot = @import("atomic.zig").Value(u64).init(std.math.maxInt(u64));
    var err_flag = @import("atomic.zig").Value(u32).init(0);
    var cursor = @import("atomic.zig").Value(usize).init(0);

    const spool_opt: ?*spin_pool.Pool = if (nthreads > 1 and maxlevel >= 2)
        spin_pool.begin(nthreads)
    else
        null;
    defer spin_pool.end(spool_opt);

    var r: usize = 1;
    while (r <= maxlevel) : (r += 1) {
        const lvl = setup.levels.row(r);
        const eligible = lvl.len >= 2 and levelWork(lvl, setup, input.exrows) >= @as(u128, opts.min_level_elems);
        const nchunks = if (eligible) @min(nthreads, lvl.len) else 1;
        if (nchunks <= 1) {
            chunk_stats[0] = .{};
            Driver.runChunk(&.{
                .input = input,
                .level = lvl,
                .start = 0,
                .end = lvl.len,
                .stats = &chunk_stats[0],
                .err_pivot = &err_pivot,
                .err_flag = &err_flag,
                .scratch = scratch_all[0..input.scratch_len],
            });
            total.add(chunk_stats[0]);
            if (err_flag.load(.acquire) != 0) break;
            continue;
        }
        total.spawned_levels += 1;
        total.max_chunks = @max(total.max_chunks, nchunks);
        cursor.store(0, .release);
        for (0..nthreads) |i| {
            chunk_stats[i] = .{};
            const wf = &worker_fronts[i];
            jobs[i] = .{
                .input = input,
                .level = lvl,
                .start = 0,
                .end = 0,
                .stats = &chunk_stats[i],
                .err_pivot = &err_pivot,
                .err_flag = &err_flag,
                .scratch = scratch_all[i * input.scratch_len ..][0..input.scratch_len],
                .next = &cursor,
                .front = if (wf.lease) |*lease| .{ .ws = lease.ws, .lock = &wf.lock } else null,
            };
        }
        var pctx = Driver.PoolCtx{ .jobs = jobs, .next = &cursor };
        if (spin_pool.current()) |spool| {
            spool.run(.{ .ctx = @ptrCast(&pctx), .runFn = Driver.poolRun });
        } else {
            const pool = thread_pool.get(nchunks);
            pool.run(.{ .ctx = @ptrCast(&pctx), .runFn = Driver.poolRun });
        }
        for (chunk_stats) |st| total.add(st);
        if (err_flag.load(.acquire) != 0) break;
    }

    if (opts.stats) |s| {
        total.threaded = total.spawned_levels > 0;
        s.* = total;
    }
    const failed = err_flag.load(.acquire) != 0;
    if (failed) {
        const pmin = err_pivot.load(.acquire);
        if (pmin != std.math.maxInt(u64)) pivot_out.* = pmin;
        return if (style == .chol) error.NotPositiveDefinite else error.SingularPivot;
    }
}

// ---------------------------------------------------------------------------
// Factorization
// ---------------------------------------------------------------------------

fn clonePacked(allocator: std.mem.Allocator, src: *const supernodal.Packed) !supernodal.Packed {
    const data = try allocator.alloc(Idx, src.data.len);
    errdefer allocator.free(data);
    @memcpy(data, src.data);
    const ptr = try allocator.alloc(Idx, src.ptr.len);
    errdefer allocator.free(ptr);
    @memcpy(ptr, src.ptr);
    return .{ .data = data, .ptr = ptr };
}

/// Factor `mat` (already permuted to the ordering `p_in`) using the
/// supernode partition and external rows/contributions from `setup`
/// (fundamental boundaries, as in `_ngpeyton_factorize`).
pub fn factorizeSupernodal(
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    setup: *const supernodal.ContributingSetup,
    p_in: ?[]const Idx,
    comptime style: Style,
    opts: FactorOptions,
) !SupernodalFactor {
    const n = try toUsize(mat.n);
    if (mat.colptr.len != n + 1) return error.BadMatrix;
    const ns = setup.firstcol.len - 1; // 1-based, len ns+1
    if (ns == 0) return error.BadSetup;

    const data_len = setup.extrows.data.len;
    const ptr_len = setup.extrows.ptr.len;
    const total_idx: usize = 2 * (ns + 1) + data_len + ptr_len +
        2 * (ns + 2) + 2 * (n + 1);
    const meta_words: usize = @max(
        @as(usize, 1),
        (total_idx * @sizeOf(Idx) + @sizeOf(u64) - 1) / @sizeOf(u64),
    );
    const use_pool = supernodal.RealPool.isCAllocator(allocator);
    const meta = try g_super_meta_pool.acquire(allocator, meta_words, use_pool);
    errdefer g_super_meta_pool.release(allocator, meta, use_pool);
    const ibase: [*]Idx = @ptrCast(@alignCast(meta.ptr));
    var moff: usize = 0;
    const firstcol = ibase[moff .. moff + ns + 1];
    moff += ns + 1;
    const lastcol = ibase[moff .. moff + ns + 1];
    moff += ns + 1;
    const ext_data = ibase[moff .. moff + data_len];
    moff += data_len;
    const ext_ptr = ibase[moff .. moff + ptr_len];
    moff += ptr_len;
    const diagptr = ibase[moff .. moff + ns + 2];
    moff += ns + 2;
    const offptr = ibase[moff .. moff + ns + 2];
    moff += ns + 2;
    const p = ibase[moff .. moff + n + 1];
    moff += n + 1;
    const ip = ibase[moff .. moff + n + 1];
    moff += n + 1;

    @memcpy(firstcol, setup.firstcol[0 .. ns + 1]);
    @memcpy(lastcol, setup.lastcol[0 .. ns + 1]);
    firstcol[0] = 0;
    lastcol[0] = 0;
    @memcpy(ext_data, setup.extrows.data);
    @memcpy(ext_ptr, setup.extrows.ptr);
    const extrows = supernodal.Packed{ .data = ext_data, .ptr = ext_ptr };

    diagptr[0] = 0;
    diagptr[1] = 1;
    offptr[0] = 0;
    offptr[1] = 1;
    var j: usize = 1;
    while (j <= ns) : (j += 1) {
        const w: Idx = lastcol[j] - firstcol[j] + 1;
        const m: Idx = @intCast(extrows.row(j).len);
        diagptr[j + 1] = try std.math.add(Idx, diagptr[j], try std.math.mul(Idx, w, w));
        offptr[j + 1] = try std.math.add(Idx, offptr[j], try std.math.mul(Idx, m, w));
    }

    const ndiag: usize = @intCast(diagptr[ns + 1]);
    const noffdiag: usize = @intCast(offptr[ns + 1]);
    const vals = try g_super_vals_pool.acquire(allocator, ndiag + noffdiag, use_pool);
    errdefer g_super_vals_pool.release(allocator, vals, use_pool);
    const diag = vals[0..ndiag];
    const offdiag = vals[ndiag .. ndiag + noffdiag];
    vals[0] = 0;
    vals[ndiag] = 0;
    // Each block is zeroed when its supernode is processed (stepSupernode), so
    // a buffer-wide zero-fill here would be a second redundant pass.

    p[0] = 0;
    if (p_in) |src| {
        if (src.len != n + 1) return error.BadPermutation;
        @memcpy(p, src);
    } else {
        var t: usize = 1;
        while (t <= n) : (t += 1) p[t] = @intCast(t);
    }
    ip[0] = 0;
    @memset(ip[1..], 0);
    j = 1;
    while (j <= n) : (j += 1) ip[@intCast(p[j])] = @intCast(j);

    // Packed-BLAS-3 state: one workspace (serial BLAS calls; the callers own
    // the parallelism) and a per-worker pack scratch of `wmax²` reals.
    var wmax: usize = 0;
    j = 1;
    while (j <= ns) : (j += 1) {
        const w: usize = @intCast(lastcol[j] - firstcol[j] + 1);
        if (w > wmax) wmax = w;
    }
    const scratch_len = @max(wmax * wmax, 1);
    const maxlevel = setup.levels.rowCount();
    const use_threads = opts.threads > 1 and maxlevel >= 2 and ns >= 4 and
        parallelWork(setup, &extrows) >= @as(u128, opts.min_parallel_elems);
    var front_lease = acquireFrontWorkspace(if (use_threads) opts.threads else 1);
    defer if (front_lease) |*lease| lease.release();
    var front_lock: std.Io.Mutex = .init;
    var front_ctx: ?FrontCtx = null;
    if (front_lease) |*lease| front_ctx = .{ .ws = lease.ws, .lock = &front_lock };

    const input = StepInput{
        .mat = mat,
        .exrows = &extrows,
        .setup = setup,
        .diag = diag,
        .offdiag = offdiag,
        .diagptr = diagptr,
        .offptr = offptr,
        .check = opts.check,
        .front = front_ctx,
        .blas_threads = if (use_threads) opts.threads else 1,
        .blas_min_panel = 1 << 17,
        .scratch_len = scratch_len,
    };
    var pivot: u64 = 0;
    if (!use_threads) {
        const serial_scratch = try g_super_scratch_pool.acquire(allocator, @max(scratch_len, 1), use_pool);
        defer g_super_scratch_pool.release(allocator, serial_scratch, use_pool);
        var st = SuperStats{};
        j = 1;
        while (j <= ns) : (j += 1) {
            stepSupernode(style, j, &input, serial_scratch, if (opts.stats != null) &st else null, &pivot) catch |err| {
                if (opts.pivot_out) |out| out.* = pivot;
                return err;
            };
        }
        if (opts.stats) |s| s.* = st;
    } else {
        runThreaded(style, allocator, &input, setup, opts, &pivot) catch |err| {
            if (opts.pivot_out) |out| out.* = pivot;
            return err;
        };
    }
    if (opts.pivot_out) |out| out.* = 0;

    return .{
        .n = mat.n,
        .ns = ns,
        .style = style,
        .firstcol = firstcol,
        .lastcol = lastcol,
        .extrows = extrows,
        .diag = diag,
        .offdiag = offdiag,
        .vals = vals,
        .pooled = use_pool,
        .meta = meta,
        .meta_pooled = use_pool,
        .diagptr = diagptr,
        .offptr = offptr,
        .p = p,
        .ip = ip,
    };
}

// ---------------------------------------------------------------------------
// Implicit L residual (block matvecs; L D Lᵀ is never formed)
// ---------------------------------------------------------------------------

/// `‖A x − L Lᵀ x‖ / ‖A x‖` (Cholesky) or `‖A x − L D Lᵀ x‖ / ‖A x‖` (LDLᵀ),
/// assembling `L` implicitly from the packed blocks.
pub fn residualSupernodal(
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    f: *const SupernodalFactor,
    x: []const Real,
) !Real {
    const n = try toUsize(mat.n);
    if (x.len != n or f.n != mat.n) return error.BadVector;

    const ax = try allocator.alloc(Real, n);
    defer allocator.free(ax);
    const wv = try allocator.alloc(Real, n);
    defer allocator.free(wv);
    @memset(ax, 0);
    @memset(wv, 0);

    // ax = A x (full symmetric CSC).
    var c: usize = 0;
    while (c < n) : (c += 1) {
        const xc = x[c];
        var p: usize = @intCast(mat.colptr[c] - 1);
        const end: usize = @intCast(mat.colptr[c + 1] - 1);
        while (p < end) : (p += 1) {
            ax[@intCast(mat.rowval[p] - 1)] += mat.nzval[p] * xc;
        }
    }
    var nrm2: Real = 0;
    for (ax) |v| nrm2 += v * v;
    const nrm = @sqrt(nrm2);
    if (nrm == 0) return 0;

    // wv = Lᵀ x (diagonal blocks then off-diagonal blocks). The LDLᵀ diagonal
    // block holds D, so the `i == k` term is the unit diagonal, not `D[k]`.
    var j: usize = 1;
    while (j <= f.ns) : (j += 1) {
        const w = f.width(j);
        const fcol: usize = @intCast(f.firstcol[j]);
        const Dd = f.dBlock(j);
        var k: usize = 1;
        while (k <= w) : (k += 1) {
            var s: Real = if (f.style == .ldlt)
                x[fcol + k - 2]
            else
                at(Dd, w, k, k) * x[fcol + k - 2];
            var i = k + 1;
            while (i <= w) : (i += 1) s += at(Dd, w, i, k) * x[fcol + i - 2];
            wv[fcol + k - 2] += s;
        }
        const E = f.extrows.row(j);
        const m = E.len;
        const Doff = f.oBlock(j);
        k = 1;
        while (k <= w) : (k += 1) {
            var s: Real = 0;
            var i: usize = 0;
            while (i < m) : (i += 1) s += at(Doff, m, i + 1, k) * x[@intCast(E[i] - 1)];
            wv[fcol + k - 2] += s;
        }
    }

    // LDLT: wv = D (Lᵀ x), D read from the diagonal blocks.
    if (f.style == .ldlt) {
        j = 1;
        while (j <= f.ns) : (j += 1) {
            const w = f.width(j);
            const fcol: usize = @intCast(f.firstcol[j]);
            const Dd = f.dBlock(j);
            var k: usize = 1;
            while (k <= w) : (k += 1) wv[fcol + k - 2] *= at(Dd, w, k, k);
        }
    }

    // ax = ax - L wv.
    j = 1;
    while (j <= f.ns) : (j += 1) {
        const w = f.width(j);
        const fcol: usize = @intCast(f.firstcol[j]);
        const Dd = f.dBlock(j);
        var k: usize = 1;
        while (k <= w) : (k += 1) {
            // Row k of L (strict lower from the block, unit diagonal for LDLᵀ)
            // dotted with wv.
            var s: Real = if (f.style == .ldlt) wv[fcol + k - 2] else at(Dd, w, k, k) * wv[fcol + k - 2];
            var i: usize = 1;
            while (i < k) : (i += 1) s += at(Dd, w, k, i) * wv[fcol + i - 2];
            ax[fcol + k - 2] -= s;
        }
        const E = f.extrows.row(j);
        const m = E.len;
        const Doff = f.oBlock(j);
        k = 1;
        while (k <= w) : (k += 1) {
            const wk = wv[fcol + k - 2];
            var i: usize = 0;
            while (i < m) : (i += 1) ax[@intCast(E[i] - 1)] -= at(Doff, m, i + 1, k) * wk;
        }
    }

    var d2: Real = 0;
    for (ax) |v| d2 += v * v;
    return @sqrt(d2) / nrm;
}

/// Extract the LDLᵀ `D` vector from the diagonal blocks (len n).
pub fn diagonalEntries(f: *const SupernodalFactor, out: []Real) void {
    var j: usize = 1;
    while (j <= f.ns) : (j += 1) {
        const w = f.width(j);
        const fcol: usize = @intCast(f.firstcol[j]);
        const Dd = f.dBlock(j);
        var k: usize = 1;
        while (k <= w) : (k += 1) out[fcol + k - 2] = at(Dd, w, k, k);
    }
}

/// Convert a `w×w` column-major lower Cholesky diagonal block and its `m×w`
/// column-major off-diagonal block (both packed in place) into the unit-lower
/// LDLᵀ representation: diagonal `D_j = L_jj²`, strict lower and off-diagonal
/// column `j` scaled by `1/L_jj`.
pub fn convertCholBlockToLdlt(diag: []Real, offdiag: []Real, m: usize, w: usize) void {
    var j: usize = 0;
    while (j < w) : (j += 1) {
        const d = diag[j * w + j];
        const dinv = 1.0 / d;
        if (m > 0) {
            const oc = offdiag[j * m .. (j + 1) * m];
            for (oc) |*v| v.* *= dinv;
        }
        if (j + 1 < w) {
            const dc = diag[j * w + j + 1 .. j * w + w];
            for (dc) |*v| v.* *= dinv;
        }
        diag[j * w + j] = d * d;
    }
}

/// Convert every packed supernode block of a Cholesky factor in place to the
/// LDLᵀ packed convention (shared by supernodal and multifrontal factors).
pub fn convertCholPackedToLdlt(
    ns: usize,
    firstcol: []const Idx,
    lastcol: []const Idx,
    diagptr: []const Idx,
    offptr: []const Idx,
    diag: []Real,
    offdiag: []Real,
) void {
    var j: usize = 1;
    while (j <= ns) : (j += 1) {
        const w: usize = @intCast(lastcol[j] - firstcol[j] + 1);
        if (w == 0) continue;
        const Dd = diag[@intCast(diagptr[j])..@intCast(diagptr[j + 1])];
        const Doff = offdiag[@intCast(offptr[j])..@intCast(offptr[j + 1])];
        convertCholBlockToLdlt(Dd, Doff, Doff.len / w, w);
    }
}

pub fn convertCholFactorToLdlt(f: *SupernodalFactor) void {
    convertCholPackedToLdlt(f.ns, f.firstcol, f.lastcol, f.diagptr, f.offptr, f.diag, f.offdiag);
    f.style = .ldlt;
}

// ---------------------------------------------------------------------------
// Packed triangular solves (`Direct/common/solve.jl::_solve_supernodal!`)
// ---------------------------------------------------------------------------

/// Read-only view of the packed supernodal layout shared by every packed
/// backend (`chol_supernodal`, `chol_rightlooking`, `chol_multifrontal`,
/// `chol_blocked`): the same `firstcol`/`lastcol`/`extrows` geometry and flat
/// column-major `diag`/`offdiag` blocks, sliced by 1-based `diagptr`/`offptr`
/// (dummy slot at index 0), plus the 1-based `p[new] = old` permutation.
pub const PackedView = struct {
    n: u64,
    ns: usize,
    /// `true`: LDLᵀ (unit L, D on the diagonal blocks); `false`: Cholesky.
    ldlt: bool,
    firstcol: []const Idx,
    lastcol: []const Idx,
    extrows: *const supernodal.Packed,
    diag: []const Real,
    offdiag: []const Real,
    diagptr: []const Idx,
    offptr: []const Idx,
    p: []const Idx,

    pub fn width(self: PackedView, j: usize) usize {
        return @intCast(self.lastcol[j] - self.firstcol[j] + 1);
    }

    pub fn dBlock(self: PackedView, j: usize) []const Real {
        return self.diag[@intCast(self.diagptr[j])..@intCast(self.diagptr[j + 1])];
    }

    pub fn oBlock(self: PackedView, j: usize) []const Real {
        return self.offdiag[@intCast(self.offptr[j])..@intCast(self.offptr[j + 1])];
    }
};

/// `dst -= src * alpha` with exactly one rounding per element on both the
/// 4-wide and the scalar-tail path (`@mulAdd`), so a block's result does not
/// depend on `len mod 4`.
inline fn solveAxpySub(noalias dst: []Real, noalias src: []const Real, alpha: Real) void {
    std.debug.assert(dst.len == src.len);
    if (dst.len < 2 * vw) {
        for (dst, src) |*d, s| d.* = @mulAdd(Real, -s, alpha, d.*);
        return;
    }
    const V = @Vector(vw, Real);
    const av: V = @splat(alpha);
    var i: usize = 0;
    while (i + 4 * vw <= dst.len) : (i += 4 * vw) {
        inline for (0..4) |q| {
            const d: V = dst[i + q * vw ..][0..vw].*;
            const s: V = src[i + q * vw ..][0..vw].*;
            dst[i + q * vw ..][0..vw].* = @mulAdd(V, -s, av, d);
        }
    }
    while (i + 2 * vw <= dst.len) : (i += 2 * vw) {
        const dv0: V = dst[i..][0..vw].*;
        const sv0: V = src[i..][0..vw].*;
        dst[i..][0..vw].* = @mulAdd(V, -sv0, av, dv0);
        const dv1: V = dst[i + vw ..][0..vw].*;
        const sv1: V = src[i + vw ..][0..vw].*;
        dst[i + vw ..][0..vw].* = @mulAdd(V, -sv1, av, dv1);
    }
    while (i + vw <= dst.len) : (i += vw) {
        const dv: V = dst[i..][0..vw].*;
        const sv: V = src[i..][0..vw].*;
        dst[i..][0..vw].* = @mulAdd(V, -sv, av, dv);
    }
    while (i < dst.len) : (i += 1) dst[i] = @mulAdd(Real, -src[i], alpha, dst[i]);
}

/// Contiguous dot product with multiple independent FMA accumulators (hides
/// FMA latency) and a scalar tail; the reduction order is fixed, so every
/// run/thread sees the same value.
inline fn solveDot(noalias a: []const Real, noalias b: []const Real) Real {
    std.debug.assert(a.len == b.len);
    if (a.len < 2 * vw) {
        var s: Real = 0;
        for (a, b) |x, y| s = @mulAdd(Real, x, y, s);
        return s;
    }
    const V = @Vector(vw, Real);
    if (a.len < 4 * vw) {
        var acc0: V = @mulAdd(V, a[0..vw].*, b[0..vw].*, @as(V, @splat(0.0)));
        const acc1: V = @mulAdd(V, a[vw .. 2 * vw].*, b[vw .. 2 * vw].*, @as(V, @splat(0.0)));
        var i: usize = 2 * vw;
        if (i + vw <= a.len) {
            acc0 = @mulAdd(V, a[i..][0..vw].*, b[i..][0..vw].*, acc0);
            i += vw;
        }
        const sumv = acc0 + acc1;
        var s: Real = 0;
        inline for (0..vw) |q| s += sumv[q];
        while (i < a.len) : (i += 1) s = @mulAdd(Real, a[i], b[i], s);
        return s;
    }
    if (a.len >= 8 * vw) {
        var acc0: V = @splat(0.0);
        var acc1: V = @splat(0.0);
        var acc2: V = @splat(0.0);
        var acc3: V = @splat(0.0);
        var acc4: V = @splat(0.0);
        var acc5: V = @splat(0.0);
        var acc6: V = @splat(0.0);
        var acc7: V = @splat(0.0);
        var i: usize = 0;
        while (i + 8 * vw <= a.len) : (i += 8 * vw) {
            acc0 = @mulAdd(V, a[i..][0..vw].*, b[i..][0..vw].*, acc0);
            acc1 = @mulAdd(V, a[i + vw ..][0..vw].*, b[i + vw ..][0..vw].*, acc1);
            acc2 = @mulAdd(V, a[i + 2 * vw ..][0..vw].*, b[i + 2 * vw ..][0..vw].*, acc2);
            acc3 = @mulAdd(V, a[i + 3 * vw ..][0..vw].*, b[i + 3 * vw ..][0..vw].*, acc3);
            acc4 = @mulAdd(V, a[i + 4 * vw ..][0..vw].*, b[i + 4 * vw ..][0..vw].*, acc4);
            acc5 = @mulAdd(V, a[i + 5 * vw ..][0..vw].*, b[i + 5 * vw ..][0..vw].*, acc5);
            acc6 = @mulAdd(V, a[i + 6 * vw ..][0..vw].*, b[i + 6 * vw ..][0..vw].*, acc6);
            acc7 = @mulAdd(V, a[i + 7 * vw ..][0..vw].*, b[i + 7 * vw ..][0..vw].*, acc7);
        }
        while (i + 4 * vw <= a.len) : (i += 4 * vw) {
            acc0 = @mulAdd(V, a[i..][0..vw].*, b[i..][0..vw].*, acc0);
            acc1 = @mulAdd(V, a[i + vw ..][0..vw].*, b[i + vw ..][0..vw].*, acc1);
            acc2 = @mulAdd(V, a[i + 2 * vw ..][0..vw].*, b[i + 2 * vw ..][0..vw].*, acc2);
            acc3 = @mulAdd(V, a[i + 3 * vw ..][0..vw].*, b[i + 3 * vw ..][0..vw].*, acc3);
        }
        while (i + vw <= a.len) : (i += vw) {
            acc0 = @mulAdd(V, a[i..][0..vw].*, b[i..][0..vw].*, acc0);
        }
        const sumv = ((acc0 + acc1) + (acc2 + acc3)) + ((acc4 + acc5) + (acc6 + acc7));
        var s: Real = 0;
        inline for (0..vw) |q| s += sumv[q];
        while (i < a.len) : (i += 1) s = @mulAdd(Real, a[i], b[i], s);
        return s;
    }
    var acc0: V = @splat(0.0);
    var acc1: V = @splat(0.0);
    var acc2: V = @splat(0.0);
    var acc3: V = @splat(0.0);
    var i: usize = 0;
    while (i + 4 * vw <= a.len) : (i += 4 * vw) {
        acc0 = @mulAdd(V, a[i..][0..vw].*, b[i..][0..vw].*, acc0);
        acc1 = @mulAdd(V, a[i + vw ..][0..vw].*, b[i + vw ..][0..vw].*, acc1);
        acc2 = @mulAdd(V, a[i + 2 * vw ..][0..vw].*, b[i + 2 * vw ..][0..vw].*, acc2);
        acc3 = @mulAdd(V, a[i + 3 * vw ..][0..vw].*, b[i + 3 * vw ..][0..vw].*, acc3);
    }
    while (i + vw <= a.len) : (i += vw) {
        acc0 = @mulAdd(V, a[i..][0..vw].*, b[i..][0..vw].*, acc0);
    }
    const sumv = (acc0 + acc1) + (acc2 + acc3);
    var s: Real = 0;
    inline for (0..vw) |q| s += sumv[q];
    while (i < a.len) : (i += 1) s = @mulAdd(Real, a[i], b[i], s);
    return s;
}

/// `true` when the sorted external rows of a supernode form a contiguous run.
inline fn contiguousRows(E: []const Idx) bool {
    return E.len != 0 and @as(usize, @intCast(E[E.len - 1] - E[0])) + 1 == E.len;
}

/// Structural/singularity validation of a packed view.
///
/// This runs on every solve, so it deliberately stays O(n + ns): check the
/// view geometry and bounds, permutation bounds, and every diagonal pivot.
/// The packed off-diagonal block values and external-row lists are produced
/// only by the internal factorization kernels and their opaque handles are not
/// caller-constructible through the C ABI, so re-scanning all O(nnz) entries
/// here only duplicated work and allocated `seen` on every solve.
pub fn checkPackedView(v: PackedView) chol.SolveError!void {
    if (v.n == 0) return error.EmptyRhs;
    if (v.ns == 0) return error.BadFactor;
    const n: usize = @intCast(v.n);
    if (v.ns > n) return error.BadFactor;
    if (v.firstcol.len < v.ns + 1 or v.lastcol.len < v.ns + 1) return error.BadFactor;
    if (v.firstcol[1] != 1) return error.BadFactor;
    if (v.lastcol[v.ns] < 0 or @as(usize, @intCast(v.lastcol[v.ns])) != n) return error.BadFactor;
    if (v.p.len < n + 1) return error.BadFactor;
    if (v.diagptr.len < v.ns + 2 or v.offptr.len < v.ns + 2) return error.BadFactor;
    if (v.extrows.ptr.len < v.ns + 2) return error.BadFactor;
    if (v.diagptr[1] < 1 or v.offptr[1] < 1) return error.BadFactor;
    if (v.extrows.ptr[1] < 0) return error.BadFactor;
    const ni: Idx = @intCast(n);
    var pk: usize = 1;
    while (pk <= n) : (pk += 1) {
        const pv = v.p[pk];
        if (pv < 1 or pv > ni) return error.BadFactor;
    }
    var j: usize = 1;
    while (j <= v.ns) : (j += 1) {
        const fc = v.firstcol[j];
        const lc = v.lastcol[j];
        if (fc < 0 or lc < 0) return error.BadFactor;
        if (j > 1 and fc != v.lastcol[j - 1] + 1) return error.BadFactor;
        if (lc < fc) return error.BadFactor;
        if (lc > ni) return error.BadFactor;
        if (v.diagptr[j] < 0 or v.diagptr[j + 1] < 0 or
            v.offptr[j] < 0 or v.offptr[j + 1] < 0 or
            v.extrows.ptr[j] < 0 or v.extrows.ptr[j + 1] < 0) return error.BadFactor;
        const w: usize = @intCast(lc - fc + 1);
        const d0: usize = @intCast(v.diagptr[j]);
        const d1: usize = @intCast(v.diagptr[j + 1]);
        const o0: usize = @intCast(v.offptr[j]);
        const o1: usize = @intCast(v.offptr[j + 1]);
        const e0: usize = @intCast(v.extrows.ptr[j]);
        const e1: usize = @intCast(v.extrows.ptr[j + 1]);
        if (d1 < d0 or o1 < o0 or e1 < e0) return error.BadFactor;
        if (d1 > v.diag.len or o1 > v.offdiag.len or e1 > v.extrows.data.len) return error.BadFactor;
        const m = e1 - e0;
        if (d1 - d0 != w * w) return error.BadFactor;
        if (o1 - o0 != m * w) return error.BadFactor;
        const Dd = v.diag[d0..d1];
        var k: usize = 1;
        while (k <= w) : (k += 1) {
            const d = at(Dd, w, k, k);
            if (!std.math.isFinite(d)) return error.SingularFactor;
            if (v.ldlt) {
                if (d == 0) return error.SingularFactor;
            } else if (!(d > 0)) return error.SingularFactor;
        }
    }
    if (v.diagptr[v.ns + 1] < 0 or v.offptr[v.ns + 1] < 0 or
        v.extrows.ptr[v.ns + 1] < 0) return error.BadFactor;
    const last_d: usize = @intCast(v.diagptr[v.ns + 1]);
    const last_o: usize = @intCast(v.offptr[v.ns + 1]);
    const last_e: usize = @intCast(v.extrows.ptr[v.ns + 1]);
    if (v.diag.len < last_d or v.offdiag.len < last_o or v.extrows.data.len < last_e)
        return error.BadFactor;
}

const solveOffdiagBatchMax: usize = 1024;

/// Apply all `w` off-diagonal column updates to the sorted external rows `E`
/// at once: gather `work[E]` into a contiguous temporary, stream the `w`
/// contiguous off-diagonal columns through the vectorized axpy kernel, then
/// scatter back once. Used when a wide block's row list is non-contiguous and
/// large enough that the scalar scatter loop would dominate.
noinline fn forwardOffdiagBatched(
    noalias work: []Real,
    E: []const Idx,
    noalias Doff: []const Real,
    f: usize,
    w: usize,
    m: usize,
) void {
    var tmp: [solveOffdiagBatchMax]Real = undefined;
    const buf = tmp[0..m];
    var t: usize = 0;
    while (t + 4 <= m) : (t += 4) {
        buf[t] = work[@intCast(E[t] - 1)];
        buf[t + 1] = work[@intCast(E[t + 1] - 1)];
        buf[t + 2] = work[@intCast(E[t + 2] - 1)];
        buf[t + 3] = work[@intCast(E[t + 3] - 1)];
    }
    while (t < m) : (t += 1) buf[t] = work[@intCast(E[t] - 1)];
    var kk: usize = 0;
    while (kk < w) : (kk += 1) {
        solveAxpySub(buf, Doff[kk * m .. kk * m + m], work[f - 1 + kk]);
    }
    t = 0;
    while (t + 4 <= m) : (t += 4) {
        work[@intCast(E[t] - 1)] = buf[t];
        work[@intCast(E[t + 1] - 1)] = buf[t + 1];
        work[@intCast(E[t + 2] - 1)] = buf[t + 2];
        work[@intCast(E[t + 3] - 1)] = buf[t + 3];
    }
    while (t < m) : (t += 1) work[@intCast(E[t] - 1)] = buf[t];
}

/// Gather the sorted external rows once and run one contiguous vector dot per
/// column of the off-diagonal block (gather form of the backward off-diag
/// update).
noinline fn backwardOffdiagBatched(
    noalias work: []Real,
    E: []const Idx,
    noalias Doff: []const Real,
    f: usize,
    w: usize,
    m: usize,
) void {
    var tmp: [solveOffdiagBatchMax]Real = undefined;
    const buf = tmp[0..m];
    var t: usize = 0;
    while (t + 4 <= m) : (t += 4) {
        buf[t] = work[@intCast(E[t] - 1)];
        buf[t + 1] = work[@intCast(E[t + 1] - 1)];
        buf[t + 2] = work[@intCast(E[t + 2] - 1)];
        buf[t + 3] = work[@intCast(E[t + 3] - 1)];
    }
    while (t < m) : (t += 1) buf[t] = work[@intCast(E[t] - 1)];
    var kk: usize = 0;
    while (kk < w) : (kk += 1) {
        work[f - 1 + kk] -= solveDot(Doff[kk * m .. kk * m + m], buf);
    }
}

/// the Julia `_fwd_supernodal!`: dense lower-triangular forward solve inside each
/// supernode's diagonal block (scatter), then the off-diagonal block scatter
/// onto the ancestor rows. Supernode index order is a topological order.
noinline fn forwardPackedImpl(
    comptime ldlt: bool,
    v: PackedView,
    noalias work: []Real,
) void {
    var j: usize = 1;
    while (j <= v.ns) : (j += 1) {
        const f: usize = @intCast(v.firstcol[j]);
        const w = v.width(j);
        if (w == 1) {
            const xk = if (comptime ldlt)
                work[f - 1]
            else blk: {
                const Dd1 = v.dBlock(j);
                work[f - 1] /= Dd1[0];
                break :blk work[f - 1];
            };
            const E1 = v.extrows.row(j);
            const m1 = E1.len;
            if (m1 == 0) continue;
            const Doff1 = v.oBlock(j);
            if (contiguousRows(E1)) {
                const r0: usize = @intCast(E1[0] - 1);
                solveAxpySub(work[r0 .. r0 + m1], Doff1[0..m1], xk);
            } else {
                var t: usize = 0;
                while (t + 4 <= m1) : (t += 4) {
                    const r0: usize = @intCast(E1[t] - 1);
                    const r1: usize = @intCast(E1[t + 1] - 1);
                    const r2: usize = @intCast(E1[t + 2] - 1);
                    const r3: usize = @intCast(E1[t + 3] - 1);
                    work[r0] = @mulAdd(Real, -Doff1[t], xk, work[r0]);
                    work[r1] = @mulAdd(Real, -Doff1[t + 1], xk, work[r1]);
                    work[r2] = @mulAdd(Real, -Doff1[t + 2], xk, work[r2]);
                    work[r3] = @mulAdd(Real, -Doff1[t + 3], xk, work[r3]);
                }
                while (t < m1) : (t += 1) {
                    const rr: usize = @intCast(E1[t] - 1);
                    work[rr] = @mulAdd(Real, -Doff1[t], xk, work[rr]);
                }
            }
            continue;
        }
        if (w == 3) {
            const Dd3 = v.dBlock(j);
            const x0 = if (comptime ldlt) work[f - 1] else blk: {
                work[f - 1] /= Dd3[0];
                break :blk work[f - 1];
            };
            var x1 = @mulAdd(Real, -Dd3[1], x0, work[f]);
            var x2 = @mulAdd(Real, -Dd3[2], x0, work[f + 1]);
            if (comptime !ldlt) {
                x1 /= Dd3[4];
                x2 = @mulAdd(Real, -Dd3[5], x1, x2);
                x2 /= Dd3[8];
            } else {
                x2 = @mulAdd(Real, -Dd3[5], x1, x2);
            }
            work[f - 1] = x0;
            work[f] = x1;
            work[f + 1] = x2;
            const E3 = v.extrows.row(j);
            const m3 = E3.len;
            if (m3 == 0) continue;
            const Doff3 = v.oBlock(j);
            if (contiguousRows(E3)) {
                const r0: usize = @intCast(E3[0] - 1);
                solveAxpySub(work[r0 .. r0 + m3], Doff3[0..m3], x0);
                solveAxpySub(work[r0 .. r0 + m3], Doff3[m3 .. 2 * m3], x1);
                solveAxpySub(work[r0 .. r0 + m3], Doff3[2 * m3 .. 3 * m3], x2);
            } else if (m3 >= 8) {
                forwardOffdiagBatched(work, E3, Doff3, f, 3, m3);
            } else {
                var kk: usize = 0;
                while (kk < 3) : (kk += 1) {
                    const xk = work[f - 1 + kk];
                    const base = kk * m3;
                    var t: usize = 0;
                    while (t < m3) : (t += 1) {
                        const r: usize = @intCast(E3[t] - 1);
                        work[r] = @mulAdd(Real, -Doff3[base + t], xk, work[r]);
                    }
                }
            }
            continue;
        }
        const Dd = v.dBlock(j);
        var k: usize = 1;
        while (k <= w) : (k += 1) {
            if (comptime !ldlt) work[f + k - 2] /= at(Dd, w, k, k);
            const xk = work[f + k - 2];
            // Ld[k+1..w, k] · xk onto work[k+1..w] of the block.
            solveAxpySub(
                work[f + k - 1 .. f + w - 1],
                Dd[(k - 1) * w + k .. (k - 1) * w + w],
                xk,
            );
        }
        const E = v.extrows.row(j);
        const m = E.len;
        if (m == 0) continue;
        const Doff = v.oBlock(j);
        if (contiguousRows(E)) {
            // Contiguous ancestor rows: one axpy per column.
            const r0: usize = @intCast(E[0] - 1);
            var kk: usize = 1;
            while (kk <= w) : (kk += 1) {
                solveAxpySub(
                    work[r0 .. r0 + m],
                    Doff[(kk - 1) * m .. kk * m],
                    work[f + kk - 2],
                );
            }
        } else if (w >= 3 and m >= 8 and m <= solveOffdiagBatchMax) {
            forwardOffdiagBatched(work, E, Doff, f, w, m);
        } else {
            var kk: usize = 1;
            while (kk <= w) : (kk += 1) {
                const xk = work[f + kk - 2];
                const base = (kk - 1) * m;
                var t: usize = 0;
                while (t + 4 <= m) : (t += 4) {
                    const r0: usize = @intCast(E[t] - 1);
                    const r1: usize = @intCast(E[t + 1] - 1);
                    const r2: usize = @intCast(E[t + 2] - 1);
                    const r3: usize = @intCast(E[t + 3] - 1);
                    work[r0] = @mulAdd(Real, -Doff[base + t], xk, work[r0]);
                    work[r1] = @mulAdd(Real, -Doff[base + t + 1], xk, work[r1]);
                    work[r2] = @mulAdd(Real, -Doff[base + t + 2], xk, work[r2]);
                    work[r3] = @mulAdd(Real, -Doff[base + t + 3], xk, work[r3]);
                }
                while (t < m) : (t += 1) {
                    const r: usize = @intCast(E[t] - 1);
                    work[r] = @mulAdd(Real, -Doff[base + t], xk, work[r]);
                }
            }
        }
    }
}

fn forwardPacked(v: PackedView, noalias work: []Real) void {
    if (v.ldlt) {
        forwardPackedImpl(true, v, work);
    } else {
        forwardPackedImpl(false, v, work);
    }
}

/// the Julia `_bwd_supernode!`: off-diagonal gather from the ancestor rows, then the
/// dense upper-triangular back solve inside the diagonal block. For LDLᵀ the
/// `D⁻¹` scaling is fused into the block back solve / off-diagonal multiply.
noinline fn backwardPackedImpl(
    comptime ldlt: bool,
    v: PackedView,
    noalias work: []Real,
) void {
    var jr: usize = v.ns;
    while (jr >= 1) : (jr -= 1) {
        const f: usize = @intCast(v.firstcol[jr]);
        const w = v.width(jr);
        if (w == 1) {
            const Dd1 = v.dBlock(jr);
            const E1 = v.extrows.row(jr);
            const m1 = E1.len;
            var s1: Real = 0;
            if (m1 != 0) {
                const Doff1 = v.oBlock(jr);
                if (contiguousRows(E1)) {
                    const r0: usize = @intCast(E1[0] - 1);
                    s1 = solveDot(Doff1[0..m1], work[r0 .. r0 + m1]);
                } else {
                    var s0: Real = 0;
                    var s1b: Real = 0;
                    var s2: Real = 0;
                    var s3: Real = 0;
                    var t: usize = 0;
                    while (t + 4 <= m1) : (t += 4) {
                        s0 = @mulAdd(Real, Doff1[t], work[@intCast(E1[t] - 1)], s0);
                        s1b = @mulAdd(Real, Doff1[t + 1], work[@intCast(E1[t + 1] - 1)], s1b);
                        s2 = @mulAdd(Real, Doff1[t + 2], work[@intCast(E1[t + 2] - 1)], s2);
                        s3 = @mulAdd(Real, Doff1[t + 3], work[@intCast(E1[t + 3] - 1)], s3);
                    }
                    while (t < m1) : (t += 1) {
                        s0 = @mulAdd(Real, Doff1[t], work[@intCast(E1[t] - 1)], s0);
                    }
                    s1 = (s0 + s1b) + (s2 + s3);
                }
            }
            const cur = work[f - 1];
            if (comptime ldlt) {
                work[f - 1] = cur / Dd1[0] - s1;
            } else {
                work[f - 1] = (cur - s1) / Dd1[0];
            }
            continue;
        }
        if (w == 3) {
            const Dd3 = v.dBlock(jr);
            const E3 = v.extrows.row(jr);
            const m3 = E3.len;
            if (comptime ldlt) {
                const z0 = work[f - 1] / Dd3[0];
                const z1 = work[f] / Dd3[4];
                const z2 = work[f + 1] / Dd3[8];
                if (m3 != 0) {
                    const Doff3 = v.oBlock(jr);
                    if (contiguousRows(E3)) {
                        const r0: usize = @intCast(E3[0] - 1);
                        const buf = work[r0 .. r0 + m3];
                        const cur0 = z0 - solveDot(Doff3[0..m3], buf);
                        const cur1 = z1 - solveDot(Doff3[m3 .. 2 * m3], buf);
                        const cur2 = z2 - solveDot(Doff3[2 * m3 .. 3 * m3], buf);
                        const x2 = cur2;
                        const x1 = @mulAdd(Real, -Dd3[5], x2, cur1);
                        const x0 = @mulAdd(Real, -Dd3[2], x2, @mulAdd(Real, -Dd3[1], x1, cur0));
                        work[f - 1] = x0;
                        work[f] = x1;
                        work[f + 1] = x2;
                    } else if (m3 >= 8) {
                        work[f - 1] = z0;
                        work[f] = z1;
                        work[f + 1] = z2;
                        backwardOffdiagBatched(work, E3, Doff3, f, 3, m3);
                        const cur0 = work[f - 1];
                        const cur1 = work[f];
                        const x2 = work[f + 1];
                        const x1 = @mulAdd(Real, -Dd3[5], x2, cur1);
                        const x0 = @mulAdd(Real, -Dd3[2], x2, @mulAdd(Real, -Dd3[1], x1, cur0));
                        work[f - 1] = x0;
                        work[f] = x1;
                    } else {
                        var s0: Real = 0;
                        var s1: Real = 0;
                        var s2: Real = 0;
                        var t: usize = 0;
                        while (t < m3) : (t += 1) {
                            const wv = work[@intCast(E3[t] - 1)];
                            s0 = @mulAdd(Real, Doff3[t], wv, s0);
                            s1 = @mulAdd(Real, Doff3[m3 + t], wv, s1);
                            s2 = @mulAdd(Real, Doff3[2 * m3 + t], wv, s2);
                        }
                        const cur0 = z0 - s0;
                        const cur1 = z1 - s1;
                        const cur2 = z2 - s2;
                        const x2 = cur2;
                        const x1 = @mulAdd(Real, -Dd3[5], x2, cur1);
                        const x0 = @mulAdd(Real, -Dd3[2], x2, @mulAdd(Real, -Dd3[1], x1, cur0));
                        work[f - 1] = x0;
                        work[f] = x1;
                        work[f + 1] = x2;
                    }
                } else {
                    const x2 = z2;
                    const x1 = @mulAdd(Real, -Dd3[5], x2, z1);
                    const x0 = @mulAdd(Real, -Dd3[2], x2, @mulAdd(Real, -Dd3[1], x1, z0));
                    work[f - 1] = x0;
                    work[f] = x1;
                    work[f + 1] = x2;
                }
            } else {
                if (m3 != 0) {
                    const Doff3 = v.oBlock(jr);
                    if (contiguousRows(E3)) {
                        const r0: usize = @intCast(E3[0] - 1);
                        const buf = work[r0 .. r0 + m3];
                        work[f - 1] -= solveDot(Doff3[0..m3], buf);
                        work[f] -= solveDot(Doff3[m3 .. 2 * m3], buf);
                        work[f + 1] -= solveDot(Doff3[2 * m3 .. 3 * m3], buf);
                    } else if (m3 >= 8) {
                        backwardOffdiagBatched(work, E3, Doff3, f, 3, m3);
                    } else {
                        var kk: usize = 0;
                        while (kk < 3) : (kk += 1) {
                            var s0: Real = 0;
                            const base = kk * m3;
                            var t: usize = 0;
                            while (t < m3) : (t += 1) {
                                s0 = @mulAdd(Real, Doff3[base + t], work[@intCast(E3[t] - 1)], s0);
                            }
                            work[f - 1 + kk] -= s0;
                        }
                    }
                }
                const cur0 = work[f - 1];
                const cur1 = work[f];
                const cur2 = work[f + 1];
                const x2 = cur2 / Dd3[8];
                const x1 = (cur1 - Dd3[5] * x2) / Dd3[4];
                const x0 = (cur0 - (Dd3[1] * x1 + Dd3[2] * x2)) / Dd3[0];
                work[f - 1] = x0;
                work[f] = x1;
                work[f + 1] = x2;
            }
            continue;
        }
        const Dd = v.dBlock(jr);
        if (comptime ldlt) {
            var k: usize = 1;
            if (w >= 2 * vw) {
                const V = @Vector(vw, Real);
                while (k + vw <= w) : (k += vw) {
                    var diagv: [vw]Real = undefined;
                    inline for (0..vw) |q| diagv[q] = at(Dd, w, k + q, k + q);
                    const wv: V = work[f + k - 2 ..][0..vw].*;
                    const dv: V = diagv;
                    work[f + k - 2 ..][0..vw].* = wv / dv;
                }
            }
            while (k <= w) : (k += 1) {
                work[f + k - 2] /= at(Dd, w, k, k);
            }
        }
        const E = v.extrows.row(jr);
        const m = E.len;
        if (m != 0) {
            const Doff = v.oBlock(jr);
            if (contiguousRows(E)) {
                const r0: usize = @intCast(E[0] - 1);
                var kk: usize = 1;
                while (kk <= w) : (kk += 1) {
                    const s = solveDot(
                        Doff[(kk - 1) * m .. kk * m],
                        work[r0 .. r0 + m],
                    );
                    work[f + kk - 2] -= s;
                }
            } else if (w >= 2 and m >= 8 and m <= solveOffdiagBatchMax) {
                backwardOffdiagBatched(work, E, Doff, f, w, m);
            } else {
                var kk: usize = 1;
                while (kk <= w) : (kk += 1) {
                    var s0: Real = 0;
                    var s1: Real = 0;
                    var s2: Real = 0;
                    var s3: Real = 0;
                    const base = (kk - 1) * m;
                    var t: usize = 0;
                    while (t + 4 <= m) : (t += 4) {
                        s0 = @mulAdd(Real, Doff[base + t], work[@intCast(E[t] - 1)], s0);
                        s1 = @mulAdd(Real, Doff[base + t + 1], work[@intCast(E[t + 1] - 1)], s1);
                        s2 = @mulAdd(Real, Doff[base + t + 2], work[@intCast(E[t + 2] - 1)], s2);
                        s3 = @mulAdd(Real, Doff[base + t + 3], work[@intCast(E[t + 3] - 1)], s3);
                    }
                    while (t < m) : (t += 1) {
                        s0 = @mulAdd(Real, Doff[base + t], work[@intCast(E[t] - 1)], s0);
                    }
                    work[f + kk - 2] -= (s0 + s1) + (s2 + s3);
                }
            }
        }
        var k: usize = w;
        while (k >= 1) : (k -= 1) {
            var s: Real = 0;
            if (k < w) s = solveDot(
                Dd[(k - 1) * w + k .. (k - 1) * w + w],
                work[f + k - 1 .. f + w - 1],
            );
            const cur = work[f + k - 2];
            work[f + k - 2] = if (comptime ldlt)
                cur - s
            else
                (cur - s) / at(Dd, w, k, k);
        }
    }
}

fn backwardPacked(v: PackedView, noalias work: []Real) void {
    if (v.ldlt) {
        backwardPackedImpl(true, v, work);
    } else {
        backwardPackedImpl(false, v, work);
    }
}

/// Unchecked kernel: `work` must be length `n`, `b`/`x` valid and the view
/// validated (see `checkPackedView`). No allocation.
fn solvePackedCore(v: PackedView, b: []const Real, x: []Real, noalias work: []Real) void {
    const n: usize = @intCast(v.n);
    const p = v.p;
    // Gather the RHS into the permuted ordering (Julia: `bp = b[F.p]`).
    var k: usize = 1;
    while (k + 3 <= n) : (k += 4) {
        work[k - 1] = b[@intCast(p[k] - 1)];
        work[k] = b[@intCast(p[k + 1] - 1)];
        work[k + 1] = b[@intCast(p[k + 2] - 1)];
        work[k + 2] = b[@intCast(p[k + 3] - 1)];
    }
    while (k <= n) : (k += 1) work[k - 1] = b[@intCast(p[k] - 1)];
    forwardPacked(v, work);
    backwardPacked(v, work);
    // Scatter back to the original ordering (Julia: `b .= bp[F.ip]`).
    k = 1;
    while (k + 3 <= n) : (k += 4) {
        x[@intCast(p[k] - 1)] = work[k - 1];
        x[@intCast(p[k + 1] - 1)] = work[k];
        x[@intCast(p[k + 2] - 1)] = work[k + 1];
        x[@intCast(p[k + 3] - 1)] = work[k + 2];
    }
    while (k <= n) : (k += 1) x[@intCast(p[k] - 1)] = work[k - 1];
}

/// In-place single-RHS packed solve `x = A \ b`; `work` is caller scratch of
/// length `n`, `b`/`x` may alias. Validates dimensions, RHS and pivots.
pub fn solvePackedInto(
    v: PackedView,
    b: []const Real,
    x: []Real,
    work: []Real,
) !void {
    const n: usize = @intCast(v.n);
    if (b.len != n or x.len != n) return error.DimensionMismatch;
    if (work.len < n) return error.BadWorkspace;
    try checkPackedView(v);
    try chol.checkRhs(b);
    solvePackedCore(v, b, x, work[0..n]);
}

/// In-place multi-RHS packed solve for a column-major `n × ncols` batch;
/// `work` is caller scratch of length `n`, columns may alias.
pub fn solvePackedManyInto(
    v: PackedView,
    b: []const Real,
    ncols: usize,
    x: []Real,
    work: []Real,
) !void {
    if (ncols == 0) return error.EmptyRhs;
    const n: usize = @intCast(v.n);
    if (b.len != n * ncols or x.len != n * ncols) return error.DimensionMismatch;
    if (work.len < n) return error.BadWorkspace;
    try checkPackedView(v);
    var c: usize = 0;
    while (c < ncols) : (c += 1) {
        const bc = b[c * n .. (c + 1) * n];
        try chol.checkRhs(bc);
        solvePackedCore(v, bc, x[c * n .. (c + 1) * n], work[0..n]);
    }
}

/// `solvePackedInto` after the caller has already validated `v` (the factor
/// is immutable, so C-ABI handles cache a successful pivot/geometry check).
/// Dimensions, workspace and RHS validation are still performed every call.
pub fn solvePackedIntoValidated(
    v: PackedView,
    b: []const Real,
    x: []Real,
    work: []Real,
) !void {
    const n: usize = @intCast(v.n);
    if (b.len != n or x.len != n) return error.DimensionMismatch;
    if (work.len < n) return error.BadWorkspace;
    try chol.checkRhs(b);
    solvePackedCore(v, b, x, work[0..n]);
}

/// `solvePackedManyInto` after the caller has already validated `v`.
pub fn solvePackedManyIntoValidated(
    v: PackedView,
    b: []const Real,
    ncols: usize,
    x: []Real,
    work: []Real,
) !void {
    if (ncols == 0) return error.EmptyRhs;
    const n: usize = @intCast(v.n);
    if (b.len != n * ncols or x.len != n * ncols) return error.DimensionMismatch;
    if (work.len < n) return error.BadWorkspace;
    var c: usize = 0;
    while (c < ncols) : (c += 1) {
        const bc = b[c * n .. (c + 1) * n];
        try chol.checkRhs(bc);
        solvePackedCore(v, bc, x[c * n .. (c + 1) * n], work[0..n]);
    }
}

const SolveWorker = struct {
    v: PackedView,
    b: [*]const Real,
    x: [*]Real,
    n: usize,
    start: usize,
    end: usize,
    work: []Real,

    fn run(self: *SolveWorker) void {
        var c = self.start;
        while (c < self.end) : (c += 1) {
            solvePackedCore(
                self.v,
                self.b[c * self.n ..][0..self.n],
                self.x[c * self.n ..][0..self.n],
                self.work,
            );
        }
    }
};

/// Multi-RHS packed solve with worker threads over disjoint RHS columns.
/// `work` must have length `n * min(threads, ncols)`; each worker gets its own
/// contiguous `n`-slice and its columns are arithmetic-identical to the serial
/// loop, so results are bitwise independent of `threads`. `threads <= 1` (or a
/// single column) is the serial path.
pub fn solvePackedManyIntoThreads(
    v: PackedView,
    b: []const Real,
    ncols: usize,
    x: []Real,
    work: []Real,
    threads: usize,
) !void {
    if (ncols == 0) return error.EmptyRhs;
    const n: usize = @intCast(v.n);
    if (b.len != n * ncols or x.len != n * ncols) return error.DimensionMismatch;
    if (comptime builtin.single_threaded) {
        return solvePackedManyInto(v, b, ncols, x, work);
    } else {
        if (threads <= 1 or ncols == 1) return solvePackedManyInto(v, b, ncols, x, work);
        const nthreads = @min(threads, ncols);
        if (work.len < n * nthreads) return error.BadWorkspace;
        try checkPackedView(v);
        var c: usize = 0;
        while (c < ncols) : (c += 1) try chol.checkRhs(b[c * n .. (c + 1) * n]);

        const per = ncols / nthreads;
        const extra = ncols % nthreads;
        const slots = try @import("alloc.zig").page.alloc(SolveWorker, nthreads);
        defer @import("alloc.zig").page.free(slots);
        const handles = try @import("alloc.zig").page.alloc(std.Thread, nthreads);
        defer @import("alloc.zig").page.free(handles);

        var start: usize = 0;
        var spawned: usize = 0;
        errdefer for (handles[0..spawned]) |h| h.join();
        for (slots, 0..) |*slot, t| {
            const len = per + @intFromBool(t < extra);
            slot.* = .{
                .v = v,
                .b = b.ptr,
                .x = x.ptr,
                .n = n,
                .start = start,
                .end = start + len,
                .work = work[t * n .. (t + 1) * n],
            };
            start += len;
            handles[t] = try std.Thread.spawn(.{}, SolveWorker.run, .{slot});
            spawned += 1;
        }
        for (handles[0..spawned]) |h| h.join();
    }
}

/// Allocating single-RHS convenience wrapper; the caller owns the result.
pub fn solvePacked(v: PackedView, allocator: std.mem.Allocator, b: []const Real) ![]Real {
    const n: usize = @intCast(v.n);
    if (b.len != n) return error.DimensionMismatch;
    const x = try allocator.alloc(Real, n);
    errdefer allocator.free(x);
    const work = try allocator.alloc(Real, n);
    defer allocator.free(work);
    try solvePackedInto(v, b, x, work);
    return x;
}

/// Allocating multi-RHS convenience wrapper; returns a column-major
/// `n × ncols` matrix the caller owns.
pub fn solvePackedMany(
    v: PackedView,
    allocator: std.mem.Allocator,
    b: []const Real,
    ncols: usize,
) ![]Real {
    if (ncols == 0) return error.EmptyRhs;
    const n: usize = @intCast(v.n);
    if (b.len != n * ncols) return error.DimensionMismatch;
    const x = try allocator.alloc(Real, n * ncols);
    errdefer allocator.free(x);
    const work = try allocator.alloc(Real, n);
    defer allocator.free(work);
    try solvePackedManyInto(v, b, ncols, x, work);
    return x;
}

/// The packed view of a left-looking supernodal factor.
pub fn packedView(f: *const SupernodalFactor) PackedView {
    return .{
        .n = f.n,
        .ns = f.ns,
        .ldlt = f.style == .ldlt,
        .firstcol = f.firstcol,
        .lastcol = f.lastcol,
        .extrows = &f.extrows,
        .diag = f.diag,
        .offdiag = f.offdiag,
        .diagptr = f.diagptr,
        .offptr = f.offptr,
        .p = f.p,
    };
}

/// In-place single-RHS solve for a supernodal factor.
pub fn solveInto(
    f: *const SupernodalFactor,
    b: []const Real,
    x: []Real,
    work: []Real,
) !void {
    return solvePackedInto(packedView(f), b, x, work);
}

/// In-place multi-RHS solve for a supernodal factor.
pub fn solveManyInto(
    f: *const SupernodalFactor,
    b: []const Real,
    ncols: usize,
    x: []Real,
    work: []Real,
) !void {
    return solvePackedManyInto(packedView(f), b, ncols, x, work);
}

/// Allocating single-RHS solve for a supernodal factor.
pub fn solve(
    f: *const SupernodalFactor,
    allocator: std.mem.Allocator,
    b: []const Real,
) ![]Real {
    return solvePacked(packedView(f), allocator, b);
}

/// Allocating multi-RHS solve for a supernodal factor.
pub fn solveMany(
    f: *const SupernodalFactor,
    allocator: std.mem.Allocator,
    b: []const Real,
    ncols: usize,
) ![]Real {
    return solvePackedMany(packedView(f), allocator, b, ncols);
}

// ---------------------------------------------------------------------------
// Block dump
// ---------------------------------------------------------------------------

fn writeShifted(io: std.Io, allocator: std.mem.Allocator, dir: std.Io.Dir, path: []const u8, src: []const Idx) !void {
    const tmp = try allocator.alloc(Idx, src.len);
    defer allocator.free(tmp);
    for (src, 0..) |v, i| tmp[i] = v - 1;
    try io_helpers.writeInts(Idx, io, dir, path, tmp);
}

/// Write the packed supernodal blocks to `<prefix>.diag.<rsuf>`,
/// `<prefix>.offdiag.<rsuf>`, `<prefix>.diagptr.<isuf>`,
/// `<prefix>.offptr.<isuf>`, `<prefix>.firstcol.<isuf>`,
/// `<prefix>.lastcol.<isuf>`, `<prefix>.extrows.ptr.<isuf>`,
/// `<prefix>.extrows.data.<isuf>`, `<prefix>.perm.<isuf>`, plus
/// `<prefix>.d.<rsuf>` for LDLᵀ (`isuf`/`rsuf` = configured index/real width
/// suffixes, so the default build keeps the historical `.u64`/`.f64` names).
/// All indices/offsets are 0-based; `diag`/`offdiag`/`d` are raw little-endian
/// arrays.
pub fn dumpSupernodal(
    f: *const SupernodalFactor,
    io: std.Io,
    allocator: std.mem.Allocator,
    prefix: []const u8,
) !void {
    const n = try toUsize(f.n);
    const ns = f.ns;
    const isuf = types.index_suffix;
    const rsuf = types.real_suffix;
    var pb: [1024]u8 = undefined;
    const cwd = std.Io.Dir.cwd();
    if (std.fs.path.dirname(prefix)) |dir| {
        if (dir.len > 0) try cwd.createDirPath(io, dir);
    }

    try io_helpers.writeReals(Real, io, cwd, try std.fmt.bufPrint(&pb, "{s}.diag.{s}", .{ prefix, rsuf }), f.diag[1..]);
    try io_helpers.writeReals(Real, io, cwd, try std.fmt.bufPrint(&pb, "{s}.offdiag.{s}", .{ prefix, rsuf }), f.offdiag[1..]);
    try writeShifted(io, allocator, cwd, try std.fmt.bufPrint(&pb, "{s}.diagptr.{s}", .{ prefix, isuf }), f.diagptr[1 .. ns + 2]);
    try writeShifted(io, allocator, cwd, try std.fmt.bufPrint(&pb, "{s}.offptr.{s}", .{ prefix, isuf }), f.offptr[1 .. ns + 2]);
    try writeShifted(io, allocator, cwd, try std.fmt.bufPrint(&pb, "{s}.firstcol.{s}", .{ prefix, isuf }), f.firstcol[1 .. ns + 1]);
    try writeShifted(io, allocator, cwd, try std.fmt.bufPrint(&pb, "{s}.lastcol.{s}", .{ prefix, isuf }), f.lastcol[1 .. ns + 1]);
    try writeShifted(io, allocator, cwd, try std.fmt.bufPrint(&pb, "{s}.extrows.ptr.{s}", .{ prefix, isuf }), f.extrows.ptr[1 .. ns + 2]);
    try writeShifted(io, allocator, cwd, try std.fmt.bufPrint(&pb, "{s}.extrows.data.{s}", .{ prefix, isuf }), f.extrows.data[1..]);
    try writeShifted(io, allocator, cwd, try std.fmt.bufPrint(&pb, "{s}.perm.{s}", .{ prefix, isuf }), f.p[1 .. n + 1]);

    if (f.style == .ldlt) {
        const d = try allocator.alloc(Real, n);
        defer allocator.free(d);
        diagonalEntries(f, d);
        try io_helpers.writeReals(Real, io, cwd, try std.fmt.bufPrint(&pb, "{s}.d.{s}", .{ prefix, rsuf }), d);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;
const chol = @import("chol.zig");

/// Value-comparison bound for tests: an f64 build uses the exact bound, an f32
/// build widens it to a safe floor for single-precision round-off.
fn approxTol(comptime x: f64) Real {
    if (comptime types.is_real32) return @floatCast(@max(x * 1e5, 1e-4));
    return @floatCast(x);
}

fn factorizeBuilt(
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    comptime style: Style,
    smin: u64,
    threads: usize,
    min_level_elems: usize,
    min_parallel_elems: usize,
    check: bool,
    stats: ?*SuperStats,
    pivot: ?*u64,
) !SupernodalFactor {
    var ex = try symbolic.symbolicEx(allocator, mat, .{ .supernode_min = smin });
    defer ex.deinit(allocator);
    const nfund = ex.super.nfund;
    var setup = try supernodal.contributingSetup(
        allocator,
        &ex.sym,
        nfund,
        ex.super.fund_first[0 .. nfund + 1],
        ex.super.fund_last[0 .. nfund + 1],
        ex.super.fund_col2super,
    );
    defer setup.deinit(allocator);
    return factorizeSupernodal(allocator, mat, &setup, null, style, .{
        .check = check,
        .threads = threads,
        .min_level_elems = min_level_elems,
        .min_parallel_elems = min_parallel_elems,
        .pivot_out = pivot,
        .stats = stats,
    });
}

fn denseFromFactor(allocator: std.mem.Allocator, n: usize, f: *const chol.AnyFactor) ![]Real {
    const L = try allocator.alloc(Real, n * n);
    @memset(L, 0);
    switch (f.*) {
        .scalar => |sf| {
            var c: usize = 1;
            while (c <= n) : (c += 1) {
                var p: usize = @intCast(sf.Lp[c]);
                while (p < @as(usize, @intCast(sf.Lp[c + 1]))) : (p += 1) {
                    const r: usize = @intCast(sf.Li[p]);
                    L[(c - 1) * n + (r - 1)] = sf.Lx[p];
                }
            }
        },
        .u32 => |nf| {
            var c: usize = 1;
            while (c <= n) : (c += 1) {
                var p: usize = @intCast(nf.Lp[c]);
                while (p < @as(usize, @intCast(nf.Lp[c + 1]))) : (p += 1) {
                    const r: usize = @intCast(nf.Li[p]);
                    L[(c - 1) * n + (r - 1)] = nf.Lx[p];
                }
            }
        },
    }
    return L;
}

fn factorD(f: *const chol.AnyFactor) []const Real {
    return switch (f.*) {
        .scalar => |sf| sf.D,
        .u32 => |nf| nf.D,
    };
}

fn denseFromSupernodal(allocator: std.mem.Allocator, f: *const SupernodalFactor) ![]Real {
    const n: usize = @intCast(f.n);
    const L = try allocator.alloc(Real, n * n);
    @memset(L, 0);
    var j: usize = 1;
    while (j <= f.ns) : (j += 1) {
        const w = f.width(j);
        const fcol: usize = @intCast(f.firstcol[j]);
        const Dd = f.dBlock(j);
        var k: usize = 1;
        while (k <= w) : (k += 1) {
            var i = k;
            while (i <= w) : (i += 1) {
                L[(fcol + k - 2) * n + (fcol + i - 2)] = at(Dd, w, i, k);
            }
        }
        const E = f.extrows.row(j);
        const m = E.len;
        const Doff = f.oBlock(j);
        k = 1;
        while (k <= w) : (k += 1) {
            var i: usize = 0;
            while (i < m) : (i += 1) {
                L[(fcol + k - 2) * n + (@as(usize, @intCast(E[i])) - 1)] = at(Doff, m, i + 1, k);
            }
        }
    }
    return L;
}

fn maxRelDiff(a: []const Real, b: []const Real) Real {
    var maxa: Real = 0;
    var maxd: Real = 0;
    for (a, b) |x, y| {
        maxa = @max(maxa, @abs(y));
        maxd = @max(maxd, @abs(x - y));
    }
    return if (maxa == 0) 0 else maxd / maxa;
}

/// Factor `kind`/`N`, compare `L` (and `D` for LDLᵀ) against the simplicial
/// reference with the same (identity) permutation, and check the residual.
fn runCase(
    allocator: std.mem.Allocator,
    kind: matrices.Kind,
    N: u64,
    comptime style: Style,
    smin: u64,
    threads: usize,
    stats: ?*SuperStats,
) !void {
    var m = try matrices.build(allocator, kind, N);
    defer m.deinit(allocator);

    var local_stats = SuperStats{};
    var sf = try factorizeBuilt(allocator, &m, style, smin, threads, default_min_level_elems, default_min_parallel_elems, true, if (stats != null) &local_stats else null, null);
    defer sf.deinit(allocator);
    if (stats) |s| s.add(local_stats);

    var sym = try symbolic.symbolic(allocator, &m);
    defer sym.deinit(allocator);
    const cstyle: chol.Style = switch (style) {
        .chol => .chol,
        .ldlt => .ldlt,
    };
    var cf = try chol.factorize(allocator, &m, &sym, .{ .style = cstyle });
    defer cf.deinit(allocator);

    const n: usize = @intCast(m.n);
    const Ls = try denseFromSupernodal(allocator, &sf);
    defer allocator.free(Ls);
    const Lr = try denseFromFactor(allocator, n, &cf);
    defer allocator.free(Lr);

    // The supernodal LDLᵀ stores D on the diagonal block, the simplicial one
    // keeps a unit L and a separate D; compare the strict lower L there.
    if (style == .ldlt) {
        var c: usize = 0;
        while (c < n) : (c += 1) {
            Ls[c * n + c] = 0;
            Lr[c * n + c] = 0;
        }
        const Dz = try allocator.alloc(Real, n);
        defer allocator.free(Dz);
        diagonalEntries(&sf, Dz);
        const Dr = factorD(&cf);
        try testing.expectEqual(@as(usize, n + 1), Dr.len);
        try testing.expect(maxRelDiff(Dz, Dr[1 .. n + 1]) < approxTol(1e-12));
    }
    try testing.expect(maxRelDiff(Ls, Lr) < approxTol(1e-12));

    const x = try allocator.alloc(Real, n);
    defer allocator.free(x);
    chol.fillDeterministicX(x);
    const res = try residualSupernodal(allocator, &m, &sf, x);
    try testing.expect(res < approxTol(1e-10));
}

fn expectIdenticalFactors(a: *const SupernodalFactor, b: *const SupernodalFactor) !void {
    try testing.expectEqual(a.ns, b.ns);
    try testing.expectEqualSlices(Idx, a.firstcol, b.firstcol);
    try testing.expectEqualSlices(Idx, a.lastcol, b.lastcol);
    try testing.expectEqualSlices(Idx, a.diagptr, b.diagptr);
    try testing.expectEqualSlices(Idx, a.offptr, b.offptr);
    try testing.expectEqualSlices(Idx, a.extrows.ptr, b.extrows.ptr);
    try testing.expectEqualSlices(Idx, a.extrows.data, b.extrows.data);
    try testing.expectEqualSlices(Idx, a.p, b.p);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(a.diag), std.mem.sliceAsBytes(b.diag));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(a.offdiag), std.mem.sliceAsBytes(b.offdiag));
}

test "supernodal: chol matches simplicial on grids, elasticity, arrow" {
    const allocator = testing.allocator;
    var stats = SuperStats{};
    try runCase(allocator, .lap2d, 3, .chol, 16, 1, null);
    try runCase(allocator, .lap2d, 4, .chol, 16, 1, &stats);
    try runCase(allocator, .elast2d, 4, .chol, 16, 1, &stats);
    try runCase(allocator, .elast3d, 4, .chol, 16, 1, &stats);
    try runCase(allocator, .arrow, 1000, .chol, 16, 1, &stats);
    try testing.expect(stats.supernodes > 0);
    try testing.expect(stats.contrib_triples > 0);
    try testing.expect(stats.contig_diag > 0);
    try testing.expect(stats.contig_off > 0);
}

test "supernodal: LDLT matches simplicial L and D" {
    const allocator = testing.allocator;
    try runCase(allocator, .lap2d, 4, .ldlt, 16, 1, null);
    try runCase(allocator, .elast2d, 4, .ldlt, 16, 1, null);
    try runCase(allocator, .elast3d, 4, .ldlt, 16, 1, null);
    try runCase(allocator, .arrow, 1000, .ldlt, 16, 1, null);
}

test "supernodal: scalar gather fallbacks run and match the reference" {
    const allocator = testing.allocator;
    // `supernode_min = 1` produces many width-1 supernodes whose external-row
    // slices often stop being contiguous after amalgamation; exercise the
    // scatter paths and still agree with the simplicial factor.
    var stats = SuperStats{};
    try runCase(allocator, .elast3d, 4, .chol, 1, 1, &stats);
    try testing.expect(stats.scatter_diag > 0 or stats.scatter_off > 0);
}

test "supernodal: AMD-ordered factor exercises both scatter paths" {
    const amd_mod = @import("amd.zig");
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 16);
    defer m.deinit(allocator);
    var perm = try amd_mod.amd(allocator, &m);
    defer perm.deinit(allocator);
    var mp = try amd_mod.permuteSym(allocator, &m, perm.p);
    defer mp.deinit(allocator);

    var ex = try symbolic.symbolicEx(allocator, &mp, .{ .supernode_min = 16 });
    defer ex.deinit(allocator);
    const nfund = ex.super.nfund;
    var setup = try supernodal.contributingSetup(
        allocator,
        &ex.sym,
        nfund,
        ex.super.fund_first[0 .. nfund + 1],
        ex.super.fund_last[0 .. nfund + 1],
        ex.super.fund_col2super,
    );
    defer setup.deinit(allocator);

    var stats = SuperStats{};
    var sf = try factorizeSupernodal(allocator, &mp, &setup, perm.p, .chol, .{
        .stats = &stats,
    });
    defer sf.deinit(allocator);
    // AMD on a 2D grid amalgamates many non-contiguous blocks; both scalar
    // fallbacks must have run (they did not for natural ordering).
    try testing.expect(stats.scatter_diag > 0);
    try testing.expect(stats.scatter_off > 0);

    const n: usize = @intCast(m.n);
    const x = try allocator.alloc(Real, n);
    defer allocator.free(x);
    chol.fillDeterministicX(x);
    try testing.expect(try residualSupernodal(allocator, &mp, &sf, x) < approxTol(1e-10));
}

test "supernodal: serial and threaded factors are bitwise identical" {
    const allocator = testing.allocator;
    const Spec = struct { kind: matrices.Kind, N: u64, expect_spawn: bool };
    inline for (.{
        Spec{ .kind = .lap2d, .N = 8, .expect_spawn = false },
        Spec{ .kind = .elast2d, .N = 4, .expect_spawn = false },
        // Wide levels (many supernodes per bucket -> more than two chunks) so
        // the spawned job storage must stay live until the level join.
        Spec{ .kind = .lap2d, .N = 32, .expect_spawn = true },
    }) |spec| {
        var m = try matrices.build(allocator, spec.kind, spec.N);
        defer m.deinit(allocator);
        // Natural 2D-grid etrees are chains (one panel per level, so no level
        // can be split); permute the spawn case with AMD so its level buckets
        // actually hold several panels.
        var mp_owned: ?matrices.Mat = null;
        if (spec.expect_spawn) {
            const amd_mod = @import("amd.zig");
            var perm = try amd_mod.amd(allocator, &m);
            defer perm.deinit(allocator);
            mp_owned = try amd_mod.permuteSym(allocator, &m, perm.p);
        }
        defer if (mp_owned) |*mm| mm.deinit(allocator);
        const the_mat: *const matrices.Mat = if (mp_owned) |*mm| mm else &m;
        inline for (.{ .chol, .ldlt }) |style| {
            var stats_s = SuperStats{};
            var sf_s = try factorizeBuilt(allocator, the_mat, style, 4, 1, default_min_level_elems, default_min_parallel_elems, true, &stats_s, null);
            defer sf_s.deinit(allocator);
            // The gate is disabled for the threading-coverage run so even these
            // small levels spawn (the serial-vs-threaded bitwise check); the
            // default gate must leave them on the serial path.
            var stats_t = SuperStats{};
            var sf_t = try factorizeBuilt(allocator, the_mat, style, 4, 4, 0, 0, true, &stats_t, null);
            defer sf_t.deinit(allocator);
            var stats_d = SuperStats{};
            var sf_d = try factorizeBuilt(allocator, the_mat, style, 4, 4, default_min_level_elems, default_min_parallel_elems, true, &stats_d, null);
            defer sf_d.deinit(allocator);

            try testing.expect(!stats_s.threaded);
            try testing.expectEqual(spec.expect_spawn, stats_t.threaded);
            if (spec.expect_spawn) {
                try testing.expect(stats_t.spawned_levels > 0);
                try testing.expect(stats_t.max_chunks >= 2);
            }
            try testing.expect(!stats_d.threaded);
            try testing.expectEqual(@as(u64, 0), stats_d.spawned_levels);
            try expectIdenticalFactors(&sf_s, &sf_t);
            try expectIdenticalFactors(&sf_s, &sf_d);
        }
    }
}

test "supernodal: packed block invariants and residual" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 8);
    defer m.deinit(allocator);

    var sf = try factorizeBuilt(allocator, &m, .chol, 16, 1, default_min_level_elems, default_min_parallel_elems, true, null, null);
    defer sf.deinit(allocator);

    const n: usize = @intCast(m.n);
    try testing.expect(sf.firstcol[1] == 1);
    try testing.expectEqual(@as(Idx, @intCast(n)), sf.lastcol[sf.ns]);
    try testing.expectEqual(@as(usize, sf.ns + 2), sf.diagptr.len);
    try testing.expectEqual(@as(usize, sf.ns + 2), sf.offptr.len);

    var j: usize = 1;
    while (j <= sf.ns) : (j += 1) {
        try testing.expectEqual(sf.lastcol[j - 1] + 1, sf.firstcol[j]);
        const w = sf.width(j);
        const E = sf.extrows.row(j);
        try testing.expectEqual(w * w, sf.dBlock(j).len);
        try testing.expectEqual(E.len * w, sf.oBlock(j).len);
        try testing.expect(sf.diagptr[j + 1] - sf.diagptr[j] == w * w);
        try testing.expect(sf.offptr[j + 1] - sf.offptr[j] == E.len * w);
        try testing.expect(sf.diagptr[j + 1] > sf.diagptr[j]);
        var t: usize = 0;
        while (t < E.len) : (t += 1) {
            try testing.expect(E[t] > sf.lastcol[j]);
            if (t > 0) try testing.expect(E[t] > E[t - 1]);
        }
        // Cholesky diagonals are strictly positive; strict lower entries finite.
        var k: usize = 1;
        while (k <= w) : (k += 1) {
            try testing.expect(at(sf.dBlock(j), w, k, k) > 0);
            var r = k + 1;
            while (r <= w) : (r += 1) {
                try testing.expect(std.math.isFinite(at(sf.dBlock(j), w, r, k)));
            }
        }
    }

    const x = try allocator.alloc(Real, n);
    defer allocator.free(x);
    chol.fillDeterministicX(x);
    try testing.expect(try residualSupernodal(allocator, &m, &sf, x) < approxTol(1e-10));
}

test "supernodal: non-SPD pivot reports the column" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 3);
    defer m.deinit(allocator);
    // Flip the first diagonal entry (column 1, row 1) to make it non-SPD.
    m.nzval[0] = -1.0;

    var pk: u64 = 0;
    try testing.expectError(
        error.NotPositiveDefinite,
        factorizeBuilt(allocator, &m, .chol, 16, 1, default_min_level_elems, default_min_parallel_elems, true, null, &pk),
    );
    try testing.expectEqual(@as(u64, 1), pk);
}

test "supernodal: singular LDLT pivot reports the column" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 3);
    defer m.deinit(allocator);
    m.nzval[0] = 0.0;

    var pk: u64 = 0;
    try testing.expectError(
        error.SingularPivot,
        factorizeBuilt(allocator, &m, .ldlt, 16, 1, default_min_level_elems, default_min_parallel_elems, true, null, &pk),
    );
    try testing.expectEqual(@as(u64, 1), pk);
}

// ---------------------------------------------------------------------------
// Solve tests
// ---------------------------------------------------------------------------

const amd = @import("amd.zig");

/// `y = A x` for a full symmetric 1-based CSC matrix.
fn spmvFull(A: *const matrices.Mat, x: []const Real, y: []Real) void {
    @memset(y, 0);
    const n: usize = @intCast(A.n);
    var c: usize = 0;
    while (c < n) : (c += 1) {
        const xc = x[c];
        var q: usize = @intCast(A.colptr[c] - 1);
        const end: usize = @intCast(A.colptr[c + 1] - 1);
        while (q < end) : (q += 1) y[@intCast(A.rowval[q] - 1)] += A.nzval[q] * xc;
    }
}

fn norm2(v: []const Real) Real {
    var s: Real = 0;
    for (v) |x| s += x * x;
    return @sqrt(s);
}

/// Relative difference max|a−b| / max|b|.
fn solveMaxRelDiff(a: []const Real, b: []const Real) Real {
    var den: Real = 0;
    var num: Real = 0;
    for (a, b) |x, y| {
        den = @max(den, @abs(y));
        num = @max(num, @abs(x - y));
    }
    return if (den == 0) 0 else num / den;
}

/// Diagonal SPD matrix `diag(1, 1.25, …, 1 + (n-1)/4)` used for the
/// bitwise-vs-simplicial checks: every packed block is 1×1, so both backends
/// compute exactly `sqrt(a_ii)` and the solves must agree bit for bit.
fn buildDiagMat(allocator: std.mem.Allocator, n: u64) !matrices.Mat {
    const nu: usize = @intCast(n);
    const colptr = try allocator.alloc(Idx, nu + 1);
    errdefer allocator.free(colptr);
    const rowval = try allocator.alloc(Idx, nu);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(Real, nu);
    errdefer allocator.free(nzval);
    var i: usize = 0;
    while (i < nu) : (i += 1) {
        colptr[i] = @intCast(i + 1);
        rowval[i] = @intCast(i + 1);
        nzval[i] = 1 + @as(Real, @floatFromInt(i)) * 0.25;
    }
    colptr[nu] = @intCast(nu + 1);
    return .{ .dim = 0, .N = 0, .n = n, .nnz = n, .colptr = colptr, .rowval = rowval, .nzval = nzval };
}

/// Factor `mat` (already permuted by `p`) with the supernodal backend.
fn factorForSolve(
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    p: ?[]const Idx,
    comptime style: Style,
    smin: u64,
) !SupernodalFactor {
    var ex = try symbolic.symbolicEx(allocator, mat, .{ .supernode_min = smin });
    defer ex.deinit(allocator);
    const nfund = ex.super.nfund;
    var setup = try supernodal.contributingSetup(
        allocator,
        &ex.sym,
        nfund,
        ex.super.fund_first[0 .. nfund + 1],
        ex.super.fund_last[0 .. nfund + 1],
        ex.super.fund_col2super,
    );
    defer setup.deinit(allocator);
    return factorizeSupernodal(allocator, mat, &setup, p, style, .{});
}

/// Factor a small grid/elasticity/arrow case, form `b = A x_exact` on the
/// original matrix, solve one or several columns, and check both the solution
/// error and `‖A x − b‖/‖b‖`; also cross-check against the simplicial solve of
/// the same-method factor (same permutation).
fn runSolveCase(
    allocator: std.mem.Allocator,
    kind: matrices.Kind,
    N: u64,
    comptime style: Style,
    use_perm: bool,
    ncols: usize,
    tol: Real,
) !void {
    var m = try matrices.build(allocator, kind, N);
    defer m.deinit(allocator);
    const n: usize = @intCast(m.n);

    var perm: ?amd.Perm = null;
    defer if (perm) |*pm| pm.deinit(allocator);
    var mp: ?matrices.Mat = null;
    defer if (mp) |*mm| mm.deinit(allocator);
    if (use_perm) {
        perm = try amd.amd(allocator, &m);
        mp = try amd.permuteSym(allocator, &m, perm.?.p);
    }
    const the_mat: *const matrices.Mat = if (mp) |*mm| mm else &m;
    const p: ?[]const Idx = if (perm) |*pm| pm.p else null;

    var sf = try factorForSolve(allocator, the_mat, p, style, 16);
    defer sf.deinit(allocator);

    const xexact = try allocator.alloc(Real, n * ncols);
    defer allocator.free(xexact);
    const b = try allocator.alloc(Real, n * ncols);
    defer allocator.free(b);
    const xs = try allocator.alloc(Real, n * ncols);
    defer allocator.free(xs);
    var c: usize = 0;
    while (c < ncols) : (c += 1) {
        const xc = xexact[c * n .. (c + 1) * n];
        chol.fillDeterministicXSeeded(xc, 0xC0FFEE + c);
        spmvFull(&m, xc, b[c * n .. (c + 1) * n]);
    }

    const work = try allocator.alloc(Real, n);
    defer allocator.free(work);
    if (ncols == 1)
        try solveInto(&sf, b, xs, work)
    else
        try solveManyInto(&sf, b, ncols, xs, work);

    const ax = try allocator.alloc(Real, n);
    defer allocator.free(ax);
    c = 0;
    while (c < ncols) : (c += 1) {
        const xc = xs[c * n .. (c + 1) * n];
        const ec = xexact[c * n .. (c + 1) * n];
        const bc = b[c * n .. (c + 1) * n];
        // Relative solution error.
        var den: Real = 0;
        var num: Real = 0;
        for (xc, ec) |xi, ei| {
            den = @max(den, @abs(ei));
            num = @max(num, @abs(xi - ei));
        }
        try testing.expect(num / den <= tol);
        // Relative residual.
        spmvFull(&m, xc, ax);
        var rnum: Real = 0;
        for (ax, bc) |yi, bi| rnum = @max(rnum, @abs(yi - bi));
        try testing.expect(rnum / norm2(bc) <= tol);
    }

    // Cross-check: simplicial solve on the same-method factor.
    var sym = try symbolic.symbolic(allocator, the_mat);
    defer sym.deinit(allocator);
    var cf = try chol.factorize(allocator, the_mat, &sym, .{
        .style = switch (style) {
            .chol => .chol,
            .ldlt => .ldlt,
        },
        .p = p,
    });
    defer cf.deinit(allocator);
    const xs2 = try allocator.alloc(Real, n);
    defer allocator.free(xs2);
    c = 0;
    while (c < ncols) : (c += 1) {
        try chol.solveInto(&cf, b[c * n .. (c + 1) * n], xs2);
        try testing.expect(solveMaxRelDiff(xs2, xs[c * n .. (c + 1) * n]) <= tol);
    }
}

test "supernodal solve: natural + AMD, grids/elasticity/arrow, multi-RHS" {
    const allocator = testing.allocator;
    inline for ([_]Style{ .chol, .ldlt }) |style| {
        inline for (.{ false, true }) |use_perm| {
            try runSolveCase(allocator, .lap2d, 4, style, use_perm, 1, approxTol(1e-12));
            try runSolveCase(allocator, .elast2d, 4, style, use_perm, 2, approxTol(1e-12));
            try runSolveCase(allocator, .lap3d, 3, style, use_perm, 1, approxTol(1e-12));
            try runSolveCase(allocator, .arrow, 512, style, use_perm, 3, approxTol(1e-12));
        }
    }
}

test "supernodal solve: bitwise vs simplicial when factors match (diagonal)" {
    const allocator = testing.allocator;
    inline for ([_]Style{ .chol, .ldlt }) |style| {
        var m = try buildDiagMat(allocator, 64);
        defer m.deinit(allocator);
        const n: usize = 64;

        var sf = try factorForSolve(allocator, &m, null, style, 16);
        defer sf.deinit(allocator);

        var sym = try symbolic.symbolic(allocator, &m);
        defer sym.deinit(allocator);
        var cf = try chol.factorize(allocator, &m, &sym, .{
            .style = switch (style) {
                .chol => .chol,
                .ldlt => .ldlt,
            },
        });
        defer cf.deinit(allocator);

        const b = try allocator.alloc(Real, n);
        defer allocator.free(b);
        chol.fillDeterministicX(b);
        const x1 = try allocator.alloc(Real, n);
        defer allocator.free(x1);
        const x2 = try allocator.alloc(Real, n);
        defer allocator.free(x2);
        const work = try allocator.alloc(Real, n);
        defer allocator.free(work);
        try solveInto(&sf, b, x1, work);
        try chol.solveInto(&cf, b, x2);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(x1), std.mem.sliceAsBytes(x2));
    }
}

test "supernodal solve: errors (dimension, zero RHS, empty batch, singular)" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 3);
    defer m.deinit(allocator);
    var sf = try factorForSolve(allocator, &m, null, .chol, 16);
    defer sf.deinit(allocator);
    const n: usize = @intCast(m.n);
    const b = try allocator.alloc(Real, n);
    defer allocator.free(b);
    const x = try allocator.alloc(Real, n);
    defer allocator.free(x);
    const work = try allocator.alloc(Real, n);
    defer allocator.free(work);
    chol.fillDeterministicX(b);

    try testing.expectError(error.DimensionMismatch, solveInto(&sf, b[0 .. n - 1], x, work));
    try testing.expectError(error.BadWorkspace, solveInto(&sf, b, x, work[0 .. n - 1]));
    @memset(b, 0);
    try testing.expectError(error.ZeroRhsNorm, solveInto(&sf, b, x, work));
    try testing.expectError(error.EmptyRhs, solveManyInto(&sf, b, 0, x, work));

    // Singular factor: zero first pivot with check=false.
    var sing = try matrices.buildLap2d(allocator, 3);
    defer sing.deinit(allocator);
    sing.nzval[0] = 0;
    var ex = try symbolic.symbolicEx(allocator, &sing, .{ .supernode_min = 16 });
    defer ex.deinit(allocator);
    const nfund = ex.super.nfund;
    var setup = try supernodal.contributingSetup(
        allocator,
        &ex.sym,
        nfund,
        ex.super.fund_first[0 .. nfund + 1],
        ex.super.fund_last[0 .. nfund + 1],
        ex.super.fund_col2super,
    );
    defer setup.deinit(allocator);
    var sf2 = try factorizeSupernodal(allocator, &sing, &setup, null, .chol, .{ .check = false });
    defer sf2.deinit(allocator);
    chol.fillDeterministicX(b);
    try testing.expectError(error.SingularFactor, solveInto(&sf2, b, x, work));
}

test "supernodal solve: threaded multi-RHS is bitwise identical to serial" {
    const allocator = testing.allocator;
    inline for ([_]Style{ .chol, .ldlt }) |style| {
        var m = try matrices.buildLap2d(allocator, 8);
        defer m.deinit(allocator);
        var sf = try factorForSolve(allocator, &m, null, style, 16);
        defer sf.deinit(allocator);

        const n: usize = @intCast(m.n);
        const ncols = 8;
        const b = try allocator.alloc(Real, n * ncols);
        defer allocator.free(b);
        var c: usize = 0;
        while (c < ncols) : (c += 1)
            chol.fillDeterministicXSeeded(b[c * n .. (c + 1) * n], 0xC0FFEE + c);

        const x1 = try allocator.alloc(Real, n * ncols);
        defer allocator.free(x1);
        const x2 = try allocator.alloc(Real, n * ncols);
        defer allocator.free(x2);
        const w1 = try allocator.alloc(Real, n);
        defer allocator.free(w1);
        try solveManyInto(&sf, b, ncols, x1, w1);

        inline for (.{ 2, 3, 8, 16 }) |t| {
            const w = try allocator.alloc(Real, n * @min(@as(usize, t), ncols));
            defer allocator.free(w);
            @memset(x2, 0);
            try solvePackedManyIntoThreads(packedView(&sf), b, ncols, x2, w, t);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(x1), std.mem.sliceAsBytes(x2));
        }
    }
}
