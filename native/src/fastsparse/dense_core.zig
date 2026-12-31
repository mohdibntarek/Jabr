//! WS19 — dense native linear algebra core.
//!
//! Ports the dense real-`Float64` kernels used by Jabr's
//! `Jabr.Direct` dense paths (`Direct/dense.jl`,
//! `Direct/dense_native.jl`, `Direct/rank.jl`, `Direct/blas.jl`), matching
//! their blocking constants, pivot rules,
//! singularity handling and error semantics:
//!
//!   * blocked right-looking Cholesky — lower `A = L·Lᵀ` and upper `A = Uᵀ·U`,
//!     in place, `check` mirrors `cholesky!` (`PosDefException(j)`);
//!     blocking `NB_CHOL = 64` (`_NB_CHOL`), generic kernel at/below
//!     `BLAS_MIN = 4` (`_BLAS_MIN`);
//!   * blocked LU with partial pivoting — recursive panel (`_rec_lu!`,
//!     Toledo §5), `NB_LU = 128`, cutoff `min(8, bs >> 3)`, unblocked
//!     `dgetf2` panel (`_unblocked_lu_panel!`), strict-`>` first-max pivot rule;
//!   * blocked Householder QR — compact-WY `_larft!`/`_larfb!`, `NB_QR = 32`,
//!     Jabr's `householder!` sign convention;
//!   * `rank`, `condition`, and internal `det`/`inv` dense helpers (3×3
//!     closed form for `det`, LU otherwise; kept dense-core unit utilities
//!     with no Julia `Direct.det`/`Direct.inv` wrapper on the sparse-direct
//!     branch);
//!   * symmetric (Cholesky `L·Lᵀ` / `Uᵀ·U`) and unsymmetric (LU) triangular
//!     solves, including transpose and multi-RHS forms;
//!   * the real `Direct/blas.jl` kernels — symmetric `symv`, `syrk` and
//!     `syr2k` (lower-triangle only) — plus matrix-multiply, matrix-power,
//!     norm, transpose and explicit `Q·x` / least-squares helpers.
//!
//! Storage is dense column-major `Real` with an explicit leading dimension
//! (`ix(i, j, ld) = i + j·ld`). Factor routines overwrite their input in
//! place; `rank`/`det`/`inv` take an allocator for the factorization copy,
//! every other routine works on caller storage only.
//!
//! Clean-room: implemented from G. H. Golub and C. F. Van Loan, *Matrix
//! Computations* (4th ed., JHU Press, 2013) §3.2, §3.4.5, §4.2, §5.2,
//! S. Toledo, *A Survey of Out-of-Core Algorithms in Numerical Linear
//! Algebra* §5 (recursive right-looking LU), and the user's own Jabr
//! sources. No copyleft implementation was read.

const std = @import("std");
const builtin = @import("builtin");
const blas3 = @import("blas3.zig");
const types = @import("types.zig");
const host_blas = @import("host_blas.zig");
const spin_pool = @import("spin_pool.zig");

/// Configured value type (`f64` default, `f32` with `-Dreal=f32`); every
/// dense array entry point stores/serializes this width.
const Real = types.Real;

/// Dense diagonal-block width of the blocked Cholesky (`Direct._NB_CHOL`).
pub const NB_CHOL: usize = 64;
/// Dense panel width of the blocked LU (`Direct._NB_LU`).
pub const NB_LU: usize = 128;
/// Block-reflector width of the blocked QR (`Direct._NB_QR`).
pub const NB_QR: usize = 32;
/// Below this width the pure-scalar kernel beats the blocked path
/// (`Direct._BLAS_MIN`).
pub const BLAS_MIN: usize = 4;
/// Largest QR block width accepted by the stack-workspace blocked QR.
pub const MAX_QR_PANEL: usize = 64;
/// `eps(Real)` used by the default `rank` tolerance `min(m,n)·eps`
/// (`eps(Float64)` in the historical default build).
pub const real_eps: Real = std.math.floatEps(Real);

/// Compatibility wrapper for outer parallel regions originally written against
/// the opt branch's scoped host-BLAS guard. Maps onto the unified host_blas
/// parallel-region policy (paired enter/leave, nesting-safe).
pub const HostBlasSingleGuard = struct {
    done: bool = false,
    pub fn end(self: *HostBlasSingleGuard) void {
        if (self.done) return;
        self.done = true;
        host_blas.leaveParallelRegion();
    }
};

pub fn hostBlasSingleBegin() HostBlasSingleGuard {
    host_blas.enterParallelRegion();
    return .{};
}

pub fn hostBlasScopedSingle() bool {
    return host_blas.inParallelRegion();
}

pub const Error = error{
    /// Non-square / wrong-length operand (`DimensionMismatch`).
    DimensionMismatch,
    /// Non-positive pivot under `check = true` (`PosDefException(j)`); the
    /// failing 1-based column is written to the optional `pivot_k` out-param.
    NotPositiveDefinite,
    /// Exactly-zero triangular pivot (`SingularException(j)`); the failing
    /// 1-based column is written to the optional `pivot_k` out-param.
    SingularPivot,
    /// A block width outside the accepted range.
    InvalidArgument,
    /// Packed BLAS-3 panel workspace allocation failed.
    OutOfMemory,
};

inline fn ix(i: usize, j: usize, ld: usize) usize {
    return i + j * ld;
}

/// Overflow/underflow-safe Euclidean norm (two-pass max scaling, as in
/// LAPACK's `dnrm2`/Blue's algorithm).
fn scaledNorm2(v: []const Real) Real {
    var scale: Real = 0.0;
    for (v) |x| {
        const a = @abs(x);
        if (std.math.isNan(a)) return a;
        if (a > scale) scale = a;
    }
    if (scale == 0.0) return 0.0;
    if (!std.math.isFinite(scale)) return scale;
    const inv_scale = 1.0 / scale;
    var s: Real = 0.0;
    for (v) |x| {
        const y = x * inv_scale;
        s = @mulAdd(Real, y, y, s);
    }
    return scale * @sqrt(s);
}

// ===========================================================================
// Deterministic chunked work sharing (shared by the dense blocked paths of
// `dense_core`, `chol_blocked`, `lu_structured` and `qr_structured`)
// ===========================================================================

/// Largest worker count accepted by `runChunked` (matches the other backends).
pub const max_threads: usize = 64;

/// Default work gate for the dense trailing updates: ~2^16 multiply-adds per
/// parallel region; below this the historical serial path runs.
pub const min_parallel_elems: usize = 1 << 16;

/// Default minimum larger side (`max(rows, cols)`) of a parallel region.
/// A dense front can clear `min_parallel_elems` with a small side (a 320²
/// front times a panel has plenty of multiply-adds but too few independent
/// columns to amortize a spawn: measured 0.49–0.73× threaded). Regions whose
/// larger side is below this stay serial; `chunksForDims` consults it.
pub const min_parallel_side: usize = 512;

/// Spawn counters for the chunked kernels (test/diagnostics only).
pub const SpawnStats = struct {
    /// Worker threads successfully spawned by `runChunked`.
    spawned_threads: u64 = 0,
};

/// Options shared by every threaded dense entry point. `threads = 1` (the
/// default) reproduces the historical serial call sequence exactly.
pub const ThreadOptions = struct {
    /// Requested worker count.
    threads: usize = 1,
    /// Minimum multiply-add estimate for a parallel region; the serial path is
    /// used below it so small problems never pay a spawn.
    min_elems: usize = min_parallel_elems,
    /// Minimum larger side (`max(rows, cols)`) of a parallel region; only
    /// consulted by `chunksForDims`, so callers that know their dimensions can
    /// keep small dense fronts serial even when `work` clears `min_elems`.
    min_side: usize = min_parallel_side,
    /// Optional spawn counter (tests).
    stats: ?*SpawnStats = null,
};

/// Number of chunks to use for a region of `n_items` independent outputs with
/// an estimated `work` multiply-adds.
pub inline fn chunksFor(work: usize, n_items: usize, opts: ThreadOptions) usize {
    if (opts.threads <= 1 or n_items < 2) return 1;
    if (work < opts.min_elems) return 1;
    return @min(@min(opts.threads, max_threads), n_items);
}

/// `chunksFor` with a dimension gate: a region whose larger side is below
/// `opts.min_side` stays serial even when its element count clears
/// `min_elems`. Dense front kernels pass `max(rows, cols)` here so small
/// fronts (e.g. 320²) never pay a spawn while large fronts stay threaded.
pub inline fn chunksForDims(work: usize, max_side: usize, n_items: usize, opts: ThreadOptions) usize {
    if (max_side < opts.min_side) return 1;
    return chunksFor(work, n_items, opts);
}

fn ChunkedEntry(comptime Ctx: type, comptime workerFn: fn (*Ctx, usize, usize) void) type {
    return struct {
        fn run(ctx: *Ctx, lo: usize, hi: usize) void {
            host_blas.enterParallelRegion();
            defer host_blas.leaveParallelRegion();
            workerFn(ctx, lo, hi);
        }
    };
}

/// Run `workerFn(ctx, lo, hi)` on disjoint contiguous half-open ranges
/// `[lo, hi)` of `n_items`, using up to `nchunks_in` workers. The partition is
/// fixed (`lo = c·n/nt`, `hi = (c+1)·n/nt`) and no reduction crosses chunks, so
/// every output element is computed by exactly one worker with the same
/// arithmetic order as the serial loop: results are bitwise independent of the
/// worker count. The calling thread executes chunk 0; the spawned workers are
/// joined before return.
pub fn runChunked(
    comptime Ctx: type,
    ctx: *Ctx,
    n_items: usize,
    nchunks_in: usize,
    comptime workerFn: fn (*Ctx, usize, usize) void,
    stats: ?*SpawnStats,
) void {
    if (nchunks_in <= 1 or n_items == 0) {
        workerFn(ctx, 0, n_items);
        return;
    }
    if (comptime builtin.single_threaded) {
        workerFn(ctx, 0, n_items);
    } else {
        if (spin_pool.current()) |pool| {
            const SpinRun = struct {
                ctx: *Ctx,
                n_items: usize,
                requested: usize,
                worker_fn: *const fn (*Ctx, usize, usize) void,
                fn run(raw: *const anyopaque, worker: usize, nworkers: usize) void {
                    const s: *const @This() = @ptrCast(@alignCast(raw));
                    const nchunks = @min(@min(@min(s.requested, s.n_items), nworkers), max_threads);
                    if (worker >= nchunks) return;
                    const lo = (worker * s.n_items) / nchunks;
                    const hi = ((worker + 1) * s.n_items) / nchunks;
                    if (lo >= hi) return;
                    s.worker_fn(s.ctx, lo, hi);
                }
            };
            var sctx = SpinRun{
                .ctx = ctx,
                .n_items = n_items,
                .requested = nchunks_in,
                .worker_fn = workerFn,
            };
            pool.run(.{ .ctx = @ptrCast(&sctx), .runFn = SpinRun.run });
            return;
        }
        const Entry = ChunkedEntry(Ctx, workerFn);
        host_blas.enterParallelRegion();
        defer host_blas.leaveParallelRegion();
        const nchunks = @min(@min(nchunks_in, n_items), max_threads);
        var handles: [max_threads]std.Thread = undefined;
        var nspawned: usize = 0;
        var c: usize = 1;
        while (c < nchunks) : (c += 1) {
            const lo = (c * n_items) / nchunks;
            const hi = ((c + 1) * n_items) / nchunks;
            if (lo >= hi) continue;
            const h = std.Thread.spawn(.{}, Entry.run, .{ ctx, lo, hi }) catch {
                Entry.run(ctx, lo, hi);
                continue;
            };
            handles[nspawned] = h;
            nspawned += 1;
        }
        if (stats) |s| s.spawned_threads += @intCast(nspawned);
        Entry.run(ctx, 0, n_items / nchunks);
        for (handles[0..nspawned]) |h| h.join();
    }
}

// ===========================================================================
// BLAS-3 front adapter (generic over the configured Real)
//
// The production dense fronts (`dense_core`, `chol_blocked`,
// `chol_supernodal`, `chol_rightlooking`, `chol_multifrontal`) store their
// blocks column-major, while `blas3.zig` is row-major. Rather than
// transposing whole fronts, the adapter reads each column-major matrix as its
// row-major transpose (same leading dimension) and picks the call so the
// destination needs no copy:
//
//   * the column-major `C -= A·B` is `gemmNn` on the transposed views with
//     the operands swapped (no packing at all);
//   * the column-major rank-k update `C -= A·Bᵀ` is
//     `Cᵀ -= B·A_rowview`, where only `B` is packed row-major (`len·k`) and
//     `A_rowview` is the row-major view of the column-major `A`;
//   * the right-triangular solve `X·Ldᵀ = B` is the standard left solve on
//     `X`'s row-major view after transposing the small `w×w` diagonal
//     factor into a row-major lower buffer (`w²`, pointwise cheap).
//
// All kernels here are called with an explicit `threads`/`min_panel` pair so
// a caller can keep the BLAS pool serial inside its own parallel regions.
// ===========================================================================

/// Work gate (`m·n·k` multiply-adds) below which the hand kernels are kept.
/// Tuned on the `dense benchmark` cases (see `BLAS3.md`); below it the packing and
/// spawn overhead outweighs the packed microkernel.
pub const blas3_min_work: usize = 1 << 15;
/// Minimum inner dimension of a rank-k update routed through `blas3`; very
/// narrow panels stay on the unpacked hand kernels.
pub const blas3_min_k: usize = 16;
/// Minimum supernode width routed through the packed Cholesky factor
/// (`potrfBlocked` / host `dpotrf`); matches `Direct/dense_native.jl`'s
/// LAPACK `potrf!` threshold (`n >= 18`), with narrower diagonal blocks on the
/// scalar column kernel.
pub const blas3_min_factor_w: usize = 18;

/// Narrow lower-triangular rank-k update: `C -= alpha * A * Aᵀ` for a
/// compile-time `k`. `C` is the lower triangle of a column-major `len×len`
/// block; `A` is `len×k` column-major. This is the b=3/6 path used by the
/// blocked elasticity factorization: no packing, no panel setup.
fn rankKFixed(
    comptime K: usize,
    comptime R: type,
    alpha: R,
    c: []R,
    ldc: usize,
    len: usize,
    a: []const R,
    lda: usize,
) void {
    const lanes: usize = if (@sizeOf(R) == 8) 8 else 16;
    const V = @Vector(lanes, R);
    var p: usize = 0;
    while (p < K) : (p += 1) {
        var j: usize = 0;
        while (j < len) : (j += 1) {
            const aj = a[j + p * lda];
            if (aj == 0) continue;
            const scale: V = @splat(alpha * aj);
            var i = j;
            while (i + lanes <= len) : (i += lanes) {
                const cv = @as(*align(1) const V, @ptrCast(&c[i + j * ldc])).*;
                const av = @as(*align(1) const V, @ptrCast(&a[i + p * lda])).*;
                @as(*align(1) V, @ptrCast(&c[i + j * ldc])).* =
                    @mulAdd(V, av, scale, cv);
            }
            while (i < len) : (i += 1) c[i + j * ldc] += alpha * aj * a[i + p * lda];
        }
    }
}

/// Optional OpenBLAS backends for wide narrow panels, resolved lazily from the
/// host process (libopenblas is permissive, BSD-3-Clause); when absent the
/// fixed-k/packed kernels below are used. Matches pure Julia's
/// `symm_rankk_update!` behaviour exactly for b=3/6 elasticity panels.
/// OpenBLAS ships both the LP64 (`i32` sizes) and the ILP64 (`_64_`-suffixed
/// symbols, `i64` sizes) ABI; both are probed and the first found is used.
const SyrkFn = *const fn (
    i32, // CblasColMajor
    i32, // CblasLower
    i32, // CblasNoTrans
    i32, // n
    i32, // k
    Real, // alpha
    ?[*]const Real, // A
    i32, // lda
    Real, // beta
    ?[*]Real, // C
    i32, // ldc
) callconv(.c) void;

const SyrkFn64 = *const fn (
    i32, // CblasColMajor
    i32, // CblasLower
    i32, // CblasNoTrans
    i64, // n
    i64, // k
    Real, // alpha
    ?[*]const Real, // A
    i64, // lda
    Real, // beta
    ?[*]Real, // C
    i64, // ldc
) callconv(.c) void;

const TrsmFn = *const fn (
    i32, // CblasColMajor
    i32, // CblasRight
    i32, // CblasLower
    i32, // CblasTrans
    i32, // CblasNonUnit
    i32, // m
    i32, // w
    Real, // alpha
    ?[*]const Real, // L
    i32, // ldl
    ?[*]Real, // X
    i32, // ldx
) callconv(.c) void;

const TrsmFn64 = *const fn (
    i32, // CblasColMajor
    i32, // CblasRight
    i32, // CblasLower
    i32, // CblasTrans
    i32, // CblasNonUnit
    i64, // m
    i64, // w
    Real, // alpha
    ?[*]const Real, // L
    i64, // ldl
    ?[*]Real, // X
    i64, // ldx
) callconv(.c) void;

const GemmFn = *const fn (
    i32, // CblasColMajor
    i32, // CblasNoTrans
    i32, // CblasTrans
    i32, // m
    i32, // n
    i32, // k
    Real, // alpha
    ?[*]const Real, // A
    i32, // lda
    ?[*]const Real, // B
    i32, // ldb
    Real, // beta
    ?[*]Real, // C
    i32, // ldc
) callconv(.c) void;

const GemmFn64 = *const fn (
    i32, // CblasColMajor
    i32, // CblasNoTrans
    i32, // CblasTrans
    i64, // m
    i64, // n
    i64, // k
    Real, // alpha
    ?[*]const Real, // A
    i64, // lda
    ?[*]const Real, // B
    i64, // ldb
    Real, // beta
    ?[*]Real, // C
    i64, // ldc
) callconv(.c) void;

/// Fortran `d?potrf_` (lower, column-major): pointers for the char/size
/// arguments per the Fortran ABI.
const PotrfFn = *const fn (
    [*c]const u8, // uplo = "L"
    [*c]const i32, // n
    ?[*]Real, // A
    [*c]const i32, // lda
    [*c]i32, // info
) callconv(.c) void;

const PotrfFn64 = *const fn (
    [*c]const u8, // uplo = "L"
    [*c]const i64, // n
    ?[*]Real, // A
    [*c]const i64, // lda
    [*c]i64, // info
) callconv(.c) void;

/// Fortran `d?tpsv_` (packed triangular solve, column-major packed storage).
/// The LP64 ABI uses 32-bit `n`/`incx`; Julia's OpenBLAS uses the `_64_`
/// ILP64 variant with 64-bit integers.
const TpsvFn = *const fn (
    [*c]const u8, // uplo = "L"/"U"
    [*c]const u8, // trans = "N"/"T"
    [*c]const u8, // diag = "U"/"N"
    [*c]const i32, // n
    ?[*]const Real, // AP (packed triangular storage)
    ?[*]Real, // X
    [*c]const i32, // incx
) callconv(.c) void;

const TpsvFn64 = *const fn (
    [*c]const u8,
    [*c]const u8,
    [*c]const u8,
    [*c]const i64,
    ?[*]const Real,
    ?[*]Real,
    [*c]const i64,
) callconv(.c) void;

/// Fortran `d?getrf_` (blocked LU with partial pivoting, column-major). The
/// pivot array is i32 for LP64 BLAS and i64 for ILP64 (Julia's OpenBLAS).
const GetrfFn = *const fn (
    [*c]const i32, // m
    [*c]const i32, // n
    ?[*]Real, // A
    [*c]const i32, // lda
    [*c]i32, // ipiv
    [*c]i32, // info
) callconv(.c) void;

const GetrfFn64 = *const fn (
    [*c]const i64, // m
    [*c]const i64, // n
    ?[*]Real, // A
    [*c]const i64, // lda
    [*c]i64, // ipiv
    [*c]i64, // info
) callconv(.c) void;

/// Fortran `d?geqrf_` (dense Householder QR, column-major).
const GeqrfFn = *const fn (
    [*c]const i32, // m
    [*c]const i32, // n
    ?[*]Real, // A
    [*c]const i32, // lda
    ?[*]Real, // tau
    ?[*]Real, // work
    [*c]const i32, // lwork
    [*c]i32, // info
) callconv(.c) void;

const GeqrfFn64 = *const fn (
    [*c]const i64,
    [*c]const i64,
    ?[*]Real,
    [*c]const i64,
    ?[*]Real,
    ?[*]Real,
    [*c]const i64,
    [*c]i64,
) callconv(.c) void;

/// Fortran `d?ormqr_` (apply Q or Qᵀ to a dense RHS panel, column-major).
const OrmqrFn = *const fn (
    [*c]const u8, // side
    [*c]const u8, // trans
    [*c]const i32, // m
    [*c]const i32, // n
    [*c]const i32, // k
    ?[*]Real, // A
    [*c]const i32, // lda
    ?[*]const Real, // tau
    ?[*]Real, // C
    [*c]const i32, // ldc
    ?[*]Real, // work
    [*c]const i32, // lwork
    [*c]i32, // info
    c_int, // hidden side length
    c_int, // hidden trans length
) callconv(.c) void;

const OrmqrFn64 = *const fn (
    [*c]const u8,
    [*c]const u8,
    [*c]const i64,
    [*c]const i64,
    [*c]const i64,
    ?[*]Real,
    [*c]const i64,
    ?[*]const Real,
    ?[*]Real,
    [*c]const i64,
    ?[*]Real,
    [*c]const i64,
    [*c]i64,
    c_int,
    c_int,
) callconv(.c) void;

/// Fortran `d?geqp3_` (column-pivoted Householder QR, column-major).
const Geqp3Fn = *const fn (
    [*c]const i32, // m
    [*c]const i32, // n
    ?[*]Real, // A
    [*c]const i32, // lda
    [*c]i32, // jpvt
    ?[*]Real, // tau
    ?[*]Real, // work
    [*c]const i32, // lwork
    [*c]i32, // info
) callconv(.c) void;

const Geqp3Fn64 = *const fn (
    [*c]const i64,
    [*c]const i64,
    ?[*]Real,
    [*c]const i64,
    [*c]i64,
    ?[*]Real,
    ?[*]Real,
    [*c]const i64,
    [*c]i64,
) callconv(.c) void;

/// Fortran `d?gesvd_` (real SVD, column-major). Used by the rank-revealing
/// QR minimum-norm solve when `R` is numerically rank deficient.
const GesvdFn = *const fn (
    [*c]const u8, // jobu
    [*c]const u8, // jobvt
    [*c]const i32, // m
    [*c]const i32, // n
    ?[*]Real, // A
    [*c]const i32, // lda
    ?[*]Real, // S
    ?[*]Real, // U
    [*c]const i32, // ldu
    ?[*]Real, // VT
    [*c]const i32, // ldvt
    ?[*]Real, // work
    [*c]const i32, // lwork
    [*c]i32, // info
    c_int, // hidden jobu length
    c_int, // hidden jobvt length
) callconv(.c) void;

const GesvdFn64 = *const fn (
    [*c]const u8,
    [*c]const u8,
    [*c]const i64,
    [*c]const i64,
    ?[*]Real,
    [*c]const i64,
    ?[*]Real,
    ?[*]Real,
    [*c]const i64,
    ?[*]Real,
    [*c]const i64,
    ?[*]Real,
    [*c]const i64,
    [*c]i64,
    c_int,
    c_int,
) callconv(.c) void;

const GemvFn = *const fn (
    i32, // CblasColMajor
    i32, // CblasNoTrans/CblasTrans
    i32, // m
    i32, // n
    Real, // alpha
    ?[*]const Real, // A
    i32, // lda
    ?[*]const Real, // X
    i32, // incX
    Real, // beta
    ?[*]Real, // Y
    i32, // incY
) callconv(.c) void;

const GemvFn64 = *const fn (
    i32,
    i32,
    i64,
    i64,
    Real,
    ?[*]const Real,
    i64,
    ?[*]const Real,
    i64,
    Real,
    ?[*]Real,
    i64,
) callconv(.c) void;

const SymvFn = *const fn (
    i32, // CblasColMajor
    i32, // CblasLower
    i32, // n
    Real, // alpha
    ?[*]const Real, // A
    i32, // lda
    ?[*]const Real, // X
    i32, // incX
    Real, // beta
    ?[*]Real, // Y
    i32, // incY
) callconv(.c) void;

const SymvFn64 = *const fn (
    i32,
    i32,
    i64,
    Real,
    ?[*]const Real,
    i64,
    ?[*]const Real,
    i64,
    Real,
    ?[*]Real,
    i64,
) callconv(.c) void;

const Syr2kFn = *const fn (
    i32, // CblasColMajor
    i32, // CblasLower
    i32, // CblasNoTrans
    i32, // n
    i32, // k
    Real, // alpha
    ?[*]const Real, // A
    i32, // lda
    ?[*]const Real, // B
    i32, // ldb
    Real, // beta
    ?[*]Real, // C
    i32, // ldc
) callconv(.c) void;

const Syr2kFn64 = *const fn (
    i32,
    i32,
    i32,
    i64,
    i64,
    Real,
    ?[*]const Real,
    i64,
    ?[*]const Real,
    i64,
    Real,
    ?[*]Real,
    i64,
) callconv(.c) void;

/// One-shot lazy symbol slot with negative caching: `state` is 0=unresolved,
/// 1=resolving, 2=missing, or the resolved function address. Avoids re-running
/// `dlopen`/`dlsym` on every hot-path call when an ABI is absent (e.g. LP64
/// symbols on Julia's ILP64 OpenBLAS).
var g_ilp64_state = @import("atomic.zig").Value(u8).init(0);

/// Whether the host BLAS/LAPACK (announced by the Julia wrapper) exposes the
/// ILP64 (`_64_`) symbol ABI. Forced false when no announcement is present.
fn hostBlasIlp64() bool {
    const s = g_ilp64_state.load(.acquire);
    if (s != 0) return s == 2;
    const v = std.c.getenv("JABR_BLAS_ILP64") orelse {
        g_ilp64_state.store(1, .release);
        return false;
    };
    const on = v[0] != '0';
    g_ilp64_state.store(if (on) 2 else 1, .release);
    return on;
}

fn FnSlot(comptime T: type) type {
    return struct {
        state: @import("atomic.zig").Value(usize) = @import("atomic.zig").Value(usize).init(0),

        fn get(self: *@This(), name: [:0]const u8) ?T {
            _ = self;
            _ = name;
            return null;
        }
    };
}

var g_cblas_syrk = FnSlot(SyrkFn){};
var g_cblas_syrk64 = FnSlot(SyrkFn64){};
var g_cblas_trsm = FnSlot(TrsmFn){};
var g_cblas_trsm64 = FnSlot(TrsmFn64){};
var g_cblas_gemm = FnSlot(GemmFn){};
var g_cblas_gemm64 = FnSlot(GemmFn64){};
var g_cblas_gemv = FnSlot(GemvFn){};
var g_cblas_gemv64 = FnSlot(GemvFn64){};
var g_cblas_potrf = FnSlot(PotrfFn){};
var g_cblas_potrf64 = FnSlot(PotrfFn64){};
var g_lapack_tpsv = FnSlot(TpsvFn){};
var g_lapack_tpsv64 = FnSlot(TpsvFn64){};
var g_lapack_getrf = FnSlot(GetrfFn){};
var g_lapack_getrf64 = FnSlot(GetrfFn64){};
var g_cblas_symv = FnSlot(SymvFn){};
var g_cblas_symv64 = FnSlot(SymvFn64){};
var g_cblas_syr2k = FnSlot(Syr2kFn){};
var g_cblas_syr2k64 = FnSlot(Syr2kFn64){};
var g_lapack_geqrf = FnSlot(GeqrfFn){};
var g_lapack_geqrf64 = FnSlot(GeqrfFn64){};
var g_lapack_ormqr = FnSlot(OrmqrFn){};
var g_lapack_ormqr64 = FnSlot(OrmqrFn64){};
var g_lapack_geqp3 = FnSlot(Geqp3Fn){};
var g_lapack_geqp3_64 = FnSlot(Geqp3Fn64){};
var g_lapack_gesvd = FnSlot(GesvdFn){};
var g_lapack_gesvd_64 = FnSlot(GesvdFn64){};

const real_tag: [:0]const u8 = if (@sizeOf(Real) == 8) "d" else "s";

var g_no_openblas_state = @import("atomic.zig").Value(u8).init(0);

fn noOpenblas() bool {
    // Jabr sparse factorizations must never call the host BLAS/LAPACK: the
    // native blas3 kernels below handle every dense front.
    return true;
}

var g_blas_gate_state = @import("atomic.zig").Value(u8).init(0);

/// `JABR_BLAS_GATE=0` forces the OpenBLAS fast paths below the size
/// gates (measurement knob); any other value keeps the measured gates.
fn blasGateOn() bool {
    const s = g_blas_gate_state.load(.acquire);
    if (s != 0) return s == 1;
    const g = std.c.getenv("JABR_BLAS_GATE") orelse "1";
    const on = g[0] != '0';
    g_blas_gate_state.store(if (on) 1 else 2, .release);
    return on;
}

fn cblasSyrkFn() ?SyrkFn {
    return g_cblas_syrk.get("cblas_" ++ real_tag ++ "syrk");
}

fn cblasSyrk64Fn() ?SyrkFn64 {
    return g_cblas_syrk64.get("cblas_" ++ real_tag ++ "syrk64_");
}

fn cblasTrsmFn() ?TrsmFn {
    return g_cblas_trsm.get("cblas_" ++ real_tag ++ "trsm");
}

fn cblasTrsm64Fn() ?TrsmFn64 {
    return g_cblas_trsm64.get("cblas_" ++ real_tag ++ "trsm64_");
}

fn cblasGemmFn() ?GemmFn {
    return g_cblas_gemm.get("cblas_" ++ real_tag ++ "gemm");
}

fn cblasGemm64Fn() ?GemmFn64 {
    return g_cblas_gemm64.get("cblas_" ++ real_tag ++ "gemm64_");
}

fn cblasGemvFn() ?GemvFn {
    return g_cblas_gemv.get("cblas_" ++ real_tag ++ "gemv");
}

fn cblasGemv64Fn() ?GemvFn64 {
    return g_cblas_gemv64.get("cblas_" ++ real_tag ++ "gemv64_");
}

fn cblasPotrfFn() ?PotrfFn {
    return g_cblas_potrf.get(real_tag ++ "potrf_");
}

fn cblasPotrf64Fn() ?PotrfFn64 {
    return g_cblas_potrf64.get(real_tag ++ "potrf_64_");
}

fn lapackTpsvFn() ?TpsvFn {
    return g_lapack_tpsv.get(real_tag ++ "tpsv_");
}

fn lapackTpsv64Fn() ?TpsvFn64 {
    return g_lapack_tpsv64.get(real_tag ++ "tpsv_64_");
}

fn lapackGetrfFn() ?GetrfFn {
    return g_lapack_getrf.get(real_tag ++ "getrf_");
}

fn lapackGetrf64Fn() ?GetrfFn64 {
    return g_lapack_getrf64.get(real_tag ++ "getrf_64_");
}

fn cblasSymvFn() ?SymvFn {
    return g_cblas_symv.get("cblas_" ++ real_tag ++ "symv");
}

fn cblasSymv64Fn() ?SymvFn64 {
    return g_cblas_symv64.get("cblas_" ++ real_tag ++ "symv64_");
}

fn cblasSyr2kFn() ?Syr2kFn {
    return g_cblas_syr2k.get("cblas_" ++ real_tag ++ "syr2k");
}

fn cblasSyr2k64Fn() ?Syr2kFn64 {
    return g_cblas_syr2k64.get("cblas_" ++ real_tag ++ "syr2k64_");
}
fn lapackGeqrfFn() ?GeqrfFn {
    return g_lapack_geqrf.get(real_tag ++ "geqrf_");
}

fn lapackGeqrf64Fn() ?GeqrfFn64 {
    return g_lapack_geqrf64.get(real_tag ++ "geqrf_64_");
}

fn lapackOrmqrFn() ?OrmqrFn {
    return g_lapack_ormqr.get(real_tag ++ "ormqr_");
}

fn lapackOrmqr64Fn() ?OrmqrFn64 {
    return g_lapack_ormqr64.get(real_tag ++ "ormqr_64_");
}

fn lapackGeqp3Fn() ?Geqp3Fn {
    return g_lapack_geqp3.get(real_tag ++ "geqp3_");
}

fn lapackGeqp364Fn() ?Geqp3Fn64 {
    return g_lapack_geqp3_64.get(real_tag ++ "geqp3_64_");
}

fn lapackGesvdFn() ?GesvdFn {
    return g_lapack_gesvd.get(real_tag ++ "gesvd_");
}

fn lapackGesvd64Fn() ?GesvdFn64 {
    return g_lapack_gesvd_64.get(real_tag ++ "gesvd_64_");
}

/// Ungated OpenBLAS `C -= alpha·A·Aᵀ` (lower, column-major, both `ld`s
/// caller-owned) via the dual-ABI resolvers; `false` when unavailable. Used
/// by the blocked backend's pack-then-scatter paths, whose operands are
/// already gathered contiguously.
pub fn trySyrkDirect(
    len: usize,
    k: usize,
    alpha: Real,
    a: []const Real,
    lda: usize,
    c: []Real,
    ldc: usize,
) bool {
    const fn32 = cblasSyrkFn();
    const fn64 = cblasSyrk64Fn();
    if (fn32 == null and fn64 == null) return false;
    const work: u128 = @as(u128, len) * @as(u128, len) * @as(u128, k) / 2;
    var hg = host_blas.guard(.syrk, work);
    defer hg.end();
    if (fn32) |sy| {
        sy(102, 122, 111, @intCast(len), @intCast(k), alpha, @ptrCast(a.ptr), @intCast(lda), 1, @ptrCast(c.ptr), @intCast(ldc));
        return true;
    }
    if (fn64) |sy| {
        sy(102, 122, 111, @intCast(len), @intCast(k), alpha, @ptrCast(a.ptr), @intCast(lda), 1, @ptrCast(c.ptr), @intCast(ldc));
        return true;
    }
    return false;
}

/// Host `C <- alpha·A·Aᵀ` on the lower triangle with `beta = 0` (no
/// pre-zeroing), column-major `A` (`m×k`, `lda`) and `C` (`m×m`, `ldc`).
pub fn trySyrkLowerZero(
    len: usize,
    k: usize,
    alpha: Real,
    a: []const Real,
    lda: usize,
    c: []Real,
    ldc: usize,
) bool {
    if (len == 0 or k == 0) return true;
    const fn32 = cblasSyrkFn();
    const fn64 = cblasSyrk64Fn();
    if (fn32 == null and fn64 == null) return false;
    const work: u128 = @as(u128, len) * @as(u128, len) * @as(u128, k) / 2;
    var hg = host_blas.guard(.syrk, work);
    defer hg.end();
    if (fn32) |sy| {
        sy(102, 122, 111, @intCast(len), @intCast(k), alpha, @ptrCast(a.ptr), @intCast(lda), 0, @ptrCast(c.ptr), @intCast(ldc));
        return true;
    }
    if (fn64) |sy| {
        sy(102, 122, 111, @intCast(len), @intCast(k), alpha, @ptrCast(a.ptr), @intCast(lda), 0, @ptrCast(c.ptr), @intCast(ldc));
        return true;
    }
    return false;
}

/// Ungated OpenBLAS `C -= alpha·A·Bᵀ` (column-major) via the dual-ABI
/// resolvers; `false` when unavailable.
pub fn tryGemmNtDirect(
    len_r: usize,
    len_c: usize,
    k: usize,
    alpha: Real,
    a: []const Real,
    lda: usize,
    b: []const Real,
    ldb: usize,
    c: []Real,
    ldc: usize,
) bool {
    const fn32 = cblasGemmFn();
    const fn64 = cblasGemm64Fn();
    if (fn32 == null and fn64 == null) return false;
    const work: u128 = @as(u128, len_r) * @as(u128, len_c) * @as(u128, k);
    var hg = host_blas.guard(.gemm, work);
    defer hg.end();
    if (fn32) |ge| {
        ge(102, 111, 112, @intCast(len_r), @intCast(len_c), @intCast(k), alpha, @ptrCast(a.ptr), @intCast(lda), @ptrCast(b.ptr), @intCast(ldb), 1, @ptrCast(c.ptr), @intCast(ldc));
        return true;
    }
    if (fn64) |ge| {
        ge(102, 111, 112, @intCast(len_r), @intCast(len_c), @intCast(k), alpha, @ptrCast(a.ptr), @intCast(lda), @ptrCast(b.ptr), @intCast(ldb), 1, @ptrCast(c.ptr), @intCast(ldc));
        return true;
    }
    return false;
}

/// Row-major OpenBLAS GEMM (`C = alpha·op(A)·op(B) + beta·C`) when the host
/// exposes cblas. `trans_b` selects `op(B)=B` or `Bᵀ`; `A` is never transposed.
/// Used by the supernodal QR compact-WY updates, whose row-major front views
/// otherwise fall back to the pure-Zig packing GEMM. Returns false when no
/// host BLAS is available.
pub fn tryGemmRowMajor(
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: Real,
    a: []const Real,
    lda: usize,
    b: []const Real,
    ldb: usize,
    beta: Real,
    c: []Real,
    ldc: usize,
) bool {
    if (m == 0 or n == 0) return false;
    const trans_code: i32 = if (trans_b) 112 else 111;
    const fn32 = cblasGemmFn();
    const fn64 = cblasGemm64Fn();
    if (fn32 == null and fn64 == null) return false;
    const work: u128 = @as(u128, m) * @as(u128, n) * @as(u128, k);
    var hg = host_blas.guard(.gemm, work);
    defer hg.end();
    if (fn32) |ge| {
        ge(101, 111, trans_code, @intCast(m), @intCast(n), @intCast(k), alpha, @ptrCast(a.ptr), @intCast(lda), @ptrCast(b.ptr), @intCast(ldb), beta, @ptrCast(c.ptr), @intCast(ldc));
        return true;
    }
    if (fn64) |ge| {
        ge(101, 111, trans_code, @intCast(m), @intCast(n), @intCast(k), alpha, @ptrCast(a.ptr), @intCast(lda), @ptrCast(b.ptr), @intCast(ldb), beta, @ptrCast(c.ptr), @intCast(ldc));
        return true;
    }
    return false;
}

/// Host OpenBLAS rectangular `C = alpha·A·Bᵀ` (column-major, `beta = 0`)
/// when available; returns false without touching `c` otherwise. Used for the
/// weighted LDLᵀ Schur update (`W = Doff · D` passed as `A`).
pub fn hostGemmAvailable() bool {
    return cblasGemmFn() != null or cblasGemm64Fn() != null;
}

pub fn tryGemmNtUpdate(
    a: []const Real,
    lda: usize,
    b: []const Real,
    ldb: usize,
    c: []Real,
    ldc: usize,
    m: usize,
    n: usize,
    k: usize,
    alpha: Real,
    beta: Real,
) bool {
    if (m == 0 or n == 0 or k == 0) return true;
    const fn32 = cblasGemmFn();
    const fn64 = cblasGemm64Fn();
    if (fn32 == null and fn64 == null) return false;
    const work: u128 = @as(u128, m) * @as(u128, n) * @as(u128, k);
    var hg = host_blas.guard(.gemm, work);
    defer hg.end();
    if (fn32) |ge| {
        ge(102, 111, 112, @intCast(m), @intCast(n), @intCast(k), alpha, @ptrCast(a.ptr), @intCast(lda), @ptrCast(b.ptr), @intCast(ldb), beta, @ptrCast(c.ptr), @intCast(ldc));
        return true;
    }
    if (fn64) |ge| {
        ge(102, 111, 112, @intCast(m), @intCast(n), @intCast(k), alpha, @ptrCast(a.ptr), @intCast(lda), @ptrCast(b.ptr), @intCast(ldb), beta, @ptrCast(c.ptr), @intCast(ldc));
        return true;
    }
    return false;
}

pub fn tryGemmNtZero(
    a: []const Real,
    lda: usize,
    b: []const Real,
    ldb: usize,
    c: []Real,
    ldc: usize,
    m: usize,
    n: usize,
    k: usize,
    alpha: Real,
) bool {
    return tryGemmNtUpdate(a, lda, b, ldb, c, ldc, m, n, k, alpha, 0);
}

/// Host LAPACK dense LU availability and ABI selector for structured sparse LU
/// frontals (`_tall_lu!`).
pub fn lapackLuAvailable() bool {
    return lapackGetrfFn() != null or lapackGetrf64Fn() != null;
}

pub fn hostTallLuAvailable() bool {
    if (!lapackLuAvailable()) return false;
    const has_trsm = cblasTrsmFn() != null or cblasTrsm64Fn() != null;
    const has_gemm = cblasGemmFn() != null or cblasGemm64Fn() != null;
    return has_trsm and has_gemm;
}

pub fn hostBlasIsIlp64() bool {
    return hostBlasIlp64();
}

/// Whether a host LAPACK packed triangular solve (`?tpsv_`) is available.
pub fn hostTpsvAvailable() bool {
    return lapackTpsvFn() != null or lapackTpsv64Fn() != null;
}

/// Solve a packed triangular system in place: `op(A) x = x` using host LAPACK
/// `?tpsv_`. `ap` is the column-major packed triangle (`uplo = 'L'` stores
/// columns with rows j..n; `uplo = 'U'` stores rows 1..j). Returns false only
/// when no host symbol is available or the arguments are out of range (without
/// touching `x`).
pub fn tryTpsv(
    uplo: u8,
    trans: u8,
    diag: u8,
    n: usize,
    ap: []const Real,
    x: []Real,
    incx: usize,
) bool {
    if (n == 0) return true;
    const nnz_tri: usize = n * (n + 1) / 2;
    if (ap.len < nnz_tri or x.len < 1 + (n - 1) * incx) return false;
    var up_buf = [2]u8{ uplo, 0 };
    var tr_buf = [2]u8{ trans, 0 };
    var dg_buf = [2]u8{ diag, 0 };
    const fn32 = lapackTpsvFn();
    const fn64 = lapackTpsv64Fn();
    if (fn32 == null and fn64 == null) return false;
    const work: u128 = @as(u128, n) * @as(u128, n) / 2;
    var hg = host_blas.guard(.tpsv, work);
    defer hg.end();
    if (fn32) |f| {
        if (n > std.math.maxInt(i32) or incx > std.math.maxInt(i32)) return false;
        var nv: i32 = @intCast(n);
        var iv: i32 = @intCast(incx);
        f(@ptrCast(&up_buf), @ptrCast(&tr_buf), @ptrCast(&dg_buf), &nv, ap.ptr, x.ptr, &iv);
        return true;
    }
    if (fn64) |f| {
        if (n > std.math.maxInt(i64) or incx > std.math.maxInt(i64)) return false;
        var nv: i64 = @intCast(n);
        var iv: i64 = @intCast(incx);
        f(@ptrCast(&up_buf), @ptrCast(&tr_buf), @ptrCast(&dg_buf), &nv, ap.ptr, x.ptr, &iv);
        return true;
    }
    return false;
}

/// Host LAPACK lower Cholesky (`?potrf_`, column-major, leading dim `lda`).
/// Returns true when a host LAPACK symbol handled the call; on a non-positive
/// pivot `pivot_local` receives the 1-based failing index and it still returns
/// true (the caller decides whether `check` throws). Returns false without
/// touching `a` only when no host symbol is available.
pub fn tryPotrfLower(a: []Real, n: usize, lda: usize, pivot_local: ?*usize) bool {
    if (pivot_local) |pk| pk.* = 0;
    const uplo: [:0]const u8 = "L";
    const fn32 = cblasPotrfFn();
    const fn64 = cblasPotrf64Fn();
    if (fn32 == null and fn64 == null) return false;
    const work: u128 = @as(u128, n) * @as(u128, n) * @as(u128, n) / 6;
    var hg = host_blas.guard(.potrf, work);
    defer hg.end();
    if (fn32) |pf| {
        var info: i32 = 0;
        var n32: i32 = @intCast(n);
        var lda32: i32 = @intCast(lda);
        pf(uplo.ptr, &n32, @ptrCast(a.ptr), &lda32, &info);
        if (info > 0) {
            if (pivot_local) |pk| pk.* = @intCast(info);
        }
        return info >= 0;
    }
    if (fn64) |pf| {
        var info: i64 = 0;
        var n64: i64 = @intCast(n);
        var lda64: i64 = @intCast(lda);
        pf(uplo.ptr, &n64, @ptrCast(a.ptr), &lda64, &info);
        if (info > 0) {
            if (pivot_local) |pk| pk.* = @intCast(info);
        }
        return info >= 0;
    }
    return false;
}

/// Whether every diagonal entry of a `w×w` column-major lower block is
/// positive and finite. Cheap screen used before attempting an SPD
/// `potrf` conversion of an LDLT diagonal block; indefinite/KKT blocks fail
/// immediately instead of paying a doomed factorization.
pub fn lowerDiagPositive(d: []const Real, w: usize) bool {
    var j: usize = 0;
    while (j < w) : (j += 1) {
        const v = d[j * w + j];
        if (!(v > 0) or !std.math.isFinite(v)) return false;
    }
    return true;
}

/// Convert an in-place lower Cholesky factor (`L`, diagonal `sqrt(D)`) of a
/// `w×w` column-major block into the packed LDLT form: replace the diagonal by
/// `D_j = L_jj²` and scale the strict lower part of column `j` by `1/L_jj`.
pub fn potrfToLdltLower(d: []Real, w: usize) void {
    var j: usize = 0;
    while (j < w) : (j += 1) {
        const diag = d[j * w + j];
        d[j * w + j] = diag * diag;
        if (j + 1 >= w) continue;
        const dinv = 1.0 / diag;
        const col = d[j * w + j + 1 .. j * w + w];
        for (col) |*v| v.* *= dinv;
    }
}

/// Try host LAPACK lower Cholesky on `d`, restoring `d` from `backup` on a
/// non-positive pivot or unavailable host symbol, and convert to packed LDLT
/// on success. `backup` must hold at least `w²` reals.
pub fn tryPotrfToLdltLower(backup: []Real, d: []Real, w: usize) bool {
    if (w == 0 or backup.len < w * w or !lowerDiagPositive(d, w)) return false;
    @memcpy(backup[0 .. w * w], d[0 .. w * w]);
    var piv: usize = 0;
    if (!tryPotrfLower(d, w, w, &piv)) {
        @memcpy(d[0 .. w * w], backup[0 .. w * w]);
        return false;
    }
    if (piv != 0) {
        @memcpy(d[0 .. w * w], backup[0 .. w * w]);
        return false;
    }
    potrfToLdltLower(d, w);
    return true;
}

pub fn tryGetrf32(a: []Real, m: usize, n: usize, lda: usize, ipiv: []i32) bool {
    const info = getrf32Info(a, m, n, lda, ipiv) orelse return false;
    return info == 0;
}

pub fn getrf32Info(a: []Real, m: usize, n: usize, lda: usize, ipiv: []i32) ?i32 {
    const f = lapackGetrfFn() orelse return null;
    if (ipiv.len < n) return null;
    const work: u128 = @as(u128, m) * @as(u128, n) * @as(u128, @min(m, n)) / 3;
    var hg = host_blas.guard(.getrf, work);
    defer hg.end();
    var mm: i32 = @intCast(m);
    var nn: i32 = @intCast(n);
    var ld: i32 = @intCast(lda);
    var info: i32 = 0;
    f(&mm, &nn, @ptrCast(a.ptr), &ld, @ptrCast(ipiv.ptr), &info);
    return info;
}

pub fn tryGetrf64(a: []Real, m: usize, n: usize, lda: usize, ipiv: []i64) bool {
    const info = getrf64Info(a, m, n, lda, ipiv) orelse return false;
    return info == 0;
}

pub fn getrf64Info(a: []Real, m: usize, n: usize, lda: usize, ipiv: []i64) ?i64 {
    const f = lapackGetrf64Fn() orelse return null;
    if (ipiv.len < n) return null;
    const work: u128 = @as(u128, m) * @as(u128, n) * @as(u128, @min(m, n)) / 3;
    var hg = host_blas.guard(.getrf, work);
    defer hg.end();
    var mm: i64 = @intCast(m);
    var nn: i64 = @intCast(n);
    var ld: i64 = @intCast(lda);
    var info: i64 = 0;
    f(&mm, &nn, @ptrCast(a.ptr), &ld, @ptrCast(ipiv.ptr), &info);
    return info;
}

/// Host cblas `y = alpha·op(A)·x + beta·y` for a column-major `m×n` `A`.
/// Returns false (without touching `y`) when no host BLAS is exposed.
pub fn tryGemvCol(
    trans: bool,
    m: usize,
    n: usize,
    alpha: Real,
    a: []const Real,
    lda: usize,
    x: []const Real,
    incx: usize,
    beta: Real,
    y: []Real,
    incy: usize,
) bool {
    if (m == 0 or n == 0) return true;
    const tr: i32 = if (trans) 112 else 111;
    const fn32 = cblasGemvFn();
    const fn64 = cblasGemv64Fn();
    if (fn32 == null and fn64 == null) return false;
    const work: u128 = @as(u128, m) * @as(u128, n) * 2;
    var hg = host_blas.guard(.gemv, work);
    defer hg.end();
    if (fn32) |gv| {
        gv(102, tr, @intCast(m), @intCast(n), alpha, @ptrCast(a.ptr), @intCast(lda), @ptrCast(x.ptr), @intCast(incx), beta, @ptrCast(y.ptr), @intCast(incy));
        return true;
    }
    if (fn64) |gv| {
        gv(102, tr, @intCast(m), @intCast(n), alpha, @ptrCast(a.ptr), @intCast(lda), @ptrCast(x.ptr), @intCast(incx), beta, @ptrCast(y.ptr), @intCast(incy));
        return true;
    }
    return false;
}

/// Column-major `C = alpha·op(A)·op(B) + beta·C` via host cblas.
pub fn tryGemmCol(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: Real,
    a: []const Real,
    lda: usize,
    b: []const Real,
    ldb: usize,
    beta: Real,
    c: []Real,
    ldc: usize,
) bool {
    if (m == 0 or n == 0) return true;
    const ta: i32 = if (trans_a) 112 else 111;
    const tb: i32 = if (trans_b) 112 else 111;
    const fn32 = cblasGemmFn();
    const fn64 = cblasGemm64Fn();
    if (fn32 == null and fn64 == null) return false;
    const work: u128 = @as(u128, m) * @as(u128, n) * @as(u128, k);
    var hg = host_blas.guard(.gemm, work);
    defer hg.end();
    if (fn32) |ge| {
        ge(102, ta, tb, @intCast(m), @intCast(n), @intCast(k), alpha, @ptrCast(a.ptr), @intCast(lda), @ptrCast(b.ptr), @intCast(ldb), beta, @ptrCast(c.ptr), @intCast(ldc));
        return true;
    }
    if (fn64) |ge| {
        ge(102, ta, tb, @intCast(m), @intCast(n), @intCast(k), alpha, @ptrCast(a.ptr), @intCast(lda), @ptrCast(b.ptr), @intCast(ldb), beta, @ptrCast(c.ptr), @intCast(ldc));
        return true;
    }
    return false;
}

/// Column-major triangular solve (`?trsm`) via host cblas.
pub fn tryTrsmCol(
    left: bool,
    lower: bool,
    trans: bool,
    unit_diag: bool,
    m: usize,
    n: usize,
    alpha: Real,
    a: []const Real,
    lda: usize,
    b: []Real,
    ldb: usize,
) bool {
    if (m == 0 or n == 0) return true;
    const side: i32 = if (left) 141 else 142;
    const uplo: i32 = if (lower) 122 else 121;
    const tr: i32 = if (trans) 112 else 111;
    const diag: i32 = if (unit_diag) 132 else 131;
    const fn32 = cblasTrsmFn();
    const fn64 = cblasTrsm64Fn();
    if (fn32 == null and fn64 == null) return false;
    const tri = if (left) m else n;
    const work: u128 = @as(u128, m) * @as(u128, n) * @as(u128, tri) / 2;
    var hg = host_blas.guard(.trsm, work);
    defer hg.end();
    if (fn32) |ts| {
        ts(102, side, uplo, tr, diag, @intCast(m), @intCast(n), alpha, @ptrCast(a.ptr), @intCast(lda), @ptrCast(b.ptr), @intCast(ldb));
        return true;
    }
    if (fn64) |ts| {
        ts(102, side, uplo, tr, diag, @intCast(m), @intCast(n), alpha, @ptrCast(a.ptr), @intCast(lda), @ptrCast(b.ptr), @intCast(ldb));
        return true;
    }
    return false;
}

/// Host LAPACK column-pivoted QP3 (`geqp3`) availability.
pub fn lapackQrPivotAvailable() bool {
    return lapackGeqp3Fn() != null or lapackGeqp364Fn() != null;
}

/// Run host LAPACK `geqp3` on a column-major `m x n` matrix `a` with leading
/// dimension `lda`. `jpvt32`/`jpvt64` must have length `n`; only the array
/// matching the host BLAS ABI is used (caller initializes the chosen one to
/// `1..n`). Returns false when the symbol is unavailable.
pub fn tryGeqp3_32(a: []Real, m: usize, n: usize, lda: usize, jpvt: []i32, tau: []Real, work: []Real) bool {
    const f = lapackGeqp3Fn() orelse return false;
    if (jpvt.len < n or tau.len < n) return false;
    const qwork: u128 = @as(u128, m) * @as(u128, n) * @as(u128, @min(m, n));
    var hg = host_blas.guard(.geqp3, qwork);
    defer hg.end();
    var mm: i32 = @intCast(m);
    var nn: i32 = @intCast(n);
    var ld: i32 = @intCast(lda);
    var lw: i32 = @intCast(@max(work.len, 1));
    var info: i32 = 0;
    var dummy: [1]Real = .{0};
    const wp: [*]Real = if (work.len > 0) work.ptr else &dummy;
    f(&mm, &nn, @ptrCast(a.ptr), &ld, @ptrCast(jpvt.ptr), @ptrCast(tau.ptr), wp, &lw, &info);
    return info == 0;
}

pub fn tryGeqp3_64(a: []Real, m: usize, n: usize, lda: usize, jpvt: []i64, tau: []Real, work: []Real) bool {
    const f = lapackGeqp364Fn() orelse return false;
    if (jpvt.len < n or tau.len < n) return false;
    const qwork: u128 = @as(u128, m) * @as(u128, n) * @as(u128, @min(m, n));
    var hg = host_blas.guard(.geqp3, qwork);
    defer hg.end();
    var mm: i64 = @intCast(m);
    var nn: i64 = @intCast(n);
    var ld: i64 = @intCast(lda);
    var lw: i64 = @intCast(@max(work.len, 1));
    var info: i64 = 0;
    var dummy: [1]Real = .{0};
    const wp: [*]Real = if (work.len > 0) work.ptr else &dummy;
    f(&mm, &nn, @ptrCast(a.ptr), &ld, @ptrCast(jpvt.ptr), @ptrCast(tau.ptr), wp, &lw, &info);
    return info == 0;
}

/// One-sided Jacobi SVD minimum-norm solve `out = pinv(A) y` for a real
/// `n x n` column-major matrix `a` and tolerance `rtol` (threshold relative to
/// the largest singular value). Clean-room fallback when host LAPACK `gesvd`
/// is unavailable; `a` is not modified.
fn jacobiPinvSolve(allocator: std.mem.Allocator, a: []const Real, n: usize, rtol: Real, y: []const Real, out: []Real) !void {
    const b = try allocator.alloc(Real, n * n);
    defer allocator.free(b);
    @memcpy(b, a);
    const v = try allocator.alloc(Real, n * n);
    defer allocator.free(v);
    @memset(v, 0);
    for (0..n) |i| v[i + i * n] = 1;
    const eps = std.math.floatEps(Real);
    var sweep: usize = 0;
    while (sweep < 100) : (sweep += 1) {
        var rotated = false;
        var p: usize = 0;
        while (p < n) : (p += 1) {
            var q = p + 1;
            while (q < n) : (q += 1) {
                var alpha: Real = 0;
                var beta: Real = 0;
                var gamma: Real = 0;
                for (0..n) |i| {
                    const bp = b[i + p * n];
                    const bq = b[i + q * n];
                    alpha += bp * bp;
                    beta += bq * bq;
                    gamma += bp * bq;
                }
                if (gamma == 0 or alpha == 0 or beta == 0) continue;
                const scale = @sqrt(alpha * beta);
                if (@abs(gamma) <= eps * scale * 4) continue;
                rotated = true;
                const tau = (beta - alpha) / (2 * gamma);
                const t = (if (tau >= 0) @as(Real, 1) else @as(Real, -1)) /
                    (@abs(tau) + @sqrt(1 + tau * tau));
                const c = 1 / @sqrt(1 + t * t);
                const sn = c * t;
                for (0..n) |i| {
                    const bp = b[i + p * n];
                    const bq = b[i + q * n];
                    b[i + p * n] = c * bp - sn * bq;
                    b[i + q * n] = sn * bp + c * bq;
                    const vp = v[i + p * n];
                    const vq = v[i + q * n];
                    v[i + p * n] = c * vp - sn * vq;
                    v[i + q * n] = sn * vp + c * vq;
                }
            }
        }
        if (!rotated) break;
    }
    var smax: Real = 0;
    const sigma = try allocator.alloc(Real, n);
    defer allocator.free(sigma);
    for (0..n) |j| {
        var s2: Real = 0;
        for (0..n) |i| s2 += b[i + j * n] * b[i + j * n];
        sigma[j] = @sqrt(s2);
        if (sigma[j] > smax) smax = sigma[j];
    }
    const th = if (rtol > 0) rtol * smax else 0;
    @memset(out, 0);
    for (0..n) |j| {
        const sj = sigma[j];
        if (sj == 0 or sj <= th) continue;
        var dot: Real = 0;
        for (0..n) |i| dot += b[i + j * n] * y[i];
        const coeff = dot / (sj * sj);
        for (0..n) |i| out[i] += v[i + j * n] * coeff;
    }
}

/// Minimum-norm pseudoinverse solve `out = pinv(A) y` for a real `n x n`
/// column-major matrix `a` using host LAPACK SVD when available, else the
/// one-sided Jacobi fallback. Threshold is `rtol * sigma_max` (rtol <= 0 uses
/// exact positivity, matching the Julia `_pinv_from_svd`). `a` is not modified.
pub fn densePinvSolve(
    allocator: std.mem.Allocator,
    a: []const Real,
    n: usize,
    rtol: Real,
    y: []const Real,
    out: []Real,
) !void {
    if (n == 0) return;
    if (lapackGesvdFn() != null or lapackGesvd64Fn() != null) {
        const ac = try allocator.alloc(Real, n * n);
        defer allocator.free(ac);
        @memcpy(ac, a);
        const s = try allocator.alloc(Real, n);
        defer allocator.free(s);
        const u = try allocator.alloc(Real, n * n);
        defer allocator.free(u);
        const vt = try allocator.alloc(Real, n * n);
        defer allocator.free(vt);
        const jobu = "A";
        const jobvt = "A";
        var ok = false;
        if (lapackGesvdFn()) |f| {
            var nn: i32 = @intCast(n);
            var ld: i32 = @intCast(n);
            var info: i32 = 0;
            var lwork: i32 = -1;
            var wq: [1]Real = .{0};
            f(jobu.ptr, jobvt.ptr, &nn, &nn, @ptrCast(ac.ptr), &ld, @ptrCast(s.ptr), @ptrCast(u.ptr), &ld, @ptrCast(vt.ptr), &ld, wq[0..].ptr, &lwork, &info, 1, 1);
            if (info == 0) {
                const lw: usize = @max(1, @as(usize, @intFromFloat(@max(wq[0], 1))));
                const work = try allocator.alloc(Real, lw);
                defer allocator.free(work);
                lwork = @intCast(lw);
                f(jobu.ptr, jobvt.ptr, &nn, &nn, @ptrCast(ac.ptr), &ld, @ptrCast(s.ptr), @ptrCast(u.ptr), &ld, @ptrCast(vt.ptr), &ld, @ptrCast(work.ptr), &lwork, &info, 1, 1);
                ok = info == 0;
            }
        } else if (lapackGesvd64Fn()) |f| {
            var nn: i64 = @intCast(n);
            var ld: i64 = @intCast(n);
            var info: i64 = 0;
            var lwork: i64 = -1;
            var wq: [1]Real = .{0};
            f(jobu.ptr, jobvt.ptr, &nn, &nn, @ptrCast(ac.ptr), &ld, @ptrCast(s.ptr), @ptrCast(u.ptr), &ld, @ptrCast(vt.ptr), &ld, wq[0..].ptr, &lwork, &info, 1, 1);
            if (info == 0) {
                const lw: usize = @max(1, @as(usize, @intFromFloat(@max(wq[0], 1))));
                const work = try allocator.alloc(Real, lw);
                defer allocator.free(work);
                lwork = @intCast(lw);
                f(jobu.ptr, jobvt.ptr, &nn, &nn, @ptrCast(ac.ptr), &ld, @ptrCast(s.ptr), @ptrCast(u.ptr), &ld, @ptrCast(vt.ptr), &ld, @ptrCast(work.ptr), &lwork, &info, 1, 1);
                ok = info == 0;
            }
        }
        if (ok) {
            const smax = if (n > 0) s[0] else 0;
            const th = if (rtol > 0) rtol * smax else 0;
            const coeff = try allocator.alloc(Real, n);
            defer allocator.free(coeff);
            for (0..n) |j| {
                if (s[j] == 0 or s[j] <= th) {
                    coeff[j] = 0;
                } else {
                    var dot: Real = 0;
                    for (0..n) |i| dot += u[i + j * n] * y[i];
                    coeff[j] = dot / s[j];
                }
            }
            for (0..n) |i| {
                var acc: Real = 0;
                for (0..n) |j| acc += vt[j + i * n] * coeff[j];
                out[i] = acc;
            }
            return;
        }
    }
    try jacobiPinvSolve(allocator, a, n, rtol, y, out);
}

/// Host LAPACK blocked Householder QR (`geqrf`) on a column-major `m×n`
/// front with leading dimension `lda`; `tau` has length `n` and `work` is the
/// caller-owned workspace. Returns false when the host LAPACK symbols are
/// unavailable (the caller then uses the pure-Zig compact-WY path).
pub fn lapackQrAvailable() bool {
    return (lapackGeqrfFn() != null or lapackGeqrf64Fn() != null) and
        (lapackOrmqrFn() != null or lapackOrmqr64Fn() != null);
}

pub fn tryGeqrf(
    a: []Real,
    m: usize,
    n: usize,
    lda: usize,
    tau: []Real,
    work: []Real,
) bool {
    if (m == 0 or n == 0) return true;
    const fn32 = lapackGeqrfFn();
    const fn64 = lapackGeqrf64Fn();
    if (fn32 == null and fn64 == null) return false;
    const qwork: u128 = @as(u128, m) * @as(u128, n) * @as(u128, @min(m, n));
    var hg = host_blas.guard(.geqrf, qwork);
    defer hg.end();
    if (fn32) |f| {
        var mm: i32 = @intCast(m);
        var nn: i32 = @intCast(n);
        var ld: i32 = @intCast(lda);
        var lw: i32 = @intCast(work.len);
        var info: i32 = 0;
        f(&mm, &nn, @ptrCast(a.ptr), &ld, @ptrCast(tau.ptr), @ptrCast(work.ptr), &lw, &info);
        return info == 0;
    }
    if (fn64) |f| {
        var mm: i64 = @intCast(m);
        var nn: i64 = @intCast(n);
        var ld: i64 = @intCast(lda);
        var lw: i64 = @intCast(work.len);
        var info: i64 = 0;
        f(&mm, &nn, @ptrCast(a.ptr), &ld, @ptrCast(tau.ptr), @ptrCast(work.ptr), &lw, &info);
        return info == 0;
    }
    return false;
}

/// Host LAPACK `ormqr` applying `Q` (`trans = false`) or `Qᵀ` (`trans = true`)
/// from the left to a column-major `m×n` panel `c` using the `geqrf` reflectors
/// in `a` (`m×k`, leading `lda`) and `tau` (length `k`).
pub fn tryOrmqr(
    trans: bool,
    m: usize,
    n: usize,
    k: usize,
    a: []Real,
    lda: usize,
    tau: []const Real,
    c: []Real,
    ldc: usize,
    work: []Real,
) bool {
    if (m == 0 or n == 0 or k == 0) return true;
    const side: [*c]const u8 = "L";
    const tr: [*c]const u8 = if (trans) "T" else "N";
    const fn32 = lapackOrmqrFn();
    const fn64 = lapackOrmqr64Fn();
    if (fn32 == null and fn64 == null) return false;
    const omwork: u128 = @as(u128, m) * @as(u128, n) * @as(u128, k);
    var hg = host_blas.guard(.ormqr, omwork);
    defer hg.end();
    if (fn32) |f| {
        var mm: i32 = @intCast(m);
        var nn: i32 = @intCast(n);
        var kk: i32 = @intCast(k);
        var ld: i32 = @intCast(lda);
        var ldc32: i32 = @intCast(ldc);
        var lw: i32 = @intCast(work.len);
        var info: i32 = 0;
        f(side, tr, &mm, &nn, &kk, @ptrCast(a.ptr), &ld, @ptrCast(tau.ptr), @ptrCast(c.ptr), &ldc32, @ptrCast(work.ptr), &lw, &info, 1, 1);
        return info == 0;
    }
    if (fn64) |f| {
        var mm: i64 = @intCast(m);
        var nn: i64 = @intCast(n);
        var kk: i64 = @intCast(k);
        var ld: i64 = @intCast(lda);
        var ldc64: i64 = @intCast(ldc);
        var lw: i64 = @intCast(work.len);
        var info: i64 = 0;
        f(side, tr, &mm, &nn, &kk, @ptrCast(a.ptr), &ld, @ptrCast(tau.ptr), @ptrCast(c.ptr), &ldc64, @ptrCast(work.ptr), &lw, &info, 1, 1);
        return info == 0;
    }
    return false;
}

pub fn RealFront(comptime R: type) type {
    comptime {
        if (R != f32 and R != Real)
            @compileError("RealFront supports f32/f64, got " ++ @typeName(R));
    }
    return struct {
        pub const Blas = if (R == f32) blas3.f32blas else blas3.f64blas;
        pub const Workspace = Blas.Workspace;
        pub const BlasError = blas3.Error;

        /// Allocate a reusable packed-panel workspace for `max_threads`
        /// workers. Allocate once per factorization, never inside a loop.
        pub fn initWorkspace(allocator: std.mem.Allocator, workers: usize) Error!Workspace {
            return Blas.Workspace.init(allocator, workers);
        }

        /// Pack rows `[r0, r0+rows)` of the first `k` columns of the
        /// column-major `a` (`lda`) into the row-major `rows×k` buffer `pac`.
        pub fn packPanel(pac: []R, a: []const R, lda: usize, r0: usize, rows: usize, k: usize) void {
            var i: usize = 0;
            while (i < rows) : (i += 1) {
                const row = a[r0 + i ..];
                var p: usize = 0;
                while (p < k) : (p += 1) pac[i * k + p] = row[p * lda];
            }
        }

        /// Transpose the lower triangle of the `w×w` column-major `l`
        /// (`ldl`) into row-major lower form (`lr`, `w×w`, ld `w`).
        pub fn packLower(lr: []R, l: []const R, ldl: usize, w: usize) void {
            var j: usize = 0;
            while (j < w) : (j += 1) {
                var i: usize = j;
                while (i < w) : (i += 1) lr[i * w + j] = l[i + j * ldl];
            }
        }

        /// Inverse of `packLower`: copy the row-major lower `lr` back into
        /// the lower triangle of the column-major `d` (`dld`).
        pub fn unpackLower(d: []R, dld: usize, lr: []const R, w: usize) void {
            var j: usize = 0;
            while (j < w) : (j += 1) {
                var i: usize = j;
                while (i < w) : (i += 1) d[i + j * dld] = lr[i * w + j];
            }
        }

        /// Symmetric rank-k block update on the `len×len` block of the
        /// column-major `c` (`ldc`) at `(c0, c0)`:
        /// `C[c0.., c0..] -= alpha·A·Aᵀ`, with `A` the `len×k` block of rows
        /// `a0..` of the column-major `a` (`lda`). The update is symmetric,
        /// so the full square of the row-major view is equivalent to its
        /// lower triangle. `pac` must hold `len·k` reals.
        pub fn rankK(
            ws: *Workspace,
            pac: []R,
            c: []R,
            ldc: usize,
            c0: usize,
            len: usize,
            a: []const R,
            lda: usize,
            a0: usize,
            k: usize,
            alpha: R,
            threads: usize,
            min_panel: usize,
        ) BlasError!void {
            return rankKImpl(ws, pac, c, ldc, c0, len, a, lda, a0, k, alpha, 1, threads, min_panel);
        }

        /// Rank-k update overwriting the lower triangle (`beta = 0`): no
        /// pre-zeroing or read of `C` on the host-BLAS path. The fallback
        /// kernels zero their lower block themselves.
        pub fn rankKZero(
            ws: *Workspace,
            pac: []R,
            c: []R,
            ldc: usize,
            c0: usize,
            len: usize,
            a: []const R,
            lda: usize,
            a0: usize,
            k: usize,
            alpha: R,
            threads: usize,
            min_panel: usize,
        ) BlasError!void {
            return rankKImpl(ws, pac, c, ldc, c0, len, a, lda, a0, k, alpha, 0, threads, min_panel);
        }

        fn rankKImpl(
            ws: *Workspace,
            pac: []R,
            c: []R,
            ldc: usize,
            c0: usize,
            len: usize,
            a: []const R,
            lda: usize,
            a0: usize,
            k: usize,
            alpha: R,
            beta: R,
            threads: usize,
            min_panel: usize,
        ) BlasError!void {
            const cbase = c0 * ldc + c0;
            // 102 = CblasColMajor, 122 = CblasLower, 111 = CblasNoTrans.
            // Match pure Julia's `symm_rankk_update!`: every block wider than
            // `_BLAS_MIN = 4` goes to host `syrk` when OpenBLAS is available,
            // regardless of the panel width `k` (the pre-factored supernodal
            // trailing panels on natural-order grids have k in 16..30, well
            // below the old `k > 30` cutoff, so the unpacked fixed-k kernel
            // used to dominate these updates). The fixed-k / packed kernels
            // remain the no-OpenBLAS fallback.
            const host_work: u128 = @as(u128, len) * @as(u128, len) * @as(u128, k) / 2;
            // Packed threaded syrk beats the single-thread host fallback once
            // the caller's panel work gate (`min_panel`) is cleared; sweeps on
            // 3-D fronts showed a ~6-10% T4/T8 win at 1e5 work while lower
            // gemm/trsm/potrf thresholds regress.
            const use_native = threads > 1 and host_work >= @max(min_panel, 131_072);
            if (!use_native and len > BLAS_MIN) {
                const fn32 = cblasSyrkFn();
                const fn64 = cblasSyrk64Fn();
                if (fn32 != null or fn64 != null) {
                    var hg = host_blas.guard(.syrk, host_work);
                    defer hg.end();
                    if (fn32) |sy| {
                        sy(102, 122, 111, @intCast(len), @intCast(k), alpha, @ptrCast(a.ptr + a0), @intCast(lda), beta, @ptrCast(c.ptr + cbase), @intCast(ldc));
                        return;
                    }
                    if (fn64) |sy| {
                        sy(102, 122, 111, @intCast(len), @intCast(k), alpha, @ptrCast(a.ptr + a0), @intCast(lda), beta, @ptrCast(c.ptr + cbase), @intCast(ldc));
                        return;
                    }
                }
            }
            if (beta == 0) @memset(c[cbase..], 0);
            if (k <= 30) {
                inline for (1..31) |K| {
                    if (k == K) {
                        rankKFixed(K, R, alpha, c[cbase..], ldc, len, a[a0..], lda);
                        return;
                    }
                }
            }
            packPanel(pac[0 .. len * k], a, lda, a0, len, k);
            // The column-major lower triangle of `C` is the upper triangle
            // of its row-major view with the same leading dimension. Update
            // only that triangle, matching the OpenBLAS syrk path and the
            // lower-only contract of `syrkLower`.
            return Blas.syrkUpper(
                ws,
                c[cbase..],
                ldc,
                pac[0 .. len * k],
                k,
                len,
                k,
                alpha,
                1,
                threads,
                min_panel,
            );
        }

        /// General block update on the column-major `c` (`ldc`):
        /// `C[r0.., c0..] -= alpha·A·Bᵀ`, where `A`/`B` are the `len_r×k` /
        /// `len_c×k` blocks of rows `a0..` / `b0..` of the column-major
        /// `a`/`b` (`lda`/`ldb`). Only `B` is packed (`len_c·k`); the
        /// destination is updated through its row-major view, so the whole
        /// rectangle is written.
        pub fn gemmNt(
            ws: *Workspace,
            pac: []R,
            c: []R,
            ldc: usize,
            r0: usize,
            len_r: usize,
            c0: usize,
            len_c: usize,
            a: []const R,
            lda: usize,
            a0: usize,
            b: []const R,
            ldb: usize,
            b0: usize,
            k: usize,
            alpha: R,
            threads: usize,
            min_panel: usize,
        ) BlasError!void {
            const cbase = c0 * ldc + r0;
            // 102 = CblasColMajor, 111 = CblasNoTrans, 112 = CblasTrans:
            // C -= alpha·A·Bᵀ with both operands already column-major, so
            // OpenBLAS needs no packing at all. Gated on the update size:
            // small updates are call-overhead dominated and stay on the
            // packed kernels (measured on block b=3 elasticity and 2-D
            // grids, where OpenBLAS `dgemm` was slower than the packed path).
            const host_work: u128 = @as(u128, len_r) * @as(u128, len_c) * @as(u128, k);
            const use_native = threads > 1 and host_work >= @max(min_panel, 8_000_000);
            if (!use_native and (!blasGateOn() or len_r * len_c * k >= 1 << 15)) {
                const fn32 = cblasGemmFn();
                const fn64 = cblasGemm64Fn();
                if (fn32 != null or fn64 != null) {
                    var hg = host_blas.guard(.gemm, host_work);
                    defer hg.end();
                    if (fn32) |ge| {
                        ge(102, 111, 112, @intCast(len_r), @intCast(len_c), @intCast(k), alpha, @ptrCast(a.ptr + a0), @intCast(lda), @ptrCast(b.ptr + b0), @intCast(ldb), 1, @ptrCast(c.ptr + cbase), @intCast(ldc));
                        return;
                    }
                    if (fn64) |ge| {
                        ge(102, 111, 112, @intCast(len_r), @intCast(len_c), @intCast(k), alpha, @ptrCast(a.ptr + a0), @intCast(lda), @ptrCast(b.ptr + b0), @intCast(ldb), 1, @ptrCast(c.ptr + cbase), @intCast(ldc));
                        return;
                    }
                }
            }
            packPanel(pac[0 .. len_c * k], b, ldb, b0, len_c, k);
            return Blas.gemmNn(
                ws,
                c[cbase..],
                ldc,
                pac[0 .. len_c * k],
                k,
                a[a0..],
                lda,
                len_c,
                len_r,
                k,
                alpha,
                1,
                threads,
                min_panel,
            );
        }

        /// Solve `X·Ldᵀ = B` in place for the column-major `m×w` `X`
        /// (`xld`), given the diagonal factor as row-major lower `lr`
        /// (`w×w`, ld `w`). This is the standard left solve on `X`'s
        /// row-major transpose view (`w×m`).
        pub fn solveLowerR(
            ws: *Workspace,
            lr: []const R,
            x: []R,
            xld: usize,
            m: usize,
            w: usize,
            threads: usize,
            min_panel: usize,
        ) BlasError!void {
            return Blas.trsmLower(ws, lr[0 .. w * w], w, x, xld, w, m, 1, threads, min_panel);
        }

        /// `solveLowerR` after transposing the column-major lower `Ld`
        /// (`w×w`, `ldl`) into the `w·w` buffer `lr`.
        pub fn solveLowerT(
            ws: *Workspace,
            lr: []R,
            x: []R,
            xld: usize,
            m: usize,
            w: usize,
            l: []const R,
            ldl: usize,
            threads: usize,
            min_panel: usize,
        ) BlasError!void {
            packLower(lr[0 .. w * w], l, ldl, w);
            return solveLowerR(ws, lr, x, xld, m, w, threads, min_panel);
        }

        /// `solveLowerR` on the column-major lower `Ld` (`w×w`, `ldl`)
        /// directly. OpenBLAS `trsm` is called in place (`X·Lᵀ = B`, the
        /// same transpose-view solve); without it, `lr` (`w·w`) is used as
        /// the pack scratch.
        pub fn solveLowerC(
            ws: *Workspace,
            lr: []R,
            l: []const R,
            ldl: usize,
            x: []R,
            xld: usize,
            m: usize,
            w: usize,
            threads: usize,
            min_panel: usize,
        ) BlasError!void {
            // 102 = CblasColMajor, 142 = CblasRight, 122 = CblasLower,
            // 112 = CblasTrans, 131 = CblasNonUnit. Match pure Julia's
            // `offdiag_solve!`: BLAS `trsm` for any factor width above
            // `_BLAS_MIN = 4`; narrower fronts stay on the scalar kernel.
            const host_work: u128 = @as(u128, m) * @as(u128, w) * @as(u128, w) / 2;
            const use_native = threads > 1 and host_work >= @max(min_panel, 8_000_000);
            if (!use_native and (!blasGateOn() or w > BLAS_MIN)) {
                const fn32 = cblasTrsmFn();
                const fn64 = cblasTrsm64Fn();
                if (fn32 != null or fn64 != null) {
                    var hg = host_blas.guard(.trsm, host_work);
                    defer hg.end();
                    if (fn32) |tr| {
                        tr(102, 142, 122, 112, 131, @intCast(m), @intCast(w), 1, @ptrCast(l.ptr), @intCast(ldl), @ptrCast(x.ptr), @intCast(xld));
                        return;
                    }
                    if (fn64) |tr| {
                        tr(102, 142, 122, 112, 131, @intCast(m), @intCast(w), 1, @ptrCast(l.ptr), @intCast(ldl), @ptrCast(x.ptr), @intCast(xld));
                        return;
                    }
                }
            }
            return solveLowerT(ws, lr, x, xld, m, w, l, ldl, threads, min_panel);
        }

        /// Unit-diagonal variant of `solveLowerC`: solves `X·Ldᵀ = B` in place
        /// with the unit lower factor `Ld` (`w×w`, column-major, diagonal
        /// treated as 1), matching `offdiag_solve_ldl!`'s host `trsm` path.
        pub fn solveLowerUnitC(
            ws: *Workspace,
            lr: []R,
            l: []const R,
            ldl: usize,
            x: []R,
            xld: usize,
            m: usize,
            w: usize,
            threads: usize,
            min_panel: usize,
        ) BlasError!void {
            const host_work: u128 = @as(u128, m) * @as(u128, w) * @as(u128, w) / 2;
            const use_native = threads > 1 and host_work >= @max(min_panel, 8_000_000);
            if (!use_native and (!blasGateOn() or w > BLAS_MIN)) {
                const fn32 = cblasTrsmFn();
                const fn64 = cblasTrsm64Fn();
                if (fn32 != null or fn64 != null) {
                    var hg = host_blas.guard(.trsm, host_work);
                    defer hg.end();
                    if (fn32) |tr| {
                        tr(102, 142, 122, 112, 132, @intCast(m), @intCast(w), 1, @ptrCast(l.ptr), @intCast(ldl), @ptrCast(x.ptr), @intCast(xld));
                        return;
                    }
                    if (fn64) |tr| {
                        tr(102, 142, 122, 112, 132, @intCast(m), @intCast(w), 1, @ptrCast(l.ptr), @intCast(ldl), @ptrCast(x.ptr), @intCast(xld));
                        return;
                    }
                }
            }
            packLower(lr[0 .. w * w], l, ldl, w);
            var kk: usize = 0;
            while (kk < w) : (kk += 1) lr[kk * w + kk] = 1;
            return solveLowerR(ws, lr, x, xld, m, w, threads, min_panel);
        }

        /// `potrfBlocked` on a row-major lower `lr` (`w×w`), for callers
        /// that keep the factor packed.
        pub fn potrfR(
            ws: *Workspace,
            lr: []R,
            w: usize,
            threads: usize,
            min_panel: usize,
        ) BlasError!void {
            return Blas.potrfBlocked(ws, lr[0 .. w * w], w, w, threads, min_panel);
        }

        /// Blocked unpivoted LDLᵀ of a column-major lower `w×w` block `d`
        /// (`ldl = w`), matching `Direct/dense.jl::_blocked_ldl_lower!(A, 32)`:
        /// each panel is factored scalarly within the panel, its trailing rows
        /// are solved with a unit-lower `trsm`, scaled by `D⁻¹`, and the
        /// trailing Schur complement is updated with a host `gemm`
        /// (`β = 1`, `α = -1`). `scratch` must hold at least
        /// `max(bs², (w-bs)·bs)` reals (`bs = 32`).
        pub fn ldlBlocked(
            ws: *Workspace,
            scratch: []R,
            d: []R,
            w: usize,
            pivot_local: ?*usize,
        ) !void {
            if (pivot_local) |pk| pk.* = 0;
            const bs: usize = 32;
            var j: usize = 0;
            while (j < w) {
                const jb = @min(bs, w - j);
                // Scalar factor of the diagonal panel (columns/rows j..j+jb-1).
                var c0: usize = 0;
                while (c0 < jb) : (c0 += 1) {
                    const c = j + c0;
                    var diag = d[c * w + c];
                    var k0: usize = 0;
                    while (k0 < c0) : (k0 += 1) {
                        const kk = j + k0;
                        const v = d[kk * w + c];
                        diag -= v * v * d[kk * w + kk];
                    }
                    if (diag == 0.0) {
                        if (pivot_local) |pk| pk.* = c + 1;
                        return error.SingularPivot;
                    }
                    d[c * w + c] = diag;
                    const dinv = 1.0 / diag;
                    k0 = 0;
                    while (k0 < c0) : (k0 += 1) {
                        const kk = j + k0;
                        const akk = d[kk * w + kk];
                        const ajk = d[kk * w + c];
                        var i = c + 1;
                        while (i < j + jb) : (i += 1) {
                            d[c * w + i] = @mulAdd(R, -(d[kk * w + i] * akk), ajk, d[c * w + i]);
                        }
                    }
                    var i = c + 1;
                    while (i < j + jb) : (i += 1) d[c * w + i] *= dinv;
                }
                const j2 = j + jb;
                if (j2 < w) {
                    const mtrail = w - j2;
                    const need = @max(jb * jb, mtrail * jb);
                    if (scratch.len < need) return error.InvalidArgument;
                    try solveLowerUnitC(
                        ws,
                        scratch,
                        d[j * w + j ..],
                        w,
                        d[j * w + j2 ..],
                        w,
                        mtrail,
                        jb,
                        1,
                        std.math.maxInt(usize),
                    );
                    const W = scratch[0 .. mtrail * jb];
                    var kk: usize = 0;
                    while (kk < jb) : (kk += 1) {
                        const col = j + kk;
                        const dk = d[col * w + col];
                        var r: usize = 0;
                        while (r < mtrail) : (r += 1) {
                            const y = d[col * w + j2 + r];
                            // W = Y = L21·D; trailing block stores L21 = Y·D⁻¹.
                            W[kk * mtrail + r] = y;
                            d[col * w + j2 + r] = y / dk;
                        }
                    }
                    const ok = tryGemmNtUpdate(
                        W,
                        mtrail,
                        d[j * w + j2 ..],
                        w,
                        d[j2 * w + j2 ..],
                        w,
                        mtrail,
                        mtrail,
                        jb,
                        -1,
                        1,
                    );
                    if (!ok) return error.InvalidArgument;
                }
                j = j2;
            }
        }

        /// `potrfR` on the column-major lower `l` (`w×w`, `ldl`). OpenBLAS
        /// `potrf` runs in place (no pack/unpack); without it, `lr` (`w·w`)
        /// is used as the pack scratch and the result is copied back.
        pub fn potrfC(
            ws: *Workspace,
            lr: []R,
            l: []R,
            ldl: usize,
            w: usize,
            threads: usize,
            min_panel: usize,
            pivot_local: ?*usize,
        ) BlasError!void {
            if (pivot_local) |pk| pk.* = 0;
            // Gated on the factor width like `solveLowerC`: `dpotrf` wins
            // once the front is wide enough to amortize its entry (matches
            // the Julia `_blocked_chol_lower!` LAPACK threshold of n >= 18).
            const host_work: u128 = @as(u128, w) * @as(u128, w) * @as(u128, w) / 6;
            const use_native = threads > 1 and host_work >= @max(min_panel, 32_000_000);
            if (!use_native and (!blasGateOn() or w >= blas3_min_factor_w)) {
                const fn32 = cblasPotrfFn();
                const fn64 = cblasPotrf64Fn();
                if (fn32 != null or fn64 != null) {
                    var hg = host_blas.guard(.potrf, host_work);
                    defer hg.end();
                    if (fn32) |pf| {
                        var info: i32 = 0;
                        var n32: i32 = @intCast(w);
                        var lda32: i32 = @intCast(ldl);
                        const uplo: [:0]const u8 = "L";
                        pf(uplo.ptr, &n32, @ptrCast(l.ptr), &lda32, &info);
                        if (info > 0) {
                            if (pivot_local) |pk| pk.* = @intCast(info);
                            return error.NotPositiveDefinite;
                        }
                        if (info < 0) return error.InvalidArgument;
                        return;
                    }
                    if (fn64) |pf| {
                        var info: i64 = 0;
                        var n64: i64 = @intCast(w);
                        var lda64: i64 = @intCast(ldl);
                        const uplo: [:0]const u8 = "L";
                        pf(uplo.ptr, &n64, @ptrCast(l.ptr), &lda64, &info);
                        if (info > 0) {
                            if (pivot_local) |pk| pk.* = @intCast(info);
                            return error.NotPositiveDefinite;
                        }
                        if (info < 0) return error.InvalidArgument;
                        return;
                    }
                }
            }
            packLower(lr[0 .. w * w], l, ldl, w);
            try Blas.potrfBlocked(ws, lr[0 .. w * w], w, w, threads, min_panel);
            unpackLower(l, ldl, lr[0 .. w * w], w);
        }
    };
}

// ---------------------------------------------------------------------------
// Shared configured-`Real` BLAS-3 workspace for the allocator-less dense entry
// points.
//
// `matmul`/`lu`/`syrkLower`/`cholLower` take no allocator, so one
// process-lifetime workspace is grown to the requested worker count on first
// use. The lock is held for the whole BLAS call, so concurrent callers never
// share the packed-panel buffers; blas3's own pool threads only touch the
// workspace through the holder.
// ---------------------------------------------------------------------------

/// The configured-`Real` BLAS-3 binding (f32blas/f64blas by `-Dreal`).
const RealBlas = RealFront(Real).Blas;

const Io = std.Io;

var g_ws: ?RealBlas.Workspace = null;
var g_ws_threads: usize = 0;
var g_ws_lock: Io.Mutex = .init;

/// Process-lifetime packing scratch handed to the adapter while `g_ws_lock`
/// is held (the allocator-less kernels have nowhere else to put the packed
/// transposed panels).
var g_pack: []Real = &.{};
var g_pack_cap: usize = 0;

fn ensurePack(need: usize) []Real {
    if (g_pack_cap < need) {
        if (g_pack.len != 0) @import("alloc.zig").page.free(g_pack);
        g_pack = @import("alloc.zig").page.alloc(Real, need) catch &.{};
        g_pack_cap = g_pack.len;
    }
    return g_pack;
}

fn blasIo() Io {
    return Io.Threaded.global_single_threaded.io();
}

/// Lock the shared configured-`Real` BLAS-3 workspace, growing it to `threads`
/// workers if needed. Every successful call must be paired with `unlockBlasWs`.
fn lockBlasWs(threads: usize) *RealBlas.Workspace {
    g_ws_lock.lockUncancelable(blasIo());
    const want = @min(@max(threads, 1), max_threads);
    if (g_ws == null or g_ws_threads < want) {
        const next = RealBlas.Workspace.init(@import("alloc.zig").page, want) catch
            RealBlas.Workspace.init(@import("alloc.zig").page, 1) catch unreachable;
        if (g_ws) |*w| w.deinit();
        g_ws = next;
        g_ws_threads = next.max_threads;
    }
    return &g_ws.?;
}

fn unlockBlasWs() void {
    g_ws_lock.unlock(blasIo());
}

fn setIdentity(a: []Real, n: usize) void {
    @memset(a, 0.0);
    var i: usize = 0;
    while (i < n) : (i += 1) a[ix(i, i, n)] = 1.0;
}

// ===========================================================================
// Cholesky
// ===========================================================================

/// In-place blocked lower Cholesky `A = L·Lᵀ`. Mirrors `chol_lower!`: the
/// blocked kernel is used above `BLAS_MIN`, the generic kernel otherwise.
/// Only the lower triangle of `a` is read/written.
pub fn cholLower(a: []Real, n: usize, check: bool, pivot_k: ?*usize) Error!void {
    return cholLowerOpts(a, n, check, pivot_k, .{});
}

/// Threaded variant of `cholLower`; `opts.threads = 1` is the historical path.
pub fn cholLowerOpts(a: []Real, n: usize, check: bool, pivot_k: ?*usize, opts: ThreadOptions) Error!void {
    if (a.len != n * n) return error.DimensionMismatch;
    if (pivot_k) |pk| pk.* = 0;
    if (n > BLAS_MIN) return cholLowerBlockedOpts(a, n, NB_CHOL, check, pivot_k, opts);
    return cholLowerUnblocked(a, n, check, pivot_k);
}

/// Unblocked lower Cholesky: the left-looking `_generic_chol_lower!` kernel.
pub fn cholLowerUnblocked(a: []Real, n: usize, check: bool, pivot_k: ?*usize) Error!void {
    if (a.len != n * n) return error.DimensionMismatch;
    if (pivot_k) |pk| pk.* = 0;
    var j: usize = 0;
    while (j < n) : (j += 1) {
        var d: Real = a[ix(j, j, n)];
        var k: usize = 0;
        while (k < j) : (k += 1) {
            const v = a[ix(j, k, n)];
            d = @mulAdd(Real, -v, v, d);
        }
        if (d > 0) {
            d = @sqrt(d);
        } else if (check) {
            if (pivot_k) |pk| pk.* = j + 1;
            return error.NotPositiveDefinite;
        } else {
            // `check = false`: sqrt(|d|), like the generic Julia kernel.
            d = @sqrt(@abs(d));
        }
        a[ix(j, j, n)] = d;
        const dinv = 1.0 / d;
        var i: usize = j + 1;
        while (i < n) : (i += 1) {
            var s: Real = a[ix(i, j, n)];
            var kk: usize = 0;
            while (kk < j) : (kk += 1) {
                s = @mulAdd(Real, -a[ix(i, kk, n)], a[ix(j, kk, n)], s);
            }
            a[ix(i, j, n)] = s * dinv;
        }
    }
}

/// Blocked right-looking lower Cholesky (`_blocked_chol_lower!`).
pub fn cholLowerBlocked(a: []Real, n: usize, bs: usize, check: bool, pivot_k: ?*usize) Error!void {
    return cholLowerBlockedOpts(a, n, bs, check, pivot_k, .{});
}

/// Threaded variant of `cholLowerBlocked`. Panels stay serial; the trailing
/// off-diagonal solve and the symmetric rank-k update are chunked over
/// independent output columns/rows, so the factor is bitwise identical for any
/// `opts.threads` (`threads = 1` runs the historical serial path).
pub fn cholLowerBlockedOpts(
    a: []Real,
    n: usize,
    bs: usize,
    check: bool,
    pivot_k: ?*usize,
    opts: ThreadOptions,
) Error!void {
    if (a.len != n * n) return error.DimensionMismatch;
    if (bs == 0) return error.InvalidArgument;
    if (pivot_k) |pk| pk.* = 0;
    var j0: usize = 0;
    while (j0 < n) {
        const j1 = @min(j0 + bs, n);
        try cholLowerPanel(a, n, j0, j1, check, pivot_k);
        if (j1 < n) {
            lowerOffdiagSolveOpts(a, n, j0, j1, j1, n, opts);
            syrkLowerTrailingOpts(a, n, j0, j1, j1, n, opts);
        }
        j0 = j1;
    }
}

/// Factor the diagonal panel `[j0, j1)` of a right-looking lower Cholesky:
/// prior panels' Schur complements have already updated the block, so only
/// columns `j0..j-1` are subtracted (`_generic_chol_lower!` on the view).
fn cholLowerPanel(a: []Real, n: usize, j0: usize, j1: usize, check: bool, pivot_k: ?*usize) Error!void {
    var j: usize = j0;
    while (j < j1) : (j += 1) {
        var d: Real = a[ix(j, j, n)];
        var k: usize = j0;
        while (k < j) : (k += 1) {
            const v = a[ix(j, k, n)];
            d = @mulAdd(Real, -v, v, d);
        }
        if (d > 0) {
            d = @sqrt(d);
        } else if (check) {
            if (pivot_k) |pk| pk.* = j + 1;
            return error.NotPositiveDefinite;
        } else {
            d = @sqrt(@abs(d));
        }
        a[ix(j, j, n)] = d;
        const dinv = 1.0 / d;
        var i: usize = j + 1;
        while (i < j1) : (i += 1) {
            var s: Real = a[ix(i, j, n)];
            var kk: usize = j0;
            while (kk < j) : (kk += 1) {
                s = @mulAdd(Real, -a[ix(i, kk, n)], a[ix(j, kk, n)], s);
            }
            a[ix(i, j, n)] = s * dinv;
        }
    }
}

/// `Loff <- Loff / Ldᵀ` (upper-adjoint triangular solve), the generic
/// `_generic_rdiv_upper_adjoint!` loop. Rows `[r0, r1)`, columns `[c0, c1)`.
fn lowerOffdiagSolve(a: []Real, n: usize, c0: usize, c1: usize, r0: usize, r1: usize) void {
    var i: usize = r0;
    while (i < r1) : (i += 1) {
        var j: usize = c0;
        while (j < c1) : (j += 1) {
            var s: Real = a[ix(i, j, n)];
            var k: usize = c0;
            while (k < j) : (k += 1) {
                s = @mulAdd(Real, -a[ix(j, k, n)], a[ix(i, k, n)], s);
            }
            a[ix(i, j, n)] = s / a[ix(j, j, n)];
        }
    }
}

const OffdiagSolveRowsCtx = struct {
    a: []Real,
    n: usize,
    c0: usize,
    j: usize,
    r0: usize,
};

/// Chunk `[lo, hi)` of the row range for one (already-reachable) trailing
/// column: each row update is independent and keeps the ascending `k` order.
fn offdiagSolveRowsRun(ctx: *OffdiagSolveRowsCtx, lo: usize, hi: usize) void {
    const a = ctx.a;
    const n = ctx.n;
    const j = ctx.j;
    var i: usize = ctx.r0 + lo;
    const iend = ctx.r0 + hi;
    while (i < iend) : (i += 1) {
        var s: Real = a[ix(i, j, n)];
        var k: usize = ctx.c0;
        while (k < j) : (k += 1) {
            s = @mulAdd(Real, -a[ix(j, k, n)], a[ix(i, k, n)], s);
        }
        a[ix(i, j, n)] = s / a[ix(j, j, n)];
    }
}

/// Threaded `lowerOffdiagSolve`: columns are solved in ascending order (column
/// `j` reads the already-solved columns `< j`), and inside one column the
/// independent row updates are chunked. Every output keeps the serial
/// reduction order, so the result is bitwise independent of the thread count.
fn lowerOffdiagSolveOpts(
    a: []Real,
    n: usize,
    c0: usize,
    c1: usize,
    r0: usize,
    r1: usize,
    opts: ThreadOptions,
) void {
    if (opts.threads <= 1) return lowerOffdiagSolve(a, n, c0, c1, r0, r1);
    var j: usize = c0;
    while (j < c1) : (j += 1) {
        const rows = r1 - r0;
        const work = rows * (j - c0);
        const nchunks = chunksFor(work, rows, opts);
        if (nchunks <= 1) {
            var ctx = OffdiagSolveRowsCtx{ .a = a, .n = n, .c0 = c0, .j = j, .r0 = r0 };
            offdiagSolveRowsRun(&ctx, 0, rows);
            continue;
        }
        var ctx = OffdiagSolveRowsCtx{ .a = a, .n = n, .c0 = c0, .j = j, .r0 = r0 };
        runChunked(OffdiagSolveRowsCtx, &ctx, rows, nchunks, offdiagSolveRowsRun, opts.stats);
    }
}

/// Symmetric rank-k update of the trailing lower triangle,
/// `C <- C - A·Aᵀ`, vectorized over the trailing column index.
fn syrkLowerTrailing(a: []Real, n: usize, c0: usize, c1: usize, r0: usize, r1: usize) void {
    const V = @Vector(4, Real);
    var w: usize = r0;
    while (w < r1) : (w += 1) {
        var l: usize = c0;
        while (l < c1) : (l += 1) {
            const cwl = a[ix(w, l, n)];
            const neg: V = @splat(-cwl);
            var i: usize = w;
            while (i + 4 <= r1) : (i += 4) {
                var cv: V = a[ix(i, w, n)..][0..4].*;
                const av: V = a[ix(i, l, n)..][0..4].*;
                cv = @mulAdd(V, av, neg, cv);
                a[ix(i, w, n)..][0..4].* = cv;
            }
            while (i < r1) : (i += 1) {
                a[ix(i, w, n)] = @mulAdd(Real, -a[ix(i, l, n)], cwl, a[ix(i, w, n)]);
            }
        }
    }
}

const SyrkTrailingCtx = struct {
    a: []Real,
    n: usize,
    c0: usize,
    c1: usize,
    r0: usize,
    r1: usize,
};

/// Chunk `[lo, hi)` of trailing columns `w`, each owned entirely by one
/// worker (disjoint output column, ascending `l` order preserved).
fn syrkLowerTrailingRun(ctx: *SyrkTrailingCtx, lo: usize, hi: usize) void {
    const V = @Vector(4, Real);
    const a = ctx.a;
    const n = ctx.n;
    var w: usize = ctx.r0 + lo;
    const wend = ctx.r0 + hi;
    while (w < wend) : (w += 1) {
        var l: usize = ctx.c0;
        while (l < ctx.c1) : (l += 1) {
            const cwl = a[ix(w, l, n)];
            const neg: V = @splat(-cwl);
            var i: usize = w;
            while (i + 4 <= ctx.r1) : (i += 4) {
                var cv: V = a[ix(i, w, n)..][0..4].*;
                const av: V = a[ix(i, l, n)..][0..4].*;
                cv = @mulAdd(V, av, neg, cv);
                a[ix(i, w, n)..][0..4].* = cv;
            }
            while (i < ctx.r1) : (i += 1) {
                a[ix(i, w, n)] = @mulAdd(Real, -a[ix(i, l, n)], cwl, a[ix(i, w, n)]);
            }
        }
    }
}

fn syrkLowerTrailingOpts(
    a: []Real,
    n: usize,
    c0: usize,
    c1: usize,
    r0: usize,
    r1: usize,
    opts: ThreadOptions,
) void {
    const ncols = r1 - r0;
    const kk = c1 - c0;
    if (ncols > 0 and kk > 0 and blasGateOn()) {
        const work = std.math.mul(usize, std.math.mul(usize, ncols, ncols) catch 0, kk) catch std.math.maxInt(usize);
        if (work >= blas3_min_work and
            trySyrkDirect(ncols, kk, -1, a[ix(r0, c0, n)..], n, a[ix(r0, r0, n)..], n))
        {
            return;
        }
    }
    if (opts.threads <= 1) return syrkLowerTrailing(a, n, c0, c1, r0, r1);
    const work2 = ncols * ncols * kk;
    const nchunks = chunksFor(work2, ncols, opts);
    if (nchunks <= 1) return syrkLowerTrailing(a, n, c0, c1, r0, r1);
    var ctx = SyrkTrailingCtx{ .a = a, .n = n, .c0 = c0, .c1 = c1, .r0 = r0, .r1 = r1 };
    runChunked(SyrkTrailingCtx, &ctx, ncols, nchunks, syrkLowerTrailingRun, opts.stats);
}

/// In-place blocked upper Cholesky `A = Uᵀ·U` (only the upper triangle of `a`
/// is read/written). No exact the Julia counterpart exists; the same `NB_CHOL`
/// blocking and `check` semantics as the lower kernel are used.
pub fn cholUpper(a: []Real, n: usize, check: bool, pivot_k: ?*usize) Error!void {
    return cholUpperOpts(a, n, check, pivot_k, .{});
}

/// Threaded variant of `cholUpper`; `opts.threads = 1` is the historical path.
pub fn cholUpperOpts(a: []Real, n: usize, check: bool, pivot_k: ?*usize, opts: ThreadOptions) Error!void {
    if (a.len != n * n) return error.DimensionMismatch;
    if (pivot_k) |pk| pk.* = 0;
    if (n > BLAS_MIN) return cholUpperBlockedOpts(a, n, NB_CHOL, check, pivot_k, opts);
    return cholUpperUnblocked(a, n, check, pivot_k);
}

/// Unblocked upper Cholesky `A = Uᵀ·U`.
pub fn cholUpperUnblocked(a: []Real, n: usize, check: bool, pivot_k: ?*usize) Error!void {
    if (a.len != n * n) return error.DimensionMismatch;
    if (pivot_k) |pk| pk.* = 0;
    var j: usize = 0;
    while (j < n) : (j += 1) {
        var d: Real = a[ix(j, j, n)];
        var k: usize = 0;
        while (k < j) : (k += 1) {
            const v = a[ix(k, j, n)];
            d = @mulAdd(Real, -v, v, d);
        }
        if (d > 0) {
            d = @sqrt(d);
        } else if (check) {
            if (pivot_k) |pk| pk.* = j + 1;
            return error.NotPositiveDefinite;
        } else {
            d = @sqrt(@abs(d));
        }
        a[ix(j, j, n)] = d;
        const dinv = 1.0 / d;
        var i: usize = j + 1;
        while (i < n) : (i += 1) {
            var s: Real = a[ix(j, i, n)];
            var kk: usize = 0;
            while (kk < j) : (kk += 1) {
                s = @mulAdd(Real, -a[ix(kk, j, n)], a[ix(kk, i, n)], s);
            }
            a[ix(j, i, n)] = s * dinv;
        }
    }
}

/// Blocked right-looking upper Cholesky.
pub fn cholUpperBlocked(a: []Real, n: usize, bs: usize, check: bool, pivot_k: ?*usize) Error!void {
    return cholUpperBlockedOpts(a, n, bs, check, pivot_k, .{});
}

/// Threaded variant of `cholUpperBlocked`. The trailing off-diagonal solve is
/// chunked over its independent trailing columns; the trailing symmetric
/// rank-k update is left serial because its serial form reads the
/// already-updated earlier trailing columns (`U12` entries), which cannot be
/// partitioned without changing the arithmetic.
pub fn cholUpperBlockedOpts(
    a: []Real,
    n: usize,
    bs: usize,
    check: bool,
    pivot_k: ?*usize,
    opts: ThreadOptions,
) Error!void {
    if (a.len != n * n) return error.DimensionMismatch;
    if (bs == 0) return error.InvalidArgument;
    if (pivot_k) |pk| pk.* = 0;
    var j0: usize = 0;
    while (j0 < n) {
        const j1 = @min(j0 + bs, n);
        try cholUpperPanel(a, n, j0, j1, check, pivot_k);
        if (j1 < n) {
            upperOffdiagSolveOpts(a, n, j0, j1, j1, n, opts);
            syrkUpperTrailingOpts(a, n, j0, j1, j1, n, opts);
        }
        j0 = j1;
    }
}

fn cholUpperPanel(a: []Real, n: usize, j0: usize, j1: usize, check: bool, pivot_k: ?*usize) Error!void {
    var j: usize = j0;
    while (j < j1) : (j += 1) {
        var d: Real = a[ix(j, j, n)];
        var k: usize = j0;
        while (k < j) : (k += 1) {
            const v = a[ix(k, j, n)];
            d = @mulAdd(Real, -v, v, d);
        }
        if (d > 0) {
            d = @sqrt(d);
        } else if (check) {
            if (pivot_k) |pk| pk.* = j + 1;
            return error.NotPositiveDefinite;
        } else {
            d = @sqrt(@abs(d));
        }
        a[ix(j, j, n)] = d;
        const dinv = 1.0 / d;
        var i: usize = j + 1;
        while (i < j1) : (i += 1) {
            var s: Real = a[ix(j, i, n)];
            var kk: usize = j0;
            while (kk < j) : (kk += 1) {
                s = @mulAdd(Real, -a[ix(kk, j, n)], a[ix(kk, i, n)], s);
            }
            a[ix(j, i, n)] = s * dinv;
        }
    }
}

/// `U12 <- U11^{-T}·A12`: forward substitution per trailing column.
fn upperOffdiagSolve(a: []Real, n: usize, c0: usize, c1: usize, r0: usize, r1: usize) void {
    var c: usize = r0;
    while (c < r1) : (c += 1) {
        var k: usize = c0;
        while (k < c1) : (k += 1) {
            var s: Real = a[ix(k, c, n)];
            var l: usize = c0;
            while (l < k) : (l += 1) {
                s = @mulAdd(Real, -a[ix(l, k, n)], a[ix(l, c, n)], s);
            }
            a[ix(k, c, n)] = s / a[ix(k, k, n)];
        }
    }
}

const UpperOffdiagCtx = struct {
    a: []Real,
    n: usize,
    c0: usize,
    c1: usize,
    r0: usize,
};

/// Chunk `[lo, hi)` of trailing columns; each column owns its forward
/// substitution (ascending `k`, same order as the serial loop).
fn upperOffdiagSolveRun(ctx: *UpperOffdiagCtx, lo: usize, hi: usize) void {
    const a = ctx.a;
    const n = ctx.n;
    var c: usize = ctx.r0 + lo;
    const cend = ctx.r0 + hi;
    while (c < cend) : (c += 1) {
        var k: usize = ctx.c0;
        while (k < ctx.c1) : (k += 1) {
            var s: Real = a[ix(k, c, n)];
            var l: usize = ctx.c0;
            while (l < k) : (l += 1) {
                s = @mulAdd(Real, -a[ix(l, k, n)], a[ix(l, c, n)], s);
            }
            a[ix(k, c, n)] = s / a[ix(k, k, n)];
        }
    }
}

fn upperOffdiagSolveOpts(
    a: []Real,
    n: usize,
    c0: usize,
    c1: usize,
    r0: usize,
    r1: usize,
    opts: ThreadOptions,
) void {
    if (opts.threads <= 1) return upperOffdiagSolve(a, n, c0, c1, r0, r1);
    const ncols = r1 - r0;
    const work = ncols * (c1 - c0) * (c1 - c0);
    const nchunks = chunksFor(work, ncols, opts);
    if (nchunks <= 1) return upperOffdiagSolve(a, n, c0, c1, r0, r1);
    var ctx = UpperOffdiagCtx{ .a = a, .n = n, .c0 = c0, .c1 = c1, .r0 = r0 };
    runChunked(UpperOffdiagCtx, &ctx, ncols, nchunks, upperOffdiagSolveRun, opts.stats);
}

/// Symmetric rank-k update of the trailing upper triangle,
/// `C <- C - U12ᵀ·U12`, vectorized over the trailing row index. The update
/// reads row `l` of the (immutable) trailing panel columns `i`, which are
/// strided by `n`; the vector is gathered so the SIMD lane `k` operates on
/// column `i+k` exactly like the scalar loop.
fn syrkUpperTrailing(a: []Real, n: usize, c0: usize, c1: usize, r0: usize, r1: usize) void {
    const V = @Vector(4, Real);
    var w: usize = r0;
    while (w < r1) : (w += 1) {
        var l: usize = c0;
        while (l < c1) : (l += 1) {
            const clw = a[ix(l, w, n)];
            const neg: V = @splat(-clw);
            var i: usize = r0;
            while (i + 4 <= w + 1) : (i += 4) {
                var cv: V = a[ix(i, w, n)..][0..4].*;
                const av: V = .{
                    a[ix(l, i, n)],
                    a[ix(l, i + 1, n)],
                    a[ix(l, i + 2, n)],
                    a[ix(l, i + 3, n)],
                };
                cv = @mulAdd(V, av, neg, cv);
                a[ix(i, w, n)..][0..4].* = cv;
            }
            while (i <= w) : (i += 1) {
                a[ix(i, w, n)] = @mulAdd(Real, -a[ix(l, i, n)], clw, a[ix(i, w, n)]);
            }
        }
    }
}

const SyrkUpperCtx = struct {
    a: []Real,
    n: usize,
    c0: usize,
    c1: usize,
    r0: usize,
};

/// Chunk of trailing columns `w`. Writes are rows `>= r0` of column `w`;
/// reads are the immutable panel rows of the earlier trailing columns, so the
/// chunks never alias and each entry keeps its ascending `l` order.
fn syrkUpperTrailingRun(ctx: *SyrkUpperCtx, lo: usize, hi: usize) void {
    const V = @Vector(4, Real);
    const a = ctx.a;
    const n = ctx.n;
    var w: usize = ctx.r0 + lo;
    const wend = ctx.r0 + hi;
    while (w < wend) : (w += 1) {
        var l: usize = ctx.c0;
        while (l < ctx.c1) : (l += 1) {
            const clw = a[ix(l, w, n)];
            const neg: V = @splat(-clw);
            var i: usize = ctx.r0;
            while (i + 4 <= w + 1) : (i += 4) {
                var cv: V = a[ix(i, w, n)..][0..4].*;
                const av: V = .{
                    a[ix(l, i, n)],
                    a[ix(l, i + 1, n)],
                    a[ix(l, i + 2, n)],
                    a[ix(l, i + 3, n)],
                };
                cv = @mulAdd(V, av, neg, cv);
                a[ix(i, w, n)..][0..4].* = cv;
            }
            while (i <= w) : (i += 1) {
                a[ix(i, w, n)] = @mulAdd(Real, -a[ix(l, i, n)], clw, a[ix(i, w, n)]);
            }
        }
    }
}

fn syrkUpperTrailingOpts(
    a: []Real,
    n: usize,
    c0: usize,
    c1: usize,
    r0: usize,
    r1: usize,
    opts: ThreadOptions,
) void {
    if (opts.threads <= 1) return syrkUpperTrailing(a, n, c0, c1, r0, r1);
    const ncols = r1 - r0;
    const work = ncols * ncols * (c1 - c0) / 2;
    const nchunks = chunksFor(work, ncols, opts);
    if (nchunks <= 1) return syrkUpperTrailing(a, n, c0, c1, r0, r1);
    var ctx = SyrkUpperCtx{ .a = a, .n = n, .c0 = c0, .c1 = c1, .r0 = r0 };
    runChunked(SyrkUpperCtx, &ctx, ncols, nchunks, syrkUpperTrailingRun, opts.stats);
}

// ===========================================================================
// LU with partial pivoting
// ===========================================================================

/// In-place LU with partial pivoting (dense `Direct.lu`, `dgetrf`-equivalent).
/// On return the unit lower triangle of `a` holds `L`, the upper triangle
/// (including the diagonal) holds `U`, and `ipiv[k]` is the 0-based row
/// swapped with row `k` at step `k` (LAPACK `ipiv - 1`).
///
/// A zero pivot does **not** throw (matching `dense_lu`/LAPACK): the
/// factorization completes, the 1-based column of the first zero pivot is
/// written to `zero_pivot` when non-null, and `det`/`condition` report it.
pub fn lu(a: []Real, n: usize, ipiv: []usize, zero_pivot: ?*usize) Error!void {
    return luOpts(a, n, ipiv, zero_pivot, .{});
}

/// Threaded variant of `lu`; `opts.threads = 1` is the historical path.
pub fn luOpts(a: []Real, n: usize, ipiv: []usize, zero_pivot: ?*usize, opts: ThreadOptions) Error!void {
    if (a.len != n * n) return error.DimensionMismatch;
    return luRectOpts(a, n, n, ipiv, zero_pivot, opts);
}

/// In-place square-checked LU (`dense_lu` semantics); `luRect` is the
/// rectangular form used by the recursive panel below.
pub fn luRect(a: []Real, m: usize, n: usize, ipiv: []usize, zero_pivot: ?*usize) Error!void {
    return luRectOpts(a, m, n, ipiv, zero_pivot, .{});
}

/// Threaded variant of `luRect`; `opts.threads = 1` is the historical path.
pub fn luRectOpts(
    a: []Real,
    m: usize,
    n: usize,
    ipiv: []usize,
    zero_pivot: ?*usize,
    opts: ThreadOptions,
) Error!void {
    if (a.len != m * n) return error.DimensionMismatch;
    if (m < n) return error.DimensionMismatch;
    if (ipiv.len < n) return error.DimensionMismatch;
    return luBlockedOpts(a, m, n, ipiv, NB_LU, zero_pivot, opts);
}

/// Blocked right-looking LU with the recursive panel `_rec_lu!`.
pub fn luBlocked(a: []Real, m: usize, n: usize, ipiv: []usize, bs: usize, zero_pivot: ?*usize) Error!void {
    return luBlockedOpts(a, m, n, ipiv, bs, zero_pivot, .{});
}

/// Threaded variant of `luBlocked`: the panel (recursive factorization and the
/// interchanges that feed it) stays serial; each panel's trailing TRSM, LASWP
/// and GEMM are chunked over independent output columns in the same reduction
/// order as the serial loops, so `L`/`U`/`ipiv` are bitwise identical for any
/// `opts.threads` (`threads = 1` runs the historical serial path).
pub fn luBlockedOpts(
    a: []Real,
    m: usize,
    n: usize,
    ipiv: []usize,
    bs: usize,
    zero_pivot: ?*usize,
    opts: ThreadOptions,
) Error!void {
    if (a.len != m * n) return error.DimensionMismatch;
    if (ipiv.len < @min(m, n)) return error.DimensionMismatch;
    if (bs == 0) return error.InvalidArgument;
    if (zero_pivot) |zp| zp.* = 0;
    const kk = @min(m, n);
    const cutoff = @min(@as(usize, 8), @max(@as(usize, 1), bs >> 3));
    var j: usize = 0;
    while (j < kk) {
        const jb = @min(bs, kk - j);
        luRec(a, m, ipiv, j, j, m - j, jb, cutoff, zero_pivot);
        if (j > 0) luLaswpOpts(a, m, ipiv, 0, j - 1, j, j + jb - 1, opts);
        if (j + jb <= n) {
            luLaswpOpts(a, m, ipiv, j + jb, n - 1, j, j + jb - 1, opts);
            luTrsmUnitLowerOpts(a, m, j, j, jb, j + jb, n - 1, opts);
            if (j + jb <= m) luGemmTrailingOpts(a, m, j, j, jb, m - j, n - j, opts);
        }
        j += jb;
    }
}

/// Unblocked LU of the whole `m×n` matrix (`dgetf2` / `_unblocked_lu_panel!`
/// specialised to `r0 = c0 = 0`), kept public for the exact-pivot tests.
pub fn luUnblocked(a: []Real, m: usize, n: usize, ipiv: []usize, zero_pivot: ?*usize) Error!void {
    if (a.len != m * n) return error.DimensionMismatch;
    if (m < n) return error.DimensionMismatch;
    if (ipiv.len < n) return error.DimensionMismatch;
    luUnblockedPanel(a, m, ipiv, 0, 0, m, n, zero_pivot);
}

fn luRec(
    a: []Real,
    ld: usize,
    ipiv: []usize,
    r0: usize,
    c0: usize,
    rows: usize,
    cols: usize,
    cutoff: usize,
    zero_pivot: ?*usize,
) void {
    if (cols <= cutoff) {
        luUnblockedPanel(a, ld, ipiv, r0, c0, rows, cols, zero_pivot);
        return;
    }
    const n1 = cols >> 1;
    luRec(a, ld, ipiv, r0, c0, rows, n1, cutoff, zero_pivot);
    luLaswp(a, ld, ipiv, c0 + n1, c0 + cols - 1, c0, c0 + n1 - 1);
    luTrsmUnitLower(a, ld, r0, c0, n1, c0 + n1, c0 + cols - 1);
    if (rows > n1) luGemmTrailing(a, ld, r0, c0, n1, rows, cols);
    luRec(a, ld, ipiv, r0 + n1, c0 + n1, rows - n1, cols - n1, cutoff, zero_pivot);
    luLaswp(a, ld, ipiv, c0, c0 + n1 - 1, c0 + n1, c0 + cols - 1);
}

fn swapRows(a: []Real, ld: usize, r1: usize, r2: usize, c0: usize, c1: usize) void {
    if (r1 == r2) return;
    var c: usize = c0;
    while (c <= c1) : (c += 1) {
        const t = a[ix(r1, c, ld)];
        a[ix(r1, c, ld)] = a[ix(r2, c, ld)];
        a[ix(r2, c, ld)] = t;
    }
}

/// Unblocked panel LU (`_unblocked_lu_panel!`), 0-based. Pivot search is over
/// rows `[r0, r0+rows)` of column `c0+j`; the first strict maximum wins.
fn luUnblockedPanel(
    a: []Real,
    ld: usize,
    ipiv: []usize,
    r0: usize,
    c0: usize,
    rows: usize,
    cols: usize,
    zero_pivot: ?*usize,
) void {
    const mn = @min(rows, cols);
    var j: usize = 0;
    while (j < mn) : (j += 1) {
        const gj = c0 + j;
        var amax = @abs(a[ix(r0 + j, gj, ld)]);
        var p: usize = j;
        var i: usize = j + 1;
        while (i < rows) : (i += 1) {
            const v = @abs(a[ix(r0 + i, gj, ld)]);
            if (v > amax) {
                amax = v;
                p = i;
            }
        }
        ipiv[gj] = r0 + p;
        if (a[ix(r0 + p, gj, ld)] != 0.0) {
            if (p != j) swapRows(a, ld, r0 + j, r0 + p, c0, c0 + cols - 1);
            if (j + 1 < rows) {
                const dinv = 1.0 / a[ix(r0 + j, gj, ld)];
                var ii: usize = j + 1;
                while (ii < rows) : (ii += 1) a[ix(r0 + ii, gj, ld)] *= dinv;
            }
        } else if (zero_pivot) |zp| {
            if (zp.* == 0) zp.* = gj + 1;
        }
        if (j + 1 < mn) luRank1(a, ld, r0 + j, c0 + j, r0 + rows, c0 + cols);
    }
}

/// Rank-1 trailing update `A[i,c] -= A[i,cj]·A[rj,c]` for `i > rj`, `c > cj`,
/// vectorized over the contiguous row index.
fn luRank1(a: []Real, ld: usize, rj: usize, cj: usize, rend: usize, cend: usize) void {
    const V = @Vector(4, Real);
    var c: usize = cj + 1;
    while (c < cend) : (c += 1) {
        const neg: V = @splat(-a[ix(rj, c, ld)]);
        var i: usize = rj + 1;
        while (i + 4 <= rend) : (i += 4) {
            var cv: V = a[ix(i, c, ld)..][0..4].*;
            const av: V = a[ix(i, cj, ld)..][0..4].*;
            cv = @mulAdd(V, av, neg, cv);
            a[ix(i, c, ld)..][0..4].* = cv;
        }
        while (i < rend) : (i += 1) {
            a[ix(i, c, ld)] = @mulAdd(Real, -a[ix(i, cj, ld)], a[ix(rj, c, ld)], a[ix(i, c, ld)]);
        }
    }
}

/// Apply the recorded interchanges `ipiv[k1..k2]` to columns `c1..c2`
/// (`_laswp_glob!`). Ranges are inclusive; empty ranges are a no-op.
fn luLaswp(a: []Real, ld: usize, ipiv: []const usize, c1: usize, c2: usize, k1: usize, k2: usize) void {
    if (c1 > c2 or k1 > k2) return;
    var c: usize = c1;
    while (c <= c2) : (c += 1) {
        var k: usize = k1;
        while (k <= k2) : (k += 1) {
            const p = ipiv[k];
            if (p != k) {
                const t = a[ix(k, c, ld)];
                a[ix(k, c, ld)] = a[ix(p, c, ld)];
                a[ix(p, c, ld)] = t;
            }
        }
    }
}

const LaswpCtx = struct {
    a: []Real,
    ld: usize,
    ipiv: []const usize,
    c1: usize,
    k1: usize,
    k2: usize,
};

fn luLaswpRun(ctx: *LaswpCtx, lo: usize, hi: usize) void {
    var c: usize = ctx.c1 + lo;
    const cend = ctx.c1 + hi;
    while (c < cend) : (c += 1) {
        var k: usize = ctx.k1;
        while (k <= ctx.k2) : (k += 1) {
            const p = ctx.ipiv[k];
            if (p != k) {
                const t = ctx.a[ix(k, c, ctx.ld)];
                ctx.a[ix(k, c, ctx.ld)] = ctx.a[ix(p, c, ctx.ld)];
                ctx.a[ix(p, c, ctx.ld)] = t;
            }
        }
    }
}

fn luLaswpOpts(
    a: []Real,
    ld: usize,
    ipiv: []const usize,
    c1: usize,
    c2: usize,
    k1: usize,
    k2: usize,
    opts: ThreadOptions,
) void {
    if (opts.threads <= 1 or c1 > c2 or k1 > k2) return luLaswp(a, ld, ipiv, c1, c2, k1, k2);
    const ncols = c2 - c1 + 1;
    const work = ncols * (k2 - k1 + 1);
    const nchunks = chunksFor(work, ncols, opts);
    if (nchunks <= 1) return luLaswp(a, ld, ipiv, c1, c2, k1, k2);
    var ctx = LaswpCtx{ .a = a, .ld = ld, .ipiv = ipiv, .c1 = c1, .k1 = k1, .k2 = k2 };
    runChunked(LaswpCtx, &ctx, ncols, nchunks, luLaswpRun, opts.stats);
}

/// Solve `L11·X = B` for the unit lower triangle at `(r0, c0)` and the
/// rectangular right-hand side `B` in rows `[r0, r0+n1)` and columns
/// `[b0, b1]` (inclusive).
fn luTrsmUnitLower(a: []Real, ld: usize, r0: usize, c0: usize, n1: usize, b0: usize, b1: usize) void {
    if (b0 > b1) return;
    var c: usize = b0;
    while (c <= b1) : (c += 1) {
        var i: usize = 0;
        while (i < n1) : (i += 1) {
            var s: Real = a[ix(r0 + i, c, ld)];
            var k: usize = 0;
            while (k < i) : (k += 1) {
                s = @mulAdd(Real, -a[ix(r0 + i, c0 + k, ld)], a[ix(r0 + k, c, ld)], s);
            }
            a[ix(r0 + i, c, ld)] = s;
        }
    }
}

const TrsmCtx = struct {
    a: []Real,
    ld: usize,
    r0: usize,
    c0: usize,
    n1: usize,
    b0: usize,
};

fn luTrsmUnitLowerRun(ctx: *TrsmCtx, lo: usize, hi: usize) void {
    var c: usize = ctx.b0 + lo;
    const cend = ctx.b0 + hi;
    while (c < cend) : (c += 1) {
        var i: usize = 0;
        while (i < ctx.n1) : (i += 1) {
            var s: Real = ctx.a[ix(ctx.r0 + i, c, ctx.ld)];
            var k: usize = 0;
            while (k < i) : (k += 1) {
                s = @mulAdd(Real, -ctx.a[ix(ctx.r0 + i, ctx.c0 + k, ctx.ld)], ctx.a[ix(ctx.r0 + k, c, ctx.ld)], s);
            }
            ctx.a[ix(ctx.r0 + i, c, ctx.ld)] = s;
        }
    }
}

fn luTrsmUnitLowerOpts(
    a: []Real,
    ld: usize,
    r0: usize,
    c0: usize,
    n1: usize,
    b0: usize,
    b1: usize,
    opts: ThreadOptions,
) void {
    if (opts.threads <= 1 or b0 > b1) return luTrsmUnitLower(a, ld, r0, c0, n1, b0, b1);
    const ncols = b1 - b0 + 1;
    const work = ncols * n1 * n1 / 2;
    const nchunks = chunksFor(work, ncols, opts);
    if (nchunks <= 1) return luTrsmUnitLower(a, ld, r0, c0, n1, b0, b1);
    var ctx = TrsmCtx{ .a = a, .ld = ld, .r0 = r0, .c0 = c0, .n1 = n1, .b0 = b0 };
    runChunked(TrsmCtx, &ctx, ncols, nchunks, luTrsmUnitLowerRun, opts.stats);
}

/// Trailing `gemm`: block `[r0+n1, r0+rows) × [c0+n1, c0+cols)` minus
/// `A[.., c0..c0+n1)·A[r0..r0+n1, ..]`, vectorized over the row index.
fn luGemmTrailing(a: []Real, ld: usize, r0: usize, c0: usize, n1: usize, rows: usize, cols: usize) void {
    if (rows <= n1 or cols <= n1) return;
    const V = @Vector(4, Real);
    const rstart = r0 + n1;
    const rend = r0 + rows;
    var c: usize = c0 + n1;
    while (c < c0 + cols) : (c += 1) {
        var l: usize = 0;
        while (l < n1) : (l += 1) {
            const neg: V = @splat(-a[ix(r0 + l, c, ld)]);
            var i: usize = rstart;
            while (i + 4 <= rend) : (i += 4) {
                var cv: V = a[ix(i, c, ld)..][0..4].*;
                const av: V = a[ix(i, c0 + l, ld)..][0..4].*;
                cv = @mulAdd(V, av, neg, cv);
                a[ix(i, c, ld)..][0..4].* = cv;
            }
            while (i < rend) : (i += 1) {
                a[ix(i, c, ld)] = @mulAdd(Real, -a[ix(i, c0 + l, ld)], a[ix(r0 + l, c, ld)], a[ix(i, c, ld)]);
            }
        }
    }
}

const GemmTrailingCtx = struct {
    a: []Real,
    ld: usize,
    r0: usize,
    c0: usize,
    n1: usize,
    rstart: usize,
    rend: usize,
};

fn luGemmTrailingRun(ctx: *GemmTrailingCtx, lo: usize, hi: usize) void {
    const V = @Vector(4, Real);
    const a = ctx.a;
    const ld = ctx.ld;
    var c: usize = ctx.c0 + ctx.n1 + lo;
    const cend = ctx.c0 + ctx.n1 + hi;
    while (c < cend) : (c += 1) {
        var l: usize = 0;
        while (l < ctx.n1) : (l += 1) {
            const neg: V = @splat(-a[ix(ctx.r0 + l, c, ld)]);
            var i: usize = ctx.rstart;
            while (i + 4 <= ctx.rend) : (i += 4) {
                var cv: V = a[ix(i, c, ld)..][0..4].*;
                const av: V = a[ix(i, ctx.c0 + l, ld)..][0..4].*;
                cv = @mulAdd(V, av, neg, cv);
                a[ix(i, c, ld)..][0..4].* = cv;
            }
            while (i < ctx.rend) : (i += 1) {
                a[ix(i, c, ld)] = @mulAdd(Real, -a[ix(i, ctx.c0 + l, ld)], a[ix(ctx.r0 + l, c, ld)], a[ix(i, c, ld)]);
            }
        }
    }
}

/// SWAP free GEMM branch of `luGemmTrailingOpts`: `C -= L·U` with `L` the
/// `m2×n1` block below the panel and `U` the `n1×n2` block to its right. The
/// row-major view of the destination is `Cᵀ`, computed as `Uᵀ·Lᵀ`; no pack
/// is needed. Returns `false` (without touching the destination) when the
/// BLAS shape checks reject the call, so the caller can fall back.
fn blasLuGemmTrailing(
    a: []Real,
    ld: usize,
    r0: usize,
    c0: usize,
    n1: usize,
    m2: usize,
    n2: usize,
    opts: ThreadOptions,
) bool {
    const ws = lockBlasWs(opts.threads);
    defer unlockBlasWs();
    const ubase = r0 + (c0 + n1) * ld; // U view (n2 rows × n1 cols)
    const lbase = (r0 + n1) + c0 * ld; // L view (n1 rows × m2 cols)
    const cbase = (r0 + n1) + (c0 + n1) * ld; // Cᵀ view (n2 rows × m2 cols)
    RealBlas.gemmNn(ws, a[cbase..], ld, a[ubase..], ld, a[lbase..], ld, n2, m2, n1, -1, 1, opts.threads, opts.min_elems) catch return false;
    return true;
}

fn luGemmTrailingOpts(
    a: []Real,
    ld: usize,
    r0: usize,
    c0: usize,
    n1: usize,
    rows: usize,
    cols: usize,
    opts: ThreadOptions,
) void {
    if (rows <= n1 or cols <= n1) return;
    const m2 = rows - n1;
    const n2 = cols - n1;
    if (m2 >= 4 and n2 >= 4 and n1 >= blas3_min_k and m2 * n2 * n1 >= blas3_min_work) {
        if (blasLuGemmTrailing(a, ld, r0, c0, n1, m2, n2, opts)) return;
    }
    if (opts.threads <= 1) return luGemmTrailing(a, ld, r0, c0, n1, rows, cols);
    const ncols = n2;
    const work = ncols * m2 * n1;
    const nchunks = chunksFor(work, ncols, opts);
    if (nchunks <= 1) return luGemmTrailing(a, ld, r0, c0, n1, rows, cols);
    var ctx = GemmTrailingCtx{
        .a = a,
        .ld = ld,
        .r0 = r0,
        .c0 = c0,
        .n1 = n1,
        .rstart = r0 + n1,
        .rend = r0 + rows,
    };
    runChunked(GemmTrailingCtx, &ctx, ncols, nchunks, luGemmTrailingRun, opts.stats);
}

/// Fold the LAPACK-style interchanges into a row permutation `p` with
/// `A[p, :] ≈ L·U` (0-based), exactly like `dense_lu`'s final fold.
pub fn luRowPerm(ipiv: []const usize, p: []usize, n: usize) void {
    var k: usize = 0;
    while (k < n) : (k += 1) p[k] = k;
    k = 0;
    while (k < n) : (k += 1) {
        const q = ipiv[k];
        const t = p[k];
        p[k] = p[q];
        p[q] = t;
    }
}

/// Solve `A·x = b` from a stored LU (`ipiv`), matching `LuFactor \\ b`
/// (interchange application, unit-lower forward, upper back substitution).
/// An exactly-zero `U` diagonal yields `error.SingularPivot`.
pub fn luSolve(a: []const Real, n: usize, ipiv: []const usize, b: []Real, pivot_k: ?*usize) Error!void {
    if (a.len != n * n or b.len < n or ipiv.len < n) return error.DimensionMismatch;
    if (pivot_k) |pk| pk.* = 0;
    var k: usize = 0;
    while (k < n) : (k += 1) {
        const p = ipiv[k];
        if (p != k) {
            const t = b[k];
            b[k] = b[p];
            b[p] = t;
        }
    }
    try solveLower(a, n, b, true, pivot_k);
    try solveUpper(a, n, b, false, pivot_k);
}

/// Multi-RHS `A·X = B` from a stored LU. `B` is `n×nrhs` column-major.
pub fn luSolveMat(a: []const Real, n: usize, ipiv: []const usize, B: []Real, nrhs: usize, pivot_k: ?*usize) Error!void {
    if (a.len != n * n or B.len < n * nrhs or ipiv.len < n) return error.DimensionMismatch;
    if (pivot_k) |pk| pk.* = 0;
    var c: usize = 0;
    while (c < nrhs) : (c += 1) {
        var k: usize = 0;
        while (k < n) : (k += 1) {
            const p = ipiv[k];
            if (p != k) {
                const t = B[ix(k, c, n)];
                B[ix(k, c, n)] = B[ix(p, c, n)];
                B[ix(p, c, n)] = t;
            }
        }
    }
    try solveLowerMat(a, n, B, nrhs, true, pivot_k);
    try solveUpperMat(a, n, B, nrhs, false, pivot_k);
}

// ===========================================================================
// Householder QR (compact-WY blocked)
// ===========================================================================

pub const Householder = struct { sigma: Real, tau: Real };

/// Jabr's `householder!` (same sign/scale convention as
/// `Direct/qr/householder.jl`): `H = I - τ·v·vᵀ` with `v[0] = 1` and
/// `H·x = σ·e₁`. `x` is overwritten with `v`.
pub fn householder(x: []Real) Householder {
    const nrm = scaledNorm2(x);
    if (nrm == 0.0) {
        if (x.len > 0) x[0] = 1.0;
        return .{ .sigma = 0.0, .tau = 0.0 };
    }
    const alpha = x[0];
    const sigma = if (alpha == 0.0) nrm else -(alpha / @abs(alpha)) * nrm;
    const beta = alpha - sigma;
    x[0] = 1.0;
    var i: usize = 1;
    while (i < x.len) : (i += 1) x[i] /= beta;
    var vv: Real = 1.0;
    i = 1;
    while (i < x.len) : (i += 1) vv = @mulAdd(Real, x[i], x[i], vv);
    return .{ .sigma = sigma, .tau = 2.0 / vv };
}

/// In-place blocked Householder QR (`_blocked_qr!`, `NB_QR`). Requires
/// `m >= n`. On return the strict lower triangle of `a` holds the Householder
/// vectors (unit diagonal implicit), the upper triangle including the
/// diagonal holds `R`, and `tau[k]` is the reflector scalar.
pub fn qr(a: []Real, m: usize, n: usize, tau: []Real) Error!void {
    return qrOpts(a, m, n, tau, .{});
}

/// Threaded variant of `qr`; `opts.threads = 1` is the historical path.
pub fn qrOpts(a: []Real, m: usize, n: usize, tau: []Real, opts: ThreadOptions) Error!void {
    return qrBlockedOpts(a, m, n, tau, NB_QR, opts);
}

pub fn qrBlocked(a: []Real, m: usize, n: usize, tau: []Real, bs: usize) Error!void {
    return qrBlockedOpts(a, m, n, tau, bs, .{});
}

/// Threaded variant of `qrBlocked`: each panel's factorization and compact-WY
/// factor `T` stay serial; the `larfb` application to the trailing columns is
/// chunked over independent columns (each column keeps its own ascending
/// `V`/`T` reductions), so the factor is bitwise identical for any
/// `opts.threads` (`threads = 1` runs the historical serial path).
pub fn qrBlockedOpts(
    a: []Real,
    m: usize,
    n: usize,
    tau: []Real,
    bs: usize,
    opts: ThreadOptions,
) Error!void {
    if (a.len != m * n) return error.DimensionMismatch;
    if (m < n) return error.DimensionMismatch;
    if (tau.len < n) return error.DimensionMismatch;
    if (bs == 0 or bs > MAX_QR_PANEL) return error.InvalidArgument;
    const kk = @min(m, n);
    var T: [MAX_QR_PANEL * MAX_QR_PANEL]Real = undefined;
    var i: usize = 0;
    while (i < kk) {
        const ib = @min(bs, kk - i);
        qrUnblockedPanel(a, m, i, i, m - i, ib, tau);
        if (i + ib <= n) {
            try larftPacked(a, m, i, i, m - i, ib, tau, T[0 .. ib * ib], ib);
            try larfbPackedOpts(a, m, i, i, m - i, ib, T[0 .. ib * ib], ib, i + ib, n - i - ib, opts);
        }
        i += ib;
    }
}

/// Unblocked Householder QR of the whole matrix (`_unblocked_qr!`).
pub fn qrUnblocked(a: []Real, m: usize, n: usize, tau: []Real) Error!void {
    if (a.len != m * n) return error.DimensionMismatch;
    if (m < n) return error.DimensionMismatch;
    if (tau.len < n) return error.DimensionMismatch;
    qrUnblockedPanel(a, m, 0, 0, m, n, tau);
}

/// Unblocked panel QR: rows `[row0, row0+rows)`, columns
/// `[col0, col0+cols)`; only those panel columns are updated.
fn qrUnblockedPanel(
    a: []Real,
    ld: usize,
    row0: usize,
    col0: usize,
    rows: usize,
    cols: usize,
    tau: []Real,
) void {
    const kk = @min(rows, cols);
    var j: usize = 0;
    while (j < kk) : (j += 1) {
        const c = col0 + j;
        const lo = ix(row0 + j, c, ld);
        const hi = ix(row0 + rows - 1, c, ld) + 1;
        const h = householder(a[lo..hi]);
        tau[c] = h.tau;
        var cc: usize = c + 1;
        while (cc < col0 + cols) : (cc += 1) {
            var s: Real = 0.0;
            var r: usize = row0 + j;
            while (r < row0 + rows) : (r += 1) {
                s = @mulAdd(Real, a[ix(r, c, ld)], a[ix(r, cc, ld)], s);
            }
            const tw = h.tau * s;
            r = row0 + j;
            while (r < row0 + rows) : (r += 1) {
                a[ix(r, cc, ld)] = @mulAdd(Real, a[ix(r, c, ld)], -tw, a[ix(r, cc, ld)]);
            }
        }
        a[lo] = h.sigma;
    }
}

/// Packed accessor for the block reflector `V` stored in `a`'s strict lower
/// triangle: `V(row0+j, row0+j) = 1`, `V(r, row0+j) = a[r, col0+j]` for
/// `r > row0+j`, and `0` above the diagonal.
inline fn packedV(a: []const Real, ld: usize, row0: usize, col0: usize, r: usize, j: usize) Real {
    if (r > row0 + j) return a[ix(r, col0 + j, ld)];
    if (r == row0 + j) return 1.0;
    return 0.0;
}

/// Compact-WY triangular factor `T` of `H = H_1…H_k = I - V·T·Vᵀ`
/// (`_larft!`), reading `V` straight out of the packed QR storage.
fn larftPacked(
    a: []const Real,
    ld: usize,
    row0: usize,
    col0: usize,
    rows: usize,
    k: usize,
    tau: []const Real,
    T: []Real,
    ldt: usize,
) Error!void {
    if (k == 0) return;
    if (k > MAX_QR_PANEL) return error.InvalidArgument;
    var z: [MAX_QR_PANEL]Real = undefined;
    T[ix(0, 0, ldt)] = tau[col0];
    var i: usize = 1;
    while (i < k) : (i += 1) {
        // z = V_prevᵀ·v_i
        var j: usize = 0;
        while (j < i) : (j += 1) {
            var s: Real = 0.0;
            var r: usize = row0 + i;
            while (r < row0 + rows) : (r += 1) {
                s = @mulAdd(Real, packedV(a, ld, row0, col0, r, j), packedV(a, ld, row0, col0, r, i), s);
            }
            z[j] = s;
        }
        // z = T_prev·z (upper triangular, ascending j is in place)
        j = 0;
        while (j < i) : (j += 1) {
            var s: Real = 0.0;
            var l: usize = j;
            while (l < i) : (l += 1) s = @mulAdd(Real, T[ix(j, l, ldt)], z[l], s);
            z[j] = s;
        }
        j = 0;
        while (j < i) : (j += 1) T[ix(j, i, ldt)] = -tau[col0 + i] * z[j];
        T[ix(i, i, ldt)] = tau[col0 + i];
    }
}

/// Apply `Hᵀ = I - V·Tᵀ·Vᵀ` to `C` (`_larfb!`), one column at a time so the
/// kernel needs no heap workspace. `C` is rows `[row0, row0+rows)` and
/// columns `[c0, c0+ncols)`.
fn larfbPacked(
    a: []Real,
    ld: usize,
    row0: usize,
    col0: usize,
    rows: usize,
    k: usize,
    T: []const Real,
    ldt: usize,
    c0: usize,
    ncols: usize,
) Error!void {
    if (k == 0 or ncols == 0) return;
    if (k > MAX_QR_PANEL) return error.InvalidArgument;
    var ctx = LarfbCtx{
        .a = a,
        .ld = ld,
        .row0 = row0,
        .col0 = col0,
        .rows = rows,
        .k = k,
        .T = T,
        .ldt = ldt,
        .c0 = c0,
    };
    var t: usize = 0;
    while (t < ncols) : (t += 1) larfbPackedCol(&ctx, c0 + t);
}

const LarfbCtx = struct {
    a: []Real,
    ld: usize,
    row0: usize,
    col0: usize,
    rows: usize,
    k: usize,
    T: []const Real,
    ldt: usize,
    c0: usize,
};

/// Apply the block reflector to a single trailing column (serial order).
fn larfbPackedCol(ctx: *LarfbCtx, c: usize) void {
    var w: [MAX_QR_PANEL]Real = undefined;
    const a = ctx.a;
    const ld = ctx.ld;
    var j: usize = 0;
    while (j < ctx.k) : (j += 1) {
        var s: Real = 0.0;
        var r: usize = ctx.row0 + j;
        while (r < ctx.row0 + ctx.rows) : (r += 1) {
            s = @mulAdd(Real, packedV(a, ld, ctx.row0, ctx.col0, r, j), a[ix(r, c, ld)], s);
        }
        w[j] = s;
    }
    // w <- Tᵀ·w. `T` is upper triangular, so (Tᵀw)[j] = Σ_{l≤j} T[l,j]·w[l];
    // descending j reads only not-yet-updated (old) w[l], l < j, in place.
    j = ctx.k;
    while (j > 0) {
        j -= 1;
        var s: Real = 0.0;
        var l: usize = 0;
        while (l <= j) : (l += 1) s = @mulAdd(Real, ctx.T[ix(l, j, ctx.ldt)], w[l], s);
        w[j] = s;
    }
    // C -= V·w
    var r: usize = ctx.row0;
    while (r < ctx.row0 + ctx.rows) : (r += 1) {
        var s: Real = 0.0;
        const jmax = @min(ctx.k, r - ctx.row0 + 1);
        var jj: usize = 0;
        while (jj < jmax) : (jj += 1) {
            s = @mulAdd(Real, packedV(a, ld, ctx.row0, ctx.col0, r, jj), w[jj], s);
        }
        a[ix(r, c, ld)] -= s;
    }
}

fn larfbPackedRun(ctx: *LarfbCtx, lo: usize, hi: usize) void {
    var t: usize = lo;
    while (t < hi) : (t += 1) larfbPackedCol(ctx, ctx.c0 + t);
}

fn larfbPackedOpts(
    a: []Real,
    ld: usize,
    row0: usize,
    col0: usize,
    rows: usize,
    k: usize,
    T: []const Real,
    ldt: usize,
    c0: usize,
    ncols: usize,
    opts: ThreadOptions,
) Error!void {
    if (opts.threads <= 1) return larfbPacked(a, ld, row0, col0, rows, k, T, ldt, c0, ncols);
    if (k == 0 or ncols == 0) return;
    if (k > MAX_QR_PANEL) return error.InvalidArgument;
    const work = ncols * rows * k * 2;
    const nchunks = chunksFor(work, ncols, opts);
    if (nchunks <= 1) return larfbPacked(a, ld, row0, col0, rows, k, T, ldt, c0, ncols);
    var ctx = LarfbCtx{
        .a = a,
        .ld = ld,
        .row0 = row0,
        .col0 = col0,
        .rows = rows,
        .k = k,
        .T = T,
        .ldt = ldt,
        .c0 = c0,
    };
    runChunked(LarfbCtx, &ctx, ncols, nchunks, larfbPackedRun, opts.stats);
}

/// Apply the stored reflectors in reverse (`H_{n-1}…H_0`) to a thin
/// `m`-vector, forming `Q·x = H_0·…·H_{n-1}·x` from a QR factor whose packed
/// storage is in `a` (strict lower = Householder vectors, `tau` = scalars).
pub fn qrApplyQ(a: []const Real, m: usize, n: usize, tau: []const Real, x: []Real) Error!void {
    if (a.len < m * n or tau.len < n or x.len < m) return error.DimensionMismatch;
    var k: usize = n;
    while (k > 0) {
        k -= 1;
        var s: Real = x[k];
        var r: usize = k + 1;
        while (r < m) : (r += 1) s = @mulAdd(Real, a[ix(r, k, m)], x[r], s);
        s *= tau[k];
        x[k] -= s;
        r = k + 1;
        while (r < m) : (r += 1) x[r] -= s * a[ix(r, k, m)];
    }
}

/// Least-squares solve `min ‖A·x - b‖₂` from a stored QR (`m >= n`).
/// `x` is the full `m`-vector work buffer; on return `x[0..n]` holds the
/// solution (the trailing `m-n` entries are scratch). `x` may alias `b`.
pub fn qrSolve(a: []const Real, m: usize, n: usize, tau: []const Real, b: []const Real, x: []Real) Error!void {
    if (a.len != m * n or m < n or tau.len < n or b.len < m or x.len < m) return error.DimensionMismatch;
    @memmove(x[0..m], b[0..m]);
    // y = Qᵀ·b = H_{n-1}…H_0·b: apply H_k in ascending order.
    var k: usize = 0;
    while (k < n) : (k += 1) {
        var s: Real = x[k];
        var r: usize = k + 1;
        while (r < m) : (r += 1) s = @mulAdd(Real, a[ix(r, k, m)], x[r], s);
        s *= tau[k];
        x[k] -= s;
        r = k + 1;
        while (r < m) : (r += 1) x[r] -= s * a[ix(r, k, m)];
    }
    // Back substitution on the leading n×n R.
    var j: usize = n;
    while (j > 0) {
        j -= 1;
        const d = a[ix(j, j, m)];
        if (d == 0.0) return error.SingularPivot;
        var s: Real = x[j];
        var i: usize = j + 1;
        while (i < n) : (i += 1) s = @mulAdd(Real, -a[ix(j, i, m)], x[i], s);
        x[j] = s / d;
    }
}

// ===========================================================================
// Rank, condition, det / inv
// ===========================================================================

/// Numerical rank from a stored QR: number of columns with
/// `|R[j,j]| > rtol·max|diag(R)|` (`rank(QrFactor)`, exact for `rtol <= 0`).
pub fn rankFromQr(a: []const Real, m: usize, n: usize, rtol: Real) usize {
    const kk = @min(m, n);
    var dmax: Real = 0.0;
    var j: usize = 0;
    while (j < kk) : (j += 1) {
        const d = @abs(a[ix(j, j, m)]);
        if (d > dmax) dmax = d;
    }
    const thr = if (rtol <= 0.0) 0.0 else rtol * dmax;
    var r: usize = 0;
    j = 0;
    while (j < kk) : (j += 1) {
        if (@abs(a[ix(j, j, m)]) > thr) r += 1;
    }
    return r;
}

/// Numerical rank from a column-pivoted Householder QR of the `rows×cols`
/// column-major matrix `buf` (`rows >= cols`): pivoting makes the R diagonal
/// reveal rank deficiency (Golub & Van Loan §5.4; LAPACK `dgeqp3`-style).
fn pivotedQrRank(buf: []Real, rows: usize, cols: usize, rtol: Real) usize {
    if (cols == 0 or rows == 0) return 0;
    const diag = @import("alloc.zig").smp.alloc(Real, cols) catch return rankFromQr(buf, rows, cols, rtol);
    defer @import("alloc.zig").smp.free(diag);
    var k: usize = 0;
    while (k < cols) : (k += 1) {
        var best: usize = k;
        var best_norm: Real = -1.0;
        var j: usize = k;
        while (j < cols) : (j += 1) {
            const col = buf[k + j * rows .. rows + j * rows];
            const nr = scaledNorm2(col);
            if (nr > best_norm) {
                best_norm = nr;
                best = j;
            }
        }
        if (best != k) {
            var r: usize = 0;
            while (r < rows) : (r += 1) {
                const t = buf[r + k * rows];
                buf[r + k * rows] = buf[r + best * rows];
                buf[r + best * rows] = t;
            }
        }
        const colk = buf[k + k * rows .. rows + k * rows];
        const h = householder(colk);
        diag[k] = h.sigma;
        var jj: usize = k + 1;
        while (jj < cols) : (jj += 1) {
            const colj = buf[k + jj * rows .. rows + jj * rows];
            var s: Real = 0.0;
            var r: usize = 0;
            while (r < colk.len) : (r += 1) s = @mulAdd(Real, colk[r], colj[r], s);
            const tw = h.tau * s;
            r = 0;
            while (r < colk.len) : (r += 1) colj[r] = @mulAdd(Real, -tw, colk[r], colj[r]);
        }
    }
    var dmax: Real = 0.0;
    k = 0;
    while (k < cols) : (k += 1) {
        const d = @abs(diag[k]);
        if (d > dmax) dmax = d;
    }
    const thr = if (rtol <= 0.0) 0.0 else rtol * dmax;
    var r: usize = 0;
    k = 0;
    while (k < cols) : (k += 1) {
        if (@abs(diag[k]) > thr) r += 1;
    }
    return r;
}

/// LAPACK-free numerical rank, the QR analogue of `Direct.rank(A; rtol)`
/// (which uses the native SVD). A wide `A` is reduced through `Aᵀ`. Uses
/// column pivoting so rank deficiency is reflected in the diagonal of `R`.
pub fn rank(allocator: std.mem.Allocator, a: []const Real, m: usize, n: usize, rtol: Real) !usize {
    if (a.len != m * n) return error.DimensionMismatch;
    if (m == 0 or n == 0) return 0;
    const rows = @max(m, n);
    const cols = @min(m, n);
    const buf = try allocator.alloc(Real, rows * cols);
    defer allocator.free(buf);
    if (m >= n) {
        @memcpy(buf, a);
    } else {
        transpose(buf, a, m, n);
    }
    return pivotedQrRank(buf, rows, cols, rtol);
}

/// Default relative rank tolerance `min(m,n)·eps(Float64)`, mirroring
/// `Direct._rank_rtol` / `LinearAlgebra.rank`.
pub fn defaultRankRtol(m: usize, n: usize) Real {
    return @as(Real, @floatFromInt(@min(m, n))) * real_eps;
}

/// Cheap condition estimate from the diagonal of an LU factor:
/// `max|Uᵢᵢ| / min|Uᵢᵢ|`, `Inf` for an exactly singular diagonal
/// (`Direct.condition(F::LuFactor)`).
pub fn conditionLu(a: []const Real, n: usize) Real {
    if (n == 0) return 1.0;
    var dmax: Real = 0.0;
    var dmin: Real = std.math.inf(Real);
    var j: usize = 0;
    while (j < n) : (j += 1) {
        const d = @abs(a[ix(j, j, n)]);
        if (d > dmax) dmax = d;
        if (d < dmin) dmin = d;
    }
    if (dmin == 0.0) return std.math.inf(Real);
    return dmax / dmin;
}

/// Cholesky condition estimate `(max|Lᵢᵢ| / min|Lᵢᵢ|)²`
/// (`Direct.condition(F::SimplicialFactor)`), `Inf` for a zero diagonal.
pub fn conditionCholL(a: []const Real, n: usize) Real {
    if (n == 0) return 1.0;
    var dmax: Real = 0.0;
    var dmin: Real = std.math.inf(Real);
    var j: usize = 0;
    while (j < n) : (j += 1) {
        const d = @abs(a[ix(j, j, n)]);
        if (d > dmax) dmax = d;
        if (d < dmin) dmin = d;
    }
    if (dmin == 0.0) return std.math.inf(Real);
    const r = dmax / dmin;
    return r * r;
}

/// Upper Cholesky condition estimate `(max|Uᵢᵢ| / min|Uᵢᵢ|)²`.
pub fn conditionCholU(a: []const Real, n: usize) Real {
    return conditionCholL(a, n);
}

/// QR condition estimate `max|Rᵢᵢ| / min|Rᵢᵢ|`
/// (`Direct.condition(F::QrFactor)`), `Inf` for a zero diagonal.
pub fn conditionQr(a: []const Real, m: usize, n: usize) Real {
    const kk = @min(m, n);
    if (kk == 0) return 1.0;
    var dmax: Real = 0.0;
    var dmin: Real = std.math.inf(Real);
    var j: usize = 0;
    while (j < kk) : (j += 1) {
        const d = @abs(a[ix(j, j, m)]);
        if (d > dmax) dmax = d;
        if (d < dmin) dmin = d;
    }
    if (dmin == 0.0) return std.math.inf(Real);
    return dmax / dmin;
}

/// Closed-form 3×3 determinant (first-row cofactor expansion, no division),
/// the `Direct._det3` fast path that stays exactly zero for singular inputs.
pub fn det3(a: []const Real) Real {
    const a11 = a[ix(0, 0, 3)];
    const a12 = a[ix(0, 1, 3)];
    const a13 = a[ix(0, 2, 3)];
    const a21 = a[ix(1, 0, 3)];
    const a22 = a[ix(1, 1, 3)];
    const a23 = a[ix(1, 2, 3)];
    const a31 = a[ix(2, 0, 3)];
    const a32 = a[ix(2, 1, 3)];
    const a33 = a[ix(2, 2, 3)];
    return a11 * (a22 * a33 - a23 * a32) -
        a12 * (a21 * a33 - a23 * a31) +
        a13 * (a21 * a32 - a22 * a31);
}

/// Native determinant (internal dense helper): 3×3 closed form, otherwise LU with the
/// natural ordering and `sign(perm)·exp(Σ log|Uᵢᵢ|)`; exactly `0` when the
/// factor has a zero pivot (`isfinite(log|det|) ? … : 0`).
pub fn det(allocator: std.mem.Allocator, a: []const Real, n: usize, out: *Real) !void {
    if (a.len != n * n) return error.DimensionMismatch;
    if (n == 0) {
        out.* = 1.0;
        return;
    }
    if (n == 1) {
        out.* = a[0];
        return;
    }
    if (n == 3) {
        out.* = det3(a);
        return;
    }
    const buf = try allocator.alloc(Real, n * n);
    defer allocator.free(buf);
    @memcpy(buf, a);
    const ipiv = try allocator.alloc(usize, n);
    defer allocator.free(ipiv);
    var zero_pivot: usize = 0;
    try lu(buf, n, ipiv, &zero_pivot);
    var logd: Real = 0.0;
    var sign: Real = 1.0;
    var j: usize = 0;
    while (j < n) : (j += 1) {
        const u = buf[ix(j, j, n)];
        if (u == 0.0) {
            out.* = 0.0;
            return;
        }
        logd += @log(@abs(u));
        if (u < 0.0) sign = -sign;
        if (ipiv[j] != j) sign = -sign;
    }
    out.* = if (std.math.isFinite(logd)) sign * @exp(logd) else 0.0;
}

/// Native inverse (internal dense helper): LU with the natural ordering and one
/// multi-RHS solve against the identity.
pub fn inv(allocator: std.mem.Allocator, a: []const Real, n: usize, out: []Real) !void {
    if (a.len != n * n or out.len < n * n) return error.DimensionMismatch;
    if (n == 0) return;
    if (n == 1) {
        if (a[0] == 0.0) return error.SingularPivot;
        out[0] = 1.0 / a[0];
        return;
    }
    const buf = try allocator.alloc(Real, n * n);
    defer allocator.free(buf);
    @memcpy(buf, a);
    const ipiv = try allocator.alloc(usize, n);
    defer allocator.free(ipiv);
    try lu(buf, n, ipiv, null);
    setIdentity(out[0 .. n * n], n);
    try luSolveMat(buf, n, ipiv, out, n, null);
}

// ===========================================================================
// Triangular solves
// ===========================================================================

/// Try an OpenBLAS triangular solve `op(A)·X = B` (left, column-major,
/// `n×nrhs`). Returns `false` below the work gate, without OpenBLAS, or when
/// a zero diagonal must be reported by the exact scalar path.
fn tryTrsmLeft(
    a: []const Real,
    n: usize,
    B: []Real,
    nrhs: usize,
    upper: bool,
    trans: bool,
    unit: bool,
) bool {
    if (n == 0 or nrhs == 0) return false;
    if (!blasGateOn()) return false;
    if (n < 64) return false;
    const nn = std.math.mul(usize, n, n) catch return false;
    const work = std.math.mul(usize, nn, nrhs) catch return false;
    if (work < blas3_min_work) return false;
    if (!unit) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            if (a[ix(j, j, n)] == 0.0) return false;
        }
    }
    const side: i32 = 141; // CblasLeft
    const uplo: i32 = if (upper) 121 else 122; // Upper / Lower
    const tr: i32 = if (trans) 112 else 111; // Trans / NoTrans
    const diag: i32 = if (unit) 132 else 131; // Unit / NonUnit
    const fn32 = cblasTrsmFn();
    const fn64 = cblasTrsm64Fn();
    if (fn32 == null and fn64 == null) return false;
    const tr_work: u128 = @as(u128, n) * @as(u128, n) * @as(u128, nrhs) / 2;
    var hg = host_blas.guard(.trsm, tr_work);
    defer hg.end();
    if (fn32) |f| {
        f(102, side, uplo, tr, diag, @intCast(n), @intCast(nrhs), 1, @ptrCast(a.ptr), @intCast(n), @ptrCast(B.ptr), @intCast(n));
        return true;
    }
    if (fn64) |f| {
        f(102, side, uplo, tr, diag, @intCast(n), @intCast(nrhs), 1, @ptrCast(a.ptr), @intCast(n), @ptrCast(B.ptr), @intCast(n));
        return true;
    }
    return false;
}

/// Forward substitution `L·x = b` (unit diagonal if `unit`). A zero diagonal
/// yields `error.SingularPivot` and its 1-based column in `pivot_k`.
pub fn solveLower(a: []const Real, n: usize, b: []Real, unit: bool, pivot_k: ?*usize) Error!void {
    if (a.len < n * n or b.len < n) return error.DimensionMismatch;
    if (pivot_k) |pk| pk.* = 0;
    if (tryTrsmLeft(a, n, b[0..n], 1, false, false, unit)) return;
    var j: usize = 0;
    while (j < n) : (j += 1) {
        if (!unit) {
            const d = a[ix(j, j, n)];
            if (d == 0.0) {
                if (pivot_k) |pk| pk.* = j + 1;
                return error.SingularPivot;
            }
            b[j] /= d;
        }
        const bj = b[j];
        var i: usize = j + 1;
        while (i < n) : (i += 1) b[i] = @mulAdd(Real, -a[ix(i, j, n)], bj, b[i]);
    }
}

/// Back substitution `U·x = b` (unit diagonal if `unit`).
pub fn solveUpper(a: []const Real, n: usize, b: []Real, unit: bool, pivot_k: ?*usize) Error!void {
    if (a.len < n * n or b.len < n) return error.DimensionMismatch;
    if (pivot_k) |pk| pk.* = 0;
    if (tryTrsmLeft(a, n, b[0..n], 1, true, false, unit)) return;
    var j: usize = n;
    while (j > 0) {
        j -= 1;
        var s: Real = b[j];
        var i: usize = j + 1;
        while (i < n) : (i += 1) s = @mulAdd(Real, -a[ix(j, i, n)], b[i], s);
        if (!unit) {
            const d = a[ix(j, j, n)];
            if (d == 0.0) {
                if (pivot_k) |pk| pk.* = j + 1;
                return error.SingularPivot;
            }
            s /= d;
        }
        b[j] = s;
    }
}

/// Back substitution `Lᵀ·x = b`.
pub fn solveLowerTranspose(a: []const Real, n: usize, b: []Real, unit: bool, pivot_k: ?*usize) Error!void {
    if (a.len < n * n or b.len < n) return error.DimensionMismatch;
    if (pivot_k) |pk| pk.* = 0;
    if (tryTrsmLeft(a, n, b[0..n], 1, false, true, unit)) return;
    var j: usize = n;
    while (j > 0) {
        j -= 1;
        var s: Real = b[j];
        var i: usize = j + 1;
        while (i < n) : (i += 1) s = @mulAdd(Real, -a[ix(i, j, n)], b[i], s);
        if (!unit) {
            const d = a[ix(j, j, n)];
            if (d == 0.0) {
                if (pivot_k) |pk| pk.* = j + 1;
                return error.SingularPivot;
            }
            s /= d;
        }
        b[j] = s;
    }
}

/// Forward substitution `Uᵀ·x = b`.
pub fn solveUpperTranspose(a: []const Real, n: usize, b: []Real, unit: bool, pivot_k: ?*usize) Error!void {
    if (a.len < n * n or b.len < n) return error.DimensionMismatch;
    if (pivot_k) |pk| pk.* = 0;
    if (tryTrsmLeft(a, n, b[0..n], 1, true, true, unit)) return;
    var j: usize = 0;
    while (j < n) : (j += 1) {
        var s: Real = b[j];
        var i: usize = 0;
        while (i < j) : (i += 1) s = @mulAdd(Real, -a[ix(i, j, n)], b[i], s);
        if (!unit) {
            const d = a[ix(j, j, n)];
            if (d == 0.0) {
                if (pivot_k) |pk| pk.* = j + 1;
                return error.SingularPivot;
            }
            s /= d;
        }
        b[j] = s;
    }
}

/// Multi-RHS forward solve `L·X = B` (`B` is `n×nrhs` column-major).
pub fn solveLowerMat(a: []const Real, n: usize, B: []Real, nrhs: usize, unit: bool, pivot_k: ?*usize) Error!void {
    if (a.len < n * n or B.len < n * nrhs) return error.DimensionMismatch;
    if (pivot_k) |pk| pk.* = 0;
    if (tryTrsmLeft(a, n, B[0 .. n * nrhs], nrhs, false, false, unit)) return;
    var c: usize = 0;
    while (c < nrhs) : (c += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            if (!unit) {
                const d = a[ix(j, j, n)];
                if (d == 0.0) {
                    if (pivot_k) |pk| pk.* = j + 1;
                    return error.SingularPivot;
                }
                B[ix(j, c, n)] /= d;
            }
            const bj = B[ix(j, c, n)];
            var i: usize = j + 1;
            while (i < n) : (i += 1) B[ix(i, c, n)] = @mulAdd(Real, -a[ix(i, j, n)], bj, B[ix(i, c, n)]);
        }
    }
}

/// Multi-RHS back solve `U·X = B`.
pub fn solveUpperMat(a: []const Real, n: usize, B: []Real, nrhs: usize, unit: bool, pivot_k: ?*usize) Error!void {
    if (a.len < n * n or B.len < n * nrhs) return error.DimensionMismatch;
    if (pivot_k) |pk| pk.* = 0;
    if (tryTrsmLeft(a, n, B[0 .. n * nrhs], nrhs, true, false, unit)) return;
    var c: usize = 0;
    while (c < nrhs) : (c += 1) {
        var j: usize = n;
        while (j > 0) {
            j -= 1;
            var s: Real = B[ix(j, c, n)];
            var i: usize = j + 1;
            while (i < n) : (i += 1) s = @mulAdd(Real, -a[ix(j, i, n)], B[ix(i, c, n)], s);
            if (!unit) {
                const d = a[ix(j, j, n)];
                if (d == 0.0) {
                    if (pivot_k) |pk| pk.* = j + 1;
                    return error.SingularPivot;
                }
                s /= d;
            }
            B[ix(j, c, n)] = s;
        }
    }
}

/// Symmetric solve `A·x = b` with a lower Cholesky factor: `L·y = b`,
/// `Lᵀ·x = y`.
pub fn solveCholLower(a: []const Real, n: usize, b: []Real, pivot_k: ?*usize) Error!void {
    try solveLower(a, n, b, false, pivot_k);
    try solveLowerTranspose(a, n, b, false, pivot_k);
}

/// Symmetric solve `A·x = b` with an upper Cholesky factor: `Uᵀ·y = b`,
/// `U·x = y`.
pub fn solveCholUpper(a: []const Real, n: usize, b: []Real, pivot_k: ?*usize) Error!void {
    try solveUpperTranspose(a, n, b, false, pivot_k);
    try solveUpper(a, n, b, false, pivot_k);
}

// ===========================================================================
// Matrix helpers: multiply, power, norms, transpose
// ===========================================================================

/// Frobenius norm `sqrt(Σ aᵢⱼ²)` (`LinearAlgebra.norm(A)`).
pub fn normF(a: []const Real) Real {
    return scaledNorm2(a);
}

/// Matrix 1-norm: maximum absolute column sum.
pub fn norm1(a: []const Real, m: usize, n: usize) Real {
    var best: Real = 0.0;
    var c: usize = 0;
    while (c < n) : (c += 1) {
        var s: Real = 0.0;
        var r: usize = 0;
        while (r < m) : (r += 1) s += @abs(a[ix(r, c, m)]);
        if (s > best) best = s;
    }
    return best;
}

/// Matrix ∞-norm: maximum absolute row sum.
pub fn normInf(a: []const Real, m: usize, n: usize) Real {
    var best: Real = 0.0;
    var r: usize = 0;
    while (r < m) : (r += 1) {
        var s: Real = 0.0;
        var c: usize = 0;
        while (c < n) : (c += 1) s += @abs(a[ix(r, c, m)]);
        if (s > best) best = s;
    }
    return best;
}

/// Maximum absolute entry.
pub fn normMax(a: []const Real) Real {
    var best: Real = 0.0;
    for (a) |v| {
        const x = @abs(v);
        if (x > best) best = x;
    }
    return best;
}

/// `out <- A·B` (`out` must not alias `a` or `b`): `m×k` times `k×n`,
/// vectorized FMA over the contiguous row index.
pub fn matmul(out: []Real, a: []const Real, b: []const Real, m: usize, k: usize, n: usize) Error!void {
    return matmulOpts(out, a, b, m, k, n, .{});
}

/// Threaded variant of `matmul`: output columns are independent and each
/// worker keeps the ascending `l` reduction, so `out` is bitwise identical for
/// any `opts.threads` (`threads = 1` runs the historical serial path).
pub fn matmulOpts(
    out: []Real,
    a: []const Real,
    b: []const Real,
    m: usize,
    k: usize,
    n: usize,
    opts: ThreadOptions,
) Error!void {
    if (out.len < m * n or a.len < m * k or b.len < k * n) return error.DimensionMismatch;
    if (m >= 4 and n >= 4 and k >= blas3_min_k and m * n * k >= blas3_min_work) {
        // `out` (m×n column-major) = A·B. Its row-major view is
        // `(A·B)ᵀ = Bᵀ·Aᵀ`, and the row-major views of the operands are
        // exactly `Bᵀ`/`Aᵀ`, so `gemmNn` needs no pack at all.
        const ws = lockBlasWs(opts.threads);
        defer unlockBlasWs();
        return RealBlas.gemmNn(ws, out, m, b, k, a, m, n, m, k, 1, 0, opts.threads, opts.min_elems);
    }
    if (opts.threads <= 1) return matmulSerial(out, a, b, m, k, n);
    const work = m * k * n;
    const nchunks = chunksFor(work, n, opts);
    if (nchunks <= 1) return matmulSerial(out, a, b, m, k, n);
    var ctx = MatmulCtx{ .out = out, .a = a, .b = b, .m = m, .k = k };
    runChunked(MatmulCtx, &ctx, n, nchunks, matmulRun, opts.stats);
}

const MatmulCtx = struct {
    out: []Real,
    a: []const Real,
    b: []const Real,
    m: usize,
    k: usize,
};

fn matmulRun(ctx: *MatmulCtx, lo: usize, hi: usize) void {
    const V = @Vector(4, Real);
    const m = ctx.m;
    var c: usize = lo;
    while (c < hi) : (c += 1) {
        @memset(ctx.out[ix(0, c, m) .. ix(0, c, m) + m], 0.0);
        var l: usize = 0;
        while (l < ctx.k) : (l += 1) {
            const scale = ctx.b[ix(l, c, ctx.k)];
            const sv: V = @splat(scale);
            var i: usize = 0;
            while (i + 4 <= m) : (i += 4) {
                var ov: V = ctx.out[ix(i, c, m)..][0..4].*;
                const av: V = ctx.a[ix(i, l, m)..][0..4].*;
                ov = @mulAdd(V, av, sv, ov);
                ctx.out[ix(i, c, m)..][0..4].* = ov;
            }
            while (i < m) : (i += 1) {
                ctx.out[ix(i, c, m)] = @mulAdd(Real, ctx.a[ix(i, l, m)], scale, ctx.out[ix(i, c, m)]);
            }
        }
    }
}

fn matmulSerial(out: []Real, a: []const Real, b: []const Real, m: usize, k: usize, n: usize) void {
    var ctx = MatmulCtx{ .out = out, .a = a, .b = b, .m = m, .k = k };
    matmulRun(&ctx, 0, n);
}

/// `y <- α·A·x + β·y` reading only the lower triangle of the symmetric `A`
/// (`Direct/blas.jl::_symv!` with `uplo = 'L'`).
pub fn symvLower(y: []Real, a: []const Real, x: []const Real, n: usize, alpha: Real, beta: Real) Error!void {
    if (y.len < n or x.len < n or a.len < n * n) return error.DimensionMismatch;
    if (n >= 128 and blasGateOn()) {
        const nn = std.math.mul(usize, n, n) catch std.math.maxInt(usize);
        if (nn >= blas3_min_work) {
            const fn32 = cblasSymvFn();
            const fn64 = cblasSymv64Fn();
            if (fn32 != null or fn64 != null) {
                const work: u128 = @as(u128, n) * @as(u128, n);
                var hg = host_blas.guard(.gemv, work);
                defer hg.end();
                if (fn32) |f| {
                    f(102, 122, @intCast(n), alpha, @ptrCast(a.ptr), @intCast(n), @ptrCast(x.ptr), 1, beta, @ptrCast(y.ptr), 1);
                    return;
                }
                if (fn64) |f| {
                    f(102, 122, @intCast(n), alpha, @ptrCast(a.ptr), @intCast(n), @ptrCast(x.ptr), 1, beta, @ptrCast(y.ptr), 1);
                    return;
                }
            }
        }
    }
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var s: Real = 0.0;
        var j: usize = 0;
        while (j < i) : (j += 1) s = @mulAdd(Real, a[ix(i, j, n)], x[j], s);
        s = @mulAdd(Real, a[ix(i, i, n)], x[i], s);
        j = i + 1;
        while (j < n) : (j += 1) s = @mulAdd(Real, a[ix(j, i, n)], x[j], s);
        y[i] = if (beta == 0.0) alpha * s else alpha * s + beta * y[i];
    }
}

/// `C <- α·A·Aᵀ + β·C`, lower triangle only (`Direct/blas.jl::_syrk!`; the
/// real specialization of `_herk!` as well).
pub fn syrkLower(c: []Real, a: []const Real, n: usize, k: usize, alpha: Real, beta: Real) Error!void {
    return syrkLowerOpts(c, a, n, k, alpha, beta, .{});
}

/// Threaded variant of `syrkLower`: columns of the lower triangle are
/// independent and each keeps the ascending `l` reduction, so `c` is bitwise
/// identical for any `opts.threads` (`threads = 1` is the serial path).
/// Scale the lower triangle of the column-major `n×n` `c` by `beta`
/// (`beta = 0` zeroes it).
fn scaleLowerCm(c: []Real, n: usize, beta: Real) void {
    if (beta == 1.0) return;
    var j: usize = 0;
    while (j < n) : (j += 1) {
        var i: usize = j;
        while (i < n) : (i += 1) {
            if (beta == 0.0) c[ix(i, j, n)] = 0.0 else c[ix(i, j, n)] *= beta;
        }
    }
}

pub fn syrkLowerOpts(
    c: []Real,
    a: []const Real,
    n: usize,
    k: usize,
    alpha: Real,
    beta: Real,
    opts: ThreadOptions,
) Error!void {
    if (c.len < n * n or a.len < n * k) return error.DimensionMismatch;
    if (n >= 8 and k >= blas3_min_k and n * n * k >= blas3_min_work) {
        const front = RealFront(Real);
        const ws = lockBlasWs(opts.threads);
        defer unlockBlasWs();
        const pac = ensurePack(n * k);
        if (pac.len >= n * k) {
            // Beta-scale the lower triangle, then do the update through the
            // row-major view (the symmetric full square; the upper triangle
            // is outside the documented contract).
            scaleLowerCm(c, n, beta);
            try front.rankK(ws, pac, c, n, 0, n, a, n, 0, k, alpha, opts.threads, opts.min_elems);
            return;
        }
    }
    if (opts.threads <= 1) return syrkLowerSerial(c, a, n, k, alpha, beta);
    const work = n * (n + 1) / 2 * k;
    const nchunks = chunksFor(work, n, opts);
    if (nchunks <= 1) return syrkLowerSerial(c, a, n, k, alpha, beta);
    var ctx = SyrkCtx{ .c = c, .a = a, .n = n, .k = k, .alpha = alpha, .beta = beta };
    runChunked(SyrkCtx, &ctx, n, nchunks, syrkLowerRun, opts.stats);
}

const SyrkCtx = struct {
    c: []Real,
    a: []const Real,
    n: usize,
    k: usize,
    alpha: Real,
    beta: Real,
};

fn syrkLowerRun(ctx: *SyrkCtx, lo: usize, hi: usize) void {
    const n = ctx.n;
    var j: usize = lo;
    while (j < hi) : (j += 1) {
        var i: usize = j;
        while (i < n) : (i += 1) {
            var s: Real = 0.0;
            var l: usize = 0;
            while (l < ctx.k) : (l += 1) s = @mulAdd(Real, ctx.a[ix(i, l, n)], ctx.a[ix(j, l, n)], s);
            ctx.c[ix(i, j, n)] = if (ctx.beta == 0.0)
                ctx.alpha * s
            else
                ctx.alpha * s + ctx.beta * ctx.c[ix(i, j, n)];
        }
    }
}

fn syrkLowerSerial(c: []Real, a: []const Real, n: usize, k: usize, alpha: Real, beta: Real) void {
    var ctx = SyrkCtx{ .c = c, .a = a, .n = n, .k = k, .alpha = alpha, .beta = beta };
    syrkLowerRun(&ctx, 0, n);
}

/// `C <- α·(A·Bᵀ + B·Aᵀ) + β·C`, lower triangle only
/// (`Direct/blas.jl::_syr2k!`).
pub fn syr2kLower(c: []Real, a: []const Real, b: []const Real, n: usize, k: usize, alpha: Real, beta: Real) Error!void {
    return syr2kLowerOpts(c, a, b, n, k, alpha, beta, .{});
}

/// Threaded variant of `syr2kLower`; same column partition and reduction
/// order as `syrkLowerOpts`.
pub fn syr2kLowerOpts(
    c: []Real,
    a: []const Real,
    b: []const Real,
    n: usize,
    k: usize,
    alpha: Real,
    beta: Real,
    opts: ThreadOptions,
) Error!void {
    if (c.len < n * n or a.len < n * k or b.len < n * k) return error.DimensionMismatch;
    if (n >= 8 and k >= blas3_min_k and blasGateOn()) {
        const nn = std.math.mul(usize, n, n) catch std.math.maxInt(usize);
        const work = std.math.mul(usize, nn, k) catch std.math.maxInt(usize);
        if (work >= blas3_min_work) {
            const fn32 = cblasSyr2kFn();
            const fn64 = cblasSyr2k64Fn();
            if (fn32 != null or fn64 != null) {
                const swork: u128 = @as(u128, n) * @as(u128, n) * @as(u128, k) / 2;
                var hg = host_blas.guard(.syrk, swork);
                defer hg.end();
                if (fn32) |f| {
                    f(102, 122, 111, @intCast(n), @intCast(k), alpha, @ptrCast(a.ptr), @intCast(n), @ptrCast(b.ptr), @intCast(n), beta, @ptrCast(c.ptr), @intCast(n));
                    return;
                }
                if (fn64) |f| {
                    f(102, 122, 111, @intCast(n), @intCast(k), alpha, @ptrCast(a.ptr), @intCast(n), @ptrCast(b.ptr), @intCast(n), beta, @ptrCast(c.ptr), @intCast(n));
                    return;
                }
            }
        }
    }
    if (opts.threads <= 1) return syr2kLowerSerial(c, a, b, n, k, alpha, beta);
    const work = n * (n + 1) / 2 * k * 2;
    const nchunks = chunksFor(work, n, opts);
    if (nchunks <= 1) return syr2kLowerSerial(c, a, b, n, k, alpha, beta);
    var ctx = Syr2kCtx{ .c = c, .a = a, .b = b, .n = n, .k = k, .alpha = alpha, .beta = beta };
    runChunked(Syr2kCtx, &ctx, n, nchunks, syr2kLowerRun, opts.stats);
}

const Syr2kCtx = struct {
    c: []Real,
    a: []const Real,
    b: []const Real,
    n: usize,
    k: usize,
    alpha: Real,
    beta: Real,
};

fn syr2kLowerRun(ctx: *Syr2kCtx, lo: usize, hi: usize) void {
    const n = ctx.n;
    var j: usize = lo;
    while (j < hi) : (j += 1) {
        var i: usize = j;
        while (i < n) : (i += 1) {
            var s: Real = 0.0;
            var l: usize = 0;
            while (l < ctx.k) : (l += 1) {
                s = @mulAdd(Real, ctx.a[ix(i, l, n)], ctx.b[ix(j, l, n)], s);
                s = @mulAdd(Real, ctx.b[ix(i, l, n)], ctx.a[ix(j, l, n)], s);
            }
            ctx.c[ix(i, j, n)] = if (ctx.beta == 0.0)
                ctx.alpha * s
            else
                ctx.alpha * s + ctx.beta * ctx.c[ix(i, j, n)];
        }
    }
}

fn syr2kLowerSerial(c: []Real, a: []const Real, b: []const Real, n: usize, k: usize, alpha: Real, beta: Real) void {
    var ctx = Syr2kCtx{ .c = c, .a = a, .b = b, .n = n, .k = k, .alpha = alpha, .beta = beta };
    syr2kLowerRun(&ctx, 0, n);
}

/// `out <- a^p` for `p >= 0` by binary exponentiation; `p = 0` is the
/// identity. `scratch` must hold at least `3·n·n` doubles and `out` at least
/// `n·n`; `out` may alias `a` (the base is copied into `scratch` first).
pub fn matPow(out: []Real, scratch: []Real, a: []const Real, n: usize, p: usize) Error!void {
    const n2 = n * n;
    if (out.len < n2 or a.len < n2 or scratch.len < 3 * n2) return error.DimensionMismatch;
    var base = scratch[0..n2];
    var acc = scratch[n2 .. 2 * n2];
    var prod = scratch[2 * n2 .. 3 * n2];
    @memcpy(base, a[0..n2]);
    setIdentity(acc, n);
    var e = p;
    while (e > 0) {
        if (e & 1 == 1) {
            try matmul(prod, acc, base, n, n, n);
            const t = acc;
            acc = prod;
            prod = t;
        }
        e >>= 1;
        if (e > 0) {
            try matmul(prod, base, base, n, n, n);
            const t = base;
            base = prod;
            prod = t;
        }
    }
    @memcpy(out[0..n2], acc);
}

/// `out <- aᵀ`: `a` is `m×n` (column-major), `out` is `n×m`.
pub fn transpose(out: []Real, a: []const Real, m: usize, n: usize) void {
    var j: usize = 0;
    while (j < n) : (j += 1) {
        var i: usize = 0;
        while (i < m) : (i += 1) out[ix(j, i, n)] = a[ix(i, j, m)];
    }
}

// ===========================================================================
// Tests
// ===========================================================================

const testing = std.testing;

/// Test roundoff threshold: `t64` in the default build, `t32` for f32
/// (`f32` accumulates about `eps(Real)/eps(f64)` more roundoff).
fn testTol(comptime t64: f64, comptime t32: f64) Real {
    return if (@sizeOf(Real) == 4) @floatCast(t32) else @floatCast(t64);
}

fn expectCloseSlice(got: []const Real, want: []const Real, tol: Real) !void {
    try testing.expectEqual(want.len, got.len);
    for (got, want) |g, w| {
        try testing.expectApproxEqAbs(w, g, tol + tol * @abs(w));
    }
}

/// Compare the lower triangles of two column-major `n×n` matrices.
fn expectLowerClose(got: []const Real, want: []const Real, n: usize, tol: Real) !void {
    var j: usize = 0;
    while (j < n) : (j += 1) {
        var i: usize = j;
        while (i < n) : (i += 1) {
            const g = got[ix(i, j, n)];
            const w = want[ix(i, j, n)];
            try testing.expectApproxEqAbs(w, g, tol + tol * @abs(w));
        }
    }
}

/// Compare the upper triangles of two column-major `n×n` matrices.
fn expectUpperClose(got: []const Real, want: []const Real, n: usize, tol: Real) !void {
    var j: usize = 0;
    while (j < n) : (j += 1) {
        var i: usize = 0;
        while (i <= j) : (i += 1) {
            const g = got[ix(i, j, n)];
            const w = want[ix(i, j, n)];
            try testing.expectApproxEqAbs(w, g, tol + tol * @abs(w));
        }
    }
}

fn lcgNext(state: *u64) Real {
    state.* = state.* *% 6364136223846793005 +% 1442695040888963407;
    return @as(Real, @floatFromInt(state.* >> 11)) / 9007199254740992.0 - 1.0;
}

fn fillRandom(v: []Real, seed: u64) void {
    var st = seed;
    for (v) |*x| x.* = lcgNext(&st);
}

fn buildSpd(a: []Real, tmp: []Real, tmp2: []Real, n: usize, seed: u64) !void {
    fillRandom(tmp[0 .. n * n], seed);
    transpose(tmp2[0 .. n * n], tmp[0 .. n * n], n, n);
    try matmul(a[0 .. n * n], tmp2[0 .. n * n], tmp[0 .. n * n], n, n, n);
    var i: usize = 0;
    while (i < n) : (i += 1) a[ix(i, i, n)] += @as(Real, @floatFromInt(n));
}

/// `max|L·Lᵀ - A|`, reading `L` as lower-triangular (only the stored lower
/// triangle of the factor is meaningful).
fn cholLowerResid(l: []const Real, orig: []const Real, n: usize) Real {
    var worst: Real = 0.0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var s: Real = 0.0;
            var k: usize = 0;
            while (k < n) : (k += 1) {
                const lik: Real = if (i >= k) l[ix(i, k, n)] else 0.0;
                const ljk: Real = if (j >= k) l[ix(j, k, n)] else 0.0;
                s = @mulAdd(Real, lik, ljk, s);
            }
            const d = @abs(s - orig[ix(i, j, n)]);
            if (d > worst) worst = d;
        }
    }
    return worst;
}

/// `max|Uᵀ·U - A|`, reading `U` as upper-triangular.
fn cholUpperResid(u: []const Real, orig: []const Real, n: usize) Real {
    var worst: Real = 0.0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var s: Real = 0.0;
            var k: usize = 0;
            while (k < n) : (k += 1) {
                const uki: Real = if (k <= i) u[ix(k, i, n)] else 0.0;
                const ukj: Real = if (k <= j) u[ix(k, j, n)] else 0.0;
                s = @mulAdd(Real, uki, ukj, s);
            }
            const d = @abs(s - orig[ix(i, j, n)]);
            if (d > worst) worst = d;
        }
    }
    return worst;
}

fn luResid(f: []const Real, ipiv: []const usize, orig: []const Real, n: usize, p: []usize) Real {
    luRowPerm(ipiv, p, n);
    var worst: Real = 0.0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var s: Real = 0.0;
            var k: usize = 0;
            while (k < n) : (k += 1) {
                const l: Real = if (i > k) f[ix(i, k, n)] else if (i == k) 1.0 else 0.0;
                const u: Real = if (k <= j) f[ix(k, j, n)] else 0.0;
                s = @mulAdd(Real, l, u, s);
            }
            const d = @abs(s - orig[ix(p[i], j, n)]);
            if (d > worst) worst = d;
        }
    }
    return worst;
}

test "householder: 2-vector sign convention" {
    var x = [_]Real{ 3.0, 4.0 };
    const h = householder(&x);
    try testing.expectApproxEqAbs(@as(Real, -5.0), h.sigma, 1e-15);
    try testing.expectApproxEqAbs(@as(Real, 1.6), h.tau, 1e-14);
    try testing.expectApproxEqAbs(@as(Real, 1.0), x[0], 1e-15);
    try testing.expectApproxEqAbs(@as(Real, 0.5), x[1], 1e-15);
}

test "chol lower: known 3x3 factor and residual" {
    const orig = [_]Real{ 4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0 };
    var a = orig;
    try cholLower(&a, 3, true, null);
    const want = [_]Real{
        2.0, 0.5,             0.0,
        0.0, 1.6583123951777, 0.6030226891555273,
        0.0, 0.0,             1.2792042981336627,
    };
    try expectLowerClose(&a, &want, 3, testTol(1e-12, 1e-6));
    try testing.expect(cholLowerResid(&a, &orig, 3) < testTol(1e-13, 1e-5));
}

test "chol lower: blocked equals unblocked and residual" {
    const n = 37;
    const allocator = testing.allocator;
    const a = try allocator.alloc(Real, n * n);
    defer allocator.free(a);
    const tmp = try allocator.alloc(Real, n * n);
    defer allocator.free(tmp);
    const tmp2 = try allocator.alloc(Real, n * n);
    defer allocator.free(tmp2);
    try buildSpd(a, tmp, tmp2, n, 0x51D5);
    const orig = try allocator.dupe(Real, a);
    defer allocator.free(orig);

    const lb = try allocator.dupe(Real, a);
    defer allocator.free(lb);
    const luo = try allocator.dupe(Real, a);
    defer allocator.free(luo);
    try cholLowerBlocked(lb, n, NB_CHOL, true, null);
    try cholLowerUnblocked(luo, n, true, null);
    try expectLowerClose(lb, luo, n, testTol(1e-9, 1e-4));
    try testing.expect(cholLowerResid(lb, orig, n) < testTol(1e-9, 1e-4));
    try testing.expect(cholLowerResid(luo, orig, n) < testTol(1e-9, 1e-4));
}

test "chol lower: non-PD error and check=false fallback" {
    var a = [_]Real{ 1.0, 0.0, 0.0, -1.0 };
    var pivot: usize = 0;
    try testing.expectError(error.NotPositiveDefinite, cholLowerUnblocked(&a, 2, true, &pivot));
    try testing.expectEqual(@as(usize, 2), pivot);

    var b = [_]Real{ 1.0, 0.0, 0.0, -1.0 };
    try cholLowerUnblocked(&b, 2, false, null);
    try testing.expectApproxEqAbs(@as(Real, 1.0), b[3], 1e-15);
}

test "chol upper: equals transposed lower and blocked==unblocked" {
    const n = 37;
    const allocator = testing.allocator;
    const a = try allocator.alloc(Real, n * n);
    defer allocator.free(a);
    const tmp = try allocator.alloc(Real, n * n);
    defer allocator.free(tmp);
    const tmp2 = try allocator.alloc(Real, n * n);
    defer allocator.free(tmp2);
    try buildSpd(a, tmp, tmp2, n, 0xA17E);
    const orig = try allocator.dupe(Real, a);
    defer allocator.free(orig);

    const ub = try allocator.dupe(Real, a);
    defer allocator.free(ub);
    const uu = try allocator.dupe(Real, a);
    defer allocator.free(uu);
    try cholUpperBlocked(ub, n, NB_CHOL, true, null);
    try cholUpperUnblocked(uu, n, true, null);
    try expectUpperClose(ub, uu, n, testTol(1e-9, 1e-4));
    try testing.expect(cholUpperResid(ub, orig, n) < testTol(1e-9, 1e-4));

    // U from A = UᵀU must equal Lᵀ from A = L·Lᵀ.
    const l = try allocator.dupe(Real, a);
    defer allocator.free(l);
    try cholLowerUnblocked(l, n, true, null);
    const ut = try allocator.alloc(Real, n * n);
    defer allocator.free(ut);
    transpose(ut, l, n, n);
    try expectUpperClose(ub, ut, n, testTol(1e-9, 1e-4));
}

test "lu: 3x3 exact pivot sequence and residual" {
    const orig = [_]Real{ 2.0, 4.0, 8.0, 1.0, 3.0, 7.0, 1.0, 3.0, 9.0 };
    var a = orig;
    var ipiv: [3]usize = undefined;
    try lu(&a, 3, &ipiv, null);
    try testing.expectEqualSlices(usize, &[_]usize{ 2, 2, 2 }, &ipiv);
    var p: [3]usize = undefined;
    try testing.expect(luResid(&a, &ipiv, &orig, 3, &p) < testTol(1e-13, 1e-5));

    // Solve A x = b.
    var b = [_]Real{ 1.0, 2.0, 3.0 };
    const b0 = b;
    try luSolve(&a, 3, &ipiv, &b, null);
    var i: usize = 0;
    while (i < 3) : (i += 1) {
        var s: Real = 0.0;
        var j: usize = 0;
        while (j < 3) : (j += 1) s = @mulAdd(Real, orig[ix(i, j, 3)], b[j], s);
        try testing.expectApproxEqAbs(b0[i], s, testTol(1e-12, 1e-5));
    }
}

test "lu: blocked equals unblocked residual" {
    const n = 40;
    const allocator = testing.allocator;
    const a = try allocator.alloc(Real, n * n);
    defer allocator.free(a);
    const tmp = try allocator.alloc(Real, n * n);
    defer allocator.free(tmp);
    const tmp2 = try allocator.alloc(Real, n * n);
    defer allocator.free(tmp2);
    try buildSpd(a, tmp, tmp2, n, 0xB10C);
    const orig = try allocator.dupe(Real, a);
    defer allocator.free(orig);

    const ab = try allocator.dupe(Real, a);
    defer allocator.free(ab);
    const au = try allocator.dupe(Real, a);
    defer allocator.free(au);
    var ipb: [n]usize = undefined;
    var ipu: [n]usize = undefined;
    try luBlocked(ab, n, n, &ipb, 16, null);
    try luUnblocked(au, n, n, &ipu, null);
    var p: [n]usize = undefined;
    try testing.expect(luResid(ab, &ipb, orig, n, &p) < testTol(1e-11, 1e-4));
    try testing.expect(luResid(au, &ipu, orig, n, &p) < testTol(1e-11, 1e-4));

    const b = try allocator.alloc(Real, n);
    defer allocator.free(b);
    fillRandom(b, 0xFEED);
    const b0 = try allocator.dupe(Real, b);
    defer allocator.free(b0);
    try luSolve(ab, n, &ipb, b, null);
    var worst: Real = 0.0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var s: Real = 0.0;
        var j: usize = 0;
        while (j < n) : (j += 1) s = @mulAdd(Real, orig[ix(i, j, n)], b[j], s);
        const d = @abs(s - b0[i]);
        if (d > worst) worst = d;
    }
    try testing.expect(worst < testTol(1e-10, 1e-4));
}

test "lu: singular zero pivot, condition, det" {
    var a = [_]Real{ 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 };
    var ipiv: [3]usize = undefined;
    var zp: usize = 0;
    try lu(&a, 3, &ipiv, &zp);
    try testing.expectEqual(@as(usize, 2), zp);
    try testing.expect(std.math.isInf(conditionLu(&a, 3)));
    var d: Real = 1.0;
    try det(testing.allocator, &a, 3, &d);
    try testing.expectEqual(@as(Real, 0.0), d);

    var b = [_]Real{ 1.0, 1.0, 1.0 };
    try testing.expectError(error.SingularPivot, luSolve(&a, 3, &ipiv, &b, null));
}

test "lu: row permutation fold" {
    var ipiv = [_]usize{ 2, 2, 2 };
    var p: [3]usize = undefined;
    luRowPerm(&ipiv, &p, 3);
    try testing.expectEqualSlices(usize, &[_]usize{ 2, 0, 1 }, &p);
}

test "qr: 5x3 residual, orthogonality, blocked==unblocked" {
    const m = 40;
    const n = 25;
    const allocator = testing.allocator;
    const a = try allocator.alloc(Real, m * n);
    defer allocator.free(a);
    fillRandom(a, 0xC0DE);
    const orig = try allocator.dupe(Real, a);
    defer allocator.free(orig);

    const tau_b = try allocator.alloc(Real, n);
    defer allocator.free(tau_b);
    const tau_u = try allocator.alloc(Real, n);
    defer allocator.free(tau_u);
    const qb = try allocator.dupe(Real, a);
    defer allocator.free(qb);
    const qu = try allocator.dupe(Real, a);
    defer allocator.free(qu);
    try qr(qb, m, n, tau_b);
    try qrUnblocked(qu, m, n, tau_u);

    // R (upper incl. diagonal) and V (strict lower) agree.
    var i: usize = 0;
    while (i < m) : (i += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            try testing.expectApproxEqAbs(qb[ix(i, j, m)], qu[ix(i, j, m)], 1e-9);
        }
    }

    // Explicit thin Q = H_0…H_{n-1}·J from the blocked factor.
    const q = try allocator.alloc(Real, m * n);
    defer allocator.free(q);
    const x = try allocator.alloc(Real, m);
    defer allocator.free(x);
    var col: usize = 0;
    while (col < n) : (col += 1) {
        @memset(x, 0.0);
        x[col] = 1.0;
        try qrApplyQ(qb, m, n, tau_b, x);
        i = 0;
        while (i < m) : (i += 1) q[ix(i, col, m)] = x[i];
    }

    // Orthogonality: QᵀQ = I_n.
    i = 0;
    while (i < n) : (i += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var s: Real = 0.0;
            var r: usize = 0;
            while (r < m) : (r += 1) s = @mulAdd(Real, q[ix(r, i, m)], q[ix(r, j, m)], s);
            const target: Real = if (i == j) 1.0 else 0.0;
            try testing.expectApproxEqAbs(target, s, testTol(1e-12, 1e-5));
        }
    }

    // Q·R = A (m×n).
    var residual: Real = 0.0;
    i = 0;
    while (i < m) : (i += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var s: Real = 0.0;
            var k: usize = 0;
            while (k < n) : (k += 1) {
                const rkj = if (k <= j) qb[ix(k, j, m)] else 0.0;
                s = @mulAdd(Real, q[ix(i, k, m)], rkj, s);
            }
            const d = @abs(s - orig[ix(i, j, m)]);
            if (d > residual) residual = d;
        }
    }
    try testing.expect(residual < testTol(1e-9, 1e-4));
}
test "qr: blocked equals unblocked across panels (n > NB_QR)" {
    const m = 70;
    const n = 64;
    const allocator = testing.allocator;
    const a = try allocator.alloc(Real, m * n);
    defer allocator.free(a);
    fillRandom(a, 0x9A11);
    const tau_b = try allocator.alloc(Real, n);
    defer allocator.free(tau_b);
    const tau_u = try allocator.alloc(Real, n);
    defer allocator.free(tau_u);
    const qb = try allocator.dupe(Real, a);
    defer allocator.free(qb);
    const qu = try allocator.dupe(Real, a);
    defer allocator.free(qu);
    try qrBlocked(qb, m, n, tau_b, NB_QR);
    try qrUnblocked(qu, m, n, tau_u);
    var i: usize = 0;
    while (i < m) : (i += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            try testing.expectApproxEqAbs(qu[ix(i, j, m)], qb[ix(i, j, m)], testTol(1e-9, 1e-4));
        }
    }
    i = 0;
    while (i < n) : (i += 1) try testing.expectApproxEqAbs(tau_u[i], tau_b[i], testTol(1e-12, 1e-5));
}

test "qr: least squares normal equations" {
    const m = 9;
    const n = 3;
    const allocator = testing.allocator;
    const a = try allocator.alloc(Real, m * n);
    defer allocator.free(a);
    fillRandom(a, 0x5EED);
    const tau = try allocator.alloc(Real, n);
    defer allocator.free(tau);
    const qa = try allocator.dupe(Real, a);
    defer allocator.free(qa);
    try qr(qa, m, n, tau);

    const b = try allocator.alloc(Real, m);
    defer allocator.free(b);
    fillRandom(b, 0xBEEF);
    const x = try allocator.alloc(Real, m);
    defer allocator.free(x);
    try qrSolve(qa, m, n, tau, b, x);
    // Normal-equation residual ‖Aᵀ(Ax-b)‖ ≈ 0.
    var grad: [3]Real = .{ 0, 0, 0 };
    var i: usize = 0;
    while (i < m) : (i += 1) {
        var r: Real = -b[i];
        var j: usize = 0;
        while (j < n) : (j += 1) r = @mulAdd(Real, a[ix(i, j, m)], x[j], r);
        j = 0;
        while (j < n) : (j += 1) grad[j] = @mulAdd(Real, a[ix(i, j, m)], r, grad[j]);
    }
    for (grad) |g| try testing.expect(@abs(g) < testTol(1e-10, 1e-4));
}

test "det / inv native entry points" {
    // 3x3 closed form.
    const a3 = [_]Real{ 1.0, 4.0, 7.0, 2.0, 5.0, 8.0, 3.0, 6.0, 10.0 };
    try testing.expectApproxEqAbs(@as(Real, -3.0), det3(&a3), testTol(1e-13, 1e-5));
    var d: Real = 0.0;
    try det(testing.allocator, &a3, 3, &d);
    try testing.expectApproxEqAbs(@as(Real, -3.0), d, testTol(1e-13, 1e-5));

    // 4x4 diagonal.
    const a4 = [_]Real{
        1.0, 0.0, 0.0, 0.0,
        0.0, 2.0, 0.0, 0.0,
        0.0, 0.0, 3.0, 0.0,
        0.0, 0.0, 0.0, 4.0,
    };
    try det(testing.allocator, &a4, 4, &d);
    try testing.expectApproxEqAbs(@as(Real, 24.0), d, testTol(1e-12, 1e-4));

    // 2x2 inverse known values.
    const a2 = [_]Real{ 1.0, 3.0, 2.0, 4.0 };
    var x: [4]Real = undefined;
    try inv(testing.allocator, &a2, 2, &x);
    const want = [_]Real{ -2.0, 1.5, 1.0, -0.5 };
    try expectCloseSlice(&x, &want, testTol(1e-12, 1e-5));

    // 4x4 inverse residual A·X = I.
    const allocator = testing.allocator;
    const n = 4;
    const a = try allocator.alloc(Real, n * n);
    defer allocator.free(a);
    fillRandom(a, 0xABCD);
    var i: usize = 0;
    while (i < n) : (i += 1) a[ix(i, i, n)] += 3.0;
    const xi = try allocator.alloc(Real, n * n);
    defer allocator.free(xi);
    try inv(allocator, a, n, xi);
    var worst: Real = 0.0;
    i = 0;
    while (i < n) : (i += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var s: Real = 0.0;
            var k: usize = 0;
            while (k < n) : (k += 1) s = @mulAdd(Real, a[ix(i, k, n)], xi[ix(k, j, n)], s);
            const target: Real = if (i == j) 1.0 else 0.0;
            const diff = @abs(s - target);
            if (diff > worst) worst = diff;
        }
    }
    try testing.expect(worst < testTol(1e-12, 1e-5));
}

test "triangular solves: all four orientations" {
    const n = 5;
    var l = [_]Real{
        2.0, 0.3, 0.0, 0.0, 0.0,
        0.0, 1.5, 0.0, 0.0, 0.0,
        0.0, 0.0, 3.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.5, 0.0,
        0.0, 0.0, 0.0, 0.0, 4.0,
    };
    var u = [_]Real{
        2.0, 0.0, 0.0, 0.0, 0.0,
        0.3, 1.5, 0.0, 0.0, 0.0,
        0.0, 0.4, 3.0, 0.0, 0.0,
        0.0, 0.0, 0.2, 0.5, 0.0,
        0.0, 0.0, 0.0, 0.7, 4.0,
    };
    const b0 = [_]Real{ 1.0, -2.0, 3.0, 0.5, 4.0 };

    // Lower solve: L·x = b0.
    var b = b0;
    try solveLower(&l, n, &b, false, null);
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var s: Real = 0.0;
        var j: usize = 0;
        while (j <= i) : (j += 1) s = @mulAdd(Real, l[ix(i, j, n)], b[j], s);
        try testing.expectApproxEqAbs(b0[i], s, testTol(1e-12, 1e-5));
    }

    // Upper solve: U·x = b0.
    b = b0;
    try solveUpper(&u, n, &b, false, null);
    i = 0;
    while (i < n) : (i += 1) {
        var s: Real = 0.0;
        var j: usize = i;
        while (j < n) : (j += 1) s = @mulAdd(Real, u[ix(i, j, n)], b[j], s);
        try testing.expectApproxEqAbs(b0[i], s, testTol(1e-12, 1e-5));
    }

    // Transposed lower solve: Lᵀ·x = b0.
    b = b0;
    try solveLowerTranspose(&l, n, &b, false, null);
    i = 0;
    while (i < n) : (i += 1) {
        var s: Real = 0.0;
        var j: usize = i;
        while (j < n) : (j += 1) s = @mulAdd(Real, l[ix(j, i, n)], b[j], s);
        try testing.expectApproxEqAbs(b0[i], s, testTol(1e-12, 1e-5));
    }

    // Transposed upper solve: Uᵀ·x = b0.
    b = b0;
    try solveUpperTranspose(&u, n, &b, false, null);
    i = 0;
    while (i < n) : (i += 1) {
        var s: Real = 0.0;
        var j: usize = 0;
        while (j <= i) : (j += 1) s = @mulAdd(Real, u[ix(j, i, n)], b[j], s);
        try testing.expectApproxEqAbs(b0[i], s, testTol(1e-12, 1e-5));
    }

    // Symmetric Cholesky solves against a known SPD system.
    var a = [_]Real{ 4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0 };
    const bb = [_]Real{ 1.0, 2.0, 3.0 };
    var y = bb;
    try cholLower(&a, 3, true, null);
    try solveCholLower(&a, 3, &y, null);
    const a_orig = [_]Real{ 4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0 };
    i = 0;
    while (i < 3) : (i += 1) {
        var s: Real = 0.0;
        var j: usize = 0;
        while (j < 3) : (j += 1) s = @mulAdd(Real, a_orig[ix(i, j, 3)], y[j], s);
        try testing.expectApproxEqAbs(bb[i], s, testTol(1e-12, 1e-5));
    }

    // Zero pivot -> SingularPivot with the 1-based column.
    var z = [_]Real{ 1.0, 0.0, 0.0, 0.0 };
    var bz = [_]Real{ 1.0, 1.0 };
    var pivot: usize = 0;
    try testing.expectError(error.SingularPivot, solveUpper(&z, 2, &bz, false, &pivot));
    try testing.expectEqual(@as(usize, 2), pivot);
}

test "norms, matmul, matPow" {
    const a = [_]Real{ 1.0, 3.0, -2.0, 4.0 };
    try testing.expectApproxEqAbs(@sqrt(@as(Real, 30.0)), normF(&a), 1e-14);
    try testing.expectApproxEqAbs(@as(Real, 6.0), norm1(&a, 2, 2), 1e-14);
    try testing.expectApproxEqAbs(@as(Real, 7.0), normInf(&a, 2, 2), 1e-14);
    try testing.expectApproxEqAbs(@as(Real, 4.0), normMax(&a), 1e-14);

    const fib = [_]Real{ 1.0, 1.0, 1.0, 0.0 };
    var out: [4]Real = undefined;
    var scratch: [12]Real = undefined;
    try matPow(&out, &scratch, &fib, 2, 5);
    try expectCloseSlice(&out, &[_]Real{ 8.0, 5.0, 5.0, 3.0 }, 1e-12);

    var b = [_]Real{ 1.0, 2.0, 3.0, 4.0 };
    var c: [4]Real = undefined;
    try matmul(&c, &a, &b, 2, 2, 2);
    // A = [1 -2; 3 4], B = [1 3; 2 4] -> A·B = [-3 -5; 11 25].
    try expectCloseSlice(&c, &[_]Real{ -3.0, 11.0, -5.0, 25.0 }, 1e-13);
}

test "blas kernels: symv / syrk / syr2k lower triangles" {
    const a = [_]Real{ 4.0, 1.0, 2.0, 1.0, 3.0, 0.0, 2.0, 0.0, 5.0 };
    const x = [_]Real{ 1.0, 2.0, 3.0 };
    var y = [_]Real{ 1.0, 1.0, 1.0 };
    try symvLower(&y, &a, &x, 3, 1.0, 1.0);
    try expectCloseSlice(&y, &[_]Real{ 13.0, 8.0, 18.0 }, 1e-13);

    // A = [[1,2],[3,4],[5,6]] -> A·Aᵀ lower triangle.
    const b = [_]Real{ 1.0, 3.0, 5.0, 2.0, 4.0, 6.0 };
    var c: [9]Real = undefined;
    @memset(&c, 0.0);
    try syrkLower(&c, &b, 3, 2, 1.0, 0.0);
    try testing.expectApproxEqAbs(@as(Real, 5.0), c[ix(0, 0, 3)], 1e-13);
    try testing.expectApproxEqAbs(@as(Real, 11.0), c[ix(1, 0, 3)], 1e-13);
    try testing.expectApproxEqAbs(@as(Real, 17.0), c[ix(2, 0, 3)], 1e-13);
    try testing.expectApproxEqAbs(@as(Real, 25.0), c[ix(1, 1, 3)], 1e-13);
    try testing.expectApproxEqAbs(@as(Real, 39.0), c[ix(2, 1, 3)], 1e-13);
    try testing.expectApproxEqAbs(@as(Real, 61.0), c[ix(2, 2, 3)], 1e-13);
    try testing.expectEqual(@as(Real, 0.0), c[ix(0, 1, 3)]);

    // A + Aᵀ with B = I: syr2k lower triangle.
    const a2 = [_]Real{ 1.0, 3.0, 2.0, 4.0 };
    const id = [_]Real{ 1.0, 0.0, 0.0, 1.0 };
    var c2: [4]Real = undefined;
    @memset(&c2, 0.0);
    try syr2kLower(&c2, &a2, &id, 2, 2, 1.0, 0.0);
    try testing.expectApproxEqAbs(@as(Real, 2.0), c2[ix(0, 0, 2)], 1e-13);
    try testing.expectApproxEqAbs(@as(Real, 5.0), c2[ix(1, 0, 2)], 1e-13);
    try testing.expectApproxEqAbs(@as(Real, 8.0), c2[ix(1, 1, 2)], 1e-13);

    // Dimension guards.
    try testing.expectError(error.DimensionMismatch, symvLower(&y, &a, &x, 4, 1.0, 0.0));
    try testing.expectError(error.DimensionMismatch, syrkLower(&c, &b, 4, 2, 1.0, 0.0));
}

test "dimension and argument errors" {
    var a = [_]Real{ 1.0, 2.0, 3.0 };
    var ip = [_]usize{0};
    var tau1 = [_]Real{0};
    try testing.expectError(error.DimensionMismatch, cholLower(&a, 2, true, null));
    try testing.expectError(error.DimensionMismatch, lu(&a, 2, &ip, null));
    try testing.expectError(error.DimensionMismatch, qr(&a, 1, 3, &tau1));
    var bs = [_]Real{ 1.0, 0.0, 0.0, 1.0 };
    try testing.expectError(error.InvalidArgument, cholLowerBlocked(&bs, 2, 0, true, null));
    var tau2 = [_]Real{ 0, 0 };
    try testing.expectError(error.InvalidArgument, qrBlocked(&bs, 2, 2, &tau2, 100));
}

// ---------------------------------------------------------------------------
// Threading tests
// ---------------------------------------------------------------------------

/// Byte-exact comparison (raw IEEE bit patterns, not `==`).
fn expectSameBits(got: []const Real, want: []const Real) !void {
    try testing.expectEqual(want.len, got.len);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
}

test "threaded blocked kernels are bitwise identical to serial" {
    const alloc = testing.allocator;
    const n = 256;
    const opts1 = ThreadOptions{ .threads = 1 };
    const opts4 = ThreadOptions{ .threads = 4 };

    // --- blocked lower/upper Cholesky ---
    const a = try alloc.alloc(Real, n * n);
    defer alloc.free(a);
    const tmp = try alloc.alloc(Real, n * n);
    defer alloc.free(tmp);
    const tmp2 = try alloc.alloc(Real, n * n);
    defer alloc.free(tmp2);
    try buildSpd(a, tmp, tmp2, n, 0x7A11);

    const l1 = try alloc.dupe(Real, a);
    defer alloc.free(l1);
    const l4 = try alloc.dupe(Real, a);
    defer alloc.free(l4);
    try cholLowerBlockedOpts(l1, n, NB_CHOL, true, null, opts1);
    try cholLowerBlockedOpts(l4, n, NB_CHOL, true, null, opts4);
    try expectSameBits(l4, l1);
    try testing.expect(cholLowerResid(l4, a, n) < testTol(1e-9, 1e-3));

    const ch1 = try alloc.dupe(Real, a);
    defer alloc.free(ch1);
    const ch4 = try alloc.dupe(Real, a);
    defer alloc.free(ch4);
    try cholUpperBlockedOpts(ch1, n, NB_CHOL, true, null, opts1);
    try cholUpperBlockedOpts(ch4, n, NB_CHOL, true, null, opts4);
    try expectSameBits(ch4, ch1);
    try testing.expect(cholUpperResid(ch4, a, n) < testTol(1e-9, 1e-3));

    // --- blocked LU (rectangular, m > n) ---
    const m = 256;
    const k = 224;
    const r = try alloc.alloc(Real, m * k);
    defer alloc.free(r);
    fillRandom(r, 0xB00F);
    const r1 = try alloc.dupe(Real, r);
    defer alloc.free(r1);
    const r4 = try alloc.dupe(Real, r);
    defer alloc.free(r4);
    var ip1 = std.mem.zeroes([n]usize);
    var ip4 = std.mem.zeroes([n]usize);
    try luBlockedOpts(r1, m, k, &ip1, NB_LU, null, opts1);
    try luBlockedOpts(r4, m, k, &ip4, NB_LU, null, opts4);
    try expectSameBits(r4, r1);
    // Only the first min(m, k) pivots are written by the factorization; the
    // arrays are zero-initialized so an unwritten tail can never make this
    // comparison depend on undefined bytes.
    try testing.expectEqualSlices(usize, ip1[0..k], ip4[0..k]);

    // --- blocked Householder QR (m > n) ---
    const q = try alloc.alloc(Real, m * k);
    defer alloc.free(q);
    fillRandom(q, 0x0BEE);
    const q1 = try alloc.dupe(Real, q);
    defer alloc.free(q1);
    const q4 = try alloc.dupe(Real, q);
    defer alloc.free(q4);
    const t1 = try alloc.alloc(Real, k);
    defer alloc.free(t1);
    const t4 = try alloc.alloc(Real, k);
    defer alloc.free(t4);
    try qrBlockedOpts(q1, m, k, t1, NB_QR, opts1);
    try qrBlockedOpts(q4, m, k, t4, NB_QR, opts4);
    try expectSameBits(q4, q1);
    try expectSameBits(t4, t1);
    // --- BLAS-like kernels ---
    const mm = 192;
    const kk = 160;
    const nn = 192;
    const am = try alloc.alloc(Real, mm * kk);
    defer alloc.free(am);
    const bm = try alloc.alloc(Real, kk * nn);
    defer alloc.free(bm);
    fillRandom(am, 0xAAAA);
    fillRandom(bm, 0xBBBB);
    const o1 = try alloc.alloc(Real, mm * nn);
    defer alloc.free(o1);
    const o4 = try alloc.alloc(Real, mm * nn);
    defer alloc.free(o4);
    @memset(o1, 0);
    @memset(o4, 0);
    try matmulOpts(o1, am, bm, mm, kk, nn, opts1);
    try matmulOpts(o4, am, bm, mm, kk, nn, opts4);
    try expectSameBits(o4, o1);

    const s1 = try alloc.alloc(Real, nn * nn);
    defer alloc.free(s1);
    const s4 = try alloc.alloc(Real, nn * nn);
    defer alloc.free(s4);
    fillRandom(s1, 0xCCCC);
    @memcpy(s4, s1);
    try syrkLowerOpts(s1, am, nn, kk, 1.0, 0.5, opts1);
    try syrkLowerOpts(s4, am, nn, kk, 1.0, 0.5, opts4);
    try expectSameBits(s4, s1);

    const d1 = try alloc.alloc(Real, nn * nn);
    defer alloc.free(d1);
    const d4 = try alloc.alloc(Real, nn * nn);
    defer alloc.free(d4);
    fillRandom(d1, 0xDDDD);
    @memcpy(d4, d1);
    try syr2kLowerOpts(d1, am, bm, nn, kk, 1.0, 0.25, opts1);
    try syr2kLowerOpts(d4, am, bm, nn, kk, 1.0, 0.25, opts4);
    try expectSameBits(d4, d1);
}

test "threading gates: small problems stay serial, threads=1 never spawns" {
    const alloc = testing.allocator;
    const n = 128;
    const a = try alloc.alloc(Real, n * n);
    defer alloc.free(a);
    const tmp = try alloc.alloc(Real, n * n);
    defer alloc.free(tmp);
    const tmp2 = try alloc.alloc(Real, n * n);
    defer alloc.free(tmp2);
    try buildSpd(a, tmp, tmp2, n, 0x6A7E);

    // Below the work gate: requested threads are ignored and nothing spawns.
    var st = SpawnStats{};
    const buf_gated = try alloc.dupe(Real, a);
    defer alloc.free(buf_gated);
    try cholLowerBlockedOpts(buf_gated, n, NB_CHOL, true, null, .{
        .threads = 4,
        .min_elems = std.math.maxInt(usize),
        .stats = &st,
    });
    try testing.expectEqual(@as(u64, 0), st.spawned_threads);

    // Above the gate the 4-thread kernel spawns workers.
    st = .{};
    const buf_par = try alloc.dupe(Real, a);
    defer alloc.free(buf_par);
    try cholLowerBlockedOpts(buf_par, n, NB_CHOL, true, null, .{
        .threads = 4,
        .min_elems = 1,
        .stats = &st,
    });
    try testing.expect(st.spawned_threads > 0);

    // `threads = 1` must never spawn even with the gate disabled.
    st = .{};
    const buf_serial = try alloc.dupe(Real, a);
    defer alloc.free(buf_serial);
    try cholLowerBlockedOpts(buf_serial, n, NB_CHOL, true, null, .{
        .threads = 1,
        .min_elems = 1,
        .stats = &st,
    });
    try testing.expectEqual(@as(u64, 0), st.spawned_threads);
}

test "dimension gate: small-side regions stay serial, large sides chunk" {
    // 320² × 320-panel work clears `min_elems` (2^16) by two orders of
    // magnitude, but the 320 side is below `min_parallel_side`, so a small
    // front must stay serial. A wider side chunks normally.
    const opts4 = ThreadOptions{ .threads = 4 };
    const small_work = 320 * 320 * 320;
    try testing.expect(small_work > min_parallel_elems);
    try testing.expectEqual(@as(usize, 1), chunksForDims(small_work, 320, 320, opts4));
    try testing.expectEqual(@as(usize, 1), chunksForDims(small_work, min_parallel_side - 1, 320, opts4));
    // Side at/above the threshold keeps the element gate in charge.
    try testing.expect(chunksForDims(small_work, min_parallel_side, 320, opts4) > 1);
    try testing.expect(chunksForDims(1, 1024, 320, opts4) == 1);
    // Explicit override (tests / smoke): min_side = 1 disables the gate.
    const wide = ThreadOptions{ .threads = 4, .min_side = 1 };
    try testing.expect(chunksForDims(small_work, 320, 320, wide) > 1);
    // `threads = 1` stays serial regardless of both gates.
    try testing.expectEqual(@as(usize, 1), chunksForDims(small_work, 4096, 320, .{ .threads = 1, .min_side = 1 }));
}

test "qrSolve supports in-place b/x alias" {
    const m = 7;
    const n = 4;
    var a = [_]Real{
        1, 2, 3, 4, 5, 6, 7,
        1, 0, 2, 1, 0, 2, 1,
        0, 1, 1, 0, 2, 1, 3,
        2, 1, 0, 2, 1, 1, 0,
    };
    var tau: [n]Real = undefined;
    try qr(&a, m, n, &tau);
    const b = [_]Real{ 1, -2, 3, 0, 4, -1, 2 };
    var x: [m]Real = undefined;
    try qrSolve(&a, m, n, &tau, &b, &x);
    var y: [m]Real = b;
    try qrSolve(&a, m, n, &tau, &y, &y);
    for (0..n) |i| try testing.expectApproxEqAbs(x[i], y[i], testTol(1e-12, 1e-4));
}

test "syrk/syr2k beta=0 ignores NaN C" {
    const n = 3;
    const k = 2;
    var a = [_]Real{ 1, 2, 3, 4, 5, 6 };
    var b = [_]Real{ 2, 0, 2, 1, 3, 1 };
    var c: [n * n]Real = undefined;
    @memset(&c, std.math.nan(Real));
    try syrkLower(&c, &a, n, k, 1.5, 0.0);
    for (0..n) |j| {
        for (j..n) |i| {
            var s: Real = 0;
            for (0..k) |l| s += a[i + l * n] * a[j + l * n];
            try testing.expectApproxEqAbs(1.5 * s, c[i + j * n], testTol(1e-12, 1e-4));
        }
    }
    var c2: [n * n]Real = undefined;
    @memset(&c2, std.math.nan(Real));
    try syr2kLower(&c2, &a, &b, n, k, 2.0, 0.0);
    for (0..n) |j| {
        for (j..n) |i| {
            var s: Real = 0;
            for (0..k) |l| {
                s += a[i + l * n] * b[j + l * n];
                s += b[i + l * n] * a[j + l * n];
            }
            try testing.expectApproxEqAbs(2.0 * s, c2[i + j * n], testTol(1e-12, 1e-4));
        }
    }
}

test "syrkLower leaves the upper triangle untouched on the packed path" {
    const n = 16;
    const k = 128;
    const alloc = testing.allocator;
    const a = try alloc.alloc(Real, n * k);
    defer alloc.free(a);
    fillRandom(a, 0xABCD);
    const c = try alloc.alloc(Real, n * n);
    defer alloc.free(c);
    @memset(c, 0);
    for (0..n) |j| {
        for (0..n) |i| {
            if (i >= j) c[i + j * n] = 0.25 else c[i + j * n] = 777.0;
        }
    }
    const orig_upper = try alloc.alloc(Real, n * n);
    defer alloc.free(orig_upper);
    @memcpy(orig_upper, c);
    try syrkLower(c, a, n, k, -1.0, 0.5);
    for (0..n) |j| {
        for (0..n) |i| {
            if (i < j) {
                try testing.expectEqual(orig_upper[i + j * n], c[i + j * n]);
            }
        }
        for (j..n) |i| {
            var s: Real = 0;
            for (0..k) |l| s += a[i + l * n] * a[j + l * n];
            try testing.expectApproxEqAbs(-s + 0.5 * orig_upper[i + j * n], c[i + j * n], testTol(1e-10, 1e-3));
        }
    }
}

test "potrfC reports the LAPACK failing column without corrupting fallback" {
    const Front = RealFront(Real);
    const w: usize = 160;
    const alloc = testing.allocator;
    var ws = try Front.initWorkspace(alloc, 1);
    defer ws.deinit();
    const lr = try alloc.alloc(Real, w * w);
    defer alloc.free(lr);
    const l = try alloc.alloc(Real, w * w);
    defer alloc.free(l);
    @memset(l, 0);
    for (0..w) |i| l[i + i * w] = 1;
    l[1 + 0 * w] = 10;
    l[1 + 1 * w] = 101;
    l[2 + 2 * w] = -1;
    var pivot_local: usize = 0;
    try testing.expectError(error.NotPositiveDefinite, Front.potrfC(&ws, lr, l, w, w, 1, std.math.maxInt(usize), &pivot_local));
    if (pivot_local != 0) try testing.expectEqual(@as(usize, 3), pivot_local);
}

test "rank uses column pivoting and scaled norms avoid overflow" {
    const a = [_]Real{
        1, 4, 7,
        2, 5, 8,
        3, 6, 9,
    };
    try testing.expectEqual(@as(usize, 2), try rank(testing.allocator, &a, 3, 3, testTol(1e-10, 1e-4)));
    const big: Real = if (@sizeOf(Real) == 8) 1e200 else 1e30;
    const tiny: Real = if (@sizeOf(Real) == 8) 1e-200 else 1e-30;
    const v = [_]Real{ big, big };
    try testing.expect(std.math.isFinite(normF(&v)));
    try testing.expect(normF(&v) > big);
    const sv = [_]Real{ tiny, tiny };
    try testing.expect(normF(&sv) > 0);
    var hx = [_]Real{ big, big, 0 };
    const h = householder(&hx);
    try testing.expect(std.math.isFinite(h.sigma) and std.math.isFinite(h.tau));
}

/// Native blocked lower Cholesky on a dense column-major lower matrix using
/// the in-tree packed BLAS-3 kernel only (no host BLAS/LAPACK).
pub fn potrfBlockedNative(a: []Real, n: usize, pivot_k: ?*usize) Error!void {
    if (a.len != n * n) return error.DimensionMismatch;
    if (pivot_k) |pk| pk.* = 0;
    if (n == 0) return;
    const front = RealFront(Real);
    const ws = lockBlasWs(1);
    defer unlockBlasWs();
    const lr = ensurePack(n * n);
    if (lr.len < n * n) return error.OutOfMemory;
    try front.potrfC(ws, lr[0 .. n * n], a, n, n, 1, std.math.maxInt(usize), pivot_k);
}
