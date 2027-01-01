//! WS19 — dense native linear algebra core of the sparse backend.
//!
//! The dense pieces the supernodal factorizations and the dense-SPD LU
//! shortcut share: the threading gates and `runChunked` chunk driver, the
//! packed BLAS-3 front adapter (`RealFront`, over `blas3.zig`) with its
//! in-place column-major Cholesky `potrfC`, `potrfBlockedNative`, and the
//! lower triangular solves `L·x = b` / `Lᵀ·x = b` used by the dense-SPD LU
//! handle.
//!
//! Storage is dense column-major `Real` with an explicit leading dimension
//! (`ix(i, j, ld) = i + j·ld`).
//!
//! Clean-room: implemented from G. H. Golub and C. F. Van Loan, *Matrix
//! Computations* (4th ed., JHU Press, 2013) §3.2, §4.2, and the user's own
//! Jabr sources. No copyleft implementation was read.

const std = @import("std");
const builtin = @import("builtin");
const blas3 = @import("blas3.zig");
const types = @import("types.zig");
const spin_pool = @import("spin_pool.zig");

/// Configured value type (`f64` default, `f32` with `-Dreal=f32`); every
/// dense array entry point stores/serializes this width.
const Real = types.Real;

/// Below this width the pure-scalar kernel beats the blocked path
/// (`Direct._BLAS_MIN`).
pub const BLAS_MIN: usize = 4;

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

// ===========================================================================
// Deterministic chunked work sharing (shared by the dense blocked paths of
// `dense_core`, `chol_supernodal`, `lu_structured` and `qr_core`)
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
        const nchunks = @min(@min(nchunks_in, n_items), max_threads);
        var handles: [max_threads]std.Thread = undefined;
        var nspawned: usize = 0;
        var c: usize = 1;
        while (c < nchunks) : (c += 1) {
            const lo = (c * n_items) / nchunks;
            const hi = ((c + 1) * n_items) / nchunks;
            if (lo >= hi) continue;
            const h = std.Thread.spawn(.{}, workerFn, .{ ctx, lo, hi }) catch {
                workerFn(ctx, lo, hi);
                continue;
            };
            handles[nspawned] = h;
            nspawned += 1;
        }
        if (stats) |s| s.spawned_threads += @intCast(nspawned);
        workerFn(ctx, 0, n_items / nchunks);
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

        /// Rank-k update overwriting `C` (`beta = 0`): `c[c0·ldc + c0 ..]` is
        /// zeroed first, so callers pass a slice ending at the updated block.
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
            // only that triangle (the lower-only contract of `syrkLower`).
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
        /// `C[r0.., c0..] += alpha·A·Bᵀ` (beta = 1), where `A`/`B` are the `len_r×k` /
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

        /// `solveLowerR` on the column-major lower `Ld` (`w×w`, `ldl`),
        /// using `lr` (`w·w`) as the pack scratch.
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
            return solveLowerT(ws, lr, x, xld, m, w, l, ldl, threads, min_panel);
        }

        /// Unit-diagonal variant of `solveLowerC`: solves `X·Ldᵀ = B` in place
        /// with the unit lower factor `Ld` (`w×w`, column-major, diagonal
        /// treated as 1); `lr` (`w·w`) is the pack scratch.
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
            packLower(lr[0 .. w * w], l, ldl, w);
            var kk: usize = 0;
            while (kk < w) : (kk += 1) lr[kk * w + kk] = 1;
            return solveLowerR(ws, lr, x, xld, m, w, threads, min_panel);
        }

        /// `potrfR` on the column-major lower `l` (`w×w`, `ldl`), using `lr`
        /// (`w·w`) as the pack scratch; the result is copied back only on
        /// success, so a non-positive-definite block leaves `l` untouched.
        pub fn potrfC(
            ws: *Workspace,
            lr: []R,
            l: []R,
            ldl: usize,
            w: usize,
            threads: usize,
            min_panel: usize,
        ) BlasError!void {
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
// `potrfBlockedNative` takes no allocator, so one process-lifetime workspace
// is grown to the requested worker count on first use. The lock is held for the whole BLAS call, so concurrent callers never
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
/// workers if needed. Every successful call must be paired with `unlockBlasWs`;
/// an allocation failure releases the lock and returns `error.OutOfMemory`.
fn lockBlasWs(threads: usize) Error!*RealBlas.Workspace {
    g_ws_lock.lockUncancelable(blasIo());
    const want = @min(@max(threads, 1), max_threads);
    if (g_ws == null or g_ws_threads < want) {
        const next = RealBlas.Workspace.init(@import("alloc.zig").page, want) catch {
            g_ws_lock.unlock(blasIo());
            return error.OutOfMemory;
        };
        if (g_ws) |*w| w.deinit();
        g_ws = next;
        g_ws_threads = next.max_threads;
    }
    return &g_ws.?;
}

fn unlockBlasWs() void {
    g_ws_lock.unlock(blasIo());
}

// ===========================================================================
// Triangular solves
// ===========================================================================

/// Forward substitution `L·x = b` (unit diagonal if `unit`). A zero diagonal
/// yields `error.SingularPivot` and its 1-based column in `pivot_k`.
pub fn solveLower(a: []const Real, n: usize, b: []Real, unit: bool, pivot_k: ?*usize) Error!void {
    if (a.len < n * n or b.len < n) return error.DimensionMismatch;
    if (pivot_k) |pk| pk.* = 0;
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

/// Back substitution `Lᵀ·x = b`.
pub fn solveLowerTranspose(a: []const Real, n: usize, b: []Real, unit: bool, pivot_k: ?*usize) Error!void {
    if (a.len < n * n or b.len < n) return error.DimensionMismatch;
    if (pivot_k) |pk| pk.* = 0;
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

// ===========================================================================
// Tests
// ===========================================================================

const testing = std.testing;

/// Test roundoff threshold: `t64` in the default build, `t32` for f32
/// (`f32` accumulates about `eps(Real)/eps(f64)` more roundoff).
fn testTol(comptime t64: f64, comptime t32: f64) Real {
    return if (@sizeOf(Real) == 4) @floatCast(t32) else @floatCast(t64);
}

test "triangular solves: lower and transposed lower" {
    const n = 5;
    var l = [_]Real{
        2.0, 0.3, 0.0, 0.0, 0.0,
        0.0, 1.5, 0.0, 0.0, 0.0,
        0.0, 0.0, 3.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.5, 0.0,
        0.0, 0.0, 0.0, 0.0, 4.0,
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

    // Zero pivot -> SingularPivot with the 1-based column.
    var z = [_]Real{ 1.0, 0.0, 0.0, 0.0 };
    var bz = [_]Real{ 1.0, 1.0 };
    var pivot: usize = 0;
    try testing.expectError(error.SingularPivot, solveLower(&z, 2, &bz, false, &pivot));
    try testing.expectEqual(@as(usize, 2), pivot);
    bz = .{ 1.0, 1.0 };
    try testing.expectError(error.SingularPivot, solveLowerTranspose(&z, 2, &bz, false, &pivot));
    try testing.expectEqual(@as(usize, 2), pivot);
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

test "potrfC rejects a non-positive-definite block and leaves it untouched" {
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
    const orig = try alloc.dupe(Real, l);
    defer alloc.free(orig);
    try testing.expectError(error.NotPositiveDefinite, Front.potrfC(&ws, lr, l, w, w, 1, std.math.maxInt(usize)));
    try testing.expectEqualSlices(Real, orig, l);
}

/// Native blocked lower Cholesky on a dense column-major lower matrix using
/// the in-tree packed BLAS-3 kernel.
pub fn potrfBlockedNative(a: []Real, n: usize) Error!void {
    if (a.len != n * n) return error.DimensionMismatch;
    if (n == 0) return;
    const front = RealFront(Real);
    const ws = try lockBlasWs(1);
    defer unlockBlasWs();
    const lr = ensurePack(n * n);
    if (lr.len < n * n) return error.OutOfMemory;
    try front.potrfC(ws, lr[0 .. n * n], a, n, n, 1, std.math.maxInt(usize));
}
