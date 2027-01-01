//! Right-looking supernodal Cholesky / LDLᵀ (MTL5 style).
//!
//! Ported from the user's own Jabr sources:
//!   * `Direct/cholesky/mtl5.jl` — `_mtl5_factorize` (right-looking panel
//!     factorization + Schur-complement scatter over the remaining structure).
//!   * `Direct/ldlt/mtl5.jl` — the LDLᵀ entry point (same kernel, `LdltStyle`).
//!   * `Direct/common/types.jl` — `children_setup`, flat packed `diag`/`offdiag`
//!     buffers (`_supernodal_buffers`, `_diag_view`, `_off_view`) and the
//!     dense-block assembly helpers (`_diag_lower!`, `_offdiag_block!`).
//!   * `Direct/dense.jl` — `chol_lower!`, `ldl_lower!`, `offdiag_solve!`,
//!     `offdiag_solve_ldl!`, `symm_rankk_update!`, `rankk_d_update!`.
//!
//! Layout mirrors the Julia implementation's `Mtl5Factor`/`LdltFactor`: the factor uses the
//! **amalgamated** supernode partition (`super_first/super_last/col2super`,
//! honoring `supernode_min` via `symbolic.zig::symbolicEx`), stores the dense
//! diagonal blocks (`w×w`, lower triangle used) and off-diagonal blocks (`m×w`)
//! in two flat column-major buffers with `diagptr`/`offptr`, and scatters each
//! factorized supernode's Schur complement directly into the ancestor blocks.
//! The resulting blocks are bit-for-bit the same *structure* as Jabr's MTL5
//! factor; values match to round-off (the dense kernels use a column-oriented
//! panel update instead of LAPACK/BLAS).
//!
//! SIMD: every dense kernel (panel update, off-diagonal triangular solve,
//! Schur rank-k update) has a `@Vector(vw, Real)` path (`vw` = 4 f64 / 8 f32) and a scalar fallback,
//! selected at compile time by `Options.kernel`. The vector kernels only
//! reassociate at the width-4 lane level; the scalar path is the strict
//! reference order.
//!
//! Threading: the wave scheduler over the exact scatter-dependency waves is
//! kept but **disabled by default**: BENCH-MT measured the concurrent-`Io`
//! wave path at 0.63–0.86× for T=2..8 on every tested case
//! (lap2d_256/lap3d_16/lap3d_24/elast2d_64/elast3d_8/randspd_2000), i.e. a
//! consistent pessimization, so no work threshold where it wins was found.
//! `Options.min_wave_elems` is the gate (default `maxInt(usize)` = never
//! spawn); callers may re-enable the measured path by lowering it. When the
//! gate admits a wave, `Io.Group.concurrent` runs the conflict-free panels of
//! that wave in parallel. Before dispatching a wave the write targets of every
//! panel in that wave are enumerated and checked for overlap; a wave with
//! overlapping scatters runs serially. Scatter targets always live in a
//! strictly later wave and same-wave panels never read each other's blocks
//! (they only read their own), so conflict-free waves are race-free; the
//! serial and threaded paths process identical waves in identical within-wave
//! index order, making them bitwise identical.

const std = @import("std");
const symbolic = @import("symbolic.zig");
const supernodal = @import("supernodal.zig");
const matrices = @import("matrices.zig");
const io_helpers = @import("io.zig");
const types = @import("types.zig");
const chol_supernodal = @import("chol_supernodal.zig");
const dense_core = @import("dense_core.zig");
const spin_pool = @import("spin_pool.zig");
const thread_pool = @import("thread_pool.zig");

/// Configured sparse index type (public pattern/factor index arrays).
const Idx = symbolic.Idx;

/// Configured scalar type (`f64`/`f32` from `-Dreal`).
const Real = types.Real;
/// SIMD lane count: 4 f64 lanes or 8 f32 lanes (AVX2).
const vw: usize = if (@sizeOf(Real) == 4) 8 else 4;

/// Packed BLAS-3 front kernels (column-major adapter over `blas3.zig`).
const Front = dense_core.RealFront(Real);

/// Dispatch gates matching pure Julia's `Direct/dense.jl`: the right-looking
/// Schur update uses `symm_rankk_update!` (host `syrk` when the trailing
/// block has `m > _BLAS_MIN`), and the off-diagonal solve uses BLAS `trsm`
/// once the diagonal factor width `w` exceeds `_BLAS_MIN`.
fn blasSchurGate(m: usize, _: usize) bool {
    return m > dense_core.BLAS_MIN;
}

fn blasSolveGate(m: usize, w: usize) bool {
    return chol_supernodal.blasSolveWorthwhile(m, w);
}

fn blasFactorGate(w: usize) bool {
    return w >= 32;
}

/// Below this multiply-add count the in-house column-wise Schur kernel beats
/// dispatching host `syrk`.
const schur_direct_threshold: u64 = 32768;
const update_blas_threshold: u64 = 8192;
const no_dst: u32 = std.math.maxInt(u32);

pub const Style = enum { chol, ldlt };

/// Dense-kernel flavor (comptime switch; `.simd` is the default).
pub const Kernel = enum { scalar, simd };

/// Structural statistics (optional; updated by the main thread only).
pub const Stats = struct {
    /// Supernodes factorized.
    panels: u64 = 0,
    /// Dependency waves processed.
    levels: u64 = 0,
    /// Waves below `Options.min_wave_elems` (ran on the calling thread).
    gated_levels: u64 = 0,
    /// Levels dispatched to concurrent workers.
    parallel_levels: u64 = 0,
    /// Levels that had overlapping scatter targets and ran serially.
    conflict_levels: u64 = 0,
};

pub const Options = struct {
    style: Style = .chol,
    kernel: Kernel = .simd,
    /// `true` (Jabr default): a non-positive pivot fails with
    /// `error.NotPositiveDefinite`; `false`: `sqrt(abs(r))` is used.
    check: bool = true,
    /// 1-based permutation `p[new] = old`, len n+1 (index 0 dummy). The caller
    /// must already have factored `A[p, p]`; the factor records it.
    p: ?[]const Idx = null,
    /// Worker threads for wave scheduling; `<= 1` is serial. Effective default
    /// is serial regardless: no wave passes the `min_wave_elems` gate unless a
    /// caller lowers it (see the module doc).
    threads: usize = 1,
    /// `Io` used to spawn level workers (only when `threads > 1`).
    io: ?std.Io = null,
    /// Estimated multiply-adds a dependency batch must reach before its panels
    /// are dispatched to workers. Small batches stay serial so spawn/wake cost
    /// is never paid for tiny work (the shared spin pool keeps parallel batch
    /// dispatch to sub-microsecond latency).
    min_wave_elems: usize = 1 << 16,
    /// Optional out-parameter receiving the 1-based failing column.
    pivot_k: ?*u64 = null,
    /// Optional structural-statistics accumulator.
    stats: ?*Stats = null,
    /// Optional pattern-only fused update schedule (borrowed; see
    /// `supernodal.FusedUpdatePlan`).
    plan: ?*const supernodal.FusedUpdatePlan = null,
};

const PanelError = error{ NotPositiveDefinite, SingularPivot, OutOfMemory, InvalidArgument, DimensionMismatch };

/// Packed supernodal factor: `diag`/`offdiag` are 1-based flat column-major
/// buffers (index 0 dummy) sliced by `diagptr`/`offptr`; both pointer arrays
/// have length `ns+2` with `ptr[1] = 1`.
pub const Factor = struct {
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
    /// `offdiag[offptr[j]..offptr[j+1]]` (m×w, column-major). Both are views
    /// into the single `vals` allocation below.
    diag: []Real,
    offdiag: []Real,
    /// Backing allocation for `diag`/`offdiag` (possibly larger than their
    /// combined active length when reused from the process-wide warm pool).
    vals: []Real,
    /// `true` when `vals` came from the c_allocator warm pool and must be
    /// returned there by `deinit`.
    pooled: bool = false,
    /// Backing allocation for the compact index metadata array slices above.
    meta: []u64,
    meta_pooled: bool = false,
    /// 1-based packed offsets, len ns+2 (index 0 dummy), configured width.
    diagptr: []Idx,
    offptr: []Idx,
    /// 1-based permutation p[new] = old, len n+1 (index 0 dummy).
    p: []Idx,
    ip: []Idx,

    pub fn dBlock(self: *const Factor, j: usize) []Real {
        return self.diag[@intCast(self.diagptr[j])..@intCast(self.diagptr[j + 1])];
    }

    pub fn oBlock(self: *const Factor, j: usize) []Real {
        return self.offdiag[@intCast(self.offptr[j])..@intCast(self.offptr[j + 1])];
    }

    pub fn width(self: *const Factor, j: usize) usize {
        return @intCast(self.lastcol[j] - self.firstcol[j] + 1);
    }

    /// Number of stored values (`diag` + `offdiag`, excluding the dummy slots).
    pub fn stored(self: *const Factor) u64 {
        return @as(u64, @intCast(self.diag.len - 1)) + @as(u64, @intCast(self.offdiag.len - 1));
    }

    pub fn deinit(self: *Factor, allocator: std.mem.Allocator) void {
        if (self.pooled) {
            releasePooledVals(self.vals);
        } else {
            allocator.free(self.vals);
        }
        g_meta_pool.release(allocator, self.meta, self.meta_pooled);
        self.* = undefined;
    }
};

/// Process-wide warm pool for the large value/scratch buffers when the caller
/// uses the C allocator (the factorization entry points). Reusing allocations
/// across factorizations keeps their pages resident, avoiding the per-call
/// mmap/page-fault cost of fresh multi-MB buffers. Non-C allocators (tests,
/// embedders) bypass the pool and own/free their memory normally.
const RealPool = struct {
    lock: std.Io.Mutex = .init,
    buf: []Real = &.{},

    fn acquire(self: *RealPool, allocator: std.mem.Allocator, need: usize, use_pool: bool) ![]Real {
        if (!use_pool) return allocator.alloc(Real, need);
        self.lock.lockUncancelable(frontIo());
        if (self.buf.len >= need) {
            const out = self.buf;
            self.buf = &.{};
            self.lock.unlock(frontIo());
            return out;
        }
        const old = self.buf;
        self.buf = &.{};
        self.lock.unlock(frontIo());
        if (old.len != 0) std.heap.c_allocator.free(old);
        return std.heap.c_allocator.alloc(Real, need);
    }

    fn release(self: *RealPool, allocator: std.mem.Allocator, buf: []Real, use_pool: bool) void {
        if (!use_pool) {
            allocator.free(buf);
            return;
        }
        self.lock.lockUncancelable(frontIo());
        if (self.buf.len == 0) {
            self.buf = buf;
            self.lock.unlock(frontIo());
            return;
        }
        const old = self.buf;
        if (buf.len > old.len) {
            self.buf = buf;
            self.lock.unlock(frontIo());
            std.heap.c_allocator.free(old);
        } else {
            self.lock.unlock(frontIo());
            std.heap.c_allocator.free(buf);
        }
    }
};

var g_vals_pool: RealPool = .{};
var g_scratch_pool: RealPool = .{};

/// Same idea for 64-bit-word slabs backing the compact index metadata arrays
/// of a Factor (boundaries, external-row CSR, pointers, permutations).
const U64Pool = struct {
    lock: std.Io.Mutex = .init,
    buf: []u64 = &.{},

    fn acquire(self: *U64Pool, allocator: std.mem.Allocator, need: usize, use_pool: bool) ![]u64 {
        if (!use_pool) return allocator.alloc(u64, need);
        self.lock.lockUncancelable(frontIo());
        if (self.buf.len >= need) {
            const out = self.buf;
            self.buf = &.{};
            self.lock.unlock(frontIo());
            return out;
        }
        const old = self.buf;
        self.buf = &.{};
        self.lock.unlock(frontIo());
        if (old.len != 0) std.heap.c_allocator.free(old);
        return std.heap.c_allocator.alloc(u64, need);
    }

    fn release(self: *U64Pool, allocator: std.mem.Allocator, buf: []u64, use_pool: bool) void {
        if (!use_pool) {
            allocator.free(buf);
            return;
        }
        self.lock.lockUncancelable(frontIo());
        if (self.buf.len == 0) {
            self.buf = buf;
            self.lock.unlock(frontIo());
            return;
        }
        const old = self.buf;
        if (buf.len > old.len) {
            self.buf = buf;
            self.lock.unlock(frontIo());
            std.heap.c_allocator.free(old);
        } else {
            self.lock.unlock(frontIo());
            std.heap.c_allocator.free(buf);
        }
    }
};

var g_meta_pool: U64Pool = .{};

fn isCAllocator(allocator: std.mem.Allocator) bool {
    return allocator.vtable == std.heap.c_allocator.vtable;
}

fn acquireVals(allocator: std.mem.Allocator, need: usize, use_pool: bool) ![]Real {
    return g_vals_pool.acquire(allocator, need, use_pool);
}

fn releasePooledVals(buf: []Real) void {
    g_vals_pool.release(std.heap.c_allocator, buf, true);
}

fn toUsize(v: anytype) !usize {
    return std.math.cast(usize, v) orelse error.SizeOverflow;
}

// ---------------------------------------------------------------------------
// Dense helpers (column-major blocks, 1-based logical indices)
// ---------------------------------------------------------------------------

inline fn at(M: []const Real, m: usize, r: usize, c: usize) Real {
    return M[(c - 1) * m + (r - 1)];
}

inline fn col(M: []Real, m: usize, c: usize) []Real {
    return M[(c - 1) * m .. c * m];
}

inline fn colConst(M: []const Real, m: usize, c: usize) []const Real {
    return M[(c - 1) * m .. c * m];
}

/// `dst -= src * alpha`, 4-wide SIMD over the contiguous dimension.
inline fn axpySub(comptime kernel: Kernel, noalias dst: []Real, noalias src: []const Real, alpha: Real) void {
    std.debug.assert(dst.len == src.len);
    if (comptime kernel == .simd) {
        const V = @Vector(vw, Real);
        const av: V = @splat(alpha);
        var i: usize = 0;
        while (i + vw <= dst.len) : (i += vw) {
            const dv: V = dst[i..][0..vw].*;
            const sv: V = src[i..][0..vw].*;
            dst[i..][0..vw].* = @mulAdd(V, -sv, av, dv);
        }
        while (i < dst.len) : (i += 1) dst[i] = @mulAdd(Real, -src[i], alpha, dst[i]);
    } else {
        for (dst, src) |*d, s| d.* = @mulAdd(Real, -s, alpha, d.*);
    }
}

/// `dst -= (src * s1) * s2` (two-scale rank-k axpy).
inline fn axpyScaledSub(
    comptime kernel: Kernel,
    dst: []Real,
    src: []const Real,
    s1: Real,
    s2: Real,
) void {
    std.debug.assert(dst.len == src.len);
    if (comptime kernel == .simd) {
        const V = @Vector(vw, Real);
        const s1v: V = @splat(s1);
        const s2v: V = @splat(s2);
        var i: usize = 0;
        while (i + vw <= dst.len) : (i += vw) {
            const sv: V = src[i..][0..vw].*;
            const av = sv * s1v;
            const dv: V = dst[i..][0..vw].*;
            dst[i..][0..vw].* = @mulAdd(V, -av, s2v, dv);
        }
        while (i < dst.len) : (i += 1) {
            dst[i] = @mulAdd(Real, -(src[i] * s1), s2, dst[i]);
        }
    } else {
        for (dst, src) |*d, s| d.* = @mulAdd(Real, -(s * s1), s2, d.*);
    }
}

inline fn scaleInPlace(comptime kernel: Kernel, dst: []Real, alpha: Real) void {
    if (comptime kernel == .simd) {
        const V = @Vector(vw, Real);
        const av: V = @splat(alpha);
        var i: usize = 0;
        while (i + vw <= dst.len) : (i += vw) {
            const dv: V = dst[i..][0..vw].*;
            dst[i..][0..vw].* = dv * av;
        }
        while (i < dst.len) : (i += 1) dst[i] *= alpha;
    } else {
        for (dst) |*d| d.* *= alpha;
    }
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

// ---------------------------------------------------------------------------
// Block assembly from the (already permuted) sparse matrix
// ---------------------------------------------------------------------------

/// Lower triangle of A[f..l, f..l] accumulated into D (w×w). The `add`
/// semantics of `_diag_lower!(D, Ap, f, l, true)`.
fn diagLowerAdd(D: []Real, w: usize, mat: *const matrices.Mat, f: usize, l: usize) void {
    var jj: usize = 1;
    while (jj <= w) : (jj += 1) {
        const c = f + jj - 1;
        var p: usize = @intCast(mat.colptr[c - 1] - 1);
        const end: usize = @intCast(mat.colptr[c] - 1);
        while (p < end) : (p += 1) {
            const i: usize = @intCast(mat.rowval[p]);
            if (i < c) continue;
            if (i > l) break;
            D[(jj - 1) * w + (i - f)] += mat.nzval[p];
        }
    }
}

/// A[E, f..l] accumulated into D (m×w); rows absent from E are skipped.
fn offdiagBlockAdd(D: []Real, m: usize, w: usize, mat: *const matrices.Mat, E: []const Idx, f: usize, l: usize) void {
    if (m == 0) return;
    const elast: usize = @intCast(E[m - 1]);
    var jj: usize = 1;
    while (jj <= w) : (jj += 1) {
        const c = f + jj - 1;
        var p: usize = @intCast(mat.colptr[c - 1] - 1);
        const end: usize = @intCast(mat.colptr[c] - 1);
        // Both A[:, c] and E are sorted, so advance a single cursor in E
        // (the same O(nnz col + m) walk as Julia's `_offdiag_block!`) instead
        // of binary-searching E for every sparse entry.
        var idx: usize = 0;
        while (p < end) : (p += 1) {
            const i: usize = @intCast(mat.rowval[p]);
            if (i <= l) continue;
            if (i > elast) break;
            while (idx < m and @as(usize, @intCast(E[idx])) < i) idx += 1;
            if (idx < m and @as(usize, @intCast(E[idx])) == i) {
                D[(jj - 1) * m + idx] += mat.nzval[p];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Dense panel kernels (ports of Direct/dense.jl)
// ---------------------------------------------------------------------------

/// In-place dense Cholesky of a w×w block; `f` is the global (1-based) first
/// column. Column-oriented form of `_generic_chol_lower!` (same per-entry
/// operation order).
fn cholLower(
    comptime kernel: Kernel,
    D: []Real,
    w: usize,
    f: usize,
    check: bool,
    err_pivot: *@import("atomic.zig").Value(u64),
) PanelError!void {
    var c0: usize = 0;
    while (c0 < w) : (c0 += 1) {
        var d = D[c0 * w + c0];
        var k0: usize = 0;
        while (k0 < c0) : (k0 += 1) {
            const v = D[k0 * w + c0];
            d = @mulAdd(Real, -v, v, d);
        }
        if (d > 0) {
            d = @sqrt(d);
        } else if (check) {
            _ = err_pivot.fetchMin(@intCast(f + c0), .monotonic);
            return error.NotPositiveDefinite;
        } else {
            d = @sqrt(@abs(d));
        }
        D[c0 * w + c0] = d;
        const dinv = 1.0 / d;
        k0 = 0;
        while (k0 < c0) : (k0 += 1) {
            const ajk = D[k0 * w + c0];
            if (ajk == 0.0) continue;
            axpySub(kernel, D[c0 * w + c0 + 1 .. c0 * w + w], D[k0 * w + c0 + 1 .. k0 * w + w], ajk);
        }
        scaleInPlace(kernel, D[c0 * w + c0 + 1 .. c0 * w + w], dinv);
    }
}

/// In-place unpivoted LDLᵀ: unit lower L, D on the diagonal (port of
/// `_generic_ldl_lower!`, column-oriented).
fn ldlLower(
    comptime kernel: Kernel,
    D: []Real,
    w: usize,
    f: usize,
    err_pivot: *@import("atomic.zig").Value(u64),
) PanelError!void {
    var c0: usize = 0;
    while (c0 < w) : (c0 += 1) {
        var d = D[c0 * w + c0];
        var k0: usize = 0;
        while (k0 < c0) : (k0 += 1) {
            const v = D[k0 * w + c0];
            d -= v * v * D[k0 * w + k0];
        }
        D[c0 * w + c0] = d;
        if (d == 0.0) {
            _ = err_pivot.fetchMin(@intCast(f + c0), .monotonic);
            return error.SingularPivot;
        }
        const dinv = 1.0 / d;
        k0 = 0;
        while (k0 < c0) : (k0 += 1) {
            const akk = D[k0 * w + k0];
            const ajk = D[k0 * w + c0];
            if (ajk == 0.0) continue;
            axpyScaledSub(kernel, D[c0 * w + c0 + 1 .. c0 * w + w], D[k0 * w + c0 + 1 .. k0 * w + w], akk, ajk);
        }
        scaleInPlace(kernel, D[c0 * w + c0 + 1 .. c0 * w + w], dinv);
    }
}

/// `X <- X / Ldᵀ` (Ld lower triangular, w×w). Column-oriented form of
/// `_generic_rdiv_upper_adjoint!`: `X[:,j] -= Ld[j,k]·X[:,k]` for k<j, then the
/// column is scaled by `1/Ld[j,j]`.
fn offdiagSolve(comptime kernel: Kernel, X: []Real, m: usize, w: usize, Ld: []const Real) void {
    if (m == 0) return;
    var j: usize = 1;
    while (j <= w) : (j += 1) {
        var k: usize = 1;
        while (k < j) : (k += 1) {
            const ljk = at(Ld, w, j, k);
            if (ljk != 0.0) axpySub(kernel, col(X, m, j), colConst(X, m, k), ljk);
        }
        scaleInPlace(kernel, col(X, m, j), 1.0 / at(Ld, w, j, j));
    }
}

/// `X <- X / (D Ldᵀ)` (unit-lower Ld, D on its diagonal).
fn offdiagSolveLdl(comptime kernel: Kernel, X: []Real, m: usize, w: usize, Ld: []const Real) void {
    if (m == 0) return;
    var j: usize = 1;
    while (j <= w) : (j += 1) {
        var k: usize = 1;
        while (k < j) : (k += 1) {
            const ljk = at(Ld, w, j, k);
            if (ljk != 0.0) axpySub(kernel, col(X, m, j), colConst(X, m, k), ljk);
        }
    }
    j = 1;
    while (j <= w) : (j += 1) {
        scaleInPlace(kernel, col(X, m, j), 1.0 / at(Ld, w, j, j));
    }
}

inline fn rowChunkMut(D: []Real, m: usize, col1: usize, r0: usize, r1: usize) []Real {
    const p: [*]Real = D.ptr + (col1 - 1) * m + r0;
    return p[0 .. r1 - r0];
}

inline fn rowChunkConst(D: []const Real, m: usize, col1: usize, r0: usize, r1: usize) []const Real {
    const p: [*]const Real = D.ptr + (col1 - 1) * m + r0;
    return p[0 .. r1 - r0];
}

fn offdiagSolveRowChunk(
    comptime style: Style,
    comptime kernel: Kernel,
    Dd: []const Real,
    Doff: []Real,
    m: usize,
    w: usize,
    r0: usize,
    r1: usize,
) void {
    const len = r1 - r0;
    if (len == 0) return;
    const unit = style == .ldlt;
    if (dense_core.tryTrsmCol(false, true, true, unit, len, w, 1.0, Dd, w, Doff[r0..], m)) {
        if (unit) {
            var j: usize = 1;
            while (j <= w) : (j += 1) {
                scaleInPlace(kernel, rowChunkMut(Doff, m, j, r0, r1), 1.0 / at(Dd, w, j, j));
            }
        }
        return;
    }
    var j: usize = 1;
    while (j <= w) : (j += 1) {
        const dst = rowChunkMut(Doff, m, j, r0, r1);
        var k: usize = 1;
        while (k < j) : (k += 1) {
            const ljk = at(Dd, w, j, k);
            if (ljk != 0.0) axpySub(kernel, dst, rowChunkConst(Doff, m, k, r0, r1), ljk);
        }
        if (!unit) scaleInPlace(kernel, dst, 1.0 / at(Dd, w, j, j));
    }
    if (unit) {
        var jj: usize = 1;
        while (jj <= w) : (jj += 1) {
            scaleInPlace(kernel, rowChunkMut(Doff, m, jj, r0, r1), 1.0 / at(Dd, w, jj, jj));
        }
    }
}

fn OffdiagSolveJob(comptime style: Style, comptime kernel: Kernel) type {
    return struct {
        const Ctx = struct {
            Dd: []const Real,
            Doff: []Real,
            m: usize,
            w: usize,
            nworkers: usize,
        };
        fn run(raw: *const anyopaque, worker: usize, nworkers: usize) void {
            _ = nworkers;
            const ctx: *const Ctx = @ptrCast(@alignCast(raw));
            if (worker >= ctx.nworkers) return;
            const r0 = (ctx.m * worker) / ctx.nworkers;
            const r1 = (ctx.m * (worker + 1)) / ctx.nworkers;
            offdiagSolveRowChunk(style, kernel, ctx.Dd, ctx.Doff, ctx.m, ctx.w, r0, r1);
        }
    };
}

fn solveOffdiagMt(
    comptime style: Style,
    comptime kernel: Kernel,
    sh: *Shared,
    Dd: []const Real,
    Doff: []Real,
    m: usize,
    w: usize,
) bool {
    if (sh.blas_threads <= 1 or m < 64 or w <= dense_core.BLAS_MIN) return false;
    const pool = spin_pool.current() orelse return false;
    const work: u128 = @as(u128, m) * @as(u128, w) * @as(u128, w) / 2;
    const gate: u128 = solveMtGate();
    if (work < gate) return false;
    const nthreads = @min(@min(sh.blas_threads, pool.nthreads), m / 32);
    if (nthreads <= 1) return false;
    const J = OffdiagSolveJob(style, kernel);
    var ctx = J.Ctx{ .Dd = Dd, .Doff = Doff, .m = m, .w = w, .nworkers = nthreads };
    pool.run(.{ .ctx = @ptrCast(&ctx), .runFn = J.run });
    return true;
}

fn solveMtGate() u128 {
    // Matches the shared min-panel floor; smaller solves stay in the faster
    // single host-BLAS call and avoid a spin-pool dispatch.
    return 262_144;
}

/// `dst = alpha * src` (contiguous, 4-wide SIMD).
inline fn scaleCopy(kernel: Kernel, noalias dst: []Real, noalias src: []const Real, alpha: Real) void {
    std.debug.assert(dst.len == src.len);
    if (comptime kernel == .simd) {
        const V = @Vector(vw, Real);
        const av: V = @splat(alpha);
        var i: usize = 0;
        while (i + vw <= dst.len) : (i += vw) {
            const sv: V = src[i..][0..vw].*;
            dst[i..][0..vw].* = sv * av;
        }
        while (i < dst.len) : (i += 1) dst[i] = src[i] * alpha;
    } else {
        for (dst, src) |*d, s| d.* = s * alpha;
    }
}

/// `dst += src * alpha`, 4-wide SIMD over the contiguous dimension.
inline fn axpyAdd(comptime kernel: Kernel, noalias dst: []Real, noalias src: []const Real, alpha: Real) void {
    std.debug.assert(dst.len == src.len);
    if (comptime kernel == .simd) {
        const V = @Vector(vw, Real);
        const av: V = @splat(alpha);
        var i: usize = 0;
        while (i + vw <= dst.len) : (i += vw) {
            const dv: V = dst[i..][0..vw].*;
            const sv: V = src[i..][0..vw].*;
            dst[i..][0..vw].* = @mulAdd(V, sv, av, dv);
        }
        while (i < dst.len) : (i += 1) dst[i] = @mulAdd(Real, src[i], alpha, dst[i]);
    } else {
        for (dst, src) |*d, s| d.* = @mulAdd(Real, s, alpha, d.*);
    }
}

/// `dst += (src * s1) * s2` (two-scale rank-k axpy).
inline fn axpyScaledAdd(
    comptime kernel: Kernel,
    dst: []Real,
    src: []const Real,
    s1: Real,
    s2: Real,
) void {
    std.debug.assert(dst.len == src.len);
    if (comptime kernel == .simd) {
        const V = @Vector(vw, Real);
        const s1v: V = @splat(s1);
        const s2v: V = @splat(s2);
        var i: usize = 0;
        while (i + vw <= dst.len) : (i += vw) {
            const sv: V = src[i..][0..vw].*;
            const av = sv * s1v;
            const dv: V = dst[i..][0..vw].*;
            dst[i..][0..vw].* = @mulAdd(V, av, s2v, dv);
        }
        while (i < dst.len) : (i += 1) {
            dst[i] = @mulAdd(Real, src[i] * s1, s2, dst[i]);
        }
    } else {
        for (dst, src) |*d, s| d.* = @mulAdd(Real, s * s1, s2, d.*);
    }
}

/// `S = A Aᵀ` (lower triangle), S an m×m column-major block, A m×w
/// (port of `symm_rankk_update!` / `_generic_syrk!`). S is assumed zeroed.
fn schurChol(comptime kernel: Kernel, S: []Real, m: usize, A: []const Real, w: usize) void {
    if (m == 0) return;
    var k: usize = 1;
    while (k <= w) : (k += 1) {
        const Ak = colConst(A, m, k);
        var j: usize = 1;
        while (j <= m) : (j += 1) {
            const ajk = Ak[j - 1];
            if (ajk == 0.0) continue;
            axpyAdd(kernel, S[(j - 1) * m + (j - 1) .. j * m], Ak[j - 1 ..], ajk);
        }
    }
}

/// Small/medium Cholesky Schur complement computed one lower-triangle column
/// at a time (no pre-zeroing of `S`, keeps each destination column hot in
/// cache, SIMD over rows). Used below the host-BLAS work threshold.
fn schurCholDirect(comptime kernel: Kernel, S: []Real, m: usize, A: []const Real, w: usize) void {
    if (m == 0) return;
    var j: usize = 0;
    while (j < m) : (j += 1) {
        const dst = S[j * m + j .. (j + 1) * m];
        const len = m - j;
        const A0 = A[j..m];
        const aj0 = A[j];
        var r: usize = 0;
        while (r < len) : (r += 1) dst[r] = aj0 * A0[r];
        var k: usize = 1;
        while (k < w) : (k += 1) {
            const Ak = A[k * m .. (k + 1) * m];
            const ajk = Ak[j];
            axpyAdd(kernel, dst, Ak[j..], ajk);
        }
    }
}

/// `S = A diag(D) Aᵀ` (lower triangle), D the w diagonal entries of the panel
/// (port of `rankk_d_update!` generic form). S is assumed zeroed.
fn schurLdlt(comptime kernel: Kernel, S: []Real, m: usize, A: []const Real, w: usize, D: []const Real) void {
    if (m == 0) return;
    var k: usize = 1;
    while (k <= w) : (k += 1) {
        const dk = at(D, w, k, k);
        const Ak = colConst(A, m, k);
        var j: usize = 1;
        while (j <= m) : (j += 1) {
            const ajk = Ak[j - 1];
            if (ajk == 0.0) continue;
            axpyScaledAdd(kernel, S[(j - 1) * m + (j - 1) .. j * m], Ak[j - 1 ..], dk, ajk);
        }
    }
}

// ---------------------------------------------------------------------------
// Right-looking panel step
// ---------------------------------------------------------------------------

/// Shared packed BLAS-3 workspace + lock for the wave workers (the per-panel
/// pack scratch is passed per worker).
const FrontCtx = struct {
    ws: *Front.Workspace,
    lock: *std.Io.Mutex,
};

fn frontIo() std.Io {
    return std.Io.Threaded.global_single_threaded.io();
}

const Shared = struct {
    mat: *const matrices.Mat,
    firstcol: []const Idx,
    lastcol: []const Idx,
    col2super: []const Idx,
    extrows: *const supernodal.Packed,
    diagptr: []const Idx,
    offptr: []const Idx,
    diag: []Real,
    offdiag: []Real,
    check: bool,
    err_code: *@import("atomic.zig").Value(u32),
    err_pivot: *@import("atomic.zig").Value(u64),
    /// Packed BLAS-3 state; null keeps the historical kernels.
    front: ?FrontCtx = null,
    /// Worker count handed to packed BLAS-3 panel kernels (1 on parallel
    /// batch workers; the requested count on main-thread serial panels).
    blas_threads: usize = 1,
    /// Work gate for packed BLAS-3 threading.
    blas_min_panel: usize = std.math.maxInt(usize),
    fused_max: usize = 4,
    micro_max: usize = 64,
    plan: ?*const supernodal.FusedUpdatePlan = null,
};

inline fn subSlice(noalias dst: []Real, noalias src: []const Real) void {
    std.debug.assert(dst.len == src.len);
    const V = @Vector(vw, Real);
    const d = dst.ptr;
    const s = src.ptr;
    var i: usize = 0;
    while (i + vw <= dst.len) : (i += vw) {
        const dv: V = d[i..][0..vw].*;
        const sv: V = s[i..][0..vw].*;
        d[i..][0..vw].* = dv - sv;
    }
    while (i < dst.len) : (i += 1) d[i] -= s[i];
}

inline fn scatterDiagNonContig(
    noalias diag: []Real,
    noalias s_col: []const Real,
    noalias E: []const Idx,
    c: usize,
    p1: usize,
    dcol: usize,
    fK: usize,
) void {
    const d = diag.ptr;
    const sp = s_col.ptr;
    const ep = E.ptr;
    var ii = c;
    while (ii + 4 <= p1) : (ii += 4) {
        const r0: usize = @intCast(ep[ii]);
        const r1: usize = @intCast(ep[ii + 1]);
        const r2: usize = @intCast(ep[ii + 2]);
        const r3: usize = @intCast(ep[ii + 3]);
        const v0 = sp[ii];
        const v1 = sp[ii + 1];
        const v2 = sp[ii + 2];
        const v3 = sp[ii + 3];
        const p0 = dcol + r0 - fK;
        const p1i = dcol + r1 - fK;
        const p2 = dcol + r2 - fK;
        const p3 = dcol + r3 - fK;
        d[p0] -= v0;
        d[p1i] -= v1;
        d[p2] -= v2;
        d[p3] -= v3;
    }
    while (ii < p1) : (ii += 1) {
        const r0: usize = @intCast(ep[ii]);
        d[dcol + r0 - fK] -= sp[ii];
    }
}

inline fn scatterMapOff(
    noalias offdiag: []Real,
    noalias s_col: []const Real,
    noalias map: [*]const u32,
    ocol: usize,
    h: usize,
) void {
    const dst = offdiag.ptr;
    const sp = s_col.ptr;
    var t: usize = 0;
    while (t + 4 <= h) : (t += 4) {
        const s0: usize = map[2 * t];
        const d0: usize = map[2 * t + 1];
        const s1: usize = map[2 * t + 2];
        const d1: usize = map[2 * t + 3];
        const s2: usize = map[2 * t + 4];
        const d2: usize = map[2 * t + 5];
        const s3: usize = map[2 * t + 6];
        const d3: usize = map[2 * t + 7];
        const v0 = sp[s0];
        const v1 = sp[s1];
        const v2 = sp[s2];
        const v3 = sp[s3];
        const p0 = ocol + d0;
        const p1 = ocol + d1;
        const p2 = ocol + d2;
        const p3 = ocol + d3;
        dst[p0] -= v0;
        dst[p1] -= v1;
        dst[p2] -= v2;
        dst[p3] -= v3;
    }
    while (t < h) : (t += 1) {
        const src: usize = map[2 * t];
        const d0: usize = map[2 * t + 1];
        dst[ocol + d0] -= sp[src];
    }
}

inline fn scatterMapOffAll(
    noalias offdiag: []Real,
    noalias s_col: []const Real,
    noalias map: [*]const u32,
    ocol: usize,
    h: usize,
    p1: usize,
) void {
    const dst = offdiag.ptr;
    const sp = s_col.ptr + p1;
    var t: usize = 0;
    while (t + 4 <= h) : (t += 4) {
        const d0: usize = map[2 * t + 1];
        const d1: usize = map[2 * t + 3];
        const d2: usize = map[2 * t + 5];
        const d3: usize = map[2 * t + 7];
        const v0 = sp[t];
        const v1 = sp[t + 1];
        const v2 = sp[t + 2];
        const v3 = sp[t + 3];
        const p0 = ocol + d0;
        const p1i = ocol + d1;
        const p2 = ocol + d2;
        const p3 = ocol + d3;
        dst[p0] -= v0;
        dst[p1i] -= v1;
        dst[p2] -= v2;
        dst[p3] -= v3;
    }
    while (t < h) : (t += 1) {
        const d0: usize = map[2 * t + 1];
        dst[ocol + d0] -= sp[t];
    }
}

inline fn scatterSingleOff(
    noalias offdiag: []Real,
    noalias E: []const Idx,
    noalias EK: []const Idx,
    noalias s_col: []const Real,
    ocol: usize,
    p1: usize,
    m: usize,
    kp0: usize,
    mK: usize,
) void {
    const dst = offdiag.ptr;
    const ep = E.ptr;
    const ekp = EK.ptr;
    const sp = s_col.ptr;
    var kp = kp0;
    var ii2 = p1;
    while (ii2 < m and kp < mK) {
        const r1 = ep[ii2];
        const ek = ekp[kp];
        if (ek == r1) {
            dst[ocol + kp] -= sp[ii2];
            ii2 += 1;
            kp += 1;
        } else if (ek < r1) {
            kp += 1;
        } else {
            ii2 += 1;
        }
    }
}

/// Scatter the lower triangle of the Schur complement `S` (m×m, column-major)
/// into the ancestor blocks owned by each external row (port of the
/// column-oriented cursor loop in `_mtl5_factorize`). Rows of `E` belonging
/// to one target supernode `K` form a contiguous run; process one target
/// supernode at a time, resolving its block bases and off-diagonal row map
/// once per run and applying contiguous runs with SIMD.
fn scatterFusedW(
    comptime style: Style,
    comptime kernel: Kernel,
    comptime W: usize,
    sh: *Shared,
    E: []const Idx,
    m: usize,
    U: []const Real,
    D: ?[]const Real,
    scratch: []Real,
) void {
    _ = kernel;
    if (m == 0) return;
    const map: [*]u32 = @ptrCast(@alignCast(scratch.ptr));
    const weights: [W]Real = blk: {
        var ww: [W]Real = undefined;
        inline for (0..W) |kk| {
            ww[kk] = if (style == .ldlt) at(D.?, W, kk + 1, kk + 1) else 1.0;
        }
        break :blk ww;
    };
    var p0: usize = 0;
    while (p0 < m) {
        const K: usize = @intCast(sh.col2super[@intCast(E[p0])]);
        const fK: usize = @intCast(sh.firstcol[K]);
        const lK: usize = @intCast(sh.lastcol[K]);
        const wK = lK - fK + 1;
        var p1 = p0 + 1;
        while (p1 < m and E[p1] <= @as(Idx, @intCast(lK))) : (p1 += 1) {}
        const EK = sh.extrows.row(K);
        const mK = EK.len;
        const diag_base = @as(usize, @intCast(sh.diagptr[K]));
        const off_base = @as(usize, @intCast(sh.offptr[K]));
        const kp0: usize = if (p1 < m and mK > 0) lowerBound(EK, E[p1]) else mK;
        const g = p1 - p0;
        const e_first: usize = @intCast(E[p0]);
        const e_last: usize = @intCast(E[p1 - 1]);
        const diag_contig = (e_last - e_first + 1 == g);
        const has_off = p1 < m and kp0 < mK;
        var h: usize = 0;
        if (has_off and g > 1) {
            var kp = kp0;
            var ii2 = p1;
            while (ii2 < m and kp < mK) {
                const r1 = E[ii2];
                const ek = EK[kp];
                if (ek == r1) {
                    map[2 * h] = @intCast(ii2);
                    map[2 * h + 1] = @intCast(kp);
                    h += 1;
                    ii2 += 1;
                    kp += 1;
                } else if (ek < r1) {
                    kp += 1;
                } else {
                    ii2 += 1;
                }
            }
        }
        var c = p0;
        while (c < p1) : (c += 1) {
            const c2: usize = @intCast(E[c] - @as(Idx, @intCast(fK)) + 1);
            const dcol = diag_base + (c2 - 1) * wK;
            var uc: [W]Real = undefined;
            inline for (0..W) |kk| uc[kk] = U[c + kk * m] * weights[kk];
            if (diag_contig) {
                const len = p1 - c;
                const dstart = dcol + @as(usize, @intCast(E[c])) - fK;
                const dst = sh.diag[dstart .. dstart + len];
                inline for (0..W) |kk| {
                    const alpha = U[c + kk * m] * weights[kk];
                    if (alpha != 0.0) {
                        axpySubSlice(dst, U[kk * m + c .. kk * m + p1], alpha);
                    }
                }
            } else {
                var ii = c;
                const dp = sh.diag.ptr + dcol;
                while (ii + 4 <= p1) : (ii += 4) {
                    var s0: Real = 0;
                    var s1: Real = 0;
                    var s2: Real = 0;
                    var s3: Real = 0;
                    inline for (0..W) |kk| {
                        const base = kk * m;
                        s0 += U[base + ii] * uc[kk];
                        s1 += U[base + ii + 1] * uc[kk];
                        s2 += U[base + ii + 2] * uc[kk];
                        s3 += U[base + ii + 3] * uc[kk];
                    }
                    dp[@as(usize, @intCast(E[ii])) - fK] -= s0;
                    dp[@as(usize, @intCast(E[ii + 1])) - fK] -= s1;
                    dp[@as(usize, @intCast(E[ii + 2])) - fK] -= s2;
                    dp[@as(usize, @intCast(E[ii + 3])) - fK] -= s3;
                }
                while (ii < p1) : (ii += 1) {
                    var s0: Real = 0;
                    inline for (0..W) |kk| s0 += U[kk * m + ii] * uc[kk];
                    dp[@as(usize, @intCast(E[ii])) - fK] -= s0;
                }
            }
            if (has_off) {
                const ocol = off_base + (c2 - 1) * mK;
                if (g > 1) {
                    const dp = sh.offdiag.ptr + ocol;
                    var t: usize = 0;
                    while (t + 4 <= h) : (t += 4) {
                        const si0: usize = map[2 * t];
                        const o0: usize = map[2 * t + 1];
                        const si1: usize = map[2 * t + 2];
                        const o1: usize = map[2 * t + 3];
                        const si2: usize = map[2 * t + 4];
                        const o2: usize = map[2 * t + 5];
                        const si3: usize = map[2 * t + 6];
                        const o3: usize = map[2 * t + 7];
                        var d0: Real = 0;
                        var d1: Real = 0;
                        var d2: Real = 0;
                        var d3: Real = 0;
                        inline for (0..W) |kk| {
                            const base = kk * m;
                            d0 += U[base + si0] * uc[kk];
                            d1 += U[base + si1] * uc[kk];
                            d2 += U[base + si2] * uc[kk];
                            d3 += U[base + si3] * uc[kk];
                        }
                        dp[o0] -= d0;
                        dp[o1] -= d1;
                        dp[o2] -= d2;
                        dp[o3] -= d3;
                    }
                    while (t < h) : (t += 1) {
                        const si0: usize = map[2 * t];
                        const o0: usize = map[2 * t + 1];
                        var d0: Real = 0;
                        inline for (0..W) |kk| d0 += U[kk * m + si0] * uc[kk];
                        dp[o0] -= d0;
                    }
                } else {
                    var kp = kp0;
                    var ii2 = p1;
                    const dp = sh.offdiag.ptr + ocol;
                    while (ii2 < m and kp < mK) {
                        const r1 = E[ii2];
                        const ek = EK[kp];
                        if (ek == r1) {
                            var d0: Real = 0;
                            inline for (0..W) |kk| d0 += U[kk * m + ii2] * uc[kk];
                            dp[kp] -= d0;
                            ii2 += 1;
                            kp += 1;
                        } else if (ek < r1) {
                            kp += 1;
                        } else {
                            ii2 += 1;
                        }
                    }
                }
            }
        }
        p0 = p1;
    }
}

fn scatterFusedSmall(
    comptime style: Style,
    comptime kernel: Kernel,
    sh: *Shared,
    E: []const Idx,
    m: usize,
    U: []const Real,
    w: usize,
    D: ?[]const Real,
    scratch: []Real,
) void {
    switch (w) {
        1 => scatterFusedW(style, kernel, 1, sh, E, m, U, D, scratch),
        2 => scatterFusedW(style, kernel, 2, sh, E, m, U, D, scratch),
        3 => scatterFusedW(style, kernel, 3, sh, E, m, U, D, scratch),
        4 => scatterFusedW(style, kernel, 4, sh, E, m, U, D, scratch),
        5 => scatterFusedW(style, kernel, 5, sh, E, m, U, D, scratch),
        6 => scatterFusedW(style, kernel, 6, sh, E, m, U, D, scratch),
        7 => scatterFusedW(style, kernel, 7, sh, E, m, U, D, scratch),
        8 => scatterFusedW(style, kernel, 8, sh, E, m, U, D, scratch),
        else => unreachable,
    }
}

const V4 = @Vector(4, Real);

inline fn microDiagBlock(
    comptime style: Style,
    noalias Dd: []Real,
    wK: usize,
    noalias cpos: [*]const u32,
    noalias U: []const Real,
    ldU: usize,
    p0: usize,
    cb: usize,
    rb: usize,
    wd: usize,
    D: ?[]const Real,
    comptime masked: bool,
) void {
    var acc: [4]V4 = .{ @splat(0.0), @splat(0.0), @splat(0.0), @splat(0.0) };
    var k: usize = 0;
    while (k < wd) : (k += 1) {
        const dk: Real = if (comptime style == .ldlt) D.?[k] else 1.0;
        const rbase = p0 + rb + k * ldU;
        const av: V4 = U[rbase..][0..4].*;
        inline for (0..4) |c| {
            const cv = U[p0 + cb + c + k * ldU] * dk;
            const cvv: V4 = @splat(cv);
            acc[c] = @mulAdd(V4, av, cvv, acc[c]);
        }
    }
    const contig = !masked and (cpos[rb + 3] - cpos[rb] == 3);
    inline for (0..4) |c| {
        const col_i: usize = cpos[cb + c];
        const base = col_i * wK;
        if (contig) {
            const row0: usize = cpos[rb];
            const dv: V4 = Dd[base + row0 ..][0..4].*;
            Dd[base + row0 ..][0..4].* = dv - acc[c];
        } else {
            const vals: [4]Real = acc[c];
            inline for (0..4) |r| {
                if (!masked or r >= c) {
                    const row: usize = cpos[rb + r];
                    Dd[base + row] -= vals[r];
                }
            }
        }
    }
}

inline fn microOffBlock(
    comptime style: Style,
    comptime C: usize,
    noalias Doff: []Real,
    mK: usize,
    noalias cpos: [*]const u32,
    noalias dst: [*]const u32,
    noalias U: []const Real,
    ldU: usize,
    p0: usize,
    p1: usize,
    cb: usize,
    t: usize,
    wd: usize,
    D: ?[]const Real,
) void {
    var any = false;
    inline for (0..4) |r| {
        if (dst[t + r] != no_dst) any = true;
    }
    if (!any) return;
    var acc: [C]V4 = undefined;
    inline for (0..C) |c| acc[c] = @splat(0.0);
    var k: usize = 0;
    while (k < wd) : (k += 1) {
        const dk: Real = if (comptime style == .ldlt) D.?[k] else 1.0;
        const rbase = p1 + t + k * ldU;
        const av: V4 = U[rbase..][0..4].*;
        inline for (0..C) |c| {
            const cv = U[p0 + cb + c + k * ldU] * dk;
            const cvv: V4 = @splat(cv);
            acc[c] = @mulAdd(V4, av, cvv, acc[c]);
        }
    }
    const all_match = dst[t] != no_dst and dst[t + 1] != no_dst and dst[t + 2] != no_dst and dst[t + 3] != no_dst;
    const contig = all_match and (dst[t + 3] - dst[t] == 3);
    inline for (0..C) |c| {
        const col_i: usize = cpos[cb + c];
        const base = col_i * mK;
        if (contig) {
            const r0: usize = dst[t];
            const dv: V4 = Doff[base + r0 ..][0..4].*;
            Doff[base + r0 ..][0..4].* = dv - acc[c];
        } else {
            const vals: [4]Real = acc[c];
            inline for (0..4) |r| {
                const d = dst[t + r];
                if (d != no_dst) Doff[base + d] -= vals[r];
            }
        }
    }
}

inline fn microOffBlockDispatch(
    comptime style: Style,
    C: usize,
    noalias Doff: []Real,
    mK: usize,
    noalias cpos: [*]const u32,
    noalias dst: [*]const u32,
    noalias U: []const Real,
    ldU: usize,
    p0: usize,
    p1: usize,
    cb: usize,
    t: usize,
    wd: usize,
    D: ?[]const Real,
) void {
    switch (C) {
        4 => microOffBlock(style, 4, Doff, mK, cpos, dst, U, ldU, p0, p1, cb, t, wd, D),
        3 => microOffBlock(style, 3, Doff, mK, cpos, dst, U, ldU, p0, p1, cb, t, wd, D),
        2 => microOffBlock(style, 2, Doff, mK, cpos, dst, U, ldU, p0, p1, cb, t, wd, D),
        1 => microOffBlock(style, 1, Doff, mK, cpos, dst, U, ldU, p0, p1, cb, t, wd, D),
        else => unreachable,
    }
}

inline fn microDot(
    comptime style: Style,
    noalias U: []const Real,
    ldU: usize,
    rowA: usize,
    rowB: usize,
    wd: usize,
    D: ?[]const Real,
) Real {
    var s: Real = 0;
    var k: usize = 0;
    while (k < wd) : (k += 1) {
        const dk: Real = if (comptime style == .ldlt) D.?[k] else 1.0;
        s += U[rowA + k * ldU] * U[rowB + k * ldU] * dk;
    }
    return s;
}

inline fn microDiagPair4(
    comptime style: Style,
    noalias Dd: []Real,
    wK: usize,
    noalias cpos: [*]const u32,
    noalias U: []const Real,
    ldU: usize,
    p0: usize,
    cb: usize,
    rb: usize,
    wd: usize,
    D: ?[]const Real,
) void {
    var acc0: [4]V4 = .{ @splat(0.0), @splat(0.0), @splat(0.0), @splat(0.0) };
    var acc1: [4]V4 = .{ @splat(0.0), @splat(0.0), @splat(0.0), @splat(0.0) };
    var k: usize = 0;
    while (k < wd) : (k += 1) {
        const dk: Real = if (comptime style == .ldlt) D.?[k] else 1.0;
        const av0: V4 = U[p0 + rb + k * ldU ..][0..4].*;
        const av1: V4 = U[p0 + rb + 4 + k * ldU ..][0..4].*;
        inline for (0..4) |c| {
            const cv = U[p0 + cb + c + k * ldU] * dk;
            const cvv: V4 = @splat(cv);
            acc0[c] = @mulAdd(V4, av0, cvv, acc0[c]);
            acc1[c] = @mulAdd(V4, av1, cvv, acc1[c]);
        }
    }
    const contig0 = (cpos[rb + 3] - cpos[rb] == 3);
    const contig1 = (cpos[rb + 7] - cpos[rb + 4] == 3);
    inline for (0..4) |c| {
        const col_i: usize = cpos[cb + c];
        const base = col_i * wK;
        if (contig0) {
            const r0: usize = cpos[rb];
            const dv0: V4 = Dd[base + r0 ..][0..4].*;
            Dd[base + r0 ..][0..4].* = dv0 - acc0[c];
        } else {
            const v0: [4]Real = acc0[c];
            inline for (0..4) |r| Dd[base + @as(usize, cpos[rb + r])] -= v0[r];
        }
        if (contig1) {
            const r1: usize = cpos[rb + 4];
            const dv1: V4 = Dd[base + r1 ..][0..4].*;
            Dd[base + r1 ..][0..4].* = dv1 - acc1[c];
        } else {
            const v1: [4]Real = acc1[c];
            inline for (0..4) |r| Dd[base + @as(usize, cpos[rb + 4 + r])] -= v1[r];
        }
    }
}

inline fn microOffBlock8(
    comptime style: Style,
    noalias Doff: []Real,
    mK: usize,
    noalias cpos: [*]const u32,
    noalias dst: [*]const u32,
    noalias U: []const Real,
    ldU: usize,
    p0: usize,
    p1: usize,
    cb: usize,
    t: usize,
    wd: usize,
    D: ?[]const Real,
) void {
    var any0 = false;
    var any1 = false;
    inline for (0..4) |r| {
        if (dst[t + r] != no_dst) any0 = true;
        if (dst[t + 4 + r] != no_dst) any1 = true;
    }
    if (!any0 and !any1) return;
    var acc0: [4]V4 = .{ @splat(0.0), @splat(0.0), @splat(0.0), @splat(0.0) };
    var acc1: [4]V4 = .{ @splat(0.0), @splat(0.0), @splat(0.0), @splat(0.0) };
    var k: usize = 0;
    while (k < wd) : (k += 1) {
        const dk: Real = if (comptime style == .ldlt) D.?[k] else 1.0;
        const av0: V4 = U[p1 + t + k * ldU ..][0..4].*;
        const av1: V4 = U[p1 + t + 4 + k * ldU ..][0..4].*;
        inline for (0..4) |c| {
            const cv = U[p0 + cb + c + k * ldU] * dk;
            const cvv: V4 = @splat(cv);
            acc0[c] = @mulAdd(V4, av0, cvv, acc0[c]);
            acc1[c] = @mulAdd(V4, av1, cvv, acc1[c]);
        }
    }
    const c0 = dst[t] != no_dst and dst[t + 1] != no_dst and dst[t + 2] != no_dst and dst[t + 3] != no_dst and (dst[t + 3] - dst[t] == 3);
    const c1 = dst[t + 4] != no_dst and dst[t + 5] != no_dst and dst[t + 6] != no_dst and dst[t + 7] != no_dst and (dst[t + 7] - dst[t + 4] == 3);
    inline for (0..4) |c| {
        const col_i: usize = cpos[cb + c];
        const base = col_i * mK;
        if (c0) {
            const r0: usize = dst[t];
            const dv0: V4 = Doff[base + r0 ..][0..4].*;
            Doff[base + r0 ..][0..4].* = dv0 - acc0[c];
        } else {
            const v0: [4]Real = acc0[c];
            inline for (0..4) |r| {
                const d0 = dst[t + r];
                if (d0 != no_dst) Doff[base + d0] -= v0[r];
            }
        }
        if (c1) {
            const r1: usize = dst[t + 4];
            const dv1: V4 = Doff[base + r1 ..][0..4].*;
            Doff[base + r1 ..][0..4].* = dv1 - acc1[c];
        } else {
            const v1: [4]Real = acc1[c];
            inline for (0..4) |r| {
                const d1 = dst[t + 4 + r];
                if (d1 != no_dst) Doff[base + d1] -= v1[r];
            }
        }
    }
}

const ColRange = struct { lo: usize, hi: usize };

fn fusedColumnRange(m: usize, worker: usize, nworkers: usize, weight_prefix: ?[*]const u32) ColRange {
    var w_lo = (m * worker) / nworkers;
    var w_hi = (m * (worker + 1)) / nworkers;
    if (weight_prefix) |pref| {
        const total: u64 = pref[m];
        if (total != 0 and nworkers > 1) {
            const target_lo: u64 = (total * worker) / nworkers;
            const target_hi: u64 = (total * (worker + 1)) / nworkers;
            var l: usize = 0;
            var h: usize = m;
            while (l < h) {
                const mid = l + (h - l) / 2;
                if (@as(u64, pref[mid]) < target_lo) l = mid + 1 else h = mid;
            }
            w_lo = l;
            l = 0;
            h = m;
            while (l < h) {
                const mid = l + (h - l) / 2;
                if (@as(u64, pref[mid]) < target_hi) l = mid + 1 else h = mid;
            }
            w_hi = l;
        }
    }
    return .{ .lo = w_lo, .hi = w_hi };
}

fn fusedSchurPlanRun(
    comptime style: Style,
    comptime kernel: Kernel,
    sh: *Shared,
    plan: *const supernodal.FusedUpdatePlan,
    j: usize,
    m: usize,
    U: []const Real,
    wd: usize,
    D: ?[]const Real,
    scratch: []Real,
    worker: usize,
    nworkers: usize,
    weight_prefix: ?[*]const u32,
) void {
    _ = kernel;
    if (m == 0) return;
    var wstack: [256]Real = undefined;
    var weights_opt: ?[]const Real = null;
    if (comptime style == .ldlt) {
        var wslice: []Real = undefined;
        if (scratch.len >= wd) {
            wslice = scratch[0..wd];
        } else if (wd <= wstack.len) {
            wslice = wstack[0..wd];
        } else return;
        var kk: usize = 0;
        while (kk < wd) : (kk += 1) wslice[kk] = at(D.?, wd, kk + 1, kk + 1);
        weights_opt = wslice;
    }
    const weights = weights_opt;
    const rng = fusedColumnRange(m, worker, nworkers, weight_prefix);
    const w_lo = rng.lo;
    const w_hi = rng.hi;
    const gi_start: usize = plan.panel_group_ptr[j];
    const gi_end: usize = plan.panel_group_ptr[j + 1];
    var cpos_off: usize = plan.panel_cpos_ptr[j];
    var gi: usize = gi_start;
    while (gi < gi_end) : (gi += 1) {
        const K: usize = plan.group_k[gi];
        const p0: usize = plan.group_p0[gi];
        const p1: usize = plan.group_p1[gi];
        const g = p1 - p0;
        const cpos_ptr: [*]const u32 = plan.cpos_data.ptr + cpos_off;
        cpos_off += g;
        if (p1 <= w_lo or p0 >= w_hi) continue;
        const c_lo = @max(p0, w_lo);
        const c_hi = @min(p1, w_hi);
        if (c_lo >= c_hi) continue;
        const fK: usize = @intCast(sh.firstcol[K]);
        const lK: usize = @intCast(sh.lastcol[K]);
        const wK = lK - fK + 1;
        const DdK = sh.diag[@intCast(sh.diagptr[K])..@intCast(sh.diagptr[K + 1])];
        const DoffK = sh.offdiag[@intCast(sh.offptr[K])..@intCast(sh.offptr[K + 1])];
        const mK = sh.extrows.row(K).len;
        const h = m - p1;
        const dst_ptr: [*]const u32 = plan.dst_data.ptr + plan.group_dst_start[gi];
        var cb: usize = c_lo - p0;
        const cb_end = c_hi - p0;
        while (cb < cb_end) {
            const rem = cb_end - cb;
            const C = @min(@as(usize, 4), rem);
            if (C == 4) {
                microDiagBlock(style, DdK, wK, cpos_ptr, U, m, p0, cb, cb, wd, weights, true);
                var rb = cb + 4;
                while (rb + 8 <= g) : (rb += 8) {
                    microDiagPair4(style, DdK, wK, cpos_ptr, U, m, p0, cb, rb, wd, weights);
                }
                if (rb + 4 <= g) {
                    microDiagBlock(style, DdK, wK, cpos_ptr, U, m, p0, cb, rb, wd, weights, false);
                    rb += 4;
                }
                while (rb < g) : (rb += 1) {
                    const colSrc = p0 + rb;
                    inline for (0..4) |c| {
                        const rowSrc = p0 + cb + c;
                        const s = microDot(style, U, m, colSrc, rowSrc, wd, weights);
                        const colPos: usize = cpos_ptr[cb + c];
                        const rowPos: usize = cpos_ptr[rb];
                        DdK[colPos * wK + rowPos] -= s;
                    }
                }
            } else {
                var c2: usize = 0;
                while (c2 < C) : (c2 += 1) {
                    const ci2 = cb + c2;
                    var ri: usize = ci2;
                    while (ri < g) : (ri += 1) {
                        const s = microDot(style, U, m, p0 + ri, p0 + ci2, wd, weights);
                        const colPos: usize = cpos_ptr[ci2];
                        const rowPos: usize = cpos_ptr[ri];
                        DdK[colPos * wK + rowPos] -= s;
                    }
                }
            }
            if (h > 0 and mK > 0) {
                var t: usize = 0;
                if (C == 4) {
                    while (t + 8 <= h) : (t += 8) {
                        microOffBlock8(style, DoffK, mK, cpos_ptr, dst_ptr, U, m, p0, p1, cb, t, wd, weights);
                    }
                }
                while (t + 4 <= h) : (t += 4) {
                    microOffBlockDispatch(style, C, DoffK, mK, cpos_ptr, dst_ptr, U, m, p0, p1, cb, t, wd, weights);
                }
                while (t < h) : (t += 1) {
                    const d = dst_ptr[t];
                    if (d == no_dst) continue;
                    const rowSrc = p1 + t;
                    var c2: usize = 0;
                    while (c2 < C) : (c2 += 1) {
                        const s = microDot(style, U, m, rowSrc, p0 + cb + c2, wd, weights);
                        const colPos: usize = cpos_ptr[cb + c2];
                        DoffK[colPos * mK + d] -= s;
                    }
                }
            }
            cb += C;
        }
    }
}

fn fusedSchurRun(
    comptime style: Style,
    comptime kernel: Kernel,
    sh: *Shared,
    j: usize,
    E: []const Idx,
    m: usize,
    U: []const Real,
    wd: usize,
    D: ?[]const Real,
    scratch: []Real,
    worker: usize,
    nworkers: usize,
    weight_prefix: ?[*]const u32,
) void {
    if (m == 0) return;
    if (sh.plan) |plan| {
        if (j <= plan.ns and j + 1 < plan.panel_group_ptr.len and
            plan.panel_group_ptr[j] != plan.panel_group_ptr[j + 1])
        {
            fusedSchurPlanRun(
                style,
                kernel,
                sh,
                plan,
                j,
                m,
                U,
                wd,
                D,
                scratch,
                worker,
                nworkers,
                weight_prefix,
            );
            return;
        }
    }
    const map: [*]u32 = @ptrCast(@alignCast(scratch.ptr));
    var wstack: [256]Real = undefined;
    var weights_opt: ?[]const Real = null;
    if (comptime style == .ldlt) {
        const map_reals = (m * @sizeOf(u32) + @sizeOf(Real) - 1) / @sizeOf(Real);
        var wslice: []Real = undefined;
        if (scratch.len >= map_reals + wd) {
            wslice = scratch[map_reals .. map_reals + wd];
        } else if (wd <= wstack.len) {
            wslice = wstack[0..wd];
        } else {
            wslice = scratch[0..wd];
        }
        var kk: usize = 0;
        while (kk < wd) : (kk += 1) {
            wslice[kk] = at(D.?, wd, kk + 1, kk + 1);
        }
        weights_opt = wslice;
    }
    const weights = weights_opt;
    const rng = fusedColumnRange(m, worker, nworkers, weight_prefix);
    const w_lo = rng.lo;
    const w_hi = rng.hi;
    var p0: usize = 0;
    while (p0 < m) {
        const K: usize = @intCast(sh.col2super[@intCast(E[p0])]);
        const fK: usize = @intCast(sh.firstcol[K]);
        const lK: usize = @intCast(sh.lastcol[K]);
        const wK = lK - fK + 1;
        var p1 = p0 + 1;
        while (p1 < m and E[p1] <= @as(Idx, @intCast(lK))) : (p1 += 1) {}
        if (p1 <= w_lo or p0 >= w_hi) {
            p0 = p1;
            continue;
        }
        const c_lo = @max(p0, w_lo);
        const c_hi = @min(p1, w_hi);
        if (c_lo >= c_hi) {
            p0 = p1;
            continue;
        }
        const EK = sh.extrows.row(K);
        const mK = EK.len;
        const g = p1 - p0;
        const h = m - p1;
        const DdK = sh.diag[@intCast(sh.diagptr[K])..@intCast(sh.diagptr[K + 1])];
        const DoffK = sh.offdiag[@intCast(sh.offptr[K])..@intCast(sh.offptr[K + 1])];
        const cpos = map;
        var ci: usize = 0;
        while (ci < g) : (ci += 1) {
            cpos[ci] = @intCast(@as(usize, @intCast(E[p0 + ci])) - fK);
        }
        const dst = map + g;
        if (h > 0 and mK > 0) {
            var kp: usize = lowerBound(EK, E[p1]);
            var t: usize = 0;
            while (t < h) : (t += 1) {
                const r = E[p1 + t];
                while (kp < mK and EK[kp] < r) kp += 1;
                if (kp < mK and EK[kp] == r) {
                    dst[t] = @intCast(kp);
                    kp += 1;
                } else {
                    dst[t] = no_dst;
                }
            }
        } else {
            var t: usize = 0;
            while (t < h) : (t += 1) dst[t] = no_dst;
        }

        var cb: usize = c_lo - p0;
        const cb_end = c_hi - p0;
        while (cb < cb_end) {
            const rem = cb_end - cb;
            const C = @min(@as(usize, 4), rem);
            // diagonal rows: lower triangle from cb (or cb..g for tail cols)
            if (C == 4) {
                microDiagBlock(style, DdK, wK, cpos, U, m, p0, cb, cb, wd, weights, true);
                var rb = cb + 4;
                while (rb + 8 <= g) : (rb += 8) {
                    microDiagPair4(style, DdK, wK, cpos, U, m, p0, cb, rb, wd, weights);
                }
                if (rb + 4 <= g) {
                    microDiagBlock(style, DdK, wK, cpos, U, m, p0, cb, rb, wd, weights, false);
                    rb += 4;
                }
                while (rb < g) : (rb += 1) {
                    const colSrc = p0 + rb;
                    inline for (0..4) |c| {
                        const rowSrc = p0 + cb + c;
                        const s = microDot(style, U, m, colSrc, rowSrc, wd, weights);
                        const colPos: usize = cpos[cb + c];
                        const rowPos: usize = cpos[rb];
                        DdK[colPos * wK + rowPos] -= s;
                    }
                }
            } else {
                // tail column block: all rows are a small triangle
                var c2: usize = 0;
                while (c2 < C) : (c2 += 1) {
                    const ci2 = cb + c2;
                    var ri: usize = ci2;
                    while (ri < g) : (ri += 1) {
                        const s = microDot(style, U, m, p0 + ri, p0 + ci2, wd, weights);
                        const colPos: usize = cpos[ci2];
                        const rowPos: usize = cpos[ri];
                        DdK[colPos * wK + rowPos] -= s;
                    }
                }
            }
            // off-diagonal rows
            if (h > 0 and mK > 0) {
                var t: usize = 0;
                if (C == 4) {
                    while (t + 8 <= h) : (t += 8) {
                        microOffBlock8(style, DoffK, mK, cpos, dst, U, m, p0, p1, cb, t, wd, weights);
                    }
                }
                while (t + 4 <= h) : (t += 4) {
                    microOffBlockDispatch(style, C, DoffK, mK, cpos, dst, U, m, p0, p1, cb, t, wd, weights);
                }
                while (t < h) : (t += 1) {
                    const d = dst[t];
                    if (d == no_dst) continue;
                    const rowSrc = p1 + t;
                    var c2: usize = 0;
                    while (c2 < C) : (c2 += 1) {
                        const s = microDot(style, U, m, rowSrc, p0 + cb + c2, wd, weights);
                        const colPos: usize = cpos[cb + c2];
                        DoffK[colPos * mK + d] -= s;
                    }
                }
            }
            cb += C;
        }
        p0 = p1;
    }
}

fn fusedSchur(
    comptime style: Style,
    comptime kernel: Kernel,
    sh: *Shared,
    j: usize,
    E: []const Idx,
    m: usize,
    U: []const Real,
    wd: usize,
    D: ?[]const Real,
    scratch: []Real,
) void {
    fusedSchurRun(style, kernel, sh, j, E, m, U, wd, D, scratch, 0, 1, null);
}

fn FusedSchurJob(comptime style: Style, comptime kernel: Kernel) type {
    return struct {
        const Ctx = struct {
            sh: *Shared,
            j: usize,
            E: []const Idx,
            m: usize,
            U: []const Real,
            wd: usize,
            D: ?[]const Real,
            scratch: []Real,
            stride: usize,
            nworkers: usize,
            weight_prefix: ?[*]const u32,
        };
        fn run(raw: *const anyopaque, worker: usize, nworkers: usize) void {
            _ = nworkers;
            const ctx: *const Ctx = @ptrCast(@alignCast(raw));
            if (worker >= ctx.nworkers) return;
            const off = worker * ctx.stride;
            fusedSchurRun(
                style,
                kernel,
                ctx.sh,
                ctx.j,
                ctx.E,
                ctx.m,
                ctx.U,
                ctx.wd,
                ctx.D,
                ctx.scratch[off .. off + ctx.stride],
                worker,
                ctx.nworkers,
                ctx.weight_prefix,
            );
        }
    };
}

/// Per-column work estimate (`wd * (remaining diagonal rows + matched off-diagonal
/// rows)`) as a cumulative prefix in the scratch tail, so heavier early target
/// groups do not leave workers idle when `m` columns are split naively.
fn buildFusedWeightPrefix(
    sh: *const Shared,
    E: []const Idx,
    m: usize,
    wd: usize,
    scratch: []Real,
    used_reals: usize,
) ?[*]const u32 {
    const base_addr = @intFromPtr(scratch.ptr);
    const start_bytes = used_reals * @sizeOf(Real);
    const misalign = (4 - ((base_addr + start_bytes) & 3)) & 3;
    const need_bytes = misalign + (m + 1) * @sizeOf(u32);
    const need_reals = (start_bytes + need_bytes + @sizeOf(Real) - 1) / @sizeOf(Real);
    if (scratch.len < need_reals) return null;
    const pref: [*]u32 = @ptrFromInt(base_addr + start_bytes + misalign);
    pref[0] = 0;
    var acc: u64 = 0;
    var gp: usize = 0;
    while (gp < m) {
        const K: usize = @intCast(sh.col2super[@intCast(E[gp])]);
        const lK: usize = @intCast(sh.lastcol[K]);
        var p1 = gp + 1;
        while (p1 < m and E[p1] <= @as(Idx, @intCast(lK))) : (p1 += 1) {}
        const g = p1 - gp;
        var h: u64 = 0;
        if (p1 < m) {
            const EK = sh.extrows.row(K);
            var kp = lowerBound(EK, E[p1]);
            var ii = p1;
            while (ii < m and kp < EK.len) {
                const a = EK[kp];
                const r = E[ii];
                if (a == r) {
                    h += 1;
                    ii += 1;
                    kp += 1;
                } else if (a < r) {
                    kp += 1;
                } else {
                    ii += 1;
                }
            }
        }
        var i: usize = 0;
        while (i < g) : (i += 1) {
            acc += @as(u64, wd) * ((g - i) + h);
            if (acc > std.math.maxInt(u32)) return null;
            pref[gp + i + 1] = @intCast(acc);
        }
        gp = p1;
    }
    return pref;
}

fn fusedSchurMt(
    comptime style: Style,
    comptime kernel: Kernel,
    sh: *Shared,
    j: usize,
    E: []const Idx,
    m: usize,
    U: []const Real,
    wd: usize,
    D: ?[]const Real,
    scratch: []Real,
    threads: usize,
) void {
    if (threads <= 1 or m == 0) {
        fusedSchur(style, kernel, sh, j, E, m, U, wd, D, scratch);
        return;
    }
    const pool = spin_pool.current() orelse {
        fusedSchur(style, kernel, sh, j, E, m, U, wd, D, scratch);
        return;
    };
    const nthreads = @min(@min(threads, pool.nthreads), m);
    const work: u128 = @as(u128, m) * @as(u128, m) * @as(u128, wd) / 2;
    if (nthreads <= 1 or work < @as(u128, 16384) * @as(u128, nthreads)) {
        fusedSchur(style, kernel, sh, j, E, m, U, wd, D, scratch);
        return;
    }
    const map_reals = (@as(usize, m) * 2 * @sizeOf(u32) + @sizeOf(Real) - 1) / @sizeOf(Real) + 1;
    const stride = map_reals + (if (style == .ldlt) wd else 0) + 1;
    if (nthreads * stride > scratch.len) {
        fusedSchur(style, kernel, sh, j, E, m, U, wd, D, scratch);
        return;
    }
    const weight_prefix: ?[*]const u32 = if (m >= 192)
        buildFusedWeightPrefix(sh, E, m, wd, scratch, nthreads * stride)
    else
        null;
    const J = FusedSchurJob(style, kernel);
    var ctx = J.Ctx{
        .sh = sh,
        .j = j,
        .E = E,
        .m = m,
        .U = U,
        .wd = wd,
        .D = D,
        .scratch = scratch,
        .stride = stride,
        .nworkers = nthreads,
        .weight_prefix = weight_prefix,
    };
    pool.run(.{ .ctx = @ptrCast(&ctx), .runFn = J.run });
}

inline fn axpySubSlice(noalias dst: []Real, noalias src: []const Real, alpha: Real) void {
    std.debug.assert(dst.len == src.len);
    const V = @Vector(vw, Real);
    const av: V = @splat(alpha);
    const d = dst.ptr;
    const s = src.ptr;
    var i: usize = 0;
    while (i + vw <= dst.len) : (i += vw) {
        const dv: V = d[i..][0..vw].*;
        const sv: V = s[i..][0..vw].*;
        d[i..][0..vw].* = @mulAdd(V, -sv, av, dv);
    }
    while (i < dst.len) : (i += 1) d[i] = @mulAdd(Real, -s[i], alpha, d[i]);
}

inline fn scatterDiagRank1(
    noalias diag: []Real,
    noalias v: []const Real,
    noalias E: []const Idx,
    c: usize,
    p1: usize,
    dcol: usize,
    fK: usize,
    alpha: Real,
) void {
    const d = diag.ptr;
    const vp = v.ptr;
    const ep = E.ptr;
    var ii = c;
    while (ii + 4 <= p1) : (ii += 4) {
        const r0: usize = @intCast(ep[ii]);
        const r1: usize = @intCast(ep[ii + 1]);
        const r2: usize = @intCast(ep[ii + 2]);
        const r3: usize = @intCast(ep[ii + 3]);
        const p0 = dcol + r0 - fK;
        const p1i = dcol + r1 - fK;
        const p2 = dcol + r2 - fK;
        const p3 = dcol + r3 - fK;
        d[p0] = @mulAdd(Real, -vp[ii], alpha, d[p0]);
        d[p1i] = @mulAdd(Real, -vp[ii + 1], alpha, d[p1i]);
        d[p2] = @mulAdd(Real, -vp[ii + 2], alpha, d[p2]);
        d[p3] = @mulAdd(Real, -vp[ii + 3], alpha, d[p3]);
    }
    while (ii < p1) : (ii += 1) {
        const r0: usize = @intCast(ep[ii]);
        d[dcol + r0 - fK] = @mulAdd(Real, -vp[ii], alpha, d[dcol + r0 - fK]);
    }
}

inline fn scatterMapOffRank1(
    noalias offdiag: []Real,
    noalias v: []const Real,
    noalias map: [*]const u32,
    ocol: usize,
    h: usize,
    alpha: Real,
) void {
    const dst = offdiag.ptr;
    const vp = v.ptr;
    var t: usize = 0;
    while (t + 4 <= h) : (t += 4) {
        const s0: usize = map[2 * t];
        const d0: usize = map[2 * t + 1];
        const s1: usize = map[2 * t + 2];
        const d1: usize = map[2 * t + 3];
        const s2: usize = map[2 * t + 4];
        const d2: usize = map[2 * t + 5];
        const s3: usize = map[2 * t + 6];
        const d3: usize = map[2 * t + 7];
        const p0 = ocol + d0;
        const p1 = ocol + d1;
        const p2 = ocol + d2;
        const p3 = ocol + d3;
        dst[p0] = @mulAdd(Real, -vp[s0], alpha, dst[p0]);
        dst[p1] = @mulAdd(Real, -vp[s1], alpha, dst[p1]);
        dst[p2] = @mulAdd(Real, -vp[s2], alpha, dst[p2]);
        dst[p3] = @mulAdd(Real, -vp[s3], alpha, dst[p3]);
    }
    while (t < h) : (t += 1) {
        const src: usize = map[2 * t];
        const d0: usize = map[2 * t + 1];
        dst[ocol + d0] = @mulAdd(Real, -vp[src], alpha, dst[ocol + d0]);
    }
}

fn scatterRank1(sh: *Shared, E: []const Idx, m: usize, v: []const Real, dscale: Real, scratch: []Real) void {
    if (m == 0) return;
    const map: [*]u32 = @ptrCast(@alignCast(scratch.ptr));
    var p0: usize = 0;
    while (p0 < m) {
        const K: usize = @intCast(sh.col2super[@intCast(E[p0])]);
        const fK: usize = @intCast(sh.firstcol[K]);
        const lK: usize = @intCast(sh.lastcol[K]);
        const wK = lK - fK + 1;
        var p1 = p0 + 1;
        while (p1 < m and E[p1] <= @as(Idx, @intCast(lK))) : (p1 += 1) {}
        const EK = sh.extrows.row(K);
        const mK = EK.len;
        const diag_base = @as(usize, @intCast(sh.diagptr[K]));
        const off_base = @as(usize, @intCast(sh.offptr[K]));
        const kp0: usize = if (p1 < m and mK > 0) lowerBound(EK, E[p1]) else mK;
        const g = p1 - p0;
        const e_first: usize = @intCast(E[p0]);
        const e_last: usize = @intCast(E[p1 - 1]);
        const diag_contig = (e_last - e_first + 1 == g);
        const has_off = p1 < m and kp0 < mK;
        var h: usize = 0;
        if (has_off and g > 1) {
            var kp = kp0;
            var ii2 = p1;
            while (ii2 < m and kp < mK) {
                const r1 = E[ii2];
                const ek = EK[kp];
                if (ek == r1) {
                    map[2 * h] = @intCast(ii2);
                    map[2 * h + 1] = @intCast(kp);
                    h += 1;
                    ii2 += 1;
                    kp += 1;
                } else if (ek < r1) {
                    kp += 1;
                } else {
                    ii2 += 1;
                }
            }
        }
        var c = p0;
        while (c < p1) : (c += 1) {
            const c2: usize = @intCast(E[c] - @as(Idx, @intCast(fK)) + 1);
            const dcol = diag_base + (c2 - 1) * wK;
            const alpha = v[c] * dscale;
            if (diag_contig) {
                const len = p1 - c;
                const dstart = dcol + @as(usize, @intCast(E[c])) - fK;
                axpySubSlice(sh.diag[dstart .. dstart + len], v[c..p1], alpha);
            } else {
                scatterDiagRank1(sh.diag, v, E, c, p1, dcol, fK, alpha);
            }
            if (has_off) {
                const ocol = off_base + (c2 - 1) * mK;
                if (g > 1) {
                    scatterMapOffRank1(sh.offdiag, v, map, ocol, h, alpha);
                } else {
                    var kp = kp0;
                    var ii2 = p1;
                    while (ii2 < m and kp < mK) {
                        const r1 = E[ii2];
                        const ek = EK[kp];
                        if (ek == r1) {
                            const idx = ocol + kp;
                            sh.offdiag[idx] = @mulAdd(Real, -v[ii2], alpha, sh.offdiag[idx]);
                            ii2 += 1;
                            kp += 1;
                        } else if (ek < r1) {
                            kp += 1;
                        } else {
                            ii2 += 1;
                        }
                    }
                }
            }
        }
        p0 = p1;
    }
}

fn scatter(sh: *Shared, E: []const Idx, m: usize, S: []const Real, scratch: []Real) void {
    if (m == 0) return;
    const map: [*]u32 = @ptrCast(@alignCast(scratch.ptr));
    var drs: [1024]u32 = undefined;
    var dre: [1024]u32 = undefined;
    var p0: usize = 0;
    while (p0 < m) {
        const K: usize = @intCast(sh.col2super[@intCast(E[p0])]);
        const fK: usize = @intCast(sh.firstcol[K]);
        const lK: usize = @intCast(sh.lastcol[K]);
        const wK = lK - fK + 1;
        var p1 = p0 + 1;
        while (p1 < m and E[p1] <= @as(Idx, @intCast(lK))) : (p1 += 1) {}
        const EK = sh.extrows.row(K);
        const mK = EK.len;
        const diag_base = @as(usize, @intCast(sh.diagptr[K]));
        const off_base = @as(usize, @intCast(sh.offptr[K]));
        const kp0: usize = if (p1 < m and mK > 0) lowerBound(EK, E[p1]) else mK;
        const g = p1 - p0;
        const e_first: usize = @intCast(E[p0]);
        const e_last: usize = @intCast(E[p1 - 1]);
        const diag_contig = (e_last - e_first + 1 == g);
        const has_off = p1 < m and kp0 < mK;

        var dnr: usize = 0;
        var duse = false;
        if (!diag_contig and g <= 1024) {
            var ii = p0;
            while (ii < p1 and dnr < 1024) {
                var jj = ii + 1;
                while (jj < p1 and E[jj] == E[jj - 1] + 1) : (jj += 1) {}
                drs[dnr] = @intCast(ii);
                dre[dnr] = @intCast(jj);
                dnr += 1;
                ii = jj;
            }
            var long_entries: usize = 0;
            var rr: usize = 0;
            while (rr < dnr) : (rr += 1) {
                const len = dre[rr] - drs[rr];
                if (len >= 4) long_entries += len;
            }
            duse = dnr > 0 and dre[dnr - 1] == p1 and long_entries * 2 >= g;
        }

        var h: usize = 0;
        if (has_off and g > 1) {
            var kp = kp0;
            var ii2 = p1;
            while (ii2 < m and kp < mK) {
                const r1 = E[ii2];
                const ek = EK[kp];
                if (ek == r1) {
                    map[2 * h] = @intCast(ii2);
                    map[2 * h + 1] = @intCast(kp);
                    h += 1;
                    ii2 += 1;
                    kp += 1;
                } else if (ek < r1) {
                    kp += 1;
                } else {
                    ii2 += 1;
                }
            }
        }

        var first_r: usize = 0;
        var c = p0;
        while (c < p1) : (c += 1) {
            const c2: usize = @intCast(E[c] - @as(Idx, @intCast(fK)) + 1);
            const dcol = diag_base + (c2 - 1) * wK;
            const s_col = S[c * m .. (c + 1) * m];
            if (diag_contig) {
                const len = p1 - c;
                const dstart = dcol + @as(usize, @intCast(E[c])) - fK;
                subSlice(sh.diag[dstart .. dstart + len], s_col[c..p1]);
            } else if (duse) {
                while (first_r < dnr and dre[first_r] <= c) first_r += 1;
                var rr = first_r;
                while (rr < dnr) : (rr += 1) {
                    const rs0: usize = drs[rr];
                    const st = if (rs0 > c) rs0 else c;
                    const en: usize = dre[rr];
                    const len = en - st;
                    const dst_start = dcol + @as(usize, @intCast(E[st])) - fK;
                    if (len >= 4) {
                        subSlice(sh.diag[dst_start .. dst_start + len], s_col[st..en]);
                    } else {
                        var tt = st;
                        while (tt < en) : (tt += 1) {
                            sh.diag[dst_start + (tt - st)] -= s_col[tt];
                        }
                    }
                }
            } else {
                scatterDiagNonContig(sh.diag, s_col, E, c, p1, dcol, fK);
            }
            if (has_off) {
                const ocol = off_base + (c2 - 1) * mK;
                if (g > 1) {
                    if (h == m - p1) {
                        scatterMapOffAll(sh.offdiag, s_col, map, ocol, h, p1);
                    } else {
                        scatterMapOff(sh.offdiag, s_col, map, ocol, h);
                    }
                } else {
                    scatterSingleOff(sh.offdiag, E, EK, s_col, ocol, p1, m, kp0, mK);
                }
            }
        }
        p0 = p1;
    }
}

/// Weighted LDLᵀ Schur complement `S = W·Aᵀ` (lower triangle only), applied
/// as blocked host `gemm` rectangles: the diagonal `nb×nb` blocks are full
/// squares while the strictly-lower column blocks are rectangles, halving the
/// work compared with a full `m×m` root update.
fn trySchurLdltBlocked(
    Wp: []const Real,
    A: []const Real,
    S: []Real,
    m: usize,
    w: usize,
) bool {
    if (m == 0 or w == 0) return true;
    const bs: usize = 32;
    var c0: usize = 0;
    while (c0 < m) {
        const nb = @min(bs, m - c0);
        if (!dense_core.tryGemmNtZero(
            Wp[c0..],
            m,
            A[c0..],
            m,
            S[c0 * m + c0 ..],
            m,
            nb,
            nb,
            w,
            1,
        )) return false;
        const r0 = c0 + nb;
        if (r0 < m) {
            if (!dense_core.tryGemmNtZero(
                Wp[r0..],
                m,
                A[c0..],
                m,
                S[c0 * m + r0 ..],
                m,
                m - r0,
                nb,
                w,
                1,
            )) return false;
        }
        c0 = r0;
    }
    return true;
}

/// Factorize one supernode: assemble A blocks, factor the diagonal block,
/// solve the off-diagonal panel and scatter the Schur complement.
fn processPanel(
    comptime style: Style,
    comptime kernel: Kernel,
    sh: *Shared,
    j: usize,
    S: []Real,
    pac: []Real,
    Q: []Real,
) PanelError!void {
    const f: usize = @intCast(sh.firstcol[j]);
    const l: usize = @intCast(sh.lastcol[j]);
    const w = l - f + 1;
    const E = sh.extrows.row(j);
    const m = E.len;
    const use_native = sh.blas_threads > 1;

    const Dd = sh.diag[@intCast(sh.diagptr[j])..@intCast(sh.diagptr[j + 1])];
    const Doff = sh.offdiag[@intCast(sh.offptr[j])..@intCast(sh.offptr[j + 1])];

    var assembled_from_plan = false;
    if (sh.plan) |plan| {
        if (j <= plan.ns and plan.asm_diag_ptr.len == plan.ns + 2 and
            plan.asm_off_ptr.len == plan.ns + 2)
        {
            const nz = sh.mat.nzval;
            var k: usize = plan.asm_diag_ptr[j];
            const kend: usize = plan.asm_diag_ptr[j + 1];
            while (k < kend) : (k += 1) {
                Dd[plan.asm_diag_dst[k]] += nz[plan.asm_diag_src[k]];
            }
            k = plan.asm_off_ptr[j];
            const kend_off: usize = plan.asm_off_ptr[j + 1];
            while (k < kend_off) : (k += 1) {
                Doff[plan.asm_off_dst[k]] += nz[plan.asm_off_src[k]];
            }
            assembled_from_plan = true;
        }
    }
    if (!assembled_from_plan) {
        diagLowerAdd(Dd, w, sh.mat, f, l);
        offdiagBlockAdd(Doff, m, w, sh.mat, E, f, l);
    }

    switch (style) {
        .chol => {
            // Diagonal factor + off-diagonal solve through the packed BLAS-3
            // front when the panel is wide enough; the scalar/SIMD kernels
            // remain the fallback (small panels, `check = false`, non-PD).
            var factored = false;
            if (sh.front != null and sh.check and blasFactorGate(w) and pac.len >= w * w) {
                var pivot_local: usize = 0;
                var inplace_fail = false;
                var fok = false;
                if (!use_native and dense_core.tryPotrfLower(Dd, w, w, &pivot_local)) {
                    if (pivot_local != 0) {
                        inplace_fail = true;
                    } else {
                        fok = true;
                    }
                } else {
                    const fc = sh.front.?;
                    fc.lock.lockUncancelable(frontIo());
                    if (Front.potrfC(fc.ws, pac, Dd, w, w, sh.blas_threads, sh.blas_min_panel, &pivot_local)) |_| {
                        if (pivot_local == 0) fok = true else inplace_fail = true;
                    } else |err| {
                        if (err == error.NotPositiveDefinite and pivot_local != 0) inplace_fail = true;
                    }
                    fc.lock.unlock(frontIo());
                }
                if (inplace_fail) {
                    _ = sh.err_pivot.fetchMin(@intCast(f + pivot_local - 1), .monotonic);
                    return error.NotPositiveDefinite;
                }
                if (fok) {
                    factored = true;
                    if (m > 0) {
                        var sok = false;
                        if (blasSolveGate(m, w)) {
                            if (!use_native and dense_core.tryTrsmCol(false, true, true, false, m, w, 1.0, Dd, w, Doff, m)) {
                                sok = true;
                            } else if (solveOffdiagMt(.chol, kernel, sh, Dd, Doff, m, w)) {
                                sok = true;
                            } else if (pac.len >= w * w) {
                                const fc = sh.front.?;
                                fc.lock.lockUncancelable(frontIo());
                                if (Front.solveLowerC(fc.ws, pac, Dd, w, Doff, m, m, w, sh.blas_threads, sh.blas_min_panel)) |_| {
                                    sok = true;
                                } else |_| {}
                                fc.lock.unlock(frontIo());
                            }
                        }
                        if (!sok) offdiagSolve(kernel, Doff, m, w, Dd);
                    }
                }
            }
            if (!factored) {
                try cholLower(kernel, Dd, w, f, sh.check, sh.err_pivot);
                if (m > 0) {
                    // Host `trsm` only when the solve clears the work gate;
                    // tiny/narrow panels keep the SIMD scalar kernel.
                    var solved = false;
                    if (blasSolveGate(m, w)) {
                        if (!use_native and dense_core.tryTrsmCol(false, true, true, false, m, w, 1.0, Dd, w, Doff, m)) {
                            solved = true;
                        } else if (solveOffdiagMt(.chol, kernel, sh, Dd, Doff, m, w)) {
                            solved = true;
                        } else if (sh.front != null and pac.len >= w * w) {
                            const fc = sh.front.?;
                            fc.lock.lockUncancelable(frontIo());
                            if (Front.solveLowerC(fc.ws, pac, Dd, w, Doff, m, m, w, sh.blas_threads, sh.blas_min_panel)) |_| {
                                solved = true;
                            } else |_| {}
                            fc.lock.unlock(frontIo());
                        }
                    }
                    if (!solved) offdiagSolve(kernel, Doff, m, w, Dd);
                }
            }
            if (m > 0) {
                const Sv = S[0 .. m * m];
                if (w <= sh.micro_max) {
                    fusedSchurMt(.chol, kernel, sh, j, E, m, Doff, w, null, pac, sh.blas_threads);
                } else if (w == 1) {
                    scatterRank1(sh, E, m, Doff, 1.0, pac);
                } else if (w >= 2 and w <= sh.fused_max) {
                    scatterFusedSmall(.chol, kernel, sh, E, m, Doff, w, null, pac);
                } else {
                    var schur_done = false;
                    const schur_work: u64 = @as(u64, m) * @as(u64, m) * @as(u64, w) / 2;
                    if (sh.front != null and blasSchurGate(m, w) and pac.len >= m * w and
                        schur_work > schur_direct_threshold)
                    {
                        const fc = sh.front.?;
                        fc.lock.lockUncancelable(frontIo());
                        if (Front.rankKZero(fc.ws, pac, Sv, m, 0, m, Doff, m, 0, w, 1, sh.blas_threads, sh.blas_min_panel)) |_| {
                            schur_done = true;
                        } else |_| {}
                        fc.lock.unlock(frontIo());
                    }
                    if (!schur_done) {
                        schurCholDirect(kernel, Sv, m, Doff, w);
                    }
                    scatter(sh, E, m, Sv, pac);
                }
            }
        },
        .ldlt => {
            var blocked_ldlt = false;
            if (w > 32 and pac.len >= w * w) {
                // Try the host LAPACK Cholesky path first: for a positive
                // definite diagonal block, `L_chol = L_unit·√D` converts to
                // the LDLᵀ representation in one lower-triangle scaling pass.
                // Indefinite blocks restore the copy and fall back to the
                // general unpivoted LDLᵀ kernels.
                @memcpy(pac[0 .. w * w], Dd);
                var piv_local: usize = 0;
                var spd_done = false;
                if (dense_core.lowerDiagPositive(Dd, w)) {
                    if (!use_native and dense_core.tryPotrfLower(Dd, w, w, &piv_local)) {
                        if (piv_local == 0) {
                            dense_core.potrfToLdltLower(Dd, w);
                            spd_done = true;
                        }
                    } else if (sh.front != null and Q.len >= w * w) {
                        const fc = sh.front.?;
                        fc.lock.lockUncancelable(frontIo());
                        if (Front.potrfC(fc.ws, Q, Dd, w, w, sh.blas_threads, sh.blas_min_panel, &piv_local)) |_| {
                            if (piv_local == 0) {
                                dense_core.potrfToLdltLower(Dd, w);
                                spd_done = true;
                            }
                        } else |_| {}
                        fc.lock.unlock(frontIo());
                    }
                }
                if (spd_done) {
                    blocked_ldlt = true;
                } else {
                    @memcpy(Dd[0 .. w * w], pac[0 .. w * w]);
                    if (sh.front != null and dense_core.hostGemmAvailable() and
                        pac.len >= @max(@as(usize, 32 * 32), (w - 32) * 32))
                    {
                        const fc = sh.front.?;
                        fc.lock.lockUncancelable(frontIo());
                        const res = Front.ldlBlocked(fc.ws, pac, Dd, w, &piv_local);
                        fc.lock.unlock(frontIo());
                        if (res) |_| {
                            blocked_ldlt = true;
                        } else |err| {
                            if (err == error.SingularPivot and piv_local != 0) {
                                _ = sh.err_pivot.fetchMin(@intCast(f + piv_local - 1), .monotonic);
                            }
                            return err;
                        }
                    }
                }
            }
            if (!blocked_ldlt) try ldlLower(kernel, Dd, w, f, sh.err_pivot);
            if (m > 0) {
                // Unit-lower solve through the packed BLAS-3 trsm, then the
                // `diag(1/D)` column scaling: `Doff <- (Doff L⁻ᵀ) D⁻¹`.
                var solved = false;
                var scaled_via_mt = false;
                if (blasSolveGate(m, w)) {
                    if (!use_native and dense_core.tryTrsmCol(false, true, true, true, m, w, 1.0, Dd, w, Doff, m)) {
                        solved = true;
                    } else if (solveOffdiagMt(.ldlt, kernel, sh, Dd, Doff, m, w)) {
                        solved = true;
                        scaled_via_mt = true;
                    } else if (sh.front != null and pac.len >= w * w) {
                        const fc = sh.front.?;
                        fc.lock.lockUncancelable(frontIo());
                        if (Front.solveLowerUnitC(fc.ws, pac, Dd, w, Doff, m, m, w, sh.blas_threads, sh.blas_min_panel)) |_| {
                            solved = true;
                        } else |_| {}
                        fc.lock.unlock(frontIo());
                    }
                    if (solved and !scaled_via_mt) {
                        var jj: usize = 1;
                        while (jj <= w) : (jj += 1) scaleInPlace(kernel, col(Doff, m, jj), 1.0 / at(Dd, w, jj, jj));
                    }
                }
                if (!solved) offdiagSolveLdl(kernel, Doff, m, w, Dd);
                const Sv = S[0 .. m * m];
                var all_pos = true;
                {
                    var kk: usize = 0;
                    while (kk < w) : (kk += 1) {
                        if (at(Dd, w, kk + 1, kk + 1) <= 0.0) {
                            all_pos = false;
                            break;
                        }
                    }
                }
                if (w <= sh.micro_max) {
                    if (all_pos and S.len >= m * w) {
                        // With D > 0, fold sqrt(D) into the off-diagonal
                        // columns and run the cheaper symmetric Cholesky
                        // Schur kernel: `(L·√D)(L·√D)ᵀ = L·D·Lᵀ`.
                        const B = S[0 .. m * w];
                        var kk: usize = 0;
                        while (kk < w) : (kk += 1) {
                            const dk = at(Dd, w, kk + 1, kk + 1);
                            scaleCopy(kernel, B[kk * m .. (kk + 1) * m], colConst(Doff, m, kk + 1), @sqrt(dk));
                        }
                        fusedSchurMt(.chol, kernel, sh, j, E, m, B, w, null, pac, sh.blas_threads);
                    } else {
                        fusedSchurMt(.ldlt, kernel, sh, j, E, m, Doff, w, Dd, pac, sh.blas_threads);
                    }
                    return;
                }
                if (w == 1) {
                    scatterRank1(sh, E, m, Doff, at(Dd, 1, 1, 1), pac);
                    return;
                }
                if (w >= 2 and w <= sh.fused_max) {
                    scatterFusedSmall(.ldlt, kernel, sh, E, m, Doff, w, Dd, pac);
                    return;
                }
                var schur_done = false;
                if (m > dense_core.BLAS_MIN and pac.len >= m * w) {
                    if (all_pos) {
                        var kk: usize = 0;
                        while (kk < w) : (kk += 1) {
                            const dk = at(Dd, w, kk + 1, kk + 1);
                            scaleCopy(kernel, pac[kk * m .. (kk + 1) * m], colConst(Doff, m, kk + 1), @sqrt(dk));
                        }
                        if (sh.front != null and Q.len >= m * w) {
                            const fc = sh.front.?;
                            fc.lock.lockUncancelable(frontIo());
                            if (Front.rankKZero(fc.ws, Q, Sv, m, 0, m, pac, m, 0, w, 1, sh.blas_threads, sh.blas_min_panel)) |_| {
                                schur_done = true;
                            } else |_| {}
                            fc.lock.unlock(frontIo());
                        } else if (dense_core.trySyrkLowerZero(m, w, 1, pac[0 .. m * w], m, Sv, m)) {
                            schur_done = true;
                        }
                    }
                    if (!schur_done) {
                        // Weighted Schur complement: `Sv = (Doff·D) · Doffᵀ` via
                        // host `gemm` (β=0), matching Julia's `rankk_d_update!`.
                        var kk: usize = 0;
                        while (kk < w) : (kk += 1) {
                            const dk = at(Dd, w, kk + 1, kk + 1);
                            scaleCopy(kernel, pac[kk * m .. (kk + 1) * m], colConst(Doff, m, kk + 1), dk);
                        }
                        if (sh.front != null and Q.len >= m * w) {
                            const fc = sh.front.?;
                            fc.lock.lockUncancelable(frontIo());
                            // `gemmNt` accumulates `Sv += alpha·pac·Doffᵀ`
                            // (beta = 1) into reused scratch: clear it and
                            // use alpha = +1 so `scatter` subtracts L·D·Lᵀ.
                            @memset(Sv, 0);
                            if (Front.gemmNt(fc.ws, Q, Sv, m, 0, m, 0, m, pac, m, 0, Doff, m, 0, w, 1, sh.blas_threads, sh.blas_min_panel)) |_| {
                                schur_done = true;
                            } else |_| {}
                            fc.lock.unlock(frontIo());
                        } else {
                            schur_done = trySchurLdltBlocked(
                                pac[0 .. m * w],
                                Doff,
                                Sv,
                                m,
                                w,
                            );
                        }
                    }
                }
                if (!schur_done) {
                    @memset(Sv, 0);
                    schurLdlt(kernel, Sv, m, Doff, w, Dd);
                }
                scatter(sh, E, m, Sv, pac);
            }
        },
    }
}

fn encodePanelError(err: PanelError) u32 {
    return switch (err) {
        error.NotPositiveDefinite => 1,
        error.SingularPivot => 2,
        error.OutOfMemory => 3,
        error.InvalidArgument => 4,
        error.DimensionMismatch => 5,
    };
}

fn decodePanelError(code: u32) PanelError {
    return switch (code) {
        1 => error.NotPositiveDefinite,
        2 => error.SingularPivot,
        3 => error.OutOfMemory,
        4 => error.InvalidArgument,
        5 => error.DimensionMismatch,
        else => unreachable,
    };
}

/// Convenience: fast right-looking symbolic setup (supernode amalgamation
/// honoring `params.supernode_min`) + numeric factorization.
pub fn factorizeEx(
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    params: symbolic.SupernodeParams,
    opts: Options,
) !Factor {
    var fl = try supernodal.childrenSetupFast(allocator, mat, params);
    defer fl.deinit(allocator);
    return factorize(allocator, mat, &fl.sn, &fl.setup, opts);
}

/// Factor `mat` (already permuted to the ordering in `opts.p`) with the
/// amalgamated supernode partition `sn` and its contributing setup.
pub fn factorize(
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    sn: *const symbolic.Supernodes,
    setup: *const supernodal.ContributingSetup,
    opts: Options,
) !Factor {
    return switch (opts.style) {
        .chol => switch (opts.kernel) {
            .scalar => factorizeCore(.chol, .scalar, allocator, mat, sn, setup, opts),
            .simd => factorizeCore(.chol, .simd, allocator, mat, sn, setup, opts),
        },
        .ldlt => switch (opts.kernel) {
            .scalar => factorizeCore(.ldlt, .scalar, allocator, mat, sn, setup, opts),
            .simd => factorizeCore(.ldlt, .simd, allocator, mat, sn, setup, opts),
        },
    };
}

fn factorizeCore(
    comptime style: Style,
    comptime kernel: Kernel,
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    sn: *const symbolic.Supernodes,
    setup: *const supernodal.ContributingSetup,
    opts: Options,
) !Factor {
    const n = try toUsize(sn.n);
    const ns = sn.ns;
    if (mat.n != sn.n) return error.BadFactor;
    if (sn.col2super.len != n + 1) return error.BadSetup;
    if (ns == 0) return error.BadSetup;
    if (setup.firstcol.len != ns + 1 or setup.lastcol.len != ns + 1) return error.BadSetup;
    if (setup.extrows.rowCount() != ns) return error.BadSetup;
    if (setup.levels.rowCount() == 0) return error.BadSetup;

    var f = try buildFactor(allocator, sn, setup, opts);
    errdefer f.deinit(allocator);
    try run(style, kernel, allocator, mat, sn, opts, &f);
    return f;
}

/// Allocate the factor buffers (all fields copied/zeroed). On error every
/// partially allocated field is freed by this function's own `errdefer`s.
fn buildFactor(
    allocator: std.mem.Allocator,
    sn: *const symbolic.Supernodes,
    setup: *const supernodal.ContributingSetup,
    opts: Options,
) !Factor {
    const n = try toUsize(sn.n);
    const ns = sn.ns;

    const data_len = setup.extrows.data.len;
    const ptr_len = setup.extrows.ptr.len;
    const total_idx: usize = 2 * (ns + 1) + data_len + ptr_len +
        2 * (ns + 2) + 2 * (n + 1);
    const meta_words: usize = @max(
        @as(usize, 1),
        (total_idx * @sizeOf(Idx) + @sizeOf(u64) - 1) / @sizeOf(u64),
    );
    const use_pool = isCAllocator(allocator);
    const meta = try g_meta_pool.acquire(allocator, meta_words, use_pool);
    errdefer g_meta_pool.release(allocator, meta, use_pool);
    const ibase: [*]Idx = @ptrCast(@alignCast(meta.ptr));
    var off: usize = 0;
    const firstcol = ibase[off .. off + ns + 1];
    off += ns + 1;
    const lastcol = ibase[off .. off + ns + 1];
    off += ns + 1;
    const ext_data = ibase[off .. off + data_len];
    off += data_len;
    const ext_ptr = ibase[off .. off + ptr_len];
    off += ptr_len;
    const diagptr = ibase[off .. off + ns + 2];
    off += ns + 2;
    const offptr = ibase[off .. off + ns + 2];
    off += ns + 2;
    const p = ibase[off .. off + n + 1];
    off += n + 1;
    const ip = ibase[off .. off + n + 1];
    off += n + 1;

    @memcpy(firstcol, setup.firstcol[0 .. ns + 1]);
    @memcpy(lastcol, setup.lastcol[0 .. ns + 1]);
    firstcol[0] = 0;
    lastcol[0] = 0;
    if (firstcol[1] != 1 or @as(usize, @intCast(lastcol[ns])) != n) return error.BadSetup;

    @memcpy(ext_data, setup.extrows.data);
    @memcpy(ext_ptr, setup.extrows.ptr);
    const extrows = supernodal.Packed{ .data = ext_data, .ptr = ext_ptr };

    diagptr[0] = 0;
    offptr[0] = 0;
    diagptr[1] = 1;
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
    const vals = try acquireVals(allocator, ndiag + noffdiag, use_pool);
    errdefer if (use_pool) releasePooledVals(vals) else allocator.free(vals);
    @memset(vals[0 .. ndiag + noffdiag], 0);
    const diag = vals[0..ndiag];
    const offdiag = vals[ndiag .. ndiag + noffdiag];

    p[0] = 0;
    if (opts.p) |src| {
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

    return .{
        .n = sn.n,
        .ns = ns,
        .style = opts.style,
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

fn run(
    comptime style: Style,
    comptime kernel: Kernel,
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    sn: *const symbolic.Supernodes,
    opts: Options,
    f: *Factor,
) !void {
    const ns = f.ns;

    var maxm: usize = 0;
    var wmax: usize = 0;
    var j: usize = 1;
    while (j <= ns) : (j += 1) {
        maxm = @max(maxm, f.extrows.row(j).len);
        wmax = @max(wmax, @as(usize, @intCast(f.lastcol[j] - f.firstcol[j] + 1)));
    }
    const maxm2 = @max(@as(usize, 1), maxm * maxm);
    const side = @max(maxm, wmax);
    const pack_len = @max(@as(usize, 1), side * side);
    var total_work: u128 = 0;
    {
        var sj: usize = 1;
        while (sj <= ns) : (sj += 1) {
            const ww: u128 = @intCast(f.lastcol[sj] - f.firstcol[sj] + 1);
            const mm: u128 = @intCast(f.extrows.row(sj).len);
            total_work += ww * ww * ww / 6 + mm * ww * ww / 2 + mm * mm * ww / 2 + mm * mm / 2;
        }
    }
    var nthreads = if (opts.threads > 1) @min(opts.threads, ns) else 1;
    if (nthreads > 1 and total_work < 25_000_000) nthreads = 1;

    var front_lease = chol_supernodal.acquireFrontWorkspace(if (nthreads > 1) nthreads else 1);
    defer if (front_lease) |*lease| lease.release();
    var front_lock: std.Io.Mutex = .init;
    var front_ctx: ?FrontCtx = null;
    if (front_lease) |*lease| front_ctx = .{ .ws = lease.ws, .lock = &front_lock };

    var sh_err_code = @import("atomic.zig").Value(u32).init(0);
    var sh_err_pivot = @import("atomic.zig").Value(u64).init(std.math.maxInt(u64));
    const sh_base = Shared{
        .mat = mat,
        .firstcol = f.firstcol,
        .lastcol = f.lastcol,
        .col2super = sn.col2super,
        .extrows = &f.extrows,
        .diagptr = f.diagptr,
        .offptr = f.offptr,
        .diag = f.diag,
        .offdiag = f.offdiag,
        .check = opts.check,
        .err_code = &sh_err_code,
        .err_pivot = &sh_err_pivot,
        .front = front_ctx,
        .blas_threads = if (nthreads > 1) nthreads else 1,
        .blas_min_panel = 1 << 17,
        .plan = opts.plan,
    };
    const use_pool = isCAllocator(allocator);
    const spool_opt: ?*spin_pool.Pool = if (nthreads > 1)
        spin_pool.begin(nthreads)
    else
        null;
    defer spin_pool.end(spool_opt);

    if (nthreads > 1 and ns >= 2) {
        const bounds = try buildBatches(allocator, &sh_base, ns);
        defer allocator.free(bounds);
        const nb = bounds.len - 1;
        const gate: u128 = opts.min_wave_elems;
        var any_parallel = false;
        var bi: usize = 0;
        while (bi < nb) : (bi += 1) {
            const start = bounds[bi];
            const end = bounds[bi + 1];
            if (end - start >= 2 and batchWork(&sh_base, start, end) >= gate) {
                any_parallel = true;
                break;
            }
        }
        if (any_parallel) {
            const worker_locks = try allocator.alloc(std.Io.Mutex, nthreads);
            defer allocator.free(worker_locks);
            for (worker_locks) |*m| m.* = .init;
            const worker_fronts = try allocator.alloc(FrontCtx, nthreads);
            defer allocator.free(worker_fronts);
            const worker_leases = try allocator.alloc(?chol_supernodal.FrontWorkspaceLease, nthreads);
            defer allocator.free(worker_leases);
            for (worker_leases) |*l| l.* = null;
            defer {
                for (worker_leases) |*l| {
                    if (l.*) |*lease| lease.release();
                }
            }
            const worker_shs = try allocator.alloc(Shared, nthreads);
            defer allocator.free(worker_shs);
            for (0..nthreads) |wi| {
                worker_leases[wi] = chol_supernodal.acquireFrontWorkspace(1);
                if (worker_leases[wi]) |*lease| {
                    worker_fronts[wi] = .{ .ws = lease.ws, .lock = &worker_locks[wi] };
                }
                worker_shs[wi] = sh_base;
                worker_shs[wi].front = if (worker_leases[wi] != null) worker_fronts[wi] else null;
                worker_shs[wi].blas_threads = 1;
            }
            const scratch = try g_scratch_pool.acquire(
                allocator,
                nthreads * maxm2 + 2 * nthreads * pack_len,
                use_pool,
            );
            defer g_scratch_pool.release(allocator, scratch, use_pool);
            const S_all = scratch[0 .. nthreads * maxm2];
            const P_all = scratch[nthreads * maxm2 .. nthreads * maxm2 + nthreads * pack_len];
            const Q_all = scratch[nthreads * maxm2 + nthreads * pack_len .. nthreads * maxm2 + 2 * nthreads * pack_len];
            var cursor = @import("atomic.zig").Value(usize).init(0);
            const W = BatchWorker(style, kernel);
            var sh_main = sh_base;

            bi = 0;
            while (bi < nb) : (bi += 1) {
                const start = bounds[bi];
                const end = bounds[bi + 1];
                const len = end - start;
                if (len < 2 or batchWork(&sh_base, start, end) < gate) {
                    var jj = start;
                    while (jj < end) : (jj += 1) {
                        processPanel(style, kernel, &sh_main, jj, S_all[0..maxm2], P_all[0..pack_len], Q_all[0..pack_len]) catch |err| {
                            if (opts.pivot_k) |pk| {
                                const ep = sh_err_pivot.load(.monotonic);
                                pk.* = if (ep == std.math.maxInt(u64)) 0 else ep;
                            }
                            return err;
                        };
                        if (opts.stats) |st| st.panels += 1;
                    }
                    if (opts.stats) |st| {
                        st.levels += 1;
                        st.gated_levels += 1;
                    }
                    continue;
                }
                sh_err_code.store(0, .release);
                sh_err_pivot.store(std.math.maxInt(u64), .release);
                cursor.store(0, .release);
                var job = W.Job{
                    .shs = worker_shs,
                    .S_all = S_all,
                    .P_all = P_all,
                    .Q_all = Q_all,
                    .maxm2 = maxm2,
                    .pack_len = pack_len,
                    .start = start,
                    .end = end,
                    .cursor = &cursor,
                };
                if (spin_pool.current()) |pool| {
                    pool.run(.{ .ctx = @ptrCast(&job), .runFn = W.run });
                } else {
                    thread_pool.get(nthreads).run(.{ .ctx = @ptrCast(&job), .runFn = W.run });
                }
                const code = sh_err_code.load(.acquire);
                if (code != 0) {
                    if (opts.pivot_k) |pk| {
                        const ep = sh_err_pivot.load(.monotonic);
                        pk.* = if (ep == std.math.maxInt(u64)) 0 else ep;
                    }
                    return decodePanelError(code);
                }
                if (opts.stats) |st| {
                    st.panels += len;
                    st.levels += 1;
                    st.parallel_levels += 1;
                }
            }
            return;
        }
    }

    var sh = sh_base;

    const scratch = try g_scratch_pool.acquire(allocator, maxm2 + 2 * pack_len, use_pool);
    defer g_scratch_pool.release(allocator, scratch, use_pool);
    const S = scratch[0..maxm2];
    const P = scratch[maxm2 .. maxm2 + pack_len];
    const Q = scratch[maxm2 + pack_len .. maxm2 + 2 * pack_len];

    // Scatter targets always have a strictly larger supernode index, so
    // increasing supernode order is a valid topological order and keeps the
    // current subtree's ancestor blocks cache-hot (matching the etree's
    // depth-first postorder).
    j = 1;
    while (j <= ns) : (j += 1) {
        processPanel(style, kernel, &sh, j, S, P, Q) catch |err| {
            if (opts.pivot_k) |pk| {
                const ep = sh.err_pivot.load(.monotonic);
                pk.* = if (ep == std.math.maxInt(u64)) 0 else ep;
            }
            return err;
        };
        if (opts.stats) |st| st.panels += 1;
    }
    if (opts.stats) |st| st.levels += 1;
}

pub fn residual(
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    f: *const Factor,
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

    // wv = Lᵀ x (diagonal blocks then off-diagonal blocks; LDLᵀ uses a unit
    // block diagonal here and applies D afterwards).
    var j: usize = 1;
    while (j <= f.ns) : (j += 1) {
        const w = f.width(j);
        const fcol: usize = @intCast(f.firstcol[j]);
        const Dd = f.dBlock(j);
        var k: usize = 1;
        while (k <= w) : (k += 1) {
            var s: Real = 0;
            var i = k;
            while (i <= w) : (i += 1) {
                const lval = if (f.style == .ldlt and i == k) 1.0 else at(Dd, w, i, k);
                s += lval * x[fcol + i - 2];
            }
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
        var r: usize = 1;
        while (r <= w) : (r += 1) {
            // Row r of the diagonal block dotted with wv.
            var s: Real = 0;
            var cc: usize = 1;
            while (cc <= r) : (cc += 1) {
                const lval = if (f.style == .ldlt and cc == r) 1.0 else at(Dd, w, r, cc);
                s += lval * wv[fcol + cc - 2];
            }
            ax[fcol + r - 2] -= s;
        }
        const E = f.extrows.row(j);
        const m = E.len;
        const Doff = f.oBlock(j);
        var k: usize = 1;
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
pub fn diagonalEntries(f: *const Factor, out: []Real) void {
    var j: usize = 1;
    while (j <= f.ns) : (j += 1) {
        const w = f.width(j);
        const fcol: usize = @intCast(f.firstcol[j]);
        const Dd = f.dBlock(j);
        var k: usize = 1;
        while (k <= w) : (k += 1) out[fcol + k - 2] = at(Dd, w, k, k);
    }
}

// ---------------------------------------------------------------------------
// Dependency-batch scheduler (right-looking panels)
// ---------------------------------------------------------------------------

/// Estimated multiply-adds of one right-looking panel (gate proxy).
fn panelWork(sh: *const Shared, j: usize) u128 {
    const w: u128 = @intCast(sh.lastcol[j] - sh.firstcol[j] + 1);
    const m: u128 = @intCast(sh.extrows.row(j).len);
    return w * w * w / 6 + m * w * w / 2 + m * m * w / 2 + m * m / 2;
}

fn batchWork(sh: *const Shared, start: usize, end: usize) u128 {
    var total: u128 = 0;
    var j = start;
    while (j < end) : (j += 1) total += panelWork(sh, j);
    return total;
}

/// Consecutive supernode batches that preserve the exact serial index-order
/// arithmetic while exposing independent panels: two panels may share a batch
/// only when their scatter target supernode sets are disjoint and no earlier
/// panel in the batch scatters into a later panel's own block. Batches are
/// contiguous increasing-index ranges, so any shared target is still updated
/// in the serial order (lower batch, then higher batch); arithmetic is
/// therefore bitwise identical to the serial loop.
fn buildBatches(allocator: std.mem.Allocator, sh: *const Shared, ns: usize) ![]usize {
    var bounds: std.ArrayListUnmanaged(usize) = .empty;
    errdefer bounds.deinit(allocator);
    try bounds.append(allocator, 1);
    const stamp = try allocator.alloc(u32, ns + 1);
    defer allocator.free(stamp);
    @memset(stamp, 0);
    var batch_id: u32 = 0;
    var j: usize = 1;
    while (j <= ns) {
        batch_id +%= 1;
        if (batch_id == 0) {
            @memset(stamp, 0);
            batch_id = 1;
        }
        const Ej = sh.extrows.row(j);
        for (Ej) |r| {
            const K: usize = @intCast(sh.col2super[@intCast(r)]);
            stamp[K] = batch_id;
        }
        j += 1;
        while (j <= ns) {
            if (stamp[j] == batch_id) break;
            const Ek = sh.extrows.row(j);
            var conflict = false;
            for (Ek) |r| {
                const K: usize = @intCast(sh.col2super[@intCast(r)]);
                if (stamp[K] == batch_id) {
                    conflict = true;
                    break;
                }
            }
            if (conflict) break;
            for (Ek) |r| {
                const K: usize = @intCast(sh.col2super[@intCast(r)]);
                stamp[K] = batch_id;
            }
            j += 1;
        }
        try bounds.append(allocator, j);
    }
    return bounds.toOwnedSlice(allocator);
}

fn BatchWorker(comptime style: Style, comptime kernel: Kernel) type {
    return struct {
        const Job = struct {
            shs: []Shared,
            S_all: []Real,
            P_all: []Real,
            Q_all: []Real,
            maxm2: usize,
            pack_len: usize,
            start: usize,
            end: usize,
            cursor: *@import("atomic.zig").Value(usize),
        };

        fn run(raw: *const anyopaque, worker: usize, nworkers: usize) void {
            _ = nworkers;
            const job: *Job = @ptrCast(@alignCast(@constCast(raw)));
            const sh = &job.shs[worker];
            const S = job.S_all[worker * job.maxm2 .. (worker + 1) * job.maxm2];
            const P = job.P_all[worker * job.pack_len .. (worker + 1) * job.pack_len];
            const Q = job.Q_all[worker * job.pack_len .. (worker + 1) * job.pack_len];
            while (sh.err_code.load(.acquire) == 0) {
                const idx = job.cursor.fetchAdd(1, .monotonic);
                if (idx >= job.end - job.start) return;
                const j = job.start + idx;
                processPanel(style, kernel, sh, j, S, P, Q) catch |err| {
                    sh.err_code.store(encodePanelError(err), .release);
                    return;
                };
            }
        }
    };
}

// ---------------------------------------------------------------------------
// Triangular solves (shared packed kernel; `Direct/common/solve.jl`)
// ---------------------------------------------------------------------------

/// The packed view of a right-looking factor.
pub fn packedView(f: *const Factor) chol_supernodal.PackedView {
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

/// In-place single-RHS solve `x = A \ b`; `work` is caller scratch of length
/// `n`, `b`/`x` may alias.
pub fn solveInto(f: *const Factor, b: []const Real, x: []Real, work: []Real) !void {
    return chol_supernodal.solvePackedInto(packedView(f), b, x, work);
}

/// In-place multi-RHS solve for a column-major `n × ncols` batch.
pub fn solveManyInto(
    f: *const Factor,
    b: []const Real,
    ncols: usize,
    x: []Real,
    work: []Real,
) !void {
    return chol_supernodal.solvePackedManyInto(packedView(f), b, ncols, x, work);
}

/// Allocating single-RHS solve; the caller owns the result.
pub fn solve(f: *const Factor, allocator: std.mem.Allocator, b: []const Real) ![]Real {
    return chol_supernodal.solvePacked(packedView(f), allocator, b);
}

/// Allocating multi-RHS solve; the caller owns the `n × ncols` result.
pub fn solveMany(
    f: *const Factor,
    allocator: std.mem.Allocator,
    b: []const Real,
    ncols: usize,
) ![]Real {
    return chol_supernodal.solvePackedMany(packedView(f), allocator, b, ncols);
}

// ---------------------------------------------------------------------------
// Block dump (same convention as the left-looking supernodal module)
// ---------------------------------------------------------------------------

fn writeShifted(io: std.Io, allocator: std.mem.Allocator, dir: std.Io.Dir, path: []const u8, src: []const Idx) !void {
    const tmp = try allocator.alloc(Idx, src.len);
    defer allocator.free(tmp);
    for (src, 0..) |v, i| tmp[i] = v - 1;
    try io_helpers.writeInts(Idx, io, dir, path, tmp);
}

/// Write the packed supernodal blocks to `<prefix>.<field>` (same convention as
/// the left-looking supernodal module; all index values 0-based and
/// `diag`/`offdiag`/`d` are raw real arrays; suffixes are the configured
/// index/real width suffixes, so the default build keeps `.u64`/`.f64`):
/// `diag.<rsuf>`, `offdiag.<rsuf>`, `diagptr.<isuf>`, `offptr.<isuf>`,
/// `firstcol.<isuf>`, `lastcol.<isuf>`, `extrows.ptr.<isuf>`,
/// `extrows.data.<isuf>`, `perm.<isuf>`, plus `d.<rsuf>` for LDLᵀ.
pub fn dumpFactor(
    f: *const Factor,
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

fn denseFromAny(allocator: std.mem.Allocator, n: usize, f: *const chol.AnyFactor) ![]Real {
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

/// Dense n×n lower `L` (and `D` for LDLᵀ) reconstructed from the packed blocks.
fn denseFromFactor(allocator: std.mem.Allocator, f: *const Factor) ![]Real {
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
                const lval = if (f.style == .ldlt and i == k) 1.0 else at(Dd, w, i, k);
                L[(fcol + k - 2) * n + (fcol + i - 2)] = lval;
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

/// Strict lower-triangle max relative difference between two dense n×n L's.
fn lowerMaxRelDiff(a: []const Real, b: []const Real, n: usize) Real {
    var maxa: Real = 0;
    var maxd: Real = 0;
    var c: usize = 0;
    while (c < n) : (c += 1) {
        var r = c;
        while (r < n) : (r += 1) {
            const x = a[c * n + r];
            const y = b[c * n + r];
            maxa = @max(maxa, @abs(y));
            maxd = @max(maxd, @abs(x - y));
        }
    }
    return if (maxa == 0) 0 else maxd / maxa;
}

fn expectFactorInvariants(f: *const Factor) !void {
    const n: usize = @intCast(f.n);
    try testing.expectEqual(@as(Idx, 1), f.firstcol[1]);
    try testing.expectEqual(@as(Idx, @intCast(n)), f.lastcol[f.ns]);
    try testing.expectEqual(@as(Idx, 0), f.diagptr[0]);
    try testing.expectEqual(@as(Idx, 1), f.diagptr[1]);
    try testing.expectEqual(@as(Idx, 0), f.offptr[0]);
    try testing.expectEqual(@as(Idx, 1), f.offptr[1]);
    var j: usize = 1;
    while (j <= f.ns) : (j += 1) {
        if (j < f.ns) try testing.expectEqual(f.lastcol[j] + 1, f.firstcol[j + 1]);
        const w = f.width(j);
        try testing.expect(f.lastcol[j] == f.firstcol[j] + @as(Idx, @intCast(w - 1)));
        try testing.expectEqual(w * w, f.dBlock(j).len);
        const m = f.extrows.row(j).len;
        try testing.expectEqual(m * w, f.oBlock(j).len);
        const E = f.extrows.row(j);
        var t: usize = 0;
        while (t < m) : (t += 1) {
            try testing.expect(E[t] > f.lastcol[j]);
            try testing.expect(E[t] <= n);
            if (t > 0) try testing.expect(E[t] > E[t - 1]);
        }
        // Finite values everywhere.
        for (f.dBlock(j)) |v| try testing.expect(std.math.isFinite(v));
        for (f.oBlock(j)) |v| try testing.expect(std.math.isFinite(v));
    }
    // p/ip are inverse permutations.
    var t: usize = 1;
    while (t <= n) : (t += 1) {
        try testing.expect(f.p[t] >= 1 and f.p[t] <= n);
        try testing.expectEqual(@as(Idx, @intCast(t)), f.ip[@intCast(f.p[t])]);
    }
}

fn deterministicX(allocator: std.mem.Allocator, n: usize) ![]Real {
    const x = try allocator.alloc(Real, n);
    chol.fillDeterministicX(x);
    return x;
}

fn runCase(
    allocator: std.mem.Allocator,
    kind: matrices.Kind,
    N: u64,
    comptime style: Style,
    supernode_min: u64,
) !void {
    var m = try matrices.build(allocator, kind, N);
    defer m.deinit(allocator);

    var ex = try symbolic.symbolicEx(allocator, &m, .{ .supernode_min = supernode_min });
    defer ex.deinit(allocator);
    const ns = ex.super.ns;
    var setup = try supernodal.childrenSetup(
        allocator,
        &ex.sym,
        ns,
        ex.super.super_first[0 .. ns + 1],
        ex.super.super_last[0 .. ns + 1],
        ex.super.col2super,
    );
    defer setup.deinit(allocator);

    var f = try factorize(allocator, &m, &ex.super, &setup, .{ .style = style });
    defer f.deinit(allocator);
    try expectFactorInvariants(&f);

    // Simplicial reference on the same (identity-permuted) matrix.
    var sym = try symbolic.symbolic(allocator, &m);
    defer sym.deinit(allocator);
    const cstyle: chol.Style = switch (style) {
        .chol => .chol,
        .ldlt => .ldlt,
    };
    var cf = try chol.factorize(allocator, &m, &sym, .{ .style = cstyle, .variant = .scalar });
    defer cf.deinit(allocator);

    const n: usize = @intCast(m.n);
    const Lr = try denseFromAny(allocator, n, &cf);
    defer allocator.free(Lr);
    const Lz = try denseFromFactor(allocator, &f);
    defer allocator.free(Lz);
    const reldiff = lowerMaxRelDiff(Lz, Lr, n);
    try testing.expect(reldiff < approxTol(1e-12));

    // LDLᵀ: compare D bit-for-bit-ish (to round-off).
    if (style == .ldlt) {
        const dz = try allocator.alloc(Real, n);
        defer allocator.free(dz);
        diagonalEntries(&f, dz);
        var maxa: Real = 0;
        var maxd: Real = 0;
        var c: usize = 0;
        while (c < n) : (c += 1) {
            maxa = @max(maxa, @abs(cf.scalar.D[c + 1]));
            maxd = @max(maxd, @abs(dz[c] - cf.scalar.D[c + 1]));
        }
        try testing.expect(if (maxa == 0) true else maxd / maxa < approxTol(1e-12));
    }

    const x = try deterministicX(allocator, n);
    defer allocator.free(x);
    const res = try residual(allocator, &m, &f, x);
    std.debug.print("rightlooking {s}/{d} {s} smin={d}: reldiff={e} resid={e}\n", .{
        @tagName(kind), N, @tagName(style), supernode_min, reldiff, res,
    });
    try testing.expect(res < approxTol(1e-12));
}

test "rightlooking: chol matches simplicial on grids and elasticity" {
    const allocator = testing.allocator;
    try runCase(allocator, .lap2d, 2, .chol, 16);
    try runCase(allocator, .lap2d, 3, .chol, 16);
    try runCase(allocator, .lap2d, 4, .chol, 16);
    try runCase(allocator, .lap2d, 5, .chol, 16);
    try runCase(allocator, .lap2d, 4, .chol, 8);
    try runCase(allocator, .lap2d, 4, .chol, 1);
    try runCase(allocator, .lap3d, 4, .chol, 16);
    try runCase(allocator, .elast2d, 4, .chol, 16);
    try runCase(allocator, .elast3d, 3, .chol, 16);
    try runCase(allocator, .elast3d, 4, .chol, 16);
    try runCase(allocator, .arrow, 64, .chol, 16);
}

test "rightlooking: ldlt matches simplicial on grids and elasticity" {
    const allocator = testing.allocator;
    try runCase(allocator, .lap2d, 3, .ldlt, 16);
    try runCase(allocator, .lap2d, 4, .ldlt, 16);
    try runCase(allocator, .lap2d, 4, .ldlt, 8);
    try runCase(allocator, .lap3d, 4, .ldlt, 16);
    try runCase(allocator, .elast2d, 4, .ldlt, 16);
    try runCase(allocator, .elast3d, 4, .ldlt, 16);
    try runCase(allocator, .arrow, 64, .ldlt, 16);
}

test "rightlooking: scalar and simd kernels agree" {
    const allocator = testing.allocator;
    const cases = [_]struct { kind: matrices.Kind, N: u64 }{
        .{ .kind = .lap2d, .N = 6 },
        .{ .kind = .elast2d, .N = 4 },
        .{ .kind = .elast3d, .N = 4 },
    };
    for (cases) |cs| {
        var m = try matrices.build(allocator, cs.kind, cs.N);
        defer m.deinit(allocator);
        var ex = try symbolic.symbolicEx(allocator, &m, .{ .supernode_min = 16 });
        defer ex.deinit(allocator);
        const ns = ex.super.ns;
        var setup = try supernodal.contributingSetup(
            allocator,
            &ex.sym,
            ns,
            ex.super.super_first[0 .. ns + 1],
            ex.super.super_last[0 .. ns + 1],
            ex.super.col2super,
        );
        defer setup.deinit(allocator);

        var fs = try factorize(allocator, &m, &ex.super, &setup, .{ .kernel = .scalar });
        defer fs.deinit(allocator);
        var fv = try factorize(allocator, &m, &ex.super, &setup, .{ .kernel = .simd });
        defer fv.deinit(allocator);

        try testing.expectEqualSlices(Idx, fs.diagptr, fv.diagptr);
        try testing.expectEqualSlices(Idx, fs.offptr, fv.offptr);
        try testing.expectEqualSlices(Idx, fs.extrows.data, fv.extrows.data);
        const rd = maxRelDiff(fv.diag, fs.diag);
        const ro = maxRelDiff(fv.offdiag, fs.offdiag);
        try testing.expect(rd < approxTol(1e-14));
        try testing.expect(ro < approxTol(1e-14));
    }
}

test "rightlooking: serial and threaded are bitwise identical" {
    const allocator = testing.allocator;
    var m = try matrices.build(allocator, .lap2d, 6); // n = 36, many levels
    defer m.deinit(allocator);
    var ex = try symbolic.symbolicEx(allocator, &m, .{ .supernode_min = 8 });
    defer ex.deinit(allocator);
    const ns = ex.super.ns;
    var setup = try supernodal.childrenSetup(
        allocator,
        &ex.sym,
        ns,
        ex.super.super_first[0 .. ns + 1],
        ex.super.super_last[0 .. ns + 1],
        ex.super.col2super,
    );
    defer setup.deinit(allocator);

    var st = Stats{};
    var f1 = try factorize(allocator, &m, &ex.super, &setup, .{});
    defer f1.deinit(allocator);

    // Gate disabled for the coverage run so the wave path is actually
    // exercised; the default gate must keep `threads = 4` on the serial path.
    var stt = Stats{};
    var f4 = try factorize(allocator, &m, &ex.super, &setup, .{
        .threads = 4,
        .io = std.testing.io,
        .min_wave_elems = 0,
        .stats = &stt,
    });
    defer f4.deinit(allocator);

    var std4 = Stats{};
    var f4d = try factorize(allocator, &m, &ex.super, &setup, .{
        .threads = 4,
        .io = std.testing.io,
        .stats = &std4,
    });
    defer f4d.deinit(allocator);

    try testing.expectEqualSlices(Idx, f1.diagptr, f4.diagptr);
    try testing.expectEqualSlices(Idx, f1.offptr, f4.offptr);
    try testing.expectEqualSlices(Real, f1.diag, f4.diag);
    try testing.expectEqualSlices(Real, f1.offdiag, f4.offdiag);
    try testing.expectEqualSlices(Real, f1.diag, f4d.diag);
    try testing.expectEqualSlices(Real, f1.offdiag, f4d.offdiag);
    try testing.expectEqual(@as(u64, 0), std4.parallel_levels);
    _ = &st;
    if (stt.parallel_levels == 0) {
        std.debug.print("rightlooking: concurrency unavailable; threaded run fell back to serial\n", .{});
    } else {
        std.debug.print("rightlooking: {d} parallel levels, {d} conflict levels\n", .{
            stt.parallel_levels, stt.conflict_levels,
        });
    }
}

test "rightlooking: non-SPD pivots are reported" {
    const allocator = testing.allocator;
    var m = try matrices.build(allocator, .lap2d, 3);
    defer m.deinit(allocator);
    m.nzval[0] = 0.0; // first diagonal entry -> zero pivot

    var ex = try symbolic.symbolicEx(allocator, &m, .{ .supernode_min = 16 });
    defer ex.deinit(allocator);
    const ns = ex.super.ns;
    var setup = try supernodal.childrenSetup(
        allocator,
        &ex.sym,
        ns,
        ex.super.super_first[0 .. ns + 1],
        ex.super.super_last[0 .. ns + 1],
        ex.super.col2super,
    );
    defer setup.deinit(allocator);

    var pk: u64 = 0;
    try testing.expectError(error.NotPositiveDefinite, factorize(
        allocator,
        &m,
        &ex.super,
        &setup,
        .{ .pivot_k = &pk },
    ));
    try testing.expectEqual(@as(u64, 1), pk);

    pk = 0;
    try testing.expectError(error.SingularPivot, factorize(
        allocator,
        &m,
        &ex.super,
        &setup,
        .{ .style = .ldlt, .pivot_k = &pk },
    ));
    try testing.expect(pk >= 1);
}

test "rightlooking: AMD permutation matches simplicial" {
    const allocator = testing.allocator;
    const amd = @import("amd.zig");
    var m = try matrices.build(allocator, .lap2d, 4);
    defer m.deinit(allocator);
    var perm = try amd.amd(allocator, &m);
    defer perm.deinit(allocator);
    var mp = try amd.permuteSym(allocator, &m, perm.p);
    defer mp.deinit(allocator);

    var sym = try symbolic.symbolic(allocator, &mp);
    defer sym.deinit(allocator);
    var cf = try chol.factorize(allocator, &mp, &sym, .{ .p = perm.p });
    defer cf.deinit(allocator);

    var f = try factorizeEx(allocator, &mp, .{ .supernode_min = 16 }, .{ .p = perm.p });
    defer f.deinit(allocator);
    try expectFactorInvariants(&f);
    try testing.expect(std.mem.eql(Idx, f.p, perm.p));

    const n: usize = @intCast(mp.n);
    const Lr = try denseFromAny(allocator, n, &cf);
    defer allocator.free(Lr);
    const Lz = try denseFromFactor(allocator, &f);
    defer allocator.free(Lz);
    try testing.expect(lowerMaxRelDiff(Lz, Lr, n) < approxTol(1e-12));

    const x = try deterministicX(allocator, n);
    defer allocator.free(x);
    try testing.expect(try residual(allocator, &mp, &f, x) < approxTol(1e-12));
}

// ---------------------------------------------------------------------------
// Solve tests
// ---------------------------------------------------------------------------

const amd_mod = @import("amd.zig");

/// `y = A x` for a full symmetric 1-based CSC matrix.
fn solveSpmvFull(A: *const matrices.Mat, x: []const Real, y: []Real) void {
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

fn solveNorm2(v: []const Real) Real {
    var s: Real = 0;
    for (v) |x| s += x * x;
    return @sqrt(s);
}

fn solveMaxRelDiff(a: []const Real, b: []const Real) Real {
    var den: Real = 0;
    var num: Real = 0;
    for (a, b) |x, y| {
        den = @max(den, @abs(y));
        num = @max(num, @abs(x - y));
    }
    return if (den == 0) 0 else num / den;
}

/// Diagonal SPD matrix `diag(1, 1.25, …)` for the bitwise-vs-simplicial check.
fn solveBuildDiag(allocator: std.mem.Allocator, n: u64) !matrices.Mat {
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

/// Factor a small case (optionally AMD-permuted), form `b = A x_exact` on the
/// original matrix, solve, and check `xerr`/residual plus the simplicial
/// cross-check on the same-method factor.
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

    var perm: ?amd_mod.Perm = null;
    defer if (perm) |*pm| pm.deinit(allocator);
    var mp: ?matrices.Mat = null;
    defer if (mp) |*mm| mm.deinit(allocator);
    if (use_perm) {
        perm = try amd_mod.amd(allocator, &m);
        mp = try amd_mod.permuteSym(allocator, &m, perm.?.p);
    }
    const the_mat: *const matrices.Mat = if (mp) |*mm| mm else &m;
    const p: ?[]const Idx = if (perm) |*pm| pm.p else null;

    var f = try factorizeEx(allocator, the_mat, .{ .supernode_min = 16 }, .{ .style = style, .p = p });
    defer f.deinit(allocator);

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
        solveSpmvFull(&m, xc, b[c * n .. (c + 1) * n]);
    }

    const work = try allocator.alloc(Real, n);
    defer allocator.free(work);
    if (ncols == 1)
        try solveInto(&f, b, xs, work)
    else
        try solveManyInto(&f, b, ncols, xs, work);

    const ax = try allocator.alloc(Real, n);
    defer allocator.free(ax);
    c = 0;
    while (c < ncols) : (c += 1) {
        const xc = xs[c * n .. (c + 1) * n];
        const ec = xexact[c * n .. (c + 1) * n];
        const bc = b[c * n .. (c + 1) * n];
        try testing.expect(solveMaxRelDiff(xc, ec) <= tol);
        solveSpmvFull(&m, xc, ax);
        var rnum: Real = 0;
        for (ax, bc) |yi, bi| rnum = @max(rnum, @abs(yi - bi));
        try testing.expect(rnum / solveNorm2(bc) <= tol);
    }

    // Simplicial cross-check with the same permutation/method.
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

test "rightlooking solve: natural + AMD, grids/elasticity/arrow, multi-RHS" {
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

test "rightlooking solve: bitwise vs simplicial when factors match (diagonal)" {
    const allocator = testing.allocator;
    inline for ([_]Style{ .chol, .ldlt }) |style| {
        var m = try solveBuildDiag(allocator, 64);
        defer m.deinit(allocator);
        const n: usize = 64;

        var f = try factorizeEx(allocator, &m, .{ .supernode_min = 16 }, .{ .style = style });
        defer f.deinit(allocator);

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
        try solveInto(&f, b, x1, work);
        try chol.solveInto(&cf, b, x2);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(x1), std.mem.sliceAsBytes(x2));
    }
}

test "rightlooking solve: errors (dimension, zero RHS, empty batch, singular)" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 3);
    defer m.deinit(allocator);
    var f = try factorizeEx(allocator, &m, .{ .supernode_min = 16 }, .{});
    defer f.deinit(allocator);
    const n: usize = @intCast(m.n);
    const b = try allocator.alloc(Real, n);
    defer allocator.free(b);
    const x = try allocator.alloc(Real, n);
    defer allocator.free(x);
    const work = try allocator.alloc(Real, n);
    defer allocator.free(work);
    chol.fillDeterministicX(b);

    try testing.expectError(error.DimensionMismatch, solveInto(&f, b[0 .. n - 1], x, work));
    try testing.expectError(error.BadWorkspace, solveInto(&f, b, x, work[0 .. n - 1]));
    @memset(b, 0);
    try testing.expectError(error.ZeroRhsNorm, solveInto(&f, b, x, work));
    try testing.expectError(error.EmptyRhs, solveManyInto(&f, b, 0, x, work));

    var sing = try matrices.buildLap2d(allocator, 3);
    defer sing.deinit(allocator);
    sing.nzval[0] = 0;
    var f2 = try factorizeEx(allocator, &sing, .{ .supernode_min = 16 }, .{ .check = false });
    defer f2.deinit(allocator);
    chol.fillDeterministicX(b);
    try testing.expectError(error.SingularFactor, solveInto(&f2, b, x, work));
}
