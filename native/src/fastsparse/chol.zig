//! Numeric simplicial left-looking sparse Cholesky.
//!
//! Ported from the user's own Jabr source
//! `Direct/cholesky/simplicial.jl` (`_simplicial_factorize(CholStyle(), ...)`
//! with the `CholStyle` finalization): dense accumulator `x`, precomputed
//! transposed row structure `(rowptr, rowcols, rowpos)`, and per-column
//! `muladd(-Lx[p], c, x[Li[p]])` updates followed by the `d = sqrt(x[k])`
//! finalization.
//!
//! Conventions:
//!   * All in-memory index arrays are 1-based with a dummy slot at index 0,
//!     like `symbolic.zig`; `Lp[k]..Lp[k+1]-1` is column k of L.
//!   * One algorithm source, parameterized by the index type and the update
//!     kernel (`factorizeTyped`) and dispatched at compile time through
//!     `Variant`:
//!       - `.scalar` — configured-index (`types.Index`) factor/transposed
//!                     structures;
//!       - `.u32`    — narrow factor/transposed structures for cache traffic
//!                     (hardcoded `u32` only when the configured index is
//!                     64-bit; an `i32` build uses `types.Index` instead);
//!       - `.u32pf`  — the same narrow storage + software prefetch in the
//!                     scalar update loop;
//!       - `.simd`   — the narrow storage + 4-wide contiguous-run kernels for
//!                     the update and finalize loops (with the tuned prefetch);
//!       - `.wide_simd` — the `.simd` kernel with `types.Index` arrays (for the
//!                     fair post-port index-width comparison).
//!     `symbolic.zig`/`matrices.zig` use `types.Index`; the O(nnz) narrowing
//!     pass happens at the start of the numeric phase, so it is timed as part
//!     of `num` in `--mode bench`. If `n`, `nnz(A)`, or `nnz(L)` need a value
//!     outside `0..maxInt(u32)-1` (one value of headroom for the `+1`
//!     pointers), `factorize` fails with `error.IndexOverflow` and the caller
//!     falls back to the scalar variant.
//!   * The dense accumulator `x` and the factor values are `[]types.Real`
//!     (`Real`/`f32` from `-Dreal`); narrow indices index the accumulator via a
//!     zero-extending `@intCast`. ReleaseFast already has no bounds checks, so
//!     no `@setRuntimeSafety` override is needed.
//!   * Bitwise policy: every kernel applies exactly one rounding per element
//!     (`@mulAdd` in scalar and vector form both lower to hardware FMA on the
//!     native target: `vfnmadd*`), and the vector path only fires on
//!     contiguous `Li` runs, so all variants stay bitwise identical to the
//!     Julia reference.
//!   * Allocation policy: every scratch array (transposed structure, dense
//!     accumulator) is allocated once per factorization; the per-column loop
//!     performs no allocations. The accumulator is zeroed once and each
//!     column clears exactly the entries it touched. For the `.scalar`
//!     variant a caller `Workspace` can replace every allocation (factor
//!     arrays and scratch), giving an allocation-free factorization for use
//!     inside differentiated regions; see `Workspace` and `Options.workspace`.
//!     `factorizeWorkspace` is the dedicated entry point: it instantiates the
//!     numeric core in a comptime workspace-only form whose emitted body
//!     contains no `std.mem.Allocator` calls and no arena code at all, so a
//!     differentiated target's call graph stays free of allocator traffic.

const std = @import("std");
const matrices = @import("matrices.zig");
const symbolic = @import("symbolic.zig");
const amd = @import("amd.zig"); // used by the permuted-factorization test
const io_helpers = @import("io.zig");
const types = @import("types.zig");
const supernodal = @import("supernodal.zig");
const spin_pool = @import("spin_pool.zig");

var g_chol_factor_pool: supernodal.ArenaPool = .{};

/// Configured index type (the `.scalar`/`.wide_simd` variants); the
/// permutation `p` of every variant is always stored at this width.
pub const Index = types.Index;

/// Configured scalar type (`Real`/`f32` from `-Dreal`).
pub const Real = types.Real;

/// Hot-loop specialization: configured-index wide, narrow `u32`, narrow +
/// software prefetch, and the 4-wide SIMD kernel (the default). `.wide_simd`
/// is the same 4-wide kernel as `.simd` with `types.Index` arrays, so callers
/// can isolate the index width from the kernel shape (used by the fair
/// post-port A/B: `--index-type 64`). The hardcoded `u32` paths only exist
/// when the configured index is 64-bit (`types.is_index64`); an `i32` build
/// uses `types.Index` for them, so no public factor ever exposes a wider
/// unsigned index.
pub const Variant = enum { scalar, u32, u32pf, simd, wide_simd };

/// Numeric factorization style, mirroring Jabr's `CholStyle`/`LdltStyle`
/// traits: one left-looking kernel, two finalizations.
///   * `.chol` — `A = L Lᵀ`, `L[k,k] = sqrt(x[k])`.
///   * `.ldlt` — `A = L D Lᵀ`, unit `L`, `D[k] = x[k]`, update multiplier
///     `D[j] * L[k,j]`.
pub const Style = enum { chol, ldlt };

/// Update-kernel shape (comptime).
pub const SimdMode = enum { none, run4 };

/// Software-prefetch distance for the scalar update loop (comptime).
pub const Prefetch = enum { off, d8, d16, d32 };

/// Structural statistics of the numeric update loop (see `--mode factor
/// --stats`): how many `Li` entries lie in contiguous runs of length >= 4,
/// which is what the 4-wide kernel can vectorize.
pub const Stats = struct {
    /// Total inner-loop iterations (one `x[i]` update each).
    updates: u64 = 0,
    /// Iterations whose maximal contiguous run has length >= 4.
    updates_in_runs4: u64 = 0,
    /// Number of maximal contiguous runs over all update ranges.
    runs: u64 = 0,
    /// Sum of all maximal-run lengths (for the average).
    run_len_sum: u64 = 0,
};

fn IndexT(comptime variant: Variant) type {
    return switch (variant) {
        // Wide variants always honor the configured index type.
        .scalar, .wide_simd => types.Index,
        // The hardcoded u32 narrow paths are only taken when the configured
        // index is the 64-bit signed type; an i32 build uses `types.Index`
        // (already the narrow configured width) instead of widening to u32.
        .u32, .u32pf, .simd => if (types.is_index64) u32 else types.Index,
    };
}

pub fn FactorType(comptime IT: type) type {
    return struct {
        n: u64,
        nnzL: u64,
        /// 1-based CSC column pointers of L, len n+2, index 0 dummy; Lp[1] = 1.
        /// `IT` is `types.Index` for the default (`.scalar`) variant.
        Lp: []IT,
        /// 1-based row indices of L, len nnzL+1, index 0 dummy.
        Li: []IT,
        /// Values aligned with `Li`, len nnzL+1, index 0 dummy.
        Lx: []Real,
        /// 1-based permutation `p[new] = old`, len n+1, index 0 dummy
        /// (identity for natural ordering; the caller factorizes A[p, p]).
        p: []Index,
        /// 1-based column counts of L, len n+1, index 0 dummy.
        colcount: []IT,
        /// Diagonal of the LDLᵀ factorization, len n+1 with index 0 dummy.
        /// Empty for the Cholesky style (whose D is the identity).
        D: []Real = &.{},
        /// Numeric style that produced this factor.
        style: Style = .chol,
        /// `true`: the factor arrays above are heap-owned and `deinit` frees
        /// them; `false`: they borrow a caller `Workspace`, so `deinit` only
        /// invalidates the factor (the caller still owns the workspace and
        /// must keep it alive while the factor is used). LDLT factors are
        /// always owned (the workspace has no `D` slot).
        owned: bool = true,
        /// Backing call-scoped arena for pooled c_allocator factors (factor
        /// arrays and scratch share one process-warm arena); null for borrowed
        /// workspaces and for non-C allocators, which own each slice directly.
        arena: ?std.heap.ArenaAllocator = null,
        /// `true` when produced by the internal factorization kernels: metadata
        /// and pivot structure are constructed valid, so solve may use the
        /// validation-free gather/column fast path. Hand-assembled factors
        /// keep the default `false` and receive full metadata checks.
        validated: bool = false,

        /// Allocate an owned factor with every output slice provisioned. For
        /// the common c_allocator path (C ABI / Fast) one warm pooled arena
        /// backs all six arrays; non-C allocators keep exact separate
        /// allocations so std.testing.allocator accounting is unchanged.
        pub fn initOwned(
            allocator: std.mem.Allocator,
            n: u64,
            nnzL: u64,
            style: Style,
        ) !@This() {
            const nu = std.math.cast(usize, n) orelse return error.SizeOverflow;
            const kn = std.math.cast(usize, nnzL) orelse return error.SizeOverflow;
            if (supernodal.RealPool.isCAllocator(allocator)) {
                var arena = g_chol_factor_pool.acquire(allocator, true);
                errdefer g_chol_factor_pool.release(&arena, true);
                const scratch = arena.allocator();
                const Lp = try scratch.alloc(IT, nu + 2);
                const Li = try scratch.alloc(IT, kn + 1);
                const colcount = try scratch.alloc(IT, nu + 1);
                const Lx = try scratch.alloc(Real, kn + 1);
                const p = try scratch.alloc(Index, nu + 1);
                var D: []Real = &.{};
                if (style == .ldlt) D = try scratch.alloc(Real, nu + 1);
                return .{
                    .n = n,
                    .nnzL = nnzL,
                    .Lp = Lp,
                    .Li = Li,
                    .Lx = Lx,
                    .p = p,
                    .colcount = colcount,
                    .D = D,
                    .style = style,
                    .owned = true,
                    .arena = arena,
                };
            }
            const Lp = try allocator.alloc(IT, nu + 2);
            errdefer allocator.free(Lp);
            const Li = try allocator.alloc(IT, kn + 1);
            errdefer allocator.free(Li);
            const colcount = try allocator.alloc(IT, nu + 1);
            errdefer allocator.free(colcount);
            const Lx = try allocator.alloc(Real, kn + 1);
            errdefer allocator.free(Lx);
            const p = try allocator.alloc(Index, nu + 1);
            errdefer allocator.free(p);
            var D: []Real = &.{};
            errdefer if (D.len != 0) allocator.free(D);
            if (style == .ldlt) D = try allocator.alloc(Real, nu + 1);
            return .{
                .n = n,
                .nnzL = nnzL,
                .Lp = Lp,
                .Li = Li,
                .Lx = Lx,
                .p = p,
                .colcount = colcount,
                .D = D,
                .style = style,
                .owned = true,
                .arena = null,
            };
        }

        pub fn deinit(self: *@This(), allocator: std.mem.Allocator) void {
            if (self.arena) |*a| {
                g_chol_factor_pool.release(a, true);
                self.* = undefined;
                return;
            }
            if (self.owned) {
                allocator.free(self.Lp);
                allocator.free(self.Li);
                allocator.free(self.Lx);
                allocator.free(self.p);
                allocator.free(self.colcount);
                if (self.D.len != 0) allocator.free(self.D);
            }
            self.* = undefined;
        }
    };
}

/// Back-compat alias for the `.scalar` factor (configured index width).
pub const Factor = FactorType(types.Index);

/// Tagged factor returned by `factorize`; the tag is the `Variant` used.
/// With `-Dindex=i32` the two arms share the configured `i32` layout (the
/// narrow variants then use `types.Index` rather than hardcoded `u32`).
pub const AnyFactor = union(enum) {
    scalar: FactorType(types.Index),
    u32: FactorType(IndexT(.u32)),

    pub fn n(self: *const AnyFactor) u64 {
        return switch (self.*) {
            .scalar => |f| f.n,
            .u32 => |f| f.n,
        };
    }

    pub fn nnzL(self: *const AnyFactor) u64 {
        return switch (self.*) {
            .scalar => |f| f.nnzL,
            .u32 => |f| f.nnzL,
        };
    }

    pub fn deinit(self: *AnyFactor, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .scalar => |*f| f.deinit(allocator),
            .u32 => |*f| f.deinit(allocator),
        }
        self.* = undefined;
    }
};

/// Slice lengths (in elements, including the 1-based dummy slot) required by
/// a `Workspace` for a problem with `n` columns and `nnzL` nonzeros in the
/// Cholesky factor, i.e. `sym.n` and `sym.nnzSym()`.
pub const WorkspaceSizes = struct {
    Lp: usize,
    Li: usize,
    colcount: usize,
    Lx: usize,
    p: usize,
    rowptr: usize,
    rowcols: usize,
    rowpos: usize,
    fillptr: usize,
    x: usize,
};

/// Caller-provided buffers that let the `.scalar` factorization run with zero
/// allocator calls, for use inside a differentiated region (see
/// `diff/FACTORIZE_AD.md`). Every slice must have exactly the length from
/// `sizesFor(n, nnzL)`; `factorize` and `factorizeWorkspace` validate this
/// and return `error.BadWorkspace` on a mismatch. The `u32` variants do not
/// accept a workspace and also return `error.BadWorkspace` when one is set.
///
/// Ownership: the workspace stays with the caller. The returned factor
/// borrows the five factor arrays (`FactorType.owned == false`), so
/// `FactorType.deinit` frees nothing and the workspace must outlive the
/// factor. `factorize` fully overwrites the factor arrays and clobbers the
/// scratch slices; every `Lx` entry is written and `x` is zeroed on entry, so
/// dirty buffers are fine.
pub const Workspace = struct {
    // Factor arrays (aliased by the returned borrowed factor), configured
    // index/scalar widths (`types.Index`/`types.Real`).
    Lp: []Index, // n+2
    Li: []Index, // nnzL+1
    colcount: []Index, // n+1
    Lx: []Real, // nnzL+1
    p: []Index, // n+1
    // Scratch, clobbered by `factorize`; contents are not part of the factor.
    rowptr: []Index, // n+2
    rowcols: []Index, // nnzL+1
    rowpos: []Index, // nnzL+1
    fillptr: []Index, // n+2
    x: []Real, // n+1

    /// Required slice lengths for `n` columns and `nnzL` factor nonzeros
    /// (`n` and `nnzL` must fit in `usize`, which `factorize` enforces).
    pub fn sizesFor(n: u64, nnzL: u64) WorkspaceSizes {
        const N: usize = @intCast(n);
        const K: usize = @intCast(nnzL);
        return .{
            .Lp = N + 2,
            .Li = K + 1,
            .colcount = N + 1,
            .Lx = K + 1,
            .p = N + 1,
            .rowptr = N + 2,
            .rowcols = K + 1,
            .rowpos = K + 1,
            .fillptr = N + 2,
            .x = N + 1,
        };
    }

    /// Convenience: allocate every slice for `sizesFor(n, nnzL)` from
    /// `allocator`. `deinit` frees exactly these slices.
    pub fn init(allocator: std.mem.Allocator, n: u64, nnzL: u64) !Workspace {
        const s = sizesFor(n, nnzL);
        const Lp = try allocator.alloc(Index, s.Lp);
        errdefer allocator.free(Lp);
        const Li = try allocator.alloc(Index, s.Li);
        errdefer allocator.free(Li);
        const colcount = try allocator.alloc(Index, s.colcount);
        errdefer allocator.free(colcount);
        const Lx = try allocator.alloc(Real, s.Lx);
        errdefer allocator.free(Lx);
        const p = try allocator.alloc(Index, s.p);
        errdefer allocator.free(p);
        const rowptr = try allocator.alloc(Index, s.rowptr);
        errdefer allocator.free(rowptr);
        const rowcols = try allocator.alloc(Index, s.rowcols);
        errdefer allocator.free(rowcols);
        const rowpos = try allocator.alloc(Index, s.rowpos);
        errdefer allocator.free(rowpos);
        const fillptr = try allocator.alloc(Index, s.fillptr);
        errdefer allocator.free(fillptr);
        const x = try allocator.alloc(Real, s.x);
        errdefer allocator.free(x);
        return .{
            .Lp = Lp,
            .Li = Li,
            .colcount = colcount,
            .Lx = Lx,
            .p = p,
            .rowptr = rowptr,
            .rowcols = rowcols,
            .rowpos = rowpos,
            .fillptr = fillptr,
            .x = x,
        };
    }

    /// Free every slice allocated by `init` (do not call on a stack/borrowed
    /// workspace; those are freed by their owner).
    pub fn deinit(self: *Workspace, allocator: std.mem.Allocator) void {
        allocator.free(self.Lp);
        allocator.free(self.Li);
        allocator.free(self.colcount);
        allocator.free(self.Lx);
        allocator.free(self.p);
        allocator.free(self.rowptr);
        allocator.free(self.rowcols);
        allocator.free(self.rowpos);
        allocator.free(self.fillptr);
        allocator.free(self.x);
        self.* = undefined;
    }
};

/// Reusable transposed row structure for the narrow (`u32`) working kernels:
/// `rowptr`/`rowcols`/`rowpos` mirror the arrays `factorizeTyped` otherwise
/// rebuilds with two O(nnzL) passes per factorization (`simplicial.jl` lines
/// 43-64). Built once per symbolic pattern (owner keeps it alive) and passed
/// through `Options.pattern`; the numeric kernel only reads it, so the same
/// pattern can back any number of factorizations. `factorize` validates
/// `n`/`nnzL` and silently rebuilds if the pattern does not match.
pub const NarrowPattern = struct {
    n: u64,
    nnzL: u64,
    rowptr: []u32, // n+2
    rowcols: []u32, // nnzL+1
    rowpos: []u32, // nnzL+1

    pub fn deinit(self: *NarrowPattern, allocator: std.mem.Allocator) void {
        allocator.free(self.rowptr);
        allocator.free(self.rowcols);
        allocator.free(self.rowpos);
        self.* = undefined;
    }
};

/// Build a `NarrowPattern` for `sym`; `error.IndexOverflow` when the u32
/// working indices cannot represent the structure (the caller then factors
/// without a pattern, exactly as before).
pub fn buildNarrowPattern(
    allocator: std.mem.Allocator,
    sym: *const symbolic.Symbolic,
) !NarrowPattern {
    const n: usize = @intCast(sym.n);
    const nnz_l: u64 = @intCast(sym.Lp[n + 1] - 1);
    if (!narrowFits(sym.n, nnz_l, nnz_l)) return error.IndexOverflow;
    const rowptr = try allocator.alloc(u32, n + 2);
    errdefer allocator.free(rowptr);
    const rowcols = try allocator.alloc(u32, @as(usize, @intCast(nnz_l)) + 1);
    errdefer allocator.free(rowcols);
    const rowpos = try allocator.alloc(u32, @as(usize, @intCast(nnz_l)) + 1);
    errdefer allocator.free(rowpos);
    const fillptr = try allocator.alloc(u32, n + 2);
    defer allocator.free(fillptr);
    fillRowStructure(u32, Index, rowptr, rowcols, rowpos, fillptr, sym.Lp, sym.Li, n);
    return .{
        .n = sym.n,
        .nnzL = nnz_l,
        .rowptr = rowptr,
        .rowcols = rowcols,
        .rowpos = rowpos,
    };
}

/// Fill the transposed row structure of a lower-triangular pattern:
/// `rowptr[i]..rowptr[i+1]` lists the columns holding row `i`, `rowcols` the
/// columns and `rowpos` their CSC positions in `Lp`/`Li`. `SI` is the
/// symbolic index width, `IT` the destination width.
fn fillRowStructure(
    comptime IT: type,
    comptime SI: type,
    rowptr: []IT,
    rowcols: []IT,
    rowpos: []IT,
    fillptr: []IT,
    Lp: []const SI,
    Li: []const SI,
    n: usize,
) void {
    @memset(rowptr, 0);
    var k: usize = 1;
    while (k <= n) : (k += 1) {
        var q: usize = @intCast(Lp[k]);
        const qend: usize = @intCast(Lp[k + 1]);
        while (q < qend) : (q += 1) {
            const i: usize = @intCast(Li[q]);
            rowptr[i + 1] += 1;
        }
    }
    rowptr[1] = 1;
    k = 1;
    while (k <= n) : (k += 1) rowptr[k + 1] += rowptr[k];

    @memcpy(fillptr, rowptr);
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        var q: usize = @intCast(Lp[j]);
        const qend: usize = @intCast(Lp[j + 1]);
        while (q < qend) : (q += 1) {
            const i: usize = @intCast(Li[q]);
            const fi: usize = @intCast(fillptr[i]);
            rowcols[fi] = @intCast(j);
            rowpos[fi] = @intCast(q);
            fillptr[i] += 1;
        }
    }
}

pub const Options = struct {
    /// Cholesky or LDLᵀ. `.ldlt` ignores `check`/`tol` and always fails with
    /// `error.SingularPivot` on a zero pivot (Jabr `LdltStyle` semantics).
    style: Style = .chol,
    /// `true` (Jabr default): a non-positive pivot fails with
    /// `error.NotPositiveDefinite`; `false`: `sqrt(abs(r))` is used.
    check: bool = true,
    /// Incomplete (threshold) Cholesky threshold; `0` means exact.
    tol: Real = 0.0,
    /// Optional out-parameter receiving the 1-based failing column when
    /// `error.NotPositiveDefinite` is returned.
    pivot_k: ?*u64 = null,
    /// 1-based permutation `p[new] = old` that produced the input matrix.
    /// Stored in the factor (identity when null); the caller must already have
    /// factorized the permuted `A[p, p]`.
    p: ?[]const Index = null,
    variant: Variant = .scalar,
    /// Optional structural-statistics accumulator for the update loop.
    stats: ?*Stats = null,
    /// Optional caller buffers enabling an allocation-free `.scalar`
    /// factorization (see `Workspace`). Must be null for the `u32` variants.
    /// Ignored by `factorizeWorkspace`, which takes the workspace directly.
    workspace: ?*Workspace = null,
    /// `true` (default): the `.simd`/`.wide_simd` variants pick the scalar or
    /// 4-wide update kernel from the pattern's contiguous-run statistics
    /// (`preferRun4`); `false` forces the run4 kernel. Explicit
    /// `--kernel simd` in the drivers sets this to `false` so the forced-kernel
    /// A/B keeps isolating the kernel shape.
    adaptive_kernel: bool = true,
    /// Optional reusable transposed row structure for the u32 working kernels
    /// (see `NarrowPattern`). Built once per symbolic analysis by a driver that
    /// factorizes the same pattern repeatedly; ignored for other widths.
    pattern: ?*const NarrowPattern = null,
    /// Requested worker count for the left-looking numeric updates. Values
    /// <= 1 (and small factorizations / stats builds) keep the historical
    /// serial path; larger factorizations split each column's earlier-column
    /// updates across the shared spin pool using private partial accumulators.
    threads: usize = 1,
};

const simplicial_parallel_min_updates: usize = 16384;

fn SimpUpdateJob(comptime IT: type, comptime style: Style, comptime simd: SimdMode, comptime pf: Prefetch) type {
    return struct {
        const Ctx = struct {
            Lp: []const IT,
            Li: []const IT,
            Lx: []const Real,
            D: []const Real,
            rowcols: []const IT,
            rowpos: []const IT,
            partials: []Real,
            stride: usize,
            k: usize,
            q0: usize,
            qend: usize,
            n: usize,
            nworkers: usize,
        };

        fn run(raw: *const anyopaque, worker: usize, nworkers: usize) void {
            _ = nworkers;
            const ctx: *const Ctx = @ptrCast(@alignCast(raw));
            if (worker >= ctx.nworkers) return;
            const x = ctx.partials[worker * ctx.stride .. (worker + 1) * ctx.stride];
            const qcount = ctx.qend - ctx.q0;
            const lo = ctx.q0 + (qcount * worker) / ctx.nworkers;
            const hi = ctx.q0 + (qcount * (worker + 1)) / ctx.nworkers;
            var q = lo;
            while (q < hi) : (q += 1) {
                const col: usize = @intCast(ctx.rowcols[q]);
                if (col >= ctx.k) continue;
                const pstart: usize = @intCast(ctx.rowpos[q]);
                const c = if (comptime style == .ldlt) ctx.D[col] * ctx.Lx[pstart] else ctx.Lx[pstart];
                const jend: usize = @intCast(ctx.Lp[col + 1]);
                if (pstart >= jend) continue;
                switch (simd) {
                    .none => updateScalar(IT, pf, ctx.Lx, ctx.Li, x, pstart, jend, c),
                    .run4 => updateSimd(IT, pf, ctx.Lx, ctx.Li, x, pstart, jend, c),
                }
            }
            _ = ctx.n;
        }
    };
}

fn toUsize(v: anytype) !usize {
    return std.math.cast(usize, v) orelse error.SizeOverflow;
}

/// `true` when `v` is a non-negative value that fits the headroom-reserved
/// `u32` range (strictly below `maxInt(u32)`).
fn fitsNarrow(v: anytype) bool {
    const u = std.math.cast(u64, v) orelse return false;
    return u < std.math.maxInt(u32);
}

/// `true` when the narrow variant can represent every index it stores.
/// One value of headroom is reserved so the `+1` column pointers fit.
/// `the benchmark runner` uses this to report the actual index width when the `auto`/`32`
/// modes fall back to the wide variant. Generic over the signed/unsigned
/// configured index values its callers pass.
pub fn narrowFits(n: anytype, nnz_a: anytype, nnz_l: anytype) bool {
    return fitsNarrow(n) and fitsNarrow(nnz_a) and fitsNarrow(nnz_l);
}

/// Average length of a maximal contiguous run of `Li` within a column of the
/// symbolic pattern, computed with one O(nnzL) pass. The 4-wide run kernel
/// (`updateSimd`) only pays off when runs regularly exceed its 4-entry group;
/// below the crossover the scalar kernel's tighter single-element loop wins
/// (SIMD audit: faithful 2D patterns and arrowheads).
pub fn averageRun(sym: *const symbolic.Symbolic) f64 {
    const n: usize = @intCast(sym.n);
    if (n == 0) return 1.0;
    const total: u64 = @intCast(sym.Lp[n + 1] - 1);
    if (total == 0) return 1.0;
    var nruns: u64 = 0;
    var k: usize = 1;
    while (k <= n) : (k += 1) {
        const q0: usize = @intCast(sym.Lp[k]);
        const qe: usize = @intCast(sym.Lp[k + 1]);
        if (q0 == qe) continue;
        nruns += 1;
        var q = q0 + 1;
        while (q < qe) : (q += 1) {
            if (sym.Li[q] != sym.Li[q - 1] + 1) nruns += 1;
        }
    }
    return @as(f64, @floatFromInt(total)) / @as(f64, @floatFromInt(nruns));
}

/// Adaptive-kernel band on the average contiguous run length: the scalar
/// kernel is selected only inside `[scalar_min_avg_run, run4_min_avg_run)`;
/// run4 is the status quo outside it. Calibrated by interleaved A/B on the
/// case ladder (narrow working kernel, faithful order): scalar wins for
/// `lap2d_8..128`, `lap3d_8` (avg run 2.1–3.94) by 8–53 %; run4 wins for
/// `lap2d_256`, `lap3d_16`, `elast2d_64`, `elast3d_4/8`, `randspd_1000/2000`
/// and every natural ordering (avg run ≥ 5.0) by 10–36 %. `arrow_*` sits at
/// avg run 1.0, where both kernels degenerate to the same scalar code and the
/// measured differences are noise, so it keeps the run4 status quo.
pub const run4_min_avg_run: f64 = 4.5;
/// Lower edge of the scalar band (see `run4_min_avg_run`).
pub const scalar_min_avg_run: f64 = 1.5;

/// Pure decision rule (unit-testable): run4 unless the average run lies in
/// the scalar band.
pub fn preferRun4Avg(avg: f64) bool {
    return !(avg >= scalar_min_avg_run and avg < run4_min_avg_run);
}

/// `true` when the run4 kernel is expected to beat the scalar kernel for this
/// pattern (see `averageRun`/`run4_min_avg_run`). Uses the run count the
/// symbolic phase already collected (`Symbolic.nruns`, O(1)); only falls back
/// to the O(nnzL) scan for symbolics built without it.
pub fn preferRun4(sym: *const symbolic.Symbolic) bool {
    if (sym.nruns != 0) {
        const total: u64 = @intCast(sym.Lp[@intCast(sym.n + 1)] - 1);
        return preferRun4Avg(@as(f64, @floatFromInt(total)) / @as(f64, @floatFromInt(sym.nruns)));
    }
    return preferRun4Avg(averageRun(sym));
}

/// Factor the symmetric matrix `mat` (already in the ordering `p`, i.e. the
/// caller passes `A[p, p]`) whose symbolic structure is `sym`.
/// Tuned prefetch distance for the `.u32pf` variant (best of d8/d16/d32;
/// measured to be a loss on the 3D cases, kept for attribution).
pub const u32pf_prefetch: Prefetch = .d32;

/// Prefetch inside `.simd`: measured slower than no prefetch on every A/B
/// case, so the SIMD kernel runs without software prefetch.
pub const simd_prefetch: Prefetch = .off;

/// Factor `mat` with the variant in `opts.variant`, allocating from
/// `allocator`. The `.scalar` variant additionally accepts a caller
/// `Workspace` (`opts.workspace`); see `factorizeWorkspace` for the dedicated
/// entry point whose emitted code is allocation-free by construction.
pub fn factorize(
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    sym: *const symbolic.Symbolic,
    opts: Options,
) !AnyFactor {
    // Runtime choice, comptime-specialized callees: one dispatch per
    // factorization, no per-update branch.
    return switch (opts.style) {
        .chol => factorizeWithStyle(.chol, allocator, mat, sym, opts),
        .ldlt => factorizeWithStyle(.ldlt, allocator, mat, sym, opts),
    };
}

/// `factorize` with the style chosen explicitly at the call site (comptime
/// dispatch into the two `factorizeTyped` instantiations). `opts.style` is
/// overridden by `style`.
pub fn factorizeWithStyle(
    comptime style: Style,
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    sym: *const symbolic.Symbolic,
    opts: Options,
) !AnyFactor {
    return switch (opts.variant) {
        .scalar => .{ .scalar = try factorizeTyped(style, IndexT(.scalar), .none, .off, false, false, allocator, mat, sym, opts) },
        .u32 => .{ .u32 = try factorizeTyped(style, IndexT(.u32), .none, .off, false, true, allocator, mat, sym, opts) },
        .u32pf => .{ .u32 = try factorizeTyped(style, IndexT(.u32pf), .none, u32pf_prefetch, false, true, allocator, mat, sym, opts) },
        .simd => blk: {
            // Adaptive by default: short contiguous runs (small 2D/arrowhead
            // patterns) do better with the scalar loop; `adaptive_kernel =
            // false` keeps the forced-run4 A/B axis. The metric is O(1) from
            // the symbolic phase's fused run count.
            if (opts.adaptive_kernel and !preferRun4(sym)) {
                break :blk .{ .u32 = try factorizeTyped(style, IndexT(.simd), .none, .off, false, true, allocator, mat, sym, opts) };
            }
            break :blk .{ .u32 = try factorizeTyped(style, IndexT(.simd), .run4, simd_prefetch, false, true, allocator, mat, sym, opts) };
        },
        .wide_simd => .{ .scalar = try factorizeWideSimd(style, allocator, mat, sym, opts) },
    };
}

/// `.wide_simd`: the 64-bit factor requested by `--index-type 64`, computed
/// with 32-bit *working* indices when the structure fits (the same narrow
/// working-index choice as Jabr's `_simplicial_idx_type`), then widened into
/// the configured `Index` factor with one linear pass. The result is the same
/// wide factor as the pure-64-bit path, with identical arithmetic order.
fn factorizeWideSimd(
    comptime style: Style,
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    sym: *const symbolic.Symbolic,
    opts: Options,
) !FactorType(Index) {
    if (comptime types.is_index64) {
        const nnz_l = sym.Lp[@intCast(sym.n + 1)] - 1;
        if (narrowFits(sym.n, mat.nnz, nnz_l)) {
            // Same adaptive policy as `.simd` for the u32 working kernel.
            var f = if (opts.adaptive_kernel and !preferRun4(sym))
                try factorizeTyped(style, u32, .none, .off, false, true, allocator, mat, sym, opts)
            else
                try factorizeTyped(style, u32, .run4, simd_prefetch, false, true, allocator, mat, sym, opts);
            errdefer f.deinit(allocator);
            return widenFactor(allocator, &f);
        }
    }
    return factorizeTyped(style, Index, .run4, simd_prefetch, false, false, allocator, mat, sym, opts);
}

/// Widen an owned narrow (`u32`) factor into the configured `Index` width:
/// allocates the wide pointer/index arrays, copies once, frees the narrow ones
/// and transfers `Lx`/`p`/`D` ownership. On success `f` must not be deinited.
fn widenFactor(allocator: std.mem.Allocator, f: *FactorType(u32)) !FactorType(Index) {
    const n: usize = @intCast(f.n);
    const nnz_l: usize = @intCast(f.nnzL);
    if (f.arena) |*arena_state| {
        var out = try FactorType(Index).initOwned(allocator, f.n, f.nnzL, f.style);
        errdefer out.deinit(allocator);
        for (f.Lp, 0..) |v, i| out.Lp[i] = @intCast(v);
        for (f.Li, 0..) |v, i| out.Li[i] = @intCast(v);
        for (f.colcount, 0..) |v, i| out.colcount[i] = @intCast(v);
        @memcpy(out.Lx, f.Lx);
        @memcpy(out.p, f.p);
        if (f.D.len != 0) @memcpy(out.D, f.D);
        g_chol_factor_pool.release(arena_state, true);
        f.* = undefined;
        return out;
    }
    const Lp = try allocator.alloc(Index, n + 2);
    errdefer allocator.free(Lp);
    const Li = try allocator.alloc(Index, nnz_l + 1);
    errdefer allocator.free(Li);
    const colcount = try allocator.alloc(Index, n + 1);
    errdefer allocator.free(colcount);
    for (f.Lp, 0..) |v, i| Lp[i] = @intCast(v);
    for (f.Li, 0..) |v, i| Li[i] = @intCast(v);
    for (f.colcount, 0..) |v, i| colcount[i] = @intCast(v);
    allocator.free(f.Lp);
    allocator.free(f.Li);
    allocator.free(f.colcount);
    const out = FactorType(Index){
        .n = f.n,
        .nnzL = f.nnzL,
        .Lp = Lp,
        .Li = Li,
        .Lx = f.Lx,
        .p = f.p,
        .colcount = colcount,
        .D = f.D,
        .style = f.style,
        .owned = true,
    };
    f.* = undefined;
    return out;
}

/// Allocation-free factorization from a caller-provided `Workspace`: the
/// numeric core is instantiated in a comptime workspace-only form, so the
/// emitted body contains no `std.mem.Allocator` calls and no arena code at
/// all (unlike `factorize` with `opts.workspace`, whose IR still contains the
/// runtime workspace branch and the heap/arena fallback). Use this inside a
/// differentiated region that Enzyme traverses.
///
/// `opts.variant` must be `.scalar` (the workspace buffers use the configured
/// `types.Index` width); any other variant returns `error.BadWorkspace`,
/// matching `factorize`'s
/// rejection of a workspace for the `u32` variants. A workspace whose slice
/// lengths are not exactly `Workspace.sizesFor(sym.n, sym.nnzSym())` also
/// returns `error.BadWorkspace` before any factor entry is written.
/// `opts.workspace` is ignored except that, when set, it must alias `ws`.
///
/// Ownership: `ws` stays with the caller. The returned factor borrows the
/// five factor arrays (`owned == false`), so `deinit` frees nothing and `ws`
/// must outlive the factor. The scratch slices are clobbered; every `Lx`
/// entry is written and `x` is zeroed on entry, so dirty buffers are fine.
pub fn factorizeWorkspace(
    ws: *Workspace,
    mat: *const matrices.Mat,
    sym: *const symbolic.Symbolic,
    opts: Options,
) !FactorType(Index) {
    if (opts.variant != .scalar) return error.BadWorkspace;
    if (opts.workspace) |provided| {
        if (provided != ws) return error.BadWorkspace;
    }
    var o = opts;
    o.workspace = ws;
    // The workspace has no `D` slot, so the allocation-free path is
    // Cholesky-only; LDLT factors are always heap-owned.
    if (opts.style != .chol) return error.BadWorkspace;
    return factorizeTyped(.chol, Index, .none, .off, true, false, undefined, mat, sym, o);
}

fn prefetchDist(comptime pf: Prefetch) usize {
    return switch (pf) {
        .off => 0,
        .d8 => 8,
        .d16 => 16,
        .d32 => 32,
    };
}

/// One scalar update over `[pstart, jend)`, optionally prefetching `d` entries
/// ahead. This is the reference operation order.
inline fn updateScalar(
    comptime IT: type,
    comptime pf: Prefetch,
    Lx: []const Real,
    Li: []const IT,
    x: []Real,
    pstart: usize,
    jend: usize,
    c: Real,
) void {
    const d = comptime prefetchDist(pf);
    var pp: usize = pstart;
    while (pp < jend) : (pp += 1) {
        if (comptime pf != .off) {
            const pfq = pp + d;
            if (pfq + 4 <= jend) {
                @prefetch(&Lx[pfq], .{ .rw = .read, .locality = 3, .cache = .data });
                @prefetch(&x[@intCast(Li[pfq])], .{ .rw = .write, .locality = 3, .cache = .data });
            }
        }
        const ii: usize = @intCast(Li[pp]);
        x[ii] = @mulAdd(Real, -Lx[pp], c, x[ii]);
    }
}

/// 4-wide contiguous-run kernel: groups of 4 are done as one vector
/// multiply-add when `Li` is consecutive, otherwise as 4 scalar steps.
inline fn updateSimd(
    comptime IT: type,
    comptime pf: Prefetch,
    Lx: []const Real,
    Li: []const IT,
    x: []Real,
    pstart: usize,
    jend: usize,
    c: Real,
) void {
    const V = @Vector(4, Real);
    const cv: V = @splat(c);
    const d = comptime prefetchDist(pf);
    var pp: usize = pstart;
    while (pp + 4 <= jend) : (pp += 4) {
        if (comptime pf != .off) {
            const pfq = pp + d;
            if (pfq + 4 <= jend) {
                @prefetch(&Lx[pfq], .{ .rw = .read, .locality = 3, .cache = .data });
                @prefetch(&x[@intCast(Li[pfq])], .{ .rw = .write, .locality = 3, .cache = .data });
            }
        }
        const r0: usize = @intCast(Li[pp]);
        const contiguous = Li[pp + 1] == Li[pp] + 1 and
            Li[pp + 2] == Li[pp + 1] + 1 and
            Li[pp + 3] == Li[pp + 2] + 1;
        if (contiguous) {
            const lv: V = Lx[pp..][0..4].*;
            var xv: V = x[r0..][0..4].*;
            xv = @mulAdd(V, -lv, cv, xv);
            x[r0..][0..4].* = xv;
        } else {
            inline for (0..4) |t| {
                const ppi = pp + t;
                const ii: usize = @intCast(Li[ppi]);
                x[ii] = @mulAdd(Real, -Lx[ppi], c, x[ii]);
            }
        }
    }
    if (comptime pf != .off) {
        while (pp < jend) : (pp += 1) {
            const ii: usize = @intCast(Li[pp]);
            x[ii] = @mulAdd(Real, -Lx[pp], c, x[ii]);
        }
        return;
    }
    while (pp < jend) : (pp += 1) {
        const ii: usize = @intCast(Li[pp]);
        x[ii] = @mulAdd(Real, -Lx[pp], c, x[ii]);
    }
}

/// Backward-substitution dot product `sum(Lx[p] * work[Li[p]])` over
/// `pstart..jend`. Columns are visited in reverse order by the caller, so this
/// scans groups from the high end downward to keep the stream over `Li`/`Lx`
/// monotonic in memory (helping the hardware prefetcher after a cold cache).
/// Groups of four contiguous `Li` entries use a vector load + multiply-add;
/// other groups run as scalar fused multiply-adds, mirroring the Julia `@simd`
/// reduction without assuming a particular grouping.
const solve_vw: usize = if (@sizeOf(Real) == 4) 8 else 4;

noinline fn solveContigAxpy(noalias dst: []Real, noalias src: []const Real, alpha: Real) void {
    std.debug.assert(dst.len == src.len);
    if (dst.len < 2 * solve_vw) {
        for (dst, src) |*d, sv| d.* = @mulAdd(Real, -sv, alpha, d.*);
        return;
    }
    const V = @Vector(solve_vw, Real);
    const av: V = @splat(alpha);
    var i: usize = 0;
    while (i + 2 * solve_vw <= dst.len) : (i += 2 * solve_vw) {
        const dv0: V = dst[i..][0..solve_vw].*;
        const sv0: V = src[i..][0..solve_vw].*;
        dst[i..][0..solve_vw].* = @mulAdd(V, -sv0, av, dv0);
        const dv1: V = dst[i + solve_vw ..][0..solve_vw].*;
        const sv1: V = src[i + solve_vw ..][0..solve_vw].*;
        dst[i + solve_vw ..][0..solve_vw].* = @mulAdd(V, -sv1, av, dv1);
    }
    while (i + solve_vw <= dst.len) : (i += solve_vw) {
        const dv: V = dst[i..][0..solve_vw].*;
        const sv: V = src[i..][0..solve_vw].*;
        dst[i..][0..solve_vw].* = @mulAdd(V, -sv, av, dv);
    }
    while (i < dst.len) : (i += 1) dst[i] = @mulAdd(Real, -src[i], alpha, dst[i]);
}

noinline fn solveContigDot(noalias a: []const Real, noalias b: []const Real) Real {
    std.debug.assert(a.len == b.len);
    if (a.len < 2 * solve_vw) {
        var s: Real = 0;
        for (a, b) |av, bv| s = @mulAdd(Real, av, bv, s);
        return s;
    }
    const V = @Vector(solve_vw, Real);
    if (a.len < 4 * solve_vw) {
        var acc0: V = @mulAdd(V, a[0..solve_vw].*, b[0..solve_vw].*, @as(V, @splat(0.0)));
        const acc1: V = @mulAdd(V, a[solve_vw .. 2 * solve_vw].*, b[solve_vw .. 2 * solve_vw].*, @as(V, @splat(0.0)));
        var i: usize = 2 * solve_vw;
        if (i + solve_vw <= a.len) {
            acc0 = @mulAdd(V, a[i..][0..solve_vw].*, b[i..][0..solve_vw].*, acc0);
            i += solve_vw;
        }
        const sumv = acc0 + acc1;
        var s: Real = 0;
        inline for (0..solve_vw) |q| s += sumv[q];
        while (i < a.len) : (i += 1) s = @mulAdd(Real, a[i], b[i], s);
        return s;
    }
    var acc0: V = @splat(0.0);
    var acc1: V = @splat(0.0);
    var acc2: V = @splat(0.0);
    var acc3: V = @splat(0.0);
    var i: usize = 0;
    while (i + 4 * solve_vw <= a.len) : (i += 4 * solve_vw) {
        acc0 = @mulAdd(V, a[i..][0..solve_vw].*, b[i..][0..solve_vw].*, acc0);
        acc1 = @mulAdd(V, a[i + solve_vw ..][0..solve_vw].*, b[i + solve_vw ..][0..solve_vw].*, acc1);
        acc2 = @mulAdd(V, a[i + 2 * solve_vw ..][0..solve_vw].*, b[i + 2 * solve_vw ..][0..solve_vw].*, acc2);
        acc3 = @mulAdd(V, a[i + 3 * solve_vw ..][0..solve_vw].*, b[i + 3 * solve_vw ..][0..solve_vw].*, acc3);
    }
    while (i + solve_vw <= a.len) : (i += solve_vw) {
        acc0 = @mulAdd(V, a[i..][0..solve_vw].*, b[i..][0..solve_vw].*, acc0);
    }
    const sumv = (acc0 + acc1) + (acc2 + acc3);
    var s: Real = 0;
    inline for (0..solve_vw) |q| s += sumv[q];
    while (i < a.len) : (i += 1) s = @mulAdd(Real, a[i], b[i], s);
    return s;
}

inline fn solveBackwardDot(
    comptime IT: type,
    Lx: []const Real,
    Li: []const IT,
    work: []const Real,
    pstart: usize,
    jend: usize,
) Real {
    if (jend - pstart == 1) return Lx[pstart] * work[@intCast(Li[pstart])];
    if (jend - pstart < 4) {
        var s: Real = 0;
        var qs: usize = pstart;
        while (qs < jend) : (qs += 1) {
            s = @mulAdd(Real, Lx[qs], work[@intCast(Li[qs])], s);
        }
        return s;
    }
    var s0: Real = 0;
    var s1: Real = 0;
    var s2: Real = 0;
    var s3: Real = 0;
    var q: usize = pstart;
    while (q + 4 <= jend) : (q += 4) {
        s0 = @mulAdd(Real, Lx[q], work[@intCast(Li[q])], s0);
        s1 = @mulAdd(Real, Lx[q + 1], work[@intCast(Li[q + 1])], s1);
        s2 = @mulAdd(Real, Lx[q + 2], work[@intCast(Li[q + 2])], s2);
        s3 = @mulAdd(Real, Lx[q + 3], work[@intCast(Li[q + 3])], s3);
    }
    while (q < jend) : (q += 1) {
        s0 = @mulAdd(Real, Lx[q], work[@intCast(Li[q])], s0);
    }
    return (s0 + s1) + (s2 + s3);
}

/// Scalar finalization (reference behavior, including `tol` drops).
/// `diag` is the diagonal entry (Cholesky `d`, LDLT `1`), `divisor` the value
/// used for the off-diagonals (Cholesky `d`, LDLT `D[k]`). Cholesky passes
/// `diag == divisor == d` and its `tol`; LDLT passes `(1, D[k], 0)`.
inline fn finalizeScalar(
    comptime IT: type,
    Lp: []const IT,
    Li: []const IT,
    Lx: []Real,
    x: []Real,
    k: usize,
    diag: Real,
    divisor: Real,
    tol: Real,
) void {
    var qq: usize = @intCast(Lp[k]);
    const qqend: usize = @intCast(Lp[k + 1]);
    while (qq < qqend) : (qq += 1) {
        const i: usize = @intCast(Li[qq]);
        if (i == k) {
            Lx[qq] = diag;
        } else {
            const v = x[i] / divisor;
            Lx[qq] = if (tol > 0 and @abs(v) < tol) 0.0 else v;
        }
        x[i] = 0;
    }
}

/// 4-wide finalize kernel. The diagonal is always the first entry of a column
/// (symbolic invariants), and must keep the exact `diag` value rather than
/// `x[k]/divisor`, so it is handled scalar and the rest vectorized.
inline fn finalizeSimd(
    comptime IT: type,
    Lp: []const IT,
    Li: []const IT,
    Lx: []Real,
    x: []Real,
    k: usize,
    diag: Real,
    divisor: Real,
    tol: Real,
) void {
    const q0: usize = @intCast(Lp[k]);
    const qend: usize = @intCast(Lp[k + 1]);
    const first: usize = @intCast(Li[q0]);
    if (first != k) {
        finalizeScalar(IT, Lp, Li, Lx, x, k, diag, divisor, tol);
        return;
    }
    Lx[q0] = diag;
    x[first] = 0;

    const V = @Vector(4, Real);
    const dv: V = @splat(divisor);
    const zv: V = @splat(0.0);
    var qq: usize = q0 + 1;
    while (qq + 4 <= qend) : (qq += 4) {
        const r0: usize = @intCast(Li[qq]);
        const contiguous = Li[qq + 1] == Li[qq] + 1 and
            Li[qq + 2] == Li[qq + 1] + 1 and
            Li[qq + 3] == Li[qq + 2] + 1;
        if (contiguous) {
            var vv: V = x[r0..][0..4].* / dv;
            if (tol > 0) {
                vv = @select(Real, @abs(vv) < @as(V, @splat(tol)), zv, vv);
            }
            Lx[qq..][0..4].* = vv;
            x[r0..][0..4].* = zv;
        } else {
            inline for (0..4) |t| {
                const qi = qq + t;
                const i: usize = @intCast(Li[qi]);
                const v = x[i] / divisor;
                Lx[qi] = if (tol > 0 and @abs(v) < tol) 0.0 else v;
                x[i] = 0;
            }
        }
    }
    while (qq < qend) : (qq += 1) {
        const i: usize = @intCast(Li[qq]);
        const v = x[i] / divisor;
        Lx[qq] = if (tol > 0 and @abs(v) < tol) 0.0 else v;
        x[i] = 0;
    }
}

/// Accumulate contiguous-run statistics for one update range.
fn collectRangeStats(comptime IT: type, Li: []const IT, pstart: usize, jend: usize, st: *Stats) void {
    var pp = pstart;
    while (pp < jend) {
        var re = pp + 1;
        while (re < jend and Li[re] == Li[re - 1] + 1) : (re += 1) {}
        const len = re - pp;
        st.runs += 1;
        st.run_len_sum += len;
        st.updates += len;
        if (len >= 4) st.updates_in_runs4 += len;
        pp = re;
    }
}

/// Require `ws` to have exactly the lengths `Workspace.sizesFor(n, nnzL)`
/// prescribes; `error.BadWorkspace` otherwise.
fn checkWorkspaceSizes(ws: *const Workspace, n: usize, nnzL: usize) !void {
    const want = Workspace.sizesFor(@intCast(n), @intCast(nnzL));
    if (ws.Lp.len != want.Lp or
        ws.Li.len != want.Li or
        ws.colcount.len != want.colcount or
        ws.Lx.len != want.Lx or
        ws.p.len != want.p or
        ws.rowptr.len != want.rowptr or
        ws.rowcols.len != want.rowcols or
        ws.rowpos.len != want.rowpos or
        ws.fillptr.len != want.fillptr or
        ws.x.len != want.x)
    {
        return error.BadWorkspace;
    }
}

/// Internal working buffers for one `factorizeTyped` call: either the
/// caller's `Workspace` (`owned == false`) or a complete heap allocation
/// (`owned == true`). The five factor arrays outlive the call and transfer to
/// the returned factor; the scratch slices live only for the call.
///
/// `workspace_only` is the comptime split: when `true` the buffers always
/// come from the caller's `Workspace`, `owned` is always `false`, and the
/// `arena` field is `void`, so no `std.mem.Allocator`/`ArenaAllocator` code is
/// part of the type at all; when `false` behavior is exactly the
/// alloc-or-borrow behavior of `factorize`.
fn Buffers(comptime IT: type, comptime workspace_only: bool) type {
    return struct {
        Lp: []IT,
        Li: []IT,
        colcount: []IT,
        Lx: []Real,
        p: []Index,
        D: []Real = &.{},
        rowptr: []IT,
        rowcols: []IT,
        rowpos: []IT,
        fillptr: []IT,
        x: []Real,
        owned: bool,
        /// Scratch arena for the heap path; when `pooled_factors` is true it
        /// also owns the factor arrays and transfers to the returned factor.
        /// `void` in the workspace-only instantiation so arena code is
        /// compiled out entirely.
        arena: if (workspace_only) void else ?std.heap.ArenaAllocator =
            if (workspace_only) {} else null,
        pooled_factors: bool = false,

        fn init(
            allocator: std.mem.Allocator,
            n: usize,
            nnzL: usize,
            workspace: ?*Workspace,
            comptime style: Style,
        ) !@This() {
            if (comptime workspace_only) {
                comptime std.debug.assert(IT == Index);
                const ws = workspace orelse return error.BadWorkspace;
                try checkWorkspaceSizes(ws, n, nnzL);
                return .{
                    .Lp = ws.Lp,
                    .Li = ws.Li,
                    .colcount = ws.colcount,
                    .Lx = ws.Lx,
                    .p = ws.p,
                    .rowptr = ws.rowptr,
                    .rowcols = ws.rowcols,
                    .rowpos = ws.rowpos,
                    .fillptr = ws.fillptr,
                    .x = ws.x,
                    .owned = false,
                };
            } else {
                if (comptime IT == Index) {
                    if (workspace) |ws| {
                        try checkWorkspaceSizes(ws, n, nnzL);
                        return .{
                            .Lp = ws.Lp,
                            .Li = ws.Li,
                            .colcount = ws.colcount,
                            .Lx = ws.Lx,
                            .p = ws.p,
                            .rowptr = ws.rowptr,
                            .rowcols = ws.rowcols,
                            .rowpos = ws.rowpos,
                            .fillptr = ws.fillptr,
                            .x = ws.x,
                            .owned = false,
                        };
                    }
                }

                // Common C-API path: one process-warm arena backs the factor
                // arrays and all scratch; it is transferred to the factor and
                // returned to the pool by FactorType.deinit.
                if (supernodal.RealPool.isCAllocator(allocator)) {
                    var arena_state = g_chol_factor_pool.acquire(allocator, true);
                    errdefer g_chol_factor_pool.release(&arena_state, true);
                    const scratch = arena_state.allocator();
                    const Lp = try scratch.alloc(IT, n + 2);
                    const Li = try scratch.alloc(IT, nnzL + 1);
                    const colcount = try scratch.alloc(IT, n + 1);
                    const Lx = try scratch.alloc(Real, nnzL + 1);
                    const p = try scratch.alloc(Index, n + 1);
                    const D: []Real = if (comptime style == .ldlt)
                        try scratch.alloc(Real, n + 1)
                    else
                        &.{};
                    const rowptr = try scratch.alloc(IT, n + 2);
                    const rowcols = try scratch.alloc(IT, nnzL + 1);
                    const rowpos = try scratch.alloc(IT, nnzL + 1);
                    const fillptr = try scratch.alloc(IT, n + 2);
                    const x = try scratch.alloc(Real, n + 1);
                    return .{
                        .Lp = Lp,
                        .Li = Li,
                        .colcount = colcount,
                        .Lx = Lx,
                        .p = p,
                        .D = D,
                        .rowptr = rowptr,
                        .rowcols = rowcols,
                        .rowpos = rowpos,
                        .fillptr = fillptr,
                        .x = x,
                        .owned = true,
                        .arena = arena_state,
                        .pooled_factors = true,
                    };
                }

                // Non-C allocators (tests/embedders): exact separate
                // allocations, preserving std.testing.allocator accounting.
                const Lp = try allocator.alloc(IT, n + 2);
                errdefer allocator.free(Lp);
                const Li = try allocator.alloc(IT, nnzL + 1);
                errdefer allocator.free(Li);
                const colcount = try allocator.alloc(IT, n + 1);
                errdefer allocator.free(colcount);
                const Lx = try allocator.alloc(Real, nnzL + 1);
                errdefer allocator.free(Lx);
                const p = try allocator.alloc(Index, n + 1);
                errdefer allocator.free(p);
                var D: []Real = &.{};
                errdefer if (D.len != 0) allocator.free(D);
                if (comptime style == .ldlt) D = try allocator.alloc(Real, n + 1);

                var arena_state = std.heap.ArenaAllocator.init(allocator);
                errdefer arena_state.deinit();
                const scratch = arena_state.allocator();
                const rowptr = try scratch.alloc(IT, n + 2);
                const rowcols = try scratch.alloc(IT, nnzL + 1);
                const rowpos = try scratch.alloc(IT, nnzL + 1);
                const fillptr = try scratch.alloc(IT, n + 2);
                const x = try scratch.alloc(Real, n + 1);

                return .{
                    .Lp = Lp,
                    .Li = Li,
                    .colcount = colcount,
                    .Lx = Lx,
                    .p = p,
                    .D = D,
                    .rowptr = rowptr,
                    .rowcols = rowcols,
                    .rowpos = rowpos,
                    .fillptr = fillptr,
                    .x = x,
                    .owned = true,
                    .arena = arena_state,
                };
            }
        }

        /// Release factor storage on error paths; no-op when borrowed. On the
        /// pooled path this releases the shared factor+scratch arena.
        fn deinitOwned(self: *@This(), allocator: std.mem.Allocator) void {
            if (comptime !workspace_only) {
                if (!self.owned) return;
                if (self.pooled_factors) {
                    if (self.arena) |*a| g_chol_factor_pool.release(a, true);
                    self.arena = null;
                } else {
                    allocator.free(self.Lp);
                    allocator.free(self.Li);
                    allocator.free(self.colcount);
                    allocator.free(self.Lx);
                    allocator.free(self.p);
                    if (self.D.len != 0) allocator.free(self.D);
                }
            }
        }

        /// Release the scratch arena; no-op when borrowed or when the arena
        /// already transferred to the returned factor.
        fn deinitScratch(self: *@This()) void {
            if (comptime !workspace_only) {
                if (self.pooled_factors) return;
                if (self.arena) |*a| a.deinit();
                self.arena = null;
            }
        }
    };
}

/// One numeric core, parameterized by the index type, the update kernel, and
/// whether the buffers must come from a caller `Workspace`.
///
/// `workspace_only == true` is the comptime workspace-only instantiation used
/// by `factorizeWorkspace`: the body never references `allocator`, and
/// `Buffers(IT, true)` has no arena field, so no allocator or arena code is
/// emitted. It requires `IT == Index` and a non-null `opts.workspace`.
/// `narrow` marks the narrow variants (`.u32`/`.u32pf`/`.simd`): they reject a
/// workspace and fall back with `error.IndexOverflow` when the indices do not
/// fit the narrow width (always the case for an `i32` build, where `IT` is
/// `types.Index` itself). `workspace_only == false` is the original behavior:
/// allocate from `allocator`, with an optional caller `opts.workspace` for
/// `.scalar`.
fn factorizeTyped(
    comptime style: Style,
    comptime IT: type,
    comptime simd: SimdMode,
    comptime pf: Prefetch,
    comptime workspace_only: bool,
    comptime narrow: bool,
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    sym: *const symbolic.Symbolic,
    opts: Options,
) !FactorType(IT) {
    const n = try toUsize(sym.n);
    if (mat.n != sym.n) return error.BadFactor;
    if (sym.Lp.len != n + 2) return error.BadFactor;

    const nnzL = try toUsize(sym.Lp[n + 1] - 1);
    if (sym.Li.len != nnzL + 1) return error.BadFactor;

    if (comptime narrow) {
        // A workspace is `.scalar`-only; never ignore one silently.
        if (opts.workspace != null) return error.BadWorkspace;
        // The u32 destination always needs the fit check; an i32 build is
        // narrower than u32 by construction, so it passes trivially.
        if (!narrowFits(sym.n, mat.nnz, sym.Lp[n + 1] - 1)) return error.IndexOverflow;
    }
    // The caller `Workspace` has no `D` slot: LDLT is always heap-owned.
    if (comptime style == .ldlt) {
        if (workspace_only or opts.workspace != null) return error.BadWorkspace;
    }

    var bufs = try Buffers(IT, workspace_only).init(allocator, n, nnzL, opts.workspace, style);
    errdefer bufs.deinitOwned(allocator);
    defer bufs.deinitScratch();

    // LDLT needs one diagonal entry per column; Cholesky leaves D empty.
    // Every `D[1..n]` entry is written exactly once by the finalization loop
    // (`D[k] = x[k]`), so only the unused dummy `D[0]` is cleared, keeping the
    // buffer deterministic for digests without a full O(n) memset.
    const D = bufs.D;
    if (comptime style == .ldlt) D[0] = 0;

    // --- Factor arrays (narrowing pass for `.u32`) ----------------------
    const Lp = bufs.Lp;
    const Li = bufs.Li;
    const colcount = bufs.colcount;
    if (comptime IT == Index) {
        // Same index width: copy the symbolic arrays straight across.
        @memcpy(Lp, sym.Lp);
        @memcpy(Li, sym.Li);
        @memcpy(colcount, sym.colcount);
    } else {
        for (sym.Lp, 0..) |v, i| Lp[i] = @intCast(v);
        for (sym.Li, 0..) |v, i| Li[i] = @intCast(v);
        for (sym.colcount, 0..) |v, i| colcount[i] = @intCast(v);
    }
    // Only the unused dummy `Lx[0]` is cleared: every column's finalization
    // writes all of its `Lp[k]..Lp[k+1]` entries (diagonal included), so the
    // whole factor slice is overwritten and the O(nnz) zero-fill is redundant.
    const Lx = bufs.Lx;
    Lx[0] = 0;
    const p = bufs.p;
    p[0] = 0;
    if (opts.p) |src_p| {
        if (src_p.len != n + 1) return error.BadPermutation;
        @memcpy(p, src_p);
    } else {
        var j: usize = 1;
        while (j <= n) : (j += 1) p[j] = @intCast(j);
    }

    // --- Scratch: transposed row structure (simplicial.jl lines 43-64) ---
    // A caller `NarrowPattern` (`opts.pattern`, built once per analysis by the
    // drivers) supplies the read-only row structure for the u32 working
    // kernels, replacing the two O(nnzL) build passes with an O(1) lookup;
    // without one the structure is rebuilt exactly as before.
    var rowptr: []const IT = bufs.rowptr;
    var rowcols: []const IT = bufs.rowcols;
    var rowpos: []const IT = bufs.rowpos;
    var use_pattern = false;
    if (comptime IT == u32) {
        if (opts.pattern) |pat| {
            const nnz_l: u64 = @intCast(sym.Lp[n + 1] - 1);
            if (pat.n == sym.n and pat.nnzL == nnz_l) {
                rowptr = pat.rowptr;
                rowcols = pat.rowcols;
                rowpos = pat.rowpos;
                use_pattern = true;
            }
        }
    }
    if (!use_pattern) {
        fillRowStructure(IT, IT, bufs.rowptr, bufs.rowcols, bufs.rowpos, bufs.fillptr, Lp, Li, n);
        rowptr = bufs.rowptr;
        rowcols = bufs.rowcols;
        rowpos = bufs.rowpos;
    }

    // Dense accumulator, zeroed once; every column clears what it touched.
    const x = bufs.x;
    @memset(x, 0);

    const want_threads = opts.threads > 1 and n >= 1024 and
        nnzL >= @max(4096, 50 * n) and
        opts.stats == null and opts.workspace == null;
    const simp_workers: usize = if (nnzL < 2_000_000)
        @min(opts.threads, 4)
    else
        @min(opts.threads, spin_pool.max_workers);
    const spool_opt: ?*spin_pool.Pool = if (want_threads)
        spin_pool.begin(@min(simp_workers, spin_pool.max_workers))
    else
        null;
    defer spin_pool.end(spool_opt);
    var simp_partials: []Real = &.{};
    defer if (simp_partials.len != 0) allocator.free(simp_partials);
    var simp_nt: usize = 1;
    if (spool_opt != null) {
        const pool = spin_pool.current().?;
        simp_nt = pool.nthreads;
        if (simp_nt > 1) {
            simp_partials = try allocator.alloc(Real, simp_nt * (n + 1));
            @memset(simp_partials, 0);
        }
    }

    // --- Numeric factorization -----------------------------------------
    var k: usize = 1;
    while (k <= n) : (k += 1) {
        // Scatter column k of the (already permuted) A, rows i >= k.
        var pa: usize = @intCast(mat.colptr[k - 1] - 1);
        const paend: usize = @intCast(mat.colptr[k] - 1);
        while (pa < paend) : (pa += 1) {
            const i: usize = @intCast(mat.rowval[pa]);
            if (i >= k) x[i] = mat.nzval[pa];
        }

        // Left-looking updates from earlier columns j < k.
        var q: usize = @intCast(rowptr[k]);
        const qend: usize = @intCast(rowptr[k + 1]);
        var parallel_done = false;
        if (simp_nt > 1 and qend > q) {
            var update_work: usize = 0;
            var qq: usize = q;
            while (qq < qend) : (qq += 1) {
                const col: usize = @intCast(rowcols[qq]);
                if (col >= k) continue;
                const pstart: usize = @intCast(rowpos[qq]);
                const jend: usize = @intCast(Lp[col + 1]);
                if (jend > pstart) update_work += jend - pstart;
            }
            const reduce_rows = if (k <= n) n - k + 1 else 0;
            const reduce_cost = reduce_rows * simp_nt * 4;
            if (update_work >= @max(simplicial_parallel_min_updates, reduce_cost)) {
                const J = SimpUpdateJob(IT, style, simd, pf);
                var job = J.Ctx{
                    .Lp = Lp,
                    .Li = Li,
                    .Lx = Lx,
                    .D = D,
                    .rowcols = rowcols,
                    .rowpos = rowpos,
                    .partials = simp_partials,
                    .stride = n + 1,
                    .k = k,
                    .q0 = q,
                    .qend = qend,
                    .n = n,
                    .nworkers = simp_nt,
                };
                spin_pool.current().?.run(.{ .ctx = @ptrCast(&job), .runFn = J.run });
                var w: usize = 0;
                while (w < simp_nt) : (w += 1) {
                    const px = simp_partials[w * (n + 1) ..];
                    var ii: usize = k;
                    while (ii <= n) : (ii += 1) {
                        x[ii] += px[ii];
                        px[ii] = 0;
                    }
                }
                parallel_done = true;
            }
        }
        while (q < qend) : (q += 1) {
            if (parallel_done) break;
            const col: usize = @intCast(rowcols[q]);
            if (col >= k) continue;
            // CholStyle: D[col] == 1, so c == L[k, col]. LdltStyle:
            // c = D[col] * conj(L[k, col]) (real values here).
            const pstart: usize = @intCast(rowpos[q]);
            const c = if (comptime style == .ldlt) D[col] * Lx[pstart] else Lx[pstart];
            const jend: usize = @intCast(Lp[col + 1]);
            if (opts.stats) |st| collectRangeStats(IT, Li, pstart, jend, st);
            switch (simd) {
                .none => updateScalar(IT, pf, Lx, Li, x, pstart, jend, c),
                .run4 => updateSimd(IT, pf, Lx, Li, x, pstart, jend, c),
            }
        }

        // Finalization. Cholesky: pivot d = sqrt(x[k]) with check/tol.
        // LDLT: D[k] = x[k], zero throws (Jabr `iszero(D[k])`), L is unit
        // lower and `tol` is not used.
        if (comptime style == .ldlt) {
            const dk = x[k];
            D[k] = dk;
            if (dk == 0.0) {
                if (opts.pivot_k) |pk| pk.* = @intCast(k);
                return error.SingularPivot;
            }
            switch (simd) {
                .none => finalizeScalar(IT, Lp, Li, Lx, x, k, 1.0, dk, 0.0),
                .run4 => finalizeSimd(IT, Lp, Li, Lx, x, k, 1.0, dk, 0.0),
            }
        } else {
            const r = x[k];
            var d: Real = undefined;
            if (r > 0) {
                d = @sqrt(r);
            } else if (opts.check) {
                if (opts.pivot_k) |pk| pk.* = @intCast(k);
                return error.NotPositiveDefinite;
            } else {
                d = @sqrt(@abs(r));
            }
            switch (simd) {
                .none => finalizeScalar(IT, Lp, Li, Lx, x, k, d, d, opts.tol),
                .run4 => finalizeSimd(IT, Lp, Li, Lx, x, k, d, d, opts.tol),
            }
        }
    }

    return .{
        .n = sym.n,
        .nnzL = @intCast(sym.Lp[n + 1] - 1),
        .Lp = Lp,
        .Li = Li,
        .Lx = Lx,
        .p = p,
        .colcount = colcount,
        .D = D,
        .style = style,
        .owned = bufs.owned,
        .arena = if (comptime workspace_only) null else if (bufs.pooled_factors) bufs.arena else null,
        .validated = true,
    };
}

// ---------------------------------------------------------------------------
// Benchmark vector + residual
// ---------------------------------------------------------------------------

/// Fill `x` with the deterministic benchmark vector: splitmix64 (seed
/// 0xC0FFEE), uniform in [-1, 1) (53 mantissa bits). Documented in DESIGN.md.
pub fn fillDeterministicX(x: []Real) void {
    fillDeterministicXSeeded(x, 0xC0FFEE);
}

/// `fillDeterministicX` with an explicit splitmix64 seed; the multi-RHS
/// harnesses use `0xC0FFEE + column` so each column has its own deterministic
/// exact solution while staying reproducible across engines.
pub fn fillDeterministicXSeeded(x: []Real, seed: u64) void {
    var state: u64 = seed;
    for (x) |*v| v.* = nextUniform11(&state);
}

fn nextUniform11(state: *u64) Real {
    state.* +%= 0x9E3779B97F4A7C15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z ^= z >> 31;
    const bits = z >> 11;
    return 2.0 * @as(Real, @floatFromInt(bits)) / 9007199254740992.0 - 1.0;
}

/// `‖A x − L Lᵀ x‖₂ / ‖A x‖₂` for a dense `x` (length n). Two sparse passes
/// (Lᵀ then L) into a single accumulator; `L Lᵀ` is never formed.
pub fn residual(
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    f: *const AnyFactor,
    x: []const Real,
) !Real {
    return switch (f.*) {
        .scalar => |sf| residualTyped(Index, allocator, mat, &sf, x),
        .u32 => |nf| residualTyped(IndexT(.u32), allocator, mat, &nf, x),
    };
}

fn residualTyped(
    comptime IT: type,
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    f: *const FactorType(IT),
    x: []const Real,
) !Real {
    const n = try toUsize(mat.n);
    if (x.len != n) return error.BadVector;
    if (f.n != mat.n) return error.BadFactor;

    const ax = try allocator.alloc(Real, n);
    defer allocator.free(ax);
    const w = try allocator.alloc(Real, n);
    defer allocator.free(w);
    @memset(ax, 0);
    @memset(w, 0);

    // ax = A x (full symmetric CSC).
    var c: usize = 0;
    while (c < n) : (c += 1) {
        const xc = x[c];
        var p: usize = @intCast(mat.colptr[c] - 1);
        const end: usize = @intCast(mat.colptr[c + 1] - 1);
        while (p < end) : (p += 1) {
            const r: usize = @intCast(mat.rowval[p] - 1);
            ax[r] += mat.nzval[p] * xc;
        }
    }
    var nrm2: Real = 0;
    for (ax) |v| nrm2 += v * v;
    const nrm = @sqrt(nrm2);
    if (nrm == 0) return 0;

    // w = Lᵀ x: column c of L contributes L[r,c] * x[r] to w[c].
    c = 0;
    while (c < n) : (c += 1) {
        var p: usize = @intCast(f.Lp[c + 1]);
        const end: usize = @intCast(f.Lp[c + 2]);
        while (p < end) : (p += 1) {
            const r: usize = @intCast(f.Li[p] - 1);
            w[c] += f.Lx[p] * x[r];
        }
    }
    // LDLT: w = D (Lᵀ x); Cholesky leaves w unchanged (D == I).
    if (f.style == .ldlt) {
        c = 0;
        while (c < n) : (c += 1) w[c] *= f.D[c + 1];
    }

    // ax -= L w: column c of L contributes L[r,c] * w[c] to (L w)[r].
    c = 0;
    while (c < n) : (c += 1) {
        const wc = w[c];
        var p: usize = @intCast(f.Lp[c + 1]);
        const end: usize = @intCast(f.Lp[c + 2]);
        while (p < end) : (p += 1) {
            const r: usize = @intCast(f.Li[p] - 1);
            ax[r] -= f.Lx[p] * wc;
        }
    }
    var d2: Real = 0;
    for (ax) |v| d2 += v * v;
    return @sqrt(d2) / nrm;
}

// ---------------------------------------------------------------------------
// Triangular solves (`Direct/common/solve.jl::_solve_simplicial!`)
// ---------------------------------------------------------------------------

/// Error set shared by the solve entry points of every Cholesky/LDLᵀ backend.
pub const SolveError = error{
    /// RHS length (or matrix shape) disagrees with the factor dimension.
    DimensionMismatch,
    /// Empty RHS (length 0 or a zero-column batch).
    EmptyRhs,
    /// The RHS has norm zero; the solve would be trivially zero.
    ZeroRhsNorm,
    /// The RHS norm is not finite (NaN/Inf entries or overflow).
    BadRhsNorm,
    /// A zero/non-finite pivot makes the factor unsolvable.
    SingularFactor,
    /// The caller-provided scratch is shorter than the factor dimension.
    BadWorkspace,
    /// The factor arrays are structurally inconsistent.
    BadFactor,
    /// A factor dimension does not fit `usize`.
    SizeOverflow,
    /// Retained thread-local solve scratch allocation failed.
    OutOfMemory,
};

/// Reject dimension errors, empty batches and a zero/NaN/Inf RHS before a
/// kernel touches the factor. One vectorized pass, `O(n)`.
pub inline fn checkRhs(b: []const Real) SolveError!void {
    if (b.len == 0) return error.EmptyRhs;
    const V = @Vector(4, Real);
    var acc0: V = @splat(0.0);
    var acc1: V = @splat(0.0);
    var acc2: V = @splat(0.0);
    var acc3: V = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= b.len) : (i += 16) {
        const v0: V = b[i..][0..4].*;
        const v1: V = b[i + 4 ..][0..4].*;
        const v2: V = b[i + 8 ..][0..4].*;
        const v3: V = b[i + 12 ..][0..4].*;
        acc0 = @mulAdd(V, v0, v0, acc0);
        acc1 = @mulAdd(V, v1, v1, acc1);
        acc2 = @mulAdd(V, v2, v2, acc2);
        acc3 = @mulAdd(V, v3, v3, acc3);
    }
    while (i + 4 <= b.len) : (i += 4) {
        const v: V = b[i..][0..4].*;
        acc0 = @mulAdd(V, v, v, acc0);
    }
    const sumv = (acc0 + acc1) + (acc2 + acc3);
    var nrm2: Real = @reduce(.Add, sumv);
    while (i < b.len) : (i += 1) {
        const v = b[i];
        nrm2 += v * v;
    }
    // Any NaN or infinite input propagates into the squared norm, so the
    // finiteness check below covers per-element non-finite validation too.
    if (!std.math.isFinite(nrm2)) return error.BadRhsNorm;
    if (nrm2 == 0) return error.ZeroRhsNorm;
}

/// Retained thread-local solve workspace (1-based length n+1). Reused across
/// solves so the simplicial solve path performs no per-call heap allocation.
threadlocal var g_solve_work: []Real = &.{};

fn ensureSolveWork(need: usize) ?[]Real {
    if (g_solve_work.len < need) {
        const newcap = @max(need, @max(@as(usize, 64), 2 * g_solve_work.len));
        const next = @import("alloc.zig").smp.alloc(Real, newcap) catch return null;
        if (g_solve_work.len != 0) @import("alloc.zig").smp.free(g_solve_work);
        g_solve_work = next;
    }
    return g_solve_work[0..need];
}

/// `‖A x − L Lᵀ x‖`-style solve kernel for one RHS, in the the Julia recurrence
/// order (`_solve_simplicial!`): scatter `b[p]` into the retained permuted
/// scratch vector, forward substitution column by column (divide by pivot,
/// scatter strict-lower entries), optional `D` scaling for LDLᵀ, backward
/// gather, then un-permute into `x`. `work` has length >= n+1 and is indexed
/// 1-based; `b` and `x` may alias. `b`/`x` must already be checked
/// (`checkRhs`) and the factor valid (`checkFactorTyped`).
fn solveTyped(
    comptime IT: type,
    f: *const FactorType(IT),
    b: []const Real,
    x: []Real,
    work: []Real,
) SolveError!void {
    const n: usize = @intCast(f.n);
    const Lp = f.Lp;
    const Li = f.Li;
    const Lx = f.Lx;
    const p = f.p;

    // Permute RHS into the 1-based working vector, prefetching the gathered
    // RHS lines a few entries ahead (beneficial after a cold-cache boundary).
    var j: usize = 1;
    while (j <= n) : (j += 1) work[j] = b[@intCast(p[j] - 1)];

    // Forward substitution: L y = b[p] (unit diagonal for LDLᵀ). Uses the
    // contiguous-run vector update kernel shared with the factorization.
    j = 1;
    while (j <= n) : (j += 1) {
        const lp: usize = @intCast(Lp[j]);
        if (f.style == .chol) {
            const d = Lx[lp];
            if (!(d > 0) or !std.math.isFinite(d)) return error.SingularFactor;
            work[j] /= d;
        }
        const yj = work[j];
        const qend: usize = @intCast(Lp[j + 1]);
        if (lp + 1 < qend) {
            var q: usize = lp + 1;
            while (q < qend) : (q += 1) {
                const ii: usize = @intCast(Li[q]);
                work[ii] = @mulAdd(Real, -Lx[q], yj, work[ii]);
            }
        }
    }

    // LDLᵀ: z = D⁻¹ y (D is unit for Cholesky, so this is a no-op then).
    if (f.style == .ldlt) {
        const V = @Vector(4, Real);
        j = 1;
        while (j + 3 <= n) : (j += 4) {
            const wv: V = work[j..][0..4].*;
            const dv: V = f.D[j..][0..4].*;
            work[j..][0..4].* = wv / dv;
        }
        while (j <= n) : (j += 1) work[j] /= f.D[j];
    }

    // Backward substitution: Lᵀ x = y (gather form, ancestors first).
    var jr: usize = n;
    while (jr >= 1) : (jr -= 1) {
        const lp: usize = @intCast(Lp[jr]);
        const qend: usize = @intCast(Lp[jr + 1]);
        const s = if (lp + 1 < qend) solveBackwardDot(IT, Lx, Li, work, lp + 1, qend) else 0;
        if (f.style == .ldlt) {
            work[jr] -= s;
        } else {
            work[jr] = (work[jr] - s) / Lx[lp];
        }
    }

    // Un-permute back into the original ordering.
    j = 1;
    while (j <= n) : (j += 1) x[@intCast(p[j] - 1)] = work[j];
}

/// Thread-local reusable permutation stamp for O(n) factor validation. A
/// monotonically increasing epoch avoids clearing the buffer every solve and
/// avoids any heap allocation on the solve hot path.
threadlocal var g_solve_perm_stamp: []u32 = &.{};
threadlocal var g_solve_perm_epoch: u32 = 0;

fn ensurePermStamp(need: usize) ?[]u32 {
    if (g_solve_perm_stamp.len < need) {
        const newcap = @max(need, @max(@as(usize, 64), 2 * g_solve_perm_stamp.len));
        const next = @import("alloc.zig").smp.alloc(u32, newcap) catch return null;
        @memset(next, 0);
        if (g_solve_perm_stamp.len != 0) @import("alloc.zig").smp.free(g_solve_perm_stamp);
        g_solve_perm_stamp = next;
        g_solve_perm_epoch = 0;
    }
    return g_solve_perm_stamp[0..need];
}

fn nextPermEpoch(stamp: []u32) u32 {
    g_solve_perm_epoch +%= 1;
    if (g_solve_perm_epoch == 0) {
        @memset(stamp, 0);
        g_solve_perm_epoch = 1;
    }
    return g_solve_perm_epoch;
}

/// O(n) factor validation: permutation is checked against a retained
/// thread-local stamp (no heap allocation per solve), column headers are
/// checked monotone/in-bounds, and every diagonal pivot is checked for
/// singular/non-finite values. The O(nnz) element-bound scan is intentionally
/// omitted: factors produced by `factorize` have valid Li entries by
/// construction, while all solve-time error semantics (DimensionMismatch,
/// ZeroRhsNorm, BadRhsNorm, SingularFactor, BadWorkspace, and metadata
/// BadFactor checks) are preserved.
fn checkFactorTyped(comptime IT: type, f: *const FactorType(IT)) SolveError!void {
    if (f.n == 0) return error.EmptyRhs;
    const n = toUsize(f.n) catch return error.SizeOverflow;
    if (f.Lp.len < n + 2 or f.Li.len < 1 or f.Lx.len < 1 or f.p.len < n + 1)
        return error.BadFactor;
    if (f.Li.len != f.Lx.len) return error.BadFactor;
    if (f.Lp[0] != 0 or f.Lp[1] != 1) return error.BadFactor;
    if (f.style == .ldlt and f.D.len < n + 1) return error.BadFactor;

    const stamp = ensurePermStamp(n + 1) orelse return error.BadFactor;
    const epoch = nextPermEpoch(stamp);
    const ni: Index = std.math.cast(Index, n) orelse return error.SizeOverflow;
    // One fused O(n) pass over the permutation and column headers. Pivot
    // values are validated inside solveTyped as each pivot is read, avoiding a
    // separate cache-cold diagonal-line gather before the solve.
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const pv = f.p[j];
        if (pv < 1 or pv > ni) return error.BadFactor;
        const pi: usize = @intCast(pv);
        if (stamp[pi] == epoch) return error.BadFactor;
        stamp[pi] = epoch;

        const s = toUsize(f.Lp[j]) catch return error.BadFactor;
        const e = toUsize(f.Lp[j + 1]) catch return error.BadFactor;
        if (s < 1 or e <= s or e > f.Li.len) return error.BadFactor;
        if (j == 1 and s != 1) return error.BadFactor;
        if (f.style == .ldlt) {
            const dj = f.D[j];
            if (dj == 0 or !std.math.isFinite(dj)) return error.SingularFactor;
        }
    }
}

inline fn gatherValidated(
    comptime IT: type,
    comptime small_bits: bool,
    f: *const FactorType(IT),
    b: []const Real,
    work: []Real,
    bits: ?[]u64,
    is_identity: *bool,
) SolveError!void {
    const n: usize = @intCast(f.n);
    const ni: Index = std.math.cast(Index, n) orelse return error.SizeOverflow;
    const p = f.p;
    is_identity.* = true;
    if (comptime small_bits) {
        const bset = bits.?;
        @memset(bset, 0);
        var j: usize = 1;
        while (j <= n) : (j += 1) {
            const pv = p[j];
            if (pv != @as(Index, @intCast(j))) is_identity.* = false;
            if (pv < 1 or pv > ni) return error.BadFactor;
            const pi: usize = @intCast(pv);
            const word = pi >> 6;
            const mask = @as(u64, 1) << @intCast(pi & 63);
            if ((bset[word] & mask) != 0) return error.BadFactor;
            bset[word] |= mask;
            work[j] = b[@intCast(pv - 1)];
        }
    } else {
        const stamp = ensurePermStamp(n + 1) orelse return error.BadFactor;
        const epoch = nextPermEpoch(stamp);
        var j: usize = 1;
        while (j <= n) : (j += 1) {
            const pv = p[j];
            if (pv != @as(Index, @intCast(j))) is_identity.* = false;
            if (pv < 1 or pv > ni) return error.BadFactor;
            const pi: usize = @intCast(pv);
            if (stamp[pi] == epoch) return error.BadFactor;
            stamp[pi] = epoch;
            work[j] = b[pi - 1];
        }
    }
}

/// Validation-free gather for internally produced factors; only the RHS
/// permutation gather and identity detection remain. Unrolled four-wide so
/// independent gathers overlap their memory latency.
inline fn gatherFast(
    comptime IT: type,
    f: *const FactorType(IT),
    b: []const Real,
    noalias work: []Real,
    n: usize,
    is_identity: *bool,
) void {
    const p = f.p;
    is_identity.* = true;
    var j: usize = 1;
    while (j + 3 <= n) : (j += 4) {
        if (p[j] != @as(Index, @intCast(j)) or
            p[j + 1] != @as(Index, @intCast(j + 1)) or
            p[j + 2] != @as(Index, @intCast(j + 2)) or
            p[j + 3] != @as(Index, @intCast(j + 3))) is_identity.* = false;
        work[j] = b[@intCast(p[j] - 1)];
        work[j + 1] = b[@intCast(p[j + 1] - 1)];
        work[j + 2] = b[@intCast(p[j + 2] - 1)];
        work[j + 3] = b[@intCast(p[j + 3] - 1)];
    }
    while (j <= n) : (j += 1) {
        const pv = p[j];
        if (pv != @as(Index, @intCast(j))) is_identity.* = false;
        work[j] = b[@intCast(pv - 1)];
    }
}

/// Single-RHS solve with factor/RHS validation fused into the gather and
/// factorization loops: permutation checks + RHS gather, vectorized RHS
/// validation on the warm work vector, column-header validation while walking
/// columns, and pivot checks as each pivot is read. On error, `x` is untouched
/// (only the scratch vector may be partially updated).
fn solveSingleTyped(
    comptime IT: type,
    f: *const FactorType(IT),
    b: []const Real,
    x: []Real,
    work: []Real,
    bits: ?[]u64,
) SolveError!void {
    const n = toUsize(f.n) catch return error.SizeOverflow;
    if (n == 0) return error.EmptyRhs;
    if (f.Lp.len < n + 2 or f.Li.len < 1 or f.Lx.len < 1 or f.p.len < n + 1)
        return error.BadFactor;
    if (f.Li.len != f.Lx.len) return error.BadFactor;
    if (f.Lp[0] != 0 or f.Lp[1] != 1) return error.BadFactor;
    if (f.style == .ldlt and f.D.len < n + 1) return error.BadFactor;
    const fast = f.validated;
    if (f.style == .ldlt) {
        if (fast) return solveSingleStyled(IT, true, true, f, b, x, work, bits, n);
        return solveSingleStyled(IT, true, false, f, b, x, work, bits, n);
    }
    if (fast) return solveSingleStyled(IT, false, true, f, b, x, work, bits, n);
    return solveSingleStyled(IT, false, false, f, b, x, work, bits, n);
}

noinline fn solveSingleStyled(
    comptime IT: type,
    comptime ldlt: bool,
    comptime validated: bool,
    f: *const FactorType(IT),
    b: []const Real,
    x: []Real,
    work: []Real,
    bits: ?[]u64,
    n: usize,
) SolveError!void {
    var identity_perm = false;
    if (comptime validated) {
        gatherFast(IT, f, b, work, n, &identity_perm);
    } else if (bits) |bset| {
        try gatherValidated(IT, true, f, b, work, bset, &identity_perm);
    } else {
        try gatherValidated(IT, false, f, b, work, null, &identity_perm);
    }
    try checkRhs(work[1 .. n + 1]);
    const p = f.p;
    const Lp = f.Lp;
    const Li = f.Li;
    const Lx = f.Lx;
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const lp: usize = if (comptime validated)
            @intCast(Lp[j])
        else
            toUsize(Lp[j]) catch return error.BadFactor;
        const qend: usize = if (comptime validated)
            @intCast(Lp[j + 1])
        else
            toUsize(Lp[j + 1]) catch return error.BadFactor;
        if (comptime !validated) {
            if (lp < 1 or qend <= lp or qend > Li.len) return error.BadFactor;
            if (j == 1 and lp != 1) return error.BadFactor;
        }
        if (comptime !ldlt) {
            const d = Lx[lp];
            if (!(d > 0) or !std.math.isFinite(d)) return error.SingularFactor;
            work[j] /= d;
        }
        const yj = work[j];
        const q0: usize = lp + 1;
        const cnt = qend - q0;
        var used_contig = false;
        if (cnt >= 8) {
            const first: usize = @intCast(Li[q0]);
            const last: usize = @intCast(Li[qend - 1]);
            if (last - first == cnt - 1) {
                solveContigAxpy(work[first .. first + cnt], Lx[q0..qend], yj);
                used_contig = true;
            }
        }
        if (!used_contig) {
            var q: usize = q0;
            while (q < qend) : (q += 1) {
                const ii: usize = @intCast(Li[q]);
                work[ii] = @mulAdd(Real, -Lx[q], yj, work[ii]);
            }
        }
    }

    if (comptime ldlt) {
        const D = f.D;
        const V = @Vector(4, Real);
        const infv: V = @splat(std.math.inf(Real));
        const zerov: V = @splat(0.0);
        j = 1;
        while (j + 3 <= n) : (j += 4) {
            const dv: V = D[j..][0..4].*;
            if (!@reduce(.And, @abs(dv) < infv) or !@reduce(.And, dv != zerov))
                return error.SingularFactor;
            const wv: V = work[j..][0..4].*;
            work[j..][0..4].* = wv / dv;
        }
        while (j <= n) : (j += 1) {
            const dj = D[j];
            if (dj == 0 or !std.math.isFinite(dj)) return error.SingularFactor;
            work[j] /= dj;
        }
    }

    // Every column header and the Cholesky pivots were validated during the
    // forward pass, so the backward pass only needs the values.
    var jr: usize = n;
    while (jr >= 1) : (jr -= 1) {
        const lp: usize = @intCast(Lp[jr]);
        const qend: usize = @intCast(Lp[jr + 1]);
        const q0 = lp + 1;
        var s: Real = 0;
        if (q0 < qend) {
            const cnt = qend - q0;
            var used_contig = false;
            if (cnt >= 8) {
                const first: usize = @intCast(Li[q0]);
                const last: usize = @intCast(Li[qend - 1]);
                if (last - first == cnt - 1) {
                    s = solveContigDot(Lx[q0..qend], work[first .. first + cnt]);
                    used_contig = true;
                }
            }
            if (!used_contig) s = solveBackwardDot(IT, Lx, Li, work, q0, qend);
        }
        if (comptime ldlt) {
            work[jr] -= s;
        } else {
            work[jr] = (work[jr] - s) / Lx[lp];
        }
    }

    if (identity_perm) {
        j = 1;
        while (j <= n) : (j += 1) x[j - 1] = work[j];
    } else {
        j = 1;
        while (j <= n) : (j += 1) x[@intCast(p[j] - 1)] = work[j];
    }
}

noinline fn solveSingleCapped(
    comptime cap: usize,
    comptime words: usize,
    f: *const AnyFactor,
    b: []const Real,
    x: []Real,
    n: usize,
) SolveError!void {
    var work: [cap]Real = undefined;
    work[0] = 0;
    var bits: [words]u64 = undefined;
    switch (f.*) {
        .scalar => |*sf| try solveSingleTyped(Index, sf, b, x, work[0 .. n + 1], bits[0..words]),
        .u32 => |*nf| try solveSingleTyped(IndexT(.u32), nf, b, x, work[0 .. n + 1], bits[0..words]),
    }
}

/// In-place single-RHS solve `x = A \ b` for the tagged simplicial factor.
/// `x` must have length `n`; `b` and `x` may alias. No allocation.
pub fn solveInto(f: *const AnyFactor, b: []const Real, x: []Real) SolveError!void {
    const n = try toUsize(f.n());
    if (b.len != n or x.len != n) return error.DimensionMismatch;
    if (n <= 511) return solveSingleCapped(512, 8, f, b, x, n);
    if (n <= 1023) return solveSingleCapped(1024, 16, f, b, x, n);
    if (n <= 8191) return solveSingleCapped(8192, 128, f, b, x, n);
    const work = ensureSolveWork(n + 1) orelse return error.OutOfMemory;
    switch (f.*) {
        .scalar => |*sf| try solveSingleTyped(Index, sf, b, x, work, null),
        .u32 => |*nf| try solveSingleTyped(IndexT(.u32), nf, b, x, work, null),
    }
}

/// In-place multi-RHS solve for a column-major `n × ncols` RHS batch.
/// `b` and `x` must have length `n*ncols`; columns may alias.
pub fn solveManyInto(
    f: *const AnyFactor,
    b: []const Real,
    ncols: usize,
    x: []Real,
) SolveError!void {
    if (ncols == 0) return error.EmptyRhs;
    const n = try toUsize(f.n());
    if (b.len != n * ncols or x.len != n * ncols) return error.DimensionMismatch;
    if (ncols == 1) {
        if (n <= 511) return solveSingleCapped(512, 8, f, b, x, n);
        if (n <= 1023) return solveSingleCapped(1024, 16, f, b, x, n);
        if (n <= 8191) return solveSingleCapped(8192, 128, f, b, x, n);
        const work = ensureSolveWork(n + 1) orelse return error.OutOfMemory;
        switch (f.*) {
            .scalar => |*sf| try solveSingleTyped(Index, sf, b, x, work, null),
            .u32 => |*nf| try solveSingleTyped(IndexT(.u32), nf, b, x, work, null),
        }
        return;
    }
    const work = ensureSolveWork(n + 1) orelse return error.OutOfMemory;
    switch (f.*) {
        .scalar => |*sf| {
            try checkFactorTyped(Index, sf);
            var c: usize = 0;
            while (c < ncols) : (c += 1) {
                const bc = b[c * n .. (c + 1) * n];
                try checkRhs(bc);
                try solveTyped(Index, sf, bc, x[c * n .. (c + 1) * n], work);
            }
        },
        .u32 => |*nf| {
            try checkFactorTyped(IndexT(.u32), nf);
            var c: usize = 0;
            while (c < ncols) : (c += 1) {
                const bc = b[c * n .. (c + 1) * n];
                try checkRhs(bc);
                try solveTyped(IndexT(.u32), nf, bc, x[c * n .. (c + 1) * n], work);
            }
        },
    }
}

/// Allocating single-RHS convenience wrapper (`F \ b`); the caller owns the
/// returned vector.
pub fn solve(f: *const AnyFactor, allocator: std.mem.Allocator, b: []const Real) ![]Real {
    const n = try toUsize(f.n());
    if (b.len != n) return error.DimensionMismatch;
    const x = try allocator.alloc(Real, n);
    errdefer allocator.free(x);
    try solveInto(f, b, x);
    return x;
}

/// Allocating multi-RHS convenience wrapper; returns a column-major
/// `n × ncols` matrix the caller owns.
pub fn solveMany(
    f: *const AnyFactor,
    allocator: std.mem.Allocator,
    b: []const Real,
    ncols: usize,
) ![]Real {
    if (ncols == 0) return error.EmptyRhs;
    const n = try toUsize(f.n());
    if (b.len != n * ncols) return error.DimensionMismatch;
    const x = try allocator.alloc(Real, n * ncols);
    errdefer allocator.free(x);
    try solveManyInto(f, b, ncols, x);
    return x;
}

// ---------------------------------------------------------------------------
// Dump
// ---------------------------------------------------------------------------

/// Write `L` (and the permutation) to
/// `<prefix>.colptr.<isuf>`, `<prefix>.rowval.<isuf>`, `<prefix>.nzval.<rsuf>`,
/// `<prefix>.perm.<isuf>` as little-endian 0-based arrays (suffixes follow the
/// configured `types.Index`/`types.Real` width, so the default build keeps the
/// historical `.u64`/`.f64` names). Parent directories of `prefix` are created.
pub fn dumpFactor(
    f: *const AnyFactor,
    io: std.Io,
    allocator: std.mem.Allocator,
    prefix: []const u8,
) !void {
    return switch (f.*) {
        .scalar => |sf| dumpFactorTyped(Index, &sf, io, allocator, prefix),
        .u32 => |nf| dumpFactorTyped(IndexT(.u32), &nf, io, allocator, prefix),
    };
}

fn dumpFactorTyped(
    comptime IT: type,
    f: *const FactorType(IT),
    io: std.Io,
    allocator: std.mem.Allocator,
    prefix: []const u8,
) !void {
    const n = try toUsize(f.n);
    const nnz = try toUsize(f.nnzL);
    const cwd = std.Io.Dir.cwd();
    var pathbuf: [1024]u8 = undefined;

    if (std.fs.path.dirname(prefix)) |dir| {
        if (dir.len > 0) try cwd.createDirPath(io, dir);
    }

    const isuf = types.index_suffix;
    const rsuf = types.real_suffix;
    const tmp = try allocator.alloc(Index, @max(n + 1, nnz));
    defer allocator.free(tmp);

    var j: usize = 1;
    while (j <= n + 1) : (j += 1) tmp[j - 1] = @intCast(f.Lp[j] - 1);
    try io_helpers.writeInts(Index, io, cwd, try std.fmt.bufPrint(&pathbuf, "{s}.colptr.{s}", .{ prefix, isuf }), tmp[0 .. n + 1]);

    j = 1;
    while (j <= nnz) : (j += 1) tmp[j - 1] = @intCast(f.Li[j] - 1);
    try io_helpers.writeInts(Index, io, cwd, try std.fmt.bufPrint(&pathbuf, "{s}.rowval.{s}", .{ prefix, isuf }), tmp[0..nnz]);

    try io_helpers.writeReals(Real, io, cwd, try std.fmt.bufPrint(&pathbuf, "{s}.nzval.{s}", .{ prefix, rsuf }), f.Lx[1 .. nnz + 1]);

    j = 1;
    while (j <= n) : (j += 1) tmp[j - 1] = @intCast(f.p[j] - 1);
    try io_helpers.writeInts(Index, io, cwd, try std.fmt.bufPrint(&pathbuf, "{s}.perm.{s}", .{ prefix, isuf }), tmp[0..n]);

    // LDLT additionally dumps its diagonal (0-based, n entries).
    if (f.style == .ldlt) {
        try io_helpers.writeReals(Real, io, cwd, try std.fmt.bufPrint(&pathbuf, "{s}.d.{s}", .{ prefix, rsuf }), f.D[1 .. n + 1]);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

/// Bit pattern of a configured real value (32-bit words for f32 builds).
const RealBits = if (types.is_real32) u32 else u64;
fn realBits(x: Real) RealBits {
    return @bitCast(x);
}

/// Value-comparison bound for tests: an f64 build uses the exact bound, an f32
/// build widens it to a safe floor for single-precision round-off.
fn approxTol(comptime x: f64) Real {
    if (comptime types.is_real32) return @floatCast(@max(x * 1e5, 1e-4));
    return @floatCast(x);
}

/// Residual-growth ratio for the "perturbation is visible" checks: the f64
/// build demands a huge factor, the f32 build only a clear one.
const growth_ratio: Real = if (types.is_real32) 1e2 else 1e6;

fn buildCsc2(allocator: std.mem.Allocator, a00: Real, a01: Real, a11: Real) !matrices.Mat {
    const colptr = try allocator.alloc(Index, 3);
    errdefer allocator.free(colptr);
    const rowval = try allocator.alloc(Index, 4);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(Real, 4);
    errdefer allocator.free(nzval);
    @memcpy(colptr, &[_]Index{ 1, 3, 5 });
    @memcpy(rowval, &[_]Index{ 1, 2, 1, 2 });
    @memcpy(nzval, &[_]Real{ a00, a01, a01, a11 });
    return .{ .dim = 0, .N = 0, .n = 2, .nnz = 4, .colptr = colptr, .rowval = rowval, .nzval = nzval };
}

fn cscValue(mat: *const matrices.Mat, r0: usize, c0: usize) Real {
    const row: Index = @intCast(r0 + 1);
    var p: usize = @intCast(mat.colptr[c0] - 1);
    const end: usize = @intCast(mat.colptr[c0 + 1] - 1);
    while (p < end) : (p += 1) {
        if (mat.rowval[p] == row) return mat.nzval[p];
    }
    return 0;
}

/// max|A − L Lᵀ| / max|A| by explicitly densifying both (small n).
fn denseMaxRelErr(
    comptime IT: type,
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    f: *const FactorType(IT),
) !Real {
    const n = try toUsize(mat.n);
    const L = try allocator.alloc(Real, n * n);
    defer allocator.free(L);
    @memset(L, 0);
    var c: usize = 0;
    while (c < n) : (c += 1) {
        var p: usize = @intCast(f.Lp[c + 1]);
        const end: usize = @intCast(f.Lp[c + 2]);
        while (p < end) : (p += 1) {
            const r: usize = @intCast(f.Li[p] - 1);
            L[r * n + c] = f.Lx[p];
        }
    }

    var max_a: Real = 0;
    var max_d: Real = 0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var s: Real = 0;
            var k: usize = 0;
            while (k < n) : (k += 1) s += L[i * n + k] * L[j * n + k];
            const a = cscValue(mat, i, j);
            max_a = @max(max_a, @abs(a));
            max_d = @max(max_d, @abs(a - s));
        }
    }
    return max_d / max_a;
}

fn countNonzero(f: *const AnyFactor) usize {
    const lx: []Real = switch (f.*) {
        .scalar => |sf| sf.Lx,
        .u32 => |nf| nf.Lx,
    };
    var count: usize = 0;
    for (lx[1..]) |v| {
        if (v != 0) count += 1;
    }
    return count;
}

test "chol: 2x2 SPD dense residual" {
    const allocator = testing.allocator;
    var m = try buildCsc2(allocator, 4, 1, 4);
    defer m.deinit(allocator);

    var sym = try symbolic.symbolic(allocator, &m);
    defer sym.deinit(allocator);
    var f = try factorizeTyped(.chol, Index, .none, .off, false, false, allocator, &m, &sym, .{});
    defer f.deinit(allocator);

    try testing.expectEqual(@as(u64, 3), f.nnzL); // 2x2 lower triangle incl. diagonal
    try testing.expect(try denseMaxRelErr(Index, allocator, &m, &f) < approxTol(1e-14));
}

test "chol: 3x3 5-point grid dense residual" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 3);
    defer m.deinit(allocator);

    var sym = try symbolic.symbolic(allocator, &m);
    defer sym.deinit(allocator);
    var f = try factorizeTyped(.chol, Index, .none, .off, false, false, allocator, &m, &sym, .{});
    defer f.deinit(allocator);

    try testing.expectEqual(@as(u64, 29), f.nnzL); // matches symbolic colcount sum
    try testing.expect(try denseMaxRelErr(Index, allocator, &m, &f) < approxTol(1e-14));
}

test "chol: non-SPD pivot reports the column" {
    const allocator = testing.allocator;
    var m = try buildCsc2(allocator, 1, 2, 1); // eigenvalues 3, -1
    defer m.deinit(allocator);

    var sym = try symbolic.symbolic(allocator, &m);
    defer sym.deinit(allocator);

    var pk: u64 = 0;
    const result = factorize(allocator, &m, &sym, .{ .check = true, .pivot_k = &pk });
    try testing.expectError(error.NotPositiveDefinite, result);
    try testing.expectEqual(@as(u64, 2), pk);

    // check=false completes with sqrt(abs(r)) instead of failing.
    var f = try factorize(allocator, &m, &sym, .{ .check = false });
    defer f.deinit(allocator);
    try testing.expectEqual(@as(u64, 3), f.nnzL());
}

test "chol: incomplete threshold drops values but keeps the pattern" {
    const allocator = testing.allocator;
    var m = try buildCsc2(allocator, 1, 0.01, 1);
    defer m.deinit(allocator);

    var sym = try symbolic.symbolic(allocator, &m);
    defer sym.deinit(allocator);

    var exact = try factorize(allocator, &m, &sym, .{});
    defer exact.deinit(allocator);
    var ict = try factorize(allocator, &m, &sym, .{ .tol = 0.5 });
    defer ict.deinit(allocator);

    try testing.expectEqualSlices(Index, exact.scalar.Lp, ict.scalar.Lp);
    try testing.expectEqualSlices(Index, exact.scalar.Li, ict.scalar.Li);
    try testing.expect(countNonzero(&ict) < countNonzero(&exact));
    try testing.expectEqual(@as(usize, 2), countNonzero(&ict)); // diagonal only
}

test "chol: narrow/simd variants are bitwise identical to scalar" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 3);
    defer m.deinit(allocator);

    var sym = try symbolic.symbolic(allocator, &m);
    defer sym.deinit(allocator);

    var fw = try factorize(allocator, &m, &sym, .{ .variant = .scalar });
    defer fw.deinit(allocator);
    try testing.expect(std.meta.activeTag(fw) == .scalar);

    for ([_]Variant{ .u32, .u32pf, .simd }) |variant| {
        var fx = try factorize(allocator, &m, &sym, .{ .variant = variant });
        defer fx.deinit(allocator);
        try testing.expect(std.meta.activeTag(fx) == .u32);
        try testing.expectEqual(fw.nnzL(), fx.nnzL());
        try testing.expectEqual(fw.scalar.Lp.len, fx.u32.Lp.len);
        for (fw.scalar.Lp, fx.u32.Lp) |a, b| try testing.expectEqual(a, @as(Index, @intCast(b)));
        for (fw.scalar.Li, fx.u32.Li) |a, b| try testing.expectEqual(a, @as(Index, @intCast(b)));
        try testing.expectEqual(fw.scalar.Lx.len, fx.u32.Lx.len);
        for (fw.scalar.Lx, fx.u32.Lx) |a, b| {
            try testing.expectEqual(realBits(a), realBits(b));
        }
    }
}

test "chol: adaptive kernel selection uses run length and stays bitwise" {
    const allocator = testing.allocator;
    // Pure rule: scalar band is [1.5, 4.5); run4 is the status quo outside.
    try testing.expect(preferRun4Avg(1.0));
    try testing.expect(!preferRun4Avg(2.5));
    try testing.expect(!preferRun4Avg(4.49));
    try testing.expect(preferRun4Avg(4.5));
    try testing.expect(preferRun4Avg(63.0));
    // One-entry columns (lap2d N=1, avg run 1): status-quo run4.
    {
        var m = try matrices.buildLap2d(allocator, 1);
        defer m.deinit(allocator);
        var sym = try symbolic.symbolic(allocator, &m);
        defer sym.deinit(allocator);
        try testing.expectEqual(@as(u64, 1), sym.nruns);
        try testing.expect(preferRun4(&sym));
    }
    // Long contiguous columns (lap2d N=16 natural): run4 is selected.
    {
        var m = try matrices.buildLap2d(allocator, 16);
        defer m.deinit(allocator);
        var sym = try symbolic.symbolic(allocator, &m);
        defer sym.deinit(allocator);
        try testing.expect(averageRun(&sym) >= run4_min_avg_run);
        try testing.expect(preferRun4(&sym));
    }
    // Adaptive and forced-run4 factors are byte-identical on both classes
    // (N=4 natural sits in the scalar band, N=16 natural in the run4 band).
    var saw_scalar = false;
    var saw_run4 = false;
    for ([_]u64{ 1, 4, 16 }) |N| {
        var m = try matrices.buildLap2d(allocator, N);
        defer m.deinit(allocator);
        var sym = try symbolic.symbolic(allocator, &m);
        defer sym.deinit(allocator);
        if (preferRun4(&sym)) saw_run4 = true else saw_scalar = true;
        var fa = try factorize(allocator, &m, &sym, .{ .variant = .simd });
        defer fa.deinit(allocator);
        var ff = try factorize(allocator, &m, &sym, .{ .variant = .simd, .adaptive_kernel = false });
        defer ff.deinit(allocator);
        try testing.expectEqual(fa.nnzL(), ff.nnzL());
        for (fa.u32.Lp, ff.u32.Lp) |a, b| try testing.expectEqual(a, b);
        for (fa.u32.Li, ff.u32.Li) |a, b| try testing.expectEqual(a, b);
        for (fa.u32.Lx, ff.u32.Lx) |a, b| try testing.expectEqual(realBits(a), realBits(b));
    }
    try testing.expect(saw_scalar and saw_run4);
}

test "chol: narrow pattern reuse is bitwise identical and mismatch falls back" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 8);
    defer m.deinit(allocator);
    var sym = try symbolic.symbolic(allocator, &m);
    defer sym.deinit(allocator);

    var fa = try factorize(allocator, &m, &sym, .{ .variant = .simd });
    defer fa.deinit(allocator);

    var pat = try buildNarrowPattern(allocator, &sym);
    defer pat.deinit(allocator);
    var fp = try factorize(allocator, &m, &sym, .{ .variant = .simd, .pattern = &pat });
    defer fp.deinit(allocator);
    try testing.expectEqual(fa.nnzL(), fp.nnzL());
    for (fa.u32.Lp, fp.u32.Lp) |a, b| try testing.expectEqual(a, b);
    for (fa.u32.Li, fp.u32.Li) |a, b| try testing.expectEqual(a, b);
    for (fa.u32.Lx, fp.u32.Lx) |a, b| try testing.expectEqual(realBits(a), realBits(b));

    // A pattern for a different size is ignored (structure rebuilt).
    var small = try matrices.buildLap2d(allocator, 4);
    defer small.deinit(allocator);
    var ssym = try symbolic.symbolic(allocator, &small);
    defer ssym.deinit(allocator);
    var spat = try buildNarrowPattern(allocator, &ssym);
    defer spat.deinit(allocator);
    var fm = try factorize(allocator, &m, &sym, .{ .variant = .simd, .pattern = &spat });
    defer fm.deinit(allocator);
    for (fa.u32.Li, fm.u32.Li) |a, b| try testing.expectEqual(a, b);
    for (fa.u32.Lx, fm.u32.Lx) |a, b| try testing.expectEqual(realBits(a), realBits(b));
}

/// Largest lap2d case used by the workspace tests: N=3 -> n=9, nnzL=29
/// (hand-computed in the symbolic 2D-grid test).
const ws_max_n: usize = 9;
const ws_max_nnzL: usize = 29;

/// Stack-backed workspace with room for `lap2d N <= 3`; `forCase` slices the
/// backing arrays to exactly the lengths `Workspace.sizesFor` requires.
const StackWorkspace = struct {
    lp: [ws_max_n + 2]Index = undefined,
    li: [ws_max_nnzL + 1]Index = undefined,
    colcount: [ws_max_n + 1]Index = undefined,
    lx: [ws_max_nnzL + 1]Real = undefined,
    p: [ws_max_n + 1]Index = undefined,
    rowptr: [ws_max_n + 2]Index = undefined,
    rowcols: [ws_max_nnzL + 1]Index = undefined,
    rowpos: [ws_max_nnzL + 1]Index = undefined,
    fillptr: [ws_max_n + 2]Index = undefined,
    x: [ws_max_n + 1]Real = undefined,

    fn forCase(self: *StackWorkspace, n: u64, nnzL: u64) Workspace {
        const s = Workspace.sizesFor(n, nnzL);
        std.debug.assert(s.Lp <= self.lp.len and s.Li <= self.li.len and
            s.colcount <= self.colcount.len and s.Lx <= self.lx.len and
            s.p <= self.p.len and s.rowptr <= self.rowptr.len and
            s.rowcols <= self.rowcols.len and s.rowpos <= self.rowpos.len and
            s.fillptr <= self.fillptr.len and s.x <= self.x.len);
        return .{
            .Lp = self.lp[0..s.Lp],
            .Li = self.li[0..s.Li],
            .colcount = self.colcount[0..s.colcount],
            .Lx = self.lx[0..s.Lx],
            .p = self.p[0..s.p],
            .rowptr = self.rowptr[0..s.rowptr],
            .rowcols = self.rowcols[0..s.rowcols],
            .rowpos = self.rowpos[0..s.rowpos],
            .fillptr = self.fillptr[0..s.fillptr],
            .x = self.x[0..s.x],
        };
    }
};

test "chol: stack workspace matches heap factorization bitwise" {
    const allocator = testing.allocator;

    for ([_]u64{ 2, 3 }) |N| {
        var m = try matrices.buildLap2d(allocator, N);
        defer m.deinit(allocator);
        var sym = try symbolic.symbolic(allocator, &m);
        defer sym.deinit(allocator);

        const nnzL = sym.nnzSym();
        try testing.expect(nnzL <= ws_max_nnzL);
        try testing.expect(sym.n <= ws_max_n);

        // Heap reference.
        var heap = try factorize(allocator, &m, &sym, .{ .variant = .scalar });
        defer heap.deinit(allocator);
        try testing.expect(heap.scalar.owned);

        // Dirty stack workspace: `factorize` must rebuild the scratch and
        // zero `Lx`/`x` itself.
        var stack = StackWorkspace{};
        var ws = stack.forCase(sym.n, nnzL);
        @memset(ws.Lx, 1e300);
        @memset(ws.x, -1e300);
        @memset(ws.rowptr, 0xAA);
        @memset(ws.rowcols, 0xAA);
        @memset(ws.rowpos, 0xAA);
        @memset(ws.fillptr, 0xAA);

        var borrowed = try factorize(allocator, &m, &sym, .{
            .variant = .scalar,
            .workspace = &ws,
        });
        defer borrowed.deinit(allocator); // borrowed: frees nothing
        try testing.expect(!borrowed.scalar.owned);

        try expectSameFactor(Index, Index, &heap.scalar, &borrowed.scalar);
        try testing.expectEqual(nnzL, borrowed.nnzL());

        const n: usize = @intCast(m.n);
        const x = try allocator.alloc(Real, n);
        defer allocator.free(x);
        fillDeterministicX(x);
        const r_heap = try residual(allocator, &m, &heap, x);
        const r_ws = try residual(allocator, &m, &borrowed, x);
        try testing.expectEqual(realBits(r_heap), realBits(r_ws));
    }
}

test "chol: .scalar workspace factorization makes zero allocator calls" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 3);
    defer m.deinit(allocator);
    var sym = try symbolic.symbolic(allocator, &m);
    defer sym.deinit(allocator);

    var stack = StackWorkspace{};
    var ws = stack.forCase(sym.n, sym.nnzSym());

    // fail_index = 0: the first `alloc` returns null, so any attempt to
    // allocate inside `factorize` fails the test outright.
    var failing = std.testing.FailingAllocator.init(allocator, .{ .fail_index = 0 });
    var f = try factorize(failing.allocator(), &m, &sym, .{
        .variant = .scalar,
        .workspace = &ws,
    });
    f.deinit(failing.allocator()); // borrowed -> frees nothing
    try testing.expectEqual(@as(usize, 0), failing.allocations);
    try testing.expectEqual(@as(usize, 0), failing.deallocations);
}

test "chol: workspace misuse returns BadWorkspace" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 2);
    defer m.deinit(allocator);
    var sym = try symbolic.symbolic(allocator, &m);
    defer sym.deinit(allocator);

    var stack = StackWorkspace{};
    var ws = stack.forCase(sym.n, sym.nnzSym());

    // The u32 variants reject a workspace instead of ignoring it.
    try testing.expectError(error.BadWorkspace, factorize(allocator, &m, &sym, .{
        .variant = .u32,
        .workspace = &ws,
    }));
    try testing.expectError(error.BadWorkspace, factorize(allocator, &m, &sym, .{
        .variant = .simd,
        .workspace = &ws,
    }));

    // A wrong slice length is rejected (here a short `Li`).
    var short = stack.forCase(sym.n, sym.nnzSym());
    short.Li = short.Li[0 .. short.Li.len - 1];
    try testing.expectError(error.BadWorkspace, factorize(allocator, &m, &sym, .{
        .variant = .scalar,
        .workspace = &short,
    }));

    // Factor arrays are borrowed even before any work: `deinit` must not free
    // the caller's buffers, and `owned` reports the borrowing.
    var good = try factorize(allocator, &m, &sym, .{ .workspace = &ws });
    try testing.expect(!good.scalar.owned);
    good.deinit(allocator);
}

test "chol: factorizeWorkspace is allocator-free and bit-identical" {
    const allocator = testing.allocator;

    for ([_]u64{ 2, 3 }) |N| {
        var m = try matrices.buildLap2d(allocator, N);
        defer m.deinit(allocator);
        var sym = try symbolic.symbolic(allocator, &m);
        defer sym.deinit(allocator);

        const nnzL = sym.nnzSym();
        try testing.expect(sym.n <= ws_max_n);
        try testing.expect(nnzL <= ws_max_nnzL);

        // Heap reference through the public multi-variant API.
        var heap = try factorize(allocator, &m, &sym, .{ .variant = .scalar });
        defer heap.deinit(allocator);
        try testing.expect(heap.scalar.owned);

        var stack = StackWorkspace{};
        var ws = stack.forCase(sym.n, nnzL);

        // fail_index = 0 makes the first allocation an error: any allocation
        // routed through this allocator fails the test. The workspace-only
        // entry point has no allocator parameter at all, so the counters must
        // also stay at zero (the structural guarantee, checked further by the
        // emitted-IR probe in the task notes).
        var failing = std.testing.FailingAllocator.init(allocator, .{ .fail_index = 0 });
        var borrowed = try factorizeWorkspace(&ws, &m, &sym, .{ .variant = .scalar });
        try testing.expect(!borrowed.owned);
        try expectSameFactor(Index, Index, &heap.scalar, &borrowed);
        try testing.expectEqual(nnzL, borrowed.nnzL);
        borrowed.deinit(failing.allocator()); // borrowed: frees nothing
        try testing.expectEqual(@as(usize, 0), failing.allocations);
        try testing.expectEqual(@as(usize, 0), failing.deallocations);

        // `opts.workspace` may alias the passed workspace, but not a
        // different one; non-`.scalar` variants and size mismatches error.
        var ws2 = stack.forCase(sym.n, nnzL);
        try testing.expectError(error.BadWorkspace, factorizeWorkspace(&ws, &m, &sym, .{ .workspace = &ws2 }));
        try testing.expectError(error.BadWorkspace, factorizeWorkspace(&ws, &m, &sym, .{ .variant = .u32 }));
        try testing.expectError(error.BadWorkspace, factorizeWorkspace(&ws, &m, &sym, .{ .variant = .simd }));
        var short = stack.forCase(sym.n, nnzL);
        short.Li = short.Li[0 .. short.Li.len - 1];
        try testing.expectError(error.BadWorkspace, factorizeWorkspace(&short, &m, &sym, .{}));

        // Aliasing `opts.workspace` with `ws` is accepted.
        borrowed = try factorizeWorkspace(&ws, &m, &sym, .{ .workspace = &ws });
        try testing.expect(!borrowed.owned);
    }
}

test "chol: Workspace.init allocates the sizesFor lengths" {
    const allocator = testing.allocator;
    var ws = try Workspace.init(allocator, 3, 5);
    defer ws.deinit(allocator);
    const s = Workspace.sizesFor(3, 5);
    try testing.expectEqual(s.Lp, ws.Lp.len);
    try testing.expectEqual(s.Li, ws.Li.len);
    try testing.expectEqual(s.colcount, ws.colcount.len);
    try testing.expectEqual(s.Lx, ws.Lx.len);
    try testing.expectEqual(s.p, ws.p.len);
    try testing.expectEqual(s.rowptr, ws.rowptr.len);
    try testing.expectEqual(s.rowcols, ws.rowcols.len);
    try testing.expectEqual(s.rowpos, ws.rowpos.len);
    try testing.expectEqual(s.fillptr, ws.fillptr.len);
    try testing.expectEqual(s.x, ws.x.len);
}

test "chol: update-run statistics are collected" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 3);
    defer m.deinit(allocator);

    var sym = try symbolic.symbolic(allocator, &m);
    defer sym.deinit(allocator);

    var st = Stats{};
    var f = try factorize(allocator, &m, &sym, .{ .stats = &st });
    defer f.deinit(allocator);

    try testing.expect(st.updates > 0);
    try testing.expect(st.updates_in_runs4 <= st.updates);
    try testing.expect(st.runs <= st.updates);
    try testing.expect(st.run_len_sum == st.updates);
}

test "chol: reduced elasticity matrices are SPD" {
    const allocator = testing.allocator;
    for ([_]matrices.Kind{ .elast3d, .elast2d }) |kind| {
        var m = try matrices.build(allocator, kind, 4);
        defer m.deinit(allocator);

        var sym = try symbolic.symbolic(allocator, &m);
        defer sym.deinit(allocator);
        var f = try factorize(allocator, &m, &sym, .{});
        defer f.deinit(allocator);

        const n: usize = @intCast(m.n);
        const x = try allocator.alloc(Real, n);
        defer allocator.free(x);
        fillDeterministicX(x);
        try testing.expect(try residual(allocator, &m, &f, x) < approxTol(1e-10));
    }
}

test "chol: lap2d9/randspd/arrow are SPD" {
    const allocator = testing.allocator;
    const specs = [_]struct { kind: matrices.Kind, N: u64 }{
        .{ .kind = .lap2d9, .N = 4 },
        .{ .kind = .randspd, .N = 64 },
        .{ .kind = .arrow, .N = 64 },
    };
    for (specs) |cs| {
        var m = try matrices.build(allocator, cs.kind, cs.N);
        defer m.deinit(allocator);
        var sym = try symbolic.symbolic(allocator, &m);
        defer sym.deinit(allocator);
        var f = try factorize(allocator, &m, &sym, .{});
        defer f.deinit(allocator);
        const n: usize = @intCast(m.n);
        const x = try allocator.alloc(Real, n);
        defer allocator.free(x);
        fillDeterministicX(x);
        try testing.expect(try residual(allocator, &m, &f, x) < approxTol(1e-10));
    }
}

test "chol: u32 overflow guard boundaries" {
    try testing.expect(narrowFits(1 << 20, 1 << 20, 1 << 20));
    try testing.expect(!narrowFits(std.math.maxInt(u32), 1, 1));
    try testing.expect(!narrowFits(1, std.math.maxInt(u32), 1));
    try testing.expect(!narrowFits(1, 1, std.math.maxInt(u32)));
}

// ---------------------------------------------------------------------------
// Additional factorization tests: closed forms, variants, permutations, error
// paths, residual sensitivity, randomized SPD sweep, factor invariants.
// ---------------------------------------------------------------------------

/// Value of L at 0-based (r0, c0), or null if structurally absent.
fn factorValue(comptime IT: type, f: *const FactorType(IT), r0: usize, c0: usize) ?Real {
    const row: IT = @intCast(r0 + 1);
    var p: usize = @intCast(f.Lp[c0 + 1]);
    const end: usize = @intCast(f.Lp[c0 + 2]);
    while (p < end) : (p += 1) {
        if (f.Li[p] == row) return f.Lx[p];
        if (f.Li[p] > row) return null;
    }
    return null;
}

/// Symmetric tridiagonal n=3 with diagonal 2 and off-diagonals -1.
fn buildTridiag3(allocator: std.mem.Allocator) !matrices.Mat {
    const colptr = try allocator.alloc(Index, 4);
    errdefer allocator.free(colptr);
    const rowval = try allocator.alloc(Index, 7);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(Real, 7);
    errdefer allocator.free(nzval);
    @memcpy(colptr, &[_]Index{ 1, 3, 6, 8 });
    @memcpy(rowval, &[_]Index{ 1, 2, 1, 2, 3, 2, 3 });
    @memcpy(nzval, &[_]Real{ 2, -1, -1, 2, -1, -1, 2 });
    return .{ .dim = 0, .N = 0, .n = 3, .nnz = 7, .colptr = colptr, .rowval = rowval, .nzval = nzval };
}

/// Diagonal matrix from `vals` (full CSC pattern).
fn buildDiag(allocator: std.mem.Allocator, vals: []const Real) !matrices.Mat {
    const n = vals.len;
    const colptr = try allocator.alloc(Index, n + 1);
    errdefer allocator.free(colptr);
    const rowval = try allocator.alloc(Index, n);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(Real, n);
    errdefer allocator.free(nzval);
    for (0..n) |i| {
        colptr[i] = @intCast(i + 1);
        rowval[i] = @intCast(i + 1);
        nzval[i] = vals[i];
    }
    colptr[n] = @intCast(n + 1);
    return .{ .dim = 0, .N = 0, .n = n, .nnz = n, .colptr = colptr, .rowval = rowval, .nzval = nzval };
}

const TestRng = struct {
    state: u64,

    fn next(self: *TestRng) u64 {
        self.state +%= 0x9E3779B97F4A7C15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        return z ^ (z >> 31);
    }

    fn uniform11(self: *TestRng) Real {
        const bits = self.next() >> 11;
        return 2.0 * @as(Real, @floatFromInt(bits)) / 9007199254740992.0 - 1.0;
    }
};

/// Random symmetric strictly diagonally dominant SPD matrix with the full
/// n x n pattern (n small; deterministic for a given seed).
fn buildRandomSpd(allocator: std.mem.Allocator, n: usize, seed: u64) !matrices.Mat {
    const dense = try allocator.alloc(Real, n * n);
    defer allocator.free(dense);
    var rng = TestRng{ .state = seed };
    for (0..n) |i| {
        for (0..n) |j| {
            if (j < i) continue;
            const v = rng.uniform11();
            dense[i * n + j] = v;
            dense[j * n + i] = v;
        }
    }
    for (0..n) |i| {
        var off: Real = 0;
        for (0..n) |j| {
            if (j != i) off += @abs(dense[i * n + j]);
        }
        dense[i * n + i] = 1.0 + off;
    }

    const nnz = n * n;
    const colptr = try allocator.alloc(Index, n + 1);
    errdefer allocator.free(colptr);
    const rowval = try allocator.alloc(Index, nnz);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(Real, nnz);
    errdefer allocator.free(nzval);
    for (0..n) |c| {
        colptr[c] = @intCast(c * n + 1);
        for (0..n) |r| {
            rowval[c * n + r] = @intCast(r + 1);
            nzval[c * n + r] = dense[r * n + c];
        }
    }
    colptr[n] = @intCast(nnz + 1);
    return .{
        .dim = 0,
        .N = n,
        .n = n,
        .nnz = nnz,
        .colptr = colptr,
        .rowval = rowval,
        .nzval = nzval,
    };
}

/// Byte-identical Lp/Li/Lx/p/colcount across two index types.
fn expectSameFactor(
    comptime A: type,
    comptime B: type,
    fa: *const FactorType(A),
    fb: *const FactorType(B),
) !void {
    try testing.expectEqual(fa.n, fb.n);
    try testing.expectEqual(fa.nnzL, fb.nnzL);
    try testing.expectEqual(fa.Lp.len, fb.Lp.len);
    for (fa.Lp, fb.Lp) |x, y| try testing.expectEqual(@as(u64, @intCast(x)), @as(u64, @intCast(y)));
    try testing.expectEqual(fa.Li.len, fb.Li.len);
    for (fa.Li, fb.Li) |x, y| try testing.expectEqual(@as(u64, @intCast(x)), @as(u64, @intCast(y)));
    try testing.expectEqual(fa.Lx.len, fb.Lx.len);
    for (fa.Lx, fb.Lx) |x, y| {
        try testing.expectEqual(realBits(x), realBits(y));
    }
    try testing.expectEqual(fa.p.len, fb.p.len);
    for (fa.p, fb.p) |x, y| try testing.expectEqual(x, y);
    try testing.expectEqual(fa.colcount.len, fb.colcount.len);
    for (fa.colcount, fb.colcount) |x, y| try testing.expectEqual(@as(u64, @intCast(x)), @as(u64, @intCast(y)));
    // D (LDLT only; both empty for Cholesky).
    try testing.expectEqual(fa.D.len, fb.D.len);
    for (fa.D, fb.D) |x, y| {
        try testing.expectEqual(realBits(x), realBits(y));
    }
}

fn anyFactorResidual(
    allocator: std.mem.Allocator,
    m: *const matrices.Mat,
    f: *const AnyFactor,
) !Real {
    const n: usize = @intCast(m.n);
    const x = try allocator.alloc(Real, n);
    defer allocator.free(x);
    fillDeterministicX(x);
    return residual(allocator, m, f, x);
}

/// Factor `m` with every variant and require byte-identical factors plus a
/// small residual for each.
fn expectVariantsMatch(
    allocator: std.mem.Allocator,
    m: *const matrices.Mat,
    sym: *const symbolic.Symbolic,
) !void {
    var fs = try factorize(allocator, m, sym, .{ .variant = .scalar });
    defer fs.deinit(allocator);
    try testing.expect(std.meta.activeTag(fs) == .scalar);
    try testing.expect(try anyFactorResidual(allocator, m, &fs) < approxTol(1e-13));

    inline for (.{ .u32, .u32pf, .simd }) |v| {
        var fx = try factorize(allocator, m, sym, .{ .variant = v });
        defer fx.deinit(allocator);
        try testing.expect(std.meta.activeTag(fx) == .u32);
        try expectSameFactor(Index, IndexT(.u32), &fs.scalar, &fx.u32);
        try testing.expect(try anyFactorResidual(allocator, m, &fx) < approxTol(1e-13));
    }

    // `.wide_simd` is the u64-index form of `.simd`: same kernel, wide storage.
    {
        var fx = try factorize(allocator, m, sym, .{ .variant = .wide_simd });
        defer fx.deinit(allocator);
        try testing.expect(std.meta.activeTag(fx) == .scalar);
        try expectSameFactor(Index, Index, &fs.scalar, &fx.scalar);
        try testing.expect(try anyFactorResidual(allocator, m, &fx) < approxTol(1e-13));
    }
}

/// Full structural invariants of a factor (1-based CSC with a dummy slot at 0).
fn expectFactorInvariants(comptime IT: type, f: *const FactorType(IT)) !void {
    try testing.expectEqual(@as(IT, 0), f.Lp[0]); // dummy slot
    try testing.expectEqual(@as(IT, 1), f.Lp[1]); // first real column starts at 1
    const n: usize = @intCast(f.n);
    try testing.expectEqual(@as(IT, 1) + @as(IT, @intCast(f.nnzL)), f.Lp[n + 1]);
    var total: u64 = 0;
    for (0..n) |c| {
        const lo: usize = @intCast(f.Lp[c + 1]);
        const hi: usize = @intCast(f.Lp[c + 2]);
        try testing.expect(lo < hi);
        var has_diag = false;
        var p = lo;
        while (p < hi) : (p += 1) {
            const row: usize = @intCast(f.Li[p]);
            try testing.expect(row >= c + 1 and row <= n);
            if (p > lo) try testing.expect(f.Li[p] > f.Li[p - 1]);
            if (row == c + 1) {
                has_diag = true;
                try testing.expect(f.Lx[p] > 0);
            }
        }
        try testing.expect(has_diag);
        total += hi - lo;
    }
    try testing.expectEqual(f.nnzL, @as(u64, @intCast(total)));
    var cc: u64 = 0;
    var j: usize = 1;
    while (j <= n) : (j += 1) cc += @as(u64, @intCast(f.colcount[j]));
    try testing.expectEqual(f.nnzL, cc);
}

test "chol: closed-form 2x2 and tridiagonal 3x3 factors" {
    const allocator = testing.allocator;

    // A = [[4,1],[1,3]] -> L = [[2,0],[0.5,sqrt(2.75)]]
    var m2 = try buildCsc2(allocator, 4, 1, 3);
    defer m2.deinit(allocator);
    var sym2 = try symbolic.symbolic(allocator, &m2);
    defer sym2.deinit(allocator);
    var f2 = try factorize(allocator, &m2, &sym2, .{});
    defer f2.deinit(allocator);
    try testing.expectEqual(@as(u64, 3), f2.nnzL());
    try testing.expectApproxEqAbs(@as(Real, 2.0), factorValue(Index, &f2.scalar, 0, 0).?, approxTol(1e-15));
    try testing.expectApproxEqAbs(@as(Real, 0.5), factorValue(Index, &f2.scalar, 1, 0).?, approxTol(1e-15));
    try testing.expectApproxEqAbs(@sqrt(2.75), factorValue(Index, &f2.scalar, 1, 1).?, approxTol(1e-15));

    // A = tridiag(-1, 2, -1): l00=sqrt(2), l10=-1/sqrt(2), l11=sqrt(1.5),
    // l21=-1/sqrt(1.5), l22=sqrt(4/3)
    var m3 = try buildTridiag3(allocator);
    defer m3.deinit(allocator);
    var sym3 = try symbolic.symbolic(allocator, &m3);
    defer sym3.deinit(allocator);
    var f3 = try factorize(allocator, &m3, &sym3, .{});
    defer f3.deinit(allocator);
    try testing.expectApproxEqAbs(@sqrt(2.0), factorValue(Index, &f3.scalar, 0, 0).?, approxTol(1e-15));
    try testing.expectApproxEqAbs(-1.0 / @sqrt(2.0), factorValue(Index, &f3.scalar, 1, 0).?, approxTol(1e-15));
    try testing.expectApproxEqAbs(@sqrt(1.5), factorValue(Index, &f3.scalar, 1, 1).?, approxTol(1e-15));
    try testing.expectApproxEqAbs(-1.0 / @sqrt(1.5), factorValue(Index, &f3.scalar, 2, 1).?, approxTol(1e-15));
    try testing.expectApproxEqAbs(@sqrt(4.0 / 3.0), factorValue(Index, &f3.scalar, 2, 2).?, approxTol(1e-15));
    try expectFactorInvariants(Index, &f3.scalar);
}

test "chol: all variants byte-identical on 4x4 grid and elasticity" {
    const allocator = testing.allocator;
    const cases = [_]struct { kind: matrices.Kind, N: u64 }{
        .{ .kind = .lap2d, .N = 4 },
        .{ .kind = .elast2d, .N = 4 },
        .{ .kind = .elast3d, .N = 4 },
    };
    for (cases) |cs| {
        var m = try matrices.build(allocator, cs.kind, cs.N);
        defer m.deinit(allocator);
        var sym = try symbolic.symbolic(allocator, &m);
        defer sym.deinit(allocator);
        try expectVariantsMatch(allocator, &m, &sym);
        var fs = try factorize(allocator, &m, &sym, .{ .variant = .scalar });
        defer fs.deinit(allocator);
        try expectFactorInvariants(Index, &fs.scalar);
    }
}

test "chol: permuted factorization via AMD factors A[p,p]" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 4);
    defer m.deinit(allocator);

    var perm = try amd.amd(allocator, &m);
    defer perm.deinit(allocator);
    var mp = try amd.permuteSym(allocator, &m, perm.p);
    defer mp.deinit(allocator);

    var sym = try symbolic.symbolic(allocator, &mp);
    defer sym.deinit(allocator);
    var f = try factorize(allocator, &mp, &sym, .{ .p = perm.p });
    defer f.deinit(allocator);

    // the factor records exactly the permutation it was given
    try testing.expect(std.mem.eql(Index, f.scalar.p, perm.p));
    // and factors the permuted matrix (not the original one)
    const n: usize = @intCast(mp.n);
    const x = try allocator.alloc(Real, n);
    defer allocator.free(x);
    fillDeterministicX(x);
    try testing.expect(try residual(allocator, &mp, &f, x) < approxTol(1e-12));
}

test "chol: error paths (later pivot, zero pivot, check=false)" {
    const allocator = testing.allocator;

    // indefinite diagonal: pivot fails at column 3
    var d3 = try buildDiag(allocator, &[_]Real{ 1.0, 1.0, -1.0 });
    defer d3.deinit(allocator);
    var sym3 = try symbolic.symbolic(allocator, &d3);
    defer sym3.deinit(allocator);
    var pk: u64 = 0;
    try testing.expectError(
        error.NotPositiveDefinite,
        factorize(allocator, &d3, &sym3, .{ .check = true, .pivot_k = &pk }),
    );
    try testing.expectEqual(@as(u64, 3), pk);

    // check=false completes on the same matrix (diagonal L: n entries)
    var f3 = try factorize(allocator, &d3, &sym3, .{ .check = false });
    defer f3.deinit(allocator);
    try testing.expectEqual(@as(u64, 3), f3.nnzL());

    // singular diagonal: zero pivot at column 2
    var z2 = try buildDiag(allocator, &[_]Real{ 1.0, 0.0 });
    defer z2.deinit(allocator);
    var symz = try symbolic.symbolic(allocator, &z2);
    defer symz.deinit(allocator);
    pk = 0;
    try testing.expectError(
        error.NotPositiveDefinite,
        factorize(allocator, &z2, &symz, .{ .check = true, .pivot_k = &pk }),
    );
    try testing.expectEqual(@as(u64, 2), pk);
}

test "chol: incomplete Cholesky grows the residual" {
    const allocator = testing.allocator;
    var m = try buildCsc2(allocator, 1, 0.01, 1);
    defer m.deinit(allocator);
    var sym = try symbolic.symbolic(allocator, &m);
    defer sym.deinit(allocator);

    var exact = try factorize(allocator, &m, &sym, .{});
    defer exact.deinit(allocator);
    var ict = try factorize(allocator, &m, &sym, .{ .tol = 0.5 });
    defer ict.deinit(allocator);

    const res_exact = try anyFactorResidual(allocator, &m, &exact);
    const res_ict = try anyFactorResidual(allocator, &m, &ict);
    try testing.expect(res_exact < approxTol(1e-13));
    try testing.expect(res_ict > 1e-3); // the dropped coupling is real
    try testing.expect(res_ict > growth_ratio * res_exact);
}

/// 1-based column of 1-based factor position `q`.
fn factorColumn(comptime IT: type, f: *const FactorType(IT), q: usize) usize {
    var c: usize = 0;
    while (c + 1 < f.Lp.len) : (c += 1) {
        if (f.Lp[c + 1] <= q and q <= f.Lp[c + 2] - 1) return c + 1;
    }
    return 0;
}

test "chol: residual detects a perturbed factor" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 3);
    defer m.deinit(allocator);
    var sym = try symbolic.symbolic(allocator, &m);
    defer sym.deinit(allocator);
    var f = try factorize(allocator, &m, &sym, .{ .variant = .scalar });
    defer f.deinit(allocator);

    const before = try anyFactorResidual(allocator, &m, &f);
    try testing.expect(before < approxTol(1e-13));

    // perturb one strictly off-diagonal entry of L
    var q: usize = f.scalar.Lx.len - 1;
    var found = false;
    while (q >= 1) : (q -= 1) {
        if (f.scalar.Li[q] != factorColumn(Index, &f.scalar, q)) {
            found = true;
            break;
        }
    }
    try testing.expect(found);
    f.scalar.Lx[q] += 0.05;

    const after = try anyFactorResidual(allocator, &m, &f);
    try testing.expect(after > 1e-6);
    try testing.expect(after > growth_ratio * before);
}

test "chol: randomized SPD sweep (deterministic, 20 seeds, n<=16)" {
    const allocator = testing.allocator;
    for (0..20) |k| {
        const n = 1 + (k % 16);
        const seed = 0x1234_5678_9ABC_DEF0 +% k;
        var m = try buildRandomSpd(allocator, n, seed);
        defer m.deinit(allocator);
        var sym = try symbolic.symbolic(allocator, &m);
        defer sym.deinit(allocator);
        var f = try factorize(allocator, &m, &sym, .{});
        defer f.deinit(allocator);

        try testing.expect(std.meta.activeTag(f) == .scalar);
        try expectFactorInvariants(Index, &f.scalar);
        const res = try anyFactorResidual(allocator, &m, &f);
        try testing.expect(res < approxTol(1e-12));

        // full variant cross-check on a subset (keeps the suite fast)
        if (k % 5 == 0) try expectVariantsMatch(allocator, &m, &sym);
    }
}

// ---------------------------------------------------------------------------
// LDLᵀ (Style.ldlt): closed forms, variants, permutations, singular pivots.
// ---------------------------------------------------------------------------

/// max|A − L D Lᵀ| / max|A| by explicitly densifying (small n).
fn denseMaxRelErrLdlt(
    comptime IT: type,
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    f: *const FactorType(IT),
) !Real {
    try testing.expectEqual(Style.ldlt, f.style);
    const n = try toUsize(mat.n);
    const L = try allocator.alloc(Real, n * n);
    defer allocator.free(L);
    @memset(L, 0);
    var c: usize = 0;
    while (c < n) : (c += 1) {
        var p: usize = @intCast(f.Lp[c + 1]);
        const end: usize = @intCast(f.Lp[c + 2]);
        while (p < end) : (p += 1) {
            const r: usize = @intCast(f.Li[p] - 1);
            L[r * n + c] = f.Lx[p];
        }
    }

    var max_a: Real = 0;
    var max_d: Real = 0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var s: Real = 0;
            var k: usize = 0;
            while (k < n) : (k += 1) {
                s = @mulAdd(Real, L[i * n + k] * f.D[k + 1], L[j * n + k], s);
            }
            const a = cscValue(mat, i, j);
            max_a = @max(max_a, @abs(a));
            max_d = @max(max_d, @abs(a - s));
        }
    }
    return max_d / max_a;
}

/// LDLT structural invariants: unit diagonal (bitwise 1.0), nonzero D, and
/// the shared CSC checks.
fn expectLdltInvariants(comptime IT: type, f: *const FactorType(IT)) !void {
    try expectFactorInvariants(IT, f);
    const n: usize = @intCast(f.n);
    try testing.expectEqual(@as(usize, n + 1), f.D.len);
    try testing.expectEqual(@as(Real, 0.0), f.D[0]);
    const one_bits = realBits(1.0);
    var c: usize = 0;
    while (c < n) : (c += 1) {
        const diag = factorValue(IT, f, c, c).?;
        try testing.expectEqual(one_bits, realBits(diag));
        try testing.expect(f.D[c + 1] != 0.0);
    }
}

/// Factor `m` with every variant in the LDLT style and require byte-identical
/// factors plus a small residual for each.
fn expectVariantsMatchLdlt(
    allocator: std.mem.Allocator,
    m: *const matrices.Mat,
    sym: *const symbolic.Symbolic,
) !void {
    var fs = try factorize(allocator, m, sym, .{ .style = .ldlt, .variant = .scalar });
    defer fs.deinit(allocator);
    try testing.expect(std.meta.activeTag(fs) == .scalar);
    try testing.expectEqual(Style.ldlt, fs.scalar.style);
    try testing.expect(try denseMaxRelErrLdlt(Index, allocator, m, &fs.scalar) < approxTol(1e-13));
    try testing.expect(try anyFactorResidual(allocator, m, &fs) < approxTol(1e-13));

    inline for (.{ .u32, .u32pf, .simd }) |v| {
        var fx = try factorize(allocator, m, sym, .{ .style = .ldlt, .variant = v });
        defer fx.deinit(allocator);
        try testing.expect(std.meta.activeTag(fx) == .u32);
        try expectSameFactor(Index, IndexT(.u32), &fs.scalar, &fx.u32);
        try testing.expect(try anyFactorResidual(allocator, m, &fx) < approxTol(1e-13));
    }

    // `.wide_simd` is the u64-index form of `.simd`: same kernel, wide storage.
    {
        var fx = try factorize(allocator, m, sym, .{ .style = .ldlt, .variant = .wide_simd });
        defer fx.deinit(allocator);
        try testing.expect(std.meta.activeTag(fx) == .scalar);
        try expectSameFactor(Index, Index, &fs.scalar, &fx.scalar);
        try testing.expect(try anyFactorResidual(allocator, m, &fx) < approxTol(1e-13));
    }
}

test "ldlt: closed-form 2x2 and tridiagonal 3x3" {
    const allocator = testing.allocator;

    // A = [[4,1],[1,3]] -> L = [[1,0],[1/4,1]], D = [4, 11/4].
    var m2 = try buildCsc2(allocator, 4, 1, 3);
    defer m2.deinit(allocator);
    var sym2 = try symbolic.symbolic(allocator, &m2);
    defer sym2.deinit(allocator);
    var f2 = try factorize(allocator, &m2, &sym2, .{ .style = .ldlt });
    defer f2.deinit(allocator);
    try testing.expect(std.meta.activeTag(f2) == .scalar);
    try testing.expectEqual(@as(u64, 3), f2.nnzL());
    try testing.expectEqual(@as(Real, 1.0), factorValue(Index, &f2.scalar, 0, 0).?);
    try testing.expectEqual(@as(Real, 0.25), factorValue(Index, &f2.scalar, 1, 0).?);
    try testing.expectEqual(@as(Real, 1.0), factorValue(Index, &f2.scalar, 1, 1).?);
    try testing.expectEqual(@as(Real, 4.0), f2.scalar.D[1]);
    try testing.expectEqual(@as(Real, 2.75), f2.scalar.D[2]);
    try testing.expect(try denseMaxRelErrLdlt(Index, allocator, &m2, &f2.scalar) < approxTol(1e-15));

    // A = tridiag(-1, 2, -1): D = [2, 3/2, 4/3],
    // L = [[1,0,0],[-1/2,1,0],[0,-2/3,1]].
    var m3 = try buildTridiag3(allocator);
    defer m3.deinit(allocator);
    var sym3 = try symbolic.symbolic(allocator, &m3);
    defer sym3.deinit(allocator);
    var f3 = try factorize(allocator, &m3, &sym3, .{ .style = .ldlt });
    defer f3.deinit(allocator);
    try testing.expectApproxEqAbs(@as(Real, 2.0), f3.scalar.D[1], approxTol(1e-15));
    try testing.expectApproxEqAbs(@as(Real, 1.5), f3.scalar.D[2], approxTol(1e-15));
    try testing.expectApproxEqAbs(@as(Real, 4.0 / 3.0), f3.scalar.D[3], approxTol(1e-15));
    try testing.expectApproxEqAbs(@as(Real, -0.5), factorValue(Index, &f3.scalar, 1, 0).?, approxTol(1e-15));
    try testing.expectApproxEqAbs(@as(Real, -2.0 / 3.0), factorValue(Index, &f3.scalar, 2, 1).?, approxTol(1e-15));
    try expectLdltInvariants(Index, &f3.scalar);
    try testing.expect(try denseMaxRelErrLdlt(Index, allocator, &m3, &f3.scalar) < approxTol(1e-15));
}

test "styles: factor carries its style and only LDLT owns D" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 3);
    defer m.deinit(allocator);
    var sym = try symbolic.symbolic(allocator, &m);
    defer sym.deinit(allocator);

    var fc = try factorize(allocator, &m, &sym, .{});
    defer fc.deinit(allocator);
    try testing.expectEqual(Style.chol, fc.scalar.style);
    try testing.expectEqual(@as(usize, 0), fc.scalar.D.len);

    var fl = try factorize(allocator, &m, &sym, .{ .style = .ldlt });
    defer fl.deinit(allocator);
    try testing.expectEqual(Style.ldlt, fl.scalar.style);
    try testing.expectEqual(@as(usize, m.n + 1), fl.scalar.D.len);
}

test "ldlt: singular pivot reports the column" {
    const allocator = testing.allocator;

    // zero pivot at column 2
    var z2 = try buildDiag(allocator, &[_]Real{ 1.0, 0.0 });
    defer z2.deinit(allocator);
    var sym2 = try symbolic.symbolic(allocator, &z2);
    defer sym2.deinit(allocator);
    var pk: u64 = 0;
    try testing.expectError(
        error.SingularPivot,
        factorize(allocator, &z2, &sym2, .{ .style = .ldlt, .pivot_k = &pk }),
    );
    try testing.expectEqual(@as(u64, 2), pk);

    // zero pivot at column 3
    var z3 = try buildDiag(allocator, &[_]Real{ 1.0, 4.0, 0.0 });
    defer z3.deinit(allocator);
    var sym3 = try symbolic.symbolic(allocator, &z3);
    defer sym3.deinit(allocator);
    pk = 0;
    try testing.expectError(
        error.SingularPivot,
        factorize(allocator, &z3, &sym3, .{ .style = .ldlt, .pivot_k = &pk }),
    );
    try testing.expectEqual(@as(u64, 3), pk);

    // `check = false` does not rescue an LDLT zero pivot (Jabr semantics).
    pk = 0;
    try testing.expectError(
        error.SingularPivot,
        factorize(allocator, &z3, &sym3, .{ .style = .ldlt, .check = false, .pivot_k = &pk }),
    );
}

test "ldlt: all variants bitwise identical on grid and elasticity" {
    const allocator = testing.allocator;
    const cases = [_]struct { kind: matrices.Kind, N: u64 }{
        .{ .kind = .lap2d, .N = 4 },
        .{ .kind = .elast2d, .N = 4 },
        .{ .kind = .elast3d, .N = 4 },
    };
    for (cases) |cs| {
        var m = try matrices.build(allocator, cs.kind, cs.N);
        defer m.deinit(allocator);
        var sym = try symbolic.symbolic(allocator, &m);
        defer sym.deinit(allocator);
        try expectVariantsMatchLdlt(allocator, &m, &sym);

        var fs = try factorize(allocator, &m, &sym, .{ .style = .ldlt, .variant = .scalar });
        defer fs.deinit(allocator);
        try expectLdltInvariants(Index, &fs.scalar);
    }
}

test "ldlt: permuted factor of A[p,p] via AMD" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 4);
    defer m.deinit(allocator);

    var perm = try amd.amd(allocator, &m);
    defer perm.deinit(allocator);
    var mp = try amd.permuteSym(allocator, &m, perm.p);
    defer mp.deinit(allocator);

    var sym = try symbolic.symbolic(allocator, &mp);
    defer sym.deinit(allocator);
    var f = try factorize(allocator, &mp, &sym, .{ .style = .ldlt, .p = perm.p });
    defer f.deinit(allocator);

    try testing.expect(std.mem.eql(Index, f.scalar.p, perm.p));
    try expectLdltInvariants(Index, &f.scalar);

    const n: usize = @intCast(mp.n);
    const x = try allocator.alloc(Real, n);
    defer allocator.free(x);
    fillDeterministicX(x);
    try testing.expect(try residual(allocator, &mp, &f, x) < approxTol(1e-12));
}

// ---------------------------------------------------------------------------
// Solve tests
// ---------------------------------------------------------------------------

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

/// `xerr` and `resid` checks for one/several columns; `A` is the original
/// (un-permuted) matrix the factor's permutation maps back to.
fn expectSolveAccurate(
    allocator: std.mem.Allocator,
    A: *const matrices.Mat,
    b: []const Real,
    xexact: []const Real,
    xs: []const Real,
    ncols: usize,
    tol: Real,
) !void {
    const n: usize = @intCast(A.n);
    const ax = try allocator.alloc(Real, n);
    defer allocator.free(ax);
    var c: usize = 0;
    while (c < ncols) : (c += 1) {
        const xc = xs[c * n .. (c + 1) * n];
        const ec = xexact[c * n .. (c + 1) * n];
        const bc = b[c * n .. (c + 1) * n];
        var den: Real = 0;
        var num: Real = 0;
        for (xc, ec) |xi, ei| {
            den = @max(den, @abs(ei));
            num = @max(num, @abs(xi - ei));
        }
        try testing.expect(num / den <= tol);
        solveSpmvFull(A, xc, ax);
        var rnum: Real = 0;
        for (ax, bc) |yi, bi| rnum = @max(rnum, @abs(yi - bi));
        try testing.expect(rnum / solveNorm2(bc) <= tol);
    }
}

/// Natural / AMD-permuted solves on `kind`/`N` for both styles.
fn runSolveCase(allocator: std.mem.Allocator, kind: matrices.Kind, N: u64, style: Style) !void {
    var m = try matrices.build(allocator, kind, N);
    defer m.deinit(allocator);
    const n: usize = @intCast(m.n);
    const ncols: usize = 3;
    const tol = approxTol(1e-12);

    const xexact = try allocator.alloc(Real, n * ncols);
    defer allocator.free(xexact);
    const b = try allocator.alloc(Real, n * ncols);
    defer allocator.free(b);
    var c: usize = 0;
    while (c < ncols) : (c += 1) {
        const xc = xexact[c * n .. (c + 1) * n];
        fillDeterministicXSeeded(xc, 0xC0FFEE + c);
        solveSpmvFull(&m, xc, b[c * n .. (c + 1) * n]);
    }

    // Natural ordering, single and multi RHS.
    var sym = try symbolic.symbolic(allocator, &m);
    defer sym.deinit(allocator);
    var f = try factorize(allocator, &m, &sym, .{ .style = style });
    defer f.deinit(allocator);

    const x1 = try allocator.alloc(Real, n);
    defer allocator.free(x1);
    try solveInto(&f, b[0..n], x1);
    try expectSolveAccurate(allocator, &m, b, xexact, x1, 1, tol);

    const xm = try allocator.alloc(Real, n * ncols);
    defer allocator.free(xm);
    try solveManyInto(&f, b, ncols, xm);
    try expectSolveAccurate(allocator, &m, b, xexact, xm, ncols, tol);

    // Allocating wrappers agree bit for bit with the in-place entry points.
    const xs_alloc = try solve(&f, allocator, b[0..n]);
    defer allocator.free(xs_alloc);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(xs_alloc), std.mem.sliceAsBytes(x1));
    const xm_alloc = try solveMany(&f, allocator, b, ncols);
    defer allocator.free(xm_alloc);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(xm_alloc), std.mem.sliceAsBytes(xm));

    // AMD ordering: the factor is built for A[p, p] but `b` stays in the
    // original ordering, so this exercises the p/ip round-trip.
    var perm = try amd.amd(allocator, &m);
    defer perm.deinit(allocator);
    var mp = try amd.permuteSym(allocator, &m, perm.p);
    defer mp.deinit(allocator);
    var sym_p = try symbolic.symbolic(allocator, &mp);
    defer sym_p.deinit(allocator);
    var fp = try factorize(allocator, &mp, &sym_p, .{ .style = style, .p = perm.p });
    defer fp.deinit(allocator);
    const xp = try allocator.alloc(Real, n);
    defer allocator.free(xp);
    try solveInto(&fp, b[0..n], xp);
    try expectSolveAccurate(allocator, &m, b, xexact, xp, 1, tol);
    // Same solution as the natural factor (different elimination order).
    var den: Real = 0;
    var num: Real = 0;
    for (xp, x1) |a, ref| {
        den = @max(den, @abs(ref));
        num = @max(num, @abs(a - ref));
    }
    try testing.expect(num / den <= tol);
}

test "solve: grids, elasticity and arrow, one/several RHS, natural/AMD" {
    const allocator = testing.allocator;
    inline for ([_]Style{ .chol, .ldlt }) |style| {
        try runSolveCase(allocator, .lap2d, 4, style);
        try runSolveCase(allocator, .elast2d, 4, style);
        try runSolveCase(allocator, .lap3d, 3, style);
        try runSolveCase(allocator, .arrow, 512, style);
    }
}

test "solve: variants with identical factors give byte-identical solves" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 4);
    defer m.deinit(allocator);
    var sym = try symbolic.symbolic(allocator, &m);
    defer sym.deinit(allocator);
    const n: usize = @intCast(m.n);
    const b = try allocator.alloc(Real, n);
    defer allocator.free(b);
    fillDeterministicX(b);

    var fs = try factorize(allocator, &m, &sym, .{ .variant = .scalar });
    defer fs.deinit(allocator);
    var fv = try factorize(allocator, &m, &sym, .{ .variant = .simd });
    defer fv.deinit(allocator);
    const xs = try allocator.alloc(Real, n);
    defer allocator.free(xs);
    const xv = try allocator.alloc(Real, n);
    defer allocator.free(xv);
    try solveInto(&fs, b, xs);
    try solveInto(&fv, b, xv);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(xs), std.mem.sliceAsBytes(xv));
}

test "solve: in-place b/x alias matches separate output" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 4);
    defer m.deinit(allocator);
    var sym = try symbolic.symbolic(allocator, &m);
    defer sym.deinit(allocator);
    var f = try factorize(allocator, &m, &sym, .{});
    defer f.deinit(allocator);
    const n: usize = @intCast(m.n);
    const b = try allocator.alloc(Real, n);
    defer allocator.free(b);
    for (b, 0..) |*v, i| v.* = @floatFromInt((i * 7) % 11 + 1);
    const x = try allocator.alloc(Real, n);
    defer allocator.free(x);
    try solveInto(&f, b, x);
    const y = try allocator.dupe(Real, b);
    defer allocator.free(y);
    try solveInto(&f, y, y);
    for (x, y) |a, c| try testing.expectApproxEqAbs(a, c, 1e-12);
}

test "solve: errors (dimension, zero RHS, empty batch, singular)" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 3);
    defer m.deinit(allocator);
    var sym = try symbolic.symbolic(allocator, &m);
    defer sym.deinit(allocator);
    var f = try factorize(allocator, &m, &sym, .{});
    defer f.deinit(allocator);
    const n: usize = @intCast(m.n);
    const b = try allocator.alloc(Real, n);
    defer allocator.free(b);
    const x = try allocator.alloc(Real, n);
    defer allocator.free(x);
    fillDeterministicX(b);

    try testing.expectError(error.DimensionMismatch, solveInto(&f, b[0 .. n - 1], x));
    try testing.expectError(error.DimensionMismatch, solveInto(&f, b, x[0 .. n - 1]));
    @memset(b, 0);
    try testing.expectError(error.ZeroRhsNorm, solveInto(&f, b, x));
    try testing.expectError(error.EmptyRhs, solveManyInto(&f, b, 0, x));
    b[0] = std.math.inf(Real);
    try testing.expectError(error.BadRhsNorm, solveInto(&f, b, x));

    // Zero pivot with check=false -> SingularFactor before any division.
    var m2 = try matrices.buildLap2d(allocator, 3);
    defer m2.deinit(allocator);
    m2.nzval[0] = 0;
    var sym2 = try symbolic.symbolic(allocator, &m2);
    defer sym2.deinit(allocator);
    var f2 = try factorize(allocator, &m2, &sym2, .{ .check = false });
    defer f2.deinit(allocator);
    fillDeterministicX(b);
    try testing.expectError(error.SingularFactor, solveInto(&f2, b, x));
}
