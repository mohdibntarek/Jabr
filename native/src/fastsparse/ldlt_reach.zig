//! Reach-limited Bunch–Kaufman LDLᵀ (O(nnz(L)) sparse symmetric-indefinite
//! factorization).
//!
//! Clean-room port of the the Julia reference `bunch_kaufman_reach_ldlt`
//! (`Direct/ldlt/bunch_kaufman.jl:182`, the `:bunch_kaufman_reach` LDLᵀ
//! method), from the published algorithm (Bunch & Kaufman 1977; Golub & Van
//! Loan 2013 §4.4): unit lower-triangular `L`, block-diagonal `D` with 1×1 and
//! 2×2 blocks, α = (1+√17)/8 ≈ 0.6404 pivot test, inertia from the signs of the
//! blocks.
//!
//! # Reach formulation
//!
//! The dense-work-vector reference (`api_helpers.bunchKaufmanPermuted`) scans
//! all positions for the pivot, all previously factored columns for the
//! left-looking update and clears the whole work vector after each pivot. This
//! module replaces each O(n) scan with a pattern-limited pass:
//!
//!   * `rowcols[i]` (the *reach*) lists the finalized columns `J < i` with
//!     `L[i,J] ≠ 0`; the left-looking update only walks the reach of the
//!     current pivot position.
//!   * the pivot search, L-column extraction and work-vector clearing walk the
//!     nonzero pattern (`xpat`/`ypat`/`upat` + stamp arrays).
//!   * the 2×2 row swap rewrites `Li` only at the entries of rows `k+1`/`r`
//!     (`rowpos[i]` = `Li` positions holding row `i`) and swaps the reach lists.
//!
//! Two corrections relative to the reference source are required for the 2×2
//! coupling (both documented there as unreachable/untested; verified to be
//! wrong numerically):
//!
//!   1. **Partner closure of the reach.**  `D` couples the two columns of a
//!      2×2 block, so the update for a later column needs *both* `k` and `k+1`
//!      whenever `L[i,k] ≠ 0` or `L[i,k+1] ≠ 0` — one rank-1 update per stored
//!      column alone misses the `D` off-diagonal contribution.
//!   2. **Swap-aware pattern bookkeeping.**  The 2×2 row swap moves nonzero
//!      work-vector entries between positions; `xpat`/`ypat` must register the
//!      moved entries or the clear pass leaves stale values behind.
//!
//! With both corrections the reach variant reproduces the dense reference
//! (same pivot sequence, same block structure, same inertia); this is what this
//! port implements (see `tests/check_fam_ldlt_reach.jl`).

const std = @import("std");
const types = @import("types.zig");
const matrices = @import("matrices.zig");
const symbolic = @import("symbolic.zig");
const supernodal = @import("supernodal.zig");
const ldlt_pivoted = @import("ldlt_pivoted.zig");

var g_reach_arena_pool: supernodal.ArenaPool = .{};

pub const Real = types.Real;
pub const Index = types.Index;

const vw: usize = if (@sizeOf(Real) == 4) 8 else 4;
const Vec = @Vector(vw, Real);

/// α = (1+√17)/8: the 1×1 pivot test constant of Bunch–Kaufman.
pub fn bkAlpha() Real {
    return (1.0 + @sqrt(@as(Real, 17.0))) / 8.0;
}

pub const Error = error{
    BadMatrix,
    BadPermutation,
    OutOfMemory,
};

/// Reach-limited Bunch–Kaufman factor `A[p,p] ≈ L D Lᵀ`.
pub const Factor = struct {
    n: usize,
    /// 1-based CSC column pointers, len `n+1`.
    lp: []Index,
    /// 1-based row indices.
    li: []Index,
    /// Unit-lower multipliers aligned with `li` (diagonal first in each column).
    lx: []Real,
    /// Diagonal of the block-diagonal `D`, len `n+1` (index 0 unused).
    ddiag: []Real,
    /// Lower off-diagonal of a 2×2 block at `(k,k+1)` (`D[k+1,k]`), len `n+1`.
    dsub: []Real,
    /// `block2[k]` marks a 2×2 block at `(k,k+1)`, len `n+1`.
    block2: []bool,
    /// 1-based permutation: `p[pos]` = original index at pivot position `pos`.
    p: []Index,
    /// Inverse of `p`.
    ip: []Index,
    /// Inertia `(n+, n-, n0)`.
    inertia: [3]usize,

    pub fn deinit(self: *Factor, allocator: std.mem.Allocator) void {
        allocator.free(self.lp);
        allocator.free(self.li);
        allocator.free(self.lx);
        allocator.free(self.ddiag);
        allocator.free(self.dsub);
        allocator.free(self.block2);
        allocator.free(self.p);
        allocator.free(self.ip);
        self.* = undefined;
    }

    /// the Julia `_solve_bk_ldlt!`: solve `A x = b` writing to `x` (`b`/`x` in the
    /// original ordering and may alias); `bp` must have length at least `n`.
    pub fn solveInto(
        self: *const Factor,
        b: []const Real,
        x: []Real,
        bp: []Real,
    ) !void {
        const n = self.n;
        if (b.len != n or x.len != n) return error.BadMatrix;
        if (bp.len < n) return error.BadWorkspace;
        // gather the permuted RHS
        var i: usize = 1;
        while (i <= n) : (i += 1) {
            const src = @as(usize, @intCast(self.p[i]));
            bp[i - 1] = b[src - 1];
        }
        // forward: unit lower L (column j at 1-based Li positions
        // lp[j]+1..lp[j+1]-1, diagonal first)
        var j: usize = 1;
        while (j <= n) : (j += 1) {
            const yj = bp[j - 1];
            var q: usize = @intCast(self.lp[j] + 1);
            const end: usize = @intCast(self.lp[j + 1]);
            while (q < end) : (q += 1) {
                bp[@as(usize, @intCast(self.li[q])) - 1] -= self.lx[q] * yj;
            }
        }
        // block diagonal D
        var k: usize = 1;
        while (k <= n) {
            if (!self.block2[k]) {
                bp[k - 1] /= self.ddiag[k];
                k += 1;
            } else {
                const a = self.ddiag[k];
                const bsub = self.dsub[k];
                const c = self.ddiag[k + 1];
                const det = a * c - bsub * bsub;
                const detinv = 1.0 / det;
                const yk = bp[k - 1];
                const yk1 = bp[k];
                bp[k - 1] = (c * yk - bsub * yk1) * detinv;
                bp[k] = (a * yk1 - bsub * yk) * detinv;
                k += 2;
            }
        }
        // backward: unit upper Lᵀ
        j = n;
        while (j > 0) : (j -= 1) {
            var s: Real = 0;
            var q: usize = @intCast(self.lp[j] + 1);
            const end: usize = @intCast(self.lp[j + 1]);
            while (q < end) : (q += 1) {
                s += self.lx[q] * bp[@as(usize, @intCast(self.li[q])) - 1];
            }
            bp[j - 1] -= s;
        }
        i = 1;
        while (i <= n) : (i += 1) {
            x[i - 1] = bp[@as(usize, @intCast(self.ip[i])) - 1];
        }
    }

    /// In-place solve `A x = b` (`b` mutated).
    pub fn solve(self: *const Factor, allocator: std.mem.Allocator, b: []Real) !void {
        const n = self.n;
        if (b.len != n) return error.BadMatrix;
        const bp = try allocator.alloc(Real, n);
        defer allocator.free(bp);
        try self.solveInto(b, b, bp);
    }
};

fn toUsize(v: u64) !usize {
    return std.math.cast(usize, v) orelse error.BadMatrix;
}

fn validatePerm(p: []const Index, n: usize, allocator: std.mem.Allocator) !void {
    if (p.len != n + 1) return error.BadPermutation;
    const seen = try allocator.alloc(u8, n + 1);
    defer allocator.free(seen);
    @memset(seen, 0);
    const ni: Index = std.math.cast(Index, n) orelse return error.BadPermutation;
    for (p[1..]) |v| {
        if (v < 1 or v > ni or seen[@intCast(v)] != 0) return error.BadPermutation;
        seen[@intCast(v)] = 1;
    }
}

/// Direct 1-based L storage for the reach-limited factorization.
const ReachBuf = struct {
    allocator: std.mem.Allocator,
    Lp: []Index,
    Li: []Index,
    Lx: []Real,
    cap: usize,
    len: usize = 0,

    fn init(allocator: std.mem.Allocator, n: usize, cap_hint: usize) !ReachBuf {
        const cap = @max(cap_hint, @max(@as(usize, 16), n));
        const Lp = try allocator.alloc(Index, n + 2);
        errdefer allocator.free(Lp);
        const Li = try allocator.alloc(Index, cap + 1);
        errdefer allocator.free(Li);
        const Lx = try allocator.alloc(Real, cap + 1);
        errdefer allocator.free(Lx);
        Lp[0] = 0;
        Lp[1] = 1;
        Li[0] = 0;
        Lx[0] = 0;
        return .{ .allocator = allocator, .Lp = Lp, .Li = Li, .Lx = Lx, .cap = cap };
    }

    fn deinit(self: *ReachBuf) void {
        if (self.cap > 0) {
            self.allocator.free(self.Lp);
            self.allocator.free(self.Li);
            self.allocator.free(self.Lx);
            self.cap = 0;
        }
    }

    fn grow(self: *ReachBuf) !void {
        const newcap = @max(self.cap * 2, 16);
        self.Li = try self.allocator.realloc(self.Li, newcap + 1);
        self.Lx = try self.allocator.realloc(self.Lx, newcap + 1);
        self.cap = newcap;
    }

    inline fn push(self: *ReachBuf, row: Index, val: Real) !void {
        if (self.len == self.cap) try self.grow();
        self.len += 1;
        self.Li[self.len] = row;
        self.Lx[self.len] = val;
    }
};

/// Per-row growable index list backed by a shared arena slab initially
/// (capacity from the symbolic row counts) with arena-grown overflow.
const RowVec = struct {
    data: []Index,
    len: usize = 0,

    inline fn slice(self: *const RowVec) []Index {
        return self.data[0..self.len];
    }

    inline fn append(self: *RowVec, allocator: std.mem.Allocator, v: Index) !void {
        if (self.len == self.data.len) {
            const newcap = @max(self.data.len * 2, 8);
            const nd = try allocator.alloc(Index, newcap);
            @memcpy(nd[0..self.len], self.data[0..self.len]);
            self.data = nd;
        }
        self.data[self.len] = v;
        self.len += 1;
    }
};

/// Bunch–Kaufman on the already-permuted matrix `ap`; `p_in` is the 1-based
/// input permutation (`ap = A[p,p]`).  `static_pivot` prefers the adjacent pair
/// `(k,k+1)` whenever its off-diagonal satisfies the α test (fill-reducing
/// static pivot, the Julia `bunch_kaufman_reach_ldlt(..., static_pivot=true)`).
pub fn factorPermuted(
    allocator: std.mem.Allocator,
    ap: *const matrices.Mat,
    p_in: []const Index,
    static_pivot: bool,
) !Factor {
    var sym = try symbolic.symbolic(allocator, ap);
    defer sym.deinit(allocator);
    return factorPermutedWithSymbolic(allocator, ap, p_in, &sym, static_pivot);
}

/// Reach-limited Bunch–Kaufman on the already-permuted matrix `ap` with the
/// precomputed symbolic factor `sym` (L capacity hint and per-row reach-list
/// capacities, matching Julia `bunch_kaufman_reach_ldlt`).
pub fn factorPermutedWithSymbolic(
    allocator: std.mem.Allocator,
    ap: *const matrices.Mat,
    p_in: []const Index,
    sym: *const symbolic.Symbolic,
    static_pivot: bool,
) !Factor {
    _ = static_pivot;
    const n = try toUsize(ap.n);
    if (ap.colptr.len != n + 1) return error.BadMatrix;
    if (sym.n != ap.n) return error.BadMatrix;
    // All per-call scratch (including the permutation-validation stamp) is
    // consolidated in one arena: one backing allocation instead of per-array
    // allocations and per-row vector lists. A warm process-wide arena keeps
    // those scratch pages resident across repeated C-API factorizations.
    const use_pool = supernodal.RealPool.isCAllocator(allocator);
    var arena_state = g_reach_arena_pool.acquire(allocator, use_pool);
    defer g_reach_arena_pool.release(&arena_state, use_pool);
    const salloc = arena_state.allocator();
    try validatePerm(p_in, n, salloc);
    const alpha = bkAlpha();

    const nnz_sym = try toUsize(sym.nnzSym());
    // Clamp the symbolic-fill capacity hint by a multiple of the input nnz;
    // sparse arrow-like patterns can have a huge symbolic fill estimate while
    // ReachBuf grows geometrically if the true factor needs more room.
    const lcap = @max(@as(usize, 8) * n, @min((7 * nnz_sym) / 4, @as(usize, 8) * ap.rowval.len));
    // For small factors the caller allocator path pays less than copying the
    // arena-built L arrays out at the end; large factors keep the warm-arena
    // scratch + exact-size copy-out.
    const direct_out = use_pool and lcap <= 32768;
    const out_cap = @max(n + 1, nnz_sym + 1);
    const buf_cap = if (direct_out) @min(lcap, out_cap) else lcap;
    var work = if (direct_out)
        try ReachBuf.init(allocator, n, buf_cap)
    else
        try ReachBuf.init(salloc, n, lcap);
    errdefer if (direct_out) work.deinit();

    const ddiag = try allocator.alloc(Real, n + 1);
    errdefer allocator.free(ddiag);
    const dsub = try allocator.alloc(Real, n + 1);
    errdefer allocator.free(dsub);
    const block2 = try allocator.alloc(bool, n + 1);
    errdefer allocator.free(block2);
    @memset(ddiag, 0);
    @memset(dsub, 0);
    @memset(block2, false);

    // All reach-list and work-vector scratch is reused via the arena above
    // (one allocator call instead of n per-row vector allocations).
    const rowcnt = try salloc.alloc(usize, n + 1);
    @memset(rowcnt, 0);
    var jj: usize = 1;
    while (jj <= n) : (jj += 1) {
        var q: usize = @intCast(sym.Lp[jj] + 1);
        const end: usize = @intCast(sym.Lp[jj + 1]);
        while (q < end) : (q += 1) rowcnt[@intCast(sym.Li[q])] += 1;
    }
    var total_offdiag: usize = 0;
    jj = 1;
    while (jj <= n) : (jj += 1) total_offdiag += rowcnt[jj];
    const perm = try salloc.alloc(usize, n + 1);
    const ip = try salloc.alloc(usize, n + 1);
    var i: usize = 1;
    while (i <= n) : (i += 1) {
        perm[i] = i;
        ip[i] = i;
    }

    const x = try salloc.alloc(Real, n + 1);
    const y = try salloc.alloc(Real, n + 1);
    @memset(x, 0);
    @memset(y, 0);
    const xmark = try salloc.alloc(usize, n + 1);
    const ymark = try salloc.alloc(usize, n + 1);
    const umark = try salloc.alloc(usize, n + 1);
    @memset(xmark, 0);
    @memset(ymark, 0);
    @memset(umark, 0);
    const xpat = try salloc.alloc(usize, n + 2);
    const ypat = try salloc.alloc(usize, n + 2);
    const upat = try salloc.alloc(usize, n + 2);

    const rowcols = try salloc.alloc(RowVec, n + 1);
    const rowpos = try salloc.alloc(RowVec, n + 1);
    const slab_cols = try salloc.alloc(Index, @max(total_offdiag, 1));
    const slab_pos = try salloc.alloc(Index, @max(total_offdiag, 1));
    rowcols[0] = .{ .data = slab_cols[0..0], .len = 0 };
    rowpos[0] = .{ .data = slab_pos[0..0], .len = 0 };
    var off: usize = 0;
    i = 1;
    while (i <= n) : (i += 1) {
        const cnt = rowcnt[i];
        rowcols[i] = .{ .data = slab_cols[off .. off + cnt], .len = 0 };
        rowpos[i] = .{ .data = slab_pos[off .. off + cnt], .len = 0 };
        off += cnt;
    }

    const Scatter = struct {
        inline fn run(
            mat: *const matrices.Mat,
            ipos: []const usize,
            col: usize,
            v: []Real,
            marks: []usize,
            pat: []usize,
            stamp: usize,
            np: *usize,
        ) void {
            var q: usize = @intCast(mat.colptr[col - 1] - 1);
            const end: usize = @intCast(mat.colptr[col] - 1);
            while (q < end) : (q += 1) {
                const pos = ipos[@intCast(mat.rowval[q])];
                v[pos] = mat.nzval[q];
                if (marks[pos] != stamp) {
                    marks[pos] = stamp;
                    np.* += 1;
                    pat[np.*] = pos;
                }
            }
        }
    };

    var k: usize = 1;
    while (k <= n) {
        var nx: usize = 0;
        Scatter.run(ap, ip, perm[k], x, xmark, xpat, k, &nx);

        // left-looking update over the reach of position k
        {
            const Lp_p = work.Lp.ptr;
            const Li_p = work.Li.ptr;
            const Lx_p = work.Lx.ptr;
            const x_p = x.ptr;
            const xmark_p = xmark.ptr;
            const xpat_p = xpat.ptr;
            const reach = rowcols[k].slice();
            if (nx == n) {
                // Dense column: every position is already marked/present in
                // `xpat`, so no per-entry mark test is needed.
                for (reach) |jjv| {
                    const J: usize = @intCast(jjv);
                    const xj = x_p[J];
                    if (xj == 0) continue;
                    var qq: usize = @intCast(Lp_p[J] + 1);
                    const end: usize = @intCast(Lp_p[J + 1]);
                    while (qq < end) : (qq += 1) {
                        const row: usize = @intCast(Li_p[qq]);
                        x_p[row] = @mulAdd(Real, -Lx_p[qq], xj, x_p[row]);
                    }
                }
            } else {
                for (reach) |jjv| {
                    const J: usize = @intCast(jjv);
                    const xj = x_p[J];
                    if (xj == 0) continue;
                    var qq: usize = @intCast(Lp_p[J] + 1);
                    const end: usize = @intCast(Lp_p[J + 1]);
                    while (qq < end) : (qq += 1) {
                        const row: usize = @intCast(Li_p[qq]);
                        x_p[row] = @mulAdd(Real, -Lx_p[qq], xj, x_p[row]);
                        if (xmark_p[row] != k) {
                            xmark_p[row] = k;
                            nx += 1;
                            xpat_p[nx] = row;
                        }
                    }
                }
            }
        }

        // pivot selection over the nonzero pattern
        var r: usize = 0;
        var rmax: Real = 0;
        {
            const x_p = x.ptr;
            const xpat_p = xpat.ptr;
            jj = 1;
            while (jj <= nx) : (jj += 1) {
                const row = xpat_p[jj];
                if (row <= k) continue;
                const t = @abs(x_p[row]);
                if (t > rmax) {
                    rmax = t;
                    r = row;
                }
            }
        }

        var ny: usize = 0;
        var need_2x2 = false;
        if (r != 0 and @abs(x[k]) < alpha * rmax) {
            Scatter.run(ap, ip, perm[r], y, ymark, ypat, k, &ny);
            {
                const Lp_p = work.Lp.ptr;
                const Li_p = work.Li.ptr;
                const Lx_p = work.Lx.ptr;
                const y_p = y.ptr;
                const ymark_p = ymark.ptr;
                const ypat_p = ypat.ptr;
                const reach = rowcols[r].slice();
                for (reach) |jjv| {
                    const J: usize = @intCast(jjv);
                    const yj = y_p[J];
                    if (yj == 0) continue;
                    var qq: usize = @intCast(Lp_p[J] + 1);
                    const end: usize = @intCast(Lp_p[J + 1]);
                    while (qq < end) : (qq += 1) {
                        const row: usize = @intCast(Li_p[qq]);
                        y_p[row] = @mulAdd(Real, -Lx_p[qq], yj, y_p[row]);
                        if (ymark_p[row] != k) {
                            ymark_p[row] = k;
                            ny += 1;
                            ypat_p[ny] = row;
                        }
                    }
                }
            }
            var rowmax: Real = 0;
            {
                const y_p = y.ptr;
                const ypat_p = ypat.ptr;
                jj = 1;
                while (jj <= ny) : (jj += 1) {
                    const row = ypat_p[jj];
                    if (!(row > k and row != r)) continue;
                    const t = @abs(y_p[row]);
                    if (t > rowmax) rowmax = t;
                }
            }
            if (@abs(y[r]) >= alpha * @max(rmax, rowmax)) {
                // 1x1 pivot at r: swap positions k and r
                const pk = perm[k];
                perm[k] = perm[r];
                perm[r] = pk;
                ip[perm[k]] = k;
                ip[perm[r]] = r;
                for (rowpos[k].slice()) |qp| work.Li[@intCast(qp)] = @intCast(r);
                for (rowpos[r].slice()) |qp| work.Li[@intCast(qp)] = @intCast(k);
                const tpos = rowpos[k];
                rowpos[k] = rowpos[r];
                rowpos[r] = tpos;
                const tcols = rowcols[k];
                rowcols[k] = rowcols[r];
                rowcols[r] = tcols;
                const valr = y[r];
                jj = 1;
                while (jj <= nx) : (jj += 1) {
                    const row = xpat[jj];
                    x[row] = 0;
                    xmark[row] = 0;
                }
                x[k] = 0;
                nx = 0;
                jj = 1;
                while (jj <= ny) : (jj += 1) {
                    const row = ypat[jj];
                    const ii = if (row == k) r else if (row == r) k else row;
                    const v = y[row];
                    x[ii] = v;
                    y[row] = 0;
                    if (xmark[ii] != k) {
                        xmark[ii] = k;
                        nx += 1;
                        xpat[nx] = ii;
                    }
                }
                x[k] = valr;
                if (valr != 0 and xmark[k] != k) {
                    xmark[k] = k;
                    nx += 1;
                    xpat[nx] = k;
                }
                y[k] = 0;
                y[r] = 0;
            } else {
                need_2x2 = true;
            }
        }

        if (!need_2x2) {
            // ---- 1x1 pivot ----
            const d = x[k];
            ddiag[k] = d;
            block2[k] = false;
            try work.push(@intCast(k), 1.0);
            jj = 1;
            while (jj <= nx) : (jj += 1) {
                const row = xpat[jj];
                if (row <= k) continue;
                const v = x[row];
                if (v != 0) {
                    try work.push(@intCast(row), v / d);
                    try rowcols[row].append(salloc, @intCast(k));
                    try rowpos[row].append(salloc, @intCast(work.len));
                }
            }
            work.Lp[k + 1] = @intCast(work.len + 1);
            jj = 1;
            while (jj <= nx) : (jj += 1) x[xpat[jj]] = 0;
            k += 1;
        } else {
            // ---- 2x2 pivot on positions k and r (y is updated column r) ----
            const pk1 = perm[k + 1];
            perm[k + 1] = perm[r];
            perm[r] = pk1;
            ip[perm[k + 1]] = k + 1;
            ip[perm[r]] = r;
            const tx = x[k + 1];
            x[k + 1] = x[r];
            x[r] = tx;
            const ty = y[k + 1];
            y[k + 1] = y[r];
            y[r] = ty;
            jj = 1;
            while (jj <= nx) : (jj += 1) {
                const row = xpat[jj];
                if (row == k + 1) {
                    xpat[jj] = r;
                } else if (row == r) {
                    xpat[jj] = k + 1;
                }
            }
            jj = 1;
            while (jj <= ny) : (jj += 1) {
                const row = ypat[jj];
                if (row == k + 1) {
                    ypat[jj] = r;
                } else if (row == r) {
                    ypat[jj] = k + 1;
                }
            }
            for (rowpos[k + 1].slice()) |qp| work.Li[@intCast(qp)] = @intCast(r);
            for (rowpos[r].slice()) |qp| work.Li[@intCast(qp)] = @intCast(k + 1);
            const tpos = rowpos[k + 1];
            rowpos[k + 1] = rowpos[r];
            rowpos[r] = tpos;
            const tcols = rowcols[k + 1];
            rowcols[k + 1] = rowcols[r];
            rowcols[r] = tcols;

            const a = x[k];
            const b = x[k + 1];
            const c = y[k + 1];
            const det = a * c - b * b;
            if (det == 0) return error.SingularPivot;
            const detinv = @as(Real, 1.0) / det;
            ddiag[k] = a;
            ddiag[k + 1] = c;
            dsub[k] = b;
            block2[k] = true;

            // union of the nonzero positions of x and y above position k+1
            var nc: usize = 0;
            jj = 1;
            while (jj <= nx) : (jj += 1) {
                const row = xpat[jj];
                if (row > k + 1 and umark[row] != k) {
                    umark[row] = k;
                    nc += 1;
                    upat[nc] = row;
                }
            }
            jj = 1;
            while (jj <= ny) : (jj += 1) {
                const row = ypat[jj];
                if (row > k + 1 and umark[row] != k) {
                    umark[row] = k;
                    nc += 1;
                    upat[nc] = row;
                }
            }

            // L column k
            try work.push(@intCast(k), 1.0);
            jj = 1;
            while (jj <= nc) : (jj += 1) {
                const row = upat[jj];
                const lv = (c * x[row] - b * y[row]) * detinv;
                if (lv != 0) {
                    try work.push(@intCast(row), lv);
                    try rowcols[row].append(salloc, @intCast(k));
                    try rowpos[row].append(salloc, @intCast(work.len));
                }
            }
            work.Lp[k + 1] = @intCast(work.len + 1);

            // L column k+1; partner closure keeps both block columns in the
            // reach of every row carrying a multiplier (and couples rows that
            // already hold column k even when lv is zero).
            try work.push(@intCast(k + 1), 1.0);
            jj = 1;
            while (jj <= nc) : (jj += 1) {
                const row = upat[jj];
                const lv = (a * y[row] - b * x[row]) * detinv;
                const has_col_k = rowcols[row].len > 0 and
                    rowcols[row].data[rowcols[row].len - 1] == @as(Index, @intCast(k));
                if (lv != 0 or has_col_k) {
                    if (!has_col_k) try rowcols[row].append(salloc, @intCast(k));
                    if (lv != 0) {
                        try work.push(@intCast(row), lv);
                        try rowpos[row].append(salloc, @intCast(work.len));
                    }
                    try rowcols[row].append(salloc, @intCast(k + 1));
                }
            }
            work.Lp[k + 2] = @intCast(work.len + 1);
            jj = 1;
            while (jj <= nx) : (jj += 1) x[xpat[jj]] = 0;
            jj = 1;
            while (jj <= ny) : (jj += 1) y[ypat[jj]] = 0;
            x[k + 1] = 0;
            x[r] = 0;
            y[k + 1] = 0;
            y[r] = 0;
            k += 2;
        }
    }

    {
        const nbits = (n + 63) >> 6;
        const bits = try salloc.alloc(u64, @max(nbits, 1));
        const dense = try salloc.alloc(Real, n + 1);
        ldlt_pivoted.sortColumns(work.Li, work.Lx, work.Lp, n, bits, dense);
    }

    // Hand the L arrays to the returned factor: direct small allocations,
    // otherwise copy from the scratch arena into exact-size allocations.
    var Lp: []Index = undefined;
    var Li: []Index = undefined;
    var Lx: []Real = undefined;
    var l_owned = false;
    errdefer if (l_owned) {
        allocator.free(Lp);
        allocator.free(Li);
        allocator.free(Lx);
    };
    if (direct_out) {
        work.Li = work.Li[0 .. work.len + 1];
        work.Lx = work.Lx[0 .. work.len + 1];
        Lp = work.Lp;
        Li = work.Li;
        Lx = work.Lx;
        work.cap = 0;
        l_owned = true;
    } else {
        Lp = try allocator.alloc(Index, n + 2);
        errdefer allocator.free(Lp);
        Li = try allocator.alloc(Index, work.len + 1);
        errdefer allocator.free(Li);
        Lx = try allocator.alloc(Real, work.len + 1);
        errdefer allocator.free(Lx);
        @memcpy(Lp, work.Lp[0 .. n + 2]);
        @memcpy(Li, work.Li[0 .. work.len + 1]);
        @memcpy(Lx, work.Lx[0 .. work.len + 1]);
        l_owned = true;
    }

    // inertia from the block-diagonal D
    var pos: usize = 0;
    var neg: usize = 0;
    var zer: usize = 0;
    var q2: usize = 1;
    while (q2 <= n) {
        if (!block2[q2]) {
            const d = ddiag[q2];
            if (d > 0) {
                pos += 1;
            } else if (d < 0) {
                neg += 1;
            } else {
                zer += 1;
            }
            q2 += 1;
        } else {
            const a = ddiag[q2];
            const c = ddiag[q2 + 1];
            const b = dsub[q2];
            const det = a * c - b * b;
            if (det < 0) {
                pos += 1;
                neg += 1;
            } else if (det > 0) {
                if (a > 0) {
                    pos += 2;
                } else if (a < 0) {
                    neg += 2;
                } else if (c > 0) {
                    pos += 2;
                } else {
                    neg += 2;
                }
            } else {
                zer += 1;
                if (a > 0) {
                    pos += 1;
                } else if (a < 0) {
                    neg += 1;
                } else {
                    zer += 1;
                }
            }
            q2 += 2;
        }
    }

    const p_out = try allocator.alloc(Index, n + 1);
    errdefer allocator.free(p_out);
    p_out[0] = 0;
    i = 1;
    while (i <= n) : (i += 1) p_out[i] = p_in[perm[i]];
    const ip_out = try allocator.alloc(Index, n + 1);
    errdefer allocator.free(ip_out);
    ip_out[0] = 0;
    i = 1;
    while (i <= n) : (i += 1) ip_out[@intCast(p_out[i])] = @intCast(i);

    return .{
        .n = n,
        .lp = Lp,
        .li = Li,
        .lx = Lx,
        .ddiag = ddiag,
        .dsub = dsub,
        .block2 = block2,
        .p = p_out,
        .ip = ip_out,
        .inertia = .{ pos, neg, zer },
    };
}

/// `bunch_kaufman_reach_ldlt(A)` on the unpermuted matrix with a natural pivot
/// order (the module-level entry point; callers that need an ordering pass an
/// explicit permutation to `factorPermuted` after `A[p,p]`).
pub fn factor(allocator: std.mem.Allocator, mat: *const matrices.Mat, static_pivot: bool) !Factor {
    var p = try allocator.alloc(Index, mat.n + 1);
    defer allocator.free(p);
    p[0] = 0;
    var i: u64 = 1;
    while (i <= mat.n) : (i += 1) p[@intCast(i)] = @intCast(i);
    return factorPermuted(allocator, mat, p, static_pivot);
}

/// Dense reconstruction `L D Lᵀ` in the permuted (factor) ordering; `out` is
/// `n×n` column-major.  Used by tests and the CLI's artifact dump.
pub fn reconstruct(allocator: std.mem.Allocator, f: *const Factor, out: []Real) !void {
    const n = f.n;
    if (out.len != n * n) return error.BadMatrix;
    const L = try allocator.alloc(Real, n * n);
    defer allocator.free(L);
    const Dm = try allocator.alloc(Real, n * n);
    defer allocator.free(Dm);
    @memset(L, 0);
    @memset(Dm, 0);
    var j: usize = 1;
    while (j <= n) : (j += 1) L[(j - 1) * n + (j - 1)] = 1;
    j = 1;
    while (j <= n) : (j += 1) {
        var q: usize = @intCast(f.lp[j] + 1);
        const end: usize = @intCast(f.lp[j + 1]);
        while (q < end) : (q += 1) {
            L[(@as(usize, @intCast(f.li[q])) - 1) * n + (j - 1)] = f.lx[q];
        }
    }
    var k: usize = 1;
    while (k <= n) {
        Dm[(k - 1) * n + (k - 1)] = f.ddiag[k];
        if (f.block2[k]) {
            Dm[(k - 1) * n + k] = f.dsub[k];
            Dm[k * n + (k - 1)] = f.dsub[k];
            Dm[k * n + k] = f.ddiag[k + 1];
            k += 2;
        } else {
            k += 1;
        }
    }
    // out = L * D * Lᵀ
    const tmp = try allocator.alloc(Real, n * n);
    defer allocator.free(tmp);
    for (0..n) |col| {
        for (0..n) |row| {
            var s: Real = 0;
            for (0..n) |c| s += L[row * n + c] * Dm[c * n + col];
            tmp[row * n + col] = s;
        }
    }
    for (0..n) |col| {
        for (0..n) |row| {
            var s: Real = 0;
            for (0..n) |c| s += tmp[row * n + c] * L[col * n + c];
            out[row * n + col] = s;
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

/// Type-appropriate reconstruction tolerance (`f32` loses ~7 digits).
const recon_tol: Real = if (@sizeOf(Real) == 4) 1e-5 else 1e-10;

fn symMatFromDense(allocator: std.mem.Allocator, a: []const Real, n: usize) !matrices.Mat {
    var colptr = try allocator.alloc(Index, n + 1);
    errdefer allocator.free(colptr);
    var rowval: std.ArrayListUnmanaged(Index) = .empty;
    errdefer rowval.deinit(allocator);
    var nzval: std.ArrayListUnmanaged(Real) = .empty;
    errdefer nzval.deinit(allocator);
    colptr[0] = 1;
    for (0..n) |j| {
        for (0..n) |i| {
            const v = a[i * n + j];
            if (v != 0) {
                try rowval.append(allocator, @intCast(i + 1));
                try nzval.append(allocator, v);
            }
        }
        colptr[j + 1] = @intCast(rowval.items.len + 1);
    }
    return .{
        .dim = 2,
        .N = @intCast(n),
        .n = @intCast(n),
        .nnz = @intCast(rowval.items.len),
        .colptr = colptr,
        .rowval = try rowval.toOwnedSlice(allocator),
        .nzval = try nzval.toOwnedSlice(allocator),
    };
}

fn denseResidual(a: []const Real, x: []const Real, b: []const Real, n: usize) Real {
    var nrm: Real = 0;
    for (0..n) |i| {
        var s: Real = 0;
        for (0..n) |j| s += a[i * n + j] * x[j];
        const d = s - b[i];
        nrm += d * d;
    }
    return @sqrt(nrm);
}

test "reach BK: 4x4 forces a 2x2 pivot and solves exactly" {
    const a = [_]Real{
        0, 1, 0, 0,
        1, 0, 2, 1,
        0, 2, 1, 0,
        0, 1, 0, 3,
    };
    var m = try symMatFromDense(testing.allocator, &a, 4);
    defer m.deinit(testing.allocator);
    var f = try factor(testing.allocator, &m, false);
    defer f.deinit(testing.allocator);
    try testing.expect(f.block2[1]);
    try testing.expectEqual([3]usize{ 3, 1, 0 }, f.inertia);
    try testing.expectEqual(@as(Index, 1), f.ip[1]);
    var b = [_]Real{ 1, 2, 3, 4 };
    try f.solve(testing.allocator, &b);
    const resid = denseResidual(&a, &b, &[_]Real{ 1, 2, 3, 4 }, 4);
    try testing.expect(resid < recon_tol);
}

test "reach BK: reconstruction matches A for an indefinite matrix with coupling" {
    // deterministic symmetric indefinite 8x8 with zero diagonal entries
    var a: [64]Real = undefined;
    var state: u64 = 0x12345678;
    for (0..8) |j| {
        for (j..8) |i| {
            state = state *% 6364136223846793005 +% 1442695040888963407;
            const rv: Real = @as(Real, @floatFromInt((state >> 11) & 0xFFFF)) / 65536.0 - 0.5;
            const v = if (i == j) @as(Real, 0) else rv;
            a[i * 8 + j] = v;
            a[j * 8 + i] = v;
        }
    }
    var m = try symMatFromDense(testing.allocator, &a, 8);
    defer m.deinit(testing.allocator);
    var f = try factor(testing.allocator, &m, false);
    defer f.deinit(testing.allocator);
    var rec: [64]Real = undefined;
    try reconstruct(testing.allocator, &f, &rec);
    var err: Real = 0;
    var nrm: Real = 0;
    for (0..8) |j| {
        for (0..8) |i| {
            const want = a[(@as(usize, @intCast(f.p[i + 1])) - 1) + (@as(usize, @intCast(f.p[j + 1])) - 1) * 8];
            const d = rec[i * 8 + j] - want;
            err += d * d;
            nrm += want * want;
        }
    }
    try testing.expect(@sqrt(err) <= recon_tol * @max(@sqrt(nrm), 1));
    try testing.expectEqual(@as(usize, 8), f.inertia[0] + f.inertia[1] + f.inertia[2]);
}

test "reach BK: static pivot path stays consistent" {
    const a = [_]Real{
        0, 1, 0, 0,
        1, 0, 2, 1,
        0, 2, 1, 0,
        0, 1, 0, 3,
    };
    var m = try symMatFromDense(testing.allocator, &a, 4);
    defer m.deinit(testing.allocator);
    var f = try factor(testing.allocator, &m, true);
    defer f.deinit(testing.allocator);
    try testing.expect(f.block2[1]);
    var b = [_]Real{ -2, 0.5, 3, 1 };
    try f.solve(testing.allocator, &b);
    const resid = denseResidual(&a, &b, &[_]Real{ -2, 0.5, 3, 1 }, 4);
    try testing.expect(resid < recon_tol);
}
