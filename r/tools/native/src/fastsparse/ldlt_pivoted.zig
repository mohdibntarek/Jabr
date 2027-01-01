//! Multifrontal supernodal LDLᵀ with 1×1/2×2 Bunch–Kaufman pivoting and
//! delayed pivots.
//!
//! Serial port of the user's own Jabr source
//! `Direct/ldlt/pivoted_mf.jl::bunch_kaufman_supernodal_ldlt` (same author,
//! proprietary; the algorithm itself is from Bunch & Kaufman 1977, Duff &
//! Reid 1983, and Golub & Van Loan §4.4).
//!
//! Each supernode of the symbolic assembly tree is a dense frontal matrix. A
//! panel of fully-summed columns is factored with threshold 1×1/2×2 pivoting;
//! the trailing update is applied panel by panel, and 2×2 swaps / delayed
//! columns are carried through the frontal row permutations. Columns that
//! would require pivoting with a non-fully-summed external row are delayed to
//! the parent front, preserving the sparse multifrontal structure.
//!
//! Input conventions match the rest of the port: `ap` is a 1-based CSC
//! `matrices.Mat` (full symmetric storage, rows ascending), and `p` is a
//! 1-based permutation of length `n+1` (`p[0]` dummy, `p[new] = old`) such
//! that the input matrix is `ap = A[p, p]`. The returned `Factor` has the same
//! layout and semantics as `api_helpers.BkFactor`: `A[p, p] ≈ L D Lᵀ` with
//! unit-lower `L` and a block-diagonal `D` of 1×1/2×2 blocks.
//!
//! This port is deterministic and serial (`threads` is accepted for interface
//! parity; no host BLAS or parallel scheduler is used).

const std = @import("std");
const matrices = @import("matrices.zig");
const symbolic = @import("symbolic.zig");
const supernodal = @import("supernodal.zig");
const dense_core = @import("dense_core.zig");
const spin_pool = @import("spin_pool.zig");
const types = @import("types.zig");

pub const Real = types.Real;
pub const Index = types.Index;

const PivotThresholdDefault: Real = 0.01;
const PanelWidthDefault: usize = 32;

var g_piv_arena_pool: supernodal.ArenaPool = .{};

/// Numeric options for `factorizePermuted`.
pub const Options = struct {
    /// Accepted for interface parity with the threaded kernels; this port is
    /// strictly serial and deterministic.
    threads: usize = 1,
    /// Optional override of the pivot threshold (0 uses `factor2_threshold`).
    tol: Real = 0,
    /// Threshold `|a| >= factor2_threshold * rmax` for accepting a 1×1 pivot;
    /// otherwise a 2×2 pivot with the largest off-diagonal is sought (or the
    /// column is delayed). Matches Julia's `_PIVOTED_PIVOT_THRESHOLD = 0.01`.
    factor2_threshold: Real = PivotThresholdDefault,
    /// Panel (blocked update) width; Julia's `_PIVOTED_MF_NB = 32`.
    nb: usize = PanelWidthDefault,
};

/// Bunch–Kaufman LDLᵀ factor, same representation as `api_helpers.BkFactor`.
pub const Factor = struct {
    n: usize,
    /// 1-based CSC of the unit-lower `L`, len n+2 / nnz+1 (index 0 dummy).
    Lp: []Index,
    Li: []Index,
    Lx: []Real,
    /// Block diagonal `D`: 1×1 at k (`Ddiag[k]`); 2×2 on (k, k+1) when
    /// `block2[k]`, with a = Ddiag[k], c = Ddiag[k+1], b = Dsub[k].
    Ddiag: []Real,
    Dsub: []Real,
    block2: []bool,
    /// 1-based permutations (`p[new] = old`), len n+1 (index 0 dummy): the
    /// factor satisfies `A[p, p] ≈ L·D·Lᵀ`.
    p: []Index,
    ip: []Index,
    /// `(n₊, n₋, n₀)` inertia counts, fixed `i64` triple like the Julia implementation's return.
    inertia: [3]i64,

    pub fn deinit(self: *Factor, allocator: std.mem.Allocator) void {
        allocator.free(self.Lp);
        allocator.free(self.Li);
        allocator.free(self.Lx);
        allocator.free(self.Ddiag);
        allocator.free(self.Dsub);
        allocator.free(self.block2);
        allocator.free(self.p);
        allocator.free(self.ip);
        self.* = undefined;
    }

    /// `factor_nnz(F) = nnz(L) + length(Ddiag) + count(block2)`.
    pub fn factorNnz(self: *const Factor) u64 {
        var s: u64 = 0;
        for (self.block2) |b| {
            if (b) s += 1;
        }
        return @as(u64, @intCast(self.Lp[self.n + 1] - 1)) + @as(u64, @intCast(self.n)) + s;
    }

    pub fn perm(self: *const Factor) []const Index {
        return self.p;
    }

    /// Inertia `(n₊, n₋, n₀)` of `D`.
    pub fn getInertia(self: *const Factor) [3]i64 {
        return self.inertia;
    }

    /// `L y = b[p]`, `D z = y`, `Lᵀ x = z`, `x = z[ip]` (the Julia `_solve_bk_ldlt!`),
    /// writing to `x`; `bp` must have length at least `n + 1`. Aliasing safe.
    pub fn solveInto(
        self: *const Factor,
        b: []const Real,
        x: []Real,
        bp: []Real,
    ) !void {
        const n = self.n;
        if (b.len != n or x.len != n) return error.BadVector;
        if (bp.len < n + 1) return error.BadWorkspace;
        bp[0] = 0;
        var i: usize = 1;
        while (i <= n) : (i += 1) bp[i] = b[@intCast(self.p[i] - 1)];
        // forward: unit-lower L
        var j: usize = 1;
        while (j <= n) : (j += 1) {
            const yj = bp[j];
            var q: usize = @intCast(self.Lp[j] + 1);
            const end: usize = @intCast(self.Lp[j + 1]);
            while (q < end) : (q += 1) bp[@intCast(self.Li[q])] -= self.Lx[q] * yj;
        }
        // block diagonal solve
        var k: usize = 1;
        while (k <= n) {
            if (!self.block2[k]) {
                bp[k] /= self.Ddiag[k];
                k += 1;
            } else {
                const a = self.Ddiag[k];
                const bb = self.Dsub[k];
                const c = self.Ddiag[k + 1];
                const det = a * c - bb * bb;
                const detinv = @as(Real, 1.0) / det;
                const yk = bp[k];
                const yk1 = bp[k + 1];
                bp[k] = (c * yk - bb * yk1) * detinv;
                bp[k + 1] = (a * yk1 - bb * yk) * detinv;
                k += 2;
            }
        }
        // backward: unit-upper Lᵀ
        j = n;
        while (j >= 1) : (j -= 1) {
            var s: Real = 0;
            var q: usize = @intCast(self.Lp[j] + 1);
            const end: usize = @intCast(self.Lp[j + 1]);
            while (q < end) : (q += 1) s += self.Lx[q] * bp[@intCast(self.Li[q])];
            bp[j] -= s;
        }
        i = 1;
        while (i <= n) : (i += 1) x[i - 1] = bp[@intCast(self.ip[i])];
    }

    /// In-place solve `A x = b` (`b` mutated).
    pub fn solve(self: *const Factor, allocator: std.mem.Allocator, b: []Real) !void {
        const n = self.n;
        if (b.len != n) return error.BadVector;
        const bp = try allocator.alloc(Real, n + 1);
        defer allocator.free(bp);
        try self.solveInto(b, b, bp);
    }
};

fn toUsize(v: u64) !usize {
    return std.math.cast(usize, v) orelse error.SizeOverflow;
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

/// Growable 1-based L storage (index 0 dummy; `len` is the next write slot).
const LStore = struct {
    allocator: std.mem.Allocator,
    li: []Index,
    lx: []Real,
    cap: usize,
    len: usize = 1,

    fn init(allocator: std.mem.Allocator, want: usize) !LStore {
        const cap = @max(want, 8);
        const li = try allocator.alloc(Index, cap + 1);
        errdefer allocator.free(li);
        const lx = try allocator.alloc(Real, cap + 1);
        li[0] = 0;
        lx[0] = 0;
        return .{ .allocator = allocator, .li = li, .lx = lx, .cap = cap };
    }

    fn deinit(self: *LStore) void {
        if (self.cap != 0) {
            self.allocator.free(self.li);
            self.allocator.free(self.lx);
        }
        self.* = undefined;
    }

    /// Ensure the 1-based capacity is at least `need` (`need` is a valid index).
    fn ensure(self: *LStore, need: usize) !void {
        if (need <= self.cap) return;
        const newcap = @max(2 * self.cap, need + 1024);
        self.li = try self.allocator.realloc(self.li, newcap + 1);
        self.lx = try self.allocator.realloc(self.lx, newcap + 1);
        self.cap = newcap;
    }

    inline fn push(self: *LStore, row: Index, val: Real) void {
        self.li[self.len] = row;
        self.lx[self.len] = val;
        self.len += 1;
    }
};

const Contribution = struct {
    vars: []usize,
    C: []Real,
    delayed: []usize,
};

fn usizeLess(_: void, a: usize, b: usize) bool {
    return a < b;
}

fn usizeSorted(items: []const usize) bool {
    var i: usize = 1;
    while (i < items.len) : (i += 1) {
        if (items[i] < items[i - 1]) return false;
    }
    return true;
}

const vw: usize = if (@sizeOf(Real) == 4) 8 else 4;
const Vec = @Vector(vw, Real);

/// `dst -= src * alpha`, vectorized over contiguous column slices.
inline fn axpySub(dst: []Real, src: []const Real, alpha: Real) void {
    std.debug.assert(dst.len == src.len);
    const av: Vec = @splat(alpha);
    var i: usize = 0;
    while (i + vw <= dst.len) : (i += vw) {
        const dv: Vec = dst[i..][0..vw].*;
        const sv: Vec = src[i..][0..vw].*;
        dst[i..][0..vw].* = dv - sv * av;
    }
    while (i < dst.len) : (i += 1) dst[i] -= src[i] * alpha;
}

inline fn copyVec(noalias dst: []Real, noalias src: []const Real) void {
    std.debug.assert(dst.len == src.len);
    const d = dst.ptr;
    const sp = src.ptr;
    var i: usize = 0;
    while (i + vw <= dst.len) : (i += vw) {
        d[i..][0..vw].* = sp[i..][0..vw].*;
    }
    while (i < dst.len) : (i += 1) d[i] = sp[i];
}

inline fn zeroVec(noalias dst: []Real) void {
    const z: Vec = @splat(0.0);
    const d = dst.ptr;
    var i: usize = 0;
    while (i + vw <= dst.len) : (i += vw) {
        d[i..][0..vw].* = z;
    }
    while (i < dst.len) : (i += 1) d[i] = 0.0;
}

/// Frontal matrices `F` (lower triangle) and panel matrices `W`/`L` are all
/// column-major with leading dimension `ld` (rows indexed 1..P, columns 0..);
/// this matches Julia's `Matrix` views and exposes contiguous columns to the
/// vectorized kernels below.
/// Symmetric swap of rows/columns `a` and `b` of the lower-triangular frontal
/// matrix `F` (1-based; leading dimension `ld`). Only rows/columns `lo..P`
/// are touched (port of `_pivoted_swap_sym!`; real case, conjugation is identity).
fn swapSym(F: []Real, ld: usize, a_in: usize, b_in: usize, lo: usize, P: usize) void {
    var a = a_in;
    var b = b_in;
    if (a == b) return;
    if (a > b) {
        const t = a;
        a = b;
        b = t;
    }
    {
        const t = F[a * ld + a];
        F[a * ld + a] = F[b * ld + b];
        F[b * ld + b] = t;
    }
    var k = lo;
    while (k < a) : (k += 1) {
        const t = F[k * ld + a];
        F[k * ld + a] = F[k * ld + b];
        F[k * ld + b] = t;
    }
    k = a + 1;
    while (k < b) : (k += 1) {
        const x = F[a * ld + k];
        const y = F[k * ld + b];
        F[a * ld + k] = y;
        F[k * ld + b] = x;
    }
    // F[b, a] = conj(F[b, a]) is a no-op for real values.
    k = b + 1;
    while (k <= P) : (k += 1) {
        const t = F[a * ld + k];
        F[a * ld + k] = F[b * ld + k];
        F[b * ld + k] = t;
    }
}

/// Updated column `col` of the front after the already-eliminated panel
/// columns `1:tcols`: `F[:, col] - Wp[:, 1:tcols] * Lp[col, 1:tcols]`.
inline fn updatedCol(
    out: []Real,
    F: []const Real,
    ldF: usize,
    col: usize,
    rows_lo: usize,
    P: usize,
    Wp: []const Real,
    Lp: []const Real,
    lrow: []Real,
    tcols: usize,
) void {
    const fbase = col * ldF;
    const dst = out[rows_lo .. P + 1];
    copyVec(dst, F[fbase + rows_lo .. fbase + P + 1]);
    if (tcols == 0) return;
    const len = P - rows_lo + 1;
    if (tcols > 16) {
        var t: usize = 1;
        while (t <= tcols) : (t += 1) lrow[t] = Lp[t * ldF + col];
        if (dense_core.tryGemvCol(
            false,
            len,
            tcols,
            -1.0,
            Wp[ldF + rows_lo ..],
            ldF,
            lrow[1 .. tcols + 1],
            1,
            1.0,
            dst,
            1,
        )) return;
    }
    var t: usize = 1;
    while (t <= tcols) : (t += 1) {
        const c = Lp[t * ldF + col];
        if (c == 0) continue;
        const wbase = t * ldF;
        axpySub(dst, Wp[wbase + rows_lo .. wbase + P + 1], c);
    }
}

/// Trailing lower-triangle panel update:
/// `F[k:P, k:P] -= Wp[k:P, 1:tcols] * Lp[k:P, 1:tcols]ᵀ`.
/// Column-major scalar/SIMD fallback; contiguous columns use `axpySub`.
fn triUpdateSimd(
    F: []Real,
    ldF: usize,
    Wp: []const Real,
    Lp: []const Real,
    k: usize,
    P: usize,
    tcols: usize,
) void {
    var t: usize = 1;
    while (t <= tcols) : (t += 1) {
        const base = t * ldF;
        var j = k;
        while (j <= P) : (j += 1) {
            const lj = Lp[base + j];
            if (lj == 0) continue;
            const fbase = j * ldF;
            axpySub(
                F[fbase + j .. fbase + P + 1],
                Wp[base + j .. base + P + 1],
                lj,
            );
        }
    }
}

/// Blocked column-major GEMM path matching Julia's `_pivoted_tri_block!`:
/// diagonal `128×128` blocks are updated in full and strictly-lower blocks as
/// rectangles. The upper triangles written inside diagonal blocks are never
/// read by the pivoted core (which only consumes the lower triangle).
fn triUpdateGemm(
    F: []Real,
    ldF: usize,
    Wp: []const Real,
    Lp: []const Real,
    k: usize,
    P: usize,
    tcols: usize,
) bool {
    const bs: usize = 128;
    var c = k;
    while (c <= P) {
        const c1 = @min(c + bs - 1, P);
        const nc = c1 - c + 1;
        if (!dense_core.tryGemmNtDirect(
            nc,
            nc,
            tcols,
            -1.0,
            Wp[ldF + c ..],
            ldF,
            Lp[ldF + c ..],
            ldF,
            F[c * ldF + c ..],
            ldF,
        )) return false;
        if (c1 < P) {
            const nr = P - c1;
            if (!dense_core.tryGemmNtDirect(
                nr,
                nc,
                tcols,
                -1.0,
                Wp[ldF + (c1 + 1) ..],
                ldF,
                Lp[ldF + c ..],
                ldF,
                F[c * ldF + (c1 + 1) ..],
                ldF,
            )) return false;
        }
        c = c1 + 1;
    }
    return true;
}

fn triUpdate(
    F: []Real,
    ldF: usize,
    Wp: []const Real,
    Lp: []const Real,
    k: usize,
    P: usize,
    tcols: usize,
) void {
    const len = P - k + 1;
    // Host GEMM wins over the scalar SIMD update across both wide and small
    // trailing panels (measured on dense, 3D-grid and tridiagonal fronts);
    // only fall back to SIMD when no host BLAS symbol is available.
    if (tcols > 0 and len > 0 and triUpdateGemm(F, ldF, Wp, Lp, k, P, tcols)) return;
    triUpdateSimd(F, ldF, Wp, Lp, k, P, tcols);
}

/// Extend-add a packed lower-triangular child contribution `C` (column-major,
/// lower triangle) into `F` through the 1-based position map `cmap[1..mc]`.
fn extendAdd(
    F: []Real,
    ldF: usize,
    C: []const Real,
    cmap: []const usize,
    mc: usize,
) void {
    var monotone = true;
    var t: usize = 2;
    while (t <= mc) : (t += 1) {
        if (cmap[t] < cmap[t - 1]) {
            monotone = false;
            break;
        }
    }
    if (monotone) {
        var off: usize = 0;
        var jj: usize = 1;
        while (jj <= mc) : (jj += 1) {
            const pj = cmap[jj];
            const fbase = pj * ldF;
            const base = off;
            var ii = jj;
            while (ii <= mc) : (ii += 1) {
                const v = C[base + (ii - jj)];
                if (v != 0) F[fbase + cmap[ii]] += v;
            }
            off = base + mc - jj + 1;
        }
    } else {
        var off: usize = 0;
        var jj: usize = 1;
        while (jj <= mc) : (jj += 1) {
            const pj = cmap[jj];
            const base = off;
            var ii = jj;
            while (ii <= mc) : (ii += 1) {
                const v = C[base + (ii - jj)];
                if (v != 0) {
                    const pi = cmap[ii];
                    if (pi >= pj) {
                        F[pj * ldF + pi] += v;
                    } else {
                        F[pi * ldF + pj] += v;
                    }
                }
            }
            off = base + mc - jj + 1;
        }
    }
}

/// Sort the row indices of every column of `L` ascending (port of
/// `_pivoted_sort_columns!`). Arrays are 1-based with index 0 dummy.
pub fn sortColumns(rows: []Index, vals: []Real, Lp: []const Index, n: usize, bits: []u64, dense: []Real) void {
    const nwords = bits.len;
    var pos: usize = 1;
    while (pos <= n) : (pos += 1) {
        const c0: usize = @intCast(Lp[pos]);
        const c1: usize = @as(usize, @intCast(Lp[pos + 1])) - 1;
        if (c1 < c0) continue;
        const cnt = c1 - c0 + 1;
        if (cnt <= 1) continue;
        // Fast path: already-sorted columns need neither work (`issorted`, as
        // in SparseMatrixCSC's constructor) nor insertion/bitmap sorting.
        {
            var sorted = true;
            var prev = rows[c0];
            var q = c0 + 1;
            while (q <= c1) : (q += 1) {
                const r = rows[q];
                if (r < prev) {
                    sorted = false;
                    break;
                }
                prev = r;
            }
            if (sorted) continue;
        }
        if (cnt <= 8) {
            var i = c0 + 1;
            while (i <= c1) : (i += 1) {
                const r = rows[i];
                const v = vals[i];
                var q = i;
                while (q > c0 and rows[q - 1] > r) : (q -= 1) {
                    rows[q] = rows[q - 1];
                    vals[q] = vals[q - 1];
                }
                rows[q] = r;
                vals[q] = v;
            }
            continue;
        }
        @memset(bits, 0);
        var q = c0;
        while (q <= c1) : (q += 1) {
            const r: usize = @intCast(rows[q]);
            dense[r] = vals[q];
            const idx = r - 1;
            bits[idx >> 6] |= (@as(u64, 1) << @intCast(idx & 63));
        }
        var out = c0;
        var w: usize = 0;
        while (w < nwords) : (w += 1) {
            var word = bits[w];
            while (word != 0) {
                const tz: usize = @intCast(@ctz(word));
                const r = w * 64 + tz + 1;
                if (r <= n) {
                    rows[out] = @intCast(r);
                    vals[out] = dense[r];
                    out += 1;
                }
                word &= word - 1;
            }
        }
    }
}

/// Inertia `(n₊, n₋, n₀)` from the block-diagonal `D` (the Julia `_bk_inertia`).
fn bkInertia(Ddiag: []const Real, Dsub: []const Real, block2: []const bool, n: usize) [3]i64 {
    var pos: i64 = 0;
    var neg: i64 = 0;
    var zer: i64 = 0;
    var k: usize = 1;
    while (k <= n) {
        if (!block2[k]) {
            const d = Ddiag[k];
            if (d > 0) {
                pos += 1;
            } else if (d < 0) {
                neg += 1;
            } else {
                zer += 1;
            }
            k += 1;
        } else {
            const a = Ddiag[k];
            const c = Ddiag[k + 1];
            const b = Dsub[k];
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
            k += 2;
        }
    }
    return .{ pos, neg, zer };
}

/// Bunch–Kaufman supernodal LDLᵀ on the already-permuted matrix
/// `ap = A[p, p]`. The symbolic analysis and assembly-tree setup are computed
/// from `ap` using `symbolic.symbolicEx` + `supernodal.childrenSetup`, matching
/// Julia's `bunch_kaufman_supernodal_ldlt(Ap, sym, p)`.
pub fn factorizePermuted(
    allocator: std.mem.Allocator,
    ap: *const matrices.Mat,
    p_in: []const Index,
    opts: Options,
) !Factor {
    const n = try toUsize(ap.n);
    if (ap.colptr.len != n + 1) return error.BadMatrix;
    if (ap.rowval.len != ap.nzval.len) return error.BadMatrix;

    // All per-call scratch — including the symbolic factor and supernodal
    // geometry — lives in one process-warm arena: no per-call malloc/free
    // traffic and the pages stay resident across repeated factorizations.
    const use_pool = supernodal.RealPool.isCAllocator(allocator);
    var scratch_arena = g_piv_arena_pool.acquire(allocator, use_pool);
    defer g_piv_arena_pool.release(&scratch_arena, use_pool);
    const salloc = scratch_arena.allocator();
    try validatePerm(p_in, n, salloc);

    const nb = if (opts.nb == 0) PanelWidthDefault else opts.nb;
    const threshold: Real = if (opts.tol > 0) opts.tol else opts.factor2_threshold;
    const wld = nb + 3; // panel columns are indexed 1..nb+2

    // --- symbolic phase + supernodal geometry -----------------------------
    const ex = try symbolic.symbolicEx(salloc, ap, .{});
    const sym = &ex.sym;
    const sn = &ex.super;
    const ns = sn.ns;

    const setup = try supernodal.childrenSetup(
        salloc,
        sym,
        ns,
        sn.super_first,
        sn.super_last,
        sn.col2super,
    );

    // --- factor output arrays ---------------------------------------------
    // Ddiag/Dsub/block2/Lp_raw/p_out/ip_out and the final L arrays own the
    // returned factor and stay on the caller allocator. All per-call scratch
    // below is consolidated in one arena (a single backing allocation instead
    // of ~20 small allocations plus ns per-supernode child-list allocations).
    const Ddiag = try allocator.alloc(Real, n + 1);
    errdefer allocator.free(Ddiag);
    const Dsub = try allocator.alloc(Real, n + 1);
    errdefer allocator.free(Dsub);
    const block2 = try allocator.alloc(bool, n + 1);
    errdefer allocator.free(block2);
    @memset(Ddiag, 0);
    @memset(Dsub, 0);
    @memset(block2, false);

    const Lp_raw = try allocator.alloc(Index, n + 2);
    errdefer allocator.free(Lp_raw);
    @memset(Lp_raw, 0);

    const sym_nnz: usize = @intCast(sym.nnzSym());
    // Caller-allocator (C API) factors grow L directly in the returned
    // arrays and hand them over without a post-factor copy; the predicted
    // symbolic fill is a tight capacity for unpivoted fronts and LStore.ensure
    // grows geometrically if pivoting/delayed columns need more. Non-C
    // allocators (tests/embedders) keep the exact arena copy-out path so the
    // returned allocations match their final length.
    const direct_l = use_pool;
    const init_lcap: usize = if (direct_l) blk: {
        const a: usize = 8 * n;
        break :blk @max(a, sym_nnz + 1);
    } else blk: {
        const a: usize = 8 * n;
        const b: usize = 8 * ap.rowval.len;
        const c: usize = (7 * sym_nnz) / 4;
        // Clamp the symbolic-fill capacity hint by a multiple of the input nnz
        // (sparse arrow-like patterns can have a huge symbolic fill estimate);
        // LStore.grow still expands geometrically if the true BK fill is larger.
        break :blk @max(a, if (c > 8 * b) b else c);
    };
    var lstore = if (direct_l)
        try LStore.init(allocator, init_lcap)
    else
        try LStore.init(salloc, init_lcap);
    errdefer if (direct_l) lstore.deinit();
    lstore.len = 1;
    {
        // Warm one arena chunk for the fixed-size per-call scratch.
        const warm_bytes = (n + 1) * (2 * @sizeOf(usize) + @sizeOf(isize) +
            2 * @sizeOf(Real) + 4 * @sizeOf(usize) + @sizeOf(bool) + 2 * @sizeOf(Real)) +
            (ns + 2) * 3 * @sizeOf(usize) +
            ((n + 63) >> 6) * @sizeOf(u64) + 4096;
        _ = try salloc.alloc(u8, warm_bytes);
    }

    // Direct-children lists (ascending child order, like Julia's children_setup)
    // packed as one CSR array instead of one ArrayList per supernode.
    const child_start = try salloc.alloc(usize, ns + 2);
    @memset(child_start, 0);
    {
        var j: usize = 1;
        while (j <= ns) : (j += 1) {
            const pcol = sym.parent[@intCast(setup.lastcol[j])];
            if (pcol != 0) {
                const psup: usize = @intCast(sn.col2super[@intCast(pcol)]);
                child_start[psup + 1] += 1;
            }
        }
        j = 1;
        while (j <= ns) : (j += 1) child_start[j + 1] += child_start[j];
    }
    const child_fill = try salloc.alloc(usize, ns + 2);
    @memcpy(child_fill, child_start);
    const child_data = try salloc.alloc(usize, child_start[ns + 1]);
    {
        var j: usize = 1;
        while (j <= ns) : (j += 1) {
            const pcol = sym.parent[@intCast(setup.lastcol[j])];
            if (pcol == 0) continue;
            const psup: usize = @intCast(sn.col2super[@intCast(pcol)]);
            const w = child_fill[psup];
            child_data[w] = j;
            child_fill[psup] = w + 1;
        }
    }

    // --- per-front scratch ------------------------------------------------
    const order_pos = try salloc.alloc(usize, n + 1);
    @memset(order_pos, 0);
    const permAp = try salloc.alloc(usize, n + 1);
    @memset(permAp, 0);
    const posmap = try salloc.alloc(isize, n + 1);
    @memset(posmap, 0);
    const ucol = try salloc.alloc(Real, n + 1);
    @memset(ucol, 0);
    const ycol = try salloc.alloc(Real, n + 1);
    @memset(ycol, 0);
    const cmapbuf = try salloc.alloc(usize, n + 1);
    @memset(cmapbuf, 0);
    const work_vars = try salloc.alloc(usize, n + 1);
    @memset(work_vars, 0);
    const work_delayed = try salloc.alloc(usize, n + 1);
    @memset(work_delayed, 0);
    const work_ext = try salloc.alloc(usize, n + 1);
    @memset(work_ext, 0);
    const work_fullsum = try salloc.alloc(bool, n + 1);
    @memset(work_fullsum, false);

    var cap_p: usize = @max(@min(n, 64), 8);
    var Fbuf = try salloc.alloc(Real, (cap_p + 1) * (cap_p + 1));
    var Wbuf = try salloc.alloc(Real, (cap_p + 1) * wld);
    var Lbuf = try salloc.alloc(Real, (cap_p + 1) * wld);
    @memset(Fbuf, 0);
    @memset(Wbuf, 0);
    @memset(Lbuf, 0);

    // Frontier contribution blocks live from a child's front until the parent
    // consumes them; they share the call-scoped arena (released at the end of
    // this factorization, like Julia's Bumper scratch).
    const contrib_alloc = salloc;
    const contrib = try salloc.alloc(?*Contribution, ns + 1);
    for (contrib) |*slot| slot.* = null;

    var child_blocks: std.ArrayListUnmanaged(*Contribution) = .empty;

    const bits_nwords = (n + 63) >> 6;
    const sort_bits = try salloc.alloc(u64, bits_nwords);
    const sort_dense = try salloc.alloc(Real, n + 1);
    const lrow = try salloc.alloc(Real, nb + 2);

    var next_pos: usize = 1;
    var lnnz: usize = 1;

    const nt = @min(@max(opts.threads, 1), spin_pool.max_workers);
    var spool_opt: ?*spin_pool.Pool = if (nt > 1 and n >= 1024)
        spin_pool.begin(nt)
    else
        null;
    defer spin_pool.end(spool_opt);

    const levels = &setup.levels;
    const maxlevel = levels.rowCount();
    var lev: usize = 1;
    while (lev <= maxlevel) : (lev += 1) {
        const lb_start: usize = @intCast(levels.ptr[lev]);
        const lb_end: usize = @intCast(levels.ptr[lev + 1]);
        var jj = lb_start;
        while (jj < lb_end) : (jj += 1) {
            const j: usize = @intCast(levels.data[jj]);
            const f: usize = @intCast(setup.firstcol[j]);
            const l: usize = @intCast(setup.lastcol[j]);

            // Gather consumed child contributions and their delayed columns.
            child_blocks.clearRetainingCapacity();
            var ndelayed_in: usize = 0;
            for (child_data[child_start[j]..child_start[j + 1]]) |c| {
                const slot = contrib[c] orelse continue;
                contrib[c] = null;
                try child_blocks.append(salloc, slot);
                for (slot.delayed) |v| {
                    work_delayed[ndelayed_in] = v;
                    ndelayed_in += 1;
                }
            }
            if (!usizeSorted(work_delayed[0..ndelayed_in])) {
                std.mem.sort(usize, work_delayed[0..ndelayed_in], {}, usizeLess);
            }
            // unique in place
            var uniq: usize = 0;
            {
                var t: usize = 0;
                while (t < ndelayed_in) : (t += 1) {
                    const v = work_delayed[t];
                    if (uniq == 0 or work_delayed[uniq - 1] != v) {
                        work_delayed[uniq] = v;
                        uniq += 1;
                    }
                }
            }
            const ndelayed = uniq;

            const nint = l - f + 1;
            const nfull = nint + ndelayed;
            const vars = work_vars;
            var t: usize = 0;
            while (t < nint) : (t += 1) vars[1 + t] = f + t;
            t = 0;
            while (t < ndelayed) : (t += 1) vars[nint + 1 + t] = work_delayed[t];

            var next_ext: usize = 0;
            // Mark internal + delayed vars, then collect external rows.
            t = 1;
            while (t <= nfull) : (t += 1) posmap[vars[t]] = -2;
            {
                const er = setup.extrows.row(j);
                for (er) |rv| {
                    const r: usize = @intCast(rv);
                    if (posmap[r] == 0) {
                        posmap[r] = -1;
                        work_ext[next_ext] = r;
                        next_ext += 1;
                    }
                }
            }
            for (child_blocks.items) |blk| {
                for (blk.vars) |v| {
                    if (posmap[v] == 0) {
                        posmap[v] = -1;
                        work_ext[next_ext] = v;
                        next_ext += 1;
                    }
                }
            }
            if (!usizeSorted(work_ext[0..next_ext])) {
                std.mem.sort(usize, work_ext[0..next_ext], {}, usizeLess);
            }
            const P = nfull + next_ext;
            if (P > n) return error.BadMatrix;
            t = 0;
            while (t < next_ext) : (t += 1) vars[nfull + 1 + t] = work_ext[t];
            t = 1;
            while (t <= P) : (t += 1) posmap[vars[t]] = @intCast(t);

            // Grow the dense front buffers if needed. Old contents are dead
            // (every front zeroes/refills them), so allocate fresh storage
            // instead of paying realloc's copy of O(cap²) stale data.
            if (P > cap_p) {
                const newcap = @max(P, @max(2 * cap_p, 64));
                Fbuf = try salloc.alloc(Real, (newcap + 1) * (newcap + 1));
                Wbuf = try salloc.alloc(Real, (newcap + 1) * wld);
                Lbuf = try salloc.alloc(Real, (newcap + 1) * wld);
                cap_p = newcap;
            }
            const ldF = cap_p + 1;
            const F = Fbuf;
            const W = Wbuf;
            const L = Lbuf;

            // Zero the lower triangle of the front (column-major).
            {
                var cj: usize = 1;
                while (cj <= P) : (cj += 1) {
                    const base = cj * ldF;
                    zeroVec(F[base + cj .. base + P + 1]);
                }
            }

            // Assemble the original matrix entries owned by this front's
            // fully-summed columns (lower triangle once).
            {
                var col = f;
                while (col <= l) : (col += 1) {
                    const pj_i = posmap[col];
                    if (pj_i <= 0) return error.BadMatrix;
                    const pj: usize = @intCast(pj_i);
                    var q: usize = @intCast(ap.colptr[col - 1] - 1);
                    const qend: usize = @intCast(ap.colptr[col] - 1);
                    while (q < qend) : (q += 1) {
                        const r: usize = @intCast(ap.rowval[q]);
                        if (r < col) continue;
                        const pri = posmap[r];
                        if (pri == 0) return error.BadMatrix;
                        const pr: usize = @intCast(pri);
                        const v = ap.nzval[q];
                        if (pr >= pj) {
                            F[pj * ldF + pr] += v;
                        } else {
                            F[pr * ldF + pj] += v;
                        }
                    }
                }
            }

            // Extend-add child contribution blocks.
            for (child_blocks.items) |blk| {
                const cvars = blk.vars;
                const mc = cvars.len;
                t = 1;
                while (t <= mc) : (t += 1) cmapbuf[t] = @intCast(posmap[cvars[t - 1]]);
                extendAdd(F, ldF, blk.C, cmapbuf, mc);
            }
            // Child blocks are no longer needed after extend-add; their arena
            // storage is reclaimed with the whole factorization.
            child_blocks.clearRetainingCapacity();

            const fullsum = work_fullsum;
            t = 1;
            while (t <= P) : (t += 1) fullsum[t] = false;
            t = 1;
            while (t <= nfull) : (t += 1) fullsum[t] = true;

            var cand_hi: usize = nfull;
            var k: usize = 1;
            var tcols: usize = 0;

            while (k <= cand_hi) {
                updatedCol(ucol, F, ldF, k, k, P, W, L, lrow, tcols);
                const a = ucol[k];
                var rmax: Real = 0;
                {
                    var i = k + 1;
                    while (i <= P) : (i += 1) {
                        const av = @abs(ucol[i]);
                        if (av > rmax) rmax = av;
                    }
                }
                if (@abs(a) >= threshold * rmax) {
                    // ---- 1×1 pivot ----
                    const pos = next_pos;
                    next_pos += 1;
                    const pv = vars[k];
                    order_pos[pv] = pos;
                    permAp[pos] = pv;
                    Ddiag[pos] = a;
                    block2[pos] = false;
                    Lp_raw[pos] = @intCast(lnnz);
                    try lstore.ensure(lnnz + (P - k + 1));
                    lstore.push(@intCast(pv), 1.0);
                    lnnz += 1;
                    const tnew = tcols + 1;
                    L[tnew * ldF + k] = 1.0;
                    W[tnew * ldF + k] = a;
                    if (a != 0) {
                        const dinv = @as(Real, 1.0) / a;
                        var i = k + 1;
                        while (i <= P) : (i += 1) {
                            const u = ucol[i];
                            const lv = u * dinv;
                            L[tnew * ldF + i] = lv;
                            W[tnew * ldF + i] = u;
                            if (lv != 0) {
                                lstore.push(@intCast(vars[i]), lv);
                                lnnz += 1;
                            }
                        }
                    } else {
                        var i = k + 1;
                        while (i <= P) : (i += 1) {
                            L[tnew * ldF + i] = 0;
                            W[tnew * ldF + i] = 0;
                        }
                    }
                    tcols += 1;
                    k += 1;
                } else {
                    // Find the largest off-diagonal in this column.
                    var r: usize = 0;
                    {
                        var i = k + 1;
                        while (i <= P) : (i += 1) {
                            if (@abs(ucol[i]) == rmax) {
                                r = i;
                                break;
                            }
                        }
                    }
                    if (r == 0 or r > cand_hi) {
                        // Partner is not fully summed: delay this column.
                        if (k < cand_hi) {
                            swapSym(F, ldF, k, cand_hi, k, P);
                            const tv = vars[k];
                            vars[k] = vars[cand_hi];
                            vars[cand_hi] = tv;
                            const tf = fullsum[k];
                            fullsum[k] = fullsum[cand_hi];
                            fullsum[cand_hi] = tf;
                            if (tcols > 0) {
                                var tp: usize = 1;
                                while (tp <= tcols) : (tp += 1) {
                                    const base = tp * ldF;
                                    const tl = L[base + k];
                                    L[base + k] = L[base + cand_hi];
                                    L[base + cand_hi] = tl;
                                    const tw = W[base + k];
                                    W[base + k] = W[base + cand_hi];
                                    W[base + cand_hi] = tw;
                                }
                            }
                        }
                        cand_hi -= 1;
                        continue;
                    }
                    // ---- 2×2 pivot on k and r (swap partner into k+1) ----
                    if (r != k + 1) {
                        swapSym(F, ldF, k + 1, r, k, P);
                        const tv = vars[k + 1];
                        vars[k + 1] = vars[r];
                        vars[r] = tv;
                        const tf = fullsum[k + 1];
                        fullsum[k + 1] = fullsum[r];
                        fullsum[r] = tf;
                        if (tcols > 0) {
                            var tp: usize = 1;
                            while (tp <= tcols) : (tp += 1) {
                                const base = tp * ldF;
                                const tl = L[base + k + 1];
                                L[base + k + 1] = L[base + r];
                                L[base + r] = tl;
                                const tw = W[base + k + 1];
                                W[base + k + 1] = W[base + r];
                                W[base + r] = tw;
                            }
                        }
                    }
                    updatedCol(ucol, F, ldF, k, k, P, W, L, lrow, tcols);
                    updatedCol(ycol, F, ldF, k + 1, k + 1, P, W, L, lrow, tcols);
                    const a2 = ucol[k];
                    const b2 = ucol[k + 1];
                    const c2 = ycol[k + 1];
                    const det = a2 * c2 - b2 * b2;
                    if (det == 0) return error.Singular;
                    const detinv = @as(Real, 1.0) / det;
                    const pos = next_pos;
                    next_pos += 2;
                    const v1 = vars[k];
                    const v2 = vars[k + 1];
                    order_pos[v1] = pos;
                    order_pos[v2] = pos + 1;
                    permAp[pos] = v1;
                    permAp[pos + 1] = v2;
                    Ddiag[pos] = a2;
                    Ddiag[pos + 1] = c2;
                    Dsub[pos] = b2;
                    block2[pos] = true;
                    const t1 = tcols + 1;
                    const t2 = tcols + 2;
                    L[t1 * ldF + k] = 1.0;
                    L[t1 * ldF + k + 1] = 0;
                    L[t2 * ldF + k] = 0;
                    L[t2 * ldF + k + 1] = 1.0;
                    W[t1 * ldF + k] = a2;
                    W[t2 * ldF + k] = b2;
                    W[t1 * ldF + k + 1] = b2;
                    W[t2 * ldF + k + 1] = c2;
                    {
                        var i = k + 2;
                        while (i <= P) : (i += 1) {
                            const xi = ucol[i];
                            const yi = ycol[i];
                            const l1 = (c2 * xi - b2 * yi) * detinv;
                            const l2 = (a2 * yi - b2 * xi) * detinv;
                            L[t1 * ldF + i] = l1;
                            L[t2 * ldF + i] = l2;
                            W[t1 * ldF + i] = l1 * a2 + l2 * b2;
                            W[t2 * ldF + i] = l1 * b2 + l2 * c2;
                        }
                    }
                    Lp_raw[pos] = @intCast(lnnz);
                    try lstore.ensure(lnnz + 2 * (P - k));
                    lstore.push(@intCast(v1), 1.0);
                    lnnz += 1;
                    {
                        var i = k + 2;
                        while (i <= P) : (i += 1) {
                            const l1 = L[t1 * ldF + i];
                            if (l1 != 0) {
                                lstore.push(@intCast(vars[i]), l1);
                                lnnz += 1;
                            }
                        }
                    }
                    Lp_raw[pos + 1] = @intCast(lnnz);
                    lstore.push(@intCast(v2), 1.0);
                    lnnz += 1;
                    {
                        var i = k + 2;
                        while (i <= P) : (i += 1) {
                            const l2 = L[t2 * ldF + i];
                            if (l2 != 0) {
                                lstore.push(@intCast(vars[i]), l2);
                                lnnz += 1;
                            }
                        }
                    }
                    tcols += 2;
                    k += 2;
                }

                if (tcols >= nb or k > cand_hi) {
                    if (tcols > 0 and k <= P) {
                        triUpdate(F, ldF, W, L, k, P, tcols);
                    }
                    tcols = 0;
                }
            }
            if (tcols > 0 and k <= P) {
                triUpdate(F, ldF, W, L, k, P, tcols);
            }

            if (k <= P) {
                const mC = P - k + 1;
                const active = try contrib_alloc.alloc(usize, mC);
                @memcpy(active, vars[k .. k + mC]);
                const cvals = try contrib_alloc.alloc(Real, (mC * (mC + 1)) / 2);
                const contrib_work = (mC * (mC + 1)) / 2;
                if (nt > 1 and spin_pool.current() != null and mC >= 32 and contrib_work >= 4096) {
                    const CopyCtx = struct {
                        F: []const Real,
                        ldF: usize,
                        k: usize,
                        mC: usize,
                        cvals: []Real,
                        fn run(c: *@This(), lo: usize, hi: usize) void {
                            var idx = lo;
                            while (idx < hi) : (idx += 1) {
                                const col = c.k + idx;
                                const ncol = c.mC - idx;
                                const out0 = idx * (2 * c.mC - idx + 1) / 2;
                                const fbase = col * c.ldF;
                                copyVec(
                                    c.cvals[out0 .. out0 + ncol],
                                    c.F[fbase + col .. fbase + col + ncol],
                                );
                            }
                        }
                    };
                    var cctx = CopyCtx{ .F = F, .ldF = ldF, .k = k, .mC = mC, .cvals = cvals };
                    const nchunks = dense_core.chunksFor(contrib_work, mC, .{ .threads = nt });
                    dense_core.runChunked(CopyCtx, &cctx, mC, nchunks, CopyCtx.run, null);
                } else {
                    var out0: usize = 0;
                    var jc: usize = 1;
                    while (jc <= mC) : (jc += 1) {
                        const col = k + jc - 1;
                        const ncol = mC - jc + 1;
                        const fbase = col * ldF;
                        copyVec(
                            cvals[out0 .. out0 + ncol],
                            F[fbase + col .. fbase + col + ncol],
                        );
                        out0 += ncol;
                    }
                }
                var nd: usize = 0;
                {
                    var tv2 = k;
                    while (tv2 <= P) : (tv2 += 1) {
                        if (fullsum[tv2]) nd += 1;
                    }
                }
                const delayed_out = try contrib_alloc.alloc(usize, nd);
                {
                    var dout: usize = 0;
                    var tv2 = k;
                    while (tv2 <= P) : (tv2 += 1) {
                        if (fullsum[tv2]) {
                            delayed_out[dout] = vars[tv2];
                            dout += 1;
                        }
                    }
                }
                const blk = try contrib_alloc.create(Contribution);
                blk.* = .{ .vars = active, .C = cvals, .delayed = delayed_out };
                contrib[j] = blk;
            } else {
                contrib[j] = null;
            }

            // Reset the position map for this front.
            t = 1;
            while (t <= P) : (t += 1) posmap[vars[t]] = 0;
        }
    }

    if (next_pos != n + 1) return error.IncompleteElimination;
    spin_pool.end(spool_opt);
    spool_opt = null;

    // Map L row indices from Ap-variable space to pivot positions and sort.
    Lp_raw[n + 1] = @intCast(lnnz);
    {
        var q: usize = 1;
        while (q < lnnz) : (q += 1) {
            const old: usize = @intCast(lstore.li[q]);
            lstore.li[q] = @intCast(order_pos[old]);
        }
    }
    sortColumns(lstore.li, lstore.lx, Lp_raw, n, sort_bits, sort_dense);

    // Full permutation p_out[pos] = p_in[permAp[pos]] and its inverse.
    const p_out = try allocator.alloc(Index, n + 1);
    errdefer allocator.free(p_out);
    p_out[0] = 0;
    const ip_out = try allocator.alloc(Index, n + 1);
    errdefer allocator.free(ip_out);
    @memset(ip_out, 0);
    {
        var pos: usize = 1;
        while (pos <= n) : (pos += 1) {
            const pv = p_in[permAp[pos]];
            p_out[pos] = pv;
            ip_out[@intCast(pv)] = @intCast(pos);
        }
    }

    // Hand the L buffers to the returned factor: direct small allocations,
    // otherwise copy from the scratch arena into exact-size allocations.
    var Li: []Index = undefined;
    var Lx: []Real = undefined;
    var l_owned = false;
    errdefer if (l_owned) {
        allocator.free(Li);
        allocator.free(Lx);
    };
    if (direct_l) {
        lstore.li = lstore.li[0..lnnz];
        lstore.lx = lstore.lx[0..lnnz];
        Li = lstore.li;
        Lx = lstore.lx;
        lstore.cap = 0;
        l_owned = true;
    } else {
        Li = try allocator.alloc(Index, lnnz);
        errdefer allocator.free(Li);
        Lx = try allocator.alloc(Real, lnnz);
        errdefer allocator.free(Lx);
        @memcpy(Li, lstore.li[0..lnnz]);
        @memcpy(Lx, lstore.lx[0..lnnz]);
        l_owned = true;
    }

    return .{
        .n = n,
        .Lp = Lp_raw,
        .Li = Li,
        .Lx = Lx,
        .Ddiag = Ddiag,
        .Dsub = Dsub,
        .block2 = block2,
        .p = p_out,
        .ip = ip_out,
        .inertia = bkInertia(Ddiag, Dsub, block2, n),
    };
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

const solve_tol: Real = if (@sizeOf(Real) == 4) 1e-4 else 1e-9;

fn symMatFromDense(allocator: std.mem.Allocator, a: []const Real, n: usize) !matrices.Mat {
    const colptr = try allocator.alloc(Index, n + 1);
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
        .dim = 0,
        .N = 0,
        .n = @intCast(n),
        .nnz = @intCast(rowval.items.len),
        .colptr = colptr,
        .rowval = try rowval.toOwnedSlice(allocator),
        .nzval = try nzval.toOwnedSlice(allocator),
    };
}

fn identityPerm(allocator: std.mem.Allocator, n: usize) ![]Index {
    const p = try allocator.alloc(Index, n + 1);
    p[0] = 0;
    var i: usize = 1;
    while (i <= n) : (i += 1) p[i] = @intCast(i);
    return p;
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

fn denseNorm(a: []const Real, n: usize) Real {
    var nrm: Real = 0;
    for (0..n * n) |i| nrm += a[i] * a[i];
    return @sqrt(nrm);
}

test "pivoted MF: small indefinite matrix with 1x1 and 2x2 pivots" {
    const allocator = testing.allocator;
    const n = 4;
    // Indefinite: a11 = 0 forces a 2x2 pivot on (1,2); later columns give 1x1.
    const a = [_]Real{
        0, 2, 0, 0,
        2, 0, 1, 0,
        0, 1, 3, 1,
        0, 0, 1, -2,
    };
    var m = try symMatFromDense(allocator, &a, n);
    defer m.deinit(allocator);
    const p = try identityPerm(allocator, n);
    defer allocator.free(p);
    var f = try factorizePermuted(allocator, &m, p, .{});
    defer f.deinit(allocator);

    try testing.expect(f.block2[1]);
    // Inertia of this matrix: two positive, two negative eigenvalues.
    try testing.expectEqual([3]i64{ 2, 2, 0 }, f.inertia);
    try testing.expectEqual(@as(usize, n), f.n);

    const b_orig = [_]Real{ 1, -2, 3, 0.5 };
    var x = b_orig;
    try f.solve(allocator, &x);
    const resid = denseResidual(&a, &x, &b_orig, n);
    try testing.expect(resid < solve_tol * @max(denseNorm(&a, n) * @sqrt(@as(Real, @floatFromInt(n))), 1));
}

fn reconstructLdlt(allocator: std.mem.Allocator, f: *const Factor, out: []Real) !void {
    const n = f.n;
    if (out.len != n * n) return error.BadDimension;
    const L = try allocator.alloc(Real, n * n);
    defer allocator.free(L);
    const D = try allocator.alloc(Real, n * n);
    defer allocator.free(D);
    const tmp = try allocator.alloc(Real, n * n);
    defer allocator.free(tmp);
    @memset(L, 0);
    @memset(D, 0);
    for (0..n) |i| L[i * n + i] = 1;
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        var q: usize = @as(usize, @intCast(f.Lp[j])) + 1;
        const end: usize = @intCast(f.Lp[j + 1]);
        while (q < end) : (q += 1) {
            L[(@as(usize, @intCast(f.Li[q])) - 1) * n + (j - 1)] = f.Lx[q];
        }
    }
    var k: usize = 1;
    while (k <= n) {
        D[(k - 1) * n + (k - 1)] = f.Ddiag[k];
        if (f.block2[k]) {
            D[(k - 1) * n + k] = f.Dsub[k];
            D[k * n + (k - 1)] = f.Dsub[k];
            D[k * n + k] = f.Ddiag[k + 1];
            k += 2;
        } else {
            k += 1;
        }
    }
    for (0..n) |col| {
        for (0..n) |row| {
            var s: Real = 0;
            for (0..n) |c| s += L[row * n + c] * D[c * n + col];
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

test "pivoted MF: multifrontal extend-add and non-identity permutation" {
    const allocator = testing.allocator;
    const n = 20;
    var a: [20 * 20]Real = undefined;
    @memset(&a, 0);
    for (0..n) |i| {
        a[i * n + i] = if (i % 3 == 0) -3.0 else 4.0;
        if (i + 1 < n) {
            a[i * n + (i + 1)] = 0.75;
            a[(i + 1) * n + i] = 0.75;
        }
    }
    // interleaved 1-based permutation
    const p = try allocator.alloc(Index, n + 1);
    defer allocator.free(p);
    p[0] = 0;
    for (0..n) |i| p[i + 1] = @intCast(if (i % 2 == 0) (i / 2) + 1 else (n / 2 + i / 2 + 1));
    // ap = A[p, p]
    var ap: [20 * 20]Real = undefined;
    @memset(&ap, 0);
    for (0..n) |jj| {
        for (0..n) |ii| {
            const src_i: usize = @intCast(p[ii + 1] - 1);
            const src_j: usize = @intCast(p[jj + 1] - 1);
            ap[ii * n + jj] = a[src_i * n + src_j];
        }
    }
    var m = try symMatFromDense(allocator, &ap, n);
    defer m.deinit(allocator);
    var f = try factorizePermuted(allocator, &m, p, .{});
    defer f.deinit(allocator);

    // Reconstruction: L D Lᵀ = A[full_p, full_p].
    const rec = try allocator.alloc(Real, n * n);
    defer allocator.free(rec);
    try reconstructLdlt(allocator, &f, rec);
    var err2: Real = 0;
    var nrm2: Real = 0;
    for (0..n) |jj| {
        for (0..n) |ii| {
            const src_i: usize = @intCast(f.p[ii + 1] - 1);
            const src_j: usize = @intCast(f.p[jj + 1] - 1);
            const want = a[src_i * n + src_j];
            const d = rec[ii * n + jj] - want;
            err2 += d * d;
            nrm2 += want * want;
        }
    }
    try testing.expect(@sqrt(err2) <= solve_tol * @max(@sqrt(nrm2), 1));

    // Solve residual in the original ordering.
    var b_orig: [20]Real = undefined;
    @memset(&b_orig, 1.0);
    var x = b_orig;
    try f.solve(allocator, &x);
    const resid = denseResidual(&a, &x, &b_orig, n);
    try testing.expect(resid < solve_tol * @max(denseNorm(&a, n) * @sqrt(@as(Real, @floatFromInt(n))), 1));
}

test "pivoted MF: delayed pivots across supernodes (arrow-like saddle)" {
    const allocator = testing.allocator;
    const n = 18;
    var a: [18 * 18]Real = undefined;
    @memset(&a, 0);
    // First variable has a structurally zero diagonal and couples only to the
    // last variable (external to its own singleton supernode), forcing a delay;
    // the last supernode collects every child contribution.
    a[0 * n + (n - 1)] = 1.0;
    a[(n - 1) * n + 0] = 1.0;
    for (1..n - 1) |i| {
        a[i * n + i] = 4.0;
        a[i * n + (n - 1)] = 1.0;
        a[(n - 1) * n + i] = 1.0;
    }
    a[(n - 1) * n + (n - 1)] = 5.0;
    var m = try symMatFromDense(allocator, &a, n);
    defer m.deinit(allocator);
    const p = try identityPerm(allocator, n);
    defer allocator.free(p);
    var f = try factorizePermuted(allocator, &m, p, .{});
    defer f.deinit(allocator);

    const rec = try allocator.alloc(Real, n * n);
    defer allocator.free(rec);
    try reconstructLdlt(allocator, &f, rec);
    var err2: Real = 0;
    var nrm2: Real = 0;
    for (0..n) |jj| {
        for (0..n) |ii| {
            const src_i: usize = @intCast(f.p[ii + 1] - 1);
            const src_j: usize = @intCast(f.p[jj + 1] - 1);
            const want = a[src_i * n + src_j];
            const d = rec[ii * n + jj] - want;
            err2 += d * d;
            nrm2 += want * want;
        }
    }
    try testing.expect(@sqrt(err2) <= solve_tol * @max(@sqrt(nrm2), 1));

    var b_orig: [18]Real = undefined;
    var x: [18]Real = undefined;
    for (0..n) |i| {
        b_orig[i] = 1.0 + @as(Real, @floatFromInt(i));
        x[i] = b_orig[i];
    }
    try f.solve(allocator, &x);
    const resid = denseResidual(&a, &x, &b_orig, n);
    try testing.expect(resid < solve_tol * @max(denseNorm(&a, n) * @sqrt(@as(Real, @floatFromInt(n))), 1));
    try testing.expectEqual(@as(usize, n), @as(usize, @intCast(f.inertia[0] + f.inertia[1] + f.inertia[2])));
}

test "pivoted MF: zero-diagonal KKT saddle matrix" {
    const allocator = testing.allocator;
    const n = 5;
    // [ H  Aᵀ ; A  0 ] with H SPD-ish 3x3, A 2x3 full row rank.
    const a = [_]Real{
        4, 1, 0, 1, 0,
        1, 5, 1, 0, 1,
        0, 1, 6, 1, 1,
        1, 0, 1, 0, 0,
        0, 1, 1, 0, 0,
    };
    var m = try symMatFromDense(allocator, &a, n);
    defer m.deinit(allocator);
    const p = try identityPerm(allocator, n);
    defer allocator.free(p);
    var f = try factorizePermuted(allocator, &m, p, .{});
    defer f.deinit(allocator);

    // Saddle point: 3 positive, 2 negative eigenvalues.
    try testing.expectEqual([3]i64{ 3, 2, 0 }, f.inertia);

    const b_orig = [_]Real{ 1, -1, 2, 0.5, -0.25 };
    var x = b_orig;
    try f.solve(allocator, &x);
    const resid = denseResidual(&a, &x, &b_orig, n);
    try testing.expect(resid < solve_tol * @max(denseNorm(&a, n) * @sqrt(@as(Real, @floatFromInt(n))), 1));
    try testing.expect(f.factorNnz() > 0);
}
