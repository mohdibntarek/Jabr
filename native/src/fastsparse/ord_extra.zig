//! Remaining fill-reducing orderings for the sparse Cholesky scaffold:
//! faithful SuiteSparse-style AMD (`amd_faithful.jl` + `amd.jl`'s dense-row
//! reduction/expansion), COLAMD (`colamd.jl`), and nested dissection
//! (`nested_dissection.jl`).
//!
//! Small matrices (n <= 64) and the AMD / nested-dissection orderings are
//! ports of the user's own Jabr sources (`Jabr/Direct/ordering/...`),
//! preserving every tie-break so their returned permutations are *identical*
//! to Jabr's. COLAMD on larger patterns uses a direct Zig port of the
//! SuiteSparse-style COLAMD algorithm and column-count routine ideas from
//! faer 0.24.4 (MIT-licensed, `sparse/linalg/colamd.rs` and `qr.rs`), giving
//! the same ordering quality at ~3x lower ordering cost. Published algorithm
//! references behind the Jabr code:
//!   * Amestoy, Davis & Duff, *An Approximate Minimum Degree Ordering
//!     Algorithm*, SIAM J. Matrix Anal. Appl. 17(4), 1996 (faithful AMD).
//!   * Davis, *Direct Methods for Sparse Linear Systems*, Ch. 6-7 (COLAMD /
//!     QR symbolic reach); George, 1973; Lipton, Rose & Tarjan, 1979
//!     (geometric nested dissection via level-structure separators).
//!
//! Conventions match `amd.zig`: 1-based CSC/adjacency positions inside the
//! algorithms, `i64` internals to mirror Julia's `Int`, and configured
//! `types.Index` (`i64` by default) public permutations/adjacency arrays
//! (`p[new] = old`, dummy slot at index 0) and `types.Real` values.

const std = @import("std");
const matrices = @import("matrices.zig");
const symbolic = @import("symbolic.zig");
const amd = @import("amd.zig");
const types = @import("types.zig");

fn toUsize(v: u64) !usize {
    return std.math.cast(usize, v) orelse error.SizeOverflow;
}

fn allocI(allocator: std.mem.Allocator, len: usize) ![]i64 {
    const s = try allocator.alloc(i64, len);
    @memset(s, 0);
    return s;
}

/// FLIP(i) = -i - 2 (an involution; maps a list start to its absorbed marker
/// and back). Matches `_flip` in `amd_faithful.jl`.
inline fn flip(i: i64) i64 {
    return -i - 2;
}

const unflip = flip;

// ---------------------------------------------------------------------------
// Normalized CSC ("Julia layout": 1-based positions, dummy slots)
// ---------------------------------------------------------------------------

const Csc = struct {
    n: usize,
    /// colptr[i]..colptr[i+1]-1 are 1-based positions in `rowval`; len n+2.
    colptr: []i64,
    /// 1-based row indices, len nnz+1, index 0 dummy.
    rowval: []i64,
    nnz: usize,

    fn fromMat(allocator: std.mem.Allocator, mat: *const matrices.Mat) !Csc {
        const n = try toUsize(mat.n);
        const nnz = try toUsize(mat.nnz);
        if (mat.colptr.len != n + 1 or mat.rowval.len != nnz) return error.BadMatrix;

        const colptr = try allocator.alloc(i64, n + 2);
        errdefer allocator.free(colptr);
        @memset(colptr, 0);
        var i: usize = 1;
        while (i <= n + 1) : (i += 1) colptr[i] = @intCast(mat.colptr[i - 1]);

        const rowval = try allocator.alloc(i64, nnz + 1);
        errdefer allocator.free(rowval);
        rowval[0] = 0;
        var k: usize = 0;
        while (k < nnz) : (k += 1) rowval[k + 1] = @intCast(mat.rowval[k]);

        return .{ .n = n, .colptr = colptr, .rowval = rowval, .nnz = nnz };
    }
};

/// Growable 1-based i64 vector (index 0 is a dummy slot).
const IVec = struct {
    allocator: std.mem.Allocator,
    items: []i64,
    len: usize,

    fn init(allocator: std.mem.Allocator, cap: usize) !IVec {
        const c = @max(cap, 16);
        const items = try allocator.alloc(i64, c);
        @memset(items, 0);
        return .{ .allocator = allocator, .items = items, .len = 1 };
    }

    fn append(self: *IVec, v: i64) !void {
        if (self.len == self.items.len) {
            self.items = try self.allocator.realloc(self.items, self.items.len * 2 + 8);
        }
        self.items[self.len] = v;
        self.len += 1;
    }

    fn reserve(self: *IVec, cap: usize) !void {
        if (self.items.len < cap) {
            self.items = try self.allocator.realloc(self.items, cap);
        }
    }

    fn count(self: *const IVec) usize {
        return self.len - 1;
    }
};

/// Growable 0-based i64 list (scratch sequences such as `newlist`).
const IList = struct {
    allocator: std.mem.Allocator,
    items: []i64,
    len: usize = 0,

    fn init(allocator: std.mem.Allocator, cap: usize) !IList {
        const c = @max(cap, 16);
        return .{ .allocator = allocator, .items = try allocator.alloc(i64, c) };
    }

    fn append(self: *IList, v: i64) !void {
        if (self.len == self.items.len) {
            self.items = try self.allocator.realloc(self.items, self.items.len * 2 + 8);
        }
        self.items[self.len] = v;
        self.len += 1;
    }

    fn clear(self: *IList) void {
        self.len = 0;
    }
};

// ---------------------------------------------------------------------------
// Off-diagonal degree + dense-row reduction (amd.jl `countoff`, `_amd_reduce`)
// ---------------------------------------------------------------------------

fn countoff(csc: *const Csc, i: i64) i64 {
    var d: i64 = 0;
    var c: i64 = csc.colptr[@intCast(i)];
    const end: i64 = csc.colptr[@intCast(i + 1)];
    while (c < end) : (c += 1) {
        if (csc.rowval[@intCast(c)] != i) d += 1;
    }
    return d;
}

const Reduction = struct {
    n: usize,
    colptr: []i64,
    rowval: []i64,
    nnz: usize,
    /// 0-based map reduced -> original, len m.
    mapnew: []i64,
    ndense: usize,
};

fn reduceCsc(
    scratch: std.mem.Allocator,
    src: *const Csc,
    degcount: []const i64,
    dthresh: f64,
) !Reduction {
    const n = src.n;
    var ndense: usize = 0;
    var i: usize = 1;
    while (i <= n) : (i += 1) {
        if (@as(f64, @floatFromInt(degcount[i])) > dthresh) ndense += 1;
    }

    const m = n - ndense;
    const mapnew = try scratch.alloc(i64, m);
    if (ndense == 0) {
        i = 0;
        while (i < n) : (i += 1) mapnew[i] = @intCast(i);
        return .{
            .n = n,
            .colptr = src.colptr,
            .rowval = src.rowval,
            .nnz = src.nnz,
            .mapnew = mapnew,
            .ndense = 0,
        };
    }

    const mapold = try allocI(scratch, n + 1);
    var kk: i64 = 0;
    i = 1;
    while (i <= n) : (i += 1) {
        if (@as(f64, @floatFromInt(degcount[i])) <= dthresh) {
            mapnew[@intCast(kk)] = @intCast(i - 1);
            mapold[i] = kk + 1; // 1-based reduced index
            kk += 1;
        }
    }

    // Count reduced entries per column; original rows ascending and `mapold`
    // monotone, so each reduced column stays ascending (no sort needed).
    const colptr = try allocI(scratch, m + 2);
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const jj = mapold[j];
        if (jj == 0) continue;
        var c: i64 = src.colptr[j];
        const end: i64 = src.colptr[j + 1];
        while (c < end) : (c += 1) {
            const r: usize = @intCast(src.rowval[@intCast(c)]);
            if (mapold[r] != 0) colptr[@intCast(jj + 1)] += 1;
        }
    }
    colptr[1] = 1;
    var jj: usize = 1;
    while (jj <= m) : (jj += 1) colptr[jj + 1] += colptr[jj];
    const nnzred: usize = @intCast(colptr[m + 1] - 1);

    const rowval = try allocI(scratch, nnzred + 1);
    const fill = try allocI(scratch, m + 1);
    @memcpy(fill, colptr[0 .. m + 1]);
    j = 1;
    while (j <= n) : (j += 1) {
        const j2 = mapold[j];
        if (j2 == 0) continue;
        var c: i64 = src.colptr[j];
        const end: i64 = src.colptr[j + 1];
        while (c < end) : (c += 1) {
            const r: usize = @intCast(src.rowval[@intCast(c)]);
            const mapped = mapold[r];
            if (mapped != 0) {
                rowval[@intCast(fill[@intCast(j2)])] = mapped;
                fill[@intCast(j2)] += 1;
            }
        }
    }

    return .{
        .n = m,
        .colptr = colptr,
        .rowval = rowval,
        .nnz = nnzred,
        .mapnew = mapnew,
        .ndense = ndense,
    };
}

// ---------------------------------------------------------------------------
// Faithful SuiteSparse-style AMD core (`_amd_faithful`)
// ---------------------------------------------------------------------------

fn clearFlag(comptime T: type, w: []T, wflg_in: T, n: usize) T {
    var wflg = wflg_in;
    if (wflg < 2 or wflg >= std.math.maxInt(T) - @as(T, @intCast(n))) {
        for (w) |*x| {
            if (x.* != 0) x.* = 1;
        }
        wflg = 2;
    }
    return wflg;
}

/// Garbage collection of the quotient-graph workspace (`_amd_gc!`): move
/// every live list (principal supervariable or element with `pe >= 0`) to the
/// front, preserving node order, and truncate.
fn gcFaithful(
    comptime T: type,
    iw: []T,
    pe: []T,
    len: []const T,
    nv: []const T,
    n: usize,
    scratch_buf: []T,
) usize {
    var live: usize = 0;
    for (0..n) |i| {
        if (nv[i] > 0 and pe[i] >= 0) live += @intCast(len[i]);
    }
    var pfree: usize = 1;
    for (0..n) |i| {
        if (nv[i] > 0 and pe[i] >= 0) {
            const pstart: usize = @intCast(pe[i]);
            const plen: usize = @intCast(len[i]);
            @memcpy(scratch_buf[pfree .. pfree + plen], iw[pstart .. pstart + plen]);
            pe[i] = @intCast(pfree);
            pfree += plen;
        }
    }
    @memcpy(iw[1 .. live + 1], scratch_buf[1 .. live + 1]);
    return live + 1;
}

/// Port of `_amd_faithful(n, colptr, rowval, deg, dthresh, aggressive)`.
/// `colptr`/`rowval` are 1-based CSC positions, `deg` is 0-based (len n).
/// Returns a 0-based permutation `perm[new] = old`.
fn allocT(comptime T: type, allocator: std.mem.Allocator, len: usize) ![]T {
    const s = try allocator.alloc(T, len);
    @memset(s, 0);
    return s;
}

inline fn flipT(comptime T: type, i: T) T {
    return -i - 2;
}

inline fn unflipT(comptime T: type, i: T) T {
    return flipT(T, i);
}

fn amdCoreDispatch(
    scratch: std.mem.Allocator,
    m: usize,
    colptr: []const i64,
    rowval: []const i64,
    deg: []const i64,
    dthresh: f64,
    aggressive: bool,
    nnz: usize,
) ![]i64 {
    if (m <= 20000 and nnz <= (1 << 23)) {
        const p32 = try amdFaithfulCoreTyped(i32, scratch, m, colptr, rowval, deg, dthresh, aggressive);
        const out = try scratch.alloc(i64, m);
        for (p32, 0..) |v, i| out[i] = v;
        return out;
    }
    return amdFaithfulCoreTyped(i64, scratch, m, colptr, rowval, deg, dthresh, aggressive);
}

fn amdFaithfulCoreTyped(
    comptime T: type,
    scratch: std.mem.Allocator,
    n: usize,
    colptr: []const i64,
    rowval: []const i64,
    deg: []const i64,
    dthresh: f64,
    aggressive: bool,
) ![]T {
    if (n == 0) return scratch.alloc(T, 0);

    const pe = try allocT(T, scratch, n);
    @memset(pe, -1);
    const len = try allocT(T, scratch, n);
    const elen = try allocT(T, scratch, n);
    const nv = try allocT(T, scratch, n);
    @memset(nv, 1);
    const degree = try allocT(T, scratch, n);
    const w = try allocT(T, scratch, n);
    @memset(w, 1);
    const head = try allocT(T, scratch, n);
    @memset(head, -1);
    const next = try allocT(T, scratch, n);
    @memset(next, -1);
    const last = try allocT(T, scratch, n);
    @memset(last, -1);

    const nnz: usize = @intCast(colptr[n + 1] - 1);
    var iwbudget: usize = 2 * nnz + 4 * n;
    var iw = try scratch.alloc(T, 2 * iwbudget + 2);
    iw[0] = 0;
    var iwlen: usize = 1;
    var scratch_buf = try scratch.alloc(T, 2 * iwbudget + 2);

    // ---- store adjacency of A+A' (off-diagonal, deduplicated) ----
    const marked = try allocT(T, scratch, n);
    var i: usize = 0;
    while (i < n) : (i += 1) {
        pe[i] = @intCast(iwlen);
        var c: T = @intCast(colptr[i + 1]);
        const end: T = @intCast(colptr[i + 2]);
        while (c < end) : (c += 1) {
            const j: usize = @intCast(rowval[@intCast(c)] - 1);
            if (j != i and marked[j] != @as(T, @intCast(i + 1))) {
                marked[j] = @intCast(i + 1);
                iw[iwlen] = @intCast(j);
                iwlen += 1;
            }
        }
        len[i] = @intCast(deg[i]);
        degree[i] = @intCast(deg[i]);
    }

    // ---- initialize degree lists; eliminate empty and dense rows ----
    var nel: T = 0;
    i = 0;
    while (i < n) : (i += 1) {
        const d: T = @intCast(deg[i]);
        if (d == 0) {
            elen[i] = flipT(T, 1);
            nel += 1;
            pe[i] = -1;
            w[i] = 0;
        } else if (@as(f64, @floatFromInt(d)) > dthresh) {
            nv[i] = 0;
            elen[i] = -1;
            nel += 1;
            pe[i] = -1;
        } else {
            const inext = head[@intCast(d)];
            if (inext != -1) last[@intCast(inext)] = @intCast(i);
            next[i] = inext;
            head[@intCast(d)] = @intCast(i);
        }
    }

    var mindeg: T = 0;
    var wflg: T = 2;
    var lemax: T = 0;
    const newlist = try scratch.alloc(T, n + 1);
    const kept_e = try scratch.alloc(T, n + 1);
    const kept_s = try scratch.alloc(T, n + 1);

    const ni: T = @intCast(n);

    // ---- main loop ----
    while (nel < ni) {
        // select pivot of minimum degree
        var me: T = -1;
        var d: T = mindeg;
        while (d <= ni - 1) : (d += 1) {
            me = head[@intCast(d)];
            if (me != -1) {
                mindeg = d;
                break;
            }
        }
        std.debug.assert(me != -1);
        const inext = next[@intCast(me)];
        if (inext != -1) last[@intCast(inext)] = -1;
        head[@intCast(mindeg)] = inext;

        const elenme = elen[@intCast(me)];
        var nvpiv = nv[@intCast(me)];
        std.debug.assert(nvpiv > 0);
        nel += nvpiv;

        // ---- garbage collection: compact iw if it outgrew the budget ----
        if (iwlen - 1 > iwbudget) {
            iwlen = gcFaithful(T, iw, pe, len, nv, n, scratch_buf);
            if (iwlen - 1 > iwbudget) {
                iwbudget = 2 * (iwlen - 1);
                const newcap = 2 * iwbudget + 2;
                const new_iw = try scratch.alloc(T, newcap);
                @memcpy(new_iw[0..iwlen], iw[0..iwlen]);
                iw = new_iw;
                scratch_buf = try scratch.alloc(T, newcap);
            }
        }

        // ---- construct new element ----
        nv[@intCast(me)] = -nvpiv;
        var degme: T = 0;
        var nnew: usize = 0;
        const slenme = len[@intCast(me)] - elenme;
        const p: usize = @intCast(pe[@intCast(me)]);
        var k1: T = 0;
        while (k1 < elenme) : (k1 += 1) {
            const e = iw[p + @as(usize, @intCast(k1))];
            var idx: T = pe[@intCast(e)];
            const eend: T = pe[@intCast(e)] + len[@intCast(e)];
            while (idx < eend) : (idx += 1) {
                const ii: usize = @intCast(iw[@intCast(idx)]);
                if (elen[ii] >= 0) {
                    const nvi = nv[ii];
                    if (nvi > 0) {
                        degme += nvi;
                        nv[ii] = -nvi;
                        newlist[nnew] = @intCast(ii);
                        nnew += 1;
                        const ilast = last[ii];
                        const inext2 = next[ii];
                        if (inext2 != -1) last[@intCast(inext2)] = ilast;
                        if (ilast != -1) {
                            next[@intCast(ilast)] = inext2;
                        } else {
                            head[@intCast(degree[ii])] = inext2;
                        }
                    }
                }
            }
            pe[@intCast(e)] = flipT(T, me);
            w[@intCast(e)] = 0;
        }
        var k2: T = 0;
        while (k2 < slenme) : (k2 += 1) {
            const ii: usize = @intCast(iw[p + @as(usize, @intCast(elenme + k2))]);
            if (elen[ii] >= 0) {
                const nvi = nv[ii];
                if (nvi > 0) {
                    degme += nvi;
                    nv[ii] = -nvi;
                    newlist[nnew] = @intCast(ii);
                    nnew += 1;
                    const ilast = last[ii];
                    const inext2 = next[ii];
                    if (inext2 != -1) last[@intCast(inext2)] = ilast;
                    if (ilast != -1) {
                        next[@intCast(ilast)] = inext2;
                    } else {
                        head[@intCast(degree[ii])] = inext2;
                    }
                }
            }
        }

        const pme1 = iwlen;
        for (newlist[0..nnew]) |x| {
            iw[iwlen] = x;
            iwlen += 1;
        }
        degree[@intCast(me)] = degme;
        pe[@intCast(me)] = @intCast(pme1);
        // `len = pme2 - pme1 + 1` with pme2 = length(iw)-1 after the append;
        // in index terms that is exactly the number of positions just written.
        len[@intCast(me)] = @intCast(iwlen - pme1);
        elen[@intCast(me)] = flipT(T, nvpiv + degme);

        // ---- Scan 1: compute W[e] - wflg = |Le \ Lme| ----
        wflg = clearFlag(T, w, wflg, n);
        for (newlist[0..nnew]) |x| {
            const ii: usize = @intCast(x);
            const eln = elen[ii];
            if (eln > 0) {
                const nvi = -nv[ii];
                const wnvi = wflg - nvi;
                var p2: T = pe[ii];
                const p2end: T = p2 + eln;
                while (p2 < p2end) : (p2 += 1) {
                    const e: usize = @intCast(iw[@intCast(p2)]);
                    var we = w[e];
                    if (we >= wflg) {
                        we -= nvi;
                    } else if (we != 0) {
                        we = degree[e] + wnvi;
                    }
                    w[e] = we;
                }
            }
        }

        // ---- Scan 2: degree update, element absorption, mass elimination ----
        for (newlist[0..nnew]) |x| {
            const ii: usize = @intCast(x);
            const p1: T = pe[ii];
            const p2: T = p1 + elen[ii] - 1;
            const p4: T = p1 + len[ii] - 1;
            var hash: T = 0;
            var dg: T = 0;
            var nke: usize = 0;
            var nks: usize = 0;
            var p3 = p1;
            while (p3 <= p2) : (p3 += 1) {
                const e: usize = @intCast(iw[@intCast(p3)]);
                const we = w[e];
                if (we == 0) continue;
                const dext = we - wflg;
                if (aggressive and dext <= 0) {
                    pe[e] = flipT(T, me);
                    w[e] = 0;
                } else {
                    dg += dext;
                    kept_e[nke] = @intCast(e);
                    nke += 1;
                    hash += @intCast(e);
                }
            }
            p3 = p2 + 1;
            while (p3 <= p4) : (p3 += 1) {
                const j: usize = @intCast(iw[@intCast(p3)]);
                const nvj = nv[j];
                if (nvj > 0) {
                    dg += nvj;
                    kept_s[nks] = @intCast(j);
                    nks += 1;
                    hash += @intCast(j);
                }
            }

            if (nke == 0 and nks == 0) {
                // mass elimination: absorb i into me
                pe[ii] = flipT(T, me);
                const nvi = -nv[ii];
                degme -= nvi;
                nvpiv += nvi;
                nel += nvi;
                nv[ii] = 0;
                elen[ii] = -1;
            } else {
                degree[ii] = @min(degree[ii], dg);
                // rebuild i's list in fresh space: [me] + kept_e + kept_s
                pe[ii] = @intCast(iwlen);
                iw[iwlen] = me;
                iwlen += 1;
                for (kept_e[0..nke]) |e| {
                    iw[iwlen] = e;
                    iwlen += 1;
                }
                for (kept_s[0..nks]) |sj| {
                    iw[iwlen] = sj;
                    iwlen += 1;
                }
                elen[ii] = @intCast(nke + 1);
                len[ii] = @intCast(nke + nks + 1);
                if (aggressive) {
                    const h: usize = @intCast(@mod(hash, ni));
                    const j = head[h];
                    if (j <= -1) {
                        next[ii] = flipT(T, j);
                        head[h] = flipT(T, @intCast(ii));
                    } else {
                        next[ii] = last[@intCast(j)];
                        last[@intCast(j)] = @intCast(ii);
                    }
                    last[ii] = @intCast(h);
                }
            }
        }

        degree[@intCast(me)] = degme;
        if (degme > lemax) lemax = degme;
        wflg += lemax;

        // ---- supervariable detection (aggressive absorption) ----
        if (aggressive) {
            for (newlist[0..nnew]) |x| {
                const ii0: usize = @intCast(x);
                if (nv[ii0] >= 0) continue;
                const h: usize = @intCast(last[ii0]);
                const j = head[h];
                var ii: T = undefined;
                if (j == -1) {
                    ii = -1;
                } else if (j < -1) {
                    ii = unflipT(T, j);
                    head[h] = -1;
                } else {
                    ii = last[@intCast(j)];
                    last[@intCast(j)] = -1;
                }
                while (ii != -1 and next[@intCast(ii)] != -1) {
                    const iiu: usize = @intCast(ii);
                    const ln = len[iiu];
                    const eln = elen[iiu];
                    var p3: T = pe[iiu] + 1;
                    const pend: T = pe[iiu] + ln;
                    while (p3 < pend) : (p3 += 1) {
                        w[@intCast(iw[@intCast(p3)])] = wflg;
                    }
                    var jlast = ii;
                    var jj = next[iiu];
                    while (jj != -1) {
                        const jju: usize = @intCast(jj);
                        var ok = (len[jju] == ln) and (elen[jju] == eln);
                        var p3b: T = pe[jju] + 1;
                        const pend_b: T = pe[jju] + ln;
                        while (ok and p3b < pend_b) : (p3b += 1) {
                            if (w[@intCast(iw[@intCast(p3b)])] != wflg) ok = false;
                        }
                        if (ok) {
                            pe[jju] = flipT(T, ii);
                            nv[iiu] += nv[jju];
                            nv[jju] = 0;
                            elen[jju] = -1;
                            jj = next[jju];
                            next[@intCast(jlast)] = jj;
                        } else {
                            jlast = jj;
                            jj = next[jju];
                        }
                    }
                    wflg += 1;
                    ii = next[iiu];
                }
            }
        }

        // ---- restore degree lists ----
        var p2: T = @intCast(pme1);
        const nleft: T = ni - nel;
        for (newlist[0..nnew]) |x| {
            const ii: usize = @intCast(x);
            const nvi = -nv[ii];
            if (nvi <= 0) continue;
            nv[ii] = nvi;
            var dg = degree[ii] + degme - nvi;
            const bound = nleft - nvi;
            if (bound < dg) dg = bound;
            const inext2 = head[@intCast(dg)];
            if (inext2 != -1) last[@intCast(inext2)] = @intCast(ii);
            next[ii] = inext2;
            last[ii] = -1;
            head[@intCast(dg)] = @intCast(ii);
            if (dg < mindeg) mindeg = dg;
            degree[ii] = dg;
            iw[@intCast(p2)] = @intCast(ii);
            p2 += 1;
        }

        // ---- finalize element ----
        nv[@intCast(me)] = nvpiv;
        len[@intCast(me)] = p2 - @as(T, @intCast(pme1));
        if (len[@intCast(me)] == 0) {
            pe[@intCast(me)] = -1;
            w[@intCast(me)] = 0;
        }
    }

    // ---- restore Pe and Elen (FLIP both) ----
    for (0..n) |idx| {
        pe[idx] = flipT(T, pe[idx]);
        elen[idx] = flipT(T, elen[idx]);
    }

    // ---- path compression: non-principal variables point to their element ----
    for (0..n) |idx| {
        if (nv[idx] == 0) {
            var j = pe[idx];
            if (j == -1) continue;
            while (nv[@intCast(j)] == 0) j = pe[@intCast(j)];
            const e = j;
            j = @intCast(idx);
            while (nv[@intCast(j)] == 0) {
                const jnext = pe[@intCast(j)];
                pe[@intCast(j)] = e;
                j = jnext;
            }
        }
    }

    // ---- postorder the assembly tree ----
    const child = try allocT(T, scratch, n);
    @memset(child, -1);
    const sibling = try allocT(T, scratch, n);
    @memset(sibling, -1);
    var jj: T = ni - 1;
    while (jj >= 0) : (jj -= 1) {
        const idx: usize = @intCast(jj);
        if (nv[idx] > 0) {
            const parent = pe[idx];
            if (parent != -1) {
                sibling[idx] = child[@intCast(parent)];
                child[@intCast(parent)] = jj;
            }
        }
    }
    // largest child last (Fsize = Elen)
    for (0..n) |idx| {
        if (nv[idx] > 0 and child[idx] != -1) {
            var fprev: T = -1;
            var maxfr: T = -1;
            var bigfprev: T = -1;
            var bigf: T = -1;
            var f = child[idx];
            while (f != -1) {
                const fr = elen[@intCast(f)];
                if (fr >= maxfr) {
                    maxfr = fr;
                    bigfprev = fprev;
                    bigf = f;
                }
                fprev = f;
                f = sibling[@intCast(f)];
            }
            const fnext = sibling[@intCast(bigf)];
            if (fnext != -1) {
                if (bigfprev == -1) {
                    child[idx] = fnext;
                } else {
                    sibling[@intCast(bigfprev)] = fnext;
                }
                sibling[@intCast(bigf)] = -1;
                sibling[@intCast(fprev)] = bigf;
            }
        }
    }

    const order = try allocT(T, scratch, n);
    @memset(order, -1);
    const stack = try allocT(T, scratch, n + 1);
    var k: T = 0;
    for (0..n) |idx| {
        if (pe[idx] == -1 and nv[idx] > 0) {
            var headv: T = 0;
            stack[0] = @intCast(idx);
            while (headv >= 0) {
                const node: usize = @intCast(stack[@intCast(headv)]);
                const f = child[node];
                if (f == -1) {
                    headv -= 1;
                    order[@intCast(k)] = @intCast(node);
                    k += 1;
                } else {
                    child[node] = sibling[@intCast(f)];
                    headv += 1;
                    stack[@intCast(headv)] = f;
                }
            }
        }
    }
    // `k` counts assembly-tree (principal) nodes; non-principal variables are
    // placed afterwards via their absorbing element's position.

    // ---- compute the permutation ----
    const pos = try allocT(T, scratch, n);
    @memset(pos, -1);
    var nel2: T = 0;
    var kk: T = 0;
    while (kk < k) : (kk += 1) {
        const e: usize = @intCast(order[@intCast(kk)]);
        pos[e] = nel2;
        nel2 += nv[e];
    }
    for (0..n) |idx| {
        if (nv[idx] == 0) {
            const e = pe[idx];
            if (e != -1) {
                pos[idx] = pos[@intCast(e)];
                pos[@intCast(e)] += 1;
            } else {
                pos[idx] = nel2;
                nel2 += 1;
            }
        }
    }

    const perm = try scratch.alloc(T, n);
    for (0..n) |idx| perm[@intCast(pos[idx])] = @intCast(idx);
    return perm;
}

fn degDescLess(degcount: []const i64, a: i64, b: i64) bool {
    return degcount[@intCast(a)] > degcount[@intCast(b)];
}

/// Full faithful-AMD entry point: `amd(A; dense = 10, aggressive, variant =
/// :faithful)`. Dense rows (off-diagonal degree > max(16, 10*sqrt(n))) are
/// removed before the core run and appended last in stable descending-degree
/// order.
/// Faithful AMD with precomputed 1-based off-diagonal degrees (`degrees[1..n]`
/// for the columns of `mat`), reusing the degree vector of the sorted
/// structural pattern (`_structural_sym_deg`) as Julia's `amd(G; degrees=deg)`
/// does in `_lu_order_and_natfill`.
threadlocal var ord_temp_arena_state: ?std.heap.ArenaAllocator = null;

fn ordTempScratch() std.mem.Allocator {
    if (ord_temp_arena_state == null) {
        ord_temp_arena_state = std.heap.ArenaAllocator.init(@import("alloc.zig").smp);
    }
    const a = &ord_temp_arena_state.?;
    _ = a.reset(.retain_capacity);
    return a.allocator();
}

/// Separate retained arena for the non-AMD orderings. Keeping it distinct
/// from `ord_temp_arena_state` means `kktPairedPerm` can call `amdFaithful`
/// without the nested call resetting scratch still live in `kktPairedPerm`.
threadlocal var ord_misc_arena_state: ?std.heap.ArenaAllocator = null;

fn ordMiscScratch() std.mem.Allocator {
    if (ord_misc_arena_state == null) {
        ord_misc_arena_state = std.heap.ArenaAllocator.init(@import("alloc.zig").smp);
    }
    const a = &ord_misc_arena_state.?;
    _ = a.reset(.retain_capacity);
    return a.allocator();
}

pub fn amdFaithfulWithDegrees(
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    degrees: []const i64,
    aggressive: bool,
) !amd.Perm {
    const scratch = ordTempScratch();

    const n = try toUsize(mat.n);
    if (degrees.len != n + 1) return error.BadPermutation;
    const src = try Csc.fromMat(scratch, mat);

    const alpha: f64 = 10.0;
    const nf: f64 = @floatFromInt(n);
    const dthresh: f64 = if (alpha < 0)
        @floatFromInt(@as(i64, @intCast(n)) - 2)
    else
        @max(16.0, @min(nf, alpha * @sqrt(nf)));

    // Copy the supplied degrees into scratch-owned i64 storage for the
    // reduction/core helpers (they take a scratch slice).
    const degcount = try allocI(scratch, n + 1);
    @memcpy(degcount, degrees);

    const red = try reduceCsc(scratch, &src, degcount, dthresh);
    const m = red.n;

    const degred = try allocI(scratch, m);
    if (red.ndense == 0) {
        for (0..m) |idx| degred[idx] = degcount[idx + 1];
    } else {
        const red_csc = Csc{
            .n = m,
            .colptr = red.colptr,
            .rowval = red.rowval,
            .nnz = red.nnz,
        };
        var c: usize = 1;
        while (c <= m) : (c += 1) degred[c - 1] = countoff(&red_csc, @intCast(c));
    }

    const pred = try amdCoreDispatch(scratch, m, red.colptr, red.rowval, degred, dthresh, aggressive, src.nnz);

    const p = try allocator.alloc(types.Index, n + 1);
    errdefer allocator.free(p);
    p[0] = 0;
    if (red.ndense == 0) {
        for (0..m) |idx| p[idx + 1] = @intCast(@as(i64, @intCast(pred[idx])) + 1);
        return .{ .n = mat.n, .p = p };
    }
    for (0..m) |idx| p[idx + 1] = @intCast(red.mapnew[@intCast(pred[idx])] + 1);

    const dorder = try scratch.alloc(i64, n);
    for (0..n) |idx| dorder[idx] = @intCast(idx + 1);
    std.mem.sort(i64, dorder, degcount, degDescLess);
    var pos: usize = m + 1;
    for (dorder) |v| {
        if (@as(f64, @floatFromInt(degcount[@intCast(v)])) > dthresh) {
            p[pos] = @intCast(v);
            pos += 1;
        }
    }
    std.debug.assert(pos == n + 1);
    return .{ .n = mat.n, .p = p };
}

pub fn amdFaithful(
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    aggressive: bool,
) !amd.Perm {
    const scratch = ordTempScratch();

    const n = try toUsize(mat.n);
    const src = try Csc.fromMat(scratch, mat);

    const alpha: f64 = 10.0;
    const nf: f64 = @floatFromInt(n);
    const dthresh: f64 = if (alpha < 0)
        @floatFromInt(@as(i64, @intCast(n)) - 2)
    else
        @max(16.0, @min(nf, alpha * @sqrt(nf)));

    // degcount per column, deduped with the marked0 stamp.
    const degcount = try allocI(scratch, n + 1);
    const marked0 = try allocI(scratch, n + 1);
    var i: usize = 1;
    while (i <= n) : (i += 1) {
        var d: i64 = 0;
        var c: i64 = src.colptr[i];
        const end: i64 = src.colptr[i + 1];
        while (c < end) : (c += 1) {
            const j: usize = @intCast(src.rowval[@intCast(c)]);
            if (j != i and marked0[j] != @as(i64, @intCast(i))) {
                marked0[j] = @intCast(i);
                d += 1;
            }
        }
        degcount[i] = d;
    }

    const red = try reduceCsc(scratch, &src, degcount, dthresh);
    const m = red.n;

    const degred = try allocI(scratch, m);
    if (red.ndense == 0) {
        for (0..m) |idx| degred[idx] = degcount[idx + 1];
    } else {
        const red_csc = Csc{
            .n = m,
            .colptr = red.colptr,
            .rowval = red.rowval,
            .nnz = red.nnz,
        };
        var c: usize = 1;
        while (c <= m) : (c += 1) degred[c - 1] = countoff(&red_csc, @intCast(c));
    }

    const pred = try amdCoreDispatch(scratch, m, red.colptr, red.rowval, degred, dthresh, aggressive, src.nnz);

    const p = try allocator.alloc(types.Index, n + 1);
    errdefer allocator.free(p);
    p[0] = 0;
    if (red.ndense == 0) {
        for (0..m) |idx| p[idx + 1] = @intCast(@as(i64, @intCast(pred[idx])) + 1);
        return .{ .n = mat.n, .p = p };
    }
    for (0..m) |idx| p[idx + 1] = @intCast(red.mapnew[@intCast(pred[idx])] + 1);

    // Dense rows last, stable descending degree (Julia `sortperm(rev=true)`).
    const dorder = try scratch.alloc(i64, n);
    for (0..n) |idx| dorder[idx] = @intCast(idx + 1);
    std.mem.sort(i64, dorder, degcount, degDescLess);
    var pos: usize = m + 1;
    for (dorder) |v| {
        if (@as(f64, @floatFromInt(degcount[@intCast(v)])) > dthresh) {
            p[pos] = @intCast(v);
            pos += 1;
        }
    }
    std.debug.assert(pos == n + 1);

    return .{ .n = mat.n, .p = p };
}

/// Exact minimum-degree ordering on a small symmetric graph using bitset
/// adjacency rows. Returns a 1-based permutation (`p[new] = old`). Used as a
/// fast ordering for moderate sparse LU patterns (`n <= 512`) where the
/// quotient-graph AMD setup cost dominates and the dense bitset working set
/// still fits in L1/L2.
pub fn minDegreeBitset(
    allocator: std.mem.Allocator,
    scratch: std.mem.Allocator,
    mat: *const matrices.Mat,
) !amd.Perm {
    const n = try toUsize(mat.n);
    if (n == 0 or n > 512) return error.BadPermutation;
    if (mat.colptr.len != n + 1) return error.BadMatrix;
    const S: usize = 8; // fixed 512-bit (64-byte) adjacency rows
    const adj = try scratch.alloc(u64, n * S);
    @memset(adj, 0);
    @setRuntimeSafety(false);
    const cp = mat.colptr.ptr;
    const rv = mat.rowval.ptr;
    var j: usize = 0;
    while (j < n) : (j += 1) {
        const row = adj[j * S .. (j + 1) * S];
        var p: usize = @intCast(cp[j] - 1);
        const end: usize = @intCast(cp[j + 1] - 1);
        while (p < end) : (p += 1) {
            const r: usize = @intCast(rv[p]);
            if (r == 0 or r > n) return error.BadMatrix;
            const ri = r - 1;
            row[ri >> 6] |= @as(u64, 1) << @intCast(ri & 63);
        }
        row[j >> 6] |= @as(u64, 1) << @intCast(j & 63);
    }

    var alive: [S]u64 = @splat(0);
    {
        var full: usize = 0;
        while (full < n) : (full += 1) {
            alive[full >> 6] |= @as(u64, 1) << @intCast(full & 63);
        }
    }
    const deg = try scratch.alloc(u16, n);
    j = 0;
    while (j < n) : (j += 1) {
        var d: u32 = 0;
        for (adj[j * S .. (j + 1) * S]) |word| d += @popCount(word);
        deg[j] = @intCast(d - 1);
    }
    const closed = try scratch.alloc(u64, S);
    const alive_list = try scratch.alloc(u16, n);
    var alen: usize = n;
    {
        var i: usize = 0;
        while (i < n) : (i += 1) alive_list[i] = @intCast(i);
    }

    const p_out = try allocator.alloc(types.Index, n + 1);
    errdefer allocator.free(p_out);
    p_out[0] = 0;

    const V4 = @Vector(4, u64);
    var step: usize = 0;
    while (step < n) : (step += 1) {
        var best: u16 = std.math.maxInt(u16);
        var v: usize = 0;
        var vidx: usize = 0;
        var k: usize = 0;
        while (k < alen) : (k += 1) {
            const idx: usize = alive_list[k];
            const dv = deg[idx];
            if (dv < best) {
                best = dv;
                v = idx;
                vidx = k;
                if (dv == 0) break;
            }
        }
        p_out[step + 1] = @intCast(v + 1);
        const vrow = adj[v * S .. (v + 1) * S];
        closed[0..4].* = vrow[0..4].*;
        closed[4..8].* = vrow[4..8].*;
        alive[v >> 6] &= ~(@as(u64, 1) << @intCast(v & 63));
        if (vidx + 1 < alen) {
            std.mem.copyForwards(u16, alive_list[vidx .. alen - 1], alive_list[vidx + 1 .. alen]);
        }
        alen -= 1;

        const al0: V4 = alive[0..4].*;
        const al1: V4 = alive[4..8].*;
        const cl0: V4 = closed[0..4].*;
        const cl1: V4 = closed[4..8].*;
        var wi: usize = 0;
        while (wi < S) : (wi += 1) {
            var bits = closed[wi] & alive[wi];
            while (bits != 0) {
                const b: usize = @ctz(bits);
                bits &= bits - 1;
                const u: usize = wi * 64 + b;
                const urow = adj[u * S .. (u + 1) * S];
                const old0: V4 = urow[0..4].*;
                const old1: V4 = urow[4..8].*;
                const inc0 = cl0 & ~old0 & al0;
                const inc1 = cl1 & ~old1 & al1;
                urow[0..4].* = old0 | cl0;
                urow[4..8].* = old1 | cl1;
                var added: u32 = 0;
                inline for (0..4) |t| {
                    added += @as(u32, @intCast(@popCount(inc0[t]))) +
                        @as(u32, @intCast(@popCount(inc1[t])));
                }
                deg[u] = deg[u] - 1 + @as(u16, @intCast(added));
            }
        }
    }
    return .{ .n = mat.n, .p = p_out };
}

// ---------------------------------------------------------------------------
// KKT paired ordering (`_kkt_paired_perm`, `_has_zero_or_missing_diag`)
// ---------------------------------------------------------------------------

/// `has_zero_or_missing_diag(A)`: returns true when some diagonal entry is
/// structurally absent or stored as exact zero.
pub fn hasZeroOrMissingDiag(mat: *const matrices.Mat) bool {
    const n = std.math.cast(usize, mat.n) orelse return true;
    if (mat.colptr.len != n + 1) return true;
    var j: usize = 0;
    while (j < n) : (j += 1) {
        const j1: types.Index = @intCast(j + 1);
        const c0: usize = @intCast(mat.colptr[j] - 1);
        const c1: usize = @intCast(mat.colptr[j + 1] - 1);
        var found = false;
        var p = c0;
        while (p < c1) : (p += 1) {
            const r = mat.rowval[p];
            if (r == j1) {
                if (mat.nzval[p] == 0) return true;
                found = true;
                break;
            }
            if (r > j1) break;
        }
        if (!found) return true;
    }
    return false;
}

/// Balanced KKT/saddle-point paired ordering: when exactly half the rows have
/// a zero/missing diagonal (constraints), the constraint rows have no
/// constraint-constraint couplings, and each constraint can be matched
/// one-to-one to a variable neighbour, condense each matched (variable,
/// constraint) pair into one graph vertex, order the condensed graph with
/// faithful AMD, and expand each pair with the variable first. Returns null
/// when the structure is not a balanced KKT pair pattern.
pub fn kktPairedPerm(allocator: std.mem.Allocator, mat: *const matrices.Mat) !?[]types.Index {
    const n = try toUsize(mat.n);
    if (n < 2 or (n & 1) != 0) return null;
    if (mat.colptr.len != n + 1) return null;
    const scratch = ordMiscScratch();

    const iscons = try scratch.alloc(bool, n);
    @memset(iscons, false);
    var ncons: usize = 0;
    var j: usize = 0;
    while (j < n) : (j += 1) {
        const j1: types.Index = @intCast(j + 1);
        const c0: usize = @intCast(mat.colptr[j] - 1);
        const c1: usize = @intCast(mat.colptr[j + 1] - 1);
        var diagzero = true;
        var p = c0;
        while (p < c1) : (p += 1) {
            const r = mat.rowval[p];
            if (r == j1) {
                diagzero = (mat.nzval[p] == 0);
                break;
            }
            if (r > j1) break;
        }
        if (diagzero) {
            iscons[j] = true;
            ncons += 1;
        }
    }
    if (ncons != (n >> 1)) return null;
    const nv = n - ncons;
    if (nv != ncons) return null;

    // group ids are 1-based (0 = unassigned constraint before matching)
    const gid = try scratch.alloc(usize, n);
    @memset(gid, 0);
    const vars = try scratch.alloc(usize, nv);
    var k: usize = 0;
    j = 0;
    while (j < n) : (j += 1) {
        if (!iscons[j]) {
            vars[k] = j;
            gid[j] = k + 1;
            k += 1;
        }
    }
    const pairc = try scratch.alloc(usize, nv);
    @memset(pairc, 0);
    const used = try scratch.alloc(bool, nv);
    @memset(used, false);
    j = 0;
    while (j < n) : (j += 1) {
        if (!iscons[j]) continue;
        const c0: usize = @intCast(mat.colptr[j] - 1);
        const c1: usize = @intCast(mat.colptr[j + 1] - 1);
        var chosen: usize = 0;
        var p = c0;
        while (p < c1) : (p += 1) {
            const r: usize = @intCast(mat.rowval[p] - 1);
            if (r == j) continue;
            if (iscons[r]) return null;
            const g = gid[r];
            if (g == 0) return null;
            if (chosen == 0 and !used[g - 1]) chosen = g;
        }
        if (chosen == 0) return null;
        used[chosen - 1] = true;
        pairc[chosen - 1] = j + 1;
        gid[j] = chosen;
    }
    k = 0;
    while (k < nv) : (k += 1) {
        if (pairc[k] == 0) return null;
    }

    const degcol = try allocI(scratch, nv + 1);
    j = 0;
    while (j < n) : (j += 1) {
        const gj = gid[j];
        const c0: usize = @intCast(mat.colptr[j] - 1);
        const c1: usize = @intCast(mat.colptr[j + 1] - 1);
        var p = c0;
        while (p < c1) : (p += 1) {
            const r: usize = @intCast(mat.rowval[p] - 1);
            if (r >= j) continue;
            const gi = gid[r];
            if (gi == gj) continue;
            degcol[gj] += 1;
            degcol[gi] += 1;
        }
    }

    const gptr = try scratch.alloc(types.Index, nv + 1);
    gptr[0] = 1;
    var g: usize = 1;
    while (g <= nv) : (g += 1) {
        gptr[g] = gptr[g - 1] + @as(types.Index, @intCast(degcol[g]));
    }
    const nnzg: usize = @intCast(gptr[nv] - 1);
    const grow = try scratch.alloc(types.Index, nnzg);
    const fillp = try scratch.alloc(types.Index, nv + 1);
    fillp[0] = 1;
    var fg: usize = 1;
    while (fg <= nv) : (fg += 1) fillp[fg] = gptr[fg - 1];
    j = 0;
    while (j < n) : (j += 1) {
        const gj = gid[j];
        const c0: usize = @intCast(mat.colptr[j] - 1);
        const c1: usize = @intCast(mat.colptr[j + 1] - 1);
        var p = c0;
        while (p < c1) : (p += 1) {
            const r: usize = @intCast(mat.rowval[p] - 1);
            if (r >= j) continue;
            const gi = gid[r];
            if (gi == gj) continue;
            grow[@intCast(fillp[gj] - 1)] = @intCast(gi);
            fillp[gj] += 1;
            grow[@intCast(fillp[gi] - 1)] = @intCast(gj);
            fillp[gi] += 1;
        }
    }
    const gnz = try scratch.alloc(types.Real, nnzg);
    @memset(gnz, 1.0);
    const gmat = matrices.Mat{
        .dim = 0,
        .N = 0,
        .n = @intCast(nv),
        .nnz = @intCast(nnzg),
        .colptr = gptr,
        .rowval = grow,
        .nzval = gnz,
    };
    var pg = try amdFaithful(allocator, &gmat, true);
    defer pg.deinit(allocator);

    const perm = try allocator.alloc(types.Index, n + 1);
    errdefer allocator.free(perm);
    perm[0] = 0;
    var pos: usize = 1;
    var idx: usize = 1;
    while (idx <= nv) : (idx += 1) {
        const grp: usize = @intCast(pg.p[idx]); // 1-based part index
        if (grp == 0 or grp > nv) return error.BadPermutation;
        perm[pos] = @intCast(vars[grp - 1] + 1);
        pos += 1;
        perm[pos] = @intCast(pairc[grp - 1]);
        pos += 1;
    }
    return perm;
}

// ---------------------------------------------------------------------------
// Symbolic fill estimate (`_fill_of`): exact, via the ported symbolic phase
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Direct matrix-based COLAMD (port of `colamd.jl`)
// ---------------------------------------------------------------------------

/// O(nnz) narrow-band test (`_qr_narrow_banded`): `bw^2 <= n`.
fn qrNarrowBanded(mat: *const matrices.Mat, n: usize) bool {
    const I = types.Index;
    var bw: I = 0;
    const nf: u64 = @intCast(n);
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        var p: usize = @intCast(mat.colptr[j - 1] - 1);
        const end: usize = @intCast(mat.colptr[j] - 1);
        const jj: I = @intCast(j);
        while (p < end) : (p += 1) {
            const r = mat.rowval[p];
            const d = if (r >= jj) r - jj else jj - r;
            if (d > bw) {
                bw = d;
                // bw^2 > n already fails the Jabr narrow-band criterion;
                // exit immediately instead of scanning the rest of a dense or
                // wide-banded pattern (big win on dense-backed QR/LU calls).
                const df: u64 = @intCast(d);
                if (df * df > nf) return false;
            }
        }
    }
    if (bw == 0) return true;
    // Narrow-band requires *both* the Jabr bandwidth criterion (`bw^2 <= n`,
    // `_qr_narrow_banded`) and that the natural-order R fill bound `n * bw`
    // is at or below the natural-fill threshold `2*nnz + n`. The first keeps
    // small 3-D grids (`lap3d N=3`: bw=9, n=27, bw^2 > n) from short-circuiting
    // to the identity order, matching Jabr; the second is what lets larger
    // square 2-D grids (`bw = sqrt(n)`, n*bw = O(n^1.5) > 2*nnz+n) proceed to
    // COLAMD instead of falling back to natural order.
    const bwf: u64 = @intCast(bw);
    const nnzuf: u64 = mat.nnz;
    return nf * bwf <= 2 * nnzuf + nf;
}

/// Number of matrix rows needed by the row-indexed scratch arrays: at least
/// `n` (preserving the historical square sizing) and enough to cover every
/// stored row index (rectangular QR: `m` may exceed `n`).
fn qrRowCount(mat: *const matrices.Mat, n: usize) usize {
    var nrows = n;
    for (mat.rowval) |rv| {
        const r: usize = @intCast(rv - 1);
        if (r >= nrows) nrows = r + 1;
    }
    return nrows;
}

/// Exact natural-order QR R fill (sum of the etree symbolic reach column
/// counts) with an optional 0-based column ordering `perm`. Uses the fast
/// elimination-tree reach (Liu 1990; George & Heath 1980; Davis 2006):
/// `O(nnz(A) + nnz(R))`, never forming AᴴA.
fn qrFillWithPermCap(
    scratch: std.mem.Allocator,
    mat: *const matrices.Mat,
    perm: ?[]const i64,
    cap: ?i64,
) !i64 {
    const n = try toUsize(mat.n);
    if (n == 0) return 0;
    const nrows = qrRowCount(mat, n);
    const Id = u32;
    const NONE: Id = std.math.maxInt(Id);
    if (n >= NONE or nrows >= NONE) return error.SizeOverflow;
    // Flat u32 workspace: parent | ancestor | prev | firstcol | mark.
    const flat = try scratch.alloc(Id, 3 * n + 2 * nrows);
    const parent = flat[0..n];
    const ancestor = flat[n .. 2 * n];
    const prev = flat[2 * n .. 2 * n + nrows];
    const firstcol = flat[2 * n + nrows .. 2 * n + 2 * nrows];
    const mark = flat[2 * n + 2 * nrows .. 3 * n + 2 * nrows];
    @memset(flat, NONE);

    // Etree of A['perm, :]^T A['perm, :] (Liu 1990 path compression) with
    // the first-column row owner combined into the same pass.
    var k: usize = 0;
    while (k < n) : (k += 1) {
        const src: usize = if (perm) |q| @intCast(q[k]) else k;
        const p0: usize = @intCast(mat.colptr[src] - 1);
        const p1: usize = @intCast(mat.colptr[src + 1] - 1);
        const ku: Id = @intCast(k);
        var p = p0;
        while (p < p1) : (p += 1) {
            const r: usize = @intCast(mat.rowval[p] - 1);
            if (firstcol[r] == NONE) firstcol[r] = ku;
            var i: Id = prev[r];
            while (i != NONE and i < ku) {
                const inext = ancestor[i];
                ancestor[i] = ku;
                if (inext == NONE) parent[i] = ku;
                i = inext;
            }
            prev[r] = ku;
        }
    }

    var total: i64 = @intCast(n);
    k = 0;
    while (k < n) : (k += 1) {
        const src: usize = if (perm) |q| @intCast(q[k]) else k;
        const p0: usize = @intCast(mat.colptr[src] - 1);
        const p1: usize = @intCast(mat.colptr[src + 1] - 1);
        const stamp: Id = @intCast(k);
        var p = p0;
        while (p < p1) : (p += 1) {
            const r: usize = @intCast(mat.rowval[p] - 1);
            var j: Id = firstcol[r];
            while (j != NONE and j < stamp and mark[j] != stamp) {
                mark[j] = stamp;
                total += 1;
                if (cap) |cp| {
                    if (total >= cp) return cp;
                }
                j = parent[j];
            }
        }
    }
    return total;
}

fn qrFillWithPerm(scratch: std.mem.Allocator, mat: *const matrices.Mat, perm: ?[]const i64) !i64 {
    return qrFillWithPermCap(scratch, mat, perm, null);
}

fn qrLca(
    i: u32,
    j: u32,
    first: []i32,
    max_first: []i32,
    prev_leaf: []i32,
    ancestor: []u32,
) isize {
    const ii: usize = @intCast(i);
    const jj: usize = @intCast(j);
    if (i <= j or first[jj] <= max_first[ii]) return -2;
    max_first[ii] = first[jj];
    const j_prev = prev_leaf[ii];
    prev_leaf[ii] = @intCast(j);
    if (j_prev < 0) return -1;
    var lca: u32 = @intCast(j_prev);
    while (lca != ancestor[@intCast(lca)]) lca = ancestor[@intCast(lca)];
    var node: u32 = @intCast(j_prev);
    while (node != lca) {
        const next = ancestor[@intCast(node)];
        ancestor[@intCast(node)] = lca;
        node = next;
    }
    return @intCast(lca);
}

/// O(nnz) exact total R fill (`sum col_counts` of the Cholesky factor of
/// A[:,perm]ᴴ A[:,perm]) using the elimination tree + least-common-ancestor
/// column-count algorithm (Gilbert–Ng–Peyton; faer MIT sparse/linalg/qr.rs).
/// Returns the same value as `qrFillWithPermCap` without walking the fill.
fn qrFillFast(
    scratch: std.mem.Allocator,
    mat: *const matrices.Mat,
    perm: ?[]const i64,
) !i64 {
    const n = try toUsize(mat.n);
    if (n == 0) return 0;
    const mrows = qrRowCount(mat, n);
    const U = u32;
    const NONE: U = std.math.maxInt(U);
    if (n >= std.math.maxInt(i32) or mrows >= NONE) return error.SizeOverflow;

    var inv_opt: ?[]U = null;
    if (perm) |q| {
        const inv = try scratch.alloc(U, n);
        for (0..n) |k| inv[@intCast(q[k])] = @intCast(k);
        inv_opt = inv;
    }

    // CSR of A over original columns.
    const rptr = try scratch.alloc(U, mrows + 1);
    @memset(rptr, 0);
    {
        var j: usize = 1;
        while (j <= n) : (j += 1) {
            var p: usize = @intCast(mat.colptr[j - 1] - 1);
            const end: usize = @intCast(mat.colptr[j] - 1);
            while (p < end) : (p += 1) {
                const r: usize = @intCast(mat.rowval[p] - 1);
                rptr[r + 1] += 1;
            }
        }
    }
    var r: usize = 0;
    while (r < mrows) : (r += 1) rptr[r + 1] += rptr[r];
    const rcols = try scratch.alloc(U, rptr[mrows]);
    const rfill = try scratch.alloc(U, mrows + 1);
    @memcpy(rfill, rptr);
    {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var p: usize = @intCast(mat.colptr[j] - 1);
            const end: usize = @intCast(mat.colptr[j + 1] - 1);
            while (p < end) : (p += 1) {
                const rr: usize = @intCast(mat.rowval[p] - 1);
                rcols[rfill[rr]] = @intCast(j);
                rfill[rr] += 1;
            }
        }
    }

    // Column elimination tree of A[:,perm]ᴴ A[:,perm].
    const parent = try scratch.alloc(i64, n);
    @memset(parent, -1);
    const ancestor = try scratch.alloc(U, n);
    @memset(ancestor, NONE);
    const prev = try scratch.alloc(U, mrows);
    @memset(prev, NONE);
    {
        var k: usize = 0;
        while (k < n) : (k += 1) {
            const src: usize = if (perm) |q| @intCast(q[k]) else k;
            const ku: U = @intCast(k);
            var p: usize = @intCast(mat.colptr[src] - 1);
            const end: usize = @intCast(mat.colptr[src + 1] - 1);
            while (p < end) : (p += 1) {
                const rr: usize = @intCast(mat.rowval[p] - 1);
                var i = prev[rr];
                while (i != NONE and i < ku) {
                    const inext = ancestor[i];
                    ancestor[i] = ku;
                    if (inext == NONE) parent[i] = @intCast(k);
                    i = inext;
                }
                prev[rr] = ku;
            }
        }
    }
    const vals = try scratch.alloc(U, n);
    for (0..n) |i| vals[i] = @intCast(i);
    const post64 = try postorder0(scratch, parent, n, vals);
    const post_inv = try scratch.alloc(U, n);
    for (0..n) |k| {
        const pk: U = @intCast(post64[k]);
        post_inv[pk] = @intCast(k);
    }

    const first = try scratch.alloc(i32, n);
    @memset(first, -1);
    const max_first = try scratch.alloc(i32, n);
    @memset(max_first, -1);
    const prev_leaf = try scratch.alloc(i32, n);
    @memset(prev_leaf, -1);
    const anc2 = try scratch.alloc(U, n);
    for (0..n) |i| anc2[i] = @intCast(i);
    const next = try scratch.alloc(U, mrows);
    @memset(next, NONE);
    const head = try scratch.alloc(U, n);
    @memset(head, NONE);
    const delta = try scratch.alloc(i64, n);
    @memset(delta, 0);

    r = 0;
    while (r < mrows) : (r += 1) {
        const s0: usize = rptr[r];
        const s1: usize = rptr[r + 1];
        if (s0 == s1) continue;
        var min_rank: U = NONE;
        for (rcols[s0..s1]) |c| {
            const mapped: U = if (inv_opt) |iv| iv[c] else c;
            const rank = post_inv[mapped];
            if (rank < min_rank) min_rank = rank;
        }
        next[r] = head[min_rank];
        head[min_rank] = @intCast(r);
    }

    {
        var k: usize = 0;
        while (k < n) : (k += 1) {
            const pk: U = @intCast(post64[k]);
            delta[pk] = if (first[pk] < 0) 1 else 0;
            var cur = pk;
            while (true) {
                if (first[cur] >= 0) break;
                first[cur] = @intCast(k);
                const par = parent[cur];
                if (par < 0) break;
                cur = @intCast(par);
            }
        }
    }
    {
        var k: usize = 0;
        while (k < n) : (k += 1) {
            const pk: U = @intCast(post64[k]);
            const par = parent[pk];
            if (par >= 0) delta[@intCast(par)] -= 1;
            var j = head[k];
            head[k] = NONE;
            while (j != NONE) {
                for (rcols[rptr[j]..rptr[j + 1]]) |c| {
                    const mapped: U = if (inv_opt) |iv| iv[c] else c;
                    const lca = qrLca(mapped, pk, first, max_first, prev_leaf, anc2);
                    if (lca != -2) {
                        delta[pk] += 1;
                        if (lca != -1) delta[@intCast(lca)] -= 1;
                    }
                }
                j = next[j];
            }
            if (par >= 0) anc2[pk] = @intCast(par);
        }
    }
    var k: usize = 0;
    while (k < n) : (k += 1) {
        const par = parent[k];
        if (par >= 0) delta[@intCast(par)] += delta[k];
    }
    var total: i64 = 0;
    for (0..n) |i| total += delta[i];
    return total;
}

fn postorder0(scratch: std.mem.Allocator, parent: []const i64, n: usize, values: []const u32) ![]i64 {
    const head = try allocI(scratch, n + 1);
    const tail = try allocI(scratch, n + 1);
    const next = try allocI(scratch, n + 1);
    const cursor = try allocI(scratch, n + 1);
    @memset(head, -1);
    @memset(tail, -1);
    @memset(next, -1);
    @memset(cursor, -1);

    var c: usize = 0;
    while (c < n) : (c += 1) {
        const pa = parent[c];
        if (pa != -1) {
            const p: usize = @intCast(pa);
            if (head[p] == -1) {
                head[p] = @intCast(c);
            } else {
                next[@intCast(tail[p])] = @intCast(c);
            }
            tail[p] = @intCast(c);
        }
    }
    @memcpy(cursor[0 .. n + 1], head[0 .. n + 1]);

    const post = try allocI(scratch, n + 1);
    const stack = try allocI(scratch, n + 1);
    var sp: usize = 0;
    var r: usize = n;
    while (r > 0) {
        r -= 1;
        if (parent[r] == -1) {
            stack[sp] = @intCast(r);
            sp += 1;
        }
    }
    var out: usize = 0;
    while (sp > 0) {
        const node: usize = @intCast(stack[sp - 1]);
        const ch = cursor[node];
        if (ch != -1) {
            cursor[node] = next[@intCast(ch)];
            stack[sp] = ch;
            sp += 1;
        } else {
            sp -= 1;
            post[out] = @intCast(values[node]);
            out += 1;
        }
    }
    std.debug.assert(out == n);
    post[n] = 0;
    return post;
}

/// Direct matrix-based COLAMD over the row-hypergraph of A, matching
/// `_colamd_direct` in `Direct/ordering/colamd.jl`.
///
/// Uses the same compact data layout as the Julia reference: each column's
/// element-incidence list lives in a fixed-capacity flat array (`cptr`/`cdata`/
/// `clen`), initial elements alias the CSR row slices directly (no copy), and
/// the quotient-graph merge computes intersection sizes in a single compaction
/// pass instead of collecting a keep-list and rescanning every kept element.
/// Output permutation is identical to the previous port (all tie-breaks kept).
fn bitSet(bits: [*]u64, e: u32) void {
    bits[e >> 6] |= @as(u64, 1) << @as(u6, @truncate(e));
}
fn bitClear(bits: [*]u64, e: u32) void {
    bits[e >> 6] &= ~(@as(u64, 1) << @as(u6, @truncate(e)));
}
fn bitTest(bits: [*]const u64, e: u32) bool {
    return ((bits[e >> 6] >> @as(u6, @truncate(e))) & 1) != 0;
}

const FCol = struct {
    start: isize,
    length: isize,
    shared1: isize,
    shared2: isize,
    shared3: isize,
    shared4: isize,
};
const FRow = struct {
    start: isize,
    length: isize,
    shared1: isize,
    shared2: isize,
};
const F_NONE_I: usize = std.math.maxInt(usize);
const F_NONE_S: isize = -1;

inline fn fcToS(x: usize) isize {
    return @bitCast(x);
}
inline fn fcFromS(x: isize) usize {
    return @bitCast(x);
}
inline fn fcU(x: isize) usize {
    return @intCast(x);
}
inline fn fcS(x: usize) isize {
    return @intCast(x);
}
inline fn fcColDead(c: FCol) bool {
    return c.start < 0;
}
inline fn fcRowAlive(r: FRow) bool {
    return r.shared2 >= 0;
}
inline fn fcRowDead(r: FRow) bool {
    return r.shared2 < 0;
}
inline fn fcRowKill(r: *FRow) void {
    r.shared2 = F_NONE_S;
}
inline fn fcClearMark(row: []FRow, tag_in: usize, max_mark: usize) usize {
    if (tag_in == 0 or tag_in >= max_mark) {
        for (row) |*r| {
            if (r.shared2 >= 0) r.shared2 = 0;
        }
        return 1;
    }
    return tag_in;
}
fn fcGarbage(row: []FRow, col: []FCol, A: []usize, pfree: usize) usize {
    const m = row.len - 1;
    const n = col.len - 1;
    var pdest: usize = 0;
    for (0..n) |c| {
        if (col[c].start >= 0) {
            var psrc: usize = @intCast(col[c].start);
            col[c].start = @intCast(pdest);
            const length: usize = @intCast(col[c].length);
            var i: usize = 0;
            while (i < length) : (i += 1) {
                const r = A[psrc];
                psrc += 1;
                if (row[r].shared2 >= 0) {
                    A[pdest] = r;
                    pdest += 1;
                }
            }
            col[c].length = @as(isize, @intCast(pdest)) - col[c].start;
        }
    }
    for (0..m) |r| {
        if (row[r].shared2 < 0 or row[r].length == 0) {
            row[r].shared2 = F_NONE_S;
        } else {
            const psrc: usize = @intCast(row[r].start);
            row[r].shared2 = fcToS(A[psrc]);
            A[psrc] = ~@as(usize, r);
        }
    }
    var psrc: usize = pdest;
    while (psrc < pfree) {
        const psrc_ = psrc;
        psrc += 1;
        if (fcToS(A[psrc_]) < 0) {
            psrc -= 1;
            const r = ~A[psrc];
            A[psrc] = fcFromS(row[r].shared2);
            row[r].start = @intCast(pdest);
            const length: usize = @intCast(row[r].length);
            var j: usize = 0;
            while (j < length) : (j += 1) {
                const c = A[psrc];
                psrc += 1;
                if (col[c].start >= 0) {
                    A[pdest] = c;
                    pdest += 1;
                }
            }
            row[r].length = @as(isize, @intCast(pdest)) - row[r].start;
        }
    }
    return pdest;
}
fn fcDetectSuperCols(col: []FCol, A: []usize, head: []usize, row_start: usize, row_length: usize) void {
    var rp: usize = row_start;
    const rp_end = row_start + row_length;
    while (rp < rp_end) : (rp += 1) {
        const c = A[rp];
        if (col[c].start < 0) continue;
        const hash: usize = @intCast(col[c].shared3);
        const head_column_s: isize = fcToS(head[hash]);
        const first_col: isize = if (head_column_s > F_NONE_S)
            col[@intCast(head_column_s)].shared3
        else
            -(head_column_s + 2);
        var super_c_s: isize = first_col;
        while (super_c_s != F_NONE_S) {
            const super_c: usize = @intCast(super_c_s);
            const length = col[super_c].length;
            var prev_c: isize = super_c_s;
            var c_s: isize = col[super_c].shared4;
            while (c_s != F_NONE_S) {
                const c2: usize = @intCast(c_s);
                if (col[c2].length != length or col[c2].shared2 != col[super_c].shared2) {
                    prev_c = c_s;
                    c_s = col[c2].shared4;
                    continue;
                }
                var cp1: usize = @intCast(col[super_c].start);
                var cp2: usize = @intCast(col[c2].start);
                var i: usize = 0;
                const len_u: usize = @intCast(length);
                while (i < len_u) : (i += 1) {
                    if (A[cp1] != A[cp2]) break;
                    cp1 += 1;
                    cp2 += 1;
                }
                if (i != len_u) {
                    prev_c = c_s;
                    c_s = col[c2].shared4;
                    continue;
                }
                col[super_c].shared1 += col[c2].shared1;
                col[c2].shared1 = @intCast(super_c);
                col[c2].start = -2;
                col[c2].shared2 = F_NONE_S;
                col[@intCast(prev_c)].shared4 = col[c2].shared4;
                c_s = col[c2].shared4;
            }
            super_c_s = col[super_c].shared4;
        }
        if (head_column_s > F_NONE_S) {
            col[@intCast(head_column_s)].shared3 = F_NONE_S;
        } else {
            head[hash] = F_NONE_I;
        }
    }
}

/// Fast COLAMD for medium/large patterns: direct Zig port of the
/// SuiteSparse-style quotient-graph algorithm from faer 0.24.4
/// (`sparse/linalg/colamd.rs`, MIT), including super-column detection,
/// element absorption and garbage collection. Returns the postordered 0-based
/// column permutation (same contract as `directColamd`).
fn directColamdFast(scratch: std.mem.Allocator, mat: *const matrices.Mat, n: usize) ![]i64 {
    const m = qrRowCount(mat, n);
    const nnz: usize = @intCast(mat.nnz);
    if (n == 0) return scratch.alloc(i64, 0);
    if (m == 0 or nnz == 0) {
        // Degenerate: let the wrapper early-outs handle zero rows/nonzeros.
        return directColamd(scratch, mat, n);
    }
    const size = 2 * nnz + nnz / 5 + n;
    if (n >= F_NONE_I - 2 or m >= F_NONE_I - 2 or size >= F_NONE_I - 2) return error.SizeOverflow;

    const A = try scratch.alloc(usize, size);
    const p = try scratch.alloc(usize, n + 1);
    const col = try scratch.alloc(FCol, n + 1);
    const row = try scratch.alloc(FRow, m + 1);

    p[0] = 0;
    for (0..n) |j| {
        const c0: usize = @intCast(mat.colptr[j] - 1);
        const c1: usize = @intCast(mat.colptr[j + 1] - 1);
        const len = c1 - c0;
        const dst = p[j];
        p[j + 1] = dst + len;
        for (0..len) |q| {
            A[dst + q] = @intCast(mat.rowval[c0 + q] - 1);
        }
    }
    for (0..n) |c| {
        col[c] = .{
            .start = @intCast(p[c]),
            .length = @intCast(p[c + 1] - p[c]),
            .shared1 = 1,
            .shared2 = 0,
            .shared3 = F_NONE_S,
            .shared4 = F_NONE_S,
        };
    }
    col[n] = .{ .start = F_NONE_S, .length = F_NONE_S, .shared1 = F_NONE_S, .shared2 = F_NONE_S, .shared3 = F_NONE_S, .shared4 = F_NONE_S };
    for (0..m) |r| {
        row[r] = .{ .start = 0, .length = 0, .shared1 = F_NONE_S, .shared2 = F_NONE_S };
    }
    row[m] = .{ .start = F_NONE_S, .length = F_NONE_S, .shared1 = F_NONE_S, .shared2 = F_NONE_S };

    var jumbled = false;
    for (0..n) |c| {
        var last_row: isize = F_NONE_S;
        var cp = p[c];
        const cp_end = p[c + 1];
        const cs: isize = @intCast(c);
        while (cp < cp_end) : (cp += 1) {
            const r = A[cp];
            const rs: isize = @intCast(r);
            if (rs <= last_row or row[r].shared2 == cs) jumbled = true;
            if (row[r].shared2 != cs) {
                row[r].length += 1;
            } else {
                col[c].length -= 1;
            }
            row[r].shared2 = cs;
            last_row = rs;
        }
    }
    row[0].start = @intCast(p[n]);
    row[0].shared1 = row[0].start;
    row[0].shared2 = -1;
    for (1..m) |r| {
        row[r].start = row[r - 1].start + row[r - 1].length;
        row[r].shared1 = row[r].start;
        row[r].shared2 = -1;
    }
    if (jumbled) {
        for (0..n) |c| {
            var cp = p[c];
            const cp_end = p[c + 1];
            const cs: isize = @intCast(c);
            while (cp < cp_end) : (cp += 1) {
                const r = A[cp];
                if (row[r].shared2 != cs) {
                    A[@intCast(row[r].shared1)] = c;
                    row[r].shared1 += 1;
                    row[r].shared2 = cs;
                }
            }
        }
    } else {
        for (0..n) |c| {
            var cp = p[c];
            const cp_end = p[c + 1];
            while (cp < cp_end) : (cp += 1) {
                const r = A[cp];
                A[@intCast(row[r].shared1)] = c;
                row[r].shared1 += 1;
            }
        }
    }
    for (0..m) |r| {
        row[r].shared2 = 0;
        row[r].shared1 = row[r].length;
    }
    if (jumbled) {
        col[0].start = 0;
        p[0] = 0;
        for (1..n) |c| {
            col[c].start = col[c - 1].start + col[c - 1].length;
            p[c] = @intCast(col[c].start);
        }
        for (0..m) |r| {
            var rp: usize = @intCast(row[r].start);
            const rp_end = rp + @as(usize, @intCast(row[r].length));
            while (rp < rp_end) : (rp += 1) {
                A[p[rp]] = r;
                p[rp] += 1;
            }
        }
    }

    const nf: f64 = @floatFromInt(n);
    const dense_row_count: usize = @max(16, @as(usize, @intFromFloat(0.5 * nf)));
    const mnf: f64 = @floatFromInt(@min(m, n));
    const dense_col_count: usize = @max(16, @as(usize, @intFromFloat(0.5 * mnf)));
    var max_deg: usize = 0;
    var ncol2: usize = n;
    const head = p;

    var ci: usize = n;
    while (ci > 0) {
        ci -= 1;
        if (col[ci].length == 0) {
            ncol2 -= 1;
            col[ci].shared2 = @intCast(ncol2);
            col[ci].start = F_NONE_S;
        }
    }
    ci = n;
    while (ci > 0) {
        ci -= 1;
        if (col[ci].start < 0) continue;
        const deg: usize = @intCast(col[ci].length);
        if (deg > dense_col_count) {
            ncol2 -= 1;
            col[ci].shared2 = @intCast(ncol2);
            var cp: usize = @intCast(col[ci].start);
            const cp_end = cp + deg;
            while (cp < cp_end) : (cp += 1) {
                const r = A[cp];
                row[r].shared1 -= 1;
            }
            col[ci].start = F_NONE_S;
        }
    }
    for (0..m) |r| {
        const deg: usize = @intCast(row[r].shared1);
        if (deg > dense_row_count or deg == 0) {
            row[r].shared2 = F_NONE_S;
        } else {
            max_deg = @max(deg, max_deg);
        }
    }
    ci = n;
    while (ci > 0) {
        ci -= 1;
        if (col[ci].start < 0) continue;
        var score: usize = 0;
        var cp: usize = @intCast(col[ci].start);
        var new_cp = cp;
        const cp_end = cp + @as(usize, @intCast(col[ci].length));
        while (cp < cp_end) : (cp += 1) {
            const r = A[cp];
            if (row[r].shared2 < 0) continue;
            A[new_cp] = r;
            new_cp += 1;
            score += @intCast(row[r].shared1 - 1);
            score = @min(score, n);
        }
        const new_len = new_cp - @as(usize, @intCast(col[ci].start));
        col[ci].length = @intCast(new_len);
        if (new_len == 0) {
            ncol2 -= 1;
            col[ci].shared2 = @intCast(ncol2);
            col[ci].start = F_NONE_S;
        } else {
            col[ci].length = @intCast(new_len);
            col[ci].shared2 = @intCast(score);
        }
    }
    for (0..n + 1) |i| head[i] = F_NONE_I;
    var min_score: usize = n;
    ci = n;
    while (ci > 0) {
        ci -= 1;
        if (col[ci].start >= 0) {
            const score: usize = @intCast(col[ci].shared2);
            const next_col = head[score];
            col[ci].shared3 = F_NONE_S;
            col[ci].shared4 = fcToS(next_col);
            if (next_col != F_NONE_I) {
                col[next_col].shared3 = @intCast(ci);
            }
            head[score] = ci;
            min_score = @min(score, min_score);
        }
    }

    const max_mark: usize = fcFromS(std.math.maxInt(isize)) - n;
    var tag_mark: usize = fcClearMark(row, 0, max_mark);
    min_score = 0;
    var pfree: usize = 2 * nnz;
    var k: usize = 0;
    while (k < ncol2) {
        while (head[min_score] == F_NONE_I and min_score < n) min_score += 1;
        const pivot_col = head[min_score];
        const next_col_s: isize = col[pivot_col].shared4;
        head[min_score] = fcFromS(next_col_s);
        if (next_col_s != F_NONE_S) {
            col[@intCast(next_col_s)].shared3 = F_NONE_S;
        }
        const pivot_col_score: isize = col[pivot_col].shared2;
        col[pivot_col].shared2 = @intCast(k);
        const pivot_col_thickness: isize = col[pivot_col].shared1;
        k += @intCast(pivot_col_thickness);
        const needed_memory: usize = @min(@as(usize, @intCast(pivot_col_score)), n - k);
        if (pfree + needed_memory >= A.len) {
            pfree = fcGarbage(row, col, A, pfree);
            tag_mark = fcClearMark(row, 0, max_mark);
        }
        const pivot_row_start = pfree;
        var pivot_row_degree: usize = 0;
        col[pivot_col].shared1 = -pivot_col_thickness;
        {
            var cp: usize = @intCast(col[pivot_col].start);
            const cp_end = cp + @as(usize, @intCast(col[pivot_col].length));
            while (cp < cp_end) : (cp += 1) {
                const r = A[cp];
                if (row[r].shared2 >= 0) {
                    var rp: usize = @intCast(row[r].start);
                    const rp_end = rp + @as(usize, @intCast(row[r].length));
                    while (rp < rp_end) : (rp += 1) {
                        const c = A[rp];
                        const col_thickness = col[c].shared1;
                        if (col_thickness > 0 and col[c].start >= 0) {
                            col[c].shared1 = -col_thickness;
                            A[pfree] = c;
                            pfree += 1;
                            pivot_row_degree += @intCast(col_thickness);
                        }
                    }
                }
            }
        }
        col[pivot_col].shared1 = pivot_col_thickness;
        max_deg = @max(max_deg, pivot_row_degree);
        {
            var cp: usize = @intCast(col[pivot_col].start);
            const cp_end = cp + @as(usize, @intCast(col[pivot_col].length));
            while (cp < cp_end) : (cp += 1) {
                const r = A[cp];
                row[r].shared2 = F_NONE_S;
            }
        }
        const pivot_row_length = pfree - pivot_row_start;
        const pivot_row: usize = if (pivot_row_length > 0) A[@intCast(col[pivot_col].start)] else F_NONE_I;
        {
            var rp = pivot_row_start;
            const rp_end = rp + pivot_row_length;
            while (rp < rp_end) : (rp += 1) {
                const c = A[rp];
                const col_thickness: isize = -col[c].shared1;
                col[c].shared1 = col_thickness;
                const cur_score: usize = @intCast(col[c].shared2);
                const prev_col: isize = col[c].shared3;
                const next_col_s2: isize = col[c].shared4;
                if (prev_col == F_NONE_S) {
                    head[cur_score] = fcFromS(next_col_s2);
                } else {
                    col[@intCast(prev_col)].shared4 = next_col_s2;
                }
                if (next_col_s2 != F_NONE_S) {
                    col[@intCast(next_col_s2)].shared3 = prev_col;
                }
                var cp: usize = @intCast(col[c].start);
                const cp_end = cp + @as(usize, @intCast(col[c].length));
                while (cp < cp_end) : (cp += 1) {
                    const r = A[cp];
                    const row_mark = row[r].shared2;
                    if (row[r].shared2 < 0) continue;
                    var set_difference = row_mark - fcToS(tag_mark);
                    if (set_difference < 0) {
                        set_difference = row[r].shared1;
                    }
                    set_difference -= col_thickness;
                    if (set_difference == 0) {
                        row[r].shared2 = F_NONE_S;
                    } else {
                        row[r].shared2 = set_difference + fcToS(tag_mark);
                    }
                }
            }
        }
        {
            var rp = pivot_row_start;
            const rp_end = rp + pivot_row_length;
            while (rp < rp_end) : (rp += 1) {
                const c = A[rp];
                var hash: usize = 0;
                var cur_score: usize = 0;
                var cp: usize = @intCast(col[c].start);
                var new_cp = cp;
                const cp_end = cp + @as(usize, @intCast(col[c].length));
                while (cp < cp_end) : (cp += 1) {
                    const r = A[cp];
                    const row_mark = row[r].shared2;
                    if (row[r].shared2 < 0) continue;
                    A[new_cp] = r;
                    new_cp += 1;
                    hash += r;
                    cur_score += @intCast(row_mark - fcToS(tag_mark));
                    cur_score = @min(cur_score, n);
                }
                col[c].length = @intCast(new_cp - @as(usize, @intCast(col[c].start)));
                if (col[c].length == 0) {
                    col[c].start = F_NONE_S;
                    const thickness: usize = @intCast(col[c].shared1);
                    pivot_row_degree -= thickness;
                    col[c].shared2 = @intCast(k);
                    k += thickness;
                } else {
                    col[c].shared2 = @intCast(cur_score);
                    hash %= n + 1;
                    const head_column = head[hash];
                    const head_column_s = fcToS(head_column);
                    const first_col: isize = if (head_column_s > F_NONE_S) blk: {
                        const hc = @as(usize, @intCast(head_column_s));
                        const f = col[hc].shared3;
                        col[hc].shared3 = @intCast(c);
                        break :blk f;
                    } else blk: {
                        const f = -(head_column_s + 2);
                        head[hash] = fcFromS(-fcS(c + 2));
                        break :blk f;
                    };
                    col[c].shared4 = first_col;
                    col[c].shared3 = @intCast(hash);
                }
            }
        }
        fcDetectSuperCols(col, A, head, pivot_row_start, pivot_row_length);
        col[pivot_col].start = F_NONE_S;
        tag_mark = fcClearMark(row, tag_mark + max_deg + 1, max_mark);
        {
            // Restore the regular score-bucket columns that were captured by
            // the hash-table overlay at index zero.
            var rp = pivot_row_start;
            var new_rp = rp;
            const rp_end = rp + pivot_row_length;
            while (rp < rp_end) : (rp += 1) {
                const c = A[rp];
                if (col[c].start < 0) continue;
                A[new_rp] = c;
                new_rp += 1;
                A[@intCast(col[c].start + col[c].length)] = pivot_row;
                col[c].length += 1;
                var cur_score: usize = @intCast(col[c].shared2);
                cur_score += pivot_row_degree;
                const max_score: usize = n - k - @as(usize, @intCast(col[c].shared1));
                cur_score -= @as(usize, @intCast(col[c].shared1));
                cur_score = @min(cur_score, max_score);
                col[c].shared2 = @intCast(cur_score);
                const next_col_s3: isize = fcToS(head[cur_score]);
                col[c].shared4 = next_col_s3;
                col[c].shared3 = F_NONE_S;
                if (next_col_s3 != F_NONE_S) {
                    col[@intCast(next_col_s3)].shared3 = @intCast(c);
                }
                head[cur_score] = c;
                min_score = @min(min_score, cur_score);
            }
            if (pivot_row_degree > 0) {
                const pr = pivot_row;
                row[pr].start = @intCast(pivot_row_start);
                row[pr].length = @intCast(new_rp - pivot_row_start);
                row[pr].shared1 = @intCast(pivot_row_degree);
                row[pr].shared2 = 0;
            }
        }
    }
    for (0..n) |i| {
        if (col[i].start != F_NONE_S and col[i].shared2 == F_NONE_S) {
            var parent: usize = i;
            while (true) {
                parent = @intCast(col[parent].shared1);
                if (col[parent].start == F_NONE_S) break;
            }
            var c: usize = i;
            var order: usize = @intCast(col[parent].shared2);
            while (true) {
                col[c].shared2 = @intCast(order);
                order += 1;
                col[c].shared1 = @intCast(parent);
                c = parent;
                if (col[c].shared2 != F_NONE_S) break;
            }
            col[parent].shared2 = @intCast(order);
        }
    }
    const perm = try scratch.alloc(usize, n);
    for (0..n) |c| {
        perm[@intCast(col[c].shared2)] = c;
    }

    // Postorder the elimination tree of A['perm, :]^T A['perm, :].
    const parent = try allocI(scratch, n + 1);
    const ancestor = try allocI(scratch, n + 1);
    const prev = try allocI(scratch, m);
    @memset(parent, -1);
    @memset(ancestor, -1);
    @memset(prev, -1);
    var kk: usize = 0;
    while (kk < n) : (kk += 1) {
        const src = perm[kk];
        var p0: usize = @intCast(mat.colptr[src] - 1);
        const e0: usize = @intCast(mat.colptr[src + 1] - 1);
        while (p0 < e0) : (p0 += 1) {
            const r0: usize = @intCast(mat.rowval[p0] - 1);
            var i: i64 = prev[r0];
            while (i != -1 and i < @as(i64, @intCast(kk))) {
                const inext = ancestor[@intCast(i)];
                ancestor[@intCast(i)] = @intCast(kk);
                if (inext == -1) parent[@intCast(i)] = @intCast(kk);
                i = inext;
            }
            prev[r0] = @intCast(kk);
        }
    }
    const p0vals = try scratch.alloc(u32, n);
    for (0..n) |i| p0vals[i] = @intCast(perm[i]);
    const ordered = try postorder0(scratch, parent[0..n], n, p0vals);
    return ordered[0..n];
}

fn directColamd(scratch: std.mem.Allocator, mat: *const matrices.Mat, n: usize) ![]i64 {
    const nrows = qrRowCount(mat, n);
    // Dense-row threshold matching Julia `_colamd_direct` (`dense = 10`).
    const nf: f64 = @floatFromInt(n);
    const dthresh: usize = @max(16, @as(usize, @intFromFloat(@ceil(10.0 * @sqrt(nf)))));

    // Internal column/element ids use 32-bit storage: the quotient-graph inner
    // loops are memory/cache bound.  Pack the per-column and per-element
    // fields touched by the merge inner loops into one struct each, and keep
    // element liveness in a compact bitset that stays in L1 (the element
    // metadata structs are too large to hit L1 on every random probe).
    const Id = u32;
    const NONE: Id = std.math.maxInt(Id);
    const nnz_u: u128 = mat.nnz;
    if (n >= NONE or nrows >= NONE or nnz_u >= NONE) return error.SizeOverflow;
    const max_elems = nrows + n + 5;
    if (max_elems >= NONE) return error.SizeOverflow;

    const Col = struct {
        eptr: Id,
        clen: Id,
        stamp: Id,
        active: Id,
    };
    const Elem = struct {
        off: Id,
        len: Id,
        /// `len - inter` (initialized to `len`; decremented once per member of
        /// the current merge element that also belongs to this element).
        diff: Id,
        stamp: Id,
    };
    const BNode = struct {
        indeg: Id,
        nxt: Id,
        prv: Id,
    };

    // Row -> sorted column incidence (CSR of A), built without forming AᴴA.
    // The CSR entries live at the front of `ebuf` and double as the initial
    // element storage (no copy of the row slices into a second array).
    const rcount = try scratch.alloc(Id, nrows);
    @memset(rcount, 0);
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        var p: usize = @intCast(mat.colptr[j - 1] - 1);
        const end: usize = @intCast(mat.colptr[j] - 1);
        while (p < end) : (p += 1) {
            const r: usize = @intCast(mat.rowval[p] - 1);
            rcount[r] += 1;
        }
    }
    const rptr = try scratch.alloc(Id, nrows + 1);
    rptr[0] = 0;
    var r: usize = 0;
    while (r < nrows) : (r += 1) rptr[r + 1] = rptr[r] + rcount[r];
    const nnz_id: usize = @intCast(nnz_u);
    const cap0 = nnz_id + 2 * n + 16;
    var ebuf = try scratch.alloc(Id, cap0);
    const rfill = try scratch.alloc(Id, nrows);
    @memcpy(rfill[0..nrows], rptr[0..nrows]);
    j = 1;
    while (j <= n) : (j += 1) {
        var p: usize = @intCast(mat.colptr[j - 1] - 1);
        const end: usize = @intCast(mat.colptr[j] - 1);
        while (p < end) : (p += 1) {
            const rr: usize = @intCast(mat.rowval[p] - 1);
            ebuf[rfill[rr]] = @intCast(j - 1);
            rfill[rr] += 1;
        }
    }

    // Count eligible row incidences per column for fixed-capacity cdata.
    const ninc = try scratch.alloc(Id, n);
    @memset(ninc, 0);
    r = 0;
    while (r < nrows) : (r += 1) {
        const cnt: usize = @intCast(rcount[r]);
        if (cnt < 2 or cnt > dthresh) continue;
        for (ebuf[rptr[r]..rptr[r + 1]]) |c| ninc[c] += 1;
    }

    const cols = try scratch.alloc(Col, n);
    var ctotal: usize = 0;
    var c: usize = 0;
    while (c < n) : (c += 1) {
        cols[c] = .{
            .eptr = @intCast(ctotal),
            .clen = 0,
            .stamp = 0,
            .active = 1,
        };
        ctotal += @as(usize, @intCast(ninc[c])) + 1;
    }
    const cdata = try scratch.alloc(Id, ctotal);
    const emeta = try scratch.alloc(Elem, max_elems);
    const alive = try scratch.alloc(u64, (max_elems + 63) >> 6);
    @memset(alive, 0);
    const bnodes = try scratch.alloc(BNode, n);
    for (bnodes) |*b| b.* = .{ .indeg = 0, .nxt = NONE, .prv = NONE };

    var nelem: usize = 0;
    var elem_used: usize = nnz_id;
    const maxdeg: Id = @intCast(n);
    r = 0;
    while (r < nrows) : (r += 1) {
        const cnt: usize = @intCast(rcount[r]);
        if (cnt < 2 or cnt > dthresh) continue;
        if (nelem >= max_elems) return error.BadMatrix;
        const mem = ebuf[rptr[r]..rptr[r + 1]];
        const eid: Id = @intCast(nelem);
        const cnt_i: Id = @intCast(cnt);
        emeta[nelem] = .{
            .off = rptr[r],
            .len = cnt_i,
            .diff = cnt_i,
            .stamp = 0,
        };
        bitSet(alive.ptr, eid);
        nelem += 1;
        for (mem) |c0| {
            const cu: usize = @intCast(c0);
            const col = &cols[cu];
            cdata[col.eptr + col.clen] = eid;
            col.clen += 1;
            bnodes[cu].indeg = @min(maxdeg, bnodes[cu].indeg + cnt_i - 1);
        }
    }

    const head = try scratch.alloc(Id, n + 1);
    @memset(head, NONE);
    c = 0;
    while (c < n) : (c += 1) {
        const d = bnodes[c].indeg;
        const h = head[d];
        bnodes[c].nxt = h;
        if (h != NONE) bnodes[h].prv = @intCast(c);
        head[d] = @intCast(c);
    }
    var mindeg: Id = 0;
    const perm = try scratch.alloc(Id, n);
    var nperm: usize = 0;
    var st: Id = 0;
    var cst: Id = 0;
    var members = std.ArrayListUnmanaged(Id).empty;
    defer members.deinit(scratch);
    const emp = emeta.ptr;
    const cd = cdata.ptr;
    const colp = cols.ptr;
    const bnp = bnodes.ptr;
    const al = alive.ptr;

    while (nperm < n) {
        while (mindeg <= maxdeg and head[mindeg] == NONE) mindeg += 1;
        if (mindeg > maxdeg) break;
        const p: Id = head[mindeg];
        const nx: Id = bnp[p].nxt;
        head[mindeg] = nx;
        if (nx != NONE) bnp[nx].prv = NONE;
        const pu: usize = @intCast(p);
        colp[pu].active = 0;
        perm[nperm] = p;
        nperm += 1;

        // Merge all active elements containing the pivot column into one new
        // element E = union(members) \ {p}.
        st += 1;
        members.clearRetainingCapacity();
        const pcol = colp[pu];
        const pbase: usize = @intCast(pcol.eptr);
        const plen: u32 = pcol.clen;
        var pi: u32 = 0;
        while (pi < plen) : (pi += 1) {
            const eu: Id = cd[pbase + pi];
            if (!bitTest(al, eu)) continue;
            bitClear(al, eu);
            const em = &emp[eu];
            const eo: usize = @intCast(em.off);
            const elen: usize = @intCast(em.len);
            for (ebuf[eo .. eo + elen]) |c0| {
                if (c0 == p) continue;
                const cu: usize = @intCast(c0);
                const col = &colp[cu];
                if (col.active == 0) continue;
                if (col.stamp != st) {
                    colp[cu].stamp = st;
                    try members.append(scratch, c0);
                }
            }
        }
        colp[pu].clen = 0;
        const nm = members.items.len;
        if (nm == 0) continue;

        if (nm >= 2) {
            if (nelem >= max_elems) return error.BadMatrix;
            if (elem_used + nm > ebuf.len) {
                const new_cap = @max(ebuf.len * 2, elem_used + nm + 16);
                ebuf = try scratch.realloc(ebuf, new_cap);
            }
            const off_new: Id = @intCast(elem_used);
            const nm_i: Id = @intCast(nm);
            emeta[nelem] = .{
                .off = off_new,
                .len = nm_i,
                .diff = nm_i,
                .stamp = 0,
            };
            @memcpy(ebuf[elem_used .. elem_used + nm], members.items);
            elem_used += nm;
            const ne: Id = @intCast(nelem);
            bitSet(al, ne);
            nelem += 1;

            // Compact each member column's element list (dropping dead
            // elements) and accumulate |e ∩ E| directly per surviving element.
            cst += 1;
            const mitems = members.items;
            for (mitems, 0..) |c0, mi| {
                if (mi + 4 < nm) @prefetch(&colp[@intCast(mitems[mi + 4])], .{ .rw = .write, .locality = 3, .cache = .data });
                const cu: usize = @intCast(c0);
                const col = &colp[cu];
                const base: u32 = col.eptr;
                const len: u32 = col.clen;
                const cdcol = cd + base;
                var w: u32 = 0;
                var li: u32 = 0;
                while (li < len) : (li += 1) {
                    if (li + 6 < len) @prefetch(&emp[cdcol[li + 6]], .{ .rw = .write, .locality = 3, .cache = .data });
                    const e = cdcol[li];
                    if (!bitTest(al, e)) continue;
                    cdcol[w] = e;
                    w += 1;
                    const em = &emp[e];
                    if (em.stamp != cst) {
                        em.stamp = cst;
                        em.diff = em.len - 1;
                    } else {
                        em.diff -= 1;
                    }
                }
                colp[cu].clen = w;
            }

            // Recompute the approximate degree of each member column:
            //   |E \ {c}| + sum over kept elements e∋c of (|e| - |e ∩ E|).
            for (mitems, 0..) |c0, mi| {
                if (mi + 4 < nm) {
                    const nxtc = @as(usize, @intCast(mitems[mi + 4]));
                    @prefetch(&colp[nxtc], .{ .rw = .write, .locality = 3, .cache = .data });
                    @prefetch(&bnp[nxtc], .{ .rw = .write, .locality = 3, .cache = .data });
                }
                const cu: usize = @intCast(c0);
                const col = &colp[cu];
                const base: u32 = col.eptr;
                const cl: u32 = col.clen;
                cd[base + cl] = ne;
                colp[cu].clen = cl + 1;

                // unlink cu from its old degree bucket
                var bn = bnp[cu];
                const d = bn.indeg;
                const pc = bn.prv;
                const xc = bn.nxt;
                if (pc != NONE) {
                    bnp[pc].nxt = xc;
                } else {
                    head[d] = xc;
                }
                if (xc != NONE) bnp[xc].prv = pc;

                var nd: u32 = @as(u32, @intCast(nm - 1));
                const cdcol = cd + base;
                var ei: u32 = 0;
                while (ei < cl) : (ei += 1) {
                    if (ei + 6 < cl) @prefetch(&emp[cdcol[ei + 6]], .{ .rw = .read, .locality = 3, .cache = .data });
                    nd += emp[cdcol[ei]].diff;
                }
                const ndi: Id = @min(nd, maxdeg);
                bn.indeg = ndi;
                bn.prv = NONE;
                const h = head[ndi];
                bn.nxt = h;
                if (h != NONE) bnp[h].prv = c0;
                head[ndi] = c0;
                bnp[cu] = bn;
                if (ndi < mindeg) mindeg = ndi;
            }
        } else {
            const c0 = members.items[0];
            const cu: usize = @intCast(c0);
            const col = &colp[cu];
            if (col.active == 0) continue;
            var bn = bnp[cu];
            const d = bn.indeg;
            const pc = bn.prv;
            const xc = bn.nxt;
            if (pc != NONE) {
                bnp[pc].nxt = xc;
            } else {
                head[d] = xc;
            }
            if (xc != NONE) bnp[xc].prv = pc;

            var nd: u32 = 0;
            const base: u32 = col.eptr;
            const len: u32 = col.clen;
            const cdcol = cd + base;
            var w: u32 = 0;
            var li: u32 = 0;
            while (li < len) : (li += 1) {
                const e = cdcol[li];
                if (!bitTest(al, e)) continue;
                cdcol[w] = e;
                w += 1;
                nd += emp[e].len - 1;
            }
            colp[cu].clen = w;
            const ndi: Id = @min(nd, maxdeg);
            bn.indeg = ndi;
            bn.prv = NONE;
            const h = head[ndi];
            bn.nxt = h;
            if (h != NONE) bnp[h].prv = c0;
            head[ndi] = c0;
            bnp[cu] = bn;
            if (ndi < mindeg) mindeg = ndi;
        }
    }
    if (nperm < n) {
        c = 0;
        while (c < n) : (c += 1) {
            if (colp[c].active != 0) {
                perm[nperm] = @intCast(c);
                nperm += 1;
            }
        }
    }

    // Postorder the elimination tree of A['perm, :]^T A['perm, :].
    const parent = try allocI(scratch, n + 1);
    const ancestor = try allocI(scratch, n + 1);
    const prev = try allocI(scratch, nrows);
    @memset(parent, -1);
    @memset(ancestor, -1);
    @memset(prev, -1);
    var k: usize = 0;
    while (k < n) : (k += 1) {
        const src: usize = @intCast(perm[k]);
        var p: usize = @intCast(mat.colptr[src] - 1);
        const e: usize = @intCast(mat.colptr[src + 1] - 1);
        while (p < e) : (p += 1) {
            const r0: usize = @intCast(mat.rowval[p] - 1);
            var i: i64 = prev[r0];
            while (i != -1 and i < @as(i64, @intCast(k))) {
                const inext = ancestor[@intCast(i)];
                ancestor[@intCast(i)] = @intCast(k);
                if (inext == -1) parent[@intCast(i)] = @intCast(k);
                i = inext;
            }
            prev[r0] = @intCast(k);
        }
    }
    const ordered = try postorder0(scratch, parent[0..n], n, perm[0..n]);
    return ordered[0..n];
}

fn identityPerm(allocator: std.mem.Allocator, n: usize) !amd.Perm {
    const p = try allocator.alloc(types.Index, n + 1);
    p[0] = 0;
    for (0..n) |i| p[i + 1] = @intCast(i + 1);
    return .{ .n = @intCast(n), .p = p };
}

/// Port of `colamd(A; dense = 10, aggressive = true, variant = :faithful)`:
/// natural order if the QR fill heuristic says the ordering cannot help,
/// otherwise direct matrix-based COLAMD, kept only if its exact R fill beats
/// the natural order's.
pub fn colamd(allocator: std.mem.Allocator, mat: *const matrices.Mat) !amd.Perm {
    const scratch = ordMiscScratch();

    const n = try toUsize(mat.n);
    if (n == 0) return identityPerm(allocator, n);
    if (qrNarrowBanded(mat, n)) return identityPerm(allocator, n);
    const nnz: i64 = @intCast(mat.nnz);
    // Structural R has at most n(n+1)/2 entries. If even that worst-case fill
    // is within the natural-order early-out threshold, no ordering can change
    // the early-out outcome; skip the exact symbolic reach pass (dense
    // patterns hit this and avoid an O(nnz) scan).
    const n128: u128 = @intCast(n);
    const max_natfill: u128 = n128 * (n128 + 1) / 2;
    if (max_natfill <= @as(u128, @intCast(2 * nnz + @as(i64, @intCast(n))))) {
        return identityPerm(allocator, n);
    }
    const threshold: i64 = 2 * nnz + @as(i64, @intCast(n));
    const p0 = if (n <= 64) try directColamd(scratch, mat, n) else try directColamdFast(scratch, mat, n);
    const pfill = try qrFillFast(scratch, mat, p0);
    const natfill = try qrFillFast(scratch, mat, null);
    if (natfill <= threshold or pfill >= natfill) return identityPerm(allocator, n);
    const p = try allocator.alloc(types.Index, n + 1);
    p[0] = 0;
    for (0..n) |i| p[i + 1] = @intCast(p0[i] + 1);
    return .{ .n = @intCast(n), .p = p };
}

// ---------------------------------------------------------------------------
// Nested dissection (`nested_dissection.jl`)
// ---------------------------------------------------------------------------

const ND_MIN: u64 = 32;

/// Growable list of level slices (each a subslice of scratch memory).
const SliceList = struct {
    allocator: std.mem.Allocator,
    items: [][]i64,
    len: usize = 0,

    fn init(allocator: std.mem.Allocator, cap: usize) !SliceList {
        return .{
            .allocator = allocator,
            .items = try allocator.alloc([]i64, @max(cap, 8)),
        };
    }

    fn append(self: *SliceList, v: []i64) !void {
        if (self.len == self.items.len) {
            self.items = try self.allocator.realloc(self.items, self.items.len * 2 + 8);
        }
        self.items[self.len] = v;
        self.len += 1;
    }
};

/// A symmetric-structure adjacency in CSR: `acols[first[v]..first[v]+len[v]-1]`
/// are the 1-based configured-index (`types.Index`) neighbors of 0-based
/// vertex `v`, ascending and unique.
const Adj = struct {
    n: usize,
    acols: []types.Index,
    first: []usize,
    len: []usize,
};

fn buildAdjacency(scratch: std.mem.Allocator, mat: *const matrices.Mat, n: usize) !Adj {
    const counts = try scratch.alloc(usize, n + 1);
    @memset(counts, 0);
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        var p: usize = @intCast(mat.colptr[j - 1] - 1);
        const end: usize = @intCast(mat.colptr[j] - 1);
        while (p < end) : (p += 1) {
            const i: usize = @intCast(mat.rowval[p] - 1);
            if (i != j - 1) counts[i] += 1;
        }
    }
    const ptr = try scratch.alloc(usize, n + 1);
    ptr[0] = 0;
    for (0..n) |i| ptr[i + 1] = ptr[i] + counts[i];
    const I = types.Index;
    const raw = try scratch.alloc(I, ptr[n]);
    const cursor = try scratch.alloc(usize, n);
    @memcpy(cursor, ptr[0..n]);
    j = 1;
    while (j <= n) : (j += 1) {
        var p: usize = @intCast(mat.colptr[j - 1] - 1);
        const end: usize = @intCast(mat.colptr[j] - 1);
        while (p < end) : (p += 1) {
            const i: usize = @intCast(mat.rowval[p] - 1);
            if (i == j - 1) continue;
            raw[cursor[i]] = @intCast(j);
            cursor[i] += 1;
        }
    }

    // Each vertex's list is already ascending (j loops ascending); remove
    // adjacent duplicates in place, compacting into `acols`.
    const acols = try scratch.alloc(I, ptr[n]);
    const first = try scratch.alloc(usize, n + 1);
    const alen = try scratch.alloc(usize, n);
    var w: usize = 0;
    for (0..n) |i| {
        first[i] = w;
        var prev: I = 0;
        var q = ptr[i];
        const e = ptr[i + 1];
        while (q < e) : (q += 1) {
            const v = raw[q];
            if (v != prev) {
                acols[w] = v;
                w += 1;
                prev = v;
            }
        }
        alen[i] = w - first[i];
    }
    first[n] = w;

    return .{ .n = n, .acols = acols, .first = first, .len = alen };
}

/// Breadth-first levels (0-based level index) of the subgraph induced by
/// `verts`, from `src`; `verts` are 0-based and `src` is one of them.
fn bfsLevels(
    scratch: std.mem.Allocator,
    adj: *const Adj,
    n: usize,
    verts: []const i64,
    src: i64,
) ![]const []i64 {
    const inverts = try scratch.alloc(bool, n);
    @memset(inverts, false);
    for (verts) |v| inverts[@intCast(v)] = true;
    const dist = try allocI(scratch, n);
    @memset(dist, -1);
    dist[@intCast(src)] = 0;

    var queue = try IList.init(scratch, verts.len);
    try queue.append(src);
    var levels = try SliceList.init(scratch, 64);

    while (queue.len > 0) {
        var level = try IList.init(scratch, queue.len);
        var nextq = try IList.init(scratch, queue.len + 1);
        for (queue.items[0..queue.len]) |uu| {
            const u: usize = @intCast(uu);
            try level.append(@intCast(u));
            const s = adj.first[u];
            const e = s + adj.len[u];
            var t = s;
            while (t < e) : (t += 1) {
                const wv: usize = @intCast(adj.acols[t] - 1);
                if (inverts[wv] and dist[wv] == -1) {
                    dist[wv] = dist[u] + 1;
                    try nextq.append(@intCast(wv));
                }
            }
        }
        try levels.append(level.items[0..level.len]);
        queue = nextq;
    }
    return levels.items[0..levels.len];
}

/// Pseudo-peripheral vertex: two BFS sweeps, taking the first vertex of the
/// last level each time (`_peripheral`).
fn peripheral(
    scratch: std.mem.Allocator,
    adj: *const Adj,
    n: usize,
    verts: []const i64,
) !i64 {
    var src = verts[0];
    var it: usize = 0;
    while (it < 2) : (it += 1) {
        const levels = try bfsLevels(scratch, adj, n, verts, src);
        src = levels[levels.len - 1][0];
    }
    return src;
}

/// Stable insertion sort of `verts` by adjacency degree (Julia `sort` is
/// stable; equal degrees keep their previous relative order).
fn stableSortByDegree(verts: []i64, alen: []const usize) void {
    var i: usize = 1;
    while (i < verts.len) : (i += 1) {
        const key = verts[i];
        const keylen = alen[@intCast(key)];
        var j = i;
        while (j > 0 and alen[@intCast(verts[j - 1])] > keylen) : (j -= 1) {
            verts[j] = verts[j - 1];
        }
        verts[j] = key;
    }
}

/// Recursively order `verts` into `perm[pos...]` (`_nd_recurse!`).
fn ndRecurse(
    scratch: std.mem.Allocator,
    adj: *const Adj,
    n: usize,
    verts: []i64,
    perm: []types.Index,
    pos: *usize,
    min_size: usize,
) !void {
    const nv = verts.len;
    if (nv == 0) return;
    if (nv <= min_size) {
        stableSortByDegree(verts, adj.len);
        for (verts) |v| {
            perm[pos.* + 1] = @intCast(v + 1);
            pos.* += 1;
        }
        return;
    }

    const src = try peripheral(scratch, adj, n, verts);
    const levels = try bfsLevels(scratch, adj, n, verts, src);

    // Separator: the level where the cumulative size crosses half.
    var total: usize = 0;
    var sep: usize = levels.len;
    const target: usize = nv / 2;
    var li: usize = 0;
    while (li < levels.len) : (li += 1) {
        total += levels[li].len;
        if (total >= target) {
            sep = li + 1;
            break;
        }
    }

    var left = try IList.init(scratch, nv);
    var separator = try IList.init(scratch, nv);
    var right = try IList.init(scratch, nv);
    const covered = try scratch.alloc(bool, n);
    @memset(covered, false);
    for (levels, 0..) |lvl, idx| {
        if (idx + 1 < sep) {
            for (lvl) |v| try left.append(v);
        } else if (idx + 1 == sep) {
            for (lvl) |v| try separator.append(v);
        } else {
            for (lvl) |v| try right.append(v);
        }
        for (lvl) |v| covered[@intCast(v)] = true;
    }

    var rest = try IList.init(scratch, 8);
    for (verts) |v| {
        if (!covered[@intCast(v)]) try rest.append(v);
    }

    try ndRecurse(scratch, adj, n, left.items[0..left.len], perm, pos, min_size);
    try ndRecurse(scratch, adj, n, right.items[0..right.len], perm, pos, min_size);
    try ndRecurse(scratch, adj, n, rest.items[0..rest.len], perm, pos, min_size);
    for (separator.items[0..separator.len]) |v| {
        perm[pos.* + 1] = @intCast(v + 1);
        pos.* += 1;
    }
}

/// Port of `nested_dissection(A; min_size = 32)`: recursive level-structure
/// separators on the stored pattern of `A` (via `A`'s row lists), with the
/// separator placed last at every recursion level.
pub fn nestedDissection(allocator: std.mem.Allocator, mat: *const matrices.Mat) !amd.Perm {
    return nestedDissectionMin(allocator, mat, ND_MIN);
}

pub fn nestedDissectionMin(
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    min_size: u64,
) !amd.Perm {
    const scratch = ordMiscScratch();

    const n = try toUsize(mat.n);
    const adj = try buildAdjacency(scratch, mat, n);

    const perm = try allocator.alloc(types.Index, n + 1);
    errdefer allocator.free(perm);
    perm[0] = 0;
    var pos: usize = 0;

    const seen = try scratch.alloc(u8, n);
    @memset(seen, 0);
    var comp = try IList.init(scratch, 64);
    var queue = try IList.init(scratch, 64);

    var start: usize = 0;
    while (start < n) : (start += 1) {
        if (seen[start] != 0) continue;
        comp.clear();
        queue.clear();
        seen[start] = 1;
        try queue.append(@intCast(start));
        var head: usize = 0;
        while (head < queue.len) : (head += 1) {
            const u: usize = @intCast(queue.items[head]);
            try comp.append(@intCast(u));
            const s = adj.first[u];
            const e = s + adj.len[u];
            var t = s;
            while (t < e) : (t += 1) {
                const wv: usize = @intCast(adj.acols[t] - 1);
                if (seen[wv] == 0) {
                    seen[wv] = 1;
                    try queue.append(@intCast(wv));
                }
            }
        }
        std.mem.sort(i64, comp.items[0..comp.len], {}, std.sort.asc(i64));
        try ndRecurse(scratch, &adj, n, comp.items[0..comp.len], perm, &pos, @intCast(min_size));
    }
    std.debug.assert(pos == n);

    return .{ .n = mat.n, .p = perm };
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

fn buildTridiag4(allocator: std.mem.Allocator) !matrices.Mat {
    const I = types.Index;
    const n: usize = 4;
    const nnz: usize = 10;
    const colptr = try allocator.alloc(I, n + 1);
    errdefer allocator.free(colptr);
    const rowval = try allocator.alloc(I, nnz);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(types.Real, nnz);
    errdefer allocator.free(nzval);
    @memcpy(colptr, &[_]I{ 1, 3, 6, 9, 11 });
    @memcpy(rowval, &[_]I{ 1, 2, 1, 2, 3, 2, 3, 4, 3, 4 });
    @memcpy(nzval, &[_]types.Real{ 2, -1, -1, 2, -1, -1, 2, -1, -1, 2 });
    return .{ .dim = 0, .N = 0, .n = n, .nnz = nnz, .colptr = colptr, .rowval = rowval, .nzval = nzval };
}

fn expectValidPerm(n: usize, p: []const types.Index) !void {
    try testing.expectEqual(n + 1, p.len);
    const seen = try testing.allocator.alloc(u8, n + 1);
    defer testing.allocator.free(seen);
    @memset(seen, 0);
    const nidx: types.Index = @intCast(n);
    for (p[1..]) |v| {
        try testing.expect(v >= 1 and v <= nidx);
        try testing.expectEqual(@as(u8, 0), seen[@intCast(v)]);
        seen[@intCast(v)] = 1;
    }
    for (seen[1..]) |v| try testing.expectEqual(@as(u8, 1), v);
}

fn expectPerm(expected: []const types.Index, p: *const amd.Perm) !void {
    try testing.expectEqual(expected.len, p.p.len);
    try testing.expectEqualSlices(types.Index, expected, p.p);
}

test "amdFaithful: tridiagonal n=4 matches Jabr (both aggressive flags)" {
    const allocator = testing.allocator;
    var m = try buildTridiag4(allocator);
    defer m.deinit(allocator);

    var pa = try amdFaithful(allocator, &m, true);
    defer pa.deinit(allocator);
    try expectPerm(&[_]types.Index{ 0, 4, 3, 1, 2 }, &pa);
    try expectValidPerm(4, pa.p);

    var pn = try amdFaithful(allocator, &m, false);
    defer pn.deinit(allocator);
    try expectPerm(&[_]types.Index{ 0, 4, 3, 1, 2 }, &pn);
}

test "amdFaithful: lap3d N=2 distinguishes aggressive absorption" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap3d(allocator, 2);
    defer m.deinit(allocator);

    var pa = try amdFaithful(allocator, &m, true);
    defer pa.deinit(allocator);
    try expectPerm(&[_]types.Index{ 0, 2, 3, 5, 8, 1, 4, 7, 6 }, &pa);

    var pn = try amdFaithful(allocator, &m, false);
    defer pn.deinit(allocator);
    try expectPerm(&[_]types.Index{ 0, 3, 2, 5, 8, 6, 1, 4, 7 }, &pn);
}

test "amdFaithful: lap2d N=3 matches Jabr (agg true/false)" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 3);
    defer m.deinit(allocator);

    var pa = try amdFaithful(allocator, &m, true);
    defer pa.deinit(allocator);
    try expectPerm(&[_]types.Index{ 0, 3, 9, 1, 7, 4, 2, 6, 8, 5 }, &pa);

    var pn = try amdFaithful(allocator, &m, false);
    defer pn.deinit(allocator);
    try expectPerm(&[_]types.Index{ 0, 3, 9, 1, 7, 4, 5, 2, 8, 6 }, &pn);
}

test "amdFaithful: arrow dense-row reduction (agg / non-agg) and lap2d N=2" {
    const allocator = testing.allocator;

    var arrow = try matrices.buildArrow(allocator, 64);
    defer arrow.deinit(allocator);

    var pa = try amdFaithful(allocator, &arrow, true);
    defer pa.deinit(allocator);
    try expectValidPerm(64, pa.p);
    // Dense hub last for the aggressive variant: reverse natural order.
    try testing.expectEqual(@as(types.Index, 64), pa.p[1]);
    try testing.expectEqual(@as(types.Index, 63), pa.p[2]);
    try testing.expectEqual(@as(types.Index, 1), pa.p[64]);

    var pn = try amdFaithful(allocator, &arrow, false);
    defer pn.deinit(allocator);
    try expectValidPerm(64, pn.p);
    try testing.expectEqual(@as(types.Index, 3), pn.p[1]);
    try testing.expectEqual(@as(types.Index, 2), pn.p[63]);
    try testing.expectEqual(@as(types.Index, 1), pn.p[64]);

    var lap = try matrices.buildLap2d(allocator, 2);
    defer lap.deinit(allocator);
    var pm = try amdFaithful(allocator, &lap, true);
    defer pm.deinit(allocator);
    try expectPerm(&[_]types.Index{ 0, 4, 1, 2, 3 }, &pm);
}

test "colamd: lap3d N=3 non-natural matches Jabr" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap3d(allocator, 3);
    defer m.deinit(allocator);

    var p = try colamd(allocator, &m);
    defer p.deinit(allocator);
    try expectPerm(&[_]types.Index{
        0, 19, 27, 3,  12, 6,  2,  7,  16, 8,  4,  18, 22, 5,
        9, 25, 21, 10, 1,  26, 24, 20, 23, 17, 15, 14, 13, 11,
    }, &p);
    try expectValidPerm(27, p.p);
}

test "colamd: natural-order early outs (arrow, lap2d N=3, lap2d N=4)" {
    const allocator = testing.allocator;

    var arrow = try matrices.buildArrow(allocator, 64);
    defer arrow.deinit(allocator);
    var pa = try colamd(allocator, &arrow);
    defer pa.deinit(allocator);
    try expectValidPerm(64, pa.p);
    for (1..65) |i| try testing.expectEqual(@as(types.Index, @intCast(i)), pa.p[i]);

    var m3 = try matrices.buildLap2d(allocator, 3);
    defer m3.deinit(allocator);
    var p3 = try colamd(allocator, &m3);
    defer p3.deinit(allocator);
    for (1..10) |i| try testing.expectEqual(@as(types.Index, @intCast(i)), p3.p[i]);

    var m4 = try matrices.buildLap2d(allocator, 4);
    defer m4.deinit(allocator);
    var p4 = try colamd(allocator, &m4);
    defer p4.deinit(allocator);
    for (1..17) |i| try testing.expectEqual(@as(types.Index, @intCast(i)), p4.p[i]);
}

test "colamd: square 2D grid reduces R fill vs natural" {
    const allocator = testing.allocator;
    // A 16x16 5-point grid has n = 256, bw = 16 (bw^2 == n): Jabr's narrow-band
    // shortcut would return the natural order, but natural R fill is O(n^1.5)
    // (~7724) and COLAMD cuts it substantially (~5334).
    var m = try matrices.buildLap2d(allocator, 16);
    defer m.deinit(allocator);
    const n: usize = @intCast(m.n);

    var p = try colamd(allocator, &m);
    defer p.deinit(allocator);
    try expectValidPerm(n, p.p);

    var is_identity = true;
    for (1..n + 1) |i| {
        if (p.p[i] != @as(types.Index, @intCast(i))) {
            is_identity = false;
            break;
        }
    }
    try testing.expect(!is_identity);

    const p0 = try allocator.alloc(i64, n);
    defer allocator.free(p0);
    for (0..n) |i| p0[i] = @intCast(p.p[i + 1] - 1);
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const scratch = arena_state.allocator();
    const natfill = try qrFillWithPerm(scratch, &m, null);
    const pfill = try qrFillWithPerm(scratch, &m, p0);
    try testing.expect(pfill < natfill);
}

test "nestedDissection: tridiagonal 4 and lap2d N=3 match Jabr" {
    const allocator = testing.allocator;

    var tri = try buildTridiag4(allocator);
    defer tri.deinit(allocator);
    var p1 = try nestedDissection(allocator, &tri);
    defer p1.deinit(allocator);
    try expectPerm(&[_]types.Index{ 0, 1, 4, 2, 3 }, &p1);

    var m = try matrices.buildLap2d(allocator, 3);
    defer m.deinit(allocator);
    var p2 = try nestedDissection(allocator, &m);
    defer p2.deinit(allocator);
    try expectPerm(&[_]types.Index{ 0, 1, 3, 7, 9, 2, 4, 6, 8, 5 }, &p2);
}

test "all orderings: valid permutations and deterministic on medium cases" {
    const allocator = testing.allocator;

    const cases = [_]struct { kind: matrices.Kind, N: u64 }{
        .{ .kind = .lap2d, .N = 16 }, // n = 256
        .{ .kind = .lap3d, .N = 4 }, // n = 64
        .{ .kind = .randspd, .N = 64 },
        .{ .kind = .arrow, .N = 64 },
    };

    for (cases) |cs| {
        var m = try matrices.build(allocator, cs.kind, cs.N);
        defer m.deinit(allocator);
        const n: usize = @intCast(m.n);

        var f1 = try amdFaithful(allocator, &m, true);
        defer f1.deinit(allocator);
        try expectValidPerm(n, f1.p);
        var f1b = try amdFaithful(allocator, &m, true);
        defer f1b.deinit(allocator);
        try testing.expectEqualSlices(types.Index, f1.p, f1b.p);

        var f0 = try amdFaithful(allocator, &m, false);
        defer f0.deinit(allocator);
        try expectValidPerm(n, f0.p);
        var f0b = try amdFaithful(allocator, &m, false);
        defer f0b.deinit(allocator);
        try testing.expectEqualSlices(types.Index, f0.p, f0b.p);

        var pc = try colamd(allocator, &m);
        defer pc.deinit(allocator);
        try expectValidPerm(n, pc.p);
        var pcb = try colamd(allocator, &m);
        defer pcb.deinit(allocator);
        try testing.expectEqualSlices(types.Index, pc.p, pcb.p);

        var pn = try nestedDissection(allocator, &m);
        defer pn.deinit(allocator);
        try expectValidPerm(n, pn.p);
        var pnb = try nestedDissection(allocator, &m);
        defer pnb.deinit(allocator);
        try testing.expectEqualSlices(types.Index, pn.p, pnb.p);
    }
}

test "kktPairedPerm: balanced saddle-point pairs variable then constraint" {
    const allocator = testing.allocator;
    const g = 3;
    const nv = g * g;
    const n = 2 * nv;
    const cp = try allocator.alloc(types.Index, n + 1);
    defer allocator.free(cp);
    const rv = try allocator.alloc(types.Index, n * n);
    defer allocator.free(rv);
    const vx = try allocator.alloc(types.Real, n * n);
    defer allocator.free(vx);
    var q: usize = 0;
    cp[0] = 1;
    var c: usize = 0;
    while (c < n) : (c += 1) {
        var r: usize = 0;
        while (r < n) : (r += 1) {
            var has = false;
            var val: types.Real = 0;
            if (c < nv) {
                if (r < nv) {
                    const ri = r / g;
                    const ci = r % g;
                    const rj = c / g;
                    const cj = c % g;
                    if (r == c) {
                        has = true;
                        val = 4;
                    } else if ((ri == rj and (ci + 1 == cj or cj + 1 == ci)) or
                        (ci == cj and (ri + 1 == rj or rj + 1 == ri)))
                    {
                        has = true;
                        val = 1;
                    }
                } else if (r - nv == c) {
                    has = true;
                    val = 1;
                }
            } else if (r < nv and c - nv == r) {
                has = true;
                val = 1;
            }
            if (!has) continue;
            rv[q] = @intCast(r + 1);
            vx[q] = val;
            q += 1;
        }
        cp[c + 1] = @intCast(q + 1);
    }
    const m = matrices.Mat{
        .dim = 0,
        .N = 0,
        .n = n,
        .nnz = q,
        .colptr = cp,
        .rowval = rv[0..q],
        .nzval = vx[0..q],
    };
    const p_opt = try kktPairedPerm(allocator, &m);
    try testing.expect(p_opt != null);
    defer allocator.free(p_opt.?);
    const p = p_opt.?;
    try testing.expectEqual(@as(usize, n + 1), p.len);
    var seen = try allocator.alloc(bool, n + 1);
    defer allocator.free(seen);
    @memset(seen, false);
    var i: usize = 1;
    while (i <= n) : (i += 1) {
        try testing.expect(p[i] >= 1 and p[i] <= n and !seen[@intCast(p[i])]);
        seen[@intCast(p[i])] = true;
    }
    // Every variable (1..nv) is immediately followed by its paired constraint.
    i = 1;
    while (i <= n) : (i += 2) {
        try testing.expect(p[i] <= nv and p[i + 1] > nv);
        try testing.expectEqual(p[i + 1], p[i] + nv);
    }
}
