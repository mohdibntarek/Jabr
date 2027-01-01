//! Classic quotient-graph Approximate Minimum Degree (AMD) ordering.
//!
//! Ported from the user's own Jabr source `Direct/ordering/amd.jl`:
//!   * `amd` (dense-row detection + `_amd_reduce` + final permutation
//!     expansion with dense rows last),
//!   * `countoff`,
//!   * `_amd_core` (native quotient-graph minimum degree), which follows
//!     Amestoy, Davis & Duff, *An Approximate Minimum Degree Ordering
//!     Algorithm*, SIAM J. Matrix Anal. Appl. 17(4), 1996, and Davis,
//!     *Direct Methods for Sparse Linear Systems*, Ch. 7.
//!
//! The port is intentionally faithful (including tie-breaking) so the output
//! is *identical* to Jabr's `variant = :classic`, which is a deterministic
//! integer algorithm. Internals use `i64` to match Julia's `Int` exactly
//! (`elen[v] < 0` marks absorbed elements); the returned permutation and the
//! public sparse arrays use the configured `types.Index` (`i64` by default,
//! which keeps the historical `u64` permutation bytes identical).
//!
//! Only the classic variant is ported; the SuiteSparse-style faithful variant
//! (`_amd_faithful`) and the hybrid selector are out of scope.

const std = @import("std");
const matrices = @import("matrices.zig");
const symbolic = @import("symbolic.zig"); // used by the fill-reduction test
const io_helpers = @import("io.zig");
const types = @import("types.zig");

/// `dense` threshold factor from `amd.jl` (alpha = 10.0).
pub const dense_alpha: f64 = 10.0;
/// Aggressive flag default. The classic core accepts it for interface parity
/// but does not branch on it (as in Jabr's `_amd_core`).
pub const aggressive_default: bool = true;

pub const Perm = struct {
    n: u64,
    /// 1-based permutation `p[new] = old`, len n+1, index 0 dummy.
    /// Configured `types.Index` width (`i64` default).
    p: []types.Index,

    pub fn deinit(self: *Perm, allocator: std.mem.Allocator) void {
        allocator.free(self.p);
        self.* = undefined;
    }
};

fn toUsize(v: u64) !usize {
    return std.math.cast(usize, v) orelse error.SizeOverflow;
}

fn allocI(allocator: std.mem.Allocator, len: usize) ![]i64 {
    const s = try allocator.alloc(i64, len);
    @memset(s, 0);
    return s;
}

/// Growable i64 buffer. `len` is the next write position; `iw` starts at 1 so
/// index 0 stays a dummy slot (1-based positions like Julia's vectors).
const Vec = struct {
    allocator: std.mem.Allocator,
    items: []i64,
    len: usize,

    fn init(allocator: std.mem.Allocator, cap: usize) !Vec {
        return .{
            .allocator = allocator,
            .items = try allocator.alloc(i64, @max(cap, 8)),
            .len = 0,
        };
    }

    fn append(self: *Vec, v: i64) !void {
        if (self.len == self.items.len) {
            self.items = try self.allocator.realloc(self.items, 2 * self.items.len);
        }
        self.items[self.len] = v;
        self.len += 1;
    }

    fn pop(self: *Vec) i64 {
        self.len -= 1;
        return self.items[self.len];
    }

    fn isEmpty(self: *const Vec) bool {
        return self.len == 0;
    }
};

// ---------------------------------------------------------------------------
// Normalized CSC ("Julia layout": 1-based positions, dummy slots)
// ---------------------------------------------------------------------------

const Csc = struct {
    n: usize,
    /// colptr[i]..colptr[i+1]-1 are 1-based positions in `rowval`; len n+2,
    /// index 0 dummy.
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
        var k: usize = 1;
        while (k <= nnz) : (k += 1) rowval[k] = @intCast(mat.rowval[k - 1]);

        return .{ .n = n, .colptr = colptr, .rowval = rowval, .nnz = nnz };
    }

    fn deinit(self: *Csc, allocator: std.mem.Allocator) void {
        allocator.free(self.colptr);
        allocator.free(self.rowval);
        self.* = undefined;
    }
};

/// Off-diagonal degree of column `i` (amd.jl `countoff`).
fn countoff(csc: *const Csc, i: i64) i64 {
    var d: i64 = 0;
    var c: i64 = csc.colptr[@intCast(i)];
    const end: i64 = csc.colptr[@intCast(i + 1)];
    while (c < end) : (c += 1) {
        if (csc.rowval[@intCast(c)] != i) d += 1;
    }
    return d;
}

// ---------------------------------------------------------------------------
// Dense-row reduction (amd.jl `_amd_reduce`)
// ---------------------------------------------------------------------------

const Reduction = struct {
    csc: Csc,
    /// 1-based map reduced -> original, len m+1, index 0 dummy.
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

    if (ndense == 0) {
        const mapnew = try scratch.alloc(i64, n + 1);
        mapnew[0] = 0;
        i = 1;
        while (i <= n) : (i += 1) mapnew[i] = @intCast(i);
        return .{ .csc = src.*, .mapnew = mapnew, .ndense = 0 };
    }

    const m = n - ndense;
    const mapnew = try scratch.alloc(i64, m + 1);
    mapnew[0] = 0;
    const mapold = try allocI(scratch, n + 1);
    var kk: i64 = 0;
    i = 1;
    while (i <= n) : (i += 1) {
        if (@as(f64, @floatFromInt(degcount[i])) <= dthresh) {
            kk += 1;
            mapnew[@intCast(kk)] = @intCast(i);
            mapold[i] = kk;
        }
    }

    // Count reduced entries per column, then prefix-sum and fill. The original
    // rows are ascending and `mapold` is monotone, so each reduced column stays
    // ascending (no sort needed, matching `_csc_from_coo` on unique entries).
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

    const rowval = try scratch.alloc(i64, nnzred + 1);
    rowval[0] = 0;
    const fill = try scratch.alloc(i64, m + 1);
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
        .csc = .{ .n = m, .colptr = colptr, .rowval = rowval, .nnz = nnzred },
        .mapnew = mapnew,
        .ndense = ndense,
    };
}

// ---------------------------------------------------------------------------
// Classic quotient-graph minimum degree (amd.jl `_amd_core`)
// ---------------------------------------------------------------------------

fn unlinkDegree(head: []i64, next: []i64, last: []i64, p: i64, deg: i64) void {
    const l = last[@intCast(p)];
    const nx = next[@intCast(p)];
    if (nx != 0) last[@intCast(nx)] = l;
    if (l != 0) {
        next[@intCast(l)] = nx;
    } else {
        head[@intCast(deg + 1)] = nx;
    }
}

fn insertDegree(head: []i64, next: []i64, last: []i64, q: i64, deg: i64) void {
    next[@intCast(q)] = head[@intCast(deg + 1)];
    if (head[@intCast(deg + 1)] != 0) last[@intCast(head[@intCast(deg + 1)])] = q;
    head[@intCast(deg + 1)] = q;
    last[@intCast(q)] = 0;
}

/// Merge q's variable list into p's (amd.jl `_merge_vars!`). `vtail` stores
/// the tail of each list so the append is O(1) (the previous tail walk made
/// repeated merges quadratic on star-like graphs).
fn mergeVars(vhead: []i64, vtail: []i64, vnext: []i64, p: i64, q: i64) void {
    if (vhead[@intCast(q)] == 0) return;
    if (vhead[@intCast(p)] == 0) {
        vhead[@intCast(p)] = vhead[@intCast(q)];
        vtail[@intCast(p)] = vtail[@intCast(q)];
    } else {
        vnext[@intCast(vtail[@intCast(p)])] = vhead[@intCast(q)];
        vtail[@intCast(p)] = vtail[@intCast(q)];
    }
    vhead[@intCast(q)] = 0;
    vtail[@intCast(q)] = 0;
}

fn amdCore(scratch: std.mem.Allocator, csc: *const Csc, aggressive: bool) ![]i64 {
    _ = aggressive; // classic core does not use it (matches Jabr)
    const n = csc.n;
    const colptr = csc.colptr;
    const rowval = csc.rowval;

    const elen = try allocI(scratch, n + 1);
    const len = try allocI(scratch, n + 1);
    const degree = try allocI(scratch, n + 1);
    const pe = try allocI(scratch, n + 1);
    const mark = try allocI(scratch, n + 1);
    const mark3 = try allocI(scratch, n + 1);
    const reach = try allocI(scratch, n + 1);

    const vhead = try scratch.alloc(i64, n + 1);
    const vtail = try scratch.alloc(i64, n + 1);
    const vnext = try allocI(scratch, n + 1);
    const nv = try scratch.alloc(i64, n + 1);
    var ii: usize = 0;
    while (ii <= n) : (ii += 1) {
        vhead[ii] = @intCast(ii);
        vtail[ii] = @intCast(ii);
        nv[ii] = if (ii == 0) 0 else 1;
    }

    const head = try allocI(scratch, n + 2);
    const next = try allocI(scratch, n + 1);
    const last = try allocI(scratch, n + 1);

    var iw = try Vec.init(scratch, 2 * (csc.nnz + n) + 1);
    iw.items[0] = 0;
    iw.len = 1; // dummy slot 0 -> 1-based positions

    var stack = try Vec.init(scratch, n + 1);

    const marked = try allocI(scratch, n + 1);

    // ---------------- initialization ----------------
    var i: usize = 1;
    while (i <= n) : (i += 1) {
        var d: i64 = 0;
        pe[i] = @intCast(iw.len); // next 1-based position
        var c: i64 = colptr[i];
        const end: i64 = colptr[i + 1];
        while (c < end) : (c += 1) {
            const j: usize = @intCast(rowval[@intCast(c)]);
            if (j != i and marked[j] != @as(i64, @intCast(i))) {
                marked[j] = @intCast(i);
                d += 1;
                try iw.append(rowval[@intCast(c)]);
            }
        }
        len[i] = d;
        degree[i] = d;
        next[i] = head[@intCast(d + 1)];
        if (head[@intCast(d + 1)] != 0) last[@intCast(head[@intCast(d + 1)])] = @intCast(i);
        head[@intCast(d + 1)] = @intCast(i);
        last[i] = 0;
    }

    const perm = try allocI(scratch, n + 1);
    var k: i64 = 0;
    var nel: i64 = 0;
    var mindeg: i64 = 0;
    var stamp: i64 = 0;
    var stamp3: i64 = 0;
    const ni: i64 = @intCast(n);

    // ---------------- main loop ----------------
    while (nel < ni) {
        // ---- select pivot p of minimum approximate degree ----
        var p: i64 = 0;
        var deg: i64 = mindeg;
        while (deg <= ni) : (deg += 1) {
            p = head[@intCast(deg + 1)];
            if (p != 0) break;
        }
        std.debug.assert(p != 0);
        mindeg = degree[@intCast(p)];
        unlinkDegree(head, next, last, p, mindeg);
        nel += nv[@intCast(p)];

        // ---- reach of p (worklist traversal with absorption) ----
        stamp += 1;
        var nreached: i64 = 0;
        stack.len = 0;
        const pme = pe[@intCast(p)];
        const plen: i64 = if (elen[@intCast(p)] > 0) elen[@intCast(p)] else len[@intCast(p)];
        var idx: i64 = pme;
        while (idx < pme + plen) : (idx += 1) {
            var e: i64 = iw.items[@intCast(idx)];
            while (elen[@intCast(e)] < 0) e = pe[@intCast(e)];
            if (e != 0 and e != p) try stack.append(e);
        }
        while (!stack.isEmpty()) {
            const e: i64 = stack.pop();
            if (elen[@intCast(e)] < 0) {
                continue;
            } else if (elen[@intCast(e)] > 0) {
                // element adjacent to p: absorb it and expand its members
                const epe = pe[@intCast(e)];
                const el = elen[@intCast(e)];
                elen[@intCast(e)] = -el;
                pe[@intCast(e)] = p;
                var idx2: i64 = epe;
                while (idx2 < epe + el) : (idx2 += 1) {
                    var j: i64 = iw.items[@intCast(idx2)];
                    while (elen[@intCast(j)] < 0) j = pe[@intCast(j)];
                    if (j != 0 and j != p) try stack.append(j);
                }
            } else if (e != p and mark[@intCast(e)] != stamp) {
                // live supernode
                mark[@intCast(e)] = stamp;
                nreached += 1;
                reach[@intCast(nreached)] = e;
            }
        }

        // ---- unlink reached nodes from their old buckets ----
        var ir: i64 = 1;
        while (ir <= nreached) : (ir += 1) {
            const q = reach[@intCast(ir)];
            unlinkDegree(head, next, last, q, degree[@intCast(q)]);
        }

        // ---- degree update, mass elimination ----
        var degme: i64 = 0;
        ir = 1;
        while (ir <= nreached) : (ir += 1) degme += nv[@intCast(reach[@intCast(ir)])];

        ir = 1;
        while (ir <= nreached) : (ir += 1) {
            const q = reach[@intCast(ir)];
            stamp3 += 1;
            var d: i64 = 0;
            stack.len = 0;
            const qme = pe[@intCast(q)];
            const qlen = len[@intCast(q)];
            var idxq: i64 = qme;
            while (idxq < qme + qlen) : (idxq += 1) {
                var r: i64 = iw.items[@intCast(idxq)];
                while (elen[@intCast(r)] < 0) r = pe[@intCast(r)];
                if (r != 0 and r != p) try stack.append(r);
            }
            while (!stack.isEmpty()) {
                const r: i64 = stack.pop();
                if (elen[@intCast(r)] > 0) {
                    var idx2: i64 = pe[@intCast(r)];
                    const rend: i64 = pe[@intCast(r)] + elen[@intCast(r)];
                    while (idx2 < rend) : (idx2 += 1) {
                        var j: i64 = iw.items[@intCast(idx2)];
                        while (elen[@intCast(j)] < 0) j = pe[@intCast(j)];
                        if (j != 0 and j != p) try stack.append(j);
                    }
                } else if (mark[@intCast(r)] != stamp and mark3[@intCast(r)] != stamp3) {
                    mark3[@intCast(r)] = stamp3;
                    d += 1;
                }
            }
            degree[@intCast(q)] = @min(degree[@intCast(q)], d);
            if (d == 0) {
                // mass elimination: absorb q into p
                const nvi = nv[@intCast(q)];
                nv[@intCast(p)] += nvi;
                mergeVars(vhead, vtail, vnext, p, q);
                degme -= nvi;
                nel += nvi;
                elen[@intCast(q)] = -1;
                pe[@intCast(q)] = p;
            }
        }

        // ---- restore: reinsert with the final degree ----
        const nleft: i64 = ni - nel;
        var newmindeg: i64 = ni;
        ir = 1;
        while (ir <= nreached) : (ir += 1) {
            const q = reach[@intCast(ir)];
            if (elen[@intCast(q)] != 0) continue;
            var dg: i64 = degree[@intCast(q)] + degme - nv[@intCast(q)];
            dg = @min(dg, nleft - nv[@intCast(q)]);
            degree[@intCast(q)] = dg;
            insertDegree(head, next, last, q, dg);
            newmindeg = @min(newmindeg, dg);
        }
        mindeg = @min(mindeg, newmindeg);

        // ---- emit p's variables (after mass elimination) ----
        var v: i64 = vhead[@intCast(p)];
        while (v != 0) {
            k += 1;
            perm[@intCast(k)] = v;
            v = vnext[@intCast(v)];
        }

        // ---- form the new element at p ----
        pe[@intCast(p)] = @intCast(iw.len);
        var ne: i64 = 0;
        ir = 1;
        while (ir <= nreached) : (ir += 1) {
            const q = reach[@intCast(ir)];
            if (elen[@intCast(q)] == 0) {
                try iw.append(q);
                ne += 1;
            }
        }
        if (ne == 0) {
            elen[@intCast(p)] = -1;
            pe[@intCast(p)] = 0;
        } else {
            elen[@intCast(p)] = ne;
        }
    }

    std.debug.assert(k == ni);
    return perm;
}

// ---------------------------------------------------------------------------
// Public entry point (amd.jl `amd`, classic variant)
// ---------------------------------------------------------------------------

/// Compute the classic AMD permutation of the symmetric matrix `mat`.
/// Returns a 1-based `p[new] = old` (the permutation Jabr returns from
/// `amd(A; variant = :classic)`).
pub fn amd(allocator: std.mem.Allocator, mat: *const matrices.Mat) !Perm {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const scratch = arena_state.allocator();

    const n = try toUsize(mat.n);
    const src = try Csc.fromMat(scratch, mat);

    // Dense-row threshold (amd.jl: alpha = 10.0).
    const alpha = dense_alpha;
    const nf: f64 = @floatFromInt(n);
    const dthresh: f64 = if (alpha < 0)
        @floatFromInt(n - 2)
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

    // `degred` is consumed only by the faithful variant; recompute it exactly
    // as `amd()` does when dense rows were removed, for parity.
    if (red.ndense > 0) {
        const degred = try allocI(scratch, red.csc.n + 1);
        var c: usize = 1;
        while (c <= red.csc.n) : (c += 1) degred[c] = countoff(&red.csc, @intCast(c));
        std.mem.doNotOptimizeAway(degred.ptr);
    }

    const preduced = try amdCore(scratch, &red.csc, aggressive_default);
    const m = red.csc.n;

    const p = try allocator.alloc(types.Index, n + 1);
    errdefer allocator.free(p);
    p[0] = 0;
    i = 1;
    while (i <= m) : (i += 1) p[i] = @intCast(red.mapnew[@intCast(preduced[i])]);

    // Dense rows last, stable descending degree (Julia `sortperm(rev=true)`).
    const dorder = try scratch.alloc(i64, n);
    for (0..n) |idx| dorder[idx] = @intCast(idx + 1);
    std.mem.sort(i64, dorder, degcount, degDescLess);
    var pos: usize = m + 1;
    for (dorder) |v| {
        const idx: usize = @intCast(v);
        if (@as(f64, @floatFromInt(degcount[idx])) > dthresh) {
            p[pos] = @intCast(v);
            pos += 1;
        }
    }
    std.debug.assert(pos == n + 1);

    return .{ .n = mat.n, .p = p };
}

fn degDescLess(degcount: []const i64, a: i64, b: i64) bool {
    const da = degcount[@intCast(a)];
    const db = degcount[@intCast(b)];
    if (da != db) return da > db;
    return a < b;
}

// ---------------------------------------------------------------------------
// Symmetric permutation (sparse.jl `_permute_sym`)
// ---------------------------------------------------------------------------

/// Whether the 1-based permutation `p` is the identity `p[j] == j`.
pub fn isIdentityPerm(p: []const types.Index, n: usize) bool {
    if (p.len != n + 1) return false;
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        if (p[j] != @as(types.Index, @intCast(j))) return false;
    }
    return true;
}

/// Borrow `src` when `p` is the identity (matching Julia `_permute_sym`'s
/// alias fast path); otherwise materialize `src[p, p]` into `owned`.
/// `owned` must start `null` and be deinitialized by the caller when set.
pub fn permutedSymView(
    allocator: std.mem.Allocator,
    src: *const matrices.Mat,
    p: []const types.Index,
    owned: *?matrices.Mat,
) !*const matrices.Mat {
    const n = try toUsize(src.n);
    if (isIdentityPerm(p, n)) return src;
    owned.* = try permuteSym(allocator, src, p);
    return if (owned.*) |*m| m else unreachable;
}

/// Return `Ap = A[p, p]` (kept full symmetric, rows ascending per column,
/// 1-based internal indices). Equivalent to Jabr's `_permute_sym`, including
/// the per-column adaptive sort.
pub fn permuteSym(
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    p: []const types.Index,
) !matrices.Mat {
    const I = types.Index;
    const n = try toUsize(mat.n);
    if (p.len != n + 1) return error.BadPermutation;

    const nnz = try toUsize(mat.nnz);
    const ip = try allocator.alloc(I, n + 1);
    defer allocator.free(ip);
    @memset(ip, 0);
    const nidx: I = std.math.cast(I, n) orelse return error.BadPermutation;
    var ident = true;
    var jj: usize = 1;
    while (jj <= n) : (jj += 1) {
        const old = p[jj];
        if (old < 1 or old > nidx or ip[@intCast(old)] != 0) return error.BadPermutation;
        if (old != @as(I, @intCast(jj))) ident = false;
        ip[@intCast(old)] = @intCast(jj);
    }

    const colptr = try allocator.alloc(I, n + 1);
    errdefer allocator.free(colptr);
    const rowval = try allocator.alloc(I, nnz);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(types.Real, nnz);
    errdefer allocator.free(nzval);

    colptr[0] = 1;
    var pos: usize = 1;
    jj = 1;
    while (jj <= n) : (jj += 1) {
        const c: usize = @intCast(p[jj]);
        const start: usize = @intCast(mat.colptr[c - 1]);
        const end: usize = @intCast(mat.colptr[c]);
        var k: usize = start;
        while (k < end) : (k += 1) {
            rowval[pos - 1] = ip[@intCast(mat.rowval[k - 1])];
            nzval[pos - 1] = mat.nzval[k - 1];
            pos += 1;
        }
        colptr[jj] = @intCast(pos);
    }

    // Identity permutation: columns are already in original sorted order
    // (Julia `_permute_sym` aliases the input here), so skip the sort passes.
    if (ident) {
        return .{
            .dim = mat.dim,
            .N = mat.N,
            .n = mat.n,
            .nnz = mat.nnz,
            .colptr = colptr,
            .rowval = rowval,
            .nzval = nzval,
        };
    }

    // Permuted rows are no longer sorted; sort each column by row with the
    // adaptive sorter of Julia `_sort_column!` (insertion for short/nearly
    // ordered columns, counting sort for compact row spans, comparison sort
    // otherwise).
    var max_len: usize = 0;
    var cc: usize = 0;
    while (cc < n) : (cc += 1) {
        const len: usize = @intCast(colptr[cc + 1] - colptr[cc]);
        if (len > max_len) max_len = len;
    }
    const RowPair = struct { r: I, v: types.Real };
    const less = struct {
        fn f(_: void, a: RowPair, b: RowPair) bool {
            return a.r < b.r;
        }
    }.f;
    const scratch: ?[]RowPair = if (max_len > 64) try allocator.alloc(RowPair, max_len) else null;
    defer if (scratch) |buf| allocator.free(buf);
    const counts: ?[]usize = if (max_len > 64) try allocator.alloc(usize, n + 1) else null;
    defer if (counts) |buf| allocator.free(buf);
    var c0: usize = 0;
    while (c0 < n) : (c0 += 1) {
        const start: usize = @intCast(colptr[c0] - 1);
        const end: usize = @intCast(colptr[c0 + 1] - 1);
        const len = end - start;
        if (len <= 1) continue;
        if (len <= 64) {
            var i: usize = 1;
            while (i < len) : (i += 1) {
                const kr = rowval[start + i];
                const kv = nzval[start + i];
                var j = i;
                while (j > 0 and rowval[start + j - 1] > kr) : (j -= 1) {
                    rowval[start + j] = rowval[start + j - 1];
                    nzval[start + j] = nzval[start + j - 1];
                }
                rowval[start + j] = kr;
                nzval[start + j] = kv;
            }
            continue;
        }
        const budget: usize = 2 * (len - 1);
        var shifts: usize = 0;
        var bailed = false;
        var i: usize = 1;
        while (i < len) : (i += 1) {
            const kr = rowval[start + i];
            const kv = nzval[start + i];
            var j = i;
            while (j > 0 and rowval[start + j - 1] > kr) : (j -= 1) {
                rowval[start + j] = rowval[start + j - 1];
                nzval[start + j] = nzval[start + j - 1];
                shifts += 1;
            }
            rowval[start + j] = kr;
            nzval[start + j] = kv;
            if (shifts > budget) {
                bailed = true;
                break;
            }
        }
        if (!bailed) continue;
        var lo: usize = @intCast(rowval[start]);
        var hi = lo;
        for (1..len) |t| {
            const r: usize = @intCast(rowval[start + t]);
            if (r < lo) lo = r;
            if (r > hi) hi = r;
        }
        const span = hi - lo + 1;
        if (span <= 4 * len and counts != null) {
            const cnt = counts.?;
            @memset(cnt[0..span], 0);
            for (0..len) |t| cnt[@as(usize, @intCast(rowval[start + t])) - lo] += 1;
            var acc: usize = 0;
            for (0..span) |t| {
                const c = cnt[t];
                cnt[t] = acc;
                acc += c;
            }
            const buf = scratch.?;
            for (0..len) |t| {
                const r = rowval[start + t];
                const dst = cnt[@as(usize, @intCast(r)) - lo];
                buf[dst] = .{ .r = r, .v = nzval[start + t] };
                cnt[@as(usize, @intCast(r)) - lo] = dst + 1;
            }
            for (0..len) |t| {
                rowval[start + t] = buf[t].r;
                nzval[start + t] = buf[t].v;
            }
        } else {
            const buf = scratch.?;
            for (0..len) |t| buf[t] = .{ .r = rowval[start + t], .v = nzval[start + t] };
            std.mem.sort(RowPair, buf[0..len], {}, less);
            for (0..len) |t| {
                rowval[start + t] = buf[t].r;
                nzval[start + t] = buf[t].v;
            }
        }
    }

    return .{
        .dim = mat.dim,
        .N = mat.N,
        .n = mat.n,
        .nnz = mat.nnz,
        .colptr = colptr,
        .rowval = rowval,
        .nzval = nzval,
    };
}

// ---------------------------------------------------------------------------
// Permutation I/O
// ---------------------------------------------------------------------------

/// Write `perm` (0-based, n index words) to
/// `dir/case/perm_<tag>.<isuf>` with `<isuf> = types.fileSuffix(types.Index)`
/// (`u64` for the default `i64`, `i32` otherwise).
pub fn dumpPerm(
    perm: *const Perm,
    io: std.Io,
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    case: []const u8,
    tag: []const u8,
) !void {
    const I = types.Index;
    const isuf = types.fileSuffix(I);
    const n = try toUsize(perm.n);
    var pathbuf: [512]u8 = undefined;
    try dir.createDirPath(io, case);
    const tmp = try allocator.alloc(I, n);
    defer allocator.free(tmp);
    var j: usize = 1;
    while (j <= n) : (j += 1) tmp[j - 1] = perm.p[j] - 1;
    try io_helpers.writeInts(I, io, dir, try std.fmt.bufPrint(&pathbuf, "{s}/perm_{s}.{s}", .{ case, tag, isuf }), tmp);
}

/// Read a 0-based index-word permutation of length n from `path` (the word
/// width is the configured `types.Index`), validate it, and return the 1-based
/// form.
pub fn loadPerm(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    n: u64,
) !Perm {
    const I = types.Index;
    const nu = try toUsize(n);
    const raw = try io_helpers.readIntsAlloc(I, io, allocator, std.Io.Dir.cwd(), path, nu);
    defer allocator.free(raw);

    const p = try allocator.alloc(I, nu + 1);
    errdefer allocator.free(p);
    p[0] = 0;
    const seen = try allocator.alloc(u8, nu);
    defer allocator.free(seen);
    @memset(seen, 0);

    const nidx: I = std.math.cast(I, n) orelse return error.BadPermutation;
    for (raw) |v| {
        if (v < 0 or v >= nidx) return error.BadPermutation;
        if (seen[@intCast(v)] != 0) return error.BadPermutation;
        seen[@intCast(v)] = 1;
    }
    for (raw, 0..) |v, idx| p[idx + 1] = v + 1;
    return .{ .n = n, .p = p };
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

fn cscValue(mat: *const matrices.Mat, r0: usize, c0: usize) types.Real {
    const row: types.Index = @intCast(r0 + 1);
    var p: usize = @intCast(mat.colptr[c0] - 1);
    const end: usize = @intCast(mat.colptr[c0 + 1] - 1);
    while (p < end) : (p += 1) {
        if (mat.rowval[p] == row) return mat.nzval[p];
    }
    return 0;
}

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

fn buildDenseRow(allocator: std.mem.Allocator, n: usize) !matrices.Mat {
    // Nodes 1..n-1 form a path; node n is connected to all of them (degree
    // n-1 > dthresh for n = 150), so `_amd_reduce` removes it.
    var nnz: usize = 0;
    var i: usize = 1;
    while (i <= n - 1) : (i += 1) {
        nnz += 1; // diagonal
        if (i >= 2) nnz += 1; // i-1
        if (i <= n - 2) nnz += 1; // i+1
        nnz += 1; // connection to n
    }
    nnz += n; // column n: rows 1..n

    const I = types.Index;
    const colptr = try allocator.alloc(I, n + 1);
    errdefer allocator.free(colptr);
    const rowval = try allocator.alloc(I, nnz);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(types.Real, nnz);
    errdefer allocator.free(nzval);

    var pos: usize = 0;
    colptr[0] = 1;
    i = 1;
    while (i <= n) : (i += 1) {
        colptr[i - 1] = @intCast(pos + 1);
        if (i < n) {
            if (i >= 2) {
                rowval[pos] = @intCast(i - 1);
                nzval[pos] = -1;
                pos += 1;
            }
            rowval[pos] = @intCast(i);
            nzval[pos] = 4.0;
            pos += 1;
            if (i <= n - 2) {
                rowval[pos] = @intCast(i + 1);
                nzval[pos] = -1;
                pos += 1;
            }
            rowval[pos] = @intCast(n);
            nzval[pos] = -1;
            pos += 1;
        } else {
            var r: usize = 1;
            while (r <= n) : (r += 1) {
                rowval[pos] = @intCast(r);
                nzval[pos] = if (r == n) @floatFromInt(n + 1) else -1;
                pos += 1;
            }
        }
    }
    colptr[n] = @intCast(pos + 1);
    std.debug.assert(pos == nnz);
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

test "amd: tridiagonal n=4 hand-check matches Jabr classic" {
    const allocator = testing.allocator;
    var m = try buildTridiag4(allocator);
    defer m.deinit(allocator);

    var perm = try amd(allocator, &m);
    defer perm.deinit(allocator);

    // Jabr: Direct.amd(T; variant = :classic) == [4, 3, 2, 1].
    try testing.expectEqualSlices(types.Index, &[_]types.Index{ 0, 4, 3, 2, 1 }, perm.p);
    try expectValidPerm(4, perm.p);
}

test "amd: permutation of a grid is valid and reduces symbolic fill" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 3);
    defer m.deinit(allocator);

    var perm = try amd(allocator, &m);
    defer perm.deinit(allocator);
    try expectValidPerm(9, perm.p);

    var ap = try permuteSym(allocator, &m, perm.p);
    defer ap.deinit(allocator);

    var sym0 = try symbolic.symbolic(allocator, &m);
    defer sym0.deinit(allocator);
    var sym1 = try symbolic.symbolic(allocator, &ap);
    defer sym1.deinit(allocator);
    try testing.expect(sym1.nnzSym() < sym0.nnzSym());
}

test "amd: permuteSym matches A[p,p] exactly" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 2); // n = 4
    defer m.deinit(allocator);

    const p = [_]types.Index{ 0, 2, 4, 1, 3 };
    var ap = try permuteSym(allocator, &m, &p);
    defer ap.deinit(allocator);

    try testing.expectEqual(m.n, ap.n);
    try testing.expectEqual(m.nnz, ap.nnz);
    const n: usize = @intCast(m.n);
    for (0..n) |r| {
        for (0..n) |c| {
            try testing.expectEqual(
                cscValue(&m, @intCast(p[r + 1] - 1), @intCast(p[c + 1] - 1)),
                cscValue(&ap, r, c),
            );
        }
    }

    const bad = [_]types.Index{ 0, 1, 1, 3, 4 };
    try testing.expectError(error.BadPermutation, permuteSym(allocator, &m, &bad));
}

test "amd: countoff and dense-row reduction put the dense row last" {
    const allocator = testing.allocator;

    var m2 = try matrices.buildLap2d(allocator, 2);
    defer m2.deinit(allocator);
    var csc = try Csc.fromMat(allocator, &m2);
    defer csc.deinit(allocator);
    try testing.expectEqual(@as(i64, 2), countoff(&csc, 1));
    try testing.expectEqual(@as(i64, 2), countoff(&csc, 4));

    // n = 150: dthresh = max(16, min(150, 10*sqrt(150))) ~ 122.5, and the
    // hub has degree 149, so it is removed by `_amd_reduce` and placed last.
    var m = try buildDenseRow(allocator, 150);
    defer m.deinit(allocator);
    var perm = try amd(allocator, &m);
    defer perm.deinit(allocator);
    try expectValidPerm(150, perm.p);
    try testing.expectEqual(@as(types.Index, 150), perm.p[150]);
}
