//! Symbolic sparse Cholesky analysis: elimination tree, postordering, and the
//! left-looking symbolic factorization.
//!
//! Ported from the user's own Jabr sources (same algorithm, same result):
//!   * `Direct/symbolic/elimination_tree.jl` — `etree`, `etree_children`,
//!     `postorder` (Liu, 1990).
//!   * `Direct/symbolic/fill.jl` — the left-looking `symbolic` procedure
//!     (Davis Ch. 4; George & Liu).
//!
//! Supernode detection is deliberately kept in the same file: the simplicial
//! numeric backend only needs `parent`, `post`, `colcount`, `Lp`, and `Li`.
//!
//! # Type parameterization
//!
//! All public arrays use the configured `types.Index` width; `SymbolicT(I)` and
//! the `symbolicWith(R, I, ...)` entry point allow instantiating any index
//! width for type-level tests. `Idx` stays the configured alias so dependent
//! modules can keep naming it.
//!
//! Conventions:
//!   * All in-memory arrays are 1-based like the matrix type in
//!     `src/matrices.zig` (index 0 is a dummy slot). `parent[j] == 0` means j
//!     is an elimination-tree root.
//!   * Dumps are 0-based: `post`/`Lp`/`Li` values are shifted down by one and
//!     `parent` uses `n` as the root sentinel (`0..n-1` are node ids). The file
//!     suffix encodes the index width (`types.fileSuffix`): `.u64` for the
//!     default `i64`, `.i32` for `i32`.
//!
//! Allocation policy: scratch (`ancestor`, `marked`, stacks, child lists) is
//! arena-allocated once per call; the `Li` buffer is pre-sized to
//! `max(n, nnz(A))` and grows geometrically only when the fill needs it, so
//! the per-column loop performs no allocations in the common case (mirrors
//! Julia's `sizehint!`).

const std = @import("std");
const matrices = @import("matrices.zig");
const io_helpers = @import("io.zig");
const types = @import("types.zig");

/// Configured index width (kept as a public name for dependents).
pub const Idx = types.Index;

/// Generic symbolic factor: all arrays are 1-based `I` (index 0 unused).
pub fn SymbolicT(comptime I: type) type {
    return struct {
        /// Matrix order.
        n: u64,
        /// 1-based elimination-tree parent, len n+1, index 0 unused; 0 = root.
        parent: []I,
        /// 1-based postordering, len n+1, index 0 unused.
        post: []I,
        /// 1-based column counts of L, len n+1, index 0 unused.
        colcount: []I,
        /// 1-based CSC column pointers of L, len n+2, index 0 unused; Lp[1] = 1.
        Lp: []I,
        /// 1-based row indices of L, len nnz_sym+1, index 0 unused.
        Li: []I,
        /// Number of maximal contiguous runs of `Li` summed over all columns,
        /// counted during construction (0 when unknown, e.g. hand-built
        /// symbolics). `nnzSym() / nruns` is the average run length used by the
        /// simplicial backend's adaptive scalar-vs-run4 kernel choice.
        nruns: u64 = 0,

        const Self = @This();

        /// Number of nonzeros in L (including the diagonal).
        pub fn nnzSym(self: *const Self) u64 {
            return @intCast(self.Lp[@as(usize, @intCast(self.n + 1))] - 1);
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            allocator.free(self.parent);
            allocator.free(self.post);
            allocator.free(self.colcount);
            allocator.free(self.Lp);
            allocator.free(self.Li);
            self.* = undefined;
        }
    };
}

/// Symbolic factor built with the configured `types.Index`.
pub const Symbolic = SymbolicT(types.Index);

fn toUsize(v: u64) !usize {
    return std.math.cast(usize, v) orelse error.SizeOverflow;
}

// ---------------------------------------------------------------------------
// Elimination tree (port of etree/elimination_tree.jl)
// ---------------------------------------------------------------------------

/// `parent[j]` is the row index of the first off-diagonal nonzero in column j
/// of the Cholesky factor (0 = root). Only `i < k` (lower-triangle) entries of
/// `mat` are read; `mat` must be symmetric.
fn etree(comptime R: type, comptime I: type, allocator: std.mem.Allocator, mat: *const matrices.MatT(R, I)) ![]I {
    const n = try toUsize(mat.n);

    const parent = try allocator.alloc(I, n + 1);
    errdefer allocator.free(parent);
    @memset(parent, 0);

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const ancestor = try arena_state.allocator().alloc(I, n + 1);
    @memset(ancestor, 0);

    var k: usize = 1;
    while (k <= n) : (k += 1) {
        // `mat.colptr` is 0-based indexed with 1-based values, so 1-based
        // column k spans positions [colptr[k-1], colptr[k]).
        var p: usize = @intCast(mat.colptr[k - 1] - 1);
        const end: usize = @intCast(mat.colptr[k] - 1);
        while (p < end) : (p += 1) {
            const i: usize = @intCast(mat.rowval[p]);
            if (i >= k) continue;
            var inext: usize = i;
            while (ancestor[inext] != 0) {
                const inext2: usize = @intCast(ancestor[inext]);
                ancestor[inext] = @intCast(k);
                inext = inext2;
            }
            if (inext != k) {
                parent[inext] = @intCast(k);
                ancestor[inext] = @intCast(k);
            }
        }
    }
    return parent;
}

// ---------------------------------------------------------------------------
// Children lists / postorder (port of etree_children/postorder)
// ---------------------------------------------------------------------------

/// A postordering of the elimination tree: children before parents.
fn postorder(comptime I: type, allocator: std.mem.Allocator, parent: []const I, n: usize) ![]I {
    // Linked child lists (head[node] / nextsib[child]), built in reverse
    // column order, matching Julia `postorder` (no CSR allocation).
    const head = try allocator.alloc(I, n + 1);
    defer allocator.free(head);
    @memset(head, 0);
    const nextsib = try allocator.alloc(I, n + 1);
    defer allocator.free(nextsib);
    @memset(nextsib, 0);
    var c: usize = n;
    while (c > 0) : (c -= 1) {
        const p = parent[c];
        if (p == 0) continue;
        nextsib[c] = head[@intCast(p)];
        head[@intCast(p)] = @intCast(c);
    }

    const post = try allocator.alloc(I, n + 1);
    errdefer allocator.free(post);
    @memset(post, 0);
    const stack = try allocator.alloc(I, n + 1);
    defer allocator.free(stack);
    var sp: usize = 0;
    var r: usize = n;
    while (r > 0) : (r -= 1) {
        if (parent[r] == 0) {
            stack[sp] = @intCast(r);
            sp += 1;
        }
    }
    var k: usize = 1;
    while (sp > 0) {
        const node: usize = @intCast(stack[sp - 1]);
        const ch = head[node];
        if (ch != 0) {
            head[node] = nextsib[@intCast(ch)];
            stack[sp] = ch;
            sp += 1;
        } else {
            sp -= 1;
            post[k] = @intCast(node);
            k += 1;
        }
    }
    std.debug.assert(k == n + 1);
    return post;
}

// ---------------------------------------------------------------------------
// Left-looking symbolic factorization (port of fill.jl `symbolic`)
// ---------------------------------------------------------------------------

/// Growable 1-based `Li` buffer: index 0 is a dummy slot so positions match
/// Julia's `append!`/`Lp` indexing directly.
fn LiBufT(comptime I: type) type {
    return struct {
        allocator: std.mem.Allocator,
        items: []I,
        len: usize = 1,

        const Self = @This();

        fn deinit(self: *Self) void {
            self.allocator.free(self.items);
        }

        fn append(self: *Self, v: I) !void {
            if (self.len == self.items.len) {
                self.items = try self.allocator.realloc(self.items, 2 * self.items.len + 64);
            }
            self.items[self.len] = v;
            self.len += 1;
        }

        fn finalize(self: *Self) ![]I {
            if (self.len != self.items.len) {
                self.items = try self.allocator.realloc(self.items, self.len);
            }
            return self.items;
        }
    };
}

/// Configured-index symbolic phase for the symmetric matrix `mat`.
/// Exact symbolic fill count (`nnz(L)` of `chol(mat)`) without materializing
/// the factor or supernodes: the elimination-tree reach count of
/// `Direct/symbolic/fill.jl::_sym_fill_count_parent` (Davis §4.6). Accepts
/// matrices whose columns contain duplicate rows (the stamp deduplicates).
pub fn fillCount(allocator: std.mem.Allocator, mat: *const matrices.Mat) !usize {
    const n = try toUsize(mat.n);
    if (n == 0) return 0;
    const I = types.Index;
    const parent = try etree(types.Real, I, allocator, mat);
    defer allocator.free(parent);
    // Pad the mark array so it does not land at the same 4 KiB page offset as
    // `parent` (both allocations can be page-aligned by the allocator);
    // otherwise mark[j] and parent[j] collide in the same L1 cache set for
    // every random reach step and roughly triple the traversal cost.
    const mark_raw = try allocator.alloc(I, n + 1 + 8);
    defer allocator.free(mark_raw);
    const mark = mark_raw[8..];
    @memset(mark, 0);
    var total: usize = n;
    @setRuntimeSafety(false);
    const cp = mat.colptr.ptr;
    const rv = mat.rowval.ptr;
    const par = parent.ptr;
    const mk = mark.ptr;
    var k: usize = 1;
    while (k <= n) : (k += 1) {
        const kk: I = @intCast(k);
        var p: usize = @intCast(cp[k - 1] - 1);
        const end: usize = @intCast(cp[k] - 1);
        while (p < end) : (p += 1) {
            var j: usize = @intCast(rv[p]);
            if (j >= k) continue;
            while (j != 0 and j < k and mk[j] != kk) {
                mk[j] = kk;
                total += 1;
                j = @intCast(par[j]);
            }
        }
    }
    return total;
}

pub fn symbolic(allocator: std.mem.Allocator, mat: *const matrices.Mat) !Symbolic {
    return symbolicWith(types.Real, types.Index, allocator, mat);
}

/// Symbolic phase for the symmetric matrix `mat` (natural ordering): returns
/// the elimination tree, postordering, column counts, and the CSC structure
/// `(Lp, Li)` of the Cholesky factor. No supernodes are computed.
pub fn symbolicWith(
    comptime R: type,
    comptime I: type,
    allocator: std.mem.Allocator,
    mat: *const matrices.MatT(R, I),
) !SymbolicT(I) {
    const n = try toUsize(mat.n);
    if (mat.colptr.len != n + 1) return error.BadMatrix;
    if (mat.rowval.len != mat.nzval.len) return error.BadMatrix;

    const parent = try etree(R, I, allocator, mat);
    errdefer allocator.free(parent);
    const post = try postorder(I, allocator, parent, n);
    errdefer allocator.free(post);

    const colcount = try allocator.alloc(I, n + 1);
    errdefer allocator.free(colcount);
    @memset(colcount, 0);

    const Lp = try allocator.alloc(I, n + 2);
    errdefer allocator.free(Lp);
    @memset(Lp, 0);
    Lp[1] = 1;

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const scratch = arena_state.allocator();

    const marked = try scratch.alloc(I, n + 1);
    @memset(marked, 0);
    const stack = try scratch.alloc(I, n);
    const nwords = (n + 63) >> 6;
    const bits = try scratch.alloc(u64, @max(nwords, 1));
    const head = try scratch.alloc(I, n + 1);
    const nextsib = try scratch.alloc(I, n + 1);
    @memset(head, 0);
    @memset(nextsib, 0);
    var cc: usize = n;
    while (cc > 0) : (cc -= 1) {
        const p = parent[cc];
        if (p != 0) {
            nextsib[cc] = head[@intCast(p)];
            head[@intCast(p)] = @intCast(cc);
        }
    }

    const tri0: usize = @intCast((@as(u128, n) * @as(u128, n + 1)) / 2);
    const nnz_m = try toUsize(mat.nnz);
    const lcap0 = @max(n, @min(2 * nnz_m, tri0));
    const li_cap = lcap0 + 1;
    var li = LiBufT(I){ .allocator = allocator, .items = try allocator.alloc(I, li_cap) };
    errdefer li.deinit();
    li.items[0] = 0;
    const tri: usize = @intCast((@as(u128, n) * @as(u128, n + 1)) / 2);

    // Maximal contiguous-run count across all symbolic columns (see
    // `SymbolicT.nruns`); counted for free in the append loop below.
    var nruns: u64 = 0;
    var k: usize = 1;
    while (k <= n) : (k += 1) {
        const kk: I = @intCast(k);

        // Fast path for nodes with at most one etree child: the symbolic
        // column is `[k]` plus the sorted union of A's rows > k and (for one
        // child) that child's symbolic rows > k. Both inputs are already
        // sorted, so a single merge writes the sorted, deduplicated column
        // directly and avoids the mark/stack scatter and insertion/bitset
        // sort. This is the common case on elimination chains (nested
        // dissection leaves/separators and natural orderings). Unsorted or
        // duplicate-containing input columns keep the general path below.
        {
            const first_child = head[k];
            const single_child = first_child != 0 and nextsib[@intCast(first_child)] == 0;
            if (first_child == 0 or single_child) {
                const p0: usize = @intCast(mat.colptr[k - 1] - 1);
                const e0: usize = @intCast(mat.colptr[k] - 1);
                var na: usize = 0;
                var first_a: usize = e0;
                var sorted_a = true;
                var prev_all: I = 0;
                var pa = p0;
                while (pa < e0) : (pa += 1) {
                    const r = mat.rowval[pa];
                    if (r <= prev_all) {
                        sorted_a = false;
                        break;
                    }
                    prev_all = r;
                    if (r > kk) {
                        if (na == 0) first_a = pa;
                        na += 1;
                    }
                }
                if (sorted_a) {
                    const c_start: usize = if (single_child) blk: {
                        const c: usize = @intCast(first_child);
                        var lo: usize = @intCast(Lp[c]);
                        var hi: usize = @intCast(Lp[c + 1]);
                        while (lo < hi) {
                            const mid = lo + (hi - lo) / 2;
                            if (li.items[mid] <= kk) lo = mid + 1 else hi = mid;
                        }
                        break :blk lo;
                    } else 0;
                    const c_end: usize = if (single_child)
                        @intCast(Lp[@as(usize, @intCast(first_child)) + 1])
                    else
                        0;
                    const nc = c_end - c_start;
                    const old_len = li.len;
                    const upper = old_len + 1 + na + nc;
                    if (upper > li.items.len) {
                        const nf: f64 = @as(f64, @floatFromInt(n)) / @as(f64, @floatFromInt(k));
                        const est_f = @ceil(1.5 * @as(f64, @floatFromInt(upper)) * nf);
                        const est: usize = if (est_f >= @as(f64, @floatFromInt(tri))) tri else @intFromFloat(est_f);
                        var newcap = @min(tri, @max(@max(2 * li.items.len, upper), @min(est, 8 * li.items.len)));
                        if (newcap < upper) newcap = upper;
                        li.items = try li.allocator.realloc(li.items, newcap);
                    }
                    var dst = old_len;
                    li.items[dst] = kk;
                    dst += 1;
                    nruns += 1;
                    var prev: I = kk;
                    var ap = first_a;
                    var cp = c_start;
                    while (ap < e0 or cp < c_end) {
                        var rv: I = undefined;
                        if (cp >= c_end) {
                            rv = mat.rowval[ap];
                            ap += 1;
                        } else if (ap >= e0) {
                            rv = li.items[cp];
                            cp += 1;
                        } else {
                            const av = mat.rowval[ap];
                            const cv = li.items[cp];
                            if (av < cv) {
                                rv = av;
                                ap += 1;
                            } else if (cv < av) {
                                rv = cv;
                                cp += 1;
                            } else {
                                rv = av;
                                ap += 1;
                                cp += 1;
                            }
                        }
                        if (rv != prev) {
                            if (rv != prev + 1) nruns += 1;
                            li.items[dst] = rv;
                            dst += 1;
                            prev = rv;
                        }
                    }
                    const sp_fast = dst - old_len;
                    Lp[k + 1] = Lp[k] + @as(I, @intCast(sp_fast));
                    li.len = dst;
                    continue;
                }
            }
        }

        var sp: usize = 0;
        marked[k] = kk;
        stack[sp] = kk;
        sp += 1;

        // Rows i > k of column k of A (1-based k -> colptr[k-1..k]).
        var p: usize = @intCast(mat.colptr[k - 1] - 1);
        const end: usize = @intCast(mat.colptr[k] - 1);
        while (p < end) : (p += 1) {
            const i: usize = @intCast(mat.rowval[p]);
            if (i > k and marked[i] != kk) {
                marked[i] = kk;
                stack[sp] = @intCast(i);
                sp += 1;
            }
        }

        // Rows i > k of each etree child's symbolic column.
        var cptr = head[k];
        while (cptr != 0) : (cptr = nextsib[@intCast(cptr)]) {
            const c: usize = @intCast(cptr);
            var r: usize = @intCast(Lp[c]);
            const rend: usize = @intCast(Lp[c + 1]);
            while (r < rend) : (r += 1) {
                const i: usize = @intCast(li.items[r]);
                if (i > k and marked[i] != kk) {
                    marked[i] = kk;
                    stack[sp] = @intCast(i);
                    sp += 1;
                }
            }
        }

        const old_len = li.len;
        const need = old_len + sp;
        if (need > li.items.len) {
            const nf: f64 = @as(f64, @floatFromInt(n)) / @as(f64, @floatFromInt(k));
            const est_f = @ceil(1.5 * @as(f64, @floatFromInt(need)) * nf);
            const est: usize = if (est_f >= @as(f64, @floatFromInt(tri))) tri else @intFromFloat(est_f);
            var newcap = @min(tri, @max(@max(2 * li.items.len, need), @min(est, 8 * li.items.len)));
            if (newcap < need) newcap = need;
            li.items = try li.allocator.realloc(li.items, newcap);
        }
        Lp[k + 1] = Lp[k] + @as(I, @intCast(sp));
        if (sp <= 16) {
            // Small columns: insertion sort (matches Julia `sort!(stack)`).
            var a: usize = 1;
            while (a < sp) : (a += 1) {
                const key = stack[a];
                var b = a;
                while (b > 0 and stack[b - 1] > key) : (b -= 1) stack[b] = stack[b - 1];
                stack[b] = key;
            }
            var s: usize = 0;
            while (s < sp) : (s += 1) {
                if (s == 0 or stack[s] != stack[s - 1] + 1) nruns += 1;
                li.items[old_len + s] = stack[s];
            }
        } else {
            // Large columns: O(n/64 + m) bitset scatter (Julia symbolic).
            @memset(bits, 0);
            for (stack[0..sp]) |v| {
                const idx: usize = @intCast(v - 1);
                bits[idx >> 6] |= @as(u64, 1) << @intCast(idx & 63);
            }
            var out: usize = 0;
            var prev: I = 0;
            var w: usize = 0;
            while (w < nwords) : (w += 1) {
                var word = bits[w];
                while (word != 0) {
                    const tz: u7 = @intCast(@ctz(word));
                    const r: usize = (w << 6) + @as(usize, tz) + 1;
                    if (r <= n) {
                        const rv: I = @intCast(r);
                        if (out == 0 or rv != prev + 1) nruns += 1;
                        li.items[old_len + out] = rv;
                        out += 1;
                        prev = rv;
                    }
                    word &= word - 1;
                }
            }
        }
        li.len = need;
    }

    std.debug.assert(li.len - 1 == @as(usize, @intCast(Lp[n + 1] - 1)));
    var j: usize = 1;
    while (j <= n) : (j += 1) colcount[j] = Lp[j + 1] - Lp[j];

    const Li = try li.finalize();

    return .{
        .n = mat.n,
        .parent = parent,
        .post = post,
        .colcount = colcount,
        .Lp = Lp,
        .Li = Li,
        .nruns = nruns,
    };
}

// ---------------------------------------------------------------------------
// Supernode detection (port of the tail of Direct/symbolic/fill.jl)
// ---------------------------------------------------------------------------

/// Supernode-detection parameters (mirror `Direct.symbolic`'s keywords).
pub const SupernodeParams = struct {
    /// Amalgamate adjacent fundamental supernodes to at least this width.
    supernode_min: u64 = 16,
    /// Relaxed detection: etree chains only (`parent[k] == k+1`), guarded by
    /// `relax_fill` instead of the equal-column-count condition.
    relax: bool = false,
    /// Minimum fill fraction of the dense block for a relaxed extension.
    relax_fill: f64 = 0.5,
};

/// Fundamental and amalgamated supernode partitions of a `Symbolic` factor.
/// All arrays are 1-based like the rest of the module (index 0 is a dummy):
/// `fund_first[1..nfund]`, `fund_last[1..nfund]`, `super_first[1..ns]`,
/// `super_last[1..ns]` are the valid entries; `fund_col2super`/`col2super`
/// have length n+1 and map each 1-based column to a 1-based supernode index.
pub fn SupernodesT(comptime I: type) type {
    return struct {
        n: u64,
        nfund: usize,
        ns: usize,
        fund_first: []I,
        fund_last: []I,
        fund_col2super: []I,
        super_first: []I,
        super_last: []I,
        col2super: []I,

        const Self = @This();

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            allocator.free(self.fund_first);
            allocator.free(self.fund_last);
            allocator.free(self.fund_col2super);
            allocator.free(self.super_first);
            allocator.free(self.super_last);
            allocator.free(self.col2super);
            self.* = undefined;
        }
    };
}

/// Configured-index supernode partitions.
pub const Supernodes = SupernodesT(types.Index);

/// Port of the fundamental/relaxed supernode detection plus amalgamation at
/// the end of `Direct.symbolic` (`fill.jl`). The arrays are allocated at the
/// worst-case width (n+1, one supernode per column) and the valid counts are
/// carried in `nfund`/`ns`.
pub fn supernodeDetection(
    allocator: std.mem.Allocator,
    sym: *const Symbolic,
    params: SupernodeParams,
) !Supernodes {
    return supernodeDetectionWith(types.Index, allocator, sym, params);
}

pub fn supernodeDetectionWith(
    comptime I: type,
    allocator: std.mem.Allocator,
    sym: *const SymbolicT(I),
    params: SupernodeParams,
) !SupernodesT(I) {
    const n = try toUsize(sym.n);

    const fund_first = try allocator.alloc(I, n + 1);
    errdefer allocator.free(fund_first);
    const fund_last = try allocator.alloc(I, n + 1);
    errdefer allocator.free(fund_last);
    const fund_col2super = try allocator.alloc(I, n + 1);
    errdefer allocator.free(fund_col2super);
    const super_first = try allocator.alloc(I, n + 1);
    errdefer allocator.free(super_first);
    const super_last = try allocator.alloc(I, n + 1);
    errdefer allocator.free(super_last);
    const col2super = try allocator.alloc(I, n + 1);
    errdefer allocator.free(col2super);
    @memset(fund_first, 0);
    @memset(fund_last, 0);
    @memset(fund_col2super, 0);
    @memset(super_first, 0);
    @memset(super_last, 0);
    @memset(col2super, 0);

    // --- fundamental supernodes -----------------------------------------
    var nf: usize = 0;
    var k: usize = 1;
    while (k <= n) {
        nf += 1;
        fund_first[nf] = @intCast(k);
        var l = k;
        if (params.relax) {
            // `blocksum >= relax_fill * w * (w+1) / 2` for the width w the
            // extension would produce; same IEEE op order as Julia.
            var blocksum: u64 = @intCast(sym.colcount[k]);
            while (l < n and sym.parent[l] == @as(I, @intCast(l + 1))) {
                blocksum += @intCast(sym.colcount[l + 1]);
                const w: f64 = @floatFromInt(l + 1 - k + 1);
                const need = params.relax_fill * w * (w + 1.0) / 2.0;
                if (!(@as(f64, @floatFromInt(blocksum)) >= need)) break;
                l += 1;
            }
        } else {
            while (l < n and sym.parent[l] == @as(I, @intCast(l + 1)) and
                sym.colcount[l] == sym.colcount[l + 1] + 1)
            {
                l += 1;
            }
        }
        fund_last[nf] = @intCast(l);
        k = l + 1;
    }

    // --- amalgamation to `supernode_min` width ---------------------------
    var ns: usize = 0;
    var kf: usize = 1;
    while (kf <= nf) {
        ns += 1;
        super_first[ns] = fund_first[kf];
        var l = fund_last[kf];
        while (kf < nf and @as(u64, @intCast(l - super_first[ns] + 1)) < params.supernode_min and
            sym.parent[@intCast(l)] == fund_first[kf + 1])
        {
            kf += 1;
            l = fund_last[kf];
        }
        super_last[ns] = l;
        kf += 1;
    }

    // --- column -> supernode maps ---------------------------------------
    var s: usize = 1;
    while (s <= ns) : (s += 1) {
        var j = super_first[s];
        while (j <= super_last[s]) : (j += 1) col2super[@as(usize, @intCast(j))] = @intCast(s);
    }
    s = 1;
    while (s <= nf) : (s += 1) {
        var j = fund_first[s];
        while (j <= fund_last[s]) : (j += 1) fund_col2super[@as(usize, @intCast(j))] = @intCast(s);
    }

    return .{
        .n = sym.n,
        .nfund = nf,
        .ns = ns,
        .fund_first = fund_first,
        .fund_last = fund_last,
        .fund_col2super = fund_col2super,
        .super_first = super_first,
        .super_last = super_last,
        .col2super = col2super,
    };
}

/// `Symbolic` plus its supernode partitions.
pub fn SymbolicExT(comptime I: type) type {
    return struct {
        sym: SymbolicT(I),
        super: SupernodesT(I),

        const Self = @This();

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.sym.deinit(allocator);
            self.super.deinit(allocator);
            self.* = undefined;
        }
    };
}

/// Configured-index `SymbolicEx`.
pub const SymbolicEx = SymbolicExT(types.Index);

/// Symbolic phase with supernode detection (`symbolic` + `supernodeDetection`).
pub fn symbolicEx(
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    params: SupernodeParams,
) !SymbolicEx {
    return symbolicExWith(types.Real, types.Index, allocator, mat, params);
}

pub fn symbolicExWith(
    comptime R: type,
    comptime I: type,
    allocator: std.mem.Allocator,
    mat: *const matrices.MatT(R, I),
    params: SupernodeParams,
) !SymbolicExT(I) {
    var sym = try symbolicWith(R, I, allocator, mat);
    errdefer sym.deinit(allocator);
    const sn = try supernodeDetectionWith(I, allocator, &sym, params);
    return .{ .sym = sym, .super = sn };
}

// ---------------------------------------------------------------------------
// Dump
// ---------------------------------------------------------------------------

/// Configured-index dump of the symbolic factor.
pub fn dump(
    sym: *const Symbolic,
    io: std.Io,
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    case: []const u8,
    tag: []const u8,
) !void {
    return dumpWith(types.Index, sym, io, allocator, dir, case, tag);
}

/// Write the symbolic factor to `dir/case/sym_<tag>.*` as little-endian index
/// words (`<isuf>` = `types.fileSuffix(I)`): `parent.<isuf>` (n, 0-based ids,
/// root = n), `post.<isuf>` (n, 0-based), `colcount.<isuf>` (n), `Lp.<isuf>`
/// (n+1, 0-based), `Li.<isuf>` (nnz_sym, 0-based).
pub fn dumpWith(
    comptime I: type,
    sym: *const SymbolicT(I),
    io: std.Io,
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    case: []const u8,
    tag: []const u8,
) !void {
    const isuf = types.fileSuffix(I);
    const n = try toUsize(sym.n);
    const nnz = try toUsize(sym.nnzSym());
    var pathbuf: [512]u8 = undefined;
    try dir.createDirPath(io, case);

    const tmp = try allocator.alloc(I, @max(n + 1, nnz));
    defer allocator.free(tmp);

    // parent: root (internal 0) -> sentinel n; otherwise node id - 1.
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const v = sym.parent[j];
        tmp[j - 1] = if (v == 0) @intCast(n) else v - 1;
    }
    try io_helpers.writeInts(I, io, dir, try std.fmt.bufPrint(&pathbuf, "{s}/sym_{s}.parent.{s}", .{ case, tag, isuf }), tmp[0..n]);

    j = 1;
    while (j <= n) : (j += 1) tmp[j - 1] = sym.post[j] - 1;
    try io_helpers.writeInts(I, io, dir, try std.fmt.bufPrint(&pathbuf, "{s}/sym_{s}.post.{s}", .{ case, tag, isuf }), tmp[0..n]);

    j = 1;
    while (j <= n) : (j += 1) tmp[j - 1] = sym.colcount[j];
    try io_helpers.writeInts(I, io, dir, try std.fmt.bufPrint(&pathbuf, "{s}/sym_{s}.colcount.{s}", .{ case, tag, isuf }), tmp[0..n]);

    j = 1;
    while (j <= n + 1) : (j += 1) tmp[j - 1] = sym.Lp[j] - 1;
    try io_helpers.writeInts(I, io, dir, try std.fmt.bufPrint(&pathbuf, "{s}/sym_{s}.Lp.{s}", .{ case, tag, isuf }), tmp[0 .. n + 1]);

    j = 1;
    while (j <= nnz) : (j += 1) tmp[j - 1] = sym.Li[j] - 1;
    try io_helpers.writeInts(I, io, dir, try std.fmt.bufPrint(&pathbuf, "{s}/sym_{s}.Li.{s}", .{ case, tag, isuf }), tmp[0..nnz]);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

/// Full symmetric tridiagonal n=4 with -1 off-diagonals and 2 on the diagonal.
fn buildTridiag4(comptime R: type, comptime I: type, allocator: std.mem.Allocator) !matrices.MatT(R, I) {
    const n: usize = 4;
    const nnz: usize = 10;
    const colptr = try allocator.alloc(I, n + 1);
    errdefer allocator.free(colptr);
    const rowval = try allocator.alloc(I, nnz);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(R, nnz);
    errdefer allocator.free(nzval);

    @memcpy(colptr, &[_]I{ 1, 3, 6, 9, 11 });
    @memcpy(rowval, &[_]I{ 1, 2, 1, 2, 3, 2, 3, 4, 3, 4 });
    @memcpy(nzval, &[_]R{ 2, -1, -1, 2, -1, -1, 2, -1, -1, 2 });
    return .{
        .dim = 0,
        .N = 0,
        .n = n,
        .nnz = nnz,
        .colptr = colptr,
        .rowval = rowval,
        .nzval = nzval,
    };
}

test "symbolic: tridiagonal n=4 etree, postorder, colcounts, L" {
    const allocator = testing.allocator;
    const I = types.Index;
    var m = try buildTridiag4(types.Real, I, allocator);
    defer m.deinit(allocator);

    var sym = try symbolic(allocator, &m);
    defer sym.deinit(allocator);

    try testing.expectEqual(@as(u64, 4), sym.n);
    // 1-based arrays (index 0 is the dummy slot).
    try testing.expectEqualSlices(I, &[_]I{ 0, 2, 3, 4, 0 }, sym.parent);
    try testing.expectEqualSlices(I, &[_]I{ 0, 1, 2, 3, 4 }, sym.post);
    try testing.expectEqualSlices(I, &[_]I{ 0, 2, 2, 2, 1 }, sym.colcount);
    try testing.expectEqualSlices(I, &[_]I{ 0, 1, 3, 5, 7, 8 }, sym.Lp);
    // L columns: [1,2], [2,3], [3,4], [4].
    try testing.expectEqualSlices(I, &[_]I{ 0, 1, 2, 2, 3, 3, 4, 4 }, sym.Li);
    try testing.expectEqual(@as(u64, 7), sym.nnzSym());
}

test "symbolic: 2D grid colcount sums (2x2 and 3x3)" {
    const allocator = testing.allocator;
    const I = types.Index;
    // Hand-computed natural-ordering nnz(L) for the 5-point Laplacian:
    //   2x2 grid: colcounts [3,3,2,1]          -> 9
    //   3x3 grid: colcounts [3,4,4,4,4,4,3,2,1] -> 29
    const cases = [_]struct { N: u64, nnz_sym: u64 }{
        .{ .N = 2, .nnz_sym = 9 },
        .{ .N = 3, .nnz_sym = 29 },
    };
    for (cases) |c| {
        var m = try matrices.buildLap2d(allocator, c.N);
        defer m.deinit(allocator);
        var sym = try symbolic(allocator, &m);
        defer sym.deinit(allocator);
        try testing.expectEqual(c.nnz_sym, sym.nnzSym());

        var total: u64 = 0;
        var j: usize = 1;
        while (j <= try toUsize(sym.n)) : (j += 1) total += @intCast(sym.colcount[j]);
        try testing.expectEqual(c.nnz_sym, total);

        // Every column of L starts with its diagonal, rows strictly ascending.
        j = 1;
        while (j <= try toUsize(sym.n)) : (j += 1) {
            const lo = sym.Lp[j];
            try testing.expectEqual(@as(I, @intCast(j)), sym.Li[@as(usize, @intCast(lo))]);
            var p = lo + 1;
            while (p < sym.Lp[j + 1]) : (p += 1) {
                try testing.expect(sym.Li[@as(usize, @intCast(p))] > sym.Li[@as(usize, @intCast(p - 1))]);
            }
        }
    }
}

test "symbolic: all four Real/Index combinations instantiate" {
    const allocator = testing.allocator;
    const combos = .{
        .{ f64, i64 },
        .{ f32, i64 },
        .{ f64, i32 },
        .{ f32, i32 },
    };
    inline for (combos) |combo| {
        const R = combo[0];
        const I = combo[1];
        var m = try buildTridiag4(R, I, allocator);
        defer m.deinit(allocator);
        var sym = try symbolicWith(R, I, allocator, &m);
        defer sym.deinit(allocator);
        try testing.expect(@TypeOf(sym.parent[0]) == I);
        try testing.expect(@TypeOf(sym.Lp[0]) == I);
        try testing.expectEqual(@as(u64, 7), sym.nnzSym());
        var super = try supernodeDetectionWith(I, allocator, &sym, .{ .supernode_min = 2 });
        defer super.deinit(allocator);
        try testing.expect(super.ns >= 1);
        try testing.expect(@TypeOf(super.col2super[0]) == I);
    }
}

test "symbolic: hand pattern equality across index widths" {
    const allocator = testing.allocator;
    var m32 = try buildTridiag4(f64, i32, allocator);
    defer m32.deinit(allocator);
    var m64 = try buildTridiag4(f64, i64, allocator);
    defer m64.deinit(allocator);

    var sym32 = try symbolicWith(f64, i32, allocator, &m32);
    defer sym32.deinit(allocator);
    var sym64 = try symbolicWith(f64, i64, allocator, &m64);
    defer sym64.deinit(allocator);

    // Hand pattern for the full tridiagonal n=4 (1-based, index 0 dummy).
    const want_parent = [_]i64{ 0, 2, 3, 4, 0 };
    const want_post = [_]i64{ 0, 1, 2, 3, 4 };
    const want_colcount = [_]i64{ 0, 2, 2, 2, 1 };
    const want_Lp = [_]i64{ 0, 1, 3, 5, 7, 8 };
    const want_Li = [_]i64{ 0, 1, 2, 2, 3, 3, 4, 4 };

    for (want_parent, 0..) |w, j| {
        try testing.expectEqual(w, @as(i64, sym32.parent[j]));
        try testing.expectEqual(w, @as(i64, sym64.parent[j]));
    }
    for (want_post, 0..) |w, j| {
        try testing.expectEqual(w, @as(i64, sym32.post[j]));
        try testing.expectEqual(w, @as(i64, sym64.post[j]));
    }
    for (want_colcount, 0..) |w, j| {
        try testing.expectEqual(w, @as(i64, sym32.colcount[j]));
        try testing.expectEqual(w, @as(i64, sym64.colcount[j]));
    }
    for (want_Lp, 0..) |w, j| {
        try testing.expectEqual(w, @as(i64, sym32.Lp[j]));
        try testing.expectEqual(w, @as(i64, sym64.Lp[j]));
    }
    for (want_Li, 0..) |w, j| {
        try testing.expectEqual(w, @as(i64, sym32.Li[j]));
        try testing.expectEqual(w, @as(i64, sym64.Li[j]));
    }
    try testing.expectEqual(@as(u64, 7), sym32.nnzSym());
    try testing.expectEqual(@as(u64, 7), sym64.nnzSym());
}
