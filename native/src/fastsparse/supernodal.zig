//! Supernodal symbolic setup: external rows, contributing descendants, and
//! assembly-tree level buckets.
//!
//! Ported from the user's own Jabr source
//! `Direct/common/types.jl` (`contributing_setup`, `_extrows_packed`,
//! `_children_levels`); the dense numeric parts (`_supernodal_buffers`,
//! `_diag_view`, `_off_view`) are intentionally not ported yet (P2b).
//!
//! Conventions (matching `symbolic.zig`):
//!   * All in-memory arrays are 1-based with a dummy slot at index 0.
//!   * `Packed.ptr` has length `ns+2` with `ptr[0]` a dummy and `ptr[1] = 1`;
//!     row `j` is `data[ptr[j] .. ptr[j+1]-1]` (empty when equal).
//!   * `extrows[j]` holds the sorted, strictly increasing rows of L in the
//!     column block `firstcol[j]..lastcol[j]` that lie outside it.
//!   * `contrib[j]` is a flat list of `(d, a, b)` triples: descendant
//!     supernode `d`, and the 1-based slice `extrows[d][a..b]` of its external
//!     rows that fall inside supernode `j`'s column range.
//!   * `levels.ptr[r]..levels.ptr[r+1]-1` lists the supernodes at assembly-tree
//!     level `r` (r = 0-based; level 1 = leaves), increasing index.
//!
//! Allocation policy: O(nnz(L)) total; the external-row scan reuses one
//! scratch buffer and accumulates all supernodes into one contiguous buffer
//! (`_extrows_packed`).

const std = @import("std");
const symbolic = @import("symbolic.zig");
const matrices = @import("matrices.zig"); // used by the unit tests
const io_helpers = @import("io.zig");
const types = @import("types.zig");

/// Configured sparse index type; `Packed`/`ContributingSetup` arrays are the
/// public pattern structures and always use it.
const Idx = symbolic.Idx;

/// Process-wide warm pool for large `Real` buffers (factor values, scratch
/// panels) when the caller uses the C allocator (the public factorization
/// entry points). Reusing allocations keeps pages resident and avoids the
/// per-call mmap/page-fault cost of fresh multi-MB buffers. Non-C allocators
/// (tests, embedders) bypass the pool and own/free memory normally.
pub const RealPool = struct {
    lock: std.Io.Mutex = .init,
    buf: []types.Real = &.{},

    fn io() std.Io {
        return std.Io.Threaded.global_single_threaded.io();
    }

    pub fn isCAllocator(allocator: std.mem.Allocator) bool {
        return allocator.vtable == std.heap.c_allocator.vtable;
    }

    pub fn acquire(self: *RealPool, allocator: std.mem.Allocator, need: usize, use_pool: bool) ![]types.Real {
        if (!use_pool) return allocator.alloc(types.Real, need);
        self.lock.lockUncancelable(io());
        if (self.buf.len >= need) {
            const out = self.buf;
            self.buf = &.{};
            self.lock.unlock(io());
            return out;
        }
        const old = self.buf;
        self.buf = &.{};
        self.lock.unlock(io());
        if (old.len != 0) std.heap.c_allocator.free(old);
        return std.heap.c_allocator.alloc(types.Real, need);
    }

    pub fn release(self: *RealPool, allocator: std.mem.Allocator, buf: []types.Real, use_pool: bool) void {
        if (!use_pool) {
            allocator.free(buf);
            return;
        }
        self.lock.lockUncancelable(io());
        if (self.buf.len == 0) {
            self.buf = buf;
            self.lock.unlock(io());
            return;
        }
        const old = self.buf;
        if (buf.len > old.len) {
            self.buf = buf;
            self.lock.unlock(io());
            std.heap.c_allocator.free(old);
        } else {
            self.lock.unlock(io());
            std.heap.c_allocator.free(buf);
        }
    }
};

/// Same warm-pool policy for 64-bit-word slabs backing compact factor index
/// metadata (boundaries, external-row CSR, pointers, permutations).
pub const U64Pool = struct {
    lock: std.Io.Mutex = .init,
    buf: []u64 = &.{},

    fn io() std.Io {
        return std.Io.Threaded.global_single_threaded.io();
    }

    pub fn acquire(self: *U64Pool, allocator: std.mem.Allocator, need: usize, use_pool: bool) ![]u64 {
        if (!use_pool) return allocator.alloc(u64, need);
        self.lock.lockUncancelable(io());
        if (self.buf.len >= need) {
            const out = self.buf;
            self.buf = &.{};
            self.lock.unlock(io());
            return out;
        }
        const old = self.buf;
        self.buf = &.{};
        self.lock.unlock(io());
        if (old.len != 0) std.heap.c_allocator.free(old);
        return std.heap.c_allocator.alloc(u64, need);
    }

    pub fn release(self: *U64Pool, allocator: std.mem.Allocator, buf: []u64, use_pool: bool) void {
        if (!use_pool) {
            allocator.free(buf);
            return;
        }
        self.lock.lockUncancelable(io());
        if (self.buf.len == 0) {
            self.buf = buf;
            self.lock.unlock(io());
            return;
        }
        const old = self.buf;
        if (buf.len > old.len) {
            self.buf = buf;
            self.lock.unlock(io());
            std.heap.c_allocator.free(old);
        } else {
            self.lock.unlock(io());
            std.heap.c_allocator.free(buf);
        }
    }
};

/// Process-wide warm arena for call-scoped scratch allocations when the caller
/// uses the C allocator. The arena is reset with `retain_capacity` and handed
/// out to one factorization at a time (concurrent callers simply get a fresh
/// arena), keeping scratch pages resident across repeated factorizations while
/// non-C allocators (tests/embedders) bypass the pool.
pub const ArenaPool = struct {
    lock: std.Io.Mutex = .init,
    state: ?std.heap.ArenaAllocator = null,

    fn io() std.Io {
        return std.Io.Threaded.global_single_threaded.io();
    }

    pub fn acquire(self: *ArenaPool, allocator: std.mem.Allocator, use_pool: bool) std.heap.ArenaAllocator {
        if (!use_pool) return std.heap.ArenaAllocator.init(allocator);
        self.lock.lockUncancelable(io());
        if (self.state) |st| {
            self.state = null;
            self.lock.unlock(io());
            var arena = st;
            _ = arena.reset(.retain_capacity);
            return arena;
        }
        self.lock.unlock(io());
        return std.heap.ArenaAllocator.init(std.heap.c_allocator);
    }

    pub fn release(self: *ArenaPool, arena_in: *std.heap.ArenaAllocator, use_pool: bool) void {
        _ = arena_in.reset(.retain_capacity);
        if (!use_pool) {
            arena_in.deinit();
            return;
        }
        self.lock.lockUncancelable(io());
        if (self.state == null) {
            self.state = arena_in.*;
            self.lock.unlock(io());
            return;
        }
        self.lock.unlock(io());
        arena_in.deinit();
    }
};

/// CSR-style packed rows (1-based offsets, dummy slot at index 0).
pub const Packed = struct {
    data: []Idx,
    ptr: []Idx,

    pub fn rowCount(self: *const Packed) usize {
        return self.ptr.len - 2;
    }

    /// Row `j` (1-based) as a slice of `data`.
    pub fn row(self: *const Packed, j: usize) []const Idx {
        return self.data[@intCast(self.ptr[j])..@intCast(self.ptr[j + 1])];
    }

    pub fn deinit(self: *Packed, allocator: std.mem.Allocator) void {
        allocator.free(self.data);
        allocator.free(self.ptr);
        self.* = undefined;
    }
};

/// Allocate a packed structure with `counts.len - 1` rows whose lengths are
/// `counts[1..]` (`counts[0]` is a dummy). `data` is zero-filled; the caller
/// fills each row through `row(j).ptr`.
fn packedFromCounts(allocator: std.mem.Allocator, counts: []const u64) !Packed {
    const ns = counts.len - 1;
    const ptr = try allocator.alloc(Idx, ns + 2);
    errdefer allocator.free(ptr);
    ptr[0] = 0;
    ptr[1] = 1;
    var j: usize = 1;
    while (j <= ns) : (j += 1) {
        ptr[j + 1] = ptr[j] + @as(Idx, @intCast(counts[j]));
    }
    const data = try allocator.alloc(Idx, @as(usize, @intCast(ptr[ns + 1] - 1)) + 1);
    data[0] = 0;
    @memset(data[1..], 0);
    return .{ .ptr = ptr, .data = data };
}

fn idxLess(_: void, a: Idx, b: Idx) bool {
    return a < b;
}

/// Sorted, unique external rows of every supernode, packed into one
/// contiguous buffer with a reusable scratch list and stamp array (port of
/// Julia `_extrows_packed`). Shared by `contributing_setup` and
/// `children_setup`.
pub fn packedExternalRows(
    allocator: std.mem.Allocator,
    sym: *const symbolic.Symbolic,
    ns: usize,
    fc: []const Idx,
    lc: []const Idx,
) !Packed {
    const nrows: usize = @intCast(sym.n);
    // One combined temporary allocation holds the seen-stamp array and the
    // reusable row scratch (no growable ArrayList).
    const temp = try allocator.alloc(Idx, 2 * (nrows + 1));
    defer allocator.free(temp);
    const seen = temp[0 .. nrows + 1];
    const scratch_rows = temp[nrows + 1 ..];
    @memset(seen, 0);
    const ext_ptr = try allocator.alloc(Idx, ns + 2);
    errdefer allocator.free(ext_ptr);
    ext_ptr[0] = 0;
    ext_ptr[1] = 1;
    var ext_data = std.ArrayListUnmanaged(Idx).empty;
    defer ext_data.deinit(allocator);
    const nnz_sym: usize = @intCast(sym.nnzSym());
    try ext_data.ensureTotalCapacity(allocator, @max(@as(usize, @intCast(sym.n)), @min(nnz_sym, 8 * @as(usize, @intCast(sym.n)))) + 1);
    try ext_data.append(allocator, 0); // dummy slot at index 0
    var ej: usize = 1;
    while (ej <= ns) : (ej += 1) {
        const first = @as(usize, @intCast(fc[ej]));
        const last = @as(usize, @intCast(lc[ej]));
        // Find the fundamental supernode runs inside [first, last]. Every
        // fundamental run shares one symbolic row pattern, so its external
        // rows are exactly those of its last column; scanning that column
        // once per fundamental (instead of every column of the amalgamated
        // supernode) is equivalent and avoids repeated work.
        var c = first;
        var single_fund = true;
        {
            var fend = first;
            while (fend < last and
                sym.parent[fend] == @as(Idx, @intCast(fend + 1)) and
                sym.colcount[fend] == sym.colcount[fend + 1] + 1) : (fend += 1)
            {}
            if (fend != last) single_fund = false;
        }
        if (single_fund) {
            var fend = first;
            while (fend < last and
                sym.parent[fend] == @as(Idx, @intCast(fend + 1)) and
                sym.colcount[fend] == sym.colcount[fend + 1] + 1) : (fend += 1)
            {}
            const q0: usize = @intCast(sym.Lp[fend]);
            const e0: usize = @intCast(sym.Lp[fend + 1]);
            const target: Idx = @intCast(last + 1);
            var lo = q0;
            var hi = e0;
            while (lo < hi) {
                const mid = lo + (hi - lo) / 2;
                if (sym.Li[mid] < target) lo = mid + 1 else hi = mid;
            }
            try ext_data.appendSlice(allocator, sym.Li[lo..e0]);
            ext_ptr[ej + 1] = @intCast(ext_data.items.len);
            continue;
        }
        var row_len: usize = 0;
        c = first;
        while (c <= last) {
            var fend = c;
            while (fend < last and
                sym.parent[fend] == @as(Idx, @intCast(fend + 1)) and
                sym.colcount[fend] == sym.colcount[fend + 1] + 1) : (fend += 1)
            {}
            var q: usize = @intCast(sym.Lp[fend]);
            const e: usize = @intCast(sym.Lp[fend + 1]);
            while (q < e) : (q += 1) {
                const i = sym.Li[q];
                if (i > last and seen[@intCast(i)] != @as(Idx, @intCast(ej))) {
                    seen[@intCast(i)] = @intCast(ej);
                    scratch_rows[row_len] = i;
                    row_len += 1;
                }
            }
            c = fend + 1;
        }
        const rows = scratch_rows[0..row_len];
        // Width-1 supernodes (the common grid case) already append rows in
        // ascending order from sorted CSC columns; avoid sorting them.
        {
            var sorted = true;
            var qi: usize = 1;
            while (qi < rows.len) : (qi += 1) {
                if (rows[qi] < rows[qi - 1]) {
                    sorted = false;
                    break;
                }
            }
            if (!sorted) std.mem.sort(Idx, rows, {}, idxLess);
        }
        try ext_data.appendSlice(allocator, rows);
        ext_ptr[ej + 1] = @intCast(ext_data.items.len);
    }
    const ext_data_owned = try ext_data.toOwnedSlice(allocator);
    return .{ .data = ext_data_owned, .ptr = ext_ptr };
}

/// Supernodal geometry for a supernode partition: external rows, contributing
/// descendant triples, and level buckets (port of `contributing_setup`).
pub const ContributingSetup = struct {
    /// 1-based copies of the partition boundaries (len ns+1).
    firstcol: []Idx,
    lastcol: []Idx,
    extrows: Packed,
    /// Flat `(d, a, b)` triples per supernode, `ptr` in element units (3 per triple).
    contrib: Packed,
    /// `levels.ptr` (len maxlevel+1, 0-based offsets) + `levels.data` (len ns).
    levels: Packed,

    pub fn deinit(self: *ContributingSetup, allocator: std.mem.Allocator) void {
        allocator.free(self.firstcol);
        allocator.free(self.lastcol);
        self.extrows.deinit(allocator);
        self.contrib.deinit(allocator);
        self.levels.deinit(allocator);
        self.* = undefined;
    }
};

/// See `Direct/common/types.jl::contributing_setup`. `firstcol`, `lastcol`,
/// and `col2super` are 1-based arrays with a dummy slot at index 0 (the caller
/// passes the live supernode partition, or the fundamental one for the
/// multifrontal backends).
pub fn contributingSetup(
    allocator: std.mem.Allocator,
    sym: *const symbolic.Symbolic,
    ns: usize,
    firstcol: []const Idx,
    lastcol: []const Idx,
    col2super: []const Idx,
) !ContributingSetup {
    const fc = try allocator.alloc(Idx, ns + 1);
    errdefer allocator.free(fc);
    const lc = try allocator.alloc(Idx, ns + 1);
    errdefer allocator.free(lc);
    @memcpy(fc, firstcol[0 .. ns + 1]);
    @memcpy(lc, lastcol[0 .. ns + 1]);
    fc[0] = 0;
    lc[0] = 0;

    var extrows = try packedExternalRows(allocator, sym, ns, fc, lc);
    errdefer extrows.deinit(allocator);

    // All short-lived counting/fill/level arrays share one arena allocation.
    var scratch_arena = std.heap.ArenaAllocator.init(allocator);
    defer scratch_arena.deinit();
    const tmp = scratch_arena.allocator();

    // --- contributing triples (d, a, b) ----------------------------------
    // Pass 1: count triples per target supernode (see contributing_setup).
    const triple_counts = try tmp.alloc(u64, ns + 1);
    @memset(triple_counts, 0);
    var d: usize = 1;
    while (d <= ns) : (d += 1) {
        const E = extrows.row(d);
        var i: usize = 0;
        while (i < E.len) {
            const target: Idx = col2super[@intCast(E[i])];
            var iend = i;
            while (iend + 1 < E.len and col2super[@intCast(E[iend + 1])] == target) {
                iend += 1;
            }
            triple_counts[@intCast(target)] += 1;
            i = iend + 1;
        }
    }
    const contrib_ptr = try allocator.alloc(Idx, ns + 2);
    errdefer allocator.free(contrib_ptr);
    contrib_ptr[0] = 0;
    contrib_ptr[1] = 1;
    var j: usize = 1;
    while (j <= ns) : (j += 1) {
        contrib_ptr[j + 1] = contrib_ptr[j] + @as(Idx, @intCast(3 * triple_counts[j]));
    }
    const ntriples = @as(usize, @intCast(contrib_ptr[ns + 1] - 1)) / 3;
    const contrib_data = try allocator.alloc(Idx, 3 * ntriples + 1);
    errdefer allocator.free(contrib_data);
    contrib_data[0] = 0;
    const fill = try tmp.alloc(usize, ns + 1);
    j = 1;
    while (j <= ns) : (j += 1) fill[j] = @intCast(contrib_ptr[j]);
    d = 1;
    while (d <= ns) : (d += 1) {
        const E = extrows.row(d);
        var i: usize = 0;
        while (i < E.len) {
            const target: Idx = col2super[@intCast(E[i])];
            var iend = i;
            while (iend + 1 < E.len and col2super[@intCast(E[iend + 1])] == target) {
                iend += 1;
            }
            const w = fill[@intCast(target)];
            contrib_data[w] = @intCast(d);
            contrib_data[w + 1] = @intCast(i + 1);
            contrib_data[w + 2] = @intCast(iend + 1);
            fill[@intCast(target)] = w + 3;
            i = iend + 1;
        }
    }
    var contrib = Packed{ .data = contrib_data, .ptr = contrib_ptr };
    errdefer contrib.deinit(allocator);

    // --- assembly-tree levels and level buckets ---------------------------
    // Parent indices are always larger than their children, so one forward
    // pass over the direct parent links builds the levels (no temporary
    // child-list arrays needed).
    const level = try tmp.alloc(u64, ns + 1);
    @memset(level, 1);
    if (level.len > 0) level[0] = 0;
    j = 1;
    while (j <= ns) : (j += 1) {
        const pcol = sym.parent[@intCast(lc[j])];
        if (pcol == 0) continue;
        const psup: usize = @intCast(col2super[@intCast(pcol)]);
        const cand = level[j] + 1;
        if (psup > j and cand > level[psup]) level[psup] = cand;
    }
    var maxlevel: u64 = 0;
    j = 1;
    while (j <= ns) : (j += 1) maxlevel = @max(maxlevel, level[j]);
    const bucket_counts = try tmp.alloc(u64, @as(usize, @intCast(maxlevel)) + 1);
    @memset(bucket_counts, 0);
    j = 1;
    while (j <= ns) : (j += 1) bucket_counts[@intCast(level[j])] += 1;
    var levels = try packedFromCounts(allocator, bucket_counts);
    errdefer levels.deinit(allocator);
    const bucket_fill = try tmp.alloc(usize, @as(usize, @intCast(maxlevel)) + 1);
    var r: usize = 1;
    while (r <= maxlevel) : (r += 1) bucket_fill[r] = @intCast(levels.ptr[r]);
    j = 1;
    while (j <= ns) : (j += 1) {
        const b: usize = @intCast(level[j]);
        const w = bucket_fill[b];
        levels.data[w] = @intCast(j);
        bucket_fill[b] = w + 1;
    }

    return .{
        .firstcol = fc,
        .lastcol = lc,
        .extrows = extrows,
        .contrib = contrib,
        .levels = levels,
    };
}

/// Lightweight supernodal geometry for the right-looking backend: external
/// rows and level buckets only (port of `Direct/common/types.jl::children_setup`).
/// The right-looking panel loop only consumes `firstcol`, `lastcol`, and
/// `extrows`; `contrib` remains an empty packed row array so callers that
/// share `ContributingSetup` keep working, without building the O(nnz(L))
/// descendant triples that only the left-looking/multifrontal backends use.
pub fn childrenSetup(
    allocator: std.mem.Allocator,
    sym: *const symbolic.Symbolic,
    ns: usize,
    firstcol: []const Idx,
    lastcol: []const Idx,
    col2super: []const Idx,
) !ContributingSetup {
    const fc = try allocator.alloc(Idx, ns + 1);
    errdefer allocator.free(fc);
    const lc = try allocator.alloc(Idx, ns + 1);
    errdefer allocator.free(lc);
    @memcpy(fc, firstcol[0 .. ns + 1]);
    @memcpy(lc, lastcol[0 .. ns + 1]);
    fc[0] = 0;
    lc[0] = 0;

    var extrows = try packedExternalRows(allocator, sym, ns, fc, lc);
    errdefer extrows.deinit(allocator);

    // Empty descendant-contribution rows (right-looking gathers nothing).
    const contrib_ptr = try allocator.alloc(Idx, ns + 2);
    errdefer allocator.free(contrib_ptr);
    contrib_ptr[0] = 0;
    contrib_ptr[1] = 1;
    var j: usize = 1;
    while (j <= ns) : (j += 1) contrib_ptr[j + 1] = 1;
    const contrib_data = try allocator.alloc(Idx, 1);
    errdefer allocator.free(contrib_data);
    contrib_data[0] = 0;
    var contrib = Packed{ .data = contrib_data, .ptr = contrib_ptr };
    errdefer contrib.deinit(allocator);

    // Parent indices are always larger than their children, so one forward
    // pass over the direct parent links builds the assembly-tree levels.
    var scratch_arena = std.heap.ArenaAllocator.init(allocator);
    defer scratch_arena.deinit();
    const tmp = scratch_arena.allocator();
    const level = try tmp.alloc(u64, ns + 1);
    @memset(level, 1);
    j = 1;
    while (j <= ns) : (j += 1) {
        const pcol = sym.parent[@intCast(lc[j])];
        if (pcol == 0) continue;
        const psup: usize = @intCast(col2super[@intCast(pcol)]);
        const cand = level[j] + 1;
        if (psup > j and cand > level[psup]) level[psup] = cand;
    }
    var maxlevel: u64 = 1;
    j = 1;
    while (j <= ns) : (j += 1) maxlevel = @max(maxlevel, level[j]);
    const bucket_counts = try tmp.alloc(u64, @as(usize, @intCast(maxlevel)) + 1);
    @memset(bucket_counts, 0);
    j = 1;
    while (j <= ns) : (j += 1) bucket_counts[@intCast(level[j])] += 1;
    var levels = try packedFromCounts(allocator, bucket_counts);
    errdefer levels.deinit(allocator);
    const bucket_fill = try tmp.alloc(usize, @as(usize, @intCast(maxlevel)) + 1);
    var r: usize = 1;
    while (r <= maxlevel) : (r += 1) bucket_fill[r] = @intCast(levels.ptr[r]);
    j = 1;
    while (j <= ns) : (j += 1) {
        const b: usize = @intCast(level[j]);
        const w = bucket_fill[b];
        levels.data[w] = @intCast(j);
        bucket_fill[b] = w + 1;
    }

    return .{
        .firstcol = fc,
        .lastcol = lc,
        .extrows = extrows,
        .contrib = contrib,
        .levels = levels,
    };
}

/// Pattern-only right-looking fused update schedule: for each supernode panel
/// (1-based) the contiguous groups of its external rows that fall in one
/// target supernode, their precomputed diagonal positions (`cpos_data`), and
/// the contiguous starting row in the target's external rows when the matched
/// off-diagonal rows are a contiguous slice (grid/ND trees satisfy this for
/// every group; callers fall back to dynamic mapping otherwise).
pub const FusedUpdatePlan = struct {
    ns: usize = 0,
    panel_group_ptr: []u32 = &.{},
    panel_cpos_ptr: []u32 = &.{},
    group_k: []u32 = &.{},
    group_p0: []u32 = &.{},
    group_p1: []u32 = &.{},
    group_dst_start: []u32 = &.{},
    cpos_data: []u32 = &.{},
    dst_data: []u32 = &.{},
    asm_diag_ptr: []u32 = &.{},
    asm_off_ptr: []u32 = &.{},
    asm_diag_src: []u32 = &.{},
    asm_diag_dst: []u32 = &.{},
    asm_off_src: []u32 = &.{},
    asm_off_dst: []u32 = &.{},

    fn freeSlice(allocator: std.mem.Allocator, s: []u32) void {
        if (s.len != 0) allocator.free(s);
    }

    pub fn deinit(self: *FusedUpdatePlan, allocator: std.mem.Allocator) void {
        freeSlice(allocator, self.panel_group_ptr);
        freeSlice(allocator, self.panel_cpos_ptr);
        freeSlice(allocator, self.group_k);
        freeSlice(allocator, self.group_p0);
        freeSlice(allocator, self.group_p1);
        freeSlice(allocator, self.group_dst_start);
        freeSlice(allocator, self.cpos_data);
        freeSlice(allocator, self.dst_data);
        freeSlice(allocator, self.asm_diag_ptr);
        freeSlice(allocator, self.asm_off_ptr);
        freeSlice(allocator, self.asm_diag_src);
        freeSlice(allocator, self.asm_diag_dst);
        freeSlice(allocator, self.asm_off_src);
        freeSlice(allocator, self.asm_off_dst);
        self.* = .{};
    }

    pub fn byteLen(self: *const FusedUpdatePlan) usize {
        return (self.panel_group_ptr.len + self.panel_cpos_ptr.len +
            self.group_k.len + self.group_p0.len + self.group_p1.len +
            self.group_dst_start.len + self.cpos_data.len + self.dst_data.len +
            self.asm_diag_ptr.len + self.asm_off_ptr.len +
            self.asm_diag_src.len + self.asm_diag_dst.len +
            self.asm_off_src.len + self.asm_off_dst.len) * @sizeOf(u32);
    }
};

fn planLowerBound(E: []const Idx, value: Idx) usize {
    var lo: usize = 0;
    var hi: usize = E.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (E[mid] < value) lo = mid + 1 else hi = mid;
    }
    return lo;
}

/// Build the fused update schedule from a proven pattern. Returns
/// `error.NotSupported` when an off-diagonal row group is not a contiguous
/// slice of the target's external rows (caller keeps dynamic mapping).
fn buildAssemblyMap(
    allocator: std.mem.Allocator,
    sn: *const symbolic.Supernodes,
    setup: *const ContributingSetup,
    mat: *const matrices.Mat,
    out: *FusedUpdatePlan,
) !void {
    const ns = sn.ns;
    if (mat.n > std.math.maxInt(u32) or mat.nnz > std.math.maxInt(u32))
        return error.NotSupported;
    var diag_src: std.ArrayListUnmanaged(u32) = .empty;
    defer diag_src.deinit(allocator);
    var diag_dst: std.ArrayListUnmanaged(u32) = .empty;
    defer diag_dst.deinit(allocator);
    var off_src: std.ArrayListUnmanaged(u32) = .empty;
    defer off_src.deinit(allocator);
    var off_dst: std.ArrayListUnmanaged(u32) = .empty;
    defer off_dst.deinit(allocator);
    const dptr = try allocator.alloc(u32, ns + 2);
    errdefer allocator.free(dptr);
    const optr = try allocator.alloc(u32, ns + 2);
    errdefer allocator.free(optr);
    @memset(dptr, 0);
    @memset(optr, 0);
    var j: usize = 1;
    while (j <= ns) : (j += 1) {
        const f: usize = @intCast(setup.firstcol[j]);
        const l: usize = @intCast(setup.lastcol[j]);
        const w = l - f + 1;
        const E = setup.extrows.row(j);
        const m = E.len;
        var jj: usize = 1;
        while (jj <= w) : (jj += 1) {
            const c = f + jj - 1;
            var p: usize = @intCast(mat.colptr[c - 1] - 1);
            const end: usize = @intCast(mat.colptr[c] - 1);
            while (p < end) : (p += 1) {
                const i: usize = @intCast(mat.rowval[p]);
                if (i < c) continue;
                if (i > l) break;
                try diag_src.append(allocator, @intCast(p));
                try diag_dst.append(allocator, @intCast((jj - 1) * w + (i - f)));
            }
        }
        dptr[j + 1] = @intCast(diag_src.items.len);
        if (m != 0) {
            const elast: usize = @intCast(E[m - 1]);
            jj = 1;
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
                        try off_src.append(allocator, @intCast(p));
                        try off_dst.append(allocator, @intCast((jj - 1) * m + idx));
                    }
                }
            }
        }
        optr[j + 1] = @intCast(off_src.items.len);
    }
    const ds = try diag_src.toOwnedSlice(allocator);
    errdefer allocator.free(ds);
    const dd = try diag_dst.toOwnedSlice(allocator);
    errdefer allocator.free(dd);
    const os = try off_src.toOwnedSlice(allocator);
    errdefer allocator.free(os);
    const od = try off_dst.toOwnedSlice(allocator);
    out.asm_diag_ptr = dptr;
    out.asm_off_ptr = optr;
    out.asm_diag_src = ds;
    out.asm_diag_dst = dd;
    out.asm_off_src = os;
    out.asm_off_dst = od;
}

pub fn buildFusedUpdatePlan(
    allocator: std.mem.Allocator,
    sn: *const symbolic.Supernodes,
    setup: *const ContributingSetup,
    mat: *const matrices.Mat,
) !FusedUpdatePlan {
    const ns = sn.ns;
    if (sn.n > std.math.maxInt(u32) or ns + 2 > std.math.maxInt(u32))
        return error.NotSupported;
    var out = FusedUpdatePlan{ .ns = ns };
    errdefer out.deinit(allocator);
    out.panel_group_ptr = try allocator.alloc(u32, ns + 2);
    out.panel_cpos_ptr = try allocator.alloc(u32, ns + 2);
    @memset(out.panel_group_ptr, 0);
    @memset(out.panel_cpos_ptr, 0);

    var total_groups: usize = 0;
    var total_cpos: usize = 0;
    var total_dst: usize = 0;
    var j: usize = 1;
    while (j <= ns) : (j += 1) {
        const E = setup.extrows.row(j);
        const m = E.len;
        var p0: usize = 0;
        while (p0 < m) {
            const K: usize = @intCast(sn.col2super[@intCast(E[p0])]);
            const lK: Idx = setup.lastcol[K];
            var p1 = p0 + 1;
            while (p1 < m and E[p1] <= lK) : (p1 += 1) {}
            const g = p1 - p0;
            const h = m - p1;
            var ci: usize = 0;
            while (ci < g) : (ci += 1) {
                if (@as(usize, @intCast(E[p0 + ci])) < @as(usize, @intCast(setup.firstcol[K])) or
                    @as(usize, @intCast(E[p0 + ci])) > @as(usize, @intCast(lK)))
                    return error.NotSupported;
            }
            if (total_groups >= std.math.maxInt(u32) or
                total_cpos + g > std.math.maxInt(u32) or
                total_dst + h > std.math.maxInt(u32))
                return error.NotSupported;
            total_groups += 1;
            total_cpos += g;
            total_dst += h;
            p0 = p1;
        }
        out.panel_group_ptr[j + 1] = @intCast(total_groups);
        out.panel_cpos_ptr[j + 1] = @intCast(total_cpos);
    }
    out.group_k = try allocator.alloc(u32, total_groups);
    out.group_p0 = try allocator.alloc(u32, total_groups);
    out.group_p1 = try allocator.alloc(u32, total_groups);
    out.group_dst_start = try allocator.alloc(u32, total_groups);
    out.cpos_data = try allocator.alloc(u32, total_cpos);
    out.dst_data = try allocator.alloc(u32, total_dst);

    var gi: usize = 0;
    var ci_all: usize = 0;
    var dst_all: usize = 0;
    j = 1;
    while (j <= ns) : (j += 1) {
        const E = setup.extrows.row(j);
        const m = E.len;
        var p0: usize = 0;
        while (p0 < m) {
            const K: usize = @intCast(sn.col2super[@intCast(E[p0])]);
            const fK: usize = @intCast(setup.firstcol[K]);
            const lK: Idx = setup.lastcol[K];
            var p1 = p0 + 1;
            while (p1 < m and E[p1] <= lK) : (p1 += 1) {}
            const g = p1 - p0;
            const h = m - p1;
            const EK = setup.extrows.row(K);
            const mK = EK.len;
            out.group_k[gi] = @intCast(K);
            out.group_p0[gi] = @intCast(p0);
            out.group_p1[gi] = @intCast(p1);
            out.group_dst_start[gi] = @intCast(dst_all);
            if (h > 0 and mK > 0) {
                var kp = planLowerBound(EK, E[p1]);
                var t: usize = 0;
                while (t < h) : (t += 1) {
                    const r = E[p1 + t];
                    while (kp < mK and EK[kp] < r) kp += 1;
                    if (kp < mK and EK[kp] == r) {
                        out.dst_data[dst_all + t] = @intCast(kp);
                        kp += 1;
                    } else {
                        out.dst_data[dst_all + t] = std.math.maxInt(u32);
                    }
                }
            } else {
                var t: usize = 0;
                while (t < h) : (t += 1) out.dst_data[dst_all + t] = std.math.maxInt(u32);
            }
            var ci: usize = 0;
            while (ci < g) : (ci += 1) {
                out.cpos_data[ci_all + ci] = @intCast(@as(usize, @intCast(E[p0 + ci])) - fK);
            }
            ci_all += g;
            dst_all += h;
            gi += 1;
            p0 = p1;
        }
    }
    buildAssemblyMap(allocator, sn, setup, mat, &out) catch {};
    return out;
}

/// Fast right-looking symbolic setup: computes the elimination tree and
/// column counts directly (Gilbert–Ng–Peyton pass, O(nnz + fill)), detects
/// supernodes, and fills the sorted external rows per supernode with a
/// supernodal reach inspired by faer 0.24.4's supernodal symbolic Cholesky
/// (MIT, `sparse/linalg/cholesky.rs`; no materialization of the full sparse
/// `L` pattern).
pub const RightlookingSetup = struct {
    sn: symbolic.Supernodes,
    setup: ContributingSetup,
    /// 1-based parent supernode per supernode (0 for roots), from the same
    /// elimination tree pass. Shared with fast multifrontal setup.
    super_parent: []Idx,

    pub fn deinit(self: *RightlookingSetup, allocator: std.mem.Allocator) void {
        allocator.free(self.super_parent);
        self.sn.deinit(allocator);
        self.setup.deinit(allocator);
        self.* = undefined;
    }
};

pub fn childrenSetupFast(
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    params: symbolic.SupernodeParams,
) !RightlookingSetup {
    const n: usize = @intCast(mat.n);
    if (mat.colptr.len != n + 1) return error.BadMatrix;

    const parent = try allocator.alloc(Idx, n + 1);
    defer allocator.free(parent);
    @memset(parent, 0);
    const colcount = try allocator.alloc(Idx, n + 1);
    defer allocator.free(colcount);
    @memset(colcount, 0);
    const visited = try allocator.alloc(Idx, n + 1);
    defer allocator.free(visited);
    @memset(visited, 0);

    // Gilbert–Ng–Peyton elimination tree + column counts on the upper
    // triangle (rows i < j of each full-symmetric column j).
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const jj: Idx = @intCast(j);
        visited[j] = jj;
        colcount[j] = 1;
        var p: usize = @intCast(mat.colptr[j - 1] - 1);
        const end: usize = @intCast(mat.colptr[j] - 1);
        while (p < end) : (p += 1) {
            const rv = mat.rowval[p];
            if (rv >= jj) continue;
            var ii: usize = @intCast(rv);
            while (visited[ii] != jj) {
                var nxt = parent[ii];
                if (nxt == 0) {
                    parent[ii] = jj;
                    nxt = jj;
                }
                colcount[ii] += 1;
                visited[ii] = jj;
                ii = @intCast(nxt);
            }
        }
    }

    var sym = symbolic.Symbolic{
        .n = mat.n,
        .parent = parent,
        .post = &.{},
        .colcount = colcount,
        .Lp = &.{},
        .Li = &.{},
        .nruns = 0,
    };
    var sn = try symbolic.supernodeDetectionWith(types.Index, allocator, &sym, params);
    errdefer sn.deinit(allocator);
    const ns = sn.ns;

    const fc = try allocator.alloc(Idx, ns + 1);
    errdefer allocator.free(fc);
    @memcpy(fc, sn.super_first[0 .. ns + 1]);
    fc[0] = 0;
    const lc = try allocator.alloc(Idx, ns + 1);
    errdefer allocator.free(lc);
    @memcpy(lc, sn.super_last[0 .. ns + 1]);
    lc[0] = 0;

    const super_parent = try allocator.alloc(Idx, ns + 1);
    errdefer allocator.free(super_parent);
    @memset(super_parent, 0);
    {
        var s: usize = 1;
        while (s <= ns) : (s += 1) {
            const last = lc[s];
            const pcol = parent[@intCast(last)];
            super_parent[s] = if (pcol == 0) 0 else sn.col2super[@intCast(pcol)];
        }
    }

    const ext_ptr = try allocator.alloc(Idx, ns + 2);
    errdefer allocator.free(ext_ptr);
    ext_ptr[0] = 0;
    ext_ptr[1] = 1;
    {
        var s: usize = 1;
        var tot: usize = 1;
        while (s <= ns) : (s += 1) {
            const last = lc[s];
            const deg: usize = @intCast(colcount[@intCast(last)] - 1);
            tot += deg;
            ext_ptr[s + 1] = @intCast(tot);
        }
    }
    const ext_total: usize = @intCast(ext_ptr[ns + 1]);
    const ext_data = try allocator.alloc(Idx, ext_total);
    errdefer allocator.free(ext_data);
    @memset(ext_data, 0);

    const pos = try allocator.alloc(Idx, ns + 1);
    defer allocator.free(pos);
    {
        var s: usize = 1;
        while (s <= ns) : (s += 1) pos[s] = ext_ptr[s];
    }

    // Supernodal reach: process rows k in ascending order so every supernode
    // receives its external row indices already sorted and deduplicated.
    @memset(visited, 0);
    var k: usize = 1;
    while (k <= n) : (k += 1) {
        const kk: Idx = @intCast(k);
        const sk: usize = @intCast(sn.col2super[k]);
        visited[sk] = kk;
        var p: usize = @intCast(mat.colptr[k - 1] - 1);
        const end: usize = @intCast(mat.colptr[k] - 1);
        while (p < end) : (p += 1) {
            const rv = mat.rowval[p];
            if (rv >= kk) continue;
            var si: usize = @intCast(sn.col2super[@intCast(rv)]);
            while (visited[si] != kk) {
                visited[si] = kk;
                const w: usize = @intCast(pos[si]);
                ext_data[w] = kk;
                pos[si] = @intCast(w + 1);
                const ps = super_parent[si];
                if (ps == 0) break;
                si = @intCast(ps);
            }
        }
    }
    {
        var s: usize = 1;
        while (s <= ns) : (s += 1) {
            std.debug.assert(pos[s] == ext_ptr[s + 1]);
        }
    }
    const extrows = Packed{ .data = ext_data, .ptr = ext_ptr };

    // Empty descendant-contribution rows (right-looking gathers nothing).
    const contrib_ptr = try allocator.alloc(Idx, ns + 2);
    errdefer allocator.free(contrib_ptr);
    contrib_ptr[0] = 0;
    contrib_ptr[1] = 1;
    {
        var s: usize = 1;
        while (s <= ns) : (s += 1) contrib_ptr[s + 1] = 1;
    }
    const contrib_data = try allocator.alloc(Idx, 1);
    errdefer allocator.free(contrib_data);
    contrib_data[0] = 0;
    const contrib = Packed{ .data = contrib_data, .ptr = contrib_ptr };

    // Parent indices are always larger than their children, so one forward
    // pass over the direct parent links builds the assembly-tree levels.
    var scratch_arena = std.heap.ArenaAllocator.init(allocator);
    defer scratch_arena.deinit();
    const tmp = scratch_arena.allocator();
    const level = try tmp.alloc(u64, ns + 1);
    @memset(level, 1);
    {
        var s: usize = 1;
        while (s <= ns) : (s += 1) {
            const pcol = parent[@intCast(lc[s])];
            if (pcol == 0) continue;
            const psup: usize = @intCast(sn.col2super[@intCast(pcol)]);
            const cand = level[s] + 1;
            if (psup > s and cand > level[psup]) level[psup] = cand;
        }
    }
    var maxlevel: u64 = 1;
    {
        var s: usize = 1;
        while (s <= ns) : (s += 1) maxlevel = @max(maxlevel, level[s]);
    }
    const bucket_counts = try tmp.alloc(u64, @as(usize, @intCast(maxlevel)) + 1);
    @memset(bucket_counts, 0);
    {
        var s: usize = 1;
        while (s <= ns) : (s += 1) bucket_counts[@intCast(level[s])] += 1;
    }
    var levels = try packedFromCounts(allocator, bucket_counts);
    errdefer levels.deinit(allocator);
    const bucket_fill = try tmp.alloc(usize, @as(usize, @intCast(maxlevel)) + 1);
    {
        var r: usize = 1;
        while (r <= maxlevel) : (r += 1) bucket_fill[r] = @intCast(levels.ptr[r]);
    }
    {
        var s: usize = 1;
        while (s <= ns) : (s += 1) {
            const b: usize = @intCast(level[s]);
            const w = bucket_fill[b];
            levels.data[w] = @intCast(s);
            bucket_fill[b] = w + 1;
        }
    }

    return .{
        .sn = sn,
        .setup = .{
            .firstcol = fc,
            .lastcol = lc,
            .extrows = extrows,
            .contrib = contrib,
            .levels = levels,
        },
        .super_parent = super_parent,
    };
}

/// Fast left-looking/multifrontal contributing setup: computes the same
/// `ContributingSetup` as `contributingSetup` (after `symbolicEx`) directly
/// from the matrix using the fast etree/column-count/supernodal-reach path,
/// avoiding materialization and sorting of the full sparse L pattern. The
/// descendant-contribution triples are derived from the external rows and
/// `col2super` exactly as in `contributingSetup`.
pub fn contributingSetupFast(
    allocator: std.mem.Allocator,
    mat: *const matrices.Mat,
    params: symbolic.SupernodeParams,
) !ContributingSetup {
    var fl = try childrenSetupFast(allocator, mat, params);
    errdefer fl.deinit(allocator);

    const ns = fl.sn.ns;
    const c2s = fl.sn.col2super;
    const extrows = fl.setup.extrows;

    var scratch_arena = std.heap.ArenaAllocator.init(allocator);
    defer scratch_arena.deinit();
    const tmp = scratch_arena.allocator();

    // Pass 1: count (d, target) triples per target supernode.
    const triple_counts = try tmp.alloc(u64, ns + 1);
    @memset(triple_counts, 0);
    {
        var d: usize = 1;
        while (d <= ns) : (d += 1) {
            const E = extrows.row(d);
            var i: usize = 0;
            while (i < E.len) {
                const target: Idx = c2s[@intCast(E[i])];
                var iend = i;
                while (iend + 1 < E.len and c2s[@intCast(E[iend + 1])] == target) {
                    iend += 1;
                }
                triple_counts[@intCast(target)] += 1;
                i = iend + 1;
            }
        }
    }
    const contrib_ptr = try allocator.alloc(Idx, ns + 2);
    errdefer allocator.free(contrib_ptr);
    contrib_ptr[0] = 0;
    contrib_ptr[1] = 1;
    {
        var j: usize = 1;
        while (j <= ns) : (j += 1) {
            contrib_ptr[j + 1] = contrib_ptr[j] + @as(Idx, @intCast(3 * triple_counts[j]));
        }
    }
    const ntriples = @as(usize, @intCast(contrib_ptr[ns + 1] - 1)) / 3;
    const contrib_data = try allocator.alloc(Idx, 3 * ntriples + 1);
    errdefer allocator.free(contrib_data);
    contrib_data[0] = 0;

    // Pass 2: fill triples grouped by target supernode.
    const fill = try tmp.alloc(usize, ns + 1);
    {
        var j: usize = 1;
        while (j <= ns) : (j += 1) fill[j] = @intCast(contrib_ptr[j]);
    }
    {
        var d: usize = 1;
        while (d <= ns) : (d += 1) {
            const E = extrows.row(d);
            var i: usize = 0;
            while (i < E.len) {
                const target: Idx = c2s[@intCast(E[i])];
                var iend = i;
                while (iend + 1 < E.len and c2s[@intCast(E[iend + 1])] == target) {
                    iend += 1;
                }
                const w = fill[@intCast(target)];
                contrib_data[w] = @intCast(d);
                contrib_data[w + 1] = @intCast(i + 1);
                contrib_data[w + 2] = @intCast(iend + 1);
                fill[@intCast(target)] = w + 3;
                i = iend + 1;
            }
        }
    }

    // Free the empty contrib produced by childrenSetupFast, the supernode
    // partition (only its col2super was needed for the triples), and the
    // right-looking-only parent array; callers of contributingSetup do not
    // consume them.
    fl.setup.contrib.deinit(allocator);
    fl.sn.deinit(allocator);
    allocator.free(fl.super_parent);
    fl.setup.contrib = .{ .data = contrib_data, .ptr = contrib_ptr };
    return fl.setup;
}

// ---------------------------------------------------------------------------
// Dump (all files 0-based; variable-length rows carry an offsets file)
// ---------------------------------------------------------------------------

const Buf = [1024]u8;

fn writeShifted(
    io: std.Io,
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    path: []const u8,
    src: []const Idx,
) !void {
    const tmp = try allocator.alloc(Idx, src.len);
    defer allocator.free(tmp);
    for (src, 0..) |v, i| tmp[i] = v - 1;
    try io_helpers.writeInts(Idx, io, dir, path, tmp);
}

/// Write the supernode/contributing structures to
/// `<dir>/<case>/super_<tag>.*` (0-based, little-endian words of the
/// configured index width, suffix `types.fileSuffix(Idx)`):
///
/// | file | length | contents |
/// |---|---|---|
/// | `fund_first` / `fund_last` | nfund | fundamental boundaries |
/// | `fund_col2super` | n | column -> fundamental supernode |
/// | `super_first` / `super_last` | ns | amalgamated boundaries |
/// | `col2super` | n | column -> amalgamated supernode |
/// | `firstcol` / `lastcol` | ns | contributing-setup boundaries |
/// | `extrows.ptr` | ns+1 | row offsets (0-based) into `extrows.data` |
/// | `extrows.data` | total | sorted external rows |
/// | `contrib.ptr` | ns+1 | element offsets (0-based; 3 per triple) into `contrib.data` |
/// | `contrib.data` | 3*ntriples | `(d-1, a-1, b-1)` triples |
/// | `levels.ptr` | maxlevel+1 | bucket offsets (0-based) into `levels.data` |
/// | `levels.data` | ns | supernodes, grouped by level (bucket r = level r+1) |
pub fn dumpSuper(
    sn: *const symbolic.Supernodes,
    setup: *const ContributingSetup,
    io: std.Io,
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    case: []const u8,
    tag: []const u8,
) !void {
    const n = @as(usize, @intCast(sn.n));
    const nf = sn.nfund;
    const ns = sn.ns;
    var pb: Buf = undefined;
    try dir.createDirPath(io, case);

    const isuf = types.fileSuffix(Idx);
    try writeShifted(io, allocator, dir, try std.fmt.bufPrint(&pb, "{s}/super_{s}.fund_first.{s}", .{ case, tag, isuf }), sn.fund_first[1 .. nf + 1]);
    try writeShifted(io, allocator, dir, try std.fmt.bufPrint(&pb, "{s}/super_{s}.fund_last.{s}", .{ case, tag, isuf }), sn.fund_last[1 .. nf + 1]);
    try writeShifted(io, allocator, dir, try std.fmt.bufPrint(&pb, "{s}/super_{s}.fund_col2super.{s}", .{ case, tag, isuf }), sn.fund_col2super[1 .. n + 1]);
    try writeShifted(io, allocator, dir, try std.fmt.bufPrint(&pb, "{s}/super_{s}.super_first.{s}", .{ case, tag, isuf }), sn.super_first[1 .. ns + 1]);
    try writeShifted(io, allocator, dir, try std.fmt.bufPrint(&pb, "{s}/super_{s}.super_last.{s}", .{ case, tag, isuf }), sn.super_last[1 .. ns + 1]);
    try writeShifted(io, allocator, dir, try std.fmt.bufPrint(&pb, "{s}/super_{s}.col2super.{s}", .{ case, tag, isuf }), sn.col2super[1 .. n + 1]);
    try writeShifted(io, allocator, dir, try std.fmt.bufPrint(&pb, "{s}/super_{s}.firstcol.{s}", .{ case, tag, isuf }), setup.firstcol[1 .. ns + 1]);
    try writeShifted(io, allocator, dir, try std.fmt.bufPrint(&pb, "{s}/super_{s}.lastcol.{s}", .{ case, tag, isuf }), setup.lastcol[1 .. ns + 1]);
    try writeShifted(io, allocator, dir, try std.fmt.bufPrint(&pb, "{s}/super_{s}.extrows.ptr.{s}", .{ case, tag, isuf }), setup.extrows.ptr[1 .. ns + 2]);
    try writeShifted(io, allocator, dir, try std.fmt.bufPrint(&pb, "{s}/super_{s}.extrows.data.{s}", .{ case, tag, isuf }), setup.extrows.data[1..]);
    try writeShifted(io, allocator, dir, try std.fmt.bufPrint(&pb, "{s}/super_{s}.contrib.ptr.{s}", .{ case, tag, isuf }), setup.contrib.ptr[1 .. ns + 2]);
    try writeShifted(io, allocator, dir, try std.fmt.bufPrint(&pb, "{s}/super_{s}.contrib.data.{s}", .{ case, tag, isuf }), setup.contrib.data[1..]);
    const maxlevel = setup.levels.rowCount();
    try writeShifted(io, allocator, dir, try std.fmt.bufPrint(&pb, "{s}/super_{s}.levels.ptr.{s}", .{ case, tag, isuf }), setup.levels.ptr[1 .. maxlevel + 2]);
    try writeShifted(io, allocator, dir, try std.fmt.bufPrint(&pb, "{s}/super_{s}.levels.data.{s}", .{ case, tag, isuf }), setup.levels.data[1..]);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

/// Symmetric tridiagonal n=4 with diagonal 2 and off-diagonals -1 (full CSC).
fn buildTridiag4(allocator: std.mem.Allocator) !matrices.Mat {
    const colptr = try allocator.alloc(Idx, 5);
    errdefer allocator.free(colptr);
    const rowval = try allocator.alloc(Idx, 10);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(types.Real, 10);
    errdefer allocator.free(nzval);
    @memcpy(colptr, &[_]Idx{ 1, 3, 6, 9, 11 });
    @memcpy(rowval, &[_]Idx{ 1, 2, 1, 2, 3, 2, 3, 4, 3, 4 });
    @memcpy(nzval, &[_]types.Real{ 2, -1, -1, 2, -1, -1, 2, -1, -1, 2 });
    return .{ .dim = 0, .N = 0, .n = 4, .nnz = 10, .colptr = colptr, .rowval = rowval, .nzval = nzval };
}

fn expectIds(got: []const Idx, want: []const Idx) !void {
    try testing.expectEqual(want.len, got.len);
    for (got, want) |g, w| try testing.expectEqual(w, g);
}

fn expectPackedRows(p: *const Packed, want: []const []const Idx) !void {
    try testing.expectEqual(want.len, p.rowCount());
    for (want, 0..) |w, j0| {
        const got = p.row(j0 + 1);
        try testing.expectEqual(w.len, got.len);
        for (got, w) |g, e| try testing.expectEqual(e, g);
    }
}

/// Structural invariants shared by every contributing setup: partitions are
/// contiguous and ordered, external rows are sorted and outside the block,
/// `contrib[j]` triples slice the right descendants and tile their external
/// rows, and levels follow the assembly tree.
fn expectContributionInvariants(
    sym: *const symbolic.Symbolic,
    sn: *const symbolic.Supernodes,
    setup: *const ContributingSetup,
) !void {
    const n = @as(usize, @intCast(sn.n));
    const ns = sn.ns;

    try testing.expectEqual(@as(Idx, 1), sn.super_first[1]);
    try testing.expectEqual(@as(Idx, @intCast(n)), sn.super_last[ns]);
    try testing.expectEqual(sn.fund_first[1], sn.super_first[1]);
    try testing.expectEqual(sn.fund_last[sn.nfund], sn.super_last[ns]);
    var s: usize = 1;
    while (s < ns) : (s += 1) {
        try testing.expectEqual(sn.super_last[s] + 1, sn.super_first[s + 1]);
    }
    // col2super agrees with the boundaries and is nondecreasing.
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        try testing.expect(sn.col2super[j] >= 1 and sn.col2super[j] <= ns);
        if (j > 1) try testing.expect(sn.col2super[j] >= sn.col2super[j - 1]);
    }
    // Fundamental boundaries refine the amalgamated ones.
    var f: usize = 1;
    while (f <= sn.nfund) : (f += 1) {
        try testing.expectEqual(
            sn.col2super[@intCast(sn.fund_first[f])],
            sn.col2super[@intCast(sn.fund_last[f])],
        );
    }

    // External rows: sorted, strictly greater than lastcol.
    s = 1;
    while (s <= ns) : (s += 1) {
        const E = setup.extrows.row(s);
        var t: usize = 0;
        while (t < E.len) : (t += 1) {
            try testing.expect(E[t] > setup.lastcol[s]);
            try testing.expect(E[t] <= n);
            if (t > 0) try testing.expect(E[t] > E[t - 1]);
        }
    }

    // `contrib[j]` triples: (a, b) is a valid slice of extrows[d], every row in
    // it belongs to target supernode j, and for each descendant d the slices
    // over increasing target j tile extrows[d] exactly (disjoint, ordered).
    j = 1;
    while (j <= ns) : (j += 1) {
        const triples = setup.contrib.row(j);
        try testing.expectEqual(@as(usize, 0), triples.len % 3);
        var t: usize = 0;
        while (t < triples.len) : (t += 3) {
            const desc = triples[t];
            const a = triples[t + 1];
            const b = triples[t + 2];
            try testing.expect(desc >= 1 and desc <= ns);
            const E = setup.extrows.row(@intCast(desc));
            try testing.expect(a >= 1 and a <= b and b <= E.len);
            var u: usize = @intCast(a);
            while (u <= b) : (u += 1) {
                try testing.expectEqual(@as(Idx, @intCast(j)), sn.col2super[@intCast(E[u - 1])]);
            }
        }
    }
    var d: usize = 1;
    while (d <= ns) : (d += 1) {
        const E = setup.extrows.row(d);
        if (E.len == 0) continue;
        var next: Idx = 1;
        j = 1;
        while (j <= ns) : (j += 1) {
            const triples = setup.contrib.row(j);
            var t: usize = 0;
            while (t < triples.len) : (t += 3) {
                if (triples[t] != d) continue;
                try testing.expectEqual(next, triples[t + 1]);
                next = triples[t + 2] + 1;
            }
        }
        try testing.expectEqual(@as(Idx, @intCast(E.len + 1)), next);
    }

    // Levels: bucket r (1-based) holds level-r supernodes, one bucket per
    // level, every supernode once, and parents strictly later than children.
    var total: u64 = 0;
    var r: usize = 1;
    while (r <= setup.levels.rowCount()) : (r += 1) {
        const bucket = setup.levels.row(r);
        total += bucket.len;
        var t: usize = 0;
        while (t < bucket.len) : (t += 1) {
            try testing.expect(bucket[t] >= 1 and bucket[t] <= ns);
            if (t > 0) try testing.expect(bucket[t] > bucket[t - 1]);
        }
    }
    try testing.expectEqual(@as(u64, ns), total);
    j = 1;
    while (j <= ns) : (j += 1) {
        const pcol = sym.parent[@intCast(setup.lastcol[j])];
        if (pcol == 0) continue;
        const psup: usize = @intCast(sn.col2super[@intCast(pcol)]);
        try testing.expect(psup > j); // assembly tree is topologically ordered
    }
}

test "supernodal: tridiag 4x4 fundamental/amalgamated/relaxed exact" {
    const allocator = testing.allocator;
    var m = try buildTridiag4(allocator);
    defer m.deinit(allocator);

    const cases = [_]symbolic.SupernodeParams{
        .{ .supernode_min = 1, .relax = false, .relax_fill = 0.5 },
        .{ .supernode_min = 16, .relax = false, .relax_fill = 0.5 },
        .{ .supernode_min = 3, .relax = false, .relax_fill = 0.5 },
        .{ .supernode_min = 16, .relax = true, .relax_fill = 0.5 },
    };
    for (cases) |params| {
        var ex = try symbolic.symbolicEx(allocator, &m, params);
        defer ex.deinit(allocator);
        const sn = &ex.super;

        // Julia ground truth (data/p2a_expected.txt).
        if (params.relax) {
            try expectIds(sn.fund_first[1 .. sn.nfund + 1], &[_]Idx{1});
            try expectIds(sn.fund_last[1 .. sn.nfund + 1], &[_]Idx{4});
            try expectIds(sn.fund_col2super[1 .. m.n + 1], &[_]Idx{ 1, 1, 1, 1 });
            try expectIds(sn.super_first[1 .. sn.ns + 1], &[_]Idx{1});
            try expectIds(sn.super_last[1 .. sn.ns + 1], &[_]Idx{4});
        } else {
            try expectIds(sn.fund_first[1 .. sn.nfund + 1], &[_]Idx{ 1, 2, 3 });
            try expectIds(sn.fund_last[1 .. sn.nfund + 1], &[_]Idx{ 1, 2, 4 });
            try expectIds(sn.fund_col2super[1 .. m.n + 1], &[_]Idx{ 1, 2, 3, 3 });
            if (params.supernode_min <= 1) {
                try expectIds(sn.super_first[1 .. sn.ns + 1], &[_]Idx{ 1, 2, 3 });
                try expectIds(sn.super_last[1 .. sn.ns + 1], &[_]Idx{ 1, 2, 4 });
            } else {
                try expectIds(sn.super_first[1 .. sn.ns + 1], &[_]Idx{1});
                try expectIds(sn.super_last[1 .. sn.ns + 1], &[_]Idx{4});
            }
        }

        var setup = try contributingSetup(
            allocator,
            &ex.sym,
            sn.ns,
            sn.super_first[0 .. sn.ns + 1],
            sn.super_last[0 .. sn.ns + 1],
            sn.col2super,
        );
        defer setup.deinit(allocator);

        if (params.supernode_min <= 1 and !params.relax) {
            try expectPackedRows(&setup.extrows, &[_][]const Idx{ &[_]Idx{2}, &[_]Idx{3}, &[_]Idx{} });
            try expectPackedRows(&setup.contrib, &[_][]const Idx{
                &[_]Idx{},
                &[_]Idx{ 1, 1, 1 },
                &[_]Idx{ 2, 1, 1 },
            });
            try expectPackedRows(&setup.levels, &[_][]const Idx{ &[_]Idx{1}, &[_]Idx{2}, &[_]Idx{3} });
        } else {
            try expectPackedRows(&setup.extrows, &[_][]const Idx{&[_]Idx{}});
            try expectPackedRows(&setup.contrib, &[_][]const Idx{&[_]Idx{}});
            try expectPackedRows(&setup.levels, &[_][]const Idx{&[_]Idx{1}});
        }
        try expectContributionInvariants(&ex.sym, sn, &setup);
    }
}

test "supernodal: lap2d 4x4 (n=16) super arrays and invariants" {
    const allocator = testing.allocator;
    var m = try matrices.buildLap2d(allocator, 4); // 4x4 grid, n = 16
    defer m.deinit(allocator);

    // Fundamental only (supernode_min=1). Ground truth: Julia laplacian2d(4).
    {
        var ex = try symbolic.symbolicEx(allocator, &m, .{ .supernode_min = 1 });
        defer ex.deinit(allocator);
        const sn = &ex.super;
        try expectIds(sn.fund_first[1 .. sn.nfund + 1], &[_]Idx{
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
        });
        try expectIds(sn.fund_last[1 .. sn.nfund + 1], &[_]Idx{
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16,
        });
        try expectIds(sn.fund_col2super[1 .. m.n + 1], &[_]Idx{
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12, 12, 12, 12,
        });
        var setup = try contributingSetup(
            allocator,
            &ex.sym,
            sn.ns,
            sn.super_first[0 .. sn.ns + 1],
            sn.super_last[0 .. sn.ns + 1],
            sn.col2super,
        );
        defer setup.deinit(allocator);
        try expectPackedRows(&setup.extrows, &[_][]const Idx{
            &[_]Idx{ 2, 5 },
            &[_]Idx{ 3, 5, 6 },
            &[_]Idx{ 4, 5, 6, 7 },
            &[_]Idx{ 5, 6, 7, 8 },
            &[_]Idx{ 6, 7, 8, 9 },
            &[_]Idx{ 7, 8, 9, 10 },
            &[_]Idx{ 8, 9, 10, 11 },
            &[_]Idx{ 9, 10, 11, 12 },
            &[_]Idx{ 10, 11, 12, 13 },
            &[_]Idx{ 11, 12, 13, 14 },
            &[_]Idx{ 12, 13, 14, 15 },
            &[_]Idx{},
        });
        try expectPackedRows(&setup.contrib, &[_][]const Idx{
            &[_]Idx{},
            &[_]Idx{ 1, 1, 1 },
            &[_]Idx{ 2, 1, 1 },
            &[_]Idx{ 3, 1, 1 },
            &[_]Idx{ 1, 2, 2, 2, 2, 2, 3, 2, 2, 4, 1, 1 },
            &[_]Idx{ 2, 3, 3, 3, 3, 3, 4, 2, 2, 5, 1, 1 },
            &[_]Idx{ 3, 4, 4, 4, 3, 3, 5, 2, 2, 6, 1, 1 },
            &[_]Idx{ 4, 4, 4, 5, 3, 3, 6, 2, 2, 7, 1, 1 },
            &[_]Idx{ 5, 4, 4, 6, 3, 3, 7, 2, 2, 8, 1, 1 },
            &[_]Idx{ 6, 4, 4, 7, 3, 3, 8, 2, 2, 9, 1, 1 },
            &[_]Idx{ 7, 4, 4, 8, 3, 3, 9, 2, 2, 10, 1, 1 },
            &[_]Idx{ 8, 4, 4, 9, 3, 4, 10, 2, 4, 11, 1, 4 },
        });
        try expectContributionInvariants(&ex.sym, sn, &setup);
    }

    // Amalgamation to width 8: two supernodes, one cross-block contribution.
    {
        var ex = try symbolic.symbolicEx(allocator, &m, .{ .supernode_min = 8 });
        defer ex.deinit(allocator);
        const sn = &ex.super;
        try expectIds(sn.super_first[1 .. sn.ns + 1], &[_]Idx{ 1, 9 });
        try expectIds(sn.super_last[1 .. sn.ns + 1], &[_]Idx{ 8, 16 });
        var setup = try contributingSetup(
            allocator,
            &ex.sym,
            sn.ns,
            sn.super_first[0 .. sn.ns + 1],
            sn.super_last[0 .. sn.ns + 1],
            sn.col2super,
        );
        defer setup.deinit(allocator);
        try expectPackedRows(&setup.extrows, &[_][]const Idx{
            &[_]Idx{ 9, 10, 11, 12 },
            &[_]Idx{},
        });
        try expectPackedRows(&setup.contrib, &[_][]const Idx{
            &[_]Idx{},
            &[_]Idx{ 1, 1, 4 },
        });
        try expectPackedRows(&setup.levels, &[_][]const Idx{ &[_]Idx{1}, &[_]Idx{2} });
        try expectContributionInvariants(&ex.sym, sn, &setup);
    }

    // Default width 16: one supernode with no external rows.
    {
        var ex = try symbolic.symbolicEx(allocator, &m, .{ .supernode_min = 16 });
        defer ex.deinit(allocator);
        const sn = &ex.super;
        try expectIds(sn.super_first[1 .. sn.ns + 1], &[_]Idx{1});
        try expectIds(sn.super_last[1 .. sn.ns + 1], &[_]Idx{16});
        var setup = try contributingSetup(
            allocator,
            &ex.sym,
            sn.ns,
            sn.super_first[0 .. sn.ns + 1],
            sn.super_last[0 .. sn.ns + 1],
            sn.col2super,
        );
        defer setup.deinit(allocator);
        try expectPackedRows(&setup.extrows, &[_][]const Idx{&[_]Idx{}});
        try expectPackedRows(&setup.contrib, &[_][]const Idx{&[_]Idx{}});
        try expectPackedRows(&setup.levels, &[_][]const Idx{&[_]Idx{1}});
        try expectContributionInvariants(&ex.sym, sn, &setup);
    }

    // Relaxed detection: relax_fill=0.5 gives 1+15, fill=0.3 merges all 16.
    {
        var ex = try symbolic.symbolicEx(allocator, &m, .{
            .supernode_min = 16,
            .relax = true,
            .relax_fill = 0.5,
        });
        defer ex.deinit(allocator);
        try expectIds(ex.super.fund_first[1 .. ex.super.nfund + 1], &[_]Idx{ 1, 16 });
        try expectIds(ex.super.fund_last[1 .. ex.super.nfund + 1], &[_]Idx{ 15, 16 });
        var setup = try contributingSetup(
            allocator,
            &ex.sym,
            ex.super.ns,
            ex.super.super_first[0 .. ex.super.ns + 1],
            ex.super.super_last[0 .. ex.super.ns + 1],
            ex.super.col2super,
        );
        defer setup.deinit(allocator);
        try expectContributionInvariants(&ex.sym, &ex.super, &setup);

        var ex2 = try symbolic.symbolicEx(allocator, &m, .{
            .supernode_min = 16,
            .relax = true,
            .relax_fill = 0.3,
        });
        defer ex2.deinit(allocator);
        try expectIds(ex2.super.fund_first[1 .. ex2.super.nfund + 1], &[_]Idx{1});
        try expectIds(ex2.super.fund_last[1 .. ex2.super.nfund + 1], &[_]Idx{16});
    }
}

test "supernodal: contributingSetupFast matches contributingSetup" {
    const allocator = testing.allocator;
    const P = struct {
        fn equal(a: *const Packed, b: *const Packed) !void {
            try testing.expectEqualSlices(Idx, a.ptr, b.ptr);
            try testing.expectEqualSlices(Idx, a.data, b.data);
        }
    };
    const Case = struct { kind: matrices.Kind, N: u64, params: symbolic.SupernodeParams };
    const cases = [_]Case{
        .{ .kind = .lap2d, .N = 4, .params = .{ .supernode_min = 1 } },
        .{ .kind = .lap2d, .N = 4, .params = .{ .supernode_min = 16 } },
        .{ .kind = .lap2d, .N = 4, .params = .{ .supernode_min = 16, .relax = true, .relax_fill = 0.5 } },
        .{ .kind = .lap3d, .N = 4, .params = .{ .supernode_min = 16 } },
        .{ .kind = .lap3d, .N = 4, .params = .{ .supernode_min = 8, .relax = true, .relax_fill = 0.5 } },
        .{ .kind = .arrow, .N = 64, .params = .{ .supernode_min = 16 } },
        .{ .kind = .randspd, .N = 64, .params = .{ .supernode_min = 8, .relax = true, .relax_fill = 0.3 } },
    };
    for (cases) |c| {
        var m = try matrices.build(allocator, c.kind, c.N);
        defer m.deinit(allocator);
        var ex = try symbolic.symbolicEx(allocator, &m, c.params);
        defer ex.deinit(allocator);
        const sn = &ex.super;
        var slow = try contributingSetup(
            allocator,
            &ex.sym,
            sn.ns,
            sn.super_first[0 .. sn.ns + 1],
            sn.super_last[0 .. sn.ns + 1],
            sn.col2super,
        );
        defer slow.deinit(allocator);
        var fast = try contributingSetupFast(allocator, &m, c.params);
        defer fast.deinit(allocator);
        try testing.expectEqual(sn.ns, fast.firstcol.len - 1);
        try testing.expectEqualSlices(Idx, slow.firstcol, fast.firstcol);
        try testing.expectEqualSlices(Idx, slow.lastcol, fast.lastcol);
        try P.equal(&slow.extrows, &fast.extrows);
        try P.equal(&slow.contrib, &fast.contrib);
        try P.equal(&slow.levels, &fast.levels);
    }
}
