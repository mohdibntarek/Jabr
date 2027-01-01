const std = @import("std");
const matrices = @import("matrices.zig");
const types = @import("types.zig");
const supernodal = @import("supernodal.zig");
const lu_structured = @import("lu_structured.zig");

const Index = types.Index;
const ca = std.heap.c_allocator;

pub const Prepared = struct {
    colptr: []Index,
    rowval: []Index,
    gather: []u32,

    pub fn deinit(self: *Prepared) void {
        if (self.colptr.len != 0) ca.free(self.colptr);
        if (self.rowval.len != 0) ca.free(self.rowval);
        if (self.gather.len != 0) ca.free(self.gather);
        self.* = undefined;
    }

    fn byteLen(self: *const Prepared) usize {
        return (self.colptr.len + self.rowval.len) * @sizeOf(Index) +
            self.gather.len * @sizeOf(u32);
    }
};

const PreparedPair = struct { r: Index, s: u32 };

fn pairLess(_: void, a: PreparedPair, b: PreparedPair) bool {
    return a.r < b.r;
}

/// Build the canonical sorted permuted pattern A[p,p] and the gather map from
/// each permuted entry back to its source nzval position.
pub fn buildPreparedPerm(
    allocator: std.mem.Allocator,
    full: *const matrices.Mat,
    p: []const Index,
) !?Prepared {
    const n: usize = std.math.cast(usize, full.n) orelse return null;
    const nnz: usize = std.math.cast(usize, full.nnz) orelse return null;
    if (n == 0 or p.len != n + 1 or full.colptr.len != n + 1 or nnz > std.math.maxInt(u32)) return null;
    const ip = try allocator.alloc(Index, n + 1);
    defer allocator.free(ip);
    @memset(ip, 0);
    var identity = true;
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const old = p[j];
        if (old < 1 or old > @as(Index, @intCast(n)) or ip[@intCast(old)] != 0) return null;
        if (old != @as(Index, @intCast(j))) identity = false;
        ip[@intCast(old)] = @intCast(j);
    }
    if (identity) return null;
    const colptr = try allocator.alloc(Index, n + 1);
    errdefer allocator.free(colptr);
    const rowval = try allocator.alloc(Index, nnz);
    errdefer allocator.free(rowval);
    const gather = try allocator.alloc(u32, nnz);
    errdefer allocator.free(gather);
    colptr[0] = 1;
    var pos: usize = 1;
    var max_len: usize = 0;
    j = 1;
    while (j <= n) : (j += 1) {
        const oldc: usize = @intCast(p[j]);
        const p0: usize = @intCast(full.colptr[oldc - 1] - 1);
        const p1: usize = @intCast(full.colptr[oldc] - 1);
        const len = p1 - p0;
        if (len > max_len) max_len = len;
        pos += len;
        colptr[j] = @intCast(pos);
    }
    if (pos - 1 != nnz) return null;
    const pairs = try allocator.alloc(PreparedPair, max_len);
    defer allocator.free(pairs);
    j = 1;
    while (j <= n) : (j += 1) {
        const oldc: usize = @intCast(p[j]);
        const p0: usize = @intCast(full.colptr[oldc - 1] - 1);
        const p1: usize = @intCast(full.colptr[oldc] - 1);
        const len = p1 - p0;
        var q: usize = p0;
        var t: usize = 0;
        while (q < p1) : (q += 1) {
            pairs[t] = .{ .r = ip[@intCast(full.rowval[q])], .s = @intCast(q) };
            t += 1;
        }
        if (len <= 64) {
            var a: usize = 1;
            while (a < len) : (a += 1) {
                const key = pairs[a];
                var b = a;
                while (b > 0 and pairs[b - 1].r > key.r) : (b -= 1) pairs[b] = pairs[b - 1];
                pairs[b] = key;
            }
        } else {
            std.mem.sort(PreparedPair, pairs[0..len], {}, pairLess);
        }
        const dst0: usize = @intCast(colptr[j - 1] - 1);
        t = 0;
        while (t < len) : (t += 1) {
            rowval[dst0 + t] = pairs[t].r;
            gather[dst0 + t] = pairs[t].s;
        }
    }
    return .{ .colptr = colptr, .rowval = rowval, .gather = gather };
}

pub const Entry = struct {
    n: usize,
    nnz: usize,
    pattern_hash: u64,
    colptr: []Index,
    rowval: []Index,
    p: []Index,
    identity: bool,
    prepared: ?Prepared,
    right: supernodal.RightlookingSetup,
    plan: supernodal.FusedUpdatePlan,
    refs: usize = 1,

    pub fn byteLen(self: *const Entry) usize {
        var b: usize = @sizeOf(Entry) +
            (self.colptr.len + self.rowval.len + self.p.len) * @sizeOf(Index) +
            self.plan.byteLen();
        if (self.prepared) |prep| b += prep.byteLen();
        b += (self.right.super_parent.len +
            self.right.sn.fund_first.len + self.right.sn.fund_last.len +
            self.right.sn.fund_col2super.len + self.right.sn.super_first.len +
            self.right.sn.super_last.len + self.right.sn.col2super.len +
            self.right.setup.firstcol.len + self.right.setup.lastcol.len +
            self.right.setup.extrows.data.len + self.right.setup.extrows.ptr.len +
            self.right.setup.contrib.data.len + self.right.setup.contrib.ptr.len +
            self.right.setup.levels.data.len + self.right.setup.levels.ptr.len) * @sizeOf(Index);
        return b;
    }

    pub fn deinit(self: *Entry) void {
        if (self.colptr.len != 0) ca.free(self.colptr);
        if (self.rowval.len != 0) ca.free(self.rowval);
        if (self.p.len != 0) ca.free(self.p);
        if (self.prepared) |*prep| prep.deinit();
        self.right.deinit(ca);
        self.plan.deinit(ca);
        ca.destroy(self);
    }
};

fn patternHash(mat: *const matrices.Mat) u64 {
    var h = std.hash.Wyhash.init(0x243f6a8885a308d3);
    h.update(std.mem.sliceAsBytes(mat.colptr));
    h.update(std.mem.sliceAsBytes(mat.rowval));
    h.update(std.mem.asBytes(&mat.n));
    h.update(std.mem.asBytes(&mat.nnz));
    return h.final();
}

pub fn create(
    base: *const matrices.Mat,
    p_in: []const Index,
    prepared_in: ?Prepared,
    right_in: supernodal.RightlookingSetup,
    plan_in: supernodal.FusedUpdatePlan,
) !*Entry {
    const n: usize = @intCast(base.n);
    const nnz: usize = @intCast(base.nnz);
    var identity = true;
    if (p_in.len == n + 1) {
        var jj: usize = 1;
        while (jj <= n) : (jj += 1) {
            if (p_in[jj] != @as(Index, @intCast(jj))) {
                identity = false;
                break;
            }
        }
    } else {
        identity = false;
    }
    const colptr = try ca.dupe(Index, base.colptr);
    errdefer ca.free(colptr);
    const rowval = try ca.dupe(Index, base.rowval);
    errdefer ca.free(rowval);
    const p = try ca.dupe(Index, p_in);
    errdefer ca.free(p);
    const entry = try ca.create(Entry);
    entry.* = .{
        .n = n,
        .nnz = nnz,
        .pattern_hash = patternHash(base),
        .colptr = colptr,
        .rowval = rowval,
        .p = p,
        .identity = identity,
        .prepared = prepared_in,
        .right = right_in,
        .plan = plan_in,
        .refs = 1,
    };
    return entry;
}

const cache_slots = 8;
const cache_max_bytes: usize = 64 * 1024 * 1024;
const cache_max_entry_bytes: usize = 16 * 1024 * 1024;
var cache: [cache_slots]?*Entry = .{ null, null, null, null, null, null, null, null };
var cache_next: usize = 0;
var cache_bytes: usize = 0;
var cache_lock: std.atomic.Mutex = .unlocked;

fn lock() void {
    while (!cache_lock.tryLock()) std.atomic.spinLoopHint();
}

fn matches(e: *const Entry, base: *const matrices.Mat, hash: u64) bool {
    const n: usize = @intCast(base.n);
    const nnz: usize = @intCast(base.nnz);
    if (e.n != n or e.nnz != nnz or e.pattern_hash != hash) return false;
    if (e.colptr.len != base.colptr.len or e.rowval.len != base.rowval.len) return false;
    if (!std.mem.eql(Index, e.colptr, base.colptr)) return false;
    if (!std.mem.eql(Index, e.rowval, base.rowval)) return false;
    return true;
}

pub fn lookup(base: *const matrices.Mat) ?*Entry {
    const hash = patternHash(base);
    lock();
    defer cache_lock.unlock();
    for (cache) |maybe| {
        const e = maybe orelse continue;
        if (!matches(e, base, hash)) continue;
        e.refs += 1;
        return e;
    }
    return null;
}

pub fn release(entry: *Entry) void {
    lock();
    entry.refs -= 1;
    const do_free = entry.refs == 0;
    cache_lock.unlock();
    if (do_free) entry.deinit();
}

pub fn insert(entry: *Entry) void {
    const new_bytes = entry.byteLen();
    if (new_bytes > cache_max_entry_bytes) return;
    const hash = entry.pattern_hash;
    var evicted: [cache_slots]?*Entry = .{ null, null, null, null, null, null, null, null };
    var nevicted: usize = 0;
    lock();
    for (cache) |maybe| {
        const e = maybe orelse continue;
        if (e.n == entry.n and e.nnz == entry.nnz and e.pattern_hash == hash) {
            cache_lock.unlock();
            return;
        }
    }
    const slot = cache_next;
    cache_next = (slot + 1) % cache_slots;
    if (cache[slot]) |old| {
        cache_bytes -= old.byteLen();
        cache[slot] = null;
        old.refs -= 1;
        if (old.refs == 0) {
            evicted[nevicted] = old;
            nevicted += 1;
        }
    }
    var probe: usize = 0;
    while (cache_bytes + new_bytes > cache_max_bytes and probe < cache_slots) : (probe += 1) {
        const s = (cache_next + probe) % cache_slots;
        if (cache[s]) |old| {
            cache_bytes -= old.byteLen();
            cache[s] = null;
            old.refs -= 1;
            if (old.refs == 0) {
                evicted[nevicted] = old;
                nevicted += 1;
            }
        }
    }
    if (cache_bytes + new_bytes <= cache_max_bytes) {
        entry.refs += 1;
        cache[slot] = entry;
        cache_bytes += new_bytes;
    }
    cache_lock.unlock();
    for (evicted[0..nevicted]) |maybe| {
        if (maybe) |e| e.deinit();
    }
}

pub const PreparedColumns = struct {
    colptr: []Index,
    rowval: []Index,
    gather: []u32,

    pub fn deinit(self: *PreparedColumns) void {
        if (self.colptr.len != 0) ca.free(self.colptr);
        if (self.rowval.len != 0) ca.free(self.rowval);
        if (self.gather.len != 0) ca.free(self.gather);
        self.* = undefined;
    }
};

fn prepareColumns(base: *const matrices.Mat, q: []const Index) !PreparedColumns {
    const n: usize = @intCast(base.n);
    const nnz: usize = @intCast(base.nnz);
    if (q.len != n + 1 or base.colptr.len != n + 1 or nnz > std.math.maxInt(u32))
        return error.BadPermutation;
    const colptr = try ca.alloc(Index, n + 1);
    errdefer ca.free(colptr);
    const rowval = try ca.alloc(Index, nnz);
    errdefer ca.free(rowval);
    const gather = try ca.alloc(u32, nnz);
    errdefer ca.free(gather);
    colptr[0] = 1;
    var pos: usize = 1;
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const old = q[j];
        if (old < 1 or old > @as(Index, @intCast(n))) return error.BadPermutation;
        const oldc: usize = @intCast(old);
        const p0: usize = @intCast(base.colptr[oldc - 1] - 1);
        const p1: usize = @intCast(base.colptr[oldc] - 1);
        if (p1 < p0 or p1 > nnz) return error.BadPermutation;
        pos += p1 - p0;
        colptr[j] = @intCast(pos);
    }
    if (pos - 1 != nnz) return error.BadPermutation;
    j = 1;
    while (j <= n) : (j += 1) {
        const oldc: usize = @intCast(q[j]);
        const p0: usize = @intCast(base.colptr[oldc - 1] - 1);
        const p1: usize = @intCast(base.colptr[oldc] - 1);
        const dst0: usize = @intCast(colptr[j - 1] - 1);
        var p = p0;
        var t: usize = 0;
        while (p < p1) : (p += 1) {
            rowval[dst0 + t] = base.rowval[p];
            gather[dst0 + t] = @intCast(p);
            t += 1;
        }
    }
    return .{ .colptr = colptr, .rowval = rowval, .gather = gather };
}

fn permIsIdentity(q: []const Index, n: usize) bool {
    if (q.len != n + 1) return false;
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        if (q[j] != @as(Index, @intCast(j))) return false;
    }
    return true;
}

pub const KluAnalysis = struct {
    p: []Index = &.{},
    q: []Index = &.{},
    blk_start: []Index = &.{},
    blkiq: [][]Index = &.{},
    nblocks: usize = 0,

    pub fn deinit(self: *KluAnalysis) void {
        if (self.p.len != 0) ca.free(self.p);
        if (self.q.len != 0) ca.free(self.q);
        if (self.blk_start.len != 0) ca.free(self.blk_start);
        for (self.blkiq) |x| {
            if (x.len != 0) ca.free(x);
        }
        if (self.blkiq.len != 0) ca.free(self.blkiq);
        self.* = .{};
    }
};

pub fn buildKluAnalysis(base: *const matrices.Mat) !KluAnalysis {
    var bt = try lu_structured.btf(ca, base);
    var moved = false;
    defer if (!moved) bt.deinit(ca);
    var bperm = try lu_structured.permuteRowsCols(ca, base, bt.p, bt.q);
    defer bperm.deinit(ca);
    const blkiq = try lu_structured.kluBlockAmd(ca, &bperm, bt.blk_start);
    errdefer {
        for (blkiq) |x| ca.free(x);
        ca.free(blkiq);
    }
    const out = KluAnalysis{
        .p = bt.p,
        .q = bt.q,
        .blk_start = bt.blk_start,
        .blkiq = blkiq,
        .nblocks = bt.nblocks,
    };
    moved = true;
    return out;
}

fn buildInversePermEntry(q: []const Index, n: usize) ![]Index {
    if (q.len != n + 1) return error.BadPermutation;
    const iq = try ca.alloc(Index, n + 1);
    errdefer ca.free(iq);
    @memset(iq, 0);
    var j: usize = 1;
    while (j <= n) : (j += 1) {
        const v = q[j];
        if (v < 1 or v > @as(Index, @intCast(n))) return error.BadPermutation;
        const vi: usize = @intCast(v);
        if (iq[vi] != 0) return error.BadPermutation;
        iq[vi] = @intCast(j);
    }
    return iq;
}

pub const PermEntry = struct {
    n: usize,
    nnz: usize,
    pattern_hash: u64,
    colptr: []Index,
    rowval: []Index,
    q: []Index,
    iq: []Index = &.{},
    identity: bool = false,
    prepared: ?PreparedColumns = null,
    method: u8 = 0,
    natfill: usize = 0,
    zero_diag: bool = false,
    klu: ?KluAnalysis = null,
    refs: usize = 1,

    fn deinit(self: *PermEntry) void {
        if (self.colptr.len != 0) ca.free(self.colptr);
        if (self.rowval.len != 0) ca.free(self.rowval);
        if (self.q.len != 0) ca.free(self.q);
        if (self.iq.len != 0) ca.free(self.iq);
        if (self.prepared) |*p| p.deinit();
        if (self.klu) |*k| k.deinit();
        ca.destroy(self);
    }
};

const perm_cache_slots = 4;
var perm_cache: [perm_cache_slots]?*PermEntry = .{ null, null, null, null };
var perm_cache_next: usize = 0;
var perm_cache_lock: std.atomic.Mutex = .unlocked;

fn permLock() void {
    while (!perm_cache_lock.tryLock()) std.atomic.spinLoopHint();
}

pub fn lookupPerm(base: *const matrices.Mat) ?*PermEntry {
    const hash = patternHash(base);
    permLock();
    defer perm_cache_lock.unlock();
    for (perm_cache) |maybe| {
        const e = maybe orelse continue;
        if (!matchesPerm(e, base, hash)) continue;
        e.refs += 1;
        return e;
    }
    return null;
}

fn matchesPerm(e: *const PermEntry, base: *const matrices.Mat, hash: u64) bool {
    const n: usize = @intCast(base.n);
    const nnz: usize = @intCast(base.nnz);
    if (e.n != n or e.nnz != nnz or e.pattern_hash != hash) return false;
    if (e.colptr.len != base.colptr.len or e.rowval.len != base.rowval.len) return false;
    if (!std.mem.eql(Index, e.colptr, base.colptr)) return false;
    if (!std.mem.eql(Index, e.rowval, base.rowval)) return false;
    return true;
}

pub fn releasePerm(entry: *PermEntry) void {
    permLock();
    entry.refs -= 1;
    const do_free = entry.refs == 0;
    perm_cache_lock.unlock();
    if (do_free) entry.deinit();
}

fn makePermEntry(
    base: *const matrices.Mat,
    q_in: []const Index,
    method: u8,
    natfill: usize,
    zero_diag: bool,
    klu_in: ?*KluAnalysis,
) !*PermEntry {
    const n: usize = @intCast(base.n);
    const nnz: usize = @intCast(base.nnz);
    const hash = patternHash(base);
    const colptr = try ca.dupe(Index, base.colptr);
    errdefer ca.free(colptr);
    const rowval = try ca.dupe(Index, base.rowval);
    errdefer ca.free(rowval);
    var q: []Index = &.{};
    errdefer if (q.len != 0) ca.free(q);
    var iq: []Index = &.{};
    errdefer if (iq.len != 0) ca.free(iq);
    var identity = false;
    var prepared: ?PreparedColumns = null;
    errdefer if (prepared) |*p| p.deinit();
    if (q_in.len != 0) {
        q = try ca.dupe(Index, q_in);
        identity = permIsIdentity(q, n);
        if (!identity) prepared = prepareColumns(base, q) catch null;
        iq = try buildInversePermEntry(q, n);
    }
    const entry = try ca.create(PermEntry);
    var klu: ?KluAnalysis = null;
    if (klu_in) |k| {
        klu = k.*;
        k.* = .{};
    }
    entry.* = .{
        .n = n,
        .nnz = nnz,
        .pattern_hash = hash,
        .colptr = colptr,
        .rowval = rowval,
        .q = q,
        .iq = iq,
        .identity = identity,
        .prepared = prepared,
        .method = method,
        .natfill = natfill,
        .zero_diag = zero_diag,
        .klu = klu,
        .refs = 1,
    };
    return entry;
}

pub fn insertPerm(
    base: *const matrices.Mat,
    q_in: []const Index,
    method: u8,
    natfill: usize,
    zero_diag: bool,
    klu_in: ?*KluAnalysis,
) void {
    const n: usize = @intCast(base.n);
    const nnz: usize = @intCast(base.nnz);
    const hash = patternHash(base);
    const entry = makePermEntry(base, q_in, method, natfill, zero_diag, klu_in) catch return;
    var evicted: [perm_cache_slots]?*PermEntry = .{ null, null, null, null };
    var nevicted: usize = 0;
    permLock();
    for (perm_cache) |maybe| {
        const e = maybe orelse continue;
        if (e.n == n and e.nnz == nnz and e.pattern_hash == hash) {
            perm_cache_lock.unlock();
            entry.deinit();
            return;
        }
    }
    const slot = perm_cache_next;
    perm_cache_next = (slot + 1) % perm_cache_slots;
    if (perm_cache[slot]) |old| {
        perm_cache[slot] = null;
        old.refs -= 1;
        if (old.refs == 0) {
            evicted[nevicted] = old;
            nevicted += 1;
        }
    }
    // The creation reference (refs = 1) becomes the cache slot's reference:
    // callers take their own with `lookupPerm`, so adding one here would
    // keep evicted entries alive forever.
    perm_cache[slot] = entry;
    perm_cache_lock.unlock();
    for (evicted[0..nevicted]) |maybe| {
        if (maybe) |e| e.deinit();
    }
}
