const std = @import("std");
const types = @import("types.zig");
const matrices = @import("matrices.zig");
const symbolic = @import("symbolic.zig");
const ord_extra = @import("ord_extra.zig");
const amd_mod = @import("amd.zig");
const chol_rightlooking = @import("chol_rightlooking.zig");
const lu_structured = @import("lu_structured.zig");
const qr_core = @import("qr_core.zig");
const symmetrize = @import("symmetrize.zig");
const ord_geo = @import("ord_geo_nd.zig");
const supernodal = @import("supernodal.zig");
const cache_mod = @import("cache.zig");
const dense_core = @import("dense_core.zig");

pub const Real = types.Real;
pub const Index = types.Index;

pub const View = struct {
    rows: usize,
    cols: usize,
    colptr: []const usize,
    rowval: []const usize,
    nzval: []const Real,
};

fn matFromView(allocator: std.mem.Allocator, v: View) !matrices.Mat {
    if (v.colptr.len != v.cols + 1) return error.DimensionMismatch;
    if (v.rowval.len != v.nzval.len) return error.DimensionMismatch;
    const cp = try allocator.alloc(Index, v.cols + 1);
    errdefer allocator.free(cp);
    const rv = try allocator.alloc(Index, v.rowval.len);
    errdefer allocator.free(rv);
    var prev: usize = 0;
    if (v.colptr.len > 0) {
        if (v.colptr[0] != 0) return error.InvalidArgument;
    }
    for (v.colptr, 0..) |c, i| {
        if (i > 0 and c < prev) return error.InvalidArgument;
        if (c > v.rowval.len) return error.InvalidArgument;
        cp[i] = std.math.cast(Index, c + 1) orelse return error.SizeOverflow;
        prev = c;
    }
    if (v.colptr.len > 0 and v.colptr[v.cols] > v.rowval.len) return error.InvalidArgument;
    for (v.rowval, 0..) |r, i| {
        if (r >= v.rows) return error.InvalidArgument;
        rv[i] = std.math.cast(Index, r + 1) orelse return error.SizeOverflow;
    }
    // Values are read-only during factorization; borrow the caller's slice
    // instead of copying it into the temporary matrix view.
    return .{
        .dim = 0,
        .N = 0,
        .n = @intCast(v.rows),
        .nnz = @intCast(v.rowval.len),
        .colptr = cp,
        .rowval = rv,
        .nzval = @constCast(v.nzval),
    };
}

var g_sym_scratch_pool: supernodal.ArenaPool = .{};
var g_lu_scratch_pool: supernodal.ArenaPool = .{};

fn naturalEnvelope(allocator: std.mem.Allocator, mat: *const matrices.Mat) !u64 {
    const n = std.math.cast(usize, mat.n) orelse return error.SizeOverflow;
    if (n == 0) return 0;
    const leftmost = try allocator.alloc(u64, n);
    defer allocator.free(leftmost);
    @memset(leftmost, n + 1);
    var j: usize = 0;
    while (j < n) : (j += 1) {
        var q: usize = @intCast(mat.colptr[j] - 1);
        const qend: usize = @intCast(mat.colptr[j + 1] - 1);
        while (q < qend) : (q += 1) {
            const row: usize = @intCast(mat.rowval[q] - 1);
            if (j + 1 < leftmost[row]) leftmost[row] = j + 1;
        }
    }
    var env: u64 = 0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        if (leftmost[i] <= n) env += @intCast((i + 1) - leftmost[i] + 1);
    }
    return env;
}

pub fn isBandedLike(allocator: std.mem.Allocator, mat: *const matrices.Mat) !bool {
    return try naturalEnvelope(allocator, mat) <= 2 * mat.nnz + mat.n;
}

pub fn geoPermForShape(allocator: std.mem.Allocator, shape: ord_geo.GridShape) ![]Index {
    var pm = try ord_geo.geoNestedDissection(allocator, shape.nx, shape.ny, shape.nz, .{
        .dof_per_node = shape.dof_per_node,
        .min_size = 1,
    });
    defer pm.deinit(allocator);
    const p = try allocator.alloc(Index, pm.n + 1);
    errdefer allocator.free(p);
    p[0] = 0;
    for (pm.p, 0..) |v, i| p[i + 1] = @intCast(v + 1);
    return p;
}

inline fn geoNeighborOk(full_stencil: bool, dx: isize, dy: isize, dz: isize) bool {
    if (full_stencil) {
        return @abs(dx) <= 1 and @abs(dy) <= 1 and @abs(dz) <= 1;
    }
    return @abs(dx) + @abs(dy) + @abs(dz) <= 1;
}

/// Exact structural verification (port of Julia `_geo_validate_grid`): every
/// column's stored rows must be exactly the DOFs of the in-bounds stencil
/// neighbours under the natural lexicographic node numbering. O(nnz) with no
/// allocation, unlike the old hash-set edge collector.
fn geoValidateGrid(
    full: *const matrices.Mat,
    n: usize,
    nx: usize,
    ny: usize,
    nz: usize,
    dof: usize,
    full_stencil: bool,
) bool {
    if (nx == 0 or ny == 0 or nz == 0 or dof == 0) return false;
    const nodes = std.math.mul(usize, std.math.mul(usize, nx, ny) catch return false, nz) catch return false;
    const total = std.math.mul(usize, nodes, dof) catch return false;
    if (nodes == 0 or total != n) return false;
    if (full.n != @as(Index, @intCast(n))) return false;
    // Compare each column's stored row sequence directly against the expected
    // lexicographic neighbor-node sequence: neighbour node ids are visited in
    // ascending order (dz, dy, dx), so each node contributes its `dof` rows in
    // ascending order and the expected row stream is sorted. This validates the
    // exact stencil and count in one O(nnz) pass without per-entry integer
    // divisions or a 27-offset recount per column.
    const nxi: isize = @intCast(nx);
    const nyi: isize = @intCast(ny);
    const nzi: isize = @intCast(nz);
    var node: usize = 0;
    while (node < nodes) : (node += 1) {
        const x: isize = @intCast(node % nx);
        const y: isize = @intCast((node / nx) % ny);
        const z: isize = @intCast(node / (nx * ny));
        var c: usize = 0;
        while (c < dof) : (c += 1) {
            const col = node * dof + c + 1;
            if (full.colptr[col - 1] == 0) return false;
            var p: usize = @intCast(full.colptr[col - 1] - 1);
            const pend: usize = @intCast(full.colptr[col] - 1);
            if (pend > full.rowval.len) return false;
            var dz: isize = -1;
            while (dz <= 1) : (dz += 1) {
                const iz = z + dz;
                if (iz < 0 or iz >= nzi) continue;
                var dy: isize = -1;
                while (dy <= 1) : (dy += 1) {
                    const iy = y + dy;
                    if (iy < 0 or iy >= nyi) continue;
                    var dx: isize = -1;
                    while (dx <= 1) : (dx += 1) {
                        if (!geoNeighborOk(full_stencil, dx, dy, dz)) continue;
                        const ix = x + dx;
                        if (ix < 0 or ix >= nxi) continue;
                        const q: usize = @intCast((iz * nyi + iy) * nxi + ix);
                        var qc: usize = 0;
                        while (qc < dof) : (qc += 1) {
                            const want: Index = @intCast(q * dof + qc + 1);
                            if (p >= pend) return false;
                            if (full.rowval[p] != want) return false;
                            p += 1;
                        }
                    }
                }
            }
            if (p != pend) return false;
        }
    }
    return true;
}

fn shapeFromParts(nx: usize, ny: usize, nz: usize, dof: usize, full_stencil: bool) ord_geo.GridShape {
    const dims_cnt: usize = @as(usize, @intFromBool(nx > 1)) + @as(usize, @intFromBool(ny > 1)) + @as(usize, @intFromBool(nz > 1));
    const stencil: usize = if (full_stencil)
        (if (dims_cnt >= 3) 27 else if (dims_cnt == 2) 9 else 3)
    else
        (if (dims_cnt >= 3) 7 else if (dims_cnt == 2) 5 else 3);
    return .{ .nx = nx, .ny = ny, .nz = nz, .dof_per_node = dof, .stencil = stencil };
}

/// Exact integer k-th root (k = 2 or 3), or null when `x` is not a perfect
/// power. Binary search with overflow-checked multiplication (no float rounding
/// ambiguity).
fn exactIntRoot(x: usize, comptime k: u2) ?usize {
    if (x == 0) return null;
    var lo: usize = 1;
    var hi: usize = x;
    while (lo <= hi) {
        const mid = lo + (hi - lo) / 2;
        var p: usize = 1;
        var over = false;
        var t: usize = 0;
        while (t < k) : (t += 1) {
            p = std.math.mul(usize, p, mid) catch {
                over = true;
                break;
            };
        }
        if (over or p > x) {
            if (mid == 0) break;
            hi = mid - 1;
        } else if (p < x) {
            lo = mid + 1;
        } else return mid;
    }
    return null;
}

fn solveHex(nodes: usize) ?usize {
    if (nodes < 4) return null;
    // Binary search on the monotone f(N) = N^2 (N-1).
    var lo: usize = 2;
    var hi: usize = nodes;
    while (lo <= hi) {
        const mid = lo + (hi - lo) / 2;
        const n2 = std.math.mul(usize, mid, mid) catch {
            hi = mid - 1;
            continue;
        };
        const v = std.math.mul(usize, n2, mid - 1) catch {
            hi = mid - 1;
            continue;
        };
        if (v == nodes) return mid;
        if (v > nodes) {
            if (mid == 0) break;
            hi = mid - 1;
        } else lo = mid + 1;
    }
    return null;
}

fn solveConsecutive(nodes: usize) ?usize {
    const d = std.math.add(usize, std.math.mul(usize, nodes, 4) catch return null, 1) catch return null;
    const s = std.math.sqrt(d);
    if (s * s != d) return null;
    if ((1 + s) % 2 != 0) return null;
    const N = (1 + s) / 2;
    if (N >= 2 and (N - 1) * N == nodes) return N;
    return null;
}

fn tryDetectedShape(full: *const matrices.Mat, n: usize, nx: usize, ny: usize, nz: usize, dof: usize, full_stencil: bool) ?ord_geo.GridShape {
    // Tiny grids (<= 4 nodes) are indistinguishable from complete graphs;
    // keep them non-grid (matches `nlaOrder`'s non-grid test).
    if (nx * ny * nz <= 4) return null;
    if (!geoValidateGrid(full, n, nx, ny, nz, dof, full_stencil)) return null;
    return shapeFromParts(nx, ny, nz, dof, full_stencil);
}

/// Generic rectangular-grid fallback (e.g. 6x8 meshes, which are not one of
/// Julia's square/cube/elasticity candidates): try the divisor factorisations
/// of `n/dof` with the exact stencil verifier. The Julia-compatible candidates
/// are tried first so regular square/cube patterns keep the fast path.
fn detectGridFallback(full: *const matrices.Mat, n: usize, dof_hint: usize) ?ord_geo.GridShape {
    const dofs: [4]usize = if (dof_hint > 0)
        [4]usize{ dof_hint, 0, 0, 0 }
    else
        [4]usize{ 1, 2, 3, 4 };
    for (dofs) |dof| {
        if (dof == 0) continue;
        if (n % dof != 0) {
            if (dof_hint > 0) return null;
            continue;
        }
        const nodes = n / dof;
        if (nodes < 2) continue;
        if (tryDetectedShape(full, n, nodes, 1, 1, dof, false)) |s| return s;
        var a: usize = 1;
        while (a * a <= nodes) : (a += 1) {
            if (nodes % a != 0) continue;
            const b = nodes / a;
            if (tryDetectedShape(full, n, a, b, 1, dof, false)) |s| return s;
            if (tryDetectedShape(full, n, a, b, 1, dof, true)) |s| return s;
            if (a != b) {
                if (tryDetectedShape(full, n, b, a, 1, dof, false)) |s| return s;
                if (tryDetectedShape(full, n, b, a, 1, dof, true)) |s| return s;
            }
        }
        var x: usize = 1;
        while (x * x * x <= nodes) : (x += 1) {
            if (nodes % x != 0) continue;
            const M = nodes / x;
            var y: usize = x;
            while (y * y <= M) : (y += 1) {
                if (M % y != 0) continue;
                const z = M / y;
                const trips = .{
                    .{ x, y, z }, .{ x, z, y }, .{ y, x, z },
                    .{ y, z, x }, .{ z, x, y }, .{ z, y, x },
                };
                inline for (trips) |t| {
                    if (tryDetectedShape(full, n, t[0], t[1], t[2], dof, false)) |s| return s;
                }
            }
        }
    }
    return null;
}

/// Detect a regular tensor grid from the (symmetrized) pattern alone, using
/// the same candidate family order and exact stencil verifier as Julia's
/// `_detect_grid` (`_geo_candidate_shapes` + `_geo_validate_grid`).
pub fn detectGridShape(full: *const matrices.Mat, n: usize, dof_hint: usize, allow_fallback: bool) ?ord_geo.GridShape {
    if (dof_hint > 0) {
        // Explicit shape: infer the stencil by trying the axis stencil first
        // (5/7-point) then the full Chebyshev stencil (9/27-point).
        if (n % dof_hint != 0) return null;
        const nodes = n / dof_hint;
        var a: usize = 1;
        while (a * a * a <= nodes) : (a += 1) {
            if (nodes % a != 0) continue;
            const M = nodes / a;
            var b: usize = a;
            while (b * b <= M) : (b += 1) {
                if (M % b != 0) continue;
                const c = M / b;
                const trips = .{
                    .{ a, b, c }, .{ a, c, b }, .{ b, a, c },
                    .{ b, c, a }, .{ c, a, b }, .{ c, b, a },
                };
                inline for (trips) |t| {
                    if (tryDetectedShape(full, n, t[0], t[1], t[2], dof_hint, false)) |s| return s;
                }
            }
        }
        a = 1;
        while (a * a * a <= nodes) : (a += 1) {
            if (nodes % a != 0) continue;
            const M = nodes / a;
            var b: usize = a;
            while (b * b <= M) : (b += 1) {
                if (M % b != 0) continue;
                const c = M / b;
                const trips = .{
                    .{ a, b, c }, .{ a, c, b }, .{ b, a, c },
                    .{ b, c, a }, .{ c, a, b }, .{ c, b, a },
                };
                inline for (trips) |t| {
                    if (tryDetectedShape(full, n, t[0], t[1], t[2], dof_hint, true)) |s| return s;
                }
            }
        }
        return null;
    }

    // elast3d_N: n = 3*N^2*(N-1), full 27-point hex stencil.
    if (n % 3 == 0) {
        if (solveHex(n / 3)) |N| {
            if (tryDetectedShape(full, n, N, N, N - 1, 3, true)) |s| return s;
        }
    }
    // elast2d_N: n = 2*(N-1)*N, full 9-point quad stencil.
    if (n % 2 == 0) {
        if (solveConsecutive(n / 2)) |N| {
            if (N >= 2) {
                if (tryDetectedShape(full, n, N - 1, N, 1, 2, true)) |s| return s;
            }
        }
    }
    // lap3d_N: n = N^3, 7-point axis stencil.
    if (exactIntRoot(n, 3)) |N3| {
        if (tryDetectedShape(full, n, N3, N3, N3, 1, false)) |s| return s;
    }
    // lap2d9_N / lap2d_N: n = N^2, 5- or 9-point stencil.
    if (exactIntRoot(n, 2)) |N2| {
        if (N2 >= 2) {
            if (tryDetectedShape(full, n, N2, N2, 1, 1, true)) |s| return s;
            if (tryDetectedShape(full, n, N2, N2, 1, 1, false)) |s| return s;
        }
    }
    if (allow_fallback) return detectGridFallback(full, n, dof_hint);
    return null;
}

pub const CholeskyHandle = struct {
    allocator: std.mem.Allocator,
    f: ?chol_rightlooking.Factor,
    n: usize,
    /// `check = false` only: 1-based column of the input (original
    /// numbering) holding the first non-positive pivot, which was replaced by
    /// `sqrt(abs(d))`; 0 when every pivot was positive.
    info: usize = 0,

    pub fn solve(self: *const CholeskyHandle, b: []const Real, x: []Real) !void {
        if (b.len != self.n or x.len != self.n) return error.DimensionMismatch;
        if (self.n == 0) return;
        // Per-call scratch keeps concurrent solves on one handle race-free.
        const work = try self.allocator.alloc(Real, self.n);
        defer self.allocator.free(work);
        try chol_rightlooking.solveInto(&self.f.?, b, x, work);
    }

    pub fn deinit(self: *@This()) void {
        if (self.f) |*f| f.deinit(self.allocator);
        self.* = undefined;
    }
};

fn isIdentityPerm(p: []const Index, n: usize) bool {
    if (p.len != n + 1) return false;
    var i: usize = 1;
    while (i <= n) : (i += 1) {
        if (p[i] != @as(Index, @intCast(i))) return false;
    }
    return true;
}

fn inversePerm(allocator: std.mem.Allocator, p: []const Index, n: usize) ![]Index {
    if (p.len != n + 1) return error.BadPermutation;
    const ip = try allocator.alloc(Index, n + 1);
    errdefer allocator.free(ip);
    @memset(ip, 0);
    var i: usize = 1;
    while (i <= n) : (i += 1) {
        const old = p[i];
        if (old < 1 or old > @as(Index, @intCast(n))) return error.BadPermutation;
        const oldu: usize = @intCast(old);
        if (ip[oldu] != 0) return error.BadPermutation;
        ip[oldu] = @intCast(i);
    }
    return ip;
}

fn luMethodCode(method: lu_structured.Method) u8 {
    return switch (method) {
        .gilbert_peierls => 1,
        .supernodal => 3,
        .klu => 4,
    };
}

fn luMethodFromCode(code: u8) ?lu_structured.Method {
    return switch (code) {
        1 => .gilbert_peierls,
        3 => .supernodal,
        4 => .klu,
        else => null,
    };
}

fn computePerm(allocator: std.mem.Allocator, base: *const matrices.Mat, n: usize) ![]Index {
    if (n > 64) {
        const banded = isBandedLike(allocator, base) catch false;
        if (!banded) {
            if (detectGridShape(base, n, 0, false)) |shape| {
                if (shape.dof_per_node == 1 and (shape.nz == 1 or (shape.nz > 1 and n >= 5000))) {
                    return geoPermForShape(allocator, shape);
                }
            }
            var amd_perm = try ord_extra.amdFaithful(allocator, base, true);
            defer amd_perm.deinit(allocator);
            return allocator.dupe(Index, amd_perm.p);
        }
    }
    const p = try allocator.alloc(Index, n + 1);
    p[0] = 0;
    var i: usize = 1;
    while (i <= n) : (i += 1) p[i] = @intCast(i);
    return p;
}

fn gatherValues(allocator: std.mem.Allocator, src: *const matrices.Mat, prep: cache_mod.Prepared) ![]Real {
    const n: usize = @intCast(src.n);
    const nnz: usize = src.nzval.len;
    if (prep.colptr.len != n + 1 or prep.rowval.len != nnz or prep.gather.len != nnz) {
        return error.BadPermutation;
    }
    for (prep.gather) |g| {
        if (g >= nnz) return error.BadPermutation;
    }
    const nz = try allocator.alloc(Real, nnz);
    for (prep.gather, 0..) |g, i| nz[i] = src.nzval[g];
    return nz;
}

fn makeGatheredMat(src: *const matrices.Mat, prep: cache_mod.Prepared, nz: []Real) matrices.Mat {
    return .{
        .dim = src.dim,
        .N = src.N,
        .n = src.n,
        .nnz = src.nnz,
        .colptr = @constCast(prep.colptr),
        .rowval = @constCast(prep.rowval),
        .nzval = nz,
    };
}

fn buildCacheEntry(
    base: *const matrices.Mat,
    salloc: std.mem.Allocator,
    n: usize,
) !*cache_mod.Entry {
    const p = try computePerm(salloc, base, n);
    var prep_opt: ?cache_mod.Prepared = null;
    errdefer if (prep_opt) |*pr| pr.deinit();
    var prep_mat: matrices.Mat = undefined;
    var setup_mat: *const matrices.Mat = base;
    if (!isIdentityPerm(p, n)) {
        prep_opt = try cache_mod.buildPreparedPerm(std.heap.c_allocator, base, p);
        if (prep_opt == null) return error.BadPermutation;
        const nz = try gatherValues(salloc, base, prep_opt.?);
        prep_mat = makeGatheredMat(base, prep_opt.?, nz);
        setup_mat = &prep_mat;
    }
    var right = try supernodal.childrenSetupFast(std.heap.c_allocator, setup_mat, .{
        .supernode_min = 16,
        .relax = false,
        .relax_fill = 0.3,
    });
    errdefer right.deinit(std.heap.c_allocator);
    var plan = supernodal.buildFusedUpdatePlan(std.heap.c_allocator, &right.sn, &right.setup, setup_mat) catch supernodal.FusedUpdatePlan{};
    errdefer plan.deinit(std.heap.c_allocator);
    const entry = try cache_mod.create(base, p, prep_opt, right, plan);
    return entry;
}

fn factorChol(
    allocator: std.mem.Allocator,
    v: View,
    style: chol_rightlooking.Style,
    check: bool,
) !CholeskyHandle {
    if (v.rows != v.cols) return error.DimensionMismatch;
    if (v.rows == 0) return .{ .allocator = allocator, .f = null, .n = 0 };
    const n = v.rows;
    const use_pool = supernodal.RealPool.isCAllocator(allocator);
    var scratch_arena = g_sym_scratch_pool.acquire(allocator, use_pool);
    defer g_sym_scratch_pool.release(&scratch_arena, use_pool);
    const salloc = scratch_arena.allocator();

    var mat = try matFromView(salloc, v);
    // Only the lower triangle is read; an upper-only input would silently
    // factor its diagonal.
    if (symmetrize.isStrictUpperOnly(&mat)) return error.InvalidArgument;
    var sym_owned: ?matrices.Mat = null;
    const base = try symmetrize.symmetrizeView(salloc, &mat, &sym_owned);

    const cacheable = use_pool and n <= 50_000 and base.nnz <= 1_000_000 and base.nnz <= std.math.maxInt(u32);
    var entry_opt: ?*cache_mod.Entry = null;
    if (cacheable) {
        entry_opt = cache_mod.lookup(base);
        if (entry_opt == null) {
            const e = try buildCacheEntry(base, salloc, n);
            cache_mod.insert(e);
            entry_opt = e;
        }
    }
    defer if (entry_opt) |e| cache_mod.release(e);

    var p_slice: ?[]const Index = null;
    var ap: *const matrices.Mat = base;
    var prep_mat: matrices.Mat = undefined;
    var ap_owned: ?matrices.Mat = null;
    var fl_opt: ?supernodal.RightlookingSetup = null;
    var sn_ptr: *const symbolic.Supernodes = undefined;
    var setup_ptr: *const supernodal.ContributingSetup = undefined;
    var plan_ptr: ?*const supernodal.FusedUpdatePlan = null;

    if (entry_opt) |entry| {
        p_slice = entry.p;
        if (entry.prepared) |prep| {
            const nz = try gatherValues(salloc, base, prep);
            prep_mat = makeGatheredMat(base, prep, nz);
            ap = &prep_mat;
        } else if (!entry.identity) {
            ap = try amd_mod.permutedSymView(salloc, base, entry.p, &ap_owned);
        }
        sn_ptr = &entry.right.sn;
        setup_ptr = &entry.right.setup;
        if (entry.plan.ns != 0) plan_ptr = &entry.plan;
    } else {
        const p = try computePerm(salloc, base, n);
        p_slice = p;
        ap = try amd_mod.permutedSymView(salloc, base, p, &ap_owned);
        fl_opt = try supernodal.childrenSetupFast(salloc, ap, .{
            .supernode_min = 16,
            .relax = false,
            .relax_fill = 0.3,
        });
        sn_ptr = &fl_opt.?.sn;
        setup_ptr = &fl_opt.?.setup;
    }

    // `check = false` mirrors the dense convention: factor through
    // non-positive pivots with `sqrt(abs(d))` but report the first one in
    // `info`. The checked attempt locates it (the kernels only record the
    // pivot when checking); the unchecked retry runs only on failure.
    var info: usize = 0;
    var pivot_k: u64 = 0;
    const opts: chol_rightlooking.Options = .{
        .style = style,
        .check = true,
        .p = p_slice,
        .threads = 1,
        .pivot_k = &pivot_k,
        .plan = plan_ptr,
    };
    const f = chol_rightlooking.factorize(allocator, ap, sn_ptr, setup_ptr, opts) catch |err| blk: {
        if (err != error.NotPositiveDefinite or check or style != .chol) return err;
        if (pivot_k == 0 or pivot_k > n) return err;
        info = if (p_slice) |p| @intCast(p[@intCast(pivot_k)]) else @intCast(pivot_k);
        var unchecked = opts;
        unchecked.check = false;
        break :blk try chol_rightlooking.factorize(allocator, ap, sn_ptr, setup_ptr, unchecked);
    };
    return .{ .allocator = allocator, .f = f, .n = n, .info = info };
}
pub fn cholesky(allocator: std.mem.Allocator, v: View, check: bool) !CholeskyHandle {
    return factorChol(allocator, v, .chol, check);
}

pub fn ldlt(allocator: std.mem.Allocator, v: View) !CholeskyHandle {
    return factorChol(allocator, v, .ldlt, false);
}

pub const LuHandle = struct {
    allocator: std.mem.Allocator,
    f: ?lu_structured.Factor = null,
    dense_l: ?[]Real = null,
    n: usize,

    pub fn solve(self: *const LuHandle, b: []const Real, x: []Real) !void {
        if (b.len != self.n or x.len != self.n) return error.DimensionMismatch;
        if (self.n == 0) return;
        if (self.dense_l) |l| {
            if (b.ptr != x.ptr) @memcpy(x, b);
            try dense_core.solveLower(l, self.n, x, false, null);
            try dense_core.solveLowerTranspose(l, self.n, x, false, null);
            return;
        }
        if (b.ptr != x.ptr) @memcpy(x, b);
        try self.f.?.solve(self.allocator, x);
    }

    pub fn deinit(self: *@This()) void {
        if (self.f) |*f| f.deinit(self.allocator);
        if (self.dense_l) |l| self.allocator.free(l);
        self.* = undefined;
    }
};

fn tryDenseSpdLu(allocator: std.mem.Allocator, mat: *const matrices.Mat) !?[]Real {
    const n: usize = @intCast(mat.n);
    if (n < 64) return null;
    const nn: u64 = @as(u64, @intCast(n)) * @as(u64, @intCast(n));
    if (mat.nnz != nn or mat.nzval.len != n * n or mat.rowval.len != n * n) return null;
    if (mat.colptr.len != n + 1) return null;
    if (!symmetrize.isHermitianFull(mat)) return null;
    const m = try allocator.alloc(Real, n * n);
    errdefer allocator.free(m);
    @memset(m, 0);
    var diag_seen: usize = 0;
    var j: usize = 0;
    while (j < n) : (j += 1) {
        const p0: usize = @intCast(mat.colptr[j] - 1);
        const p1: usize = @intCast(mat.colptr[j + 1] - 1);
        var p: usize = p0;
        while (p < p1) : (p += 1) {
            const r: usize = @intCast(mat.rowval[p] - 1);
            if (r >= j) m[r + j * n] = mat.nzval[p];
            if (r == j) {
                const d = mat.nzval[p];
                if (!(d > 0) or !std.math.isFinite(d)) {
                    allocator.free(m);
                    return null;
                }
                diag_seen += 1;
            }
        }
    }
    if (diag_seen != n) {
        allocator.free(m);
        return null;
    }
    dense_core.potrfBlockedNative(m, n) catch |e| {
        // Other errors (out of memory) propagate; the errdefer frees `m`.
        if (e == error.NotPositiveDefinite or e == error.InvalidArgument) {
            allocator.free(m);
            return null;
        }
        return e;
    };
    return m;
}

const LuPlan = struct {
    method: lu_structured.Method = .supernodal,
    natfill: usize = 0,
    zero_diag: bool = false,
    identity: bool = false,
    q: []Index = &.{},
    iq: []Index = &.{},
    klu: ?cache_mod.KluAnalysis = null,

    fn deinit(self: *LuPlan, allocator: std.mem.Allocator) void {
        if (self.q.len != 0) allocator.free(self.q);
        if (self.iq.len != 0) allocator.free(self.iq);
        if (self.klu) |*k| k.deinit();
        self.q = &.{};
        self.iq = &.{};
        self.klu = null;
    }
};

fn selectLuMethodFill(mat: *const matrices.Mat, n: usize, natfill: usize) lu_structured.Method {
    if (n <= 64) return .gilbert_peierls;
    const nn: u128 = @as(u128, mat.n) * @as(u128, mat.n);
    if (@as(u128, mat.nnz) >= nn / 2) return .supernodal;
    if (n < 512) {
        const fill = @as(f64, @floatFromInt(natfill)) / @as(f64, @floatFromInt(nn));
        const crit = 1.4 / @sqrt(@as(f64, @floatFromInt(n)));
        if (fill >= crit or @as(u128, mat.nnz) * 8 >= nn) return .supernodal;
        return .gilbert_peierls;
    }
    return .supernodal;
}

fn gridSelectsKlu(salloc: std.mem.Allocator, mat: *const matrices.Mat, n: usize) bool {
    if (n < 256) return false;
    const nn: u128 = @as(u128, mat.n) * @as(u128, mat.n);
    if (@as(u128, mat.nnz) * 64 > nn) return false;
    var sym_owned: ?matrices.Mat = null;
    defer if (sym_owned) |*sm| sm.deinit(salloc);
    const sym = symmetrize.symmetrizeView(salloc, mat, &sym_owned) catch return false;
    const gs = detectGridShape(sym, n, 0, false) orelse return false;
    if (gs.dof_per_node != 1) return false;
    return (gs.nz == 1 and n <= 512) or (gs.nz > 1 and n >= 6000);
}

fn buildLuPlan(
    allocator: std.mem.Allocator,
    salloc: std.mem.Allocator,
    mat: *const matrices.Mat,
    n: usize,
) !LuPlan {
    var plan = LuPlan{};
    errdefer plan.deinit(allocator);
    plan.zero_diag = ord_extra.hasZeroOrMissingDiag(mat);
    if (gridSelectsKlu(salloc, mat, n)) {
        plan.method = .klu;
        plan.klu = try cache_mod.buildKluAnalysis(mat);
        return plan;
    }
    const of = try lu_structured.luOrderWithFill(allocator, mat);
    plan.q = of.q;
    plan.natfill = of.natfill;
    plan.method = selectLuMethodFill(mat, n, of.natfill);
    plan.identity = isIdentityPerm(plan.q, n);
    plan.iq = try inversePerm(allocator, plan.q, n);
    return plan;
}

pub fn lu(allocator: std.mem.Allocator, v: View) !LuHandle {
    if (v.rows != v.cols) return error.DimensionMismatch;
    if (v.rows == 0) return .{ .allocator = allocator, .f = null, .n = 0 };
    const n = v.rows;
    const use_pool = supernodal.RealPool.isCAllocator(allocator);
    var scratch_arena = g_lu_scratch_pool.acquire(allocator, use_pool);
    defer g_lu_scratch_pool.release(&scratch_arena, use_pool);
    const salloc = scratch_arena.allocator();
    const mat = try matFromView(salloc, v);
    if (try tryDenseSpdLu(allocator, &mat)) |dense_l| {
        return .{ .allocator = allocator, .f = null, .dense_l = dense_l, .n = n };
    }
    const cacheable = use_pool and
        n <= 20_000 and mat.nnz <= 500_000 and mat.nnz <= std.math.maxInt(u32);
    var plan: ?LuPlan = null;
    defer if (plan) |*p| p.deinit(allocator);
    var perm_entry: ?*cache_mod.PermEntry = null;
    if (cacheable) {
        perm_entry = cache_mod.lookupPerm(&mat);
        if (perm_entry == null) {
            var pl = try buildLuPlan(allocator, salloc, &mat, n);
            if (pl.klu) |*k| {
                cache_mod.insertPerm(&mat, &.{}, luMethodCode(pl.method), pl.natfill, pl.zero_diag, k);
                // A successful insert moves the analysis into the cache entry,
                // leaving an empty husk. If the entry is gone before the
                // lookup below (concurrent eviction or a duplicate-hash
                // insert), fall back to the uncached KLU path instead of
                // factoring with the empty analysis.
                if (k.p.len == 0) pl.klu = null;
            } else {
                cache_mod.insertPerm(&mat, pl.q, luMethodCode(pl.method), pl.natfill, pl.zero_diag, null);
            }
            perm_entry = cache_mod.lookupPerm(&mat);
            plan = pl;
        }
    }
    defer if (perm_entry) |e| cache_mod.releasePerm(e);
    if (perm_entry == null and plan == null) {
        plan = try buildLuPlan(allocator, salloc, &mat, n);
    }

    var method: lu_structured.Method = .supernodal;
    var q_slice: []const Index = &.{};
    var iq_slice: []const Index = &.{};
    var natfill: usize = 0;
    var zero_diag = false;
    var identity_perm = false;
    var prep_ptr: ?*const cache_mod.PreparedColumns = null;
    var klu_ref: ?*const cache_mod.KluAnalysis = null;
    if (perm_entry) |e| {
        // Entries are written only by `luMethodCode`; an unknown code is a
        // corrupted cache entry, not a reason to pick another method.
        method = luMethodFromCode(e.method) orelse return error.BadFactor;
        q_slice = e.q;
        iq_slice = e.iq;
        natfill = e.natfill;
        // Zero-diagonal status depends on the values (explicitly stored
        // zeros count), so it is recomputed rather than taken from the
        // pattern-keyed cache entry.
        zero_diag = ord_extra.hasZeroOrMissingDiag(&mat);
        identity_perm = e.identity;
        if (e.prepared) |*p| prep_ptr = p;
        if (e.klu) |*k| klu_ref = k;
    } else if (plan) |*pl| {
        method = pl.method;
        q_slice = pl.q;
        iq_slice = pl.iq;
        natfill = pl.natfill;
        zero_diag = pl.zero_diag;
        identity_perm = pl.identity;
        if (pl.klu) |*k| klu_ref = k;
    }

    if (!use_pool) {
        const f = try lu_structured.factorize(allocator, &mat, .{
            .method = method,
            .ordering = .amd,
            .supernode_min = 16,
            .scale = true,
            .threads = 1,
            .q_override = if (method == .klu) null else q_slice,
        });
        return .{ .allocator = allocator, .f = f, .n = n };
    }

    if (method == .klu) {
        if (klu_ref) |k| {
            var bt = lu_structured.Btf{
                .n = n,
                .p = @constCast(k.p),
                .q = @constCast(k.q),
                .blk_start = @constCast(k.blk_start),
                .nblocks = k.nblocks,
            };
            const kf = try lu_structured.kluFactorizeScaled(allocator, &mat, &bt, k.blkiq);
            return .{ .allocator = allocator, .f = .{ .klu = kf }, .n = n };
        }
        const f = try lu_structured.factorize(allocator, &mat, .{
            .method = .klu,
            .ordering = .amd,
            .supernode_min = 16,
            .scale = true,
            .threads = 1,
        });
        return .{ .allocator = allocator, .f = f, .n = n };
    }

    const sc = try lu_structured.luScale(allocator, &mat);
    const R = sc.R;
    const C = sc.C;
    errdefer {
        allocator.free(R);
        allocator.free(C);
    }
    const q_dup = try allocator.dupe(Index, q_slice);
    errdefer allocator.free(q_dup);
    const iq = if (iq_slice.len != 0)
        try allocator.dupe(Index, iq_slice)
    else
        try inversePerm(allocator, q_slice, n);
    errdefer allocator.free(iq);

    const nnz: usize = @intCast(mat.nnz);
    var aq_storage: matrices.Mat = undefined;
    var aq: *const matrices.Mat = &mat;
    if (identity_perm) {
        const nz = try salloc.alloc(Real, nnz);
        var j: usize = 1;
        while (j <= n) : (j += 1) {
            const p0: usize = @intCast(mat.colptr[j - 1] - 1);
            const p1: usize = @intCast(mat.colptr[j] - 1);
            const cj = C[j];
            var p = p0;
            while (p < p1) : (p += 1) {
                const r: usize = @intCast(mat.rowval[p]);
                nz[p] = mat.nzval[p] * R[r] * cj;
            }
        }
        aq_storage = .{
            .dim = mat.dim,
            .N = mat.N,
            .n = mat.n,
            .nnz = mat.nnz,
            .colptr = @constCast(mat.colptr),
            .rowval = @constCast(mat.rowval),
            .nzval = nz,
        };
        aq = &aq_storage;
    } else if (prep_ptr) |prep| {
        const nz = try salloc.alloc(Real, nnz);
        var k: usize = 1;
        while (k <= n) : (k += 1) {
            const c: usize = @intCast(q_slice[k]);
            const cj = C[c];
            const p0: usize = @intCast(prep.colptr[k - 1] - 1);
            const p1: usize = @intCast(prep.colptr[k] - 1);
            var p = p0;
            while (p < p1) : (p += 1) {
                const src: usize = prep.gather[p];
                const r: usize = @intCast(mat.rowval[src]);
                nz[p] = mat.nzval[src] * R[r] * cj;
            }
        }
        aq_storage = .{
            .dim = mat.dim,
            .N = mat.N,
            .n = mat.n,
            .nnz = mat.nnz,
            .colptr = @constCast(prep.colptr),
            .rowval = @constCast(prep.rowval),
            .nzval = nz,
        };
        aq = &aq_storage;
    } else {
        aq_storage = try lu_structured.scalePermuteColumns(salloc, &mat, R, C, q_slice);
        aq = &aq_storage;
    }

    const fopts = lu_structured.Options{
        .method = method,
        .max_width_override = if (n < 1024 and zero_diag) 32 else 0,
        .ordering = .natural,
        .supernode_min = 16,
        .tol = 0.0,
        .scale = false,
        .threads = 1,
        .attach_placeholders = false,
        .q_override = null,
    };
    var f: lu_structured.LuFactor = switch (method) {
        .supernodal => try lu_structured.supernodalLu(allocator, aq, fopts),
        .gilbert_peierls => try lu_structured.gilbertPeierlsLuEx(allocator, aq, 0.0, false, true, natfill),
        .klu => unreachable,
    };
    errdefer {
        var tmp = f;
        tmp.deinit(allocator);
    }
    f.q = q_dup;
    f.iq = iq;
    f.R = R;
    f.C = C;
    return .{ .allocator = allocator, .f = .{ .lu = f }, .n = n };
}

pub const QrHandle = struct {
    allocator: std.mem.Allocator,
    f: ?qr_core.QrFactor = null,
    lq: ?qr_core.LqFactor = null,
    m: usize,
    n: usize,

    pub fn solve(self: *const QrHandle, b: []const Real, x: []Real) !void {
        if (b.len != self.m or x.len != self.n) return error.DimensionMismatch;
        if (self.n == 0) return;
        // A wide system with no rows (no factor): the minimum-norm solution
        // is zero.
        if (self.f == null and self.lq == null) {
            @memset(x, 0);
            return;
        }
        // Per-call scratch (length `m` tall, `n` wide) keeps concurrent
        // solves on one handle race-free.
        const work = try self.allocator.alloc(Real, @max(self.m, self.n));
        defer self.allocator.free(work);
        if (self.lq) |*lq| {
            try qr_core.lqSolveInto(lq, b, x, work);
            return;
        }
        try qr_core.solveInto(&self.f.?, b, x, work);
    }

    pub fn deinit(self: *@This()) void {
        if (self.f) |*f| f.deinit();
        if (self.lq) |*lq| lq.deinit();
        self.* = undefined;
    }
};

pub fn qr(allocator: std.mem.Allocator, v: View) !QrHandle {
    if (v.cols == 0) return .{ .allocator = allocator, .m = v.rows, .n = 0 };
    if (v.rows == 0) {
        // 0×n: no entries to factor; solves return the zero minimum-norm
        // solution.
        if (v.nzval.len != 0) return error.InvalidArgument;
        return .{ .allocator = allocator, .m = 0, .n = v.cols };
    }
    if (v.colptr.len != v.cols + 1) return error.DimensionMismatch;
    if (v.rowval.len != v.nzval.len) return error.DimensionMismatch;
    const cp = try allocator.alloc(Index, v.cols + 1);
    defer allocator.free(cp);
    const rv = try allocator.alloc(Index, v.rowval.len);
    defer allocator.free(rv);
    const nz = try allocator.alloc(Real, v.nzval.len);
    defer allocator.free(nz);
    if (v.colptr[0] != 0) return error.InvalidArgument;
    var prev: usize = 0;
    for (v.colptr, 0..) |c, i| {
        if (i > 0 and c < prev) return error.InvalidArgument;
        if (c > v.rowval.len) return error.InvalidArgument;
        cp[i] = std.math.cast(Index, c) orelse return error.SizeOverflow;
        prev = c;
    }
    for (v.rowval, 0..) |r, i| {
        if (r >= v.rows) return error.InvalidArgument;
        rv[i] = std.math.cast(Index, r) orelse return error.SizeOverflow;
    }
    @memcpy(nz, v.nzval);
    const csc = qr_core.Csc{ .m = v.rows, .n = v.cols, .colptr = cp, .rowval = rv, .nzval = nz };
    if (v.rows >= v.cols) {
        const f = try qr_core.qr(allocator, csc, .{
            .method = .auto,
            .ordering = .colamd,
            .full = false,
            .threads = 1,
        });
        errdefer {
            var ff = f;
            ff.deinit();
        }
        // Solves zero the component of an exactly zero R pivot and would
        // silently return a basic solution; report it as singular.
        for (0..v.cols) |j| {
            if (f.diagonal(j) == 0) return error.SingularMatrix;
        }
        return .{ .allocator = allocator, .f = f, .lq = null, .m = v.rows, .n = v.cols };
    }
    const lq = try qr_core.qrWide(allocator, csc, .{
        .method = .auto,
        .ordering = .colamd,
        .full = false,
        .threads = 1,
    });
    errdefer {
        var ff = lq;
        ff.deinit();
    }
    for (0..v.rows) |j| {
        if (lq.qr.diagonal(j) == 0) return error.SingularMatrix;
    }
    return .{ .allocator = allocator, .f = null, .lq = lq, .m = v.rows, .n = v.cols };
}

test "api: concurrent wide QR solves on one handle are race-free" {
    // The minimum-norm LQ solve applies Q through the row permutation of the
    // transposed factor; that scratch must be per call, not on the factor.
    const m: usize = 24;
    const n: usize = 72;
    var colptr: [n + 1]usize = undefined;
    var rowval: [3 * n]usize = undefined;
    var nzval: [3 * n]Real = undefined;
    var nnz: usize = 0;
    for (0..n) |j| {
        colptr[j] = nnz;
        var rows = [3]usize{ (j * 7) % m, (j * 11 + 3) % m, (j * 5 + 1) % m };
        std.mem.sort(usize, &rows, {}, std.sort.asc(usize));
        var prev: ?usize = null;
        for (rows) |r| {
            if (prev != null and prev.? == r) continue;
            rowval[nnz] = r;
            nzval[nnz] = 1.0 + @as(Real, @floatFromInt((j * 13 + r * 3) % 17)) / 8.0;
            nnz += 1;
            prev = r;
        }
    }
    colptr[n] = nnz;
    var h = try qr(std.heap.c_allocator, .{
        .rows = m,
        .cols = n,
        .colptr = &colptr,
        .rowval = rowval[0..nnz],
        .nzval = nzval[0..nnz],
    });
    defer h.deinit();
    try std.testing.expect(h.lq != null);
    // The race needs the permuted branch of `applyQVec`.
    try std.testing.expect(!h.lq.?.qr.iprow_identity);

    var b: [m]Real = undefined;
    for (&b, 0..) |*v, i| v.* = @as(Real, @floatFromInt(i % 5)) - 1.5;
    var ref: [n]Real = undefined;
    try h.solve(&b, &ref);

    const Worker = struct {
        fn run(hh: *const QrHandle, bb: *const [m]Real, want: *const [n]Real, bad: *std.atomic.Value(bool)) void {
            var x: [n]Real = undefined;
            for (0..400) |_| {
                hh.solve(bb, &x) catch {
                    bad.store(true, .monotonic);
                    return;
                };
                if (!std.mem.eql(Real, &x, want)) bad.store(true, .monotonic);
            }
        }
    };
    var bad = std.atomic.Value(bool).init(false);
    var threads: [6]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, Worker.run, .{ &h, &b, &ref, &bad });
    for (threads) |t| t.join();
    try std.testing.expect(!bad.load(.monotonic));
}

// ---------------------------------------------------------------------------
// Concurrency and read-only tests for every handle kind
// ---------------------------------------------------------------------------

/// Owned 0-based CSC test matrix.
const TestCsc = struct {
    rows: usize,
    cols: usize,
    colptr: []usize,
    rowval: []usize,
    nzval: []Real,

    fn view(self: *const TestCsc) View {
        return .{ .rows = self.rows, .cols = self.cols, .colptr = self.colptr, .rowval = self.rowval, .nzval = self.nzval };
    }

    fn deinit(self: *TestCsc) void {
        const a = std.heap.c_allocator;
        a.free(self.colptr);
        a.free(self.rowval);
        a.free(self.nzval);
    }
};

/// Column-by-column CSC builder; `entry(ctx, i, j)` returns the value at
/// `(i, j)` or null for a structural zero.
fn testCsc(rows: usize, cols: usize, ctx: anytype, comptime entry: fn (@TypeOf(ctx), usize, usize) ?Real) !TestCsc {
    const a = std.heap.c_allocator;
    const colptr = try a.alloc(usize, cols + 1);
    errdefer a.free(colptr);
    var rv: std.ArrayList(usize) = .empty;
    errdefer rv.deinit(a);
    var nz: std.ArrayList(Real) = .empty;
    errdefer nz.deinit(a);
    for (0..cols) |j| {
        colptr[j] = rv.items.len;
        for (0..rows) |i| {
            if (entry(ctx, i, j)) |x| {
                try rv.append(a, i);
                try nz.append(a, x);
            }
        }
    }
    colptr[cols] = rv.items.len;
    return .{ .rows = rows, .cols = cols, .colptr = colptr, .rowval = try rv.toOwnedSlice(a), .nzval = try nz.toOwnedSlice(a) };
}

/// `nx × ny` 5-point grid operator; `skew` adds a convection term (skew = 0
/// is symmetric positive definite) and `lower` keeps the lower triangle only.
const Grid = struct {
    nx: usize,
    skew: Real,
    lower: bool,

    fn entry(g: Grid, i: usize, j: usize) ?Real {
        if (g.lower and i < j) return null;
        if (i == j) return 4.0 + @as(Real, @floatFromInt(j % 7)) / 16.0;
        const d = if (i > j) i - j else j - i;
        const same_row = i / g.nx == j / g.nx;
        if (!((d == 1 and same_row) or d == g.nx)) return null;
        return if (i > j) -1.0 + g.skew else -1.0 - g.skew;
    }
};

fn testGrid(nx: usize, ny: usize, skew: Real, lower: bool) !TestCsc {
    const g = Grid{ .nx = nx, .skew = skew, .lower = lower };
    return testCsc(nx * ny, nx * ny, g, Grid.entry);
}

/// Fully stored dense SPD matrix (the dense LU shortcut).
fn testDenseSpd(n: usize) !TestCsc {
    const Ctx = struct {
        n: usize,
        fn entry(c: @This(), i: usize, j: usize) ?Real {
            const d: Real = @floatFromInt(if (i > j) i - j else j - i);
            return 1.0 / (1.0 + d) + if (i == j) @as(Real, @floatFromInt(c.n)) else 0.0;
        }
    };
    return testCsc(n, n, Ctx{ .n = n }, Ctx.entry);
}

/// Tall sparse full-column-rank matrix.
fn testTall(m: usize, n: usize) !TestCsc {
    const Ctx = struct {
        m: usize,
        fn entry(c: @This(), i: usize, j: usize) ?Real {
            if (i == j) return 5.0 + @as(Real, @floatFromInt(j % 3));
            if (i == (j * 7 + 3) % c.m or i == (j * 13 + 5) % c.m) return 1.0 + @as(Real, @floatFromInt((i + j) % 5)) / 4.0;
            return null;
        }
    };
    return testCsc(m, n, Ctx{ .m = m }, Ctx.entry);
}

fn testRhs(len: usize) ![]Real {
    const b = try std.heap.c_allocator.alloc(Real, len);
    for (b, 0..) |*v, i| v.* = @as(Real, @floatFromInt(i % 11)) / 3.0 - 1.5;
    return b;
}

/// Runs 6 threads solving on one handle (square handles alternate in-place
/// and out-of-place solves) and requires every result to equal the serial
/// solve bitwise.
fn expectConcurrentSolvesBitwise(h: anytype, b: []const Real, ncols: usize) !void {
    const a = std.heap.c_allocator;
    const ref = try a.alloc(Real, ncols);
    defer a.free(ref);
    try h.solve(b, ref);
    for (ref) |v| try std.testing.expect(std.math.isFinite(v));
    const Worker = struct {
        fn run(hh: @TypeOf(h), bb: []const Real, want: []const Real, bad: *std.atomic.Value(bool)) void {
            const x = std.heap.c_allocator.alloc(Real, want.len) catch {
                bad.store(true, .monotonic);
                return;
            };
            defer std.heap.c_allocator.free(x);
            for (0..150) |it| {
                const res = if (bb.len == x.len and it % 2 == 1) blk: {
                    @memcpy(x, bb);
                    break :blk hh.solve(x, x);
                } else hh.solve(bb, x);
                res catch {
                    bad.store(true, .monotonic);
                    return;
                };
                if (!std.mem.eql(Real, x, want)) bad.store(true, .monotonic);
            }
        }
    };
    var bad = std.atomic.Value(bool).init(false);
    var threads: [6]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, Worker.run, .{ h, b, ref, &bad });
    for (threads) |t| t.join();
    try std.testing.expect(!bad.load(.monotonic));
}

test "api: concurrent Cholesky and LDLT solves on one handle are race-free" {
    var a = try testGrid(12, 10, 0, true);
    defer a.deinit();
    const b = try testRhs(a.rows);
    defer std.heap.c_allocator.free(b);
    var hc = try cholesky(std.heap.c_allocator, a.view(), true);
    defer hc.deinit();
    try expectConcurrentSolvesBitwise(&hc, b, a.cols);
    var hl = try ldlt(std.heap.c_allocator, a.view());
    defer hl.deinit();
    try expectConcurrentSolvesBitwise(&hl, b, a.cols);
}

test "api: concurrent LU solves (Gilbert-Peierls, supernodal, KLU, dense SPD) are race-free" {
    const Case = struct { nx: usize, ny: usize, klu: bool };
    inline for (.{
        Case{ .nx = 7, .ny = 7, .klu = false }, // n <= 64: Gilbert-Peierls
        Case{ .nx = 30, .ny = 20, .klu = false }, // supernodal
        Case{ .nx = 18, .ny = 18, .klu = true }, // small 2D grid: KLU
    }) |c| {
        var a = try testGrid(c.nx, c.ny, 0.3, false);
        defer a.deinit();
        const b = try testRhs(a.rows);
        defer std.heap.c_allocator.free(b);
        var h = try lu(std.heap.c_allocator, a.view());
        defer h.deinit();
        try std.testing.expect(h.dense_l == null);
        try std.testing.expectEqual(c.klu, h.f.? == .klu);
        try expectConcurrentSolvesBitwise(&h, b, a.cols);
    }
    var d = try testDenseSpd(64);
    defer d.deinit();
    const b = try testRhs(d.rows);
    defer std.heap.c_allocator.free(b);
    var h = try lu(std.heap.c_allocator, d.view());
    defer h.deinit();
    try std.testing.expect(h.dense_l != null);
    try expectConcurrentSolvesBitwise(&h, b, d.cols);
}

test "api: concurrent tall QR solves on one handle are race-free" {
    var a = try testTall(90, 40);
    defer a.deinit();
    const b = try testRhs(a.rows);
    defer std.heap.c_allocator.free(b);
    var h = try qr(std.heap.c_allocator, a.view());
    defer h.deinit();
    try std.testing.expect(h.f != null and h.lq == null);
    try expectConcurrentSolvesBitwise(&h, b, a.cols);
}

test "api: factorizations never write their input" {
    // Matrix arrays live in read-only pages, so any write faults.
    if (comptime @import("builtin").os.tag != .linux) return error.SkipZigTest;
    const linux = std.os.linux;
    const Ro = struct {
        fn protect(comptime T: type, src: []const T) ![]T {
            const bytes = std.mem.alignForward(usize, @max(src.len * @sizeOf(T), 1), std.heap.pageSize());
            const raw = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), bytes);
            const out: []T = @as([*]T, @ptrCast(@alignCast(raw.ptr)))[0..src.len];
            @memcpy(out, src);
            if (linux.errno(linux.mprotect(raw.ptr, bytes, .{ .READ = true })) != .SUCCESS) return error.Unexpected;
            return out;
        }
        fn unprotect(comptime T: type, s: []T) void {
            const bytes = std.mem.alignForward(usize, @max(s.len * @sizeOf(T), 1), std.heap.pageSize());
            const raw: [*]align(std.heap.page_size_min) u8 = @ptrCast(@alignCast(s.ptr));
            _ = linux.mprotect(raw, bytes, .{ .READ = true, .WRITE = true });
            std.heap.page_allocator.free(raw[0..bytes]);
        }
        fn view(src: *const TestCsc) !View {
            return .{
                .rows = src.rows,
                .cols = src.cols,
                .colptr = try protect(usize, src.colptr),
                .rowval = try protect(usize, src.rowval),
                .nzval = try protect(Real, src.nzval),
            };
        }
        fn release(v: View) void {
            unprotect(usize, @constCast(v.colptr));
            unprotect(usize, @constCast(v.rowval));
            unprotect(Real, @constCast(v.nzval));
        }
    };
    const ca = std.heap.c_allocator;
    var spd = try testGrid(12, 10, 0, true);
    defer spd.deinit();
    const vs = try Ro.view(&spd);
    defer Ro.release(vs);
    var hc = try cholesky(ca, vs, true);
    hc.deinit();
    var hl = try ldlt(ca, vs);
    hl.deinit();
    inline for (.{ .{ 7, 7 }, .{ 30, 20 }, .{ 18, 18 } }) |dims| {
        var g = try testGrid(dims[0], dims[1], 0.3, false);
        defer g.deinit();
        const vg = try Ro.view(&g);
        defer Ro.release(vg);
        var h = try lu(ca, vg);
        h.deinit();
    }
    var d = try testDenseSpd(64);
    defer d.deinit();
    const vd = try Ro.view(&d);
    defer Ro.release(vd);
    var hd = try lu(ca, vd);
    try std.testing.expect(hd.dense_l != null);
    hd.deinit();
    var t = try testTall(90, 40);
    defer t.deinit();
    const vt = try Ro.view(&t);
    defer Ro.release(vt);
    var hq = try qr(ca, vt);
    hq.deinit();
}

test "api: concurrent factorizations on many patterns match serial results" {
    // More distinct patterns than cache slots, so threads evict entries
    // others are still using; every solve must match the serial reference.
    const ca = std.heap.c_allocator;
    const npat = 10;
    var spd: [npat]TestCsc = undefined;
    var gen: [npat]TestCsc = undefined;
    var tall: [npat]TestCsc = undefined;
    var refs: [npat][3][]Real = undefined;
    var rhs: [npat][]Real = undefined;
    var rhs_tall: [npat][]Real = undefined;
    for (0..npat) |k| {
        spd[k] = try testGrid(8 + k, 9, 0, true);
        gen[k] = try testGrid(8 + k, 9, 0.25, false);
        tall[k] = try testTall(60 + 3 * k, 30 + k);
        rhs[k] = try testRhs(spd[k].rows);
        rhs_tall[k] = try testRhs(tall[k].rows);
        var hc = try cholesky(ca, spd[k].view(), true);
        defer hc.deinit();
        var hu = try lu(ca, gen[k].view());
        defer hu.deinit();
        var hq = try qr(ca, tall[k].view());
        defer hq.deinit();
        refs[k][0] = try ca.alloc(Real, spd[k].cols);
        refs[k][1] = try ca.alloc(Real, gen[k].cols);
        refs[k][2] = try ca.alloc(Real, tall[k].cols);
        try hc.solve(rhs[k], refs[k][0]);
        try hu.solve(rhs[k], refs[k][1]);
        try hq.solve(rhs_tall[k], refs[k][2]);
    }
    defer for (0..npat) |k| {
        spd[k].deinit();
        gen[k].deinit();
        tall[k].deinit();
        ca.free(rhs[k]);
        ca.free(rhs_tall[k]);
        for (refs[k]) |r| ca.free(r);
    };
    const Shared = struct {
        spd: []const TestCsc,
        gen: []const TestCsc,
        tall: []const TestCsc,
        refs: []const [3][]Real,
        rhs: []const []Real,
        rhs_tall: []const []Real,
        bad: std.atomic.Value(bool) = .init(false),

        fn check(s: *@This(), h: anytype, b: []const Real, want: []const Real) void {
            const x = std.heap.c_allocator.alloc(Real, want.len) catch return s.bad.store(true, .monotonic);
            defer std.heap.c_allocator.free(x);
            h.solve(b, x) catch return s.bad.store(true, .monotonic);
            if (!std.mem.eql(Real, x, want)) s.bad.store(true, .monotonic);
        }

        fn run(s: *@This(), seed: usize) void {
            const a = std.heap.c_allocator;
            for (0..3 * npat) |it| {
                const k = (seed * 3 + it * 7) % npat;
                var hc = cholesky(a, s.spd[k].view(), true) catch return s.bad.store(true, .monotonic);
                s.check(&hc, s.rhs[k], s.refs[k][0]);
                hc.deinit();
                var hu = lu(a, s.gen[k].view()) catch return s.bad.store(true, .monotonic);
                s.check(&hu, s.rhs[k], s.refs[k][1]);
                hu.deinit();
                var hq = qr(a, s.tall[k].view()) catch return s.bad.store(true, .monotonic);
                s.check(&hq, s.rhs_tall[k], s.refs[k][2]);
                hq.deinit();
            }
        }
    };
    var sh = Shared{ .spd = &spd, .gen = &gen, .tall = &tall, .refs = &refs, .rhs = &rhs, .rhs_tall = &rhs_tall };
    var threads: [6]std.Thread = undefined;
    for (&threads, 0..) |*t, i| t.* = try std.Thread.spawn(.{}, Shared.run, .{ &sh, i });
    for (threads) |t| t.join();
    try std.testing.expect(!sh.bad.load(.monotonic));
}
