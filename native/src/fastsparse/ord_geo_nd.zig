//! Geometric nested dissection (GND) for regular grid/elasticity layouts.
//!
//! Unlike the graph-based `nestedDissection` in `ord_extra.zig` (recursive
//! BFS level-structure separators on the stored pattern), this ordering uses
//! the *coordinates* of a structured tensor grid. A box of grid nodes is
//! bisected with a coordinate plane; the plane layer becomes a vertex
//! separator, the two halves are ordered recursively first, and the separator
//! is ordered last (recursively too, so an `L1 x L2` separator plane is itself
//! nested-dissected). Every grid node owns `dof_per_node` consecutive DOFs
//! (3 for 3D elasticity, 2 for 2D plane strain), which are emitted together
//! and in ascending order.
//!
//! Published references behind this construction (academic, clean-room):
//!   * George, *Nested Dissection of a Regular Finite Element Mesh*, SIAM
//!     J. Numer. Anal. 10(2), 1973 — nested dissection and its near-optimal
//!     fill on regular meshes.
//!   * Lipton, Rose & Tarjan, *Generalized Nested Dissection*, SIAM J. Numer.
//!     Anal. 16(2), 1979 — separator theory.
//!   * George & Liu, *Computer Solution of Large Sparse Positive Definite
//!     Systems*, Prentice-Hall, 1981, Ch. 8 — recursive bisection.
//!   * Karypis & Kumar, *A Fast and High Quality Multilevel Scheme for
//!     Partitioning Irregular Graphs*, SIAM J. Sci. Comput. 20(1), 1998 —
//!     multilevel/coordinate bisection context (METIS).
//!
//! The module is deliberately self-contained (it does not import `types.zig`,
//! so `zig test src/ord_geo_nd.zig` needs no generated `build_options`). The
//! companion `cli_ord_geo.zig` writes the 0-based `u64` permutation files that
//! `amd.loadPerm` / the `--ordering perm` drivers already consume.

const std = @import("std");

/// A permutation `p[new] = old` in **0-based** grid-DOF numbering, length `n`.
pub const Perm = struct {
    n: usize,
    p: []u64,

    pub fn deinit(self: *Perm, allocator: std.mem.Allocator) void {
        allocator.free(self.p);
        self.* = undefined;
    }
};

/// Ordering controls.
pub const Params = struct {
    /// Consecutive DOFs owned by each grid node (3 = 3D elasticity, 2 = 2D).
    dof_per_node: usize = 3,
    /// Stop recursing (and emit the box lexicographically) at or below this
    /// many *nodes*. `1` recurses down to a single node.
    min_size: usize = 1,
};

/// A regular tensor grid: `nx*ny*nz` nodes with `dof_per_node` DOFs each.
///
/// The generated cases carry their family and `N` in the name (`elast3d_16`,
/// `lap2d9_64`, ...). `gridShapeFromName` maps that name to the node shape the
/// natural dump numbering uses, and `stencil` is the number of nodes in the
/// full tensor-product stencil (including the node itself) used by the cheap
/// structural sanity check in `auto.zig`.
pub const GridShape = struct {
    nx: usize,
    ny: usize,
    nz: usize,
    dof_per_node: usize,
    /// Nodes in the full stencil: 5 / 9 in 2-D, 7 / 27 in 3-D.
    stencil: usize = 0,

    pub fn nodeCount(self: GridShape) usize {
        return self.nx * self.ny * self.nz;
    }

    pub fn dofCount(self: GridShape) usize {
        return self.nodeCount() * self.dof_per_node;
    }
};

/// Maximum symmetric graph degree of a perfectly regular grid with this
/// stencil: every DOF couples to all DOFs of every stencil node, so the max
/// column degree of `A ∪ Aᵀ` is `dof_per_node * stencil`.
pub fn expectedMaxDegree(shape: GridShape) usize {
    return shape.dof_per_node * shape.stencil;
}

/// Infer the grid shape from a generated case name. Recognised families:
///   * `elast3d_N` → `(N, N, N-1)`, dof 3, hex stencil 27;
///   * `elast2d_N` → `(N-1, N, 1)`, dof 2, quad stencil 9;
///   * `lap3d_N`   → `(N, N, N)`, dof 1, stencil 7;
///   * `lap2d9_N`  → `(N, N, 1)`, dof 1, stencil 9;
///   * `lap2d_N`   → `(N, N, 1)`, dof 1, stencil 5.
/// Returns `null` for any other name (randspd, arrow, unsymmetric fixtures,
/// unknown dumps).
pub fn gridShapeFromName(name: []const u8) ?GridShape {
    const Family = struct {
        prefix: []const u8,
        layout: u8,
        dof: usize,
        stencil: usize,
    };
    const families = [_]Family{
        .{ .prefix = "elast3d_", .layout = 0, .dof = 3, .stencil = 27 },
        .{ .prefix = "elast2d_", .layout = 1, .dof = 2, .stencil = 9 },
        .{ .prefix = "lap2d9_", .layout = 2, .dof = 1, .stencil = 9 },
        .{ .prefix = "lap3d_", .layout = 3, .dof = 1, .stencil = 7 },
        .{ .prefix = "lap2d_", .layout = 4, .dof = 1, .stencil = 5 },
    };
    inline for (families) |f| {
        if (std.mem.startsWith(u8, name, f.prefix)) {
            const digits = name[f.prefix.len..];
            if (digits.len == 0) return null;
            const N = std.fmt.parseInt(usize, digits, 10) catch return null;
            if (N == 0) return null;
            return switch (f.layout) {
                // Reduced 3-D elasticity: the z = 0 face is eliminated.
                0 => if (N >= 2) GridShape{ .nx = N, .ny = N, .nz = N - 1, .dof_per_node = f.dof, .stencil = f.stencil } else null,
                // Reduced 2-D elasticity: the x = 0 face is eliminated.
                1 => if (N >= 2) GridShape{ .nx = N - 1, .ny = N, .nz = 1, .dof_per_node = f.dof, .stencil = f.stencil } else null,
                // 2-D grids (5-point and 9-point share the node lattice).
                2, 4 => GridShape{ .nx = N, .ny = N, .nz = 1, .dof_per_node = f.dof, .stencil = f.stencil },
                // Full 3-D grid.
                3 => GridShape{ .nx = N, .ny = N, .nz = N, .dof_per_node = f.dof, .stencil = f.stencil },
                else => null,
            };
        }
    }
    return null;
}

/// Which axis is longest for a box (ties resolve to the lowest axis index).
fn longestAxis(ext: [3]usize) usize {
    var a: usize = 0;
    if (ext[1] > ext[a]) a = 1;
    if (ext[2] > ext[a]) a = 2;
    return a;
}

const Emitter = struct {
    allocator: std.mem.Allocator,
    params: Params,
    nx: usize,
    ny: usize,
    perm: []u64,
    pos: usize = 0,

    /// Emit `node`'s `dof_per_node` DOFs in ascending order.
    inline fn emitNode(self: *Emitter, node: usize) void {
        const base = node * self.params.dof_per_node;
        var c: usize = 0;
        while (c < self.params.dof_per_node) : (c += 1) {
            self.perm[self.pos] = base + c;
            self.pos += 1;
        }
    }

    /// Emit a box `[lo, hi)` (exclusive) in nested-dissection order.
    fn emitBox(self: *Emitter, lo: [3]usize, hi: [3]usize) void {
        var ext: [3]usize = undefined;
        var count: usize = 1;
        for (0..3) |a| {
            std.debug.assert(hi[a] >= lo[a]);
            ext[a] = hi[a] - lo[a];
            count *= ext[a];
        }
        if (count == 0) return;
        if (count <= self.params.min_size) {
            // Lexicographic leaf: z outer, x inner (node id = (z*ny + y)*nx + x).
            var z = lo[2];
            while (z < hi[2]) : (z += 1) {
                var y = lo[1];
                while (y < hi[1]) : (y += 1) {
                    var x = lo[0];
                    while (x < hi[0]) : (x += 1) {
                        self.emitNode((z * self.ny + y) * self.nx + x);
                    }
                }
            }
            return;
        }

        const a = longestAxis(ext);
        const mid = lo[a] + ext[a] / 2;

        // Left half: [lo, mid) along `a`.
        var hi_left = hi;
        hi_left[a] = mid;
        self.emitBox(lo, hi_left);

        // Right half: [mid+1, hi) along `a`.
        var lo_right = lo;
        lo_right[a] = mid + 1;
        self.emitBox(lo_right, hi);

        // Separator layer: [mid, mid+1) along `a`, ordered recursively.
        var lo_sep = lo;
        var hi_sep = hi;
        lo_sep[a] = mid;
        hi_sep[a] = mid + 1;
        self.emitBox(lo_sep, hi_sep);
    }
};

/// Geometric nested dissection of an `nx x ny x nz` node grid.
///
/// Node `(x, y, z)` has one-based id `(z*ny + y)*nx + x + 1`; its DOFs are
/// `(id-1)*dof_per_node + c`, `c in 0..dof_per_node`. Returns the 0-based
/// permutation `p[new] = old`.
pub fn geoNestedDissection(
    allocator: std.mem.Allocator,
    nx: usize,
    ny: usize,
    nz: usize,
    params: Params,
) !Perm {
    if (params.dof_per_node == 0) return error.InvalidDof;
    const nodes = std.math.mul(usize, std.math.mul(usize, nx, ny) catch return error.SizeOverflow, nz) catch
        return error.SizeOverflow;
    const n = std.math.mul(usize, nodes, params.dof_per_node) catch return error.SizeOverflow;
    if (n == 0) return error.InvalidSize;

    const p = try allocator.alloc(u64, n);
    errdefer allocator.free(p);

    var em = Emitter{
        .allocator = allocator,
        .params = params,
        .nx = nx,
        .ny = ny,
        .perm = p,
    };
    em.emitBox(.{ 0, 0, 0 }, .{ nx, ny, nz });
    if (em.pos != n) return error.InternalCount;

    return .{ .n = n, .p = p };
}

/// Convenience wrapper with the 3D-elasticity defaults (`dof = 3`).
pub fn geoNestedDissection3d(allocator: std.mem.Allocator, nx: usize, ny: usize, nz: usize) !Perm {
    return geoNestedDissection(allocator, nx, ny, nz, .{ .dof_per_node = 3, .min_size = 1 });
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

fn expectValid(n: usize, p: []const u64) !void {
    try testing.expectEqual(n, p.len);
    const seen = try testing.allocator.alloc(u8, n);
    defer testing.allocator.free(seen);
    @memset(seen, 0);
    for (p) |v| {
        try testing.expect(v < n);
        try testing.expectEqual(@as(u8, 0), seen[@intCast(v)]);
        seen[@intCast(v)] = 1;
    }
    for (seen) |v| try testing.expectEqual(@as(u8, 1), v);
}

fn expectPerm(expected: []const u64, p: *const Perm) !void {
    try testing.expectEqualSlices(u64, expected, p.p);
}

test "1D path: exact recursive-midpoint permutations (dof=1, min_size=1)" {
    const allocator = testing.allocator;
    const Params1 = Params{ .dof_per_node = 1, .min_size = 1 };
    const cases = [_]struct { L: usize, want: []const u64 }{
        .{ .L = 1, .want = &[_]u64{0} },
        .{ .L = 2, .want = &[_]u64{ 0, 1 } },
        .{ .L = 3, .want = &[_]u64{ 0, 2, 1 } },
        .{ .L = 4, .want = &[_]u64{ 0, 1, 3, 2 } },
        .{ .L = 5, .want = &[_]u64{ 0, 1, 3, 4, 2 } },
        .{ .L = 6, .want = &[_]u64{ 0, 2, 1, 4, 5, 3 } },
        .{ .L = 7, .want = &[_]u64{ 0, 2, 1, 4, 6, 5, 3 } },
        .{ .L = 8, .want = &[_]u64{ 0, 1, 3, 2, 5, 7, 6, 4 } },
    };
    for (cases) |cs| {
        var p = try geoNestedDissection(allocator, cs.L, 1, 1, Params1);
        defer p.deinit(allocator);
        try expectPerm(cs.want, &p);
        try expectValid(cs.L, p.p);
    }
}

test "2x2 plane: exact permutation (dof=1, min_size=1)" {
    const allocator = testing.allocator;
    var p = try geoNestedDissection(allocator, 2, 2, 1, .{ .dof_per_node = 1, .min_size = 1 });
    defer p.deinit(allocator);
    // Left column x=0 (nodes 0, 2) then separator column x=1 (nodes 1, 3).
    try expectPerm(&[_]u64{ 0, 2, 1, 3 }, &p);
}

test "2x2x2 cube: exact permutation (dof=1) and DOF grouping (dof=3)" {
    const allocator = testing.allocator;
    const want_nodes = [_]u64{ 0, 4, 2, 6, 1, 5, 3, 7 };

    var p1 = try geoNestedDissection(allocator, 2, 2, 2, .{ .dof_per_node = 1, .min_size = 1 });
    defer p1.deinit(allocator);
    try expectPerm(&want_nodes, &p1);

    var p3 = try geoNestedDissection(allocator, 2, 2, 2, .{ .dof_per_node = 3, .min_size = 1 });
    defer p3.deinit(allocator);
    try expectValid(24, p3.p);
    // Same node order, each node expanded to its 3 consecutive DOFs.
    for (want_nodes, 0..) |node, k| {
        try testing.expectEqual(node * 3 + 0, p3.p[3 * k + 0]);
        try testing.expectEqual(node * 3 + 1, p3.p[3 * k + 1]);
        try testing.expectEqual(node * 3 + 2, p3.p[3 * k + 2]);
    }
}

test "validity and determinism on several grid shapes" {
    const allocator = testing.allocator;
    const shapes = [_][3]usize{
        .{ 1, 1, 16 },
        .{ 4, 5, 3 },
        .{ 8, 8, 7 },
        .{ 10, 10, 9 },
        .{ 16, 16, 15 },
    };
    for (shapes) |s| {
        const nodes = s[0] * s[1] * s[2];
        const n = nodes * 3;
        var a = try geoNestedDissection(allocator, s[0], s[1], s[2], .{});
        defer a.deinit(allocator);
        try expectValid(n, a.p);

        var b = try geoNestedDissection(allocator, s[0], s[1], s[2], .{});
        defer b.deinit(allocator);
        try testing.expectEqualSlices(u64, a.p, b.p);
    }
}

test "nested structure: the separator plane is eliminated last per level" {
    const allocator = testing.allocator;
    // 3x3x1 plane, dof=1, min_size=1: split x -> left col x=0 (2D path in y),
    // separator col x=1, right col x=2. The top-level separator (col x=1) must
    // be the *last* 3 positions of the first half-block and the two side
    // columns must not be interleaved across it.
    var p = try geoNestedDissection(allocator, 3, 3, 1, .{ .dof_per_node = 1, .min_size = 1 });
    defer p.deinit(allocator);
    try expectValid(9, p.p);
    // Node id = y*3 + x. Left column nodes {0,3,6}, right {2,5,8}, sep {1,4,7}.
    // Recursion: left [0,3,6] ordered as 1D path [0,6,3]; right likewise
    // [2,8,5]; separator plane is 3x1 path [1,7,4].
    try expectPerm(&[_]u64{ 0, 6, 3, 2, 8, 5, 1, 7, 4 }, &p);
}

test "errors: zero dof and zero size" {
    const allocator = testing.allocator;
    try testing.expectError(error.InvalidDof, geoNestedDissection(allocator, 2, 2, 2, .{ .dof_per_node = 0 }));
    try testing.expectError(error.InvalidSize, geoNestedDissection(allocator, 0, 2, 2, .{}));
    // The node-count product overflows before any allocation happens.
    try testing.expectError(
        error.SizeOverflow,
        geoNestedDissection(allocator, std.math.maxInt(usize), 2, 2, .{}),
    );
}

test "gridShapeFromName: generated families and non-grid names" {
    const e3 = gridShapeFromName("elast3d_16").?;
    try testing.expect(e3.nx == 16 and e3.ny == 16 and e3.nz == 15);
    try testing.expect(e3.dof_per_node == 3 and e3.stencil == 27);
    try testing.expect(e3.dofCount() == 11520);

    const e2 = gridShapeFromName("elast2d_64").?;
    try testing.expect(e2.nx == 63 and e2.ny == 64 and e2.nz == 1);
    try testing.expect(e2.dof_per_node == 2 and e2.stencil == 9);
    try testing.expect(e2.dofCount() == 8064);

    const l3 = gridShapeFromName("lap3d_16").?;
    try testing.expect(l3.nx == 16 and l3.ny == 16 and l3.nz == 16);
    try testing.expect(l3.dof_per_node == 1 and l3.stencil == 7);

    const l2 = gridShapeFromName("lap2d_64").?;
    try testing.expect(l2.nx == 64 and l2.ny == 64 and l2.nz == 1 and l2.stencil == 5);

    const l29 = gridShapeFromName("lap2d9_64").?;
    try testing.expect(l29.nx == 64 and l29.ny == 64 and l29.nz == 1 and l29.stencil == 9);

    // The 9-point family must not be shadowed by the 5-point prefix.
    try testing.expect(gridShapeFromName("randspd_1000") == null);
    try testing.expect(gridShapeFromName("arrow_16000") == null);
    try testing.expect(gridShapeFromName("elast3d") == null);
    try testing.expect(gridShapeFromName("elast3d_0") == null);
}

test "expectedMaxDegree matches the interior degree of every family" {
    // Hand-checked against the generated dumps (see ORDERINGS.md/AUTO.md):
    // elast3d 3*27, elast2d 2*9, lap3d 7, lap2d9 9, lap2d 5.
    try testing.expectEqual(@as(usize, 81), expectedMaxDegree(gridShapeFromName("elast3d_16").?));
    try testing.expectEqual(@as(usize, 18), expectedMaxDegree(gridShapeFromName("elast2d_64").?));
    try testing.expectEqual(@as(usize, 7), expectedMaxDegree(gridShapeFromName("lap3d_16").?));
    try testing.expectEqual(@as(usize, 9), expectedMaxDegree(gridShapeFromName("lap2d9_64").?));
    try testing.expectEqual(@as(usize, 5), expectedMaxDegree(gridShapeFromName("lap2d_64").?));
}
