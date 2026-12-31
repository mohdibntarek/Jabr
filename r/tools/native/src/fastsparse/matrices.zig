//! Deterministic SPD test matrices and the little-endian CSC dump format.
//!
//! `lap2d_<N>` is the 2D 5-point Laplacian on an N x N grid (n = N^2,
//! diagonal 4, off-diagonals -1) and `lap3d_<N>` the 3D 7-point Laplacian on
//! an N x N x N grid (n = N^3, diagonal 6, off-diagonals -1).
//!
//! Both are stored as the full symmetric CSC pattern Jabr's `_symmetricize`
//! produces: both triangles, rows ascending inside every column, diagonal
//! included. Internal indices are 1-based to match Julia's `SparseMatrixCSC`
//! (`colptr[0] == 1`, `rowval` in 1..n).
//!
//! # Type parameterization
//!
//! `MatT(R, I)` is a CSC matrix whose values are `R` and whose indices are `I`
//! (1-based internally). The configured aliases `Mat = MatT(Real, Index)` pick
//! `R`/`I` from the build options in `types.zig`; every public builder has a
//! configured entry point (`buildLap2d`, ...) plus a `*With(R, I, ...)` generic
//! template so all four width combinations can be instantiated and tested in a
//! single build.
//!
//! # On-disk format
//!
//! Files are flat arrays of little-endian words; the word width is encoded in
//! the file-name suffix and therefore depends on the build configuration
//! (`types.fileSuffix`):
//!
//!   * `meta.<isuf>`     — 2 index words `[n, nnz]`
//!   * `colptr.<isuf>`   — n+1 index words, **0-based** CSC column pointers
//!   * `rowval.<isuf>`   — nnz index words, **0-based**, ascending per column
//!   * `nzval.<rsuf>`    — nnz real words, aligned with `rowval`
//!
//! with `isuf = "u64"` for `i64` (historical name; byte-identical to the old
//! `u64` files for non-negative values), `"i32"` for `i32`, and
//! `rsuf = "f64"`/`"f32"`. A build therefore reads and writes only its own
//! width; the default `f64`/`i64` build is byte-for-byte the pre-existing
//! format.
//!
//! Expected full-pattern nnz:
//!   * 2D: 5*N^2 - 4*N
//!   * 3D: 7*N^3 - 6*N^2

const std = @import("std");
const io_helpers = @import("io.zig");
const types = @import("types.zig");

/// 1-based CSC matrix generic over the value type `R` and index type `I`.
pub fn MatT(comptime R: type, comptime I: type) type {
    return struct {
        /// Grid dimension: 2 or 3.
        dim: u8,
        /// Grid points per axis (0 for a matrix loaded without a case name).
        N: u64,
        /// Matrix order n (= N^dim).
        n: u64,
        /// Stored nonzeros (both triangles, including the diagonal).
        nnz: u64,
        /// 1-based CSC column pointers, len n+1 (`colptr[0] == 1`).
        colptr: []I,
        /// 1-based row indices, len nnz, ascending within each column.
        rowval: []I,
        /// Values aligned with `rowval`.
        nzval: []R,

        const Self = @This();

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            allocator.free(self.colptr);
            allocator.free(self.rowval);
            allocator.free(self.nzval);
            self.* = undefined;
        }
    };
}

/// Matrix type built with the configured `types.Real` / `types.Index`.
pub const Mat = MatT(types.Real, types.Index);

/// Deterministic matrix families: Laplacians (5/9-point, 2D/3D), Q1 linear
/// elasticity, a random diagonally-dominant SPD family, and an arrowhead.
pub const Kind = enum { lap2d, lap3d, lap2d9, elast2d, elast3d, randspd, arrow };

pub fn kindTag(kind: Kind) []const u8 {
    return switch (kind) {
        .lap2d => "lap2d",
        .lap3d => "lap3d",
        .lap2d9 => "lap2d9",
        .elast2d => "elast2d",
        .elast3d => "elast3d",
        .randspd => "randspd",
        .arrow => "arrow",
    };
}

/// Grid dimension; 0 for the non-grid families (`randspd`, `arrow`).
pub fn kindDim(kind: Kind) u8 {
    return switch (kind) {
        .lap2d, .lap2d9, .elast2d => 2,
        .lap3d, .elast3d => 3,
        .randspd, .arrow => 0,
    };
}

/// Configured-type dispatch (the historical `build`).
pub fn build(allocator: std.mem.Allocator, kind: Kind, N: u64) !Mat {
    return buildWith(types.Real, types.Index, allocator, kind, N);
}

/// Generic dispatch over the value/index types.
pub fn buildWith(comptime R: type, comptime I: type, allocator: std.mem.Allocator, kind: Kind, N: u64) !MatT(R, I) {
    return switch (kind) {
        .lap2d => buildLap2dWith(R, I, allocator, N),
        .lap3d => buildLap3dWith(R, I, allocator, N),
        .lap2d9 => buildLap2d9With(R, I, allocator, N),
        .elast2d => buildElast2dWith(R, I, allocator, N),
        .elast3d => buildElast3dWith(R, I, allocator, N),
        .randspd => buildRandspdWith(R, I, allocator, N),
        .arrow => buildArrowWith(R, I, allocator, N),
    };
}

fn checkedMul(a: u64, b: u64) !u64 {
    return std.math.mul(u64, a, b);
}

fn toUsize(v: u64) !usize {
    return std.math.cast(usize, v) orelse error.SizeOverflow;
}

/// `v` as the index type `I`, or `error.SizeOverflow`.
fn toIndexChecked(comptime I: type, v: u64) !I {
    return std.math.cast(I, v) orelse error.SizeOverflow;
}

/// Every index value written is in `1..nnz+1` (pointers) or `1..n` (rows), so
/// both `n` and `nnz+1` must fit the index type.
fn checkIndicesFit(comptime I: type, n: u64, nnz: u64) !void {
    if (!types.fitsIndex(I, n)) return error.SizeOverflow;
    if (nnz == std.math.maxInt(u64)) return error.SizeOverflow;
    if (!types.fitsIndex(I, nnz + 1)) return error.SizeOverflow;
}

// ---------------------------------------------------------------------------
// 2D 5-point Laplacian
// ---------------------------------------------------------------------------

pub fn buildLap2d(allocator: std.mem.Allocator, N: u64) !Mat {
    return buildLap2dWith(types.Real, types.Index, allocator, N);
}

pub fn buildLap2dWith(comptime R: type, comptime I: type, allocator: std.mem.Allocator, N: u64) !MatT(R, I) {
    if (N == 0) return error.InvalidSize;
    const n64 = try checkedMul(N, N);
    const nnz64 = try std.math.sub(u64, try checkedMul(5, n64), try checkedMul(4, N));
    try checkIndicesFit(I, n64, nnz64);
    const n = try toUsize(n64);
    const Ns = try toUsize(N);
    const nnz = try toUsize(nnz64);

    const colptr = try allocator.alloc(I, n + 1);
    errdefer allocator.free(colptr);
    const rowval = try allocator.alloc(I, nnz);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(R, nnz);
    errdefer allocator.free(nzval);

    var pos: usize = 0;
    colptr[0] = 1;
    var iy: usize = 0;
    while (iy < Ns) : (iy += 1) {
        var ix: usize = 0;
        while (ix < Ns) : (ix += 1) {
            const j = iy * Ns + ix;
            colptr[j] = @intCast(pos + 1);
            // 1-based rows ascending: y-1 < x-1 < diag < x+1 < y+1.
            if (iy > 0) {
                rowval[pos] = @intCast(j - Ns + 1);
                nzval[pos] = -1.0;
                pos += 1;
            }
            if (ix > 0) {
                rowval[pos] = @intCast(j); // (j - 1) + 1
                nzval[pos] = -1.0;
                pos += 1;
            }
            rowval[pos] = @intCast(j + 1);
            nzval[pos] = 4.0;
            pos += 1;
            if (ix + 1 < Ns) {
                rowval[pos] = @intCast(j + 2);
                nzval[pos] = -1.0;
                pos += 1;
            }
            if (iy + 1 < Ns) {
                rowval[pos] = @intCast(j + Ns + 1);
                nzval[pos] = -1.0;
                pos += 1;
            }
        }
    }
    colptr[n] = @intCast(pos + 1);
    std.debug.assert(pos == nnz);

    return .{
        .dim = 2,
        .N = N,
        .n = n64,
        .nnz = nnz64,
        .colptr = colptr,
        .rowval = rowval,
        .nzval = nzval,
    };
}

// ---------------------------------------------------------------------------
// 3D 7-point Laplacian
// ---------------------------------------------------------------------------

pub fn buildLap3d(allocator: std.mem.Allocator, N: u64) !Mat {
    return buildLap3dWith(types.Real, types.Index, allocator, N);
}

pub fn buildLap3dWith(comptime R: type, comptime I: type, allocator: std.mem.Allocator, N: u64) !MatT(R, I) {
    if (N == 0) return error.InvalidSize;
    const n2 = try checkedMul(N, N);
    const n64 = try checkedMul(n2, N);
    const nnz64 = try std.math.sub(u64, try checkedMul(7, n64), try checkedMul(6, n2));
    try checkIndicesFit(I, n64, nnz64);
    const n = try toUsize(n64);
    const n2s = try toUsize(n2);
    const Ns = try toUsize(N);
    const nnz = try toUsize(nnz64);

    const colptr = try allocator.alloc(I, n + 1);
    errdefer allocator.free(colptr);
    const rowval = try allocator.alloc(I, nnz);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(R, nnz);
    errdefer allocator.free(nzval);

    var pos: usize = 0;
    colptr[0] = 1;
    var iz: usize = 0;
    while (iz < Ns) : (iz += 1) {
        var iy: usize = 0;
        while (iy < Ns) : (iy += 1) {
            var ix: usize = 0;
            while (ix < Ns) : (ix += 1) {
                const j = (iz * Ns + iy) * Ns + ix;
                colptr[j] = @intCast(pos + 1);
                // 1-based rows ascending: z-1 < y-1 < x-1 < diag < x+1 < y+1 < z+1.
                if (iz > 0) {
                    rowval[pos] = @intCast(j - n2s + 1);
                    nzval[pos] = -1.0;
                    pos += 1;
                }
                if (iy > 0) {
                    rowval[pos] = @intCast(j - Ns + 1);
                    nzval[pos] = -1.0;
                    pos += 1;
                }
                if (ix > 0) {
                    rowval[pos] = @intCast(j); // (j - 1) + 1
                    nzval[pos] = -1.0;
                    pos += 1;
                }
                rowval[pos] = @intCast(j + 1);
                nzval[pos] = 6.0;
                pos += 1;
                if (ix + 1 < Ns) {
                    rowval[pos] = @intCast(j + 2);
                    nzval[pos] = -1.0;
                    pos += 1;
                }
                if (iy + 1 < Ns) {
                    rowval[pos] = @intCast(j + Ns + 1);
                    nzval[pos] = -1.0;
                    pos += 1;
                }
                if (iz + 1 < Ns) {
                    rowval[pos] = @intCast(j + n2s + 1);
                    nzval[pos] = -1.0;
                    pos += 1;
                }
            }
        }
    }
    colptr[n] = @intCast(pos + 1);
    std.debug.assert(pos == nnz);

    return .{
        .dim = 3,
        .N = N,
        .n = n64,
        .nnz = nnz64,
        .colptr = colptr,
        .rowval = rowval,
        .nzval = nzval,
    };
}

// ---------------------------------------------------------------------------
// Dump / load
// ---------------------------------------------------------------------------

/// Configured-width dump; see the module header for the file-name suffixes.
pub fn dump(
    m: *const Mat,
    io: std.Io,
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    case: []const u8,
) !void {
    return dumpWith(types.Real, types.Index, m, io, allocator, dir, case);
}

/// Generic-width dump: `meta`/`colptr`/`rowval` as index words, `nzval` as
/// real words, all little-endian 0-based.
pub fn dumpWith(
    comptime R: type,
    comptime I: type,
    m: *const MatT(R, I),
    io: std.Io,
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    case: []const u8,
) !void {
    const isuf = types.fileSuffix(I);
    const rsuf = types.fileSuffix(R);
    var pathbuf: [512]u8 = undefined;
    try dir.createDirPath(io, case);

    const meta = [2]I{ try toIndexChecked(I, m.n), try toIndexChecked(I, m.nnz) };
    try io_helpers.writeInts(I, io, dir, try std.fmt.bufPrint(&pathbuf, "{s}/meta.{s}", .{ case, isuf }), &meta);

    const colptr0 = try allocator.alloc(I, m.colptr.len);
    defer allocator.free(colptr0);
    for (m.colptr, 0..) |v, i| colptr0[i] = v - 1;
    try io_helpers.writeInts(I, io, dir, try std.fmt.bufPrint(&pathbuf, "{s}/colptr.{s}", .{ case, isuf }), colptr0);

    const rowval0 = try allocator.alloc(I, m.rowval.len);
    defer allocator.free(rowval0);
    for (m.rowval, 0..) |v, i| rowval0[i] = v - 1;
    try io_helpers.writeInts(I, io, dir, try std.fmt.bufPrint(&pathbuf, "{s}/rowval.{s}", .{ case, isuf }), rowval0);

    try io_helpers.writeReals(R, io, dir, try std.fmt.bufPrint(&pathbuf, "{s}/nzval.{s}", .{ case, rsuf }), m.nzval);
}

/// Configured-width load (companion of `dump`).
pub fn load(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    case: []const u8,
) !Mat {
    return loadWith(types.Real, types.Index, allocator, io, dir, case);
}

/// Load a generic-width matrix written by `dumpWith`. The returned matrix is
/// validated (monotone column pointers, in-range rows) but `dim`/`N` are left
/// 0 since the files do not carry the case name.
pub fn loadWith(
    comptime R: type,
    comptime I: type,
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    case: []const u8,
) !MatT(R, I) {
    const isuf = types.fileSuffix(I);
    const rsuf = types.fileSuffix(R);
    var pathbuf: [512]u8 = undefined;

    const meta = try io_helpers.readIntsAlloc(
        I,
        io,
        allocator,
        dir,
        try std.fmt.bufPrint(&pathbuf, "{s}/meta.{s}", .{ case, isuf }),
        2,
    );
    defer allocator.free(meta);
    const n64 = std.math.cast(u64, meta[0]) orelse return error.BadMeta;
    const nnz64 = std.math.cast(u64, meta[1]) orelse return error.BadMeta;
    const n = try toUsize(n64);
    const nnz = try toUsize(nnz64);
    if (n == 0) return error.BadMeta;

    const colptr = try io_helpers.readIntsAlloc(
        I,
        io,
        allocator,
        dir,
        try std.fmt.bufPrint(&pathbuf, "{s}/colptr.{s}", .{ case, isuf }),
        n + 1,
    );
    errdefer allocator.free(colptr);
    const rowval = try io_helpers.readIntsAlloc(
        I,
        io,
        allocator,
        dir,
        try std.fmt.bufPrint(&pathbuf, "{s}/rowval.{s}", .{ case, isuf }),
        nnz,
    );
    errdefer allocator.free(rowval);
    const nzval = try io_helpers.readRealsAlloc(
        R,
        io,
        allocator,
        dir,
        try std.fmt.bufPrint(&pathbuf, "{s}/nzval.{s}", .{ case, rsuf }),
        nnz,
    );
    errdefer allocator.free(nzval);

    // 0-based dumps -> 1-based in-memory CSC.
    for (colptr) |*v| v.* += 1;
    for (rowval) |*v| v.* += 1;

    try validate(I, colptr, rowval, n, nnz);
    return .{
        .dim = 0,
        .N = 0,
        .n = n64,
        .nnz = nnz64,
        .colptr = colptr,
        .rowval = rowval,
        .nzval = nzval,
    };
}

fn validate(comptime I: type, colptr: []const I, rowval: []const I, n: usize, nnz: usize) !void {
    if (colptr.len != n + 1) return error.BadColptr;
    const first = std.math.cast(u64, colptr[0]) orelse return error.BadColptr;
    if (first != 1) return error.BadColptr;
    const last = std.math.cast(u64, colptr[n]) orelse return error.BadColptr;
    if (last != @as(u64, @intCast(nnz)) + 1) return error.BadColptr;
    for (0..n) |j| {
        const a = std.math.cast(u64, colptr[j]) orelse return error.BadColptr;
        const b = std.math.cast(u64, colptr[j + 1]) orelse return error.BadColptr;
        if (a < 1) return error.BadColptr;
        if (a > b) return error.BadColptr;
    }
    for (rowval) |r| {
        const rv = std.math.cast(u64, r) orelse return error.BadRowval;
        if (rv < 1 or rv > @as(u64, @intCast(n))) return error.BadRowval;
    }
}

// ---------------------------------------------------------------------------
// Q1 linear elasticity (3D trilinear hex, 2D bilinear quad plane strain)
//
// Textbook Q1 elements (Zienkiewicz & Taylor; Hughes): uniform N x N (x N)
// node grid of side 1, h = 1/(N-1), E = 1, nu = 0.3, full 2x2(x2) Gauss
// integration (weights 1). DOF ordering: 3D `dof = 3*node + d`,
// `node = (k*N + j)*N + i`, d = (ux, uy, uz); 2D `dof = 2*node + d`,
// `node = j*N + i`, d = (ux, uy). The element blocks are assembled as COO and
// summed/deduplicated with a linear counting sort, then the fixed face is
// eliminated (3D: nodes with k = 0; 2D: nodes with i = 0) and the free DOFs
// are renumbered contiguously. Element arithmetic is f64 throughout; `R` only
// controls the stored matrix values.
// ---------------------------------------------------------------------------

const elast_E: f64 = 1.0;
const elast_nu: f64 = 0.3;

fn elastLambda() f64 {
    return elast_E * elast_nu / ((1.0 + elast_nu) * (1.0 - 2.0 * elast_nu));
}

fn elastMu() f64 {
    return elast_E / (2.0 * (1.0 + elast_nu));
}

/// 24x24 trilinear hex (Q1) stiffness on a cube of side h; engineering
/// strains [exx, eyy, ezz, gxy, gyz, gxz].
fn hexElementStiffness(h: f64) [24][24]f64 {
    const lam = elastLambda();
    const mu = elastMu();
    var D = std.mem.zeroes([6][6]f64);
    D[0][0] = lam + 2.0 * mu;
    D[0][1] = lam;
    D[0][2] = lam;
    D[1][0] = lam;
    D[1][1] = lam + 2.0 * mu;
    D[1][2] = lam;
    D[2][0] = lam;
    D[2][1] = lam;
    D[2][2] = lam + 2.0 * mu;
    D[3][3] = mu;
    D[4][4] = mu;
    D[5][5] = mu;

    const detJ = (h / 2.0) * (h / 2.0) * (h / 2.0);
    const g: f64 = 1.0 / @sqrt(3.0);
    var Ke = std.mem.zeroes([24][24]f64);
    var gz: usize = 0;
    while (gz < 2) : (gz += 1) {
        const zeta = if (gz == 0) -g else g;
        var gy: usize = 0;
        while (gy < 2) : (gy += 1) {
            const eta = if (gy == 0) -g else g;
            var gx: usize = 0;
            while (gx < 2) : (gx += 1) {
                const xi = if (gx == 0) -g else g;
                var B = std.mem.zeroes([6][24]f64);
                var a: usize = 0;
                while (a < 8) : (a += 1) {
                    const ix = @as(f64, @floatFromInt(a & 1));
                    const iy = @as(f64, @floatFromInt((a >> 1) & 1));
                    const iz = @as(f64, @floatFromInt((a >> 2) & 1));
                    const sx = 2.0 * ix - 1.0;
                    const sy = 2.0 * iy - 1.0;
                    const sz = 2.0 * iz - 1.0;
                    const sf = 2.0 / h; // d/dx = (2/h) d/dxi
                    const dNx = sf * sx * (1.0 + sy * eta) * (1.0 + sz * zeta) / 8.0;
                    const dNy = sf * (1.0 + sx * xi) * sy * (1.0 + sz * zeta) / 8.0;
                    const dNz = sf * (1.0 + sx * xi) * (1.0 + sy * eta) * sz / 8.0;
                    const c0 = 3 * a;
                    B[0][c0] = dNx;
                    B[1][c0 + 1] = dNy;
                    B[2][c0 + 2] = dNz;
                    B[3][c0] = dNy;
                    B[3][c0 + 1] = dNx;
                    B[4][c0 + 1] = dNz;
                    B[4][c0 + 2] = dNy;
                    B[5][c0] = dNz;
                    B[5][c0 + 2] = dNx;
                }
                var DB = std.mem.zeroes([6][24]f64);
                for (0..6) |r| {
                    for (0..24) |c| {
                        var s: f64 = 0;
                        for (0..6) |kk| s += D[r][kk] * B[kk][c];
                        DB[r][c] = s;
                    }
                }
                for (0..24) |r| {
                    for (0..24) |c| {
                        var s: f64 = 0;
                        for (0..6) |kk| s += B[kk][r] * DB[kk][c];
                        Ke[r][c] += s * detJ;
                    }
                }
            }
        }
    }
    return Ke;
}

/// 8x8 bilinear quad (Q1) plane-strain stiffness on a square of side h;
/// strains [exx, eyy, gxy].
fn quadElementStiffness(h: f64) [8][8]f64 {
    const nu = elast_nu;
    const fac = elast_E / ((1.0 + nu) * (1.0 - 2.0 * nu));
    var D = std.mem.zeroes([3][3]f64);
    D[0][0] = fac * (1.0 - nu);
    D[0][1] = fac * nu;
    D[1][0] = fac * nu;
    D[1][1] = fac * (1.0 - nu);
    D[2][2] = fac * (1.0 - 2.0 * nu) / 2.0;

    const detJ = (h / 2.0) * (h / 2.0);
    const g: f64 = 1.0 / @sqrt(3.0);
    var Ke = std.mem.zeroes([8][8]f64);
    var gy: usize = 0;
    while (gy < 2) : (gy += 1) {
        const eta = if (gy == 0) -g else g;
        var gx: usize = 0;
        while (gx < 2) : (gx += 1) {
            const xi = if (gx == 0) -g else g;
            var B = std.mem.zeroes([3][8]f64);
            var a: usize = 0;
            while (a < 4) : (a += 1) {
                const ix = @as(f64, @floatFromInt(a & 1));
                const iy = @as(f64, @floatFromInt((a >> 1) & 1));
                const sx = 2.0 * ix - 1.0;
                const sy = 2.0 * iy - 1.0;
                const sf = 2.0 / h;
                const dNx = sf * sx * (1.0 + sy * eta) / 4.0;
                const dNy = sf * (1.0 + sx * xi) * sy / 4.0;
                const c0 = 2 * a;
                B[0][c0] = dNx;
                B[1][c0 + 1] = dNy;
                B[2][c0] = dNy;
                B[2][c0 + 1] = dNx;
            }
            var DB = std.mem.zeroes([3][8]f64);
            for (0..3) |r| {
                for (0..8) |c| {
                    var s: f64 = 0;
                    for (0..3) |kk| s += D[r][kk] * B[kk][c];
                    DB[r][c] = s;
                }
            }
            for (0..8) |r| {
                for (0..8) |c| {
                    var s: f64 = 0;
                    for (0..3) |kk| s += B[kk][r] * DB[kk][c];
                    Ke[r][c] += s * detJ;
                }
            }
        }
    }
    return Ke;
}

/// COO -> full-symmetric CSC: linear counting sort groups entries by column,
/// duplicate (row, column) values are summed, and each column is finished with
/// a bounded insertion sort (columns hold one element stencil). `rows`/`cols`
/// are 0-based; the returned Mat has 1-based internal indices.
fn cooToMatWith(
    comptime R: type,
    comptime I: type,
    allocator: std.mem.Allocator,
    kind: Kind,
    N: u64,
    n: usize,
    rows: []const u32,
    cols: []const u32,
    vals: []const R,
) !MatT(R, I) {
    const m = rows.len;
    try checkIndicesFit(I, n, n);

    // 1) counting sort the COO entries by column (group boundaries in `start`)
    const start = try allocator.alloc(u64, n + 1);
    defer allocator.free(start);
    @memset(start, 0);
    for (cols) |c| start[c + 1] += 1;
    for (1..n + 1) |j| start[j] += start[j - 1];
    const cursor = try allocator.alloc(u64, n);
    defer allocator.free(cursor);
    for (0..n) |j| cursor[j] = start[j];
    const rows_g = try allocator.alloc(u32, m);
    defer allocator.free(rows_g);
    const vals_g = try allocator.alloc(R, m);
    defer allocator.free(vals_g);
    for (rows, cols, vals) |r, c, v| {
        const p: usize = @intCast(cursor[c]);
        cursor[c] += 1;
        rows_g[p] = r;
        vals_g[p] = v;
    }

    // 2) count the distinct rows per column; columns are contiguous now
    const prefix = try allocator.alloc(u64, n + 1);
    defer allocator.free(prefix);
    @memset(prefix, 0);
    const seen = try allocator.alloc(u32, n);
    defer allocator.free(seen);
    @memset(seen, 0);
    for (0..n) |c| {
        const stamp: u32 = @intCast(c + 1);
        var p: usize = @intCast(start[c]);
        const end: usize = @intCast(start[c + 1]);
        while (p < end) : (p += 1) {
            const r = rows_g[p];
            if (seen[r] != stamp) {
                seen[r] = stamp;
                prefix[c + 1] += 1;
            }
        }
    }
    for (1..n + 1) |j| prefix[j] += prefix[j - 1];
    const nnz: usize = @intCast(prefix[n]);
    try checkIndicesFit(I, n, nnz);

    const colptr = try allocator.alloc(I, n + 1);
    errdefer allocator.free(colptr);
    for (0..n + 1) |j| colptr[j] = @intCast(prefix[j] + 1);
    const rowval = try allocator.alloc(I, nnz);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(R, nnz);
    errdefer allocator.free(nzval);

    // 3) fill, summing duplicates, then sort rows ascending per column
    const seen2 = try allocator.alloc(u32, n);
    defer allocator.free(seen2);
    @memset(seen2, 0);
    const slot = try allocator.alloc(u64, n);
    defer allocator.free(slot);
    for (0..n) |j| cursor[j] = prefix[j];
    for (0..n) |c| {
        const stamp: u32 = @intCast(c + 1);
        var p: usize = @intCast(start[c]);
        const end: usize = @intCast(start[c + 1]);
        while (p < end) : (p += 1) {
            const r = rows_g[p];
            const v = vals_g[p];
            if (seen2[r] != stamp) {
                seen2[r] = stamp;
                const q: usize = @intCast(cursor[c]);
                cursor[c] += 1;
                rowval[q] = @intCast(r + 1); // 1-based rows
                nzval[q] = v;
                slot[r] = cursor[c] - 1;
            } else {
                nzval[@intCast(slot[r])] += v;
            }
        }
    }
    for (0..n) |c| {
        const cstart: usize = @intCast(prefix[c]);
        const cend: usize = @intCast(prefix[c + 1]);
        var i = cstart + 1;
        while (i < cend) : (i += 1) {
            const ri = rowval[i];
            const vi = nzval[i];
            var j = i;
            while (j > cstart and rowval[j - 1] > ri) : (j -= 1) {
                rowval[j] = rowval[j - 1];
                nzval[j] = nzval[j - 1];
            }
            rowval[j] = ri;
            nzval[j] = vi;
        }
    }

    return .{
        .dim = kindDim(kind),
        .N = N,
        .n = n,
        .nnz = nnz,
        .colptr = colptr,
        .rowval = rowval,
        .nzval = nzval,
    };
}

/// Configured-type unreduced 3D elasticity matrix (all DOFs, fixed face kept).
pub fn buildElast3dFull(allocator: std.mem.Allocator, N: u64) !Mat {
    return buildElast3dFullWith(types.Real, types.Index, allocator, N);
}

pub fn buildElast3dFullWith(comptime R: type, comptime I: type, allocator: std.mem.Allocator, N: u64) !MatT(R, I) {
    if (N < 2) return error.InvalidSize;
    const nn = try checkedMul(try checkedMul(N, N), N); // nodes
    const dof64 = try checkedMul(3, nn);
    const n = try toUsize(dof64);
    if (n > std.math.maxInt(u32)) return error.SizeOverflow;

    const nm1 = N - 1;
    const nelem = try checkedMul(try checkedMul(nm1, nm1), nm1);
    const coo_len = try toUsize(try checkedMul(576, nelem));
    const rows = try allocator.alloc(u32, coo_len);
    defer allocator.free(rows);
    const cols = try allocator.alloc(u32, coo_len);
    defer allocator.free(cols);
    const vals = try allocator.alloc(R, coo_len);
    defer allocator.free(vals);

    const h = 1.0 / @as(f64, @floatFromInt(N - 1));
    const Ke = hexElementStiffness(h);

    var e: usize = 0;
    var kk: usize = 0;
    const nm1s: usize = @intCast(nm1);
    const Ns: usize = @intCast(N);
    while (kk < nm1s) : (kk += 1) {
        var jj: usize = 0;
        while (jj < nm1s) : (jj += 1) {
            var ii: usize = 0;
            while (ii < nm1s) : (ii += 1) {
                var base: [8]u32 = undefined;
                var a: usize = 0;
                while (a < 8) : (a += 1) {
                    const ix = a & 1;
                    const iy = (a >> 1) & 1;
                    const iz = (a >> 2) & 1;
                    const node = ((kk + iz) * Ns + (jj + iy)) * Ns + (ii + ix);
                    base[a] = @intCast(3 * node);
                }
                // Mirror the lower triangle so the assembled matrix is exactly
                // symmetric (same value written to both (i,j) and (j,i)).
                var r: usize = 0;
                while (r < 24) : (r += 1) {
                    var c: usize = 0;
                    while (c <= r) : (c += 1) {
                        const gr = base[r / 3] + @as(u32, @intCast(r % 3));
                        const gc = base[c / 3] + @as(u32, @intCast(c % 3));
                        rows[e] = gr;
                        cols[e] = gc;
                        vals[e] = @floatCast(Ke[r][c]);
                        e += 1;
                        if (r != c) {
                            rows[e] = gc;
                            cols[e] = gr;
                            vals[e] = @floatCast(Ke[r][c]);
                            e += 1;
                        }
                    }
                }
            }
        }
    }
    std.debug.assert(e == coo_len);
    return cooToMatWith(R, I, allocator, .elast3d, N, n, rows, cols, vals);
}

/// Configured-type unreduced 2D plane-strain elasticity matrix.
pub fn buildElast2dFull(allocator: std.mem.Allocator, N: u64) !Mat {
    return buildElast2dFullWith(types.Real, types.Index, allocator, N);
}

pub fn buildElast2dFullWith(comptime R: type, comptime I: type, allocator: std.mem.Allocator, N: u64) !MatT(R, I) {
    if (N < 2) return error.InvalidSize;
    const nn = try checkedMul(N, N);
    const dof64 = try checkedMul(2, nn);
    const n = try toUsize(dof64);
    if (n > std.math.maxInt(u32)) return error.SizeOverflow;

    const nm1 = N - 1;
    const nelem = try checkedMul(nm1, nm1);
    const coo_len = try toUsize(try checkedMul(64, nelem));
    const rows = try allocator.alloc(u32, coo_len);
    defer allocator.free(rows);
    const cols = try allocator.alloc(u32, coo_len);
    defer allocator.free(cols);
    const vals = try allocator.alloc(R, coo_len);
    defer allocator.free(vals);

    const h = 1.0 / @as(f64, @floatFromInt(N - 1));
    const Ke = quadElementStiffness(h);

    var e: usize = 0;
    var jj: usize = 0;
    const nm1s: usize = @intCast(nm1);
    const Ns: usize = @intCast(N);
    while (jj < nm1s) : (jj += 1) {
        var ii: usize = 0;
        while (ii < nm1s) : (ii += 1) {
            var base: [4]u32 = undefined;
            var a: usize = 0;
            while (a < 4) : (a += 1) {
                const ix = a & 1;
                const iy = (a >> 1) & 1;
                const node = (jj + iy) * Ns + (ii + ix);
                base[a] = @intCast(2 * node);
            }
            var r: usize = 0;
            while (r < 8) : (r += 1) {
                var c: usize = 0;
                while (c <= r) : (c += 1) {
                    const gr = base[r / 2] + @as(u32, @intCast(r % 2));
                    const gc = base[c / 2] + @as(u32, @intCast(c % 2));
                    rows[e] = gr;
                    cols[e] = gc;
                    vals[e] = @floatCast(Ke[r][c]);
                    e += 1;
                    if (r != c) {
                        rows[e] = gc;
                        cols[e] = gr;
                        vals[e] = @floatCast(Ke[r][c]);
                        e += 1;
                    }
                }
            }
        }
    }
    std.debug.assert(e == coo_len);
    return cooToMatWith(R, I, allocator, .elast2d, N, n, rows, cols, vals);
}

/// Eliminate the fixed face and renumber the free DOFs contiguously.
fn reduceFixedFaceWith(comptime R: type, comptime I: type, allocator: std.mem.Allocator, full: *const MatT(R, I), kind: Kind, N: u64) !MatT(R, I) {
    const nf = try toUsize(full.n);
    const no: u64 = std.math.maxInt(u64);
    const map = try allocator.alloc(u64, nf);
    defer allocator.free(map);
    @memset(map, no);
    var nred: u64 = 0;
    for (0..nf) |dof| {
        const d = @as(u64, @intCast(dof));
        const fixed = switch (kind) {
            .elast3d => (d / 3) / (N * N) == 0,
            .elast2d => (d / 2) % N == 0,
            else => unreachable,
        };
        if (!fixed) {
            map[dof] = nred;
            nred += 1;
        }
    }
    const nr = try toUsize(nred);

    const prefix = try allocator.alloc(u64, nr + 1);
    defer allocator.free(prefix);
    @memset(prefix, 0);
    for (0..nf) |c| {
        if (map[c] == no) continue;
        const nc: usize = @intCast(map[c]);
        var p: usize = @intCast(full.colptr[c] - 1);
        const end: usize = @intCast(full.colptr[c + 1] - 1);
        while (p < end) : (p += 1) {
            const r: usize = @intCast(full.rowval[p] - 1);
            if (map[r] != no) prefix[nc + 1] += 1;
        }
    }
    for (1..nr + 1) |j| prefix[j] += prefix[j - 1];
    const nnz: usize = @intCast(prefix[nr]);
    try checkIndicesFit(I, nred, nnz);

    const colptr = try allocator.alloc(I, nr + 1);
    errdefer allocator.free(colptr);
    for (0..nr + 1) |j| colptr[j] = @intCast(prefix[j] + 1);
    const rowval = try allocator.alloc(I, nnz);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(R, nnz);
    errdefer allocator.free(nzval);

    const cursor = try allocator.alloc(u64, nr);
    defer allocator.free(cursor);
    for (0..nr) |j| cursor[j] = prefix[j];
    for (0..nf) |c| {
        if (map[c] == no) continue;
        const nc: usize = @intCast(map[c]);
        var p: usize = @intCast(full.colptr[c] - 1);
        const end: usize = @intCast(full.colptr[c + 1] - 1);
        while (p < end) : (p += 1) {
            const r: usize = @intCast(full.rowval[p] - 1);
            if (map[r] == no) continue;
            const pos: usize = @intCast(cursor[nc]);
            cursor[nc] += 1;
            rowval[pos] = @intCast(map[r] + 1); // 1-based reduced row
            nzval[pos] = full.nzval[p];
        }
    }

    return .{
        .dim = kindDim(kind),
        .N = N,
        .n = nred,
        .nnz = nnz,
        .colptr = colptr,
        .rowval = rowval,
        .nzval = nzval,
    };
}

/// Configured-type reduced (fixed-face eliminated) 3D elasticity matrix.
pub fn buildElast3d(allocator: std.mem.Allocator, N: u64) !Mat {
    return buildElast3dWith(types.Real, types.Index, allocator, N);
}

pub fn buildElast3dWith(comptime R: type, comptime I: type, allocator: std.mem.Allocator, N: u64) !MatT(R, I) {
    var full = try buildElast3dFullWith(R, I, allocator, N);
    defer full.deinit(allocator);
    return reduceFixedFaceWith(R, I, allocator, &full, .elast3d, N);
}

/// Configured-type reduced (fixed-face eliminated) 2D elasticity matrix.
pub fn buildElast2d(allocator: std.mem.Allocator, N: u64) !Mat {
    return buildElast2dWith(types.Real, types.Index, allocator, N);
}

pub fn buildElast2dWith(comptime R: type, comptime I: type, allocator: std.mem.Allocator, N: u64) !MatT(R, I) {
    var full = try buildElast2dFullWith(R, I, allocator, N);
    defer full.deinit(allocator);
    return reduceFixedFaceWith(R, I, allocator, &full, .elast2d, N);
}

// ---------------------------------------------------------------------------
// 2D 9-point Laplacian
// ---------------------------------------------------------------------------

/// 2D 9-point Laplacian on an N x N grid: center 20, axis neighbours -4,
/// diagonal neighbours -1, out-of-range offsets dropped at the boundary.
/// Full-pattern nnz = (3N-2)^2.
pub fn buildLap2d9(allocator: std.mem.Allocator, N: u64) !Mat {
    return buildLap2d9With(types.Real, types.Index, allocator, N);
}

pub fn buildLap2d9With(comptime R: type, comptime I: type, allocator: std.mem.Allocator, N: u64) !MatT(R, I) {
    if (N == 0) return error.InvalidSize;
    const n64 = try checkedMul(N, N);
    const base = try std.math.sub(u64, try checkedMul(3, N), 2);
    const nnz64 = try checkedMul(base, base);
    try checkIndicesFit(I, n64, nnz64);
    const n = try toUsize(n64);
    const Ns = try toUsize(N);
    const nnz = try toUsize(nnz64);

    const colptr = try allocator.alloc(I, n + 1);
    errdefer allocator.free(colptr);
    const rowval = try allocator.alloc(I, nnz);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(R, nnz);
    errdefer allocator.free(nzval);

    const Ns_i: i64 = @intCast(N);
    var pos: usize = 0;
    colptr[0] = 1;
    var iy: usize = 0;
    while (iy < Ns) : (iy += 1) {
        var ix: usize = 0;
        while (ix < Ns) : (ix += 1) {
            const j = iy * Ns + ix;
            colptr[j] = @intCast(pos + 1);
            // collect the up-to-9 stencil rows, insertion-sorted ascending
            var rows: [9]I = undefined;
            var vals: [9]R = undefined;
            var cnt: usize = 0;
            var dy: i64 = -1;
            while (dy <= 1) : (dy += 1) {
                var dx: i64 = -1;
                while (dx <= 1) : (dx += 1) {
                    const yy = @as(i64, @intCast(iy)) + dy;
                    const xx = @as(i64, @intCast(ix)) + dx;
                    if (yy < 0 or yy >= Ns_i or xx < 0 or xx >= Ns_i) continue;
                    const r = @as(u64, @intCast(yy)) * N + @as(u64, @intCast(xx));
                    const v: R = if (dx == 0 and dy == 0)
                        20.0
                    else if (dx == 0 or dy == 0)
                        -4.0
                    else
                        -1.0;
                    var q = cnt;
                    while (q > 0 and rows[q - 1] > r) : (q -= 1) {
                        rows[q] = rows[q - 1];
                        vals[q] = vals[q - 1];
                    }
                    rows[q] = @intCast(r);
                    vals[q] = v;
                    cnt += 1;
                }
            }
            for (0..cnt) |t| {
                rowval[pos] = rows[t] + 1;
                nzval[pos] = vals[t];
                pos += 1;
            }
        }
    }
    colptr[n] = @intCast(pos + 1);
    std.debug.assert(pos == nnz);
    return .{
        .dim = 2,
        .N = N,
        .n = n64,
        .nnz = nnz64,
        .colptr = colptr,
        .rowval = rowval,
        .nzval = nzval,
    };
}

// ---------------------------------------------------------------------------
// Random symmetric diagonally dominant SPD
// ---------------------------------------------------------------------------

/// Seed of the deterministic splitmix64 stream used by `randspd_<n>`
/// (documented in DESIGN.md).
pub const randspd_seed: u64 = 0x5EED_0007;

const Rng = struct {
    state: u64,

    fn next(self: *Rng) u64 {
        self.state +%= 0x9E3779B97F4A7C15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        return z ^ (z >> 31);
    }

    /// Uniform in [-1, 1).
    fn uniform11(self: *Rng) f64 {
        const bits = self.next() >> 11;
        return 2.0 * @as(f64, @floatFromInt(bits)) / 9007199254740992.0 - 1.0;
    }
};

/// Random symmetric diagonally dominant SPD matrix of order `n` (the case
/// number): about 8 distinct uniform neighbours per row, off-diagonals
/// uniform in [-1, 1), diagonal `1 + sum |off-diagonal|` (strict dominance).
/// The stream and the sums are f64; `R` only controls the stored values.
pub fn buildRandspd(allocator: std.mem.Allocator, n: u64) !Mat {
    return buildRandspdWith(types.Real, types.Index, allocator, n);
}

pub fn buildRandspdWith(comptime R: type, comptime I: type, allocator: std.mem.Allocator, n: u64) !MatT(R, I) {
    if (n == 0) return error.InvalidSize;
    if (n > std.math.maxInt(u32)) return error.SizeOverflow;
    const ns = try toUsize(n);
    const max_deg: usize = @min(8, ns - 1);
    var rng = Rng{ .state = randspd_seed };

    const cap = try std.math.mul(usize, 8, ns);
    const pair_i = try allocator.alloc(u32, cap);
    defer allocator.free(pair_i);
    const pair_j = try allocator.alloc(u32, cap);
    defer allocator.free(pair_j);
    var npairs: usize = 0;

    var seen = std.AutoHashMap(u64, void).init(allocator);
    defer seen.deinit();

    var i: usize = 0;
    while (i < ns) : (i += 1) {
        var deg: usize = 0;
        var attempts: usize = 0;
        const max_attempts = 16 * max_deg + 64;
        while (deg < max_deg and attempts < max_attempts) : (attempts += 1) {
            const j: usize = @intCast(rng.next() % n);
            if (j == i) continue;
            const lo = @min(i, j);
            const hi = @max(i, j);
            const key = @as(u64, lo) * n + @as(u64, hi);
            if (seen.contains(key)) continue;
            try seen.put(key, {});
            pair_i[npairs] = @intCast(i);
            pair_j[npairs] = @intCast(j);
            npairs += 1;
            deg += 1;
        }
    }

    const nnz = try std.math.add(usize, try std.math.mul(usize, 2, npairs), ns);
    const rows = try allocator.alloc(u32, nnz);
    defer allocator.free(rows);
    const cols = try allocator.alloc(u32, nnz);
    defer allocator.free(cols);
    const vals = try allocator.alloc(R, nnz);
    defer allocator.free(vals);
    const rowabs = try allocator.alloc(f64, ns);
    defer allocator.free(rowabs);
    @memset(rowabs, 0);

    var e: usize = 0;
    for (0..npairs) |p| {
        const a = pair_i[p];
        const b = pair_j[p];
        const v = rng.uniform11();
        rowabs[a] += @abs(v);
        rowabs[b] += @abs(v);
        rows[e] = a;
        cols[e] = b;
        vals[e] = @floatCast(v);
        e += 1;
        rows[e] = b;
        cols[e] = a;
        vals[e] = @floatCast(v);
        e += 1;
    }
    for (0..ns) |d| {
        rows[e] = @intCast(d);
        cols[e] = @intCast(d);
        vals[e] = @floatCast(1.0 + rowabs[d]);
        e += 1;
    }
    std.debug.assert(e == nnz);
    return cooToMatWith(R, I, allocator, .randspd, n, ns, rows, cols, vals);
}

// ---------------------------------------------------------------------------
// Arrowhead
// ---------------------------------------------------------------------------

/// Arrowhead matrix: `A[0,0] = 2n`, `A[j,j] = 2` (j >= 1), `A[0,j] = A[j,0] = 1`.
/// Strictly diagonally dominant; full-pattern nnz = 3n - 2 (the one-triangle
/// count is 2n - 1).
pub fn buildArrow(allocator: std.mem.Allocator, n: u64) !Mat {
    return buildArrowWith(types.Real, types.Index, allocator, n);
}

pub fn buildArrowWith(comptime R: type, comptime I: type, allocator: std.mem.Allocator, n: u64) !MatT(R, I) {
    if (n == 0) return error.InvalidSize;
    const ns = try toUsize(n);
    const nnz64 = try std.math.sub(u64, try checkedMul(3, n), 2);
    try checkIndicesFit(I, n, nnz64);
    const nnz = try toUsize(nnz64);

    const colptr = try allocator.alloc(I, n + 1);
    errdefer allocator.free(colptr);
    const rowval = try allocator.alloc(I, nnz);
    errdefer allocator.free(rowval);
    const nzval = try allocator.alloc(R, nnz);
    errdefer allocator.free(nzval);

    var pos: usize = 0;
    colptr[0] = 1;
    var j: usize = 0;
    while (j < ns) : (j += 1) {
        if (j == 0) {
            var r: usize = 0;
            while (r < ns) : (r += 1) {
                rowval[pos] = @intCast(r + 1);
                nzval[pos] = if (r == 0) @as(R, @floatFromInt(try checkedMul(2, n))) else 1.0;
                pos += 1;
            }
        } else {
            rowval[pos] = 1; // row 0
            nzval[pos] = 1.0;
            pos += 1;
            rowval[pos] = @intCast(j + 1);
            nzval[pos] = 2.0;
            pos += 1;
        }
        colptr[j + 1] = @intCast(pos + 1);
    }
    std.debug.assert(pos == nnz);
    return .{
        .dim = 0,
        .N = n,
        .n = n,
        .nnz = nnz64,
        .colptr = colptr,
        .rowval = rowval,
        .nzval = nzval,
    };
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

/// Configured-type "all four combinations" harness.
const all_combos = .{
    .{ f64, i64 },
    .{ f32, i64 },
    .{ f64, i32 },
    .{ f32, i32 },
};

fn valueAt(m: anytype, c: usize, r: usize) ?@TypeOf(m.nzval[0]) {
    var p: usize = @intCast(m.colptr[c] - 1);
    const end: usize = @intCast(m.colptr[c + 1] - 1);
    while (p < end) : (p += 1) {
        const row: usize = @intCast(m.rowval[p] - 1);
        if (row == r) return m.nzval[p];
        if (row > r) return null; // rows ascending
    }
    return null;
}

fn expectGridProps(m: anytype, lap_diag: f64, want_nnz: u64) !void {
    const R = @TypeOf(m.nzval[0]);
    try testing.expectEqual(want_nnz, m.nnz);
    try testing.expectEqual(m.n, @as(u64, @intCast(m.colptr.len - 1)));
    try testing.expectEqual(m.nnz, @as(u64, @intCast(m.rowval.len)));
    try testing.expectEqual(m.nnz, @as(u64, @intCast(m.nzval.len)));

    const n: usize = @intCast(m.n);
    for (0..n) |c| {
        // columns sorted, no duplicates
        var p: usize = @intCast(m.colptr[c] - 1);
        const end: usize = @intCast(m.colptr[c + 1] - 1);
        try testing.expect(p < end);
        while (p + 1 < end) : (p += 1) {
            try testing.expect(m.rowval[p] < m.rowval[p + 1]);
        }
        // diagonal present with the expected value
        try testing.expectEqual(@as(R, @floatCast(lap_diag)), valueAt(m, c, c) orelse return error.MissingDiagonal);
        // symmetry: every (r, c) entry has a matching (c, r) entry
        p = @intCast(m.colptr[c] - 1);
        while (p < end) : (p += 1) {
            const r: usize = @intCast(m.rowval[p] - 1);
            const mirrored = valueAt(m, r, c) orelse return error.AsymmetricPattern;
            try testing.expectEqual(m.nzval[p], mirrored);
        }
    }
}

test "lap2d N=4 nnz formula, symmetry, sorting, diagonal" {
    const allocator = testing.allocator;
    var m = try buildLap2d(allocator, 4);
    defer m.deinit(allocator);
    try testing.expectEqual(@as(u8, 2), m.dim);
    try testing.expectEqual(@as(u64, 4), m.N);
    try testing.expectEqual(@as(u64, 16), m.n);
    try expectGridProps(&m, 4.0, 5 * 16 - 4 * 4);
}

test "lap3d N=4 nnz formula, symmetry, sorting, diagonal" {
    const allocator = testing.allocator;
    var m = try buildLap3d(allocator, 4);
    defer m.deinit(allocator);
    try testing.expectEqual(@as(u8, 3), m.dim);
    try testing.expectEqual(@as(u64, 4), m.N);
    try testing.expectEqual(@as(u64, 64), m.n);
    try expectGridProps(&m, 6.0, 7 * 64 - 6 * 16);
}

test "nnz formula at N=1 (diagonal-only grids)" {
    const allocator = testing.allocator;
    var m2 = try buildLap2d(allocator, 1);
    defer m2.deinit(allocator);
    try testing.expectEqual(@as(u64, 1), m2.nnz);
    try expectGridProps(&m2, 4.0, 1);

    var m3 = try buildLap3d(allocator, 1);
    defer m3.deinit(allocator);
    try testing.expectEqual(@as(u64, 1), m3.nnz);
    try expectGridProps(&m3, 6.0, 1);
}

test "build dispatch" {
    const allocator = testing.allocator;
    var m = try build(allocator, .lap2d, 3);
    defer m.deinit(allocator);
    try testing.expectEqual(@as(u64, 9), m.n);
    try testing.expectEqualStrings("lap2d", kindTag(.lap2d));
    try testing.expectEqual(@as(u8, 2), kindDim(.elast2d));
    try testing.expectEqual(@as(u8, 3), kindDim(.elast3d));
    // reduced 3D elasticity: 3*(N^3 - N^2) free DOFs
    var e = try build(allocator, .elast3d, 2);
    defer e.deinit(allocator);
    try testing.expectEqual(@as(u64, 12), e.n);
}

test "all four Real/Index combinations instantiate MatT and build a case" {
    const allocator = testing.allocator;
    inline for (all_combos) |combo| {
        const R = combo[0];
        const I = combo[1];
        try testing.expect(R == f32 or R == f64);
        try testing.expect(I == i32 or I == i64);
        var m = try buildWith(R, I, allocator, .lap2d, 3);
        defer m.deinit(allocator);
        // Field types really are the requested ones.
        try testing.expect(@TypeOf(m.nzval[0]) == R);
        try testing.expect(@TypeOf(m.colptr[0]) == I);
        try testing.expect(@TypeOf(m.rowval[0]) == I);
        try testing.expectEqual(@as(u64, 9), m.n);
        try testing.expectEqual(@as(u64, 5 * 9 - 4 * 3), m.nnz);
        try expectGridProps(&m, 4.0, 5 * 9 - 4 * 3);

        var a = try buildWith(R, I, allocator, .arrow, 5);
        defer a.deinit(allocator);
        try testing.expectEqual(@as(u64, 3 * 5 - 2), a.nnz);
        try expectSymProps(&a);
    }
}

/// Structural checks shared by the elasticity matrices: 1-based CSC bounds,
/// strictly ascending rows, positive diagonal, exact symmetry.
fn expectSymProps(m: anytype) !void {
    try testing.expectEqual(m.n, @as(u64, @intCast(m.colptr.len - 1)));
    try testing.expectEqual(m.nnz, @as(u64, @intCast(m.rowval.len)));
    try testing.expectEqual(m.nnz, @as(u64, @intCast(m.nzval.len)));
    const n: usize = @intCast(m.n);
    try testing.expectEqual(@as(@TypeOf(m.colptr[0]), 1), m.colptr[0]);
    try testing.expectEqual(m.nnz + 1, @as(u64, @intCast(m.colptr[n])));
    for (0..n) |c| {
        var p: usize = @intCast(m.colptr[c] - 1);
        const end: usize = @intCast(m.colptr[c + 1] - 1);
        try testing.expect(p < end);
        while (p + 1 < end) : (p += 1) try testing.expect(m.rowval[p] < m.rowval[p + 1]);
        const diag = valueAt(m, c, c) orelse return error.MissingDiagonal;
        try testing.expect(diag > 0);
        p = @intCast(m.colptr[c] - 1);
        while (p < end) : (p += 1) {
            const r: usize = @intCast(m.rowval[p] - 1);
            const mirrored = valueAt(m, r, c) orelse return error.AsymmetricPattern;
            try testing.expectEqual(m.nzval[p], mirrored);
        }
    }
}

test "elast3d/elast2d structural properties" {
    const allocator = testing.allocator;
    const cases = [_]struct { kind: Kind, N: u64 }{
        .{ .kind = .elast3d, .N = 3 },
        .{ .kind = .elast3d, .N = 4 },
        .{ .kind = .elast2d, .N = 4 },
    };
    for (cases) |cs| {
        var m = try build(allocator, cs.kind, cs.N);
        defer m.deinit(allocator);
        try expectSymProps(&m);
        if (cs.kind == .elast3d) {
            try testing.expectEqual(3 * (cs.N * cs.N * cs.N - cs.N * cs.N), m.n);
        } else {
            try testing.expectEqual(2 * (cs.N * cs.N - cs.N), m.n);
        }
    }
}

test "elast3d fixed face is eliminated exactly" {
    const allocator = testing.allocator;
    const N: u64 = 3;
    var full = try buildElast3dFull(allocator, N);
    defer full.deinit(allocator);
    var red = try buildElast3d(allocator, N);
    defer red.deinit(allocator);

    const nf: usize = @intCast(full.n);
    const no: u64 = std.math.maxInt(u64);
    const map = try allocator.alloc(u64, nf);
    defer allocator.free(map);
    @memset(map, no);
    var nred: u64 = 0;
    for (0..nf) |dof| {
        const node: u64 = @intCast(dof / 3);
        if (node / (N * N) != 0) {
            map[dof] = nred;
            nred += 1;
        }
    }
    try testing.expectEqual(nred, red.n);

    var freefree: u64 = 0;
    for (0..nf) |c| {
        if (map[c] == no) continue;
        const nc: usize = @intCast(map[c]);
        var p: usize = @intCast(full.colptr[c] - 1);
        const end: usize = @intCast(full.colptr[c + 1] - 1);
        while (p < end) : (p += 1) {
            const r: usize = @intCast(full.rowval[p] - 1);
            const nr = map[r];
            if (nr == no) continue;
            freefree += 1;
            const v = valueAt(&red, nc, @intCast(nr)) orelse return error.MissingReducedEntry;
            try testing.expectEqual(full.nzval[p], v);
        }
    }
    try testing.expectEqual(freefree, red.nnz);
}

const PatchField = struct {
    a: [3]f64,
    B: [3][3]f64,
    /// Restrict the residual to interior nodes (constant strain equilibrium);
    /// free boundary nodes carry the constant-strain tractions otherwise.
    interior_only: bool,
};

fn patchResidual(allocator: std.mem.Allocator, m: anytype, N: u64, field: PatchField) !f64 {
    const n: usize = @intCast(m.n);
    const h = 1.0 / @as(f64, @floatFromInt(N - 1));
    const nodes: usize = @intCast(N * N * N);

    // nodal interpolant of u(x) = a + B x
    const u = try allocator.alloc(f64, n);
    defer allocator.free(u);
    for (0..nodes) |node| {
        const i = node % N;
        const j = (node / N) % N;
        const kk = node / (N * N);
        const x = [3]f64{
            h * @as(f64, @floatFromInt(i)),
            h * @as(f64, @floatFromInt(j)),
            h * @as(f64, @floatFromInt(kk)),
        };
        for (0..3) |d| {
            u[3 * node + d] = field.a[d] +
                field.B[d][0] * x[0] + field.B[d][1] * x[1] + field.B[d][2] * x[2];
        }
    }

    // K u
    const ku = try allocator.alloc(f64, n);
    defer allocator.free(ku);
    @memset(ku, 0);
    for (0..n) |c| {
        var p: usize = @intCast(m.colptr[c] - 1);
        const end: usize = @intCast(m.colptr[c + 1] - 1);
        while (p < end) : (p += 1) {
            const r: usize = @intCast(m.rowval[p] - 1);
            ku[r] += @as(f64, @floatCast(m.nzval[p])) * u[c];
        }
    }

    var max_ku: f64 = 0;
    var max_u: f64 = 0;
    for (0..nodes) |node| {
        const i = node % N;
        const j = (node / N) % N;
        const kk = node / (N * N);
        const interior = i > 0 and i + 1 < N and j > 0 and j + 1 < N and
            kk > 0 and kk + 1 < N;
        if (field.interior_only and !interior) continue;
        for (0..3) |d| {
            max_ku = @max(max_ku, @abs(ku[3 * node + d]));
            max_u = @max(max_u, @abs(u[3 * node + d]));
        }
    }
    return max_ku / @max(max_u, 1.0);
}

test "elast3d full matrix: rigid-body and constant-strain patch tests" {
    const allocator = testing.allocator;
    const N: u64 = 3;
    var m = try buildElast3dFull(allocator, N);
    defer m.deinit(allocator);
    const a = [3]f64{ 1.0, -2.0, 0.5 };
    // f32 storage rounds the assembled matrix; relax the residual tolerance.
    const tol: f64 = if (@TypeOf(m.nzval[0]) == f32) 1e-4 else 1e-10;

    // Rigid rotation (skew-symmetric B): K u must vanish at every node.
    const w = [3]f64{ 0.3, -0.7, 1.1 };
    const b_skew = [3][3]f64{
        .{ 0.0, w[2], -w[1] },
        .{ -w[2], 0.0, w[0] },
        .{ w[1], -w[0], 0.0 },
    };
    try testing.expect(try patchResidual(allocator, &m, N, .{
        .a = a,
        .B = b_skew,
        .interior_only = false,
    }) < tol);

    // Arbitrary constant strain (symmetric part on top of the rotation): K u
    // vanishes at interior nodes; the free boundary carries the tractions.
    const b_strain = [3][3]f64{
        .{ 1.0, 0.25, -0.5 },
        .{ 0.5, -1.0, 0.75 },
        .{ -0.25, 0.5, 2.0 },
    };
    try testing.expect(try patchResidual(allocator, &m, N, .{
        .a = a,
        .B = b_strain,
        .interior_only = true,
    }) < tol);
}

test "lap2d9 structural properties and exact row sums" {
    const allocator = testing.allocator;
    const N: u64 = 4;
    var m = try buildLap2d9(allocator, N);
    defer m.deinit(allocator);
    try expectSymProps(&m);
    try testing.expectEqual((3 * N - 2) * (3 * N - 2), m.nnz);
    const R = @TypeOf(m.nzval[0]);
    const Ns: usize = @intCast(N);
    for (0..Ns) |iy| {
        for (0..Ns) |ix| {
            const c = iy * Ns + ix;
            var sum: R = 0;
            var p: usize = @intCast(m.colptr[c] - 1);
            const end: usize = @intCast(m.colptr[c + 1] - 1);
            while (p < end) : (p += 1) sum += m.nzval[p];
            const interior = ix > 0 and ix + 1 < Ns and iy > 0 and iy + 1 < Ns;
            if (interior) {
                try testing.expectEqual(@as(R, 0.0), sum);
            } else {
                try testing.expect(sum > 0);
            }
        }
    }
}

test "randspd is strictly diagonally dominant and deterministic" {
    const allocator = testing.allocator;
    var m = try buildRandspd(allocator, 64);
    defer m.deinit(allocator);
    try expectSymProps(&m);
    const n: usize = @intCast(m.n);
    for (0..n) |c| {
        const diag = valueAt(&m, c, c) orelse return error.MissingDiagonal;
        var off: f64 = 0;
        var p: usize = @intCast(m.colptr[c] - 1);
        const end: usize = @intCast(m.colptr[c + 1] - 1);
        while (p < end) : (p += 1) {
            const r: usize = @intCast(m.rowval[p] - 1);
            if (r != c) off += @abs(@as(f64, @floatCast(m.nzval[p])));
        }
        try testing.expect(@as(f64, @floatCast(diag)) > off);
    }

    var again = try buildRandspd(allocator, 64);
    defer again.deinit(allocator);
    try testing.expectEqualSlices(@TypeOf(m.colptr[0]), m.colptr, again.colptr);
    try testing.expectEqualSlices(@TypeOf(m.rowval[0]), m.rowval, again.rowval);
    try testing.expectEqualSlices(@TypeOf(m.nzval[0]), m.nzval, again.nzval);
}

test "arrow exact pattern and values" {
    const allocator = testing.allocator;
    const n: u64 = 64;
    var m = try buildArrow(allocator, n);
    defer m.deinit(allocator);
    const R = @TypeOf(m.nzval[0]);
    const I = @TypeOf(m.colptr[0]);
    try expectSymProps(&m);
    // full symmetric storage: n diagonal + 2(n-1) off-diagonal entries
    try testing.expectEqual(3 * n - 2, m.nnz);
    const ns: usize = @intCast(n);
    try testing.expectEqual(@as(u64, 1), @as(u64, @intCast(m.colptr[1] - m.colptr[0] - @as(I, @intCast(ns - 1)))));
    try testing.expectEqual(@as(u64, @intCast(ns)), @as(u64, @intCast(m.colptr[1] - m.colptr[0])));
    try testing.expectEqual(@as(R, @floatFromInt(2 * n)), valueAt(&m, 0, 0) orelse 0);
    for (1..ns) |j| {
        try testing.expectEqual(@as(R, 2.0), valueAt(&m, j, j) orelse 0);
        try testing.expectEqual(@as(R, 1.0), valueAt(&m, 0, j) orelse 0);
        try testing.expectEqual(@as(R, 1.0), valueAt(&m, j, 0) orelse 0);
    }
}

test "dump/load roundtrip" {
    const allocator = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var m = try buildLap2d(allocator, 4);
    defer m.deinit(allocator);
    try dump(&m, testing.io, allocator, tmp.dir, "lap2d_4");

    var loaded = try load(allocator, testing.io, tmp.dir, "lap2d_4");
    defer loaded.deinit(allocator);

    try testing.expectEqual(m.n, loaded.n);
    try testing.expectEqual(m.nnz, loaded.nnz);
    try testing.expectEqualSlices(@TypeOf(m.colptr[0]), m.colptr, loaded.colptr);
    try testing.expectEqualSlices(@TypeOf(m.rowval[0]), m.rowval, loaded.rowval);
    try testing.expectEqualSlices(@TypeOf(m.nzval[0]), m.nzval, loaded.nzval);
    try expectGridProps(&loaded, 4.0, m.nnz);
}

test "dump/load roundtrip 3D" {
    const allocator = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var m = try buildLap3d(allocator, 3);
    defer m.deinit(allocator);
    try dump(&m, testing.io, allocator, tmp.dir, "lap3d_3");

    var loaded = try load(allocator, testing.io, tmp.dir, "lap3d_3");
    defer loaded.deinit(allocator);

    try testing.expectEqual(m.n, loaded.n);
    try testing.expectEqual(m.nnz, loaded.nnz);
    try testing.expectEqualSlices(@TypeOf(m.colptr[0]), m.colptr, loaded.colptr);
    try testing.expectEqualSlices(@TypeOf(m.rowval[0]), m.rowval, loaded.rowval);
    try testing.expectEqualSlices(@TypeOf(m.nzval[0]), m.nzval, loaded.nzval);
    try expectGridProps(&loaded, 6.0, m.nnz);
}

test "dump/load roundtrip for all four width combinations" {
    const allocator = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    inline for (all_combos) |combo| {
        const R = combo[0];
        const I = combo[1];
        var m = try buildWith(R, I, allocator, .lap2d, 3);
        defer m.deinit(allocator);

        var casebuf: [64]u8 = undefined;
        const case = try std.fmt.bufPrint(&casebuf, "rt_{s}_{s}", .{
            types.fileSuffix(R), types.fileSuffix(I),
        });
        try dumpWith(R, I, &m, testing.io, allocator, tmp.dir, case);

        var loaded = try loadWith(R, I, allocator, testing.io, tmp.dir, case);
        defer loaded.deinit(allocator);

        try testing.expectEqual(m.n, loaded.n);
        try testing.expectEqual(m.nnz, loaded.nnz);
        try testing.expectEqualSlices(I, m.colptr, loaded.colptr);
        try testing.expectEqualSlices(I, m.rowval, loaded.rowval);
        try testing.expectEqualSlices(R, m.nzval, loaded.nzval);
        try expectGridProps(&loaded, 4.0, m.nnz);
    }
}

test "configured-type buildElast2d wrapper matches its generic form" {
    var a = try buildElast2d(testing.allocator, 3);
    defer a.deinit(testing.allocator);
    var b = try buildElast2dWith(types.Real, types.Index, testing.allocator, 3);
    defer b.deinit(testing.allocator);
    try testing.expectEqual(b.n, a.n);
    try testing.expectEqual(b.nnz, a.nnz);
    try testing.expect(a.n > 0 and a.nnz > 0);
}
