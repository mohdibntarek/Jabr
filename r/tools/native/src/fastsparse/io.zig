//! Raw little-endian file I/O helpers for the sparse Cholesky benchmark.
//!
//! Every dump file is a flat array of little-endian words: any fixed-width
//! integer (i32/u32/i64/u64) or IEEE-754 float (f32/f64), written as raw bytes;
//! the comptime checks below pin the little-endian assumption. Writes go
//! through `std.Io.File.writeStreamingAll` exactly like
//! `zig_linalg/src/main.zig`; reads slurp the whole file through
//! `std.Io.Dir.readFileAlloc`.
//!
//! The historical `*U64s` / `*F64s` entry points remain (other modules still
//! use them), and the generic `writeInts`/`readIntsAlloc` +
//! `writeReals`/`readRealsAlloc` pair carries the configured `types.Index` /
//! `types.Real` widths selected at build time.

const std = @import("std");
const builtin = @import("builtin");

comptime {
    if (builtin.cpu.arch.endian() != .little)
        @compileError("raw dumps assume a little-endian target");
    if (@sizeOf(u64) != 8) @compileError("dumps assume 8-byte u64");
    if (@sizeOf(f64) != 8) @compileError("dumps assume 8-byte f64");
}

/// Comptime guard for the generic integer helpers (any fixed-width int).
fn checkInt(comptime T: type) void {
    comptime {
        if (@typeInfo(T) != .int) @compileError("writeInts/readIntsAlloc need an integer type, got " ++ @typeName(T));
        if (@bitSizeOf(T) == 0 or @bitSizeOf(T) % 8 != 0)
            @compileError("unsupported integer width for " ++ @typeName(T));
    }
}

/// Comptime guard for the generic real helpers (f32/f64).
fn checkReal(comptime T: type) void {
    comptime {
        if (@typeInfo(T) != .float) @compileError("writeReals/readRealsAlloc need a float type, got " ++ @typeName(T));
        if (T != f32 and T != f64) @compileError("only f32/f64 reals are supported, got " ++ @typeName(T));
    }
}

/// Unsigned integer of the same width as `T`, used to move float bits.
fn BitsOf(comptime T: type) type {
    return @Int(.unsigned, @bitSizeOf(T));
}

/// Write `bytes` to `dir/sub_path`, creating/truncating the file.
pub fn writeBytes(io: std.Io, dir: std.Io.Dir, sub_path: []const u8, bytes: []const u8) !void {
    const f = try dir.createFile(io, sub_path, .{});
    defer f.close(io);
    try f.writeStreamingAll(io, bytes);
}

/// Write `values` as little-endian words of any fixed-width integer type.
pub fn writeInts(comptime T: type, io: std.Io, dir: std.Io.Dir, sub_path: []const u8, values: []const T) !void {
    checkInt(T);
    // The target is pinned little-endian, so the raw bytes are the encoding.
    return writeBytes(io, dir, sub_path, std.mem.sliceAsBytes(values));
}

/// Write `values` as little-endian IEEE-754 f32/f64 words.
pub fn writeReals(comptime T: type, io: std.Io, dir: std.Io.Dir, sub_path: []const u8, values: []const T) !void {
    checkReal(T);
    return writeBytes(io, dir, sub_path, std.mem.sliceAsBytes(values));
}

/// Write `values` as little-endian u64 words (historical entry point).
pub fn writeU64s(io: std.Io, dir: std.Io.Dir, sub_path: []const u8, values: []const u64) !void {
    return writeInts(u64, io, dir, sub_path, values);
}

/// Write `values` as little-endian IEEE-754 f64 words (historical entry point).
pub fn writeF64s(io: std.Io, dir: std.Io.Dir, sub_path: []const u8, values: []const f64) !void {
    return writeReals(f64, io, dir, sub_path, values);
}

/// Read a whole file into a freshly allocated byte buffer. `max_bytes` is an
/// upper bound; larger files fail with `error.StreamTooLong`.
pub fn readBytesAlloc(
    io: std.Io,
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    sub_path: []const u8,
    max_bytes: usize,
) ![]u8 {
    return dir.readFileAlloc(io, sub_path, allocator, .limited(max_bytes));
}

/// Read exactly `n` little-endian words of any fixed-width integer type.
pub fn readIntsAlloc(
    comptime T: type,
    io: std.Io,
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    sub_path: []const u8,
    n: usize,
) ![]T {
    checkInt(T);
    const size = @sizeOf(T);
    const want = std.math.mul(usize, n, size) catch return error.SizeOverflow;
    const bytes = readBytesAlloc(io, allocator, dir, sub_path, want +| 8) catch |err| switch (err) {
        error.StreamTooLong => return error.BadFileLength,
        else => |e| return e,
    };
    defer allocator.free(bytes);
    if (bytes.len != want) return error.BadFileLength;

    const out = try allocator.alloc(T, n);
    errdefer allocator.free(out);
    for (out, 0..) |*v, i| {
        v.* = std.mem.readInt(T, bytes[i * size ..][0..size], .little);
    }
    return out;
}

/// Read exactly `n` little-endian IEEE-754 f32/f64 words.
pub fn readRealsAlloc(
    comptime T: type,
    io: std.Io,
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    sub_path: []const u8,
    n: usize,
) ![]T {
    checkReal(T);
    const Bits = BitsOf(T);
    const size = @sizeOf(T);
    const want = std.math.mul(usize, n, size) catch return error.SizeOverflow;
    const bytes = readBytesAlloc(io, allocator, dir, sub_path, want +| 8) catch |err| switch (err) {
        error.StreamTooLong => return error.BadFileLength,
        else => |e| return e,
    };
    defer allocator.free(bytes);
    if (bytes.len != want) return error.BadFileLength;

    const out = try allocator.alloc(T, n);
    errdefer allocator.free(out);
    for (out, 0..) |*v, i| {
        const bits = std.mem.readInt(Bits, bytes[i * size ..][0..size], .little);
        v.* = @bitCast(bits);
    }
    return out;
}

/// Read exactly `n` little-endian u64 words (historical entry point).
pub fn readU64sAlloc(
    io: std.Io,
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    sub_path: []const u8,
    n: usize,
) ![]u64 {
    return readIntsAlloc(u64, io, allocator, dir, sub_path, n);
}

/// Read exactly `n` little-endian IEEE-754 f64 words (historical entry point).
pub fn readF64sAlloc(
    io: std.Io,
    allocator: std.mem.Allocator,
    dir: std.Io.Dir,
    sub_path: []const u8,
    n: usize,
) ![]f64 {
    return readRealsAlloc(f64, io, allocator, dir, sub_path, n);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

test "int round-trips: i32/i64/u32/u64 and byte widths" {
    const allocator = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const i32_vals = [_]i32{ 0, 1, -1, std.math.maxInt(i32), std.math.minInt(i32) };
    try writeInts(i32, testing.io, tmp.dir, "v.i32", &i32_vals);
    const i32_back = try readIntsAlloc(i32, testing.io, allocator, tmp.dir, "v.i32", i32_vals.len);
    defer allocator.free(i32_back);
    try testing.expectEqualSlices(i32, &i32_vals, i32_back);

    const i64_vals = [_]i64{ 0, 1, -1, std.math.maxInt(i64), std.math.minInt(i64) };
    try writeInts(i64, testing.io, tmp.dir, "v.i64", &i64_vals);
    const i64_back = try readIntsAlloc(i64, testing.io, allocator, tmp.dir, "v.i64", i64_vals.len);
    defer allocator.free(i64_back);
    try testing.expectEqualSlices(i64, &i64_vals, i64_back);

    // u64 bytes and i64 bytes are identical for non-negative values.
    const nonneg = [_]i64{ 0, 1, 42, std.math.maxInt(i64) };
    const as_u64 = [_]u64{ 0, 1, 42, @intCast(std.math.maxInt(i64)) };
    try writeU64s(testing.io, tmp.dir, "v.u64", &as_u64);
    const i64_from_u64 = try readIntsAlloc(i64, testing.io, allocator, tmp.dir, "v.u64", nonneg.len);
    defer allocator.free(i64_from_u64);
    try testing.expectEqualSlices(i64, &nonneg, i64_from_u64);

    // Wrong length must be rejected.
    try testing.expectError(
        error.BadFileLength,
        readIntsAlloc(i32, testing.io, allocator, tmp.dir, "v.i32", 4),
    );
}

test "real round-trips: f32/f64 including specials" {
    const allocator = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const f32_vals = [_]f32{ 0.0, -0.0, 1.5, -2.25, std.math.inf(f32), -std.math.inf(f32) };
    try writeReals(f32, testing.io, tmp.dir, "v.f32", &f32_vals);
    const f32_back = try readRealsAlloc(f32, testing.io, allocator, tmp.dir, "v.f32", f32_vals.len);
    defer allocator.free(f32_back);
    try testing.expectEqualSlices(f32, &f32_vals, f32_back);

    const f64_vals = [_]f64{ 0.0, -0.0, 1.5, -2.25, std.math.inf(f64), -std.math.inf(f64) };
    try writeReals(f64, testing.io, tmp.dir, "v.f64", &f64_vals);
    const f64_back = try readF64sAlloc(testing.io, allocator, tmp.dir, "v.f64", f64_vals.len);
    defer allocator.free(f64_back);
    try testing.expectEqualSlices(f64, &f64_vals, f64_back);

    const nan_vals = [_]f32{std.math.nan(f32)};
    try writeReals(f32, testing.io, tmp.dir, "nan.f32", &nan_vals);
    const nan_back = try readRealsAlloc(f32, testing.io, allocator, tmp.dir, "nan.f32", 1);
    defer allocator.free(nan_back);
    try testing.expect(std.math.isNan(nan_back[0]));

    try testing.expectError(
        error.BadFileLength,
        readRealsAlloc(f64, testing.io, allocator, tmp.dir, "v.f32", 2),
    );
}

test "a missing file propagates the underlying OS error" {
    const allocator = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // The catch-all arm of the `readBytesAlloc` switch must forward errors
    // other than `StreamTooLong` (here: a nonexistent path).
    try testing.expectError(
        error.FileNotFound,
        readIntsAlloc(i32, testing.io, allocator, tmp.dir, "absent.i32", 1),
    );
    try testing.expectError(
        error.FileNotFound,
        readRealsAlloc(f64, testing.io, allocator, tmp.dir, "absent.f64", 1),
    );

    // A file longer than `want + 8` hits `StreamTooLong`, which is mapped to
    // `BadFileLength` rather than propagated.
    const long = [_]i32{ 1, 2, 3, 4, 5 };
    try writeInts(i32, testing.io, tmp.dir, "long.i32", &long);
    try testing.expectError(
        error.BadFileLength,
        readIntsAlloc(i32, testing.io, allocator, tmp.dir, "long.i32", 2),
    );
}

test "byte width of a file matches the word width" {
    const allocator = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const vals = [_]i32{ 7, 9, 11 };
    try writeInts(i32, testing.io, tmp.dir, "w.i32", &vals);
    const bytes = try readBytesAlloc(testing.io, allocator, tmp.dir, "w.i32", 64);
    defer allocator.free(bytes);
    try testing.expectEqual(@as(usize, 3 * 4), bytes.len);

    const f32s = [_]f32{ 1.0, 2.0 };
    try writeReals(f32, testing.io, tmp.dir, "w.f32", &f32s);
    const fbytes = try readBytesAlloc(testing.io, allocator, tmp.dir, "w.f32", 64);
    defer allocator.free(fbytes);
    try testing.expectEqual(@as(usize, 2 * 4), fbytes.len);
}
