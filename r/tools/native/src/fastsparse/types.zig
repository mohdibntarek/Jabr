//! Build-time scalar/index type selection for the whole port.
//!
//! Two independent choices are exposed by `build.zig` and baked into the
//! generated `build_options` module:
//!
//!   * `-Dreal=<f32|f64>`  — floating-point type used for values (`f64` default)
//!   * `-Dindex=<i32|i64>` — integer type used for sparse indices (`i64` default)
//!
//! `i64` is the default because it matches Jabr's Julia `Int` and because the
//! historical raw dumps are 8-byte words; the pair `f64`/`i64` therefore
//! reproduces the pre-parameterization files byte-for-byte.
//!
//! Everything in the port that stores or exchanges indices/values must go
//! through `Real`/`Index` (or the template parameters fed with them); no module
//! may hardcode `f64`/`u64` in a public sparse structure. Algorithm-internal
//! scratch may use wider signed types locally, but must cast back.
//!
//! On-disk suffix convention (`fileSuffix`): the file names encode the width of
//! their words so a dump directory is self-describing. For the historical
//! default the suffix stays `.u64` for `i64` indices (the bytes of a
//! non-negative `i64` are identical to those of a `u64`) and `.f64` for `f64`;
//! `i32`/`f32` builds use `.i32`/`.f32`. See `matrices.zig`/`symbolic.zig` for
//! the concrete dump sets.

const std = @import("std");
const build_options = @import("build_options.zig");

// ---------------------------------------------------------------------------
// Configured selection
// ---------------------------------------------------------------------------

/// Raw `-Dreal` value (validated below).
pub const real_name: []const u8 = build_options.real;
/// Raw `-Dindex` value (validated below).
pub const index_name: []const u8 = build_options.index;

pub const is_real32: bool = std.mem.eql(u8, real_name, "f32");
pub const is_real64: bool = std.mem.eql(u8, real_name, "f64");
pub const is_index32: bool = std.mem.eql(u8, index_name, "i32");
pub const is_index64: bool = std.mem.eql(u8, index_name, "i64");

comptime {
    if (!is_real32 and !is_real64) {
        @compileError("unknown -Dreal value '" ++ real_name ++ "': expected f32 or f64");
    }
    if (!is_index32 and !is_index64) {
        @compileError("unknown -Dindex value '" ++ index_name ++ "': expected i32 or i64");
    }
}

/// The floating-point type every sparse structure stores its values in.
pub const Real = if (is_real64) f64 else f32;
/// The integer type every sparse structure stores its indices in (1-based CSC).
pub const Index = if (is_index64) i64 else i32;

/// Explicit concrete type names for callers that need a specific width.
pub const real32 = f32;
pub const real64 = f64;
pub const index32 = i32;
pub const index64 = i64;

// ---------------------------------------------------------------------------
// Helper aliases (frozen names; templates and migrated modules use these)
// ---------------------------------------------------------------------------

/// Alias for `Real` (scalar/value position).
pub const Scalar = Real;
/// Alias for `Real` (value arrays: `nzval`, `x`, `b`, ...).
pub const Value = Real;
/// Alias for `Index` (integer position).
pub const Integer = Index;
/// Short alias for `Index` (sparse index arrays: `colptr`, `rowval`, `Lp`, ...).
pub const Idx = Index;

/// Suffix of a single configured index word as used by `matrices.zig` /
/// `symbolic.zig` dump file names.
pub const index_suffix: []const u8 = fileSuffix(Index);
/// Suffix of a single configured real word as used by dump file names.
pub const real_suffix: []const u8 = fileSuffix(Real);

/// Width-encoding suffix for a concrete scalar type. `i64`/`u64` keep the
/// historical `.u64` spelling (byte-identical for non-negative values);
/// `i32`/`u32`, `f64` and `f32` use `.i32`, `.f32`, `.f64`.
pub fn fileSuffix(comptime T: type) []const u8 {
    return switch (T) {
        i64, u64 => "u64",
        i32, u32 => "i32",
        f64 => "f64",
        f32 => "f32",
        else => @compileError("no dump suffix for type " ++ @typeName(T)),
    };
}

/// Runtime (comptime-evaluable) check that `v` fits into the configured index
/// type. Builders use it to turn silent `@intCast` truncation into an error.
pub fn fitsIndex(comptime I: type, v: u64) bool {
    return v <= std.math.maxInt(I);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

test "configured Real/Index agree with the build options" {
    if (is_real32) {
        try testing.expectEqual(f32, Real);
        try testing.expectEqual(f32, real32);
    } else {
        try testing.expectEqual(f64, Real);
        try testing.expectEqual(f64, real64);
    }
    if (is_index32) {
        try testing.expectEqual(i32, Index);
        try testing.expectEqual(i32, index32);
    } else {
        try testing.expectEqual(i64, Index);
        try testing.expectEqual(i64, index64);
    }
    try testing.expectEqual(@sizeOf(Real), @sizeOf(Scalar));
    try testing.expectEqual(@sizeOf(Index), @sizeOf(Idx));
    try testing.expectEqual(Real, Value);
    try testing.expectEqual(Index, Integer);
}

test "file suffixes pin the on-disk widths" {
    try testing.expectEqualStrings("u64", fileSuffix(i64));
    try testing.expectEqualStrings("u64", fileSuffix(u64));
    try testing.expectEqualStrings("i32", fileSuffix(i32));
    try testing.expectEqualStrings("i32", fileSuffix(u32));
    try testing.expectEqualStrings("f64", fileSuffix(f64));
    try testing.expectEqualStrings("f32", fileSuffix(f32));
    try testing.expectEqualStrings(fileSuffix(Index), index_suffix);
    try testing.expectEqualStrings(fileSuffix(Real), real_suffix);
}

test "fitsIndex tracks the configured width" {
    try testing.expect(fitsIndex(i64, std.math.maxInt(i64)));
    try testing.expect(!fitsIndex(i32, @as(u64, std.math.maxInt(i32)) + 1));
}
