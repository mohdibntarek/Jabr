//! Parser for the `-Dtypes` build option (the scalar types libjabr exports),
//! also written verbatim to the `libjabr.types` record beside the library.
//!
//! It accepts what the bindings accept when they read that record: tags
//! separated by commas or any whitespace, in any case, `all` or `*` anywhere
//! for every type, and an empty spec meaning every type.

const std = @import("std");

/// Scalar type tags in bit order: bit `i` of a mask selects `tags[i]`.
pub const tags = [_][]const u8{ "f16", "f32", "f64", "f80", "f128", "c16", "c32", "c64", "c80", "c128" };

/// Every type selected.
pub const all_mask: u32 = (@as(u32, 1) << tags.len) - 1;

pub const ParseError = error{UnknownScalarType};

/// Bit mask of the types `spec` selects.
pub fn parse(spec: []const u8) ParseError!u32 {
    var mask: u32 = 0;
    var it = std.mem.tokenizeAny(u8, spec, ", \t\r\n\x0b\x0c");
    next: while (it.next()) |name| {
        if (std.mem.eql(u8, name, "*") or std.ascii.eqlIgnoreCase(name, "all")) {
            mask = all_mask;
            continue;
        }
        for (tags, 0..) |t, i| {
            if (std.ascii.eqlIgnoreCase(name, t)) {
                mask |= @as(u32, 1) << @intCast(i);
                continue :next;
            }
        }
        return error.UnknownScalarType;
    }
    // No tags at all (every recognized tag sets a bit).
    return if (mask == 0) all_mask else mask;
}

test "types spec parsing matches the bindings' record reader" {
    const t = std.testing;
    try t.expectEqual(all_mask, try parse(""));
    try t.expectEqual(all_mask, try parse("all"));
    try t.expectEqual(@as(u32, 0b110), try parse("f32,f64"));
    try t.expectEqual(@as(u32, 0b110), try parse("f32 f64\n"));
    try t.expectEqual(@as(u32, 0b110), try parse("F32,\r\nf64"));
    try t.expectEqual(all_mask, try parse("f16,all"));
    try t.expectEqual(all_mask, try parse("*"));
    try t.expectEqual(@as(u32, 1 << 9), try parse("c128,c128"));
    try t.expectError(error.UnknownScalarType, parse("f32,f65"));
}
