//! Correctly rounded decimal parsing for `f80`.
//!
//! `std.fmt.parseFloat(f80, ...)` is not correctly rounded: about 3% of the
//! shortest round-trip strings produced by `std.fmt` parse one ulp off. The
//! `f128` parser is correctly rounded, so `parse` parses as `f128` and rounds
//! to `f80`. That second rounding can only go wrong when the `f128` result is
//! exactly halfway between two `f80` values (its 49 low fraction bits are
//! `1 << 48`, in the subnormal range too, since both formats share the
//! exponent range). In that case an exact big-integer comparison of the
//! decimal input with the midpoint decides the direction.
//!
//! The result depends only on integer arithmetic and the software `f128`
//! parser, so it is the same on every target.

const std = @import("std");
const big = std.math.big.int.Managed;

const low_bits: u7 = 112 - 63; // f128 fraction bits below f80 precision
const low_mask: u128 = (@as(u128, 1) << low_bits) - 1;
const half: u128 = @as(u128, 1) << (low_bits - 1);

/// Parses a decimal (or hexadecimal) float string as the nearest `f80`,
/// ties to even. Accepts the same syntax as `std.fmt.parseFloat`.
pub fn parse(allocator: std.mem.Allocator, s: []const u8) (std.fmt.ParseFloatError || std.mem.Allocator.Error)!f80 {
    const r = try std.fmt.parseFloat(f128, s);
    const b: u128 = @bitCast(r);
    if (!std.math.isFinite(r) or (b & low_mask) != half) return @floatCast(r);
    // r is exactly the midpoint between two f80 neighbours. Hex input is
    // binary, so a hex string that rounds to a midpoint is the midpoint.
    const ord = (try exactOrder(allocator, s, b)) orelse return @floatCast(r);
    return switch (ord) {
        .eq => @floatCast(r), // exact tie: ties to even
        .lt => @floatCast(@as(f128, @bitCast(b & ~low_mask))), // toward zero
        .gt => @floatCast(@as(f128, @bitCast((b & ~low_mask) + (low_mask + 1)))), // away from zero
    };
}

/// Order of |decimal value of `s`| relative to |f128 with bits `b`|, or null
/// when `s` is not a plain decimal (hexadecimal input).
fn exactOrder(allocator: std.mem.Allocator, s: []const u8, b: u128) std.mem.Allocator.Error!?std.math.Order {
    var i: usize = 0;
    if (i < s.len and (s[i] == '+' or s[i] == '-')) i += 1;
    if (i + 1 < s.len and s[i] == '0' and (s[i + 1] == 'x' or s[i + 1] == 'X')) return null;
    var digits: std.ArrayList(u8) = .empty;
    defer digits.deinit(allocator);
    var exp10: i64 = 0;
    var seen_dot = false;
    while (i < s.len) : (i += 1) {
        const c = s[i];
        if (c >= '0' and c <= '9') {
            try digits.append(allocator, c);
            if (seen_dot) exp10 -= 1;
        } else if (c == '.') {
            seen_dot = true;
        } else if (c == '_') {
            continue;
        } else break;
    }
    if (i < s.len and (s[i] == 'e' or s[i] == 'E')) {
        i += 1;
        var neg = false;
        if (i < s.len and (s[i] == '+' or s[i] == '-')) {
            neg = s[i] == '-';
            i += 1;
        }
        var e: i64 = 0;
        while (i < s.len) : (i += 1) {
            if (s[i] == '_') continue;
            if (s[i] < '0' or s[i] > '9') return null;
            // The f128 parse succeeded with a finite non-zero result, so the
            // exponent is moderate; saturate defensively.
            e = @min(e * 10 + (s[i] - '0'), 1_000_000_000);
        }
        exp10 += if (neg) -e else e;
    }
    if (i != s.len or digits.items.len == 0) return null;

    // |r| = m * 2^e2.
    const e_field: i64 = @intCast((b >> 112) & 0x7fff);
    const frac = b & ((@as(u128, 1) << 112) - 1);
    const m: u128 = if (e_field == 0) frac else frac | (@as(u128, 1) << 112);
    const e2: i64 = (if (e_field == 0) 1 else e_field) - 16383 - 112;

    var lhs = try big.init(allocator);
    defer lhs.deinit();
    lhs.setString(10, digits.items) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null, // unreachable: only decimal digits were collected
    };
    var rhs = try big.initSet(allocator, m);
    defer rhs.deinit();
    var p = try big.initSet(allocator, 10);
    defer p.deinit();
    if (exp10 != 0) {
        const n: u32 = @intCast(@min(@abs(exp10), std.math.maxInt(u32)));
        try p.pow(&p, n);
        if (exp10 > 0) try lhs.mul(&lhs, &p) else try rhs.mul(&rhs, &p);
    }
    if (e2 > 0) try rhs.shiftLeft(&rhs, @intCast(e2)) else if (e2 < 0) try lhs.shiftLeft(&lhs, @intCast(-e2));
    return lhs.order(rhs);
}

const testing = std.testing;

test "f80 parse: shortest strings round-trip" {
    var rng = std.Random.DefaultPrng.init(42);
    const r = rng.random();
    var buf: [128]u8 = undefined;
    var n: usize = 0;
    while (n < 20000) : (n += 1) {
        const a: f80 = @floatFromInt(r.intRangeAtMost(i64, -1_000_000_000, 1_000_000_000));
        const d: f80 = @floatFromInt(r.intRangeAtMost(i64, 1, 1_000_000_007));
        var v = a / d;
        var e = r.intRangeAtMost(i32, -40, 40);
        while (e > 0) : (e -= 1) v *= 10;
        while (e < 0) : (e += 1) v /= 10;
        const str = try std.fmt.bufPrint(&buf, "{e}", .{v});
        try testing.expectEqual(@as(u80, @bitCast(v)), @as(u80, @bitCast(try parse(testing.allocator, str))));
    }
}

test "f80 parse: exact midpoints tie to even, nearby inputs round toward them" {
    const one: f80 = 1;
    const next = std.math.nextAfter(f80, one, 2);
    const a = testing.allocator;
    // 1 + 2^-64 is the midpoint between 1 and its successor.
    try testing.expectEqual(one, try parse(a, "1.0000000000000000000542101086242752217003726400434970855712890625"));
    try testing.expectEqual(next, try parse(a, "1.00000000000000000005421010862427522170037264004349708557128906251"));
    try testing.expectEqual(one, try parse(a, "1.00000000000000000005421010862427522170037264004349708557128906249999"));
    try testing.expectEqual(-next, try parse(a, "-1.00000000000000000005421010862427522170037264004349708557128906251"));
    try testing.expectEqual(next, try parse(a, "10.0000000000000000005421010862427522170037264004349708557128906251e-1"));
}

test "f80 parse: special values and syntax" {
    const a = testing.allocator;
    try testing.expectEqual(@as(f80, 1.5), try parse(a, "1.5"));
    try testing.expectEqual(@as(f80, -0.0), try parse(a, "-0"));
    try testing.expect(std.math.isInf(try parse(a, "inf")));
    try testing.expect(std.math.isNan(try parse(a, "nan")));
    try testing.expectEqual(@as(f80, 16384.0), try parse(a, "0x10p+10"));
    try testing.expectEqual(std.math.floatTrueMin(f80), try parse(a, "3.6451995318824746025e-4951"));
    try testing.expectError(error.InvalidCharacter, parse(a, "1.5x"));
}
