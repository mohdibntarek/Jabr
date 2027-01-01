//! Atomic value compatibility for single-threaded WASI targets.
//!
//! Native builds use `std.atomic.Value(T)` unchanged. Single-threaded wasm
//! does not support 64-bit atomic operations, and no concurrent access is
//! possible, so a plain-value implementation with the same API is sufficient.

const std = @import("std");
const builtin = @import("builtin");

/// Atomic-value facade with the `std.atomic.Value(T)` method surface: maps to
/// `std.atomic.Value(T)` on host targets and a plain non-atomic cell on
/// single-threaded WASI where 64-bit atomics are unavailable.
pub fn Value(comptime T: type) type {
    if (!builtin.single_threaded) return std.atomic.Value(T);
    return struct {
        raw: T,

        const Self = @This();

        pub fn init(v: T) Self {
            return .{ .raw = v };
        }
        pub fn load(self: *const Self, order: anytype) T {
            _ = order;
            return self.raw;
        }
        pub fn store(self: *Self, v: T, order: anytype) void {
            _ = order;
            self.raw = v;
        }
        pub fn swap(self: *Self, v: T, order: anytype) T {
            _ = order;
            const old = self.raw;
            self.raw = v;
            return old;
        }
        pub fn fetchAdd(self: *Self, v: T, order: anytype) T {
            _ = order;
            const old = self.raw;
            self.raw +%= v;
            return old;
        }
        pub fn fetchSub(self: *Self, v: T, order: anytype) T {
            _ = order;
            const old = self.raw;
            self.raw -%= v;
            return old;
        }
        pub fn fetchMin(self: *Self, v: T, order: anytype) T {
            _ = order;
            const old = self.raw;
            if (v < old) self.raw = v;
            return old;
        }
        pub fn fetchMax(self: *Self, v: T, order: anytype) T {
            _ = order;
            const old = self.raw;
            if (v > old) self.raw = v;
            return old;
        }
        pub fn fetchAnd(self: *Self, v: T, order: anytype) T {
            _ = order;
            const old = self.raw;
            self.raw &= v;
            return old;
        }
        pub fn fetchOr(self: *Self, v: T, order: anytype) T {
            _ = order;
            const old = self.raw;
            self.raw |= v;
            return old;
        }
        pub fn fetchXor(self: *Self, v: T, order: anytype) T {
            _ = order;
            const old = self.raw;
            self.raw ^= v;
            return old;
        }
        pub fn cmpxchgStrong(self: *Self, expected: T, new: T, success: anytype, fail: anytype) ?T {
            _ = success;
            _ = fail;
            if (self.raw == expected) {
                self.raw = new;
                return null;
            }
            return self.raw;
        }
        pub fn cmpxchgWeak(self: *Self, expected: T, new: T, success: anytype, fail: anytype) ?T {
            return self.cmpxchgStrong(expected, new, success, fail);
        }
    };
}
