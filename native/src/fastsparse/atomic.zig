//! Atomic value compatibility for single-threaded builds.
//!
//! Multi-threaded builds use `std.atomic.Value(T)` unchanged. In a
//! single-threaded build (`-fsingle-threaded`) no concurrent access is
//! possible, so a plain-value implementation with the same API is sufficient,
//! and it also works on targets without 64-bit atomics.

const std = @import("std");
const builtin = @import("builtin");

/// Atomic-value facade with the `std.atomic.Value(T)` method surface: maps to
/// `std.atomic.Value(T)` in multi-threaded builds and a plain non-atomic cell
/// in single-threaded builds.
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
    };
}
