//! Allocator selection for the fastsparse backend.
//!
//! Multi-threaded builds use `smp_allocator` and `page_allocator`.
//! Single-threaded builds (`-fsingle-threaded`) cannot use `smp_allocator`,
//! which asserts a multi-threaded target, so they use libc's `c_allocator`
//! and must link libc.
//!
//! The standalone WASI module (`zig build wasi`) does not use this backend:
//! it links no libc, and `capi.zig` routes its sparse factorizations through
//! the generic Zig path with `std.heap.wasm_allocator`.

const std = @import("std");
const builtin = @import("builtin");

/// General-purpose allocator: `smp_allocator` in multi-threaded builds, libc
/// `c_allocator` in single-threaded builds (where `smp_allocator` is invalid).
pub const smp: std.mem.Allocator = if (builtin.single_threaded)
    std.heap.c_allocator
else
    std.heap.smp_allocator;

/// Page-backed allocator for large allocations: `page_allocator` in
/// multi-threaded builds, libc `c_allocator` in single-threaded builds.
pub const page: std.mem.Allocator = if (builtin.single_threaded)
    std.heap.c_allocator
else
    std.heap.page_allocator;
