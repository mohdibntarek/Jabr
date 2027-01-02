//! Allocator selection for the fastsparse backend.
//!
//! Multi-threaded builds use `smp_allocator` and `page_allocator`.
//! Single-threaded builds (`-fsingle-threaded`) cannot use `smp_allocator`,
//! which asserts a multi-threaded target, so they use libc's `c_allocator`
//! and must link libc.
//!
//! The C ABI (`capi.zig`) only uses this backend in multi-threaded native
//! builds. Single-threaded builds and the standalone WASI module (`zig build
//! wasi`, which links no libc) route sparse factorizations through the generic
//! Zig path; on WASI that path allocates with `std.heap.wasm_allocator`.

const std = @import("std");
const builtin = @import("builtin");

/// General-purpose allocator: `smp_allocator` in multi-threaded builds, libc
/// `c_allocator` in single-threaded builds (where `smp_allocator` is invalid).
pub const smp: std.mem.Allocator = if (builtin.single_threaded)
    std.heap.c_allocator
else
    std.heap.smp_allocator;

/// Page-backed allocator for large allocations.
pub const page: std.mem.Allocator = std.heap.page_allocator;
