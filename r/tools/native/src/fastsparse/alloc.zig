//! Allocator selection for the WASI single-threaded build.
//!
//! Native builds keep the original `smp_allocator`/`page_allocator` behavior.
//! Single-threaded WASI targets cannot use `smp_allocator` (it asserts a
//! multi-threaded target) or `page_allocator` (unavailable on wasm), so they
//! use wasi-libc's thread-safe `c_allocator` instead.

const std = @import("std");
const builtin = @import("builtin");

/// General-purpose allocator: `smp_allocator` on multi-threaded hosts, libc
/// `c_allocator` on single-threaded WASI (where `smp_allocator` is invalid).
pub const smp: std.mem.Allocator = if (builtin.single_threaded)
    std.heap.c_allocator
else
    std.heap.smp_allocator;

/// Page-backed allocator for large allocations: `page_allocator` on hosts,
/// libc `c_allocator` fallback on single-threaded WASI.
pub const page: std.mem.Allocator = if (builtin.single_threaded)
    std.heap.c_allocator
else
    std.heap.page_allocator;
