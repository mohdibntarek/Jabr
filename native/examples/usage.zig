//! Jabr usage example (Zig). From `native/`:
//!   zig build example

const std = @import("std");
const jabr = @import("jabr");

pub fn main(init: std.process.Init) !void {
    // `Blas3(T)` instantiates the kernels for a scalar type; `f64blas` and
    // `f32blas` are predefined.
    const B3 = jabr.f64blas;

    // A workspace holds the packing buffers and a worker pool driven by `io`.
    // Size it for the most threads any call will use; calls may use fewer.
    var ws = try B3.Workspace.init(init.gpa, init.io, 4);
    defer ws.deinit();

    // Matrices are row-major with a leading dimension `ld`: element (i, j)
    // (0-based) lives at index i * ld + j.
    const a = [_]f64{ 1, 2, 3, 4, 5, 6 }; // 2×3
    const b = [_]f64{ 1, 0, 0, 1, 1, 1 }; // 3×2
    var c: [4]f64 = @splat(0); // 2×2

    // GEMM: C = alpha * A * B + beta * C, on up to 4 threads.
    try B3.gemmNn(&ws, &c, 2, &a, 3, &b, 2, 2, 2, 3, 1.0, 0.0, 4);
    try std.testing.expectEqualSlices(f64, &.{ 4, 5, 10, 11 }, &c);
    std.debug.print("A * B = {any}\n", .{c});

    // GEMM with B transposed: C = A * Aᵀ.
    try B3.gemmNt(&ws, &c, 2, &a, 3, &a, 3, 2, 2, 3, 1.0, 0.0, 1);
    try std.testing.expectEqualSlices(f64, &.{ 14, 32, 32, 77 }, &c);

    // SYRK: lower triangle of C = A * Aᵀ (the strict upper triangle is untouched).
    var s = [_]f64{ 0, -1, 0, 0 };
    try B3.syrkLower(&ws, &s, 2, &a, 3, 2, 3, 1.0, 0.0, 1);
    try std.testing.expectEqualSlices(f64, &.{ 14, -1, 32, 77 }, &s);

    // TRSM: solve L * X = alpha * B in place (B is overwritten with X).
    const l = [_]f64{ 2, 0, 0, 1, 1, 0, 0, 3, 4 }; // 3×3 lower triangular
    var x = b;
    try B3.trsmLower(&ws, &l, 3, &x, 2, 3, 2, 1.0, 1);
    try std.testing.expectEqualSlices(f64, &.{ 0.5, 0, -0.5, 1, 0.625, -0.5 }, &x);

    // Invalid arguments are reported as errors, not undefined behavior.
    try std.testing.expectError(error.DimensionMismatch, B3.gemmNn(&ws, &c, 1, &a, 3, &b, 2, 2, 2, 3, 1.0, 0.0, 1));

    std.debug.print("All Zig examples passed.\n", .{});
}
