# Full Zig example

The complete runnable Zig example from `native/examples/usage.zig` (run it
with `zig build example` from `native/`). It walks through the low-level
`MatrixView` sugar, the high-level matrix types, views, vectors, packed
matrices, and rank updates.

```zig
//! Jabr usage example (Zig). From `native/`:
//!   zig build example

const std = @import("std");
const jabr = @import("jabr");

pub fn main(init: std.process.Init) !void {
    // `Blas3(T)` instantiates the kernels for a scalar type; `f64blas`,
    // `f32blas`, `c64blas` and `c32blas` are predefined.
    const B3 = jabr.f64blas;

    // A workspace holds packing buffers and a worker pool driven by `io`.
    // `initDefault` sizes it to the CPU count, capped at `jabr.max_workers`.
    var ws = try B3.Workspace.initDefault(init.gpa, init.io);
    defer ws.deinit();
    const threads = @min(@as(usize, 4), ws.max_threads);

    // Matrix views wrap row-major slices and track rows, columns and leading
    // dimension; `init` sets `ld = cols`.
    const a = [_]f64{ 1, 2, 3, 4, 5, 6 }; // 2×3
    const b = [_]f64{ 1, 0, 0, 1, 1, 1 }; // 3×2
    var c: [4]f64 = @splat(0); // 2×2
    const a_view = try jabr.ConstMatrixView(f64).init(&a, 2, 3);
    const b_view = try jabr.ConstMatrixView(f64).init(&b, 3, 2);
    const c_view = try jabr.MatrixView(f64).init(&c, 2, 2);

    // GEMM sugar: C = alpha * op(A) * op(B) + beta * C. Options have defaults,
    // so `.{}` is the plain single-threaded NN case.
    try B3.gemm(&ws, c_view, a_view, b_view, .{ .threads = threads });
    try std.testing.expectEqualSlices(f64, &.{ 4, 5, 10, 11 }, &c);
    std.debug.print("A * B = {any}\n", .{c});

    // GEMM with B transposed: `.trans_b = true` computes A * A^T.
    try B3.gemm(&ws, c_view, a_view, a_view, .{ .trans_b = true });
    try std.testing.expectEqualSlices(f64, &.{ 14, 32, 32, 77 }, &c);

    // SYRK: lower triangle of C = A * A^T (the strict upper triangle is untouched).
    var s = [_]f64{ 0, -1, 0, 0 };
    const s_view = try jabr.MatrixView(f64).init(&s, 2, 2);
    try B3.syrk(&ws, s_view, a_view, .{ .uplo = .lower });
    try std.testing.expectEqualSlices(f64, &.{ 14, -1, 32, 77 }, &s);

    // TRSM: solve L * X = alpha * B in place (B is overwritten with X).
    const l = [_]f64{ 2, 0, 0, 1, 1, 0, 0, 3, 4 }; // 3×3 lower triangular
    var x = b;
    const l_view = try jabr.ConstMatrixView(f64).init(&l, 3, 3);
    const x_view = try jabr.MatrixView(f64).init(&x, 3, 2);
    try B3.trsm(&ws, l_view, x_view, .{ .uplo = .lower });
    try std.testing.expectEqualSlices(f64, &.{ 0.5, 0, -0.5, 1, 0.625, -0.5 }, &x);

    // Subviews are zero-copy and keep the parent's leading dimension.
    const top_left = try c_view.sub(0, 0, 1, 1);
    try std.testing.expectEqual(@as(f64, 14), try top_left.at(0, 0));

    // Invalid arguments are reported as errors, not undefined behavior.
    try std.testing.expectError(error.DimensionMismatch, B3.gemm(&ws, c_view, a_view, a_view, .{ .trans_b = false }));

    // ---------------------------------------------------------------------
    // Matrix types with LinearAlgebra-style sugar. `RowMajorMatrix(T)` and
    // `ColMajorMatrix(T)` wrap (or allocate) buffers; `transpose`, `adjoint`,
    // `lower`, `symmetric`, ... are zero-copy views that `mul`/`ldiv` accept.
    // ---------------------------------------------------------------------
    const al = init.gpa;
    const P = try jabr.ColMajorMatrix(f64).init(@constCast(&[_]f64{ 2, 1, 0, 1, 3, 0, 0, 1, 4 }), 3, 3);
    const Q = try jabr.RowMajorMatrix(f64).zeros(al, 3, 3);
    defer Q.free(al);
    // Q = P * Pᵀ with mixed layouts.
    try B3.mul(&ws, Q, P.asConst(), P.asConst().transpose(), .{});
    try std.testing.expectEqual(@as(f64, 5), Q.get(0, 0));
    // Q = 2 * lower(P) * Q + Q (TRMM-based, needs an allocator for beta != 0).
    try B3.mul(&ws, Q, P.asConst().lower(), Q.asConst(), .{ .alpha = 2, .beta = 1, .allocator = al });
    // Solve lower(P) * X = Q in place.
    try B3.ldiv(&ws, P.asConst().lower(), Q, .{});

    // Vectors: strided views with BLAS level-1/2 sugar.
    const v = try jabr.Vector(f64).zeros(al, 3);
    defer v.free(al);
    const ones = jabr.ConstVector(f64).init(&[_]f64{ 1, 1, 1 });
    try B3.mulVec(v, P.asConst().symmetric(.lower), ones, .{}); // v = S * 1 (SYMV)
    try std.testing.expectEqualSlices(f64, &.{ 3, 4, 4 }, v.data);
    try std.testing.expectEqual(@as(f64, 11), try B3.dot(v.asConst(), ones));
    try B3.axpy(-1, ones, v); // v -= 1
    try std.testing.expectEqual(@as(f64, 2 + 3 + 3), try B3.asum(v.asConst()));

    // Packed storage: one triangle, n(n+1)/2 elements.
    var sp = try jabr.PackedSymmetric(f64, .col_major).zeros(al, 3, .upper);
    defer sp.free(al);
    try sp.packFrom(P.asConst().symmetric(.lower)); // copy the lower triangle of P
    try B3.rankUpdate(sp, ones, .{ .alpha = 1 }); // sp += 1 1ᵀ (SPR)
    try B3.mulVec(v, sp.asConst(), ones, .{}); // SPMV
    try std.testing.expectEqualSlices(f64, &.{ 6, 7, 7 }, v.data);

    // The low-level row-major kernels (gemmRaw, syrkRaw, trsmRaw, ...) remain
    // available for manual layouts; see the BLAS-3 kernels docs.

    std.debug.print("All Zig examples passed.\n", .{});
}
```
