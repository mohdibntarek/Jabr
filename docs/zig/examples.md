# Full Zig example

The complete runnable Zig example from `native/examples/usage.zig` (run it
with `zig build example` from `native/`). It walks through the ergonomic
constructors, workspace methods, top-level `jabr.api` wrappers, zero-copy
views, vectors, packed matrices, and dense factorization objects.

```zig
//! Jabr usage example (Zig). From `native/`:
//!   zig build example

const std = @import("std");
const jabr = @import("jabr");

pub fn main(init: std.process.Init) !void {
    const al = init.gpa;

    // One workspace owns the packing buffers and worker pool. Its methods
    // read like the Julia API: ws.mul, ws.ldiv, ws.cholesky, ws.lu, ...
    var ws = try jabr.api.Workspace(f64).initDefault(al, init.io);
    defer ws.deinit();
    const threads = @min(@as(usize, 4), ws.max_threads);

    // Zero-copy matrix views infer the element type and layout.
    const a_data = [_]f64{ 1, 2, 3, 4, 5, 6 }; // 2x3 row-major
    const b_data = [_]f64{ 1, 0, 0, 1, 1, 1 }; // 3x2 row-major
    var c_data = [_]f64{ 0, 0, 0, 0 }; // 2x2 row-major
    const a = try jabr.rowMajor(&a_data, 2, 3);
    const b = try jabr.rowMajor(&b_data, 3, 2);
    const c = try jabr.rowMajor(&c_data, 2, 2);

    // C = alpha * A * B + beta * C. Options have defaults, so `.{}` is the
    // plain single-threaded case.
    try ws.mul(c, a, b, .{ .threads = threads });
    try std.testing.expectEqualSlices(f64, &.{ 4, 5, 10, 11 }, &c_data);
    std.debug.print("A * B = {any}\n", .{c_data});

    // Views are zero-copy: transpose, adjoint/conj, lower/upper,
    // symmetric/hermitian.
    try ws.mul(c, a, a.transpose(), .{});
    try std.testing.expectEqualSlices(f64, &.{ 14, 32, 32, 77 }, &c_data);

    // Triangular solve in place: lower(L) * X = B (TRSM).
    const l_data = [_]f64{ 2, 0, 0, 1, 1, 0, 0, 3, 4 }; // 3x3 lower row-major
    var x_data = [_]f64{ 1, 0, 0, 1, 1, 1 }; // 3x2 row-major
    const L = try jabr.rowMajor(&l_data, 3, 3);
    const X = try jabr.rowMajor(&x_data, 3, 2);
    try ws.ldiv(L.lower(), X, .{ .threads = threads });
    try std.testing.expectEqualSlices(f64, &.{ 0.5, 0, -0.5, 1, 0.625, -0.5 }, &x_data);

    // The same operations are also available top-level as jabr.api.<name>.
    var s_data = [_]f64{ 0, -1, 0, 0 };
    const s = try jabr.rowMajor(&s_data, 2, 2);
    try jabr.api.syrk(&ws, s, a, .{ .uplo = .lower });
    try std.testing.expectEqualSlices(f64, &.{ 14, -1, 32, 77 }, &s_data);

    // -----------------------------------------------------------------------
    // Dense factorizations: factor objects with zero-copy accessors, solves,
    // reconstruction and determinants. The allocator is explicit.
    // -----------------------------------------------------------------------
    const spd_data = [_]f64{ 4, 1, 0, 1, 4, 1, 0, 1, 4 }; // 3x3 SPD, row-major
    const A = try jabr.rowMajor(&spd_data, 3, 3);

    const F = try ws.cholesky(al, A, .{});
    defer F.free(al);
    try std.testing.expect(F.issuccess());
    try std.testing.expectApproxEqAbs(@as(f64, 2), F.L().get(0, 0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 56), try F.det(), 1e-10);

    // Allocating solve: F \ b as a Vector (or ColMajorMatrix for a matrix b).
    var rhs_data = [_]f64{ 1, 2, 3 };
    const x = try F.solve(al, &ws, jabr.vector(&rhs_data), .{ .threads = threads });
    defer x.free(al);
    var r_data = [_]f64{ 0, 0, 0 };
    try ws.mul(try jabr.colMajor(&r_data, 3, 1), A, (try jabr.colMajor(x.data, 3, 1)).asConst(), .{});
    for (r_data, rhs_data) |got, want| try std.testing.expectApproxEqAbs(want, got, 1e-10);

    // In-place solve: X <- A \ X (needs no extra allocator for this factor).
    var y_data = [_]f64{ 1, 2, 3 };
    try F.ldiv(&ws, jabr.vector(&y_data), .{ .threads = threads });
    try std.testing.expectApproxEqAbs(x.get(1), y_data[1], 1e-12);

    const Ar = try F.reconstruct(al);
    defer Ar.free(al);

    // LU, LDLT (Bunch-Kaufman by default), QR (optionally pivoted), and LQ.
    const Flu = try ws.lu(al, A, .{ .threads = threads });
    defer Flu.free(al);
    const Fldlt = try ws.ldlt(al, A, .{ .threads = threads });
    defer Fldlt.free(al);
    const Fqr = try ws.qr(al, A, .{ .pivot = true, .threads = threads });
    defer Fqr.free(al);
    const Q = try Fqr.Q(al);
    defer Q.free(al);
    const Flq = try ws.lq(al, A, .{ .threads = threads });
    defer Flq.free(al);
    try std.testing.expectApproxEqAbs(@as(f64, 56), try Flu.det(), 1e-10);
    try std.testing.expectApproxEqAbs(@as(f64, 56), try Fqr.det(), 1e-10);

    // -----------------------------------------------------------------------
    // Vectors, views and packed storage.
    // -----------------------------------------------------------------------
    const v = try jabr.Vector(f64).zeros(al, 3);
    defer v.free(al);
    const ones = jabr.ConstVector(f64).init(&[_]f64{ 1, 1, 1 });
    try ws.mulVec(v, A.symmetric(.lower), ones, .{}); // SYMV: v = A * 1
    try std.testing.expectEqualSlices(f64, &.{ 5, 6, 5 }, v.data);
    try std.testing.expectApproxEqAbs(@as(f64, 16), try jabr.api.dot(v.asConst(), ones), 1e-12);

    var sp = try jabr.PackedSymmetric(f64, .col_major).zeros(al, 3, .upper);
    defer sp.free(al);
    try sp.packFrom(A.symmetric(.lower));
    try jabr.api.rankUpdate(sp, ones, .{ .alpha = 1 }); // sp += 1 1^T (SPR)
    try ws.mulVec(v, sp.asConst(), ones, .{}); // SPMV
    try std.testing.expectEqualSlices(f64, &.{ 8, 9, 8 }, v.data);

    // The low-level row-major kernels (gemmRaw, syrkRaw, trsmRaw, ...) and
    // strided descriptors remain available; see the Zig docs.

    std.debug.print("All Zig examples passed.\n", .{});
}
```
