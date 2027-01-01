//! Tests for the ergonomic Zig API: inferred matrix/vector constructors,
//! workspace methods, top-level `jabr.api` wrappers, and the factor objects
//! (accessors, solves, reconstruction and determinants).

const std = @import("std");
const jabr = @import("jabr.zig");
const testing = std.testing;

fn scalar(comptime T: type, r: f64, im: f64) T {
    if (T == jabr.ComplexF64) return .{ .re = r, .im = im };
    if (T == jabr.ComplexF32) return .{ .re = @floatCast(r), .im = @floatCast(im) };
    return @floatCast(r);
}

fn tol(comptime T: type) f64 {
    return switch (T) {
        f64, jabr.ComplexF64 => 1e-10,
        f32, jabr.ComplexF32 => 5e-4,
        else => 5e-3,
    };
}

fn expectClose(comptime T: type, got: T, want: T, scale: f64) !void {
    const d = if (T == jabr.ComplexF64 or T == jabr.ComplexF32) blk: {
        const dr: f64 = @floatCast(got.re - want.re);
        const di: f64 = @floatCast(got.im - want.im);
        break :blk @abs(dr) + @abs(di);
    } else @abs(@as(f64, @floatCast(got - want)));
    if (!(d <= tol(T) * (1 + scale))) {
        std.debug.print("mismatch {any} vs {any} (scale {d})\n", .{ got, want, scale });
        return error.TestExpectedApproxEq;
    }
}

test "ergonomic API declarations compile" {
    testing.refAllDecls(jabr.api);
    testing.refAllDecls(jabr.factors);
}

test "ergonomic BLAS API: constructors, workspace methods, top-level api" {
    const al = testing.allocator;
    var ws = try jabr.api.Workspace(f64).init(al, testing.io, 1);
    defer ws.deinit();

    var a_buf = [_]f64{ 1, 2, 3, 4, 5, 6 }; // 2x3 row-major
    var b_buf = [_]f64{ 1, 0, 1, 0, 1, 1 }; // 3x2 col-major: [[1,0],[0,1],[1,1]]
    var c_buf = [_]f64{ 0, 0, 0, 0 };
    const a = try jabr.rowMajor(&a_buf, 2, 3);
    const b = try jabr.colMajor(&b_buf, 3, 2);
    const c = try jabr.colMajor(&c_buf, 2, 2);
    try ws.mul(c, a, b, .{});
    // A*B = [[4,5],[10,11]] -> column-major [4,10,5,11].
    try testing.expectEqualSlices(f64, &.{ 4, 10, 5, 11 }, &c_buf);

    // Top-level api wrapper with a transposed view.
    try jabr.api.mul(&ws, c, a, a.transpose(), .{});
    try testing.expectEqualSlices(f64, &.{ 14, 32, 32, 77 }, &c_buf);

    // Triangular solve through the workspace method.
    var l_buf = [_]f64{ 2, 1, 0, 0, 1, 3, 0, 0, 4 }; // col-major [[2,0,0],[1,1,0],[0,3,4]]
    var x_buf = [_]f64{ 1, 2, 3 };
    const L = try jabr.colMajor(&l_buf, 3, 3);
    const x = try jabr.colMajor(&x_buf, 3, 1);
    try ws.ldiv(L.lower(), x, .{});
    try testing.expectApproxEqAbs(@as(f64, 0.5), x.get(0, 0), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 1.5), x.get(1, 0), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, -0.375), x.get(2, 0), 1e-12);

    // Vector sugar infers the scalar type and works via jabr.api too.
    var v_buf = [_]f64{ 1, 2, 3 };
    var w_buf = [_]f64{ 1, 1, 1 };
    const v = jabr.vector(&v_buf).asConst();
    const w = try jabr.colMajor(&w_buf, 3, 1);
    // A is 2x3, so use A^T (3x2) * [1,1]^T = [5,7,9]^T.
    var y_buf = [_]f64{ 0, 0, 0 };
    var ones = [_]f64{ 1, 1 };
    try jabr.api.mulVec(jabr.vector(&y_buf), a.transpose(), jabr.vector(&ones), .{});
    try testing.expectApproxEqAbs(@as(f64, 5), y_buf[0], 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 7), y_buf[1], 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 9), y_buf[2], 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 14), try jabr.api.dot(v, v), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 6), try jabr.api.dot(v, jabr.vector(&w_buf).asConst()), 1e-12);
    try testing.expectEqual(@as(f64, 1), w.get(0, 0));
    try testing.expectEqual(@as(f64, 1), w.get(1, 0));
    try testing.expectEqual(@as(f64, 1), w.get(2, 0));
}

test "ergonomic factorizations: Cholesky" {
    const al = testing.allocator;
    var ws = try jabr.api.Workspace(f64).init(al, testing.io, 1);
    defer ws.deinit();
    const A = [_]f64{ 4, 1, 0, 1, 4, 1, 0, 1, 4 }; // row-major
    var a_buf = A;
    const Am = try jabr.rowMajor(&a_buf, 3, 3);
    const F = try ws.cholesky(al, Am, .{});
    defer F.free(al);
    try testing.expect(F.issuccess());
    try testing.expectEqual([2]usize{ 3, 3 }, F.size());
    try expectClose(f64, F.L().get(0, 0), 2, 1);
    try expectClose(f64, F.L().get(1, 0), 0.5, 1);
    try expectClose(f64, F.U().get(0, 1), 0.5, 1);

    // Solve vector RHS without mutating the input.
    var b_buf = [_]f64{ 1, 2, 3 };
    const x = try F.solve(&ws, al, jabr.vector(&b_buf), .{});
    defer x.free(al);
    try testing.expectEqual(@as(usize, 3), x.len);
    var x_buf = [_]f64{ x.get(0), x.get(1), x.get(2) };
    var r_buf = [_]f64{ 0, 0, 0 };
    const xm = try jabr.colMajor(&x_buf, 3, 1);
    const xm_const = xm.asConst();
    try ws.mul(try jabr.colMajor(&r_buf, 3, 1), Am.asConst(), xm_const, .{});
    try testing.expectApproxEqAbs(@as(f64, 1), r_buf[0], 1e-10);
    try testing.expectApproxEqAbs(@as(f64, 2), r_buf[1], 1e-10);
    try testing.expectApproxEqAbs(@as(f64, 3), r_buf[2], 1e-10);

    // In-place vector solve matches the allocating solve.
    var y_buf = [_]f64{ 1, 2, 3 };
    const yv = jabr.vector(&y_buf);
    try F.ldiv(&ws, yv, .{});
    try testing.expectApproxEqAbs(x.get(0), y_buf[0], 1e-12);
    try testing.expectApproxEqAbs(x.get(1), y_buf[1], 1e-12);
    try testing.expectApproxEqAbs(x.get(2), y_buf[2], 1e-12);

    // Matrix solve.
    var b2_buf = [_]f64{ 1, 0, 2, 1, 3, 2 }; // row-major 3x2
    const Bm = try jabr.rowMajor(&b2_buf, 3, 2);
    const X = try F.solve(&ws, al, Bm, .{});
    defer X.free(al);
    try testing.expectEqual([2]usize{ 3, 2 }, .{ X.rows, X.cols });
    var x_check = [_]f64{ 0, 0, 0, 0, 0, 0 };
    const Xchk = try jabr.colMajor(&x_check, 3, 2);
    try ws.mul(Xchk, Am.asConst(), X.asConst(), .{});
    for (0..3) |i| for (0..2) |j| try testing.expectApproxEqAbs(Bm.get(i, j), Xchk.get(i, j), 1e-10);

    // Reconstruction and determinant.
    const Ar = try F.reconstruct(al);
    defer Ar.free(al);
    for (0..3) |i| for (0..3) |j| try expectClose(f64, Ar.get(i, j), A[i * 3 + j], 1);
    try testing.expectApproxEqAbs(@as(f64, 56), try F.det(), 1e-10);

    // Lower-triangle input with garbage in the upper triangle.
    var lower_buf = [_]f64{ 4, 999, 999, 1, 4, 999, 0, 1, 4 };
    const Lm = try jabr.rowMajor(&lower_buf, 3, 3);
    const Fl = try jabr.api.cholesky(&ws, al, Lm, .{ .uplo = .lower });
    defer Fl.free(al);
    try testing.expectApproxEqAbs(@as(f64, 56), try Fl.det(), 1e-10);

    // Negative definite input fails with check, reports info without it.
    var neg_buf = [_]f64{ -1, 0, 0, -1 };
    const N = try jabr.colMajor(&neg_buf, 2, 2);
    try testing.expectError(error.NotPositiveDefinite, ws.cholesky(al, N, .{}));
    const Fn = try ws.cholesky(al, N, .{ .check = false });
    defer Fn.free(al);
    try testing.expect(!Fn.issuccess());
    try testing.expect(Fn.info > 0);
    // The failed factor must not yield a determinant or a solution.
    try testing.expectError(error.NotPositiveDefinite, Fn.det());
    var rhs = [_]f64{ 1, 1 };
    try testing.expectError(error.NotPositiveDefinite, Fn.ldiv(&ws, jabr.vector(rhs[0..]), .{}));
}

test "ergonomic factorizations: LDLT" {
    const al = testing.allocator;
    var ws = try jabr.api.Workspace(f64).init(al, testing.io, 1);
    defer ws.deinit();

    // Indefinite 2x2 matrix forcing a 2x2 pivot block: H = [[0,1],[1,0]].
    const H = [_]f64{ 0, 1, 1, 0 }; // column-major
    var h_buf = H;
    const Hm = try jabr.colMajor(&h_buf, 2, 2);
    const F = try ws.ldlt(al, Hm, .{});
    defer F.free(al);
    try testing.expect(F.issuccess());
    try testing.expect(F.block2[0]);
    try testing.expectEqual(@as(usize, 2), F.p.len);
    try testing.expectApproxEqAbs(@as(f64, -1), try F.det(), 1e-10);
    const Hr = try F.reconstruct(al);
    defer Hr.free(al);
    for (0..2) |i| for (0..2) |j| try expectClose(f64, Hr.get(i, j), H[i + j * 2], 1);
    var hb_buf = [_]f64{ 1, 2 };
    const hx = try F.solve(&ws, al, jabr.vector(&hb_buf), .{});
    defer hx.free(al);
    try testing.expectApproxEqAbs(@as(f64, 2), hx.get(0), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 1), hx.get(1), 1e-12);

    // Unpivoted SPD matrix: reconstruct and solve.
    const A = [_]f64{ 4, 1, 0, 1, 4, 1, 0, 1, 4 }; // row-major
    var a_buf = A;
    const Am = try jabr.rowMajor(&a_buf, 3, 3);
    const Fu = try ws.ldlt(al, Am, .{ .pivot = false });
    defer Fu.free(al);
    try testing.expect(Fu.issuccess());
    try testing.expectEqual(jabr.Uplo.upper, Fu.uplo);
    // A view's triangle wins over the default `opts.uplo`.
    const Fv = try ws.ldlt(al, Am.symmetric(.lower), .{ .pivot = false });
    defer Fv.free(al);
    try testing.expectEqual(jabr.Uplo.lower, Fv.uplo);
    const Aur = try Fu.reconstruct(al);
    defer Aur.free(al);
    for (0..3) |i| for (0..3) |j| try expectClose(f64, Aur.get(i, j), A[i * 3 + j], 1);

    var b_buf = [_]f64{ 1, 2, 3 };
    const x = try Fu.solve(&ws, al, jabr.vector(&b_buf), .{});
    defer x.free(al);
    var x_buf = [_]f64{ x.get(0), x.get(1), x.get(2) };
    var r_buf = [_]f64{ 0, 0, 0 };
    try ws.mul(try jabr.colMajor(&r_buf, 3, 1), Am.asConst(), (try jabr.colMajor(&x_buf, 3, 1)).asConst(), .{});
    for (0..3) |i| try testing.expectApproxEqAbs(b_buf[i], r_buf[i], 1e-10);

    // Packed symmetric input is accepted.
    var p = try jabr.PackedSymmetric(f64, .col_major).zeros(al, 3, .lower);
    defer p.free(al);
    for (0..3) |j| for (j..3) |i| p.set(i, j, A[i * 3 + j]);
    const Fp = try ws.cholesky(al, p.asConst(), .{});
    defer Fp.free(al);
    try testing.expectApproxEqAbs(@as(f64, 56), try Fp.det(), 1e-10);
}

test "ergonomic factorizations: LU, QR, LQ" {
    const al = testing.allocator;
    var ws = try jabr.api.Workspace(f64).init(al, testing.io, 1);
    defer ws.deinit();

    // LU square solve/reconstruct/det.
    const A = [_]f64{ 2, 1, 3, 4, 1, 2, 1, 5, 1 }; // row-major
    var a_buf = A;
    const Am = try jabr.rowMajor(&a_buf, 3, 3);
    const Flu = try ws.lu(al, Am, .{});
    defer Flu.free(al);
    try testing.expect(Flu.issuccess());
    const Alur = try Flu.reconstruct(al);
    defer Alur.free(al);
    for (0..3) |i| for (0..3) |j| try expectClose(f64, Alur.get(i, j), A[i * 3 + j], 1);
    const det_a = A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) + A[2] * (A[3] * A[7] - A[4] * A[6]);
    try testing.expectApproxEqAbs(det_a, try Flu.det(), 1e-10);
    var x_buf = [_]f64{ 1, 2, 3 };
    try Flu.ldiv(&ws, jabr.vector(&x_buf), .{});
    var r_buf = [_]f64{ 0, 0, 0 };
    try ws.mul(try jabr.colMajor(&r_buf, 3, 1), Am.asConst(), (try jabr.colMajor(&x_buf, 3, 1)).asConst(), .{});
    try testing.expectApproxEqAbs(@as(f64, 1), r_buf[0], 1e-10);
    try testing.expectApproxEqAbs(@as(f64, 2), r_buf[1], 1e-10);
    try testing.expectApproxEqAbs(@as(f64, 3), r_buf[2], 1e-10);

    // Rectangular LU.
    const R = [_]f64{ 1, 2, 3, 4, 5, 6 };
    var rm_buf = R;
    const Rm = try jabr.rowMajor(&rm_buf, 2, 3);
    const Flr = try ws.lu(al, Rm, .{});
    defer Flr.free(al);
    const Rr = try Flr.reconstruct(al);
    defer Rr.free(al);
    for (0..2) |i| for (0..3) |j| try expectClose(f64, Rr.get(i, j), R[i * 3 + j], 1);

    // QR tall with pivoting: reconstruct, Q/R shapes, solve.
    const Trow = [_]f64{ 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13 }; // 4x3 row-major
    var t_buf = Trow;
    const Tm = try jabr.rowMajor(&t_buf, 4, 3);
    const Fq = try ws.qr(al, Tm, .{ .pivot = true });
    defer Fq.free(al);
    try testing.expect(Fq.issuccess());
    const Tr = try Fq.reconstruct(al);
    defer Tr.free(al);
    for (0..4) |i| for (0..3) |j| try expectClose(f64, Tr.get(i, j), Trow[i * 3 + j], 100);
    const Qq = try Fq.Q(al);
    defer Qq.free(al);
    try testing.expectEqual([2]usize{ 4, 3 }, .{ Qq.rows, Qq.cols });
    try testing.expectEqual([2]usize{ 3, 3 }, .{ Fq.R().parent.rows, Fq.R().parent.cols });

    const xt = [_]f64{ 1, -2, 0.5 };
    var xm_buf = [_]f64{ xt[0], xt[1], xt[2] };
    var b_buf = [_]f64{ 0, 0, 0, 0 };
    try ws.mul(try jabr.colMajor(&b_buf, 4, 1), Tm.asConst(), (try jabr.colMajor(&xm_buf, 3, 1)).asConst(), .{});
    const xq = try Fq.solve(&ws, al, jabr.vector(&b_buf), .{});
    defer xq.free(al);
    try testing.expectEqual(@as(usize, 3), xq.len);
    for (0..3) |i| try expectClose(f64, xq.get(i), xt[i], 20);

    // Square QR determinant with column pivoting.
    const S = [_]f64{ 2, 1, 0, 0, 3, 1, 1, 0, -4 }; // row-major
    var s_buf = S;
    const Sm = try jabr.rowMajor(&s_buf, 3, 3);
    const Fs = try ws.qr(al, Sm, .{ .pivot = true });
    defer Fs.free(al);
    try testing.expectApproxEqAbs(@as(f64, -23), try Fs.det(), 1e-10);

    // LQ wide reconstruct/solve.
    const W = [_]f64{ 2, 1, 0, 1, 4, 1, 3, 2 }; // 2x4 row-major
    var w_buf = W;
    const Wm = try jabr.rowMajor(&w_buf, 2, 4);
    const Flq = try ws.lq(al, Wm, .{});
    defer Flq.free(al);
    try testing.expect(Flq.issuccess());
    const Wr = try Flq.reconstruct(al);
    defer Wr.free(al);
    for (0..2) |i| for (0..4) |j| try expectClose(f64, Wr.get(i, j), W[i * 4 + j], 20);
    const Qlq = try Flq.Q(al);
    defer Qlq.free(al);
    try testing.expectEqual([2]usize{ 2, 4 }, .{ Qlq.rows, Qlq.cols });
    try testing.expectEqual([2]usize{ 2, 2 }, .{ Flq.L().parent.rows, Flq.L().parent.cols });

    var xb_buf = [_]f64{ 5, 6 };
    const xlq = try Flq.solve(&ws, al, jabr.vector(&xb_buf), .{});
    defer xlq.free(al);
    try testing.expectEqual(@as(usize, 4), xlq.len);
    var res_buf = [_]f64{ 0, 0 };
    var xlq_buf = [_]f64{ xlq.get(0), xlq.get(1), xlq.get(2), xlq.get(3) };
    try ws.mul(try jabr.colMajor(&res_buf, 2, 1), Wm.asConst(), (try jabr.colMajor(&xlq_buf, 4, 1)).asConst(), .{});
    try testing.expectApproxEqAbs(@as(f64, 5), res_buf[0], 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 6), res_buf[1], 1e-9);
    try testing.expectError(error.DimensionMismatch, Flq.ldiv(&ws, jabr.vector(&xb_buf), .{}));
    // In-place LQ solve takes an n-row buffer (Julia's `ldiv!`): b in the
    // leading m rows, the rows below are ignored on input; no allocator.
    var xin_buf = [_]f64{ 5, 6, 99, -7 };
    try Flq.ldiv(&ws, jabr.vector(&xin_buf), .{});
    for (0..4) |i| try expectClose(f64, xin_buf[i], xlq.get(i), 10);
    var xin_mat = [_]f64{ 5, 6, 1, 1 }; // 4x1 column-major
    try Flq.ldiv(&ws, try jabr.colMajor(&xin_mat, 4, 1), .{});
    for (0..4) |i| try expectClose(f64, xin_mat[i], xlq.get(i), 10);

    // Unpivoted tall QR solves in place in the m-row buffer without an
    // allocator; the solution is in the leading n rows.
    const Fq0 = try ws.qr(al, Tm, .{});
    defer Fq0.free(al);
    var bq_buf = b_buf;
    try Fq0.ldiv(&ws, jabr.vector(&bq_buf), .{});
    for (0..3) |i| try expectClose(f64, bq_buf[i], xt[i], 20);
    // A pivoted QR needs the allocator for the column unpermutation.
    var bp_buf = b_buf;
    try testing.expectError(error.AllocatorRequired, Fq.ldiv(&ws, jabr.vector(&bp_buf), .{}));
    try testing.expectEqualSlices(f64, &b_buf, &bp_buf); // untouched on error
    try Fq.ldiv(&ws, jabr.vector(&bp_buf), .{ .allocator = al });
    for (0..3) |i| try expectClose(f64, bp_buf[i], xt[i], 20);
}

test "ergonomic factorizations: complex Hermitian" {
    const al = testing.allocator;
    const T = jabr.ComplexF64;
    var ws = try jabr.api.Workspace(T).init(al, testing.io, 1);
    defer ws.deinit();
    // Hermitian 2x2: [[4, 1+i],[1-i, 3]] row-major.
    const A = [4]T{
        .{ .re = 4, .im = 0 },  .{ .re = 1, .im = 1 },
        .{ .re = 1, .im = -1 }, .{ .re = 3, .im = 0 },
    };
    var a_buf = A;
    const Am = try jabr.rowMajor(&a_buf, 2, 2);
    const F = try ws.cholesky(al, Am.hermitian(.upper), .{});
    defer F.free(al);
    const Ar = try F.reconstruct(al);
    defer Ar.free(al);
    for (0..2) |i| for (0..2) |j| try expectClose(T, Ar.get(i, j), A[i * 2 + j], 1);
    var b_buf = [2]T{ scalar(T, 2, 1), scalar(T, 1, -1) };
    const x = try F.solve(&ws, al, jabr.vector(&b_buf), .{});
    defer x.free(al);
    var x_buf = [2]T{ x.get(0), x.get(1) };
    var r_buf = [2]T{ scalar(T, 0, 0), scalar(T, 0, 0) };
    try ws.mul(try jabr.colMajor(&r_buf, 2, 1), Am.asConst(), (try jabr.colMajor(&x_buf, 2, 1)).asConst(), .{});
    for (0..2) |i| try expectClose(T, r_buf[i], b_buf[i], 10);

    // Complex symmetric (non-Hermitian) Cholesky is rejected.
    var sym_buf = [_]jabr.ComplexF64{
        .{ .re = 4, .im = 0 }, .{ .re = 1, .im = 1 },
        .{ .re = 1, .im = 1 }, .{ .re = 4, .im = 0 },
    };
    const Sym = try jabr.colMajor(&sym_buf, 2, 2);
    try testing.expectError(error.InvalidArgument, ws.cholesky(al, Sym.symmetric(.upper), .{}));
}

test "ergonomic factorizations: complex QR/LQ/LU/LDLT solves and determinants" {
    const al = testing.allocator;
    const T = jabr.ComplexF64;
    var ws = try jabr.api.Workspace(T).init(al, testing.io, 1);
    defer ws.deinit();
    const c = struct {
        fn f(r: f64, i: f64) T {
            return .{ .re = r, .im = i };
        }
    }.f;
    // Row-major 3x3 with det(A) = -4 - 19i.
    const A = [9]T{ c(2, 1), c(1, -1), c(0, 2), c(1, 0), c(3, 1), c(1, 1), c(1, 2), c(0, -1), c(-4, 0.5) };
    const det_a = c(-4, -19);
    var a_buf = A;
    const Am = try jabr.rowMajor(&a_buf, 3, 3);
    const b = [3]T{ c(1, 0), c(2, 1), c(0, -1) };

    const Fq = try ws.qr(al, Am, .{});
    defer Fq.free(al);
    const Fqp = try ws.qr(al, Am, .{ .pivot = true });
    defer Fqp.free(al);
    const Flq = try ws.lq(al, Am, .{});
    defer Flq.free(al);
    const Flu = try ws.lu(al, Am, .{});
    defer Flu.free(al);
    try expectClose(T, try Fq.det(), det_a, 20);
    try expectClose(T, try Fqp.det(), det_a, 20);
    try expectClose(T, try Flq.det(), det_a, 20);
    try expectClose(T, try Flu.det(), det_a, 20);

    inline for (.{ "qr", "qrp", "lq", "lu" }) |name| {
        const F = if (comptime std.mem.eql(u8, name, "qr")) Fq else if (comptime std.mem.eql(u8, name, "qrp")) Fqp else if (comptime std.mem.eql(u8, name, "lq")) Flq else Flu;
        var bb = b;
        const x = try F.solve(&ws, al, jabr.vector(&bb), .{});
        defer x.free(al);
        // Row-major 3x1 right-hand side exercises the strided reflector path.
        var rb = b;
        try F.ldiv(&ws, try jabr.rowMajor(&rb, 3, 1), .{ .allocator = al });
        var x_buf = [3]T{ x.get(0), x.get(1), x.get(2) };
        var r_buf = [3]T{ c(0, 0), c(0, 0), c(0, 0) };
        try ws.mul(try jabr.colMajor(&r_buf, 3, 1), Am, try jabr.colMajor(&x_buf, 3, 1), .{});
        for (0..3) |i| {
            try expectClose(T, r_buf[i], b[i], 20);
            try expectClose(T, rb[i], x.get(i), 20);
        }
    }

    // Complex Hermitian indefinite LDLT (2x2 pivot) and complex symmetric LDLT.
    const H = [9]T{ c(0, 0), c(1, 1), c(2, 0), c(1, -1), c(0, 0), c(0, 3), c(2, 0), c(0, -3), c(1, 0) };
    var h_buf = H;
    const Hm = try jabr.rowMajor(&h_buf, 3, 3);
    const Fh = try ws.ldlt(al, Hm.hermitian(.upper), .{});
    defer Fh.free(al);
    try expectClose(T, try Fh.det(), c(-14, 0), 20);
    const S = [9]T{ c(0, 0), c(1, 1), c(2, 0), c(1, 1), c(0, 0), c(0, 3), c(2, 0), c(0, 3), c(1, 0) };
    var s_buf = S;
    const Sm = try jabr.rowMajor(&s_buf, 3, 3);
    const Fs = try ws.ldlt(al, Sm.symmetric(.upper), .{});
    defer Fs.free(al);
    try expectClose(T, try Fs.det(), c(-12, 10), 20);
    inline for (.{ .{ Fh, Hm }, .{ Fs, Sm } }) |pair| {
        var x = b;
        try pair[0].ldiv(&ws, jabr.vector(&x), .{ .allocator = al });
        var r_buf = [3]T{ c(0, 0), c(0, 0), c(0, 0) };
        try ws.mul(try jabr.colMajor(&r_buf, 3, 1), pair[1], try jabr.colMajor(&x, 3, 1), .{});
        for (0..3) |i| try expectClose(T, r_buf[i], b[i], 20);
    }

    // Q is unitary: Q^H Q = I.
    const Q = try Fq.Q(al);
    defer Q.free(al);
    var g_buf: [9]T = @splat(c(0, 0));
    try ws.mul(try jabr.colMajor(&g_buf, 3, 3), Q.adjoint(), Q, .{});
    for (0..3) |i| for (0..3) |j| try expectClose(T, g_buf[i + 3 * j], if (i == j) c(1, 0) else c(0, 0), 10);
}

// Randomized differential check: every factor type, both layouts, real and
// complex, against residuals, in-place/allocating agreement, reconstruction
// and LU determinants.

fn fzRnd(comptime T: type, r: std.Random) T {
    if (T == f64) return r.float(f64) * 2 - 1;
    return .{ .re = r.float(f64) * 2 - 1, .im = r.float(f64) * 2 - 1 };
}
fn fzAbs(comptime T: type, x: T) f64 {
    if (T == f64) return @abs(x);
    return @abs(x.re) + @abs(x.im);
}
fn fzSub(comptime T: type, a: T, b: T) T {
    if (T == f64) return a - b;
    return .{ .re = a.re - b.re, .im = a.im - b.im };
}

fn fzResidual(comptime T: type, ws: anytype, A: anytype, x: []T, b: []const T, m: usize, n: usize) !f64 {
    const al = testing.allocator;
    const r = try al.alloc(T, m);
    defer al.free(r);
    const xm = try jabr.colMajor(x, n, 1);
    try ws.mul(try jabr.colMajor(r, m, 1), A, xm, .{});
    var e: f64 = 0;
    for (r, b) |ri, bi| e = @max(e, fzAbs(T, fzSub(T, ri, bi)));
    return e;
}

fn fzRun(comptime T: type, comptime layout: jabr.Layout, seed: u64) !void {
    const al = testing.allocator;
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    var ws = try jabr.api.Workspace(T).init(al, testing.io, 2);
    defer ws.deinit();
    var iter: usize = 0;
    while (iter < 20) : (iter += 1) {
        const n = 1 + r.uintLessThan(usize, 12);
        const m = 1 + r.uintLessThan(usize, 12);
        const threads = 1 + r.uintLessThan(usize, 2);
        // square general
        const a = try al.alloc(T, n * n);
        defer al.free(a);
        for (a) |*v| v.* = fzRnd(T, r);
        const A = if (layout == .row_major) try jabr.rowMajor(a, n, n) else try jabr.colMajor(a, n, n);
        // Hermitian / SPD: S = A^H A + n I
        const s = try al.alloc(T, n * n);
        defer al.free(s);
        const S = try jabr.colMajor(s, n, n);
        try ws.mul(S, A.adjoint(), A, .{});
        for (0..n) |i| S.set(i, i, if (T == f64) S.get(i, i) + @as(f64, @floatFromInt(n)) else .{ .re = S.get(i, i).re + @as(f64, @floatFromInt(n)), .im = 0 });
        // Hermitian indefinite: H = S - 2n I (keeps it Hermitian)
        const h = try al.dupe(T, s);
        defer al.free(h);
        const H = try jabr.colMajor(h, n, n);
        for (0..n) |i| H.set(i, i, if (T == f64) H.get(i, i) - 2.5 * @as(f64, @floatFromInt(n)) else .{ .re = H.get(i, i).re - 2.5 * @as(f64, @floatFromInt(n)), .im = 0 });
        const b = try al.alloc(T, @max(m, n));
        defer al.free(b);
        for (b) |*v| v.* = fzRnd(T, r);
        const x = try al.alloc(T, @max(m, n));
        defer al.free(x);

        // LU / QR / LQ / Cholesky / LDLT on square
        inline for (.{ "lu", "qr", "qrp", "lq", "chol", "ldlt", "ldltu" }) |kind| {
            const F = blk: {
                if (comptime std.mem.eql(u8, kind, "lu")) break :blk try ws.lu(al, A, .{ .threads = threads });
                if (comptime std.mem.eql(u8, kind, "qr")) break :blk try ws.qr(al, A, .{ .threads = threads });
                if (comptime std.mem.eql(u8, kind, "qrp")) break :blk try ws.qr(al, A, .{ .pivot = true, .threads = threads });
                if (comptime std.mem.eql(u8, kind, "lq")) break :blk try ws.lq(al, A, .{ .threads = threads });
                if (comptime std.mem.eql(u8, kind, "chol")) break :blk try ws.cholesky(al, S, .{ .threads = threads });
                if (comptime std.mem.eql(u8, kind, "ldlt")) break :blk try ws.ldlt(al, H, .{ .threads = threads });
                break :blk try ws.ldlt(al, S, .{ .pivot = false, .threads = threads });
            };
            defer F.free(al);
            const M = if (comptime std.mem.eql(u8, kind, "chol") or std.mem.eql(u8, kind, "ldltu")) S else if (comptime std.mem.eql(u8, kind, "ldlt")) H else A;
            const bb = b[0..n];
            const xs = try F.solve(&ws, al, jabr.vector(bb), .{ .threads = threads });
            defer xs.free(al);
            const res = try fzResidual(T, &ws, M, xs.data, bb, n, n);
            @memcpy(x[0..n], bb);
            try F.ldiv(&ws, jabr.vector(x[0..n]), .{ .allocator = al, .threads = threads });
            var d: f64 = 0;
            for (0..n) |i| d = @max(d, fzAbs(T, fzSub(T, x[i], xs.get(i))));
            // reconstruct
            const R = try F.reconstruct(al);
            defer R.free(al);
            var rd: f64 = 0;
            for (0..n) |i| for (0..n) |j| {
                rd = @max(rd, fzAbs(T, fzSub(T, R.get(i, j), M.get(i, j))));
            };
            // det vs LU det
            const Fl = try ws.lu(al, M, .{ .check = false });
            defer Fl.free(al);
            const dd = fzAbs(T, fzSub(T, try F.det(), try Fl.det()));
            const dscale = 1 + fzAbs(T, try Fl.det());
            if (res > 1e-6 or d > 1e-6 or rd > 1e-9 * @as(f64, @floatFromInt(n * n)) or dd > 1e-8 * dscale) {
                std.debug.print("FAIL {s} {s} {s} n={d} res={e} ldiff={e} recon={e} det={e}\n", .{ @typeName(T), @tagName(layout), kind, n, res, d, rd, dd / dscale });
                return error.Mismatch;
            }
        }

        // rectangular: tall QR least squares (normal eqn residual), wide LQ min-norm
        {
            const rm = @max(m, n);
            const rn = @min(m, n);
            const t = try al.alloc(T, rm * rn);
            defer al.free(t);
            for (t) |*v| v.* = fzRnd(T, r);
            const Tm = if (layout == .row_major) try jabr.rowMajor(t, rm, rn) else try jabr.colMajor(t, rm, rn);
            const Fq = try ws.qr(al, Tm, .{});
            defer Fq.free(al);
            const xq = try Fq.solve(&ws, al, jabr.vector(b[0..rm]), .{});
            defer xq.free(al);
            // A^H (A x - b) ~ 0
            const rr = try al.alloc(T, rm);
            defer al.free(rr);
            try ws.mul(try jabr.colMajor(rr, rm, 1), Tm, try jabr.colMajor(xq.data, rn, 1), .{});
            for (rr, b[0..rm]) |*ri, bi| ri.* = fzSub(T, ri.*, bi);
            const g = try al.alloc(T, rn);
            defer al.free(g);
            try ws.mul(try jabr.colMajor(g, rn, 1), Tm.adjoint(), try jabr.colMajor(rr, rm, 1), .{});
            var ge: f64 = 0;
            for (g) |gi| ge = @max(ge, fzAbs(T, gi));
            // in-place matches
            @memcpy(x[0..rm], b[0..rm]);
            try Fq.ldiv(&ws, jabr.vector(x[0..rm]), .{});
            var d: f64 = 0;
            for (0..rn) |i| d = @max(d, fzAbs(T, fzSub(T, x[i], xq.get(i))));
            // wide LQ on Tm^H (rn x rm)
            const Flq = try ws.lq(al, Tm.adjoint(), .{});
            defer Flq.free(al);
            const xl = try Flq.solve(&ws, al, jabr.vector(b[0..rn]), .{});
            defer xl.free(al);
            const lres = try fzResidual(T, &ws, Tm.adjoint(), xl.data, b[0..rn], rn, rm);
            @memcpy(x[0..rn], b[0..rn]);
            for (x[rn..rm]) |*v| v.* = fzRnd(T, r); // garbage below m must be ignored
            try Flq.ldiv(&ws, jabr.vector(x[0..rm]), .{});
            var dl: f64 = 0;
            for (0..rm) |i| dl = @max(dl, fzAbs(T, fzSub(T, x[i], xl.get(i))));
            if (ge > 1e-8 or d > 1e-8 or lres > 1e-8 or dl > 1e-8) {
                std.debug.print("FAIL rect {s} {s} {d}x{d} ge={e} d={e} lres={e} dl={e}\n", .{ @typeName(T), @tagName(layout), rm, rn, ge, d, lres, dl });
                return error.Mismatch;
            }
        }
    }
}

test "ergonomic factorizations: randomized differential check" {
    inline for (.{ f64, jabr.ComplexF64 }) |T| {
        inline for (.{ jabr.Layout.row_major, jabr.Layout.col_major }) |L| {
            for (0..2) |seed| try fzRun(T, L, seed);
        }
    }
}

fn oomExercise(al: std.mem.Allocator, ws: *jabr.Blas3(f64).Workspace) !void {
    var a_buf = [_]f64{ 4, 1, 0, 1, 4, 1, 0, 1, 4 };
    const A = try jabr.rowMajor(&a_buf, 3, 3);
    var h_buf = [_]f64{ 1, 2, 3, 2, -1, 4, 3, 4, 0.5 };
    const H = try jabr.rowMajor(&h_buf, 3, 3);
    var t_buf = [_]f64{ 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13 };
    const Tm = try jabr.rowMajor(&t_buf, 4, 3);
    var b = [_]f64{ 1, 2, 3, 4 };
    var bm = [_]f64{ 1, 2, 3, 4, 5, 6 };
    const Bm = try jabr.rowMajor(&bm, 3, 2);

    var p = try jabr.PackedSymmetric(f64, .col_major).zeros(al, 3, .lower);
    defer p.free(al);
    try p.packFrom(A.symmetric(.lower));

    const Fc = try ws.cholesky(al, p.asConst(), .{});
    defer Fc.free(al);
    const Fl = try ws.ldlt(al, H.symmetric(.upper), .{});
    defer Fl.free(al);
    const Flu = try ws.lu(al, A.adjoint(), .{});
    defer Flu.free(al);
    const Fq = try ws.qr(al, Tm, .{ .pivot = true, .full = true });
    defer Fq.free(al);
    const Flq = try ws.lq(al, Tm.transpose(), .{});
    defer Flq.free(al);

    inline for (.{ Fc, Fl, Flu }) |F| {
        const x = try F.solve(ws, al, jabr.vector(b[0..3]), .{});
        defer x.free(al);
        const X = try F.solve(ws, al, Bm, .{});
        defer X.free(al);
        const R = try F.reconstruct(al);
        defer R.free(al);
        var y = [_]f64{ 1, 2, 3 };
        try F.ldiv(ws, jabr.vector(&y), .{ .allocator = al });
        var s = [_]f64{ 1, 0, 2, 0, 3, 0 };
        try F.ldiv(ws, try jabr.Vector(f64).initStrided(&s, 3, 2), .{ .allocator = al });
    }
    const xq = try Fq.solve(ws, al, jabr.vector(&b), .{});
    defer xq.free(al);
    const Q = try Fq.Q(al);
    defer Q.free(al);
    const Rq = try Fq.reconstruct(al);
    defer Rq.free(al);
    var yq = b;
    try Fq.ldiv(ws, jabr.vector(&yq), .{ .allocator = al });
    const xl = try Flq.solve(ws, al, jabr.vector(b[0..3]), .{});
    defer xl.free(al);
    const Ql = try Flq.Q(al);
    defer Ql.free(al);
    const Rl = try Flq.reconstruct(al);
    defer Rl.free(al);
    var sl = [_]f64{ 1, 0, 2, 0, 3, 0, 4, 0 };
    try Flq.ldiv(ws, try jabr.Vector(f64).initStrided(&sl, 4, 2), .{ .allocator = al });
}

// Every allocation failure in constructors, solves, Q, reconstruct and
// staged ldiv must return error.OutOfMemory without leaking.
test "ergonomic factorizations: allocation failures do not leak" {
    var ws = try jabr.Blas3(f64).Workspace.init(std.testing.allocator, std.testing.io, 1);
    defer ws.deinit();
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomExercise, .{&ws});
}

test "jabr.api.nrm2/asum infer the real result type" {
    var x = [_]f64{ 3, 4 };
    try testing.expectEqual(@as(f64, 5), try jabr.api.nrm2(jabr.vector(&x)));
    try testing.expectEqual(@as(f64, 7), try jabr.api.asum(jabr.vector(&x)));
    var z = [_]jabr.ComplexF32{ .{ .re = 3, .im = 0 }, .{ .re = 0, .im = -4 } };
    try testing.expectEqual(@as(f32, 5), try jabr.api.nrm2(jabr.vector(&z)));
    try testing.expectEqual(@as(f32, 7), try jabr.api.asum(jabr.vector(&z)));
}

test "non-square symmetric views are rejected before they are read" {
    const al = testing.allocator;
    var ws = try jabr.api.Workspace(f64).init(al, testing.io, 1);
    defer ws.deinit();
    // 2x3: a symmetric view of it would mirror (0, 2) from (2, 0), past the
    // parent's rows.
    var buf = [_]f64{ 1, 2, 3, 4, 5, 6 };
    const a = try jabr.rowMajor(&buf, 2, 3);
    try testing.expectError(error.DimensionMismatch, ws.lu(al, a.symmetric(.upper), .{}));
    try testing.expectError(error.DimensionMismatch, ws.qr(al, a.symmetric(.lower), .{}));
    try testing.expectError(error.DimensionMismatch, ws.cholesky(al, a.symmetric(.upper).conj(), .{}));
    var lbuf = [_]f64{ 1, 0, 1, 1 };
    const l = try jabr.rowMajor(&lbuf, 2, 2);
    var cbuf: [6]f64 = @splat(0);
    const c = try jabr.rowMajor(&cbuf, 2, 3);
    try testing.expectError(error.DimensionMismatch, ws.mul(c, l.lower(), a.symmetric(.upper), .{ .allocator = al }));
}

test "triangular mul/mulVec size errors leave the output unchanged" {
    const al = testing.allocator;
    var ws = try jabr.api.Workspace(f64).init(al, testing.io, 1);
    defer ws.deinit();
    var tbuf = [_]f64{ 1, 2, 3, 4, 5, 6 };
    const t = try jabr.rowMajor(&tbuf, 2, 3); // not square
    var bbuf = [_]f64{ 1, 2, 3, 4 };
    const b = try jabr.rowMajor(&bbuf, 2, 2);
    var cbuf = [_]f64{ 9, 9, 9, 9 };
    const c = try jabr.rowMajor(&cbuf, 2, 2);
    try testing.expectError(error.DimensionMismatch, ws.mul(c, t.lower(), b, .{}));
    try testing.expectEqualSlices(f64, &.{ 9, 9, 9, 9 }, &cbuf);
    try testing.expectError(error.DimensionMismatch, ws.mul(c, b, t.upper(), .{}));
    try testing.expectEqualSlices(f64, &.{ 9, 9, 9, 9 }, &cbuf);
    var pbuf = [_]f64{ 1, 2, 3, 4, 5, 6 }; // packed 3x3
    const p = try jabr.PackedTriangular(f64, .col_major).init(&pbuf, 3, .upper);
    try testing.expectError(error.DimensionMismatch, ws.mul(c, p, b, .{}));
    try testing.expectEqualSlices(f64, &.{ 9, 9, 9, 9 }, &cbuf);
    var x = [_]f64{ 1, 1 };
    var y = [_]f64{ 9, 9 };
    try testing.expectError(error.DimensionMismatch, ws.mulVec(jabr.vector(&y), t.lower(), jabr.vector(&x), .{}));
    try testing.expectError(error.DimensionMismatch, ws.mulVec(jabr.vector(&y), p, jabr.vector(&x), .{}));
    try testing.expectEqualSlices(f64, &.{ 9, 9 }, &y);
}

test "packed and strided shape arithmetic reports overflow" {
    const big = std.math.maxInt(usize) / 2;
    try testing.expectError(error.DimensionMismatch, jabr.packedLen(big));
    try testing.expectEqual(@as(usize, 6), try jabr.packedLen(3));
    var buf = [_]f64{ 1, 2, 3 };
    try testing.expectError(error.DimensionMismatch, jabr.PackedSymmetric(f64, .col_major).init(&buf, big, .upper));
    try testing.expectError(error.OutOfMemory, jabr.PackedSymmetric(f64, .col_major).alloc(testing.allocator, big, .upper));
    // A one-element vector may carry any nonzero stride, minInt(isize) too.
    const v = try jabr.Vector(f64).initStrided(buf[1..2], 1, std.math.minInt(isize));
    try testing.expectEqual(@as(f64, 2), v.get(0));
    // A band whose kl + ku + 1 wraps must not pass the size check.
    var ab = [_]f64{ 1, 2, 3, 4 };
    const V = jabr.Blas12(f64);
    const abm = try jabr.colMajor(&ab, 2, 2);
    const band = V.Storage.bandRef(.{ .ptr = abm.data.ptr, .rows = 2, .cols = 2, .ld = 2, .layout = .col_major }, 2, std.math.maxInt(usize), 1);
    var x = [_]f64{ 1, 1 };
    var y = [_]f64{ 0, 0 };
    try testing.expectError(error.DimensionMismatch, V.gemv(band, false, false, jabr.vector(@as([]const f64, &x)), 1, 0, jabr.vector(&y)));
}

test "ergonomic factorizations: failed LU/LDLT factors refuse solve and undefined det" {
    const al = testing.allocator;
    var ws = try jabr.api.Workspace(f64).init(al, testing.io, 1);
    defer ws.deinit();
    // Singular: the second column is twice the first.
    var s_buf = [_]f64{ 1, 2, 2, 4 };
    const Sm = try jabr.colMajor(&s_buf, 2, 2);
    const Fl = try ws.lu(al, Sm, .{ .check = false });
    defer Fl.free(al);
    try testing.expect(!Fl.issuccess());
    var b_buf = [_]f64{ 1, 2 };
    try testing.expectError(error.Singular, Fl.solve(&ws, al, jabr.vector(&b_buf), .{}));
    try testing.expectEqual(@as(f64, 0), try Fl.det());
    // Nonsingular but with a zero leading pivot: the unpivoted LDLT fails,
    // so its D does not give the determinant (-1) and the solve is refused.
    var h_buf = [_]f64{ 0, 1, 1, 0 };
    const Hm = try jabr.colMajor(&h_buf, 2, 2);
    const Fu = try ws.ldlt(al, Hm, .{ .pivot = false, .check = false });
    defer Fu.free(al);
    try testing.expect(!Fu.issuccess());
    try testing.expectError(error.Singular, Fu.det());
    try testing.expectError(error.Singular, Fu.solve(&ws, al, jabr.vector(&b_buf), .{}));
}

test "C ABI descriptor checks bound the byte span by the signed address space" {
    const M = jabr.matrix;
    const max = std.math.maxInt(usize);
    const imax: usize = std.math.maxInt(isize);
    // Vectors: the byte span, not just the element count, must be addressable.
    const V = jabr.Vector(f64);
    try testing.expect(V.spanFits(2, 1));
    try testing.expect(V.spanFits(2, -1));
    try testing.expect(V.spanFits(0, 0));
    try testing.expect(!V.spanFits(2, 0));
    try testing.expect(!V.spanFits(2, -(@as(isize, 1) << (@bitSizeOf(isize) - 4))));
    try testing.expect(!V.spanFits(2, std.math.minInt(isize)));
    try testing.expect(V.spanFits(1, std.math.minInt(isize)));
    try testing.expect(jabr.Vector(u8).spanFits(2, std.math.maxInt(isize) - 1));
    try testing.expect(!jabr.Vector(u8).spanFits(2, std.math.maxInt(isize)));
    // Packed: n(n+1)/2 may fit usize while its bytes exceed maxInt(isize).
    try testing.expect(M.packedFits(f64, 3));
    try testing.expect(M.packedFits(f64, 0));
    try testing.expect(!M.packedFits(f64, 2147483647));
    try testing.expect(!M.packedFits(f64, max));
    // Matrices, zero extents included: a 0 x 2 column-major descriptor with
    // ld = SIZE_MAX would form a wrapping j * ld offset.
    try testing.expect(!M.descriptorFits(f64, 0, 2, max, .col_major));
    try testing.expect(!M.descriptorFits(f64, 2, 0, max, .row_major));
    try testing.expect(M.descriptorFits(f64, 0, 2, 0, .col_major));
    try testing.expect(M.descriptorFits(f64, 0, 2, 5, .col_major));
    try testing.expect(M.descriptorFits(f64, 2, 0, max, .col_major));
    try testing.expect(M.descriptorFits(f64, 0, 0, max, .row_major));
    try testing.expect(M.descriptorFits(f64, 0, 1, max, .col_major));
    try testing.expect(M.descriptorFits(f64, 2, 3, 3, .row_major));
    try testing.expect(!M.descriptorFits(f64, 2, 3, imax / 8, .row_major));
    try testing.expect(!M.descriptorFits(f64, 3, 2, max, .col_major));
    // A too-small ld is left to the kernels (dimension mismatch).
    try testing.expect(M.descriptorFits(f64, 2, 3, 1, .row_major));
}

test "QR and LQ solves report an exactly zero pivot instead of returning Inf/NaN" {
    const al = testing.allocator;
    inline for (.{ f64, jabr.ComplexF32 }) |T| {
        var ws = try jabr.api.Workspace(T).init(al, testing.io, 1);
        defer ws.deinit();
        // Row-major 3x3 with a zero middle column (rank 2).
        var a_buf = [9]T{
            scalar(T, 1, 0), scalar(T, 0, 0), scalar(T, 2, 1),
            scalar(T, 3, 0), scalar(T, 0, 0), scalar(T, 1, 0),
            scalar(T, 0, 1), scalar(T, 0, 0), scalar(T, 4, 0),
        };
        const Am = try jabr.rowMajor(&a_buf, 3, 3);
        const b0 = [3]T{ scalar(T, 1, 0), scalar(T, 2, 0), scalar(T, 3, 0) };
        inline for (.{ false, true }) |pivot| {
            const F = try ws.qr(al, Am, .{ .pivot = pivot });
            defer F.free(al);
            var b = b0;
            try testing.expectError(error.Singular, F.solve(&ws, al, jabr.vector(&b), .{}));
            try testing.expectError(error.Singular, F.ldiv(&ws, jabr.vector(&b), .{ .allocator = al }));
            // The right-hand side is left untouched.
            for (b, b0) |x, y| try testing.expectEqual(y, x);
        }
        // Wide 2x3 with a zero row: A = L * Q has a zero L pivot.
        var w_buf = [6]T{
            scalar(T, 1, 0), scalar(T, 2, 0), scalar(T, 0, 1),
            scalar(T, 0, 0), scalar(T, 0, 0), scalar(T, 0, 0),
        };
        const Wm = try jabr.rowMajor(&w_buf, 2, 3);
        const Fl = try ws.lq(al, Wm, .{});
        defer Fl.free(al);
        var x = [3]T{ scalar(T, 1, 0), scalar(T, 2, 0), scalar(T, 7, 0) };
        try testing.expectError(error.Singular, Fl.ldiv(&ws, jabr.vector(&x), .{}));
        try testing.expectEqual(scalar(T, 7, 0), x[2]);
    }
}
