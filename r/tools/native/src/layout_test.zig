//! Layout sweep: every kernel family through the native matrix types and the
//! LinearAlgebra-style sugar, for all row-/column-major mixes, transpose and
//! conjugate flags, padded leading dimensions, 1 and 4 threads, and several
//! scalar types, against a straightforward complex-f64 reference.

const std = @import("std");
const jabr = @import("jabr.zig");

const C64 = jabr.ComplexF64;
const Layout = jabr.Layout;
const layouts = [_]Layout{ .row_major, .col_major };

fn sc(comptime T: type, r: f64, im: f64) T {
    if (T == jabr.ComplexF64) return .{ .re = r, .im = im };
    if (T == jabr.ComplexF32) return .{ .re = @floatCast(r), .im = @floatCast(im) };
    return @floatCast(r);
}

fn isCplx(comptime T: type) bool {
    return T == jabr.ComplexF64 or T == jabr.ComplexF32;
}

fn cv(comptime T: type, x: T) C64 {
    if (comptime isCplx(T)) return .{ .re = x.re, .im = x.im };
    return .{ .re = @floatCast(x), .im = 0 };
}

fn cadd(a: C64, b: C64) C64 {
    return .{ .re = a.re + b.re, .im = a.im + b.im };
}
fn cmul(a: C64, b: C64) C64 {
    return .{ .re = a.re * b.re - a.im * b.im, .im = a.re * b.im + a.im * b.re };
}
fn cconj(a: C64) C64 {
    return .{ .re = a.re, .im = -a.im };
}
fn cabs(a: C64) f64 {
    return @sqrt(a.re * a.re + a.im * a.im);
}

fn tol(comptime T: type) f64 {
    return switch (T) {
        f64, jabr.ComplexF64 => 1e-12,
        f32, jabr.ComplexF32 => 2e-5,
        else => 4e-3,
    };
}

fn expectClose(comptime T: type, got: C64, want: C64, mag: f64) !void {
    const d = cabs(.{ .re = got.re - want.re, .im = got.im - want.im });
    if (!(d <= tol(T) * (1 + mag))) {
        std.debug.print("mismatch: got ({d},{d}) want ({d},{d}) mag {d}\n", .{ got.re, got.im, want.re, want.im, mag });
        return error.TestExpectedApproxEqual;
    }
}

fn make(comptime T: type, comptime L: Layout, al: std.mem.Allocator, rows: usize, cols: usize, pad: usize, seed: usize) !jabr.Matrix(T, L) {
    const inner = if (L == .row_major) cols else rows;
    const outer = if (L == .row_major) rows else cols;
    const ld = inner + pad;
    const len = if (rows == 0 or cols == 0) 0 else (outer - 1) * ld + inner;
    const buf = try al.alloc(T, len);
    for (buf, 0..) |*v, i| {
        const x = @sin(@as(f64, @floatFromInt(i * 3 + seed * 7 + 1))) * 0.9;
        const y = @cos(@as(f64, @floatFromInt(i * 5 + seed * 11 + 2))) * 0.7;
        v.* = sc(T, x, y);
    }
    return jabr.Matrix(T, L).initWithLd(buf, rows, cols, ld);
}

/// Logical element of op(X), op = transpose (`tr`) / conjugate (`cj`).
fn opv(comptime T: type, x: anytype, tr: bool, cj: bool, i: usize, j: usize) C64 {
    const v = cv(T, if (tr) x.get(j, i) else x.get(i, j));
    return if (cj) cconj(v) else v;
}

fn snapshot(comptime T: type, al: std.mem.Allocator, x: anytype) ![]C64 {
    const out = try al.alloc(C64, x.rows * x.cols);
    var i: usize = 0;
    while (i < x.rows) : (i += 1) {
        var j: usize = 0;
        while (j < x.cols) : (j += 1) out[i * x.cols + j] = cv(T, x.get(i, j));
    }
    return out;
}

fn gemmCall(comptime B: type, ws: anytype, c: anytype, a: anytype, b: anytype, acj: bool, bcj: bool, o: B.GemmOptions) !void {
    if (acj) {
        if (bcj) try B.gemm(ws, c, a.conj(), b.conj(), o) else try B.gemm(ws, c, a.conj(), b, o);
    } else {
        if (bcj) try B.gemm(ws, c, a, b.conj(), o) else try B.gemm(ws, c, a, b, o);
    }
}

fn sweepGemm(comptime T: type, ws: anytype, al: std.mem.Allocator) !void {
    const B = jabr.Blas3(T);
    const alpha = sc(T, 1.25, -0.5);
    const beta = sc(T, -0.75, 0.25);
    const sizes = [_][3]usize{ .{ 5, 4, 3 }, .{ 23, 19, 21 }, .{ 0, 3, 2 }, .{ 3, 2, 0 } };
    inline for (layouts) |LC| inline for (layouts) |LA| inline for (layouts) |LB| {
        for (sizes) |sz| for ([_]usize{ 0, 3 }) |pad| for ([_]usize{ 1, 4 }) |nt| {
            for (0..16) |flags| {
                const atr = flags & 1 != 0;
                const acj = flags & 2 != 0;
                const btr = flags & 4 != 0;
                const bcj = flags & 8 != 0;
                const m = sz[0];
                const n = sz[1];
                const k = sz[2];
                const a = try make(T, LA, al, if (atr) k else m, if (atr) m else k, pad, 1);
                defer a.free(al);
                const b = try make(T, LB, al, if (btr) n else k, if (btr) k else n, pad, 2);
                defer b.free(al);
                const c = try make(T, LC, al, m, n, pad, 3);
                defer c.free(al);
                const c0 = try snapshot(T, al, c);
                defer al.free(c0);
                try gemmCall(B, ws, c, a, b, acj, bcj, .{ .alpha = alpha, .beta = beta, .trans_a = atr, .trans_b = btr, .threads = nt });
                for (0..m) |i| for (0..n) |j| {
                    var s = C64{ .re = 0, .im = 0 };
                    var mag: f64 = 0;
                    for (0..k) |q| {
                        const p = cmul(opv(T, a, atr, acj, i, q), opv(T, b, btr, bcj, q, j));
                        s = cadd(s, p);
                        mag += cabs(p);
                    }
                    const want = cadd(cmul(cv(T, alpha), s), cmul(cv(T, beta), c0[i * n + j]));
                    try expectClose(T, cv(T, c.get(i, j)), want, mag + cabs(c0[i * n + j]));
                };
            }
        };
    };
}

fn sweepRankk(comptime T: type, ws: anytype, al: std.mem.Allocator) !void {
    const B = jabr.Blas3(T);
    const cplx = comptime isCplx(T);
    const sizes = [_][2]usize{ .{ 6, 4 }, .{ 27, 22 }, .{ 3, 0 } };
    inline for (layouts) |LC| inline for (layouts) |LA| inline for (layouts) |LB| {
        for (sizes) |sz| for ([_]usize{ 0, 2 }) |pad| for ([_]usize{ 1, 4 }) |nt| {
            for (0..32) |flags| {
                const upper = flags & 1 != 0;
                const tr = flags & 2 != 0;
                const herm = flags & 4 != 0;
                const two = flags & 8 != 0;
                const cjv = flags & 16 != 0; // operands passed as conj() views
                const n = sz[0];
                const k = sz[1];
                const a = try make(T, LA, al, if (tr) k else n, if (tr) n else k, pad, 4);
                defer a.free(al);
                const b = try make(T, LB, al, if (tr) k else n, if (tr) n else k, pad, 5);
                defer b.free(al);
                const c = try make(T, LC, al, n, n, pad, 6);
                defer c.free(al);
                const c0 = try snapshot(T, al, c);
                defer al.free(c0);
                const uplo: jabr.Uplo = if (upper) .upper else .lower;
                // Logical L = op(A), R = op(B): transpose for symmetric,
                // conjugate transpose for Hermitian updates.
                const ltr = tr;
                const lcj = cjv != (herm and tr);
                var alpha = sc(T, 0.75, if (herm and !two) 0 else -0.4);
                const beta_r: f64 = -0.5;
                if (herm and !cplx) alpha = sc(T, 0.75, 0);
                if (herm) {
                    if (two) {
                        if (cjv) try B.her2k(ws, c, a.conj(), b.conj(), .{ .uplo = uplo, .trans = tr, .alpha = alpha, .beta = @floatCast(beta_r), .threads = nt }) else try B.her2k(ws, c, a, b, .{ .uplo = uplo, .trans = tr, .alpha = alpha, .beta = @floatCast(beta_r), .threads = nt });
                    } else {
                        const ar: B.RealScalar = @floatCast(0.75);
                        if (cjv) try B.herk(ws, c, a.conj(), .{ .uplo = uplo, .trans = tr, .alpha = ar, .beta = @floatCast(beta_r), .threads = nt }) else try B.herk(ws, c, a, .{ .uplo = uplo, .trans = tr, .alpha = ar, .beta = @floatCast(beta_r), .threads = nt });
                    }
                } else {
                    const beta = sc(T, beta_r, 0.3);
                    if (two) {
                        if (cjv) try B.syr2k(ws, c, a.conj(), b.conj(), .{ .uplo = uplo, .trans = tr, .alpha = alpha, .beta = beta, .threads = nt }) else try B.syr2k(ws, c, a, b, .{ .uplo = uplo, .trans = tr, .alpha = alpha, .beta = beta, .threads = nt });
                    } else {
                        if (cjv) try B.syrk(ws, c, a.conj(), .{ .uplo = uplo, .trans = tr, .alpha = alpha, .beta = beta, .threads = nt }) else try B.syrk(ws, c, a, .{ .uplo = uplo, .trans = tr, .alpha = alpha, .beta = beta, .threads = nt });
                    }
                }
                const beta_c: C64 = if (herm) .{ .re = beta_r, .im = 0 } else cv(T, sc(T, beta_r, 0.3));
                const al_c = cv(T, alpha);
                for (0..n) |i| for (0..n) |j| {
                    const in_tri = if (upper) i <= j else i >= j;
                    const got = cv(T, c.get(i, j));
                    if (!in_tri) {
                        try std.testing.expect(got.re == c0[i * n + j].re and got.im == c0[i * n + j].im);
                        continue;
                    }
                    var s = C64{ .re = 0, .im = 0 };
                    var mag: f64 = 0;
                    for (0..k) |q| {
                        // L[i,q] * R'[j,q] where R' = conj (Hermitian) of second factor.
                        const li = opv(T, a, ltr, lcj, i, q);
                        if (two) {
                            const ri = opv(T, b, ltr, lcj, i, q);
                            const lj = opv(T, a, ltr, lcj, j, q);
                            const rj = opv(T, b, ltr, lcj, j, q);
                            const p1 = cmul(cmul(al_c, li), if (herm) cconj(rj) else rj);
                            const p2 = cmul(cmul(if (herm) cconj(al_c) else al_c, ri), if (herm) cconj(lj) else lj);
                            s = cadd(s, cadd(p1, p2));
                            mag += cabs(p1) + cabs(p2);
                        } else {
                            const lj = opv(T, a, ltr, lcj, j, q);
                            const p = cmul(cmul(al_c, li), if (herm) cconj(lj) else lj);
                            s = cadd(s, p);
                            mag += cabs(p);
                        }
                    }
                    var want = cadd(s, cmul(beta_c, c0[i * n + j]));
                    if (herm and i == j) want.im = 0;
                    try expectClose(T, got, want, mag + cabs(c0[i * n + j]));
                };
            }
        };
    };
}

fn symElem(comptime T: type, a: anytype, upper: bool, herm: bool, i: usize, j: usize) C64 {
    if (i == j) {
        const v = cv(T, a.get(i, i));
        return if (herm) .{ .re = v.re, .im = 0 } else v;
    }
    const sel = if (upper) i < j else i > j;
    if (sel) return cv(T, a.get(i, j));
    const v = cv(T, a.get(j, i));
    return if (herm) cconj(v) else v;
}

fn sweepSymm(comptime T: type, ws: anytype, al: std.mem.Allocator) !void {
    const B = jabr.Blas3(T);
    const alpha = sc(T, 1.1, 0.3);
    const beta = sc(T, -0.6, 0.2);
    inline for (layouts) |LC| inline for (layouts) |LA| inline for (layouts) |LB| {
        for ([_][2]usize{ .{ 5, 4 }, .{ 24, 17 } }) |sz| for ([_]usize{ 0, 2 }) |pad| for ([_]usize{ 1, 4 }) |nt| {
            for (0..32) |flags| {
                const left = flags & 1 != 0;
                const upper = flags & 2 != 0;
                const herm = flags & 4 != 0;
                const acj = flags & 8 != 0;
                const btr = flags & 16 != 0;
                const m = sz[0];
                const n = sz[1];
                const ad = if (left) m else n;
                const a = try make(T, LA, al, ad, ad, pad, 7);
                defer a.free(al);
                const b = try make(T, LB, al, if (btr) n else m, if (btr) m else n, pad, 8);
                defer b.free(al);
                const c = try make(T, LC, al, m, n, pad, 9);
                defer c.free(al);
                const c0 = try snapshot(T, al, c);
                defer al.free(c0);
                const uplo: jabr.Uplo = if (upper) .upper else .lower;
                var s = if (herm) a.hermitian(uplo) else a.symmetric(uplo);
                if (acj) s = s.conj();
                const opts = B.MulOptions{ .alpha = alpha, .beta = beta, .threads = nt };
                if (left) {
                    if (btr) try B.mul(ws, c, s, b.transpose(), opts) else try B.mul(ws, c, s, b, opts);
                } else {
                    if (btr) try B.mul(ws, c, b.transpose(), s, opts) else try B.mul(ws, c, b, s, opts);
                }
                for (0..m) |i| for (0..n) |j| {
                    var acc = C64{ .re = 0, .im = 0 };
                    var mag: f64 = 0;
                    for (0..ad) |q| {
                        const sv0 = if (left) symElem(T, a, upper, herm, i, q) else symElem(T, a, upper, herm, q, j);
                        const sv = if (acj) cconj(sv0) else sv0;
                        const bv = if (left) opv(T, b, btr, false, q, j) else opv(T, b, btr, false, i, q);
                        const p = cmul(sv, bv);
                        acc = cadd(acc, p);
                        mag += cabs(p);
                    }
                    const want = cadd(cmul(cv(T, alpha), acc), cmul(cv(T, beta), c0[i * n + j]));
                    try expectClose(T, cv(T, c.get(i, j)), want, mag + cabs(c0[i * n + j]));
                };
            }
        };
    };
}

fn triElem(comptime T: type, a: anytype, upper: bool, unit: bool, i: usize, j: usize) C64 {
    if (i == j) return if (unit) .{ .re = 1, .im = 0 } else cv(T, a.get(i, i));
    const sel = if (upper) i < j else i > j;
    return if (sel) cv(T, a.get(i, j)) else .{ .re = 0, .im = 0 };
}

fn sweepTri(comptime T: type, ws: anytype, al: std.mem.Allocator) !void {
    const B = jabr.Blas3(T);
    const alpha = sc(T, 0.8, -0.35);
    inline for (layouts) |LA| inline for (layouts) |LX| {
        for ([_][2]usize{ .{ 6, 5 }, .{ 41, 30 } }) |sz| for ([_]usize{ 0, 3 }) |pad| for ([_]usize{ 1, 4 }) |nt| {
            for (0..64) |flags| {
                const left = flags & 1 != 0;
                const upper = flags & 2 != 0;
                const tr = flags & 4 != 0;
                const cj = flags & 8 != 0;
                const unit = flags & 16 != 0;
                const is_trmm = flags & 32 != 0;
                const m = sz[0];
                const n = sz[1];
                const ad = if (left) m else n;
                const a = try make(T, LA, al, ad, ad, pad, 10);
                defer a.free(al);
                // Diagonally dominant so the solves are well conditioned.
                for (0..ad) |i| a.set(i, i, sc(T, @as(f64, @floatFromInt(ad)) + 2, 0.5));
                const x = try make(T, LX, al, m, n, pad, 11);
                defer x.free(al);
                const x0 = try snapshot(T, al, x);
                defer al.free(x0);
                const uplo: jabr.Uplo = if (upper) .upper else .lower;
                var t = if (unit) (if (upper) a.unitUpper() else a.unitLower()) else (if (upper) a.upper() else a.lower());
                if (cj) t = t.conj();
                // op(T) element (i, j).
                const Ctx = struct {
                    fn op(aa: anytype, up: bool, un: bool, trr: bool, cjj: bool, i: usize, j: usize) C64 {
                        const v = if (trr) triElem(T, aa, up, un, j, i) else triElem(T, aa, up, un, i, j);
                        return if (cjj) cconj(v) else v;
                    }
                };
                _ = uplo;
                if (is_trmm) {
                    if (tr) {
                        if (left) try B.lmul(ws, t.transpose(), x, .{ .threads = nt }) else try B.rmul(ws, x, t.transpose(), .{ .threads = nt });
                    } else {
                        if (left) try B.lmul(ws, t, x, .{ .threads = nt }) else try B.rmul(ws, x, t, .{ .threads = nt });
                    }
                    for (0..m) |i| for (0..n) |j| {
                        var acc = C64{ .re = 0, .im = 0 };
                        var mag: f64 = 0;
                        for (0..ad) |q| {
                            const p = if (left)
                                cmul(Ctx.op(a, upper, unit, tr, cj, i, q), x0[q * n + j])
                            else
                                cmul(x0[i * n + q], Ctx.op(a, upper, unit, tr, cj, q, j));
                            acc = cadd(acc, p);
                            mag += cabs(p);
                        }
                        try expectClose(T, cv(T, x.get(i, j)), acc, mag);
                    };
                } else {
                    if (tr) {
                        if (left) try B.ldiv(ws, t.transpose(), x, .{ .alpha = alpha, .threads = nt }) else try B.rdiv(ws, x, t.transpose(), .{ .alpha = alpha, .threads = nt });
                    } else {
                        if (left) try B.ldiv(ws, t, x, .{ .alpha = alpha, .threads = nt }) else try B.rdiv(ws, x, t, .{ .alpha = alpha, .threads = nt });
                    }
                    // Residual: op(T) * Y == alpha * X0 (left) or Y * op(T).
                    for (0..m) |i| for (0..n) |j| {
                        var acc = C64{ .re = 0, .im = 0 };
                        var mag: f64 = 0;
                        for (0..ad) |q| {
                            const p = if (left)
                                cmul(Ctx.op(a, upper, unit, tr, cj, i, q), cv(T, x.get(q, j)))
                            else
                                cmul(cv(T, x.get(i, q)), Ctx.op(a, upper, unit, tr, cj, q, j));
                            acc = cadd(acc, p);
                            mag += cabs(p);
                        }
                        try expectClose(T, acc, cmul(cv(T, alpha), x0[i * n + j]), mag);
                    };
                }
            }
        };
    };
}

fn sweepAll(comptime T: type) !void {
    const al = std.testing.allocator;
    var ws = try jabr.Blas3(T).Workspace.init(al, std.testing.io, 4);
    defer ws.deinit();
    try sweepGemm(T, &ws, al);
    try sweepRankk(T, &ws, al);
    try sweepSymm(T, &ws, al);
    try sweepTri(T, &ws, al);
}

test "layout sweep f64" {
    try sweepAll(f64);
}
test "layout sweep f32" {
    try sweepAll(f32);
}
test "layout sweep ComplexF64" {
    try sweepAll(jabr.ComplexF64);
}
test "layout sweep ComplexF32" {
    try sweepAll(jabr.ComplexF32);
}
test "layout sweep f16 (generic scalar path)" {
    try sweepAll(f16);
}

test "mul with triangular factor and beta, structured pairs, allocator handling" {
    const T = jabr.ComplexF64;
    const B = jabr.Blas3(T);
    const al = std.testing.allocator;
    var ws = try B.Workspace.init(al, std.testing.io, 2);
    defer ws.deinit();
    const a = try make(T, .col_major, al, 6, 6, 1, 20);
    defer a.free(al);
    const b = try make(T, .row_major, al, 6, 4, 0, 21);
    defer b.free(al);
    const c = try make(T, .col_major, al, 6, 4, 2, 22);
    defer c.free(al);
    const c0 = try snapshot(T, al, c);
    defer al.free(c0);
    const alpha = sc(T, 0.5, 0.25);
    const beta = sc(T, 2, -1);
    // Triangular factor with beta != 0 needs an allocator.
    try std.testing.expectError(error.AllocatorRequired, B.mul(&ws, c, a.upper(), b, .{ .alpha = alpha, .beta = beta }));
    try B.mul(&ws, c, a.upper().adjoint(), b, .{ .alpha = alpha, .beta = beta, .allocator = al });
    for (0..6) |i| for (0..4) |j| {
        var acc = C64{ .re = 0, .im = 0 };
        for (0..6) |q| {
            const t = cconj(triElem(T, a, true, false, q, i));
            acc = cadd(acc, cmul(t, cv(T, b.get(q, j))));
        }
        const want = cadd(cmul(cv(T, alpha), acc), cmul(cv(T, beta), c0[i * 4 + j]));
        try expectClose(T, cv(T, c.get(i, j)), want, 50);
    };
    // Symmetric times triangular: the triangular factor is materialized.
    const sq = try make(T, .row_major, al, 6, 6, 0, 23);
    defer sq.free(al);
    const out = try jabr.ColMajorMatrix(T).zeros(al, 6, 6);
    defer out.free(al);
    try std.testing.expectError(error.AllocatorRequired, B.mul(&ws, out, a.symmetric(.lower), sq.lower(), .{}));
    try B.mul(&ws, out, a.symmetric(.lower), sq.unitLower(), .{ .allocator = al });
    for (0..6) |i| for (0..6) |j| {
        var acc = C64{ .re = 0, .im = 0 };
        for (0..6) |q| acc = cadd(acc, cmul(symElem(T, a, false, false, i, q), triElem(T, sq, false, true, q, j)));
        try expectClose(T, cv(T, out.get(i, j)), acc, 50);
    };
    // lmul/rmul with a dense factor copy B through the allocator.
    const x = try make(T, .row_major, al, 6, 4, 0, 24);
    defer x.free(al);
    const x0 = try snapshot(T, al, x);
    defer al.free(x0);
    try std.testing.expectError(error.AllocatorRequired, B.lmul(&ws, a, x, .{}));
    try B.lmul(&ws, a.transpose(), x, .{ .allocator = al });
    for (0..6) |i| for (0..4) |j| {
        var acc = C64{ .re = 0, .im = 0 };
        for (0..6) |q| acc = cadd(acc, cmul(cv(T, a.get(q, i)), x0[q * 4 + j]));
        try expectClose(T, cv(T, x.get(i, j)), acc, 50);
    };
    const y = try make(T, .col_major, al, 4, 6, 0, 25);
    defer y.free(al);
    const y0 = try snapshot(T, al, y);
    defer al.free(y0);
    try B.rmul(&ws, y, a.hermitian(.upper), .{ .allocator = al });
    for (0..4) |i| for (0..6) |j| {
        var acc = C64{ .re = 0, .im = 0 };
        for (0..6) |q| acc = cadd(acc, cmul(y0[i * 6 + q], symElem(T, a, true, true, q, j)));
        try expectClose(T, cv(T, y.get(i, j)), acc, 50);
    };
}

test "native matrix types: alloc, views, transpose, copy" {
    const al = std.testing.allocator;
    const M = jabr.ColMajorMatrix(f64);
    const m = try M.alloc(al, 3, 2);
    defer m.free(al);
    for (0..3) |i| for (0..2) |j| m.set(i, j, @floatFromInt(10 * i + j));
    try std.testing.expectEqual(@as(f64, 21), m.get(2, 1));
    try std.testing.expectEqual(@as(f64, 21), try m.at(2, 1));
    try std.testing.expectError(error.DimensionMismatch, m.at(3, 0));
    // Column-major storage order.
    try std.testing.expectEqualSlices(f64, &.{ 0, 10, 20, 1, 11, 21 }, m.data);
    const t = m.transpose();
    try std.testing.expect(@TypeOf(t) == jabr.RowMajorMatrix(f64));
    try std.testing.expectEqual(@as(f64, 21), t.get(1, 2));
    try std.testing.expect(t.data.ptr == m.data.ptr);
    const s = try m.sub(1, 1, 2, 1);
    try std.testing.expectEqual(@as(f64, 11), s.get(0, 0));
    try std.testing.expectEqual(@as(f64, 21), s.get(1, 0));
    const r = try m.transpose().dupe(al);
    defer r.free(al);
    try std.testing.expectEqualSlices(f64, &.{ 0, 10, 20, 1, 11, 21 }, r.data);
    const z = try jabr.RowMajorMatrix(f64).zeros(al, 2, 3);
    defer z.free(al);
    try z.copyFrom(m.transpose());
    try std.testing.expectEqualSlices(f64, &.{ 0, 10, 20, 1, 11, 21 }, z.data);
    try std.testing.expectError(error.DimensionMismatch, z.copyFrom(m));
    var buf: [5]f64 = @splat(0);
    try std.testing.expectError(error.DimensionMismatch, M.init(&buf, 3, 2));
    try std.testing.expectError(error.DimensionMismatch, M.initWithLd(&buf, 2, 2, 1));
}
