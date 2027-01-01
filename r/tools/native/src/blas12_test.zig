//! Tests for BLAS levels 1/2 (`blas12.zig`), GEMMT and the vector sugar:
//! every routine against a naive reference over dense (both layouts), band
//! (both band-array layouts) and packed storage, all option flags, positive
//! and negative increments, for real and complex scalars.

const std = @import("std");
const jabr = @import("jabr.zig");
const so = @import("scalar_ops.zig");

const testing = std.testing;

fn isC(comptime T: type) bool {
    return so.RealType(T) != T;
}
fn R(comptime T: type) type {
    return so.RealType(T);
}

fn rnd(comptime T: type, r: std.Random) T {
    const Re = R(T);
    if (comptime isC(T)) return .{ .re = @floatCast(r.float(f64) * 2 - 1), .im = @floatCast(r.float(f64) * 2 - 1) };
    return @as(Re, @floatCast(r.float(f64) * 2 - 1));
}

fn tol(comptime T: type) f64 {
    return switch (R(T)) {
        f16 => 5e-2,
        f32 => 1e-4,
        else => 1e-10,
    };
}

fn absd(comptime T: type, a: T, b: T) f64 {
    if (comptime isC(T)) return @abs(@as(f64, @floatCast(a.re - b.re))) + @abs(@as(f64, @floatCast(a.im - b.im)));
    return @abs(@as(f64, @floatCast(a - b)));
}

fn expectClose(comptime T: type, a: T, b: T, scale: f64) !void {
    if (absd(T, a, b) > tol(T) * (1 + scale)) {
        std.debug.print("mismatch: {any} vs {any}\n", .{ a, b });
        return error.TestExpectedApproxEq;
    }
}

/// Logical strided vector with BLAS semantics over a fresh buffer.
fn mkVec(comptime T: type, al: std.mem.Allocator, r: std.Random, n: usize, inc: isize) !jabr.Vector(T) {
    const need = try jabr.Vector(T).spanLen(n, inc);
    const buf = try al.alloc(T, @max(need, 1));
    for (buf) |*v| v.* = rnd(T, r);
    return .{ .data = buf[0..need], .len = n, .inc = inc };
}
fn freeVec(comptime T: type, al: std.mem.Allocator, v: jabr.Vector(T)) void {
    al.free(v.data.ptr[0..@max(v.data.len, 1)]);
}
fn snapshot(comptime T: type, al: std.mem.Allocator, v: jabr.Vector(T)) ![]T {
    const s = try al.alloc(T, v.len);
    for (s, 0..) |*e, i| e.* = v.get(i);
    return s;
}

fn conjT(comptime T: type, v: T) T {
    return so.ScalarOps(T).conj(v);
}
fn cjIf(comptime T: type, v: T, c: bool) T {
    return if (c) conjT(T, v) else v;
}

fn level1(comptime T: type) !void {
    const ops = so.ScalarOps(T);
    const V = jabr.Blas12(T);
    const al = testing.allocator;
    var prng = std.Random.DefaultPrng.init(7);
    const r = prng.random();
    const incs = [_]isize{ 1, 2, -1, -3 };
    for ([_]usize{ 0, 1, 5, 17 }) |n| for (incs) |ix| for (incs) |iy| {
        const x = try mkVec(T, al, r, n, ix);
        defer freeVec(T, al, x);
        const y = try mkVec(T, al, r, n, iy);
        defer freeVec(T, al, y);
        // dots
        var du = ops.zero();
        var dc = ops.zero();
        var sq: f64 = 0;
        var as: f64 = 0;
        for (0..n) |i| {
            du = ops.add(du, ops.mul(x.get(i), y.get(i)));
            dc = ops.add(dc, ops.mul(conjT(T, x.get(i)), y.get(i)));
            const xi = x.get(i);
            if (comptime isC(T)) {
                sq += @as(f64, @floatCast(xi.re)) * @as(f64, @floatCast(xi.re)) + @as(f64, @floatCast(xi.im)) * @as(f64, @floatCast(xi.im));
                as += @abs(@as(f64, @floatCast(xi.re))) + @abs(@as(f64, @floatCast(xi.im)));
            } else {
                sq += @as(f64, @floatCast(xi)) * @as(f64, @floatCast(xi));
                as += @abs(@as(f64, @floatCast(xi)));
            }
        }
        try expectClose(T, du, try V.dotu(x.asConst(), y.asConst()), @floatFromInt(n));
        try expectClose(T, dc, try V.dotc(x.asConst(), y.asConst()), @floatFromInt(n));
        const nr: f64 = @floatCast(try V.nrm2(x.asConst()));
        try testing.expectApproxEqAbs(@sqrt(sq), nr, tol(T) * (1 + @sqrt(sq)));
        const asr: f64 = @floatCast(try V.asum(x.asConst()));
        try testing.expectApproxEqAbs(as, asr, tol(T) * (1 + as));
        // iamax
        const im = try V.iamax(x.asConst());
        if (n == 0) try testing.expect(im == null) else {
            var best: usize = 0;
            var bv: f64 = -1;
            for (0..n) |i| {
                const xi = x.get(i);
                const v: f64 = if (comptime isC(T)) @abs(@as(f64, @floatCast(xi.re))) + @abs(@as(f64, @floatCast(xi.im))) else @abs(@as(f64, @floatCast(xi)));
                if (v > bv) {
                    bv = v;
                    best = i;
                }
            }
            try testing.expectEqual(best, im.?);
        }
        // axpy / axpby / scal
        const alpha = rnd(T, r);
        const beta = rnd(T, r);
        const x0 = try snapshot(T, al, x);
        defer al.free(x0);
        const y0 = try snapshot(T, al, y);
        defer al.free(y0);
        try V.axpy(alpha, x.asConst(), y);
        for (0..n) |i| try expectClose(T, ops.add(ops.mul(alpha, x0[i]), y0[i]), y.get(i), 1);
        for (0..n) |i| y.set(i, y0[i]);
        try V.axpby(alpha, x.asConst(), beta, y);
        for (0..n) |i| try expectClose(T, ops.add(ops.mul(alpha, x0[i]), ops.mul(beta, y0[i])), y.get(i), 1);
        try V.scal(alpha, x);
        for (0..n) |i| try expectClose(T, ops.mul(alpha, x0[i]), x.get(i), 1);
        // copy / swap
        try V.copy(x.asConst(), y);
        for (0..n) |i| try testing.expectEqual(x.get(i), y.get(i));
        for (0..n) |i| x.set(i, x0[i]);
        for (0..n) |i| y.set(i, y0[i]);
        try V.swap(x, y);
        for (0..n) |i| {
            try testing.expectEqual(y0[i], x.get(i));
            try testing.expectEqual(x0[i], y.get(i));
        }
        // rot (x currently y0, y currently x0)
        const c: R(T) = 0.6;
        const s = rnd(T, r);
        try V.rot(x, y, c, s);
        const cc = if (comptime isC(T)) ops.fromReal(c) else c;
        for (0..n) |i| {
            try expectClose(T, ops.add(ops.mul(cc, y0[i]), ops.mul(s, x0[i])), x.get(i), 1);
            try expectClose(T, ops.sub(ops.mul(cc, x0[i]), ops.mul(conjT(T, s), y0[i])), y.get(i), 1);
        }
    };
    // length mismatch
    var a = [_]T{ ops.one(), ops.one() };
    var b = [_]T{ops.one()};
    try testing.expectError(error.DimensionMismatch, V.dotu(jabr.ConstVector(T).init(&a), jabr.ConstVector(T).init(&b)));
    try testing.expectError(error.DimensionMismatch, V.axpy(ops.one(), jabr.ConstVector(T).init(&a), jabr.Vector(T).init(&b)));
}

test "blas1 all types, strides" {
    try level1(f64);
    try level1(f32);
    try level1(jabr.ComplexF64);
    try level1(jabr.ComplexF32);
    try level1(f16);
    try level1(f80);
    try level1(f128);
}

test "rotg / rotmg / rotm" {
    const V = jabr.Blas12(f64);
    const g = V.rotg(3, 4);
    try testing.expectApproxEqAbs(@as(f64, 5), g.r, 1e-14);
    try testing.expectApproxEqAbs(@as(f64, 0.6), g.c, 1e-14);
    try testing.expectApproxEqAbs(@as(f64, 0.8), g.s, 1e-14);
    const VC = jabr.Blas12(jabr.ComplexF64);
    const a = jabr.ComplexF64{ .re = 1, .im = 2 };
    const b = jabr.ComplexF64{ .re = -3, .im = 0.5 };
    const h = VC.rotg(a, b);
    // [c s; -conj(s) c] * [a; b] = [r; 0]
    const o = so.ScalarOps(jabr.ComplexF64);
    const cc = o.fromReal(h.c);
    const top = o.add(o.mul(cc, a), o.mul(h.s, b));
    const bot = o.sub(o.mul(cc, b), o.mul(o.conj(h.s), a));
    try testing.expectApproxEqAbs(h.r.re, top.re, 1e-14);
    try testing.expectApproxEqAbs(h.r.im, top.im, 1e-14);
    try testing.expectApproxEqAbs(@as(f64, 0), bot.re, 1e-14);
    try testing.expectApproxEqAbs(@as(f64, 0), bot.im, 1e-14);
    // rotmg zeros the second component of the scaled vector.
    const m = V.rotmg(2, 3, 1.5, -0.7);
    var x = [_]f64{1.5};
    var y = [_]f64{-0.7};
    try V.rotm(jabr.Vector(f64).init(&x), jabr.Vector(f64).init(&y), m.param);
    try testing.expectApproxEqAbs(@as(f64, 0), y[0], 1e-14);
    try testing.expectApproxEqAbs(m.x1, x[0], 1e-14);
}

// rotg near the ends of the exponent range: scaling by |a| + |b| overflowed
// (rotg(1e308, 1e308) gave NaN), and for complex subnormal inputs |a|, |b|
// and the norm carried so few bits that c^2 + |s|^2 missed 1 by ~10%.
test "rotg: huge and subnormal inputs" {
    inline for (.{ f32, f64, jabr.ComplexF32, jabr.ComplexF64 }) |T| {
        const Re = R(T);
        const V = jabr.Blas12(T);
        const o = so.ScalarOps(T);
        const big = std.math.floatMax(Re) / 2;
        const tm = std.math.floatTrueMin(Re);
        const eps = std.math.floatEps(Re);
        const cases = [_][4]Re{
            .{ big, 0, big, 0 },
            .{ -big, big / 2, big, -big / 4 },
            .{ 3 * tm, 0, 3 * tm, 0 },
            .{ tm, 2 * tm, 5 * tm, -tm },
            .{ 3 * tm, tm, 0.5, -0.25 },
            .{ 1, 0.5, 5 * tm, 3 * tm },
            .{ tm, 0, big, 0 },
        };
        for (cases) |cs| {
            const a: T = if (comptime isC(T)) .{ .re = cs[0], .im = cs[1] } else cs[0];
            const b: T = if (comptime isC(T)) .{ .re = cs[2], .im = cs[3] } else cs[2];
            const g = V.rotg(a, b);
            const s2 = if (comptime isC(T)) g.s.re * g.s.re + g.s.im * g.s.im else g.s * g.s;
            try testing.expectApproxEqAbs(@as(Re, 1), g.c * g.c + s2, 8 * eps);
            // |r| = hypot(|a|, |b|), computed here in exactly scaled form.
            const av = if (comptime isC(T)) std.math.hypot(a.re, a.im) else @abs(a);
            const bv = if (comptime isC(T)) std.math.hypot(b.re, b.im) else @abs(b);
            const sc = @max(av, bv);
            const want = sc * std.math.hypot(av / sc, bv / sc);
            const rv = if (comptime isC(T)) std.math.hypot(g.r.re, g.r.im) else @abs(g.r);
            try testing.expect(std.math.isFinite(rv));
            // (r itself rounds to a subnormal: allow its absolute ulp.)
            try testing.expect(@abs(rv - want) <= 8 * eps * want + 2 * tm);
            // Second row zeroes b: c*b - conj(s)*a = 0 (exactly scaled).
            const e = std.math.frexp(sc).exponent;
            const as = if (comptime isC(T)) T{ .re = std.math.ldexp(a.re, -e), .im = std.math.ldexp(a.im, -e) } else std.math.ldexp(a, -e);
            const bs = if (comptime isC(T)) T{ .re = std.math.ldexp(b.re, -e), .im = std.math.ldexp(b.im, -e) } else std.math.ldexp(b, -e);
            const bot = o.sub(o.mul(o.fromReal(g.c), bs), o.mul(o.conj(g.s), as));
            const botv = if (comptime isC(T)) std.math.hypot(bot.re, bot.im) else @abs(bot);
            try testing.expect(botv <= 8 * eps);
        }
    }
}

// ---------------------------------------------------------------------------
// Level 2
// ---------------------------------------------------------------------------

/// Dense logical matrix (row-major `m × n`) used as the reference.
fn Ref(comptime T: type) type {
    return struct {
        m: usize,
        n: usize,
        v: []T,
        fn get(s: @This(), i: usize, j: usize) T {
            return s.v[i * s.n + j];
        }
    };
}

fn randRef(comptime T: type, al: std.mem.Allocator, r: std.Random, m: usize, n: usize) !Ref(T) {
    const v = try al.alloc(T, m * n);
    for (v) |*e| e.* = rnd(T, r);
    return .{ .m = m, .n = n, .v = v };
}

/// Store `A` densely in `layout` with padding `pad`.
fn denseStore(comptime T: type, al: std.mem.Allocator, a: Ref(T), layout: jabr.Layout, pad: usize) !jabr.Blas12(T).MatMut {
    const inner = if (layout == .row_major) a.n else a.m;
    const outer = if (layout == .row_major) a.m else a.n;
    const ld = inner + pad;
    const buf = try al.alloc(T, @max(outer * ld, 1));
    for (buf) |*e| e.* = so.ScalarOps(T).zero();
    for (0..a.m) |i| for (0..a.n) |j| {
        buf[if (layout == .row_major) i * ld + j else j * ld + i] = a.get(i, j);
    };
    return .{ .ptr = buf.ptr, .rows = a.m, .cols = a.n, .ld = ld, .layout = layout };
}
fn freeStore(comptime T: type, al: std.mem.Allocator, d: jabr.Blas12(T).MatMut) void {
    const outer = if (d.layout == .row_major) d.rows else d.cols;
    al.free(d.ptr[0..@max(outer * d.ld, 1)]);
}

/// Band array of `A` (entries outside the band of `A` must be ignored).
fn bandStore(comptime T: type, al: std.mem.Allocator, a: Ref(T), kl: usize, ku: usize, layout: jabr.Layout) !jabr.Blas12(T).MatMut {
    const rows = kl + ku + 1;
    var full = Ref(T){ .m = rows, .n = a.n, .v = try al.alloc(T, rows * a.n) };
    defer al.free(full.v);
    for (full.v) |*e| e.* = so.ScalarOps(T).fromReal(@as(R(T), 99)); // garbage outside the band
    for (0..a.n) |j| for (0..a.m) |i| {
        if (i + ku >= j and i <= j + kl) full.v[(ku + i - j) * a.n + j] = a.get(i, j);
    };
    return denseStore(T, al, full, layout, 1);
}

/// Copy `A` restricted to its band (the logical band matrix).
fn bandOf(comptime T: type, al: std.mem.Allocator, a: Ref(T), kl: usize, ku: usize) !Ref(T) {
    const v = try al.alloc(T, a.m * a.n);
    for (0..a.m) |i| for (0..a.n) |j| {
        v[i * a.n + j] = if (i + ku >= j and i <= j + kl) a.get(i, j) else so.ScalarOps(T).zero();
    };
    return .{ .m = a.m, .n = a.n, .v = v };
}

fn packStore(comptime T: type, al: std.mem.Allocator, a: Ref(T), upper: bool) ![]T {
    const n = a.n;
    const p = try al.alloc(T, n * (n + 1) / 2);
    var k: usize = 0;
    for (0..n) |j| {
        if (upper) {
            for (0..j + 1) |i| {
                p[k] = a.get(i, j);
                k += 1;
            }
        } else {
            for (j..n) |i| {
                p[k] = a.get(i, j);
                k += 1;
            }
        }
    }
    return p;
}

/// The symmetric/Hermitian (optionally conjugated) matrix read from a triangle.
fn symFull(comptime T: type, a: Ref(T), upper: bool, herm: bool, cj: bool, i: usize, j: usize) T {
    const o = so.ScalarOps(T);
    const stored = if (upper) i <= j else i >= j;
    var v = if (stored) a.get(i, j) else a.get(j, i);
    if (!stored and herm) v = o.conj(v);
    if (i == j and herm) v = o.realPart(v);
    return cjIf(T, v, cj);
}

fn triFull(comptime T: type, a: Ref(T), upper: bool, unit: bool, i: usize, j: usize) T {
    const o = so.ScalarOps(T);
    if (i == j) return if (unit) o.one() else a.get(i, j);
    if (upper and i > j) return o.zero();
    if (!upper and i < j) return o.zero();
    return a.get(i, j);
}

fn level2(comptime T: type) !void {
    const o = so.ScalarOps(T);
    const V = jabr.Blas12(T);
    const al = testing.allocator;
    var prng = std.Random.DefaultPrng.init(11);
    const r = prng.random();
    const layouts = [_]jabr.Layout{ .row_major, .col_major };
    const bools = [_]bool{ false, true };

    // GEMV: dense and band.
    for ([_][2]usize{ .{ 0, 3 }, .{ 4, 0 }, .{ 5, 7 }, .{ 9, 4 } }) |mn| {
        const m = mn[0];
        const n = mn[1];
        const a0 = try randRef(T, al, r, m, n);
        defer al.free(a0.v);
        for ([_]?[2]usize{ null, .{ 1, 2 }, .{ 0, 0 }, .{ 3, 1 } }) |band| for (layouts) |lay| for (bools) |tr| for (bools) |cj| for ([_]isize{ 1, -2 }) |inc| {
            const a = if (band) |b| try bandOf(T, al, a0, b[0], b[1]) else a0;
            defer if (band != null) al.free(a.v);
            const st = if (band) |b| V.Storage{ .band = .{ .ab = try bandStore(T, al, a0, b[0], b[1], lay), .m = m, .kl = b[0], .ku = b[1] } } else V.Storage{ .dense = try denseStore(T, al, a, lay, 2) };
            defer freeStore(T, al, if (band != null) st.band.ab else st.dense);
            const lx = if (tr) m else n;
            const ly = if (tr) n else m;
            const x = try mkVec(T, al, r, lx, inc);
            defer freeVec(T, al, x);
            const y = try mkVec(T, al, r, ly, 1);
            defer freeVec(T, al, y);
            const y0 = try snapshot(T, al, y);
            defer al.free(y0);
            const alpha = rnd(T, r);
            const beta = rnd(T, r);
            try V.gemv(st, tr, cj, x.asConst(), alpha, beta, y);
            for (0..ly) |i| {
                var s = o.zero();
                for (0..lx) |k| {
                    const aij = if (tr) a.get(k, i) else a.get(i, k);
                    s = o.add(s, o.mul(cjIf(T, aij, cj), x.get(k)));
                }
                try expectClose(T, o.add(o.mul(alpha, s), o.mul(beta, y0[i])), y.get(i), @floatFromInt(lx));
            }
        };
    }

    // GER.
    for (layouts) |lay| for (bools) |cjy| {
        const a = try randRef(T, al, r, 4, 6);
        defer al.free(a.v);
        const st = try denseStore(T, al, a, lay, 1);
        defer freeStore(T, al, st);
        const x = try mkVec(T, al, r, 4, -1);
        defer freeVec(T, al, x);
        const y = try mkVec(T, al, r, 6, 2);
        defer freeVec(T, al, y);
        const alpha = rnd(T, r);
        try V.ger(st, x.asConst(), y.asConst(), alpha, cjy);
        for (0..4) |i| for (0..6) |j| {
            const want = o.add(a.get(i, j), o.mul(alpha, o.mul(x.get(i), cjIf(T, y.get(j), cjy))));
            const idx = if (lay == .row_major) i * st.ld + j else j * st.ld + i;
            try expectClose(T, want, st.ptr[idx], 1);
        };
    };

    // SYMV / HEMV (dense, band, packed), SYR/HER, SYR2/HER2 (dense, packed),
    // TRMV / TRSV (dense, band, packed).
    for ([_]usize{ 0, 1, 6, 11 }) |n| for (bools) |upper| for (bools) |herm| {
        if (herm and !isC(T)) continue;
        const a = try randRef(T, al, r, n, n);
        defer al.free(a.v);
        // Make the diagonal dominant so triangular solves are well conditioned.
        for (0..n) |i| a.v[i * n + i] = o.add(a.v[i * n + i], o.fromReal(@as(R(T), 4)));
        for ([_]u8{ 'd', 'b', 'p' }) |kind| for (layouts) |lay| {
            if (kind == 'p' and lay == .col_major) continue;
            const kb: usize = 2;
            const ar = if (kind == 'b') try bandOf(T, al, a, if (upper) 0 else kb, if (upper) kb else 0) else a;
            defer if (kind == 'b') al.free(ar.v);
            var pk: []T = &.{};
            defer if (kind == 'p') al.free(pk);
            const st: V.Storage = switch (kind) {
                'd' => .{ .dense = try denseStore(T, al, a, lay, 1) },
                'b' => .{ .band = .{ .ab = try bandStore(T, al, a, if (upper) 0 else kb, if (upper) kb else 0, lay), .m = n, .kl = if (upper) 0 else kb, .ku = if (upper) kb else 0 } },
                else => blk: {
                    pk = try packStore(T, al, a, upper);
                    break :blk .{ .pack = .{ .data = pk, .n = n, .upper = upper } };
                },
            };
            defer switch (st) {
                .dense => |d| freeStore(T, al, d),
                .band => |b| freeStore(T, al, b.ab),
                .pack => {},
            };
            for (bools) |cja| {
                const x = try mkVec(T, al, r, n, -1);
                defer freeVec(T, al, x);
                const y = try mkVec(T, al, r, n, 2);
                defer freeVec(T, al, y);
                const y0 = try snapshot(T, al, y);
                defer al.free(y0);
                const alpha = rnd(T, r);
                const beta = rnd(T, r);
                try V.symv(st, upper, herm, cja, x.asConst(), alpha, beta, y);
                for (0..n) |i| {
                    var s = o.zero();
                    for (0..n) |k| s = o.add(s, o.mul(symFull(T, ar, upper, herm, cja, i, k), x.get(k)));
                    try expectClose(T, o.add(o.mul(alpha, s), o.mul(beta, y0[i])), y.get(i), @floatFromInt(n));
                }
            }
            // triangular
            for (bools) |tr| for (bools) |cj| for (bools) |unit| {
                const x = try mkVec(T, al, r, n, if (tr) 1 else -2);
                defer freeVec(T, al, x);
                const x0 = try snapshot(T, al, x);
                defer al.free(x0);
                try V.trmv(st, upper, tr, cj, unit, x);
                for (0..n) |i| {
                    var s = o.zero();
                    for (0..n) |k| {
                        const v = if (tr) triFull(T, ar, upper, unit, k, i) else triFull(T, ar, upper, unit, i, k);
                        s = o.add(s, o.mul(cjIf(T, v, cj), x0[k]));
                    }
                    try expectClose(T, s, x.get(i), @floatFromInt(n * 4));
                }
                try V.trsv(st, upper, tr, cj, unit, x);
                for (0..n) |i| try expectClose(T, x0[i], x.get(i), @floatFromInt(n * 4));
            };
            // rank-1/2 updates (not band)
            if (kind != 'b') {
                const x = try mkVec(T, al, r, n, 1);
                defer freeVec(T, al, x);
                const y = try mkVec(T, al, r, n, -1);
                defer freeVec(T, al, y);
                const alpha = rnd(T, r);
                const store_get = struct {
                    fn f(s: V.Storage, i: usize, j: usize, nn: usize) T {
                        return switch (s) {
                            .dense => |d| d.ptr[if (d.layout == .row_major) i * d.ld + j else j * d.ld + i],
                            .pack => |p| p.data[if (p.upper) i + j * (j + 1) / 2 else i + j * (2 * nn - j - 1) / 2],
                            .band => unreachable,
                        };
                    }
                }.f;
                // snapshot the stored triangle
                const before = try al.alloc(T, n * n);
                defer al.free(before);
                for (0..n) |i| for (0..n) |j| {
                    before[i * n + j] = if ((upper and i <= j) or (!upper and i >= j)) store_get(st, i, j, n) else o.zero();
                };
                try V.syr2(st, upper, herm, x.asConst(), y.asConst(), alpha);
                for (0..n) |i| for (0..n) |j| {
                    if (!((upper and i <= j) or (!upper and i >= j))) continue;
                    const ac = if (herm) o.conj(alpha) else alpha;
                    var want = o.add(before[i * n + j], o.add(o.mul(alpha, o.mul(x.get(i), cjIf(T, y.get(j), herm))), o.mul(ac, o.mul(y.get(i), cjIf(T, x.get(j), herm)))));
                    if (herm and i == j) want = o.realPart(want);
                    try expectClose(T, want, store_get(st, i, j, n), 4);
                };
                for (0..n) |i| for (0..n) |j| {
                    before[i * n + j] = if ((upper and i <= j) or (!upper and i >= j)) store_get(st, i, j, n) else o.zero();
                };
                const ar1 = if (herm) o.realPart(alpha) else alpha;
                // A Hermitian rank-1 update takes a real alpha; a nonzero
                // imaginary part is rejected, not dropped.
                if (comptime isC(T)) if (herm and alpha.im != 0)
                    try testing.expectError(error.InvalidArgument, V.syr(st, upper, herm, x.asConst(), alpha));
                try V.syr(st, upper, herm, x.asConst(), ar1);
                for (0..n) |i| for (0..n) |j| {
                    if (!((upper and i <= j) or (!upper and i >= j))) continue;
                    var want = o.add(before[i * n + j], o.mul(ar1, o.mul(x.get(i), cjIf(T, x.get(j), herm))));
                    if (herm and i == j) want = o.realPart(want);
                    try expectClose(T, want, store_get(st, i, j, n), 4);
                };
            }
        };
    };
}

test "blas2 all storages and flags" {
    try level2(f64);
    try level2(jabr.ComplexF64);
    try level2(f32);
    try level2(jabr.ComplexF32);
    try level2(f80);
    try level2(jabr.Complex(f128));
}

test "gemmt all layouts and flags" {
    inline for (.{ f64, jabr.ComplexF64 }) |T| {
        const o = so.ScalarOps(T);
        const B = jabr.Blas3(T);
        const al = testing.allocator;
        var prng = std.Random.DefaultPrng.init(3);
        const r = prng.random();
        var ws = try B.Workspace.init(al, testing.io, 2);
        defer ws.deinit();
        const layouts = [_]jabr.Layout{ .row_major, .col_major };
        const bools = [_]bool{ false, true };
        const n = 37;
        const k = 23;
        for (layouts) |lc| for (layouts) |la| for (layouts) |lb| for (bools) |upper| for (bools) |atr| for (bools) |btr| for (bools) |acj| {
            const a = try randRef(T, al, r, if (atr) k else n, if (atr) n else k);
            defer al.free(a.v);
            const b = try randRef(T, al, r, if (btr) n else k, if (btr) k else n);
            defer al.free(b.v);
            const c = try randRef(T, al, r, n, n);
            defer al.free(c.v);
            const am = try denseStore(T, al, a, la, 1);
            defer freeStore(T, al, am);
            const bm = try denseStore(T, al, b, lb, 0);
            defer freeStore(T, al, bm);
            const cm = try denseStore(T, al, c, lc, 3);
            defer freeStore(T, al, cm);
            const alpha = rnd(T, r);
            const beta = rnd(T, r);
            const ar = B.MatRef{ .ptr = am.ptr, .rows = am.rows, .cols = am.cols, .ld = am.ld, .layout = am.layout };
            const br = B.MatRef{ .ptr = bm.ptr, .rows = bm.rows, .cols = bm.cols, .ld = bm.ld, .layout = bm.layout };
            try B.gemmtStrided(&ws, cm, upper, ar, atr, acj, br, btr, !acj, alpha, beta, 2);
            for (0..n) |i| for (0..n) |j| {
                const got = cm.ptr[if (lc == .row_major) i * cm.ld + j else j * cm.ld + i];
                if ((upper and i > j) or (!upper and i < j)) {
                    try testing.expectEqual(c.get(i, j), got);
                    continue;
                }
                var s = o.zero();
                for (0..k) |l| {
                    const av = cjIf(T, if (atr) a.get(l, i) else a.get(i, l), acj);
                    const bv = cjIf(T, if (btr) b.get(j, l) else b.get(l, j), !acj);
                    s = o.add(s, o.mul(av, bv));
                }
                try expectClose(T, o.add(o.mul(alpha, s), o.mul(beta, c.get(i, j))), got, k);
            };
        };
    }
}

test "vector sugar on native types" {
    const T = f64;
    const S = jabr.Blas3(T);
    const al = testing.allocator;
    // A = [1 2; 3 4] col-major, x = [1, 1]
    var ad = [_]T{ 1, 3, 2, 4 };
    const A = try jabr.ColMajorMatrix(T).init(&ad, 2, 2);
    var xd = [_]T{ 1, 1 };
    var yd = [_]T{ 0, 0 };
    const x = jabr.Vector(T).init(&xd);
    const y = jabr.Vector(T).init(&yd);
    try S.mulVec(y, A.asConst(), x.asConst(), .{});
    try testing.expectEqualSlices(T, &.{ 3, 7 }, &yd);
    try S.mulVec(y, A.transpose(), x, .{});
    try testing.expectEqualSlices(T, &.{ 4, 6 }, &yd);
    try S.mulVec(y, A.symmetric(.upper), x, .{}); // [1 2; 2 4]
    try testing.expectEqualSlices(T, &.{ 3, 6 }, &yd);
    try S.mulVec(y, A.lower(), x, .{}); // [1 0; 3 4]
    try testing.expectEqualSlices(T, &.{ 1, 7 }, &yd);
    try testing.expectError(error.AllocatorRequired, S.mulVec(y, A.lower(), x, .{ .beta = 1 }));
    try S.mulVec(y, A.lower(), x, .{ .beta = 1, .allocator = al });
    try testing.expectEqualSlices(T, &.{ 2, 14 }, &yd);
    // ldivVec inverts lmulVec
    try S.lmulVec(A.upper(), x);
    try testing.expectEqualSlices(T, &.{ 3, 4 }, &xd);
    try S.ldivVec(A.upper(), x);
    try testing.expectEqualSlices(T, &.{ 1, 1 }, &xd);
    try testing.expectEqual(@as(T, 2), try S.dot(x, x));
    try testing.expectApproxEqAbs(@sqrt(@as(T, 2)), try S.nrm2(x), 1e-15);
    // Two infinities: Inf (not Inf / Inf = NaN); NaN still wins.
    var infd = [_]T{ std.math.inf(T), 1, std.math.inf(T) };
    const xinf = jabr.Vector(T).init(&infd);
    try testing.expect(std.math.isPositiveInf(try S.nrm2(xinf)));
    infd[1] = std.math.nan(T);
    try testing.expect(std.math.isNan(try S.nrm2(xinf)));
    // row/col views
    const r1 = try A.row(1);
    try testing.expectEqual(@as(T, 4), r1.get(1));
    try testing.expectEqual(@as(isize, 2), r1.inc);
    try S.ger(A, x, x, 1);
    try testing.expectEqualSlices(T, &.{ 2, 4, 3, 5 }, &ad);
    var cd = [_]T{ 0, 0, 0, 0 };
    const C = try jabr.RowMajorMatrix(T).init(&cd, 2, 2);
    var ws = try S.Workspace.init(al, testing.io, 1);
    defer ws.deinit();
    try S.gemmt(&ws, C, A, A.transpose(), .{ .uplo = .upper });
    // A*Aᵀ with A = [2 3; 4 5]: [13 23; 23 41]; lower element untouched.
    try testing.expectEqualSlices(T, &.{ 13, 23, 0, 41 }, &cd);
}

// ---------------------------------------------------------------------------
// Packed matrix types and products of every operand kind
// ---------------------------------------------------------------------------

fn fillPacked(comptime T: type, p: anytype, r: std.Random) void {
    for (p.data) |*e| e.* = rnd(T, r);
    // Well-conditioned diagonal for solves.
    var i: usize = 0;
    while (i < p.n) : (i += 1) {
        const k = p.index(i, i);
        p.data[k] = so.ScalarOps(T).add(p.data[k], so.ScalarOps(T).fromReal(@as(R(T), 4)));
    }
}

/// Dense reference `alpha*A*B + beta*C` from `get` on any operand values.
fn refMul(comptime T: type, al: std.mem.Allocator, a: anytype, b: anytype, c0: []const T, m: usize, n: usize, k: usize, alpha: T, beta: T) ![]T {
    const o = so.ScalarOps(T);
    const out = try al.alloc(T, m * n);
    for (0..m) |i| for (0..n) |j| {
        var s = o.zero();
        for (0..k) |l| s = o.add(s, o.mul(a.get(i, l), b.get(l, j)));
        out[i * n + j] = o.add(o.mul(alpha, s), o.mul(beta, c0[i * n + j]));
    };
    return out;
}

/// Uniform `get` for every operand kind (views lack `get`).
fn Getter(comptime X: type) type {
    @setEvalBranchQuota(100_000);
    return struct {
        x: X,
        pub fn get(self: @This(), i: usize, j: usize) X.Scalar {
            const T = X.Scalar;
            const o = so.ScalarOps(T);
            const K = comptime @import("matrix.zig").kindOf(X);
            return switch (K) {
                .dense, .packed_symmetric, .packed_triangular => self.x.get(i, j),
                .conj => o.conj(self.x.parent.get(i, j)),
                .triangular => blk: {
                    const p = self.x.parent;
                    var v: T = undefined;
                    if (i == j) {
                        v = if (self.x.diag == .unit) o.one() else p.get(i, i);
                    } else if ((self.x.uplo == .lower) == (i > j)) v = p.get(i, j) else break :blk o.zero();
                    break :blk if (self.x.conjugated) o.conj(v) else v;
                },
                .symmetric => blk: {
                    const p = self.x.parent;
                    var v: T = undefined;
                    if (i == j) {
                        v = p.get(i, i);
                        if (self.x.hermitian) v = o.realPart(v);
                    } else if ((self.x.uplo == .lower) == (i > j)) v = p.get(i, j) else {
                        v = p.get(j, i);
                        if (self.x.hermitian) v = o.conj(v);
                    }
                    break :blk if (self.x.conjugated) o.conj(v) else v;
                },
            };
        }
    };
}
fn getter(x: anytype) Getter(@TypeOf(x)) {
    return .{ .x = x };
}

fn packedSuite(comptime T: type) !void {
    const o = so.ScalarOps(T);
    const S = jabr.Blas3(T);
    const al = testing.allocator;
    var prng = std.Random.DefaultPrng.init(23);
    const r = prng.random();
    var ws = try S.Workspace.init(al, testing.io, 1);
    defer ws.deinit();
    const n = 7;
    const k = 5;
    inline for (.{ jabr.Layout.row_major, jabr.Layout.col_major }) |pl| {
        inline for (.{ jabr.PackedKind.symmetric, jabr.PackedKind.hermitian, jabr.PackedKind.triangular }) |pk| {
            const P = @import("matrix.zig").PackedSymmetric(T, pl);
            _ = P;
            const PT = switch (pk) {
                .symmetric => jabr.PackedSymmetric(T, pl),
                .hermitian => jabr.PackedHermitian(T, pl),
                .triangular => jabr.PackedTriangular(T, pl),
            };
            for ([_]jabr.Uplo{ .lower, .upper }) |uplo| for ([_]bool{ false, true }) |cjp| for ([_]jabr.Diag{ .non_unit, .unit }) |diag| {
                if (pk != .triangular and diag == .unit) continue;
                var p = try PT.alloc(al, n, uplo);
                defer p.free(al);
                p.diag = diag;
                fillPacked(T, p, r);
                const pv = if (cjp) p.conj() else p;
                inline for (.{ jabr.Layout.row_major, jabr.Layout.col_major }) |bl| {
                    const bd = try al.alloc(T, n * k);
                    defer al.free(bd);
                    for (bd) |*e| e.* = rnd(T, r);
                    const Bm = try jabr.Matrix(T, bl).init(bd, n, k);
                    const cd = try al.alloc(T, n * k);
                    defer al.free(cd);
                    for (cd) |*e| e.* = rnd(T, r);
                    const Cm = try jabr.Matrix(T, bl).init(cd, n, k);
                    const c0 = try al.alloc(T, n * k);
                    defer al.free(c0);
                    for (0..n) |i| for (0..k) |j| {
                        c0[i * k + j] = Cm.get(i, j);
                    };
                    const alpha = rnd(T, r);
                    const beta = rnd(T, r);
                    // left: C = alpha*P*B + beta*C
                    try S.mul(&ws, Cm, pv, Bm.asConst(), .{ .alpha = alpha, .beta = beta, .allocator = al });
                    const want = try refMul(T, al, getter(pv), getter(Bm), c0, n, k, n, alpha, beta);
                    defer al.free(want);
                    for (0..n) |i| for (0..k) |j| try expectClose(T, want[i * k + j], Cm.get(i, j), n);
                    // right: D = alpha*Bᵀ*Pᵀ... use B transposed (k×n) times P
                    const dd = try al.alloc(T, k * n);
                    defer al.free(dd);
                    for (dd) |*e| e.* = o.zero();
                    const Dm = try jabr.Matrix(T, bl).init(dd, k, n);
                    const zeros = try al.alloc(T, k * n);
                    defer al.free(zeros);
                    for (zeros) |*e| e.* = o.zero();
                    try S.mul(&ws, Dm, Bm.adjoint(), pv.transpose(), .{ .alpha = alpha, .allocator = al });
                    const want2 = try refMul(T, al, getter(Bm.adjoint()), getter(pv.transpose()), zeros, k, n, n, alpha, o.zero());
                    defer al.free(want2);
                    for (0..k) |i| for (0..n) |j| try expectClose(T, want2[i * n + j], Dm.get(i, j), n);
                    if (pk == .triangular) {
                        // lmul / ldiv round trip, rmul / rdiv round trip.
                        for (0..n) |i| for (0..k) |j| Bm.set(i, j, c0[i * k + j]);
                        try S.lmul(&ws, pv, Bm, .{});
                        try S.ldiv(&ws, pv, Bm, .{});
                        for (0..n) |i| for (0..k) |j| try expectClose(T, c0[i * k + j], Bm.get(i, j), 8 * n);
                        const Bt = Bm.transpose();
                        try S.rmul(&ws, Bt, pv, .{});
                        try S.rdiv(&ws, Bt, pv, .{});
                        for (0..n) |i| for (0..k) |j| try expectClose(T, c0[i * k + j], Bm.get(i, j), 8 * n);
                    }
                }
                // mulVec / lmulVec / ldivVec
                var xd: [n]T = undefined;
                var yd: [n]T = undefined;
                for (&xd) |*e| e.* = rnd(T, r);
                for (&yd) |*e| e.* = rnd(T, r);
                const x = jabr.Vector(T).init(&xd);
                const y = jabr.Vector(T).init(&yd);
                const y0 = yd;
                const alpha = rnd(T, r);
                const beta = rnd(T, r);
                try S.mulVec(y, pv, x, .{ .alpha = alpha, .beta = beta, .allocator = al });
                for (0..n) |i| {
                    var s = o.zero();
                    for (0..n) |l| s = o.add(s, o.mul(pv.get(i, l), xd[l]));
                    try expectClose(T, o.add(o.mul(alpha, s), o.mul(beta, y0[i])), yd[i], n);
                }
                if (pk == .triangular) {
                    const x0 = xd;
                    try S.lmulVec(pv.transpose(), x);
                    try S.ldivVec(pv.transpose(), x);
                    for (0..n) |i| try expectClose(T, x0[i], xd[i], 8 * n);
                } else if (!cjp) {
                    // rank updates against get()
                    const before = try al.alloc(T, n * n);
                    defer al.free(before);
                    for (0..n) |i| for (0..n) |j| {
                        before[i * n + j] = p.get(i, j);
                    };
                    const a2 = if (pk == .hermitian) o.realPart(alpha) else alpha;
                    try S.rankUpdate(p, x, .{ .alpha = a2 });
                    for (0..n) |i| for (0..n) |j| {
                        const xj = if (pk == .hermitian) o.conj(xd[j]) else xd[j];
                        try expectClose(T, o.add(before[i * n + j], o.mul(a2, o.mul(xd[i], xj))), p.get(i, j), 4);
                    };
                    for (0..n) |i| for (0..n) |j| {
                        before[i * n + j] = p.get(i, j);
                    };
                    try S.rankUpdate2(p, x, y, .{ .alpha = alpha });
                    for (0..n) |i| for (0..n) |j| {
                        const h = pk == .hermitian;
                        const t1 = o.mul(alpha, o.mul(xd[i], if (h) o.conj(yd[j]) else yd[j]));
                        const t2 = o.mul(if (h) o.conj(alpha) else alpha, o.mul(yd[i], if (h) o.conj(xd[j]) else xd[j]));
                        try expectClose(T, o.add(before[i * n + j], o.add(t1, t2)), p.get(i, j), 4);
                    };
                }
            };
        }
    }
}

test "packed symmetric / Hermitian / triangular matrices" {
    try packedSuite(f64);
    try packedSuite(jabr.ComplexF64);
    try packedSuite(f32);
}

test "mul with every pair of operand kinds" {
    @setEvalBranchQuota(1_000_000);
    inline for (.{ f64, jabr.ComplexF64 }) |T| {
        const S = jabr.Blas3(T);
        const al = testing.allocator;
        var prng = std.Random.DefaultPrng.init(5);
        const r = prng.random();
        var ws = try S.Workspace.init(al, testing.io, 1);
        defer ws.deinit();
        const n = 6;
        var ad: [n * n]T = undefined;
        var bd: [n * n]T = undefined;
        for (&ad) |*e| e.* = rnd(T, r);
        for (&bd) |*e| e.* = rnd(T, r);
        const A = try jabr.RowMajorMatrix(T).init(&ad, n, n);
        const Bc = try jabr.ColMajorMatrix(T).init(&bd, n, n);
        var pd: [n * (n + 1) / 2]T = undefined;
        for (&pd) |*e| e.* = rnd(T, r);
        const PS = try jabr.PackedSymmetric(T, .col_major).init(&pd, n, .upper);
        const PH = try jabr.PackedHermitian(T, .row_major).init(&pd, n, .lower);
        const PT = try jabr.PackedTriangular(T, .col_major).initDiag(&pd, n, .lower, .unit);
        const ops_list = .{
            A.asConst(),   A.transpose(),       A.adjoint(),         A.lower(),
            A.unitUpper(), A.symmetric(.upper), A.hermitian(.lower), Bc.asConst(),
            Bc.conj(),     PS.asConst(),        PH.conj(),           PT.transpose(),
        };
        var cd: [n * n]T = undefined;
        const C = try jabr.ColMajorMatrix(T).init(&cd, n, n);
        const zero: [n * n]T = @splat(so.ScalarOps(T).zero());
        inline for (ops_list) |x| inline for (ops_list) |y| {
            try S.mul(&ws, C, x, y, .{ .allocator = al });
            const want = try refMul(T, al, getter(x), getter(y), &zero, n, n, n, so.ScalarOps(T).one(), so.ScalarOps(T).zero());
            defer al.free(want);
            for (0..n) |i| for (0..n) |j| try expectClose(T, want[i * n + j], C.get(i, j), n);
        };
    }
}

test "view get and packFrom from views" {
    const T = jabr.ComplexF64;
    const al = testing.allocator;
    var d = [_]T{ .{ .re = 1, .im = 1 }, .{ .re = 2, .im = 2 }, .{ .re = 3, .im = 3 }, .{ .re = 4, .im = 4 } };
    const M = (try jabr.RowMajorMatrix(T).init(&d, 2, 2)).asConst(); // [1+i 2+2i; 3+3i 4+4i]
    const H = M.hermitian(.upper);
    try testing.expectEqual(T{ .re = 1, .im = 0 }, H.get(0, 0));
    try testing.expectEqual(T{ .re = 2, .im = -2 }, H.get(1, 0));
    const L = M.lower();
    try testing.expectEqual(T{ .re = 0, .im = 0 }, L.get(0, 1));
    try testing.expectEqual(T{ .re = 3, .im = -3 }, L.conj().get(1, 0));
    try testing.expectEqual(T{ .re = 2, .im = -2 }, M.adjoint().get(1, 0));
    var p = try jabr.PackedHermitian(T, .row_major).zeros(al, 2, .lower);
    defer p.free(al);
    try p.packFrom(H);
    try testing.expectEqual(T{ .re = 2, .im = 2 }, p.get(0, 1));
    try testing.expectEqual(T{ .re = 4, .im = 0 }, p.get(1, 1));
    var q = try jabr.PackedTriangular(T, .col_major).zeros(al, 2, .upper);
    defer q.free(al);
    try testing.expectError(error.DimensionMismatch, q.packFrom(try M.sub(0, 0, 1, 2)));
}

test "packed tpsm/tpmm with alpha = 0 zero-fill X without reading T or X" {
    const V = jabr.Blas12(f64);
    // 2x2 upper packed triangle with a zero diagonal: a solve would divide by 0.
    var ap = [_]f64{ 0, 0, 0 };
    const st: V.Storage = .{ .pack = .{ .data = &ap, .n = 2, .upper = true } };
    for ([_]bool{ true, false }) |left| {
        var x = [_]f64{ 1, 1, 1, 1 };
        const xm: V.MatMut = .{ .ptr = &x, .rows = 2, .cols = 2, .ld = 2, .layout = .row_major };
        try V.trsm(st, true, false, false, false, xm, 0, left);
        for (x) |v| try testing.expectEqual(@as(f64, 0), v);
        var y = [_]f64{ 1, std.math.nan(f64), std.math.inf(f64), 1 };
        const ym: V.MatMut = .{ .ptr = &y, .rows = 2, .cols = 2, .ld = 2, .layout = .col_major };
        try V.trmm(st, true, false, false, false, ym, 0, left);
        for (y) |v| try testing.expectEqual(@as(f64, 0), v);
    }
    // Validation still runs first: a triangle mismatch is reported.
    var z = [_]f64{ 1, 1, 1, 1 };
    const zm: V.MatMut = .{ .ptr = &z, .rows = 2, .cols = 2, .ld = 2, .layout = .row_major };
    try testing.expectError(error.InvalidArgument, V.trsm(st, false, false, false, false, zm, 0, true));
    try testing.expectEqual(@as(f64, 1), z[0]);
    var w = [_]f64{ 1, 1, 1 };
    const wm: V.MatMut = .{ .ptr = &w, .rows = 3, .cols = 1, .ld = 1, .layout = .row_major };
    try testing.expectError(error.DimensionMismatch, V.trmm(st, true, false, false, false, wm, 0, true));
}

test "Hermitian syr/spr/her/rankUpdate reject a non-real alpha and leave A unchanged" {
    const C = jabr.ComplexF64;
    const V = jabr.Blas12(C);
    const z: C = .{ .re = 0, .im = 0 };
    const bad: C = .{ .re = 1, .im = 2 };
    var xd = [_]C{ .{ .re = 1, .im = 0 }, .{ .re = 1, .im = 0 } };
    const x = jabr.vector(@as([]const C, &xd));
    var a = [_]C{ z, z, z, z };
    const am: V.MatMut = .{ .ptr = &a, .rows = 2, .cols = 2, .ld = 2, .layout = .row_major };
    try testing.expectError(error.InvalidArgument, V.syr(.{ .dense = am }, true, true, x, bad));
    var ap = [_]C{ z, z, z };
    const pst: V.Storage = .{ .pack = .{ .data = &ap, .n = 2, .upper = true } };
    try testing.expectError(error.InvalidArgument, V.syr(pst, true, true, x, bad));
    for (a) |v| try testing.expectEqual(z, v);
    for (ap) |v| try testing.expectEqual(z, v);
    // Symmetric (non-Hermitian) updates accept any complex alpha.
    try V.syr(pst, true, false, x, bad);
    try testing.expectEqual(bad, ap[0]);
    // Real alpha still works for the Hermitian form.
    const one: C = .{ .re = 1, .im = 0 };
    try V.syr(.{ .dense = am }, true, true, x, one);
    try testing.expectEqual(one, a[0]);

    // Sugar: dense her and packed Hermitian rankUpdate.
    const S = jabr.Blas3(C);
    var bd = [_]C{ z, z, z, z };
    const bm = try jabr.rowMajor(&bd, 2, 2);
    try testing.expectError(error.InvalidArgument, S.her(bm, x, .{ .alpha = bad }));
    for (bd) |v| try testing.expectEqual(z, v);
    var pd = [_]C{ z, z, z };
    const p = try jabr.PackedHermitian(C, .col_major).init(&pd, 2, .upper);
    try testing.expectError(error.InvalidArgument, S.rankUpdate(p, x, .{ .alpha = bad }));
    for (pd) |v| try testing.expectEqual(z, v);
    try S.rankUpdate(p, x, .{ .alpha = one });
    try testing.expectEqual(one, pd[0]);
}
