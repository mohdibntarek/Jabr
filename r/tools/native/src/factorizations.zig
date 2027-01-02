//! Dense Cholesky, LDLT, QR and LU factorizations on top of the Zig BLAS
//! kernels.  All algorithms are comptime-generic over the scalar type and
//! column-major dense storage.  Pivot/permutation arrays are written in
//! either 0-based or 1-based form selected at comptime (`IndexBase`), with
//! zero runtime cost.

const std = @import("std");
const jabr = @import("jabr.zig");
const FactorOps = @import("factor_ops.zig").FactorOps;
const blas3_config = @import("blas3_config.zig");

pub inline fn factAbsMax(comptime T: type, x: T) FactorOps(T).RealScalar {
    if (T == jabr.ComplexF64 or T == jabr.ComplexF32) {
        // NaN-propagating like Julia's `max`: tiny-pivot checks then take the
        // same branch in both families. (Reflector/norm scales of complex
        // values use the component-wise SIMD reductions instead.)
        const ar = @abs(x.re);
        const ai = @abs(x.im);
        if (std.math.isNan(ar) or std.math.isNan(ai)) return std.math.nan(@TypeOf(ar));
        return @max(ar, ai);
    }
    if (@typeInfo(T) == .float) return @abs(x);
    return FactorOps(T).absVal(x);
}

inline fn factIsNan(comptime R: type, x: R) bool {
    if (@typeInfo(R) != .float) return false;
    return std.math.isNan(x);
}

/// NaN test on a scalar's components (not via absVal: complex absVal uses
/// @max/@min, which drop a NaN operand).
inline fn factIsNanScalar(comptime T: type, x: T) bool {
    if (@typeInfo(T) == .float) return std.math.isNan(x);
    if (comptime @typeInfo(T) == .@"struct" and @hasField(T, "re") and @hasField(T, "im")) {
        const R = @TypeOf(x.re);
        if (@typeInfo(R) == .float) return std.math.isNan(x.re) or std.math.isNan(x.im);
    }
    return false;
}

fn factAnyNan(comptime T: type, x: [*]const T, len: usize) bool {
    var i: usize = 0;
    while (i < len) : (i += 1) if (factIsNanScalar(T, x[i])) return true;
    return false;
}

/// Whether `1/x` would overflow (|x| below the smallest normal), so scaling
/// must divide by `x` instead of multiplying by its reciprocal (LAPACK sfmin).
inline fn factTiny(comptime R: type, ax: R) bool {
    if (@typeInfo(R) != .float) return false;
    return ax < std.math.floatMin(R);
}

/// sum |x[i]/scale|^2, dividing when 1/scale would overflow.
pub fn factScaledSumSq(comptime T: type, x: [*]const T, len: usize, scale: FactorOps(T).RealScalar) FactorOps(T).RealScalar {
    if (T == f32 or T == f64) {
        return factScaledSumSqReal(T, x, len, scale);
    }
    if (T == jabr.ComplexF32 or T == jabr.ComplexF64) {
        const R = FactorOps(T).RealScalar;
        const rp: [*]const R = @ptrCast(x);
        return factScaledSumSqReal(R, rp, 2 * len, scale);
    }
    const ops = FactorOps(T);
    const Rops = FactorOps(ops.RealScalar);
    var ss = Rops.zero();
    var i: usize = 0;
    if (factTiny(ops.RealScalar, scale)) {
        const s = ops.fromReal(scale);
        while (i < len) : (i += 1) ss = Rops.add(ss, factAbs2(T, ops.div(x[i], s)));
    } else {
        const invs = ops.fromReal(Rops.div(Rops.one(), scale));
        while (i < len) : (i += 1) ss = Rops.add(ss, factAbs2(T, ops.mul(x[i], invs)));
    }
    return ss;
}

/// Component-wise SIMD max of |real/imag parts| over contiguous real scalars.
fn factMaxAbsReal(comptime R: type, x: [*]const R, count: usize) R {
    const VW = comptime factVW(R);
    const V = @Vector(VW, R);
    var scale: R = 0;
    var i: usize = 0;
    while (i + VW <= count) : (i += VW) {
        const p: *align(1) const V = @ptrCast(x + i);
        const m = @reduce(.Max, @abs(p.*));
        if (m > scale) scale = m;
    }
    while (i < count) : (i += 1) {
        const a = @abs(x[i]);
        if (a > scale) scale = a;
    }
    return scale;
}

/// sum (x[i] / scale)^2 over contiguous real scalars.
fn factScaledSumSqReal(comptime R: type, x: [*]const R, count: usize, scale: R) R {
    const VW = comptime factVW(R);
    const V = @Vector(VW, R);
    if (factTiny(R, scale)) {
        if (scale == 0) return 0;
        var ss: R = 0;
        var i: usize = 0;
        while (i < count) : (i += 1) {
            const v = x[i] / scale;
            ss += v * v;
        }
        return ss;
    }
    const invs: R = @as(R, 1) / scale;
    const iv: V = @splat(invs);
    var acc: V = @splat(@as(R, 0));
    var i: usize = 0;
    while (i + VW <= count) : (i += VW) {
        const p: *align(1) const V = @ptrCast(x + i);
        const v = p.* * iv;
        acc = @mulAdd(V, v, v, acc);
    }
    var ss: R = @reduce(.Add, acc);
    while (i < count) : (i += 1) {
        const v = x[i] * invs;
        ss += v * v;
    }
    return ss;
}

/// sum |x[i]|^2 over contiguous scalars (complex stored as interleaved parts).
fn factSumAbs2Contig(comptime T: type, x: [*]const T, len: usize) FactorOps(T).RealScalar {
    const R = FactorOps(T).RealScalar;
    if (T == f32 or T == f64) {
        const VW = comptime factVW(R);
        const V = @Vector(VW, R);
        const z: V = @splat(@as(R, 0));
        var acc = z;
        var i: usize = 0;
        while (i + VW <= len) : (i += VW) {
            const p: *align(1) const V = @ptrCast(x + i);
            acc = @mulAdd(V, p.*, p.*, acc);
        }
        var ss: R = @reduce(.Add, acc);
        while (i < len) : (i += 1) ss += x[i] * x[i];
        return ss;
    }
    if (T == jabr.ComplexF32 or T == jabr.ComplexF64) {
        const rp: [*]const R = @ptrCast(x);
        const count = 2 * len;
        const VW = comptime factVW(R);
        const V = @Vector(VW, R);
        const z: V = @splat(@as(R, 0));
        var acc = z;
        var i: usize = 0;
        while (i + VW <= count) : (i += VW) {
            const p: *align(1) const V = @ptrCast(rp + i);
            acc = @mulAdd(V, p.*, p.*, acc);
        }
        var ss: R = @reduce(.Add, acc);
        while (i < count) : (i += 1) ss += rp[i] * rp[i];
        return ss;
    }
    const Rops = FactorOps(R);
    var ss = Rops.zero();
    var i: usize = 0;
    while (i < len) : (i += 1) ss = Rops.add(ss, factAbs2(T, x[i]));
    return ss;
}

fn factMaxAbsContig(comptime T: type, x: [*]const T, len: usize) FactorOps(T).RealScalar {
    const R = FactorOps(T).RealScalar;
    if (T == f32 or T == f64) return factMaxAbsReal(T, x, len);
    if (T == jabr.ComplexF32 or T == jabr.ComplexF64) {
        const rp: [*]const R = @ptrCast(x);
        return factMaxAbsReal(R, rp, 2 * len);
    }
    const Rops = FactorOps(R);
    var scale = Rops.zero();
    var i: usize = 0;
    while (i < len) : (i += 1) {
        const av = factAbsMax(T, x[i]);
        if (Rops.gtReal(av, scale)) scale = av;
    }
    return scale;
}

/// x[0..len] /= d, multiplying by 1/d unless that reciprocal would overflow
/// (LAPACK xGETF2's sfmin guard).
fn factScaleByInv(comptime T: type, x: [*]T, d: T, len: usize) void {
    const ops = FactorOps(T);
    if (factTiny(ops.RealScalar, factAbsMax(T, d))) {
        var i: usize = 0;
        while (i < len) : (i += 1) x[i] = ops.div(x[i], d);
    } else {
        factScale(T, x, ops.div(ops.one(), d), len);
    }
}

pub inline fn factAbs1(comptime T: type, x: T) FactorOps(T).RealScalar {
    if (T == jabr.ComplexF64 or T == jabr.ComplexF32) return @abs(x.re) + @abs(x.im);
    if (@typeInfo(T) == .float) return @abs(x);
    return FactorOps(T).absVal(x);
}

pub inline fn factAbs2(comptime T: type, x: T) FactorOps(T).RealScalar {
    if (T == jabr.ComplexF64 or T == jabr.ComplexF32) return x.re * x.re + x.im * x.im;
    if (@typeInfo(T) == .float) return x * x;
    return FactorOps(T).abs2Real(x);
}

/// z / |z| for a nonzero `z` with `absz = |z|`. A complex `z` below floatMin
/// is first scaled by an exact power of two: its magnitude then carries only
/// the few bits of a subnormal, so dividing by it gives a phase that is off
/// unit modulus by up to ~5% (a real `z` needs no care: z/|z| is exactly
/// +-1).
pub fn factUnitPhase(comptime T: type, z: T, absz: FactorOps(T).RealScalar) T {
    const ops = FactorOps(T);
    const R = ops.RealScalar;
    if (comptime @typeInfo(R) == .float and R != T) {
        if (absz < std.math.floatMin(R)) {
            const up = std.math.ldexp(@as(R, 1), std.math.floatFractionalBits(R) + 2);
            const zs = ops.mul(z, ops.fromReal(up));
            return ops.div(zs, ops.fromReal(ops.absVal(zs)));
        }
    }
    return ops.div(z, ops.fromReal(absz));
}

inline fn factVW(comptime R: type) usize {
    return if (R == f32 or R == f64)
        blas3_config.arch.lanesOf(R)
    else
        1;
}

fn pairSwapMask(comptime N: usize) @Vector(N, i32) {
    return comptime blk: {
        var m: [N]i32 = undefined;
        var i: usize = 0;
        while (i < N) : (i += 2) {
            m[i] = @intCast(i + 1);
            m[i + 1] = @intCast(i);
        }
        break :blk @bitCast(m);
    };
}

fn altSigns(comptime T: type, comptime N: usize) @Vector(N, T) {
    return comptime blk: {
        var m: [N]T = undefined;
        var i: usize = 0;
        while (i < N) : (i += 1) m[i] = if (i % 2 == 0) @as(T, 1) else @as(T, -1);
        break :blk @bitCast(m);
    };
}

pub const IndexBase = enum { zero, one };

pub inline fn encodeIndex(comptime base: IndexBase, i: usize) usize {
    return if (base == .one) i + 1 else i;
}

pub inline fn decodeIndex(comptime base: IndexBase, i: usize) usize {
    return if (base == .one) i - 1 else i;
}

inline fn offsetOf(ld: usize, i: usize, j: usize, layout: jabr.Layout) usize {
    return if (layout == .col_major) i + j * ld else i * ld + j;
}

inline fn getRef(comptime T: type, a: jabr.Blas3(T).MatRef, i: usize, j: usize) T {
    return a.ptr[offsetOf(a.ld, i, j, a.layout)];
}

fn colMajorSpan(rows: usize, cols: usize, ld: usize) usize {
    if (rows == 0 or cols == 0) return 0;
    return (cols - 1) * ld + rows;
}

fn checkThreads(comptime T: type, ws: *jabr.Blas3(T).Workspace, threads: usize) jabr.Error!void {
    if (threads == 0 or threads > ws.max_threads) return error.InvalidThreadCount;
}

fn symRead(comptime T: type, a: jabr.Blas3(T).MatRef, i: usize, j: usize, upper: bool, herm: bool) T {
    const ops = FactorOps(T);
    const selected = if (upper) i <= j else i >= j;
    var v: T = undefined;
    if (selected) {
        v = getRef(T, a, i, j);
    } else {
        v = getRef(T, a, j, i);
        if (herm) v = ops.conj(v);
    }
    if (i == j and herm) v = ops.realScalar(v);
    return v;
}

/// The input's leading dimension must cover its inner extent (as the BLAS-3
/// entry points' `checkLd` requires); otherwise columns/rows overlap.
fn checkInputLd(comptime T: type, a: jabr.Blas3(T).MatRef) jabr.Error!void {
    if (a.rows == 0 or a.cols == 0) return;
    const inner = if (a.layout == .col_major) a.rows else a.cols;
    if (a.ld < inner) return error.DimensionMismatch;
}

fn checkColMajorSquare(comptime T: type, m: jabr.Blas3(T).MatMut, n: usize) jabr.Error!void {
    if (m.rows != n or m.cols != n) return error.DimensionMismatch;
    if (m.layout != .col_major or m.ld < n) return error.InvalidArgument;
}

inline fn factCAxpy64(y: [*]jabr.ComplexF64, x: [*]const jabr.ComplexF64, a: jabr.ComplexF64, n: usize) void {
    const VW = comptime factVW(f64);
    const C = VW / 2;
    const V = @Vector(VW, f64);
    const ar = a.re;
    const ai = a.im;
    const av: V = @splat(ar);
    const signs = altSigns(f64, VW);
    const cv: V = @as(V, @splat(-ai)) * signs;
    const mask = comptime pairSwapMask(VW);
    const yp: [*]f64 = @ptrCast(y);
    const xp: [*]const f64 = @ptrCast(x);
    var i: usize = 0;
    while (i + C <= n) : (i += C) {
        const off = 2 * i;
        const xv: V = @as(*align(1) const V, @ptrCast(xp + off)).*;
        const sw: V = @shuffle(f64, xv, xv, mask);
        const ax: V = @mulAdd(V, av, xv, sw * cv);
        const yv: V = @as(*align(1) const V, @ptrCast(yp + off)).*;
        @as(*align(1) V, @ptrCast(yp + off)).* = yv + ax;
    }
    while (i < n) : (i += 1) {
        const xr = xp[2 * i];
        const xi = xp[2 * i + 1];
        yp[2 * i] += ar * xr - ai * xi;
        yp[2 * i + 1] += ar * xi + ai * xr;
    }
}

inline fn factCAxpy32(y: [*]jabr.ComplexF32, x: [*]const jabr.ComplexF32, a: jabr.ComplexF32, n: usize) void {
    const VW = comptime factVW(f32);
    const C = VW / 2;
    const V = @Vector(VW, f32);
    const ar = a.re;
    const ai = a.im;
    const av: V = @splat(ar);
    const signs = altSigns(f32, VW);
    const cv: V = @as(V, @splat(-ai)) * signs;
    const mask = comptime pairSwapMask(VW);
    const yp: [*]f32 = @ptrCast(y);
    const xp: [*]const f32 = @ptrCast(x);
    var i: usize = 0;
    while (i + C <= n) : (i += C) {
        const off = 2 * i;
        const xv: V = @as(*align(1) const V, @ptrCast(xp + off)).*;
        const sw: V = @shuffle(f32, xv, xv, mask);
        const ax: V = @mulAdd(V, av, xv, sw * cv);
        const yv: V = @as(*align(1) const V, @ptrCast(yp + off)).*;
        @as(*align(1) V, @ptrCast(yp + off)).* = yv + ax;
    }
    while (i < n) : (i += 1) {
        const xr = xp[2 * i];
        const xi = xp[2 * i + 1];
        yp[2 * i] += ar * xr - ai * xi;
        yp[2 * i + 1] += ar * xi + ai * xr;
    }
}

inline fn factCScale64(y: [*]jabr.ComplexF64, a: jabr.ComplexF64, n: usize) void {
    const VW = comptime factVW(f64);
    const C = VW / 2;
    const V = @Vector(VW, f64);
    const av: V = @splat(a.re);
    const signs = altSigns(f64, VW);
    const cv: V = @as(V, @splat(-a.im)) * signs;
    const mask = comptime pairSwapMask(VW);
    const yp: [*]f64 = @ptrCast(y);
    var i: usize = 0;
    while (i + C <= n) : (i += C) {
        const off = 2 * i;
        const xv: V = @as(*align(1) const V, @ptrCast(yp + off)).*;
        const sw: V = @shuffle(f64, xv, xv, mask);
        @as(*align(1) V, @ptrCast(yp + off)).* = @mulAdd(V, av, xv, sw * cv);
    }
    while (i < n) : (i += 1) {
        const xr = yp[2 * i];
        const xi = yp[2 * i + 1];
        yp[2 * i] = a.re * xr - a.im * xi;
        yp[2 * i + 1] = a.re * xi + a.im * xr;
    }
}

inline fn factCScale32(y: [*]jabr.ComplexF32, a: jabr.ComplexF32, n: usize) void {
    const VW = comptime factVW(f32);
    const C = VW / 2;
    const V = @Vector(VW, f32);
    const av: V = @splat(a.re);
    const signs = altSigns(f32, VW);
    const cv: V = @as(V, @splat(-a.im)) * signs;
    const mask = comptime pairSwapMask(VW);
    const yp: [*]f32 = @ptrCast(y);
    var i: usize = 0;
    while (i + C <= n) : (i += C) {
        const off = 2 * i;
        const xv: V = @as(*align(1) const V, @ptrCast(yp + off)).*;
        const sw: V = @shuffle(f32, xv, xv, mask);
        @as(*align(1) V, @ptrCast(yp + off)).* = @mulAdd(V, av, xv, sw * cv);
    }
    while (i < n) : (i += 1) {
        const xr = yp[2 * i];
        const xi = yp[2 * i + 1];
        yp[2 * i] = a.re * xr - a.im * xi;
        yp[2 * i + 1] = a.re * xi + a.im * xr;
    }
}

pub inline fn factScale(comptime T: type, x: [*]T, alpha: T, n: usize) void {
    if (T == f32 or T == f64) {
        const vw: usize = comptime factVW(T);
        const V = @Vector(vw, T);
        const av: V = @splat(alpha);
        var i: usize = 0;
        while (i + vw <= n) : (i += vw) {
            const p: *align(1) V = @ptrCast(x + i);
            p.* = p.* * av;
        }
        while (i < n) : (i += 1) x[i] *= alpha;
    } else if (T == jabr.ComplexF64) {
        factCScale64(x, alpha, n);
    } else if (T == jabr.ComplexF32) {
        factCScale32(x, alpha, n);
    } else {
        const ops = FactorOps(T);
        var i: usize = 0;
        while (i < n) : (i += 1) x[i] = ops.mul(alpha, x[i]);
    }
}

pub inline fn factAxpy(comptime T: type, y: [*]T, x: [*]const T, alpha: T, n: usize) void {
    if (T == f32 or T == f64) {
        const vw: usize = comptime factVW(T);
        const V = @Vector(vw, T);
        const av: V = @splat(alpha);
        var i: usize = 0;
        while (i + vw <= n) : (i += vw) {
            const yp: *align(1) V = @ptrCast(y + i);
            const xp: *align(1) const V = @ptrCast(x + i);
            yp.* = @mulAdd(V, av, xp.*, yp.*);
        }
        while (i < n) : (i += 1) y[i] = @mulAdd(T, alpha, x[i], y[i]);
    } else if (T == jabr.ComplexF64) {
        factCAxpy64(y, x, alpha, n);
    } else if (T == jabr.ComplexF32) {
        factCAxpy32(y, x, alpha, n);
    } else {
        const ops = FactorOps(T);
        var i: usize = 0;
        while (i < n) : (i += 1) y[i] = ops.mulAdd(alpha, x[i], y[i]);
    }
}

inline fn factAxpy4(
    comptime T: type,
    y0: [*]T,
    y1: [*]T,
    y2: [*]T,
    y3: [*]T,
    x: [*]const T,
    a0: T,
    a1: T,
    a2: T,
    a3: T,
    n: usize,
) void {
    if (T == f32 or T == f64) {
        const vw: usize = comptime factVW(T);
        const V = @Vector(vw, T);
        const a0v: V = @splat(a0);
        const a1v: V = @splat(a1);
        const a2v: V = @splat(a2);
        const a3v: V = @splat(a3);
        var i: usize = 0;
        while (i + vw <= n) : (i += vw) {
            const xp: *align(1) const V = @ptrCast(x + i);
            const p0: *align(1) V = @ptrCast(y0 + i);
            const p1: *align(1) V = @ptrCast(y1 + i);
            const p2: *align(1) V = @ptrCast(y2 + i);
            const p3: *align(1) V = @ptrCast(y3 + i);
            const xv = xp.*;
            p0.* = @mulAdd(V, a0v, xv, p0.*);
            p1.* = @mulAdd(V, a1v, xv, p1.*);
            p2.* = @mulAdd(V, a2v, xv, p2.*);
            p3.* = @mulAdd(V, a3v, xv, p3.*);
        }
        while (i < n) : (i += 1) {
            y0[i] = @mulAdd(T, a0, x[i], y0[i]);
            y1[i] = @mulAdd(T, a1, x[i], y1[i]);
            y2[i] = @mulAdd(T, a2, x[i], y2[i]);
            y3[i] = @mulAdd(T, a3, x[i], y3[i]);
        }
    } else if (T == jabr.ComplexF64) {
        factCAxpyPair(jabr.ComplexF64, f64, y0, y1, x, a0, a1, n);
        factCAxpyPair(jabr.ComplexF64, f64, y2, y3, x, a2, a3, n);
    } else if (T == jabr.ComplexF32) {
        factCAxpyPair(jabr.ComplexF32, f32, y0, y1, x, a0, a1, n);
        factCAxpyPair(jabr.ComplexF32, f32, y2, y3, x, a2, a3, n);
    } else {
        const ops = FactorOps(T);
        var i: usize = 0;
        while (i < n) : (i += 1) {
            y0[i] = ops.mulAdd(a0, x[i], y0[i]);
            y1[i] = ops.mulAdd(a1, x[i], y1[i]);
            y2[i] = ops.mulAdd(a2, x[i], y2[i]);
            y3[i] = ops.mulAdd(a3, x[i], y3[i]);
        }
    }
}

fn factSwapRowsPanel(comptime T: type, a: [*]T, ld: usize, r1: usize, r2: usize, c0: usize, c1: usize) void {
    if (r1 == r2) return;
    var c = c0;
    if (T == f32 or T == f64 or T == jabr.ComplexF32 or T == jabr.ComplexF64) {
        while (c + 7 < c1) : (c += 8) {
            inline for (0..8) |u| {
                const idx1 = r1 + (c + u) * ld;
                const idx2 = r2 + (c + u) * ld;
                const tmp = a[idx1];
                a[idx1] = a[idx2];
                a[idx2] = tmp;
            }
        }
        while (c + 3 < c1) : (c += 4) {
            inline for (0..4) |u| {
                const idx1 = r1 + (c + u) * ld;
                const idx2 = r2 + (c + u) * ld;
                const tmp = a[idx1];
                a[idx1] = a[idx2];
                a[idx2] = tmp;
            }
        }
    }
    while (c < c1) : (c += 1) {
        const p1 = a[r1 + c * ld];
        a[r1 + c * ld] = a[r2 + c * ld];
        a[r2 + c * ld] = p1;
    }
}

fn bkAlpha(comptime Real: type) Real {
    if (@typeInfo(Real) == .float) return @floatCast((1.0 + @sqrt(17.0)) / 8.0);
    const F = FactorOps(Real);
    var seventeen = F.one();
    var i: usize = 0;
    while (i < 16) : (i += 1) seventeen = F.add(seventeen, F.one());
    const sq = F.sqrtVal(seventeen);
    var eight = F.zero();
    var j: usize = 0;
    while (j < 8) : (j += 1) eight = F.add(eight, F.one());
    return F.div(F.add(F.one(), sq), eight);
}

// ---------------------------------------------------------------------------
// Cholesky
// ---------------------------------------------------------------------------

fn cholLeaf(
    comptime T: type,
    p: [*]T,
    ld: usize,
    w: usize,
    herm: bool,
    check: bool,
    info: *usize,
    offset: usize,
) jabr.Error!void {
    const ops = FactorOps(T);
    const Rops = FactorOps(ops.RealScalar);
    var j: usize = 0;
    while (j < w) : (j += 1) {
        const colj = p + j * ld;
        var d = ops.realVal(colj[j]);
        if (Rops.leReal(d, Rops.zero())) {
            if (info.* == 0) info.* = offset + j + 1;
            if (check) return error.NotPositiveDefinite;
            d = Rops.neg(d);
        }
        const ljj = Rops.sqrtVal(d);
        colj[j] = ops.fromReal(ljj);
        if (j + 1 < w) {
            factScale(T, colj + j + 1, ops.div(ops.one(), ops.fromReal(ljj)), w - j - 1);
            var k: usize = j + 1;
            while (k < w) : (k += 1) {
                const lkj = colj[k];
                if (ops.isZero(lkj)) continue;
                const beta = if (herm) ops.conj(lkj) else lkj;
                const colk = p + k * ld;
                factAxpy(T, colk + k, colj + k, ops.neg(beta), w - k);
            }
        }
    }
}

/// Largest diagonal block `cholLeafSimd` factors.
const chol_simd_leaf_max: usize = 64;

/// Register-blocked left-looking (Crout) Cholesky of a small diagonal block
/// (w <= 64), on a packed copy: column j is formed as
/// A(j:w, j) - L(j:w, 0:j) L(j, 0:j)^H with the column segment held in SIMD
/// accumulators over the whole k loop (one load and one FMA per term), then
/// scaled by 1/L(j,j). Complex blocks are packed as split real/imaginary
/// planes so the complex products need no shuffles. Same scheme as faer's
/// `simd_cholesky` base case (faer-rs, MIT licence,
/// src/linalg/cholesky/ldlt/factor.rs).
fn cholLeafSimd(
    comptime T: type,
    p: [*]T,
    ld: usize,
    w: usize,
    check: bool,
    info: *usize,
    offset: usize,
) jabr.Error!void {
    const ops = FactorOps(T);
    const R = ops.RealScalar;
    const cplx = comptime R != T;
    const VL: usize = comptime factVW(R);
    const V = @Vector(VL, R);
    const CH: usize = 4; // accumulator vectors per row chunk
    std.debug.assert(w <= chol_simd_leaf_max);
    const maxld = comptime ((chol_simd_leaf_max + VL - 1) / VL) * VL;
    var rebuf: [maxld * chol_simd_leaf_max]R align(64) = undefined;
    var imbuf: [if (cplx) maxld * chol_simd_leaf_max else 0]R align(64) = undefined;
    const ldb = ((w + VL - 1) / VL) * VL;
    const nvec = ldb / VL;
    // Pack the lower triangle (row tails padded with zeros).
    var j: usize = 0;
    while (j < w) : (j += 1) {
        const src = p + j * ld;
        const vs = (j / VL) * VL;
        var i = vs;
        while (i < j) : (i += 1) {
            rebuf[i + j * ldb] = 0;
            if (cplx) imbuf[i + j * ldb] = 0;
        }
        while (i < w) : (i += 1) {
            if (cplx) {
                rebuf[i + j * ldb] = src[i].re;
                imbuf[i + j * ldb] = src[i].im;
            } else rebuf[i + j * ldb] = src[i];
        }
        while (i < ldb) : (i += 1) {
            rebuf[i + j * ldb] = 0;
            if (cplx) imbuf[i + j * ldb] = 0;
        }
    }
    const Rops = FactorOps(R);
    var failed = false;
    j = 0;
    while (j < w) : (j += 1) {
        const v0 = j / VL;
        var c0 = v0;
        while (c0 < nvec) : (c0 += CH) {
            const nc = @min(CH, nvec - c0);
            var accr: [CH]V = undefined;
            var acci: [CH]V = undefined;
            inline for (0..CH) |q| {
                if (q < nc) {
                    accr[q] = rebuf[(c0 + q) * VL + j * ldb ..][0..VL].*;
                    if (cplx) acci[q] = imbuf[(c0 + q) * VL + j * ldb ..][0..VL].*;
                }
            }
            var k: usize = 0;
            if (nc == CH) {
                while (k < j) : (k += 1) {
                    const cr: V = @splat(-rebuf[j + k * ldb]);
                    if (cplx) {
                        // acc -= a * conj(c): re -= ar*cr + ai*ci, im -= ai*cr - ar*ci
                        const ci: V = @splat(imbuf[j + k * ldb]);
                        const nci = -ci;
                        inline for (0..CH) |q| {
                            const ar: V = rebuf[(c0 + q) * VL + k * ldb ..][0..VL].*;
                            const ai: V = imbuf[(c0 + q) * VL + k * ldb ..][0..VL].*;
                            accr[q] = @mulAdd(V, ar, cr, accr[q]);
                            accr[q] = @mulAdd(V, ai, nci, accr[q]);
                            acci[q] = @mulAdd(V, ai, cr, acci[q]);
                            acci[q] = @mulAdd(V, ar, ci, acci[q]);
                        }
                    } else {
                        inline for (0..CH) |q| {
                            const ar: V = rebuf[(c0 + q) * VL + k * ldb ..][0..VL].*;
                            accr[q] = @mulAdd(V, ar, cr, accr[q]);
                        }
                    }
                }
            } else {
                while (k < j) : (k += 1) {
                    const cr: V = @splat(-rebuf[j + k * ldb]);
                    const ci: V = if (cplx) @splat(imbuf[j + k * ldb]) else undefined;
                    inline for (0..CH) |q| {
                        if (q < nc) {
                            const ar: V = rebuf[(c0 + q) * VL + k * ldb ..][0..VL].*;
                            accr[q] = @mulAdd(V, ar, cr, accr[q]);
                            if (cplx) {
                                const ai: V = imbuf[(c0 + q) * VL + k * ldb ..][0..VL].*;
                                accr[q] = @mulAdd(V, ai, -ci, accr[q]);
                                acci[q] = @mulAdd(V, ai, cr, acci[q]);
                                acci[q] = @mulAdd(V, ar, ci, acci[q]);
                            }
                        }
                    }
                }
            }
            inline for (0..CH) |q| {
                if (q < nc) {
                    rebuf[(c0 + q) * VL + j * ldb ..][0..VL].* = accr[q];
                    if (cplx) imbuf[(c0 + q) * VL + j * ldb ..][0..VL].* = acci[q];
                }
            }
        }
        // Pivot (as cholLeaf).
        var d = rebuf[j + j * ldb];
        if (Rops.leReal(d, Rops.zero())) {
            if (info.* == 0) info.* = offset + j + 1;
            if (check) {
                failed = true;
                break;
            }
            d = Rops.neg(d);
        }
        const ljj = Rops.sqrtVal(d);
        const inv: V = @splat(Rops.div(Rops.one(), ljj));
        var c = v0;
        while (c < nvec) : (c += 1) {
            const pr = rebuf[c * VL + j * ldb ..][0..VL];
            pr.* = pr.* * inv;
            if (cplx) {
                const pi = imbuf[c * VL + j * ldb ..][0..VL];
                pi.* = pi.* * inv;
            }
        }
        rebuf[j + j * ldb] = ljj;
        if (cplx) imbuf[j + j * ldb] = 0;
    }
    // Unpack the lower triangle (also after a failed pivot, so the block
    // holds the partial factor like the scalar leaf leaves it).
    j = 0;
    while (j < w) : (j += 1) {
        const dst = p + j * ld;
        var i = j;
        while (i < w) : (i += 1) {
            if (cplx) {
                dst[i] = .{ .re = rebuf[i + j * ldb], .im = imbuf[i + j * ldb] };
            } else dst[i] = rebuf[i + j * ldb];
        }
    }
    if (failed) return error.NotPositiveDefinite;
}

/// Below this many multiply-adds, recursive Cholesky TRSM/SYRK updates run
/// serially.
const chol_serial_work: usize = 1 << 19;

fn cholRec(
    comptime T: type,
    ws: *jabr.Blas3(T).Workspace,
    a: [*]T,
    ld: usize,
    lo: usize,
    hi: usize,
    herm: bool,
    check: bool,
    info: *usize,
    threads: usize,
) jabr.Error!void {
    const B = jabr.Blas3(T);
    const ops = FactorOps(T);
    const len = hi - lo;
    // f32/f64/complex blocks of up to 64 take the register-blocked SIMD
    // leaf; other scalar types the scalar right-looking one.
    const simd_leaf = comptime (T == f32 or T == f64 or T == jabr.ComplexF32 or T == jabr.ComplexF64);
    if (simd_leaf and len <= chol_simd_leaf_max) {
        return cholLeafSimd(T, a + lo + lo * ld, ld, len, check, info, lo);
    }
    if (!simd_leaf and len <= 32) {
        return cholLeaf(T, a + lo + lo * ld, ld, len, herm, check, info, lo);
    }
    const mid = lo + len / 2;
    try cholRec(T, ws, a, ld, lo, mid, herm, check, info, threads);
    const w = mid - lo;
    const rem = hi - mid;
    if (rem > 0) {
        const l11 = B.MatRef{ .ptr = a + lo + lo * ld, .rows = w, .cols = w, .ld = ld, .layout = .col_major };
        const a21 = B.MatMut{ .ptr = a + mid + lo * ld, .rows = rem, .cols = w, .ld = ld, .layout = .col_major };
        // Small off-diagonal updates near the leaves cost less than a worker
        // wake-up; run them serially (public TRSM/SYRK keep their own cutoffs).
        const upd_threads: usize = if (@as(u128, rem) * w * w / 2 < chol_serial_work) 1 else threads;
        try B.triStrided(ws, l11, false, true, herm, false, a21, ops.one(), false, false, upd_threads);
        const a22 = B.MatMut{ .ptr = a + mid + mid * ld, .rows = rem, .cols = rem, .ld = ld, .layout = .col_major };
        try B.rankkStrided(ws, a22, false, herm, a21.asRef(), false, false, null, false, false, ops.neg(ops.one()), ops.one(), upd_threads);
        try cholRec(T, ws, a, ld, mid, hi, herm, check, info, threads);
    }
}

// ---------------------------------------------------------------------------
// Tiled task-parallel Cholesky (lower, column-major)
// ---------------------------------------------------------------------------
//
// The matrix is split into nb x nb tiles and factored as a task graph of
// serial tile kernels (POTRF of a diagonal tile, TRSM of a tile below it,
// SYRK/HERK and GEMM updates of the trailing tiles), following
//
//   A. Buttari, J. Langou, J. Kurzak, J. Dongarra, "A class of parallel tiled
//   linear algebra algorithms for multicore architectures", Parallel
//   Computing 35(1), 2009 (the tile algorithm of PLASMA, BSD licence), and
//   J. Kurzak, J. Dongarra, "Implementing linear algebra routines on
//   multi-core processors with pipelining and a look ahead", PARA 2006,
//   LNCS 4699 (static schedule with a look ahead),
//
// with the task list of the Julia backend's `_f_cholesky_tiled!`. Tasks
// are listed in a topological order that puts the factorization of the next
// block column (its POTRF and TRSMs) right after the updates it depends on,
// ahead of the rest of the current trailing update (look ahead of depth
// one). The list doubles as a priority order: workers claim the first ready
// task near the head of the list (see `TcholJob.runFn`), so a worker never
// idles behind a blocked task while later work is ready, and the schedule
// cannot deadlock whichever workers (or just the caller) run the pool's
// shares. Every tile receives its updates in step
// order, each from one serial kernel, so the factor does not depend on which
// worker ran a task. Each share runs its kernels on its own slot of the
// workspace's packing buffers (`Workspace.slotView`).
//
// Tile state `st[i * nt + j]` (i >= j) counts the step-k updates applied to
// tile (i, j) (k = 0 .. j-1); it becomes j + 1 once the tile is final (POTRF
// for i == j, TRSM below the diagonal).

const TcholKind = enum(u2) { potrf, trsm, syrk, gemm };

const TcholTask = packed struct(u64) {
    kind: TcholKind,
    i: u20,
    j: u21,
    k: u21,
};

/// Tile size of the tiled path for an n x n factorization on `threads`
/// threads, or 0 to run the recursive algorithm instead. The serial
/// POTRF -> TRSM -> SYRK chain of consecutive block columns bounds the
/// schedule, so smaller matrices take smaller tiles (more steps in flight);
/// larger tiles run the tile kernels closer to the GEMM rate. Below the
/// ranges the recursive algorithm's few threaded updates win; from n = 1536
/// its top-level TRSM/SYRK already run near the threaded GEMM rate. Tuned on
/// 4 threads (AVX-512 laptop, f32/f64/c32/c64); complex tiles do four times
/// the work per entry, so they switch earlier. The choice depends on
/// `threads` only through `threads >= 2`, so every threaded call returns the
/// same bits whatever the thread count.
fn tcholNb(comptime T: type, n: usize, threads: usize) usize {
    if (comptime !(T == f32 or T == f64 or T == jabr.ComplexF32 or T == jabr.ComplexF64)) return 0;
    if (threads < 2 or n >= 1536) return 0;
    const cplx = comptime FactorOps(T).RealScalar != T;
    if (cplx) return if (n < 160) 0 else if (n < 256) 32 else if (n < 448) 64 else 96;
    return if (n < 192) 0 else if (n < 288) 32 else if (n < 896) 64 else 128;
}

fn TcholJob(comptime T: type) type {
    return struct {
        const Self = @This();
        const B = jabr.Blas3(T);
        ws: *B.Workspace,
        nslots: usize,
        a: [*]T,
        ld: usize,
        n: usize,
        nb: usize,
        nt: usize,
        herm: bool,
        check: bool,
        info: *usize,
        tasks: []const TcholTask,
        claimed: []std.atomic.Value(u8),
        st: []std.atomic.Value(u32),
        /// No task before `lo` is unclaimed.
        lo: std.atomic.Value(usize) = .init(0),
        abort: std.atomic.Value(bool) = .init(false),
        failed: std.atomic.Value(bool) = .init(false),

        /// Tasks past the first unclaimed one a worker looks at for a ready
        /// task (the list is in priority order).
        const window: usize = 64;

        fn at(self: *const Self, i: usize, j: usize, v: usize) bool {
            return self.st[i * self.nt + j].load(.acquire) == v;
        }

        fn ready(self: *const Self, t: TcholTask) bool {
            const i: usize = t.i;
            const j: usize = t.j;
            const k: usize = t.k;
            return switch (t.kind) {
                .potrf => self.at(k, k, k),
                .trsm => self.at(i, k, k) and self.at(k, k, k + 1),
                .syrk => self.at(j, j, k) and self.at(j, k, k + 1),
                .gemm => self.at(i, j, k) and self.at(i, k, k + 1) and self.at(j, k, k + 1),
            };
        }

        fn tile(self: *const Self, i: usize, j: usize) B.MatMut {
            const r0 = i * self.nb;
            const c0 = j * self.nb;
            return .{ .ptr = self.a + r0 + c0 * self.ld, .rows = @min(self.nb, self.n - r0), .cols = @min(self.nb, self.n - c0), .ld = self.ld, .layout = .col_major };
        }

        /// Runs one ready task.
        fn runTask(self: *Self, ws: *B.Workspace, t: TcholTask) jabr.Error!void {
            const ops = FactorOps(T);
            const i: usize = t.i;
            const j: usize = t.j;
            const k: usize = t.k;
            switch (t.kind) {
                .potrf => {
                    const lo = k * self.nb;
                    try cholRec(T, ws, self.a, self.ld, lo, @min(self.n, lo + self.nb), self.herm, self.check, self.info, 1);
                },
                .trsm => try B.triStrided(ws, self.tile(k, k).asRef(), false, true, self.herm, false, self.tile(i, k), ops.one(), false, false, 1),
                .syrk => try B.rankkStrided(ws, self.tile(j, j), false, self.herm, self.tile(j, k).asRef(), false, false, null, false, false, ops.neg(ops.one()), ops.one(), 1),
                .gemm => try B.gemmStrided(ws, self.tile(i, j), self.tile(i, k).asRef(), false, false, self.tile(j, k).asRef(), true, self.herm, ops.neg(ops.one()), ops.one(), 1),
            }
            self.st[i * self.nt + j].store(@intCast(k + 1), .release);
        }

        /// Each share repeatedly claims the first ready unclaimed task within
        /// `window` of the first unclaimed one and runs it, until every task
        /// is claimed. It only ever spins while no task in the window is
        /// ready, i.e. on tasks already claimed (hence running) elsewhere, so
        /// the schedule cannot deadlock however many shares run
        /// concurrently.
        fn runFn(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            _ = nworkers;
            const self: *Self = @ptrCast(@alignCast(@constCast(ctx)));
            var view = self.ws.slotView(worker, self.nslots);
            const len = self.tasks.len;
            while (!self.abort.load(.acquire)) {
                var q = self.lo.load(.monotonic);
                while (q < len and self.claimed[q].load(.monotonic) != 0) q += 1;
                if (q >= len) return;
                _ = self.lo.fetchMax(q, .monotonic);
                const end = @min(len, q + window);
                var x = q;
                const got: ?usize = while (x < end) : (x += 1) {
                    if (self.claimed[x].load(.monotonic) != 0 or !self.ready(self.tasks[x])) continue;
                    if (self.claimed[x].cmpxchgStrong(0, 1, .acquire, .monotonic) == null) break x;
                } else null;
                if (got) |g| {
                    self.runTask(&view, self.tasks[g]) catch {
                        self.failed.store(true, .release);
                        self.abort.store(true, .release);
                        return;
                    };
                } else std.atomic.spinLoopHint();
            }
        }
    };
}

/// Tiled Cholesky (tile size `nb`) of the n x n lower triangle at `a` on
/// `threads` workers; false when the workspace cannot host the tile slots (the caller then runs
/// the recursive algorithm).
fn cholTiled(comptime T: type, ws: *jabr.Blas3(T).Workspace, a: [*]T, ld: usize, n: usize, nb: usize, herm: bool, check: bool, info: *usize, threads: usize) jabr.Error!bool {
    const nt = (n + nb - 1) / nb;
    const nslots = ws.ensureWorkers(threads);
    if (nslots < 2 or !ws.slotFits(nslots, nb)) return false;
    const al = ws.allocator;
    const ntasks = nt * (nt + 1) * (nt + 2) / 6 + nt * (nt - 1) / 2 + nt;
    const tasks = try al.alloc(TcholTask, ntasks);
    defer al.free(tasks);
    var len: usize = 0;
    const Emit = struct {
        fn col(buf: []TcholTask, l: *usize, kk: usize, ntt: usize) void {
            buf[l.*] = .{ .kind = .potrf, .i = @intCast(kk), .j = @intCast(kk), .k = @intCast(kk) };
            l.* += 1;
            for (kk + 1..ntt) |ii| {
                buf[l.*] = .{ .kind = .trsm, .i = @intCast(ii), .j = @intCast(kk), .k = @intCast(kk) };
                l.* += 1;
            }
        }
        fn upd(buf: []TcholTask, l: *usize, kk: usize, jj: usize, ntt: usize) void {
            buf[l.*] = .{ .kind = .syrk, .i = @intCast(jj), .j = @intCast(jj), .k = @intCast(kk) };
            l.* += 1;
            for (jj + 1..ntt) |ii| {
                buf[l.*] = .{ .kind = .gemm, .i = @intCast(ii), .j = @intCast(jj), .k = @intCast(kk) };
                l.* += 1;
            }
        }
    };
    Emit.col(tasks, &len, 0, nt);
    for (0..nt -| 1) |k| {
        Emit.upd(tasks, &len, k, k + 1, nt);
        Emit.col(tasks, &len, k + 1, nt);
        for (k + 2..nt) |j| Emit.upd(tasks, &len, k, j, nt);
    }
    std.debug.assert(len <= ntasks);
    const st = try al.alloc(std.atomic.Value(u32), nt * nt);
    defer al.free(st);
    for (st) |*v| v.* = .init(0);
    const claimed = try al.alloc(std.atomic.Value(u8), len);
    defer al.free(claimed);
    for (claimed) |*v| v.* = .init(0);
    var job = TcholJob(T){
        .ws = ws,
        .nslots = nslots,
        .a = a,
        .ld = ld,
        .n = n,
        .nb = nb,
        .nt = nt,
        .herm = herm,
        .check = check,
        .info = info,
        .tasks = tasks[0..len],
        .claimed = claimed,
        .st = st,
    };
    ws.pool.run(.{ .ctx = @ptrCast(&job), .runFn = TcholJob(T).runFn }, nslots);
    if (job.failed.load(.acquire)) return error.NotPositiveDefinite;
    return true;
}

pub fn choleskyFactor(
    comptime T: type,
    ws: *jabr.Blas3(T).Workspace,
    a: jabr.Blas3(T).MatRef,
    l_out: jabr.Blas3(T).MatMut,
    upper: bool,
    herm: bool,
    check: bool,
    threads: usize,
    info: *usize,
) jabr.Error!void {
    info.* = 0;
    try checkThreads(T, ws, threads);
    try checkInputLd(T, a);
    // Cholesky needs a Hermitian matrix; a complex symmetric one has no
    // real positive pivots to take square roots of.
    if (comptime FactorOps(T).RealScalar != T) {
        if (!herm) return error.InvalidArgument;
    }
    if (a.rows != a.cols) return error.DimensionMismatch;
    const n = a.rows;
    try checkColMajorSquare(T, l_out, n);
    const ld = l_out.ld;
    const lp = l_out.ptr;
    try readSymInput(T, ws, threads, a, lp, ld, n, upper, herm, true);
    if (n == 0) return;
    const nb = tcholNb(T, n, threads);
    const tiled = nb > 0 and try cholTiled(T, ws, lp, ld, n, nb, herm, check, info, threads);
    if (!tiled) try cholRec(T, ws, lp, ld, 0, n, herm, check, info, threads);
    // An infinite diagonal entry passes the `d > 0` pivot test and would give
    // a "successful" factor with an infinite L[k,k] and zero multipliers
    // below it: report the first one as a failed pivot (as the Julia family).
    if (info.* == 0 and comptime @typeInfo(FactorOps(T).RealScalar) == .float) {
        var k: usize = 0;
        while (k < n) : (k += 1) {
            if (!std.math.isFinite(FactorOps(T).realVal(lp[k + k * ld]))) {
                info.* = k + 1;
                if (check) return error.NotPositiveDefinite;
                return;
            }
        }
    }
}

/// Cholesky of an output buffer whose lower triangle is already the prepared
/// Hermitian input (diagonal real for complex, strict upper ignored): skips
/// the input copy/mirror pass and zeroing of the upper triangle.
pub fn choleskyFactorPrepared(
    comptime T: type,
    ws: *jabr.Blas3(T).Workspace,
    l_out: jabr.Blas3(T).MatMut,
    herm: bool,
    check: bool,
    threads: usize,
    info: *usize,
) jabr.Error!void {
    info.* = 0;
    try checkThreads(T, ws, threads);
    if (comptime FactorOps(T).RealScalar != T) {
        if (!herm) return error.InvalidArgument;
    }
    const n = l_out.rows;
    try checkColMajorSquare(T, l_out, n);
    const ld = l_out.ld;
    const lp = l_out.ptr;
    if (n == 0) return;
    const nb = tcholNb(T, n, threads);
    const tiled = nb > 0 and try cholTiled(T, ws, lp, ld, n, nb, herm, check, info, threads);
    if (!tiled) try cholRec(T, ws, lp, ld, 0, n, herm, check, info, threads);
    if (info.* == 0 and comptime @typeInfo(FactorOps(T).RealScalar) == .float) {
        var k: usize = 0;
        while (k < n) : (k += 1) {
            if (!std.math.isFinite(FactorOps(T).realVal(lp[k + k * ld]))) {
                info.* = k + 1;
                if (check) return error.NotPositiveDefinite;
                return;
            }
        }
    }
}

fn CholCopyLowerJob(comptime T: type) type {
    return struct {
        const Self = @This();
        src: [*]const T,
        lds: usize,
        dst: [*]T,
        ldd: usize,
        n: usize,
        /// Number of planned shares; the pool may run fewer than requested.
        nw: usize = 0,

        /// Runs every planned share congruent to `worker`.
        fn run(ctx_raw: *const anyopaque, worker: usize, nworkers: usize) void {
            const self: *const Self = @ptrCast(@alignCast(ctx_raw));
            var k = worker;
            while (k < self.nw) : (k += nworkers) self.copyShare(k);
        }

        fn copyShare(self: *const Self, share: usize) void {
            const j0 = self.n * share / self.nw;
            const j1 = self.n * (share + 1) / self.nw;
            var j = j0;
            while (j < j1) : (j += 1) {
                const s = self.src + j * self.lds + j;
                const d = self.dst + j * self.ldd + j;
                const len = self.n - j;
                @memcpy(d[0..len], s[0..len]);
            }
        }
    };
}

pub fn choleskyCopyLower(
    comptime T: type,
    ws: *jabr.Blas3(T).Workspace,
    src: jabr.Blas3(T).MatRef,
    dst: jabr.Blas3(T).MatMut,
    threads: usize,
) jabr.Error!void {
    try checkThreads(T, ws, threads);
    try checkInputLd(T, src);
    if (src.rows != src.cols) return error.DimensionMismatch;
    const n = src.rows;
    if (src.layout != .col_major) return error.InvalidArgument;
    try checkColMajorSquare(T, dst, n);
    if (n == 0) return;
    const nw = @min(@min(threads, ws.max_threads), @min(@max(n, 1), 16));
    const Job = CholCopyLowerJob(T);
    var job = Job{
        .src = src.ptr,
        .lds = src.ld,
        .dst = dst.ptr,
        .ldd = dst.ld,
        .n = n,
        .nw = nw,
    };
    if (nw > 1 and n >= 256) {
        ws.pool.run(.{ .ctx = @ptrCast(&job), .runFn = Job.run }, nw);
    } else {
        Job.run(@ptrCast(&job), 0, 1);
    }
}

// ---------------------------------------------------------------------------
// LU with partial pivoting
// ---------------------------------------------------------------------------

fn luLaswpRange(
    comptime T: type,
    p: [*]T,
    ld: usize,
    ipiv: []const usize,
    c1: usize,
    c2: usize,
    k1: usize,
    k2: usize,
) void {
    if (c1 >= c2) return;
    var c = c1;
    if (T == f32 or T == f64 or T == jabr.ComplexF32 or T == jabr.ComplexF64) {
        while (c + 7 < c2) : (c += 8) {
            const col0 = p + (c + 0) * ld;
            const col1 = p + (c + 1) * ld;
            const col2 = p + (c + 2) * ld;
            const col3 = p + (c + 3) * ld;
            const col4 = p + (c + 4) * ld;
            const col5 = p + (c + 5) * ld;
            const col6 = p + (c + 6) * ld;
            const col7 = p + (c + 7) * ld;
            var k = k1;
            while (k < k2) : (k += 1) {
                const q = ipiv[k];
                if (q != k) {
                    const t0 = col0[k];
                    col0[k] = col0[q];
                    col0[q] = t0;
                    const t1 = col1[k];
                    col1[k] = col1[q];
                    col1[q] = t1;
                    const t2 = col2[k];
                    col2[k] = col2[q];
                    col2[q] = t2;
                    const t3 = col3[k];
                    col3[k] = col3[q];
                    col3[q] = t3;
                    const t4 = col4[k];
                    col4[k] = col4[q];
                    col4[q] = t4;
                    const t5 = col5[k];
                    col5[k] = col5[q];
                    col5[q] = t5;
                    const t6 = col6[k];
                    col6[k] = col6[q];
                    col6[q] = t6;
                    const t7 = col7[k];
                    col7[k] = col7[q];
                    col7[q] = t7;
                }
            }
        }
        while (c + 3 < c2) : (c += 4) {
            const col0 = p + (c + 0) * ld;
            const col1 = p + (c + 1) * ld;
            const col2 = p + (c + 2) * ld;
            const col3 = p + (c + 3) * ld;
            var k = k1;
            while (k < k2) : (k += 1) {
                const q = ipiv[k];
                if (q != k) {
                    const t0 = col0[k];
                    col0[k] = col0[q];
                    col0[q] = t0;
                    const t1 = col1[k];
                    col1[k] = col1[q];
                    col1[q] = t1;
                    const t2 = col2[k];
                    col2[k] = col2[q];
                    col2[q] = t2;
                    const t3 = col3[k];
                    col3[k] = col3[q];
                    col3[q] = t3;
                }
            }
        }
    }
    while (c < c2) : (c += 1) {
        const col = p + c * ld;
        var k = k1;
        while (k < k2) : (k += 1) {
            const q = ipiv[k];
            if (q != k) {
                const tmp = col[k];
                col[k] = col[q];
                col[q] = tmp;
            }
        }
    }
}

fn LuLaswpJob(comptime T: type) type {
    return struct {
        p: [*]T,
        ld: usize,
        ipiv: []const usize,
        c1: usize,
        c2: usize,
        k1: usize,
        k2: usize,

        fn run(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const self: *const @This() = @ptrCast(@alignCast(ctx));
            const ncols = self.c2 - self.c1;
            const lo = self.c1 + (ncols * worker) / nworkers;
            const hi = self.c1 + (ncols * (worker + 1)) / nworkers;
            luLaswpRange(T, self.p, self.ld, self.ipiv, lo, hi, self.k1, self.k2);
        }
    };
}

const lu_laswp_thread_work: usize = 1 << 12;

fn luLaswpCols(
    comptime T: type,
    ws: *jabr.Blas3(T).Workspace,
    p: [*]T,
    ld: usize,
    ipiv: []const usize,
    c1: usize,
    c2: usize,
    k1: usize,
    k2: usize,
    threads: usize,
) void {
    if (c1 >= c2) return;
    const ncols = c2 - c1;
    const npiv = if (k2 > k1) k2 - k1 else 0;
    if (threads > 1 and ncols >= 8 and ncols * npiv >= lu_laswp_thread_work) {
        const nw = @min(threads, (ncols + 7) / 8);
        if (nw > 1) {
            const job = LuLaswpJob(T){
                .p = p,
                .ld = ld,
                .ipiv = ipiv,
                .c1 = c1,
                .c2 = c2,
                .k1 = k1,
                .k2 = k2,
            };
            ws.pool.run(.{ .ctx = @ptrCast(&job), .runFn = LuLaswpJob(T).run }, nw);
            return;
        }
    }
    luLaswpRange(T, p, ld, ipiv, c1, c2, k1, k2);
}

/// Copies the general input `a` into the column-major `p` (columns split
/// over the pool for large inputs; a plain copy, so the same bits).
fn copyMatrixInput(comptime T: type, ws: *jabr.Blas3(T).Workspace, threads: usize, p: [*]T, ld: usize, a: jabr.Blas3(T).MatRef) void {
    const J = CopyMatJob(T);
    var job = J{ .p = p, .ld = ld, .a = a };
    const n = a.cols;
    const nblk = (n + 31) / 32;
    // An input overlapping the output keeps the serial forward order.
    const span_a = colMajorSpan(if (a.layout == .col_major) a.rows else a.cols, if (a.layout == .col_major) n else a.rows, a.ld);
    const lo_a = @intFromPtr(a.ptr);
    const lo_p = @intFromPtr(p);
    const overlap = n > 0 and a.rows > 0 and lo_a < lo_p + colMajorSpan(a.rows, n, ld) * @sizeOf(T) and lo_p < lo_a + span_a * @sizeOf(T);
    job.overlap = overlap;
    const nw = @min(@min(threads, ws.max_threads), @min(nblk, 16));
    if (overlap or nw < 2 or a.rows * n < sym_inplace_serial) return job.part(0, n);
    for (0..nw + 1) |k| job.bnd[k] = if (k == nw) n else symColBound(n, k, nw, false, true) / 32 * 32;
    job.nw = nw;
    ws.pool.run(.{ .ctx = @ptrCast(&job), .runFn = J.run }, nw);
}

fn CopyMatJob(comptime T: type) type {
    return struct {
        const Self = @This();
        p: [*]T,
        ld: usize,
        a: jabr.Blas3(T).MatRef,
        overlap: bool = false,
        /// Share boundaries; `nw` shares.
        bnd: [17]usize = undefined,
        nw: usize = 0,

        /// The pool may run fewer shares than requested (e.g. in
        /// single-threaded builds), so each runs every planned share
        /// congruent to its index.
        fn run(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const self: *const Self = @ptrCast(@alignCast(ctx));
            var k = worker;
            while (k < self.nw) : (k += nworkers) self.part(self.bnd[k], self.bnd[k + 1]);
        }

        fn part(self: *const Self, jlo: usize, jhi: usize) void {
            const a = self.a;
            const p = self.p;
            const ld = self.ld;
            const m = a.rows;
            if (a.layout == .col_major) {
                var j: usize = jlo;
                while (j < jhi) : (j += 1) {
                    const src = a.ptr + j * a.ld;
                    const dst = p + j * ld;
                    if (self.overlap) std.mem.copyForwards(T, dst[0..m], src[0..m]) else @memcpy(dst[0..m], src[0..m]);
                }
                return;
            }
            const B: usize = 32;
            var ri0: usize = 0;
            while (ri0 < m) : (ri0 += B) {
                const ri1 = @min(m, ri0 + B);
                var j0: usize = jlo;
                while (j0 < jhi) : (j0 += B) {
                    const j1 = @min(jhi, j0 + B);
                    var j = j0;
                    while (j < j1) : (j += 1) {
                        var i = ri0;
                        while (i < ri1) : (i += 1) p[i + j * ld] = a.ptr[i * a.ld + j];
                    }
                }
            }
        }
    };
}

fn luPivotColReal(comptime T: type, colj: [*]const T, row0: usize, row_end: usize) usize {
    const VW = comptime factVW(T);
    const V = @Vector(VW, T);
    const IV = @Vector(VW, usize);
    const pv_abs = @abs(colj[row0]);
    if (pv_abs != pv_abs) return row0;
    var bv: V = @splat(pv_abs);
    var bi: IV = @splat(row0);
    var lanes: IV = undefined;
    inline for (0..VW) |l| lanes[l] = l;
    var i = row0;
    while (i + VW <= row_end) : (i += VW) {
        const v = @as(*align(1) const V, @ptrCast(colj + i)).*;
        const av = @abs(v);
        const mask = av > bv;
        bv = @select(T, mask, av, bv);
        const basev: IV = @splat(i);
        const lane_idx = basev + lanes;
        bi = @select(usize, mask, lane_idx, bi);
    }
    var best_val = bv[0];
    var best_idx = bi[0];
    inline for (1..VW) |l| {
        const v = bv[l];
        const idx = bi[l];
        if (v > best_val or (v == best_val and idx < best_idx)) {
            best_val = v;
            best_idx = idx;
        }
    }
    while (i < row_end) : (i += 1) {
        const av = @abs(colj[i]);
        if (av > best_val) {
            best_val = av;
            best_idx = i;
        }
    }
    return best_idx;
}

fn luBlocksize(m: usize, n: usize) usize {
    const big = m != 0 and n > (40_000 - 1) / m;
    return if (big) 8 else 16;
}

fn luThreshold() usize {
    return if (blas3_config.arch == .x86_avx512) 48 else 32;
}

fn luNsplit(comptime T: type, n: usize) usize {
    const k = @max(2, 128 / @sizeOf(T));
    const k2 = k / 2;
    return if (n >= k) ((n + k2) / k) * k2 else n / 2;
}

fn luBase(
    comptime T: type,
    p: [*]T,
    ld: usize,
    ipiv: []usize,
    r0: usize,
    c0: usize,
    m: usize,
    n: usize,
    check: bool,
    info: *usize,
) jabr.Error!void {
    const ops = FactorOps(T);
    const Rops = FactorOps(ops.RealScalar);
    const mn = @min(m, n);
    var j: usize = 0;
    while (j < mn) : (j += 1) {
        const gj = c0 + j;
        const colj = p + gj * ld;
        const row0 = r0 + j;
        const row_end = r0 + m;
        var pvt = row0;
        if (T == f32 or T == f64) {
            pvt = luPivotColReal(T, colj, row0, row_end);
        } else {
            var amax = factAbs1(T, colj[row0]);
            var i = row0 + 1;
            while (i + 3 < row_end) : (i += 4) {
                const a0 = factAbs1(T, colj[i]);
                const a1 = factAbs1(T, colj[i + 1]);
                const a2 = factAbs1(T, colj[i + 2]);
                const a3 = factAbs1(T, colj[i + 3]);
                if (Rops.gtReal(a0, amax)) {
                    amax = a0;
                    pvt = i;
                }
                if (Rops.gtReal(a1, amax)) {
                    amax = a1;
                    pvt = i + 1;
                }
                if (Rops.gtReal(a2, amax)) {
                    amax = a2;
                    pvt = i + 2;
                }
                if (Rops.gtReal(a3, amax)) {
                    amax = a3;
                    pvt = i + 3;
                }
            }
            while (i < row_end) : (i += 1) {
                const av = factAbs1(T, colj[i]);
                if (Rops.gtReal(av, amax)) {
                    amax = av;
                    pvt = i;
                }
            }
        }
        ipiv[gj] = pvt;
        const pv = colj[pvt];
        // As LAPACK xGETF2/xGETRF2: a zero pivot flags `info` and leaves the
        // column below unscaled, but the trailing update still runs. The
        // column is then zero except for NaNs (a NaN never wins the pivot
        // search), which propagate instead of being dropped.
        const zero_pivot = ops.isZero(pv);
        if (zero_pivot) {
            if (info.* == 0) info.* = gj + 1;
            if (check) return error.Singular;
        }
        if (pvt != row0) {
            factSwapRowsPanel(T, p, ld, row0, pvt, c0, c0 + n);
        }
        const len = m - j - 1;
        if (len > 0) {
            if (!zero_pivot) factScaleByInv(T, colj + row0 + 1, colj[row0], len);
            var cc = j + 1;
            while (cc + 3 < n) : (cc += 4) {
                const col0 = p + (c0 + cc) * ld;
                const col1 = p + (c0 + cc + 1) * ld;
                const col2 = p + (c0 + cc + 2) * ld;
                const col3 = p + (c0 + cc + 3) * ld;
                const uv0 = col0[row0];
                const uv1 = col1[row0];
                const uv2 = col2[row0];
                const uv3 = col3[row0];
                if (!ops.isZero(uv0) and !ops.isZero(uv1) and !ops.isZero(uv2) and !ops.isZero(uv3)) {
                    factAxpy4(
                        T,
                        col0 + row0 + 1,
                        col1 + row0 + 1,
                        col2 + row0 + 1,
                        col3 + row0 + 1,
                        colj + row0 + 1,
                        ops.neg(uv0),
                        ops.neg(uv1),
                        ops.neg(uv2),
                        ops.neg(uv3),
                        len,
                    );
                } else {
                    if (!ops.isZero(uv0)) factAxpy(T, col0 + row0 + 1, colj + row0 + 1, ops.neg(uv0), len);
                    if (!ops.isZero(uv1)) factAxpy(T, col1 + row0 + 1, colj + row0 + 1, ops.neg(uv1), len);
                    if (!ops.isZero(uv2)) factAxpy(T, col2 + row0 + 1, colj + row0 + 1, ops.neg(uv2), len);
                    if (!ops.isZero(uv3)) factAxpy(T, col3 + row0 + 1, colj + row0 + 1, ops.neg(uv3), len);
                }
            }
            while (cc < n) : (cc += 1) {
                const colc = p + (c0 + cc) * ld;
                const uk = colc[row0];
                if (!ops.isZero(uk)) {
                    factAxpy(T, colc + row0 + 1, colj + row0 + 1, ops.neg(uk), len);
                }
            }
        }
    }
}

fn luRec(
    comptime T: type,
    ws: *jabr.Blas3(T).Workspace,
    p: [*]T,
    ld: usize,
    ipiv: []usize,
    r0: usize,
    c0: usize,
    m: usize,
    n: usize,
    cutoff: usize,
    check: bool,
    info: *usize,
    threads: usize,
) jabr.Error!void {
    const B = jabr.Blas3(T);
    const ops = FactorOps(T);
    if (n <= cutoff) {
        try luBase(T, p, ld, ipiv, r0, c0, m, n, check, info);
        return;
    }
    if (m < n) {
        // Wide matrix: factor the left square, apply its interchanges to the
        // remaining columns and solve them against the unit lower factor.
        try luRec(T, ws, p, ld, ipiv, r0, c0, m, m, cutoff, check, info, threads);
        luLaswpCols(T, ws, p, ld, ipiv, c0 + m, c0 + n, c0, c0 + m, threads);
        const l11w = B.MatRef{ .ptr = p + r0 + c0 * ld, .rows = m, .cols = m, .ld = ld, .layout = .col_major };
        const u12w = B.MatMut{ .ptr = p + r0 + (c0 + m) * ld, .rows = m, .cols = n - m, .ld = ld, .layout = .col_major };
        try B.triStrided(ws, l11w, false, false, false, true, u12w, ops.one(), true, false, threads);
        return;
    }
    const n1 = luNsplit(T, n);
    const n2 = n - n1;
    try luRec(T, ws, p, ld, ipiv, r0, c0, m, n1, cutoff, check, info, threads);
    luLaswpCols(T, ws, p, ld, ipiv, c0 + n1, c0 + n, c0, c0 + n1, threads);
    const l11 = B.MatRef{ .ptr = p + r0 + c0 * ld, .rows = n1, .cols = n1, .ld = ld, .layout = .col_major };
    const u12m = B.MatMut{ .ptr = p + r0 + (c0 + n1) * ld, .rows = n1, .cols = n2, .ld = ld, .layout = .col_major };
    try B.triStrided(ws, l11, false, false, false, true, u12m, ops.one(), true, false, threads);
    if (m > n1) {
        const l21 = B.MatRef{ .ptr = p + (r0 + n1) + c0 * ld, .rows = m - n1, .cols = n1, .ld = ld, .layout = .col_major };
        const a22 = B.MatMut{ .ptr = p + (r0 + n1) + (c0 + n1) * ld, .rows = m - n1, .cols = n2, .ld = ld, .layout = .col_major };
        try B.gemmStrided(ws, a22, l21, false, false, u12m.asRef(), false, false, ops.neg(ops.one()), ops.one(), threads);
    }
    try luRec(T, ws, p, ld, ipiv, r0 + n1, c0 + n1, m - n1, n2, cutoff, check, info, threads);
    luLaswpCols(T, ws, p, ld, ipiv, c0, c0 + n1, c0 + n1, c0 + n, threads);
}

pub fn luFactor(
    comptime T: type,
    comptime base: IndexBase,
    ws: *jabr.Blas3(T).Workspace,
    a: jabr.Blas3(T).MatRef,
    out: jabr.Blas3(T).MatMut,
    piv: []usize,
    check: bool,
    threads: usize,
    info: *usize,
) jabr.Error!void {
    info.* = 0;
    try checkThreads(T, ws, threads);
    try checkInputLd(T, a);
    const m = a.rows;
    const n = a.cols;
    if (out.rows != m or out.cols != n or out.layout != .col_major or out.ld < m) return error.InvalidArgument;
    const kdim = @min(m, n);
    if (piv.len < kdim) return error.DimensionMismatch;
    const ld = out.ld;
    const p = out.ptr;
    if (!(a.layout == .col_major and a.ptr == p and a.ld == ld)) {
        copyMatrixInput(T, ws, threads, p, ld, a);
    }
    if (m == 0 or n == 0) {
        var idx: usize = 0;
        while (idx < kdim) : (idx += 1) piv[idx] = encodeIndex(base, idx);
        return;
    }
    if (kdim <= luThreshold()) {
        try luBase(T, p, ld, piv, 0, 0, m, n, check, info);
    } else {
        try luRec(T, ws, p, ld, piv, 0, 0, m, n, luBlocksize(m, n), check, info, threads);
    }
    var idx: usize = 0;
    while (idx < kdim) : (idx += 1) {
        piv[idx] = encodeIndex(base, piv[idx]);
    }
}

// ---------------------------------------------------------------------------
// Householder QR / LQ
// ---------------------------------------------------------------------------

inline fn factCDotConj64(x: [*]const jabr.ComplexF64, y: [*]const jabr.ComplexF64, len: usize) jabr.ComplexF64 {
    const VW = comptime factVW(f64);
    const C = VW / 2;
    const V = @Vector(VW, f64);
    const xp: [*]const f64 = @ptrCast(x);
    const yp: [*]const f64 = @ptrCast(y);
    const sign = altSigns(f64, VW);
    const mask = comptime pairSwapMask(VW);
    var accR0: V = @splat(@as(f64, 0));
    var accI0: V = @splat(@as(f64, 0));
    var accR1: V = @splat(@as(f64, 0));
    var accI1: V = @splat(@as(f64, 0));
    var i: usize = 0;
    while (i + 2 * C <= len) : (i += 2 * C) {
        var off = 2 * i;
        var xv: V = @as(*align(1) const V, @ptrCast(xp + off)).*;
        var yv: V = @as(*align(1) const V, @ptrCast(yp + off)).*;
        var swy: V = @shuffle(f64, yv, yv, mask);
        accR0 = @mulAdd(V, xv, yv, accR0);
        accI0 = @mulAdd(V, xv * sign, swy, accI0);
        off += 2 * C;
        xv = @as(*align(1) const V, @ptrCast(xp + off)).*;
        yv = @as(*align(1) const V, @ptrCast(yp + off)).*;
        swy = @shuffle(f64, yv, yv, mask);
        accR1 = @mulAdd(V, xv, yv, accR1);
        accI1 = @mulAdd(V, xv * sign, swy, accI1);
    }
    while (i + C <= len) : (i += C) {
        const off = 2 * i;
        const xv: V = @as(*align(1) const V, @ptrCast(xp + off)).*;
        const yv: V = @as(*align(1) const V, @ptrCast(yp + off)).*;
        const swy: V = @shuffle(f64, yv, yv, mask);
        accR0 = @mulAdd(V, xv, yv, accR0);
        accI0 = @mulAdd(V, xv * sign, swy, accI0);
    }
    var sr: f64 = @reduce(.Add, accR0 + accR1);
    var si: f64 = @reduce(.Add, accI0 + accI1);
    while (i < len) : (i += 1) {
        const vr = xp[2 * i];
        const vi = xp[2 * i + 1];
        const yr = yp[2 * i];
        const yi = yp[2 * i + 1];
        sr += vr * yr + vi * yi;
        si += vr * yi - vi * yr;
    }
    return .{ .re = sr, .im = si };
}

inline fn factCDotConj32(x: [*]const jabr.ComplexF32, y: [*]const jabr.ComplexF32, len: usize) jabr.ComplexF32 {
    const VW = comptime factVW(f32);
    const C = VW / 2;
    const V = @Vector(VW, f32);
    const xp: [*]const f32 = @ptrCast(x);
    const yp: [*]const f32 = @ptrCast(y);
    const sign = altSigns(f32, VW);
    const mask = comptime pairSwapMask(VW);
    var accR0: V = @splat(@as(f32, 0));
    var accI0: V = @splat(@as(f32, 0));
    var accR1: V = @splat(@as(f32, 0));
    var accI1: V = @splat(@as(f32, 0));
    var i: usize = 0;
    while (i + 2 * C <= len) : (i += 2 * C) {
        var off = 2 * i;
        var xv: V = @as(*align(1) const V, @ptrCast(xp + off)).*;
        var yv: V = @as(*align(1) const V, @ptrCast(yp + off)).*;
        var swy: V = @shuffle(f32, yv, yv, mask);
        accR0 = @mulAdd(V, xv, yv, accR0);
        accI0 = @mulAdd(V, xv * sign, swy, accI0);
        off += 2 * C;
        xv = @as(*align(1) const V, @ptrCast(xp + off)).*;
        yv = @as(*align(1) const V, @ptrCast(yp + off)).*;
        swy = @shuffle(f32, yv, yv, mask);
        accR1 = @mulAdd(V, xv, yv, accR1);
        accI1 = @mulAdd(V, xv * sign, swy, accI1);
    }
    while (i + C <= len) : (i += C) {
        const off = 2 * i;
        const xv: V = @as(*align(1) const V, @ptrCast(xp + off)).*;
        const yv: V = @as(*align(1) const V, @ptrCast(yp + off)).*;
        const swy: V = @shuffle(f32, yv, yv, mask);
        accR0 = @mulAdd(V, xv, yv, accR0);
        accI0 = @mulAdd(V, xv * sign, swy, accI0);
    }
    var sr: f32 = @reduce(.Add, accR0 + accR1);
    var si: f32 = @reduce(.Add, accI0 + accI1);
    while (i < len) : (i += 1) {
        const vr = xp[2 * i];
        const vi = xp[2 * i + 1];
        const yr = yp[2 * i];
        const yi = yp[2 * i + 1];
        sr += vr * yr + vi * yi;
        si += vr * yi - vi * yr;
    }
    return .{ .re = sr, .im = si };
}

/// Two conjugated dots sharing each loaded vector of `x`.
inline fn factCDotConjPair(
    comptime C: type,
    comptime R: type,
    x: [*]const C,
    y0: [*]const C,
    y1: [*]const C,
    len: usize,
) [2]C {
    const VW = comptime factVW(R);
    const N = VW / 2;
    const V = @Vector(VW, R);
    const xp: [*]const R = @ptrCast(x);
    const y0p: [*]const R = @ptrCast(y0);
    const y1p: [*]const R = @ptrCast(y1);
    const sign = altSigns(R, VW);
    const mask = comptime pairSwapMask(VW);
    const z: V = @splat(@as(R, 0));
    var r0 = z;
    var im0 = z;
    var r1 = z;
    var im1 = z;
    var i: usize = 0;
    while (i + N <= len) : (i += N) {
        const off = 2 * i;
        const xv: V = @as(*align(1) const V, @ptrCast(xp + off)).*;
        const xs = xv * sign;
        const yv0: V = @as(*align(1) const V, @ptrCast(y0p + off)).*;
        const sw0: V = @shuffle(R, yv0, yv0, mask);
        r0 = @mulAdd(V, xv, yv0, r0);
        im0 = @mulAdd(V, xs, sw0, im0);
        const yv1: V = @as(*align(1) const V, @ptrCast(y1p + off)).*;
        const sw1: V = @shuffle(R, yv1, yv1, mask);
        r1 = @mulAdd(V, xv, yv1, r1);
        im1 = @mulAdd(V, xs, sw1, im1);
    }
    var sr0: R = @reduce(.Add, r0);
    var si0: R = @reduce(.Add, im0);
    var sr1: R = @reduce(.Add, r1);
    var si1: R = @reduce(.Add, im1);
    while (i < len) : (i += 1) {
        const xr = xp[2 * i];
        const xi = xp[2 * i + 1];
        const a0r = y0p[2 * i];
        const a0i = y0p[2 * i + 1];
        sr0 += xr * a0r + xi * a0i;
        si0 += xr * a0i - xi * a0r;
        const a1r = y1p[2 * i];
        const a1i = y1p[2 * i + 1];
        sr1 += xr * a1r + xi * a1i;
        si1 += xr * a1i - xi * a1r;
    }
    return .{ .{ .re = sr0, .im = si0 }, .{ .re = sr1, .im = si1 } };
}

/// Two complex axpy columns sharing each loaded vector of `x`.
inline fn factCAxpyPair(
    comptime C: type,
    comptime R: type,
    y0: [*]C,
    y1: [*]C,
    x: [*]const C,
    a0: C,
    a1: C,
    n: usize,
) void {
    const VW = comptime factVW(R);
    const N = VW / 2;
    const V = @Vector(VW, R);
    const xp: [*]const R = @ptrCast(x);
    const y0p: [*]R = @ptrCast(y0);
    const y1p: [*]R = @ptrCast(y1);
    const sign = altSigns(R, VW);
    const mask = comptime pairSwapMask(VW);
    const a0r: V = @splat(a0.re);
    const a0c: V = @as(V, @splat(-a0.im)) * sign;
    const a1r: V = @splat(a1.re);
    const a1c: V = @as(V, @splat(-a1.im)) * sign;
    var i: usize = 0;
    while (i + N <= n) : (i += N) {
        const off = 2 * i;
        const xv: V = @as(*align(1) const V, @ptrCast(xp + off)).*;
        const sw: V = @shuffle(R, xv, xv, mask);
        const p0: *align(1) V = @ptrCast(y0p + off);
        p0.* = p0.* + @mulAdd(V, a0r, xv, sw * a0c);
        const p1: *align(1) V = @ptrCast(y1p + off);
        p1.* = p1.* + @mulAdd(V, a1r, xv, sw * a1c);
    }
    while (i < n) : (i += 1) {
        const xr = xp[2 * i];
        const xi = xp[2 * i + 1];
        y0p[2 * i] += a0.re * xr - a0.im * xi;
        y0p[2 * i + 1] += a0.re * xi + a0.im * xr;
        y1p[2 * i] += a1.re * xr - a1.im * xi;
        y1p[2 * i + 1] += a1.re * xi + a1.im * xr;
    }
}

pub fn factDotConj(comptime T: type, x: [*]const T, y: [*]const T, len: usize) T {
    const ops = FactorOps(T);
    if (T == f32 or T == f64) {
        const vw: usize = comptime factVW(T);
        const V = @Vector(vw, T);
        const z: V = @splat(@as(T, 0));
        var acc0 = z;
        var acc1 = z;
        var acc2 = z;
        var acc3 = z;
        var i: usize = 0;
        while (i + 4 * vw <= len) : (i += 4 * vw) {
            const x0: *align(1) const V = @ptrCast(x + i);
            const y0: *align(1) const V = @ptrCast(y + i);
            const x1: *align(1) const V = @ptrCast(x + i + vw);
            const y1: *align(1) const V = @ptrCast(y + i + vw);
            const x2: *align(1) const V = @ptrCast(x + i + 2 * vw);
            const y2: *align(1) const V = @ptrCast(y + i + 2 * vw);
            const x3: *align(1) const V = @ptrCast(x + i + 3 * vw);
            const y3: *align(1) const V = @ptrCast(y + i + 3 * vw);
            acc0 = @mulAdd(V, x0.*, y0.*, acc0);
            acc1 = @mulAdd(V, x1.*, y1.*, acc1);
            acc2 = @mulAdd(V, x2.*, y2.*, acc2);
            acc3 = @mulAdd(V, x3.*, y3.*, acc3);
        }
        while (i + vw <= len) : (i += vw) {
            const xp: *align(1) const V = @ptrCast(x + i);
            const yp: *align(1) const V = @ptrCast(y + i);
            acc0 = @mulAdd(V, xp.*, yp.*, acc0);
        }
        var s: T = @reduce(.Add, (acc0 + acc1) + (acc2 + acc3));
        while (i < len) : (i += 1) s += x[i] * y[i];
        return s;
    } else if (T == jabr.ComplexF64) {
        return factCDotConj64(x, y, len);
    } else if (T == jabr.ComplexF32) {
        return factCDotConj32(x, y, len);
    }
    var s = ops.zero();
    var i: usize = 0;
    while (i < len) : (i += 1) s = ops.mulAdd(ops.conj(x[i]), y[i], s);
    return s;
}

fn householderColFast(comptime T: type, x: [*]T, len: usize) struct { sigma: T, tau: T } {
    const ops = FactorOps(T);
    const Rops = FactorOps(ops.RealScalar);
    const scale = factMaxAbsContig(T, x, len);
    if (Rops.isZero(scale)) {
        // No reflection (tau = 0). NaN never raises `scale`, so a column of
        // zeros and NaNs lands here: report NaN on the diagonal rather than
        // treating it as a zero column.
        if (comptime @typeInfo(ops.RealScalar) == .float) {
            if (factAnyNan(T, x, len))
                return .{ .sigma = ops.fromReal(std.math.nan(ops.RealScalar)), .tau = ops.zero() };
        }
        return .{ .sigma = x[0], .tau = ops.zero() };
    }
    // An Inf entry makes the norm NaN (Inf/Inf in the scaled sum), so the
    // reflector and R propagate NaN as LAPACK xLARFG does.
    const nrm = Rops.mul(scale, Rops.sqrtVal(factScaledSumSq(T, x, len, scale)));
    const alpha = x[0];
    const aabs = ops.absVal(alpha);
    const sigma = if (Rops.isZero(aabs))
        ops.neg(ops.fromReal(nrm))
    else
        ops.neg(ops.mul(factUnitPhase(T, alpha, aabs), ops.fromReal(nrm)));
    const beta = ops.sub(alpha, sigma);
    x[0] = ops.one();
    if (len > 1) factScaleByInv(T, x + 1, beta, len - 1);
    var vv = Rops.one();
    if (len > 1) vv = Rops.add(vv, factSumAbs2Contig(T, x + 1, len - 1));
    const two = Rops.add(Rops.one(), Rops.one());
    return .{ .sigma = sigma, .tau = ops.fromReal(Rops.div(two, vv)) };
}

fn factDotConj4(
    comptime T: type,
    x: [*]const T,
    y0: [*]const T,
    y1: [*]const T,
    y2: [*]const T,
    y3: [*]const T,
    len: usize,
) [4]T {
    const ops = FactorOps(T);
    if (T == f32 or T == f64) {
        const vw: usize = comptime factVW(T);
        const V = @Vector(vw, T);
        const z: V = @splat(@as(T, 0));
        var s0 = z;
        var s1 = z;
        var s2 = z;
        var s3 = z;
        var i: usize = 0;
        while (i + vw <= len) : (i += vw) {
            const xp: *align(1) const V = @ptrCast(x + i);
            const p0: *align(1) const V = @ptrCast(y0 + i);
            const p1: *align(1) const V = @ptrCast(y1 + i);
            const p2: *align(1) const V = @ptrCast(y2 + i);
            const p3: *align(1) const V = @ptrCast(y3 + i);
            const xv = xp.*;
            s0 = @mulAdd(V, xv, p0.*, s0);
            s1 = @mulAdd(V, xv, p1.*, s1);
            s2 = @mulAdd(V, xv, p2.*, s2);
            s3 = @mulAdd(V, xv, p3.*, s3);
        }
        var r0: T = @reduce(.Add, s0);
        var r1: T = @reduce(.Add, s1);
        var r2: T = @reduce(.Add, s2);
        var r3: T = @reduce(.Add, s3);
        while (i < len) : (i += 1) {
            const xv = x[i];
            r0 = @mulAdd(T, xv, y0[i], r0);
            r1 = @mulAdd(T, xv, y1[i], r1);
            r2 = @mulAdd(T, xv, y2[i], r2);
            r3 = @mulAdd(T, xv, y3[i], r3);
        }
        return .{ r0, r1, r2, r3 };
    }
    if (T == jabr.ComplexF64) {
        const a = factCDotConjPair(jabr.ComplexF64, f64, x, y0, y1, len);
        const b = factCDotConjPair(jabr.ComplexF64, f64, x, y2, y3, len);
        return .{ a[0], a[1], b[0], b[1] };
    } else if (T == jabr.ComplexF32) {
        const a = factCDotConjPair(jabr.ComplexF32, f32, x, y0, y1, len);
        const b = factCDotConjPair(jabr.ComplexF32, f32, x, y2, y3, len);
        return .{ a[0], a[1], b[0], b[1] };
    }
    var r0 = ops.zero();
    var r1 = ops.zero();
    var r2 = ops.zero();
    var r3 = ops.zero();
    var i: usize = 0;
    while (i < len) : (i += 1) {
        const cv = ops.conj(x[i]);
        r0 = ops.mulAdd(cv, y0[i], r0);
        r1 = ops.mulAdd(cv, y1[i], r1);
        r2 = ops.mulAdd(cv, y2[i], r2);
        r3 = ops.mulAdd(cv, y3[i], r3);
    }
    return .{ r0, r1, r2, r3 };
}

fn applyReflectorColsFast(
    comptime T: type,
    base: [*]T,
    ld: usize,
    row: usize,
    len: usize,
    vcol: usize,
    c1: usize,
    c2: usize,
    tau: T,
) void {
    const ops = FactorOps(T);
    if (c1 > c2 or len == 0 or ops.isZero(tau)) return;
    const v = base + row + vcol * ld;
    var c = c1;
    // Four target columns at a time share the reflector load and amortize the
    // dot product / axpy work.
    while (c + 3 <= c2) : (c += 4) {
        const y0 = base + row + c * ld;
        const y1 = base + row + (c + 1) * ld;
        const y2 = base + row + (c + 2) * ld;
        const y3 = base + row + (c + 3) * ld;
        const d = factDotConj4(T, v, y0, y1, y2, y3, len);
        const w0 = ops.mul(tau, d[0]);
        const w1 = ops.mul(tau, d[1]);
        const w2 = ops.mul(tau, d[2]);
        const w3 = ops.mul(tau, d[3]);
        factAxpy4(T, y0, y1, y2, y3, v, ops.neg(w0), ops.neg(w1), ops.neg(w2), ops.neg(w3), len);
    }
    while (c <= c2) : (c += 1) {
        const y = base + row + c * ld;
        const s = ops.mul(tau, factDotConj(T, v, y, len));
        if (!ops.isZero(s)) factAxpy(T, y, v, ops.neg(s), len);
    }
}

/// Apply `H = I - tau * v * v^H` to `ncols` contiguous columns of length
/// `len` (column stride `ldy`) starting at `y`. `v[0] = 1` is implicit and
/// `v_tail` holds `v[1..len]`, the layout of a compact QR factor column
/// below its diagonal. Uses the same SIMD dot/axpy kernels as the QR panel.
pub fn applyHouseholderCols(
    comptime T: type,
    v_tail: [*]const T,
    len: usize,
    tau: T,
    y: [*]T,
    ldy: usize,
    ncols: usize,
) void {
    const ops = FactorOps(T);
    if (len == 0 or ncols == 0 or ops.isZero(tau)) return;
    const tl = len - 1;
    var c: usize = 0;
    while (c + 4 <= ncols) : (c += 4) {
        const y0 = y + c * ldy;
        const y1 = y0 + ldy;
        const y2 = y1 + ldy;
        const y3 = y2 + ldy;
        const d = if (tl > 0) factDotConj4(T, v_tail, y0 + 1, y1 + 1, y2 + 1, y3 + 1, tl) else [4]T{ ops.zero(), ops.zero(), ops.zero(), ops.zero() };
        const w0 = ops.mul(tau, ops.add(y0[0], d[0]));
        const w1 = ops.mul(tau, ops.add(y1[0], d[1]));
        const w2 = ops.mul(tau, ops.add(y2[0], d[2]));
        const w3 = ops.mul(tau, ops.add(y3[0], d[3]));
        y0[0] = ops.sub(y0[0], w0);
        y1[0] = ops.sub(y1[0], w1);
        y2[0] = ops.sub(y2[0], w2);
        y3[0] = ops.sub(y3[0], w3);
        if (tl > 0) factAxpy4(T, y0 + 1, y1 + 1, y2 + 1, y3 + 1, v_tail, ops.neg(w0), ops.neg(w1), ops.neg(w2), ops.neg(w3), tl);
    }
    while (c < ncols) : (c += 1) {
        const yc = y + c * ldy;
        const d = if (tl > 0) factDotConj(T, v_tail, yc + 1, tl) else ops.zero();
        const w = ops.mul(tau, ops.add(yc[0], d));
        if (ops.isZero(w)) continue;
        yc[0] = ops.sub(yc[0], w);
        if (tl > 0) factAxpy(T, yc + 1, v_tail, ops.neg(w), tl);
    }
}

fn qrPanelFast(
    comptime T: type,
    base: [*]T,
    ld: usize,
    row0: usize,
    col0: usize,
    mrows: usize,
    ncols: usize,
    tau: []T,
) void {
    const kk = @min(mrows, ncols);
    var t: usize = 0;
    while (t < kk) : (t += 1) {
        const row = row0 + t;
        const col = col0 + t;
        const len = mrows - t;
        const x = base + row + col * ld;
        const hh = householderColFast(T, x, len);
        tau[col] = hh.tau;
        if (!isZeroT(T, hh.tau) and col + 1 < col0 + ncols) {
            applyReflectorColsFast(T, base, ld, row, len, col, col + 1, col0 + ncols - 1, hh.tau);
        }
        x[0] = hh.sigma;
    }
}

inline fn isZeroT(comptime T: type, x: T) bool {
    return FactorOps(T).isZero(x);
}

/// Unsquared scaled 2-norm of a contiguous real vector (vectorized).
/// Squaring would overflow/underflow far earlier (LAPACK xGEQP3/xLAQPS).
fn factColNormReal(comptime R: type, x: [*]const R, len: usize) R {
    const VW = comptime factVW(R);
    const V = @Vector(VW, R);
    var scale: R = 0;
    var i: usize = 0;
    while (i + VW <= len) : (i += VW) {
        const p: *align(1) const V = @ptrCast(x + i);
        const m = @reduce(.Max, @abs(p.*));
        if (m > scale) scale = m;
    }
    while (i < len) : (i += 1) {
        const a = @abs(x[i]);
        if (a > scale) scale = a;
    }
    // NaN never raises `scale`: a column of zeros and NaNs has a NaN norm.
    if (scale == 0) return if (factAnyNan(R, x, len)) std.math.nan(R) else 0;
    // An Inf entry: Inf/Inf would make the norm NaN and hide the column
    // (a NaN entry, which never raises `scale`, still makes it NaN).
    if (std.math.isInf(scale)) return if (factAnyNan(R, x, len)) std.math.nan(R) else scale;
    var ss: R = 0;
    if (factTiny(R, scale)) {
        // 1/scale overflows for a subnormal scale: divide instead.
        i = 0;
        while (i < len) : (i += 1) {
            const v = x[i] / scale;
            ss += v * v;
        }
        return scale * @sqrt(ss);
    }
    const invs: R = @as(R, 1) / scale;
    const iv: V = @splat(invs);
    var acc: V = @splat(@as(R, 0));
    i = 0;
    while (i + VW <= len) : (i += VW) {
        const p: *align(1) const V = @ptrCast(x + i);
        const vx = p.* * iv;
        acc = @mulAdd(V, vx, vx, acc);
    }
    ss = @reduce(.Add, acc);
    while (i < len) : (i += 1) {
        const v = x[i] * invs;
        ss += v * v;
    }
    return scale * @sqrt(ss);
}

/// Scaled 2-norm of a column segment.  The unsquared norm is kept (as in
/// LAPACK xGEQP3/xLAQPS): squaring would overflow/underflow far earlier.
fn factColNorm(comptime T: type, base: [*]const T, ld: usize, row: usize, nrows: usize, col: usize) FactorOps(T).RealScalar {
    const ops = FactorOps(T);
    const R = ops.RealScalar;
    const Rops = FactorOps(R);
    const x = base + row + col * ld;
    if (T == f32 or T == f64) {
        const xr: [*]const R = @ptrCast(x);
        return factColNormReal(R, xr, nrows);
    }
    if (T == jabr.ComplexF32 or T == jabr.ComplexF64) {
        const xr: [*]const R = @ptrCast(x);
        return factColNormReal(R, xr, 2 * nrows);
    }
    var scale = Rops.zero();
    var i: usize = 0;
    while (i < nrows) : (i += 1) {
        const av = factAbsMax(T, x[i]);
        if (Rops.gtReal(av, scale)) scale = av;
    }
    if (Rops.isZero(scale)) {
        // NaN never raises `scale`: a column of zeros and NaNs has a NaN norm.
        if (comptime @typeInfo(ops.RealScalar) == .float) {
            if (factAnyNan(T, x, nrows)) return std.math.nan(ops.RealScalar);
        }
        return Rops.zero();
    }
    // An Inf entry: Inf/Inf would make the norm NaN and hide the column.
    if (comptime @typeInfo(ops.RealScalar) == .float) {
        if (std.math.isInf(scale))
            return if (factAnyNan(T, x, nrows)) std.math.nan(ops.RealScalar) else scale;
    }
    const ss = factScaledSumSq(T, x, nrows, scale);
    return Rops.mul(scale, Rops.sqrtVal(ss));
}

fn factSwapCols(comptime T: type, base: [*]T, ld: usize, m: usize, c1: usize, c2: usize) void {
    if (c1 == c2) return;
    const a = base + c1 * ld;
    const b = base + c2 * ld;
    if (T == f32 or T == f64 or T == jabr.ComplexF32 or T == jabr.ComplexF64) {
        const R = FactorOps(T).RealScalar;
        const count = if (T == f32 or T == f64) m else 2 * m;
        const VW = comptime factVW(R);
        const V = @Vector(VW, R);
        const ap: [*]R = @ptrCast(a);
        const bp: [*]R = @ptrCast(b);
        var i: usize = 0;
        while (i + VW <= count) : (i += VW) {
            const pa: *align(1) V = @ptrCast(ap + i);
            const pb: *align(1) V = @ptrCast(bp + i);
            const va = pa.*;
            const vb = pb.*;
            pa.* = vb;
            pb.* = va;
        }
        while (i < count) : (i += 1) {
            const tmp = ap[i];
            ap[i] = bp[i];
            bp[i] = tmp;
        }
        return;
    }
    var i: usize = 0;
    while (i < m) : (i += 1) {
        const tmp = a[i];
        a[i] = b[i];
        b[i] = tmp;
    }
}

/// Eight conjugated column dots sharing each load of `x`, with column
/// stride `ldy` (in elements). Eight streaming accumulators keep the memory
/// pipeline full on AVX2 hosts.
fn factDotConj8(
    comptime T: type,
    x: [*]const T,
    y: [*]const T,
    ldy: usize,
    len: usize,
) [8]T {
    if (T == f32 or T == f64) {
        const vw: usize = comptime factVW(T);
        const V = @Vector(vw, T);
        const z: V = @splat(@as(T, 0));
        var s0 = z;
        var s1 = z;
        var s2 = z;
        var s3 = z;
        var s4 = z;
        var s5 = z;
        var s6 = z;
        var s7 = z;
        var i: usize = 0;
        while (i + vw <= len) : (i += vw) {
            const xv: V = @as(*align(1) const V, @ptrCast(x + i)).*;
            var yp = y + i;
            s0 = @mulAdd(V, xv, @as(*align(1) const V, @ptrCast(yp)).*, s0);
            yp += ldy;
            s1 = @mulAdd(V, xv, @as(*align(1) const V, @ptrCast(yp)).*, s1);
            yp += ldy;
            s2 = @mulAdd(V, xv, @as(*align(1) const V, @ptrCast(yp)).*, s2);
            yp += ldy;
            s3 = @mulAdd(V, xv, @as(*align(1) const V, @ptrCast(yp)).*, s3);
            yp += ldy;
            s4 = @mulAdd(V, xv, @as(*align(1) const V, @ptrCast(yp)).*, s4);
            yp += ldy;
            s5 = @mulAdd(V, xv, @as(*align(1) const V, @ptrCast(yp)).*, s5);
            yp += ldy;
            s6 = @mulAdd(V, xv, @as(*align(1) const V, @ptrCast(yp)).*, s6);
            yp += ldy;
            s7 = @mulAdd(V, xv, @as(*align(1) const V, @ptrCast(yp)).*, s7);
        }
        var r: [8]T = .{
            @reduce(.Add, s0), @reduce(.Add, s1), @reduce(.Add, s2), @reduce(.Add, s3),
            @reduce(.Add, s4), @reduce(.Add, s5), @reduce(.Add, s6), @reduce(.Add, s7),
        };
        while (i < len) : (i += 1) {
            const xv = x[i];
            var yp = y + i;
            inline for (0..8) |j| {
                r[j] = @mulAdd(T, xv, yp[0], r[j]);
                yp += ldy;
            }
        }
        return r;
    }
    const a = factDotConj4(T, x, y, y + ldy, y + 2 * ldy, y + 3 * ldy, len);
    const b = factDotConj4(T, x, y + 4 * ldy, y + 5 * ldy, y + 6 * ldy, y + 7 * ldy, len);
    return .{ a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3] };
}

fn qrFcolRange(
    comptime T: type,
    base: [*]const T,
    ld: usize,
    offset: usize,
    g: usize,
    li0: usize,
    li1: usize,
    fcol: [*]T,
    x: [*]const T,
    len: usize,
    tk: T,
) void {
    const ops = FactorOps(T);
    var li = li0;
    if (!ops.isZero(tk)) {
        while (li + 8 <= li1) : (li += 8) {
            const y = base + g + (offset + li) * ld;
            const d = factDotConj8(T, x, y, ld, len);
            inline for (0..8) |r| fcol[li + r] = ops.mul(tk, d[r]);
        }
        while (li + 4 <= li1) : (li += 4) {
            const y = base + g + (offset + li) * ld;
            const d = factDotConj4(T, x, y, y + ld, y + 2 * ld, y + 3 * ld, len);
            inline for (0..4) |r| fcol[li + r] = ops.mul(tk, d[r]);
        }
        while (li < li1) : (li += 1) {
            const cg = offset + li;
            const dot = factDotConj(T, x, base + g + cg * ld, len);
            fcol[li] = ops.mul(tk, dot);
        }
    } else {
        while (li < li1) : (li += 1) fcol[li] = ops.zero();
    }
}

fn QrFcolJob(comptime T: type) type {
    return struct {
        base: [*]const T,
        ld: usize,
        offset: usize,
        g: usize,
        N: usize,
        k: usize,
        fcol: [*]T,
        x: [*]const T,
        len: usize,
        tk: T,

        fn run(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const self: *const @This() = @ptrCast(@alignCast(ctx));
            const li0 = self.k + 1;
            const nf = self.N - li0;
            const bw: usize = if (T == f32 or T == f64) 8 else 4;
            const blocks = (nf + bw - 1) / bw;
            const b0 = (blocks * worker) / nworkers;
            const b1 = (blocks * (worker + 1)) / nworkers;
            const l0 = li0 + bw * b0;
            const l1 = @min(self.N, li0 + bw * b1);
            if (l0 < l1) {
                qrFcolRange(T, self.base, self.ld, self.offset, self.g, l0, l1, self.fcol, self.x, self.len, self.tk);
            }
        }
    };
}

const qr_fcol_thread_work: usize = 1 << 15;

fn qrFcolCompute(
    comptime T: type,
    ws: *jabr.Blas3(T).Workspace,
    base: [*]const T,
    ld: usize,
    offset: usize,
    g: usize,
    N: usize,
    k: usize,
    fcol: [*]T,
    x: [*]const T,
    len: usize,
    tk: T,
    threads: usize,
) void {
    const li0 = k + 1;
    const nf = N - li0;
    if (nf == 0) return;
    if (threads > 1 and nf >= 8 and len * nf >= qr_fcol_thread_work) {
        const bw: usize = if (T == f32 or T == f64) 8 else 4;
        const blocks = (nf + bw - 1) / bw;
        const nw = @min(threads, blocks);
        if (nw > 1) {
            const job = QrFcolJob(T){
                .base = base,
                .ld = ld,
                .offset = offset,
                .g = g,
                .N = N,
                .k = k,
                .fcol = fcol,
                .x = x,
                .len = len,
                .tk = tk,
            };
            ws.pool.run(.{ .ctx = @ptrCast(&job), .runFn = QrFcolJob(T).run }, nw);
            return;
        }
    }
    qrFcolRange(T, base, ld, offset, g, li0, N, fcol, x, len, tk);
}

fn qrPivotedFast(
    comptime T: type,
    ws: *jabr.Blas3(T).Workspace,
    base: [*]T,
    ld: usize,
    m: usize,
    n: usize,
    tau: []T,
    piv: []usize,
    comptime base_idx: IndexBase,
    threads: usize,
) jabr.Error!void {
    const B = jabr.Blas3(T);
    const ops = FactorOps(T);
    const R = FactorOps(T).RealScalar;
    const Rops = FactorOps(R);
    const kdim = @min(m, n);
    var ii: usize = 0;
    while (ii < n) : (ii += 1) piv[ii] = encodeIndex(base_idx, ii);
    if (kdim == 0) return;

    const allocator = ws.allocator;
    const norms = try allocator.alloc(R, n);
    defer allocator.free(norms);
    // Norm of each column when it was last computed directly (LAPACK vn2),
    // kept unsquared like `norms`.
    const vn2 = try allocator.alloc(R, n);
    defer allocator.free(vn2);
    const lost_link = try allocator.alloc(usize, n);
    defer allocator.free(lost_link);
    @memset(lost_link, std.math.maxInt(usize));
    const nbmax: usize = @min(n, 16);
    const auxv = try allocator.alloc(T, nbmax);
    defer allocator.free(auxv);
    const Fbuf = try allocator.alloc(T, n * nbmax);
    defer allocator.free(Fbuf);
    const rowacc = try allocator.alloc(T, n);
    defer allocator.free(rowacc);
    const fbase = Fbuf.ptr;
    const ldF = n;
    const tol: R = if (@typeInfo(R) == .float)
        @sqrt(std.math.floatEps(R))
    else
        Rops.zero();

    ii = 0;
    while (ii < n) : (ii += 1) {
        const v = factColNorm(T, base, ld, 0, m, ii);
        norms[ii] = v;
        vn2[ii] = v;
    }

    const NONE = std.math.maxInt(usize);
    var offset: usize = 0;
    while (offset < kdim) {
        const N = n - offset;
        var lost_head: usize = NONE;
        var k: usize = 0;
        while (k < nbmax and lost_head == NONE and offset + k < kdim) {
            const g = offset + k;
            // Choose the pivot column among local columns k..N-1.
            var best = k;
            var bn = norms[offset + k];
            // A NaN norm never wins a comparison: seed below every real norm
            // so a NaN column in slot k does not keep the pivot.
            if (comptime @typeInfo(@TypeOf(bn)) == .float) {
                if (std.math.isNan(bn)) bn = -std.math.inf(@TypeOf(bn));
            }
            var li = k + 1;
            while (li < N) : (li += 1) {
                const ci = offset + li;
                if (Rops.gtReal(norms[ci], bn)) {
                    bn = norms[ci];
                    best = li;
                }
            }
            if (best != k) {
                factSwapCols(T, base, ld, m, offset + k, offset + best);
                const tp = piv[offset + k];
                piv[offset + k] = piv[offset + best];
                piv[offset + best] = tp;
                const tn = norms[offset + k];
                norms[offset + k] = norms[offset + best];
                norms[offset + best] = tn;
                const to2 = vn2[offset + k];
                vn2[offset + k] = vn2[offset + best];
                vn2[offset + best] = to2;
                var jj: usize = 0;
                while (jj < k) : (jj += 1) {
                    const ia = best + jj * ldF;
                    const ib = k + jj * ldF;
                    const tmp = fbase[ia];
                    fbase[ia] = fbase[ib];
                    fbase[ib] = tmp;
                }
            }

            const len = m - g;
            // Apply previously generated panel reflectors to column g.
            if (k > 0) {
                const y = base + g + g * ld;
                var j: usize = 0;
                while (j + 4 <= k) : (j += 4) {
                    const c0 = ops.neg(fbase[k + j * ldF]);
                    const c1 = ops.neg(fbase[k + (j + 1) * ldF]);
                    const c2 = ops.neg(fbase[k + (j + 2) * ldF]);
                    const c3 = ops.neg(fbase[k + (j + 3) * ldF]);
                    factAxpy4Src(T, y, base + g + (offset + j) * ld, base + g + (offset + j + 1) * ld, base + g + (offset + j + 2) * ld, base + g + (offset + j + 3) * ld, c0, c1, c2, c3, len);
                }
                while (j < k) : (j += 1) {
                    const c = fbase[k + j * ldF];
                    if (!ops.isZero(c)) {
                        factAxpy(T, y, base + g + (offset + j) * ld, ops.neg(c), len);
                    }
                }
            }

            // Generate the panel Householder reflector.
            const x = base + g + g * ld;
            const hh = householderColFast(T, x, len);
            tau[g] = hh.tau;
            const tk = hh.tau;
            x[0] = ops.one();
            const fcol = fbase + k * ldF;

            // F(k+1:N,k) = tau * v^H * A(g:m, g+1:n).
            qrFcolCompute(T, ws, base, ld, offset, g, N, k, fcol, x, len, tk, threads);
            li = 0;
            while (li <= k) : (li += 1) fcol[li] = ops.zero();

            // Incremental update of F(:,k).
            if (k > 0) {
                if (ops.isZero(tk)) {
                    var j: usize = 0;
                    while (j < k) : (j += 1) auxv[j] = ops.zero();
                } else {
                    var j: usize = 0;
                    while (j + 4 <= k) : (j += 4) {
                        const cg = offset + j;
                        const d = factDotConj4(T, x, base + g + cg * ld, base + g + (cg + 1) * ld, base + g + (cg + 2) * ld, base + g + (cg + 3) * ld, len);
                        auxv[j] = ops.neg(ops.mul(tk, d[0]));
                        auxv[j + 1] = ops.neg(ops.mul(tk, d[1]));
                        auxv[j + 2] = ops.neg(ops.mul(tk, d[2]));
                        auxv[j + 3] = ops.neg(ops.mul(tk, d[3]));
                    }
                    while (j < k) : (j += 1) {
                        const dot = factDotConj(T, x, base + g + (offset + j) * ld, len);
                        auxv[j] = ops.neg(ops.mul(tk, dot));
                    }
                }
                var j: usize = 0;
                while (j < k) : (j += 1) {
                    const c = auxv[j];
                    if (!ops.isZero(c)) {
                        factAxpy(T, fcol, fbase + j * ldF, c, N);
                    }
                }
            }

            // Update the current row of A: gather once, then contiguous
            // axpys over the F columns, and update residual column norms.
            var rowv: [65]T = undefined;
            var j: usize = 0;
            while (j <= k) : (j += 1) rowv[j] = base[g + (offset + j) * ld];
            const lenr = N - k - 1;
            if (lenr > 0) {
                li = k + 1;
                while (li < N) : (li += 1) {
                    const cg = offset + li;
                    rowacc[li - k - 1] = base[g + cg * ld];
                }
                j = 0;
                while (j + 4 <= k + 1) : (j += 4) {
                    const c0 = rowv[j];
                    const c1 = rowv[j + 1];
                    const c2 = rowv[j + 2];
                    const c3 = rowv[j + 3];
                    if (!(ops.isZero(c0) and ops.isZero(c1) and ops.isZero(c2) and ops.isZero(c3))) {
                        factAxpy4Src(T, rowacc.ptr, fbase + (k + 1) + j * ldF, fbase + (k + 1) + (j + 1) * ldF, fbase + (k + 1) + (j + 2) * ldF, fbase + (k + 1) + (j + 3) * ldF, ops.neg(c0), ops.neg(c1), ops.neg(c2), ops.neg(c3), lenr);
                    }
                }
                while (j <= k) : (j += 1) {
                    const c = rowv[j];
                    if (!ops.isZero(c)) {
                        factAxpy(T, rowacc.ptr, fbase + (k + 1) + j * ldF, ops.neg(c), lenr);
                    }
                }
                li = k + 1;
                while (li < N) : (li += 1) {
                    const cg = offset + li;
                    const aptr = base + g + cg * ld;
                    const acc = rowacc[li - k - 1];
                    aptr[0] = acc;
                    if (!Rops.isZero(norms[cg])) {
                        // LAPACK xLAQPS downdate on unsquared norms: the
                        // column is "lost" (recomputed) once cancellation
                        // would leave less than sqrt(eps) of its last
                        // computed norm squared. The ratio vn1 / vn2 (<= 1)
                        // is squared, not the norms: vn1^2 overflows past
                        // sqrt(floatMax) (1.8e19 in f32) and underflows below
                        // sqrt(floatMin), and the test then flagged every
                        // column as lost on every step (an O(m) norm
                        // recomputation and a panel break each).
                        const vn1 = norms[cg];
                        const r = Rops.div(ops.absVal(acc), vn1);
                        var temp = Rops.mul(Rops.add(Rops.one(), r), Rops.sub(Rops.one(), r));
                        if (Rops.leReal(temp, Rops.zero())) temp = Rops.zero();
                        const ratio = Rops.div(vn1, vn2[cg]);
                        const temp2 = Rops.mul(temp, Rops.mul(ratio, ratio));
                        if (Rops.leReal(temp2, tol)) {
                            lost_link[cg] = lost_head;
                            lost_head = cg;
                        } else {
                            norms[cg] = Rops.mul(vn1, Rops.sqrtVal(temp));
                        }
                    }
                }
            }
            x[0] = hh.sigma;
            k += 1;
        }

        const kb = k;
        const kend = offset + kb;
        if (kb > 0 and kend < m and kend < n) {
            const c = B.MatMut{ .ptr = base + kend + kend * ld, .rows = m - kend, .cols = n - kend, .ld = ld, .layout = .col_major };
            const aref = B.MatRef{ .ptr = base + kend + offset * ld, .rows = m - kend, .cols = kb, .ld = ld, .layout = .col_major };
            const fref = B.MatRef{ .ptr = fbase + kb, .rows = N - kb, .cols = kb, .ld = ldF, .layout = .col_major };
            try B.gemmStrided(ws, c, aref, false, false, fref, true, false, ops.neg(ops.one()), ops.one(), threads);
        }
        while (lost_head != NONE) {
            const ci = lost_head;
            lost_head = lost_link[ci];
            const v = factColNorm(T, base, ld, kend, m - kend, ci);
            norms[ci] = v;
            vn2[ci] = v;
        }
        offset = kend;
        if (kb == 0) break;
    }
}

fn qrBlocked(comptime T: type, ws: *jabr.Blas3(T).Workspace, p: [*]T, ld: usize, m: usize, n: usize, tau: []T, piv: []usize, comptime base: IndexBase, threads: usize) !void {
    const B = jabr.Blas3(T);
    const ops = FactorOps(T);
    const allocator = ws.allocator;
    const kdim = @min(m, n);
    var i: usize = 0;
    while (i < n) : (i += 1) piv[i] = encodeIndex(base, i);
    const kk = kdim;
    if (kk == 0) return;
    const nb: usize = if (T == f64)
        (if (kk <= 384) 16 else if (kk <= 768) 24 else 32)
    else if (T == f32)
        (if (kk <= 768) 16 else 32)
    else if (T == jabr.ComplexF64)
        (if (kk <= 256) 16 else if (kk <= 768) 24 else 32)
    else
        (if (kk <= 768) 16 else 24);
    const nbc = @min(nb, kk);
    const Vbuf = try allocator.alloc(T, m * nbc);
    defer allocator.free(Vbuf);
    const Tbuf = try allocator.alloc(T, nbc * nbc);
    defer allocator.free(Tbuf);
    const Wbuf = try allocator.alloc(T, nbc * n);
    defer allocator.free(Wbuf);
    const Zbuf = try allocator.alloc(T, nbc * n);
    defer allocator.free(Zbuf);
    var j: usize = 0;
    while (j < kk) {
        const j2 = @min(j + nb, kk); // exclusive
        const ib = j2 - j;
        qrPanelFast(T, p, ld, j, j, m - j, ib, tau);
        if (j2 < n) {
            const pheight = m - j;
            const ncol = n - j2;
            var z: usize = 0;
            const nz = ib * ib;
            while (z < nz) : (z += 1) Tbuf[z] = ops.zero();
            var c: usize = 0;
            while (c < ib) : (c += 1) {
                var zc: usize = 0;
                while (zc < c) : (zc += 1) Vbuf[zc + c * pheight] = ops.zero();
                Vbuf[c + c * pheight] = ops.one();
                var r = c + 1;
                while (r < pheight) : (r += 1) {
                    Vbuf[r + c * pheight] = p[(j + r) + (j + c) * ld];
                }
            }
            var d_buf: [64]T = undefined;
            i = 0;
            while (i < ib) : (i += 1) {
                const ti = tau[j + i];
                Tbuf[i + i * ib] = ti;
                if (i > 0) {
                    const vi_ptr = Vbuf.ptr + i * pheight;
                    var q: usize = 0;
                    while (q + 4 <= i) : (q += 4) {
                        const dd = factDotConj4(
                            T,
                            vi_ptr,
                            Vbuf.ptr + q * pheight,
                            Vbuf.ptr + (q + 1) * pheight,
                            Vbuf.ptr + (q + 2) * pheight,
                            Vbuf.ptr + (q + 3) * pheight,
                            pheight,
                        );
                        d_buf[q] = ops.conj(dd[0]);
                        d_buf[q + 1] = ops.conj(dd[1]);
                        d_buf[q + 2] = ops.conj(dd[2]);
                        d_buf[q + 3] = ops.conj(dd[3]);
                    }
                    while (q < i) : (q += 1) {
                        d_buf[q] = factDotConj(T, Vbuf.ptr + q * pheight, vi_ptr, pheight);
                    }
                    var r: usize = 0;
                    while (r < i) : (r += 1) {
                        var acc = ops.zero();
                        var q2 = r;
                        while (q2 < i) : (q2 += 1) {
                            acc = ops.mulAdd(Tbuf[r + q2 * ib], d_buf[q2], acc);
                        }
                        Tbuf[r + i * ib] = ops.neg(ops.mul(ti, acc));
                    }
                }
            }
            const Vref = B.MatRef{ .ptr = Vbuf.ptr, .rows = pheight, .cols = ib, .ld = pheight, .layout = .col_major };
            const Tref = B.MatRef{ .ptr = Tbuf.ptr, .rows = ib, .cols = ib, .ld = ib, .layout = .col_major };
            const Wmut = B.MatMut{ .ptr = Wbuf.ptr, .rows = ib, .cols = ncol, .ld = ib, .layout = .col_major };
            const Zmut = B.MatMut{ .ptr = Zbuf.ptr, .rows = ib, .cols = ncol, .ld = ib, .layout = .col_major };
            const Cmut = B.MatMut{ .ptr = p + j + j2 * ld, .rows = pheight, .cols = ncol, .ld = ld, .layout = .col_major };
            const Cref = Cmut.asRef();
            const Wref = Wmut.asRef();
            const Zref = Zmut.asRef();
            try B.gemmStrided(ws, Wmut, Vref, true, true, Cref, false, false, ops.one(), ops.zero(), threads);
            try B.gemmStrided(ws, Zmut, Tref, true, true, Wref, false, false, ops.one(), ops.zero(), threads);
            try B.gemmStrided(ws, Cmut, Vref, false, false, Zref, false, false, ops.neg(ops.one()), ops.one(), threads);
        }
        j = j2;
    }
}

pub fn qrFactor(
    comptime T: type,
    comptime base: IndexBase,
    ws: *jabr.Blas3(T).Workspace,
    a: jabr.Blas3(T).MatRef,
    out: jabr.Blas3(T).MatMut,
    tau: []T,
    piv: []usize,
    pivot: bool,
    threads: usize,
    info: *usize,
) jabr.Error!void {
    info.* = 0;
    try checkThreads(T, ws, threads);
    try checkInputLd(T, a);
    const m = a.rows;
    const n = a.cols;
    if (out.rows != m or out.cols != n or out.layout != .col_major or out.ld < m) return error.InvalidArgument;
    const kdim = @min(m, n);
    if (tau.len < kdim or piv.len < n) return error.DimensionMismatch;
    const ld = out.ld;
    const p = out.ptr;
    if (!(a.layout == .col_major and a.ptr == p and a.ld == ld)) {
        copyMatrixInput(T, ws, threads, p, ld, a);
    }
    if (pivot) {
        try qrPivotedFast(T, ws, p, ld, m, n, tau, piv, base, threads);
    } else {
        try qrBlocked(T, ws, p, ld, m, n, tau, piv, base, threads);
    }
}

// ---------------------------------------------------------------------------
// LDLT: unpivoted blocked and Bunch-Kaufman pivoted
// ---------------------------------------------------------------------------

/// Unblocked unpivoted LDLT of the diagonal block `lo..hi` (at most 32
/// wide). Right-looking like `cholLeaf`: each pivot column is scaled by
/// 1/d and its rank-1 update of the block's lower triangle runs as
/// vectorized axpys over contiguous column segments.
fn ldltUnpivLeaf(
    comptime T: type,
    lp: [*]T,
    ld: usize,
    dp: [*]T,
    ldD: usize,
    lo: usize,
    hi: usize,
    herm: bool,
    check: bool,
    info: *usize,
) jabr.Error!void {
    const ops = FactorOps(T);
    var wbuf: [32]T = undefined;
    std.debug.assert(hi - lo <= wbuf.len);
    var k = lo;
    while (k < hi) : (k += 1) {
        const colk = lp + k * ld;
        var d = colk[k];
        if (herm) d = ops.realScalar(d);
        // NaN pivots are singular on every path (as in Bunch-Kaufman).
        const bad = ops.isZero(d) or factIsNanScalar(T, d);
        if (bad) {
            if (info.* == 0) info.* = k + 1;
            if (check) return error.Singular;
        }
        dp[k + k * ldD] = d;
        const len = hi - k - 1;
        if (len == 0) continue;
        const tail = colk + k + 1;
        if (ops.isZero(d)) {
            @memset(tail[0..len], ops.zero());
            continue;
        }
        // w = L(:,k) * d (the unscaled column), then L(:,k) = w / d.
        @memcpy(wbuf[0..len], tail[0..len]);
        factScaleByInv(T, tail, d, len);
        var j: usize = 0;
        while (j < len) : (j += 1) {
            const l = tail[j];
            if (ops.isZero(l)) continue;
            const beta = if (herm) ops.conj(l) else l;
            const gj = k + 1 + j;
            factAxpy(T, lp + gj + gj * ld, wbuf[j..].ptr, ops.neg(beta), len - j);
        }
    }
}

/// Recursive unpivoted LDLT of the trailing block `lo..hi` of the lower
/// triangle in `lp` (as `cholRec`): factor the leading half, solve the
/// off-diagonal block against its unit L^H and 1/D, then update only the
/// lower triangle of the trailing half with one GEMMT of depth `mid - lo`
/// instead of rank-32 full-square GEMMs.
fn ldltUnpivRec(
    comptime T: type,
    ws: *jabr.Blas3(T).Workspace,
    lp: [*]T,
    ld: usize,
    dp: [*]T,
    ldD: usize,
    lo: usize,
    hi: usize,
    herm: bool,
    check: bool,
    info: *usize,
    threads: usize,
) jabr.Error!void {
    const B = jabr.Blas3(T);
    const ops = FactorOps(T);
    const len = hi - lo;
    const leaf: usize = 32;
    if (len <= leaf) return ldltUnpivLeaf(T, lp, ld, dp, ldD, lo, hi, herm, check, info);
    const mid = lo + len / 2;
    try ldltUnpivRec(T, ws, lp, ld, dp, ldD, lo, mid, herm, check, info, threads);
    const w = mid - lo;
    const rem = hi - mid;
    const upd_threads: usize = if (@as(u128, rem) * w * w / 2 < chol_serial_work) 1 else threads;
    const l11 = B.MatRef{ .ptr = lp + lo + lo * ld, .rows = w, .cols = w, .ld = ld, .layout = .col_major };
    const a21 = B.MatMut{ .ptr = lp + mid + lo * ld, .rows = rem, .cols = w, .ld = ld, .layout = .col_major };
    try B.triStrided(ws, l11, false, true, herm, true, a21, ops.one(), false, false, upd_threads);
    // Scale columns by 1/D and form W = L21 * D.
    const W = try ws.allocator.alloc(T, rem * w);
    defer ws.allocator.free(W);
    var c: usize = 0;
    while (c < w) : (c += 1) {
        const dk = dp[(lo + c) + (lo + c) * ldD];
        // Divide when 1/dk would overflow (subnormal pivot).
        const tiny = factTiny(ops.RealScalar, factAbsMax(T, dk));
        const invd = if (ops.isZero(dk) or tiny) ops.zero() else ops.div(ops.one(), dk);
        const col = lp + mid + (lo + c) * ld;
        const wcol = W.ptr + c * rem;
        var r: usize = 0;
        while (r < rem) : (r += 1) {
            const x = col[r];
            const v = if (tiny and !ops.isZero(dk)) ops.div(x, dk) else ops.mul(x, invd);
            col[r] = v;
            wcol[r] = ops.mul(v, dk);
        }
    }
    const Wref = B.MatRef{ .ptr = W.ptr, .rows = rem, .cols = w, .ld = rem, .layout = .col_major };
    const a22 = B.MatMut{ .ptr = lp + mid + mid * ld, .rows = rem, .cols = rem, .ld = ld, .layout = .col_major };
    try B.gemmtStrided(ws, a22, false, Wref, false, false, a21.asRef(), true, herm, ops.neg(ops.one()), ops.one(), upd_threads);
    try ldltUnpivRec(T, ws, lp, ld, dp, ldD, mid, hi, herm, check, info, threads);
}

fn ldltUnpivoted(
    comptime T: type,
    ws: *jabr.Blas3(T).Workspace,
    a: jabr.Blas3(T).MatRef,
    Lout: jabr.Blas3(T).MatMut,
    Dout: jabr.Blas3(T).MatMut,
    upper: bool,
    herm: bool,
    check: bool,
    threads: usize,
    info: *usize,
) jabr.Error!void {
    const ops = FactorOps(T);
    const n = a.rows;
    try checkColMajorSquare(T, Lout, n);
    try checkColMajorSquare(T, Dout, n);
    const ld = Lout.ld;
    const lp = Lout.ptr;
    const dp = Dout.ptr;
    const ldD = Dout.ld;
    @memset(Dout.ptr[0..colMajorSpan(n, n, Dout.ld)], ops.zero());
    try readSymInput(T, ws, threads, a, lp, ld, n, upper, herm, true);
    if (n == 0) return;
    try ldltUnpivRec(T, ws, lp, ld, dp, ldD, 0, n, herm, check, info, threads);
    // L has an implicit unit diagonal (the input copy already zeroed its
    // strict upper triangle, which the lower-only updates never touch); D
    // was zeroed up front and only its diagonal is written.
    var i: usize = 0;
    while (i < n) : (i += 1) lp[i + i * ld] = ops.one();
}

inline fn symGet(comptime T: type, p: [*]const T, ld: usize, i: usize, j: usize, herm: bool) T {
    const ops = FactorOps(T);
    if (i >= j) return p[i + j * ld];
    const v = p[j + i * ld];
    return if (herm) ops.conj(v) else v;
}

inline fn symSet(comptime T: type, p: [*]T, ld: usize, i: usize, j: usize, v: T, herm: bool) void {
    const ops = FactorOps(T);
    if (i >= j) {
        p[i + j * ld] = v;
    } else {
        p[j + i * ld] = if (herm) ops.conj(v) else v;
    }
}

fn symSwapLower(
    comptime T: type,
    p: [*]T,
    ld: usize,
    pos1: usize,
    pos2: usize,
    k: usize,
    n: usize,
    herm: bool,
) void {
    if (pos1 == pos2) return;
    const ops = FactorOps(T);
    var j = k;
    while (j < n) : (j += 1) {
        if (j == pos1 or j == pos2) continue;
        const a = symGet(T, p, ld, pos1, j, herm);
        const b = symGet(T, p, ld, pos2, j, herm);
        symSet(T, p, ld, pos1, j, b, herm);
        symSet(T, p, ld, pos2, j, a, herm);
    }
    const d1 = p[pos1 + pos1 * ld];
    const d2 = p[pos2 + pos2 * ld];
    p[pos1 + pos1 * ld] = d2;
    p[pos2 + pos2 * ld] = d1;
    const lo = @min(pos1, pos2);
    const hi = @max(pos1, pos2);
    const v = p[hi + lo * ld];
    p[hi + lo * ld] = if (herm) ops.conj(v) else v;
}

inline fn factAxpy2Src(
    comptime T: type,
    y: [*]T,
    x1: [*]const T,
    x2: [*]const T,
    a1: T,
    a2: T,
    n: usize,
) void {
    if (T == f32 or T == f64) {
        const vw: usize = comptime factVW(T);
        const V = @Vector(vw, T);
        const a1v: V = @splat(a1);
        const a2v: V = @splat(a2);
        var i: usize = 0;
        while (i + vw <= n) : (i += vw) {
            const p1: *align(1) const V = @ptrCast(x1 + i);
            const p2: *align(1) const V = @ptrCast(x2 + i);
            const yp: *align(1) V = @ptrCast(y + i);
            yp.* = @mulAdd(V, a1v, p1.*, @mulAdd(V, a2v, p2.*, yp.*));
        }
        while (i < n) : (i += 1) {
            y[i] = @mulAdd(T, a1, x1[i], @mulAdd(T, a2, x2[i], y[i]));
        }
    } else if (T == jabr.ComplexF64) {
        factCAxpy64(y, x1, a1, n);
        factCAxpy64(y, x2, a2, n);
    } else if (T == jabr.ComplexF32) {
        factCAxpy32(y, x1, a1, n);
        factCAxpy32(y, x2, a2, n);
    } else {
        const ops = FactorOps(T);
        var i: usize = 0;
        while (i < n) : (i += 1) {
            y[i] = ops.mulAdd(a1, x1[i], ops.mulAdd(a2, x2[i], y[i]));
        }
    }
}

// ---------------------------------------------------------------------------
// Blocked Bunch-Kaufman LDLT (lower, 1x1/2x2 pivots, Level-3 trailing update)
// ---------------------------------------------------------------------------

const LdasyfResult = struct { kb: usize, info: usize };

inline fn factCAxpy4SrcImpl(
    comptime C: type,
    comptime R: type,
    y: [*]C,
    x0: [*]const C,
    x1: [*]const C,
    x2: [*]const C,
    x3: [*]const C,
    a0: C,
    a1: C,
    a2: C,
    a3: C,
    n: usize,
) void {
    const VW = comptime factVW(R);
    const NC = VW / 2;
    const V = @Vector(VW, R);
    const signs = comptime altSigns(R, VW);
    const mask = comptime pairSwapMask(VW);
    const yp: [*]R = @ptrCast(y);
    const xps = [4][*]const R{ @ptrCast(x0), @ptrCast(x1), @ptrCast(x2), @ptrCast(x3) };
    const as = [4]C{ a0, a1, a2, a3 };
    var i: usize = 0;
    while (i + NC <= n) : (i += NC) {
        const off = 2 * i;
        var res: V = @as(*align(1) const V, @ptrCast(yp + off)).*;
        inline for (0..4) |q| {
            const av: V = @splat(as[q].re);
            const cv: V = @as(V, @splat(-as[q].im)) * signs;
            const xv: V = @as(*align(1) const V, @ptrCast(xps[q] + off)).*;
            const sw: V = @shuffle(R, xv, xv, mask);
            res = res + @mulAdd(V, av, xv, sw * cv);
        }
        @as(*align(1) V, @ptrCast(yp + off)).* = res;
    }
    while (i < n) : (i += 1) {
        var yr = yp[2 * i];
        var yi = yp[2 * i + 1];
        inline for (0..4) |q| {
            const xr = xps[q][2 * i];
            const xi = xps[q][2 * i + 1];
            yr += as[q].re * xr - as[q].im * xi;
            yi += as[q].re * xi + as[q].im * xr;
        }
        yp[2 * i] = yr;
        yp[2 * i + 1] = yi;
    }
}

inline fn factAxpy4Src(
    comptime T: type,
    y: [*]T,
    x0: [*]const T,
    x1: [*]const T,
    x2: [*]const T,
    x3: [*]const T,
    a0: T,
    a1: T,
    a2: T,
    a3: T,
    n: usize,
) void {
    const ops = FactorOps(T);
    if (T == f32 or T == f64) {
        const vw: usize = comptime factVW(T);
        const V = @Vector(vw, T);
        const a0v: V = @splat(a0);
        const a1v: V = @splat(a1);
        const a2v: V = @splat(a2);
        const a3v: V = @splat(a3);
        var i: usize = 0;
        while (i + vw <= n) : (i += vw) {
            const p0: *align(1) const V = @ptrCast(x0 + i);
            const p1: *align(1) const V = @ptrCast(x1 + i);
            const p2: *align(1) const V = @ptrCast(x2 + i);
            const p3: *align(1) const V = @ptrCast(x3 + i);
            const yp: *align(1) V = @ptrCast(y + i);
            const acc = @mulAdd(V, a0v, p0.*, @mulAdd(V, a1v, p1.*, @mulAdd(V, a2v, p2.*, @mulAdd(V, a3v, p3.*, yp.*))));
            yp.* = acc;
        }
        while (i < n) : (i += 1) {
            y[i] = @mulAdd(T, a0, x0[i], @mulAdd(T, a1, x1[i], @mulAdd(T, a2, x2[i], @mulAdd(T, a3, x3[i], y[i]))));
        }
    } else if (T == jabr.ComplexF64) {
        factCAxpy4SrcImpl(jabr.ComplexF64, f64, y, x0, x1, x2, x3, a0, a1, a2, a3, n);
    } else if (T == jabr.ComplexF32) {
        factCAxpy4SrcImpl(jabr.ComplexF32, f32, y, x0, x1, x2, x3, a0, a1, a2, a3, n);
    } else {
        var i: usize = 0;
        while (i < n) : (i += 1) {
            y[i] = ops.mulAdd(a0, x0[i], ops.mulAdd(a1, x1[i], ops.mulAdd(a2, x2[i], ops.mulAdd(a3, x3[i], y[i]))));
        }
    }
}

/// `panelWUpdate` on `nv <= 4` consecutive vectors `V` of rows (real types).
inline fn panelWUpdateRows(
    comptime T: type,
    comptime V: type,
    nv: usize,
    wdst: [*]T,
    asrc0: [*]const T,
    ld: usize,
    w: [*]const T,
    wrow: usize,
    ldw: usize,
    ncols: usize,
) void {
    const vw = @typeInfo(V).vector.len;
    std.debug.assert(nv <= 4);
    var acc: [4]V = undefined;
    inline for (0..4) |q| {
        if (q < nv) acc[q] = @as(*align(1) const V, @ptrCast(wdst + q * vw)).*;
    }
    var j: usize = 0;
    while (j + 4 <= ncols) : (j += 4) {
        const c0 = -w[wrow + j * ldw];
        const c1 = -w[wrow + (j + 1) * ldw];
        const c2 = -w[wrow + (j + 2) * ldw];
        const c3 = -w[wrow + (j + 3) * ldw];
        if (c0 == 0 and c1 == 0 and c2 == 0 and c3 == 0) continue;
        const v0: V = @splat(c0);
        const v1: V = @splat(c1);
        const v2: V = @splat(c2);
        const v3: V = @splat(c3);
        const x0 = asrc0 + j * ld;
        const x1 = asrc0 + (j + 1) * ld;
        const x2 = asrc0 + (j + 2) * ld;
        const x3 = asrc0 + (j + 3) * ld;
        inline for (0..4) |q| {
            if (q < nv) {
                const o = q * vw;
                var a = acc[q];
                a = @mulAdd(V, v3, @as(*align(1) const V, @ptrCast(x3 + o)).*, a);
                a = @mulAdd(V, v2, @as(*align(1) const V, @ptrCast(x2 + o)).*, a);
                a = @mulAdd(V, v1, @as(*align(1) const V, @ptrCast(x1 + o)).*, a);
                a = @mulAdd(V, v0, @as(*align(1) const V, @ptrCast(x0 + o)).*, a);
                acc[q] = a;
            }
        }
    }
    while (j < ncols) : (j += 1) {
        const coeff = w[wrow + j * ldw];
        if (coeff == 0) continue;
        const cv: V = @splat(-coeff);
        const x = asrc0 + j * ld;
        inline for (0..4) |q| {
            if (q < nv) acc[q] = @mulAdd(V, cv, @as(*align(1) const V, @ptrCast(x + q * vw)).*, acc[q]);
        }
    }
    inline for (0..4) |q| {
        if (q < nv) @as(*align(1) V, @ptrCast(wdst + q * vw)).* = acc[q];
    }
}

inline fn panelWUpdate(
    comptime T: type,
    wdst: [*]T,
    asrc0: [*]const T,
    ld: usize,
    w: [*]const T,
    wrow: usize,
    ldw: usize,
    ncols: usize,
    len: usize,
) void {
    const ops = FactorOps(T);
    if (T == f32 or T == f64) {
        // Register-resident form of the loops below (same per-element FMA
        // order, so the same result): each row chunk of the W column stays
        // in SIMD accumulators across all `ncols` panel columns and is stored
        // once, instead of one load/store of W per group of four columns
        // (the left-looking row-batch scheme of faer's Cholesky base case,
        // faer-rs, MIT licence).
        const vw: usize = comptime factVW(T);
        const V = @Vector(vw, T);
        var i: usize = 0;
        while (i + 4 * vw <= len) : (i += 4 * vw) panelWUpdateRows(T, V, 4, wdst + i, asrc0 + i, ld, w, wrow, ldw, ncols);
        while (i + vw <= len) : (i += vw) panelWUpdateRows(T, V, 1, wdst + i, asrc0 + i, ld, w, wrow, ldw, ncols);
        while (i < len) : (i += @min(4, len - i)) panelWUpdateRows(T, @Vector(1, T), @min(4, len - i), wdst + i, asrc0 + i, ld, w, wrow, ldw, ncols);
        return;
    }
    var j: usize = 0;
    while (j + 4 <= ncols) : (j += 4) {
        const c0 = ops.neg(w[wrow + j * ldw]);
        const c1 = ops.neg(w[wrow + (j + 1) * ldw]);
        const c2 = ops.neg(w[wrow + (j + 2) * ldw]);
        const c3 = ops.neg(w[wrow + (j + 3) * ldw]);
        if (ops.isZero(c0) and ops.isZero(c1) and ops.isZero(c2) and ops.isZero(c3)) continue;
        factAxpy4Src(T, wdst, asrc0 + j * ld, asrc0 + (j + 1) * ld, asrc0 + (j + 2) * ld, asrc0 + (j + 3) * ld, c0, c1, c2, c3, len);
    }
    while (j < ncols) : (j += 1) {
        const coeff = w[wrow + j * ldw];
        if (!ops.isZero(coeff)) {
            factAxpy(T, wdst, asrc0 + j * ld, ops.neg(coeff), len);
        }
    }
}

/// Reads the Hermitian/symmetric input `a` (triangle `upper`) into the
/// column-major lower triangle of `lp` (ld `ldL`). When `a` is `lp` itself
/// (same column-major storage, as LU/QR accept), the stored triangle is
/// mirrored in place instead of copied. Any other `a` starting at `lp`
/// (row-major, or another ld) overlaps it and is rejected.
fn readSymInput(
    comptime T: type,
    ws: *jabr.Blas3(T).Workspace,
    threads: usize,
    a: jabr.Blas3(T).MatRef,
    lp: [*]T,
    ldL: usize,
    n: usize,
    upper: bool,
    herm: bool,
    comptime zero_upper: bool,
) jabr.Error!void {
    if (n == 0) return;
    const conj_off = upper and herm;
    if (@intFromPtr(a.ptr) == @intFromPtr(lp)) {
        if (a.layout != .col_major or a.ld != ldL) return error.InvalidArgument;
        symInPlaceThreaded(T, ws, threads, lp, ldL, n, upper, herm, zero_upper);
        return;
    }
    const acol = a.layout == .col_major;
    const contiguous = (upper and !acol) or ((!upper) and acol);
    const J = SymCopyJob(T);
    var job = J{ .ap = a.ptr, .ldP = a.ld, .lp = lp, .ldL = ldL, .n = n, .herm = herm, .conj_off = conj_off, .contiguous = contiguous, .zero_upper = zero_upper };
    const nblk = (n + sym_copy_block - 1) / sym_copy_block;
    const nw = @min(@min(threads, ws.max_threads), @min(nblk, 16));
    if (nw < 2 or n * (n + 1) / 2 < sym_inplace_serial) return job.part(0, n);
    // Equal areas: with the zeroing every column writes n entries, without
    // it column j copies n - j.
    for (0..nw + 1) |k| {
        const c = symColBound(n, k, nw, false, zero_upper);
        job.bnd[k] = if (k == nw) n else @min(n, c / sym_copy_block * sym_copy_block);
    }
    job.nw = nw;
    ws.pool.run(.{ .ctx = @ptrCast(&job), .runFn = J.run }, nw);
}

/// Column boundary `k` of `nw` splitting n columns into equal work: per
/// column work growing (`grow`) or shrinking linearly with the column index,
/// or constant (`flat`).
fn symColBound(n: usize, k: usize, nw: usize, grow: bool, flat: bool) usize {
    if (k == 0) return 0;
    if (k >= nw) return n;
    const r = @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(nw));
    const f = if (flat) r else if (grow) @sqrt(r) else 1 - @sqrt(1 - r);
    const c: usize = @intFromFloat(@as(f64, @floatFromInt(n)) * f);
    return @min(n, c);
}

/// In-place `readSymInput`: mirrors the stored upper triangle into the
/// lower one (conjugated when `herm`), takes the real part of a Hermitian
/// diagonal and optionally zeroes the strict upper triangle.
/// Below this many strict-triangle entries `symInPlaceThreaded` runs
/// serially (a worker wake-up costs more than the copy).
const sym_inplace_serial: usize = 1 << 14;

fn SymInPlaceJob(comptime T: type) type {
    return struct {
        p: [*]T,
        ld: usize,
        n: usize,
        upper: bool,
        herm: bool,
        /// Phase 0 mirrors the stored upper triangle into the lower one and
        /// takes the real part of a Hermitian diagonal; phase 1 zeroes the
        /// strict upper triangle.
        phase: u1,

        /// Column boundary `k` of `nw` for per-column work growing (`grow`)
        /// or shrinking linearly with the column index: equal triangle areas.
        fn bound(n: usize, k: usize, nw: usize, grow: bool) usize {
            return symColBound(n, k, nw, grow, false);
        }

        fn run(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const self: *const @This() = @ptrCast(@alignCast(ctx));
            const ops = FactorOps(T);
            const grow = self.phase == 1;
            const j0 = bound(self.n, worker, nworkers, grow);
            const j1 = bound(self.n, worker + 1, nworkers, grow);
            var j = j0;
            while (j < j1) : (j += 1) {
                const col = self.p + j * self.ld;
                if (self.phase == 0) {
                    if (self.upper) {
                        var i: usize = j + 1;
                        while (i < self.n) : (i += 1) {
                            const v = self.p[j + i * self.ld];
                            col[i] = if (self.herm) ops.conj(v) else v;
                        }
                    }
                    if (self.herm) col[j] = ops.realScalar(col[j]);
                } else {
                    @memset(col[0..j], ops.zero());
                }
            }
        }
    };
}

/// `symInPlace` on up to `threads` workers for large matrices (each phase
/// splits columns into equal-area ranges); the result is the same.
fn symInPlaceThreaded(comptime T: type, ws: *jabr.Blas3(T).Workspace, threads: usize, p: [*]T, ld: usize, n: usize, upper: bool, herm: bool, comptime zero_upper: bool) void {
    const nw = @min(threads, ws.max_threads);
    if (nw < 2 or n * (n - 1) / 2 < sym_inplace_serial) return symInPlace(T, p, ld, n, upper, herm, zero_upper);
    const J = SymInPlaceJob(T);
    if (upper) {
        const job = J{ .p = p, .ld = ld, .n = n, .upper = upper, .herm = herm, .phase = 0 };
        ws.pool.run(.{ .ctx = @ptrCast(&job), .runFn = J.run }, nw);
    } else if (herm) {
        // Only the diagonal changes: n strided writes, not worth a wake-up.
        const ops = FactorOps(T);
        var j: usize = 0;
        while (j < n) : (j += 1) p[j + j * ld] = ops.realScalar(p[j + j * ld]);
    }
    if (zero_upper) {
        const job = J{ .p = p, .ld = ld, .n = n, .upper = upper, .herm = herm, .phase = 1 };
        ws.pool.run(.{ .ctx = @ptrCast(&job), .runFn = J.run }, nw);
    }
}

fn symInPlace(comptime T: type, p: [*]T, ld: usize, n: usize, upper: bool, herm: bool, comptime zero_upper: bool) void {
    const ops = FactorOps(T);
    var j: usize = 0;
    while (j < n) : (j += 1) {
        const col = p + j * ld;
        if (upper) {
            var i: usize = j + 1;
            while (i < n) : (i += 1) {
                const v = p[j + i * ld];
                col[i] = if (herm) ops.conj(v) else v;
            }
        }
        if (herm) col[j] = ops.realScalar(col[j]);
    }
    if (zero_upper) {
        j = 1;
        while (j < n) : (j += 1) @memset(p[j * ld .. j * ld + j], ops.zero());
    }
}

fn copySymContig(
    comptime T: type,
    ap: [*]const T,
    ldP: usize,
    lp: [*]T,
    ldL: usize,
    n: usize,
    herm: bool,
    conj_off: bool,
    comptime zero_upper: bool,
    jlo: usize,
    jhi: usize,
) void {
    const ops = FactorOps(T);
    const fast = T == f32 or T == f64 or T == jabr.ComplexF32 or T == jabr.ComplexF64;
    var j: usize = jlo;
    while (j < jhi) : (j += 1) {
        const src = ap + j * (ldP + 1);
        const dst_col = lp + j * ldL;
        if (zero_upper) @memset(dst_col[0..j], ops.zero());
        const dst = dst_col + j;
        const len = n - j;
        if (fast and !(herm and conj_off)) {
            @memcpy(dst[0..len], src[0..len]);
            if (herm) dst[0] = ops.realScalar(dst[0]);
        } else {
            var i: usize = 0;
            while (i < len) : (i += 1) {
                var x = src[i];
                if (herm) {
                    if (i == 0) x = ops.realScalar(x) else if (conj_off) x = ops.conj(x);
                }
                dst[i] = x;
            }
        }
    }
}

fn copySymStrided(
    comptime T: type,
    ap: [*]const T,
    ldP: usize,
    lp: [*]T,
    ldL: usize,
    n: usize,
    herm: bool,
    conj_off: bool,
    comptime zero_upper: bool,
    jlo: usize,
    jhi: usize,
) void {
    const ops = FactorOps(T);
    const fast = T == f32 or T == f64 or T == jabr.ComplexF32 or T == jabr.ComplexF64;
    const B: usize = if (T == jabr.ComplexF32 or T == jabr.ComplexF64) 16 else 32;
    if (fast) {
        var tmp: [B * B]T = undefined;
        const ptmp: [*]T = &tmp;
        var j0: usize = jlo;
        while (j0 < jhi) : (j0 += B) {
            const j1 = @min(jhi, j0 + B);
            var ri0: usize = j0;
            while (ri0 < n) : (ri0 += B) {
                const ri1 = @min(n, ri0 + B);
                var i = ri0;
                while (i < ri1) : (i += 1) {
                    const jend = @min(j1, i + 1);
                    const srcrow = ap + i * ldP;
                    var j = j0;
                    while (j < jend) : (j += 1) {
                        var v = srcrow[j];
                        if (herm) {
                            if (i == j) v = ops.realScalar(v) else if (conj_off) v = ops.conj(v);
                        }
                        ptmp[(i - ri0) + (j - j0) * B] = v;
                    }
                }
                var j = j0;
                while (j < j1) : (j += 1) {
                    const istart = @max(ri0, j);
                    if (istart >= ri1) continue;
                    const len = ri1 - istart;
                    const src = ptmp + (istart - ri0) + (j - j0) * B;
                    const dst = lp + istart + j * ldL;
                    var q: usize = 0;
                    while (q < len) : (q += 1) dst[q] = src[q];
                }
            }
        }
    } else {
        var j0: usize = jlo;
        while (j0 < jhi) : (j0 += B) {
            const j1 = @min(jhi, j0 + B);
            var bi0: usize = j0;
            while (bi0 < n) : (bi0 += B) {
                const bi1 = @min(n, bi0 + B);
                var j = j0;
                while (j < j1) : (j += 1) {
                    const istart = @max(bi0, j);
                    if (istart >= bi1) continue;
                    var src = ap + istart * ldP + j;
                    var dst = lp + istart + j * ldL;
                    var i = istart;
                    while (i < bi1) : (i += 1) {
                        var v = src[0];
                        if (herm) {
                            if (i == j) v = ops.realScalar(v) else if (conj_off) v = ops.conj(v);
                        }
                        dst[0] = v;
                        src += ldP;
                        dst += 1;
                    }
                }
            }
        }
    }
    if (zero_upper) {
        var j: usize = jlo;
        while (j < jhi) : (j += 1) {
            @memset(lp[j * ldL .. j * ldL + j], ops.zero());
        }
    }
}

/// Column-range share of a non-aliased `readSymInput` copy.
fn SymCopyJob(comptime T: type) type {
    return struct {
        const Self = @This();
        ap: [*]const T,
        ldP: usize,
        lp: [*]T,
        ldL: usize,
        n: usize,
        herm: bool,
        conj_off: bool,
        contiguous: bool,
        zero_upper: bool,
        /// Share boundaries (multiples of `sym_copy_block`, last = n);
        /// `nw` shares.
        bnd: [17]usize = undefined,
        nw: usize = 0,

        /// Runs every planned share congruent to `worker` (the pool may run
        /// fewer shares than requested).
        fn run(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const self: *const Self = @ptrCast(@alignCast(ctx));
            var k = worker;
            while (k < self.nw) : (k += nworkers) self.part(self.bnd[k], self.bnd[k + 1]);
        }

        fn part(self: *const Self, jlo: usize, jhi: usize) void {
            if (jlo >= jhi) return;
            if (self.zero_upper) {
                if (self.contiguous) copySymContig(T, self.ap, self.ldP, self.lp, self.ldL, self.n, self.herm, self.conj_off, true, jlo, jhi) else copySymStrided(T, self.ap, self.ldP, self.lp, self.ldL, self.n, self.herm, self.conj_off, true, jlo, jhi);
            } else {
                if (self.contiguous) copySymContig(T, self.ap, self.ldP, self.lp, self.ldL, self.n, self.herm, self.conj_off, false, jlo, jhi) else copySymStrided(T, self.ap, self.ldP, self.lp, self.ldL, self.n, self.herm, self.conj_off, false, jlo, jhi);
            }
        }
    };
}

/// Moves the columns of the column-major m x n matrix at `p` (leading
/// dimension `ld >= m`) in place to leading dimension m, e.g. to make a
/// factor computed in padded storage tight. Large matrices split the columns
/// over up to `threads` workers: the few columns of each share whose source
/// a later share's destinations overlap are staged first (one pool run),
/// then every share moves its columns left to right (a second run).
pub fn compactColumns(comptime T: type, ws: *jabr.Blas3(T).Workspace, p: [*]T, m: usize, n: usize, ld: usize, threads: usize) jabr.Error!void {
    try checkThreads(T, ws, threads);
    if (ld < m) return error.InvalidArgument;
    if (ld == m or n < 2 or m == 0) return;
    const nw = @min(@min(threads, ws.max_threads), @min(n / 32, 16));
    if (nw < 2 or m * n < sym_inplace_serial) {
        var j: usize = 1;
        while (j < n) : (j += 1) std.mem.copyForwards(T, p[j * m ..][0..m], p[j * ld ..][0..m]);
        return;
    }
    const J = CompactJob(T);
    var job = J{ .p = p, .m = m, .ld = ld };
    job.c[0] = 1;
    for (1..nw) |k| job.c[k] = 1 + (n - 1) * k / nw;
    job.c[nw] = n;
    // Share k stages columns [s[k], c[k+1]): those whose source reaches past
    // the next share's first destination.
    var total: usize = 0;
    for (0..nw) |k| {
        const c1 = job.c[k + 1];
        var sk = c1;
        if (k + 1 < nw) {
            const lim = c1 * m; // first destination element of share k+1
            sk = @min(c1, @max(job.c[k], (lim - m) / ld + 1));
        }
        job.s[k] = sk;
        job.off[k] = total;
        total += (c1 - sk) * m;
    }
    const tmp = try ws.allocator.alloc(T, @max(total, 1));
    defer ws.allocator.free(tmp);
    job.tmp = tmp.ptr;
    job.nw = nw;
    job.phase = 0;
    ws.pool.run(.{ .ctx = @ptrCast(&job), .runFn = J.run }, nw);
    job.phase = 1;
    ws.pool.run(.{ .ctx = @ptrCast(&job), .runFn = J.run }, nw);
}

fn CompactJob(comptime T: type) type {
    return struct {
        const Self = @This();
        p: [*]T,
        m: usize,
        ld: usize,
        tmp: [*]T = undefined,
        phase: u1 = 0,
        c: [17]usize = undefined,
        s: [16]usize = undefined,
        off: [16]usize = undefined,
        nw: usize = 0,

        /// Runs every planned share congruent to `worker` (the pool may run
        /// fewer shares than requested; shares are order independent).
        fn run(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const self: *const Self = @ptrCast(@alignCast(ctx));
            var k = worker;
            while (k < self.nw) : (k += nworkers) self.share(k);
        }

        fn share(self: *const Self, worker: usize) void {
            const m = self.m;
            const c0 = self.c[worker];
            const c1 = self.c[worker + 1];
            const sk = self.s[worker];
            const t = self.tmp + self.off[worker];
            if (self.phase == 0) {
                var j = sk;
                while (j < c1) : (j += 1) @memcpy(t[(j - sk) * m ..][0..m], self.p[j * self.ld ..][0..m]);
                return;
            }
            var j = c0;
            while (j < sk) : (j += 1) std.mem.copyForwards(T, self.p[j * m ..][0..m], self.p[j * self.ld ..][0..m]);
            while (j < c1) : (j += 1) @memcpy(self.p[j * m ..][0..m], t[(j - sk) * m ..][0..m]);
        }
    };
}

/// Result of `symmetryCheck`.
pub const Symmetry = struct { herm: bool, sym: bool };

/// Whether the square `a` is Hermitian (`herm`) and whether it is symmetric
/// (`sym`) by value: every strictly lower entry equals the conjugated
/// (`herm`) or plain (`sym`) mirrored entry, a NaN matching a NaN, and for
/// `herm` of a complex matrix every diagonal entry is real or NaN. For real
/// matrices both answers agree. The layout does not matter (a transpose is
/// Hermitian or symmetric exactly when the matrix is). Columns are checked
/// on up to `threads` workers, which stop early once both answers are no.
/// With `out` (column-major n x n, not overlapping `a`), the same pass also
/// copies the diagonal and strict lower triangle of `a` read column-major
/// into it (complete when either answer is yes; the strict upper triangle
/// of `out` is not written), so a factorization can then run in place.
pub fn symmetryCheck(comptime T: type, ws: *jabr.Blas3(T).Workspace, a: jabr.Blas3(T).MatRef, out: ?jabr.Blas3(T).MatMut, threads: usize) jabr.Error!Symmetry {
    try checkThreads(T, ws, threads);
    try checkInputLd(T, a);
    if (a.rows != a.cols) return error.DimensionMismatch;
    const n = a.rows;
    const J = SymCheckJob(T);
    var job = J{ .p = a.ptr, .ld = a.ld, .n = n };
    if (out) |o| {
        if (o.layout != .col_major or o.rows != n or o.cols != n or o.ld < @max(n, 1)) return error.InvalidArgument;
        if (n > 0) {
            const a0 = @intFromPtr(a.ptr);
            const a1 = a0 + colMajorSpan(n, n, a.ld) * @sizeOf(T);
            const o0 = @intFromPtr(o.ptr);
            const o1 = o0 + colMajorSpan(n, n, o.ld) * @sizeOf(T);
            if (a0 < o1 and o0 < a1) return error.InvalidArgument;
        }
        job.out = o.ptr;
        job.ldo = o.ld;
    }
    const nw = @min(@min(threads, ws.max_threads), @min(@max(n / 64, 1), 16));
    if (nw < 2 or n * (n - 1) / 2 < sym_inplace_serial) {
        job.part(0, n);
    } else {
        for (0..nw + 1) |k| job.bnd[k] = if (k == nw) n else symColBound(n, k, nw, false, false) / 32 * 32;
        job.nw = nw;
        ws.pool.run(.{ .ctx = @ptrCast(&job), .runFn = J.run }, nw);
    }
    return .{ .herm = job.herm.load(.acquire), .sym = job.sym.load(.acquire) };
}

fn SymCheckJob(comptime T: type) type {
    return struct {
        const Self = @This();
        const cplx = @typeInfo(T) != .float;
        p: [*]const T,
        ld: usize,
        n: usize,
        out: ?[*]T = null,
        ldo: usize = 0,
        herm: std.atomic.Value(bool) = .init(true),
        sym: std.atomic.Value(bool) = .init(true),
        bnd: [17]usize = undefined,
        nw: usize = 0,

        /// Runs every planned share congruent to `worker` (the pool may run
        /// fewer shares than requested).
        fn run(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const self: *Self = @ptrCast(@alignCast(@constCast(ctx)));
            var k = worker;
            while (k < self.nw) : (k += nworkers) self.part(self.bnd[k], self.bnd[k + 1]);
        }

        inline fn isNan(x: T) bool {
            if (comptime cplx) return std.math.isNan(x.re) or std.math.isNan(x.im);
            return std.math.isNan(x);
        }

        inline fn same(x: T, y: T) bool {
            if (comptime cplx) return (x.re == y.re and x.im == y.im) or (isNan(x) and isNan(y));
            return x == y or (isNan(x) and isNan(y));
        }

        /// Block-column range [jlo, jhi) (block edges at multiples of
        /// `blk`): each lower block is compared with its mirrored upper
        /// block while both sit in L1, instead of walking rows of A.
        fn part(self: *Self, jlo: usize, jhi: usize) void {
            const blk: usize = 32;
            const n = self.n;
            const ld = self.ld;
            const p = self.p;
            var herm = self.herm.load(.monotonic);
            var sym = self.sym.load(.monotonic);
            var jb = jlo;
            while (jb < jhi and (herm or sym)) : (jb += blk) {
                const je = @min(jhi, jb + blk);
                if (comptime cplx) {
                    var j = jb;
                    while (j < je) : (j += 1) {
                        const d = p[j + j * ld];
                        if (!(d.im == 0 or isNan(d))) herm = false;
                    }
                }
                if (self.out) |o| {
                    var j = jb;
                    while (j < je) : (j += 1) o[j + j * self.ldo] = p[j + j * ld];
                }
                var ib = jb;
                while (ib < n and (herm or sym)) : (ib += blk) {
                    const ie = @min(n, ib + blk);
                    var j = jb;
                    while (j < je) : (j += 1) {
                        const col = p + j * ld;
                        var i = @max(ib, j + 1);
                        while (i < ie) : (i += 1) {
                            const l = col[i];
                            const u = p[j + i * ld];
                            if (self.out) |o| o[i + j * self.ldo] = l;
                            if (comptime cplx) {
                                herm = herm and same(l, .{ .re = u.re, .im = -u.im });
                                sym = sym and same(l, u);
                            } else {
                                sym = sym and same(l, u);
                            }
                        }
                    }
                    if (comptime !cplx) herm = sym;
                }
                if (!herm) self.herm.store(false, .monotonic);
                if (!sym) self.sym.store(false, .monotonic);
                herm = herm and self.herm.load(.monotonic);
                sym = sym and self.sym.load(.monotonic);
            }
            if (!herm) self.herm.store(false, .release);
            if (!sym) self.sym.store(false, .release);
        }
    };
}

/// Column share boundaries are multiples of this (the strided copy's block).
const sym_copy_block: usize = 32;

fn ldasyfLower(
    comptime T: type,
    lp: [*]T,
    ld: usize,
    k0: usize,
    n: usize,
    nb: usize,
    wp: [*]T,
    ldw: usize,
    ipiv: []isize,
    herm: bool,
) LdasyfResult {
    const ops = FactorOps(T);
    const R = ops.RealScalar;
    const Rops = FactorOps(R);
    const nsub = n - k0;
    const alpha = bkAlpha(R);
    var info: usize = 0;
    var k: usize = 0;
    var j: usize = 0;
    while (k < nsub and !(k >= nb - 1 and nb < nsub)) {
        const wcol = wp + k * ldw;
        // Copy the lower triangle of column k into W(:, k) and update it
        // against the previously computed panel columns.
        var i = k;
        while (i < nsub) : (i += 1) {
            var v = lp[(k0 + i) + (k0 + k) * ld];
            if (herm and i == k) v = ops.realScalar(v);
            wcol[i] = v;
        }
        if (k > 0) {
            panelWUpdate(T, wcol + k, lp + (k0 + k) + k0 * ld, ld, wp, k, ldw, k, nsub - k);
        }
        if (herm) wcol[k] = ops.realScalar(wcol[k]);

        var kstep: usize = 1;
        const absakk = factAbs1(T, wcol[k]);
        var imax = k;
        var colmax = Rops.zero();
        i = k + 1;
        while (i < nsub) : (i += 1) {
            const t = factAbs1(T, wcol[i]);
            if (Rops.gtReal(t, colmax)) {
                colmax = t;
                imax = i;
            }
        }
        var kp = k;
        var nonzero = true;
        const wcol1 = wp + (k + 1) * ldw;
        // As LAPACK xLASYF: a zero column or a NaN diagonal is a singular
        // pivot (a NaN would otherwise be taken as a 1x1 pivot unflagged).
        if ((Rops.isZero(absakk) and Rops.isZero(colmax)) or factIsNan(ops.RealScalar, absakk)) {
            nonzero = false;
            if (info == 0) info = k + 1;
            i = k;
            while (i < nsub) : (i += 1) {
                lp[(k0 + i) + (k0 + k) * ld] = wcol[i];
            }
        } else if (!Rops.isZero(absakk) and Rops.geReal(absakk, Rops.mul(alpha, colmax))) {
            kp = k;
        } else {
            // Copy/update column imax into W(:, k+1).
            i = k;
            while (i < imax) : (i += 1) {
                var v = lp[(k0 + imax) + (k0 + i) * ld];
                if (herm) v = ops.conj(v);
                wcol1[i] = v;
            }
            i = imax;
            while (i < nsub) : (i += 1) {
                var v = lp[(k0 + i) + (k0 + imax) * ld];
                if (herm and i == imax) v = ops.realScalar(v);
                wcol1[i] = v;
            }
            if (k > 0) {
                panelWUpdate(T, wcol1 + k, lp + (k0 + k) + k0 * ld, ld, wp, imax, ldw, k, nsub - k);
            }
            if (herm) wcol1[imax] = ops.realScalar(wcol1[imax]);
            var rowmax = Rops.zero();
            i = k;
            while (i < nsub) : (i += 1) {
                if (i == imax) continue;
                const t = factAbs1(T, wcol1[i]);
                if (Rops.gtReal(t, rowmax)) rowmax = t;
            }
            // A zero diagonal with a nonzero column is never a 1x1 pivot,
            // even when the right-hand side underflows to 0.
            if (!Rops.isZero(absakk) and Rops.geReal(absakk, Rops.mul(Rops.mul(alpha, colmax), Rops.div(colmax, rowmax)))) {
                kp = k;
            } else if (Rops.geReal(factAbs1(T, wcol1[imax]), Rops.mul(alpha, rowmax))) {
                kp = imax;
                i = k;
                while (i < nsub) : (i += 1) wcol[i] = wcol1[i];
            } else {
                kp = imax;
                kstep = 2;
            }
        }

        const kk = k + kstep - 1;
        if (nonzero and kp != kk) {
            var dv = lp[(k0 + kk) + (k0 + kk) * ld];
            if (herm) dv = ops.realScalar(dv);
            lp[(k0 + kp) + (k0 + kp) * ld] = dv;
            i = kk + 1;
            while (i < kp) : (i += 1) {
                var v = lp[(k0 + i) + (k0 + kk) * ld];
                if (herm) v = ops.conj(v);
                lp[(k0 + kp) + (k0 + i) * ld] = v;
            }
            i = kp + 1;
            while (i < nsub) : (i += 1) {
                const v = lp[(k0 + i) + (k0 + kk) * ld];
                lp[(k0 + i) + (k0 + kp) * ld] = v;
            }
            j = 0;
            while (j < k) : (j += 1) {
                const a = lp[(k0 + kk) + (k0 + j) * ld];
                const b = lp[(k0 + kp) + (k0 + j) * ld];
                lp[(k0 + kk) + (k0 + j) * ld] = b;
                lp[(k0 + kp) + (k0 + j) * ld] = a;
            }
            j = 0;
            while (j <= kk) : (j += 1) {
                const a = wp[kk + j * ldw];
                const b = wp[kp + j * ldw];
                wp[kk + j * ldw] = b;
                wp[kp + j * ldw] = a;
            }
        }

        if (nonzero) {
            if (kstep == 1) {
                i = k;
                while (i < nsub) : (i += 1) {
                    var v = wcol[i];
                    if (herm and i == k) v = ops.realScalar(v);
                    lp[(k0 + i) + (k0 + k) * ld] = v;
                }
                if (k + 1 < nsub) {
                    var d = lp[(k0 + k) + (k0 + k) * ld];
                    if (herm) d = ops.realScalar(d);
                    if (!ops.isZero(d)) {
                        factScaleByInv(T, lp + (k0 + k + 1) + (k0 + k) * ld, d, nsub - k - 1);
                    } else if (info == 0) {
                        info = k + 1; // never silently keep a zero pivot
                    }
                    if (herm) {
                        i = k + 1;
                        while (i < nsub) : (i += 1) wcol[i] = ops.conj(wcol[i]);
                    }
                }
            } else {
                if (k + 2 < nsub and factTiny(R, factAbsMax(T, wcol[k + 1]))) {
                    // 1/d21 would overflow for a subnormal d21: use the
                    // division form (no reciprocal).
                    const d21 = wcol[k + 1];
                    if (herm) {
                        const d11 = ops.div(wcol1[k + 1], d21);
                        const d22 = ops.div(wcol[k], ops.conj(d21));
                        const tden = Rops.sub(ops.realVal(ops.mul(d11, d22)), Rops.one());
                        const t = ops.fromReal(Rops.div(Rops.one(), tden));
                        const cd21 = ops.conj(d21);
                        j = k + 2;
                        while (j < nsub) : (j += 1) {
                            const w1 = wcol[j];
                            const w2 = wcol1[j];
                            lp[(k0 + j) + (k0 + k) * ld] = ops.mul(t, ops.div(ops.sub(ops.mul(d11, w1), w2), cd21));
                            lp[(k0 + j) + (k0 + k + 1) * ld] = ops.mul(t, ops.div(ops.sub(ops.mul(d22, w2), w1), d21));
                        }
                    } else {
                        const d11 = ops.div(wcol1[k + 1], d21);
                        const d22 = ops.div(wcol[k], d21);
                        const t = ops.div(ops.one(), ops.sub(ops.mul(d11, d22), ops.one()));
                        j = k + 2;
                        while (j < nsub) : (j += 1) {
                            const w1 = wcol[j];
                            const w2 = wcol1[j];
                            lp[(k0 + j) + (k0 + k) * ld] = ops.mul(t, ops.div(ops.sub(ops.mul(d11, w1), w2), d21));
                            lp[(k0 + j) + (k0 + k + 1) * ld] = ops.mul(t, ops.div(ops.sub(ops.mul(d22, w2), w1), d21));
                        }
                    }
                } else if (k + 2 < nsub) {
                    const d21 = wcol[k + 1];
                    const invd21 = ops.div(ops.one(), d21);
                    if (herm) {
                        const invcd21 = ops.conj(invd21);
                        const d11 = ops.mul(wcol1[k + 1], invd21);
                        const d22 = ops.mul(wcol[k], invcd21);
                        const tden = Rops.sub(ops.realVal(ops.mul(d11, d22)), Rops.one());
                        const t = ops.fromReal(Rops.div(Rops.one(), tden));
                        const a1 = ops.mul(t, invcd21);
                        const a2 = ops.mul(t, invd21);
                        j = k + 2;
                        while (j < nsub) : (j += 1) {
                            const w1 = wcol[j];
                            const w2 = wcol1[j];
                            lp[(k0 + j) + (k0 + k) * ld] = ops.mul(a1, ops.sub(ops.mul(d11, w1), w2));
                            lp[(k0 + j) + (k0 + k + 1) * ld] = ops.mul(a2, ops.sub(ops.mul(d22, w2), w1));
                        }
                    } else {
                        const d11 = ops.mul(wcol1[k + 1], invd21);
                        const d22 = ops.mul(wcol[k], invd21);
                        const t = ops.div(ops.one(), ops.sub(ops.mul(d11, d22), ops.one()));
                        const a1 = ops.mul(t, invd21);
                        j = k + 2;
                        while (j < nsub) : (j += 1) {
                            const w1 = wcol[j];
                            const w2 = wcol1[j];
                            lp[(k0 + j) + (k0 + k) * ld] = ops.mul(a1, ops.sub(ops.mul(d11, w1), w2));
                            lp[(k0 + j) + (k0 + k + 1) * ld] = ops.mul(a1, ops.sub(ops.mul(d22, w2), w1));
                        }
                    }
                }
                var vkk = wcol[k];
                var vkk1 = wcol1[k + 1];
                if (herm) {
                    vkk = ops.realScalar(vkk);
                    vkk1 = ops.realScalar(vkk1);
                }
                lp[(k0 + k) + (k0 + k) * ld] = vkk;
                lp[(k0 + k + 1) + (k0 + k) * ld] = wcol[k + 1];
                lp[(k0 + k + 1) + (k0 + k + 1) * ld] = vkk1;
                if (herm) {
                    i = k + 1;
                    while (i < nsub) : (i += 1) wcol[i] = ops.conj(wcol[i]);
                    i = k + 2;
                    while (i < nsub) : (i += 1) wcol1[i] = ops.conj(wcol1[i]);
                }
            }
        }

        if (kstep == 1) {
            ipiv[k0 + k] = @intCast(k0 + kp);
        } else {
            const v: isize = -@as(isize, @intCast(k0 + kp + 1));
            ipiv[k0 + k] = v;
            ipiv[k0 + k + 1] = v;
        }
        k += kstep;
    }
    return .{ .kb = k, .info = info };
}

fn ldasyfUndoLower(
    comptime T: type,
    lp: [*]T,
    ld: usize,
    k0: usize,
    kb: usize,
    ipiv: []const isize,
) void {
    if (kb < 2) return;
    var j: usize = kb;
    while (j >= 2) {
        const jj = j;
        const ip = ipiv[k0 + jj - 1];
        var jp: usize = 0;
        var j2: usize = 0;
        if (ip < 0) {
            jp = @intCast(-ip - 1);
            j2 = if (jj >= 2) jj - 2 else 0;
        } else {
            jp = @intCast(ip);
            j2 = jj - 1;
        }
        const row_cur = k0 + jj - 1;
        if (jp != row_cur and j2 >= 1) {
            const col_end = k0 + j2;
            var col = k0;
            while (col < col_end) : (col += 1) {
                const ia = jp + col * ld;
                const ib = row_cur + col * ld;
                const tmp = lp[ia];
                lp[ia] = lp[ib];
                lp[ib] = tmp;
            }
        }
        if (j2 <= 1) break;
        j = j2;
    }
}

fn ldltPivotedBlockedCore(
    comptime T: type,
    comptime compact: bool,
    ws: *jabr.Blas3(T).Workspace,
    a: jabr.Blas3(T).MatRef,
    Lout: jabr.Blas3(T).MatMut,
    Dout: ?jabr.Blas3(T).MatMut,
    ddiag_in: ?[*]T,
    dsub_in: ?[*]T,
    perm_out: []usize,
    block2: []u8,
    upper: bool,
    herm: bool,
    check: bool,
    threads: usize,
    info: *usize,
) jabr.Error!void {
    const B = jabr.Blas3(T);
    const ops = FactorOps(T);
    const n = a.rows;
    try checkColMajorSquare(T, Lout, n);
    if (!compact) try checkColMajorSquare(T, Dout.?, n);
    if (perm_out.len < n or block2.len < n) return error.DimensionMismatch;
    const ldL = Lout.ld;
    const ldD: usize = if (compact) 0 else Dout.?.ld;
    const Lp = Lout.ptr;
    const Dp: [*]T = if (compact) undefined else Dout.?.ptr;
    const ddiag: [*]T = if (compact) ddiag_in.? else undefined;
    const dsub: [*]T = if (compact) dsub_in.? else undefined;
    info.* = 0;
    @memset(block2[0..n], 0);
    if (compact) {
        @memset(ddiag[0..n], ops.zero());
        @memset(dsub[0..n], ops.zero());
    }
    try readSymInput(T, ws, threads, a, Lp, ldL, n, upper, herm, false);
    if (n == 0) return;

    const allocator = ws.allocator;
    const nb: usize = @min(n, 32);
    const ipiv = try allocator.alloc(isize, n);
    defer allocator.free(ipiv);
    @memset(ipiv, 0);
    // Dense mode reuses D as the panel-update workspace (D is zeroed again
    // before extraction) when the panel fits inside its n columns; compact
    // mode has no dense D and allocates a small cache-line-padded workspace.
    // ldasyfLower can touch W column k+1 for k up to the panel width (e.g. a
    // NaN diagonal in the last column), so W needs nb+1 columns.
    const pad: usize = if (T == f64)
        8
    else if (T == f32)
        16
    else if (T == jabr.ComplexF64)
        4
    else if (T == jabr.ComplexF32)
        8
    else
        0;
    var wbuf: []T = &.{};
    defer if (wbuf.len > 0) allocator.free(wbuf);
    const wp: [*]T = if (compact) blk: {
        wbuf = try allocator.alloc(T, (n + pad) * (nb + 1));
        break :blk wbuf.ptr;
    } else if (nb < n) Dout.?.ptr else blk: {
        wbuf = try allocator.alloc(T, n * (nb + 1));
        break :blk wbuf.ptr;
    };
    const ldw: usize = if (compact) n + pad else if (nb < n) ldD else n;
    var k0: usize = 0;
    while (k0 < n) {
        const pr = ldasyfLower(T, Lp, ldL, k0, n, nb, wp, ldw, ipiv, herm);
        const kb = pr.kb;
        if (info.* == 0 and pr.info != 0) {
            info.* = k0 + pr.info;
            if (check) {
                if (!compact) @memset(Dp[0..colMajorSpan(n, n, ldD)], ops.zero());
                return error.Singular;
            }
        }
        const kend = k0 + kb;
        if (kend < n) {
            const m = n - kend;
            const a22 = B.MatMut{ .ptr = Lp + kend + kend * ldL, .rows = m, .cols = m, .ld = ldL, .layout = .col_major };
            const l21 = B.MatRef{ .ptr = Lp + kend + k0 * ldL, .rows = m, .cols = kb, .ld = ldL, .layout = .col_major };
            const w21 = B.MatRef{ .ptr = wp + kb, .rows = m, .cols = kb, .ld = ldw, .layout = .col_major };
            try B.gemmtStrided(ws, a22, false, l21, false, false, w21, true, false, ops.neg(ops.one()), ops.one(), threads);
        }
        ldasyfUndoLower(T, Lp, ldL, k0, kb, ipiv);
        k0 = kend;
    }
    if (!compact) @memset(Dp[0..colMajorSpan(n, n, ldD)], ops.zero());

    // Extract D from the raw lower storage.
    var i: usize = 0;
    while (i < n) {
        if (ipiv[i] < 0) {
            block2[i] = 1;
            var av = Lp[i + i * ldL];
            var cv = Lp[(i + 1) + (i + 1) * ldL];
            const ev = Lp[(i + 1) + i * ldL];
            if (herm) {
                av = ops.realScalar(av);
                cv = ops.realScalar(cv);
            }
            if (compact) {
                ddiag[i] = av;
                ddiag[i + 1] = cv;
                dsub[i] = ev;
                dsub[i + 1] = ops.zero();
            } else {
                Dp[i + i * ldD] = av;
                Dp[(i + 1) + (i + 1) * ldD] = cv;
                Dp[(i + 1) + i * ldD] = ev;
                Dp[i + (i + 1) * ldD] = if (herm) ops.conj(ev) else ev;
            }
            Lp[(i + 1) + i * ldL] = ops.zero();
            i += 2;
        } else {
            var v = Lp[i + i * ldL];
            if (herm) v = ops.realScalar(v);
            if (compact) {
                ddiag[i] = v;
                dsub[i] = ops.zero();
            } else {
                Dp[i + i * ldD] = v;
            }
            i += 1;
        }
    }

    // Collect the effective row interchanges once, then convert each raw
    // column to explicit L in a cache-resident pass.
    const sw1 = try allocator.alloc(usize, n);
    defer allocator.free(sw1);
    const sw2 = try allocator.alloc(usize, n);
    defer allocator.free(sw2);
    const sws = try allocator.alloc(usize, n);
    defer allocator.free(sws);
    var ns: usize = 0;
    var step: usize = 0;
    while (step < n) {
        const ip = ipiv[step];
        if (ip >= 0) {
            const pvt: usize = @intCast(ip);
            if (pvt != step) {
                sw1[ns] = step;
                sw2[ns] = pvt;
                sws[ns] = step;
                ns += 1;
            }
            step += 1;
        } else {
            const ix = step + 1;
            const kp: usize = @intCast(-ip - 1);
            if (kp != ix) {
                sw1[ns] = ix;
                sw2[ns] = kp;
                sws[ns] = step;
                ns += 1;
            }
            step += 2;
        }
    }
    var col: usize = 0;
    var start_idx: usize = 0;
    while (col < n) : (col += 1) {
        while (start_idx < ns and sws[start_idx] <= col) : (start_idx += 1) {}
        const colp = Lp + col * ldL;
        // Interchanges with pivot column after `col` only touch rows
        // strictly below the diagonal, so the swaps can run in place on the
        // cache-resident column after finishing the upper part and diagonal.
        @memset(colp[0..col], ops.zero());
        colp[col] = ops.one();
        var t = start_idx;
        while (t < ns) : (t += 1) {
            const r1 = sw1[t];
            const r2 = sw2[t];
            const tmp = colp[r1];
            colp[r1] = colp[r2];
            colp[r2] = tmp;
        }
    }

    // Permutation (A[perm, perm] = L D L^H).
    i = 0;
    while (i < n) : (i += 1) perm_out[i] = i;
    i = 0;
    while (i < n) {
        const ip = ipiv[i];
        if (ip >= 0) {
            const pvt: usize = @intCast(ip);
            const tmp = perm_out[i];
            perm_out[i] = perm_out[pvt];
            perm_out[pvt] = tmp;
            i += 1;
        } else {
            const kp: usize = @intCast(-ip - 1);
            const tmp = perm_out[i + 1];
            perm_out[i + 1] = perm_out[kp];
            perm_out[kp] = tmp;
            i += 2;
        }
    }
}

fn ldltPivotedBlocked(
    comptime T: type,
    ws: *jabr.Blas3(T).Workspace,
    a: jabr.Blas3(T).MatRef,
    Lout: jabr.Blas3(T).MatMut,
    Dout: jabr.Blas3(T).MatMut,
    perm_out: []usize,
    block2: []u8,
    upper: bool,
    herm: bool,
    check: bool,
    threads: usize,
    info: *usize,
) jabr.Error!void {
    return ldltPivotedBlockedCore(
        T,
        false,
        ws,
        a,
        Lout,
        Dout,
        null,
        null,
        perm_out,
        block2,
        upper,
        herm,
        check,
        threads,
        info,
    );
}

fn ldltPivotedBlockedCompact(
    comptime T: type,
    ws: *jabr.Blas3(T).Workspace,
    a: jabr.Blas3(T).MatRef,
    Lout: jabr.Blas3(T).MatMut,
    ddiag: []T,
    dsub: []T,
    perm_out: []usize,
    block2: []u8,
    upper: bool,
    herm: bool,
    check: bool,
    threads: usize,
    info: *usize,
) jabr.Error!void {
    const n = a.rows;
    if (ddiag.len < n or dsub.len < n) return error.DimensionMismatch;
    return ldltPivotedBlockedCore(
        T,
        true,
        ws,
        a,
        Lout,
        null,
        ddiag.ptr,
        dsub.ptr,
        perm_out,
        block2,
        upper,
        herm,
        check,
        threads,
        info,
    );
}

/// Unblocked Bunch-Kaufman LDL^T for the scalar types without a blocked
/// kernel. `compact` writes D straight into `ddiag`/`dsub` (same layout as
/// `ldltFactorCompact`) instead of a dense n x n `Dout`, so the compact entry
/// point needs no O(n^2) scratch. On a `check` error the compact D outputs are
/// zeroed, matching the dense path (whose D is zeroed up front).
fn ldltPivoted(
    comptime T: type,
    comptime compact: bool,
    ws: *jabr.Blas3(T).Workspace,
    a: jabr.Blas3(T).MatRef,
    Lout: jabr.Blas3(T).MatMut,
    Dout: ?jabr.Blas3(T).MatMut,
    ddiag: ?[*]T,
    dsub: ?[*]T,
    perm_out: []usize,
    block2: []u8,
    upper: bool,
    herm: bool,
    check: bool,
    threads: usize,
    info: *usize,
) jabr.Error!void {
    if (compact) {
        const n = a.rows;
        const zero = FactorOps(T).zero();
        @memset(ddiag.?[0..n], zero);
        @memset(dsub.?[0..n], zero);
        ldltPivotedImpl(T, compact, ws, a, Lout, Dout, ddiag, dsub, perm_out, block2, upper, herm, check, threads, info) catch |e| {
            @memset(ddiag.?[0..n], zero);
            @memset(dsub.?[0..n], zero);
            return e;
        };
    } else {
        try ldltPivotedImpl(T, compact, ws, a, Lout, Dout, ddiag, dsub, perm_out, block2, upper, herm, check, threads, info);
    }
}

fn ldltPivotedImpl(
    comptime T: type,
    comptime compact: bool,
    ws: *jabr.Blas3(T).Workspace,
    a: jabr.Blas3(T).MatRef,
    Lout: jabr.Blas3(T).MatMut,
    Dout: ?jabr.Blas3(T).MatMut,
    ddiag_in: ?[*]T,
    dsub_in: ?[*]T,
    perm_out: []usize,
    block2: []u8,
    upper: bool,
    herm: bool,
    check: bool,
    threads: usize,
    info: *usize,
) jabr.Error!void {
    const ops = FactorOps(T);
    const Rops = FactorOps(ops.RealScalar);
    const n = a.rows;
    try checkColMajorSquare(T, Lout, n);
    if (!compact) try checkColMajorSquare(T, Dout.?, n);
    if (perm_out.len < n or block2.len < n) return error.DimensionMismatch;
    const ldL = Lout.ld;
    const ldD: usize = if (compact) 0 else Dout.?.ld;
    const Lp = Lout.ptr;
    const Dp: [*]T = if (compact) undefined else Dout.?.ptr;
    const ddiag: [*]T = if (compact) ddiag_in.? else undefined;
    const dsub: [*]T = if (compact) dsub_in.? else undefined;
    if (!compact) @memset(Dp[0..colMajorSpan(n, n, ldD)], ops.zero());
    @memset(block2[0..n], 0);
    if (@intFromPtr(a.ptr) == @intFromPtr(Lp)) {
        // L is the input (see `readSymInput`).
        try readSymInput(T, ws, threads, a, Lp, ldL, n, upper, herm, true);
    } else {
        @memset(Lout.ptr[0..colMajorSpan(n, n, Lout.ld)], ops.zero());
        var j0: usize = 0;
        while (j0 < n) : (j0 += 1) {
            var ir0: usize = j0;
            while (ir0 < n) : (ir0 += 1) {
                Lp[ir0 + j0 * ldL] = symRead(T, a, ir0, j0, upper, herm);
            }
        }
    }
    const allocator = ws.allocator;
    const perm = try allocator.alloc(usize, n);
    defer allocator.free(perm);
    const w1 = try allocator.alloc(T, n);
    defer allocator.free(w1);
    const w2 = try allocator.alloc(T, n);
    defer allocator.free(w2);
    var ii: usize = 0;
    while (ii < n) : (ii += 1) perm[ii] = ii;

    const alpha = bkAlpha(ops.RealScalar);
    var k: usize = 0;
    while (k < n) {
        var xkk = symGet(T, Lp, ldL, k, k, herm);
        if (herm) xkk = ops.realScalar(xkk);
        const absakk = ops.absVal(xkk);
        var r: usize = 0;
        var rmax = Rops.zero();
        var i = k + 1;
        const colk = Lp + k * ldL;
        while (i < n) : (i += 1) {
            const av = ops.absVal(colk[i]);
            if (Rops.gtReal(av, rmax)) {
                rmax = av;
                r = i;
            }
        }
        var need2 = false;
        // A NaN diagonal takes the 1x1 path below, which flags it singular
        // (complex absVal can hide the NaN and look like a small pivot).
        if (r != 0 and !factIsNanScalar(T, xkk) and (Rops.isZero(absakk) or Rops.ltReal(absakk, Rops.mul(alpha, rmax)))) {
            var rowmax = Rops.zero();
            i = k + 1;
            while (i < n) : (i += 1) {
                if (i == r) continue;
                const av = ops.absVal(symGet(T, Lp, ldL, r, i, herm));
                if (Rops.gtReal(av, rowmax)) rowmax = av;
            }
            if (Rops.gtReal(rmax, rowmax)) rowmax = rmax;
            var yrr = symGet(T, Lp, ldL, r, r, herm);
            if (herm) yrr = ops.realScalar(yrr);
            if (!Rops.isZero(rowmax) and !Rops.isZero(absakk) and Rops.geReal(absakk, Rops.mul(Rops.mul(alpha, rmax), Rops.div(rmax, rowmax)))) {
                need2 = false;
            } else if (Rops.geReal(ops.absVal(yrr), Rops.mul(alpha, rowmax))) {
                symSwapLower(T, Lp, ldL, k, r, k, n, herm);
                const tmp = perm[k];
                perm[k] = perm[r];
                perm[r] = tmp;
                var jj: usize = 0;
                while (jj < k) : (jj += 1) {
                    const tv = Lp[k + jj * ldL];
                    Lp[k + jj * ldL] = Lp[r + jj * ldL];
                    Lp[r + jj * ldL] = tv;
                }
                need2 = false;
            } else {
                need2 = true;
            }
        }
        if (!need2) {
            var d = symGet(T, Lp, ldL, k, k, herm);
            if (herm) d = ops.realScalar(d);
            // A NaN pivot is singular too (LAPACK xSYTF2), as in the blocked path.
            if (ops.isZero(d) or factIsNanScalar(T, d)) {
                if (info.* == 0) info.* = k + 1;
                if (check) {
                    return error.Singular;
                }
                if (compact) {
                    ddiag[k] = ops.zero();
                    dsub[k] = ops.zero();
                } else {
                    Dp[k + k * ldD] = ops.zero();
                }
                colk[k] = ops.one();
                i = k + 1;
                while (i < n) : (i += 1) colk[i] = ops.zero();
                k += 1;
                continue;
            }
            if (compact) {
                ddiag[k] = d;
                dsub[k] = ops.zero();
            } else {
                Dp[k + k * ldD] = d;
            }
            if (k + 1 < n) {
                factScaleByInv(T, colk + k + 1, d, n - k - 1);
                var j = k + 1;
                while (j < n) : (j += 1) {
                    const lj = colk[j];
                    const beta = if (herm) ops.conj(lj) else lj;
                    const aparam = ops.mul(d, beta);
                    const colj = Lp + j * ldL;
                    factAxpy(T, colj + j, colk + j, ops.neg(aparam), n - j);
                }
            }
            colk[k] = ops.one();
            k += 1;
        } else {
            if (r != k + 1) {
                symSwapLower(T, Lp, ldL, k + 1, r, k, n, herm);
                const tmp = perm[k + 1];
                perm[k + 1] = perm[r];
                perm[r] = tmp;
                var jj: usize = 0;
                while (jj < k) : (jj += 1) {
                    const tv = Lp[(k + 1) + jj * ldL];
                    Lp[(k + 1) + jj * ldL] = Lp[r + jj * ldL];
                    Lp[r + jj * ldL] = tv;
                }
            }
            var aa = symGet(T, Lp, ldL, k, k, herm);
            if (herm) aa = ops.realScalar(aa);
            const bb = symGet(T, Lp, ldL, k + 1, k, herm);
            var cc = symGet(T, Lp, ldL, k + 1, k + 1, herm);
            if (herm) cc = ops.realScalar(cc);
            const bbar = if (herm) ops.conj(bb) else bb;
            // Solve [l1 l2] * [aa bbar; bb cc] = [xi yi] in LAPACK xSYTF2's
            // scaled form (never forming det = aa*cc - |bb|^2, whose square
            // of bb over/underflows): with p = aa/bb, q = cc/bbar and
            // t = 1/(p*q - 1),  l1 = t*(q*xi/bb - yi/bbar) and
            // l2 = t*(p*yi/bbar - xi/bb).
            const bzero = ops.isZero(bb);
            const pp = if (bzero) ops.zero() else ops.div(aa, bb);
            const qq = if (bzero) ops.zero() else ops.div(cc, bbar);
            const tden = ops.sub(ops.mul(pp, qq), ops.one());
            const det0 = if (bzero) ops.mul(aa, cc) else tden;
            if (ops.isZero(det0)) {
                if (info.* == 0) info.* = k + 1;
                if (check) return error.Singular;
            }
            const tt = if (ops.isZero(det0)) ops.zero() else ops.div(ops.one(), tden);
            if (compact) {
                ddiag[k] = aa;
                ddiag[k + 1] = cc;
                dsub[k] = bb;
                dsub[k + 1] = ops.zero();
            } else {
                Dp[k + k * ldD] = aa;
                Dp[(k + 1) + (k + 1) * ldD] = cc;
                Dp[(k + 1) + k * ldD] = bb;
                Dp[k + (k + 1) * ldD] = bbar;
            }
            block2[k] = 1;
            const colk1 = Lp + (k + 1) * ldL;
            if (k + 2 < n) {
                var idx: usize = 0;
                i = k + 2;
                while (i < n) : (i += 1) {
                    const xi = colk[i];
                    const yi = colk1[i];
                    var l1 = ops.zero();
                    var l2 = ops.zero();
                    if (bzero) {
                        // Diagonal 2x2 block (only reachable via singular input).
                        if (!ops.isZero(aa)) l1 = ops.div(xi, aa);
                        if (!ops.isZero(cc)) l2 = ops.div(yi, cc);
                    } else if (!ops.isZero(det0)) {
                        l1 = ops.mul(tt, ops.sub(ops.div(ops.mul(qq, xi), bb), ops.div(yi, bbar)));
                        l2 = ops.mul(tt, ops.sub(ops.div(ops.mul(pp, yi), bbar), ops.div(xi, bb)));
                    }
                    colk[i] = l1;
                    colk1[i] = l2;
                    w1[idx] = ops.add(ops.mul(l1, aa), ops.mul(l2, bb));
                    w2[idx] = ops.add(ops.mul(l1, bbar), ops.mul(l2, cc));
                    idx += 1;
                }
                var j = k + 2;
                while (j < n) : (j += 1) {
                    const l1j = colk[j];
                    const l2j = colk1[j];
                    const a1 = if (herm) ops.conj(l1j) else l1j;
                    const a2 = if (herm) ops.conj(l2j) else l2j;
                    const colj = Lp + j * ldL;
                    const off = j - (k + 2);
                    factAxpy2Src(T, colj + j, w1.ptr + off, w2.ptr + off, ops.neg(a1), ops.neg(a2), n - j);
                }
            }
            colk[k] = ops.one();
            colk[k + 1] = ops.zero();
            colk1[k + 1] = ops.one();
            k += 2;
        }
    }
    var idx: usize = 0;
    while (idx < n) : (idx += 1) perm_out[idx] = perm[idx];
}

pub fn ldltFactor(
    comptime T: type,
    comptime base: IndexBase,
    ws: *jabr.Blas3(T).Workspace,
    a: jabr.Blas3(T).MatRef,
    Lout: jabr.Blas3(T).MatMut,
    Dout: jabr.Blas3(T).MatMut,
    perm: []usize,
    block2: []u8,
    upper: bool,
    herm: bool,
    pivot: bool,
    check: bool,
    threads: usize,
    info: *usize,
) jabr.Error!void {
    info.* = 0;
    try checkThreads(T, ws, threads);
    try checkInputLd(T, a);
    if (a.rows != a.cols) return error.DimensionMismatch;
    const n = a.rows;
    try checkColMajorSquare(T, Lout, n);
    try checkColMajorSquare(T, Dout, n);
    if (perm.len < n or block2.len < n) return error.DimensionMismatch;
    if (pivot) {
        const p0 = try ws.allocator.alloc(usize, n);
        defer ws.allocator.free(p0);
        if (T == f32 or T == f64 or T == jabr.ComplexF32 or T == jabr.ComplexF64) {
            try ldltPivotedBlocked(T, ws, a, Lout, Dout, p0, block2, upper, herm, check, threads, info);
        } else {
            try ldltPivoted(T, false, ws, a, Lout, Dout, null, null, p0, block2, upper, herm, check, threads, info);
        }
        var i: usize = 0;
        while (i < n) : (i += 1) perm[i] = encodeIndex(base, p0[i]);
    } else {
        try ldltUnpivoted(T, ws, a, Lout, Dout, upper, herm, check, threads, info);
        var i: usize = 0;
        while (i < n) : (i += 1) {
            perm[i] = encodeIndex(base, i);
            block2[i] = 0;
        }
    }
}

/// Pivoted Bunch-Kaufman LDL^T returning the diagonal/block D compactly
/// (`ddiag`, `dsub`) instead of a dense n x n D factor.
pub fn ldltFactorCompact(
    comptime T: type,
    comptime base: IndexBase,
    ws: *jabr.Blas3(T).Workspace,
    a: jabr.Blas3(T).MatRef,
    Lout: jabr.Blas3(T).MatMut,
    ddiag: []T,
    dsub: []T,
    perm: []usize,
    block2: []u8,
    upper: bool,
    herm: bool,
    check: bool,
    threads: usize,
    info: *usize,
) jabr.Error!void {
    info.* = 0;
    try checkThreads(T, ws, threads);
    try checkInputLd(T, a);
    if (a.rows != a.cols) return error.DimensionMismatch;
    const n = a.rows;
    try checkColMajorSquare(T, Lout, n);
    if (perm.len < n or block2.len < n or ddiag.len < n or dsub.len < n) return error.DimensionMismatch;
    const p0 = try ws.allocator.alloc(usize, n);
    defer ws.allocator.free(p0);
    if (T == f32 or T == f64 or T == jabr.ComplexF32 or T == jabr.ComplexF64) {
        try ldltPivotedBlockedCompact(T, ws, a, Lout, ddiag, dsub, p0, block2, upper, herm, check, threads, info);
    } else {
        // D goes straight into ddiag/dsub (no n x n scratch); the outputs
        // read as zero if the factorization stops early, as on the fast path.
        try ldltPivoted(T, true, ws, a, Lout, null, ddiag.ptr, dsub.ptr, p0, block2, upper, herm, check, threads, info);
    }
    var i: usize = 0;
    while (i < n) : (i += 1) perm[i] = encodeIndex(base, p0[i]);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

fn fillMat(comptime T: type, buf: []T, m: usize, n: usize, seed: u64) void {
    const ops = FactorOps(T);
    var s = seed;
    var j: usize = 0;
    while (j < n) : (j += 1) {
        var i: usize = 0;
        while (i < m) : (i += 1) {
            s = s *% 6364136223846793005 +% 1442695040888963407;
            const u = @as(f64, @floatFromInt((s >> 33) & 0x7fffffff)) / 1.0e9;
            if (comptime @typeInfo(T) == .float) {
                buf[i + j * m] = @floatCast(u - 1.0);
            } else {
                buf[i + j * m] = ops.fromReal(ops.fromReal(@as(u8, 0)));
                _ = &u;
            }
        }
    }
}

test "dense factorization: cholesky/lu/qr/ldlt f64 native and index bases" {
    if (@typeInfo(f64) != .float) return;
    const allocator = testing.allocator;
    const n = 5;
    var ws = try jabr.f64blas.Workspace.init(allocator, testing.io, 1);
    defer ws.deinit();
    var A: [25]f64 = undefined;
    fillMat(f64, &A, n, n, 42);
    // SPD = A*A^T + n*I
    var spd: [25]f64 = undefined;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var s: f64 = 0;
            var q: usize = 0;
            while (q < n) : (q += 1) s += A[i + q * n] * A[j + q * n];
            if (i == j) s += @floatFromInt(n);
            spd[i + j * n] = s;
        }
    }
    const aref = jabr.f64blas.MatRef{ .ptr = &spd, .rows = n, .cols = n, .ld = n, .layout = .col_major };
    var L: [25]f64 = undefined;
    const lmut = jabr.f64blas.MatMut{ .ptr = &L, .rows = n, .cols = n, .ld = n, .layout = .col_major };
    var info: usize = 0;
    try choleskyFactor(f64, &ws, aref, lmut, false, false, true, 1, &info);
    try testing.expectEqual(@as(usize, 0), info);
    // reconstruct L L^T
    i = 0;
    while (i < n) : (i += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var s: f64 = 0;
            var q: usize = 0;
            while (q <= @min(i, j)) : (q += 1) {
                s += L[i + q * n] * L[j + q * n];
            }
            try testing.expectApproxEqAbs(spd[i + j * n], s, 1e-10);
        }
    }
    // LU with 1-based pivots
    var lu: [25]f64 = undefined;
    var piv: [5]usize = undefined;
    const lumut = jabr.f64blas.MatMut{ .ptr = &lu, .rows = n, .cols = n, .ld = n, .layout = .col_major };
    try luFactor(f64, .one, &ws, aref, lumut, &piv, true, 1, &info);
    try testing.expectEqual(@as(usize, 0), info);
    try testing.expect(piv[0] >= 1 and piv[0] <= n);
    // QR with 0-based pivots
    var qr: [25]f64 = undefined;
    var tau: [5]f64 = undefined;
    var qpiv: [5]usize = undefined;
    const qrmut = jabr.f64blas.MatMut{ .ptr = &qr, .rows = n, .cols = n, .ld = n, .layout = .col_major };
    try qrFactor(f64, .zero, &ws, aref, qrmut, &tau, &qpiv, false, 1, &info);
    try testing.expect(qpiv[0] == 0 and qpiv[4] == 4);
    // LDLT Bunch-Kaufman on a symmetric indefinite matrix
    var H: [25]f64 = @splat(0);
    H[0 + 1 * n] = 1;
    H[1 + 0 * n] = 1;
    H[2 + 2 * n] = 3;
    H[3 + 3 * n] = 1;
    H[4 + 4 * n] = 1;
    H[1 + 1 * n] = 0;
    const href = jabr.f64blas.MatRef{ .ptr = &H, .rows = n, .cols = n, .ld = n, .layout = .col_major };
    var Ll: [25]f64 = undefined;
    var D: [25]f64 = undefined;
    var perm: [5]usize = undefined;
    var blk: [5]u8 = undefined;
    const llmut = jabr.f64blas.MatMut{ .ptr = &Ll, .rows = n, .cols = n, .ld = n, .layout = .col_major };
    const dmut = jabr.f64blas.MatMut{ .ptr = &D, .rows = n, .cols = n, .ld = n, .layout = .col_major };
    try ldltFactor(f64, .one, &ws, href, llmut, dmut, &perm, &blk, false, false, true, true, 1, &info);
    try testing.expectEqual(@as(usize, 0), info);
    try testing.expect(perm[0] >= 1 and perm[0] <= n);
}

// A minimal custom scalar implementing the scalar-ops protocol plus the
// factorization extras (absVal, sqrt, lt), to exercise the comptime generic
// factorization path end to end.
const Quad = struct {
    v: f64,

    pub fn zero() Quad {
        return .{ .v = 0 };
    }
    pub fn one() Quad {
        return .{ .v = 1 };
    }
    pub fn add(a: Quad, b: Quad) Quad {
        return .{ .v = a.v + b.v };
    }
    pub fn sub(a: Quad, b: Quad) Quad {
        return .{ .v = a.v - b.v };
    }
    pub fn mul(a: Quad, b: Quad) Quad {
        return .{ .v = a.v * b.v };
    }
    pub fn div(a: Quad, b: Quad) Quad {
        return .{ .v = a.v / b.v };
    }
    pub fn mulAdd(a: Quad, b: Quad, c: Quad) Quad {
        return .{ .v = a.v * b.v + c.v };
    }
    pub fn neg(a: Quad) Quad {
        return .{ .v = -a.v };
    }
    pub fn isZero(a: Quad) bool {
        return a.v == 0;
    }
    pub fn isOne(a: Quad) bool {
        return a.v == 1;
    }
    pub fn absVal(a: Quad) Quad {
        return .{ .v = @abs(a.v) };
    }
    pub fn sqrt(a: Quad) Quad {
        return .{ .v = @sqrt(a.v) };
    }
    pub fn lt(a: Quad, b: Quad) bool {
        return a.v < b.v;
    }
};

fn expectQuadClose(a: Quad, b: f64, tol: f64) !void {
    try testing.expectApproxEqAbs(b, a.v, tol);
}

test "dense factorization: generic scalar protocol for all four factorizations" {
    const T = Quad;
    const B = jabr.Blas3(T);
    var ws = try B.Workspace.init(testing.allocator, testing.io, 1);
    defer ws.deinit();
    const n = 4;
    // SPD matrix A = C*C^T + n*I
    const C = [4]f64{ 1, 0.2, -0.4, 0.3 };
    var spd: [16]T = undefined;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var s: f64 = 0;
            var q: usize = 0;
            while (q < n) : (q += 1) s += C[i] * C[j];
            if (i == j) s += @as(f64, @floatFromInt(n));
            spd[i + j * n] = .{ .v = s };
        }
    }
    var L: [16]T = undefined;
    var info: usize = 0;
    try choleskyFactor(T, &ws, .{ .ptr = &spd, .rows = n, .cols = n, .ld = n, .layout = .col_major }, .{ .ptr = &L, .rows = n, .cols = n, .ld = n, .layout = .col_major }, false, false, true, 1, &info);
    try testing.expectEqual(@as(usize, 0), info);
    i = 0;
    while (i < n) : (i += 1) {
        var j: usize = 0;
        while (j <= i) : (j += 1) {
            var s: f64 = 0;
            var q: usize = 0;
            while (q <= j) : (q += 1) s += L[i + q * n].v * L[j + q * n].v;
            try testing.expectApproxEqAbs(spd[i + j * n].v, s, 1e-10);
        }
    }

    // LU with 0-based pivot indices and solve of L U x = P b by a tiny loop.
    var A: [16]T = undefined;
    i = 0;
    while (i < 4) : (i += 1) {
        var j: usize = 0;
        while (j < 4) : (j += 1) A[i + j * n] = .{ .v = @as(f64, @floatFromInt((i * 7 + j * 3) % 11)) + @as(f64, if (i == j) 10.0 else 0.0) };
    }
    var lu: [16]T = undefined;
    var piv: [4]usize = undefined;
    try luFactor(T, .zero, &ws, .{ .ptr = &A, .rows = n, .cols = n, .ld = n, .layout = .col_major }, .{ .ptr = &lu, .rows = n, .cols = n, .ld = n, .layout = .col_major }, &piv, true, 1, &info);
    try testing.expectEqual(@as(usize, 0), info);
    try testing.expect(piv[0] < n);

    // QR (pivoted) with 1-based permutation indices.
    var qr: [16]T = undefined;
    var tau: [4]T = undefined;
    var qpiv: [4]usize = undefined;
    try qrFactor(T, .one, &ws, .{ .ptr = &A, .rows = n, .cols = n, .ld = n, .layout = .col_major }, .{ .ptr = &qr, .rows = n, .cols = n, .ld = n, .layout = .col_major }, &tau, &qpiv, true, 1, &info);
    try testing.expectEqual(@as(usize, 0), info);
    try testing.expect(qpiv[0] >= 1 and qpiv[0] <= n);

    // LDLT pivoted and unpivoted.
    var H: [16]T = undefined;
    i = 0;
    while (i < n) : (i += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            const v: f64 = if (i == j) 4.0 + @as(f64, @floatFromInt(i)) else 0.4 * @as(f64, @floatFromInt((i + 2 * j) % 5)) - 0.8;
            H[i + j * n] = .{ .v = v };
            H[j + i * n] = .{ .v = v };
        }
    }
    var Ll: [16]T = undefined;
    var D: [16]T = undefined;
    var perm: [4]usize = undefined;
    var blk: [4]u8 = undefined;
    try ldltFactor(T, .one, &ws, .{ .ptr = &H, .rows = n, .cols = n, .ld = n, .layout = .col_major }, .{ .ptr = &Ll, .rows = n, .cols = n, .ld = n, .layout = .col_major }, .{ .ptr = &D, .rows = n, .cols = n, .ld = n, .layout = .col_major }, &perm, &blk, false, false, true, true, 1, &info);
    try testing.expectEqual(@as(usize, 0), info);
    try expectQuadClose(D[0 + 0 * n], 4.0, 1e-10);
    try testing.expect(perm[0] >= 1 and perm[0] <= n);

    var Lu: [16]T = undefined;
    try ldltFactor(T, .zero, &ws, .{ .ptr = &H, .rows = n, .cols = n, .ld = n, .layout = .col_major }, .{ .ptr = &Lu, .rows = n, .cols = n, .ld = n, .layout = .col_major }, .{ .ptr = &D, .rows = n, .cols = n, .ld = n, .layout = .col_major }, &perm, &blk, false, false, false, true, 1, &info);
    try testing.expectEqual(@as(usize, 0), info);
    try testing.expectEqual(@as(usize, 0), perm[0]);
}

test "dense factorization: complex hermitian and row-major inputs" {
    const T = jabr.ComplexF64;
    const B = jabr.Blas3(T);
    var ws = try B.Workspace.init(testing.allocator, testing.io, 1);
    defer ws.deinit();
    const n = 4;
    // Hermitian matrix stored row-major as input to cholesky.
    var Arow: [16]T = undefined;
    var Acol: [16]T = undefined;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            const re: f64 = if (i == j) 5.0 else 0.3 * @as(f64, @floatFromInt((i + j) % 3)) - 0.2;
            const im: f64 = if (i == j) 0 else 0.2 * @as(f64, @floatFromInt((i + 2 * j) % 3)) - 0.1;
            const v: T = if (i > j)
                .{ .re = re, .im = im }
            else if (i < j)
                .{ .re = @as(f64, @floatFromInt((j * 3 + i) % 3)) * 0.3 - 0.2, .im = -im }
            else
                .{ .re = re, .im = 0 };
            // Build a Hermitian matrix: lower entry gets conjugate of upper.
            if (i <= j) {
                Acol[i + j * n] = v;
                Arow[i * n + j] = v;
            } else {
                Acol[i + j * n] = .{ .re = Acol[j + i * n].re, .im = -Acol[j + i * n].im };
                Arow[i * n + j] = Acol[i + j * n];
            }
        }
    }
    var L: [16]T = undefined;
    var info: usize = 0;
    try choleskyFactor(T, &ws, .{ .ptr = &Arow, .rows = n, .cols = n, .ld = n, .layout = .row_major }, .{ .ptr = &L, .rows = n, .cols = n, .ld = n, .layout = .col_major }, true, true, true, 1, &info);
    try testing.expectEqual(@as(usize, 0), info);
    try testing.expect(L[0 + 0 * n].re > 0);
}

test "dense factorization: unpivoted ldlt indexes D with its own leading dimension" {
    const B = jabr.Blas3(f64);
    var ws = try B.Workspace.init(testing.allocator, testing.io, 1);
    defer ws.deinit();
    const n = 5;
    var A: [n * n]f64 = undefined;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            A[i + j * n] = if (i == j) 10.0 else 1.0 / @as(f64, @floatFromInt(i + j + 1));
        }
    }
    const aref = B.MatRef{ .ptr = &A, .rows = n, .cols = n, .ld = n, .layout = .col_major };
    // L has ld = 2n while D is tight (ld = n) with a guard tail after it.
    var L: [2 * n * n]f64 = undefined;
    var D: [n * n + 8]f64 = @splat(-7.0);
    const lmut = B.MatMut{ .ptr = &L, .rows = n, .cols = n, .ld = 2 * n, .layout = .col_major };
    const dmut = B.MatMut{ .ptr = &D, .rows = n, .cols = n, .ld = n, .layout = .col_major };
    var perm: [n]usize = undefined;
    var block2: [n]u8 = undefined;
    var info: usize = 0;
    try ldltFactor(f64, .zero, &ws, aref, lmut, dmut, &perm, &block2, false, false, false, true, 1, &info);
    try testing.expectEqual(@as(usize, 0), info);
    for (D[n * n ..]) |g| try testing.expectEqual(@as(f64, -7.0), g);
    // Reconstruct A = L D L^T.
    i = 0;
    while (i < n) : (i += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var s: f64 = 0;
            var q: usize = 0;
            while (q < n) : (q += 1) s += L[i + q * 2 * n] * D[q + q * n] * L[j + q * 2 * n];
            try testing.expectApproxEqAbs(A[i + j * n], s, 1e-12);
        }
    }
}

fn compactTestScalar(comptime T: type, re: f64, im: f64) T {
    if (T == Quad) return .{ .v = re };
    if (comptime @typeInfo(T) == .float) return @floatCast(re);
    return .{ .re = @floatCast(re), .im = @floatCast(im) };
}

fn expectScalarEq(comptime T: type, want: T, got: T) !void {
    if (T == Quad) return testing.expectEqual(want.v, got.v);
    if (comptime @typeInfo(T) == .float) return testing.expectEqual(want, got);
    try testing.expectEqual(want.re, got.re);
    try testing.expectEqual(want.im, got.im);
}

// The compact LDLT entry point must return the same L, permutation, 2x2
// block markers and D entries as the dense one, both on the blocked fast
// path (f64, complex) and the unblocked compact path (f16, generic scalars).
fn checkLdltCompactMatchesDense(comptime T: type, herm: bool) !void {
    const B = jabr.Blas3(T);
    var ws = try B.Workspace.init(testing.allocator, testing.io, 1);
    defer ws.deinit();
    const n = 6;
    // A small diagonal next to O(1) off-diagonals forces Bunch-Kaufman 2x2
    // pivots.
    var A: [n * n]T = undefined;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var j: usize = 0;
        while (j <= i) : (j += 1) {
            const re: f64 = if (i == j) 0.0625 * @as(f64, @floatFromInt(i % 2)) else 0.5 + 0.25 * @as(f64, @floatFromInt((i * 3 + j) % 5));
            const im: f64 = if (i == j) 0.0 else 0.125 * @as(f64, @floatFromInt((i + 2 * j) % 3)) - 0.125;
            A[i + j * n] = compactTestScalar(T, re, im);
            A[j + i * n] = compactTestScalar(T, re, if (herm) -im else im);
        }
    }
    const aref = B.MatRef{ .ptr = &A, .rows = n, .cols = n, .ld = n, .layout = .col_major };
    for ([_]bool{ false, true }) |upper| {
        var L1: [n * n]T = undefined;
        var D: [n * n]T = undefined;
        var perm1: [n]usize = undefined;
        var blk1: [n]u8 = undefined;
        var info1: usize = 0;
        try ldltFactor(T, .one, &ws, aref, .{ .ptr = &L1, .rows = n, .cols = n, .ld = n, .layout = .col_major }, .{ .ptr = &D, .rows = n, .cols = n, .ld = n, .layout = .col_major }, &perm1, &blk1, upper, herm, true, true, 1, &info1);
        var L2: [n * n]T = undefined;
        var dd: [n]T = undefined;
        var ds: [n]T = undefined;
        var perm2: [n]usize = undefined;
        var blk2: [n]u8 = undefined;
        var info2: usize = 0;
        try ldltFactorCompact(T, .one, &ws, aref, .{ .ptr = &L2, .rows = n, .cols = n, .ld = n, .layout = .col_major }, &dd, &ds, &perm2, &blk2, upper, herm, true, 1, &info2);
        try testing.expectEqual(info1, info2);
        try testing.expectEqualSlices(usize, &perm1, &perm2);
        try testing.expectEqualSlices(u8, &blk1, &blk2);
        try testing.expect(std.mem.indexOfScalar(u8, &blk1, 1) != null);
        for (L1, L2) |x, y| try expectScalarEq(T, x, y);
        const zero = FactorOps(T).zero();
        i = 0;
        while (i < n) {
            try expectScalarEq(T, D[i + i * n], dd[i]);
            if (i + 1 < n and blk1[i] != 0) {
                try expectScalarEq(T, D[i + 1 + (i + 1) * n], dd[i + 1]);
                try expectScalarEq(T, D[i + 1 + i * n], ds[i]);
                try expectScalarEq(T, zero, ds[i + 1]);
                i += 2;
            } else {
                try expectScalarEq(T, zero, ds[i]);
                i += 1;
            }
        }
    }

    // `check` on a singular matrix: an error, the 1-based bad pivot in
    // `info`, and zeroed D outputs on every path.
    var Z: [n * n]T = undefined;
    for (&Z) |*z| z.* = compactTestScalar(T, 0.0, 0.0);
    var L3: [n * n]T = undefined;
    var dd3: [n]T = undefined;
    var ds3: [n]T = undefined;
    for (&dd3, &ds3) |*x, *y| {
        x.* = compactTestScalar(T, 7.0, 0.0);
        y.* = compactTestScalar(T, 7.0, 0.0);
    }
    var perm3: [n]usize = undefined;
    var blk3: [n]u8 = undefined;
    var info3: usize = 0;
    try testing.expectError(error.Singular, ldltFactorCompact(T, .zero, &ws, .{ .ptr = &Z, .rows = n, .cols = n, .ld = n, .layout = .col_major }, .{ .ptr = &L3, .rows = n, .cols = n, .ld = n, .layout = .col_major }, &dd3, &ds3, &perm3, &blk3, false, herm, true, 1, &info3));
    try testing.expect(info3 >= 1 and info3 <= n);
    const zero = FactorOps(T).zero();
    for (dd3, ds3) |x, y| {
        try expectScalarEq(T, zero, x);
        try expectScalarEq(T, zero, y);
    }
}

test "dense factorization: compact ldlt matches dense ldlt" {
    try checkLdltCompactMatchesDense(f64, false);
    try checkLdltCompactMatchesDense(f32, false);
    try checkLdltCompactMatchesDense(jabr.ComplexF64, true);
    try checkLdltCompactMatchesDense(jabr.ComplexF64, false);
    try checkLdltCompactMatchesDense(f16, false);
    try checkLdltCompactMatchesDense(Quad, false);
}

fn checkThreadedLuQrDeterministic(comptime T: type, n: usize, ld: usize) !void {
    const B = jabr.Blas3(T);
    const allocator = testing.allocator;
    var ws1 = try B.Workspace.init(allocator, testing.io, 1);
    defer ws1.deinit();
    var ws4 = try B.Workspace.init(allocator, testing.io, 4);
    defer ws4.deinit();
    const A = try allocator.alloc(T, ld * n);
    defer allocator.free(A);
    var s: u64 = 0x9e3779b97f4a7c15;
    for (A, 0..) |*v, idx| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const u = @as(f64, @floatFromInt((s >> 33) & 0xffff)) / 65536.0 - 0.5;
        const re: f64 = if (idx % ld == idx / ld) u + 4.0 else u;
        v.* = compactTestScalar(T, re, 0.5 * u);
    }
    const aref = B.MatRef{ .ptr = A.ptr, .rows = n, .cols = n, .ld = ld, .layout = .col_major };
    const bufs = try allocator.alloc(T, 2 * ld * n);
    defer allocator.free(bufs);
    const piv = try allocator.alloc(usize, 2 * n);
    defer allocator.free(piv);
    const tau = try allocator.alloc(T, 2 * n);
    defer allocator.free(tau);
    var info: usize = 0;
    // LU: the threaded row interchanges must match the serial ones bitwise.
    for ([_]usize{ 0, 1 }) |r| {
        const out = B.MatMut{ .ptr = bufs.ptr + r * ld * n, .rows = n, .cols = n, .ld = ld, .layout = .col_major };
        if (r == 0) {
            try luFactor(T, .zero, &ws1, aref, out, piv[0..n], true, 1, &info);
        } else {
            try luFactor(T, .zero, &ws4, aref, out, piv[n..], true, 4, &info);
        }
        try testing.expectEqual(@as(usize, 0), info);
    }
    try testing.expectEqualSlices(usize, piv[0..n], piv[n..]);
    for (bufs[0 .. ld * n], bufs[ld * n ..]) |x, y| try expectScalarEq(T, x, y);
    // Pivoted QR: the threaded projection dots must match the serial ones.
    for ([_]usize{ 0, 1 }) |r| {
        const out = B.MatMut{ .ptr = bufs.ptr + r * ld * n, .rows = n, .cols = n, .ld = ld, .layout = .col_major };
        if (r == 0) {
            try qrFactor(T, .zero, &ws1, aref, out, tau[0..n], piv[0..n], true, 1, &info);
        } else {
            try qrFactor(T, .zero, &ws4, aref, out, tau[n..], piv[n..], true, 4, &info);
        }
    }
    try testing.expectEqualSlices(usize, piv[0..n], piv[n..]);
    for (tau[0..n], tau[n..]) |x, y| try expectScalarEq(T, x, y);
    for (bufs[0 .. ld * n], bufs[ld * n ..]) |x, y| try expectScalarEq(T, x, y);
}

test "dense factorization: threaded lu and pivoted qr match serial bitwise" {
    try checkThreadedLuQrDeterministic(f64, 300, 307);
    try checkThreadedLuQrDeterministic(f32, 257, 257);
    try checkThreadedLuQrDeterministic(jabr.ComplexF64, 150, 153);
}

test "dense factorization: complex symmetric cholesky is rejected" {
    const T = jabr.ComplexF64;
    const B = jabr.Blas3(T);
    var ws = try B.Workspace.init(testing.allocator, testing.io, 1);
    defer ws.deinit();
    var A: [4]T = .{ .{ .re = 4, .im = 1 }, .{ .re = 1, .im = 1 }, .{ .re = 1, .im = 1 }, .{ .re = 4, .im = -1 } };
    var L: [4]T = undefined;
    const aref = B.MatRef{ .ptr = &A, .rows = 2, .cols = 2, .ld = 2, .layout = .col_major };
    const lmut = B.MatMut{ .ptr = &L, .rows = 2, .cols = 2, .ld = 2, .layout = .col_major };
    var info: usize = 0;
    try testing.expectError(error.InvalidArgument, choleskyFactor(T, &ws, aref, lmut, false, false, true, 1, &info));
    try choleskyFactor(T, &ws, aref, lmut, false, true, true, 1, &info);
}

test "dense factorization: input and output leading dimensions may differ" {
    const B = jabr.Blas3(f64);
    var ws = try B.Workspace.init(testing.allocator, testing.io, 1);
    defer ws.deinit();
    const n = 4;
    var base: [n * n]f64 = undefined;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) base[i + j * n] = if (i == j) 8.0 else 1.0 / @as(f64, @floatFromInt(i + j + 1));
    }
    // (a.ld, L.ld) in both directions, col-major lower (the contiguous copy).
    const lds = [_][2]usize{ .{ 2 * n, n }, .{ n, 2 * n } };
    for (lds) |pair| {
        const lda = pair[0];
        const ldl = pair[1];
        var A: [2 * n * n]f64 = @splat(std.math.nan(f64));
        var c: usize = 0;
        while (c < n) : (c += 1) {
            var r: usize = 0;
            while (r < n) : (r += 1) A[r + c * lda] = base[r + c * n];
        }
        const aref = B.MatRef{ .ptr = &A, .rows = n, .cols = n, .ld = lda, .layout = .col_major };
        var L: [2 * n * n + 8]f64 = @splat(-7.0);
        const lmut = B.MatMut{ .ptr = &L, .rows = n, .cols = n, .ld = ldl, .layout = .col_major };
        var info: usize = 0;
        try choleskyFactor(f64, &ws, aref, lmut, false, false, true, 1, &info);
        try testing.expectEqual(@as(usize, 0), info);
        for (L[(n - 1) * ldl + n ..]) |g| try testing.expectEqual(@as(f64, -7.0), g);
        i = 0;
        while (i < n) : (i += 1) {
            var j: usize = 0;
            while (j < n) : (j += 1) {
                var s: f64 = 0;
                var q: usize = 0;
                while (q <= @min(i, j)) : (q += 1) s += L[i + q * ldl] * L[j + q * ldl];
                try testing.expectApproxEqAbs(base[i + j * n], s, 1e-12);
            }
        }
        // Bunch-Kaufman LDLT (pivoted, blocked path for f64).
        var Lb: [2 * n * n]f64 = undefined;
        var D: [n * n]f64 = undefined;
        const lbmut = B.MatMut{ .ptr = &Lb, .rows = n, .cols = n, .ld = ldl, .layout = .col_major };
        const dmut = B.MatMut{ .ptr = &D, .rows = n, .cols = n, .ld = n, .layout = .col_major };
        var perm: [n]usize = undefined;
        var block2: [n]u8 = undefined;
        try ldltFactor(f64, .zero, &ws, aref, lbmut, dmut, &perm, &block2, false, false, true, true, 1, &info);
        try testing.expectEqual(@as(usize, 0), info);
        // A[p,p] = L D L^T.
        i = 0;
        while (i < n) : (i += 1) {
            var j: usize = 0;
            while (j < n) : (j += 1) {
                var s: f64 = 0;
                var q: usize = 0;
                while (q < n) : (q += 1) {
                    var r: usize = 0;
                    while (r < n) : (r += 1) s += Lb[i + q * ldl] * D[q + r * n] * Lb[j + r * ldl];
                }
                try testing.expectApproxEqAbs(base[perm[i] + perm[j] * n], s, 1e-12);
            }
        }
    }
    // An input leading dimension smaller than the column height is rejected.
    var out: [n * n]f64 = undefined;
    var piv: [n]usize = undefined;
    var info: usize = 0;
    const bad = B.MatRef{ .ptr = &base, .rows = n, .cols = n, .ld = 1, .layout = .col_major };
    const omut = B.MatMut{ .ptr = &out, .rows = n, .cols = n, .ld = n, .layout = .col_major };
    try testing.expectError(error.DimensionMismatch, luFactor(f64, .zero, &ws, bad, omut, &piv, true, 1, &info));
}

// LU matches LAPACK xGETRF on a zero pivot: `info` flags it, the column below
// stays unscaled and the trailing update still runs, so a NaN below the zero
// pivot propagates instead of vanishing (issue #101).
fn testIsNan(comptime T: type, x: T) bool {
    if (T == Quad) return std.math.isNan(x.v);
    return factIsNanScalar(T, x);
}

fn checkLuZeroPivotNanSmall(comptime T: type) !void {
    const B = jabr.Blas3(T);
    var ws = try B.Workspace.init(testing.allocator, testing.io, 1);
    defer ws.deinit();
    const nan = std.math.nan(f64);
    // [0 1 2 7; NaN 1 3 8; 0 4 5 9] (the wide luBase path), and its
    // transpose-free tall/square relatives through the same leaf.
    const vals = [_]f64{ 0, nan, 0, 1, 1, 4, 2, 3, 5, 7, 8, 9 };
    var A: [12]T = undefined;
    for (&A, vals) |*a, v| a.* = compactTestScalar(T, v, 0);
    var lu: [12]T = undefined;
    var piv: [3]usize = undefined;
    var info: usize = 0;
    try luFactor(T, .zero, &ws, .{ .ptr = &A, .rows = 3, .cols = 4, .ld = 3, .layout = .col_major }, .{ .ptr = &lu, .rows = 3, .cols = 4, .ld = 3, .layout = .col_major }, &piv, false, 1, &info);
    try testing.expectEqual(@as(usize, 1), info);
    // LAPACK: rows 2:3 of columns 2:4 turn NaN after the first step, the NaN
    // row becomes the next pivot and every later entry is NaN.
    try testing.expect(testIsNan(T, lu[1 + 0 * 3]));
    try testing.expect(testIsNan(T, lu[1 + 1 * 3]));
    try testing.expect(testIsNan(T, lu[2 + 3 * 3]));
    try testing.expect(!testIsNan(T, lu[0 + 3 * 3]));
    // `check` reports the same pivot as an error.
    try testing.expectError(error.Singular, luFactor(T, .zero, &ws, .{ .ptr = &A, .rows = 3, .cols = 4, .ld = 3, .layout = .col_major }, .{ .ptr = &lu, .rows = 3, .cols = 4, .ld = 3, .layout = .col_major }, &piv, true, 1, &info));
    try testing.expectEqual(@as(usize, 1), info);
}

// The same on the recursive (and threaded) path, for a zero pivot inside a
// leaf, at the first column of a leaf and near the end; square, tall, wide.
fn checkLuZeroPivotNanRec(comptime T: type, m: usize, n: usize, c: usize, threads: usize) !void {
    const B = jabr.Blas3(T);
    const allocator = testing.allocator;
    var ws = try B.Workspace.init(allocator, testing.io, threads);
    defer ws.deinit();
    const A = try allocator.alloc(T, m * n);
    defer allocator.free(A);
    const lu = try allocator.alloc(T, m * n);
    defer allocator.free(lu);
    const piv = try allocator.alloc(usize, @min(m, n));
    defer allocator.free(piv);
    var s: u64 = 0x2545f4914f6cdd1d;
    for (A, 0..) |*v, idx| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const u = @as(f64, @floatFromInt((s >> 33) & 0xffff)) / 65536.0 - 0.5;
        // Diagonally dominant: no row interchanges before column c.
        const re: f64 = if (idx % m == idx / m) u + @as(f64, @floatFromInt(2 * m)) else u;
        v.* = compactTestScalar(T, re, 0.25 * u);
    }
    // Column c is zero except a NaN below the diagonal: U[0:c, c] = 0, so
    // the pivot at step c is exactly zero with the NaN below it.
    var i: usize = 0;
    while (i < m) : (i += 1) A[i + c * m] = compactTestScalar(T, 0, 0);
    A[c + 1 + c * m] = compactTestScalar(T, std.math.nan(f64), 0);
    var info: usize = 0;
    try luFactor(T, .zero, &ws, .{ .ptr = A.ptr, .rows = m, .cols = n, .ld = m, .layout = .col_major }, .{ .ptr = lu.ptr, .rows = m, .cols = n, .ld = m, .layout = .col_major }, piv, false, threads, &info);
    try testing.expectEqual(c + 1, info);
    try testing.expect(testIsNan(T, lu[(m - 1) + (n - 1) * m]));
    // Rows above the zero pivot are untouched by the NaN.
    try testing.expect(!testIsNan(T, lu[0 + (n - 1) * m]));
}

test "dense factorization: lu propagates NaN below a zero pivot like LAPACK" {
    inline for (.{ f32, f64, jabr.ComplexF32, jabr.ComplexF64, Quad }) |T| {
        try checkLuZeroPivotNanSmall(T);
    }
    inline for (.{ f32, f64, jabr.ComplexF32, jabr.ComplexF64 }) |T| {
        for ([_][2]usize{ .{ 100, 100 }, .{ 130, 100 }, .{ 100, 130 } }) |mn| {
            for ([_]usize{ 0, 5, 16, 64, 97 }) |c| {
                try checkLuZeroPivotNanRec(T, mn[0], mn[1], c, 1);
                try checkLuZeroPivotNanRec(T, mn[0], mn[1], c, 4);
            }
        }
    }
}

// Complex pivots are chosen by |re| + |im| (LAPACK izamax/icamax), not by
// the modulus: 3+3i (|.|_1 = 6, |.| ~ 4.24) beats 5 (|.|_1 = |.| = 5).
test "dense factorization: complex lu pivots by |re| + |im|" {
    inline for (.{ jabr.ComplexF32, jabr.ComplexF64 }) |T| {
        const Bl = jabr.Blas3(T);
        var ws = try Bl.Workspace.init(testing.allocator, testing.io, 1);
        defer ws.deinit();
        // Column 0 = [5, 3+3i, 1]; also as a wide 3x4 and a tall 4x2.
        const A = [_]T{
            compactTestScalar(T, 5, 0), compactTestScalar(T, 3, 3), compactTestScalar(T, 1, 0), compactTestScalar(T, 0, 0),
            compactTestScalar(T, 1, 0), compactTestScalar(T, 2, 0), compactTestScalar(T, 7, 1), compactTestScalar(T, 1, 1),
            compactTestScalar(T, 0, 1), compactTestScalar(T, 1, 0), compactTestScalar(T, 2, 2), compactTestScalar(T, 3, 0),
        };
        var lu: [12]T = undefined;
        var piv: [4]usize = undefined;
        var info: usize = 0;
        for ([_][2]usize{ .{ 3, 4 }, .{ 4, 3 }, .{ 3, 3 } }) |mn| {
            try luFactor(T, .zero, &ws, .{ .ptr = &A, .rows = mn[0], .cols = mn[1], .ld = mn[0], .layout = .col_major }, .{ .ptr = &lu, .rows = mn[0], .cols = mn[1], .ld = mn[0], .layout = .col_major }, &piv, true, 1, &info);
            try testing.expectEqual(@as(usize, 0), info);
            try testing.expectEqual(@as(usize, 1), piv[0]);
        }
    }
}

// An infinite diagonal entry passes the `d > 0` pivot test; it is reported
// as a failed pivot (info = its 1-based index) rather than a "successful"
// factor with an infinite L[k,k]. A NaN diagonal already fails.
fn checkCholeskyLeafSizes(comptime T: type) !void {
    const B = jabr.Blas3(T);
    const ops = FactorOps(T);
    const R = ops.RealScalar;
    const allocator = testing.allocator;
    var ws1 = try B.Workspace.init(allocator, testing.io, 1);
    defer ws1.deinit();
    var ws3 = try B.Workspace.init(allocator, testing.io, 3);
    defer ws3.deinit();
    const cplx = comptime R != T;
    // Sizes around the SIMD vector widths, the 64-wide leaf and the first
    // recursion levels above it.
    for ([_]usize{ 1, 3, 8, 15, 16, 17, 31, 33, 47, 63, 64, 65, 97, 130 }) |n| {
        const ld = n + 3;
        const A = try allocator.alloc(T, ld * n);
        defer allocator.free(A);
        const L1 = try allocator.alloc(T, ld * n);
        defer allocator.free(L1);
        const L3 = try allocator.alloc(T, ld * n);
        defer allocator.free(L3);
        var s: u64 = 0x2545f4914f6cdd1d +% @as(u64, n);
        for (0..n) |j| for (j..n) |i| {
            s = s *% 6364136223846793005 +% 1442695040888963407;
            const u = @as(f64, @floatFromInt((s >> 33) & 0xffff)) / 65536.0 - 0.5;
            const im: f64 = if (cplx and i != j) 0.5 - u else 0;
            const re: f64 = if (i == j) @as(f64, @floatFromInt(n)) + 1 + u else u;
            A[i + j * ld] = compactTestScalar(T, re, im);
            A[j + i * ld] = compactTestScalar(T, re, -im);
        };
        const aref = B.MatRef{ .ptr = A.ptr, .rows = n, .cols = n, .ld = ld, .layout = .col_major };
        const l1 = B.MatMut{ .ptr = L1.ptr, .rows = n, .cols = n, .ld = ld, .layout = .col_major };
        const l3 = B.MatMut{ .ptr = L3.ptr, .rows = n, .cols = n, .ld = ld, .layout = .col_major };
        var info: usize = 99;
        try choleskyFactor(T, &ws1, aref, l1, false, true, true, 1, &info);
        try testing.expectEqual(@as(usize, 0), info);
        try choleskyFactor(T, &ws3, aref, l3, false, true, true, 3, &info);
        for (0..n) |j| for (j..n) |i| try expectScalarEq(T, L1[i + j * ld], L3[i + j * ld]);
        // Residual of L L^H against the lower triangle of A.
        const tol: f64 = 64 * @as(f64, @floatFromInt(n + 1)) * @as(f64, @floatCast(std.math.floatEps(R))) * @as(f64, @floatFromInt(n + 1));
        for (0..n) |j| for (j..n) |i| {
            var acc = ops.zero();
            for (0..j + 1) |k| acc = ops.add(acc, ops.mul(L1[i + k * ld], ops.conj(L1[j + k * ld])));
            const err: f64 = @floatCast(factAbs1(T, ops.sub(acc, A[i + j * ld])));
            try testing.expect(err <= tol);
        };
        // A negative diagonal entry fails at its own column, inside a leaf
        // or after a recursion split; without `check` the factorization runs
        // on and reports the same pivot.
        if (n >= 2) {
            const p = n / 2;
            const saved = A[p + p * ld];
            A[p + p * ld] = compactTestScalar(T, -1, 0);
            info = 0;
            try testing.expectError(error.NotPositiveDefinite, choleskyFactor(T, &ws1, aref, l1, false, true, true, 1, &info));
            try testing.expectEqual(p + 1, info);
            info = 0;
            try choleskyFactor(T, &ws1, aref, l1, false, true, false, 1, &info);
            try testing.expectEqual(p + 1, info);
            A[p + p * ld] = saved;
        }
    }
}

fn checkCholeskyTiled(comptime T: type, n: usize) !void {
    const B = jabr.Blas3(T);
    const ops = FactorOps(T);
    const R = ops.RealScalar;
    const allocator = testing.allocator;
    var ws = try B.Workspace.init(allocator, testing.io, 4);
    defer ws.deinit();
    const cplx = comptime R != T;
    const ld = n + 5;
    const A = try allocator.alloc(T, ld * n);
    defer allocator.free(A);
    const L2 = try allocator.alloc(T, ld * n);
    defer allocator.free(L2);
    const L4 = try allocator.alloc(T, ld * n);
    defer allocator.free(L4);
    var s: u64 = 0x853c49e6748fea9b +% @as(u64, n);
    for (0..n) |j| for (j..n) |i| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const u = @as(f64, @floatFromInt((s >> 33) & 0xffff)) / 65536.0 - 0.5;
        const im: f64 = if (cplx and i != j) 0.25 - 0.5 * u else 0;
        const re: f64 = if (i == j) @as(f64, @floatFromInt(n)) + 1 + u else u;
        A[i + j * ld] = compactTestScalar(T, re, im);
        A[j + i * ld] = compactTestScalar(T, re, -im);
    };
    const aref = B.MatRef{ .ptr = A.ptr, .rows = n, .cols = n, .ld = ld, .layout = .col_major };
    const l2 = B.MatMut{ .ptr = L2.ptr, .rows = n, .cols = n, .ld = ld, .layout = .col_major };
    const l4 = B.MatMut{ .ptr = L4.ptr, .rows = n, .cols = n, .ld = ld, .layout = .col_major };
    var info: usize = 99;
    try choleskyFactor(T, &ws, aref, l2, false, true, true, 2, &info);
    try testing.expectEqual(@as(usize, 0), info);
    try choleskyFactor(T, &ws, aref, l4, false, true, true, 4, &info);
    try testing.expectEqual(@as(usize, 0), info);
    // The tiled schedule's result does not depend on the thread count.
    for (0..n) |j| for (j..n) |i| try expectScalarEq(T, L2[i + j * ld], L4[i + j * ld]);
    const tol: f64 = 64 * @as(f64, @floatFromInt(n + 1)) * @as(f64, @floatCast(std.math.floatEps(R))) * @as(f64, @floatFromInt(n + 1));
    var j: usize = 0;
    while (j < n) : (j += 7) {
        for (j..n) |i| {
            var acc = ops.zero();
            for (0..j + 1) |k| acc = ops.add(acc, ops.mul(L4[i + k * ld], ops.conj(L4[j + k * ld])));
            const err: f64 = @floatCast(factAbs1(T, ops.sub(acc, A[i + j * ld])));
            try testing.expect(err <= tol);
        }
    }
    // Aliased input (factor in place, threaded mirror/zero pass): lower and
    // upper storage with junk in the other triangle and, for complex, in the
    // diagonal's imaginary part, must give L4 with a zeroed upper triangle.
    for ([_]bool{ false, true }) |up| {
        for (0..n) |jj| for (0..n) |ii| {
            const keep = if (up) ii <= jj else ii >= jj;
            L2[ii + jj * ld] = if (keep) A[ii + jj * ld] else compactTestScalar(T, 7, 3);
            if (comptime cplx) {
                if (ii == jj) L2[ii + jj * ld].im = 0.5;
            }
        };
        const a2 = B.MatRef{ .ptr = L2.ptr, .rows = n, .cols = n, .ld = ld, .layout = .col_major };
        try choleskyFactor(T, &ws, a2, l2, up, true, true, 4, &info);
        try testing.expectEqual(@as(usize, 0), info);
        for (0..n) |jj| for (0..n) |ii| {
            if (ii < jj) try expectScalarEq(T, ops.zero(), L2[ii + jj * ld]) else try expectScalarEq(T, L4[ii + jj * ld], L2[ii + jj * ld]);
        };
    }
    // Failed pivots in a late tile: `check` aborts the task graph, no check
    // runs on; both report the failing column.
    const p = n - n / 3;
    A[p + p * ld] = compactTestScalar(T, -1, 0);
    info = 0;
    try testing.expectError(error.NotPositiveDefinite, choleskyFactor(T, &ws, aref, l4, false, true, true, 4, &info));
    try testing.expectEqual(p + 1, info);
    info = 0;
    try choleskyFactor(T, &ws, aref, l4, false, true, false, 4, &info);
    try testing.expectEqual(p + 1, info);
}

test "dense factorization: tiled threaded cholesky" {
    try checkCholeskyTiled(f64, 300);
    try checkCholeskyTiled(f32, 530);
    try checkCholeskyTiled(jabr.ComplexF64, 261);
    try checkCholeskyTiled(jabr.ComplexF32, 900);
}

fn checkSymmetryAndCompact(comptime T: type) !void {
    const B = jabr.Blas3(T);
    const ops = FactorOps(T);
    const cplx = comptime ops.RealScalar != T;
    const allocator = testing.allocator;
    var ws = try B.Workspace.init(allocator, testing.io, 4);
    defer ws.deinit();
    const n: usize = 300;
    const ld = n + 3;
    const A = try allocator.alloc(T, ld * n);
    defer allocator.free(A);
    var s: u64 = 0x9e3779b97f4a7c15;
    for (0..n) |j| for (j..n) |i| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const u = @as(f64, @floatFromInt((s >> 33) & 0xffff)) / 65536.0 - 0.5;
        const im: f64 = if (cplx and i != j) u * 0.5 else 0;
        A[i + j * ld] = compactTestScalar(T, u, im);
        A[j + i * ld] = compactTestScalar(T, u, -im);
    };
    const ar = B.MatRef{ .ptr = A.ptr, .rows = n, .cols = n, .ld = ld, .layout = .col_major };
    for ([_]usize{ 1, 4 }) |th| {
        var r = try symmetryCheck(T, &ws, ar, null, th);
        try testing.expect(r.herm and r.sym == !cplx);
        {
            // The fused copy of the lower triangle.
            const O = try allocator.alloc(T, (n + 1) * n);
            defer allocator.free(O);
            const om = B.MatMut{ .ptr = O.ptr, .rows = n, .cols = n, .ld = n + 1, .layout = .col_major };
            r = try symmetryCheck(T, &ws, ar, om, th);
            try testing.expect(r.herm);
            for (0..n) |j| for (j..n) |i| try expectScalarEq(T, A[i + j * ld], O[i + j * (n + 1)]);
            try testing.expectError(error.InvalidArgument, symmetryCheck(T, &ws, ar, B.MatMut{ .ptr = A.ptr, .rows = n, .cols = n, .ld = ld, .layout = .col_major }, th));
        }
        // A NaN matches a NaN.
        const nan = std.math.nan(ops.RealScalar);
        const keep_a = A[250 + 3 * ld];
        const keep_b = A[3 + 250 * ld];
        A[250 + 3 * ld] = compactTestScalar(T, nan, 0);
        A[3 + 250 * ld] = compactTestScalar(T, nan, 0);
        r = try symmetryCheck(T, &ws, ar, null, th);
        try testing.expect(r.herm);
        // One mismatching entry deep in the lower triangle.
        A[250 + 3 * ld] = compactTestScalar(T, 2, 0);
        r = try symmetryCheck(T, &ws, ar, null, th);
        try testing.expect(!r.herm and !r.sym);
        A[250 + 3 * ld] = keep_a;
        A[3 + 250 * ld] = keep_b;
        if (comptime cplx) {
            // A non-real diagonal entry is not Hermitian (but symmetric
            // checks ignore the diagonal).
            const d = A[7 + 7 * ld];
            A[7 + 7 * ld].im = 0.25;
            r = try symmetryCheck(T, &ws, ar, null, th);
            try testing.expect(!r.herm);
            A[7 + 7 * ld] = d;
            // A complex symmetric (non-Hermitian) matrix.
            for (0..n) |j| for (j + 1..n) |i| {
                A[j + i * ld] = A[i + j * ld];
            };
            r = try symmetryCheck(T, &ws, ar, null, th);
            try testing.expect(!r.herm and r.sym);
            for (0..n) |j| for (j + 1..n) |i| {
                A[j + i * ld] = ops.conj(A[i + j * ld]);
            };
        }
    }
    // In-place compaction to ld = m, serial and threaded.
    const m: usize = 290;
    const cols: usize = 257;
    for ([_]usize{ 1, 4 }) |th| {
        for ([_]usize{ m, m + 1, m + 8, m + 40 }) |ldp| {
            const buf = try allocator.alloc(T, ldp * cols);
            defer allocator.free(buf);
            for (0..cols) |j| for (0..m) |i| {
                buf[i + j * ldp] = compactTestScalar(T, @floatFromInt(i + 1000 * j), 1);
            };
            try compactColumns(T, &ws, buf.ptr, m, cols, ldp, th);
            for (0..cols) |j| for (0..m) |i| {
                try expectScalarEq(T, compactTestScalar(T, @floatFromInt(i + 1000 * j), 1), buf[i + j * m]);
            };
        }
    }
}

test "dense factorization: symmetry check and column compaction" {
    try checkSymmetryAndCompact(f64);
    try checkSymmetryAndCompact(f32);
    try checkSymmetryAndCompact(jabr.ComplexF64);
}

test "dense factorization: cholesky across leaf and vector-width sizes" {
    try checkCholeskyLeafSizes(f32);
    try checkCholeskyLeafSizes(f64);
    try checkCholeskyLeafSizes(jabr.ComplexF32);
    try checkCholeskyLeafSizes(jabr.ComplexF64);
}

fn checkBunchKaufmanPanelSizes(comptime T: type) !void {
    const B = jabr.Blas3(T);
    const allocator = testing.allocator;
    var ws = try B.Workspace.init(allocator, testing.io, 1);
    defer ws.deinit();
    // Sizes past one 32-column panel, with row counts that leave every
    // vector/scalar tail of the panel update.
    for ([_]usize{ 37, 70, 133 }) |n| {
        const A = try allocator.alloc(T, n * n);
        defer allocator.free(A);
        const L = try allocator.alloc(T, n * n);
        defer allocator.free(L);
        const D = try allocator.alloc(T, n * n);
        defer allocator.free(D);
        const perm = try allocator.alloc(usize, n);
        defer allocator.free(perm);
        const blk = try allocator.alloc(u8, n);
        defer allocator.free(blk);
        var s: u64 = 0x9e3779b97f4a7c15 +% @as(u64, n);
        for (0..n) |j| for (j..n) |i| {
            s = s *% 6364136223846793005 +% 1442695040888963407;
            const u: T = @floatCast(@as(f64, @floatFromInt((s >> 33) & 0xffff)) / 65536.0 - 0.5);
            A[i + j * n] = u;
            A[j + i * n] = u;
        };
        var info: usize = 0;
        try ldltFactor(T, .zero, &ws, .{ .ptr = A.ptr, .rows = n, .cols = n, .ld = n, .layout = .col_major }, .{ .ptr = L.ptr, .rows = n, .cols = n, .ld = n, .layout = .col_major }, .{ .ptr = D.ptr, .rows = n, .cols = n, .ld = n, .layout = .col_major }, perm, blk, false, false, true, true, 1, &info);
        try testing.expectEqual(@as(usize, 0), info);
        // A[perm, perm] = L D L^T (D block diagonal, at most 2x2 blocks).
        const tol: f64 = 1000 * @as(f64, @floatFromInt(n)) * @as(f64, @floatCast(std.math.floatEps(T)));
        for (0..n) |j| for (j..n) |i| {
            var acc: f64 = 0;
            for (0..n) |k| {
                const k0 = if (k > 0) k - 1 else 0;
                for (k0..@min(n, k + 2)) |q| {
                    acc += @as(f64, L[i + k * n]) * @as(f64, D[k + q * n]) * @as(f64, L[j + q * n]);
                }
            }
            const want: f64 = A[perm[i] + perm[j] * n];
            try testing.expect(@abs(acc - want) <= tol);
        };
    }
}

test "dense factorization: bunch-kaufman across panel and vector-tail sizes" {
    try checkBunchKaufmanPanelSizes(f32);
    try checkBunchKaufmanPanelSizes(f64);
}

test "dense factorization: cholesky fails an infinite diagonal pivot" {
    inline for (.{ f32, f64, jabr.ComplexF32, jabr.ComplexF64 }) |T| {
        const Bl = jabr.Blas3(T);
        var ws = try Bl.Workspace.init(testing.allocator, testing.io, 1);
        defer ws.deinit();
        const inf = std.math.inf(f64);
        const nan = std.math.nan(f64);
        const cases = [_]struct { d: [3]f64, info: usize }{
            .{ .d = .{ inf, 2, 3 }, .info = 1 },
            .{ .d = .{ 2, 3, inf }, .info = 3 },
            .{ .d = .{ 2, nan, 3 }, .info = 2 },
            .{ .d = .{ 2, 3, 4 }, .info = 0 },
        };
        for (cases) |cs| {
            var A: [9]T = undefined;
            for (&A, 0..) |*a, idx| {
                const i = idx % 3;
                const j = idx / 3;
                a.* = compactTestScalar(T, if (i == j) cs.d[i] else 0.5, 0);
            }
            var L: [9]T = undefined;
            const aref = Bl.MatRef{ .ptr = &A, .rows = 3, .cols = 3, .ld = 3, .layout = .col_major };
            const lmut = Bl.MatMut{ .ptr = &L, .rows = 3, .cols = 3, .ld = 3, .layout = .col_major };
            var info: usize = 99;
            try choleskyFactor(T, &ws, aref, lmut, false, true, false, 1, &info);
            try testing.expectEqual(cs.info, info);
            if (cs.info != 0) {
                try testing.expectError(error.NotPositiveDefinite, choleskyFactor(T, &ws, aref, lmut, false, true, true, 1, &info));
                try testing.expectEqual(cs.info, info);
            }
        }
    }
}

// A subnormal complex diagonal entry over a normal column: |alpha| carries
// only a subnormal's few bits, and the reflector's alpha / |alpha| was off
// unit modulus, so |R[0,0]| came out ~4% below the column norm (1.0714 for
// sqrt(1.25)). Unpivoted and pivoted QR share the reflector.
test "dense factorization: qr of a column with a subnormal complex diagonal" {
    inline for (.{ f32, f64, jabr.ComplexF32, jabr.ComplexF64 }) |T| {
        const R = FactorOps(T).RealScalar;
        const tm = std.math.floatTrueMin(R);
        const Bl = jabr.Blas3(T);
        var ws = try Bl.Workspace.init(testing.allocator, testing.io, 1);
        defer ws.deinit();
        const x0 = compactTestScalar(T, 0, 0);
        var A = [_]T{ x0, compactTestScalar(T, 1, 0), compactTestScalar(T, 0, 0.5) };
        if (T == f32 or T == f64) {
            A[0] = 3 * tm;
            A[2] = 0.5;
        } else A[0] = .{ .re = 3 * tm, .im = 6 * tm };
        const want = @sqrt(@as(R, 1.25));
        for ([_]bool{ false, true }) |pivot| {
            var out: [3]T = undefined;
            var tau: [1]T = undefined;
            var piv: [1]usize = undefined;
            var info: usize = 0;
            try qrFactor(T, .zero, &ws, .{ .ptr = &A, .rows = 3, .cols = 1, .ld = 3, .layout = .col_major }, .{ .ptr = &out, .rows = 3, .cols = 1, .ld = 3, .layout = .col_major }, &tau, &piv, pivot, 1, &info);
            try testing.expectApproxEqRel(want, FactorOps(T).absVal(out[0]), 4 * std.math.floatEps(R));
        }
    }
}

// Column norms past sqrt(floatMax) (f32: 1.8e19): the downdate squares the
// ratio of norms, not the norms, and the factorization stays exact.
test "dense factorization: pivoted qr with column norms near floatMax" {
    inline for (.{ f32, f64, jabr.ComplexF32, jabr.ComplexF64 }) |T| {
        const R = FactorOps(T).RealScalar;
        const sc: R = std.math.floatMax(R) / 8;
        const Bl = jabr.Blas3(T);
        var ws = try Bl.Workspace.init(testing.allocator, testing.io, 1);
        defer ws.deinit();
        const m = 6;
        const n = 5;
        var A: [m * n]T = undefined;
        for (0..n) |j| for (0..m) |i| {
            const v: R = @as(R, @floatFromInt((i * 7 + j * 3) % 11)) / 11 - 0.4;
            A[i + j * m] = compactTestScalar(T, v * sc, if (i == j) 0.1 * sc else 0);
        };
        var out: [m * n]T = undefined;
        var tau: [n]T = undefined;
        var piv: [n]usize = undefined;
        var info: usize = 0;
        try qrFactor(T, .zero, &ws, .{ .ptr = &A, .rows = m, .cols = n, .ld = m, .layout = .col_major }, .{ .ptr = &out, .rows = m, .cols = n, .ld = m, .layout = .col_major }, &tau, &piv, true, 1, &info);
        var k: usize = 0;
        while (k < n) : (k += 1) {
            const d = FactorOps(T).absVal(out[k + k * m]);
            try testing.expect(std.math.isFinite(d) and d > 0);
            if (k > 0) try testing.expect(d <= FactorOps(T).absVal(out[(k - 1) + (k - 1) * m]) * (1 + 16 * std.math.floatEps(R)));
        }
    }
}

// Cholesky and LDLT accept the output as the input (same column-major
// storage, as LU/QR do): the aliased call reads the stored triangle in place
// and matches the copying call bitwise, for either triangle and a padded ld.
// Overlapping input with another layout or ld is rejected.
test "dense factorization: cholesky and ldlt with the output as input" {
    // Instantiating Blas3 for five types in one comptime loop runs the cache
    // table lookup once per type.
    @setEvalBranchQuota(100_000);
    inline for (.{ f32, f64, jabr.ComplexF32, jabr.ComplexF64, Quad }) |T| {
        const Bl = jabr.Blas3(T);
        const cplx = comptime @typeInfo(T) != .float and T != Quad;
        var ws = try Bl.Workspace.init(testing.allocator, testing.io, 2);
        defer ws.deinit();
        for ([_]usize{ 1, 9, 70 }) |n| {
            const ld = n + 3;
            const len = ld * n;
            const A = try testing.allocator.alloc(T, len);
            defer testing.allocator.free(A);
            // Hermitian, diagonally dominant; indefinite diagonal signs for
            // LDLT come from the pivoted cases below reusing it.
            for (0..n) |j| for (0..ld) |i| {
                const v: f64 = if (i >= n) 7 else if (i == j) @as(f64, @floatFromInt(2 * n + j)) else @as(f64, @floatFromInt((3 * i + 5 * j) % 11)) / 11.0 - 0.5;
                const im: f64 = if (i >= n or i == j) 0 else if (i > j) 0.25 else -0.25;
                A[i + j * ld] = compactTestScalar(T, v, if (i >= n) 0 else im);
            };
            // Make it Hermitian by value: the upper triangle mirrors the lower.
            for (0..n) |j| for (0..j) |i| {
                const low = A[j + i * ld];
                A[i + j * ld] = if (cplx) .{ .re = low.re, .im = -low.im } else low;
            };
            const aref = Bl.MatRef{ .ptr = A.ptr, .rows = n, .cols = n, .ld = ld, .layout = .col_major };
            const ref = try testing.allocator.alloc(T, len);
            defer testing.allocator.free(ref);
            const got = try testing.allocator.alloc(T, len);
            defer testing.allocator.free(got);
            const D1 = try testing.allocator.alloc(T, n * n);
            defer testing.allocator.free(D1);
            const D2 = try testing.allocator.alloc(T, n * n);
            defer testing.allocator.free(D2);
            var perm1: [70]usize = undefined;
            var perm2: [70]usize = undefined;
            var blk1: [70]u8 = undefined;
            var blk2: [70]u8 = undefined;
            for ([_]bool{ false, true }) |upper| {
                const rmut = Bl.MatMut{ .ptr = ref.ptr, .rows = n, .cols = n, .ld = ld, .layout = .col_major };
                const gmut = Bl.MatMut{ .ptr = got.ptr, .rows = n, .cols = n, .ld = ld, .layout = .col_major };
                const gref = Bl.MatRef{ .ptr = got.ptr, .rows = n, .cols = n, .ld = ld, .layout = .col_major };
                var inf1: usize = 0;
                var inf2: usize = 0;
                // Cholesky.
                @memset(ref, compactTestScalar(T, 3, 0));
                try choleskyFactor(T, &ws, aref, rmut, upper, true, true, 2, &inf1);
                @memcpy(got, A);
                try choleskyFactor(T, &ws, gref, gmut, upper, true, true, 2, &inf2);
                try testing.expectEqual(inf1, inf2);
                for (0..n) |j| for (0..n) |i| try expectScalarEq(T, ref[i + j * ld], got[i + j * ld]);
                // LDLT: unpivoted and pivoted, dense D.
                for ([_]bool{ false, true }) |pivot| {
                    const d1 = Bl.MatMut{ .ptr = D1.ptr, .rows = n, .cols = n, .ld = n, .layout = .col_major };
                    const d2 = Bl.MatMut{ .ptr = D2.ptr, .rows = n, .cols = n, .ld = n, .layout = .col_major };
                    try ldltFactor(T, .zero, &ws, aref, rmut, d1, perm1[0..n], blk1[0..n], upper, true, pivot, true, 2, &inf1);
                    @memcpy(got, A);
                    try ldltFactor(T, .zero, &ws, gref, gmut, d2, perm2[0..n], blk2[0..n], upper, true, pivot, true, 2, &inf2);
                    try testing.expectEqual(inf1, inf2);
                    try testing.expectEqualSlices(usize, perm1[0..n], perm2[0..n]);
                    for (0..n) |j| for (j..n) |i| try expectScalarEq(T, ref[i + j * ld], got[i + j * ld]);
                    for (D1, D2) |x, y| try expectScalarEq(T, x, y);
                }
                // LDLT with compact D.
                var dd1: [70]T = undefined;
                var ds1: [70]T = undefined;
                var dd2: [70]T = undefined;
                var ds2: [70]T = undefined;
                try ldltFactorCompact(T, .zero, &ws, aref, rmut, dd1[0..n], ds1[0..n], perm1[0..n], blk1[0..n], upper, true, true, 2, &inf1);
                @memcpy(got, A);
                try ldltFactorCompact(T, .zero, &ws, gref, gmut, dd2[0..n], ds2[0..n], perm2[0..n], blk2[0..n], upper, true, true, 2, &inf2);
                try testing.expectEqual(inf1, inf2);
                try testing.expectEqualSlices(usize, perm1[0..n], perm2[0..n]);
                for (0..n) |j| for (j..n) |i| try expectScalarEq(T, ref[i + j * ld], got[i + j * ld]);
                for (dd1[0..n], dd2[0..n]) |x, y| try expectScalarEq(T, x, y);
                for (ds1[0..n], ds2[0..n]) |x, y| try expectScalarEq(T, x, y);
            }
            // Same start, different ld or layout: overlapping, rejected.
            if (n > 1) {
                var info: usize = 0;
                const gmut = Bl.MatMut{ .ptr = got.ptr, .rows = n, .cols = n, .ld = ld, .layout = .col_major };
                const bad_ld = Bl.MatRef{ .ptr = got.ptr, .rows = n, .cols = n, .ld = ld + 1, .layout = .col_major };
                const bad_layout = Bl.MatRef{ .ptr = got.ptr, .rows = n, .cols = n, .ld = ld, .layout = .row_major };
                try testing.expectError(error.InvalidArgument, choleskyFactor(T, &ws, bad_ld, gmut, false, true, true, 1, &info));
                try testing.expectError(error.InvalidArgument, choleskyFactor(T, &ws, bad_layout, gmut, false, true, true, 1, &info));
                const d2 = Bl.MatMut{ .ptr = D2.ptr, .rows = n, .cols = n, .ld = n, .layout = .col_major };
                try testing.expectError(error.InvalidArgument, ldltFactor(T, .zero, &ws, bad_ld, gmut, d2, perm2[0..n], blk2[0..n], false, true, true, true, 1, &info));
            }
        }
    }
}
