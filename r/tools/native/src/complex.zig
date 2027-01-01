//! Minimal dependency-free complex scalar type for `jabr.Blas3`.
//!
//! It implements the `ScalarOps` protocol (including optional conjugation and
//! real-part projection) so all BLAS-3 kernels work unchanged for complex
//! scalars with the packed/blocked driver.

const std = @import("std");

const builtin = @import("builtin");

/// Whether `Real` can be a field of an `extern` (C-layout) struct. `f80` is
/// a C type (`long double`) only on x86.
fn cLayoutOk(comptime Real: type) bool {
    return Real != f80 or builtin.cpu.arch.isX86();
}

pub fn Complex(comptime Real: type) type {
    comptime {
        if (@typeInfo(Real) != .float)
            @compileError("Complex(Real) expects a floating-point Real type");
    }
    // `extern` fixes the {re, im} memory layout so buffers are shared with
    // C and with Julia's `Complex{T}` through the C ABI. Where `f80` is not a
    // C type, Zig rejects it in extern structs; the plain struct used there
    // is checked below to have the same {re, im} layout, so the C ABI passes
    // it by pointer unchanged.
    const T = if (comptime cLayoutOk(Real)) extern struct {
        re: Real,
        im: Real,
        const M = Methods(@This(), Real);
        pub const Base = Real;
        pub const zero = M.zero;
        pub const one = M.one;
        pub const fromReal = M.fromReal;
        pub const add = M.add;
        pub const sub = M.sub;
        pub const mul = M.mul;
        pub const div = M.div;
        pub const mulAdd = M.mulAdd;
        pub const neg = M.neg;
        pub const isZero = M.isZero;
        pub const isOne = M.isOne;
        pub const conj = M.conj;
        pub const realPart = M.realPart;
        pub const imagPart = M.imagPart;
        pub const absVal = M.absVal;
        pub const realVal = M.realVal;
    } else struct {
        re: Real,
        im: Real,
        const M = Methods(@This(), Real);
        pub const Base = Real;
        pub const zero = M.zero;
        pub const one = M.one;
        pub const fromReal = M.fromReal;
        pub const add = M.add;
        pub const sub = M.sub;
        pub const mul = M.mul;
        pub const div = M.div;
        pub const mulAdd = M.mulAdd;
        pub const neg = M.neg;
        pub const isZero = M.isZero;
        pub const isOne = M.isOne;
        pub const conj = M.conj;
        pub const realPart = M.realPart;
        pub const imagPart = M.imagPart;
        pub const absVal = M.absVal;
        pub const realVal = M.realVal;
    };
    comptime {
        if (@offsetOf(T, "re") != 0 or @offsetOf(T, "im") != @sizeOf(Real) or
            @sizeOf(T) != 2 * @sizeOf(Real))
            @compileError("Complex(Real) must be laid out as {re, im}");
    }
    return T;
}

/// Arithmetic shared by both layouts of `Complex(Real)`.
fn Methods(comptime Self: type, comptime Real: type) type {
    return struct {
        pub inline fn zero() Self {
            return .{ .re = 0, .im = 0 };
        }
        pub inline fn one() Self {
            return .{ .re = 1, .im = 0 };
        }
        pub inline fn fromReal(r: Real) Self {
            return .{ .re = r, .im = 0 };
        }
        pub inline fn add(a: Self, b: Self) Self {
            return .{ .re = a.re + b.re, .im = a.im + b.im };
        }
        pub inline fn sub(a: Self, b: Self) Self {
            return .{ .re = a.re - b.re, .im = a.im - b.im };
        }
        pub inline fn mul(a: Self, b: Self) Self {
            return .{
                .re = a.re * b.re - a.im * b.im,
                .im = a.re * b.im + a.im * b.re,
            };
        }
        /// Smith's scaled division: avoids the spurious overflow/underflow of
        /// forming |b|^2 directly (e.g. TRSM with tiny or huge diagonals).
        pub inline fn div(a_in: Self, b_in: Self) Self {
            if (b_in.im == 0) return .{ .re = a_in.re / b_in.re, .im = a_in.im / b_in.re };
            if (b_in.re == 0) return .{ .re = a_in.im / b_in.im, .im = -a_in.re / b_in.im };
            // Smith's denominator |b|max + |b|min * r and numerators
            // a.x + a.y * r reach twice their largest operand: halve operands
            // beyond floatMax / 2 first (exact), or 1 / (1e308 + 1e308i)
            // came out 0 and (1e308 + 1e308i) / (1 + i) infinite.
            const half_max = std.math.floatMax(Real) / 2;
            var a = a_in;
            var b = b_in;
            var post: Real = 1;
            if (@max(@abs(b.re), @abs(b.im)) > half_max) {
                b = .{ .re = b.re * 0.5, .im = b.im * 0.5 };
                a = .{ .re = a.re * 0.5, .im = a.im * 0.5 };
            }
            if (@max(@abs(a.re), @abs(a.im)) > half_max) {
                a = .{ .re = a.re * 0.5, .im = a.im * 0.5 };
                post = 2;
            }
            const q = smith(a, b);
            if (post == 1) return q;
            return .{ .re = q.re * post, .im = q.im * post };
        }
        inline fn smith(a: Self, b: Self) Self {
            if (@abs(b.re) >= @abs(b.im)) {
                const r = b.im / b.re;
                const den = b.re + b.im * r;
                return .{
                    .re = (a.re + a.im * r) / den,
                    .im = (a.im - a.re * r) / den,
                };
            } else {
                if (b.re == 0) return .{ .re = a.im / b.im, .im = -a.re / b.im };
                const r = b.re / b.im;
                const den = b.re * r + b.im;
                return .{
                    .re = (a.re * r + a.im) / den,
                    .im = (a.im * r - a.re) / den,
                };
            }
        }
        pub inline fn mulAdd(a: Self, b: Self, c: Self) Self {
            return .{
                .re = a.re * b.re - a.im * b.im + c.re,
                .im = a.re * b.im + a.im * b.re + c.im,
            };
        }
        pub inline fn neg(a: Self) Self {
            return .{ .re = -a.re, .im = -a.im };
        }
        pub inline fn isZero(a: Self) bool {
            return a.re == 0 and a.im == 0;
        }
        pub inline fn isOne(a: Self) bool {
            return a.re == 1 and a.im == 0;
        }
        pub inline fn conj(a: Self) Self {
            return .{ .re = a.re, .im = -a.im };
        }
        pub inline fn realPart(a: Self) Self {
            return .{ .re = a.re, .im = 0 };
        }
        pub inline fn imagPart(a: Self) Real {
            return a.im;
        }
        /// Euclidean magnitude (scaled to avoid overflow/underflow). Follows
        /// IEEE hypot for non-finite parts: Inf if either part is infinite,
        /// else NaN if either is NaN (`@max` alone would drop a NaN part).
        pub inline fn absVal(a: Self) Real {
            const ar = @abs(a.re);
            const ai = @abs(a.im);
            if (std.math.isInf(ar) or std.math.isInf(ai)) return std.math.inf(Real);
            if (std.math.isNan(ar) or std.math.isNan(ai)) return std.math.nan(Real);
            const m = @max(ar, ai);
            if (m == 0) return 0;
            const r = @min(ar, ai) / m;
            return m * @sqrt(1 + r * r);
        }
        pub inline fn realVal(a: Self) Real {
            return a.re;
        }
    };
}

pub const ComplexF32 = Complex(f32);
pub const ComplexF64 = Complex(f64);

test "complex division is scaled (no spurious overflow/underflow)" {
    const C = Complex(f64);
    const cases = [_][3]C{
        .{ .{ .re = 1e-170, .im = 0 }, .{ .re = 1e-170, .im = 0 }, .{ .re = 1, .im = 0 } },
        .{ .{ .re = 1, .im = 0 }, .{ .re = 1e200, .im = 0 }, .{ .re = 1e-200, .im = 0 } },
        .{ .{ .re = 1e-170, .im = 1e-170 }, .{ .re = 1e-170, .im = 1e-170 }, .{ .re = 1, .im = 0 } },
        .{ .{ .re = 1e200, .im = 0 }, .{ .re = 0, .im = 1e200 }, .{ .re = 0, .im = -1 } },
        .{ .{ .re = 3, .im = 4 }, .{ .re = 1, .im = 2 }, .{ .re = 2.2, .im = -0.4 } },
    };
    for (cases) |c| {
        const q = c[0].div(c[1]);
        try std.testing.expectApproxEqRel(c[2].re, q.re, 1e-14);
        try std.testing.expectApproxEqAbs(c[2].im, q.im, 1e-14 * @max(1, @abs(c[2].im)));
    }
}

// Operands within a factor 2 of floatMax: Smith's denominator and
// numerators overflowed (1 / (1e308 + 1e308i) was 0, so an LU pivot like
// that zeroed its multipliers; (1e308 + 1e308i) / (1 + i) was infinite).
test "complex division near floatMax" {
    inline for (.{ f32, f64 }) |Re| {
        const C = Complex(Re);
        const h = std.math.floatMax(Re) * 0.6;
        const tol = 8 * std.math.floatEps(Re);
        const cases = [_][3]C{
            .{ .{ .re = h, .im = h }, .{ .re = h, .im = h }, .{ .re = 1, .im = 0 } },
            .{ .{ .re = h, .im = h }, .{ .re = 1, .im = 1 }, .{ .re = h, .im = 0 } },
            .{ .{ .re = h, .im = -h }, .{ .re = 2, .im = -2 }, .{ .re = h / 2, .im = 0 } },
            .{ .{ .re = h, .im = 0 }, .{ .re = h, .im = h }, .{ .re = 0.5, .im = -0.5 } },
            .{ .{ .re = h / 8, .im = 0 }, .{ .re = h, .im = h / 2 }, .{ .re = 0.1, .im = -0.05 } },
            .{ .{ .re = 1, .im = 0 }, .{ .re = h, .im = h }, .{ .re = 0.5 / h, .im = -0.5 / h } },
        };
        for (cases) |c| {
            const q = c[0].div(c[1]);
            const scale = @max(@abs(c[2].re), @abs(c[2].im));
            try std.testing.expect(@abs(q.re - c[2].re) <= tol * scale);
            try std.testing.expect(@abs(q.im - c[2].im) <= tol * scale);
        }
    }
}

test "complex scalar ops" {
    const z = ComplexF64{ .re = 3, .im = 4 };
    const w = ComplexF64{ .re = 1, .im = -2 };
    const p = ComplexF64.mul(z, w);
    try std.testing.expectApproxEqAbs(@as(f64, 11), p.re, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, -2), p.im, 1e-12);
    const q = ComplexF64.div(p, w);
    try std.testing.expectApproxEqAbs(z.re, q.re, 1e-12);
    try std.testing.expectApproxEqAbs(z.im, q.im, 1e-12);
    try std.testing.expectEqual(@as(f64, 0), ComplexF64.realPart(z).im);
}

test "f80 and Complex(f80): {re, im} layout and identical bits on every target" {
    const C = Complex(f80);
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(C, "re"));
    try std.testing.expectEqual(@sizeOf(f80), @offsetOf(C, "im"));
    // Correctly rounded x87-format results, whether computed by x87 hardware
    // or Zig's software f80: Julia's Float80 relies on these being equal.
    var one: f80 = 1;
    var three: f80 = 3;
    _ = .{ &one, &three };
    const third = one / three;
    try std.testing.expectEqual(@as(u80, 0x3FFD_AAAA_AAAA_AAAA_AAAB), @as(u80, @bitCast(third)));
    try std.testing.expectEqual(@as(u80, 0x3FFF_B504_F333_F9DE_6484), @as(u80, @bitCast(@sqrt(one + one))));
    const z = C{ .re = one, .im = three };
    const q = C.div(z, C{ .re = three, .im = one });
    const p = C.mul(q, C{ .re = three, .im = one });
    try std.testing.expectApproxEqRel(one, p.re, 1e-18);
    try std.testing.expectApproxEqRel(three, p.im, 1e-18);
}

test "complex magnitude of non-finite values follows hypot" {
    const C = Complex(f64);
    const nan = std.math.nan(f64);
    const inf = std.math.inf(f64);
    try std.testing.expect(std.math.isNan((C{ .re = nan, .im = 0 }).absVal()));
    try std.testing.expect(std.math.isNan((C{ .re = 0, .im = nan }).absVal()));
    try std.testing.expectEqual(inf, (C{ .re = inf, .im = inf }).absVal());
    try std.testing.expectEqual(inf, (C{ .re = nan, .im = -inf }).absVal());
    try std.testing.expectEqual(@as(f64, 5), (C{ .re = 3, .im = -4 }).absVal());
}
