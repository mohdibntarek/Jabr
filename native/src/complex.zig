//! Minimal dependency-free complex scalar type for `jabr.Blas3`.
//!
//! It implements the `ScalarOps` protocol (including optional conjugation and
//! real-part projection) so all BLAS-3 kernels work unchanged for complex
//! scalars with the packed/blocked driver.

const std = @import("std");

pub fn Complex(comptime Real: type) type {
    comptime {
        if (@typeInfo(Real) != .float)
            @compileError("Complex(Real) expects a floating-point Real type");
    }
    // `extern` fixes the {re, im} memory layout so buffers are shared with
    // C and with Julia's `Complex{T}` through the C ABI.
    return extern struct {
        re: Real,
        im: Real,

        const Self = @This();
        pub const Base = Real;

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
        pub inline fn div(a: Self, b: Self) Self {
            if (@abs(b.re) >= @abs(b.im)) {
                if (b.im == 0) return .{ .re = a.re / b.re, .im = a.im / b.re };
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
