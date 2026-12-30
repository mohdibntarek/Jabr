//! Scalar operations needed by the dense factorization routines.
//!
//! BLAS-only custom types keep using `ScalarOps(T)` unchanged.  A scalar used
//! with the factorization APIs additionally provides the few operations below
//! (built-in floats and `jabr.Complex(Float)` implement them automatically):
//! `absVal`, `sqrtVal` (for real-like scalars), `realVal`, and an ordering
//! predicate `lt` (or `less`) on the real scalar type.

const std = @import("std");
const scalar_ops = @import("scalar_ops.zig");

pub fn FactorOps(comptime T: type) type {
    const S = scalar_ops.ScalarOps(T);
    const Real = scalar_ops.RealType(T);
    const is_float = @typeInfo(T) == .float;
    const is_real = Real == T;
    return struct {
        pub const Scalar = T;
        pub const RealScalar = Real;
        pub const zero = S.zero;
        pub const one = S.one;
        pub const add = S.add;
        pub const sub = S.sub;
        pub const mul = S.mul;
        pub const div = S.div;
        pub const mulAdd = S.mulAdd;
        pub const neg = S.neg;
        pub const isZero = S.isZero;
        pub const isOne = S.isOne;
        pub const conj = S.conj;
        pub const realPart = S.realPart;
        pub const fromReal = S.fromReal;

        pub inline fn absVal(a: T) Real {
            if (comptime is_float) return @abs(a);
            if (comptime @hasDecl(T, "absVal")) return T.absVal(a);
            if (comptime @hasDecl(T, "abs")) return T.abs(a);
            if (comptime is_real) return if (ltReal(a, zero())) neg(a) else a;
            @compileError("factorization scalar " ++ @typeName(T) ++
                " must define absVal (or abs) returning its real scalar type");
        }

        pub inline fn sqrtVal(a: Real) Real {
            if (comptime @typeInfo(Real) == .float) return @sqrt(a);
            if (comptime @hasDecl(Real, "sqrt")) return Real.sqrt(a);
            if (comptime @hasDecl(Real, "sqrtVal")) return Real.sqrtVal(a);
            @compileError("factorization real scalar " ++ @typeName(Real) ++
                " must define sqrt (or sqrtVal)");
        }

        pub inline fn sqrtScalar(a: Real) T {
            return S.fromReal(sqrtVal(a));
        }

        pub inline fn realVal(a: T) Real {
            if (comptime is_real) return a;
            if (comptime @hasDecl(T, "realVal")) return T.realVal(a);
            if (comptime @hasDecl(T, "real")) return T.real(a);
            @compileError("factorization scalar " ++ @typeName(T) ++
                " must define realVal (or real) returning its real scalar type");
        }

        pub inline fn realScalar(a: T) T {
            return S.fromReal(realVal(a));
        }

        pub inline fn ltReal(a: Real, b: Real) bool {
            if (comptime @typeInfo(Real) == .float) return a < b;
            if (comptime @hasDecl(Real, "lt")) return Real.lt(a, b);
            if (comptime @hasDecl(Real, "less")) return Real.less(a, b);
            if (comptime @hasDecl(Real, "isLess")) return Real.isLess(a, b);
            @compileError("factorization real scalar " ++ @typeName(Real) ++
                " must define lt (or less / isLess)");
        }

        pub inline fn leReal(a: Real, b: Real) bool {
            return ltReal(a, b) or !ltReal(b, a);
        }

        pub inline fn gtReal(a: Real, b: Real) bool {
            return ltReal(b, a);
        }

        pub inline fn geReal(a: Real, b: Real) bool {
            return !ltReal(a, b);
        }

        pub inline fn eqReal(a: Real, b: Real) bool {
            return !ltReal(a, b) and !ltReal(b, a);
        }

        pub inline fn isZeroReal(a: Real) bool {
            if (comptime is_real) return S.isZero(a);
            return eqReal(a, zeroReal());
        }

        pub inline fn zeroReal() Real {
            if (comptime is_real) return S.zero();
            if (comptime @typeInfo(Real) == .float) return @as(Real, 0);
            return FactorOps(Real).zero();
        }

        pub inline fn oneReal() Real {
            if (comptime is_real) return S.one();
            if (comptime @typeInfo(Real) == .float) return @as(Real, 1);
            return FactorOps(Real).one();
        }

        pub inline fn abs2Real(a: T) Real {
            const r = absVal(a);
            return FactorOps(Real).mul(r, r);
        }
    };
}
