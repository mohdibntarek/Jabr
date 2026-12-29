//! Comptime scalar operations for generic BLAS-3 kernels.
//!
//! Built-in floats use native operators. Any other type can be used as a
//! `Blas3(T)` scalar by providing the static methods listed below. Because all
//! dispatch is selected at comptime, the generic path adds no runtime overhead.
//!
//! Scalars must form a commutative field-like type: the kernels freely reorder
//! products (e.g. TRSM divides on the right), so non-commutative types such as
//! quaternions or matrix-valued scalars are not supported.
//!
//! Complex-like scalars additionally define `pub const Base = RealType;`,
//! `fromReal(r: Base) T`, `conj(a: T) T`, and `realPart(a: T) T`.  Real-like
//! custom scalars can omit the conjugation helpers; their conjugation and
//! real-part projections are then the identity.

const std = @import("std");

pub fn RealType(comptime T: type) type {
    switch (@typeInfo(T)) {
        .float => return T,
        .@"struct", .@"union", .@"enum", .@"opaque" => {},
        else => @compileError("Blas3 scalar " ++ @typeName(T) ++
            " must be a float or a container type implementing the scalar-ops protocol"),
    }
    if (@hasDecl(T, "Base")) return T.Base;
    return T;
}

pub fn ScalarOps(comptime T: type) type {
    if (@typeInfo(T) == .float) {
        return struct {
            pub inline fn zero() T {
                return @as(T, 0);
            }
            pub inline fn one() T {
                return @as(T, 1);
            }
            pub inline fn add(a: T, b: T) T {
                return a + b;
            }
            pub inline fn sub(a: T, b: T) T {
                return a - b;
            }
            pub inline fn mul(a: T, b: T) T {
                return a * b;
            }
            pub inline fn div(a: T, b: T) T {
                return a / b;
            }
            pub inline fn mulAdd(a: T, b: T, c: T) T {
                return a * b + c;
            }
            pub inline fn neg(a: T) T {
                return -a;
            }
            pub inline fn isZero(a: T) bool {
                return a == 0;
            }
            pub inline fn isOne(a: T) bool {
                return a == 1;
            }
            pub inline fn conj(a: T) T {
                return a;
            }
            pub inline fn realPart(a: T) T {
                return a;
            }
            pub inline fn fromReal(r: T) T {
                return r;
            }
        };
    }

    comptime {
        switch (@typeInfo(T)) {
            .@"struct", .@"union", .@"enum" => {},
            else => @compileError("Blas3 scalar " ++ @typeName(T) ++
                " must be a float type or a struct implementing the ScalarOps protocol"),
        }
        for ([_][]const u8{
            "zero", "one", "add", "sub", "mul", "div", "mulAdd", "neg", "isZero", "isOne",
        }) |name| {
            if (!@hasDecl(T, name)) {
                @compileError("generic Blas3 scalar " ++ @typeName(T) ++
                    " must define static method " ++ name);
            }
        }
        const RT = RealType(T);
        if (RT != T) {
            // Without these, conjugation and Hermitian projection would
            // silently fall back to the identity and give wrong results.
            for ([_][]const u8{ "fromReal", "conj" }) |name| {
                if (!@hasDecl(T, name)) {
                    @compileError("complex Blas3 scalar " ++ @typeName(T) ++
                        " must define static method " ++ name);
                }
            }
        }
    }

    return struct {
        pub inline fn zero() T {
            return T.zero();
        }
        pub inline fn one() T {
            return T.one();
        }
        pub inline fn add(a: T, b: T) T {
            return T.add(a, b);
        }
        pub inline fn sub(a: T, b: T) T {
            return T.sub(a, b);
        }
        pub inline fn mul(a: T, b: T) T {
            return T.mul(a, b);
        }
        pub inline fn div(a: T, b: T) T {
            return T.div(a, b);
        }
        pub inline fn mulAdd(a: T, b: T, c: T) T {
            return T.mulAdd(a, b, c);
        }
        pub inline fn neg(a: T) T {
            return T.neg(a);
        }
        pub inline fn isZero(a: T) bool {
            return T.isZero(a);
        }
        pub inline fn isOne(a: T) bool {
            return T.isOne(a);
        }
        pub inline fn conj(a: T) T {
            if (comptime @hasDecl(T, "conj")) return T.conj(a);
            return a;
        }
        pub inline fn realPart(a: T) T {
            if (comptime @hasDecl(T, "realPart")) return T.realPart(a);
            if (comptime @hasDecl(T, "conj")) {
                return T.div(T.add(a, T.conj(a)), T.add(T.one(), T.one()));
            }
            return a;
        }
        pub inline fn fromReal(r: RealType(T)) T {
            if (comptime RealType(T) == T) return r;
            return T.fromReal(r);
        }
    };
}
