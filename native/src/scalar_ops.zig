//! Comptime scalar operations for generic BLAS-3 kernels.
//!
//! Built-in floats use native operators. Any other type can be used as a
//! `Blas3(T)` scalar by providing the static methods listed below. Because all
//! dispatch is selected at comptime, the generic path adds no runtime overhead.
//!
//! Scalars must form a commutative field-like type: the kernels freely reorder
//! products (e.g. TRSM divides on the right), so non-commutative types such as
//! quaternions or matrix-valued scalars are not supported.

const std = @import("std");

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
    };
}
