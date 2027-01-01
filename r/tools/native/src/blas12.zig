//! BLAS levels 1 and 2 for the Jabr scalar types.
//!
//! `Blas12(T)` (re-exported through `jabr.Blas3(T)`) provides the vector
//! operations (`dotu`, `dotc`, `nrm2`, `asum`, `iamax`, `axpy`, `axpby`,
//! `scal`, `copy`, `swap`, `rot`, `rotm`, `rotg`, `rotmg`) and the
//! matrix-vector operations (`gemv`, `ger`, `symv`, `syr`, `syr2`, `trmv`,
//! `trsv`) on three storage schemes:
//!
//!   * `.dense`: a strided matrix (`MatMut`) in either layout;
//!   * `.band`: BLAS band storage, `A[i][j] = ab[ku + i - j][j]` for the
//!     `m × ab.cols` matrix with `kl` sub- and `ku` super-diagonals (the
//!     band array itself may be row- or column-major);
//!   * `.pack`: one triangle packed column by column (BLAS `xSPMV` order).
//!
//! The level-2 kernels touch only stored entries (O(n·k) for band, n²/2 for
//! packed triangles) and choose the loop order that streams contiguous
//! memory. Vectors are `matrix.Vector`/`ConstVector` with BLAS stride
//! semantics (negative increments allowed). All routines validate sizes and
//! return `error.DimensionMismatch` instead of reading out of bounds.

const std = @import("std");
const jabr = @import("jabr.zig");
const mat = @import("matrix.zig");
const so = @import("scalar_ops.zig");

const Error = jabr.Error;

/// BLAS levels 1 and 2 for scalar type `T` (a float or `jabr.Complex(float)`).
pub fn Blas12(comptime T: type) type {
    @setEvalBranchQuota(20_000);
    const ops = so.ScalarOps(T);
    const R = so.RealType(T);
    const is_cplx = R != T;
    if (@typeInfo(R) != .float)
        @compileError("Blas12 supports float scalars and jabr.Complex(float), got " ++ @typeName(T));
    if (is_cplx and !(@hasField(T, "re") and @hasField(T, "im")))
        @compileError("Blas12 complex scalars need `re`/`im` fields");

    return struct {
        /// Element type.
        pub const Scalar = T;
        /// Real type of `T`.
        pub const Real = R;
        /// Mutable strided vector.
        pub const Vec = mat.Vector(T);
        /// Read-only strided vector.
        pub const ConstVec = mat.ConstVector(T);
        const B3 = jabr.Blas3(T);
        /// Read-only strided matrix descriptor (`Blas3(T).MatRef`).
        pub const MatRef = B3.MatRef;
        /// Mutable strided matrix descriptor (`Blas3(T).MatMut`).
        pub const MatMut = B3.MatMut;

        /// Band matrix: `m × ab.cols` with `kl` sub- and `ku` super-diagonals.
        pub const Band = struct { ab: MatMut, m: usize, kl: usize, ku: usize };
        /// Packed triangle of an `n × n` matrix (column-major packing).
        pub const Packed = struct { data: []T, n: usize, upper: bool };
        /// Matrix operand of a level-2 routine.
        pub const Storage = union(enum) {
            dense: MatMut,
            band: Band,
            pack: Packed,

            /// Read-only dense storage.
            pub fn denseRef(a: MatRef) Storage {
                return .{ .dense = .{ .ptr = @constCast(a.ptr), .rows = a.rows, .cols = a.cols, .ld = a.ld, .layout = a.layout } };
            }
            /// Read-only band storage of an `m × ab.cols` matrix.
            pub fn bandRef(ab: MatRef, m: usize, kl: usize, ku: usize) Storage {
                return .{ .band = .{ .ab = (denseRef(ab)).dense, .m = m, .kl = kl, .ku = ku } };
            }
            /// Read-only packed storage of one triangle of an `n × n` matrix.
            pub fn packedRef(data: []const T, n: usize, upper: bool) Storage {
                return .{ .pack = .{ .data = @constCast(data), .n = n, .upper = upper } };
            }
            /// Logical row count.
            pub fn rows(self: Storage) usize {
                return switch (self) {
                    .dense => |d| d.rows,
                    .band => |b| b.m,
                    .pack => |p| p.n,
                };
            }
            /// Logical column count.
            pub fn cols(self: Storage) usize {
                return switch (self) {
                    .dense => |d| d.cols,
                    .band => |b| b.ab.cols,
                    .pack => |p| p.n,
                };
            }
        };

        // ------------------------------------------------------------------
        // Scalar helpers
        // ------------------------------------------------------------------

        inline fn cj(v: T, c: bool) T {
            return if (c) ops.conj(v) else v;
        }
        inline fn abs1(v: T) R {
            if (is_cplx) return @abs(v.re) + @abs(v.im);
            return @abs(v);
        }
        inline fn fromR(r: R) T {
            return if (is_cplx) ops.fromReal(r) else r;
        }
        inline fn re(v: T) R {
            return if (is_cplx) v.re else v;
        }
        /// Whether `v` has a zero imaginary part (always true for reals).
        inline fn hasZeroImag(v: T) bool {
            if (!is_cplx) return true;
            return v.im == 0;
        }
        /// |v| without overflow.
        fn absT(v: T) R {
            if (!is_cplx) return @abs(v);
            return std.math.hypot(v.re, v.im);
        }

        // ------------------------------------------------------------------
        // Level 1
        // ------------------------------------------------------------------

        const simd = (T == f32 or T == f64);
        const L = if (simd) (std.simd.suggestVectorLength(T) orelse 1) else 1;

        fn checkVec(x: anytype) Error!void {
            if (x.len == 0) return;
            if (x.data.len < try @TypeOf(x).spanLen(x.len, x.inc)) return error.DimensionMismatch;
        }

        fn dotImpl(x: ConstVec, y: ConstVec, comptime conjx: bool) Error!T {
            try checkVec(x);
            try checkVec(y);
            if (x.len != y.len) return error.DimensionMismatch;
            const n = x.len;
            var s = ops.zero();
            var i: usize = 0;
            if (simd and x.inc == 1 and y.inc == 1 and L > 1) {
                var acc: @Vector(L, T) = @splat(0);
                while (i + L <= n) : (i += L) {
                    const a: @Vector(L, T) = x.data[i..][0..L].*;
                    const b: @Vector(L, T) = y.data[i..][0..L].*;
                    acc = @mulAdd(@Vector(L, T), a, b, acc);
                }
                s = @reduce(.Add, acc);
            }
            while (i < n) : (i += 1) s = ops.mulAdd(cj(x.get(i), conjx), y.get(i), s);
            return s;
        }

        /// `Σ x[i] * y[i]`.
        pub fn dotu(x: ConstVec, y: ConstVec) Error!T {
            return dotImpl(x, y, false);
        }
        /// `Σ conj(x[i]) * y[i]` (equals `dotu` for real scalars).
        pub fn dotc(x: ConstVec, y: ConstVec) Error!T {
            return dotImpl(x, y, is_cplx);
        }

        inline fn ssqAdd(scale: *R, ssq: *R, a: R) void {
            if (a == 0) return;
            if (scale.* < a) {
                const r = scale.* / a;
                ssq.* = 1 + ssq.* * r * r;
                scale.* = a;
            } else {
                // `a == scale` adds exactly 1, also for a second infinity
                // (Inf / Inf would make the norm NaN instead of Inf).
                const r = if (a == scale.*) 1 else a / scale.*;
                ssq.* += r * r;
            }
        }

        /// Euclidean norm, scaled so intermediate squares never overflow.
        pub fn nrm2(x: ConstVec) Error!R {
            try checkVec(x);
            var scale: R = 0;
            var ssq: R = 1;
            var i: usize = 0;
            while (i < x.len) : (i += 1) {
                const v = x.get(i);
                if (is_cplx) {
                    ssqAdd(&scale, &ssq, @abs(v.re));
                    ssqAdd(&scale, &ssq, @abs(v.im));
                } else ssqAdd(&scale, &ssq, @abs(v));
            }
            return scale * @sqrt(ssq);
        }

        /// `Σ |re(x[i])| + |im(x[i])|`.
        pub fn asum(x: ConstVec) Error!R {
            try checkVec(x);
            var s: R = 0;
            var i: usize = 0;
            while (i < x.len) : (i += 1) s += abs1(x.get(i));
            return s;
        }

        /// 0-based index of the first maximal `|re| + |im|`, null when empty.
        pub fn iamax(x: ConstVec) Error!?usize {
            try checkVec(x);
            if (x.len == 0) return null;
            var best: usize = 0;
            var m = abs1(x.get(0));
            var i: usize = 1;
            while (i < x.len) : (i += 1) {
                const v = abs1(x.get(i));
                if (v > m) {
                    m = v;
                    best = i;
                }
            }
            return best;
        }

        /// `y = alpha * x + y`.
        pub fn axpy(alpha: T, x: ConstVec, y: Vec) Error!void {
            try checkVec(x);
            try checkVec(y);
            if (x.len != y.len) return error.DimensionMismatch;
            if (ops.isZero(alpha)) return;
            const n = x.len;
            var i: usize = 0;
            if (simd and x.inc == 1 and y.inc == 1 and L > 1) {
                const av: @Vector(L, T) = @splat(alpha);
                while (i + L <= n) : (i += L) {
                    const a: @Vector(L, T) = x.data[i..][0..L].*;
                    const b: @Vector(L, T) = y.data[i..][0..L].*;
                    y.data[i..][0..L].* = @mulAdd(@Vector(L, T), av, a, b);
                }
            }
            while (i < n) : (i += 1) y.set(i, ops.mulAdd(alpha, x.get(i), y.get(i)));
        }

        /// `y = alpha * x + beta * y` (`y` is not read when `beta == 0`).
        pub fn axpby(alpha: T, x: ConstVec, beta: T, y: Vec) Error!void {
            try checkVec(x);
            try checkVec(y);
            if (x.len != y.len) return error.DimensionMismatch;
            var i: usize = 0;
            if (ops.isZero(beta)) {
                while (i < x.len) : (i += 1) y.set(i, ops.mul(alpha, x.get(i)));
            } else {
                while (i < x.len) : (i += 1) y.set(i, ops.mulAdd(alpha, x.get(i), ops.mul(beta, y.get(i))));
            }
        }

        /// `x = alpha * x`.
        pub fn scal(alpha: T, x: Vec) Error!void {
            try checkVec(x);
            var i: usize = 0;
            while (i < x.len) : (i += 1) x.set(i, ops.mul(alpha, x.get(i)));
        }

        /// `y = x` (must not overlap).
        pub fn copy(x: ConstVec, y: Vec) Error!void {
            try checkVec(x);
            try checkVec(y);
            if (x.len != y.len) return error.DimensionMismatch;
            var i: usize = 0;
            while (i < x.len) : (i += 1) y.set(i, x.get(i));
        }

        /// Exchange `x` and `y`.
        pub fn swap(x: Vec, y: Vec) Error!void {
            try checkVec(x);
            try checkVec(y);
            if (x.len != y.len) return error.DimensionMismatch;
            var i: usize = 0;
            while (i < x.len) : (i += 1) {
                const t = x.get(i);
                x.set(i, y.get(i));
                y.set(i, t);
            }
        }

        /// Plane rotation `(x, y) ← (c*x + s*y, c*y - conj(s)*x)`, real `c`.
        pub fn rot(x: Vec, y: Vec, c: R, s: T) Error!void {
            try checkVec(x);
            try checkVec(y);
            if (x.len != y.len) return error.DimensionMismatch;
            const cc = fromR(c);
            const sc = ops.conj(s);
            var i: usize = 0;
            while (i < x.len) : (i += 1) {
                const xi = x.get(i);
                const yi = y.get(i);
                x.set(i, ops.add(ops.mul(cc, xi), ops.mul(s, yi)));
                y.set(i, ops.sub(ops.mul(cc, yi), ops.mul(sc, xi)));
            }
        }

        /// Plane rotation zeroing `b`: `[c s; -conj(s) c] * [a; b] = [r; 0]`
        /// (reference BLAS `xROTG`).
        pub const Givens = struct { c: R, s: T, r: T };
        /// Construct a Givens rotation zeroing `b`: `[c s; -conj(s) c] * [a; b] = [r; 0]`.
        pub fn rotg(a: T, b: T) Givens {
            if (!is_cplx) {
                // Scale by max(|a|, |b|), not |a| + |b|: the sum overflows
                // for |a|, |b| near floatMax (rotg(1e308, 1e308) gave NaN).
                // c and s come from the scaled values, so they stay exact
                // ratios even when r itself is subnormal.
                const aa = @abs(a);
                const ab = @abs(b);
                if (a == 0 and b == 0) return .{ .c = 1, .s = 0, .r = 0 };
                const roe = if (aa > ab) a else b;
                // `!(aa <= ab)` keeps a NaN `a` (@max would drop it).
                const scale = if (!(aa <= ab)) aa else ab;
                const as = a / scale;
                const bs = b / scale;
                var rs = @sqrt(as * as + bs * bs);
                if (roe < 0) rs = -rs;
                return .{ .c = as / rs, .s = bs / rs, .r = scale * rs };
            } else {
                const aa = absT(a);
                if (aa == 0) return .{ .c = 0, .s = ops.one(), .r = b };
                // Work on a and b scaled by an exact power of two so their
                // largest component lies in [0.5, 1): |a| + |b| overflowed
                // near floatMax, and subnormal inputs left |a|, |b| and the
                // norm with so few bits that the rotation was not unitary.
                const m = @max(@max(@abs(a.re), @abs(a.im)), @max(@abs(b.re), @abs(b.im)));
                const e = std.math.frexp(m).exponent;
                const as = T{ .re = std.math.ldexp(a.re, -e), .im = std.math.ldexp(a.im, -e) };
                const bs = T{ .re = std.math.ldexp(b.re, -e), .im = std.math.ldexp(b.im, -e) };
                const aas = absT(as);
                const nrm = std.math.hypot(aas, absT(bs));
                // Phase of the unscaled a (the scaled one can underflow when
                // |a| << |b|); a subnormal a is scaled up first.
                const alpha = if (aa < std.math.floatMin(R)) blk: {
                    const up = std.math.floatFractionalBits(R) + 2;
                    const au = T{ .re = std.math.ldexp(a.re, up), .im = std.math.ldexp(a.im, up) };
                    const aau = absT(au);
                    break :blk T{ .re = au.re / aau, .im = au.im / aau };
                } else T{ .re = a.re / aa, .im = a.im / aa };
                const s = ops.mul(alpha, ops.conj(bs));
                const rn = std.math.ldexp(nrm, e);
                return .{
                    .c = aas / nrm,
                    .s = .{ .re = s.re / nrm, .im = s.im / nrm },
                    .r = .{ .re = alpha.re * rn, .im = alpha.im * rn },
                };
            }
        }

        /// Apply the modified Givens rotation encoded in `param` (`rotmg`):
        /// `x' = h11*x + h12*y`, `y' = h21*x + h22*y`. Real scalars only.
        pub fn rotm(x: Vec, y: Vec, param: [5]R) Error!void {
            if (is_cplx) @compileError("rotm is defined for real scalars");
            try checkVec(x);
            try checkVec(y);
            if (x.len != y.len) return error.DimensionMismatch;
            const flag = param[0];
            if (flag == -2) return;
            var h11: R = undefined;
            var h21: R = undefined;
            var h12: R = undefined;
            var h22: R = undefined;
            if (flag < 0) {
                h11 = param[1];
                h21 = param[2];
                h12 = param[3];
                h22 = param[4];
            } else if (flag == 0) {
                h11 = 1;
                h21 = param[2];
                h12 = param[3];
                h22 = 1;
            } else {
                h11 = param[1];
                h21 = -1;
                h12 = 1;
                h22 = param[4];
            }
            var i: usize = 0;
            while (i < x.len) : (i += 1) {
                const w = x.get(i);
                const z = y.get(i);
                x.set(i, w * h11 + z * h12);
                y.set(i, w * h21 + z * h22);
            }
        }

        /// Result of `rotmg`: updated `d1`, `d2`, `x1` and the `rotm` parameters.
        pub const ModGivens = struct { d1: R, d2: R, x1: R, param: [5]R };
        /// Construct the modified Givens rotation zeroing the second
        /// component of `[sqrt(d1)*x1; sqrt(d2)*y1]` (reference `xROTMG`).
        pub fn rotmg(d1_in: R, d2_in: R, x1_in: R, y1: R) ModGivens {
            if (is_cplx) @compileError("rotmg is defined for real scalars");
            const gam: R = 4096;
            const gamsq = gam * gam;
            const rgamsq = 1 / gamsq;
            var d1 = d1_in;
            var d2 = d2_in;
            var x1 = x1_in;
            var param: [5]R = .{ 0, 0, 0, 0, 0 };
            var h11: R = 0;
            var h12: R = 0;
            var h21: R = 0;
            var h22: R = 0;
            var flag: R = 0;
            if (d1 < 0) {
                flag = -1;
                d1 = 0;
                d2 = 0;
                x1 = 0;
            } else {
                const p2 = d2 * y1;
                if (p2 == 0) {
                    param[0] = -2;
                    return .{ .d1 = d1, .d2 = d2, .x1 = x1, .param = param };
                }
                const p1 = d1 * x1;
                const q2 = p2 * y1;
                const q1 = p1 * x1;
                if (@abs(q1) > @abs(q2)) {
                    h21 = -y1 / x1;
                    h12 = p2 / p1;
                    const u = 1 - h12 * h21;
                    if (u > 0) {
                        flag = 0;
                        d1 /= u;
                        d2 /= u;
                        x1 *= u;
                    } else {
                        flag = -1;
                        h11 = 0;
                        h12 = 0;
                        h21 = 0;
                        h22 = 0;
                        d1 = 0;
                        d2 = 0;
                        x1 = 0;
                    }
                } else if (q2 < 0) {
                    flag = -1;
                    h11 = 0;
                    h12 = 0;
                    h21 = 0;
                    h22 = 0;
                    d1 = 0;
                    d2 = 0;
                    x1 = 0;
                } else {
                    flag = 1;
                    h11 = p1 / p2;
                    h22 = x1 / y1;
                    const u = 1 + h11 * h22;
                    const temp = d2 / u;
                    d2 = d1 / u;
                    d1 = temp;
                    x1 = y1 * u;
                }
                if (d1 != 0) {
                    while (d1 <= rgamsq or d1 >= gamsq) {
                        if (flag == 0) {
                            h11 = 1;
                            h22 = 1;
                            flag = -1;
                        } else {
                            h21 = -1;
                            h12 = 1;
                            flag = -1;
                        }
                        if (d1 <= rgamsq) {
                            d1 *= gamsq;
                            x1 /= gam;
                            h11 /= gam;
                            h12 /= gam;
                        } else {
                            d1 /= gamsq;
                            x1 *= gam;
                            h11 *= gam;
                            h12 *= gam;
                        }
                    }
                }
                if (d2 != 0) {
                    while (@abs(d2) <= rgamsq or @abs(d2) >= gamsq) {
                        if (flag == 0) {
                            h11 = 1;
                            h22 = 1;
                            flag = -1;
                        } else {
                            h21 = -1;
                            h12 = 1;
                            flag = -1;
                        }
                        if (@abs(d2) <= rgamsq) {
                            d2 *= gamsq;
                            h21 /= gam;
                            h22 /= gam;
                        } else {
                            d2 /= gamsq;
                            h21 *= gam;
                            h22 *= gam;
                        }
                    }
                }
            }
            if (flag < 0) {
                param[1] = h11;
                param[2] = h21;
                param[3] = h12;
                param[4] = h22;
            } else if (flag == 0) {
                param[2] = h21;
                param[3] = h12;
            } else {
                param[1] = h11;
                param[4] = h22;
            }
            param[0] = flag;
            return .{ .d1 = d1, .d2 = d2, .x1 = x1, .param = param };
        }

        // ------------------------------------------------------------------
        // Storage accessors (comptime-specialized per scheme and layout)
        // ------------------------------------------------------------------

        const Rng = struct { lo: usize, hi: usize };
        const Tri = enum { full, upper, lower };

        fn DenseS(comptime row: bool) type {
            return struct {
                p: [*]T,
                ld: usize,
                /// Whether rows are contiguous (picks the streaming loop order).
                pub const row_dense = row;
                inline fn idx(s: @This(), i: usize, j: usize) usize {
                    return if (row) i * s.ld + j else j * s.ld + i;
                }
                inline fn get(s: @This(), i: usize, j: usize) T {
                    return s.p[s.idx(i, j)];
                }
                inline fn set(s: @This(), i: usize, j: usize, v: T) void {
                    s.p[s.idx(i, j)] = v;
                }
                inline fn rng(_: @This(), j: usize, m: usize, tri: Tri) Rng {
                    return switch (tri) {
                        .full => .{ .lo = 0, .hi = m },
                        .upper => .{ .lo = 0, .hi = @min(j + 1, m) },
                        .lower => .{ .lo = @min(j, m), .hi = m },
                    };
                }
            };
        }

        fn BandS(comptime row: bool) type {
            return struct {
                ab: DenseS(row),
                kl: usize,
                ku: usize,
                /// Whether rows are contiguous (picks the streaming loop order).
                pub const row_dense = false;
                inline fn get(s: @This(), i: usize, j: usize) T {
                    return s.ab.get(s.ku + i - j, j);
                }
                inline fn set(s: @This(), i: usize, j: usize, v: T) void {
                    s.ab.set(s.ku + i - j, j, v);
                }
                inline fn rng(s: @This(), j: usize, m: usize, tri: Tri) Rng {
                    var lo: usize = if (j > s.ku) j - s.ku else 0;
                    var hi: usize = @min(m, j + s.kl + 1);
                    if (tri == .upper) hi = @min(hi, j + 1);
                    if (tri == .lower) lo = @max(lo, j);
                    if (lo > hi) lo = hi;
                    return .{ .lo = lo, .hi = hi };
                }
            };
        }

        const PackedS = struct {
            p: [*]T,
            n: usize,
            upper: bool,
            /// Whether rows are contiguous (picks the streaming loop order).
            pub const row_dense = false;
            inline fn idx(s: PackedS, i: usize, j: usize) usize {
                return if (s.upper) i + (j * (j + 1)) / 2 else i + (j * (2 * s.n - j - 1)) / 2;
            }
            inline fn get(s: PackedS, i: usize, j: usize) T {
                return s.p[s.idx(i, j)];
            }
            inline fn set(s: PackedS, i: usize, j: usize, v: T) void {
                s.p[s.idx(i, j)] = v;
            }
            inline fn rng(s: PackedS, j: usize, _: usize, _: Tri) Rng {
                return if (s.upper) .{ .lo = 0, .hi = j + 1 } else .{ .lo = j, .hi = s.n };
            }
        };

        fn checkMat(d: MatMut) Error!void {
            _ = try mat.requiredLen(d.rows, d.cols, d.ld, d.layout);
        }

        /// Validate the storage and run `ctx.run(accessor, m, n)`.
        fn dispatch(st: Storage, ctx: anytype) Error!void {
            switch (st) {
                .dense => |d| {
                    try checkMat(d);
                    if (d.layout == .row_major)
                        return ctx.run(DenseS(true){ .p = d.ptr, .ld = d.ld }, d.rows, d.cols)
                    else
                        return ctx.run(DenseS(false){ .p = d.ptr, .ld = d.ld }, d.rows, d.cols);
                },
                .band => |b| {
                    try checkMat(b.ab);
                    // Checked: a wrapped `kl + ku + 1` would pass and the
                    // accessors would index far outside `ab`.
                    const diags = std.math.add(usize, b.kl, b.ku) catch return error.DimensionMismatch;
                    if (b.ab.cols > 0 and b.ab.rows <= diags) return error.DimensionMismatch;
                    if (b.ab.layout == .row_major)
                        return ctx.run(BandS(true){ .ab = .{ .p = b.ab.ptr, .ld = b.ab.ld }, .kl = b.kl, .ku = b.ku }, b.m, b.ab.cols)
                    else
                        return ctx.run(BandS(false){ .ab = .{ .p = b.ab.ptr, .ld = b.ab.ld }, .kl = b.kl, .ku = b.ku }, b.m, b.ab.cols);
                },
                .pack => |p| {
                    if (p.data.len < try mat.packedLen(p.n)) return error.DimensionMismatch;
                    return ctx.run(PackedS{ .p = p.data.ptr, .n = p.n, .upper = p.upper }, p.n, p.n);
                },
            }
        }

        fn scaleY(y: Vec, beta: T) void {
            var i: usize = 0;
            if (ops.isZero(beta)) {
                while (i < y.len) : (i += 1) y.set(i, ops.zero());
            } else if (!ops.isOne(beta)) {
                while (i < y.len) : (i += 1) y.set(i, ops.mul(beta, y.get(i)));
            }
        }

        // ------------------------------------------------------------------
        // Level 2
        // ------------------------------------------------------------------

        /// `y = alpha * op(A) * x + beta * y`; `A` is `.dense` or `.band`,
        /// `op` transposes when `tr` and conjugates when `conj_a`.
        pub fn gemv(a: Storage, tr: bool, conj_a: bool, x: ConstVec, alpha: T, beta: T, y: Vec) Error!void {
            if (a == .pack) return error.InvalidArgument;
            try checkVec(x);
            try checkVec(y);
            const Ctx = struct {
                x: ConstVec,
                y: Vec,
                alpha: T,
                beta: T,
                tr: bool,
                cj: bool,
                fn run(c: @This(), s: anytype, m: usize, n: usize) Error!void {
                    if (c.y.len != (if (c.tr) n else m) or c.x.len != (if (c.tr) m else n))
                        return error.DimensionMismatch;
                    scaleY(c.y, c.beta);
                    if (m == 0 or n == 0 or ops.isZero(c.alpha)) return;
                    if (@TypeOf(s).row_dense) {
                        var i: usize = 0;
                        while (i < m) : (i += 1) {
                            if (!c.tr) {
                                var acc = ops.zero();
                                var j: usize = 0;
                                while (j < n) : (j += 1) acc = ops.mulAdd(cj(s.get(i, j), c.cj), c.x.get(j), acc);
                                c.y.set(i, ops.mulAdd(c.alpha, acc, c.y.get(i)));
                            } else {
                                const t = ops.mul(c.alpha, c.x.get(i));
                                var j: usize = 0;
                                while (j < n) : (j += 1) c.y.set(j, ops.mulAdd(cj(s.get(i, j), c.cj), t, c.y.get(j)));
                            }
                        }
                        return;
                    }
                    var j: usize = 0;
                    while (j < n) : (j += 1) {
                        const r = s.rng(j, m, .full);
                        if (!c.tr) {
                            const t = ops.mul(c.alpha, c.x.get(j));
                            var i = r.lo;
                            while (i < r.hi) : (i += 1) c.y.set(i, ops.mulAdd(cj(s.get(i, j), c.cj), t, c.y.get(i)));
                        } else {
                            var acc = ops.zero();
                            var i = r.lo;
                            while (i < r.hi) : (i += 1) acc = ops.mulAdd(cj(s.get(i, j), c.cj), c.x.get(i), acc);
                            c.y.set(j, ops.mulAdd(c.alpha, acc, c.y.get(j)));
                        }
                    }
                }
            };
            return dispatch(a, Ctx{ .x = x, .y = y, .alpha = alpha, .beta = beta, .tr = tr, .cj = conj_a });
        }

        /// Rank-1 update `A = alpha * x * op(y)ᵀ + A` (op = conj when
        /// `conj_y`) of a dense `A`.
        pub fn ger(a: MatMut, x: ConstVec, y: ConstVec, alpha: T, conj_y: bool) Error!void {
            try checkVec(x);
            try checkVec(y);
            const Ctx = struct {
                x: ConstVec,
                y: ConstVec,
                alpha: T,
                cjy: bool,
                fn run(c: @This(), s: anytype, m: usize, n: usize) Error!void {
                    if (c.x.len != m or c.y.len != n) return error.DimensionMismatch;
                    if (ops.isZero(c.alpha)) return;
                    if (@TypeOf(s).row_dense) {
                        var i: usize = 0;
                        while (i < m) : (i += 1) {
                            const t = ops.mul(c.alpha, c.x.get(i));
                            var j: usize = 0;
                            while (j < n) : (j += 1) s.set(i, j, ops.mulAdd(t, cj(c.y.get(j), c.cjy), s.get(i, j)));
                        }
                        return;
                    }
                    var j: usize = 0;
                    while (j < n) : (j += 1) {
                        const t = ops.mul(c.alpha, cj(c.y.get(j), c.cjy));
                        var i: usize = 0;
                        while (i < m) : (i += 1) s.set(i, j, ops.mulAdd(c.x.get(i), t, s.get(i, j)));
                    }
                }
            };
            return dispatch(.{ .dense = a }, Ctx{ .x = x, .y = y, .alpha = alpha, .cjy = conj_y });
        }

        /// `y = alpha * A * x + beta * y` with `A` symmetric (`herm = false`)
        /// or Hermitian, read from the stored triangle `upper` of `a` (dense,
        /// band with `kl`/`ku` = 0/k or k/0, or packed).
        /// `conj_a` reads the matrix conjugated.
        pub fn symv(a: Storage, upper: bool, herm: bool, conj_a: bool, x: ConstVec, alpha: T, beta: T, y: Vec) Error!void {
            try checkVec(x);
            try checkVec(y);
            if (a == .pack and a.pack.upper != upper) return error.InvalidArgument;
            const Ctx = struct {
                x: ConstVec,
                y: Vec,
                alpha: T,
                beta: T,
                upper: bool,
                herm: bool,
                cja: bool,
                fn run(c: @This(), s: anytype, m: usize, n: usize) Error!void {
                    if (m != n or c.x.len != n or c.y.len != n) return error.DimensionMismatch;
                    scaleY(c.y, c.beta);
                    if (n == 0 or ops.isZero(c.alpha)) return;
                    const tri: Tri = if (c.upper) .upper else .lower;
                    var j: usize = 0;
                    while (j < n) : (j += 1) {
                        const t1 = ops.mul(c.alpha, c.x.get(j));
                        var t2 = ops.zero();
                        const r = s.rng(j, n, tri);
                        var i = r.lo;
                        while (i < r.hi) : (i += 1) {
                            const v = cj(s.get(i, j), c.cja);
                            if (i == j) {
                                c.y.set(j, ops.mulAdd(if (c.herm) ops.realPart(v) else v, t1, c.y.get(j)));
                            } else {
                                c.y.set(i, ops.mulAdd(v, t1, c.y.get(i)));
                                t2 = ops.mulAdd(if (c.herm) ops.conj(v) else v, c.x.get(i), t2);
                            }
                        }
                        c.y.set(j, ops.mulAdd(c.alpha, t2, c.y.get(j)));
                    }
                }
            };
            return dispatch(a, Ctx{ .x = x, .y = y, .alpha = alpha, .beta = beta, .upper = upper, .herm = herm, .cja = conj_a });
        }

        /// Symmetric rank-1 update `A = alpha*x*xᵀ + A`, or Hermitian
        /// `A = alpha*x*xᴴ + A` (real diagonal kept), on triangle `upper`
        /// of a dense or packed `A`. A Hermitian update needs a real
        /// `alpha` (BLAS HER/HPR); a nonzero imaginary part is
        /// `error.InvalidArgument` rather than silently dropped.
        pub fn syr(a: Storage, upper: bool, herm: bool, x: ConstVec, alpha: T) Error!void {
            return syr2Impl(a, upper, herm, x, null, alpha);
        }

        /// Rank-2 update `A = alpha*x*yᵀ + alpha*y*xᵀ + A`, or Hermitian
        /// `A = alpha*x*yᴴ + conj(alpha)*y*xᴴ + A`, on triangle `upper`.
        pub fn syr2(a: Storage, upper: bool, herm: bool, x: ConstVec, y: ConstVec, alpha: T) Error!void {
            return syr2Impl(a, upper, herm, x, y, alpha);
        }

        /// Rank-1 (`y == null`) or rank-2 update with the vectors read
        /// conjugated when `conj_v` (used for row-packed Hermitian storage,
        /// which holds `conj(A)`).
        pub fn rankUpdate(a: Storage, upper: bool, herm: bool, x: ConstVec, y: ?ConstVec, alpha: T, conj_v: bool) Error!void {
            return syr2Impl2(a, upper, herm, x, y, alpha, conj_v);
        }

        fn syr2Impl(a: Storage, upper: bool, herm: bool, x: ConstVec, y: ?ConstVec, alpha: T) Error!void {
            return syr2Impl2(a, upper, herm, x, y, alpha, false);
        }

        fn syr2Impl2(a: Storage, upper: bool, herm: bool, x: ConstVec, y: ?ConstVec, alpha: T, conj_v: bool) Error!void {
            if (a == .band) return error.InvalidArgument;
            if (a == .pack and a.pack.upper != upper) return error.InvalidArgument;
            // A Hermitian rank-1 update is only Hermitian for a real alpha.
            if (herm and y == null and !hasZeroImag(alpha)) return error.InvalidArgument;
            try checkVec(x);
            if (y) |yy| try checkVec(yy);
            const Ctx = struct {
                x: ConstVec,
                y: ?ConstVec,
                alpha: T,
                upper: bool,
                herm: bool,
                cv: bool,
                inline fn xv(c: @This(), i: usize) T {
                    return cj(c.x.get(i), c.cv);
                }
                inline fn yv(c: @This(), yy: ConstVec, i: usize) T {
                    return cj(yy.get(i), c.cv);
                }
                fn run(c: @This(), s: anytype, m: usize, n: usize) Error!void {
                    if (m != n or c.x.len != n) return error.DimensionMismatch;
                    if (c.y) |yy| if (yy.len != n) return error.DimensionMismatch;
                    if (ops.isZero(c.alpha)) return;
                    const tri: Tri = if (c.upper) .upper else .lower;
                    const ac = if (c.herm) ops.conj(c.alpha) else c.alpha;
                    var j: usize = 0;
                    while (j < n) : (j += 1) {
                        const r = s.rng(j, n, tri);
                        var i = r.lo;
                        if (c.y) |yy| {
                            const t1 = ops.mul(c.alpha, cj(c.yv(yy, j), c.herm));
                            const t2 = ops.mul(ac, cj(c.xv(j), c.herm));
                            while (i < r.hi) : (i += 1) {
                                const v = ops.mulAdd(c.xv(i), t1, ops.mulAdd(c.yv(yy, i), t2, s.get(i, j)));
                                s.set(i, j, if (c.herm and i == j) ops.realPart(v) else v);
                            }
                        } else {
                            const t = ops.mul(c.alpha, cj(c.xv(j), c.herm));
                            while (i < r.hi) : (i += 1) {
                                const v = ops.mulAdd(c.xv(i), t, s.get(i, j));
                                s.set(i, j, if (c.herm and i == j) ops.realPart(v) else v);
                            }
                        }
                    }
                }
            };
            return dispatch(a, Ctx{ .x = x, .y = y, .alpha = alpha, .upper = upper, .herm = herm, .cv = conj_v });
        }

        /// `x = op(A) * x` for triangular `A` (triangle `upper` of dense, band
        /// or packed storage; implicit unit diagonal when `unit`).
        pub fn trmv(a: Storage, upper: bool, tr: bool, conj_a: bool, unit: bool, x: Vec) Error!void {
            return triImpl(a, upper, tr, conj_a, unit, x, false);
        }

        /// Solve `op(A) * x = b` in place (`x` holds `b` on entry).
        pub fn trsv(a: Storage, upper: bool, tr: bool, conj_a: bool, unit: bool, x: Vec) Error!void {
            return triImpl(a, upper, tr, conj_a, unit, x, true);
        }

        fn triImpl(a: Storage, upper: bool, tr: bool, conj_a: bool, unit: bool, x: Vec, solve: bool) Error!void {
            if (a == .pack and a.pack.upper != upper) return error.InvalidArgument;
            try checkVec(x);
            const Ctx = struct {
                x: Vec,
                upper: bool,
                tr: bool,
                cj: bool,
                unit: bool,
                solve: bool,
                fn run(c: @This(), s: anytype, m: usize, n: usize) Error!void {
                    if (m != n or c.x.len != n) return error.DimensionMismatch;
                    if (n == 0) return;
                    const tri: Tri = if (c.upper) .upper else .lower;
                    // Column sweeps: forward when the dependency order allows.
                    const forward = if (c.solve) (c.upper == c.tr) else (c.upper != c.tr);
                    var step: usize = 0;
                    while (step < n) : (step += 1) {
                        const j = if (forward) step else n - 1 - step;
                        const r = s.rng(j, n, tri);
                        const d = cj(s.get(j, j), c.cj);
                        if (!c.tr) {
                            // Column-oriented (axpy) update with column j.
                            var t = c.x.get(j);
                            if (c.solve) {
                                if (!c.unit) t = ops.div(t, d);
                                c.x.set(j, t);
                                if (ops.isZero(t)) continue;
                                var i = r.lo;
                                while (i < r.hi) : (i += 1) {
                                    if (i == j) continue;
                                    c.x.set(i, ops.sub(c.x.get(i), ops.mul(cj(s.get(i, j), c.cj), t)));
                                }
                            } else {
                                if (ops.isZero(t)) continue;
                                var i = r.lo;
                                while (i < r.hi) : (i += 1) {
                                    if (i == j) continue;
                                    c.x.set(i, ops.mulAdd(cj(s.get(i, j), c.cj), t, c.x.get(i)));
                                }
                                if (!c.unit) c.x.set(j, ops.mul(d, t));
                            }
                        } else {
                            // Row-of-op(A) (dot) update with column j of A.
                            if (c.solve) {
                                var acc = c.x.get(j);
                                var i = r.lo;
                                while (i < r.hi) : (i += 1) {
                                    if (i == j) continue;
                                    acc = ops.sub(acc, ops.mul(cj(s.get(i, j), c.cj), c.x.get(i)));
                                }
                                c.x.set(j, if (c.unit) acc else ops.div(acc, d));
                            } else {
                                var acc = if (c.unit) c.x.get(j) else ops.mul(d, c.x.get(j));
                                var i = r.lo;
                                while (i < r.hi) : (i += 1) {
                                    if (i == j) continue;
                                    acc = ops.mulAdd(cj(s.get(i, j), c.cj), c.x.get(i), acc);
                                }
                                c.x.set(j, acc);
                            }
                        }
                    }
                }
            };
            return dispatch(a, Ctx{ .x = x, .upper = upper, .tr = tr, .cj = conj_a, .unit = unit, .solve = solve });
        }

        // ------------------------------------------------------------------
        // Structured matrix × dense matrix (column/row sweeps of level 2)
        // ------------------------------------------------------------------

        fn colOf(m: MatMut, j: usize) Vec {
            if (m.rows == 0) return .{ .data = &.{}, .len = 0, .inc = 1 };
            const off = if (m.layout == .row_major) j else j * m.ld;
            const inc: usize = if (m.layout == .row_major) m.ld else 1;
            return .{ .data = m.ptr[off .. off + (m.rows - 1) * inc + 1], .len = m.rows, .inc = @intCast(inc) };
        }
        fn rowOf(m: MatMut, i: usize) Vec {
            if (m.cols == 0) return .{ .data = &.{}, .len = 0, .inc = 1 };
            const off = if (m.layout == .row_major) i * m.ld else i;
            const inc: usize = if (m.layout == .row_major) 1 else m.ld;
            return .{ .data = m.ptr[off .. off + (m.cols - 1) * inc + 1], .len = m.cols, .inc = @intCast(inc) };
        }
        fn asMut(r: MatRef) MatMut {
            return .{ .ptr = @constCast(r.ptr), .rows = r.rows, .cols = r.cols, .ld = r.ld, .layout = r.layout };
        }

        /// `C = alpha*S*B + beta*C` (`left`) or `alpha*B*S + beta*C` with S
        /// symmetric/Hermitian (optionally conjugated) from triangle `upper`
        /// of any storage (dense, band, packed). One SYMV per column (left)
        /// or row (right, using `Sᵀ = S`, `Hᵀ = conj(H)`). `C` must not
        /// overlap `B`.
        pub fn symm(a: Storage, upper: bool, herm: bool, conj_a: bool, b: MatRef, alpha: T, beta: T, c: MatMut, left: bool) Error!void {
            if (b.rows != c.rows or b.cols != c.cols) return error.DimensionMismatch;
            const n = if (left) c.rows else c.cols;
            if (a.rows() != n or a.cols() != n) return error.DimensionMismatch;
            _ = try mat.requiredLen(b.rows, b.cols, b.ld, b.layout);
            _ = try mat.requiredLen(c.rows, c.cols, c.ld, c.layout);
            const bm = asMut(b);
            if (left) {
                var j: usize = 0;
                while (j < c.cols) : (j += 1) try symv(a, upper, herm, conj_a, colOf(bm, j).asConst(), alpha, beta, colOf(c, j));
            } else {
                const cj2 = conj_a != herm;
                var i: usize = 0;
                while (i < c.rows) : (i += 1) try symv(a, upper, herm, cj2, rowOf(bm, i).asConst(), alpha, beta, rowOf(c, i));
            }
        }

        /// `X = alpha*op(T)*X` (`left`) or `alpha*X*op(T)` for triangular T
        /// from triangle `upper` of any storage; one TRMV per column/row.
        pub fn trmm(a: Storage, upper: bool, tr: bool, conj_a: bool, unit: bool, x: MatMut, alpha: T, left: bool) Error!void {
            return triMM(a, upper, tr, conj_a, unit, x, alpha, left, false);
        }

        /// Solve `op(T)*Y = alpha*X` (`left`) or `Y*op(T) = alpha*X` in place.
        pub fn trsm(a: Storage, upper: bool, tr: bool, conj_a: bool, unit: bool, x: MatMut, alpha: T, left: bool) Error!void {
            return triMM(a, upper, tr, conj_a, unit, x, alpha, left, true);
        }

        fn triMM(a: Storage, upper: bool, tr: bool, conj_a: bool, unit: bool, x: MatMut, alpha: T, left: bool, solve: bool) Error!void {
            const n = if (left) x.rows else x.cols;
            if (a.rows() != n or a.cols() != n) return error.DimensionMismatch;
            _ = try mat.requiredLen(x.rows, x.cols, x.ld, x.layout);
            if (a == .pack and a.pack.upper != upper) return error.InvalidArgument;
            // BLAS TRSM/TRMM: alpha == 0 zero-fills X without reading T or X
            // (scaling would turn NaN/Inf entries, or a solve against a zero
            // diagonal, into NaN).
            if (ops.isZero(alpha)) {
                var j: usize = 0;
                while (j < x.cols) : (j += 1) {
                    const col = colOf(x, j);
                    var i: usize = 0;
                    while (i < col.len) : (i += 1) col.set(i, ops.zero());
                }
                return;
            }
            // Right side: rows of X times op(T) = (op(T)ᵀ * rowᵀ)ᵀ.
            const t2 = if (left) tr else !tr;
            const count = if (left) x.cols else x.rows;
            var k: usize = 0;
            while (k < count) : (k += 1) {
                const v = if (left) colOf(x, k) else rowOf(x, k);
                if (solve) {
                    if (!ops.isOne(alpha)) try scal(alpha, v);
                    try trsv(a, upper, t2, conj_a, unit, v);
                } else {
                    try trmv(a, upper, t2, conj_a, unit, v);
                    if (!ops.isOne(alpha)) try scal(alpha, v);
                }
            }
        }

        // ------------------------------------------------------------------
        // Native-type entry points
        // ------------------------------------------------------------------

        /// Dense storage of any jabr matrix value (mutable or const).
        pub fn denseOf(m: anytype) Storage {
            const M = @TypeOf(m);
            return Storage.denseRef(.{ .ptr = m.data.ptr, .rows = m.rows, .cols = m.cols, .ld = m.ld, .layout = M.layout });
        }
    };
}
