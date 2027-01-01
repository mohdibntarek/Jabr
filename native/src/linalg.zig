//! Ergonomic API on the native matrix types (`matrix.zig`).
//!
//! `Sugar(T)` is re-exported by `jabr.Blas3(T)`, so callers write
//! `jabr.f64blas.mul(&ws, c, a.transpose(), b, .{})`. Two families:
//!
//!   * LinearAlgebra-style: `mul` (`C = alpha*A*B + beta*C`), `lmul`
//!     (`B = A*B`), `rmul` (`B = B*A`), `ldiv` (`B = A \ B`) and `rdiv`
//!     (`B = B / A`). Operands may be dense matrices or the zero-copy views
//!     `transpose()`, `conj()`, `adjoint()`, `lower()`/`upper()`/
//!     `unitLower()`/`unitUpper()` and `symmetric()`/`hermitian()`; each
//!     combination maps to one GEMM/SYMM/HEMM/TRMM/TRSM call.
//!   * BLAS-named: `gemm`, `syrk`, `syr2k`, `herk`, `her2k`, `symm`, `hemm`,
//!     `trmm`, `trsm` with option structs.
//!
//! Everything accepts any mix of row- and column-major matrices and never
//! allocates unless an operation genuinely needs a temporary (for example
//! `lmul` with a dense or symmetric left factor). Those operations take the
//! allocator in their options and return `error.AllocatorRequired` when it
//! is missing.

const std = @import("std");
const jabr = @import("jabr.zig");
const mat = @import("matrix.zig");
const ScalarOps = @import("scalar_ops.zig").ScalarOps;

const Uplo = jabr.Uplo;
const Side = jabr.Side;
const Trans = jabr.Trans;
const Diag = jabr.Diag;
const Error = jabr.Error;

/// LinearAlgebra-style sugar over `Blas3(Real)`, re-exported through it:
/// `mul`, `lmul`, `rmul`, `ldiv`, `rdiv` and the BLAS-named level-3 calls.
pub fn Sugar(comptime Real: type) type {
    const B = jabr.Blas3(Real);
    const ops = ScalarOps(Real);
    return struct {
        const Workspace = B.Workspace;
        const MatRef = B.MatRef;
        const MatMut = B.MatMut;

        // --------------------------------------------------------------
        // Operand normalization
        // --------------------------------------------------------------

        const Dense = struct { ref: MatRef, cj: bool };

        fn checkScalar(comptime X: type, comptime what: []const u8) void {
            if (X.Scalar != Real)
                @compileError(what ++ " has scalar " ++ @typeName(X.Scalar) ++ ", expected " ++ @typeName(Real));
        }

        fn refOf(m: anytype) MatRef {
            const M = @TypeOf(m);
            return .{ .ptr = m.data.ptr, .rows = m.rows, .cols = m.cols, .ld = m.ld, .layout = M.layout };
        }

        fn validate(m: anytype) Error!void {
            const need = try mat.requiredLen(m.rows, m.cols, m.ld, @TypeOf(m).layout);
            if (m.data.len < need) return error.DimensionMismatch;
        }

        fn outOf(c: anytype, comptime what: []const u8) Error!MatMut {
            const C = @TypeOf(c);
            comptime {
                if (mat.kindOf(C) != .dense or !C.is_mutable)
                    @compileError(what ++ " must be a mutable jabr.Matrix(" ++ @typeName(Real) ++ ", layout), got " ++ @typeName(C));
                checkScalar(C, what);
            }
            try validate(c);
            return .{ .ptr = c.data.ptr, .rows = c.rows, .cols = c.cols, .ld = c.ld, .layout = C.layout };
        }

        fn denseOf(x: anytype, comptime what: []const u8) Error!Dense {
            const X = @TypeOf(x);
            comptime checkScalar(X, what);
            switch (comptime mat.kindOf(X)) {
                .dense => {
                    try validate(x);
                    return .{ .ref = refOf(x), .cj = false };
                },
                .conj => {
                    try validate(x.parent);
                    return .{ .ref = refOf(x.parent), .cj = true };
                },
                else => @compileError(what ++ " must be a dense matrix, transpose, conj or adjoint view, got " ++ @typeName(X)),
            }
        }

        inline fn isDenseLike(comptime X: type) bool {
            const k = mat.kindOf(X);
            return k == .dense or k == .conj;
        }

        // --------------------------------------------------------------
        // Packed operands
        // --------------------------------------------------------------

        const V12 = @import("blas12.zig").Blas12(Real);
        /// A packed value as level-2 kernel arguments: column-packed storage
        /// of triangle `upper`, read transposed (`tr`, triangular only) and/or
        /// conjugated (`cj`). Row packing of a triangle is the column packing
        /// of the transpose: Sᵀ = S, Hᵀ = conj(H), and Tᵀ toggles `tr`.
        const PackedArgs = struct { s: V12.Storage, upper: bool, tr: bool, cj: bool, unit: bool };

        inline fn isPacked(comptime X: type) bool {
            const k = mat.kindOf(X);
            return k == .packed_symmetric or k == .packed_triangular;
        }

        fn packedArgs(x: anytype) Error!PackedArgs {
            const X = @TypeOf(x);
            comptime checkScalar(X, "packed operand");
            const len = try mat.packedLen(x.n);
            if (x.data.len < len) return error.DimensionMismatch;
            const col = X.layout == .col_major;
            const up = (x.uplo == .upper) == col;
            return .{
                .s = .{ .pack = .{ .data = @constCast(x.data[0..len]), .n = x.n, .upper = up } },
                .upper = up,
                .tr = !col and X.packed_kind == .triangular,
                .cj = if (!col and X.packed_kind == .hermitian) !x.conjugated else x.conjugated,
                .unit = X.packed_kind == .triangular and x.diag == .unit,
            };
        }

        // C = alpha*S*op(D) + beta*C (left) or alpha*op(D)*S + beta*C.
        fn packedSymMul(cm: MatMut, p: anytype, d: Dense, left: bool, opts: MulOptions) Error!void {
            const pa = try packedArgs(p);
            const herm = @TypeOf(p).packed_kind == .hermitian;
            if (!d.cj) return V12.symm(pa.s, pa.upper, herm, pa.cj, d.ref, opts.alpha, opts.beta, cm, left);
            const al = opts.allocator orelse return error.AllocatorRequired;
            const tmp = try mat.ColMajorMatrix(Real).alloc(al, d.ref.rows, d.ref.cols);
            defer tmp.free(al);
            copyDense(refMut(tmp), d);
            return V12.symm(pa.s, pa.upper, herm, pa.cj, refOf(tmp), opts.alpha, opts.beta, cm, left);
        }

        // C = alpha*T*op(D) + beta*C (left) or alpha*op(D)*T + beta*C.
        fn packedTriMul(c: anytype, cm: MatMut, p: anytype, d: Dense, left: bool, opts: MulOptions) Error!void {
            const pa = try packedArgs(p);
            if (d.ref.rows != cm.rows or d.ref.cols != cm.cols) return error.DimensionMismatch;
            // Before `c` is overwritten, so a mismatch leaves it unchanged.
            if (p.n != (if (left) cm.rows else cm.cols)) return error.DimensionMismatch;
            if (ops.isZero(opts.beta)) {
                copyDense(cm, d);
                return V12.trmm(pa.s, pa.upper, pa.tr, pa.cj, pa.unit, cm, opts.alpha, left);
            }
            const al = opts.allocator orelse return error.AllocatorRequired;
            const tmp = try mat.Matrix(Real, @TypeOf(c).layout).alloc(al, cm.rows, cm.cols);
            defer tmp.free(al);
            copyDense(refMut(tmp), d);
            try V12.trmm(pa.s, pa.upper, pa.tr, pa.cj, pa.unit, refMut(tmp), opts.alpha, left);
            var i: usize = 0;
            while (i < cm.rows) : (i += 1) {
                var j: usize = 0;
                while (j < cm.cols) : (j += 1) c.set(i, j, ops.mulAdd(opts.beta, c.get(i, j), tmp.get(i, j)));
            }
        }

        // --------------------------------------------------------------
        // LinearAlgebra-style API
        // --------------------------------------------------------------

        /// Options of `mul`.
        pub const MulOptions = struct {
            alpha: Real = ops.one(),
            beta: Real = ops.zero(),
            threads: usize = 1,
            /// Needed only for a triangular factor with `beta != 0` or when
            /// both factors are structured (one is materialized).
            allocator: ?std.mem.Allocator = null,
        };

        /// `C = alpha * A * B + beta * C`. `A`/`B` are dense matrices, views
        /// (transpose/conj/adjoint/triangular/symmetric/Hermitian) or packed
        /// symmetric/Hermitian/triangular matrices, in any layout and any
        /// combination. `C` must not overlap `A` or `B`.
        pub fn mul(ws: *Workspace, c: anytype, a: anytype, b: anytype, opts: MulOptions) Error!void {
            const cm = try outOf(c, "mul c");
            const KA = comptime mat.kindOf(@TypeOf(a));
            const KB = comptime mat.kindOf(@TypeOf(b));
            comptime checkScalar(@TypeOf(a), "mul a");
            comptime checkScalar(@TypeOf(b), "mul b");
            if (comptime isDenseLike(@TypeOf(a)) and isDenseLike(@TypeOf(b))) {
                const da = try denseOf(a, "mul a");
                const db = try denseOf(b, "mul b");
                return B.gemmStrided(ws, cm, da.ref, false, da.cj, db.ref, false, db.cj, opts.alpha, opts.beta, opts.threads);
            }
            if (comptime KA == .symmetric and isDenseLike(@TypeOf(b))) {
                try validate(a.parent);
                const db = try denseOf(b, "mul b");
                return B.symmStrided(ws, cm, refOf(a.parent), a.uplo == .upper, a.hermitian, a.conjugated, db.ref, false, db.cj, opts.alpha, opts.beta, true, opts.threads);
            }
            if (comptime KB == .symmetric and isDenseLike(@TypeOf(a))) {
                try validate(b.parent);
                const da = try denseOf(a, "mul a");
                return B.symmStrided(ws, cm, refOf(b.parent), b.uplo == .upper, b.hermitian, b.conjugated, da.ref, false, da.cj, opts.alpha, opts.beta, false, opts.threads);
            }
            if (comptime KA == .triangular and isDenseLike(@TypeOf(b))) {
                return triMul(ws, c, cm, a, try denseOf(b, "mul b"), true, opts);
            }
            if (comptime KB == .triangular and isDenseLike(@TypeOf(a))) {
                return triMul(ws, c, cm, b, try denseOf(a, "mul a"), false, opts);
            }
            if (comptime KA == .packed_symmetric and isDenseLike(@TypeOf(b)))
                return packedSymMul(cm, a, try denseOf(b, "mul b"), true, opts);
            if (comptime KB == .packed_symmetric and isDenseLike(@TypeOf(a)))
                return packedSymMul(cm, b, try denseOf(a, "mul a"), false, opts);
            if (comptime KA == .packed_triangular and isDenseLike(@TypeOf(b)))
                return packedTriMul(c, cm, a, try denseOf(b, "mul b"), true, opts);
            if (comptime KB == .packed_triangular and isDenseLike(@TypeOf(a)))
                return packedTriMul(c, cm, b, try denseOf(a, "mul a"), false, opts);
            // Both factors structured: materialize B densely.
            const al = opts.allocator orelse return error.AllocatorRequired;
            const tmp = try materialize(al, b);
            defer tmp.free(al);
            return mul(ws, c, a, tmp.asConst(), opts);
        }

        // C = alpha*T*op(D) + beta*C (left) or alpha*op(D)*T + beta*C.
        fn triMul(ws: *Workspace, c: anytype, cm: MatMut, t: anytype, d: Dense, left: bool, opts: MulOptions) Error!void {
            try validate(t.parent);
            if (d.ref.rows != cm.rows or d.ref.cols != cm.cols) return error.DimensionMismatch;
            // Before `c` is overwritten, so a mismatch leaves it unchanged.
            const td = if (left) cm.rows else cm.cols;
            if (t.parent.rows != td or t.parent.cols != td) return error.DimensionMismatch;
            if (ops.isZero(opts.beta)) {
                copyDense(cm, d);
                return B.triStrided(ws, refOf(t.parent), t.uplo == .upper, false, t.conjugated, t.diag == .unit, cm, opts.alpha, left, true, opts.threads);
            }
            const al = opts.allocator orelse return error.AllocatorRequired;
            const C = @TypeOf(c);
            const tmp = try mat.Matrix(Real, C.layout).alloc(al, cm.rows, cm.cols);
            defer tmp.free(al);
            const tm = refMut(tmp);
            copyDense(tm, d);
            try B.triStrided(ws, refOf(t.parent), t.uplo == .upper, false, t.conjugated, t.diag == .unit, tm, opts.alpha, left, true, opts.threads);
            var i: usize = 0;
            while (i < cm.rows) : (i += 1) {
                var j: usize = 0;
                while (j < cm.cols) : (j += 1) {
                    const v = c.get(i, j);
                    c.set(i, j, ops.mulAdd(opts.beta, v, tmp.get(i, j)));
                }
            }
        }

        fn refMut(m: anytype) MatMut {
            return .{ .ptr = m.data.ptr, .rows = m.rows, .cols = m.cols, .ld = m.ld, .layout = @TypeOf(m).layout };
        }

        inline fn at(r: MatRef, i: usize, j: usize) Real {
            return r.ptr[if (r.layout == .row_major) i * r.ld + j else j * r.ld + i];
        }

        fn copyDense(dst: MatMut, src: Dense) void {
            var i: usize = 0;
            while (i < dst.rows) : (i += 1) {
                var j: usize = 0;
                while (j < dst.cols) : (j += 1) {
                    const v = at(src.ref, i, j);
                    dst.ptr[if (dst.layout == .row_major) i * dst.ld + j else j * dst.ld + i] = if (src.cj) ops.conj(v) else v;
                }
            }
        }

        /// Dense column-major copy of any operand view (caller frees).
        fn materialize(al: std.mem.Allocator, x: anytype) Error!mat.ColMajorMatrix(Real) {
            const X = @TypeOf(x);
            // A non-square symmetric view would read past its parent.
            try mat.checkReadable(x);
            if (comptime isPacked(X)) {
                const o = try mat.ColMajorMatrix(Real).alloc(al, x.n, x.n);
                var jj: usize = 0;
                while (jj < x.n) : (jj += 1) {
                    var ii: usize = 0;
                    while (ii < x.n) : (ii += 1) o.set(ii, jj, x.get(ii, jj));
                }
                return o;
            }
            const p = if (comptime isDenseLike(X)) (try denseOf(x, "operand")).ref else refOf(x.parent);
            const out = try mat.ColMajorMatrix(Real).alloc(al, p.rows, p.cols);
            var j: usize = 0;
            while (j < p.cols) : (j += 1) {
                var i: usize = 0;
                while (i < p.rows) : (i += 1) out.set(i, j, viewElem(x, p, i, j));
            }
            return out;
        }

        fn viewElem(x: anytype, p: MatRef, i: usize, j: usize) Real {
            const X = @TypeOf(x);
            switch (comptime mat.kindOf(X)) {
                .packed_triangular, .packed_symmetric => return x.get(i, j),
                .dense => return at(p, i, j),
                .conj => return ops.conj(at(p, i, j)),
                .triangular => {
                    var v: Real = undefined;
                    if (i == j) {
                        v = if (x.diag == .unit) ops.one() else at(p, i, i);
                    } else if ((x.uplo == .lower) == (i > j)) {
                        v = at(p, i, j);
                    } else {
                        return ops.zero();
                    }
                    return if (x.conjugated) ops.conj(v) else v;
                },
                .symmetric => {
                    var v: Real = undefined;
                    if (i == j) {
                        v = at(p, i, i);
                        if (x.hermitian) v = ops.realPart(v);
                    } else if ((x.uplo == .lower) == (i > j)) {
                        v = at(p, i, j);
                    } else {
                        v = at(p, j, i);
                        if (x.hermitian) v = ops.conj(v);
                    }
                    return if (x.conjugated) ops.conj(v) else v;
                },
            }
        }

        /// Options of `lmul`/`rmul`.
        pub const InPlaceOptions = struct {
            threads: usize = 1,
            /// Needed only when the factor is not triangular (a copy of
            /// `b` is taken).
            allocator: ?std.mem.Allocator = null,
        };

        /// `B = A * B` in place. Triangular `A` uses TRMM without allocating;
        /// any other `A` copies `B` with `opts.allocator`.
        pub fn lmul(ws: *Workspace, a: anytype, b: anytype, opts: InPlaceOptions) Error!void {
            const bm = try outOf(b, "lmul b");
            if (comptime mat.kindOf(@TypeOf(a)) == .packed_triangular) {
                const pa = try packedArgs(a);
                return V12.trmm(pa.s, pa.upper, pa.tr, pa.cj, pa.unit, bm, ops.one(), true);
            }
            if (comptime mat.kindOf(@TypeOf(a)) == .triangular) {
                comptime checkScalar(@TypeOf(a), "lmul a");
                try validate(a.parent);
                return B.triStrided(ws, refOf(a.parent), a.uplo == .upper, false, a.conjugated, a.diag == .unit, bm, ops.one(), true, true, opts.threads);
            }
            const al = opts.allocator orelse return error.AllocatorRequired;
            const tmp = try b.dupe(al);
            defer tmp.free(al);
            return mul(ws, b, a, tmp.asConst(), .{ .threads = opts.threads, .allocator = al });
        }

        /// `B = B * A` in place (see `lmul`).
        pub fn rmul(ws: *Workspace, b: anytype, a: anytype, opts: InPlaceOptions) Error!void {
            const bm = try outOf(b, "rmul b");
            if (comptime mat.kindOf(@TypeOf(a)) == .packed_triangular) {
                const pa = try packedArgs(a);
                return V12.trmm(pa.s, pa.upper, pa.tr, pa.cj, pa.unit, bm, ops.one(), false);
            }
            if (comptime mat.kindOf(@TypeOf(a)) == .triangular) {
                comptime checkScalar(@TypeOf(a), "rmul a");
                try validate(a.parent);
                return B.triStrided(ws, refOf(a.parent), a.uplo == .upper, false, a.conjugated, a.diag == .unit, bm, ops.one(), false, true, opts.threads);
            }
            const al = opts.allocator orelse return error.AllocatorRequired;
            const tmp = try b.dupe(al);
            defer tmp.free(al);
            return mul(ws, b, tmp.asConst(), a, .{ .threads = opts.threads, .allocator = al });
        }

        /// Options of `ldiv`/`rdiv`.
        pub const SolveOptions = struct {
            alpha: Real = ops.one(),
            threads: usize = 1,
        };

        fn requireTriangular(comptime X: type, comptime what: []const u8) void {
            if (mat.kindOf(X) != .triangular and mat.kindOf(X) != .packed_triangular)
                @compileError(what ++ " must be a triangular view (lower()/upper()/unitLower()/unitUpper()), got " ++ @typeName(X));
            checkScalar(X, what);
        }

        /// `B = A \ (alpha * B)` in place for triangular `A` (TRSM).
        pub fn ldiv(ws: *Workspace, a: anytype, b: anytype, opts: SolveOptions) Error!void {
            comptime requireTriangular(@TypeOf(a), "ldiv a");
            const bm = try outOf(b, "ldiv b");
            if (comptime mat.kindOf(@TypeOf(a)) == .packed_triangular) {
                const pa = try packedArgs(a);
                return V12.trsm(pa.s, pa.upper, pa.tr, pa.cj, pa.unit, bm, opts.alpha, true);
            }
            try validate(a.parent);
            return B.triStrided(ws, refOf(a.parent), a.uplo == .upper, false, a.conjugated, a.diag == .unit, bm, opts.alpha, true, false, opts.threads);
        }

        /// `B = (alpha * B) / A` in place for triangular `A` (TRSM).
        pub fn rdiv(ws: *Workspace, b: anytype, a: anytype, opts: SolveOptions) Error!void {
            comptime requireTriangular(@TypeOf(a), "rdiv a");
            const bm = try outOf(b, "rdiv b");
            if (comptime mat.kindOf(@TypeOf(a)) == .packed_triangular) {
                const pa = try packedArgs(a);
                return V12.trsm(pa.s, pa.upper, pa.tr, pa.cj, pa.unit, bm, opts.alpha, false);
            }
            try validate(a.parent);
            return B.triStrided(ws, refOf(a.parent), a.uplo == .upper, false, a.conjugated, a.diag == .unit, bm, opts.alpha, false, false, opts.threads);
        }

        // --------------------------------------------------------------
        // BLAS-named API
        // --------------------------------------------------------------

        /// Options of `gemm`.
        pub const GemmOptions = struct {
            alpha: Real = ops.one(),
            beta: Real = ops.zero(),
            trans_a: bool = false,
            trans_b: bool = false,
            threads: usize = 1,
        };

        /// `C = alpha * op(A) * op(B) + beta * C`; `op` transposes when
        /// `trans_*` is set. Conjugate an operand with `conj()`/`adjoint()`.
        pub fn gemm(ws: *Workspace, c: anytype, a: anytype, b: anytype, options: GemmOptions) Error!void {
            const cm = try outOf(c, "gemm c");
            const da = try denseOf(a, "gemm a");
            const db = try denseOf(b, "gemm b");
            return B.gemmStrided(ws, cm, da.ref, options.trans_a, da.cj, db.ref, options.trans_b, db.cj, options.alpha, options.beta, options.threads);
        }

        /// Options of `syrk`/`syr2k`.
        pub const SyrkOptions = struct {
            uplo: Uplo = .lower,
            trans: bool = false,
            alpha: Real = ops.one(),
            beta: Real = ops.zero(),
            threads: usize = 1,
        };

        /// Triangle `uplo` of `C = alpha * op(A) * op(A)ᵀ + beta * C`.
        pub fn syrk(ws: *Workspace, c: anytype, a: anytype, options: SyrkOptions) Error!void {
            const cm = try outOf(c, "syrk c");
            const da = try denseOf(a, "syrk a");
            return B.rankkStrided(ws, cm, options.uplo == .upper, false, da.ref, options.trans, da.cj, null, false, false, options.alpha, options.beta, options.threads);
        }

        /// Triangle `uplo` of `C = alpha*op(A)*op(B)ᵀ + alpha*op(B)*op(A)ᵀ + beta*C`.
        pub fn syr2k(ws: *Workspace, c: anytype, a: anytype, b: anytype, options: SyrkOptions) Error!void {
            const cm = try outOf(c, "syr2k c");
            const da = try denseOf(a, "syr2k a");
            const db = try denseOf(b, "syr2k b");
            return B.rankkStrided(ws, cm, options.uplo == .upper, false, da.ref, options.trans, da.cj, db.ref, options.trans, db.cj, options.alpha, options.beta, options.threads);
        }

        /// Options of `herk` (real `alpha`/`beta`).
        pub const HerkOptions = struct {
            uplo: Uplo = .lower,
            /// `false`: `op(A) = A`; `true`: `op(A) = Aᴴ`.
            trans: bool = false,
            alpha: B.RealScalar = ScalarOps(B.RealScalar).one(),
            beta: B.RealScalar = ScalarOps(B.RealScalar).zero(),
            threads: usize = 1,
        };

        /// Hermitian triangle `uplo` of `C = alpha * op(A) * op(A)ᴴ + beta * C`.
        pub fn herk(ws: *Workspace, c: anytype, a: anytype, options: HerkOptions) Error!void {
            const cm = try outOf(c, "herk c");
            const da = try denseOf(a, "herk a");
            const t = options.trans;
            return B.rankkStrided(ws, cm, options.uplo == .upper, true, da.ref, t, da.cj != t, null, false, false, ops.fromReal(options.alpha), ops.fromReal(options.beta), options.threads);
        }

        /// Options of `her2k` (real `beta`).
        pub const Her2kOptions = struct {
            uplo: Uplo = .lower,
            trans: bool = false,
            alpha: Real = ops.one(),
            beta: B.RealScalar = ScalarOps(B.RealScalar).zero(),
            threads: usize = 1,
        };

        /// Hermitian triangle of `C = alpha*op(A)*op(B)ᴴ + conj(alpha)*op(B)*op(A)ᴴ + beta*C`.
        pub fn her2k(ws: *Workspace, c: anytype, a: anytype, b: anytype, options: Her2kOptions) Error!void {
            const cm = try outOf(c, "her2k c");
            const da = try denseOf(a, "her2k a");
            const db = try denseOf(b, "her2k b");
            const t = options.trans;
            return B.rankkStrided(ws, cm, options.uplo == .upper, true, da.ref, t, da.cj != t, db.ref, t, db.cj != t, options.alpha, ops.fromReal(options.beta), options.threads);
        }

        /// Options of `symm`/`hemm`.
        pub const SymmOptions = struct {
            side: Side = .left,
            uplo: Uplo = .lower,
            alpha: Real = ops.one(),
            beta: Real = ops.zero(),
            threads: usize = 1,
        };

        /// `C = alpha*A*B + beta*C` (left) or `alpha*B*A + beta*C` with
        /// symmetric `A` read from triangle `uplo`.
        pub fn symm(ws: *Workspace, c: anytype, a: anytype, b: anytype, options: SymmOptions) Error!void {
            return symmImpl(false, ws, c, a, b, options);
        }

        /// As `symm` with Hermitian `A`.
        pub fn hemm(ws: *Workspace, c: anytype, a: anytype, b: anytype, options: SymmOptions) Error!void {
            return symmImpl(true, ws, c, a, b, options);
        }

        fn symmImpl(comptime herm: bool, ws: *Workspace, c: anytype, a: anytype, b: anytype, options: SymmOptions) Error!void {
            const cm = try outOf(c, "symm c");
            const da = try denseOf(a, "symm a");
            const db = try denseOf(b, "symm b");
            return B.symmStrided(ws, cm, da.ref, options.uplo == .upper, herm, da.cj, db.ref, false, db.cj, options.alpha, options.beta, options.side == .left, options.threads);
        }

        /// Options of `trsm`.
        pub const TrsmOptions = struct {
            side: Side = .left,
            uplo: Uplo = .lower,
            transa: Trans = .no,
            diag: Diag = .non_unit,
            alpha: Real = ops.one(),
            threads: usize = 1,
        };
        /// Options of `trmm` (same fields as `TrsmOptions`).
        pub const TrmmOptions = TrsmOptions;

        fn triImpl(comptime is_trmm: bool, ws: *Workspace, t: anytype, x: anytype, options: TrsmOptions) Error!void {
            const xm = try outOf(x, if (is_trmm) "trmm x" else "trsm x");
            const dt = try denseOf(t, if (is_trmm) "trmm t" else "trsm t");
            // Real scalars: `.conjugate` is a synonym for `.transpose`.
            const tr = options.transa != .no;
            const cj = dt.cj != (options.transa == .conjugate and B.RealScalar != Real);
            return B.triStrided(ws, dt.ref, options.uplo == .upper, tr, cj, options.diag == .unit, xm, options.alpha, options.side == .left, is_trmm, options.threads);
        }

        /// Solve `op(T) * Y = alpha * X` (left) or `Y * op(T) = alpha * X`
        /// in place, `T` triangular from triangle `uplo`.
        pub fn trsm(ws: *Workspace, t: anytype, x: anytype, options: TrsmOptions) Error!void {
            return triImpl(false, ws, t, x, options);
        }

        /// `X = alpha * op(T) * X` (left) or `alpha * X * op(T)` in place.
        pub fn trmm(ws: *Workspace, t: anytype, x: anytype, options: TrmmOptions) Error!void {
            return triImpl(true, ws, t, x, options);
        }
    };
}

/// Level-1/2 sugar on native vectors (`jabr.Vector`/`jabr.ConstVector`) and
/// matrices, re-exported by `jabr.Blas3(T)` next to the matrix sugar:
///
///   * vector ops: `dot` (conjugating), `dotu`, `nrm2`, `asum`, `iamax`,
///     `axpy`, `axpby`, `scal`, `copy`, `swap`, `rot`;
///   * LinearAlgebra-style: `mulVec` (`y = alpha*A*x + beta*y` with dense,
///     transposed/conjugated, symmetric/Hermitian or triangular `A`),
///     `lmulVec` (`x = T*x`), `ldivVec` (`x = T \ x`);
///   * BLAS-named: `gemv`, `symv`, `hemv`, `trmv`, `trsv`, `ger`, `geru`,
///     `gerc`, `syr`, `her`, `syr2`, `her2`, `gemmt`. Banded and packed
///     storage use `jabr.Blas12(T)` directly with a `Storage` value.
///
/// No level-1/2 routine needs a workspace; only `mulVec` with a triangular
/// `A` and `beta != 0` needs `opts.allocator` for a temporary.
pub fn VecSugar(comptime Real: type) type {
    const B = jabr.Blas3(Real);
    const V = @import("blas12.zig").Blas12(Real);
    const ops = ScalarOps(Real);
    return struct {
        const Storage = V.Storage;
        const ConstVec = V.ConstVec;
        const Vec = V.Vec;
        /// Real type of the scalar (the scalar itself when real).
        pub const RealScalar = V.Real;

        fn cv(x: anytype) ConstVec {
            const X = @TypeOf(x);
            if (comptime !@hasField(X, "inc") or X.Scalar != Real)
                @compileError("expected a jabr.Vector(" ++ @typeName(Real) ++ ") or ConstVector, got " ++ @typeName(X));
            return .{ .data = x.data, .len = x.len, .inc = x.inc };
        }
        fn mv(x: anytype) Vec {
            const X = @TypeOf(x);
            if (comptime !@hasField(X, "inc") or X.Scalar != Real or !X.is_mutable)
                @compileError("expected a mutable jabr.Vector(" ++ @typeName(Real) ++ "), got " ++ @typeName(X));
            return x;
        }

        fn checkScalar(comptime X: type, comptime what: []const u8) void {
            if (X.Scalar != Real)
                @compileError(what ++ " has scalar " ++ @typeName(X.Scalar) ++ ", expected " ++ @typeName(Real));
        }
        fn validate(m: anytype) Error!void {
            const need = try mat.requiredLen(m.rows, m.cols, m.ld, @TypeOf(m).layout);
            if (m.data.len < need) return error.DimensionMismatch;
        }
        fn storeOf(m: anytype) Error!Storage {
            try validate(m);
            return V.denseOf(m);
        }
        fn mutOf(m: anytype, comptime what: []const u8) Error!B.MatMut {
            const M = @TypeOf(m);
            comptime {
                if (mat.kindOf(M) != .dense or !M.is_mutable)
                    @compileError(what ++ " must be a mutable jabr.Matrix, got " ++ @typeName(M));
                checkScalar(M, what);
            }
            try validate(m);
            return .{ .ptr = m.data.ptr, .rows = m.rows, .cols = m.cols, .ld = m.ld, .layout = M.layout };
        }
        /// Dense operand (+ conjugation) of a dense/transpose/conj/adjoint value.
        fn denseOf(a: anytype, comptime what: []const u8) Error!struct { s: Storage, cj: bool } {
            const A = @TypeOf(a);
            comptime checkScalar(A, what);
            return switch (comptime mat.kindOf(A)) {
                .dense => .{ .s = try storeOf(a), .cj = false },
                .conj => .{ .s = try storeOf(a.parent), .cj = true },
                else => @compileError(what ++ " must be a dense matrix, transpose, conj or adjoint view, got " ++ @typeName(A)),
            };
        }

        // --------------------------------------------------------------
        // Level 1
        // --------------------------------------------------------------

        /// `Σ conj(x[i]) * y[i]` (LinearAlgebra's `dot`).
        pub fn dot(x: anytype, y: anytype) Error!Real {
            return V.dotc(cv(x), cv(y));
        }
        /// `Σ x[i] * y[i]`.
        pub fn dotu(x: anytype, y: anytype) Error!Real {
            return V.dotu(cv(x), cv(y));
        }
        /// Euclidean norm.
        pub fn nrm2(x: anytype) Error!RealScalar {
            return V.nrm2(cv(x));
        }
        /// `Σ |re| + |im|`.
        pub fn asum(x: anytype) Error!RealScalar {
            return V.asum(cv(x));
        }
        /// 0-based index of the first maximal `|re| + |im|` (null if empty).
        pub fn iamax(x: anytype) Error!?usize {
            return V.iamax(cv(x));
        }
        /// `y = alpha * x + y`.
        pub fn axpy(alpha: Real, x: anytype, y: anytype) Error!void {
            return V.axpy(alpha, cv(x), mv(y));
        }
        /// `y = alpha * x + beta * y`.
        pub fn axpby(alpha: Real, x: anytype, beta: Real, y: anytype) Error!void {
            return V.axpby(alpha, cv(x), beta, mv(y));
        }
        /// `x = alpha * x`.
        pub fn scal(alpha: Real, x: anytype) Error!void {
            return V.scal(alpha, mv(x));
        }
        /// `y = x`.
        pub fn copy(x: anytype, y: anytype) Error!void {
            return V.copy(cv(x), mv(y));
        }
        /// Exchange `x` and `y`.
        pub fn swap(x: anytype, y: anytype) Error!void {
            return V.swap(mv(x), mv(y));
        }
        /// Plane rotation `(x, y) ← (c*x + s*y, c*y - conj(s)*x)`.
        pub fn rot(x: anytype, y: anytype, c: RealScalar, s: Real) Error!void {
            return V.rot(mv(x), mv(y), c, s);
        }

        // --------------------------------------------------------------
        // LinearAlgebra-style matrix-vector API
        // --------------------------------------------------------------

        /// Options of `mulVec`.
        pub const MulVecOptions = struct {
            alpha: Real = ops.one(),
            beta: Real = ops.zero(),
            /// Needed only for a triangular `A` with `beta != 0`.
            allocator: ?std.mem.Allocator = null,
        };

        /// `y = alpha * A * x + beta * y`: GEMV for dense/transposed/
        /// conjugated `A`, SYMV/HEMV for `symmetric()`/`hermitian()` views,
        /// TRMV for triangular views. `y` must not overlap `A` or `x`.
        pub fn mulVec(y: anytype, a: anytype, x: anytype, opts: MulVecOptions) Error!void {
            const A = @TypeOf(a);
            const yv = mv(y);
            const xv = cv(x);
            switch (comptime mat.kindOf(A)) {
                .dense, .conj => {
                    const d = try denseOf(a, "mulVec a");
                    return V.gemv(d.s, false, d.cj, xv, opts.alpha, opts.beta, yv);
                },
                .symmetric => {
                    comptime checkScalar(A, "mulVec a");
                    return V.symv(try storeOf(a.parent), a.uplo == .upper, a.hermitian, a.conjugated, xv, opts.alpha, opts.beta, yv);
                },
                .packed_symmetric => {
                    const pa = try packedArgsV(a);
                    return V.symv(pa.s, pa.upper, A.packed_kind == .hermitian, pa.cj, xv, opts.alpha, opts.beta, yv);
                },
                .packed_triangular => {
                    const pa = try packedArgsV(a);
                    // Before `y` is overwritten, so a mismatch leaves it unchanged.
                    if (xv.len != yv.len or a.n != xv.len) return error.DimensionMismatch;
                    if (ops.isZero(opts.beta)) {
                        try V.copy(xv, yv);
                        try V.trmv(pa.s, pa.upper, pa.tr, pa.cj, pa.unit, yv);
                        return V.scal(opts.alpha, yv);
                    }
                    const al = opts.allocator orelse return error.AllocatorRequired;
                    const tmp = try mat.Vector(Real).alloc(al, xv.len);
                    defer tmp.free(al);
                    try V.copy(xv, tmp);
                    try V.trmv(pa.s, pa.upper, pa.tr, pa.cj, pa.unit, tmp);
                    return V.axpby(opts.alpha, tmp.asConst(), opts.beta, yv);
                },
                .triangular => {
                    comptime checkScalar(A, "mulVec a");
                    const s = try storeOf(a.parent);
                    // Before `y` is overwritten, so a mismatch leaves it unchanged.
                    if (xv.len != yv.len or a.parent.rows != xv.len or a.parent.cols != xv.len) return error.DimensionMismatch;
                    if (ops.isZero(opts.beta)) {
                        try V.copy(xv, yv);
                        try V.trmv(s, a.uplo == .upper, false, a.conjugated, a.diag == .unit, yv);
                        return V.scal(opts.alpha, yv);
                    }
                    const al = opts.allocator orelse return error.AllocatorRequired;
                    const tmp = try mat.Vector(Real).alloc(al, xv.len);
                    defer tmp.free(al);
                    try V.copy(xv, tmp);
                    try V.trmv(s, a.uplo == .upper, false, a.conjugated, a.diag == .unit, tmp);
                    return V.axpby(opts.alpha, tmp.asConst(), opts.beta, yv);
                },
            }
        }

        fn requireTri(comptime X: type, comptime what: []const u8) void {
            if (mat.kindOf(X) != .triangular and mat.kindOf(X) != .packed_triangular)
                @compileError(what ++ " must be a triangular view or packed triangular matrix, got " ++ @typeName(X));
            checkScalar(X, what);
        }

        const PackedArgs = struct { s: Storage, upper: bool, tr: bool, cj: bool, unit: bool };
        fn packedArgsV(x: anytype) Error!PackedArgs {
            const X = @TypeOf(x);
            comptime checkScalar(X, "packed operand");
            const len = try mat.packedLen(x.n);
            if (x.data.len < len) return error.DimensionMismatch;
            const col = X.layout == .col_major;
            const up = (x.uplo == .upper) == col;
            return .{
                .s = .{ .pack = .{ .data = @constCast(x.data[0..len]), .n = x.n, .upper = up } },
                .upper = up,
                .tr = !col and X.packed_kind == .triangular,
                .cj = if (!col and X.packed_kind == .hermitian) !x.conjugated else x.conjugated,
                .unit = X.packed_kind == .triangular and x.diag == .unit,
            };
        }
        fn triArgs(t: anytype) Error!PackedArgs {
            if (comptime mat.kindOf(@TypeOf(t)) == .packed_triangular) return packedArgsV(t);
            return .{ .s = try storeOf(t.parent), .upper = t.uplo == .upper, .tr = false, .cj = t.conjugated, .unit = t.diag == .unit };
        }

        /// `x = T * x` in place for a triangular view or packed triangular `T` (TRMV/TPMV).
        pub fn lmulVec(t: anytype, x: anytype) Error!void {
            comptime requireTri(@TypeOf(t), "lmulVec t");
            const ta = try triArgs(t);
            return V.trmv(ta.s, ta.upper, ta.tr, ta.cj, ta.unit, mv(x));
        }

        /// `x = T \ x` in place for a triangular view or packed triangular `T` (TRSV/TPSV).
        pub fn ldivVec(t: anytype, x: anytype) Error!void {
            comptime requireTri(@TypeOf(t), "ldivVec t");
            const ta = try triArgs(t);
            return V.trsv(ta.s, ta.upper, ta.tr, ta.cj, ta.unit, mv(x));
        }

        /// Options of `rankUpdate`/`rankUpdate2`.
        pub const RankUpdateOptions = struct { alpha: Real = ops.one() };

        /// Rank-1 update `P = alpha*x*xᵀ + P` (symmetric) or
        /// `P = alpha*x*xᴴ + P` (Hermitian, real `alpha` only: a nonzero
        /// imaginary part is `error.InvalidArgument`) of a mutable packed
        /// matrix (SPR/HPR); only its stored triangle is touched.
        pub fn rankUpdate(p: anytype, x: anytype, options: RankUpdateOptions) Error!void {
            return rankUpd(p, cv(x), null, options.alpha);
        }
        /// Rank-2 update `P = alpha*x*yᵀ + alpha*y*xᵀ + P` (symmetric) or
        /// `alpha*x*yᴴ + conj(alpha)*y*xᴴ + P` (Hermitian) (SPR2/HPR2).
        pub fn rankUpdate2(p: anytype, x: anytype, y: anytype, options: RankUpdateOptions) Error!void {
            return rankUpd(p, cv(x), cv(y), options.alpha);
        }
        fn rankUpd(p: anytype, x: ConstVec, y: ?ConstVec, alpha: Real) Error!void {
            const P = @TypeOf(p);
            if (comptime mat.kindOf(P) != .packed_symmetric or !P.is_mutable)
                @compileError("rankUpdate needs a mutable packed symmetric/Hermitian matrix, got " ++ @typeName(P));
            if (p.conjugated) return error.InvalidArgument;
            const pa = try packedArgsV(p);
            const herm = P.packed_kind == .hermitian;
            // Row packing of a Hermitian matrix stores conj(P): update it with
            // conjugated vectors and scale.
            const a = if (pa.cj) ops.conj(alpha) else alpha;
            return V.rankUpdate(pa.s, pa.upper, herm, x, y, a, pa.cj);
        }

        // --------------------------------------------------------------
        // BLAS-named level 2
        // --------------------------------------------------------------

        /// Options of `gemv`.
        pub const GemvOptions = struct {
            alpha: Real = ops.one(),
            beta: Real = ops.zero(),
            trans: bool = false,
        };
        /// `y = alpha * op(A) * x + beta * y` (`op` transposes when `trans`;
        /// conjugate with `conj()`/`adjoint()`).
        pub fn gemv(a: anytype, x: anytype, y: anytype, options: GemvOptions) Error!void {
            const d = try denseOf(a, "gemv a");
            return V.gemv(d.s, options.trans, d.cj, cv(x), options.alpha, options.beta, mv(y));
        }

        /// Options of `symv`/`hemv`.
        pub const SymvOptions = struct {
            uplo: Uplo = .lower,
            alpha: Real = ops.one(),
            beta: Real = ops.zero(),
        };
        /// `y = alpha * S * x + beta * y`, S symmetric from triangle `uplo` of `a`.
        pub fn symv(a: anytype, x: anytype, y: anytype, options: SymvOptions) Error!void {
            const d = try denseOf(a, "symv a");
            return V.symv(d.s, options.uplo == .upper, false, d.cj, cv(x), options.alpha, options.beta, mv(y));
        }
        /// `y = alpha * H * x + beta * y`, H Hermitian from triangle `uplo` of `a`.
        pub fn hemv(a: anytype, x: anytype, y: anytype, options: SymvOptions) Error!void {
            const d = try denseOf(a, "hemv a");
            return V.symv(d.s, options.uplo == .upper, true, d.cj, cv(x), options.alpha, options.beta, mv(y));
        }

        /// Options of `trmv`/`trsv`.
        pub const TrmvOptions = struct {
            uplo: Uplo = .lower,
            trans: bool = false,
            diag: Diag = .non_unit,
        };
        /// `x = op(A) * x`, A triangular from triangle `uplo` of `a`.
        pub fn trmv(a: anytype, x: anytype, options: TrmvOptions) Error!void {
            const d = try denseOf(a, "trmv a");
            return V.trmv(d.s, options.uplo == .upper, options.trans, d.cj, options.diag == .unit, mv(x));
        }
        /// Solve `op(A) * x = b` in place, A triangular from triangle `uplo`.
        pub fn trsv(a: anytype, x: anytype, options: TrmvOptions) Error!void {
            const d = try denseOf(a, "trsv a");
            return V.trsv(d.s, options.uplo == .upper, options.trans, d.cj, options.diag == .unit, mv(x));
        }

        /// `A = alpha * x * yᴴ + A` (conjugates `y` for complex scalars).
        pub fn ger(a: anytype, x: anytype, y: anytype, alpha: Real) Error!void {
            return V.ger(try mutOf(a, "ger a"), cv(x), cv(y), alpha, RealScalar != Real);
        }
        /// `A = alpha * x * yᵀ + A`.
        pub fn geru(a: anytype, x: anytype, y: anytype, alpha: Real) Error!void {
            return V.ger(try mutOf(a, "geru a"), cv(x), cv(y), alpha, false);
        }
        /// `A = alpha * x * yᴴ + A`.
        pub fn gerc(a: anytype, x: anytype, y: anytype, alpha: Real) Error!void {
            return V.ger(try mutOf(a, "gerc a"), cv(x), cv(y), alpha, true);
        }

        /// Options of `syr`/`her`/`syr2`/`her2`.
        pub const SyrOptions = struct {
            uplo: Uplo = .lower,
            alpha: Real = ops.one(),
        };
        /// Triangle `uplo` of `A = alpha * x * xᵀ + A`.
        pub fn syr(a: anytype, x: anytype, options: SyrOptions) Error!void {
            return V.syr(.{ .dense = try mutOf(a, "syr a") }, options.uplo == .upper, false, cv(x), options.alpha);
        }
        /// Triangle `uplo` of `A = alpha * x * xᴴ + A`; `alpha` must be
        /// real (a nonzero imaginary part is `error.InvalidArgument`).
        pub fn her(a: anytype, x: anytype, options: SyrOptions) Error!void {
            return V.syr(.{ .dense = try mutOf(a, "her a") }, options.uplo == .upper, true, cv(x), options.alpha);
        }
        /// Triangle `uplo` of `A = alpha*x*yᵀ + alpha*y*xᵀ + A`.
        pub fn syr2(a: anytype, x: anytype, y: anytype, options: SyrOptions) Error!void {
            return V.syr2(.{ .dense = try mutOf(a, "syr2 a") }, options.uplo == .upper, false, cv(x), cv(y), options.alpha);
        }
        /// Triangle `uplo` of `A = alpha*x*yᴴ + conj(alpha)*y*xᴴ + A`.
        pub fn her2(a: anytype, x: anytype, y: anytype, options: SyrOptions) Error!void {
            return V.syr2(.{ .dense = try mutOf(a, "her2 a") }, options.uplo == .upper, true, cv(x), cv(y), options.alpha);
        }

        /// Options of `gemmt`.
        pub const GemmtOptions = struct {
            uplo: Uplo = .lower,
            alpha: Real = ops.one(),
            beta: Real = ops.zero(),
            trans_a: bool = false,
            trans_b: bool = false,
            threads: usize = 1,
        };
        /// Triangle `uplo` of `C = alpha * op(A) * op(B) + beta * C` (GEMMT).
        pub fn gemmt(ws: *B.Workspace, c: anytype, a: anytype, b: anytype, options: GemmtOptions) Error!void {
            const cm = try mutOf(c, "gemmt c");
            const da = try denseOf(a, "gemmt a");
            const db = try denseOf(b, "gemmt b");
            return B.gemmtStrided(ws, cm, options.uplo == .upper, refOfS(da.s), options.trans_a, da.cj, refOfS(db.s), options.trans_b, db.cj, options.alpha, options.beta, options.threads);
        }
        fn refOfS(s: Storage) B.MatRef {
            const d = s.dense;
            return .{ .ptr = d.ptr, .rows = d.rows, .cols = d.cols, .ld = d.ld, .layout = d.layout };
        }
    };
}
