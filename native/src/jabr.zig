//! Dependency-free pure-Zig dense BLAS-3 kernels.
//!
//! `Blas3(Real)` is comptime-generic over the scalar type:
//!   * `f32`/`f64` use packed Goto/BLIS-style blocking with `@Vector`
//!     microkernels shaped by `blas3_config.zig`.
//!   * The bundled `ComplexF32`/`ComplexF64` use the same packed drivers with
//!     split real/imaginary `@Vector` microkernels.
//!   * Every other scalar uses a comptime-specialized scalar microkernel via
//!     `scalar_ops.ScalarOps(Real)`, including built-in floats (`f16`, `f80`,
//!     `f128`, `c_longdouble`), other `Complex(Float)` instantiations and
//!     custom types implementing the scalar-ops protocol.
//!
//! All operands are row-major flat buffers with explicit leading dimensions
//! (`ld` in elements).  The public surface covers the real/complex BLAS-3
//! routines: GEMM (all N/T/C orientations), SYRK/SYR2K/HERK/HER2K, SYMM/HEMM,
//! TRMM and TRSM (all side/uplo/trans/diag combinations).

const std = @import("std");
const builtin = @import("builtin");
const pool = @import("pool.zig");
const config = @import("blas3_config.zig");
const scalar_ops = @import("scalar_ops.zig");
const ScalarOps = scalar_ops.ScalarOps;
const complex_mod = @import("complex.zig");

/// Complex number type over a float (`re`, `im`), see `complex.zig`.
pub const Complex = complex_mod.Complex;
/// `Complex(f32)` (SIMD path).
pub const ComplexF32 = complex_mod.ComplexF32;
/// `Complex(f64)` (SIMD path).
pub const ComplexF64 = complex_mod.ComplexF64;

/// Side of a structured factor (SYMM/TRMM/TRSM).
pub const Side = enum { left, right };
/// Stored triangle.
pub const Uplo = enum { lower, upper };
/// Operand transform: none, transpose, or conjugate transpose.
pub const Trans = enum { no, transpose, conjugate };
/// Triangular diagonal: stored, or implicitly one.
pub const Diag = enum { non_unit, unit };

/// Storage order of a matrix: element `(i, j)` lives at `data[i * ld + j]`
/// (`.row_major`) or `data[j * ld + i]` (`.col_major`, Julia/Fortran order).
pub const Layout = enum {
    row_major,
    col_major,

    /// The other layout.
    pub fn flip(self: Layout) Layout {
        return if (self == .row_major) .col_major else .row_major;
    }
};

/// Internal operand orientation: `Trans` plus conjugation without
/// transposition, which column-major operands and adjoint views need.
const Op = enum {
    no,
    transpose,
    conjugate,
    conj_only,

    fn of(t: Trans) Op {
        return switch (t) {
            .no => .no,
            .transpose => .transpose,
            .conjugate => .conjugate,
        };
    }

    fn fromFlags(tr: bool, cj: bool) Op {
        if (tr) return if (cj) .conjugate else .transpose;
        return if (cj) .conj_only else .no;
    }

    inline fn isTrans(self: Op) bool {
        return self == .transpose or self == .conjugate;
    }

    inline fn isConj(self: Op) bool {
        return self == .conjugate or self == .conj_only;
    }

    inline fn toggled(self: Op) Op {
        return fromFlags(!self.isTrans(), self.isConj());
    }
};

/// Errors returned by every jabr routine.
pub const Error = error{
    OutOfMemory,
    DimensionMismatch,
    InvalidThreadCount,
    InvalidArgument,
    /// The operation needs a temporary but no allocator was supplied.
    AllocatorRequired,
    /// A zero pivot was encountered by a factorization with `check`.
    Singular,
    /// A Cholesky pivot was not positive definite and `check` was set.
    NotPositiveDefinite,
    /// An iterative eigenvalue/SVD kernel hit its iteration limit.
    NoConvergence,
};

/// Required element span of a row-major `rows x cols` view with row stride `ld`.
pub const matrix = @import("matrix.zig");
/// LinearAlgebra-style sugar (re-exported through `Blas3(T)`).
pub const linalg = @import("linalg.zig");
/// Dense factorizations on strided descriptors (see `factorizations.zig`).
pub const factorizations = @import("factorizations.zig");
/// Dense eigenvalue and singular value decompositions (see `spectral.zig`).
pub const spectral = @import("spectral.zig");
/// Scalar operations used by the factorizations (`factor_ops.zig`).
pub const factor_ops = @import("factor_ops.zig");
/// High-level dense factorization objects and constructors (`factors.zig`).
pub const factors = @import("factors.zig");
pub const sparse = @import("sparse.zig");
/// Julia-style top-level BLAS and factorization wrappers (`api.zig`).
pub const api = @import("api.zig");
/// Correctly rounded decimal parsing for `f80` (`std.fmt.parseFloat(f80, ...)`
/// is not), see `f80.zig`.
pub const f80_parse = @import("f80.zig");

/// See `Matrix` in matrix.zig.
pub const Matrix = matrix.Matrix;
/// See `ConstMatrix` in matrix.zig.
pub const ConstMatrix = matrix.ConstMatrix;
/// See `RowMajorMatrix` in matrix.zig.
pub const RowMajorMatrix = matrix.RowMajorMatrix;
/// See `ColMajorMatrix` in matrix.zig.
pub const ColMajorMatrix = matrix.ColMajorMatrix;
/// See `ConstRowMajorMatrix` in matrix.zig.
pub const ConstRowMajorMatrix = matrix.ConstRowMajorMatrix;
/// See `ConstColMajorMatrix` in matrix.zig.
pub const ConstColMajorMatrix = matrix.ConstColMajorMatrix;
/// See `Conj` in matrix.zig.
pub const Conj = matrix.Conj;
/// See `Triangular` in matrix.zig.
pub const Triangular = matrix.Triangular;
/// See `Symmetric` in matrix.zig.
pub const Symmetric = matrix.Symmetric;
/// See `Vector` in matrix.zig.
pub const Vector = matrix.Vector;
/// See `PackedSymmetric` in matrix.zig.
pub const PackedSymmetric = matrix.PackedSymmetric;
/// See `PackedHermitian` in matrix.zig.
pub const PackedHermitian = matrix.PackedHermitian;
/// See `PackedTriangular` in matrix.zig.
pub const PackedTriangular = matrix.PackedTriangular;
/// See `ConstPackedSymmetric` in matrix.zig.
pub const ConstPackedSymmetric = matrix.ConstPackedSymmetric;
/// See `ConstPackedHermitian` in matrix.zig.
pub const ConstPackedHermitian = matrix.ConstPackedHermitian;
/// See `ConstPackedTriangular` in matrix.zig.
pub const ConstPackedTriangular = matrix.ConstPackedTriangular;
/// See `PackedKind` in matrix.zig.
pub const PackedKind = matrix.PackedKind;
/// See `packedLen` in matrix.zig.
pub const packedLen = matrix.packedLen;
/// See `ConstVector` in matrix.zig.
pub const ConstVector = matrix.ConstVector;

/// Zero-copy row-major matrix over a slice or array (inferred scalar type).
pub const rowMajor = matrix.rowMajor;
/// Zero-copy row-major matrix with an explicit leading dimension.
pub const rowMajorWithLd = matrix.rowMajorWithLd;
/// Zero-copy column-major matrix over a slice or array (inferred scalar type).
pub const colMajor = matrix.colMajor;
/// Zero-copy column-major matrix with an explicit leading dimension.
pub const colMajorWithLd = matrix.colMajorWithLd;
/// Zero-copy contiguous vector over a slice or array (inferred scalar type).
pub const vector = matrix.vector;

/// BLAS levels 1 and 2 (`blas12.zig`), including banded and packed storage.
pub const blas12 = @import("blas12.zig");
/// See `Blas12` in blas12.zig.
pub const Blas12 = blas12.Blas12;

/// Mutable row-major matrix view (alias of `RowMajorMatrix`).
pub fn MatrixView(comptime T: type) type {
    return matrix.RowMajorMatrix(T);
}

/// Read-only companion of `MatrixView` (alias of `ConstRowMajorMatrix`).
pub fn ConstMatrixView(comptime T: type) type {
    return matrix.ConstRowMajorMatrix(T);
}

/// Whether the target has hardware fused multiply-add.
pub const has_fma = switch (builtin.cpu.arch) {
    .x86, .x86_64 => std.Target.x86.featureSetHas(builtin.cpu.features, .fma),
    .aarch64, .aarch64_be, .s390x, .loongarch64 => true,
    .riscv32, .riscv64 => std.Target.riscv.featureSetHas(builtin.cpu.features, .d),
    .powerpc64, .powerpc64le => std.Target.powerpc.featureSetHas(builtin.cpu.features, .vsx),
    else => false,
};

pub inline fn fma(comptime T: type, a: T, b: T, c: T) T {
    return if (has_fma) @mulAdd(T, a, b, c) else a * b + c;
}

/// `(pr, pi)` with `1/(dr + i*di) == pr - i*pi`, by Smith's ratio method so a
/// tiny or huge complex TRSM diagonal does not overflow/underflow `dr^2 + di^2`.
/// `den` reaches twice the larger part, so a diagonal beyond floatMax / 2 is
/// halved first (exact) and the reciprocal halved back; before, `den`
/// overflowed and the reciprocal came out 0. Above ~2^1022 (f64) the
/// reciprocal is necessarily subnormal.
inline fn complexRecipParts(dr_in: anytype, di_in: @TypeOf(dr_in)) [2]@TypeOf(dr_in) {
    const R = @TypeOf(dr_in);
    const s: R = if (@max(@abs(dr_in), @abs(di_in)) > std.math.floatMax(R) / 2) 0.5 else 1;
    const dr = dr_in * s;
    const di = di_in * s;
    if (@abs(di) <= @abs(dr)) {
        const r = di / dr;
        const den = dr + di * r;
        return .{ s / den, s * r / den };
    }
    const r = dr / di;
    const den = di + dr * r;
    return .{ s * r / den, s / den };
}

/// Shuffle mask taking the even (`odd = false`) or odd lanes of `a` followed
/// by those of `b`: de-interleaves `n` complex values stored as re/im pairs.
fn deinterleaveMask(comptime n: usize, comptime odd: bool) @Vector(n, i32) {
    var m: [n]i32 = undefined;
    const o: usize = @intFromBool(odd);
    for (0..n) |i| m[i] = if (i < n / 2) @intCast(2 * i + o) else ~@as(i32, @intCast(2 * (i - n / 2) + o));
    return m;
}

/// Shuffle mask interleaving lanes of `a` (re) and `b` (im) as re/im pairs,
/// starting at lane 0 (`hi = false`) or lane n/2 (`hi = true`).
fn interleaveMask(comptime n: usize, comptime hi: bool) @Vector(n, i32) {
    var m: [n]i32 = undefined;
    const off: usize = if (hi) n / 2 else 0;
    for (0..n) |i| m[i] = if (i % 2 == 0) @intCast(off + i / 2) else ~@as(i32, @intCast(off + i / 2));
    return m;
}

/// `n x n` transpose of `src` (row stride `lds`) into `dst` (row stride
/// `ldd`): the shuffle kernels for 4-lane f64 / 8-lane f32, a scalar loop for
/// every other element type and vector width.
inline fn transposeSq(comptime T: type, comptime n: usize, src: [*]const T, lds: usize, dst: [*]T, ldd: usize) void {
    if (comptime T == f64 and n == 4) {
        transpose4x4F64(src, lds, dst, ldd);
    } else if (comptime T == f32 and n == 8) {
        transpose8x8F32(src, lds, dst, ldd);
    } else {
        inline for (0..n) |i| {
            inline for (0..n) |j| dst[j * ldd + i] = src[i * lds + j];
        }
    }
}

inline fn transpose8x8F32(src: [*]const f32, lds: usize, dst: [*]f32, ldd: usize) void {
    const V = @Vector(8, f32);
    const v0 = @as(*align(1) const V, @ptrCast(src + 0 * lds)).*;
    const v1 = @as(*align(1) const V, @ptrCast(src + 1 * lds)).*;
    const v2 = @as(*align(1) const V, @ptrCast(src + 2 * lds)).*;
    const v3 = @as(*align(1) const V, @ptrCast(src + 3 * lds)).*;
    const v4 = @as(*align(1) const V, @ptrCast(src + 4 * lds)).*;
    const v5 = @as(*align(1) const V, @ptrCast(src + 5 * lds)).*;
    const v6 = @as(*align(1) const V, @ptrCast(src + 6 * lds)).*;
    const v7 = @as(*align(1) const V, @ptrCast(src + 7 * lds)).*;
    const t0 = @shuffle(f32, v0, v1, @Vector(8, i32){ 0, -1, 1, -2, 4, -5, 5, -6 });
    const t1 = @shuffle(f32, v0, v1, @Vector(8, i32){ 2, -3, 3, -4, 6, -7, 7, -8 });
    const t2 = @shuffle(f32, v2, v3, @Vector(8, i32){ 0, -1, 1, -2, 4, -5, 5, -6 });
    const t3 = @shuffle(f32, v2, v3, @Vector(8, i32){ 2, -3, 3, -4, 6, -7, 7, -8 });
    const t4 = @shuffle(f32, v4, v5, @Vector(8, i32){ 0, -1, 1, -2, 4, -5, 5, -6 });
    const t5 = @shuffle(f32, v4, v5, @Vector(8, i32){ 2, -3, 3, -4, 6, -7, 7, -8 });
    const t6 = @shuffle(f32, v6, v7, @Vector(8, i32){ 0, -1, 1, -2, 4, -5, 5, -6 });
    const t7 = @shuffle(f32, v6, v7, @Vector(8, i32){ 2, -3, 3, -4, 6, -7, 7, -8 });
    const s0 = @shuffle(f32, t0, t2, @Vector(8, i32){ 0, 1, -1, -2, 4, 5, -5, -6 });
    const s1 = @shuffle(f32, t0, t2, @Vector(8, i32){ 2, 3, -3, -4, 6, 7, -7, -8 });
    const s2 = @shuffle(f32, t1, t3, @Vector(8, i32){ 0, 1, -1, -2, 4, 5, -5, -6 });
    const s3 = @shuffle(f32, t1, t3, @Vector(8, i32){ 2, 3, -3, -4, 6, 7, -7, -8 });
    const s4 = @shuffle(f32, t4, t6, @Vector(8, i32){ 0, 1, -1, -2, 4, 5, -5, -6 });
    const s5 = @shuffle(f32, t4, t6, @Vector(8, i32){ 2, 3, -3, -4, 6, 7, -7, -8 });
    const s6 = @shuffle(f32, t5, t7, @Vector(8, i32){ 0, 1, -1, -2, 4, 5, -5, -6 });
    const s7 = @shuffle(f32, t5, t7, @Vector(8, i32){ 2, 3, -3, -4, 6, 7, -7, -8 });
    const o0 = @shuffle(f32, s0, s4, @Vector(8, i32){ 0, 1, 2, 3, -1, -2, -3, -4 });
    const o1 = @shuffle(f32, s1, s5, @Vector(8, i32){ 0, 1, 2, 3, -1, -2, -3, -4 });
    const o2 = @shuffle(f32, s2, s6, @Vector(8, i32){ 0, 1, 2, 3, -1, -2, -3, -4 });
    const o3 = @shuffle(f32, s3, s7, @Vector(8, i32){ 0, 1, 2, 3, -1, -2, -3, -4 });
    const o4 = @shuffle(f32, s0, s4, @Vector(8, i32){ 4, 5, 6, 7, -5, -6, -7, -8 });
    const o5 = @shuffle(f32, s1, s5, @Vector(8, i32){ 4, 5, 6, 7, -5, -6, -7, -8 });
    const o6 = @shuffle(f32, s2, s6, @Vector(8, i32){ 4, 5, 6, 7, -5, -6, -7, -8 });
    const o7 = @shuffle(f32, s3, s7, @Vector(8, i32){ 4, 5, 6, 7, -5, -6, -7, -8 });
    @as(*align(1) V, @ptrCast(dst + 0 * ldd)).* = o0;
    @as(*align(1) V, @ptrCast(dst + 1 * ldd)).* = o1;
    @as(*align(1) V, @ptrCast(dst + 2 * ldd)).* = o2;
    @as(*align(1) V, @ptrCast(dst + 3 * ldd)).* = o3;
    @as(*align(1) V, @ptrCast(dst + 4 * ldd)).* = o4;
    @as(*align(1) V, @ptrCast(dst + 5 * ldd)).* = o5;
    @as(*align(1) V, @ptrCast(dst + 6 * ldd)).* = o6;
    @as(*align(1) V, @ptrCast(dst + 7 * ldd)).* = o7;
}

inline fn transpose4x4F64(src: [*]const f64, lds: usize, dst: [*]f64, ldd: usize) void {
    const V = @Vector(4, f64);
    const v0 = @as(*align(1) const V, @ptrCast(src + 0 * lds)).*;
    const v1 = @as(*align(1) const V, @ptrCast(src + 1 * lds)).*;
    const v2 = @as(*align(1) const V, @ptrCast(src + 2 * lds)).*;
    const v3 = @as(*align(1) const V, @ptrCast(src + 3 * lds)).*;
    const t0 = @shuffle(f64, v0, v1, @Vector(4, i32){ 0, -1, 2, -3 });
    const t1 = @shuffle(f64, v0, v1, @Vector(4, i32){ 1, -2, 3, -4 });
    const t2 = @shuffle(f64, v2, v3, @Vector(4, i32){ 0, -1, 2, -3 });
    const t3 = @shuffle(f64, v2, v3, @Vector(4, i32){ 1, -2, 3, -4 });
    const o0 = @shuffle(f64, t0, t2, @Vector(4, i32){ 0, 1, -1, -2 });
    const o2 = @shuffle(f64, t0, t2, @Vector(4, i32){ 2, 3, -3, -4 });
    const o1 = @shuffle(f64, t1, t3, @Vector(4, i32){ 0, 1, -1, -2 });
    const o3 = @shuffle(f64, t1, t3, @Vector(4, i32){ 2, 3, -3, -4 });
    @as(*align(1) V, @ptrCast(dst + 0 * ldd)).* = o0;
    @as(*align(1) V, @ptrCast(dst + 1 * ldd)).* = o1;
    @as(*align(1) V, @ptrCast(dst + 2 * ldd)).* = o2;
    @as(*align(1) V, @ptrCast(dst + 3 * ldd)).* = o3;
}

inline fn transpose8x8F64(src: [*]const f64, lds: usize, dst: [*]f64, ldd: usize) void {
    transpose4x4F64(src, lds, dst, ldd);
    transpose4x4F64(src + 4 * lds, lds, dst + 4, ldd);
    transpose4x4F64(src + 4, lds, dst + 4 * ldd, ldd);
    transpose4x4F64(src + 4 * lds + 4, lds, dst + 4 * ldd + 4, ldd);
}

inline fn alignUp(x: usize, a: usize) usize {
    return ((x + a - 1) / a) * a;
}

/// Kernels and sugar for one scalar type: `f16`, `f32`, `f64`, `f80`, `f128`,
/// `Complex` of one of these, or a custom type implementing `ScalarOps`.
pub fn Blas3(comptime Real: type) type {
    const use_simd = (Real == f32 or Real == f64);
    const is_cplx = (Real == ComplexF64 or Real == ComplexF32);
    const BaseReal = if (Real == ComplexF64) f64 else if (Real == ComplexF32) f32 else Real;
    const ops = ScalarOps(Real);
    const real_scalar = scalar_ops.RealType(Real);
    // Complex-like: the bundled complex types or any user type with `Base`.
    const cplx_like = real_scalar != Real;

    const base_cfg = if (use_simd or is_cplx)
        config.pickBlocks(BaseReal, config.arch, config.caches())
    else
        config.Blocks{
            .lanes = 1,
            .mr = 4,
            .nr = 4,
            .kunroll = 4,
            .kc = 256,
            .mc = 96,
            .nc = 512,
            .nb_trsm = 64,
            .trsm_leaf = 64,
            .trsm_rec_min = 1536,
            .min_panel = 1 << 18,
        };

    // The complex microkernel keeps separate positive/negative accumulators
    // for each vector of columns (one row x three column vectors), giving
    // twelve independent FMA chains and one FMA per accumulator per k step.
    const cplx_mr: usize = 1;
    const cplx_nr: usize = 3 * base_cfg.lanes;
    const cplx_mc: usize = @max(cplx_mr, ((base_cfg.mc / 2) / cplx_mr) * cplx_mr);
    const cplx_nc: usize = @max(cplx_nr, ((base_cfg.nc / 2) / cplx_nr) * cplx_nr);
    const cplx_kc: usize = 256;

    const cfg = if (is_cplx)
        config.Blocks{
            .lanes = base_cfg.lanes,
            .mr = cplx_mr,
            .nr = cplx_nr,
            .kunroll = 4,
            .kc = cplx_kc,
            .mc = cplx_mc,
            .nc = cplx_nc,
            .nb_trsm = base_cfg.nb_trsm,
            .trsm_leaf = base_cfg.trsm_leaf,
            .trsm_rec_min = base_cfg.trsm_rec_min,
            .min_panel = base_cfg.min_panel,
        }
    else if (use_simd)
        base_cfg
    else
        base_cfg;

    return struct {
        const Self = @This();

        /// Scalar type.
        pub const scalar: type = Real;
        /// Scalar type (conventional alias used by the matrix types).
        pub const Scalar: type = Real;
        /// Real type of the scalar.
        pub const RealScalar: type = real_scalar;
        /// Whether the real SIMD micro-kernels are used.
        pub const simd: bool = use_simd;

        const sugar = linalg.Sugar(Real);
        const vsugar = linalg.VecSugar(Real);

        const vw: usize = if (use_simd or is_cplx) cfg.lanes else 1;
        /// Thread strips of left-side TRSM/TRMM start on multiples of this
        /// (columns) so results do not depend on the thread count. Real left
        /// strips need no alignment: the vector chunk kernels and the scalar
        /// tails (`rowScaleSub`/`rowDiv`) do identical per-element arithmetic
        /// (same fma, same order) — keep them in sync, or restore the alignment
        /// to the widest diagonal-block chunk. Complex left strips align to the
        /// 8-wide chunk boundaries.
        const tri_left_align: usize = if (is_cplx) @max(@as(usize, 8), vw) else 1;
        /// Right-side diagonal solves vectorize across rows in chunks of
        /// `tri_right_vw` (4 f64 / 8 f32, the same widths as the transpose
        /// tiles), so 2*VW divides the 16-row worker block below and every row
        /// takes the same arithmetic path as a serial solve for any thread
        /// count.
        const tri_right_vw: usize = if (use_simd or is_cplx)
            (if (BaseReal == f64) 4 else 8)
        else
            1;
        const mr: usize = cfg.mr;
        const nr: usize = cfg.nr;
        const nrv: usize = if (use_simd) nr / vw else nr;
        const V = if (use_simd) @Vector(vw, Real) else void;
        /// Micro-kernel rows (target-dependent).
        pub const MR: usize = mr;
        /// Micro-kernel columns (target-dependent).
        pub const NR: usize = nr;
        /// Inner-loop unroll factor.
        pub const KUNROLL: usize = cfg.kunroll;
        /// Row block of packed A (L2-sized).
        pub const MC: usize = cfg.mc;
        /// Depth block (L1-sized).
        pub const KC: usize = cfg.kc;
        /// Column block of packed B (L3-sized).
        pub const NC: usize = cfg.nc;
        /// TRSM/TRMM diagonal block size.
        pub const NB_TRSM: usize = cfg.nb_trsm;
        const NB_TRSM_R: usize = 16;
        /// TRSM recursion leaf size.
        pub const TRSM_LEAF: usize = cfg.trsm_leaf;
        /// Smallest TRSM problem that recurses.
        pub const TRSM_REC_MIN: usize = cfg.trsm_rec_min;
        /// Right-side TRSM recursion cutoff. The blocked right solve does
        /// rank-NB_TRSM_R (16) trailing updates that each stream the whole
        /// right-hand side, so it only pays off for narrow triangles.
        const TRSM_REC_MIN_R: usize = 128;
        /// Blocking-model work size (multiply-adds) from `blas3_config`; the
        /// BLAS-3 threading gate is `workThreads`, not this.
        pub const MIN_PANEL: usize = cfg.min_panel;
        /// Multiply-adds needed to amortize waking one pool worker. For
        /// f32/f64/ComplexF32/ComplexF64 the values equal Julia's per-worker
        /// `_thread_wake_work` (in multiply-adds). `workThreads` scales it by
        /// worker count like Julia's `_choose_workers`; `runTri` also applies
        /// it as a single cutoff to every TRSM/TRMM call (public API
        /// included), mainly so factorization recursion leaves its small
        /// diagonal solves serial. Other element types use a Zig-only default.
        const WAKE_WORK: usize = if (Real == f64)
            350_000
        else if (Real == f32)
            700_000
        else if (Real == ComplexF64)
            75_000
        else if (Real == ComplexF32)
            150_000
        else
            500_000;
        const KCP: usize = alignUp(KC, KUNROLL);
        /// Row block for the packed-B/direct-A full real GEMM path. It keeps
        /// the source-A row slices L2-resident without packing A; very tall
        /// outputs use a smaller block to bound the A-block cache footprint.
        fn mcBpack(m: usize) usize {
            if (Real == f64) return if (m > 1024) 24 else 64;
            if (Real == f32) return if (m > 1024) 48 else 144;
            return MC;
        }
        /// Packed-B/direct-A full GEMM: pack a deeper K panel so C is updated
        /// in fewer passes; the N block is about half NC, rounded up to 4*NR
        /// (so power-of-two sizes such as 2048 fit in one block), and
        /// Workspace.init sizes the B buffer for the deeper panel too.
        const KCB: usize = if (use_simd) 2 * KCP else KC;
        const NC_BPACK: usize = if (use_simd) alignUp((NC + 1) / 2, 4 * NR) else NC;
        /// Narrow column panels fall back to the packed path (with row
        /// splitting) consistently for every thread count.
        const BPACK_MIN_STRIPS: usize = 4;

        comptime {
            if (use_simd) {
                if (nr % vw != 0) @compileError("nr must be a multiple of the vector width");
                if (mr * nrv + nrv + 1 > config.Arch.registerCount(config.arch))
                    @compileError("SIMD microkernel does not fit the register file");
            }
            if (is_cplx) {
                const cnrv_c = nr / vw;
                if (2 * mr * cnrv_c + 2 * cnrv_c + 3 > config.Arch.registerCount(config.arch))
                    @compileError("complex SIMD microkernel does not fit the register file");
            }
            if (MC % MR != 0) @compileError("MC must be a multiple of MR");
            if (NC % NR != 0) @compileError("NC must be a multiple of NR");
            if (use_simd or is_cplx) {
                if (NB_TRSM_R % (2 * tri_right_vw) != 0)
                    @compileError("right diagonal solve width must divide NB_TRSM_R");
            }
        }

        const StoreMode = enum { full, lower, upper };

        fn triTileWeight(
            mode: StoreMode,
            m: usize,
            jc: usize,
            nj: usize,
            nr_tile: usize,
            k: usize,
        ) usize {
            const cstart = k * nr_tile;
            const cend = @min(nj, cstart + nr_tile);
            const width = cend - cstart;
            if (mode == .upper) {
                return width * @min(m, jc + cend);
            }
            const rem = if (m > jc + cstart) m - jc - cstart else 1;
            return width * @max(@as(usize, 1), rem);
        }

        fn triWorkerCols(
            mode: StoreMode,
            m: usize,
            jc: usize,
            nj: usize,
            nr_tile: usize,
            nworkers: usize,
            worker: usize,
        ) struct { usize, usize } {
            const tt = (nj + nr_tile - 1) / nr_tile;
            if (tt == 0 or nworkers == 0) return .{ 0, 0 };
            var wtot: usize = 0;
            var k: usize = 0;
            while (k < tt) : (k += 1) {
                wtot += triTileWeight(mode, m, jc, nj, nr_tile, k);
            }
            if (wtot == 0) return .{ 0, 0 };
            const target0 = (wtot * worker) / nworkers;
            const target1 = (wtot * (worker + 1)) / nworkers;
            var acc: usize = 0;
            var k0: usize = 0;
            while (k0 < tt and acc < target0) : (k0 += 1) {
                acc += triTileWeight(mode, m, jc, nj, nr_tile, k0);
            }
            var k1 = k0;
            while (k1 < tt and acc < target1) : (k1 += 1) {
                acc += triTileWeight(mode, m, jc, nj, nr_tile, k1);
            }
            return .{ @min(nj, k0 * nr_tile), @min(nj, k1 * nr_tile) };
        }
        const SymKind = enum { none, symmetric, hermitian };

        // ------------------------------------------------------------------
        // SIMD microkernels
        // ------------------------------------------------------------------

        const Simd = if (use_simd) struct {
            inline fn vload(p: [*]const Real) V {
                return @as(*align(1) const V, @ptrCast(p)).*;
            }
            inline fn vstore(p: [*]Real, v: V) void {
                @as(*align(1) V, @ptrCast(p)).* = v;
            }

            inline fn accumulate(kc: usize, ap: [*]const Real, bp: [*]const Real) [mr][nrv]V {
                @setEvalBranchQuota(100_000);
                var acc: [mr][nrv]V = undefined;
                inline for (0..mr) |i| {
                    inline for (0..nrv) |q| acc[i][q] = @splat(@as(Real, 0));
                }
                const line_elems = 64 / @sizeOf(Real);
                const b_lines_2k = (2 * nr * @sizeOf(Real) + 63) / 64;
                var k: usize = 0;
                while (k + KUNROLL <= kc) : (k += KUNROLL) {
                    inline for (0..KUNROLL) |u| {
                        if ((u & 1) == 0) {
                            const pf_a = ap + (k + u + 16) * mr;
                            @prefetch(pf_a, .{ .rw = .read, .locality = 3 });
                            const pf_b = bp + (k + u + 4) * nr;
                            inline for (0..b_lines_2k) |l| {
                                @prefetch(pf_b + l * line_elems, .{ .rw = .read, .locality = 3 });
                            }
                        }
                        var bv: [nrv]V = undefined;
                        inline for (0..nrv) |q| bv[q] = vload(bp + (k + u) * nr + q * vw);
                        inline for (0..mr) |i| {
                            const av: V = @splat(ap[(k + u) * mr + i]);
                            inline for (0..nrv) |q| {
                                acc[i][q] = fma(V, av, bv[q], acc[i][q]);
                            }
                        }
                    }
                }
                while (k < kc) : (k += 1) {
                    var bv: [nrv]V = undefined;
                    inline for (0..nrv) |q| bv[q] = vload(bp + k * nr + q * vw);
                    inline for (0..mr) |i| {
                        const av: V = @splat(ap[k * mr + i]);
                        inline for (0..nrv) |q| {
                            acc[i][q] = fma(V, av, bv[q], acc[i][q]);
                        }
                    }
                }
                return acc;
            }

            inline fn kernelFull(
                kc: usize,
                ap: [*]const Real,
                bp: [*]const Real,
                c: [*]Real,
                ldc: usize,
            ) void {
                const acc = accumulate(kc, ap, bp);
                inline for (0..mr) |i| {
                    const dst = c + i * ldc;
                    inline for (0..nrv) |q| {
                        vstore(dst + q * vw, vload(dst + q * vw) + acc[i][q]);
                    }
                }
            }

            fn kernelPartialN(
                comptime NQ: usize,
                kc: usize,
                ap: [*]const Real,
                bp: [*]const Real,
                c: [*]Real,
                ldc: usize,
                mr_eff: usize,
                nr_eff: usize,
                mode: StoreMode,
                gi0: usize,
                gj0: usize,
            ) void {
                var acc: [mr][NQ]V = undefined;
                inline for (0..mr) |i| {
                    inline for (0..NQ) |q| acc[i][q] = @splat(@as(Real, 0));
                }
                var k: usize = 0;
                while (k + KUNROLL <= kc) : (k += KUNROLL) {
                    inline for (0..KUNROLL) |u| {
                        const kk = k + u;
                        var bv: [NQ]V = undefined;
                        inline for (0..NQ) |q| bv[q] = vload(bp + kk * nr + q * vw);
                        inline for (0..mr) |i| {
                            if (i < mr_eff) {
                                const av: V = @splat(ap[kk * mr + i]);
                                inline for (0..NQ) |q| {
                                    acc[i][q] = fma(V, av, bv[q], acc[i][q]);
                                }
                            }
                        }
                    }
                }
                while (k < kc) : (k += 1) {
                    var bv: [NQ]V = undefined;
                    inline for (0..NQ) |q| bv[q] = vload(bp + k * nr + q * vw);
                    inline for (0..mr) |i| {
                        if (i < mr_eff) {
                            const av: V = @splat(ap[k * mr + i]);
                            inline for (0..NQ) |q| {
                                acc[i][q] = fma(V, av, bv[q], acc[i][q]);
                            }
                        }
                    }
                }
                if (mode == .full and nr_eff == NQ * vw) {
                    var i: usize = 0;
                    while (i < mr_eff) : (i += 1) {
                        const dst = c + i * ldc;
                        inline for (0..NQ) |q| {
                            vstore(dst + q * vw, vload(dst + q * vw) + acc[i][q]);
                        }
                    }
                    return;
                }
                var i: usize = 0;
                while (i < mr_eff) : (i += 1) {
                    const g = gi0 + i;
                    const dst = c + i * ldc;
                    inline for (0..NQ) |q| {
                        const qb = q * vw;
                        // Whole vectors inside (outside) the stored part
                        // take one vector update (none); only vectors the
                        // triangle boundary or the column edge cuts go
                        // element by element.
                        const in_cols = qb + vw <= nr_eff;
                        const all_keep = in_cols and switch (mode) {
                            .full => true,
                            .lower => gj0 + qb + vw - 1 <= g,
                            .upper => gj0 + qb >= g,
                        };
                        const none = qb >= nr_eff or switch (mode) {
                            .full => false,
                            .lower => gj0 + qb > g,
                            .upper => gj0 + qb + vw - 1 < g,
                        };
                        if (all_keep) {
                            vstore(dst + qb, vload(dst + qb) + acc[i][q]);
                        } else if (!none) {
                            inline for (0..vw) |j| {
                                const jj = qb + j;
                                const keep = switch (mode) {
                                    .full => true,
                                    .lower => g >= gj0 + jj,
                                    .upper => g <= gj0 + jj,
                                };
                                if (jj < nr_eff and keep) dst[jj] += acc[i][q][j];
                            }
                        }
                    }
                }
            }

            fn kernelPartial(
                kc: usize,
                ap: [*]const Real,
                bp: [*]const Real,
                c: [*]Real,
                ldc: usize,
                mr_eff: usize,
                nr_eff: usize,
                mode: StoreMode,
                gi0: usize,
                gj0: usize,
            ) void {
                // Triangular stores: skip the B vectors whose columns lie
                // wholly outside the stored triangle for every row of the
                // tile (the packed B panel keeps stride `nr`, so a column
                // offset is a pointer offset).
                var bpv = bp;
                var cv = c;
                var gj = gj0;
                var nre = nr_eff;
                switch (mode) {
                    .full => {},
                    .lower => nre = @min(nre, gi0 + mr_eff - gj0),
                    .upper => if (gi0 > gj0) {
                        const skip = @min(((gi0 - gj0) / vw) * vw, ((nre - 1) / vw) * vw);
                        bpv += skip;
                        cv += skip;
                        gj += skip;
                        nre -= skip;
                    },
                }
                if (nre <= vw) {
                    kernelPartialN(1, kc, ap, bpv, cv, ldc, mr_eff, nre, mode, gi0, gj);
                } else if (nrv > 2 and nre <= 2 * vw) {
                    kernelPartialN(2, kc, ap, bpv, cv, ldc, mr_eff, nre, mode, gi0, gj);
                } else if (nrv > 3 and nre <= 3 * vw) {
                    kernelPartialN(3, kc, ap, bpv, cv, ldc, mr_eff, nre, mode, gi0, gj);
                } else {
                    kernelPartialN(nrv, kc, ap, bpv, cv, ldc, mr_eff, nre, mode, gi0, gj);
                }
            }
        } else struct {};

        /// Unpacked small/medium GEMM tiles for real SIMD scalars: no packing
        /// buffers, and beta is applied directly while storing. Threaded calls
        /// split output column tiles across the workspace pool.
        const Direct = if (use_simd) struct {
            const VW = @Vector(vw, Real);

            /// `nn8` hard-codes an 8-column row as two 4-lane f64 vectors or
            /// one 8-lane f32 vector (AVX2). With any other vector width
            /// (SSE/NEON, AVX-512) it would read and write past the 8x8
            /// tiles, so callers must check this and use the generic path.
            pub const has_nn8 = (Real == f64 and vw == 4) or (Real == f32 and vw == 8);

            /// Fully unrolled 8x8 row-major NN kernel. Avoids the generic
            /// small-GEMM dispatch/loop overhead and keeps the eight (f32) or
            /// two 4-row (f64) accumulator tiles in registers.
            pub inline fn nn8(
                comptime alpha_one: bool,
                c: [*]Real,
                ldc: usize,
                a: [*]const Real,
                lda: usize,
                b: [*]const Real,
                ldb: usize,
                k: usize,
                alpha: Real,
                beta: Real,
            ) void {
                if (comptime !has_nn8) @compileError("nn8 needs 4-lane f64 or 8-lane f32 vectors");
                if (comptime Real == f64) {
                    // Keep a compact runtime k loop (two k steps per
                    // iteration). An inline-for over k here gets fully
                    // unrolled by LLVM across both four-row blocks, which
                    // tries to hold 16 live vector accumulators plus B loads
                    // and spills. The empty asm barrier keeps the trip count
                    // opaque so codegen matches Julia's two in-register
                    // 4x8 blocks.
                    var nk = k;
                    std.mem.doNotOptimizeAway(&nk);
                    inline for (0..2) |rb| {
                        const row0 = rb * 4;
                        var acc: [4][2]VW = undefined;
                        inline for (0..4) |r| {
                            inline for (0..2) |q| acc[r][q] = @splat(@as(Real, 0));
                        }
                        var kk: usize = 0;
                        while (kk + 2 <= nk) : (kk += 2) {
                            inline for (0..2) |u| {
                                const ku = kk + u;
                                const b0 = @as(*align(1) const VW, @ptrCast(b + ku * ldb)).*;
                                const b1 = @as(*align(1) const VW, @ptrCast(b + ku * ldb + 4)).*;
                                inline for (0..4) |r| {
                                    var av = a[(row0 + r) * lda + ku];
                                    if (!alpha_one) av *= alpha;
                                    const avv: VW = @splat(av);
                                    acc[r][0] = fma(VW, avv, b0, acc[r][0]);
                                    acc[r][1] = fma(VW, avv, b1, acc[r][1]);
                                }
                            }
                        }
                        while (kk < nk) : (kk += 1) {
                            const b0 = @as(*align(1) const VW, @ptrCast(b + kk * ldb)).*;
                            const b1 = @as(*align(1) const VW, @ptrCast(b + kk * ldb + 4)).*;
                            inline for (0..4) |r| {
                                var av = a[(row0 + r) * lda + kk];
                                if (!alpha_one) av *= alpha;
                                const avv: VW = @splat(av);
                                acc[r][0] = fma(VW, avv, b0, acc[r][0]);
                                acc[r][1] = fma(VW, avv, b1, acc[r][1]);
                            }
                        }
                        if (beta == 0) {
                            inline for (0..4) |r| {
                                const dst = c + (row0 + r) * ldc;
                                @as(*align(1) VW, @ptrCast(dst)).* = acc[r][0];
                                @as(*align(1) VW, @ptrCast(dst + 4)).* = acc[r][1];
                            }
                        } else if (beta == 1) {
                            inline for (0..4) |r| {
                                const dst = c + (row0 + r) * ldc;
                                @as(*align(1) VW, @ptrCast(dst)).* =
                                    @as(*align(1) const VW, @ptrCast(dst)).* + acc[r][0];
                                @as(*align(1) VW, @ptrCast(dst + 4)).* =
                                    @as(*align(1) const VW, @ptrCast(dst + 4)).* + acc[r][1];
                            }
                        } else {
                            const bvbeta: VW = @splat(beta);
                            inline for (0..4) |r| {
                                const dst = c + (row0 + r) * ldc;
                                @as(*align(1) VW, @ptrCast(dst)).* =
                                    @as(*align(1) const VW, @ptrCast(dst)).* * bvbeta + acc[r][0];
                                @as(*align(1) VW, @ptrCast(dst + 4)).* =
                                    @as(*align(1) const VW, @ptrCast(dst + 4)).* * bvbeta + acc[r][1];
                            }
                        }
                    }
                } else {
                    var acc: [8]VW = undefined;
                    inline for (0..8) |r| acc[r] = @splat(@as(Real, 0));
                    inline for (0..8) |kk| {
                        const bv = @as(*align(1) const VW, @ptrCast(b + kk * ldb)).*;
                        inline for (0..8) |r| {
                            var av = a[r * lda + kk];
                            if (!alpha_one) av *= alpha;
                            const avv: VW = @splat(av);
                            acc[r] = fma(VW, avv, bv, acc[r]);
                        }
                    }
                    if (beta == 0) {
                        inline for (0..8) |r| {
                            const dst = c + r * ldc;
                            @as(*align(1) VW, @ptrCast(dst)).* = acc[r];
                        }
                    } else if (beta == 1) {
                        inline for (0..8) |r| {
                            const dst = c + r * ldc;
                            @as(*align(1) VW, @ptrCast(dst)).* =
                                @as(*align(1) const VW, @ptrCast(dst)).* + acc[r];
                        }
                    } else {
                        const bvbeta: VW = @splat(beta);
                        inline for (0..8) |r| {
                            const dst = c + r * ldc;
                            @as(*align(1) VW, @ptrCast(dst)).* =
                                @as(*align(1) const VW, @ptrCast(dst)).* * bvbeta + acc[r];
                        }
                    }
                }
            }

            const AlphaMode = enum { one, neg, general };

            inline fn alphaMode(alpha: Real) AlphaMode {
                if (alpha == 1) return .one;
                if (alpha == -1) return .neg;
                return .general;
            }

            fn directRows(comptime NV: usize) usize {
                const regs = config.Arch.registerCount(config.arch);
                const r = (regs - NV - 1) / NV;
                return @max(@as(usize, 2), @min(r, @as(usize, 16)));
            }

            inline fn rowBlock(
                comptime RB: usize,
                comptime NV: usize,
                comptime atr: bool,
                comptime amode: AlphaMode,
                c: [*]Real,
                ldc: usize,
                a: [*]const Real,
                lda: usize,
                b: [*]const Real,
                ldb: usize,
                row0: usize,
                j0: usize,
                k: usize,
                alpha: Real,
                beta: Real,
            ) void {
                @setEvalBranchQuota(100_000);
                var acc: [RB][NV]VW = undefined;
                inline for (0..RB) |r| {
                    inline for (0..NV) |q| acc[r][q] = @splat(@as(Real, 0));
                }
                // The 27-accumulator AVX-512 tile (`wide3`) runs its k loop
                // without unrolling, like Julia's: unrolled copies let LLVM
                // hoist B loads of later k steps and spill accumulators.
                const U: usize = if (RB * NV + NV + 1 > 28) 1 else 4;
                var kk: usize = 0;
                while (kk + U <= k) : (kk += U) {
                    inline for (0..U) |u| {
                        const ku = kk + u;
                        var bv: [NV]VW = undefined;
                        inline for (0..NV) |q| {
                            bv[q] = @as(*align(1) const VW, @ptrCast(b + ku * ldb + j0 + q * vw)).*;
                        }
                        inline for (0..RB) |r| {
                            var av = if (atr) a[ku * lda + row0 + r] else a[(row0 + r) * lda + ku];
                            if (comptime amode == .general) {
                                av *= alpha;
                            }
                            const avv: VW = @splat(av);
                            inline for (0..NV) |q| {
                                acc[r][q] = fma(VW, avv, bv[q], acc[r][q]);
                            }
                        }
                    }
                }
                while (kk < k) : (kk += 1) {
                    var bv: [NV]VW = undefined;
                    inline for (0..NV) |q| {
                        bv[q] = @as(*align(1) const VW, @ptrCast(b + kk * ldb + j0 + q * vw)).*;
                    }
                    inline for (0..RB) |r| {
                        var av = if (atr) a[kk * lda + row0 + r] else a[(row0 + r) * lda + kk];
                        if (comptime amode == .general) {
                            av *= alpha;
                        }
                        const avv: VW = @splat(av);
                        inline for (0..NV) |q| {
                            acc[r][q] = fma(VW, avv, bv[q], acc[r][q]);
                        }
                    }
                }
                if (beta == 0) {
                    inline for (0..RB) |r| {
                        inline for (0..NV) |q| {
                            const dst = c + (row0 + r) * ldc + j0 + q * vw;
                            @as(*align(1) VW, @ptrCast(dst)).* =
                                if (comptime amode == .neg) -acc[r][q] else acc[r][q];
                        }
                    }
                } else if (beta == 1) {
                    inline for (0..RB) |r| {
                        inline for (0..NV) |q| {
                            const dst = c + (row0 + r) * ldc + j0 + q * vw;
                            const old = @as(*align(1) const VW, @ptrCast(dst)).*;
                            @as(*align(1) VW, @ptrCast(dst)).* =
                                if (comptime amode == .neg) old - acc[r][q] else old + acc[r][q];
                        }
                    }
                } else {
                    const bvbeta: VW = @splat(beta);
                    inline for (0..RB) |r| {
                        inline for (0..NV) |q| {
                            const dst = c + (row0 + r) * ldc + j0 + q * vw;
                            const old = @as(*align(1) const VW, @ptrCast(dst)).* * bvbeta;
                            @as(*align(1) VW, @ptrCast(dst)).* =
                                if (comptime amode == .neg) old - acc[r][q] else old + acc[r][q];
                        }
                    }
                }
            }

            inline fn colBlock(
                comptime NV: usize,
                comptime atr: bool,
                comptime amode: AlphaMode,
                c: [*]Real,
                ldc: usize,
                a: [*]const Real,
                lda: usize,
                b: [*]const Real,
                ldb: usize,
                m: usize,
                j0: usize,
                k: usize,
                alpha: Real,
                beta: Real,
            ) void {
                const MRD = comptime directRows(NV);
                var row0: usize = 0;
                while (row0 + MRD <= m) : (row0 += MRD) {
                    rowBlock(MRD, NV, atr, amode, c, ldc, a, lda, b, ldb, row0, j0, k, alpha, beta);
                }
                if (comptime MRD > 8) {
                    while (row0 + 8 <= m) : (row0 += 8) {
                        rowBlock(8, NV, atr, amode, c, ldc, a, lda, b, ldb, row0, j0, k, alpha, beta);
                    }
                }
                if (comptime MRD > 4) {
                    while (row0 + 4 <= m) : (row0 += 4) {
                        rowBlock(4, NV, atr, amode, c, ldc, a, lda, b, ldb, row0, j0, k, alpha, beta);
                    }
                }
                if (comptime MRD > 2) {
                    while (row0 + 2 <= m) : (row0 += 2) {
                        rowBlock(2, NV, atr, amode, c, ldc, a, lda, b, ldb, row0, j0, k, alpha, beta);
                    }
                }
                while (row0 < m) : (row0 += 1) {
                    rowBlock(1, NV, atr, amode, c, ldc, a, lda, b, ldb, row0, j0, k, alpha, beta);
                }
            }

            /// Half-width column tile for remainders narrower than one full
            /// vector (e.g. the 8-column tail on an AVX-512 f32 host, where a
            /// full tile is 16/32 columns). Uses the same k-ordered FMA as the
            /// full tiles and scalar tail, so rounding is unchanged.
            inline fn halfRowBlock(
                comptime RB: usize,
                comptime atr: bool,
                comptime amode: AlphaMode,
                c: [*]Real,
                ldc: usize,
                a: [*]const Real,
                lda: usize,
                b: [*]const Real,
                ldb: usize,
                row0: usize,
                j0: usize,
                k: usize,
                alpha: Real,
                beta: Real,
            ) void {
                @setEvalBranchQuota(50_000);
                const hv = vw / 2;
                const HV = @Vector(hv, Real);
                var acc: [RB]HV = undefined;
                inline for (0..RB) |r| acc[r] = @splat(@as(Real, 0));
                var kk: usize = 0;
                while (kk + 4 <= k) : (kk += 4) {
                    inline for (0..4) |u| {
                        const ku = kk + u;
                        const bv = @as(*align(1) const HV, @ptrCast(b + ku * ldb + j0)).*;
                        inline for (0..RB) |r| {
                            var av = if (atr) a[ku * lda + row0 + r] else a[(row0 + r) * lda + ku];
                            if (comptime amode == .general) {
                                av *= alpha;
                            }
                            const avv: HV = @splat(av);
                            acc[r] = fma(HV, avv, bv, acc[r]);
                        }
                    }
                }
                while (kk < k) : (kk += 1) {
                    const bv = @as(*align(1) const HV, @ptrCast(b + kk * ldb + j0)).*;
                    inline for (0..RB) |r| {
                        var av = if (atr) a[kk * lda + row0 + r] else a[(row0 + r) * lda + kk];
                        if (comptime amode == .general) {
                            av *= alpha;
                        }
                        const avv: HV = @splat(av);
                        acc[r] = fma(HV, avv, bv, acc[r]);
                    }
                }
                if (beta == 0) {
                    inline for (0..RB) |r| {
                        const dst = c + (row0 + r) * ldc + j0;
                        @as(*align(1) HV, @ptrCast(dst)).* =
                            if (comptime amode == .neg) -acc[r] else acc[r];
                    }
                } else if (beta == 1) {
                    inline for (0..RB) |r| {
                        const dst = c + (row0 + r) * ldc + j0;
                        const old = @as(*align(1) const HV, @ptrCast(dst)).*;
                        @as(*align(1) HV, @ptrCast(dst)).* =
                            if (comptime amode == .neg) old - acc[r] else old + acc[r];
                    }
                } else {
                    const bvbeta: HV = @splat(beta);
                    inline for (0..RB) |r| {
                        const dst = c + (row0 + r) * ldc + j0;
                        const old = @as(*align(1) const HV, @ptrCast(dst)).* * bvbeta;
                        @as(*align(1) HV, @ptrCast(dst)).* =
                            if (comptime amode == .neg) old - acc[r] else old + acc[r];
                    }
                }
            }

            inline fn halfColBlock(
                comptime atr: bool,
                comptime amode: AlphaMode,
                c: [*]Real,
                ldc: usize,
                a: [*]const Real,
                lda: usize,
                b: [*]const Real,
                ldb: usize,
                m: usize,
                j0: usize,
                k: usize,
                alpha: Real,
                beta: Real,
            ) void {
                var row0: usize = 0;
                while (row0 + 8 <= m) : (row0 += 8) {
                    halfRowBlock(8, atr, amode, c, ldc, a, lda, b, ldb, row0, j0, k, alpha, beta);
                }
                while (row0 + 4 <= m) : (row0 += 4) {
                    halfRowBlock(4, atr, amode, c, ldc, a, lda, b, ldb, row0, j0, k, alpha, beta);
                }
                while (row0 + 2 <= m) : (row0 += 2) {
                    halfRowBlock(2, atr, amode, c, ldc, a, lda, b, ldb, row0, j0, k, alpha, beta);
                }
                while (row0 < m) : (row0 += 1) {
                    halfRowBlock(1, atr, amode, c, ldc, a, lda, b, ldb, row0, j0, k, alpha, beta);
                }
            }

            fn scalarCols(
                comptime atr: bool,
                comptime amode: AlphaMode,
                c: [*]Real,
                ldc: usize,
                a: [*]const Real,
                lda: usize,
                b: [*]const Real,
                ldb: usize,
                m: usize,
                j0: usize,
                nc: usize,
                k: usize,
                alpha: Real,
                beta: Real,
            ) void {
                var j: usize = 0;
                while (j < nc) : (j += 1) {
                    var i: usize = 0;
                    while (i < m) : (i += 1) {
                        var s: Real = 0;
                        var kk: usize = 0;
                        while (kk < k) : (kk += 1) {
                            var av = if (atr) a[kk * lda + i] else a[i * lda + kk];
                            if (comptime amode == .general) {
                                av *= alpha;
                            }
                            s = fma(Real, av, b[kk * ldb + j0 + j], s);
                        }
                        const dst = c + i * ldc + j0 + j;
                        if (comptime amode == .neg) {
                            if (beta == 0) {
                                dst[0] = -s;
                            } else if (beta == 1) {
                                dst[0] -= s;
                            } else {
                                dst[0] = dst[0] * beta - s;
                            }
                        } else if (beta == 0) {
                            dst[0] = s;
                        } else if (beta == 1) {
                            dst[0] += s;
                        } else {
                            dst[0] = dst[0] * beta + s;
                        }
                    }
                }
            }

            /// AVX-512 f32: lead with 3-vector (48-column) direct tiles,
            /// 9 rows x 3 ZMM = 27 accumulators (Julia's
            /// `_direct_bn_float32_avx512_v3!`). The packed 14x32 register
            /// tile reads 14 A rows per k step; the wider, shorter tile
            /// measured ~10% faster on direct-path sizes. Every element is
            /// still a k-ordered FMA chain, so results do not change.
            const wide3 = Real == f32 and config.arch == .x86_avx512 and nrv == 2;

            inline fn kernelMode(
                comptime atr: bool,
                comptime amode: AlphaMode,
                c: [*]Real,
                ldc: usize,
                a: [*]const Real,
                lda: usize,
                b: [*]const Real,
                ldb: usize,
                m: usize,
                n: usize,
                k: usize,
                alpha: Real,
                beta: Real,
            ) void {
                var j0: usize = 0;
                while (j0 < n) {
                    const rem = n - j0;
                    if (comptime wide3) {
                        if (rem >= 3 * vw) {
                            colBlock(3, atr, amode, c, ldc, a, lda, b, ldb, m, j0, k, alpha, beta);
                            j0 += 3 * vw;
                            continue;
                        }
                    }
                    if (rem >= nr and (nrv != 3 or rem != 4 * vw)) {
                        colBlock(nrv, atr, amode, c, ldc, a, lda, b, ldb, m, j0, k, alpha, beta);
                        j0 += nr;
                    } else if (rem >= 2 * vw) {
                        colBlock(2, atr, amode, c, ldc, a, lda, b, ldb, m, j0, k, alpha, beta);
                        j0 += 2 * vw;
                    } else if (rem >= vw) {
                        colBlock(1, atr, amode, c, ldc, a, lda, b, ldb, m, j0, k, alpha, beta);
                        j0 += vw;
                    } else if (vw / 2 >= 2 and rem >= vw / 2) {
                        halfColBlock(atr, amode, c, ldc, a, lda, b, ldb, m, j0, k, alpha, beta);
                        j0 += vw / 2;
                    } else {
                        scalarCols(atr, amode, c, ldc, a, lda, b, ldb, m, j0, rem, k, alpha, beta);
                        j0 = n;
                    }
                }
            }

            inline fn transposeB(dst: [*]Real, src: [*]const Real, lds: usize, n: usize, k: usize) void {
                if (comptime Real == f64) {
                    var p0: usize = 0;
                    while (p0 + 8 <= k) : (p0 += 8) {
                        var j0: usize = 0;
                        while (j0 + 8 <= n) : (j0 += 8) {
                            transpose8x8F64(src + j0 * lds + p0, lds, dst + p0 * n + j0, n);
                        }
                        while (j0 + 4 <= n) : (j0 += 4) {
                            transpose4x4F64(src + j0 * lds + p0, lds, dst + p0 * n + j0, n);
                            transpose4x4F64(src + j0 * lds + p0 + 4, lds, dst + (p0 + 4) * n + j0, n);
                        }
                        while (j0 < n) : (j0 += 1) {
                            inline for (0..8) |p| dst[(p0 + p) * n + j0] = src[j0 * lds + p0 + p];
                        }
                    }
                    while (p0 + 4 <= k) : (p0 += 4) {
                        var j0: usize = 0;
                        while (j0 + 4 <= n) : (j0 += 4) {
                            transpose4x4F64(src + j0 * lds + p0, lds, dst + p0 * n + j0, n);
                        }
                        while (j0 < n) : (j0 += 1) {
                            inline for (0..4) |p| dst[(p0 + p) * n + j0] = src[j0 * lds + p0 + p];
                        }
                    }
                    while (p0 < k) : (p0 += 1) {
                        var j: usize = 0;
                        while (j < n) : (j += 1) dst[p0 * n + j] = src[j * lds + p0];
                    }
                } else {
                    var p0: usize = 0;
                    while (p0 + 8 <= k) : (p0 += 8) {
                        var j0: usize = 0;
                        while (j0 + 8 <= n) : (j0 += 8) {
                            transpose8x8F32(src + j0 * lds + p0, lds, dst + p0 * n + j0, n);
                        }
                        while (j0 < n) : (j0 += 1) {
                            inline for (0..8) |p| dst[(p0 + p) * n + j0] = src[j0 * lds + p0 + p];
                        }
                    }
                    while (p0 < k) : (p0 += 1) {
                        var j: usize = 0;
                        while (j < n) : (j += 1) dst[p0 * n + j] = src[j * lds + p0];
                    }
                }
            }

            const Ctx = struct {
                c: [*]Real,
                ldc: usize,
                a: [*]const Real,
                lda: usize,
                atr: bool,
                b: [*]const Real,
                ldb: usize,
                btr: bool,
                m: usize,
                n: usize,
                k: usize,
                alpha: Real,
                beta: Real,
                amode: AlphaMode,
                /// Transposed-B scratch (`btr`): worker columns c0..c0+nc
                /// use the disjoint region `tmp[c0*k ..][0 .. nc*k]`, so the
                /// total is `n*k` for every thread count.
                tmp: [*]Real,
                /// Split rows instead of columns (narrow n). B is then read
                /// whole: from `tmp` (pre-transposed, ld = n) if `btr`.
                row_split: bool = false,
            };

            fn runRowsMode(
                comptime atr: bool,
                comptime amode: AlphaMode,
                ctx: *const Ctx,
                r0: usize,
                nr_: usize,
            ) void {
                const ap = if (atr) ctx.a + r0 else ctx.a + r0 * ctx.lda;
                const bp: [*]const Real = if (ctx.btr) ctx.tmp else ctx.b;
                const ldb = if (ctx.btr) ctx.n else ctx.ldb;
                kernelMode(atr, amode, ctx.c + r0 * ctx.ldc, ctx.ldc, ap, ctx.lda, bp, ldb, nr_, ctx.n, ctx.k, ctx.alpha, ctx.beta);
            }

            const direct_panel: usize = if (wide3) 3 * vw else @max(16, std.math.lcm(nr, 8));

            fn runRangeMode(
                comptime atr: bool,
                comptime amode: AlphaMode,
                ctx: *const Ctx,
                c0: usize,
                nc: usize,
            ) void {
                if (ctx.btr) {
                    const bp = ctx.tmp + c0 * ctx.k;
                    const panel = direct_panel;
                    var jj: usize = 0;
                    while (jj < nc) {
                        const pw = @min(panel, nc - jj);
                        transposeB(bp, ctx.b + (c0 + jj) * ctx.ldb, ctx.ldb, pw, ctx.k);
                        kernelMode(atr, amode, ctx.c + c0 + jj, ctx.ldc, ctx.a, ctx.lda, bp, pw, ctx.m, pw, ctx.k, ctx.alpha, ctx.beta);
                        jj += pw;
                    }
                } else {
                    kernelMode(atr, amode, ctx.c + c0, ctx.ldc, ctx.a, ctx.lda, ctx.b + c0, ctx.ldb, ctx.m, nc, ctx.k, ctx.alpha, ctx.beta);
                }
            }

            /// Serial range without the Ctx indirection/function-pointer
            /// boundary used by the worker pool. Small single-threaded GEMMs
            /// otherwise spend more time setting up jobRun than multiplying.
            inline fn runSerialMode(
                comptime atr: bool,
                comptime amode: AlphaMode,
                c: [*]Real,
                ldc: usize,
                a: [*]const Real,
                lda: usize,
                b: [*]const Real,
                ldb: usize,
                btr: bool,
                tmp: [*]Real,
                m: usize,
                n: usize,
                k: usize,
                alpha: Real,
                beta: Real,
            ) void {
                if (btr) {
                    // Whole 8x8 transpose blocks and whole direct column tiles:
                    // matches Julia's AVX2 panel (24 f64 / 16 f32) so `f64`
                    // NT dimensions like 16/32/64 do not fall into narrower
                    // column tiles than the NN path.
                    const panel = direct_panel;
                    var jj: usize = 0;
                    while (jj < n) {
                        const pw = @min(panel, n - jj);
                        transposeB(tmp, b + jj * ldb, ldb, pw, k);
                        kernelMode(atr, amode, c + jj, ldc, a, lda, tmp, pw, m, pw, k, alpha, beta);
                        jj += pw;
                    }
                } else {
                    kernelMode(atr, amode, c, ldc, a, lda, b, ldb, m, n, k, alpha, beta);
                }
            }

            fn jobRun(ctx_raw: *const anyopaque, worker: usize, nworkers: usize) void {
                const ctx: *const Ctx = @ptrCast(@alignCast(ctx_raw));
                if (ctx.row_split) {
                    // Every element's arithmetic is independent of the row
                    // block it lands in, so row strips match a serial run.
                    const rt = (ctx.m + 3) / 4;
                    const r0 = ((rt * worker) / nworkers) * 4;
                    const r1 = @min(ctx.m, ((rt * (worker + 1)) / nworkers) * 4);
                    if (r0 >= r1) return;
                    const nrr = r1 - r0;
                    inline for (.{ AlphaMode.one, AlphaMode.neg, AlphaMode.general }) |mode_v| {
                        if (ctx.amode == mode_v) {
                            if (ctx.atr) runRowsMode(true, mode_v, ctx, r0, nrr) else runRowsMode(false, mode_v, ctx, r0, nrr);
                        }
                    }
                    return;
                }
                const cpt = 2 * vw;
                const tiles = (ctx.n + cpt - 1) / cpt;
                const t0 = (tiles * worker) / nworkers;
                const t1 = (tiles * (worker + 1)) / nworkers;
                const c0 = t0 * cpt;
                const c1 = @min(ctx.n, t1 * cpt);
                if (c0 >= c1) return;
                const nc = c1 - c0;
                inline for (.{ AlphaMode.one, AlphaMode.neg, AlphaMode.general }) |mode_v| {
                    if (ctx.amode == mode_v) {
                        if (ctx.atr) {
                            runRangeMode(true, mode_v, ctx, c0, nc);
                        } else {
                            runRangeMode(false, mode_v, ctx, c0, nc);
                        }
                    }
                }
            }

            /// Transposed-B staging capacity: the packed-A/packed-B part of a
            /// single-thread workspace's B buffer (every workspace is at
            /// least this large; the deeper packed-B/direct-A term is left
            /// out), so the path taken never depends on the workspace's
            /// thread count. Same formula as Julia's `_direct_btr_len`
            /// (values differ where Zig's blocking is target-derived).
            const btr_len: usize = KCP * @max(NC + 2 * NR, alignUp(NB_TRSM, NR));
            /// Largest m*n*k (multiply-adds) the direct kernels take. Julia's
            /// Float64 limit matches (2^24); its Float32 limit is higher on
            /// AVX-512 hosts (2^28 vs 2^27), so there the two backends can pick
            /// different GEMM paths (and round differently) for mid-size
            /// products.
            const work_limit: usize = if (Real == f32) 1 << 27 else 1 << 24;

            fn run(
                ws: *Workspace,
                c: [*]Real,
                ldc: usize,
                a: [*]const Real,
                lda: usize,
                atr: bool,
                b: [*]const Real,
                ldb: usize,
                btr: bool,
                m: usize,
                n: usize,
                k: usize,
                alpha: Real,
                beta: Real,
                req: usize,
            ) bool {
                const work = mulCap(mulCap(m, n, sat), k, sat);
                if (work > work_limit) return false;
                if (btr and k > btr_len) return false;
                // A transposed B is staged in column blocks that fit `cap`:
                // `btr_len` in a full workspace, possibly less in a
                // `Workspace.slotView` (whose `slotFits` check covers k
                // columns). Every column's arithmetic is independent of the
                // block and strip it lands in, so the result is the same.
                const cap = @min(btr_len, ws.b.len);
                std.debug.assert(!btr or cap >= k);
                var bw: usize = n;
                if (btr and mulCap(n, k, sat) > cap) {
                    bw = cap / k;
                    if (bw >= 2 * vw) bw -= bw % (2 * vw);
                }
                var j0: usize = 0;
                while (j0 < n) {
                    const w = @min(bw, n - j0);
                    const bj = if (btr) b + j0 * ldb else b + j0;
                    runBlock(ws, c + j0, ldc, a, lda, atr, bj, ldb, btr, m, w, k, alpha, beta, req);
                    j0 += w;
                }
                return true;
            }

            fn runBlock(
                ws: *Workspace,
                c: [*]Real,
                ldc: usize,
                a: [*]const Real,
                lda: usize,
                atr: bool,
                b: [*]const Real,
                ldb: usize,
                btr: bool,
                m: usize,
                n: usize,
                k: usize,
                alpha: Real,
                beta: Real,
                req: usize,
            ) void {
                const work = mulCap(mulCap(m, n, sat), k, sat);
                const cpt = 2 * vw;
                const tiles = (n + cpt - 1) / cpt;
                var nw: usize = 1;
                var row_split = false;
                if (req > 1) {
                    const req_w = workThreads(req, work);
                    // Too few column tiles for the requested threads (narrow
                    // n): split rows when that yields more workers.
                    const row_tiles = (m + 15) / 16;
                    if (tiles < req_w and row_tiles > tiles) {
                        row_split = true;
                        nw = @min(req_w, row_tiles);
                    } else if (tiles >= 2) {
                        nw = @min(req_w, tiles);
                    }
                    if (btr and nw > 1 and !row_split) nw = @max(@as(usize, 1), ws.ensureWorkers(nw));
                }
                // Disjoint per-worker regions: `n*k <= btr_len` in total.
                std.debug.assert(!btr or n * k <= @min(btr_len, ws.b.len));
                const mode = alphaMode(alpha);
                if (nw <= 1) {
                    inline for (.{ AlphaMode.one, AlphaMode.neg, AlphaMode.general }) |mode_v| {
                        if (mode == mode_v) {
                            if (atr) {
                                runSerialMode(true, mode_v, c, ldc, a, lda, b, ldb, btr, ws.b.ptr, m, n, k, alpha, beta);
                            } else {
                                runSerialMode(false, mode_v, c, ldc, a, lda, b, ldb, btr, ws.b.ptr, m, n, k, alpha, beta);
                            }
                        }
                    }
                    return;
                }
                if (row_split and btr) transposeB(ws.b.ptr, b, ldb, n, k);
                const ctx = Ctx{
                    .c = c,
                    .ldc = ldc,
                    .a = a,
                    .lda = lda,
                    .atr = atr,
                    .b = b,
                    .ldb = ldb,
                    .btr = btr,
                    .m = m,
                    .n = n,
                    .k = k,
                    .alpha = alpha,
                    .beta = beta,
                    .amode = mode,
                    .tmp = ws.b.ptr,
                    .row_split = row_split and nw > 1,
                };
                ws.pool.run(.{ .ctx = @ptrCast(&ctx), .runFn = jobRun }, nw);
            }

            /// Boolean compatibility wrapper for callers that only select
            /// alpha == 1 vs general (packed paths pre-negate B themselves).
            inline fn kernel(
                comptime atr: bool,
                comptime alpha_one: bool,
                c: [*]Real,
                ldc: usize,
                a: [*]const Real,
                lda: usize,
                b: [*]const Real,
                ldb: usize,
                m: usize,
                n: usize,
                k: usize,
                alpha: Real,
                beta: Real,
            ) void {
                kernelMode(atr, if (comptime alpha_one) AlphaMode.one else AlphaMode.general, c, ldc, a, lda, b, ldb, m, n, k, alpha, beta);
            }

            inline fn runSerial(
                comptime atr: bool,
                comptime alpha_one: bool,
                c: [*]Real,
                ldc: usize,
                a: [*]const Real,
                lda: usize,
                b: [*]const Real,
                ldb: usize,
                btr: bool,
                tmp: [*]Real,
                m: usize,
                n: usize,
                k: usize,
                alpha: Real,
                beta: Real,
            ) void {
                runSerialMode(atr, if (comptime alpha_one) AlphaMode.one else AlphaMode.general, c, ldc, a, lda, b, ldb, btr, tmp, m, n, k, alpha, beta);
            }

            pub inline fn runSerialAuto(
                comptime atr: bool,
                c: [*]Real,
                ldc: usize,
                a: [*]const Real,
                lda: usize,
                b: [*]const Real,
                ldb: usize,
                btr: bool,
                tmp: [*]Real,
                m: usize,
                n: usize,
                k: usize,
                alpha: Real,
                beta: Real,
            ) void {
                const mode = alphaMode(alpha);
                inline for (.{ AlphaMode.one, AlphaMode.neg, AlphaMode.general }) |mode_v| {
                    if (mode == mode_v) {
                        runSerialMode(atr, mode_v, c, ldc, a, lda, b, ldb, btr, tmp, m, n, k, alpha, beta);
                    }
                }
            }

            pub inline fn supports(ws: *Workspace) bool {
                return ws.b.len >= btr_len;
            }
        } else struct {};

        fn ukernelScalar(
            ap: [*]const Real,
            bp: [*]const Real,
            c: [*]Real,
            ldc: usize,
            kcp: usize,
            rows: usize,
            cols: usize,
            row_base: usize,
            col_base: usize,
            mode: StoreMode,
        ) void {
            var acc: [mr][nr]Real = undefined;
            inline for (0..mr) |i| {
                inline for (0..nr) |j| acc[i][j] = ops.zero();
            }
            var k: usize = 0;
            while (k < kcp) : (k += 1) {
                var av: [mr]Real = undefined;
                var bv: [nr]Real = undefined;
                // Rows >= `rows` of a partial panel are never packed: skip them.
                inline for (0..mr) |i| av[i] = if (i < rows) ap[k * mr + i] else ops.zero();
                inline for (0..nr) |j| bv[j] = bp[k * nr + j];
                inline for (0..mr) |i| {
                    if (i < rows) {
                        inline for (0..nr) |j| {
                            if (j < cols) {
                                acc[i][j] = ops.mulAdd(av[i], bv[j], acc[i][j]);
                            }
                        }
                    }
                }
            }
            inline for (0..mr) |i| {
                if (i < rows) {
                    const g = row_base + i;
                    const crow = c + i * ldc;
                    inline for (0..nr) |j| {
                        if (j < cols) {
                            const keep = switch (mode) {
                                .full => true,
                                .lower => g >= col_base + j,
                                .upper => g <= col_base + j,
                            };
                            if (keep) crow[j] = ops.add(crow[j], acc[i][j]);
                        }
                    }
                }
            }
        }

        inline fn ukernel(
            ap: [*]const Real,
            bp: [*]const Real,
            c: [*]Real,
            ldc: usize,
            kcp: usize,
            rows: usize,
            cols: usize,
            row_base: usize,
            col_base: usize,
            mode: StoreMode,
        ) void {
            if (comptime use_simd) {
                if (rows == MR and cols == NR and mode == .full) {
                    Simd.kernelFull(kcp, ap, bp, c, ldc);
                } else {
                    Simd.kernelPartial(kcp, ap, bp, c, ldc, rows, cols, mode, row_base, col_base);
                }
            } else {
                ukernelScalar(ap, bp, c, ldc, kcp, rows, cols, row_base, col_base, mode);
            }
        }

        // ------------------------------------------------------------------
        // Packing
        // ------------------------------------------------------------------

        fn packAGen(
            comptime tr: bool,
            comptime cj: bool,
            a: [*]const Real,
            lda: usize,
            ic: usize,
            mc: usize,
            pc: usize,
            kc: usize,
            alpha: Real,
            ap: [*]Real,
            kcp: usize,
        ) void {
            // Pack each MR x kcp micro-panel k-major: the MR row values for a
            // given k are contiguous, matching the broadcast loads in the
            // microkernel and enabling sequential prefetching.
            const alpha_one = ops.isOne(alpha);
            var ir: usize = 0;
            while (ir < mc) : (ir += mr) {
                const rows: usize = @min(mr, mc - ir);
                const base = (ir / mr) * mr * kcp;
                if (!tr) {
                    var k: usize = 0;
                    if (comptime (use_simd and Real == f64 and mr == 4 and vw == 4)) {
                        if (!cj and alpha_one and rows == mr) {
                            const V4 = @Vector(4, f64);
                            while (k + 4 <= kc) : (k += 4) {
                                const r0 = @as(*align(1) const V4, @ptrCast(a + (ic + ir + 0) * lda + pc + k)).*;
                                const r1 = @as(*align(1) const V4, @ptrCast(a + (ic + ir + 1) * lda + pc + k)).*;
                                const r2 = @as(*align(1) const V4, @ptrCast(a + (ic + ir + 2) * lda + pc + k)).*;
                                const r3 = @as(*align(1) const V4, @ptrCast(a + (ic + ir + 3) * lda + pc + k)).*;
                                const t0 = @shuffle(f64, r0, r1, @Vector(4, i32){ 0, -1, 1, -2 });
                                const t1 = @shuffle(f64, r0, r1, @Vector(4, i32){ 2, -3, 3, -4 });
                                const t2 = @shuffle(f64, r2, r3, @Vector(4, i32){ 0, -1, 1, -2 });
                                const t3 = @shuffle(f64, r2, r3, @Vector(4, i32){ 2, -3, 3, -4 });
                                const o0 = @shuffle(f64, t0, t2, @Vector(4, i32){ 0, 1, -1, -2 });
                                const o1 = @shuffle(f64, t0, t2, @Vector(4, i32){ 2, 3, -3, -4 });
                                const o2 = @shuffle(f64, t1, t3, @Vector(4, i32){ 0, 1, -1, -2 });
                                const o3 = @shuffle(f64, t1, t3, @Vector(4, i32){ 2, 3, -3, -4 });
                                const d = ap + base + k * 4;
                                @as(*align(1) V4, @ptrCast(d + 0)).* = o0;
                                @as(*align(1) V4, @ptrCast(d + 4)).* = o1;
                                @as(*align(1) V4, @ptrCast(d + 8)).* = o2;
                                @as(*align(1) V4, @ptrCast(d + 12)).* = o3;
                            }
                        }
                    } else if (comptime (use_simd and Real == f32 and mr == 6 and vw == 8)) {
                        if (!cj and alpha_one and rows == mr) {
                            const V4 = @Vector(4, f32);
                            while (k + 4 <= kc) : (k += 4) {
                                const r0 = @as(*align(1) const V4, @ptrCast(a + (ic + ir + 0) * lda + pc + k)).*;
                                const r1 = @as(*align(1) const V4, @ptrCast(a + (ic + ir + 1) * lda + pc + k)).*;
                                const r2 = @as(*align(1) const V4, @ptrCast(a + (ic + ir + 2) * lda + pc + k)).*;
                                const r3 = @as(*align(1) const V4, @ptrCast(a + (ic + ir + 3) * lda + pc + k)).*;
                                const r4 = @as(*align(1) const V4, @ptrCast(a + (ic + ir + 4) * lda + pc + k)).*;
                                const r5 = @as(*align(1) const V4, @ptrCast(a + (ic + ir + 5) * lda + pc + k)).*;
                                const t0 = @shuffle(f32, r0, r1, @Vector(4, i32){ 0, -1, 1, -2 });
                                const t1 = @shuffle(f32, r0, r1, @Vector(4, i32){ 2, -3, 3, -4 });
                                const t2 = @shuffle(f32, r2, r3, @Vector(4, i32){ 0, -1, 1, -2 });
                                const t3 = @shuffle(f32, r2, r3, @Vector(4, i32){ 2, -3, 3, -4 });
                                const o0 = @shuffle(f32, t0, t2, @Vector(4, i32){ 0, 1, -1, -2 });
                                const o1 = @shuffle(f32, t0, t2, @Vector(4, i32){ 2, 3, -3, -4 });
                                const o2 = @shuffle(f32, t1, t3, @Vector(4, i32){ 0, 1, -1, -2 });
                                const o3 = @shuffle(f32, t1, t3, @Vector(4, i32){ 2, 3, -3, -4 });
                                const d = ap + base + k * 6;
                                inline for (0..4) |j| {
                                    const oj = switch (j) {
                                        0 => o0,
                                        1 => o1,
                                        2 => o2,
                                        else => o3,
                                    };
                                    @as(*align(1) V4, @ptrCast(d + j * 6)).* = oj;
                                    d[j * 6 + 4] = r4[j];
                                    d[j * 6 + 5] = r5[j];
                                }
                            }
                        }
                    }
                    while (k < kc) : (k += 1) {
                        const dst = ap + base + k * mr;
                        var i: usize = 0;
                        while (i < rows) : (i += 1) {
                            var v = a[(ic + ir + i) * lda + pc + k];
                            if (cj) v = ops.conj(v);
                            if (!alpha_one) v = ops.mul(alpha, v);
                            dst[i] = v;
                        }
                    }
                    while (k < kcp) : (k += 1) {
                        const dst = ap + base + k * mr;
                        var i: usize = 0;
                        while (i < rows) : (i += 1) dst[i] = ops.zero();
                    }
                } else if (comptime use_simd) {
                    var k: usize = 0;
                    if (alpha_one and rows == mr) {
                        while (k < kc) : (k += 1) {
                            const dst = ap + base + k * mr;
                            const src = a + (pc + k) * lda + ic + ir;
                            inline for (0..mr) |ii| dst[ii] = src[ii];
                        }
                    } else if (alpha_one) {
                        while (k < kc) : (k += 1) {
                            const dst = ap + base + k * mr;
                            const src = a + (pc + k) * lda + ic + ir;
                            var ii: usize = 0;
                            while (ii < rows) : (ii += 1) dst[ii] = src[ii];
                        }
                    } else if (rows == mr) {
                        while (k < kc) : (k += 1) {
                            const dst = ap + base + k * mr;
                            const src = a + (pc + k) * lda + ic + ir;
                            inline for (0..mr) |ii| dst[ii] = ops.mul(alpha, src[ii]);
                        }
                    } else {
                        while (k < kc) : (k += 1) {
                            const dst = ap + base + k * mr;
                            const src = a + (pc + k) * lda + ic + ir;
                            var ii: usize = 0;
                            while (ii < rows) : (ii += 1) dst[ii] = ops.mul(alpha, src[ii]);
                        }
                    }
                    while (k < kcp) : (k += 1) {
                        const dst = ap + base + k * mr;
                        var ii: usize = 0;
                        while (ii < rows) : (ii += 1) dst[ii] = ops.zero();
                    }
                } else {
                    var k: usize = 0;
                    while (k < kc) : (k += 1) {
                        const dst = ap + base + k * mr;
                        const src = a + (pc + k) * lda + ic + ir;
                        var i: usize = 0;
                        while (i < rows) : (i += 1) {
                            var v = src[i];
                            if (cj) v = ops.conj(v);
                            if (!alpha_one) v = ops.mul(alpha, v);
                            dst[i] = v;
                        }
                    }
                    while (k < kcp) : (k += 1) {
                        const dst = ap + base + k * mr;
                        var i: usize = 0;
                        while (i < rows) : (i += 1) dst[i] = ops.zero();
                    }
                }
            }
        }

        inline fn symElem(
            comptime upper: bool,
            comptime herm: bool,
            a: [*]const Real,
            lda: usize,
            i: usize,
            j: usize,
        ) Real {
            if (i == j) {
                const v = a[i * lda + i];
                return if (herm) ops.realPart(v) else v;
            }
            const in_sel = if (upper) i < j else i > j;
            if (in_sel) return a[i * lda + j];
            const v = a[j * lda + i];
            return if (herm) ops.conj(v) else v;
        }

        fn packASym(
            comptime upper: bool,
            comptime herm: bool,
            cj: bool,
            a: [*]const Real,
            lda: usize,
            ic: usize,
            mc: usize,
            pc: usize,
            kc: usize,
            alpha: Real,
            ap: [*]Real,
            kcp: usize,
        ) void {
            const alpha_one = ops.isOne(alpha);
            var ir: usize = 0;
            while (ir < mc) : (ir += mr) {
                const rows: usize = @min(mr, mc - ir);
                const base = (ir / mr) * mr * kcp;
                var k: usize = 0;
                while (k < kc) : (k += 1) {
                    const dst = ap + base + k * mr;
                    var i: usize = 0;
                    while (i < rows) : (i += 1) {
                        var v = symElem(upper, herm, a, lda, ic + ir + i, pc + k);
                        if (cj) v = ops.conj(v);
                        if (!alpha_one) v = ops.mul(alpha, v);
                        dst[i] = v;
                    }
                }
                while (k < kcp) : (k += 1) {
                    const dst = ap + base + k * mr;
                    var i: usize = 0;
                    while (i < rows) : (i += 1) dst[i] = ops.zero();
                }
            }
        }

        fn packBGen(
            comptime tr: bool,
            comptime cj: bool,
            b: [*]const Real,
            ldb: usize,
            pc: usize,
            kc: usize,
            jc: usize,
            nj: usize,
            bp: [*]Real,
            kcp: usize,
        ) void {
            var jr: usize = 0;
            while (jr < nj) : (jr += nr) {
                const base = (jr / nr) * kcp * nr;
                if (comptime use_simd) {
                    if (!tr and !cj and jr + nr <= nj) {
                        var k: usize = 0;
                        while (k < kc) : (k += 1) {
                            const src = b + (pc + k) * ldb + jc + jr;
                            const dst = bp + base + k * nr;
                            inline for (0..nrv) |q| Simd.vstore(dst + q * vw, Simd.vload(src + q * vw));
                        }
                    } else if (!tr) {
                        var k: usize = 0;
                        while (k < kc) : (k += 1) {
                            const src = b + (pc + k) * ldb + jc + jr;
                            const dst = bp + base + k * nr;
                            var c: usize = 0;
                            while (c < nr) : (c += 1) {
                                if (jr + c < nj) {
                                    var v = src[c];
                                    if (cj) v = ops.conj(v);
                                    dst[c] = v;
                                } else {
                                    dst[c] = ops.zero();
                                }
                            }
                        }
                    } else if (!cj and jr + nr <= nj) {
                        const step = vw;
                        var c0: usize = 0;
                        while (c0 + step <= nr) : (c0 += step) {
                            var kk: usize = 0;
                            while (kk + step <= kc) : (kk += step) {
                                const src = b + (jc + jr + c0) * ldb + pc + kk;
                                const dst = bp + base + kk * nr + c0;
                                if (comptime vw == 4) {
                                    transposeSq(Real, vw, @ptrCast(src), ldb, @ptrCast(dst), nr);
                                } else {
                                    transposeSq(Real, vw, @ptrCast(src), ldb, @ptrCast(dst), nr);
                                }
                            }
                            var c: usize = 0;
                            while (c < step) : (c += 1) {
                                var k: usize = kk;
                                while (k < kc) : (k += 1) {
                                    bp[base + k * nr + c0 + c] = b[(jc + jr + c0 + c) * ldb + pc + k];
                                }
                            }
                        }
                    } else {
                        var k: usize = 0;
                        while (k < kc) : (k += 1) {
                            const dst = bp + base + k * nr;
                            var c: usize = 0;
                            while (c < nr) : (c += 1) {
                                if (jr + c < nj) {
                                    var v = b[(jc + jr + c) * ldb + pc + k];
                                    if (cj) v = ops.conj(v);
                                    dst[c] = v;
                                } else {
                                    dst[c] = ops.zero();
                                }
                            }
                        }
                    }
                } else {
                    if (!tr) {
                        var k: usize = 0;
                        while (k < kc) : (k += 1) {
                            const src = b + (pc + k) * ldb + jc + jr;
                            const dst = bp + base + k * nr;
                            var c: usize = 0;
                            while (c < nr) : (c += 1) {
                                if (jr + c < nj) {
                                    var v = src[c];
                                    if (cj) v = ops.conj(v);
                                    dst[c] = v;
                                } else {
                                    dst[c] = ops.zero();
                                }
                            }
                        }
                    } else {
                        var k: usize = 0;
                        while (k < kc) : (k += 1) {
                            const dst = bp + base + k * nr;
                            var c: usize = 0;
                            while (c < nr) : (c += 1) {
                                if (jr + c < nj) {
                                    var v = b[(jc + jr + c) * ldb + pc + k];
                                    if (cj) v = ops.conj(v);
                                    dst[c] = v;
                                } else {
                                    dst[c] = ops.zero();
                                }
                            }
                        }
                    }
                }
                var k: usize = kc;
                while (k < kcp) : (k += 1) {
                    const dst = bp + base + k * nr;
                    if (comptime use_simd) {
                        inline for (0..nrv) |q| Simd.vstore(dst + q * vw, @splat(@as(Real, 0)));
                    } else {
                        var c: usize = 0;
                        while (c < nr) : (c += 1) dst[c] = ops.zero();
                    }
                }
            }
        }

        fn packBSym(
            comptime upper: bool,
            comptime herm: bool,
            cj: bool,
            a: [*]const Real,
            lda: usize,
            pc: usize,
            kc: usize,
            jc: usize,
            nj: usize,
            bp: [*]Real,
            kcp: usize,
        ) void {
            var jr: usize = 0;
            while (jr < nj) : (jr += nr) {
                const base = (jr / nr) * kcp * nr;
                var k: usize = 0;
                while (k < kc) : (k += 1) {
                    const dst = bp + base + k * nr;
                    var c: usize = 0;
                    while (c < nr) : (c += 1) {
                        if (jr + c < nj) {
                            const v = symElem(upper, herm, a, lda, pc + k, jc + jr + c);
                            dst[c] = if (cj) ops.conj(v) else v;
                        } else {
                            dst[c] = ops.zero();
                        }
                    }
                }
                var k2: usize = kc;
                while (k2 < kcp) : (k2 += 1) {
                    const dst = bp + base + k2 * nr;
                    var c: usize = 0;
                    while (c < nr) : (c += 1) dst[c] = ops.zero();
                }
            }
        }

        inline fn packAForCtx(
            g: *const GemmCtx,
            ap: [*]Real,
            ic: usize,
            mc: usize,
            pc: usize,
            kc: usize,
            kcp: usize,
        ) void {
            if (g.a_sym == .none) {
                switch (g.a_trans) {
                    .no => packAGen(false, false, g.a, g.lda, ic, mc, pc, kc, g.alpha, ap, kcp),
                    .conj_only => packAGen(false, true, g.a, g.lda, ic, mc, pc, kc, g.alpha, ap, kcp),
                    .transpose => packAGen(true, false, g.a, g.lda, ic, mc, pc, kc, g.alpha, ap, kcp),
                    .conjugate => packAGen(true, true, g.a, g.lda, ic, mc, pc, kc, g.alpha, ap, kcp),
                }
            } else {
                const herm = g.a_sym == .hermitian;
                if (g.uplo_upper) {
                    if (herm) {
                        packASym(true, true, g.a_symcj, g.a, g.lda, ic, mc, pc, kc, g.alpha, ap, kcp);
                    } else {
                        packASym(true, false, g.a_symcj, g.a, g.lda, ic, mc, pc, kc, g.alpha, ap, kcp);
                    }
                } else {
                    if (herm) {
                        packASym(false, true, g.a_symcj, g.a, g.lda, ic, mc, pc, kc, g.alpha, ap, kcp);
                    } else {
                        packASym(false, false, g.a_symcj, g.a, g.lda, ic, mc, pc, kc, g.alpha, ap, kcp);
                    }
                }
            }
        }

        inline fn packBForCtx(
            g: *const GemmCtx,
            bp: [*]Real,
            pc: usize,
            kc: usize,
            jc: usize,
            nj: usize,
            kcp: usize,
        ) void {
            if (g.b_sym == .none) {
                switch (g.b_trans) {
                    .no => packBGen(false, false, g.b, g.ldb, pc, kc, jc, nj, bp, kcp),
                    .conj_only => packBGen(false, true, g.b, g.ldb, pc, kc, jc, nj, bp, kcp),
                    .transpose => packBGen(true, false, g.b, g.ldb, pc, kc, jc, nj, bp, kcp),
                    .conjugate => packBGen(true, true, g.b, g.ldb, pc, kc, jc, nj, bp, kcp),
                }
            } else {
                const herm = g.b_sym == .hermitian;
                if (g.uplo_upper) {
                    if (herm) {
                        packBSym(true, true, g.b_symcj, g.b, g.ldb, pc, kc, jc, nj, bp, kcp);
                    } else {
                        packBSym(true, false, g.b_symcj, g.b, g.ldb, pc, kc, jc, nj, bp, kcp);
                    }
                } else {
                    if (herm) {
                        packBSym(false, true, g.b_symcj, g.b, g.ldb, pc, kc, jc, nj, bp, kcp);
                    } else {
                        packBSym(false, false, g.b_symcj, g.b, g.ldb, pc, kc, jc, nj, bp, kcp);
                    }
                }
            }
        }

        // ------------------------------------------------------------------
        // Workspace
        // ------------------------------------------------------------------

        /// Packing buffers and the worker pool for one call at a time. Create with
        /// `init(allocator, io, max_threads)` or `initDefault(allocator, io)`; release
        /// with `deinit`.
        pub const Workspace = struct {
            allocator: std.mem.Allocator,
            a: []Real,
            b: []Real,
            max_threads: usize,
            pool: *pool.Pool,

            /// Scalar type served by this workspace.
            pub const Scalar: type = Real;

            /// `io` drives the worker pool's synchronization. The pool's workers
            /// are plain OS threads, so `io` must be safe to call from any OS
            /// thread — a `std.Io.Threaded`-style implementation such as
            /// `std.process.Init.io` or `std.testing.io` (not a fiber/evented
            /// backend). Worker threads are spawned lazily on the first
            /// multi-threaded call and joined by `deinit`. A workspace serves
            /// one kernel call at a time; concurrent use is not detected in
            /// general (only overlapping multi-threaded pool runs assert).
            pub fn init(allocator: std.mem.Allocator, io: std.Io, max_threads: usize) Error!Workspace {
                const mt = @max(max_threads, 1);
                const panels = @min(mt, pool.max_workers);
                const a_len = std.math.mul(usize, panels, MC * KCP) catch return error.OutOfMemory;
                const b_extra = std.math.mul(usize, panels, 2 * NR) catch return error.OutOfMemory;
                const b_cols0 = std.math.add(usize, NC, b_extra) catch return error.OutOfMemory;
                const segcols = alignUp(NB_TRSM, NR);
                const tri_cols = std.math.mul(usize, panels, segcols) catch return error.OutOfMemory;
                const b_cols = @max(b_cols0, tri_cols);
                var b_len = std.math.mul(usize, KCP, b_cols) catch return error.OutOfMemory;
                if (comptime use_simd) {
                    const bpack_extra = std.math.mul(usize, panels, NR) catch return error.OutOfMemory;
                    const bpack_cols = std.math.add(usize, NC_BPACK, bpack_extra) catch return error.OutOfMemory;
                    const bpack_len = std.math.mul(usize, KCB, bpack_cols) catch return error.OutOfMemory;
                    b_len = @max(b_len, bpack_len);
                }
                const a = try allocator.alloc(Real, a_len);
                errdefer allocator.free(a);
                const b = try allocator.alloc(Real, b_len);
                errdefer allocator.free(b);
                const p = try allocator.create(pool.Pool);
                p.* = pool.Pool.init(io);
                return .{
                    .allocator = allocator,
                    .a = a,
                    .b = b,
                    .max_threads = mt,
                    .pool = p,
                };
            }

            /// Create a workspace sized to `std.Thread.getCpuCount()`, capped at
            /// `jabr.max_workers`.
            pub fn initDefault(allocator: std.mem.Allocator, io: std.Io) Error!Workspace {
                const cpus = std.Thread.getCpuCount() catch 1;
                const mt = @min(@max(cpus, 1), pool.max_workers);
                return init(allocator, io, mt);
            }

            /// Worker threads available to kernel calls (caller included), after
            /// spawning up to `want` of them. Can be lower than requested if the
            /// OS refuses to create threads; kernels then run on fewer workers.
            pub fn ensureWorkers(self: *Workspace, want: usize) usize {
                return self.pool.ensure(@min(want, self.max_threads));
            }

            /// Whether `nslots` concurrent `slotView`s can run serial kernel
            /// calls whose operands are at most `width` columns wide (in the
            /// row-major core's orientation: the packed-B side).
            pub fn slotFits(self: *const Workspace, nslots: usize, width: usize) bool {
                if (nslots == 0 or nslots > self.max_threads) return false;
                if ((self.a.len / nslots) / 64 * 64 < MC * KCP) return false;
                const kdeep = @max(KCP, if (use_simd) KCB else KCP);
                return (self.b.len / nslots) / 64 * 64 >= kdeep * alignUp(@max(width, 1), NR);
            }

            /// Serial view of worker slot `slot` of `nslots`: the same pool
            /// and allocator over a disjoint share of the packing buffers,
            /// so several serial kernel calls (threads = 1) run concurrently,
            /// one per slot, e.g. the tile tasks of a task-parallel
            /// factorization. Callers check `slotFits` for the operand
            /// widths first. The view must not be deinitialized or used with
            /// more than one thread.
            pub fn slotView(self: *Workspace, slot: usize, nslots: usize) Workspace {
                std.debug.assert(slot < nslots and nslots <= self.max_threads);
                // Slot starts stay cache-line aligned.
                const alen = (self.a.len / nslots) / 64 * 64;
                const blen = (self.b.len / nslots) / 64 * 64;
                return .{
                    .allocator = self.allocator,
                    .a = self.a[slot * alen ..][0..alen],
                    .b = self.b[slot * blen ..][0..blen],
                    .max_threads = 1,
                    .pool = self.pool,
                };
            }

            // ----------------------------------------------------------
            // LinearAlgebra-style methods (the workspace as the context)
            // ----------------------------------------------------------

            /// `C = alpha * A * B + beta * C` (see `mul`).
            pub fn mul(self: *Workspace, c: anytype, a: anytype, b: anytype, opts: sugar.MulOptions) Error!void {
                return sugar.mul(self, c, a, b, opts);
            }
            /// `B = A * B` in place (see `lmul`).
            pub fn lmul(self: *Workspace, a: anytype, b: anytype, opts: sugar.InPlaceOptions) Error!void {
                return sugar.lmul(self, a, b, opts);
            }
            /// `B = B * A` in place (see `rmul`).
            pub fn rmul(self: *Workspace, b: anytype, a: anytype, opts: sugar.InPlaceOptions) Error!void {
                return sugar.rmul(self, b, a, opts);
            }
            /// `B = A \ (alpha * B)` in place for triangular `A` (see `ldiv`).
            pub fn ldiv(self: *Workspace, a: anytype, b: anytype, opts: sugar.SolveOptions) Error!void {
                return sugar.ldiv(self, a, b, opts);
            }
            /// `B = (alpha * B) / A` in place for triangular `A` (see `rdiv`).
            pub fn rdiv(self: *Workspace, b: anytype, a: anytype, opts: sugar.SolveOptions) Error!void {
                return sugar.rdiv(self, b, a, opts);
            }
            /// `C = alpha * op(A) * op(B) + beta * C` (see `gemm`).
            pub fn gemm(self: *Workspace, c: anytype, a: anytype, b: anytype, opts: sugar.GemmOptions) Error!void {
                return sugar.gemm(self, c, a, b, opts);
            }
            /// Rank-k update (see `syrk`).
            pub fn syrk(self: *Workspace, c: anytype, a: anytype, opts: sugar.SyrkOptions) Error!void {
                return sugar.syrk(self, c, a, opts);
            }
            /// Rank-2k update (see `syr2k`).
            pub fn syr2k(self: *Workspace, c: anytype, a: anytype, b: anytype, opts: sugar.SyrkOptions) Error!void {
                return sugar.syr2k(self, c, a, b, opts);
            }
            /// Hermitian rank-k update (see `herk`).
            pub fn herk(self: *Workspace, c: anytype, a: anytype, opts: sugar.HerkOptions) Error!void {
                return sugar.herk(self, c, a, opts);
            }
            /// Hermitian rank-2k update (see `her2k`).
            pub fn her2k(self: *Workspace, c: anytype, a: anytype, b: anytype, opts: sugar.Her2kOptions) Error!void {
                return sugar.her2k(self, c, a, b, opts);
            }
            /// Symmetric multiply (see `symm`).
            pub fn symm(self: *Workspace, c: anytype, a: anytype, b: anytype, opts: sugar.SymmOptions) Error!void {
                return sugar.symm(self, c, a, b, opts);
            }
            /// Hermitian multiply (see `hemm`).
            pub fn hemm(self: *Workspace, c: anytype, a: anytype, b: anytype, opts: sugar.SymmOptions) Error!void {
                return sugar.hemm(self, c, a, b, opts);
            }
            /// Solve `op(T) * X = alpha * X` (see `trsm`).
            pub fn trsm(self: *Workspace, t: anytype, x: anytype, opts: sugar.TrsmOptions) Error!void {
                return sugar.trsm(self, t, x, opts);
            }
            /// `X = alpha * op(T) * X` (see `trmm`).
            pub fn trmm(self: *Workspace, t: anytype, x: anytype, opts: sugar.TrmmOptions) Error!void {
                return sugar.trmm(self, t, x, opts);
            }
            /// Triangle of `C = alpha * op(A) * op(B) + beta * C` (see `gemmt`).
            pub fn gemmt(self: *Workspace, c: anytype, a: anytype, b: anytype, opts: vsugar.GemmtOptions) Error!void {
                return vsugar.gemmt(self, c, a, b, opts);
            }
            /// `y = alpha * A * x + beta * y` (see `mulVec`).
            pub fn mulVec(self: *Workspace, y: anytype, a: anytype, x: anytype, opts: vsugar.MulVecOptions) Error!void {
                _ = self;
                return vsugar.mulVec(y, a, x, opts);
            }
            /// Rank update of a packed matrix (see `rankUpdate`).
            pub fn rankUpdate(self: *Workspace, p: anytype, x: anytype, opts: vsugar.RankUpdateOptions) Error!void {
                _ = self;
                return vsugar.rankUpdate(p, x, opts);
            }
            /// Rank-2 update of a packed matrix (see `rankUpdate2`).
            pub fn rankUpdate2(self: *Workspace, p: anytype, x: anytype, y: anytype, opts: vsugar.RankUpdateOptions) Error!void {
                _ = self;
                return vsugar.rankUpdate2(p, x, y, opts);
            }

            /// Dense Cholesky factorization (see `jabr.cholesky`).
            pub fn cholesky(self: *Workspace, allocator: std.mem.Allocator, a: anytype, opts: factors.CholeskyOptions) Error!factors.CholeskyFactor(Real) {
                return factors.cholesky(Real, self, allocator, a, opts);
            }
            /// Dense LDL^T factorization (see `jabr.ldlt`).
            pub fn ldlt(self: *Workspace, allocator: std.mem.Allocator, a: anytype, opts: factors.LdltOptions) Error!factors.LdltFactor(Real) {
                return factors.ldlt(Real, self, allocator, a, opts);
            }
            /// Alias for pivoted `ldlt`.
            pub fn bunchkaufman(self: *Workspace, allocator: std.mem.Allocator, a: anytype, opts: factors.LdltOptions) Error!factors.LdltFactor(Real) {
                return factors.bunchkaufman(Real, self, allocator, a, opts);
            }
            /// Dense LU factorization (see `jabr.lu`).
            pub fn lu(self: *Workspace, allocator: std.mem.Allocator, a: anytype, opts: factors.LuOptions) Error!factors.LuFactor(Real) {
                return factors.lu(Real, self, allocator, a, opts);
            }
            /// Dense QR factorization (see `jabr.qr`).
            pub fn qr(self: *Workspace, allocator: std.mem.Allocator, a: anytype, opts: factors.QrOptions) Error!factors.QrFactor(Real) {
                return factors.qr(Real, self, allocator, a, opts);
            }
            /// Dense LQ factorization (see `jabr.lq`).
            pub fn lq(self: *Workspace, allocator: std.mem.Allocator, a: anytype, opts: factors.LqOptions) Error!factors.LqFactor(Real) {
                return factors.lq(Real, self, allocator, a, opts);
            }

            /// Free the buffers and join the worker threads.
            pub fn deinit(self: *Workspace) void {
                self.pool.deinit();
                self.allocator.destroy(self.pool);
                self.allocator.free(self.a);
                self.allocator.free(self.b);
                self.* = undefined;
            }
        };

        /// Like Julia's `_resolve_threads`, zero threads or more threads than
        /// the workspace was sized for is an error. The accepted count is then
        /// capped at `pool.max_workers` (16) — Julia instead caps at
        /// `Threads.nthreads()`.
        inline fn resolveThreads(ws: *const Workspace, threads: usize) Error!usize {
            if (threads < 1 or threads > ws.max_threads) return error.InvalidThreadCount;
            return @min(threads, pool.max_workers);
        }

        // ------------------------------------------------------------------
        // Scaling
        // ------------------------------------------------------------------

        fn scaleFull(c: [*]Real, ldc: usize, m: usize, n: usize, beta: Real) void {
            if (ops.isOne(beta)) return;
            const is_zero = ops.isZero(beta);
            var i: usize = 0;
            while (i < m) : (i += 1) {
                const row = c + i * ldc;
                if (comptime use_simd) {
                    if (is_zero) {
                        @memset(row[0..n], 0);
                    } else {
                        const bv: V = @splat(beta);
                        var j: usize = 0;
                        while (j + vw <= n) : (j += vw) {
                            Simd.vstore(row + j, Simd.vload(row + j) * bv);
                        }
                        while (j < n) : (j += 1) row[j] *= beta;
                    }
                } else {
                    var j: usize = 0;
                    if (is_zero) {
                        const z = ops.zero();
                        while (j < n) : (j += 1) row[j] = z;
                    } else {
                        while (j < n) : (j += 1) row[j] = ops.mul(beta, row[j]);
                    }
                }
            }
        }

        fn scaleTri(c: [*]Real, ldc: usize, n: usize, beta: Real, upper: bool) void {
            if (ops.isOne(beta)) return;
            const is_zero = ops.isZero(beta);
            var i: usize = 0;
            while (i < n) : (i += 1) {
                const row = c + i * ldc;
                const j0: usize = if (upper) i else 0;
                const j1: usize = if (upper) n else i + 1;
                if (comptime use_simd) {
                    if (is_zero) {
                        @memset(row[j0..j1], 0);
                    } else {
                        const bv: V = @splat(beta);
                        var j = j0;
                        while (j + vw <= j1) : (j += vw) {
                            Simd.vstore(row + j, Simd.vload(row + j) * bv);
                        }
                        while (j < j1) : (j += 1) row[j] *= beta;
                    }
                } else {
                    var j = j0;
                    if (is_zero) {
                        const z = ops.zero();
                        while (j < j1) : (j += 1) row[j] = z;
                    } else {
                        while (j < j1) : (j += 1) row[j] = ops.mul(beta, row[j]);
                    }
                }
            }
        }

        fn projectHermitianDiag(c: [*]Real, ldc: usize, n: usize) void {
            var i: usize = 0;
            while (i < n) : (i += 1) {
                c[i * ldc + i] = ops.realPart(c[i * ldc + i]);
            }
        }

        // ------------------------------------------------------------------
        // Packed GEMM core / threading
        // ------------------------------------------------------------------

        const GemmCtx = struct {
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            a_trans: Op,
            a_sym: SymKind,
            a_symcj: bool = false,
            b: [*]const Real,
            ldb: usize,
            b_trans: Op,
            b_sym: SymKind,
            b_symcj: bool = false,
            uplo_upper: bool,
            m: usize,
            n: usize,
            k: usize,
            alpha: Real,
            mode: StoreMode,
            ap_base: [*]Real,
            bp_base: [*]Real,
            /// Real triangular stores only: scale each C tile's triangle by
            /// `beta` just before its first k-block update (`scaleTile`)
            /// instead of a separate `scaleTri` pass over all of C.
            fuse_beta: bool = false,
            beta: Real = undefined,
        };

        /// The part of the rows x cols C tile at (gi, gj) inside the stored
        /// triangle of a `.lower`/`.upper` store, times `g.beta` (zero
        /// without reading C when beta is 0): per element exactly what
        /// `scaleTri` computes, done while the tile is about to be updated.
        fn scaleTile(g: *const GemmCtx, cptr: [*]Real, gi: usize, gj: usize, rows: usize, cols: usize) void {
            const beta = g.beta;
            const is_zero = ops.isZero(beta);
            var r: usize = 0;
            while (r < rows) : (r += 1) {
                const i = gi + r;
                const row = cptr + r * g.ldc;
                const lo: usize = if (g.mode == .upper) @max(gj, i) - gj else 0;
                const hi: usize = if (g.mode == .lower) @min(gj + cols, i + 1) -| gj else cols;
                if (lo >= hi) continue;
                if (comptime use_simd) {
                    if (is_zero) {
                        @memset(row[lo..hi], 0);
                    } else {
                        const bv: V = @splat(beta);
                        var j = lo;
                        while (j + vw <= hi) : (j += vw) {
                            Simd.vstore(row + j, Simd.vload(row + j) * bv);
                        }
                        while (j < hi) : (j += 1) row[j] *= beta;
                    }
                } else {
                    var j = lo;
                    if (is_zero) {
                        const z = ops.zero();
                        while (j < hi) : (j += 1) row[j] = z;
                    } else {
                        while (j < hi) : (j += 1) row[j] = ops.mul(beta, row[j]);
                    }
                }
            }
        }

        const CplxImpl = if (is_cplx) struct {
            const R = BaseReal;
            const CV = @Vector(vw, R);
            const cmr = mr;
            const cnr = nr;
            const cnrv = cnr / vw;
            const chunk_c = vw / 2;

            comptime {
                if (cnr % vw != 0) @compileError("complex NR not multiple of vector width");
                if (chunk_c < 1) @compileError("complex vector width too small");
            }

            inline fn vload(p: [*]const R) CV {
                return @as(*align(1) const CV, @ptrCast(p)).*;
            }
            inline fn vstore(p: [*]R, v: CV) void {
                @as(*align(1) CV, @ptrCast(p)).* = v;
            }
            // Shuffle masks for any vector width (index ~j selects lane j of
            // the second operand). For vw = 4 / 8 these are the usual
            // AVX2 unpack/permute patterns.
            const Mask = @Vector(vw, i32);
            const split_re_mask: Mask = blk: {
                var m: [vw]i32 = undefined;
                for (0..vw) |i| m[i] = if (i < vw / 2) @intCast(2 * i) else ~@as(i32, @intCast(2 * (i - vw / 2)));
                break :blk m;
            };
            const split_im_mask: Mask = blk: {
                var m: [vw]i32 = undefined;
                for (0..vw) |i| m[i] = if (i < vw / 2) @intCast(2 * i + 1) else ~@as(i32, @intCast(2 * (i - vw / 2) + 1));
                break :blk m;
            };
            /// Even lanes of v0 then even lanes of v1 (real parts of the
            /// interleaved complex numbers in v0, v1).
            inline fn splitRe(v0: CV, v1: CV) CV {
                return @shuffle(R, v0, v1, split_re_mask);
            }
            /// Odd lanes of v0 then odd lanes of v1 (imaginary parts).
            inline fn splitIm(v0: CV, v1: CV) CV {
                return @shuffle(R, v0, v1, split_im_mask);
            }

            inline fn transposeCV(x: [vw]CV) [vw]CV {
                var o: [vw]CV = undefined;
                if (comptime vw == 4) {
                    const t0 = @shuffle(R, x[0], x[1], @Vector(4, i32){ 0, -1, 2, -3 });
                    const t1 = @shuffle(R, x[0], x[1], @Vector(4, i32){ 1, -2, 3, -4 });
                    const t2 = @shuffle(R, x[2], x[3], @Vector(4, i32){ 0, -1, 2, -3 });
                    const t3 = @shuffle(R, x[2], x[3], @Vector(4, i32){ 1, -2, 3, -4 });
                    o[0] = @shuffle(R, t0, t2, @Vector(4, i32){ 0, 1, -1, -2 });
                    o[1] = @shuffle(R, t1, t3, @Vector(4, i32){ 0, 1, -1, -2 });
                    o[2] = @shuffle(R, t0, t2, @Vector(4, i32){ 2, 3, -3, -4 });
                    o[3] = @shuffle(R, t1, t3, @Vector(4, i32){ 2, 3, -3, -4 });
                } else if (comptime vw == 8) {
                    const t0 = @shuffle(R, x[0], x[1], @Vector(8, i32){ 0, -1, 1, -2, 4, -5, 5, -6 });
                    const t1 = @shuffle(R, x[0], x[1], @Vector(8, i32){ 2, -3, 3, -4, 6, -7, 7, -8 });
                    const t2 = @shuffle(R, x[2], x[3], @Vector(8, i32){ 0, -1, 1, -2, 4, -5, 5, -6 });
                    const t3 = @shuffle(R, x[2], x[3], @Vector(8, i32){ 2, -3, 3, -4, 6, -7, 7, -8 });
                    const t4 = @shuffle(R, x[4], x[5], @Vector(8, i32){ 0, -1, 1, -2, 4, -5, 5, -6 });
                    const t5 = @shuffle(R, x[4], x[5], @Vector(8, i32){ 2, -3, 3, -4, 6, -7, 7, -8 });
                    const t6 = @shuffle(R, x[6], x[7], @Vector(8, i32){ 0, -1, 1, -2, 4, -5, 5, -6 });
                    const t7 = @shuffle(R, x[6], x[7], @Vector(8, i32){ 2, -3, 3, -4, 6, -7, 7, -8 });
                    const s0 = @shuffle(R, t0, t2, @Vector(8, i32){ 0, 1, -1, -2, 4, 5, -5, -6 });
                    const s1 = @shuffle(R, t0, t2, @Vector(8, i32){ 2, 3, -3, -4, 6, 7, -7, -8 });
                    const s2 = @shuffle(R, t1, t3, @Vector(8, i32){ 0, 1, -1, -2, 4, 5, -5, -6 });
                    const s3 = @shuffle(R, t1, t3, @Vector(8, i32){ 2, 3, -3, -4, 6, 7, -7, -8 });
                    const s4 = @shuffle(R, t4, t6, @Vector(8, i32){ 0, 1, -1, -2, 4, 5, -5, -6 });
                    const s5 = @shuffle(R, t4, t6, @Vector(8, i32){ 2, 3, -3, -4, 6, 7, -7, -8 });
                    const s6 = @shuffle(R, t5, t7, @Vector(8, i32){ 0, 1, -1, -2, 4, 5, -5, -6 });
                    const s7 = @shuffle(R, t5, t7, @Vector(8, i32){ 2, 3, -3, -4, 6, 7, -7, -8 });
                    o[0] = @shuffle(R, s0, s4, @Vector(8, i32){ 0, 1, 2, 3, -1, -2, -3, -4 });
                    o[1] = @shuffle(R, s1, s5, @Vector(8, i32){ 0, 1, 2, 3, -1, -2, -3, -4 });
                    o[2] = @shuffle(R, s2, s6, @Vector(8, i32){ 0, 1, 2, 3, -1, -2, -3, -4 });
                    o[3] = @shuffle(R, s3, s7, @Vector(8, i32){ 0, 1, 2, 3, -1, -2, -3, -4 });
                    o[4] = @shuffle(R, s0, s4, @Vector(8, i32){ 4, 5, 6, 7, -5, -6, -7, -8 });
                    o[5] = @shuffle(R, s1, s5, @Vector(8, i32){ 4, 5, 6, 7, -5, -6, -7, -8 });
                    o[6] = @shuffle(R, s2, s6, @Vector(8, i32){ 4, 5, 6, 7, -5, -6, -7, -8 });
                    o[7] = @shuffle(R, s3, s7, @Vector(8, i32){ 4, 5, 6, 7, -5, -6, -7, -8 });
                } else {
                    inline for (0..vw) |r| {
                        inline for (0..vw) |c| o[c][r] = x[r][c];
                    }
                }
                return o;
            }

            inline fn symVal(a: [*]const Real, lda: usize, i: usize, j: usize, upper: bool, herm: bool) Real {
                if (i == j) {
                    const v = a[i * lda + i];
                    return if (herm) ops.realPart(v) else v;
                }
                const in_sel = if (upper) i < j else i > j;
                if (in_sel) return a[i * lda + j];
                const v = a[j * lda + i];
                return if (herm) ops.conj(v) else v;
            }

            fn cpackAGen(
                comptime tr: bool,
                comptime cj: bool,
                comptime scaled: bool,
                a: [*]const Real,
                lda: usize,
                ic: usize,
                mc: usize,
                pc: usize,
                kc: usize,
                alpha: Real,
                ap: [*]Real,
                kcp: usize,
            ) void {
                const ar: CV = @splat(alpha.re);
                const ai: CV = @splat(alpha.im);
                if (comptime tr and cmr == 1) {
                    var ir: usize = 0;
                    while (ir + vw <= mc) : (ir += vw) {
                        var k: usize = 0;
                        while (k + vw <= kc) : (k += vw) {
                            var re_cols: [vw]CV = undefined;
                            var im_cols: [vw]CV = undefined;
                            inline for (0..vw) |kk| {
                                const srcrow: [*]const R = @ptrCast(a + (pc + k + kk) * lda + ic + ir);
                                const v0 = vload(srcrow);
                                const v1 = vload(srcrow + vw);
                                var re = splitRe(v0, v1);
                                var im = splitIm(v0, v1);
                                if (comptime cj) im = -im;
                                if (comptime scaled) {
                                    const nre = re * ar - im * ai;
                                    im = re * ai + im * ar;
                                    re = nre;
                                }
                                re_cols[kk] = re;
                                im_cols[kk] = im;
                            }
                            const re_out = transposeCV(re_cols);
                            const im_out = transposeCV(im_cols);
                            inline for (0..vw) |ii| {
                                const base_r: [*]R = @ptrCast(ap + (ir + ii) * kcp);
                                const base_i = base_r + kcp;
                                vstore(base_r + k, re_out[ii]);
                                vstore(base_i + k, im_out[ii]);
                            }
                        }
                        while (k < kc) : (k += 1) {
                            const srcrow: [*]const R = @ptrCast(a + (pc + k) * lda + ic + ir);
                            const v0 = vload(srcrow);
                            const v1 = vload(srcrow + vw);
                            var re = splitRe(v0, v1);
                            var im = splitIm(v0, v1);
                            if (comptime cj) im = -im;
                            if (comptime scaled) {
                                const nre = re * ar - im * ai;
                                im = re * ai + im * ar;
                                re = nre;
                            }
                            const rea: [vw]R = @bitCast(re);
                            const ima: [vw]R = @bitCast(im);
                            inline for (0..vw) |ii| {
                                const base_r: [*]R = @ptrCast(ap + (ir + ii) * kcp);
                                const base_i = base_r + kcp;
                                base_r[k] = rea[ii];
                                base_i[k] = ima[ii];
                            }
                        }
                        var kp: usize = kc;
                        while (kp < kcp) : (kp += 1) {
                            inline for (0..vw) |ii| {
                                const base_r: [*]R = @ptrCast(ap + (ir + ii) * kcp);
                                const base_i = base_r + kcp;
                                base_r[kp] = 0;
                                base_i[kp] = 0;
                            }
                        }
                    }
                    while (ir < mc) : (ir += 1) {
                        const base_r: [*]R = @ptrCast(ap + ir * kcp);
                        const base_i = base_r + kcp;
                        var k: usize = 0;
                        while (k < kc) : (k += 1) {
                            var v = a[(pc + k) * lda + ic + ir];
                            if (comptime cj) v = ops.conj(v);
                            if (comptime scaled) v = ops.mul(alpha, v);
                            base_r[k] = v.re;
                            base_i[k] = v.im;
                        }
                        var kp: usize = kc;
                        while (kp < kcp) : (kp += 1) {
                            base_r[kp] = 0;
                            base_i[kp] = 0;
                        }
                    }
                    return;
                }
                var ir: usize = 0;
                while (ir < mc) : (ir += cmr) {
                    const rows: usize = @min(cmr, mc - ir);
                    const panel_off = (ir / cmr) * cmr * kcp;
                    const base_r: [*]R = @ptrCast(@alignCast(ap + panel_off));
                    const base_i = base_r + cmr * kcp;
                    if (!tr and !cj and rows == cmr) {
                        var k: usize = 0;
                        if (rows == 1) {
                            const srcbase: [*]const R = @ptrCast(a + (ic + ir) * lda + pc);
                            while (k + vw <= kc) : (k += vw) {
                                const v0 = vload(srcbase + k * 2);
                                const v1 = vload(srcbase + k * 2 + vw);
                                var re = splitRe(v0, v1);
                                var im = splitIm(v0, v1);
                                if (comptime scaled) {
                                    const nre = re * ar - im * ai;
                                    im = re * ai + im * ar;
                                    re = nre;
                                }
                                vstore(base_r + k, re);
                                vstore(base_i + k, im);
                            }
                            while (k < kc) : (k += 1) {
                                var s0 = a[(ic + ir) * lda + pc + k];
                                if (comptime cj) s0 = ops.conj(s0);
                                if (comptime scaled) s0 = ops.mul(alpha, s0);
                                base_r[k] = s0.re;
                                base_i[k] = s0.im;
                            }
                        } else {
                            while (k + vw <= kc) : (k += vw) {
                                inline for (0..cmr) |ii| {
                                    const srcrow: [*]const R = @ptrCast(a + (ic + ir + ii) * lda + pc + k);
                                    const v0 = vload(srcrow);
                                    const v1 = vload(srcrow + vw);
                                    var re = splitRe(v0, v1);
                                    var im = splitIm(v0, v1);
                                    if (comptime scaled) {
                                        const nre = re * ar - im * ai;
                                        im = re * ai + im * ar;
                                        re = nre;
                                    }
                                    const rea: [vw]R = @bitCast(re);
                                    const ima: [vw]R = @bitCast(im);
                                    inline for (0..vw) |l| {
                                        base_r[(k + l) * cmr + ii] = rea[l];
                                        base_i[(k + l) * cmr + ii] = ima[l];
                                    }
                                }
                            }
                            while (k < kc) : (k += 1) {
                                inline for (0..cmr) |ii| {
                                    var s0 = a[(ic + ir + ii) * lda + pc + k];
                                    if (comptime cj) s0 = ops.conj(s0);
                                    if (comptime scaled) s0 = ops.mul(alpha, s0);
                                    base_r[k * cmr + ii] = s0.re;
                                    base_i[k * cmr + ii] = s0.im;
                                }
                            }
                        }
                    } else if (tr and rows == cmr and vw == 4 and cmr == 2) {
                        var k: usize = 0;
                        while (k + chunk_c <= kc) : (k += chunk_c) {
                            const src0: [*]const R = @ptrCast(a + (pc + k) * lda + ic + ir);
                            const src1: [*]const R = @ptrCast(a + (pc + k + 1) * lda + ic + ir);
                            const v0 = vload(src0);
                            const v1 = vload(src1);
                            var re = splitRe(v0, v1);
                            var im = splitIm(v0, v1);
                            if (comptime cj) im = -im;
                            if (comptime scaled) {
                                const nre = re * ar - im * ai;
                                im = re * ai + im * ar;
                                re = nre;
                            }
                            vstore(base_r + k * cmr, re);
                            vstore(base_i + k * cmr, im);
                        }
                        while (k < kc) : (k += 1) {
                            inline for (0..cmr) |ii| {
                                var v = a[(pc + k) * lda + ic + ir + ii];
                                if (comptime cj) v = ops.conj(v);
                                if (comptime scaled) v = ops.mul(alpha, v);
                                base_r[k * cmr + ii] = v.re;
                                base_i[k * cmr + ii] = v.im;
                            }
                        }
                    } else if (tr and rows == cmr and cmr == 2) {
                        var k: usize = 0;
                        while (k < kc) : (k += 1) {
                            inline for (0..cmr) |ii| {
                                var v = a[(pc + k) * lda + ic + ir + ii];
                                if (comptime cj) v = ops.conj(v);
                                if (comptime scaled) v = ops.mul(alpha, v);
                                base_r[k * cmr + ii] = v.re;
                                base_i[k * cmr + ii] = v.im;
                            }
                        }
                    } else {
                        var k: usize = 0;
                        while (k < kc) : (k += 1) {
                            var i: usize = 0;
                            while (i < cmr) : (i += 1) {
                                if (i < rows) {
                                    const gi = ic + ir + i;
                                    var v = if (!tr)
                                        a[gi * lda + pc + k]
                                    else
                                        a[(pc + k) * lda + gi];
                                    if (comptime cj) v = ops.conj(v);
                                    if (comptime scaled) v = ops.mul(alpha, v);
                                    base_r[k * cmr + i] = v.re;
                                    base_i[k * cmr + i] = v.im;
                                } else {
                                    base_r[k * cmr + i] = 0;
                                    base_i[k * cmr + i] = 0;
                                }
                            }
                        }
                    }
                    var kp: usize = kc;
                    while (kp < kcp) : (kp += 1) {
                        var i: usize = 0;
                        while (i < cmr) : (i += 1) {
                            base_r[kp * cmr + i] = 0;
                            base_i[kp * cmr + i] = 0;
                        }
                    }
                }
            }

            fn cpackASym(
                comptime upper: bool,
                comptime herm: bool,
                comptime cj: bool,
                comptime scaled: bool,
                a: [*]const Real,
                lda: usize,
                ic: usize,
                mc: usize,
                pc: usize,
                kc: usize,
                alpha: Real,
                ap: [*]Real,
                kcp: usize,
            ) void {
                var ir: usize = 0;
                if (cmr == 1) {
                    while (ir + vw <= mc) : (ir += vw) {
                        inline for (0..vw) |ii| {
                            const gi = ic + ir + ii;
                            const base_r: [*]R = @ptrCast(@alignCast(ap + (ir + ii) * kcp));
                            const base_i = base_r + kcp;
                            if (!upper) {
                                const ks1: usize = if (gi >= pc) @min(kc, gi - pc + 1) else 0;
                                var k: usize = 0;
                                const srcrow: [*]const R = @ptrCast(a + gi * lda + pc);
                                while (k + vw <= ks1) : (k += vw) {
                                    const v0 = vload(srcrow + 2 * k);
                                    const v1 = vload(srcrow + 2 * k + vw);
                                    vstore(base_r + k, splitRe(v0, v1));
                                    vstore(base_i + k, splitIm(v0, v1));
                                }
                                while (k < ks1) : (k += 1) {
                                    const v = a[gi * lda + pc + k];
                                    base_r[k] = v.re;
                                    base_i[k] = v.im;
                                }
                            } else {
                                const ks0: usize = if (gi > pc) @min(kc, gi - pc) else 0;
                                const srcrow: [*]const R = @ptrCast(a + gi * lda + pc + ks0);
                                var k: usize = ks0;
                                var off: usize = 0;
                                while (k + vw <= kc) : (k += vw) {
                                    const v0 = vload(srcrow + 2 * off);
                                    const v1 = vload(srcrow + 2 * off + vw);
                                    vstore(base_r + k, splitRe(v0, v1));
                                    vstore(base_i + k, splitIm(v0, v1));
                                    off += vw;
                                }
                                while (k < kc) : (k += 1) {
                                    const v = a[gi * lda + pc + k];
                                    base_r[k] = v.re;
                                    base_i[k] = v.im;
                                }
                            }
                        }
                        if (!upper) {
                            const gi0 = ic + ir;
                            const kstart: usize = if (gi0 >= pc) @min(kc, gi0 - pc + 1) else 0;
                            var k: usize = kstart;
                            while (k < kc) : (k += 1) {
                                const srcrow: [*]const R = @ptrCast(a + (pc + k) * lda + ic + ir);
                                const v0 = vload(srcrow);
                                const v1 = vload(srcrow + vw);
                                const re = splitRe(v0, v1);
                                var im = splitIm(v0, v1);
                                if (herm) im = -im;
                                const rea: [vw]R = @bitCast(re);
                                const ima: [vw]R = @bitCast(im);
                                inline for (0..vw) |ii| {
                                    const gi = ic + ir + ii;
                                    const kr0: usize = if (gi >= pc) @min(kc, gi - pc + 1) else 0;
                                    if (k >= kr0) {
                                        const base_r: [*]R = @ptrCast(@alignCast(ap + (ir + ii) * kcp));
                                        const base_i = base_r + kcp;
                                        base_r[k] = rea[ii];
                                        base_i[k] = ima[ii];
                                    }
                                }
                            }
                        } else {
                            const gil = ic + ir + vw - 1;
                            const kend: usize = if (gil > pc) @min(kc, gil - pc) else 0;
                            var k: usize = 0;
                            while (k < kend) : (k += 1) {
                                const srcrow: [*]const R = @ptrCast(a + (pc + k) * lda + ic + ir);
                                const v0 = vload(srcrow);
                                const v1 = vload(srcrow + vw);
                                const re = splitRe(v0, v1);
                                var im = splitIm(v0, v1);
                                if (herm) im = -im;
                                const rea: [vw]R = @bitCast(re);
                                const ima: [vw]R = @bitCast(im);
                                inline for (0..vw) |ii| {
                                    const gi = ic + ir + ii;
                                    const kr1: usize = if (gi > pc) @min(kc, gi - pc) else 0;
                                    if (k < kr1) {
                                        const base_r: [*]R = @ptrCast(@alignCast(ap + (ir + ii) * kcp));
                                        const base_i = base_r + kcp;
                                        base_r[k] = rea[ii];
                                        base_i[k] = ima[ii];
                                    }
                                }
                            }
                        }
                        if (herm) {
                            inline for (0..vw) |ii| {
                                const gi = ic + ir + ii;
                                if (gi >= pc and gi < pc + kc) {
                                    const base_r: [*]R = @ptrCast(@alignCast(ap + (ir + ii) * kcp));
                                    const base_i = base_r + kcp;
                                    base_i[gi - pc] = 0;
                                }
                            }
                        }
                        if (comptime cj) {
                            inline for (0..vw) |ii| {
                                const base_i: [*]R = @as([*]R, @ptrCast(@alignCast(ap + (ir + ii) * kcp))) + kcp;
                                for (0..kc) |k| base_i[k] = -base_i[k];
                            }
                        }
                        if (comptime scaled) {
                            const ar: CV = @splat(alpha.re);
                            const ai: CV = @splat(alpha.im);
                            inline for (0..vw) |ii| {
                                const base_r: [*]R = @ptrCast(@alignCast(ap + (ir + ii) * kcp));
                                const base_i = base_r + kcp;
                                var k: usize = 0;
                                while (k + vw <= kc) : (k += vw) {
                                    const re = vload(base_r + k);
                                    const im = vload(base_i + k);
                                    const nre = re * ar - im * ai;
                                    const nim = re * ai + im * ar;
                                    vstore(base_r + k, nre);
                                    vstore(base_i + k, nim);
                                }
                                while (k < kc) : (k += 1) {
                                    const re = base_r[k];
                                    const im = base_i[k];
                                    base_r[k] = re * alpha.re - im * alpha.im;
                                    base_i[k] = re * alpha.im + im * alpha.re;
                                }
                            }
                        }
                        inline for (0..vw) |ii| {
                            const base_r: [*]R = @ptrCast(@alignCast(ap + (ir + ii) * kcp));
                            const base_i = base_r + kcp;
                            var kp: usize = kc;
                            while (kp < kcp) : (kp += 1) {
                                base_r[kp] = 0;
                                base_i[kp] = 0;
                            }
                        }
                    }
                }
                while (ir < mc) : (ir += cmr) {
                    const rows: usize = @min(cmr, mc - ir);
                    const panel_off = (ir / cmr) * cmr * kcp;
                    const base_r: [*]R = @ptrCast(@alignCast(ap + panel_off));
                    const base_i = base_r + cmr * kcp;
                    var k: usize = 0;
                    while (k < kc) : (k += 1) {
                        var i: usize = 0;
                        while (i < cmr) : (i += 1) {
                            if (i < rows) {
                                var v = symVal(a, lda, ic + ir + i, pc + k, upper, herm);
                                if (comptime cj) v = ops.conj(v);
                                if (comptime scaled) v = ops.mul(alpha, v);
                                base_r[k * cmr + i] = v.re;
                                base_i[k * cmr + i] = v.im;
                            } else {
                                base_r[k * cmr + i] = 0;
                                base_i[k * cmr + i] = 0;
                            }
                        }
                    }
                    var kp: usize = kc;
                    while (kp < kcp) : (kp += 1) {
                        var i: usize = 0;
                        while (i < cmr) : (i += 1) {
                            base_r[kp * cmr + i] = 0;
                            base_i[kp * cmr + i] = 0;
                        }
                    }
                }
            }

            fn packAGenDispatch(
                comptime tr: bool,
                comptime cj: bool,
                a: [*]const Real,
                lda: usize,
                ic: usize,
                mc: usize,
                pc: usize,
                kc: usize,
                alpha: Real,
                ap: [*]Real,
                kcp: usize,
            ) void {
                if (ops.isOne(alpha)) {
                    cpackAGen(tr, cj, false, a, lda, ic, mc, pc, kc, alpha, ap, kcp);
                } else {
                    cpackAGen(tr, cj, true, a, lda, ic, mc, pc, kc, alpha, ap, kcp);
                }
            }

            fn packA(g: *const GemmCtx, apc: [*]Real, ic: usize, mc: usize, pc: usize, kc: usize, kcp: usize) void {
                if (g.a_sym == .none) {
                    switch (g.a_trans) {
                        .no => packAGenDispatch(false, false, g.a, g.lda, ic, mc, pc, kc, g.alpha, apc, kcp),
                        .conj_only => packAGenDispatch(false, true, g.a, g.lda, ic, mc, pc, kc, g.alpha, apc, kcp),
                        .transpose => packAGenDispatch(true, false, g.a, g.lda, ic, mc, pc, kc, g.alpha, apc, kcp),
                        .conjugate => packAGenDispatch(true, true, g.a, g.lda, ic, mc, pc, kc, g.alpha, apc, kcp),
                    }
                } else {
                    const herm = g.a_sym == .hermitian;
                    const scaled = !ops.isOne(g.alpha);
                    switch (g.uplo_upper) {
                        inline else => |up| switch (herm) {
                            inline else => |hm| switch (g.a_symcj) {
                                inline else => |cj| switch (scaled) {
                                    inline else => |sc| cpackASym(up, hm, cj, sc, g.a, g.lda, ic, mc, pc, kc, g.alpha, apc, kcp),
                                },
                            },
                        },
                    }
                }
            }

            fn cpackBGen(
                comptime tr: bool,
                comptime cj: bool,
                b: [*]const Real,
                ldb: usize,
                pc: usize,
                kc: usize,
                jc: usize,
                nj: usize,
                bp: [*]Real,
                kcp: usize,
            ) void {
                var jr: usize = 0;
                while (jr < nj) : (jr += cnr) {
                    const panel_off = (jr / cnr) * cnr * kcp;
                    const base_r: [*]R = @ptrCast(@alignCast(bp + panel_off));
                    const base_i = base_r + kcp * cnr;
                    const full = jr + cnr <= nj;
                    if (!tr and !cj and full) {
                        var k: usize = 0;
                        while (k < kc) : (k += 1) {
                            const src: [*]const R = @ptrCast(b + (pc + k) * ldb + jc + jr);
                            inline for (0..cnrv) |q| {
                                const v0 = vload(src + 2 * q * vw);
                                const v1 = vload(src + (2 * q + 1) * vw);
                                vstore(base_r + k * cnr + q * vw, splitRe(v0, v1));
                                vstore(base_i + k * cnr + q * vw, splitIm(v0, v1));
                            }
                        }
                    } else if (tr and full) {
                        var k: usize = 0;
                        while (k + vw <= kc) : (k += vw) {
                            var c0: usize = 0;
                            while (c0 < cnr) : (c0 += vw) {
                                var re_cols: [vw]CV = undefined;
                                var im_cols: [vw]CV = undefined;
                                inline for (0..vw) |cc| {
                                    const src: [*]const R = @ptrCast(b + (jc + jr + c0 + cc) * ldb + pc + k);
                                    const v0 = vload(src);
                                    const v1 = vload(src + vw);
                                    re_cols[cc] = splitRe(v0, v1);
                                    var imv = splitIm(v0, v1);
                                    if (comptime cj) imv = -imv;
                                    im_cols[cc] = imv;
                                }
                                const re_out = transposeCV(re_cols);
                                const im_out = transposeCV(im_cols);
                                inline for (0..vw) |kk| {
                                    vstore(base_r + (k + kk) * cnr + c0, re_out[kk]);
                                    vstore(base_i + (k + kk) * cnr + c0, im_out[kk]);
                                }
                            }
                        }
                        while (k < kc) : (k += 1) {
                            const rrow = base_r + k * cnr;
                            const irow = base_i + k * cnr;
                            inline for (0..cnr) |c| {
                                var v = b[(jc + jr + c) * ldb + pc + k];
                                if (comptime cj) v = ops.conj(v);
                                rrow[c] = v.re;
                                irow[c] = v.im;
                            }
                        }
                    } else {
                        var k: usize = 0;
                        while (k < kc) : (k += 1) {
                            var c: usize = 0;
                            while (c < cnr) : (c += 1) {
                                if (jr + c < nj) {
                                    const gk = pc + k;
                                    const gj = jc + jr + c;
                                    var v = if (!tr)
                                        b[gk * ldb + gj]
                                    else
                                        b[gj * ldb + gk];
                                    if (comptime cj) v = ops.conj(v);
                                    base_r[k * cnr + c] = v.re;
                                    base_i[k * cnr + c] = v.im;
                                } else {
                                    base_r[k * cnr + c] = 0;
                                    base_i[k * cnr + c] = 0;
                                }
                            }
                        }
                    }
                    var kp: usize = kc;
                    while (kp < kcp) : (kp += 1) {
                        var c: usize = 0;
                        while (c < cnr) : (c += 1) {
                            base_r[kp * cnr + c] = 0;
                            base_i[kp * cnr + c] = 0;
                        }
                    }
                }
            }

            fn cpackBSym(
                comptime upper: bool,
                comptime herm: bool,
                a: [*]const Real,
                lda: usize,
                pc: usize,
                kc: usize,
                jc: usize,
                nj: usize,
                bp: [*]Real,
                kcp: usize,
            ) void {
                var jr: usize = 0;
                while (jr < nj) : (jr += cnr) {
                    const panel_off = (jr / cnr) * cnr * kcp;
                    const base_r: [*]R = @ptrCast(@alignCast(bp + panel_off));
                    const base_i = base_r + kcp * cnr;
                    if (jr + cnr <= nj) {
                        var k: usize = 0;
                        while (k < kc) : (k += 1) {
                            const gk = pc + k;
                            const rrow = base_r + k * cnr;
                            const irow = base_i + k * cnr;
                            if (!upper) {
                                const ce: usize = if (gk >= jc + jr) @min(cnr, gk - (jc + jr) + 1) else 0;
                                var c: usize = 0;
                                const srcrow: [*]const R = @ptrCast(a + gk * lda + jc + jr);
                                while (c + vw <= ce) : (c += vw) {
                                    const re = splitRe(vload(srcrow + 2 * c), vload(srcrow + 2 * c + vw));
                                    const im = splitIm(vload(srcrow + 2 * c), vload(srcrow + 2 * c + vw));
                                    vstore(rrow + c, re);
                                    vstore(irow + c, im);
                                }
                                while (c < ce) : (c += 1) {
                                    const v = a[gk * lda + jc + jr + c];
                                    rrow[c] = v.re;
                                    irow[c] = v.im;
                                }
                                var c2: usize = ce;
                                while (c2 < cnr) : (c2 += 1) {
                                    var v = a[(jc + jr + c2) * lda + gk];
                                    if (comptime herm) v = ops.conj(v);
                                    rrow[c2] = v.re;
                                    irow[c2] = v.im;
                                }
                            } else {
                                const cs: usize = if (gk > jc + jr) @min(cnr, gk - (jc + jr)) else 0;
                                var c: usize = 0;
                                while (c < cs) : (c += 1) {
                                    var v = a[(jc + jr + c) * lda + gk];
                                    if (comptime herm) v = ops.conj(v);
                                    rrow[c] = v.re;
                                    irow[c] = v.im;
                                }
                                const srcrow: [*]const R = @ptrCast(a + gk * lda + jc + jr + cs);
                                var c2: usize = cs;
                                while (c2 + vw <= cnr) : (c2 += vw) {
                                    const re = splitRe(vload(srcrow + 2 * (c2 - cs)), vload(srcrow + 2 * (c2 - cs) + vw));
                                    const im = splitIm(vload(srcrow + 2 * (c2 - cs)), vload(srcrow + 2 * (c2 - cs) + vw));
                                    vstore(rrow + c2, re);
                                    vstore(irow + c2, im);
                                }
                                while (c2 < cnr) : (c2 += 1) {
                                    const v = a[gk * lda + jc + jr + c2];
                                    rrow[c2] = v.re;
                                    irow[c2] = v.im;
                                }
                            }
                            if (herm and gk >= jc + jr and gk < jc + jr + cnr) {
                                irow[gk - (jc + jr)] = 0;
                            }
                        }
                    } else {
                        var k: usize = 0;
                        while (k < kc) : (k += 1) {
                            var c: usize = 0;
                            while (c < cnr) : (c += 1) {
                                if (jr + c < nj) {
                                    const v = symVal(a, lda, pc + k, jc + jr + c, upper, herm);
                                    base_r[k * cnr + c] = v.re;
                                    base_i[k * cnr + c] = v.im;
                                } else {
                                    base_r[k * cnr + c] = 0;
                                    base_i[k * cnr + c] = 0;
                                }
                            }
                        }
                    }
                    var kp: usize = kc;
                    while (kp < kcp) : (kp += 1) {
                        var c: usize = 0;
                        while (c < cnr) : (c += 1) {
                            base_r[kp * cnr + c] = 0;
                            base_i[kp * cnr + c] = 0;
                        }
                    }
                }
            }

            fn packB(g: *const GemmCtx, bpc: [*]Real, pc: usize, kc: usize, jc: usize, nj: usize, kcp: usize) void {
                if (g.b_sym == .none) {
                    switch (g.b_trans) {
                        .no => cpackBGen(false, false, g.b, g.ldb, pc, kc, jc, nj, bpc, kcp),
                        .conj_only => cpackBGen(false, true, g.b, g.ldb, pc, kc, jc, nj, bpc, kcp),
                        .transpose => cpackBGen(true, false, g.b, g.ldb, pc, kc, jc, nj, bpc, kcp),
                        .conjugate => cpackBGen(true, true, g.b, g.ldb, pc, kc, jc, nj, bpc, kcp),
                    }
                } else {
                    const herm = g.b_sym == .hermitian;
                    if (g.uplo_upper) {
                        if (herm) cpackBSym(true, true, g.b, g.ldb, pc, kc, jc, nj, bpc, kcp) else cpackBSym(true, false, g.b, g.ldb, pc, kc, jc, nj, bpc, kcp);
                    } else {
                        if (herm) cpackBSym(false, true, g.b, g.ldb, pc, kc, jc, nj, bpc, kcp) else cpackBSym(false, false, g.b, g.ldb, pc, kc, jc, nj, bpc, kcp);
                    }
                    // Conjugated symmetric operand: negate the packed imaginary
                    // panels (each panel is cnr*kcp real parts, then imaginary).
                    if (g.b_symcj) {
                        var jr: usize = 0;
                        while (jr < nj) : (jr += cnr) {
                            const base_i = @as([*]R, @ptrCast(@alignCast(bpc + (jr / cnr) * cnr * kcp))) + kcp * cnr;
                            for (0..kcp * cnr) |q| base_i[q] = -base_i[q];
                        }
                    }
                }
            }

            const Acc = struct {
                pr: [cmr][cnrv]CV,
                pi: [cmr][cnrv]CV,
                qr: [cmr][cnrv]CV,
                qi: [cmr][cnrv]CV,
            };

            inline fn accumulate(apr: [*]const R, bpr: [*]const R, kcp: usize) Acc {
                @setEvalBranchQuota(300_000);
                const apr_i = apr + cmr * kcp;
                const bpr_i = bpr + kcp * cnr;
                var acc: Acc = undefined;
                inline for (0..cmr) |i| {
                    inline for (0..cnrv) |q| {
                        acc.pr[i][q] = @splat(@as(R, 0));
                        acc.pi[i][q] = @splat(@as(R, 0));
                        acc.qr[i][q] = @splat(@as(R, 0));
                        acc.qi[i][q] = @splat(@as(R, 0));
                    }
                }
                var k: usize = 0;
                while (k + KUNROLL <= kcp) : (k += KUNROLL) {
                    inline for (0..KUNROLL) |u| {
                        const kk = k + u;
                        inline for (0..cmr) |i| {
                            const ar_s = apr[kk * cmr + i];
                            const ai_s = apr_i[kk * cmr + i];
                            const ar: CV = @splat(ar_s);
                            const ai: CV = @splat(ai_s);
                            inline for (0..cnrv) |q| {
                                const br = vload(bpr + kk * cnr + q * vw);
                                const bi = vload(bpr_i + kk * cnr + q * vw);
                                acc.pr[i][q] = fma(CV, ar, br, acc.pr[i][q]);
                                acc.pi[i][q] = fma(CV, ar, bi, acc.pi[i][q]);
                                acc.qr[i][q] = fma(CV, ai, bi, acc.qr[i][q]);
                                acc.qi[i][q] = fma(CV, ai, br, acc.qi[i][q]);
                            }
                        }
                    }
                }
                while (k < kcp) : (k += 1) {
                    inline for (0..cmr) |i| {
                        const ar_s = apr[k * cmr + i];
                        const ai_s = apr_i[k * cmr + i];
                        const ar: CV = @splat(ar_s);
                        const ai: CV = @splat(ai_s);
                        inline for (0..cnrv) |q| {
                            const br = vload(bpr + k * cnr + q * vw);
                            const bi = vload(bpr_i + k * cnr + q * vw);
                            acc.pr[i][q] = fma(CV, ar, br, acc.pr[i][q]);
                            acc.pi[i][q] = fma(CV, ar, bi, acc.pi[i][q]);
                            acc.qr[i][q] = fma(CV, ai, bi, acc.qr[i][q]);
                            acc.qi[i][q] = fma(CV, ai, br, acc.qi[i][q]);
                        }
                    }
                }
                return acc;
            }

            inline fn kernelFull(
                apr: [*]const R,
                bpr: [*]const R,
                c: [*]Real,
                ldc: usize,
                kcp: usize,
            ) void {
                const acc = accumulate(apr, bpr, kcp);
                inline for (0..cmr) |i| {
                    const crow = c + i * ldc;
                    inline for (0..cnrv) |q| {
                        const re_arr: [vw]R = @bitCast(acc.pr[i][q] - acc.qr[i][q]);
                        const im_arr: [vw]R = @bitCast(acc.pi[i][q] + acc.qi[i][q]);
                        inline for (0..vw) |lane| {
                            const j = q * vw + lane;
                            const old = crow[j];
                            crow[j] = .{ .re = old.re + re_arr[lane], .im = old.im + im_arr[lane] };
                        }
                    }
                }
            }

            fn AccN(comptime NQ: usize) type {
                return struct {
                    pr: [cmr][NQ]CV,
                    pi: [cmr][NQ]CV,
                    qr: [cmr][NQ]CV,
                    qi: [cmr][NQ]CV,
                };
            }

            inline fn accumulateN(
                comptime NQ: usize,
                apr: [*]const R,
                bpr: [*]const R,
                kcp: usize,
            ) AccN(NQ) {
                @setEvalBranchQuota(300_000);
                const apr_i = apr + cmr * kcp;
                const bpr_i = bpr + kcp * cnr;
                var acc: AccN(NQ) = undefined;
                inline for (0..cmr) |i| {
                    inline for (0..NQ) |q| {
                        acc.pr[i][q] = @splat(@as(R, 0));
                        acc.pi[i][q] = @splat(@as(R, 0));
                        acc.qr[i][q] = @splat(@as(R, 0));
                        acc.qi[i][q] = @splat(@as(R, 0));
                    }
                }
                var k: usize = 0;
                while (k + KUNROLL <= kcp) : (k += KUNROLL) {
                    inline for (0..KUNROLL) |u| {
                        const kk = k + u;
                        inline for (0..cmr) |i| {
                            const ar_s = apr[kk * cmr + i];
                            const ai_s = apr_i[kk * cmr + i];
                            const ar: CV = @splat(ar_s);
                            const ai: CV = @splat(ai_s);
                            inline for (0..NQ) |q| {
                                const br = vload(bpr + kk * cnr + q * vw);
                                const bi = vload(bpr_i + kk * cnr + q * vw);
                                acc.pr[i][q] = fma(CV, ar, br, acc.pr[i][q]);
                                acc.pi[i][q] = fma(CV, ar, bi, acc.pi[i][q]);
                                acc.qr[i][q] = fma(CV, ai, bi, acc.qr[i][q]);
                                acc.qi[i][q] = fma(CV, ai, br, acc.qi[i][q]);
                            }
                        }
                    }
                }
                while (k < kcp) : (k += 1) {
                    inline for (0..cmr) |i| {
                        const ar_s = apr[k * cmr + i];
                        const ai_s = apr_i[k * cmr + i];
                        const ar: CV = @splat(ar_s);
                        const ai: CV = @splat(ai_s);
                        inline for (0..NQ) |q| {
                            const br = vload(bpr + k * cnr + q * vw);
                            const bi = vload(bpr_i + k * cnr + q * vw);
                            acc.pr[i][q] = fma(CV, ar, br, acc.pr[i][q]);
                            acc.pi[i][q] = fma(CV, ar, bi, acc.pi[i][q]);
                            acc.qr[i][q] = fma(CV, ai, bi, acc.qr[i][q]);
                            acc.qi[i][q] = fma(CV, ai, br, acc.qi[i][q]);
                        }
                    }
                }
                return acc;
            }

            fn kernelPartialN(
                comptime NQ: usize,
                apr: [*]const R,
                bpr: [*]const R,
                c: [*]Real,
                ldc: usize,
                kcp: usize,
                rows: usize,
                cols: usize,
                row_base: usize,
                col_base: usize,
                mode: StoreMode,
            ) void {
                const acc = accumulateN(NQ, apr, bpr, kcp);
                var i: usize = 0;
                while (i < rows) : (i += 1) {
                    const g = row_base + i;
                    const crow = c + i * ldc;
                    var j: usize = 0;
                    while (j < cols) : (j += 1) {
                        if (mode == .lower and g < col_base + j) continue;
                        if (mode == .upper and g > col_base + j) continue;
                        const q = j / vw;
                        const lane = j % vw;
                        const re_arr: [vw]R = @bitCast(acc.pr[i][q] - acc.qr[i][q]);
                        const im_arr: [vw]R = @bitCast(acc.pi[i][q] + acc.qi[i][q]);
                        const old = crow[j];
                        crow[j] = .{ .re = old.re + re_arr[lane], .im = old.im + im_arr[lane] };
                    }
                }
            }

            fn kernelPartial(
                apr: [*]const R,
                bpr: [*]const R,
                c: [*]Real,
                ldc: usize,
                kcp: usize,
                rows: usize,
                cols: usize,
                row_base: usize,
                col_base: usize,
                mode: StoreMode,
            ) void {
                // Skip B vectors wholly outside the stored triangle (as the
                // real `kernelPartial`; both packed planes keep stride `cnr`).
                var bp = bpr;
                var cp = c;
                var cb = col_base;
                var ncols = cols;
                switch (mode) {
                    .full => {},
                    .lower => ncols = @min(ncols, row_base + rows - col_base),
                    .upper => if (row_base > col_base) {
                        const skip = @min(((row_base - col_base) / vw) * vw, ((ncols - 1) / vw) * vw);
                        bp += skip;
                        cp += skip;
                        cb += skip;
                        ncols -= skip;
                    },
                }
                if (ncols <= vw) {
                    kernelPartialN(1, apr, bp, cp, ldc, kcp, rows, ncols, row_base, cb, mode);
                } else if (ncols <= 2 * vw) {
                    kernelPartialN(2, apr, bp, cp, ldc, kcp, rows, ncols, row_base, cb, mode);
                } else if (cnrv > 3 and ncols <= 3 * vw) {
                    kernelPartialN(3, apr, bp, cp, ldc, kcp, rows, ncols, row_base, cb, mode);
                } else {
                    kernelPartialN(cnrv, apr, bp, cp, ldc, kcp, rows, ncols, row_base, cb, mode);
                }
            }

            fn gemmStripCRange(
                g: *const GemmCtx,
                worker: usize,
                jc: usize,
                c0: usize,
                c1: usize,
                bstride: usize,
            ) void {
                // Balanced triangular strips can exceed the worker's fixed
                // packed-B slot: process them in slot-wide sub-strips.
                if (c1 - c0 > bstride) {
                    var s0 = c0;
                    while (s0 < c1) : (s0 += bstride) {
                        const s1 = @min(c1, s0 + bstride);
                        gemmStripCRange(g, worker, jc, s0, s1, bstride);
                    }
                    return;
                }
                const wnj = c1 - c0;
                const bprc = g.bp_base + worker * KCP * bstride;
                const aprc = g.ap_base + worker * MC * KCP;
                var pc: usize = 0;
                while (pc < g.k) : (pc += KC) {
                    const kc: usize = @min(KC, g.k - pc);
                    const kcp = alignUp(kc, KUNROLL);
                    packB(g, bprc, pc, kc, jc + c0, wnj, kcp);
                    var ic: usize = if (g.mode == .full)
                        0
                    else if (g.mode == .lower)
                        ((jc + c0) / MR) * MR
                    else
                        0;
                    const row_limit: usize = if (g.mode == .upper)
                        @min(g.m, alignUp(jc + c1, MR))
                    else
                        g.m;
                    while (ic < row_limit) {
                        const mc: usize = @min(MC, row_limit - ic);
                        packA(g, aprc, ic, mc, pc, kc, kcp);
                        var jr: usize = 0;
                        while (jr < wnj) : (jr += NR) {
                            const cols: usize = @min(NR, wnj - jr);
                            const gj = jc + c0 + jr;
                            const bpanel_off = (jr / cnr) * cnr * kcp;
                            const bpanel: [*]const R = @ptrCast(@alignCast(bprc + bpanel_off));
                            var ir: usize = 0;
                            while (ir < mc) : (ir += MR) {
                                const rows: usize = @min(MR, mc - ir);
                                const gi = ic + ir;
                                const apanel_off = (ir / cmr) * cmr * kcp;
                                const apanel: [*]const R = @ptrCast(@alignCast(aprc + apanel_off));
                                const cptr = g.c + gi * g.ldc + gj;
                                if (g.mode == .full) {
                                    if (rows == MR and cols == NR) {
                                        kernelFull(apanel, bpanel, cptr, g.ldc, kcp);
                                    } else {
                                        kernelPartial(apanel, bpanel, cptr, g.ldc, kcp, rows, cols, gi, gj, .full);
                                    }
                                } else if (g.mode == .lower) {
                                    if (gi + rows > gj) {
                                        const full = gi >= gj + cols - 1;
                                        if (full and rows == MR and cols == NR) {
                                            kernelFull(apanel, bpanel, cptr, g.ldc, kcp);
                                        } else if (full) {
                                            kernelPartial(apanel, bpanel, cptr, g.ldc, kcp, rows, cols, gi, gj, .full);
                                        } else {
                                            kernelPartial(apanel, bpanel, cptr, g.ldc, kcp, rows, cols, gi, gj, .lower);
                                        }
                                    }
                                } else {
                                    if (gi < gj + cols) {
                                        const full = gi + rows - 1 <= gj;
                                        if (full and rows == MR and cols == NR) {
                                            kernelFull(apanel, bpanel, cptr, g.ldc, kcp);
                                        } else if (full) {
                                            kernelPartial(apanel, bpanel, cptr, g.ldc, kcp, rows, cols, gi, gj, .full);
                                        } else {
                                            kernelPartial(apanel, bpanel, cptr, g.ldc, kcp, rows, cols, gi, gj, .upper);
                                        }
                                    }
                                }
                            }
                        }
                        ic += MC;
                    }
                }
            }

            fn gemmCoopRangeC(
                g: *const GemmCtx,
                worker: usize,
                c0: usize,
                c1: usize,
                bstride: usize,
                pc: usize,
                kc: usize,
                kcp: usize,
            ) void {
                // Balanced triangular strips can exceed the worker's fixed
                // packed-B slot: process them in slot-wide sub-strips.
                if (c1 - c0 > bstride) {
                    var s0 = c0;
                    while (s0 < c1) : (s0 += bstride) {
                        const s1 = @min(c1, s0 + bstride);
                        gemmCoopRangeC(g, worker, s0, s1, bstride, pc, kc, kcp);
                    }
                    return;
                }
                const wnj = c1 - c0;
                const bprc = g.bp_base + worker * KCP * bstride;
                packB(g, bprc, pc, kc, c0, wnj, kcp);
                var gstart: usize = 0;
                var glimit: usize = g.m;
                if (g.mode == .lower) {
                    gstart = (c0 / MR) * MR;
                } else if (g.mode == .upper) {
                    glimit = @min(g.m, alignUp(c1, MR));
                }
                if (gstart >= glimit) return;
                var gb: usize = gstart;
                while (gb < glimit) : (gb += MC) {
                    const ge = @min(gb + MC, glimit);
                    var jr: usize = 0;
                    while (jr < wnj) : (jr += NR) {
                        const cols: usize = @min(NR, wnj - jr);
                        const gj = c0 + jr;
                        const bpanel: [*]const R = @ptrCast(@alignCast(bprc + jr * kcp));
                        var gi = gb;
                        while (gi < ge) : (gi += MR) {
                            const rows: usize = @min(MR, g.m - gi);
                            const apanel: [*]const R = @ptrCast(@alignCast(g.ap_base + gi * kcp));
                            const cptr = g.c + gi * g.ldc + gj;
                            if (g.mode == .full) {
                                if (rows == MR and cols == NR) {
                                    kernelFull(apanel, bpanel, cptr, g.ldc, kcp);
                                } else {
                                    kernelPartial(apanel, bpanel, cptr, g.ldc, kcp, rows, cols, gi, gj, .full);
                                }
                            } else if (g.mode == .lower) {
                                if (gi + rows > gj) {
                                    const full = gi >= gj + cols - 1;
                                    if (full and rows == MR and cols == NR) {
                                        kernelFull(apanel, bpanel, cptr, g.ldc, kcp);
                                    } else if (full) {
                                        kernelPartial(apanel, bpanel, cptr, g.ldc, kcp, rows, cols, gi, gj, .full);
                                    } else {
                                        kernelPartial(apanel, bpanel, cptr, g.ldc, kcp, rows, cols, gi, gj, .lower);
                                    }
                                }
                            } else {
                                if (gi < gj + cols) {
                                    const full = gi + rows - 1 <= gj;
                                    if (full and rows == MR and cols == NR) {
                                        kernelFull(apanel, bpanel, cptr, g.ldc, kcp);
                                    } else if (full) {
                                        kernelPartial(apanel, bpanel, cptr, g.ldc, kcp, rows, cols, gi, gj, .full);
                                    } else {
                                        kernelPartial(apanel, bpanel, cptr, g.ldc, kcp, rows, cols, gi, gj, .upper);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            fn gemmCoopStripC(
                g: *const GemmCtx,
                worker: usize,
                nworkers: usize,
                pc: usize,
                kc: usize,
                kcp: usize,
                bstride: usize,
            ) void {
                const nj = g.n;
                if (g.mode == .full or nworkers <= 1) {
                    const c0 = (nj * worker) / nworkers;
                    const c1 = (nj * (worker + 1)) / nworkers;
                    if (c0 < c1) gemmCoopRangeC(g, worker, c0, c1, bstride, pc, kc, kcp);
                } else {
                    const pr = triCoopPairs(nj, NR, nworkers, worker);
                    if (pr.ok) {
                        if (pr.l0 < pr.l1) gemmCoopRangeC(g, worker, pr.l0, pr.l1, bstride, pc, kc, kcp);
                        if (pr.r0 < pr.r1) gemmCoopRangeC(g, worker, pr.r0, pr.r1, bstride, pc, kc, kcp);
                    } else {
                        const bounds = triWorkerCols(g.mode, g.m, 0, nj, NR, nworkers, worker);
                        if (bounds[0] < bounds[1]) gemmCoopRangeC(g, worker, bounds[0], bounds[1], bstride, pc, kc, kcp);
                    }
                }
            }

            fn gemmStripC(g: *const GemmCtx, worker: usize, nworkers: usize) void {
                const bstride = alignUp((NC + nworkers - 1) / nworkers, NR);
                var jc: usize = 0;
                while (jc < g.n) : (jc += NC) {
                    const nj: usize = @min(NC, g.n - jc);
                    if (g.mode == .full or nworkers <= 1) {
                        const c0 = (nj * worker) / nworkers;
                        const c1 = (nj * (worker + 1)) / nworkers;
                        if (c0 < c1) gemmStripCRange(g, worker, jc, c0, c1, bstride);
                    } else {
                        const bounds = triWorkerCols(g.mode, g.m, jc, nj, NR, nworkers, worker);
                        if (bounds[0] < bounds[1]) {
                            gemmStripCRange(g, worker, jc, bounds[0], bounds[1], bstride);
                        }
                    }
                }
            }
        } else struct {};

        const TriCoopPair = struct {
            ok: bool,
            l0: usize,
            l1: usize,
            r0: usize,
            r1: usize,
        };

        fn triCoopPairs(nj: usize, nr_tile: usize, nworkers: usize, worker: usize) TriCoopPair {
            const tt = (nj + nr_tile - 1) / nr_tile;
            const npairs = (tt + 1) / 2;
            if (nworkers == 0 or npairs % nworkers != 0) {
                return .{ .ok = false, .l0 = 0, .l1 = 0, .r0 = 0, .r1 = 0 };
            }
            const q = npairs / nworkers;
            const pstart = worker * q;
            const lend = pstart + q;
            const c0 = pstart * nr_tile;
            const c1 = @min(nj, lend * nr_tile);
            const mirror_start = if (tt > lend) tt - lend else 0;
            const mstart = @max(mirror_start, lend);
            const c0m = mstart * nr_tile;
            const c1m = @min(nj, (tt - pstart) * nr_tile);
            return .{ .ok = true, .l0 = c0, .l1 = c1, .r0 = c0m, .r1 = c1m };
        }

        fn gemmStripRange(
            g: *const GemmCtx,
            worker: usize,
            jc: usize,
            c0: usize,
            c1: usize,
            bstride: usize,
        ) void {
            // Balanced triangular strips can exceed the worker's fixed
            // packed-B slot: process them in slot-wide sub-strips.
            if (c1 - c0 > bstride) {
                var s0 = c0;
                while (s0 < c1) : (s0 += bstride) {
                    const s1 = @min(c1, s0 + bstride);
                    gemmStripRange(g, worker, jc, s0, s1, bstride);
                }
                return;
            }
            const wnj = c1 - c0;
            const bpr = g.bp_base + worker * KCP * bstride;
            const apr = g.ap_base + worker * MC * KCP;
            var pc: usize = 0;
            while (pc < g.k) : (pc += KC) {
                const kc: usize = @min(KC, g.k - pc);
                const kcp = alignUp(kc, KUNROLL);
                packBForCtx(g, bpr, pc, kc, jc + c0, wnj, kcp);

                var ic: usize = if (g.mode == .full)
                    0
                else if (g.mode == .lower)
                    ((jc + c0) / MR) * MR
                else
                    0;
                const row_limit: usize = if (g.mode == .upper)
                    @min(g.m, alignUp(jc + c1, MR))
                else
                    g.m;
                while (ic < row_limit) {
                    const mc: usize = @min(MC, row_limit - ic);
                    packAForCtx(g, apr, ic, mc, pc, kc, kcp);

                    if (g.mode == .full) {
                        if (comptime use_simd) {
                            const ifull = mc / mr;
                            const mr_rem = mc % mr;
                            const jfull = wnj / nr;
                            const nr_rem = wnj % nr;
                            var jp: usize = 0;
                            var bptr = bpr;
                            var cjp = g.c + ic * g.ldc + jc + c0;
                            while (jp < jfull) : (jp += 1) {
                                var aptr = apr;
                                var cptr = cjp;
                                var ip: usize = 0;
                                while (ip < ifull) : (ip += 1) {
                                    Simd.kernelFull(kcp, aptr, bptr, cptr, g.ldc);
                                    aptr += mr * kcp;
                                    cptr += mr * g.ldc;
                                }
                                if (mr_rem != 0) {
                                    Simd.kernelPartial(kcp, aptr, bptr, cptr, g.ldc, mr_rem, nr, .full, 0, 0);
                                }
                                bptr += kcp * nr;
                                cjp += nr;
                            }
                            if (nr_rem != 0) {
                                var aptr = apr;
                                var cptr = cjp;
                                var ip: usize = 0;
                                while (ip < ifull) : (ip += 1) {
                                    Simd.kernelPartial(kcp, aptr, bptr, cptr, g.ldc, mr, nr_rem, .full, 0, 0);
                                    aptr += mr * kcp;
                                    cptr += mr * g.ldc;
                                }
                                if (mr_rem != 0) {
                                    Simd.kernelPartial(kcp, aptr, bptr, cptr, g.ldc, mr_rem, nr_rem, .full, 0, 0);
                                }
                            }
                        } else {
                            var ir: usize = 0;
                            while (ir < mc) : (ir += mr) {
                                const rows: usize = @min(mr, mc - ir);
                                const gi = ic + ir;
                                const apptr = apr + ir * kcp;
                                var jr: usize = 0;
                                while (jr < wnj) : (jr += nr) {
                                    const cols: usize = @min(nr, wnj - jr);
                                    const gj = jc + c0 + jr;
                                    const bpptr = bpr + jr * kcp;
                                    const cptr = g.c + gi * g.ldc + gj;
                                    ukernel(apptr, bpptr, cptr, g.ldc, kcp, rows, cols, gi, gj, .full);
                                }
                            }
                        }
                    } else {
                        var ir: usize = 0;
                        while (ir < mc) : (ir += mr) {
                            const rows: usize = @min(mr, mc - ir);
                            const gi = ic + ir;
                            const apptr = apr + ir * kcp;
                            var jr: usize = 0;
                            while (jr < wnj) : (jr += nr) {
                                const cols: usize = @min(nr, wnj - jr);
                                const gj = jc + c0 + jr;
                                const bpptr = bpr + jr * kcp;
                                const cptr = g.c + gi * g.ldc + gj;
                                if (g.mode == .lower) {
                                    if (gi + rows > gj) {
                                        if (g.fuse_beta and pc == 0) scaleTile(g, cptr, gi, gj, rows, cols);
                                        const full = gi >= gj + cols - 1;
                                        if (full) {
                                            if (comptime use_simd) {
                                                if (rows == MR and cols == NR) {
                                                    Simd.kernelFull(kcp, apptr, bpptr, cptr, g.ldc);
                                                } else {
                                                    Simd.kernelPartial(kcp, apptr, bpptr, cptr, g.ldc, rows, cols, .full, gi, gj);
                                                }
                                            } else {
                                                ukernelScalar(apptr, bpptr, cptr, g.ldc, kcp, rows, cols, gi, gj, .full);
                                            }
                                        } else {
                                            if (comptime use_simd) {
                                                Simd.kernelPartial(kcp, apptr, bpptr, cptr, g.ldc, rows, cols, .lower, gi, gj);
                                            } else {
                                                ukernelScalar(apptr, bpptr, cptr, g.ldc, kcp, rows, cols, gi, gj, .lower);
                                            }
                                        }
                                    }
                                } else {
                                    if (gi < gj + cols) {
                                        if (g.fuse_beta and pc == 0) scaleTile(g, cptr, gi, gj, rows, cols);
                                        const full = gi + rows - 1 <= gj;
                                        if (full) {
                                            if (comptime use_simd) {
                                                if (rows == MR and cols == NR) {
                                                    Simd.kernelFull(kcp, apptr, bpptr, cptr, g.ldc);
                                                } else {
                                                    Simd.kernelPartial(kcp, apptr, bpptr, cptr, g.ldc, rows, cols, .full, gi, gj);
                                                }
                                            } else {
                                                ukernelScalar(apptr, bpptr, cptr, g.ldc, kcp, rows, cols, gi, gj, .full);
                                            }
                                        } else {
                                            if (comptime use_simd) {
                                                Simd.kernelPartial(kcp, apptr, bpptr, cptr, g.ldc, rows, cols, .upper, gi, gj);
                                            } else {
                                                ukernelScalar(apptr, bpptr, cptr, g.ldc, kcp, rows, cols, gi, gj, .upper);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    ic += MC;
                }
            }
        }

        fn gemmStrip(g: *const GemmCtx, worker: usize, nworkers: usize) void {
            if (comptime is_cplx) {
                CplxImpl.gemmStripC(g, worker, nworkers);
                return;
            }
            const bstride = alignUp((NC + nworkers - 1) / nworkers, nr);
            var jc: usize = 0;
            while (jc < g.n) : (jc += NC) {
                const nj: usize = @min(NC, g.n - jc);
                if (g.mode == .full or nworkers <= 1) {
                    const c0 = (nj * worker) / nworkers;
                    const c1 = (nj * (worker + 1)) / nworkers;
                    if (c0 < c1) gemmStripRange(g, worker, jc, c0, c1, bstride);
                } else {
                    const bounds = triWorkerCols(g.mode, g.m, jc, nj, nr, nworkers, worker);
                    if (bounds[0] < bounds[1]) {
                        gemmStripRange(g, worker, jc, bounds[0], bounds[1], bstride);
                    }
                }
            }
        }

        fn gemmCoopRange(
            g: *const GemmCtx,
            worker: usize,
            c0: usize,
            c1: usize,
            bstride: usize,
            pc: usize,
            kc: usize,
            kcp: usize,
        ) void {
            // Balanced triangular strips can exceed the worker's fixed
            // packed-B slot: process them in slot-wide sub-strips.
            if (c1 - c0 > bstride) {
                var s0 = c0;
                while (s0 < c1) : (s0 += bstride) {
                    const s1 = @min(c1, s0 + bstride);
                    gemmCoopRange(g, worker, s0, s1, bstride, pc, kc, kcp);
                }
                return;
            }
            const wnj = c1 - c0;
            const bpr = g.bp_base + worker * KCP * bstride;
            packBForCtx(g, bpr, pc, kc, c0, wnj, kcp);
            var gstart: usize = 0;
            var glimit: usize = g.m;
            if (g.mode == .lower) {
                gstart = (c0 / MR) * MR;
            } else if (g.mode == .upper) {
                glimit = @min(g.m, alignUp(c1, MR));
            }
            if (gstart >= glimit) return;
            var gb: usize = gstart;
            while (gb < glimit) : (gb += MC) {
                const ge = @min(gb + MC, glimit);
                var jr: usize = 0;
                while (jr < wnj) : (jr += NR) {
                    const cols: usize = @min(NR, wnj - jr);
                    const gj = c0 + jr;
                    const bpptr = bpr + jr * kcp;
                    var gi = gb;
                    while (gi < ge) : (gi += MR) {
                        const rows: usize = @min(MR, g.m - gi);
                        const apptr = g.ap_base + gi * kcp;
                        const cptr = g.c + gi * g.ldc + gj;
                        if (g.mode == .full) {
                            if (comptime use_simd) {
                                if (rows == MR and cols == NR) {
                                    Simd.kernelFull(kcp, apptr, bpptr, cptr, g.ldc);
                                } else {
                                    Simd.kernelPartial(kcp, apptr, bpptr, cptr, g.ldc, rows, cols, .full, gi, gj);
                                }
                            } else {
                                ukernelScalar(apptr, bpptr, cptr, g.ldc, kcp, rows, cols, gi, gj, .full);
                            }
                        } else if (g.mode == .lower) {
                            if (gi + rows > gj) {
                                if (g.fuse_beta and pc == 0) scaleTile(g, cptr, gi, gj, rows, cols);
                                const full = gi >= gj + cols - 1;
                                if (comptime use_simd) {
                                    if (full and rows == MR and cols == NR) {
                                        Simd.kernelFull(kcp, apptr, bpptr, cptr, g.ldc);
                                    } else if (full) {
                                        Simd.kernelPartial(kcp, apptr, bpptr, cptr, g.ldc, rows, cols, .full, gi, gj);
                                    } else {
                                        Simd.kernelPartial(kcp, apptr, bpptr, cptr, g.ldc, rows, cols, .lower, gi, gj);
                                    }
                                } else {
                                    ukernelScalar(apptr, bpptr, cptr, g.ldc, kcp, rows, cols, gi, gj, if (full) .full else .lower);
                                }
                            }
                        } else {
                            if (gi < gj + cols) {
                                if (g.fuse_beta and pc == 0) scaleTile(g, cptr, gi, gj, rows, cols);
                                const full = gi + rows - 1 <= gj;
                                if (comptime use_simd) {
                                    if (full and rows == MR and cols == NR) {
                                        Simd.kernelFull(kcp, apptr, bpptr, cptr, g.ldc);
                                    } else if (full) {
                                        Simd.kernelPartial(kcp, apptr, bpptr, cptr, g.ldc, rows, cols, .full, gi, gj);
                                    } else {
                                        Simd.kernelPartial(kcp, apptr, bpptr, cptr, g.ldc, rows, cols, .upper, gi, gj);
                                    }
                                } else {
                                    ukernelScalar(apptr, bpptr, cptr, g.ldc, kcp, rows, cols, gi, gj, if (full) .full else .upper);
                                }
                            }
                        }
                    }
                }
            }
        }

        fn gemmCoopStrip(
            g: *const GemmCtx,
            worker: usize,
            nworkers: usize,
            pc: usize,
            kc: usize,
            kcp: usize,
            bstride: usize,
        ) void {
            const nj = g.n;
            if (g.mode == .full or nworkers <= 1) {
                const c0 = (nj * worker) / nworkers;
                const c1 = (nj * (worker + 1)) / nworkers;
                if (c0 < c1) gemmCoopRange(g, worker, c0, c1, bstride, pc, kc, kcp);
            } else {
                const pr = triCoopPairs(nj, NR, nworkers, worker);
                if (pr.ok) {
                    if (pr.l0 < pr.l1) gemmCoopRange(g, worker, pr.l0, pr.l1, bstride, pc, kc, kcp);
                    if (pr.r0 < pr.r1) gemmCoopRange(g, worker, pr.r0, pr.r1, bstride, pc, kc, kcp);
                } else {
                    const bounds = triWorkerCols(g.mode, g.m, 0, nj, NR, nworkers, worker);
                    if (bounds[0] < bounds[1]) gemmCoopRange(g, worker, bounds[0], bounds[1], bstride, pc, kc, kcp);
                }
            }
        }

        const PackAJob = struct {
            g: *const GemmCtx,
            pc: usize,
            kc: usize,
            kcp: usize,
            panels: usize,
        };

        fn packAJobRun(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const j: *const PackAJob = @ptrCast(@alignCast(ctx));
            const q = j.panels / nworkers;
            const r = j.panels % nworkers;
            const startp = worker * q + @min(worker, r);
            const np = q + @intFromBool(worker < r);
            if (np == 0) return;
            const row0 = startp * MR;
            const row1 = @min(j.g.m, (startp + np) * MR);
            if (row1 <= row0) return;
            const mca = row1 - row0;
            const ap = j.g.ap_base + startp * MR * j.kcp;
            if (comptime is_cplx) {
                CplxImpl.packA(j.g, ap, row0, mca, j.pc, j.kc, j.kcp);
            } else {
                packAForCtx(j.g, ap, row0, mca, j.pc, j.kc, j.kcp);
            }
        }

        const CoopComputeJob = struct {
            g: *const GemmCtx,
            pc: usize,
            kc: usize,
            kcp: usize,
            bstride: usize,
        };

        fn coopComputeJobRun(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const j: *const CoopComputeJob = @ptrCast(@alignCast(ctx));
            const g = j.g;
            if (comptime is_cplx) {
                CplxImpl.gemmCoopStripC(g, worker, nworkers, j.pc, j.kc, j.kcp, j.bstride);
            } else {
                gemmCoopStrip(g, worker, nworkers, j.pc, j.kc, j.kcp, j.bstride);
            }
        }

        fn gemmJobRun(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const g: *const GemmCtx = @ptrCast(@alignCast(ctx));
            gemmStrip(g, worker, nworkers);
        }

        const Rank2Job = struct { ctx1: GemmCtx, ctx2: GemmCtx };

        fn rank2JobRun(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const job: *const Rank2Job = @ptrCast(@alignCast(ctx));
            gemmStrip(&job.ctx1, worker, nworkers);
            gemmStrip(&job.ctx2, worker, nworkers);
        }

        fn effectiveThreads(ws: *const Workspace, requested: usize, work: usize, ncols: usize) usize {
            if (requested <= 1 or ncols == 0) return 1;
            if (ncols / nr < 2) return 1;
            return @min(workThreads(requested, work), ws.max_threads);
        }

        /// Caps a requested thread count by the work (`work` multiply-adds)
        /// available to amortize waking the extra workers: the largest
        /// `nw <= requested` with `work * (nw - 1) >= WAKE_WORK * nw`.
        /// Same rule and per-type constants as Julia's `_choose_workers` /
        /// `_thread_wake_work`, so both backends thread the same products
        /// (a per-worker MIN_PANEL gate left e.g. a 4-thread 128^3 GEMM on
        /// 2 workers in f64 and serial in f32).
        inline fn workThreads(requested: usize, work: usize) usize {
            var nw: usize = @max(requested, 1);
            while (nw > 1) : (nw -= 1) {
                if (mulCap(work, nw - 1, sat) >= mulCap(WAKE_WORK, nw, sat)) break;
            }
            return nw;
        }

        /// Saturation value for work estimates (`mulCap(.., sat)`): an
        /// overflowing product must still compare as "large" after `/ 2`.
        const sat: usize = std.math.maxInt(usize);

        inline fn mulCap(a: usize, b: usize, cap: usize) usize {
            return std.math.mul(usize, a, b) catch cap;
        }

        fn launchGemm(ws: *Workspace, requested: usize, work: usize, ncols: usize, ctx: *const GemmCtx) void {
            const t = effectiveThreads(ws, requested, work, ncols);
            const strips = (ncols + nr - 1) / nr;
            // Too few column strips for the requested threads (tall-skinny
            // C): split rows instead when that uses more workers.
            if (strips < @min(requested, ws.max_threads)) {
                if (rowSplit(ws, requested, work, ctx)) |job| {
                    if (job.nworkers > @min(t, strips)) {
                        ws.pool.run(.{ .ctx = @ptrCast(&job), .runFn = gemmRowJobRun }, job.nworkers);
                        return;
                    }
                }
            }
            if (t <= 1) {
                gemmStrip(ctx, 0, 1);
                return;
            }
            if (comptime (use_simd or is_cplx)) {
                const mround = alignUp(ctx.m, MR);
                if (ctx.m > 0 and ctx.n <= NC and ws.a.len >= mround * KCP) {
                    const bstride = alignUp((NC + t - 1) / t, NR);
                    var pc: usize = 0;
                    while (pc < ctx.k) : (pc += KC) {
                        const kc: usize = @min(KC, ctx.k - pc);
                        const kcp = alignUp(kc, KUNROLL);
                        const pjob = PackAJob{
                            .g = ctx,
                            .pc = pc,
                            .kc = kc,
                            .kcp = kcp,
                            .panels = (ctx.m + MR - 1) / MR,
                        };
                        ws.pool.run(.{ .ctx = @ptrCast(&pjob), .runFn = packAJobRun }, t);
                        const cjob = CoopComputeJob{
                            .g = ctx,
                            .pc = pc,
                            .kc = kc,
                            .kcp = kcp,
                            .bstride = bstride,
                        };
                        ws.pool.run(.{ .ctx = @ptrCast(&cjob), .runFn = coopComputeJobRun }, t);
                    }
                    return;
                }
            }
            ws.pool.run(.{ .ctx = @ptrCast(ctx), .runFn = gemmJobRun }, t);
        }

        const RowJob = struct {
            g: *const GemmCtx,
            rows: usize, // rows per worker (multiple of MR)
            slot: usize, // packed-B columns per worker (multiple of NR)
            nworkers: usize,
        };

        /// Row partition for a plain GEMM whose output is too narrow to split
        /// by columns. Each worker packs its own copy of the (narrow) B panel.
        fn rowSplit(ws: *const Workspace, requested: usize, work: usize, g: *const GemmCtx) ?RowJob {
            if (requested <= 1) return null;
            // Triangular stores and symmetric A reads use absolute row indices.
            if (g.mode != .full or g.a_sym != .none) return null;
            const want = @min(workThreads(requested, work), ws.max_threads, g.m / MR);
            if (want < 2) return null;
            const rows = alignUp((g.m + want - 1) / want, MR);
            const nworkers = (g.m + rows - 1) / rows;
            const slot = alignUp(@min(g.n, NC), NR);
            // Per-worker B slots must fit the shared packed-B buffer.
            if (nworkers < 2 or nworkers * slot > ws.b.len / KCP) return null;
            return .{ .g = g, .rows = rows, .slot = slot, .nworkers = nworkers };
        }

        fn gemmRowJobRun(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const job: *const RowJob = @ptrCast(@alignCast(ctx));
            const g = job.g;
            // The pool may start fewer workers than planned: stride over the
            // planned row blocks, reusing this worker's own packing slots.
            var blk = worker;
            while (blk < job.nworkers) : (blk += nworkers) {
                const r0 = blk * job.rows;
                if (r0 >= g.m) break;
                var sub = g.*;
                sub.c = g.c + r0 * g.ldc;
                sub.a = if (!g.a_trans.isTrans()) g.a + r0 * g.lda else g.a + r0;
                sub.m = @min(job.rows, g.m - r0);
                sub.ap_base = g.ap_base + worker * MC * KCP;
                sub.bp_base = g.bp_base + worker * KCP * job.slot;
                gemmStrip(&sub, 0, 1);
            }
        }

        /// Packed-B scratch for one triangular worker: `cols` is the column
        /// capacity (a multiple of NR) of a `KCP * cols` region at `ptr`.
        /// With `threads > 1` (only for the whole-workspace buffer) the
        /// updates run threaded on `ws`.
        const BPack = struct {
            ptr: [*]Real,
            cols: usize,
            ws: ?*Workspace = null,
            threads: usize = 1,
        };

        fn gemmUpdate(
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            a_trans: Op,
            b: [*]const Real,
            ldb: usize,
            b_trans: Op,
            m: usize,
            n: usize,
            k: usize,
            alpha: Real,
            ap: [*]Real,
            bp: BPack,
        ) void {
            if (m == 0 or n == 0 or k == 0) return;
            if (comptime use_simd) {
                if (a_trans == .no) {
                    const ws = bp.ws.?;
                    const step = @min(NC, bp.cols);
                    std.debug.assert(step >= NR and step % NR == 0);
                    const buf: [*]Real = if (bp.threads <= 1) bp.ptr else blk: {
                        std.debug.assert(bp.ptr == ws.b.ptr and ap == ws.a.ptr);
                        break :blk ws.b.ptr;
                    };
                    const req = if (bp.threads <= 1) 1 else bp.threads;
                    // The packed-B slot is KCP deep, so update in K chunks
                    // that fit it; C keeps the running sum between chunks.
                    var j: usize = 0;
                    while (j < n) : (j += step) {
                        const nj = @min(step, n - j);
                        const bj = if (!b_trans.isTrans()) b + j else b + j * ldb;
                        var k0: usize = 0;
                        while (k0 < k) : (k0 += KCP) {
                            const kc = @min(KCP, k - k0);
                            const ak = a + k0;
                            const bk = if (!b_trans.isTrans()) bj + k0 * ldb else bj + k0;
                            bpackDirectA(
                                ws,
                                buf,
                                c + j,
                                ldc,
                                ak,
                                lda,
                                bk,
                                ldb,
                                b_trans,
                                m,
                                nj,
                                kc,
                                alpha,
                                .full,
                                req,
                            );
                        }
                    }
                    return;
                }
            }
            if (bp.threads > 1) {
                const ws = bp.ws.?;
                std.debug.assert(bp.ptr == ws.b.ptr and ap == ws.a.ptr);
                const full = GemmCtx{
                    .c = c,
                    .ldc = ldc,
                    .a = a,
                    .lda = lda,
                    .a_trans = a_trans,
                    .a_sym = .none,
                    .b = b,
                    .ldb = ldb,
                    .b_trans = b_trans,
                    .b_sym = .none,
                    .uplo_upper = false,
                    .m = m,
                    .n = n,
                    .k = k,
                    .alpha = alpha,
                    .mode = .full,
                    .ap_base = ws.a.ptr,
                    .bp_base = ws.b.ptr,
                };
                launchGemm(ws, bp.threads, mulCap(mulCap(m, n, sat), k, sat), n, &full);
                return;
            }
            // The packed-B region only holds `bp.cols` columns (a per-worker
            // slot when threaded), so update in column chunks that fit it.
            const step: usize = @min(NC, bp.cols);
            std.debug.assert(step >= NR and step % NR == 0);
            var j: usize = 0;
            while (j < n) : (j += step) {
                const nj = @min(step, n - j);
                const ctx = GemmCtx{
                    .c = c + j,
                    .ldc = ldc,
                    .a = a,
                    .lda = lda,
                    .a_trans = a_trans,
                    .a_sym = .none,
                    .b = if (!b_trans.isTrans()) b + j else b + j * ldb,
                    .ldb = ldb,
                    .b_trans = b_trans,
                    .b_sym = .none,
                    .uplo_upper = false,
                    .m = m,
                    .n = nj,
                    .k = k,
                    .alpha = alpha,
                    .mode = .full,
                    .ap_base = ap,
                    .bp_base = bp.ptr,
                };
                gemmStrip(&ctx, 0, 1);
            }
        }

        // ------------------------------------------------------------------
        // Packed-B / direct-A full real GEMM
        // ------------------------------------------------------------------

        const BpackCtx = struct {
            buf: [*]Real,
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            b: [*]const Real,
            ldb: usize,
            bo: Op,
            m: usize,
            n: usize,
            k: usize,
            alpha: Real,
            jc: usize,
            nj: usize,
            pc: usize,
            kc: usize,
            mode: StoreMode,
        };

        inline fn bpackPackPanel(
            bo: Op,
            b: [*]const Real,
            ldb: usize,
            pc: usize,
            kc: usize,
            jc: usize,
            nj: usize,
            bp: [*]Real,
        ) void {
            switch (bo) {
                .no => packBGen(false, false, b, ldb, pc, kc, jc, nj, bp, kc),
                .transpose => packBGen(true, false, b, ldb, pc, kc, jc, nj, bp, kc),
                .conj_only => packBGen(false, true, b, ldb, pc, kc, jc, nj, bp, kc),
                .conjugate => packBGen(true, true, b, ldb, pc, kc, jc, nj, bp, kc),
            }
        }

        /// Worker grid for the packed-B/direct-A path over a block of
        /// `panels` NR column panels and `rowtiles` MR row tiles: `ncg`
        /// column groups of whole panels times `nrg` row groups. Wide blocks
        /// use `nworkers` column groups; narrow (tall-skinny) blocks pick the
        /// grid with the fewest tiles per worker whose per-worker B slots
        /// (`ceil(panels / ncg)` panels each) fit `cap` panels. Each C
        /// element's arithmetic does not depend on the grid, so results are
        /// identical for every thread count. Same grid choice as Julia's
        /// `_bpack_grid`; the row unit differs (MR here; Julia uses 8-row
        /// multiples on AVX-512 for its 8-row kernels, while Zig's direct
        /// row tile is register-derived, see `Direct.directRows`).
        fn bpackGrid(nworkers: usize, panels: usize, rowtiles: usize, cap: usize) [2]usize {
            if (panels >= nworkers) return .{ nworkers, 1 };
            const p = @max(panels, 1);
            // ncg == panels (one panel per column group) always fits:
            // p*nrg <= nworkers <= cap.
            var best: [2]usize = .{ p, @min(nworkers / p, @max(rowtiles, 1)) };
            var best_cost: usize = std.math.maxInt(usize);
            var ncg: usize = p;
            while (ncg >= 1) : (ncg -= 1) {
                const nrg = @min(nworkers / ncg, @max(rowtiles, 1));
                const per = (p + ncg - 1) / ncg;
                if (ncg * nrg * per <= cap) {
                    // Micro-tiles per worker, plus its `per` panels of
                    // (duplicated) B packing, counted as about one tile each.
                    const cost = per * ((rowtiles + nrg - 1) / nrg) + per;
                    if (cost < best_cost) {
                        best_cost = cost;
                        best = .{ ncg, nrg };
                    }
                }
            }
            return best;
        }

        const PackedAlpha = enum { one, neg, general };

        inline fn packedAlpha(alpha: Real) PackedAlpha {
            if (ops.isOne(alpha)) return .one;
            if (ops.isZero(ops.add(alpha, ops.one()))) return .neg;
            return .general;
        }

        inline fn negatePackedPanel(p: [*]Real, len: usize) void {
            var i: usize = 0;
            if (comptime use_simd) {
                const Vec = @Vector(vw, Real);
                while (i + vw <= len) : (i += vw) {
                    const v = @as(*align(1) const Vec, @ptrCast(p + i)).*;
                    @as(*align(1) Vec, @ptrCast(p + i)).* = -v;
                }
            }
            while (i < len) : (i += 1) p[i] = ops.neg(p[i]);
        }

        inline fn bpackKernel(
            comptime akind: PackedAlpha,
            cp: [*]Real,
            ldc: usize,
            ap: [*]const Real,
            lda: usize,
            bp: [*]const Real,
            ldb: usize,
            m: usize,
            n: usize,
            k: usize,
            g: *const BpackCtx,
            beta: Real,
        ) void {
            if (akind == .general) {
                Direct.kernel(false, false, cp, ldc, ap, lda, bp, ldb, m, n, k, g.alpha, beta);
            } else {
                Direct.kernel(false, true, cp, ldc, ap, lda, bp, ldb, m, n, k, ops.one(), beta);
            }
        }

        inline fn bpackRunRange(
            comptime akind: PackedAlpha,
            g: *const BpackCtx,
            bp: [*]const Real,
            col0: usize,
            w: usize,
            r0: usize,
            r1: usize,
        ) void {
            const MCv = mcBpack(g.m);
            var gb: usize = r0;
            while (gb < r1) {
                const mc = @min(MCv, r1 - gb);
                const cp = g.c + gb * g.ldc + col0;
                const ap = g.a + gb * g.lda + g.pc;
                bpackKernel(akind, cp, g.ldc, ap, g.lda, bp, NR, mc, w, g.kc, g, ops.one());
                gb += mc;
            }
        }

        fn bpackWorkerImpl(
            comptime akind: PackedAlpha,
            comptime mode: StoreMode,
            g: *const BpackCtx,
            worker: usize,
            nworkers: usize,
        ) void {
            const panels = (g.nj + NR - 1) / NR;
            var c0: usize = 0;
            var c1: usize = 0;
            var r0: usize = 0;
            var r1: usize = g.m;
            var buf: [*]Real = undefined;
            if (mode == .full) {
                // Worker grid: `ncg` column groups of whole NR panels (only the
                // last group has a short panel, and no two groups write the same
                // C columns) times `nrg` row groups (see bpackGrid). The B buffer
                // holds at least NC_BPACK + nworkers*NR columns (Workspace.init).
                const grid = bpackGrid(nworkers, panels, (g.m + MR - 1) / MR, NC_BPACK / NR + nworkers);
                const ncg = grid[0];
                const nrg = grid[1];
                if (worker >= ncg * nrg) return;
                const cg = worker % ncg;
                const rg = worker / ncg;
                c0 = @min(g.nj, ((panels * cg) / ncg) * NR);
                c1 = @min(g.nj, ((panels * (cg + 1)) / ncg) * NR);
                // Balanced row groups of whole MR-row tiles: `nrg <= rowtiles`,
                // so every group gets at least one tile.
                const rowtiles = (g.m + MR - 1) / MR;
                r0 = @min(g.m, ((rowtiles * rg) / nrg) * MR);
                r1 = @min(g.m, ((rowtiles * (rg + 1)) / nrg) * MR);
                if (c0 >= c1 or r0 >= r1) return;
                const slot_cols = ((panels + ncg - 1) / ncg) * NR;
                buf = g.buf + worker * KCB * slot_cols;
            } else {
                // Triangular output: partition column panels by triangular tile
                // weight so every worker gets comparable work. Each worker's
                // panels are stored at their own column offset, so slots stay
                // disjoint and fit the base packed buffer.
                const bounds = triWorkerCols(mode, g.m, g.jc, g.nj, NR, nworkers, worker);
                c0 = bounds[0];
                c1 = bounds[1];
                if (c0 >= c1) return;
                buf = g.buf + c0 * g.kc;
            }
            const nc = c1 - c0;
            if (mode == .full) {
                var jr: usize = 0;
                var pidx: usize = 0;
                while (jr < nc) {
                    const w = @min(NR, nc - jr);
                    const bp = buf + pidx * g.kc * NR;
                    bpackPackPanel(g.bo, g.b, g.ldb, g.pc, g.kc, g.jc + c0 + jr, w, bp);
                    if (akind == .neg) negatePackedPanel(bp, g.kc * NR);
                    jr += w;
                    pidx += 1;
                }
                var gb: usize = r0;
                while (gb < r1) {
                    const mc = @min(mcBpack(g.m), r1 - gb);
                    jr = 0;
                    pidx = 0;
                    while (jr < nc) {
                        const w = @min(NR, nc - jr);
                        const bp = buf + pidx * g.kc * NR;
                        const cp = g.c + gb * g.ldc + g.jc + c0 + jr;
                        const ap = g.a + gb * g.lda + g.pc;
                        bpackKernel(akind, cp, g.ldc, ap, g.lda, bp, NR, mc, w, g.kc, g, ops.one());
                        jr += w;
                        pidx += 1;
                    }
                    gb += mc;
                }
                return;
            }
            // Triangular output (mode 1 = lower, 2 = upper): full tiles run
            // through the direct kernel; only the diagonal band (at most NR-1
            // rows per panel) is computed into a small tile and masked in.
            var diag: [NR * NR]Real = undefined;
            var jr: usize = 0;
            var pidx: usize = 0;
            while (jr < nc) {
                const w = @min(NR, nc - jr);
                const bp = buf + pidx * g.kc * NR;
                bpackPackPanel(g.bo, g.b, g.ldb, g.pc, g.kc, g.jc + c0 + jr, w, bp);
                if (akind == .neg) negatePackedPanel(bp, g.kc * NR);
                const col0 = g.jc + c0 + jr;
                var d0: usize = 0;
                var d1: usize = 0;
                if (mode == .lower) {
                    const g0 = @max(r0, col0 + w - 1);
                    if (g0 < r1) bpackRunRange(akind, g, bp, col0, w, g0, r1);
                    d0 = @max(r0, col0);
                    d1 = @min(r1, col0 + w - 1);
                } else {
                    const g1 = @min(r1, col0 + 1);
                    if (r0 < g1) bpackRunRange(akind, g, bp, col0, w, r0, g1);
                    d0 = @max(r0, col0 + 1);
                    d1 = @min(r1, col0 + w);
                }
                if (d0 < d1) {
                    const mc = d1 - d0;
                    const ap = g.a + d0 * g.lda + g.pc;
                    bpackKernel(akind, diag[0..].ptr, NR, ap, g.lda, bp, NR, mc, w, g.kc, g, ops.zero());
                    var r: usize = 0;
                    while (r < mc) : (r += 1) {
                        const gi = d0 + r;
                        const jlo: usize = if (mode == .lower) 0 else if (gi > col0) gi - col0 else 0;
                        const jhi: usize = if (mode == .lower) @min(w, gi - col0 + 1) else w;
                        const cp = g.c + gi * g.ldc + col0;
                        const drow = diag[r * NR ..][0..w];
                        var j: usize = jlo;
                        while (j < jhi) : (j += 1) cp[j] += drow[j];
                    }
                }
                jr += w;
                pidx += 1;
            }
        }

        fn bpackJobRun(ctx_raw: *const anyopaque, worker: usize, nworkers: usize) void {
            const g: *const BpackCtx = @ptrCast(@alignCast(ctx_raw));
            const akind = packedAlpha(g.alpha);
            switch (g.mode) {
                .full => switch (akind) {
                    .one => bpackWorkerImpl(.one, .full, g, worker, nworkers),
                    .neg => bpackWorkerImpl(.neg, .full, g, worker, nworkers),
                    .general => bpackWorkerImpl(.general, .full, g, worker, nworkers),
                },
                .lower => switch (akind) {
                    .one => bpackWorkerImpl(.one, .lower, g, worker, nworkers),
                    .neg => bpackWorkerImpl(.neg, .lower, g, worker, nworkers),
                    .general => bpackWorkerImpl(.general, .lower, g, worker, nworkers),
                },
                .upper => switch (akind) {
                    .one => bpackWorkerImpl(.one, .upper, g, worker, nworkers),
                    .neg => bpackWorkerImpl(.neg, .upper, g, worker, nworkers),
                    .general => bpackWorkerImpl(.general, .upper, g, worker, nworkers),
                },
            }
        }

        fn bpackDirectA(
            ws: *Workspace,
            buf_base: [*]Real,
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            b: [*]const Real,
            ldb: usize,
            bo: Op,
            m: usize,
            n: usize,
            k: usize,
            alpha: Real,
            mode: StoreMode,
            req: usize,
        ) void {
            if (comptime use_simd) {
                const strips = (n + NR - 1) / NR;
                if (strips == 0) return;
                const t = effectiveThreads(ws, req, mulCap(mulCap(m, n, sat), k, sat), n);
                // Fewer column strips than threads (tall-skinny C): the
                // worker grid adds row groups of at least MR rows in full
                // mode; triangular modes split columns only.
                const nw = if (mode == .full)
                    if (strips >= t) t else @min(t, strips * @max((m + MR - 1) / MR, 1))
                else
                    @min(t, strips);
                var jc: usize = 0;
                var blocks_left: usize = (n + NC_BPACK - 1) / NC_BPACK;
                while (jc < n) {
                    const rem = n - jc;
                    const nj = if (blocks_left <= 1)
                        rem
                    else
                        @min(NC_BPACK, alignUp((rem + blocks_left - 1) / blocks_left, NR));
                    var pc: usize = 0;
                    while (pc < k) {
                        const kc = @min(KCB, k - pc);
                        const job = BpackCtx{
                            .buf = buf_base,
                            .c = c,
                            .ldc = ldc,
                            .a = a,
                            .lda = lda,
                            .b = b,
                            .ldb = ldb,
                            .bo = bo,
                            .m = m,
                            .n = n,
                            .k = k,
                            .alpha = alpha,
                            .jc = jc,
                            .nj = nj,
                            .pc = pc,
                            .kc = kc,
                            .mode = mode,
                        };
                        if (nw <= 1) {
                            bpackJobRun(@ptrCast(&job), 0, 1);
                        } else {
                            ws.pool.run(.{ .ctx = @ptrCast(&job), .runFn = bpackJobRun }, nw);
                        }
                        pc += KCB;
                    }
                    jc += nj;
                    blocks_left -= 1;
                }
            }
        }

        // ------------------------------------------------------------------
        // GEMM
        // ------------------------------------------------------------------

        /// Row-major GEMM on flat buffers: `C = alpha * op(A) * op(B) + beta * C`.
        pub fn gemmRaw(
            ws: *Workspace,
            transa: Trans,
            transb: Trans,
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            b: [*]const Real,
            ldb: usize,
            m: usize,
            n: usize,
            k: usize,
            alpha: Real,
            beta: Real,
            threads: usize,
        ) Error!void {
            const a_cols = if (transa == .no) k else m;
            const b_cols = if (transb == .no) n else k;
            if (ldc < @max(n, 1) or lda < @max(a_cols, 1) or ldb < @max(b_cols, 1))
                return error.DimensionMismatch;
            const req = try resolveThreads(ws, threads);
            if (m == 0 or n == 0) return;
            if (k == 0 or ops.isZero(alpha)) {
                scaleFull(c, ldc, m, n, beta);
                return;
            }
            const ao = Op.of(transa);
            const bo = Op.of(transb);
            if (comptime use_simd) {
                if (Direct.has_nn8 and req == 1 and m == 8 and n == 8 and k == 8 and !ao.isTrans()) {
                    var tmp: [64]Real align(32) = undefined;
                    const bp: [*]const Real = if (bo.isTrans()) blk: {
                        if (comptime Real == f64) {
                            transpose8x8F64(b, ldb, tmp[0..].ptr, 8);
                        } else {
                            transpose8x8F32(b, ldb, tmp[0..].ptr, 8);
                        }
                        break :blk tmp[0..].ptr;
                    } else b;
                    const lb: usize = if (bo.isTrans()) 8 else ldb;
                    if (alpha == 1) {
                        Direct.nn8(true, c, ldc, a, lda, bp, lb, k, alpha, beta);
                    } else {
                        Direct.nn8(false, c, ldc, a, lda, bp, lb, k, alpha, beta);
                    }
                    return;
                }
            }
            return gemmRawRest(ws, c, ldc, a, lda, b, ldb, m, n, k, alpha, beta, req, ao, bo);
        }

        fn gemmRawRest(
            ws: *Workspace,
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            b: [*]const Real,
            ldb: usize,
            m: usize,
            n: usize,
            k: usize,
            alpha: Real,
            beta: Real,
            req: usize,
            ao: Op,
            bo: Op,
        ) Error!void {
            if (comptime use_simd) {
                if (req == 1 and m <= 64 and n <= 64 and k <= 64) {
                    // Transposed-B staging scratch, as in `Direct.run`.
                    std.debug.assert(!bo.isTrans() or ws.b.len >= n * k);
                    if (ao.isTrans()) {
                        if (alpha == 1) {
                            Direct.runSerial(true, true, c, ldc, a, lda, b, ldb, bo.isTrans(), ws.b.ptr, m, n, k, alpha, beta);
                        } else {
                            Direct.runSerial(true, false, c, ldc, a, lda, b, ldb, bo.isTrans(), ws.b.ptr, m, n, k, alpha, beta);
                        }
                    } else {
                        if (alpha == 1) {
                            Direct.runSerial(false, true, c, ldc, a, lda, b, ldb, bo.isTrans(), ws.b.ptr, m, n, k, alpha, beta);
                        } else {
                            Direct.runSerial(false, false, c, ldc, a, lda, b, ldb, bo.isTrans(), ws.b.ptr, m, n, k, alpha, beta);
                        }
                    }
                    return;
                }
                if (Direct.run(ws, c, ldc, a, lda, ao.isTrans(), b, ldb, bo.isTrans(), m, n, k, alpha, beta, req)) return;
            }
            scaleFull(c, ldc, m, n, beta);
            const work = mulCap(mulCap(m, n, sat), k, sat);
            if (comptime use_simd) {
                const strips = (n + NR - 1) / NR;
                if (ao == .no and strips >= BPACK_MIN_STRIPS) {
                    bpackDirectA(ws, ws.b.ptr, c, ldc, a, lda, b, ldb, bo, m, n, k, alpha, .full, req);
                    return;
                }
            }
            const ctx = GemmCtx{
                .c = c,
                .ldc = ldc,
                .a = a,
                .lda = lda,
                .a_trans = ao,
                .a_sym = .none,
                .b = b,
                .ldb = ldb,
                .b_trans = bo,
                .b_sym = .none,
                .uplo_upper = false,
                .m = m,
                .n = n,
                .k = k,
                .alpha = alpha,
                .mode = .full,
                .ap_base = ws.a.ptr,
                .bp_base = ws.b.ptr,
            };
            launchGemm(ws, req, work, n, &ctx);
        }

        /// `gemmRaw` with `op(A) = A`, `op(B) = B`.
        pub fn gemmNn(
            ws: *Workspace,
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            b: [*]const Real,
            ldb: usize,
            m: usize,
            n: usize,
            k: usize,
            alpha: Real,
            beta: Real,
            threads: usize,
        ) Error!void {
            if (comptime use_simd) {
                if (Direct.has_nn8 and threads == 1 and ws.max_threads >= 1 and m == 8 and n == 8 and
                    k == 8 and ldc >= 8 and lda >= 8 and ldb >= 8 and !ops.isZero(alpha))
                {
                    if (alpha == 1) {
                        Direct.nn8(true, c, ldc, a, lda, b, ldb, k, alpha, beta);
                    } else {
                        Direct.nn8(false, c, ldc, a, lda, b, ldb, k, alpha, beta);
                    }
                    return;
                }
                if (threads == 1 and ws.max_threads >= 1 and m > 0 and n > 0 and k > 0 and
                    m <= 64 and n <= 64 and k <= 64 and ldc >= n and lda >= k and ldb >= n and
                    !ops.isZero(alpha))
                {
                    if (alpha == 1) {
                        Direct.runSerial(false, true, c, ldc, a, lda, b, ldb, false, ws.b.ptr, m, n, k, alpha, beta);
                    } else {
                        Direct.runSerial(false, false, c, ldc, a, lda, b, ldb, false, ws.b.ptr, m, n, k, alpha, beta);
                    }
                    return;
                }
            }
            return gemmRaw(ws, .no, .no, c, ldc, a, lda, b, ldb, m, n, k, alpha, beta, threads);
        }

        /// `gemmRaw` with `op(B) = Bᵀ`.
        pub fn gemmNt(
            ws: *Workspace,
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            b: [*]const Real,
            ldb: usize,
            m: usize,
            n: usize,
            k: usize,
            alpha: Real,
            beta: Real,
            threads: usize,
        ) Error!void {
            if (comptime use_simd) {
                if (Direct.has_nn8 and threads == 1 and ws.max_threads >= 1 and m == 8 and n == 8 and
                    k == 8 and ldc >= 8 and lda >= 8 and ldb >= 8 and !ops.isZero(alpha))
                {
                    var tmp: [64]Real align(32) = undefined;
                    if (comptime Real == f64) {
                        transpose8x8F64(b, ldb, tmp[0..].ptr, 8);
                    } else {
                        transpose8x8F32(b, ldb, tmp[0..].ptr, 8);
                    }
                    if (alpha == 1) {
                        Direct.nn8(true, c, ldc, a, lda, tmp[0..].ptr, 8, k, alpha, beta);
                    } else {
                        Direct.nn8(false, c, ldc, a, lda, tmp[0..].ptr, 8, k, alpha, beta);
                    }
                    return;
                }
                if (threads == 1 and ws.max_threads >= 1 and m > 0 and n > 0 and k > 0 and
                    m <= 64 and n <= 64 and k <= 64 and ldc >= n and lda >= k and ldb >= k and
                    !ops.isZero(alpha) and ws.b.len >= n * k)
                {
                    if (alpha == 1) {
                        Direct.runSerial(false, true, c, ldc, a, lda, b, ldb, true, ws.b.ptr, m, n, k, alpha, beta);
                    } else {
                        Direct.runSerial(false, false, c, ldc, a, lda, b, ldb, true, ws.b.ptr, m, n, k, alpha, beta);
                    }
                    return;
                }
            }
            return gemmRaw(ws, .no, .transpose, c, ldc, a, lda, b, ldb, m, n, k, alpha, beta, threads);
        }

        /// `gemmRaw` with `op(A) = Aᵀ`.
        pub fn gemmTn(
            ws: *Workspace,
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            b: [*]const Real,
            ldb: usize,
            m: usize,
            n: usize,
            k: usize,
            alpha: Real,
            beta: Real,
            threads: usize,
        ) Error!void {
            return gemmRaw(ws, .transpose, .no, c, ldc, a, lda, b, ldb, m, n, k, alpha, beta, threads);
        }

        /// `gemmRaw` with both operands transposed.
        pub fn gemmTt(
            ws: *Workspace,
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            b: [*]const Real,
            ldb: usize,
            m: usize,
            n: usize,
            k: usize,
            alpha: Real,
            beta: Real,
            threads: usize,
        ) Error!void {
            return gemmRaw(ws, .transpose, .transpose, c, ldc, a, lda, b, ldb, m, n, k, alpha, beta, threads);
        }

        // ------------------------------------------------------------------
        // SYRK / SYR2K / HERK / HER2K
        // ------------------------------------------------------------------

        /// Row-major SYRK on one triangle: `C = alpha * op(A) * op(A)ᵀ + beta * C`.
        pub fn syrkRaw(
            ws: *Workspace,
            uplo: Uplo,
            trans_in: Trans,
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            n: usize,
            k: usize,
            alpha: Real,
            beta: Real,
            threads: usize,
        ) Error!void {
            // Real scalars: 'C' is a synonym for 'T' (as in reference BLAS).
            const trans: Trans = if (trans_in == .conjugate and !cplx_like) .transpose else trans_in;
            if (trans == .conjugate) return error.InvalidArgument;
            const a_cols = if (trans == .no) k else n;
            if (ldc < @max(n, 1) or lda < @max(a_cols, 1)) return error.DimensionMismatch;
            const req = try resolveThreads(ws, threads);
            if (n == 0) return;
            const upper = uplo == .upper;
            if (k == 0 or ops.isZero(alpha)) {
                scaleTri(c, ldc, n, beta, upper);
                return;
            }
            scaleTri(c, ldc, n, beta, upper);
            const b_trans: Op = if (trans == .no) .transpose else .no;
            if (comptime use_simd) {
                if (trans == .no and (n + NR - 1) / NR >= BPACK_MIN_STRIPS) {
                    bpackDirectA(
                        ws,
                        ws.b.ptr,
                        c,
                        ldc,
                        a,
                        lda,
                        a,
                        lda,
                        b_trans,
                        n,
                        n,
                        k,
                        alpha,
                        if (upper) .upper else .lower,
                        req,
                    );
                    return;
                }
            }
            const work = mulCap(mulCap(n, n, sat), k, sat) / 2;
            const ctx = GemmCtx{
                .c = c,
                .ldc = ldc,
                .a = a,
                .lda = lda,
                .a_trans = Op.of(trans),
                .a_sym = .none,
                .b = a,
                .ldb = lda,
                .b_trans = b_trans,
                .b_sym = .none,
                .uplo_upper = upper,
                .m = n,
                .n = n,
                .k = k,
                .alpha = alpha,
                .mode = if (upper) .upper else .lower,
                .ap_base = ws.a.ptr,
                .bp_base = ws.b.ptr,
            };
            launchGemm(ws, req, work, n, &ctx);
        }

        /// `syrkRaw` on the lower triangle, `op(A) = A`.
        pub fn syrkLower(
            ws: *Workspace,
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            n: usize,
            k: usize,
            alpha: Real,
            beta: Real,
            threads: usize,
        ) Error!void {
            return syrkRaw(ws, .lower, .no, c, ldc, a, lda, n, k, alpha, beta, threads);
        }

        /// `syrkRaw` on the upper triangle, `op(A) = A`.
        pub fn syrkUpper(
            ws: *Workspace,
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            n: usize,
            k: usize,
            alpha: Real,
            beta: Real,
            threads: usize,
        ) Error!void {
            return syrkRaw(ws, .upper, .no, c, ldc, a, lda, n, k, alpha, beta, threads);
        }

        /// Row-major SYR2K: `C = alpha*op(A)*op(B)ᵀ + alpha*op(B)*op(A)ᵀ + beta*C`.
        pub fn syr2kRaw(
            ws: *Workspace,
            uplo: Uplo,
            trans_in: Trans,
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            b: [*]const Real,
            ldb: usize,
            n: usize,
            k: usize,
            alpha: Real,
            beta: Real,
            threads: usize,
        ) Error!void {
            // Real scalars: 'C' is a synonym for 'T' (as in reference BLAS).
            const trans: Trans = if (trans_in == .conjugate and !cplx_like) .transpose else trans_in;
            if (trans == .conjugate) return error.InvalidArgument;
            const cols = if (trans == .no) k else n;
            if (ldc < @max(n, 1) or lda < @max(cols, 1) or ldb < @max(cols, 1))
                return error.DimensionMismatch;
            const req = try resolveThreads(ws, threads);
            if (n == 0) return;
            const upper = uplo == .upper;
            if (k == 0 or ops.isZero(alpha)) {
                scaleTri(c, ldc, n, beta, upper);
                return;
            }
            scaleTri(c, ldc, n, beta, upper);
            const r_trans: Op = if (trans == .no) .transpose else .no;
            const work = mulCap(mulCap(n, n, sat), k, sat) / 2; // one triangle per pass
            const ctx1 = GemmCtx{
                .c = c,
                .ldc = ldc,
                .a = a,
                .lda = lda,
                .a_trans = Op.of(trans),
                .a_sym = .none,
                .b = b,
                .ldb = ldb,
                .b_trans = r_trans,
                .b_sym = .none,
                .uplo_upper = upper,
                .m = n,
                .n = n,
                .k = k,
                .alpha = alpha,
                .mode = if (upper) .upper else .lower,
                .ap_base = ws.a.ptr,
                .bp_base = ws.b.ptr,
            };
            const ctx2 = GemmCtx{
                .c = c,
                .ldc = ldc,
                .a = b,
                .lda = ldb,
                .a_trans = Op.of(trans),
                .a_sym = .none,
                .b = a,
                .ldb = lda,
                .b_trans = r_trans,
                .b_sym = .none,
                .uplo_upper = upper,
                .m = n,
                .n = n,
                .k = k,
                .alpha = alpha,
                .mode = if (upper) .upper else .lower,
                .ap_base = ws.a.ptr,
                .bp_base = ws.b.ptr,
            };
            const job = Rank2Job{ .ctx1 = ctx1, .ctx2 = ctx2 };
            const work2 = mulCap(work, 2, sat);
            const t = effectiveThreads(ws, req, work2, n);
            if (t <= 1) {
                gemmStrip(&job.ctx1, 0, 1);
                gemmStrip(&job.ctx2, 0, 1);
            } else {
                ws.pool.run(.{ .ctx = @ptrCast(&job), .runFn = rank2JobRun }, t);
            }
        }

        /// Row-major HERK: `C = alpha*op(A)*op(A)ᴴ + beta*C` (real `alpha`, `beta`).
        pub fn herkRaw(
            ws: *Workspace,
            uplo: Uplo,
            trans: Trans,
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            n: usize,
            k: usize,
            alpha: real_scalar,
            beta: real_scalar,
            threads: usize,
        ) Error!void {
            // Complex HERK/HER2K only take A or A^H; reject a plain transpose
            // (standard BLAS rejects 'T' here) rather than silently using A^H.
            if (cplx_like and trans == .transpose) return error.InvalidArgument;
            const trC = trans != .no;
            const a_cols = if (trC) n else k;
            if (ldc < @max(n, 1) or lda < @max(a_cols, 1)) return error.DimensionMismatch;
            const req = try resolveThreads(ws, threads);
            if (n == 0) return;
            const upper = uplo == .upper;
            const alpha_t = ops.fromReal(alpha);
            const beta_t = ops.fromReal(beta);
            // Reference BLAS leaves C untouched (diagonal included) here.
            if ((k == 0 or ops.isZero(alpha_t)) and ops.isOne(beta_t)) return;
            if (k == 0 or ops.isZero(alpha_t)) {
                scaleTri(c, ldc, n, beta_t, upper);
                projectHermitianDiag(c, ldc, n);
                return;
            }
            scaleTri(c, ldc, n, beta_t, upper);
            const l_trans: Op = if (trC) .conjugate else .no;
            const r_trans: Op = if (trC) .no else .conjugate;
            const work = mulCap(mulCap(n, n, sat), k, sat) / 2;
            const ctx = GemmCtx{
                .c = c,
                .ldc = ldc,
                .a = a,
                .lda = lda,
                .a_trans = l_trans,
                .a_sym = .none,
                .b = a,
                .ldb = lda,
                .b_trans = r_trans,
                .b_sym = .none,
                .uplo_upper = upper,
                .m = n,
                .n = n,
                .k = k,
                .alpha = alpha_t,
                .mode = if (upper) .upper else .lower,
                .ap_base = ws.a.ptr,
                .bp_base = ws.b.ptr,
            };
            launchGemm(ws, req, work, n, &ctx);
            projectHermitianDiag(c, ldc, n);
        }

        /// Row-major HER2K: `C = alpha*op(A)*op(B)ᴴ + conj(alpha)*op(B)*op(A)ᴴ + beta*C`.
        pub fn her2kRaw(
            ws: *Workspace,
            uplo: Uplo,
            trans: Trans,
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            b: [*]const Real,
            ldb: usize,
            n: usize,
            k: usize,
            alpha: Real,
            beta: real_scalar,
            threads: usize,
        ) Error!void {
            // Complex HERK/HER2K only take A or A^H; reject a plain transpose
            // (standard BLAS rejects 'T' here) rather than silently using A^H.
            if (cplx_like and trans == .transpose) return error.InvalidArgument;
            const trC = trans != .no;
            const cols = if (trC) n else k;
            if (ldc < @max(n, 1) or lda < @max(cols, 1) or ldb < @max(cols, 1))
                return error.DimensionMismatch;
            const req = try resolveThreads(ws, threads);
            if (n == 0) return;
            const upper = uplo == .upper;
            const beta_t = ops.fromReal(beta);
            // Reference BLAS leaves C untouched (diagonal included) here.
            if ((k == 0 or ops.isZero(alpha)) and ops.isOne(beta_t)) return;
            if (k == 0 or ops.isZero(alpha)) {
                scaleTri(c, ldc, n, beta_t, upper);
                projectHermitianDiag(c, ldc, n);
                return;
            }
            scaleTri(c, ldc, n, beta_t, upper);
            const l_trans: Op = if (trC) .conjugate else .no;
            const r_trans: Op = if (trC) .no else .conjugate;
            const work = mulCap(mulCap(n, n, sat), k, sat) / 2; // one triangle per pass
            const ctx1 = GemmCtx{
                .c = c,
                .ldc = ldc,
                .a = a,
                .lda = lda,
                .a_trans = l_trans,
                .a_sym = .none,
                .b = b,
                .ldb = ldb,
                .b_trans = r_trans,
                .b_sym = .none,
                .uplo_upper = upper,
                .m = n,
                .n = n,
                .k = k,
                .alpha = alpha,
                .mode = if (upper) .upper else .lower,
                .ap_base = ws.a.ptr,
                .bp_base = ws.b.ptr,
            };
            const ctx2 = GemmCtx{
                .c = c,
                .ldc = ldc,
                .a = b,
                .lda = ldb,
                .a_trans = l_trans,
                .a_sym = .none,
                .b = a,
                .ldb = lda,
                .b_trans = r_trans,
                .b_sym = .none,
                .uplo_upper = upper,
                .m = n,
                .n = n,
                .k = k,
                .alpha = ops.conj(alpha),
                .mode = if (upper) .upper else .lower,
                .ap_base = ws.a.ptr,
                .bp_base = ws.b.ptr,
            };
            const job = Rank2Job{ .ctx1 = ctx1, .ctx2 = ctx2 };
            const work2 = mulCap(work, 2, sat);
            const t = effectiveThreads(ws, req, work2, n);
            if (t <= 1) {
                gemmStrip(&job.ctx1, 0, 1);
                gemmStrip(&job.ctx2, 0, 1);
            } else {
                ws.pool.run(.{ .ctx = @ptrCast(&job), .runFn = rank2JobRun }, t);
            }
            projectHermitianDiag(c, ldc, n);
        }

        // ------------------------------------------------------------------
        // SYMM / HEMM
        // ------------------------------------------------------------------

        fn symmImpl(
            comptime herm: bool,
            ws: *Workspace,
            side: Side,
            uplo: Uplo,
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            b: [*]const Real,
            ldb: usize,
            m: usize,
            n: usize,
            alpha: Real,
            beta: Real,
            threads: usize,
        ) Error!void {
            const adim = if (side == .left) m else n;
            if (ldc < @max(n, 1) or lda < @max(adim, 1) or ldb < @max(n, 1))
                return error.DimensionMismatch;
            const req = try resolveThreads(ws, threads);
            if (m == 0 or n == 0) return;
            if (adim == 0 or ops.isZero(alpha)) {
                scaleFull(c, ldc, m, n, beta);
                return;
            }
            scaleFull(c, ldc, m, n, beta);
            const upper = uplo == .upper;
            const sym: SymKind = if (herm) .hermitian else .symmetric;
            const work = mulCap(mulCap(m, n, sat), adim, sat);
            const ctx = if (side == .left) GemmCtx{
                .c = c,
                .ldc = ldc,
                .a = a,
                .lda = lda,
                .a_trans = .no,
                .a_sym = sym,
                .b = b,
                .ldb = ldb,
                .b_trans = .no,
                .b_sym = .none,
                .uplo_upper = upper,
                .m = m,
                .n = n,
                .k = adim,
                .alpha = alpha,
                .mode = .full,
                .ap_base = ws.a.ptr,
                .bp_base = ws.b.ptr,
            } else GemmCtx{
                .c = c,
                .ldc = ldc,
                .a = b,
                .lda = ldb,
                .a_trans = .no,
                .a_sym = .none,
                .b = a,
                .ldb = lda,
                .b_trans = .no,
                .b_sym = sym,
                .uplo_upper = upper,
                .m = m,
                .n = n,
                .k = adim,
                .alpha = alpha,
                .mode = .full,
                .ap_base = ws.a.ptr,
                .bp_base = ws.b.ptr,
            };
            launchGemm(ws, req, work, n, &ctx);
        }

        /// Row-major SYMM: `C = alpha*S*B + beta*C` or `alpha*B*S + beta*C`.
        pub fn symmRaw(
            ws: *Workspace,
            side: Side,
            uplo: Uplo,
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            b: [*]const Real,
            ldb: usize,
            m: usize,
            n: usize,
            alpha: Real,
            beta: Real,
            threads: usize,
        ) Error!void {
            return symmImpl(false, ws, side, uplo, c, ldc, a, lda, b, ldb, m, n, alpha, beta, threads);
        }

        /// Row-major HEMM (Hermitian `symmRaw`).
        pub fn hemmRaw(
            ws: *Workspace,
            side: Side,
            uplo: Uplo,
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            b: [*]const Real,
            ldb: usize,
            m: usize,
            n: usize,
            alpha: Real,
            beta: Real,
            threads: usize,
        ) Error!void {
            return symmImpl(true, ws, side, uplo, c, ldc, a, lda, b, ldb, m, n, alpha, beta, threads);
        }

        // ------------------------------------------------------------------
        // TRMM / TRSM helpers
        // ------------------------------------------------------------------

        const OpBlock = struct {
            ptr: [*]const Real,
            trans: Op,
        };

        inline fn triBlock(
            comptime trans: Trans,
            a: [*]const Real,
            lda: usize,
            r0: usize,
            c0: usize,
        ) OpBlock {
            if (trans == .no) return .{ .ptr = a + r0 * lda + c0, .trans = .no };
            if (trans == .transpose) return .{ .ptr = a + c0 * lda + r0, .trans = .transpose };
            return .{ .ptr = a + c0 * lda + r0, .trans = .conjugate };
        }

        inline fn triElem(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            i: usize,
            j: usize,
        ) Real {
            if (i == j) {
                if (diag == .unit) return ops.one();
                const v = a[i * lda + i];
                return if (trans == .conjugate) ops.conj(v) else v;
            }
            return switch (trans) {
                .no => a[i * lda + j],
                .transpose => a[j * lda + i],
                .conjugate => ops.conj(a[j * lda + i]),
            };
        }

        inline fn rowScaleAdd(dst: [*]Real, src: [*]const Real, a: Real, n: usize) void {
            if (comptime use_simd) {
                const av: V = @splat(a);
                var j: usize = 0;
                while (j + vw <= n) : (j += vw) {
                    Simd.vstore(dst + j, fma(V, av, Simd.vload(src + j), Simd.vload(dst + j)));
                }
                while (j < n) : (j += 1) dst[j] = fma(Real, a, src[j], dst[j]);
            } else {
                var j: usize = 0;
                while (j < n) : (j += 1) dst[j] = ops.mulAdd(a, src[j], dst[j]);
            }
        }

        inline fn rowScaleSub(dst: [*]Real, src: [*]const Real, a: Real, n: usize) void {
            if (comptime use_simd) {
                const av: V = @splat(-a);
                var j: usize = 0;
                while (j + vw <= n) : (j += vw) {
                    Simd.vstore(dst + j, fma(V, av, Simd.vload(src + j), Simd.vload(dst + j)));
                }
                while (j < n) : (j += 1) dst[j] = fma(Real, -a, src[j], dst[j]);
            } else {
                var j: usize = 0;
                while (j < n) : (j += 1) dst[j] = ops.sub(dst[j], ops.mul(a, src[j]));
            }
        }

        inline fn rowScale(dst: [*]Real, a: Real, n: usize) void {
            if (comptime use_simd) {
                const av: V = @splat(a);
                var j: usize = 0;
                while (j + vw <= n) : (j += vw) {
                    Simd.vstore(dst + j, Simd.vload(dst + j) * av);
                }
                while (j < n) : (j += 1) dst[j] = ops.mul(a, dst[j]);
            } else {
                var j: usize = 0;
                while (j < n) : (j += 1) dst[j] = ops.mul(a, dst[j]);
            }
        }

        inline fn rowDiv(dst: [*]Real, d: Real, n: usize) void {
            if (comptime use_simd) {
                const dv: V = @splat(d);
                var j: usize = 0;
                while (j + vw <= n) : (j += vw) {
                    Simd.vstore(dst + j, Simd.vload(dst + j) / dv);
                }
                while (j < n) : (j += 1) dst[j] = ops.div(dst[j], d);
            } else {
                var j: usize = 0;
                while (j < n) : (j += 1) dst[j] = ops.div(dst[j], d);
            }
        }

        fn trmmLeftDiagRealChunk(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            b: [*]Real,
            ldb: usize,
            r0: usize,
            jb: usize,
            c0: usize,
            upper: bool,
        ) void {
            const NV = 8;
            const CB = NV * vw;
            const Vec = @Vector(vw, Real);
            if (!upper) {
                var ii: usize = jb;
                while (ii > 0) {
                    ii -= 1;
                    const i = ii;
                    const r = r0 + i;
                    const brow = b + r * ldb + c0;
                    var a0: Vec = @as(*align(1) const Vec, @ptrCast(brow + 0 * vw)).*;
                    var a1: Vec = @as(*align(1) const Vec, @ptrCast(brow + 1 * vw)).*;
                    var a2: Vec = @as(*align(1) const Vec, @ptrCast(brow + 2 * vw)).*;
                    var a3: Vec = @as(*align(1) const Vec, @ptrCast(brow + 3 * vw)).*;
                    var a4: Vec = @as(*align(1) const Vec, @ptrCast(brow + 4 * vw)).*;
                    var a5: Vec = @as(*align(1) const Vec, @ptrCast(brow + 5 * vw)).*;
                    var a6: Vec = @as(*align(1) const Vec, @ptrCast(brow + 6 * vw)).*;
                    var a7: Vec = @as(*align(1) const Vec, @ptrCast(brow + 7 * vw)).*;
                    if (diag == .non_unit) {
                        const d = triElem(trans, .non_unit, a, lda, r, r);
                        const dv: Vec = @splat(d);
                        a0 = a0 * dv;
                        a1 = a1 * dv;
                        a2 = a2 * dv;
                        a3 = a3 * dv;
                        a4 = a4 * dv;
                        a5 = a5 * dv;
                        a6 = a6 * dv;
                        a7 = a7 * dv;
                    }
                    var q: usize = 0;
                    while (q < i) : (q += 1) {
                        const coeff = triElem(trans, diag, a, lda, r, r0 + q);
                        const cv: Vec = @splat(coeff);
                        const rowq = b + (r0 + q) * ldb + c0;
                        a0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(rowq + 0 * vw)).*, a0);
                        a1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(rowq + 1 * vw)).*, a1);
                        a2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(rowq + 2 * vw)).*, a2);
                        a3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(rowq + 3 * vw)).*, a3);
                        a4 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(rowq + 4 * vw)).*, a4);
                        a5 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(rowq + 5 * vw)).*, a5);
                        a6 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(rowq + 6 * vw)).*, a6);
                        a7 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(rowq + 7 * vw)).*, a7);
                    }
                    @as(*align(1) Vec, @ptrCast(brow + 0 * vw)).* = a0;
                    @as(*align(1) Vec, @ptrCast(brow + 1 * vw)).* = a1;
                    @as(*align(1) Vec, @ptrCast(brow + 2 * vw)).* = a2;
                    @as(*align(1) Vec, @ptrCast(brow + 3 * vw)).* = a3;
                    @as(*align(1) Vec, @ptrCast(brow + 4 * vw)).* = a4;
                    @as(*align(1) Vec, @ptrCast(brow + 5 * vw)).* = a5;
                    @as(*align(1) Vec, @ptrCast(brow + 6 * vw)).* = a6;
                    @as(*align(1) Vec, @ptrCast(brow + 7 * vw)).* = a7;
                }
            } else {
                var i: usize = 0;
                while (i < jb) : (i += 1) {
                    const r = r0 + i;
                    const brow = b + r * ldb + c0;
                    var a0: Vec = @as(*align(1) const Vec, @ptrCast(brow + 0 * vw)).*;
                    var a1: Vec = @as(*align(1) const Vec, @ptrCast(brow + 1 * vw)).*;
                    var a2: Vec = @as(*align(1) const Vec, @ptrCast(brow + 2 * vw)).*;
                    var a3: Vec = @as(*align(1) const Vec, @ptrCast(brow + 3 * vw)).*;
                    var a4: Vec = @as(*align(1) const Vec, @ptrCast(brow + 4 * vw)).*;
                    var a5: Vec = @as(*align(1) const Vec, @ptrCast(brow + 5 * vw)).*;
                    var a6: Vec = @as(*align(1) const Vec, @ptrCast(brow + 6 * vw)).*;
                    var a7: Vec = @as(*align(1) const Vec, @ptrCast(brow + 7 * vw)).*;
                    if (diag == .non_unit) {
                        const d = triElem(trans, .non_unit, a, lda, r, r);
                        const dv: Vec = @splat(d);
                        a0 = a0 * dv;
                        a1 = a1 * dv;
                        a2 = a2 * dv;
                        a3 = a3 * dv;
                        a4 = a4 * dv;
                        a5 = a5 * dv;
                        a6 = a6 * dv;
                        a7 = a7 * dv;
                    }
                    var q: usize = i + 1;
                    while (q < jb) : (q += 1) {
                        const coeff = triElem(trans, diag, a, lda, r, r0 + q);
                        const cv: Vec = @splat(coeff);
                        const rowq = b + (r0 + q) * ldb + c0;
                        a0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(rowq + 0 * vw)).*, a0);
                        a1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(rowq + 1 * vw)).*, a1);
                        a2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(rowq + 2 * vw)).*, a2);
                        a3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(rowq + 3 * vw)).*, a3);
                        a4 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(rowq + 4 * vw)).*, a4);
                        a5 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(rowq + 5 * vw)).*, a5);
                        a6 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(rowq + 6 * vw)).*, a6);
                        a7 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(rowq + 7 * vw)).*, a7);
                    }
                    @as(*align(1) Vec, @ptrCast(brow + 0 * vw)).* = a0;
                    @as(*align(1) Vec, @ptrCast(brow + 1 * vw)).* = a1;
                    @as(*align(1) Vec, @ptrCast(brow + 2 * vw)).* = a2;
                    @as(*align(1) Vec, @ptrCast(brow + 3 * vw)).* = a3;
                    @as(*align(1) Vec, @ptrCast(brow + 4 * vw)).* = a4;
                    @as(*align(1) Vec, @ptrCast(brow + 5 * vw)).* = a5;
                    @as(*align(1) Vec, @ptrCast(brow + 6 * vw)).* = a6;
                    @as(*align(1) Vec, @ptrCast(brow + 7 * vw)).* = a7;
                }
            }
            _ = CB;
        }

        fn trmmLeftDiagCplxChunk(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            b: [*]Real,
            ldb: usize,
            r0: usize,
            jb: usize,
            c0: usize,
            upper: bool,
            scratch: [*]Real,
        ) void {
            const R = BaseReal;
            const NV = 4;
            const VW = vw;
            const CB = NV * VW;
            const Vec = @Vector(VW, R);
            const srp: [*]R = @ptrCast(@alignCast(scratch));
            const sip = srp + jb * CB;
            var i: usize = 0;
            while (i < jb) : (i += 1) {
                const src = b + (r0 + i) * ldb + c0;
                splitCplxRow(src, srp + i * CB, sip + i * CB, CB);
            }
            if (!upper) {
                var ii: usize = jb;
                while (ii > 0) {
                    ii -= 1;
                    const row_i = ii;
                    const r = r0 + row_i;
                    var ar0: Vec = @as(*align(1) const Vec, @ptrCast(srp + row_i * CB + 0 * vw)).*;
                    var ar1: Vec = @as(*align(1) const Vec, @ptrCast(srp + row_i * CB + 1 * vw)).*;
                    var ar2: Vec = @as(*align(1) const Vec, @ptrCast(srp + row_i * CB + 2 * vw)).*;
                    var ar3: Vec = @as(*align(1) const Vec, @ptrCast(srp + row_i * CB + 3 * vw)).*;
                    var ai0: Vec = @as(*align(1) const Vec, @ptrCast(sip + row_i * CB + 0 * vw)).*;
                    var ai1: Vec = @as(*align(1) const Vec, @ptrCast(sip + row_i * CB + 1 * vw)).*;
                    var arow_i: Vec = @as(*align(1) const Vec, @ptrCast(sip + row_i * CB + 2 * vw)).*;
                    var ai3: Vec = @as(*align(1) const Vec, @ptrCast(sip + row_i * CB + 3 * vw)).*;
                    if (diag == .non_unit) {
                        const d = triElem(trans, .non_unit, a, lda, r, r);
                        const drv: Vec = @splat(d.re);
                        const div: Vec = @splat(d.im);
                        const nre0: Vec = drv * ar0 - div * ai0;
                        const nim0: Vec = div * ar0 + drv * ai0;
                        const nre1: Vec = drv * ar1 - div * ai1;
                        const nim1: Vec = div * ar1 + drv * ai1;
                        const nre2: Vec = drv * ar2 - div * arow_i;
                        const nim2: Vec = div * ar2 + drv * arow_i;
                        const nre3: Vec = drv * ar3 - div * ai3;
                        const nim3: Vec = div * ar3 + drv * ai3;
                        ar0 = nre0;
                        ai0 = nim0;
                        ar1 = nre1;
                        ai1 = nim1;
                        ar2 = nre2;
                        arow_i = nim2;
                        ar3 = nre3;
                        ai3 = nim3;
                    }
                    var q: usize = 0;
                    while (q < row_i) : (q += 1) {
                        const coeff = triElem(trans, diag, a, lda, r, r0 + q);
                        const cr = coeff.re;
                        const ci = coeff.im;
                        const crv: Vec = @splat(cr);
                        const civ: Vec = @splat(ci);
                        const nciv: Vec = @splat(-ci);
                        const xr0: Vec = @as(*align(1) const Vec, @ptrCast(srp + q * CB + 0 * vw)).*;
                        const xi0: Vec = @as(*align(1) const Vec, @ptrCast(sip + q * CB + 0 * vw)).*;
                        const xr1: Vec = @as(*align(1) const Vec, @ptrCast(srp + q * CB + 1 * vw)).*;
                        const xi1: Vec = @as(*align(1) const Vec, @ptrCast(sip + q * CB + 1 * vw)).*;
                        const xr2: Vec = @as(*align(1) const Vec, @ptrCast(srp + q * CB + 2 * vw)).*;
                        const xrow_i: Vec = @as(*align(1) const Vec, @ptrCast(sip + q * CB + 2 * vw)).*;
                        const xr3: Vec = @as(*align(1) const Vec, @ptrCast(srp + q * CB + 3 * vw)).*;
                        const xi3: Vec = @as(*align(1) const Vec, @ptrCast(sip + q * CB + 3 * vw)).*;
                        ar0 = fma(Vec, crv, xr0, ar0);
                        ar0 = fma(Vec, nciv, xi0, ar0);
                        ai0 = fma(Vec, crv, xi0, ai0);
                        ai0 = fma(Vec, civ, xr0, ai0);
                        ar1 = fma(Vec, crv, xr1, ar1);
                        ar1 = fma(Vec, nciv, xi1, ar1);
                        ai1 = fma(Vec, crv, xi1, ai1);
                        ai1 = fma(Vec, civ, xr1, ai1);
                        ar2 = fma(Vec, crv, xr2, ar2);
                        ar2 = fma(Vec, nciv, xrow_i, ar2);
                        arow_i = fma(Vec, crv, xrow_i, arow_i);
                        arow_i = fma(Vec, civ, xr2, arow_i);
                        ar3 = fma(Vec, crv, xr3, ar3);
                        ar3 = fma(Vec, nciv, xi3, ar3);
                        ai3 = fma(Vec, crv, xi3, ai3);
                        ai3 = fma(Vec, civ, xr3, ai3);
                    }
                    @as(*align(1) Vec, @ptrCast(srp + row_i * CB + 0 * vw)).* = ar0;
                    @as(*align(1) Vec, @ptrCast(srp + row_i * CB + 1 * vw)).* = ar1;
                    @as(*align(1) Vec, @ptrCast(srp + row_i * CB + 2 * vw)).* = ar2;
                    @as(*align(1) Vec, @ptrCast(srp + row_i * CB + 3 * vw)).* = ar3;
                    @as(*align(1) Vec, @ptrCast(sip + row_i * CB + 0 * vw)).* = ai0;
                    @as(*align(1) Vec, @ptrCast(sip + row_i * CB + 1 * vw)).* = ai1;
                    @as(*align(1) Vec, @ptrCast(sip + row_i * CB + 2 * vw)).* = arow_i;
                    @as(*align(1) Vec, @ptrCast(sip + row_i * CB + 3 * vw)).* = ai3;
                }
            } else {
                var row_u: usize = 0;
                while (row_u < jb) : (row_u += 1) {
                    const r = r0 + row_u;
                    var ar0: Vec = @as(*align(1) const Vec, @ptrCast(srp + row_u * CB + 0 * vw)).*;
                    var ar1: Vec = @as(*align(1) const Vec, @ptrCast(srp + row_u * CB + 1 * vw)).*;
                    var ar2: Vec = @as(*align(1) const Vec, @ptrCast(srp + row_u * CB + 2 * vw)).*;
                    var ar3: Vec = @as(*align(1) const Vec, @ptrCast(srp + row_u * CB + 3 * vw)).*;
                    var ai0: Vec = @as(*align(1) const Vec, @ptrCast(sip + row_u * CB + 0 * vw)).*;
                    var ai1: Vec = @as(*align(1) const Vec, @ptrCast(sip + row_u * CB + 1 * vw)).*;
                    var arow_i: Vec = @as(*align(1) const Vec, @ptrCast(sip + row_u * CB + 2 * vw)).*;
                    var ai3: Vec = @as(*align(1) const Vec, @ptrCast(sip + row_u * CB + 3 * vw)).*;
                    if (diag == .non_unit) {
                        const d = triElem(trans, .non_unit, a, lda, r, r);
                        const drv: Vec = @splat(d.re);
                        const div: Vec = @splat(d.im);
                        const nre0: Vec = drv * ar0 - div * ai0;
                        const nim0: Vec = div * ar0 + drv * ai0;
                        const nre1: Vec = drv * ar1 - div * ai1;
                        const nim1: Vec = div * ar1 + drv * ai1;
                        const nre2: Vec = drv * ar2 - div * arow_i;
                        const nim2: Vec = div * ar2 + drv * arow_i;
                        const nre3: Vec = drv * ar3 - div * ai3;
                        const nim3: Vec = div * ar3 + drv * ai3;
                        ar0 = nre0;
                        ai0 = nim0;
                        ar1 = nre1;
                        ai1 = nim1;
                        ar2 = nre2;
                        arow_i = nim2;
                        ar3 = nre3;
                        ai3 = nim3;
                    }
                    var q: usize = row_u + 1;
                    while (q < jb) : (q += 1) {
                        const coeff = triElem(trans, diag, a, lda, r, r0 + q);
                        const cr = coeff.re;
                        const ci = coeff.im;
                        const crv: Vec = @splat(cr);
                        const civ: Vec = @splat(ci);
                        const nciv: Vec = @splat(-ci);
                        const xr0: Vec = @as(*align(1) const Vec, @ptrCast(srp + q * CB + 0 * vw)).*;
                        const xi0: Vec = @as(*align(1) const Vec, @ptrCast(sip + q * CB + 0 * vw)).*;
                        const xr1: Vec = @as(*align(1) const Vec, @ptrCast(srp + q * CB + 1 * vw)).*;
                        const xi1: Vec = @as(*align(1) const Vec, @ptrCast(sip + q * CB + 1 * vw)).*;
                        const xr2: Vec = @as(*align(1) const Vec, @ptrCast(srp + q * CB + 2 * vw)).*;
                        const xrow_i: Vec = @as(*align(1) const Vec, @ptrCast(sip + q * CB + 2 * vw)).*;
                        const xr3: Vec = @as(*align(1) const Vec, @ptrCast(srp + q * CB + 3 * vw)).*;
                        const xi3: Vec = @as(*align(1) const Vec, @ptrCast(sip + q * CB + 3 * vw)).*;
                        ar0 = fma(Vec, crv, xr0, ar0);
                        ar0 = fma(Vec, nciv, xi0, ar0);
                        ai0 = fma(Vec, crv, xi0, ai0);
                        ai0 = fma(Vec, civ, xr0, ai0);
                        ar1 = fma(Vec, crv, xr1, ar1);
                        ar1 = fma(Vec, nciv, xi1, ar1);
                        ai1 = fma(Vec, crv, xi1, ai1);
                        ai1 = fma(Vec, civ, xr1, ai1);
                        ar2 = fma(Vec, crv, xr2, ar2);
                        ar2 = fma(Vec, nciv, xrow_i, ar2);
                        arow_i = fma(Vec, crv, xrow_i, arow_i);
                        arow_i = fma(Vec, civ, xr2, arow_i);
                        ar3 = fma(Vec, crv, xr3, ar3);
                        ar3 = fma(Vec, nciv, xi3, ar3);
                        ai3 = fma(Vec, crv, xi3, ai3);
                        ai3 = fma(Vec, civ, xr3, ai3);
                    }
                    @as(*align(1) Vec, @ptrCast(srp + row_u * CB + 0 * vw)).* = ar0;
                    @as(*align(1) Vec, @ptrCast(srp + row_u * CB + 1 * vw)).* = ar1;
                    @as(*align(1) Vec, @ptrCast(srp + row_u * CB + 2 * vw)).* = ar2;
                    @as(*align(1) Vec, @ptrCast(srp + row_u * CB + 3 * vw)).* = ar3;
                    @as(*align(1) Vec, @ptrCast(sip + row_u * CB + 0 * vw)).* = ai0;
                    @as(*align(1) Vec, @ptrCast(sip + row_u * CB + 1 * vw)).* = ai1;
                    @as(*align(1) Vec, @ptrCast(sip + row_u * CB + 2 * vw)).* = arow_i;
                    @as(*align(1) Vec, @ptrCast(sip + row_u * CB + 3 * vw)).* = ai3;
                }
            }
            i = 0;
            while (i < jb) : (i += 1) {
                const dst = b + (r0 + i) * ldb + c0;
                mergeCplxRow(dst, srp + i * CB, sip + i * CB, CB);
            }
        }

        fn trmmLeftDiagRealSmall(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            b: [*]Real,
            ldb: usize,
            r0: usize,
            jb: usize,
            c0: usize,
            upper: bool,
            comptime NV: usize,
        ) void {
            const CB = NV * vw;
            const Vec = @Vector(vw, Real);
            if (!upper) {
                var ii: usize = jb;
                while (ii > 0) {
                    ii -= 1;
                    const i = ii;
                    const r = r0 + i;
                    const brow = b + r * ldb + c0;
                    var acc: [NV]Vec = undefined;
                    inline for (0..NV) |v| acc[v] = @as(*align(1) const Vec, @ptrCast(brow + v * vw)).*;
                    if (diag == .non_unit) {
                        const d = triElem(trans, .non_unit, a, lda, r, r);
                        const dv: Vec = @splat(d);
                        inline for (0..NV) |v| acc[v] = acc[v] * dv;
                    }
                    var q: usize = 0;
                    while (q < i) : (q += 1) {
                        const coeff = triElem(trans, diag, a, lda, r, r0 + q);
                        const cv: Vec = @splat(coeff);
                        const rowq = b + (r0 + q) * ldb + c0;
                        inline for (0..NV) |v| {
                            acc[v] = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(rowq + v * vw)).*, acc[v]);
                        }
                    }
                    inline for (0..NV) |v| {
                        @as(*align(1) Vec, @ptrCast(brow + v * vw)).* = acc[v];
                    }
                }
            } else {
                var i: usize = 0;
                while (i < jb) : (i += 1) {
                    const r = r0 + i;
                    const brow = b + r * ldb + c0;
                    var acc: [NV]Vec = undefined;
                    inline for (0..NV) |v| acc[v] = @as(*align(1) const Vec, @ptrCast(brow + v * vw)).*;
                    if (diag == .non_unit) {
                        const d = triElem(trans, .non_unit, a, lda, r, r);
                        const dv: Vec = @splat(d);
                        inline for (0..NV) |v| acc[v] = acc[v] * dv;
                    }
                    var q: usize = i + 1;
                    while (q < jb) : (q += 1) {
                        const coeff = triElem(trans, diag, a, lda, r, r0 + q);
                        const cv: Vec = @splat(coeff);
                        const rowq = b + (r0 + q) * ldb + c0;
                        inline for (0..NV) |v| {
                            acc[v] = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(rowq + v * vw)).*, acc[v]);
                        }
                    }
                    inline for (0..NV) |v| {
                        @as(*align(1) Vec, @ptrCast(brow + v * vw)).* = acc[v];
                    }
                }
            }
            _ = CB;
        }

        fn trmmLeftDiagCplxSmall(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            b: [*]Real,
            ldb: usize,
            r0: usize,
            jb: usize,
            c0: usize,
            upper: bool,
            scratch: [*]Real,
            comptime NV: usize,
        ) void {
            const R = BaseReal;
            const VW = vw;
            const CB = NV * VW;
            const Vec = @Vector(VW, R);
            const srp: [*]R = @ptrCast(@alignCast(scratch));
            const sip = srp + jb * CB;
            var i: usize = 0;
            while (i < jb) : (i += 1) {
                const src = b + (r0 + i) * ldb + c0;
                splitCplxRow(src, srp + i * CB, sip + i * CB, CB);
            }
            if (!upper) {
                var ii: usize = jb;
                while (ii > 0) {
                    ii -= 1;
                    const row_i = ii;
                    const r = r0 + row_i;
                    var ar: [NV]Vec = undefined;
                    var ai: [NV]Vec = undefined;
                    inline for (0..NV) |v| {
                        ar[v] = @as(*align(1) const Vec, @ptrCast(srp + row_i * CB + v * VW)).*;
                        ai[v] = @as(*align(1) const Vec, @ptrCast(sip + row_i * CB + v * VW)).*;
                    }
                    if (diag == .non_unit) {
                        const d = triElem(trans, .non_unit, a, lda, r, r);
                        const drv: Vec = @splat(d.re);
                        const divv: Vec = @splat(d.im);
                        inline for (0..NV) |v| {
                            const nre = drv * ar[v] - divv * ai[v];
                            const nim = divv * ar[v] + drv * ai[v];
                            ar[v] = nre;
                            ai[v] = nim;
                        }
                    }
                    var q: usize = 0;
                    while (q < row_i) : (q += 1) {
                        const coeff = triElem(trans, diag, a, lda, r, r0 + q);
                        const crv: Vec = @splat(coeff.re);
                        const civ: Vec = @splat(coeff.im);
                        const nciv: Vec = @splat(-coeff.im);
                        inline for (0..NV) |v| {
                            const xr: Vec = @as(*align(1) const Vec, @ptrCast(srp + q * CB + v * VW)).*;
                            const xi: Vec = @as(*align(1) const Vec, @ptrCast(sip + q * CB + v * VW)).*;
                            ar[v] = fma(Vec, crv, xr, ar[v]);
                            ar[v] = fma(Vec, nciv, xi, ar[v]);
                            ai[v] = fma(Vec, crv, xi, ai[v]);
                            ai[v] = fma(Vec, civ, xr, ai[v]);
                        }
                    }
                    inline for (0..NV) |v| {
                        @as(*align(1) Vec, @ptrCast(srp + row_i * CB + v * VW)).* = ar[v];
                        @as(*align(1) Vec, @ptrCast(sip + row_i * CB + v * VW)).* = ai[v];
                    }
                }
            } else {
                var row_u: usize = 0;
                while (row_u < jb) : (row_u += 1) {
                    const r = r0 + row_u;
                    var ar: [NV]Vec = undefined;
                    var ai: [NV]Vec = undefined;
                    inline for (0..NV) |v| {
                        ar[v] = @as(*align(1) const Vec, @ptrCast(srp + row_u * CB + v * VW)).*;
                        ai[v] = @as(*align(1) const Vec, @ptrCast(sip + row_u * CB + v * VW)).*;
                    }
                    if (diag == .non_unit) {
                        const d = triElem(trans, .non_unit, a, lda, r, r);
                        const drv: Vec = @splat(d.re);
                        const divv: Vec = @splat(d.im);
                        inline for (0..NV) |v| {
                            const nre = drv * ar[v] - divv * ai[v];
                            const nim = divv * ar[v] + drv * ai[v];
                            ar[v] = nre;
                            ai[v] = nim;
                        }
                    }
                    var q: usize = row_u + 1;
                    while (q < jb) : (q += 1) {
                        const coeff = triElem(trans, diag, a, lda, r, r0 + q);
                        const crv: Vec = @splat(coeff.re);
                        const civ: Vec = @splat(coeff.im);
                        const nciv: Vec = @splat(-coeff.im);
                        inline for (0..NV) |v| {
                            const xr: Vec = @as(*align(1) const Vec, @ptrCast(srp + q * CB + v * VW)).*;
                            const xi: Vec = @as(*align(1) const Vec, @ptrCast(sip + q * CB + v * VW)).*;
                            ar[v] = fma(Vec, crv, xr, ar[v]);
                            ar[v] = fma(Vec, nciv, xi, ar[v]);
                            ai[v] = fma(Vec, crv, xi, ai[v]);
                            ai[v] = fma(Vec, civ, xr, ai[v]);
                        }
                    }
                    inline for (0..NV) |v| {
                        @as(*align(1) Vec, @ptrCast(srp + row_u * CB + v * VW)).* = ar[v];
                        @as(*align(1) Vec, @ptrCast(sip + row_u * CB + v * VW)).* = ai[v];
                    }
                }
            }
            i = 0;
            while (i < jb) : (i += 1) {
                const dst = b + (r0 + i) * ldb + c0;
                mergeCplxRow(dst, srp + i * CB, sip + i * CB, CB);
            }
        }

        fn trmmLeftDiag(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            b: [*]Real,
            ldb: usize,
            r0: usize,
            jb: usize,
            n: usize,
            upper: bool,
            scratch: [*]Real,
        ) void {
            if (comptime use_simd) {
                const cb = 8 * vw;
                var c0: usize = 0;
                while (c0 + cb <= n) : (c0 += cb) {
                    trmmLeftDiagRealChunk(trans, diag, a, lda, b, ldb, r0, jb, c0, upper);
                }
                // Narrower 16- and 8-column strips, when whole vectors fit.
                inline for (.{ 16, 8 }) |w| {
                    if (comptime w >= vw and w < cb) {
                        while (c0 + w <= n) : (c0 += w) {
                            trmmLeftDiagRealSmall(trans, diag, a, lda, b, ldb, r0, jb, c0, upper, w / vw);
                        }
                    }
                }
                if (c0 < n) {
                    trmmLeftDiagScalar(trans, diag, a, lda, b + c0, ldb, r0, jb, n - c0, upper);
                }
            } else if (comptime is_cplx) {
                const cb = 4 * vw;
                var c0: usize = 0;
                while (c0 + cb <= n) : (c0 += cb) {
                    trmmLeftDiagCplxChunk(trans, diag, a, lda, b, ldb, r0, jb, c0, upper, scratch);
                }
                inline for (.{ 16, 8 }) |w| {
                    if (comptime w >= vw and w < cb) {
                        while (c0 + w <= n) : (c0 += w) {
                            trmmLeftDiagCplxSmall(trans, diag, a, lda, b, ldb, r0, jb, c0, upper, scratch, w / vw);
                        }
                    }
                }
                if (c0 < n) {
                    trmmLeftDiagScalar(trans, diag, a, lda, b + c0, ldb, r0, jb, n - c0, upper);
                }
            } else {
                trmmLeftDiagScalar(trans, diag, a, lda, b, ldb, r0, jb, n, upper);
            }
        }

        fn trmmLeftDiagScalar(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            b: [*]Real,
            ldb: usize,
            r0: usize,
            jb: usize,
            n: usize,
            upper: bool,
        ) void {
            if (!upper) {
                var ii: usize = jb;
                while (ii > 0) {
                    ii -= 1;
                    const i = ii;
                    const r = r0 + i;
                    const brow = b + r * ldb;
                    if (diag == .non_unit) {
                        const d = triElem(trans, diag, a, lda, r, r);
                        rowScale(brow, d, n);
                    }
                    var q: usize = 0;
                    while (q < i) : (q += 1) {
                        const coeff = triElem(trans, diag, a, lda, r, r0 + q);
                        rowScaleAdd(brow, b + (r0 + q) * ldb, coeff, n);
                    }
                }
            } else {
                var i: usize = 0;
                while (i < jb) : (i += 1) {
                    const r = r0 + i;
                    const brow = b + r * ldb;
                    if (diag == .non_unit) {
                        const d = triElem(trans, diag, a, lda, r, r);
                        rowScale(brow, d, n);
                    }
                    var q: usize = i + 1;
                    while (q < jb) : (q += 1) {
                        const coeff = triElem(trans, diag, a, lda, r, r0 + q);
                        rowScaleAdd(brow, b + (r0 + q) * ldb, coeff, n);
                    }
                }
            }
        }

        /// Widest diagonal block `trmmRightDiagDense` handles.
        const trmm_dense_max: usize = 64;

        fn trmmRightDiag(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            b: [*]Real,
            ldb: usize,
            m: usize,
            c0: usize,
            jb: usize,
            upper: bool,
            scratch: [*]Real,
        ) void {
            if (jb <= trmm_dense_max) {
                trmmRightDiagDense(trans, diag, a, lda, b, ldb, m, c0, jb, upper, scratch);
                return;
            }
            trmmRightDiagScalar(trans, diag, a, lda, b, ldb, m, c0, jb, upper);
        }

        /// Right TRMM diagonal block `B[:, c0..c0+jb] *= T` (jb <= 64): the
        /// effective triangle is expanded once into a zero-padded dense
        /// row-major `jb x jbp` block in `scratch`, then every row of B is
        /// a short vector-matrix product over contiguous rows of that block
        /// (the old kernel walked T with stride `lda` per multiply-add).
        fn trmmRightDiagDense(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            b: [*]Real,
            ldb: usize,
            m: usize,
            c0: usize,
            jb: usize,
            upper: bool,
            scratch: [*]Real,
        ) void {
            if (comptime is_cplx) {
                trmmRightDiagDenseCplx(trans, diag, a, lda, b, ldb, m, c0, jb, upper, scratch);
                return;
            }
            const W: usize = if (use_simd) vw else 1;
            const jbp = alignUp(jb, W);
            // Td[q * jbp + c] = T(c0 + q, c0 + c) inside the triangle (lower:
            // q >= c, upper: q <= c), zero elsewhere and in the padding.
            var q: usize = 0;
            while (q < jb) : (q += 1) {
                const row = scratch + q * jbp;
                var c: usize = 0;
                while (c < jbp) : (c += 1) {
                    const inside = c < jb and (if (upper) q <= c else q >= c);
                    row[c] = if (inside) triElem(trans, diag, a, lda, c0 + q, c0 + c) else ops.zero();
                }
            }
            var rowbuf: [trmm_dense_max]Real = undefined;
            var r: usize = 0;
            while (r < m) : (r += 1) {
                const brow = b + r * ldb + c0;
                @memcpy(rowbuf[0..jb], brow[0..jb]);
                if (comptime use_simd) {
                    const Vec = @Vector(vw, Real);
                    const G = 4;
                    const nv = jbp / vw;
                    var v: usize = 0;
                    while (v < nv) : (v += G) {
                        const g = @min(G, nv - v);
                        // Columns [v*vw, (v+g)*vw) only read rows q inside the
                        // triangle of some column in the group.
                        const qlo: usize = if (upper) 0 else v * vw;
                        const qhi: usize = if (upper) @min(jb, (v + g) * vw) else jb;
                        var acc: [G]Vec = @splat(@as(Vec, @splat(ops.zero())));
                        var qq = qlo;
                        while (qq < qhi) : (qq += 1) {
                            const bq: Vec = @splat(rowbuf[qq]);
                            const trow = scratch + qq * jbp + v * vw;
                            inline for (0..G) |i| {
                                if (i < g) {
                                    const t: Vec = @as(*align(1) const Vec, @ptrCast(trow + i * vw)).*;
                                    acc[i] = @mulAdd(Vec, bq, t, acc[i]);
                                }
                            }
                        }
                        inline for (0..G) |i| {
                            if (i < g) {
                                const col = (v + i) * vw;
                                if (col + vw <= jb) {
                                    @as(*align(1) Vec, @ptrCast(brow + col)).* = acc[i];
                                } else {
                                    const arr: [vw]Real = acc[i];
                                    var e: usize = 0;
                                    while (col + e < jb) : (e += 1) brow[col + e] = arr[e];
                                }
                            }
                        }
                    }
                } else {
                    var out: [trmm_dense_max]Real = undefined;
                    @memset(out[0..jb], ops.zero());
                    var qq: usize = 0;
                    while (qq < jb) : (qq += 1) {
                        const bq = rowbuf[qq];
                        const trow = scratch + qq * jbp;
                        const lo: usize = if (upper) qq else 0;
                        const hi: usize = if (upper) jb else qq + 1;
                        var c = lo;
                        while (c < hi) : (c += 1) out[c] = ops.mulAdd(bq, trow[c], out[c]);
                    }
                    @memcpy(brow[0..jb], out[0..jb]);
                }
            }
        }

        /// Complex `trmmRightDiagDense`: the dense triangle is stored as split
        /// real/imaginary planes so each row product runs on real vectors
        /// (4 FMAs per complex multiply-add), then the row is re-interleaved.
        fn trmmRightDiagDenseCplx(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            b: [*]Real,
            ldb: usize,
            m: usize,
            c0: usize,
            jb: usize,
            upper: bool,
            scratch: [*]Real,
        ) void {
            if (comptime !is_cplx) unreachable;
            const Vec = @Vector(vw, BaseReal);
            const jbp = alignUp(jb, vw);
            const sr: [*]BaseReal = @ptrCast(scratch);
            const si = sr + jb * jbp;
            var q: usize = 0;
            while (q < jb) : (q += 1) {
                var c: usize = 0;
                while (c < jbp) : (c += 1) {
                    const inside = c < jb and (if (upper) q <= c else q >= c);
                    const t = if (inside) triElem(trans, diag, a, lda, c0 + q, c0 + c) else ops.zero();
                    sr[q * jbp + c] = t.re;
                    si[q * jbp + c] = t.im;
                }
            }
            var br: [trmm_dense_max]BaseReal = undefined;
            var bi: [trmm_dense_max]BaseReal = undefined;
            var outr: [trmm_dense_max]BaseReal = undefined;
            var outi: [trmm_dense_max]BaseReal = undefined;
            const G = 4;
            const nv = jbp / vw;
            var r: usize = 0;
            while (r < m) : (r += 1) {
                const brow = b + r * ldb + c0;
                splitCplxRow(brow, &br, &bi, jb);
                var v: usize = 0;
                while (v < nv) : (v += G) {
                    const g = @min(G, nv - v);
                    const qlo: usize = if (upper) 0 else v * vw;
                    const qhi: usize = if (upper) @min(jb, (v + g) * vw) else jb;
                    var accr: [G]Vec = @splat(@as(Vec, @splat(0)));
                    var acci: [G]Vec = @splat(@as(Vec, @splat(0)));
                    var qq = qlo;
                    while (qq < qhi) : (qq += 1) {
                        const bqr: Vec = @splat(br[qq]);
                        const bqi: Vec = @splat(bi[qq]);
                        const nbqi: Vec = @splat(-bi[qq]);
                        const trr = sr + qq * jbp + v * vw;
                        const tri = si + qq * jbp + v * vw;
                        inline for (0..G) |i| {
                            if (i < g) {
                                const tr: Vec = @as(*align(1) const Vec, @ptrCast(trr + i * vw)).*;
                                const ti: Vec = @as(*align(1) const Vec, @ptrCast(tri + i * vw)).*;
                                accr[i] = @mulAdd(Vec, bqr, tr, accr[i]);
                                accr[i] = @mulAdd(Vec, nbqi, ti, accr[i]);
                                acci[i] = @mulAdd(Vec, bqr, ti, acci[i]);
                                acci[i] = @mulAdd(Vec, bqi, tr, acci[i]);
                            }
                        }
                    }
                    inline for (0..G) |i| {
                        if (i < g) {
                            @as(*align(1) Vec, @ptrCast(&outr[(v + i) * vw])).* = accr[i];
                            @as(*align(1) Vec, @ptrCast(&outi[(v + i) * vw])).* = acci[i];
                        }
                    }
                }
                mergeCplxRow(brow, &outr, &outi, jb);
            }
        }

        fn trmmRightDiagScalar(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            b: [*]Real,
            ldb: usize,
            m: usize,
            c0: usize,
            jb: usize,
            upper: bool,
        ) void {
            if (!upper) {
                var c: usize = 0;
                while (c < jb) : (c += 1) {
                    const gc = c0 + c;
                    var r: usize = 0;
                    while (r < m) : (r += 1) {
                        var s = ops.zero();
                        var q: usize = c;
                        while (q < jb) : (q += 1) {
                            const coeff = triElem(trans, diag, a, lda, c0 + q, gc);
                            s = ops.mulAdd(b[r * ldb + c0 + q], coeff, s);
                        }
                        b[r * ldb + c0 + c] = s;
                    }
                }
            } else {
                var cc: usize = jb;
                while (cc > 0) {
                    cc -= 1;
                    const c = cc;
                    const gc = c0 + c;
                    var r: usize = 0;
                    while (r < m) : (r += 1) {
                        var s = ops.zero();
                        var q: usize = 0;
                        while (q <= c) : (q += 1) {
                            const coeff = triElem(trans, diag, a, lda, c0 + q, gc);
                            s = ops.mulAdd(b[r * ldb + c0 + q], coeff, s);
                        }
                        b[r * ldb + c0 + c] = s;
                    }
                }
            }
        }

        fn trsmLeftDiagRealChunk(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            b: [*]Real,
            ldb: usize,
            r0: usize,
            jb: usize,
            c0: usize,
            upper: bool,
            comptime NV: usize,
        ) void {
            const Vec = @Vector(vw, Real);
            const CB = NV * vw;
            if (!upper) {
                var i: usize = 0;
                while (i < jb) : (i += 1) {
                    const r = r0 + i;
                    const brow = b + r * ldb + c0;
                    var acc: [NV]Vec = undefined;
                    inline for (0..NV) |v| acc[v] = @as(*align(1) const Vec, @ptrCast(brow + v * vw)).*;
                    var j: usize = 0;
                    while (j < i) : (j += 1) {
                        const coeff = triElem(trans, diag, a, lda, r, r0 + j);
                        const cv: Vec = @splat(-coeff);
                        const rowj = b + (r0 + j) * ldb + c0;
                        inline for (0..NV) |v| {
                            acc[v] = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(rowj + v * vw)).*, acc[v]);
                        }
                    }
                    if (diag == .non_unit) {
                        const d = triElem(trans, .non_unit, a, lda, r, r);
                        const dv: Vec = @splat(d);
                        inline for (0..NV) |v| acc[v] = acc[v] / dv;
                    }
                    inline for (0..NV) |v| {
                        @as(*align(1) Vec, @ptrCast(brow + v * vw)).* = acc[v];
                    }
                }
            } else {
                var ii: usize = jb;
                while (ii > 0) {
                    ii -= 1;
                    const i = ii;
                    const r = r0 + i;
                    const brow = b + r * ldb + c0;
                    var acc: [NV]Vec = undefined;
                    inline for (0..NV) |v| acc[v] = @as(*align(1) const Vec, @ptrCast(brow + v * vw)).*;
                    var j: usize = i + 1;
                    while (j < jb) : (j += 1) {
                        const coeff = triElem(trans, diag, a, lda, r, r0 + j);
                        const cv: Vec = @splat(-coeff);
                        const rowj = b + (r0 + j) * ldb + c0;
                        inline for (0..NV) |v| {
                            acc[v] = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(rowj + v * vw)).*, acc[v]);
                        }
                    }
                    if (diag == .non_unit) {
                        const d = triElem(trans, .non_unit, a, lda, r, r);
                        const dv: Vec = @splat(d);
                        inline for (0..NV) |v| acc[v] = acc[v] / dv;
                    }
                    inline for (0..NV) |v| {
                        @as(*align(1) Vec, @ptrCast(brow + v * vw)).* = acc[v];
                    }
                }
            }
            _ = CB;
        }

        fn trsmLeftDiagCplxChunk(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            b: [*]Real,
            ldb: usize,
            r0: usize,
            jb: usize,
            c0: usize,
            upper: bool,
            scratch: [*]Real,
            comptime NV: usize,
        ) void {
            const R = BaseReal;
            const VW = vw;
            const CB = NV * VW;
            const Vec = @Vector(VW, R);
            const srp: [*]R = @ptrCast(@alignCast(scratch));
            const sip = srp + jb * CB;
            var i: usize = 0;
            while (i < jb) : (i += 1) {
                const src = b + (r0 + i) * ldb + c0;
                splitCplxRow(src, srp + i * CB, sip + i * CB, CB);
            }
            if (!upper) {
                var row_i: usize = 0;
                while (row_i < jb) : (row_i += 1) {
                    const r = r0 + row_i;
                    var ar: [NV]Vec = undefined;
                    var ai: [NV]Vec = undefined;
                    inline for (0..NV) |v| {
                        ar[v] = @as(*align(1) const Vec, @ptrCast(srp + row_i * CB + v * VW)).*;
                        ai[v] = @as(*align(1) const Vec, @ptrCast(sip + row_i * CB + v * VW)).*;
                    }
                    var j: usize = 0;
                    while (j < row_i) : (j += 1) {
                        const coeff = triElem(trans, diag, a, lda, r, r0 + j);
                        const ncrv: Vec = @splat(-coeff.re);
                        const civ: Vec = @splat(coeff.im);
                        const nciv: Vec = @splat(-coeff.im);
                        inline for (0..NV) |v| {
                            const xr: Vec = @as(*align(1) const Vec, @ptrCast(srp + j * CB + v * VW)).*;
                            const xi: Vec = @as(*align(1) const Vec, @ptrCast(sip + j * CB + v * VW)).*;
                            ar[v] = fma(Vec, ncrv, xr, ar[v]);
                            ar[v] = fma(Vec, civ, xi, ar[v]);
                            ai[v] = fma(Vec, ncrv, xi, ai[v]);
                            ai[v] = fma(Vec, nciv, xr, ai[v]);
                        }
                    }
                    if (diag == .non_unit) {
                        const d = triElem(trans, .non_unit, a, lda, r, r);
                        const rp = complexRecipParts(d.re, d.im);
                        const pr = rp[0];
                        const pi = rp[1];
                        const prv: Vec = @splat(pr);
                        const piv: Vec = @splat(pi);
                        inline for (0..NV) |v| {
                            const nre = prv * ar[v] + piv * ai[v];
                            const nim = prv * ai[v] - piv * ar[v];
                            ar[v] = nre;
                            ai[v] = nim;
                        }
                    }
                    inline for (0..NV) |v| {
                        @as(*align(1) Vec, @ptrCast(srp + row_i * CB + v * VW)).* = ar[v];
                        @as(*align(1) Vec, @ptrCast(sip + row_i * CB + v * VW)).* = ai[v];
                    }
                }
            } else {
                var ii: usize = jb;
                while (ii > 0) {
                    ii -= 1;
                    const row_i = ii;
                    const r = r0 + row_i;
                    var ar: [NV]Vec = undefined;
                    var ai: [NV]Vec = undefined;
                    inline for (0..NV) |v| {
                        ar[v] = @as(*align(1) const Vec, @ptrCast(srp + row_i * CB + v * VW)).*;
                        ai[v] = @as(*align(1) const Vec, @ptrCast(sip + row_i * CB + v * VW)).*;
                    }
                    var j: usize = row_i + 1;
                    while (j < jb) : (j += 1) {
                        const coeff = triElem(trans, diag, a, lda, r, r0 + j);
                        const ncrv: Vec = @splat(-coeff.re);
                        const civ: Vec = @splat(coeff.im);
                        const nciv: Vec = @splat(-coeff.im);
                        inline for (0..NV) |v| {
                            const xr: Vec = @as(*align(1) const Vec, @ptrCast(srp + j * CB + v * VW)).*;
                            const xi: Vec = @as(*align(1) const Vec, @ptrCast(sip + j * CB + v * VW)).*;
                            ar[v] = fma(Vec, ncrv, xr, ar[v]);
                            ar[v] = fma(Vec, civ, xi, ar[v]);
                            ai[v] = fma(Vec, ncrv, xi, ai[v]);
                            ai[v] = fma(Vec, nciv, xr, ai[v]);
                        }
                    }
                    if (diag == .non_unit) {
                        const d = triElem(trans, .non_unit, a, lda, r, r);
                        const rp = complexRecipParts(d.re, d.im);
                        const pr = rp[0];
                        const pi = rp[1];
                        const prv: Vec = @splat(pr);
                        const piv: Vec = @splat(pi);
                        inline for (0..NV) |v| {
                            const nre = prv * ar[v] + piv * ai[v];
                            const nim = prv * ai[v] - piv * ar[v];
                            ar[v] = nre;
                            ai[v] = nim;
                        }
                    }
                    inline for (0..NV) |v| {
                        @as(*align(1) Vec, @ptrCast(srp + row_i * CB + v * VW)).* = ar[v];
                        @as(*align(1) Vec, @ptrCast(sip + row_i * CB + v * VW)).* = ai[v];
                    }
                }
            }
            i = 0;
            while (i < jb) : (i += 1) {
                const dst = b + (r0 + i) * ldb + c0;
                mergeCplxRow(dst, srp + i * CB, sip + i * CB, CB);
            }
        }
        fn trsmLeftDiag(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            x: [*]Real,
            ldx: usize,
            r0: usize,
            jb: usize,
            nrhs: usize,
            upper: bool,
            scratch: [*]Real,
        ) void {
            if (comptime use_simd) {
                const cb = 8 * vw;
                var c0: usize = 0;
                while (c0 + cb <= nrhs) : (c0 += cb) {
                    trsmLeftDiagRealChunk(trans, diag, a, lda, x, ldx, r0, jb, c0, upper, 8);
                }
                // Narrower strips, as wide as whole vectors allow: each row's
                // solve is a dependent FMA chain per vector, so a single-vector
                // strip (e.g. 16 f32 columns on AVX-512) is latency bound.
                // Every column's arithmetic is the same for any strip width.
                inline for (.{ 64, 32, 16, 8 }) |w| {
                    if (comptime w >= vw and w < cb) {
                        while (c0 + w <= nrhs) : (c0 += w) {
                            trsmLeftDiagRealChunk(trans, diag, a, lda, x, ldx, r0, jb, c0, upper, w / vw);
                        }
                    }
                }
                if (c0 < nrhs) {
                    trsmLeftDiagScalar(trans, diag, a, lda, x + c0, ldx, r0, jb, nrhs - c0, upper);
                }
            } else if (comptime is_cplx) {
                const cb = 4 * vw;
                var c0: usize = 0;
                while (c0 + cb <= nrhs) : (c0 += cb) {
                    trsmLeftDiagCplxChunk(trans, diag, a, lda, x, ldx, r0, jb, c0, upper, scratch, 4);
                }
                inline for (.{ 16, 8 }) |w| {
                    if (comptime w >= vw and w < cb) {
                        while (c0 + w <= nrhs) : (c0 += w) {
                            trsmLeftDiagCplxChunk(trans, diag, a, lda, x, ldx, r0, jb, c0, upper, scratch, w / vw);
                        }
                    }
                }
                if (c0 < nrhs) {
                    trsmLeftDiagScalar(trans, diag, a, lda, x + c0, ldx, r0, jb, nrhs - c0, upper);
                }
            } else {
                trsmLeftDiagScalar(trans, diag, a, lda, x, ldx, r0, jb, nrhs, upper);
            }
        }

        fn trsmLeftDiagScalar(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            x: [*]Real,
            ldx: usize,
            r0: usize,
            jb: usize,
            nrhs: usize,
            upper: bool,
        ) void {
            if (!upper) {
                var i: usize = 0;
                while (i < jb) : (i += 1) {
                    const r = r0 + i;
                    const xrow = x + r * ldx;
                    var j: usize = 0;
                    while (j < i) : (j += 1) {
                        const coeff = triElem(trans, diag, a, lda, r, r0 + j);
                        rowScaleSub(xrow, x + (r0 + j) * ldx, coeff, nrhs);
                    }
                    if (diag == .non_unit) {
                        const d = triElem(trans, diag, a, lda, r, r);
                        rowDiv(xrow, d, nrhs);
                    }
                }
            } else {
                var ii: usize = jb;
                while (ii > 0) {
                    ii -= 1;
                    const i = ii;
                    const r = r0 + i;
                    const xrow = x + r * ldx;
                    var j: usize = i + 1;
                    while (j < jb) : (j += 1) {
                        const coeff = triElem(trans, diag, a, lda, r, r0 + j);
                        rowScaleSub(xrow, x + (r0 + j) * ldx, coeff, nrhs);
                    }
                    if (diag == .non_unit) {
                        const d = triElem(trans, diag, a, lda, r, r);
                        rowDiv(xrow, d, nrhs);
                    }
                }
            }
        }

        fn trsmRightFixed16Real(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            x: [*]Real,
            ldx: usize,
            m: usize,
            c0: usize,
            upper: bool,
            scratch: [*]Real,
        ) void {
            @setEvalBranchQuota(200000);
            const VW = tri_right_vw;
            const Vec = @Vector(VW, Real);
            const BUFB = 16 * VW;
            const xbuf = scratch;
            const cbuf = scratch + 2 * BUFB;
            const invdiag = cbuf + 256;
            var cc: usize = 0;
            while (cc < 16) : (cc += 1) {
                if (!upper) {
                    var q: usize = cc + 1;
                    while (q < 16) : (q += 1) {
                        cbuf[cc * 16 + q] = triElem(trans, .non_unit, a, lda, c0 + q, c0 + cc);
                    }
                } else {
                    var q: usize = 0;
                    while (q < cc) : (q += 1) {
                        cbuf[cc * 16 + q] = triElem(trans, .non_unit, a, lda, c0 + q, c0 + cc);
                    }
                }
                if (diag == .unit) {
                    invdiag[cc] = 1;
                } else {
                    invdiag[cc] = 1 / triElem(trans, .non_unit, a, lda, c0 + cc, c0 + cc);
                }
            }
            const z: Vec = @splat(@as(Real, 0));
            const chunks = 16 / VW;
            var r: usize = 0;
            while (r + 2 * VW <= m) : (r += 2 * VW) {
                var chunk: usize = 0;
                while (chunk < chunks) : (chunk += 1) {
                    const off = chunk * VW;
                    if (comptime VW == 4) {
                        transposeSq(Real, VW, @ptrCast(x + r * ldx + c0 + off), ldx, @ptrCast(xbuf + off * VW), VW);
                        transposeSq(Real, VW, @ptrCast(x + (r + VW) * ldx + c0 + off), ldx, @ptrCast(xbuf + BUFB + off * VW), VW);
                    } else {
                        transposeSq(Real, VW, @ptrCast(x + r * ldx + c0 + off), ldx, @ptrCast(xbuf + off * VW), VW);
                        transposeSq(Real, VW, @ptrCast(x + (r + VW) * ldx + c0 + off), ldx, @ptrCast(xbuf + BUFB + off * VW), VW);
                    }
                }
                var cv: Vec = undefined;
                var iv: Vec = undefined;
                if (!upper) {
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 15 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 15 * VW)).*;
                        const s1: Vec = z;
                        const s2: Vec = z;
                        const s3: Vec = z;
                        const t1: Vec = z;
                        const t2: Vec = z;
                        const t3: Vec = z;
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[15]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 15 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 15 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 14 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 14 * VW)).*;
                        const s1: Vec = z;
                        const s2: Vec = z;
                        const s3: Vec = z;
                        const t1: Vec = z;
                        const t2: Vec = z;
                        const t3: Vec = z;
                        cv = @splat(-cbuf[239]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 15 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 15 * VW)).*, t0);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[14]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 14 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 14 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 13 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 13 * VW)).*;
                        var s1: Vec = z;
                        const s2: Vec = z;
                        const s3: Vec = z;
                        var t1: Vec = z;
                        const t2: Vec = z;
                        const t3: Vec = z;
                        cv = @splat(-cbuf[222]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 14 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 14 * VW)).*, t0);
                        cv = @splat(-cbuf[223]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 15 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 15 * VW)).*, t1);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[13]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 13 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 13 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 12 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 12 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        const s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        const t3: Vec = z;
                        cv = @splat(-cbuf[205]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 13 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 13 * VW)).*, t0);
                        cv = @splat(-cbuf[206]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 14 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 14 * VW)).*, t1);
                        cv = @splat(-cbuf[207]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 15 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 15 * VW)).*, t2);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[12]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 12 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 12 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 11 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 11 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[188]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 12 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 12 * VW)).*, t0);
                        cv = @splat(-cbuf[189]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 13 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 13 * VW)).*, t1);
                        cv = @splat(-cbuf[190]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 14 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 14 * VW)).*, t2);
                        cv = @splat(-cbuf[191]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 15 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 15 * VW)).*, t3);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[11]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 11 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 11 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 10 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 10 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[171]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 11 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 11 * VW)).*, t0);
                        cv = @splat(-cbuf[172]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 12 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 12 * VW)).*, t1);
                        cv = @splat(-cbuf[173]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 13 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 13 * VW)).*, t2);
                        cv = @splat(-cbuf[174]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 14 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 14 * VW)).*, t3);
                        cv = @splat(-cbuf[175]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 15 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 15 * VW)).*, t0);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[10]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 10 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 10 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 9 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 9 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[154]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 10 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 10 * VW)).*, t0);
                        cv = @splat(-cbuf[155]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 11 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 11 * VW)).*, t1);
                        cv = @splat(-cbuf[156]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 12 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 12 * VW)).*, t2);
                        cv = @splat(-cbuf[157]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 13 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 13 * VW)).*, t3);
                        cv = @splat(-cbuf[158]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 14 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 14 * VW)).*, t0);
                        cv = @splat(-cbuf[159]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 15 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 15 * VW)).*, t1);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[9]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 9 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 9 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 8 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 8 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[137]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 9 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 9 * VW)).*, t0);
                        cv = @splat(-cbuf[138]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 10 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 10 * VW)).*, t1);
                        cv = @splat(-cbuf[139]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 11 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 11 * VW)).*, t2);
                        cv = @splat(-cbuf[140]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 12 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 12 * VW)).*, t3);
                        cv = @splat(-cbuf[141]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 13 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 13 * VW)).*, t0);
                        cv = @splat(-cbuf[142]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 14 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 14 * VW)).*, t1);
                        cv = @splat(-cbuf[143]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 15 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 15 * VW)).*, t2);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[8]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 8 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 8 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 7 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 7 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[120]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 8 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 8 * VW)).*, t0);
                        cv = @splat(-cbuf[121]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 9 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 9 * VW)).*, t1);
                        cv = @splat(-cbuf[122]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 10 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 10 * VW)).*, t2);
                        cv = @splat(-cbuf[123]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 11 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 11 * VW)).*, t3);
                        cv = @splat(-cbuf[124]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 12 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 12 * VW)).*, t0);
                        cv = @splat(-cbuf[125]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 13 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 13 * VW)).*, t1);
                        cv = @splat(-cbuf[126]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 14 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 14 * VW)).*, t2);
                        cv = @splat(-cbuf[127]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 15 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 15 * VW)).*, t3);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[7]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 7 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 7 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 6 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 6 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[103]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 7 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 7 * VW)).*, t0);
                        cv = @splat(-cbuf[104]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 8 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 8 * VW)).*, t1);
                        cv = @splat(-cbuf[105]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 9 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 9 * VW)).*, t2);
                        cv = @splat(-cbuf[106]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 10 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 10 * VW)).*, t3);
                        cv = @splat(-cbuf[107]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 11 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 11 * VW)).*, t0);
                        cv = @splat(-cbuf[108]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 12 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 12 * VW)).*, t1);
                        cv = @splat(-cbuf[109]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 13 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 13 * VW)).*, t2);
                        cv = @splat(-cbuf[110]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 14 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 14 * VW)).*, t3);
                        cv = @splat(-cbuf[111]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 15 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 15 * VW)).*, t0);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[6]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 6 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 6 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 5 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 5 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[86]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 6 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 6 * VW)).*, t0);
                        cv = @splat(-cbuf[87]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 7 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 7 * VW)).*, t1);
                        cv = @splat(-cbuf[88]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 8 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 8 * VW)).*, t2);
                        cv = @splat(-cbuf[89]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 9 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 9 * VW)).*, t3);
                        cv = @splat(-cbuf[90]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 10 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 10 * VW)).*, t0);
                        cv = @splat(-cbuf[91]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 11 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 11 * VW)).*, t1);
                        cv = @splat(-cbuf[92]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 12 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 12 * VW)).*, t2);
                        cv = @splat(-cbuf[93]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 13 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 13 * VW)).*, t3);
                        cv = @splat(-cbuf[94]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 14 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 14 * VW)).*, t0);
                        cv = @splat(-cbuf[95]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 15 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 15 * VW)).*, t1);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[5]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 5 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 5 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 4 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 4 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[69]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 5 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 5 * VW)).*, t0);
                        cv = @splat(-cbuf[70]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 6 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 6 * VW)).*, t1);
                        cv = @splat(-cbuf[71]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 7 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 7 * VW)).*, t2);
                        cv = @splat(-cbuf[72]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 8 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 8 * VW)).*, t3);
                        cv = @splat(-cbuf[73]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 9 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 9 * VW)).*, t0);
                        cv = @splat(-cbuf[74]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 10 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 10 * VW)).*, t1);
                        cv = @splat(-cbuf[75]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 11 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 11 * VW)).*, t2);
                        cv = @splat(-cbuf[76]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 12 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 12 * VW)).*, t3);
                        cv = @splat(-cbuf[77]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 13 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 13 * VW)).*, t0);
                        cv = @splat(-cbuf[78]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 14 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 14 * VW)).*, t1);
                        cv = @splat(-cbuf[79]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 15 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 15 * VW)).*, t2);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[4]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 4 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 4 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 3 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 3 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[52]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 4 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 4 * VW)).*, t0);
                        cv = @splat(-cbuf[53]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 5 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 5 * VW)).*, t1);
                        cv = @splat(-cbuf[54]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 6 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 6 * VW)).*, t2);
                        cv = @splat(-cbuf[55]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 7 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 7 * VW)).*, t3);
                        cv = @splat(-cbuf[56]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 8 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 8 * VW)).*, t0);
                        cv = @splat(-cbuf[57]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 9 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 9 * VW)).*, t1);
                        cv = @splat(-cbuf[58]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 10 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 10 * VW)).*, t2);
                        cv = @splat(-cbuf[59]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 11 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 11 * VW)).*, t3);
                        cv = @splat(-cbuf[60]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 12 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 12 * VW)).*, t0);
                        cv = @splat(-cbuf[61]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 13 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 13 * VW)).*, t1);
                        cv = @splat(-cbuf[62]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 14 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 14 * VW)).*, t2);
                        cv = @splat(-cbuf[63]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 15 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 15 * VW)).*, t3);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[3]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 3 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 3 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 2 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 2 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[35]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 3 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 3 * VW)).*, t0);
                        cv = @splat(-cbuf[36]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 4 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 4 * VW)).*, t1);
                        cv = @splat(-cbuf[37]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 5 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 5 * VW)).*, t2);
                        cv = @splat(-cbuf[38]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 6 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 6 * VW)).*, t3);
                        cv = @splat(-cbuf[39]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 7 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 7 * VW)).*, t0);
                        cv = @splat(-cbuf[40]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 8 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 8 * VW)).*, t1);
                        cv = @splat(-cbuf[41]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 9 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 9 * VW)).*, t2);
                        cv = @splat(-cbuf[42]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 10 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 10 * VW)).*, t3);
                        cv = @splat(-cbuf[43]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 11 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 11 * VW)).*, t0);
                        cv = @splat(-cbuf[44]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 12 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 12 * VW)).*, t1);
                        cv = @splat(-cbuf[45]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 13 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 13 * VW)).*, t2);
                        cv = @splat(-cbuf[46]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 14 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 14 * VW)).*, t3);
                        cv = @splat(-cbuf[47]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 15 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 15 * VW)).*, t0);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[2]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 2 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 2 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 1 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 1 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[18]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 2 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 2 * VW)).*, t0);
                        cv = @splat(-cbuf[19]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 3 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 3 * VW)).*, t1);
                        cv = @splat(-cbuf[20]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 4 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 4 * VW)).*, t2);
                        cv = @splat(-cbuf[21]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 5 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 5 * VW)).*, t3);
                        cv = @splat(-cbuf[22]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 6 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 6 * VW)).*, t0);
                        cv = @splat(-cbuf[23]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 7 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 7 * VW)).*, t1);
                        cv = @splat(-cbuf[24]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 8 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 8 * VW)).*, t2);
                        cv = @splat(-cbuf[25]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 9 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 9 * VW)).*, t3);
                        cv = @splat(-cbuf[26]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 10 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 10 * VW)).*, t0);
                        cv = @splat(-cbuf[27]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 11 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 11 * VW)).*, t1);
                        cv = @splat(-cbuf[28]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 12 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 12 * VW)).*, t2);
                        cv = @splat(-cbuf[29]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 13 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 13 * VW)).*, t3);
                        cv = @splat(-cbuf[30]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 14 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 14 * VW)).*, t0);
                        cv = @splat(-cbuf[31]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 15 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 15 * VW)).*, t1);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[1]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 1 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 1 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 0 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 0 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[1]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 1 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 1 * VW)).*, t0);
                        cv = @splat(-cbuf[2]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 2 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 2 * VW)).*, t1);
                        cv = @splat(-cbuf[3]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 3 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 3 * VW)).*, t2);
                        cv = @splat(-cbuf[4]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 4 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 4 * VW)).*, t3);
                        cv = @splat(-cbuf[5]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 5 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 5 * VW)).*, t0);
                        cv = @splat(-cbuf[6]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 6 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 6 * VW)).*, t1);
                        cv = @splat(-cbuf[7]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 7 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 7 * VW)).*, t2);
                        cv = @splat(-cbuf[8]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 8 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 8 * VW)).*, t3);
                        cv = @splat(-cbuf[9]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 9 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 9 * VW)).*, t0);
                        cv = @splat(-cbuf[10]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 10 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 10 * VW)).*, t1);
                        cv = @splat(-cbuf[11]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 11 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 11 * VW)).*, t2);
                        cv = @splat(-cbuf[12]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 12 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 12 * VW)).*, t3);
                        cv = @splat(-cbuf[13]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 13 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 13 * VW)).*, t0);
                        cv = @splat(-cbuf[14]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 14 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 14 * VW)).*, t1);
                        cv = @splat(-cbuf[15]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 15 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 15 * VW)).*, t2);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[0]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 0 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 0 * VW)).* = t0;
                    }
                } else {
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 0 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 0 * VW)).*;
                        const s1: Vec = z;
                        const s2: Vec = z;
                        const s3: Vec = z;
                        const t1: Vec = z;
                        const t2: Vec = z;
                        const t3: Vec = z;
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[0]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 0 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 0 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 1 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 1 * VW)).*;
                        const s1: Vec = z;
                        const s2: Vec = z;
                        const s3: Vec = z;
                        const t1: Vec = z;
                        const t2: Vec = z;
                        const t3: Vec = z;
                        cv = @splat(-cbuf[16]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 0 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 0 * VW)).*, t0);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[1]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 1 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 1 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 2 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 2 * VW)).*;
                        var s1: Vec = z;
                        const s2: Vec = z;
                        const s3: Vec = z;
                        var t1: Vec = z;
                        const t2: Vec = z;
                        const t3: Vec = z;
                        cv = @splat(-cbuf[32]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 0 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 0 * VW)).*, t0);
                        cv = @splat(-cbuf[33]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 1 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 1 * VW)).*, t1);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[2]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 2 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 2 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 3 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 3 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        const s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        const t3: Vec = z;
                        cv = @splat(-cbuf[48]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 0 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 0 * VW)).*, t0);
                        cv = @splat(-cbuf[49]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 1 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 1 * VW)).*, t1);
                        cv = @splat(-cbuf[50]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 2 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 2 * VW)).*, t2);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[3]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 3 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 3 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 4 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 4 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[64]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 0 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 0 * VW)).*, t0);
                        cv = @splat(-cbuf[65]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 1 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 1 * VW)).*, t1);
                        cv = @splat(-cbuf[66]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 2 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 2 * VW)).*, t2);
                        cv = @splat(-cbuf[67]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 3 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 3 * VW)).*, t3);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[4]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 4 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 4 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 5 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 5 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[80]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 0 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 0 * VW)).*, t0);
                        cv = @splat(-cbuf[81]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 1 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 1 * VW)).*, t1);
                        cv = @splat(-cbuf[82]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 2 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 2 * VW)).*, t2);
                        cv = @splat(-cbuf[83]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 3 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 3 * VW)).*, t3);
                        cv = @splat(-cbuf[84]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 4 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 4 * VW)).*, t0);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[5]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 5 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 5 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 6 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 6 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[96]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 0 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 0 * VW)).*, t0);
                        cv = @splat(-cbuf[97]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 1 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 1 * VW)).*, t1);
                        cv = @splat(-cbuf[98]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 2 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 2 * VW)).*, t2);
                        cv = @splat(-cbuf[99]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 3 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 3 * VW)).*, t3);
                        cv = @splat(-cbuf[100]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 4 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 4 * VW)).*, t0);
                        cv = @splat(-cbuf[101]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 5 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 5 * VW)).*, t1);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[6]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 6 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 6 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 7 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 7 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[112]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 0 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 0 * VW)).*, t0);
                        cv = @splat(-cbuf[113]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 1 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 1 * VW)).*, t1);
                        cv = @splat(-cbuf[114]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 2 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 2 * VW)).*, t2);
                        cv = @splat(-cbuf[115]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 3 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 3 * VW)).*, t3);
                        cv = @splat(-cbuf[116]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 4 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 4 * VW)).*, t0);
                        cv = @splat(-cbuf[117]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 5 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 5 * VW)).*, t1);
                        cv = @splat(-cbuf[118]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 6 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 6 * VW)).*, t2);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[7]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 7 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 7 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 8 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 8 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[128]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 0 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 0 * VW)).*, t0);
                        cv = @splat(-cbuf[129]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 1 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 1 * VW)).*, t1);
                        cv = @splat(-cbuf[130]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 2 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 2 * VW)).*, t2);
                        cv = @splat(-cbuf[131]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 3 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 3 * VW)).*, t3);
                        cv = @splat(-cbuf[132]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 4 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 4 * VW)).*, t0);
                        cv = @splat(-cbuf[133]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 5 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 5 * VW)).*, t1);
                        cv = @splat(-cbuf[134]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 6 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 6 * VW)).*, t2);
                        cv = @splat(-cbuf[135]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 7 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 7 * VW)).*, t3);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[8]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 8 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 8 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 9 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 9 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[144]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 0 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 0 * VW)).*, t0);
                        cv = @splat(-cbuf[145]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 1 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 1 * VW)).*, t1);
                        cv = @splat(-cbuf[146]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 2 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 2 * VW)).*, t2);
                        cv = @splat(-cbuf[147]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 3 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 3 * VW)).*, t3);
                        cv = @splat(-cbuf[148]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 4 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 4 * VW)).*, t0);
                        cv = @splat(-cbuf[149]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 5 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 5 * VW)).*, t1);
                        cv = @splat(-cbuf[150]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 6 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 6 * VW)).*, t2);
                        cv = @splat(-cbuf[151]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 7 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 7 * VW)).*, t3);
                        cv = @splat(-cbuf[152]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 8 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 8 * VW)).*, t0);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[9]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 9 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 9 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 10 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 10 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[160]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 0 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 0 * VW)).*, t0);
                        cv = @splat(-cbuf[161]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 1 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 1 * VW)).*, t1);
                        cv = @splat(-cbuf[162]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 2 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 2 * VW)).*, t2);
                        cv = @splat(-cbuf[163]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 3 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 3 * VW)).*, t3);
                        cv = @splat(-cbuf[164]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 4 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 4 * VW)).*, t0);
                        cv = @splat(-cbuf[165]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 5 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 5 * VW)).*, t1);
                        cv = @splat(-cbuf[166]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 6 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 6 * VW)).*, t2);
                        cv = @splat(-cbuf[167]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 7 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 7 * VW)).*, t3);
                        cv = @splat(-cbuf[168]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 8 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 8 * VW)).*, t0);
                        cv = @splat(-cbuf[169]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 9 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 9 * VW)).*, t1);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[10]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 10 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 10 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 11 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 11 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[176]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 0 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 0 * VW)).*, t0);
                        cv = @splat(-cbuf[177]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 1 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 1 * VW)).*, t1);
                        cv = @splat(-cbuf[178]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 2 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 2 * VW)).*, t2);
                        cv = @splat(-cbuf[179]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 3 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 3 * VW)).*, t3);
                        cv = @splat(-cbuf[180]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 4 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 4 * VW)).*, t0);
                        cv = @splat(-cbuf[181]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 5 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 5 * VW)).*, t1);
                        cv = @splat(-cbuf[182]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 6 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 6 * VW)).*, t2);
                        cv = @splat(-cbuf[183]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 7 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 7 * VW)).*, t3);
                        cv = @splat(-cbuf[184]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 8 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 8 * VW)).*, t0);
                        cv = @splat(-cbuf[185]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 9 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 9 * VW)).*, t1);
                        cv = @splat(-cbuf[186]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 10 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 10 * VW)).*, t2);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[11]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 11 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 11 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 12 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 12 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[192]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 0 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 0 * VW)).*, t0);
                        cv = @splat(-cbuf[193]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 1 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 1 * VW)).*, t1);
                        cv = @splat(-cbuf[194]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 2 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 2 * VW)).*, t2);
                        cv = @splat(-cbuf[195]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 3 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 3 * VW)).*, t3);
                        cv = @splat(-cbuf[196]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 4 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 4 * VW)).*, t0);
                        cv = @splat(-cbuf[197]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 5 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 5 * VW)).*, t1);
                        cv = @splat(-cbuf[198]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 6 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 6 * VW)).*, t2);
                        cv = @splat(-cbuf[199]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 7 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 7 * VW)).*, t3);
                        cv = @splat(-cbuf[200]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 8 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 8 * VW)).*, t0);
                        cv = @splat(-cbuf[201]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 9 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 9 * VW)).*, t1);
                        cv = @splat(-cbuf[202]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 10 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 10 * VW)).*, t2);
                        cv = @splat(-cbuf[203]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 11 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 11 * VW)).*, t3);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[12]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 12 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 12 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 13 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 13 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[208]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 0 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 0 * VW)).*, t0);
                        cv = @splat(-cbuf[209]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 1 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 1 * VW)).*, t1);
                        cv = @splat(-cbuf[210]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 2 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 2 * VW)).*, t2);
                        cv = @splat(-cbuf[211]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 3 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 3 * VW)).*, t3);
                        cv = @splat(-cbuf[212]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 4 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 4 * VW)).*, t0);
                        cv = @splat(-cbuf[213]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 5 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 5 * VW)).*, t1);
                        cv = @splat(-cbuf[214]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 6 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 6 * VW)).*, t2);
                        cv = @splat(-cbuf[215]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 7 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 7 * VW)).*, t3);
                        cv = @splat(-cbuf[216]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 8 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 8 * VW)).*, t0);
                        cv = @splat(-cbuf[217]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 9 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 9 * VW)).*, t1);
                        cv = @splat(-cbuf[218]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 10 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 10 * VW)).*, t2);
                        cv = @splat(-cbuf[219]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 11 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 11 * VW)).*, t3);
                        cv = @splat(-cbuf[220]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 12 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 12 * VW)).*, t0);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[13]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 13 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 13 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 14 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 14 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[224]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 0 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 0 * VW)).*, t0);
                        cv = @splat(-cbuf[225]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 1 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 1 * VW)).*, t1);
                        cv = @splat(-cbuf[226]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 2 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 2 * VW)).*, t2);
                        cv = @splat(-cbuf[227]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 3 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 3 * VW)).*, t3);
                        cv = @splat(-cbuf[228]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 4 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 4 * VW)).*, t0);
                        cv = @splat(-cbuf[229]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 5 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 5 * VW)).*, t1);
                        cv = @splat(-cbuf[230]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 6 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 6 * VW)).*, t2);
                        cv = @splat(-cbuf[231]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 7 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 7 * VW)).*, t3);
                        cv = @splat(-cbuf[232]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 8 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 8 * VW)).*, t0);
                        cv = @splat(-cbuf[233]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 9 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 9 * VW)).*, t1);
                        cv = @splat(-cbuf[234]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 10 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 10 * VW)).*, t2);
                        cv = @splat(-cbuf[235]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 11 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 11 * VW)).*, t3);
                        cv = @splat(-cbuf[236]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 12 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 12 * VW)).*, t0);
                        cv = @splat(-cbuf[237]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 13 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 13 * VW)).*, t1);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[14]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 14 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 14 * VW)).* = t0;
                    }
                    {
                        var s0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + 15 * VW)).*;
                        var t0: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 15 * VW)).*;
                        var s1: Vec = z;
                        var s2: Vec = z;
                        var s3: Vec = z;
                        var t1: Vec = z;
                        var t2: Vec = z;
                        var t3: Vec = z;
                        cv = @splat(-cbuf[240]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 0 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 0 * VW)).*, t0);
                        cv = @splat(-cbuf[241]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 1 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 1 * VW)).*, t1);
                        cv = @splat(-cbuf[242]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 2 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 2 * VW)).*, t2);
                        cv = @splat(-cbuf[243]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 3 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 3 * VW)).*, t3);
                        cv = @splat(-cbuf[244]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 4 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 4 * VW)).*, t0);
                        cv = @splat(-cbuf[245]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 5 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 5 * VW)).*, t1);
                        cv = @splat(-cbuf[246]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 6 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 6 * VW)).*, t2);
                        cv = @splat(-cbuf[247]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 7 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 7 * VW)).*, t3);
                        cv = @splat(-cbuf[248]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 8 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 8 * VW)).*, t0);
                        cv = @splat(-cbuf[249]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 9 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 9 * VW)).*, t1);
                        cv = @splat(-cbuf[250]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 10 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 10 * VW)).*, t2);
                        cv = @splat(-cbuf[251]);
                        s3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 11 * VW)).*, s3);
                        t3 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 11 * VW)).*, t3);
                        cv = @splat(-cbuf[252]);
                        s0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 12 * VW)).*, s0);
                        t0 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 12 * VW)).*, t0);
                        cv = @splat(-cbuf[253]);
                        s1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 13 * VW)).*, s1);
                        t1 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 13 * VW)).*, t1);
                        cv = @splat(-cbuf[254]);
                        s2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + 14 * VW)).*, s2);
                        t2 = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + BUFB + 14 * VW)).*, t2);
                        s0 = (s0 + s1) + (s2 + s3);
                        t0 = (t0 + t1) + (t2 + t3);
                        iv = @splat(invdiag[15]);
                        s0 = s0 * iv;
                        t0 = t0 * iv;
                        @as(*align(1) Vec, @ptrCast(xbuf + 15 * VW)).* = s0;
                        @as(*align(1) Vec, @ptrCast(xbuf + BUFB + 15 * VW)).* = t0;
                    }
                }
                chunk = 0;
                while (chunk < chunks) : (chunk += 1) {
                    const off = chunk * VW;
                    if (comptime VW == 4) {
                        transposeSq(Real, VW, @ptrCast(xbuf + off * VW), VW, @ptrCast(x + r * ldx + c0 + off), ldx);
                        transposeSq(Real, VW, @ptrCast(xbuf + BUFB + off * VW), VW, @ptrCast(x + (r + VW) * ldx + c0 + off), ldx);
                    } else {
                        transposeSq(Real, VW, @ptrCast(xbuf + off * VW), VW, @ptrCast(x + r * ldx + c0 + off), ldx);
                        transposeSq(Real, VW, @ptrCast(xbuf + BUFB + off * VW), VW, @ptrCast(x + (r + VW) * ldx + c0 + off), ldx);
                    }
                }
            }
            while (r < m) : (r += 1) {
                const xrow = x + r * ldx + c0;
                if (!upper) {
                    var cc2: usize = 16;
                    while (cc2 > 0) {
                        cc2 -= 1;
                        const c = cc2;
                        var s = xrow[c];
                        var q: usize = c + 1;
                        while (q < 16) : (q += 1) {
                            s = ops.sub(s, ops.mul(cbuf[c * 16 + q], xrow[q]));
                        }
                        s = ops.mul(s, invdiag[c]);
                        xrow[c] = s;
                    }
                } else {
                    cc = 0;
                    while (cc < 16) : (cc += 1) {
                        var s = xrow[cc];
                        var q: usize = 0;
                        while (q < cc) : (q += 1) {
                            s = ops.sub(s, ops.mul(cbuf[cc * 16 + q], xrow[q]));
                        }
                        s = ops.mul(s, invdiag[cc]);
                        xrow[cc] = s;
                    }
                }
            }
        }

        fn trsmRightFixed16Cplx(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            x: [*]Real,
            ldx: usize,
            m: usize,
            c0: usize,
            upper: bool,
            scratch: [*]Real,
        ) void {
            @setEvalBranchQuota(200000);
            const R = BaseReal;
            const VW = tri_right_vw;
            const Vec = @Vector(VW, R);
            const sr: [*]R = @ptrCast(@alignCast(scratch));
            const cbR = sr + 64 * VW;
            const cbI = cbR + 256;
            const invR = cbI + 256;
            const invI = invR + 16;
            var cc: usize = 0;
            while (cc < 16) : (cc += 1) {
                if (!upper) {
                    var q: usize = cc + 1;
                    while (q < 16) : (q += 1) {
                        const v = triElem(trans, .non_unit, a, lda, c0 + q, c0 + cc);
                        cbR[cc * 16 + q] = v.re;
                        cbI[cc * 16 + q] = v.im;
                    }
                } else {
                    var q: usize = 0;
                    while (q < cc) : (q += 1) {
                        const v = triElem(trans, .non_unit, a, lda, c0 + q, c0 + cc);
                        cbR[cc * 16 + q] = v.re;
                        cbI[cc * 16 + q] = v.im;
                    }
                }
                if (diag == .unit) {
                    invR[cc] = 1;
                    invI[cc] = 0;
                } else {
                    const d = triElem(trans, .non_unit, a, lda, c0 + cc, c0 + cc);
                    const rp = complexRecipParts(d.re, d.im);
                    invR[cc] = rp[0];
                    invI[cc] = rp[1];
                }
            }
            var r: usize = 0;
            while (r + 2 * VW <= m) : (r += 2 * VW) {
                inline for (0..VW) |l| {
                    const rowptrA = x + (r + l) * ldx + c0;
                    const rowptrB = x + (r + VW + l) * ldx + c0;
                    var c: usize = 0;
                    while (c < 16) : (c += 1) {
                        const va = rowptrA[c];
                        sr[c * VW + l] = va.re;
                        sr[16 * VW + c * VW + l] = va.im;
                        const vb = rowptrB[c];
                        sr[32 * VW + c * VW + l] = vb.re;
                        sr[48 * VW + c * VW + l] = vb.im;
                    }
                }
                var ncv: Vec = undefined;
                var cv: Vec = undefined;
                var nicv: Vec = undefined;
                var xRA: Vec = undefined;
                var xIA: Vec = undefined;
                var xRB: Vec = undefined;
                var xIB: Vec = undefined;
                var pr: Vec = undefined;
                var piv: Vec = undefined;
                if (!upper) {
                    {
                        const sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 15 * VW)).*;
                        const sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 15 * VW)).*;
                        const sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 15 * VW)).*;
                        const sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 15 * VW)).*;
                        pr = @splat(invR[15]);
                        piv = @splat(invI[15]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 15 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 15 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 15 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 15 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 14 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 14 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 14 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 14 * VW)).*;
                        ncv = @splat(-cbR[239]);
                        cv = @splat(cbI[239]);
                        nicv = @splat(-cbI[239]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 15 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 15 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 15 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 15 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[14]);
                        piv = @splat(invI[14]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 14 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 14 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 14 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 14 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 13 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 13 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 13 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 13 * VW)).*;
                        ncv = @splat(-cbR[222]);
                        cv = @splat(cbI[222]);
                        nicv = @splat(-cbI[222]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 14 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 14 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 14 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 14 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[223]);
                        cv = @splat(cbI[223]);
                        nicv = @splat(-cbI[223]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 15 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 15 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 15 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 15 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[13]);
                        piv = @splat(invI[13]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 13 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 13 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 13 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 13 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 12 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 12 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 12 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 12 * VW)).*;
                        ncv = @splat(-cbR[205]);
                        cv = @splat(cbI[205]);
                        nicv = @splat(-cbI[205]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 13 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 13 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 13 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 13 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[206]);
                        cv = @splat(cbI[206]);
                        nicv = @splat(-cbI[206]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 14 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 14 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 14 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 14 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[207]);
                        cv = @splat(cbI[207]);
                        nicv = @splat(-cbI[207]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 15 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 15 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 15 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 15 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[12]);
                        piv = @splat(invI[12]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 12 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 12 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 12 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 12 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 11 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 11 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 11 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 11 * VW)).*;
                        ncv = @splat(-cbR[188]);
                        cv = @splat(cbI[188]);
                        nicv = @splat(-cbI[188]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 12 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 12 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 12 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 12 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[189]);
                        cv = @splat(cbI[189]);
                        nicv = @splat(-cbI[189]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 13 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 13 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 13 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 13 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[190]);
                        cv = @splat(cbI[190]);
                        nicv = @splat(-cbI[190]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 14 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 14 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 14 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 14 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[191]);
                        cv = @splat(cbI[191]);
                        nicv = @splat(-cbI[191]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 15 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 15 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 15 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 15 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[11]);
                        piv = @splat(invI[11]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 11 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 11 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 11 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 11 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 10 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 10 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 10 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 10 * VW)).*;
                        ncv = @splat(-cbR[171]);
                        cv = @splat(cbI[171]);
                        nicv = @splat(-cbI[171]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 11 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 11 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 11 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 11 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[172]);
                        cv = @splat(cbI[172]);
                        nicv = @splat(-cbI[172]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 12 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 12 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 12 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 12 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[173]);
                        cv = @splat(cbI[173]);
                        nicv = @splat(-cbI[173]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 13 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 13 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 13 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 13 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[174]);
                        cv = @splat(cbI[174]);
                        nicv = @splat(-cbI[174]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 14 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 14 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 14 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 14 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[175]);
                        cv = @splat(cbI[175]);
                        nicv = @splat(-cbI[175]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 15 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 15 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 15 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 15 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[10]);
                        piv = @splat(invI[10]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 10 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 10 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 10 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 10 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 9 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 9 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 9 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 9 * VW)).*;
                        ncv = @splat(-cbR[154]);
                        cv = @splat(cbI[154]);
                        nicv = @splat(-cbI[154]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 10 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 10 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 10 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 10 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[155]);
                        cv = @splat(cbI[155]);
                        nicv = @splat(-cbI[155]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 11 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 11 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 11 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 11 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[156]);
                        cv = @splat(cbI[156]);
                        nicv = @splat(-cbI[156]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 12 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 12 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 12 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 12 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[157]);
                        cv = @splat(cbI[157]);
                        nicv = @splat(-cbI[157]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 13 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 13 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 13 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 13 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[158]);
                        cv = @splat(cbI[158]);
                        nicv = @splat(-cbI[158]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 14 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 14 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 14 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 14 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[159]);
                        cv = @splat(cbI[159]);
                        nicv = @splat(-cbI[159]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 15 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 15 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 15 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 15 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[9]);
                        piv = @splat(invI[9]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 9 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 9 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 9 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 9 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 8 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 8 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 8 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 8 * VW)).*;
                        ncv = @splat(-cbR[137]);
                        cv = @splat(cbI[137]);
                        nicv = @splat(-cbI[137]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 9 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 9 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 9 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 9 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[138]);
                        cv = @splat(cbI[138]);
                        nicv = @splat(-cbI[138]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 10 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 10 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 10 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 10 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[139]);
                        cv = @splat(cbI[139]);
                        nicv = @splat(-cbI[139]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 11 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 11 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 11 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 11 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[140]);
                        cv = @splat(cbI[140]);
                        nicv = @splat(-cbI[140]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 12 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 12 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 12 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 12 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[141]);
                        cv = @splat(cbI[141]);
                        nicv = @splat(-cbI[141]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 13 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 13 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 13 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 13 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[142]);
                        cv = @splat(cbI[142]);
                        nicv = @splat(-cbI[142]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 14 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 14 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 14 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 14 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[143]);
                        cv = @splat(cbI[143]);
                        nicv = @splat(-cbI[143]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 15 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 15 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 15 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 15 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[8]);
                        piv = @splat(invI[8]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 8 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 8 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 8 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 8 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 7 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 7 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 7 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 7 * VW)).*;
                        ncv = @splat(-cbR[120]);
                        cv = @splat(cbI[120]);
                        nicv = @splat(-cbI[120]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 8 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 8 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 8 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 8 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[121]);
                        cv = @splat(cbI[121]);
                        nicv = @splat(-cbI[121]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 9 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 9 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 9 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 9 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[122]);
                        cv = @splat(cbI[122]);
                        nicv = @splat(-cbI[122]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 10 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 10 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 10 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 10 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[123]);
                        cv = @splat(cbI[123]);
                        nicv = @splat(-cbI[123]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 11 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 11 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 11 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 11 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[124]);
                        cv = @splat(cbI[124]);
                        nicv = @splat(-cbI[124]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 12 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 12 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 12 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 12 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[125]);
                        cv = @splat(cbI[125]);
                        nicv = @splat(-cbI[125]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 13 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 13 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 13 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 13 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[126]);
                        cv = @splat(cbI[126]);
                        nicv = @splat(-cbI[126]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 14 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 14 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 14 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 14 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[127]);
                        cv = @splat(cbI[127]);
                        nicv = @splat(-cbI[127]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 15 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 15 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 15 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 15 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[7]);
                        piv = @splat(invI[7]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 7 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 7 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 7 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 7 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 6 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 6 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 6 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 6 * VW)).*;
                        ncv = @splat(-cbR[103]);
                        cv = @splat(cbI[103]);
                        nicv = @splat(-cbI[103]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 7 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 7 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 7 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 7 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[104]);
                        cv = @splat(cbI[104]);
                        nicv = @splat(-cbI[104]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 8 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 8 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 8 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 8 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[105]);
                        cv = @splat(cbI[105]);
                        nicv = @splat(-cbI[105]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 9 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 9 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 9 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 9 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[106]);
                        cv = @splat(cbI[106]);
                        nicv = @splat(-cbI[106]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 10 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 10 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 10 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 10 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[107]);
                        cv = @splat(cbI[107]);
                        nicv = @splat(-cbI[107]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 11 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 11 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 11 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 11 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[108]);
                        cv = @splat(cbI[108]);
                        nicv = @splat(-cbI[108]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 12 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 12 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 12 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 12 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[109]);
                        cv = @splat(cbI[109]);
                        nicv = @splat(-cbI[109]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 13 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 13 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 13 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 13 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[110]);
                        cv = @splat(cbI[110]);
                        nicv = @splat(-cbI[110]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 14 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 14 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 14 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 14 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[111]);
                        cv = @splat(cbI[111]);
                        nicv = @splat(-cbI[111]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 15 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 15 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 15 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 15 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[6]);
                        piv = @splat(invI[6]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 6 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 6 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 6 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 6 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 5 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 5 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 5 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 5 * VW)).*;
                        ncv = @splat(-cbR[86]);
                        cv = @splat(cbI[86]);
                        nicv = @splat(-cbI[86]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 6 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 6 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 6 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 6 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[87]);
                        cv = @splat(cbI[87]);
                        nicv = @splat(-cbI[87]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 7 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 7 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 7 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 7 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[88]);
                        cv = @splat(cbI[88]);
                        nicv = @splat(-cbI[88]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 8 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 8 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 8 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 8 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[89]);
                        cv = @splat(cbI[89]);
                        nicv = @splat(-cbI[89]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 9 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 9 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 9 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 9 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[90]);
                        cv = @splat(cbI[90]);
                        nicv = @splat(-cbI[90]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 10 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 10 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 10 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 10 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[91]);
                        cv = @splat(cbI[91]);
                        nicv = @splat(-cbI[91]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 11 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 11 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 11 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 11 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[92]);
                        cv = @splat(cbI[92]);
                        nicv = @splat(-cbI[92]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 12 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 12 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 12 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 12 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[93]);
                        cv = @splat(cbI[93]);
                        nicv = @splat(-cbI[93]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 13 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 13 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 13 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 13 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[94]);
                        cv = @splat(cbI[94]);
                        nicv = @splat(-cbI[94]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 14 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 14 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 14 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 14 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[95]);
                        cv = @splat(cbI[95]);
                        nicv = @splat(-cbI[95]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 15 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 15 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 15 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 15 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[5]);
                        piv = @splat(invI[5]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 5 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 5 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 5 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 5 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 4 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 4 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 4 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 4 * VW)).*;
                        ncv = @splat(-cbR[69]);
                        cv = @splat(cbI[69]);
                        nicv = @splat(-cbI[69]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 5 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 5 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 5 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 5 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[70]);
                        cv = @splat(cbI[70]);
                        nicv = @splat(-cbI[70]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 6 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 6 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 6 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 6 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[71]);
                        cv = @splat(cbI[71]);
                        nicv = @splat(-cbI[71]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 7 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 7 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 7 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 7 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[72]);
                        cv = @splat(cbI[72]);
                        nicv = @splat(-cbI[72]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 8 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 8 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 8 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 8 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[73]);
                        cv = @splat(cbI[73]);
                        nicv = @splat(-cbI[73]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 9 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 9 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 9 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 9 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[74]);
                        cv = @splat(cbI[74]);
                        nicv = @splat(-cbI[74]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 10 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 10 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 10 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 10 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[75]);
                        cv = @splat(cbI[75]);
                        nicv = @splat(-cbI[75]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 11 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 11 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 11 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 11 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[76]);
                        cv = @splat(cbI[76]);
                        nicv = @splat(-cbI[76]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 12 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 12 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 12 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 12 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[77]);
                        cv = @splat(cbI[77]);
                        nicv = @splat(-cbI[77]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 13 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 13 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 13 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 13 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[78]);
                        cv = @splat(cbI[78]);
                        nicv = @splat(-cbI[78]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 14 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 14 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 14 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 14 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[79]);
                        cv = @splat(cbI[79]);
                        nicv = @splat(-cbI[79]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 15 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 15 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 15 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 15 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[4]);
                        piv = @splat(invI[4]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 4 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 4 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 4 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 4 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 3 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 3 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 3 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 3 * VW)).*;
                        ncv = @splat(-cbR[52]);
                        cv = @splat(cbI[52]);
                        nicv = @splat(-cbI[52]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 4 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 4 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 4 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 4 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[53]);
                        cv = @splat(cbI[53]);
                        nicv = @splat(-cbI[53]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 5 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 5 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 5 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 5 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[54]);
                        cv = @splat(cbI[54]);
                        nicv = @splat(-cbI[54]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 6 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 6 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 6 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 6 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[55]);
                        cv = @splat(cbI[55]);
                        nicv = @splat(-cbI[55]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 7 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 7 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 7 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 7 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[56]);
                        cv = @splat(cbI[56]);
                        nicv = @splat(-cbI[56]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 8 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 8 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 8 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 8 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[57]);
                        cv = @splat(cbI[57]);
                        nicv = @splat(-cbI[57]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 9 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 9 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 9 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 9 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[58]);
                        cv = @splat(cbI[58]);
                        nicv = @splat(-cbI[58]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 10 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 10 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 10 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 10 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[59]);
                        cv = @splat(cbI[59]);
                        nicv = @splat(-cbI[59]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 11 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 11 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 11 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 11 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[60]);
                        cv = @splat(cbI[60]);
                        nicv = @splat(-cbI[60]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 12 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 12 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 12 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 12 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[61]);
                        cv = @splat(cbI[61]);
                        nicv = @splat(-cbI[61]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 13 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 13 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 13 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 13 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[62]);
                        cv = @splat(cbI[62]);
                        nicv = @splat(-cbI[62]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 14 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 14 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 14 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 14 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[63]);
                        cv = @splat(cbI[63]);
                        nicv = @splat(-cbI[63]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 15 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 15 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 15 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 15 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[3]);
                        piv = @splat(invI[3]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 3 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 3 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 3 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 3 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 2 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 2 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 2 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 2 * VW)).*;
                        ncv = @splat(-cbR[35]);
                        cv = @splat(cbI[35]);
                        nicv = @splat(-cbI[35]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 3 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 3 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 3 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 3 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[36]);
                        cv = @splat(cbI[36]);
                        nicv = @splat(-cbI[36]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 4 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 4 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 4 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 4 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[37]);
                        cv = @splat(cbI[37]);
                        nicv = @splat(-cbI[37]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 5 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 5 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 5 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 5 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[38]);
                        cv = @splat(cbI[38]);
                        nicv = @splat(-cbI[38]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 6 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 6 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 6 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 6 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[39]);
                        cv = @splat(cbI[39]);
                        nicv = @splat(-cbI[39]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 7 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 7 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 7 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 7 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[40]);
                        cv = @splat(cbI[40]);
                        nicv = @splat(-cbI[40]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 8 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 8 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 8 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 8 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[41]);
                        cv = @splat(cbI[41]);
                        nicv = @splat(-cbI[41]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 9 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 9 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 9 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 9 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[42]);
                        cv = @splat(cbI[42]);
                        nicv = @splat(-cbI[42]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 10 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 10 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 10 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 10 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[43]);
                        cv = @splat(cbI[43]);
                        nicv = @splat(-cbI[43]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 11 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 11 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 11 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 11 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[44]);
                        cv = @splat(cbI[44]);
                        nicv = @splat(-cbI[44]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 12 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 12 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 12 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 12 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[45]);
                        cv = @splat(cbI[45]);
                        nicv = @splat(-cbI[45]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 13 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 13 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 13 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 13 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[46]);
                        cv = @splat(cbI[46]);
                        nicv = @splat(-cbI[46]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 14 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 14 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 14 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 14 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[47]);
                        cv = @splat(cbI[47]);
                        nicv = @splat(-cbI[47]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 15 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 15 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 15 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 15 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[2]);
                        piv = @splat(invI[2]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 2 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 2 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 2 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 2 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 1 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 1 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 1 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 1 * VW)).*;
                        ncv = @splat(-cbR[18]);
                        cv = @splat(cbI[18]);
                        nicv = @splat(-cbI[18]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 2 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 2 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 2 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 2 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[19]);
                        cv = @splat(cbI[19]);
                        nicv = @splat(-cbI[19]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 3 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 3 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 3 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 3 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[20]);
                        cv = @splat(cbI[20]);
                        nicv = @splat(-cbI[20]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 4 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 4 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 4 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 4 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[21]);
                        cv = @splat(cbI[21]);
                        nicv = @splat(-cbI[21]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 5 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 5 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 5 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 5 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[22]);
                        cv = @splat(cbI[22]);
                        nicv = @splat(-cbI[22]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 6 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 6 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 6 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 6 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[23]);
                        cv = @splat(cbI[23]);
                        nicv = @splat(-cbI[23]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 7 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 7 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 7 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 7 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[24]);
                        cv = @splat(cbI[24]);
                        nicv = @splat(-cbI[24]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 8 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 8 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 8 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 8 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[25]);
                        cv = @splat(cbI[25]);
                        nicv = @splat(-cbI[25]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 9 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 9 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 9 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 9 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[26]);
                        cv = @splat(cbI[26]);
                        nicv = @splat(-cbI[26]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 10 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 10 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 10 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 10 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[27]);
                        cv = @splat(cbI[27]);
                        nicv = @splat(-cbI[27]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 11 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 11 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 11 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 11 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[28]);
                        cv = @splat(cbI[28]);
                        nicv = @splat(-cbI[28]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 12 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 12 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 12 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 12 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[29]);
                        cv = @splat(cbI[29]);
                        nicv = @splat(-cbI[29]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 13 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 13 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 13 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 13 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[30]);
                        cv = @splat(cbI[30]);
                        nicv = @splat(-cbI[30]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 14 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 14 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 14 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 14 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[31]);
                        cv = @splat(cbI[31]);
                        nicv = @splat(-cbI[31]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 15 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 15 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 15 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 15 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[1]);
                        piv = @splat(invI[1]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 1 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 1 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 1 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 1 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 0 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 0 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 0 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 0 * VW)).*;
                        ncv = @splat(-cbR[1]);
                        cv = @splat(cbI[1]);
                        nicv = @splat(-cbI[1]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 1 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 1 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 1 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 1 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[2]);
                        cv = @splat(cbI[2]);
                        nicv = @splat(-cbI[2]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 2 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 2 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 2 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 2 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[3]);
                        cv = @splat(cbI[3]);
                        nicv = @splat(-cbI[3]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 3 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 3 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 3 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 3 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[4]);
                        cv = @splat(cbI[4]);
                        nicv = @splat(-cbI[4]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 4 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 4 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 4 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 4 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[5]);
                        cv = @splat(cbI[5]);
                        nicv = @splat(-cbI[5]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 5 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 5 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 5 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 5 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[6]);
                        cv = @splat(cbI[6]);
                        nicv = @splat(-cbI[6]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 6 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 6 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 6 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 6 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[7]);
                        cv = @splat(cbI[7]);
                        nicv = @splat(-cbI[7]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 7 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 7 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 7 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 7 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[8]);
                        cv = @splat(cbI[8]);
                        nicv = @splat(-cbI[8]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 8 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 8 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 8 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 8 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[9]);
                        cv = @splat(cbI[9]);
                        nicv = @splat(-cbI[9]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 9 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 9 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 9 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 9 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[10]);
                        cv = @splat(cbI[10]);
                        nicv = @splat(-cbI[10]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 10 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 10 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 10 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 10 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[11]);
                        cv = @splat(cbI[11]);
                        nicv = @splat(-cbI[11]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 11 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 11 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 11 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 11 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[12]);
                        cv = @splat(cbI[12]);
                        nicv = @splat(-cbI[12]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 12 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 12 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 12 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 12 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[13]);
                        cv = @splat(cbI[13]);
                        nicv = @splat(-cbI[13]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 13 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 13 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 13 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 13 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[14]);
                        cv = @splat(cbI[14]);
                        nicv = @splat(-cbI[14]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 14 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 14 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 14 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 14 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[15]);
                        cv = @splat(cbI[15]);
                        nicv = @splat(-cbI[15]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 15 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 15 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 15 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 15 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[0]);
                        piv = @splat(invI[0]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 0 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 0 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 0 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 0 * VW)).* = nIB;
                    }
                } else {
                    {
                        const sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 0 * VW)).*;
                        const sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 0 * VW)).*;
                        const sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 0 * VW)).*;
                        const sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 0 * VW)).*;
                        pr = @splat(invR[0]);
                        piv = @splat(invI[0]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 0 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 0 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 0 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 0 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 1 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 1 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 1 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 1 * VW)).*;
                        ncv = @splat(-cbR[16]);
                        cv = @splat(cbI[16]);
                        nicv = @splat(-cbI[16]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 0 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 0 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 0 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 0 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[1]);
                        piv = @splat(invI[1]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 1 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 1 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 1 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 1 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 2 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 2 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 2 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 2 * VW)).*;
                        ncv = @splat(-cbR[32]);
                        cv = @splat(cbI[32]);
                        nicv = @splat(-cbI[32]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 0 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 0 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 0 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 0 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[33]);
                        cv = @splat(cbI[33]);
                        nicv = @splat(-cbI[33]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 1 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 1 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 1 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 1 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[2]);
                        piv = @splat(invI[2]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 2 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 2 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 2 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 2 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 3 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 3 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 3 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 3 * VW)).*;
                        ncv = @splat(-cbR[48]);
                        cv = @splat(cbI[48]);
                        nicv = @splat(-cbI[48]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 0 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 0 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 0 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 0 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[49]);
                        cv = @splat(cbI[49]);
                        nicv = @splat(-cbI[49]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 1 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 1 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 1 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 1 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[50]);
                        cv = @splat(cbI[50]);
                        nicv = @splat(-cbI[50]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 2 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 2 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 2 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 2 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[3]);
                        piv = @splat(invI[3]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 3 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 3 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 3 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 3 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 4 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 4 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 4 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 4 * VW)).*;
                        ncv = @splat(-cbR[64]);
                        cv = @splat(cbI[64]);
                        nicv = @splat(-cbI[64]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 0 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 0 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 0 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 0 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[65]);
                        cv = @splat(cbI[65]);
                        nicv = @splat(-cbI[65]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 1 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 1 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 1 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 1 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[66]);
                        cv = @splat(cbI[66]);
                        nicv = @splat(-cbI[66]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 2 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 2 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 2 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 2 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[67]);
                        cv = @splat(cbI[67]);
                        nicv = @splat(-cbI[67]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 3 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 3 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 3 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 3 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[4]);
                        piv = @splat(invI[4]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 4 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 4 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 4 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 4 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 5 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 5 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 5 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 5 * VW)).*;
                        ncv = @splat(-cbR[80]);
                        cv = @splat(cbI[80]);
                        nicv = @splat(-cbI[80]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 0 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 0 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 0 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 0 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[81]);
                        cv = @splat(cbI[81]);
                        nicv = @splat(-cbI[81]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 1 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 1 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 1 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 1 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[82]);
                        cv = @splat(cbI[82]);
                        nicv = @splat(-cbI[82]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 2 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 2 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 2 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 2 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[83]);
                        cv = @splat(cbI[83]);
                        nicv = @splat(-cbI[83]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 3 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 3 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 3 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 3 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[84]);
                        cv = @splat(cbI[84]);
                        nicv = @splat(-cbI[84]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 4 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 4 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 4 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 4 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[5]);
                        piv = @splat(invI[5]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 5 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 5 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 5 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 5 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 6 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 6 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 6 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 6 * VW)).*;
                        ncv = @splat(-cbR[96]);
                        cv = @splat(cbI[96]);
                        nicv = @splat(-cbI[96]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 0 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 0 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 0 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 0 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[97]);
                        cv = @splat(cbI[97]);
                        nicv = @splat(-cbI[97]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 1 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 1 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 1 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 1 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[98]);
                        cv = @splat(cbI[98]);
                        nicv = @splat(-cbI[98]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 2 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 2 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 2 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 2 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[99]);
                        cv = @splat(cbI[99]);
                        nicv = @splat(-cbI[99]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 3 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 3 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 3 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 3 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[100]);
                        cv = @splat(cbI[100]);
                        nicv = @splat(-cbI[100]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 4 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 4 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 4 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 4 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[101]);
                        cv = @splat(cbI[101]);
                        nicv = @splat(-cbI[101]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 5 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 5 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 5 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 5 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[6]);
                        piv = @splat(invI[6]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 6 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 6 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 6 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 6 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 7 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 7 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 7 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 7 * VW)).*;
                        ncv = @splat(-cbR[112]);
                        cv = @splat(cbI[112]);
                        nicv = @splat(-cbI[112]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 0 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 0 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 0 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 0 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[113]);
                        cv = @splat(cbI[113]);
                        nicv = @splat(-cbI[113]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 1 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 1 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 1 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 1 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[114]);
                        cv = @splat(cbI[114]);
                        nicv = @splat(-cbI[114]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 2 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 2 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 2 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 2 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[115]);
                        cv = @splat(cbI[115]);
                        nicv = @splat(-cbI[115]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 3 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 3 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 3 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 3 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[116]);
                        cv = @splat(cbI[116]);
                        nicv = @splat(-cbI[116]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 4 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 4 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 4 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 4 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[117]);
                        cv = @splat(cbI[117]);
                        nicv = @splat(-cbI[117]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 5 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 5 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 5 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 5 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[118]);
                        cv = @splat(cbI[118]);
                        nicv = @splat(-cbI[118]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 6 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 6 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 6 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 6 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[7]);
                        piv = @splat(invI[7]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 7 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 7 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 7 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 7 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 8 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 8 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 8 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 8 * VW)).*;
                        ncv = @splat(-cbR[128]);
                        cv = @splat(cbI[128]);
                        nicv = @splat(-cbI[128]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 0 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 0 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 0 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 0 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[129]);
                        cv = @splat(cbI[129]);
                        nicv = @splat(-cbI[129]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 1 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 1 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 1 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 1 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[130]);
                        cv = @splat(cbI[130]);
                        nicv = @splat(-cbI[130]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 2 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 2 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 2 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 2 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[131]);
                        cv = @splat(cbI[131]);
                        nicv = @splat(-cbI[131]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 3 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 3 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 3 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 3 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[132]);
                        cv = @splat(cbI[132]);
                        nicv = @splat(-cbI[132]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 4 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 4 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 4 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 4 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[133]);
                        cv = @splat(cbI[133]);
                        nicv = @splat(-cbI[133]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 5 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 5 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 5 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 5 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[134]);
                        cv = @splat(cbI[134]);
                        nicv = @splat(-cbI[134]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 6 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 6 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 6 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 6 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[135]);
                        cv = @splat(cbI[135]);
                        nicv = @splat(-cbI[135]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 7 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 7 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 7 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 7 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[8]);
                        piv = @splat(invI[8]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 8 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 8 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 8 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 8 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 9 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 9 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 9 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 9 * VW)).*;
                        ncv = @splat(-cbR[144]);
                        cv = @splat(cbI[144]);
                        nicv = @splat(-cbI[144]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 0 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 0 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 0 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 0 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[145]);
                        cv = @splat(cbI[145]);
                        nicv = @splat(-cbI[145]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 1 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 1 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 1 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 1 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[146]);
                        cv = @splat(cbI[146]);
                        nicv = @splat(-cbI[146]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 2 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 2 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 2 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 2 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[147]);
                        cv = @splat(cbI[147]);
                        nicv = @splat(-cbI[147]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 3 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 3 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 3 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 3 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[148]);
                        cv = @splat(cbI[148]);
                        nicv = @splat(-cbI[148]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 4 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 4 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 4 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 4 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[149]);
                        cv = @splat(cbI[149]);
                        nicv = @splat(-cbI[149]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 5 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 5 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 5 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 5 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[150]);
                        cv = @splat(cbI[150]);
                        nicv = @splat(-cbI[150]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 6 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 6 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 6 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 6 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[151]);
                        cv = @splat(cbI[151]);
                        nicv = @splat(-cbI[151]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 7 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 7 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 7 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 7 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[152]);
                        cv = @splat(cbI[152]);
                        nicv = @splat(-cbI[152]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 8 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 8 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 8 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 8 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[9]);
                        piv = @splat(invI[9]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 9 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 9 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 9 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 9 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 10 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 10 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 10 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 10 * VW)).*;
                        ncv = @splat(-cbR[160]);
                        cv = @splat(cbI[160]);
                        nicv = @splat(-cbI[160]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 0 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 0 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 0 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 0 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[161]);
                        cv = @splat(cbI[161]);
                        nicv = @splat(-cbI[161]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 1 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 1 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 1 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 1 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[162]);
                        cv = @splat(cbI[162]);
                        nicv = @splat(-cbI[162]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 2 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 2 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 2 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 2 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[163]);
                        cv = @splat(cbI[163]);
                        nicv = @splat(-cbI[163]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 3 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 3 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 3 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 3 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[164]);
                        cv = @splat(cbI[164]);
                        nicv = @splat(-cbI[164]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 4 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 4 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 4 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 4 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[165]);
                        cv = @splat(cbI[165]);
                        nicv = @splat(-cbI[165]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 5 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 5 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 5 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 5 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[166]);
                        cv = @splat(cbI[166]);
                        nicv = @splat(-cbI[166]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 6 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 6 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 6 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 6 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[167]);
                        cv = @splat(cbI[167]);
                        nicv = @splat(-cbI[167]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 7 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 7 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 7 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 7 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[168]);
                        cv = @splat(cbI[168]);
                        nicv = @splat(-cbI[168]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 8 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 8 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 8 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 8 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[169]);
                        cv = @splat(cbI[169]);
                        nicv = @splat(-cbI[169]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 9 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 9 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 9 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 9 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[10]);
                        piv = @splat(invI[10]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 10 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 10 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 10 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 10 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 11 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 11 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 11 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 11 * VW)).*;
                        ncv = @splat(-cbR[176]);
                        cv = @splat(cbI[176]);
                        nicv = @splat(-cbI[176]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 0 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 0 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 0 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 0 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[177]);
                        cv = @splat(cbI[177]);
                        nicv = @splat(-cbI[177]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 1 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 1 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 1 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 1 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[178]);
                        cv = @splat(cbI[178]);
                        nicv = @splat(-cbI[178]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 2 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 2 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 2 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 2 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[179]);
                        cv = @splat(cbI[179]);
                        nicv = @splat(-cbI[179]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 3 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 3 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 3 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 3 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[180]);
                        cv = @splat(cbI[180]);
                        nicv = @splat(-cbI[180]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 4 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 4 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 4 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 4 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[181]);
                        cv = @splat(cbI[181]);
                        nicv = @splat(-cbI[181]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 5 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 5 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 5 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 5 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[182]);
                        cv = @splat(cbI[182]);
                        nicv = @splat(-cbI[182]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 6 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 6 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 6 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 6 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[183]);
                        cv = @splat(cbI[183]);
                        nicv = @splat(-cbI[183]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 7 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 7 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 7 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 7 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[184]);
                        cv = @splat(cbI[184]);
                        nicv = @splat(-cbI[184]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 8 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 8 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 8 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 8 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[185]);
                        cv = @splat(cbI[185]);
                        nicv = @splat(-cbI[185]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 9 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 9 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 9 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 9 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[186]);
                        cv = @splat(cbI[186]);
                        nicv = @splat(-cbI[186]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 10 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 10 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 10 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 10 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[11]);
                        piv = @splat(invI[11]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 11 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 11 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 11 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 11 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 12 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 12 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 12 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 12 * VW)).*;
                        ncv = @splat(-cbR[192]);
                        cv = @splat(cbI[192]);
                        nicv = @splat(-cbI[192]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 0 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 0 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 0 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 0 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[193]);
                        cv = @splat(cbI[193]);
                        nicv = @splat(-cbI[193]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 1 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 1 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 1 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 1 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[194]);
                        cv = @splat(cbI[194]);
                        nicv = @splat(-cbI[194]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 2 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 2 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 2 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 2 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[195]);
                        cv = @splat(cbI[195]);
                        nicv = @splat(-cbI[195]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 3 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 3 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 3 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 3 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[196]);
                        cv = @splat(cbI[196]);
                        nicv = @splat(-cbI[196]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 4 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 4 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 4 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 4 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[197]);
                        cv = @splat(cbI[197]);
                        nicv = @splat(-cbI[197]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 5 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 5 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 5 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 5 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[198]);
                        cv = @splat(cbI[198]);
                        nicv = @splat(-cbI[198]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 6 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 6 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 6 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 6 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[199]);
                        cv = @splat(cbI[199]);
                        nicv = @splat(-cbI[199]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 7 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 7 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 7 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 7 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[200]);
                        cv = @splat(cbI[200]);
                        nicv = @splat(-cbI[200]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 8 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 8 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 8 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 8 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[201]);
                        cv = @splat(cbI[201]);
                        nicv = @splat(-cbI[201]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 9 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 9 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 9 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 9 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[202]);
                        cv = @splat(cbI[202]);
                        nicv = @splat(-cbI[202]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 10 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 10 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 10 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 10 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[203]);
                        cv = @splat(cbI[203]);
                        nicv = @splat(-cbI[203]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 11 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 11 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 11 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 11 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[12]);
                        piv = @splat(invI[12]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 12 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 12 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 12 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 12 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 13 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 13 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 13 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 13 * VW)).*;
                        ncv = @splat(-cbR[208]);
                        cv = @splat(cbI[208]);
                        nicv = @splat(-cbI[208]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 0 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 0 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 0 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 0 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[209]);
                        cv = @splat(cbI[209]);
                        nicv = @splat(-cbI[209]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 1 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 1 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 1 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 1 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[210]);
                        cv = @splat(cbI[210]);
                        nicv = @splat(-cbI[210]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 2 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 2 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 2 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 2 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[211]);
                        cv = @splat(cbI[211]);
                        nicv = @splat(-cbI[211]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 3 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 3 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 3 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 3 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[212]);
                        cv = @splat(cbI[212]);
                        nicv = @splat(-cbI[212]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 4 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 4 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 4 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 4 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[213]);
                        cv = @splat(cbI[213]);
                        nicv = @splat(-cbI[213]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 5 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 5 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 5 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 5 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[214]);
                        cv = @splat(cbI[214]);
                        nicv = @splat(-cbI[214]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 6 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 6 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 6 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 6 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[215]);
                        cv = @splat(cbI[215]);
                        nicv = @splat(-cbI[215]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 7 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 7 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 7 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 7 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[216]);
                        cv = @splat(cbI[216]);
                        nicv = @splat(-cbI[216]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 8 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 8 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 8 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 8 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[217]);
                        cv = @splat(cbI[217]);
                        nicv = @splat(-cbI[217]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 9 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 9 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 9 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 9 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[218]);
                        cv = @splat(cbI[218]);
                        nicv = @splat(-cbI[218]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 10 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 10 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 10 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 10 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[219]);
                        cv = @splat(cbI[219]);
                        nicv = @splat(-cbI[219]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 11 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 11 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 11 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 11 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[220]);
                        cv = @splat(cbI[220]);
                        nicv = @splat(-cbI[220]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 12 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 12 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 12 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 12 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[13]);
                        piv = @splat(invI[13]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 13 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 13 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 13 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 13 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 14 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 14 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 14 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 14 * VW)).*;
                        ncv = @splat(-cbR[224]);
                        cv = @splat(cbI[224]);
                        nicv = @splat(-cbI[224]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 0 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 0 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 0 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 0 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[225]);
                        cv = @splat(cbI[225]);
                        nicv = @splat(-cbI[225]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 1 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 1 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 1 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 1 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[226]);
                        cv = @splat(cbI[226]);
                        nicv = @splat(-cbI[226]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 2 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 2 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 2 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 2 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[227]);
                        cv = @splat(cbI[227]);
                        nicv = @splat(-cbI[227]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 3 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 3 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 3 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 3 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[228]);
                        cv = @splat(cbI[228]);
                        nicv = @splat(-cbI[228]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 4 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 4 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 4 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 4 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[229]);
                        cv = @splat(cbI[229]);
                        nicv = @splat(-cbI[229]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 5 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 5 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 5 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 5 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[230]);
                        cv = @splat(cbI[230]);
                        nicv = @splat(-cbI[230]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 6 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 6 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 6 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 6 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[231]);
                        cv = @splat(cbI[231]);
                        nicv = @splat(-cbI[231]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 7 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 7 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 7 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 7 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[232]);
                        cv = @splat(cbI[232]);
                        nicv = @splat(-cbI[232]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 8 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 8 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 8 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 8 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[233]);
                        cv = @splat(cbI[233]);
                        nicv = @splat(-cbI[233]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 9 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 9 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 9 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 9 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[234]);
                        cv = @splat(cbI[234]);
                        nicv = @splat(-cbI[234]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 10 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 10 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 10 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 10 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[235]);
                        cv = @splat(cbI[235]);
                        nicv = @splat(-cbI[235]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 11 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 11 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 11 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 11 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[236]);
                        cv = @splat(cbI[236]);
                        nicv = @splat(-cbI[236]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 12 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 12 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 12 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 12 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[237]);
                        cv = @splat(cbI[237]);
                        nicv = @splat(-cbI[237]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 13 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 13 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 13 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 13 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[14]);
                        piv = @splat(invI[14]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 14 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 14 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 14 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 14 * VW)).* = nIB;
                    }
                    {
                        var sRA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 15 * VW)).*;
                        var sIA: Vec = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 15 * VW)).*;
                        var sRB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 15 * VW)).*;
                        var sIB: Vec = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 15 * VW)).*;
                        ncv = @splat(-cbR[240]);
                        cv = @splat(cbI[240]);
                        nicv = @splat(-cbI[240]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 0 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 0 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 0 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 0 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[241]);
                        cv = @splat(cbI[241]);
                        nicv = @splat(-cbI[241]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 1 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 1 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 1 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 1 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[242]);
                        cv = @splat(cbI[242]);
                        nicv = @splat(-cbI[242]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 2 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 2 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 2 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 2 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[243]);
                        cv = @splat(cbI[243]);
                        nicv = @splat(-cbI[243]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 3 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 3 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 3 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 3 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[244]);
                        cv = @splat(cbI[244]);
                        nicv = @splat(-cbI[244]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 4 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 4 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 4 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 4 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[245]);
                        cv = @splat(cbI[245]);
                        nicv = @splat(-cbI[245]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 5 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 5 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 5 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 5 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[246]);
                        cv = @splat(cbI[246]);
                        nicv = @splat(-cbI[246]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 6 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 6 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 6 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 6 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[247]);
                        cv = @splat(cbI[247]);
                        nicv = @splat(-cbI[247]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 7 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 7 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 7 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 7 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[248]);
                        cv = @splat(cbI[248]);
                        nicv = @splat(-cbI[248]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 8 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 8 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 8 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 8 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[249]);
                        cv = @splat(cbI[249]);
                        nicv = @splat(-cbI[249]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 9 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 9 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 9 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 9 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[250]);
                        cv = @splat(cbI[250]);
                        nicv = @splat(-cbI[250]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 10 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 10 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 10 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 10 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[251]);
                        cv = @splat(cbI[251]);
                        nicv = @splat(-cbI[251]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 11 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 11 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 11 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 11 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[252]);
                        cv = @splat(cbI[252]);
                        nicv = @splat(-cbI[252]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 12 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 12 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 12 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 12 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[253]);
                        cv = @splat(cbI[253]);
                        nicv = @splat(-cbI[253]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 13 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 13 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 13 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 13 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        ncv = @splat(-cbR[254]);
                        cv = @splat(cbI[254]);
                        nicv = @splat(-cbI[254]);
                        xRA = @as(*align(1) const Vec, @ptrCast(sr + 0 * VW + 14 * VW)).*;
                        xIA = @as(*align(1) const Vec, @ptrCast(sr + 16 * VW + 14 * VW)).*;
                        xRB = @as(*align(1) const Vec, @ptrCast(sr + 32 * VW + 14 * VW)).*;
                        xIB = @as(*align(1) const Vec, @ptrCast(sr + 48 * VW + 14 * VW)).*;
                        sRA = fma(Vec, ncv, xRA, sRA);
                        sRB = fma(Vec, ncv, xRB, sRB);
                        sIA = fma(Vec, ncv, xIA, sIA);
                        sIB = fma(Vec, ncv, xIB, sIB);
                        sRA = fma(Vec, cv, xIA, sRA);
                        sRB = fma(Vec, cv, xIB, sRB);
                        sIA = fma(Vec, nicv, xRA, sIA);
                        sIB = fma(Vec, nicv, xRB, sIB);
                        pr = @splat(invR[15]);
                        piv = @splat(invI[15]);
                        const nRA: Vec = pr * sRA + piv * sIA;
                        const nIA: Vec = pr * sIA - piv * sRA;
                        const nRB: Vec = pr * sRB + piv * sIB;
                        const nIB: Vec = pr * sIB - piv * sRB;
                        @as(*align(1) Vec, @ptrCast(sr + 0 * VW + 15 * VW)).* = nRA;
                        @as(*align(1) Vec, @ptrCast(sr + 16 * VW + 15 * VW)).* = nIA;
                        @as(*align(1) Vec, @ptrCast(sr + 32 * VW + 15 * VW)).* = nRB;
                        @as(*align(1) Vec, @ptrCast(sr + 48 * VW + 15 * VW)).* = nIB;
                    }
                }
                inline for (0..VW) |l| {
                    const rowoutA = x + (r + l) * ldx + c0;
                    const rowoutB = x + (r + VW + l) * ldx + c0;
                    var c: usize = 0;
                    while (c < 16) : (c += 1) {
                        rowoutA[c] = .{ .re = sr[c * VW + l], .im = sr[16 * VW + c * VW + l] };
                        rowoutB[c] = .{ .re = sr[32 * VW + c * VW + l], .im = sr[48 * VW + c * VW + l] };
                    }
                }
            }
            while (r < m) : (r += 1) {
                const xrow = x + r * ldx + c0;
                if (!upper) {
                    var cc2: usize = 16;
                    while (cc2 > 0) {
                        cc2 -= 1;
                        const c = cc2;
                        var s = xrow[c];
                        var q: usize = c + 1;
                        while (q < 16) : (q += 1) {
                            const coeff: Real = .{ .re = cbR[c * 16 + q], .im = cbI[c * 16 + q] };
                            s = ops.sub(s, ops.mul(coeff, xrow[q]));
                        }
                        const prr = invR[c];
                        const prs = invI[c];
                        // Read both parts first: assigning a struct literal to `s` writes
                        // `s.re` before `.im` is evaluated.
                        const sre = s.re;
                        const sim = s.im;
                        s = .{ .re = prr * sre + prs * sim, .im = prr * sim - prs * sre };
                        xrow[c] = s;
                    }
                } else {
                    cc = 0;
                    while (cc < 16) : (cc += 1) {
                        var s = xrow[cc];
                        var q: usize = 0;
                        while (q < cc) : (q += 1) {
                            const coeff: Real = .{ .re = cbR[cc * 16 + q], .im = cbI[cc * 16 + q] };
                            s = ops.sub(s, ops.mul(coeff, xrow[q]));
                        }
                        const prr = invR[cc];
                        const prs = invI[cc];
                        // Read both parts first: assigning a struct literal to `s` writes
                        // `s.re` before `.im` is evaluated.
                        const sre = s.re;
                        const sim = s.im;
                        s = .{ .re = prr * sre + prs * sim, .im = prr * sim - prs * sre };
                        xrow[cc] = s;
                    }
                }
            }
        }

        fn trsmRightDiagTail(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            x: [*]Real,
            ldx: usize,
            r0: usize,
            m: usize,
            c0: usize,
            jb: usize,
            upper: bool,
        ) void {
            var r: usize = r0;
            while (r < m) : (r += 1) {
                const xrow = x + r * ldx + c0;
                if (!upper) {
                    var cc: usize = jb;
                    while (cc > 0) {
                        cc -= 1;
                        const c = cc;
                        var s = xrow[c];
                        var q: usize = c + 1;
                        while (q < jb) : (q += 1) {
                            const coeff = triElem(trans, diag, a, lda, c0 + q, c0 + c);
                            s = ops.sub(s, ops.mul(coeff, xrow[q]));
                        }
                        if (diag == .non_unit) {
                            const d = triElem(trans, diag, a, lda, c0 + c, c0 + c);
                            s = ops.div(s, d);
                        }
                        xrow[c] = s;
                    }
                } else {
                    var c: usize = 0;
                    while (c < jb) : (c += 1) {
                        var s = xrow[c];
                        var q: usize = 0;
                        while (q < c) : (q += 1) {
                            const coeff = triElem(trans, diag, a, lda, c0 + q, c0 + c);
                            s = ops.sub(s, ops.mul(coeff, xrow[q]));
                        }
                        if (diag == .non_unit) {
                            const d = triElem(trans, diag, a, lda, c0 + c, c0 + c);
                            s = ops.div(s, d);
                        }
                        xrow[c] = s;
                    }
                }
            }
        }

        fn trsmRightDiagReal(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            x: [*]Real,
            ldx: usize,
            m: usize,
            c0: usize,
            jb: usize,
            upper: bool,
            scratch: [*]Real,
        ) void {
            const VW = tri_right_vw;
            const VecT = @Vector(VW, Real);
            const zero: VecT = @splat(@as(Real, 0));
            const xbuf = scratch;
            const cbuf = scratch + jb * VW;
            if (!upper) {
                var cc: usize = 0;
                while (cc < jb) : (cc += 1) {
                    const colbase = cbuf + cc * jb;
                    if (diag == .non_unit) {
                        colbase[cc] = triElem(trans, .non_unit, a, lda, c0 + cc, c0 + cc);
                    }
                    var q: usize = cc + 1;
                    while (q < jb) : (q += 1) {
                        colbase[q] = triElem(trans, .non_unit, a, lda, c0 + q, c0 + cc);
                    }
                }
            } else {
                var cc: usize = 0;
                while (cc < jb) : (cc += 1) {
                    const colbase = cbuf + cc * jb;
                    var q: usize = 0;
                    while (q < cc) : (q += 1) {
                        colbase[q] = triElem(trans, .non_unit, a, lda, c0 + q, c0 + cc);
                    }
                    if (diag == .non_unit) {
                        colbase[cc] = triElem(trans, .non_unit, a, lda, c0 + cc, c0 + cc);
                    }
                }
            }
            var r: usize = 0;
            while (r + VW <= m) : (r += VW) {
                var l: usize = 0;
                while (l < VW) : (l += 1) {
                    const rowptr = x + (r + l) * ldx + c0;
                    var c: usize = 0;
                    while (c < jb) : (c += 1) {
                        xbuf[c * VW + l] = rowptr[c];
                    }
                }
                if (!upper) {
                    var cc2: usize = jb;
                    while (cc2 > 0) {
                        cc2 -= 1;
                        const cc = cc2;
                        const colbase = cbuf + cc * jb;
                        var s0: VecT = @as(*align(1) const VecT, @ptrCast(xbuf + cc * VW)).*;
                        var s1: VecT = zero;
                        var s2: VecT = zero;
                        var s3: VecT = zero;
                        var q: usize = cc + 1;
                        while (q + 4 <= jb) : (q += 4) {
                            s0 = fma(VecT, @splat(-colbase[q]), @as(*align(1) const VecT, @ptrCast(xbuf + q * VW)).*, s0);
                            s1 = fma(VecT, @splat(-colbase[q + 1]), @as(*align(1) const VecT, @ptrCast(xbuf + (q + 1) * VW)).*, s1);
                            s2 = fma(VecT, @splat(-colbase[q + 2]), @as(*align(1) const VecT, @ptrCast(xbuf + (q + 2) * VW)).*, s2);
                            s3 = fma(VecT, @splat(-colbase[q + 3]), @as(*align(1) const VecT, @ptrCast(xbuf + (q + 3) * VW)).*, s3);
                        }
                        while (q < jb) : (q += 1) {
                            s0 = fma(VecT, @splat(-colbase[q]), @as(*align(1) const VecT, @ptrCast(xbuf + q * VW)).*, s0);
                        }
                        var sv: VecT = (s0 + s1) + (s2 + s3);
                        if (diag == .non_unit) {
                            sv = sv / @as(VecT, @splat(colbase[cc]));
                        }
                        @as(*align(1) VecT, @ptrCast(xbuf + cc * VW)).* = sv;
                    }
                } else {
                    var cc: usize = 0;
                    while (cc < jb) : (cc += 1) {
                        const colbase = cbuf + cc * jb;
                        var s0: VecT = @as(*align(1) const VecT, @ptrCast(xbuf + cc * VW)).*;
                        var s1: VecT = zero;
                        var s2: VecT = zero;
                        var s3: VecT = zero;
                        var q: usize = 0;
                        while (q + 4 <= cc) : (q += 4) {
                            s0 = fma(VecT, @splat(-colbase[q]), @as(*align(1) const VecT, @ptrCast(xbuf + q * VW)).*, s0);
                            s1 = fma(VecT, @splat(-colbase[q + 1]), @as(*align(1) const VecT, @ptrCast(xbuf + (q + 1) * VW)).*, s1);
                            s2 = fma(VecT, @splat(-colbase[q + 2]), @as(*align(1) const VecT, @ptrCast(xbuf + (q + 2) * VW)).*, s2);
                            s3 = fma(VecT, @splat(-colbase[q + 3]), @as(*align(1) const VecT, @ptrCast(xbuf + (q + 3) * VW)).*, s3);
                        }
                        while (q < cc) : (q += 1) {
                            s0 = fma(VecT, @splat(-colbase[q]), @as(*align(1) const VecT, @ptrCast(xbuf + q * VW)).*, s0);
                        }
                        var sv: VecT = (s0 + s1) + (s2 + s3);
                        if (diag == .non_unit) {
                            sv = sv / @as(VecT, @splat(colbase[cc]));
                        }
                        @as(*align(1) VecT, @ptrCast(xbuf + cc * VW)).* = sv;
                    }
                }
                l = 0;
                while (l < VW) : (l += 1) {
                    const rowout = x + (r + l) * ldx + c0;
                    var c: usize = 0;
                    while (c < jb) : (c += 1) {
                        rowout[c] = xbuf[c * VW + l];
                    }
                }
            }
            trsmRightDiagTail(trans, diag, a, lda, x, ldx, r, m, c0, jb, upper);
        }

        fn trsmRightDiagCplx(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            x: [*]Real,
            ldx: usize,
            m: usize,
            c0: usize,
            jb: usize,
            upper: bool,
            scratch: [*]Real,
        ) void {
            const R = BaseReal;
            const VW = tri_right_vw;
            const VecT = @Vector(VW, R);
            const zero: VecT = @splat(@as(R, 0));
            const srp: [*]R = @ptrCast(@alignCast(scratch));
            const sip = srp + jb * VW;
            const cbR = srp + 2 * jb * VW;
            const cbI = cbR + jb * jb;
            if (!upper) {
                var cc: usize = 0;
                while (cc < jb) : (cc += 1) {
                    const colbase = cc * jb;
                    if (diag == .non_unit) {
                        const v = triElem(trans, .non_unit, a, lda, c0 + cc, c0 + cc);
                        cbR[colbase + cc] = v.re;
                        cbI[colbase + cc] = v.im;
                    }
                    var q: usize = cc + 1;
                    while (q < jb) : (q += 1) {
                        const v = triElem(trans, .non_unit, a, lda, c0 + q, c0 + cc);
                        cbR[colbase + q] = v.re;
                        cbI[colbase + q] = v.im;
                    }
                }
            } else {
                var cc: usize = 0;
                while (cc < jb) : (cc += 1) {
                    const colbase = cc * jb;
                    var q: usize = 0;
                    while (q < cc) : (q += 1) {
                        const v = triElem(trans, .non_unit, a, lda, c0 + q, c0 + cc);
                        cbR[colbase + q] = v.re;
                        cbI[colbase + q] = v.im;
                    }
                    if (diag == .non_unit) {
                        const v = triElem(trans, .non_unit, a, lda, c0 + cc, c0 + cc);
                        cbR[colbase + cc] = v.re;
                        cbI[colbase + cc] = v.im;
                    }
                }
            }
            var r: usize = 0;
            while (r + VW <= m) : (r += VW) {
                var l: usize = 0;
                while (l < VW) : (l += 1) {
                    const rowptr = x + (r + l) * ldx + c0;
                    var c: usize = 0;
                    while (c < jb) : (c += 1) {
                        const v = rowptr[c];
                        srp[c * VW + l] = v.re;
                        sip[c * VW + l] = v.im;
                    }
                }
                if (!upper) {
                    var cc2: usize = jb;
                    while (cc2 > 0) {
                        cc2 -= 1;
                        const cc = cc2;
                        const colbase = cc * jb;
                        var sR0: VecT = @as(*align(1) const VecT, @ptrCast(srp + cc * VW)).*;
                        var sI0: VecT = @as(*align(1) const VecT, @ptrCast(sip + cc * VW)).*;
                        var sR1: VecT = zero;
                        var sI1: VecT = zero;
                        var sR2: VecT = zero;
                        var sI2: VecT = zero;
                        var sR3: VecT = zero;
                        var sI3: VecT = zero;
                        var q: usize = cc + 1;
                        while (q + 4 <= jb) : (q += 4) {
                            inline for (0..4) |u| {
                                const qq = q + u;
                                const cr = cbR[colbase + qq];
                                const ci = cbI[colbase + qq];
                                const qrv: VecT = @as(*align(1) const VecT, @ptrCast(srp + qq * VW)).*;
                                const qi: VecT = @as(*align(1) const VecT, @ptrCast(sip + qq * VW)).*;
                                switch (u) {
                                    0 => {
                                        sR0 = fma(VecT, @splat(-cr), qrv, sR0);
                                        sI0 = fma(VecT, @splat(-cr), qi, sI0);
                                        sR0 = fma(VecT, @splat(ci), qi, sR0);
                                        sI0 = fma(VecT, @splat(-ci), qrv, sI0);
                                    },
                                    1 => {
                                        sR1 = fma(VecT, @splat(-cr), qrv, sR1);
                                        sI1 = fma(VecT, @splat(-cr), qi, sI1);
                                        sR1 = fma(VecT, @splat(ci), qi, sR1);
                                        sI1 = fma(VecT, @splat(-ci), qrv, sI1);
                                    },
                                    2 => {
                                        sR2 = fma(VecT, @splat(-cr), qrv, sR2);
                                        sI2 = fma(VecT, @splat(-cr), qi, sI2);
                                        sR2 = fma(VecT, @splat(ci), qi, sR2);
                                        sI2 = fma(VecT, @splat(-ci), qrv, sI2);
                                    },
                                    else => {
                                        sR3 = fma(VecT, @splat(-cr), qrv, sR3);
                                        sI3 = fma(VecT, @splat(-cr), qi, sI3);
                                        sR3 = fma(VecT, @splat(ci), qi, sR3);
                                        sI3 = fma(VecT, @splat(-ci), qrv, sI3);
                                    },
                                }
                            }
                        }
                        while (q < jb) : (q += 1) {
                            const cr = cbR[colbase + q];
                            const ci = cbI[colbase + q];
                            const qrv: VecT = @as(*align(1) const VecT, @ptrCast(srp + q * VW)).*;
                            const qi: VecT = @as(*align(1) const VecT, @ptrCast(sip + q * VW)).*;
                            sR0 = fma(VecT, @splat(-cr), qrv, sR0);
                            sI0 = fma(VecT, @splat(-cr), qi, sI0);
                            sR0 = fma(VecT, @splat(ci), qi, sR0);
                            sI0 = fma(VecT, @splat(-ci), qrv, sI0);
                        }
                        var sR: VecT = (sR0 + sR1) + (sR2 + sR3);
                        var sI: VecT = (sI0 + sI1) + (sI2 + sI3);
                        if (diag == .non_unit) {
                            const dr = cbR[colbase + cc];
                            const di = cbI[colbase + cc];
                            const rp = complexRecipParts(dr, di);
                            const pr = rp[0];
                            const pi = rp[1];
                            const nR = fma(VecT, @splat(pr), sR, @as(VecT, @splat(pi)) * sI);
                            const nI = @as(VecT, @splat(pr)) * sI - @as(VecT, @splat(pi)) * sR;
                            sR = nR;
                            sI = nI;
                        }
                        @as(*align(1) VecT, @ptrCast(srp + cc * VW)).* = sR;
                        @as(*align(1) VecT, @ptrCast(sip + cc * VW)).* = sI;
                    }
                } else {
                    var cc: usize = 0;
                    while (cc < jb) : (cc += 1) {
                        const colbase = cc * jb;
                        var sR0: VecT = @as(*align(1) const VecT, @ptrCast(srp + cc * VW)).*;
                        var sI0: VecT = @as(*align(1) const VecT, @ptrCast(sip + cc * VW)).*;
                        var sR1: VecT = zero;
                        var sI1: VecT = zero;
                        var sR2: VecT = zero;
                        var sI2: VecT = zero;
                        var sR3: VecT = zero;
                        var sI3: VecT = zero;
                        var q: usize = 0;
                        while (q + 4 <= cc) : (q += 4) {
                            inline for (0..4) |u| {
                                const qq = q + u;
                                const cr = cbR[colbase + qq];
                                const ci = cbI[colbase + qq];
                                const qrv: VecT = @as(*align(1) const VecT, @ptrCast(srp + qq * VW)).*;
                                const qi: VecT = @as(*align(1) const VecT, @ptrCast(sip + qq * VW)).*;
                                switch (u) {
                                    0 => {
                                        sR0 = fma(VecT, @splat(-cr), qrv, sR0);
                                        sI0 = fma(VecT, @splat(-cr), qi, sI0);
                                        sR0 = fma(VecT, @splat(ci), qi, sR0);
                                        sI0 = fma(VecT, @splat(-ci), qrv, sI0);
                                    },
                                    1 => {
                                        sR1 = fma(VecT, @splat(-cr), qrv, sR1);
                                        sI1 = fma(VecT, @splat(-cr), qi, sI1);
                                        sR1 = fma(VecT, @splat(ci), qi, sR1);
                                        sI1 = fma(VecT, @splat(-ci), qrv, sI1);
                                    },
                                    2 => {
                                        sR2 = fma(VecT, @splat(-cr), qrv, sR2);
                                        sI2 = fma(VecT, @splat(-cr), qi, sI2);
                                        sR2 = fma(VecT, @splat(ci), qi, sR2);
                                        sI2 = fma(VecT, @splat(-ci), qrv, sI2);
                                    },
                                    else => {
                                        sR3 = fma(VecT, @splat(-cr), qrv, sR3);
                                        sI3 = fma(VecT, @splat(-cr), qi, sI3);
                                        sR3 = fma(VecT, @splat(ci), qi, sR3);
                                        sI3 = fma(VecT, @splat(-ci), qrv, sI3);
                                    },
                                }
                            }
                        }
                        while (q < cc) : (q += 1) {
                            const cr = cbR[colbase + q];
                            const ci = cbI[colbase + q];
                            const qrv: VecT = @as(*align(1) const VecT, @ptrCast(srp + q * VW)).*;
                            const qi: VecT = @as(*align(1) const VecT, @ptrCast(sip + q * VW)).*;
                            sR0 = fma(VecT, @splat(-cr), qrv, sR0);
                            sI0 = fma(VecT, @splat(-cr), qi, sI0);
                            sR0 = fma(VecT, @splat(ci), qi, sR0);
                            sI0 = fma(VecT, @splat(-ci), qrv, sI0);
                        }
                        var sR: VecT = (sR0 + sR1) + (sR2 + sR3);
                        var sI: VecT = (sI0 + sI1) + (sI2 + sI3);
                        if (diag == .non_unit) {
                            const dr = cbR[colbase + cc];
                            const di = cbI[colbase + cc];
                            const rp = complexRecipParts(dr, di);
                            const pr = rp[0];
                            const pi = rp[1];
                            const nR = fma(VecT, @splat(pr), sR, @as(VecT, @splat(pi)) * sI);
                            const nI = @as(VecT, @splat(pr)) * sI - @as(VecT, @splat(pi)) * sR;
                            sR = nR;
                            sI = nI;
                        }
                        @as(*align(1) VecT, @ptrCast(srp + cc * VW)).* = sR;
                        @as(*align(1) VecT, @ptrCast(sip + cc * VW)).* = sI;
                    }
                }
                l = 0;
                while (l < VW) : (l += 1) {
                    const rowout = x + (r + l) * ldx + c0;
                    var c: usize = 0;
                    while (c < jb) : (c += 1) {
                        rowout[c] = .{ .re = srp[c * VW + l], .im = sip[c * VW + l] };
                    }
                }
            }
            trsmRightDiagTail(trans, diag, a, lda, x, ldx, r, m, c0, jb, upper);
        }

        // Specialized unit upper (forward substitution) diagonal solve that
        // unrolls the triangular reduction over a compile-time block width.
        fn trsmRightUpperUnitFixed(
            comptime JB: usize,
            a: [*]const Real,
            lda: usize,
            x: [*]Real,
            ldx: usize,
            m: usize,
            c0: usize,
            scratch: [*]Real,
        ) void {
            @setEvalBranchQuota(200000);
            const W = tri_right_vw;
            if (comptime JB % W != 0) @compileError("trsmRightUpperUnitFixed: JB must be a multiple of tri_right_vw");
            const Vec = @Vector(W, Real);
            const xbuf = scratch;
            const cbuf = scratch + 2 * JB * W;
            var cc: usize = 0;
            while (cc < JB) : (cc += 1) {
                var q: usize = 0;
                while (q < cc) : (q += 1) {
                    cbuf[cc * JB + q] = a[(c0 + q) * lda + c0 + cc];
                }
            }
            var r: usize = 0;
            while (r + 2 * W <= m) : (r += 2 * W) {
                inline for (0..JB / W) |chunk| {
                    const off = chunk * W;
                    transposeSq(Real, W, x + r * ldx + c0 + off, ldx, xbuf + off * W, W);
                    transposeSq(Real, W, x + (r + W) * ldx + c0 + off, ldx, xbuf + JB * W + off * W, W);
                }
                inline for (0..JB) |col| {
                    var s: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + col * W)).*;
                    var t: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + JB * W + col * W)).*;
                    inline for (0..col) |q| {
                        const cv: Vec = @splat(-cbuf[col * JB + q]);
                        s = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + q * W)).*, s);
                        t = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + JB * W + q * W)).*, t);
                    }
                    @as(*align(1) Vec, @ptrCast(xbuf + col * W)).* = s;
                    @as(*align(1) Vec, @ptrCast(xbuf + JB * W + col * W)).* = t;
                }
                inline for (0..JB / W) |chunk| {
                    const off = chunk * W;
                    transposeSq(Real, W, xbuf + off * W, W, x + r * ldx + c0 + off, ldx);
                    transposeSq(Real, W, xbuf + JB * W + off * W, W, x + (r + W) * ldx + c0 + off, ldx);
                }
            }
            while (r + W <= m) : (r += W) {
                inline for (0..JB / W) |chunk| {
                    const off = chunk * W;
                    transposeSq(Real, W, x + r * ldx + c0 + off, ldx, xbuf + off * W, W);
                }
                inline for (0..JB) |col| {
                    var s: Vec = @as(*align(1) const Vec, @ptrCast(xbuf + col * W)).*;
                    inline for (0..col) |q| {
                        const cv: Vec = @splat(-cbuf[col * JB + q]);
                        s = fma(Vec, cv, @as(*align(1) const Vec, @ptrCast(xbuf + q * W)).*, s);
                    }
                    @as(*align(1) Vec, @ptrCast(xbuf + col * W)).* = s;
                }
                inline for (0..JB / W) |chunk| {
                    const off = chunk * W;
                    transposeSq(Real, W, xbuf + off * W, W, x + r * ldx + c0 + off, ldx);
                }
            }
            while (r < m) : (r += 1) {
                const xrow = x + r * ldx + c0;
                var col: usize = 0;
                while (col < JB) : (col += 1) {
                    var s = xrow[col];
                    var q: usize = 0;
                    while (q < col) : (q += 1) {
                        s = @mulAdd(Real, -cbuf[col * JB + q], xrow[q], s);
                    }
                    xrow[col] = s;
                }
            }
        }

        fn trsmRightDiag(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            x: [*]Real,
            ldx: usize,
            m: usize,
            c0: usize,
            jb: usize,
            upper: bool,
            scratch: [*]Real,
        ) void {
            if (comptime use_simd) {
                if (trans == .no and diag == .unit and upper) {
                    // The unrolled kernel transposes whole tri_right_vw-wide
                    // tiles, so the block width must be a multiple of it.
                    if (comptime 16 % tri_right_vw == 0) {
                        if (jb == 16) {
                            trsmRightUpperUnitFixed(16, a, lda, x, ldx, m, c0, scratch);
                            return;
                        }
                    }
                    if (comptime 8 % tri_right_vw == 0) {
                        if (jb == 8) {
                            trsmRightUpperUnitFixed(8, a, lda, x, ldx, m, c0, scratch);
                            return;
                        }
                    }
                }
            }
            if (jb == 16) {
                if (comptime use_simd) {
                    trsmRightFixed16Real(trans, diag, a, lda, x, ldx, m, c0, upper, scratch);
                    return;
                } else if (comptime is_cplx) {
                    trsmRightFixed16Cplx(trans, diag, a, lda, x, ldx, m, c0, upper, scratch);
                    return;
                }
            }
            if (comptime use_simd) {
                trsmRightDiagReal(trans, diag, a, lda, x, ldx, m, c0, jb, upper, scratch);
            } else if (comptime is_cplx) {
                trsmRightDiagCplx(trans, diag, a, lda, x, ldx, m, c0, jb, upper, scratch);
            } else {
                trsmRightDiagTail(trans, diag, a, lda, x, ldx, 0, m, c0, jb, upper);
            }
        }

        inline fn blkSplit(n: usize) usize {
            const h0 = n / 2;
            if (h0 <= TRSM_LEAF) return h0;
            const h = (h0 / TRSM_LEAF) * TRSM_LEAF;
            return if (h == 0) h0 else h;
        }

        fn trsmLeftBlocked(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            x: [*]Real,
            ldx: usize,
            m: usize,
            nrhs: usize,
            upper: bool,
            ap: [*]Real,
            bp: BPack,
        ) void {
            if (!upper) {
                var j0: usize = 0;
                while (j0 < m) {
                    const jb: usize = @min(NB_TRSM, m - j0);
                    trsmLeftDiag(trans, diag, a, lda, x, ldx, j0, jb, nrhs, upper, bp.ptr);
                    const k0 = j0 + jb;
                    if (k0 < m) {
                        const blk = triBlock(trans, a, lda, k0, j0);
                        gemmUpdate(
                            x + k0 * ldx,
                            ldx,
                            blk.ptr,
                            lda,
                            blk.trans,
                            x + j0 * ldx,
                            ldx,
                            .no,
                            m - k0,
                            nrhs,
                            jb,
                            ops.neg(ops.one()),
                            ap,
                            bp,
                        );
                    }
                    j0 += jb;
                }
            } else {
                var j2: usize = m;
                while (j2 > 0) {
                    const j0 = if (j2 > NB_TRSM) j2 - NB_TRSM else 0;
                    const jb = j2 - j0;
                    trsmLeftDiag(trans, diag, a, lda, x, ldx, j0, jb, nrhs, upper, bp.ptr);
                    if (j0 > 0) {
                        const blk = triBlock(trans, a, lda, 0, j0);
                        gemmUpdate(
                            x,
                            ldx,
                            blk.ptr,
                            lda,
                            blk.trans,
                            x + j0 * ldx,
                            ldx,
                            .no,
                            j0,
                            nrhs,
                            jb,
                            ops.neg(ops.one()),
                            ap,
                            bp,
                        );
                    }
                    j2 = j0;
                }
            }
        }

        fn trsmLeftRec(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            x: [*]Real,
            ldx: usize,
            m: usize,
            nrhs: usize,
            upper: bool,
            ap: [*]Real,
            bp: BPack,
        ) void {
            if (m <= TRSM_REC_MIN) {
                trsmLeftBlocked(trans, diag, a, lda, x, ldx, m, nrhs, upper, ap, bp);
                return;
            }
            const h = blkSplit(m);
            if (!upper) {
                trsmLeftRec(trans, diag, a, lda, x, ldx, h, nrhs, upper, ap, bp);
                const blk = triBlock(trans, a, lda, h, 0);
                gemmUpdate(
                    x + h * ldx,
                    ldx,
                    blk.ptr,
                    lda,
                    blk.trans,
                    x,
                    ldx,
                    .no,
                    m - h,
                    nrhs,
                    h,
                    ops.neg(ops.one()),
                    ap,
                    bp,
                );
                trsmLeftRec(
                    trans,
                    diag,
                    a + h * lda + h,
                    lda,
                    x + h * ldx,
                    ldx,
                    m - h,
                    nrhs,
                    upper,
                    ap,
                    bp,
                );
            } else {
                trsmLeftRec(
                    trans,
                    diag,
                    a + h * lda + h,
                    lda,
                    x + h * ldx,
                    ldx,
                    m - h,
                    nrhs,
                    upper,
                    ap,
                    bp,
                );
                const blk = triBlock(trans, a, lda, 0, h);
                gemmUpdate(
                    x,
                    ldx,
                    blk.ptr,
                    lda,
                    blk.trans,
                    x + h * ldx,
                    ldx,
                    .no,
                    h,
                    nrhs,
                    m - h,
                    ops.neg(ops.one()),
                    ap,
                    bp,
                );
                trsmLeftRec(trans, diag, a, lda, x, ldx, h, nrhs, upper, ap, bp);
            }
        }

        fn trsmRightBlocked(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            x: [*]Real,
            ldx: usize,
            m: usize,
            n: usize,
            upper: bool,
            ap: [*]Real,
            bp: BPack,
        ) void {
            if (!upper) {
                var jb_end: usize = n;
                while (jb_end > 0) {
                    const j0 = if (jb_end > NB_TRSM_R) jb_end - NB_TRSM_R else 0;
                    const jb = jb_end - j0;
                    trsmRightDiag(trans, diag, a, lda, x, ldx, m, j0, jb, upper, bp.ptr);
                    if (j0 > 0) {
                        const blk = triBlock(trans, a, lda, j0, 0);
                        gemmUpdate(
                            x,
                            ldx,
                            x + j0,
                            ldx,
                            .no,
                            blk.ptr,
                            lda,
                            blk.trans,
                            m,
                            j0,
                            jb,
                            ops.neg(ops.one()),
                            ap,
                            bp,
                        );
                    }
                    jb_end = j0;
                }
            } else {
                var j0: usize = 0;
                while (j0 < n) {
                    const jb: usize = @min(NB_TRSM_R, n - j0);
                    trsmRightDiag(trans, diag, a, lda, x, ldx, m, j0, jb, upper, bp.ptr);
                    if (j0 + jb < n) {
                        const blk = triBlock(trans, a, lda, j0, j0 + jb);
                        gemmUpdate(
                            x + j0 + jb,
                            ldx,
                            x + j0,
                            ldx,
                            .no,
                            blk.ptr,
                            lda,
                            blk.trans,
                            m,
                            n - j0 - jb,
                            jb,
                            ops.neg(ops.one()),
                            ap,
                            bp,
                        );
                    }
                    j0 += jb;
                }
            }
        }

        fn trsmRightRec(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            x: [*]Real,
            ldx: usize,
            m: usize,
            n: usize,
            upper: bool,
            ap: [*]Real,
            bp: BPack,
        ) void {
            if (n <= TRSM_REC_MIN_R) {
                trsmRightBlocked(trans, diag, a, lda, x, ldx, m, n, upper, ap, bp);
                return;
            }
            const h = blkSplit(n);
            if (!upper) {
                trsmRightRec(
                    trans,
                    diag,
                    a + h * lda + h,
                    lda,
                    x + h,
                    ldx,
                    m,
                    n - h,
                    upper,
                    ap,
                    bp,
                );
                const blk = triBlock(trans, a, lda, h, 0);
                gemmUpdate(
                    x,
                    ldx,
                    x + h,
                    ldx,
                    .no,
                    blk.ptr,
                    lda,
                    blk.trans,
                    m,
                    h,
                    n - h,
                    ops.neg(ops.one()),
                    ap,
                    bp,
                );
                trsmRightRec(trans, diag, a, lda, x, ldx, m, h, upper, ap, bp);
            } else {
                trsmRightRec(trans, diag, a, lda, x, ldx, m, h, upper, ap, bp);
                const blk = triBlock(trans, a, lda, 0, h);
                gemmUpdate(
                    x + h,
                    ldx,
                    x,
                    ldx,
                    .no,
                    blk.ptr,
                    lda,
                    blk.trans,
                    m,
                    n - h,
                    h,
                    ops.neg(ops.one()),
                    ap,
                    bp,
                );
                trsmRightRec(
                    trans,
                    diag,
                    a + h * lda + h,
                    lda,
                    x + h,
                    ldx,
                    m,
                    n - h,
                    upper,
                    ap,
                    bp,
                );
            }
        }

        fn trmmLeftRec(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            b: [*]Real,
            ldb: usize,
            m: usize,
            n: usize,
            upper: bool,
            ap: [*]Real,
            bp: BPack,
        ) void {
            if (m <= TRSM_LEAF) {
                trmmLeftDiag(trans, diag, a, lda, b, ldb, 0, m, n, upper, bp.ptr);
                return;
            }
            const h = blkSplit(m);
            if (!upper) {
                trmmLeftRec(trans, diag, a + h * lda + h, lda, b + h * ldb, ldb, m - h, n, upper, ap, bp);
                const blk = triBlock(trans, a, lda, h, 0);
                gemmUpdate(b + h * ldb, ldb, blk.ptr, lda, blk.trans, b, ldb, .no, m - h, n, h, ops.one(), ap, bp);
                trmmLeftRec(trans, diag, a, lda, b, ldb, h, n, upper, ap, bp);
            } else {
                trmmLeftRec(trans, diag, a, lda, b, ldb, h, n, upper, ap, bp);
                const blk = triBlock(trans, a, lda, 0, h);
                gemmUpdate(b, ldb, blk.ptr, lda, blk.trans, b + h * ldb, ldb, .no, h, n, m - h, ops.one(), ap, bp);
                trmmLeftRec(trans, diag, a + h * lda + h, lda, b + h * ldb, ldb, m - h, n, upper, ap, bp);
            }
        }

        fn trmmRightRec(
            comptime trans: Trans,
            comptime diag: Diag,
            a: [*]const Real,
            lda: usize,
            b: [*]Real,
            ldb: usize,
            m: usize,
            n: usize,
            upper: bool,
            ap: [*]Real,
            bp: BPack,
        ) void {
            if (n <= TRSM_LEAF) {
                trmmRightDiag(trans, diag, a, lda, b, ldb, m, 0, n, upper, bp.ptr);
                return;
            }
            const h = blkSplit(n);
            if (!upper) {
                trmmRightRec(trans, diag, a, lda, b, ldb, m, h, upper, ap, bp);
                const blk = triBlock(trans, a, lda, h, 0);
                gemmUpdate(b, ldb, b + h, ldb, .no, blk.ptr, lda, blk.trans, m, h, n - h, ops.one(), ap, bp);
                trmmRightRec(trans, diag, a + h * lda + h, lda, b + h, ldb, m, n - h, upper, ap, bp);
            } else {
                trmmRightRec(trans, diag, a + h * lda + h, lda, b + h, ldb, m, n - h, upper, ap, bp);
                const blk = triBlock(trans, a, lda, 0, h);
                gemmUpdate(b + h, ldb, b, ldb, .no, blk.ptr, lda, blk.trans, m, n - h, h, ops.one(), ap, bp);
                trmmRightRec(trans, diag, a, lda, b, ldb, m, h, upper, ap, bp);
            }
        }

        inline fn copyTriPanel(
            dst: [*]Real,
            ldd: usize,
            src: [*]const Real,
            lds: usize,
            rows: usize,
            cols: usize,
        ) void {
            var r: usize = 0;
            while (r < rows) : (r += 1) {
                const drow = dst + r * ldd;
                const srow = src + r * lds;
                @memcpy(drow[0..cols], srow[0..cols]);
            }
        }

        inline fn splitCplxRow(
            src: [*]const Real,
            pr: [*]BaseReal,
            pi: [*]BaseReal,
            count: usize,
        ) void {
            if (comptime is_cplx) {
                const VW = vw;
                const Vec = @Vector(VW, BaseReal);
                const sraw: [*]const BaseReal = @ptrCast(src);
                var l: usize = 0;
                while (l + VW <= count) : (l += VW) {
                    const v0 = @as(*align(1) const Vec, @ptrCast(sraw + 2 * l)).*;
                    const v1 = @as(*align(1) const Vec, @ptrCast(sraw + 2 * l + VW)).*;
                    const re = @shuffle(BaseReal, v0, v1, deinterleaveMask(VW, false));
                    const im = @shuffle(BaseReal, v0, v1, deinterleaveMask(VW, true));
                    @as(*align(1) Vec, @ptrCast(pr + l)).* = re;
                    @as(*align(1) Vec, @ptrCast(pi + l)).* = im;
                }
                while (l < count) : (l += 1) {
                    const v = src[l];
                    pr[l] = v.re;
                    pi[l] = v.im;
                }
            }
        }

        inline fn mergeCplxRow(
            dst: [*]Real,
            pr: [*]const BaseReal,
            pi: [*]const BaseReal,
            count: usize,
        ) void {
            if (comptime is_cplx) {
                const VW = vw;
                const Vec = @Vector(VW, BaseReal);
                const draw: [*]BaseReal = @ptrCast(dst);
                var l: usize = 0;
                while (l + VW <= count) : (l += VW) {
                    const re = @as(*align(1) const Vec, @ptrCast(pr + l)).*;
                    const im = @as(*align(1) const Vec, @ptrCast(pi + l)).*;
                    const v0 = @shuffle(BaseReal, re, im, interleaveMask(VW, false));
                    const v1 = @shuffle(BaseReal, re, im, interleaveMask(VW, true));
                    @as(*align(1) Vec, @ptrCast(draw + 2 * l)).* = v0;
                    @as(*align(1) Vec, @ptrCast(draw + 2 * l + VW)).* = v1;
                }
                while (l < count) : (l += 1) {
                    dst[l] = .{ .re = pr[l], .im = pi[l] };
                }
            }
        }

        const TriJob = struct {
            ws: *Workspace,
            a: [*]const Real,
            lda: usize,
            x: [*]Real,
            ldx: usize,
            m: usize,
            n: usize,
            upper: bool,
            segcols: usize,
            side_left: bool,
            trmm: bool,
            trans: Trans,
            diag: Diag,
        };

        fn triJobRun(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const g: *const TriJob = @ptrCast(@alignCast(ctx));
            runTriWorker(g, worker, nworkers);
        }

        fn runTriWorker(g: *const TriJob, worker: usize, nworkers: usize) void {
            if (g.side_left) {
                const sw = alignUp((g.n + nworkers - 1) / nworkers, tri_left_align);
                const bstride = alignUp(sw, NR);
                const c0 = worker * sw;
                if (c0 >= g.n) return;
                const c1 = @min(g.n, c0 + sw);
                const r = c1 - c0;
                const ap = g.ws.a.ptr + worker * MC * KCP;
                const b_used = nworkers * KCP * bstride;
                var priv_ok = false;
                var priv_base: [*]Real = g.ws.b.ptr;
                var priv_per: usize = 0;
                if (comptime (use_simd or is_cplx)) {
                    if (nworkers > 1 and sw <= 64 and g.m > 0 and b_used <= g.ws.b.len) {
                        const tail = g.ws.b.len - b_used;
                        const per = std.math.mul(usize, g.m, sw) catch 0;
                        const total = std.math.mul(usize, per, nworkers) catch 0;
                        if (total > 0 and total <= tail) {
                            priv_ok = true;
                            priv_base = g.ws.b.ptr + b_used;
                            priv_per = per;
                        }
                    }
                }
                const work_ptr = if (priv_ok) priv_base + worker * priv_per else g.x + c0;
                const work_ldx = if (priv_ok) sw else g.ldx;
                if (priv_ok) {
                    copyTriPanel(work_ptr, sw, g.x + c0, g.ldx, g.m, r);
                }
                const bp = BPack{
                    .ptr = g.ws.b.ptr + worker * KCP * bstride,
                    .cols = bstride,
                    .ws = g.ws,
                };
                switch (g.trans) {
                    .no => switch (g.diag) {
                        .non_unit => if (g.trmm)
                            trmmLeftRec(.no, .non_unit, g.a, g.lda, work_ptr, work_ldx, g.m, r, g.upper, ap, bp)
                        else
                            trsmLeftRec(.no, .non_unit, g.a, g.lda, work_ptr, work_ldx, g.m, r, g.upper, ap, bp),
                        .unit => if (g.trmm)
                            trmmLeftRec(.no, .unit, g.a, g.lda, work_ptr, work_ldx, g.m, r, g.upper, ap, bp)
                        else
                            trsmLeftRec(.no, .unit, g.a, g.lda, work_ptr, work_ldx, g.m, r, g.upper, ap, bp),
                    },
                    .transpose => switch (g.diag) {
                        .non_unit => if (g.trmm)
                            trmmLeftRec(.transpose, .non_unit, g.a, g.lda, work_ptr, work_ldx, g.m, r, g.upper, ap, bp)
                        else
                            trsmLeftRec(.transpose, .non_unit, g.a, g.lda, work_ptr, work_ldx, g.m, r, g.upper, ap, bp),
                        .unit => if (g.trmm)
                            trmmLeftRec(.transpose, .unit, g.a, g.lda, work_ptr, work_ldx, g.m, r, g.upper, ap, bp)
                        else
                            trsmLeftRec(.transpose, .unit, g.a, g.lda, work_ptr, work_ldx, g.m, r, g.upper, ap, bp),
                    },
                    .conjugate => switch (g.diag) {
                        .non_unit => if (g.trmm)
                            trmmLeftRec(.conjugate, .non_unit, g.a, g.lda, work_ptr, work_ldx, g.m, r, g.upper, ap, bp)
                        else
                            trsmLeftRec(.conjugate, .non_unit, g.a, g.lda, work_ptr, work_ldx, g.m, r, g.upper, ap, bp),
                        .unit => if (g.trmm)
                            trmmLeftRec(.conjugate, .unit, g.a, g.lda, work_ptr, work_ldx, g.m, r, g.upper, ap, bp)
                        else
                            trsmLeftRec(.conjugate, .unit, g.a, g.lda, work_ptr, work_ldx, g.m, r, g.upper, ap, bp),
                    },
                }
                if (priv_ok) {
                    copyTriPanel(g.x + c0, g.ldx, work_ptr, sw, g.m, r);
                }
            } else {
                const blocks = (g.m + NB_TRSM_R - 1) / NB_TRSM_R;
                const qb = blocks / nworkers;
                const rb = blocks % nworkers;
                const b0 = worker * qb + @min(worker, rb);
                const nb = qb + @intFromBool(worker < rb);
                const r0 = b0 * NB_TRSM_R;
                if (nb == 0 or r0 >= g.m) return;
                const r = @min(nb * NB_TRSM_R, g.m - r0);
                const ap = g.ws.a.ptr + worker * MC * KCP;
                const bp = BPack{
                    .ptr = g.ws.b.ptr + worker * KCP * g.segcols,
                    .cols = g.segcols,
                    .ws = g.ws,
                };
                switch (g.trans) {
                    inline else => |tc| switch (g.diag) {
                        inline else => |dc| if (g.trmm)
                            trmmRightRec(tc, dc, g.a, g.lda, g.x + r0 * g.ldx, g.ldx, r, g.n, g.upper, ap, bp)
                        else
                            trsmRightRec(tc, dc, g.a, g.lda, g.x + r0 * g.ldx, g.ldx, r, g.n, g.upper, ap, bp),
                    },
                }
            }
        }

        fn runTri(
            comptime is_trmm: bool,
            ws: *Workspace,
            a: [*]const Real,
            lda: usize,
            x: [*]Real,
            ldx: usize,
            m: usize,
            n: usize,
            side: Side,
            upper: bool,
            trans: Trans,
            diag: Diag,
            req: usize,
        ) void {
            const side_left = side == .left;
            const split_dim = if (side_left) n else m;
            const work = mulCap(mulCap(m, n, sat), if (side_left) m else n, sat) / 2;
            var t: usize = if (req <= 1 or split_dim < 8 or work < WAKE_WORK)
                1
            else
                @min(req, ws.max_threads);
            var serial_bp = BPack{ .ptr = ws.b.ptr, .cols = NC, .ws = ws };
            // Too few RHS columns (left) to split well: solve serially but run
            // the trailing GEMM updates threaded.
            if (t <= 1 or (side_left and n < 8 * t)) {
                const tu = effectiveThreads(ws, req, work, @max(m, n));
                if (tu > 1) {
                    serial_bp.ws = ws;
                    serial_bp.threads = tu;
                }
                t = 1;
            }
            if (t <= 1) {
                switch (trans) {
                    inline else => |tc| switch (diag) {
                        inline else => |dc| if (is_trmm)
                            if (side_left)
                                trmmLeftRec(tc, dc, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp)
                            else
                                trmmRightRec(tc, dc, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp)
                        else if (side_left)
                            trsmLeftRec(tc, dc, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp)
                        else
                            trsmRightRec(tc, dc, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp),
                    },
                }
                return;
            }
            if (side_left) {
                // Split RHS columns in NC-sized chunks so per-worker B panels fit.
                var base: usize = 0;
                // NC chunks are multiples of `tri_left_align` too.
                const ncl: usize = @max(tri_left_align, (NC / tri_left_align) * tri_left_align);
                while (base < n) : (base += ncl) {
                    const chunk: usize = @min(ncl, n - base);
                    const nworkers = @min(t, @max(@as(usize, 1), (chunk + 7) / 8));
                    const job = TriJob{
                        .ws = ws,
                        .a = a,
                        .lda = lda,
                        .x = x + base,
                        .ldx = ldx,
                        .m = m,
                        .n = chunk,
                        .upper = upper,
                        .segcols = 0,
                        .side_left = true,
                        .trmm = is_trmm,
                        .trans = trans,
                        .diag = diag,
                    };
                    ws.pool.run(.{ .ctx = @ptrCast(&job), .runFn = triJobRun }, nworkers);
                }
            } else {
                const segcols = alignUp(NB_TRSM, NR);
                const blocks = (m + NB_TRSM_R - 1) / NB_TRSM_R;
                const nworkers = @min(t, @max(@as(usize, 1), blocks));
                const job = TriJob{
                    .ws = ws,
                    .a = a,
                    .lda = lda,
                    .x = x,
                    .ldx = ldx,
                    .m = m,
                    .n = n,
                    .upper = upper,
                    .segcols = segcols,
                    .side_left = false,
                    .trmm = is_trmm,
                    .trans = trans,
                    .diag = diag,
                };
                ws.pool.run(.{ .ctx = @ptrCast(&job), .runFn = triJobRun }, nworkers);
            }
        }

        /// Row-major TRMM: `B = alpha*op(A)*B` or `alpha*B*op(A)` in place.
        pub fn trmmRaw(
            ws: *Workspace,
            side: Side,
            uplo: Uplo,
            transa: Trans,
            diag: Diag,
            a: [*]const Real,
            lda: usize,
            b: [*]Real,
            ldb: usize,
            m: usize,
            n: usize,
            alpha: Real,
            threads: usize,
        ) Error!void {
            const adim = if (side == .left) m else n;
            if (lda < @max(adim, 1) or ldb < @max(n, 1)) return error.DimensionMismatch;
            const req = try resolveThreads(ws, threads);
            if (m == 0 or n == 0) return;
            if (ops.isZero(alpha)) {
                scaleFull(b, ldb, m, n, ops.zero());
                return;
            }
            if (!ops.isOne(alpha)) scaleFull(b, ldb, m, n, alpha);
            const upper_stored = uplo == .upper;
            const upper = if (transa == .no) upper_stored else !upper_stored;
            runTri(true, ws, a, lda, b, ldb, m, n, side, upper, transa, diag, req);
        }

        /// Row-major TRSM: solve `op(A)*X = alpha*B` or `X*op(A) = alpha*B` in place.
        pub fn trsmRaw(
            ws: *Workspace,
            side: Side,
            uplo: Uplo,
            transa: Trans,
            diag: Diag,
            a: [*]const Real,
            lda: usize,
            x: [*]Real,
            ldx: usize,
            m: usize,
            n: usize,
            alpha: Real,
            threads: usize,
        ) Error!void {
            const adim = if (side == .left) m else n;
            if (lda < @max(adim, 1) or ldx < @max(n, 1)) return error.DimensionMismatch;
            const req = try resolveThreads(ws, threads);
            if (m == 0 or n == 0) return;
            if (ops.isZero(alpha)) {
                scaleFull(x, ldx, m, n, ops.zero());
                return;
            }
            if (!ops.isOne(alpha)) scaleFull(x, ldx, m, n, alpha);
            const upper_stored = uplo == .upper;
            const upper = if (transa == .no) upper_stored else !upper_stored;
            runTri(false, ws, a, lda, x, ldx, m, n, side, upper, transa, diag, req);
        }

        /// `trsmRaw` with a lower-triangular `A`, left side, no transpose.
        pub fn trsmLower(
            ws: *Workspace,
            l: [*]const Real,
            ldl: usize,
            x: [*]Real,
            ldx: usize,
            n: usize,
            nrhs: usize,
            alpha: Real,
            threads: usize,
        ) Error!void {
            return trsmRaw(ws, .left, .lower, .no, .non_unit, l, ldl, x, ldx, n, nrhs, alpha, threads);
        }

        /// `trsmRaw` with an upper-triangular `A`, left side, no transpose.
        pub fn trsmUpper(
            ws: *Workspace,
            u: [*]const Real,
            ldu: usize,
            x: [*]Real,
            ldx: usize,
            n: usize,
            nrhs: usize,
            alpha: Real,
            threads: usize,
        ) Error!void {
            return trsmRaw(ws, .left, .upper, .no, .non_unit, u, ldu, x, ldx, n, nrhs, alpha, threads);
        }

        // ------------------------------------------------------------------
        // Flag-level cores (row-major storage, independent transpose and
        // conjugate flags per operand). Arguments must already be validated;
        // `req` is a resolved thread count.
        // ------------------------------------------------------------------

        fn gemmCore(
            ws: *Workspace,
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            ao: Op,
            b: [*]const Real,
            ldb: usize,
            bo: Op,
            m: usize,
            n: usize,
            k: usize,
            alpha: Real,
            beta: Real,
            req: usize,
        ) void {
            if (m == 0 or n == 0) return;
            if (k == 0 or ops.isZero(alpha)) {
                scaleFull(c, ldc, m, n, beta);
                return;
            }
            if (comptime use_simd) {
                if (Direct.run(ws, c, ldc, a, lda, ao.isTrans(), b, ldb, bo.isTrans(), m, n, k, alpha, beta, req)) return;
            }
            scaleFull(c, ldc, m, n, beta);
            if (comptime use_simd) {
                const strips = (n + NR - 1) / NR;
                if (ao == .no and strips >= BPACK_MIN_STRIPS) {
                    bpackDirectA(ws, ws.b.ptr, c, ldc, a, lda, b, ldb, bo, m, n, k, alpha, .full, req);
                    return;
                }
            }
            const ctx = GemmCtx{
                .c = c,
                .ldc = ldc,
                .a = a,
                .lda = lda,
                .a_trans = ao,
                .a_sym = .none,
                .b = b,
                .ldb = ldb,
                .b_trans = bo,
                .b_sym = .none,
                .uplo_upper = false,
                .m = m,
                .n = n,
                .k = k,
                .alpha = alpha,
                .mode = .full,
                .ap_base = ws.a.ptr,
                .bp_base = ws.b.ptr,
            };
            launchGemm(ws, req, mulCap(mulCap(m, n, sat), k, sat), n, &ctx);
        }

        /// One rank-k term `alpha * X * Yᵀ` with X, Y logical n×k operands.
        const RankTerm = struct {
            x: [*]const Real,
            ldx: usize,
            xo: Op,
            y: [*]const Real,
            ldy: usize,
            yo: Op,
            alpha: Real,
        };

        // C = beta*C + t1 (+ t2) on the `upper`/lower triangle; `herm`
        // projects the diagonal onto the reals.
        fn rankkCore(
            ws: *Workspace,
            c: [*]Real,
            ldc: usize,
            n: usize,
            k: usize,
            beta: Real,
            upper: bool,
            herm: bool,
            req: usize,
            t1: RankTerm,
            t2: ?RankTerm,
        ) void {
            if (n == 0) return;
            const update = !(k == 0 or ops.isZero(t1.alpha));
            // Real kernels scale C's triangle tile by tile with the first
            // term's first k-block (the same products, C read once).
            const fuse = comptime !is_cplx;
            if (!(fuse and update)) scaleTri(c, ldc, n, beta, upper);
            if (update) {
                const work = mulCap(mulCap(n, n, sat), k, sat) / 2;
                inline for (0..2) |i| {
                    const t: ?RankTerm = if (i == 0) t1 else t2;
                    if (t) |tt| {
                        // Packed operands: A = X (n×k), B = Yᵀ (k×n).
                        const ctx = GemmCtx{
                            .c = c,
                            .ldc = ldc,
                            .a = tt.x,
                            .lda = tt.ldx,
                            .a_trans = tt.xo,
                            .a_sym = .none,
                            .b = tt.y,
                            .ldb = tt.ldy,
                            .b_trans = tt.yo.toggled(),
                            .b_sym = .none,
                            .uplo_upper = upper,
                            .m = n,
                            .n = n,
                            .k = k,
                            .alpha = tt.alpha,
                            .mode = if (upper) .upper else .lower,
                            .ap_base = ws.a.ptr,
                            .bp_base = ws.b.ptr,
                            .fuse_beta = fuse and i == 0 and !ops.isOne(beta),
                            .beta = beta,
                        };
                        launchGemm(ws, req, work, n, &ctx);
                    }
                }
            }
            if (herm) projectHermitianDiag(c, ldc, n);
        }

        // C = alpha*S*op(B) + beta*C (left) or alpha*op(B)*S + beta*C (right),
        // S symmetric/Hermitian from the stored `upper`/lower triangle of `a`,
        // conjugated after the read when `acj`.
        fn symmCore(
            ws: *Workspace,
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            acj: bool,
            b: [*]const Real,
            ldb: usize,
            bo: Op,
            m: usize,
            n: usize,
            alpha: Real,
            beta: Real,
            side_left: bool,
            upper: bool,
            herm: bool,
            req: usize,
        ) void {
            if (m == 0 or n == 0) return;
            scaleFull(c, ldc, m, n, beta);
            const kk = if (side_left) m else n;
            if (kk == 0 or ops.isZero(alpha)) return;
            const sym: SymKind = if (herm) .hermitian else .symmetric;
            const ctx = if (side_left) GemmCtx{
                .c = c,
                .ldc = ldc,
                .a = a,
                .lda = lda,
                .a_trans = .no,
                .a_sym = sym,
                .a_symcj = acj,
                .b = b,
                .ldb = ldb,
                .b_trans = bo,
                .b_sym = .none,
                .uplo_upper = upper,
                .m = m,
                .n = n,
                .k = kk,
                .alpha = alpha,
                .mode = .full,
                .ap_base = ws.a.ptr,
                .bp_base = ws.b.ptr,
            } else GemmCtx{
                .c = c,
                .ldc = ldc,
                .a = b,
                .lda = ldb,
                .a_trans = bo,
                .a_sym = .none,
                .b = a,
                .ldb = lda,
                .b_trans = .no,
                .b_sym = sym,
                .b_symcj = acj,
                .uplo_upper = upper,
                .m = m,
                .n = n,
                .k = kk,
                .alpha = alpha,
                .mode = .full,
                .ap_base = ws.a.ptr,
                .bp_base = ws.b.ptr,
            };
            launchGemm(ws, req, mulCap(mulCap(m, n, sat), kk, sat), n, &ctx);
        }

        // X = alpha*op(A)*X (left) / alpha*X*op(A) (right), or the in-place
        // solve; `upper_stored` is A's stored triangle.
        fn triCore(
            ws: *Workspace,
            a: [*]const Real,
            lda: usize,
            x: [*]Real,
            ldx: usize,
            m: usize,
            n: usize,
            alpha: Real,
            side_left: bool,
            upper_stored: bool,
            tr: bool,
            cj: bool,
            unit: bool,
            req: usize,
            is_trmm: bool,
        ) void {
            if (m == 0 or n == 0) return;
            if (ops.isZero(alpha)) {
                scaleFull(x, ldx, m, n, ops.zero());
                return;
            }
            if (!ops.isOne(alpha)) scaleFull(x, ldx, m, n, alpha);
            const upper = if (tr) !upper_stored else upper_stored;
            const side: Side = if (side_left) .left else .right;
            const diag: Diag = if (unit) .unit else .non_unit;
            // conj(A) X = conj(A conj(X)) and conj(A)⁻¹ X = conj(A⁻¹ conj(X)):
            // conjugation without transposition runs the plain kernels on
            // conj(X), so they only need the BLAS `Trans` cases.
            const conj_x = cj and !tr and comptime (@typeInfo(Real) != .float);
            const trans: Trans = if (!tr) .no else if (cj) .conjugate else .transpose;
            if (conj_x) conjFull(x, ldx, m, n);
            if (is_trmm) {
                runTri(true, ws, a, lda, x, ldx, m, n, side, upper, trans, diag, req);
            } else {
                runTri(false, ws, a, lda, x, ldx, m, n, side, upper, trans, diag, req);
            }
            if (conj_x) conjFull(x, ldx, m, n);
        }

        fn conjFull(x: [*]Real, ldx: usize, m: usize, n: usize) void {
            var i: usize = 0;
            while (i < m) : (i += 1) {
                const row = x + i * ldx;
                for (0..n) |j| row[j] = ops.conj(row[j]);
            }
        }

        // ------------------------------------------------------------------
        // Strided (layout-aware) layer
        //
        // `MatRef`/`MatMut` describe a logical rows×cols matrix in row- or
        // column-major storage. A column-major operand is the row-major
        // storage of its transpose and a column-major output is computed as
        // the transposed product, so every layout mix maps onto one call of
        // the flag-level cores above with no copies. These functions back
        // the native matrix types, the LinearAlgebra-style sugar and the C
        // ABI (`capi.zig`).
        // ------------------------------------------------------------------

        /// Read-only strided matrix descriptor.
        pub const MatRef = struct {
            ptr: [*]const Real,
            rows: usize,
            cols: usize,
            ld: usize,
            layout: Layout,
        };

        /// Mutable strided matrix descriptor.
        pub const MatMut = struct {
            ptr: [*]Real,
            rows: usize,
            cols: usize,
            ld: usize,
            layout: Layout,

            /// Read-only descriptor of the same matrix.
            pub fn asRef(self: MatMut) MatRef {
                return .{ .ptr = self.ptr, .rows = self.rows, .cols = self.cols, .ld = self.ld, .layout = self.layout };
            }
        };

        fn checkLd(rows: usize, cols: usize, ld: usize, layout: Layout) Error!void {
            const inner = if (layout == .row_major) cols else rows;
            if (ld < inner) return error.DimensionMismatch;
        }

        inline fn hasZeroImag(x: Real) bool {
            if (comptime real_scalar == Real) return true;
            if (comptime @hasDecl(Real, "imagPart") and @typeInfo(real_scalar) == .float) return Real.imagPart(x) == 0;
            return ops.isZero(ops.sub(x, ops.conj(x)));
        }

        inline fn isCol(layout: Layout) bool {
            return layout == .col_major;
        }

        /// Storage op of the logical operand op(X) (flags `tr`, `cj`).
        inline fn sop(layout: Layout, tr: bool, cj: bool) Op {
            return Op.fromFlags(tr != isCol(layout), cj);
        }

        inline fn opRows(x: MatRef, tr: bool) usize {
            return if (tr) x.cols else x.rows;
        }
        inline fn opCols(x: MatRef, tr: bool) usize {
            return if (tr) x.rows else x.cols;
        }

        /// `C = alpha * op(A) * op(B) + beta * C`, where op applies the
        /// transpose (`*tr`) and conjugate (`*cj`) flags independently.
        pub fn gemmStrided(
            ws: *Workspace,
            c: MatMut,
            a: MatRef,
            atr: bool,
            acj: bool,
            b: MatRef,
            btr: bool,
            bcj: bool,
            alpha: Real,
            beta: Real,
            threads: usize,
        ) Error!void {
            try checkLd(c.rows, c.cols, c.ld, c.layout);
            try checkLd(a.rows, a.cols, a.ld, a.layout);
            try checkLd(b.rows, b.cols, b.ld, b.layout);
            const m = c.rows;
            const n = c.cols;
            const k = opCols(a, atr);
            if (opRows(a, atr) != m or opRows(b, btr) != k or opCols(b, btr) != n)
                return error.DimensionMismatch;
            const req = try resolveThreads(ws, threads);
            if (isCol(c.layout)) {
                gemmCore(ws, c.ptr, c.ld, b.ptr, b.ld, sop(b.layout, !btr, bcj), a.ptr, a.ld, sop(a.layout, !atr, acj), n, m, k, alpha, beta, req);
            } else {
                gemmCore(ws, c.ptr, c.ld, a.ptr, a.ld, sop(a.layout, atr, acj), b.ptr, b.ld, sop(b.layout, btr, bcj), m, n, k, alpha, beta, req);
            }
        }

        /// Rank-k update of triangle `upper` of the square `C`:
        ///   symmetric (`herm = false`): `alpha*L*Lᵀ` or `alpha*L*Rᵀ + alpha*R*Lᵀ`;
        ///   Hermitian (`herm = true`):  `alpha*L*Lᴴ` or `alpha*L*Rᴴ + conj(alpha)*R*Lᴴ`,
        /// plus `beta*C`, with `L = op(A)` and `R = op(B)` (n×k). For
        /// Hermitian updates `alpha` (one product) and `beta` must be real;
        /// `(k == 0 or alpha == 0) and beta == 1` leaves C untouched.
        pub fn rankkStrided(
            ws: *Workspace,
            c: MatMut,
            upper: bool,
            herm: bool,
            a: MatRef,
            ltr: bool,
            lcj: bool,
            b: ?MatRef,
            rtr: bool,
            rcj: bool,
            alpha: Real,
            beta: Real,
            threads: usize,
        ) Error!void {
            try checkLd(c.rows, c.cols, c.ld, c.layout);
            try checkLd(a.rows, a.cols, a.ld, a.layout);
            if (c.rows != c.cols) return error.DimensionMismatch;
            const n = c.rows;
            if (opRows(a, ltr) != n) return error.DimensionMismatch;
            const k = opCols(a, ltr);
            if (b) |bb| {
                try checkLd(bb.rows, bb.cols, bb.ld, bb.layout);
                if (opRows(bb, rtr) != n or opCols(bb, rtr) != k) return error.DimensionMismatch;
            }
            // HERK/HER2K are only Hermitian for a real beta (and a real alpha
            // in HERK); anything else would be silently projected away.
            if (herm and (!hasZeroImag(beta) or (b == null and !hasZeroImag(alpha))))
                return error.InvalidArgument;
            const req = try resolveThreads(ws, threads);
            if (n == 0) return;
            if (herm and (k == 0 or ops.isZero(alpha)) and ops.isOne(beta)) return;
            const ccol = isCol(c.layout);
            // A column-major C is stored as Cᵀ: C itself (symmetric) or
            // conj(C) (Hermitian), with the stored triangle swapped.
            const f = herm and ccol;
            const up = upper != ccol;
            if (b) |bb| {
                const a1 = if (f) ops.conj(alpha) else alpha;
                const a2 = if (herm) (if (f) alpha else ops.conj(alpha)) else alpha;
                rankkCore(ws, c.ptr, c.ld, n, k, beta, up, herm, req, .{
                    .x = a.ptr,
                    .ldx = a.ld,
                    .xo = sop(a.layout, ltr, lcj != f),
                    .y = bb.ptr,
                    .ldy = bb.ld,
                    .yo = sop(bb.layout, rtr, if (herm) !(rcj != f) else rcj),
                    .alpha = a1,
                }, .{
                    .x = bb.ptr,
                    .ldx = bb.ld,
                    .xo = sop(bb.layout, rtr, rcj != f),
                    .y = a.ptr,
                    .ldy = a.ld,
                    .yo = sop(a.layout, ltr, if (herm) !(lcj != f) else lcj),
                    .alpha = a2,
                });
            } else {
                rankkCore(ws, c.ptr, c.ld, n, k, beta, up, herm, req, .{
                    .x = a.ptr,
                    .ldx = a.ld,
                    .xo = sop(a.layout, ltr, lcj != f),
                    .y = a.ptr,
                    .ldy = a.ld,
                    .yo = sop(a.layout, ltr, if (herm) !(lcj != f) else lcj),
                    .alpha = alpha,
                }, null);
            }
        }

        /// GEMMT: triangle `upper` of `C = alpha*op(A)*op(B) + beta*C` (square
        /// C, the other triangle is not touched). Reuses the rank-k core with
        /// one term `X*Yᵀ`, X = op(A), Y = op(B)ᵀ (or the transposed equation
        /// for a column-major C).
        pub fn gemmtStrided(
            ws: *Workspace,
            c: MatMut,
            upper: bool,
            a: MatRef,
            atr: bool,
            acj: bool,
            b: MatRef,
            btr: bool,
            bcj: bool,
            alpha: Real,
            beta: Real,
            threads: usize,
        ) Error!void {
            try checkLd(c.rows, c.cols, c.ld, c.layout);
            try checkLd(a.rows, a.cols, a.ld, a.layout);
            try checkLd(b.rows, b.cols, b.ld, b.layout);
            if (c.rows != c.cols) return error.DimensionMismatch;
            const n = c.rows;
            const k = opCols(a, atr);
            if (opRows(a, atr) != n or opRows(b, btr) != k or opCols(b, btr) != n)
                return error.DimensionMismatch;
            const req = try resolveThreads(ws, threads);
            if (n == 0) return;
            const ccol = isCol(c.layout);
            const up = upper != ccol;
            if (ccol) {
                // Stored Cᵀ = alpha*op(B)ᵀ*op(A)ᵀ: X = op(B)ᵀ, Y = op(A).
                rankkCore(ws, c.ptr, c.ld, n, k, beta, up, false, req, .{
                    .x = b.ptr,
                    .ldx = b.ld,
                    .xo = sop(b.layout, !btr, bcj),
                    .y = a.ptr,
                    .ldy = a.ld,
                    .yo = sop(a.layout, atr, acj),
                    .alpha = alpha,
                }, null);
            } else {
                rankkCore(ws, c.ptr, c.ld, n, k, beta, up, false, req, .{
                    .x = a.ptr,
                    .ldx = a.ld,
                    .xo = sop(a.layout, atr, acj),
                    .y = b.ptr,
                    .ldy = b.ld,
                    .yo = sop(b.layout, !btr, bcj),
                    .alpha = alpha,
                }, null);
            }
        }

        /// `C = alpha*S*op(B) + beta*C` (`side_left`) or `alpha*op(B)*S + beta*C`
        /// where S is symmetric/Hermitian (`herm`) from the logical triangle
        /// `upper` of `a`, conjugated when `acj`.
        pub fn symmStrided(
            ws: *Workspace,
            c: MatMut,
            a: MatRef,
            upper: bool,
            herm: bool,
            acj: bool,
            b: MatRef,
            btr: bool,
            bcj: bool,
            alpha: Real,
            beta: Real,
            side_left: bool,
            threads: usize,
        ) Error!void {
            try checkLd(c.rows, c.cols, c.ld, c.layout);
            try checkLd(a.rows, a.cols, a.ld, a.layout);
            try checkLd(b.rows, b.cols, b.ld, b.layout);
            const m = c.rows;
            const n = c.cols;
            if (opRows(b, btr) != m or opCols(b, btr) != n) return error.DimensionMismatch;
            const ad = if (side_left) m else n;
            if (a.rows != ad or a.cols != ad) return error.DimensionMismatch;
            const req = try resolveThreads(ws, threads);
            const acol = isCol(a.layout);
            const ccol = isCol(c.layout);
            // Column-major A is stored as Aᵀ (triangle swaps; a Hermitian A
            // reads as conj(A)); a column-major C transposes the equation
            // (side swaps; again conj(A) when Hermitian).
            const ups = upper != acol;
            const cjs = acj != (herm and (acol != ccol));
            if (ccol) {
                symmCore(ws, c.ptr, c.ld, a.ptr, a.ld, cjs, b.ptr, b.ld, sop(b.layout, !btr, bcj), n, m, alpha, beta, !side_left, ups, herm, req);
            } else {
                symmCore(ws, c.ptr, c.ld, a.ptr, a.ld, cjs, b.ptr, b.ld, sop(b.layout, btr, bcj), m, n, alpha, beta, side_left, ups, herm, req);
            }
        }

        /// TRMM (`is_trmm`): `X = alpha*op(A)*X` (left) or `alpha*X*op(A)`;
        /// TRSM: solve `op(A)*Y = alpha*X` or `Y*op(A) = alpha*X` in place.
        /// A is triangular from its logical triangle `upper`, `unit` treats
        /// its diagonal as ones, and op applies `tr`/`cj` independently.
        pub fn triStrided(
            ws: *Workspace,
            a: MatRef,
            upper: bool,
            tr: bool,
            cj: bool,
            unit: bool,
            x: MatMut,
            alpha: Real,
            side_left: bool,
            is_trmm: bool,
            threads: usize,
        ) Error!void {
            try checkLd(a.rows, a.cols, a.ld, a.layout);
            try checkLd(x.rows, x.cols, x.ld, x.layout);
            const m = x.rows;
            const n = x.cols;
            const ad = if (side_left) m else n;
            if (a.rows != ad or a.cols != ad) return error.DimensionMismatch;
            const req = try resolveThreads(ws, threads);
            const acol = isCol(a.layout);
            const xcol = isCol(x.layout);
            const ups = upper != acol;
            const trs = (tr != acol) != xcol;
            if (xcol) {
                triCore(ws, a.ptr, a.ld, x.ptr, x.ld, n, m, alpha, !side_left, ups, trs, cj, unit, req, is_trmm);
            } else {
                triCore(ws, a.ptr, a.ld, x.ptr, x.ld, m, n, alpha, side_left, ups, trs, cj, unit, req, is_trmm);
            }
        }

        // ------------------------------------------------------------------
        // Ergonomic API on native matrix types (see `linalg.zig`)
        // ------------------------------------------------------------------

        /// See `MulOptions` in linalg.zig (`Sugar`).
        pub const MulOptions = sugar.MulOptions;
        /// See `InPlaceOptions` in linalg.zig (`Sugar`).
        pub const InPlaceOptions = sugar.InPlaceOptions;
        /// See `SolveOptions` in linalg.zig (`Sugar`).
        pub const SolveOptions = sugar.SolveOptions;
        /// See `GemmOptions` in linalg.zig (`Sugar`).
        pub const GemmOptions = sugar.GemmOptions;
        /// See `SyrkOptions` in linalg.zig (`Sugar`).
        pub const SyrkOptions = sugar.SyrkOptions;
        /// See `HerkOptions` in linalg.zig (`Sugar`).
        pub const HerkOptions = sugar.HerkOptions;
        /// See `Her2kOptions` in linalg.zig (`Sugar`).
        pub const Her2kOptions = sugar.Her2kOptions;
        /// See `SymmOptions` in linalg.zig (`Sugar`).
        pub const SymmOptions = sugar.SymmOptions;
        /// See `TrsmOptions` in linalg.zig (`Sugar`).
        pub const TrsmOptions = sugar.TrsmOptions;
        /// See `TrmmOptions` in linalg.zig (`Sugar`).
        pub const TrmmOptions = sugar.TrmmOptions;
        /// See `mul` in linalg.zig (`Sugar`).
        pub const mul = sugar.mul;
        /// See `lmul` in linalg.zig (`Sugar`).
        pub const lmul = sugar.lmul;
        /// See `rmul` in linalg.zig (`Sugar`).
        pub const rmul = sugar.rmul;
        /// See `ldiv` in linalg.zig (`Sugar`).
        pub const ldiv = sugar.ldiv;
        /// See `rdiv` in linalg.zig (`Sugar`).
        pub const rdiv = sugar.rdiv;
        /// See `gemm` in linalg.zig (`Sugar`).
        pub const gemm = sugar.gemm;
        /// See `syrk` in linalg.zig (`Sugar`).
        pub const syrk = sugar.syrk;
        /// See `syr2k` in linalg.zig (`Sugar`).
        pub const syr2k = sugar.syr2k;
        /// See `herk` in linalg.zig (`Sugar`).
        pub const herk = sugar.herk;
        /// See `her2k` in linalg.zig (`Sugar`).
        pub const her2k = sugar.her2k;
        /// See `symm` in linalg.zig (`Sugar`).
        pub const symm = sugar.symm;
        /// See `hemm` in linalg.zig (`Sugar`).
        pub const hemm = sugar.hemm;
        /// See `trsm` in linalg.zig (`Sugar`).
        pub const trsm = sugar.trsm;
        /// See `trmm` in linalg.zig (`Sugar`).
        pub const trmm = sugar.trmm;

        // Level-1/2 sugar on native vectors and matrices (`linalg.VecSugar`).
        /// See `MulVecOptions` in linalg.zig (`VecSugar`).
        pub const MulVecOptions = vsugar.MulVecOptions;
        /// See `GemvOptions` in linalg.zig (`VecSugar`).
        pub const GemvOptions = vsugar.GemvOptions;
        /// See `SymvOptions` in linalg.zig (`VecSugar`).
        pub const SymvOptions = vsugar.SymvOptions;
        /// See `TrmvOptions` in linalg.zig (`VecSugar`).
        pub const TrmvOptions = vsugar.TrmvOptions;
        /// See `SyrOptions` in linalg.zig (`VecSugar`).
        pub const SyrOptions = vsugar.SyrOptions;
        /// See `GemmtOptions` in linalg.zig (`VecSugar`).
        pub const GemmtOptions = vsugar.GemmtOptions;
        /// See `dot` in linalg.zig (`VecSugar`).
        pub const dot = vsugar.dot;
        /// See `dotu` in linalg.zig (`VecSugar`).
        pub const dotu = vsugar.dotu;
        /// See `nrm2` in linalg.zig (`VecSugar`).
        pub const nrm2 = vsugar.nrm2;
        /// See `asum` in linalg.zig (`VecSugar`).
        pub const asum = vsugar.asum;
        /// See `iamax` in linalg.zig (`VecSugar`).
        pub const iamax = vsugar.iamax;
        /// See `axpy` in linalg.zig (`VecSugar`).
        pub const axpy = vsugar.axpy;
        /// See `axpby` in linalg.zig (`VecSugar`).
        pub const axpby = vsugar.axpby;
        /// See `scal` in linalg.zig (`VecSugar`).
        pub const scal = vsugar.scal;
        /// See `copy` in linalg.zig (`VecSugar`).
        pub const copy = vsugar.copy;
        /// See `swap` in linalg.zig (`VecSugar`).
        pub const swap = vsugar.swap;
        /// See `rot` in linalg.zig (`VecSugar`).
        pub const rot = vsugar.rot;
        /// See `mulVec` in linalg.zig (`VecSugar`).
        pub const mulVec = vsugar.mulVec;
        /// See `lmulVec` in linalg.zig (`VecSugar`).
        pub const lmulVec = vsugar.lmulVec;
        /// See `ldivVec` in linalg.zig (`VecSugar`).
        pub const ldivVec = vsugar.ldivVec;
        /// See `gemv` in linalg.zig (`VecSugar`).
        pub const gemv = vsugar.gemv;
        /// See `symv` in linalg.zig (`VecSugar`).
        pub const symv = vsugar.symv;
        /// See `hemv` in linalg.zig (`VecSugar`).
        pub const hemv = vsugar.hemv;
        /// See `trmv` in linalg.zig (`VecSugar`).
        pub const trmv = vsugar.trmv;
        /// See `trsv` in linalg.zig (`VecSugar`).
        pub const trsv = vsugar.trsv;
        /// See `ger` in linalg.zig (`VecSugar`).
        pub const ger = vsugar.ger;
        /// See `geru` in linalg.zig (`VecSugar`).
        pub const geru = vsugar.geru;
        /// See `gerc` in linalg.zig (`VecSugar`).
        pub const gerc = vsugar.gerc;
        /// See `syr` in linalg.zig (`VecSugar`).
        pub const syr = vsugar.syr;
        /// See `her` in linalg.zig (`VecSugar`).
        pub const her = vsugar.her;
        /// See `syr2` in linalg.zig (`VecSugar`).
        pub const syr2 = vsugar.syr2;
        /// See `her2` in linalg.zig (`VecSugar`).
        pub const her2 = vsugar.her2;
        /// See `gemmt` in linalg.zig (`VecSugar`).
        pub const gemmt = vsugar.gemmt;
        /// See `RankUpdateOptions` in linalg.zig (`VecSugar`).
        pub const RankUpdateOptions = vsugar.RankUpdateOptions;
        /// See `rankUpdate` in linalg.zig (`VecSugar`).
        pub const rankUpdate = vsugar.rankUpdate;
        /// See `rankUpdate2` in linalg.zig (`VecSugar`).
        pub const rankUpdate2 = vsugar.rankUpdate2;

        // ------------------------------------------------------------------
        // High-level dense factorizations (`factors.zig`)
        // ------------------------------------------------------------------

        /// Cholesky factor type for this scalar.
        pub const CholeskyFactor = factors.CholeskyFactor(Real);
        /// Bunch-Kaufman / unpivoted LDL^T factor type.
        pub const LdltFactor = factors.LdltFactor(Real);
        /// LU factor type.
        pub const LuFactor = factors.LuFactor(Real);
        /// QR factor type.
        pub const QrFactor = factors.QrFactor(Real);
        /// LQ factor type.
        pub const LqFactor = factors.LqFactor(Real);

        /// Options of `cholesky`.
        pub const CholeskyOptions = factors.CholeskyOptions;
        /// Options of `ldlt` / `bunchkaufman`.
        pub const LdltOptions = factors.LdltOptions;
        /// Options of `lu`.
        pub const LuOptions = factors.LuOptions;
        /// Options of `qr`.
        pub const QrOptions = factors.QrOptions;
        /// Options of `lq`.
        pub const LqOptions = factors.LqOptions;
        /// Options of factor solves.
        pub const FactorSolveOptions = factors.FactorSolveOptions;

        /// Dense Cholesky factorization of `a` (see `jabr.cholesky`).
        pub fn cholesky(ws: *Workspace, allocator: std.mem.Allocator, a: anytype, opts: CholeskyOptions) Error!CholeskyFactor {
            return factors.cholesky(Real, ws, allocator, a, opts);
        }
        /// Dense LDL^T factorization of `a` (see `jabr.ldlt`).
        pub fn ldlt(ws: *Workspace, allocator: std.mem.Allocator, a: anytype, opts: LdltOptions) Error!LdltFactor {
            return factors.ldlt(Real, ws, allocator, a, opts);
        }
        /// Alias for pivoted `ldlt`.
        pub fn bunchkaufman(ws: *Workspace, allocator: std.mem.Allocator, a: anytype, opts: LdltOptions) Error!LdltFactor {
            return factors.bunchkaufman(Real, ws, allocator, a, opts);
        }
        /// Dense LU factorization of `a` (see `jabr.lu`).
        pub fn lu(ws: *Workspace, allocator: std.mem.Allocator, a: anytype, opts: LuOptions) Error!LuFactor {
            return factors.lu(Real, ws, allocator, a, opts);
        }
        /// Dense QR factorization of `a` (see `jabr.qr`).
        pub fn qr(ws: *Workspace, allocator: std.mem.Allocator, a: anytype, opts: QrOptions) Error!QrFactor {
            return factors.qr(Real, ws, allocator, a, opts);
        }
        /// Dense LQ factorization of `a` (see `jabr.lq`).
        pub fn lq(ws: *Workspace, allocator: std.mem.Allocator, a: anytype, opts: LqOptions) Error!LqFactor {
            return factors.lq(Real, ws, allocator, a, opts);
        }
    };
}

/// Upper bound on worker threads used by any kernel call.
pub const max_workers = pool.max_workers;

/// `Blas3(f64)`.
pub const f64blas = Blas3(f64);
/// `Blas3(f32)`.
pub const f32blas = Blas3(f32);
/// `Blas3(ComplexF64)`.
pub const c64blas = Blas3(ComplexF64);
/// `Blas3(ComplexF32)`.
pub const c32blas = Blas3(ComplexF32);

test "blas3 f64 gemm" {
    const allocator = std.testing.allocator;
    var ws = try f64blas.Workspace.init(allocator, std.testing.io, 1);
    defer ws.deinit();
    var a: [4 * 3]f64 = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    var b: [3 * 2]f64 = .{ 1, 2, 3, 4, 5, 6 };
    var c: [4 * 2]f64 = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
    try f64blas.gemmNn(&ws, &c, 2, &a, 3, &b, 2, 4, 2, 3, 1, 0, 1);
    try std.testing.expectApproxEqAbs(@as(f64, 22), c[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 28), c[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 49), c[2], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 64), c[3], 1e-12);
}

// The unrolled unit-upper right TRSM diagonal kernel needs block widths that
// are whole vector tiles: on AVX-512 f32 (16 lanes) an 8-wide block must take
// the generic path (it used to leave rows in 32/16-row batches unsolved).
test "blas3 right upper unit trsm narrow diagonal blocks" {
    const allocator = std.testing.allocator;
    inline for (.{ f32, f64 }) |R| {
        const B = Blas3(R);
        var ws = try B.Workspace.init(allocator, std.testing.io, 1);
        defer ws.deinit();
        inline for (.{ 8, 16 }) |n| {
            const m = 40;
            var u: [n * n]R = undefined;
            var x: [m * n]R = undefined;
            var x0: [m * n]R = undefined;
            for (&u, 0..) |*v, i| v.* = @as(R, @floatFromInt((i * 7) % 11)) / 16 - 0.25;
            for (&x, 0..) |*v, i| v.* = @as(R, @floatFromInt((i * 5) % 13)) - 6;
            x0 = x;
            try B.trsmRaw(&ws, .right, .upper, .no, .unit, &u, n, &x, n, m, n, 1, 1);
            for (0..m) |i| {
                for (0..n) |j| {
                    var s: f64 = x[i * n + j];
                    for (0..j) |q| s += @as(f64, x[i * n + q]) * u[q * n + j];
                    try std.testing.expectApproxEqAbs(@as(f64, x0[i * n + j]), s, 1e-3);
                }
            }
        }
    }
}

// The unrolled 8x8x8 GEMM kernel assumes 4-lane f64 / 8-lane f32 vectors. On
// AVX-512 (and SSE/NEON) it used to read past A/B and write past the 8x8 C
// tile (into the padding or the next rows), so 8x8x8 products were wrong.
test "blas3 8x8x8 GEMM leaves C padding untouched on every vector width" {
    const allocator = std.testing.allocator;
    inline for (.{ f32, f64 }) |R| {
        const B = Blas3(R);
        var ws = try B.Workspace.init(allocator, std.testing.io, 1);
        defer ws.deinit();
        for ([_]usize{ 8, 11 }) |ld| {
            for ([_]Trans{ .no, .transpose }) |tb| {
                for ([_]R{ 0, 1, 0.5 }) |beta| {
                    const a = try allocator.alloc(R, 8 * ld + 16);
                    defer allocator.free(a);
                    const b = try allocator.alloc(R, 8 * ld + 16);
                    defer allocator.free(b);
                    const c = try allocator.alloc(R, 8 * ld + 16);
                    defer allocator.free(c);
                    const c0 = try allocator.alloc(R, 8 * ld + 16);
                    defer allocator.free(c0);
                    for (a, 0..) |*v, i| v.* = @as(R, @floatFromInt((i * 7) % 13)) - 6;
                    for (b, 0..) |*v, i| v.* = @as(R, @floatFromInt((i * 5) % 11)) - 5;
                    for (c, 0..) |*v, i| v.* = @as(R, @floatFromInt((i * 3) % 7)) - 3;
                    @memcpy(c0, c);
                    try B.gemmRaw(&ws, .no, tb, c.ptr, ld, a.ptr, ld, b.ptr, ld, 8, 8, 8, 1, beta, 1);
                    for (c, c0, 0..) |got, old, idx| {
                        const i = idx / ld;
                        const j = idx % ld;
                        if (i < 8 and j < 8) {
                            var s: R = beta * old;
                            for (0..8) |q| {
                                const bv = if (tb == .no) b[q * ld + j] else b[j * ld + q];
                                s += a[i * ld + q] * bv;
                            }
                            try std.testing.expectApproxEqAbs(s, got, 1e-3);
                        } else try std.testing.expectEqual(old, got);
                    }
                }
            }
        }
    }
}

test "blas3 f32 gemm edge" {
    const allocator = std.testing.allocator;
    var ws = try f32blas.Workspace.init(allocator, std.testing.io, 1);
    defer ws.deinit();
    var a: [7 * 5]f32 = undefined;
    var b: [5 * 9]f32 = undefined;
    var c: [7 * 9]f32 = undefined;
    for (&a, 0..) |*v, i| v.* = @floatFromInt((i * 7) % 13);
    for (&b, 0..) |*v, i| v.* = @floatFromInt((i * 5) % 11);
    @memset(&c, 0);
    try f32blas.gemmNn(&ws, &c, 9, &a, 5, &b, 9, 7, 9, 5, 1, 0, 1);
    for (0..7) |i| {
        for (0..9) |j| {
            var s: f32 = 0;
            for (0..5) |q| s += a[i * 5 + q] * b[q * 9 + j];
            try std.testing.expectApproxEqAbs(s, c[i * 9 + j], 1e-3);
        }
    }
}

// Example custom scalar type used to pin the comptime generic protocol.
const Dual = struct {
    val: f64,
    der: f64,

    pub fn zero() Dual {
        return .{ .val = 0, .der = 0 };
    }
    pub fn one() Dual {
        return .{ .val = 1, .der = 0 };
    }
    pub fn add(a: Dual, b: Dual) Dual {
        return .{ .val = a.val + b.val, .der = a.der + b.der };
    }
    pub fn sub(a: Dual, b: Dual) Dual {
        return .{ .val = a.val - b.val, .der = a.der - b.der };
    }
    pub fn mul(a: Dual, b: Dual) Dual {
        return .{ .val = a.val * b.val, .der = a.der * b.val + a.val * b.der };
    }
    pub fn div(a: Dual, b: Dual) Dual {
        return .{ .val = a.val / b.val, .der = (a.der * b.val - a.val * b.der) / (b.val * b.val) };
    }
    pub fn mulAdd(a: Dual, b: Dual, c: Dual) Dual {
        return add(mul(a, b), c);
    }
    pub fn neg(a: Dual) Dual {
        return .{ .val = -a.val, .der = -a.der };
    }
    pub fn isZero(a: Dual) bool {
        return a.val == 0 and a.der == 0;
    }
    pub fn isOne(a: Dual) bool {
        return a.val == 1 and a.der == 0;
    }
};

test "blas3 generic scalar Dual GEMM" {
    const DB = Blas3(Dual);
    const allocator = std.testing.allocator;
    var ws = try DB.Workspace.init(allocator, std.testing.io, 1);
    defer ws.deinit();
    var a = [_]Dual{
        .{ .val = 1, .der = 1 }, .{ .val = 2, .der = 0 }, .{ .val = 3, .der = 0 },
        .{ .val = 4, .der = 0 }, .{ .val = 5, .der = 0 }, .{ .val = 6, .der = 0 },
    };
    var b = [_]Dual{
        .{ .val = 1, .der = 0 }, .{ .val = 2, .der = 0 },
        .{ .val = 3, .der = 0 }, .{ .val = 4, .der = 0 },
        .{ .val = 5, .der = 0 }, .{ .val = 6, .der = 0 },
    };
    var c = [4]Dual{ Dual.zero(), Dual.zero(), Dual.zero(), Dual.zero() };
    try DB.gemmNn(&ws, &c, 2, &a, 3, &b, 2, 2, 2, 3, Dual.one(), Dual.zero(), 1);
    try std.testing.expectApproxEqAbs(@as(f64, 22), c[0].val, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 28), c[1].val, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 49), c[2].val, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 64), c[3].val, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1), c[0].der, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2), c[1].der, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0), c[2].der, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0), c[3].der, 1e-12);
}

test "blas3 generic f16 GEMM" {
    const H = Blas3(f16);
    const allocator = std.testing.allocator;
    var ws = try H.Workspace.init(allocator, std.testing.io, 1);
    defer ws.deinit();
    var a = [_]f16{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    var b = [_]f16{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    var c = [9]f16{ 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    try H.gemmNn(&ws, &c, 3, &a, 3, &b, 3, 3, 3, 3, 1, 0, 1);
    // A*B for A = B = [1..9] (3x3); small integers are exact in f16.
    const want = [9]f16{ 30, 36, 42, 66, 81, 96, 102, 126, 150 };
    for (want, c) |w, got| try std.testing.expectEqual(w, got);
}

test "blas3 tall-skinny threaded GEMM (row split) matches serial" {
    const allocator = std.testing.allocator;
    inline for (.{ f64, ComplexF64 }) |T| {
        const B = Blas3(T);
        var ws1 = try B.Workspace.init(allocator, std.testing.io, 1);
        defer ws1.deinit();
        var ws4 = try B.Workspace.init(allocator, std.testing.io, 4);
        defer ws4.deinit();
        // m*n*k > 2^24, above both the largest MIN_PANEL (2^23) and the
        // f64 Direct-kernel limit, so the packed row split runs on any host.
        const m: usize = 4099;
        const n: usize = 7;
        const k: usize = 640;
        const a = try allocator.alloc(T, m * k);
        defer allocator.free(a);
        const b = try allocator.alloc(T, k * n);
        defer allocator.free(b);
        const c1 = try allocator.alloc(T, m * n);
        defer allocator.free(c1);
        const c4 = try allocator.alloc(T, m * n);
        defer allocator.free(c4);
        xblas.fill(T, a, 31);
        xblas.fill(T, b, 32);
        for ([_]Trans{ .no, .transpose }) |ta| {
            const lda: usize = if (ta == .no) k else m;
            @memset(c1, xblas.scalar(T, 0, 0));
            @memset(c4, xblas.scalar(T, 0, 0));
            try B.gemmRaw(&ws1, ta, .no, c1.ptr, n, a.ptr, lda, b.ptr, n, m, n, k, xblas.scalar(T, 1, 0), xblas.scalar(T, 0, 0), 1);
            try B.gemmRaw(&ws4, ta, .no, c4.ptr, n, a.ptr, lda, b.ptr, n, m, n, k, xblas.scalar(T, 1, 0), xblas.scalar(T, 0, 0), 4);
            const probe = B.GemmCtx{ .c = c4.ptr, .ldc = n, .a = a.ptr, .lda = lda, .a_trans = Op.of(ta), .a_sym = .none, .b = b.ptr, .ldb = n, .b_trans = .no, .b_sym = .none, .uplo_upper = false, .m = m, .n = n, .k = k, .alpha = xblas.scalar(T, 1, 0), .mode = .full, .ap_base = ws4.a.ptr, .bp_base = ws4.b.ptr };
            try std.testing.expect(B.rowSplit(&ws4, 4, m * n * k, &probe) != null);
            // Row workers keep the serial MR tiling and k order: bitwise equal.
            try std.testing.expectEqualSlices(T, c1, c4);
        }
    }
}

test "blas3 small GEMM with transposed B is bitwise identical across thread counts" {
    // Regression: the Direct kernel's transposed-B staging must not fall back
    // to the packed path (different rounding) based on the thread count or
    // the workspace's buffer size, including when n*k exceeds the smallest
    // workspace (column-blocked staging).
    const allocator = std.testing.allocator;
    inline for (.{ f64, f32 }) |T| {
        const B = Blas3(T);
        var ws1 = try B.Workspace.init(allocator, std.testing.io, 1);
        defer ws1.deinit();
        var ws = try B.Workspace.init(allocator, std.testing.io, 4);
        defer ws.deinit();
        const shapes = [_][3]usize{ .{ 15, 1856, 600 }, .{ 15, 1776, 600 }, .{ 33, 517, 257 }, .{ 2, 3000, 1500 } };
        for (shapes) |sh| {
            const m = sh[0];
            const n = sh[1];
            const k = sh[2];
            const a = try allocator.alloc(T, m * k);
            defer allocator.free(a);
            const b = try allocator.alloc(T, n * k);
            defer allocator.free(b);
            const c1 = try allocator.alloc(T, m * n);
            defer allocator.free(c1);
            const cn = try allocator.alloc(T, m * n);
            defer allocator.free(cn);
            xblas.fill(T, a, 41);
            xblas.fill(T, b, 42);
            @memset(c1, 0);
            try B.gemmRaw(&ws1, .no, .transpose, c1.ptr, n, a.ptr, k, b.ptr, k, m, n, k, 1, 0, 1);
            for ([_]usize{ 1, 2, 3, 4 }) |nt| {
                @memset(cn, 0);
                try B.gemmRaw(&ws, .no, .transpose, cn.ptr, n, a.ptr, k, b.ptr, k, m, n, k, 1, 0, nt);
                try std.testing.expectEqualSlices(T, c1, cn);
            }
        }
    }
}

test "blas3 tall narrow small GEMM splits rows: correct and identical across thread counts" {
    const allocator = std.testing.allocator;
    inline for (.{ f64, f32 }) |T| {
        const B = Blas3(T);
        var ws1 = try B.Workspace.init(allocator, std.testing.io, 1);
        defer ws1.deinit();
        var ws = try B.Workspace.init(allocator, std.testing.io, 4);
        defer ws.deinit();
        // m*n*k above the largest MIN_PANEL, below the Direct limit; n < 2 tiles.
        const shapes = [_][3]usize{ .{ 4099, 5, 600 }, .{ 2051, 3, 1500 }, .{ 30001, 1, 300 } };
        for (shapes) |sh| for ([_]Trans{ .no, .transpose }) |ta| for ([_]Trans{ .no, .transpose }) |tb| {
            const m = sh[0];
            const n = sh[1];
            const k = sh[2];
            const lda: usize = if (ta == .no) k else m;
            const ldb: usize = if (tb == .no) n else k;
            const a = try allocator.alloc(T, m * k);
            defer allocator.free(a);
            const b = try allocator.alloc(T, n * k);
            defer allocator.free(b);
            const c1 = try allocator.alloc(T, m * n);
            defer allocator.free(c1);
            const cn = try allocator.alloc(T, m * n);
            defer allocator.free(cn);
            xblas.fill(T, a, 43);
            xblas.fill(T, b, 44);
            @memset(c1, std.math.nan(T));
            try B.gemmRaw(&ws1, ta, tb, c1.ptr, n, a.ptr, lda, b.ptr, ldb, m, n, k, 1.5, 0, 1);
            // Spot-check rows against a naive f64 reference.
            var i: usize = 0;
            while (i < m) : (i += 997) {
                for (0..n) |j| {
                    var acc: f64 = 0;
                    var mag: f64 = 0;
                    for (0..k) |p| {
                        const av: f64 = a[if (ta == .no) i * lda + p else p * lda + i];
                        const bv: f64 = b[if (tb == .no) p * ldb + j else j * ldb + p];
                        acc += av * bv;
                        mag += @abs(av * bv);
                    }
                    const got: f64 = c1[i * n + j];
                    // Error bound relative to sum |a*b| (the sum can cancel).
                    const tol = 1.5 * mag * @as(f64, if (T == f32) 1e-5 else 1e-13);
                    try std.testing.expectApproxEqAbs(1.5 * acc, got, tol);
                }
            }
            for ([_]usize{ 2, 3, 4 }) |nt| {
                @memset(cn, std.math.nan(T));
                try B.gemmRaw(&ws, ta, tb, cn.ptr, n, a.ptr, lda, b.ptr, ldb, m, n, k, 1.5, 0, nt);
                try std.testing.expectEqualSlices(T, c1, cn);
            }
        };
    }
}

test "blas3 threaded TRMM/TRSM with few RHS (threaded updates)" {
    inline for (.{ f64, ComplexF64 }) |T| {
        const trs: []const Trans = if (T == ComplexF64) &.{ .no, .conjugate } else &.{ .no, .transpose };
        try xblas.triCheck(T, true, trs, &.{.left}, 600, 8);
        try xblas.triCheck(T, false, trs, &.{.left}, 600, 8);
        try xblas.triCheck(T, true, trs, &.{.right}, 8, 600);
        try xblas.triCheck(T, false, trs, &.{.right}, 8, 600);
    }
}

test "blas3 complex right TRSM with few rows (diagonal-block row tails)" {
    // Rows outside the SIMD row blocks of the right-side diagonal solves take
    // a scalar tail; m < 2 * vector width exercises only that tail.
    inline for (.{ ComplexF64, ComplexF32 }) |T| {
        const trs: []const Trans = &.{ .no, .transpose, .conjugate };
        for ([_]usize{ 1, 3 }) |m| for ([_]usize{ 16, 17, 40 }) |n| {
            try xblas.triCheck(T, false, trs, &.{.right}, m, n);
            try xblas.triCheck(T, true, trs, &.{.right}, m, n);
        };
    }
}

test "blas3 TRMM/TRSM results are bitwise identical across thread counts" {
    const allocator = std.testing.allocator;
    inline for (.{ f64, f32, ComplexF64, ComplexF32 }) |T| {
        const B = Blas3(T);
        var ws = try B.Workspace.init(allocator, std.testing.io, 4);
        defer ws.deinit();
        // Odd sizes and, for the left side, more columns than one NC chunk.
        const shapes = [_][2]usize{ .{ 200, 100 }, .{ 100, 200 }, .{ 600, 8 }, .{ 700, 90 }, .{ 37, 300 }, .{ 300, 37 }, .{ 24, 4133 }, .{ 300, 24 }, .{ 300, 40 } };
        for (shapes) |sh| for ([_]Side{ .left, .right }) |side| for ([_]Uplo{ .lower, .upper }) |uplo| for ([_]bool{ true, false }) |is_trmm| {
            const m = sh[0];
            const n = sh[1];
            const ad = if (side == .left) m else n;
            const a = try allocator.alloc(T, ad * ad);
            defer allocator.free(a);
            const x1 = try allocator.alloc(T, m * n);
            defer allocator.free(x1);
            const x4 = try allocator.alloc(T, m * n);
            defer allocator.free(x4);
            const x0 = try allocator.alloc(T, m * n);
            defer allocator.free(x0);
            xblas.fill(T, a, 51);
            for (0..ad) |i| for (0..ad) |j| {
                if (i == j) a[i * ad + j] = xblas.scalar(T, 4, 0.5) else {
                    const z = xblas.cval(T, a[i * ad + j]);
                    a[i * ad + j] = xblas.scalar(T, z.re / @as(f64, @floatFromInt(ad)), z.im / @as(f64, @floatFromInt(ad)));
                }
            };
            xblas.fill(T, x0, 52);
            @memcpy(x1, x0);
            const one = xblas.scalar(T, 1, 0);
            if (is_trmm) {
                try B.trmmRaw(&ws, side, uplo, .no, .non_unit, a.ptr, ad, x1.ptr, n, m, n, one, 1);
            } else {
                try B.trsmRaw(&ws, side, uplo, .no, .non_unit, a.ptr, ad, x1.ptr, n, m, n, one, 1);
            }
            // Odd thread counts give strip widths that are not multiples of
            // the widest diagonal-block chunk (e.g. 24 columns over 3).
            for ([_]usize{ 2, 3, 4 }) |nt| {
                @memcpy(x4, x0);
                if (is_trmm) {
                    try B.trmmRaw(&ws, side, uplo, .no, .non_unit, a.ptr, ad, x4.ptr, n, m, n, one, nt);
                } else {
                    try B.trsmRaw(&ws, side, uplo, .no, .non_unit, a.ptr, ad, x4.ptr, n, m, n, one, nt);
                }
                try std.testing.expectEqualSlices(T, x1, x4);
            }
        };
    }
}

test "blas3 threaded SYRK/HERK spanning several NC panels match serial (balanced strips)" {
    const allocator = std.testing.allocator;
    inline for (.{ f64, ComplexF64 }) |T| {
        const B = Blas3(T);
        var ws = try B.Workspace.init(allocator, std.testing.io, 4);
        defer ws.deinit();
        const n: usize = B.NC + 77;
        const k: usize = 24;
        const a = try allocator.alloc(T, n * k);
        defer allocator.free(a);
        const c1 = try allocator.alloc(T, n * n);
        defer allocator.free(c1);
        const c4 = try allocator.alloc(T, n * n);
        defer allocator.free(c4);
        xblas.fill(T, a, 61);
        for ([_]Uplo{ .lower, .upper }) |uplo| {
            @memset(c1, xblas.scalar(T, 0, 0));
            try B.syrkRaw(&ws, uplo, .no, c1.ptr, n, a.ptr, k, n, k, xblas.scalar(T, 1, 0), xblas.scalar(T, 0, 0), 1);
            // Repeat: a packed-B slot race would show up as run-to-run noise.
            for (0..3) |_| {
                @memset(c4, xblas.scalar(T, 0, 0));
                try B.syrkRaw(&ws, uplo, .no, c4.ptr, n, a.ptr, k, n, k, xblas.scalar(T, 1, 0), xblas.scalar(T, 0, 0), 4);
                try std.testing.expectEqualSlices(T, c1, c4);
            }
        }
    }
}

test "blas3 threaded GEMM matches serial" {
    const allocator = std.testing.allocator;
    var ws1 = try f64blas.Workspace.init(allocator, std.testing.io, 1);
    defer ws1.deinit();
    var ws4 = try f64blas.Workspace.init(allocator, std.testing.io, 4);
    defer ws4.deinit();
    const m = 131;
    const n = 127;
    const k = 119;
    var a: [m * k]f64 = undefined;
    var b: [k * n]f64 = undefined;
    var c1: [m * n]f64 = undefined;
    var c4: [m * n]f64 = undefined;
    for (&a, 0..) |*v, i| v.* = @sin(@as(f64, @floatFromInt(i + 1)));
    for (&b, 0..) |*v, i| v.* = @cos(@as(f64, @floatFromInt(i + 1)));
    @memset(&c1, 0);
    @memset(&c4, 0);
    try f64blas.gemmNn(&ws1, &c1, n, &a, k, &b, n, m, n, k, 1, 0, 1);
    try f64blas.gemmNn(&ws4, &c4, n, &a, k, &b, n, m, n, k, 1, 0, 4);
    // Workers compute whole row blocks in serial order: results are identical.
    for (c1, c4) |x, y| try std.testing.expectEqual(x, y);
}

test "blas3 packed-B direct-A GEMM is bitwise identical across thread counts" {
    const allocator = std.testing.allocator;
    const cases = [_]struct { T: type, m: usize, n: usize, k: usize }{
        .{ .T = f64, .m = 512, .n = 503, .k = 600 },
        .{ .T = f32, .m = 512, .n = 505, .k = 1100 },
        .{ .T = f64, .m = 128, .n = 2101, .k = 600 },
        .{ .T = f32, .m = 128, .n = 2063, .k = 1100 },
        // Tall and narrow (n = 0 means 4*NR + 3, i.e. 5 NR panels): with
        // more threads than panels the workers also split rows.
        .{ .T = f64, .m = 6007, .n = 0, .k = 1100 },
        .{ .T = f32, .m = 6007, .n = 0, .k = 1100 },
    };
    inline for (cases) |cs| {
        const B = Blas3(cs.T);
        const m = cs.m;
        const n = if (cs.n == 0) 4 * B.NR + 3 else cs.n;
        const k = cs.k;
        // Every case must skip the direct kernels and reach bpackDirectA.
        try std.testing.expect(m * n * k > B.Direct.work_limit);
        const a = try allocator.alloc(cs.T, m * k);
        defer allocator.free(a);
        const b = try allocator.alloc(cs.T, n * k);
        defer allocator.free(b);
        const c1 = try allocator.alloc(cs.T, m * n);
        defer allocator.free(c1);
        const cn = try allocator.alloc(cs.T, m * n);
        defer allocator.free(cn);
        var ws1 = try B.Workspace.init(allocator, std.testing.io, 1);
        defer ws1.deinit();
        var ws8 = try B.Workspace.init(allocator, std.testing.io, 8);
        defer ws8.deinit();
        for (a, 0..) |*v, i| v.* = @floatCast(@sin(@as(f64, @floatFromInt(i + 1))));
        for (b, 0..) |*v, i| v.* = @floatCast(@cos(@as(f64, @floatFromInt(i + 1))));
        const prod = try allocator.alloc(f64, m * n);
        defer allocator.free(prod);
        inline for ([_]Trans{ .no, .transpose }) |tb| {
            const ldb = if (tb == .no) n else k;
            // f64 reference product A*op(B), computed once per op(B) and
            // combined with each alpha/beta below (thread-count identity
            // alone would miss a bug common to every partition). Only every
            // 7th row and the last rows are checked, to bound the cost.
            for (0..m) |ii| {
                if (!bpackTestRefRow(ii, m)) continue;
                for (0..n) |jj| {
                    var acc: f64 = 0;
                    for (0..k) |q| {
                        const bv = if (tb == .no) b[q * ldb + jj] else b[jj * ldb + q];
                        acc += @as(f64, a[ii * k + q]) * @as(f64, bv);
                    }
                    prod[ii * n + jj] = acc;
                }
            }
            // alpha == 1 and alpha == -1 run separate bpackWorkerImpl
            // specializations, and beta == 0 must overwrite C (filled with NaN)
            // rather than scale it.
            const alpha_beta = [_][2]cs.T{ .{ 1.3, -0.4 }, .{ 1, 0 }, .{ -1, 1 }, .{ -1, 0 }, .{ 0.7, 1 } };
            for (alpha_beta) |ab| {
                const alpha = ab[0];
                const beta = ab[1];
                bpackTestFillC(cs.T, c1, beta);
                try B.gemmRaw(&ws1, .no, tb, c1.ptr, n, a.ptr, k, b.ptr, ldb, m, n, k, alpha, beta, 1);
                bpackTestFillC(cs.T, cn, beta);
                var max_err: f64 = 0;
                var max_ref: f64 = 1;
                for (prod, c1, cn, 0..) |pv, got, c0, idx| {
                    if (!bpackTestRefRow(idx / n, m)) continue;
                    var r = @as(f64, alpha) * pv;
                    if (beta != 0) r += @as(f64, beta) * @as(f64, c0);
                    // @max ignores NaN, so reject it explicitly.
                    if (std.math.isNan(got)) return error.TestUnexpectedResult;
                    max_err = @max(max_err, @abs(@as(f64, got) - r));
                    max_ref = @max(max_ref, @abs(r));
                }
                try std.testing.expect(max_err <= @sqrt(std.math.floatEps(cs.T)) * max_ref);
                for ([_]usize{ 2, 3, 4, 6, 8 }) |nt| {
                    bpackTestFillC(cs.T, cn, beta);
                    try B.gemmRaw(&ws8, .no, tb, cn.ptr, n, a.ptr, k, b.ptr, ldb, m, n, k, alpha, beta, nt);
                    try std.testing.expectEqualSlices(cs.T, c1, cn);
                }
            }
        }
    }
}

/// Rows the packed-B test checks against its reference: every 7th row and
/// the last 9 (row-tile and row-group tails).
fn bpackTestRefRow(row: usize, m: usize) bool {
    return row % 7 == 0 or row + 9 >= m;
}

/// Initial C for the packed-B tests: NaN when beta == 0 (it must be
/// overwritten, not scaled), deterministic data otherwise.
fn bpackTestFillC(comptime T: type, c: []T, beta: T) void {
    if (beta == 0) {
        @memset(c, std.math.nan(T));
    } else {
        xblas.fill(T, c, 283);
    }
}

// Pull in the tests of every imported module explicitly.
test {
    _ = pool;
    _ = config;
    _ = scalar_ops;
    _ = complex_mod;
    _ = matrix;
    _ = linalg;
    _ = blas12;
    _ = f80_parse;
    _ = sparse;
    _ = @import("layout_test.zig");
    _ = @import("blas12_test.zig");
    _ = @import("factorizations.zig");
    _ = @import("factors.zig");
    _ = @import("spectral.zig");
    _ = @import("api_test.zig");
    _ = @import("types_spec.zig");
}

test "blas3 wider built-in floats run every kernel" {
    // Calling the kernels forces them to compile (Zig analyses lazily) and
    // checks results: L = [[2,0],[1,4]], X = L·[1,2]ᵀ.
    inline for (.{ f80, f128, c_longdouble }) |T| {
        const B = Blas3(T);
        var ws = try B.Workspace.init(std.testing.allocator, std.testing.io, 2);
        defer ws.deinit();
        var a = [_]T{ 1, 2, 3, 4 };
        var c: [4]T = @splat(0);
        try B.gemmNn(&ws, &c, 2, &a, 2, &a, 2, 2, 2, 2, 1, 0, 2);
        try std.testing.expectEqual([4]T{ 7, 10, 15, 22 }, c);
        try B.gemmNt(&ws, &c, 2, &a, 2, &a, 2, 2, 2, 2, 1, 0, 1);
        try std.testing.expectEqual([4]T{ 5, 11, 11, 25 }, c);
        c = @splat(0);
        try B.syrkLower(&ws, &c, 2, &a, 2, 2, 2, 1, 0, 2);
        try std.testing.expectEqual([4]T{ 5, 0, 11, 25 }, c);
        var l = [_]T{ 2, 0, 1, 4 };
        var x = [_]T{ 2, 9 };
        try B.trsmLower(&ws, &l, 2, &x, 1, 2, 1, 1, 1);
        try std.testing.expectEqual([2]T{ 1, 2 }, x);
        var u = [_]T{ 4, 1, 0, 2 };
        x = .{ 6, 4 };
        try B.trsmUpper(&ws, &u, 2, &x, 1, 2, 1, 1, 1);
        try std.testing.expectEqual([2]T{ 1, 2 }, x);
    }
}

test "blas3 generic scalar Dual syrk/trsm" {
    const DB = Blas3(Dual);
    const allocator = std.testing.allocator;
    var ws = try DB.Workspace.init(allocator, std.testing.io, 1);
    defer ws.deinit();

    // SYRK lower with dual values.
    var a = [_]Dual{
        .{ .val = 1, .der = 1 }, .{ .val = 2, .der = 0 },
        .{ .val = 3, .der = 0 }, .{ .val = 4, .der = 0 },
    };
    var c = [4]Dual{ Dual.zero(), Dual.zero(), Dual.zero(), Dual.zero() };
    try DB.syrkLower(&ws, &c, 2, &a, 2, 2, 2, Dual.one(), Dual.zero(), 1);
    try std.testing.expectApproxEqAbs(@as(f64, 5), c[0].val, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2), c[0].der, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 11), c[2].val, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3), c[2].der, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 25), c[3].val, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0), c[3].der, 1e-12);

    // TRSM lower with a dual coefficient in the matrix.
    var l = [_]Dual{
        .{ .val = 2, .der = 1 }, .{ .val = 0, .der = 0 },
        .{ .val = 1, .der = 0 }, .{ .val = 4, .der = 0 },
    };
    var x = [_]Dual{
        .{ .val = 4, .der = 0 },
        .{ .val = 9, .der = 0 },
    };
    try DB.trsmLower(&ws, &l, 2, &x, 1, 2, 1, Dual.one(), 1);
    try std.testing.expectApproxEqAbs(@as(f64, 2), x[0].val, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, -1), x[0].der, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.75), x[1].val, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), x[1].der, 1e-12);
}

fn fillTest(buf: []f64, seed: usize) void {
    for (buf, 0..) |*v, i| v.* = @sin(@as(f64, @floatFromInt(i * 7 + seed + 1)));
}

test "blas3 GEMM with k spanning multiple KC panels" {
    const allocator = std.testing.allocator;
    var ws = try f64blas.Workspace.init(allocator, std.testing.io, 4);
    defer ws.deinit();
    // k > 2*KC exercises the K-panel loop (regression: panels were skipped).
    const m = 37;
    const n = 29;
    const k = 2 * f64blas.KC + 61;
    const a = try allocator.alloc(f64, m * k);
    defer allocator.free(a);
    const b = try allocator.alloc(f64, k * n);
    defer allocator.free(b);
    const c = try allocator.alloc(f64, m * n);
    defer allocator.free(c);
    fillTest(a, 0);
    fillTest(b, 3);
    for ([_]usize{ 1, 4 }) |nt| {
        fillTest(c, 5);
        try f64blas.gemmNn(&ws, c.ptr, n, a.ptr, k, b.ptr, n, m, n, k, 1.5, 0.5, nt);
        for (0..m) |i| for (0..n) |j| {
            var s: f64 = 0;
            for (0..k) |q| s += a[i * k + q] * b[q * n + j];
            const c0 = @sin(@as(f64, @floatFromInt((i * n + j) * 7 + 5 + 1)));
            try std.testing.expectApproxEqAbs(1.5 * s + 0.5 * c0, c[i * n + j], 1e-9);
        };
    }
}

test "blas3 SYRK with k spanning multiple KC panels" {
    const allocator = std.testing.allocator;
    var ws = try f64blas.Workspace.init(allocator, std.testing.io, 4);
    defer ws.deinit();
    const n = 45;
    const k = f64blas.KC + 44;
    const a = try allocator.alloc(f64, n * k);
    defer allocator.free(a);
    const c = try allocator.alloc(f64, n * n);
    defer allocator.free(c);
    fillTest(a, 11);
    for ([_]usize{ 1, 4 }) |nt| {
        @memset(c, 0);
        try f64blas.syrkLower(&ws, c.ptr, n, a.ptr, k, n, k, 1, 0, nt);
        for (0..n) |i| for (0..i + 1) |j| {
            var s: f64 = 0;
            for (0..k) |q| s += a[i * k + q] * a[j * k + q];
            try std.testing.expectApproxEqAbs(s, c[i * n + j], 1e-9);
        };
    }
}

test "blas3 TRSM lower/upper large blocked solve" {
    const allocator = std.testing.allocator;
    var ws = try f64blas.Workspace.init(allocator, std.testing.io, 1);
    defer ws.deinit();
    // n > KC so the trailing GEMM update spans multiple K panels.
    const n = f64blas.KC + 3 * f64blas.NB_TRSM + 5;
    const nrhs = 7;
    const l = try allocator.alloc(f64, n * n);
    defer allocator.free(l);
    const x = try allocator.alloc(f64, n * nrhs);
    defer allocator.free(x);
    const xt = try allocator.alloc(f64, n * nrhs);
    defer allocator.free(xt);
    for (0..n) |i| for (0..n) |j| {
        l[i * n + j] = if (i == j) 4.0 else 0.1 * @sin(@as(f64, @floatFromInt(i * n + j + 1))) / @as(f64, @floatFromInt(n));
    };
    fillTest(xt, 2);
    for ([_]bool{ false, true }) |upper| {
        // x = T * xt using the relevant triangle, then solve back.
        for (0..n) |i| for (0..nrhs) |c| {
            var s: f64 = 0;
            for (0..n) |j| {
                if ((!upper and j <= i) or (upper and j >= i)) s += l[i * n + j] * xt[j * nrhs + c];
            }
            x[i * nrhs + c] = s;
        };
        if (upper) {
            try f64blas.trsmUpper(&ws, l.ptr, n, x.ptr, nrhs, n, nrhs, 1, 1);
        } else {
            try f64blas.trsmLower(&ws, l.ptr, n, x.ptr, nrhs, n, nrhs, 1, 1);
        }
        for (x, xt) |got, want| try std.testing.expectApproxEqAbs(want, got, 1e-10);
    }
}

test "blas3 TRSM alpha=0 zero-fills X" {
    const allocator = std.testing.allocator;
    var ws = try f64blas.Workspace.init(allocator, std.testing.io, 1);
    defer ws.deinit();
    var l = [_]f64{ 2, 0, 1, 4 };
    var x = [_]f64{ std.math.nan(f64), std.math.inf(f64) };
    try f64blas.trsmLower(&ws, &l, 2, &x, 1, 2, 1, 0, 1);
    try std.testing.expectEqual(@as(f64, 0), x[0]);
    try std.testing.expectEqual(@as(f64, 0), x[1]);
    x = .{ std.math.nan(f64), 1 };
    try f64blas.trsmUpper(&ws, &l, 2, &x, 1, 2, 1, 0, 1);
    try std.testing.expectEqual(@as(f64, 0), x[0]);
    try std.testing.expectEqual(@as(f64, 0), x[1]);
}

test "blas3 Hermitian rank-k updates reject a non-real beta or HERK alpha" {
    const B = Blas3(ComplexF64);
    var ws = try B.Workspace.init(std.testing.allocator, std.testing.io, 1);
    defer ws.deinit();
    var abuf = [_]ComplexF64{ .{ .re = 1, .im = 2 }, .{ .re = 3, .im = -1 } };
    var cbuf = [_]ComplexF64{ .{ .re = 1, .im = 0 }, .{ .re = 0, .im = 0 }, .{ .re = 0, .im = 0 }, .{ .re = 1, .im = 0 } };
    const a = B.MatRef{ .ptr = &abuf, .rows = 2, .cols = 1, .ld = 1, .layout = .row_major };
    const c = B.MatMut{ .ptr = &cbuf, .rows = 2, .cols = 2, .ld = 2, .layout = .row_major };
    const one = ComplexF64{ .re = 1, .im = 0 };
    const cplx = ComplexF64{ .re = 1, .im = 0.5 };
    // HERK: complex alpha or beta.
    try std.testing.expectError(error.InvalidArgument, B.rankkStrided(&ws, c, true, true, a, false, false, null, false, false, cplx, one, 1));
    try std.testing.expectError(error.InvalidArgument, B.rankkStrided(&ws, c, true, true, a, false, false, null, false, false, one, cplx, 1));
    // HER2K: complex beta is rejected, complex alpha is valid.
    try std.testing.expectError(error.InvalidArgument, B.rankkStrided(&ws, c, true, true, a, false, false, a, false, false, one, cplx, 1));
    try B.rankkStrided(&ws, c, true, true, a, false, false, a, false, false, cplx, one, 1);
    // Symmetric updates accept any complex scalars.
    try B.rankkStrided(&ws, c, true, false, a, false, false, null, false, false, cplx, cplx, 1);
}

test "blas3 invalid thread count is rejected" {
    const allocator = std.testing.allocator;
    var ws = try f64blas.Workspace.init(allocator, std.testing.io, 1);
    defer ws.deinit();
    var a = [_]f64{1};
    var c = [_]f64{0};
    try std.testing.expectError(error.InvalidThreadCount, f64blas.gemmNn(&ws, &c, 1, &a, 1, &a, 1, 1, 1, 1, 1, 0, 4));
    try std.testing.expectError(error.InvalidThreadCount, f64blas.gemmNn(&ws, &c, 1, &a, 1, &a, 1, 1, 1, 1, 1, 0, 0));
    try std.testing.expectError(error.InvalidThreadCount, f64blas.syrkLower(&ws, &c, 1, &a, 1, 1, 1, 1, 0, 2));
    try std.testing.expectError(error.InvalidThreadCount, f64blas.trsmLower(&ws, &a, 1, &c, 1, 1, 1, 1, 2));
}

test "blas3 leading dimensions must be at least 1 (matches Julia)" {
    const allocator = std.testing.allocator;
    var ws = try f64blas.Workspace.init(allocator, std.testing.io, 1);
    defer ws.deinit();
    var a = [_]f64{1};
    var c = [_]f64{0};
    // k = 0 with lda = 0 used to be accepted.
    try std.testing.expectError(error.DimensionMismatch, f64blas.gemmNn(&ws, &c, 1, &a, 0, &a, 1, 1, 1, 0, 1, 0, 1));
    try std.testing.expectError(error.DimensionMismatch, f64blas.syrkLower(&ws, &c, 1, &a, 0, 1, 0, 1, 0, 1));
    try std.testing.expectError(error.DimensionMismatch, f64blas.trsmLower(&ws, &a, 0, &c, 1, 0, 1, 1, 1));
    // Empty TRSM still validates the thread count.
    try std.testing.expectError(error.InvalidThreadCount, f64blas.trsmUpper(&ws, &a, 1, &c, 1, 0, 1, 1, 0));
}

// ----------------------------------------------------------------------------
// Coverage matrix
//
// Every public kernel is run across scalar types (f64/f32 SIMD path, f16 and
// the custom Dual type on the generic path), threads = 1 and 4, shapes that hit
// empty dims, microkernel edge tiles and multiple MC/NC/KC/NB_TRSM blocks,
// alpha/beta in {0, 1, other} (including the k = 0 / alpha = 0 scaling paths),
// and padded leading dimensions whose padding must never be written. Results
// are compared with reference loops evaluated in a wider type (f64, or Dual
// for Dual so derivatives are checked too).
// ----------------------------------------------------------------------------

const cov = struct {
    fn Wide(comptime T: type) type {
        return if (T == Dual) Dual else f64;
    }
    fn toW(comptime T: type, x: T) Wide(T) {
        return if (T == Dual) x else @floatCast(x);
    }
    fn fromW(comptime T: type, x: Wide(T)) T {
        return if (T == Dual) x else @floatCast(x);
    }
    fn scal(comptime T: type, x: f64) T {
        return fromW(T, if (T == Dual) Dual{ .val = x, .der = 0 } else x);
    }
    fn data(comptime T: type, i: usize, seed: usize) Wide(T) {
        const fi: f64 = @floatFromInt(i);
        const fs: f64 = @floatFromInt(seed);
        const v = @sin(1.3 * fi + 2.1 * fs) + 0.25 * @cos(0.7 * fi - fs);
        return if (T == Dual) Dual{ .val = v, .der = @cos(0.9 * fi + fs) } else v;
    }
    fn mag(comptime T: type, x: Wide(T)) f64 {
        return if (T == Dual) @max(@abs(x.val), @abs(x.der)) else @abs(x);
    }
    fn diff(comptime T: type, x: Wide(T), y: Wide(T)) f64 {
        const d = mag(T, ScalarOps(Wide(T)).sub(x, y));
        // `@max` ignores NaN, so report NaN/Inf mismatches as an infinite error.
        return if (std.math.isNan(d)) std.math.inf(f64) else d;
    }
    fn tol(comptime T: type) f64 {
        return switch (T) {
            f64, Dual => 1e-11,
            f32 => 2e-4,
            f16 => 3e-2,
            else => unreachable,
        };
    }
    fn sentinel(comptime T: type) T {
        return scal(T, 7);
    }
    fn nan(comptime T: type) T {
        return if (T == Dual) Dual{ .val = std.math.nan(f64), .der = std.math.nan(f64) } else std.math.nan(T);
    }
    fn isSentinel(comptime T: type, x: T) bool {
        return if (T == Dual) x.val == 7 and x.der == 0 else x == 7;
    }
    fn sameBits(comptime T: type, x: []const T, y: []const T) bool {
        return std.mem.eql(u8, std.mem.sliceAsBytes(x), std.mem.sliceAsBytes(y));
    }
    fn simd(comptime T: type) bool {
        return T == f32 or T == f64;
    }

    /// Row-major `rows × cols` buffer padded to `ld` with sentinel values.
    fn padded(comptime T: type, rows: usize, cols: usize, ld: usize, seed: usize) ![]T {
        const x = try std.testing.allocator.alloc(T, @max(rows * ld, 1));
        @memset(x, sentinel(T));
        for (0..rows) |i| for (0..cols) |j| {
            x[i * ld + j] = fromW(T, data(T, i * cols + j, seed));
        };
        return x;
    }

    fn paddingIntact(comptime T: type, x: []const T, rows: usize, cols: usize, ld: usize) bool {
        for (0..rows) |i| for (cols..ld) |j| {
            if (!isSentinel(T, x[i * ld + j])) return false;
        };
        return true;
    }

    fn checkGemm(comptime T: type, ws: *Blas3(T).Workspace, transpose: bool, m: usize, n: usize, k: usize, alpha: f64, beta: f64, nt: usize) !void {
        const W = Wide(T);
        const O = ScalarOps(W);
        const ldc = n + 2;
        const lda = k + 1;
        const ldb = if (transpose) k + 3 else n + 3;
        const brows = if (transpose) n else k;
        const bcols = if (transpose) k else n;
        const a = try padded(T, m, k, lda, 11);
        defer std.testing.allocator.free(a);
        const b = try padded(T, brows, bcols, ldb, 12);
        defer std.testing.allocator.free(b);
        const c = try padded(T, m, n, ldc, 13);
        defer std.testing.allocator.free(c);
        if (beta == 0) for (0..m) |i| for (0..n) |j| {
            c[i * ldc + j] = nan(T); // beta = 0 must overwrite, even NaN
        };
        const ref = try std.testing.allocator.alloc(W, @max(m * n, 1));
        defer std.testing.allocator.free(ref);
        const aw = toW(T, scal(T, alpha));
        const bw = toW(T, scal(T, beta));
        var scale: f64 = 1;
        for (0..m) |i| for (0..n) |j| {
            var s = O.zero();
            for (0..k) |q| {
                const bv = if (transpose) b[j * ldb + q] else b[q * ldb + j];
                s = O.add(s, O.mul(toW(T, a[i * lda + q]), toW(T, bv)));
            }
            const r = if (beta == 0) O.mul(aw, s) else O.add(O.mul(aw, s), O.mul(bw, toW(T, c[i * ldc + j])));
            ref[i * n + j] = r;
            scale = @max(scale, 1 + mag(T, r));
        };
        const a0 = try std.testing.allocator.dupe(T, a);
        defer std.testing.allocator.free(a0);
        const b0 = try std.testing.allocator.dupe(T, b);
        defer std.testing.allocator.free(b0);
        const B = Blas3(T);
        if (transpose) {
            try B.gemmNt(ws, c.ptr, ldc, a.ptr, lda, b.ptr, ldb, m, n, k, scal(T, alpha), scal(T, beta), nt);
        } else {
            try B.gemmNn(ws, c.ptr, ldc, a.ptr, lda, b.ptr, ldb, m, n, k, scal(T, alpha), scal(T, beta), nt);
        }
        try std.testing.expect(sameBits(T, a, a0) and sameBits(T, b, b0)); // inputs untouched
        var worst: f64 = 0;
        for (0..m) |i| for (0..n) |j| {
            worst = @max(worst, diff(T, toW(T, c[i * ldc + j]), ref[i * n + j]));
        };
        if (!(worst <= tol(T) * scale) or !paddingIntact(T, c, m, n, ldc)) {
            std.debug.print("gemm {s} T={s} nt={d} m={d} n={d} k={d} alpha={d} beta={d} err={e}\n", .{ if (transpose) "nt" else "nn", @typeName(T), nt, m, n, k, alpha, beta, worst });
            return error.TestUnexpectedResult;
        }
    }

    fn checkSyrk(comptime T: type, ws: *Blas3(T).Workspace, n: usize, k: usize, alpha: f64, beta: f64, nt: usize) !void {
        const W = Wide(T);
        const O = ScalarOps(W);
        const ldc = n + 2;
        const lda = k + 1;
        const a = try padded(T, n, k, lda, 21);
        defer std.testing.allocator.free(a);
        const c = try padded(T, n, n, ldc, 22);
        defer std.testing.allocator.free(c);
        if (beta == 0) for (0..n) |i| for (0..i + 1) |j| {
            c[i * ldc + j] = nan(T);
        };
        const c0 = try std.testing.allocator.dupe(T, c);
        defer std.testing.allocator.free(c0);
        const ref = try std.testing.allocator.alloc(W, @max(n * n, 1));
        defer std.testing.allocator.free(ref);
        const aw = toW(T, scal(T, alpha));
        const bw = toW(T, scal(T, beta));
        var scale: f64 = 1;
        for (0..n) |i| for (0..i + 1) |j| {
            var s = O.zero();
            for (0..k) |q| s = O.add(s, O.mul(toW(T, a[i * lda + q]), toW(T, a[j * lda + q])));
            const r = if (beta == 0) O.mul(aw, s) else O.add(O.mul(aw, s), O.mul(bw, toW(T, c[i * ldc + j])));
            ref[i * n + j] = r;
            scale = @max(scale, 1 + mag(T, r));
        };
        const a0 = try std.testing.allocator.dupe(T, a);
        defer std.testing.allocator.free(a0);
        try Blas3(T).syrkLower(ws, c.ptr, ldc, a.ptr, lda, n, k, scal(T, alpha), scal(T, beta), nt);
        try std.testing.expect(sameBits(T, a, a0)); // input untouched
        var worst: f64 = 0;
        var upper_ok = true;
        for (0..n) |i| {
            for (0..i + 1) |j| worst = @max(worst, diff(T, toW(T, c[i * ldc + j]), ref[i * n + j]));
            // Strict upper triangle and padding are untouched.
            for (i + 1..ldc) |j| {
                if (!std.meta.eql(c[i * ldc + j], c0[i * ldc + j])) upper_ok = false;
            }
        }
        if (!(worst <= tol(T) * scale) or !upper_ok) {
            std.debug.print("syrk T={s} nt={d} n={d} k={d} alpha={d} beta={d} err={e} upper_ok={}\n", .{ @typeName(T), nt, n, k, alpha, beta, worst, upper_ok });
            return error.TestUnexpectedResult;
        }
    }

    fn checkTrsm(comptime T: type, ws: *Blas3(T).Workspace, upper: bool, n: usize, nrhs: usize, alpha: f64, nt: usize) !void {
        const W = Wide(T);
        const O = ScalarOps(W);
        const ldl = n + 1;
        const ldx = nrhs + 2;
        const l = try padded(T, n, n, ldl, 31);
        defer std.testing.allocator.free(l);
        const fnn: f64 = @floatFromInt(@max(n, 1));
        for (0..n) |i| for (0..n) |j| {
            const p = &l[i * ldl + j];
            if ((upper and j < i) or (!upper and j > i)) {
                p.* = sentinel(T); // must never be read
            } else if (i == j) {
                p.* = fromW(T, O.add(toW(T, p.*), toW(T, scal(T, 4))));
            } else {
                p.* = fromW(T, O.div(toW(T, p.*), toW(T, scal(T, fnn))));
            }
        };
        const xt = try std.testing.allocator.alloc(W, @max(n * nrhs, 1));
        defer std.testing.allocator.free(xt);
        for (0..n * nrhs) |i| xt[i] = data(T, i, 32);
        const x = try std.testing.allocator.alloc(T, @max(n * ldx, 1));
        defer std.testing.allocator.free(x);
        @memset(x, sentinel(T));
        // X = alpha^-1 * tri(L) * Xt, so the solve returns Xt (or 0 if alpha = 0).
        for (0..n) |i| for (0..nrhs) |cc| {
            var s = O.zero();
            const lo = if (upper) i else 0;
            const hi = if (upper) n else i + 1;
            for (lo..hi) |j| s = O.add(s, O.mul(toW(T, l[i * ldl + j]), xt[j * nrhs + cc]));
            x[i * ldx + cc] = if (alpha == 0) nan(T) else fromW(T, O.div(s, toW(T, scal(T, alpha))));
        };
        const l0 = try std.testing.allocator.dupe(T, l);
        defer std.testing.allocator.free(l0);
        const B = Blas3(T);
        if (upper) {
            try B.trsmUpper(ws, l.ptr, ldl, x.ptr, ldx, n, nrhs, scal(T, alpha), nt);
        } else {
            try B.trsmLower(ws, l.ptr, ldl, x.ptr, ldx, n, nrhs, scal(T, alpha), nt);
        }
        try std.testing.expect(sameBits(T, l, l0)); // input untouched
        var worst: f64 = 0;
        var scale: f64 = 1;
        for (0..n) |i| for (0..nrhs) |cc| {
            const want = if (alpha == 0) O.zero() else xt[i * nrhs + cc];
            scale = @max(scale, 1 + mag(T, want));
            worst = @max(worst, diff(T, toW(T, x[i * ldx + cc]), want));
        };
        if (!(worst <= tol(T) * scale) or !paddingIntact(T, x, n, nrhs, ldx)) {
            std.debug.print("trsm {s} T={s} nt={d} n={d} nrhs={d} alpha={d} err={e}\n", .{ if (upper) "upper" else "lower", @typeName(T), nt, n, nrhs, alpha, worst });
            return error.TestUnexpectedResult;
        }
    }

    const AB = struct { f64, f64 };
    const ab_small = [_]AB{ .{ 1, 0 }, .{ 1, 1 }, .{ -0.5, 0.5 }, .{ 0, 0 }, .{ 0, 1 }, .{ 0, 0.5 } };
    const ab_big = [_]AB{ .{ 1, 0 }, .{ -0.5, 0.5 } };

    fn runType(comptime T: type) !void {
        const B = Blas3(T);
        const MC = B.MC;
        const NC = B.NC;
        const KC = B.KC;
        const NB = B.NB_TRSM;
        const small_gemm = [_][3]usize{ .{ 0, 3, 2 }, .{ 3, 0, 2 }, .{ 3, 4, 0 }, .{ 1, 1, 1 }, .{ 5, 3, 2 }, .{ 7, 17, 9 }, .{ 13, 11, 6 } };
        const big_gemm = [_][3]usize{
            .{ MC + 7, 13, 9 },
            .{ 13, NC + 9, 9 },
            .{ 13, 17, KC + 5 },
            .{ 128, 256, 128 },
        };
        const small_syrk = [_][2]usize{ .{ 0, 3 }, .{ 3, 0 }, .{ 1, 1 }, .{ 5, 3 }, .{ 7, 9 }, .{ 13, 4 } };
        const big_syrk = [_][2]usize{
            .{ MC + 7, 13 },
            .{ NC + 9, 1 },
            .{ 13, KC + 3 },
            .{ 256, 63 },
        };
        const small_trsm = [_][2]usize{ .{ 0, 3 }, .{ 3, 0 }, .{ 1, 1 }, .{ 5, 3 }, .{ 9, 2 } };
        const big_trsm = if (T == f64 or T == f32)
            // (NB + 5, NC + 5): left-side threaded TRSM with nrhs > NC (multi-chunk).
            [_][2]usize{ .{ NB + 5, 13 }, .{ 3 * NB + 7, 9 }, .{ 3 * NB + 7, 64 }, .{ NB + 5, NC + 5 } }
        else
            [_][2]usize{ .{ NB + 5, 13 }, .{ 3 * NB + 7, 9 } };
        // f16 accumulates in f16, so only the small shapes are numerically meaningful.
        const big = T != f16;

        var ws = try B.Workspace.init(std.testing.allocator, std.testing.io, 4);
        defer ws.deinit();
        for ([_]usize{ 1, 4 }) |nt| {
            for ([_]bool{ false, true }) |tr| {
                for (small_gemm) |s| for (ab_small) |p| try checkGemm(T, &ws, tr, s[0], s[1], s[2], p[0], p[1], nt);
                if (big) for (big_gemm) |s| for (ab_big) |p| try checkGemm(T, &ws, tr, s[0], s[1], s[2], p[0], p[1], nt);
            }
            for (small_syrk) |s| for (ab_small) |p| try checkSyrk(T, &ws, s[0], s[1], p[0], p[1], nt);
            if (big) for (big_syrk) |s| for (ab_big) |p| try checkSyrk(T, &ws, s[0], s[1], p[0], p[1], nt);
            for ([_]bool{ false, true }) |up| for ([_]f64{ 1, 0, -0.5 }) |alpha| {
                for (small_trsm) |s| try checkTrsm(T, &ws, up, s[0], s[1], alpha, nt);
                if (big) for (big_trsm) |s| try checkTrsm(T, &ws, up, s[0], s[1], alpha, nt);
            };
        }
        // The nt = 4 big shapes must really have run on 4 workers.
        if (big and !builtin.single_threaded) try std.testing.expectEqual(@as(usize, 4), ws.pool.nthreads);
    }
};

test "coverage matrix f64 (SIMD) threads 1/4" {
    try cov.runType(f64);
}

test "coverage matrix f32 (SIMD) threads 1/4" {
    try cov.runType(f32);
}

test "coverage matrix f16 (generic) threads 1/4" {
    try cov.runType(f16);
}

test "coverage matrix Dual (generic, derivatives) threads 1/4" {
    try cov.runType(Dual);
}

test "argument validation for every kernel" {
    const allocator = std.testing.allocator;
    var ws = try f64blas.Workspace.init(allocator, std.testing.io, 2);
    defer ws.deinit();
    var v: [16]f64 = @splat(0);
    const p = &v;
    const E = error.DimensionMismatch;
    inline for (.{ f64blas.gemmNn, f64blas.gemmNt }) |f| {
        try std.testing.expectError(E, f(&ws, p, 1, p, 2, p, 2, 2, 2, 2, 1, 0, 1)); // ldc < n
        try std.testing.expectError(E, f(&ws, p, 2, p, 1, p, 2, 2, 2, 2, 1, 0, 1)); // lda < k
        try std.testing.expectError(E, f(&ws, p, 2, p, 2, p, 1, 2, 2, 2, 1, 0, 1)); // ldb too small
        try std.testing.expectError(error.InvalidThreadCount, f(&ws, p, 2, p, 2, p, 2, 2, 2, 2, 1, 0, 3));
    }
    try std.testing.expectError(E, f64blas.syrkLower(&ws, p, 1, p, 2, 2, 2, 1, 0, 1));
    try std.testing.expectError(E, f64blas.syrkLower(&ws, p, 2, p, 1, 2, 2, 1, 0, 1));
    try std.testing.expectError(error.InvalidThreadCount, f64blas.syrkLower(&ws, p, 2, p, 2, 2, 2, 1, 0, 0));
    inline for (.{ f64blas.trsmLower, f64blas.trsmUpper }) |f| {
        try std.testing.expectError(E, f(&ws, p, 1, p, 2, 2, 2, 1, 1)); // ldl < n
        try std.testing.expectError(E, f(&ws, p, 2, p, 1, 2, 2, 1, 1)); // ldx < nrhs
        try std.testing.expectError(error.InvalidThreadCount, f(&ws, p, 2, p, 2, 2, 2, 1, 3));
    }
}

test "workspace init edge cases" {
    // max_threads = 0 is clamped to 1.
    var ws = try f64blas.Workspace.init(std.testing.allocator, std.testing.io, 0);
    try std.testing.expectEqual(@as(usize, 1), ws.max_threads);
    ws.deinit();
    // A huge max_threads only allocates panels for the workers that can run.
    var big = try f64blas.Workspace.init(std.testing.allocator, std.testing.io, std.math.maxInt(usize));
    try std.testing.expectEqual(@as(usize, max_workers * f64blas.MC), big.a.len / f64blas.KC);
    big.deinit();
    // Failure of the second allocation frees the first (errdefer path).
    for ([_]usize{ 1, 2 }) |fail_index| {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_index });
        try std.testing.expectError(error.OutOfMemory, f64blas.Workspace.init(failing.allocator(), std.testing.io, 2));
        try std.testing.expectEqual(failing.allocations, failing.deallocations);
    }
}

test "complex TRSM with tiny or huge diagonals stays finite" {
    const B = Blas3(ComplexF64);
    var ws = try B.Workspace.init(std.testing.allocator, std.testing.io, 1);
    defer ws.deinit();
    // 1e308 (parts within 2x of floatMax): Smith's denominator overflowed
    // and the diagonal's reciprocal came out 0.
    for ([_]f64{ 1e-170, 1e200, 1e308 }) |d| {
        var l = [_]ComplexF64{.{ .re = d, .im = d }};
        var x = [_]ComplexF64{.{ .re = d, .im = d }};
        try B.trsmRaw(&ws, .left, .lower, .no, .non_unit, &l, 1, &x, 1, 1, 1, .{ .re = 1, .im = 0 }, 1);
        try std.testing.expectApproxEqRel(@as(f64, 1), x[0].re, 1e-14);
        try std.testing.expectApproxEqAbs(@as(f64, 0), x[0].im, 1e-14);
        x = .{.{ .re = d, .im = d }};
        try B.trsmRaw(&ws, .right, .upper, .no, .non_unit, &l, 1, &x, 1, 1, 1, .{ .re = 1, .im = 0 }, 1);
        try std.testing.expectApproxEqRel(@as(f64, 1), x[0].re, 1e-14);
    }
    // The blocked kernels precompute diagonal reciprocals (complexRecipParts).
    const nb = 24;
    var lb: [nb * nb]ComplexF64 = undefined;
    var xb: [nb * nb]ComplexF64 = undefined;
    for ([_]f64{ 1e-170, 1e200, 1e308 }) |d| {
        for ([_]Side{ .left, .right }) |side| {
            for ([_]Uplo{ .lower, .upper }) |uplo| {
                @memset(&lb, .{ .re = 0, .im = 0 });
                for (0..nb) |i| lb[i * nb + i] = .{ .re = d, .im = d };
                @memset(&xb, .{ .re = d, .im = d });
                try B.trsmRaw(&ws, side, uplo, .no, .non_unit, &lb, nb, &xb, nb, nb, nb, .{ .re = 1, .im = 0 }, 1);
                for (xb) |v| {
                    try std.testing.expectApproxEqRel(@as(f64, 1), v.re, 1e-14);
                    try std.testing.expectApproxEqAbs(@as(f64, 0), v.im, 1e-14);
                }
            }
        }
    }
}

test "TRSM divides by subnormal diagonals without overflow" {
    var ws = try f64blas.Workspace.init(std.testing.allocator, std.testing.io, 1);
    defer ws.deinit();
    var l = [_]f64{1e-309};
    var x = [_]f64{1e-300};
    try f64blas.trsmLower(&ws, &l, 1, &x, 1, 1, 1, 1, 1);
    try std.testing.expect(std.math.isFinite(x[0]));
    try std.testing.expectApproxEqRel(1e-300 / 1e-309, x[0], 1e-14);
    x = .{1e-300};
    try f64blas.trsmUpper(&ws, &l, 1, &x, 1, 1, 1, 1, 1);
    try std.testing.expectApproxEqRel(1e-300 / 1e-309, x[0], 1e-14);
}

test "ensureWorkers spawns the requested workers" {
    var ws = try f64blas.Workspace.init(std.testing.allocator, std.testing.io, 4);
    defer ws.deinit();
    const four: usize = if (builtin.single_threaded) 1 else 4;
    try std.testing.expectEqual(@as(usize, 1), ws.ensureWorkers(1));
    try std.testing.expectEqual(four, ws.ensureWorkers(4));
    // Capped by the workspace's max_threads.
    try std.testing.expectEqual(four, ws.ensureWorkers(9));
}

// ----------------------------------------------------------------------------
// Extended BLAS-3 coverage: GEMM TN/TT/CC, complex scalar coverage, SYRK U/T,
// SYR2K, HERK/HER2K, SYMM/HEMM, TRMM and complete TRSM.
// ----------------------------------------------------------------------------

const xblas = struct {
    fn scalar(comptime T: type, r: f64, im: f64) T {
        if (T == ComplexF64) return .{ .re = r, .im = im };
        if (T == ComplexF32) return .{ .re = @floatCast(r), .im = @floatCast(im) };
        if (T == f16) return @floatCast(r);
        if (T == Dual) return .{ .val = r, .der = im };
        if (T == f64) return r;
        return @floatCast(r);
    }
    fn val(comptime T: type, i: usize, seed: usize) T {
        const x = @sin(@as(f64, @floatFromInt(i * 3 + seed))) * 1.2 +
            @cos(@as(f64, @floatFromInt(i * 5 + seed * 2))) * 0.6;
        if (T == ComplexF64) return .{ .re = x, .im = @cos(@as(f64, @floatFromInt(i * 7 + seed))) };
        if (T == ComplexF32) return .{ .re = @floatCast(x), .im = @floatCast(@cos(@as(f64, @floatFromInt(i * 7 + seed)))) };
        if (T == Dual) return .{ .val = x, .der = @cos(@as(f64, @floatFromInt(i * 2 + seed))) };
        return @floatCast(x);
    }
    fn fill(comptime T: type, buf: []T, seed: usize) void {
        for (buf, 0..) |*v, i| v.* = val(T, i, seed);
    }
    fn cval(comptime T: type, x: T) ComplexF64 {
        if (T == ComplexF64) return .{ .re = x.re, .im = x.im };
        if (T == ComplexF32) return .{ .re = x.re, .im = x.im };
        if (T == f16 or T == f32 or T == f64) return .{ .re = x, .im = 0 };
        if (T == Dual) return .{ .re = x.val, .im = x.der };
        return .{ .re = 0, .im = 0 };
    }
    fn cadd(a: ComplexF64, b: ComplexF64) ComplexF64 {
        return .{ .re = a.re + b.re, .im = a.im + b.im };
    }
    fn csub(a: ComplexF64, b: ComplexF64) ComplexF64 {
        return .{ .re = a.re - b.re, .im = a.im - b.im };
    }
    fn cmul(a: ComplexF64, b: ComplexF64) ComplexF64 {
        return .{ .re = a.re * b.re - a.im * b.im, .im = a.re * b.im + a.im * b.re };
    }
    fn cconj(a: ComplexF64) ComplexF64 {
        return .{ .re = a.re, .im = -a.im };
    }
    fn cabs(a: ComplexF64) f64 {
        return @sqrt(a.re * a.re + a.im * a.im);
    }
    fn close(a: ComplexF64, b: ComplexF64, tol: f64) bool {
        return cabs(csub(a, b)) <= tol * (1 + @max(cabs(a), cabs(b)));
    }

    fn testTol(comptime T: type) f64 {
        return switch (T) {
            f64, Dual => 5e-8,
            ComplexF64 => 1e-10,
            f32, ComplexF32, f16 => 4e-3,
            else => 1e-8,
        };
    }

    fn gemmAll(comptime T: type, comptime transes: []const Trans) !void {
        const B = Blas3(T);
        var ws = try B.Workspace.init(std.testing.allocator, std.testing.io, 4);
        defer ws.deinit();
        const m: usize = 7;
        const n: usize = 5;
        const k: usize = 6;
        for (transes) |ta| {
            for (transes) |tb| {
                const lda: usize = if (ta == .no) k else m;
                const ldb: usize = if (tb == .no) n else k;
                const a = try std.testing.allocator.alloc(T, m * k);
                defer std.testing.allocator.free(a);
                const b = try std.testing.allocator.alloc(T, k * n);
                defer std.testing.allocator.free(b);
                const c0 = try std.testing.allocator.alloc(T, m * n);
                defer std.testing.allocator.free(c0);
                const c = try std.testing.allocator.alloc(T, m * n);
                defer std.testing.allocator.free(c);
                fill(T, a, 1);
                fill(T, b, 2);
                fill(T, c0, 3);
                @memcpy(c, c0);
                const alpha = scalar(T, 1.15, -0.25);
                const beta = scalar(T, -0.2, 0.15);
                try B.gemmRaw(&ws, ta, tb, c.ptr, n, a.ptr, lda, b.ptr, ldb, m, n, k, alpha, beta, 4);
                for (0..m) |i| for (0..n) |j| {
                    var s = ComplexF64{ .re = 0, .im = 0 };
                    for (0..k) |q| {
                        var av = if (ta == .no) cval(T, a[i * lda + q]) else cval(T, a[q * lda + i]);
                        if (ta == .conjugate) av = cconj(av);
                        var bv = if (tb == .no) cval(T, b[q * ldb + j]) else cval(T, b[j * ldb + q]);
                        if (tb == .conjugate) bv = cconj(bv);
                        s = cadd(s, cmul(cval(T, alpha), cmul(av, bv)));
                    }
                    const want = cadd(s, cmul(cval(T, beta), cval(T, c0[i * n + j])));
                    try std.testing.expect(close(cval(T, c[i * n + j]), want, testTol(T)));
                };
            }
        }
    }

    fn rankOne(comptime T: type, comptime kind: enum { syrk, syr2k, herk, her2k }, upper: bool, tr: Trans) !void {
        const B = Blas3(T);
        var ws = try B.Workspace.init(std.testing.allocator, std.testing.io, 4);
        defer ws.deinit();
        const n: usize = 6;
        const k: usize = 5;
        const cols: usize = if (tr == .no) k else n;
        const a = try std.testing.allocator.alloc(T, n * k);
        defer std.testing.allocator.free(a);
        const b = try std.testing.allocator.alloc(T, n * k);
        defer std.testing.allocator.free(b);
        const c0 = try std.testing.allocator.alloc(T, n * n);
        defer std.testing.allocator.free(c0);
        const c = try std.testing.allocator.alloc(T, n * n);
        defer std.testing.allocator.free(c);
        fill(T, a, 4);
        fill(T, b, 5);
        fill(T, c0, 6);
        @memcpy(c, c0);
        const uplo: Uplo = if (upper) .upper else .lower;
        const alpha = scalar(T, 1.1, 0.25);
        switch (kind) {
            .syrk => try B.syrkRaw(&ws, uplo, tr, c.ptr, n, a.ptr, cols, n, k, alpha, scalar(T, 0.4, 0), 4),
            .syr2k => try B.syr2kRaw(&ws, uplo, tr, c.ptr, n, a.ptr, cols, b.ptr, cols, n, k, alpha, scalar(T, 0.4, 0), 4),
            .herk => {
                const ar = if (T == f64 or T == ComplexF64) @as(f64, 1.1) else @as(f32, 1.1);
                const br = if (T == f64 or T == ComplexF64) @as(f64, 0.4) else @as(f32, 0.4);
                try B.herkRaw(&ws, uplo, tr, c.ptr, n, a.ptr, cols, n, k, ar, br, 4);
            },
            .her2k => {
                const br = if (T == f64 or T == ComplexF64) @as(f64, 0.4) else @as(f32, 0.4);
                try B.her2kRaw(&ws, uplo, tr, c.ptr, n, a.ptr, cols, b.ptr, cols, n, k, alpha, br, 4);
            },
        }
        for (0..n) |i| for (0..n) |j| {
            const in_tri = if (upper) i <= j else i >= j;
            if (!in_tri) {
                try std.testing.expect(std.meta.eql(c[i * n + j], c0[i * n + j]));
                continue;
            }
            var s1 = ComplexF64{ .re = 0, .im = 0 };
            var s2 = ComplexF64{ .re = 0, .im = 0 };
            for (0..k) |q| {
                switch (kind) {
                    .syrk => {
                        const trT = tr != .no;
                        const x = if (!trT) cval(T, a[i * cols + q]) else cval(T, a[q * cols + i]);
                        const y = if (!trT) cval(T, a[j * cols + q]) else cval(T, a[q * cols + j]);
                        s1 = cadd(s1, cmul(x, y));
                    },
                    .syr2k => {
                        const trT = tr != .no;
                        const x1 = if (!trT) cval(T, a[i * cols + q]) else cval(T, a[q * cols + i]);
                        const y1 = if (!trT) cval(T, b[j * cols + q]) else cval(T, b[q * cols + j]);
                        const x2 = if (!trT) cval(T, b[i * cols + q]) else cval(T, b[q * cols + i]);
                        const y2 = if (!trT) cval(T, a[j * cols + q]) else cval(T, a[q * cols + j]);
                        s1 = cadd(s1, cmul(x1, y1));
                        s2 = cadd(s2, cmul(x2, y2));
                    },
                    .herk => {
                        const trc = tr != .no;
                        const x = if (!trc) cval(T, a[i * cols + q]) else cconj(cval(T, a[q * cols + i]));
                        const y = if (!trc) cconj(cval(T, a[j * cols + q])) else cval(T, a[q * cols + j]);
                        s1 = cadd(s1, cmul(x, y));
                    },
                    .her2k => {
                        const trc = tr != .no;
                        const x1 = if (!trc) cval(T, a[i * cols + q]) else cconj(cval(T, a[q * cols + i]));
                        const y1 = if (!trc) cconj(cval(T, b[j * cols + q])) else cval(T, b[q * cols + j]);
                        const x2 = if (!trc) cval(T, b[i * cols + q]) else cconj(cval(T, b[q * cols + i]));
                        const y2 = if (!trc) cconj(cval(T, a[j * cols + q])) else cval(T, a[q * cols + j]);
                        s1 = cadd(s1, cmul(x1, y1));
                        s2 = cadd(s2, cmul(x2, y2));
                    },
                }
            }
            var want: ComplexF64 = undefined;
            const c0v = cval(T, c0[i * n + j]);
            switch (kind) {
                .syrk => want = cadd(cmul(cval(T, alpha), s1), cmul(ComplexF64{ .re = 0.4, .im = 0 }, c0v)),
                .syr2k => want = cadd(cmul(cval(T, alpha), cadd(s1, s2)), cmul(ComplexF64{ .re = 0.4, .im = 0 }, c0v)),
                .herk => want = cadd(cmul(ComplexF64{ .re = 1.1, .im = 0 }, s1), cmul(ComplexF64{ .re = 0.4, .im = 0 }, c0v)),
                .her2k => want = cadd(cadd(cmul(cval(T, alpha), s1), cmul(cconj(cval(T, alpha)), s2)), cmul(ComplexF64{ .re = 0.4, .im = 0 }, c0v)),
            }
            if ((kind == .herk or kind == .her2k) and i == j) want.im = 0;
            try std.testing.expect(close(cval(T, c[i * n + j]), want, testTol(T)));
        };
    }

    fn symmAll(comptime T: type, herm: bool) !void {
        const B = Blas3(T);
        var ws = try B.Workspace.init(std.testing.allocator, std.testing.io, 4);
        defer ws.deinit();
        const m: usize = 5;
        const n: usize = 4;
        for ([_]Side{ .left, .right }) |side| {
            for ([_]Uplo{ .lower, .upper }) |uplo| {
                const ad = if (side == .left) m else n;
                const a = try std.testing.allocator.alloc(T, ad * ad);
                defer std.testing.allocator.free(a);
                const bb = try std.testing.allocator.alloc(T, m * n);
                defer std.testing.allocator.free(bb);
                const c0 = try std.testing.allocator.alloc(T, m * n);
                defer std.testing.allocator.free(c0);
                const c = try std.testing.allocator.alloc(T, m * n);
                defer std.testing.allocator.free(c);
                fill(T, a, 7);
                fill(T, bb, 8);
                fill(T, c0, 9);
                @memcpy(c, c0);
                const alpha = scalar(T, 1.05, 0.25);
                const beta = scalar(T, -0.25, 0.15);
                if (herm) try B.hemmRaw(&ws, side, uplo, c.ptr, n, a.ptr, ad, bb.ptr, n, m, n, alpha, beta, 4) else try B.symmRaw(&ws, side, uplo, c.ptr, n, a.ptr, ad, bb.ptr, n, m, n, alpha, beta, 4);
                const upper = uplo == .upper;
                for (0..m) |i| for (0..n) |j| {
                    var s = ComplexF64{ .re = 0, .im = 0 };
                    if (side == .left) {
                        for (0..m) |q| {
                            const in_sel = if (upper) i < q else i > q;
                            var av = if (i == q) cval(T, a[i * ad + i]) else if (in_sel) cval(T, a[i * ad + q]) else cval(T, a[q * ad + i]);
                            if (herm) {
                                if (i == q) av.im = 0 else if (!in_sel) av = cconj(av);
                            }
                            s = cadd(s, cmul(av, cval(T, bb[q * n + j])));
                        }
                    } else {
                        for (0..n) |q| {
                            const in_sel = if (upper) q < j else q > j;
                            var av = if (q == j) cval(T, a[q * ad + q]) else if (in_sel) cval(T, a[q * ad + j]) else cval(T, a[j * ad + q]);
                            if (herm) {
                                if (q == j) av.im = 0 else if (!in_sel) av = cconj(av);
                            }
                            s = cadd(s, cmul(cval(T, bb[i * n + q]), av));
                        }
                    }
                    const want = cadd(cmul(cval(T, alpha), s), cmul(cval(T, beta), cval(T, c0[i * n + j])));
                    try std.testing.expect(close(cval(T, c[i * n + j]), want, testTol(T)));
                };
            }
        }
    }

    fn triAll(comptime T: type, comptime is_trmm: bool, comptime transes: []const Trans) !void {
        try triCheck(T, is_trmm, transes, &.{ .left, .right }, 5, 4);
    }

    fn triCheck(comptime T: type, comptime is_trmm: bool, comptime transes: []const Trans, sides: []const Side, m: usize, n: usize) !void {
        const B = Blas3(T);
        var ws = try B.Workspace.init(std.testing.allocator, std.testing.io, 4);
        defer ws.deinit();
        for (sides) |side| {
            for ([_]Uplo{ .lower, .upper }) |uplo| {
                for (transes) |tr| {
                    for ([_]Diag{ .non_unit, .unit }) |diag| {
                        const ad = if (side == .left) m else n;
                        const a = try std.testing.allocator.alloc(T, ad * ad);
                        defer std.testing.allocator.free(a);
                        const x0 = try std.testing.allocator.alloc(T, m * n);
                        defer std.testing.allocator.free(x0);
                        const x = try std.testing.allocator.alloc(T, m * n);
                        defer std.testing.allocator.free(x);
                        fill(T, a, 11);
                        fill(T, x0, 12);
                        if (ad > 16) {
                            // Keep large triangular systems well conditioned.
                            const inv: f64 = 1.0 / @as(f64, @floatFromInt(ad));
                            for (a) |*v| {
                                const z = cval(T, v.*);
                                v.* = scalar(T, z.re * inv, z.im * inv);
                            }
                        }
                        for (0..ad) |i| a[i * ad + i] = scalar(T, 3, 1);
                        @memcpy(x, x0);
                        const alpha = scalar(T, 1.1, 0.2);
                        if (is_trmm) try B.trmmRaw(&ws, side, uplo, tr, diag, a.ptr, ad, x.ptr, n, m, n, alpha, 4) else try B.trsmRaw(&ws, side, uplo, tr, diag, a.ptr, ad, x.ptr, n, m, n, alpha, 4);
                        const upper_stored = uplo == .upper;
                        const upper = if (tr == .no) upper_stored else !upper_stored;
                        const tm = try std.testing.allocator.alloc(ComplexF64, ad * ad);
                        defer std.testing.allocator.free(tm);
                        for (0..ad) |i| for (0..ad) |j| {
                            var v = ComplexF64{ .re = 0, .im = 0 };
                            const valid = if (upper) i <= j else i >= j;
                            if (i == j) {
                                if (diag == .unit) {
                                    v = .{ .re = 1, .im = 0 };
                                } else {
                                    v = cval(T, a[i * ad + i]);
                                    if (tr == .conjugate) v = cconj(v);
                                }
                            } else if (valid) {
                                if (tr == .no) {
                                    v = cval(T, a[i * ad + j]);
                                } else {
                                    v = cval(T, a[j * ad + i]);
                                    if (tr == .conjugate) v = cconj(v);
                                }
                            }
                            tm[i * ad + j] = v;
                        };
                        for (0..m) |i| for (0..n) |j| {
                            var s = ComplexF64{ .re = 0, .im = 0 };
                            if (is_trmm) {
                                if (side == .left) {
                                    for (0..m) |q| s = cadd(s, cmul(tm[i * ad + q], cval(T, x0[q * n + j])));
                                } else {
                                    for (0..n) |q| s = cadd(s, cmul(cval(T, x0[i * n + q]), tm[q * ad + j]));
                                }
                                const want = cmul(cval(T, alpha), s);
                                try std.testing.expect(close(cval(T, x[i * n + j]), want, 3 * testTol(T)));
                            } else {
                                if (side == .left) {
                                    for (0..m) |q| s = cadd(s, cmul(tm[i * ad + q], cval(T, x[q * n + j])));
                                } else {
                                    for (0..n) |q| s = cadd(s, cmul(cval(T, x[i * n + q]), tm[q * ad + j]));
                                }
                                const want = cmul(cval(T, alpha), cval(T, x0[i * n + j]));
                                try std.testing.expect(close(s, want, 4 * testTol(T)));
                            }
                        };
                    }
                }
            }
        }
    }

    fn blocked(comptime T: type) !void {
        const B = Blas3(T);
        var ws = try B.Workspace.init(std.testing.allocator, std.testing.io, 4);
        defer ws.deinit();
        const n: usize = 3 * B.NB_TRSM + 7;
        const nrhs: usize = if (T == ComplexF64) 32 else if (T == ComplexF32) 64 else 32;
        const a = try std.testing.allocator.alloc(T, n * n);
        defer std.testing.allocator.free(a);
        const x0 = try std.testing.allocator.alloc(T, n * nrhs);
        defer std.testing.allocator.free(x0);
        const x = try std.testing.allocator.alloc(T, n * nrhs);
        defer std.testing.allocator.free(x);
        fill(T, a, 21);
        fill(T, x0, 22);
        for (0..n) |i| {
            for (0..n) |j| {
                if (i == j) a[i * n + j] = scalar(T, 4, 0) else if (j > i) a[i * n + j] = scalar(T, 7, 0) else a[i * n + j] = scalar(T, @sin(@as(f64, @floatFromInt(i * n + j))) / @as(f64, @floatFromInt(n)), 0);
            }
        }
        @memcpy(x, x0);
        try B.trsmRaw(&ws, .left, .lower, .no, .non_unit, a.ptr, n, x.ptr, nrhs, n, nrhs, scalar(T, 1, 0), 4);
        // Check solve residual: lower(A) * X == X0.
        for (0..n) |i| for (0..nrhs) |c| {
            var s = cval(T, scalar(T, 0, 0));
            for (0..i + 1) |j| s = cadd(s, cmul(cval(T, a[i * n + j]), cval(T, x[j * nrhs + c])));
            try std.testing.expect(close(s, cval(T, x0[i * nrhs + c]), 6 * testTol(T)));
        };
        // Blocked TRMM: lower(A) * X = RHS.
        @memcpy(x, x0);
        try B.trmmRaw(&ws, .left, .lower, .no, .non_unit, a.ptr, n, x.ptr, nrhs, n, nrhs, scalar(T, 1, 0), 4);
        for (0..n) |i| for (0..nrhs) |c| {
            var s = cval(T, scalar(T, 0, 0));
            for (0..i + 1) |j| s = cadd(s, cmul(cval(T, a[i * n + j]), cval(T, x0[j * nrhs + c])));
            try std.testing.expect(close(cval(T, x[i * nrhs + c]), s, 6 * testTol(T)));
        };
    }
};

test "blas3 extended GEMM real transposes" {
    try xblas.gemmAll(f64, &.{ .no, .transpose });
    try xblas.gemmAll(f32, &.{ .no, .transpose });
}

test "blas3 extended GEMM complex orientations" {
    try xblas.gemmAll(ComplexF64, &.{ .no, .transpose, .conjugate });
    try xblas.gemmAll(ComplexF32, &.{ .no, .transpose, .conjugate });
}

test "complex HERK/HER2K reject a plain transpose" {
    // Bundled SIMD complex types and a generic complex-like type alike.
    inline for (.{ ComplexF64, complex_mod.Complex(f16) }) |C| {
        const B = Blas3(C);
        var ws = try B.Workspace.init(std.testing.allocator, std.testing.io, 1);
        defer ws.deinit();
        var a: [4]C = @splat(C.one());
        var c: [4]C = @splat(C.zero());
        try std.testing.expectError(error.InvalidArgument, B.herkRaw(&ws, .lower, .transpose, &c, 2, &a, 2, 2, 2, 1, 0, 1));
        try std.testing.expectError(error.InvalidArgument, B.her2kRaw(&ws, .lower, .transpose, &c, 2, &a, 2, &a, 2, 2, 2, C.one(), 0, 1));
    }
}

test "HERK/HER2K with alpha=0 or k=0 and beta=1 leave C untouched" {
    const B = Blas3(ComplexF64);
    var ws = try B.Workspace.init(std.testing.allocator, std.testing.io, 1);
    defer ws.deinit();
    var a: [4]ComplexF64 = @splat(.{ .re = 1, .im = 1 });
    const c0 = [4]ComplexF64{ .{ .re = 1, .im = 0.5 }, .{ .re = 2, .im = 3 }, .{ .re = 4, .im = 5 }, .{ .re = 6, .im = -0.25 } };
    var c = c0;
    try B.herkRaw(&ws, .lower, .no, &c, 2, &a, 2, 2, 0, 1, 1, 1);
    try std.testing.expectEqualSlices(ComplexF64, &c0, &c);
    try B.herkRaw(&ws, .upper, .no, &c, 2, &a, 2, 2, 2, 0, 1, 1);
    try std.testing.expectEqualSlices(ComplexF64, &c0, &c);
    try B.her2kRaw(&ws, .lower, .no, &c, 2, &a, 2, &a, 2, 2, 0, .{ .re = 1, .im = 0 }, 1, 1);
    try std.testing.expectEqualSlices(ComplexF64, &c0, &c);
    try B.her2kRaw(&ws, .upper, .no, &c, 2, &a, 2, &a, 2, 2, 2, .{ .re = 0, .im = 0 }, 1, 1);
    try std.testing.expectEqualSlices(ComplexF64, &c0, &c);
}

test "real SYRK/SYR2K accept .conjugate as .transpose" {
    const B = Blas3(f64);
    var ws = try B.Workspace.init(std.testing.allocator, std.testing.io, 1);
    defer ws.deinit();
    const a = [6]f64{ 1, 2, 3, 4, 5, 6 }; // 3x2 (k=3, n=2), transposed op
    const b = [6]f64{ -1, 0.5, 2, 1, 0, 3 };
    var c1: [4]f64 = @splat(0);
    var c2: [4]f64 = @splat(0);
    try B.syrkRaw(&ws, .lower, .transpose, &c1, 2, &a, 2, 2, 3, 1, 0, 1);
    try B.syrkRaw(&ws, .lower, .conjugate, &c2, 2, &a, 2, 2, 3, 1, 0, 1);
    try std.testing.expectEqualSlices(f64, &c1, &c2);
    try B.syr2kRaw(&ws, .upper, .transpose, &c1, 2, &a, 2, &b, 2, 2, 3, 1, 0, 1);
    try B.syr2kRaw(&ws, .upper, .conjugate, &c2, 2, &a, 2, &b, 2, 2, 3, 1, 0, 1);
    try std.testing.expectEqualSlices(f64, &c1, &c2);
    const Bc = Blas3(ComplexF64);
    var wsc = try Bc.Workspace.init(std.testing.allocator, std.testing.io, 1);
    defer wsc.deinit();
    var ac: [4]ComplexF64 = @splat(.{ .re = 1, .im = 0 });
    var cc: [4]ComplexF64 = @splat(.{ .re = 0, .im = 0 });
    const one = ComplexF64{ .re = 1, .im = 0 };
    const zero = ComplexF64{ .re = 0, .im = 0 };
    try std.testing.expectError(error.InvalidArgument, Bc.syrkRaw(&wsc, .lower, .conjugate, &cc, 2, &ac, 2, 2, 2, one, zero, 1));
}

test "blas3 extended rank-k variants" {
    for ([_]bool{ false, true }) |up| {
        for ([_]Trans{ .no, .transpose }) |tr| {
            try xblas.rankOne(f64, .syrk, up, tr);
            try xblas.rankOne(f32, .syrk, up, tr);
            try xblas.rankOne(f64, .syr2k, up, tr);
            try xblas.rankOne(f32, .syr2k, up, tr);
        }
        for ([_]Trans{ .no, .conjugate }) |tr| {
            try xblas.rankOne(ComplexF64, .herk, up, tr);
            try xblas.rankOne(ComplexF32, .herk, up, tr);
            try xblas.rankOne(ComplexF64, .her2k, up, tr);
            try xblas.rankOne(ComplexF32, .her2k, up, tr);
            try xblas.rankOne(ComplexF64, .syrk, up, .transpose);
            try xblas.rankOne(ComplexF64, .syr2k, up, .transpose);
        }
    }
}

test "blas3 extended SYMM/HEMM" {
    try xblas.symmAll(f64, false);
    try xblas.symmAll(f32, false);
    try xblas.symmAll(ComplexF64, false);
    try xblas.symmAll(ComplexF32, false);
    try xblas.symmAll(ComplexF64, true);
    try xblas.symmAll(ComplexF32, true);
}

test "blas3 extended TRMM/TRSM all combinations" {
    for ([_]bool{ false, true }) |is_trmm| {
        if (is_trmm) {
            try xblas.triAll(f64, true, &.{ .no, .transpose });
            try xblas.triAll(f32, true, &.{ .no, .transpose });
            try xblas.triAll(ComplexF64, true, &.{ .no, .transpose, .conjugate });
            try xblas.triAll(ComplexF32, true, &.{ .no, .transpose, .conjugate });
        } else {
            try xblas.triAll(f64, false, &.{ .no, .transpose });
            try xblas.triAll(f32, false, &.{ .no, .transpose });
            try xblas.triAll(ComplexF64, false, &.{ .no, .transpose, .conjugate });
            try xblas.triAll(ComplexF32, false, &.{ .no, .transpose, .conjugate });
        }
    }
}

test "blas3 extended generic f16 kernels" {
    try xblas.gemmAll(f16, &.{ .no, .transpose });
    try xblas.symmAll(f16, false);
    try xblas.triAll(f16, true, &.{.no});
    try xblas.triAll(f16, false, &.{.no});
    try xblas.blocked(f16);
}

test "blas3 extended blocked/threaded TRSM/TRMM" {
    try xblas.blocked(f64);
    try xblas.blocked(f32);
    try xblas.blocked(ComplexF64);
    try xblas.blocked(ComplexF32);
}

test "blas3 threaded right-side TRMM/TRSM wider than a worker's B slot" {
    // Each right-side worker owns only a NB_TRSM-wide packed-B slot, while the
    // recursive updates span far more columns; this used to overflow into the
    // neighbouring worker's slot (and past the end of ws.b).
    inline for (.{ f64, ComplexF64 }) |T| {
        const B = Blas3(T);
        const n = 4 * B.NB_TRSM + 5;
        const trs: []const Trans = if (T == ComplexF64) &.{ .no, .conjugate } else &.{ .no, .transpose };
        try xblas.triCheck(T, true, trs, &.{.right}, 64, n);
        try xblas.triCheck(T, false, trs, &.{.right}, 64, n);
    }
}

// ----------------------------------------------------------------------------
// Ergonomic (sugar) API and MatrixView tests
// ----------------------------------------------------------------------------

test "matrix views: init, subviews, validation" {
    var buf = [_]f64{ 1, 2, 99, 3, 4, 99, 5, 6, 99 };
    const V = MatrixView(f64);
    const v = try V.initWithLd(&buf, 3, 2, 3);
    try std.testing.expectEqual(@as(usize, 3), v.rows);
    try std.testing.expectEqual(@as(usize, 2), v.cols);
    try std.testing.expectEqual(@as(usize, 3), v.ld);
    try std.testing.expectEqual(@as(f64, 1), try v.at(0, 0));
    try std.testing.expectEqual(@as(f64, 4), try v.at(1, 1));
    try std.testing.expectEqual(@as(f64, 6), try v.at(2, 1));

    const s = try v.sub(1, 0, 2, 2);
    try std.testing.expectEqual(@as(usize, 2), s.rows);
    try std.testing.expectEqual(@as(usize, 3), s.ld);
    try std.testing.expectEqual(@as(f64, 3), try s.at(0, 0));
    try std.testing.expectEqual(@as(f64, 5), try s.at(1, 0));
    try std.testing.expectEqual(@as(f64, 6), try s.at(1, 1));
    try std.testing.expectError(error.DimensionMismatch, s.at(2, 0));

    const cv = v.asConst();
    const CSV = ConstMatrixView(f64);
    try std.testing.expectEqual(@as(f64, 2), try cv.at(0, 1));
    const cs = try cv.sub(0, 1, 2, 1);
    try std.testing.expectEqual(@as(f64, 2), try cs.at(0, 0));
    try std.testing.expectEqual(@as(f64, 4), try cs.at(1, 0));
    try std.testing.expectError(error.DimensionMismatch, CSV.init(&buf, 4, 3));
    try std.testing.expectError(error.DimensionMismatch, CSV.initWithLd(&buf, 2, 2, 1));
    try std.testing.expectError(error.DimensionMismatch, cv.sub(0, 2, 1, 1));

    try std.testing.expectError(error.DimensionMismatch, V.init(&buf, 4, 3));
    try std.testing.expectError(error.DimensionMismatch, V.initWithLd(&buf, 2, 2, 1));
    try std.testing.expectError(error.DimensionMismatch, v.sub(0, 0, 4, 2));
    try std.testing.expectError(error.DimensionMismatch, v.sub(0, 0, 2, 3));
    try std.testing.expectError(error.DimensionMismatch, V.initWithLd(&buf, std.math.maxInt(usize), 2, 2));

    const empty = try V.init(&buf, 0, 0);
    try std.testing.expectEqual(@as(usize, 0), empty.rows);
    const zero_rows = try V.init(&buf, 0, 3);
    try std.testing.expectEqual(@as(usize, 3), zero_rows.ld);
    const zero_cols = try V.init(&buf, 3, 0);
    try std.testing.expectEqual(@as(usize, 0), zero_cols.ld);
    const es = try zero_rows.sub(0, 0, 0, 2);
    try std.testing.expectEqual(@as(usize, 2), es.cols);
}

fn sugarGemmCheck(
    comptime T: type,
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    beta: f64,
    nt: usize,
) !void {
    const B = Blas3(T);
    var ws = try B.Workspace.init(std.testing.allocator, std.testing.io, 4);
    defer ws.deinit();
    const a_rows = if (trans_a) k else m;
    const a_cols = if (trans_a) m else k;
    const b_rows = if (trans_b) n else k;
    const b_cols = if (trans_b) k else n;
    const lda = a_cols + 2;
    const ldb = b_cols + 2;
    const ldc = n + 2;
    const a = try std.testing.allocator.alloc(T, @max(a_rows * lda, 1));
    defer std.testing.allocator.free(a);
    const b = try std.testing.allocator.alloc(T, @max(b_rows * ldb, 1));
    defer std.testing.allocator.free(b);
    const c = try std.testing.allocator.alloc(T, @max(m * ldc, 1));
    defer std.testing.allocator.free(c);
    @memset(a, xblas.scalar(T, 777, -777));
    @memset(b, xblas.scalar(T, 888, -888));
    @memset(c, xblas.scalar(T, 999, -999));
    for (0..a_rows) |i| for (0..a_cols) |j| {
        a[i * lda + j] = xblas.val(T, i * a_cols + j, 1);
    };
    for (0..b_rows) |i| for (0..b_cols) |j| {
        b[i * ldb + j] = xblas.val(T, i * b_cols + j, 2);
    };
    for (0..m) |i| for (0..n) |j| {
        c[i * ldc + j] = xblas.val(T, i * n + j, 3);
    };
    const a0 = try std.testing.allocator.dupe(T, a);
    defer std.testing.allocator.free(a0);
    const b0 = try std.testing.allocator.dupe(T, b);
    defer std.testing.allocator.free(b0);
    const c_view = try MatrixView(T).initWithLd(c, m, n, ldc);
    const a_view = try MatrixView(T).initWithLd(a, a_rows, a_cols, lda);
    const b_view = try MatrixView(T).initWithLd(b, b_rows, b_cols, ldb);
    const opts = B.GemmOptions{
        .alpha = xblas.scalar(T, alpha, 0),
        .beta = xblas.scalar(T, beta, 0),
        .trans_a = trans_a,
        .trans_b = trans_b,
        .threads = nt,
    };
    if (nt == 1) {
        try B.gemm(&ws, c_view, a_view.asConst(), b_view.asConst(), opts);
    } else {
        try B.gemm(&ws, c_view, a_view, b_view, opts);
    }
    const tol = xblas.testTol(T);
    for (0..m) |i| for (0..n) |j| {
        var s = ComplexF64{ .re = 0, .im = 0 };
        for (0..k) |q| {
            const aval = if (trans_a) a[q * lda + i] else a[i * lda + q];
            const bval = if (trans_b) b[j * ldb + q] else b[q * ldb + j];
            s = xblas.cadd(s, xblas.cmul(xblas.cval(T, aval), xblas.cval(T, bval)));
        }
        const c0 = xblas.val(T, i * n + j, 3);
        const want = if (beta == 0)
            xblas.cmul(ComplexF64{ .re = alpha, .im = 0 }, s)
        else
            xblas.cadd(xblas.cmul(ComplexF64{ .re = alpha, .im = 0 }, s), xblas.cmul(ComplexF64{ .re = beta, .im = 0 }, xblas.cval(T, c0)));
        if (!xblas.close(xblas.cval(T, c[i * ldc + j]), want, tol)) {
            std.debug.print("sugar gemm mismatch T={s} ta={} tb={} nt={d}\n", .{ @typeName(T), trans_a, trans_b, nt });
            return error.TestUnexpectedResult;
        }
    };
    try std.testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(a0)));
    try std.testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(b), std.mem.sliceAsBytes(b0)));
    // padding in C untouched
    for (0..m) |i| for (n..ldc) |j| {
        try std.testing.expect(std.meta.eql(xblas.scalar(T, 999, -999), c[i * ldc + j]));
    };
}

test "sugar gemm: all orientations, padded views, complex and threads" {
    for ([_]bool{ false, true }) |ta| {
        for ([_]bool{ false, true }) |tb| {
            for ([_]usize{ 1, 4 }) |nt| {
                try sugarGemmCheck(f64, ta, tb, 5, 4, 3, 1.15, -0.2, nt);
                try sugarGemmCheck(f32, ta, tb, 5, 4, 3, 1.15, -0.2, nt);
                try sugarGemmCheck(ComplexF64, ta, tb, 5, 4, 3, 1.15, -0.2, nt);
                try sugarGemmCheck(ComplexF32, ta, tb, 5, 4, 3, 1.15, -0.2, nt);
            }
        }
    }
    // alpha = 0 and k = 0 scale C by beta (and beta = 0 ignores NaNs in C)
    var ws = try f64blas.Workspace.init(std.testing.allocator, std.testing.io, 1);
    defer ws.deinit();
    var c = [_]f64{ 1, 2, 3, 4 };
    var a0: [0]f64 = .{};
    var b0: [0]f64 = .{};
    const cv = try MatrixView(f64).init(&c, 2, 2);
    const av = try MatrixView(f64).init(&a0, 2, 0);
    const bv = try MatrixView(f64).init(&b0, 0, 2);
    try f64blas.gemm(&ws, cv, av, bv, .{ .alpha = 3.0, .beta = 2.0 });
    try std.testing.expectEqualSlices(f64, &.{ 2, 4, 6, 8 }, &c);
    c = .{ std.math.nan(f64), 1, std.math.nan(f64), 2 };
    try f64blas.gemm(&ws, cv, av, bv, .{ .alpha = 3.0, .beta = 2.0 });
    try std.testing.expect(std.math.isNan(c[0]) and c[1] == 2);
    try f64blas.gemm(&ws, cv, av, bv, .{ .alpha = 3.0, .beta = 0.0 });
    try std.testing.expectEqualSlices(f64, &.{ 0, 0, 0, 0 }, &c);

    // validation and error paths
    var buf = [_]f64{ 1, 2, 3, 4 };
    const bad_view = MatrixView(f64){ .data = buf[0..3], .rows = 2, .cols = 2, .ld = 2 };
    const ok = try MatrixView(f64).initWithLd(&buf, 2, 2, 2);
    try std.testing.expectError(error.InvalidThreadCount, f64blas.gemm(&ws, ok, ok, ok, .{ .threads = 2 }));
    try std.testing.expectError(error.DimensionMismatch, f64blas.gemm(&ws, bad_view, ok, ok, .{}));
    try std.testing.expectError(error.DimensionMismatch, f64blas.gemm(&ws, ok, bad_view, ok, .{}));
    var tr = [_]f64{ 1, 0, 0, 1, 1, 1 };
    const b32 = try MatrixView(f64).initWithLd(&tr, 3, 2, 2);
    try std.testing.expectError(error.DimensionMismatch, f64blas.gemm(&ws, ok, ok, b32, .{}));
    try std.testing.expectError(error.InvalidThreadCount, f64blas.gemm(&ws, ok, ok, ok, .{ .threads = 0 }));
    try std.testing.expectError(error.InvalidThreadCount, f64blas.gemm(&ws, ok, ok, ok, .{ .threads = 2 }));
}

fn sugarSyrkCheck(comptime T: type, uplo: Uplo, trans: bool, n: usize, k: usize, alpha: f64, beta: f64, nt: usize) !void {
    const B = Blas3(T);
    var ws = try B.Workspace.init(std.testing.allocator, std.testing.io, 4);
    defer ws.deinit();
    const a_rows = if (trans) k else n;
    const a_cols = if (trans) n else k;
    const lda = a_cols + 2;
    const ldc = n + 2;
    const a = try std.testing.allocator.alloc(T, @max(a_rows * lda, 1));
    defer std.testing.allocator.free(a);
    const c = try std.testing.allocator.alloc(T, @max(n * ldc, 1));
    defer std.testing.allocator.free(c);
    @memset(a, xblas.scalar(T, 666, -666));
    @memset(c, xblas.scalar(T, 555, -555));
    for (0..a_rows) |i| for (0..a_cols) |j| {
        a[i * lda + j] = xblas.val(T, i * a_cols + j, 4);
    };
    for (0..n) |i| for (0..n) |j| {
        c[i * ldc + j] = xblas.val(T, i * n + j, 5);
    };
    const a_view = try MatrixView(T).initWithLd(a, a_rows, a_cols, lda);
    const c_view = try MatrixView(T).initWithLd(c, n, n, ldc);
    try B.syrk(&ws, c_view, a_view.asConst(), .{
        .uplo = uplo,
        .trans = trans,
        .alpha = xblas.scalar(T, alpha, 0),
        .beta = xblas.scalar(T, beta, 0),
        .threads = nt,
    });
    const tol = xblas.testTol(T);
    for (0..n) |i| for (0..n) |j| {
        const selected = if (uplo == .upper) i <= j else i >= j;
        if (!selected) {
            const orig = xblas.val(T, i * n + j, 5);
            try std.testing.expect(std.meta.eql(orig, c[i * ldc + j]));
            continue;
        }
        var s = ComplexF64{ .re = 0, .im = 0 };
        for (0..k) |q| {
            const x = if (trans) a[q * lda + i] else a[i * lda + q];
            const y = if (trans) a[q * lda + j] else a[j * lda + q];
            s = xblas.cadd(s, xblas.cmul(xblas.cval(T, x), xblas.cval(T, y)));
        }
        const c0 = xblas.val(T, i * n + j, 5);
        const want = if (beta == 0)
            xblas.cmul(ComplexF64{ .re = alpha, .im = 0 }, s)
        else
            xblas.cadd(xblas.cmul(ComplexF64{ .re = alpha, .im = 0 }, s), xblas.cmul(ComplexF64{ .re = beta, .im = 0 }, xblas.cval(T, c0)));
        if (!xblas.close(xblas.cval(T, c[i * ldc + j]), want, tol)) {
            std.debug.print("sugar syrk mismatch T={s} uplo={} trans={} nt={d}\n", .{ @typeName(T), uplo, trans, nt });
            return error.TestUnexpectedResult;
        }
    };
    for (0..n) |i| for (n..ldc) |j| {
        try std.testing.expect(std.meta.eql(xblas.scalar(T, 555, -555), c[i * ldc + j]));
    };
}

test "sugar syrk: lower/upper, normal/transpose, padded views and threads" {
    for ([_]Uplo{ .lower, .upper }) |uplo| {
        for ([_]bool{ false, true }) |trans| {
            for ([_]usize{ 1, 4 }) |nt| {
                try sugarSyrkCheck(f64, uplo, trans, 6, 4, 1.1, 0.4, nt);
                try sugarSyrkCheck(f32, uplo, trans, 6, 4, 1.1, 0.4, nt);
                try sugarSyrkCheck(ComplexF64, uplo, trans, 6, 4, 1.1, 0.4, nt);
                try sugarSyrkCheck(ComplexF32, uplo, trans, 6, 4, 1.1, 0.4, nt);
            }
        }
    }
    var ws = try f64blas.Workspace.init(std.testing.allocator, std.testing.io, 1);
    defer ws.deinit();
    var c = [_]f64{ 1, -7, 2, 3 }; // 2x2, upper triangle -7 untouched
    var a = [_]f64{ 1, 2, 3, 4, 5, 6 }; // 2x3
    const cv = try MatrixView(f64).init(&c, 2, 2);
    const av = try MatrixView(f64).init(&a, 2, 3);
    try f64blas.syrk(&ws, cv, av, .{ .uplo = .lower, .alpha = 2.0, .beta = 0.0 });
    try std.testing.expectEqualSlices(f64, &.{ 28, -7, 64, 154 }, &c);
    try std.testing.expectError(error.InvalidThreadCount, f64blas.syrk(&ws, cv, av, .{ .threads = 2 }));
    var bad = [_]f64{ 1, 2, 3 };
    const bv = MatrixView(f64){ .data = &bad, .rows = 2, .cols = 2, .ld = 2 };
    try std.testing.expectError(error.DimensionMismatch, f64blas.syrk(&ws, bv, av, .{}));
    try std.testing.expectError(error.DimensionMismatch, f64blas.syrk(&ws, cv, bv, .{}));
    try std.testing.expectError(error.InvalidThreadCount, f64blas.syrk(&ws, cv, av, .{ .threads = 0 }));
    // k = 0 scales the selected triangle by beta only
    var c0 = [_]f64{ 1, -7, 2, 3 };
    const cv0 = try MatrixView(f64).init(&c0, 2, 2);
    var az: [0]f64 = .{};
    const azv = try MatrixView(f64).init(&az, 2, 0);
    try f64blas.syrk(&ws, cv0, azv, .{ .uplo = .lower, .alpha = 2.0, .beta = 3.0 });
    try std.testing.expectEqualSlices(f64, &.{ 3, -7, 6, 9 }, &c0);
}

fn sugarTriCheck(
    comptime T: type,
    comptime is_trsm: bool,
    side: Side,
    uplo: Uplo,
    transa: Trans,
    diag: Diag,
    m: usize,
    n: usize,
    alpha: f64,
    nt: usize,
) !void {
    const B = Blas3(T);
    var ws = try B.Workspace.init(std.testing.allocator, std.testing.io, 4);
    defer ws.deinit();
    const ad = if (side == .left) m else n;
    const lda = ad + 1;
    const ldx = n + 2;
    const a = try std.testing.allocator.alloc(T, @max(ad * lda, 1));
    defer std.testing.allocator.free(a);
    const x = try std.testing.allocator.alloc(T, @max(m * ldx, 1));
    defer std.testing.allocator.free(x);
    @memset(a, xblas.scalar(T, 444, -444));
    @memset(x, xblas.scalar(T, 333, -333));
    for (0..ad) |i| for (0..ad) |j| {
        a[i * lda + j] = xblas.val(T, i * ad + j, 7);
    };
    for (0..ad) |i| {
        a[i * lda + i] = xblas.scalar(T, 4.0 + @as(f64, @floatFromInt(ad)), 0);
    }
    for (0..m) |i| for (0..n) |j| {
        x[i * ldx + j] = xblas.val(T, i * n + j, 8);
    };
    const a_view = try MatrixView(T).initWithLd(a, ad, ad, lda);
    const x_view = try MatrixView(T).initWithLd(x, m, n, ldx);
    const opts = B.TrsmOptions{
        .side = side,
        .uplo = uplo,
        .transa = transa,
        .diag = diag,
        .alpha = xblas.scalar(T, alpha, 0),
        .threads = nt,
    };
    if (is_trsm) {
        try B.trsm(&ws, a_view.asConst(), x_view, opts);
    } else {
        try B.trmm(&ws, a_view.asConst(), x_view, opts);
    }
    const tol = xblas.testTol(T);
    for (0..m) |i| for (0..n) |j| {
        const x0 = xblas.cval(T, xblas.val(T, i * n + j, 8));
        const rhs = xblas.cmul(ComplexF64{ .re = alpha, .im = 0 }, x0);
        var sum = ComplexF64{ .re = 0, .im = 0 };
        if (side == .left) {
            for (0..m) |q| {
                const aval = triRef(T, a, lda, ad, uplo, transa, diag, i, q);
                const xval = if (is_trsm) xblas.cval(T, x[q * ldx + j]) else xblas.cval(T, xblas.val(T, q * n + j, 8));
                sum = xblas.cadd(sum, xblas.cmul(aval, xval));
            }
        } else {
            for (0..n) |q| {
                const aval = triRef(T, a, lda, ad, uplo, transa, diag, q, j);
                const xval = if (is_trsm) xblas.cval(T, x[i * ldx + q]) else xblas.cval(T, xblas.val(T, i * n + q, 8));
                sum = xblas.cadd(sum, xblas.cmul(xval, aval));
            }
        }
        if (is_trsm) {
            // For TRSM: A_op * X = alpha * X0 (or X * A_op = alpha * X0).
            if (!xblas.close(sum, rhs, tol)) {
                std.debug.print("sugar trsm residual mismatch T={s} side={} uplo={} tr={} diag={} nt={d}\n", .{ @typeName(T), side, uplo, transa, diag, nt });
                return error.TestUnexpectedResult;
            }
        } else {
            // For TRMM: X = alpha * A_op * X0 (or alpha * X0 * A_op).
            const want_trmm = xblas.cmul(ComplexF64{ .re = alpha, .im = 0 }, sum);
            if (!xblas.close(xblas.cval(T, x[i * ldx + j]), want_trmm, tol)) {
                std.debug.print("sugar trmm mismatch T={s} side={} uplo={} tr={} diag={} nt={d}\n", .{ @typeName(T), side, uplo, transa, diag, nt });
                return error.TestUnexpectedResult;
            }
        }
    };
    for (0..m) |i| for (n..ldx) |j| {
        try std.testing.expect(std.meta.eql(xblas.scalar(T, 333, -333), x[i * ldx + j]));
    };
}

fn triRef(
    comptime T: type,
    a: []const T,
    lda: usize,
    ad: usize,
    uplo: Uplo,
    transa: Trans,
    diag: Diag,
    i: usize,
    j: usize,
) ComplexF64 {
    _ = ad;
    const storedVal = struct {
        fn get(comptime TT: type, arr: []const TT, ld: usize, up: Uplo, dg: Diag, r: usize, c: usize) ComplexF64 {
            if (r == c and dg == .unit) return .{ .re = 1, .im = 0 };
            const in_tri = if (up == .upper) r <= c else r >= c;
            if (!in_tri) return .{ .re = 0, .im = 0 };
            return xblas.cval(TT, arr[r * ld + c]);
        }
    }.get(T, a, lda, uplo, diag, if (transa == .no) i else j, if (transa == .no) j else i);
    if (transa == .conjugate) {
        return xblas.cconj(storedVal);
    }
    return storedVal;
}

test "sugar trsm/trmm: all side/uplo/transpose/diag combinations" {
    inline for ([_]bool{ false, true }) |is_trsm| {
        for ([_]Side{ .left, .right }) |side| {
            for ([_]Uplo{ .lower, .upper }) |uplo| {
                for ([_]Trans{ .no, .transpose }) |tr| {
                    for ([_]Diag{ .non_unit, .unit }) |diag| {
                        for ([_]usize{ 1, 4 }) |nt| {
                            try sugarTriCheck(f64, is_trsm, side, uplo, tr, diag, 4, 3, 1.2, nt);
                            try sugarTriCheck(f32, is_trsm, side, uplo, tr, diag, 4, 3, 1.2, nt);
                        }
                    }
                }
            }
        }
    }
    // complex with conjugate transpose too
    for ([_]Side{ .left, .right }) |side| {
        for ([_]Uplo{ .lower, .upper }) |uplo| {
            for ([_]Trans{ .no, .transpose, .conjugate }) |tr| {
                for ([_]Diag{ .non_unit, .unit }) |diag| {
                    try sugarTriCheck(ComplexF64, true, side, uplo, tr, diag, 4, 3, 1.1, 1);
                    try sugarTriCheck(ComplexF64, false, side, uplo, tr, diag, 4, 3, 1.1, 4);
                    try sugarTriCheck(ComplexF32, true, side, uplo, tr, diag, 4, 3, 1.1, 1);
                    try sugarTriCheck(ComplexF32, false, side, uplo, tr, diag, 4, 3, 1.1, 4);
                }
            }
        }
    }

    var ws = try f64blas.Workspace.init(std.testing.allocator, std.testing.io, 1);
    defer ws.deinit();
    var l = [_]f64{ 2, 0, 0, 1, 1, 0, 0, 3, 4 };
    var x = [_]f64{ 1, 0, 0, 1, 1, 1 };
    const lv = try MatrixView(f64).init(&l, 3, 3);
    const xv = try MatrixView(f64).init(&x, 3, 2);
    try f64blas.trsm(&ws, lv, xv, .{});
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), x[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.625), x[4], 1e-12);
    // dimension mismatch / bad view / invalid threads / alpha zero
    var bad = [_]f64{ 1, 2, 3 };
    const bv = MatrixView(f64){ .data = &bad, .rows = 2, .cols = 2, .ld = 2 };
    try std.testing.expectError(error.DimensionMismatch, f64blas.trsm(&ws, lv, bv, .{}));
    try std.testing.expectError(error.DimensionMismatch, f64blas.trsm(&ws, bv, xv, .{}));
    try std.testing.expectError(error.InvalidThreadCount, f64blas.trsm(&ws, lv, xv, .{ .threads = 0 }));
    try std.testing.expectError(error.InvalidThreadCount, f64blas.trsm(&ws, lv, xv, .{ .threads = 2 }));
    x = .{ 1, 2, 3, 4, 5, 6 };
    try f64blas.trsm(&ws, lv, xv, .{ .alpha = 0 });
    try std.testing.expectEqualSlices(f64, &.{ 0, 0, 0, 0, 0, 0 }, &x);
    x = .{ 1, 2, 3, 4, 5, 6 };
    try f64blas.trmm(&ws, lv, xv, .{ .alpha = 0 });
    try std.testing.expectEqualSlices(f64, &.{ 0, 0, 0, 0, 0, 0 }, &x);
}

test "workspace initDefault and default sugar options" {
    var ws = try f64blas.Workspace.initDefault(std.testing.allocator, std.testing.io);
    defer ws.deinit();
    try std.testing.expect(ws.max_threads >= 1 and ws.max_threads <= max_workers);

    // `.{}` defaults work for float, complex, f16 and custom scalar types.
    inline for (.{ f64, f32, ComplexF64, ComplexF32, f16, Dual }) |T| {
        const B = Blas3(T);
        var w = try B.Workspace.init(std.testing.allocator, std.testing.io, 1);
        defer w.deinit();
        const s = xblas.scalar(T, 1, 0);
        const z = xblas.scalar(T, 0, 0);
        var a = [_]T{ s, xblas.scalar(T, 2, 0), xblas.scalar(T, 3, 0), xblas.scalar(T, 4, 0) };
        var b = [_]T{ s, z, z, s };
        var c = [_]T{ z, z, z, z };
        const av = try MatrixView(T).init(&a, 2, 2);
        const bv = try MatrixView(T).init(&b, 2, 2);
        const cv = try MatrixView(T).init(&c, 2, 2);
        try B.gemm(&w, cv, av, bv, .{});
        try std.testing.expectApproxEqAbs(@as(f64, 1), xblas.cabs(xblas.cval(T, c[0])), 1e-3);
        try std.testing.expectApproxEqAbs(@as(f64, 2), xblas.cabs(xblas.cval(T, c[1])), 1e-3);
        try std.testing.expectApproxEqAbs(@as(f64, 4), xblas.cabs(xblas.cval(T, c[3])), 1e-3);

        // syrk default options (lower triangle of A * A^T)
        var sc = [_]T{ z, z, z, z };
        const scv = try MatrixView(T).init(&sc, 2, 2);
        try B.syrk(&w, scv, av.asConst(), .{});
        try std.testing.expectApproxEqAbs(@as(f64, 5), xblas.cabs(xblas.cval(T, sc[0])), 1e-3);
        try std.testing.expectApproxEqAbs(@as(f64, 25), xblas.cabs(xblas.cval(T, sc[3])), 1e-3);
        // trsm default options (lower solve)
        var l = [_]T{ s, z, xblas.scalar(T, 1, 0), s };
        var x = [_]T{ xblas.scalar(T, 2, 0), xblas.scalar(T, 2, 0) };
        const lv = try MatrixView(T).init(&l, 2, 2);
        const xv = try MatrixView(T).init(&x, 2, 1);
        try B.trsm(&w, lv.asConst(), xv, .{});
        try std.testing.expectApproxEqAbs(@as(f64, 2), xblas.cabs(xblas.cval(T, x[0])), 1e-3);
        try std.testing.expectApproxEqAbs(@as(f64, 0), xblas.cabs(xblas.cval(T, x[1])), 1e-3);
    }
}

test "sugar accepts subviews and preserves parent corners" {
    var ws = try f64blas.Workspace.init(std.testing.allocator, std.testing.io, 1);
    defer ws.deinit();
    var a_buf = [_]f64{ 1, 2, 99, 3, 4, 99, 77, 77, 77 };
    var b_buf = [_]f64{ 1, 0, 99, 0, 1, 99, 77, 77, 77 };
    var c_buf = [_]f64{ 5, 6, 99, 7, 8, 99, 77, 77, 77 };
    const a_full = try MatrixView(f64).initWithLd(&a_buf, 3, 2, 3);
    const b_full = try MatrixView(f64).initWithLd(&b_buf, 3, 2, 3);
    const c_full = try MatrixView(f64).initWithLd(&c_buf, 3, 2, 3);
    const a_sub = try a_full.sub(0, 0, 2, 2);
    const b_sub = try b_full.sub(0, 0, 2, 2);
    const c_sub = try c_full.sub(0, 0, 2, 2);
    try f64blas.gemm(&ws, c_sub, a_sub.asConst(), b_sub.asConst(), .{});
    // identity in the top-left 2x2 leaves A unchanged in the subview
    try std.testing.expectEqual(@as(f64, 1), try c_sub.at(0, 0));
    try std.testing.expectEqual(@as(f64, 2), try c_sub.at(0, 1));
    try std.testing.expectEqual(@as(f64, 3), try c_sub.at(1, 0));
    try std.testing.expectEqual(@as(f64, 4), try c_sub.at(1, 1));
    // padding and rows/cols outside the subview are untouched
    try std.testing.expectEqual(@as(f64, 99), c_buf[2]);
    try std.testing.expectEqual(@as(f64, 77), c_buf[6]);
    try std.testing.expectEqual(@as(f64, 77), c_buf[8]);
    // zero-size subview is accepted and validates cleanly
    const empty = try a_full.sub(1, 1, 0, 1);
    try std.testing.expectEqual(@as(usize, 0), empty.rows);
    const bad = a_full.sub(2, 1, 2, 1);
    _ = bad catch {};
}

fn expectSugarBuffersClose(comptime T: type, a: []const T, b: []const T) !void {
    try std.testing.expectEqual(@as(usize, a.len), b.len);
    for (a, b) |x, y| {
        if (!xblas.close(xblas.cval(T, x), xblas.cval(T, y), xblas.testTol(T))) {
            return error.TestUnexpectedResult;
        }
    }
}

test "sugar matches low-level raw kernels" {
    inline for (.{ f64, ComplexF64 }) |T| {
        const B = Blas3(T);
        var ws = try B.Workspace.init(std.testing.allocator, std.testing.io, 1);
        defer ws.deinit();
        const m: usize = 5;
        const n: usize = 4;
        const k: usize = 3;
        const alpha = xblas.scalar(T, 1.2, -0.3);
        const beta = xblas.scalar(T, -0.4, 0.2);
        var a: [m * k]T = undefined;
        var b: [k * n]T = undefined;
        var bt: [n * k]T = undefined;
        var c0: [m * n]T = undefined;
        for (&a, 0..) |*v, i| v.* = xblas.val(T, i, 21);
        for (&b, 0..) |*v, i| v.* = xblas.val(T, i, 22);
        for (&bt, 0..) |*v, i| v.* = xblas.val(T, i, 23);
        for (&c0, 0..) |*v, i| v.* = xblas.val(T, i, 24);
        const a_view = try MatrixView(T).initWithLd(&a, m, k, k);
        const b_view = try MatrixView(T).initWithLd(&b, k, n, n);
        const bt_view = try MatrixView(T).initWithLd(&bt, n, k, k);
        // GEMM NN
        var c_raw = c0;
        var c_sugar = c0;
        try B.gemmRaw(&ws, .no, .no, &c_raw, n, &a, k, &b, n, m, n, k, alpha, beta, 1);
        const c_view = try MatrixView(T).initWithLd(&c_sugar, m, n, n);
        try B.gemm(&ws, c_view, a_view.asConst(), b_view.asConst(), .{ .alpha = alpha, .beta = beta });
        try expectSugarBuffersClose(T, &c_raw, &c_sugar);
        // GEMM NT
        c_raw = c0;
        c_sugar = c0;
        try B.gemmRaw(&ws, .no, .transpose, &c_raw, n, &a, k, &bt, k, m, n, k, alpha, beta, 1);
        try B.gemm(&ws, c_view, a_view.asConst(), bt_view.asConst(), .{
            .alpha = alpha,
            .beta = beta,
            .trans_b = true,
        });
        try expectSugarBuffersClose(T, &c_raw, &c_sugar);
        // SYRK lower normal
        var a_s: [n * k]T = undefined;
        for (&a_s, 0..) |*v, i| v.* = xblas.val(T, i, 28);
        const a_s_view = try MatrixView(T).initWithLd(&a_s, n, k, k);
        var s_raw: [n * n]T = undefined;
        var s_sugar: [n * n]T = undefined;
        for (&s_raw, 0..) |*v, i| v.* = xblas.val(T, i, 25);
        s_sugar = s_raw;
        try B.syrkRaw(&ws, .lower, .no, &s_raw, n, &a_s, k, n, k, alpha, beta, 1);
        const s_view = try MatrixView(T).initWithLd(&s_sugar, n, n, n);
        try B.syrk(&ws, s_view, a_s_view.asConst(), .{ .uplo = .lower, .alpha = alpha, .beta = beta });
        try expectSugarBuffersClose(T, &s_raw, &s_sugar);
        // TRSM left lower
        var l: [n * n]T = undefined;
        for (&l, 0..) |*v, i| v.* = xblas.val(T, i, 26);
        for (0..n) |i| l[i * n + i] = xblas.scalar(T, 4.0 + @as(f64, @floatFromInt(i)), 0);
        var x_raw: [n * 2]T = undefined;
        var x_sugar: [n * 2]T = undefined;
        for (&x_raw, 0..) |*v, i| v.* = xblas.val(T, i, 27);
        x_sugar = x_raw;
        try B.trsmRaw(&ws, .left, .lower, .no, .non_unit, &l, n, &x_raw, 2, n, 2, alpha, 1);
        const l_view = try MatrixView(T).initWithLd(&l, n, n, n);
        const x_view = try MatrixView(T).initWithLd(&x_sugar, n, 2, 2);
        try B.trsm(&ws, l_view.asConst(), x_view, .{ .uplo = .lower, .alpha = alpha });
        try expectSugarBuffersClose(T, &x_raw, &x_sugar);
        // TRMM left lower
        x_raw = undefined;
        for (&x_raw, 0..) |*v, i| v.* = xblas.val(T, i, 27);
        var x_sugar2: [n * 2]T = undefined;
        for (&x_sugar2, 0..) |*v, i| v.* = xblas.val(T, i, 27);
        try B.trmmRaw(&ws, .left, .lower, .no, .non_unit, &l, n, &x_raw, 2, n, 2, alpha, 1);
        const x_view2 = try MatrixView(T).initWithLd(&x_sugar2, n, 2, 2);
        try B.trmm(&ws, l_view.asConst(), x_view2, .{ .uplo = .lower, .alpha = alpha });
        try expectSugarBuffersClose(T, &x_raw, &x_sugar2);
    }
}
