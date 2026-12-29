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

pub const Complex = complex_mod.Complex;
pub const ComplexF32 = complex_mod.ComplexF32;
pub const ComplexF64 = complex_mod.ComplexF64;

pub const Side = enum { left, right };
pub const Uplo = enum { lower, upper };
pub const Trans = enum { no, transpose, conjugate };
pub const Diag = enum { non_unit, unit };

pub const Error = error{
    OutOfMemory,
    DimensionMismatch,
    InvalidThreadCount,
    InvalidArgument,
};

/// Required element span of a row-major `rows x cols` view with row stride `ld`.
fn matrixViewRequiredLen(rows: usize, ld: usize, cols: usize) Error!usize {
    if (rows == 0 or cols == 0) return 0;
    if (ld < cols) return error.DimensionMismatch;
    const row_span = std.math.mul(usize, rows - 1, ld) catch return error.DimensionMismatch;
    return std.math.add(usize, row_span, cols) catch return error.DimensionMismatch;
}

fn MatrixViewImpl(comptime T: type, comptime is_const: bool) type {
    const Data = if (is_const) []const T else []T;
    return struct {
        data: Data,
        rows: usize,
        cols: usize,
        ld: usize,

        const Self = @This();

        /// Create a dense row-major view (`ld = cols`).
        pub fn init(data: Data, rows: usize, cols: usize) Error!Self {
            return initWithLd(data, rows, cols, cols);
        }

        /// Create a row-major view with an explicit leading dimension.
        pub fn initWithLd(data: Data, rows: usize, cols: usize, ld: usize) Error!Self {
            if (ld < cols) return error.DimensionMismatch;
            const need = try matrixViewRequiredLen(rows, ld, cols);
            if (data.len < need) return error.DimensionMismatch;
            return .{ .data = data, .rows = rows, .cols = cols, .ld = ld };
        }

        /// Zero-copy submatrix starting at 0-based `(r0, c0)`.
        pub fn sub(self: Self, r0: usize, c0: usize, rows: usize, cols: usize) Error!Self {
            if (r0 > self.rows or rows > self.rows - r0) return error.DimensionMismatch;
            if (c0 > self.cols or cols > self.cols - c0) return error.DimensionMismatch;
            if (self.ld < cols) return error.DimensionMismatch;
            const need = try matrixViewRequiredLen(rows, self.ld, cols);
            if (need == 0) {
                return .{ .data = self.data[0..0], .rows = rows, .cols = cols, .ld = self.ld };
            }
            const row_off = std.math.mul(usize, r0, self.ld) catch return error.DimensionMismatch;
            const off = std.math.add(usize, row_off, c0) catch return error.DimensionMismatch;
            if (off > self.data.len or need > self.data.len - off) return error.DimensionMismatch;
            return .{ .data = self.data[off .. off + need], .rows = rows, .cols = cols, .ld = self.ld };
        }

        pub fn at(self: Self, i: usize, j: usize) Error!T {
            if (i >= self.rows or j >= self.cols) return error.DimensionMismatch;
            return self.data[i * self.ld + j];
        }

        pub fn asConst(self: Self) ConstMatrixView(T) {
            return ConstMatrixView(T){
                .data = self.data,
                .rows = self.rows,
                .cols = self.cols,
                .ld = self.ld,
            };
        }
    };
}

/// Mutable row-major matrix view over a slice (`data[i * ld + j]`).
pub fn MatrixView(comptime T: type) type {
    return MatrixViewImpl(T, false);
}

/// Read-only companion of `MatrixView`.
pub fn ConstMatrixView(comptime T: type) type {
    return MatrixViewImpl(T, true);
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

inline fn alignUp(x: usize, a: usize) usize {
    return ((x + a - 1) / a) * a;
}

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

    // Complex microkernel registers: 2*mr*cnrv accumulators (re/im), 2*cnrv B
    // vectors and 3 broadcasts, with cnrv = cplx_nr / lanes = 2. Use mr = 4
    // only when that fits the register file (e.g. not f32 on AVX2).
    const cplx_regs = config.Arch.registerCount(config.arch);
    const cplx_mr: usize = if (base_cfg.lanes >= 8 and 2 * 4 * 2 + 2 * 2 + 3 <= cplx_regs) 4 else 2;
    const cplx_nr: usize = 2 * base_cfg.lanes;
    const cplx_mc: usize = @max(cplx_mr, ((base_cfg.mc / 2) / cplx_mr) * cplx_mr);
    const cplx_nc: usize = @max(cplx_nr, ((base_cfg.nc / 2) / cplx_nr) * cplx_nr);
    const cplx_kc: usize = @max(256, 256 * ((base_cfg.kc / 2) / 256));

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

        pub const scalar: type = Real;
        pub const RealScalar: type = real_scalar;
        pub const simd: bool = use_simd;

        const vw: usize = if (use_simd or is_cplx) cfg.lanes else 1;
        const mr: usize = cfg.mr;
        const nr: usize = cfg.nr;
        const nrv: usize = if (use_simd) nr / vw else nr;
        const V = if (use_simd) @Vector(vw, Real) else void;
        pub const MR: usize = mr;
        pub const NR: usize = nr;
        pub const KUNROLL: usize = cfg.kunroll;
        pub const MC: usize = cfg.mc;
        pub const KC: usize = cfg.kc;
        pub const NC: usize = cfg.nc;
        pub const NB_TRSM: usize = cfg.nb_trsm;
        pub const TRSM_LEAF: usize = cfg.trsm_leaf;
        pub const TRSM_REC_MIN: usize = cfg.trsm_rec_min;
        pub const MIN_PANEL: usize = cfg.min_panel;
        const KCP: usize = alignUp(KC, KUNROLL);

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
        }

        const StoreMode = enum { full, lower, upper };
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
                var k: usize = 0;
                while (k + KUNROLL <= kc) : (k += KUNROLL) {
                    inline for (0..KUNROLL) |u| {
                        var bv: [nrv]V = undefined;
                        inline for (0..nrv) |q| bv[q] = vload(bp + (k + u) * nr + q * vw);
                        inline for (0..mr) |i| {
                            const av: V = @splat(ap[i * kc + k + u]);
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
                        const av: V = @splat(ap[i * kc + k]);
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
                var acc: [mr][nrv]V = undefined;
                inline for (0..mr) |i| {
                    inline for (0..nrv) |q| acc[i][q] = @splat(@as(Real, 0));
                }
                var k: usize = 0;
                while (k < kc) : (k += 1) {
                    var bv: [nrv]V = undefined;
                    inline for (0..nrv) |q| bv[q] = vload(bp + k * nr + q * vw);
                    var i: usize = 0;
                    while (i < mr_eff) : (i += 1) {
                        const av: V = @splat(ap[i * kc + k]);
                        inline for (0..nrv) |q| {
                            acc[i][q] = fma(V, av, bv[q], acc[i][q]);
                        }
                    }
                }
                var i: usize = 0;
                while (i < mr_eff) : (i += 1) {
                    const g = gi0 + i;
                    const dst = c + i * ldc;
                    var q: usize = 0;
                    while (q < nrv) : (q += 1) {
                        const qb = q * vw;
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
                inline for (0..mr) |i| av[i] = if (i < rows) ap[i * kcp + k] else ops.zero();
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
            var ir: usize = 0;
            while (ir < mc) : (ir += mr) {
                const rows = @min(mr, mc - ir);
                const base = (ir / mr) * mr * kcp;
                var i: usize = 0;
                while (i < rows) : (i += 1) {
                    const gi = ic + ir + i;
                    const dst = ap + base + i * kcp;
                    if (!tr) {
                        const src = a + gi * lda + pc;
                        if (!cj and ops.isOne(alpha)) {
                            @memcpy(dst[0..kc], src[0..kc]);
                        } else {
                            var k: usize = 0;
                            while (k < kc) : (k += 1) {
                                var v = src[k];
                                if (cj) v = ops.conj(v);
                                if (!ops.isOne(alpha)) v = ops.mul(alpha, v);
                                dst[k] = v;
                            }
                        }
                    } else {
                        var k: usize = 0;
                        while (k < kc) : (k += 1) {
                            var v = a[(pc + k) * lda + gi];
                            if (cj) v = ops.conj(v);
                            if (!ops.isOne(alpha)) v = ops.mul(alpha, v);
                            dst[k] = v;
                        }
                    }
                    var k: usize = kc;
                    while (k < kcp) : (k += 1) dst[k] = ops.zero();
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
            while (ir < mc) : (ir += mr) {
                const rows = @min(mr, mc - ir);
                const base = (ir / mr) * mr * kcp;
                var i: usize = 0;
                while (i < rows) : (i += 1) {
                    const gi = ic + ir + i;
                    const dst = ap + base + i * kcp;
                    var k: usize = 0;
                    while (k < kc) : (k += 1) {
                        var v = symElem(upper, herm, a, lda, gi, pc + k);
                        if (!ops.isOne(alpha)) v = ops.mul(alpha, v);
                        dst[k] = v;
                    }
                    k = kc;
                    while (k < kcp) : (k += 1) dst[k] = ops.zero();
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
                            dst[c] = symElem(upper, herm, a, lda, pc + k, jc + jr + c);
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
                    .transpose => packAGen(true, false, g.a, g.lda, ic, mc, pc, kc, g.alpha, ap, kcp),
                    .conjugate => packAGen(true, true, g.a, g.lda, ic, mc, pc, kc, g.alpha, ap, kcp),
                }
            } else {
                const herm = g.a_sym == .hermitian;
                if (g.uplo_upper) {
                    if (herm) {
                        packASym(true, true, g.a, g.lda, ic, mc, pc, kc, g.alpha, ap, kcp);
                    } else {
                        packASym(true, false, g.a, g.lda, ic, mc, pc, kc, g.alpha, ap, kcp);
                    }
                } else {
                    if (herm) {
                        packASym(false, true, g.a, g.lda, ic, mc, pc, kc, g.alpha, ap, kcp);
                    } else {
                        packASym(false, false, g.a, g.lda, ic, mc, pc, kc, g.alpha, ap, kcp);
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
                    .transpose => packBGen(true, false, g.b, g.ldb, pc, kc, jc, nj, bp, kcp),
                    .conjugate => packBGen(true, true, g.b, g.ldb, pc, kc, jc, nj, bp, kcp),
                }
            } else {
                const herm = g.b_sym == .hermitian;
                if (g.uplo_upper) {
                    if (herm) {
                        packBSym(true, true, g.b, g.ldb, pc, kc, jc, nj, bp, kcp);
                    } else {
                        packBSym(true, false, g.b, g.ldb, pc, kc, jc, nj, bp, kcp);
                    }
                } else {
                    if (herm) {
                        packBSym(false, true, g.b, g.ldb, pc, kc, jc, nj, bp, kcp);
                    } else {
                        packBSym(false, false, g.b, g.ldb, pc, kc, jc, nj, bp, kcp);
                    }
                }
            }
        }

        // ------------------------------------------------------------------
        // Workspace
        // ------------------------------------------------------------------

        pub const Workspace = struct {
            allocator: std.mem.Allocator,
            a: []Real,
            b: []Real,
            max_threads: usize,
            pool: *pool.Pool,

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
                const b_len = std.math.mul(usize, KCP, b_cols) catch return error.OutOfMemory;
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
            a_trans: Trans,
            a_sym: SymKind,
            b: [*]const Real,
            ldb: usize,
            b_trans: Trans,
            b_sym: SymKind,
            uplo_upper: bool,
            m: usize,
            n: usize,
            k: usize,
            alpha: Real,
            mode: StoreMode,
            ap_base: [*]Real,
            bp_base: [*]Real,
        };

        const CplxImpl = if (is_cplx) struct {
            const R = BaseReal;
            const CV = @Vector(vw, R);
            const cmr = mr;
            const cnr = nr;
            const cnrv = cnr / vw;

            comptime {
                if (cnr % vw != 0) @compileError("complex NR not multiple of vector width");
            }

            inline fn vload(p: [*]const R) CV {
                return @as(*align(1) const CV, @ptrCast(p)).*;
            }
            inline fn vstore(p: [*]R, v: CV) void {
                @as(*align(1) CV, @ptrCast(p)).* = v;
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

            fn packA(g: *const GemmCtx, apc: [*]Real, ic: usize, mc: usize, pc: usize, kc: usize, kcp: usize) void {
                var ir: usize = 0;
                while (ir < mc) : (ir += cmr) {
                    const rows = @min(cmr, mc - ir);
                    const panel_off = (ir / cmr) * cmr * kcp;
                    const base_r: [*]R = @ptrCast(@alignCast(apc + panel_off));
                    var i: usize = 0;
                    while (i < rows) : (i += 1) {
                        const rrow = base_r + i * kcp;
                        const irow = base_r + cmr * kcp + i * kcp;
                        var k: usize = 0;
                        while (k < kc) : (k += 1) {
                            const gi = ic + ir + i;
                            const gk = pc + k;
                            var v: Real = undefined;
                            if (g.a_sym == .none) {
                                switch (g.a_trans) {
                                    .no => v = g.a[gi * g.lda + gk],
                                    .transpose => v = g.a[gk * g.lda + gi],
                                    .conjugate => v = ops.conj(g.a[gk * g.lda + gi]),
                                }
                            } else {
                                const herm = g.a_sym == .hermitian;
                                v = symVal(g.a, g.lda, gi, gk, g.uplo_upper, herm);
                            }
                            if (!ops.isOne(g.alpha)) v = ops.mul(g.alpha, v);
                            rrow[k] = v.re;
                            irow[k] = v.im;
                        }
                        while (k < kcp) : (k += 1) {
                            rrow[k] = 0;
                            irow[k] = 0;
                        }
                    }
                }
            }

            fn packB(g: *const GemmCtx, bpc: [*]Real, pc: usize, kc: usize, jc: usize, nj: usize, kcp: usize) void {
                var jr: usize = 0;
                while (jr < nj) : (jr += cnr) {
                    const panel_off = (jr / cnr) * cnr * kcp;
                    const base_r: [*]R = @ptrCast(@alignCast(bpc + panel_off));
                    const base_i: [*]R = base_r + kcp * cnr;
                    var k: usize = 0;
                    while (k < kc) : (k += 1) {
                        const rrow = base_r + k * cnr;
                        const irow = base_i + k * cnr;
                        var c: usize = 0;
                        while (c < cnr) : (c += 1) {
                            if (jr + c < nj) {
                                var v: Real = undefined;
                                if (g.b_sym == .none) {
                                    switch (g.b_trans) {
                                        .no => v = g.b[(pc + k) * g.ldb + jc + jr + c],
                                        .transpose => v = g.b[(jc + jr + c) * g.ldb + pc + k],
                                        .conjugate => v = ops.conj(g.b[(jc + jr + c) * g.ldb + pc + k]),
                                    }
                                } else {
                                    const herm = g.b_sym == .hermitian;
                                    v = symVal(g.b, g.ldb, pc + k, jc + jr + c, g.uplo_upper, herm);
                                }
                                rrow[c] = v.re;
                                irow[c] = v.im;
                            } else {
                                rrow[c] = 0;
                                irow[c] = 0;
                            }
                        }
                    }
                    while (k < kcp) : (k += 1) {
                        const rrow = base_r + k * cnr;
                        const irow = base_i + k * cnr;
                        var c: usize = 0;
                        while (c < cnr) : (c += 1) {
                            rrow[c] = 0;
                            irow[c] = 0;
                        }
                    }
                }
            }

            inline fn kernelFull(
                apr: [*]const R,
                bpr: [*]const R,
                c: [*]Real,
                ldc: usize,
                kcp: usize,
            ) void {
                @setEvalBranchQuota(200_000);
                const apr_i = apr + cmr * kcp;
                const bpr_i = bpr + kcp * cnr;
                var cr: [cmr][cnrv]CV = undefined;
                var ci: [cmr][cnrv]CV = undefined;
                inline for (0..cmr) |i| {
                    inline for (0..cnrv) |q| {
                        cr[i][q] = @splat(@as(R, 0));
                        ci[i][q] = @splat(@as(R, 0));
                    }
                }
                var k: usize = 0;
                while (k + KUNROLL <= kcp) : (k += KUNROLL) {
                    inline for (0..KUNROLL) |u| {
                        const kk = k + u;
                        var br: [cnrv]CV = undefined;
                        var bi: [cnrv]CV = undefined;
                        inline for (0..cnrv) |q| {
                            br[q] = vload(bpr + kk * cnr + q * vw);
                            bi[q] = vload(bpr_i + kk * cnr + q * vw);
                        }
                        inline for (0..cmr) |i| {
                            const ar_s = apr[i * kcp + kk];
                            const ai_s = apr_i[i * kcp + kk];
                            const ar: CV = @splat(ar_s);
                            const ai: CV = @splat(ai_s);
                            const nai: CV = @splat(-ai_s);
                            inline for (0..cnrv) |q| {
                                var re = fma(CV, ar, br[q], cr[i][q]);
                                re = fma(CV, nai, bi[q], re);
                                cr[i][q] = re;
                                var im = fma(CV, ar, bi[q], ci[i][q]);
                                im = fma(CV, ai, br[q], im);
                                ci[i][q] = im;
                            }
                        }
                    }
                }
                while (k < kcp) : (k += 1) {
                    var br: [cnrv]CV = undefined;
                    var bi: [cnrv]CV = undefined;
                    inline for (0..cnrv) |q| {
                        br[q] = vload(bpr + k * cnr + q * vw);
                        bi[q] = vload(bpr_i + k * cnr + q * vw);
                    }
                    inline for (0..cmr) |i| {
                        const ar_s = apr[i * kcp + k];
                        const ai_s = apr_i[i * kcp + k];
                        const ar: CV = @splat(ar_s);
                        const ai: CV = @splat(ai_s);
                        const nai: CV = @splat(-ai_s);
                        inline for (0..cnrv) |q| {
                            var re = fma(CV, ar, br[q], cr[i][q]);
                            re = fma(CV, nai, bi[q], re);
                            cr[i][q] = re;
                            var im = fma(CV, ar, bi[q], ci[i][q]);
                            im = fma(CV, ai, br[q], im);
                            ci[i][q] = im;
                        }
                    }
                }
                inline for (0..cmr) |i| {
                    const crow = c + i * ldc;
                    inline for (0..cnrv) |q| {
                        inline for (0..vw) |lane| {
                            const j = q * vw + lane;
                            const old = crow[j];
                            crow[j] = .{ .re = old.re + cr[i][q][lane], .im = old.im + ci[i][q][lane] };
                        }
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
                const apr_i = apr + cmr * kcp;
                const bpr_i = bpr + kcp * cnr;
                var i: usize = 0;
                while (i < rows) : (i += 1) {
                    const g = row_base + i;
                    const crow = c + i * ldc;
                    var j: usize = 0;
                    while (j < cols) : (j += 1) {
                        if (mode == .lower and g < col_base + j) continue;
                        if (mode == .upper and g > col_base + j) continue;
                        var sr: R = 0;
                        var si: R = 0;
                        var k: usize = 0;
                        while (k < kcp) : (k += 1) {
                            const ar = apr[i * kcp + k];
                            const ai = apr_i[i * kcp + k];
                            const br = bpr[k * cnr + j];
                            const bi = bpr_i[k * cnr + j];
                            // Same order as the vector microkernel so edge
                            // tiles round identically across strip layouts.
                            sr = fma(R, -ai, bi, fma(R, ar, br, sr));
                            si = fma(R, ai, br, fma(R, ar, bi, si));
                        }
                        const old = crow[j];
                        crow[j] = .{ .re = old.re + sr, .im = old.im + si };
                    }
                }
            }

            fn gemmStripC(g: *const GemmCtx, worker: usize, nworkers: usize) void {
                const bstride = alignUp((NC + nworkers - 1) / nworkers, NR);
                var jc: usize = 0;
                while (jc < g.n) : (jc += NC) {
                    const nj = @min(NC, g.n - jc);
                    const sr = stripRange(g, jc, nj, worker, nworkers);
                    // Balanced triangular strips can exceed the fixed slot:
                    // process them in slot-wide sub-strips.
                    var s0 = sr.c0;
                    while (s0 < sr.c1) : (s0 += bstride) {
                        const c0 = s0;
                        const c1 = @min(sr.c1, s0 + bstride);
                        const wnj = c1 - c0;
                        const bprc = g.bp_base + worker * KCP * bstride;
                        const aprc = g.ap_base + worker * MC * KCP;
                        var pc: usize = 0;
                        while (pc < g.k) : (pc += KC) {
                            const kc = @min(KC, g.k - pc);
                            const kcp = alignUp(kc, KUNROLL);
                            packB(g, bprc, pc, kc, jc + c0, wnj, kcp);
                            var ic: usize = if (g.mode == .full)
                                0
                            else if (g.mode == .lower)
                                ((jc + c0) / MC) * MC
                            else
                                0;
                            while (ic < g.m) {
                                if (g.mode == .upper and ic >= jc + c1) break;
                                const mc = @min(MC, g.m - ic);
                                packA(g, aprc, ic, mc, pc, kc, kcp);
                                var ir: usize = 0;
                                while (ir < mc) : (ir += MR) {
                                    const rows = @min(MR, mc - ir);
                                    const gi = ic + ir;
                                    const apanel_off = (ir / cmr) * cmr * kcp;
                                    const apanel: [*]const R = @ptrCast(@alignCast(aprc + apanel_off));
                                    var jr: usize = 0;
                                    while (jr < wnj) : (jr += NR) {
                                        const cols = @min(NR, wnj - jr);
                                        const gj = jc + c0 + jr;
                                        const bpanel_off = (jr / cnr) * cnr * kcp;
                                        const bpanel: [*]const R = @ptrCast(@alignCast(bprc + bpanel_off));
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
                }
            }
        } else struct {};

        const StripRange = struct { c0: usize, c1: usize };

        /// Columns [c0, c1) of the NC panel at `jc` owned by `worker`. Full
        /// GEMM uses equal NR-aligned strips. Triangular stores (SYRK/HERK/...)
        /// do uneven work per column (lower: m - j rows, upper: j + 1), so
        /// their NR-aligned strips are sized for equal work instead. Packed-B
        /// slots stay per worker (`worker * KCP * bstride`): workers move
        /// through the NC panels unsynchronized, so slots must not depend on
        /// the panel.
        fn stripRange(g: *const GemmCtx, jc: usize, nj: usize, worker: usize, nworkers: usize) StripRange {
            if (g.mode == .full or nworkers == 1) {
                const sw = alignUp((nj + nworkers - 1) / nworkers, NR);
                const c0 = @min(nj, worker * sw);
                return .{ .c0 = c0, .c1 = @min(nj, c0 + sw) };
            }
            return .{ .c0 = triBound(g, jc, nj, worker, nworkers), .c1 = triBound(g, jc, nj, worker + 1, nworkers) };
        }

        inline fn colWork(g: *const GemmCtx, col: usize) u128 {
            return if (g.mode == .lower) g.m -| col else @min(col + 1, g.m);
        }

        /// Smallest NR-aligned column c (or nj) whose prefix of the panel holds
        /// at least t/nworkers of the panel's triangular work.
        fn triBound(g: *const GemmCtx, jc: usize, nj: usize, t: usize, nworkers: usize) usize {
            if (t == 0) return 0;
            if (t >= nworkers) return nj;
            var total: u128 = 0;
            for (0..nj) |j| total += colWork(g, jc + j);
            var acc: u128 = 0;
            var c: usize = 0;
            while (c < nj) : (c += NR) {
                if (acc * nworkers >= total * t) return c;
                for (c..@min(c + NR, nj)) |j| acc += colWork(g, jc + j);
            }
            return nj;
        }

        fn gemmStrip(g: *const GemmCtx, worker: usize, nworkers: usize) void {
            if (comptime is_cplx) {
                CplxImpl.gemmStripC(g, worker, nworkers);
                return;
            }
            const bstride = alignUp((NC + nworkers - 1) / nworkers, nr);
            var jc: usize = 0;
            while (jc < g.n) : (jc += NC) {
                const nj = @min(NC, g.n - jc);
                const sr = stripRange(g, jc, nj, worker, nworkers);
                // Balanced triangular strips can exceed the fixed slot:
                // process them in slot-wide sub-strips.
                var s0 = sr.c0;
                while (s0 < sr.c1) : (s0 += bstride) {
                    const c0 = s0;
                    const c1 = @min(sr.c1, s0 + bstride);
                    const wnj = c1 - c0;
                    const bpr = g.bp_base + worker * KCP * bstride;
                    const apr = g.ap_base + worker * MC * KCP;
                    var pc: usize = 0;
                    while (pc < g.k) : (pc += KC) {
                        const kc = @min(KC, g.k - pc);
                        const kcp = alignUp(kc, KUNROLL);
                        packBForCtx(g, bpr, pc, kc, jc + c0, wnj, kcp);

                        var ic: usize = if (g.mode == .full)
                            0
                        else if (g.mode == .lower)
                            ((jc + c0) / MC) * MC
                        else
                            0;
                        while (ic < g.m) {
                            if (g.mode == .upper and ic >= jc + c1) break;
                            const mc = @min(MC, g.m - ic);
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
                                        const rows = @min(mr, mc - ir);
                                        const gi = ic + ir;
                                        const apptr = apr + ir * kcp;
                                        var jr: usize = 0;
                                        while (jr < wnj) : (jr += nr) {
                                            const cols = @min(nr, wnj - jr);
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
                                    const rows = @min(mr, mc - ir);
                                    const gi = ic + ir;
                                    const apptr = apr + ir * kcp;
                                    var jr: usize = 0;
                                    while (jr < wnj) : (jr += nr) {
                                        const cols = @min(nr, wnj - jr);
                                        const gj = jc + c0 + jr;
                                        const bpptr = bpr + jr * kcp;
                                        const cptr = g.c + gi * g.ldc + gj;
                                        if (g.mode == .lower) {
                                            if (gi + rows > gj) {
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
            }
        }

        fn gemmJobRun(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const g: *const GemmCtx = @ptrCast(@alignCast(ctx));
            gemmStrip(g, worker, nworkers);
        }

        fn effectiveThreads(ws: *const Workspace, requested: usize, work: usize, ncols: usize) usize {
            if (requested <= 1 or ncols == 0) return 1;
            if (work < MIN_PANEL) return 1;
            if (ncols / nr < 2) return 1;
            return @min(requested, ws.max_threads);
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
            if (t > 1) {
                ws.pool.run(.{ .ctx = @ptrCast(ctx), .runFn = gemmJobRun }, @min(t, strips));
                return;
            }
            gemmStrip(ctx, 0, 1);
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
            if (requested <= 1 or work < MIN_PANEL) return null;
            // Triangular stores and symmetric A reads use absolute row indices.
            if (g.mode != .full or g.a_sym != .none) return null;
            const want = @min(requested, ws.max_threads, g.m / MR);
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
                sub.a = if (g.a_trans == .no) g.a + r0 * g.lda else g.a + r0;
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
            a_trans: Trans,
            b: [*]const Real,
            ldb: usize,
            b_trans: Trans,
            m: usize,
            n: usize,
            k: usize,
            alpha: Real,
            ap: [*]Real,
            bp: BPack,
        ) void {
            if (m == 0 or n == 0 or k == 0) return;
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
            const step = @min(NC, bp.cols);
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
                    .b = if (b_trans == .no) b + j else b + j * ldb,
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
        // GEMM
        // ------------------------------------------------------------------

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
            scaleFull(c, ldc, m, n, beta);
            const work = mulCap(mulCap(m, n, sat), k, sat);
            const ctx = GemmCtx{
                .c = c,
                .ldc = ldc,
                .a = a,
                .lda = lda,
                .a_trans = transa,
                .a_sym = .none,
                .b = b,
                .ldb = ldb,
                .b_trans = transb,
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
            return gemmRaw(ws, .no, .no, c, ldc, a, lda, b, ldb, m, n, k, alpha, beta, threads);
        }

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
            return gemmRaw(ws, .no, .transpose, c, ldc, a, lda, b, ldb, m, n, k, alpha, beta, threads);
        }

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
            const b_trans: Trans = if (trans == .no) .transpose else .no;
            const work = mulCap(mulCap(n, n, sat), k, sat) / 2;
            const ctx = GemmCtx{
                .c = c,
                .ldc = ldc,
                .a = a,
                .lda = lda,
                .a_trans = trans,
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
            const r_trans: Trans = if (trans == .no) .transpose else .no;
            const work = mulCap(mulCap(n, n, sat), k, sat) / 2; // one triangle per pass
            const ctx1 = GemmCtx{
                .c = c,
                .ldc = ldc,
                .a = a,
                .lda = lda,
                .a_trans = trans,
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
            launchGemm(ws, req, work, n, &ctx1);
            const ctx2 = GemmCtx{
                .c = c,
                .ldc = ldc,
                .a = b,
                .lda = ldb,
                .a_trans = trans,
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
            launchGemm(ws, req, work, n, &ctx2);
        }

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
            const l_trans: Trans = if (trC) .conjugate else .no;
            const r_trans: Trans = if (trC) .no else .conjugate;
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
            const l_trans: Trans = if (trC) .conjugate else .no;
            const r_trans: Trans = if (trC) .no else .conjugate;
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
            launchGemm(ws, req, work, n, &ctx1);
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
            launchGemm(ws, req, work, n, &ctx2);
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
            trans: Trans,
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
                const av: V = @splat(a);
                var j: usize = 0;
                while (j + vw <= n) : (j += vw) {
                    Simd.vstore(dst + j, Simd.vload(dst + j) - Simd.vload(src + j) * av);
                }
                while (j < n) : (j += 1) dst[j] = ops.sub(dst[j], ops.mul(a, src[j]));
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
        ) void {
            var r: usize = 0;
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
                    const jb = @min(NB_TRSM, m - j0);
                    trsmLeftDiag(trans, diag, a, lda, x, ldx, j0, jb, nrhs, upper);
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
                    trsmLeftDiag(trans, diag, a, lda, x, ldx, j0, jb, nrhs, upper);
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
                    const j0 = if (jb_end > NB_TRSM) jb_end - NB_TRSM else 0;
                    const jb = jb_end - j0;
                    trsmRightDiag(trans, diag, a, lda, x, ldx, m, j0, jb, upper);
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
                    const jb = @min(NB_TRSM, n - j0);
                    trsmRightDiag(trans, diag, a, lda, x, ldx, m, j0, jb, upper);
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
            if (n <= TRSM_REC_MIN) {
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
                trmmLeftDiag(trans, diag, a, lda, b, ldb, 0, m, n, upper);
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
                trmmRightDiag(trans, diag, a, lda, b, ldb, m, 0, n, upper);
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
                const sw = (g.n + nworkers - 1) / nworkers;
                const bstride = alignUp(sw, NR);
                const c0 = worker * sw;
                if (c0 >= g.n) return;
                const c1 = @min(g.n, c0 + sw);
                const r = c1 - c0;
                const ap = g.ws.a.ptr + worker * MC * KCP;
                const bp = BPack{ .ptr = g.ws.b.ptr + worker * KCP * bstride, .cols = bstride };
                switch (g.trans) {
                    .no => switch (g.diag) {
                        .non_unit => if (g.trmm)
                            trmmLeftRec(.no, .non_unit, g.a, g.lda, g.x + c0, g.ldx, g.m, r, g.upper, ap, bp)
                        else
                            trsmLeftRec(.no, .non_unit, g.a, g.lda, g.x + c0, g.ldx, g.m, r, g.upper, ap, bp),
                        .unit => if (g.trmm)
                            trmmLeftRec(.no, .unit, g.a, g.lda, g.x + c0, g.ldx, g.m, r, g.upper, ap, bp)
                        else
                            trsmLeftRec(.no, .unit, g.a, g.lda, g.x + c0, g.ldx, g.m, r, g.upper, ap, bp),
                    },
                    .transpose => switch (g.diag) {
                        .non_unit => if (g.trmm)
                            trmmLeftRec(.transpose, .non_unit, g.a, g.lda, g.x + c0, g.ldx, g.m, r, g.upper, ap, bp)
                        else
                            trsmLeftRec(.transpose, .non_unit, g.a, g.lda, g.x + c0, g.ldx, g.m, r, g.upper, ap, bp),
                        .unit => if (g.trmm)
                            trmmLeftRec(.transpose, .unit, g.a, g.lda, g.x + c0, g.ldx, g.m, r, g.upper, ap, bp)
                        else
                            trsmLeftRec(.transpose, .unit, g.a, g.lda, g.x + c0, g.ldx, g.m, r, g.upper, ap, bp),
                    },
                    .conjugate => switch (g.diag) {
                        .non_unit => if (g.trmm)
                            trmmLeftRec(.conjugate, .non_unit, g.a, g.lda, g.x + c0, g.ldx, g.m, r, g.upper, ap, bp)
                        else
                            trsmLeftRec(.conjugate, .non_unit, g.a, g.lda, g.x + c0, g.ldx, g.m, r, g.upper, ap, bp),
                        .unit => if (g.trmm)
                            trmmLeftRec(.conjugate, .unit, g.a, g.lda, g.x + c0, g.ldx, g.m, r, g.upper, ap, bp)
                        else
                            trsmLeftRec(.conjugate, .unit, g.a, g.lda, g.x + c0, g.ldx, g.m, r, g.upper, ap, bp),
                    },
                }
            } else {
                const sw = (g.m + nworkers - 1) / nworkers;
                const r0 = worker * sw;
                if (r0 >= g.m) return;
                const r = @min(sw, g.m - r0);
                const ap = g.ws.a.ptr + worker * MC * KCP;
                const bp = BPack{ .ptr = g.ws.b.ptr + worker * KCP * g.segcols, .cols = g.segcols };
                switch (g.trans) {
                    .no => switch (g.diag) {
                        .non_unit => if (g.trmm)
                            trmmRightRec(.no, .non_unit, g.a, g.lda, g.x + r0 * g.ldx, g.ldx, r, g.n, g.upper, ap, bp)
                        else
                            trsmRightRec(.no, .non_unit, g.a, g.lda, g.x + r0 * g.ldx, g.ldx, r, g.n, g.upper, ap, bp),
                        .unit => if (g.trmm)
                            trmmRightRec(.no, .unit, g.a, g.lda, g.x + r0 * g.ldx, g.ldx, r, g.n, g.upper, ap, bp)
                        else
                            trsmRightRec(.no, .unit, g.a, g.lda, g.x + r0 * g.ldx, g.ldx, r, g.n, g.upper, ap, bp),
                    },
                    .transpose => switch (g.diag) {
                        .non_unit => if (g.trmm)
                            trmmRightRec(.transpose, .non_unit, g.a, g.lda, g.x + r0 * g.ldx, g.ldx, r, g.n, g.upper, ap, bp)
                        else
                            trsmRightRec(.transpose, .non_unit, g.a, g.lda, g.x + r0 * g.ldx, g.ldx, r, g.n, g.upper, ap, bp),
                        .unit => if (g.trmm)
                            trmmRightRec(.transpose, .unit, g.a, g.lda, g.x + r0 * g.ldx, g.ldx, r, g.n, g.upper, ap, bp)
                        else
                            trsmRightRec(.transpose, .unit, g.a, g.lda, g.x + r0 * g.ldx, g.ldx, r, g.n, g.upper, ap, bp),
                    },
                    .conjugate => switch (g.diag) {
                        .non_unit => if (g.trmm)
                            trmmRightRec(.conjugate, .non_unit, g.a, g.lda, g.x + r0 * g.ldx, g.ldx, r, g.n, g.upper, ap, bp)
                        else
                            trsmRightRec(.conjugate, .non_unit, g.a, g.lda, g.x + r0 * g.ldx, g.ldx, r, g.n, g.upper, ap, bp),
                        .unit => if (g.trmm)
                            trmmRightRec(.conjugate, .unit, g.a, g.lda, g.x + r0 * g.ldx, g.ldx, r, g.n, g.upper, ap, bp)
                        else
                            trsmRightRec(.conjugate, .unit, g.a, g.lda, g.x + r0 * g.ldx, g.ldx, r, g.n, g.upper, ap, bp),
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
            const work = mulCap(mulCap(m, n, sat), if (side_left) m else n, sat) / 2;
            var t = effectiveThreads(ws, req, work, if (side_left) n else m);
            var serial_bp = BPack{ .ptr = ws.b.ptr, .cols = NC };
            // Too few RHS columns (left) or rows (right) to split well: solve
            // serially but run the trailing GEMM updates threaded.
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
                    .no => switch (diag) {
                        .non_unit => if (is_trmm)
                            if (side_left)
                                trmmLeftRec(.no, .non_unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp)
                            else
                                trmmRightRec(.no, .non_unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp)
                        else if (side_left)
                            trsmLeftRec(.no, .non_unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp)
                        else
                            trsmRightRec(.no, .non_unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp),
                        .unit => if (is_trmm)
                            if (side_left)
                                trmmLeftRec(.no, .unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp)
                            else
                                trmmRightRec(.no, .unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp)
                        else if (side_left)
                            trsmLeftRec(.no, .unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp)
                        else
                            trsmRightRec(.no, .unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp),
                    },
                    .transpose => switch (diag) {
                        .non_unit => if (is_trmm)
                            if (side_left)
                                trmmLeftRec(.transpose, .non_unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp)
                            else
                                trmmRightRec(.transpose, .non_unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp)
                        else if (side_left)
                            trsmLeftRec(.transpose, .non_unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp)
                        else
                            trsmRightRec(.transpose, .non_unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp),
                        .unit => if (is_trmm)
                            if (side_left)
                                trmmLeftRec(.transpose, .unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp)
                            else
                                trmmRightRec(.transpose, .unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp)
                        else if (side_left)
                            trsmLeftRec(.transpose, .unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp)
                        else
                            trsmRightRec(.transpose, .unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp),
                    },
                    .conjugate => switch (diag) {
                        .non_unit => if (is_trmm)
                            if (side_left)
                                trmmLeftRec(.conjugate, .non_unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp)
                            else
                                trmmRightRec(.conjugate, .non_unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp)
                        else if (side_left)
                            trsmLeftRec(.conjugate, .non_unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp)
                        else
                            trsmRightRec(.conjugate, .non_unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp),
                        .unit => if (is_trmm)
                            if (side_left)
                                trmmLeftRec(.conjugate, .unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp)
                            else
                                trmmRightRec(.conjugate, .unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp)
                        else if (side_left)
                            trsmLeftRec(.conjugate, .unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp)
                        else
                            trsmRightRec(.conjugate, .unit, a, lda, x, ldx, m, n, upper, ws.a.ptr, serial_bp),
                    },
                }
                return;
            }
            if (side_left) {
                // Split RHS columns in NC-sized chunks so per-worker B panels fit.
                var base: usize = 0;
                while (base < n) : (base += NC) {
                    const chunk = @min(NC, n - base);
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
                const nworkers = @min(t, @max(@as(usize, 1), m));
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
        // Ergonomic (sugar) API
        // ------------------------------------------------------------------

        const default_alpha: Real = ops.one();
        const default_beta: Real = ops.zero();

        pub const GemmOptions = struct {
            alpha: Real = default_alpha,
            beta: Real = default_beta,
            trans_a: bool = false,
            trans_b: bool = false,
            threads: usize = 1,
        };

        pub const SyrkOptions = struct {
            uplo: Uplo = .lower,
            trans: bool = false,
            alpha: Real = default_alpha,
            beta: Real = default_beta,
            threads: usize = 1,
        };

        pub const TrsmOptions = struct {
            side: Side = .left,
            uplo: Uplo = .lower,
            transa: Trans = .no,
            diag: Diag = .non_unit,
            alpha: Real = default_alpha,
            threads: usize = 1,
        };

        pub const TrmmOptions = TrsmOptions;

        fn requireMutableView(comptime ViewType: type, comptime name: []const u8) void {
            if (ViewType != MatrixView(Real)) {
                @compileError(name ++ " must be a mutable jabr.MatrixView(" ++
                    @typeName(Real) ++ "), got " ++ @typeName(ViewType));
            }
        }

        fn requireAnyView(comptime ViewType: type, comptime name: []const u8) void {
            if (ViewType != MatrixView(Real) and ViewType != ConstMatrixView(Real)) {
                @compileError(name ++ " must be a jabr.MatrixView(" ++
                    @typeName(Real) ++ ") or ConstMatrixView, got " ++ @typeName(ViewType));
            }
        }

        fn validateView(v: anytype) Error!void {
            if (v.ld < v.cols) return error.DimensionMismatch;
            const need = try matrixViewRequiredLen(v.rows, v.ld, v.cols);
            if (v.data.len < need) return error.DimensionMismatch;
        }

        /// C = alpha * op(A) * op(B) + beta * C on matrix views.
        pub fn gemm(
            ws: *Workspace,
            c: anytype,
            a: anytype,
            b: anytype,
            options: GemmOptions,
        ) Error!void {
            comptime requireMutableView(@TypeOf(c), "gemm c");
            comptime requireAnyView(@TypeOf(a), "gemm a");
            comptime requireAnyView(@TypeOf(b), "gemm b");
            try validateView(c);
            try validateView(a);
            try validateView(b);

            const m = c.rows;
            const n = c.cols;
            const a_rows = if (options.trans_a) a.cols else a.rows;
            const a_cols = if (options.trans_a) a.rows else a.cols;
            const b_rows = if (options.trans_b) b.cols else b.rows;
            const b_cols = if (options.trans_b) b.rows else b.cols;
            if (a_rows != m or b_rows != a_cols or b_cols != n) return error.DimensionMismatch;
            const k = a_cols;
            const req = try resolveThreads(ws, options.threads);
            if (m == 0 or n == 0) return;
            if (k == 0 or ops.isZero(options.alpha)) {
                scaleFull(c.data.ptr, c.ld, m, n, options.beta);
                return;
            }
            const ta: Trans = if (options.trans_a) .transpose else .no;
            const tb: Trans = if (options.trans_b) .transpose else .no;
            try gemmRaw(
                ws,
                ta,
                tb,
                c.data.ptr,
                c.ld,
                a.data.ptr,
                a.ld,
                b.data.ptr,
                b.ld,
                m,
                n,
                k,
                options.alpha,
                options.beta,
                req,
            );
        }

        /// C = alpha * op(A) * op(A)^T + beta * C on the selected triangle.
        pub fn syrk(
            ws: *Workspace,
            c: anytype,
            a: anytype,
            options: SyrkOptions,
        ) Error!void {
            comptime requireMutableView(@TypeOf(c), "syrk c");
            comptime requireAnyView(@TypeOf(a), "syrk a");
            try validateView(c);
            try validateView(a);
            if (c.rows != c.cols) return error.DimensionMismatch;
            const n = c.rows;
            const a_rows = if (options.trans) a.cols else a.rows;
            const a_cols = if (options.trans) a.rows else a.cols;
            if (a_rows != n) return error.DimensionMismatch;
            const k = a_cols;
            const req = try resolveThreads(ws, options.threads);
            if (n == 0) return;
            if (k == 0 or ops.isZero(options.alpha)) {
                scaleTri(c.data.ptr, c.ld, n, options.beta, options.uplo == .upper);
                return;
            }
            const tr: Trans = if (options.trans) .transpose else .no;
            try syrkRaw(
                ws,
                options.uplo,
                tr,
                c.data.ptr,
                c.ld,
                a.data.ptr,
                a.ld,
                n,
                k,
                options.alpha,
                options.beta,
                req,
            );
        }

        /// Solve op(T) * X = alpha * X in place on the selected side/triangle.
        pub fn trsm(
            ws: *Workspace,
            t: anytype,
            x: anytype,
            options: TrsmOptions,
        ) Error!void {
            comptime requireAnyView(@TypeOf(t), "trsm t");
            comptime requireMutableView(@TypeOf(x), "trsm x");
            try validateView(t);
            try validateView(x);
            const m = x.rows;
            const n = x.cols;
            const ad = if (options.side == .left) m else n;
            if (t.rows != ad or t.cols != ad) return error.DimensionMismatch;
            const req = try resolveThreads(ws, options.threads);
            if (m == 0 or n == 0) return;
            if (ops.isZero(options.alpha)) {
                scaleFull(x.data.ptr, x.ld, m, n, ops.zero());
                return;
            }
            try trsmRaw(
                ws,
                options.side,
                options.uplo,
                options.transa,
                options.diag,
                t.data.ptr,
                t.ld,
                x.data.ptr,
                x.ld,
                m,
                n,
                options.alpha,
                req,
            );
        }

        /// X = alpha * op(T) * X in place on the selected side/triangle.
        pub fn trmm(
            ws: *Workspace,
            t: anytype,
            x: anytype,
            options: TrmmOptions,
        ) Error!void {
            comptime requireAnyView(@TypeOf(t), "trmm t");
            comptime requireMutableView(@TypeOf(x), "trmm x");
            try validateView(t);
            try validateView(x);
            const m = x.rows;
            const n = x.cols;
            const ad = if (options.side == .left) m else n;
            if (t.rows != ad or t.cols != ad) return error.DimensionMismatch;
            const req = try resolveThreads(ws, options.threads);
            if (m == 0 or n == 0) return;
            if (ops.isZero(options.alpha)) {
                scaleFull(x.data.ptr, x.ld, m, n, ops.zero());
                return;
            }
            try trmmRaw(
                ws,
                options.side,
                options.uplo,
                options.transa,
                options.diag,
                t.data.ptr,
                t.ld,
                x.data.ptr,
                x.ld,
                m,
                n,
                options.alpha,
                req,
            );
        }
    };
}

/// Upper bound on worker threads used by any kernel call.
pub const max_workers = pool.max_workers;

pub const f64blas = Blas3(f64);
pub const f32blas = Blas3(f32);
pub const c64blas = Blas3(ComplexF64);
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
        // m*n*k > 2^23 (the largest MIN_PANEL) so the split runs on any host.
        const m: usize = 4099;
        const n: usize = 7;
        const k: usize = 300;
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
            const probe = B.GemmCtx{ .c = c4.ptr, .ldc = n, .a = a.ptr, .lda = lda, .a_trans = ta, .a_sym = .none, .b = b.ptr, .ldb = n, .b_trans = .no, .b_sym = .none, .uplo_upper = false, .m = m, .n = n, .k = k, .alpha = xblas.scalar(T, 1, 0), .mode = .full, .ap_base = ws4.a.ptr, .bp_base = ws4.b.ptr };
            try std.testing.expect(B.rowSplit(&ws4, 4, m * n * k, &probe) != null);
            // Row workers keep the serial MR tiling and k order: bitwise equal.
            try std.testing.expectEqualSlices(T, c1, c4);
        }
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

test "blas3 TRMM/TRSM results are bitwise identical across thread counts" {
    const allocator = std.testing.allocator;
    inline for (.{ f64, f32, ComplexF64, ComplexF32 }) |T| {
        const B = Blas3(T);
        var ws = try B.Workspace.init(allocator, std.testing.io, 4);
        defer ws.deinit();
        const shapes = [_][2]usize{ .{ 200, 100 }, .{ 100, 200 }, .{ 600, 8 }, .{ 700, 90 } };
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
            xblas.fill(T, a, 51);
            for (0..ad) |i| for (0..ad) |j| {
                if (i == j) a[i * ad + j] = xblas.scalar(T, 4, 0.5) else {
                    const z = xblas.cval(T, a[i * ad + j]);
                    a[i * ad + j] = xblas.scalar(T, z.re / @as(f64, @floatFromInt(ad)), z.im / @as(f64, @floatFromInt(ad)));
                }
            };
            xblas.fill(T, x1, 52);
            @memcpy(x4, x1);
            const one = xblas.scalar(T, 1, 0);
            if (is_trmm) {
                try B.trmmRaw(&ws, side, uplo, .no, .non_unit, a.ptr, ad, x1.ptr, n, m, n, one, 1);
                try B.trmmRaw(&ws, side, uplo, .no, .non_unit, a.ptr, ad, x4.ptr, n, m, n, one, 4);
            } else {
                try B.trsmRaw(&ws, side, uplo, .no, .non_unit, a.ptr, ad, x1.ptr, n, m, n, one, 1);
                try B.trsmRaw(&ws, side, uplo, .no, .non_unit, a.ptr, ad, x4.ptr, n, m, n, one, 4);
            }
            try std.testing.expectEqualSlices(T, x1, x4);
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

// Pull in the tests of every imported module explicitly.
test {
    _ = pool;
    _ = config;
    _ = scalar_ops;
    _ = complex_mod;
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
    for ([_]f64{ 1e-170, 1e200 }) |d| {
        var l = [_]ComplexF64{.{ .re = d, .im = d }};
        var x = [_]ComplexF64{.{ .re = d, .im = d }};
        try B.trsmRaw(&ws, .left, .lower, .no, .non_unit, &l, 1, &x, 1, 1, 1, .{ .re = 1, .im = 0 }, 1);
        try std.testing.expectApproxEqRel(@as(f64, 1), x[0].re, 1e-14);
        try std.testing.expectApproxEqAbs(@as(f64, 0), x[0].im, 1e-14);
        x = .{.{ .re = d, .im = d }};
        try B.trsmRaw(&ws, .right, .upper, .no, .non_unit, &l, 1, &x, 1, 1, 1, .{ .re = 1, .im = 0 }, 1);
        try std.testing.expectApproxEqRel(@as(f64, 1), x[0].re, 1e-14);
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
        const nrhs: usize = if (T == ComplexF64) 9 else 32;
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
    try xblas.blocked(ComplexF64);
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
