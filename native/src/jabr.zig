//! Dependency-free pure-Zig dense BLAS-3 kernels.
//!
//! `Blas3(Real)` is comptime-generic over the scalar type:
//!   * `f32`/`f64` use packed Goto/BLIS-style blocking with `@Vector`
//!     microkernels.
//!   * Every other scalar uses a comptime-specialized scalar microkernel via
//!     `scalar_ops.ScalarOps(Real)`, including built-in floats (`f16`, `f80`,
//!     `f128`, `c_longdouble`) and custom types implementing the scalar-ops
//!     protocol.
//!
//! All operands are row-major flat buffers with explicit leading dimensions
//! (`ld` in elements).

const std = @import("std");
const builtin = @import("builtin");
const pool = @import("pool.zig");
const ScalarOps = @import("scalar_ops.zig").ScalarOps;

pub const Error = error{
    OutOfMemory,
    DimensionMismatch,
    InvalidThreadCount,
};

/// Whether the target has hardware fused multiply-add. Without it `@mulAdd`
/// lowers to a per-lane software `fma` call (hundreds of times slower), so the
/// kernels use a separate multiply and add instead.
pub const has_fma = switch (builtin.cpu.arch) {
    .x86, .x86_64 => std.Target.x86.featureSetHas(builtin.cpu.features, .fma),
    .aarch64, .aarch64_be, .s390x, .loongarch64 => true,
    .riscv32, .riscv64 => std.Target.riscv.featureSetHas(builtin.cpu.features, .d),
    .powerpc64, .powerpc64le => std.Target.powerpc.featureSetHas(builtin.cpu.features, .vsx),
    else => false,
};

/// `a * b + c`, fused when the hardware supports it.
pub inline fn fma(comptime T: type, a: T, b: T, c: T) T {
    return if (has_fma) @mulAdd(T, a, b, c) else a * b + c;
}

pub fn Blas3(comptime Real: type) type {
    const use_simd = (Real == f32 or Real == f64);
    const ops = ScalarOps(Real);

    return struct {
        const Self = @This();

        pub const scalar: type = Real;
        pub const simd: bool = use_simd;
        const vw: usize = if (use_simd) (if (Real == f64) 4 else 8) else 1;
        const MR: usize = if (use_simd) 6 else 4;
        const NR: usize = if (use_simd) 2 * vw else 4;
        const V = if (use_simd) @Vector(vw, Real) else void;
        const KUNROLL: usize = 4;
        pub const MC: usize = 96;
        pub const KC: usize = 256;
        pub const NC: usize = 512;
        pub const SB: usize = 96;
        pub const NB_TRSM: usize = 64;
        const KCP: usize = ((KC + KUNROLL - 1) / KUNROLL) * KUNROLL;

        comptime {
            // SyrkJob packs up to SB rows into each worker's MC-row A panel.
            if (SB > MC) @compileError("SB must be <= MC");
            // packA/packB write whole MR/NR groups into MC*KCP / KCP*NC buffers.
            if (MC % MR != 0) @compileError("MC must be a multiple of MR");
            if (NC % NR != 0) @compileError("NC must be a multiple of NR");
        }

        const Simd = if (use_simd) struct {
            inline fn vload(p: [*]const Real) V {
                return @as(*align(1) const V, @ptrCast(p)).*;
            }

            inline fn vstore(p: [*]Real, v: V) void {
                @as(*align(1) V, @ptrCast(p)).* = v;
            }

            inline fn storeRow(
                c: [*]Real,
                ldc: usize,
                i: usize,
                rows: usize,
                cols: usize,
                beta: Real,
                row_base: usize,
                col_base: usize,
                lower: bool,
                v0: V,
                v1: V,
            ) void {
                if (i >= rows) return;
                const crow = c + i * ldc;
                if (!lower and cols == NR) {
                    if (beta == 0) {
                        vstore(crow, v0);
                        vstore(crow + vw, v1);
                    } else if (beta == 1) {
                        vstore(crow, vload(crow) + v0);
                        vstore(crow + vw, vload(crow + vw) + v1);
                    } else {
                        const bv: V = @splat(beta);
                        vstore(crow, fma(V, bv, vload(crow), v0));
                        vstore(crow + vw, fma(V, bv, vload(crow + vw), v1));
                    }
                } else {
                    inline for (0..2) |q| {
                        const v = if (q == 0) v0 else v1;
                        inline for (0..vw) |lane| {
                            const col_local = q * vw + lane;
                            if (col_local < cols and
                                (!lower or row_base + i >= col_base + col_local))
                            {
                                const acc = v[lane];
                                const old = crow[col_local];
                                crow[col_local] = if (beta == 0)
                                    acc
                                else if (beta == 1)
                                    old + acc
                                else
                                    fma(Real, beta, old, acc);
                            }
                        }
                    }
                }
            }

            fn kernel(
                ap: [*]const Real,
                bp: [*]const Real,
                c: [*]Real,
                ldc: usize,
                kcp: usize,
                beta: Real,
                rows: usize,
                cols: usize,
                row_base: usize,
                col_base: usize,
                lower: bool,
            ) void {
                // kcp is always padded to a multiple of KUNROLL by packA/packB,
                // so the unrolled loop covers every k (no remainder loop).
                std.debug.assert(kcp % KUNROLL == 0);
                const z: V = @splat(0);
                var c00 = z;
                var c01 = z;
                var c10 = z;
                var c11 = z;
                var c20 = z;
                var c21 = z;
                var c30 = z;
                var c31 = z;
                var c40 = z;
                var c41 = z;
                var c50 = z;
                var c51 = z;
                var k: usize = 0;
                while (k + KUNROLL <= kcp) : (k += KUNROLL) {
                    inline for (0..KUNROLL) |u| {
                        const kk = k + u;
                        const b0 = vload(bp + kk * NR);
                        const b1 = vload(bp + kk * NR + vw);
                        const a0: V = @splat(ap[0 * kcp + kk]);
                        const a1: V = @splat(ap[1 * kcp + kk]);
                        const a2: V = @splat(ap[2 * kcp + kk]);
                        const a3: V = @splat(ap[3 * kcp + kk]);
                        const a4: V = @splat(ap[4 * kcp + kk]);
                        const a5: V = @splat(ap[5 * kcp + kk]);
                        c00 = fma(V, a0, b0, c00);
                        c01 = fma(V, a0, b1, c01);
                        c10 = fma(V, a1, b0, c10);
                        c11 = fma(V, a1, b1, c11);
                        c20 = fma(V, a2, b0, c20);
                        c21 = fma(V, a2, b1, c21);
                        c30 = fma(V, a3, b0, c30);
                        c31 = fma(V, a3, b1, c31);
                        c40 = fma(V, a4, b0, c40);
                        c41 = fma(V, a4, b1, c41);
                        c50 = fma(V, a5, b0, c50);
                        c51 = fma(V, a5, b1, c51);
                    }
                }
                storeRow(c, ldc, 0, rows, cols, beta, row_base, col_base, lower, c00, c01);
                storeRow(c, ldc, 1, rows, cols, beta, row_base, col_base, lower, c10, c11);
                storeRow(c, ldc, 2, rows, cols, beta, row_base, col_base, lower, c20, c21);
                storeRow(c, ldc, 3, rows, cols, beta, row_base, col_base, lower, c30, c31);
                storeRow(c, ldc, 4, rows, cols, beta, row_base, col_base, lower, c40, c41);
                storeRow(c, ldc, 5, rows, cols, beta, row_base, col_base, lower, c50, c51);
            }
        } else struct {};

        pub const Workspace = struct {
            allocator: std.mem.Allocator,
            a: []Real,
            b: []Real,
            max_threads: usize,
            /// Heap-allocated so its address is stable for the worker threads.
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
                // At most `max_workers` workers ever run (see resolveThreads),
                // so only that many packed-A panels are needed.
                const panels = @min(mt, pool.max_workers);
                const a = try allocator.alloc(Real, panels * MC * KCP);
                errdefer allocator.free(a);
                const b = try allocator.alloc(Real, KCP * NC);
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
            var i: usize = 0;
            while (i < m) : (i += 1) {
                const row = c + i * ldc;
                var j: usize = 0;
                if (ops.isZero(beta)) {
                    while (j < n) : (j += 1) row[j] = ops.zero();
                } else {
                    while (j < n) : (j += 1) row[j] = ops.mul(beta, row[j]);
                }
            }
        }

        fn scaleLower(c: [*]Real, ldc: usize, n: usize, beta: Real) void {
            if (ops.isOne(beta)) return;
            var i: usize = 0;
            while (i < n) : (i += 1) {
                const row = c + i * ldc;
                var j: usize = 0;
                if (ops.isZero(beta)) {
                    while (j <= i) : (j += 1) row[j] = ops.zero();
                } else {
                    while (j <= i) : (j += 1) row[j] = ops.mul(beta, row[j]);
                }
            }
        }

        // ------------------------------------------------------------------
        // Packing
        // ------------------------------------------------------------------

        fn packA(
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
            while (ir < mc) : (ir += MR) {
                const rows = @min(MR, mc - ir);
                const base = (ir / MR) * MR * kcp;
                for (0..MR) |i| {
                    const dst = ap + base + i * kcp;
                    if (i < rows) {
                        const src = a + (ic + ir + i) * lda + pc;
                        if (ops.isOne(alpha)) {
                            var kk: usize = 0;
                            while (kk < kc) : (kk += 1) dst[kk] = src[kk];
                        } else {
                            var kk: usize = 0;
                            while (kk < kc) : (kk += 1) dst[kk] = ops.mul(alpha, src[kk]);
                        }
                        var kk: usize = kc;
                        while (kk < kcp) : (kk += 1) dst[kk] = ops.zero();
                    } else {
                        var kk: usize = 0;
                        while (kk < kcp) : (kk += 1) dst[kk] = ops.zero();
                    }
                }
            }
        }

        fn packB(
            b: [*]const Real,
            ldb: usize,
            pc: usize,
            jc: usize,
            nc: usize,
            kc: usize,
            kcp: usize,
            transpose_b: bool,
            bp: [*]Real,
        ) void {
            var jr: usize = 0;
            while (jr < nc) : (jr += NR) {
                const base = (jr / NR) * kcp * NR;
                var kk: usize = 0;
                while (kk < kc) : (kk += 1) {
                    const dst = bp + base + kk * NR;
                    for (0..NR) |c| {
                        const j = jr + c;
                        const v: Real = if (j < nc)
                            (if (transpose_b)
                                b[(jc + j) * ldb + pc + kk]
                            else
                                b[(pc + kk) * ldb + jc + j])
                        else
                            ops.zero();
                        dst[c] = v;
                    }
                }
                while (kk < kcp) : (kk += 1) {
                    const dst = bp + base + kk * NR;
                    for (0..NR) |c| dst[c] = ops.zero();
                }
            }
        }

        // ------------------------------------------------------------------
        // Microkernels
        // ------------------------------------------------------------------

        fn ukernel(
            ap: [*]const Real,
            bp: [*]const Real,
            c: [*]Real,
            ldc: usize,
            kcp: usize,
            beta: Real,
            rows: usize,
            cols: usize,
            row_base: usize,
            col_base: usize,
            lower: bool,
        ) void {
            if (comptime use_simd) {
                Simd.kernel(ap, bp, c, ldc, kcp, beta, rows, cols, row_base, col_base, lower);
                return;
            }
            ukernelScalar(ap, bp, c, ldc, kcp, beta, rows, cols, row_base, col_base, lower);
        }

        fn ukernelScalar(
            ap: [*]const Real,
            bp: [*]const Real,
            c: [*]Real,
            ldc: usize,
            kcp: usize,
            beta: Real,
            rows: usize,
            cols: usize,
            row_base: usize,
            col_base: usize,
            lower: bool,
        ) void {
            var acc: [MR][NR]Real = undefined;
            inline for (0..MR) |i| {
                inline for (0..NR) |j| acc[i][j] = ops.zero();
            }
            var k: usize = 0;
            while (k < kcp) : (k += 1) {
                var av: [MR]Real = undefined;
                var bv: [NR]Real = undefined;
                inline for (0..MR) |i| av[i] = ap[i * kcp + k];
                inline for (0..NR) |j| bv[j] = bp[k * NR + j];
                inline for (0..MR) |i| {
                    inline for (0..NR) |j| {
                        acc[i][j] = ops.mulAdd(av[i], bv[j], acc[i][j]);
                    }
                }
            }
            inline for (0..MR) |i| {
                if (i < rows) {
                    const crow = c + i * ldc;
                    inline for (0..NR) |j| {
                        if (j < cols and (!lower or row_base + i >= col_base + j)) {
                            const old = crow[j];
                            crow[j] = if (ops.isZero(beta))
                                acc[i][j]
                            else if (ops.isOne(beta))
                                ops.add(old, acc[i][j])
                            else
                                ops.mulAdd(beta, old, acc[i][j]);
                        }
                    }
                }
            }
        }

        // ------------------------------------------------------------------
        // Parallel work contexts
        // ------------------------------------------------------------------

        const GemmJob = struct {
            ws: *Workspace,
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            m: usize,
            alpha: Real,
            beta: Real,
            jc: usize,
            nc: usize,
            pc: usize,
            kc: usize,
            kcp: usize,

            fn runOne(self: *const GemmJob, worker: usize, nworkers: usize) void {
                const bp = self.ws.b.ptr;
                const ap = self.ws.a.ptr + worker * MC * KCP;
                const nic = (self.m + MC - 1) / MC;
                var block = worker;
                while (block < nic) : (block += nworkers) {
                    const ic = block * MC;
                    const mc = @min(MC, self.m - ic);
                    packA(self.a, self.lda, ic, mc, self.pc, self.kc, self.alpha, ap, self.kcp);
                    var ir: usize = 0;
                    while (ir < mc) : (ir += MR) {
                        const rows = @min(MR, mc - ir);
                        var jr: usize = 0;
                        while (jr < self.nc) : (jr += NR) {
                            const cols = @min(NR, self.nc - jr);
                            const absrow = ic + ir;
                            const abscol = self.jc + jr;
                            const apptr = ap + (ir / MR) * MR * self.kcp;
                            const bpptr = bp + (jr / NR) * NR * self.kcp;
                            const beff: Real = if (self.pc == 0) self.beta else ops.one();
                            ukernel(
                                apptr,
                                bpptr,
                                self.c + absrow * self.ldc + abscol,
                                self.ldc,
                                self.kcp,
                                beff,
                                rows,
                                cols,
                                absrow,
                                abscol,
                                false,
                            );
                        }
                    }
                }
            }

            fn runFn(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
                const self: *const GemmJob = @ptrCast(@alignCast(ctx));
                self.runOne(worker, nworkers);
            }
        };

        fn gemmPtr(
            ws: *Workspace,
            transpose_b: bool,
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
            const nt = try resolveThreads(ws, threads);
            if (m == 0 or n == 0) return;
            if (k == 0 or ops.isZero(alpha)) {
                scaleFull(c, ldc, m, n, beta);
                return;
            }
            const bp = ws.b.ptr;
            var jc: usize = 0;
            while (jc < n) : (jc += NC) {
                const nc = @min(NC, n - jc);
                var pc: usize = 0;
                while (pc < k) : (pc += KC) {
                    const kc = @min(KC, k - pc);
                    const kcp = ((kc + KUNROLL - 1) / KUNROLL) * KUNROLL;
                    packB(b, ldb, pc, jc, nc, kc, kcp, transpose_b, bp);
                    const job = GemmJob{
                        .ws = ws,
                        .c = c,
                        .ldc = ldc,
                        .a = a,
                        .lda = lda,
                        .m = m,
                        .alpha = alpha,
                        .beta = beta,
                        .jc = jc,
                        .nc = nc,
                        .pc = pc,
                        .kc = kc,
                        .kcp = kcp,
                    };
                    // Workers split MC-row blocks; never ask for more than there are.
                    const ntm = @min(nt, (m + MC - 1) / MC);
                    if (ntm <= 1) {
                        job.runOne(0, 1);
                    } else {
                        ws.pool.run(.{ .ctx = @ptrCast(&job), .runFn = GemmJob.runFn }, ntm);
                    }
                }
            }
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
            if (ldc < @max(n, 1) or lda < @max(k, 1) or ldb < @max(n, 1)) return error.DimensionMismatch;
            return gemmPtr(ws, false, c, ldc, a, lda, b, ldb, m, n, k, alpha, beta, threads);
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
            if (ldc < @max(n, 1) or lda < @max(k, 1) or ldb < @max(k, 1)) return error.DimensionMismatch;
            return gemmPtr(ws, true, c, ldc, a, lda, b, ldb, m, n, k, alpha, beta, threads);
        }

        // ------------------------------------------------------------------
        // SYRK lower
        // ------------------------------------------------------------------

        const SyrkJob = struct {
            ws: *Workspace,
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            n: usize,
            alpha: Real,
            beta: Real,
            jc: usize,
            jmax: usize,
            pc: usize,
            kc: usize,
            kcp: usize,

            fn runOne(self: *const SyrkJob, worker: usize, nworkers: usize) void {
                const bp = self.ws.b.ptr;
                const ap = self.ws.a.ptr + worker * MC * KCP;
                const nic = (self.n - self.jc + SB - 1) / SB;
                var block = worker;
                while (block < nic) : (block += nworkers) {
                    const ic = self.jc + block * SB;
                    const mc = @min(SB, self.n - ic);
                    packA(self.a, self.lda, ic, mc, self.pc, self.kc, self.alpha, ap, self.kcp);
                    var ir: usize = 0;
                    while (ir < mc) : (ir += MR) {
                        const rows = @min(MR, mc - ir);
                        var jr: usize = 0;
                        while (jr < self.jmax) : (jr += NR) {
                            const cols = @min(NR, self.jmax - jr);
                            const absrow = ic + ir;
                            const abscol = self.jc + jr;
                            const apptr = ap + (ir / MR) * MR * self.kcp;
                            const bpptr = bp + (jr / NR) * NR * self.kcp;
                            const beff: Real = if (self.pc == 0) self.beta else ops.one();
                            ukernel(
                                apptr,
                                bpptr,
                                self.c + absrow * self.ldc + abscol,
                                self.ldc,
                                self.kcp,
                                beff,
                                rows,
                                cols,
                                absrow,
                                abscol,
                                ic == self.jc,
                            );
                        }
                    }
                }
            }

            fn runFn(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
                const self: *const SyrkJob = @ptrCast(@alignCast(ctx));
                self.runOne(worker, nworkers);
            }
        };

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
            if (ldc < @max(n, 1) or lda < @max(k, 1)) return error.DimensionMismatch;
            const nt = try resolveThreads(ws, threads);
            if (n == 0) return;
            if (k == 0 or ops.isZero(alpha)) {
                scaleLower(c, ldc, n, beta);
                return;
            }
            const bp = ws.b.ptr;
            var jc: usize = 0;
            while (jc < n) : (jc += SB) {
                const jmax = @min(SB, n - jc);
                var pc: usize = 0;
                while (pc < k) : (pc += KC) {
                    const kc = @min(KC, k - pc);
                    const kcp = ((kc + KUNROLL - 1) / KUNROLL) * KUNROLL;
                    packB(a, lda, pc, jc, jmax, kc, kcp, true, bp);
                    const job = SyrkJob{
                        .ws = ws,
                        .c = c,
                        .ldc = ldc,
                        .a = a,
                        .lda = lda,
                        .n = n,
                        .alpha = alpha,
                        .beta = beta,
                        .jc = jc,
                        .jmax = jmax,
                        .pc = pc,
                        .kc = kc,
                        .kcp = kcp,
                    };
                    // Workers split the SB-row blocks at or below jc.
                    const ntj = @min(nt, (n - jc + SB - 1) / SB);
                    if (ntj <= 1) {
                        job.runOne(0, 1);
                    } else {
                        ws.pool.run(.{ .ctx = @ptrCast(&job), .runFn = SyrkJob.runFn }, ntj);
                    }
                }
            }
        }

        // ------------------------------------------------------------------
        // TRSM (left, lower/upper, non-unit diagonal)
        // ------------------------------------------------------------------

        fn trsmLowerBlock(
            l: [*]const Real,
            ldl: usize,
            x: [*]Real,
            ldx: usize,
            r0: usize,
            jb: usize,
            nrhs: usize,
        ) void {
            var i: usize = 0;
            while (i < jb) : (i += 1) {
                const r = r0 + i;
                const xrow = x + r * ldx;
                var j: usize = 0;
                while (j < i) : (j += 1) {
                    const coeff = l[r * ldl + r0 + j];
                    const yrow = x + (r0 + j) * ldx;
                    var col: usize = 0;
                    while (col < nrhs) : (col += 1) {
                        xrow[col] = ops.sub(xrow[col], ops.mul(coeff, yrow[col]));
                    }
                }
                // Divide (not multiply by 1/d): 1/d overflows for subnormal d.
                const d = l[r * ldl + r];
                var col: usize = 0;
                while (col < nrhs) : (col += 1) xrow[col] = ops.div(xrow[col], d);
            }
        }

        fn trsmUpperBlock(
            u: [*]const Real,
            ldu: usize,
            x: [*]Real,
            ldx: usize,
            r0: usize,
            jb: usize,
            nrhs: usize,
        ) void {
            var ii: usize = jb;
            while (ii > 0) {
                ii -= 1;
                const r = r0 + ii;
                const xrow = x + r * ldx;
                var j: usize = ii + 1;
                while (j < jb) : (j += 1) {
                    const coeff = u[r * ldu + r0 + j];
                    const yrow = x + (r0 + j) * ldx;
                    var col: usize = 0;
                    while (col < nrhs) : (col += 1) {
                        xrow[col] = ops.sub(xrow[col], ops.mul(coeff, yrow[col]));
                    }
                }
                const d = u[r * ldu + r];
                var col: usize = 0;
                while (col < nrhs) : (col += 1) xrow[col] = ops.div(xrow[col], d);
            }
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
            if (ldl < @max(n, 1) or ldx < @max(nrhs, 1)) return error.DimensionMismatch;
            _ = try resolveThreads(ws, threads);
            if (n == 0 or nrhs == 0) return;
            if (ops.isZero(alpha)) {
                var i: usize = 0;
                while (i < n) : (i += 1) {
                    var col: usize = 0;
                    while (col < nrhs) : (col += 1) x[i * ldx + col] = ops.zero();
                }
                return;
            }
            if (!ops.isOne(alpha)) {
                var i: usize = 0;
                while (i < n) : (i += 1) {
                    var col: usize = 0;
                    while (col < nrhs) : (col += 1) {
                        x[i * ldx + col] = ops.mul(alpha, x[i * ldx + col]);
                    }
                }
            }
            var j0: usize = 0;
            while (j0 < n) : (j0 += NB_TRSM) {
                const jb = @min(NB_TRSM, n - j0);
                trsmLowerBlock(l, ldl, x, ldx, j0, jb, nrhs);
                const k0 = j0 + jb;
                if (k0 < n) {
                    try gemmNn(
                        ws,
                        x + k0 * ldx,
                        ldx,
                        l + k0 * ldl + j0,
                        ldl,
                        x + j0 * ldx,
                        ldx,
                        n - k0,
                        nrhs,
                        jb,
                        ops.neg(ops.one()),
                        ops.one(),
                        threads,
                    );
                }
            }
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
            if (ldu < @max(n, 1) or ldx < @max(nrhs, 1)) return error.DimensionMismatch;
            _ = try resolveThreads(ws, threads);
            if (n == 0 or nrhs == 0) return;
            if (ops.isZero(alpha)) {
                var i: usize = 0;
                while (i < n) : (i += 1) {
                    var col: usize = 0;
                    while (col < nrhs) : (col += 1) x[i * ldx + col] = ops.zero();
                }
                return;
            }
            if (!ops.isOne(alpha)) {
                var i: usize = 0;
                while (i < n) : (i += 1) {
                    var col: usize = 0;
                    while (col < nrhs) : (col += 1) {
                        x[i * ldx + col] = ops.mul(alpha, x[i * ldx + col]);
                    }
                }
            }
            var j2: usize = n;
            while (j2 > 0) {
                const j0 = if (j2 > NB_TRSM) j2 - NB_TRSM else 0;
                const jb = j2 - j0;
                trsmUpperBlock(u, ldu, x, ldx, j0, jb, nrhs);
                if (j0 > 0) {
                    try gemmNn(
                        ws,
                        x,
                        ldx,
                        u + j0,
                        ldu,
                        x + j0 * ldx,
                        ldx,
                        j0,
                        nrhs,
                        jb,
                        ops.neg(ops.one()),
                        ops.one(),
                        threads,
                    );
                }
                j2 = j0;
            }
        }
    };
}

/// Upper bound on worker threads used by any kernel call (requests above this
/// are accepted, up to `Workspace.max_threads`, but run on this many workers).
pub const max_workers = pool.max_workers;

pub const f64blas = Blas3(f64);
pub const f32blas = Blas3(f32);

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

test {
    _ = pool;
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
// empty dims, microkernel edge tiles and multiple MC/NC/KC/SB/NB_TRSM blocks,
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
            f32 => 1e-5,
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
        const SB = B.SB;
        const NB = B.NB_TRSM;
        const small_gemm = [_][3]usize{ .{ 0, 3, 2 }, .{ 3, 0, 2 }, .{ 3, 4, 0 }, .{ 1, 1, 1 }, .{ 5, 3, 2 }, .{ 7, 17, 9 }, .{ 13, 11, 6 } };
        const big_gemm = [_][3]usize{ .{ MC + 7, NC + 9, KC + 5 }, .{ 4 * MC + 13, 37, 19 } };
        const small_syrk = [_][2]usize{ .{ 0, 3 }, .{ 3, 0 }, .{ 1, 1 }, .{ 5, 3 }, .{ 7, 9 }, .{ 13, 4 } };
        const big_syrk = [_][2]usize{ .{ SB + 5, 13 }, .{ 2 * SB + 3, KC + 3 } };
        const small_trsm = [_][2]usize{ .{ 0, 3 }, .{ 3, 0 }, .{ 1, 1 }, .{ 5, 3 }, .{ 9, 2 } };
        const big_trsm = [_][2]usize{ .{ NB + 5, NC + 5 }, .{ 3 * NB + 7, 9 } };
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
