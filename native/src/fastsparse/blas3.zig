//! src/blas3.zig — pure-Zig BLAS-3 core (Goto/BLIS structure), comptime `Real`.
//!
//! Root-cause fix for the large-factor losses of the Zig port: the previous
//! dense paths (`dense_core.zig`, `chol_blocked.zig`) run unpacked, 4-wide
//! panel loops, while the Julia reference calls the host BLAS-3. This
//! module implements the packed, cache-blocked BLAS-3 core in pure Zig:
//!
//! * **Goto/BLIS five-loop GEMM structure** — `KC`/`MC`/`NC` cache blocking,
//!   packed A (`MC×KC`) and B (`KC×NC`) aligned row-major panels, reusable
//!   workspace (no inner-loop allocation), `alpha` folded into the A pack,
//!   `beta` scaling before accumulation. The blocking is derived at comptime
//!   from the host (`cpuconfig.zig`: architecture + probed cache sizes,
//!   f64 `MC/KC/NC = 288/1024/2304`, f32 `384/2048/2304` on the development
//!   host; `-Dblas_mc/-Dblas_nc/-Dblas_kc` override it).
//! * **Microkernels** — comptime-shaped `mr×nr` register tiles with
//!   `nrv = nr/vw` vector accumulators (`vw` = 4 f64 / 8 f32), `mr·nrv ≤ 14`
//!   so the operands fit AVX2's 16 ymm registers. The selected shapes are
//!   f64 `4×12` and f32 `6×16`: per k, `mr` broadcasts + `nrv` vector loads
//!   + `mr·nrv` `@mulAdd` (0.58 load µops per FMA for f64, vs 1.13 for the
//!   earlier `8×4`, which was load-port bound). The tile is selected by
//!   `cpuconfig.pickBlocks` from the register budget (calibrated to the
//!   measured `4×12`/`6×16` winners; see `cpuconfig.zig`). k-unrolled by 4,
//!   scalar tails and a runtime-size fallback for edge tiles.
//! * **Kernels** — `gemmNn`, `gemmTn` (rank-k), `syrkLower`, blocked
//!   `trsmLower`/`trsmUpper`, `potrfBlocked`. Short-k per-panel updates were
//!   the cost driver for the triangular routines, so above
//!   `TRSM_REC_MIN`/`POTRF_REC_MIN` (1536) the solves factor recursively:
//!   one deep-k packed `gemm` (`k ≈ n/2`) per split for trsm, and for Cholesky
//!   a right-solve + one deep-k `syrk` trailing block per split. Below the
//!   threshold the flat blocked loops run with `NB_CHOL = 64` and an
//!   adaptive trsm panel width (64; 128 for f32 `n > 1536`).
//!   `solvePanelRow` keeps 1/L[j,j] from the panel and uses two vector
//!   accumulators for the inner dot (measured +4–12 % on potrf).
//! * **Threading** — every macro-kernel takes `threads` and partitions the
//!   output only (disjoint C tiles / RHS column blocks); the microkernel
//!   stays serial. Each output element is produced by one worker with the
//!   same k-ascending arithmetic as the serial path, so results are
//!   **bitwise identical for any thread count**. Small shapes are gated
//!   serial by `min_panel`.
//!
//! Every matrix is **row-major with an explicit leading dimension in
//! elements** (`ld >= columns`); only the lower triangle of symmetric outputs
//! is read or written by `syrkLower`/`potrfBlocked`.
//!
//! ## References (clean-room)
//!
//! Written from academic sources and permissively licensed references only:
//!
//! * K. Goto and R. A. van de Geijn, *Anatomy of High-Performance Matrix
//!   Multiplication*, ACM TOMS 34(3), 2008 — five-loop blocked structure,
//!   packed panels, microkernel shape/parameterization.
//! * F. G. Van Zee and R. A. van de Geijn, *BLIS: A Framework for Rapidly
//!   Instantiating BLAS Functionality*, ACM TOMS 41(3), 2015 — macro/micro
//!   kernel separation, edge handling, general kernel naming.
//! * OpenBLAS, BSD-3-Clause (<https://github.com/OpenMathLib/OpenBLAS>) —
//!   used as a **permissively licensed reference**: its reported
//!   Haswell/Zen kernel shapes and `KC/MC/NC` parameter ranges informed the
//!   choices here. No OpenBLAS code was copied, translated, or restructured;
//!   the implementation is from the published algorithm descriptions above
//!   and the numeric structure of this repository's own `dense_core.zig`.
//!   OpenBLAS is also used strictly as a black-box oracle by
//!   `tests/check_blas3.jl` / `bench_blas3.jl`.
//! * Octavian.jl (MIT) — permissively licensed reference for the
//!   microkernel register-tile shape (`LoopVectorization.matmul_params`:
//!   2×6 vector units → 8×6 elements for f64) and the `Mc·Kc ≤ L2`,
//!   `Kc·Nc ≤ L3` block-size cost model (`block_sizes.jl`), both confirming
//!   the packed-Goto parameterization and motivating the `4×12`/`6×16`
//!   sweep. No Octavian code was copied or translated; it is also used as an
//!   extra black-box correctness/throughput oracle (see `BLAS3.md`).
//! * LoopVectorization.jl / VectorizationBase.jl / CPUSummary.jl /
//!   Polyester.jl (all MIT) — machine parameters (`pick_vector_width`,
//!   avx2 register size, cache sizes) used to bracket the tile/blocking
//!   experiments. No code copied.
//!
//! No copyleft implementation was read in the course of writing this file.

const std = @import("std");
const thread_pool = @import("thread_pool.zig");
const spin_pool = @import("spin_pool.zig");
const cpuconfig = @import("cpuconfig.zig");

pub const Error = error{
    OutOfMemory,
    DimensionMismatch,
    NotPositiveDefinite,
    InvalidArgument,
};

/// Round `x` up to a multiple of `a` (`a > 0`).
inline fn alignUp(x: usize, a: usize) usize {
    return ((x + a - 1) / a) * a;
}

/// Storage length required by a `rows×cols` row-major matrix with leading
/// dimension `ld`, with overflow reported as `DimensionMismatch`.
fn storageLen(rows: usize, ld: usize, cols: usize) Error!usize {
    if (rows == 0 or cols == 0) return 0;
    const r = std.math.mul(usize, rows - 1, ld) catch return error.DimensionMismatch;
    return std.math.add(usize, r, cols) catch return error.DimensionMismatch;
}

/// Validate a row-major operand: `ld >= cols` and the slice covers
/// `rows×cols` with that stride.
fn checkOperand(len: usize, rows: usize, ld: usize, cols: usize) Error!void {
    if (ld < cols) return error.DimensionMismatch;
    const need = try storageLen(rows, ld, cols);
    if (len < need) return error.DimensionMismatch;
}

/// Comptime-parameterized BLAS-3 core: instantiate with `f64` or `f32`.
pub fn Blas3(comptime Real: type) type {
    comptime {
        if (Real != f64 and Real != f32)
            @compileError("blas3.Blas3 supports Real in {f64, f32}, got " ++ @typeName(Real));
    }
    return struct {
        const Self = @This();

        pub const Scalar = Real;
        pub const is_f32 = (Real == f32);

        /// CPU architecture and cache geometry of this compilation
        /// (`cpuconfig.zig`), and the BLAS-3 blocking derived from them by
        /// the comptime model. `-Dblas_mc/-Dblas_nc/-Dblas_kc` override the
        /// model values (0 = auto); the model and its calibration are
        /// documented in `cpuconfig.zig` / `BLAS3.md`.
        const arch = cpuconfig.arch;
        const caches = cpuconfig.caches();
        const cfg = cpuconfig.pickConfigured(Real, arch, caches);

        /// Microkernel rows.
        pub const mr: usize = cfg.mr;
        /// Microkernel columns (multiple of the vector width).
        pub const nr: usize = cfg.nr;
        /// Vector lanes (one hardware SIMD register of Real).
        const vw: usize = cfg.lanes;
        const V = @Vector(vw, Real);
        /// Vector columns per microtile row.
        const nrv: usize = nr / vw;
        comptime {
            if (nr % vw != 0) @compileError("nr must be a multiple of the vector width");
            if (mr * nrv + nrv + 1 > arch.registerCount())
                @compileError("microkernel does not fit the register file");
        }
        /// k-unroll of the microkernel loops; packed k-blocks are padded to it.
        const KUNROLL: usize = cfg.kunroll;

        /// k-block depth.
        pub const KC: usize = cfg.kc;
        /// A-panel row block.
        pub const MC: usize = cfg.mc;
        /// B-panel column block.
        pub const NC: usize = cfg.nc;
        /// Padded upper bound for `KC` (k-blocks are padded to `KUNROLL`).
        const KCP: usize = alignUp(KC, KUNROLL);

        /// Cholesky panel width (`potrfBlocked`).
        const NB_CHOL: usize = cfg.nb_chol;
        /// Triangular-solve panel width (`trsm*`), kept a multiple of the
        /// microkernel dimensions so the panel GEMM updates stay on the
        /// packed fast path.
        const NB_TRSM: usize = cfg.nb_trsm;
        /// Leaf width of the recursive trsm kernels: blocks at or below it
        /// use the unblocked panel solve.
        const TRSM_LEAF: usize = cfg.trsm_leaf;
        /// Above this size `potrfBlocked` uses one recursive split
        /// (flat-factor the top half, right-solve the panel, one deep-k
        /// `syrk` for the trailing block, flat-factor the bottom half).
        const POTRF_REC_MIN: usize = cfg.potrf_rec_min;
        /// Above this size the triangular solve uses the recursive split
        /// (one deep-k `gemm` at the root, `k ≈ n/2`); at or below it the
        /// flat blocked solve with the adaptive panel width was already
        /// at/near OpenBLAS speed and the extra solve levels cost more than
        /// the deeper GEMM gains.
        const TRSM_REC_MIN: usize = cfg.trsm_rec_min;

        /// Default threading gate: work below this many `m·n·k` units runs
        /// serial.
        pub const min_panel_default: usize = cfg.min_panel;

        inline fn vload(p: [*]const Real) V {
            return @as(*align(1) const V, @ptrCast(p)).*;
        }

        inline fn vstore(p: [*]Real, v: V) void {
            @as(*align(1) V, @ptrCast(p)).* = v;
        }

        // ------------------------------------------------------------------
        // Microkernels
        // ------------------------------------------------------------------

        /// Accumulate `kc` k-steps of one `mr×nr` tile into `mr·nrv` vector
        /// accumulators. Per k: `mr` broadcasts (A micro-panel column) +
        /// `nrv` vector loads (B micro-panel row) + `mr·nrv` `@mulAdd`. `kc`
        /// must be padded to `KUNROLL` so the k-loop never needs a tail
        /// (zero padding adds zero).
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
                            acc[i][q] = @mulAdd(V, av, bv[q], acc[i][q]);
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
                        acc[i][q] = @mulAdd(V, av, bv[q], acc[i][q]);
                    }
                }
            }
            return acc;
        }

        /// Full `mr×nr` tile, unmasked store.
        inline fn kernelFull(kc: usize, ap: [*]const Real, bp: [*]const Real, c: [*]Real, ldc: usize) void {
            const acc = accumulate(kc, ap, bp);
            inline for (0..mr) |i| {
                const dst = c + i * ldc;
                inline for (0..nrv) |q| {
                    vstore(dst + q * vw, vload(dst + q * vw) + acc[i][q]);
                }
            }
        }

        const StoreMode = enum { full, lower, upper };

        /// Full `mr×nr` tile, store only entries with `gi0+i >= gj0+j`
        /// (syrk diagonal blocks).
        inline fn kernelLower(
            kc: usize,
            ap: [*]const Real,
            bp: [*]const Real,
            c: [*]Real,
            ldc: usize,
            gi0: usize,
            gj0: usize,
        ) void {
            const acc = accumulate(kc, ap, bp);
            inline for (0..mr) |i| {
                const g = gi0 + i;
                const dst = c + i * ldc;
                if (g >= gj0 + nr - 1) {
                    inline for (0..nrv) |q| {
                        vstore(dst + q * vw, vload(dst + q * vw) + acc[i][q]);
                    }
                } else {
                    inline for (0..nrv) |q| {
                        inline for (0..vw) |j| {
                            if (g >= gj0 + q * vw + j) dst[q * vw + j] += acc[i][q][j];
                        }
                    }
                }
            }
        }

        /// Full `mr×nr` tile, store only entries with `gi0+i <= gj0+j`
        /// (row-major upper-triangle symmetric blocks).
        inline fn kernelUpper(
            kc: usize,
            ap: [*]const Real,
            bp: [*]const Real,
            c: [*]Real,
            ldc: usize,
            gi0: usize,
            gj0: usize,
        ) void {
            const acc = accumulate(kc, ap, bp);
            inline for (0..mr) |i| {
                const g = gi0 + i;
                const dst = c + i * ldc;
                if (g <= gj0) {
                    inline for (0..nrv) |q| {
                        vstore(dst + q * vw, vload(dst + q * vw) + acc[i][q]);
                    }
                } else {
                    inline for (0..nrv) |q| {
                        inline for (0..vw) |j| {
                            if (g <= gj0 + q * vw + j) dst[q * vw + j] += acc[i][q][j];
                        }
                    }
                }
            }
        }

        /// `mr` rows with `nr_eff <= nr` valid columns.
        inline fn kernelRowsM(
            kc: usize,
            ap: [*]const Real,
            bp: [*]const Real,
            c: [*]Real,
            ldc: usize,
            nr_eff: usize,
            mode: StoreMode,
            gi0: usize,
            gj0: usize,
        ) void {
            const acc = accumulate(kc, ap, bp);
            const full_q = nr_eff / vw;
            inline for (0..mr) |i| {
                const g = gi0 + i;
                const dst = c + i * ldc;
                inline for (0..nrv) |q| {
                    if (q < full_q) {
                        const all = mode == .full or switch (mode) {
                            .full => true,
                            .lower => g >= gj0 + q * vw + vw - 1,
                            .upper => g <= gj0 + q * vw,
                        };
                        if (all) {
                            vstore(dst + q * vw, vload(dst + q * vw) + acc[i][q]);
                        } else {
                            inline for (0..vw) |j| {
                                const keep = switch (mode) {
                                    .full => true,
                                    .lower => g >= gj0 + q * vw + j,
                                    .upper => g <= gj0 + q * vw + j,
                                };
                                if (keep) dst[q * vw + j] += acc[i][q][j];
                            }
                        }
                    } else {
                        inline for (0..vw) |j| {
                            const jj = q * vw + j;
                            const keep = switch (mode) {
                                .full => true,
                                .lower => g >= gj0 + jj,
                                .upper => g <= gj0 + jj,
                            };
                            if (jj < nr_eff and keep) {
                                dst[jj] += acc[i][q][j];
                            }
                        }
                    }
                }
            }
        }

        /// Generic edge tile: runtime `mr_eff`, `nr_eff`. Used for the
        /// boundary micro-tiles only (correctness-first).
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
                        acc[i][q] = @mulAdd(V, av, bv[q], acc[i][q]);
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
                        if (jj < nr_eff and keep) {
                            dst[jj] += acc[i][q][j];
                        }
                    }
                }
            }
        }

        /// Public single-tile microkernel for `--kernel-only` throughput runs
        /// (packed A micro-panel and packed B micro-panel, `kc` padded).
        pub inline fn microTile(kc: usize, ap: [*]const Real, bp: [*]const Real, c: [*]Real, ldc: usize) void {
            kernelFull(kc, ap, bp, c, ldc);
        }

        /// Scalar single-tile microkernel (the `--scalar --kernel-only`
        /// baseline; same k-ascending FMA order as the vector kernel).
        pub fn microTileScalar(kc: usize, ap: [*]const Real, bp: [*]const Real, c: [*]Real, ldc: usize) void {
            var i: usize = 0;
            while (i < mr) : (i += 1) {
                var j: usize = 0;
                while (j < nr) : (j += 1) {
                    var s: Real = 0;
                    var k: usize = 0;
                    while (k < kc) : (k += 1) {
                        s = @mulAdd(Real, ap[i * kc + k], bp[k * nr + j], s);
                    }
                    c[i * ldc + j] = s;
                }
            }
        }

        // ------------------------------------------------------------------
        // Packing
        // ------------------------------------------------------------------

        /// Pack rows `[ic, ic+mc)` × cols `[pc, pc+kc)` of row-major `a`
        /// (`lda`) into micro-panel-major `ap` (row `i` of micro-panel `ir`
        /// at `ap[(ir/mr)*mr*kcp + (i%mr)*kcp]`), zero-padding k to `kcp` and
        /// folding `alpha` into the packed values. `kcp = alignUp(kc, KUNROLL)`.
        fn packA(a: [*]const Real, lda: usize, ic: usize, mc: usize, pc: usize, kc: usize, ap: [*]Real, alpha: Real) void {
            const kcp = alignUp(kc, KUNROLL);
            var ir: usize = 0;
            while (ir < mc) : (ir += mr) {
                const rows = @min(mr, mc - ir);
                var i: usize = 0;
                while (i < rows) : (i += 1) {
                    const src = a + (ic + ir + i) * lda + pc;
                    const dst = ap + (ir / mr) * mr * kcp + i * kcp;
                    if (alpha == 1) {
                        var k: usize = 0;
                        while (k < kc) : (k += 1) dst[k] = src[k];
                    } else {
                        var k: usize = 0;
                        while (k < kc) : (k += 1) dst[k] = src[k] * alpha;
                    }
                    var k: usize = kc;
                    while (k < kcp) : (k += 1) dst[k] = 0;
                }
            }
        }

        /// Pack the `kc×nj` B panel at `(pc, jc)` of row-major `b` (`ldb`)
        /// into micro-panel-major `bp` (k×`nr` row-major per column panel),
        /// zero-padding both k to `kcp` and the final partial column panel.
        fn packB(b: [*]const Real, ldb: usize, pc: usize, kc: usize, jc: usize, nj: usize, bp: [*]Real, kcp: usize) void {
            var jr: usize = 0;
            while (jr < nj) : (jr += nr) {
                const dst0 = bp + (jr / nr) * kcp * nr;
                if (jr + nr <= nj) {
                    var k: usize = 0;
                    while (k < kc) : (k += 1) {
                        const src = b + (pc + k) * ldb + jc + jr;
                        const dst = dst0 + k * nr;
                        inline for (0..nrv) |q| vstore(dst + q * vw, vload(src + q * vw));
                    }
                } else {
                    var k: usize = 0;
                    while (k < kc) : (k += 1) {
                        const src = b + (pc + k) * ldb + jc + jr;
                        var c: usize = 0;
                        while (jr + c < nj) : (c += 1) dst0[k * nr + c] = src[c];
                        while (c < nr) : (c += 1) dst0[k * nr + c] = 0;
                    }
                }
                var k: usize = kc;
                while (k < kcp) : (k += 1) {
                    const dst = dst0 + k * nr;
                    inline for (0..nrv) |q| vstore(dst + q * vw, @splat(@as(Real, 0)));
                }
            }
        }

        /// Pack the transpose of the `nj×kc` B panel at `(jc, pc)` of
        /// row-major `b` (`ldb`) into the same micro-panel-major layout as
        /// `packB` (used by `gemmTn`).
        fn packBt(b: [*]const Real, ldb: usize, pc: usize, kc: usize, jc: usize, nj: usize, bp: [*]Real, kcp: usize) void {
            var jr: usize = 0;
            while (jr < nj) : (jr += nr) {
                const dst0 = bp + (jr / nr) * kcp * nr;
                var k: usize = 0;
                while (k < kc) : (k += 1) {
                    const dstk = dst0 + k * nr;
                    var c: usize = 0;
                    while (jr + c < nj and c < nr) : (c += 1) {
                        dstk[c] = b[(jc + jr + c) * ldb + pc + k];
                    }
                    while (c < nr) : (c += 1) dstk[c] = 0;
                }
                while (k < kcp) : (k += 1) {
                    const dst = dst0 + k * nr;
                    inline for (0..nrv) |q| vstore(dst + q * vw, @splat(@as(Real, 0)));
                }
            }
        }

        // ------------------------------------------------------------------
        // Workspace
        // ------------------------------------------------------------------

        /// Reusable packed-panel workspace. Allocate once per driver; every
        /// macro-kernel reuses the same buffers (no inner-loop allocation).
        /// `ap` holds one `MC×KC` A panel per worker; `bp` holds at most one
        /// `KC×NC` B panel total, split into disjoint per-worker column
        /// regions.
        pub const Workspace = struct {
            allocator: std.mem.Allocator,
            max_threads: usize,
            ap: []align(64) Real,
            bp: []align(64) Real,

            pub const ap_stride: usize = MC * KCP;

            pub fn init(allocator: std.mem.Allocator, max_threads_in: usize) Error!Workspace {
                const mt = @min(@max(max_threads_in, 1), thread_pool.max_workers);
                const a64 = comptime std.mem.Alignment.fromByteUnits(64);
                const ap_len = std.math.mul(usize, mt, ap_stride) catch return error.OutOfMemory;
                // B regions: each worker gets at most ceil(NC/T)+nr columns;
                // bounded by NC + 2·max_threads·nr to cover every strip split.
                const bp_extra = std.math.mul(usize, 2 * mt, nr) catch return error.OutOfMemory;
                const bp_cols = std.math.add(usize, NC, bp_extra) catch return error.OutOfMemory;
                const bp_len = std.math.mul(usize, KCP, bp_cols) catch return error.OutOfMemory;
                const ap_buf = try allocator.alignedAlloc(Real, a64, ap_len);
                errdefer allocator.free(ap_buf);
                const bp_buf = try allocator.alignedAlloc(Real, a64, bp_len);
                return .{ .allocator = allocator, .max_threads = mt, .ap = ap_buf, .bp = bp_buf };
            }

            pub fn deinit(self: *Workspace) void {
                self.allocator.free(self.ap);
                self.allocator.free(self.bp);
                self.* = undefined;
            }
        };

        // ------------------------------------------------------------------
        // Scaling
        // ------------------------------------------------------------------

        /// `C <- beta*C` over a full `m×n` row-major block.
        fn scaleFull(c: [*]Real, ldc: usize, m: usize, n: usize, beta: Real) void {
            if (beta == 1) return;
            var i: usize = 0;
            while (i < m) : (i += 1) {
                const row = c + i * ldc;
                if (beta == 0) {
                    @memset(row[0..n], 0);
                } else {
                    const bv: V = @splat(beta);
                    var j: usize = 0;
                    while (j + vw <= n) : (j += vw) vstore(row + j, vload(row + j) * bv);
                    while (j < n) : (j += 1) row[j] *= beta;
                }
            }
        }

        /// `C <- beta*C` over the lower triangle (`j <= i`) of an `n×n`
        /// row-major matrix; the upper triangle is never touched.
        fn scaleLower(c: [*]Real, ldc: usize, n: usize, beta: Real) void {
            if (beta == 1) return;
            var i: usize = 0;
            while (i < n) : (i += 1) {
                const row = c + i * ldc;
                if (beta == 0) {
                    @memset(row[0 .. i + 1], 0);
                } else {
                    const bv: V = @splat(beta);
                    var j: usize = 0;
                    while (j + vw <= i + 1) : (j += vw) vstore(row + j, vload(row + j) * bv);
                    while (j <= i) : (j += 1) row[j] *= beta;
                }
            }
        }

        /// `C <- beta*C` over the upper triangle (`j >= i`) of an `n×n`
        /// row-major matrix; the lower triangle is never touched.
        fn scaleUpper(c: [*]Real, ldc: usize, n: usize, beta: Real) void {
            if (beta == 1) return;
            var i: usize = 0;
            while (i < n) : (i += 1) {
                const row = c + i * ldc;
                if (beta == 0) {
                    @memset(row[i..n], 0);
                } else {
                    const bv: V = @splat(beta);
                    var j: usize = i;
                    while (j + vw <= n) : (j += vw) vstore(row + j, vload(row + j) * bv);
                    while (j < n) : (j += 1) row[j] *= beta;
                }
            }
        }

        // ------------------------------------------------------------------
        // Threading helpers
        // ------------------------------------------------------------------

        /// Dispatch a BLAS-3 worker job. When the caller is running inside an
        /// active low-latency spin-pool phase (factorization root-front
        /// parallelism), reuse that pool instead of waking the condvar-based
        /// thread_pool; the job partitions by the effective `nworkers` it is
        /// handed, so results stay bitwise identical. `ws_max` bounds the
        /// workspace's allocated worker count.
        fn runWorkers(
            t: usize,
            ws_max: usize,
            ctx: *const anyopaque,
            runFn: *const fn (ctx: *const anyopaque, worker: usize, nworkers: usize) void,
        ) void {
            if (spin_pool.current()) |sp| {
                if (sp.nthreads <= ws_max) {
                    sp.run(.{ .ctx = ctx, .runFn = runFn });
                    return;
                }
            }
            thread_pool.get(t).run(.{ .ctx = ctx, .runFn = runFn });
        }

        /// Use `requested` threads only when the shape gate passes and the
        /// workspace has buffers for them.
        fn effectiveThreads(ws: *const Workspace, requested: usize, work: usize, min_panel: usize, ncols: usize) usize {
            if (requested <= 1 or ncols == 0) return 1;
            if (work < min_panel) return 1;
            const t = @min(requested, ws.max_threads);
            if (t <= 1) return 1;
            if (ncols / nr < 2) return 1;
            return t;
        }

        // ------------------------------------------------------------------
        // GEMM (full C tile)
        // ------------------------------------------------------------------

        const GemmCtx = struct {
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
            trans: bool,
        };

        fn gemmJobRun(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const g: *const GemmCtx = @ptrCast(@alignCast(ctx));
            if (g.trans) gemmStrip(true, g, worker, nworkers) else gemmStrip(false, g, worker, nworkers);
        }

        /// One worker's share of the partitioned output columns for every
        /// `jc` block. `worker 0` with `nworkers = 1` is exactly the serial
        /// path.
        fn gemmStrip(comptime trans: bool, g: *const GemmCtx, worker: usize, nworkers: usize) void {
            const ws = g.ws;
            var jc: usize = 0;
            while (jc < g.n) : (jc += NC) {
                const nj = @min(NC, g.n - jc);
                const sw = alignUp((nj + nworkers - 1) / nworkers, nr);
                const c0 = worker * sw;
                if (c0 >= nj) continue;
                const c1 = @min(nj, c0 + sw);
                const wnj = c1 - c0;
                const jfull = wnj / nr;
                const nr_rem = wnj % nr;
                const bpr = ws.bp.ptr + worker * KCP * sw;
                const apr = ws.ap.ptr + worker * Workspace.ap_stride;
                var pc: usize = 0;
                while (pc < g.k) : (pc += KC) {
                    const kc = @min(KC, g.k - pc);
                    const kcp = alignUp(kc, KUNROLL);
                    if (trans) {
                        packBt(g.b, g.ldb, pc, kc, jc + c0, wnj, bpr, kcp);
                    } else {
                        packB(g.b, g.ldb, pc, kc, jc + c0, wnj, bpr, kcp);
                    }
                    var ic: usize = 0;
                    while (ic < g.m) : (ic += MC) {
                        const mc = @min(MC, g.m - ic);
                        packA(g.a, g.lda, ic, mc, pc, kc, apr, g.alpha);
                        const ifull = mc / mr;
                        const mr_rem = mc % mr;
                        var jp: usize = 0;
                        var bptr = bpr;
                        var cjp = g.c + ic * g.ldc + jc + c0;
                        // Full `nr` column panels with pointer walks (the edge
                        // micro-tiles are peeled out of the hot loop).
                        while (jp < jfull) : (jp += 1) {
                            var aptr = apr;
                            var cptr = cjp;
                            var ip: usize = 0;
                            while (ip < ifull) : (ip += 1) {
                                kernelFull(kcp, aptr, bptr, cptr, g.ldc);
                                aptr += mr * kcp;
                                cptr += mr * g.ldc;
                            }
                            if (mr_rem != 0) {
                                kernelPartial(kcp, aptr, bptr, cptr, g.ldc, mr_rem, nr, .full, 0, 0);
                            }
                            bptr += kcp * nr;
                            cjp += nr;
                        }
                        // Trailing partial `nr` column panel.
                        if (nr_rem != 0) {
                            var aptr = apr;
                            var cptr = cjp;
                            var ip: usize = 0;
                            while (ip < ifull) : (ip += 1) {
                                kernelRowsM(kcp, aptr, bptr, cptr, g.ldc, nr_rem, .full, 0, 0);
                                aptr += mr * kcp;
                                cptr += mr * g.ldc;
                            }
                            if (mr_rem != 0) {
                                kernelPartial(kcp, aptr, bptr, cptr, g.ldc, mr_rem, nr_rem, .full, 0, 0);
                            }
                        }
                    }
                }
            }
        }

        /// `C <- alpha·A·B + beta·C`, all row-major, `A` is `m×k`, `B` is
        /// `k×n`, `C` is `m×n` (`ldc >= n`).
        pub fn gemmNn(
            ws: *Workspace,
            c: []Real,
            ldc: usize,
            a: []const Real,
            lda: usize,
            b: []const Real,
            ldb: usize,
            m: usize,
            n: usize,
            k: usize,
            alpha: Real,
            beta: Real,
            threads: usize,
            min_panel: usize,
        ) Error!void {
            try checkOperand(c.len, m, ldc, n);
            try checkOperand(a.len, m, lda, k);
            try checkOperand(b.len, k, ldb, n);
            if (m == 0 or n == 0) return;
            if (k == 0 or alpha == 0) {
                scaleFull(c.ptr, ldc, m, n, beta);
                return;
            }
            scaleFull(c.ptr, ldc, m, n, beta);
            const mn = std.math.mul(usize, m, n) catch min_panel;
            const work = std.math.mul(usize, mn, k) catch min_panel;
            const t = effectiveThreads(ws, threads, work, min_panel, n);
            var ctx = GemmCtx{
                .ws = ws,
                .c = c.ptr,
                .ldc = ldc,
                .a = a.ptr,
                .lda = lda,
                .b = b.ptr,
                .ldb = ldb,
                .m = m,
                .n = n,
                .k = k,
                .alpha = alpha,
                .trans = false,
            };
            if (t <= 1) return gemmStrip(false, &ctx, 0, 1);
            runWorkers(t, ws.max_threads, @ptrCast(&ctx), gemmJobRun);
        }

        /// `C <- alpha·A·Bᵀ + beta·C`, all row-major, `A` is `m×k`, `B` is
        /// `n×k`, `C` is `m×n` (the rank-k form used by factorization
        /// trailing updates).
        pub fn gemmTn(
            ws: *Workspace,
            c: []Real,
            ldc: usize,
            a: []const Real,
            lda: usize,
            b: []const Real,
            ldb: usize,
            m: usize,
            n: usize,
            k: usize,
            alpha: Real,
            beta: Real,
            threads: usize,
            min_panel: usize,
        ) Error!void {
            try checkOperand(c.len, m, ldc, n);
            try checkOperand(a.len, m, lda, k);
            try checkOperand(b.len, n, ldb, k);
            if (m == 0 or n == 0) return;
            if (k == 0 or alpha == 0) {
                scaleFull(c.ptr, ldc, m, n, beta);
                return;
            }
            scaleFull(c.ptr, ldc, m, n, beta);
            const mn = std.math.mul(usize, m, n) catch min_panel;
            const work = std.math.mul(usize, mn, k) catch min_panel;
            const t = effectiveThreads(ws, threads, work, min_panel, n);
            var ctx = GemmCtx{
                .ws = ws,
                .c = c.ptr,
                .ldc = ldc,
                .a = a.ptr,
                .lda = lda,
                .b = b.ptr,
                .ldb = ldb,
                .m = m,
                .n = n,
                .k = k,
                .alpha = alpha,
                .trans = true,
            };
            if (t <= 1) return gemmStrip(true, &ctx, 0, 1);
            runWorkers(t, ws.max_threads, @ptrCast(&ctx), gemmJobRun);
        }

        /// Serial internal GEMM used by `trsm*` panel updates.
        fn gemmSerial(
            comptime trans: bool,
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
        ) void {
            var ctx = GemmCtx{
                .ws = ws,
                .c = c,
                .ldc = ldc,
                .a = a,
                .lda = lda,
                .b = b,
                .ldb = ldb,
                .m = m,
                .n = n,
                .k = k,
                .alpha = alpha,
                .trans = trans,
            };
            gemmStrip(trans, &ctx, 0, 1);
        }

        // ------------------------------------------------------------------
        // SYRK (lower triangle)
        // ------------------------------------------------------------------

        const SyrkCtx = struct {
            ws: *Workspace,
            c: [*]Real,
            ldc: usize,
            a: [*]const Real,
            lda: usize,
            n: usize,
            k: usize,
            alpha: Real,
            upper: bool = false,
        };

        fn syrkJobRun(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const g: *const SyrkCtx = @ptrCast(@alignCast(ctx));
            if (g.upper) syrkStrip(true, g, worker, nworkers) else syrkStrip(false, g, worker, nworkers);
        }

        /// Triangular rank-k update over the `jc`-block column split.
        fn syrkStrip(comptime upper: bool, g: *const SyrkCtx, worker: usize, nworkers: usize) void {
            const ws = g.ws;
            var jc: usize = 0;
            while (jc < g.n) : (jc += NC) {
                const nj = @min(NC, g.n - jc);
                const sw = alignUp((nj + nworkers - 1) / nworkers, nr);
                const c0 = worker * sw;
                if (c0 >= nj) continue;
                const c1 = @min(nj, c0 + sw);
                const wnj = c1 - c0;
                const bpr = ws.bp.ptr + worker * KCP * sw;
                const apr = ws.ap.ptr + worker * Workspace.ap_stride;
                var pc: usize = 0;
                while (pc < g.k) : (pc += KC) {
                    const kc = @min(KC, g.k - pc);
                    const kcp = alignUp(kc, KUNROLL);
                    // B panel = A rows [jc+c0, jc+c1) transposed to (k×nj).
                    packBt(g.a, g.lda, pc, kc, jc + c0, wnj, bpr, kcp);
                    var ic: usize = if (upper) 0 else (jc / MC) * MC;
                    while (ic < g.n) : (ic += MC) {
                        if (upper and ic >= jc + nj) break;
                        const mc = @min(MC, g.n - ic);
                        packA(g.a, g.lda, ic, mc, pc, kc, apr, g.alpha);
                        var jr: usize = 0;
                        while (jr < wnj) : (jr += nr) {
                            const gj = jc + c0 + jr;
                            if (!upper and gj >= ic + mc) break;
                            const nr_eff = @min(nr, wnj - jr);
                            var ir: usize = 0;
                            while (ir < mc) : (ir += mr) {
                                const gi = ic + ir;
                                const mr_eff = @min(mr, mc - ir);
                                if (upper) {
                                    if (gi >= gj + nr_eff) continue;
                                } else {
                                    if (gi + mr_eff <= gj) continue;
                                }
                                const ap_i = apr + (ir / mr) * mr * kcp;
                                const bp_j = bpr + (jr / nr) * kcp * nr;
                                const c_ij = g.c + gi * g.ldc + gj;
                                if (mr_eff == mr and nr_eff == nr) {
                                    const full_tile = if (upper) gi + mr <= gj else gi >= gj + nr;
                                    if (full_tile) {
                                        kernelFull(kcp, ap_i, bp_j, c_ij, g.ldc);
                                    } else if (upper) {
                                        kernelUpper(kcp, ap_i, bp_j, c_ij, g.ldc, gi, gj);
                                    } else {
                                        kernelLower(kcp, ap_i, bp_j, c_ij, g.ldc, gi, gj);
                                    }
                                } else {
                                    const full_tile = if (upper) gi + mr_eff <= gj else gi >= gj + nr_eff;
                                    const mode: StoreMode = if (full_tile) .full else if (upper) .upper else .lower;
                                    if (mr_eff == mr) {
                                        kernelRowsM(kcp, ap_i, bp_j, c_ij, g.ldc, nr_eff, mode, gi, gj);
                                    } else {
                                        kernelPartial(kcp, ap_i, bp_j, c_ij, g.ldc, mr_eff, nr_eff, mode, gi, gj);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        /// Lower triangle of `C <- alpha·A·Aᵀ + beta·C`, row-major, `A` is
        /// `n×k`. The upper triangle of `C` is neither read nor written.
        pub fn syrkLower(
            ws: *Workspace,
            c: []Real,
            ldc: usize,
            a: []const Real,
            lda: usize,
            n: usize,
            k: usize,
            alpha: Real,
            beta: Real,
            threads: usize,
            min_panel: usize,
        ) Error!void {
            try checkOperand(c.len, n, ldc, n);
            try checkOperand(a.len, n, lda, k);
            if (n == 0) return;
            if (k == 0 or alpha == 0) {
                scaleLower(c.ptr, ldc, n, beta);
                return;
            }
            scaleLower(c.ptr, ldc, n, beta);
            const nn = std.math.mul(usize, n, n) catch min_panel;
            const work = std.math.mul(usize, nn, k) catch min_panel;
            const t = effectiveThreads(ws, threads, work / 2, min_panel, n);
            var ctx = SyrkCtx{
                .ws = ws,
                .c = c.ptr,
                .ldc = ldc,
                .a = a.ptr,
                .lda = lda,
                .n = n,
                .k = k,
                .alpha = alpha,
                .upper = false,
            };
            if (t <= 1) return syrkStrip(false, &ctx, 0, 1);
            runWorkers(t, ws.max_threads, @ptrCast(&ctx), syrkJobRun);
        }

        /// Upper triangle of `C <- alpha·A·Aᵀ + beta·C`, row-major, `A` is
        /// `n×k`. The lower triangle of `C` is neither read nor written.
        pub fn syrkUpper(
            ws: *Workspace,
            c: []Real,
            ldc: usize,
            a: []const Real,
            lda: usize,
            n: usize,
            k: usize,
            alpha: Real,
            beta: Real,
            threads: usize,
            min_panel: usize,
        ) Error!void {
            try checkOperand(c.len, n, ldc, n);
            try checkOperand(a.len, n, lda, k);
            if (n == 0) return;
            if (k == 0 or alpha == 0) {
                scaleUpper(c.ptr, ldc, n, beta);
                return;
            }
            scaleUpper(c.ptr, ldc, n, beta);
            const nn = std.math.mul(usize, n, n) catch min_panel;
            const work = std.math.mul(usize, nn, k) catch min_panel;
            const t = effectiveThreads(ws, threads, work / 2, min_panel, n);
            var ctx = SyrkCtx{
                .ws = ws,
                .c = c.ptr,
                .ldc = ldc,
                .a = a.ptr,
                .lda = lda,
                .n = n,
                .k = k,
                .alpha = alpha,
                .upper = true,
            };
            if (t <= 1) return syrkStrip(true, &ctx, 0, 1);
            runWorkers(t, ws.max_threads, @ptrCast(&ctx), syrkJobRun);
        }

        // ------------------------------------------------------------------
        // TRSM (blocked, non-unit diagonal)
        // ------------------------------------------------------------------

        fn lowerDiagRows(l: [*]const Real, ldl: usize, x: [*]Real, ldx: usize, row0: usize, nb1: usize, nrhs: usize) void {
            var i: usize = row0;
            while (i < row0 + nb1) : (i += 1) {
                const bi = x + i * ldx;
                var j: usize = row0;
                while (j < i) : (j += 1) {
                    const lij = l[i * ldl + j];
                    const bj = x + j * ldx;
                    const sv: V = @splat(lij);
                    var c: usize = 0;
                    while (c + vw <= nrhs) : (c += vw) vstore(bi + c, vload(bi + c) - vload(bj + c) * sv);
                    while (c < nrhs) : (c += 1) bi[c] = @mulAdd(Real, -lij, bj[c], bi[c]);
                }
                const inv = 1 / l[i * ldl + i];
                const iv: V = @splat(inv);
                var c: usize = 0;
                while (c + vw <= nrhs) : (c += vw) vstore(bi + c, vload(bi + c) * iv);
                while (c < nrhs) : (c += 1) bi[c] *= inv;
            }
        }

        fn upperDiagRows(u: [*]const Real, ldu: usize, x: [*]Real, ldx: usize, row0: usize, nb1: usize, nrhs: usize) void {
            var i: usize = row0 + nb1;
            while (i > row0) {
                i -= 1;
                const bi = x + i * ldx;
                var j: usize = i + 1;
                while (j < row0 + nb1) : (j += 1) {
                    const lij = u[i * ldu + j];
                    const bj = x + j * ldx;
                    const sv: V = @splat(lij);
                    var c: usize = 0;
                    while (c + vw <= nrhs) : (c += vw) vstore(bi + c, vload(bi + c) - vload(bj + c) * sv);
                    while (c < nrhs) : (c += 1) bi[c] = @mulAdd(Real, -lij, bj[c], bi[c]);
                }
                const inv = 1 / u[i * ldu + i];
                const iv: V = @splat(inv);
                var c: usize = 0;
                while (c + vw <= nrhs) : (c += vw) vstore(bi + c, vload(bi + c) * iv);
                while (c < nrhs) : (c += 1) bi[c] *= inv;
            }
        }

        /// Panel width of the blocked triangular solves. A/B'd in
        /// `BLAS3.md`: 64 wins for f64 at every measured size, and for f32 up
        /// to n ≈ 1.5k (panel solve and packed GEMM both stay in L2); f32
        /// above that prefers 128 (fewer, deeper panel GEMMs amortize the
        /// packing).
        fn trsmNB(n: usize) usize {
            return if (is_f32 and n > TRSM_REC_MIN) NB_TRSM else TRSM_LEAF;
        }

        fn trsmLowerSerial(ws: *Workspace, l: [*]const Real, ldl: usize, x: [*]Real, ldx: usize, n: usize, nrhs: usize) void {
            const nb_panel = trsmNB(n);
            var kb: usize = 0;
            while (kb < n) {
                const nb1 = @min(nb_panel, n - kb);
                lowerDiagRows(l, ldl, x, ldx, kb, nb1, nrhs);
                if (kb + nb1 >= n) break;
                // X2 = X2 - L21·X1.
                gemmSerial(false, ws, x + (kb + nb1) * ldx, ldx, l + (kb + nb1) * ldl + kb, ldl, x + kb * ldx, ldx, n - kb - nb1, nrhs, nb1, -1);
                kb += nb1;
            }
        }

        fn trsmUpperSerial(ws: *Workspace, u: [*]const Real, ldu: usize, x: [*]Real, ldx: usize, n: usize, nrhs: usize) void {
            const nb_panel = trsmNB(n);
            var kb: usize = n;
            while (kb > 0) {
                const nb1 = @min(nb_panel, kb);
                const row0 = kb - nb1;
                upperDiagRows(u, ldu, x, ldx, row0, nb1, nrhs);
                if (row0 > 0) {
                    // X1 = X1 - U12·X2.
                    gemmSerial(false, ws, x, ldx, u + row0, ldu, x + row0 * ldx, ldx, row0, nrhs, nb1, -1);
                }
                kb = row0;
            }
        }

        /// Split point of the recursive kernels: half, rounded down to a
        /// multiple of the leaf width when that leaves a non-trivial block.
        fn blkSplit(n: usize) usize {
            const h0 = n / 2;
            if (h0 <= TRSM_LEAF) return h0;
            const h = (h0 / TRSM_LEAF) * TRSM_LEAF;
            return if (h == 0) h0 else h;
        }

        /// Recursive blocked upper solve `U·X = B` (`X` overwritten):
        /// `X1 -= U12·X2` (deep-k gemm) then recurse on the top block first.
        fn trsmUpperRec(
            ws: *Workspace,
            u: [*]const Real,
            ldu: usize,
            x: [*]Real,
            ldx: usize,
            n: usize,
            nrhs: usize,
        ) void {
            if (n <= TRSM_REC_MIN) {
                trsmUpperSerial(ws, u, ldu, x, ldx, n, nrhs);
                return;
            }
            const h = blkSplit(n);
            // Bottom block is rows h..n; solve it, then update the top rows.
            trsmUpperRec(ws, u + h * ldu + h, ldu, x + h * ldx, ldx, n - h, nrhs);
            gemmSerial(false, ws, x, ldx, u + h, ldu, x + h * ldx, ldx, h, nrhs, n - h, -1);
            trsmUpperRec(ws, u, ldu, x, ldx, h, nrhs);
        }

        /// Recursive blocked left solve `L·X = B` (`X` overwritten). Splits
        /// the triangular factor in half: solve the top block, apply one
        /// deep-k `gemm` (`X2 -= L21·X1`, `k ≈ n/2`) and recurse. The leaf is
        /// the unblocked panel solve (`trsmLowerSerial` with `n <= NB`).
        fn trsmLowerRec(
            ws: *Workspace,
            l: [*]const Real,
            ldl: usize,
            x: [*]Real,
            ldx: usize,
            n: usize,
            nrhs: usize,
        ) void {
            if (n <= TRSM_REC_MIN) {
                trsmLowerSerial(ws, l, ldl, x, ldx, n, nrhs);
                return;
            }
            const h = blkSplit(n);
            trsmLowerRec(ws, l, ldl, x, ldx, h, nrhs);
            gemmSerial(false, ws, x + h * ldx, ldx, l + h * ldl, ldl, x, ldx, n - h, nrhs, h, -1);
            trsmLowerRec(ws, l + h * ldl + h, ldl, x + h * ldx, ldx, n - h, nrhs);
        }

        /// Recursive blocked right solve `X[:, 0..w] ← X[:, 0..w]·Lᵀ⁻¹` for a
        /// row-major `m×w` block `x` (`ldx`) and lower `w×w` `L` (`ldl`).
        /// `X2 -= X1·L21ᵀ` is one deep-k `gemm` per level; used by the
        /// recursive Cholesky panel solve.
        fn trsmRightRec(
            ws: *Workspace,
            l: [*]const Real,
            ldl: usize,
            x: [*]Real,
            ldx: usize,
            m: usize,
            w: usize,
            threads: usize,
            min_panel: usize,
        ) Error!void {
            if (w <= TRSM_LEAF) {
                var dinv_buf: [TRSM_LEAF]Real = undefined;
                var j: usize = 0;
                while (j < w) : (j += 1) dinv_buf[j] = 1 / l[j * ldl + j];
                const work = std.math.mul(usize, std.math.mul(usize, m, w) catch min_panel, w) catch min_panel;
                const pt = effectiveThreads(ws, threads, work / 2, min_panel, m * nr);
                if (pt <= 1) {
                    var r: usize = 0;
                    while (r < m) : (r += 1) {
                        solvePanelRow(l, ldl, x + r * ldx, 0, w, dinv_buf[0..w]);
                    }
                } else {
                    var ctx = PanelCtx{
                        .l = l,
                        .ldl = ldl,
                        .a = x,
                        .lda = ldx,
                        .kb = 0,
                        .nb1 = w,
                        .r0 = 0,
                        .r1 = m,
                        .dinv = &dinv_buf,
                    };
                    runWorkers(pt, ws.max_threads, @ptrCast(&ctx), panelJobRun);
                }
                return;
            }
            const h = blkSplit(w);
            try trsmRightRec(ws, l, ldl, x, ldx, m, h, threads, min_panel);
            gemmSerial(true, ws, x + h, ldx, x, ldx, l + h * ldl, ldl, m, w - h, h, -1);
            try trsmRightRec(ws, l + h * ldl + h, ldl, x + h, ldx, m, w - h, threads, min_panel);
        }

        const TrsmCtx = struct {
            ws: *Workspace,
            l: [*]const Real,
            ldl: usize,
            x: [*]Real,
            ldx: usize,
            n: usize,
            nrhs: usize,
            upper: bool,
        };

        /// A view of `ws` with per-worker `ap`/`bp` regions of `cols` packed
        /// B columns. Used by the threaded triangular solves, whose workers
        /// run independent serial solves that must not share panels.
        fn subWorkspace(ws: *Workspace, worker: usize, cols: usize) Workspace {
            const off_a = worker * Workspace.ap_stride;
            const off_b = worker * KCP * cols;
            // Both offsets are multiples of 8192 bytes (KCP is a multiple of
            // 1024 elements and `ap_stride = MC·KCP`), so the 64-byte
            // alignment is preserved.
            return .{
                .allocator = ws.allocator,
                .max_threads = 1,
                .ap = @alignCast(ws.ap[off_a..][0..Workspace.ap_stride]),
                .bp = @alignCast(ws.bp[off_b..][0 .. KCP * cols]),
            };
        }

        fn trsmJobRun(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const g: *const TrsmCtx = @ptrCast(@alignCast(ctx));
            const sw = alignUp((g.nrhs + nworkers - 1) / nworkers, nr);
            const c0 = worker * sw;
            if (c0 >= g.nrhs) return;
            const c1 = @min(g.nrhs, c0 + sw);
            const r = c1 - c0;
            var sub = subWorkspace(g.ws, worker, sw);
            if (g.upper) {
                trsmUpperRec(&sub, g.l, g.ldl, g.x + c0, g.ldx, g.n, r);
            } else {
                trsmLowerRec(&sub, g.l, g.ldl, g.x + c0, g.ldx, g.n, r);
            }
        }

        fn trsmCommon(
            ws: *Workspace,
            l: []const Real,
            ldl: usize,
            x: []Real,
            ldx: usize,
            n: usize,
            nrhs: usize,
            alpha: Real,
            threads: usize,
            min_panel: usize,
            upper: bool,
        ) Error!void {
            try checkOperand(l.len, n, ldl, n);
            try checkOperand(x.len, n, ldx, nrhs);
            if (n == 0 or nrhs == 0) return;
            if (alpha == 0) {
                scaleFull(x.ptr, ldx, n, nrhs, 0);
                return;
            }
            if (alpha != 1) scaleFull(x.ptr, ldx, n, nrhs, alpha);
            const nn = std.math.mul(usize, n, n) catch min_panel;
            const work = std.math.mul(usize, nn, nrhs) catch min_panel;
            const t = effectiveThreads(ws, threads, work / 2, min_panel, nrhs);
            var ctx = TrsmCtx{
                .ws = ws,
                .l = l.ptr,
                .ldl = ldl,
                .x = x.ptr,
                .ldx = ldx,
                .n = n,
                .nrhs = nrhs,
                .upper = upper,
            };
            if (t <= 1) {
                if (upper) return trsmUpperRec(ws, l.ptr, ldl, x.ptr, ldx, n, nrhs);
                return trsmLowerRec(ws, l.ptr, ldl, x.ptr, ldx, n, nrhs);
            }
            // Thread over RHS columns, at most `NC` per dispatch so every
            // worker's packed-panel slice fits the workspace.
            var base: usize = 0;
            while (base < nrhs) {
                const nb = @min(NC, nrhs - base);
                ctx.x = x.ptr + base;
                ctx.nrhs = nb;
                runWorkers(t, ws.max_threads, @ptrCast(&ctx), trsmJobRun);
                base += nb;
            }
        }

        /// Solve `L·X = alpha·B` (non-unit lower `L`, row-major `L` `n×n`
        /// with `ldl`, `X`/`B` `n×nrhs` with `ldx`), overwriting `x` in place.
        pub fn trsmLower(
            ws: *Workspace,
            l: []const Real,
            ldl: usize,
            x: []Real,
            ldx: usize,
            n: usize,
            nrhs: usize,
            alpha: Real,
            threads: usize,
            min_panel: usize,
        ) Error!void {
            return trsmCommon(ws, l, ldl, x, ldx, n, nrhs, alpha, threads, min_panel, false);
        }

        /// Solve `U·X = alpha·B` (non-unit upper `U`), overwriting `x`.
        pub fn trsmUpper(
            ws: *Workspace,
            u: []const Real,
            ldu: usize,
            x: []Real,
            ldx: usize,
            n: usize,
            nrhs: usize,
            alpha: Real,
            threads: usize,
            min_panel: usize,
        ) Error!void {
            return trsmCommon(ws, u, ldu, x, ldx, n, nrhs, alpha, threads, min_panel, true);
        }

        // ------------------------------------------------------------------
        // POTRF (blocked, lower, in place)
        // ------------------------------------------------------------------

        /// Unblocked Cholesky of the lower triangle of the diagonal block
        /// `[kb, kb+nb1)`; returns `NotPositiveDefinite` at the first
        /// non-positive pivot.
        fn potf2(a: [*]Real, lda: usize, kb: usize, nb1: usize) Error!void {
            var j: usize = 0;
            while (j < nb1) : (j += 1) {
                const jj = kb + j;
                const row_j = a + jj * lda;
                // s = a[jj,jj] − Σ_p row_j[kb+p]². Both inner loops below are
                // contiguous dots; the scalar forms are serial FMA chains
                // (~3–4 cycles per MAC), so each runs through the SIMD unit
                // with two independent accumulators (same pattern as
                // `solvePanelRow`) plus a scalar tail.
                var sacc0: V = @splat(@as(Real, 0));
                var sacc1: V = @splat(@as(Real, 0));
                var p: usize = 0;
                while (p + 2 * vw <= j) : (p += 2 * vw) {
                    const v0 = vload(row_j + kb + p);
                    const v1 = vload(row_j + kb + p + vw);
                    sacc0 = @mulAdd(V, v0, v0, sacc0);
                    sacc1 = @mulAdd(V, v1, v1, sacc1);
                }
                while (p + vw <= j) : (p += vw) {
                    const v0 = vload(row_j + kb + p);
                    sacc0 = @mulAdd(V, v0, v0, sacc0);
                }
                var s = row_j[jj] - (@reduce(.Add, sacc0) + @reduce(.Add, sacc1));
                while (p < j) : (p += 1) {
                    const v = row_j[kb + p];
                    s = @mulAdd(Real, -v, v, s);
                }
                if (!(s > 0) or std.math.isNan(s)) return error.NotPositiveDefinite;
                const d = std.math.sqrt(s);
                row_j[jj] = d;
                const inv = 1 / d;
                var i: usize = j + 1;
                while (i < nb1) : (i += 1) {
                    const row_i = a + (kb + i) * lda;
                    // t = row_i[jj] − dot(row_i[kb..kb+j], row_j[kb..kb+j]).
                    var tacc0: V = @splat(@as(Real, 0));
                    var tacc1: V = @splat(@as(Real, 0));
                    var q: usize = 0;
                    while (q + 2 * vw <= j) : (q += 2 * vw) {
                        tacc0 = @mulAdd(V, vload(row_i + kb + q), vload(row_j + kb + q), tacc0);
                        tacc1 = @mulAdd(V, vload(row_i + kb + q + vw), vload(row_j + kb + q + vw), tacc1);
                    }
                    while (q + vw <= j) : (q += vw) {
                        tacc0 = @mulAdd(V, vload(row_i + kb + q), vload(row_j + kb + q), tacc0);
                    }
                    var t = row_i[jj] - (@reduce(.Add, tacc0) + @reduce(.Add, tacc1));
                    while (q < j) : (q += 1) {
                        t = @mulAdd(Real, -row_i[kb + q], row_j[kb + q], t);
                    }
                    row_i[jj] = t * inv;
                }
            }
        }

        /// Solve one row of `X·L11ᵀ = B` for the Cholesky panel (forward
        /// substitution, in place in `arow = a[r, kb..]`). The inner dot
        /// product is vectorized over the already-solved entries with two
        /// independent accumulators (hides the `@mulAdd` latency); the `j`
        /// loop itself is a serial dependency and stays so. `dinv[j]` holds
        /// the precomputed `1/L[j,j]` of the panel (one division per panel
        /// column instead of one per solved entry).
        fn solvePanelRow(l: [*]const Real, ldl: usize, arow: [*]Real, kb: usize, nb1: usize, dinv: []const Real) void {
            var j: usize = 0;
            while (j < nb1) : (j += 1) {
                const lj = l + (kb + j) * ldl + kb;
                var acc0: V = @splat(@as(Real, 0));
                var acc1: V = @splat(@as(Real, 0));
                var p: usize = 0;
                while (p + 2 * vw <= j) : (p += 2 * vw) {
                    acc0 = @mulAdd(V, vload(lj + p), vload(arow + p), acc0);
                    acc1 = @mulAdd(V, vload(lj + p + vw), vload(arow + p + vw), acc1);
                }
                while (p + vw <= j) : (p += vw) {
                    acc0 = @mulAdd(V, vload(lj + p), vload(arow + p), acc0);
                }
                var s = arow[j] - (@reduce(.Add, acc0) + @reduce(.Add, acc1));
                while (p < j) : (p += 1) {
                    s = @mulAdd(Real, -lj[p], arow[p], s);
                }
                arow[j] = s * dinv[j];
            }
        }

        const PanelCtx = struct {
            l: [*]const Real,
            ldl: usize,
            a: [*]Real,
            lda: usize,
            kb: usize,
            nb1: usize,
            r0: usize,
            r1: usize,
            dinv: [*]const Real,
        };

        fn panelJobRun(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const g: *const PanelCtx = @ptrCast(@alignCast(ctx));
            const total = g.r1 - g.r0;
            if (total == 0) return;
            const sw = (total + nworkers - 1) / nworkers;
            const lo = g.r0 + worker * sw;
            if (lo >= g.r1) return;
            const hi = @min(g.r1, lo + sw);
            var r = lo;
            while (r < hi) : (r += 1) {
                solvePanelRow(g.l, g.ldl, g.a + r * g.lda + g.kb, g.kb, g.nb1, g.dinv[0..g.nb1]);
            }
        }

        /// Recursive Cholesky: flat-factor the top half, right-solve the
        /// panel (deep-k `gemm` levels), one deep-k `syrk` for the trailing
        /// block, then flat-factor the bottom half.
        fn potrfRec(
            ws: *Workspace,
            a: []Real,
            lda: usize,
            base: usize,
            n: usize,
            threads: usize,
            min_panel: usize,
        ) Error!void {
            if (n <= NB_CHOL) return potf2(a.ptr, lda, base, n);
            const h = blkSplit(n);
            try potrfRec(ws, a, lda, base, h, threads, min_panel);
            try trsmRightRec(
                ws,
                a.ptr + base * lda + base,
                lda,
                a.ptr + (base + h) * lda + base,
                lda,
                n - h,
                h,
                threads,
                min_panel,
            );
            const m2 = n - h;
            try syrkLower(
                ws,
                a[(base + h) * lda + (base + h) ..],
                lda,
                a[(base + h) * lda + base ..],
                lda,
                m2,
                h,
                -1,
                1,
                threads,
                min_panel,
            );
            try potrfRec(ws, a, lda, base + h, m2, threads, min_panel);
        }

        /// Cholesky factorization `A = L·Lᵀ` of the lower triangle of the
        /// row-major `n×n` matrix `a` (`lda`), in place (`L` in the lower
        /// triangle). Errors with `NotPositiveDefinite` if a pivot is not
        /// positive. `threads` parallelizes the trailing `syrkLower` updates
        /// and the panel substitution rows; the panel factorization itself
        /// is serial (LAPACK-style panel parallelism).
        pub fn potrfBlocked(
            ws: *Workspace,
            a: []Real,
            lda: usize,
            n: usize,
            threads: usize,
            min_panel: usize,
        ) Error!void {
            try checkOperand(a.len, n, lda, n);
            if (n == 0) return;
            if (POTRF_REC_MIN != 0 and n > POTRF_REC_MIN) {
                return potrfRec(ws, a, lda, 0, n, threads, min_panel);
            }
            const ap = a.ptr;
            var kb: usize = 0;
            while (kb < n) : (kb += NB_CHOL) {
                const nb1 = @min(NB_CHOL, n - kb);
                try potf2(ap, lda, kb, nb1);
                if (kb + nb1 >= n) break;
                // Panel solve: rows [kb+nb1, n) of X·L11ᵀ = A21.
                const rows = n - (kb + nb1);
                // Precompute 1/L[j,j] once per panel column (shared by every
                // solved row and every worker; deterministic).
                var dinv_buf: [NB_CHOL]Real = undefined;
                {
                    var j: usize = 0;
                    while (j < nb1) : (j += 1) dinv_buf[j] = 1 / ap[(kb + j) * lda + kb + j];
                }
                const rn = std.math.mul(usize, rows, nb1) catch std.math.maxInt(usize);
                const panel_work = std.math.mul(usize, rn, nb1) catch std.math.maxInt(usize);
                const pt = effectiveThreads(ws, threads, panel_work / 2, min_panel, rows * nr);
                if (pt <= 1) {
                    var r: usize = kb + nb1;
                    while (r < n) : (r += 1) {
                        solvePanelRow(ap, lda, ap + r * lda + kb, kb, nb1, dinv_buf[0..nb1]);
                    }
                } else {
                    var ctx = PanelCtx{
                        .l = ap,
                        .ldl = lda,
                        .a = ap,
                        .lda = lda,
                        .kb = kb,
                        .nb1 = nb1,
                        .r0 = kb + nb1,
                        .r1 = n,
                        .dinv = &dinv_buf,
                    };
                    runWorkers(pt, ws.max_threads, @ptrCast(&ctx), panelJobRun);
                }
                // Trailing update: A22 -= L21·L21ᵀ.
                const m2 = n - (kb + nb1);
                try syrkLower(ws, a[(kb + nb1) * lda + (kb + nb1) ..], lda, a[(kb + nb1) * lda + kb ..], lda, m2, nb1, -1, 1, threads, min_panel);
            }
        }

        // ------------------------------------------------------------------
        // Scalar references (CLI `--scalar`, unit-test oracles)
        // ------------------------------------------------------------------

        /// `C <- alpha·A·B + beta·C` with a plain triple loop, same k order as
        /// the packed path.
        pub fn gemmNnScalar(
            c: []Real,
            ldc: usize,
            a: []const Real,
            lda: usize,
            b: []const Real,
            ldb: usize,
            m: usize,
            n: usize,
            k: usize,
            alpha: Real,
            beta: Real,
        ) Error!void {
            try checkOperand(c.len, m, ldc, n);
            try checkOperand(a.len, m, lda, k);
            try checkOperand(b.len, k, ldb, n);
            var i: usize = 0;
            while (i < m) : (i += 1) {
                var j: usize = 0;
                while (j < n) : (j += 1) {
                    var s: Real = 0;
                    var q: usize = 0;
                    while (q < k) : (q += 1) {
                        s = @mulAdd(Real, a[i * lda + q], b[q * ldb + j], s);
                    }
                    const idx = i * ldc + j;
                    c[idx] = if (beta == 0) alpha * s else @mulAdd(Real, alpha, s, beta * c[idx]);
                }
            }
        }

        /// `C <- alpha·A·Bᵀ + beta·C` scalar reference.
        pub fn gemmTnScalar(
            c: []Real,
            ldc: usize,
            a: []const Real,
            lda: usize,
            b: []const Real,
            ldb: usize,
            m: usize,
            n: usize,
            k: usize,
            alpha: Real,
            beta: Real,
        ) Error!void {
            try checkOperand(c.len, m, ldc, n);
            try checkOperand(a.len, m, lda, k);
            try checkOperand(b.len, n, ldb, k);
            var i: usize = 0;
            while (i < m) : (i += 1) {
                var j: usize = 0;
                while (j < n) : (j += 1) {
                    var s: Real = 0;
                    var q: usize = 0;
                    while (q < k) : (q += 1) {
                        s = @mulAdd(Real, a[i * lda + q], b[j * ldb + q], s);
                    }
                    const idx = i * ldc + j;
                    c[idx] = if (beta == 0) alpha * s else @mulAdd(Real, alpha, s, beta * c[idx]);
                }
            }
        }

        /// Lower triangle of `C <- alpha·A·Aᵀ + beta·C` scalar reference.
        pub fn syrkLowerScalar(
            c: []Real,
            ldc: usize,
            a: []const Real,
            lda: usize,
            n: usize,
            k: usize,
            alpha: Real,
            beta: Real,
        ) Error!void {
            try checkOperand(c.len, n, ldc, n);
            try checkOperand(a.len, n, lda, k);
            var i: usize = 0;
            while (i < n) : (i += 1) {
                var j: usize = 0;
                while (j <= i) : (j += 1) {
                    var s: Real = 0;
                    var q: usize = 0;
                    while (q < k) : (q += 1) {
                        s = @mulAdd(Real, a[i * lda + q], a[j * lda + q], s);
                    }
                    const idx = i * ldc + j;
                    c[idx] = if (beta == 0) alpha * s else @mulAdd(Real, alpha, s, beta * c[idx]);
                }
            }
        }

        /// Solve `L·X = alpha·B` with a plain forward substitution.
        pub fn trsmLowerScalar(
            l: []const Real,
            ldl: usize,
            x: []Real,
            ldx: usize,
            n: usize,
            nrhs: usize,
            alpha: Real,
        ) Error!void {
            try checkOperand(l.len, n, ldl, n);
            try checkOperand(x.len, n, ldx, nrhs);
            var i: usize = 0;
            while (i < n) : (i += 1) {
                const bi = x.ptr + i * ldx;
                var j: usize = 0;
                while (j < i) : (j += 1) {
                    const lij = l[i * ldl + j];
                    const bj = x.ptr + j * ldx;
                    var c: usize = 0;
                    while (c < nrhs) : (c += 1) bi[c] = @mulAdd(Real, -lij, bj[c], bi[c]);
                }
                if (alpha != 1) {
                    var c: usize = 0;
                    while (c < nrhs) : (c += 1) bi[c] = alpha * bi[c];
                }
                const inv = 1 / l[i * ldl + i];
                var c: usize = 0;
                while (c < nrhs) : (c += 1) bi[c] *= inv;
            }
        }

        /// Solve `U·X = alpha·B` with a plain back substitution.
        pub fn trsmUpperScalar(
            u: []const Real,
            ldu: usize,
            x: []Real,
            ldx: usize,
            n: usize,
            nrhs: usize,
            alpha: Real,
        ) Error!void {
            try checkOperand(u.len, n, ldu, n);
            try checkOperand(x.len, n, ldx, nrhs);
            var i: usize = n;
            while (i > 0) {
                i -= 1;
                const bi = x.ptr + i * ldx;
                var j: usize = i + 1;
                while (j < n) : (j += 1) {
                    const uij = u[i * ldu + j];
                    const bj = x.ptr + j * ldx;
                    var c: usize = 0;
                    while (c < nrhs) : (c += 1) bi[c] = @mulAdd(Real, -uij, bj[c], bi[c]);
                }
                if (alpha != 1) {
                    var c: usize = 0;
                    while (c < nrhs) : (c += 1) bi[c] = alpha * bi[c];
                }
                const inv = 1 / u[i * ldu + i];
                var c: usize = 0;
                while (c < nrhs) : (c += 1) bi[c] *= inv;
            }
        }

        /// Unblocked Cholesky of the lower triangle (scalar reference; the
        /// same column-oriented rule as `potf2` for the whole matrix).
        pub fn potrfScalar(a: []Real, lda: usize, n: usize) Error!void {
            try checkOperand(a.len, n, lda, n);
            try potf2(a.ptr, lda, 0, n);
        }

        // ==CHUNK5==
    };
}

// ======================================================================
// Unit tests (file scope, so `zig test src/blas3.zig` collects them for
// both instantiations).
// ======================================================================

const B64 = f64blas;
const B32 = f32blas;

fn fillSeq(comptime T: type, a: []T, seed: u64) void {
    var s = seed;
    for (a) |*v| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const u = @as(f64, @floatFromInt((s >> 11) & ((@as(u64, 1) << 53) - 1))) / 9007199254740992.0;
        v.* = @floatCast(u - 0.5);
    }
}

fn maxAbs(comptime T: type, a: []const T) T {
    var m: T = 0;
    for (a) |v| m = @max(m, @abs(v));
    return m;
}

fn maxAbsDiff(comptime T: type, a: []const T, b: []const T) T {
    var m: T = 0;
    for (a, b) |x, y| m = @max(m, @abs(x - y));
    return m;
}

fn testGemm(comptime Real: type, comptime tol: Real) !void {
    const B = Blas3(Real);
    const alloc = std.testing.allocator;
    const sizes = [_][3]usize{
        .{ 1, 1, 1 },    .{ 3, 4, 5 },       .{ 8, 4, 9 },     .{ 15, 16, 17 },
        .{ 63, 65, 64 }, .{ 120, 127, 129 }, .{ 121, 8, 300 }, .{ 7, 255, 65 },
    };
    var ws = try B.Workspace.init(alloc, 4);
    defer ws.deinit();
    for (sizes) |dims| {
        const m = dims[0];
        const n = dims[1];
        const k = dims[2];
        const a = try alloc.alloc(Real, m * k);
        defer alloc.free(a);
        const b = try alloc.alloc(Real, k * n);
        defer alloc.free(b);
        const c0 = try alloc.alloc(Real, m * n);
        defer alloc.free(c0);
        const c1 = try alloc.alloc(Real, m * n);
        defer alloc.free(c1);
        const c2 = try alloc.alloc(Real, m * n);
        defer alloc.free(c2);
        const c3 = try alloc.alloc(Real, m * n);
        defer alloc.free(c3);
        fillSeq(Real, a, 0x1234 + m);
        fillSeq(Real, b, 0x5678 + n);
        fillSeq(Real, c0, 0x9ABC + k);
        @memcpy(c1, c0);
        @memcpy(c2, c0);
        @memcpy(c3, c0);
        const alpha: Real = 0.75;
        const beta: Real = if (m % 2 == 0) @as(Real, 1.25) else @as(Real, 0);
        try B.gemmNn(&ws, c1, n, a, k, b, n, m, n, k, alpha, beta, 1, B.min_panel_default);
        try B.gemmNnScalar(c2, n, a, k, b, n, m, n, k, alpha, beta);
        const d = maxAbsDiff(Real, c1, c2);
        const den = @max(maxAbs(Real, c2), 1e-3);
        try std.testing.expect(d / den <= tol);
        // Threaded path must be bitwise identical to the serial packed path.
        try B.gemmNn(&ws, c3, n, a, k, b, n, m, n, k, alpha, beta, 3, 0);
        try std.testing.expectEqualSlices(Real, c1, c3);
    }
    thread_pool.deinitAllForTest();
}

fn testGemmTn(comptime Real: type, comptime tol: Real) !void {
    const B = Blas3(Real);
    const alloc = std.testing.allocator;
    const sizes = [_][3]usize{ .{ 1, 1, 1 }, .{ 5, 3, 9 }, .{ 16, 17, 8 }, .{ 129, 65, 63 }, .{ 300, 121, 7 } };
    var ws = try B.Workspace.init(alloc, 2);
    defer ws.deinit();
    for (sizes) |dims| {
        const m = dims[0];
        const n = dims[1];
        const k = dims[2];
        const a = try alloc.alloc(Real, m * k);
        defer alloc.free(a);
        const b = try alloc.alloc(Real, n * k);
        defer alloc.free(b);
        const c1 = try alloc.alloc(Real, m * n);
        defer alloc.free(c1);
        const c2 = try alloc.alloc(Real, m * n);
        defer alloc.free(c2);
        fillSeq(Real, a, 0x1111 + m);
        fillSeq(Real, b, 0x2222 + n);
        fillSeq(Real, c1, 0x3333 + k);
        @memcpy(c2, c1);
        try B.gemmTn(&ws, c1, n, a, k, b, k, m, n, k, 1, 1, 1, 0);
        try B.gemmTnScalar(c2, n, a, k, b, k, m, n, k, 1, 1);
        const d = maxAbsDiff(Real, c1, c2);
        try std.testing.expect(d / @max(maxAbs(Real, c2), 1e-3) <= tol);
    }
}

fn testSyrk(comptime Real: type, comptime tol: Real) !void {
    const B = Blas3(Real);
    const alloc = std.testing.allocator;
    const dims = [_][2]usize{ .{ 1, 1 }, .{ 4, 7 }, .{ 63, 65 }, .{ 121, 129 }, .{ 257, 130 } };
    var ws = try B.Workspace.init(alloc, 2);
    defer ws.deinit();
    for (dims) |d| {
        const n = d[0];
        const k = d[1];
        const a = try alloc.alloc(Real, n * k);
        defer alloc.free(a);
        const c1 = try alloc.alloc(Real, n * n);
        defer alloc.free(c1);
        const c2 = try alloc.alloc(Real, n * n);
        defer alloc.free(c2);
        fillSeq(Real, a, 0x4444 + n);
        @memset(c1, 0);
        @memset(c2, @as(Real, 123));
        try B.syrkLower(&ws, c1, n, a, k, n, k, 1, 0, 1, 0);
        try B.syrkLowerScalar(c2, n, a, k, n, k, 1, 0);
        // Lower triangles agree; the upper triangle of c1 must stay untouched.
        var i: usize = 0;
        while (i < n) : (i += 1) {
            try std.testing.expectEqualSlices(Real, c2[i * n .. i * n + i + 1], c1[i * n .. i * n + i + 1]);
            var j: usize = i + 1;
            while (j < n) : (j += 1) {
                try std.testing.expectEqual(@as(Real, 0), c1[i * n + j]);
            }
        }
        _ = tol;
    }
}

fn testTrsm(comptime Real: type) !void {
    const B = Blas3(Real);
    const alloc = std.testing.allocator;
    const dims = [_][2]usize{ .{ 1, 1 }, .{ 4, 3 }, .{ 63, 64 }, .{ 128, 129 }, .{ 257, 5 } };
    var ws = try B.Workspace.init(alloc, 2);
    defer ws.deinit();
    for (dims) |d| {
        const n = d[0];
        const nrhs = d[1];
        const l = try alloc.alloc(Real, n * n);
        defer alloc.free(l);
        @memset(l, 0);
        const x0 = try alloc.alloc(Real, n * nrhs);
        defer alloc.free(x0);
        const x = try alloc.alloc(Real, n * nrhs);
        defer alloc.free(x);
        fillSeq(Real, x0, 0x5555 + n);
        @memcpy(x, x0);
        // Strictly diagonally dominant lower factor (well conditioned).
        var i: usize = 0;
        while (i < n) : (i += 1) {
            l[i * n + i] = 2;
            var j: usize = 0;
            while (j < i) : (j += 1) l[i * n + j] = 0.05;
        }
        try B.trsmLower(&ws, l, n, x, nrhs, n, nrhs, 1, 1, 0);
        // Residual: L·X - B.
        const r = try alloc.alloc(Real, n * nrhs);
        defer alloc.free(r);
        try B.gemmNnScalar(r, nrhs, l, n, x, nrhs, n, nrhs, n, 1, 0);
        var c: usize = 0;
        while (c < nrhs) : (c += 1) {
            i = 0;
            while (i < n) : (i += 1) r[i * nrhs + c] -= x0[i * nrhs + c];
        }
        const tol: Real = if (Real == f32) 1e-4 else 1e-12;
        try std.testing.expect(maxAbs(Real, r) / @max(maxAbs(Real, x0), 1e-3) <= tol);
        // Upper solve: use the transpose pattern with an upper factor.
        const u = try alloc.alloc(Real, n * n);
        defer alloc.free(u);
        @memset(u, 0);
        i = 0;
        while (i < n) : (i += 1) {
            u[i * n + i] = 2;
            var j: usize = i + 1;
            while (j < n) : (j += 1) u[i * n + j] = 0.05;
        }
        @memcpy(x, x0);
        try B.trsmUpper(&ws, u, n, x, nrhs, n, nrhs, 1, 1, 0);
        try B.gemmNnScalar(r, nrhs, u, n, x, nrhs, n, nrhs, n, 1, 0);
        c = 0;
        while (c < nrhs) : (c += 1) {
            i = 0;
            while (i < n) : (i += 1) r[i * nrhs + c] -= x0[i * nrhs + c];
        }
        try std.testing.expect(maxAbs(Real, r) / @max(maxAbs(Real, x0), 1e-3) <= tol);
    }
}

fn testPotrf(comptime Real: type, comptime tol: Real) !void {
    const B = Blas3(Real);
    const alloc = std.testing.allocator;
    const sizes = [_]usize{ 1, 3, 8, 63, 64, 65, 129, 200 };
    var ws = try B.Workspace.init(alloc, 2);
    defer ws.deinit();
    for (sizes) |n| {
        const m0 = try alloc.alloc(Real, n * n);
        defer alloc.free(m0);
        const a_orig = try alloc.alloc(Real, n * n);
        defer alloc.free(a_orig);
        const a = try alloc.alloc(Real, n * n);
        defer alloc.free(a);
        fillSeq(Real, m0, 0x6666 + n);
        // A = M·Mᵀ + n·I, symmetric positive definite.
        var i: usize = 0;
        while (i < n) : (i += 1) {
            var j: usize = 0;
            while (j < n) : (j += 1) {
                var s: Real = 0;
                var q: usize = 0;
                while (q < n) : (q += 1) s = @mulAdd(Real, m0[i * n + q], m0[j * n + q], s);
                a_orig[i * n + j] = if (i == j) s + @as(Real, @floatFromInt(n)) else s;
            }
        }
        @memcpy(a, a_orig);
        try B.potrfBlocked(&ws, a, n, n, 1, 0);
        // Residual ||A - L·Lᵀ|| / ||A|| on the lower triangle.
        const big: Real = if (Real == f32) 1e-5 else 1e-14;
        var num: Real = 0;
        var den: Real = 0;
        i = 0;
        while (i < n) : (i += 1) {
            var j: usize = 0;
            while (j <= i) : (j += 1) {
                var s: Real = 0;
                var q: usize = 0;
                while (q <= j) : (q += 1) s = @mulAdd(Real, a[i * n + q], a[j * n + q], s);
                num = @max(num, @abs(s - a_orig[i * n + j]));
                den = @max(den, @abs(a_orig[i * n + j]));
            }
        }
        try std.testing.expect(num / @max(den, 1e-3) <= big);
        _ = tol;
        if (n >= 8) {
            // Non-PD matrix must be rejected (negative pivot on the diagonal).
            const bad = try alloc.alloc(Real, n * n);
            defer alloc.free(bad);
            fillSeq(Real, bad, 0x7777 + n);
            var q: usize = 0;
            while (q < n) : (q += 1) bad[q * n + q] = 0;
            try std.testing.expectError(error.NotPositiveDefinite, B.potrfBlocked(&ws, bad, n, n, 1, 0));
        }
    }
}

fn testMicroTile(comptime Real: type) !void {
    const B = Blas3(Real);
    var a: [B.mr * 16]Real = undefined;
    var b: [16 * B.nr]Real = undefined;
    var c1: [B.mr * B.nr]Real = @splat(0);
    var c2: [B.mr * B.nr]Real = @splat(0);
    fillSeq(Real, &a, 1);
    fillSeq(Real, &b, 2);
    B.microTile(16, &a, &b, &c1, B.nr);
    B.microTileScalar(16, &a, &b, &c2, B.nr);
    for (&c1, c2) |x, y| try std.testing.expectEqual(y, x);
}

test "blas3 f64 gemm/gemmTn/syrk/trsm/potrf" {
    try testGemm(f64, 1e-13);
    try testGemmTn(f64, 1e-13);
    try testSyrk(f64, 1e-13);
    try testTrsm(f64);
    try testPotrf(f64, 1e-12);
    try testMicroTile(f64);
    thread_pool.deinitAllForTest();
}

test "blas3 f32 gemm/gemmTn/syrk/trsm/potrf" {
    try testGemm(f32, 1e-5);
    try testGemmTn(f32, 1e-5);
    try testSyrk(f32, 1e-5);
    try testTrsm(f32);
    try testPotrf(f32, 1e-4);
    try testMicroTile(f32);
    thread_pool.deinitAllForTest();
}

test "blas3 dimension errors" {
    const B = f64blas;
    const alloc = std.testing.allocator;
    var ws = try B.Workspace.init(alloc, 1);
    defer ws.deinit();
    var a: [4]f64 = @splat(0);
    var b: [4]f64 = @splat(0);
    var c: [4]f64 = @splat(0);
    try std.testing.expectError(error.DimensionMismatch, B.gemmNn(&ws, &c, 4, &a, 2, &b, 2, 3, 3, 3, 1, 0, 1, 0));
    try std.testing.expectError(error.DimensionMismatch, B.gemmNn(&ws, &c, 2, &a, 4, &b, 2, 2, 2, 2, 1, 0, 1, 0));
    try std.testing.expectError(error.DimensionMismatch, B.trsmLower(&ws, &a, 3, &c, 2, 2, 2, 1, 1, 0));
    try std.testing.expectError(error.DimensionMismatch, B.syrkLower(&ws, &c, 2, &a, 3, 2, 2, 1, 0, 1, 0));
    // k = 0 and alpha = 0 still scale C.
    try B.gemmNn(&ws, &c, 2, &a, 2, &b, 2, 2, 2, 0, 1, 0, 1, 0);
    for (c) |v| try std.testing.expectEqual(@as(f64, 0), v);
}

pub const f64blas = Blas3(f64);
pub const f32blas = Blas3(f32);
