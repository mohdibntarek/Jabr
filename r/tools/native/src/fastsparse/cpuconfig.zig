//! Compile-time CPU architecture and cache-size detection, and the
//! BLIS/Goto-style blocking model derived from them.
//!
//! The targeted `blas3.zig` kernels need machine-specific hyper-parameters:
//! the microkernel register tile (`MR`/`NR`), the packed-panel block sizes
//! (`MC`/`KC`/`NC`), the panel widths of the blocked factorizations and the
//! work gates of the thread partition. This module derives all of them at
//! comptime from
//!
//!   * `Arch` — detected from `builtin.cpu` (AVX-512 → AVX2+FMA → baseline,
//!     NEON, generic) with its vector-lane count per element width;
//!   * `CacheInfo` — L1d/L2/L3/cache-line bytes. Populated by the
//!     configure-time sysfs probe in `build.zig` (Linux), with a comptime
//!     fallback table keyed by `builtin.cpu.model` and documented safe
//!     defaults when the model is unknown;
//!   * optional build-option overrides `-Dblas_mc/-Dblas_nc/-Dblas_kc`
//!     (0 = auto).
//!
//! ## Blocking model
//!
//! The model follows the BLIS/Goto five-loop parameterization: the packed A
//! micro-panel (`MR×KC`) stays L1-resident, the packed A block (`MC×KC`)
//! stays L2-resident, and the packed B panel (`KC×NC`) streams from L3.
//! `MR`/`NR` are picked from the register budget by a load-model score
//! (FMAs per load µop) with a calibration for the number of vector columns
//! per tile; the constant factors in each formula are documented at the
//! definition and were calibrated against the measured AVX2 winners in
//! `BLAS3.md` (f64 `4×12`, f32 `6×16`). Every derived value is checked by
//! `comptime` assertions, and `cpuconfig_test` blocks exercise the model on
//! synthetic cache configurations.
//!
//! Clean-room: the structure is from the Goto/BLIS papers named in
//! `BLAS3.md`; no copyleft source was consulted.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options.zig");

// ---------------------------------------------------------------------------
// Architecture detection
// ---------------------------------------------------------------------------

pub const Arch = enum {
    x86_avx512,
    x86_avx2_fma,
    x86_baseline,
    aarch64_neon,
    generic,

    /// Vector lanes of one hardware register for element type `R`.
    /// x86: 64 B (AVX-512), 32 B (AVX2), 16 B (SSE baseline); AArch64 NEON
    /// and the generic fallback are 16 B.
    pub fn lanesOf(comptime a: Arch, comptime R: type) usize {
        const bytes = @sizeOf(R);
        return switch (a) {
            .x86_avx512 => 64 / bytes,
            .x86_avx2_fma => 32 / bytes,
            .x86_baseline, .aarch64_neon, .generic => 16 / bytes,
        };
    }

    /// Architectural SIMD register count (used for the accumulator budget).
    pub fn registerCount(comptime a: Arch) usize {
        return switch (a) {
            .x86_avx512 => 32,
            .x86_avx2_fma, .x86_baseline, .generic => 16,
            .aarch64_neon => 32,
        };
    }
};

/// Detect the compilation target's SIMD class from `builtin.cpu`.
pub fn detectArch() Arch {
    const cpu = builtin.cpu;
    return switch (cpu.arch) {
        .x86_64, .x86 => blk: {
            const has = std.Target.x86.featureSetHas;
            if (has(cpu.features, .avx512f)) break :blk .x86_avx512;
            if (has(cpu.features, .avx2) and has(cpu.features, .fma)) break :blk .x86_avx2_fma;
            break :blk .x86_baseline;
        },
        .aarch64, .aarch64_be => blk: {
            if (std.Target.aarch64.featureSetHas(cpu.features, .neon)) break :blk .aarch64_neon;
            break :blk .generic;
        },
        else => .generic,
    };
}

/// Comptime-selected architecture of this compilation.
pub const arch: Arch = detectArch();

// ---------------------------------------------------------------------------
// Cache sizes
// ---------------------------------------------------------------------------

/// Data-cache geometry in bytes (`0` = unknown; the line size is also bytes).
pub const CacheInfo = struct {
    l1d: usize = 0,
    l2: usize = 0,
    l3: usize = 0,
    line: usize = 0,
};

/// Conservative values used when neither the configure-time probe nor the
/// model fallback know the machine (a small 2-core-class laptop/VM).
pub const safe_caches = CacheInfo{ .l1d = 32 << 10, .l2 = 1 << 20, .l3 = 8 << 20, .line = 64 };

/// Approximate cache geometries for known CPU models, used only when the
/// configure-time probe returns nothing (non-Linux host, cross-compilation
/// or an unreadable sysfs). Values are documented approximations from the
/// vendor's published cache sizes for the representative SKUs of each
/// family; they are never preferred over the probe.
fn fallbackCaches() CacheInfo {
    const name = builtin.cpu.model.name;
    const eq = std.mem.eql;
    if (eq(u8, name, "arrowlake_s")) return .{ .l1d = 48 << 10, .l2 = 3 << 20, .l3 = 36 << 20, .line = 64 };
    if (eq(u8, name, "arrowlake")) return .{ .l1d = 48 << 10, .l2 = 2 << 20, .l3 = 30 << 20, .line = 64 };
    if (eq(u8, name, "lunarlake")) return .{ .l1d = 48 << 10, .l2 = 2560 << 10, .l3 = 24 << 20, .line = 64 };
    if (eq(u8, name, "meteorlake")) return .{ .l1d = 48 << 10, .l2 = 2 << 20, .l3 = 24 << 20, .line = 64 };
    if (eq(u8, name, "raptorlake")) return .{ .l1d = 48 << 10, .l2 = 2 << 20, .l3 = 36 << 20, .line = 64 };
    if (eq(u8, name, "alderlake")) return .{ .l1d = 48 << 10, .l2 = 1280 << 10, .l3 = 30 << 20, .line = 64 };
    if (eq(u8, name, "tigerlake")) return .{ .l1d = 48 << 10, .l2 = 1280 << 10, .l3 = 24 << 20, .line = 64 };
    if (eq(u8, name, "icelake_client")) return .{ .l1d = 48 << 10, .l2 = 512 << 10, .l3 = 8 << 20, .line = 64 };
    if (eq(u8, name, "skylake") or eq(u8, name, "skylake_avx512") or
        eq(u8, name, "cascadelake") or eq(u8, name, "coffeelake") or
        eq(u8, name, "kabylake") or eq(u8, name, "cometlake"))
        return .{ .l1d = 32 << 10, .l2 = 256 << 10, .l3 = 16 << 20, .line = 64 };
    if (eq(u8, name, "sapphirerapids") or eq(u8, name, "graniterapids") or
        eq(u8, name, "graniterapids_d"))
        return .{ .l1d = 48 << 10, .l2 = 2 << 20, .l3 = 105 << 20, .line = 64 };
    if (eq(u8, name, "znver4")) return .{ .l1d = 32 << 10, .l2 = 1 << 20, .l3 = 32 << 20, .line = 64 };
    if (eq(u8, name, "znver3")) return .{ .l1d = 32 << 10, .l2 = 512 << 10, .l3 = 32 << 20, .line = 64 };
    if (eq(u8, name, "znver2") or eq(u8, name, "znver1"))
        return .{ .l1d = 32 << 10, .l2 = 512 << 10, .l3 = 16 << 20, .line = 64 };
    if (eq(u8, name, "apple_m1") or eq(u8, name, "apple_m2") or
        eq(u8, name, "apple_m3") or eq(u8, name, "apple_m4"))
        return .{ .l1d = 128 << 10, .l2 = 12 << 20, .l3 = 0, .line = 128 };
    return safe_caches;
}

/// Fill the unknown fields of `c` from the model fallback, then from the
/// safe defaults.
pub fn effectiveCaches(c: CacheInfo) CacheInfo {
    const fb = fallbackCaches();
    return .{
        .l1d = if (c.l1d != 0) c.l1d else if (fb.l1d != 0) fb.l1d else safe_caches.l1d,
        .l2 = if (c.l2 != 0) c.l2 else if (fb.l2 != 0) fb.l2 else safe_caches.l2,
        .l3 = if (c.l3 != 0) c.l3 else if (fb.l3 != 0) fb.l3 else safe_caches.l3,
        .line = if (c.line != 0) c.line else if (fb.line != 0) fb.line else safe_caches.line,
    };
}

/// Cache geometry of this compilation: the configure-time probe values from
/// `build_options`, with the comptime fallback for unknown fields.
pub fn caches() CacheInfo {
    return effectiveCaches(.{
        .l1d = build_options.cache_l1d,
        .l2 = build_options.cache_l2,
        .l3 = build_options.cache_l3,
        .line = build_options.cache_line,
    });
}

// ---------------------------------------------------------------------------
// Blocking model
// ---------------------------------------------------------------------------

pub const Blocks = struct {
    /// Vector lanes of one register for the instantiated `Real`.
    lanes: usize,
    /// Microkernel register tile.
    mr: usize,
    nr: usize,
    /// k-unroll of the microkernel inner loop.
    kunroll: usize,
    /// Packed-panel cache blocking.
    kc: usize,
    mc: usize,
    nc: usize,
    /// Blocked Cholesky / triangular-solve panel widths.
    nb_chol: usize,
    nb_trsm: usize,
    trsm_leaf: usize,
    /// Size above which the triangular runs switch to the recursive split.
    trsm_rec_min: usize,
    potrf_rec_min: usize,
    /// Work gate (`m·n·k` units) below which macro-kernels stay serial.
    min_panel: usize,
};

inline fn alignDown(a: usize, x: usize) usize {
    return (x / a) * a;
}

inline fn alignUp(a: usize, x: usize) usize {
    return ((x + a - 1) / a) * a;
}

inline fn nextPow2(x: usize) usize {
    var v: usize = 1;
    while (v < x) v <<= 1;
    return v;
}

/// Derive the BLAS-3 blocking/hyper-parameters at comptime for element type
/// `R` on architecture `a` with cache sizes `cache_in` (unknown fields are
/// filled from the fallback table).
///
/// Model (all pure comptime; see the module doc for the rationale):
///
/// * **Microkernel** — `NRV` vector columns per tile, 3 for 8-byte elements
///   (a 96-byte B row) and 2 for 4-byte elements (a 64-byte B row); `MR` is
///   the remaining register budget per column rounded down to an even
///   number, so the tile uses `MR·NRV` accumulators + `NRV` B vectors + one
///   broadcast temp and fits the architectural register file. Calibrated on
///   AVX2 to f64 `4×12` / f32 `6×16` (the measured winners in `BLAS3.md`).
/// * **KC** — 256 k-steps per vector lane, capped so the packed A
///   micro-panel `MR×KC` fits L1d; multiple of 256.
/// * **MC** — the A block `MC×KC` fits L2; the budget is 75 % of L2 for
///   8-byte elements (the streaming B panel and C write-back need the
///   headroom) and 100 % for 4-byte elements; multiple of `MR`.
/// * **NC** — the B panel `KC×NC` is half of L3; multiple of `NR`.
/// * **Panels/thresholds** — `NB_CHOL` 64 when L2 ≥ 1 MiB else 32;
///   `NB_TRSM = 2·NB_CHOL`; recursive-solve threshold
///   `4·(L2 / (KC·sizeof(R)))` clamped to [1024, 4096]; thread gate
///   `4·L2/sizeof(R)` rounded up to a power of two, clamped to
///   [2^18, 2^23].
pub fn pickBlocks(comptime R: type, comptime a: Arch, comptime cache_in: CacheInfo) Blocks {
    return comptime blk: {
        const elem = @sizeOf(R);
        const c = effectiveCaches(cache_in);
        const lanes = a.lanesOf(R);
        const regs = a.registerCount();

        // Microkernel tile.
        // AVX-512 f64: 6x32 was measured fastest in the packed-microtile
        // harness (57.1 GFLOP/s vs 34.5 for the old 8x24, 32.1 for 14x16,
        // 34.9 for 5x40). The 6x32 tile uses 29 of 32 zmm registers and a
        // 1024-deep KC, keeping the A panel in L1 and the B panel in L2.
        const wide_f64 = (elem >= 8 and lanes == 8);
        const nrv: usize = if (wide_f64) 4 else if (elem >= 8) 3 else 2;
        var mr: usize = if (wide_f64) 6 else (regs - 4) / nrv;
        if (!wide_f64) {
            mr = @max(@as(usize, 2), alignDown(@as(usize, 2), mr));
            while (mr > 2 and mr * nrv + nrv + 1 > regs) mr -= 2;
        }
        const nr = nrv * lanes;

        // KC: 256 k-steps per lane, capped by the L1-resident A micro-panel.
        var kc: usize = 256 * lanes;
        const kc_l1 = c.l1d / (mr * elem);
        if (kc > kc_l1) kc = kc_l1;
        kc = alignDown(@as(usize, 256), kc);
        kc = @max(@as(usize, 256), kc);
        // 6x32/k8 packed GEMM peaks at 512 on the measured 48 KiB-L1 /
        // 1.25 MiB-L2 machine; 1024 overruns L1 for the A panel.
        if (wide_f64) kc = @min(kc, 512);

        // MC: L2 budget for the packed A block (75 % for 8-byte elements).
        const l2_budget = if (elem >= 8) (c.l2 / 4) * 3 else c.l2;
        var mc = alignDown(mr, l2_budget / (kc * elem));
        mc = @max(mr, mc);

        // NC: half of L3 for the packed B panel.
        var nc = c.l3 / 2;
        nc = alignDown(nr, nc / (kc * elem));
        nc = @max(nr, nc);

        // Blocked factorization panels and recursion thresholds.
        const nb_chol: usize = if (c.l2 >= 1 << 20) 64 else 32;
        const nb_trsm = 2 * nb_chol;
        const trsm_leaf = nb_chol;
        var rec_min = 4 * (c.l2 / (kc * elem));
        rec_min = alignUp(@as(usize, 256), rec_min);
        rec_min = std.math.clamp(rec_min, 1024, 4096);
        var min_panel = nextPow2(4 * c.l2 / elem + 1);
        min_panel = std.math.clamp(min_panel, 1 << 18, 1 << 23);

        // Invariants (fail compilation for a nonsensical machine model).
        if (mr < 2) @compileError("cpuconfig: MR < 2");
        if (nr == 0 or nr % lanes != 0) @compileError("cpuconfig: NR not a multiple of the vector width");
        if (mr * nrv + nrv + 1 > regs) @compileError("cpuconfig: microkernel does not fit the register file");
        if (mr * kc * elem > c.l1d) @compileError("cpuconfig: packed A micro-panel exceeds L1d");
        if (kc * nr * elem > c.l2) @compileError("cpuconfig: packed B micro-panel exceeds L2");
        if (mc * kc * elem > c.l2) @compileError("cpuconfig: packed A block exceeds L2");
        if (mc % mr != 0) @compileError("cpuconfig: MC not a multiple of MR");
        if (nc == 0 or nc % nr != 0) @compileError("cpuconfig: NC not a multiple of NR");

        break :blk .{
            .lanes = lanes,
            .mr = mr,
            .nr = nr,
            .kunroll = if (wide_f64) 8 else 4,
            .kc = kc,
            .mc = mc,
            .nc = nc,
            .nb_chol = nb_chol,
            .nb_trsm = nb_trsm,
            .trsm_leaf = trsm_leaf,
            .trsm_rec_min = rec_min,
            .potrf_rec_min = rec_min,
            .min_panel = min_panel,
        };
    };
}

/// Apply the `-Dblas_mc/-Dblas_nc/-Dblas_kc` build-option overrides
/// (`0` = keep the model value). `kc` is rounded up to the k-unroll.
pub fn applyOverrides(b: Blocks, mc_o: usize, nc_o: usize, kc_o: usize) Blocks {
    var r = b;
    if (mc_o != 0) r.mc = mc_o;
    if (nc_o != 0) r.nc = nc_o;
    if (kc_o != 0) r.kc = alignUp(r.kunroll, kc_o);
    return r;
}

/// `pickBlocks` with this build's overrides applied. This is what the
/// production kernels instantiate.
pub fn pickConfigured(comptime R: type, comptime a: Arch, comptime c: CacheInfo) Blocks {
    return applyOverrides(pickBlocks(R, a, c), build_options.blas_mc, build_options.blas_nc, build_options.blas_kc);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

test "arch/vector lanes and register counts are sane" {
    try testing.expectEqual(@as(usize, 8), Arch.x86_avx512.lanesOf(f64));
    try testing.expectEqual(@as(usize, 16), Arch.x86_avx512.lanesOf(f32));
    try testing.expectEqual(@as(usize, 4), Arch.x86_avx2_fma.lanesOf(f64));
    try testing.expectEqual(@as(usize, 8), Arch.x86_avx2_fma.lanesOf(f32));
    try testing.expectEqual(@as(usize, 2), Arch.x86_baseline.lanesOf(f64));
    try testing.expectEqual(@as(usize, 4), Arch.x86_baseline.lanesOf(f32));
    try testing.expectEqual(@as(usize, 2), Arch.aarch64_neon.lanesOf(f64));
    try testing.expectEqual(@as(usize, 4), Arch.generic.lanesOf(f32));
    try testing.expect(Arch.x86_avx512.registerCount() >= 16);
    try testing.expect(Arch.x86_avx2_fma.registerCount() == 16);
}

test "pickBlocks invariants on synthetic caches across arches/types" {
    const cache_cases = [_]CacheInfo{
        .{ .l1d = 32 << 10, .l2 = 256 << 10, .l3 = 8 << 20, .line = 64 },
        .{ .l1d = 48 << 10, .l2 = 3 << 20, .l3 = 36 << 20, .line = 64 },
        .{ .l1d = 64 << 10, .l2 = 1 << 20, .l3 = 32 << 20, .line = 64 },
        .{}, // unknown -> fallback/safe
    };
    const arches = [_]Arch{ .x86_avx512, .x86_avx2_fma, .x86_baseline, .aarch64_neon, .generic };
    inline for (.{ f64, f32 }) |R| {
        inline for (arches) |a| {
            inline for (cache_cases) |cin| {
                const b = pickBlocks(R, a, cin);
                const c = effectiveCaches(cin);
                try testing.expect(b.lanes >= 1);
                try testing.expect(b.mr >= 2);
                try testing.expect(b.nr % b.lanes == 0);
                try testing.expect(b.mr * (b.nr / b.lanes) + (b.nr / b.lanes) + 1 <= a.registerCount());
                try testing.expect(b.kc >= 256 and b.kc % 256 == 0);
                try testing.expect(b.mc % b.mr == 0 and b.mc >= b.mr);
                try testing.expect(b.nc % b.nr == 0 and b.nc >= b.nr);
                try testing.expect(b.mr * b.kc * @sizeOf(R) <= c.l1d);
                try testing.expect(b.kc * b.nr * @sizeOf(R) <= c.l2);
                try testing.expect(b.mc * b.kc * @sizeOf(R) <= c.l2);
                try testing.expect(b.nb_chol == 32 or b.nb_chol == 64);
                try testing.expectEqual(b.nb_chol * 2, b.nb_trsm);
                try testing.expectEqual(b.nb_chol, b.trsm_leaf);
                try testing.expect(b.trsm_rec_min >= 1024 and b.trsm_rec_min <= 4096);
                try testing.expect(b.trsm_rec_min == b.potrf_rec_min);
                try testing.expect(b.min_panel >= 1 << 18 and b.min_panel <= 1 << 23);
                try testing.expect((b.min_panel & (b.min_panel - 1)) == 0);
                try testing.expect(b.kunroll >= 2);
            }
        }
    }
}

test "AVX2 calibration reproduces the measured winners" {
    const host = CacheInfo{ .l1d = 48 << 10, .l2 = 3 << 20, .l3 = 36 << 20, .line = 64 };
    const b64 = pickBlocks(f64, .x86_avx2_fma, host);
    try testing.expectEqual(@as(usize, 4), b64.mr);
    try testing.expectEqual(@as(usize, 12), b64.nr);
    try testing.expectEqual(@as(usize, 1024), b64.kc);
    try testing.expectEqual(@as(usize, 288), b64.mc);
    try testing.expectEqual(@as(usize, 64), b64.nb_chol);
    try testing.expectEqual(@as(usize, 128), b64.nb_trsm);
    try testing.expectEqual(@as(usize, 1536), b64.trsm_rec_min);
    try testing.expectEqual(@as(usize, 1 << 21), b64.min_panel);

    const b32 = pickBlocks(f32, .x86_avx2_fma, host);
    try testing.expectEqual(@as(usize, 6), b32.mr);
    try testing.expectEqual(@as(usize, 16), b32.nr);
    try testing.expectEqual(@as(usize, 2048), b32.kc);
    try testing.expectEqual(@as(usize, 384), b32.mc);
}

test "build-option overrides replace model values deterministically" {
    const host = CacheInfo{ .l1d = 48 << 10, .l2 = 3 << 20, .l3 = 36 << 20, .line = 64 };
    const base = pickBlocks(f64, .x86_avx2_fma, host);
    const o = applyOverrides(base, 111, 222, 333);
    try testing.expectEqual(@as(usize, 111), o.mc);
    try testing.expectEqual(@as(usize, 222), o.nc);
    try testing.expect(o.kc >= 333 and o.kc % base.kunroll == 0);
    // Unchanged when all overrides are 0.
    try testing.expectEqual(base.mc, applyOverrides(base, 0, 0, 0).mc);
    try testing.expectEqual(base.nc, applyOverrides(base, 0, 0, 0).nc);
    try testing.expectEqual(base.kc, applyOverrides(base, 0, 0, 0).kc);
    // `pickConfigured` applies exactly this build's option values.
    const pc = pickConfigured(f64, .x86_avx2_fma, host);
    const want = applyOverrides(base, build_options.blas_mc, build_options.blas_nc, build_options.blas_kc);
    try testing.expectEqual(want.mc, pc.mc);
    try testing.expectEqual(want.nc, pc.nc);
    try testing.expectEqual(want.kc, pc.kc);
}
