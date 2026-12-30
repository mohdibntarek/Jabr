//! Comptime CPU geometry/blocking model for the type-generic BLAS-3 kernels.
//!
//! The packed macro-kernels are parameterized by an architecture-derived
//! register tile (`mr`, `nr`), k-unroll, and cache blocks (`mc`, `kc`, `nc`).
//! Detection is entirely comptime so the generated microkernels stay
//! specialized and portable.

const std = @import("std");
const builtin = @import("builtin");

pub const Arch = enum {
    x86_avx512,
    x86_avx2_fma,
    x86_baseline,
    aarch64_neon,
    generic,

    pub fn lanesOf(comptime a: Arch, comptime R: type) usize {
        const bytes = @sizeOf(R);
        return switch (a) {
            .x86_avx512 => 64 / bytes,
            .x86_avx2_fma => 32 / bytes,
            .x86_baseline, .aarch64_neon, .generic => 16 / bytes,
        };
    }

    pub fn registerCount(comptime a: Arch) usize {
        return switch (a) {
            .x86_avx512 => 32,
            .x86_avx2_fma, .x86_baseline, .generic => 16,
            .aarch64_neon => 32,
        };
    }
};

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

pub const arch: Arch = detectArch();

pub const CacheInfo = struct {
    l1d: usize = 0,
    l2: usize = 0,
    l3: usize = 0,
    line: usize = 0,
};

pub const safe_caches = CacheInfo{ .l1d = 32 << 10, .l2 = 1 << 20, .l3 = 8 << 20, .line = 64 };

/// Per-family cache sizes. L3 values are the family's larger parts on
/// purpose: the packed-B panel is streamed, and measured GEMM throughput on
/// a smaller-L3 part (i5-1135G7, 8 MB) was 2-7% better with the larger NC.
fn fallbackCaches() CacheInfo {
    @setEvalBranchQuota(10_000);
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
    if (eq(u8, name, "rocketlake")) return .{ .l1d = 48 << 10, .l2 = 512 << 10, .l3 = 16 << 20, .line = 64 };
    // Client Skylake family (incl. Kaby/Coffee/Comet Lake, which LLVM/Zig
    // report as "skylake"): 256 KB L2.
    if (eq(u8, name, "skylake"))
        return .{ .l1d = 32 << 10, .l2 = 256 << 10, .l3 = 16 << 20, .line = 64 };
    // Server Skylake-SP / Cascade Lake / Cooper Lake: 1 MB L2 per core.
    if (eq(u8, name, "skylake_avx512") or eq(u8, name, "cascadelake") or eq(u8, name, "cooperlake"))
        return .{ .l1d = 32 << 10, .l2 = 1 << 20, .l3 = 32 << 20, .line = 64 };
    if (eq(u8, name, "icelake_server")) return .{ .l1d = 48 << 10, .l2 = 1280 << 10, .l3 = 48 << 20, .line = 64 };
    if (eq(u8, name, "sapphirerapids") or eq(u8, name, "emeraldrapids") or
        eq(u8, name, "graniterapids") or eq(u8, name, "graniterapids_d"))
        return .{ .l1d = 48 << 10, .l2 = 2 << 20, .l3 = 105 << 20, .line = 64 };
    if (eq(u8, name, "znver5")) return .{ .l1d = 48 << 10, .l2 = 1 << 20, .l3 = 32 << 20, .line = 64 };
    if (eq(u8, name, "znver4")) return .{ .l1d = 32 << 10, .l2 = 1 << 20, .l3 = 32 << 20, .line = 64 };
    if (eq(u8, name, "znver3")) return .{ .l1d = 32 << 10, .l2 = 512 << 10, .l3 = 32 << 20, .line = 64 };
    if (eq(u8, name, "znver2") or eq(u8, name, "znver1"))
        return .{ .l1d = 32 << 10, .l2 = 512 << 10, .l3 = 16 << 20, .line = 64 };
    if (eq(u8, name, "apple_m1") or eq(u8, name, "apple_m2") or
        eq(u8, name, "apple_m3") or eq(u8, name, "apple_m4"))
        return .{ .l1d = 128 << 10, .l2 = 12 << 20, .l3 = 0, .line = 128 };
    return safe_caches;
}

pub fn effectiveCaches(c: CacheInfo) CacheInfo {
    const fb = fallbackCaches();
    return .{
        .l1d = if (c.l1d != 0) c.l1d else if (fb.l1d != 0) fb.l1d else safe_caches.l1d,
        .l2 = if (c.l2 != 0) c.l2 else if (fb.l2 != 0) fb.l2 else safe_caches.l2,
        .l3 = if (c.l3 != 0) c.l3 else if (fb.l3 != 0) fb.l3 else safe_caches.l3,
        .line = if (c.line != 0) c.line else if (fb.line != 0) fb.line else safe_caches.line,
    };
}

pub fn caches() CacheInfo {
    return effectiveCaches(.{});
}

pub const Blocks = struct {
    lanes: usize,
    mr: usize,
    nr: usize,
    kunroll: usize,
    kc: usize,
    mc: usize,
    nc: usize,
    nb_trsm: usize,
    trsm_leaf: usize,
    trsm_rec_min: usize,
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

pub fn pickBlocks(comptime R: type, comptime a: Arch, comptime cache_in: CacheInfo) Blocks {
    return comptime blk: {
        const elem = @sizeOf(R);
        const c = effectiveCaches(cache_in);
        const lanes = a.lanesOf(R);
        const regs = a.registerCount();

        // Keep both the packed A micro-panel and packed B micro-panel hot in L1
        // while using at least 256 elements of K per panel block.  Smaller KC
        // also leaves enough L3 capacity for a wide NC panel (>= 2048 columns
        // on AVX2 hosts) so large GEMMs use a single N block and balanced
        // thread strips.
        const wide_f64 = (elem >= 8 and lanes == 8);
        const nrv: usize = if (wide_f64) 4 else if (elem >= 8) 3 else 2;
        var mr: usize = if (wide_f64) 6 else (regs - 4) / nrv;
        if (!wide_f64) {
            mr = @max(@as(usize, 2), alignDown(@as(usize, 2), mr));
            while (mr > 2 and mr * nrv + nrv + 1 > regs) mr -= 2;
        }
        const nr = nrv * lanes;

        const l1_budget = (c.l1d / 2) / ((mr + nr) * elem);
        var kc = alignDown(@as(usize, 256), @max(@as(usize, 256), l1_budget));
        kc = @min(kc, 512);
        kc = @max(@as(usize, 256), kc);

        const l2_budget = (c.l2 / 4) * 3;
        var mc = alignDown(mr, l2_budget / (kc * elem));
        mc = @max(mr, mc);

        var nc = c.l3 / 2;
        nc = alignDown(nr, nc / (kc * elem));
        nc = @max(nr, nc);
        // Keep the panel capacity reasonable on very large L3 hosts.
        nc = @min(nc, 4096);
        nc = alignDown(nr, nc);
        nc = @max(nr, nc);

        const nb_chol: usize = if (c.l2 >= 1 << 20) 64 else 32;
        // Match Julia's fixed NB_TRSM: shorter diagonal solves leave more of
        // the threaded solve in packed GEMM trailing updates (especially f32).
        const nb_trsm: usize = 64;
        const trsm_leaf = nb_chol;
        var rec_min = 4 * (c.l2 / (kc * elem));
        rec_min = alignUp(@as(usize, 256), rec_min);
        rec_min = std.math.clamp(rec_min, 1024, 4096);
        var min_panel = nextPow2(4 * c.l2 / elem + 1);
        min_panel = std.math.clamp(min_panel, 1 << 18, 1 << 23);

        if (mr < 2) @compileError("blas3_config: MR < 2");
        if (nr == 0 or nr % lanes != 0) @compileError("blas3_config: bad NR");
        if (mr * nrv + nrv + 1 > regs) @compileError("blas3_config: microkernel too wide");
        if (mr * kc * elem > c.l1d) @compileError("blas3_config: A micro-panel exceeds L1d");
        if (kc * nr * elem > c.l2) @compileError("blas3_config: B micro-panel exceeds L2");
        if (mc * kc * elem > c.l2) @compileError("blas3_config: A block exceeds L2");
        if (mc % mr != 0) @compileError("blas3_config: MC not multiple of MR");
        if (nc == 0 or nc % nr != 0) @compileError("blas3_config: NC not multiple of NR");

        break :blk .{
            .lanes = lanes,
            .mr = mr,
            .nr = nr,
            .kunroll = if (wide_f64) 8 else 4,
            .kc = kc,
            .mc = mc,
            .nc = nc,
            .nb_trsm = nb_trsm,
            .trsm_leaf = trsm_leaf,
            .trsm_rec_min = rec_min,
            .min_panel = min_panel,
        };
    };
}

test "blas3_config model invariants" {
    const cases = [_]CacheInfo{
        .{ .l1d = 32 << 10, .l2 = 256 << 10, .l3 = 8 << 20, .line = 64 },
        .{ .l1d = 48 << 10, .l2 = 1280 << 10, .l3 = 30 << 20, .line = 64 },
        .{ .l1d = 64 << 10, .l2 = 1 << 20, .l3 = 32 << 20, .line = 64 },
        .{},
    };
    const arches = [_]Arch{ .x86_avx512, .x86_avx2_fma, .x86_baseline, .aarch64_neon, .generic };
    inline for (.{ f64, f32 }) |R| {
        inline for (arches) |a| {
            inline for (cases) |cin| {
                const b = pickBlocks(R, a, cin);
                const c = effectiveCaches(cin);
                try std.testing.expect(b.lanes >= 1);
                try std.testing.expect(b.mr >= 2);
                try std.testing.expect(b.nr % b.lanes == 0);
                try std.testing.expect(b.kc >= 256 and b.kc % 256 == 0);
                try std.testing.expect(b.mc % b.mr == 0 and b.mc >= b.mr);
                try std.testing.expect(b.nc % b.nr == 0 and b.nc >= b.nr);
                try std.testing.expect(b.mr * b.kc * @sizeOf(R) <= c.l1d);
                try std.testing.expect(b.mc * b.kc * @sizeOf(R) <= c.l2);
                try std.testing.expect(b.kc * b.nr * @sizeOf(R) <= c.l2);
                try std.testing.expect(b.trsm_rec_min >= 1024 and b.trsm_rec_min <= 4096);
                try std.testing.expect(b.min_panel >= 1 << 18 and b.min_panel <= 1 << 23);
                try std.testing.expect(b.kunroll >= 4);
            }
        }
    }
}
