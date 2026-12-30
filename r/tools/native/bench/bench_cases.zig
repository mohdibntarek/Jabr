//! Case-driven Zig BLAS-3 benchmark, used by `benchmark/compare/compare.jl`
//! to compare Jabr's Zig kernels with other libraries under one protocol.
//!
//! Usage:
//!   bench_cases [--min-ms=N] [--rounds=N] op:type:threads:m:n:k ...
//!
//! Cases (row-major, alpha = 1, beta = 0):
//!   gemm_nn:T:t:m:n:k     C(m×n) = A(m×k)·B(k×n)
//!   gemm_nt:T:t:m:n:k     C(m×n) = A(m×k)·B(n×k)ᵀ
//!   syrk_lower:T:t:n:n:k  lower(C(n×n)) = A(n×k)·Aᵀ
//!   trsm_lower:T:t:n:r:0  X(n×r) = L⁻¹·B   (in place)
//!   trsm_upper:T:t:n:r:0  X(n×r) = U⁻¹·B   (in place)
//! with T in {f64, f32}.
//!
//! Protocol (shared with the other adapters): one warm-up call, a sampled
//! accuracy check, then `rounds` timed samples of `reps` back-to-back calls,
//! `reps` calibrated (by doubling) so a sample takes about `min-ms` (capped at 64 for TRSM,
//! whose in-place input is restored before each sample, outside the timer).
//!
//! Emits TSV: op type threads m n k reps min_ms median_ms max_rel_err

const std = @import("std");
const builtin = @import("builtin");
const jabr = @import("jabr");

const alloc = std.heap.page_allocator;
var g_io: std.Io = undefined;

const max_rounds = 64;

const Op = enum { gemm_nn, gemm_nt, syrk_lower, trsm_lower, trsm_upper };

fn now() std.Io.Clock.Timestamp {
    return std.Io.Clock.Timestamp.now(g_io, .awake);
}

fn elapsedMs(t0: std.Io.Clock.Timestamp, t1: std.Io.Clock.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(t1).raw.nanoseconds)) * 1e-6;
}

fn emit(comptime fmt: []const u8, args: anytype) !void {
    var buf: [512]u8 = undefined;
    const s = try std.fmt.bufPrint(&buf, fmt, args);
    try std.Io.File.stdout().writeStreamingAll(g_io, s);
}

const Lcg = struct {
    s: u64,
    fn next(self: *Lcg) f64 {
        self.s = self.s *% 6364136223846793005 +% 1442695040888963407;
        return @as(f64, @floatFromInt(self.s >> 11)) / 9007199254740992.0; // [0, 1)
    }
    fn below(self: *Lcg, n: usize) usize {
        return @min(n - 1, @as(usize, @intFromFloat(self.next() * @as(f64, @floatFromInt(n)))));
    }
};

/// Uniform values in [-0.5, 0.5).
fn fill(comptime T: type, a: []T, seed: u64) void {
    var r = Lcg{ .s = seed };
    for (a) |*v| v.* = @floatCast(r.next() - 0.5);
}

/// Triangular n×n matrix: diagonal in [1, 2), off-diagonal in [-0.5, 0.5)/n.
fn fillTriangular(comptime T: type, a: []T, n: usize, lower: bool, seed: u64) void {
    var r = Lcg{ .s = seed };
    const nf: f64 = @floatFromInt(n);
    for (0..n) |i| for (0..n) |j| {
        const keep = if (lower) j <= i else j >= i;
        a[i * n + j] = if (i == j) @floatCast(1.0 + r.next()) else if (keep) @floatCast((r.next() - 0.5) / nf) else 0;
    };
}

fn Case(comptime T: type) type {
    return struct {
        const B3 = jabr.Blas3(T);
        op: Op,
        t: usize,
        m: usize,
        n: usize,
        k: usize,
        a: []T = &.{},
        b: []T = &.{},
        c: []T = &.{},
        x0: []T = &.{},

        fn setup(self: *@This()) !void {
            switch (self.op) {
                .gemm_nn, .gemm_nt => {
                    self.a = try alloc.alloc(T, self.m * self.k);
                    self.b = try alloc.alloc(T, self.k * self.n);
                    self.c = try alloc.alloc(T, self.m * self.n);
                    fill(T, self.a, 1);
                    fill(T, self.b, 2);
                    @memset(self.c, 0);
                },
                .syrk_lower => {
                    self.a = try alloc.alloc(T, self.n * self.k);
                    self.c = try alloc.alloc(T, self.n * self.n);
                    fill(T, self.a, 3);
                    @memset(self.c, 0);
                },
                .trsm_lower, .trsm_upper => {
                    // m = triangle size, n = right-hand sides.
                    self.a = try alloc.alloc(T, self.m * self.m);
                    self.x0 = try alloc.alloc(T, self.m * self.n);
                    self.c = try alloc.alloc(T, self.m * self.n);
                    fillTriangular(T, self.a, self.m, self.op == .trsm_lower, 4);
                    fill(T, self.x0, 5);
                    @memcpy(self.c, self.x0);
                },
            }
        }

        fn deinit(self: *@This()) void {
            for ([_][]T{ self.a, self.b, self.c, self.x0 }) |s| if (s.len > 0) alloc.free(s);
        }

        fn restore(self: *@This()) void {
            if (self.x0.len > 0) @memcpy(self.c, self.x0);
        }

        fn call(self: *@This(), ws: *B3.Workspace) !void {
            const m = self.m;
            const n = self.n;
            const k = self.k;
            switch (self.op) {
                .gemm_nn => try B3.gemmNn(ws, self.c.ptr, n, self.a.ptr, k, self.b.ptr, n, m, n, k, 1, 0, self.t),
                .gemm_nt => try B3.gemmNt(ws, self.c.ptr, n, self.a.ptr, k, self.b.ptr, k, m, n, k, 1, 0, self.t),
                .syrk_lower => try B3.syrkLower(ws, self.c.ptr, n, self.a.ptr, k, n, k, 1, 0, self.t),
                .trsm_lower => try B3.trsmLower(ws, self.a.ptr, m, self.c.ptr, n, m, n, 1, self.t),
                .trsm_upper => try B3.trsmUpper(ws, self.a.ptr, m, self.c.ptr, n, m, n, 1, self.t),
            }
        }

        /// Max relative error over 64 sampled entries, each computed in f64
        /// and scaled by the sum of absolute products (a backward-error-style
        /// bound that is independent of cancellation).
        fn check(self: *@This()) f64 {
            var r = Lcg{ .s = 99 };
            var worst: f64 = 0;
            const m = self.m;
            const n = self.n;
            const k = self.k;
            for (0..64) |_| {
                var ref: f64 = 0;
                var scale: f64 = 0;
                var got: f64 = 0;
                switch (self.op) {
                    .gemm_nn, .gemm_nt => {
                        const i = r.below(m);
                        const j = r.below(n);
                        for (0..k) |p| {
                            const bv: f64 = if (self.op == .gemm_nn) self.b[p * n + j] else self.b[j * k + p];
                            const prod = @as(f64, self.a[i * k + p]) * bv;
                            ref += prod;
                            scale += @abs(prod);
                        }
                        got = self.c[i * n + j];
                    },
                    .syrk_lower => {
                        const i = r.below(n);
                        const j = r.below(i + 1);
                        for (0..k) |p| {
                            const prod = @as(f64, self.a[i * k + p]) * self.a[j * k + p];
                            ref += prod;
                            scale += @abs(prod);
                        }
                        got = self.c[i * n + j];
                    },
                    .trsm_lower, .trsm_upper => {
                        // Residual of row i, column c of T·X = B.
                        const i = r.below(m);
                        const c = r.below(n);
                        const lo = if (self.op == .trsm_lower) 0 else i;
                        const hi = if (self.op == .trsm_lower) i + 1 else m;
                        for (lo..hi) |j| {
                            const prod = @as(f64, self.a[i * m + j]) * self.c[j * n + c];
                            got += prod;
                            scale += @abs(prod);
                        }
                        ref = self.x0[i * n + c];
                        scale += @abs(ref);
                    },
                }
                const err = @abs(got - ref) / @max(scale, std.math.floatMin(f64));
                worst = @max(worst, if (std.math.isNan(err)) std.math.inf(f64) else err);
            }
            return worst;
        }
    };
}

/// Mean time per call (ms) over `reps` back-to-back calls, after restoring
/// in-place inputs outside the timer.
fn sample(comptime C: type, cs: *C, ws: *C.B3.Workspace, reps: usize) !f64 {
    cs.restore();
    const s0 = now();
    for (0..reps) |_| try cs.call(ws);
    return elapsedMs(s0, now()) / @as(f64, @floatFromInt(reps));
}

fn runCase(comptime T: type, tag: []const u8, op: Op, t: usize, m: usize, n: usize, k: usize, min_ms: f64, rounds: usize) !void {
    const C = Case(T);
    var ws = try C.B3.Workspace.init(alloc, g_io, t);
    defer ws.deinit();
    if (ws.ensureWorkers(t) < t) return error.ThreadSpawnFailed;
    var cs = C{ .op = op, .t = t, .m = m, .n = n, .k = k };
    try cs.setup();
    defer cs.deinit();

    // Warm-up call on fresh inputs, then check its result.
    try cs.call(&ws);
    const err = cs.check();

    // Calibration: double reps until a sample takes at least min_ms/2.
    const cap: usize = if (op == .trsm_lower or op == .trsm_upper) 64 else 1_000_000;
    var reps: usize = 1;
    var one = try sample(C, &cs, &ws, reps);
    while (one * @as(f64, @floatFromInt(reps)) < min_ms / 2 and reps < cap) {
        reps = @min(2 * reps, cap);
        one = try sample(C, &cs, &ws, reps);
    }
    reps = @intFromFloat(@min(@as(f64, @floatFromInt(cap)), @max(1.0, @ceil(min_ms / @max(one, 1e-9)))));

    var samples: [max_rounds]f64 = undefined;
    for (samples[0..rounds]) |*s| s.* = try sample(C, &cs, &ws, reps);
    std.mem.sort(f64, samples[0..rounds], {}, std.sort.asc(f64));
    const median = if (rounds % 2 == 1) samples[rounds / 2] else 0.5 * (samples[rounds / 2 - 1] + samples[rounds / 2]);
    try emit("{s}\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.6}\t{d:.6}\t{e:.3}\n", .{
        @tagName(op), tag, t, m, n, k, reps, samples[0], median, err,
    });
}

fn parseUsize(s: []const u8, what: []const u8) !usize {
    return std.fmt.parseInt(usize, s, 10) catch {
        std.debug.print("bench_cases: invalid {s} '{s}'\n", .{ what, s });
        return error.InvalidArgument;
    };
}

pub fn main(init: std.process.Init) !void {
    g_io = init.io;
    var min_ms: f64 = 50;
    var rounds: usize = 5;
    var args = try init.minimal.args.iterateAllocator(init.gpa);
    defer args.deinit();
    _ = args.skip();
    var header = false;
    while (args.next()) |a| {
        if (std.mem.startsWith(u8, a, "--min-ms=")) {
            min_ms = std.fmt.parseFloat(f64, a["--min-ms=".len..]) catch return error.InvalidArgument;
            if (!(min_ms > 0)) return error.InvalidArgument;
            continue;
        }
        if (std.mem.startsWith(u8, a, "--rounds=")) {
            rounds = try parseUsize(a["--rounds=".len..], "--rounds");
            if (rounds == 0 or rounds > max_rounds) {
                std.debug.print("bench_cases: --rounds must be in 1..{d}\n", .{max_rounds});
                return error.InvalidArgument;
            }
            continue;
        }
        var it = std.mem.splitScalar(u8, a, ':');
        var f: [6][]const u8 = undefined;
        var nf: usize = 0;
        while (it.next()) |p| : (nf += 1) {
            if (nf == f.len) break;
            f[nf] = p;
        }
        if (nf != 6) {
            std.debug.print("bench_cases: expected op:type:threads:m:n:k, got '{s}'\n", .{a});
            return error.InvalidArgument;
        }
        const op = std.meta.stringToEnum(Op, f[0]) orelse {
            std.debug.print("bench_cases: unknown op '{s}'\n", .{f[0]});
            return error.InvalidArgument;
        };
        const t = try parseUsize(f[2], "threads");
        if (t == 0 or t > jabr.max_workers or (builtin.single_threaded and t > 1)) {
            std.debug.print("bench_cases: threads must be in 1..{d}\n", .{jabr.max_workers});
            return error.InvalidArgument;
        }
        const m = try parseUsize(f[3], "m");
        const n = try parseUsize(f[4], "n");
        const k = try parseUsize(f[5], "k");
        if (m == 0 or n == 0 or (k == 0 and op != .trsm_lower and op != .trsm_upper)) {
            std.debug.print("bench_cases: dimensions must be positive in '{s}'\n", .{a});
            return error.InvalidArgument;
        }
        if (!header) {
            try emit("op\ttype\tthreads\tm\tn\tk\treps\tmin_ms\tmedian_ms\tmax_rel_err\n", .{});
            header = true;
        }
        if (std.mem.eql(u8, f[1], "f64")) {
            try runCase(f64, "f64", op, t, m, n, k, min_ms, rounds);
        } else if (std.mem.eql(u8, f[1], "f32")) {
            try runCase(f32, "f32", op, t, m, n, k, min_ms, rounds);
        } else {
            std.debug.print("bench_cases: unknown type '{s}' (expected f64 or f32)\n", .{f[1]});
            return error.InvalidArgument;
        }
    }
}
