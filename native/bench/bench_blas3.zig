//! Native Zig BLAS-3 benchmark (dependency-free).
//!
//! Emits TSV rows to stdout consumed by `benchmark/bench_blas3.jl`:
//!   op  type  threads  m  n  k  reps  ms  gflops

const std = @import("std");
const builtin = @import("builtin");
const jabr = @import("jabr");

const alloc = std.heap.page_allocator;

/// The process `Io` from `main`, used for timing, output, and the workspaces.
var g_io: std.Io = undefined;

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

fn fill(comptime T: type, a: []T, seed_in: u64) void {
    var s = seed_in;
    for (a) |*v| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const u = @as(f64, @floatFromInt((s >> 11) & ((@as(u64, 1) << 53) - 1))) / 9007199254740992.0;
        v.* = @floatCast((u - 0.5) * 0.2);
    }
}

fn fillLower(comptime T: type, a: []T, n: usize, seed_in: u64) void {
    fill(T, a, seed_in);
    for (0..n) |i| {
        a[i * n + i] += @floatCast(@as(f64, @floatFromInt(4 * n)));
        for ((i + 1)..n) |j| a[i * n + j] = 0;
    }
}

fn fillUpper(comptime T: type, a: []T, n: usize, seed_in: u64) void {
    fill(T, a, seed_in);
    for (0..n) |i| {
        a[i * n + i] += @floatCast(@as(f64, @floatFromInt(4 * n)));
        for (0..i) |j| a[i * n + j] = 0;
    }
}

fn repsFor(work: f64) usize {
    if (work >= 2e9) return 3;
    if (work >= 2e8) return 7;
    return 15;
}

fn benchType(
    comptime T: type,
    io: std.Io,
    tag: []const u8,
    threads: []const usize,
    full: bool,
) !void {
    const B = jabr.Blas3(T);
    var max_t: usize = 1;
    for (threads) |t| max_t = @max(max_t, t);
    var ws = try B.Workspace.init(alloc, io, max_t);
    defer ws.deinit();
    // Rows are labelled with the requested thread count, so make sure that
    // many workers really exist (thread creation can fail under OS limits).
    if (ws.ensureWorkers(max_t) < max_t) {
        std.debug.print("bench_blas3: could only start {d} of {d} worker threads\n", .{ ws.ensureWorkers(max_t), max_t });
        return error.ThreadSpawnFailed;
    }

    const gemm_sizes: []const usize = if (full)
        &.{ 128, 256, 512, 1024, 2048 }
    else
        &.{ 128, 256, 512 };
    for (gemm_sizes) |n| {
        const A = try alloc.alloc(T, n * n);
        defer alloc.free(A);
        const Bm = try alloc.alloc(T, n * n);
        defer alloc.free(Bm);
        const C = try alloc.alloc(T, n * n);
        defer alloc.free(C);
        fill(T, A, 1);
        fill(T, Bm, 2);
        @memset(C, 0);
        const work = 2.0 * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(n));
        const reps = repsFor(work);
        for (threads) |t| {
            var best: f64 = std.math.inf(f64);
            for (0..reps + 1) |r| {
                const t0 = now();
                try B.gemmNn(&ws, C.ptr, n, A.ptr, n, Bm.ptr, n, n, n, n, 1, 0, t);
                const dt = elapsedMs(t0, now());
                if (r > 0) best = @min(best, dt);
            }
            try emit("gemm_nn\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.4}\t{d:.2}\n", .{
                tag, t, n, n, n, reps, best, work / (best * 1e6),
            });
        }
    }

    // SYRK lower
    const syrk_cases = [_][2]usize{ .{ 256, 128 }, .{ 512, 256 } };
    for (syrk_cases) |c| {
        const n = c[0];
        const k = c[1];
        const A = try alloc.alloc(T, n * k);
        defer alloc.free(A);
        const C = try alloc.alloc(T, n * n);
        defer alloc.free(C);
        fill(T, A, 3);
        @memset(C, 0);
        const work = @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(k));
        const reps = repsFor(work);
        for (threads) |t| {
            var best: f64 = std.math.inf(f64);
            for (0..reps + 1) |r| {
                const t0 = now();
                try B.syrkLower(&ws, C.ptr, n, A.ptr, k, n, k, 1, 0, t);
                const dt = elapsedMs(t0, now());
                if (r > 0) best = @min(best, dt);
            }
            try emit("syrk_lower\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.4}\t{d:.2}\n", .{
                tag, t, n, n, k, reps, best, work / (best * 1e6),
            });
        }
    }

    // TRSM lower/upper
    for ([_][]const u8{ "trsm_lower", "trsm_upper" }) |op| {
        const n: usize = 512;
        const nrhs: usize = 64;
        const L = try alloc.alloc(T, n * n);
        defer alloc.free(L);
        const X0 = try alloc.alloc(T, n * nrhs);
        defer alloc.free(X0);
        const X = try alloc.alloc(T, n * nrhs);
        defer alloc.free(X);
        if (std.mem.eql(u8, op, "trsm_lower")) fillLower(T, L, n, 4) else fillUpper(T, L, n, 4);
        fill(T, X0, 5);
        const work = @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(nrhs));
        const reps = repsFor(work);
        for (threads) |t| {
            var best: f64 = std.math.inf(f64);
            for (0..reps + 1) |r| {
                @memcpy(X, X0);
                const t0 = now();
                if (std.mem.eql(u8, op, "trsm_lower")) {
                    try B.trsmLower(&ws, L.ptr, n, X.ptr, nrhs, n, nrhs, 1, t);
                } else {
                    try B.trsmUpper(&ws, L.ptr, n, X.ptr, nrhs, n, nrhs, 1, t);
                }
                const dt = elapsedMs(t0, now());
                if (r > 0) best = @min(best, dt);
            }
            try emit("{s}\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.4}\t{d:.2}\n", .{
                op, tag, t, n, n, nrhs, reps, best, work / (best * 1e6),
            });
        }
    }
}

pub fn main(init: std.process.Init) !void {
    g_io = init.io;
    var full = false;
    var types_arg: []const u8 = "f64,f32";
    var threads_arg: []const u8 = "1,4";
    var args = init.minimal.args.iterate();
    _ = args.skip();
    while (args.next()) |a| {
        if (std.mem.eql(u8, a, "--full")) {
            full = true;
        } else if (std.mem.startsWith(u8, a, "--types=")) {
            types_arg = a["--types=".len..];
        } else if (std.mem.startsWith(u8, a, "--threads=")) {
            threads_arg = a["--threads=".len..];
        } else {
            std.debug.print("bench_blas3: unknown argument '{s}'\n", .{a});
            return error.InvalidArgument;
        }
    }
    var threads: [8]usize = undefined;
    var nt: usize = 0;
    var tit = std.mem.splitScalar(u8, threads_arg, ',');
    while (tit.next()) |s| {
        if (nt >= threads.len) {
            std.debug.print("bench_blas3: at most {d} --threads entries\n", .{threads.len});
            return error.InvalidArgument;
        }
        const t = std.fmt.parseInt(usize, s, 10) catch {
            std.debug.print("bench_blas3: invalid --threads entry '{s}'\n", .{s});
            return error.InvalidArgument;
        };
        // Rows are labelled with this requested count, so that many workers
        // must be available. (Kernels never use more workers than they have
        // row blocks, so small problems may run on fewer — same as Julia.)
        if (builtin.single_threaded and t > 1) {
            std.debug.print("bench_blas3: single-threaded build; use --threads=1\n", .{});
            return error.InvalidArgument;
        }
        if (t == 0 or t > jabr.max_workers) {
            std.debug.print("bench_blas3: --threads entries must be in 1..{d}\n", .{jabr.max_workers});
            return error.InvalidArgument;
        }
        threads[nt] = t;
        nt += 1;
    }
    // Validate every type before emitting anything.
    var vit = std.mem.splitScalar(u8, types_arg, ',');
    while (vit.next()) |ts| {
        if (!std.mem.eql(u8, ts, "f64") and !std.mem.eql(u8, ts, "f32")) {
            std.debug.print("bench_blas3: unknown --types entry '{s}' (expected f64,f32)\n", .{ts});
            return error.InvalidArgument;
        }
    }
    try emit("op\ttype\tthreads\tm\tn\tk\treps\tms\tgflops\n", .{});
    var it = std.mem.splitScalar(u8, types_arg, ',');
    while (it.next()) |ts| {
        if (std.mem.eql(u8, ts, "f64")) {
            try benchType(f64, init.io, "f64", threads[0..nt], full);
        } else {
            try benchType(f32, init.io, "f32", threads[0..nt], full);
        }
    }
}
