//! Native Zig BLAS-3 benchmark (dependency-free).
//!
//! Emits TSV rows to stdout consumed by `benchmark/bench_blas3.jl`.
//! Default mode emits one summary row per kernel:
//!   op type threads m n k reps min_ms median_ms cv_pct gflops
//! With `--raw`, emits one line per timed repetition for pooled round statistics:
//!   S op type threads m n k ms

const std = @import("std");
const builtin = @import("builtin");
const jabr = @import("jabr");

const alloc = std.heap.page_allocator;

var g_io: std.Io = undefined;

fn now() std.Io.Clock.Timestamp {
    return std.Io.Clock.Timestamp.now(g_io, .awake);
}

fn elapsedMs(t0: std.Io.Clock.Timestamp, t1: std.Io.Clock.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(t1).raw.nanoseconds)) * 1e-6;
}

const Stats = struct { min: f64, med: f64, cv: f64 };

fn summarize(input: []const f64) Stats {
    var buf: [64]f64 = undefined;
    const n = @min(input.len, buf.len);
    for (0..n) |i| buf[i] = input[i];
    var i: usize = 1;
    while (i < n) : (i += 1) {
        const v = buf[i];
        var j: usize = i;
        while (j > 0 and buf[j - 1] > v) : (j -= 1) buf[j] = buf[j - 1];
        buf[j] = v;
    }
    if (n == 0) return .{ .min = 0, .med = 0, .cv = 0 };
    const min_v = buf[0];
    const med_v = if (n % 2 == 1) buf[n / 2] else (buf[n / 2 - 1] + buf[n / 2]) / 2.0;
    var mean: f64 = 0;
    for (0..n) |k| mean += buf[k];
    mean /= @floatFromInt(n);
    var var_sum: f64 = 0;
    for (0..n) |k| {
        const d = buf[k] - mean;
        var_sum += d * d;
    }
    const sd = if (n > 1) @sqrt(var_sum / @as(f64, @floatFromInt(n - 1))) else 0;
    const cv = if (mean > 0) sd / mean * 100.0 else 0;
    return .{ .min = min_v, .med = med_v, .cv = cv };
}

fn emit(comptime fmt: []const u8, args: anytype) !void {
    var buf: [512]u8 = undefined;
    const s = try std.fmt.bufPrint(&buf, fmt, args);
    try std.Io.File.stdout().writeStreamingAll(g_io, s);
}

var raw_mode: bool = false;

fn emitSummary(comptime fmt: []const u8, args: anytype) !void {
    if (raw_mode) return;
    try emit(fmt, args);
}

fn emitRaw(op: []const u8, tag: []const u8, t: usize, m: usize, n: usize, k: usize, samples: []const f64) !void {
    if (!raw_mode) return;
    for (samples) |v| {
        try emit("S\t{s}\t{s}\t{d}\t{d}\t{d}\t{d}\t{d:.6}\n", .{ op, tag, t, m, n, k, v });
    }
}

fn emitRawSugar(op: []const u8, tag: []const u8, t: usize, m: usize, n: usize, k: usize, samples: []const f64) !void {
    if (!raw_mode) return;
    for (samples) |v| {
        try emit("S\tsugar_{s}\t{s}\t{d}\t{d}\t{d}\t{d}\t{d:.6}\n", .{ op, tag, t, m, n, k, v });
    }
}

fn zeroVal(comptime T: type) T {
    if (T == jabr.ComplexF64) return .{ .re = 0, .im = 0 };
    if (T == jabr.ComplexF32) return .{ .re = 0, .im = 0 };
    return 0;
}
fn oneVal(comptime T: type) T {
    if (T == jabr.ComplexF64) return .{ .re = 1, .im = 0 };
    if (T == jabr.ComplexF32) return .{ .re = 1, .im = 0 };
    return 1;
}
fn scalarVal(comptime T: type, r: f64, im: f64) T {
    if (T == jabr.ComplexF64) return .{ .re = r, .im = im };
    if (T == jabr.ComplexF32) return .{ .re = @floatCast(r), .im = @floatCast(im) };
    return @floatCast(r);
}

fn fill(comptime T: type, a: []T, seed_in: u64) void {
    var s = seed_in;
    for (a, 0..) |*v, i| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const u = @as(f64, @floatFromInt((s >> 11) & ((@as(u64, 1) << 53) - 1))) / 9007199254740992.0;
        const re = (u - 0.5) * 0.8 + 0.15 * @sin(@as(f64, @floatFromInt(i + 1)));
        const im = 0.25 * @cos(@as(f64, @floatFromInt(i + seed_in)));
        v.* = scalarVal(T, re, im);
    }
}

fn fillStructured(comptime T: type, a: []T, n: usize, lower: bool, seed_in: u64) void {
    fill(T, a, seed_in);
    for (0..n) |i| {
        a[i * n + i] = scalarVal(T, @floatFromInt(4 * n), 0.3);
        for (0..n) |j| {
            if ((lower and i < j) or (!lower and i > j)) a[i * n + j] = zeroVal(T);
        }
    }
}

fn fillLower(comptime T: type, a: []T, n: usize, seed_in: u64) void {
    fillStructured(T, a, n, true, seed_in);
}
fn fillUpper(comptime T: type, a: []T, n: usize, seed_in: u64) void {
    fillStructured(T, a, n, false, seed_in);
}

fn repsFor(work: f64) usize {
    if (work >= 2e9) return 5;
    if (work >= 2e8) return 9;
    return 15;
}

/// Real flops per multiply-add relative to a real one (complex costs 4x).
fn flopFactor(comptime T: type) f64 {
    return if (isComplex(T)) 4.0 else 1.0;
}

fn isComplex(comptime T: type) bool {
    return T == jabr.ComplexF64 or T == jabr.ComplexF32;
}

fn gemmSizes(comptime T: type, full: bool) []const usize {
    if (full) {
        return if (isComplex(T))
            &.{ 128, 256, 512, 1024 }
        else
            &.{ 128, 256, 512, 1024, 2048 };
    }
    return &.{ 128, 256, 512 };
}

fn benchGemmSizes(
    comptime T: type,
    B: type,
    ws: *B.Workspace,
    tag: []const u8,
    threads: []const usize,
    full: bool,
) !void {
    for (gemmSizes(T, full)) |n| {
        const a = try alloc.alloc(T, n * n);
        defer alloc.free(a);
        const b = try alloc.alloc(T, n * n);
        defer alloc.free(b);
        const c = try alloc.alloc(T, n * n);
        defer alloc.free(c);
        fill(T, a, 1);
        fill(T, b, 2);
        @memset(c, zeroVal(T));
        const work = flopFactor(T) * 2.0 * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(n));
        const reps = repsFor(work);
        for (threads) |t| {
            var samples: [64]f64 = undefined;
            var nsamp: usize = 0;
            for (0..reps + 1) |r| {
                const t0 = now();
                try B.gemmNn(ws, c.ptr, n, a.ptr, n, b.ptr, n, n, n, n, oneVal(T), zeroVal(T), t);
                const dt = elapsedMs(t0, now());
                if (r > 0) {
                    samples[nsamp] = dt;
                    nsamp += 1;
                }
            }
            const st = summarize(samples[0..nsamp]);
            try emitRaw("gemm_nn", tag, t, n, n, n, samples[0..nsamp]);
            try emitSummary("gemm_nn\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.4}\t{d:.4}\t{d:.2}\t{d:.2}\n", .{
                tag, t, n, n, n, reps, st.min, st.med, st.cv, work / (st.min * 1e6),
            });
        }
        const c_view = try jabr.MatrixView(T).init(c, n, n);
        const a_view = try jabr.ConstMatrixView(T).init(a, n, n);
        const b_view = try jabr.ConstMatrixView(T).init(b, n, n);
        for (threads) |t| {
            var samples: [64]f64 = undefined;
            var nsamp: usize = 0;
            for (0..reps + 1) |r| {
                const t0 = now();
                try B.gemm(ws, c_view, a_view, b_view, .{ .threads = t });
                const dt = elapsedMs(t0, now());
                if (r > 0) {
                    samples[nsamp] = dt;
                    nsamp += 1;
                }
            }
            const st = summarize(samples[0..nsamp]);
            try emitRaw("sugar_gemm_nn", tag, t, n, n, n, samples[0..nsamp]);
            try emitSummary("sugar_gemm_nn\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.4}\t{d:.4}\t{d:.2}\t{d:.2}\n", .{
                tag, t, n, n, n, reps, st.min, st.med, st.cv, work / (st.min * 1e6),
            });
        }
    }

    const nv: usize = 512;
    const a = try alloc.alloc(T, nv * nv);
    defer alloc.free(a);
    const b = try alloc.alloc(T, nv * nv);
    defer alloc.free(b);
    const c = try alloc.alloc(T, nv * nv);
    defer alloc.free(c);
    fill(T, a, 1);
    fill(T, b, 2);
    const work_v = flopFactor(T) * 2.0 * @as(f64, @floatFromInt(nv)) * @as(f64, @floatFromInt(nv)) * @as(f64, @floatFromInt(nv));
    const reps_v = repsFor(work_v);
    const GemmVariant = struct { op: []const u8, ta: jabr.Trans, tb: jabr.Trans };
    const variants = [_]GemmVariant{
        .{ .op = "gemm_nt", .ta = .no, .tb = .transpose },
        .{ .op = "gemm_tn", .ta = .transpose, .tb = .no },
        .{ .op = "gemm_tt", .ta = .transpose, .tb = .transpose },
        .{ .op = "gemm_nc", .ta = .no, .tb = .conjugate },
    };
    for (variants) |v| {
        if (!isComplex(T) and v.tb == .conjugate) continue;
        for (threads) |t| {
            var samples: [64]f64 = undefined;
            var nsamp: usize = 0;
            for (0..reps_v + 1) |r| {
                @memset(c, zeroVal(T));
                const t0 = now();
                try B.gemmRaw(ws, v.ta, v.tb, c.ptr, nv, a.ptr, nv, b.ptr, nv, nv, nv, nv, oneVal(T), zeroVal(T), t);
                const dt = elapsedMs(t0, now());
                if (r > 0) {
                    samples[nsamp] = dt;
                    nsamp += 1;
                }
            }
            const st = summarize(samples[0..nsamp]);
            try emitRaw(v.op, tag, t, nv, nv, nv, samples[0..nsamp]);
            try emitSummary("{s}\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.4}\t{d:.4}\t{d:.2}\t{d:.2}\n", .{
                v.op, tag, t, nv, nv, nv, reps_v, st.min, st.med, st.cv, work_v / (st.min * 1e6),
            });
        }
        if (v.ta == .no and v.tb == .transpose) {
            const cvv = try jabr.MatrixView(T).init(c, nv, nv);
            const avv = try jabr.ConstMatrixView(T).init(a, nv, nv);
            const bvv = try jabr.ConstMatrixView(T).init(b, nv, nv);
            for (threads) |t| {
                var samples: [64]f64 = undefined;
                var nsamp: usize = 0;
                for (0..reps_v + 1) |r| {
                    @memset(c, zeroVal(T));
                    const t0 = now();
                    try B.gemm(ws, cvv, avv, bvv, .{ .trans_b = true, .threads = t });
                    const dt = elapsedMs(t0, now());
                    if (r > 0) {
                        samples[nsamp] = dt;
                        nsamp += 1;
                    }
                }
                const st = summarize(samples[0..nsamp]);
                try emitRaw("sugar_gemm_nt", tag, t, nv, nv, nv, samples[0..nsamp]);
                try emitSummary("sugar_gemm_nt\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.4}\t{d:.4}\t{d:.2}\t{d:.2}\n", .{
                    tag, t, nv, nv, nv, reps_v, st.min, st.med, st.cv, work_v / (st.min * 1e6),
                });
            }
        }
    }
}

fn benchRankK(
    comptime T: type,
    B: type,
    ws: *B.Workspace,
    tag: []const u8,
    threads: []const usize,
) !void {
    const cases = [_][2]usize{ .{ 256, 128 }, .{ 512, 256 } };
    for (cases) |cse| {
        const n = cse[0];
        const k = cse[1];
        const work = flopFactor(T) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(k));
        const reps = repsFor(work);
        const C = try alloc.alloc(T, n * n);
        defer alloc.free(C);

        // SYRK lower/upper and transposed.
        const syrk_ops = [_]struct { op: []const u8, uplo: jabr.Uplo, tr: jabr.Trans }{
            .{ .op = "syrk_lower", .uplo = .lower, .tr = .no },
            .{ .op = "syrk_upper", .uplo = .upper, .tr = .no },
            .{ .op = "syrk_lower_t", .uplo = .lower, .tr = .transpose },
            .{ .op = "syrk_upper_t", .uplo = .upper, .tr = .transpose },
        };
        for (syrk_ops) |op| {
            const rows: usize = if (op.tr == .no) n else k;
            const cols: usize = if (op.tr == .no) k else n;
            const A = try alloc.alloc(T, rows * cols);
            defer alloc.free(A);
            fill(T, A, 3);
            for (threads) |t| {
                var samples: [64]f64 = undefined;
                var nsamp: usize = 0;
                for (0..reps + 1) |r| {
                    @memset(C, zeroVal(T));
                    const t0 = now();
                    try B.syrkRaw(ws, op.uplo, op.tr, C.ptr, n, A.ptr, cols, n, k, oneVal(T), zeroVal(T), t);
                    const dt = elapsedMs(t0, now());
                    if (r > 0) {
                        samples[nsamp] = dt;
                        nsamp += 1;
                    }
                }
                const st = summarize(samples[0..nsamp]);
                try emitRaw(op.op, tag, t, n, n, k, samples[0..nsamp]);
                try emitSummary("{s}\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.4}\t{d:.4}\t{d:.2}\t{d:.2}\n", .{
                    op.op, tag, t, n, n, k, reps, st.min, st.med, st.cv, work / (st.min * 1e6),
                });
            }
            const cv_s = try jabr.MatrixView(T).init(C, n, n);
            const av_s = try jabr.ConstMatrixView(T).init(A, rows, cols);
            for (threads) |t| {
                var samples: [64]f64 = undefined;
                var nsamp: usize = 0;
                for (0..reps + 1) |r| {
                    @memset(C, zeroVal(T));
                    const t0 = now();
                    try B.syrk(ws, cv_s, av_s, .{
                        .uplo = op.uplo,
                        .trans = op.tr != .no,
                        .threads = t,
                    });
                    const dt = elapsedMs(t0, now());
                    if (r > 0) {
                        samples[nsamp] = dt;
                        nsamp += 1;
                    }
                }
                const st = summarize(samples[0..nsamp]);
                try emitRawSugar(op.op, tag, t, n, n, k, samples[0..nsamp]);
                try emitSummary("sugar_{s}\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.4}\t{d:.4}\t{d:.2}\t{d:.2}\n", .{
                    op.op, tag, t, n, n, k, reps, st.min, st.med, st.cv, work / (st.min * 1e6),
                });
            }
        }
        // SYR2K lower/upper.
        const A = try alloc.alloc(T, n * k);
        defer alloc.free(A);
        const Bm = try alloc.alloc(T, n * k);
        defer alloc.free(Bm);
        fill(T, A, 4);
        fill(T, Bm, 5);
        for ([_]jabr.Uplo{ .lower, .upper }) |uplo| {
            const name = if (uplo == .lower) "syr2k_lower" else "syr2k_upper";
            for (threads) |t| {
                var samples: [64]f64 = undefined;
                var nsamp: usize = 0;
                for (0..reps + 1) |r| {
                    @memset(C, zeroVal(T));
                    const t0 = now();
                    try B.syr2kRaw(ws, uplo, .no, C.ptr, n, A.ptr, k, Bm.ptr, k, n, k, oneVal(T), zeroVal(T), t);
                    const dt = elapsedMs(t0, now());
                    if (r > 0) {
                        samples[nsamp] = dt;
                        nsamp += 1;
                    }
                }
                const st = summarize(samples[0..nsamp]);
                try emitRaw(name, tag, t, n, n, k, samples[0..nsamp]);
                try emitSummary("{s}\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.4}\t{d:.4}\t{d:.2}\t{d:.2}\n", .{
                    name, tag, t, n, n, k, reps, st.min, st.med, st.cv, 2 * work / (st.min * 1e6),
                });
            }
        }
        if (isComplex(T)) {
            const RealT = if (T == jabr.ComplexF64) f64 else f32;
            const ar: RealT = 1;
            const br: RealT = 0;
            const herk_ops = [_]struct { op: []const u8, uplo: jabr.Uplo, tr: jabr.Trans }{
                .{ .op = "herk_lower", .uplo = .lower, .tr = .no },
                .{ .op = "herk_upper", .uplo = .upper, .tr = .no },
                .{ .op = "herk_lower_c", .uplo = .lower, .tr = .conjugate },
            };
            for (herk_ops) |op| {
                const rows: usize = if (op.tr == .no) n else k;
                const cols: usize = if (op.tr == .no) k else n;
                const Ah = try alloc.alloc(T, rows * cols);
                defer alloc.free(Ah);
                fill(T, Ah, 6);
                for (threads) |t| {
                    var samples: [64]f64 = undefined;
                    var nsamp: usize = 0;
                    for (0..reps + 1) |r| {
                        @memset(C, zeroVal(T));
                        const t0 = now();
                        try B.herkRaw(ws, op.uplo, op.tr, C.ptr, n, Ah.ptr, cols, n, k, ar, br, t);
                        const dt = elapsedMs(t0, now());
                        if (r > 0) {
                            samples[nsamp] = dt;
                            nsamp += 1;
                        }
                    }
                    const st = summarize(samples[0..nsamp]);
                    try emitRaw(op.op, tag, t, n, n, k, samples[0..nsamp]);
                    try emitSummary("{s}\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.4}\t{d:.4}\t{d:.2}\t{d:.2}\n", .{
                        op.op, tag, t, n, n, k, reps, st.min, st.med, st.cv, work / (st.min * 1e6),
                    });
                }
            }
            const Ah = try alloc.alloc(T, n * k);
            defer alloc.free(Ah);
            const Bh = try alloc.alloc(T, n * k);
            defer alloc.free(Bh);
            fill(T, Ah, 7);
            fill(T, Bh, 8);
            for ([_]jabr.Uplo{ .lower, .upper }) |uplo| {
                const name = if (uplo == .lower) "her2k_lower" else "her2k_upper";
                for (threads) |t| {
                    var samples: [64]f64 = undefined;
                    var nsamp: usize = 0;
                    for (0..reps + 1) |r| {
                        @memset(C, zeroVal(T));
                        const t0 = now();
                        try B.her2kRaw(ws, uplo, .no, C.ptr, n, Ah.ptr, k, Bh.ptr, k, n, k, oneVal(T), br, t);
                        const dt = elapsedMs(t0, now());
                        if (r > 0) {
                            samples[nsamp] = dt;
                            nsamp += 1;
                        }
                    }
                    const st = summarize(samples[0..nsamp]);
                    try emitRaw(name, tag, t, n, n, k, samples[0..nsamp]);
                    try emitSummary("{s}\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.4}\t{d:.4}\t{d:.2}\t{d:.2}\n", .{
                        name, tag, t, n, n, k, reps, st.min, st.med, st.cv, 2 * work / (st.min * 1e6),
                    });
                }
            }
        }
    }
}

fn benchSymm(
    comptime T: type,
    B: type,
    ws: *B.Workspace,
    tag: []const u8,
    threads: []const usize,
) !void {
    const ns: usize = 512;
    const work = flopFactor(T) * 2.0 * @as(f64, @floatFromInt(ns)) * @as(f64, @floatFromInt(ns)) * @as(f64, @floatFromInt(ns));
    const reps = repsFor(work);
    const A = try alloc.alloc(T, ns * ns);
    defer alloc.free(A);
    const Bm = try alloc.alloc(T, ns * ns);
    defer alloc.free(Bm);
    const C = try alloc.alloc(T, ns * ns);
    defer alloc.free(C);
    fill(T, Bm, 10);
    const SymmOp = struct { op: []const u8, herm: bool, side: jabr.Side, uplo: jabr.Uplo };
    const ops = [_]SymmOp{
        .{ .op = "symm_left_lower", .herm = false, .side = .left, .uplo = .lower },
        .{ .op = "symm_right_upper", .herm = false, .side = .right, .uplo = .upper },
        .{ .op = "hemm_left_lower", .herm = true, .side = .left, .uplo = .lower },
        .{ .op = "hemm_right_upper", .herm = true, .side = .right, .uplo = .upper },
    };
    for (ops) |op| {
        if (!isComplex(T) and op.herm) continue;
        if (op.uplo == .lower) fillLower(T, A, ns, 9) else fillUpper(T, A, ns, 9);
        for (threads) |t| {
            var samples: [64]f64 = undefined;
            var nsamp: usize = 0;
            for (0..reps + 1) |r| {
                @memset(C, zeroVal(T));
                const t0 = now();
                if (op.herm) {
                    try B.hemmRaw(ws, op.side, op.uplo, C.ptr, ns, A.ptr, ns, Bm.ptr, ns, ns, ns, oneVal(T), zeroVal(T), t);
                } else {
                    try B.symmRaw(ws, op.side, op.uplo, C.ptr, ns, A.ptr, ns, Bm.ptr, ns, ns, ns, oneVal(T), zeroVal(T), t);
                }
                const dt = elapsedMs(t0, now());
                if (r > 0) {
                    samples[nsamp] = dt;
                    nsamp += 1;
                }
            }
            const st = summarize(samples[0..nsamp]);
            try emitRaw(op.op, tag, t, ns, ns, ns, samples[0..nsamp]);
            try emitSummary("{s}\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.4}\t{d:.4}\t{d:.2}\t{d:.2}\n", .{
                op.op, tag, t, ns, ns, ns, reps, st.min, st.med, st.cv, work / (st.min * 1e6),
            });
        }
    }
}

fn benchTri(
    comptime T: type,
    B: type,
    ws: *B.Workspace,
    tag: []const u8,
    threads: []const usize,
) !void {
    const nt: usize = 512;
    const nrhs: usize = 64;
    const A = try alloc.alloc(T, nt * nt);
    defer alloc.free(A);
    const X0 = try alloc.alloc(T, nt * nrhs);
    defer alloc.free(X0);
    const X = try alloc.alloc(T, nt * nrhs);
    defer alloc.free(X);
    fill(T, X0, 12);
    const left_work = flopFactor(T) * @as(f64, @floatFromInt(nt)) * @as(f64, @floatFromInt(nt)) * @as(f64, @floatFromInt(nrhs));
    const left_reps = repsFor(left_work);
    const left_ops = [_]struct {
        op: []const u8,
        uplo: jabr.Uplo,
        tr: jabr.Trans,
        diag: jabr.Diag,
        is_trmm: bool,
    }{
        .{ .op = "trmm_left_lower", .uplo = .lower, .tr = .no, .diag = .non_unit, .is_trmm = true },
        .{ .op = "trmm_left_upper", .uplo = .upper, .tr = .no, .diag = .non_unit, .is_trmm = true },
        .{ .op = "trsm_lower", .uplo = .lower, .tr = .no, .diag = .non_unit, .is_trmm = false },
        .{ .op = "trsm_upper", .uplo = .upper, .tr = .no, .diag = .non_unit, .is_trmm = false },
        .{ .op = "trsm_lower_t", .uplo = .lower, .tr = .transpose, .diag = .non_unit, .is_trmm = false },
        .{ .op = "trsm_lower_unit", .uplo = .lower, .tr = .no, .diag = .unit, .is_trmm = false },
    };
    for (left_ops) |op| {
        if (op.uplo == .lower) fillLower(T, A, nt, 11) else fillUpper(T, A, nt, 11);
        for (threads) |t| {
            var samples: [64]f64 = undefined;
            var nsamp: usize = 0;
            for (0..left_reps + 1) |r| {
                @memcpy(X, X0);
                const t0 = now();
                if (op.is_trmm) {
                    try B.trmmRaw(ws, .left, op.uplo, op.tr, op.diag, A.ptr, nt, X.ptr, nrhs, nt, nrhs, oneVal(T), t);
                } else {
                    try B.trsmRaw(ws, .left, op.uplo, op.tr, op.diag, A.ptr, nt, X.ptr, nrhs, nt, nrhs, oneVal(T), t);
                }
                const dt = elapsedMs(t0, now());
                if (r > 0) {
                    samples[nsamp] = dt;
                    nsamp += 1;
                }
            }
            const st = summarize(samples[0..nsamp]);
            try emitRaw(op.op, tag, t, nt, nt, nrhs, samples[0..nsamp]);
            try emitSummary("{s}\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.4}\t{d:.4}\t{d:.2}\t{d:.2}\n", .{
                op.op, tag, t, nt, nt, nrhs, left_reps, st.min, st.med, st.cv, left_work / (st.min * 1e6),
            });
        }
        if (!op.is_trmm) {
            const av_s = try jabr.ConstMatrixView(T).init(A, nt, nt);
            const xv_s = try jabr.MatrixView(T).init(X, nt, nrhs);
            for (threads) |t| {
                var samples: [64]f64 = undefined;
                var nsamp: usize = 0;
                for (0..left_reps + 1) |r| {
                    @memcpy(X, X0);
                    const t0 = now();
                    try B.trsm(ws, av_s, xv_s, .{
                        .side = .left,
                        .uplo = op.uplo,
                        .transa = op.tr,
                        .diag = op.diag,
                        .threads = t,
                    });
                    const dt = elapsedMs(t0, now());
                    if (r > 0) {
                        samples[nsamp] = dt;
                        nsamp += 1;
                    }
                }
                const st = summarize(samples[0..nsamp]);
                try emitRawSugar(op.op, tag, t, nt, nt, nrhs, samples[0..nsamp]);
                try emitSummary("sugar_{s}\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.4}\t{d:.4}\t{d:.2}\t{d:.2}\n", .{
                    op.op, tag, t, nt, nt, nrhs, left_reps, st.min, st.med, st.cv, left_work / (st.min * 1e6),
                });
            }
        }
    }
    // Right-sided TRSM (A is nrhs x nrhs, X is nt x nrhs).
    const Ar = try alloc.alloc(T, nrhs * nrhs);
    defer alloc.free(Ar);
    const right_work = flopFactor(T) * @as(f64, @floatFromInt(nt)) * @as(f64, @floatFromInt(nrhs)) * @as(f64, @floatFromInt(nrhs));
    const right_reps = repsFor(right_work);
    for ([_]jabr.Uplo{ .lower, .upper }) |uplo| {
        const name = if (uplo == .lower) "trsm_right_lower" else "trsm_right_upper";
        if (uplo == .lower) fillLower(T, Ar, nrhs, 13) else fillUpper(T, Ar, nrhs, 13);
        for (threads) |t| {
            var samples: [64]f64 = undefined;
            var nsamp: usize = 0;
            for (0..right_reps + 1) |r| {
                @memcpy(X, X0);
                const t0 = now();
                try B.trsmRaw(ws, .right, uplo, .no, .non_unit, Ar.ptr, nrhs, X.ptr, nrhs, nt, nrhs, oneVal(T), t);
                const dt = elapsedMs(t0, now());
                if (r > 0) {
                    samples[nsamp] = dt;
                    nsamp += 1;
                }
            }
            const st = summarize(samples[0..nsamp]);
            try emitRaw(name, tag, t, nt, nrhs, nrhs, samples[0..nsamp]);
            try emitSummary("{s}\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.4}\t{d:.4}\t{d:.2}\t{d:.2}\n", .{
                name, tag, t, nt, nrhs, nrhs, right_reps, st.min, st.med, st.cv, right_work / (st.min * 1e6),
            });
        }
        const ar_s = try jabr.ConstMatrixView(T).init(Ar, nrhs, nrhs);
        const xr_s = try jabr.MatrixView(T).init(X, nt, nrhs);
        for (threads) |t| {
            var samples: [64]f64 = undefined;
            var nsamp: usize = 0;
            for (0..right_reps + 1) |r| {
                @memcpy(X, X0);
                const t0 = now();
                try B.trsm(ws, ar_s, xr_s, .{
                    .side = .right,
                    .uplo = uplo,
                    .threads = t,
                });
                const dt = elapsedMs(t0, now());
                if (r > 0) {
                    samples[nsamp] = dt;
                    nsamp += 1;
                }
            }
            const st = summarize(samples[0..nsamp]);
            try emitRawSugar(name, tag, t, nt, nrhs, nrhs, samples[0..nsamp]);
            try emitSummary("sugar_{s}\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\t{d:.4}\t{d:.4}\t{d:.2}\t{d:.2}\n", .{
                name, tag, t, nt, nrhs, nrhs, right_reps, st.min, st.med, st.cv, right_work / (st.min * 1e6),
            });
        }
    }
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
    if (ws.ensureWorkers(max_t) < max_t) {
        std.debug.print("bench_blas3: could only start {d} of {d} worker threads\n", .{ ws.ensureWorkers(max_t), max_t });
        return error.ThreadSpawnFailed;
    }
    try benchGemmSizes(T, B, &ws, tag, threads, full);
    try benchRankK(T, B, &ws, tag, threads);
    try benchSymm(T, B, &ws, tag, threads);
    try benchTri(T, B, &ws, tag, threads);
}

pub fn main(init: std.process.Init) !void {
    g_io = init.io;
    var full = false;
    raw_mode = false;
    var types_arg: []const u8 = "f64,f32,c64,c32";
    var threads_arg: []const u8 = "1,4";
    var args = try init.minimal.args.iterateAllocator(init.gpa);
    defer args.deinit();
    _ = args.skip();
    while (args.next()) |a| {
        if (std.mem.eql(u8, a, "--full")) {
            full = true;
        } else if (std.mem.eql(u8, a, "--raw")) {
            raw_mode = true;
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
    var vit = std.mem.splitScalar(u8, types_arg, ',');
    while (vit.next()) |ts| {
        if (!std.mem.eql(u8, ts, "f64") and !std.mem.eql(u8, ts, "f32") and
            !std.mem.eql(u8, ts, "c64") and !std.mem.eql(u8, ts, "c32"))
        {
            std.debug.print("bench_blas3: unknown --types entry '{s}' (expected f64,f32,c64,c32)\n", .{ts});
            return error.InvalidArgument;
        }
    }
    if (!raw_mode) {
        try emit("op\ttype\tthreads\tm\tn\tk\treps\tmin_ms\tmedian_ms\tcv_pct\tgflops\n", .{});
    }
    var it = std.mem.splitScalar(u8, types_arg, ',');
    while (it.next()) |ts| {
        if (std.mem.eql(u8, ts, "f64")) {
            try benchType(f64, init.io, "f64", threads[0..nt], full);
        } else if (std.mem.eql(u8, ts, "f32")) {
            try benchType(f32, init.io, "f32", threads[0..nt], full);
        } else if (std.mem.eql(u8, ts, "c64")) {
            try benchType(jabr.ComplexF64, init.io, "c64", threads[0..nt], full);
        } else {
            try benchType(jabr.ComplexF32, init.io, "c32", threads[0..nt], full);
        }
    }
}
