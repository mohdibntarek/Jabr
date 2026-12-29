//! Minimal persistent worker pool for the Zig BLAS-3 kernels.
//!
//! Each `Workspace` owns one pool. Worker threads are spawned lazily, the
//! first time a job asks for them, and joined by `deinit`; a pool never holds
//! more than `max_workers - 1` threads no matter how many different thread
//! counts are requested. The calling thread is always worker 0; workers
//! 1..n-1 run the same job callback with deterministic worker indices, and
//! spawned workers beyond `n` sit the job out.
//!
//! Short jobs are latency bound, so workers spin briefly on an atomic job
//! generation before parking on the caller-supplied `std.Io` condition.
//! `run` never blocks on a condition: the caller executes worker 0 and spins
//! on an atomic completion counter for the other workers. This keeps the
//! dispatch cost to a few atomic operations while idle workers still sleep.
//!
//! Workers are plain OS threads, so the `Io` must be safe to call from any OS
//! thread (a `std.Io.Threaded`-style implementation such as
//! `std.process.Init.io`; not a fiber/evented backend). In `single_threaded`
//! builds no threads are spawned.
//!
//! `run` is not re-entrant: one call at a time per pool, never from inside a
//! job callback. Debug/ReleaseSafe builds assert against overlapping
//! multi-threaded runs; other misuse (e.g. concurrent single-threaded kernel
//! calls sharing a workspace) is not detected.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;

pub const max_workers = 16;

/// Low bits of the published ticket that hold the job's worker count (kept
/// minimal so 32-bit targets keep 27 generation bits; a worker would have to
/// sleep through 2^27 consecutive runs to see a repeated ticket).
const worker_bits = std.math.log2_int_ceil(usize, max_workers + 1);
comptime {
    std.debug.assert(max_workers < (1 << worker_bits));
}

inline fn ticket(generation: usize, nworkers: usize) usize {
    return (generation << worker_bits) | nworkers;
}

/// Number of `spinLoopHint` iterations a worker spins for the next job before
/// parking. Kept short enough that an idle pool consumes almost no CPU, but
/// long enough to cover back-to-back kernel calls.
const spin_limit: usize = 2048;

pub const Job = struct {
    ctx: *const anyopaque,
    runFn: *const fn (ctx: *const anyopaque, worker: usize, nworkers: usize) void,
};

pub const Pool = struct {
    io: Io,
    /// Spawned threads + the caller.
    nthreads: usize = 1,
    threads: [max_workers - 1]std.Thread = undefined,
    mutex: Io.Mutex = .init,
    job_cond: Io.Condition = .init,
    job: ?Job = null,
    generation: usize = 0,
    /// Published job ticket: `generation << worker_bits | nworkers`. Packing
    /// the worker count into the same atomic word as the generation gives
    /// workers a consistent snapshot: a worker that sat out run N and wakes
    /// late can never pair run N's generation with run N+1's worker count
    /// (which would run job N+1 twice and over-count `completed`).
    gen_atomic: std.atomic.Value(usize) = .init(0),
    completed: std.atomic.Value(usize) = .init(0),
    parked: std.atomic.Value(usize) = .init(0),
    shutdown: std.atomic.Value(bool) = .init(false),
    /// Set while a multi-worker job is in flight (debug check: overlapping
    /// multi-threaded runs). Single-worker calls bypass the pool entirely.
    busy: bool = false,
    /// Set once a spawn fails, so later runs don't retry on every call.
    spawn_failed: bool = false,

    pub fn init(io: Io) Pool {
        return .{ .io = io };
    }

    /// Stops and joins every spawned worker. The pool must be idle.
    pub fn deinit(self: *Pool) void {
        if (!builtin.single_threaded and self.nthreads > 1) {
            self.mutex.lockUncancelable(self.io);
            self.shutdown.store(true, .seq_cst);
            self.generation +%= 1;
            self.gen_atomic.store(ticket(self.generation, 0), .seq_cst);
            self.job_cond.broadcast(self.io);
            self.mutex.unlock(self.io);
            for (self.threads[0 .. self.nthreads - 1]) |t| t.join();
        }
        self.* = undefined;
    }

    /// Grows the pool to `want` threads (caller included); best effort.
    /// Must be called with `mutex` held and no job in flight.
    fn grow(self: *Pool, want: usize) void {
        if (builtin.single_threaded or self.spawn_failed) return;
        while (self.nthreads < @min(want, max_workers)) {
            const idx = self.nthreads;
            self.threads[idx - 1] = std.Thread.spawn(.{}, workerMain, .{ self, idx, self.gen_atomic.load(.monotonic) }) catch {
                self.spawn_failed = true;
                return;
            };
            self.nthreads = idx + 1;
        }
    }

    /// Spawns workers up to `want` (caller included) and returns how many are
    /// available. The pool must be idle.
    pub fn ensure(self: *Pool, want: usize) usize {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.grow(want);
        return @min(@max(want, 1), self.nthreads);
    }

    fn workerMain(self: *Pool, index: usize, start_ticket: usize) void {
        const io = self.io;
        var seen = start_ticket;
        var may_spin = false;
        while (true) {
            var spins: usize = 0;
            while (true) {
                const gen = self.gen_atomic.load(.acquire);
                if (self.shutdown.load(.acquire)) return;
                if (gen != seen) {
                    seen = gen;
                    // Only participants read `job`; the caller waits for all
                    // of them before it publishes another job, so `job` is
                    // stable here. Non-participants touch nothing else.
                    const nw = gen & ((1 << worker_bits) - 1);
                    if (index < nw) {
                        const job = self.job.?;
                        job.runFn(job.ctx, index, nw);
                        _ = self.completed.fetchAdd(1, .release);
                        may_spin = true;
                    } else {
                        may_spin = false;
                    }
                    break;
                }
                if (!may_spin or spins >= spin_limit) {
                    self.mutex.lockUncancelable(io);
                    const gen2 = self.gen_atomic.load(.acquire);
                    if (gen2 == seen and !self.shutdown.load(.acquire)) {
                        _ = self.parked.fetchAdd(1, .seq_cst);
                        self.job_cond.waitUncancelable(io, &self.mutex);
                        _ = self.parked.fetchSub(1, .monotonic);
                    }
                    self.mutex.unlock(io);
                    spins = 0;
                    may_spin = false;
                } else {
                    spins += 1;
                    std.atomic.spinLoopHint();
                }
            }
        }
    }

    /// Runs `job` on up to `requested` workers (caller included) and waits for
    /// all of them. The job sees the actual worker count, which may be lower
    /// if threads could not be spawned.
    pub fn run(self: *Pool, job: Job, requested: usize) void {
        const want = @min(@max(requested, 1), max_workers);
        if (want <= 1) {
            job.runFn(job.ctx, 0, 1);
            return;
        }
        const io = self.io;
        self.mutex.lockUncancelable(io);
        std.debug.assert(!self.busy); // concurrent or re-entrant run()
        self.grow(want);
        const n = @min(want, self.nthreads);
        if (n <= 1) {
            self.mutex.unlock(io);
            job.runFn(job.ctx, 0, 1);
            return;
        }
        self.busy = true;
        self.job = job;
        self.completed.store(0, .seq_cst);
        self.generation +%= 1;
        self.gen_atomic.store(ticket(self.generation, n), .release);
        if (self.parked.load(.seq_cst) != 0) self.job_cond.broadcast(io);
        self.mutex.unlock(io);

        job.runFn(job.ctx, 0, n);

        while (self.completed.load(.acquire) < n - 1) {
            std.atomic.spinLoopHint();
        }

        self.mutex.lockUncancelable(io);
        self.job = null;
        self.busy = false;
        self.mutex.unlock(io);
    }
};

test "pool runs each worker index exactly once and reuses threads" {
    var pool = Pool.init(std.testing.io);
    defer pool.deinit();
    const Ctx = struct {
        hits: [max_workers]std.atomic.Value(usize) = @splat(.init(0)),
        seen_n: std.atomic.Value(usize) = .init(0),
        fn run(ctx: *const anyopaque, worker: usize, n: usize) void {
            const self: *@This() = @ptrCast(@alignCast(@constCast(ctx)));
            _ = self.hits[worker].fetchAdd(1, .monotonic);
            self.seen_n.store(n, .monotonic);
        }
    };
    // Shrinking and growing thread counts share one set of threads.
    for ([_]usize{ 4, 2, 7, 1, 7, 3 }) |req| {
        var ctx: Ctx = .{};
        pool.run(.{ .ctx = @ptrCast(&ctx), .runFn = Ctx.run }, req);
        const n = ctx.seen_n.load(.monotonic);
        // Threads must really be used (no silent serial fallback).
        try std.testing.expectEqual(if (builtin.single_threaded) 1 else req, n);
        for (0..max_workers) |w| {
            try std.testing.expectEqual(@as(usize, if (w < n) 1 else 0), ctx.hits[w].load(.monotonic));
        }
    }
    // Shrinking and re-growing reused one set of threads: 7 total, not 4+2+7+3.
    try std.testing.expectEqual(@as(usize, if (builtin.single_threaded) 1 else 7), pool.nthreads);
}
