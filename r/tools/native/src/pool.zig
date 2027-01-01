//! Minimal persistent worker pool for the Zig BLAS-3 kernels.
//!
//! Each `Workspace` owns one pool. Worker threads are spawned lazily, the
//! first time a job asks for them, and joined by `deinit`; a pool never holds
//! more than `max_workers - 1` threads no matter how many different thread
//! counts are requested. A job is split into `n` shares with deterministic
//! share indices `0..n-1`; the calling thread always runs share 0, spawned
//! worker `k` normally runs share `k`, and workers `>= n` sit the job out.
//!
//! Dispatch follows the Julia backend's low-latency pool (see "Low-latency
//! worker dispatch" in `src/blas3_julia.jl`): every worker has its own
//! cache-line-sized state word. The caller publishes share `k` by swapping
//! worker `k`'s state to `task`; whoever runs the share first claims it with a
//! `task -> run` compare-and-swap (the worker, or the caller once its own share
//! is done), and the runner stores `idle` when it finishes. Because the caller
//! steals every share a worker has not claimed yet, it never waits on a worker
//! that is still parked or descheduled, only on shares that are already
//! running. A share computes the same thing whichever thread runs it, so
//! results do not depend on scheduling.
//!
//! Idle workers spin on their state word for `spin_limit` pause iterations
//! (long enough to stay awake across the back-to-back runs of one blocked
//! kernel call and between consecutive calls, so they keep their CPUs instead
//! of being re-placed, possibly onto a busy core's SMT sibling, by every
//! wakeup), then park on a per-worker `std.Io` condition.
//!
//! Workers are plain OS threads, so the `Io` must be safe to call from any OS
//! thread (a `std.Io.Threaded`-style implementation such as
//! `std.process.Init.io`; not a fiber/evented backend). In `single_threaded`
//! builds no threads are spawned.
//!
//! `run` is not re-entrant: one call at a time per pool, never from inside a
//! job callback, and job shares must not wait on each other (a stolen share
//! runs after the caller's own one). Debug/ReleaseSafe builds assert against
//! overlapping multi-threaded runs; other misuse (e.g. concurrent
//! single-threaded kernel calls sharing a workspace) is not detected.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;

pub const max_workers = 16;

/// Number of `spinLoopHint` iterations an idle worker spins before parking
/// (a few milliseconds on current x86_64 and aarch64 cores; the Julia pool
/// spins `2^18` iterations). Shorter spins let workers that finish a share
/// early park in the middle of a multi-run kernel call, and every futex wakeup
/// then costs latency and lets the OS move the thread onto a busy core.
const spin_limit: u32 = 1 << 17;

/// Worker states (one word per worker).
const State = enum(u32) {
    /// Spinning (or about to park); no share published.
    idle,
    /// A share is published and unclaimed.
    task,
    /// A share is running (on the worker or on the caller).
    run,
    /// Parked (or about to park) on the worker's condition.
    wait,
    /// Shutdown requested.
    exit,
};

const Slot = struct {
    state: std.atomic.Value(State) align(std.atomic.cache_line) = .init(.idle),
    cond: Io.Condition = .init,
};

pub const Job = struct {
    ctx: *const anyopaque,
    runFn: *const fn (ctx: *const anyopaque, worker: usize, nworkers: usize) void,
};

pub const Pool = struct {
    io: Io,
    /// Spawned threads + the caller.
    nthreads: usize = 1,
    threads: [max_workers - 1]std.Thread = undefined,
    /// Guards parking/wakeup and thread spawning.
    mutex: Io.Mutex = .init,
    /// Published job and its share count. Written by the caller before it
    /// publishes any share (release swap) and read by a worker only after it
    /// claimed a share (acquire CAS); the caller waits for every claimed
    /// share before it publishes another job, so both are stable while read.
    job: Job = undefined,
    njob: usize = 0,
    /// `slots[k]` belongs to worker `k` (slot 0 is unused: the caller).
    slots: [max_workers]Slot = @splat(.{}),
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
            for (1..self.nthreads) |k| {
                if (self.slots[k].state.swap(.exit, .acq_rel) == .wait) self.wake(k);
            }
            for (self.threads[0 .. self.nthreads - 1]) |t| t.join();
        }
        self.* = undefined;
    }

    fn wake(self: *Pool, k: usize) void {
        // Signalling under the mutex pairs with the state check the worker
        // makes under the same mutex before it waits (no lost wakeup).
        self.mutex.lockUncancelable(self.io);
        self.slots[k].cond.signal(self.io);
        self.mutex.unlock(self.io);
    }

    /// Grows the pool to `want` threads (caller included); best effort.
    /// No job may be in flight.
    fn grow(self: *Pool, want: usize) void {
        if (builtin.single_threaded or self.spawn_failed) return;
        const target = @min(want, max_workers);
        if (self.nthreads >= target) return;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (self.nthreads < target) {
            const idx = self.nthreads;
            self.slots[idx].state.store(.idle, .monotonic);
            self.threads[idx - 1] = std.Thread.spawn(.{}, workerMain, .{ self, idx }) catch {
                self.spawn_failed = true;
                return;
            };
            self.nthreads = idx + 1;
        }
    }

    /// Spawns workers up to `want` (caller included) and returns how many are
    /// available. The pool must be idle.
    pub fn ensure(self: *Pool, want: usize) usize {
        self.grow(want);
        return @min(@max(want, 1), self.nthreads);
    }

    fn workerMain(self: *Pool, index: usize) void {
        const io = self.io;
        const slot = &self.slots[index];
        var spins: u32 = 0;
        while (true) {
            switch (slot.state.load(.acquire)) {
                .task => {
                    if (slot.state.cmpxchgWeak(.task, .run, .acq_rel, .monotonic) == null) {
                        const job = self.job;
                        job.runFn(job.ctx, index, self.njob);
                        slot.state.store(.idle, .release);
                        spins = 0;
                    }
                    continue;
                },
                .exit => return,
                .idle, .run, .wait => {},
            }
            if (spins < spin_limit) {
                spins += 1;
                std.atomic.spinLoopHint();
                continue;
            }
            spins = 0;
            if (slot.state.cmpxchgStrong(.idle, .wait, .acq_rel, .monotonic) == null) {
                self.mutex.lockUncancelable(io);
                while (slot.state.load(.acquire) == .wait) slot.cond.waitUncancelable(io, &self.mutex);
                self.mutex.unlock(io);
            }
        }
    }

    /// Runs `job` as up to `requested` shares (caller included) and waits for
    /// all of them. The job sees the actual share count, which may be lower
    /// if threads could not be spawned.
    pub fn run(self: *Pool, job: Job, requested: usize) void {
        const want = @min(@max(requested, 1), max_workers);
        if (want <= 1) {
            job.runFn(job.ctx, 0, 1);
            return;
        }
        std.debug.assert(!self.busy); // concurrent or re-entrant run()
        self.grow(want);
        const n = @min(want, self.nthreads);
        if (n <= 1) {
            job.runFn(job.ctx, 0, 1);
            return;
        }
        self.busy = true;
        defer self.busy = false;
        self.job = job;
        self.njob = n;
        for (1..n) |k| {
            if (self.slots[k].state.swap(.task, .acq_rel) == .wait) self.wake(k);
        }

        job.runFn(job.ctx, 0, n);

        // Run every share no worker has claimed yet instead of waiting for
        // its (possibly parked or descheduled) worker.
        for (1..n) |k| {
            const slot = &self.slots[k];
            if (slot.state.load(.monotonic) == .task and
                slot.state.cmpxchgStrong(.task, .run, .acq_rel, .monotonic) == null)
            {
                job.runFn(job.ctx, k, n);
                slot.state.store(.idle, .release);
            }
        }
        for (1..n) |k| {
            const slot = &self.slots[k];
            while (true) {
                const st = slot.state.load(.acquire);
                if (st != .task and st != .run) break;
                std.atomic.spinLoopHint();
            }
        }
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
