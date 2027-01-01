//! Low-latency persistent worker pool for fine-grained parallel phases.
//!
//! Unlike `thread_pool.zig` (which parks workers on a condition variable for
//! every job, ~64 µs per dispatch on this host), a caller wraps a whole
//! parallel phase with `acquire()`/`release()`. While the phase is active the
//! parked workers spin on an atomic epoch counter, so each job costs a few
//! hundred nanoseconds instead of a kernel wake-up. After a phase ends workers
//! spin briefly (`warm_idle_spin`) before parking on the condition variable,
//! so back-to-back factorizations (warm repeated patterns) reuse the already
//! awake team while long-idle processes still release the CPU.
//!
//! Contract mirrors `thread_pool.Pool`: deterministic worker indices/effective
//! count, process-lifetime slots, serial fallback for `nthreads <= 1` and when
//! spawning workers fails. Nested regions never wait on a pool: `current()`
//! is null inside a job callback and `begin()` returns null inside any spin-
//! or thread-pool job, so callers fall back to their serial path.

const std = @import("std");
const builtin = @import("builtin");
const thread_pool = @import("thread_pool.zig");

pub const max_workers = 64;

/// Short idle spin before workers park between phases; keeps a warm repeated-
/// pattern factorization's next `begin()` free of condvar wake-up latency.
pub const warm_idle_spin: u32 = 100_000;

pub const Job = struct {
    ctx: *const anyopaque,
    runFn: *const fn (ctx: *const anyopaque, worker: usize, nworkers: usize) void,
};

/// Low-latency persistent worker pool with acquire/release phases and warm idle spin.
pub const Pool = struct {
    io: std.Io = undefined,
    nthreads: usize = 1,
    threads: [max_workers - 1]std.Thread = undefined,
    run_lock: std.Io.Mutex = .init,
    park_mutex: std.Io.Mutex = .init,
    park_cond: std.Io.Condition = .init,
    active: @import("atomic.zig").Value(bool) = @import("atomic.zig").Value(bool).init(false),
    epoch: @import("atomic.zig").Value(u64) = @import("atomic.zig").Value(u64).init(0),
    completed: @import("atomic.zig").Value(usize) = @import("atomic.zig").Value(usize).init(0),
    shutdown: @import("atomic.zig").Value(bool) = @import("atomic.zig").Value(bool).init(false),
    idle_spin: u32 = warm_idle_spin,
    job: Job = undefined,

    fn init(self: *Pool, requested: usize) void {
        self.io = std.Io.Threaded.global_single_threaded.io();
        self.nthreads = 1;
        self.threads = undefined;
        self.run_lock = .init;
        self.park_mutex = .init;
        self.park_cond = .init;
        self.active = @import("atomic.zig").Value(bool).init(false);
        self.epoch = @import("atomic.zig").Value(u64).init(0);
        self.completed = @import("atomic.zig").Value(usize).init(0);
        self.shutdown = @import("atomic.zig").Value(bool).init(false);
        self.idle_spin = warm_idle_spin;
        if (comptime !builtin.single_threaded) {
            var idx: usize = 1;
            while (idx < requested) : (idx += 1) {
                self.threads[idx - 1] = std.Thread.spawn(.{}, workerMain, .{ self, idx }) catch break;
                self.nthreads = idx + 1;
            }
        }
    }

    fn workerMain(self: *Pool, index: usize) void {
        const io = self.io;
        var last_epoch: u64 = 0;
        while (true) {
            if (self.shutdown.load(.acquire)) return;
            if (!self.active.load(.acquire)) {
                var spins: u32 = 0;
                while (spins < self.idle_spin and !self.active.load(.acquire) and
                    !self.shutdown.load(.acquire)) : (spins += 1)
                {
                    std.atomic.spinLoopHint();
                }
                if (self.shutdown.load(.acquire)) return;
                if (!self.active.load(.acquire)) {
                    self.park_mutex.lockUncancelable(io);
                    while (!self.shutdown.load(.acquire) and !self.active.load(.acquire)) {
                        self.park_cond.waitUncancelable(io, &self.park_mutex);
                    }
                    const shut = self.shutdown.load(.acquire);
                    self.park_mutex.unlock(io);
                    if (shut) return;
                }
            }
            // Spin until a new job epoch appears (or the phase ends).
            while (self.active.load(.acquire)) {
                const cur = self.epoch.load(.acquire);
                if (cur == last_epoch) {
                    std.atomic.spinLoopHint();
                    continue;
                }
                last_epoch = cur;
                const job = self.job;
                job_depth += 1;
                job.runFn(job.ctx, index, self.nthreads);
                job_depth -= 1;
                _ = self.completed.fetchAdd(1, .release);
            }
        }
    }

    /// Begin a parallel phase; workers start spinning. Serializes phases.
    pub fn acquire(self: *Pool) void {
        if (self.nthreads <= 1) return;
        const io = self.io;
        self.run_lock.lockUncancelable(io);
        self.park_mutex.lockUncancelable(io);
        self.active.store(true, .release);
        self.park_cond.broadcast(io);
        self.park_mutex.unlock(io);
    }

    /// End the parallel phase; workers park on the condition variable again.
    pub fn release(self: *Pool) void {
        if (self.nthreads <= 1) return;
        const io = self.io;
        self.park_mutex.lockUncancelable(io);
        self.active.store(false, .release);
        self.park_mutex.unlock(io);
        self.run_lock.unlock(io);
    }

    /// Run a job across the pool; deterministic worker indices/effective count.
    pub fn run(self: *Pool, job: Job) void {
        if (self.nthreads <= 1) {
            job.runFn(job.ctx, 0, 1);
            return;
        }
        self.job = job;
        self.completed.store(0, .monotonic);
        _ = self.epoch.fetchAdd(1, .release);
        job_depth += 1;
        job.runFn(job.ctx, 0, self.nthreads);
        job_depth -= 1;
        while (self.completed.load(.acquire) < self.nthreads - 1) std.atomic.spinLoopHint();
    }
};

threadlocal var current_pool: ?*Pool = null;
threadlocal var job_depth: usize = 0;

/// Start a low-latency parallel phase on the calling thread. Returns the pool
/// that must be passed to `end`, or null when the request is serial, a phase
/// is already active on this thread, or the caller is a pool job (acquiring a
/// run lock there could deadlock on the pool the job runs on, or in a cycle
/// with another caller's pool).
pub fn begin(nthreads: usize) ?*Pool {
    if (nthreads <= 1) return null;
    if (current_pool != null or job_depth != 0 or thread_pool.inJob()) return null;
    const p = get(nthreads);
    if (p.nthreads <= 1) return null;
    p.acquire();
    current_pool = p;
    return p;
}

/// End a phase returned by `begin`. Safe to call with null.
pub fn end(pool: ?*Pool) void {
    if (pool) |p| {
        if (current_pool == p) current_pool = null;
        p.release();
    }
}

/// Active low-latency pool for the calling thread when it is outside a job
/// callback (so nested chunked regions can safely reuse it without recursive
/// dispatch).
pub fn current() ?*Pool {
    if (job_depth != 0) return null;
    return current_pool;
}

const Slot = struct {
    ready: @import("atomic.zig").Value(bool) = @import("atomic.zig").Value(bool).init(false),
    pool: Pool = .{},
};

var slots: [max_workers + 1]Slot = @splat(Slot{});
var init_lock: std.atomic.Mutex = .unlocked;

/// Return the process-lifetime spin pool for `nthreads` (clamped to max_workers).
pub fn get(nthreads: usize) *Pool {
    const n = @min(@max(nthreads, 1), max_workers);
    if (slots[n].ready.load(.acquire)) return &slots[n].pool;
    while (!init_lock.tryLock()) std.atomic.spinLoopHint();
    defer init_lock.unlock();
    if (!slots[n].ready.load(.acquire)) {
        slots[n].pool.init(n);
        slots[n].ready.store(true, .release);
    }
    return &slots[n].pool;
}

test "spin pool partitions deterministically and joins every job" {
    var results: [4][64]u64 = undefined;
    @memset(std.mem.asBytes(&results), 0);
    const Ctx = struct {
        fn run(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const out: *[4][64]u64 = @ptrCast(@alignCast(@constCast(ctx)));
            out[worker][nworkers] += 1;
            var v: u64 = 0;
            var i: u64 = 0;
            while (i < 1000) : (i += 1) v = v *% 6364136223846793005 +% i +% worker;
            if (out[worker][nworkers + 1] == 0) out[worker][nworkers + 1] = v +% 1;
        }
    };
    const pool = get(4);
    try std.testing.expectEqual(@as(usize, 4), pool.nthreads);
    pool.acquire();
    defer pool.release();
    pool.run(.{ .ctx = @ptrCast(&results), .runFn = Ctx.run });
    pool.run(.{ .ctx = @ptrCast(&results), .runFn = Ctx.run });
    for (0..4) |w| try std.testing.expectEqual(@as(u64, 2), results[w][4]);
}

test "spin pool serial path is a plain call" {
    var hits: usize = 0;
    const Ctx = struct {
        fn run(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const h: *usize = @ptrCast(@alignCast(@constCast(ctx)));
            h.* += worker + nworkers;
        }
    };
    const pool = get(1);
    try std.testing.expectEqual(@as(usize, 1), pool.nthreads);
    pool.acquire();
    pool.run(.{ .ctx = @ptrCast(&hits), .runFn = Ctx.run });
    pool.release();
    try std.testing.expectEqual(@as(usize, 1), hits);
}

test "begin inside a pool job returns null instead of deadlocking" {
    if (comptime builtin.single_threaded) return error.SkipZigTest;
    const Ctx = struct {
        nested: [4]std.atomic.Value(usize) = @splat(.init(0)),

        fn run(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            _ = nworkers;
            const self: *@This() = @ptrCast(@alignCast(@constCast(ctx)));
            // The same pool's run lock is held by this job's caller.
            const p = begin(4);
            defer end(p);
            if (p == null and current() == null) _ = self.nested[worker].fetchAdd(1, .monotonic);
        }
    };
    var c: Ctx = .{};
    const pool = begin(4) orelse return error.SkipZigTest;
    pool.run(.{ .ctx = @ptrCast(&c), .runFn = Ctx.run });
    end(pool);
    for (&c.nested) |*h| try std.testing.expectEqual(@as(usize, 1), h.load(.monotonic));

    // Inside a thread-pool job too.
    var d: Ctx = .{};
    thread_pool.get(4).run(.{ .ctx = @ptrCast(&d), .runFn = Ctx.run });
    for (&d.nested) |*h| try std.testing.expectEqual(@as(usize, 1), h.load(.monotonic));
}

test "phases from several user threads serialize on one spin pool" {
    if (comptime builtin.single_threaded) return error.SkipZigTest;
    const Ctx = struct {
        sums: [4]u64 = @splat(0),

        fn run(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const self: *@This() = @ptrCast(@alignCast(@constCast(ctx)));
            self.sums[worker] += worker + nworkers;
        }

        fn caller(bad: *std.atomic.Value(bool)) void {
            for (0..100) |_| {
                var c: @This() = .{};
                const p = begin(4) orelse {
                    bad.store(true, .monotonic);
                    return;
                };
                p.run(.{ .ctx = @ptrCast(&c), .runFn = run });
                p.run(.{ .ctx = @ptrCast(&c), .runFn = run });
                end(p);
                for (c.sums, 0..) |s, w| {
                    if (s != 2 * (w + 4)) bad.store(true, .monotonic);
                }
            }
        }
    };
    var bad = std.atomic.Value(bool).init(false);
    var threads: [4]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, Ctx.caller, .{&bad});
    for (threads) |t| t.join();
    try std.testing.expect(!bad.load(.monotonic));
}
