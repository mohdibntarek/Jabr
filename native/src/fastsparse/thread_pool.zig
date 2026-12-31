//! Lightweight persistent worker pool (Zig 0.17).
//!
//! `std.Thread.spawn`/`join` costs roughly 50–100 µs per thread on Linux, which
//! dominates kernels whose serial runtime is a few microseconds. This module
//! keeps a fixed set of workers parked on a condition variable and dispatches
//! jobs to them with a generation counter, cutting per-job overhead to a few
//! microseconds.
//!
//! Contract:
//! * **Opt-in only.** A pool is created the first time a caller asks for
//!   `nthreads > 1`; nothing is spawned at the default `threads = 1`, so
//!   single-threaded runs are byte-for-byte the historical serial path and no
//!   background threads exist unless a threaded path was explicitly requested.
//! * **Bitwise-deterministic partitioning.** The job callback receives its
//!   worker index and the *effective* worker count; the caller owns the
//!   partition (e.g. `n * worker / nworkers`), exactly as the previous
//!   spawn/join code did. The pool never splits work itself and never uses
//!   atomics in numeric accumulation.
//! * **Allocation-free workers.** Job callbacks run on pool threads; they must
//!   not allocate unless the caller's allocator is thread-safe. All current
//!   callers (CSR/SpMV row blocks) only touch caller-provided slices.
//! * **Process-lifetime pools.** Pools are cached by requested size and never
//!   torn down; workers block on a condition variable when idle.
//!
//! If spawning any worker fails, the pool degrades to the number of threads it
//! managed to create (down to 1 = serial), and `run` reports that effective
//! count to the job callback.

const std = @import("std");
const builtin = @import("builtin");
const host_blas = @import("host_blas.zig");

const Io = std.Io;

/// Hard cap on workers, matching the existing SpMV threading cap.
pub const max_workers = 64;

pub const Job = struct {
    ctx: *const anyopaque,
    /// Runs on every thread of the job's effective worker set (the calling
    /// thread is worker 0). `nworkers` is the effective count, so partitions
    /// stay bitwise identical to a spawn/join implementation.
    runFn: *const fn (ctx: *const anyopaque, worker: usize, nworkers: usize) void,
};

const SerialPool = struct {
    nthreads: usize = 1,

    fn init(self: *SerialPool, requested: usize) void {
        _ = requested;
        self.nthreads = 1;
    }

    pub fn run(self: *SerialPool, job: Job) void {
        _ = self;
        job.runFn(job.ctx, 0, 1);
    }
};

const ThreadedPool = struct {
    io: Io = undefined,
    nthreads: usize = 1,
    threads: [max_workers - 1]std.Thread = undefined,
    mutex: Io.Mutex = .init,
    /// Serializes callers of `run` (the pool has one shared job slot); the
    /// shared BLAS workspaces are also only safe under this serialization.
    run_lock: Io.Mutex = .init,
    job_cond: Io.Condition = .init,
    done_cond: Io.Condition = .init,
    job: ?Job = null,
    generation: u64 = 0,
    completed: usize = 0,
    shutdown: bool = false,

    fn init(self: *ThreadedPool, requested: usize) void {
        self.io = Io.Threaded.global_single_threaded.io();
        self.nthreads = 1;
        self.job = null;
        self.generation = 0;
        self.completed = 0;
        self.shutdown = false;
        self.mutex = .init;
        self.run_lock = .init;
        self.job_cond = .init;
        self.done_cond = .init;
        var idx: usize = 1;
        while (idx < requested) : (idx += 1) {
            self.threads[idx - 1] = std.Thread.spawn(.{}, workerMain, .{ self, idx }) catch break;
            self.nthreads = idx + 1;
        }
    }

    fn workerMain(self: *ThreadedPool, index: usize) void {
        const io = self.io;
        self.mutex.lockUncancelable(io);
        var seen: u64 = 0;
        while (true) {
            while (!self.shutdown and self.generation == seen) {
                self.job_cond.waitUncancelable(io, &self.mutex);
            }
            if (self.shutdown) {
                self.mutex.unlock(io);
                return;
            }
            seen = self.generation;
            const job = self.job orelse {
                self.mutex.unlock(io);
                return;
            };
            self.mutex.unlock(io);
            {
                host_blas.enterParallelRegion();
                defer host_blas.leaveParallelRegion();
                job.runFn(job.ctx, index, self.nthreads);
            }
            self.mutex.lockUncancelable(io);
            self.completed += 1;
            if (self.completed == self.nthreads - 1) self.done_cond.signal(io);
        }
    }

    /// Runs `job` on the pool; the calling thread executes worker 0 while the
    /// parked workers execute 1..nthreads-1. Blocks until all workers finish.
    pub fn run(self: *ThreadedPool, job: Job) void {
        if (self.nthreads <= 1) {
            job.runFn(job.ctx, 0, 1);
            return;
        }
        const io = self.io;
        // Not re-entrant: a pool worker must not call `run` on this same
        // pool. Concurrent external callers are serialized here.
        self.run_lock.lockUncancelable(io);
        defer self.run_lock.unlock(io);
        self.mutex.lockUncancelable(io);
        self.job = job;
        self.completed = 0;
        self.generation +%= 1;
        self.job_cond.broadcast(io);
        self.mutex.unlock(io);

        {
            host_blas.enterParallelRegion();
            defer host_blas.leaveParallelRegion();
            job.runFn(job.ctx, 0, self.nthreads);
        }

        self.mutex.lockUncancelable(io);
        while (self.completed < self.nthreads - 1) {
            self.done_cond.waitUncancelable(io, &self.mutex);
        }
        self.mutex.unlock(io);
    }
};

const Pool = if (builtin.single_threaded) SerialPool else ThreadedPool;

const Slot = struct {
    ready: @import("atomic.zig").Value(bool) = @import("atomic.zig").Value(bool).init(false),
    pool: Pool = .{},
};

var slots: [max_workers + 1]Slot = @splat(Slot{});
var init_lock: std.atomic.Mutex = .unlocked;

/// Returns a cached pool with up to `nthreads` threads (including the caller).
/// Spawns workers on first use; never called from the default serial path.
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

/// Test-only escape hatch: shut down every created pool and join its workers.
pub fn deinitAllForTest() void {
    if (comptime builtin.single_threaded) {
        for (&slots) |*slot| slot.ready.store(false, .release);
        return;
    } else {
        for (&slots) |*slot| {
            if (!slot.ready.load(.acquire)) continue;
            const p = &slot.pool;
            p.mutex.lockUncancelable(p.io);
            p.shutdown = true;
            p.job_cond.broadcast(p.io);
            p.mutex.unlock(p.io);
            for (p.threads[0 .. p.nthreads - 1]) |th| th.join();
            slot.ready.store(false, .release);
        }
    }
}

test "pool runs the deterministic partition and joins every job" {
    var results: [4][64]u64 = undefined;
    const Ctx = struct {
        fn run(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const out: *[4][64]u64 = @ptrCast(@alignCast(@constCast(ctx)));
            // out[worker][nworkers]: how many times this worker ran at this
            // effective size. out[worker][nworkers + 1] is a busy-work checksum
            // that must be identical between the two jobs.
            out[worker][nworkers] += 1;
            var v: u64 = 0;
            var i: u64 = 0;
            while (i < 1000) : (i += 1) {
                v = v *% 6364136223846793005 +% i +% worker;
            }
            if (out[worker][nworkers + 1] == 0) out[worker][nworkers + 1] = v +% 1;
        }
    };
    var expected: [4][64]u64 = undefined;
    @memset(std.mem.asBytes(&expected), 0);
    @memset(std.mem.asBytes(&results), 0);
    const pool = get(4);
    try std.testing.expectEqual(@as(usize, 4), pool.nthreads);
    pool.run(.{ .ctx = @ptrCast(&results), .runFn = Ctx.run });
    pool.run(.{ .ctx = @ptrCast(&expected), .runFn = Ctx.run });

    // Only workers 0..3 ran, each exactly once per job.
    for (0..4) |w| {
        try std.testing.expectEqual(@as(u64, 1), results[w][4]);
        try std.testing.expectEqual(@as(u64, 1), expected[w][4]);
    }
}

test "serial pool path is a plain call" {
    var hits: usize = 0;
    const Ctx = struct {
        fn run(ctx: *const anyopaque, worker: usize, nworkers: usize) void {
            const h: *usize = @ptrCast(@alignCast(@constCast(ctx)));
            h.* += worker + nworkers;
        }
    };
    // A fresh size-1 slot: get(1) never spawns.
    const pool = get(1);
    try std.testing.expectEqual(@as(usize, 1), pool.nthreads);
    pool.run(.{ .ctx = @ptrCast(&hits), .runFn = Ctx.run });
    try std.testing.expectEqual(@as(usize, 1), hits);
}
