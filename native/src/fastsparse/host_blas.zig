//! Host-BLAS thread-count policy for the native dense/front kernels.
//!
//! In libjabr this policy is inert: no host BLAS/LAPACK is ever resolved
//! (`loadFn`/`resolveControl` return null and `gateOn` is false), so every
//! guard is a no-op and the sparse factorizations run entirely on the native
//! blas3 kernels. The description below documents the retained design.
//!
//! Julia's OpenBLAS backend is configured from the process environment
//! (`OPENBLAS_NUM_THREADS`), and the C ABI has no per-call thread count.  When
//! a caller requests 4/8 native threads the ambient host BLAS is therefore
//! also 4/8-threaded, which makes the many small/medium `dpotrf`/`dsyrk`/
//! `dgemm`/`dtrsm`/`dgeqrf` front calls pay OpenBLAS pool wake-up and barrier
//! costs, and — inside an explicitly parallel native region — oversubscribes
//! the pinned cores (Zig workers + OpenBLAS workers).  Conversely, a few
//! genuinely large calls (`dgeqp3` on a 1600² rank-revealing QR, large
//! `dgemm`/`dgeqrf` panels) do benefit from the ambient host threads.
//!
//! This module centralizes the policy:
//!   * a deterministic work gate per BLAS/LAPACK operation; below the gate,
//!     and unconditionally inside a native parallel region, host BLAS calls
//!     run with one host thread;
//!   * above the gate and outside a parallel region they keep the ambient
//!     `OPENBLAS_NUM_THREADS` count;
//!   * the original count is restored at the end of the top-level C-API
//!     factorization session (or parallel region), so the process-wide
//!     `BLAS.set_num_threads` setting is never permanently modified.
//!
//! Concurrency: single-thread calls share one state `g_lowered` batch.  The
//! first single-thread caller temporarily lowers the host count; subsequent
//! single-thread callers join the same batch and execute concurrently on their
//! own cores (important for the Cholesky/multifrontal/multithreaded front
//! workers).  Inside a top-level C-API session the lowering stays sticky
//! between consecutive small calls (avoiding OpenBLAS set/restore churn); the
//! last session/parallel region restores the ambient count.  Ambient-count
//! calls wait for active single-thread calls to drain (or restore the
//! session-sticky count for the duration of the large call), so a temporary
//! lowering never changes another call's thread count mid-flight.  The default
//! single-thread process (`OPENBLAS_NUM_THREADS=1`) never changes the count and
//! only pays an uncontended mutex check.  `JABR_HOST_THREAD_GATE=0`
//! disables the policy (diagnostic A/B against the old ambient behaviour).
//!
//! Thread-local `parallel_depth` is maintained by `thread_pool.zig` and the
//! raw-spawn drivers.  Host calls made by a worker of an explicitly parallel
//! region therefore never nest host threads inside the native worker budget.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const is_wasm = builtin.cpu.arch == .wasm32 or builtin.cpu.arch == .wasm64 or builtin.single_threaded;

const SetThreadsFn = *const fn (c_int) callconv(.c) void;
const GetThreadsFn = *const fn () callconv(.c) c_int;

pub const Op = enum {
    potrf,
    getrf,
    gemm,
    syrk,
    trsm,
    gemv,
    geqrf,
    ormqr,
    geqp3,
    tpsv,
    gesvd,
};

/// Minimum multiply-add estimate for an operation to keep the ambient host
/// thread count.  Values below run on one host thread.  The thresholds are
/// derived from pinned 1/4/8-thread OpenBLAS sweeps (sizes where the host
/// pool cost is repaid) and kept conservative because real factorization
/// calls are separated by scalar work, so the OpenBLAS workers may be asleep
/// between calls.
fn workThreshold(op: Op) u128 {
    return switch (op) {
        // n³/6: host potrf wins above ~n=360 on 4/8 threads (pinned sweeps;
        // 3-D mtl5 root fronts are ~400 wide).
        .potrf => 8_000_000,
        // m·n·min(m,n)/3: conservative; LU front panels stay single-threaded.
        .getrf => 20_000_000,
        // m·n·k: medium front Schur/GEMM updates are cheaper on one thread.
        .gemm => 4_000_000,
        // len²·k/2: lower-triangle symm rank-k.
        .syrk => 1_000_000,
        // m·w²/2: triangular solve with a w×w factor.
        .trsm => 256_000,
        // 2·m·n: GEMV is bandwidth-bound; avoid pool wake-ups.
        .gemv => 4_000_000,
        // m·n·min(m,n): LAPACK Householder QR.
        .geqrf => 60_000_000,
        // m·n·k: applying k reflectors to n columns.
        .ormqr => 8_000_000,
        // m·n·min(m,n): pivoted QR; large rank-revealing fronts benefit.
        .geqp3 => 350_000_000,
        // n²/2 per RHS.
        .tpsv => 64_000_000,
        // m·n·min(m,n).
        .gesvd => 64_000_000,
    };
}

/// `work` is the caller's multiply-add estimate for the operation.
pub fn worthwhile(op: Op, work: u128) bool {
    return work >= workThreshold(op);
}

fn blasIo() Io {
    return Io.Threaded.global_single_threaded.io();
}

var g_mutex: Io.Mutex = .init;
var g_cond: Io.Condition = .init;
/// Active single-thread calls sharing the lowered host count.
var g_single_active: usize = 0;
/// Active ambient-count calls.
var g_ambient_active: usize = 0;
/// Threads currently inside an explicit native parallel region.
var g_parallel_threads: usize = 0;
/// Active top-level C-API factorization sessions (keeps the temporary
/// single-thread lowering sticky across consecutive small host calls).
var g_session_count: usize = 0;
/// Threads currently inside an `enterForceSingle` scope (lowered once at scope
/// entry instead of lowering around every individual host call).
var g_force_threads: usize = 0;
/// The host count is temporarily lowered to 1; `g_lowered_prev` restores it.
var g_lowered: bool = false;
var g_lowered_atomic = @import("atomic.zig").Value(bool).init(false);
var g_lowered_prev: c_int = 1;

threadlocal var g_parallel_depth: usize = 0;
threadlocal var g_force_single_depth: usize = 0;

/// True when the calling thread is inside a native parallel region/host-BLAS guard.
pub fn inParallelRegion() bool {
    return g_parallel_depth != 0;
}

/// Pin host BLAS/LAPACK calls to one thread for the current factorization
/// scope. Native factorization backends that request >1 Zig worker use this
/// so ambient OpenBLAS teams neither oversubscribe the pinned cores nor
/// repeatedly recreate their thread pool mid-factorization when small/large
/// host calls alternate. The lowering is performed once at scope entry (and
/// restored at exit) so per-call `guard` invocations become lock-free no-ops.
pub fn enterForceSingle() void {
    g_force_single_depth += 1;
    if (g_force_single_depth == 1 and gateOn()) {
        if (control()) |ctrl| {
            const fd = blasIo();
            g_mutex.lockUncancelable(fd);
            while (g_ambient_active != 0) g_cond.waitUncancelable(fd, &g_mutex);
            if (!g_lowered) {
                const cur = ctrl.get_fn();
                if (cur != 1) {
                    g_lowered_prev = cur;
                    ctrl.set_fn(1);
                    g_lowered = true;
                }
            }
            g_force_threads += 1;
            g_mutex.unlock(fd);
        }
    }
}

/// Leave the force-single scope entered by `enterForceSingle`.
pub fn leaveForceSingle() void {
    std.debug.assert(g_force_single_depth != 0);
    g_force_single_depth -= 1;
    if (g_force_single_depth == 0 and gateOn()) {
        if (control()) |ctrl| {
            const fd = blasIo();
            g_mutex.lockUncancelable(fd);
            if (g_force_threads > 0) g_force_threads -= 1;
            restoreIfIdleLocked(ctrl, fd);
            g_mutex.unlock(fd);
        }
    }
}

fn restoreIfIdleLocked(ctrl: ?Control, fd: Io) void {
    if (g_lowered and g_parallel_threads == 0 and g_single_active == 0 and
        g_ambient_active == 0 and g_session_count == 0 and g_force_threads == 0)
    {
        if (ctrl) |c| c.set_fn(g_lowered_prev);
        g_lowered = false;
        g_lowered_atomic.store(false, .release);
        g_cond.broadcast(fd);
    }
}

/// Scope a top-level factorization. Inside a session consecutive small host
/// calls share one temporary lowering to one thread instead of restoring and
/// re-lowering OpenBLAS around every front call; the ambient count is restored
/// by the last session's `end`.
pub const Session = struct {
    active: bool = false,

    /// End a host-BLAS session; restores ambient thread count when idle.
    pub fn end(self: *Session) void {
        if (!self.active) return;
        self.active = false;
        endSession();
    }
};

/// Begin a top-level C-API factorization session (sticky single-thread lowering).
pub fn beginSession() Session {
    if (gateOn()) {
        if (control()) |ctrl| {
            if (!g_lowered_atomic.load(.acquire) and ctrl.get_fn() == 1)
                return .{};
        }
        const fd = blasIo();
        g_mutex.lockUncancelable(fd);
        g_session_count += 1;
        g_mutex.unlock(fd);
        return .{ .active = true };
    }
    return .{};
}

fn endSession() void {
    const ctrl = control();
    const fd = blasIo();
    g_mutex.lockUncancelable(fd);
    if (g_session_count > 0) g_session_count -= 1;
    restoreIfIdleLocked(ctrl, fd);
    g_mutex.unlock(fd);
}

/// Entering a native parallel region lowers the host BLAS count once for the
/// whole region (not once per small host call) and keeps it lowered until the
/// last participating thread leaves.  Re-entrant/nested regions on the same
/// thread only increment the thread-local depth.
pub fn enterParallelRegion() void {
    if (g_parallel_depth == 0 and gateOn()) {
        if (control()) |ctrl| {
            const fd = blasIo();
            g_mutex.lockUncancelable(fd);
            while (g_ambient_active != 0) g_cond.waitUncancelable(fd, &g_mutex);
            if (!g_lowered) {
                const cur = ctrl.get_fn();
                if (cur != 1) {
                    g_lowered_prev = cur;
                    g_lowered_atomic.store(true, .release);
                    ctrl.set_fn(1);
                    g_lowered = true;
                }
            }
            g_parallel_threads += 1;
            g_mutex.unlock(fd);
            g_parallel_depth += 1;
            return;
        }
    }
    g_parallel_depth += 1;
}

/// Lightweight per-job marker for spin-pool workers: marks this thread as
/// inside a native parallel region (so host calls stay single-threaded) without
/// taking the process-global host-BLAS mutex on every fine-grained job. The
/// spin phase's top-level session/region still owns the ambient thread-count
/// policy.
pub fn enterParallelRegionLight() void {
    g_parallel_depth += 1;
}

/// Leave a lightweight per-job parallel marker.
pub fn leaveParallelRegionLight() void {
    std.debug.assert(g_parallel_depth != 0);
    g_parallel_depth -= 1;
}

/// Leave a native parallel region, restoring host BLAS when idle.
pub fn leaveParallelRegion() void {
    std.debug.assert(g_parallel_depth != 0);
    g_parallel_depth -= 1;
    if (g_parallel_depth == 0 and gateOn()) {
        if (control()) |ctrl| {
            const fd = blasIo();
            g_mutex.lockUncancelable(fd);
            if (g_parallel_threads > 0) g_parallel_threads -= 1;
            if (g_parallel_threads == 0) g_cond.broadcast(fd);
            restoreIfIdleLocked(ctrl, fd);
            g_mutex.unlock(fd);
        }
    }
}

var g_gate_state = @import("atomic.zig").Value(u8).init(0);

fn gateOn() bool {
    return false;
}

const Control = struct {
    set_fn: SetThreadsFn,
    get_fn: GetThreadsFn,
};

var g_control: ?Control = null;
/// 0 = unresolved, 1 = resolving, 2 = resolved (present or absent).
var g_control_state = @import("atomic.zig").Value(u8).init(0);

fn loadFn(comptime T: type, handle: ?*anyopaque, name: [:0]const u8) ?T {
    _ = handle;
    _ = name;
    return null;
}

fn findOpenblas(handle: ?*anyopaque) ?Control {
    if (comptime is_wasm) {
        return null;
    } else {
        const set64 = loadFn(SetThreadsFn, handle, "openblas_set_num_threads64_");
        const get64 = loadFn(GetThreadsFn, handle, "openblas_get_num_threads64_");
        if (set64 != null and get64 != null) return .{ .set_fn = set64.?, .get_fn = get64.? };
        const set32 = loadFn(SetThreadsFn, handle, "openblas_set_num_threads");
        const get32 = loadFn(GetThreadsFn, handle, "openblas_get_num_threads");
        if (set32 != null and get32 != null) return .{ .set_fn = set32.?, .get_fn = get32.? };
        return null;
    }
}

fn findLbt(handle: ?*anyopaque) ?Control {
    if (comptime is_wasm) {
        return null;
    } else {
        const set = loadFn(SetThreadsFn, handle, "lbt_set_num_threads");
        const get = loadFn(GetThreadsFn, handle, "lbt_get_num_threads");
        if (set != null and get != null) return .{ .set_fn = set.?, .get_fn = get.? };
        return null;
    }
}

fn openNamed(names: []const [:0]const u8) ?*anyopaque {
    _ = names;
    return null;
}

fn resolveControl() ?Control {
    return null;
}

fn control() ?Control {
    if (comptime is_wasm) {
        return null;
    } else {
        const s = g_control_state.load(.acquire);
        if (s == 2) return g_control;
        if (g_control_state.cmpxchgStrong(0, 1, .acq_rel, .acquire) == null) {
            g_control = resolveControl();
            g_control_state.store(2, .release);
            return g_control;
        }
        while (g_control_state.load(.acquire) != 2) std.Thread.yield() catch {};
        return g_control;
    }
}

pub const Guard = struct {
    /// 0 = no-op, 1 = single-thread batch, 2 = ambient batch.
    state: u8 = 0,

    /// Release one host-BLAS thread-policy guard acquired by `guard()`.
    pub fn end(self: *Guard) void {
        if (self.state == 0) return;
        const ctrl = control();
        const fd = blasIo();
        g_mutex.lockUncancelable(fd);
        if (self.state == 1) {
            g_single_active -= 1;
            if (g_single_active == 0) {
                g_cond.broadcast(fd);
                restoreIfIdleLocked(ctrl, fd);
            }
        } else {
            g_ambient_active -= 1;
            if (g_ambient_active == 0) g_cond.broadcast(fd);
        }
        g_mutex.unlock(fd);
        self.* = .{};
    }
};

/// Acquire the host BLAS thread policy for one host call.  Always pair with
/// `Guard.end()` (use `defer`) before returning from the call.
pub fn guard(op: Op, work: u128) Guard {
    if (!gateOn()) return .{};
    // Inside an explicit native parallel region or a force-single scope the
    // host count is already lowered once for the whole scope; per-call locking
    // here serialized worker host-BLAS calls on one global mutex.
    if (inParallelRegion() or g_force_single_depth != 0) return .{};
    const ctrl = control() orelse return .{};
    if (!g_lowered_atomic.load(.acquire) and ctrl.get_fn() == 1) return .{};
    const force_single = !worthwhile(op, work);
    const fd = blasIo();
    g_mutex.lockUncancelable(fd);
    if (force_single or g_force_threads != 0) {
        while (g_ambient_active != 0) g_cond.waitUncancelable(fd, &g_mutex);
        if (!g_lowered) {
            const cur = ctrl.get_fn();
            if (cur != 1) {
                g_lowered_prev = cur;
                g_lowered_atomic.store(true, .release);
                ctrl.set_fn(1);
                g_lowered = true;
            }
        }
        g_single_active += 1;
        g_mutex.unlock(fd);
        return .{ .state = 1 };
    }
    while (true) {
        if (g_single_active != 0) {
            g_cond.waitUncancelable(fd, &g_mutex);
            continue;
        }
        if (g_parallel_threads != 0 and g_lowered) {
            g_cond.waitUncancelable(fd, &g_mutex);
            continue;
        }
        if (g_lowered) {
            // Session-sticky lowering: temporarily restore the ambient count
            // for this large host call.
            if (g_lowered_prev != 1) ctrl.set_fn(g_lowered_prev);
            g_lowered = false;
            g_lowered_atomic.store(false, .release);
        }
        break;
    }
    g_ambient_active += 1;
    g_mutex.unlock(fd);
    return .{ .state = 2 };
}
