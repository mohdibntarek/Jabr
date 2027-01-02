//! C ABI for the Jabr kernels (`libjabr`), declared in `include/jabr.h`.
//!
//! Every scalar type `T` gets one set of functions named `jabr_<t>_<op>`
//! where `<t>` is `f16`, `f32`, `f64`, `f80`, `f128` or the complex
//! counterparts `c16`, `c32`, `c64`, `c80`, `c128` (`{re, im}` pairs of the
//! matching real type). Matrices are passed as `jabr_matrix` descriptors in
//! row- or column-major layout with an explicit leading dimension, so any
//! language that can share a buffer can call the kernels without copies.
//! Scalars are passed by pointer, which keeps the ABI uniform for `f80`,
//! `f128` and complex types. Every kernel returns a `jabr_status` code.
//!
//! `f80`/`f128` also get scalar helpers (`add`, `mul`, `parse`, `format`,
//! ...) so foreign languages without a native 80/128-bit float (Julia's
//! `Jabr.Zig.Float80`/`Float128`) can mirror Zig's arithmetic bit for bit.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const types_spec = @import("types_spec.zig");
const jabr = @import("jabr.zig");
const factorizations = @import("factorizations.zig");
const spectral = @import("spectral.zig");
const sparse_mod = @import("sparse.zig");
const fastapi = @import("fastsparse/api.zig");

/// Matrix descriptor shared with C (`jabr_matrix`).
pub const Mat = extern struct {
    data: ?*anyopaque,
    rows: usize,
    cols: usize,
    ld: usize,
    /// 0 = row-major, 1 = column-major.
    layout: c_int,
};

/// Vector descriptor shared with C (`jabr_vector`): `data` points at the
/// lowest-addressed element; `inc` is the signed stride (BLAS semantics).
pub const Vec = extern struct {
    data: ?*anyopaque,
    len: usize,
    inc: isize,
};

/// Sparse CSC matrix descriptor shared with C (`jabr_sparse_csc`): 0-based
/// column pointers of length `cols + 1`, row indices of length `nnz` sorted
/// ascending within each column, and `nnz` values of the scalar type.
pub const SparseCsc = extern struct {
    data: ?*const anyopaque,
    colptr: ?[*]const usize,
    rowval: ?[*]const usize,
    rows: usize,
    cols: usize,
    nnz: usize,
};

pub const Status = enum(c_int) {
    ok = 0,
    out_of_memory = 1,
    dimension_mismatch = 2,
    invalid_thread_count = 3,
    invalid_argument = 4,
    singular = 5,
    not_positive_definite = 6,
    no_convergence = 7,
};

fn code(e: jabr.Error) c_int {
    return @backingInt(switch (e) {
        error.OutOfMemory => Status.out_of_memory,
        error.DimensionMismatch => Status.dimension_mismatch,
        error.InvalidThreadCount => Status.invalid_thread_count,
        error.InvalidArgument, error.AllocatorRequired => Status.invalid_argument,
        error.Singular => Status.singular,
        error.NotPositiveDefinite => Status.not_positive_definite,
        error.NoConvergence => Status.no_convergence,
    });
}

const ok: c_int = @backingInt(Status.ok);
const bad: c_int = @backingInt(Status.invalid_argument);

// WebAssembly builds use the wasm allocator (no libc). `smp_allocator`
// requires a multi-threaded build, so single-threaded native builds use libc's
// allocator.
const allocator = if (builtin.cpu.arch.isWasm())
    std.heap.wasm_allocator
else if (builtin.single_threaded)
    std.heap.c_allocator
else
    std.heap.smp_allocator;

// The worker pool only needs thread-safe mutex/condition operations, which
// the statically initialized instance provides without installing signal
// handlers in the host process. The library links libc (see build.zig), so
// the pool's `std.Thread` workers are pthreads; Zig's raw clone threads hang
// inside a glibc host such as Julia. WASI builds are single-threaded and
// use the no-I/O implementation so the module has no host imports and runs
// in browsers and every JavaScript runtime.
fn libIo() std.Io {
    if (builtin.cpu.arch.isWasm()) return std.Io.failing;
    return std.Io.Threaded.global_single_threaded.io();
}

fn Api(comptime T: type) type {
    const B = jabr.Blas3(T);
    return struct {
        const Handle = struct { ws: B.Workspace };

        fn handle(p: ?*anyopaque) ?*B.Workspace {
            const h: *Handle = @ptrCast(@alignCast(p orelse return null));
            return &h.ws;
        }

        fn layoutOf(l: c_int) ?jabr.Layout {
            return switch (l) {
                0 => .row_major,
                1 => .col_major,
                else => null,
            };
        }

        /// Whether a `rows x cols` descriptor with leading dimension `ld`
        /// spans an addressable byte range, zero-extent descriptors included
        /// (see `matrix.descriptorFits`). A too-small `ld` is left to the
        /// kernels, which report it as a dimension mismatch.
        fn spanFits(comptime E: type, rows: usize, cols: usize, ld: usize, lay: jabr.Layout) bool {
            return jabr.matrix.descriptorFits(E, rows, cols, ld, lay);
        }

        fn ref(m: ?*const Mat) ?B.MatRef {
            const d = m orelse return null;
            const lay = layoutOf(d.layout) orelse return null;
            if (d.data == null and d.rows != 0 and d.cols != 0) return null;
            if (!spanFits(T, d.rows, d.cols, d.ld, lay)) return null;
            const p: [*]const T = if (d.data) |q| @ptrCast(@alignCast(q)) else @ptrFromInt(@alignOf(T));
            return .{ .ptr = p, .rows = d.rows, .cols = d.cols, .ld = d.ld, .layout = lay };
        }

        fn mut(m: ?*const Mat) ?B.MatMut {
            const r = ref(m) orelse return null;
            return .{ .ptr = @constCast(r.ptr), .rows = r.rows, .cols = r.cols, .ld = r.ld, .layout = r.layout };
        }

        fn opFlags(op: c_int) ?[2]bool {
            if (op < 0 or op > 3) return null;
            return .{ op & 1 != 0, op & 2 != 0 };
        }

        fn status(r: jabr.Error!void) c_int {
            r catch |e| return code(e);
            return ok;
        }

        fn workspaceCreate(max_threads: usize, out: ?*?*anyopaque) callconv(.c) c_int {
            const o = out orelse return bad;
            o.* = null;
            const h = allocator.create(Handle) catch return code(error.OutOfMemory);
            h.ws = B.Workspace.init(allocator, libIo(), max_threads) catch |e| {
                allocator.destroy(h);
                return code(e);
            };
            o.* = h;
            return ok;
        }

        fn workspaceDestroy(ws: ?*anyopaque) callconv(.c) void {
            const h: *Handle = @ptrCast(@alignCast(ws orelse return));
            h.ws.deinit();
            allocator.destroy(h);
        }

        fn workspaceMaxThreads(ws: ?*anyopaque) callconv(.c) usize {
            const w = handle(ws) orelse return 0;
            return w.max_threads;
        }

        fn gemm(ws: ?*anyopaque, c: ?*const Mat, a: ?*const Mat, op_a: c_int, b: ?*const Mat, op_b: c_int, alpha: ?*const T, beta: ?*const T, threads: usize) callconv(.c) c_int {
            const w = handle(ws) orelse return bad;
            const cm = mut(c) orelse return bad;
            const am = ref(a) orelse return bad;
            const bm = ref(b) orelse return bad;
            const fa = opFlags(op_a) orelse return bad;
            const fb = opFlags(op_b) orelse return bad;
            const al = (alpha orelse return bad).*;
            const be = (beta orelse return bad).*;
            return status(B.gemmStrided(w, cm, am, fa[0], fa[1], bm, fb[0], fb[1], al, be, threads));
        }

        fn rankk(ws: ?*anyopaque, c: ?*const Mat, upper: c_int, herm: c_int, a: ?*const Mat, op_a: c_int, b: ?*const Mat, op_b: c_int, alpha: ?*const T, beta: ?*const T, threads: usize) callconv(.c) c_int {
            const w = handle(ws) orelse return bad;
            const cm = mut(c) orelse return bad;
            const am = ref(a) orelse return bad;
            const bm: ?B.MatRef = if (b == null) null else (ref(b) orelse return bad);
            const fa = opFlags(op_a) orelse return bad;
            const fb = opFlags(op_b) orelse return bad;
            const al = (alpha orelse return bad).*;
            const be = (beta orelse return bad).*;
            return status(B.rankkStrided(w, cm, upper != 0, herm != 0, am, fa[0], fa[1], bm, fb[0], fb[1], al, be, threads));
        }

        fn symm(ws: ?*anyopaque, c: ?*const Mat, a: ?*const Mat, upper: c_int, herm: c_int, conj_a: c_int, b: ?*const Mat, op_b: c_int, alpha: ?*const T, beta: ?*const T, side_left: c_int, threads: usize) callconv(.c) c_int {
            const w = handle(ws) orelse return bad;
            const cm = mut(c) orelse return bad;
            const am = ref(a) orelse return bad;
            const bm = ref(b) orelse return bad;
            const fb = opFlags(op_b) orelse return bad;
            const al = (alpha orelse return bad).*;
            const be = (beta orelse return bad).*;
            return status(B.symmStrided(w, cm, am, upper != 0, herm != 0, conj_a != 0, bm, fb[0], fb[1], al, be, side_left != 0, threads));
        }

        fn tri(comptime is_trmm: bool) type {
            return struct {
                fn f(ws: ?*anyopaque, a: ?*const Mat, upper: c_int, op_a: c_int, unit: c_int, x: ?*const Mat, alpha: ?*const T, side_left: c_int, threads: usize) callconv(.c) c_int {
                    const w = handle(ws) orelse return bad;
                    const am = ref(a) orelse return bad;
                    const xm = mut(x) orelse return bad;
                    const fa = opFlags(op_a) orelse return bad;
                    const al = (alpha orelse return bad).*;
                    return status(B.triStrided(w, am, upper != 0, fa[0], fa[1], unit != 0, xm, al, side_left != 0, is_trmm, threads));
                }
            };
        }

        // ------------------------------------------------------------------
        // GEMMT and BLAS levels 1/2
        // ------------------------------------------------------------------

        const V12 = jabr.Blas12(T);
        const Rl = V12.Real;

        fn gemmt(ws: ?*anyopaque, c: ?*const Mat, upper: c_int, a: ?*const Mat, op_a: c_int, b: ?*const Mat, op_b: c_int, alpha: ?*const T, beta: ?*const T, threads: usize) callconv(.c) c_int {
            const w = handle(ws) orelse return bad;
            const cm = mut(c) orelse return bad;
            const am = ref(a) orelse return bad;
            const bm = ref(b) orelse return bad;
            const fa = opFlags(op_a) orelse return bad;
            const fb = opFlags(op_b) orelse return bad;
            const al = (alpha orelse return bad).*;
            const be = (beta orelse return bad).*;
            return status(B.gemmtStrided(w, cm, upper != 0, am, fa[0], fa[1], bm, fb[0], fb[1], al, be, threads));
        }

        fn vec(v: ?*const Vec) ?V12.Vec {
            const d = v orelse return null;
            if (d.len == 0) return .{ .data = &.{}, .len = 0, .inc = if (d.inc == 0) 1 else d.inc };
            const p: [*]T = @ptrCast(@alignCast(d.data orelse return null));
            // The strided byte span must be addressable, not merely fit
            // `usize`: a huge |inc| (PTRDIFF_MIN included) would otherwise
            // index past the buffer or wrap the address.
            if (!V12.Vec.spanFits(d.len, d.inc)) return null;
            const span = V12.Vec.spanLen(d.len, d.inc) catch return null;
            return .{ .data = p[0..span], .len = d.len, .inc = d.inc };
        }
        fn cvec(v: ?*const Vec) ?V12.ConstVec {
            const m = vec(v) orelse return null;
            return m.asConst();
        }
        fn dense(a: ?*const Mat) ?V12.Storage {
            return .{ .dense = mut(a) orelse return null };
        }
        fn band(ab: ?*const Mat, m: usize, kl: usize, ku: usize) ?V12.Storage {
            return .{ .band = .{ .ab = mut(ab) orelse return null, .m = m, .kl = kl, .ku = ku } };
        }
        fn pack(ap: ?*anyopaque, n: usize, upper: c_int) ?V12.Storage {
            if (!jabr.matrix.packedFits(T, n)) return null;
            const len = jabr.packedLen(n) catch return null;
            if (len == 0) return .{ .pack = .{ .data = &.{}, .n = n, .upper = upper != 0 } };
            const p: [*]T = @ptrCast(@alignCast(ap orelse return null));
            return .{ .pack = .{ .data = p[0..len], .n = n, .upper = upper != 0 } };
        }
        fn val(p: ?*const T) ?T {
            return (p orelse return null).*;
        }

        // Level 1
        fn dotu(x: ?*const Vec, y: ?*const Vec, out: ?*T) callconv(.c) c_int {
            const o = out orelse return bad;
            o.* = V12.dotu(cvec(x) orelse return bad, cvec(y) orelse return bad) catch |e| return code(e);
            return ok;
        }
        fn dotc(x: ?*const Vec, y: ?*const Vec, out: ?*T) callconv(.c) c_int {
            const o = out orelse return bad;
            o.* = V12.dotc(cvec(x) orelse return bad, cvec(y) orelse return bad) catch |e| return code(e);
            return ok;
        }
        fn nrm2(x: ?*const Vec, out: ?*Rl) callconv(.c) c_int {
            const o = out orelse return bad;
            o.* = V12.nrm2(cvec(x) orelse return bad) catch |e| return code(e);
            return ok;
        }
        fn asum(x: ?*const Vec, out: ?*Rl) callconv(.c) c_int {
            const o = out orelse return bad;
            o.* = V12.asum(cvec(x) orelse return bad) catch |e| return code(e);
            return ok;
        }
        /// 1-based index (BLAS convention); 0 for an empty vector.
        fn iamax(x: ?*const Vec, out: ?*usize) callconv(.c) c_int {
            const o = out orelse return bad;
            const r = V12.iamax(cvec(x) orelse return bad) catch |e| return code(e);
            o.* = if (r) |i| i + 1 else 0;
            return ok;
        }
        fn axpy(alpha: ?*const T, x: ?*const Vec, y: ?*const Vec) callconv(.c) c_int {
            return status(V12.axpy(val(alpha) orelse return bad, cvec(x) orelse return bad, vec(y) orelse return bad));
        }
        fn axpby(alpha: ?*const T, x: ?*const Vec, beta: ?*const T, y: ?*const Vec) callconv(.c) c_int {
            return status(V12.axpby(val(alpha) orelse return bad, cvec(x) orelse return bad, val(beta) orelse return bad, vec(y) orelse return bad));
        }
        fn scal(alpha: ?*const T, x: ?*const Vec) callconv(.c) c_int {
            return status(V12.scal(val(alpha) orelse return bad, vec(x) orelse return bad));
        }
        fn copy(x: ?*const Vec, y: ?*const Vec) callconv(.c) c_int {
            return status(V12.copy(cvec(x) orelse return bad, vec(y) orelse return bad));
        }
        fn swap(x: ?*const Vec, y: ?*const Vec) callconv(.c) c_int {
            return status(V12.swap(vec(x) orelse return bad, vec(y) orelse return bad));
        }
        fn rot(x: ?*const Vec, y: ?*const Vec, c: ?*const Rl, s: ?*const T) callconv(.c) c_int {
            return status(V12.rot(vec(x) orelse return bad, vec(y) orelse return bad, (c orelse return bad).*, val(s) orelse return bad));
        }
        /// In place: `a` becomes `r`, `c`/`s` receive the rotation.
        fn rotg(a: ?*T, b: ?*const T, c: ?*Rl, s: ?*T) callconv(.c) c_int {
            const ap = a orelse return bad;
            const g = V12.rotg(ap.*, val(b) orelse return bad);
            (c orelse return bad).* = g.c;
            (s orelse return bad).* = g.s;
            ap.* = g.r;
            return ok;
        }
        fn rotm(x: ?*const Vec, y: ?*const Vec, param: ?*const [5]Rl) callconv(.c) c_int {
            return status(V12.rotm(vec(x) orelse return bad, vec(y) orelse return bad, (param orelse return bad).*));
        }
        /// In place on `d1`, `d2`, `x1`; writes the 5-element `param`.
        fn rotmg(d1: ?*Rl, d2: ?*Rl, x1: ?*Rl, y1: ?*const Rl, param: ?*[5]Rl) callconv(.c) c_int {
            const p1 = d1 orelse return bad;
            const p2 = d2 orelse return bad;
            const px = x1 orelse return bad;
            const g = V12.rotmg(p1.*, p2.*, px.*, (y1 orelse return bad).*);
            p1.* = g.d1;
            p2.* = g.d2;
            px.* = g.x1;
            (param orelse return bad).* = g.param;
            return ok;
        }

        // Level 2
        fn gemv(a: ?*const Mat, op_a: c_int, x: ?*const Vec, y: ?*const Vec, alpha: ?*const T, beta: ?*const T) callconv(.c) c_int {
            const f = opFlags(op_a) orelse return bad;
            return status(V12.gemv(dense(a) orelse return bad, f[0], f[1], cvec(x) orelse return bad, val(alpha) orelse return bad, val(beta) orelse return bad, vec(y) orelse return bad));
        }
        fn gbmv(ab: ?*const Mat, m: usize, kl: usize, ku: usize, op_a: c_int, x: ?*const Vec, y: ?*const Vec, alpha: ?*const T, beta: ?*const T) callconv(.c) c_int {
            const f = opFlags(op_a) orelse return bad;
            return status(V12.gemv(band(ab, m, kl, ku) orelse return bad, f[0], f[1], cvec(x) orelse return bad, val(alpha) orelse return bad, val(beta) orelse return bad, vec(y) orelse return bad));
        }
        fn symv(a: ?*const Mat, upper: c_int, herm: c_int, conj_a: c_int, x: ?*const Vec, y: ?*const Vec, alpha: ?*const T, beta: ?*const T) callconv(.c) c_int {
            return status(V12.symv(dense(a) orelse return bad, upper != 0, herm != 0, conj_a != 0, cvec(x) orelse return bad, val(alpha) orelse return bad, val(beta) orelse return bad, vec(y) orelse return bad));
        }
        fn sbmv(ab: ?*const Mat, k: usize, upper: c_int, herm: c_int, conj_a: c_int, x: ?*const Vec, y: ?*const Vec, alpha: ?*const T, beta: ?*const T) callconv(.c) c_int {
            const d = mut(ab) orelse return bad;
            const st: V12.Storage = .{ .band = .{ .ab = d, .m = d.cols, .kl = if (upper != 0) 0 else k, .ku = if (upper != 0) k else 0 } };
            return status(V12.symv(st, upper != 0, herm != 0, conj_a != 0, cvec(x) orelse return bad, val(alpha) orelse return bad, val(beta) orelse return bad, vec(y) orelse return bad));
        }
        fn spmv(ap: ?*anyopaque, n: usize, upper: c_int, herm: c_int, conj_a: c_int, x: ?*const Vec, y: ?*const Vec, alpha: ?*const T, beta: ?*const T) callconv(.c) c_int {
            return status(V12.symv(pack(ap, n, upper) orelse return bad, upper != 0, herm != 0, conj_a != 0, cvec(x) orelse return bad, val(alpha) orelse return bad, val(beta) orelse return bad, vec(y) orelse return bad));
        }
        fn triV(comptime solve: bool) type {
            return struct {
                fn run(st: V12.Storage, upper: c_int, op_a: c_int, unit: c_int, x: ?*const Vec) c_int {
                    const f = opFlags(op_a) orelse return bad;
                    const xv = vec(x) orelse return bad;
                    if (solve) return status(V12.trsv(st, upper != 0, f[0], f[1], unit != 0, xv));
                    return status(V12.trmv(st, upper != 0, f[0], f[1], unit != 0, xv));
                }
                fn dense_(a: ?*const Mat, upper: c_int, op_a: c_int, unit: c_int, x: ?*const Vec) callconv(.c) c_int {
                    return run(dense(a) orelse return bad, upper, op_a, unit, x);
                }
                fn band_(ab: ?*const Mat, k: usize, upper: c_int, op_a: c_int, unit: c_int, x: ?*const Vec) callconv(.c) c_int {
                    const d = mut(ab) orelse return bad;
                    const st: V12.Storage = .{ .band = .{ .ab = d, .m = d.cols, .kl = if (upper != 0) 0 else k, .ku = if (upper != 0) k else 0 } };
                    return run(st, upper, op_a, unit, x);
                }
                fn pack_(ap: ?*anyopaque, n: usize, upper: c_int, op_a: c_int, unit: c_int, x: ?*const Vec) callconv(.c) c_int {
                    return run(pack(ap, n, upper) orelse return bad, upper, op_a, unit, x);
                }
            };
        }
        /// `C = alpha*S*B + beta*C` (side_left) or `alpha*B*S + beta*C`, S packed.
        fn spmm(ap: ?*anyopaque, n: usize, upper: c_int, herm: c_int, conj_a: c_int, b: ?*const Mat, c: ?*const Mat, alpha: ?*const T, beta: ?*const T, side_left: c_int) callconv(.c) c_int {
            return status(V12.symm(pack(ap, n, upper) orelse return bad, upper != 0, herm != 0, conj_a != 0, ref(b) orelse return bad, val(alpha) orelse return bad, val(beta) orelse return bad, mut(c) orelse return bad, side_left != 0));
        }
        fn triPM(comptime solve: bool) type {
            return struct {
                fn f(ap: ?*anyopaque, n: usize, upper: c_int, op_a: c_int, unit: c_int, x: ?*const Mat, alpha: ?*const T, side_left: c_int) callconv(.c) c_int {
                    const fl = opFlags(op_a) orelse return bad;
                    const st = pack(ap, n, upper) orelse return bad;
                    const xm = mut(x) orelse return bad;
                    const al = val(alpha) orelse return bad;
                    if (solve) return status(V12.trsm(st, upper != 0, fl[0], fl[1], unit != 0, xm, al, side_left != 0));
                    return status(V12.trmm(st, upper != 0, fl[0], fl[1], unit != 0, xm, al, side_left != 0));
                }
            };
        }
        fn ger(a: ?*const Mat, x: ?*const Vec, y: ?*const Vec, alpha: ?*const T, conj_y: c_int) callconv(.c) c_int {
            return status(V12.ger(mut(a) orelse return bad, cvec(x) orelse return bad, cvec(y) orelse return bad, val(alpha) orelse return bad, conj_y != 0));
        }
        fn syr(a: ?*const Mat, upper: c_int, herm: c_int, x: ?*const Vec, alpha: ?*const T) callconv(.c) c_int {
            return status(V12.syr(dense(a) orelse return bad, upper != 0, herm != 0, cvec(x) orelse return bad, val(alpha) orelse return bad));
        }
        fn spr(ap: ?*anyopaque, n: usize, upper: c_int, herm: c_int, x: ?*const Vec, alpha: ?*const T) callconv(.c) c_int {
            return status(V12.syr(pack(ap, n, upper) orelse return bad, upper != 0, herm != 0, cvec(x) orelse return bad, val(alpha) orelse return bad));
        }
        fn syr2(a: ?*const Mat, upper: c_int, herm: c_int, x: ?*const Vec, y: ?*const Vec, alpha: ?*const T) callconv(.c) c_int {
            return status(V12.syr2(dense(a) orelse return bad, upper != 0, herm != 0, cvec(x) orelse return bad, cvec(y) orelse return bad, val(alpha) orelse return bad));
        }
        fn spr2(ap: ?*anyopaque, n: usize, upper: c_int, herm: c_int, x: ?*const Vec, y: ?*const Vec, alpha: ?*const T) callconv(.c) c_int {
            return status(V12.syr2(pack(ap, n, upper) orelse return bad, upper != 0, herm != 0, cvec(x) orelse return bad, cvec(y) orelse return bad, val(alpha) orelse return bad));
        }

        // ------------------------------------------------------------------
        // Dense factorizations
        // ------------------------------------------------------------------

        fn sliceOf(comptime P: type, p: ?[*]P, len: usize) ?[]P {
            if (len == 0) return @constCast((&[_]P{})[0..]);
            const ptr = p orelse return null;
            return ptr[0..len];
        }

        fn choleskyFactor(ws: ?*anyopaque, a: ?*const Mat, l: ?*const Mat, upper: c_int, herm: c_int, check: c_int, threads: usize, info: ?*usize) callconv(.c) c_int {
            const ip = info orelse return bad;
            ip.* = 0;
            const w = handle(ws) orelse return bad;
            const am = ref(a) orelse return bad;
            const lm = mut(l) orelse return bad;
            if (threads == 0 or threads > w.max_threads) return @backingInt(Status.invalid_thread_count);
            var inf: usize = 0;
            const res = factorizations.choleskyFactor(T, w, am, lm, upper != 0, herm != 0, check != 0, threads, &inf);
            ip.* = inf;
            return status(res);
        }

        fn choleskyFactorPrepared(ws: ?*anyopaque, l: ?*const Mat, herm: c_int, check: c_int, threads: usize, info: ?*usize) callconv(.c) c_int {
            const ip = info orelse return bad;
            ip.* = 0;
            const w = handle(ws) orelse return bad;
            const lm = mut(l) orelse return bad;
            if (threads == 0 or threads > w.max_threads) return @backingInt(Status.invalid_thread_count);
            var inf: usize = 0;
            const res = factorizations.choleskyFactorPrepared(T, w, lm, herm != 0, check != 0, threads, &inf);
            ip.* = inf;
            return status(res);
        }

        fn choleskyCopyLower(ws: ?*anyopaque, src: ?*const Mat, dst: ?*const Mat, threads: usize) callconv(.c) c_int {
            const w = handle(ws) orelse return bad;
            const sm = ref(src) orelse return bad;
            const dm = mut(dst) orelse return bad;
            if (threads == 0 or threads > w.max_threads) return @backingInt(Status.invalid_thread_count);
            const res = factorizations.choleskyCopyLower(T, w, sm, dm, threads);
            return status(res);
        }

        fn symmetryCheck(ws: ?*anyopaque, a: ?*const Mat, out: ?*const Mat, threads: usize, herm: ?*c_int, sym: ?*c_int) callconv(.c) c_int {
            const hp = herm orelse return bad;
            const sp = sym orelse return bad;
            hp.* = 0;
            sp.* = 0;
            const w = handle(ws) orelse return bad;
            const am = ref(a) orelse return bad;
            const om: ?B.MatMut = if (out == null) null else (mut(out) orelse return bad);
            if (threads == 0 or threads > w.max_threads) return @backingInt(Status.invalid_thread_count);
            const r = factorizations.symmetryCheck(T, w, am, om, threads) catch |e| return code(e);
            hp.* = @intFromBool(r.herm);
            sp.* = @intFromBool(r.sym);
            return ok;
        }

        fn compactColumns(ws: ?*anyopaque, a: ?*const Mat, threads: usize) callconv(.c) c_int {
            const w = handle(ws) orelse return bad;
            const am = mut(a) orelse return bad;
            if (am.layout != .col_major) return bad;
            if (threads == 0 or threads > w.max_threads) return @backingInt(Status.invalid_thread_count);
            return status(factorizations.compactColumns(T, w, am.ptr, am.rows, am.cols, am.ld, threads));
        }

        fn LuFactor(comptime base: factorizations.IndexBase) type {
            return struct {
                fn f(ws: ?*anyopaque, a: ?*const Mat, out: ?*const Mat, piv: ?[*]usize, check: c_int, threads: usize, info: ?*usize) callconv(.c) c_int {
                    const ip = info orelse return bad;
                    ip.* = 0;
                    const w = handle(ws) orelse return bad;
                    const am = ref(a) orelse return bad;
                    const om = mut(out) orelse return bad;
                    if (threads == 0 or threads > w.max_threads) return @backingInt(Status.invalid_thread_count);
                    const kdim = @min(am.rows, am.cols);
                    const pslice = sliceOf(usize, piv, kdim) orelse return bad;
                    var inf: usize = 0;
                    const res = factorizations.luFactor(T, base, w, am, om, pslice, check != 0, threads, &inf);
                    ip.* = inf;
                    return status(res);
                }
            };
        }

        fn QrFactor(comptime base: factorizations.IndexBase) type {
            return struct {
                fn f(ws: ?*anyopaque, a: ?*const Mat, out: ?*const Mat, tau: ?[*]T, piv: ?[*]usize, pivot: c_int, threads: usize, info: ?*usize) callconv(.c) c_int {
                    const ip = info orelse return bad;
                    ip.* = 0;
                    const w = handle(ws) orelse return bad;
                    const am = ref(a) orelse return bad;
                    const om = mut(out) orelse return bad;
                    if (threads == 0 or threads > w.max_threads) return @backingInt(Status.invalid_thread_count);
                    const kdim = @min(am.rows, am.cols);
                    const tslice = sliceOf(T, tau, kdim) orelse return bad;
                    const pslice = sliceOf(usize, piv, am.cols) orelse return bad;
                    var inf: usize = 0;
                    const res = factorizations.qrFactor(T, base, w, am, om, tslice, pslice, pivot != 0, threads, &inf);
                    ip.* = inf;
                    return status(res);
                }
            };
        }

        fn LdltFactor(comptime base: factorizations.IndexBase, comptime pivot: bool) type {
            return struct {
                fn f(ws: ?*anyopaque, a: ?*const Mat, l: ?*const Mat, d: ?*const Mat, perm: ?[*]usize, block2: ?[*]u8, upper: c_int, herm: c_int, check: c_int, threads: usize, info: ?*usize) callconv(.c) c_int {
                    const ip = info orelse return bad;
                    ip.* = 0;
                    const w = handle(ws) orelse return bad;
                    const am = ref(a) orelse return bad;
                    const lm = mut(l) orelse return bad;
                    const dm = mut(d) orelse return bad;
                    if (threads == 0 or threads > w.max_threads) return @backingInt(Status.invalid_thread_count);
                    const n = am.rows;
                    const pslice = sliceOf(usize, perm, n) orelse return bad;
                    const bslice = sliceOf(u8, block2, n) orelse return bad;
                    var inf: usize = 0;
                    const res = factorizations.ldltFactor(T, base, w, am, lm, dm, pslice, bslice, upper != 0, herm != 0, pivot, check != 0, threads, &inf);
                    ip.* = inf;
                    return status(res);
                }
            };
        }

        fn eigenSym(ws: ?*anyopaque, a: ?*const Mat, values: ?[*]B.RealScalar, vectors: ?*const Mat, upper: c_int, herm: c_int, threads: usize, info: ?*usize) callconv(.c) c_int {
            const ip = info orelse return bad;
            ip.* = 0;
            const w = handle(ws) orelse return bad;
            const am = ref(a) orelse return bad;
            const n = am.rows;
            if (n != am.cols) return code(error.DimensionMismatch);
            if (threads == 0 or threads > w.max_threads) return @backingInt(Status.invalid_thread_count);
            var vmat: ?B.MatMut = null;
            if (vectors) |vp| vmat = mut(vp) orelse return bad;
            var empty: [0]B.RealScalar = .{};
            var vslice: []B.RealScalar = empty[0..];
            if (n > 0) {
                const vp = values orelse return bad;
                vslice = vp[0..n];
            }
            var inf: usize = 0;
            const res = spectral.eigenSym(T, w, am, vslice, vmat, upper != 0, herm != 0, threads, &inf);
            ip.* = inf;
            return status(res);
        }

        fn eigenGeneral(ws: ?*anyopaque, a: ?*const Mat, values: ?[*]T, vectors: ?*const Mat, threads: usize, info: ?*usize) callconv(.c) c_int {
            const ip = info orelse return bad;
            ip.* = 0;
            const w = handle(ws) orelse return bad;
            const am = ref(a) orelse return bad;
            const n = am.rows;
            if (n != am.cols) return code(error.DimensionMismatch);
            if (threads == 0 or threads > w.max_threads) return @backingInt(Status.invalid_thread_count);
            var vmat: ?B.MatMut = null;
            if (vectors) |vp| vmat = mut(vp) orelse return bad;
            var vslice: ?[*]T = null;
            if (n > 0) vslice = values orelse return bad;
            var inf: usize = 0;
            const res = spectral.eigenGeneral(T, w, am, vslice, vmat, threads, &inf);
            ip.* = inf;
            return status(res);
        }

        const RealC = if (T == f32) jabr.ComplexF32 else jabr.ComplexF64;

        fn eigenGeneralReal(ws: ?*anyopaque, a: ?*const Mat, values: ?*anyopaque, vectors: ?*const Mat, threads: usize, info: ?*usize) callconv(.c) c_int {
            if (T != f32 and T != f64) return bad;
            const ip = info orelse return bad;
            ip.* = 0;
            const w = handle(ws) orelse return bad;
            const am = ref(a) orelse return bad;
            const n = am.rows;
            if (n != am.cols) return code(error.DimensionMismatch);
            if (threads == 0 or threads > w.max_threads) return @backingInt(Status.invalid_thread_count);
            const BC = jabr.Blas3(RealC);
            var vmat: ?BC.MatMut = null;
            if (vectors) |vp| {
                const lay = layoutOf(vp.layout) orelse return bad;
                if (vp.data == null and vp.rows != 0 and vp.cols != 0) return bad;
                if (!spanFits(RealC, vp.rows, vp.cols, vp.ld, lay)) return bad;
                const p: [*]RealC = if (vp.data) |q| @ptrCast(@alignCast(q)) else @ptrFromInt(@alignOf(RealC));
                vmat = .{ .ptr = p, .rows = vp.rows, .cols = vp.cols, .ld = vp.ld, .layout = lay };
            }
            var vslice: ?[*]RealC = null;
            if (n > 0) vslice = @ptrCast(@alignCast(values orelse return bad));
            var inf: usize = 0;
            const res = spectral.eigenGeneralReal(T, RealC, w, am, vslice, vmat, threads, &inf);
            ip.* = inf;
            return status(res);
        }

        // ------------------------------------------------------------------
        // Sparse direct factorizations (0-based CSC, opaque factor handles)
        // ------------------------------------------------------------------

        const SparseKind = enum(c_int) {
            cholesky = 0,
            ldlt = 1,
            lu = 2,
            qr = 3,
        };

        // The fastsparse backend is native and multi-threaded (it spawns
        // threads and uses the SMP allocator); WebAssembly and single-threaded
        // builds use the generic sparse factorization path instead.
        const use_fast = T == f64 and !builtin.cpu.arch.isWasm() and !builtin.single_threaded;
        const SparseHandle = if (use_fast)
            union(SparseKind) {
                cholesky: fastapi.CholeskyHandle,
                ldlt: fastapi.CholeskyHandle,
                lu: fastapi.LuHandle,
                qr: fastapi.QrHandle,
            }
        else
            union(SparseKind) {
                cholesky: sparse_mod.CholeskyFactor(T, .zero),
                ldlt: sparse_mod.LdltFactor(T, .zero),
                lu: sparse_mod.LuFactor(T, .zero),
                qr: sparse_mod.QrFactor(T, .zero),
            };

        // Only referenced when `use_fast` (multi-threaded native builds, which
        // link libc).
        const fast_allocator = std.heap.c_allocator;

        fn fastView(v: sparse_mod.SparseMatrixView(T)) fastapi.View {
            return .{
                .rows = v.rows,
                .cols = v.cols,
                .colptr = v.colptr,
                .rowval = v.rowval,
                .nzval = v.nzval,
            };
        }

        fn sparseCode(e: anyerror) c_int {
            return switch (e) {
                error.OutOfMemory => @backingInt(Status.out_of_memory),
                error.DimensionMismatch => @backingInt(Status.dimension_mismatch),
                error.InvalidThreadCount => @backingInt(Status.invalid_thread_count),
                error.InvalidArgument, error.AllocatorRequired, error.BadPermutation, error.BadMatrix, error.BadSetup, error.BadFactor, error.BadWorkspace, error.BadPerm, error.SizeOverflow, error.MissingPermutation, error.EmptyMatrix, error.InvalidSize => @backingInt(Status.invalid_argument),
                error.Singular, error.SingularPivot, error.SingularFactor, error.SingularMatrix, error.StructurallySingular => @backingInt(Status.singular),
                error.NotPositiveDefinite => @backingInt(Status.not_positive_definite),
                error.NoConvergence => @backingInt(Status.no_convergence),
                else => bad,
            };
        }

        fn emptySlice(comptime P: type) []const P {
            return @constCast((&[_]P{})[0..]);
        }

        fn finiteScalar(z: T) bool {
            if (comptime @typeInfo(T) == .float) return std.math.isFinite(z);
            return std.math.isFinite(z.re) and std.math.isFinite(z.im);
        }

        fn sparseView(a: ?*const SparseCsc) ?sparse_mod.SparseMatrixView(T) {
            const d = a orelse return null;
            if (d.cols > std.math.maxInt(usize) - 1) return null;
            if (!jabr.matrix.fitsAddressSpace(usize, d.cols + 1) or
                !jabr.matrix.fitsAddressSpace(usize, d.nnz) or
                !jabr.matrix.fitsAddressSpace(T, d.nnz)) return null;
            const cp_ptr = d.colptr orelse return null;
            const cp = cp_ptr[0 .. d.cols + 1];
            const rv: []const usize = if (d.nnz == 0)
                emptySlice(usize)
            else
                (d.rowval orelse return null)[0..d.nnz];
            // Validate the whole CSC structure here so every backend sees the
            // documented invariants: colptr[0] == 0, non-decreasing column
            // pointers ending exactly at nnz, in-range row indices and
            // strictly ascending (duplicate-free) rows inside each column.
            if (cp[0] != 0 or cp[d.cols] != d.nnz) return null;
            for (0..d.cols) |j| {
                const s = cp[j];
                const e = cp[j + 1];
                if (e < s or e > d.nnz) return null;
                var p = s;
                while (p < e) : (p += 1) {
                    if (rv[p] >= d.rows) return null;
                    if (p > s and rv[p] <= rv[p - 1]) return null;
                }
            }
            const nz: []const T = if (d.nnz == 0)
                emptySlice(T)
            else blk: {
                const p = d.data orelse return null;
                const tp: [*]const T = @ptrCast(@alignCast(p));
                break :blk tp[0..d.nnz];
            };
            // Non-finite values would give garbage factors or NaN solutions
            // reported as success; reject them up front on every backend.
            for (nz) |z| if (!finiteScalar(z)) return null;
            return .{ .rows = d.rows, .cols = d.cols, .colptr = cp, .rowval = rv, .nzval = nz };
        }

        fn sparseCholeskyFactor(a: ?*const SparseCsc, check: c_int, out: ?*?*anyopaque, info: ?*usize) callconv(.c) c_int {
            const ip = info orelse return bad;
            ip.* = 0;
            const op = out orelse return bad;
            op.* = null;
            const v = sparseView(a) orelse return bad;
            const h = allocator.create(SparseHandle) catch return @backingInt(Status.out_of_memory);
            if (comptime use_fast) {
                const f = fastapi.cholesky(fast_allocator, fastView(v), check != 0) catch |e| {
                    allocator.destroy(h);
                    return sparseCode(e);
                };
                ip.* = f.info;
                h.* = .{ .cholesky = f };
            } else {
                const f = sparse_mod.choleskyFactor(T, .zero, allocator, v, check != 0) catch |e| {
                    allocator.destroy(h);
                    return sparseCode(e);
                };
                ip.* = f.info;
                h.* = .{ .cholesky = f };
            }
            op.* = h;
            return ok;
        }

        fn sparseLdltFactor(a: ?*const SparseCsc, out: ?*?*anyopaque, info: ?*usize) callconv(.c) c_int {
            const ip = info orelse return bad;
            ip.* = 0;
            const op = out orelse return bad;
            op.* = null;
            const v = sparseView(a) orelse return bad;
            const h = allocator.create(SparseHandle) catch return @backingInt(Status.out_of_memory);
            if (comptime use_fast) {
                const f = fastapi.ldlt(fast_allocator, fastView(v)) catch |e| {
                    allocator.destroy(h);
                    return sparseCode(e);
                };
                h.* = .{ .ldlt = f };
            } else {
                const f = sparse_mod.ldltFactor(T, .zero, allocator, v) catch |e| {
                    allocator.destroy(h);
                    return sparseCode(e);
                };
                h.* = .{ .ldlt = f };
            }
            op.* = h;
            return ok;
        }

        fn sparseLuFactor(a: ?*const SparseCsc, out: ?*?*anyopaque, info: ?*usize) callconv(.c) c_int {
            const ip = info orelse return bad;
            ip.* = 0;
            const op = out orelse return bad;
            op.* = null;
            const v = sparseView(a) orelse return bad;
            const h = allocator.create(SparseHandle) catch return @backingInt(Status.out_of_memory);
            if (comptime use_fast) {
                const f = fastapi.lu(fast_allocator, fastView(v)) catch |e| {
                    allocator.destroy(h);
                    return sparseCode(e);
                };
                h.* = .{ .lu = f };
            } else {
                const f = sparse_mod.luFactor(T, .zero, allocator, v) catch |e| {
                    allocator.destroy(h);
                    return sparseCode(e);
                };
                h.* = .{ .lu = f };
            }
            op.* = h;
            return ok;
        }

        fn sparseQrFactor(a: ?*const SparseCsc, out: ?*?*anyopaque, info: ?*usize) callconv(.c) c_int {
            const ip = info orelse return bad;
            ip.* = 0;
            const op = out orelse return bad;
            op.* = null;
            const v = sparseView(a) orelse return bad;
            const h = allocator.create(SparseHandle) catch return @backingInt(Status.out_of_memory);
            if (comptime use_fast) {
                const f = fastapi.qr(fast_allocator, fastView(v)) catch |e| {
                    allocator.destroy(h);
                    return sparseCode(e);
                };
                h.* = .{ .qr = f };
            } else {
                const f = sparse_mod.qrFactor(T, .zero, allocator, v) catch |e| {
                    allocator.destroy(h);
                    return sparseCode(e);
                };
                h.* = .{ .qr = f };
            }
            op.* = h;
            return ok;
        }

        fn sparseFactorSolve(factor: ?*anyopaque, b: ?*const anyopaque, x: ?*anyopaque) callconv(.c) c_int {
            const raw = factor orelse return bad;
            const h: *const SparseHandle = @ptrCast(@alignCast(raw));
            // `b` has `rows` entries and `x` has `cols`; either may be NULL
            // when its length is zero (e.g. the empty slice of a binding).
            const rows: usize, const cols: usize = switch (h.*) {
                .qr => |*f| .{ f.m, f.n },
                inline else => |*f| .{ f.n, f.n },
            };
            var dummy: [1]T = undefined;
            const bp: *const anyopaque = b orelse if (rows == 0) @ptrCast(&dummy) else return bad;
            const xp: *anyopaque = x orelse if (cols == 0) @ptrCast(&dummy) else return bad;
            const bslice: [*]const T = @ptrCast(@alignCast(bp));
            const xslice: [*]T = @ptrCast(@alignCast(xp));
            if (comptime use_fast) {
                switch (h.*) {
                    .cholesky => |*f| {
                        f.solve(bslice[0..f.n], xslice[0..f.n]) catch |e| return sparseCode(e);
                    },
                    .ldlt => |*f| {
                        f.solve(bslice[0..f.n], xslice[0..f.n]) catch |e| return sparseCode(e);
                    },
                    .lu => |*f| {
                        f.solve(bslice[0..f.n], xslice[0..f.n]) catch |e| return sparseCode(e);
                    },
                    .qr => |*f| {
                        f.solve(bslice[0..f.m], xslice[0..f.n]) catch |e| return sparseCode(e);
                    },
                }
            } else {
                switch (h.*) {
                    .cholesky => |*f| {
                        if (f.n == 0) return ok;
                        if (bp != xp) @memcpy(xslice[0..f.n], bslice[0..f.n]);
                        f.solve(xslice[0..f.n]) catch |e| return sparseCode(e);
                    },
                    .ldlt => |*f| {
                        if (f.n == 0) return ok;
                        if (bp != xp) @memcpy(xslice[0..f.n], bslice[0..f.n]);
                        f.solve(xslice[0..f.n]) catch |e| return sparseCode(e);
                    },
                    .lu => |*f| {
                        if (f.n == 0) return ok;
                        // luSolve gathers the row-permuted right-hand side into x,
                        // so an in-place call (b == x) needs a copy of b.
                        if (bp == xp) {
                            const tmp = allocator.dupe(T, bslice[0..f.n]) catch return @backingInt(Status.out_of_memory);
                            defer allocator.free(tmp);
                            sparse_mod.luSolve(T, .zero, f, tmp, xslice[0..f.n]) catch |e| return sparseCode(e);
                        } else {
                            sparse_mod.luSolve(T, .zero, f, bslice[0..f.n], xslice[0..f.n]) catch |e| return sparseCode(e);
                        }
                    },
                    .qr => |*f| {
                        if (f.n == 0) return ok;
                        f.solve(allocator, bslice[0..f.m], xslice[0..f.n]) catch |e| return sparseCode(e);
                    },
                }
            }
            return ok;
        }

        fn sparseFactorFree(factor: ?*anyopaque) callconv(.c) void {
            const raw = factor orelse return;
            const h: *SparseHandle = @ptrCast(@alignCast(raw));
            if (comptime use_fast) {
                switch (h.*) {
                    .cholesky => |*f| f.deinit(),
                    .ldlt => |*f| f.deinit(),
                    .lu => |*f| f.deinit(),
                    .qr => |*f| f.deinit(),
                }
            } else {
                switch (h.*) {
                    .cholesky => |*f| f.deinit(allocator),
                    .ldlt => |*f| f.deinit(allocator),
                    .lu => |*f| f.deinit(allocator),
                    .qr => |*f| f.deinit(allocator),
                }
            }
            allocator.destroy(h);
        }

        fn svdFactor(ws: ?*anyopaque, a: ?*const Mat, u: ?*const Mat, s: ?[*]B.RealScalar, vt: ?*const Mat, full: c_int, threads: usize, info: ?*usize) callconv(.c) c_int {
            const ip = info orelse return bad;
            ip.* = 0;
            const w = handle(ws) orelse return bad;
            const am = ref(a) orelse return bad;
            if (threads == 0 or threads > w.max_threads) return @backingInt(Status.invalid_thread_count);
            var umat: ?B.MatMut = null;
            if (u) |up| umat = mut(up) orelse return bad;
            var vmat: ?B.MatMut = null;
            if (vt) |vp| vmat = mut(vp) orelse return bad;
            const rdim = @min(am.rows, am.cols);
            var empty: [0]B.RealScalar = .{};
            var sslice: []B.RealScalar = empty[0..];
            if (rdim > 0) {
                const sp = s orelse return bad;
                sslice = sp[0..rdim];
            }
            var inf: usize = 0;
            const res = spectral.svdFactor(T, w, am, umat, sslice, vmat, full != 0, threads, &inf);
            ip.* = inf;
            return status(res);
        }

        fn LdltFactorCompact(comptime base: factorizations.IndexBase) type {
            return struct {
                fn f(ws: ?*anyopaque, a: ?*const Mat, l: ?*const Mat, ddiag: ?[*]T, dsub: ?[*]T, perm: ?[*]usize, block2: ?[*]u8, upper: c_int, herm: c_int, check: c_int, threads: usize, info: ?*usize) callconv(.c) c_int {
                    const ip = info orelse return bad;
                    ip.* = 0;
                    const w = handle(ws) orelse return bad;
                    const am = ref(a) orelse return bad;
                    const lm = mut(l) orelse return bad;
                    if (threads == 0 or threads > w.max_threads) return @backingInt(Status.invalid_thread_count);
                    const n = am.rows;
                    const dd = sliceOf(T, ddiag, n) orelse return bad;
                    const ds = sliceOf(T, dsub, n) orelse return bad;
                    const pslice = sliceOf(usize, perm, n) orelse return bad;
                    const bslice = sliceOf(u8, block2, n) orelse return bad;
                    var inf: usize = 0;
                    const res = factorizations.ldltFactorCompact(T, base, w, am, lm, dd, ds, pslice, bslice, upper != 0, herm != 0, check != 0, threads, &inf);
                    ip.* = inf;
                    return status(res);
                }
            };
        }

        fn exportAll(comptime name: []const u8) void {
            const p = "jabr_" ++ name ++ "_";
            @export(&workspaceCreate, .{ .name = p ++ "workspace_create" });
            @export(&workspaceDestroy, .{ .name = p ++ "workspace_destroy" });
            @export(&workspaceMaxThreads, .{ .name = p ++ "workspace_max_threads" });
            @export(&gemm, .{ .name = p ++ "gemm" });
            @export(&rankk, .{ .name = p ++ "rankk" });
            @export(&symm, .{ .name = p ++ "symm" });
            @export(&tri(true).f, .{ .name = p ++ "trmm" });
            @export(&tri(false).f, .{ .name = p ++ "trsm" });
            @export(&gemmt, .{ .name = p ++ "gemmt" });
            @export(&dotu, .{ .name = p ++ "dotu" });
            @export(&dotc, .{ .name = p ++ "dotc" });
            @export(&nrm2, .{ .name = p ++ "nrm2" });
            @export(&asum, .{ .name = p ++ "asum" });
            @export(&iamax, .{ .name = p ++ "iamax" });
            @export(&axpy, .{ .name = p ++ "axpy" });
            @export(&axpby, .{ .name = p ++ "axpby" });
            @export(&scal, .{ .name = p ++ "scal" });
            @export(&copy, .{ .name = p ++ "copy" });
            @export(&swap, .{ .name = p ++ "swap" });
            @export(&rot, .{ .name = p ++ "rot" });
            @export(&rotg, .{ .name = p ++ "rotg" });
            if (Rl == T) {
                @export(&rotm, .{ .name = p ++ "rotm" });
                @export(&rotmg, .{ .name = p ++ "rotmg" });
            }
            @export(&gemv, .{ .name = p ++ "gemv" });
            @export(&gbmv, .{ .name = p ++ "gbmv" });
            @export(&symv, .{ .name = p ++ "symv" });
            @export(&sbmv, .{ .name = p ++ "sbmv" });
            @export(&spmv, .{ .name = p ++ "spmv" });
            @export(&triV(false).dense_, .{ .name = p ++ "trmv" });
            @export(&triV(true).dense_, .{ .name = p ++ "trsv" });
            @export(&triV(false).band_, .{ .name = p ++ "tbmv" });
            @export(&triV(true).band_, .{ .name = p ++ "tbsv" });
            @export(&triV(false).pack_, .{ .name = p ++ "tpmv" });
            @export(&triV(true).pack_, .{ .name = p ++ "tpsv" });
            @export(&ger, .{ .name = p ++ "ger" });
            @export(&syr, .{ .name = p ++ "syr" });
            @export(&spr, .{ .name = p ++ "spr" });
            @export(&syr2, .{ .name = p ++ "syr2" });
            @export(&spr2, .{ .name = p ++ "spr2" });
            @export(&spmm, .{ .name = p ++ "spmm" });
            @export(&triPM(false).f, .{ .name = p ++ "tpmm" });
            @export(&triPM(true).f, .{ .name = p ++ "tpsm" });
            @export(&choleskyFactor, .{ .name = p ++ "cholesky_factor" });
            @export(&choleskyFactorPrepared, .{ .name = p ++ "cholesky_factor_prepared" });
            @export(&choleskyCopyLower, .{ .name = p ++ "cholesky_copy_lower" });
            @export(&symmetryCheck, .{ .name = p ++ "symmetry_check" });
            @export(&compactColumns, .{ .name = p ++ "compact_columns" });
            @export(&LuFactor(.zero).f, .{ .name = p ++ "lu_factor_0b" });
            @export(&LuFactor(.one).f, .{ .name = p ++ "lu_factor_1b" });
            @export(&QrFactor(.zero).f, .{ .name = p ++ "qr_factor_0b" });
            @export(&QrFactor(.one).f, .{ .name = p ++ "qr_factor_1b" });
            @export(&LdltFactor(.zero, true).f, .{ .name = p ++ "ldlt_factor_0b" });
            @export(&LdltFactor(.one, true).f, .{ .name = p ++ "ldlt_factor_1b" });
            @export(&LdltFactor(.zero, false).f, .{ .name = p ++ "ldlt_unpivoted_factor_0b" });
            @export(&LdltFactor(.one, false).f, .{ .name = p ++ "ldlt_unpivoted_factor_1b" });
            @export(&eigenSym, .{ .name = p ++ "eigen_sym" });
            if (B.RealScalar != T) {
                @export(&eigenGeneral, .{ .name = p ++ "eigen_general" });
            } else if (T == f32 or T == f64) {
                @export(&eigenGeneralReal, .{ .name = p ++ "eigen_general" });
            }
            @export(&svdFactor, .{ .name = p ++ "svd_factor" });
            @export(&LdltFactorCompact(.zero).f, .{ .name = p ++ "ldlt_factor_compact_0b" });
            @export(&LdltFactorCompact(.one).f, .{ .name = p ++ "ldlt_factor_compact_1b" });
            @export(&sparseCholeskyFactor, .{ .name = p ++ "sparse_cholesky_factor" });
            @export(&sparseLdltFactor, .{ .name = p ++ "sparse_ldlt_factor" });
            @export(&sparseLuFactor, .{ .name = p ++ "sparse_lu_factor" });
            @export(&sparseQrFactor, .{ .name = p ++ "sparse_qr_factor" });
            @export(&sparseFactorSolve, .{ .name = p ++ "sparse_factor_solve" });
            @export(&sparseFactorFree, .{ .name = p ++ "sparse_factor_free" });
        }
    };
}

/// Scalar helpers for floats that C (and Julia) lack natively.
fn FloatApi(comptime F: type) type {
    return struct {
        fn fromF64(x: f64, out: *F) callconv(.c) void {
            out.* = @floatCast(x);
        }
        fn toF64(x: *const F) callconv(.c) f64 {
            return @floatCast(x.*);
        }
        fn fromI64(x: i64, out: *F) callconv(.c) void {
            out.* = @floatFromInt(x);
        }
        /// Truncates toward zero; the caller must range-check.
        fn toI64(x: *const F) callconv(.c) i64 {
            return @intFromFloat(@trunc(x.*));
        }
        fn add(a: *const F, b: *const F, out: *F) callconv(.c) void {
            out.* = a.* + b.*;
        }
        fn sub(a: *const F, b: *const F, out: *F) callconv(.c) void {
            out.* = a.* - b.*;
        }
        fn mul(a: *const F, b: *const F, out: *F) callconv(.c) void {
            out.* = a.* * b.*;
        }
        fn div(a: *const F, b: *const F, out: *F) callconv(.c) void {
            out.* = a.* / b.*;
        }
        fn fma(a: *const F, b: *const F, c: *const F, out: *F) callconv(.c) void {
            out.* = @mulAdd(F, a.*, b.*, c.*);
        }
        fn sqrt(a: *const F, out: *F) callconv(.c) void {
            out.* = @sqrt(a.*);
        }
        fn rem(a: *const F, b: *const F, out: *F) callconv(.c) void {
            out.* = @rem(a.*, b.*);
        }
        fn trunc(a: *const F, out: *F) callconv(.c) void {
            out.* = @trunc(a.*);
        }
        fn floor(a: *const F, out: *F) callconv(.c) void {
            out.* = @floor(a.*);
        }
        fn ceil(a: *const F, out: *F) callconv(.c) void {
            out.* = @ceil(a.*);
        }
        fn round(a: *const F, out: *F) callconv(.c) void {
            out.* = @round(a.*);
        }
        /// -1, 0, 1 for <, ==, >; 2 when unordered (a NaN is involved).
        fn cmp(a: *const F, b: *const F) callconv(.c) c_int {
            if (std.math.isNan(a.*) or std.math.isNan(b.*)) return 2;
            if (a.* < b.*) return -1;
            if (a.* > b.*) return 1;
            return 0;
        }
        /// Correctly rounded decimal parse; returns 0 on success.
        fn parse(s: [*]const u8, len: usize, out: *F) callconv(.c) c_int {
            // std.fmt.parseFloat(f80, ...) is not correctly rounded.
            out.* = if (F == f80)
                jabr.f80_parse.parse(allocator, s[0..len]) catch return bad
            else
                std.fmt.parseFloat(F, s[0..len]) catch return bad;
            return ok;
        }
        /// Shortest round-trip decimal; returns the length written (or the
        /// required length when `cap` is too small, writing nothing).
        fn format(x: *const F, buf: [*]u8, cap: usize) callconv(.c) usize {
            var tmp: [128]u8 = undefined;
            const s = std.fmt.bufPrint(&tmp, "{e}", .{x.*}) catch return 0;
            if (s.len > cap) return s.len;
            @memcpy(buf[0..s.len], s);
            return s.len;
        }

        fn exportAll(comptime name: []const u8) void {
            const p = "jabr_" ++ name ++ "_";
            @export(&fromF64, .{ .name = p ++ "from_f64" });
            @export(&toF64, .{ .name = p ++ "to_f64" });
            @export(&fromI64, .{ .name = p ++ "from_i64" });
            @export(&toI64, .{ .name = p ++ "to_i64" });
            @export(&add, .{ .name = p ++ "add" });
            @export(&sub, .{ .name = p ++ "sub" });
            @export(&mul, .{ .name = p ++ "mul" });
            @export(&div, .{ .name = p ++ "div" });
            @export(&fma, .{ .name = p ++ "fma" });
            @export(&sqrt, .{ .name = p ++ "sqrt" });
            @export(&rem, .{ .name = p ++ "rem" });
            @export(&trunc, .{ .name = p ++ "trunc" });
            @export(&floor, .{ .name = p ++ "floor" });
            @export(&ceil, .{ .name = p ++ "ceil" });
            @export(&round, .{ .name = p ++ "round" });
            @export(&cmp, .{ .name = p ++ "cmp" });
            @export(&parse, .{ .name = p ++ "parse" });
            @export(&format, .{ .name = p ++ "format" });
        }
    };
}

const wasm_align: std.mem.Alignment = .@"16";

/// Allocate `size` bytes in the module's linear memory (wasm builds only).
/// The JavaScript/TypeScript wrapper uses this for matrix buffers. The
/// returned pointer is 16-byte aligned; release it with `jabr_wasm_free`.
fn wasmAlloc(size: usize) callconv(.c) ?[*]u8 {
    if (size == 0) return null;
    const slice = allocator.alignedAlloc(u8, wasm_align, size) catch return null;
    return slice.ptr;
}

/// Free a buffer returned by `jabr_wasm_alloc` (wasm builds only).
fn wasmFree(ptr: ?[*]u8, size: usize) callconv(.c) void {
    const p = ptr orelse return;
    if (size == 0) return;
    const aligned: [*]align(16) u8 = @ptrCast(@alignCast(p));
    allocator.free(aligned[0..size]);
}

/// ABI version; bumped on incompatible changes.
fn version() callconv(.c) c_int {
    return 4;
}

/// Nonzero when the scalar type `name` ("f32", "c64", ...) has its kernel API
/// compiled into this library.
fn hasType(name: [*:0]const u8) callconv(.c) c_int {
    const n = std.mem.span(name);
    inline for (scalar_types, 0..) |e, i| {
        if (std.mem.eql(u8, n, e.name)) return if (typeSelected(i)) 1 else 0;
    }
    return 0;
}

/// Size in bytes of a scalar of type `name` ("f80", "c128", ...), or 0.
fn scalarSize(name: [*:0]const u8) callconv(.c) usize {
    const n = std.mem.span(name);
    inline for (scalar_types) |e| {
        if (std.mem.eql(u8, n, e.name)) return @sizeOf(e.T);
    }
    return 0;
}

fn scalarAlign(name: [*:0]const u8) callconv(.c) usize {
    const n = std.mem.span(name);
    inline for (scalar_types) |e| {
        if (std.mem.eql(u8, n, e.name)) return @alignOf(e.T);
    }
    return 0;
}

/// Static description of a `jabr_status` code.
fn statusString(s: c_int) callconv(.c) [*:0]const u8 {
    return switch (s) {
        0 => "ok",
        1 => "out of memory",
        2 => "dimension mismatch",
        3 => "invalid thread count",
        4 => "invalid argument",
        5 => "singular",
        6 => "not positive definite",
        7 => "no convergence",
        else => "unknown status",
    };
}

const Entry = struct { T: type, name: []const u8 };
pub const scalar_types = [_]Entry{
    .{ .T = f16, .name = "f16" },
    .{ .T = f32, .name = "f32" },
    .{ .T = f64, .name = "f64" },
    .{ .T = f80, .name = "f80" },
    .{ .T = f128, .name = "f128" },
    .{ .T = jabr.Complex(f16), .name = "c16" },
    .{ .T = jabr.ComplexF32, .name = "c32" },
    .{ .T = jabr.ComplexF64, .name = "c64" },
    .{ .T = jabr.Complex(f80), .name = "c80" },
    .{ .T = jabr.Complex(f128), .name = "c128" },
};

const type_mask: u32 = types_spec.parse(build_options.types) catch
    @compileError("build option -Dtypes='" ++ build_options.types ++ "' names an unknown scalar type; valid tags are f16, f32, f64, f80, f128, c16, c32, c64, c80, c128 or all");

comptime {
    // Mask bit `i` selects `scalar_types[i]`.
    if (scalar_types.len != types_spec.tags.len) @compileError("scalar_types and types_spec.tags differ");
    for (scalar_types, types_spec.tags) |e, t| {
        if (!std.mem.eql(u8, e.name, t)) @compileError("scalar_types and types_spec.tags differ at " ++ t);
    }
}

fn typeSelected(comptime i: usize) bool {
    return (type_mask & (@as(u32, 1) << @intCast(i))) != 0;
}

comptime {
    for (scalar_types, 0..) |e, i| {
        if (typeSelected(i)) Api(e.T).exportAll(e.name);
    }
    // Complex f80/f128 arithmetic in Julia and C uses the real scalar helpers.
    if (typeSelected(3) or typeSelected(8)) FloatApi(f80).exportAll("f80");
    if (typeSelected(4) or typeSelected(9)) FloatApi(f128).exportAll("f128");
    @export(&version, .{ .name = "jabr_version" });
    @export(&hasType, .{ .name = "jabr_has_type" });
    @export(&scalarSize, .{ .name = "jabr_scalar_size" });
    @export(&scalarAlign, .{ .name = "jabr_scalar_align" });
    @export(&statusString, .{ .name = "jabr_status_string" });
    if (builtin.cpu.arch.isWasm()) {
        @export(&wasmAlloc, .{ .name = "jabr_wasm_alloc" });
        @export(&wasmFree, .{ .name = "jabr_wasm_free" });
    }
}
