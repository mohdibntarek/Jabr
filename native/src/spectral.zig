//! Dense eigenvalue and singular value decompositions on top of the Zig
//! BLAS-3 kernels.  The routines are comptime-generic over the scalar type
//! and operate on strided descriptors; outputs are column-major matrices.
//!
//! Algorithms:
//!   * symmetric/Hermitian eigen: blocked Householder tridiagonalization
//!     (rank-2k trailing updates), real symmetric tridiagonal implicit QR,
//!     and blocked compact-WY reflector accumulation;
//!   * general eigen: Householder Hessenberg reduction, complex shifted QR to
//!     Schur form, triangular eigenvectors, and reflector back-transformation;
//!   * SVD: Householder bidiagonalization, real Golub-Kahan QR and blocked
//!     reflector accumulation for the singular vector factors.

const std = @import("std");
const builtin = @import("builtin");

/// Scoped flush-to-zero/denormals-are-zero for the iterative spectral
/// kernels (x86-64 SSE; no-op elsewhere). Their inputs are pre-scaled to a
/// unit-order norm, so subnormal intermediates (~1e-38 relative in f32)
/// lie far below every deflation threshold, yet x86 computes with them
/// ~100x slower: converging f32 Schur/QR sweeps spent most of their time
/// on subnormal operands. The previous MXCSR is restored on `leave`.
///
/// Flushing is only safe when no input entry is itself that small: DAZ
/// would read a genuine subnormal (or near-subnormal) diagonal entry as
/// zero and lose an exact eigenvalue (diag(1, 1f-39) must keep 1f-39).
/// `enterUnlessTiny` therefore stays off when any nonzero input component
/// lies below floatMin/eps, and kernels `leave` before their final
/// rescaling/extraction so outputs are never flushed.
const FlushSubnormals = struct {
    /// MXCSR access needs the LLVM backend: the self-hosted x86 backend
    /// rejects the memory operand, and flushing is only a speedup.
    const supported = builtin.cpu.arch == .x86_64 and builtin.zig_backend == .stage2_llvm;

    saved: u32 = 0,
    active: bool = false,

    /// Enters FTZ/DAZ unless a nonzero component of the column-major
    /// `rows x cols` block `p` (leading dimension `ld`; only rows
    /// `i <= j + band` of column `j`) is below floatMin/eps.
    fn enterUnlessTiny(comptime T: type, p: [*]const T, rows: usize, cols: usize, ld: usize, band: usize) FlushSubnormals {
        if (comptime !supported) return .{};
        return enterIf(!hasTinyEntry(T, p, rows, cols, ld, band));
    }

    /// `enterUnlessTiny` for a tridiagonal/bidiagonal pair `d`, `e`.
    fn enterUnlessTinyPair(comptime R: type, d: []const R, e: []const R) FlushSubnormals {
        if (comptime !supported) return .{};
        return enterIf(!hasTinyEntry(R, d.ptr, d.len, 1, d.len, d.len) and
            !hasTinyEntry(R, e.ptr, e.len, 1, e.len, e.len));
    }

    fn enterIf(ok: bool) FlushSubnormals {
        if (comptime !supported) return .{};
        if (!ok) return .{};
        var g = FlushSubnormals{ .active = true };
        asm volatile ("stmxcsr (%[p])"
            :
            : [p] "r" (&g.saved),
            : .{ .memory = true });
        var flushed: u32 = g.saved | 0x8040; // FTZ | DAZ
        asm volatile ("ldmxcsr (%[p])"
            :
            : [p] "r" (&flushed),
            : .{ .memory = true });
        return g;
    }

    /// Restores the saved MXCSR; idempotent, so an early explicit `leave`
    /// before output rescaling can coexist with a `defer` for error paths.
    fn leave(self: *FlushSubnormals) void {
        if (comptime !supported) return;
        if (!self.active) return;
        self.active = false;
        var v = self.saved;
        asm volatile ("ldmxcsr (%[p])"
            :
            : [p] "r" (&v),
            : .{ .memory = true });
    }

    fn hasTinyEntry(comptime T: type, p: [*]const T, rows: usize, cols: usize, ld: usize, band: usize) bool {
        const is_complex = comptime @typeInfo(T) == .@"struct";
        const R = if (is_complex) @FieldType(T, "re") else T;
        const thr = std.math.floatMin(R) / std.math.floatEps(R);
        var j: usize = 0;
        while (j < cols) : (j += 1) {
            const iend = @min(rows, j +| band +| 1);
            var i: usize = 0;
            while (i < iend) : (i += 1) {
                const x = p[i + j * ld];
                if (is_complex) {
                    if (isTinyNonzero(R, x.re, thr) or isTinyNonzero(R, x.im, thr)) return true;
                } else if (isTinyNonzero(R, x, thr)) return true;
            }
        }
        return false;
    }

    inline fn isTinyNonzero(comptime R: type, x: R, thr: R) bool {
        return x != 0 and @abs(x) < thr;
    }
};
const jabr = @import("jabr.zig");
const FactorOps = @import("factor_ops.zig").FactorOps;
const fact = @import("factorizations.zig");
const blas3_config = @import("blas3_config.zig");

/// Running max of |entries| for the scaling scans. A non-finite entry (NaN
/// or Inf) turns the result into a sticky NaN: scaling by Inf would itself
/// create NaN, and the iterations never converge on NaN, so callers take
/// their NaN shortcut instead (also keeps an all-NaN matrix off the all-zero
/// shortcut).
inline fn maxAbsNan(comptime R: type, scale: R, av: R) R {
    if (@typeInfo(R) == .float) {
        if (std.math.isNan(scale)) return scale;
        if (!std.math.isFinite(av)) return std.math.nan(R);
    }
    return if (FactorOps(R).gtReal(av, scale)) av else scale;
}

/// True when `x` is a NaN of a built-in float type (always false for custom
/// real scalars, which have no NaN).
inline fn isNanReal(comptime R: type, x: R) bool {
    if (comptime @typeInfo(R) == .float) return std.math.isNan(x);
    return false;
}

/// NaN of a built-in float or of a complex type over one (re = im = NaN).
fn nanOf(comptime T: type) T {
    if (comptime @typeInfo(T) == .float) return std.math.nan(T);
    const R = FactorOps(T).RealScalar;
    if (comptime @typeInfo(R) != .float) unreachable;
    return .{ .re = std.math.nan(R), .im = std.math.nan(R) };
}

/// Fill a rows x cols column-major output (leading dimension ld) with NaN.
fn fillNan(comptime T: type, ptr: [*]T, rows: usize, cols: usize, ld: usize) void {
    var j: usize = 0;
    while (j < cols) : (j += 1) @memset(ptr[j * ld .. j * ld + rows], nanOf(T));
}

/// Write the rows x cols identity-like matrix into a column-major output with
/// leading dimension `ld`, touching only the matrix itself (never the padding
/// rows rows..ld-1 of each column, which may belong to the caller).
fn fillIdentity(comptime T: type, ptr: [*]T, rows: usize, cols: usize, ld: usize, zero: T, one: T) void {
    var j: usize = 0;
    while (j < cols) : (j += 1) {
        @memset(ptr[j * ld .. j * ld + rows], zero);
        if (j < rows) ptr[j + j * ld] = one;
    }
}

fn mulSize(a: usize, b: usize) jabr.Error!usize {
    return std.math.mul(usize, a, b) catch error.OutOfMemory;
}

inline fn abs2T(comptime T: type, x: T) FactorOps(T).RealScalar {
    return fact.factAbs2(T, x);
}

fn hypotR(comptime R: type, a: R, b: R) R {
    const ro = FactorOps(R);
    const aa = ro.absVal(a);
    const bb = ro.absVal(b);
    if (ro.isZero(aa)) return bb;
    if (ro.isZero(bb)) return aa;
    var hi = aa;
    var lo = bb;
    if (ro.ltReal(hi, lo)) {
        const t = hi;
        hi = lo;
        lo = t;
    }
    const q = ro.div(lo, hi);
    return ro.mul(hi, ro.sqrtVal(ro.add(ro.one(), ro.mul(q, q))));
}

// Largest power of two not above a finite positive scale. Scaling by a power of
// two (and by its reciprocal) is exact, so normalising a matrix by it and
// multiplying results back adds no rounding error.
inline fn pow2Floor(comptime R: type, s: R) R {
    if (@typeInfo(R) != .float) return s;
    if (!std.math.isFinite(s) or !(s > 0)) return s;
    return std.math.ldexp(@as(R, 1.0), std.math.frexp(s).exponent - 1);
}

inline fn realTiny(comptime R: type, a: R) bool {
    if (@typeInfo(R) != .float) return false;
    return FactorOps(R).ltReal(a, std.math.floatMin(R));
}

inline fn matGet(comptime T: type, a: jabr.Blas3(T).MatRef, i: usize, j: usize) T {
    return if (a.layout == .col_major) a.ptr[i + j * a.ld] else a.ptr[i * a.ld + j];
}

fn symRead(comptime T: type, a: jabr.Blas3(T).MatRef, i: usize, j: usize, upper: bool, herm: bool) T {
    const ops = FactorOps(T);
    const selected = if (upper) i <= j else i >= j;
    var v: T = undefined;
    if (selected) {
        v = matGet(T, a, i, j);
    } else {
        v = matGet(T, a, j, i);
        if (herm) v = ops.conj(v);
    }
    if (i == j) v = ops.realScalar(v);
    return v;
}

fn checkThreads(comptime T: type, ws: *jabr.Blas3(T).Workspace, threads: usize) jabr.Error!void {
    if (threads == 0 or threads > ws.max_threads) return error.InvalidThreadCount;
}

fn checkSquareColMajor(comptime T: type, m: jabr.Blas3(T).MatMut, n: usize) jabr.Error!void {
    if (m.rows != n or m.cols != n) return error.DimensionMismatch;
    if (m.layout != .col_major or m.ld < n) return error.InvalidArgument;
}

inline fn checkInputLd(comptime T: type, a: jabr.Blas3(T).MatRef) jabr.Error!void {
    if (a.rows == 0 or a.cols == 0) return;
    const inner = if (a.layout == .col_major) a.rows else a.cols;
    if (a.ld < inner) return error.DimensionMismatch;
}

fn realScratchWorkspace(comptime R: type, ws_any: anytype) !jabr.Blas3(R).Workspace {
    const BR = jabr.Blas3(R);
    var w = try BR.Workspace.init(ws_any.allocator, ws_any.pool.io, ws_any.max_threads);
    w.allocator.destroy(w.pool);
    w.pool = ws_any.pool;
    return w;
}

fn freeRealScratchWorkspace(comptime R: type, w: *jabr.Blas3(R).Workspace) void {
    w.allocator.free(w.a);
    w.allocator.free(w.b);
}

// ---------------------------------------------------------------------------
// Householder reflector (real beta, LAPACK xLARFG convention)
// ---------------------------------------------------------------------------

fn larfg(comptime T: type, x: [*]T, len: usize) struct { beta: FactorOps(T).RealScalar, tau: T } {
    const ops = FactorOps(T);
    const R = ops.RealScalar;
    const ro = FactorOps(R);
    if (len == 0) return .{ .beta = ro.zero(), .tau = ops.zero() };
    var scale = ro.zero();
    var i: usize = 0;
    while (i < len) : (i += 1) {
        const av = fact.factAbsMax(T, x[i]);
        scale = maxAbsNan(@TypeOf(scale), scale, av);
    }
    if (ro.isZero(scale)) {
        return .{ .beta = ro.zero(), .tau = ops.zero() };
    }
    scale = pow2Floor(R, scale);
    const tiny = realTiny(R, scale);
    const invs = ro.div(ro.one(), scale);
    const alpha_n = if (tiny)
        ops.div(x[0], ops.fromReal(scale))
    else
        ops.mul(x[0], ops.fromReal(invs));
    const ss = fact.factScaledSumSq(T, x, len, scale);
    const nrm_n = ro.sqrtVal(ss);
    const beta_n = if (ro.ltReal(ops.realVal(alpha_n), ro.zero()))
        nrm_n
    else
        ro.neg(nrm_n);
    const betaT = ops.fromReal(beta_n);
    const tau = ops.div(ops.sub(betaT, alpha_n), betaT);
    const d = ops.sub(alpha_n, betaT);
    const d_inv = ops.div(ops.one(), d);
    x[0] = ops.one();
    i = 1;
    while (i < len) : (i += 1) {
        const xi_n = if (tiny)
            ops.div(x[i], ops.fromReal(scale))
        else
            ops.mul(x[i], ops.fromReal(invs));
        x[i] = ops.mul(xi_n, d_inv);
    }
    return .{ .beta = ro.mul(scale, beta_n), .tau = tau };
}

inline fn givensR(comptime R: type, p: R, q: R) struct { c: R, s: R } {
    const ro = FactorOps(R);
    if (ro.isZero(q)) {
        return .{ .c = if (ro.ltReal(p, ro.zero())) ro.neg(ro.one()) else ro.one(), .s = ro.zero() };
    }
    if (ro.isZero(p)) {
        return .{ .c = ro.zero(), .s = if (ro.ltReal(q, ro.zero())) ro.one() else ro.neg(ro.one()) };
    }
    if (ro.gtReal(ro.absVal(p), ro.absVal(q))) {
        const t = ro.div(q, p);
        var u = hypotR(R, ro.one(), t);
        if (ro.ltReal(p, ro.zero())) u = ro.neg(u);
        const c = ro.div(ro.one(), u);
        return .{ .c = c, .s = ro.neg(ro.mul(t, c)) };
    } else {
        const t = ro.div(p, q);
        var u = hypotR(R, ro.one(), t);
        if (ro.ltReal(q, ro.zero())) u = ro.neg(u);
        const s = ro.neg(ro.div(ro.one(), u));
        return .{ .c = ro.neg(ro.mul(t, s)), .s = s };
    }
}

fn rotColsR(comptime R: type, u: [*]R, ld: usize, c1: usize, c2: usize, rows: usize, c: R, s: R) void {
    const ro = FactorOps(R);
    if (ro.isZero(s)) {
        if (ro.eqReal(c, ro.one())) return;
        const q1 = u + c1 * ld;
        const q2 = u + c2 * ld;
        var k: usize = 0;
        while (k < rows) : (k += 1) {
            q1[k] = ro.mul(c, q1[k]);
            q2[k] = ro.mul(c, q2[k]);
        }
        return;
    }
    const p1 = u + c1 * ld;
    const p2 = u + c2 * ld;
    var i: usize = 0;
    if (R == f32 or R == f64) {
        const VW = comptime @max(1, blas3_config.arch.lanesOf(R));
        const V = @Vector(VW, R);
        const cv: V = @splat(c);
        const sv: V = @splat(s);
        const nsv: V = @splat(-s);
        while (i + VW <= rows) : (i += VW) {
            const av: V = @as(*align(1) const V, @ptrCast(p1 + i)).*;
            const bv: V = @as(*align(1) const V, @ptrCast(p2 + i)).*;
            @as(*align(1) V, @ptrCast(p1 + i)).* = @mulAdd(V, cv, av, nsv * bv);
            @as(*align(1) V, @ptrCast(p2 + i)).* = @mulAdd(V, sv, av, cv * bv);
        }
    }
    while (i < rows) : (i += 1) {
        const a = p1[i];
        const b = p2[i];
        p1[i] = ro.sub(ro.mul(c, a), ro.mul(s, b));
        p2[i] = ro.add(ro.mul(s, a), ro.mul(c, b));
    }
}

// ---------------------------------------------------------------------------
// Real symmetric tridiagonal implicit QR eigensolver
// d[0..n], e[i] is the subdiagonal between d[i] and d[i+1] (e[n-1] = 0).
// ---------------------------------------------------------------------------

fn tridiagQR(
    comptime R: type,
    d: []R,
    e: []R,
    u: ?[*]R,
    ldU: usize,
    threads_ignored: usize,
) jabr.Error!void {
    _ = threads_ignored;
    const ro = FactorOps(R);
    const n = d.len;
    const want_u = u != null;
    if (want_u) {
        fillIdentity(R, u.?, n, n, ldU, ro.zero(), ro.one());
    }
    if (n <= 1) return;
    var maxv = ro.zero();
    {
        var i: usize = 0;
        while (i < n) : (i += 1) {
            const ad = ro.absVal(d[i]);
            if (ro.gtReal(ad, maxv)) maxv = ad;
            const ae = ro.absVal(e[i]);
            if (ro.gtReal(ae, maxv)) maxv = ae;
        }
    }
    if (ro.isZero(maxv)) return;
    maxv = pow2Floor(R, maxv);
    const tiny = realTiny(R, maxv);
    const invm = ro.div(ro.one(), maxv);
    {
        var i: usize = 0;
        while (i < n) : (i += 1) {
            if (tiny) {
                d[i] = ro.div(d[i], maxv);
                e[i] = ro.div(e[i], maxv);
            } else {
                d[i] = ro.mul(d[i], invm);
                e[i] = ro.mul(e[i], invm);
            }
        }
    }
    var ftz = FlushSubnormals.enterUnlessTinyPair(R, d[0..n], e[0..n]);
    defer ftz.leave();
    const epsR = std.math.floatEps(R);
    const sml = std.math.floatMin(R);
    const two = ro.add(ro.one(), ro.one());
    // Generous per-eigenvalue sweep budget (LAPACK's dsteqr allows 30 per
    // eigenvalue); a stalled case then fails with NoConvergence in O(n) sweeps.
    const max_iters = @max(60, 30 * @sizeOf(R)) * @max(n, 10);
    var end1: usize = n - 1;
    var start1: usize = 0;
    var converged = false;
    var iter: usize = 0;
    // max_iters sweeps, plus one final convergence test after the last one.
    while (iter <= max_iters) : (iter += 1) {
        if (end1 > start1) {
            var i = start1;
            while (i < end1) : (i += 1) {
                const ae = ro.absVal(e[i]);
                if (ro.ltReal(ae, sml) or ro.ltReal(ae, ro.mul(epsR, hypotR(R, d[i], d[i + 1])))) {
                    e[i] = ro.zero();
                }
            }
        }
        while (end1 > 0 and ro.isZero(e[end1 - 1])) end1 -= 1;
        if (end1 == 0) {
            converged = true;
            break;
        }
        if (iter == max_iters) break;
        start1 = end1 - 1;
        while (start1 > 0 and !ro.isZero(e[start1 - 1])) start1 -= 1;
        const td = ro.mul(ro.sub(d[end1 - 1], d[end1]), ro.div(ro.one(), two));
        const ee = e[end1 - 1];
        var mu = d[end1];
        if (ro.isZero(td)) {
            mu = ro.sub(mu, ro.absVal(ee));
        } else if (!ro.isZero(ee)) {
            const e2 = ro.mul(ee, ee);
            var h = hypotR(R, td, ee);
            if (ro.ltReal(td, ro.zero())) h = ro.neg(h);
            if (ro.isZero(e2)) {
                mu = ro.sub(mu, ro.div(ee, ro.div(ro.add(td, h), ee)));
            } else {
                mu = ro.sub(mu, ro.div(e2, ro.add(td, h)));
            }
        }
        var x = ro.sub(d[start1], mu);
        var z = e[start1];
        var k = start1;
        while (k < end1 and !ro.isZero(z)) : (k += 1) {
            const gs = givensR(R, x, z);
            const c = gs.c;
            const s = gs.s;
            const dk = d[k];
            const dk1 = d[k + 1];
            const ek = e[k];
            const sdk = ro.add(ro.mul(s, dk), ro.mul(c, ek));
            const dkp1 = ro.add(ro.mul(s, ek), ro.mul(c, dk1));
            d[k] = ro.sub(ro.mul(c, ro.sub(ro.mul(c, dk), ro.mul(s, ek))), ro.mul(s, ro.sub(ro.mul(c, ek), ro.mul(s, dk1))));
            d[k + 1] = ro.add(ro.mul(s, sdk), ro.mul(c, dkp1));
            e[k] = ro.sub(ro.mul(c, sdk), ro.mul(s, dkp1));
            if (k > start1) {
                e[k - 1] = ro.sub(ro.mul(c, e[k - 1]), ro.mul(s, z));
            }
            x = e[k];
            if (k < end1 - 1) {
                z = ro.neg(ro.mul(s, e[k + 1]));
                e[k + 1] = ro.mul(c, e[k + 1]);
            }
            if (want_u) rotColsR(R, u.?, ldU, k, k + 1, n, c, s);
        }
    }
    if (!converged) return error.NoConvergence;
    // ascending eigenvalues, carrying the matching eigenvectors
    {
        var i: usize = 0;
        while (i + 1 < n) : (i += 1) {
            var mi = i;
            var mv = d[i];
            var k = i + 1;
            while (k < n) : (k += 1) {
                if (ro.ltReal(d[k], mv)) {
                    mv = d[k];
                    mi = k;
                }
            }
            if (mi != i) {
                const tdval = d[i];
                d[i] = d[mi];
                d[mi] = tdval;
                if (want_u) {
                    const p1 = u.? + i * ldU;
                    const p2 = u.? + mi * ldU;
                    var r: usize = 0;
                    while (r < n) : (r += 1) {
                        const t = p1[r];
                        p1[r] = p2[r];
                        p2[r] = t;
                    }
                }
            }
        }
    }
    ftz.leave();
    {
        var i: usize = 0;
        while (i < n) : (i += 1) {
            d[i] = ro.mul(d[i], maxv);
            e[i] = ro.mul(e[i], maxv);
        }
    }
}

// ---------------------------------------------------------------------------
// Divide-and-conquer real symmetric tridiagonal eigensolver (Cuppen/LAPACK)
// ---------------------------------------------------------------------------

fn dcSecularRoot(comptime R: type, d: []const R, z: []const R, rho_recip: R, left: R, right: R, last: bool, n: usize) jabr.Error!struct { shift: R, mu: R } {
    const ro = FactorOps(R);
    const epsR = std.math.floatEps(R);
    const sml = std.math.floatMin(R);
    const width = ro.sub(right, left);
    if (ro.leReal(width, ro.zero())) return .{ .shift = left, .mu = ro.zero() };
    const halfw = ro.mul(width, ro.div(ro.one(), ro.add(ro.one(), ro.one())));
    var fmid = rho_recip;
    var dfmid = ro.zero();
    var emid = ro.absVal(rho_recip);
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const w = ro.div(z[i], ro.sub(ro.sub(d[i], left), halfw));
        fmid = ro.add(fmid, ro.mul(z[i], w));
        dfmid = ro.add(dfmid, ro.mul(w, w));
        emid = ro.add(emid, ro.absVal(ro.mul(z[i], w)));
    }
    const use_right = !last and ro.leReal(fmid, ro.zero());
    var lo = ro.zero();
    // The last interval [d_n, d_n + rho*z'z] is searched from its left end
    // over its whole width (its root may lie past the midpoint).
    var hi = if (last) width else halfw;
    var x = halfw;
    var f = fmid;
    var df = dfmid;
    var erretm = emid;
    const two = ro.add(ro.one(), ro.one());
    const eight_eps = ro.mul(ro.mul(ro.add(two, two), two), epsR);
    // Newton converges in a handful of steps; the cap leaves room for a long
    // run of bisection fallbacks in wide types (f128 has 113 bits).
    const maxit: usize = @max(100, 4 * (std.math.floatFractionalBits(R) + 1));
    var converged = false;
    var iter: usize = 0;
    while (iter < maxit) : (iter += 1) {
        if (iter > 0) {
            f = rho_recip;
            df = ro.zero();
            erretm = ro.absVal(rho_recip);
            if (use_right) {
                var k: usize = 0;
                while (k < n) : (k += 1) {
                    const w = ro.div(z[k], ro.add(ro.sub(d[k], right), x));
                    f = ro.add(f, ro.mul(z[k], w));
                    df = ro.sub(df, ro.mul(w, w));
                    erretm = ro.add(erretm, ro.absVal(ro.mul(z[k], w)));
                }
            } else {
                var k: usize = 0;
                while (k < n) : (k += 1) {
                    const w = ro.div(z[k], ro.sub(ro.sub(d[k], left), x));
                    f = ro.add(f, ro.mul(z[k], w));
                    df = ro.add(df, ro.mul(w, w));
                    erretm = ro.add(erretm, ro.absVal(ro.mul(z[k], w)));
                }
            }
        }
        // f is at its rounding floor (LAPACK dlaed4: |f| <= eps * erretm):
        // Newton steps are noise from here on.
        if (!std.math.isInf(f) and ro.leReal(ro.absVal(f), ro.mul(eight_eps, erretm))) {
            converged = true;
            break;
        }
        if (use_right) {
            if (ro.gtReal(f, ro.zero())) lo = x else hi = x;
        } else {
            if (ro.ltReal(f, ro.zero())) lo = x else hi = x;
        }
        const step = ro.div(f, df);
        var x_new = ro.sub(x, step);
        if (!(ro.ltReal(lo, x_new) and ro.ltReal(x_new, hi))) {
            x_new = ro.mul(ro.add(lo, hi), ro.div(ro.one(), ro.add(ro.one(), ro.one())));
        }
        const diff = ro.absVal(ro.sub(x_new, x));
        const scale = @max(@max(ro.absVal(x_new), ro.absVal(x)), sml);
        if (ro.eqReal(x_new, x) or ro.leReal(diff, ro.mul(ro.mul(ro.add(ro.add(ro.one(), ro.one()), ro.add(ro.one(), ro.one())), epsR), scale))) {
            x = x_new;
            converged = true;
            break;
        }
        x = x_new;
    }
    if (!converged) return error.NoConvergence;
    if (use_right) return .{ .shift = right, .mu = ro.neg(x) };
    return .{ .shift = left, .mu = x };
}

fn dcMerge(
    comptime R: type,
    allocator: std.mem.Allocator,
    wsr: *jabr.Blas3(R).Workspace,
    d: []R,
    e: []R,
    n1: usize,
    n2: usize,
    u0mat: [*]const R,
    u1mat: [*]const R,
    u_out: [*]R,
    ldu: usize,
    threads: usize,
) jabr.Error!void {
    const ro = FactorOps(R);
    const n = n1 + n2;
    const zero = ro.zero();
    const one = ro.one();
    const two = ro.add(one, one);
    const half = ro.div(one, two);
    const four = ro.add(two, two);
    const eight = ro.add(four, four);
    const epsR = std.math.floatEps(R);
    const rho0 = e[n1 - 1];

    var small_r = try allocator.alloc(R, try mulSize(12, n));
    defer allocator.free(small_r);
    var small_i = try allocator.alloc(usize, try mulSize(5, n));
    defer allocator.free(small_i);
    const z = small_r[0 * n ..][0..n];
    const pd = small_r[1 * n ..][0..n];
    const pz = small_r[2 * n ..][0..n];
    const hh = small_r[3 * n ..][0..n];
    const htau = small_r[4 * n ..][0..n];
    const mus = small_r[5 * n ..][0..n];
    const shifts = small_r[6 * n ..][0..n];
    const eigenvals = small_r[7 * n ..][0..n];
    const ddefl = small_r[8 * n ..][0..n];
    const wtmp = small_r[9 * n ..][0..n];
    const pl_before = small_i[0 * n ..][0..n];
    const pl_after = small_i[1 * n ..][0..n];
    const pr = small_i[2 * n ..][0..n];
    const run_info = small_i[3 * n ..][0..n];
    const transpositions = small_i[4 * n ..][0..n];

    const invsqrt2 = ro.sqrtVal(ro.mul(half, one));
    var j: usize = 0;
    while (j < n1) : (j += 1) z[j] = ro.mul(u0mat[(n1 - 1) + j * n1], invsqrt2);
    const sgn = if (ro.ltReal(rho0, zero)) ro.neg(one) else one;
    j = 0;
    while (j < n2) : (j += 1) z[n1 + j] = ro.mul(u1mat[j * n2], ro.mul(sgn, invsqrt2));
    const rho = ro.absVal(ro.mul(rho0, two));

    var ii1: usize = 0;
    var jj1: usize = 0;
    var p: usize = 0;
    while (p < n) : (p += 1) {
        if (ii1 >= n1) {
            pl_before[p] = n1 + jj1;
            jj1 += 1;
        } else if (jj1 >= n2 or ro.ltReal(d[ii1], d[n1 + jj1])) {
            pl_before[p] = ii1;
            ii1 += 1;
        } else {
            pl_before[p] = n1 + jj1;
            jj1 += 1;
        }
    }
    p = 0;
    while (p < n) : (p += 1) {
        const q = pl_before[p];
        pd[p] = d[q];
        pz[p] = z[q];
    }
    var dmax = zero;
    var zmax = zero;
    p = 0;
    while (p < n) : (p += 1) {
        const apd = ro.absVal(pd[p]);
        if (ro.gtReal(apd, dmax)) dmax = apd;
        const apz = ro.absVal(pz[p]);
        if (ro.gtReal(apz, zmax)) zmax = apz;
    }
    const tol = ro.mul(ro.mul(eight, epsR), @max(dmax, zmax));
    if (ro.leReal(ro.mul(rho, zmax), tol)) {
        // Rank-one coupling vanishes: permute the two block-diagonal bases.
        var jj: usize = 0;
        while (jj < n) : (jj += 1) {
            var ii: usize = 0;
            while (ii < n) : (ii += 1) u_out[ii + jj * ldu] = zero;
        }
        jj = 0;
        while (jj < n1) : (jj += 1) {
            var ii: usize = 0;
            while (ii < n1) : (ii += 1) u_out[ii + jj * ldu] = u0mat[ii + jj * n1];
        }
        jj = 0;
        while (jj < n2) : (jj += 1) {
            var ii: usize = 0;
            while (ii < n2) : (ii += 1) u_out[(n1 + ii) + (n1 + jj) * ldu] = u1mat[ii + jj * n2];
        }
        const tmp = try allocator.alloc(R, try mulSize(n, n));
        defer allocator.free(tmp);
        jj = 0;
        while (jj < n) : (jj += 1) {
            const q = pl_before[jj];
            var ii: usize = 0;
            while (ii < n) : (ii += 1) tmp[ii + jj * n] = u_out[ii + q * ldu];
        }
        jj = 0;
        while (jj < n) : (jj += 1) {
            var ii: usize = 0;
            while (ii < n) : (ii += 1) u_out[ii + jj * ldu] = tmp[ii + jj * n];
            d[jj] = pd[jj];
            e[jj] = zero;
        }
        return;
    }

    p = 0;
    while (p < n) : (p += 1) {
        if (ro.leReal(ro.absVal(ro.mul(rho, pz[p])), tol)) pz[p] = zero;
    }
    var applied_hh = false;
    var idx: usize = 0;
    var qq: usize = 0;
    while (idx < n) {
        var run_len: usize = 1;
        const dprev = pd[idx];
        while (idx + run_len < n and ro.leReal(ro.sub(pd[idx + run_len], dprev), tol)) {
            pd[idx + run_len] = dprev;
            run_len += 1;
        }
        qq = 0;
        while (qq < run_len) : (qq += 1) run_info[idx + qq] = run_len;
        if (run_len > 1) {
            applied_hh = true;
            qq = 0;
            while (qq < run_len) : (qq += 1) wtmp[qq] = pz[idx + run_len - 1 - qq];
            const lr = larfg(R, wtmp.ptr, run_len);
            qq = 0;
            while (qq < run_len) : (qq += 1) pz[idx + qq] = zero;
            pz[idx + run_len - 1] = lr.beta;
            qq = 0;
            while (qq < run_len) : (qq += 1) hh[idx + qq] = wtmp[run_len - 1 - qq];
            htau[idx] = lr.tau;
        }
        idx += run_len;
    }

    var writer_def: usize = 0;
    var writer_non: usize = 0;
    var reader: usize = 0;
    while (reader < n) : (reader += 1) {
        const zv = pz[reader];
        const dv = pd[reader];
        if (ro.isZero(zv)) {
            ddefl[writer_def] = dv;
            pr[writer_def] = reader;
            writer_def += 1;
        } else {
            pz[writer_non] = zv;
            pd[writer_non] = dv;
            pl_after[writer_non] = reader;
            writer_non += 1;
        }
    }
    const non_def = writer_non;
    const deflated = writer_def;
    qq = 0;
    while (qq < deflated) : (qq += 1) {
        pd[non_def + qq] = ddefl[qq];
        pl_after[non_def + qq] = pr[qq];
    }

    if (non_def > 0) {
        const rho_recip = ro.div(one, rho);
        var z2 = zero;
        qq = 0;
        while (qq < non_def) : (qq += 1) z2 = ro.add(z2, ro.mul(pz[qq], pz[qq]));
        qq = 0;
        while (qq < non_def) : (qq += 1) {
            const left = pd[qq];
            const islast = qq == non_def - 1;
            const right = if (islast) ro.add(left, ro.mul(rho, z2)) else pd[qq + 1];
            const rt = try dcSecularRoot(R, pd, pz, rho_recip, left, right, islast, non_def);
            shifts[qq] = rt.shift;
            mus[qq] = rt.mu;
        }
    }
    qq = non_def;
    while (qq < n) : (qq += 1) {
        shifts[qq] = zero;
        mus[qq] = pd[qq];
    }
    // Perturb z so the computed eigenvalues are exact roots.
    qq = 0;
    while (qq < non_def) : (qq += 1) {
        const di = pd[qq];
        const mu_i = mus[qq];
        const sh_i = shifts[qq];
        var prod = ro.add(mu_i, ro.sub(sh_i, di));
        var kk: usize = 0;
        while (kk < non_def) : (kk += 1) {
            if (kk == qq) continue;
            const dk = pd[kk];
            const numer = ro.add(mus[kk], ro.sub(shifts[kk], di));
            prod = ro.mul(prod, ro.div(numer, ro.sub(dk, di)));
        }
        const pval = ro.sqrtVal(ro.absVal(prod));
        pz[qq] = if (ro.ltReal(pz[qq], zero)) ro.neg(pval) else pval;
    }

    qq = 0;
    while (qq < n) : (qq += 1) {
        eigenvals[qq] = ro.add(mus[qq], shifts[qq]);
        pr[qq] = qq;
    }
    std.mem.sort(usize, pr, eigenvals, struct {
        fn less(ctx: []R, a: usize, b: usize) bool {
            return ctx[a] < ctx[b];
        }
    }.less);
    if (!applied_hh) {
        qq = 0;
        while (qq < n) : (qq += 1) pl_after[qq] = pl_before[pl_after[qq]];
    }

    const repair_u = try allocator.alloc(R, try mulSize(n, n));
    defer allocator.free(repair_u);
    @memset(repair_u, zero);
    var jj: usize = 0;
    while (jj < n) : (jj += 1) {
        const pj = pr[jj];
        if (pj >= non_def) {
            repair_u[pl_after[pj] + jj * n] = one;
        } else {
            const mu_j = mus[pj];
            const sh_j = shifts[pj];
            var q3: usize = 0;
            while (q3 < non_def) : (q3 += 1) {
                repair_u[pl_after[q3] + jj * n] =
                    ro.div(pz[q3], ro.sub(ro.sub(pd[q3], sh_j), mu_j));
            }
            q3 = non_def;
            while (q3 < non_def + deflated) : (q3 += 1) repair_u[pl_after[q3] + jj * n] = zero;
            var nrm2 = zero;
            q3 = 0;
            while (q3 < n) : (q3 += 1) {
                const v = repair_u[q3 + jj * n];
                nrm2 = ro.add(nrm2, ro.mul(v, v));
            }
            const nrm = ro.sqrtVal(nrm2);
            if (!ro.isZero(nrm)) {
                const invn = ro.div(one, nrm);
                q3 = 0;
                while (q3 < n) : (q3 += 1) repair_u[q3 + jj * n] = ro.mul(repair_u[q3 + jj * n], invn);
            }
        }
    }

    var tmp_mat: ?[]R = null;
    defer if (tmp_mat) |tm| allocator.free(tm);
    if (applied_hh) {
        idx = 0;
        while (idx < n) {
            const run_len = run_info[idx];
            if (run_len > 1) {
                const tau = htau[idx];
                jj = 0;
                while (jj < n) : (jj += 1) {
                    var dotv = zero;
                    qq = 0;
                    while (qq < run_len) : (qq += 1) {
                        dotv = ro.add(dotv, ro.mul(hh[idx + qq], repair_u[(idx + qq) + jj * n]));
                    }
                    const c = ro.mul(tau, dotv);
                    if (ro.isZero(c)) continue;
                    qq = 0;
                    while (qq < run_len) : (qq += 1) {
                        repair_u[(idx + qq) + jj * n] =
                            ro.sub(repair_u[(idx + qq) + jj * n], ro.mul(c, hh[idx + qq]));
                    }
                }
            }
            idx += run_len;
        }
        const tm = try allocator.alloc(R, try mulSize(n, n));
        tmp_mat = tm;
        jj = 0;
        while (jj < n) : (jj += 1) {
            var ii: usize = 0;
            while (ii < n) : (ii += 1) {
                tm[pl_before[ii] + jj * n] = repair_u[ii + jj * n];
            }
        }
    }
    const rmat: [*]const R = if (tmp_mat) |tm| tm.ptr else repair_u.ptr;
    const B = jabr.Blas3(R);
    const Ctop = B.MatMut{ .ptr = u_out, .rows = n1, .cols = n, .ld = ldu, .layout = .col_major };
    const Atop = B.MatRef{ .ptr = u0mat, .rows = n1, .cols = n1, .ld = n1, .layout = .col_major };
    const Btop = B.MatRef{ .ptr = rmat, .rows = n1, .cols = n, .ld = n, .layout = .col_major };
    try B.gemmStrided(wsr, Ctop, Atop, false, false, Btop, false, false, one, zero, threads);
    const Cbot = B.MatMut{ .ptr = u_out + n1, .rows = n2, .cols = n, .ld = ldu, .layout = .col_major };
    const Abot = B.MatRef{ .ptr = u1mat, .rows = n2, .cols = n2, .ld = n2, .layout = .col_major };
    const Bbot = B.MatRef{ .ptr = rmat + n1, .rows = n2, .cols = n, .ld = n, .layout = .col_major };
    try B.gemmStrided(wsr, Cbot, Abot, false, false, Bbot, false, false, one, zero, threads);

    qq = 0;
    while (qq < n) : (qq += 1) {
        d[qq] = ro.add(mus[pr[qq]], shifts[pr[qq]]);
        e[qq] = zero;
    }
    _ = transpositions;
}

fn dcRec(
    comptime R: type,
    allocator: std.mem.Allocator,
    wsr: *jabr.Blas3(R).Workspace,
    d: []R,
    e: []R,
    u_out: [*]R,
    ldu: usize,
    n: usize,
    threads: usize,
) jabr.Error!void {
    const ro = FactorOps(R);
    if (n <= 64) {
        try tridiagQR(R, d, e, u_out, ldu, threads);
        return;
    }
    const n1 = n / 2;
    const n2 = n - n1;
    const rho = e[n1 - 1];
    e[n1 - 1] = ro.zero();
    d[n1 - 1] = ro.sub(d[n1 - 1], ro.absVal(rho));
    d[n1] = ro.sub(d[n1], ro.absVal(rho));
    const u0mat = try allocator.alloc(R, try mulSize(n1, n1));
    errdefer allocator.free(u0mat);
    const u1mat = try allocator.alloc(R, try mulSize(n2, n2));
    errdefer allocator.free(u1mat);
    try dcRec(R, allocator, wsr, d[0..n1], e[0..n1], u0mat.ptr, n1, n1, threads);
    try dcRec(R, allocator, wsr, d[n1..n], e[n1..n], u1mat.ptr, n2, n2, threads);
    e[n1 - 1] = rho;
    try dcMerge(R, allocator, wsr, d, e, n1, n2, u0mat.ptr, u1mat.ptr, u_out, ldu, threads);
    allocator.free(u0mat);
    allocator.free(u1mat);
}

fn tridiagDC(
    comptime R: type,
    allocator: std.mem.Allocator,
    wsr: *jabr.Blas3(R).Workspace,
    d: []R,
    e: []R,
    u: [*]R,
    ldu: usize,
    n: usize,
    threads: usize,
) jabr.Error!void {
    const ro = FactorOps(R);
    if (n <= 1) {
        if (n == 1) u[0] = ro.one();
        return;
    }
    if (comptime R == f16) {
        // f16 runs divide-and-conquer in f32: the merge's secular vector
        // entries z / (d - lambda) reach a few hundred, and squaring them for
        // the column norms overflows f16 (zeroing whole eigenvector columns).
        const W = f32;
        const dw = try allocator.alloc(W, n);
        defer allocator.free(dw);
        const ew = try allocator.alloc(W, e.len);
        defer allocator.free(ew);
        const uw = try allocator.alloc(W, try mulSize(n, n));
        defer allocator.free(uw);
        for (d[0..n], dw) |x, *y| y.* = x;
        for (e, ew) |x, *y| y.* = x;
        var w = try realScratchWorkspace(W, wsr);
        defer freeRealScratchWorkspace(W, &w);
        try tridiagDC(W, allocator, &w, dw, ew, uw.ptr, n, n, threads);
        for (dw, d[0..n]) |x, *y| y.* = @floatCast(x);
        for (ew, e) |x, *y| y.* = @floatCast(x);
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var r: usize = 0;
            while (r < n) : (r += 1) u[r + j * ldu] = @floatCast(uw[r + j * n]);
        }
        return;
    }
    var maxv = ro.zero();
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const ad = ro.absVal(d[i]);
        if (ro.gtReal(ad, maxv)) maxv = ad;
        const ae = ro.absVal(e[i]);
        if (ro.gtReal(ae, maxv)) maxv = ae;
    }
    if (ro.isZero(maxv)) {
        // Zero tridiagonal: eigenvalues are all zero, eigenvectors identity.
        fillIdentity(R, u, n, n, ldu, ro.zero(), ro.one());
        return;
    }
    // 1/maxv overflows for a subnormal maximum; divide instead.
    maxv = pow2Floor(R, maxv);
    const tiny = realTiny(R, maxv);
    const invm = ro.div(ro.one(), maxv);
    i = 0;
    while (i < n) : (i += 1) {
        if (tiny) {
            d[i] = ro.div(d[i], maxv);
            e[i] = ro.div(e[i], maxv);
        } else {
            d[i] = ro.mul(d[i], invm);
            e[i] = ro.mul(e[i], invm);
        }
    }
    {
        var ftz = FlushSubnormals.enterUnlessTinyPair(R, d[0..n], e[0..n]);
        defer ftz.leave();
        try dcRec(R, allocator, wsr, d, e, u, ldu, n, threads);
    }
    i = 0;
    while (i < n) : (i += 1) {
        d[i] = ro.mul(d[i], maxv);
        e[i] = ro.mul(e[i], maxv);
    }
}

// ---------------------------------------------------------------------------
// Embedded reflector application (compact WY blocks), X is rows x cols
// ---------------------------------------------------------------------------

fn applyEmbeddedReflectors(
    comptime T: type,
    ws: *jabr.Blas3(T).Workspace,
    xp: [*]T,
    ldX: usize,
    rows: usize,
    cols: usize,
    refl: [*]const T,
    ldr: usize,
    tau: []const T,
    m: usize,
    off: usize,
    threads: usize,
) jabr.Error!void {
    if (m == 0 or cols == 0) return;
    const B = jabr.Blas3(T);
    const ops = FactorOps(T);
    const allocator = ws.allocator;
    const is_cplx = B.RealScalar != T;
    const nb = @min(if (is_cplx) 32 else 64, m);
    const vbuf = try allocator.alloc(T, try mulSize(rows, nb));
    defer allocator.free(vbuf);
    const tbuf = try allocator.alloc(T, try mulSize(nb, nb));
    defer allocator.free(tbuf);
    const wbuf = try allocator.alloc(T, try mulSize(nb, cols));
    defer allocator.free(wbuf);
    const zbuf = try allocator.alloc(T, try mulSize(nb, cols));
    defer allocator.free(zbuf);
    const dbuf = try allocator.alloc(T, @max(nb - 1, 1));
    defer allocator.free(dbuf);
    var j1 = m;
    while (j1 > 0) {
        const j0 = if (j1 >= nb) j1 - nb else 0;
        const b = j1 - j0;
        // Build embedded reflector columns V (rows x b).
        var c: usize = 0;
        while (c < b) : (c += 1) {
            const kv = j0 + c;
            const urow = kv + off;
            const cptr = vbuf.ptr + c * rows;
            @memset(cptr[0..urow], ops.zero());
            cptr[urow] = ops.one();
            var r = urow + 1;
            while (r < rows) : (r += 1) cptr[r] = refl[r + kv * ldr];
        }
        // Build upper triangular block factor T (b x b, column-major).
        @memset(tbuf[0 .. b * b], ops.zero());
        var i: usize = 0;
        while (i < b) : (i += 1) {
            const kv = j0 + i;
            const ti = tau[kv];
            tbuf[i + i * b] = ti;
            if (i > 0) {
                const start = kv + off;
                var qq: usize = 0;
                while (qq < i) : (qq += 1) {
                    const vq = vbuf.ptr + qq * rows;
                    const vi = vbuf.ptr + i * rows;
                    var s = ops.zero();
                    var r = start;
                    while (r < rows) : (r += 1) s = ops.mulAdd(ops.conj(vq[r]), vi[r], s);
                    dbuf[qq] = s;
                }
                var r: usize = 0;
                while (r < i) : (r += 1) {
                    var acc = ops.zero();
                    var q2 = r;
                    while (q2 < i) : (q2 += 1) acc = ops.mulAdd(tbuf[r + q2 * b], dbuf[q2], acc);
                    tbuf[r + i * b] = ops.mul(ops.neg(ti), acc);
                }
            }
        }
        const r0 = j0 + off;
        const rcount = rows - r0;
        const Vref = B.MatRef{ .ptr = vbuf.ptr + r0, .rows = rcount, .cols = b, .ld = rows, .layout = .col_major };
        const Tref = B.MatRef{ .ptr = tbuf.ptr, .rows = b, .cols = b, .ld = b, .layout = .col_major };
        const Xref = B.MatRef{ .ptr = xp + r0, .rows = rcount, .cols = cols, .ld = ldX, .layout = .col_major };
        const Xmut = B.MatMut{ .ptr = xp + r0, .rows = rcount, .cols = cols, .ld = ldX, .layout = .col_major };
        const Wmut = B.MatMut{ .ptr = wbuf.ptr, .rows = b, .cols = cols, .ld = b, .layout = .col_major };
        const Wref = Wmut.asRef();
        const Zmut = B.MatMut{ .ptr = zbuf.ptr, .rows = b, .cols = cols, .ld = b, .layout = .col_major };
        const Zref = Zmut.asRef();
        try B.gemmStrided(ws, Wmut, Vref, true, is_cplx, Xref, false, false, ops.one(), ops.zero(), threads);
        try B.gemmStrided(ws, Zmut, Tref, false, false, Wref, false, false, ops.one(), ops.zero(), threads);
        try B.gemmStrided(ws, Xmut, Vref, false, false, Zref, false, false, ops.neg(ops.one()), ops.one(), threads);
        j1 = j0;
    }
}

// ---------------------------------------------------------------------------
// Blocked Hermitian tridiagonalization (lower storage; reflectors in A)
// ---------------------------------------------------------------------------

fn hemvLower(
    comptime T: type,
    y: [*]T,
    a: [*]const T,
    ld: usize,
    base: usize,
    len: usize,
    v: [*]const T,
) void {
    const ops = FactorOps(T);
    var i: usize = 0;
    while (i < len) : (i += 1) y[i] = ops.zero();
    var j: usize = 0;
    while (j < len) : (j += 1) {
        const col = a + base + (base + j) * ld;
        const vj = v[j];
        const diag = col[j];
        var yj = ops.mulAdd(ops.fromReal(ops.realVal(diag)), vj, y[j]);
        if (j + 1 < len) {
            const rem = len - j - 1;
            yj = ops.add(yj, fact.factDotConj(T, col + j + 1, v + j + 1, rem));
        }
        y[j] = yj;
        if (j + 1 < len) fact.factAxpy(T, y + j + 1, col + j + 1, vj, len - j - 1);
    }
}

fn symTridiag(
    comptime T: type,
    ws: *jabr.Blas3(T).Workspace,
    a: [*]T,
    ld: usize,
    n: usize,
    d: []FactorOps(T).RealScalar,
    e: []FactorOps(T).RealScalar,
    tau: []T,
    threads: usize,
) jabr.Error!void {
    if (n == 0) return;
    const B = jabr.Blas3(T);
    const ops = FactorOps(T);
    const R = ops.RealScalar;
    const ro = FactorOps(R);
    const allocator = ws.allocator;
    const nb = @min(32, n);
    const wbuf = try allocator.alloc(T, try mulSize(n, nb));
    defer allocator.free(wbuf);
    const xtmp = try allocator.alloc(T, @max(n, 1));
    defer allocator.free(xtmp);
    const ptmp = try allocator.alloc(T, @max(n, 1));
    defer allocator.free(ptmp);
    const is_cplx = B.RealScalar != T;
    const half = ro.div(ro.one(), ro.add(ro.one(), ro.one()));
    var block0: usize = 0;
    while (block0 < n) {
        const b = @min(nb, n - block0);
        var t: usize = 0;
        while (t < b) : (t += 1) {
            const k = block0 + t;
            var racc = ro.zero();
            var ml: usize = 0;
            while (ml < t) : (ml += 1) {
                const mg = block0 + ml;
                const vk = a[k + mg * ld];
                const wk = wbuf.ptr[k + ml * n];
                racc = ro.add(racc, ops.realVal(ops.mul(vk, ops.conj(wk))));
            }
            const akk = a[k + k * ld];
            d[k] = ro.sub(ops.realVal(akk), ro.mul(ro.add(ro.one(), ro.one()), racc));
            if (k + 1 < n) {
                const s = k + 1;
                const m = n - s;
                const colk = a + k * ld;
                const src = colk + s;
                @memcpy(xtmp[0..m], src[0..m]);
                ml = 0;
                while (ml < t) : (ml += 1) {
                    const mg = block0 + ml;
                    const vcol = a + mg * ld;
                    const vptr = vcol + s;
                    const wcol = wbuf.ptr + ml * n;
                    const wptr = wcol + s;
                    const wk = wcol[k];
                    const vk = vcol[k];
                    fact.factAxpy(T, xtmp.ptr, vptr, ops.neg(ops.conj(wk)), m);
                    fact.factAxpy(T, xtmp.ptr, wptr, ops.neg(ops.conj(vk)), m);
                }
                const lr = larfg(T, xtmp.ptr, m);
                e[k] = lr.beta;
                tau[k] = lr.tau;
                @memcpy(src[0..m], xtmp[0..m]);
                hemvLower(T, ptmp.ptr, a, ld, s, m, src);
                ml = 0;
                while (ml < t) : (ml += 1) {
                    const mg = block0 + ml;
                    const vptr = a + mg * ld + s;
                    const wptr = wbuf.ptr + ml * n + s;
                    const aw = fact.factDotConj(T, wptr, src, m);
                    const av = fact.factDotConj(T, vptr, src, m);
                    fact.factAxpy(T, ptmp.ptr, vptr, ops.neg(aw), m);
                    fact.factAxpy(T, ptmp.ptr, wptr, ops.neg(av), m);
                }
                const alpha = fact.factDotConj(T, src, ptmp.ptr, m);
                const ar = ops.realVal(alpha);
                const c = ro.mul(ro.mul(half, abs2T(T, lr.tau)), ar);
                const cT = ops.fromReal(c);
                const wptr = wbuf.ptr + t * n + s;
                var i: usize = 0;
                while (i < m) : (i += 1) {
                    wptr[i] = ops.sub(ops.mul(lr.tau, ptmp[i]), ops.mul(cT, src[i]));
                }
            }
        }
        const nt = block0 + b;
        if (nt < n) {
            const ntr = n - nt;
            const C = B.MatMut{ .ptr = a + nt + nt * ld, .rows = ntr, .cols = ntr, .ld = ld, .layout = .col_major };
            const V = B.MatRef{ .ptr = a + nt + block0 * ld, .rows = ntr, .cols = b, .ld = ld, .layout = .col_major };
            const Wref = B.MatRef{ .ptr = wbuf.ptr + nt, .rows = ntr, .cols = b, .ld = n, .layout = .col_major };
            try B.rankkStrided(ws, C, false, is_cplx, V, false, false, Wref, false, false, ops.neg(ops.one()), ops.one(), threads);
        }
        block0 = nt;
    }
}

pub fn runTridiagDC(
    comptime T: type,
    comptime R: type,
    allocator: std.mem.Allocator,
    ws: *jabr.Blas3(T).Workspace,
    d: []R,
    e: []R,
    u: [*]R,
    ldu: usize,
    n: usize,
    threads: usize,
) jabr.Error!void {
    if (R == T) {
        try tridiagDC(R, allocator, ws, d, e, u, ldu, n, threads);
    } else {
        var w = try realScratchWorkspace(R, ws);
        defer freeRealScratchWorkspace(R, &w);
        try tridiagDC(R, allocator, &w, d, e, u, ldu, n, threads);
    }
}

pub fn eigenSym(
    comptime T: type,
    ws: *jabr.Blas3(T).Workspace,
    a: jabr.Blas3(T).MatRef,
    values: ?[]FactorOps(T).RealScalar,
    vectors: ?jabr.Blas3(T).MatMut,
    upper: bool,
    herm: bool,
    threads: usize,
    info: *usize,
) jabr.Error!void {
    info.* = 0;
    try checkThreads(T, ws, threads);
    try checkInputLd(T, a);
    if (a.rows != a.cols) return error.DimensionMismatch;
    const B = jabr.Blas3(T);
    const ops = FactorOps(T);
    const R = ops.RealScalar;
    const ro = FactorOps(R);
    const n = a.rows;
    const is_cplx = B.RealScalar != T;
    if (is_cplx and !herm) return error.InvalidArgument;
    if (vectors) |v| try checkSquareColMajor(T, v, n);
    const vals = values orelse return error.InvalidArgument;
    if (vals.len < n) return error.DimensionMismatch;
    if (n == 0) return;
    const allocator = ws.allocator;
    const aptr = try allocator.alloc(T, try mulSize(n, n));
    defer allocator.free(aptr);
    const ld = n;
    // Max-element scale over the stored triangle first.
    var scale = ro.zero();
    {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var i: usize = 0;
            while (i <= j) : (i += 1) {
                const v = symRead(T, a, i, j, upper, herm);
                const av = ops.absVal(v);
                scale = maxAbsNan(@TypeOf(scale), scale, av);
            }
        }
    }
    if (isNanReal(R, scale)) {
        // NaN in, NaN out (the iteration would never converge on NaN).
        @memset(vals[0..n], nanOf(R));
        if (vectors) |v| fillNan(T, v.ptr, n, n, v.ld);
        return;
    }
    if (ro.isZero(scale)) {
        var i: usize = 0;
        while (i < n) : (i += 1) vals[i] = ro.zero();
        if (vectors) |v| {
            fillIdentity(T, v.ptr, n, n, v.ld, ops.zero(), ops.one());
        }
        return;
    }
    scale = pow2Floor(R, scale);
    const tiny = realTiny(R, scale);
    const invs = ro.div(ro.one(), scale);
    {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var i: usize = j;
            while (i < n) : (i += 1) {
                var v = symRead(T, a, i, j, upper, herm);
                if (tiny) {
                    v = ops.div(v, ops.fromReal(scale));
                } else {
                    v = ops.mul(v, ops.fromReal(invs));
                }
                if (i == j) v = ops.fromReal(ops.realVal(v));
                aptr[i + j * ld] = v;
            }
        }
    }
    const d = try allocator.alloc(R, n);
    defer allocator.free(d);
    const e = try allocator.alloc(R, n);
    defer allocator.free(e);
    @memset(e, ro.zero());
    const tau = try allocator.alloc(T, n);
    defer allocator.free(tau);
    @memset(tau, ops.zero());
    try symTridiag(T, ws, aptr.ptr, ld, n, d, e, tau, threads);
    if (vectors) |v| {
        const ur = try allocator.alloc(R, try mulSize(n, n));
        defer allocator.free(ur);
        try runTridiagDC(T, R, allocator, ws, d, e, ur.ptr, n, n, threads);
        const xbuf = try allocator.alloc(T, try mulSize(n, n));
        defer allocator.free(xbuf);
        {
            var j: usize = 0;
            while (j < n) : (j += 1) {
                var i: usize = 0;
                while (i < n) : (i += 1) {
                    xbuf.ptr[i + j * n] = ops.fromReal(ur[i + j * n]);
                }
            }
        }
        try applyEmbeddedReflectors(T, ws, xbuf.ptr, n, n, n, aptr.ptr, ld, tau, n - 1, 1, threads);
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var i: usize = 0;
            while (i < n) : (i += 1) {
                v.ptr[i + j * v.ld] = xbuf.ptr[i + j * n];
            }
        }
    } else if (comptime R == f16) {
        // Like the f16 divide-and-conquer path, f16 eigenvalues are iterated
        // in f32 (f16 QR sweeps lose about n*eps of accuracy).
        const dw = try allocator.alloc(f32, n);
        defer allocator.free(dw);
        const ew = try allocator.alloc(f32, e.len);
        defer allocator.free(ew);
        for (d[0..n], dw) |x, *y| y.* = x;
        for (e, ew) |x, *y| y.* = x;
        try tridiagQR(f32, dw, ew, null, 0, threads);
        for (dw, d[0..n]) |x, *y| y.* = @floatCast(x);
    } else {
        try tridiagQR(R, d, e, null, 0, threads);
    }
    var i: usize = 0;
    while (i < n) : (i += 1) vals[i] = ro.mul(d[i], scale);
}

// ---------------------------------------------------------------------------
// Cache-tiled real Schur QR (Francis double-shift, 8x8 row-major tiles)
// ---------------------------------------------------------------------------

inline fn t8Idx(nt: usize, i: usize, j: usize) usize {
    return ((i >> 3) * nt + (j >> 3)) * 64 + ((i & 7) << 3) + (j & 7);
}

fn t8FromMatrix(comptime R: type, allocator: std.mem.Allocator, h: [*]const R, n: usize) ![]R {
    const nt = (n + 7) >> 3;
    const d = try allocator.alloc(R, nt * nt * 64);
    @memset(d, @as(R, 0));
    var j: usize = 0;
    while (j < n) : (j += 1) {
        var i: usize = 0;
        while (i < n) : (i += 1) d[t8Idx(nt, i, j)] = h[i + j * n];
    }
    return d;
}

fn t8ToMatrix(comptime R: type, h: [*]R, d: [*]const R, nt: usize, n: usize) void {
    var j: usize = 0;
    while (j < n) : (j += 1) {
        var i: usize = 0;
        while (i < n) : (i += 1) h[i + j * n] = d[t8Idx(nt, i, j)];
    }
}

fn t8Rows3(
    comptime R: type,
    d: [*]R,
    nt: usize,
    r0: usize,
    v2: R,
    v3: R,
    t1: R,
    t2: R,
    t3: R,
    cs: usize,
    ce: usize,
) void {
    if (cs >= ce) return;
    const r1 = r0 + 1;
    const r2 = r0 + 2;
    var bj = cs >> 3;
    while (bj <= (ce - 1) >> 3) : (bj += 1) {
        const j0 = @max(cs, bj << 3);
        const j1 = @min(ce, (bj + 1) << 3);
        const len = j1 - j0;
        const co = j0 & 7;
        const p0 = (((r0 >> 3) * nt + bj) << 6) + ((r0 & 7) << 3) + co;
        const p1 = (((r1 >> 3) * nt + bj) << 6) + ((r1 & 7) << 3) + co;
        const p2 = (((r2 >> 3) * nt + bj) << 6) + ((r2 & 7) << 3) + co;
        var q: usize = 0;
        while (q < len) : (q += 1) {
            const s = d[p0 + q] + v2 * d[p1 + q] + v3 * d[p2 + q];
            d[p0 + q] -= s * t1;
            d[p1 + q] -= s * t2;
            d[p2 + q] -= s * t3;
        }
    }
}

fn t8Rows2(comptime R: type, d: [*]R, nt: usize, r0: usize, v2: R, t1: R, t2: R, cs: usize, ce: usize) void {
    if (cs >= ce) return;
    const r1 = r0 + 1;
    var bj = cs >> 3;
    while (bj <= (ce - 1) >> 3) : (bj += 1) {
        const j0 = @max(cs, bj << 3);
        const j1 = @min(ce, (bj + 1) << 3);
        const len = j1 - j0;
        const co = j0 & 7;
        const p0 = (((r0 >> 3) * nt + bj) << 6) + ((r0 & 7) << 3) + co;
        const p1 = (((r1 >> 3) * nt + bj) << 6) + ((r1 & 7) << 3) + co;
        var q: usize = 0;
        while (q < len) : (q += 1) {
            const s = d[p0 + q] + v2 * d[p1 + q];
            d[p0 + q] -= s * t1;
            d[p1 + q] -= s * t2;
        }
    }
}

fn t8Cols3(
    comptime R: type,
    d: [*]R,
    nt: usize,
    c0: usize,
    v2: R,
    v3: R,
    t1: R,
    t2: R,
    t3: R,
    rs: usize,
    re: usize,
) void {
    if (rs >= re) return;
    if ((c0 & 7) <= 5) {
        const tc = c0 >> 3;
        const co = c0 & 7;
        var bi = rs >> 3;
        while (bi <= (re - 1) >> 3) : (bi += 1) {
            const rr0 = @max(rs, bi << 3);
            const rr1 = @min(re, (bi + 1) << 3);
            const len = rr1 - rr0;
            const p0 = ((bi * nt + tc) << 6) + ((rr0 & 7) << 3) + co;
            var q: usize = 0;
            while (q < len) : (q += 1) {
                const p = p0 + q * 8;
                const s = d[p] + v2 * d[p + 1] + v3 * d[p + 2];
                d[p] -= s * t1;
                d[p + 1] -= s * t2;
                d[p + 2] -= s * t3;
            }
        }
    } else {
        var r = rs;
        while (r < re) : (r += 1) {
            const p0 = t8Idx(nt, r, c0);
            const p1 = t8Idx(nt, r, c0 + 1);
            const p2 = t8Idx(nt, r, c0 + 2);
            const s = d[p0] + v2 * d[p1] + v3 * d[p2];
            d[p0] -= s * t1;
            d[p1] -= s * t2;
            d[p2] -= s * t3;
        }
    }
}

fn t8Cols2(comptime R: type, d: [*]R, nt: usize, c0: usize, v2: R, t1: R, t2: R, rs: usize, re: usize) void {
    if (rs >= re) return;
    if ((c0 & 7) <= 6) {
        const tc = c0 >> 3;
        const co = c0 & 7;
        var bi = rs >> 3;
        while (bi <= (re - 1) >> 3) : (bi += 1) {
            const rr0 = @max(rs, bi << 3);
            const rr1 = @min(re, (bi + 1) << 3);
            const len = rr1 - rr0;
            const p0 = ((bi * nt + tc) << 6) + ((rr0 & 7) << 3) + co;
            var q: usize = 0;
            while (q < len) : (q += 1) {
                const p = p0 + q * 8;
                const s = d[p] + v2 * d[p + 1];
                d[p] -= s * t1;
                d[p + 1] -= s * t2;
            }
        }
    } else {
        var r = rs;
        while (r < re) : (r += 1) {
            const p0 = t8Idx(nt, r, c0);
            const p1 = t8Idx(nt, r, c0 + 1);
            const s = d[p0] + v2 * d[p1];
            d[p0] -= s * t1;
            d[p1] -= s * t2;
        }
    }
}

fn t8PairRows(comptime R: type, d: [*]R, nt: usize, r0: usize, cs: usize, ce: usize, c: R, s: R) void {
    if (cs >= ce) return;
    const r1 = r0 + 1;
    var bj = cs >> 3;
    while (bj <= (ce - 1) >> 3) : (bj += 1) {
        const j0 = @max(cs, bj << 3);
        const j1 = @min(ce, (bj + 1) << 3);
        const len = j1 - j0;
        const co = j0 & 7;
        const p0 = (((r0 >> 3) * nt + bj) << 6) + ((r0 & 7) << 3) + co;
        const p1 = (((r1 >> 3) * nt + bj) << 6) + ((r1 & 7) << 3) + co;
        var q: usize = 0;
        while (q < len) : (q += 1) {
            const a = d[p0 + q];
            const b = d[p1 + q];
            d[p0 + q] = c * a + s * b;
            d[p1 + q] = c * b - s * a;
        }
    }
}

fn t8PairCols(comptime R: type, d: [*]R, nt: usize, c0: usize, rs: usize, re: usize, c: R, s: R) void {
    if (rs >= re) return;
    if ((c0 & 7) <= 6) {
        const tc = c0 >> 3;
        const co = c0 & 7;
        var bi = rs >> 3;
        while (bi <= (re - 1) >> 3) : (bi += 1) {
            const rr0 = @max(rs, bi << 3);
            const rr1 = @min(re, (bi + 1) << 3);
            const len = rr1 - rr0;
            const p0 = ((bi * nt + tc) << 6) + ((rr0 & 7) << 3) + co;
            var q: usize = 0;
            while (q < len) : (q += 1) {
                const p = p0 + q * 8;
                const a = d[p];
                const b = d[p + 1];
                d[p] = c * a + s * b;
                d[p + 1] = c * b - s * a;
            }
        }
    } else {
        var r = rs;
        while (r < re) : (r += 1) {
            const p0 = t8Idx(nt, r, c0);
            const p1 = t8Idx(nt, r, c0 + 1);
            const a = d[p0];
            const b = d[p1];
            d[p0] = c * a + s * b;
            d[p1] = c * b - s * a;
        }
    }
}

inline fn realEig22(comptime R: type, a00in: R, a01in: R, a10in: R, a11in: R) struct { s1r: R, s1i: R, s2r: R, s2i: R } {
    const s = @abs(a00in) + @abs(a01in) + @abs(a10in) + @abs(a11in);
    if (s == 0) return .{ .s1r = 0, .s1i = 0, .s2r = 0, .s2i = 0 };
    const a00 = a00in / s;
    const a01 = a01in / s;
    const a10 = a10in / s;
    const a11 = a11in / s;
    const tr = (a00 + a11) * @as(R, 0.5);
    const det = (a00 - tr) * (a00 - tr) + a01 * a10;
    if (det >= 0) {
        const rtdisc = @sqrt(det);
        return .{
            .s1r = s * (tr + rtdisc),
            .s1i = 0,
            .s2r = s * (tr - rtdisc),
            .s2i = 0,
        };
    } else {
        const rtdisc = @sqrt(-det);
        const re = s * tr;
        const im = s * rtdisc;
        return .{ .s1r = re, .s1i = im, .s2r = re, .s2i = -im };
    }
}

inline fn realSchur22(comptime R: type, a0: R, b0: R, c0: R, d0: R) struct { a: R, b: R, c: R, d: R, s1r: R, s1i: R, s2r: R, s2i: R, cs: R, sn: R } {
    const epsR = std.math.floatEps(R);
    const safmin = std.math.floatMin(R);
    const safmn2 = @sqrt(safmin / epsR);
    const safmx2 = @as(R, 1) / safmn2;
    var a = a0;
    var b = b0;
    var c = c0;
    var d = d0;
    var cs: R = undefined;
    var sn: R = undefined;
    if (c == 0) {
        cs = 1;
        sn = 0;
    } else if (b == 0) {
        cs = 0;
        sn = 1;
        const t = a;
        a = d;
        d = t;
        b = -c;
        c = 0;
    } else if (a == d and ((b > 0) != (c > 0))) {
        cs = 1;
        sn = 0;
    } else {
        var temp = a - d;
        var p = temp * @as(R, 0.5);
        const bcmax = @max(@abs(b), @abs(c));
        var bcmin = @min(@abs(b), @abs(c));
        if ((b > 0) != (c > 0)) bcmin = -bcmin;
        var scale = @max(@abs(p), bcmax);
        var z = ((p / scale) * p) + ((bcmax / scale) * bcmin);
        if (z >= @as(R, 4) * epsR) {
            var tmp = @sqrt(scale) * @sqrt(z);
            if (p < 0) tmp = -tmp;
            z = p + tmp;
            a = d + z;
            d = d - ((bcmax / z) * bcmin);
            const tau = @sqrt(c * c + z * z);
            cs = z / tau;
            sn = c / tau;
            b = b - c;
            c = 0;
        } else {
            var sigma = b + c;
            var it: usize = 0;
            while (it < 20) : (it += 1) {
                scale = @max(@abs(temp), @abs(sigma));
                if (scale >= safmx2) {
                    sigma *= safmn2;
                    temp *= safmn2;
                } else if (scale <= safmn2) {
                    sigma *= safmx2;
                    temp *= safmx2;
                } else break;
            }
            p = temp * @as(R, 0.5);
            const tau = @sqrt(sigma * sigma + temp * temp);
            cs = @sqrt((1 + @abs(sigma) / tau) * @as(R, 0.5));
            sn = -p / (tau * cs);
            if (sigma < 0) sn = -sn;
            const aa = a * cs + b * sn;
            const bb = -a * sn + b * cs;
            const cc = c * cs + d * sn;
            const dd = -c * sn + d * cs;
            a = aa * cs + cc * sn;
            b = bb * cs + dd * sn;
            c = -aa * sn + cc * cs;
            d = -bb * sn + dd * cs;
            temp = (a + d) * @as(R, 0.5);
            a = temp;
            d = temp;
            if (c != 0 and b != 0 and ((b > 0) == (c > 0))) {
                const sab = @sqrt(@abs(b));
                const sac = @sqrt(@abs(c));
                p = if (c > 0) sab * sac else -sab * sac;
                const tau2 = @as(R, 1) / @sqrt(@abs(b + c));
                a = temp + p;
                d = temp - p;
                b = b - c;
                c = 0;
                const cs1 = sab * tau2;
                const sn1 = sac * tau2;
                temp = cs * cs1 - sn * sn1;
                sn = cs * sn1 + sn * cs1;
                cs = temp;
            }
        }
    }
    var s1r: R = 0;
    var s1i: R = 0;
    var s2r: R = 0;
    var s2i: R = 0;
    if (c != 0) {
        const temp = @sqrt(@abs(b)) * @sqrt(@abs(c));
        s1r = a;
        s1i = temp;
        s2r = d;
        s2i = -temp;
    } else {
        s1r = a;
        s2r = d;
    }
    return .{ .a = a, .b = b, .c = c, .d = d, .s1r = s1r, .s1i = s1i, .s2r = s2r, .s2i = s2i, .cs = cs, .sn = sn };
}

inline fn realShiftColumnTiled(
    comptime R: type,
    d: [*]const R,
    nt: usize,
    ii0: usize,
    nr: usize,
    v: [*]R,
    s1r: R,
    s1i: R,
    s2r: R,
    s2i: R,
) void {
    if (nr == 2) {
        const h00 = d[t8Idx(nt, ii0, ii0)];
        const h01 = d[t8Idx(nt, ii0, ii0 + 1)];
        const h10 = d[t8Idx(nt, ii0 + 1, ii0)];
        const h11 = d[t8Idx(nt, ii0 + 1, ii0 + 1)];
        const s = @abs(h00 - s2r) + @abs(s2i) + @abs(h10);
        if (s == 0) {
            v[0] = 0;
            v[1] = 0;
        } else {
            const h10s = h10 / s;
            v[0] = h10s * h01 + (h00 - s1r) * ((h00 - s2r) / s) - s1i * (s2i / s);
            v[1] = h10s * (h00 + h11 - s1r - s2r);
        }
    } else {
        const h00 = d[t8Idx(nt, ii0, ii0)];
        const h01 = d[t8Idx(nt, ii0, ii0 + 1)];
        const h02 = d[t8Idx(nt, ii0, ii0 + 2)];
        const h10 = d[t8Idx(nt, ii0 + 1, ii0)];
        const h11 = d[t8Idx(nt, ii0 + 1, ii0 + 1)];
        const h12 = d[t8Idx(nt, ii0 + 1, ii0 + 2)];
        const h20 = d[t8Idx(nt, ii0 + 2, ii0)];
        const h21 = d[t8Idx(nt, ii0 + 2, ii0 + 1)];
        const h22 = d[t8Idx(nt, ii0 + 2, ii0 + 2)];
        const s = @abs(h00 - s2r) + @abs(s2i) + @abs(h10) + @abs(h20);
        if (s == 0) {
            v[0] = 0;
            v[1] = 0;
            v[2] = 0;
        } else {
            const h10s = h10 / s;
            const h20s = h20 / s;
            v[0] = (h00 - s1r) * ((h00 - s2r) / s) - s1i * (s2i / s) + h01 * h10s + h02 * h20s;
            v[1] = h10s * (h00 + h11 - s1r - s2r) + h12 * h20s;
            v[2] = h20s * (h00 + h22 - s1r - s2r) + h21 * h10s;
        }
    }
}

fn realSchurQRTiled(
    comptime R: type,
    allocator: std.mem.Allocator,
    h: [*]R,
    n: usize,
    z: ?[*]R,
    ldz: usize,
) jabr.Error!void {
    if (z) |zp| fillIdentity(R, zp, n, n, ldz, 0, 1);
    if (n <= 1) return;
    var ftz = FlushSubnormals.enterUnlessTiny(R, h, n, n, n, 1);
    defer ftz.leave();
    // Without Z only the eigenvalues are wanted: as LAPACK dlahqr with
    // wantt = false, transformations touch only the active window
    // [istart, istop); entries coupling it to other windows never affect
    // the eigenvalues of the block-triangular H.
    const wantt = z != null;
    const d = try t8FromMatrix(R, allocator, h, n);
    defer allocator.free(d);
    const nt = (n + 7) >> 3;
    const epsR = std.math.floatEps(R);
    const small_num = std.math.floatMin(R) / epsR;
    const maxit = 30 * @max(10, n);
    var k_defl: usize = 0;
    var istop: usize = n;
    var istart: usize = 0;
    var v: [3]R = undefined;
    // As in LAPACK's dlahqr, `maxit` bounds the iterations spent on each
    // deflation (reset when a 1x1 or 2x2 block splits off), and running out
    // is reported instead of returning an unconverged Schur form.
    var converged = false;
    var iter: usize = 0;
    while (true) {
        if (istart + 1 >= istop) {
            converged = true;
            break;
        }
        var i = istop - 1;
        while (i > istart) : (i -= 1) {
            const a_sub = d[t8Idx(nt, i, i - 1)];
            if (@abs(a_sub) < small_num) {
                d[t8Idx(nt, i, i - 1)] = 0;
                istart = i;
                break;
            }
            var tst = @abs(d[t8Idx(nt, i - 1, i - 1)]) + @abs(d[t8Idx(nt, i, i)]);
            if (tst == 0) {
                if (i >= 2) tst += @abs(d[t8Idx(nt, i - 1, i - 2)]);
                if (i + 2 <= n) tst += @abs(d[t8Idx(nt, i + 1, i)]);
            }
            if (@abs(a_sub) <= epsR * tst) {
                const ab = @max(@abs(a_sub), @abs(d[t8Idx(nt, i - 1, i)]));
                const ba = @min(@abs(a_sub), @abs(d[t8Idx(nt, i - 1, i)]));
                const di = d[t8Idx(nt, i, i)];
                const dd = di - d[t8Idx(nt, i - 1, i - 1)];
                const aa = @max(@abs(di), @abs(dd));
                const bb = @min(@abs(di), @abs(dd));
                const ss = aa + ab;
                if (ba * (ab / ss) <= @max(small_num, epsR * (bb * (aa / ss)))) {
                    d[t8Idx(nt, i, i - 1)] = 0;
                    istart = i;
                    break;
                }
            }
        }
        if (istart + 2 >= istop) {
            if (istart + 1 == istop) {
                k_defl = 0;
                iter = 0;
                istop = istart;
                istart = 0;
                continue;
            } else if (istart + 2 == istop) {
                i = istart + 1;
                const res = realSchur22(
                    R,
                    d[t8Idx(nt, i - 1, i - 1)],
                    d[t8Idx(nt, i - 1, i)],
                    d[t8Idx(nt, i, i - 1)],
                    d[t8Idx(nt, i, i)],
                );
                d[t8Idx(nt, i - 1, i - 1)] = res.a;
                d[t8Idx(nt, i - 1, i)] = res.b;
                d[t8Idx(nt, i, i - 1)] = res.c;
                d[t8Idx(nt, i, i)] = res.d;
                if (wantt) {
                    if (i + 2 <= n) t8PairRows(R, d.ptr, nt, i - 1, i + 1, n, res.cs, res.sn);
                    if (i > 1) t8PairCols(R, d.ptr, nt, i - 1, 0, i - 1, res.cs, res.sn);
                }
                if (z) |zp| {
                    var r: usize = 0;
                    while (r < n) : (r += 1) {
                        const x = zp[r + (i - 1) * ldz];
                        const y = zp[r + i * ldz];
                        zp[r + (i - 1) * ldz] = res.cs * x + res.sn * y;
                        zp[r + i * ldz] = res.cs * y - res.sn * x;
                    }
                }
                k_defl = 0;
                iter = 0;
                istop = istart;
                istart = 0;
                continue;
            }
        }
        // Budget check only before a sweep, so a deflation found after the
        // last allowed sweep still counts as convergence.
        if (iter >= maxit) break;
        iter += 1;
        k_defl += 1;
        var a00: R = undefined;
        var a01: R = undefined;
        var a10: R = undefined;
        var a11: R = undefined;
        if (k_defl % 10 == 0) {
            var ss = @abs(d[t8Idx(nt, istop - 1, istop - 2)]);
            if (istop > 2) ss += @abs(d[t8Idx(nt, istop - 2, istop - 3)]);
            const vv = @as(R, 0.75) * ss + d[t8Idx(nt, istop - 1, istop - 1)];
            a00 = vv;
            a01 = @as(R, -0.4375) * ss;
            a10 = ss;
            a11 = vv;
        } else {
            a00 = d[t8Idx(nt, istop - 2, istop - 2)];
            a01 = d[t8Idx(nt, istop - 2, istop - 1)];
            a10 = d[t8Idx(nt, istop - 1, istop - 2)];
            a11 = d[t8Idx(nt, istop - 1, istop - 1)];
        }
        var se = realEig22(R, a00, a01, a10, a11);
        if (se.s1i == 0 and se.s2i == 0) {
            const dlast = d[t8Idx(nt, istop - 1, istop - 1)];
            if (@abs(se.s1r - dlast) <= @abs(se.s2r - dlast)) {
                se.s2r = se.s1r;
                se.s2i = se.s1i;
            } else {
                se.s1r = se.s2r;
                se.s1i = se.s2i;
            }
        }
        var istart2 = istart;
        if (istart + 3 < istop) {
            var ii = istop - 3;
            while (ii > istart) : (ii -= 1) {
                realShiftColumnTiled(R, d.ptr, nt, ii, 3, &v, se.s1r, se.s1i, se.s2r, se.s2i);
                const lr = larfg(R, &v, 3);
                const t1 = lr.tau;
                const refsum = t1 * d[t8Idx(nt, ii, ii - 1)] + v[1] * d[t8Idx(nt, ii + 1, ii - 1)];
                if (@abs(d[t8Idx(nt, ii + 1, ii - 1)] - refsum * v[1]) + @abs(refsum * v[2]) <=
                    epsR * (@abs(d[t8Idx(nt, ii, ii - 1)]) + @abs(d[t8Idx(nt, ii, ii + 1)]) + @abs(d[t8Idx(nt, ii + 1, ii + 2)])))
                {
                    istart2 = ii;
                    break;
                }
            }
        }
        const row_end = if (wantt) n else istop;
        const col_start = if (wantt) 0 else istart;
        i = istart2;
        while (i + 2 <= istop) : (i += 1) {
            const nr = @min(@as(usize, 3), istop - i);
            var t1: R = undefined;
            if (i == istart2) {
                realShiftColumnTiled(R, d.ptr, nt, i, nr, &v, se.s1r, se.s1i, se.s2r, se.s2i);
                const lr = larfg(R, &v, nr);
                t1 = lr.tau;
                if (i > istart) {
                    d[t8Idx(nt, i, i - 1)] *= (@as(R, 1) - t1);
                }
            } else {
                v[0] = d[t8Idx(nt, i, i - 1)];
                v[1] = d[t8Idx(nt, i + 1, i - 1)];
                if (nr == 3) v[2] = d[t8Idx(nt, i + 2, i - 1)];
                const lr = larfg(R, &v, nr);
                t1 = lr.tau;
                d[t8Idx(nt, i, i - 1)] = lr.beta;
                d[t8Idx(nt, i + 1, i - 1)] = 0;
                if (nr == 3) d[t8Idx(nt, i + 2, i - 1)] = 0;
            }
            const v2 = v[1];
            const t2 = t1 * v2;
            if (nr == 3) {
                const v3 = v[2];
                const t3 = t1 * v3;
                t8Rows3(R, d.ptr, nt, i, v2, v3, t1, t2, t3, i, row_end);
                t8Cols3(R, d.ptr, nt, i, v2, v3, t1, t2, t3, col_start, @min(i + 4, istop));
            } else {
                t8Rows2(R, d.ptr, nt, i, v2, t1, t2, i, row_end);
                t8Cols2(R, d.ptr, nt, i, v2, t1, t2, col_start, @min(i + 3, istop));
            }
            if (z) |zp| {
                var r: usize = 0;
                if (nr == 3) {
                    const v3 = v[2];
                    const t3 = t1 * v3;
                    while (r < n) : (r += 1) {
                        const s = zp[r + i * ldz] + v2 * zp[r + (i + 1) * ldz] + v3 * zp[r + (i + 2) * ldz];
                        zp[r + i * ldz] -= s * t1;
                        zp[r + (i + 1) * ldz] -= s * t2;
                        zp[r + (i + 2) * ldz] -= s * t3;
                    }
                } else {
                    while (r < n) : (r += 1) {
                        const s = zp[r + i * ldz] + v2 * zp[r + (i + 1) * ldz];
                        zp[r + i * ldz] -= s * t1;
                        zp[r + (i + 1) * ldz] -= s * t2;
                    }
                }
            }
        }
    }
    ftz.leave();
    if (!converged) return error.NoConvergence;
    t8ToMatrix(R, h, d.ptr, nt, n);
}

// Imaginary part of a 2x2 real Schur block's eigenvalue pair. A standardized
// block has diff = 0 and b*c < 0; there sqrt(|b|)*sqrt(|c|) keeps the pair
// complex even when the product b*c underflows to zero (as in LAPACK dlanv2).
inline fn schurBlockIm(comptime T: type, diff: T, b: T, c: T) T {
    const ro = FactorOps(T);
    if (ro.isZero(diff)) {
        const opposite = (ro.ltReal(b, ro.zero()) and ro.gtReal(c, ro.zero())) or
            (ro.gtReal(b, ro.zero()) and ro.ltReal(c, ro.zero()));
        if (!opposite) return ro.zero();
        return ro.mul(ro.sqrtVal(ro.absVal(b)), ro.sqrtVal(ro.absVal(c)));
    }
    const disc = ro.add(ro.mul(diff, diff), ro.mul(b, c));
    return if (ro.ltReal(disc, ro.zero())) ro.sqrtVal(ro.neg(disc)) else ro.zero();
}

fn realSchurWriteValues(
    comptime T: type,
    comptime C: type,
    h: [*]const T,
    ld: usize,
    n: usize,
    scale: T,
    out: [*]C,
) void {
    const ro = FactorOps(T);
    var i: usize = 0;
    const half = ro.div(ro.one(), ro.add(ro.one(), ro.one()));
    while (i < n) {
        if (i + 1 < n and h[(i + 1) + i * ld] != ro.zero()) {
            const a = h[i + i * ld];
            const b = h[i + (i + 1) * ld];
            const cc = h[(i + 1) + i * ld];
            const d = h[(i + 1) + (i + 1) * ld];
            const tr = ro.mul(ro.add(a, d), half);
            const diff = ro.sub(a, tr);
            const im = schurBlockIm(T, diff, b, cc);
            out[i] = .{ .re = ro.mul(tr, scale), .im = ro.mul(im, scale) };
            out[i + 1] = .{ .re = ro.mul(tr, scale), .im = ro.neg(ro.mul(im, scale)) };
            i += 2;
        } else {
            out[i] = .{ .re = ro.mul(h[i + i * ld], scale), .im = ro.zero() };
            i += 1;
        }
    }
}

fn realToComplexSchur(
    comptime T: type,
    comptime C: type,
    h: [*]const T,
    z: [*]const T,
    n: usize,
    tc: [*]C,
    zc: [*]C,
) void {
    const ops = FactorOps(C);
    const ro = FactorOps(T);
    const zero = ops.zero();
    const one = ops.one();
    const half = ro.div(ro.one(), ro.add(ro.one(), ro.one()));
    var j: usize = 0;
    while (j < n) : (j += 1) {
        var i: usize = 0;
        while (i < n) : (i += 1) {
            const idx = i + j * n;
            tc[idx] = ops.fromReal(h[idx]);
            zc[idx] = ops.fromReal(z[idx]);
        }
    }
    var i: usize = 0;
    while (i < n) {
        if (i + 1 < n and h[(i + 1) + i * n] != ro.zero()) {
            const a = h[i + i * n];
            const b = h[i + (i + 1) * n];
            const cc = h[(i + 1) + i * n];
            const d = h[(i + 1) + (i + 1) * n];
            const tr = ro.mul(ro.add(a, d), half);
            const diff = ro.sub(a, tr);
            const im = schurBlockIm(T, diff, b, cc);
            const lam: C = .{ .re = tr, .im = im };
            var v0: C = .{ .re = ro.neg(b), .im = ro.zero() };
            var v1: C = ops.sub(ops.fromReal(a), lam);
            var nrm = hypotR(T, ops.absVal(v0), ops.absVal(v1));
            if (ro.isZero(nrm)) {
                v0 = ops.sub(ops.fromReal(d), lam);
                v1 = .{ .re = ro.neg(cc), .im = ro.zero() };
                nrm = hypotR(T, ops.absVal(v0), ops.absVal(v1));
            }
            if (!ro.isZero(nrm)) {
                const invn = ops.fromReal(ro.div(ro.one(), nrm));
                v0 = ops.mul(v0, invn);
                v1 = ops.mul(v1, invn);
            } else {
                v0 = one;
                v1 = zero;
            }
            const cv0 = ops.conj(v0);
            const cv1 = ops.conj(v1);
            const nv1 = ops.neg(v1);
            // Left multiply rows i,i+1 of T by Q^H.
            var jj = i;
            while (jj < n) : (jj += 1) {
                const x = tc[i + jj * n];
                const y = tc[(i + 1) + jj * n];
                tc[i + jj * n] = ops.add(ops.mul(cv0, x), ops.mul(cv1, y));
                tc[(i + 1) + jj * n] = ops.add(ops.mul(nv1, x), ops.mul(v0, y));
            }
            // Right multiply columns i,i+1 of T by Q.
            var r: usize = 0;
            while (r <= i + 1) : (r += 1) {
                const x = tc[r + i * n];
                const y = tc[r + (i + 1) * n];
                tc[r + i * n] = ops.add(ops.mul(x, v0), ops.mul(y, v1));
                tc[r + (i + 1) * n] = ops.add(ops.mul(ops.neg(x), cv1), ops.mul(y, cv0));
            }
            tc[(i + 1) + i * n] = zero;
            // In exact arithmetic the rotation leaves lam and conj(lam) on the
            // diagonal; store them exactly so the pair is conjugate to the bit
            // and matches the values-only path (realSchurWriteValues).
            tc[i + i * n] = lam;
            tc[(i + 1) + (i + 1) * n] = ops.conj(lam);
            r = 0;
            while (r < n) : (r += 1) {
                const x = zc[r + i * n];
                const y = zc[r + (i + 1) * n];
                zc[r + i * n] = ops.add(ops.mul(x, v0), ops.mul(y, v1));
                zc[r + (i + 1) * n] = ops.add(ops.mul(ops.neg(x), cv1), ops.mul(y, cv0));
            }
            i += 2;
        } else {
            i += 1;
        }
    }
}

// Eigenvectors of an upper triangular complex Schur factor (unit columns,
// n x n with leading dimension n). As in LAPACK ztrevc, small diagonal shifts
// are floored at smin and columns are rescaled so the substitution cannot
// overflow.
fn schurEigenvectors(
    comptime C: type,
    comptime R: type,
    allocator: std.mem.Allocator,
    tc: [*]const C,
    ld: usize,
    n: usize,
) ![]C {
    if (comptime R == f16) {
        // f16 back-substitution sums overflow near n * sqrt(floatmax) = 256n;
        // solve in f32 and round the unit columns back.
        const Cw = jabr.Complex(f32);
        const tw = try allocator.alloc(Cw, try mulSize(n, n));
        defer allocator.free(tw);
        var jj: usize = 0;
        while (jj < n) : (jj += 1) {
            var ii: usize = 0;
            while (ii < n) : (ii += 1) {
                const x = tc[ii + jj * ld];
                tw[ii + jj * n] = .{ .re = x.re, .im = x.im };
            }
        }
        const yw = try schurEigenvectors(Cw, f32, allocator, tw.ptr, n, n);
        defer allocator.free(yw);
        const y = try allocator.alloc(C, try mulSize(n, n));
        for (yw, y) |x, *o| o.* = .{ .re = @floatCast(x.re), .im = @floatCast(x.im) };
        return y;
    }
    // Back-substitution components decay geometrically; against unit-norm
    // columns subnormal parts are irrelevant but slow (see FlushSubnormals).
    var ftz = FlushSubnormals.enterUnlessTiny(C, tc, n, n, ld, 0);
    defer ftz.leave();
    const ops = FactorOps(C);
    const ro = FactorOps(R);
    const zero = ops.zero();
    const one = ops.one();
    const epsR = std.math.floatEps(R);
    const sml = std.math.floatMin(R);
    const big = ro.sqrtVal(std.math.floatMax(R));
    const y = try allocator.alloc(C, try mulSize(n, n));
    errdefer allocator.free(y);
    @memset(y, zero);
    var j: usize = 0;
    while (j < n) : (j += 1) {
        const lam = tc[j + j * ld];
        var smin = ro.mul(epsR, ro.add(ops.absVal(lam), ro.absVal(ops.realVal(lam))));
        if (ro.gtReal(sml, smin)) smin = sml;
        y[j + j * n] = one;
        var i = j;
        while (i > 0) {
            i -= 1;
            var sum = zero;
            var k = i + 1;
            while (k <= j) : (k += 1) {
                sum = ops.mulAdd(tc[i + k * ld], y[k + j * n], sum);
            }
            var den = ops.sub(tc[i + i * ld], lam);
            if (ro.ltReal(ops.absVal(den), smin)) den = ops.fromReal(smin);
            // Rescale before dividing when |sum / den| would exceed big
            // (as in LAPACK xLATRS).
            const as = ops.absVal(sum);
            if (ro.gtReal(as, ro.mul(ops.absVal(den), big))) {
                const invs = ops.fromReal(ro.div(ro.one(), as));
                var r = i + 1;
                while (r <= j) : (r += 1) y[r + j * n] = ops.mul(invs, y[r + j * n]);
                sum = ops.mul(invs, sum);
            }
            const yi = ops.neg(ops.div(sum, den));
            y[i + j * n] = yi;
            if (ro.gtReal(ops.absVal(yi), big)) {
                var mx = ro.zero();
                var r = i;
                while (r <= j) : (r += 1) {
                    const av = ops.absVal(y[r + j * n]);
                    if (ro.gtReal(av, mx)) mx = av;
                }
                if (!ro.isZero(mx)) {
                    const invm = ro.div(ro.one(), mx);
                    r = i;
                    while (r <= j) : (r += 1) {
                        y[r + j * n] = ops.mul(ops.fromReal(invm), y[r + j * n]);
                    }
                }
            }
        }
        // Normalize after scaling by the largest entry so the sum of squares
        // cannot overflow; rows below j are zero.
        var mx = ro.zero();
        var r: usize = 0;
        while (r <= j) : (r += 1) {
            const av = ops.absVal(y[r + j * n]);
            if (ro.gtReal(av, mx)) mx = av;
        }
        if (ro.gtReal(mx, ro.zero()) and std.math.isFinite(mx)) {
            var nrm2 = ro.zero();
            r = 0;
            while (r <= j) : (r += 1) {
                y[r + j * n] = ops.div(y[r + j * n], ops.fromReal(mx));
                nrm2 = ro.add(nrm2, abs2T(C, y[r + j * n]));
            }
            const invn = ops.fromReal(ro.div(ro.one(), ro.sqrtVal(nrm2)));
            r = 0;
            while (r <= j) : (r += 1) y[r + j * n] = ops.mul(invn, y[r + j * n]);
        }
    }
    return y;
}

pub fn eigenGeneralReal(
    comptime T: type,
    comptime C: type,
    ws: *jabr.Blas3(T).Workspace,
    a: jabr.Blas3(T).MatRef,
    values: ?[*]C,
    vectors: ?jabr.Blas3(C).MatMut,
    threads: usize,
    info: *usize,
) jabr.Error!void {
    info.* = 0;
    try checkThreads(T, ws, threads);
    try checkInputLd(T, a);
    if (a.rows != a.cols) return error.DimensionMismatch;
    const n = a.rows;
    const want_v = vectors != null;
    if (want_v) try checkSquareColMajor(C, vectors.?, n);
    if (n == 0) return;
    const vals = values orelse return error.InvalidArgument;
    const allocator = ws.allocator;
    const ro = FactorOps(T);
    const opsC = FactorOps(C);
    const Bc = jabr.Blas3(C);
    var scale = ro.zero();
    {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var i: usize = 0;
            while (i < n) : (i += 1) {
                const av = ro.absVal(matGet(T, a, i, j));
                scale = maxAbsNan(@TypeOf(scale), scale, av);
            }
        }
    }
    if (isNanReal(T, scale)) {
        @memset(vals[0..n], nanOf(C));
        if (vectors) |vv| fillNan(C, vv.ptr, n, n, vv.ld);
        return;
    }
    if (ro.isZero(scale)) {
        var i: usize = 0;
        while (i < n) : (i += 1) vals[i] = opsC.zero();
        if (vectors) |vv| {
            fillIdentity(C, vv.ptr, n, n, vv.ld, opsC.zero(), opsC.one());
        }
        return;
    }
    const h = try allocator.alloc(T, try mulSize(n, n));
    defer allocator.free(h);
    scale = pow2Floor(T, scale);
    const tiny = realTiny(T, scale);
    const invs = ro.div(ro.one(), scale);
    {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var i: usize = 0;
            while (i < n) : (i += 1) {
                const v = matGet(T, a, i, j);
                h[i + j * n] = if (tiny) ro.div(v, scale) else ro.mul(v, invs);
            }
        }
    }
    const refl = try allocator.alloc(T, try mulSize(n, n));
    defer allocator.free(refl);
    const tau = try allocator.alloc(T, @max(n, 1));
    defer allocator.free(tau);
    try hessenbergWs(T, allocator, h.ptr, n, n, refl.ptr, n, tau);
    if (!want_v) {
        try realSchurQRTiled(T, allocator, h.ptr, n, null, 0);
        realSchurWriteValues(T, C, h.ptr, n, n, scale, vals);
        return;
    }
    const z = try allocator.alloc(T, try mulSize(n, n));
    defer allocator.free(z);
    try realSchurQRTiled(T, allocator, h.ptr, n, z.ptr, n);
    const tc = try allocator.alloc(C, try mulSize(n, n));
    defer allocator.free(tc);
    const zc = try allocator.alloc(C, try mulSize(n, n));
    defer allocator.free(zc);
    realToComplexSchur(T, C, h.ptr, z.ptr, n, tc.ptr, zc.ptr);
    const y = try schurEigenvectors(C, T, allocator, tc.ptr, n, n);
    defer allocator.free(y);
    var wC = try realScratchWorkspace(C, ws);
    defer freeRealScratchWorkspace(C, &wC);
    const w = try allocator.alloc(C, try mulSize(n, n));
    defer allocator.free(w);
    {
        const Zref = Bc.MatRef{ .ptr = zc.ptr, .rows = n, .cols = n, .ld = n, .layout = .col_major };
        const Yref = Bc.MatRef{ .ptr = y.ptr, .rows = n, .cols = n, .ld = n, .layout = .col_major };
        const Wmut = Bc.MatMut{ .ptr = w.ptr, .rows = n, .cols = n, .ld = n, .layout = .col_major };
        try Bc.gemmStrided(&wC, Wmut, Zref, false, false, Yref, false, false, opsC.one(), opsC.zero(), threads);
    }
    if (n > 2) {
        // hessenbergWs writes only the first n-2 reflectors and taus.
        const nr = n - 2;
        const reflC = try allocator.alloc(C, try mulSize(n, nr));
        defer allocator.free(reflC);
        const tauC = try allocator.alloc(C, nr);
        defer allocator.free(tauC);
        for (refl[0 .. n * nr], reflC) |x, *o| o.* = opsC.fromReal(x);
        for (tau[0..nr], tauC) |x, *o| o.* = opsC.fromReal(x);
        try applyEmbeddedReflectors(C, &wC, w.ptr, n, n, n, reflC.ptr, n, tauC, n - 2, 1, threads);
    }
    const vv = vectors.?;
    {
        const scaleC = opsC.fromReal(scale);
        var i: usize = 0;
        while (i < n) : (i += 1) vals[i] = opsC.mul(tc[i + i * n], scaleC);
    }
    {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var i: usize = 0;
            while (i < n) : (i += 1) vv.ptr[i + j * vv.ld] = w[i + j * n];
        }
    }
}

// ---------------------------------------------------------------------------
// Complex scalar helpers and general eigen decomposition
// ---------------------------------------------------------------------------

fn csqrt(comptime C: type, z: C) C {
    const R = @TypeOf(z.re);
    const ro = FactorOps(R);
    const two = ro.add(ro.one(), ro.one());
    if (ro.isZero(z.im)) {
        if (!ro.ltReal(z.re, ro.zero())) return .{ .re = ro.sqrtVal(z.re), .im = ro.zero() };
        return .{ .re = ro.zero(), .im = ro.sqrtVal(ro.neg(z.re)) };
    }
    const r = hypotR(R, z.re, z.im);
    const re = ro.sqrtVal(ro.div(ro.add(r, z.re), two));
    var im = ro.sqrtVal(ro.div(ro.sub(r, z.re), two));
    if (ro.ltReal(z.im, ro.zero())) im = ro.neg(im);
    return .{ .re = re, .im = im };
}

fn givensC(comptime C: type, a_in: C, b_in: C) struct { c: @TypeOf(a_in.re), s: C } {
    const R = @TypeOf(a_in.re);
    const ro = FactorOps(R);
    const ops = FactorOps(C);
    if (ops.isZero(b_in)) return .{ .c = ro.one(), .s = ops.zero() };
    var a = a_in;
    var b = b_in;
    if (comptime @typeInfo(R) == .float) {
        // The rotation is invariant under a common positive scaling. When
        // every component is below floatMin, |a|, |b| and r carry only the
        // few bits of a subnormal, so c = |a| / r and |s| = |b| / r would
        // miss c^2 + |s|^2 = 1 by up to ~10% (a = b = 3 * trueMin gives
        // c = |s| = 0.75): scale both up by an exact power of two first.
        const m = @max(@max(@abs(a.re), @abs(a.im)), @max(@abs(b.re), @abs(b.im)));
        if (m < std.math.floatMin(R)) {
            const up = ops.fromReal(std.math.ldexp(@as(R, 1), std.math.floatFractionalBits(R) + 2));
            a = ops.mul(a, up);
            b = ops.mul(b, up);
        }
    }
    const aa = ops.absVal(a);
    const bb = ops.absVal(b);
    const r = hypotR(R, aa, bb);
    if (ops.isZero(a)) {
        return .{ .c = ro.zero(), .s = unitPhase(C, ops.conj(b), bb) };
    }
    const c = ro.div(aa, r);
    // s = (a / |a|) * conj(b) / r. Dividing by the product r * |a| instead
    // underflows once |a| and |b| drop below sqrt(floatMin) (as when
    // deflating the exact-zero eigenvalues of a rank-deficient input): the
    // rotation stops being unitary, or turns NaN when the product flushes
    // to zero.
    const s = ops.mul(unitPhase(C, a, aa), ops.div(ops.conj(b), ops.fromReal(r)));
    return .{ .c = c, .s = s };
}

/// z / |z| for a nonzero `z` with `absz = |z|`; a subnormal `z` is first
/// scaled by an exact power of two so the phase keeps full precision.
fn unitPhase(comptime C: type, z: C, absz: FactorOps(C).RealScalar) C {
    return fact.factUnitPhase(C, z, absz);
}

// Scratch-using Hessenberg reduction; callers supply the workspace allocator.
fn hessenbergWs(
    comptime C: type,
    allocator: std.mem.Allocator,
    h: [*]C,
    ld: usize,
    n: usize,
    refl: [*]C,
    ldr: usize,
    tau: []C,
) !void {
    if (n <= 2) return;
    const ops = FactorOps(C);
    const ybuf = try allocator.alloc(C, n);
    defer allocator.free(ybuf);
    var k: usize = 0;
    while (k + 3 <= n) : (k += 1) {
        const s = k + 1;
        const m = n - s;
        const x = h + k * ld + s;
        const lr = larfg(C, x, m);
        tau[k] = lr.tau;
        // store the embedded reflector
        const rcol = refl + k * ldr;
        var r: usize = 0;
        while (r < s) : (r += 1) rcol[r] = ops.zero();
        r = s;
        while (r < n) : (r += 1) rcol[r] = x[r - s];
        // column k becomes beta * e1 below the diagonal
        h[k * ld + s] = ops.fromReal(lr.beta);
        r = s + 1;
        while (r < n) : (r += 1) h[k * ld + r] = ops.zero();
        const v = rcol + s;
        const ct = ops.conj(tau[k]);
        // left application of H^H to columns k+1 .. n-1
        var j: usize = k + 1;
        while (j < n) : (j += 1) {
            const col = h + j * ld + s;
            const dot = fact.factDotConj(C, v, col, m);
            if (!ops.isZero(dot)) {
                fact.factAxpy(C, col, v, ops.neg(ops.mul(ct, dot)), m);
            }
        }
        // right application of H: y = H[:, s:n] * v
        @memset(ybuf, ops.zero());
        j = 0;
        while (j < m) : (j += 1) {
            const vj = v[j];
            if (!ops.isZero(vj)) fact.factAxpy(C, ybuf.ptr, h + (s + j) * ld, vj, n);
        }
        j = 0;
        while (j < m) : (j += 1) {
            const vj = v[j];
            const cc = ops.mul(tau[k], ops.conj(vj));
            if (!ops.isZero(cc)) fact.factAxpy(C, h + (s + j) * ld, ybuf.ptr, ops.neg(cc), n);
        }
    }
}

// Ahues-Tisseur deflation test (LAPACK zlahqr) for the subdiagonal H(i, i-1)
// of the transposed Hessenberg matrix ht (H(r,c) = ht[c + r*ld]). Relative to
// the neighbouring entries, so small eigenvalues are not lost to an absolute
// max|H| tolerance.
fn cDeflatable(comptime C: type, ht: []const C, ld: usize, i: usize, n: usize, ulp: FactorOps(C).RealScalar, smlnum: FactorOps(C).RealScalar) bool {
    const ops = FactorOps(C);
    const ro = FactorOps(ops.RealScalar);
    const s21 = ops.absVal(ht[(i - 1) + i * ld]);
    if (ro.leReal(s21, smlnum)) return true;
    const a = ht[(i - 1) + (i - 1) * ld];
    const b = ht[i + i * ld];
    var tst = ro.add(ops.absVal(a), ops.absVal(b));
    if (ro.isZero(tst)) {
        if (i >= 2) tst = ro.add(tst, ops.absVal(ht[(i - 2) + (i - 1) * ld]));
        if (i + 1 < n) tst = ro.add(tst, ops.absVal(ht[i + (i + 1) * ld]));
    }
    if (ro.gtReal(s21, ro.mul(ulp, tst))) return false;
    const s12 = ops.absVal(ht[i + (i - 1) * ld]);
    const ab = if (ro.gtReal(s21, s12)) s21 else s12;
    const ba = if (ro.gtReal(s21, s12)) s12 else s21;
    const bv = ops.absVal(b);
    const dv = ops.absVal(ops.sub(a, b));
    const aa = if (ro.gtReal(bv, dv)) bv else dv;
    const bb = if (ro.gtReal(bv, dv)) dv else bv;
    const sc = ro.add(aa, ab);
    const rhs = ro.mul(ulp, ro.mul(bb, ro.div(aa, sc)));
    return ro.leReal(ro.mul(ba, ro.div(ab, sc)), if (ro.gtReal(smlnum, rhs)) smlnum else rhs);
}

fn schurQR(
    comptime C: type,
    allocator: std.mem.Allocator,
    h: [*]C,
    ld: usize,
    n: usize,
    z: ?[*]C,
    ldz: usize,
    want_z: bool,
) !void {
    const ops = FactorOps(C);
    const R = ops.RealScalar;
    const ro = FactorOps(R);
    if (comptime R == f16) {
        // f16 has too little exponent range below the matrix scale for the
        // relative deflation test (its products underflow); iterate in f32.
        const Cw = jabr.Complex(f32);
        const nn = try mulSize(n, n);
        const hw = try allocator.alloc(Cw, nn);
        defer allocator.free(hw);
        const zw = try allocator.alloc(Cw, if (want_z) nn else 0);
        defer allocator.free(zw);
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var i: usize = 0;
            while (i < n) : (i += 1) {
                const x = h[i + j * ld];
                hw[i + j * n] = .{ .re = x.re, .im = x.im };
            }
        }
        try schurQR(Cw, allocator, hw.ptr, n, n, if (want_z) zw.ptr else null, n, want_z);
        j = 0;
        while (j < n) : (j += 1) {
            var i: usize = 0;
            while (i < n) : (i += 1) {
                const x = hw[i + j * n];
                h[i + j * ld] = .{ .re = @floatCast(x.re), .im = @floatCast(x.im) };
                if (want_z) {
                    const y = zw[i + j * n];
                    z.?[i + j * ldz] = .{ .re = @floatCast(y.re), .im = @floatCast(y.im) };
                }
            }
        }
        return;
    }
    if (want_z) fillIdentity(C, z.?, n, n, ldz, ops.zero(), ops.one());
    if (n <= 1) return;
    var maxv = ro.zero();
    {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var i: usize = 0;
            while (i < n) : (i += 1) {
                const av = ops.absVal(h[i + j * ld]);
                if (ro.gtReal(av, maxv)) maxv = av;
            }
        }
    }
    if (ro.isZero(maxv)) return;
    var ftz = FlushSubnormals.enterUnlessTiny(C, h, n, n, ld, 1);
    defer ftz.leave();
    const epsR = std.math.floatEps(R);
    // Underflow floor of the deflation test, as in the real path (f16 runs
    // in f32 above, where floatmin/eps is far below any matrix scale).
    const smlnum = ro.div(std.math.floatMin(R), epsR);
    const two = ro.add(ro.one(), ro.one());
    const three_four = ro.div(ro.add(ro.add(ro.one(), ro.one()), ro.one()), ro.add(ro.add(ro.one(), ro.one()), ro.add(ro.one(), ro.one())));
    // Work on the transpose HT (H(r,c) = HT[c + r*ld]) so the dominant
    // left update of H becomes a contiguous two-column update of HT.
    const ht = try allocator.alloc(C, try mulSize(ld, n));
    defer allocator.free(ht);
    {
        var r: usize = 0;
        while (r < n) : (r += 1) {
            var c: usize = 0;
            while (c < n) : (c += 1) ht[c + r * ld] = h[r + c * ld];
        }
    }
    var m = n;
    var iter: usize = 0;
    var kdefl: usize = 0;
    // As in LAPACK's zlahqr, bound the iterations spent on each deflation.
    const max_iters = 30 * @max(10, n);
    while (m > 1) {
        while (m > 1) {
            const i = m - 1;
            if (cDeflatable(C, ht, ld, i, n, epsR, smlnum)) {
                ht[(i - 1) + i * ld] = ops.zero();
                m -= 1;
                kdefl = 0;
                iter = 0;
            } else break;
        }
        if (m <= 1) break;
        var l = m - 1;
        while (l > 0) {
            if (cDeflatable(C, ht, ld, l, n, epsR, smlnum)) {
                ht[(l - 1) + l * ld] = ops.zero();
                break;
            }
            l -= 1;
        }
        iter += 1;
        if (iter > max_iters) return error.NoConvergence;
        const mb = m - 1;
        const a2 = ht[(mb - 1) + (mb - 1) * ld];
        const b2 = ht[mb + (mb - 1) * ld];
        const c2 = ht[(mb - 1) + mb * ld];
        const d2 = ht[mb + mb * ld];
        const delta = ops.mul(ops.sub(a2, d2), ops.fromReal(ro.div(ro.one(), two)));
        // Wilkinson shift of the trailing 2x2 block, scaled as in zlahqr:
        // once the block is below sqrt(floatMin) (deflating a cluster of
        // exact-zero eigenvalues gets there), delta^2 + b*c underflows to
        // zero, the shift loses the eigenvalue and the sweep cycles until
        // NoConvergence.
        const disc = blk: {
            var sc = ops.absVal(delta);
            const sb = ops.absVal(b2);
            const scc = ops.absVal(c2);
            if (ro.gtReal(sb, sc)) sc = sb;
            if (ro.gtReal(scc, sc)) sc = scc;
            if (ro.isZero(sc)) break :blk ops.zero();
            const inv = ops.fromReal(ro.div(ro.one(), sc));
            const ds = ops.mul(delta, inv);
            const r = csqrt(C, ops.mulAdd(ds, ds, ops.mul(ops.mul(b2, inv), ops.mul(c2, inv))));
            break :blk ops.mul(r, ops.fromReal(sc));
        };
        const l1 = ops.add(ops.add(d2, delta), disc);
        const l2 = ops.sub(ops.add(d2, delta), disc);
        kdefl += 1;
        var mu = if (!ro.gtReal(ops.absVal(ops.sub(l1, d2)), ops.absVal(ops.sub(l2, d2)))) l1 else l2;
        if (kdefl % 20 == 0) {
            mu = ops.add(ht[mb + mb * ld], ops.fromReal(ro.mul(three_four, ro.absVal(ops.realVal(ht[(mb - 1) + mb * ld])))));
        } else if (kdefl % 10 == 0) {
            mu = ops.add(ht[l + l * ld], ops.fromReal(ro.mul(three_four, ro.absVal(ops.realVal(ht[l + (l + 1) * ld])))));
        }
        // Implicit shifted Hessenberg QR step by chasing the bulge with
        // Givens rotations.  Each rotation is applied to both sides before
        // the next one, keeping the updates local (as in LAPACK zlahqr).
        var k: usize = l;
        while (k + 1 < m) : (k += 1) {
            const x = if (k == l) ops.sub(ht[k + k * ld], mu) else ht[(k - 1) + k * ld];
            const y = if (k == l) ht[k + (k + 1) * ld] else ht[(k - 1) + (k + 1) * ld];
            const gs = givensC(C, x, y);
            const c0 = if (k > 0) k - 1 else 0;
            // Eigenvalues only (no Z): as zlahqr with wantt = false, keep
            // the rotations inside the active window [l, m).
            const c_end = if (want_z) n else m;
            rotColsC(C, ht.ptr + k * ld + c0, ht.ptr + (k + 1) * ld + c0, c_end - c0, gs.c, ops.conj(gs.s));
            const r1 = @min(k + 3, m);
            const r0 = if (want_z) 0 else l;
            rightRotStridedC(C, ht.ptr + r0 * ld, ld, k, k + 1, r1 - r0, gs.c, gs.s);
            if (want_z) rotColsC(C, z.? + k * ldz, z.? + (k + 1) * ldz, n, gs.c, gs.s);
        }
    }
    {
        var r: usize = 0;
        while (r < n) : (r += 1) {
            var c: usize = 0;
            while (c < n) : (c += 1) h[r + c * ld] = ht[c + r * ld];
        }
    }
}

pub fn eigenGeneral(
    comptime T: type,
    ws: *jabr.Blas3(T).Workspace,
    a: jabr.Blas3(T).MatRef,
    values: ?[*]T,
    vectors: ?jabr.Blas3(T).MatMut,
    threads: usize,
    info: *usize,
) jabr.Error!void {
    info.* = 0;
    try checkThreads(T, ws, threads);
    try checkInputLd(T, a);
    if (a.rows != a.cols) return error.DimensionMismatch;
    const B = jabr.Blas3(T);
    if (B.RealScalar == T) return error.InvalidArgument; // complex scalars only
    const R = B.RealScalar;
    const ops = FactorOps(T);
    const ro = FactorOps(R);
    const n = a.rows;
    const want_v = vectors != null;
    if (want_v) try checkSquareColMajor(T, vectors.?, n);
    if (n == 0) return;
    const vals = values orelse return error.InvalidArgument;
    const allocator = ws.allocator;
    const h = try allocator.alloc(T, try mulSize(n, n));
    defer allocator.free(h);
    const ld = n;
    var scale = ro.zero();
    {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var i: usize = 0;
            while (i < n) : (i += 1) {
                const v = matGet(T, a, i, j);
                const av = ops.absVal(v);
                scale = maxAbsNan(@TypeOf(scale), scale, av);
            }
        }
    }
    if (isNanReal(R, scale)) {
        @memset(vals[0..n], nanOf(T));
        if (vectors) |vv| fillNan(T, vv.ptr, n, n, vv.ld);
        return;
    }
    if (ro.isZero(scale)) {
        @memset(vals[0..n], ops.zero());
        if (vectors) |vv| {
            fillIdentity(T, vv.ptr, n, n, vv.ld, ops.zero(), ops.one());
        }
        return;
    }
    scale = pow2Floor(R, scale);
    const tiny = realTiny(R, scale);
    const invs = ro.div(ro.one(), scale);
    {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var i: usize = 0;
            while (i < n) : (i += 1) {
                var v = matGet(T, a, i, j);
                if (tiny) v = ops.div(v, ops.fromReal(scale)) else v = ops.mul(v, ops.fromReal(invs));
                h.ptr[i + j * ld] = v;
            }
        }
    }
    const refl = try allocator.alloc(T, try mulSize(n, n));
    defer allocator.free(refl);
    const tau = try allocator.alloc(T, n);
    defer allocator.free(tau);
    @memset(tau, ops.zero());
    try hessenbergWs(T, allocator, h.ptr, ld, n, refl.ptr, n, tau);
    const z = try allocator.alloc(T, try mulSize(n, n));
    defer allocator.free(z);
    try schurQR(T, allocator, h.ptr, ld, n, if (want_v) z.ptr else null, n, want_v);
    if (!want_v) {
        var i: usize = 0;
        while (i < n) : (i += 1) vals[i] = ops.mul(h[i + i * ld], ops.fromReal(scale));
        return;
    }
    const y = try schurEigenvectors(T, R, allocator, h.ptr, ld, n);
    defer allocator.free(y);
    const w = try allocator.alloc(T, try mulSize(n, n));
    defer allocator.free(w);
    {
        const Zref = B.MatRef{ .ptr = z.ptr, .rows = n, .cols = n, .ld = n, .layout = .col_major };
        const Yref = B.MatRef{ .ptr = y.ptr, .rows = n, .cols = n, .ld = n, .layout = .col_major };
        const Wmut = B.MatMut{ .ptr = w.ptr, .rows = n, .cols = n, .ld = n, .layout = .col_major };
        try B.gemmStrided(ws, Wmut, Zref, false, false, Yref, false, false, ops.one(), ops.zero(), threads);
    }
    if (n > 2) {
        try applyEmbeddedReflectors(T, ws, w.ptr, n, n, n, refl.ptr, n, tau, n - 2, 1, threads);
    }
    const vv = vectors.?;
    {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var i: usize = 0;
            while (i < n) : (i += 1) vv.ptr[i + j * vv.ld] = w.ptr[i + j * n];
        }
    }
    var i: usize = 0;
    while (i < n) : (i += 1) vals[i] = ops.mul(h[i + i * ld], ops.fromReal(scale));
}

// ---------------------------------------------------------------------------
// Bidiagonalization and real bidiagonal SVD QR
// ---------------------------------------------------------------------------

fn bidiag(
    comptime T: type,
    allocator: std.mem.Allocator,
    a: [*]T,
    ld: usize,
    m: usize,
    n: usize,
    d: []FactorOps(T).RealScalar,
    e: []FactorOps(T).RealScalar,
    lstore: ?[*]T,
    rstore: ?[*]T,
    tau_l: []T,
    tau_r: []T,
    want_store: bool,
) !void {
    const ops = FactorOps(T);
    if (m == 0 or n == 0) return;
    const vtmp = try allocator.alloc(T, @max(m, n));
    defer allocator.free(vtmp);
    const ytmp = try allocator.alloc(T, m);
    defer allocator.free(ytmp);
    var k: usize = 0;
    while (k < n) : (k += 1) {
        const lm = m - k;
        const x = a + k * ld + k;
        const lr = larfg(T, x, lm);
        d[k] = lr.beta;
        tau_l[k] = lr.tau;
        if (want_store and lstore != null) {
            const col = lstore.? + k * m;
            var r: usize = 0;
            while (r < k) : (r += 1) col[r] = ops.zero();
            col[k] = ops.one();
            r = k + 1;
            while (r < m) : (r += 1) col[r] = x[r - k];
        }
        if (k + 1 < n) {
            const ct = ops.conj(lr.tau);
            var j: usize = k + 1;
            while (j < n) : (j += 1) {
                const col = a + j * ld + k;
                const dot = fact.factDotConj(T, x, col, lm);
                if (!ops.isZero(dot)) {
                    fact.factAxpy(T, col, x, ops.neg(ops.mul(ct, dot)), lm);
                }
            }
        }
        const lrlen = n - k - 1;
        if (lrlen > 0) {
            var j: usize = 0;
            while (j < lrlen) : (j += 1) {
                const val = a[k + (k + 1 + j) * ld];
                vtmp[j] = ops.conj(val);
            }
            const rr = larfg(T, vtmp.ptr, lrlen);
            e[k] = rr.beta;
            tau_r[k] = rr.tau;
            if (want_store and rstore != null) {
                const col = rstore.? + k * n;
                var r: usize = 0;
                while (r <= k) : (r += 1) col[r] = ops.zero();
                col[k + 1] = ops.one();
                j = 1;
                while (j < lrlen) : (j += 1) col[k + 1 + j] = vtmp[j];
            }
            const rows = m - k - 1;
            if (rows > 0) {
                @memset(ytmp[0..rows], ops.zero());
                j = 0;
                while (j < lrlen) : (j += 1) {
                    const uj = vtmp[j];
                    if (!ops.isZero(uj)) {
                        const col = a + (k + 1 + j) * ld + (k + 1);
                        fact.factAxpy(T, ytmp.ptr, col, uj, rows);
                    }
                }
                j = 0;
                while (j < lrlen) : (j += 1) {
                    const uj = vtmp[j];
                    const cc = ops.mul(rr.tau, ops.conj(uj));
                    if (!ops.isZero(cc)) {
                        const col = a + (k + 1 + j) * ld + (k + 1);
                        fact.factAxpy(T, col, ytmp.ptr, ops.neg(cc), rows);
                    }
                }
            }
        }
    }
}

fn bidiagQR(
    comptime R: type,
    allocator: std.mem.Allocator,
    d: []R,
    e: []R,
    ub: ?[*]R,
    vb: ?[*]R,
    n: usize,
) jabr.Error!void {
    if (comptime R == f16 or R == f32) {
        // Low-precision QR sweeps lose about n eps; iterate f16 in f32 and
        // f32 in f64 (as the Julia family does), then round back.
        const Rw = if (R == f16) f32 else f64;
        const nn = try mulSize(n, n);
        const buf = allocator.alloc(Rw, n + e.len + (if (ub != null) nn else 0) + (if (vb != null) nn else 0)) catch return error.OutOfMemory;
        defer allocator.free(buf);
        const dw = buf[0..n];
        const ew = buf[n .. n + e.len];
        var off = n + e.len;
        const uw: ?[*]Rw = if (ub != null) blk: {
            off += nn;
            break :blk buf[off - nn .. off].ptr;
        } else null;
        const vw: ?[*]Rw = if (vb != null) buf[off .. off + nn].ptr else null;
        for (d[0..n], dw) |x, *o| o.* = x;
        for (e, ew) |x, *o| o.* = x;
        try bidiagQR(Rw, allocator, dw, ew, uw, vw, n);
        for (dw, d[0..n]) |x, *o| o.* = @floatCast(x);
        for (ew, e) |x, *o| o.* = @floatCast(x);
        if (ub) |u| for (uw.?[0..nn], u[0..nn]) |x, *o| {
            o.* = @floatCast(x);
        };
        if (vb) |v| for (vw.?[0..nn], v[0..nn]) |x, *o| {
            o.* = @floatCast(x);
        };
        return;
    }
    const ro = FactorOps(R);
    const want_ub = ub != null;
    const want_vb = vb != null;
    if (want_ub) {
        @memset(ub.?[0 .. n * n], ro.zero());
        var i: usize = 0;
        while (i < n) : (i += 1) ub.?[i + i * n] = ro.one();
    }
    if (want_vb) {
        @memset(vb.?[0 .. n * n], ro.zero());
        var i: usize = 0;
        while (i < n) : (i += 1) vb.?[i + i * n] = ro.one();
    }
    if (n == 0) return;
    var maxv = ro.zero();
    {
        var i: usize = 0;
        while (i < n) : (i += 1) {
            const ad = ro.absVal(d[i]);
            if (ro.gtReal(ad, maxv)) maxv = ad;
            const ae = ro.absVal(e[i]);
            if (ro.gtReal(ae, maxv)) maxv = ae;
        }
    }
    if (ro.isZero(maxv)) return;
    maxv = pow2Floor(R, maxv);
    const tiny = realTiny(R, maxv);
    const invm = ro.div(ro.one(), maxv);
    {
        var i: usize = 0;
        while (i < n) : (i += 1) {
            if (tiny) {
                d[i] = ro.div(d[i], maxv);
                e[i] = ro.div(e[i], maxv);
            } else {
                d[i] = ro.mul(d[i], invm);
                e[i] = ro.mul(e[i], invm);
            }
        }
    }
    var ftz = FlushSubnormals.enterUnlessTinyPair(R, d[0..n], e[0..n]);
    defer ftz.leave();
    const epsR = std.math.floatEps(R);
    const eps2 = ro.mul(epsR, epsR);
    const sml = std.math.floatMin(R);
    // Generous per-eigenvalue sweep budget (LAPACK's dsteqr allows 30 per
    // eigenvalue); a stalled case then fails with NoConvergence in O(n) sweeps.
    const max_iters = @max(60, 30 * @sizeOf(R)) * @max(n, 10);
    const half = ro.div(ro.one(), ro.add(ro.one(), ro.one()));
    var converged = false;
    var iter: usize = 0;
    // max_iters sweeps, plus one final convergence test after the last one.
    while (iter <= max_iters) : (iter += 1) {
        {
            var i: usize = 0;
            while (i + 1 < n) : (i += 1) {
                const lhs = ro.mul(e[i], e[i]);
                const rhs = ro.add(ro.mul(eps2, ro.absVal(ro.mul(d[i], d[i + 1]))), sml);
                if (ro.leReal(lhs, rhs)) e[i] = ro.zero();
            }
        }
        var endc: usize = n;
        while (endc >= 2 and ro.leReal(ro.mul(e[endc - 2], e[endc - 2]), sml)) endc -= 1;
        if (endc == 1) {
            converged = true;
            break;
        }
        if (iter == max_iters) break;
        var st: usize = endc - 1;
        while (st > 0 and !ro.isZero(e[st - 1])) st -= 1;
        var found_zero = false;
        {
            var i = st;
            while (i + 1 < endc) : (i += 1) {
                if (ro.leReal(ro.absVal(d[i]), epsR)) {
                    found_zero = true;
                    var val = e[i];
                    e[i] = ro.zero();
                    var j = i + 1;
                    while (j < endc) : (j += 1) {
                        const gs = givensR(R, d[j], val);
                        d[j] = ro.sub(ro.mul(gs.c, d[j]), ro.mul(gs.s, val));
                        if (j + 1 < endc) {
                            const olde = e[j];
                            val = ro.mul(gs.s, olde);
                            e[j] = ro.mul(gs.c, olde);
                        }
                        if (want_vb) rotColsR(R, vb.?, n, j, i, n, gs.c, gs.s);
                    }
                }
            }
        }
        if (found_zero) continue;
        const end2 = endc - 2;
        const end1 = endc - 1;
        var t00 = ro.mul(d[end2], d[end2]);
        if (endc - st > 2) {
            const ee = e[endc - 3];
            t00 = ro.add(t00, ro.mul(ee, ee));
        }
        const t11 = ro.add(ro.mul(d[end1], d[end1]), ro.mul(e[endc - 2], e[endc - 2]));
        const t01 = ro.mul(d[end2], e[endc - 2]);
        const t01_2 = ro.mul(t01, t01);
        var mu = t11;
        if (ro.gtReal(t01_2, sml)) {
            const dd = ro.mul(ro.sub(t00, t11), half);
            var delta = ro.sqrtVal(ro.add(ro.mul(dd, dd), t01_2));
            if (ro.ltReal(dd, ro.zero())) delta = ro.neg(delta);
            mu = ro.sub(t11, ro.div(t01_2, ro.add(dd, delta)));
        }
        var y = ro.sub(ro.mul(d[st], d[st]), mu);
        var z = ro.mul(d[st], e[st]);
        var k = st;
        while (k + 1 < endc) : (k += 1) {
            const gs = givensR(R, y, z);
            var c = gs.c;
            var s = gs.s;
            if (k > st) e[k - 1] = ro.absVal(ro.sub(ro.mul(c, y), ro.mul(s, z)));
            const k1 = k + 1;
            {
                const dk = d[k];
                const ek = e[k];
                const tmp0 = ro.sub(ro.mul(c, dk), ro.mul(s, ek));
                const tmp1 = ro.add(ro.mul(s, dk), ro.mul(c, ek));
                d[k] = tmp0;
                e[k] = tmp1;
                y = tmp0;
                z = ro.neg(ro.mul(s, d[k1]));
                d[k1] = ro.mul(c, d[k1]);
            }
            if (want_ub) rotColsR(R, ub.?, n, k, k1, n, c, s);
            {
                const gs2 = givensR(R, y, z);
                c = gs2.c;
                s = gs2.s;
            }
            {
                d[k] = ro.sub(ro.mul(c, y), ro.mul(s, z));
                const tmp0 = ro.sub(ro.mul(c, e[k]), ro.mul(s, d[k1]));
                const tmp1 = ro.add(ro.mul(s, e[k]), ro.mul(c, d[k1]));
                e[k] = tmp0;
                d[k1] = tmp1;
                if (k + 2 < endc) {
                    y = e[k];
                    z = ro.neg(ro.mul(s, e[k1]));
                    e[k1] = ro.mul(c, e[k1]);
                }
            }
            if (want_vb) rotColsR(R, vb.?, n, k, k1, n, c, s);
        }
    }
    if (!converged) return error.NoConvergence;
    // positive diagonal, flipping the matching V columns
    {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            if (ro.ltReal(d[j], ro.zero())) {
                d[j] = ro.neg(d[j]);
                if (want_vb) {
                    const col = vb.? + j * n;
                    var i: usize = 0;
                    while (i < n) : (i += 1) col[i] = ro.neg(col[i]);
                }
            }
        }
    }
    // descending singular values (swap matching columns of both factors)
    {
        var k: usize = 0;
        while (k + 1 < n) : (k += 1) {
            var mv = d[k];
            var idx = k;
            var kk = k + 1;
            while (kk < n) : (kk += 1) {
                if (ro.gtReal(d[kk], mv)) {
                    mv = d[kk];
                    idx = kk;
                }
            }
            if (idx != k) {
                const tdval = d[k];
                d[k] = d[idx];
                d[idx] = tdval;
                if (want_ub) swapColsR(R, ub.?, n, k, idx, n);
                if (want_vb) swapColsR(R, vb.?, n, k, idx, n);
            }
        }
    }
    ftz.leave();
    {
        var i: usize = 0;
        while (i < n) : (i += 1) {
            d[i] = ro.mul(d[i], maxv);
            e[i] = ro.mul(e[i], maxv);
        }
    }
}

fn specPairSwapMask(comptime N: usize) @Vector(N, i32) {
    return comptime blk: {
        var m: [N]i32 = undefined;
        var i: usize = 0;
        while (i < N) : (i += 2) {
            m[i] = @intCast(i + 1);
            m[i + 1] = @intCast(i);
        }
        break :blk @bitCast(m);
    };
}

fn specAltSigns(comptime R: type, comptime N: usize) @Vector(N, R) {
    return comptime blk: {
        var m: [N]R = undefined;
        var i: usize = 0;
        while (i < N) : (i += 1) m[i] = if (i % 2 == 0) @as(R, 1) else @as(R, -1);
        break :blk @bitCast(m);
    };
}

fn rotColsC64(p1: [*]jabr.ComplexF64, p2: [*]jabr.ComplexF64, nr: usize, c: f64, s: jabr.ComplexF64) void {
    const VW = comptime @max(2, blas3_config.arch.lanesOf(f64));
    const Cper = VW / 2;
    const V = @Vector(VW, f64);
    const signs = comptime specAltSigns(f64, VW);
    const mask = comptime specPairSwapMask(VW);
    const a1: [*]f64 = @ptrCast(p1);
    const a2: [*]f64 = @ptrCast(p2);
    const vr_c: V = @splat(c);
    const sr: f64 = s.re;
    const si: f64 = s.im;
    const v_sr: V = @splat(sr);
    const v_nsr: V = @splat(-sr);
    const v_si_sign: V = @as(V, @splat(si)) * signs;
    var i: usize = 0;
    while (i + Cper <= nr) : (i += Cper) {
        const off = 2 * i;
        const av: V = @as(*align(1) const V, @ptrCast(a1 + off)).*;
        const bv: V = @as(*align(1) const V, @ptrCast(a2 + off)).*;
        const swa = @shuffle(f64, av, av, mask);
        const swb = @shuffle(f64, bv, bv, mask);
        // new a = c*a + conj(s)*b
        const conj_s_b = @mulAdd(V, v_sr, bv, v_si_sign * swb);
        const na = @mulAdd(V, vr_c, av, conj_s_b);
        // new b = -s*a + c*b
        const neg_s_a = @mulAdd(V, v_nsr, av, v_si_sign * swa);
        const nb = @mulAdd(V, vr_c, bv, neg_s_a);
        @as(*align(1) V, @ptrCast(a1 + off)).* = na;
        @as(*align(1) V, @ptrCast(a2 + off)).* = nb;
    }
    while (i < nr) : (i += 1) {
        const ar = a1[2 * i];
        const ai = a1[2 * i + 1];
        const br = a2[2 * i];
        const bi = a2[2 * i + 1];
        // Same fused operations as a SIMD lane, so each entry rounds
        // identically whether it falls in the vector body or this tail
        // (eigvals-only Schur sweeps use shorter ranges than eigen's).
        a1[2 * i] = @mulAdd(f64, c, ar, @mulAdd(f64, sr, br, si * bi));
        a1[2 * i + 1] = @mulAdd(f64, c, ai, @mulAdd(f64, sr, bi, -si * br));
        a2[2 * i] = @mulAdd(f64, c, br, @mulAdd(f64, -sr, ar, si * ai));
        a2[2 * i + 1] = @mulAdd(f64, c, bi, @mulAdd(f64, -sr, ai, -si * ar));
    }
}

fn rotColsC32(p1: [*]jabr.ComplexF32, p2: [*]jabr.ComplexF32, nr: usize, c: f32, s: jabr.ComplexF32) void {
    const VW = comptime @max(2, blas3_config.arch.lanesOf(f32));
    const Cper = VW / 2;
    const V = @Vector(VW, f32);
    const signs = comptime specAltSigns(f32, VW);
    const mask = comptime specPairSwapMask(VW);
    const a1: [*]f32 = @ptrCast(p1);
    const a2: [*]f32 = @ptrCast(p2);
    const vr_c: V = @splat(c);
    const sr: f32 = s.re;
    const si: f32 = s.im;
    const v_sr: V = @splat(sr);
    const v_nsr: V = @splat(-sr);
    const v_si_sign: V = @as(V, @splat(si)) * signs;
    var i: usize = 0;
    while (i + Cper <= nr) : (i += Cper) {
        const off = 2 * i;
        const av: V = @as(*align(1) const V, @ptrCast(a1 + off)).*;
        const bv: V = @as(*align(1) const V, @ptrCast(a2 + off)).*;
        const swa = @shuffle(f32, av, av, mask);
        const swb = @shuffle(f32, bv, bv, mask);
        const conj_s_b = @mulAdd(V, v_sr, bv, v_si_sign * swb);
        const na = @mulAdd(V, vr_c, av, conj_s_b);
        const neg_s_a = @mulAdd(V, v_nsr, av, v_si_sign * swa);
        const nb = @mulAdd(V, vr_c, bv, neg_s_a);
        @as(*align(1) V, @ptrCast(a1 + off)).* = na;
        @as(*align(1) V, @ptrCast(a2 + off)).* = nb;
    }
    while (i < nr) : (i += 1) {
        const ar = a1[2 * i];
        const ai = a1[2 * i + 1];
        const br = a2[2 * i];
        const bi = a2[2 * i + 1];
        // Same fused operations as a SIMD lane, so each entry rounds
        // identically whether it falls in the vector body or this tail
        // (eigvals-only Schur sweeps use shorter ranges than eigen's).
        a1[2 * i] = @mulAdd(f32, c, ar, @mulAdd(f32, sr, br, si * bi));
        a1[2 * i + 1] = @mulAdd(f32, c, ai, @mulAdd(f32, sr, bi, -si * br));
        a2[2 * i] = @mulAdd(f32, c, br, @mulAdd(f32, -sr, ar, si * ai));
        a2[2 * i + 1] = @mulAdd(f32, c, bi, @mulAdd(f32, -sr, ai, -si * ar));
    }
}

fn rotColsC(comptime C: type, p1: [*]C, p2: [*]C, nr: usize, c: FactorOps(C).RealScalar, s: C) void {
    if (C == jabr.ComplexF64) {
        rotColsC64(@ptrCast(p1), @ptrCast(p2), nr, @floatCast(c), s);
        return;
    }
    if (C == jabr.ComplexF32) {
        rotColsC32(@ptrCast(p1), @ptrCast(p2), nr, @floatCast(c), s);
        return;
    }
    const ops = FactorOps(C);
    const cs = ops.conj(s);
    const ns = ops.neg(s);
    const ct = ops.fromReal(c);
    var i: usize = 0;
    while (i < nr) : (i += 1) {
        const a = p1[i];
        const b = p2[i];
        p1[i] = ops.mulAdd(ct, a, ops.mul(cs, b));
        p2[i] = ops.mulAdd(ns, a, ops.mul(ct, b));
    }
}

fn rightRotStridedC(
    comptime C: type,
    ht: [*]C,
    ld: usize,
    k: usize,
    k1: usize,
    rows: usize,
    c: FactorOps(C).RealScalar,
    s: C,
) void {
    const ops = FactorOps(C);
    const ct = ops.fromReal(c);
    const cs = ops.conj(s);
    const ns = ops.neg(s);
    var i: usize = 0;
    while (i < rows) : (i += 1) {
        const p1 = ht + k + i * ld;
        const p2 = ht + k1 + i * ld;
        const a = p1[0];
        const b = p2[0];
        p1[0] = ops.mulAdd(ct, a, ops.mul(cs, b));
        p2[0] = ops.mulAdd(ns, a, ops.mul(ct, b));
    }
}

fn swapColsR(comptime R: type, m: [*]R, ld: usize, c1: usize, c2: usize, rows: usize) void {
    if (c1 == c2) return;
    const p1 = m + c1 * ld;
    const p2 = m + c2 * ld;
    var i: usize = 0;
    while (i < rows) : (i += 1) {
        const t = p1[i];
        p1[i] = p2[i];
        p2[i] = t;
    }
}

// Fast path for SVD of a real upper-bidiagonal factor through the symmetric
// tridiagonal B^T B and divide-and-conquer eigen solve.  Only used when the
// bidiagonal is well conditioned; otherwise the caller keeps the Golub-Kahan
// QR path.  `ub` receives the right factor V and `vb` the left factor U
// (matching the bidiagQR output convention used in svdFactor).
fn bidiagSvdFast(
    comptime T: type,
    comptime R: type,
    allocator: std.mem.Allocator,
    ws: *jabr.Blas3(T).Workspace,
    d: []R,
    e: []R,
    ub: [*]R,
    vb: [*]R,
    n: usize,
    threads: usize,
) jabr.Error!bool {
    if (n == 0) return false;
    // B'B squares the condition number (error ~ eps(Rw) * cond(B)^2), so
    // this path is only accurate in a much wider type: f16/f32 run it in f64
    // (cond(B) < 2000 keeps the error below eps(f32)); every other type
    // always takes Golub-Kahan QR.
    if (comptime !(R == f16 or R == f32)) return false;
    const Rw = f64;
    const ro = FactorOps(Rw);
    const dw = try allocator.alloc(Rw, n);
    defer allocator.free(dw);
    const ew = try allocator.alloc(Rw, n);
    defer allocator.free(ew);
    const dq = try allocator.alloc(Rw, n);
    defer allocator.free(dq);
    const sq = try allocator.alloc(Rw, n);
    defer allocator.free(sq);
    const qvec = try allocator.alloc(Rw, try mulSize(n, n));
    defer allocator.free(qvec);
    var i: usize = 0;
    while (i < n) : (i += 1) {
        dw[i] = @floatCast(d[i]);
        ew[i] = @floatCast(e[i]);
        var diag = ro.mul(dw[i], dw[i]);
        if (i > 0) diag = ro.add(diag, ro.mul(ew[i - 1], ew[i - 1]));
        dq[i] = diag;
        sq[i] = if (i + 1 < n) ro.mul(dw[i], ew[i]) else ro.zero();
    }
    try runTridiagDC(T, Rw, allocator, ws, dq, sq, qvec.ptr, n, n, threads);
    if (ro.leReal(dq[0], ro.zero())) return false;
    const dlast = if (ro.ltReal(dq[n - 1], ro.zero())) ro.zero() else dq[n - 1];
    const smax = ro.sqrtVal(dlast);
    const smin = ro.sqrtVal(dq[0]);
    const cthresh = @as(Rw, 5e-4);
    if (ro.leReal(smax, ro.zero()) or ro.leReal(smin, ro.mul(smax, cthresh))) return false;
    var j: usize = 0;
    while (j < n) : (j += 1) {
        const src = n - 1 - j;
        const dqsrc = if (ro.ltReal(dq[src], ro.zero())) ro.zero() else dq[src];
        const sj = ro.sqrtVal(dqsrc);
        i = 0;
        while (i < n) : (i += 1) {
            const vi = qvec[i + src * n];
            ub[i + j * n] = @floatCast(vi);
            var bv = ro.mul(dw[i], vi);
            if (i + 1 < n) bv = ro.add(bv, ro.mul(ew[i], qvec[(i + 1) + src * n]));
            vb[i + j * n] = @floatCast(ro.div(bv, sj));
        }
        d[j] = @floatCast(sj);
    }
    i = 0;
    while (i < n) : (i += 1) e[i] = FactorOps(R).zero();
    return true;
}

pub fn svdFactor(
    comptime T: type,
    ws: *jabr.Blas3(T).Workspace,
    a: jabr.Blas3(T).MatRef,
    out_u: ?jabr.Blas3(T).MatMut,
    out_s: ?[]FactorOps(T).RealScalar,
    out_vt: ?jabr.Blas3(T).MatMut,
    full: bool,
    threads: usize,
    info: *usize,
) jabr.Error!void {
    info.* = 0;
    try checkThreads(T, ws, threads);
    try checkInputLd(T, a);
    const ops = FactorOps(T);
    const R = ops.RealScalar;
    const ro = FactorOps(R);
    const m = a.rows;
    const n = a.cols;
    const rdim = @min(m, n);
    const vals = out_s orelse return error.InvalidArgument;
    if (vals.len < rdim) return error.DimensionMismatch;
    const wide = m < n;
    const M = if (wide) n else m;
    const N = if (wide) m else n;
    const want_uv = out_u != null or out_vt != null;
    const q_out_u = if (wide) m else (if (full) m else n);
    const rows_vt = if (wide) (if (full) n else m) else n;
    if (out_u) |u| {
        if (u.rows != m or u.cols != q_out_u) return error.DimensionMismatch;
        if (u.layout != .col_major or u.ld < m) return error.InvalidArgument;
    }
    if (out_vt) |v| {
        if (v.rows != rows_vt or v.cols != n) return error.DimensionMismatch;
        if (v.layout != .col_major or v.ld < rows_vt) return error.InvalidArgument;
    }
    if (rdim == 0) {
        // Nothing to compute; fill any requested orthogonal factor with its
        // identity-like convention.
        if (out_u) |u| {
            fillIdentity(T, u.ptr, u.rows, u.cols, u.ld, ops.zero(), ops.one());
        }
        if (out_vt) |v| {
            fillIdentity(T, v.ptr, v.rows, v.cols, v.ld, ops.zero(), ops.one());
        }
        return;
    }
    const allocator = ws.allocator;
    var scale = ro.zero();
    {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            var i: usize = 0;
            while (i < m) : (i += 1) {
                const av = ops.absVal(matGet(T, a, i, j));
                scale = maxAbsNan(@TypeOf(scale), scale, av);
            }
        }
    }
    if (isNanReal(R, scale)) {
        @memset(vals[0..rdim], nanOf(R));
        if (out_u) |u| fillNan(T, u.ptr, u.rows, u.cols, u.ld);
        if (out_vt) |v| fillNan(T, v.ptr, v.rows, v.cols, v.ld);
        return;
    }
    if (ro.isZero(scale)) {
        @memset(vals[0..rdim], ro.zero());
        if (out_u) |u| {
            fillIdentity(T, u.ptr, u.rows, u.cols, u.ld, ops.zero(), ops.one());
        }
        if (out_vt) |v| {
            fillIdentity(T, v.ptr, v.rows, v.cols, v.ld, ops.zero(), ops.one());
        }
        return;
    }
    scale = pow2Floor(R, scale);
    const tiny = realTiny(R, scale);
    const invs = ro.div(ro.one(), scale);
    const at = try allocator.alloc(T, try mulSize(M, N));
    defer allocator.free(at);
    {
        var j: usize = 0;
        while (j < N) : (j += 1) {
            var i: usize = 0;
            while (i < M) : (i += 1) {
                var v = if (wide) ops.conj(matGet(T, a, j, i)) else matGet(T, a, i, j);
                if (tiny) v = ops.div(v, ops.fromReal(scale)) else v = ops.mul(v, ops.fromReal(invs));
                at.ptr[i + j * M] = v;
            }
        }
    }
    const d = try allocator.alloc(R, N);
    defer allocator.free(d);
    const e = try allocator.alloc(R, N);
    defer allocator.free(e);
    @memset(d, ro.zero());
    @memset(e, ro.zero());
    const tau_l = try allocator.alloc(T, N);
    defer allocator.free(tau_l);
    const tau_r = try allocator.alloc(T, @max(N - 1, 1));
    defer allocator.free(tau_r);
    @memset(tau_l, ops.zero());
    @memset(tau_r, ops.zero());
    const lstore = try allocator.alloc(T, if (want_uv) try mulSize(M, N) else 0);
    defer allocator.free(lstore);
    const rstore = try allocator.alloc(T, if (want_uv) try mulSize(N, @max(N - 1, 1)) else 0);
    defer allocator.free(rstore);
    try bidiag(T, allocator, at.ptr, M, M, N, d, e, if (want_uv) lstore.ptr else null, if (want_uv) rstore.ptr else null, tau_l, tau_r, want_uv);
    const ub = try allocator.alloc(R, if (want_uv) try mulSize(N, N) else 0);
    defer allocator.free(ub);
    const vb = try allocator.alloc(R, if (want_uv) try mulSize(N, N) else 0);
    defer allocator.free(vb);
    // The real QR routine solves a lower-bidiagonal factor while the
    // bidiagonalization produces an upper one; swapping the factors corrects
    // the orientation.
    var used_fast = false;
    if (want_uv) {
        used_fast = try bidiagSvdFast(T, R, allocator, ws, d, e, ub.ptr, vb.ptr, N, threads);
    }
    if (!used_fast) {
        try bidiagQR(R, allocator, d, e, if (want_uv) ub.ptr else null, if (want_uv) vb.ptr else null, N);
    }
    var i: usize = 0;
    while (i < N) : (i += 1) vals[i] = ro.mul(d[i], scale);
    if (!want_uv) return;
    const q = if (full) M else N;
    const xu = try allocator.alloc(T, try mulSize(M, q));
    defer allocator.free(xu);
    @memset(xu, ops.zero());
    // effective left real factor is `vb`, right factor is `ub` after swap.
    {
        var j: usize = 0;
        while (j < N) : (j += 1) {
            var ii: usize = 0;
            while (ii < N) : (ii += 1) xu.ptr[ii + j * M] = ops.fromReal(vb[ii + j * N]);
        }
    }
    if (full) {
        var j: usize = N;
        while (j < M) : (j += 1) xu.ptr[j + j * M] = ops.one();
    }
    try applyEmbeddedReflectors(T, ws, xu.ptr, M, M, q, lstore.ptr, M, tau_l, N, 0, threads);
    const xv = try allocator.alloc(T, try mulSize(N, N));
    defer allocator.free(xv);
    {
        var j: usize = 0;
        while (j < N) : (j += 1) {
            var ii: usize = 0;
            while (ii < N) : (ii += 1) xv.ptr[ii + j * N] = ops.fromReal(ub[ii + j * N]);
        }
    }
    if (N > 1) {
        try applyEmbeddedReflectors(T, ws, xv.ptr, N, N, N, rstore.ptr, N, tau_r, N - 1, 1, threads);
    }
    if (!wide) {
        if (out_u) |u| {
            var j: usize = 0;
            while (j < q) : (j += 1) {
                var ii: usize = 0;
                while (ii < M) : (ii += 1) u.ptr[ii + j * u.ld] = xu.ptr[ii + j * M];
            }
        }
        if (out_vt) |v| {
            var j: usize = 0;
            while (j < N) : (j += 1) {
                var ii: usize = 0;
                while (ii < N) : (ii += 1) v.ptr[ii + j * v.ld] = ops.conj(xv.ptr[j + ii * N]);
            }
        }
    } else {
        if (out_u) |u| {
            var j: usize = 0;
            while (j < N) : (j += 1) {
                var ii: usize = 0;
                while (ii < N) : (ii += 1) u.ptr[ii + j * u.ld] = xv.ptr[ii + j * N];
            }
        }
        if (out_vt) |v| {
            var j: usize = 0;
            while (j < M) : (j += 1) {
                var ii: usize = 0;
                while (ii < q) : (ii += 1) v.ptr[ii + j * v.ld] = ops.conj(xu.ptr[j + ii * M]);
            }
        }
    }
}

test "dense factorization spectral: zero/NaN shortcuts write only the output matrix, not its padding" {
    const testing = std.testing;
    const T = f64;
    const B = jabr.Blas3(T);
    const al = testing.allocator;
    var ws = try B.Workspace.init(al, testing.io, 1);
    defer ws.deinit();
    const n: usize = 3;
    const ld: usize = 5; // vectors: a 3x3 view into a 5x3 buffer
    var a: [n * n]T = @splat(0);
    var vals: [n]T = undefined;
    var buf: [ld * n]T = @splat(7);
    var info: usize = 0;
    const aref = B.MatRef{ .ptr = &a, .rows = n, .cols = n, .ld = n, .layout = .col_major };
    const vm = B.MatMut{ .ptr = &buf, .rows = n, .cols = n, .ld = ld, .layout = .col_major };
    try eigenSym(T, &ws, aref, &vals, vm, true, false, 1, &info);
    var j: usize = 0;
    while (j < n) : (j += 1) {
        var i: usize = 0;
        while (i < ld) : (i += 1) {
            const want: T = if (i >= n) 7 else if (i == j) 1 else 0;
            try testing.expectEqual(want, buf[i + j * ld]);
        }
    }
    // NaN in, NaN out; padding still untouched.
    a[4] = std.math.nan(T);
    try eigenSym(T, &ws, aref, &vals, vm, true, false, 1, &info);
    for (vals) |v| try testing.expect(std.math.isNan(v));
    try testing.expect(std.math.isNan(buf[0]));
    try testing.expectEqual(@as(T, 7), buf[3]);
    try testing.expectEqual(@as(T, 7), buf[4]);
}

test "dense factorization spectral: complex eigenGeneral accepts a 0x0 input without values" {
    const testing = std.testing;
    const C = jabr.ComplexF64;
    const B = jabr.Blas3(C);
    var ws = try B.Workspace.init(testing.allocator, testing.io, 1);
    defer ws.deinit();
    var dummy: [1]C = undefined;
    var info: usize = 0;
    const aref = B.MatRef{ .ptr = &dummy, .rows = 0, .cols = 0, .ld = 1, .layout = .col_major };
    try eigenGeneral(C, &ws, aref, null, null, 1, &info);
}

test "dense factorization spectral: runTridiagDC writes identity eigenvectors for a zero tridiagonal" {
    const R = f64;
    const n = 3;
    const ldu = 4;
    var ws = try jabr.Blas3(R).Workspace.init(std.testing.allocator, std.testing.io, 1);
    defer ws.deinit();
    var d: [n]R = @splat(0);
    var e: [n]R = @splat(0);
    var u: [ldu * n]R = @splat(7);
    try runTridiagDC(R, R, std.testing.allocator, &ws, &d, &e, &u, ldu, n, 1);
    for (0..n) |j| {
        for (0..n) |i| try std.testing.expectEqual(@as(R, if (i == j) 1 else 0), u[i + j * ldu]);
        try std.testing.expectEqual(@as(R, 7), u[n + j * ldu]);
    }
}

test "dense factorization spectral: runTridiagDC leaves the eigenvector padding rows untouched" {
    const R = f64;
    const n = 3;
    const ldu = 4;
    var ws = try jabr.Blas3(R).Workspace.init(std.testing.allocator, std.testing.io, 1);
    defer ws.deinit();
    var d: [n]R = .{ 2, 3, 4 };
    var e: [n]R = .{ 1, 0.5, 0 };
    var u: [ldu * n]R = @splat(7);
    try runTridiagDC(R, R, std.testing.allocator, &ws, &d, &e, &u, ldu, n, 1);
    for (0..n) |j| try std.testing.expectEqual(@as(R, 7), u[n + j * ldu]);
}

// Deterministic test matrix in the spirit of test/spectral.jl's spec_data:
// smooth trigonometric entries (not symmetric, not normal) plus `shift` on
// the diagonal.
fn specTestEntry(i: usize, j: usize, seed: f64, comptime imag: bool) [2]f64 {
    const fi: f64 = @floatFromInt(i + 1);
    const fj: f64 = @floatFromInt(j + 1);
    const re = @sin(1.7 * (fi + 3 * fj) + 0.31 * fi * fj + seed) +
        0.7 * @cos(0.43 * fi * fi - 0.27 * fj * fj + 0.11 * fi * fj + 2 * seed);
    const im: f64 = if (imag) @cos(0.9 * (fi + 2 * fj) - 1.1 * seed) +
        0.5 * @sin(0.17 * fi * fj + 0.3 * fi - 0.5 * fj) else 0;
    return .{ re, im };
}

fn expectEigvalsMatchEigen(comptime T: type, n: usize, seed: f64, tol: f64) !void {
    const testing = std.testing;
    const al = testing.allocator;
    const is_complex = T == jabr.ComplexF32 or T == jabr.ComplexF64;
    const R = if (is_complex) FactorOps(T).RealScalar else T;
    const C = jabr.Complex(R);
    const B = jabr.Blas3(T);
    const Bc = jabr.Blas3(C);
    var ws = try B.Workspace.init(al, testing.io, 1);
    defer ws.deinit();
    const a = try al.alloc(T, n * n);
    defer al.free(a);
    for (0..n) |j| for (0..n) |i| {
        const e = specTestEntry(i, j, seed, is_complex);
        const shift: f64 = if (i == j and n > 1) 2 else 0;
        a[i + j * n] = if (is_complex)
            .{ .re = @floatCast(e[0] + shift), .im = @floatCast(e[1]) }
        else
            @floatCast(e[0] + shift);
    };
    const v1 = try al.alloc(C, n);
    defer al.free(v1);
    const v2 = try al.alloc(C, n);
    defer al.free(v2);
    const vec = try al.alloc(C, n * n);
    defer al.free(vec);
    var info: usize = 0;
    const aref = B.MatRef{ .ptr = a.ptr, .rows = n, .cols = n, .ld = n, .layout = .col_major };
    const vm = Bc.MatMut{ .ptr = vec.ptr, .rows = n, .cols = n, .ld = n, .layout = .col_major };
    if (is_complex) {
        try eigenGeneral(T, &ws, aref, v1.ptr, null, 1, &info);
        try eigenGeneral(T, &ws, aref, v2.ptr, vm, 1, &info);
    } else {
        try eigenGeneralReal(T, C, &ws, aref, v1.ptr, null, 1, &info);
        try eigenGeneralReal(T, C, &ws, aref, v2.ptr, vm, 1, &info);
    }
    // Greedy set match as spec_set_matches: each eigvals entry to the
    // nearest unused eigen value, relative to max(1, |x|).
    const used = try al.alloc(bool, n);
    defer al.free(used);
    @memset(used, false);
    for (v1) |x| {
        var best: usize = n;
        var bestd: f64 = std.math.inf(f64);
        for (v2, 0..) |y, j| {
            if (used[j]) continue;
            const d = std.math.hypot(@as(f64, x.re) - y.re, @as(f64, x.im) - y.im);
            if (d < bestd) {
                bestd = d;
                best = j;
            }
        }
        try testing.expect(best < n);
        used[best] = true;
        const ax = std.math.hypot(@as(f64, x.re), @as(f64, x.im));
        if (!(bestd <= tol * @max(1, ax))) {
            std.debug.print("eigvals/eigen mismatch T={s} complex={} n={d} seed={d}: |d|={e}\n", .{ @typeName(R), is_complex, n, seed, bestd });
            return error.TestExpectedApproxEqRel;
        }
    }
}

test "dense factorization spectral: eigvals (no Z) matches eigen values" {
    const sizes = [_]usize{ 1, 2, 3, 5, 12, 17, 40, 67 };
    const seeds = [_]f64{ 2.0, 0.3, 1.1 };
    for (seeds) |seed| for (sizes) |n| {
        try expectEigvalsMatchEigen(f64, n, seed, 1e-12);
        try expectEigvalsMatchEigen(f32, n, seed, 1e-6);
        try expectEigvalsMatchEigen(jabr.ComplexF64, n, seed, 1e-12);
        try expectEigvalsMatchEigen(jabr.ComplexF32, n, seed, 1e-6);
    };
}

test "dense factorization spectral: subnormal eigenvalues of a diagonal f32 matrix survive" {
    const testing = std.testing;
    const T = f32;
    const B = jabr.Blas3(T);
    const al = testing.allocator;
    var ws = try B.Workspace.init(al, testing.io, 1);
    defer ws.deinit();
    const n: usize = 130;
    const sub: f32 = @floatCast(@as(f64, 1e-39));
    try testing.expect(sub != 0 and @abs(sub) < std.math.floatMin(f32));
    const a = try al.alloc(T, n * n);
    defer al.free(a);
    @memset(a, 0);
    for (0..n) |i| a[i + i * n] = if (i < 65) 1 else sub;
    const vals = try al.alloc(T, n);
    defer al.free(vals);
    const vec = try al.alloc(T, n * n);
    defer al.free(vec);
    var info: usize = 0;
    const aref = B.MatRef{ .ptr = a.ptr, .rows = n, .cols = n, .ld = n, .layout = .col_major };
    const vm = B.MatMut{ .ptr = vec.ptr, .rows = n, .cols = n, .ld = n, .layout = .col_major };
    for ([_]bool{ true, false }) |want_v| {
        try eigenSym(T, &ws, aref, vals, if (want_v) vm else null, true, false, 1, &info);
        var lo = vals[0];
        var hi = vals[0];
        for (vals) |v| {
            lo = @min(lo, v);
            hi = @max(hi, v);
        }
        try testing.expectEqual(sub, lo);
        try testing.expectEqual(@as(T, 1), hi);
    } // The general (Schur) path must keep it too, with and without vectors.
    const C = jabr.Complex(T);
    const cvals = try al.alloc(C, n);
    defer al.free(cvals);
    const cvec = try al.alloc(C, n * n);
    defer al.free(cvec);
    const cvm = jabr.Blas3(C).MatMut{ .ptr = cvec.ptr, .rows = n, .cols = n, .ld = n, .layout = .col_major };
    for ([_]bool{ true, false }) |want_v| {
        try eigenGeneralReal(T, C, &ws, aref, cvals.ptr, if (want_v) cvm else null, 1, &info);
        var lo = cvals[0].re;
        for (cvals) |v| {
            try testing.expectEqual(@as(T, 0), v.im);
            lo = @min(lo, v.re);
        }
        try testing.expectEqual(sub, lo);
    }
}

test "dense factorization spectral: complex eigen of a rank-one matrix stays finite and unitary" {
    // Deflating the n-1 exact-zero eigenvalues drives the Hessenberg entries
    // below sqrt(floatMin): the complex Givens rotation used to divide by
    // the underflowed product r*|a| (NaN eigenpairs, non-unit vectors), and
    // the unscaled Wilkinson shift underflowed to the block mean, cycling
    // a 2x2 block until NoConvergence (n >= 33 in f64).
    const testing = std.testing;
    const al = testing.allocator;
    inline for (.{ jabr.ComplexF32, jabr.ComplexF64 }) |C| {
        const R = FactorOps(C).RealScalar;
        const B = jabr.Blas3(C);
        var ws = try B.Workspace.init(al, testing.io, 1);
        defer ws.deinit();
        for ([_]usize{ 4, 5, 9, 33, 50 }) |n| {
            const a = try al.alloc(C, n * n);
            defer al.free(a);
            for (0..n) |j| for (0..n) |i| {
                a[i + j * n] = .{ .re = @floatFromInt((i + 1) * (j % 3 + 1)), .im = 0 };
            };
            const vals = try al.alloc(C, n);
            defer al.free(vals);
            const vals2 = try al.alloc(C, n);
            defer al.free(vals2);
            const vec = try al.alloc(C, n * n);
            defer al.free(vec);
            var info: usize = 0;
            const aref = B.MatRef{ .ptr = a.ptr, .rows = n, .cols = n, .ld = n, .layout = .col_major };
            const vm = B.MatMut{ .ptr = vec.ptr, .rows = n, .cols = n, .ld = n, .layout = .col_major };
            try eigenGeneral(C, &ws, aref, vals.ptr, vm, 1, &info);
            try eigenGeneral(C, &ws, aref, vals2.ptr, null, 1, &info);
            var anorm: f64 = 0;
            for (a) |x| anorm = @max(anorm, @as(f64, x.re));
            const tol = 50.0 * @as(f64, @floatFromInt(n)) * @as(f64, std.math.floatEps(R));
            for (0..n) |k| {
                try testing.expect(std.math.isFinite(vals[k].re) and std.math.isFinite(vals[k].im));
                try testing.expect(std.math.isFinite(vals2[k].re) and std.math.isFinite(vals2[k].im));
                var nv: f64 = 0;
                var res: f64 = 0;
                for (0..n) |i| {
                    const x = vec[i + k * n];
                    nv += @as(f64, x.re) * x.re + @as(f64, x.im) * x.im;
                    var sr: f64 = 0;
                    var si: f64 = 0;
                    for (0..n) |j| {
                        sr += @as(f64, a[i + j * n].re) * vec[j + k * n].re;
                        si += @as(f64, a[i + j * n].re) * vec[j + k * n].im;
                    }
                    const l = vals[k];
                    sr -= @as(f64, l.re) * x.re - @as(f64, l.im) * x.im;
                    si -= @as(f64, l.re) * x.im + @as(f64, l.im) * x.re;
                    res = @max(res, std.math.hypot(sr, si));
                }
                try testing.expect(@abs(@sqrt(nv) - 1) <= tol);
                try testing.expect(res <= tol * anorm);
            }
        }
    }
}

// Complex Givens rotations from subnormal inputs: |a|, |b| and r carry only
// a subnormal's few bits, so c = |a| / r and |s| = |b| / r missed
// c^2 + |s|^2 = 1 (a = b = 3 * trueMin gave c = |s| = 0.75). Checked in
// coordinates scaled by an exact power of two so the check itself is exact.
test "dense factorization spectral: complex givens of subnormal inputs is unitary" {
    inline for (.{ jabr.ComplexF32, jabr.ComplexF64 }) |C| {
        const R = @TypeOf(@as(C, undefined).re);
        const ops = FactorOps(C);
        const tm = std.math.floatTrueMin(R);
        const fm = std.math.floatMin(R);
        const cases = [_][4]R{
            .{ 3 * tm, 0, 3 * tm, 0 },
            .{ tm, 2 * tm, 5 * tm, -tm },
            .{ 7 * tm, -3 * tm, 0, 2 * tm },
            .{ fm / 4, fm / 8, -fm / 2, fm / 16 },
            .{ 3 * tm, tm, 0.5, -0.25 },
            .{ 1, 0.5, 5 * tm, 3 * tm },
        };
        const up = std.math.ldexp(@as(R, 1), std.math.floatFractionalBits(R) + 2);
        for (cases) |cs| {
            const a = C{ .re = cs[0], .im = cs[1] };
            const b = C{ .re = cs[2], .im = cs[3] };
            const g = givensC(C, a, b);
            const unit = g.c * g.c + g.s.re * g.s.re + g.s.im * g.s.im;
            try std.testing.expectApproxEqAbs(@as(R, 1), unit, 8 * std.math.floatEps(R));
            // -conj(s) a + c b = 0 (scaled; skipped when scaling would
            // overflow the normal-sized cases).
            if (@max(ops.absVal(a), ops.absVal(b)) < fm) {
                const as = ops.mul(a, ops.fromReal(up));
                const bs = ops.mul(b, ops.fromReal(up));
                const res = ops.add(ops.neg(ops.mul(ops.conj(g.s), as)), ops.mul(ops.fromReal(g.c), bs));
                const rn = @max(ops.absVal(as), ops.absVal(bs));
                try std.testing.expect(ops.absVal(res) <= 8 * std.math.floatEps(R) * rn);
            }
        }
    }
}
