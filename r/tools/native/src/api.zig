//! Julia-style top-level entry points for the native Zig API.
//!
//! Every function infers the scalar type from its workspace, matrix, vector
//! or packed operand, so callers do not need to pick `jabr.f64blas` explicitly:
//!
//! ```zig
//! var ws = try jabr.api.Workspace(f64).initDefault(allocator, io);
//! defer ws.deinit();
//! try jabr.api.mul(&ws, c, a, b, .{});
//! const F = try jabr.api.cholesky(&ws, allocator, a, .{});
//! defer F.free(allocator);
//! ```
//!
//! The same operations are available as methods on the workspace itself
//! (`ws.mul(...)`, `ws.cholesky(...)`), and through `Blas3(T)`.

const std = @import("std");
const jabr = @import("jabr.zig");

/// Workspace type for scalar `T` (same as `jabr.Blas3(T).Workspace`).
pub fn Workspace(comptime T: type) type {
    return jabr.Blas3(T).Workspace;
}

/// Factor types re-exported for convenience.
pub const CholeskyFactor = jabr.factors.CholeskyFactor;
pub const LdltFactor = jabr.factors.LdltFactor;
pub const LuFactor = jabr.factors.LuFactor;
pub const QrFactor = jabr.factors.QrFactor;
pub const LqFactor = jabr.factors.LqFactor;
/// Factorization and factor-solve options re-exported for convenience.
pub const CholeskyOptions = jabr.factors.CholeskyOptions;
pub const LdltOptions = jabr.factors.LdltOptions;
pub const LuOptions = jabr.factors.LuOptions;
pub const QrOptions = jabr.factors.QrOptions;
pub const LqOptions = jabr.factors.LqOptions;
pub const FactorSolveOptions = jabr.factors.FactorSolveOptions;

fn workspaceScalar(comptime W: type) type {
    const T = switch (@typeInfo(W)) {
        .pointer => |p| p.child,
        else => W,
    };
    if (!@hasDecl(T, "Scalar"))
        @compileError("expected a jabr workspace, got " ++ @typeName(W));
    return T.Scalar;
}

/// Scalar type of a matrix, view, packed matrix or vector value.
pub fn ScalarOf(comptime X: type) type {
    if (@hasDecl(X, "Scalar")) return X.Scalar;
    if (@hasField(X, "parent")) return ScalarOf(@TypeOf(@as(X, undefined).parent));
    @compileError("cannot infer scalar type from " ++ @typeName(X));
}

/// Real scalar type of a matrix, view, packed matrix or vector value.
pub fn RealScalarOf(comptime X: type) type {
    return jabr.Blas3(ScalarOf(X)).RealScalar;
}

// ---------------------------------------------------------------------------
// Julia-style top-level BLAS sugar
// ---------------------------------------------------------------------------

/// `C = alpha * A * B + beta * C` (see `jabr.Blas3(T).mul`).
pub fn mul(ws: anytype, c: anytype, a: anytype, b: anytype, opts: jabr.Blas3(workspaceScalar(@TypeOf(ws))).MulOptions) jabr.Error!void {
    return jabr.Blas3(workspaceScalar(@TypeOf(ws))).mul(ws, c, a, b, opts);
}
/// `B = A * B` in place.
pub fn lmul(ws: anytype, a: anytype, b: anytype, opts: jabr.Blas3(workspaceScalar(@TypeOf(ws))).InPlaceOptions) jabr.Error!void {
    return jabr.Blas3(workspaceScalar(@TypeOf(ws))).lmul(ws, a, b, opts);
}
/// `B = B * A` in place.
pub fn rmul(ws: anytype, b: anytype, a: anytype, opts: jabr.Blas3(workspaceScalar(@TypeOf(ws))).InPlaceOptions) jabr.Error!void {
    return jabr.Blas3(workspaceScalar(@TypeOf(ws))).rmul(ws, b, a, opts);
}
/// `B = A \\ (alpha * B)` in place for triangular `A`.
pub fn ldiv(ws: anytype, a: anytype, b: anytype, opts: jabr.Blas3(workspaceScalar(@TypeOf(ws))).SolveOptions) jabr.Error!void {
    return jabr.Blas3(workspaceScalar(@TypeOf(ws))).ldiv(ws, a, b, opts);
}
/// `B = (alpha * B) / A` in place for triangular `A`.
pub fn rdiv(ws: anytype, b: anytype, a: anytype, opts: jabr.Blas3(workspaceScalar(@TypeOf(ws))).SolveOptions) jabr.Error!void {
    return jabr.Blas3(workspaceScalar(@TypeOf(ws))).rdiv(ws, b, a, opts);
}
/// `C = alpha * op(A) * op(B) + beta * C`.
pub fn gemm(ws: anytype, c: anytype, a: anytype, b: anytype, opts: jabr.Blas3(workspaceScalar(@TypeOf(ws))).GemmOptions) jabr.Error!void {
    return jabr.Blas3(workspaceScalar(@TypeOf(ws))).gemm(ws, c, a, b, opts);
}
/// Triangle of `C = alpha * op(A) * op(A)^T + beta * C`.
pub fn syrk(ws: anytype, c: anytype, a: anytype, opts: jabr.Blas3(workspaceScalar(@TypeOf(ws))).SyrkOptions) jabr.Error!void {
    return jabr.Blas3(workspaceScalar(@TypeOf(ws))).syrk(ws, c, a, opts);
}
/// Triangle of `C = alpha*op(A)*op(B)^T + alpha*op(B)*op(A)^T + beta*C`.
pub fn syr2k(ws: anytype, c: anytype, a: anytype, b: anytype, opts: jabr.Blas3(workspaceScalar(@TypeOf(ws))).SyrkOptions) jabr.Error!void {
    return jabr.Blas3(workspaceScalar(@TypeOf(ws))).syr2k(ws, c, a, b, opts);
}
/// Hermitian rank-k update.
pub fn herk(ws: anytype, c: anytype, a: anytype, opts: jabr.Blas3(workspaceScalar(@TypeOf(ws))).HerkOptions) jabr.Error!void {
    return jabr.Blas3(workspaceScalar(@TypeOf(ws))).herk(ws, c, a, opts);
}
/// Hermitian rank-2k update.
pub fn her2k(ws: anytype, c: anytype, a: anytype, b: anytype, opts: jabr.Blas3(workspaceScalar(@TypeOf(ws))).Her2kOptions) jabr.Error!void {
    return jabr.Blas3(workspaceScalar(@TypeOf(ws))).her2k(ws, c, a, b, opts);
}
/// Symmetric multiply.
pub fn symm(ws: anytype, c: anytype, a: anytype, b: anytype, opts: jabr.Blas3(workspaceScalar(@TypeOf(ws))).SymmOptions) jabr.Error!void {
    return jabr.Blas3(workspaceScalar(@TypeOf(ws))).symm(ws, c, a, b, opts);
}
/// Hermitian multiply.
pub fn hemm(ws: anytype, c: anytype, a: anytype, b: anytype, opts: jabr.Blas3(workspaceScalar(@TypeOf(ws))).SymmOptions) jabr.Error!void {
    return jabr.Blas3(workspaceScalar(@TypeOf(ws))).hemm(ws, c, a, b, opts);
}
/// Triangular solve `op(T) * Y = alpha * X` / `Y * op(T) = alpha * X`.
pub fn trsm(ws: anytype, t: anytype, x: anytype, opts: jabr.Blas3(workspaceScalar(@TypeOf(ws))).TrsmOptions) jabr.Error!void {
    return jabr.Blas3(workspaceScalar(@TypeOf(ws))).trsm(ws, t, x, opts);
}
/// `X = alpha * op(T) * X` or `alpha * X * op(T)`.
pub fn trmm(ws: anytype, t: anytype, x: anytype, opts: jabr.Blas3(workspaceScalar(@TypeOf(ws))).TrmmOptions) jabr.Error!void {
    return jabr.Blas3(workspaceScalar(@TypeOf(ws))).trmm(ws, t, x, opts);
}
/// Triangle of `C = alpha * op(A) * op(B) + beta * C` (GEMMT).
pub fn gemmt(ws: anytype, c: anytype, a: anytype, b: anytype, opts: jabr.Blas3(workspaceScalar(@TypeOf(ws))).GemmtOptions) jabr.Error!void {
    return jabr.Blas3(workspaceScalar(@TypeOf(ws))).gemmt(ws, c, a, b, opts);
}
/// `y = alpha * A * x + beta * y`.
pub fn mulVec(y: anytype, a: anytype, x: anytype, opts: jabr.Blas3(ScalarOf(@TypeOf(y))).MulVecOptions) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(y))).mulVec(y, a, x, opts);
}

// ---------------------------------------------------------------------------
// Julia-style top-level level-1/2 sugar
// ---------------------------------------------------------------------------

/// `sum conj(x[i]) * y[i]`.
pub fn dot(x: anytype, y: anytype) jabr.Error!ScalarOf(@TypeOf(x)) {
    return jabr.Blas3(ScalarOf(@TypeOf(x))).dot(x, y);
}
/// `sum x[i] * y[i]`.
pub fn dotu(x: anytype, y: anytype) jabr.Error!ScalarOf(@TypeOf(x)) {
    return jabr.Blas3(ScalarOf(@TypeOf(x))).dotu(x, y);
}
/// Euclidean norm.
pub fn nrm2(x: anytype) jabr.Error!RealScalarOf(@TypeOf(x)) {
    return jabr.Blas3(ScalarOf(@TypeOf(x))).nrm2(x);
}
/// `sum |re| + |im|`.
pub fn asum(x: anytype) jabr.Error!RealScalarOf(@TypeOf(x)) {
    return jabr.Blas3(ScalarOf(@TypeOf(x))).asum(x);
}
/// 0-based index of the first maximal magnitude.
pub fn iamax(x: anytype) jabr.Error!?usize {
    return jabr.Blas3(ScalarOf(@TypeOf(x))).iamax(x);
}
/// `y = alpha * x + y`.
pub fn axpy(alpha: anytype, x: anytype, y: anytype) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(x))).axpy(alpha, x, y);
}
/// `y = alpha * x + beta * y`.
pub fn axpby(alpha: anytype, x: anytype, beta: anytype, y: anytype) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(x))).axpby(alpha, x, beta, y);
}
/// `x = alpha * x`.
pub fn scal(alpha: anytype, x: anytype) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(x))).scal(alpha, x);
}
/// `y = x`.
pub fn copy(x: anytype, y: anytype) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(x))).copy(x, y);
}
/// Exchange `x` and `y`.
pub fn swap(x: anytype, y: anytype) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(x))).swap(x, y);
}
/// Plane rotation.
pub fn rot(x: anytype, y: anytype, c: anytype, s: anytype) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(x))).rot(x, y, c, s);
}
/// `x = T * x` in place for triangular `T`.
pub fn lmulVec(t: anytype, x: anytype) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(x))).lmulVec(t, x);
}
/// `x = T \\ x` in place for triangular `T`.
pub fn ldivVec(t: anytype, x: anytype) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(x))).ldivVec(t, x);
}
/// `y = alpha * op(A) * x + beta * y`.
pub fn gemv(a: anytype, x: anytype, y: anytype, opts: jabr.Blas3(ScalarOf(@TypeOf(a))).GemvOptions) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(a))).gemv(a, x, y, opts);
}
/// Symmetric matrix-vector product.
pub fn symv(a: anytype, x: anytype, y: anytype, opts: jabr.Blas3(ScalarOf(@TypeOf(a))).SymvOptions) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(a))).symv(a, x, y, opts);
}
/// Hermitian matrix-vector product.
pub fn hemv(a: anytype, x: anytype, y: anytype, opts: jabr.Blas3(ScalarOf(@TypeOf(a))).SymvOptions) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(a))).hemv(a, x, y, opts);
}
/// `x = op(A) * x` for triangular `A`.
pub fn trmv(a: anytype, x: anytype, opts: jabr.Blas3(ScalarOf(@TypeOf(a))).TrmvOptions) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(a))).trmv(a, x, opts);
}
/// Solve `op(A) * x = b` in place for triangular `A`.
pub fn trsv(a: anytype, x: anytype, opts: jabr.Blas3(ScalarOf(@TypeOf(a))).TrmvOptions) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(a))).trsv(a, x, opts);
}
/// Rank-1 update of a dense matrix.
pub fn ger(a: anytype, x: anytype, y: anytype, alpha: anytype) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(a))).ger(a, x, y, alpha);
}
/// Rank-1 update with transpose.
pub fn geru(a: anytype, x: anytype, y: anytype, alpha: anytype) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(a))).geru(a, x, y, alpha);
}
/// Rank-1 update with conjugate transpose.
pub fn gerc(a: anytype, x: anytype, y: anytype, alpha: anytype) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(a))).gerc(a, x, y, alpha);
}
/// Symmetric rank-1 update.
pub fn syr(a: anytype, x: anytype, opts: jabr.Blas3(ScalarOf(@TypeOf(a))).SyrOptions) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(a))).syr(a, x, opts);
}
/// Hermitian rank-1 update.
pub fn her(a: anytype, x: anytype, opts: jabr.Blas3(ScalarOf(@TypeOf(a))).SyrOptions) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(a))).her(a, x, opts);
}
/// Symmetric rank-2 update.
pub fn syr2(a: anytype, x: anytype, y: anytype, opts: jabr.Blas3(ScalarOf(@TypeOf(a))).SyrOptions) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(a))).syr2(a, x, y, opts);
}
/// Hermitian rank-2 update.
pub fn her2(a: anytype, x: anytype, y: anytype, opts: jabr.Blas3(ScalarOf(@TypeOf(a))).SyrOptions) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(a))).her2(a, x, y, opts);
}
/// Rank-1 update of a packed symmetric/Hermitian matrix.
pub fn rankUpdate(p: anytype, x: anytype, opts: jabr.Blas3(ScalarOf(@TypeOf(p))).RankUpdateOptions) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(p))).rankUpdate(p, x, opts);
}
/// Rank-2 update of a packed symmetric/Hermitian matrix.
pub fn rankUpdate2(p: anytype, x: anytype, y: anytype, opts: jabr.Blas3(ScalarOf(@TypeOf(p))).RankUpdateOptions) jabr.Error!void {
    return jabr.Blas3(ScalarOf(@TypeOf(p))).rankUpdate2(p, x, y, opts);
}

// ---------------------------------------------------------------------------
// Julia-style top-level dense factorizations
// ---------------------------------------------------------------------------

/// Dense Cholesky factorization: `A = L * L^H`.
pub fn cholesky(ws: anytype, allocator: std.mem.Allocator, a: anytype, opts: CholeskyOptions) jabr.Error!jabr.factors.CholeskyFactor(workspaceScalar(@TypeOf(ws))) {
    return jabr.Blas3(workspaceScalar(@TypeOf(ws))).cholesky(ws, allocator, a, opts);
}
/// Dense LDL^T factorization.
pub fn ldlt(ws: anytype, allocator: std.mem.Allocator, a: anytype, opts: LdltOptions) jabr.Error!jabr.factors.LdltFactor(workspaceScalar(@TypeOf(ws))) {
    return jabr.Blas3(workspaceScalar(@TypeOf(ws))).ldlt(ws, allocator, a, opts);
}
/// Pivoted LDL^T (Bunch-Kaufman); alias for `ldlt` with `pivot = true`.
pub fn bunchkaufman(ws: anytype, allocator: std.mem.Allocator, a: anytype, opts: LdltOptions) jabr.Error!jabr.factors.LdltFactor(workspaceScalar(@TypeOf(ws))) {
    return jabr.Blas3(workspaceScalar(@TypeOf(ws))).bunchkaufman(ws, allocator, a, opts);
}
/// Dense LU factorization with partial pivoting.
pub fn lu(ws: anytype, allocator: std.mem.Allocator, a: anytype, opts: LuOptions) jabr.Error!jabr.factors.LuFactor(workspaceScalar(@TypeOf(ws))) {
    return jabr.Blas3(workspaceScalar(@TypeOf(ws))).lu(ws, allocator, a, opts);
}
/// Dense Householder QR factorization.
pub fn qr(ws: anytype, allocator: std.mem.Allocator, a: anytype, opts: QrOptions) jabr.Error!jabr.factors.QrFactor(workspaceScalar(@TypeOf(ws))) {
    return jabr.Blas3(workspaceScalar(@TypeOf(ws))).qr(ws, allocator, a, opts);
}
/// Dense LQ factorization.
pub fn lq(ws: anytype, allocator: std.mem.Allocator, a: anytype, opts: LqOptions) jabr.Error!jabr.factors.LqFactor(workspaceScalar(@TypeOf(ws))) {
    return jabr.Blas3(workspaceScalar(@TypeOf(ws))).lq(ws, allocator, a, opts);
}
