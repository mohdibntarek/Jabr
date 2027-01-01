# Dense and sparse factorizations

The native Zig implementation of dense **Cholesky**, **LDLᵀ**
(Bunch–Kaufman and unpivoted), **LU**, **QR** and **LQ** is comptime-generic
over the scalar type and works on row- or column-major inputs without copies
for dense matrices. Symmetric/Hermitian and general eigenvalue
decompositions and SVD live in `native/src/spectral.zig`, re-exported as
`jabr.spectral`; the high-level factor layer lives in `native/src/factors.zig`
and the raw descriptor kernels live in `native/src/factorizations.zig` and
`native/src/spectral.zig`, backing the C ABI used by Julia. All operate on the
same strided descriptors (`Blas3(T).MatRef` and `MatMut`), so inputs can be
row- or column-major without copies.

For Julia-facing usage see the Julia guide's
[Dense and sparse factorizations](../julia/factorizations.md) (`Jabr.cholesky` etc.); the
`Jabr.Zig` family calls the same Zig raw routines through the C ABI, so the
Zig ergonomic layer adds no overhead to Julia.

## High-level factor objects

Constructors are available as workspace methods (`ws.cholesky(allocator, a,
opts)`), top-level `jabr.api` functions (`jabr.api.cholesky(&ws, allocator,
a, opts)`), and `jabr.Blas3(T)` methods. They accept dense matrices in either
layout, `Symmetric`/`Hermitian` views, and packed symmetric/Hermitian inputs
where symmetric/Hermitian data is expected. Factor storage is allocated with
the explicit `allocator` argument and released with `F.free(allocator)`.
Argument order is uniform: the workspace comes first, then the allocator
(`ws.cholesky(allocator, a, …)`, `jabr.api.cholesky(&ws, allocator, a, …)`,
`F.solve(&ws, allocator, b, …)`, `F.ldiv(&ws, x, …)`). Calls that always
allocate their result take the allocator as a required argument; calls that
only sometimes need a temporary (`F.ldiv`, `ws.mul`) take an optional
`.allocator` in their options struct instead.

```zig
const std = @import("std");
const jabr = @import("jabr");

var ws = try jabr.api.Workspace(f64).initDefault(allocator, io);
defer ws.deinit();

const spd_data = [_]f64{ 4, 1, 0, 1, 4, 1, 0, 1, 4 }; // 3x3, row-major
const A = try jabr.rowMajor(&spd_data, 3, 3);
const F = try ws.cholesky(allocator, A, .{}); // or jabr.api.cholesky(&ws, allocator, A, .{})
defer F.free(allocator);

var rhs = [_]f64{ 1, 2, 3 };
const x = try F.solve(&ws, allocator, jabr.vector(&rhs), .{}); // A \ b
defer x.free(allocator);

var y = [_]f64{ 1, 2, 3 };
try F.ldiv(&ws, jabr.vector(&y), .{}); // in-place, no allocation here
const Ar = try F.reconstruct(allocator); // A ≈ L L^H
defer Ar.free(allocator);
const d = try F.det();
```

| Constructor | Factor | Options (defaults) |
|---|---|---|
| `ws.cholesky(allocator, a, .{})` | `CholeskyFactor(T)` | `CholeskyOptions{uplo=.upper, check=true, threads=1}` |
| `ws.ldlt(allocator, a, .{})` | `LdltFactor(T)` | `LdltOptions{uplo=.upper, pivot=true, check=true, threads=1}` |
| `ws.bunchkaufman(allocator, a, .{})` | `LdltFactor(T)` | as `ldlt` with `pivot=true` |
| `ws.lu(allocator, a, .{})` | `LuFactor(T)` | `LuOptions{check=true, threads=1}` |
| `ws.qr(allocator, a, .{})` | `QrFactor(T)` | `QrOptions{full=false, pivot=false, threads=1}` |
| `ws.lq(allocator, a, .{})` | `LqFactor(T)` | `LqOptions{threads=1}` |

`uplo` selects the triangle read from a plain dense matrix or the default for
wrappers without an explicit view. Wrapping input in `a.symmetric(.lower)` or
`a.hermitian(.upper)` uses the view's triangle and symmetry; packed
symmetric/Hermitian matrices use their packed triangle. A complex symmetric
Cholesky is rejected with `error.InvalidArgument` (use `ldlt`).

With `check = true` (the default), a non-positive Cholesky pivot returns
`error.NotPositiveDefinite` and a zero LU/LDLᵀ pivot returns `error.Singular`.
The eigenvalue and SVD iterations return `error.NoConvergence` if they run
out of iterations (in the C API, `JABR_NO_CONVERGENCE`).
With `check = false` the partial factor is returned and `F.info` records the
first bad 1-based pivot; `F.issuccess()` is `info == 0`.

### Accessors and solves

Every factor exposes zero-copy factor views (`get(i, j)`), or an explicitly
allocated `Q` where Householder vectors must be applied:

| Factor | Accessors / fields |
|---|---|
| `CholeskyFactor(T)` | `L()`, `U()`, `factors()`, `info`, `uplo` |
| `LdltFactor(T)` | `L()`, `D()`, `p` (0-based), `block2`, `herm`, `uplo`, `info` |
| `LuFactor(T)` | `L()`, `U()`, `factors()`, `p`/`ipiv` (0-based), `m`, `n`, `info` |
| `QrFactor(T)` | `R()`, `Q(allocator)`, `factors()`, `tau`, `p` (0-based), `m`, `n`, `full`, `pivoted`, `info` |
| `LqFactor(T)` | `L()`, `Q(allocator)`, `qr`, `m`, `n` |

All factors support:

- `F.ldiv(&ws, x, .{})` — solve in place for a mutable vector or matrix `x`.
  `FactorSolveOptions` has `threads` and an optional `allocator`; supply the
  allocator when a temporary is required (permuted LDLᵀ, pivoted QR or a
  strided vector RHS) or the call returns `error.AllocatorRequired`. As in
  Julia's `ldiv!`, `x` has `max(m, n)` rows: the right-hand side is read from
  its leading `m` rows and the solution is written to its leading `n` rows
  (least squares for a tall QR, minimum norm for a wide LQ).
- `F.solve(&ws, allocator, b, .{})` — allocating solve matching Julia's
  `F \ b`: returns a `Vector(T)` for a vector `b` and a column-major
  `ColMajorMatrix(T)` for a matrix `b`, freed with the same allocator.
- `F.reconstruct(allocator)` — materialize the original matrix (unpermuting
  pivoted factors) as a column-major `ColMajorMatrix(T)`.
- `F.det()` — determinant for square factors (including permutation and
  Householder reflection signs); returns `error.DimensionMismatch` for a
  rectangular LU/QR/LQ factor.
- `F.free(allocator)` — release factor storage.

```zig
// QR with column pivoting and least-squares solve.
const Fq = try ws.qr(allocator, A, .{ .pivot = true });
defer Fq.free(allocator);
const Q = try Fq.Q(allocator);
defer Q.free(allocator);
const R = Fq.R(); // A[:, p] = Q * R
const x_ls = try Fq.solve(&ws, allocator, jabr.vector(&rhs), .{}); // least squares
defer x_ls.free(allocator);
```

## Raw descriptor layer

The lower-level functions remain in `jabr.factorizations` (`F` below) and,
for eigen/SVD, `jabr.spectral` (`S`) for manual layouts and C ABI callers.
They take a `MatRef` input, write factor(s) to caller-owned mutable `MatMut`
buffers (column-major), and set `info` to `0` on success or the first bad
1-based pivot. The spectral functions always leave `info` at `0`; a failed
iteration returns `error.NoConvergence`.

| Function | Outputs |
|---|---|
| `F.choleskyFactor(T, ws, a, l, upper, herm, check, threads, info)` | lower `L` (`L*Lᴴ` / `L*Lᵀ`; `a ≈ L Lᴴ`) |
| `F.luFactor(T, base, ws, a, out, piv, check, threads, info)` | compact `L\U`, pivot rows in `piv` |
| `F.qrFactor(T, base, ws, a, out, tau, piv, pivot, threads, info)` | Householder reflectors/`R`, `tau`, column permutation |
| `F.ldltFactor(T, base, ws, a, l, d, perm, block2, upper, herm, pivot, check, threads, info)` | unit-lower `L` and block-diagonal `D`, 1×1/2×2 pivoting when `pivot` is true, natural permutation otherwise |
| `F.ldltFactorCompact(T, base, ws, a, l, ddiag, dsub, perm, block2, upper, herm, check, threads, info)` | pivoted LDLᵀ with `D` returned as its diagonal `ddiag` and the lower off-diagonal `dsub` of each 2×2 block (zero elsewhere) instead of a dense n×n `D` |
| `S.eigenSym(T, ws, a, values, vectors, upper, herm, threads, info)` | real `values` and column-major `vectors` for a symmetric/Hermitian input (`vectors` may be `null` for eigenvalues only) |
| `S.eigenGeneral(T, ws, a, values, vectors, threads, info)` | general complex-scalar eigenpairs (values/vectors are complex `T`; `vectors` may be `null`) |
| `S.eigenGeneralReal(T, C, ws, a, values, vectors, threads, info)` | general eigenpairs of a real `f32`/`f64` input (values/vectors are complex `C`; `vectors` may be `null`) |
| `S.svdFactor(T, ws, a, u, s, vt, full, threads, info)` | real singular values `s` and column-major `u`/`vt` (`u`/`vt` may be `null` for values only) |

```zig
const jabr = @import("jabr");
const F = jabr.factorizations;
const B = jabr.f64blas;

var ws = try B.Workspace.initDefault(allocator, io);
defer ws.deinit();

var a: [4]f64 = .{ 4, 1, 1, 3 };          // column-major 2x2
var l: [4]f64 = undefined;
const a_ref = B.MatRef{ .ptr = &a, .rows = 2, .cols = 2, .ld = 2, .layout = .col_major };
const l_mut = B.MatMut{ .ptr = &l, .rows = 2, .cols = 2, .ld = 2, .layout = .col_major };
var info: usize = 0;
try F.choleskyFactor(f64, &ws, a_ref, l_mut, true, false, true, 1, &info);
```

## Index bases

All pivoted raw routines (`luFactor`, `qrFactor`, `ldltFactor`,
`ldltFactorCompact`) take a
comptime `F.IndexBase`: `.zero` writes 0-based row/column/permutation entries
and `.one` writes 1-based entries. The branch is resolved at comptime, so the
pivot arrays have no runtime conversion overhead. The C ABI exposes both
conventions as `_0b` and `_1b` function suffixes; `Jabr.Zig` uses `_1b` and
1-based Julia arrays. The high-level Zig factor objects use 0-based indices.

- LU `piv[k]` is the row swapped with row `k` at step `k`.
- QR `piv[j]` is the original column placed at position `j`.
- LDLᵀ `perm[k]` is the original row/column placed at position `k`.

## Generic scalars

Built-in floats (`f16`, `f32`, `f64`, `f80`, `f128`), their `jabr.Complex`
counterparts and `c_longdouble` implement the required operations
automatically through the scalar-ops protocol and `jabr.factor_ops`. A custom
scalar used with factorizations implements the usual additive/multiplicative
protocol (`zero`, `one`, `add`, `sub`, `mul`, `div`, `mulAdd`, `neg`,
`isZero`, `isOne`) plus the factorization extras:

- `absVal(a) Real` returning the real scalar type (for the default real
  protocol `Real = T`);
- `sqrt(a)` (or `sqrtVal(a)`) on the real scalar type;
- an ordering predicate `lt(a, b) bool` on the real scalar type.

Complex-like custom scalars additionally provide `Base = Real`, `fromReal`,
`conj` and `realPart` as in the BLAS scalar protocol. The native unit tests
include a custom scalar exercising all four factorization families.

## Algorithms

The Zig backend mirrors the Julia-family algorithms and uses the Zig BLAS
kernels for all trailing updates and triangular solves:

- blocked/recursive right-looking Cholesky (`trsmStrided`/`rankkStrided`),
- recursive-panel LU with partial pivoting (`trsmStrided`/`gemmStrided`),
- blocked compact-WY QR plus a blocked column-pivoted QR panel with
  downdated column norms and trailing GEMM updates,
- blocked unpivoted LDLᵀ and blocked Bunch–Kaufman LDLᵀ with 1×1/2×2 pivots,
  partial panel factorization and triangular trailing updates (`gemmtStrided`),
- blocked Hermitian tridiagonalization with rank-2k trailing updates,
  divide-and-conquer real tridiagonal eigenvectors (with implicit QR for
  small leaf blocks), and compact-WY eigenvector accumulation,
- Householder Hessenberg reduction; real inputs use a cache-tiled Francis
  double-shift real Schur iteration and 2x2 complex Schur conversion, while
  complex inputs use shifted Hessenberg QR and triangular eigenvector
  back-substitution,
- Householder bidiagonalization with fused trailing updates; for `f16`/`f32`
  (real or complex) singular vectors of a well-conditioned factor, a
  symmetric tridiagonal `B'B` divide-and-conquer path computed in `f64`
  (forming `B'B` squares the condition number); Golub-Kahan QR for singular
  values only, every other type and ill-conditioned factors; and compact-WY
  singular-vector accumulation.

Factorization panel/level-1 helpers use the target architecture's SIMD lane
width (`blas3_config.arch`) for real and complex axpy, fused pair updates,
scale, dot-product, reflector and norm-reduction kernels, with a generic scalar
path for custom types. Recursive Cholesky runs its small off-diagonal TRSM and
rank-k updates serially, where waking the worker pool would cost more than the
update itself.
Factorization outputs are dense column-major matrices, matching the C ABI
contract. No host BLAS or LAPACK kernels are called.

## Sparse factorizations (`jabr.sparse`)

`native/src/sparse.zig` adds comptime-generic sparse direct factorizations
over compressed sparse columns. It is independent of the dense matrix entry
points and is available as `jabr.sparse`:

- `SparseMatrixView(T)` describes a CSC matrix (column pointer, row indices,
  values); `SparseMatrix(T)` is the owned helper.
- `IndexBase .zero` / `.one` selects 0-based or 1-based input/output index
  encoding at comptime (`encodeIndex`/`decodeIndex` compile away completely).
- Numeric kernels are parameterized by `FactorOps(T)`, so built-in real and
  complex types and custom scalar types implementing the factorization scalar
  protocol all use the same code.
- `choleskyFactor(T, base, allocator, matrix, check)` returns a
  `CholeskyFactor(T, base)`; `ldltFactor`, `luFactor` + `luSolve`, and
  `qrFactor` return the corresponding factor objects with encoded CSC
  structure, generic solves and `deinit`.
- `choleskyFactor` and `ldltFactor` read only the lower triangle (diagonal
  included) as a Hermitian matrix and return `error.InvalidArgument` for
  upper-triangle-only storage; LDLᵀ is unpivoted and returns
  `error.Singular` on a zero pivot. `choleskyFactor` with `check = false`
  continues through a non-positive pivot with `sqrt(|d|)` and records the
  first such column (1-based) in the factor's `info` field, like dense
  Cholesky. `luFactor` uses Gilbert–Peierls partial
  pivoting; `qrFactor` is an unpivoted Householder QR for `rows >= cols`
  (least squares when tall) that returns `error.Singular` on an exactly
  zero R pivot.
- Symbolic analysis computes the elimination tree and left-looking fill
  pattern; numeric kernels use support-aware loops and reuse the scalar
  protocol without conversions. Tests exercise both index bases, a custom
  scalar type alongside `f64`.
