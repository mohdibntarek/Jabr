# Operations

The high-level Zig operations live on the workspace itself (`ws.mul`,
`ws.ldiv`, `ws.gemm`, ...), in the top-level `jabr.api` module
(`jabr.api.mul(&ws, ...)`, `jabr.api.dot(...)`), and in `jabr.Blas3(T)`
(`jabr.f64blas.mul(&ws, ...)`). All three forms call the same comptime-dispatched
sugar; workspace methods simply omit the leading `&ws` argument. For the
lower-level flat-buffer and BLAS-1/2 APIs, see [Low-level kernels](low-level.md).

## Operations

Matrix arguments are `anytype`: dense matrices, views or packed matrices in
any layout. Outputs must be mutable dense matrices or vectors.

| Function | Meaning | Options |
|---|---|---|
| `ws.mul(c, a, b, .{})` | `C = α A B + β C` | `alpha`, `beta`, `threads`, `allocator` |
| `ws.lmul(a, b, .{})` / `ws.rmul(b, a, .{})` | `B = A B` / `B = B A` in place | `threads`, `allocator` |
| `ws.ldiv(a, b, .{})` / `ws.rdiv(b, a, .{})` | `B = A⁻¹ (α B)` / `B = (α B) A⁻¹`, `A` triangular | `alpha`, `threads` |
| `ws.gemmt(c, a, b, .{})` | one triangle of `α op(A) op(B) + β C` | `uplo`, `alpha`, `beta`, `trans_a`, `trans_b`, `threads` |
| `ws.mulVec(y, a, x, .{})` | `y = α A x + β y` | `alpha`, `beta`, `allocator` |
| `jabr.api.lmulVec(t, x)` / `ldivVec(t, x)` | `x = T x` / `x = T⁻¹ x`, `T` triangular | |
| `ws.rankUpdate(p, x, .{})` | `P += α x xᵀ` (Hermitian: `α x xᴴ` with real `α`, a nonzero imaginary part is `error.InvalidArgument`), `P` mutable packed symmetric/Hermitian | `alpha` |
| `ws.rankUpdate2(p, x, y, .{})` | `P += α x yᵀ + α y xᵀ` (Hermitian: `α x yᴴ + conj(α) y xᴴ`), packed | `alpha` |

Each method above is also available as `jabr.api.<name>(&ws, ...)` and
`jabr.Blas3(T).<name>(&ws, ...)`, except that `mulVec`, `rankUpdate` and
`rankUpdate2` need no workspace there (`jabr.api.mulVec(y, a, x, .{})`,
`jabr.api.rankUpdate(p, x, .{})`). Level-1/2 operations (`dot`, `nrm2`,
`axpy`, `gemv`, `lmulVec`, ...) are available through `jabr.api` and
`Blas3(T)` without a workspace.

For dense matrices, the rank updates are `syr`/`her`/`syr2`/`her2` below.

`mul` chooses the kernel from the operand kinds, as in Julia: GEMM for dense
operands, SYMM/HEMM for symmetric/Hermitian views and packed matrices, TRMM
for triangular ones, on either side. When both factors are structured, one is
materialized; that and a triangular factor with `beta != 0` need an
`allocator`. `ldiv`/`rdiv` with a non-triangular `a` is a compile error.
Every pair of the twelve operand kinds is tested (`blas12_test.zig`).

```zig
var ws = try jabr.api.Workspace(f64).initDefault(gpa, io);
defer ws.deinit();

const a = try jabr.rowMajor(&a_buf, m, k);
const b = try jabr.rowMajor(&b_buf, k, n);
const c = try jabr.colMajor(&c_buf, m, n);

try ws.mul(c, a, b, .{ .alpha = 2, .threads = 4 });
try ws.mul(c, a.transpose(), b, .{});
try ws.mul(c, h, b, .{});                   // packed Hermitian × dense
try ws.ldiv(t.unitLower(), c, .{});         // TRSM
try ws.mulVec(y, a.symmetric(.lower), x, .{}); // SYMV

// Same calls, top-level:
try jabr.api.mul(&ws, c, a, b, .{});
```

### BLAS-named functions

`jabr.api` and `Blas3(T)` expose the BLAS operations by name, with options
structs; the level-3 ones are also workspace methods (`ws.gemm(...)`). Matrix
arguments accept views where the operation allows:

| Level | Functions |
|---|---|
| 1 | `dot` (conjugating), `dotu`, `nrm2`, `asum`, `iamax` (0-based `?usize`), `axpy`, `axpby`, `scal`, `copy`, `swap`, `rot` |
| 2 | `gemv` (`GemvOptions`: `alpha`, `beta`, `trans`), `symv`/`hemv` (`SymvOptions`: `uplo`, `alpha`, `beta`), `trmv`/`trsv` (`TrmvOptions`: `uplo`, `trans`, `diag`), `ger`/`geru`/`gerc`, `syr`/`her`/`syr2`/`her2` (`SyrOptions`: `uplo`, `alpha`) |
| 3 | `gemm`, `syrk`, `syr2k`, `herk`, `her2k`, `symm`, `hemm`, `trmm`, `trsm`, `gemmt` (see [Explicit BLAS calls](sugar.md)) |

```zig
const s = try jabr.api.dot(v, w);
try jabr.api.axpy(2, x, y);
try ws.gemm(c, a, b, .{ .beta = -1 });
```

The raw level-1/2 kernels, including band storage and `rotg`/`rotm`/`rotmg`,
are in `jabr.Blas12(T)`, re-exported through `Blas3(T)`; see
[Low-level kernels](low-level.md).

## Dense factorizations

Factorization objects have their own Julia-like methods (`ws.cholesky`,
`ws.lu`, `ws.qr`, `ws.ldlt`, `ws.lq`; then `F.solve`, `F.ldiv`, `F.L`, ...).
See [Dense factorizations](factorizations.md).
