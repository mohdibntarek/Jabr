# Operations

The high-level Zig operations live in `jabr.Blas3(T)`. They dispatch at
comptime on the operand kinds and layouts. For the lower-level flat-buffer
and BLAS-1/2 APIs, see [Low-level kernels](low-level.md).

## Operations

All operations live in `jabr.Blas3(T)`. Matrix arguments are `anytype`: dense
matrices, views or packed matrices in any layout. Outputs must be mutable
dense matrices or vectors.

| Function | Meaning | Options |
|---|---|---|
| `mul(&ws, c, a, b, .{})` | `C = α A B + β C` | `alpha`, `beta`, `threads`, `allocator` |
| `lmul(&ws, a, b, .{})` / `rmul(&ws, b, a, .{})` | `B = A B` / `B = B A` in place | `threads`, `allocator` |
| `ldiv(&ws, a, b, .{})` / `rdiv(&ws, b, a, .{})` | `B = A⁻¹ (α B)` / `B = (α B) A⁻¹`, `A` triangular | `alpha`, `threads` |
| `gemmt(&ws, c, a, b, .{})` | one triangle of `α op(A) op(B) + β C` | `uplo`, `alpha`, `beta`, `trans_a`, `trans_b`, `threads` |
| `mulVec(y, a, x, .{})` | `y = α A x + β y` | `alpha`, `beta`, `allocator` |
| `lmulVec(t, x)` / `ldivVec(t, x)` | `x = T x` / `x = T⁻¹ x`, `T` triangular | |
| `rankUpdate(p, x, .{})` | `P += α x xᵀ` (Hermitian: `re(α) x xᴴ`), `P` mutable packed symmetric/Hermitian | `alpha` |
| `rankUpdate2(p, x, y, .{})` | `P += α x yᵀ + α y xᵀ` (Hermitian: `α x yᴴ + conj(α) y xᴴ`), packed | `alpha` |

For dense matrices, the rank updates are `syr`/`her`/`syr2`/`her2` below.

`mul` chooses the kernel from the operand kinds, as in Julia: GEMM for dense
operands, SYMM/HEMM for symmetric/Hermitian views and packed matrices, TRMM
for triangular ones, on either side. When both factors are structured, one is
materialized; that and a triangular factor with `beta != 0` need an
`allocator`. `ldiv`/`rdiv` with a non-triangular `a` is a compile error.
Every pair of the twelve operand kinds is tested (`blas12_test.zig`).

```zig
try L.mul(&ws, c, a.asConst(), b.transpose(), .{ .alpha = 2, .threads = 4 });
try L.mul(&ws, c, h.asConst(), b, .{});                   // packed Hermitian × dense
try L.ldiv(&ws, a.asConst().unitLower(), c, .{});         // TRSM
try L.mulVec(y, a.asConst().symmetric(.lower), x, .{});   // SYMV
```

### BLAS-named functions

The same struct exposes the BLAS operations by name, with options structs.
Matrix arguments accept views where the operation allows:

| Level | Functions |
|---|---|
| 1 | `dot` (conjugating), `dotu`, `nrm2`, `asum`, `iamax` (0-based `?usize`), `axpy`, `axpby`, `scal`, `copy`, `swap`, `rot` |
| 2 | `gemv` (`GemvOptions`: `alpha`, `beta`, `trans`), `symv`/`hemv` (`SymvOptions`: `uplo`, `alpha`, `beta`), `trmv`/`trsv` (`TrmvOptions`: `uplo`, `trans`, `diag`), `ger`/`geru`/`gerc`, `syr`/`her`/`syr2`/`her2` (`SyrOptions`: `uplo`, `alpha`) |
| 3 | `gemm`, `syrk`, `syr2k`, `herk`, `her2k`, `symm`, `hemm`, `trmm`, `trsm`, `gemmt` (see [Explicit BLAS calls](sugar.md)) |

The raw level-1/2 kernels, including band storage and `rotg`/`rotm`/`rotmg`,
are in `jabr.Blas12(T)`, re-exported through `Blas3(T)`; see
[Low-level kernels](low-level.md).
