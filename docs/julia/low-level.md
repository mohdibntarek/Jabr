# Low-level kernels

The low-level Julia kernels are the layer beneath the high-level API:

- `Jabr.JuliaBlas12` implements BLAS levels 1 and 2 on dense, band, and packed
  storage.
- `Jabr.JuliaBlas3` implements the full BLAS-3 surface on row-major flat
  buffers with explicit leading dimensions, and on layout matrices through the
  strided flag-level cores.

The higher-level Julia APIs are covered in [Matrices and views](matrices.md),
[Operations and Julia `LinearAlgebra`](operations.md), [Explicit BLAS calls](sugar.md),
and the [`Jabr.BLAS`](blas.md) reference. For the Zig implementations, see the
Zig guide's [Low-level kernels](../zig/low-level.md). Shared algorithm notes
are in [Kernel design](../kernel-design.md).

## BLAS-1/2 kernels

`Jabr.JuliaBlas12` is the pure-Julia BLAS-1/2 implementation. Level-1/2 work
is memory bound, so these kernels are plain loops rather than packed
microkernels. They stream memory well:

- dense matrix-vector products pick the loop order (dot-product rows or axpy
  columns) that walks the operand's contiguous dimension;
- band and packed kernels touch only stored entries (`O(n·k)` and `n²/2`);
- `nrm2` scales as it accumulates, so it neither overflows nor underflows (the
  reference BLAS algorithm).

### Storage schemes

Matrix arguments come in three storage schemes:

| Scheme | Julia | Element `(i, j)` |
|---|---|---|
| dense | `_Dense(A)` for any `AbstractMatrix` | `A[i, j]` |
| band | `_Band(AB, kl, ku)` | `AB[ku + 1 + i - j, j]` (1-based) |
| packed | `_Packed(AP, n, upper)` | one triangle, column by column |

Symmetric, Hermitian and triangular routines read only the `upper` (or lower)
triangle of their storage. Hermitian routines treat the diagonal as real.

### Vectors

Julia kernels take any `AbstractVector`, including strided and reversed views.
Flags select transpose (`tr`), conjugation (`cj`), Hermitian versus symmetric
(`herm`), and an implicit unit diagonal (`unit`); `upper` selects the stored
triangle.

### Routines

| Julia (`JuliaBlas12`) | Operation |
|---|---|
| `dotu(x, y)`, `dotc(x, y)` | `Σ x y`, `Σ conj(x) y` |
| `nrm2(x)`, `asum(x)`, `iamax(x)` | norm, `Σ(\|re\|+\|im\|)`, index of the maximum |
| `axpy!(a, x, y)`, `axpby!(a, x, b, y)`, `scal!(a, x)` | `y += a x`, `y = a x + b y`, `x *= a` |
| `copy!(y, x)`, `swap!(x, y)` | copy, swap |
| `rot!(x, y, c, s)`, `rotg(a, b)` | plane rotation, Givens construction |
| `rotm!(x, y, param)`, `rotmg(d1, d2, x1, y1)` | modified Givens (real) |
| `gemv!(y, S, m, n, x, a, b, tr, cj)` | `y = α op(A) x + β y` (dense or band) |
| `ger!(S, m, n, x, y, a, cjy)` | `A += α x yᵀ` or `x yᴴ` |
| `symv!(y, S, n, upper, herm, x, a, b, cja)` | symmetric/Hermitian `y = α S x + β y` (any storage) |
| `syr!(S, n, upper, herm, x, a)`, `syr2!(...)` | rank-1/2 updates (dense or packed) |
| `trmv!(S, n, upper, tr, cj, unit, x)`, `trsv!(...)` | triangular product/solve (any storage) |
| `Jabr._pk_symm!`, `_pk_trmm!` | structured packed × dense matrix, one level-2 sweep per column/row |

All routines validate sizes and strides before touching memory, throwing
`DimensionMismatch` or `ArgumentError`.

## BLAS-3 kernels

`Jabr.JuliaBlas3` covers the real and complex low-level BLAS-3 surface on
row-major flat buffers with explicit leading dimensions (`ld` in elements) and
explicit dimensions (`m`, `n`, `k`):

| Family | Julia entry points | Contract |
|---|---|---|
| GEMM | `gemm!`, `gemm_nn!`, `gemm_nt!`, `gemm_tn!`, `gemm_tt!` | `C = α·op(A)·op(B) + β·C`, with `op(A)` in `{A, Aᵀ, Aᴴ}` |
| SYRK | `syrk!`, `syrk_lower!`, `syrk_upper!` | lower/upper triangle of `C = α·op(A)·op(A)ᵀ + β·C` with `op(A)∈{A, Aᵀ}` |
| SYR2K | `syr2k!` | triangle of `C = α·op(A)·op(B)ᵀ + α·op(B)·op(A)ᵀ + β·C` |
| HERK | `herk!` | Hermitian triangle of `C = α·op(A)·op(A)ᴴ + β·C`, real `α,β`, `op(A)∈{A, Aᴴ}` |
| HER2K | `her2k!` | Hermitian triangle of `C = α·op(A)·op(B)ᴴ + conj(α)·op(B)·op(A)ᴴ + β·C`, real `β` |
| SYMM / HEMM | `symm!`, `hemm!` | `C = α·A·B + β·C` (`side='L'`) or `α·B·A + β·C` (`side='R'`), symmetric/Hermitian `A` |
| TRMM | `trmm!` | `B = α·op(A)·B` or `α·B·op(A)`, all `side/uplo/trans/diag` |
| TRSM | `trsm!`, `trsm_lower!`, `trsm_upper!` | solve `op(A)·X = α·B` or `X·op(A) = α·B`, all `side/uplo/trans/diag` |

Options use BLAS-compatible characters in Julia (`'N'/'T'/'C'`, `'L'/'U'`,
`'L'/'R'`, `'N'/'U'`). For complex scalars, `'C'` conjugates the stored operand
in addition to transposing it; for real scalars it is a synonym for `'T'`
(SYRK/SYR2K included, as in reference BLAS). Complex SYRK/SYR2K reject `'C'`,
and complex HERK/HER2K reject `'T'`. Hermitian outputs force diagonal entries
real, except that HERK/HER2K with `α = 0` or `k = 0` and `β = 1` return
without touching `C`, as reference BLAS does. Leading dimensions must satisfy
`ld >= max(columns, 1)` for the stored orientation (e.g. `lda >= m` for a
transposed operand); padding columns are never read or written.

### Strided flag-level layer

Layout matrices, views, and the high-level API call a layer that takes strided
matrix descriptors in either layout, plus independent transpose and conjugate
flags per operand. A column-major operand is the row-major storage of its
transpose, and a column-major output is computed as the transposed product, so
every mix of layouts maps onto one call of the row-major cores with no copies.

| Julia (`JuliaBlas3`) | Operation |
|---|---|
| `_gemm_core!` | `C = α op(A) op(B) + β C` |
| `_rankk_core!` (one term) | one triangle of `α op(A) op(B) + β C` (GEMMT) |
| `_rankk_core!` | SYRK/SYR2K/HERK/HER2K on one triangle |
| `_symm_core!` | SYMM/HEMM on either side, optionally conjugated |
| `_tri_core!` | TRMM/TRSM on either side, any transpose/conjugate/unit combination |

The layout-matrix API calls these cores through `_lgemm!`, `_lrankk!`,
`_lsymm!`, `_ltri!`, and `_lgemmt!`; the `Jabr.Julia` family uses the Julia
implementations. GEMMT reuses the rank-k machinery: only the blocks that
intersect the requested triangle are computed, so it costs about half a GEMM.

For direct control of flat row-major buffers and explicit leading dimensions,
call, for example,
`Jabr.JuliaBlas3.gemm!(ws, C, ldc, A, lda, B, ldb, m, n, k, alpha, beta; transa='N', transb='N', threads=...)`.
The other BLAS-3 families follow the same convention.

### Generic scalar path

Jabr's Julia implementation supports scalar types closed under `+`, `-`, `*`,
`/` (floating-point, `Float16`, `Complex`, `BigFloat`, rationals, dual
numbers, …) via scalar fallback loops; integer and `Bool` element types are not
supported. `conj` is used for `'C'`/Hermitian operations and `real` projects
Hermitian diagonals; real-like scalar types normally inherit identity `conj`
from Base. `syrk!` computes the non-conjugated symmetric `op(A)·op(A)ᵀ` (use
`herk!` for `A·Aᴴ`). The generic path applies `α` to the left operand before
the dot product (matching the packed paths) and preserves the same
triangle/padding and `α=0`/`β=0` semantics. Strided and non-`Vector` storage
also take this path.

## Compatibility notes

- The `SB` blocking constant was removed (`JuliaBlas3.SB`), as were Julia's
  module-level `MR`/`KC`/`MC`/`NC`; blocking is per element type
  (`_mr/_kc/_mc/_nc(T)` in Julia).
- Julia packed workspaces (now including `ComplexF32`/`ComplexF64`) hold tens
  of MB of packing buffers; create one and reuse it. Buffers passed to the
  inner `Workspace{T}(a, b, max_threads)` constructor must meet the new sizes.
  For `Float32`/`Float64` the B buffer must now hold
  `_b_need(T, max_threads)` elements, which can exceed the earlier
  `_kcp(T) * max(_nc(T) + 2mt*_nr(T), mt*_tri_segcols(T))` because the
  packed-B/direct-A path packs a deeper K panel. Size custom buffers with
  `_b_need` rather than copying the formula.

## Current limits

- Dense factorizations (Cholesky, LDLᵀ, LU, QR, LQ) are a layer above these
  kernels and live in the dedicated factorization guide; LAPACK is never called.
- Julia `Float32`/`Float64`/`ComplexF32`/`ComplexF64` use packed SIMD when every
  buffer has unit stride (a `Vector`, or a unit-stride view of an `Array`);
  strided views, other `AbstractVector`s, and other element types use the
  generic scalar fallback.
- TRSM does not skip zero off-diagonal coefficients, so `0·Inf`/`0·NaN`
  propagate as IEEE arithmetic dictates on every path. Paths differ in
  summation order, so results agree up to rounding.
- GEMMT (an extension in OpenBLAS and MKL) is implemented. Batched GEMM
  (`?gemm_batch`) is not.
- The sugar layer accepts dense column-major `Matrix`/unit-stride `SubArray`
  views, `Transpose` wrappers, real `Adjoint` wrappers, and the layout
  matrices of both families. Other `AbstractMatrix` types use generic scalar
  loops; exotic orientations that cannot be encoded by an `N`/`T`/`C` flag
  (such as a complex `Adjoint` of a column-major matrix in a rank-k update) are
  materialized internally. Supported column-major layouts never copy. See
  [Explicit BLAS calls](sugar.md).
