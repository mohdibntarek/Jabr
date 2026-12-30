# Low-level kernels

The low-level Zig APIs are the layer beneath the high-level matrix types:

- `jabr.Blas3(T)` provides the flat-buffer BLAS-3 kernels, the strided
  flag-level layer, and BLAS-1/2 methods re-exported from `Blas12(T)`.
- `jabr.Blas12(T)` implements BLAS levels 1 and 2 on dense, band, and packed
  storage.

The higher-level Zig APIs are covered in [Matrices, vectors and views](matrices.md),
[Operations](operations.md), and [Explicit BLAS calls](sugar.md). For the Julia
implementations, see the Julia guide's [Low-level kernels](../julia/low-level.md).
Shared algorithm notes are in [Kernel design](../kernel-design.md).

## BLAS-1/2 kernels

`jabr.Blas12(T)` is the level-1/2 implementation. Level-1/2 work is memory
bound, so these kernels are plain loops rather than packed microkernels. They
stream memory well:

- dense matrix-vector products pick the loop order (dot-product rows or axpy
  columns) that walks the operand's contiguous dimension;
- band and packed kernels touch only stored entries (`O(n·k)` and `n²/2`);
- `dotu`/`dotc` use SIMD accumulators for `f32`/`f64` in Zig;
- `nrm2` scales as it accumulates, so it neither overflows nor underflows (the
  reference BLAS algorithm).

### Storage schemes

Matrix arguments come in three storage schemes:

| Scheme | Zig (`Blas12(T).Storage`) | Element `(i, j)` |
|---|---|---|
| dense | `.dense: MatMut` (either layout) | `A[i, j]` |
| band | `.band: Band{ab, m, kl, ku}` | `AB[ku + 1 + i - j, j]` (1-based) |
| packed | `.pack: Packed{data, n, upper}` | one triangle, column by column |

`Storage.denseRef`, `bandRef` and `packedRef` build read-only storage, and
`denseOf(m)` converts a native matrix. The band array itself may be row- or
column-major. Symmetric, Hermitian and triangular routines read only the
`upper` (or lower) triangle of their storage. Hermitian routines treat the
diagonal as real.

### Vectors

Zig kernels take `Vector(T)`/`ConstVector(T)` with a signed `inc`, following
BLAS: a negative increment walks from the end of the buffer. A zero `inc`
returns `error.InvalidArgument`.

### Routines

Flags select transpose, conjugation (`conj_a`), Hermitian versus symmetric
(`herm`), and an implicit unit diagonal (`unit`); triangle options use the
`upper`/`lower` enums.

| Zig (`Blas12(T)`) | Operation |
|---|---|
| `dotu`, `dotc` | `Σ x y`, `Σ conj(x) y` |
| `nrm2`, `asum`, `iamax` (0-based `?usize`) | norm, `Σ(\|re\|+\|im\|)`, index of the maximum |
| `axpy`, `axpby`, `scal` | `y += α x`, `y = α x + β y`, `x *= α` |
| `copy(x, y)`, `swap` | copy, swap |
| `rot`, `rotg` → `Givens{c, s, r}` | plane rotation, Givens construction |
| `rotm`, `rotmg` → `ModGivens` | modified Givens (real) |
| `gemv(a, tr, conj_a, x, alpha, beta, y)` | `y = α op(A) x + β y` (dense or band) |
| `ger(a, x, y, alpha, conj_y)` | `A += α x yᵀ` or `x yᴴ` |
| `symv(a, upper, herm, conj_a, x, alpha, beta, y)` | symmetric/Hermitian `y = α S x + β y` (any storage) |
| `syr`, `syr2`, `rankUpdate(a, upper, herm, x, y?, alpha, conj_v)` | rank-1/2 updates (dense or packed) |
| `trmv`, `trsv` | triangular product/solve (any storage) |
| `symm(a, upper, herm, conj_a, b, alpha, beta, c, left)`, `trmm`, `trsm` | structured `Storage` × dense matrix, one level-2 sweep per column/row |

All routines validate sizes and strides before touching memory and return
`error.DimensionMismatch` or `error.InvalidArgument`.

## BLAS-3 kernels

`jabr.Blas3(T)` covers the real and complex low-level BLAS-3 surface on
row-major flat buffers with explicit leading dimensions (`ld` in elements) and
explicit dimensions (`m`, `n`, `k`):

| Family | Zig entry points | Contract |
|---|---|---|
| GEMM | `gemmRaw`, `gemmNn`, `gemmNt`, `gemmTn`, `gemmTt` | `C = α·op(A)·op(B) + β·C`, with `op(A)` in `{A, Aᵀ, Aᴴ}` |
| SYRK | `syrkRaw`, `syrkLower`, `syrkUpper` | lower/upper triangle of `C = α·op(A)·op(A)ᵀ + β·C` with `op(A)∈{A, Aᵀ}` |
| SYR2K | `syr2kRaw` | triangle of `C = α·op(A)·op(B)ᵀ + α·op(B)·op(A)ᵀ + β·C` |
| HERK | `herkRaw` | Hermitian triangle of `C = α·op(A)·op(A)ᴴ + β·C`, real `α,β`, `op(A)∈{A, Aᴴ}` |
| HER2K | `her2kRaw` | Hermitian triangle of `C = α·op(A)·op(B)ᴴ + conj(α)·op(B)·op(A)ᴴ + β·C`, real `β` |
| SYMM / HEMM | `symmRaw`, `hemmRaw` | `C = α·A·B + β·C` (`side=.left`) or `α·B·A + β·C` (`side=.right`), symmetric/Hermitian `A` |
| TRMM | `trmmRaw` | `B = α·op(A)·B` or `α·B·op(A)`, all `side/uplo/trans/diag` |
| TRSM | `trsmRaw`, `trsmLower`, `trsmUpper` | solve `op(A)·X = α·B` or `X·op(A) = α·B`, all `side/uplo/trans/diag` |

Options use enums in Zig (`Trans.no/.transpose/.conjugate`,
`Uplo.lower/.upper`, `Side.left/.right`, `Diag.non_unit/.unit`). For complex
scalars, `.conjugate` conjugates the stored operand in addition to transposing
it; for real scalars it is a synonym for `.transpose` (SYRK/SYR2K included, as
in reference BLAS). Complex SYRK/SYR2K reject `.conjugate`, and complex
HERK/HER2K reject `.transpose`. Hermitian outputs force diagonal entries real,
except that HERK/HER2K with `α = 0` or `k = 0` and `β = 1` return without
touching `C`, as reference BLAS does. Leading dimensions must satisfy
`ld >= max(columns, 1)` for the stored orientation (e.g. `lda >= m` for a
transposed operand); padding columns are never read or written.

### Strided flag-level layer

Layout matrices, views, the Zig matrix types, and the C ABI call a layer that
takes strided matrix descriptors in either layout, plus independent transpose
and conjugate flags per operand. A column-major operand is the row-major
storage of its transpose, and a column-major output is computed as the
transposed product, so every mix of layouts maps onto one call of the
row-major cores with no copies.

| Zig (`Blas3(T)`) | Operation |
|---|---|
| `gemmStrided(ws, c, a, atr, acj, b, btr, bcj, alpha, beta, threads)` | `C = α op(A) op(B) + β C` |
| `gemmtStrided(ws, c, upper, a, atr, acj, b, btr, bcj, alpha, beta, threads)` | one triangle of `α op(A) op(B) + β C` (GEMMT) |
| `rankkStrided(...)` | SYRK/SYR2K/HERK/HER2K on one triangle |
| `symmStrided(...)` | SYMM/HEMM on either side, optionally conjugated |
| `triStrided(...)` | TRMM/TRSM on either side, any transpose/conjugate/unit combination |

Zig describes operands with `MatRef`/`MatMut` (`ptr`, `rows`, `cols`, `ld`,
`layout`). GEMMT reuses the rank-k machinery: only the blocks that intersect
the requested triangle are computed, so it costs about half a GEMM.

For direct control of flat row-major buffers and explicit leading dimensions,
call, for example,
`B3.gemmRaw(&ws, transa, transb, c.ptr, ldc, a.ptr, lda, b.ptr, ldb, m, n, k, alpha, beta, threads)`.
The other BLAS-3 families expose matching `...Raw` methods.

### Generic scalar path

Zig's `jabr.Blas3(T)` is comptime-generic: `f32`/`f64` select SIMD
microkernels, `ComplexF32`/`ComplexF64` (re-exported as `jabr.Complex(Float)`)
select complex SIMD microkernels, and every other scalar uses a generic scalar
microkernel through `scalar_ops.ScalarOps(T)` with the same packed/blocked
driver and threading. Custom scalar types must be commutative (the kernels
reorder products freely; quaternion-like types are not supported) and
implement:

```zig
const MyScalar = struct {
    pub fn zero() MyScalar { ... }
    pub fn one() MyScalar { ... }
    pub fn add(a: MyScalar, b: MyScalar) MyScalar { ... }
    pub fn sub(a: MyScalar, b: MyScalar) MyScalar { ... }
    pub fn mul(a: MyScalar, b: MyScalar) MyScalar { ... }
    pub fn div(a: MyScalar, b: MyScalar) MyScalar { ... }
    pub fn mulAdd(a: MyScalar, b: MyScalar, c: MyScalar) MyScalar { ... }
    pub fn neg(a: MyScalar) MyScalar { ... }
    pub fn isZero(a: MyScalar) bool { ... }
    pub fn isOne(a: MyScalar) bool { ... }
    // Optional complex-like support (used by conj / Hermitian variants):
    // pub const Base = RealPartType;
    // pub fn fromReal(r: Base) MyScalar { ... }
    // pub fn conj(a: MyScalar) MyScalar { ... }
    // pub fn realPart(a: MyScalar) MyScalar { ... }
};
```

Real-like custom types may omit the four optional complex helpers: `conj` and
`realPart` then default to the identity. Complex-like types must provide
`Base`, `fromReal`, and `conj` (checked at compile time). `realPart` is
optional: Hermitian diagonal projection falls back to `(a + conj(a)) / 2`.
The built-in `jabr.Complex(Float)` type implements them all.

## Compatibility notes

Zig's `Blas3(T)` `MR`/`NR`/`KC`/`MC`/`NC` are derived from the build target,
so their values depend on the CPU.

## Current limits

- Dense factorizations (Cholesky, LDLᵀ, LU, QR, LQ) are a layer above these
  kernels and live in the dedicated factorization guide; LAPACK is never called.
- Zig `f32`/`f64` and complex types use `@Vector` microkernels; generic scalar
  types use the scalar microkernel.
- TRSM does not skip zero off-diagonal coefficients, so `0·Inf`/`0·NaN`
  propagate as IEEE arithmetic dictates on every path. Paths differ in
  summation order, so results agree up to rounding.
- GEMMT (an extension in OpenBLAS and MKL) is implemented. Batched GEMM
  (`?gemm_batch`) is not.
- The high-level Zig operations dispatch at comptime on the operand kinds and
  layouts; unsupported combinations are compile errors. Operations that need a
  temporary return `error.AllocatorRequired` when no allocator is supplied.
  See [Operations](operations.md) and [C ABI](../capi.md).
