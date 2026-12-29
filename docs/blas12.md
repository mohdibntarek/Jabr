# BLAS-1/2 kernels

This page documents the low-level level-1 and level-2 kernels that
[`Jabr.BLAS`](blas.md), the [Julia matrix API](julia.md), the
[Zig matrix API](zig.md) and the [C ABI](capi.md) call. Each language has one
implementation: `Jabr.JuliaBlas12` in Julia (`src/blas12_julia.jl`) and
`jabr.Blas12(T)` in Zig (`native/src/blas12.zig`, re-exported through
`jabr.Blas3(T)`).

Level-1/2 work is memory bound, so the kernels are plain loops rather than
packed micro-kernels. They are written to stream memory well:

- dense matrix-vector products pick the loop order (dot-product rows or axpy
  columns) that walks the operand's contiguous dimension;
- band and packed kernels touch only stored entries (`O(n·k)` and `n²/2`);
- `dotu`/`dotc` use SIMD accumulators for `f32`/`f64` in Zig;
- `nrm2` scales as it accumulates, so it neither overflows nor underflows
  (the reference BLAS algorithm).

## Storage schemes

Matrix arguments come in three storage schemes:

| Scheme | Julia | Zig (`Blas12(T).Storage`) | Element `(i, j)` |
|---|---|---|---|
| dense | `_Dense(A)` for any `AbstractMatrix` | `.dense: MatMut` (either layout) | `A[i, j]` |
| band | `_Band(AB, kl, ku)` | `.band: Band{ab, m, kl, ku}` | `AB[ku + 1 + i - j, j]` (1-based) |
| packed | `_Packed(AP, n, upper)` | `.pack: Packed{data, n, upper}` | one triangle, column by column |

In Zig, `Storage.denseRef`, `bandRef` and `packedRef` build read-only storage,
and `denseOf(m)` converts a native matrix. The band array itself may be row-
or column-major.

Symmetric, Hermitian and triangular routines read only the `upper` (or lower)
triangle of their storage. Hermitian routines treat the diagonal as real.

## Vectors

Julia kernels take any `AbstractVector`, including strided and reversed
views. Zig kernels take `Vector(T)`/`ConstVector(T)` with a signed `inc`,
following BLAS: a negative increment walks from the end of the buffer.
A zero `inc` returns `error.InvalidArgument`; `Jabr.BLAS` reads zero-stride
inputs with the Julia kernels instead.

## Routines

Flags: `tr` transposes, `cj`/`conj_a` conjugates the stored matrix,
`herm` selects Hermitian instead of symmetric, and `unit` assumes a unit
diagonal.

| Julia (`JuliaBlas12`) | Zig (`Blas12(T)`) | Operation |
|---|---|---|
| `dotu(x, y)`, `dotc(x, y)` | `dotu`, `dotc` | `Σ x y`, `Σ conj(x) y` |
| `nrm2(x)`, `asum(x)`, `iamax(x)` | `nrm2`, `asum`, `iamax` (0-based `?usize`) | norm, `Σ(\|re\|+\|im\|)`, index of the maximum |
| `axpy!(a, x, y)`, `axpby!(a, x, b, y)`, `scal!(a, x)` | `axpy`, `axpby`, `scal` | |
| `copy!(y, x)`, `swap!(x, y)` | `copy(x, y)`, `swap` | |
| `rot!(x, y, c, s)`, `rotg(a, b)` | `rot`, `rotg` → `Givens{c, s, r}` | plane rotation |
| `rotm!(x, y, param)`, `rotmg(d1, d2, x1, y1)` | `rotm`, `rotmg` → `ModGivens` | modified Givens (real) |
| `gemv!(y, S, m, n, x, a, b, tr, cj)` | `gemv(a, tr, conj_a, x, alpha, beta, y)` | `y = α op(A) x + β y` (dense or band) |
| `ger!(S, m, n, x, y, a, cjy)` | `ger(a, x, y, alpha, conj_y)` | `A += α x yᵀ` or `x yᴴ` |
| `symv!(y, S, n, upper, herm, x, a, b, cja)` | `symv(a, upper, herm, conj_a, x, alpha, beta, y)` | symmetric/Hermitian `y = α S x + β y` (any storage) |
| `syr!(S, n, upper, herm, x, a)`, `syr2!(...)` | `syr`, `syr2`, `rankUpdate(a, upper, herm, x, y?, alpha, conj_v)` | rank-1/2 updates (dense or packed) |
| `trmv!(S, n, upper, tr, cj, unit, x)`, `trsv!(...)` | `trmv`, `trsv` | triangular product/solve (any storage) |
| (`Jabr._pk_symm!`, `_pk_trmm!`) | `symm(a, upper, herm, conj_a, b, alpha, beta, c, left)`, `trmm`, `trsm` | structured `Storage` × dense matrix, one level-2 sweep per column/row |

All routines validate sizes and strides before touching memory. Julia throws
`DimensionMismatch`/`ArgumentError`, and Zig returns `error.DimensionMismatch`
or `error.InvalidArgument`.

## Testing

- `native/src/blas12_test.zig` checks every routine against naive references,
  for all scalar types, strides (including negative ones), storage schemes
  and flags.
- `test/linalg/blas.jl` runs LinearAlgebra's BLAS tests through `Jabr.BLAS` on
  both implementations.
