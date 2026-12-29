# BLAS-3 kernels

This page documents the low-level BLAS-3 kernels. The high-level APIs come
first in the docs: [Julia matrix API](julia.md), [`Jabr.BLAS`](blas.md),
[Zig matrix API](zig.md), [C ABI](capi.md) and [BLAS-3 sugar](api.md). They
all end up in the two kernel layers described here, the row-major flat-buffer
kernels and the strided flag-level layer above them.

Both implementations cover the real and complex low-level BLAS-3 kernel
surface on row-major flat buffers with explicit leading dimensions (`ld` in
elements) and explicit dimensions (`m`, `n`, `k`):

| Family | Entry points (Julia / Zig) | Contract |
|---|---|---|
| GEMM | `gemm!` / `gemmRaw`, `gemm_nn!` / `gemmNn`, `gemm_nt!` / `gemmNt`, `gemm_tn!` / `gemmTn`, `gemm_tt!` / `gemmTt` | `C = α·op(A)·op(B) + β·C`, with `op(A)` in `{A, Aᵀ, Aᴴ}` |
| SYRK | `syrk!`, `syrk_lower!`, `syrk_upper!` / `syrkRaw`, `syrkLower`, `syrkUpper` | lower/upper triangle of `C = α·op(A)·op(A)ᵀ + β·C` with `op(A)∈{A, Aᵀ}` |
| SYR2K | `syr2k!` / `syr2kRaw` | triangle of `C = α·op(A)·op(B)ᵀ + α·op(B)·op(A)ᵀ + β·C` |
| HERK | `herk!` / `herkRaw` | Hermitian triangle of `C = α·op(A)·op(A)ᴴ + β·C`, real `α,β`, `op(A)∈{A, Aᴴ}` |
| HER2K | `her2k!` / `her2kRaw` | Hermitian triangle of `C = α·op(A)·op(B)ᴴ + conj(α)·op(B)·op(A)ᴴ + β·C`, real `β` |
| SYMM / HEMM | `symm!`, `hemm!` / `symmRaw`, `hemmRaw` | `C = α·A·B + β·C` (`side='L'`) or `α·B·A + β·C` (`side='R'`), symmetric/Hermitian `A` |
| TRMM | `trmm!` / `trmmRaw` | `B = α·op(A)·B` or `α·B·op(A)`, all `side/uplo/trans/diag` |
| TRSM | `trsm!`, `trsm_lower!`, `trsm_upper!` / `trsmRaw`, `trsmLower`, `trsmUpper` | solve `op(A)·X = α·B` or `X·op(A) = α·B`, all `side/uplo/trans/diag` |

Options use BLAS-compatible characters in Julia (`'N'/'T'/'C'`, `'L'/'U'`,
`'L'/'R'`, `'N'/'U'`) and enums in Zig (`Trans.no/.transpose/.conjugate`,
`Uplo.lower/.upper`, `Side.left/.right`, `Diag.non_unit/.unit`). For complex
scalars, `'C'`/`.conjugate` conjugates the stored operand in addition to
transposing it; for real scalars it is a synonym for `'T'`/`.transpose`
(SYRK/SYR2K included, as in reference BLAS). Complex SYRK/SYR2K reject `'C'`,
and complex HERK/HER2K reject `'T'`. Hermitian outputs force diagonal entries
real, except that HERK/HER2K with `α = 0` or `k = 0` and `β = 1` return
without touching `C`, as reference BLAS does. Leading
dimensions must satisfy `ld >= max(columns, 1)` for the stored orientation
(e.g. `lda >= m` for a transposed operand); padding columns are never read or
written.

## Strided flag-level layer

Layout matrices, views, the Zig matrix types and the C ABI call a layer that
takes strided matrix descriptors in either layout, plus independent transpose
and conjugate flags per operand. A column-major operand is the row-major
storage of its transpose, and a column-major output is computed as the
transposed product, so every mix of layouts maps onto one call of the
row-major cores with no copies.

| Zig (`Blas3(T)`) | Julia (`JuliaBlas3`) | Operation |
|---|---|---|
| `gemmStrided(ws, c, a, atr, acj, b, btr, bcj, alpha, beta, threads)` | `_gemm_core!` | `C = α op(A) op(B) + β C` |
| `gemmtStrided(ws, c, upper, a, atr, acj, b, btr, bcj, alpha, beta, threads)` | `_rankk_core!` (one term) | one triangle of `α op(A) op(B) + β C` (GEMMT) |
| `rankkStrided(...)` | `_rankk_core!` | SYRK/SYR2K/HERK/HER2K on one triangle |
| `symmStrided(...)` | `_symm_core!` | SYMM/HEMM on either side, optionally conjugated |
| `triStrided(...)` | `_tri_core!` | TRMM/TRSM on either side, any transpose/conjugate/unit combination |

Zig describes operands with `MatRef`/`MatMut` (`ptr`, `rows`, `cols`, `ld`,
`layout`). Julia passes layout matrices, and the `_lgemm!`, `_lrankk!`,
`_lsymm!`, `_ltri!` and `_lgemmt!` methods of each workspace type pick the
Julia or Zig implementation.

GEMMT reuses the rank-k machinery: only the blocks that intersect the
requested triangle are computed, so it costs about half a GEMM.

## Algorithm structure

### Real SIMD path (`Float32`/`Float64`)

Both implementations use Goto/BLIS-style five-loop blocking:

1. Cache blocks are derived at comptime in Zig from the target architecture and
   cache hierarchy (`native/src/blas3_config.zig`; `KC/MC/NC` tuned per type,
   with AVX2/AVX-512 register tiles) and mirrored in Julia's typed blocking
   helpers (`KC = 256`; e.g. f64 `MC = 480, NC = 4080`, f32
   `MC = 960, NC = 4080`, complex `MC = 240/639`).
2. Packed A micro-panels (`MR × KCP`, `KUNROLL` padded) and packed B
   micro-panels (`KCP × NR`, `NR = NRV × VW`, with `VW = 4` f64 / `8` f32);
   register tile shapes are selected by a load/register model (e.g. f64
   `4×12`, f32 `6×16`, complex `3×4`/`3×8` in Julia and `1×12`/`1×24` in
   Zig). Zig's SIMD microkernel prefetches the next packed A and B lines.
3. Fast full-tile microkernels add directly into pre-scaled `C`; partial edge
   tiles and masked triangle tiles use a bounds-aware store path that only
   accumulates the active vector groups for narrow column tails (for example
   f64 4/8-column tails and complex partial panels), avoiding full-width work
   on edge tiles. `α` is folded into packed A (or the left operand); `β`
   scaling is applied once on the output (or selected triangle) before
   accumulation.
4. Complex `ComplexF32`/`ComplexF64` operands use the same packed/blocked
   drivers with split real/imaginary packed panels and vectorized complex
   microkernels (`(a·b).re = aᵣbᵣ − aᵢbᵢ`, `(a·b).im = aᵣbᵢ + aᵢbᵣ`), so
   conjugation/transposition happens during packing with no extra copies.
   Complex transposed packing and triangular diagonal split/merge use SIMD
   shuffle kernels.
5. Threading partitions output columns (GEMM/SYMM/HEMM/SYRK/SYR2K/HERK/HER2K;
   tall-skinny GEMMs split rows instead) or independent solution columns/rows
   (TRMM/TRSM) into disjoint strips; every output element is produced by one
   worker with the same k-ascending order as the serial path, and full tiles,
   edge tiles and scalar tails all use the same fused multiply-add rounding
   (FMA when the CPU has it), so results are bitwise identical across thread
   counts. Full-output GEMM cooperatively packs shared A panels across workers
   and splits columns into equal strips; triangular modes split contiguous
   column ranges by estimated triangular work (using mirrored tile pairs when
   tile counts divide evenly). TRMM/TRSM strips start on multiples of the
   widest SIMD block of the diagonal-block kernels, so each column (left) or
   row (right) takes the same kernel path as in a serial solve. Left-side
   TRMM/TRSM copy narrow solution-column panels into private compact workspace
   buffers when space permits, avoiding shared-row cache contention.
6. TRSM uses blocked/recursive triangular solves with packed GEMM trailing
   updates; above `TRSM_REC_MIN` the solve splits recursively (deep-k GEMMs)
   and TRMM recursively splits its triangular multiply. TRSM divides by the
   diagonal (never a reciprocal), preserving subnormal behavior; TRSM/TRMM
   diagonal block kernels vectorize across right-hand-side columns, including
   vectorized transposed-A access in the update path.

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

- The `SB` blocking constant was removed (Zig `Blas3(T).SB`, Julia
  `JuliaBlas3.SB`), as were Julia's module-level `MR`/`KC`/`MC`/`NC`; blocking
  is per element type (`_mr/_kc/_mc/_nc(T)` in Julia). Zig's `Blas3(T)`
  `MR`/`NR`/`KC`/`MC`/`NC` are derived from the build target, so their values
  depend on the CPU.
- Julia packed workspaces (now including `ComplexF32`/`ComplexF64`) hold
  tens of MB of packing buffers; create one and reuse it. Buffers passed to
  the inner `Workspace{T}(a, b, max_threads)` constructor must meet the new
  sizes.

## Current limits

- LAPACK/factorization routines (Cholesky, LU, QR, …) are intentionally outside
  this BLAS-3 kernel layer.
- Zig `f32`/`f64` and complex types use `@Vector` microkernels; generic scalar
  types use the scalar microkernel.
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
  matrices of both families. Other `AbstractMatrix` types use generic
  scalar loops; exotic orientations that cannot be encoded by an `N`/`T`/`C`
  flag (such as a complex `Adjoint` of a column-major matrix in a rank-k
  update) are materialized internally. Supported column-major layouts never
  copy. See [BLAS-3 sugar](api.md).
