# Kernel design

This page describes the algorithms shared by the Julia and Zig BLAS-3
implementations: Goto/BLIS-style blocking, real and complex SIMD paths,
generic scalar paths, and threading. For the public low-level API of each
implementation, see [Julia low-level kernels](julia/low-level.md) and
[Zig low-level kernels](zig/low-level.md).

## Algorithm structure

### Real SIMD path (`Float32`/`Float64`)

Both implementations use Goto/BLIS-style five-loop blocking for general
matrices:

1. Cache blocks are derived at comptime in Zig from the target architecture and
   cache hierarchy (`native/src/blas3_config.zig`; `KC/MC/NC` tuned per type,
   with AVX2/AVX-512 register tiles) and mirrored in Julia's typed blocking
   helpers (`KC = 256`; e.g. f64 `MC = 480, NC = 4080`, f32
   `MC = 960, NC = 4080`, complex `MC = 240/639`). Both use a 64-wide TRSM
   block (`NB_TRSM = 64`) for triangular updates.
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
   accumulation in the packed-A path. Small/medium real GEMMs skip packing
   altogether with unpacked register tiles (`4×12` f64, `6×16` f32 on AVX2)
   that apply `α` per A row and `β` directly in the store, using beta=0
   stores that do not read C. Julia generates the direct row-block kernels with
   k unrolled by four and hoisted `β` stores; Zig hoists the `β` branches in its
   direct row kernel. Transposed-B direct GEMM stages `max(NR, 16)`-column B panels (in Julia on
   AVX-512, 24 for f64 and 32 for f32: the widest direct tiles) with
   vectorized 8×8/4×4 transpose blocks so the staged panel stays hot while all
   rows consume it.
   Larger full real GEMMs with an untransposed A and at least four output
   column strips use a packed-B/direct-A path instead: B is packed into
   `2×KC`-deep, `NR`-wide micro-panels while A is read directly from
   row-major storage in L2-resident row blocks (64 rows for f64, 144 for
   f32), with the same direct register kernels. The N block is about half of
   `NC` rounded up to `4×NR`, with the workspace B buffer sized for
   the deeper panel. Very tall outputs (>1024 rows) use 24/48-row blocks to
   bound the A-block cache footprint.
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
   counts. Full-output GEMM splits columns into equal strips; the
   packed-A/packed-B path cooperatively packs shared A panels across workers,
   while the packed-B/direct-A path has each worker pack its own B column
   strip of whole `NR` panels; when there are fewer panels than workers
   (tall-skinny C) the workers also split rows. Triangular modes split contiguous column ranges by estimated
   triangular work (using mirrored tile pairs when tile counts divide evenly).
   TRMM/TRSM strips start on kernel-chunk boundaries so each column (left) or
   row (right) takes the same kernel path as in a serial solve (for complex
   left solves, 8-column boundaries; real strips need no alignment because
   vector chunks and scalar tails use identical per-element arithmetic).
   Left-side TRMM/TRSM copy narrow solution-column panels into private compact
   workspace buffers when space permits, avoiding shared-row cache contention.
   Julia dispatches short parallel regions through a persistent pool of pinned
   tasks (spin briefly, then park on per-worker conditions), with a spawned
   task fallback for non-main callers or concurrent calls; Zig uses its
   spin-then-park OS worker pool and the caller as worker 0.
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
  For `Float32`/`Float64` the B buffer must now hold
  `_b_need(T, max_threads)` elements, which can exceed the earlier
  `_kcp(T) * max(_nc(T) + 2mt*_nr(T), mt*_tri_segcols(T))` because the
  packed-B/direct-A path packs a deeper K panel. Size custom buffers with
  `_b_need` rather than copying the formula.

## Dense factorizations

The dense factorization algorithms are layered on the same BLAS-3 kernels
described above; they never call a host BLAS/LAPACK library. The Julia family
uses the Julia workspace and kernels, and the Zig family uses the Zig workspace
and kernels through the C ABI. Cholesky, LU, QR and unpivoted LDLᵀ are blocked
or recursive: diagonal/panel work uses pointer-level SIMD/scalar kernels and
trailing updates call TRMM/TRSM, SYRK/HERK or GEMM. Bunch–Kaufman LDLᵀ uses a
blocked partial-factorization panel with 1×1/2×2 pivots and a triangular
`gemmt`/`gemmtStrided` trailing update, followed by extraction of the explicit
`L`, compact block-diagonal `D` (`Ddiag`/`Dsub`, with the `D` accessor
materializing a dense layout matrix) and permutation. Column-pivoted QR uses a
blocked panel that maintains compact reflector coefficients `F`, downdated
column norms with exact recomputation for difficult columns, batched row and
column updates, and a compact trailing GEMM update. Factor panels use architecture-specific SIMD lane widths for real
and complex axpy/scale/dot kernels (AVX-512/AVX2/NEON), with generic scalar
fallbacks.

Pivot/permutation arrays (`piv`, `perm`) are produced in either 0-based or
1-based form selected at comptime in Zig (`IndexBase.zero`/`.one`), with no
runtime branch; the C ABI exposes both as `_0b`/`_1b` suffixes and Julia
passes 1-based arrays to the Zig implementation. Dense factorization outputs
are separate column-major dense buffers (no sparse structures are reused);
permutations, block-diagonal `D`, reflectors/`tau` and `block2` are stored
explicitly and applied by the solve/reconstruction paths.

Factorization scalars extend the BLAS scalar protocol in `native/src/factor_ops.zig`:
built-in floats and `jabr.Complex(Float)` provide the operations directly,
while a custom scalar additionally provides `absVal` (returning its real
scalar type), `sqrt`/`sqrtVal` on the real scalar type and an ordering
predicate `lt` on the real scalar type. Real projections, conjugation and
comparisons are dispatched this way without converting custom scalars to a
host float type.
