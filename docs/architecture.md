# Repository architecture

Jabr is a dependency-free matrix algebra library with **independent native
implementations** of a small BLAS-3 kernel set in Julia and Zig. The two
implementations share conventions (row-major flat buffers, explicit leading
dimensions, `threads`/workspace semantics) and are independent native
implementations.

## High-level component map

```text
                      ┌──────────────────────────────────────────┐
                      │                 Jabr repo                 │
                      └──────────────────────────────────────────┘
                         │                                  │
        ┌────────────────▼──────────────┐    ┌──────────────▼────────────────────┐
        │        Julia package          │    │         Native Zig library         │
        │        src/Jabr.jl            │    │        native/src/jabr.zig         │
        │                               │    │                                    │
        │  Jabr.JuliaBlas3              │    │  jabr.Blas3(T)                     │
        │   ├─ Workspace{T}             │    │   ├─ Workspace                     │
        │   ├─ SIMD kernels (f32/f64)   │    │   ├─ SIMD microkernel (f32/f64)    │
        │   ├─ generic scalar fallback  │    │   ├─ generic scalar microkernel    │
        │   └─ threaded task execution  │    │   └─ persistent worker pool        │
        └───────────────┬───────────────┘    └──────────────┬─────────────────────┘
                        │                                  │
                        ▼                                  ▼
             test/runtests.jl                   native/bench/bench_blas3.zig
             benchmark/bench_blas3.jl           native/build.zig (`test`, `bench`)
                        │                                  │
                        └──────────────┬───────────────────┘
                                       ▼
                         docs/ + scripts/build_docs.jl
                         CI (.github/workflows/ci.yml, docs.yml, docs-preview-cleanup.yml)
```

## Directory and file responsibilities

| Path | Role |
|---|---|
| `Project.toml` | Julia package `Jabr`; standard-library `LinearAlgebra` dependency, `Test` only as test extra |
| `src/Jabr.jl` | Module root; includes `blas3_julia.jl` and `api.jl` |
| `src/blas3_julia.jl` | `Jabr.JuliaBlas3`: low-level full BLAS-3 kernels (GEMM/SYRK/SYR2K/HERK/HER2K/SYMM/HEMM/TRMM/TRSM), real+complex SIMD and generic scalar paths, threading |
| `src/api.jl` | `Jabr` ergonomic matrix API: `gemm!`/`syrk!`/`trsm!` and friends, column-major descriptor mapping, `RowMajorMatrix`/`ColMajorMatrix`, per-task workspace cache, `LinearAlgebra` integration |
| `native/build.zig` | Zig build: `zig build test`, `zig build bench` (native benchmark CLI), `zig build example` (runs the usage example) |
| `native/src/jabr.zig` | Zig library root `jabr`: `MatrixView`/`ConstMatrixView`, comptime-generic `Blas3(Real)` kernels, sugar + low-level BLAS-3 APIs, real/complex SIMD, tests |
| `native/src/blas3_config.zig` | Comptime CPU architecture/cache model and blocking/tile selection |
| `native/src/complex.zig` | Dependency-free complex scalar type implementing `ScalarOps` |
| `native/src/scalar_ops.zig` | Comptime scalar-ops protocol (`ScalarOps(T)`) for generic types |
| `native/src/pool.zig` | Persistent worker pool for threaded Zig macro-kernel jobs |
| `native/bench/bench_blas3.zig` | Native Zig benchmark CLI emitting TSV metrics |
| `native/bench/bench_cases.zig` | Case-driven Zig runner for the library comparison (`benchmark/compare/`) |
| `benchmark/compare/` | Comparison with other permissively licensed libraries: `compare.jl`, the faer runner, a pinned environment and raw results; run manually, never in CI |
| `native/examples/usage.zig` | Zig usage example shown in the docs; run in CI |
| `examples/usage.jl` | Julia usage example shown in the docs; run in CI |
| `benchmark/bench_blas3.jl` | Paired/alternating Julia + OpenBLAS reference + native Zig CLI, merges 1/4/8-thread tables and dispersion stats |
| `test/runtests.jl` | Julia tests: f32/f64, complex, generic types, threaded equivalence, errors; includes `test/coverage_matrix.jl`, `test/api.jl` and `test/blas3_extended.jl` |
| `docs/` | Markdown documentation (ergonomic API, architecture, kernels, benchmarks) |
| `scripts/check_docs.jl` | Dependency-free docs validation (files, fences, links) |
| `scripts/build_docs.jl` | Dependency-free static HTML renderer using Julia stdlib `Markdown` |
| `scripts/highlight.jl` | Build-time syntax highlighting of Julia/Zig/shell/TOML code blocks (no client-side JavaScript) |
| `.github/workflows/ci.yml` | Zig tests (plus a compile-only check of the benchmark CLI) and Julia tests; benchmarks are not run in CI |
| `.github/workflows/docs.yml` | Builds the HTML docs on every push/PR and publishes them to the `gh-pages` branch: `main` at the site root, same-repository PRs under `preview/PR<n>/` (linked from a PR comment) |
| `.github/workflows/docs-preview-cleanup.yml` | Removes a PR's docs preview from `gh-pages` when the PR closes (or all closed PRs' previews when run manually) |

## Julia architecture (`src/`)

`Jabr.JuliaBlas3` exposes one immutable workspace type (its buffers are reused
scratch space) and the full BLAS-3 mutating kernel surface:

- `Workspace(T, max_threads)`:
  - for `T ∈ {Float32,Float64,ComplexF32,ComplexF64}` allocates per-thread
    packed-A panels and a packed-B buffer partitioned into per-worker
    slots: GEMM column strips share one NC-wide panel (plus NR padding per
    worker), and each right-side TRMM/TRSM worker gets an NB_TRSM-wide slot
    (its trailing updates are chunked to that width);
  - for generic scalar `T` allocates only metadata (generic path does not pack).
- Public kernels: `gemm!` (+ `gemm_nn!`/`gemm_nt!`/`gemm_tn!`/`gemm_tt!`),
  `syrk!` (+ `syrk_lower!`/`syrk_upper!`), `syr2k!`, `herk!`, `her2k!`,
  `symm!`, `hemm!`, `trmm!`, `trsm!` (+ `trsm_lower!`/`trsm_upper!`).
- All kernels validate dimensions/leading dimensions, convert `α`/`β` to `T`,
  require `1 ≤ threads ≤ workspace.max_threads` (else `ArgumentError`),
  resolve `nt = min(threads, Threads.nthreads())`, and dispatch (the packed
  path runs serially when the call is tiny: GEMM-family below `2^17`
  multiply-adds, TRMM/TRSM below `2^18`, similar to Zig's `MIN_PANEL`; the
  generic path threads whenever asked):
  1. **SIMD path** (`Float32`/`Float64`/`ComplexF32`/`ComplexF64` with every
     buffer a `Vector` or a unit-stride view of an `Array`): pack panels, run
     the LLVM-vectorized `NTuple` microkernel (split real/imaginary panels for
     complex); output columns are split into disjoint strips executed with
     `Threads.@spawn` tasks (at most one per output panel, or per MR-row block
     when a tall-skinny GEMM splits rows).
  2. **Generic scalar path** (all other element types, and strided views or
     other `AbstractVector`s): direct scalar loops over row-major buffers with
     row-interleaved task parallelism for GEMM/rank-k/SYMM when `C` is a
     `StridedArray` (serial otherwise, e.g. `BitVector`).
     Tested with `BigFloat`, `Float16`, and strided views. Element types must
     be closed under `+`, `-`, `*`, `/` (floating-point, complex, `BigFloat`,
     dual numbers…); `Bool`/integer element types are not supported.
  - Every path applies `α` to the packed left operand before the dot
    product (TRMM/TRSM scale `B`/`X` by `α` up front),
    accumulates with `_fmac` (fused when the CPU has FMA, else unfused; never
    `muladd`, whose per-call-site choice would make rounding depend on the
    thread split; the TRSM diagonal-block substitution uses an unfused
    multiply and subtract everywhere), and TRSM divides by the diagonal (no
    reciprocal). Summation order still differs between paths, so results agree
    up to rounding; in edge cases near overflow, one path may round to a
    finite value where another gives `Inf`.

TRSM calls the internal blocked GEMM driver for its trailing updates, so its
parallel update path reuses the same threaded workspace. Workspaces are
reusable but not safe for concurrent callers.

`src/api.jl` adds the matrix-shaped sugar layer without changing the
low-level kernels. It converts `AbstractMatrix` operands into row-major
buffers plus `N`/`T`/`C` descriptor flags; plain column-major `Matrix` and
unit-stride `SubArray` views use `stride(X, 2)` as the leading dimension and
swap operands/triangles via the column-major mapping, while `Transpose`/real
`Adjoint` and the `RowMajorMatrix`/`ColMajorMatrix` wrappers participate
zero-copy. Unsupported layouts fall back to generic loops or, for exotic
orientations, an internal copy. `RowMajorMatrix`/`ColMajorMatrix` wrap flat
vectors as `AbstractMatrix` values (`rowmajor`, `colmajor`, `unbox` provide
zero-copy conversions), and `LinearAlgebra.mul!`/`lmul!`/`rmul!` plus
triangular `ldiv!`/`rdiv!` methods for the wrapper types route back to
`gemm!`/`trsm!`. When `ws === nothing`, `api.jl` looks up a task-local
`Workspace{T}` keyed by `(:jabr_workspace, T)` in `task_local_storage()`,
growing `max_threads` monotonically to the requested thread count; each task
owns its buffers, so `Threads.@spawn` is safe. Dimensions are checked from
`size` with `DimensionMismatch` naming the operands.

## Zig architecture (`native/`)

`native/src/jabr.zig` is the root Zig module `jabr` and defines
`pub fn Blas3(comptime Real: type) type`:

- `Workspace.init(allocator, io, max_threads)` allocates per-thread packed-A
  panels, a packed-B buffer partitioned into per-worker slots (as in Julia:
  NC-wide GEMM strips, or one NB_TRSM-wide slot per right-side TRMM/TRSM
  worker), and the workspace's worker pool. `io` (a
  concurrency-capable `std.Io`, e.g. `std.process.Init.io`) drives the pool's
  synchronization; `deinit` joins the pool's threads. `Workspace.initDefault(allocator, io)`
  sizes the workspace to `std.Thread.getCpuCount()` capped at
  `jabr.max_workers`.
- Low-level public methods use BLAS-compatible enums: `gemmRaw`, `gemmNn`,
  `gemmNt`, `gemmTn`, `gemmTt`, `syrkRaw`, `syrkLower`, `syrkUpper`, `syr2kRaw`,
  `herkRaw`, `her2kRaw`, `symmRaw`, `hemmRaw`, `trmmRaw`, `trsmRaw`,
  `trsmLower`, `trsmUpper`. The slice-based sugar API adds `gemm`, `syrk`,
  `trsm`, and `trmm` taking `MatrixView(T)`/`ConstMatrixView(T)` views and
  default-valued `GemmOptions`/`SyrkOptions`/`TrsmOptions` structs; view
  validation and dimension checks return `error.DimensionMismatch`.
  Like Julia, a thread count outside `1..max_threads` is rejected
  (`error.InvalidThreadCount`). The accepted count is then capped at
  `pool.max_workers` (16), whereas Julia caps at `Threads.nthreads()`.
- TRSM with `alpha = 0` zero-fills `X` (matching the Julia SIMD and generic
  paths) rather than multiplying through, so stale `NaN`/`Inf` are cleared.
- `jabr.MatrixView(T)`/`ConstMatrixView(T)` wrap row-major slices with
  `data`, `rows`, `cols`, and `ld`; `init` sets `ld = cols`, `initWithLd`
  allows padded views, `sub` returns a zero-copy subview, and `at`/`asConst`
  provide checked access and const conversion. All constructors/subviews
  validate dimensions and buffer lengths (`error.DimensionMismatch`).
- `comptime use_simd = (Real == f32 or Real == f64)` selects real SIMD
  microkernels (`@Vector` register tiles + `@mulAdd`); `Real` of
  `jabr.ComplexF32`/`ComplexF64` selects split real/imaginary vector
  microkernels with the same packed/blocked drivers; all other scalars use
  `ukernelScalar` through `ScalarOps(Real)`.
- `scalar_ops.zig` provides built-in float operations automatically and checks
  custom types at comptime for `zero`, `one`, `add`, `sub`, `mul`, `div`,
  `mulAdd`, `neg`, `isZero`, `isOne`; optional `Base`/`fromReal`/`conj`/
  `realPart` add complex-like semantics for `C`/Hermitian operations. Generic
  types are monomorphized; there is no runtime type dispatch.
- `blas3_config.zig` detects the target architecture/caches at comptime and
  derives microkernel shapes and packed-panel blocks (`MC/KC/NC/KUNROLL`).
- Threaded macro-kernel jobs use `ws.pool.run(job, nt)` from `pool.zig`
  (persistent condition-variable workers spawned lazily up to the largest
  thread count requested, never more than `max_workers - 1`; the calling
  thread is worker 0; `threads=1` stays serial and never spawns workers).
- `native/build.zig` builds the Zig unit tests and the `bench_blas3` CLI; the
  CLI runs the native kernels and emits TSV rows for the Julia benchmark
  orchestrator.

## Shared data and execution conventions

- **Storage:** row-major flat buffers with leading dimensions in elements.
  Matrix `A` is `m×k` with row stride `lda >= k`; padding columns are never
  read or written.
- **Kernels:** GEMM with all `N`/`T`/`C` orientations; SYRK/SYR2K/HERK/HER2K
  with lower/upper and transpose/conjugate variants; SYMM/HEMM left/right;
  TRMM/TRSM with all side/uplo/trans/diag combinations. See
  [BLAS-3 kernels](blas3.md) for exact contracts.
- **Cache blocking:** Goto/BLIS-style `MR`/`NR`/`KC`/`MC`/`NC` chosen per
  scalar type. Zig derives them at comptime from the target's vector width,
  register count and cache sizes (`native/src/blas3_config.zig`); Julia uses
  fixed per-type tables (`_mr`/`_nr`/`_kc`/`_mc`/`_nc` in
  `src/blas3_julia.jl`; e.g. f64 `KC=256, MC=480, NC=4080`). `α` is folded
  into packed A and `β` is applied to `C` once before accumulation.
- **Scheduling and packing:** full-output GEMMs split columns into equal
  strips and cooperatively pack shared A panels in parallel (tall-skinny
  GEMMs split rows instead); triangular rank-k/triangular-MM modes split
  columns by estimated triangular work, in slot-wide sub-strips.
  Left-side TRSM/TRMM use compact private column-panel buffers when workspace
  space permits and solve diagonal blocks with vectorized column kernels;
  complex diagonal solves split/merge re/im vectors with shuffles. Zig's SIMD
  microkernel prefetches the next packed A/B lines.
- **Ownership:** Julia workspaces own plain `Vector` buffers; Zig workspaces
  own allocator-backed slices and require `deinit`. Each implementation
  consumes caller-provided row-major buffers directly.

## Testing, benchmarking, documentation, and CI flow

```text
test/runtests.jl -> Pkg.test() -> Julia sugar + kernels + wrappers + generic types + threads
  (+ test/coverage_matrix.jl, test/api.jl, test/blas3_extended.jl)
native/src/jabr.zig ─► zig build test ─► f32/f64 + f16 + custom Dual + threads
native/bench/bench_blas3.zig ─► zig build bench ─► TSV
benchmark/bench_blas3.jl -> Julia + OpenBLAS + Zig TSV + sugar overhead -> Markdown tables
benchmark/bench_external.jl -> optional Julia/Zig/OpenBLAS/MKL/BLIS CBLAS comparison
docs/*.md ─► check_docs.jl (links/fences) ─► build_docs.jl ─► docs/site/*.html
.github/workflows/ci.yml ─► Zig tests (+ bench compile check) + Julia tests
.github/workflows/docs.yml ─► build docs/site ─► gh-pages: / (main), preview/PR<n>/ (PRs)
```

OpenBLAS is used only as a benchmark reference through Julia's standard
library `LinearAlgebra`; neither library implementation calls host BLAS/LAPACK.
`Project.toml` declares only Julia's standard-library `LinearAlgebra`; no
external runtime packages are used.

## Current scope and limits

- SIMD is implemented for `Float32`/`Float64`; other scalar types use the
  generic scalar path.
- Workspaces are reusable but not safe for concurrent callers. The Julia
  sugar API's default workspace is task-local; Zig callers pass a workspace
  explicitly.
- The sugar API exposes BLAS-3 operations only; LAPACK/factorizations are out
  of scope. See [Ergonomic matrix API](api.md).
