# Repository architecture

Jabr is a self-contained linear algebra library with **independent native
implementations** of BLAS levels 1, 2 and 3 in Julia and Zig. The two
implementations share conventions (row-major flat buffers at the bottom, a
strided flag-level layer above them, and `threads`/workspace semantics), and
both are reachable from Julia. Layout matrices of the `Jabr.Julia` family
call the Julia kernels, and the `Jabr.Zig` family calls the Zig library
through its C ABI. Both families share one storage representation.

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
        │  Julia/Zig layout matrices,   │    │  matrix.zig types + linalg.zig     │
        │  views, packed, linalg.jl,    │    │  sugar (mul, ldiv, mulVec, ...)    │
        │  Jabr.BLAS, BLAS-3 sugar      │    │                                    │
        │   │                    │      │    │  jabr.Blas3(T) / Blas12(T)         │
        │   ▼                    ▼      │    │   ├─ strided flag-level layer      │
        │  JuliaBlas3,       Jabr.Zig ──┼─C ABI─► capi.zig (libjabr, jabr.h)    │
        │  JuliaBlas12                  │    │   ├─ SIMD + generic microkernels   │
        │   ├─ SIMD + generic paths     │    │   └─ persistent worker pool        │
        │   └─ persistent worker pool   │    │                                    │
        └───────────────┬───────────────┘    └──────────────┬─────────────────────┘
                        │                                  │
                        ▼                                  ▼
             test/runtests.jl                   native/bench/bench_blas3.zig
             benchmark/bench_blas3.jl           native/build.zig (`test`, `bench`)
                        │                                  │
                        └──────────────┬───────────────────┘
                                       ▼
                         docs/ + scripts/build_docs.jl
                         CI (.github/workflows/ci.yml, format-*.yml, docs.yml, docs-preview-cleanup.yml)
```

## Directory and file responsibilities

| Path | Role |
|---|---|
| `Project.toml` | Julia package `Jabr`; `Preferences`, `FileWatching` and `CRC32c` runtime dependencies (the optional Zig build), `LinearAlgebra` weak dependency (extension); test dependencies in `test/Project.toml` |
| `src/Jabr.jl` | Module root; includes the files below in dependency order |
| `src/blas3_julia.jl` | `Jabr.JuliaBlas3`: low-level full BLAS-3 kernels (GEMM/SYRK/SYR2K/HERK/HER2K/SYMM/HEMM/TRMM/TRSM) and the strided flag-level cores (`_gemm_core!`, `_rankk_core!`, `_symm_core!`, `_tri_core!`), real+complex SIMD and generic scalar paths, threading |
| `src/blas12_julia.jl` | `Jabr.JuliaBlas12`: BLAS-1/2 kernels on dense, band and packed storage |
| `src/layout.jl` | `AbstractLayoutMatrix`, `RowMajor`/`ColMajor`, indexing, zero-copy `transpose`/`view`/`unbox`, and the flag-level operation interface (`_lgemm!`, `_lrankk!`, `_lsymm!`, `_ltri!`, `_lgemmt!`) that each workspace type implements |
| `src/julia_matrix.jl` | `Jabr.Julia.LayoutMatrix` and the Julia-kernel implementation of the flag-level operations |
| `src/zig_preferences.jl` | `compile_zig`/`zig_types` Preferences.jl settings read at precompile time |
| `src/zig.jl`, `src/zig_blas12.jl` | `Jabr.Zig.LayoutMatrix`, `Float80`/`Float128`, `libjabr` loading/automatic build, `Zig.Workspace`, and `ccall` wrappers for every C ABI routine |
| `src/views.jl` | `ConjView`, `TriangularView`, `SymmetricView`, `HermitianView` and their constructors |
| `src/packed.jl`, `src/packed_ops.jl` | Packed symmetric/Hermitian/triangular types (both families), indexing, products, solves, rank updates |
| `src/api.jl` | BLAS-3 sugar (`gemm!`/`syrk!`/`trsm!`/`gemmt!` and friends), column-major descriptor mapping, `rowmajor`/`colmajor`/`unbox`, per-task workspace cache, exports |
| `src/linalg.jl` | `*`, `\`, `/`, `Jabr.mul!`/`lmul!`/`rmul!`/`ldiv!`/`rdiv!`: operand-structure dispatch onto GEMM/SYMM/TRMM/TRSM/GEMV/... with Julia `LinearAlgebra` semantics |
| `src/blas.jl` | `Jabr.BLAS`: `LinearAlgebra.BLAS`-compatible levels 1–3 with backend selection |
| `src/factorizations.jl` | Dense `CholeskyFactor`, `LDLTFactor`, `LUFactor`, `QRFactor`, `LQFactor`; public constructors/accessors, Julia BLAS-3-backed algorithms for `Jabr.Julia`, C-ABI dispatch for `Jabr.Zig`, solves and determinants |
| `src/factorization_kernels.jl` | Low-level Julia factorization kernels: SIMD axpy/scale/dot products, Householder/panel kernels, recursive Cholesky/LU/QR panels, Bunch–Kaufman panel and explicit factor extraction |
| `src/spectral.jl`, `src/spectral_real.jl`, `src/spectral_tile.jl`, `src/spectral_dc.jl`, `src/spectral_dc_values.jl` | Dense `EigenFactor`/`SVDFactor` and `eigen`/`eigvals`/`svd`/`svdvals`: Householder tridiagonal/Hessenberg/bidiagonal reductions, divide-and-conquer and implicit-QR tridiagonal eigensolvers, real Francis double-shift and complex Schur QR, eigenvector back-substitution, Zig C-ABI dispatch |
| `src/sparse/` | Sparse CSC matrix, orderings, symbolic analysis/pattern cache and Julia sparse Cholesky/LDLᵀ/LU/KLU/QR/LQ factorizations, solves and refactorization plans (using Jabr dense kernels; no host BLAS/LAPACK) |
| `python/jabr/` | Python bindings over the C ABI: NumPy-style arrays/ops and factorization objects (`_lib.py`, `_array.py`, `_capi.py`, `linalg.py`, `blas.py`, `factorizations.py`), structured/packed views (`structured.py`), a Julia `LinearAlgebra`-inspired layer (`linearalgebra.py`), plus seamless Zig building (`_build.py`) |
| `python/tests/`, `python/examples/usage.py` | Python test suite and the runnable Python example shown in the docs |
| `python/pyproject.toml`, `python/setup.py`, `python/_jabr_build.py`, root `pyproject.toml`, `setup.py` | Python packaging for pip/uv/Poetry/PDM/etc.; the build hook bundles `libjabr` for the local platform and auto-builds with Zig when needed |
| `typescript/`, root `package.json` | TypeScript/JavaScript package `jabr`: Julia `LinearAlgebra`-style and NumPy-style APIs (`src/`), ESM/CJS bundles and declarations (`dist/`), bundled WASI module (`jabr.wasm`) for the WebAssembly frontend, build script and `jabr-build` CLI (`scripts/`), tests (`test/`) and example (`examples/usage.mjs`). `abi.ts` shares one interface between the WASI runtime (`WasmRuntime`) and native C ABI/Koffi runtime (`NativeRuntime`); plain JavaScript and the WebAssembly frontend use the same package |
| `r/` | Standard R source package `jabr`: `DESCRIPTION`/`NAMESPACE`, Julia `LinearAlgebra`-style `jabr_*` functional API and factor objects, NumPy-style `jabr_numpy` compatibility API, `src/jabr_r.c` C bridge, `configure` that auto-builds `libjabr` for the host target (with a synced `tools/native/` copy for standalone tarballs), `man/`, `tests/` and `examples/usage.R` |
| `ext/JabrLinearAlgebraExt.jl` | Routes `LinearAlgebra.mul!` & co. and LinearAlgebra's wrappers (in any nesting) to Jabr; LinearAlgebra's wrapper constructors on Zig data give Jabr views; its factorizations and matrix functions throw on Jabr matrices; sparse matrix/factor integration |
| `ext/JabrSparseArraysExt.jl` | Tie-breakers between SparseArrays' `\` and Zig data on the right-hand side |
| `native/build.zig` | Zig build: `zig build lib` (`libjabr` + `jabr.h`, `-Dtypes=` scalar selection; static archives bundle `compiler_rt` for wide-float hosts), `zig build wasi` (standalone import-free `jabr.wasm` for TypeScript/JavaScript/WebAssembly), `test`, `bench` (native benchmark CLI), `example`, `c-example` |
| `native/src/jabr.zig` | Zig library root `jabr`: comptime-generic `Blas3(Real)` kernels, strided layer (`gemmStrided`, `gemmtStrided`, ...), `MatrixView`-based BLAS-3 sugar, low-level APIs, real/complex SIMD |
| `native/src/blas12.zig` | `Blas12(T)`: BLAS-1/2 kernels and structured × dense routines on dense/band/packed `Storage` |
| `native/src/matrix.zig` | Native `Matrix`/`Vector`/view/packed types |
| `native/src/linalg.zig` | Julia `LinearAlgebra`-style sugar (`mul`, `lmul`, `ldiv`, `mulVec`, `rankUpdate`, BLAS-named level-1/2 functions), re-exported through `Blas3(T)` |
| `native/src/factorizations.zig` | Native Zig dense Cholesky, LU, QR, LDLᵀ (blocked/Bunch–Kaufman) on strided descriptors with comptime 0/1-based pivots and generic scalar protocol |
| `native/src/spectral.zig` | Native Zig Hermitian/general eigenvalue and singular value decompositions (`jabr.spectral`), sharing the factorization SIMD helpers |
| `native/src/factor_ops.zig` | Factorization scalar helpers (`absVal`, `sqrt`, real comparisons, projection/conjugation) layered on `ScalarOps(T)` |
| `native/src/sparse.zig` | Comptime-generic sparse CSC symbolic/numeric factorizations with `.zero`/`.one` index bases and `FactorOps(T)` scalar support |
| `native/src/fastsparse/` | Optimized `f64` sparse kernels behind the native C ABI sparse entry points (through the `api.zig` facade): fill-reducing orderings, supernodal Cholesky/LDLᵀ, Gilbert–Peierls/supernodal/KLU LU, supernodal QR and per-pattern analysis caches; not exported by `jabr.zig`, and other scalar types and WASM use `sparse.zig` |
| `native/src/types_spec.zig` | `-Dtypes` parser (tags separated by commas or whitespace, case-insensitive, `all`/`*`, empty = all), read the way the bindings read the `libjabr.types` record |
| `native/src/capi.zig`, `native/include/jabr.h` | C ABI (version 4) for the selected scalar types and its header, including dense and sparse factorization entry points, status codes and `jabr_has_type` |
| `native/src/*_test.zig` | Zig unit tests (layouts, BLAS-1/2, packed, every operand pairing, factorizations and generic scalar protocol) |
| `native/src/blas3_config.zig` | Comptime CPU architecture/cache model and blocking/tile selection |
| `native/src/complex.zig` | Dependency-free complex scalar type implementing `ScalarOps` |
| `native/src/scalar_ops.zig` | Comptime scalar-ops protocol (`ScalarOps(T)`) for generic types |
| `native/src/pool.zig` | Persistent worker pool for threaded Zig macro-kernel jobs |
| `native/bench/bench_blas3.zig` | Native Zig benchmark CLI emitting TSV metrics |
| `native/bench/bench_cases.zig` | Case-driven Zig runner for the library comparison (`benchmark/compare/`) |
| `benchmark/compare/` | Comparison with other permissively licensed libraries: `compare.jl`, the faer runner, a pinned environment and raw results; run manually, never in CI |
| `native/examples/usage.zig` | Zig usage example shown in the docs; run in CI |
| `native/examples/usage.c` | C usage example against `libjabr`; run in CI |
| `go/` | Go bindings (`module github.com/mohdibntarek/Jabr/go`): dynamic libjabr loader with automatic Zig build, generic `Matrix[T]`/`Workspace[T]`, Julia `LinearAlgebra`-style methods/factors and NumPy-style free functions, BLAS levels 1–3, tests and `examples/usage/main.go` |
| `rust/` | Rust crate `jabr`: `build.rs` automatic Zig build, dynamic libjabr loader, `Matrix<T>`/views/`Workspace<T>`, Julia `LinearAlgebra`-style methods/factors and NumPy-style free functions, BLAS, tests and `examples/usage.rs` |
| `cpp/` | Header-only C++17 wrapper (`include/jabr/jabr.hpp`): dynamic libjabr loader with automatic Zig build, Julia `LinearAlgebra`-style and NumPy-style (`jabr::linalg`) APIs, BLAS and factorizations, CMake interface target, tests and `examples/usage.cpp` |
| `csharp/` | .NET 8 P/Invoke wrapper (`Jabr.csproj`, `src/`): dynamic libjabr loader with automatic Zig build, `Matrix`, `Workspace`, factor classes, Julia `LinearAlgebra`-style and `NumPy` static APIs, tests and `examples/Program.cs` |
| `java/` | Java 22+ FFM wrapper (`pom.xml`, `src/main/java/jabr/`): dynamic libjabr loader with automatic Zig build, `Matrix`, `Workspace`, factor classes, Julia `LinearAlgebra`-style and `NumPy` static APIs, tests and `examples/jabr/examples/Usage.java`; also the implementation used by the Kotlin/JVM guide (`docs/kotlin/`) |
| `swift/` | SwiftPM package: `CJabrShim` C target with runtime `dlopen` loader and Swift-friendly f64 wrappers, Swift `Matrix`/`Workspace`/factor structs, Julia `LinearAlgebra`-style and `NumPy` static APIs, tests and `examples/Usage.swift` |
| `fortran/` | Fortran 2008 `iso_c_binding` wrapper (`src/jabr_c.f90`, `src/jabr.f90`, `src/jabr_numpy.f90`): CMake build with automatic Zig library detection/build, `workspace`/factor types and NumPy-style module, tested with GNU Fortran and LFortran, tests and `examples/usage.f90` |
| `fsharp/` | F# wrapper over the .NET binding: native F# `Matrix` with LinearAlgebra operators, `Workspace`/factor wrappers, `LinearAlgebra` and `NumPy` modules, tests and `examples/Program.fs` |
| `mojo/` | Mojo 1.3+ bindings (`src/jabr.mojo`, `src/jabr_numpy.mojo`): C FFI via `std.ffi.external_call`, `Matrix`/`Workspace`/factor structs, NumPy-style module, automatic Zig build/link helper (`run.py`), tests and `examples/usage.mojo` |
| `examples/usage.jl` | Julia usage example shown in the docs; run in CI |
| `benchmark/bench_blas3.jl` | Paired/alternating Julia + OpenBLAS reference + native Zig CLI, merges 1/4/8-thread tables and dispersion stats |
| `benchmark/bench_dense_factorizations.jl` | Isolated-worker Julia/Zig/LAPACK dense factorization benchmark at 1 and multiple threads |
| `benchmark/bench_spectral.jl` | Isolated-worker Julia/Zig/LAPACK eigen/SVD benchmark at 1 and multiple threads |
| `test/runtests.jl` | Julia test runner: reference helpers, then `test/core.jl` (kernels, generic types, threaded equivalence, errors), `test/coverage_matrix.jl`, `test/api.jl`, `test/blas3_extended.jl`, `test/layout.jl`, `test/factorizations.jl`, `test/spectral.jl` (eigen/SVD, in the `factorizations` group) and `test/linalg/*.jl`. `JABR_TEST_GROUP` (`core`, `factorizations`, `blas`, `triangular-real`, `triangular-complex`, `structured-real`, `structured-complex`) runs one part, as the CI jobs do; unset, everything runs |
| `test/linalg/` | Ports of Julia `LinearAlgebra`'s BLAS-level tests (`blas.jl`, `matmul.jl`, `triangular.jl`, `symmetric.jl`) and all structured operand pairings, on both backends |
| `docs/` | Markdown documentation: overview, separate guides for `julia/`, `zig/`, `python/`, `r/`, `typescript/`, `javascript/`, `webassembly/`, `go/`, `rust/`, `cpp/`, `csharp/`, `java/`, `kotlin/`, `swift/`, `fortran/`, `fsharp/` and `mojo/`, shared references (`capi`, architecture, kernel design, benchmarking), and `assets/` (README badge separator and inlined language logos) |
| `scripts/check_docs.jl` | Dependency-free docs validation (files, fences, links) |
| `scripts/build_docs.jl` | Dependency-free static HTML renderer using Julia stdlib `Markdown` |
| `scripts/highlight.jl` | Build-time syntax highlighting for documented code blocks (Julia, Zig, Python, TypeScript/JavaScript, R, Go, Rust, C++, C#, Java, Swift, Fortran, F#, shell and TOML; other fences are HTML-escaped) |
| `.github/workflows/ci.yml` | Parallel jobs, each well under 15 minutes: Zig tests per configuration (x86-64, aarch64, single-threaded, baseline x86-64), filtered Zig dense-factorization tests for dense-only changes, one cross-compile job per target (the wasm one also builds the static `libjabr`), the Zig and C examples with a compile-only check of the benchmark CLI, the Python wrapper tests on x86-64 Linux, aarch64 Linux and macOS aarch64, the R wrapper tests on x86-64 Linux, aarch64 Linux and macOS aarch64, the TypeScript/JavaScript wrapper tests on the same three platforms (including the WebAssembly frontend, packed-tarball installation and automatic native building), Go/Rust/C++/C#/Java/JVM (shared with Kotlin)/F# wrapper tests on Linux x86-64/aarch64 and macOS aarch64, Swift tests on macOS aarch64, Fortran tests with GNU Fortran on Linux x86-64/aarch64 and with LFortran on Linux x86-64, and Mojo tests on Linux x86-64 (each builds `libjabr` with Zig and runs its test suite and example), the Julia tests in seven groups (including a separate `factorizations` group) using Jabr's `compile_zig` preferences against one shared `libjabr` build, the core/dense factorization Julia groups on Linux and macOS aarch64 with `libjabr` built natively via preferences, and a default-preference (`f32`/`f64`) job testing missing compiled input types; benchmarks are not run in CI |
| `.github/workflows/format-*.yml` | Per-language format checks: JuliaFormatter/BlueStyle (`format-julia.yml`), `zig fmt` (`format-zig.yml`), `ruff format` (`format-python.yml`), `styler` (`format-r.yml`), Prettier (`format-typescript.yml`), `gofmt` (`format-go.yml`), `rustfmt` (`format-rust.yml`) and `clang-format` (`format-cpp.yml`) |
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
     buffer a `Vector` or a unit-stride view of an `Array`): small/medium real
     GEMMs use unpacked register tiles that read A and B directly and apply
     `β` while storing (packing is skipped). Larger full real GEMMs with an
     untransposed A and at least four column strips pack B panels (a `2×KC`
     deep K block and an N block of half `NC` rounded up to `4×NR`) while
     reading A directly in L2-resident row blocks (64/144 rows f64/f32,
     24/48 when `m > 1024`); other
     larger GEMMs pack A and B panels, and complex kernels use split
     real/imaginary packed panels. Direct transposed-B GEMM stages
     `max(NR, 16)`-column panels (Julia on AVX-512: 24 for f64, 32 for f32,
     the widest direct tiles) through 8×8/4×4 transpose kernels; its
     threaded row split for narrow outputs stages the whole (narrow) B once. Output columns are split into
     disjoint strips, or rows for tall-skinny GEMMs, executed by a low-latency
     persistent worker pool with a spawned-task fallback when the caller is
     not on the main thread or the pool is busy.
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

Above the kernels, the Julia API has three layers:

1. **Layout matrices** (`layout.jl`, `julia_matrix.jl`, `zig.jl`).
   `AbstractLayoutMatrix{T,L}` stores `mem::Memory{T}`, `offset`, `rows`,
   `cols` and `ld`. Each family defines the flag-level operations `_lgemm!`,
   `_lrankk!`, `_lsymm!`, `_ltri!` and `_lgemmt!` for its workspace type. The
   Julia family calls the `JuliaBlas3` strided cores; the Zig family fills
   `jabr_matrix` descriptors and `ccall`s `libjabr`. Because the layout is a
   type parameter, every mix of row- and column-major operands resolves to
   one call at compile time.
2. **Normalization** (`api.jl`, `linalg.jl`). `_operand` turns any accepted
   operand into a layout matrix plus transpose/conjugate flags without
   copying. Accepted operands are `Matrix`, strided views, `Transpose`/
   `Adjoint`, `ConjView` and layout matrices; the operations then run on the
   result. `_output` does the same for destinations. `_kind` classifies
   operands (`:dense`, `:tri`, `:sym`, `:ptri`, `:psym`) so `mul!` and the
   solves pick GEMM, SYMM/HEMM, TRMM/TRSM or the packed routines. The
   Julia `LinearAlgebra` extension adds `_kind`/`_tri_expr`/`_sym_parts`/`_pk_parts`
   methods for Julia `LinearAlgebra`'s wrappers, which is how nested wrappers map onto
   the same calls.
3. **Front ends**: the BLAS-3 sugar (`gemm!`, ...), `*`/`\`/`/` and
   `Jabr.mul!` & co., and `Jabr.BLAS`. When `ws === nothing`, a task-local
   workspace keyed by backend and element type is used, and its
   `max_threads` grows monotonically to the requested thread count. Each task
   owns its buffers, so `Threads.@spawn` is safe. Zig matrices and vectors
   select the Zig backend and run only the Zig kernels: they combine only
   with Zig arrays (others throw; convert explicitly), and a call the Zig
   kernels cannot take throws instead of falling back to Julia.

Plain column-major `Matrix` and unit-stride `SubArray` views use
`stride(X, 2)` as the leading dimension, so they participate zero-copy as
well. Other `AbstractMatrix` types fall back to generic loops or, for
orientations no flag can express, an internal copy.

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
  (persistent spin-then-park workers spawned lazily up to the largest thread
  count requested, never more than `max_workers - 1`; the calling thread is
  worker 0; `threads=1` stays serial and never spawns workers).
- Above the kernels, `gemmStrided`/`gemmtStrided`/`rankkStrided`/
  `symmStrided`/`triStrided` take `MatRef`/`MatMut` descriptors in either
  layout with per-operand transpose/conjugate flags. `blas12.zig` adds levels
  1 and 2 on dense, band and packed `Storage`. `matrix.zig` defines the native
  types, and `linalg.zig` the sugar that dispatches on operand kinds at
  comptime. `capi.zig` exports it per selected scalar type as `libjabr`
  (`jabr.h`; `-Dtypes=f32,f64` for a bare Zig build, or a tag list / `all`;
  language bindings request `-Dtypes=all` by default).
- `native/build.zig` builds `libjabr` (`zig build lib -Dtypes=...`), the Zig unit tests,
  the examples and the `bench_blas3` CLI; the CLI runs the native kernels and
  emits TSV rows for the Julia benchmark orchestrator.
- Dense factorizations (`factorizations.zig`) use the strided BLAS-3 layer for
  trailing updates and solves. Cholesky, unpivoted LDLᵀ, LU and blocked QR use
  blocked/recursive panels with GEMM/SYRK/HERK/TRMM/TRSM calls; Bunch–Kaufman
  LDLᵀ uses a blocked partial-factorization panel and triangular `gemmt`
  trailing update, and column-pivoted QR uses a blocked DLAQPS-style panel
  with downdated norms and a compact trailing GEMM. The pivoted routines choose
  `IndexBase.zero` or `IndexBase.one` at comptime, and the C ABI exports both
  (`_0b`/`_1b`). `Jabr.Zig` factors use the same C ABI path as other Zig
  kernels, while `Jabr.Julia` factors execute the Julia algorithms in
  `src/factorizations.jl`/`src/factorization_kernels.jl` on the Julia
  workspaces. CI classifies dense-factorization-only changes to run just the
  dense factorization Julia job plus filtered Zig dense factorization tests,
  skipping the BLAS suites.

## Shared data and execution conventions

- **Storage:** row-major flat buffers with leading dimensions in elements.
  Matrix `A` is `m×k` with row stride `lda >= k`; padding columns are never
  read or written.
- **Kernels:** GEMM with all `N`/`T`/`C` orientations; SYRK/SYR2K/HERK/HER2K
  with lower/upper and transpose/conjugate variants; SYMM/HEMM left/right;
  TRMM/TRSM with all side/uplo/trans/diag combinations. See the
  [Julia low-level kernels](julia/low-level.md) and
  [Zig low-level kernels](zig/low-level.md) for exact contracts.
- **Cache blocking:** Goto/BLIS-style `MR`/`NR`/`KC`/`MC`/`NC` chosen per
  scalar type. Zig derives them at comptime from the target's vector width,
  register count and cache sizes (`native/src/blas3_config.zig`); Julia uses
  fixed per-type tables (`_mr`/`_nr`/`_kc`/`_mc`/`_nc` in
  `src/blas3_julia.jl`; e.g. f64 `KC=256, MC=480, NC=4080`). `α` is folded
  into packed A in the packed-A path and applied per A row by the direct
  kernels; `β` is applied to `C` once before accumulation in the packed path
  or directly in the direct-kernel stores. The packed-B/direct-A full-GEMM
  path packs `2×KC`-deep B panels with an N block of half `NC` rounded up to
  `4×NR` (the workspace B buffer is sized for the deeper panel), and 64/144
  row A blocks (24/48 above 1024 rows).
- **Scheduling and packing:** small/medium real GEMMs in both backends use
  unpacked vector tiles with direct `β` stores (up to `2^24` multiply-adds
  for f64 and `2^27` for f32). Larger full-output GEMMs with an untransposed A
  and at least four column strips use packed-B/direct-A packing (each worker
  packs its own B column strip of whole `NR` panels, and splits rows too when
  there are fewer panels than workers); other full-output GEMMs split columns into
  equal strips and cooperatively pack shared A panels in parallel, and
  tall-skinny GEMMs split rows instead. Triangular rank-k/triangular-MM modes
  split columns by estimated triangular work, in slot-wide sub-strips.
  Left-side TRSM/TRMM use compact private column-panel buffers when workspace
  space permits and solve diagonal blocks with vectorized column kernels;
  complex diagonal solves split/merge re/im vectors with shuffles. Zig's SIMD
  microkernel prefetches the next packed A/B lines. Both worker pools spin
  briefly for low-latency dispatch, then park so idle callers do not burn CPU.
- **Ownership:** Julia workspaces own plain `Vector` buffers; Zig workspaces
  own allocator-backed slices and require `deinit`. Each implementation
  consumes caller-provided row-major buffers directly.

## Testing, benchmarking, documentation, and CI flow

```text
test/runtests.jl -> Pkg.test() -> Julia sugar + kernels + wrappers + generic types + threads
  (+ coverage_matrix.jl, api.jl, blas3_extended.jl, layout.jl,
     linalg/{blas,matmul,triangular,symmetric,structured}.jl on both backends)
native/src/*.zig ─► zig build test ─► f16/f32/f64/f80/f128 + complex + custom Dual + threads
native/examples/usage.c ─► zig build c-example ─► C ABI smoke test
go/ ─► go test ./... ─► Go bindings (auto-builds libjabr via Zig)
rust/ ─► cargo test ─► Rust bindings (build.rs auto-builds libjabr)
cpp/ ─► ctest / example ─► header-only C++ bindings (auto-builds libjabr)
csharp/ ─► dotnet run ─► .NET bindings (auto-builds libjabr via Zig)
java/ ─► javac/java ─► Java and Kotlin/JVM bindings (auto-builds libjabr via Zig)
swift/ ─► swift test / JabrUsage ─► Swift bindings (auto-builds libjabr via Zig)
fortran/ ─► CMake/ctest ─► GNU Fortran and LFortran bindings (auto-builds libjabr via Zig)
fsharp/ ─► dotnet run ─► F# bindings over the .NET wrapper (auto-builds libjabr via Zig)
mojo/ ─► mojo/run.py ─► Mojo bindings (auto-builds libjabr via Zig)
native/bench/bench_blas3.zig ─► zig build bench ─► TSV
benchmark/bench_blas3.jl -> Julia + OpenBLAS + Zig TSV + sugar overhead -> Markdown tables
benchmark/bench_external.jl -> optional Julia/Zig/OpenBLAS/MKL/BLIS CBLAS comparison
docs/**/*.md ─► check_docs.jl (links/fences/examples) ─► build_docs.jl ─► docs/site/*.html
typescript/ ─► npm test / npm pack ─► TypeScript, JavaScript and WebAssembly frontend coverage
.github/workflows/ci.yml ─► Zig tests ∥ cross-compiles ∥ examples ∥ libjabr ─► Julia test groups
.github/workflows/docs.yml ─► build docs/site ─► gh-pages: / (main), preview/PR<n>/ (PRs)
```

OpenBLAS is used only as a benchmark reference through Julia's standard
library `LinearAlgebra`; neither library implementation calls host BLAS/LAPACK.
`Project.toml` depends only on `Preferences` and the `FileWatching` and
`CRC32c` standard libraries (all for the optional Zig build); `LinearAlgebra`
is a weak dependency that loads the integration extension.

## Current scope and limits

- SIMD is implemented for `Float32`/`Float64` and their complex types; other
  scalar types use the generic scalar path. Levels 1 and 2 are plain loops
  (memory bound) and run single-threaded.
- Workspaces are reusable but not safe for concurrent callers. The Julia
  sugar API's default workspace is task-local; Zig callers pass a workspace
  explicitly.
- The kernels cover BLAS levels 1–3, with dense and sparse Cholesky, LDLᵀ,
  LU/KLU, QR and LQ factorizations layered on top for both backends (see
  [Julia factorizations](julia/factorizations.md) and
  [Zig factorizations](zig/factorizations.md)). Block-sparse/BLAS-3 extensions
  are out of scope.
