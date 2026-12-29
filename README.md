# Jabr

[![Docs](https://img.shields.io/badge/docs-online-blue)](https://mohdibntarek.github.io/Jabr/)

📖 **Documentation:** https://mohdibntarek.github.io/Jabr/

> **This repository is fully vibe coded.** All implementations were written from scratch using only permissively licensed sources and academic literature; no copyleft or non-permissively licensed software was consulted or copied.

**Jabr** is a dependency-free matrix algebra library in Julia and Zig. It provides the package/build/docs/CI infrastructure and independent native
BLAS-3 implementations in Julia and Zig:

- **Julia package:** `Jabr.JuliaBlas3` — pure-Julia packed/blocked kernels with
  a `Float32`/`Float64` SIMD fast path and a generic scalar fallback.
- **Zig library:** `jabr` (`native/src/jabr.zig`) — comptime-generic `Blas3(T)`:
  `f32`/`f64` use `@Vector` microkernels; other types use a generic scalar
  microkernel through `scalar_ops.ScalarOps(T)`.
- **Independent tests:** `Pkg.test()` tests the Julia implementation;
  `zig build test` tests the Zig implementation (including `f16` and a custom
  dual-number type).
- **Benchmarks:** `benchmark/bench_blas3.jl` compares Julia and Zig at **1 and
  4 threads** against **OpenBLAS** (reference through Julia's standard
  library, not a package dependency).
- **Docs and CI:** dependency-free Markdown docs + checker, published to
  [GitHub Pages](https://mohdibntarek.github.io/Jabr/) by a docs workflow
  (with a per-PR docs preview), and a CI workflow for Zig and Julia tests.
  Benchmarks are run manually, not in CI.

**About the name.** *Jabr* comes from *al-jabr* (الجبر, "restoration" or
"reunion of broken parts"), from the title of Muḥammad ibn Mūsā
al-Khwārizmī's 9th-century treatise *al-Kitāb al-Mukhtaṣar fī Ḥisāb al-Jabr
wa-l-Muqābala* (*The Compendious Book on Calculation by Restoration and
Balancing*). *Al-jabr* named his method of moving terms across an equation to
restore it to balance; through the book's Latin translations the word became
**algebra**.

**No runtime dependencies:** `Project.toml` has an empty `[deps]`; Zig uses
only `std`; the benchmark and docs checker use Julia `Base`/`Test`/stdlib only.

## Layout

```text
Project.toml
src/
  Jabr.jl               module entry point
  blas3_julia.jl        pure-Julia BLAS-3 kernels (SIMD + generic scalar)
native/
  build.zig             Zig build (`test`, `bench`)
  src/jabr.zig          pure-Zig comptime-generic BLAS-3 kernels
  src/scalar_ops.zig    scalar-ops protocol for generic Zig types
  src/pool.zig          persistent worker pool for threaded kernels
  bench/bench_blas3.zig native Zig benchmark CLI (TSV output)
benchmark/bench_blas3.jl Julia + Zig + OpenBLAS orchestration and table
docs/
scripts/check_docs.jl   docs validation (files, fences, links)
scripts/build_docs.jl   static HTML docs renderer
test/runtests.jl        Julia tests (includes coverage_matrix.jl)
test/coverage_matrix.jl every kernel × type × threads 1/4 × edge shapes
```

## Build, test, benchmark

Requirements: Julia 1.12+ and Zig 0.17+.

```sh
# Julia tests (run with 4 threads to exercise parallel paths)
JULIA_NUM_THREADS=4 julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'

# Zig tests + native benchmark binary
cd native
zig build test        # ReleaseSafe by default; -Dtest-optimize=Debug (or -Doptimize=) to change
zig build bench -Doptimize=ReleaseFast
cd ..

# Combined Julia + Zig + OpenBLAS benchmark (1 and 4 threads)
JULIA_NUM_THREADS=4 julia --startup-file=no --project=. benchmark/bench_blas3.jl
JULIA_NUM_THREADS=4 julia --startup-file=no --project=. benchmark/bench_blas3.jl --full

# Docs checks and local HTML render
julia --startup-file=no scripts/check_docs.jl
julia --startup-file=no scripts/build_docs.jl   # -> docs/site/index.html
```

## API

Both implementations operate on **row-major flat buffers** with explicit
leading dimensions in elements (`ld >= columns`) and provide:

- `gemm_nn!` — `C = α·A·B + β·C`
- `gemm_nt!` — `C = α·A·Bᵀ + β·C`
- `syrk_lower!` — lower triangle of `C = α·A·Aᵀ + β·C`
- `trsm_lower!` / `trsm_upper!` — left triangular solves `L·X = α·B` /
  `U·X = α·B`

Julia API:

```julia
using Jabr

T = Float64
n = 256
A = rand(T, n * n)          # logical row-major n×n flat buffer
B = rand(T, n * n)
C = zeros(T, n * n)

ws = Jabr.JuliaBlas3.Workspace(T, 4)  # max_threads = 4
Jabr.JuliaBlas3.gemm_nn!(ws, C, n, A, n, B, n, n, n, n, T(1), T(0); threads=4)
Jabr.JuliaBlas3.gemm_nn!(ws, C, n, A, n, B, n, n, n, n, T(1), T(0); threads=1)

# Generic scalar types (e.g. BigFloat) use the same API:
wsb = Jabr.JuliaBlas3.Workspace(BigFloat, 1)
Ab = BigFloat.(A); Bb = BigFloat.(B); Cb = zeros(BigFloat, n * n)
Jabr.JuliaBlas3.gemm_nn!(wsb, Cb, n, Ab, n, Bb, n, n, n, n, BigFloat(1), BigFloat(0))
```

Zig generic scalar usage:

```zig
const jabr = @import("jabr");
const Dual = struct {
    val: f64,
    der: f64,
    pub fn zero() Dual { return .{ .val = 0, .der = 0 }; }
    pub fn one() Dual { return .{ .val = 1, .der = 0 }; }
    pub fn add(a: Dual, b: Dual) Dual { return .{ .val = a.val + b.val, .der = a.der + b.der }; }
    pub fn sub(a: Dual, b: Dual) Dual { return .{ .val = a.val - b.val, .der = a.der - b.der }; }
    pub fn mul(a: Dual, b: Dual) Dual { return .{ .val = a.val * b.val, .der = a.der * b.val + a.val * b.der }; }
    pub fn div(a: Dual, b: Dual) Dual { return .{ .val = a.val / b.val, .der = (a.der * b.val - a.val * b.der) / (b.val * b.val) }; }
    pub fn mulAdd(a: Dual, b: Dual, c: Dual) Dual { return add(mul(a, b), c); }
    pub fn neg(a: Dual) Dual { return .{ .val = -a.val, .der = -a.der }; }
    pub fn isZero(a: Dual) bool { return a.val == 0 and a.der == 0; }
    pub fn isOne(a: Dual) bool { return a.val == 1 and a.der == 0; }
};

const DB = jabr.Blas3(Dual);
var ws = try DB.Workspace.init(allocator, io, 4); // init(allocator, io, max_threads)
try DB.gemmNn(&ws, c, ldc, a, lda, b, ldb, m, n, k, Dual.one(), Dual.zero(), 4);
```

Built-in Zig floats (`f16`, `f32`, `f64`, `f80`, `f128`, `c_longdouble`) use
the same `jabr.Blas3(T)` entry point; `f32`/`f64` select the SIMD microkernel,
all others select the scalar generic microkernel. See
[`docs/blas3.md`](docs/blas3.md) for the protocol and details.

## Benchmark snapshot

On an 8-thread Intel Core i5-1135G7 (Julia 1.12.6, Zig 0.17.0), full-run
snapshot at 2048³ (1 vs 4 threads; see [`docs/benchmarking.md`](docs/benchmarking.md)
for the complete tables). The last two columns are **time ratios** to OpenBLAS:
values above 1 mean slower than OpenBLAS.

| Kernel | Type | Threads | Size | Julia GF/s | Zig GF/s | OpenBLAS GF/s | Julia/OpenBLAS time | Zig/OpenBLAS time |
|---|---|---:|---|---:|---:|---:|---:|---:|
| gemm_nn | Float64 | 1 | 2048³ | 51.3 | 52.1 | 58.1 | 1.13x | 1.12x |
| gemm_nn | Float64 | 4 | 2048³ | 142.3 | 165.1 | 196.7 | 1.38x | 1.19x |
| gemm_nn | Float32 | 1 | 2048³ | 99.0 | 108.1 | 111.3 | 1.12x | 1.03x |
| gemm_nn | Float32 | 4 | 2048³ | 301.7 | 325.8 | 397.8 | 1.32x | 1.22x |

## Documentation

- [`docs/index.md`](docs/index.md) — overview and quick start
- [`docs/architecture.md`](docs/architecture.md) — layout, module structure, threading and scalar protocol
- [`docs/blas3.md`](docs/blas3.md) — kernel contracts, SIMD + generic scalar design, limits
- [`docs/benchmarking.md`](docs/benchmarking.md) — full 1/4-thread Julia/Zig/OpenBLAS results and methodology

The rendered docs are published at **https://mohdibntarek.github.io/Jabr/** (built and deployed by
`.github/workflows/docs.yml` on every push to `main`). Each pull request from
this repository also gets a preview at
`https://mohdibntarek.github.io/Jabr/preview/PR<n>/`, linked from a PR comment
and removed when the PR closes. To render them locally,
run `julia --startup-file=no scripts/build_docs.jl` and open
`docs/site/index.html`.

## License

MIT — see [`LICENSE`](LICENSE). Copyright © 2026 Mohamed Tarek.
