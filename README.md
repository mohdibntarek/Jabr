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

## Installation

**Julia 1.12+.** Clone the repository and add it to your Julia environment by
path:

```sh
git clone https://github.com/mohdibntarek/Jabr.git
```

```julia
using Pkg
Pkg.develop(path="/path/to/Jabr")
using Jabr.JuliaBlas3
```

Or run directly against the repository's project:

```sh
cd Jabr
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate(); using Jabr.JuliaBlas3'
```

> The repository uses Git's SHA-256 object format, so clone it with the `git`
> CLI rather than `Pkg.add(url=...)`, whose libgit2 backend does not support
> SHA-256 repositories.

**Zig 0.17+.** The Zig implementation is a source module rather than a
packaged dependency. Clone the repository and build from `native/`:

```sh
git clone https://github.com/mohdibntarek/Jabr.git
cd Jabr/native
zig build test
zig build example
```

To use the Zig library from another project, add `native/src/jabr.zig` as a
module named `jabr` in your `build.zig` (see `native/build.zig` for an example).

## Layout

```text
Project.toml
src/
  Jabr.jl               module entry point
  blas3_julia.jl        pure-Julia BLAS-3 kernels (SIMD + generic scalar)
native/
  build.zig             Zig build (`test`, `bench`, `example`)
  src/jabr.zig          pure-Zig comptime-generic BLAS-3 kernels
  src/scalar_ops.zig    scalar-ops protocol for generic Zig types
  src/pool.zig          persistent worker pool for threaded kernels
  bench/bench_blas3.zig native Zig benchmark CLI (TSV output)
  examples/usage.zig    Zig usage example (`zig build example`)
examples/usage.jl       Julia usage example
benchmark/bench_blas3.jl Julia + Zig + OpenBLAS orchestration and table
docs/
scripts/check_docs.jl   docs validation (files, fences, links)
scripts/build_docs.jl   static HTML docs renderer
scripts/highlight.jl    build-time syntax highlighting for the docs
test/runtests.jl        Julia tests (includes coverage_matrix.jl)
test/coverage_matrix.jl every kernel × type × threads 1/4 × edge shapes
```

## Build, test, benchmark

From a clone of the repository, with Julia 1.12+ and Zig 0.17+ installed:

```sh
# Julia tests (run with 4 threads to exercise parallel paths)
JULIA_NUM_THREADS=4 julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'

# Zig tests + native benchmark binary
cd native
zig build test        # ReleaseSafe by default; -Dtest-optimize=Debug (or -Doptimize=) to change
zig build bench -Doptimize=ReleaseFast
zig build example     # run the usage example
cd ..

# Julia usage example
JULIA_NUM_THREADS=4 julia --startup-file=no --project=. examples/usage.jl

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

### Julia

[`examples/usage.jl`](examples/usage.jl) (run with
`julia --project=. -t4 examples/usage.jl`):

```julia
# Jabr usage example (Julia). From the repository root:
#   julia --project=. -t4 examples/usage.jl
using Jabr.JuliaBlas3

# Matrices are row-major flat vectors with a leading dimension `ld`:
# element (i, j) (1-based) of a matrix lives at index (i - 1) * ld + j.
rowmajor(M::Matrix) = vec(permutedims(M))
matrix(v, rows, cols) = permutedims(reshape(v, cols, rows))

A = [1.0 2.0 3.0; 4.0 5.0 6.0]       # 2×3
B = [1.0 0.0; 0.0 1.0; 1.0 1.0]      # 3×2
a, b = rowmajor(A), rowmajor(B)
c = zeros(2 * 2)

# A workspace holds the packing buffers. Size it for the most threads any
# call will use; calls may use fewer.
ws = Workspace(Float64, 4)

# GEMM: C = alpha * A * B + beta * C.
gemm_nn!(ws, c, 2, a, 3, b, 2, 2, 2, 3, 1.0, 0.0; threads=4)
@assert matrix(c, 2, 2) == A * B
println("A * B = ", matrix(c, 2, 2))

# GEMM with B transposed: C = A * Aᵀ.
gemm_nt!(ws, c, 2, a, 3, a, 3, 2, 2, 3)
@assert matrix(c, 2, 2) == A * A'

# SYRK: lower triangle of C = A * Aᵀ (the strict upper triangle is untouched).
s = fill(NaN, 2 * 2)
syrk_lower!(ws, s, 2, a, 3, 2, 3)
@assert s[1] == 14 && s[3] == 32 && s[4] == 77 && isnan(s[2])

# TRSM: solve L * X = alpha * B in place (B is overwritten with X).
L = [2.0 0.0 0.0; 1.0 1.0 0.0; 0.0 3.0 4.0]
x = copy(b)
trsm_lower!(ws, rowmajor(L), 3, x, 2, 3, 2)
@assert L * matrix(x, 3, 2) ≈ B

# Any scalar type works through the generic path, here exact rationals.
wsq = Workspace(Rational{Int})
cq = zeros(Rational{Int}, 2 * 2)
gemm_nn!(wsq, cq, 2, Rational{Int}.(a), 3, Rational{Int}.(b), 2, 2, 2, 3, 1 // 3, 0 // 1)
@assert matrix(cq, 2, 2) == Rational{Int}.(A * B) .// 3
println("A * B / 3 = ", matrix(cq, 2, 2))

println("All Julia examples passed.")
```

### Zig

[`native/examples/usage.zig`](native/examples/usage.zig) (run with
`zig build example` in `native/`):

```zig
//! Jabr usage example (Zig). From `native/`:
//!   zig build example

const std = @import("std");
const jabr = @import("jabr");

pub fn main(init: std.process.Init) !void {
    // `Blas3(T)` instantiates the kernels for a scalar type; `f64blas` and
    // `f32blas` are predefined.
    const B3 = jabr.f64blas;

    // A workspace holds the packing buffers and a worker pool driven by `io`.
    // Size it for the most threads any call will use; calls may use fewer.
    var ws = try B3.Workspace.init(init.gpa, init.io, 4);
    defer ws.deinit();

    // Matrices are row-major with a leading dimension `ld`: element (i, j)
    // (0-based) lives at index i * ld + j.
    const a = [_]f64{ 1, 2, 3, 4, 5, 6 }; // 2×3
    const b = [_]f64{ 1, 0, 0, 1, 1, 1 }; // 3×2
    var c: [4]f64 = @splat(0); // 2×2

    // GEMM: C = alpha * A * B + beta * C, on up to 4 threads.
    try B3.gemmNn(&ws, &c, 2, &a, 3, &b, 2, 2, 2, 3, 1.0, 0.0, 4);
    try std.testing.expectEqualSlices(f64, &.{ 4, 5, 10, 11 }, &c);
    std.debug.print("A * B = {any}\n", .{c});

    // GEMM with B transposed: C = A * Aᵀ.
    try B3.gemmNt(&ws, &c, 2, &a, 3, &a, 3, 2, 2, 3, 1.0, 0.0, 1);
    try std.testing.expectEqualSlices(f64, &.{ 14, 32, 32, 77 }, &c);

    // SYRK: lower triangle of C = A * Aᵀ (the strict upper triangle is untouched).
    var s = [_]f64{ 0, -1, 0, 0 };
    try B3.syrkLower(&ws, &s, 2, &a, 3, 2, 3, 1.0, 0.0, 1);
    try std.testing.expectEqualSlices(f64, &.{ 14, -1, 32, 77 }, &s);

    // TRSM: solve L * X = alpha * B in place (B is overwritten with X).
    const l = [_]f64{ 2, 0, 0, 1, 1, 0, 0, 3, 4 }; // 3×3 lower triangular
    var x = b;
    try B3.trsmLower(&ws, &l, 3, &x, 2, 3, 2, 1.0, 1);
    try std.testing.expectEqualSlices(f64, &.{ 0.5, 0, -0.5, 1, 0.625, -0.5 }, &x);

    // Invalid arguments are reported as errors, not undefined behavior.
    try std.testing.expectError(error.DimensionMismatch, B3.gemmNn(&ws, &c, 1, &a, 3, &b, 2, 2, 2, 3, 1.0, 0.0, 1));

    std.debug.print("All Zig examples passed.\n", .{});
}
```

Both examples run in CI, and `scripts/check_docs.jl` checks that the copies
shown here match the files.

### Custom scalar types (Zig)

Any type with the scalar-ops protocol works, for example a dual number:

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
