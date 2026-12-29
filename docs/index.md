# Jabr documentation

> **This repository is fully vibe coded.** All implementations were written from scratch using only permissively licensed sources and academic literature; no copyleft or non-permissively licensed software was consulted or copied.

Jabr is a dependency-free matrix algebra library in Julia and Zig. It contains independent native BLAS-3 implementations in both languages (GEMM, SYRK/SYR2K/HERK/HER2K, SYMM/HEMM, TRMM and TRSM, real and complex), their tests, benchmarks against OpenBLAS and each other at 1 and 4 threads, and dependency-free docs/CI. Source code: https://github.com/mohdibntarek/Jabr

## Guides

- [Architecture](architecture.md) — repository layout, Julia/Zig modules,
  workspaces, threading, and the generic scalar protocol.
- [BLAS-3 kernels](blas3.md) — operation contracts, row-major layout, SIMD and
  generic scalar paths, threading, and current limits.
- [Benchmarking](benchmarking.md) — methodology and interactive 1/4-thread
  Julia/Zig/OpenBLAS tables filterable by kernel, type, and language.
- [Library comparison](comparison.md) — Jabr against OpenBLAS, BLIS, BLASFEO,
  Octavian, Tullio, StaticArrays, oneDNN, XNNPACK, faer and libxsmm.

## Installation

Clone the repository once; both the Julia and Zig instructions below use this
same clone:

```sh
git clone https://github.com/mohdibntarek/Jabr.git
```

**Julia 1.12+.** Add the clone to your Julia environment by path:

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
> CLI (version 2.29 or later, the first with SHA-256 support) rather than
> `Pkg.add(url=...)`, whose libgit2 backend does not support SHA-256
> repositories.

**Zig 0.17+.** The Zig implementation is a source module rather than a
packaged dependency. From the directory where you ran `git clone`, build from
`native/`:

```sh
cd Jabr/native
zig build test
zig build example
```

To use the Zig library from another project, add `native/src/jabr.zig` as a
module named `jabr` in your `build.zig` (see `native/build.zig` for an example).

## Usage

Both implementations take **row-major flat buffers** with explicit leading
dimensions (in elements) and a `Workspace` that holds packing buffers (and, in
Zig, the worker pool). See [BLAS-3 kernels](blas3.md) for the full contracts.

### Julia

From `examples/usage.jl` (run with `julia --project=. -t4 examples/usage.jl`):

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

From `native/examples/usage.zig` (run with `zig build example` in `native/`):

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

## Quick start

```sh
JULIA_NUM_THREADS=4 julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'
cd native && zig build test && zig build example && zig build bench -Doptimize=ReleaseFast && cd ..
JULIA_NUM_THREADS=4 julia --startup-file=no --project=. examples/usage.jl
JULIA_NUM_THREADS=4 julia --startup-file=no --project=. benchmark/bench_blas3.jl
julia --startup-file=no scripts/check_docs.jl
```

No runtime packages are required: `Project.toml` has an empty `[deps]` section.
