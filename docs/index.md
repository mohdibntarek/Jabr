# Jabr documentation

> **This repository is fully vibe coded.** All implementations were written from scratch using only permissively licensed sources and academic literature; no copyleft or non-permissively licensed software was consulted or copied.

Jabr is a matrix algebra library in Julia and Zig. It contains ergonomic matrix APIs (zero-copy matrix views, column-major Julia mapping, default workspaces) and independent native BLAS-3 implementations in both languages (GEMM, SYRK/SYR2K/HERK/HER2K, SYMM/HEMM, TRMM and TRSM, real and complex), their tests, benchmarks against OpenBLAS and each other at 1 and 4 threads, and static docs/CI. Source code: https://github.com/mohdibntarek/Jabr

## Guides

- [Ergonomic matrix API](api.md) — `gemm!`/`syrk!`/`trsm!` sugar,
  `RowMajorMatrix`/`ColMajorMatrix` zero-copy wrappers, column-major mapping,
  default workspace caching, and Zig `MatrixView` options.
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
using Jabr                 # sugar API (low-level: Jabr.JuliaBlas3)
```

Or run directly against the repository's project:

```sh
cd Jabr
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate(); using Jabr'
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

The examples below lead with the ergonomic matrix API. Ordinary Julia
`AbstractMatrix` values (including transposed/adjoint wrappers and padded
views) map onto the row-major kernels without copies, using a cached per-task
workspace when `ws === nothing`. Zig uses `jabr.MatrixView(T)`/`ConstMatrixView(T)`
and options structs with defaults. The original low-level flat-buffer kernels
remain available (`Jabr.JuliaBlas3`, `B3.gemmRaw`/`syrkRaw`/`trsmRaw`, etc.);
see [Ergonomic matrix API](api.md) and [BLAS-3 kernels](blas3.md).

### Julia

From `examples/usage.jl` (run with `julia --project=. -t4 examples/usage.jl`):

```julia
# Jabr usage example (Julia). From the repository root:
#   julia --project=. -t4 examples/usage.jl
using Jabr
using LinearAlgebra

A = [1.0 2.0 3.0; 4.0 5.0 6.0]       # 2A-3
B = [1.0 0.0; 0.0 1.0; 1.0 1.0]      # 3A-2
C = zeros(2, 2)

# GEMM sugar: C = alpha * A * B + beta * C. Ordinary column-major Julia
# matrices are mapped onto the row-major kernels with no copies. The default
# workspace is cached per task and element type.
gemm!(C, A, B, 1.0, 0.0; threads=4)
@assert C == A * B
println("A * B = ", C)

# Transposed and adjoint wrappers are zero-copy operands too.
gemm!(C, A, transpose(A))            # C = A * A^T
@assert C == A * transpose(A)

# SYRK updates only the requested triangle (the strict upper triangle stays
# untouched, here NaN).
S = fill(NaN, 2, 2)
syrk!(S, A; uplo=:L)
@assert S[1, 1] == 14 && S[2, 1] == 32 && S[2, 2] == 77 && isnan(S[1, 2])

# TRSM solves L * X = alpha * B in place (B is overwritten with X).
L = [2.0 0.0 0.0; 1.0 1.0 0.0; 0.0 3.0 4.0]
X = copy(B)
trsm!(L, X; side=:L, uplo=:L)
@assert L * X ≈ B

# RowMajorMatrix/ColMajorMatrix wrap flat buffers without copying; use
# `unbox` to get a Julia matrix sharing the same storage back.
rowdata = vec(permutedims(A))
rm = rowmajor(rowdata, size(A)...)
@assert pointer(rm) == pointer(rowdata) && Matrix(rm) == A
cm = colmajor(A)
@assert pointer(unbox(cm)) == pointer(A)

# Generic scalar types work through the same sugar API (here exact rationals).
R = Rational{Int}.(A)
R2 = Rational{Int}.(B)
Cq = zeros(Rational{Int}, 2, 2)
gemm!(Cq, R, R2, 1 // 3, 0 // 1)
@assert Cq == (1 // 3) .* (R * R2)
println("A * B / 3 = ", Cq)

# The low-level row-major API remains available under Jabr.JuliaBlas3.
rowmajor_flat(M::Matrix) = vec(permutedims(M))
matrix(v, rows, cols) = permutedims(reshape(v, cols, rows))
a, b = rowmajor_flat(A), rowmajor_flat(B)
c = zeros(2 * 2)
ws = Jabr.JuliaBlas3.Workspace(Float64, 4)
Jabr.JuliaBlas3.gemm_nn!(ws, c, 2, a, 3, b, 2, 2, 2, 3, 1.0, 0.0; threads=4)
@assert matrix(c, 2, 2) == A * B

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
    // `Blas3(T)` instantiates the kernels for a scalar type; `f64blas`,
    // `f32blas`, `c64blas` and `c32blas` are predefined.
    const B3 = jabr.f64blas;

    // A workspace holds packing buffers and a worker pool driven by `io`.
    // `initDefault` sizes it to the CPU count, capped at `jabr.max_workers`.
    var ws = try B3.Workspace.initDefault(init.gpa, init.io);
    defer ws.deinit();
    const threads = @min(@as(usize, 4), ws.max_threads);

    // Matrix views wrap row-major slices and track rows, columns and leading
    // dimension; `init` sets `ld = cols`.
    const a = [_]f64{ 1, 2, 3, 4, 5, 6 }; // 2A-3
    const b = [_]f64{ 1, 0, 0, 1, 1, 1 }; // 3A-2
    var c: [4]f64 = @splat(0); // 2A-2
    const a_view = try jabr.ConstMatrixView(f64).init(&a, 2, 3);
    const b_view = try jabr.ConstMatrixView(f64).init(&b, 3, 2);
    const c_view = try jabr.MatrixView(f64).init(&c, 2, 2);

    // GEMM sugar: C = alpha * op(A) * op(B) + beta * C. Options have defaults,
    // so `.{}` is the plain single-threaded NN case.
    try B3.gemm(&ws, c_view, a_view, b_view, .{ .threads = threads });
    try std.testing.expectEqualSlices(f64, &.{ 4, 5, 10, 11 }, &c);
    std.debug.print("A * B = {any}\n", .{c});

    // GEMM with B transposed: `.trans_b = true` computes A * A^T.
    try B3.gemm(&ws, c_view, a_view, a_view, .{ .trans_b = true });
    try std.testing.expectEqualSlices(f64, &.{ 14, 32, 32, 77 }, &c);

    // SYRK: lower triangle of C = A * A^T (the strict upper triangle is untouched).
    var s = [_]f64{ 0, -1, 0, 0 };
    const s_view = try jabr.MatrixView(f64).init(&s, 2, 2);
    try B3.syrk(&ws, s_view, a_view, .{ .uplo = .lower });
    try std.testing.expectEqualSlices(f64, &.{ 14, -1, 32, 77 }, &s);

    // TRSM: solve L * X = alpha * X in place (X is overwritten with X).
    const l = [_]f64{ 2, 0, 0, 1, 1, 0, 0, 3, 4 }; // 3A-3 lower triangular
    var x = b;
    const l_view = try jabr.ConstMatrixView(f64).init(&l, 3, 3);
    const x_view = try jabr.MatrixView(f64).init(&x, 3, 2);
    try B3.trsm(&ws, l_view.asConst(), x_view, .{ .uplo = .lower });
    try std.testing.expectEqualSlices(f64, &.{ 0.5, 0, -0.5, 1, 0.625, -0.5 }, &x);

    // Subviews are zero-copy and keep the parent's leading dimension.
    const top_left = try c_view.sub(0, 0, 1, 1);
    try std.testing.expectEqual(@as(f64, 14), try top_left.at(0, 0));

    // The low-level row-major kernels remain available for manual layouts.
    try B3.gemmNn(&ws, &c, 2, &a, 3, &b, 2, 2, 2, 3, 1.0, 0.0, 1);
    try std.testing.expectEqualSlices(f64, &.{ 4, 5, 10, 11 }, &c);

    // Invalid arguments are reported as errors, not undefined behavior.
    try std.testing.expectError(error.DimensionMismatch, B3.gemm(&ws, c_view, a_view, a_view, .{ .trans_b = false }));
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

Only Julia's standard-library `LinearAlgebra` is declared in `Project.toml`;
no external runtime packages are required, and Zig uses only `std`.
