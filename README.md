# Jabr

[![Docs](https://img.shields.io/badge/docs-online-blue)](https://mohdibntarek.github.io/Jabr/)

📖 **Documentation:** https://mohdibntarek.github.io/Jabr/

> **This repository is fully vibe coded.** All implementations were written from scratch using only permissively licensed sources and academic literature; no copyleft or non-permissively licensed software was consulted or copied.

**Jabr** is a matrix algebra library in Julia and Zig. It provides the package/build/docs/CI infrastructure, ergonomic matrix APIs, and independent native
BLAS-3 implementations in Julia and Zig:

- **Ergonomic API:** `using Jabr` exports `gemm!`, `syrk!`, `trsm!`, `herk!`,
  `symm!`, `hemm!`, `trmm!`, and friends on `AbstractMatrix`, with zero-copy
  `RowMajorMatrix`/`ColMajorMatrix` wrappers, a per-task default workspace, and
  `LinearAlgebra` integration for the wrapper types. In Zig, `jabr.MatrixView`
  and `jabr.ConstMatrixView` feed slice-based `B3.gemm`/`syrk`/`trsm`/`trmm`
  entry points with default options structs. See the
  [Ergonomic matrix API](docs/api.md).
- **Julia kernels:** `Jabr.JuliaBlas3` — pure-Julia packed/blocked kernels with
  `Float32`/`Float64` SIMD fast paths, packed SIMD `ComplexF32`/`ComplexF64`
  kernels, and a generic scalar fallback.
- **Zig library:** `jabr` (`native/src/jabr.zig`) — comptime-generic `Blas3(T)`:
  `f32`/`f64` use `@Vector` microkernels, `ComplexF32`/`ComplexF64` use split
  real/imaginary vector microkernels, and other types use a generic scalar
  microkernel through `scalar_ops.ScalarOps(T)`.
- **Independent tests:** `Pkg.test()` tests the Julia implementation;
  `zig build test` tests the Zig implementation (including `f16` and a custom
  dual-number type).
- **Benchmarks:** `benchmark/bench_blas3.jl` compares Julia and Zig at **1, 4,
  and 8 threads** against **OpenBLAS** (reference through Julia's standard
  library, not a package dependency) using isolated pinned worker processes
  and paired, alternating-order rounds with min/median/variance reporting;
  `benchmark/bench_external.jl` optionally adds **MKL** and **BLIS** via CBLAS
  using the same methodology and no extra package dependencies.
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

**No external dependencies:** `Project.toml` declares only Julia's
standard-library `LinearAlgebra`; Zig uses only `std`; the benchmark and docs
checker use Julia `Base`/`Test`/stdlib only.

## Installation

Requires Julia 1.12+ and/or Zig 0.17+, plus git 2.29+ to clone (the repository
uses Git's SHA-256 object format). See [Installation](docs/index.md#installation)
in the docs for step-by-step instructions.

## Layout

```text
Project.toml
src/
  Jabr.jl               module entry point
  blas3_julia.jl        pure-Julia low-level BLAS-3 kernels (SIMD + generic scalar)
  api.jl                ergonomic matrix API, zero-copy wrappers, default workspace
native/
  build.zig             Zig build (`test`, `bench`, `example`)
  src/jabr.zig          pure-Zig comptime-generic BLAS-3 kernels
  src/blas3_config.zig  comptime CPU geometry/blocking model
  src/complex.zig       dependency-free complex scalar for generic BLAS-3
  src/scalar_ops.zig    scalar-ops protocol for generic Zig types
  src/pool.zig          persistent worker pool for threaded kernels
  bench/bench_blas3.zig native Zig benchmark CLI (TSV output)
  examples/usage.zig    Zig usage example (`zig build example`)
examples/usage.jl       Julia usage example
benchmark/bench_blas3.jl isolated paired/alternating Julia + Zig + OpenBLAS benchmark harness
benchmark/bench_external.jl optional MKL/BLIS CBLAS external comparison
docs/
  api.md                ergonomic API, column-major mapping, workspaces, wrappers
scripts/check_docs.jl   docs validation (files, fences, links)
scripts/build_docs.jl   static HTML docs renderer
scripts/highlight.jl    build-time syntax highlighting for the docs
test/runtests.jl        Julia tests (includes coverage_matrix.jl, api.jl, blas3_extended.jl)
test/coverage_matrix.jl every kernel x type x threads 1/4 x edge shapes
test/api.jl             sugar API, MatrixView/RowMajorMatrix wrappers, LinearAlgebra integration
test/blas3_extended.jl  full BLAS-3 variant coverage (complex/conjugated, etc.)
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

# Combined Julia + Zig + OpenBLAS benchmark (default 1, 4, and 8 threads)
julia --startup-file=no --project=. benchmark/bench_blas3.jl --pin
julia --startup-file=no --project=. benchmark/bench_blas3.jl --full --pin
# Optional MKL/BLIS comparison (set JABR_MKL_LIB / JABR_BLIS_LIB)
julia --startup-file=no --project=. benchmark/bench_external.jl --pin --threads=4,8

# Docs checks and local HTML render
julia --startup-file=no scripts/check_docs.jl
julia --startup-file=no scripts/build_docs.jl   # -> docs/site/index.html
```

## API

### Ergonomic matrix API

`using Jabr` gives you functions on ordinary Julia matrices: `gemm!`, `syrk!`,
`syr2k!`, `herk!`, `her2k!`, `symm!`, `hemm!`, `trmm!`, `trsm!`, and
non-mutating wrappers. Column-major matrices are mapped to the row-major
kernels with zero copies; see [Ergonomic matrix API](docs/api.md) for the
layout mapping, supported views/wrappers, validation errors, default workspace
growth policy, and Zig `MatrixView` options. The Zig sugar API is
`B3.gemm(&ws, c, a, b, .{})`, `B3.syrk(&ws, c, a, .{})`, and
`B3.trsm(&ws, t, x, .{})` on `jabr.MatrixView(T)` slices.

### Low-level BLAS-3 API

Both implementations also expose the original **row-major flat buffers** API
with explicit leading dimensions in elements (`ld >= columns`) covering the
full BLAS-3 surface (LAPACK/factorizations are intentionally out of scope):

- GEMM: `gemm!` / `gemmNn`-style entry points with `N`/`T`/`C` orientations
  (real and complex), plus `gemm_nn!`, `gemm_nt!`, `gemm_tn!`, `gemm_tt!`
- Symmetric/Hermitian rank-k: `syrk!`, `syr2k!`, `herk!`, `her2k!` with
  lower/upper and non-transposed/transposed/conjugated variants
- Symmetric/Hermitian matrix multiply: `symm!`, `hemm!` (left/right, lower/upper)
- Triangular multiply/solve: `trmm!`, `trsm!` (all side/uplo/trans/diag
  combinations), plus `trsm_lower!` / `trsm_upper!` compatibility wrappers
- Generic scalar semantics: Julia uses `conj` and `real` for `C`/Hermitian
  operations; Zig extends `ScalarOps(T)` with optional `conj`/`realPart`/`Base`/
  `fromReal`, provided by the bundled `jabr.Complex(Float)` type.

### Julia

[`examples/usage.jl`](examples/usage.jl) (run with
`julia --project=. -t4 examples/usage.jl`):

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

[`native/examples/usage.zig`](native/examples/usage.zig) (run with
`zig build example` in `native/`):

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

## Benchmarks

The interactive benchmark tables (filter by kernel, thread count, number type,
and language, including Julia, Zig, and OpenBLAS) live in
[`docs/benchmarking.md`](docs/benchmarking.md). Reproduce them with
[`benchmark/bench_blas3.jl`](benchmark/bench_blas3.jl) (the quick run or
`--full`), which drives the pure-Julia kernels, the native Zig benchmark
binary, and OpenBLAS in isolated pinned worker processes over paired,
alternating-order rounds and reports minimum times plus min/median/CV%
dispersion.

## Documentation

- [`docs/index.md`](docs/index.md) — overview and quick start
- [`docs/api.md`](docs/api.md) — ergonomic matrix API, zero-copy wrappers, column-major mapping, workspaces, Zig `MatrixView`
- [`docs/architecture.md`](docs/architecture.md) — layout, module structure, threading and scalar protocol
- [`docs/blas3.md`](docs/blas3.md) — kernel contracts, SIMD + generic scalar design, limits
- [`docs/benchmarking.md`](docs/benchmarking.md) — full 1/4/8-thread Julia/Zig/OpenBLAS results and methodology

The rendered docs are published at **https://mohdibntarek.github.io/Jabr/** (built and deployed by
`.github/workflows/docs.yml` on every push to `main`). Each pull request from
this repository also gets a preview at
`https://mohdibntarek.github.io/Jabr/preview/PR<n>/`, linked from a PR comment
and removed when the PR closes. To render them locally,
run `julia --startup-file=no scripts/build_docs.jl` and open
`docs/site/index.html`.

## License

MIT — see [`LICENSE`](LICENSE). Copyright © 2026 Mohamed Tarek.
