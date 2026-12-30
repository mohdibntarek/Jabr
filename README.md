# Jabr

[![CI](https://github.com/mohdibntarek/Jabr/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mohdibntarek/Jabr/actions/workflows/ci.yml)
[![Format Check](https://github.com/mohdibntarek/Jabr/actions/workflows/format-check.yml/badge.svg?branch=main)](https://github.com/mohdibntarek/Jabr/actions/workflows/format-check.yml)
[![JET Report](https://github.com/mohdibntarek/Jabr/actions/workflows/JET.yml/badge.svg?branch=main)](https://github.com/mohdibntarek/Jabr/actions/workflows/JET.yml)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://mohdibntarek.github.io/Jabr/)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)
[![Code Style: Blue](https://img.shields.io/badge/code%20style-Blue-4473c9.svg)](https://github.com/invenia/BlueStyle)
[![JET](https://img.shields.io/badge/%F0%9F%9B%A9%EF%B8%8F_tested_with-JET.jl-233f9a)](https://github.com/aviatesk/JET.jl)

**Jabr** is a self-contained matrix algebra library for Julia and Zig. It
implements BLAS levels 1–3 and dense matrix factorizations from scratch in both
languages, so it never calls a host BLAS or LAPACK library.

- **Julia:** matrix types with row- or column-major storage, `*`, `\`, `/`,
  dense factorizations, `Jabr.BLAS`, and optional `LinearAlgebra` integration.
- **Zig:** native matrices, vectors, views, packed matrices, BLAS-named
  functions, and low-level flat-buffer kernels.
- **C and other languages:** `libjabr` and `jabr.h` expose the Zig
  implementation through a C ABI.

📖 **Documentation:** https://mohdibntarek.github.io/Jabr/

## Quick start: Julia

Requires **Julia 1.12+** and **git 2.29+**.

```sh
git clone https://github.com/mohdibntarek/Jabr.git
cd Jabr
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
```

```julia
using Jabr

A = ColMajorMatrix([1.0 2.0 3.0; 4.0 5.0 6.0])   # 2×3
B = RowMajorMatrix([1.0 0.0; 0.0 1.0; 1.0 1.0])   # 3×2
C = A * B
println(Matrix(C))                                # [4.0 5.0; 10.0 11.0]
```

From another Julia project, install the clone by path instead:

```julia
using Pkg
Pkg.develop(path="/path/to/Jabr")
using Jabr
```

The pure-Julia kernels work out of the box. To enable the `Jabr.Zig` matrix
family with **Zig 0.17+**, write your active project's
`LocalPreferences.toml` **before loading `Jabr`** (see
[`examples/LocalPreferences.toml`](examples/LocalPreferences.toml) for a
commented, copyable example):

```toml
[Jabr]
compile_zig = true
zig_types = ["f32", "f64"]
```

Preferences are compile-time settings read when `Jabr` is precompiled, so edit
the file before `using Jabr` / `Pkg.precompile()`; changes made after `Jabr` is
loaded require restarting Julia. With `compile_zig = true`, loading or
precompiling `Jabr` runs `zig build lib -Dtypes=<zig_types>` in `native/` when
the library is missing, stale, or built for different types. `zig_types`
accepts `f16`, `f32`, `f64`, `f80`, `f128`, `c16`, `c32`, `c64`, `c80`, `c128`,
or `"all"` (default `["f32", "f64"]`). `Jabr.Zig.isavailable()` reports whether
`libjabr` can be loaded, `Jabr.Zig.isavailable(T)` whether it was built for
element type `T`, and `Jabr.Zig.compiled_types()` lists the compiled tags.
`ENV["JABR_LIB"]` can still point at an explicit library path. If the library
or a requested element type was not compiled, Zig operations throw an error
explaining how to enable it.

> The repository uses Git's SHA-256 object format, so clone it with the `git`
> CLI rather than `Pkg.add(url=...)`.

See the [Julia quick start](docs/julia/index.md) for the next steps.

## Quick start: Zig

Requires **Zig 0.17+** and **git 2.29+**.

```sh
git clone https://github.com/mohdibntarek/Jabr.git
cd Jabr/native
zig build lib          # builds libjabr (f32 + f64) + zig-out/include/jabr.h
zig build lib -Dtypes=all   # all scalar types (or a comma-separated tag list)
zig build test         # runs the Zig unit tests
zig build example      # runs native/examples/usage.zig
```

See the [Zig quick start](docs/zig/index.md) for a first program and how to
import Jabr into another Zig project.

## Documentation

- **[Documentation home](docs/index.md)** — choose a language guide and browse
  the reference pages.
- **Julia guide:** [quick start](docs/julia/index.md),
  [matrices and views](docs/julia/matrices.md),
  [operations](docs/julia/operations.md),
  [dense factorizations](docs/julia/factorizations.md),
  [explicit BLAS calls](docs/julia/sugar.md),
  [`Jabr.BLAS`](docs/julia/blas.md),
  [low-level kernels](docs/julia/low-level.md), and the
  [full example](docs/julia/examples.md).
- **Zig guide:** [quick start](docs/zig/index.md),
  [matrices, vectors and views](docs/zig/matrices.md),
  [operations](docs/zig/operations.md),
  [dense factorizations](docs/zig/factorizations.md),
  [explicit BLAS calls](docs/zig/sugar.md),
  [low-level kernels](docs/zig/low-level.md), and the
  [full example](docs/zig/examples.md).
- **Reference:** [C ABI](docs/capi.md),
  [repository architecture](docs/architecture.md),
  [kernel design](docs/kernel-design.md), and
  [benchmarks](docs/benchmarking.md).

The rendered docs are published at **https://mohdibntarek.github.io/Jabr/**
and every pull request gets a preview under `/preview/PR<n>/`. To render them
locally, run `julia --startup-file=no scripts/build_docs.jl` and open
`docs/site/index.html`.

## Testing and benchmarks

```sh
# Julia tests (use 4 threads to exercise the parallel kernels; Zig tests are
# skipped when libjabr is not built)
JULIA_NUM_THREADS=4 julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'

# Compare Julia, Zig and OpenBLAS at 1, 4 and 8 threads
julia --startup-file=no --project=. benchmark/bench_blas3.jl --pin
julia --startup-file=no --project=. benchmark/bench_blas3.jl --full --pin
julia --startup-file=no --project=. benchmark/bench_dense_factorizations.jl --threads=1,4
```

See [Benchmarking](docs/benchmarking.md) for methodology and results.

## Full runnable examples

<details>
<summary><b>Julia example</b> (<code>examples/usage.jl</code>)</summary>

Run from the repository root with `julia --project=. -t4 examples/usage.jl`.

```julia
# Jabr usage example (Julia). From the repository root:
#   julia --project=. -t4 examples/usage.jl
# The Zig-backed sections run when libjabr is enabled via `compile_zig = true`
# in Jabr's preferences and compiled for the element types used there. No
# LinearAlgebra needed: Jabr defines its own `mul!`, `ldiv!`, ... and the
# `Jabr.BLAS` module.
using Jabr

# ---------------------------------------------------------------------------
# Matrix types. Julia.* run the pure-Julia kernels, Zig.* the Zig kernels;
# both store their elements in a Julia `Memory`, so converting between the
# families (and to/from the matching layout of `Matrix`) is zero-copy.
# ---------------------------------------------------------------------------
A = ColMajorMatrix([1.0 2.0 3.0; 4.0 5.0 6.0])        # Jabr.Julia.ColMajorMatrix, 2×3
B = RowMajorMatrix([1.0 0.0; 0.0 1.0; 1.0 1.0])       # Jabr.Julia.RowMajorMatrix, 3×2

C = A * B                     # GEMM on the Julia kernels; mixed layouts are fine
@assert C == [4.0 5.0; 10.0 11.0]
println("A * B = ", Matrix(C))

# mul!(C, A, B, α, β): C = α A B + β C in place, with the usual LinearAlgebra
# semantics (strong zero for β = 0, aliasing checks, DimensionMismatch).
Jabr.mul!(C, A, B, 2.0, 1.0)
@assert C == 3 .* [4.0 5.0; 10.0 11.0]

# transpose/adjoint/conjview are zero-copy operands.
G = A * transpose(A)
@assert G == [14.0 32.0; 32.0 77.0]

# Generic element types run on the Julia kernels (here exact rationals).
Q = ColMajorMatrix(Rational{Int}[1 2; 3 4])
@assert Q * Q == Rational{Int}[7 10; 15 22]

# ---------------------------------------------------------------------------
# Structured operands: views over dense matrices, and packed storage.
# ---------------------------------------------------------------------------
L = ColMajorMatrix([2.0 0.0 0.0; 1.0 1.0 0.0; 0.0 3.0 4.0])
X = lower(L) \ B              # triangular solve (TRSM); the upper part of L is never read
@assert Matrix(L * X) ≈ Matrix(B)
S = symmetric(ColMajorMatrix([2.0 1.0; 99.0 3.0]), :U)    # only the upper triangle is read
@assert Matrix(S * ColMajorMatrix([1.0 0.0; 0.0 1.0])) == [2.0 1.0; 1.0 3.0]

# Packed matrices store one triangle (n(n+1)/2 elements).
P = PackedSymmetric([4.0 1.0; 1.0 3.0]; uplo=:L)
@assert length(storage(P)) == packedlength(2) == 3
@assert P * [1.0, 1.0] == [5.0, 4.0]
rankupdate!(P, [1.0, 2.0], 1.0)                           # P += x xᵀ (SPR)
@assert Matrix(P) == [5.0 3.0; 3.0 7.0]
T = PackedTriangular([1.0 2.0; 0.0 3.0]; uplo=:U)
@assert T \ [3.0, 3.0] == [1.0, 1.0]

# ---------------------------------------------------------------------------
# Jabr.BLAS mirrors LinearAlgebra.BLAS (levels 1, 2 and 3) on Jabr's kernels.
# ---------------------------------------------------------------------------
x = [1.0, 2.0, 3.0];
y = [1.0, 1.0, 1.0]
@assert Jabr.BLAS.dot(x, y) == 6.0
Jabr.BLAS.axpy!(2.0, x, y)                                # y = 2x + y
@assert y == [3.0, 5.0, 7.0]
@assert Jabr.BLAS.nrm2([3.0, 4.0]) == 5.0
z = Jabr.BLAS.gemv('N', 1.0, Matrix(A), [1.0, 1.0, 1.0])
@assert z == [6.0, 15.0]

# The BLAS-3 sugar takes any operands, with keyword options.
Cs = fill(NaN, 2, 2)
syrk!(Cs, Matrix(A); uplo=:L)                             # only the lower triangle is written
@assert Cs[1, 1] == 14 && Cs[2, 1] == 32 && Cs[2, 2] == 77 && isnan(Cs[1, 2])

# Flat buffers and Julia matrices are wrapped without copies.
rowdata = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
rm = rowmajor(rowdata, 2, 3)
@assert rm[2, 1] == 4.0 && pointer(rm) == pointer(rowdata)
M = [1.0 2.0; 3.0 4.0]
@assert pointer(unbox(colmajor(M))) == pointer(M)

# ---------------------------------------------------------------------------
# Zig kernels: same API, Zig.* types (and every Zig float type, including
# Float80/Float128 and their complex counterparts, when compiled in).
# ---------------------------------------------------------------------------
if Jabr.Zig.isavailable(Float64)
    Az = ZigColMajorMatrix(A)                 # zero-copy: shares A's memory
    @assert storage(Az) === storage(A)
    @assert Az * B == A * B                   # runs on the Zig kernels
    Jabr.BLAS.with_backend(:zig) do           # Jabr.BLAS on the Zig backend
        @assert Jabr.BLAS.dot(x, x) == 14.0
    end
    if Jabr.Zig.isavailable(Float80)
        F = ZigRowMajorMatrix(Float80.([1.0 2.0; 3.0 4.0]))
        @assert Float64.(Matrix(F * F)) == [7.0 10.0; 15.0 22.0]
    end
    if Jabr.Zig.isavailable(ComplexF64)
        Pz = ZigPackedHermitian(ComplexF64[2 1 + im; 1 - im 3]; uplo=:U)
        @assert Pz * ComplexF64[1, 0] == ComplexF64[2, 1 - im]
    end
    println("Zig examples passed.")
end

println("All Julia examples passed.")
```

</details>

<details>
<summary><b>Zig example</b> (<code>native/examples/usage.zig</code>)</summary>

Run from `native/` with `zig build example`.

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
    const a = [_]f64{ 1, 2, 3, 4, 5, 6 }; // 2×3
    const b = [_]f64{ 1, 0, 0, 1, 1, 1 }; // 3×2
    var c: [4]f64 = @splat(0); // 2×2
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

    // TRSM: solve L * X = alpha * B in place (B is overwritten with X).
    const l = [_]f64{ 2, 0, 0, 1, 1, 0, 0, 3, 4 }; // 3×3 lower triangular
    var x = b;
    const l_view = try jabr.ConstMatrixView(f64).init(&l, 3, 3);
    const x_view = try jabr.MatrixView(f64).init(&x, 3, 2);
    try B3.trsm(&ws, l_view, x_view, .{ .uplo = .lower });
    try std.testing.expectEqualSlices(f64, &.{ 0.5, 0, -0.5, 1, 0.625, -0.5 }, &x);

    // Subviews are zero-copy and keep the parent's leading dimension.
    const top_left = try c_view.sub(0, 0, 1, 1);
    try std.testing.expectEqual(@as(f64, 14), try top_left.at(0, 0));

    // Invalid arguments are reported as errors, not undefined behavior.
    try std.testing.expectError(error.DimensionMismatch, B3.gemm(&ws, c_view, a_view, a_view, .{ .trans_b = false }));

    // ---------------------------------------------------------------------
    // Matrix types with LinearAlgebra-style sugar. `RowMajorMatrix(T)` and
    // `ColMajorMatrix(T)` wrap (or allocate) buffers; `transpose`, `adjoint`,
    // `lower`, `symmetric`, ... are zero-copy views that `mul`/`ldiv` accept.
    // ---------------------------------------------------------------------
    const al = init.gpa;
    const P = try jabr.ColMajorMatrix(f64).init(@constCast(&[_]f64{ 2, 1, 0, 1, 3, 0, 0, 1, 4 }), 3, 3);
    const Q = try jabr.RowMajorMatrix(f64).zeros(al, 3, 3);
    defer Q.free(al);
    // Q = P * Pᵀ with mixed layouts.
    try B3.mul(&ws, Q, P.asConst(), P.asConst().transpose(), .{});
    try std.testing.expectEqual(@as(f64, 5), Q.get(0, 0));
    // Q = 2 * lower(P) * Q + Q (TRMM-based, needs an allocator for beta != 0).
    try B3.mul(&ws, Q, P.asConst().lower(), Q.asConst(), .{ .alpha = 2, .beta = 1, .allocator = al });
    // Solve lower(P) * X = Q in place.
    try B3.ldiv(&ws, P.asConst().lower(), Q, .{});

    // Vectors: strided views with BLAS level-1/2 sugar.
    const v = try jabr.Vector(f64).zeros(al, 3);
    defer v.free(al);
    const ones = jabr.ConstVector(f64).init(&[_]f64{ 1, 1, 1 });
    try B3.mulVec(v, P.asConst().symmetric(.lower), ones, .{}); // v = S * 1 (SYMV)
    try std.testing.expectEqualSlices(f64, &.{ 3, 4, 4 }, v.data);
    try std.testing.expectEqual(@as(f64, 11), try B3.dot(v.asConst(), ones));
    try B3.axpy(-1, ones, v); // v -= 1
    try std.testing.expectEqual(@as(f64, 2 + 3 + 3), try B3.asum(v.asConst()));

    // Packed storage: one triangle, n(n+1)/2 elements.
    var sp = try jabr.PackedSymmetric(f64, .col_major).zeros(al, 3, .upper);
    defer sp.free(al);
    try sp.packFrom(P.asConst().symmetric(.lower)); // copy the lower triangle of P
    try B3.rankUpdate(sp, ones, .{ .alpha = 1 }); // sp += 1 1ᵀ (SPR)
    try B3.mulVec(v, sp.asConst(), ones, .{}); // SPMV
    try std.testing.expectEqualSlices(f64, &.{ 6, 7, 7 }, v.data);

    // The low-level row-major kernels (gemmRaw, syrkRaw, trsmRaw, ...) remain
    // available for manual layouts; see the BLAS-3 kernels docs.

    std.debug.print("All Zig examples passed.\n", .{});
}
```

</details>

Both examples run in CI, and `scripts/check_docs.jl` verifies that the copies
shown in the docs match the files.

## Project notes

- **No numerical dependencies:** Julia's `Preferences` package is the only
  runtime dependency (for the optional Zig build settings); `LinearAlgebra`
  is a weak dependency that activates the integration extension. Zig uses only
  `std`; the benchmark and docs scripts use only Julia `Base` and the standard
  library.
- **Vibe coded:** all implementations were written from scratch using only
  permissively licensed sources and academic literature; no copyleft or
  non-permissively licensed software was consulted or copied.
- **About the name:** *Jabr* comes from *al-jabr* (الجبر, "restoration" or
  "reunion of broken parts"), from the title of Muḥammad ibn Mūsā
  al-Khwārizmī's 9th-century treatise *al-Kitāb al-Mukhtaṣar fī Ḥisāb al-Jabr
  wa-l-Muqābala*. Through the book's Latin translations the word became
  **algebra**.
- **License:** MIT — see [`LICENSE`](LICENSE). Copyright © 2026 Mohamed Tarek.
