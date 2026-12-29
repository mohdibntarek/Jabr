# Jabr documentation

> **This repository is fully vibe coded.** All implementations were written from scratch using only permissively licensed sources and academic literature; no copyleft or non-permissively licensed software was consulted or copied.

Jabr is a dependency-free matrix algebra library in Julia and Zig with its
own BLAS levels 1, 2 and 3, implemented independently in both languages, real
and complex. It provides:

- **Matrix types** in Julia: row- and column-major layout matrices in two
  families that share storage. `Jabr.Julia.*` runs the pure-Julia kernels and
  `Jabr.Zig.*` the Zig kernels, and converting between them is zero-copy. The
  Zig family supports every Zig float type, including `Float80`/`Float128`
  mirrors of Zig's `f80`/`f128`.
- **Structured matrices**: triangular, symmetric and Hermitian views, packed
  storage for all three, and LinearAlgebra's wrappers in any nesting.
- **A LinearAlgebra-style API** (`*`, `\`, `/`, `mul!`, `lmul!`, `ldiv!`, ...)
  that issues one kernel call per operation, plus `Jabr.BLAS`, a drop-in for
  `LinearAlgebra.BLAS`. LinearAlgebra is an optional extension, not a
  dependency.
- **Native Zig types** with the same API, written in idiomatic Zig (explicit
  allocators, error unions, options structs), and a **C ABI** (`jabr.h`) for
  other languages.
- Tests, including ports of LinearAlgebra's BLAS-level test suites on both
  backends; paired/pinned benchmarks against OpenBLAS and each other at 1, 4
  and 8 threads with min/median/variance reporting (plus an optional MKL/BLIS
  CBLAS comparison); and docs.

Source code: [github.com/mohdibntarek/Jabr](https://github.com/mohdibntarek/Jabr)

## Guides

High-level APIs:

- [Julia matrix API](julia.md): matrix types and families, element types,
  zero-copy conversions, views, packed matrices, operations and LinearAlgebra
  integration.
- [`Jabr.BLAS`](blas.md): BLAS levels 1–3 with `LinearAlgebra.BLAS`
  signatures, and backend selection.
- [Zig matrix API](zig.md): native matrix, vector and packed types and their
  operations.
- [C ABI](capi.md): `libjabr` and `jabr.h` for C and other languages.
- [BLAS-3 sugar](api.md): `gemm!`/`syrk!`/`trsm!`-style calls with keyword
  options, column-major mapping and default workspaces.

Internals and low-level kernels:

- [Architecture](architecture.md): repository layout, Julia/Zig modules,
  workspaces, threading and the generic scalar protocol.
- [BLAS-1/2 kernels](blas12.md): vector and matrix-vector kernels, and dense,
  band and packed storage.
- [BLAS-3 kernels](blas3.md): operation contracts, the strided flag-level
  layer, SIMD and generic paths, and threading.
- [Benchmarking](benchmarking.md): paired/alternating methodology and
  interactive 1/4/8-thread Julia/Zig/OpenBLAS tables filterable by kernel,
  type and language.
- [Library comparison](comparison.md): Jabr compared with OpenBLAS, BLIS,
  BLASFEO, Octavian, Tullio, StaticArrays, oneDNN, XNNPACK, faer and libxsmm.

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
using Jabr                 # high-level API (low-level: Jabr.JuliaBlas3, Jabr.JuliaBlas12)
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

The examples below cover the high-level APIs: matrix types of both families,
structured and packed operands, `Jabr.BLAS`, and the Zig-backed types (run
when `libjabr` is built with `zig build lib`). The Zig example shows the
`MatrixView` BLAS-3 sugar and the native matrix, vector and packed types. See
the [Julia matrix API](julia.md) and the [Zig matrix API](zig.md) for the
details.

### Julia

From `examples/usage.jl` (run with `julia --project=. -t4 examples/usage.jl`):

```julia
# Jabr usage example (Julia). From the repository root:
#   julia --project=. -t4 examples/usage.jl
# The Zig-backed sections run when libjabr is built (`zig build lib` in
# native/). No LinearAlgebra needed: Jabr defines its own `mul!`, `ldiv!`,
# ... and the `Jabr.BLAS` module.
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
x = [1.0, 2.0, 3.0]; y = [1.0, 1.0, 1.0]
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
# Float80/Float128 and their complex counterparts).
# ---------------------------------------------------------------------------
if Jabr.Zig.isavailable()
    Az = ZigColMajorMatrix(A)                 # zero-copy: shares A's memory
    @assert storage(Az) === storage(A)
    @assert Az * B == A * B                   # runs on the Zig kernels
    Jabr.BLAS.with_backend(:zig) do           # Jabr.BLAS on the Zig backend
        @assert Jabr.BLAS.dot(x, x) == 14.0
    end
    F = ZigRowMajorMatrix(Float80.([1.0 2.0; 3.0 4.0]))
    @assert Float64.(Matrix(F * F)) == [7.0 10.0; 15.0 22.0]
    Pz = ZigPackedHermitian(ComplexF64[2 1+im; 1-im 3]; uplo=:U)
    @assert Pz * ComplexF64[1, 0] == ComplexF64[2, 1 - im]
    println("Zig examples passed.")
end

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

## Quick start

```sh
cd native && zig build lib && zig build test && zig build example && zig build c-example && zig build bench -Doptimize=ReleaseFast && cd ..
JULIA_NUM_THREADS=4 julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'
JULIA_NUM_THREADS=4 julia --startup-file=no --project=. examples/usage.jl
JULIA_NUM_THREADS=4 julia --startup-file=no --project=. benchmark/bench_blas3.jl
julia --startup-file=no scripts/check_docs.jl
```

Jabr has no runtime dependencies: `LinearAlgebra` is an optional extension
(weak dependency), and Zig uses only `std`. The `Jabr.Zig` types need
`libjabr`, built with `zig build lib` in `native/` (Zig 0.17).
