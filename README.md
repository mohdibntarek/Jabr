# Jabr

[![Docs](https://img.shields.io/badge/docs-online-blue)](https://mohdibntarek.github.io/Jabr/)

📖 **Documentation:** https://mohdibntarek.github.io/Jabr/

> **This repository is fully vibe coded.** All implementations were written from scratch using only permissively licensed sources and academic literature; no copyleft or non-permissively licensed software was consulted or copied.

**Jabr** is a dependency-free matrix algebra library in Julia and Zig with
independent implementations of BLAS levels 1, 2 and 3 in both languages:

- **Matrix types:** `Jabr.Julia.RowMajorMatrix`/`ColMajorMatrix` (exported
  as `RowMajorMatrix`/`ColMajorMatrix`) run the Julia kernels, and
  `Jabr.Zig.RowMajorMatrix`/`ColMajorMatrix` (`ZigRowMajorMatrix`/
  `ZigColMajorMatrix`) run the Zig kernels. Both families store a Julia
  `Memory`, so converting between them is zero-copy. The Zig family supports
  every Zig float type, including the `Float80`/`Float128` mirrors of `f80`/
  `f128`. See the [Julia matrices and views](docs/julia/matrices.md).
- **Structured operands:** triangular/symmetric/Hermitian views, packed
  `PackedSymmetric`/`PackedHermitian`/`PackedTriangular` of both families,
  and LinearAlgebra's wrappers in any nesting.
- **LinearAlgebra-style API:** `*`, `\`, `/`, `Jabr.mul!`, `lmul!`, `rmul!`,
  `ldiv!`, `rdiv!`, `gemmt!` and `rankupdate!` issue one kernel call each.
  [`Jabr.BLAS`](docs/julia/blas.md) mirrors `LinearAlgebra.BLAS` (levels 1–3) on
  either backend. LinearAlgebra itself is an optional extension.
- **BLAS-3 sugar:** `gemm!`, `syrk!`, `trsm!`, `herk!`, `symm!`, `hemm!`,
  `trmm!` and friends on any `AbstractMatrix`, with a per-task default
  workspace. See [Explicit BLAS calls](docs/julia/sugar.md).
- **Zig API:** native matrix, vector and packed types with the same
  operations, in idiomatic Zig (explicit allocators, error unions, options
  structs). See the [Zig quick start](docs/zig/index.md).
- **C ABI:** `libjabr` and [`jabr.h`](native/include/jabr.h) expose
  everything to C and other languages. See [C ABI](docs/capi.md).
- **Julia kernels:** `Jabr.JuliaBlas3` — pure-Julia packed/blocked kernels with
  `Float32`/`Float64` SIMD fast paths, packed SIMD `ComplexF32`/`ComplexF64`
  kernels, and a generic scalar fallback.
- **Zig library:** `jabr` (`native/src/jabr.zig`) — comptime-generic `Blas3(T)`:
  `f32`/`f64` use `@Vector` microkernels, `ComplexF32`/`ComplexF64` use split
  real/imaginary vector microkernels, and other types use a generic scalar
  microkernel through `scalar_ops.ScalarOps(T)`.
- **Independent tests:** `Pkg.test()` tests the Julia API on both backends,
  including ports of LinearAlgebra's BLAS-level test suites (`blas.jl`,
  `matmul.jl`, `triangular.jl`, `symmetric.jl`). `zig build test` tests the
  Zig implementation, including `f16`, `f80`, `f128` and a custom
  dual-number type.
- **Benchmarks:** `benchmark/bench_blas3.jl` compares Julia and Zig at **1, 4,
  and 8 threads** against **OpenBLAS** using isolated pinned worker processes
  and paired, alternating-order rounds; `benchmark/bench_external.jl`
  optionally adds **MKL** and **BLIS** via CBLAS. Results are in the
  [docs](#benchmarks).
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

**No external dependencies:** `Project.toml` has no runtime dependencies.
`LinearAlgebra` is a weak dependency that activates the integration
extension. Zig uses only `std`, and the benchmark and docs checker use Julia
`Base` and the stdlib only.

## Installation

Requires Julia 1.12+ and/or Zig 0.17+, plus git 2.29+ to clone (the repository
uses Git's SHA-256 object format). See the
[Julia quick start](docs/julia/index.md) and
[Zig quick start](docs/zig/index.md) for step-by-step instructions.

## Layout

```text
Project.toml            no runtime deps; LinearAlgebra is a weak dependency
src/
  Jabr.jl               module entry point
  blas3_julia.jl        pure-Julia low-level BLAS-3 kernels (SIMD + generic scalar)
  blas12_julia.jl       pure-Julia BLAS-1/2 kernels (dense, band, packed storage)
  layout.jl             AbstractLayoutMatrix, layouts, flag-level kernel dispatch
  julia_matrix.jl       Jabr.Julia layout matrices (Julia kernels)
  zig.jl                Jabr.Zig layout matrices, Float80/Float128, libjabr loading
  zig_blas12.jl         Zig BLAS-1/2 and packed calls through the C ABI
  views.jl              conjview, triangular/symmetric/Hermitian views
  packed.jl             packed symmetric/Hermitian/triangular types
  packed_ops.jl         packed indexing, products, solves, rank updates
  api.jl                BLAS-3 sugar (gemm!/syrk!/...), zero-copy wrappers, default workspace
  linalg.jl             *, \, /, mul!, lmul!, rmul!, ldiv!, rdiv!
  blas.jl               Jabr.BLAS (LinearAlgebra.BLAS-compatible levels 1-3)
  factorizations.jl     dense Cholesky, LDLT, LU, QR, LQ factors and solves
  factorization_kernels.jl  low-level SIMD/Householder/Bunch-Kaufman panel kernels
ext/JabrLinearAlgebraExt.jl  LinearAlgebra functions and wrappers -> Jabr
native/
  build.zig             Zig build (`lib`, `test`, `bench`, `example`, `c-example`)
  include/jabr.h        C header of libjabr
  src/jabr.zig          comptime-generic BLAS-3 kernels and strided layer
  src/blas12.zig        BLAS-1/2 kernels (dense, band, packed storage)
  src/matrix.zig        native matrix, vector, view and packed types
  src/linalg.zig        LinearAlgebra-style sugar (mul, ldiv, mulVec, ...)
  src/factorizations.zig dense Cholesky, LDLT, LU, QR, LQ on strided descriptors
  src/factor_ops.zig    factorization scalar protocol helpers
  src/capi.zig          C ABI exports (libjabr)
  src/blas3_config.zig  comptime CPU geometry/blocking model
  src/complex.zig       dependency-free complex scalar (ComplexF32/F64 SIMD path)
  src/scalar_ops.zig    scalar-ops protocol for generic Zig types
  src/pool.zig          persistent worker pool for threaded kernels
  bench/bench_blas3.zig native Zig benchmark CLI (TSV output)
  bench/bench_cases.zig case-driven Zig runner for benchmark/compare
  examples/usage.zig    Zig usage example (`zig build example`)
  examples/usage.c      C usage example (`zig build c-example`)
examples/usage.jl       Julia usage example
benchmark/bench_blas3.jl isolated paired/alternating Julia + Zig + OpenBLAS benchmark harness
benchmark/bench_dense_factorizations.jl isolated-worker dense factorization benchmark vs LAPACK (1/multiple threads)
benchmark/bench_external.jl optional MKL/BLIS CBLAS external comparison
benchmark/compare/      comparison with other libraries (own environment; run manually)
docs/                   documentation (overview, julia/ and zig/ guides, shared references)
scripts/check_docs.jl   docs validation (files, fences, links, embedded examples)
scripts/build_docs.jl   static HTML docs renderer
scripts/highlight.jl    build-time syntax highlighting for the docs
test/runtests.jl        Julia tests (includes the files below; JABR_TEST_GROUP runs one part)
test/core.jl            BLAS-3 kernels, generic scalars, threads, argument checks
test/coverage_matrix.jl every kernel x type x threads 1/4 x edge shapes
test/api.jl             BLAS-3 sugar, wrappers, LinearAlgebra integration
test/blas3_extended.jl  full BLAS-3 variant coverage (complex/conjugated, etc.)
test/layout.jl          matrix types, conversions, Float80/Float128, Zig on every scalar type
test/factorizations.jl  dense Cholesky, LDLT, LU, QR and LQ on both families
test/linalg/            ports of LinearAlgebra's blas/matmul/triangular/symmetric tests,
                        and every structured operand pairing, on both backends
```

## Build, test, benchmark

From a clone of the repository, with Julia 1.12+ and Zig 0.17+ installed:

```sh
# Zig: libjabr (needed by the Jabr.Zig types), tests, examples, benchmark binary
cd native
zig build lib         # zig-out/lib/libjabr.* and zig-out/include/jabr.h
zig build test        # ReleaseSafe by default; -Dtest-optimize=Debug (or -Doptimize=) to change
zig build example     # run the Zig usage example
zig build c-example   # run the C usage example against libjabr
zig build bench -Doptimize=ReleaseFast
cd ..

# Julia tests (run with 4 threads to exercise parallel paths; the Jabr.Zig
# tests are skipped when libjabr is not built)
JULIA_NUM_THREADS=4 julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'

# Julia usage example
JULIA_NUM_THREADS=4 julia --startup-file=no --project=. examples/usage.jl

# Combined Julia + Zig + OpenBLAS benchmark (default 1, 4, and 8 threads)
julia --startup-file=no --project=. benchmark/bench_blas3.jl --pin
julia --startup-file=no --project=. benchmark/bench_blas3.jl --full --pin
julia --startup-file=no --project=. benchmark/bench_dense_factorizations.jl --threads=1,4
# Optional MKL/BLIS comparison (set JABR_MKL_LIB / JABR_BLIS_LIB)
julia --startup-file=no --project=. benchmark/bench_external.jl --pin --threads=4,8

# Docs checks and local HTML render
julia --startup-file=no scripts/check_docs.jl
julia --startup-file=no scripts/build_docs.jl   # -> docs/site/index.html
```

## API

### High-level API

- [Julia quick start](docs/julia/index.md): installation and first program.
- [Julia matrices and views](docs/julia/matrices.md): matrix types, element
  types, views, packed matrices.
- [Julia dense factorizations](docs/julia/factorizations.md): Cholesky, LDLᵀ,
  LU, QR and LQ factors, solves and reconstruction.
- [Julia operations and LinearAlgebra](docs/julia/operations.md): `*`, `\`,
  `/`, in-place operations, and LinearAlgebra integration.
- [`Jabr.BLAS`](docs/julia/blas.md): `LinearAlgebra.BLAS`-compatible levels 1–3.
- [Zig quick start](docs/zig/index.md): build, test, and first program.
- [Zig matrices, vectors and views](docs/zig/matrices.md): native types.
- [Zig dense factorizations](docs/zig/factorizations.md): native Cholesky,
  LDLᵀ, LU, QR and LQ on strided descriptors.
- [Zig operations](docs/zig/operations.md): `mul`, `ldiv`, and BLAS-named
  functions.
- [C ABI](docs/capi.md): `libjabr`/`jabr.h`.
- [Explicit BLAS calls](docs/julia/sugar.md) (Julia) and
  [Zig explicit BLAS calls](docs/zig/sugar.md): `gemm!`/`syrk!`/`trsm!` on any
  `AbstractMatrix`, and Zig `MatrixView` options.

### Low-level kernels

The level-1/2 kernels and flat-buffer APIs are documented in the
[Julia low-level kernels](docs/julia/low-level.md) and
[Zig low-level kernels](docs/zig/low-level.md) pages. Both implementations also
expose the original **row-major flat buffers** API
with explicit leading dimensions in elements (`ld >= columns`) covering the
full BLAS-3 surface; dense factorizations are layered on top of these kernels
(see the factorization guides above):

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
var ws = try DB.Workspace.initDefault(allocator, io);
defer ws.deinit();

// a: []const Dual (m×k), b: []const Dual (k×n), c: []Dual (m×n), row-major.
const a_view = try jabr.ConstMatrixView(Dual).init(a, m, k);
const b_view = try jabr.ConstMatrixView(Dual).init(b, k, n);
const c_view = try jabr.MatrixView(Dual).init(c, m, n);
try DB.gemm(&ws, c_view, a_view, b_view, .{ .threads = 4 }); // C = A·B
```

Built-in Zig floats (`f16`, `f32`, `f64`, `f80`, `f128`, `c_longdouble`) use
the same `jabr.Blas3(T)` entry point; `f32`/`f64` select the SIMD microkernel,
`jabr.ComplexF32`/`ComplexF64` select split real/imaginary SIMD microkernels,
and all others select the scalar generic microkernel. See
[`docs/zig/low-level.md`](docs/zig/low-level.md) for the protocol and details.

## Benchmarks

Benchmark results and methodology are in the docs:

- [Benchmarking](https://mohdibntarek.github.io/Jabr/benchmarking.html): Jabr (Julia and Zig) against OpenBLAS at 1, 4 and 8 threads, dense factorization timings against LAPACK at 1 and 4 threads, plus an optional MKL/BLIS comparison.

## Documentation

- [`docs/index.md`](docs/index.md) — choose a language guide and browse project references
- **Julia guide:** [quick start](docs/julia/index.md), [matrices and views](docs/julia/matrices.md), [operations](docs/julia/operations.md), [dense factorizations](docs/julia/factorizations.md), [explicit BLAS calls](docs/julia/sugar.md), [`Jabr.BLAS`](docs/julia/blas.md), [low-level kernels](docs/julia/low-level.md), [full example](docs/julia/examples.md)
- **Zig guide:** [quick start](docs/zig/index.md), [matrices, vectors and views](docs/zig/matrices.md), [operations](docs/zig/operations.md), [dense factorizations](docs/zig/factorizations.md), [explicit BLAS calls](docs/zig/sugar.md), [low-level kernels](docs/zig/low-level.md), [full example](docs/zig/examples.md)
- [`docs/capi.md`](docs/capi.md) — C ABI
- [`docs/architecture.md`](docs/architecture.md) — layout, module structure, threading and scalar protocol
- [`docs/kernel-design.md`](docs/kernel-design.md) — kernel algorithms, SIMD + generic scalar design, limits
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
