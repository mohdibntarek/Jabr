# Jabr documentation

Jabr is a high-performance linear algebra library. It covers row- and
column-major matrices, structured and packed storage, BLAS levels 1–3, dense
and sparse factorizations, eigen/SVD decompositions, and Julia
`LinearAlgebra`-style and NumPy-style APIs. Its Julia and Zig kernels are
independent of host BLAS and LAPACK libraries, and the [C ABI](capi.md)
(`libjabr`) exposes the Zig kernels to other languages. Sparse CSC Cholesky,
LDLᵀ, LU and QR factorizations are available in Julia, in Zig, and in every
language binding through the C ABI's [sparse
factorizations](capi.md#sparse-factorizations).

> **New to Jabr?** Pick the guide for the language you plan to use —
> [Julia](julia/index.md), [Zig](zig/index.md), [Python](python/index.md),
> [R](r/index.md), [TypeScript](typescript/index.md),
> [JavaScript](javascript/index.md), [WebAssembly](webassembly/index.md),
> [Go](go/index.md), [Rust](rust/index.md), [C++](cpp/index.md),
> [C#/.NET](csharp/index.md), [Java](java/index.md),
> [Kotlin](kotlin/index.md), [Swift](swift/index.md), [Fortran](fortran/index.md),
> [F#](fsharp/index.md) or [Mojo](mojo/index.md). Each starts with
> installation and a first working program, then introduces one topic at a
> time.

Source code: [github.com/mohdibntarek/Jabr](https://github.com/mohdibntarek/Jabr)

Blog post: [Jabr on the author's blog](https://mohdibntarek.github.io/quarto_blog/posts/jabr/index.html)

## Julia

[**Julia quick start →**](julia/index.md) — install Jabr and multiply your
first pair of matrices.

Learn the core API:

- [Matrices and views](julia/matrices.md): row- and column-major types, the
  pure-Julia and Zig-backed families, zero-copy views, and packed matrices.
- [Operations and Julia `LinearAlgebra`](julia/operations.md): `*`, `\`, `/`,
  in-place updates, backend and thread selection, and optional Julia
  `LinearAlgebra` integration.
- [Dense and sparse factorizations](julia/factorizations.md): dense Cholesky,
  LDLᵀ, LU, QR, LQ and eigen/SVD, plus sparse CSC Cholesky, LDLᵀ, LU/KLU, QR
  and LQ factors, solves, and reconstruction.
- [Full Julia example](julia/examples.md): one complete runnable program.

Reference:

- [Explicit BLAS calls](julia/sugar.md): `gemm!`, `syrk!`, `trsm!`, and friends.
- [`Jabr.BLAS`](julia/blas.md): a Julia `LinearAlgebra.BLAS`-compatible
  levels 1–3 API.
- [Low-level kernels](julia/low-level.md): `Jabr.JuliaBlas3` and
  `Jabr.JuliaBlas12` on flat buffers and BLAS storage schemes.

## Zig

The Zig API follows Julia's `LinearAlgebra` conventions, with our own matrix,
vector and view types.

[**Zig quick start →**](zig/index.md) — build `libjabr`, run the tests and
example, and create your first matrix product.

Learn the core API:

- [Matrices, vectors and views](zig/matrices.md): scalar types, dense matrix
  types, zero-copy views, vectors, and packed matrices.
- [Operations](zig/operations.md): `mul`, `ldiv`, `mulVec`, rank updates, and
  the BLAS-named functions.
- [Dense and sparse factorizations](zig/factorizations.md): Cholesky, LDLᵀ,
  LU, QR and LQ on strided descriptors, plus comptime-generic sparse CSC
  factorizations in `jabr.sparse`.
- [Full Zig example](zig/examples.md): one complete runnable program.

Reference:

- [Explicit BLAS calls](zig/sugar.md): the `MatrixView`-based `gemm`, `syrk`,
  `trsm`, and `trmm` sugar.
- [Low-level kernels](zig/low-level.md): `Blas3(T)`, `Blas12(T)`, the strided
  layer, and the custom scalar protocol.

## Python

The Python bindings use a NumPy-style API on top of the Zig kernels.

[**Python quick start →**](python/index.md) — install `jabr` with pip/uv/...,
then multiply your first NumPy arrays with the Zig kernels.

Learn the core API:

- [Arrays, interop and workspaces](python/arrays.md): `jabr.array`/`asarray`,
  NumPy/SciPy/PyTorch/... interoperability, supported dtypes, layouts, and
  seamless Zig building.
- [Operations and BLAS](python/operations.md): NumPy-style functions and
  operators, plus BLAS levels 1–3, band and packed routines.
- [Dense and sparse factorizations](python/factorizations.md): factor objects and
  NumPy/SciPy-style Cholesky, LDLᵀ, LU, QR and LQ helpers.
- [Julia `LinearAlgebra`-inspired API](python/linearalgebra.md):
  `jabr.LinearAlgebra`, Julia `LinearAlgebra`-style matrix wrappers and factor
  constructors.
- [Full Python example](python/examples.md): one complete runnable program.

## TypeScript

The TypeScript wrapper exposes both a Julia `LinearAlgebra`-style API and a
NumPy-style API (`jabr.numpy`/`jabr.np`), over two backends chosen when
loading: the standalone WASI-compiled WebAssembly module for frontends and any
JavaScript runtime, and the native `libjabr` library through its C ABI for
backend code.

[**TypeScript quick start →**](typescript/index.md) — install with npm/pnpm/
yarn/bun, load the WASI or native backend, and multiply your first matrices.

Learn the core API:

- [Matrices, views and vectors](typescript/matrices.md): row/column-major
  matrices, typed-array interop, lazy views, packed storage and vectors.
- [Operations](typescript/operations.md): `mul`/`ldiv`/`rdiv`, in-place
  updates, BLAS-3 sugar, threads, workspaces, errors and the Julia
  `LinearAlgebra` helpers/namespace.
- [NumPy-style API](typescript/numpy.md): `array`/`asarray`, `matmul`/`dot`,
  `norm`, `numpy.linalg` factorizations/solves, and Julia-vs-NumPy naming.
- [`Jabr.BLAS`](typescript/blas.md): levels 1–3 on the Zig kernels.
- [Dense and sparse factorizations](typescript/factorizations.md): Cholesky, LDLᵀ, LU,
  QR and LQ factors, solves, reconstruction and determinants.
- [Full TypeScript example](typescript/examples.md): one complete runnable
  program.

## JavaScript

The `jabr` npm package works directly from plain JavaScript without a build
step, using the same API and frontend/backend selection as TypeScript.

[**JavaScript quick start →**](javascript/index.md) — import `loadJabr` from
`jabr` and multiply your first matrices.

- [Matrices, views and vectors](javascript/matrices.md): constructors,
  layouts, typed-array interop, views and packed storage.
- [Operations](javascript/operations.md): `mul`/`ldiv`/`rdiv`, in-place
  updates, threads, workspaces and the Julia `LinearAlgebra` helpers.
- [Dense and sparse factorizations](javascript/factorizations.md): Cholesky, LDLT, LU,
  QR and LQ factors, solves, reconstruction and determinants.
- [BLAS](javascript/blas.md): explicit BLAS levels 1–3 and packed/band calls.
- [NumPy-style API](javascript/numpy.md): arrays, `matmul`/`dot`,
  `numpy.linalg`, and Julia-vs-NumPy naming.
- [Full example](javascript/examples.md): one complete runnable program.

## WebAssembly

The standalone **jabr.wasm** module is the single-threaded, import-free
`wasm32-wasi` build of `libjabr`, bundled and loaded by the
[JS/TS wrapper](https://github.com/mohdibntarek/Jabr/blob/main/typescript/README.md).
It runs in browsers, web workers, Node.js, Deno, Bun and any WebAssembly
runtime with SIMD support; see the [JS/TS page](typescript/index.md) for the
full API.

[**WebAssembly quick start →**](webassembly/index.md) — build `jabr.wasm` with
Zig, load it with `loadJabr({ target: "frontend" })`, and multiply your first
matrices.

- [Matrices and views](webassembly/matrices.md): arrays, views, packed
  matrices and element types in the WASI build.
- [Operations](webassembly/operations.md): products, solves, views,
  structured dispatch and workspaces.
- [Dense and sparse factorizations](webassembly/factorizations.md): Cholesky, LDLT, LU,
  QR and LQ factors.
- [BLAS](webassembly/blas.md): explicit levels 1–3 on the WASM kernels.
- [NumPy-style API](webassembly/numpy.md): array helpers and `numpy.linalg`.
- [Full example](webassembly/examples.md): one complete runnable program.

## R

The R package uses plain R matrices with both a Julia `LinearAlgebra`-style
functional API and a NumPy-style `jabr_numpy` compatibility API over the Zig
kernels, plus complete BLAS levels 1–3.

[**R quick start →**](r/index.md) — install with any R package manager, then
multiply your first matrices with the Zig kernels.

Learn the core API:

- [Matrices and vectors](r/matrices.md): base R double/complex matrices,
  vectors, column-major storage, coercion and complex promotion.
- [Operations and workspaces](r/operations.md): the Julia `LinearAlgebra`-style
  functional API, solves, norms, threads, workspaces and library information.
- [Dense and sparse factorizations](r/factorizations.md): Cholesky, LDLT, LU, QR and LQ
  factor objects, solves, reconstruction and determinants.
- [BLAS calls](r/blas.md): explicit levels 1–3, band and packed routines.
- [NumPy-style API](r/numpy.md): the `jabr_numpy` compatibility namespace,
  top-level aliases and Julia-vs-NumPy differences.
- [Full R example](r/examples.md): one complete runnable program.

## Go

The Go package wraps `libjabr` through its C ABI with generic `Matrix[T]` and
`Workspace[T]`, BLAS levels 1–3, dense and sparse factorizations, a Julia
`LinearAlgebra`-style surface and a NumPy-style API.

[**Go quick start →**](go/index.md) — install the package, let it build
`libjabr` automatically, and multiply your first matrices.

Learn the core API:

- [Matrices, vectors and layouts](go/matrices.md): generic `Matrix[T]`,
  layouts, padded leading dimensions, zero-copy wrapping and complex scalars.
- [Operations and BLAS](go/operations.md): workspaces, `Mul`/`Solve`/`Inv`,
  BLAS levels 1–3, options, threads and errors.
- [Dense and sparse factorizations](go/factorizations.md): Cholesky, LDLT, LU, QR and LQ
  factor objects, solves, reconstruction and determinants.
- [NumPy-style API](go/numpy.md): array creation, products, norms,
  factorizations and triangular solves.
- [Full Go example](go/examples.md): one complete runnable program.

## Rust

The `jabr` Rust crate wraps `libjabr` through its C ABI with safe owned
matrices, zero-copy views, BLAS levels 1–3, dense and sparse factorizations, a Julia
`LinearAlgebra`-style surface and a NumPy-style API.

[**Rust quick start →**](rust/index.md) — add the crate, let `build.rs` build
`libjabr` automatically, and multiply your first matrices.

Learn the core API:

- [Matrices, views and vectors](rust/matrices.md): owned `Matrix<T>`, strided
  views, layouts, slices and complex scalars.
- [Operations and BLAS](rust/operations.md): workspaces, `mul`/`solve`/`inv`,
  BLAS levels 1–3, options, threads and errors.
- [Dense and sparse factorizations](rust/factorizations.md): Cholesky, LDLT, LU, QR and LQ
  factor objects, solves, reconstruction and determinants.
- [NumPy-style API](rust/numpy.md): `jabr` and `jabr::linalg` array, product,
  norm, factorization and triangular-solve functions.
- [Full Rust example](rust/examples.md): one complete runnable program.

## C++

The header-only C++17 wrapper exposes `libjabr` with `Matrix<T>`/`Vector<T>`,
operator-overloaded products and solves, dense and sparse factorizations, and a NumPy-style
`jabr::linalg` namespace.

[**C++ quick start →**](cpp/index.md) — include `jabr/jabr.hpp`, let it build
`libjabr` automatically, and multiply your first matrices.

Learn the core API:

- [Matrices and vectors](cpp/matrices.md): `Matrix<T>`/`Vector<T>`,
  initializer lists, factories, arithmetic, complex scalars and aliases.
- [Operations and BLAS](cpp/operations.md): workspaces, BLAS levels 1–3,
  default workspaces, threads and errors.
- [Dense and sparse factorizations](cpp/factorizations.md): Cholesky, LDLT, LU, QR and LQ
  factor classes, solves, reconstruction and determinants.
- [NumPy-style API](cpp/numpy.md): `jabr` and `jabr::linalg` array creation,
  products, norms, factorizations and triangular solves.
- [Full C++ example](cpp/examples.md): one complete runnable program.

## C#

The .NET 8 P/Invoke wrapper exposes `Matrix`, `Workspace`, dense factor
objects and a NumPy-style static API over the Zig kernels.

[**C#/.NET quick start →**](csharp/index.md) — build `libjabr` automatically
with Zig and multiply your first matrices.

- [Matrices and vectors](csharp/matrices.md): `Matrix`, indexing, conversions
  and basic operations.
- [Operations and BLAS](csharp/operations.md): `Workspace`, BLAS levels 1–3,
  options and threads.
- [Dense and sparse factorizations](csharp/factorizations.md): Cholesky, LDLT, LU, QR and
  LQ factor classes.
- [NumPy-style API](csharp/numpy.md): `NumPy.Zeros`, `Matmul`, `Solve`,
  `Qr`, `Lu` and friends.
- [Full C# example](csharp/examples.md): one complete runnable program.

## Java

The Java 22+ Foreign Function & Memory wrapper provides `Matrix`, `Workspace`,
factor classes and a NumPy-style static API.

[**Java quick start →**](java/index.md) — compile with FFM support and
multiply your first matrices.

- [Matrices and vectors](java/matrices.md): `Matrix`, indexing, conversions and
  basic operations.
- [Operations and BLAS](java/operations.md): `Workspace`, BLAS levels 1–3,
  options and threads.
- [Dense and sparse factorizations](java/factorizations.md): Cholesky, LDLT, LU, QR and LQ
  factor classes.
- [NumPy-style API](java/numpy.md): `NumPy.zeros`, `matmul`, `solve`, `qr`,
  `lu` and friends.
- [Full Java example](java/examples.md): one complete runnable program.

## Kotlin

Kotlin/JVM projects use the Java FFM wrapper classes (`jabr.Matrix`,
`jabr.Workspace`, factor classes and the NumPy-style API) directly.

[**Kotlin quick start →**](kotlin/index.md) — compile the Java wrapper classes
and use them from Kotlin.

- [Matrices and vectors](kotlin/matrices.md): `Matrix` construction, indexing,
  conversions, transformations and errors.
- [Operations and BLAS](kotlin/operations.md): `Workspace`, BLAS levels 1–3,
  options, threads and linear algebra helpers.
- [Dense and sparse factorizations](kotlin/factorizations.md): Cholesky, LDLT, LU, QR and
  LQ factor objects, solves, reconstruction and determinants.
- [NumPy-style API](kotlin/numpy.md): `NumPy.zeros`, `matmul`, `solve`, `qr`,
  `lu` and friends.
- [Full example](kotlin/examples.md): one complete runnable Kotlin program.

## Swift

The SwiftPM package uses a dynamic-loader C shim and provides value-type
`Matrix`, class `Workspace`, factor structs and a NumPy-style `NumPy` enum.

[**Swift quick start →**](swift/index.md) — build `libjabr` automatically with
Zig and multiply your first matrices.

- [Matrices and vectors](swift/matrices.md): `Matrix`, indexing, conversions
  and basic operations.
- [Operations and BLAS](swift/operations.md): `Workspace`, BLAS levels 1–3,
  options and threads.
- [Dense and sparse factorizations](swift/factorizations.md): Cholesky, LDLT, LU, QR and
  LQ factor structs.
- [NumPy-style API](swift/numpy.md): `NumPy.zeros`, `matmul`, `solve`, `qr`,
  `lu` and friends.
- [Full Swift example](swift/examples.md): one complete runnable program.

## Fortran

The Fortran 2008 `iso_c_binding` wrapper supports GNU Fortran and LFortran and
provides a `workspace`/factor module and a `jabr_numpy` module for NumPy-style
names.

[**Fortran quick start →**](fortran/index.md) — configure with CMake and
multiply your first matrices.

- [Matrices and vectors](fortran/matrices.md): column-major arrays, library
  information, errors and linked libraries.
- [Operations and BLAS](fortran/operations.md): `workspace`, BLAS levels 1–3,
  options and threads.
- [Dense and sparse factorizations](fortran/factorizations.md): Cholesky, LDLT, LU, QR and
  LQ factor derived types.
- [NumPy-style API](fortran/numpy.md): the `jabr_numpy` module, `matmul`,
  `solve`, `qr`, `lu`, `lq`, `slogdet` and LFortran notes.
- [Full Fortran example](fortran/examples.md): one complete runnable program.

## F#

The F# wrapper builds on the .NET 8 binding and adds idiomatic F# `Matrix`
operators, factor wrappers and module-level `LinearAlgebra` and `NumPy` APIs.

[**F# quick start →**](fsharp/index.md) — build `libjabr` automatically and
multiply your first matrices.

- [Matrices and vectors](fsharp/matrices.md)
- [Operations and BLAS](fsharp/operations.md)
- [Dense and sparse factorizations](fsharp/factorizations.md)
- [NumPy-style API](fsharp/numpy.md)
- [Full F# example](fsharp/examples.md)

## Mojo

The Mojo 1.3+ binding calls the C ABI through `std.ffi.external_call`, with a
`Workspace`/factor API and a NumPy-style `jabr_numpy` module.

[**Mojo quick start →**](mojo/index.md) — run with `mojo/run.py` and build
`libjabr` automatically with Zig.

- [Matrices and vectors](mojo/matrices.md)
- [Operations and BLAS](mojo/operations.md)
- [Dense and sparse factorizations](mojo/factorizations.md)
- [NumPy-style API](mojo/numpy.md)
- [Full Mojo example](mojo/examples.md)

## C and other languages

The [C ABI](capi.md) exposes `libjabr` through `jabr.h` for C, C++, Rust,
Go, Python, R, C#, Java, Kotlin, Swift, Fortran, F#, Mojo, TypeScript,
JavaScript, WebAssembly and any other language with a C FFI. Julia's
`Jabr.Zig` family, the Python and R packages, the
Go/Rust/C++/C#/Java/Kotlin/Swift/Fortran/F#/Mojo wrappers and the
TypeScript/JavaScript native backend use the same library underneath; the
TypeScript/JavaScript and WebAssembly frontends use the standalone
`wasm32-wasi` build (`zig build wasi`).

All bindings support Julia `LinearAlgebra`-style and NumPy-style APIs, with
automatic Zig builds on any architecture: see the [R](r/index.md),
[Go](go/index.md), [Rust](rust/index.md), [C++](cpp/index.md),
[C#/.NET](csharp/index.md), [Java](java/index.md), [Kotlin](kotlin/index.md),
[Swift](swift/index.md), [Fortran](fortran/index.md), [F#](fsharp/index.md) and
[Mojo](mojo/index.md) guides.

## Reference

- [Architecture](architecture.md): repository layout, module structure, and
  how the Julia, Zig, Python, R, TypeScript, JavaScript, WebAssembly, Go, Rust,
  C++, C#/.NET, Java, Kotlin, Swift, Fortran, F# and Mojo pieces fit together.
- [Kernel design](kernel-design.md): blocking, SIMD and generic scalar paths,
  threading, and compatibility notes shared by both implementations.
- [Benchmarking](benchmarking.md): methodology and interactive 1/4/8-thread
  Julia/Zig/OpenBLAS tables.

## Project notes

This repository is fully vibe coded. All implementations were written from
scratch using independent references and academic literature. Jabr and its
language bindings are MIT-licensed (see [LICENSE](../LICENSE)).
