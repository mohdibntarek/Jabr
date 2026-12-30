# Jabr documentation

**Jabr** is a self-contained matrix algebra library implemented independently
in Julia and Zig, with Python, TypeScript/JavaScript, Go, Rust and C++ bindings.
It provides row- and column-major matrix types, structured and packed matrices,
linear algebra and NumPy-style APIs, BLAS levels 1–3, dense factorizations, and
a C ABI (`libjabr`). Neither implementation calls a host BLAS or LAPACK library.

> **New to Jabr?** Pick the guide for the language you plan to use —
> [Julia](julia/index.md), [Zig](zig/index.md), [Python](python/index.md) or
> [TypeScript/JavaScript](typescript/index.md), or the C ABI binding guides
> for [Go](go.md), [Rust](rust.md) and [C++](cpp.md). Each starts with
> installation and a first working program, then introduces one topic at a
> time.

Source code: [github.com/mohdibntarek/Jabr](https://github.com/mohdibntarek/Jabr)

## Julia

[**Julia quick start →**](julia/index.md) — install Jabr and multiply your
first pair of matrices.

Learn the core API:

- [Matrices and views](julia/matrices.md): row- and column-major types, the
  pure-Julia and Zig-backed families, zero-copy views, and packed matrices.
- [Operations and LinearAlgebra](julia/operations.md): `*`, `\`, `/`, in-place
  updates, backend and thread selection, and optional `LinearAlgebra`
  integration.
- [Dense factorizations](julia/factorizations.md): Cholesky, LDLᵀ, LU, QR and
  LQ factors, solves, and reconstruction.
- [Full Julia example](julia/examples.md): one complete runnable program.

Reference:

- [Explicit BLAS calls](julia/sugar.md): `gemm!`, `syrk!`, `trsm!`, and friends.
- [`Jabr.BLAS`](julia/blas.md): a `LinearAlgebra.BLAS`-compatible levels 1–3
  API.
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
- [Dense factorizations](zig/factorizations.md): Cholesky, LDLᵀ, LU, QR and
  LQ on strided descriptors.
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
- [Dense factorizations](python/factorizations.md): factor objects and
  NumPy/SciPy-style Cholesky, LDLᵀ, LU, QR and LQ helpers.
- [Full Python example](python/examples.md): one complete runnable program.

## TypeScript

The TypeScript/JavaScript wrapper exposes both a Julia `LinearAlgebra`-style
API and a NumPy-style API (`jabr.numpy`/`jabr.np`), over two backends chosen
when loading: the standalone WASI-compiled WebAssembly module for frontends
and any JavaScript runtime, and the native `libjabr` library through its C ABI
for backend code.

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
- [Dense factorizations](typescript/factorizations.md): Cholesky, LDLᵀ, LU,
  QR and LQ factors, solves, reconstruction and determinants.
- [Full TypeScript/JavaScript example](typescript/examples.md): one complete
  runnable program.

## C and other languages

The [C ABI](capi.md) exposes `libjabr` through `jabr.h` for C, C++, Rust,
Go, Python, TypeScript/JavaScript and any other language with a C FFI. Julia's
`Jabr.Zig` family, the Python package, the Go/Rust/C++ wrappers and the
TypeScript/JavaScript native backend use the same library underneath; the
TypeScript/JavaScript frontend uses the standalone `wasm32-wasi` build
(`zig build wasi`).

Language bindings (each supports both Julia `LinearAlgebra`-style and
NumPy-style APIs, with automatic Zig builds on any architecture):

- [Go bindings](go.md): generic `Matrix[T]` and `Workspace[T]`, BLAS levels 1–3,
  factor objects, and NumPy-style free functions (`MatMul`, `Solve`,
  `Cholesky`, `QR`, ...).
- [Rust bindings](rust.md): safe `Matrix<T>` and zero-copy views, a `Workspace`
  with BLAS and factorization objects, and NumPy-style free functions.
- [C++ bindings](cpp.md): a header-only C++17 wrapper with LinearAlgebra-style
  methods/factors and a NumPy-style `jabr::linalg` namespace.

## Reference

- [Architecture](architecture.md): repository layout, module structure, and
  how the Julia, Zig, Python, TypeScript/JavaScript, Go, Rust and C++ pieces
  fit together.
- [Kernel design](kernel-design.md): blocking, SIMD and generic scalar paths,
  threading, and compatibility notes shared by both implementations.
- [Benchmarking](benchmarking.md): methodology and interactive 1/4/8-thread
  Julia/Zig/OpenBLAS tables.

## Project notes

This repository is fully vibe coded. All implementations were written from
scratch using only permissively licensed sources and academic literature; no
copyleft or non-permissively licensed software was consulted or copied.
