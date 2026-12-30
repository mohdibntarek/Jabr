# Jabr documentation

**Jabr** is a self-contained matrix algebra library implemented independently
in Julia and Zig. It provides row- and column-major matrix types, structured
and packed matrices, dense factorizations, BLAS levels 1–3, and a C ABI
(`libjabr`). Neither implementation calls a host BLAS or LAPACK library.

> **New to Jabr?** Pick the guide for the language you plan to use —
> [Julia](julia/index.md), [Zig](zig/index.md) or [Python](python/index.md).
> Each starts with installation and a first working program, then introduces
> one topic at a time.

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

## C and other languages

The [C ABI](capi.md) exposes `libjabr` through `jabr.h` for C, C++, Rust, and
any other language with a C FFI. Julia's `Jabr.Zig` family and the Python
package use the same library underneath.

## Reference

- [Architecture](architecture.md): repository layout, module structure, and
  how the Julia, Zig and Python pieces fit together.
- [Kernel design](kernel-design.md): blocking, SIMD and generic scalar paths,
  threading, and compatibility notes shared by both implementations.
- [Benchmarking](benchmarking.md): methodology and interactive 1/4/8-thread
  Julia/Zig/OpenBLAS tables.

## Project notes

This repository is fully vibe coded. All implementations were written from
scratch using only permissively licensed sources and academic literature; no
copyleft or non-permissively licensed software was consulted or copied.
