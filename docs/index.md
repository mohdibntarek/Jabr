# Jabr documentation

> **This repository is fully vibe coded.** All implementations were written from scratch using only permissively licensed sources and academic literature; no copyleft or non-permissively licensed software was consulted or copied.

**Jabr** is a dependency-free matrix algebra library implemented independently
in Julia and Zig. It provides row-major and column-major matrix types,
structured and packed matrices, a LinearAlgebra-style API, BLAS levels 1–3,
and a C ABI (`libjabr`). Neither implementation calls a host BLAS or LAPACK.

Source code: [github.com/mohdibntarek/Jabr](https://github.com/mohdibntarek/Jabr)

## Choose your language

Each guide is separate and self-contained, ordered from a first working
example to the lower-level reference.

### Julia

[**Julia quick start →**](julia/index.md)

Install the package, build your first matrix product, and try a triangular
solve.

- [Matrices and views](julia/matrices.md): row- and column-major types, the
  Julia and Zig-backed families, element types, structured views, and packed
  matrices.
- [Operations and LinearAlgebra](julia/operations.md): `*`, `\`, `/`, in-place
  updates, backend/thread selection, and optional `LinearAlgebra` integration.
- [Dense factorizations](julia/factorizations.md): Cholesky, LDLᵀ, LU, QR and
  LQ factors, accessors, solves, reconstruction and determinants.
- [Explicit BLAS calls](julia/sugar.md): `gemm!`, `syrk!`, `trsm!`, and friends
  with keyword options.
- [`Jabr.BLAS` reference](julia/blas.md): a drop-in for
  `LinearAlgebra.BLAS`, levels 1–3.
- [Low-level kernels](julia/low-level.md): `Jabr.JuliaBlas3` and
  `Jabr.JuliaBlas12` on flat buffers and BLAS storage schemes.
- [Full Julia example](julia/examples.md): the complete runnable example.

### Zig

[**Zig quick start →**](zig/index.md)

Build `libjabr`, run the tests and example, and create your first matrix
product.

- [Matrices, vectors and views](zig/matrices.md): scalar types, dense matrix
  types, zero-copy views, vectors, and packed matrices.
- [Operations](zig/operations.md): `mul`, `ldiv`, `mulVec`, rank updates, and
  the BLAS-named functions.
- [Dense factorizations](zig/factorizations.md): generic Zig Cholesky, LDLᵀ,
  LU, QR and LQ on strided descriptors, with 0/1-based pivot arrays.
- [Explicit BLAS calls](zig/sugar.md): the `MatrixView`-based `gemm`, `syrk`,
  `trsm`, and `trmm` sugar.
- [Low-level kernels](zig/low-level.md): `Blas3(T)`, `Blas12(T)`, the strided
  flag-level layer, and the custom scalar protocol.
- [Full Zig example](zig/examples.md): the complete runnable example.

### C and other languages

The [C ABI](capi.md) exposes `libjabr` through `jabr.h` for C, C++, Rust,
Python, and any other language with a C FFI. Julia's `Jabr.Zig` family uses
the same library underneath.

## What is in Jabr?

- **Two independent implementations** of BLAS levels 1–3, in pure Julia and
  pure Zig. No host BLAS/LAPACK library is called.
- **Matrix types** for row-major and column-major storage, with the layout as
  a type/comptime parameter so mixing layouts needs no copies.
- **Structured operands**: triangular, symmetric, and Hermitian views and
  packed storage for all three.
- **Familiar APIs**: `*`, `\`, `/`, `mul!`, `lmul!`, `ldiv!`, and `rdiv!` in
  Julia; `mul`, `ldiv`, `mulVec`, and BLAS-named functions in Zig.
- **Dense factorizations**: Cholesky, LDLᵀ (Bunch–Kaufman), LU, QR (including
  column pivoting) and LQ with solves and reconstruction in both backends.
- **Optional `LinearAlgebra` integration** in Julia and a full `Jabr.BLAS`
  drop-in.
- **Tests and benchmarks** covering real and complex types, multiple thread
  counts, and comparisons against OpenBLAS and other permissively licensed
  libraries.

## Project reference

- [Architecture](architecture.md): repository layout, module structure, and
  how the Julia and Zig pieces fit together.
- [Kernel design](kernel-design.md): blocking, SIMD and generic scalar paths,
  threading, and compatibility notes shared by both implementations.
- [Benchmarking](benchmarking.md): methodology and interactive 1/4/8-thread
  Julia/Zig/OpenBLAS tables.
