# Zig quick start

The Zig library (`jabr`) provides native matrix, vector, view, and packed
types, a Julia `LinearAlgebra`-style API, BLAS-named functions, dense
factorization objects, and low-level flat-buffer kernels. It works standalone
without Julia and follows Zig conventions:

- **Explicit allocators and `io`.** `Workspace` is created with an allocator
  and `io`; matrix constructors that own memory take an allocator; factor
  constructors and `solve` take an explicit allocator; operations that need a
  temporary take one in their options. Free with the same allocator.
- **Errors, not panics.** Invalid sizes, strides and arguments return
  `jabr.Error` (`DimensionMismatch`, `InvalidArgument`, `InvalidThreadCount`,
  `OutOfMemory`, `AllocatorRequired`, `Singular`, `NotPositiveDefinite`).
- **Options structs with defaults**, so `.{}` is the common case.
- **Comptime dispatch.** Operand kinds (dense, view, packed) and layouts are
  resolved at compile time; unsupported combinations are compile errors.
- **Julia-like readability.** Constructors such as `jabr.rowMajor` and
  `jabr.colMajor` infer the element type and layout, workspace methods read
  like Julia calls (`ws.mul`, `ws.ldiv`, `ws.cholesky`), factor objects expose
  `L`/`U`/`D`/`R`/`Q`, `solve`, `ldiv`, `reconstruct` and `det`, and the
  top-level `jabr.api` module exposes the same operations (`jabr.api.mul`,
  `jabr.api.cholesky`).

The C ABI used by Julia calls the raw strided kernels and factorization
descriptors directly, so the high-level Zig ergonomics add no overhead to
Julia.

## Requirements

- **Zig 0.17+**
- **Git 2.29+** to clone the repository (it uses Git's SHA-256 object format)

## 1. Clone and build

```sh
git clone https://github.com/mohdibntarek/Jabr.git
cd Jabr/native
zig build lib          # Zig default: f32 + f64 + zig-out/include/jabr.h
zig build lib -Dtypes=all   # all scalar types (or a comma-separated tag list)
zig build test         # unit tests (ReleaseSafe by default)
zig build example      # runs native/examples/usage.zig
```

`zig build lib` creates the shared and static libraries in `zig-out/lib/` and
the C header in `zig-out/include/jabr.h`. The bare Zig build defaults to
`f32` and `f64` (language bindings request `all` by default when they build
`libjabr`); pass `-Dtypes=all` for every scalar type. `-Dtypes=` selects from
`f16`, `f32`, `f64`, `f80`,
`f128`, `c16`, `c32`, `c64`, `c80`, `c128`, or `all`. `zig build c-example`
builds and runs the C ABI example.

## 2. Try your first matrix product

```zig
const std = @import("std");
const jabr = @import("jabr");

pub fn main(init: std.process.Init) !void {
    // The workspace owns packing buffers, the worker pool and the scalar type.
    var ws = try jabr.api.Workspace(f64).initDefault(init.gpa, init.io);
    defer ws.deinit();

    const a_data = [_]f64{ 1, 2, 3, 4, 5, 6 }; // 2×3
    const b_data = [_]f64{ 1, 0, 0, 1, 1, 1 }; // 3×2
    var c_data: [4]f64 = @splat(0);             // 2×2

    // Zero-copy views; the scalar type and layout are inferred.
    const a = try jabr.rowMajor(&a_data, 2, 3);
    const b = try jabr.rowMajor(&b_data, 3, 2);
    const c = try jabr.rowMajor(&c_data, 2, 2);

    try ws.mul(c, a, b, .{});                    // C = A * B
    // try jabr.api.mul(&ws, c, a, b, .{});      // same operation, top-level
    std.debug.print("A * B = {any}\n", .{c_data});
}
```

From `native/`, `zig build example` runs the complete example in
`native/examples/usage.zig`, including views, vectors, packed matrices and
dense factorizations.

## 3. Use Jabr in another Zig project

The Zig implementation is a source module rather than a packaged dependency.
Add `native/src/jabr.zig` as a module named `jabr` in your `build.zig`; see
`native/build.zig` for a minimal example.

Compile with the LLVM backend (`.use_llvm = true` on your artifact, or
`-fllvm` on the command line), as `native/build.zig` does. Zig 0.17's
self-hosted x86_64 backend, the default for Debug builds, miscompiles parts of
the multi-threaded GEMM dispatch and can return wrong results; Release modes
already use LLVM.

## Next steps

Start with the three core guides:

1. [Matrices, vectors and views](matrices.md): scalar types, dense matrix
   types, inferred constructors, zero-copy views, vectors, and packed matrices.
2. [Operations](operations.md): `ws.mul`, `jabr.api.mul`, `lmul`, `ldiv`, rank
   updates, and the BLAS-named functions.
3. [Dense factorizations](factorizations.md): native Zig Cholesky, LDLᵀ, LU,
   QR and LQ factor objects, solves, reconstruction and determinants, plus the
   raw strided layer used by the C ABI.

When you need lower-level control:

- [Explicit BLAS calls](sugar.md): use the `Matrix`/view-based `gemm`, `syrk`,
  `trsm`, and `trmm` sugar.
- [Low-level kernels](low-level.md): `Blas3(T)`, `Blas12(T)`, the strided
  flag-level layer, and custom scalar types.
- [Full Zig example](examples.md): see every feature in one runnable file.

## License and provenance

Jabr is MIT-licensed. Both the Julia and Zig implementations were written from
scratch for Jabr; the Zig API follows Jabr's own MIT-licensed Julia/Zig API
and Julia's MIT-licensed `LinearAlgebra` conventions, and no GPL or copyleft
library was used as API inspiration or consulted for the implementation.
