# Zig quick start

The Zig library (`jabr`, imported from `native/src/jabr.zig`) provides native
matrix, vector, view, and packed types, a LinearAlgebra-style API, BLAS-named
functions, and low-level flat-buffer kernels. It works standalone without
Julia and follows Zig conventions:

- **No hidden allocation.** Types wrap caller-owned slices. `alloc`, `zeros`
  and `dupe` take an `std.mem.Allocator`, and `free` releases the memory.
  Operations that need a temporary take an allocator in their options and
  return `error.AllocatorRequired` when none was supplied.
- **Errors, not panics.** Invalid sizes, strides and arguments return
  `jabr.Error` (`DimensionMismatch`, `InvalidArgument`, `InvalidThreadCount`,
  `OutOfMemory`, `AllocatorRequired`).
- **Options structs with defaults**, so `.{}` is the common case.
- **Comptime dispatch.** Operand kinds (dense, view, packed) and layouts are
  resolved at compile time; unsupported combinations are compile errors.

## Requirements

- **Zig 0.17+**
- **Git 2.29+** to clone the repository (it uses Git's SHA-256 object format)

## Build and test from a clone

```sh
git clone https://github.com/mohdibntarek/Jabr.git
cd Jabr/native
zig build lib          # builds libjabr + zig-out/include/jabr.h
zig build test         # unit tests (ReleaseSafe by default)
zig build example      # runs native/examples/usage.zig
```

`zig build lib` creates the shared and static libraries in `zig-out/lib/` and
the C header in `zig-out/include/jabr.h`. `zig build c-example` builds and
runs the C ABI example.

## Use Jabr in another Zig project

The Zig implementation is a source module rather than a packaged dependency.
Add `native/src/jabr.zig` as a module named `jabr` in your `build.zig`; see
`native/build.zig` for a minimal example.

## First program

```zig
const std = @import("std");
const jabr = @import("jabr");

pub fn main(init: std.process.Init) !void {
    const B3 = jabr.f64blas;
    var ws = try B3.Workspace.initDefault(init.gpa, init.io);
    defer ws.deinit();

    const a_data = [_]f64{ 1, 2, 3, 4, 5, 6 }; // 2×3
    const b_data = [_]f64{ 1, 0, 0, 1, 1, 1 }; // 3×2
    var c: [4]f64 = @splat(0);                 // 2×2

    const a = try jabr.ConstMatrixView(f64).init(&a_data, 2, 3);
    const b = try jabr.ConstMatrixView(f64).init(&b_data, 3, 2);
    const c_view = try jabr.MatrixView(f64).init(&c, 2, 2);

    try B3.gemm(&ws, c_view, a, b, .{});
    std.debug.print("A * B = {any}\n", .{c});
}
```

From `native/`, `zig build example` runs the complete example in
`native/examples/usage.zig`.

## What to read next

1. [Matrices, vectors and views](matrices.md): scalar types, dense matrix
   types, zero-copy views, vectors, and packed matrices.
2. [Operations](operations.md): `mul`, `lmul`, `ldiv`, rank updates, and the
   BLAS-named functions.
3. [Dense factorizations](factorizations.md): native Zig Cholesky, LDLᵀ, LU,
   QR and LQ on strided descriptors, generic scalars and 0/1-based pivot arrays.
4. [Explicit BLAS calls](sugar.md): use the `MatrixView`-based `gemm`, `syrk`,
   `trsm`, and `trmm` sugar.
5. [Low-level kernels](low-level.md): `Blas3(T)`, `Blas12(T)`, the strided
   flag-level layer, and custom scalar types.
6. [Full Zig example](examples.md): see every feature in one runnable file.
