# Zig quick start

The Zig library (`jabr`) provides native matrix, vector, view, and packed
types, a LinearAlgebra-style API, BLAS-named functions, and low-level
flat-buffer kernels. It works standalone without Julia and follows Zig
conventions: types wrap caller-owned slices, invalid input returns error
unions rather than panicking, and options structs have defaults so `.{}` is
the common case.

## Requirements

- **Zig 0.17+**
- **Git 2.29+** to clone the repository (it uses Git's SHA-256 object format)

## 1. Clone and build

```sh
git clone https://github.com/mohdibntarek/Jabr.git
cd Jabr/native
zig build lib          # builds libjabr (f32 + f64) + zig-out/include/jabr.h
zig build lib -Dtypes=all   # all scalar types (or a comma-separated tag list)
zig build test         # unit tests (ReleaseSafe by default)
zig build example      # runs native/examples/usage.zig
```

`zig build lib` creates the shared and static libraries in `zig-out/lib/` and
the C header in `zig-out/include/jabr.h`. By default only `f32` and `f64`
kernels are exported; `-Dtypes=` selects from `f16`, `f32`, `f64`, `f80`,
`f128`, `c16`, `c32`, `c64`, `c80`, `c128`, or `all`. `zig build c-example`
builds and runs the C ABI example.

## 2. Try your first matrix product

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

## 3. Use Jabr in another Zig project

The Zig implementation is a source module rather than a packaged dependency.
Add `native/src/jabr.zig` as a module named `jabr` in your `build.zig`; see
`native/build.zig` for a minimal example.

## Next steps

Start with the three core guides:

1. [Matrices, vectors and views](matrices.md): scalar types, dense matrix
   types, zero-copy views, vectors, and packed matrices.
2. [Operations](operations.md): `mul`, `lmul`, `ldiv`, rank updates, and the
   BLAS-named functions.
3. [Dense factorizations](factorizations.md): native Zig Cholesky, LDLᵀ, LU,
   QR and LQ on strided descriptors.

When you need lower-level control:

- [Explicit BLAS calls](sugar.md): use the `MatrixView`-based `gemm`, `syrk`,
  `trsm`, and `trmm` sugar.
- [Low-level kernels](low-level.md): `Blas3(T)`, `Blas12(T)`, the strided
  flag-level layer, and custom scalar types.
- [Full Zig example](examples.md): see every feature in one runnable file.
