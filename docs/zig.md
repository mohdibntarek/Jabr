# Zig matrix API

The Zig module (`native/src/jabr.zig`, imported as `jabr`) has its own matrix
types and a LinearAlgebra-style API, so Zig programs get the same high-level
interface as Julia users without Julia. It follows Zig conventions:

- **No hidden allocation.** Types wrap caller-owned slices. `alloc`, `zeros`
  and `dupe` take an `std.mem.Allocator`, and `free` releases the memory.
  Operations that need a temporary take an allocator in their options and
  return `error.AllocatorRequired` when none was supplied.
- **Errors, not panics.** Invalid sizes, strides and arguments return
  `jabr.Error` (`DimensionMismatch`, `InvalidArgument`, `InvalidThreadCount`,
  `OutOfMemory`, `AllocatorRequired`).
- **Options structs** with defaults, so `.{}` is the common case.
- **Comptime dispatch.** Operand kinds (dense, view, packed) and layouts are
  resolved at compile time; unsupported combinations are compile errors.

[BLAS-3 sugar](api.md#zig) documents the older `MatrixView`-based `gemm`/`syrk`
calls. [C ABI](capi.md) covers using the library from other languages.

## Scalar types

`jabr.Blas3(T)` instantiates the kernels and sugar for one scalar type:
`f16`, `f32`, `f64`, `f80`, `f128`, or `jabr.Complex(F)` of one of these. The
predefined instances are `jabr.f32blas`, `jabr.f64blas`, `jabr.c32blas` and
`jabr.c64blas`. `f32`/`f64` and their complex types use SIMD micro-kernels,
and the rest use the generic path. Custom scalar types that implement the
scalar protocol also work (see [Architecture](architecture.md)).

```zig
const jabr = @import("jabr");
const L = jabr.f64blas; // = jabr.Blas3(f64)
var ws = try L.Workspace.initDefault(gpa, io);
defer ws.deinit();
```

The level-3 operations take a `*Workspace`, which holds packing buffers and a
worker pool and serves one call at a time. Levels 1 and 2 need none.

## Matrices

| Type | Description |
|---|---|
| `jabr.Matrix(T, layout)` / `jabr.ConstMatrix(T, layout)` | dense strided matrix over `[]T` / `[]const T` |
| `jabr.RowMajorMatrix(T)`, `jabr.ColMajorMatrix(T)` | `Matrix(T, .row_major)`, `Matrix(T, .col_major)` |
| `jabr.ConstRowMajorMatrix(T)`, `jabr.ConstColMajorMatrix(T)` | read-only variants |

Fields: `data`, `rows`, `cols` and `ld` (the row stride for row-major, the
column stride for column-major).

```zig
const M = jabr.ColMajorMatrix(f64);
const a = try M.init(&buf, 3, 4);                 // ld = rows
const b = try M.initWithLd(&buf2, 3, 4, 8);       // padded
const c = try M.zeros(gpa, 3, 3);                 // owned: c.free(gpa)
const d = try a.dupe(gpa);                        // deep copy
const s = try a.sub(1, 1, 2, 2);                  // zero-copy block, keeps ld
const r = try a.row(0);                           // strided Vector view
a.set(0, 0, 1.5);
const x = a.get(0, 0);                            // unchecked (debug-asserted)
const y = try a.at(0, 0);                         // checked
try c.copyFrom(a.transpose().sub(0, 0, 3, 3));    // copy any matrix value
```

`transpose()` returns the same storage in the opposite layout, so it is
zero-copy. `asConst()` drops mutability. `fill(v)` sets every element.

## Views

Views are zero-copy values that every operation accepts. Each one has
`get(i, j)`:

| Call | View |
|---|---|
| `a.conj()`, `a.adjoint()` | `Conj(T, layout)` (elementwise conjugate; adjoint = conjugate transpose) |
| `a.lower()`, `a.upper()`, `a.unitLower()`, `a.unitUpper()` | `Triangular(T, layout)` |
| `a.symmetric(.upper)`, `a.hermitian(.lower)` | `Symmetric(T, layout)` (one stored triangle) |

Views compose: `transpose()`, `conj()` and `adjoint()` of a view return a
view, so expressions such as `a.lower().adjoint()` and
`a.hermitian(.upper).conj()` map onto kernel flags without copying.

## Vectors

`jabr.Vector(T)` / `jabr.ConstVector(T)` have `data`, `len` and `inc`, a
signed stride with BLAS semantics: a negative `inc` walks backwards from the
end. Create them with `init(slice)`, `initStrided(slice, len, inc)`,
`alloc`/`zeros(gpa, len)`, `matrix.row(i)` or `matrix.col(j)`. They support
`get`, `set`, `fill`, `reverse()` (zero-copy) and `asConst()`. A zero `inc`
is rejected with `error.InvalidArgument`.

## Packed matrices

`jabr.PackedSymmetric(T, layout)`, `jabr.PackedHermitian(T, layout)` and
`jabr.PackedTriangular(T, layout)`, plus their `Const…` variants, store one
triangle of an `n × n` matrix in `jabr.packedLen(n) = n(n+1)/2` elements.
`.col_major` packs column by column (BLAS order) and `.row_major` row by row.

```zig
const P = jabr.PackedHermitian(jabr.ComplexF64, .col_major);
var h = try P.zeros(gpa, n, .upper);       // or P.init(slice, n, .upper)
defer h.free(gpa);
try h.packFrom(a.hermitian(.upper));       // from any matrix value with get()
const t = try jabr.PackedTriangular(f64, .row_major).initDiag(&buf, n, .lower, .unit);
const v = h.get(2, 0);                     // mirrored/conjugated as appropriate
```

`transpose()` is zero-copy (it flips layout and triangle), `conj()` and
`adjoint()` mark the value conjugated, and `set` writes the stored triangle.

## Operations

All operations live in `jabr.Blas3(T)`. Matrix arguments are `anytype`: dense
matrices, views or packed matrices in any layout. Outputs must be mutable
dense matrices or vectors.

| Function | Meaning | Options |
|---|---|---|
| `mul(&ws, c, a, b, .{})` | `C = α A B + β C` | `alpha`, `beta`, `threads`, `allocator` |
| `lmul(&ws, a, b, .{})` / `rmul(&ws, b, a, .{})` | `B = A B` / `B = B A` in place | `threads`, `allocator` |
| `ldiv(&ws, a, b, .{})` / `rdiv(&ws, b, a, .{})` | `B = A⁻¹ (α B)` / `B = (α B) A⁻¹`, `A` triangular | `alpha`, `threads` |
| `gemmt(&ws, c, a, b, .{})` | one triangle of `α op(A) op(B) + β C` | `uplo`, `alpha`, `beta`, `trans_a`, `trans_b`, `threads` |
| `mulVec(y, a, x, .{})` | `y = α A x + β y` | `alpha`, `beta`, `allocator` |
| `lmulVec(t, x)` / `ldivVec(t, x)` | `x = T x` / `x = T⁻¹ x`, `T` triangular | |
| `rankUpdate(p, x, .{})` | `P += α x xᵀ` (Hermitian: `re(α) x xᴴ`), `P` mutable packed symmetric/Hermitian | `alpha` |
| `rankUpdate2(p, x, y, .{})` | `P += α x yᵀ + α y xᵀ` (Hermitian: `α x yᴴ + conj(α) y xᴴ`), packed | `alpha` |

For dense matrices, the rank updates are `syr`/`her`/`syr2`/`her2` below.

`mul` chooses the kernel from the operand kinds, as in Julia: GEMM for dense
operands, SYMM/HEMM for symmetric/Hermitian views and packed matrices, TRMM
for triangular ones, on either side. When both factors are structured, one is
materialized; that and a triangular factor with `beta != 0` need an
`allocator`. `ldiv`/`rdiv` with a non-triangular `a` is a compile error.
Every pair of the twelve operand kinds is tested (`blas12_test.zig`).

```zig
try L.mul(&ws, c, a.asConst(), b.transpose(), .{ .alpha = 2, .threads = 4 });
try L.mul(&ws, c, h.asConst(), b, .{});                   // packed Hermitian × dense
try L.ldiv(&ws, a.asConst().unitLower(), c, .{});         // TRSM
try L.mulVec(y, a.asConst().symmetric(.lower), x, .{});   // SYMV
```

### BLAS-named functions

The same struct exposes the BLAS operations by name, with options structs.
Matrix arguments accept views where the operation allows:

| Level | Functions |
|---|---|
| 1 | `dot` (conjugating), `dotu`, `nrm2`, `asum`, `iamax` (0-based `?usize`), `axpy`, `axpby`, `scal`, `copy`, `swap`, `rot` |
| 2 | `gemv` (`GemvOptions`: `alpha`, `beta`, `trans`), `symv`/`hemv` (`SymvOptions`: `uplo`, `alpha`, `beta`), `trmv`/`trsv` (`TrmvOptions`: `uplo`, `trans`, `diag`), `ger`/`geru`/`gerc`, `syr`/`her`/`syr2`/`her2` (`SyrOptions`: `uplo`, `alpha`) |
| 3 | `gemm`, `syrk`, `syr2k`, `herk`, `her2k`, `symm`, `hemm`, `trmm`, `trsm`, `gemmt` (see [BLAS-3 sugar](api.md#zig)) |

The raw level-1/2 kernels, including band storage and `rotg`/`rotm`/`rotmg`,
are in `jabr.Blas12(T)`, re-exported through `Blas3(T)`; see
[BLAS-1/2 kernels](blas12.md).

## Example

`native/examples/usage.zig` (run with `zig build example`) walks through the
API; it is reproduced on the [overview page](index.md#zig).
