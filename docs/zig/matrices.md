# Matrices, vectors and views

This page covers the native Zig types: scalar types, dense row-major and
column-major matrices, zero-copy views, vectors, and packed matrices. For
operations on them, see [Operations](operations.md).

## Scalar types

`jabr.Blas3(T)` instantiates the kernels and sugar for one scalar type:
`f16`, `f32`, `f64`, `f80`, `f128`, or `jabr.Complex(F)` of one of these. The
predefined instances are `jabr.f32blas`, `jabr.f64blas`, `jabr.c32blas` and
`jabr.c64blas`. `f32`/`f64` and their complex types use SIMD micro-kernels,
and the rest use the generic path. Custom scalar types that implement the
scalar protocol also work (see [Architecture](../architecture.md)).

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
