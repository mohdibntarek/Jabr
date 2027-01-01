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
var ws = try jabr.api.Workspace(f64).initDefault(gpa, io);
defer ws.deinit();
```

`jabr.api.Workspace(f64)` is the same type as `jabr.f64blas.Workspace`. The
workspace holds packing buffers and the worker pool; it serves one call at a
time. Factorization constructors and allocating solves take their own explicit
allocator (see [Dense factorizations](factorizations.md)). Its methods are
covered in [Operations](operations.md).

## Matrices

| Type | Description |
|---|---|
| `jabr.Matrix(T, layout)` / `jabr.ConstMatrix(T, layout)` | dense strided matrix over `[]T` / `[]const T` |
| `jabr.RowMajorMatrix(T)`, `jabr.ColMajorMatrix(T)` | `Matrix(T, .row_major)`, `Matrix(T, .col_major)` |
| `jabr.ConstRowMajorMatrix(T)`, `jabr.ConstColMajorMatrix(T)` | read-only variants |

Fields: `data`, `rows`, `cols` and `ld`. The logical dimensions are `rows` and
`cols`; the **leading dimension** `ld` is the physical stride between rows
(row-major) or between columns (column-major).

The inferred constructors `jabr.rowMajor`, `jabr.colMajor`,
`jabr.rowMajorWithLd`, `jabr.colMajorWithLd` take a slice or array and return
a zero-copy matrix whose element type and mutability come from the buffer:

```zig
var buf = [_]f64{ 1, 2, 3, 4, 5, 6 };
const a = try jabr.rowMajor(&buf, 2, 3);        // RowMajorMatrix(f64)
const b = try jabr.colMajor(&buf, 2, 3);        // ColMajorMatrix(f64)
const ro = try jabr.rowMajor(@as([]const f64, &buf), 2, 3); // ConstRowMajorMatrix
```

## Leading dimension (`ld`) and padded storage

`ld` is not always equal to `cols` or `rows`. When it is larger, the matrix
uses **padded storage**: the gap between consecutive rows (row-major) or
columns (column-major) is padding that belongs to the buffer but not to the
logical matrix. This is useful for aligned rows/columns, wrapping external
BLAS/LAPACK-style buffers, and submatrices of a larger buffer without
copying.

With 0-based logical indices `(i, j)`, element `(i, j)` lives at:

- row-major: `data[i * ld + j]`, with `ld >= cols`;
- column-major: `data[j * ld + i]`, with `ld >= rows`.

The constructors default to tightly packed storage (`ld = cols` for row-major,
`ld = rows` for column-major). `rowMajorWithLd` and `colMajorWithLd` (or the
explicit `Matrix.initWithLd` / `ConstMatrix.initWithLd` methods) supply `ld`
directly:

```zig
// Row-major 2x3 with ld=4: one padding slot between rows.
// Row 0 is data[0..3] (values 1,2,3; slot 3 is padding),
// row 1 is data[4..7] (values 4,5,6).
var padded_buf = [_]f64{ 1, 2, 3, 99, 4, 5, 6 };
const p = try jabr.rowMajorWithLd(&padded_buf, 2, 3, 4);
// p.ld == 4; p.get(1, 0) == 4 (index 1*4 + 0 == 4).

// Column-major 2x3 with ld=3: one padding slot between columns.
// Column 0 occupies data[0..3] (values 1,4; slot 2 is padding),
// column 1 starts at data[3], column 2 at data[6].
var col_buf = [_]f64{ 1, 4, 99, 2, 5, 99, 3, 6 };
const q = try jabr.colMajorWithLd(&col_buf, 2, 3, 3);
// q.ld == 3; q.get(1, 2) == 6 (index 2*3 + 1 == 7).
```

The padding slots are not part of the matrix: `rows` and `cols` bound them,
`get`/`set` and the BLAS kernels only touch logical entries, while `ld` is
used to step from one row/column to the next. The required buffer span is:

```text
row-major:     (rows - 1) * ld + cols
column-major:  (cols - 1) * ld + rows
```

(or `0` when `rows == 0` or `cols == 0`). Construction returns
`error.DimensionMismatch` when `ld < cols`/`ld < rows` or when the buffer is
shorter than that span. `jabr.matrix.requiredLen(rows, cols, ld, layout)`
computes the required span directly.

Operations preserve the leading dimension where they can:

- `a.sub(r0, c0, rows, cols)` returns a zero-copy submatrix with the same
  `ld` and an adjusted start pointer.
- `a.transpose()` returns the same buffer with the opposite layout and the
  same `ld` (a row-major stride becomes a column-major stride).
- `a.dupe(allocator)` / `alloc` / `zeros` allocate tightly packed matrices
  with default `ld`; use `initWithLd`, `rowMajorWithLd` or `colMajorWithLd` to
  wrap padded storage.

The explicit types remain available, and `MatrixView(T)` / `ConstMatrixView(T)`
are aliases of `RowMajorMatrix(T)` / `ConstRowMajorMatrix(T)`:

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
try c.copyFrom(try a.transpose().sub(0, 0, 3, 3)); // copy any matrix value
```

`transpose()` returns the same storage in the opposite layout, so it is
zero-copy. `asConst()` drops mutability. `fill(v)` sets every element. Inputs
to the sugar accept mutable or const matrices directly, so `asConst()` is only
needed when you explicitly want a read-only value.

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
end. Create them with `jabr.vector(&buf)` (inferred type/mutability),
`init(slice)`, `initStrided(slice, len, inc)`, `alloc`/`zeros(gpa, len)`,
`matrix.row(i)` or `matrix.col(j)`. They support `get`, `set`, `fill`,
`reverse()` (zero-copy) and `asConst()`. A zero `inc` is rejected with
`error.InvalidArgument`.

```zig
var x = [_]f64{ 1, 2, 3 };
const v = jabr.vector(&x);
const ro = jabr.vector(@as([]const f64, &x));
```

## Packed matrices

`jabr.PackedSymmetric(T, layout)`, `jabr.PackedHermitian(T, layout)` and
`jabr.PackedTriangular(T, layout)`, plus their `Const…` variants, store one
triangle of an `n × n` matrix in `n(n+1)/2` elements (`try jabr.packedLen(n)`,
which returns `error.DimensionMismatch` when that overflows `usize`, as it can
on wasm32).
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
Packed symmetric/Hermitian matrices are also accepted directly by the dense
factorizations (`ws.cholesky(allocator, p, .{})`, `ws.ldlt(allocator, p, .{})`).
