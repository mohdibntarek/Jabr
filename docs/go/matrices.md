# Matrices, vectors and layouts

The Go wrapper exposes one dense matrix type, `Matrix[T]`, generic over the
supported scalar types. Matrices can be row- or column-major and may have a
padded leading dimension; constructors that wrap a slice are zero-copy.

## Matrix representation

`Matrix[T]` is a strided dense matrix with exported fields:

| Field | Meaning |
|---|---|
| `Data []T` | Backing slice. |
| `Rows`, `Cols int` | Logical dimensions. |
| `Ld int` | Leading dimension (row stride for row-major, column stride for column-major). |
| `Layout Layout` | `RowMajorLayout` (`0`) or `ColMajorLayout` (`1`). |

Element `(i, j)` is `Data[i*Ld + j]` for row-major matrices and
`Data[j*Ld + i]` for column-major matrices. All row and column indices are
**0-based**.

```go
m := &jabr.Matrix[float64]{Data: []float64{1, 2, 3, 4}, Rows: 2, Cols: 2, Ld: 2, Layout: jabr.RowMajorLayout}
fmt.Println(m.At(1, 0)) // 3
```

The exported fields make it possible to inspect or exchange buffers with
other Go code. Constructors validate and normalize the fields for common use.

## Constructors and zero-copy wrapping

| Function | Behavior |
|---|---|
| `NewMatrix[T](rows, cols)` | Allocate a zeroed row-major matrix. |
| `NewMatrixLayout[T](rows, cols, layout)` | Allocate a zeroed matrix with the chosen layout. |
| `NewMatrixFromSlice[T](data, rows, cols)` | Copy a flat slice into a tightly packed row-major matrix. |
| `WrapMatrix[T](data, rows, cols, ld, layout)` | Wrap caller-owned storage without copying, validating the shape and leading dimension. |
| `RowMajor[T](data, rows, cols, ld)` | Shorthand for `WrapMatrix(..., RowMajorLayout)`. |
| `ColMajor[T](data, rows, cols, ld)` | Shorthand for `WrapMatrix(..., ColMajorLayout)`. |
| `IdentityMatrix[T](n)` | Allocate the `n × n` row-major identity matrix. |

`NewMatrix` and `NewMatrixLayout` panic on negative dimensions or an invalid
layout. `NewMatrixFromSlice`, `WrapMatrix`, `RowMajor` and `ColMajor` return
`*jabr.Error` with `StatusInvalidArgument` when lengths or dimensions do not
match.

A row-major wrapped matrix needs
`(rows-1)*ld + cols` elements; a column-major matrix needs
`(cols-1)*ld + rows`; `ld` must be at least `cols` for row-major and at least
`rows` for column-major. Extra slots between rows or columns are padding and
are not part of the logical matrix:

```go
// Row-major 2x3 matrix with ld = 4: one padding slot at the end of each row.
buf := []float64{
    1, 2, 3, 0, // row 0, index 3 is padding
    4, 5, 6,    // row 1
}
m, err := jabr.RowMajor(buf, 2, 3, 4)
if err != nil {
    panic(err)
}
fmt.Println(m.At(1, 0)) // 4
m.Set(1, 0, 9)
fmt.Println(buf[4])     // 9: same backing slice
```

```go
// Column-major 2x3 matrix with ld = 3 (one padding slot per column).
cbuf := []float64{
    1, 4, 0, // column 0, index 2 is padding
    2, 5, 0, // column 1
    3, 6, 0, // column 2
}
m, _ := jabr.ColMajor(cbuf, 2, 3, 3)
fmt.Println(m.At(1, 2)) // 6
```

## Element access, copies and transposes

- `m.Shape()` returns `(rows, cols)`.
- `m.At(i, j)` reads an element; `m.Set(i, j, v)` writes one. Both panic when
  the index is out of bounds.
- `m.Clone()` returns a tightly packed row-major copy with copied storage.
- `m.Transpose()` returns a **zero-copy transposed view** of the same storage
  with rows and columns swapped and the layout flipped. Writing through the
  view writes the original matrix.
- `m.Conjugate()` returns a row-major copy with every element conjugated (for
  real types it is a copy).
- `m.Adjoint()` returns a new row-major conjugate-transpose matrix.

```go
A, _ := jabr.NewMatrixFromSlice([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
AT := A.Transpose()         // 3x2 view over the same data
fmt.Println(AT.At(2, 1))    // 6
AT.Set(2, 1, 60)
fmt.Println(A.At(1, 2))     // 60
copyA := A.Clone()          // independent row-major copy
```

Because `Transpose` keeps the original memory, a transposed matrix can be
passed directly to workspace operations and BLAS methods without copying.

## Complex scalars

`Matrix[complex64]` and `Matrix[complex128]` use Go's built-in complex types.
`Transpose` remains a plain transpose; use `Adjoint` for the conjugate
transpose. `OpT`, `OpJ` and `OpC` select plain transpose, conjugation and
conjugate transpose for BLAS operands.

Go's real and imaginary parts are accessed with `real(v)` and `imag(v)`.
Conjugating a matrix copies it; `Adjoint` also reorders the elements into a
row-major matrix.

## Vectors

Vectors are ordinary contiguous Go slices (`[]T`) with stride 1. Workspace
methods and NumPy-style functions accept `[]T` directly for vector operands:

```go
x := []float64{1, 2, 3}
y := []float64{4, 5, 6}
dot, _ := ws.Dot(x, y)       // 32
norm, _ := ws.Nrm2(x)        // 3.7416573867739413
sol, _ := ws.SolveVec(A, x)  // solve A * z = x
```

The wrapper creates C `jabr_vector` descriptors with stride 1 from the slice.
For strided or negative-stride vectors, band storage and packed triangular or
symmetric storage, use the packed/band slice arguments of the BLAS methods or
the [C ABI](../capi.md) directly; the high-level `Matrix[T]` type is always a
dense matrix.

## Structured and packed storage

The Go wrapper represents structured and packed operands as explicit options
and flat slice arguments where the BLAS API requires them:

- Symmetric and Hermitian operations take `Lower`, `Hermitian` and `ConjA`
  options instead of a wrapper type.
- `Spmv`, `Spr`, `Spr2`, `Spmm`, `Tpmv`, `Tpsv`, `Tpmm` and `Tpsm` accept
  column-packed triangles in a flat `[]T` plus the dimension `n`.
- `Gbmv`, `Sbmv`, `Tbmv` and `Tbsv` accept band storage in a `Matrix[T]`
  plus the bandwidth `k` or `(kl, ku)`.

The [C ABI reference](../capi.md#conventions) documents the packed and band
layouts and the triangle conventions. For views, packed matrices and the full
strided kernel surface, call `libjabr`'s C ABI directly.

## Scalar types

| Go type | C ABI tag | Notes |
|---|---|---|
| `float32` | `f32` | 4-byte real. |
| `float64` | `f64` | 8-byte real. |
| `complex64` | `c32` | Two adjacent `float32` values. |
| `complex128` | `c64` | Two adjacent `float64` values. |

Use `jabr.HasType(tag)` or `jabr.AvailableTags()` to check which kernels the
loaded `libjabr` provides. Creating a workspace for an uncompiled type returns
a descriptive `*jabr.Error`.
