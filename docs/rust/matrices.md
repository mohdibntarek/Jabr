# Matrices, views and vectors

The Rust wrapper has one owned dense matrix type, `Matrix<T>`, plus borrowed
row- or column-major `MatrixView<'a, T>` and `MatrixViewMut<'a, T>` views.
Owned matrices are always contiguous and row-major; views can be strided and
can use either layout. All indices are **0-based**.

## Owned matrices (`Matrix<T>`)

`Matrix<T>` stores a `Vec<T>` and is generic over `T: Scalar`. It is `Clone`
and `Debug`, and indexing with `m[(i, j)]` / `m[(i, j)] = value` gives direct
access to the row-major buffer.

| Method | Behavior |
|---|---|
| `Matrix::zeros(rows, cols)` | Allocate a zero matrix. |
| `Matrix::from_vec(data, rows, cols)` | Take ownership of `data`; returns `InvalidArgument` when `data.len() != rows * cols`. |
| `Matrix::from_slice(data, rows, cols)` | Copy a slice into a row-major matrix, with the same length check. |
| `Matrix::identity(n)` | Allocate the `n × n` identity matrix. |
| `rows()`, `cols()`, `shape()` | Dimensions as `usize` or `(usize, usize)`. |
| `data()`, `data_mut()`, `as_slice()`, `as_mut_slice()` | Borrow the contiguous row-major storage. |
| `get(i, j) -> Option<T>` | Checked element read (`None` when out of bounds). |
| `at(i, j) -> T` | Element read; panics on out-of-bounds indices. |
| `set(i, j, value)` | Element write; panics on out-of-bounds indices. |
| `as_view()`, `as_view_mut()` | Borrow the matrix as a row-major `MatrixView` / `MatrixViewMut`. |
| `transpose()`, `conjugate()`, `adjoint()` | Return row-major copies of the transpose, elementwise conjugate and conjugate transpose. |

```rust
use jabr::Matrix;

let a = Matrix::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)?;
assert_eq!(a.shape(), (2, 3));
assert_eq!(a.get(1, 2), Some(6.0));
assert_eq!(a.at(0, 1), 2.0);
assert_eq!(a[(1, 0)], 4.0);

let mut copy = a.clone();
copy.set(0, 0, 9.0);
assert_eq!(copy.at(0, 0), 9.0);
assert_eq!(a.at(0, 0), 1.0);

let at = a.transpose(); // row-major 3x2 copy
assert_eq!((at.rows(), at.cols()), (3, 2));
assert_eq!(at.at(2, 1), 6.0);
```

`transpose()`, `conjugate()` and `adjoint()` return copies because an owned
`Matrix<T>` is always tightly packed row-major. For zero-copy transposed or
column-major operands, build a `MatrixView` over the same storage and pass the
view to a workspace method instead.

## Zero-copy views

`MatrixView<'a, T>` and `MatrixViewMut<'a, T>` borrow a slice and add
dimensions, leading dimension (`ld`) and a `Layout`:

| Constructor | Behavior |
|---|---|
| `MatrixView::new(data, rows, cols, ld, layout)` | Validate and wrap a slice with explicit leading dimension and layout. |
| `MatrixView::from_row_major(data, rows, cols)` | Wrap a contiguous row-major slice (`ld = cols.max(1)`). |
| `MatrixView::from_col_major(data, rows, cols)` | Wrap a contiguous column-major slice (`ld = rows.max(1)`). |
| `MatrixViewMut::new/from_row_major/from_col_major` | Mutable counterparts over `&mut [T]`. |

`Layout` has `RowMajor` and `ColMajor` variants. `Op` has `N`, `T`, `J` and `C`
for BLAS operand transformations. `validate_view` requires enough storage for
the strided span: `(rows-1)*ld + cols` for row-major or
`(cols-1)*ld + rows` for column-major. Invalid dimensions or short slices
return `Error` with `Status::InvalidArgument`.

Views expose `rows()` and `cols()`. Element access is through the borrowed
slice or the workspace operations; views implement `AsMatrixRef<T>` and
`AsMatrixMut<T>`, as do `Matrix<T>`, `&Matrix<T>` and `&mut Matrix<T>`, so all
generic workspace methods accept either owned matrices or borrowed views:

```rust
use jabr::{Layout, MatrixView, Workspace};

let data = [1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 6.0];
let padded = MatrixView::new(&data, 2, 3, 4, Layout::RowMajor)?; // one padding slot per row
let ws = Workspace::<f64>::new_default()?;
let product = ws.mul(padded, &MatrixView::from_row_major(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3, 2)?)?;
assert_eq!(product.at(0, 0), 4.0);

// Column-major view over a transposed layout.
let col = MatrixView::from_col_major(&[1.0, 4.0, 2.0, 5.0, 3.0, 6.0], 2, 3)?;
assert_eq!(col.cols(), 3);
```

Mutating through a `MatrixViewMut` (for example in `gemm` outputs or `trsm`)
updates the underlying slice in place. A view never copies or allocates.

## Vectors

Vectors are ordinary contiguous slices (`&[T]`) for inputs and mutable slices
(`&mut [T]`) for outputs. Workspace methods such as `dotu`, `nrm2`, `axpy`,
`gemv` and `solve_vec` accept slices directly; `daxpy` style outputs are
written in place into the mutable slice. There is no separate vector struct.

```rust
let x = [1.0, 2.0, 3.0];
let mut y = [4.0, 5.0, 6.0];
let d = ws.dotu(&x, &y)?;
assert_eq!(d, 32.0);
ws.axpy(2.0, &x, &mut y)?;
assert_eq!(y, [6.0, 9.0, 12.0]);
assert_eq!(ws.nrm2(&x)?, 3.7416573867739413);
```

For zero-copy strided vectors (including negative strides), band storage and
packed triangular/symmetric matrices, pass flat slices with explicit
leading/packing descriptors to the BLAS methods or use the [C ABI](../capi.md)
directly. The high-level API accepts contiguous slices and dense matrices.

## Complex scalars

`Complex32` and `Complex64` are C-ABI-compatible structs (`#[repr(C)]`) with
two adjacent real fields:

```rust
use jabr::{Complex64, Matrix};

let a = Matrix::from_vec(
    vec![Complex64::new(2.0, 0.0), Complex64::new(1.0, 1.0),
         Complex64::new(1.0, -1.0), Complex64::new(3.0, 0.0)],
    2, 2,
)?;
let h = a.adjoint(); // conjugate transpose
assert_eq!(h.at(0, 1), Complex64::new(1.0, -1.0));
assert_eq!(Complex64::new(1.0, 1.0).conj(), Complex64::new(1.0, -1.0));
```

`Complex64::new`, `conj`, `norm`, `norm_sqr`, arithmetic operators and
`From<f64>` are provided; `Complex32` mirrors them for `f32`. `RealScalar`
defines `zero`, `one`, `from_f64` and `to_f64` for `f32` and `f64`, and the
`Scalar` trait ties real scalars to their complex companions.

## Structured and packed storage

The Rust high-level API uses flat slices plus option structs for structured
and packed BLAS calls:

- Symmetric/Hermitian operations select the triangle through `lower`,
  `hermitian` and `conj_a` fields in the option structs.
- Packed level-2/level-3 methods (`spmv`, `spr`, `spr2`, `spmm`, `tpmv`,
  `tpsv`, `tpmm`, `tpsm`) take a column-packed `&[T]`/`&mut [T]` triangle and
  the dimension `n`; the slice must be at least `n*(n+1)/2` elements long.
- Band methods (`gbmv`, `sbmv`, `tbmv`, `tbsv`) take a matrix or view in band
  storage plus the bandwidth (`k` or `kl, ku`).

See the [C ABI conventions](../capi.md#conventions) for the exact packed and
band layouts. Factorizations use dense matrices or views; structured factors
can be driven through the same underlying kernels if needed by converting to a
dense matrix first.

## Scalar types and availability

| Rust type | C ABI tag | Notes |
|---|---|---|
| `f32` | `f32` | 4-byte real. |
| `f64` | `f64` | 8-byte real. |
| `Complex32` | `c32` | `#[repr(C)]` two `f32` fields. |
| `Complex64` | `c64` | `#[repr(C)]` two `f64` fields. |

A scalar type must be compiled into `libjabr` before a `Workspace<T>` can be
created. Use `jabr::has_type(tag)` or `jabr::available_tags()` to inspect the
loaded library; missing types return a descriptive `Error`, and the message
explains how to rebuild with `-Dtypes=all`.
