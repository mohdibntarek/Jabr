# Matrices and vectors (Mojo)

## Matrix type

`jabr.Matrix` is a dense row-major `Float64` matrix with public fields:

- `rows`, `cols`: dimensions; `size()` returns `rows * cols`.
- `data: List[Float64]`: row-major storage.
- `get(i, j)`/`set(i, j, value)`, indexing `m[i, j]`, and `flat(i)`.
- `copy()`, `transpose()`, `adjoint()`, `conjugate()`, `norm()` and
  `trace()`.

```mojo
from jabr import Matrix, array, zeros, ones, eye, from_flat

var z = zeros(2, 3)
var o = ones(2, 2)
var id = eye(3)
var a = array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
var flat = from_flat(List[Float64]([1.0, 2.0, 3.0, 4.0]), 2, 2)

print(a.rows, a.cols, a[0, 1])
a[0, 1] = 9.0
var t = a.transpose()
print(t, a.norm(), a.trace())
```

## Constructors and helpers

| Function | Meaning |
|---|---|
| `zeros(rows, cols)` | zero-filled matrix |
| `ones(rows, cols)` | all-ones matrix |
| `eye(n)` | identity matrix |
| `array(nested)` | matrix from nested row lists |
| `from_flat(values, rows, cols)` | matrix from row-major flat values |
| `Matrix(rows, cols[, values])` | direct constructor |

## Library information

Module functions: `load()`, `jabr_version()`, `jabr_has_type(tag)`,
`jabr_scalar_size(tag)` and `jabr_scalar_align(tag)`. Scalar types other than
`f64` are available through the C ABI in `native/include/jabr.h`.

## Errors

Invalid dimensions or native status failures raise Mojo `Error` with a clear
operation/status message.

Next: [Operations and BLAS](operations.md).

Next: [Operations](operations.md).
