# Matrices and vectors (Java / JVM)

- `Matrix` is a dense row-major `double` matrix backed by native memory for
  FFM calls. Construct it with `new Matrix(rows, cols)`,
  `new Matrix(double[][])`, or `Matrix.zeros/ones/eye/array/fromFlat`.
- Access elements with `get(i, j)`/`set(i, j, value)`, inspect `rows()`,
  `cols()`, `size()`, convert with `toArray()`/`toFlat()`, copy with
  `cloneMatrix()`, transpose/adjoint/conjugate with `transpose()`, `adjoint()`,
  `conjugate()`, and compute `norm()` and `trace()`.
- `JabrException` carries `status`, `info`, `isSingular()` and
  `isNotPositiveDefinite()`; ABI statuses are `0` OK through `6` not positive
  definite.

Next: [Operations and BLAS](operations.md).
