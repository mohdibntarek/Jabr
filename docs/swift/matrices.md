# Matrices and vectors (Swift)

- `Matrix` is a value-type dense row-major `Double` matrix. Construct it with
  `Matrix(rows:cols:)`, `Matrix(_ rows: [[Double]])`,
  `Matrix(rows:cols:values:)`, `Matrix.zeros/ones/eye/array`, or
  `Matrix(flat:rows:cols:)`.
- Access elements with `m[i, j]`, use `flat(_:)`, `toRows()` and `clone()`,
  and transform with `transpose`, `adjoint`, `conjugate`, `norm()` and
  `trace()`.
- `JabrError` carries `message`, `status`, `info`, `isSingular` and
  `isNotPositiveDefinite`; ABI statuses are `0` OK through `6` not positive
  definite.
- The high-level API is double precision; other scalar types are available
  through the C ABI in `native/include/jabr.h`.

Next: [Operations and BLAS](operations.md).
