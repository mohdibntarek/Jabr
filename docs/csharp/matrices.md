# Matrices and vectors (C# / .NET)

- `Matrix` is a dense row-major `double` matrix. Construct it with
  `new Matrix(rows, cols)`, `new Matrix(double[][])`, `new Matrix(double[,])`
  or the static factories `Matrix.Zeros`, `Ones`, `Eye`, `Array` and
  `FromFlat`.
- Access elements with the indexer `m[i, j]`; inspect `Rows`, `Cols`, `Size`
  and `Flat(i)`; convert with `ToRows()`/`ToArray()`; copy with
  `CloneMatrix()`; transpose/adjoint/conjugate with `Transpose()`, `Adjoint()`
  and `Conjugate()`; compute `Norm()` and `Trace()`.
- `JabrException` carries `Status`, `Info`, `IsSingular` and
  `IsNotPositiveDefinite`. The ABI status codes run from `0` (OK) through `6`
  (not positive definite).

Next: [Operations and BLAS](operations.md).
