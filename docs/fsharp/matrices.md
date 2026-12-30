# Matrices and vectors (F#)

- `Matrix` wraps the dense row-major `Jabr.Matrix`: constructors
  `Matrix(rows, cols)`, `Matrix(rows: double[][])`, `Matrix(values: double[,])`,
  factories `Zeros`, `Ones`, `Eye`, `OfRows`, `OfArray2D`, `FromFlat`.
- Use `m.[i, j]`, `Rows`, `Cols`, `Size`, `Flat`, `ToFlat`, `ToArray`, `ToRows`,
  `Clone`, `Transpose`, `Adjoint`, `Conjugate`, `.T`, `.H`, `Norm`, `Trace`.
- Operators `+`, `-`, unary `-`, `*` (matrix, vector, scalar), `/` follow
  Julia `LinearAlgebra` conventions.
