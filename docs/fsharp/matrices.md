# Matrices and vectors (F#)

`Jabr.FSharp.Matrix` is a value-type wrapper around the dense row-major .NET
`Jabr.Matrix` (`double`/`f64` elements). Indices are **0-based**.

## Construction

- `Matrix(rows: int, cols: int)` creates a zero matrix.
- `Matrix(rows: double[][])` and `Matrix(values: double[,])` copy nested rows
  or a 2-D array.
- Factories: `Matrix.Zeros(rows, cols)`, `Matrix.Ones(rows, cols)`,
  `Matrix.Eye(n)`, `Matrix.OfRows(rows)`, `Matrix.OfArray2D(values)` and
  `Matrix.FromFlat(values, rows, cols)`.
- `LinearAlgebra` module aliases: `zeros`, `ones`, `eye`, `array`, `array2D`.

```fsharp
open Jabr.FSharp

let z = Matrix.Zeros(2, 3)
let id = Matrix.Eye(3)
let a = LinearAlgebra.array [| [| 1.0; 2.0; 3.0 |]; [| 4.0; 5.0; 6.0 |] |]
let b = Matrix.OfArray2D(array2D [ [ 1.0; 2.0 ]; [ 3.0; 4.0 ] ])
let flat = Matrix.FromFlat([| 1.0; 2.0; 3.0; 4.0 |], 2, 2)
```

## Access, shapes and conversion

- `m.[i, j]` reads and writes elements; `m.Flat(i)` reads one row-major slot.
- `Rows`, `Cols` and `Size` report dimensions; `Clone()` copies the data.
- `ToFlat()` returns a row-major `double[]`; `ToRows()` returns `double[][]`;
  `ToArray()` returns the underlying 2-D array; `Raw` exposes the wrapped C#
  matrix for interop.

```fsharp
let m = LinearAlgebra.array [| [| 1.0; 2.0 |]; [| 3.0; 4.0 |] |]
m.[0, 1] <- 9.0
printfn "%d x %d, first = %g" m.Rows m.Cols m.[0, 0]
let copy = m.Clone()
let flat = m.ToFlat()
```

## Transformations and reductions

- `Transpose()`, `Adjoint()`, `Conjugate()`, and properties `T` and `H`.
- `Norm()` computes the Frobenius norm; `Trace()` returns the diagonal sum.
- Operators `+`, `-`, unary `-`, `*` (matrix-matrix, matrix-vector, scalar)
  and `/` (scalar) follow Julia `LinearAlgebra` conventions.

```fsharp
let a = LinearAlgebra.array [| [| 1.0; 2.0; 3.0 |]; [| 4.0; 5.0; 6.0 |] |]
let gram = a * a.T
let x = [| 1.0; 2.0; 3.0 |]
let y = a * x
let scaled = (-a) / 2.0
printfn "norm = %g, trace = %g" gram.Norm() gram.Trace()
```

## Errors and scalar types

Invalid dimensions and native status failures raise
`Jabr.JabrException` with `Status`, `Info`, `IsSingular`,
`IsNotPositiveDefinite` and `IsNoConvergence`. The high-level F# API is double precision; other
scalar types are available through the C# binding and C ABI.

Next: [Operations and BLAS](operations.md).

Next: [Operations](operations.md).
