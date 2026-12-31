# Matrices and vectors (C# / .NET)

`Jabr.Matrix` is a dense row-major `double` (`f64`) matrix. All row and
column indices are **0-based**.

## Construction

```csharp
using Jabr;

var zeros = new Matrix(2, 3);
var ones = Matrix.Ones(2, 2);
var id = Matrix.Eye(3);
var a = new Matrix(new[] { new[] { 1.0, 2.0, 3.0 }, new[] { 4.0, 5.0, 6.0 } });
var b = new Matrix(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 } });
var c = Matrix.Zeros(2, 2);
var d = Matrix.Array(new[] { new[] { 1.0, 2.0 }, new[] { 3.0, 4.0 } });
var flat = Matrix.FromFlat(new[] { 1.0, 2.0, 3.0, 4.0 }, 2, 2);
```

Factories: `Matrix.Zeros`, `Ones`, `Eye`, `Array`, `FromFlat`; constructors
accept `rows, cols`, jagged `double[][]`, or rectangular `double[,]` arrays.

## Access, shapes and conversion

- Index with `m[i, j]` (`get`/`set` semantics); invalid indices throw.
- `Rows`, `Cols`, `Size`, `Flat(i)` inspect dimensions and row-major storage.
- `ToArray()` returns a rectangular `double[,]`; `ToRows()` returns jagged
  rows; `ToFlat()` returns a row-major `double[]`.
- `CloneMatrix()` copies storage; `ToString()` formats the matrix for
  diagnostics.

```csharp
var m = Matrix.Array(new[] { new[] { 1.0, 2.0 }, new[] { 3.0, 4.0 } });
m[0, 1] = 9.0;
Console.WriteLine($"{m.Rows}x{m.Cols}, first={m[0, 0]}, flat={m.Flat(3)}");
var copy = m.CloneMatrix();
var rows = m.ToRows();
var array2d = m.ToArray();
```

## Transformations and reductions

`Transpose()`, `Adjoint()` and `Conjugate()` return new matrices;
`Norm()` computes the Frobenius norm and `Trace()` returns the diagonal sum.

```csharp
var gram = Matrix.Array(new[] { new[] { 1.0, 2.0, 3.0 }, new[] { 4.0, 5.0, 6.0 } });
var t = gram.Transpose();
Console.WriteLine($"t={t.Rows}x{t.Cols}, norm={gram.Norm():F6}, trace={gram.Trace()}");
```

## Errors and scalar types

`JabrException` carries `Status`, `Info`, `IsSingular`,
`IsNotPositiveDefinite` and `IsNoConvergence`. ABI status codes run from `0`
(OK) through `7` (no convergence). The high-level C# API is double precision; other scalar types
remain available through the C ABI in `native/include/jabr.h`.

Next: [Operations and BLAS](operations.md).
