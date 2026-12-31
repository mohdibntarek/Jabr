# Operations and BLAS (C# / .NET)

## Workspace lifecycle

`Workspace` owns a libjabr workspace and implements `IDisposable`; use
`using var ws = new Workspace(2);` to release it deterministically.
`new Workspace()`/`new Workspace(0)` uses available processors (at least 1),
`MaxThreads` reports the limit and `Close()`/`Dispose()` frees it. A
workspace serves one call at a time: use one per thread for concurrent work.

## Products and linear algebra helpers

```csharp
using Jabr;

using var ws = new Workspace(2);
var a = Matrix.Array(new[] { new[] { 1.0, 2.0, 3.0 }, new[] { 4.0, 5.0, 6.0 } });
var b = Matrix.Array(new[] { new[] { 1.0, 0.0 }, new[] { 0.0, 1.0 }, new[] { 1.0, 1.0 } });
var c = ws.Mul(a, b);                 // matrix-matrix product
var x = ws.Solve(a.Transpose(), new[] { 1.0, 2.0, 3.0 });
var inv = ws.Inv(Matrix.Eye(3));
var det = ws.Det(c);
```

Helpers on `Workspace`: `Mul`, `Solve(Matrix, Matrix)`, `Solve(Matrix,
double[])`, `Inv`, `Det`, `SolveTriangular` and the factorization
constructors on the next page. `Solve` uses LU with partial pivoting.

## Dense BLAS levels 1–3

- **Level 3:** `Gemm`, `Gemmt`, `Rankk`, `Symm`, `Trmm`, `Trsm`.
- **Level 2:** `Gemv`, `Symv`, `Trmv`, `Trsv`, `Ger`, `Syr`, `Syr2`.
- **Level 1:** `Dot`, `Dotc`, `Nrm2`, `Asum`, `Iamax`, `Axpy`, `Axpby`,
  `Scal`, `Copy`, `Swap`, `Rot`, `Rotg`.

```csharp
using var ws = new Workspace(1);
var x = new[] { 1.0, 2.0, 3.0 };
var y = new[] { 4.0, 5.0, 6.0 };
var z = (double[])y.Clone();
ws.Axpy(2.0, x, z);
Console.WriteLine($"dot={ws.Dot(x, y)}, nrm2={ws.Nrm2(x)}, axpy0={z[0]}");
```

Options are default-valued parameters: `alpha`, `beta`, `Op.N`/`T`/`J`/`C`,
triangle/side/unit flags and `threads`. Invalid dimensions/options throw
`JabrException`; check `Status` and `Info` for the ABI status.

Next: [Dense factorizations](factorizations.md).
