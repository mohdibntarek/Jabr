# Dense factorizations (C# / .NET)

## Entry points

| Call | Result |
|---|---|
| `ws.Cholesky(a)` | `CholeskyFactor` (`A ≈ L Lᵀ`) |
| `ws.Ldlt(a, false)` / `ws.Ldlt(a, true)` | `LDLTFactor`, Bunch–Kaufman by default; `true` selects unpivoted |
| `ws.Lu(a)` | `LUFactor` with partial pivoting |
| `ws.Qr(a, false)` / `ws.Qr(a, true)` | `QRFactor`; `true` enables column pivoting |
| `ws.Lq(a)` | `LQFactor` |

## Factor objects

- `CholeskyFactor`: `L()`, `U()`, `Factors()`, `Solve(Matrix)`,
  `Solve(double[])`, `Reconstruct()`, `Det()`, `Success`, `Info`.
- `LUFactor`: `L()`, `U()`, `P()`, `IPiv()`, `Factors()`, `Solve(...)`,
  `Reconstruct()`, `Det()`.
- `QRFactor`: `Q()`, `QFull()`, `R()`, `P()`, `Tau()`, `Factors()`,
  `Pivoted`, `Solve(...)`, `Reconstruct()`, `Det()`.
- `LDLTFactor`: `L()`, `D()`, `P()`, `Block2()`, `Hermitian`, `Solve(...)`,
  `Reconstruct()`, `Det()`.
- `LQFactor`: `L()`, `Q()`, `Factors()`, `Qr`, `Solve(...)`,
  `Reconstruct()`, `Det()`.

Pivots and permutations are **0-based**.

```csharp
using Jabr;

var spd = Matrix.Array(new[] {
    new[] { 4.0, 1.0, 0.0 },
    new[] { 1.0, 4.0, 1.0 },
    new[] { 0.0, 1.0, 4.0 }
});
using var ws = new Workspace(2);
var chol = ws.Cholesky(spd);
Console.WriteLine($"success={chol.Success}, det={chol.Det():F6}");
var x = chol.Solve(new[] { 1.0, 2.0, 3.0 });
Console.WriteLine($"{string.Join(", ", x)} / {chol.Reconstruct()}");

var qr = ws.Qr(spd, true);
Console.WriteLine($"pivoted={qr.Pivoted}, Q={qr.Q().Rows}x{qr.Q().Cols}");
var lu = ws.Lu(spd);
Console.WriteLine($"P={string.Join(",", lu.P())}, L={lu.L()}");
```

## Solving and errors

`ws.Solve(a, b)` uses LU with partial pivoting; factor `Solve` overloads
accept `Matrix` or `double[]`. `Reconstruct()` returns the original matrix
(respecting permutations where applicable) and `Det()` returns the
determinant. Invalid input or factorization failures throw `JabrException`
with `IsSingular`/`IsNotPositiveDefinite`; inspect `Success`/`Info` for
detailed status.

Next: [NumPy-style API](numpy.md).
