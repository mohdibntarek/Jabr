# Dense factorizations (C# / .NET)

## Entry points

| Call | Result |
|---|---|
| `ws.Cholesky(a)` | `CholeskyFactor` (`A ≈ L Lᵀ`) |
| `ws.Ldlt(a, false)` / `ws.Ldlt(a, true)` | `LDLTFactor`, Bunch–Kaufman by default; `true` selects unpivoted |
| `ws.Lu(a)` | `LUFactor` with partial pivoting |
| `ws.Qr(a, false)` / `ws.Qr(a, true)` | `QRFactor`; `true` enables column pivoting |
| `ws.Lq(a)` | `LQFactor` |
| `ws.EigenSym(a, lower: false)` | `SymEigenFactor`: real ascending eigenvalues of a symmetric matrix (upper triangle unless `lower: true`) |
| `ws.Eigen(a)` | `EigenFactor`: `System.Numerics.Complex` eigenvalues/eigenvectors of a general square matrix |
| `ws.Svd(a, full: false)` | `SVDFactor`: thin SVD by default; `full: true` makes `U` and `Vt` square |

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
- `SymEigenFactor`: `Values()` (`double[]`), `Vectors()` (orthonormal
  columns), `Hermitian` (`true`), `Reconstruct()` (`V diag(w) Vᵀ`).
- `EigenFactor`: `Values()` (`Complex[]`), `Vectors()` (`Complex[,]`,
  unit-norm columns), `Hermitian` (`false`), `Reconstruct()` (`Complex[,]`
  for `V diag(w) V⁻¹`). Conjugate pairs of a real input are adjacent with the
  positive imaginary part first.
- `SVDFactor`: `U()`, `S()` (descending `double[]`), `Vt()`, `V()`, `Full`,
  `Reconstruct()` (`U[:, :k] diag(S) Vt[:k, :]` with `k = min(m, n)`).

Values-only helpers skip the vectors: `ws.EigvalsSym(a, lower)`,
`ws.Eigvals(a)` (`Complex[]`) and `ws.Svdvals(a)`.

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

var eig = ws.EigenSym(spd);
Console.WriteLine($"w=[{string.Join(", ", eig.Values())}], V={eig.Vectors()}");
var svd = ws.Svd(spd);
Console.WriteLine($"S=[{string.Join(", ", svd.S())}], rec={svd.Reconstruct()}");
```

## Solving and errors

`ws.Solve(a, b)` uses LU with partial pivoting; factor `Solve` overloads
accept `Matrix` or `double[]`. `Reconstruct()` returns the original matrix
(respecting permutations where applicable) and `Det()` returns the
determinant. Invalid input or factorization failures throw `JabrException`
with `IsSingular`/`IsNotPositiveDefinite`; inspect `Success`/`Info` for
detailed status. Eigen input must be square (status 2), and a non-converging
eigen or SVD iteration throws with `IsNoConvergence` (status 7). Asking for
vectors from a values-only result throws `JabrException`.

Next: [NumPy-style API](numpy.md).
