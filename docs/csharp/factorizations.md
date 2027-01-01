# Dense and sparse factorizations (C# / .NET)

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

## Sparse factorizations

`SparseCholeskyFactor`, `SparseLDLTFactor`, `SparseLUFactor` and
`SparseQRFactor` (also `ws.SparseCholesky(a, check)`, `ws.SparseLdlt(a)`,
`ws.SparseLu(a)`, `ws.SparseQr(a)`) factor a double-precision `SparseMatrix`
once into an opaque native handle and then solve any number of right-hand
sides.

**Input.** `new SparseMatrix(rows, cols, colPtr, rowVal, nzVal)` wraps 0-based
CSC arrays without copying them: `nuint[]` indices (the C ABI's `size_t`) and
`double[]` values, kept unmodified while the matrix is used. `colPtr` has
`cols + 1` entries starting at 0 and ending at `nzVal.Length`, and every row
index is in `[0, rows)`. Row indices must be strictly ascending within each
column: unsorted or duplicate rows throw `JabrException` (status 4) naming
`SparseMatrix.Canonicalize`. `SparseMatrix.Canonicalize(rows, cols, colPtr,
rowVal, nzVal)` takes `int[]` indices and returns a new canonical matrix (each
column sorted, duplicate rows summed); it is also the conversion for `int[]`
index arrays. `SparseMatrix.FromTriplets(rows, cols, rowIdx, colIdx, values)`
(or an array of `(Row, Col, Value)` tuples) accepts entries in any order and
also sums duplicates; `SparseMatrix.FromDense(a)` keeps the nonzeros of a
`Matrix`.

| Call | Factorization | Input |
|---|---|---|
| `new SparseCholeskyFactor(a, check: true)` | `A = L Lᵀ` | square symmetric positive definite; reads only the lower triangle (diagonal included), so the full matrix or its lower triangle may be passed; upper-triangle-only storage throws (status 4) |
| `new SparseLDLTFactor(a)` | `A = L D Lᵀ`, unpivoted | square symmetric, lower triangle as for Cholesky; no 2×2 or symmetric pivoting, so a zero pivot throws with `IsSingular` even for a nonsingular indefinite matrix |
| `new SparseLUFactor(a)` | `A = P L U` | square, partial pivoting |
| `new SparseQRFactor(a)` | Householder QR | `Rows >= Cols`; tall systems are solved in the least-squares sense (not rank revealing) |

Factors implement `IDisposable`: `Dispose()`/`Close()` free the handle (a
finalizer frees it otherwise), and solving a disposed factor throws.
`Solve(double[])`, `Solve(Matrix)` and `Solve(double[,])` (column by column)
support repeated solves; `Success`, `Info`, `Rows` and `Cols` describe the
factor. Failures throw `JabrException` (`IsNotPositiveDefinite`, `IsSingular`,
status 2 for dimension errors, 4 for invalid input, including NaN or Inf
values). Solves and `Dispose()` are serialized per factor, so disposing from
another thread waits for a running solve. With `check: false`,
Cholesky replaces non-positive pivots instead of failing: `Info` is the 1-based
column of the first such pivot and `Success` is `false`; such a factor does not
represent `A` and its solves are meaningless.

```csharp
using Jabr;

// Lower triangle of [[4, 1, 0], [1, 4, 1], [0, 1, 4]], 0-based CSC.
var a = new SparseMatrix(3, 3, new nuint[] { 0, 2, 4, 5 }, new nuint[] { 0, 1, 1, 2, 2 },
    new[] { 4.0, 1.0, 4.0, 1.0, 4.0 });
using (var chol = new SparseCholeskyFactor(a))
    Console.WriteLine(string.Join(", ", chol.Solve(new[] { 1.0, 2.0, 3.0 }))); // 0.1786, 0.2857, 0.6786

var t = new SparseMatrix(4, 2, new nuint[] { 0, 4, 7 }, new nuint[] { 0, 1, 2, 3, 1, 2, 3 },
    new[] { 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0 });
using (var qr = new SparseQRFactor(t))
    Console.WriteLine(string.Join(", ", qr.Solve(new[] { 1.0, 2.0, 2.0, 4.0 }))); // least squares: 0.9, 0.9

var d = new SparseMatrix(2, 2, new nuint[] { 0, 1, 2 }, new nuint[] { 0, 1 }, new[] { 1.0, -1.0 });
using (var u = new SparseCholeskyFactor(d, check: false))
    Console.WriteLine($"{u.Info} {u.Success}"); // 2 False
```

Next: [NumPy-style API](numpy.md).
