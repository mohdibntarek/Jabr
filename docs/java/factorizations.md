# Dense factorizations (Java)

## Entry points

| Call | Result |
|---|---|
| `ws.cholesky(a)` | `CholeskyFactor` (`A ≈ L Lᵀ`) |
| `ws.ldlt(a)` / `ws.ldlt(a, true)` | `LDLTFactor`, Bunch–Kaufman by default; `true` selects unpivoted |
| `ws.lu(a)` | `LUFactor` with partial pivoting |
| `ws.qr(a)` / `ws.qr(a, true)` | `QRFactor`; `true` enables column pivoting |
| `ws.lq(a)` | `LQFactor` |
| `ws.eigenSym(a)` / `ws.eigenSym(a, true)` | `SymEigenFactor`: real ascending eigenvalues of a symmetric matrix; reads the upper triangle unless `true` (lower) |
| `ws.eigen(a)` | `EigenFactor`: complex eigenvalues/eigenvectors of a general square matrix |
| `ws.svd(a)` / `ws.svd(a, true)` | `SVDFactor`: thin SVD by default; `true` makes `U` and `Vt` square |

## Factor objects

- `CholeskyFactor`: `L()`, `U()`, `factors()`, `solve(Matrix)`,
  `solve(double[])`, `reconstruct()`, `det()`, `success()`, `info()`.
- `LUFactor`: `L()`, `U()`, `P()`, `IPiv()`, `factors()`, `solve(...)`,
  `reconstruct()`, `det()`.
- `QRFactor`: `Q()`, `QFull()`, `R()`, `P()`, `tau()`, `factors()`,
  `pivoted()`, `solve(...)`, `reconstruct()`, `det()`.
- `LDLTFactor`: `L()`, `D()`, `P()`, `block2()`, `hermitian()`, `solve(...)`,
  `reconstruct()`, `det()`.
- `LQFactor`: `L()`, `Q()`, `factors()`, `qr()`, `solve(...)`,
  `reconstruct()`, `det()`.
- `SymEigenFactor`: `values()` (`double[]`), `vectors()` (orthonormal
  columns), `hermitian()` (`true`), `reconstruct()` (`V diag(w) Vᵀ`).
- `EigenFactor`: complex results as real and imaginary parts, `valuesRe()`,
  `valuesIm()`, `vectorsRe()`, `vectorsIm()` (unit-norm columns). Conjugate
  pairs are adjacent with the positive imaginary part first. Also
  `hermitian()` (`false`) and `reconstruct()`, which returns
  `Matrix[] {re, im}` for `V diag(w) V⁻¹`; for a real input the imaginary
  part is rounding error.
- `SVDFactor`: `U()`, `S()` (descending `double[]`), `Vt()`, `V()`, `full()`,
  `reconstruct()` (`U[:, :k] diag(S) Vt[:k, :]` with `k = min(m, n)`).

Values-only helpers skip the vectors: `ws.eigvalsSym(a[, lower])`,
`ws.eigvals(a)` (returns `double[][] {re, im}`) and `ws.svdvals(a)`.

Pivots and permutations are **0-based**.

```java
try (Workspace ws = new Workspace(2)) {
    Matrix spd = Matrix.array(new double[][] {
        {4, 1, 0}, {1, 4, 1}, {0, 1, 4}
    });
    CholeskyFactor chol = ws.cholesky(spd);
    System.out.println("success=" + chol.success() + " det=" + chol.det());
    double[] x = chol.solve(new double[] {1, 2, 3});
    System.out.println(java.util.Arrays.toString(x) + " " + chol.reconstruct());

    QRFactor qr = ws.qr(spd, true);
    System.out.println("pivoted=" + qr.pivoted() + " Q="
        + qr.Q().rows() + "x" + qr.Q().cols());
    LUFactor lu = ws.lu(spd);
    System.out.println(java.util.Arrays.toString(lu.P()) + " " + lu.L());

    SymEigenFactor eig = ws.eigenSym(spd);
    System.out.println(java.util.Arrays.toString(eig.values()) + " " + eig.vectors());
    SVDFactor svd = ws.svd(spd);
    System.out.println(java.util.Arrays.toString(svd.S()) + " " + svd.reconstruct());
}
```

## Solving and errors

`ws.solve(a, b)` uses LU with partial pivoting; factor `solve` overloads
accept `Matrix` or `double[]`. `reconstruct()` rebuilds the original matrix
(respecting permutations where applicable) and `det()` returns the
determinant. Invalid input or factorization failures throw `JabrException`
with `isSingular()`/`isNotPositiveDefinite()`; inspect `success()`/`info()`
for the first bad pivot. Eigen input must be square (status 2), and a
non-converging eigen or SVD iteration throws with `isNoConvergence()`
(status 7). Asking for vectors from a values-only result throws
`JabrException`.

Next: [NumPy-style API](numpy.md).
