# Dense factorizations (Java)

## Entry points

| Call | Result |
|---|---|
| `ws.cholesky(a)` | `CholeskyFactor` (`A ≈ L Lᵀ`) |
| `ws.ldlt(a)` / `ws.ldlt(a, true)` | `LDLTFactor`, Bunch–Kaufman by default; `true` selects unpivoted |
| `ws.lu(a)` | `LUFactor` with partial pivoting |
| `ws.qr(a)` / `ws.qr(a, true)` | `QRFactor`; `true` enables column pivoting |
| `ws.lq(a)` | `LQFactor` |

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
}
```

## Solving and errors

`ws.solve(a, b)` uses LU with partial pivoting; factor `solve` overloads
accept `Matrix` or `double[]`. `reconstruct()` rebuilds the original matrix
(respecting permutations where applicable) and `det()` returns the
determinant. Invalid input or factorization failures throw `JabrException`
with `isSingular()`/`isNotPositiveDefinite()`; inspect `success()`/`info()`
for the first bad pivot.

Next: [NumPy-style API](numpy.md).
