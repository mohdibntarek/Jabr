# Dense factorizations (Kotlin)

`Workspace` constructors return factor objects with Julia-style accessors,
solves, reconstruction and determinants. Pivots and permutations are
**0-based**.

## Entry points

| Call | Result |
|---|---|
| `ws.cholesky(a)` | `CholeskyFactor` (`A ≈ L Lᵀ`/`L Lᴴ`) |
| `ws.ldlt(a)` / `ws.ldlt(a, true)` | `LDLTFactor`, Bunch–Kaufman by default; `true` selects unpivoted |
| `ws.lu(a)` | `LUFactor` with partial pivoting |
| `ws.qr(a)` / `ws.qr(a, true)` | `QRFactor`; `true` enables column pivoting |
| `ws.lq(a)` | `LQFactor` |
| `ws.eigenSym(a)` / `ws.eigenSym(a, true)` | `SymEigenFactor`: real ascending eigenvalues of a symmetric matrix; reads the upper triangle unless `true` (lower) |
| `ws.eigen(a)` | `EigenFactor`: complex eigenvalues/eigenvectors of a general square matrix |
| `ws.svd(a)` / `ws.svd(a, true)` | `SVDFactor`: thin SVD by default; `true` makes `U` and `Vt` square |

## Factor objects

- `CholeskyFactor`: `L()`, `U()`, `factors()`, `solve(Matrix)`,
  `solve(DoubleArray)`, `reconstruct()`, `det()`, `success()`, `info()`.
- `LUFactor`: `L()`, `U()`, `P()`, `IPiv()`, `factors()`, `solve(...)`,
  `reconstruct()`, `det()`, `success()`, `info()`.
- `QRFactor`: `Q()`, `QFull()`, `R()`, `P()`, `tau()`, `factors()`,
  `pivoted()`, `solve(...)`, `reconstruct()`, `det()`.
- `LDLTFactor`: `L()`, `D()`, `P()`, `block2()`, `hermitian()`, `solve(...)`,
  `reconstruct()`, `det()`.
- `LQFactor`: `L()`, `Q()`, `factors()`, `qr()`, `solve(...)`,
  `reconstruct()`, `det()`.
- `SymEigenFactor`: `values()` (`DoubleArray`), `vectors()` (orthonormal
  columns), `hermitian()` (`true`), `reconstruct()` (`V diag(w) Vᵀ`).
- `EigenFactor`: complex results as real and imaginary parts, `valuesRe()`,
  `valuesIm()`, `vectorsRe()`, `vectorsIm()` (unit-norm columns). Conjugate
  pairs are adjacent with the positive imaginary part first. Also
  `hermitian()` (`false`) and `reconstruct()`, which returns
  `Array<Matrix>` `[re, im]` for `V diag(w) V⁻¹`; for a real input the imaginary
  part is rounding error.
- `SVDFactor`: `U()`, `S()` (descending `DoubleArray`), `Vt()`, `V()`, `full()`,
  `reconstruct()` (`U[:, :k] diag(S) Vt[:k, :]` with `k = min(m, n)`).

Values-only helpers skip the vectors: `ws.eigvalsSym(a[, lower])`,
`ws.eigvals(a)` (returns `Array<DoubleArray>` `[re, im]`) and `ws.svdvals(a)`.

```kotlin
val a = Matrix.array(arrayOf(
    doubleArrayOf(4.0, 1.0, 0.0),
    doubleArrayOf(1.0, 4.0, 1.0),
    doubleArrayOf(0.0, 1.0, 4.0)
))
Workspace().use { ws ->
    val chol = ws.cholesky(a)
    val x = chol.solve(doubleArrayOf(1.0, 2.0, 3.0))
    println("success=${chol.success()} det=${chol.det()} x=${x.contentToString()}")
    println(chol.reconstruct())

    val qr = ws.qr(a, true)
    println("pivoted=${qr.pivoted()}, p=${qr.P().contentToString()}")
    val lu = ws.lu(a)
    println(lu.L())
    println(lu.U())

    val eig = ws.eigenSym(a)
    println("eigenvalues=${eig.values().contentToString()}")
    val svd = ws.svd(a)
    println("singular values=${svd.S().contentToString()}")
}
```

## Errors and singular matrices

`FactorizationException`-style failures are surfaced as `JabrException` with
`isSingular()`, `isNotPositiveDefinite()` or (for eigen/SVD iterations)
`isNoConvergence()` set. `ws.solve(a, b)` uses LU with
partial pivoting and throws on dimension errors or singular input; check
`factor.success()`/`info()` for the exact first failing pivot.

Next: [NumPy-style API](numpy.md).
