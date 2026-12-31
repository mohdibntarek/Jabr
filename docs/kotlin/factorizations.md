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

## Factor objects

- `CholeskyFactor`: `L()`, `U()`, `factors()`, `solve(Matrix)`,
  `solve(double[])`, `reconstruct()`, `det()`, `success()`, `info()`.
- `LUFactor`: `L()`, `U()`, `P()`, `IPiv()`, `factors()`, `solve(...)`,
  `reconstruct()`, `det()`, `success()`, `info()`.
- `QRFactor`: `Q()`, `QFull()`, `R()`, `P()`, `tau()`, `factors()`,
  `pivoted()`, `solve(...)`, `reconstruct()`, `det()`.
- `LDLTFactor`: `L()`, `D()`, `P()`, `block2()`, `hermitian()`, `solve(...)`,
  `reconstruct()`, `det()`.
- `LQFactor`: `L()`, `Q()`, `factors()`, `qr()`, `solve(...)`,
  `reconstruct()`, `det()`.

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
}
```

## Errors and singular matrices

`FactorizationException`-style failures are surfaced as `JabrException` with
`isSingular()` or `isNotPositiveDefinite()` set. `ws.solve(a, b)` uses LU with
partial pivoting and throws on dimension errors or singular input; check
`factor.success()`/`info()` for the exact first failing pivot.

Next: [NumPy-style API](numpy.md).
