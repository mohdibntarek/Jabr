# Dense factorizations (Swift)

## Entry points

| Call | Result |
|---|---|
| `try ws.cholesky(a)` | `CholeskyFactor` (`A ≈ L Lᵀ`) |
| `try ws.ldlt(a)` / `try ws.ldlt(a, unpivoted: true)` | `LDLTFactor`, Bunch–Kaufman by default |
| `try ws.lu(a)` | `LUFactor` with partial pivoting |
| `try ws.qr(a)` / `try ws.qr(a, pivot: true)` | `QRFactor`; pivoting optional |
| `try ws.lq(a)` | `LQFactor` |

## Factor structs

- `CholeskyFactor`: `L()`, `U()`, `factors()`, `solve(Matrix)`,
  `solve([Double])`, `reconstruct()`, `det()`, `success`.
- `LUFactor`: `L()`, `U()`, `P()`, `IPiv()`, `factors()`, `solve(...)`,
  `reconstruct()`, `det()`.
- `QRFactor`: `Q()`, `QFull()`, `R()`, `P()`, `tau()`, `factors()`,
  `pivoted()`, `solve(...)`, `reconstruct()`, `det()`.
- `LDLTFactor`: `L()`, `D()`, `P()`, `block2()`, `hermitian`, `solve(...)`,
  `reconstruct()`, `det()`.
- `LQFactor`: `L()`, `Q()`, `factors()`, `qrFactor()`, `solve(...)`,
  `reconstruct()`, `det()`.

Pivots and permutations are **0-based**.

```swift
let ws = try Workspace(maxThreads: 2)
let spd = Matrix([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]])
let chol = try ws.cholesky(spd)
print(chol.success, chol.det(), chol.L())
let x = try chol.solve([1.0, 2.0, 3.0])
print(x, try chol.reconstruct())

let qr = try ws.qr(spd, pivot: true)
print(qr.pivoted(), qr.Q().rows, qr.R().cols)
let ldlt = try ws.ldlt(spd, unpivoted: true)
print(ldlt.success, ldlt.D())
```

## Solving and errors

`try ws.solve(a, b)` uses LU with partial pivoting; factor `solve` overloads
accept a `Matrix` or `[Double]`. `reconstruct()` returns the original matrix
(respecting permutations), and `det()` returns the determinant. Invalid input
or factorization failures throw `JabrError`; inspect `success`/`info` when
you want to detect a failed factorization explicitly.

Next: [NumPy-style API](numpy.md).
