# Dense factorizations (Swift)

## Entry points

| Call | Result |
|---|---|
| `try ws.cholesky(a)` | `CholeskyFactor` (`A ≈ L Lᵀ`) |
| `try ws.ldlt(a)` / `try ws.ldlt(a, unpivoted: true)` | `LDLTFactor`, Bunch–Kaufman by default |
| `try ws.lu(a)` | `LUFactor` with partial pivoting |
| `try ws.qr(a)` / `try ws.qr(a, pivot: true)` | `QRFactor`; pivoting optional |
| `try ws.lq(a)` | `LQFactor` |
| `try ws.eigenSym(a)` / `try ws.eigenSym(a, lower: true)` | `SymEigenFactor`: real ascending eigenvalues of a symmetric matrix (upper triangle by default) |
| `try ws.eigen(a)` | `EigenFactor`: complex eigenvalues/eigenvectors of a general square matrix |
| `try ws.svd(a)` / `try ws.svd(a, full: true)` | `SVDFactor`: thin by default; `full` makes `U` and `Vt` square |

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
- `SymEigenFactor`: `values()` (`[Double]`), `try vectors()` (orthonormal
  columns), `hermitian` (`true`), `try reconstruct()`.
- `EigenFactor`: complex results as real and imaginary parts, `valuesRe()`,
  `valuesIm()`, `try vectorsRe()`, `try vectorsIm()` (unit-norm columns).
  Conjugate pairs are adjacent with the positive imaginary part first. Also
  `hermitian` (`false`) and `try reconstruct()`, which returns
  `(re: Matrix, im: Matrix)` for `V diag(w) V⁻¹`; for a real input the
  imaginary part is rounding error.
- `SVDFactor`: `try U()`, `S()` (descending), `try Vt()`, `try V()`, `full`,
  `try reconstruct()` (`U[:, :k] diag(S) Vt[:k, :]` with `k = min(m, n)`).

Values-only helpers skip the vectors: `try ws.eigvalsSym(a)`,
`try ws.eigvals(a)` (returns `(re:, im:)`) and `try ws.svdvals(a)`.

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

let eig = try ws.eigenSym(spd)
print(eig.values(), try eig.vectors())
let svd = try ws.svd(spd)
print(svd.S(), try svd.reconstruct())
```

## Solving and errors

`try ws.solve(a, b)` uses LU with partial pivoting; factor `solve` overloads
accept a `Matrix` or `[Double]`. `reconstruct()` returns the original matrix
(respecting permutations), and `det()` returns the determinant. Invalid input
or factorization failures throw `JabrError`; inspect `success`/`info` when
you want to detect a failed factorization explicitly. Eigen input must be
square (status 2), and a non-converging eigen or SVD iteration throws with
`isNoConvergence` (status 7). Asking for vectors from a values-only result
throws `JabrError`.

Next: [NumPy-style API](numpy.md).
