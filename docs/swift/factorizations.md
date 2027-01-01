# Dense and sparse factorizations (Swift)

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

## Sparse factorizations

`SparseCholeskyFactor`, `SparseLDLTFactor`, `SparseLUFactor` and
`SparseQRFactor` (also `ws.sparseCholesky(_:check:)`, `ws.sparseLdlt(_:)`,
`ws.sparseLu(_:)`, `ws.sparseQr(_:)`) factor a double-precision `SparseMatrix`
once into an opaque native handle and then solve any number of right-hand
sides.

**Input.** `SparseMatrix(rows:cols:colptr:rowval:values:)` stores 0-based CSC
arrays as is (Swift arrays are copy-on-write and `Int` has the layout of C's
`size_t`, so libjabr reads them without a copy): `colptr` has `cols + 1`
entries starting at 0 and ending at `values.count`, and every row index is in
`0..<rows`. Row indices must be strictly ascending within each column:
unsorted or duplicate rows are a precondition failure, like the other
structural checks, whose message names
`SparseMatrix.canonicalize(rows:cols:colptr:rowval:values:)`. That function
returns a new canonical matrix (each column sorted, duplicate rows summed).
`SparseMatrix(matrix)` (or `SparseMatrix.fromDense(_:)`) keeps the nonzeros of
a dense `Matrix`.

| Call | Factorization | Input |
|---|---|---|
| `SparseCholeskyFactor(a, check: true)` | `A = L Lᵀ` | square symmetric positive definite; reads only the lower triangle (diagonal included), so the full matrix or its lower triangle may be passed; upper-triangle-only storage throws `JabrError` (status 4) |
| `SparseLDLTFactor(a)` | `A = L D Lᵀ`, unpivoted | square symmetric, lower triangle as for Cholesky; no 2×2 or symmetric pivoting, so a zero pivot throws (status 5) even for a nonsingular indefinite matrix |
| `SparseLUFactor(a)` | `A = P L U` | square, partial pivoting |
| `SparseQRFactor(a)` | Householder QR | `rows >= cols`; tall systems are solved in the least-squares sense (not rank revealing) |

Each factor frees its handle on `deinit` or earlier with `destroy()`/`close()`;
solving a closed factor throws. `solve(_:)` takes `[Double]`, a `Matrix` or
`[[Double]]` (column by column) and supports repeated solves; `success`,
`info`, `rows` and `cols` describe the factor. Failures throw `JabrError`
(status 6 not positive definite, 5 singular, 2 dimension mismatch, 4 invalid
input, including NaN or Inf values). A factor is not synchronized: do not call
`destroy()`/`close()` while another thread solves with it. With
`check: false`, Cholesky replaces non-positive pivots instead of
failing: `info` is the 1-based column of the first such pivot and `success` is
`false`; such a factor does not represent `A` and its solves are meaningless.

```swift
import Jabr

// Lower triangle of [[4, 1, 0], [1, 4, 1], [0, 1, 4]], 0-based CSC.
let a = SparseMatrix(rows: 3, cols: 3, colptr: [0, 2, 4, 5],
                     rowval: [0, 1, 1, 2, 2], values: [4, 1, 4, 1, 4])
let chol = try SparseCholeskyFactor(a)
print(try chol.solve([1, 2, 3]))            // [0.1786, 0.2857, 0.6786]

let t = SparseMatrix(rows: 4, cols: 2, colptr: [0, 4, 7],
                     rowval: [0, 1, 2, 3, 1, 2, 3], values: [1, 1, 1, 1, 1, 2, 3])
print(try SparseQRFactor(t).solve([1, 2, 2, 4])) // least squares: [0.9, 0.9]

let d = SparseMatrix(rows: 2, cols: 2, colptr: [0, 1, 2], rowval: [0, 1], values: [1, -1])
let u = try SparseCholeskyFactor(d, check: false)
print(u.info, u.success)                    // 2 false
```

Next: [NumPy-style API](numpy.md).
