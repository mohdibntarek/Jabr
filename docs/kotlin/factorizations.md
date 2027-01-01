# Dense and sparse factorizations (Kotlin)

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

## Sparse factorizations

Kotlin uses the Java classes directly: `SparseCholeskyFactor`,
`SparseLDLTFactor`, `SparseLUFactor` and `SparseQRFactor` (also
`ws.sparseCholesky(a[, check])`, `ws.sparseLdlt(a)`, `ws.sparseLu(a)`,
`ws.sparseQr(a)`) factor a double-precision `SparseMatrix` once into an opaque
native handle and then solve any number of right-hand sides.

**Input.** `SparseMatrix(rows, cols, colptr, rowval, values)` wraps native
`MemorySegment`s in the C ABI layout (`Long` indices, doubles) that libjabr
reads in place; keep them alive and unmodified while the matrix is used
(factoring after their arena is closed throws `IllegalStateException`).
`colptr` has `cols + 1` entries starting at 0 and ending at `nnz`, and every
row index is in `[0, rows)`. Row indices must be strictly ascending within each
column: unsorted or duplicate rows throw `IllegalArgumentException` naming
`SparseMatrix.canonicalize`. For `IntArray`/`DoubleArray` data,
`SparseMatrix.canonicalize(rows, cols, colptr, rowval, values)` is the explicit
conversion: it copies them into native memory, sorting each column and summing
duplicate rows. `SparseMatrix.fromDense(a)` keeps the nonzeros of a `Matrix`.

| Call | Factorization | Input |
|---|---|---|
| `SparseCholeskyFactor(a[, check])` | `A = L Lᵀ` | square symmetric positive definite; reads only the lower triangle (diagonal included), so the full matrix or its lower triangle may be passed; upper-triangle-only storage throws `JabrException` (status 4) |
| `SparseLDLTFactor(a)` | `A = L D Lᵀ`, unpivoted | square symmetric, lower triangle as for Cholesky; no 2×2 or symmetric pivoting, so a zero pivot throws with `isSingular()` even for a nonsingular indefinite matrix |
| `SparseLUFactor(a)` | `A = P L U` | square, partial pivoting |
| `SparseQRFactor(a)` | Householder QR | `rows() >= cols()`; tall systems are solved in the least-squares sense (not rank revealing) |

Factors are `AutoCloseable` (use `use { }`); a `Cleaner` frees unclosed
handles, and solving a closed factor throws. `solve(DoubleArray)` and
`solve(Matrix)` (column by column) support repeated solves; `success()` and
`info()` describe the factor. Failures throw `JabrException` (status 4 for
invalid input, including NaN or Inf values). With
`check = false`, Cholesky replaces non-positive pivots instead of failing:
`info()` is the 1-based column of the first such pivot and `success()` is
`false`; such a factor does not represent `A` and its solves are meaningless.

```kotlin
// Lower triangle of [[4, 1, 0], [1, 4, 1], [0, 1, 4]], 0-based CSC.
val a = SparseMatrix.canonicalize(3, 3, intArrayOf(0, 2, 4, 5), intArrayOf(0, 1, 1, 2, 2),
    doubleArrayOf(4.0, 1.0, 4.0, 1.0, 4.0))
SparseCholeskyFactor(a).use { chol ->
    println(chol.solve(doubleArrayOf(1.0, 2.0, 3.0)).contentToString()) // [0.1786, 0.2857, 0.6786]
}

val t = SparseMatrix.canonicalize(4, 2, intArrayOf(0, 4, 7), intArrayOf(0, 1, 2, 3, 1, 2, 3),
    doubleArrayOf(1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0))
SparseQRFactor(t).use { qr ->
    println(qr.solve(doubleArrayOf(1.0, 2.0, 2.0, 4.0)).contentToString()) // least squares: [0.9, 0.9]
}

val d = SparseMatrix.canonicalize(2, 2, intArrayOf(0, 1, 2), intArrayOf(0, 1), doubleArrayOf(1.0, -1.0))
SparseCholeskyFactor(d, false).use { u -> println("${u.info()} ${u.success()}") } // 2 false
```

Next: [NumPy-style API](numpy.md).
