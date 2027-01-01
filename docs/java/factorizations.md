# Dense and sparse factorizations (Java)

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

## Sparse factorizations

`SparseCholeskyFactor`, `SparseLDLTFactor`, `SparseLUFactor` and
`SparseQRFactor` (also `ws.sparseCholesky(a[, check])`, `ws.sparseLdlt(a)`,
`ws.sparseLu(a)`, `ws.sparseQr(a)`) factor a double-precision `SparseMatrix`
once into an opaque native handle and then solve any number of right-hand
sides.

**Input.** `new SparseMatrix(rows, cols, colptr, rowval, values)` wraps native
`MemorySegment`s in the C ABI layout (`size_t`/`long` indices, doubles) that
libjabr reads in place; keep them alive and unmodified while the matrix is
used (factoring after their arena is closed throws `IllegalStateException`).
`colptr` has `cols + 1` entries starting at 0 and ending at `nnz`, and every
row index is in `[0, rows)`. Row indices must be strictly ascending
within each column: unsorted or duplicate rows throw
`IllegalArgumentException` naming `SparseMatrix.canonicalize`. Java heap
arrays cannot reach native code without a copy, so
`SparseMatrix.canonicalize(rows, cols, int[] colptr, int[] rowval, double[]
values)` is the explicit conversion: it copies them into native memory, sorting
each column and summing duplicate rows. `SparseMatrix.fromDense(a)` keeps the
nonzeros of a `Matrix` or `double[][]`.

| Call | Factorization | Input |
|---|---|---|
| `new SparseCholeskyFactor(a[, check])` | `A = L Lᵀ` | square symmetric positive definite; reads only the lower triangle (diagonal included), so the full matrix or its lower triangle may be passed; upper-triangle-only storage throws `JabrException` (status 4) |
| `new SparseLDLTFactor(a)` | `A = L D Lᵀ`, unpivoted | square symmetric, lower triangle as for Cholesky; no 2×2 or symmetric pivoting, so a zero pivot throws with `isSingular()` even for a nonsingular indefinite matrix |
| `new SparseLUFactor(a)` | `A = P L U` | square, partial pivoting |
| `new SparseQRFactor(a)` | Householder QR | `rows() >= cols()`; tall systems are solved in the least-squares sense (not rank revealing) |

Factors are `AutoCloseable`: `close()` (alias `destroy()`) frees the handle, a
`Cleaner` frees it otherwise, and solving a closed factor throws.
`solve(double[])`, `solve(Matrix)` and `solve(double[][])` (column by column)
support repeated solves; `success()`, `info()`, `rows()` and `cols()` describe
the factor. Failures throw `JabrException` (`isNotPositiveDefinite()`,
`isSingular()`, status 2 for dimension errors, 4 for invalid input, including
NaN or Inf values). With
`check = false`, Cholesky replaces non-positive pivots instead of failing:
`info()` is the 1-based column of the first such pivot and `success()` is
`false`; such a factor does not represent `A` and its solves are meaningless.

```java
// Lower triangle of [[4, 1, 0], [1, 4, 1], [0, 1, 4]], 0-based CSC.
SparseMatrix a = SparseMatrix.canonicalize(3, 3, new int[] {0, 2, 4, 5},
    new int[] {0, 1, 1, 2, 2}, new double[] {4, 1, 4, 1, 4});
try (SparseCholeskyFactor chol = new SparseCholeskyFactor(a)) {
    double[] x = chol.solve(new double[] {1, 2, 3}); // [0.1786, 0.2857, 0.6786]
    System.out.println(java.util.Arrays.toString(x));
}

SparseMatrix t = SparseMatrix.canonicalize(4, 2, new int[] {0, 4, 7},
    new int[] {0, 1, 2, 3, 1, 2, 3}, new double[] {1, 1, 1, 1, 1, 2, 3});
try (SparseQRFactor qr = new SparseQRFactor(t)) {
    double[] ls = qr.solve(new double[] {1, 2, 2, 4}); // least squares: [0.9, 0.9]
    System.out.println(java.util.Arrays.toString(ls));
}

SparseMatrix d = SparseMatrix.canonicalize(2, 2, new int[] {0, 1, 2}, new int[] {0, 1},
    new double[] {1, -1});
try (SparseCholeskyFactor u = new SparseCholeskyFactor(d, false)) {
    System.out.println(u.info() + " " + u.success()); // 2 false
}
```

Next: [NumPy-style API](numpy.md).
