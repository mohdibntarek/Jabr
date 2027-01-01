# Dense and sparse factorizations, eigen/SVD

The R wrapper exposes dense Cholesky, LDLT (Bunch–Kaufman pivoted or
unpivoted), LU (partial pivoting), QR (optional column pivoting) and LQ
factorizations, plus symmetric/Hermitian and general eigendecompositions and
singular value decompositions. Constructors return list-like factor objects with class
`<kind>`, `"jabr_factor"`, `"list"`. Factor matrices are plain R matrices and
all pivots/permutations are **1-based**, matching R indexing. Factor solves
use the Zig TRSM kernels.

## Entry points

| Constructor | Factor | Options (defaults) |
|---|---|---|
| `jabr_cholesky(A, uplo = "U", check = TRUE, threads = NULL, workspace = NULL)` | `A = L Lᴴ` | `uplo` selects triangle to read; `check` validates positive definiteness. |
| `jabr_ldlt(A, uplo = "U", pivot = TRUE, hermitian = NULL, check = TRUE, threads = NULL, workspace = NULL)` | `A[p, p] = L D Lᴴ` | `pivot = TRUE` uses Bunch–Kaufman 1×1/2×2 pivots; `hermitian` defaults to `TRUE` for complex input. |
| `jabr_bunchkaufman(A, uplo = "U", hermitian = NULL, check = TRUE, threads = NULL, workspace = NULL)` | alias for `jabr_ldlt(..., pivot = TRUE)` | Same as `jabr_ldlt`. |
| `jabr_lu(A, check = TRUE, threads = NULL, workspace = NULL)` | `A[p, ] = L U` | Partial pivoting; `jabr_factorize` and `jabr_lu_factor` are aliases. |
| `jabr_qr(A, pivot = FALSE, full = FALSE, threads = NULL, workspace = NULL)` | `A[, p] = Q R` | Optional Buser–Golub column pivoting; `full = TRUE` gives an `m × m` `Q` and an `m × n` `R` (zero rows below `min(m, n)`); `jabr_qr_factor` alias. |
| `jabr_lq(A, threads = NULL, workspace = NULL)` | `A = L Q` | Computed from the QR of `Aᴴ`. |
| `jabr_eigen(A, uplo = "U", hermitian = FALSE, threads = NULL, workspace = NULL)` | `A V = V diag(values)` | `hermitian = TRUE` reads the `uplo` triangle as symmetric/Hermitian (real ascending values, orthonormal vectors); otherwise the general solver gives complex eigenpairs. |
| `jabr_eigvals(A, uplo = "U", hermitian = FALSE, threads = NULL, workspace = NULL)` | eigenvalues | Same solver choice; skips the eigenvectors. |
| `jabr_svd(A, full = FALSE, threads = NULL, workspace = NULL)` | `A = U diag(S) Vt` | Thin factors by default, square orthogonal/unitary factors with `full = TRUE`; `S` descending. |
| `jabr_svdvals(A, threads = NULL, workspace = NULL)` | singular values | Descending, values only. |

Cholesky and LDLT require a square matrix. `uplo = "U"` (the default) reads the
upper triangle; `"L"` reads the lower triangle. Complex Cholesky is always
Hermitian, while LDLT's `hermitian` flag defaults to `TRUE` for complex input
and `FALSE` for real input.

With `check = TRUE` (the default), singular LU/LDLT pivots and
non-positive-definite Cholesky pivots raise an R error. With `check = FALSE`,
the partial factor is returned with `issuccess = FALSE` and the 1-based
failing pivot in `info`.

```r
A <- matrix(c(4, 1, 0, 1, 4, 1, 0, 1, 4), 3, byrow = TRUE)
F <- jabr_cholesky(A)
print(F$L)
print(jabr_det(F))          # 56
print(F$issuccess)          # TRUE

M <- matrix(c(1, 2, 3, 4, 5, 6), 2, byrow = TRUE)
Q <- jabr_qr(M, pivot = TRUE)
stopifnot(isTRUE(all.equal(jabr_mul(Q$Q, Q$R), M[, Q$p, drop = FALSE])))
```

## Factor object fields

| Factor | Fields |
|---|---|
| `jabr_cholesky` | `L`, `U` (`Lᴴ`), `factors`, `info`, `uplo`, `issuccess` |
| `jabr_ldlt` | `L` (unit lower), `D`, `p`/`perm` (1-based), `block2`, `hermitian`, `info`, `uplo`, `issuccess` |
| `jabr_lu` | `L`, `U`, `factors`, `p`/`perm` (1-based), `ipiv` (1-based row swaps), `info`, `issuccess` |
| `jabr_qr` | `Q`, `R`, `factors`, `tau`, `p`/`perm` (1-based column permutation), `pivoted`, `full`, `info`, `issuccess` |
| `jabr_lq` | `L`, `Q`, `factors`, `qr`, `tau`, `info`, `issuccess` |
| `jabr_eigen` | `values`, `vectors` (columns; complex for the general solver), `hermitian`, `info`, `issuccess` |
| `jabr_svd` | `U`, `S` (also `d`), `Vt`, `V` (`Vtᴴ`), `full`, `info`, `issuccess` |

- `p` entries are **1-based**: for LU `A[p, ] = L U`; for pivoted QR
  `A[, p] = Q R`; for LDLT `A[p, p] = L D Lᴴ`. `block2` marks the start of
  each 2×2 Bunch–Kaufman pivot block.
- `Q`/`R`/`L`/`U`/`D` are materialized plain R matrices; `factors`, `tau`,
  `qr`, `ipiv` expose the compact factor data and Householder/permutation
  details.
- `jabr_issuccess(F)` is `TRUE` when `info == 0`.

## Solves, reconstruction and determinants

| Function | Result |
|---|---|
| `jabr_ldiv(F, b, threads = NULL, workspace = NULL)` | Solve with a factor; accepts a vector or matrix `b`. |
| `jabr_reconstruct(F)` | Reconstruct the original matrix, undoing pivots/permutations (eigen and SVD factors included). |
| `jabr_det(F)` | Determinant of a square factor. |
| `jabr_logabsdet(F)` | `list(logabsdet, sign)` for a square factor. |
| `jabr_logdet(F)` | Real log-determinant (requires positive determinant; use `jabr_logabsdet` otherwise). |
| `jabr_issuccess(F)` | `TRUE` when `info == 0`. |

Factor solves return a vector for a vector right-hand side and a matrix for a
matrix right-hand side. LU requires a square factor; QR supports tall/square
least-squares solves (`m >= n`); LQ supports wide/square minimum-norm solves
(`m <= n`). A factor can also be passed to `jabr_ldiv`, `jabr_det`,
`jabr_logabsdet` and `jabr_logdet` directly.

```r
A <- matrix(c(4, 1, 1, 3), 2)
F <- jabr_cholesky(A)
x <- jabr_ldiv(F, c(1, 2))
stopifnot(max(abs(jabr_mul(A, x) - c(1, 2))) < 1e-12)
stopifnot(isTRUE(all.equal(jabr_reconstruct(F), A)))
stopifnot(abs(jabr_det(F) - 11) < 1e-12)

# In solve with a factor and a matrix right-hand side.
B <- matrix(c(1, 0, 0, 1), 2)
X <- jabr_ldiv(F, B)
stopifnot(max(abs(jabr_mul(A, X) - B)) < 1e-12)
```

## Errors and partial factors

Checked factorization failures and dimension mismatches raise R errors via
`stop()`. With `check = FALSE`, partial factors are returned with
`issuccess = FALSE` and the 1-based pivot in `info`:

```r
singular <- matrix(c(1, 2, 2, 4), 2, byrow = TRUE)
partial <- jabr_lu(singular, check = FALSE)
stopifnot(identical(partial$issuccess, FALSE), partial$info == 2L)
```

For the NumPy-style array-returning factorizations (`jabr_numpy$cholesky`,
`qr`, `lu`, `lq`, `ldlt`), see the [NumPy-style API](numpy.md#factorizations).
For the product/solve convenience functions on plain matrices, see
[Operations and workspaces](operations.md).

## Choosing a factorization

| Need | Use |
|---|---|
| Symmetric/Hermitian positive-definite system | `jabr_cholesky` (fastest, requires positive definiteness). |
| General square system or determinant/inverse | `jabr_lu` (partial pivoting), or `jabr_factorize`. |
| Symmetric indefinite system | `jabr_ldlt` (Bunch–Kaufman) or `jabr_ldlt(..., pivot = FALSE)` for unpivoted. |
| Tall/square least-squares or orthogonal factor | `jabr_qr` (optionally `pivot = TRUE`, `full = TRUE`). |
| Wide/square minimum-norm system | `jabr_lq`. |

## Eigenvalues and singular values

```r
S <- matrix(c(2, 1, 1, 2), 2)
E <- jabr_eigen(S, hermitian = TRUE)
print(E$values)                      # 1 3 (real, ascending)

G <- jabr_eigen(matrix(c(0, 1, -1, 0), 2))
print(G$values)                      # 0+1i 0-1i (general solver: complex)

M <- matrix(c(3, 4, 0, 0, 5, 0), 3)
F <- jabr_svd(M)
stopifnot(isTRUE(all.equal(jabr_reconstruct(F), M)))
print(jabr_svdvals(M))
```

The Hermitian solver uses Householder tridiagonalization and a
divide-and-conquer tridiagonal eigensolver; the general solver uses a
Hessenberg reduction and shifted QR iterations; the SVD uses Householder
bidiagonalization. An iteration that does not converge raises an R error.
Plain R matrices carry no symmetry, so pass `hermitian = TRUE` for the
symmetric/Hermitian solver.

## Sparse factorizations

`jabr_sparse_cholesky(A, check = TRUE)`, `jabr_sparse_ldlt(A)`,
`jabr_sparse_lu(A)` and `jabr_sparse_qr(A)` factor a sparse matrix once into
an opaque native handle and then solve any number of right-hand sides.

**Input.** `A` is a Matrix package `dgCMatrix` (or the complex
`zgCMatrix`), or a list with `colptr`, `rowval`, `values`, `nrow` and `ncol`.
List indices may be 0-based or 1-based: the base is taken from `colptr[1]`
(0 or 1) and `rowval` must use the same base. `colptr` has `ncol + 1` entries
ending at the number of stored values, and every row index must be in range.
Row indices must be strictly ascending within each column: unsorted or
duplicate rows stop with an error naming `jabr_sparse_canonicalize(A)`, which
returns a canonical 0-based CSC list with each column sorted and duplicate rows
summed (it also converts a row-compressed `dgRMatrix`, which the factorizations
reject; `as(A, "CsparseMatrix")` works too). Values may be double or complex
(logical values are rejected; use `as.double`).

**Copies.** The values vector is passed to libjabr as is, with no copy. The
index vectors are the one documented exception to zero-copy in the R binding:
R has no unsigned 64-bit (`size_t`) vectors, so `colptr` and `rowval` (R
integer or double vectors) are converted to the C ABI index type on each
factorization call. The conversion is O(nnz), happens inside the call and is
freed before it returns; the factor does not keep a reference to your vectors.

| Call | Factorization | Input |
|---|---|---|
| `jabr_sparse_cholesky(A, check = TRUE)` | `A = L Lᴴ` | square Hermitian positive definite; reads only the lower triangle (diagonal included), so the full matrix or its lower triangle may be passed; upper-triangle-only storage is an error |
| `jabr_sparse_ldlt(A)` | `A = L D Lᴴ`, unpivoted | square symmetric/Hermitian, lower triangle as for Cholesky; no 2×2 or symmetric pivoting, so a zero pivot fails as singular even for a nonsingular indefinite matrix |
| `jabr_sparse_lu(A)` | `A = P L U` | square, partial pivoting |
| `jabr_sparse_qr(A)` | Householder QR | `nrow >= ncol`; tall systems are solved in the least-squares sense (not rank revealing) |

The result is a `jabr_sparse_factor` list with `kind`, `type`, `rows`, `cols`,
`shape`, `info` and `issuccess`. `solve(F, b)` (or `F$solve(b)`) takes a
vector or a matrix (solved column by column). `free(F)`, `jabr_sparse_free(F)`
or `F$free()` release the handle early; a finalizer releases it otherwise.
Failures (not positive definite, singular, invalid CSC, or NaN, `NA` or `Inf`
values) raise R errors. With
`check = FALSE`, Cholesky replaces non-positive pivots instead of failing:
`F$info` is the 1-based column of the first such pivot and `F$issuccess` is
`FALSE`; such a factor does not represent `A` and its solves are meaningless.

```r
# Lower triangle of [[4, 1, 0], [1, 4, 1], [0, 1, 4]], 0-based CSC.
A <- list(
  colptr = c(0, 2, 4, 5), rowval = c(0, 1, 1, 2, 2),
  values = c(4, 1, 4, 1, 4), nrow = 3L, ncol = 3L
)
F <- jabr_sparse_cholesky(A)
solve(F, c(1, 2, 3)) # 0.1786 0.2857 0.6786
free(F)

Tall <- list(
  colptr = c(0, 4, 7), rowval = c(0, 1, 2, 3, 1, 2, 3),
  values = c(1, 1, 1, 1, 1, 2, 3), nrow = 4L, ncol = 2L
)
Q <- jabr_sparse_qr(Tall)
solve(Q, c(1, 2, 2, 4)) # least squares: 0.9 0.9
free(Q)

D <- list(colptr = c(0, 1, 2), rowval = c(0, 1), values = c(1, -1), nrow = 2L, ncol = 2L)
U <- jabr_sparse_cholesky(D, check = FALSE)
U$info # 2
U$issuccess # FALSE
free(U)
```
