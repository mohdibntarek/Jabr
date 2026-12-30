# Dense factorizations

The R wrapper exposes dense Cholesky, LDLT (Bunch–Kaufman pivoted or
unpivoted), LU (partial pivoting), QR (optional column pivoting) and LQ
factorizations. Constructors return list-like factor objects with class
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
| `jabr_qr(A, pivot = FALSE, full = FALSE, threads = NULL, workspace = NULL)` | `A[, p] = Q R` | Optional Buser–Golub column pivoting and full `Q`; `jabr_qr_factor` alias. |
| `jabr_lq(A, threads = NULL, workspace = NULL)` | `A = L Q` | Computed from the QR of `Aᴴ`. |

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
| `jabr_reconstruct(F)` | Reconstruct the original matrix, undoing pivots/permutations. |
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
