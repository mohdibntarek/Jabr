# NumPy-style API

The exported `jabr_numpy` environment mirrors NumPy's linear algebra surface
where the Zig backend supports it. It sits alongside the Julia
`LinearAlgebra`-style `jabr_*` functions and calls the same kernels on plain R
matrices and vectors. Pivots and permutations are **1-based** in R.

## Arrays and creation

| `jabr_numpy` entry | Meaning |
|---|---|
| `array(a, dtype = NULL)`, `asarray(a, dtype = NULL)` | Convert a matrix/vector to the requested R double or complex type; `dtype` accepts `"double"`/`"f64"` or `"complex"`/`"c64"`. |
| `eye(N, M = NULL, k = 0L, dtype = "double")` | `N × M` identity/offset-diagonal matrix (superdiagonal for positive offset `k`). |
| `identity(n, dtype = "double")` | `n × n` identity matrix. |

Top-level aliases `jabr_array`, `jabr_asarray`, `jabr_eye` and
`jabr_identity` do not conflict with the Julia-style constructors.

## Products, norms and reductions

| `jabr_numpy` entry | Meaning |
|---|---|
| `matmul(a, b, out = NULL)` | NumPy `matmul` shape rules for vectors and 2-D matrices: vector·vector is a scalar, vector·matrix/matrix·vector are vectors, matrix·matrix is a matrix. |
| `dot(a, b, out = NULL)` | NumPy `dot` (no conjugation); vector-vector scalar, vector-matrix/matrix-vector/matrix-matrix as in NumPy. |
| `vdot(x, y)` | Flattened conjugate inner product `sum(conj(x) * y)`. |
| `inner(a, b)` | Inner product of vectors; `a %*% t(b)` for matrices. |
| `outer(a, b)` | Flattened outer product via Zig GER. |
| `trace(a, offset = 0L)` | Sum along a diagonal (offset supported). |
| `cross(a, b)` | Three-element cross product. |
| `norm(x, ord = NULL, axis = NULL, keepdims = FALSE)` | NumPy norm orders and axis-wise norms; matrix spectral/nuclear orders use an SVD. Empty inputs follow NumPy 2: max-type orders (including matrix `2` and `"nuc"`) give `0`, min-type orders (`-Inf`, matrix `-1`/`-2`) error, negative vector orders give `Inf`. Results are real (double) for complex input; `keepdims = TRUE` without `axis` returns a 1×1 matrix. |
| `matrix_power(a, n)` | Integer matrix power, including `n = 0` and negative `n`. |
| `multi_dot(list)` | Chained product of a list of matrices. |

`out` must have the expected shape and is returned; inputs are not mutated in
the high-level `jabr_*` API.

```r
A <- matrix(c(1, 2, 3, 4, 5, 6), 2, byrow = TRUE)
B <- matrix(c(1, 0, 0, 1, 1, 1), 3, byrow = TRUE)
v <- c(1, 2, 3)

print(jabr_numpy$matmul(A, B))       # 2 x 2
print(jabr_numpy$dot(A, B))          # same 2 x 2 product
print(jabr_numpy$matmul(v, A))       # vector [7 10]
print(jabr_numpy$matmul(v, v))       # scalar 14
print(jabr_numpy$norm(A))            # Frobenius norm
print(jabr_numpy$trace(matrix(c(4, 1, 1, 3), 2)))
```

`norm` accepts vector orders (`NULL`/`2`, `1`, `Inf`, `-Inf`, `0`, finite
`p`), matrix Frobenius (`NULL`/`"fro"`), `1`/-`1`/`Inf`/-`Inf`, and
`axis = 0`/`1` with `keepdims`; spectral (`2`, `-2`) and nuclear (`"nuc"`)
matrix norms use Jabr's singular values. All functions accept vectors or
2-D matrices and reject higher-dimensional arrays.

## Factorizations

| `jabr_numpy` entry | Result |
|---|---|
| `solve(a, b)` | Solve `a x = b` via LU (`jabr_ldiv`); preserves vector/matrix RHS shape. |
| `inv(a)` | Inverse via LU. |
| `det(a)` | Determinant via LU. |
| `slogdet(a)` | `list(sign, logabsdet)`; a singular matrix returns `sign = 0`, `logabsdet = -Inf`. |
| `cholesky(a, upper = FALSE)` | Lower `L` (or upper `U` when `upper = TRUE`) as a matrix. |
| `qr(a, mode = "reduced", pivot = FALSE)` | `mode` is `"reduced"` or `"complete"` (`list(Q, R)`), `"r"` (`R` only), or `"raw"` (`list(h, tau)`); with `pivot = TRUE` includes `p` (`list(R, p)` for `"r"`). |
| `lu(a)` | `list(P, L, U, p)` with `P L U = A` and 1-based `p`. |
| `lq(a)` | `list(L, Q)` with `A = L Q`. |
| `ldlt(a, uplo = "U", pivot = TRUE, hermitian = NULL)` | `list(L, D, p)` with `A[p, p] = L D Lᴴ` and 1-based `p`. |
| `eig(a)` / `eigvals(a)` | General eigenpairs `list(values, vectors)` / eigenvalues, complex (also for real input, as in NumPy >= 2.6). |
| `eigh(a, UPLO = "L")` / `eigvalsh(a, UPLO = "L")` | Symmetric/Hermitian eigenpairs / eigenvalues from the `UPLO` triangle: real ascending values, orthonormal vectors. |
| `svd(a, full_matrices = TRUE, compute_uv = TRUE)` / `svdvals(a)` | `list(U, S, Vh)` (thin with `full_matrices = FALSE`) or the descending singular values. |
| `cond(a, p = NULL)`, `matrix_rank(a, tol = NULL)`, `pinv(a, rcond = NULL)` | Condition number, numerical rank and pseudo-inverse from Jabr's SVD. |

Top-level aliases include `jabr_matmul`, `jabr_solve`, `jabr_slogdet`,
`jabr_inner`, `jabr_trace`, `jabr_cross`, `jabr_matrix_power`,
`jabr_multi_dot`, `jabr_eye`, `jabr_identity`, `jabr_array` and
`jabr_asarray`.

```r
A <- matrix(c(4, 1, 1, 3), 2)
b <- c(1, 2)
x <- jabr_numpy$solve(A, b)
L <- jabr_numpy$cholesky(A)
QR <- jabr_numpy$qr(A)
LU <- jabr_numpy$lu(A)
LD <- jabr_numpy$ldlt(A)
SD <- jabr_numpy$slogdet(A)
stopifnot(max(abs(A %*% x - b)) < 1e-12)
print(L); print(QR$R); print(LU$P); print(LD$D); print(SD)
```

The NumPy-style `cholesky` and `ldlt` always read the upper triangle of a
dense matrix (unless `uplo` is passed to `ldlt`); wrap input with the
appropriate symmetry in mind, or use the Julia-style constructors in
[Factorizations](factorizations.md) for explicit `uplo = "L"` control.

## Julia `LinearAlgebra`-style vs NumPy-style

| Operation | Julia `LinearAlgebra`-style (`jabr_*`) | NumPy-style (`jabr_numpy$...`) |
|---|---|---|
| Product | `jabr_mul(A, B)` returns matrix/`1 x 1` for vector-vector | `matmul(A, B)` follows NumPy scalar/vector/matrix shapes |
| Solve | `jabr_ldiv(A, b)` / `jabr_rdiv(B, A)` | `solve(A, b)` |
| Cholesky | `jabr_cholesky(A)` returns a factor object | `cholesky(A)` returns `L` (or `U`) matrix |
| LU | `jabr_lu(A)` returns `LUFactor`-like list | `lu(A)` returns `list(P, L, U, p)` |
| Eigen | `jabr_eigen(A, hermitian = TRUE)` returns a factor object | `eigh(A)` / `eig(A)` return `list(values, vectors)` |
| SVD | `jabr_svd(A)` returns a thin factor object | `svd(A)` returns full `list(U, S, Vh)` |
| QR | `jabr_qr(A)` returns factor object | `qr(A)` returns `list(Q, R)` (plus `p` when pivoted) |
| LDLT | `jabr_ldlt(A)` returns factor object | `ldlt(A)` returns `list(L, D, p)` |
| LQ | `jabr_lq(A)` returns factor object | `lq(A)` returns `list(L, Q)` |
| Determinant | `jabr_det(A)`, `jabr_logabsdet(A)` | `det(A)`, `slogdet(A)` |
| Dot | `jabr_dot(x, y)` (unconjugated), `jabr_dotc`/`jabr_vdot` (conjugated) | `dot` (unconjugated), `vdot` (conjugated) |
| Norm | `jabr_norm(x)` (Frobenius default; Julia-style norm types) | `norm(x, ord, axis, keepdims)` (NumPy orders) |

## Scope and limits

Jabr implements dense linear algebra: matrices, BLAS levels 1–3, dense
Cholesky/LDLT/LU/QR/LQ, solves, norms and basic array helpers. There are no
SVD, eigenvalue, Schur or matrix-rank kernels, so NumPy routines such as
`svd`, `eig`, `eigvals`, `cond`, `pinv` and the spectral/nuclear matrix norms
are intentionally absent. Higher-dimensional arrays and broadcasting are not
supported; inputs are R vectors or 2-D matrices.

## Errors

Invalid shapes, unsupported norms, real-only operations on complex data and
singular checked factorizations raise R errors via `stop()`. See
[Operations and workspaces](operations.md#errors-and-library-information) for
library/workspace controls and [Factorizations](factorizations.md) for
factor error handling.
