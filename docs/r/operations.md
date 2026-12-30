# Operations and factorizations

The R package exposes two syntax styles over the same Zig kernels:

- **Julia `LinearAlgebra` syntax (MIT):** dense factorizations are
  `jabr_cholesky`, `jabr_ldlt`, `jabr_bunchkaufman`, `jabr_lu`, `jabr_qr`,
  `jabr_lq` and `jabr_factorize`; division is `jabr_ldiv` / `jabr_rdiv`;
  multiplication is `jabr_mul`; and BLAS verbs follow the usual BLAS names
  (`gemm`, `syrk`, `trsm`, ...). Factor constructors return list-like
  `jabr_factor` objects.
- **NumPy-style syntax:** the exported `jabr_numpy` environment provides
  matrix-returning helpers (`matmul`, `dot`, `vdot`, `inner`, `outer`,
  `trace`, `cross`, `norm`, `solve`, `inv`, `det`, `slogdet`, `cholesky`,
  `qr`, `lu`, `lq`, `ldlt`, `matrix_power`, `multi_dot`, `array`, `asarray`,
  `eye`, `identity`), with top-level aliases such as `jabr_matmul`,
  `jabr_solve`, `jabr_slogdet`, `jabr_inner`, `jabr_trace`,
  `jabr_matrix_power` and `jabr_multi_dot`.

Matrices are plain R double or complex matrices, and vector/matrix shapes
follow ordinary linear algebra rules. All code in this package is MIT
licensed.

## Functional API

| Function | Meaning |
|---|---|
| `jabr_mul(A, B, alpha = 1)` | matrix product, including vector/matrix and vector/vector forms |
| `jabr_transpose(A)`, `jabr_adjoint(A)` | transpose / conjugate transpose |
| `jabr_ldiv(A, B, assume_a = "gen", lower = FALSE, check = TRUE)` | solve `A X = B` (Julia `ldiv` style); accepts a matrix or factor; `assume_a = "pos"` uses Cholesky, `"sym"`/`"herm"` uses LDLT |
| `jabr_rdiv(B, A, check = TRUE)` | solve `X A = B` (Julia `rdiv` style) |
| `jabr_inv(A)` | inverse via LU |
| `jabr_det(A)`, `jabr_logabsdet(A)`, `jabr_logdet(A)` | determinant, `(logabsdet, sign)` pair and real log-determinant |
| `jabr_norm(x, type = "F")` | Frobenius/2-norm (`"F"`), one-norm (`"O"`), infinity-norm (`"I"`), max (`"M"`); spectral `"2"` needs an SVD and is not implemented |
| `jabr_outer(a, b)` | outer product via Zig GER |
| `jabr_dot(x, y)`, `jabr_dotc(x, y)` | inner products (unconjugated/conjugated) |
| `jabr_cholesky(A, uplo = "U")` | `jabr_cholesky` factor object (`A = L Lᴴ`) |
| `jabr_ldlt(A, uplo = "U", pivot = TRUE, hermitian = NULL)` | Bunch–Kaufman or unpivoted LDLT factor object |
| `jabr_bunchkaufman(A)` | alias for `jabr_ldlt(..., pivot = TRUE)` |
| `jabr_lu(A)`, `jabr_factorize(A)` | LU factor object |
| `jabr_qr(A, pivot = FALSE, full = FALSE)` | QR factor object (`A[, p] = Q R`) |
| `jabr_lq(A)` | LQ factor object (`A = L Q`) |
| `jabr_trsm(A, X, ...)`, `jabr_trmm(A, X, ...)` | triangular solve/product via BLAS TRSM/TRMM |
| `jabr_reconstruct(F)`, `jabr_issuccess(F)` | factor reconstruction and status |

## NumPy-style API

The `jabr_numpy` environment mirrors NumPy's linear algebra surface where the
backend supports it:

| `jabr_numpy` entry | Result |
|---|---|
| `matmul`, `dot` | vector/vector scalar, vector/matrix vector, matrix/matrix matrix; optional `out` for `matmul`/`dot` |
| `vdot(x, y)` | flattened conjugate inner product scalar |
| `inner`, `outer` | inner and outer products |
| `trace(a, offset = 0)` | sum along a diagonal (offset supported) |
| `cross(a, b)` | 3-element cross product |
| `norm(x, ord = NULL, axis = NULL, keepdims = FALSE)` | NumPy norm orders and axis-wise norms (`jabr_norm` also accepts these arguments) |
| `matrix_power(a, n)`, `multi_dot(list)` | matrix power (including negative `n`) and chained product |
| `solve(a, b)`, `inv(a)` | LU solve and inverse |
| `det(a)`, `slogdet(a)` | determinant and `list(sign, logabsdet)` |
| `cholesky(a, upper = FALSE)` | lower `L` (or `U`) matrix |
| `qr(a, mode = "reduced", pivot = FALSE)` | `list(Q, R)` (also `mode = "complete"`, `"r"`, `"raw"`, optional `p`) |
| `lu(a)`, `lq(a)`, `ldlt(a)` | `list(P, L, U, p)`, `list(L, Q)`, `list(L, D, p)` |
| `array`, `asarray`, `eye`, `identity` | basic R matrix constructors/coercion |

Top-level aliases: `jabr_matmul`, `jabr_solve`, `jabr_slogdet`,
`jabr_inner`, `jabr_trace`, `jabr_cross`, `jabr_matrix_power`,
`jabr_multi_dot`, `jabr_eye`, `jabr_identity`, `jabr_array` and
`jabr_asarray`. Spectral/nuclear matrix norms and SVD/eigen-dependent NumPy
routines are not available because Jabr does not implement an SVD.

## Factor objects

The constructors return list-like factor objects with class `<kind>`,
`"jabr_factor"`, `"list"`. Factor matrices are plain R matrices and
pivot/permutation arrays are 1-based:

| Factor | Fields |
|---|---|
| `jabr_cholesky` | `L`, `U` (`Lᴴ`), `factors`, `info`, `uplo`, `issuccess` |
| `jabr_ldlt` | `L` (unit lower), `D`, `p`/`perm` (1-based), `block2`, `hermitian`, `info`, `uplo`, `issuccess` |
| `jabr_lu` | `L`, `U`, `factors`, `p`/`perm` (1-based), `ipiv` (1-based row swaps), `info`, `issuccess` |
| `jabr_qr` | `Q`, `R`, `factors`, `tau`, `p`/`perm` (1-based column permutation), `pivoted`, `full`, `info`, `issuccess` |
| `jabr_lq` | `L`, `Q`, `factors`, `qr`, `tau`, `info`, `issuccess` |

Methods:

- `jabr_ldiv(F, b, threads = NULL, workspace = NULL)` — solve with a factor.
  A vector `b` returns a vector; a matrix `b` returns a matrix.
- `jabr_reconstruct(F)` — reconstruct the original matrix, undoing
  pivots/permutations.
- `jabr_det(F)` / `jabr_logabsdet(F)` / `jabr_logdet(F)` — determinant and
  log-determinants (square factors only).
- `jabr_issuccess(F)` — `TRUE` when `info == 0`.

Factor solves use the Zig TRSM kernels. LU requires a square factor; QR
supports tall/square least-squares solves (`m >= n`); LQ supports wide/square
minimum-norm solves (`m <= n`). With `check = TRUE` (default), singular LU/LDLT
pivots and non-positive Cholesky pivots raise R errors. With `check = FALSE`,
the partial factor is returned with `issuccess = FALSE` and the 1-based bad
pivot in `info`.

```r
A <- matrix(c(4, 1, 1, 3), 2)
F <- jabr_cholesky(A)
stopifnot(isTRUE(all.equal(jabr_mul(F$L, jabr_adjoint(F$L)), A)))
x <- jabr_ldiv(F, c(1, 2))

M <- matrix(c(1, 2, 3, 4, 5, 6), 2, byrow = TRUE)
Q <- jabr_qr(M, pivot = TRUE)
stopifnot(isTRUE(all.equal(jabr_mul(Q$Q, Q$R), M[, Q$p, drop = FALSE])))
```

## Complex matrices

R complex matrices (`complex128`, matching Zig's `c64`) use the same API:
products, solves, Hermitian Cholesky/LDLT, unitary QR/LQ and all BLAS
wrappers dispatch to the `c64` kernels. Real matrices are promoted to complex
when an operand or scalar is complex:

```r
Z <- matrix(c(2, 1 + 1i, 1 - 1i, 3), 2)
b <- c(1 + 0i, 0 + 1i)
z <- jabr_ldiv(Z, b)
stopifnot(max(Mod(jabr_mul(Z, z) - b)) < 1e-10)
```

## Threads, workspaces and library information

Level-3 routines and factorizations take `threads` and `workspace` arguments.
The default workspace is created lazily per scalar type with up to 16 threads;
`jabr_workspace(dtype = c("double", "complex"), max_threads = 16)` creates an
explicit workspace for concurrent or configured use. `jabr_set_num_threads(n)`
and `jabr_get_num_threads()` set the default thread count (default 1), and
`jabr_workspace_max_threads(ws)` reports a workspace's limit.

`jabr_version()` returns the C ABI version (3), `jabr_has_type(tag)` tests a
scalar type tag such as `"f64"` or `"c64"`, and `jabr_available_types()` lists
the compiled tags. The R package always links the `f64` and `c64` entry
points; extra types can be compiled with `JABR_R_TYPES` (or `JABR_TYPES`).

## Building the Zig library

Installation runs the bundled `configure` script, which executes
`zig build lib -Dtypes=f64,c64` with the Zig compiler found via `JABR_ZIG`,
`ZIG` or `PATH`. Like `Jabr.Zig` and the Python build hook, a fresh
`native/zig-out/lib/libjabr.a` with a matching `.jabr-types` marker is reused
when present; set `JABR_REBUILD=1` to force a rebuild. Zig's default target is
the host architecture/OS/ABI, so the build is local and architecture
independent; the static archive is linked into the R package. If `JABR_LIB`
points at a prebuilt `libjabr.a`, that archive is used instead. In a
repository checkout the build source is `native/`; in a standalone source
tarball it is `tools/native/` inside the R package.
