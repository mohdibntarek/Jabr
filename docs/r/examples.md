# Full R example

The complete runnable R example from `r/examples/usage.R` (run it after
installing the package with `Rscript r/examples/usage.R`). It walks through
the Julia `LinearAlgebra`-style `jabr_*` API, the NumPy-style `jabr_numpy`
compatibility API, factor objects, explicit BLAS calls, workspaces/threads
and complex matrices.

```r
# Copyright (c) 2026 Mohamed Tarek. MIT License (see LICENSE).
# Jabr R usage example. After installing the package (see docs/r/index.md):
#   Rscript r/examples/usage.R
# The default installation compiles the f64 and c64 kernels automatically.

library(jabr)

cat(
  "Jabr libjabr ABI", jabr_version(), "; available types:",
  paste(jabr_available_types(), collapse = ", "), "\n"
)

# Two API styles share the same Zig kernels:
#   * Julia LinearAlgebra-style jabr_* functions (factor objects, ldiv/rdiv)
#   * NumPy-style jabr_numpy$... environment (matrix-returning linalg helpers)
#     plus top-level aliases such as jabr_matmul, jabr_solve, jabr_slogdet

# ---------------------------------------------------------------------------
# Julia LinearAlgebra-style API on plain R matrices. The functional API is
# original MIT code over the Zig kernels; it returns/accepts plain R matrices
# and vectors directly.
# ---------------------------------------------------------------------------
A <- matrix(c(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), nrow = 2, byrow = TRUE)
B <- matrix(c(1.0, 0.0, 0.0, 1.0, 1.0, 1.0), nrow = 3, byrow = TRUE)
C <- jabr_mul(A, B)
stopifnot(isTRUE(all.equal(C, matrix(c(4.0, 5.0, 10.0, 11.0),
  nrow = 2, byrow = TRUE
))))
print(C)

# Functional BLAS-3 wrappers with Julia LinearAlgebra/BLAS-style options.
stopifnot(isTRUE(all.equal(jabr_gemm(A, B, alpha = 2.0), 2.0 * C)))
G <- jabr_syrk(A, uplo = "L")
print(G)

# ---------------------------------------------------------------------------
# Dense factorizations and solves.
# ---------------------------------------------------------------------------
SPD <- matrix(c(
  4.0, 1.0, 0.0,
  1.0, 4.0, 1.0,
  0.0, 1.0, 4.0
), nrow = 3, byrow = TRUE)
rhs <- c(1.0, 2.0, 3.0)
x <- jabr_ldiv(SPD, rhs)
stopifnot(max(abs(jabr_mul(SPD, x) - rhs)) < 1e-10)
stopifnot(isTRUE(all.equal(jabr_det(SPD), 56.0)))
stopifnot(isTRUE(all.equal(jabr_logdet(jabr_cholesky(SPD)), log(56.0))))

Fc <- jabr_cholesky(SPD) # factor object
stopifnot(jabr_issuccess(Fc))
stopifnot(isTRUE(all.equal(jabr_reconstruct(Fc), SPD)))
stopifnot(max(abs(jabr_mul(Fc$L, jabr_transpose(Fc$L)) - SPD)) < 1e-10)
stopifnot(isTRUE(all.equal(jabr_ldiv(Fc, rhs), x)))
stopifnot(isTRUE(all.equal(jabr_det(Fc), 56.0)))

Fq <- jabr_qr(SPD, pivot = TRUE)
stopifnot(isTRUE(all.equal(jabr_reconstruct(Fq), SPD)))
stopifnot(isTRUE(all.equal(jabr_mul(Fq$Q, Fq$R), SPD[, Fq$p, drop = FALSE])))

Fl <- jabr_lq(A)
stopifnot(isTRUE(all.equal(jabr_reconstruct(Fl), A)))
stopifnot(isTRUE(all.equal(jabr_mul(Fl$L, Fl$Q), A)))

# Eigenvalues and singular values.
Fe <- jabr_eigen(SPD, hermitian = TRUE)
stopifnot(isTRUE(all.equal(jabr_reconstruct(Fe), SPD)))
stopifnot(all(diff(Fe$values) > 0))
Fs <- jabr_svd(A)
stopifnot(isTRUE(all.equal(jabr_reconstruct(Fs), A)))
stopifnot(isTRUE(all.equal(jabr_svdvals(A), Fs$S)))

H <- matrix(c(
  0.0, 1.0, 0.0,
  1.0, 0.0, 0.0,
  0.0, 0.0, 1.0
), nrow = 3, byrow = TRUE)
Fd <- jabr_ldlt(H, pivot = TRUE)
stopifnot(any(Fd$block2))
stopifnot(isTRUE(all.equal(jabr_reconstruct(Fd), H)))
stopifnot(isTRUE(all.equal(
  jabr_mul(jabr_mul(Fd$L, Fd$D), jabr_transpose(Fd$L)),
  H[Fd$p, Fd$p, drop = FALSE]
)))

# ---------------------------------------------------------------------------
# Norms, products and triangular solves.
# ---------------------------------------------------------------------------
stopifnot(isTRUE(all.equal(jabr_dot(rhs, rhs), sum(rhs^2))))
stopifnot(isTRUE(all.equal(jabr_norm(rhs), sqrt(sum(rhs^2)))))

L <- matrix(c(
  2.0, 0.0, 0.0,
  1.0, 1.0, 0.0,
  0.0, 3.0, 4.0
), nrow = 3, byrow = TRUE)
Y <- jabr_mul(L, SPD)
X <- jabr_trsm(L, Y, uplo = "L")
stopifnot(isTRUE(all.equal(X, SPD, tolerance = 1e-12)))
stopifnot(isTRUE(all.equal(
  as.numeric(jabr_trsv(L, rhs, uplo = "L")),
  as.numeric(jabr_ldiv(L, rhs)),
  tolerance = 1e-12
)))

# ---------------------------------------------------------------------------
# BLAS levels 1-2 and explicit options.
# ---------------------------------------------------------------------------
v <- c(1.0, 2.0, 3.0)
w <- c(4.0, 5.0, 6.0)
stopifnot(isTRUE(all.equal(jabr_dot(v, w), 32.0)))
stopifnot(isTRUE(all.equal(jabr_nrm2(v), sqrt(14.0))))
stopifnot(isTRUE(all.equal(jabr_asum(c(-1.0, 2.0)), 3.0)))
stopifnot(jabr_iamax(c(1.0, -5.0, 3.0)) == 2L)
stopifnot(isTRUE(all.equal(jabr_axpy(2.0, v, w), 2.0 * v + w)))
stopifnot(isTRUE(all.equal(jabr_scal(2.0, v), 2.0 * v)))
stopifnot(isTRUE(all.equal(
  as.numeric(jabr_gemv(A, rhs)),
  as.numeric(jabr_mul(A, rhs))
)))
stopifnot(isTRUE(all.equal(
  jabr_ger(matrix(0.0, 2, 2), c(1.0, 2.0), c(3.0, 4.0)),
  matrix(c(3.0, 6.0, 4.0, 8.0), 2, 2)
)))

# Explicit workspaces and thread count (the default workspace supports up to
# 16 threads; the worker pool starts threads lazily).
ws <- jabr_workspace("double", max_threads = 4L)
stopifnot(jabr_workspace_max_threads(ws) == 4L)
stopifnot(isTRUE(all.equal(jabr_gemm(A, B, workspace = ws), C)))
jabr_set_num_threads(2L)
stopifnot(jabr_get_num_threads() == 2L)
jabr_set_num_threads(1L)

# ---------------------------------------------------------------------------
# NumPy-style API: matrix-returning linalg helpers under jabr_numpy and
# top-level aliases.
# ---------------------------------------------------------------------------
stopifnot(isTRUE(all.equal(jabr_numpy$matmul(A, B), C)))
stopifnot(isTRUE(all.equal(jabr_numpy$dot(A, B), C)))
stopifnot(isTRUE(all.equal(jabr_matmul(A, B), C)))
stopifnot(isTRUE(all.equal(jabr_numpy$norm(rhs), sqrt(sum(rhs^2)))))
stopifnot(isTRUE(all.equal(jabr_numpy$norm(SPD, ord = 1), 6.0)))
Qp <- jabr_numpy$qr(A)
stopifnot(isTRUE(all.equal(jabr_mul(Qp$Q, Qp$R), A)))
stopifnot(isTRUE(all.equal(jabr_numpy$cholesky(SPD), Fc$L)))
stopifnot(isTRUE(all.equal(
  jabr_numpy$solve(SPD, rhs),
  jabr_solve(SPD, rhs)
)))
stopifnot(isTRUE(all.equal(jabr_numpy$det(SPD), 56.0)))
stopifnot(isTRUE(all.equal(jabr_slogdet(SPD)$logabsdet, log(56.0))))
LU <- jabr_numpy$lu(SPD)
stopifnot(isTRUE(all.equal(jabr_mul(jabr_mul(LU$P, LU$L), LU$U), SPD)))
stopifnot(isTRUE(all.equal(jabr_trace(SPD), 12.0)))
I3 <- jabr_eye(3)
stopifnot(isTRUE(all.equal(jabr_numpy$matrix_power(I3, 2L), I3)))

# ---------------------------------------------------------------------------
# Complex Hermitian matrices.
# ---------------------------------------------------------------------------
Z <- matrix(c(2, 1 + 1i, 1 - 1i, 3), nrow = 2)
b <- c(1 + 0i, 0 + 1i)
z <- jabr_ldiv(Z, b)
stopifnot(max(Mod(jabr_mul(Z, z) - b)) < 1e-10)
Fz <- jabr_cholesky(Z)
stopifnot(isTRUE(all.equal(jabr_mul(Fz$L, jabr_adjoint(Fz$L)), Z)))
stopifnot(isTRUE(all.equal(jabr_ldiv(Fz, b), z)))
print(jabr_available_types())

cat("All R examples passed.\n")
```
