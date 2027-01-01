# Copyright (c) 2026 Mohamed Tarek. MIT License (see LICENSE).
# R test suite (no testthat dependency) run by R CMD check.
library(jabr)

same <- function(a, b, tolerance = 1e-9) {
  if (xor(is.null(dim(a)), is.null(dim(b)))) {
    a <- as.vector(a)
    b <- as.vector(b)
  }
  isTRUE(all.equal(unname(a), unname(b),
    tolerance = tolerance, check.attributes = FALSE
  ))
}
ref_mul <- function(A, B) {
  m <- nrow(A)
  k <- ncol(A)
  n <- ncol(B)
  stopifnot(k == nrow(B))
  out <- if (is.complex(A) || is.complex(B)) {
    matrix(complex(length.out = m * n), m, n)
  } else {
    matrix(numeric(m * n), m, n)
  }
  for (i in seq_len(m)) {
    for (j in seq_len(n)) {
      out[i, j] <- sum(A[i, ] * B[, j])
    }
  }
  out
}
ref_t <- function(A) {
  out <- matrix(A[1], nrow = ncol(A), ncol = nrow(A))
  for (i in seq_len(nrow(A))) {
    for (j in seq_len(ncol(A))) out[j, i] <- A[i, j]
  }
  out
}
ref_adj <- function(A) {
  out <- ref_t(A)
  if (is.complex(out)) out <- Conj(out)
  out
}
ref_identity <- function(n, complex = FALSE) {
  out <- if (complex) {
    matrix(complex(length.out = n * n), n, n)
  } else {
    matrix(numeric(n * n), n, n)
  }
  if (n > 0L) {
    one <- if (complex) 1 + 0i else 1
    for (i in seq_len(n)) out[i, i] <- one
  }
  out
}
check <- function(name, condition) {
  if (!isTRUE(condition)) {
    stop(sprintf("jabr test failed: %s", name), call. = FALSE)
  }
}

check("abi version", jabr_version() == 4L)
check("types available", jabr_has_type("f64") && jabr_has_type("c64"))
check("workspace", {
  ws <- jabr_workspace("double", max_threads = 2L)
  inherits(ws, "jabr_workspace") && jabr_workspace_max_threads(ws) == 2L
})
check("threads option", {
  old <- jabr_get_num_threads()
  jabr_set_num_threads(2L)
  ok <- jabr_get_num_threads() == 2L
  jabr_set_num_threads(old)
  ok
})

# ---- Multiplication and norms --------------------------------------------
A <- matrix(c(1, 2, 3, 4, 5, 6), 2, byrow = TRUE)
B <- matrix(c(1, 0, 0, 1, 1, 1), 3, byrow = TRUE)
check("matrix product", same(jabr_mul(A, B), ref_mul(A, B)))
check("vector products", {
  v <- c(1, 2, 3)
  w <- c(4, 5, 6)
  same(jabr_mul(v, w), matrix(32, 1, 1)) &&
    same(jabr_mul(A, v), ref_mul(A, matrix(v, ncol = 1))) &&
    same(jabr_mul(w, B), ref_mul(matrix(w, nrow = 1), B))
})
check("outer", same(
  jabr_outer(c(1, 2), c(3, 4)),
  matrix(c(3, 6, 4, 8), 2, 2)
))
check("norms", {
  M <- matrix(c(1, 2, 3, 4), 2, 2)
  isTRUE(all.equal(jabr_norm(c(3, 4)), 5)) &&
    isTRUE(all.equal(jabr_norm(M, "F"), sqrt(30))) &&
    isTRUE(all.equal(jabr_norm(M, "O"), 7)) &&
    isTRUE(all.equal(jabr_norm(M, "I"), 6)) &&
    isTRUE(all.equal(jabr_norm(M, "M"), 4)) &&
    isTRUE(all.equal(jabr_norm(M, "2"), max(svd(M)$d))) &&
    isTRUE(all.equal(jabr_numpy$norm(M, "nuc"), sum(svd(M)$d))) &&
    isTRUE(all.equal(jabr_numpy$norm(M, -2), min(svd(M)$d)))
})

# ---- BLAS level 3 ---------------------------------------------------------
set.seed(123)
X <- matrix(rnorm(24), 4, 6)
Y <- matrix(rnorm(24), 6, 4)
C0 <- matrix(rnorm(16), 4, 4)
check("gemm", same(jabr_gemm(X, Y), ref_mul(X, Y)))
check(
  "gemm alpha beta C",
  same(
    jabr_gemm(X, Y, alpha = 2, beta = 3, C = C0),
    2 * ref_mul(X, Y) + 3 * C0
  )
)
check(
  "gemm trans",
  same(
    jabr_gemm(X, Y, trans_a = "T", trans_b = "T"),
    ref_mul(ref_t(X), ref_t(Y))
  )
)
check("gemmt", {
  P <- ref_mul(X, ref_t(X))
  C <- matrix(5, 4, 4)
  got <- jabr_gemmt(X, ref_t(X), beta = 1, uplo = "L", C = C)
  want <- matrix(5, 4, 4)
  want[lower.tri(want, diag = TRUE)] <- (P + 5)[lower.tri(P, diag = TRUE)]
  same(got, want)
})
check("syrk", {
  got <- jabr_syrk(X, uplo = "L")
  want <- ref_mul(X, ref_t(X))
  want[upper.tri(want)] <- 0
  same(got, want)
})
check("syrk transposed", {
  got <- jabr_syrk(X, trans = "T", uplo = "U")
  want <- ref_mul(ref_t(X), X)
  want[lower.tri(want)] <- 0
  same(got, want)
})
check("syr2k", {
  Y2 <- matrix(rnorm(24), 4, 6)
  got <- jabr_syr2k(X, Y2, uplo = "L")
  want <- ref_mul(X, ref_t(Y2)) + ref_mul(Y2, ref_t(X))
  want[upper.tri(want)] <- 0
  same(got, want)
})
check("symm", {
  S <- matrix(rnorm(16), 4, 4)
  S <- S + ref_t(S)
  Z <- matrix(rnorm(12), 4, 3)
  same(jabr_symm(S, Z), ref_mul(S, Z)) &&
    same(jabr_symm(S, ref_t(Z), side = "R"), ref_mul(ref_t(Z), S))
})
check("trmm trsm", {
  T <- matrix(rnorm(16), 4, 4)
  T[upper.tri(T)] <- 0
  for (i in 1:4) T[i, i] <- T[i, i] + 4
  Z <- matrix(rnorm(12), 4, 3)
  same(jabr_trmm(T, Z, uplo = "L"), ref_mul(T, Z)) &&
    same(jabr_trsm(T, jabr_trmm(T, Z, uplo = "L"), uplo = "L"), Z) &&
    same(
      jabr_trmm(T, ref_t(Z), side = "R", uplo = "L"),
      ref_mul(ref_t(Z), T)
    )
})

# ---- BLAS levels 1 and 2 --------------------------------------------------
x <- c(1, -2, 3, 0.5)
y <- c(4, 5, -6, 7)
check("dot", isTRUE(all.equal(jabr_dot(x, y), sum(x * y))))
check("dotc", isTRUE(all.equal(
  jabr_dotc(c(1 + 1i, 2), c(3, 4 - 1i)),
  sum(Conj(c(1 + 1i, 2)) * c(3, 4 - 1i))
)))
check("norms level 1", isTRUE(all.equal(jabr_nrm2(x), sqrt(sum(x^2)))) &&
  isTRUE(all.equal(jabr_asum(x), sum(abs(x)))) &&
  jabr_iamax(x) == which.max(abs(x)))
check("axpy scal", same(jabr_axpy(2, x, y), 2 * x + y) &&
  same(jabr_scal(2, x), 2 * x) &&
  same(jabr_axpby(2, x, 3, y), 2 * x + 3 * y))
check("swap rot", {
  s <- jabr_swap(x, y)
  r <- jabr_rot(x, y, 0.6, 0.8)
  isTRUE(all.equal(s$x, y)) && isTRUE(all.equal(s$y, x)) &&
    isTRUE(all.equal(r$x, 0.6 * x + 0.8 * y)) &&
    isTRUE(all.equal(r$y, 0.6 * y - 0.8 * x))
})
check("ger syr syr2", {
  ref_outer <- function(a, b) {
    out <- matrix(0, length(a), length(b))
    for (i in seq_along(a)) for (j in seq_along(b)) out[i, j] <- a[i] * b[j]
    out
  }
  G <- jabr_ger(matrix(0, 4, 3), x, y[1:3])
  S0 <- matrix(0, 4, 4)
  S <- jabr_syr(S0, x, uplo = "U")
  S2 <- jabr_syr2(S0, x, y, uplo = "L")
  want_s <- ref_outer(x, x)
  want_s[lower.tri(want_s)] <- 0
  want_s2 <- ref_outer(x, y) + ref_outer(y, x)
  want_s2[upper.tri(want_s2)] <- 0
  same(G, ref_outer(x, y[1:3])) && same(S, want_s) && same(S2, want_s2)
})
check("gemv", {
  X <- matrix(rnorm(12), 3, 4)
  z <- rnorm(4)
  same(jabr_gemv(X, z), ref_mul(X, matrix(z, ncol = 1))) &&
    same(
      jabr_gemv(X, c(1, 2, 3), trans = "T"),
      ref_mul(ref_t(X), matrix(c(1, 2, 3), ncol = 1))
    )
})
check("symv", {
  S <- matrix(rnorm(9), 3, 3)
  S <- S + ref_t(S)
  same(
    jabr_symv(S, c(1, 2, 3)),
    ref_mul(S, matrix(c(1, 2, 3), ncol = 1))
  )
})
check("trmv trsv", {
  T <- matrix(rnorm(9), 3, 3)
  T[upper.tri(T)] <- 0
  for (i in 1:3) T[i, i] <- T[i, i] + 3
  v <- c(1, 2, 3)
  y <- as.numeric(jabr_trmv(T, v, uplo = "L"))
  same(y, ref_mul(T, matrix(v, ncol = 1))) &&
    same(jabr_trsv(T, y, uplo = "L"), v)
})
check("packed symmetric", {
  ap <- c(4, 1, 3)
  S <- matrix(c(4, 1, 1, 3), 2)
  same(
    jabr_spmv(ap, 2, c(1, 1), uplo = "L"),
    as.numeric(ref_mul(S, matrix(c(1, 1), ncol = 1)))
  ) &&
    isTRUE(all.equal(
      jabr_spr(numeric(3), 2, c(1, 2), uplo = "L"),
      c(1, 2, 4)
    ))
})
check("packed triangular", {
  ap <- c(2, 1, 3)
  L <- matrix(c(2, 1, 0, 3), 2)
  same(
    jabr_tpmv(ap, 2, c(1, 1), uplo = "L"),
    as.numeric(ref_mul(L, matrix(c(1, 1), ncol = 1)))
  ) &&
    same(jabr_tpsv(ap, 2, c(2, 4), uplo = "L"), c(1, 1))
})
check("band gemv", {
  ab <- matrix(c(0, 1, 3, 2, 4, 6, 5, 7, 0), 3, 3)
  Amat <- matrix(c(1, 3, 0, 2, 4, 6, 0, 5, 7), 3, 3)
  same(
    jabr_gbmv(ab, 3, 1, 1, c(1, 1, 1)),
    as.numeric(ref_mul(Amat, matrix(c(1, 1, 1), ncol = 1)))
  )
})

# ---- Solves, inverses and determinants -----------------------------------
M <- matrix(c(4, 1, 1, 3), 2)
b <- c(1, 2)
check("ldiv", {
  sol <- jabr_ldiv(M, b)
  same(ref_mul(M, matrix(sol, ncol = 1)), matrix(b, ncol = 1))
})
check("ldiv matrix rhs", {
  B <- matrix(c(1, 2, 3, 4), 2, 2)
  sol <- jabr_ldiv(M, B)
  same(ref_mul(M, sol), B)
})
check("ldiv pos", {
  sol <- jabr_ldiv(M, b, assume_a = "pos")
  same(ref_mul(M, matrix(sol, ncol = 1)), matrix(b, ncol = 1))
})
check("ldiv assume_a sym is complex symmetric", {
  # "sym" factored a complex symmetric matrix as Hermitian.
  S <- matrix(c(2, 1 + 1i, 1 + 1i, 3), 2)
  H <- matrix(c(2, 1 - 1i, 1 + 1i, 3), 2)
  rhs <- c(1, 2i)
  ok <- TRUE
  for (lower in c(FALSE, TRUE)) {
    xs <- jabr_ldiv(S, rhs, assume_a = "sym", lower = lower)
    xh <- jabr_ldiv(H, rhs, assume_a = "herm", lower = lower)
    ok <- ok && same(ref_mul(S, matrix(xs, ncol = 1)), matrix(rhs, ncol = 1)) &&
      same(ref_mul(H, matrix(xh, ncol = 1)), matrix(rhs, ncol = 1))
  }
  ok && same(ref_mul(S, jabr_inv(S, assume_a = "sym")), diag(2))
})
check("rdiv", {
  B <- matrix(c(1, 2, 3, 4), 2, 2)
  sol <- jabr_rdiv(B, M)
  same(ref_mul(sol, M), B)
})
check("inverse", {
  inv <- jabr_inv(M)
  same(ref_mul(M, inv), ref_identity(2)) &&
    same(ref_mul(inv, M), ref_identity(2))
})
check("det and logabsdet", {
  isTRUE(all.equal(jabr_det(M), 11)) &&
    isTRUE(all.equal(jabr_det(jabr_lu(M)), 11)) &&
    isTRUE(all.equal(jabr_logdet(jabr_cholesky(M)), log(11))) &&
    isTRUE(all.equal(jabr_logabsdet(M)$logabsdet, log(11))) &&
    isTRUE(all.equal(jabr_logabsdet(M)$sign, 1))
})
check("logabsdet keeps the sign of an infinite pivot", {
  r <- jabr_logabsdet(diag(c(-Inf, 1)))
  z <- jabr_logabsdet(diag(complex(real = c(Inf, 1), imaginary = c(Inf, 0))))
  identical(r$sign, -1L) && r$logabsdet == Inf &&
    isTRUE(all.equal(z$sign, complex(real = sqrt(0.5), imaginary = sqrt(0.5)))) &&
    z$logabsdet == Inf
})
check("logabsdet does not overflow or underflow", {
  big <- jabr_logabsdet(diag(10, 400))
  small <- jabr_logabsdet(diag(0.1, 400))
  neg <- jabr_logabsdet(diag(c(-10, rep(10, 399))))
  sing <- jabr_logabsdet(matrix(c(1, 2, 2, 4), 2))
  isTRUE(all.equal(big$logabsdet, 400 * log(10))) && big$sign == 1 &&
    isTRUE(all.equal(small$logabsdet, 400 * log(0.1))) && small$sign == 1 &&
    isTRUE(all.equal(neg$logabsdet, 400 * log(10))) && neg$sign == -1 &&
    sing$logabsdet == -Inf && sing$sign == 0 &&
    isTRUE(all.equal(jabr_logabsdet(jabr_qr(M))$logabsdet, log(11))) &&
    isTRUE(all.equal(jabr_logabsdet(jabr_ldlt(M))$logabsdet, log(11))) &&
    isTRUE(all.equal(jabr_det(jabr_qr(M)), 11)) &&
    isTRUE(all.equal(jabr_det(jabr_ldlt(M)), 11)) &&
    isTRUE(all.equal(jabr_det(jabr_cholesky(M)), 11))
})
check("complex logdet", {
  isTRUE(all.equal(jabr_logdet(diag(c(2 + 0i, 3 + 0i))), complex(real = log(6), imaginary = 0))) &&
    isTRUE(all.equal(jabr_logdet(matrix(1i, 1, 1)), complex(real = 0, imaginary = pi / 2))) &&
    Re(jabr_logdet(matrix(0 + 0i, 2, 2))) == -Inf
})
check("foreign external pointers are not workspaces", {
  fake <- structure(new("externalptr"), class = "jabr_workspace")
  inherits(try(jabr_gemm(M, M, workspace = fake), silent = TRUE), "try-error")
})
check("NaN input gives a NaN log-determinant", {
  res <- jabr_logabsdet(matrix(c(NaN, 1, 1, 1), 2))
  is.nan(res$logabsdet) && is.nan(jabr_logdet(matrix(c(NaN, 1, 1, 1), 2)))
})
check("a zero pivot with an infinite one gives NaN", {
  res <- jabr_logabsdet(matrix(c(Inf, 0, 0, 0), 2))
  is.nan(res$logabsdet) && is.nan(res$sign)
})
check("factor solve", {
  F <- jabr_lu(M)
  same(jabr_ldiv(F, b), jabr_ldiv(M, b))
})

# ---- Factorizations -------------------------------------------------------
for (kind in c("lu", "qr", "lq", "chol", "ldlt")) {
  F <- switch(kind,
    lu = jabr_lu(M),
    qr = jabr_qr(M, pivot = TRUE),
    lq = jabr_lq(M),
    chol = jabr_cholesky(M),
    ldlt = jabr_ldlt(M)
  )
  check(paste("factor reconstruct", kind), same(jabr_reconstruct(F), M))
  check(paste("factor solve", kind), {
    sol <- jabr_ldiv(F, b)
    same(ref_mul(M, matrix(sol, ncol = 1)), matrix(b, ncol = 1))
  })
  check(paste("factor determinant", kind), isTRUE(all.equal(jabr_det(F), 11)))
  check(paste("factor success", kind), jabr_issuccess(F))
}
check("LU pivoted", {
  set.seed(7)
  A <- matrix(rnorm(36), 6, 6)
  A[1, ] <- A[1, ] * 1e-4
  F <- jabr_lu(A)
  same(A[F$p, , drop = FALSE], ref_mul(F$L, F$U)) &&
    same(jabr_reconstruct(F), A) && {
    bb <- rep(1, 6)
    same(
      ref_mul(A, matrix(jabr_ldiv(F, bb), ncol = 1)),
      matrix(bb, ncol = 1)
    )
  }
})
check("QR rectangular least squares", {
  set.seed(8)
  A <- matrix(rnorm(30), 6, 5)
  bb <- rnorm(6)
  Fq <- jabr_qr(A, pivot = TRUE)
  x <- jabr_ldiv(Fq, bb)
  same(jabr_reconstruct(Fq), A) &&
    same(
      ref_mul(ref_t(A), ref_mul(A, matrix(x, ncol = 1)) -
        matrix(bb, ncol = 1)), matrix(0, 5, 1),
      tolerance = 1e-8
    ) &&
    same(ref_mul(Fq$Q, Fq$R), A[, Fq$p, drop = FALSE])
})
check("LQ wide minimum norm", {
  set.seed(9)
  A <- matrix(rnorm(15), 3, 5)
  bb <- rnorm(3)
  F <- jabr_lq(A)
  x <- jabr_ldiv(F, bb)
  same(jabr_reconstruct(F), A) &&
    same(ref_mul(A, matrix(x, ncol = 1)), matrix(bb, ncol = 1),
      tolerance = 1e-8
    )
})
check("LDLT unpivoted", {
  A <- matrix(c(4, 1, 0, 1, 4, 1, 0, 1, 4), 3)
  F <- jabr_ldlt(A, pivot = FALSE)
  all(F$p == 1:3) && !any(F$block2) && same(jabr_reconstruct(F), A) &&
    same(
      ref_mul(A, matrix(jabr_ldiv(F, c(1, 2, 3)), ncol = 1)),
      matrix(c(1, 2, 3), ncol = 1)
    )
})
check("LDLT 2x2 block", {
  A <- matrix(c(0, 1, 0, 1, 0, 0, 0, 0, 1), 3)
  F <- jabr_ldlt(A, pivot = TRUE)
  any(F$block2) && same(jabr_reconstruct(F), A) &&
    same(
      ref_mul(A, matrix(jabr_ldiv(F, c(1, 2, 3)), ncol = 1)),
      matrix(c(1, 2, 3), ncol = 1)
    )
})
check("check=false reports info", {
  S <- matrix(c(1, 2, 2, 4), 2)
  F <- jabr_lu(S, check = FALSE)
  !jabr_issuccess(F) && F$info == 2L
})
check("singular ldiv errors", {
  S <- matrix(c(1, 2, 2, 4), 2)
  inherits(try(jabr_ldiv(S, c(1, 2)), silent = TRUE), "try-error")
})
check("non-positive Cholesky errors", {
  S <- matrix(c(1, 2, 2, 1), 2)
  inherits(try(jabr_cholesky(S), silent = TRUE), "try-error")
})

# ---- Complex --------------------------------------------------------------
Z <- matrix(c(2 + 0i, 1 + 1i, 1 - 1i, 3 + 0i), 2)
zb <- c(1 + 0i, 0 + 1i)
check("complex matmul", same(jabr_mul(Z, Z), ref_mul(Z, Z)))
check("complex ldiv", {
  z <- jabr_ldiv(Z, zb)
  same(ref_mul(Z, matrix(z, ncol = 1)), matrix(zb, ncol = 1))
})
check("complex det", isTRUE(all.equal(jabr_det(Z), 4 + 0i)))
check("complex chol", {
  L <- jabr_cholesky(Z)$L
  same(ref_mul(L, ref_adj(L)), Z)
})
check("complex qr", {
  F <- jabr_qr(Z)
  same(ref_mul(F$Q, F$R), Z)
})
check("complex lq", {
  F <- jabr_lq(Z)
  same(ref_mul(F$L, F$Q), Z)
})
check("complex hermitian blas", {
  S <- Z
  v <- c(1 + 1i, 2 - 1i)
  same(jabr_symv(S, v), as.vector(ref_mul(S, matrix(v, ncol = 1)))) &&
    same(
      jabr_gemv(S, v, trans = "C"),
      as.vector(ref_mul(ref_adj(S), matrix(v, ncol = 1)))
    )
})

# ---- NumPy-style API ------------------------------------------------------
check("numpy matmul and dot", {
  An <- matrix(c(1, 2, 3, 4, 5, 6), 2, byrow = TRUE)
  Bn <- matrix(c(1, 0, 0, 1, 1, 1), 3, byrow = TRUE)
  v <- c(2, 3, 4)
  same(jabr_numpy$matmul(An, Bn), ref_mul(An, Bn)) &&
    same(jabr_matmul(An, Bn), ref_mul(An, Bn)) &&
    isTRUE(all.equal(jabr_numpy$matmul(c(1, 2), c(3, 4)), 11)) &&
    same(
      jabr_numpy$matmul(v, Bn),
      as.vector(ref_mul(matrix(v, nrow = 1L), Bn))
    ) &&
    same(
      jabr_numpy$matmul(An, v),
      as.vector(ref_mul(An, matrix(v, ncol = 1L)))
    ) &&
    same(jabr_numpy$dot(An, Bn), ref_mul(An, Bn)) &&
    same(
      jabr_numpy$dot(v, Bn),
      as.vector(ref_mul(matrix(v, nrow = 1L), Bn))
    )
})
check("numpy vdot inner outer trace cross", {
  An <- matrix(c(1, 2, 3, 4, 5, 6), 2, byrow = TRUE)
  z1 <- matrix(c(1 + 1i, 2 + 0i), 1, 2)
  z2 <- matrix(c(3 + 0i, 4 - 1i), 1, 2)
  flat1 <- c(1 + 1i, 2 + 0i)
  flat2 <- c(3 + 0i, 4 - 1i)
  M3 <- matrix(c(1, 2, 3, 4, 5, 6, 7, 8, 9), 3, 3, byrow = TRUE)
  Mmat <- matrix(rnorm(12), 4, 3)
  isTRUE(all.equal(jabr_numpy$vdot(z1, z2), sum(Conj(flat1) * flat2))) &&
    isTRUE(all.equal(jabr_numpy$inner(c(1, 2), c(3, 4)), 11)) &&
    same(jabr_numpy$inner(An, Mmat), ref_mul(An, ref_t(Mmat))) &&
    same(
      jabr_numpy$outer(c(1, 2), c(3, 4)),
      matrix(c(3, 6, 4, 8), 2, 2)
    ) &&
    isTRUE(all.equal(jabr_numpy$trace(M3), 1 + 5 + 9)) &&
    isTRUE(all.equal(jabr_numpy$trace(M3, offset = 1L), 2 + 6)) &&
    same(jabr_numpy$cross(c(1, 0, 0), c(0, 1, 0)), c(0, 0, 1))
})
check("numpy norm", {
  v <- c(3, 4)
  Mn <- matrix(c(1, 2, 3, 4), 2, 2)
  isTRUE(all.equal(jabr_numpy$norm(v), 5)) &&
    isTRUE(all.equal(jabr_numpy$norm(v, ord = 1), 7)) &&
    isTRUE(all.equal(jabr_numpy$norm(v, ord = Inf), 4)) &&
    isTRUE(all.equal(jabr_norm(v, ord = 1), 7)) &&
    isTRUE(all.equal(jabr_numpy$norm(Mn, ord = "fro"), sqrt(30))) &&
    isTRUE(all.equal(jabr_numpy$norm(Mn, ord = 1), 7)) &&
    isTRUE(all.equal(jabr_numpy$norm(Mn, ord = Inf), 6)) &&
    same(jabr_numpy$norm(Mn, axis = 0), c(sqrt(5), 5)) &&
    same(jabr_numpy$norm(Mn, axis = 1), c(sqrt(10), sqrt(20)))
})
check("numpy constructors", {
  same(jabr_numpy$eye(2), ref_identity(2)) &&
    same(jabr_identity(3), ref_identity(3)) &&
    same(
      jabr_numpy$array(matrix(c(1, 2, 3, 4), 2)),
      matrix(c(1, 2, 3, 4), 2)
    ) &&
    same(
      jabr_array(matrix(c(1, 2, 3, 4), 2)),
      matrix(c(1, 2, 3, 4), 2)
    )
})
check("numpy solve inv det", {
  Mn <- matrix(c(4, 1, 1, 3), 2)
  bn <- c(1, 2)
  sol <- jabr_numpy$solve(Mn, bn)
  sol2 <- jabr_solve(Mn, bn)
  inv <- jabr_numpy$inv(Mn)
  same(ref_mul(Mn, matrix(sol, ncol = 1)), matrix(bn, ncol = 1)) &&
    same(sol, sol2) &&
    same(ref_mul(Mn, inv), ref_identity(2)) &&
    isTRUE(all.equal(jabr_numpy$det(Mn), 11)) &&
    isTRUE(all.equal(jabr_slogdet(Mn)$logabsdet, log(11)))
})
check("numpy factorizations", {
  An <- matrix(c(1, 2, 3, 4, 5, 6), 2, byrow = TRUE)
  M2 <- matrix(c(4, 1, 1, 3), 2)
  L <- jabr_numpy$cholesky(M2)
  same(ref_mul(L, ref_adj(L)), M2) && {
    Q <- jabr_numpy$qr(An)
    same(ref_mul(Q$Q, Q$R), An)
  } && {
    Mrect <- matrix(rnorm(12), 4, 3)
    Q <- jabr_numpy$qr(Mrect, mode = "complete")
    identical(dim(Q$Q), c(4L, 4L)) &&
      identical(dim(Q$R), c(4L, 3L)) &&
      same(ref_mul(Q$Q, Q$R), Mrect) &&
      same(jabr_numpy$qr(Mrect, mode = "r"), Q$R[1:3, , drop = FALSE])
  } && {
    LU <- jabr_numpy$lu(M2)
    same(ref_mul(ref_mul(LU$P, LU$L), LU$U), M2)
  } && {
    LQ <- jabr_numpy$lq(An)
    same(ref_mul(LQ$L, LQ$Q), An)
  } && {
    LD <- jabr_numpy$ldlt(M2)
    same(
      ref_mul(ref_mul(LD$L, LD$D), ref_t(LD$L)),
      M2[LD$p, LD$p, drop = FALSE]
    )
  }
})
check("numpy matrix_power multi_dot", {
  An <- matrix(c(1, 2, 3, 4, 5, 6), 2, byrow = TRUE)
  Bn <- matrix(c(1, 0, 0, 1, 1, 1), 3, byrow = TRUE)
  Mn <- matrix(c(4, 1, 1, 3), 2)
  same(jabr_numpy$matrix_power(Mn, 2L), ref_mul(Mn, Mn)) &&
    same(jabr_numpy$matrix_power(Mn, 0L), ref_identity(2)) &&
    same(ref_mul(Mn, jabr_numpy$matrix_power(Mn, -1L)), ref_identity(2)) &&
    same(jabr_multi_dot(list(An, Bn)), ref_mul(An, Bn))
})

# ---- Errors and edge cases -----------------------------------------------
check("dimension mismatch errors", {
  inherits(
    try(jabr_gemm(matrix(1, 2, 3), matrix(1, 4, 5)), silent = TRUE),
    "try-error"
  ) &&
    inherits(
      try(jabr_gemv(matrix(1, 2, 3), c(1, 2)), silent = TRUE),
      "try-error"
    )
})
check("empty matrices", {
  E <- matrix(numeric(0), 0, 0)
  isTRUE(all.equal(jabr_det(E), 1)) &&
    identical(dim(jabr_gemm(E, E)), c(0L, 0L)) &&
    identical(dim(jabr_qr(E)$Q), c(0L, 0L))
})
check("integer and logical inputs", {
  I <- matrix(1:4, 2)
  same(jabr_gemm(I, I), ref_mul(I, I)) &&
    same(
      jabr_gemm(matrix(c(TRUE, FALSE, FALSE, TRUE), 2), I),
      ref_mul(ref_identity(2), I)
    )
})
check("complex scalar promotion", {
  same(jabr_gemm(M, ref_identity(2), alpha = 1i), 1i * M)
})
check("workspace type check", {
  wc <- jabr_workspace("complex")
  inherits(try(jabr_gemm(M, M, workspace = wc), silent = TRUE), "try-error")
})
check("bad options", {
  inherits(try(jabr_gemm(M, M, trans_a = "Z"), silent = TRUE), "try-error") &&
    inherits(try(jabr_gemm(M, M, threads = 0), silent = TRUE), "try-error")
})
check("rotg and rotmg", {
  rg <- jabr_rotg(3, 4)
  isTRUE(all.equal(rg$r, 5)) &&
    isTRUE(all.equal(rg$c, 3 / 5)) &&
    isTRUE(all.equal(rg$s, 4 / 5)) &&
    length(jabr_rotmg(1, 1, 1, 1)$param) == 5L
})

# ---- Eigen and SVD ---------------------------------------------------------
set.seed(7)
EA <- matrix(rnorm(25), 5)
ES <- EA + t(EA)
EB <- matrix(rnorm(24), 6)
check("hermitian eigen", {
  F <- jabr_eigen(ES, hermitian = TRUE)
  F$hermitian && is.double(F$values) &&
    same(F$values, sort(eigen(ES, symmetric = TRUE)$values)) &&
    same(ref_mul(ES, F$vectors), ref_mul(F$vectors, diag(F$values))) &&
    same(jabr_reconstruct(F), ES) &&
    same(jabr_eigvals(ES, uplo = "L", hermitian = TRUE), F$values)
})
check("general eigen", {
  F <- jabr_eigen(EA)
  !F$hermitian && is.complex(F$values) && is.complex(F$vectors) &&
    same(EA %*% F$vectors, F$vectors %*% diag(F$values)) &&
    same(Re(jabr_reconstruct(F)), EA) &&
    same(sort(Mod(jabr_eigvals(EA))), sort(Mod(eigen(EA)$values)))
})
check("svd", {
  F <- jabr_svd(EB)
  Ff <- jabr_svd(EB, full = TRUE)
  all(dim(F$U) == c(6, 4)) && all(dim(F$Vt) == c(4, 4)) &&
    all(dim(Ff$U) == c(6, 6)) &&
    same(F$S, svd(EB)$d) && same(jabr_reconstruct(F), EB) &&
    same(jabr_reconstruct(Ff), EB) && same(F$V, t(F$Vt)) &&
    same(jabr_svdvals(t(EB)), svd(EB)$d)
})
C <- matrix(complex(real = rnorm(16), imaginary = rnorm(16)), 4)
H <- C + Conj(t(C))
relerr <- function(a, b) max(Mod(a - b)) / max(Mod(b))
# On failure, report both value sets and reference-free invariants (trace and
# Frobenius norm) so a wrong reference can be told apart from a wrong result.
HW <- jabr_eigvals(H, hermitian = TRUE)
HR <- sort(Re(eigen(H)$values))
# R's eigen() (OpenBLAS zheev) has intermittently returned wrong eigenvalues
# for this seeded matrix on linux-aarch64 CI runners, failing its own trace
# check. Compare with R when its result satisfies the invariants; otherwise
# validate Jabr reference-free: trace, Frobenius norm and the residual of
# the eigenvector equation (pure-R `ref_mul`, no BLAS).
inv_ok <- function(w) {
  abs(sum(w) - Re(sum(diag(H)))) <= 1e-10 * sum(Mod(H)) &&
    abs(sum(w^2) - sum(Mod(H)^2)) <= 1e-10 * sum(Mod(H)^2)
}
HF <- jabr_eigen(H, hermitian = TRUE)
herm_ok <- if (inv_ok(HR)) {
  same(HW, HR)
} else {
  inv_ok(HW) && same(HF$values, HW) &&
    same(ref_mul(H, HF$vectors), ref_mul(HF$vectors, diag(HF$values)))
}
check(sprintf(
  paste0(
    "complex hermitian eigvals (relerr %g; jabr %s; R %s; ",
    "trace err %g; frobenius err %g)"
  ),
  relerr(HW, HR), paste(signif(HW, 6), collapse = " "),
  paste(signif(HR, 6), collapse = " "),
  abs(sum(HW) - Re(sum(diag(H)))),
  abs(sum(HW^2) - sum(Mod(H)^2))
), herm_ok)
check(
  sprintf("complex svdvals (relerr %g)", relerr(jabr_svdvals(C), svd(C)$d)),
  same(jabr_svdvals(C), svd(C)$d)
)
check(
  sprintf("complex eigen reconstruct (relerr %g)", relerr(jabr_reconstruct(jabr_eigen(C)), C)),
  same(jabr_reconstruct(jabr_eigen(C)), C)
)
check("numpy-style eigen and svd", {
  e <- jabr_numpy$eigh(ES)
  g <- jabr_numpy$eig(EA)
  s <- jabr_numpy$svd(EB)
  t <- jabr_numpy$svd(EB, full_matrices = FALSE)
  same(ES %*% e$vectors, e$vectors %*% diag(e$values)) &&
    same(EA %*% g$vectors, g$vectors %*% diag(g$values)) &&
    all(dim(s$U) == c(6, 6)) && all(dim(t$U) == c(6, 4)) &&
    same(t$U %*% diag(t$S) %*% t$Vh, EB) &&
    same(jabr_numpy$svd(EB, compute_uv = FALSE), svd(EB)$d) &&
    same(jabr_numpy$eigvalsh(ES), sort(eigen(ES)$values)) &&
    same(jabr_numpy$cond(EA), kappa(EA, exact = TRUE)) &&
    same(jabr_numpy$cond(EB, 2L), jabr_numpy$cond(EB, 2)) &&
    same(jabr_numpy$cond(EB, -2L), 1 / jabr_numpy$cond(EB)) &&
    identical(jabr_numpy$cond(matrix(0, 2, 2)), Inf) &&
    identical(jabr_numpy$cond(diag(c(1, 0)), 1), Inf) &&
    same(jabr_numpy$pinv(diag(c(1, 1e-13))), diag(c(1, 1e13))) &&
    jabr_numpy$matrix_rank(EB) == 4L &&
    same(jabr_numpy$pinv(EB) %*% EB, diag(4))
})
check("eigen and svd errors and empty inputs", {
  inherits(try(jabr_eigen(ES, hermitian = 1), silent = TRUE), "try-error") &&
    inherits(try(jabr_eigen(EB), silent = TRUE), "try-error") &&
    inherits(try(jabr_svd(EB, full = NA), silent = TRUE), "try-error") &&
    length(jabr_eigvals(matrix(0, 0, 0))) == 0L &&
    length(jabr_svdvals(matrix(0, 0, 3))) == 0L
})
check("numpy eig complex output, NaN input and NaN tolerances", {
  RT <- matrix(c(2, 0, 1, 3), 2)
  is.complex(jabr_numpy$eig(RT)$values) &&
    is.complex(jabr_numpy$eigvals(RT)) &&
    all(is.nan(Re(jabr_numpy$eigvals(matrix(c(NaN, 1, 2, 3), 2))))) &&
    inherits(try(jabr_numpy$matrix_rank(RT, NaN), silent = TRUE), "try-error") &&
    inherits(try(jabr_numpy$pinv(RT, NaN), silent = TRUE), "try-error") &&
    inherits(try(jabr_numpy$norm(matrix(0, 0, 3), -2), silent = TRUE), "try-error") &&
    inherits(try(jabr_eigen(RT, uplo = "X"), silent = TRUE), "try-error") &&
    inherits(try(jabr_numpy$svd(RT, full_matrices = 1), silent = TRUE), "try-error")
})

# ---- Sparse direct factorizations -----------------------------------------
dense_to_csc <- function(A, base = 0L) {
  nr <- nrow(A)
  nc <- ncol(A)
  values <- if (is.complex(A)) complex(0) else numeric(0)
  rowval <- integer(0)
  colptr <- numeric(nc + 1L)
  count <- 0L
  for (j in seq_len(nc)) {
    colptr[j] <- count + base
    for (i in seq_len(nr)) {
      v <- A[i, j]
      if (v != 0) {
        rowval <- c(rowval, as.integer(i - 1L + base))
        values <- c(values, v)
        count <- count + 1L
      }
    }
  }
  colptr[nc + 1L] <- count + base
  list(colptr = colptr, rowval = rowval, values = values, nrow = nr, ncol = nc)
}

A_sp <- matrix(c(4, 1, 0, 1, 4, 1, 0, 1, 4), 3, 3)
b_sp <- c(1, -2, 3.5)
B_sp <- cbind(b_sp, c(2, 0.5, -1))
for (base in c(0L, 1L)) {
  csc <- dense_to_csc(A_sp, base)
  F <- jabr_sparse_cholesky(csc)
  check(paste("sparse cholesky object", base), {
    inherits(F, "jabr_sparse_factor") && F$issuccess && F$info == 0L &&
      jabr_issuccess(F) && identical(F$shape, c(3L, 3L))
  })
  check(paste("sparse cholesky residual", base), {
    max(abs(A_sp %*% solve(F, b_sp) - b_sp)) < 1e-9
  })
  check(paste("sparse cholesky repeated", base), {
    same(solve(F, b_sp), solve(F, b_sp))
  })
  check(paste("sparse cholesky matrix rhs", base), {
    X <- solve(F, B_sp)
    all(dim(X) == c(3L, 2L)) && max(abs(A_sp %*% X - B_sp)) < 1e-9
  })
  check(paste("sparse cholesky closure and ldiv", base), {
    max(abs(A_sp %*% F$solve(b_sp) - b_sp)) < 1e-9 &&
      max(abs(A_sp %*% jabr_ldiv(F, b_sp) - b_sp)) < 1e-9
  })
  F$free()
  F$free()
  check(paste("sparse cholesky freed", base), {
    inherits(try(solve(F, b_sp), silent = TRUE), "try-error")
  })

  FL <- jabr_sparse_ldlt(csc)
  check(paste("sparse ldlt residual", base), {
    max(abs(A_sp %*% solve(FL, b_sp) - b_sp)) < 1e-9
  })
  check(paste("sparse ldlt matrix rhs", base), {
    max(abs(A_sp %*% solve(FL, B_sp) - B_sp)) < 1e-9
  })
  check(paste("sparse ldlt repeated", base), {
    same(solve(FL, b_sp), solve(FL, b_sp))
  })
  free(FL)
  check(paste("sparse ldlt freed", base), {
    inherits(try(solve(FL, b_sp), silent = TRUE), "try-error")
  })
}

M_sp <- matrix(c(4, 1, 2, 0, 3, 1, 2, 1, 5), 3, 3, byrow = TRUE)
for (base in c(0L, 1L)) {
  Flu <- jabr_sparse_lu(dense_to_csc(M_sp, base))
  check(paste("sparse lu residual", base), {
    max(abs(M_sp %*% solve(Flu, b_sp) - b_sp)) < 1e-9
  })
  check(paste("sparse lu matrix rhs", base), {
    max(abs(M_sp %*% solve(Flu, B_sp) - B_sp)) < 1e-9
  })
  check(paste("sparse lu repeated", base), {
    same(solve(Flu, b_sp), solve(Flu, b_sp))
  })
  jfree <- jabr_sparse_free(Flu)
  check(paste("sparse lu freed", base), {
    inherits(try(solve(Flu, b_sp), silent = TRUE), "try-error")
  })
}

Q_sp <- matrix(
  c(
    1, 2, 0,
    3, 4, 1,
    5, 6, 0,
    7, 8, 1,
    9, 10, 0
  ),
  5, 3,
  byrow = TRUE
)
b_q <- c(1, -2, 3, 0.5, -1)
B_q <- cbind(b_q, c(0, 1, -1, 2, 0.5))
for (base in c(0L, 1L)) {
  Fq <- jabr_sparse_qr(dense_to_csc(Q_sp, base))
  x_q <- solve(Fq, b_q)
  check(paste("sparse qr least squares", base), {
    length(x_q) == 3L &&
      max(abs(t(Q_sp) %*% (Q_sp %*% x_q - b_q))) < 1e-8
  })
  check(paste("sparse qr repeated", base), {
    same(solve(Fq, b_q), x_q)
  })
  check(paste("sparse qr matrix rhs", base), {
    X <- solve(Fq, B_q)
    all(dim(X) == c(3L, 2L)) &&
      max(abs(t(Q_sp) %*% (Q_sp %*% X - B_q))) < 1e-8
  })
  check(paste("sparse qr closure and ldiv", base), {
    max(abs(t(Q_sp) %*% (Q_sp %*% Fq$solve(b_q) - b_q))) < 1e-8 &&
      max(abs(t(Q_sp) %*% (Q_sp %*% jabr_ldiv(Fq, b_q) - b_q))) < 1e-8
  })
  Fq$free()
  check(paste("sparse qr freed", base), {
    inherits(try(solve(Fq, b_q), silent = TRUE), "try-error")
  })
}

check("sparse Matrix package input", {
  if (!requireNamespace("Matrix", quietly = TRUE)) {
    TRUE
  } else {
    S <- Matrix::sparseMatrix(
      i = c(1, 2, 1, 2, 3, 2, 3),
      j = c(1, 1, 2, 2, 2, 3, 3),
      x = c(4, 1, 1, 4, 1, 1, 4),
      dims = c(3L, 3L)
    )
    ok <- TRUE
    if (inherits(S, "dgCMatrix")) {
      Fc <- jabr_sparse_cholesky(S)
      ok <- ok && max(abs(A_sp %*% solve(Fc, b_sp) - b_sp)) < 1e-9
      free(Fc)
    }
    Sr <- tryCatch(as(S, "RsparseMatrix"), error = function(e) NULL)
    if (!is.null(Sr) && inherits(Sr, "dgRMatrix")) {
      Fr <- jabr_sparse_cholesky(jabr_sparse_canonicalize(Sr))
      ok <- ok && max(abs(A_sp %*% solve(Fr, b_sp) - b_sp)) < 1e-9
      free(Fr)
    }
    ok
  }
})

check("sparse nonsymmetric dgRMatrix input and mixed index bases", {
  ok <- TRUE
  if (requireNamespace("Matrix", quietly = TRUE)) {
    # M_sp is nonsymmetric, so a transposed CSR -> CSC conversion would fail.
    Sg <- methods::as(Matrix::Matrix(M_sp, sparse = TRUE), "generalMatrix")
    Sr <- tryCatch(methods::as(Sg, "RsparseMatrix"), error = function(e) NULL)
    if (!is.null(Sr) && inherits(Sr, "dgRMatrix")) {
      # dgRMatrix needs a transposing copy: rejected, converted explicitly.
      ok <- ok && inherits(try(jabr_sparse_lu(Sr), silent = TRUE), "try-error")
      Fr <- jabr_sparse_lu(jabr_sparse_canonicalize(Sr))
      ok <- ok && max(abs(M_sp %*% solve(Fr, b_sp) - b_sp)) < 1e-9
      free(Fr)
    }
  }
  # 1-based colptr with 0-based rowval must be rejected, not re-based.
  mixed <- dense_to_csc(M_sp, 0L)
  mixed$colptr <- mixed$colptr + 1
  ok && inherits(try(jabr_sparse_lu(mixed), silent = TRUE), "try-error")
})

check("sparse complex factorizations", {
  if (!jabr_has_type("c64")) {
    TRUE
  } else {
    H <- matrix(
      c(
        4 + 0i, 1 + 1i, 0 + 0i,
        1 - 1i, 4 + 0i, 1 + 0.5i,
        0 + 0i, 1 - 0.5i, 4 + 0i
      ),
      3, 3
    )
    bz <- c(1 + 1i, 2 - 1i, -1 + 0.5i)
    cscz <- dense_to_csc(H, 0L)
    Fz <- jabr_sparse_cholesky(cscz)
    ok <- max(Mod(H %*% solve(Fz, bz) - bz)) < 1e-9
    Fz$free()
    FLz <- jabr_sparse_ldlt(cscz)
    ok <- ok && max(Mod(H %*% solve(FLz, bz) - bz)) < 1e-9
    FLz$free()

    G <- matrix(
      c(
        2 + 1i, 1, 0,
        1i, 3 - 1i, 1,
        0, 1 + 2i, 4
      ),
      3, 3,
      byrow = TRUE
    )
    Flu <- jabr_sparse_lu(dense_to_csc(G, 0L))
    ok <- ok && max(Mod(G %*% solve(Flu, bz) - bz)) < 1e-9
    Flu$free()
    Fq <- jabr_sparse_qr(dense_to_csc(G, 0L))
    xq <- solve(Fq, bz)
    ok <- ok && max(Mod(t(Conj(G)) %*% (G %*% xq - bz))) < 1e-8
    Fq$free()
    ok
  }
})

check("sparse CSC rules: non-canonical rejected, canonicalize sorts and sums", {
  rv <- c(1, 0, 0, 2, 1, 0, 1, 2)
  vals <- c(1, 3, 1, 1, 4, 1, 1, 4)
  raw <- list(
    colptr = c(0, 3, 6, 8), rowval = rv, values = vals,
    nrow = 3L, ncol = 3L
  )
  msg <- tryCatch(jabr_sparse_cholesky(raw), error = function(e) conditionMessage(e))
  ok <- is.character(msg) && grepl("jabr_sparse_canonicalize", msg)
  dup <- list(
    colptr = c(0, 2, 3), rowval = c(0, 0, 1), values = c(2, 2, 5),
    nrow = 2L, ncol = 2L
  )
  ok <- ok && inherits(try(jabr_sparse_lu(dup), silent = TRUE), "try-error")
  canon <- jabr_sparse_canonicalize(raw)
  ok <- ok && identical(as.numeric(canon$rowval), c(0, 1, 0, 1, 2, 1, 2)) &&
    identical(raw$rowval, rv)
  Fu <- jabr_sparse_cholesky(canon)
  ok <- ok && max(abs(A_sp %*% solve(Fu, b_sp) - b_sp)) < 1e-9
  Fu$free()
  ok
})

check("sparse lower-only, upper-only and unchecked Cholesky info", {
  lower <- A_sp
  lower[upper.tri(lower)] <- 0
  upper <- A_sp
  upper[lower.tri(upper)] <- 0
  Fl <- jabr_sparse_cholesky(dense_to_csc(lower))
  ok <- max(abs(A_sp %*% solve(Fl, b_sp) - b_sp)) < 1e-9
  Fl$free()
  ok <- ok && inherits(
    try(jabr_sparse_cholesky(dense_to_csc(upper)), silent = TRUE), "try-error"
  )
  S <- matrix(c(4, 1, 0, 1, -3, 1, 0, 1, 2), 3, 3)
  Fi <- jabr_sparse_cholesky(dense_to_csc(S), check = FALSE)
  ok <- ok && Fi$info == 2L && !Fi$issuccess
  Fi$free()
  Fd <- jabr_sparse_ldlt(dense_to_csc(S))
  ok <- ok && max(abs(S %*% solve(Fd, b_sp) - b_sp)) < 1e-9
  Fd$free()
  ok
})

check("sparse invalid inputs and finalizer cleanup", {
  bad_row <- list(
    colptr = c(0, 1, 2), rowval = c(0, 2),
    values = c(1, 1), nrow = 2L, ncol = 2L
  )
  bad_cp <- list(
    colptr = c(0, 1, 1), rowval = c(0),
    values = c(1, 2), nrow = 2L, ncol = 2L
  )
  bad_list <- list(
    colptr = c(0), rowval = 1, values = 1, nrow = 2, ncol = 2
  )
  non_spd <- matrix(c(1, 2, 2, 1), 2)
  singular <- matrix(c(1, 2, 2, 4), 2)
  ok <- inherits(try(jabr_sparse_cholesky(bad_row), silent = TRUE), "try-error") &&
    inherits(try(jabr_sparse_cholesky(bad_cp), silent = TRUE), "try-error") &&
    inherits(try(jabr_sparse_cholesky(bad_list), silent = TRUE), "try-error") &&
    inherits(try(jabr_sparse_cholesky(non_spd), silent = TRUE), "try-error") &&
    inherits(try(jabr_sparse_cholesky(dense_to_csc(non_spd)), silent = TRUE), "try-error") &&
    inherits(try(jabr_sparse_lu(dense_to_csc(singular)), silent = TRUE), "try-error") &&
    inherits(try(jabr_sparse_qr(matrix(1, 2, 3)), silent = TRUE), "try-error") &&
    inherits(try(jabr_sparse_cholesky(matrix(1, 2, 3)), silent = TRUE), "try-error")
  for (i in seq_len(3L)) {
    Ft <- jabr_sparse_lu(dense_to_csc(M_sp))
    ok <- ok && max(abs(M_sp %*% solve(Ft, b_sp) - b_sp)) < 1e-9
    Ft$free()
    Ft$free()
    rm(Ft)
  }
  gc()
  ok
})

# ---- Reported binding bugs -------------------------------------------------

errors_with <- function(expr, pattern) {
  res <- try(expr, silent = TRUE)
  inherits(res, "try-error") && grepl(pattern, res)
}

check("numpy norm keepdims without axis and vector axis -1 (#189)", {
  Mn <- matrix(c(1, 3, 2, 4), 2)
  k1 <- jabr_numpy$norm(Mn, keepdims = TRUE)
  k2 <- jabr_numpy$norm(Mn, ord = 1, keepdims = TRUE)
  kv <- jabr_numpy$norm(c(3, 4), keepdims = TRUE)
  identical(dim(k1), c(1L, 1L)) && same(k1[1, 1], sqrt(30)) &&
    identical(dim(k2), c(1L, 1L)) && same(k2[1, 1], 6) &&
    identical(dim(kv), c(1L, 1L)) && same(kv[1, 1], 5) &&
    same(jabr_numpy$norm(c(3, 4), axis = -1), 5) &&
    same(jabr_numpy$norm(c(3, 4), ord = 1, axis = -1), 7) &&
    same(jabr_numpy$norm(Mn, axis = -1), jabr_numpy$norm(Mn, axis = 1)) &&
    same(jabr_numpy$norm(Mn, axis = -2), jabr_numpy$norm(Mn, axis = 0)) &&
    errors_with(jabr_numpy$norm(c(3, 4), axis = 1), "axis")
})

check("numpy axis norm of a complex matrix is real (#192)", {
  A <- matrix(c(3, 0, 0, 4i), 2)
  n0 <- jabr_numpy$norm(A, ord = 2, axis = 0)
  n1 <- jabr_numpy$norm(A, axis = 1, keepdims = TRUE)
  is.double(n0) && same(n0, c(3, 4)) &&
    is.double(n1) && identical(dim(n1), c(2L, 1L)) && same(n1, c(3, 4))
})

check("qr full = TRUE gives an m x n R (#172)", {
  A <- matrix(as.numeric(1:8), nrow = 4, byrow = TRUE)
  F <- jabr_qr(A, full = TRUE)
  Ft <- jabr_qr(A)
  Fw <- jabr_qr(matrix(as.numeric(1:6), 2), full = TRUE)
  identical(dim(F$Q), c(4L, 4L)) && identical(dim(F$R), c(4L, 2L)) &&
    all(F$R[3:4, ] == 0) && same(jabr_mul(F$Q, F$R), A) &&
    identical(dim(Ft$R), c(2L, 2L)) && identical(dim(Fw$R), c(2L, 3L)) &&
    same(jabr_reconstruct(F), A)
})

check("ldiv assume_a = 'sym' is complex symmetric (#173)", {
  Ac <- matrix(c(2, 1i, 1i, 3), 2)
  b <- c(1, 2)
  x <- jabr_ldiv(Ac, b, assume_a = "sym")
  H <- matrix(c(2, -1i, 1i, 3), 2)
  xh <- jabr_ldiv(H, b, assume_a = "herm")
  max(Mod(ref_mul(Ac, matrix(x)) - b)) < 1e-12 &&
    max(Mod(ref_mul(H, matrix(xh)) - b)) < 1e-12 &&
    errors_with(jabr_ldiv(Ac, b, assume_a = "bogus"), "assume_a")
})

check("lq of zero-row and zero-column input (#178)", {
  F <- jabr_lq(matrix(numeric(0), 0, 3))
  G <- jabr_lq(matrix(numeric(0), 3, 0))
  identical(dim(F$L), c(0L, 0L)) && identical(dim(F$Q), c(0L, 3L)) &&
    identical(dim(jabr_reconstruct(F)), c(0L, 3L)) &&
    identical(dim(G$L), c(3L, 0L)) && identical(dim(G$Q), c(0L, 0L)) &&
    identical(dim(jabr_reconstruct(G)), c(3L, 0L))
})

check("numpy qr mode = 'r' with pivot returns p (#183)", {
  A <- matrix(c(1, 4, 7, 2, 5, 8, 3, 6, 10), 3)
  r <- jabr_numpy$qr(A, mode = "r", pivot = TRUE)
  F <- jabr_qr(A, pivot = TRUE)
  full <- jabr_numpy$qr(matrix(as.numeric(1:8), 4), mode = "complete")
  is.list(r) && identical(r$p, F$p) && same(r$R, F$R) &&
    same(jabr_mul(F$Q, r$R), A[, r$p]) &&
    is.matrix(jabr_numpy$qr(A, mode = "r")) &&
    identical(dim(full$R), c(4L, 2L)) &&
    same(jabr_mul(full$Q, full$R), matrix(as.numeric(1:8), 4))
})

check("numpy norm empty reductions follow NumPy (#187)", {
  np <- jabr_numpy
  e <- numeric(0)
  np$norm(e) == 0 && np$norm(e, 1) == 0 && np$norm(e, 3) == 0 &&
    np$norm(e, -1) == Inf && np$norm(e, -2) == Inf && np$norm(e, Inf) == 0 &&
    errors_with(np$norm(e, -Inf), "zero-size") &&
    np$norm(matrix(0, 0, 3), Inf) == 0 && np$norm(matrix(0, 3, 0), 1) == 0 &&
    np$norm(matrix(0, 0, 3), 1) == 0 && np$norm(matrix(0, 0, 3), "nuc") == 0 &&
    errors_with(np$norm(matrix(0, 0, 3), -Inf), "zero-size") &&
    errors_with(np$norm(matrix(0, 3, 0), -1), "zero-size") &&
    np$norm(matrix(0, 0, 3), 2) == 0 &&
    errors_with(np$norm(matrix(0, 0, 3), -2), "-2")
})

check("numpy empty cond/axis norms and assume_a = 'her' match Python/TS", {
  np <- jabr_numpy
  E <- matrix(numeric(0), 0, 0)
  all(vapply(list(NULL, 2, 1, Inf, "fro"), function(p) {
    errors_with(np$cond(E, p), "empty")
  }, logical(1))) &&
    errors_with(np$norm(E, -Inf, 0), "zero-size") &&
    identical(np$norm(E, Inf, 0), numeric(0)) && {
    H <- matrix(c(2, 1 - 1i, 1 + 1i, 3), 2)
    b <- c(1, 1i)
    same(jabr_ldiv(H, b, assume_a = "her"), solve(H, b)) &&
      same(jabr_ldiv(H, b, assume_a = "her"), jabr_ldiv(H, b, assume_a = "herm"))
  }
})

check("flags and extra arguments are validated, never ignored", {
  A <- matrix(c(4, 1, 0, 1, 3, 1, 0, 1, 2), 3)
  b <- c(1, 2, 3)
  sp <- list(
    colptr = c(0L, 2L, 5L, 7L), rowval = c(0L, 1L, 0L, 1L, 2L, 1L, 2L),
    values = c(4, 1, 1, 3, 1, 1, 2), nrow = 3L, ncol = 3L
  )
  F <- jabr_sparse_lu(sp)
  # isTRUE() used to turn check = 1 / "yes" into FALSE (checks silently off).
  errors_with(jabr_lu(A, check = 1), "check must be TRUE or FALSE") &&
    errors_with(jabr_cholesky(A, check = "yes"), "check must be TRUE or FALSE") &&
    errors_with(jabr_qr(A, pivot = 1), "pivot must be TRUE or FALSE") &&
    errors_with(jabr_ldlt(A, pivot = "no"), "pivot must be TRUE or FALSE") &&
    errors_with(jabr_symv(A, b, hermitian = "y"), "hermitian must be TRUE or FALSE") &&
    errors_with(jabr_numpy$cholesky(A, upper = 1), "upper must be TRUE or FALSE") &&
    errors_with(jabr_norm(A, keepdims = "yes"), "keepdims must be TRUE or FALSE") &&
    # Level-2 BLAS: an unused workspace is still validated; gemv had an
    # ignored threads argument.
    errors_with(jabr_gemv(A, b, workspace = 3), "jabr_workspace") &&
    errors_with(jabr_trsv(A, b, workspace = jabr_workspace("complex")), "scalar type") &&
    same(jabr_gemv(A, b, workspace = jabr_workspace("double")), as.vector(A %*% b)) &&
    errors_with(jabr_gemv(A, b, threads = 2), "unused argument") &&
    # solve() on a sparse factor swallowed extra arguments via `...`.
    same(solve(F, b), solve(A, b)) &&
    errors_with(solve(F, b, tol = 1e-3), "unused argument") &&
    errors_with(solve(F), "right-hand side") &&
    errors_with(free(F, TRUE), "unused argument")
})

check("round 16: band/identity sizes are whole numbers, never truncated", {
  ab <- matrix(c(0, 1, 4, 2, 3, 0), 3, 2)
  # as.integer() used to truncate 2.5 to 2 (and 0.5 to 0) silently.
  same(jabr_gbmv(ab, 2, 1, 1, c(1, 1)), c(3, 7)) &&
    errors_with(jabr_gbmv(ab, 2.5, 1, 1, c(1, 1)), "m must be a non-negative whole number") &&
    errors_with(jabr_gbmv(ab, 2, 1.5, 0.5, c(1, 1)), "kl must be a non-negative whole number") &&
    errors_with(jabr_sbmv(matrix(1, 1, 2), 0.5, c(1, 1)), "k must be a non-negative whole number") &&
    errors_with(jabr_tbmv(matrix(1, 1, 2), -1, c(1, 1)), "k must be a non-negative whole number") &&
    errors_with(jabr_numpy$eye(2.5), "N must be a non-negative whole number") &&
    errors_with(jabr_numpy$eye(2, k = 0.5), "k must be a whole number") &&
    same(jabr_numpy$eye(2, 3, k = 1), matrix(c(0, 0, 1, 0, 0, 1), 2, 3))
})
