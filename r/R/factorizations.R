# Copyright (c) 2026 Mohamed Tarek. MIT License (see LICENSE).
# Dense factorizations and their solve/reconstruct/determinant methods.

.jabr_one <- function(type) {
  if (.jabr_type_name(type) == "complex") 1 + 0i else 1
}

.jabr_factor_input <- function(A, type = NULL, what = "A") {
  if (is.null(type)) type <- .jabr_type_of(A)
  A <- .jabr_as_matrix(A, type, what)
  if (nrow(A) != ncol(A)) {
    stop(sprintf("%s must be square, got %d x %d", what, nrow(A), ncol(A)), call. = FALSE)
  }
  list(type = type, A = A)
}

# ---- Cholesky -------------------------------------------------------------

jabr_cholesky <- function(A, uplo = "U", check = TRUE, threads = NULL,
                          workspace = NULL) {
  inp <- .jabr_factor_input(A)
  type <- inp$type
  A <- inp$A
  n <- nrow(A)
  upper <- .jabr_parse_uplo(uplo)
  factors <- .jabr_zero_matrix(type, n, n)
  ws <- .jabr_ws(type, workspace)
  threads <- .jabr_check_threads(threads)
  info <- .jabr_call(
    "c_jabr_cholesky", .jabr_type_code(type), ws, A, factors,
    upper, 1L, as.integer(.jabr_check_flag(check, "check")), threads
  )
  L <- factors
  if (n > 0L) {
    L[upper.tri(L)] <- if (type == "complex") 0 + 0i else 0
    L[lower.tri(L, diag = TRUE)]
  }
  U <- .jabr_adjoint_matrix(L)
  F <- list(
    kind = "cholesky", type = type, dtype = type,
    n = n, shape = c(n, n), uplo = if (upper == 1L) "U" else "L",
    info = info, issuccess = (info == 0L),
    factors = factors, L = .jabr_new_matrix(L), U = .jabr_new_matrix(U),
    .Lraw = L
  )
  class(F) <- c("jabr_cholesky", "jabr_factor", "list")
  F
}

.jabr_cholesky_solve_work <- function(F, work, threads = NULL,
                                      workspace = NULL) {
  type <- F$type
  ws <- .jabr_ws(type, workspace)
  threads <- .jabr_check_threads(threads)
  one <- .jabr_one(type)
  code <- .jabr_type_code(type)
  .jabr_call(
    "c_jabr_trsm", code, ws, F$.Lraw, work, one,
    0L, 0L, 0L, 1L, threads
  )
  .jabr_call(
    "c_jabr_trsm", code, ws, F$.Lraw, work, one,
    0L, 3L, 0L, 1L, threads
  )
  work
}

.jabr_solve_cholesky <- function(a, b, threads = NULL, workspace = NULL) {
  n <- a$n
  if (missing(b)) {
    b <- .jabr_identity_matrix(a$type, n)
  }
  rhs <- .jabr_rhs_matrix(b, a$type, n)
  work <- .jabr_cholesky_solve_work(a, rhs$work, threads, workspace)
  .jabr_extract_rhs(work, n, rhs$is_vector)
}

.jabr_reconstruct_cholesky <- function(F) {
  L <- F$L
  LH <- .jabr_adjoint_matrix(L)
  jabr_gemm(L, LH)
}

.jabr_det_parts_cholesky <- function(F) {
  if (F$n == 0L) {
    return(.jabr_one(F$type))
  }
  g <- .jabr_diag_vector(F$.Lraw)
  c(g, g)
}

# ---- LDLT -----------------------------------------------------------------

jabr_ldlt <- function(A, uplo = "U", pivot = TRUE, hermitian = NULL,
                      check = TRUE, threads = NULL, workspace = NULL) {
  inp <- .jabr_factor_input(A)
  type <- inp$type
  A <- inp$A
  n <- nrow(A)
  upper <- .jabr_parse_uplo(uplo)
  if (is.null(hermitian)) hermitian <- .jabr_herm_default(A)
  herm <- .jabr_check_flag(hermitian, "hermitian")
  ws <- .jabr_ws(type, workspace)
  threads <- .jabr_check_threads(threads)
  Lraw <- .jabr_zero_matrix(type, n, n)
  D <- .jabr_zero_matrix(type, n, n)
  perm <- integer(n)
  block2 <- raw(n)
  info <- .jabr_call(
    "c_jabr_ldlt", .jabr_type_code(type), ws, A, Lraw, D,
    perm, block2, upper, as.integer(herm),
    as.integer(.jabr_check_flag(pivot, "pivot")), as.integer(.jabr_check_flag(check, "check")),
    threads
  )
  L <- Lraw
  if (n > 0L) {
    L[upper.tri(L, diag = TRUE)] <- if (type == "complex") 0 + 0i else 0
    L <- .jabr_set_diag(L, .jabr_one(type))
  }
  F <- list(
    kind = "ldlt", type = type, dtype = type,
    n = n, shape = c(n, n), uplo = if (upper == 1L) "U" else "L",
    info = info, issuccess = (info == 0L),
    L = .jabr_new_matrix(L), D = .jabr_new_matrix(D), p = perm, perm = perm,
    block2 = as.logical(block2), hermitian = herm,
    .Lraw = L, .D = D, .p = perm, .block2 = as.logical(block2),
    .herm = herm
  )
  class(F) <- c("jabr_ldlt", "jabr_factor", "list")
  F
}

jabr_bunchkaufman <- function(A, uplo = "U", hermitian = NULL,
                              check = TRUE, threads = NULL,
                              workspace = NULL) {
  jabr_ldlt(A,
    uplo = uplo, pivot = TRUE, hermitian = hermitian,
    check = check, threads = threads, workspace = workspace
  )
}

.jabr_ldlt_solve_work <- function(F, work, threads = NULL, workspace = NULL) {
  type <- F$type
  n <- F$n
  perm <- F$.p
  permuted <- !identical(as.integer(perm), seq_len(n))
  if (permuted) work <- work[perm, , drop = FALSE]
  ws <- .jabr_ws(type, workspace)
  threads <- .jabr_check_threads(threads)
  one <- .jabr_one(type)
  code <- .jabr_type_code(type)
  .jabr_call(
    "c_jabr_trsm", code, ws, F$.Lraw, work, one,
    0L, 0L, 1L, 1L, threads
  )
  D <- F$.D
  block2 <- F$.block2
  herm <- F$.herm
  k <- 1L
  while (k <= n) {
    if (block2[k] && k < n) {
      a <- D[k, k]
      cc <- D[k + 1L, k + 1L]
      bb <- D[k + 1L, k]
      bbar <- if (herm) Conj(bb) else bb
      y1 <- work[k, ]
      y2 <- work[k + 1L, ]
      if (isTRUE(bb == 0)) {
        if (isTRUE(a == 0) || isTRUE(cc == 0)) {
          stop("LDLT solve: singular 2x2 block", call. = FALSE)
        }
        work[k, ] <- y1 / a
        work[k + 1L, ] <- y2 / cc
      } else {
        pp <- a / bb
        qq <- cc / bbar
        den <- pp * qq - 1
        if (isTRUE(den == 0)) {
          stop("LDLT solve: singular 2x2 block", call. = FALSE)
        }
        tt <- 1 / den
        work[k, ] <- tt * (qq * (y1 / bb) - y2 / bb)
        work[k + 1L, ] <- tt * (pp * (y2 / bbar) - y1 / bbar)
      }
      k <- k + 2L
    } else {
      d <- D[k, k]
      if (isTRUE(d == 0)) stop("LDLT solve: singular pivot", call. = FALSE)
      work[k, ] <- work[k, ] / d
      k <- k + 1L
    }
  }
  .jabr_call(
    "c_jabr_trsm", code, ws, F$.Lraw, work, one,
    0L, if (herm) 3L else 1L, 1L, 1L, threads
  )
  if (permuted) {
    out <- .jabr_zero_matrix(type, n, ncol(work))
    out[perm, ] <- work
    work <- out
  }
  work
}

.jabr_solve_ldlt <- function(a, b, threads = NULL, workspace = NULL) {
  n <- a$n
  if (missing(b)) {
    b <- .jabr_identity_matrix(a$type, n)
  }
  rhs <- .jabr_rhs_matrix(b, a$type, n)
  work <- .jabr_ldlt_solve_work(a, rhs$work, threads, workspace)
  .jabr_extract_rhs(work, n, rhs$is_vector)
}

.jabr_reconstruct_ldlt <- function(F) {
  L <- F$L
  D <- F$D
  R <- if (F$.herm) .jabr_adjoint_matrix(L) else .jabr_transpose_matrix(L)
  A <- jabr_gemm(L, D)
  A <- jabr_gemm(A, R)
  n <- F$n
  out <- .jabr_zero_matrix(F$type, n, n)
  if (n > 0L) out[F$.p, F$.p] <- A
  out
}

.jabr_det_parts_ldlt <- function(F) {
  if (F$n == 0L) {
    return(.jabr_one(F$type))
  }
  D <- F$.D
  block2 <- F$.block2
  n <- F$n
  parts <- .jabr_one(F$type)
  k <- 1L
  while (k <= n) {
    if (block2[k] && k < n) {
      a <- D[k, k]
      cc <- D[k + 1L, k + 1L]
      b1 <- D[k + 1L, k]
      b2 <- D[k, k + 1L]
      parts <- c(parts, a * cc - b1 * b2)
      k <- k + 2L
    } else {
      parts <- c(parts, D[k, k])
      k <- k + 1L
    }
  }
  parts
}

# ---- LU -------------------------------------------------------------------

jabr_lu <- function(A, check = TRUE, threads = NULL, workspace = NULL) {
  type <- .jabr_type_of(A)
  A <- .jabr_as_matrix(A, type, "A")
  m <- nrow(A)
  n <- ncol(A)
  k <- min(m, n)
  ws <- .jabr_ws(type, workspace)
  threads <- .jabr_check_threads(threads)
  out <- .jabr_zero_matrix(type, m, n)
  piv <- integer(k)
  info <- .jabr_call(
    "c_jabr_lu", .jabr_type_code(type), ws, A, out, piv,
    as.integer(.jabr_check_flag(check, "check")), threads
  )
  p <- seq_len(m)
  if (k > 0L) {
    for (i in seq_len(k)) {
      q <- piv[i]
      if (is.na(q) || q < 1L || q > m) stop("LU returned an invalid pivot", call. = FALSE)
      tmp <- p[i]
      p[i] <- p[q]
      p[q] <- tmp
    }
  }
  zero <- if (type == "complex") 0 + 0i else 0
  if (k > 0L) {
    L <- out[, seq_len(k), drop = FALSE]
    L[row(L) <= col(L)] <- zero
    L[cbind(seq_len(k), seq_len(k))] <- .jabr_one(type)
    U <- out[seq_len(k), , drop = FALSE]
    U[row(U) > col(U)] <- zero
  } else {
    L <- .jabr_zero_matrix(type, m, k)
    U <- .jabr_zero_matrix(type, k, n)
  }
  F <- list(
    kind = "lu", type = type, dtype = type, shape = c(m, n),
    m = m, n = n, info = info, issuccess = (info == 0L),
    factors = out, L = .jabr_new_matrix(L), U = .jabr_new_matrix(U),
    p = p, perm = p, ipiv = piv,
    .factors = out, .p = p, .ipiv = piv
  )
  class(F) <- c("jabr_lu", "jabr_factor", "list")
  F
}

.jabr_lu_solve_work <- function(F, work, threads = NULL, workspace = NULL) {
  m <- F$m
  n <- F$n
  if (m != n) {
    stop(sprintf("LU solve requires a square factor, got %d x %d", m, n), call. = FALSE)
  }
  type <- F$type
  ipiv <- F$.ipiv
  for (i in seq_len(n)) {
    q <- ipiv[i]
    if (q != i) {
      tmp <- work[i, ]
      work[i, ] <- work[q, ]
      work[q, ] <- tmp
    }
  }
  ws <- .jabr_ws(type, workspace)
  threads <- .jabr_check_threads(threads)
  one <- .jabr_one(type)
  code <- .jabr_type_code(type)
  .jabr_call(
    "c_jabr_trsm", code, ws, F$.factors, work, one,
    0L, 0L, 1L, 1L, threads
  )
  .jabr_call(
    "c_jabr_trsm", code, ws, F$.factors, work, one,
    1L, 0L, 0L, 1L, threads
  )
  work
}

.jabr_solve_lu <- function(a, b, threads = NULL, workspace = NULL) {
  if (a$m != a$n) stop("LU solve requires a square factor", call. = FALSE)
  n <- a$n
  if (missing(b)) {
    b <- .jabr_identity_matrix(a$type, n)
  }
  rhs <- .jabr_rhs_matrix(b, a$type, n)
  work <- .jabr_lu_solve_work(a, rhs$work, threads, workspace)
  .jabr_extract_rhs(work, n, rhs$is_vector)
}

.jabr_reconstruct_lu <- function(F) {
  LU <- jabr_gemm(F$L, F$U)
  out <- .jabr_zero_matrix(F$type, F$m, F$n)
  if (F$m > 0L) out[F$.p, ] <- LU
  out
}

.jabr_det_parts_lu <- function(F) {
  if (F$m != F$n) stop("LU determinant requires a square factor", call. = FALSE)
  if (F$n == 0L) {
    return(.jabr_one(F$type))
  }
  c(.jabr_diag_vector(F$.factors), .jabr_perm_sign(F$.p))
}

# ---- QR -------------------------------------------------------------------

.jabr_qr_is_zero <- function(x) {
  isTRUE(x == 0)
}

.jabr_qr_apply_reflector <- function(Y, i, factors, tau) {
  t <- tau[i]
  if (.jabr_qr_is_zero(t)) {
    return(Y)
  }
  m <- nrow(Y)
  len <- m - i + 1L
  if (len <= 0L) {
    return(Y)
  }
  v <- if (is.complex(Y)) complex(len) else numeric(len)
  v[1L] <- 1
  if (len > 1L) v[2L:len] <- factors[(i + 1L):m, i]
  sub <- Y[i:m, , drop = FALSE]
  vt <- if (is.complex(v)) Conj(v) else v
  w <- if (is.complex(sub)) complex(length.out = ncol(sub)) else numeric(ncol(sub))
  for (j in seq_len(ncol(sub))) w[j] <- t * sum(vt * sub[, j])
  for (ii in seq_len(len)) sub[ii, ] <- sub[ii, ] - v[ii] * w
  Y[i:m, ] <- sub
  Y
}

.jabr_qr_build_Q <- function(factors, tau, m, n, full = FALSE) {
  k <- min(m, n)
  cols <- if (.jabr_check_flag(full, "full")) m else k
  type <- if (is.complex(factors)) "complex" else "double"
  Q <- .jabr_zero_matrix(type, m, cols)
  if (min(m, cols) > 0L) {
    Q[cbind(seq_len(min(m, cols)), seq_len(min(m, cols)))] <- .jabr_one(type)
  }
  if (k > 0L && cols > 0L) {
    for (i in rev(seq_len(k))) Q <- .jabr_qr_apply_reflector(Q, i, factors, tau)
  }
  Q
}

.jabr_make_qr_object <- function(factors, tau, p, m, n, pivoted, full, info,
                                 type) {
  k <- min(m, n)
  zero <- if (type == "complex") 0 + 0i else 0
  # full = TRUE: R is m x n (zero rows below k) so that Q %*% R conforms with
  # the m x m Q; otherwise the thin k x n factor.
  R <- .jabr_zero_matrix(type, if (.jabr_check_flag(full, "full")) m else k, n)
  if (k > 0L) {
    Rk <- factors[seq_len(k), , drop = FALSE]
    Rk[row(Rk) > col(Rk)] <- zero
    R[seq_len(k), ] <- Rk
  }
  Q <- .jabr_qr_build_Q(factors, tau, m, n, full)
  F <- list(
    kind = "qr", type = type, dtype = type, shape = c(m, n),
    m = m, n = n, info = info, issuccess = (info == 0L),
    factors = factors, Q = .jabr_new_matrix(Q), R = .jabr_new_matrix(R),
    tau = tau, p = p, perm = p, pivoted = isTRUE(pivoted),
    full = .jabr_check_flag(full, "full"),
    .factors = factors, .tau = tau, .p = p
  )
  class(F) <- c("jabr_qr", "jabr_factor", "list")
  F
}

jabr_qr <- function(A, pivot = FALSE, full = FALSE, threads = NULL,
                    workspace = NULL) {
  type <- .jabr_type_of(A)
  A <- .jabr_as_matrix(A, type, "A")
  m <- nrow(A)
  n <- ncol(A)
  k <- min(m, n)
  ws <- .jabr_ws(type, workspace)
  threads <- .jabr_check_threads(threads)
  out <- .jabr_zero_matrix(type, m, n)
  tau <- if (type == "complex") complex(k) else numeric(k)
  piv <- integer(n)
  info <- .jabr_call(
    "c_jabr_qr", .jabr_type_code(type), ws, A, out, tau, piv,
    as.integer(.jabr_check_flag(pivot, "pivot")), threads
  )
  .jabr_make_qr_object(
    out, tau, piv, m, n, .jabr_check_flag(pivot, "pivot"), .jabr_check_flag(full, "full"),
    info, type
  )
}

.jabr_qr_solve_work <- function(F, work, threads = NULL, workspace = NULL) {
  m <- F$m
  n <- F$n
  if (m < n) {
    stop(sprintf("QR solve requires rows >= cols, got %d x %d", m, n), call. = FALSE)
  }
  k <- min(m, n)
  factors <- F$.factors
  tau <- F$.tau
  if (k > 0L) {
    for (i in seq_len(k)) work <- .jabr_qr_apply_reflector(work, i, factors, tau)
  }
  top <- work[seq_len(n), , drop = FALSE]
  ws <- .jabr_ws(F$type, workspace)
  threads <- .jabr_check_threads(threads)
  R <- factors[seq_len(n), seq_len(n), drop = FALSE]
  .jabr_call(
    "c_jabr_trsm", .jabr_type_code(F$type), ws, R, top,
    .jabr_one(F$type), 1L, 0L, 0L, 1L, threads
  )
  work[seq_len(n), ] <- top
  if (isTRUE(F$pivoted) && n > 0L) {
    p <- F$.p
    tmp <- .jabr_zero_matrix(F$type, n, ncol(work))
    tmp[p[seq_len(n)], ] <- work[seq_len(n), , drop = FALSE]
    work[seq_len(n), ] <- tmp
  }
  work
}

.jabr_solve_qr <- function(a, b, threads = NULL, workspace = NULL) {
  m <- a$m
  n <- a$n
  if (m < n) stop("QR solve requires rows >= cols", call. = FALSE)
  if (missing(b)) {
    if (m != n) stop("solve(QR factor) without b needs a square factor", call. = FALSE)
    b <- .jabr_identity_matrix(a$type, n)
  }
  rhs <- .jabr_rhs_matrix(b, a$type, m)
  work <- .jabr_qr_solve_work(a, rhs$work, threads, workspace)
  .jabr_extract_rhs(work, n, rhs$is_vector)
}

.jabr_reconstruct_qr <- function(F) {
  m <- F$m
  n <- F$n
  k <- min(m, n)
  Q <- .jabr_qr_build_Q(F$.factors, F$.tau, m, n, FALSE)
  zero <- if (F$type == "complex") 0 + 0i else 0
  if (k > 0L) {
    R <- F$.factors[seq_len(k), , drop = FALSE]
    R[row(R) > col(R)] <- zero
  } else {
    R <- .jabr_zero_matrix(F$type, 0L, n)
  }
  A <- jabr_gemm(Q, R)
  if (isTRUE(F$pivoted) && n > 0L) {
    out <- .jabr_zero_matrix(F$type, m, n)
    out[, F$.p] <- A
    return(out)
  }
  A
}

.jabr_det_parts_qr <- function(F) {
  if (F$m != F$n) stop("QR determinant requires a square factor", call. = FALSE)
  n <- F$n
  if (n == 0L) {
    return(.jabr_one(F$type))
  }
  neg <- FALSE
  for (i in seq_len(n)) {
    if (!.jabr_qr_is_zero(F$.tau[i])) neg <- !neg
  }
  if (isTRUE(F$pivoted) && .jabr_perm_sign(F$.p) < 0) neg <- !neg
  c(.jabr_diag_vector(F$.factors), if (neg) -1 else 1)
}

# ---- LQ -------------------------------------------------------------------

jabr_lq <- function(A, threads = NULL, workspace = NULL) {
  type <- .jabr_type_of(A)
  A <- .jabr_as_matrix(A, type, "A")
  m <- nrow(A)
  n <- ncol(A)
  k <- min(m, n)
  ws <- .jabr_ws(type, workspace)
  threads <- .jabr_check_threads(threads)
  At <- if (type == "complex") .jabr_adjoint_matrix(A) else .jabr_transpose_matrix(A)
  At <- .jabr_as_matrix(At, type, "A")
  qr_n <- nrow(At) # n
  qr_m <- ncol(At) # m
  out <- .jabr_zero_matrix(type, qr_n, qr_m)
  tau <- if (type == "complex") complex(k) else numeric(k)
  piv <- integer(qr_m)
  info <- .jabr_call(
    "c_jabr_qr", .jabr_type_code(type), ws, At, out, tau, piv,
    0L, threads
  )
  qr <- .jabr_make_qr_object(out, tau, piv, qr_n, qr_m, FALSE, TRUE, info, type)
  zero <- if (type == "complex") 0 + 0i else 0
  if (k > 0L) {
    R <- out[seq_len(k), , drop = FALSE]
    R[row(R) > col(R)] <- zero
    L <- if (type == "complex") .jabr_adjoint_matrix(R) else .jabr_transpose_matrix(R)
  } else {
    L <- .jabr_zero_matrix(type, m, k)
  }
  Qt <- .jabr_qr_build_Q(out, tau, qr_n, qr_m, TRUE)
  Q <- if (type == "complex") .jabr_adjoint_matrix(Qt) else .jabr_transpose_matrix(Qt)
  # The thin k x n factor (also for k == 0, where the full Q would be n x n).
  Q <- Q[seq_len(k), , drop = FALSE]
  F <- list(
    kind = "lq", type = type, dtype = type, shape = c(m, n),
    m = m, n = n, info = info, issuccess = (info == 0L),
    factors = out, L = .jabr_new_matrix(L), Q = .jabr_new_matrix(Q),
    qr = qr, tau = tau,
    .factors = out, .tau = tau, .qr_factors = out, .qr_tau = tau
  )
  class(F) <- c("jabr_lq", "jabr_factor", "list")
  F
}

.jabr_solve_lq <- function(a, b, threads = NULL, workspace = NULL) {
  m <- a$m
  n <- a$n
  k <- min(m, n)
  if (m > n) stop("LQ solve requires rows <= cols", call. = FALSE)
  if (missing(b)) {
    if (m != n) stop("solve(LQ factor) without b needs a square factor", call. = FALSE)
    b <- .jabr_identity_matrix(a$type, m)
  }
  rhs <- .jabr_rhs_matrix(b, a$type, m)
  top <- rhs$work
  type <- a$type
  ws <- .jabr_ws(type, workspace)
  threads <- .jabr_check_threads(threads)
  Lmat <- a$L
  if (k > 0L) {
    Lmat <- Lmat[seq_len(m), seq_len(m), drop = FALSE]
    .jabr_call(
      "c_jabr_trsm", .jabr_type_code(type), ws, Lmat, top,
      .jabr_one(type), 0L, 0L, 0L, 1L, threads
    )
  }
  work <- .jabr_zero_matrix(type, n, ncol(top))
  if (m > 0L) work[seq_len(m), ] <- top
  if (k > 0L) {
    for (i in rev(seq_len(k))) {
      work <- .jabr_qr_apply_reflector(work, i, a$.qr_factors, a$.qr_tau)
    }
  }
  .jabr_extract_rhs(work, n, rhs$is_vector)
}

.jabr_reconstruct_lq <- function(F) {
  jabr_gemm(F$L, F$Q)
}

.jabr_det_parts_lq <- function(F) {
  if (F$m != F$n) stop("LQ determinant requires a square factor", call. = FALSE)
  n <- F$n
  if (n == 0L) {
    return(.jabr_one(F$type))
  }
  neg <- FALSE
  for (i in seq_len(n)) {
    if (!.jabr_qr_is_zero(F$.tau[i])) neg <- !neg
  }
  c(.jabr_diag_vector(F$L), if (neg) -1 else 1)
}

# ---- Eigen / SVD ---------------------------------------------------------

.jabr_check_flag <- function(x, what) {
  if (!is.logical(x) || length(x) != 1L || is.na(x)) {
    stop(sprintf("%s must be TRUE or FALSE", what), call. = FALSE)
  }
  x
}

.jabr_eigen_impl <- function(A, uplo, hermitian, vectors, threads, workspace) {
  hermitian <- .jabr_check_flag(hermitian, "hermitian")
  # Validate uplo up front: the general path never reads it, so a typo
  # would otherwise pass silently.
  .jabr_parse_uplo(uplo)
  inp <- .jabr_factor_input(A)
  type <- inp$type
  A <- inp$A
  n <- nrow(A)
  ws <- .jabr_ws(type, workspace)
  threads <- .jabr_check_threads(threads)
  code <- .jabr_type_code(type)
  if (hermitian) {
    values <- numeric(n)
    V <- if (vectors) .jabr_zero_matrix(type, n, n) else NULL
    info <- .jabr_call(
      "c_jabr_eigen_sym", code, ws, A, values, V,
      .jabr_parse_uplo(uplo), threads
    )
  } else {
    values <- complex(n)
    V <- if (vectors) .jabr_zero_matrix("complex", n, n) else NULL
    info <- .jabr_call("c_jabr_eigen_general", code, ws, A, values, V, threads)
  }
  F <- list(
    kind = "eigen", type = type, dtype = type, n = n, shape = c(n, n),
    info = info, issuccess = (info == 0L), hermitian = hermitian,
    values = values, vectors = V
  )
  class(F) <- c("jabr_eigen", "jabr_factor", "list")
  F
}

jabr_eigen <- function(A, uplo = "U", hermitian = FALSE, threads = NULL,
                       workspace = NULL) {
  .jabr_eigen_impl(A, uplo, hermitian, TRUE, threads, workspace)
}

jabr_eigvals <- function(A, uplo = "U", hermitian = FALSE, threads = NULL,
                         workspace = NULL) {
  .jabr_eigen_impl(A, uplo, hermitian, FALSE, threads, workspace)$values
}

.jabr_svd_impl <- function(A, full, vectors, threads, workspace) {
  full <- .jabr_check_flag(full, "full")
  type <- .jabr_type_of(A)
  A <- .jabr_as_matrix(A, type, "A")
  m <- nrow(A)
  n <- ncol(A)
  k <- min(m, n)
  ws <- .jabr_ws(type, workspace)
  threads <- .jabr_check_threads(threads)
  S <- numeric(k)
  U <- Vt <- NULL
  if (vectors) {
    U <- .jabr_zero_matrix(type, m, if (full) m else k)
    Vt <- .jabr_zero_matrix(type, if (full) n else k, n)
  }
  info <- .jabr_call(
    "c_jabr_svd", .jabr_type_code(type), ws, A, U, S, Vt,
    as.integer(full), threads
  )
  F <- list(
    kind = "svd", type = type, dtype = type, m = m, n = n, shape = c(m, n),
    info = info, issuccess = (info == 0L), full = full,
    U = U, S = S, d = S, Vt = Vt,
    V = if (vectors) .jabr_adjoint_matrix(Vt) else NULL
  )
  class(F) <- c("jabr_svd", "jabr_factor", "list")
  F
}

jabr_svd <- function(A, full = FALSE, threads = NULL, workspace = NULL) {
  .jabr_svd_impl(A, full, TRUE, threads, workspace)
}

jabr_svdvals <- function(A, threads = NULL, workspace = NULL) {
  .jabr_svd_impl(A, FALSE, FALSE, threads, workspace)$S
}

.jabr_reconstruct_eigen <- function(F) {
  V <- F$vectors
  VD <- V * rep(F$values, each = F$n)
  if (F$hermitian) {
    return(jabr_mul(VD, .jabr_adjoint_matrix(V)))
  }
  # A = V D V^-1 (complex for real inputs too).
  jabr_rdiv(VD, V)
}

.jabr_reconstruct_svd <- function(F) {
  k <- length(F$S)
  U <- F$U[, seq_len(k), drop = FALSE]
  Vt <- F$Vt[seq_len(k), , drop = FALSE]
  jabr_mul(U * rep(F$S, each = nrow(U)), Vt)
}

# ---- Generic factor API ---------------------------------------------------

jabr_issuccess <- function(F) {
  isTRUE(
    (inherits(F, "jabr_factor") || inherits(F, "jabr_sparse_factor")) &&
      isTRUE(F$issuccess)
  )
}

jabr_factorize <- function(A, check = TRUE, threads = NULL, workspace = NULL) {
  jabr_lu(A, check = check, threads = threads, workspace = workspace)
}

# Scalars whose product is the determinant. logabsdet sums their logs, so it
# neither overflows nor underflows where the determinant itself would.
.jabr_factor_det_parts <- function(F) {
  switch(F$kind,
    cholesky = .jabr_det_parts_cholesky(F),
    ldlt = .jabr_det_parts_ldlt(F),
    lu = .jabr_det_parts_lu(F),
    qr = .jabr_det_parts_qr(F),
    lq = .jabr_det_parts_lq(F),
    stop("unknown factor kind", call. = FALSE)
  )
}

.jabr_factor_det <- function(F) {
  prod(.jabr_factor_det_parts(F))
}

.jabr_reconstruct_factor <- function(F) {
  switch(F$kind,
    cholesky = .jabr_reconstruct_cholesky(F),
    ldlt = .jabr_reconstruct_ldlt(F),
    lu = .jabr_reconstruct_lu(F),
    qr = .jabr_reconstruct_qr(F),
    lq = .jabr_reconstruct_lq(F),
    eigen = .jabr_reconstruct_eigen(F),
    svd = .jabr_reconstruct_svd(F),
    stop("unknown factor kind", call. = FALSE)
  )
}

.jabr_factor_solve <- function(F, b, threads = NULL, workspace = NULL) {
  switch(F$kind,
    cholesky = .jabr_solve_cholesky(F, b,
      threads = threads,
      workspace = workspace
    ),
    ldlt = .jabr_solve_ldlt(F, b, threads = threads, workspace = workspace),
    lu = .jabr_solve_lu(F, b, threads = threads, workspace = workspace),
    qr = .jabr_solve_qr(F, b, threads = threads, workspace = workspace),
    lq = .jabr_solve_lq(F, b, threads = threads, workspace = workspace),
    stop("unknown factor kind", call. = FALSE)
  )
}

jabr_reconstruct <- function(F) {
  .jabr_reconstruct_factor(F)
}

# In-place aliases for users coming from Julia: they return the factor object
# holding the compact storage, matching jabr_lu()/jabr_qr()/... in R.
jabr_lu_factor <- jabr_lu
jabr_qr_factor <- jabr_qr
jabr_cholesky_factor <- jabr_cholesky
jabr_ldlt_factor <- jabr_ldlt
