# Copyright (c) 2026 Mohamed Tarek. MIT License (see LICENSE).
# BLAS levels 1-3 and the packed/band routines, backed by the Zig libjabr
# kernels.  The R API is functional: operations that BLAS performs in place
# return a new R object instead of modifying a caller's vector or matrix.
# Pivots and indices use R's usual 1-based convention.

# ---------------------------------------------------------------------------
# Level 3
# ---------------------------------------------------------------------------

jabr_gemm <- function(A, B, alpha = 1, beta = 0, trans_a = "N", trans_b = "N",
                      C = NULL, threads = NULL, workspace = NULL) {
  type <- .jabr_type_of(A, B, alpha, beta, C)
  op_a <- .jabr_parse_op(trans_a, "trans_a")
  op_b <- .jabr_parse_op(trans_b, "trans_b")
  A <- .jabr_as_matrix(A, type, "A")
  B <- .jabr_as_matrix(B, type, "B")
  sa <- .jabr_op_shape(dim(A), op_a)
  sb <- .jabr_op_shape(dim(B), op_b)
  if (sa[2L] != sb[1L]) {
    stop(sprintf(
      "gemm dimension mismatch: (%d x %d) x (%d x %d)",
      sa[1L], sa[2L], sb[1L], sb[2L]
    ), call. = FALSE)
  }
  out <- .jabr_output_matrix(C, type, sa[1L], sb[2L], what = "C")
  ws <- .jabr_ws(type, workspace)
  threads <- .jabr_check_threads(threads)
  .jabr_call(
    "c_jabr_gemm", .jabr_type_code(type), ws, out, A, B,
    op_a, op_b,
    .jabr_as_scalar(alpha, type, "alpha"),
    .jabr_as_scalar(beta, type, "beta"), threads
  )
  .jabr_new_matrix(out)
}

jabr_gemmt <- function(A, B, alpha = 1, beta = 0, trans_a = "N", trans_b = "N",
                       uplo = "U", C = NULL, threads = NULL,
                       workspace = NULL) {
  type <- .jabr_type_of(A, B, alpha, beta, C)
  op_a <- .jabr_parse_op(trans_a, "trans_a")
  op_b <- .jabr_parse_op(trans_b, "trans_b")
  upper <- .jabr_parse_uplo(uplo)
  A <- .jabr_as_matrix(A, type, "A")
  B <- .jabr_as_matrix(B, type, "B")
  sa <- .jabr_op_shape(dim(A), op_a)
  sb <- .jabr_op_shape(dim(B), op_b)
  if (sa[2L] != sb[1L] || sa[1L] != sb[2L]) {
    stop(sprintf(
      "gemmt needs a square product, got (%d x %d) and (%d x %d)",
      sa[1L], sa[2L], sb[1L], sb[2L]
    ), call. = FALSE)
  }
  out <- .jabr_output_matrix(C, type, sa[1L], sa[1L], what = "C")
  ws <- .jabr_ws(type, workspace)
  threads <- .jabr_check_threads(threads)
  .jabr_call(
    "c_jabr_gemmt", .jabr_type_code(type), ws, out, A, B,
    op_a, op_b,
    .jabr_as_scalar(alpha, type, "alpha"),
    .jabr_as_scalar(beta, type, "beta"), upper, threads
  )
  .jabr_new_matrix(out)
}

.jabr_rankk <- function(A, B = NULL, alpha = 1, beta = 0, trans_a = "N",
                        trans_b = "N", uplo = "U", hermitian = FALSE,
                        C = NULL, threads = NULL, workspace = NULL) {
  type <- .jabr_type_of(A, B, alpha, beta, C)
  op_a <- .jabr_parse_op(trans_a, "trans_a")
  op_b <- .jabr_parse_op(trans_b, "trans_b")
  upper <- .jabr_parse_uplo(uplo)
  if (.jabr_check_flag(hermitian, "hermitian")) {
    alpha_c <- as.complex(alpha)
    beta_c <- as.complex(beta)
    if (Im(beta_c) != 0) {
      stop("Hermitian rank-k updates require a real beta", call. = FALSE)
    }
    if (is.null(B) && Im(alpha_c) != 0) {
      stop("HERK requires a real alpha", call. = FALSE)
    }
  }
  A <- .jabr_as_matrix(A, type, "A")
  sa <- .jabr_op_shape(dim(A), op_a)
  if (!is.null(B)) {
    B <- .jabr_as_matrix(B, type, "B")
    sb <- .jabr_op_shape(dim(B), op_b)
    if (!identical(sa, sb)) {
      stop(sprintf(
        "rank-k operand shapes differ: (%d x %d) vs (%d x %d)",
        sa[1L], sa[2L], sb[1L], sb[2L]
      ), call. = FALSE)
    }
  }
  n <- sa[1L]
  out <- .jabr_output_matrix(C, type, n, n, what = "C")
  ws <- .jabr_ws(type, workspace)
  threads <- .jabr_check_threads(threads)
  .jabr_call(
    "c_jabr_rankk", .jabr_type_code(type), ws, out, A, B,
    op_a, if (is.null(B)) 0L else op_b,
    .jabr_as_scalar(alpha, type, "alpha"),
    .jabr_as_scalar(beta, type, "beta"),
    upper, as.integer(.jabr_check_flag(hermitian, "hermitian")), threads
  )
  .jabr_new_matrix(out)
}

jabr_syrk <- function(A, alpha = 1, beta = 0, trans = "N", uplo = "U",
                      C = NULL, threads = NULL, workspace = NULL) {
  .jabr_rankk(A, NULL,
    alpha = alpha, beta = beta, trans_a = trans,
    uplo = uplo, hermitian = FALSE, C = C, threads = threads,
    workspace = workspace
  )
}

jabr_herk <- function(A, alpha = 1, beta = 0, trans = "N", uplo = "U",
                      C = NULL, threads = NULL, workspace = NULL) {
  .jabr_rankk(A, NULL,
    alpha = alpha, beta = beta, trans_a = trans,
    uplo = uplo, hermitian = TRUE, C = C, threads = threads,
    workspace = workspace
  )
}

jabr_syr2k <- function(A, B, alpha = 1, beta = 0, trans_a = "N",
                       trans_b = "N", uplo = "U", C = NULL, threads = NULL,
                       workspace = NULL) {
  .jabr_rankk(A, B,
    alpha = alpha, beta = beta, trans_a = trans_a,
    trans_b = trans_b, uplo = uplo, hermitian = FALSE, C = C,
    threads = threads, workspace = workspace
  )
}

jabr_her2k <- function(A, B, alpha = 1, beta = 0, trans_a = "N",
                       trans_b = "N", uplo = "U", C = NULL, threads = NULL,
                       workspace = NULL) {
  .jabr_rankk(A, B,
    alpha = alpha, beta = beta, trans_a = trans_a,
    trans_b = trans_b, uplo = uplo, hermitian = TRUE, C = C,
    threads = threads, workspace = workspace
  )
}

jabr_symm <- function(A, B, side = "L", uplo = "U", hermitian = FALSE,
                      conj_a = FALSE, alpha = 1, beta = 0, trans_b = "N",
                      C = NULL, threads = NULL, workspace = NULL) {
  type <- .jabr_type_of(A, B, alpha, beta, C)
  op_b <- .jabr_parse_op(trans_b, "trans_b")
  upper <- .jabr_parse_uplo(uplo)
  side_left <- .jabr_parse_side(side, "L")
  A <- .jabr_as_matrix(A, type, "A")
  B <- .jabr_as_matrix(B, type, "B")
  if (nrow(A) != ncol(A)) stop("symm: A must be square", call. = FALSE)
  sb <- .jabr_op_shape(dim(B), op_b)
  if (isTRUE(as.logical(side_left))) {
    if (sb[1L] != nrow(A)) {
      stop(sprintf(
        "symm dimension mismatch: A is %d x %d, op(B) is %d x %d",
        nrow(A), ncol(A), sb[1L], sb[2L]
      ), call. = FALSE)
    }
    out_nrow <- nrow(A)
    out_ncol <- sb[2L]
  } else {
    if (sb[2L] != nrow(A)) {
      stop(sprintf(
        "symm dimension mismatch: A is %d x %d, op(B) is %d x %d",
        nrow(A), ncol(A), sb[1L], sb[2L]
      ), call. = FALSE)
    }
    out_nrow <- sb[1L]
    out_ncol <- nrow(A)
  }
  out <- .jabr_output_matrix(C, type, out_nrow, out_ncol, what = "C")
  ws <- .jabr_ws(type, workspace)
  threads <- .jabr_check_threads(threads)
  .jabr_call(
    "c_jabr_symm", .jabr_type_code(type), ws, out, A, B,
    op_b, .jabr_as_scalar(alpha, type, "alpha"),
    .jabr_as_scalar(beta, type, "beta"), upper,
    as.integer(.jabr_check_flag(hermitian, "hermitian")), as.integer(.jabr_check_flag(conj_a, "conj_a")),
    side_left, threads
  )
  .jabr_new_matrix(out)
}

jabr_hemm <- function(A, B, side = "L", uplo = "U", conj_a = FALSE,
                      alpha = 1, beta = 0, trans_b = "N", C = NULL,
                      threads = NULL, workspace = NULL) {
  jabr_symm(A, B,
    side = side, uplo = uplo, hermitian = TRUE,
    conj_a = conj_a, alpha = alpha, beta = beta, trans_b = trans_b,
    C = C, threads = threads, workspace = workspace
  )
}

.jabr_tri_matrix <- function(fn, A, X, side, uplo, trans_a, diag,
                             alpha, threads, workspace) {
  type <- .jabr_type_of(A, X, alpha)
  upper <- .jabr_parse_uplo(uplo)
  op_a <- .jabr_parse_op(trans_a, "trans_a")
  unit <- .jabr_parse_diag(diag)
  side_left <- .jabr_parse_side(side, "L")
  A <- .jabr_as_matrix(A, type, "A")
  X <- .jabr_as_matrix(X, type, "X")
  if (nrow(A) != ncol(A)) stop(sprintf("%s: A must be square", fn), call. = FALSE)
  n <- nrow(A)
  if (isTRUE(as.logical(side_left))) {
    if (nrow(X) != n) stop(sprintf("%s: X has %d rows, expected %d", fn, nrow(X), n), call. = FALSE)
  } else {
    if (ncol(X) != n) stop(sprintf("%s: X has %d columns, expected %d", fn, ncol(X), n), call. = FALSE)
  }
  out <- .jabr_working_matrix(X, type, "X")
  ws <- .jabr_ws(type, workspace)
  threads <- .jabr_check_threads(threads)
  .jabr_call(
    if (fn == "trmm") "c_jabr_trmm" else "c_jabr_trsm",
    .jabr_type_code(type), ws, A, out,
    .jabr_as_scalar(alpha, type, "alpha"), upper, op_a, unit,
    side_left, threads
  )
  out
}

jabr_trmm <- function(A, X, side = "L", uplo = "U", trans_a = "N",
                      diag = "N", alpha = 1, threads = NULL,
                      workspace = NULL) {
  .jabr_new_matrix(.jabr_tri_matrix(
    "trmm", A, X, side, uplo, trans_a, diag,
    alpha, threads, workspace
  ))
}

jabr_trsm <- function(A, X, side = "L", uplo = "U", trans_a = "N",
                      diag = "N", alpha = 1, threads = NULL,
                      workspace = NULL) {
  .jabr_new_matrix(.jabr_tri_matrix(
    "trsm", A, X, side, uplo, trans_a, diag,
    alpha, threads, workspace
  ))
}

# ---------------------------------------------------------------------------
# Level 1
# ---------------------------------------------------------------------------

.jabr_flat_pair <- function(x, y) {
  type <- .jabr_type_of(x, y)
  x <- .jabr_as_flat(x, type, "x")
  y <- .jabr_as_flat(y, type, "y")
  if (length(x) != length(y)) {
    stop(sprintf("vector length mismatch: %d vs %d", length(x), length(y)), call. = FALSE)
  }
  list(type = type, x = x, y = y)
}

jabr_dot <- function(x, y) {
  p <- .jabr_flat_pair(x, y)
  .jabr_call("c_jabr_dot", .jabr_type_code(p$type), p$x, p$y, 0L)
}

jabr_dotu <- function(x, y) jabr_dot(x, y)

jabr_dotc <- function(x, y) {
  p <- .jabr_flat_pair(x, y)
  .jabr_call("c_jabr_dot", .jabr_type_code(p$type), p$x, p$y, 1L)
}

jabr_vdot <- function(x, y) jabr_dotc(x, y)

jabr_nrm2 <- function(x) {
  type <- .jabr_type_of(x)
  x <- .jabr_as_flat(x, type, "x")
  .jabr_call("c_jabr_nrm2", .jabr_type_code(type), x)
}

jabr_asum <- function(x) {
  type <- .jabr_type_of(x)
  x <- .jabr_as_flat(x, type, "x")
  .jabr_call("c_jabr_asum", .jabr_type_code(type), x)
}

jabr_iamax <- function(x) {
  type <- .jabr_type_of(x)
  x <- .jabr_as_flat(x, type, "x")
  .jabr_call("c_jabr_iamax", .jabr_type_code(type), x)
}

jabr_axpy <- function(alpha, x, y) {
  type <- .jabr_type_of(alpha, x, y)
  x <- .jabr_as_vector(x, type, "x")
  if (length(x) != length(.jabr_as_vector(y, type, "y"))) {
    stop("axpy: x and y must have the same length", call. = FALSE)
  }
  out <- .jabr_working_vector(y, type, "y")
  .jabr_call(
    "c_jabr_axpy", .jabr_type_code(type),
    .jabr_as_scalar(alpha, type, "alpha"), x, out
  )
  out
}

jabr_axpby <- function(alpha, x, beta, y) {
  type <- .jabr_type_of(alpha, x, beta, y)
  x <- .jabr_as_vector(x, type, "x")
  if (length(x) != length(.jabr_as_vector(y, type, "y"))) {
    stop("axpby: x and y must have the same length", call. = FALSE)
  }
  out <- .jabr_working_vector(y, type, "y")
  .jabr_call(
    "c_jabr_axpby", .jabr_type_code(type),
    .jabr_as_scalar(alpha, type, "alpha"), x,
    .jabr_as_scalar(beta, type, "beta"), out
  )
  out
}

jabr_scal <- function(alpha, x) {
  type <- .jabr_type_of(alpha, x)
  out <- .jabr_working_vector(x, type, "x")
  .jabr_call(
    "c_jabr_scal", .jabr_type_code(type),
    .jabr_as_scalar(alpha, type, "alpha"), out
  )
  out
}

jabr_copy <- function(x) {
  type <- .jabr_type_of(x)
  out <- .jabr_working_vector(x, type, "x")
  out
}

jabr_swap <- function(x, y) {
  type <- .jabr_type_of(x, y)
  x <- .jabr_as_vector(x, type, "x")
  y <- .jabr_as_vector(y, type, "y")
  if (length(x) != length(y)) stop("swap: x and y must have the same length", call. = FALSE)
  xo <- .jabr_working_vector(x, type, "x")
  yo <- .jabr_working_vector(y, type, "y")
  .jabr_call("c_jabr_swap", .jabr_type_code(type), xo, yo)
  list(x = xo, y = yo)
}

jabr_rot <- function(x, y, c, s) {
  type <- .jabr_type_of(x, y, c, s)
  x <- .jabr_as_vector(x, type, "x")
  y <- .jabr_as_vector(y, type, "y")
  if (length(x) != length(y)) stop("rot: x and y must have the same length", call. = FALSE)
  xo <- .jabr_working_vector(x, type, "x")
  yo <- .jabr_working_vector(y, type, "y")
  .jabr_call(
    "c_jabr_rot", .jabr_type_code(type), xo, yo,
    .jabr_as_scalar(c, "double", "c"),
    .jabr_as_scalar(s, type, "s")
  )
  list(x = xo, y = yo)
}

jabr_rotg <- function(a, b) {
  type <- .jabr_type_of(a, b)
  res <- .jabr_call(
    "c_jabr_rotg", .jabr_type_code(type),
    .jabr_as_scalar(a, type, "a"), .jabr_as_scalar(b, type, "b")
  )
  names(res) <- c("r", "c", "s")
  res
}

jabr_rotm <- function(x, y, param) {
  type <- .jabr_type_of(x, y)
  if (type != "double") stop("rotm is defined for real types only", call. = FALSE)
  x <- .jabr_as_vector(x, type, "x")
  y <- .jabr_as_vector(y, type, "y")
  if (length(x) != length(y)) stop("rotm: x and y must have the same length", call. = FALSE)
  if (!is.numeric(param) || length(param) != 5L) stop("rotm param must have 5 entries", call. = FALSE)
  xo <- .jabr_working_vector(x, type, "x")
  yo <- .jabr_working_vector(y, type, "y")
  .jabr_call("c_jabr_rotm", .jabr_type_code(type), xo, yo, as.double(param))
  list(x = xo, y = yo)
}

jabr_rotmg <- function(d1, d2, x1, y1) {
  if (is.complex(d1) || is.complex(d2) || is.complex(x1) || is.complex(y1)) {
    stop("rotmg is defined for real types only", call. = FALSE)
  }
  res <- .jabr_call(
    "c_jabr_rotmg", 0L, as.double(d1), as.double(d2),
    as.double(x1), as.double(y1)
  )
  names(res) <- c("d1", "d2", "x1", "param")
  res
}

# ---------------------------------------------------------------------------
# Level 2
# ---------------------------------------------------------------------------

jabr_gemv <- function(A, x, alpha = 1, beta = 0, y = NULL, trans = "N",
                      workspace = NULL) {
  type <- .jabr_type_of(A, x, alpha, beta, y)
  .jabr_check_unused_workspace(type, workspace)
  op <- .jabr_parse_op(trans, "trans")
  A <- .jabr_as_matrix(A, type, "A")
  x <- .jabr_as_vector(x, type, "x")
  sa <- .jabr_op_shape(dim(A), op)
  if (length(x) != sa[2L]) {
    stop(sprintf(
      "gemv dimension mismatch: op(A) is %d x %d, x has length %d",
      sa[1L], sa[2L], length(x)
    ), call. = FALSE)
  }
  if (is.null(y)) {
    yw <- .jabr_zero_matrix(type, sa[1L], 1L)
    yw <- as.vector(yw)
  } else {
    y <- .jabr_as_vector(y, type, "y")
    if (length(y) != sa[1L]) stop(sprintf("gemv: y has length %d, expected %d", length(y), sa[1L]), call. = FALSE)
    yw <- .jabr_working_vector(y, type, "y")
  }
  .jabr_call(
    "c_jabr_gemv", .jabr_type_code(type), A, op, x, yw,
    .jabr_as_scalar(alpha, type, "alpha"),
    .jabr_as_scalar(beta, type, "beta")
  )
  yw
}

jabr_gbmv <- function(ab, m, kl, ku, x, alpha = 1, beta = 0, y = NULL,
                      trans = "N", workspace = NULL) {
  type <- .jabr_type_of(ab, x, alpha, beta, y)
  .jabr_check_unused_workspace(type, workspace)
  op <- .jabr_parse_op(trans, "trans")
  ab <- .jabr_as_matrix(ab, type, "ab")
  m <- .jabr_order(m, "m")
  kl <- .jabr_order(kl, "kl")
  ku <- .jabr_order(ku, "ku")
  n <- ncol(ab)
  if (nrow(ab) != kl + ku + 1L) stop("gbmv: ab must have kl+ku+1 rows", call. = FALSE)
  x <- .jabr_as_vector(x, type, "x")
  len <- if (op %in% c(0L, 2L)) m else n
  xlen <- if (op %in% c(0L, 2L)) n else m
  if (length(x) != xlen) stop(sprintf("gbmv: x has length %d, expected %d", length(x), xlen), call. = FALSE)
  if (is.null(y)) {
    yw <- numeric(len)
    if (type == "complex") yw <- complex(len)
  } else {
    y <- .jabr_as_vector(y, type, "y")
    if (length(y) != len) stop(sprintf("gbmv: y has length %d, expected %d", length(y), len), call. = FALSE)
    yw <- .jabr_working_vector(y, type, "y")
  }
  .jabr_call(
    "c_jabr_gbmv", .jabr_type_code(type), ab, m, kl, ku, op, x, yw,
    .jabr_as_scalar(alpha, type, "alpha"),
    .jabr_as_scalar(beta, type, "beta")
  )
  yw
}

jabr_symv <- function(A, x, alpha = 1, beta = 0, y = NULL, uplo = "U",
                      hermitian = NULL, conj_a = FALSE, workspace = NULL) {
  type <- .jabr_type_of(A, x, alpha, beta, y)
  .jabr_check_unused_workspace(type, workspace)
  upper <- .jabr_parse_uplo(uplo)
  A <- .jabr_as_matrix(A, type, "A")
  if (nrow(A) != ncol(A)) stop("symv: A must be square", call. = FALSE)
  if (is.null(hermitian)) hermitian <- .jabr_herm_default(A)
  x <- .jabr_as_vector(x, type, "x")
  if (length(x) != nrow(A)) stop("symv: x has the wrong length", call. = FALSE)
  if (is.null(y)) {
    yw <- if (type == "complex") complex(nrow(A)) else numeric(nrow(A))
  } else {
    y <- .jabr_as_vector(y, type, "y")
    if (length(y) != nrow(A)) stop("symv: y has the wrong length", call. = FALSE)
    yw <- .jabr_working_vector(y, type, "y")
  }
  .jabr_call(
    "c_jabr_symv", .jabr_type_code(type), A, upper,
    as.integer(.jabr_check_flag(hermitian, "hermitian")), as.integer(.jabr_check_flag(conj_a, "conj_a")),
    x, yw, .jabr_as_scalar(alpha, type, "alpha"),
    .jabr_as_scalar(beta, type, "beta")
  )
  yw
}

jabr_hemv <- function(A, x, alpha = 1, beta = 0, y = NULL, uplo = "U",
                      conj_a = FALSE, workspace = NULL) {
  jabr_symv(A, x,
    alpha = alpha, beta = beta, y = y, uplo = uplo,
    hermitian = TRUE, conj_a = conj_a, workspace = workspace
  )
}

jabr_sbmv <- function(ab, k, x, alpha = 1, beta = 0, y = NULL, uplo = "U",
                      hermitian = NULL, conj_a = FALSE, workspace = NULL) {
  type <- .jabr_type_of(ab, x, alpha, beta, y)
  .jabr_check_unused_workspace(type, workspace)
  upper <- .jabr_parse_uplo(uplo)
  ab <- .jabr_as_matrix(ab, type, "ab")
  k <- .jabr_order(k, "k")
  n <- ncol(ab)
  if (nrow(ab) != k + 1L) stop("sbmv: ab must have k+1 rows", call. = FALSE)
  if (is.null(hermitian)) hermitian <- .jabr_herm_default(ab)
  x <- .jabr_as_vector(x, type, "x")
  if (length(x) != n) stop("sbmv: x has the wrong length", call. = FALSE)
  if (is.null(y)) {
    yw <- if (type == "complex") complex(n) else numeric(n)
  } else {
    y <- .jabr_as_vector(y, type, "y")
    if (length(y) != n) stop("sbmv: y has the wrong length", call. = FALSE)
    yw <- .jabr_working_vector(y, type, "y")
  }
  .jabr_call(
    "c_jabr_sbmv", .jabr_type_code(type), ab, k, upper,
    as.integer(.jabr_check_flag(hermitian, "hermitian")), as.integer(.jabr_check_flag(conj_a, "conj_a")),
    x, yw, .jabr_as_scalar(alpha, type, "alpha"),
    .jabr_as_scalar(beta, type, "beta")
  )
  yw
}

jabr_spmv <- function(ap, n, x, alpha = 1, beta = 0, y = NULL, uplo = "U",
                      hermitian = NULL, conj_a = FALSE, workspace = NULL) {
  type <- .jabr_type_of(ap, x, alpha, beta, y)
  .jabr_check_unused_workspace(type, workspace)
  upper <- .jabr_parse_uplo(uplo)
  n <- .jabr_order(n)
  ap <- .jabr_as_vector(ap, type, "ap")
  if (length(ap) < .jabr_packed_len(n)) stop("spmv: packed vector is too short", call. = FALSE)
  if (is.null(hermitian)) hermitian <- .jabr_herm_default(ap)
  x <- .jabr_as_vector(x, type, "x")
  if (length(x) != n) stop("spmv: x has the wrong length", call. = FALSE)
  if (is.null(y)) {
    yw <- if (type == "complex") complex(n) else numeric(n)
  } else {
    y <- .jabr_as_vector(y, type, "y")
    if (length(y) != n) stop("spmv: y has the wrong length", call. = FALSE)
    yw <- .jabr_working_vector(y, type, "y")
  }
  .jabr_call(
    "c_jabr_spmv", .jabr_type_code(type), ap, n, upper,
    as.integer(.jabr_check_flag(hermitian, "hermitian")), as.integer(.jabr_check_flag(conj_a, "conj_a")),
    x, yw, .jabr_as_scalar(alpha, type, "alpha"),
    .jabr_as_scalar(beta, type, "beta")
  )
  yw
}

jabr_trmv <- function(A, x, uplo = "U", trans = "N", diag = "N",
                      workspace = NULL) {
  type <- .jabr_type_of(A, x)
  .jabr_check_unused_workspace(type, workspace)
  A <- .jabr_as_matrix(A, type, "A")
  if (nrow(A) != ncol(A)) stop("trmv: A must be square", call. = FALSE)
  x <- .jabr_as_vector(x, type, "x")
  if (length(x) != nrow(A)) stop("trmv: x has the wrong length", call. = FALSE)
  out <- .jabr_working_vector(x, type, "x")
  .jabr_call(
    "c_jabr_trmv", .jabr_type_code(type), A,
    .jabr_parse_uplo(uplo), .jabr_parse_op(trans, "trans"),
    .jabr_parse_diag(diag), out
  )
  out
}

jabr_trsv <- function(A, x, uplo = "U", trans = "N", diag = "N",
                      workspace = NULL) {
  type <- .jabr_type_of(A, x)
  .jabr_check_unused_workspace(type, workspace)
  A <- .jabr_as_matrix(A, type, "A")
  if (nrow(A) != ncol(A)) stop("trsv: A must be square", call. = FALSE)
  x <- .jabr_as_vector(x, type, "x")
  if (length(x) != nrow(A)) stop("trsv: x has the wrong length", call. = FALSE)
  out <- .jabr_working_vector(x, type, "x")
  .jabr_call(
    "c_jabr_trsv", .jabr_type_code(type), A,
    .jabr_parse_uplo(uplo), .jabr_parse_op(trans, "trans"),
    .jabr_parse_diag(diag), out
  )
  out
}

jabr_tbmv <- function(ab, k, x, uplo = "U", trans = "N", diag = "N",
                      workspace = NULL) {
  type <- .jabr_type_of(ab, x)
  .jabr_check_unused_workspace(type, workspace)
  ab <- .jabr_as_matrix(ab, type, "ab")
  k <- .jabr_order(k, "k")
  if (nrow(ab) != k + 1L) stop("tbmv: ab must have k+1 rows", call. = FALSE)
  n <- ncol(ab)
  x <- .jabr_as_vector(x, type, "x")
  if (length(x) != n) stop("tbmv: x has the wrong length", call. = FALSE)
  out <- .jabr_working_vector(x, type, "x")
  .jabr_call(
    "c_jabr_tbmv", .jabr_type_code(type), ab, k,
    .jabr_parse_uplo(uplo), .jabr_parse_op(trans, "trans"),
    .jabr_parse_diag(diag), out
  )
  out
}

jabr_tbsv <- function(ab, k, x, uplo = "U", trans = "N", diag = "N",
                      workspace = NULL) {
  type <- .jabr_type_of(ab, x)
  .jabr_check_unused_workspace(type, workspace)
  ab <- .jabr_as_matrix(ab, type, "ab")
  k <- .jabr_order(k, "k")
  if (nrow(ab) != k + 1L) stop("tbsv: ab must have k+1 rows", call. = FALSE)
  n <- ncol(ab)
  x <- .jabr_as_vector(x, type, "x")
  if (length(x) != n) stop("tbsv: x has the wrong length", call. = FALSE)
  out <- .jabr_working_vector(x, type, "x")
  .jabr_call(
    "c_jabr_tbsv", .jabr_type_code(type), ab, k,
    .jabr_parse_uplo(uplo), .jabr_parse_op(trans, "trans"),
    .jabr_parse_diag(diag), out
  )
  out
}

jabr_tpmv <- function(ap, n, x, uplo = "U", trans = "N", diag = "N",
                      workspace = NULL) {
  type <- .jabr_type_of(ap, x)
  .jabr_check_unused_workspace(type, workspace)
  n <- .jabr_order(n)
  ap <- .jabr_as_vector(ap, type, "ap")
  if (length(ap) < .jabr_packed_len(n)) stop("tpmv: packed vector is too short", call. = FALSE)
  x <- .jabr_as_vector(x, type, "x")
  if (length(x) != n) stop("tpmv: x has the wrong length", call. = FALSE)
  out <- .jabr_working_vector(x, type, "x")
  .jabr_call(
    "c_jabr_tpmv", .jabr_type_code(type), ap, n,
    .jabr_parse_uplo(uplo), .jabr_parse_op(trans, "trans"),
    .jabr_parse_diag(diag), out
  )
  out
}

jabr_tpsv <- function(ap, n, x, uplo = "U", trans = "N", diag = "N",
                      workspace = NULL) {
  type <- .jabr_type_of(ap, x)
  .jabr_check_unused_workspace(type, workspace)
  n <- .jabr_order(n)
  ap <- .jabr_as_vector(ap, type, "ap")
  if (length(ap) < .jabr_packed_len(n)) stop("tpsv: packed vector is too short", call. = FALSE)
  x <- .jabr_as_vector(x, type, "x")
  if (length(x) != n) stop("tpsv: x has the wrong length", call. = FALSE)
  out <- .jabr_working_vector(x, type, "x")
  .jabr_call(
    "c_jabr_tpsv", .jabr_type_code(type), ap, n,
    .jabr_parse_uplo(uplo), .jabr_parse_op(trans, "trans"),
    .jabr_parse_diag(diag), out
  )
  out
}

jabr_ger <- function(A, x, y, alpha = 1, conj_y = FALSE, workspace = NULL) {
  type <- .jabr_type_of(A, x, y, alpha)
  .jabr_check_unused_workspace(type, workspace)
  A <- .jabr_as_matrix(A, type, "A")
  x <- .jabr_as_vector(x, type, "x")
  y <- .jabr_as_vector(y, type, "y")
  if (length(x) != nrow(A) || length(y) != ncol(A)) {
    stop("ger: x and y lengths do not match A", call. = FALSE)
  }
  out <- .jabr_working_matrix(A, type, "A")
  .jabr_call(
    "c_jabr_ger", .jabr_type_code(type), out, x, y,
    .jabr_as_scalar(alpha, type, "alpha"), as.integer(.jabr_check_flag(conj_y, "conj_y"))
  )
  .jabr_new_matrix(out)
}

jabr_geru <- function(A, x, y, alpha = 1, workspace = NULL) {
  jabr_ger(A, x, y, alpha = alpha, conj_y = FALSE, workspace = workspace)
}

jabr_gerc <- function(A, x, y, alpha = 1, workspace = NULL) {
  jabr_ger(A, x, y, alpha = alpha, conj_y = TRUE, workspace = workspace)
}

jabr_syr <- function(A, x, alpha = 1, uplo = "U", hermitian = FALSE,
                     workspace = NULL) {
  type <- .jabr_type_of(A, x, alpha)
  .jabr_check_unused_workspace(type, workspace)
  if (.jabr_check_flag(hermitian, "hermitian") && Im(as.complex(alpha)) != 0) {
    stop("Hermitian rank-1 updates require a real alpha", call. = FALSE)
  }
  A <- .jabr_as_matrix(A, type, "A")
  if (nrow(A) != ncol(A)) stop("syr: A must be square", call. = FALSE)
  x <- .jabr_as_vector(x, type, "x")
  if (length(x) != nrow(A)) stop("syr: x has the wrong length", call. = FALSE)
  out <- .jabr_working_matrix(A, type, "A")
  .jabr_call(
    "c_jabr_syr", .jabr_type_code(type), out,
    .jabr_parse_uplo(uplo), as.integer(.jabr_check_flag(hermitian, "hermitian")),
    x, .jabr_as_scalar(alpha, type, "alpha")
  )
  .jabr_new_matrix(out)
}

jabr_her <- function(A, x, alpha = 1, uplo = "U", workspace = NULL) {
  jabr_syr(A, x,
    alpha = alpha, uplo = uplo, hermitian = TRUE,
    workspace = workspace
  )
}

jabr_spr <- function(ap, n, x, alpha = 1, uplo = "U", hermitian = FALSE,
                     workspace = NULL) {
  type <- .jabr_type_of(ap, x, alpha)
  .jabr_check_unused_workspace(type, workspace)
  if (.jabr_check_flag(hermitian, "hermitian") && Im(as.complex(alpha)) != 0) {
    stop("Hermitian rank-1 updates require a real alpha", call. = FALSE)
  }
  n <- .jabr_order(n)
  ap <- .jabr_as_vector(ap, type, "ap")
  if (length(ap) < .jabr_packed_len(n)) stop("spr: packed vector is too short", call. = FALSE)
  x <- .jabr_as_vector(x, type, "x")
  if (length(x) != n) stop("spr: x has the wrong length", call. = FALSE)
  out <- .jabr_working_vector(ap, type, "ap")
  .jabr_call(
    "c_jabr_spr", .jabr_type_code(type), out, n,
    .jabr_parse_uplo(uplo), as.integer(.jabr_check_flag(hermitian, "hermitian")),
    x, .jabr_as_scalar(alpha, type, "alpha")
  )
  out
}

jabr_herp <- function(ap, n, x, alpha = 1, uplo = "U", workspace = NULL) {
  jabr_spr(ap, n, x,
    alpha = alpha, uplo = uplo, hermitian = TRUE,
    workspace = workspace
  )
}

jabr_syr2 <- function(A, x, y, alpha = 1, uplo = "U", hermitian = FALSE,
                      workspace = NULL) {
  type <- .jabr_type_of(A, x, y, alpha)
  .jabr_check_unused_workspace(type, workspace)
  A <- .jabr_as_matrix(A, type, "A")
  if (nrow(A) != ncol(A)) stop("syr2: A must be square", call. = FALSE)
  x <- .jabr_as_vector(x, type, "x")
  y <- .jabr_as_vector(y, type, "y")
  if (length(x) != nrow(A) || length(y) != nrow(A)) stop("syr2: x/y have the wrong length", call. = FALSE)
  out <- .jabr_working_matrix(A, type, "A")
  .jabr_call(
    "c_jabr_syr2", .jabr_type_code(type), out,
    .jabr_parse_uplo(uplo), as.integer(.jabr_check_flag(hermitian, "hermitian")),
    x, y, .jabr_as_scalar(alpha, type, "alpha")
  )
  .jabr_new_matrix(out)
}

jabr_her2 <- function(A, x, y, alpha = 1, uplo = "U", workspace = NULL) {
  jabr_syr2(A, x, y,
    alpha = alpha, uplo = uplo, hermitian = TRUE,
    workspace = workspace
  )
}

jabr_spr2 <- function(ap, n, x, y, alpha = 1, uplo = "U",
                      hermitian = FALSE, workspace = NULL) {
  type <- .jabr_type_of(ap, x, y, alpha)
  .jabr_check_unused_workspace(type, workspace)
  n <- .jabr_order(n)
  ap <- .jabr_as_vector(ap, type, "ap")
  if (length(ap) < .jabr_packed_len(n)) stop("spr2: packed vector is too short", call. = FALSE)
  x <- .jabr_as_vector(x, type, "x")
  y <- .jabr_as_vector(y, type, "y")
  if (length(x) != n || length(y) != n) stop("spr2: x/y have the wrong length", call. = FALSE)
  out <- .jabr_working_vector(ap, type, "ap")
  .jabr_call(
    "c_jabr_spr2", .jabr_type_code(type), out, n,
    .jabr_parse_uplo(uplo), as.integer(.jabr_check_flag(hermitian, "hermitian")),
    x, y, .jabr_as_scalar(alpha, type, "alpha")
  )
  out
}

jabr_her2p <- function(ap, n, x, y, alpha = 1, uplo = "U", workspace = NULL) {
  jabr_spr2(ap, n, x, y,
    alpha = alpha, uplo = uplo, hermitian = TRUE,
    workspace = workspace
  )
}

jabr_spmm <- function(ap, n, B, alpha = 1, beta = 0, uplo = "U",
                      hermitian = FALSE, conj_a = FALSE, side = "L",
                      C = NULL, workspace = NULL) {
  type <- .jabr_type_of(ap, B, alpha, beta, C)
  .jabr_check_unused_workspace(type, workspace)
  n <- .jabr_order(n)
  ap <- .jabr_as_vector(ap, type, "ap")
  if (length(ap) < .jabr_packed_len(n)) stop("spmm: packed vector is too short", call. = FALSE)
  B <- .jabr_as_matrix(B, type, "B")
  side_left <- .jabr_parse_side(side, "L")
  if (isTRUE(as.logical(side_left))) {
    if (nrow(B) != n) stop("spmm: B has the wrong number of rows", call. = FALSE)
    nr <- n
    nc <- ncol(B)
  } else {
    if (ncol(B) != n) stop("spmm: B has the wrong number of columns", call. = FALSE)
    nr <- nrow(B)
    nc <- n
  }
  out <- .jabr_output_matrix(C, type, nr, nc, what = "C")
  .jabr_call(
    "c_jabr_spmm", .jabr_type_code(type), ap, n,
    .jabr_parse_uplo(uplo), as.integer(.jabr_check_flag(hermitian, "hermitian")),
    as.integer(.jabr_check_flag(conj_a, "conj_a")), B, out,
    .jabr_as_scalar(alpha, type, "alpha"),
    .jabr_as_scalar(beta, type, "beta"), side_left
  )
  .jabr_new_matrix(out)
}

.jabr_packed_tri_matrix <- function(fn, ap, n, X, alpha, uplo, trans_a,
                                    diag, side) {
  type <- .jabr_type_of(ap, X, alpha)
  n <- .jabr_order(n)
  ap <- .jabr_as_vector(ap, type, "ap")
  if (length(ap) < .jabr_packed_len(n)) stop(sprintf("%s: packed vector is too short", fn), call. = FALSE)
  X <- .jabr_as_matrix(X, type, "X")
  side_left <- .jabr_parse_side(side, "L")
  if (isTRUE(as.logical(side_left))) {
    if (nrow(X) != n) stop(sprintf("%s: X has the wrong number of rows", fn), call. = FALSE)
  } else {
    if (ncol(X) != n) stop(sprintf("%s: X has the wrong number of columns", fn), call. = FALSE)
  }
  out <- .jabr_working_matrix(X, type, "X")
  .jabr_call(
    if (fn == "tpmm") "c_jabr_tpmm" else "c_jabr_tpsm",
    .jabr_type_code(type), ap, n, .jabr_parse_uplo(uplo),
    .jabr_parse_op(trans_a, "trans_a"), .jabr_parse_diag(diag),
    out, .jabr_as_scalar(alpha, type, "alpha"), side_left
  )
  .jabr_new_matrix(out)
}

jabr_tpmm <- function(ap, n, X, alpha = 1, uplo = "U", trans_a = "N",
                      diag = "N", side = "L", workspace = NULL) {
  .jabr_check_unused_workspace(.jabr_type_of(ap, X, alpha), workspace)
  .jabr_packed_tri_matrix("tpmm", ap, n, X, alpha, uplo, trans_a, diag, side)
}

jabr_tpsm <- function(ap, n, X, alpha = 1, uplo = "U", trans_a = "N",
                      diag = "N", side = "L", workspace = NULL) {
  .jabr_check_unused_workspace(.jabr_type_of(ap, X, alpha), workspace)
  .jabr_packed_tri_matrix("tpsm", ap, n, X, alpha, uplo, trans_a, diag, side)
}
