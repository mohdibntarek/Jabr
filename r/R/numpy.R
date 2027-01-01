# Copyright (c) 2026 Mohamed Tarek. MIT License (see LICENSE).
# NumPy-style compatibility API (jabr_numpy$...) alongside the Julia
# LinearAlgebra-style jabr_* functions.

.np_flatten <- function(x, type = NULL, what = "x") {
  x <- .jabr_as_flat(x, type, what)
  attributes(x) <- NULL
  x
}

# Empty reductions follow NumPy 2: a max over nonnegative values starts at 0,
# a min over nothing has no identity and raises.
.np_max0 <- function(x) max(c(0, x))
.np_min1 <- function(x) {
  if (length(x) == 0L) {
    stop("zero-size array to reduction operation minimum which has no identity",
      call. = FALSE
    )
  }
  min(x)
}

.np_norm_vec <- function(v, ord = NULL) {
  if (length(v) == 0L && (is.null(ord) || identical(ord, 2) ||
    identical(ord, 2L) || identical(ord, "fro") || identical(ord, "f"))) {
    return(0)
  }
  if (is.null(ord) || identical(ord, 2) || identical(ord, 2L) ||
    identical(ord, "fro") || identical(ord, "f")) {
    return(jabr_nrm2(v))
  }
  if (identical(ord, 1) || identical(ord, 1L)) {
    return(sum(abs(v)))
  }
  if (is.numeric(ord) && length(ord) == 1L) {
    if (ord == 0) {
      return(sum(v != 0))
    }
    if (is.infinite(ord)) {
      return(if (ord > 0) .np_max0(abs(v)) else .np_min1(abs(v)))
    }
    return(sum(abs(v)^ord)^(1 / ord))
  }
  if (identical(ord, "inf") || identical(ord, "Inf") ||
    identical(ord, Inf)) {
    return(.np_max0(abs(v)))
  }
  if (identical(ord, "-inf") || identical(ord, "-Inf") ||
    identical(ord, -Inf)) {
    return(.np_min1(abs(v)))
  }
  stop(sprintf("unsupported vector norm order %s", deparse(ord)),
    call. = FALSE
  )
}

.np_norm <- function(x, ord = NULL, axis = NULL, keepdims = FALSE) {
  if (is.matrix(x) && length(dim(x)) == 2L) {
    if (!is.null(axis)) {
      if (!is.numeric(axis) || length(axis) != 1L ||
        !(axis %in% c(0L, 1L, -1L, -2L))) {
        stop("axis must be 0, 1, -1 or -2", call. = FALSE)
      }
      if (axis < 0) axis <- axis + 2L
      a <- .jabr_as_matrix(x, NULL, "x")
      # A zero-length reduced axis with no outputs still validates ord and
      # raises where NumPy does (e.g. ord = -Inf over an empty axis).
      if (nrow(a) == 0L && ncol(a) == 0L) .np_norm_vec(numeric(0), ord)
      # Norms are real (double) also for complex input, as NumPy.
      if (axis == 0L) {
        out <- numeric(ncol(a))
        for (j in seq_len(ncol(a))) out[j] <- .np_norm_vec(a[, j], ord)
        if (.jabr_check_flag(keepdims, "keepdims")) {
          return(matrix(out, nrow = 1L, ncol = ncol(a)))
        }
        return(out)
      }
      out <- numeric(nrow(a))
      for (i in seq_len(nrow(a))) out[i] <- .np_norm_vec(a[i, ], ord)
      if (.jabr_check_flag(keepdims, "keepdims")) {
        return(matrix(out, nrow = nrow(a), ncol = 1L))
      }
      return(out)
    }
    # keepdims without axis keeps both reduced axes: a 1 x 1 matrix.
    if (.jabr_check_flag(keepdims, "keepdims")) {
      return(matrix(.np_norm(x, ord, NULL, FALSE), 1L, 1L))
    }
    if (is.null(ord) || identical(ord, "fro") || identical(ord, "f") ||
      identical(ord, "F")) {
      return(jabr_nrm2(x))
    }
    a <- .jabr_as_matrix(x, NULL, "x")
    if (length(a) == 0L) {
      # As numpy.linalg.norm: the min over no singular values has no
      # identity, while the max (ord = 2) and the sum (nuc) start at 0.
      if (identical(ord, "nuc") || identical(ord, 2) || identical(ord, 2L)) {
        return(0)
      }
      if (identical(ord, -2) || identical(ord, -2L)) {
        stop("norm ord = -2 of an empty matrix (no singular values)",
          call. = FALSE
        )
      }
    }
    if (identical(ord, "nuc")) {
      return(sum(jabr_svdvals(a)))
    }
    if (identical(ord, 2) || identical(ord, 2L)) {
      return(jabr_svdvals(a)[1L])
    }
    if (identical(ord, -2) || identical(ord, -2L)) {
      s <- jabr_svdvals(a)
      return(s[length(s)])
    }
    if (identical(ord, 1) || identical(ord, 1L)) {
      return(.np_max0(colSums(abs(a))))
    }
    if (identical(ord, -1) || identical(ord, -1L)) {
      return(.np_min1(colSums(abs(a))))
    }
    if (identical(ord, Inf)) {
      return(.np_max0(rowSums(abs(a))))
    }
    if (identical(ord, -Inf)) {
      return(.np_min1(rowSums(abs(a))))
    }
    stop(sprintf("unsupported matrix norm order %s", deparse(ord)),
      call. = FALSE
    )
  }
  if (!is.null(axis) && (!is.numeric(axis) || length(axis) != 1L ||
    !(axis %in% c(0L, -1L)))) {
    stop("axis must be 0 or -1 for a vector", call. = FALSE)
  }
  v <- .jabr_as_flat(x, NULL, "x")
  attributes(v) <- NULL
  value <- .np_norm_vec(v, ord)
  # keepdims retains the reduced axis also without axis; R vectors cannot
  # carry it, so the result is a 1 x 1 matrix.
  if (.jabr_check_flag(keepdims, "keepdims")) {
    return(matrix(value, 1L, 1L))
  }
  value
}

.np_store_out <- function(out, result) {
  if (is.null(out)) {
    return(result)
  }
  if (is.matrix(out) || !is.null(dim(out))) {
    if (!identical(as.integer(dim(out)), as.integer(dim(result)))) {
      stop("out has the wrong shape", call. = FALSE)
    }
  } else if (length(out) != length(result)) {
    stop("out has the wrong length", call. = FALSE)
  }
  if (length(out)) out[] <- result
  out
}

# ---- NumPy-style constructors and array helpers --------------------------

np_array <- function(a, dtype = NULL) {
  type <- if (is.null(dtype)) .jabr_type_of(a) else dtype
  if (is.data.frame(a)) a <- as.matrix(a)
  if (is.matrix(a)) {
    .jabr_as_matrix(a, type, "a")
  } else {
    .jabr_as_vector(a, type, "a")
  }
}

np_asarray <- function(a, dtype = NULL) np_array(a, dtype = dtype)

np_eye <- function(N, M = NULL, k = 0L, dtype = "double") {
  # Whole numbers only: as.integer() would truncate 2.5 silently.
  N <- .jabr_order(N, "N")
  M <- if (is.null(M)) N else .jabr_order(M, "M")
  if (!is.numeric(k) || length(k) != 1L || !is.finite(k) || k != floor(k) ||
    abs(k) > .Machine$integer.max) {
    stop("k must be a whole number", call. = FALSE)
  }
  k <- as.integer(k)
  type <- .jabr_type_name(dtype)
  out <- .jabr_zero_matrix(type, N, M)
  one <- .jabr_one(type)
  for (i in seq_len(N)) {
    j <- i + k
    if (j >= 1L && j <= M) out[i, j] <- one
  }
  out
}

np_identity <- function(n, dtype = "double") np_eye(n, dtype = dtype)

# ---- NumPy-style linalg functions ----------------------------------------

np_matmul <- function(a, b, out = NULL) {
  type <- .jabr_type_of(a, b)
  a_mat <- is.matrix(a) && length(dim(a)) == 2L
  b_mat <- is.matrix(b) && length(dim(b)) == 2L
  if (length(dim(a)) > 2L || length(dim(b)) > 2L) {
    stop("matmul supports vectors and 2-D matrices", call. = FALSE)
  }
  if (!a_mat && !b_mat) {
    x <- .np_flatten(a, type, "a")
    y <- .np_flatten(b, type, "b")
    if (length(x) != length(y)) {
      stop(sprintf(
        "matmul dimension mismatch: (%d,) x (%d,)",
        length(x), length(y)
      ), call. = FALSE)
    }
    result <- jabr_dot(x, y)
    return(.np_store_out(out, result))
  }
  if (!a_mat) {
    a <- .jabr_as_vector(a, type, "a")
    b <- .jabr_as_matrix(b, type, "b")
    if (length(a) != nrow(b)) {
      stop(sprintf(
        "matmul dimension mismatch: (%d,) x (%d x %d)",
        length(a), nrow(b), ncol(b)
      ), call. = FALSE)
    }
    result <- if (nrow(b) == 0L) {
      if (type == "complex") complex(length.out = ncol(b)) else numeric(ncol(b))
    } else {
      jabr_gemv(b, a, trans = "T")
    }
    return(.np_store_out(out, result))
  }
  if (!b_mat) {
    a <- .jabr_as_matrix(a, type, "a")
    b <- .jabr_as_vector(b, type, "b")
    if (length(b) != ncol(a)) {
      stop(sprintf(
        "matmul dimension mismatch: (%d x %d) x (%d,)",
        nrow(a), ncol(a), length(b)
      ), call. = FALSE)
    }
    result <- if (nrow(a) == 0L || ncol(a) == 0L) {
      if (type == "complex") complex(length.out = nrow(a)) else numeric(nrow(a))
    } else {
      jabr_gemv(a, b, trans = "N")
    }
    return(.np_store_out(out, result))
  }
  a <- .jabr_as_matrix(a, type, "a")
  b <- .jabr_as_matrix(b, type, "b")
  if (ncol(a) != nrow(b)) {
    stop(sprintf(
      "matmul dimension mismatch: (%d x %d) x (%d x %d)",
      nrow(a), ncol(a), nrow(b), ncol(b)
    ), call. = FALSE)
  }
  result <- jabr_gemm(a, b)
  .np_store_out(out, result)
}

np_dot <- function(a, b, out = NULL) {
  a_mat <- is.matrix(a) && length(dim(a)) == 2L
  b_mat <- is.matrix(b) && length(dim(b)) == 2L
  if (length(dim(a)) > 2L || length(dim(b)) > 2L) {
    stop("dot supports vectors and 2-D matrices", call. = FALSE)
  }
  if (a_mat && b_mat) {
    return(np_matmul(a, b, out = out))
  }
  if (!a_mat && !b_mat) {
    return(np_matmul(a, b, out = out))
  }
  if (!a_mat && b_mat) {
    return(np_matmul(a, b, out = out))
  }
  np_matmul(a, b, out = out)
}

np_vdot <- function(a, b) {
  if (length(dim(a)) > 2L || length(dim(b)) > 2L) {
    stop("vdot supports vectors and 2-D matrices", call. = FALSE)
  }
  type <- .jabr_type_of(a, b)
  x <- .np_flatten(a, type, "a")
  y <- .np_flatten(b, type, "b")
  if (length(x) != length(y)) {
    stop(sprintf("vdot dimension mismatch: %d vs %d", length(x), length(y)),
      call. = FALSE
    )
  }
  jabr_dotc(x, y)
}

np_inner <- function(a, b) {
  type <- .jabr_type_of(a, b)
  a_mat <- is.matrix(a) && length(dim(a)) == 2L
  b_mat <- is.matrix(b) && length(dim(b)) == 2L
  if (!a_mat && !b_mat) {
    x <- .np_flatten(a, type, "a")
    y <- .np_flatten(b, type, "b")
    if (length(x) != length(y)) {
      stop("inner: vectors must have the same length", call. = FALSE)
    }
    return(jabr_dot(x, y))
  }
  if (!a_mat && b_mat) {
    a <- .jabr_as_vector(a, type, "a")
    b <- .jabr_as_matrix(b, type, "b")
    if (length(a) != ncol(b)) stop("inner: dimension mismatch", call. = FALSE)
    return(jabr_gemv(b, a, trans = "N"))
  }
  if (a_mat && !b_mat) {
    a <- .jabr_as_matrix(a, type, "a")
    b <- .jabr_as_vector(b, type, "b")
    if (ncol(a) != length(b)) stop("inner: dimension mismatch", call. = FALSE)
    return(jabr_gemv(a, b, trans = "N"))
  }
  a <- .jabr_as_matrix(a, type, "a")
  b <- .jabr_as_matrix(b, type, "b")
  if (ncol(a) != ncol(b)) stop("inner: dimension mismatch", call. = FALSE)
  jabr_gemm(a, b, trans_b = "T")
}

np_outer <- function(a, b) {
  type <- .jabr_type_of(a, b)
  jabr_outer(.np_flatten(a, type, "a"), .np_flatten(b, type, "b"))
}

np_trace <- function(a, offset = 0L) {
  a <- .jabr_as_matrix(a, NULL, "a")
  offset <- as.integer(offset)
  rows <- nrow(a)
  cols <- ncol(a)
  if (offset >= 0L) {
    i <- seq_len(max(0L, min(rows, cols - offset)))
    j <- i + offset
  } else {
    j <- seq_len(max(0L, min(cols, rows + offset)))
    i <- j - offset
  }
  if (!length(i) || any(i < 1L) || any(j < 1L) ||
    any(i > rows) || any(j > cols)) {
    return(if (is.complex(a)) 0 + 0i else 0)
  }
  if (is.complex(a)) {
    total <- 0 + 0i
  } else {
    total <- 0
  }
  for (k in seq_along(i)) total <- total + a[i[k], j[k]]
  total
}

np_cross <- function(a, b) {
  type <- .jabr_type_of(a, b)
  a <- .np_flatten(a, type, "a")
  b <- .np_flatten(b, type, "b")
  if (length(a) != 3L || length(b) != 3L) {
    stop("cross supports vectors of length 3", call. = FALSE)
  }
  out <- if (type == "complex") complex(length.out = 3L) else numeric(3L)
  out[1L] <- a[2L] * b[3L] - a[3L] * b[2L]
  out[2L] <- a[3L] * b[1L] - a[1L] * b[3L]
  out[3L] <- a[1L] * b[2L] - a[2L] * b[1L]
  out
}

np_matrix_power <- function(a, n) {
  if (!is.matrix(a) || nrow(a) != ncol(a)) {
    stop("matrix_power requires a square matrix", call. = FALSE)
  }
  if (length(n) != 1L || is.na(n) || n != round(n)) {
    stop("n must be an integer", call. = FALSE)
  }
  n <- as.integer(n)
  type <- .jabr_type_of(a)
  a <- .jabr_as_matrix(a, type, "a")
  if (n == 0L) {
    return(.jabr_identity_matrix(type, nrow(a)))
  }
  if (n < 0L) {
    a <- jabr_inv(a)
    n <- -n
  }
  result <- .jabr_identity_matrix(type, nrow(a))
  base <- a
  while (n > 0L) {
    if (n %% 2L == 1L) result <- jabr_mul(result, base)
    n <- n %/% 2L
    if (n > 0L) base <- jabr_mul(base, base)
  }
  result
}

np_multi_dot <- function(arrays) {
  if (!is.list(arrays) || length(arrays) < 2L) {
    stop("multi_dot requires a list of at least two arrays", call. = FALSE)
  }
  result <- arrays[[1L]]
  for (i in seq(2L, length(arrays))) result <- np_matmul(result, arrays[[i]])
  result
}

np_solve <- function(a, b) {
  jabr_ldiv(a, b)
}

np_inv <- function(a) jabr_inv(a)

np_det <- function(a) jabr_det(a)

np_slogdet <- function(a) {
  res <- jabr_logabsdet(a)
  list(sign = res$sign, logabsdet = res$logabsdet)
}

np_cholesky <- function(a, upper = FALSE) {
  F <- jabr_cholesky(a, uplo = "U")
  if (.jabr_check_flag(upper, "upper")) F$U else F$L
}

np_qr <- function(a, mode = "reduced", pivot = FALSE) {
  mode <- match.arg(mode, c("reduced", "complete", "r", "raw"))
  F <- jabr_qr(a, pivot = .jabr_check_flag(pivot, "pivot"), full = identical(mode, "complete"))
  if (mode == "raw") {
    return(list(h = F$factors, tau = F$tau))
  }
  R <- F$R
  if (mode == "r") {
    return(if (.jabr_check_flag(pivot, "pivot")) list(R = R, p = F$p) else R)
  }
  if (.jabr_check_flag(pivot, "pivot")) {
    return(list(Q = F$Q, R = R, p = F$p))
  }
  list(Q = F$Q, R = R)
}

np_lu <- function(a) {
  F <- jabr_lu(a)
  P <- .jabr_zero_matrix(F$type, F$m, F$m)
  one <- .jabr_one(F$type)
  for (i in seq_len(F$m)) P[F$p[i], i] <- one
  list(P = P, L = F$L, U = F$U, p = F$p)
}

np_lq <- function(a) {
  F <- jabr_lq(a)
  list(L = F$L, Q = F$Q)
}

np_ldlt <- function(a, uplo = "U", pivot = TRUE, hermitian = NULL) {
  F <- jabr_ldlt(a, uplo = uplo, pivot = pivot, hermitian = hermitian)
  list(L = F$L, D = F$D, p = F$p)
}

# Like numpy.linalg.eig/eigvals (NumPy >= 2.6): complex results, also for
# real input.
np_eig <- function(a) {
  F <- jabr_eigen(a)
  list(values = F$values, vectors = F$vectors)
}

np_eigh <- function(a, UPLO = "L") {
  F <- jabr_eigen(a, uplo = UPLO, hermitian = TRUE)
  list(values = F$values, vectors = F$vectors)
}

np_eigvals <- function(a) jabr_eigvals(a)

np_eigvalsh <- function(a, UPLO = "L") {
  jabr_eigvals(a, uplo = UPLO, hermitian = TRUE)
}

np_svd <- function(a, full_matrices = TRUE, compute_uv = TRUE) {
  compute_uv <- .jabr_check_flag(compute_uv, "compute_uv")
  full_matrices <- .jabr_check_flag(full_matrices, "full_matrices")
  if (!compute_uv) {
    return(jabr_svdvals(a))
  }
  F <- jabr_svd(a, full = full_matrices)
  list(U = F$U, S = F$S, Vh = F$Vt)
}

np_cond <- function(a, p = NULL) {
  # As numpy.linalg.cond, an empty matrix raises for every p.
  if (!is.null(dim(a)) && any(dim(a) == 0L)) {
    stop("cond of an empty matrix", call. = FALSE)
  }
  spectral <- is.null(p) || (is.numeric(p) && length(p) == 1L && p %in% c(2, -2))
  if (spectral) {
    s <- jabr_svdvals(a)
    if (!length(s)) stop("cond of an empty matrix", call. = FALSE)
    r <- if (!is.null(p) && p == -2) s[length(s)] / s[1L] else s[1L] / s[length(s)]
    # 0/0 (all-zero input) is singular: Inf, as in numpy.linalg.cond.
    return(if (is.nan(r) && !anyNA(s)) Inf else r)
  }
  ainv <- tryCatch(np_inv(a), error = function(e) {
    if (grepl("singular", conditionMessage(e), fixed = TRUE)) NULL else stop(e)
  })
  if (is.null(ainv)) {
    return(Inf)
  }
  .np_norm(a, ord = p) * .np_norm(ainv, ord = p)
}

np_matrix_rank <- function(a, tol = NULL) {
  a <- .jabr_as_matrix(a, NULL, "a")
  s <- jabr_svdvals(a)
  if (!length(s)) {
    return(0L)
  }
  if (is.null(tol)) {
    tol <- s[1L] * max(dim(a)) * .Machine$double.eps
  } else if (anyNA(tol)) {
    stop("matrix_rank: tol is NaN/NA", call. = FALSE)
  }
  # NaN singular values compare as FALSE, as in NumPy.
  sum(s > tol, na.rm = TRUE)
}

np_pinv <- function(a, rcond = NULL) {
  F <- jabr_svd(a)
  s <- F$S
  if (is.null(rcond)) {
    rcond <- 1e-15
  } else if (anyNA(rcond)) {
    stop("pinv: rcond is NaN/NA", call. = FALSE)
  }
  cutoff <- rcond * if (length(s)) s[1L] else 0
  keep <- s > cutoff
  inv_s <- ifelse(!is.na(keep) & keep, 1 / s, 0)
  jabr_mul(F$V * rep(inv_s, each = nrow(F$V)), .jabr_adjoint_matrix(F$U))
}

np_inv_sqrt <- function(a) {
  F <- np_cholesky(a)
  np_inv(F)
}

# ---- Exported NumPy-style environment ------------------------------------

jabr_numpy <- list(
  array = np_array,
  asarray = np_asarray,
  eye = np_eye,
  identity = np_identity,
  matmul = np_matmul,
  dot = np_dot,
  vdot = np_vdot,
  inner = np_inner,
  outer = np_outer,
  trace = np_trace,
  cross = np_cross,
  norm = .np_norm,
  matrix_power = np_matrix_power,
  multi_dot = np_multi_dot,
  solve = np_solve,
  inv = np_inv,
  det = np_det,
  slogdet = np_slogdet,
  cholesky = np_cholesky,
  qr = np_qr,
  lu = np_lu,
  lq = np_lq,
  ldlt = np_ldlt,
  eig = np_eig,
  eigh = np_eigh,
  eigvals = np_eigvals,
  eigvalsh = np_eigvalsh,
  svd = np_svd,
  svdvals = jabr_svdvals,
  cond = np_cond,
  matrix_rank = np_matrix_rank,
  pinv = np_pinv
)

# Top-level NumPy-style entry points whose names do not conflict with the
# Julia LinearAlgebra-style constructors.
jabr_matmul <- np_matmul
jabr_solve <- np_solve
jabr_slogdet <- np_slogdet
jabr_inner <- np_inner
jabr_trace <- np_trace
jabr_cross <- np_cross
jabr_matrix_power <- np_matrix_power
jabr_multi_dot <- np_multi_dot
jabr_eye <- np_eye
jabr_identity <- np_identity
jabr_array <- np_array
jabr_asarray <- np_asarray
