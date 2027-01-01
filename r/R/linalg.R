# Copyright (c) 2026 Mohamed Tarek. MIT License (see LICENSE).
# Julia LinearAlgebra-style entry points.

# ---------------------------------------------------------------------------
# Products and norms
# ---------------------------------------------------------------------------

jabr_mul <- function(A, B, alpha = 1) {
  type <- .jabr_type_of(A, B, alpha)
  a_mat <- is.matrix(A) && !is.data.frame(A)
  b_mat <- is.matrix(B) && !is.data.frame(B)
  if (a_mat && b_mat) {
    return(jabr_gemm(A, B, alpha = alpha))
  }
  if (!a_mat && !b_mat) {
    x <- .jabr_as_vector(A, type, "A")
    y <- .jabr_as_vector(B, type, "B")
    if (length(x) != length(y)) {
      stop(sprintf(
        "mul dimension mismatch: lengths %d and %d",
        length(x), length(y)
      ), call. = FALSE)
    }
    value <- jabr_dot(x, y) * .jabr_as_scalar(alpha, type, "alpha")
    return(matrix(value, 1L, 1L))
  }
  if (!a_mat) {
    x <- .jabr_as_vector(A, type, "A")
    B <- .jabr_as_matrix(B, type, "B")
    if (length(x) != nrow(B)) {
      stop(sprintf(
        "mul dimension mismatch: (%d,) x (%d x %d)",
        length(x), nrow(B), ncol(B)
      ), call. = FALSE)
    }
    y <- if (nrow(B) == 0L || ncol(B) == 0L) {
      if (type == "complex") complex(length.out = ncol(B)) else numeric(ncol(B))
    } else {
      jabr_gemv(B, x, alpha = alpha, trans = "T")
    }
    out <- matrix(y, nrow = 1L, ncol = ncol(B))
    dimnames(out) <- list(NULL, colnames(B))
    return(out)
  }
  A <- .jabr_as_matrix(A, type, "A")
  y <- .jabr_as_vector(B, type, "B")
  if (length(y) != ncol(A)) {
    stop(sprintf(
      "mul dimension mismatch: (%d x %d) x (%d,)",
      nrow(A), ncol(A), length(y)
    ), call. = FALSE)
  }
  if (nrow(A) == 0L || ncol(A) == 0L) {
    out <- if (type == "complex") {
      matrix(complex(length.out = nrow(A)), nrow(A), 1L)
    } else {
      matrix(numeric(nrow(A)), nrow(A), 1L)
    }
  } else {
    out <- matrix(jabr_gemv(A, y, alpha = alpha, trans = "N"),
      nrow = nrow(A), ncol = 1L
    )
  }
  dimnames(out) <- list(rownames(A), NULL)
  out
}

jabr_transpose <- function(A) .jabr_transpose_matrix(A)

jabr_adjoint <- function(A) .jabr_adjoint_matrix(A)

jabr_outer <- function(a, b) {
  type <- .jabr_type_of(a, b)
  a <- .jabr_as_vector(a, type, "a")
  b <- .jabr_as_vector(b, type, "b")
  m <- length(a)
  n <- length(b)
  out <- .jabr_zero_matrix(type, m, n)
  if (m > 0L && n > 0L) {
    .jabr_call(
      "c_jabr_ger", .jabr_type_code(type), out, a, b,
      .jabr_as_scalar(1, type, "1"), 0L
    )
  }
  out
}

jabr_norm <- function(x, type = NULL, ord = NULL, axis = NULL,
                      keepdims = FALSE) {
  if (!is.null(ord) || !is.null(axis) || .jabr_check_flag(keepdims, "keepdims")) {
    return(.np_norm(x, ord = ord, axis = axis, keepdims = keepdims))
  }
  if (is.null(type)) type <- "F"
  if (!is.character(type) || length(type) != 1L ||
    !(toupper(type) %in% c("F", "O", "I", "M", "2"))) {
    return(.np_norm(x, ord = type))
  }
  type <- match.arg(toupper(type), c("F", "O", "I", "M", "2"))
  arr <- .jabr_as_matrix(x, NULL, "x", allow_vector = TRUE)
  if (is.matrix(x) && !is.null(dim(x)) && length(dim(x)) == 2L) {
    if (type == "F") {
      return(jabr_nrm2(arr))
    }
    if (type == "2") {
      return(if (length(arr)) jabr_svdvals(arr)[1L] else 0)
    }
    a <- abs(arr)
    if (type == "O") {
      return(if (length(a)) max(colSums(a)) else 0)
    }
    if (type == "I") {
      return(if (length(a)) max(rowSums(a)) else 0)
    }
    return(if (length(a)) max(a) else 0)
  }
  v <- .jabr_as_vector(x, NULL, "x")
  if (type %in% c("2", "F")) {
    return(jabr_nrm2(v))
  }
  a <- abs(v)
  if (type == "O") {
    return(if (length(a)) sum(a) else 0)
  }
  if (type == "I" || type == "M") {
    return(if (length(a)) max(a) else 0)
  }
  stop("unsupported norm type", call. = FALSE)
}

# ---------------------------------------------------------------------------
# Solves, inverses and determinants
# ---------------------------------------------------------------------------

# Julia LinearAlgebra-style division: jabr_ldiv(A, B) solves A X = B and
# jabr_rdiv(B, A) solves X A = B.  Factors are accepted wherever a matrix is.
jabr_ldiv <- function(A, B, assume_a = "gen", lower = FALSE, check = TRUE,
                      threads = NULL, workspace = NULL) {
  if (inherits(A, "jabr_sparse_factor")) {
    return(.jabr_sparse_solve_parts(A$.ptr, A$type, A$rows, A$cols, B))
  }
  if (inherits(A, "jabr_factor")) {
    return(.jabr_factor_solve(A, B, threads = threads, workspace = workspace))
  }
  type <- .jabr_type_of(A, B)
  A <- .jabr_as_matrix(A, type, "A")
  if (nrow(A) != ncol(A)) {
    stop(sprintf(
      "ldiv requires a square matrix, got %d x %d",
      nrow(A), ncol(A)
    ), call. = FALSE)
  }
  assume_a <- tolower(trimws(as.character(assume_a)))
  if (length(assume_a) != 1L) {
    stop("assume_a must be a single string", call. = FALSE)
  }
  F <- if (assume_a %in% c("gen", "general", "lu")) {
    jabr_lu(A, check = check, threads = threads, workspace = workspace)
  } else if (assume_a %in% c(
    "pos", "spd", "positive", "positive definite",
    "cholesky"
  )) {
    jabr_cholesky(A,
      uplo = if (.jabr_check_flag(lower, "lower")) "L" else "U",
      check = check, threads = threads, workspace = workspace
    )
  } else if (assume_a %in% c(
    "sym", "symmetric", "her", "herm", "hermitian",
    "ldlt"
  )) {
    # "sym" is (complex) symmetric and "her" Hermitian, as in SciPy (and the
    # Python/TypeScript bindings); "ldlt" keeps the default (Hermitian for
    # complex input).
    jabr_ldlt(A,
      uplo = if (.jabr_check_flag(lower, "lower")) "L" else "U",
      hermitian = if (assume_a %in% c("sym", "symmetric")) {
        FALSE
      } else {
        is.complex(A)
      },
      check = check, threads = threads, workspace = workspace
    )
  } else {
    stop("assume_a must be 'gen', 'pos'/'spd', or 'sym'/'her'",
      call. = FALSE
    )
  }
  .jabr_factor_solve(F, B, threads = threads, workspace = workspace)
}

jabr_rdiv <- function(B, A, check = TRUE, threads = NULL,
                      workspace = NULL) {
  if (is.null(dim(B)) || length(dim(B)) != 2L) {
    stop("rdiv requires a matrix right-hand side B", call. = FALSE)
  }
  type <- .jabr_type_of(A, B)
  A <- .jabr_as_matrix(A, type, "A")
  B <- .jabr_as_matrix(B, type, "B")
  if (nrow(A) != ncol(A)) {
    stop(sprintf(
      "rdiv requires a square matrix, got %d x %d",
      nrow(A), ncol(A)
    ), call. = FALSE)
  }
  if (ncol(B) != nrow(A)) {
    stop("rdiv: B must have as many columns as A has rows", call. = FALSE)
  }
  Xt <- jabr_ldiv(.jabr_transpose_matrix(A), .jabr_transpose_matrix(B),
    check = check, threads = threads, workspace = workspace
  )
  .jabr_transpose_matrix(Xt)
}

jabr_inv <- function(A, assume_a = "gen", lower = FALSE, check = TRUE,
                     threads = NULL, workspace = NULL) {
  type <- .jabr_type_of(A)
  A <- .jabr_as_matrix(A, type, "A")
  if (nrow(A) != ncol(A)) {
    stop(sprintf(
      "inv requires a square matrix, got %d x %d",
      nrow(A), ncol(A)
    ), call. = FALSE)
  }
  n <- nrow(A)
  eye <- .jabr_identity_matrix(type, n)
  jabr_ldiv(A, eye,
    assume_a = assume_a, lower = lower, check = check,
    threads = threads, workspace = workspace
  )
}

jabr_det <- function(A, check = FALSE, threads = NULL, workspace = NULL) {
  if (inherits(A, "jabr_factor")) {
    return(.jabr_factor_det(A))
  }
  type <- .jabr_type_of(A)
  A <- .jabr_as_matrix(A, type, "A")
  if (nrow(A) != ncol(A)) {
    stop(sprintf(
      "det requires a square matrix, got %d x %d",
      nrow(A), ncol(A)
    ), call. = FALSE)
  }
  F <- jabr_lu(A, check = check, threads = threads, workspace = workspace)
  .jabr_factor_det(F)
}

# z / |z|, with infinite parts treated as +-1 (and the finite parts of an
# infinite value as 0), so an infinite pivot keeps its sign instead of giving
# Inf / Inf = NaN.
.jabr_unit <- function(z) {
  re <- Re(z)
  im <- Im(z)
  inf <- is.infinite(re) | is.infinite(im)
  re[inf] <- ifelse(is.infinite(re[inf]), sign(re[inf]), 0)
  im[inf] <- ifelse(is.infinite(im[inf]), sign(im[inf]), 0)
  # Scale by the larger component first, so a finite value whose modulus
  # overflows (1.5e308+1.5e308i) still has a direction.
  big <- pmax(abs(re), abs(im))
  scale <- ifelse(!is.na(big) & big > 0 & is.finite(big), big, 1)
  re <- re / scale
  im <- im / scale
  w <- complex(real = re, imaginary = im)
  w / Mod(w)
}

# log|det| and sign from the determinant's factors (see .jabr_factor_det_parts).
.jabr_det_info <- function(parts) {
  a <- abs(parts)
  # A NaN pivot (NaN input) has an undefined sign and log-determinant.
  # A zero pivot with an infinite one is NaN too (-Inf + Inf, as in Julia).
  if (anyNA(parts) || (any(a == 0) && any(is.infinite(a)))) {
    return(list(logabsdet = NaN, sign = if (is.complex(parts)) complex(real = NaN, imaginary = NaN) else NaN))
  }
  if (any(a == 0, na.rm = TRUE)) {
    sign <- if (is.complex(parts)) 0 + 0i else 0
    return(list(logabsdet = -Inf, sign = sign))
  }
  if (is.complex(parts)) {
    sign <- prod(.jabr_unit(parts))
    # Rounding over many factors drifts |sign| from 1; renormalize.
    m <- Mod(sign)
    if (is.finite(m) && m > 0) sign <- sign / m
  } else {
    sign <- if (sum(parts < 0) %% 2L == 1L) -1L else 1L
  }
  list(logabsdet = sum(log(a)), sign = sign)
}

jabr_logabsdet <- function(A, check = FALSE, threads = NULL,
                           workspace = NULL) {
  if (inherits(A, "jabr_factor")) {
    parts <- .jabr_factor_det_parts(A)
  } else {
    type <- .jabr_type_of(A)
    A <- .jabr_as_matrix(A, type, "A")
    if (nrow(A) != ncol(A)) {
      stop("logabsdet requires a square matrix", call. = FALSE)
    }
    F <- jabr_lu(A, check = check, threads = threads, workspace = workspace)
    parts <- .jabr_factor_det_parts(F)
  }
  .jabr_det_info(parts)
}

jabr_logdet <- function(A, check = FALSE, threads = NULL, workspace = NULL) {
  if (inherits(A, "jabr_factor") && identical(A$kind, "cholesky")) {
    n <- A$n
    if (n == 0L) {
      return(0)
    }
    d <- Re(.jabr_diag_vector(A$.Lraw))
    return(2 * sum(log(d)))
  }
  res <- jabr_logabsdet(A,
    check = check, threads = threads,
    workspace = workspace
  )
  if (anyNA(res$sign)) {
    return(if (is.complex(res$sign)) complex(real = NaN, imaginary = NaN) else NaN)
  }
  if (res$sign == 0) {
    return(if (is.complex(res$sign)) complex(real = -Inf, imaginary = 0) else -Inf)
  }
  # As in Julia: the complex log for complex input, an error for a real matrix
  # whose determinant is negative.
  if (is.complex(res$sign)) {
    return(complex(real = res$logabsdet, imaginary = Arg(res$sign)))
  }
  if (res$sign < 0) {
    stop("logdet is real only for matrices with positive determinant; use jabr_logabsdet",
      call. = FALSE
    )
  }
  res$logabsdet
}

# ---------------------------------------------------------------------------
# Library, workspace and thread controls
# ---------------------------------------------------------------------------

jabr_version <- function() .jabr_call("c_jabr_version")

jabr_has_type <- function(tag) {
  if (!is.character(tag) || length(tag) != 1L) {
    stop("tag must be a string", call. = FALSE)
  }
  .jabr_call("c_jabr_has_type", tag)
}

jabr_available_types <- function() {
  tags <- c(
    "f16", "f32", "f64", "f80", "f128",
    "c16", "c32", "c64", "c80", "c128"
  )
  tags[vapply(tags, jabr_has_type, logical(1L))]
}

jabr_workspace <- function(dtype = c("double", "complex"),
                           max_threads = 16L) {
  if (is.character(dtype)) dtype <- match.arg(dtype)
  type <- .jabr_type_name(dtype)
  if (is.logical(max_threads) || length(max_threads) != 1L ||
    !is.numeric(max_threads) || is.na(max_threads) || max_threads < 1 ||
    max_threads != floor(max_threads)) {
    stop("max_threads must be a positive integer", call. = FALSE)
  }
  ws <- .jabr_call(
    "c_jabr_workspace_create", .jabr_type_code(type),
    as.integer(max_threads)
  )
  class(ws) <- "jabr_workspace"
  ws
}

jabr_workspace_max_threads <- function(workspace) {
  if (!inherits(workspace, "jabr_workspace")) {
    stop("expected a jabr_workspace", call. = FALSE)
  }
  .jabr_call("c_jabr_workspace_max_threads", workspace)
}

jabr_set_num_threads <- function(n) {
  n <- .jabr_check_threads(n)
  .jabr_state$threads <- n
  invisible(n)
}

jabr_get_num_threads <- function() .jabr_state$threads
