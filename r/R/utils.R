# Copyright (c) 2026 Mohamed Tarek. MIT License (see LICENSE).
# Internal helpers shared by the R wrapper files.

.jabr_state <- new.env(parent = emptyenv())
.jabr_state$threads <- 1L
.jabr_state$workspaces <- new.env(parent = emptyenv())

.jabr_call <- function(name, ...) {
  .Call(name, ..., PACKAGE = "jabr")
}

.jabr_type_code <- function(type) {
  if (is.numeric(type) && length(type) == 1L) {
    if (type == 0) {
      return(0L)
    }
    if (type == 1) {
      return(1L)
    }
  }
  if (!is.character(type) || length(type) != 1L) {
    stop("dtype must be one of \"double\", \"complex\", \"f64\", \"c64\"", call. = FALSE)
  }
  switch(tolower(type),
    "double" = 0L,
    "numeric" = 0L,
    "real" = 0L,
    "f64" = 0L,
    "complex" = 1L,
    "c64" = 1L,
    stop("dtype must be one of \"double\", \"complex\", \"f64\", \"c64\"", call. = FALSE)
  )
}

.jabr_type_name <- function(type) {
  if (.jabr_type_code(type) == 0L) "double" else "complex"
}

.jabr_type_of <- function(...) {
  values <- list(...)
  for (value in values) {
    if (is.null(value)) next
    if (is.complex(value)) {
      return("complex")
    }
    if (!is.numeric(value) && !is.logical(value)) {
      if (!is.matrix(value) && !is.array(value)) {
        stop("expected numeric or complex values", call. = FALSE)
      }
    }
  }
  "double"
}

.jabr_coerce_matrix <- function(x, type, what) {
  d <- dim(x)
  dn <- dimnames(x)
  if (type == "complex") {
    if (!is.numeric(x) && !is.logical(x) && !is.complex(x)) {
      stop(sprintf("%s must be numeric or complex", what), call. = FALSE)
    }
    if (!is.complex(x)) x <- as.complex(x)
  } else {
    if (is.complex(x)) {
      stop(sprintf("%s is complex but a real matrix is required", what), call. = FALSE)
    }
    if (!is.numeric(x) && !is.logical(x)) {
      stop(sprintf("%s must be numeric or complex", what), call. = FALSE)
    }
    if (!is.double(x)) x <- as.double(x)
  }
  dim(x) <- d
  if (!is.null(dn)) dimnames(x) <- dn
  x
}

.jabr_as_matrix <- function(x, type = NULL, what = "x", allow_vector = FALSE) {
  if (is.null(x)) stop(sprintf("%s must not be NULL", what), call. = FALSE)
  if (is.data.frame(x)) x <- as.matrix(x)
  if (!is.matrix(x)) {
    if (!allow_vector) stop(sprintf("%s must be a matrix", what), call. = FALSE)
    if (is.null(type)) type <- .jabr_type_of(x)
    type <- .jabr_type_name(type)
    if (!is.numeric(x) && !is.logical(x) && !is.complex(x)) {
      stop(sprintf("%s must be numeric or complex", what), call. = FALSE)
    }
    x <- as.matrix(x)
  }
  if (is.null(type)) type <- .jabr_type_of(x)
  type <- .jabr_type_name(type)
  .jabr_coerce_matrix(x, type, what)
}

# A matrix order: one finite, whole, non-negative number that fits an R
# integer. as.integer() alone would truncate 2.5 or turn 1e300 into NA.
.jabr_order <- function(n, what = "n") {
  if (!is.numeric(n) || length(n) != 1L || !is.finite(n) || n < 0 ||
    n != floor(n) || n > .Machine$integer.max) {
    stop(sprintf("%s must be a non-negative whole number", what), call. = FALSE)
  }
  as.integer(n)
}

# Length of packed triangular storage of order n, in double precision so it
# cannot overflow R's integers.
.jabr_packed_len <- function(n) {
  n <- as.numeric(n)
  n * (n + 1) / 2
}

.jabr_as_vector <- function(x, type = NULL, what = "x") {
  if (is.null(x)) stop(sprintf("%s must not be NULL", what), call. = FALSE)
  if (is.data.frame(x)) x <- as.matrix(x)
  if (is.matrix(x) || is.array(x)) {
    if (length(dim(x)) > 1L) stop(sprintf("%s must be a vector", what), call. = FALSE)
  }
  if (is.null(type)) type <- .jabr_type_of(x)
  type <- .jabr_type_name(type)
  if (!is.numeric(x) && !is.logical(x) && !is.complex(x)) {
    stop(sprintf("%s must be numeric or complex", what), call. = FALSE)
  }
  if (type == "complex") {
    if (!is.complex(x)) x <- as.complex(x)
  } else {
    if (is.complex(x)) stop(sprintf("%s is complex but a real vector is required", what), call. = FALSE)
    if (!is.double(x)) x <- as.double(x)
  }
  attributes(x) <- NULL
  x
}

# Coerce an array-like value without forcing a vector: reductions accept
# vectors, matrices and arrays and read them in column-major order.
.jabr_as_flat <- function(x, type = NULL, what = "x") {
  if (is.null(x)) stop(sprintf("%s must not be NULL", what), call. = FALSE)
  if (is.data.frame(x)) x <- as.matrix(x)
  if (!is.numeric(x) && !is.logical(x) && !is.complex(x)) {
    stop(sprintf("%s must be numeric or complex", what), call. = FALSE)
  }
  d <- dim(x)
  dn <- dimnames(x)
  if (is.null(type)) type <- .jabr_type_of(x)
  type <- .jabr_type_name(type)
  if (type == "complex") {
    if (!is.complex(x)) x <- as.complex(x)
  } else {
    if (is.complex(x)) stop(sprintf("%s is complex but a real value is required", what), call. = FALSE)
    if (!is.double(x)) x <- as.double(x)
  }
  if (!is.null(d)) dim(x) <- d
  if (!is.null(dn)) dimnames(x) <- dn
  x
}

.jabr_working_matrix <- function(x, type, what = "x") {
  x <- .jabr_as_matrix(x, type, what)
  out <- if (.jabr_type_name(type) == "complex") {
    matrix(complex(length.out = length(x)), nrow(x), ncol(x))
  } else {
    matrix(numeric(length = length(x)), nrow(x), ncol(x))
  }
  if (length(x)) out[] <- x
  if (!is.null(dimnames(x))) dimnames(out) <- dimnames(x)
  out
}

.jabr_working_vector <- function(x, type, what = "x") {
  x <- .jabr_as_vector(x, type, what)
  out <- if (.jabr_type_name(type) == "complex") {
    complex(length.out = length(x))
  } else {
    numeric(length = length(x))
  }
  if (length(x)) out[] <- x
  out
}

.jabr_zero_matrix <- function(type, nrow, ncol) {
  if (.jabr_type_name(type) == "complex") {
    matrix(complex(length.out = nrow * ncol), nrow, ncol)
  } else {
    matrix(numeric(length = nrow * ncol), nrow, ncol)
  }
}

.jabr_output_matrix <- function(x, type, nrow, ncol, what = "out", copy = TRUE) {
  if (is.null(x)) {
    return(.jabr_zero_matrix(type, nrow, ncol))
  }
  x <- .jabr_as_matrix(x, type, what)
  if (nrow(x) != nrow || ncol(x) != ncol) {
    stop(sprintf(
      "%s must have dimensions %d x %d, got %d x %d",
      what, nrow, ncol, nrow(x), ncol(x)
    ), call. = FALSE)
  }
  if (!copy) {
    return(x)
  }
  out <- .jabr_zero_matrix(type, nrow, ncol)
  if (length(out)) out[] <- x
  out
}

.jabr_as_scalar <- function(x, type, what = "x") {
  if (length(x) != 1L) stop(sprintf("%s must be a scalar", what), call. = FALSE)
  if (.jabr_type_name(type) == "complex") {
    if (!is.complex(x) && !is.numeric(x) && !is.logical(x)) {
      stop(sprintf("%s must be numeric or complex", what), call. = FALSE)
    }
    as.complex(x)
  } else {
    if (is.complex(x)) {
      if (Im(x) != 0) stop(sprintf("%s must be real", what), call. = FALSE)
      as.double(Re(x))
    } else {
      if (!is.numeric(x) && !is.logical(x)) stop(sprintf("%s must be numeric", what), call. = FALSE)
      as.double(x)
    }
  }
}

.jabr_check_threads <- function(threads = NULL) {
  if (is.null(threads)) threads <- .jabr_state$threads
  if (is.logical(threads) || length(threads) != 1L || !is.numeric(threads) ||
    is.na(threads) || !is.finite(threads) || threads < 1 ||
    threads != floor(threads)) {
    stop("threads must be a positive integer", call. = FALSE)
  }
  as.integer(threads)
}

.jabr_parse_op <- function(x, what = "trans") {
  if (is.null(x)) {
    return(0L)
  }
  if (is.numeric(x)) {
    v <- as.integer(x)
    if (length(v) == 1L && v %in% 0:3) {
      return(v)
    }
    stop(sprintf("%s must be one of \"N\", \"T\", \"C\", \"J\"", what), call. = FALSE)
  }
  if (!is.character(x) || length(x) != 1L) {
    stop(sprintf("%s must be a character string", what), call. = FALSE)
  }
  switch(toupper(trimws(x)),
    "N" = 0L,
    "NO" = 0L,
    "NONE" = 0L,
    "IDENTITY" = 0L,
    "T" = 1L,
    "TRANSPOSE" = 1L,
    "J" = 2L,
    "CONJ" = 2L,
    "CONJUGATE" = 2L,
    "C" = 3L,
    "H" = 3L,
    "HERMITIAN" = 3L,
    "CONJTRANSPOSE" = 3L,
    "ADJOINT" = 3L,
    stop(sprintf("%s must be one of \"N\", \"T\", \"C\", \"J\"", what), call. = FALSE)
  )
}

.jabr_parse_uplo <- function(x, default = "U") {
  if (is.null(x)) x <- default
  if (is.logical(x) && length(x) == 1L) {
    return(if (x) 1L else 0L)
  }
  if (!is.character(x) || length(x) != 1L) {
    stop("uplo must be \"U\"/\"upper\" or \"L\"/\"lower\"", call. = FALSE)
  }
  switch(tolower(trimws(x)),
    "u" = 1L,
    "upper" = 1L,
    "up" = 1L,
    "l" = 0L,
    "lower" = 0L,
    "lo" = 0L,
    stop("uplo must be \"U\"/\"upper\" or \"L\"/\"lower\"", call. = FALSE)
  )
}

.jabr_parse_diag <- function(x, default = "N") {
  if (is.null(x)) x <- default
  if (is.logical(x) && length(x) == 1L) {
    return(if (x) 1L else 0L)
  }
  if (!is.character(x) || length(x) != 1L) {
    stop("diag must be \"N\"/\"nonunit\" or \"U\"/\"unit\"", call. = FALSE)
  }
  switch(tolower(trimws(x)),
    "n" = 0L,
    "nonunit" = 0L,
    "non-unit" = 0L,
    "general" = 0L,
    "u" = 1L,
    "unit" = 1L,
    "unitdiagonal" = 1L,
    "unit-diagonal" = 1L,
    stop("diag must be \"N\"/\"nonunit\" or \"U\"/\"unit\"", call. = FALSE)
  )
}

.jabr_parse_side <- function(x, default = "L") {
  if (is.null(x)) x <- default
  if (is.logical(x) && length(x) == 1L) {
    return(if (x) 1L else 0L)
  }
  if (!is.character(x) || length(x) != 1L) {
    stop("side must be \"L\"/\"left\" or \"R\"/\"right\"", call. = FALSE)
  }
  switch(tolower(trimws(x)),
    "l" = 1L,
    "left" = 1L,
    "r" = 0L,
    "right" = 0L,
    stop("side must be \"L\"/\"left\" or \"R\"/\"right\"", call. = FALSE)
  )
}

.jabr_op_shape <- function(dims, op) {
  if (op %in% c(0L, 2L)) dims else rev(dims)
}

.jabr_herm_default <- function(x) is.complex(x)

.jabr_ws <- function(type, workspace = NULL) {
  type <- .jabr_type_name(type)
  code <- .jabr_type_code(type)
  if (is.null(workspace)) {
    ws <- .jabr_state$workspaces[[type]]
    if (is.null(ws)) {
      ws <- .jabr_call("c_jabr_workspace_create", code, 16L)
      class(ws) <- "jabr_workspace"
      .jabr_state$workspaces[[type]] <- ws
    }
    return(ws)
  }
  if (!inherits(workspace, "jabr_workspace")) {
    stop("workspace must be a jabr_workspace", call. = FALSE)
  }
  if (.jabr_call("c_jabr_workspace_type", workspace) != code) {
    stop("workspace scalar type does not match the operation", call. = FALSE)
  }
  workspace
}

# S3 methods must accept the generic's `...`; extra arguments are an error.
.jabr_no_dots <- function(what, ...) {
  extra <- list(...)
  if (length(extra)) {
    nms <- names(extra)
    label <- if (is.null(nms)) "" else paste(nms[nzchar(nms)], collapse = ", ")
    stop(sprintf(
      "%s: unused argument%s%s", what, if (length(extra) > 1L) "s" else "",
      if (nzchar(label)) paste0(" (", label, ")") else ""
    ), call. = FALSE)
  }
  invisible(NULL)
}

# Level-1/2 BLAS kernels take no workspace; a given one is still validated
# (class and scalar type) so a wrong argument is an error, not ignored.
.jabr_check_unused_workspace <- function(type, workspace) {
  if (!is.null(workspace)) .jabr_ws(type, workspace)
  invisible(NULL)
}

.jabr_new_matrix <- function(x) x

.jabr_result_matrix <- function(x, wrap = TRUE) x

.jabr_transpose_matrix <- function(A) {
  type <- .jabr_type_of(A)
  A <- .jabr_as_matrix(A, type, "A")
  out <- .jabr_zero_matrix(type, ncol(A), nrow(A))
  if (length(A)) {
    for (i in seq_len(nrow(A))) {
      for (j in seq_len(ncol(A))) out[j, i] <- A[i, j]
    }
  }
  out
}

.jabr_adjoint_matrix <- function(A) {
  out <- .jabr_transpose_matrix(A)
  if (is.complex(out)) out <- Conj(out)
  out
}

.jabr_identity_matrix <- function(type, n) {
  out <- .jabr_zero_matrix(type, n, n)
  if (n > 0L) {
    one <- if (.jabr_type_name(type) == "complex") 1 + 0i else 1
    for (i in seq_len(n)) out[i, i] <- one
  }
  out
}

.jabr_diag_vector <- function(A) {
  A <- .jabr_as_matrix(A, NULL, "A")
  n <- min(nrow(A), ncol(A))
  if (n == 0L) {
    return(if (is.complex(A)) complex(length.out = 0L) else numeric(0))
  }
  out <- if (is.complex(A)) complex(length.out = n) else numeric(n)
  for (i in seq_len(n)) out[i] <- A[i, i]
  out
}

.jabr_set_diag <- function(A, value) {
  n <- min(nrow(A), ncol(A))
  if (n > 0L) {
    for (i in seq_len(n)) A[i, i] <- value
  }
  A
}

.jabr_rhs_matrix <- function(b, type, rows) {
  if (is.data.frame(b)) b <- as.matrix(b)
  if (is.matrix(b)) {
    b <- .jabr_as_matrix(b, type, "b")
    if (nrow(b) != rows) {
      stop(sprintf("right-hand side has %d rows, expected %d", nrow(b), rows), call. = FALSE)
    }
    return(list(work = .jabr_working_matrix(b, type, "b"), is_vector = FALSE))
  }
  if (is.null(b)) stop("b must not be NULL", call. = FALSE)
  if (length(dim(b)) > 1L) stop("right-hand side must be a vector or a matrix", call. = FALSE)
  b <- .jabr_as_vector(b, type, "b")
  if (length(b) != rows) {
    stop(sprintf("right-hand side has length %d, expected %d", length(b), rows), call. = FALSE)
  }
  work <- .jabr_zero_matrix(type, rows, 1L)
  if (rows) work[, 1L] <- b
  list(work = work, is_vector = TRUE)
}

.jabr_extract_rhs <- function(work, rows, is_vector, wrap = TRUE) {
  if (is_vector) {
    return(work[seq_len(rows), 1L])
  }
  out <- work[seq_len(rows), , drop = FALSE]
  .jabr_result_matrix(out, wrap)
}

.jabr_perm_sign <- function(p) {
  n <- length(p)
  if (n <= 1L) {
    return(1)
  }
  seen <- logical(n)
  cycles <- 0L
  for (i in seq_len(n)) {
    if (seen[i]) next
    cycles <- cycles + 1L
    j <- i
    while (!seen[j]) {
      seen[j] <- TRUE
      j <- p[j]
    }
  }
  if ((n - cycles) %% 2L == 0L) 1 else -1
}
