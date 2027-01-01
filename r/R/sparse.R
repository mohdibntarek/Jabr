# Copyright (c) 2026 Mohamed Tarek. MIT License (see LICENSE).
# Sparse direct factorizations from 0-based CSC input.

.jabr_sparse_size <- function(x, what) {
  if (length(x) != 1L || is.logical(x) || is.complex(x) || !is.numeric(x) ||
    is.na(x) || !is.finite(x) || x < 0 || x != floor(x) ||
    x > .Machine$integer.max) {
    stop(sprintf("%s must be a non-negative integer", what), call. = FALSE)
  }
  as.integer(x)
}

.jabr_sparse_index_numeric <- function(x, what) {
  if (is.logical(x) || is.complex(x) || !is.numeric(x)) {
    stop(sprintf("%s must be an integer or numeric vector", what), call. = FALSE)
  }
  v <- as.numeric(x)
  if (length(v) > 0L &&
    (any(!is.finite(v)) || any(v < 0) || any(v != floor(v)))) {
    stop(sprintf("%s must contain non-negative integer indices", what),
      call. = FALSE
    )
  }
  v
}

.jabr_sparse_canonical <- function(values, rowval, colptr, nrow, ncol,
                                   canonical = TRUE) {
  type <- if (is.complex(values)) "complex" else "double"
  values <- if (type == "complex") as.complex(values) else as.double(values)
  rowval <- .jabr_sparse_index_numeric(rowval, "rowval")
  colptr <- .jabr_sparse_index_numeric(colptr, "colptr")
  nnz <- length(values)
  if (length(colptr) != ncol + 1L) {
    stop(sprintf(
      "colptr must have ncol + 1 = %d entries, got %d",
      ncol + 1L, length(colptr)
    ), call. = FALSE)
  }
  if (length(rowval) != nnz) {
    stop(sprintf(
      "rowval and values must have the same length (%d != %d)",
      length(rowval), nnz
    ), call. = FALSE)
  }
  if (colptr[1L] != 0) {
    stop("colptr must start at 0 (0-based indices are required)", call. = FALSE)
  }
  if (any(diff(colptr) < 0)) {
    stop("colptr must be non-decreasing", call. = FALSE)
  }
  if (colptr[ncol + 1L] != nnz) {
    stop(sprintf("colptr must end at nnz=%d", nnz), call. = FALSE)
  }
  if (nnz > 0L && (any(rowval < 0) || any(rowval >= nrow))) {
    stop("rowval contains an out-of-range row index", call. = FALSE)
  }

  need_fix <- FALSE
  if (nnz > 1L) {
    for (j in seq_len(ncol)) {
      start <- colptr[j] + 1
      end <- colptr[j + 1L]
      if (end - start + 1 >= 2) {
        seg <- rowval[start:end]
        if (any(diff(seg) <= 0)) {
          if (canonical) {
            stop(sprintf(
              paste(
                "row indices in column %d are not strictly ascending (unsorted",
                "or duplicate); convert the input with jabr_sparse_canonicalize(A)",
                "(or Matrix's A <- as(A, \"CsparseMatrix\") for a Matrix object)"
              ),
              j
            ), call. = FALSE)
          }
          need_fix <- TRUE
          break
        }
      }
    }
  }
  if (need_fix) {
    # Explicit canonicalization: sort each column, sum duplicate rows.
    rowval <- as.numeric(rowval)
    new_rv <- numeric(0)
    new_vx <- values[0]
    new_cp <- numeric(ncol + 1L)
    for (j in seq_len(ncol)) {
      start <- colptr[j] + 1
      end <- colptr[j + 1L]
      if (end >= start) {
        idx <- start:end
        sr <- rowval[idx]
        ur <- sort(unique(sr))
        uv <- vapply(ur, function(r) sum(values[idx][sr == r]), values[1L])
        new_rv <- c(new_rv, ur)
        new_vx <- c(new_vx, uv)
      }
      new_cp[j + 1L] <- length(new_rv)
    }
    rowval <- new_rv
    values <- new_vx
    colptr <- new_cp
  }
  list(
    values = values, rowval = rowval, colptr = colptr,
    nrow = nrow, ncol = ncol, type = type
  )
}

.jabr_sparse_matrix_input <- function(A, canonical = TRUE) {
  if (isS4(A)) {
    is_csparse <- inherits(A, "dgCMatrix") || inherits(A, "zgCMatrix")
    is_rsparse <- inherits(A, "dgRMatrix") || inherits(A, "zgRMatrix")
    if (is_csparse || is_rsparse) {
      dims <- attr(A, "Dim")
      if (is.null(dims)) dims <- dim(A)
      if (is.null(dims) || length(dims) != 2L) {
        stop("sparse Matrix input has no dimensions", call. = FALSE)
      }
      nr <- .jabr_sparse_size(dims[1L], "nrow")
      nc <- .jabr_sparse_size(dims[2L], "ncol")
      x <- attr(A, "x")
      p <- attr(A, "p")
      if (is.null(x)) x <- numeric(0)
      if (!is.numeric(x) && !is.logical(x) && !is.complex(x)) {
        stop("sparse Matrix values must be numeric or complex", call. = FALSE)
      }
      values <- if (is.complex(x)) as.complex(x) else as.double(x)
      if (is_csparse) {
        i <- attr(A, "i")
        if (is.null(i)) i <- integer(0)
        if (is.null(p)) {
          stop("sparse Matrix is missing its column pointers",
            call. = FALSE
          )
        }
        return(.jabr_sparse_canonical(values, i, p, nr, nc, canonical))
      }
      if (canonical) {
        stop(paste(
          "a row-compressed Matrix (dgRMatrix) needs a transposing copy; convert",
          "it explicitly with as(A, \"CsparseMatrix\") or jabr_sparse_canonicalize(A)"
        ), call. = FALSE)
      }
      j <- attr(A, "j")
      if (is.null(j)) j <- integer(0)
      if (is.null(p)) {
        stop("sparse Matrix is missing its row pointers",
          call. = FALSE
        )
      }
      nnz <- length(values)
      j0 <- .jabr_sparse_index_numeric(j, "column indices")
      p0 <- .jabr_sparse_index_numeric(p, "row pointers")
      if (length(j0) != nnz) {
        stop("sparse Matrix column indices do not match its values",
          call. = FALSE
        )
      }
      if (length(p0) != nr + 1L || p0[1L] != 0 || any(diff(p0) < 0) ||
        p0[nr + 1L] != nnz) {
        stop("sparse Matrix row pointers are invalid", call. = FALSE)
      }
      if (nnz > 0L) {
        if (any(j0 >= nc)) {
          stop("sparse Matrix column index out of range", call. = FALSE)
        }
        row_counts <- as.integer(diff(p0))
        rows0 <- rep.int(seq_len(nr), row_counts) - 1L
        ord <- order(j0, rows0)
        rv <- rows0[ord]
        vals <- values[ord]
        cols <- j0[ord]
        col_counts <- tabulate(cols + 1L, nbins = nc)
        cp <- c(0, cumsum(col_counts))
      } else {
        rv <- integer(0)
        vals <- values
        cp <- numeric(nc + 1L)
      }
      return(.jabr_sparse_canonical(vals, rv, cp, nr, nc, canonical))
    }
    stop(
      "unsupported sparse Matrix class; use dgCMatrix/dgRMatrix or a CSC list",
      call. = FALSE
    )
  }

  if (!is.list(A)) {
    stop(
      paste(
        "A must be a Matrix package dgCMatrix/dgRMatrix or a CSC list with",
        "colptr, rowval, values, nrow and ncol"
      ),
      call. = FALSE
    )
  }
  needed <- c("colptr", "rowval", "values", "nrow", "ncol")
  missing <- setdiff(needed, names(A))
  if (length(missing) > 0L) {
    stop(sprintf(
      "sparse CSC list is missing: %s", paste(missing, collapse = ", ")
    ), call. = FALSE)
  }
  values <- A$values
  if (is.logical(values)) {
    stop("sparse values are logical; convert them explicitly with as.double()",
      call. = FALSE
    )
  }
  if (!is.numeric(values) && !is.complex(values)) {
    stop("sparse values must be numeric or complex", call. = FALSE)
  }
  values <- if (is.complex(values)) as.complex(values) else as.double(values)
  nr <- .jabr_sparse_size(A$nrow, "nrow")
  nc <- .jabr_sparse_size(A$ncol, "ncol")
  cp <- .jabr_sparse_index_numeric(A$colptr, "colptr")
  rv <- .jabr_sparse_index_numeric(A$rowval, "rowval")
  if (length(cp) != nc + 1L) {
    stop(sprintf(
      "colptr must have ncol + 1 = %d entries, got %d",
      nc + 1L, length(cp)
    ), call. = FALSE)
  }
  cp_base <- if (cp[1L] == 0) {
    0
  } else if (cp[1L] == 1) {
    1
  } else {
    stop("colptr must start at 0 or 1", call. = FALSE)
  }
  # The index base is fixed by colptr[1] (0 or 1); rowval must use the same
  # base, so out-of-range indices are reported instead of silently re-based.
  rv_base <- cp_base
  .jabr_sparse_canonical(values, rv - rv_base, cp - cp_base, nr, nc, canonical)
}

.jabr_sparse_make_solver <- function(ptr, type, rows, cols) {
  force(ptr)
  force(type)
  force(rows)
  force(cols)
  function(b) .jabr_sparse_solve_parts(ptr, type, rows, cols, b)
}

.jabr_sparse_make_freer <- function(ptr) {
  force(ptr)
  function() {
    .jabr_call("c_jabr_sparse_factor_free", ptr)
    invisible(NULL)
  }
}

.jabr_sparse_factor_from_csc <- function(csc, kind, kind_code, check = FALSE) {
  type <- csc$type
  tag <- if (type == "complex") "c64" else "f64"
  if (!isTRUE(jabr_has_type(tag))) {
    stop(sprintf("libjabr was built without %s kernels", tag), call. = FALSE)
  }
  res <- .jabr_call(
    "c_jabr_sparse_factor", .jabr_type_code(type), kind_code,
    csc$colptr, csc$rowval, csc$values, csc$nrow, csc$ncol,
    as.integer(isTRUE(check))
  )
  ptr <- res[[1L]]
  info <- res[[2L]]
  rows <- csc$nrow
  cols <- csc$ncol
  F <- list(
    kind = kind, type = type, dtype = type,
    rows = rows, cols = cols, m = rows,
    n = if (identical(kind, "qr")) cols else rows,
    shape = c(rows, cols), info = info, issuccess = (info == 0L),
    .ptr = ptr, .check = isTRUE(check)
  )
  F$solve <- .jabr_sparse_make_solver(ptr, type, rows, cols)
  F$free <- .jabr_sparse_make_freer(ptr)
  class(F) <- c(paste0("jabr_sparse_", kind), "jabr_sparse_factor", "list")
  F
}

.jabr_sparse_solve_parts <- function(ptr, type, rows, cols, b) {
  rhs <- .jabr_rhs_matrix(b, type, rows)
  work <- rhs$work
  out <- .jabr_zero_matrix(type, cols, ncol(work))
  if (ncol(work) > 0L) {
    for (j in seq_len(ncol(work))) {
      bcol <- work[, j]
      xcol <- if (type == "complex") complex(cols) else numeric(cols)
      xcol <- .jabr_call("c_jabr_sparse_solve", ptr, bcol, xcol)
      if (cols > 0L) out[, j] <- xcol
    }
  }
  .jabr_extract_rhs(out, cols, rhs$is_vector)
}

#' Canonicalize sparse CSC input
#'
#' Returns a canonical 0-based CSC list (`colptr`, `rowval`, `values`, `nrow`,
#' `ncol`) built from a CSC list or a dgCMatrix/dgRMatrix (or zgC/zgR): each
#' column's row indices are sorted (values permuted along) and duplicate row
#' indices are summed. The input is not modified. The sparse factorizations
#' reject non-canonical input and name this function.
#' @param A a CSC list or a Matrix package sparse matrix.
#' @export
jabr_sparse_canonicalize <- function(A) {
  csc <- .jabr_sparse_matrix_input(A, canonical = FALSE)
  list(
    colptr = csc$colptr, rowval = csc$rowval, values = csc$values,
    nrow = csc$nrow, ncol = csc$ncol
  )
}

jabr_sparse_cholesky <- function(A, check = TRUE) {
  check <- .jabr_check_flag(check, "check")
  csc <- .jabr_sparse_matrix_input(A)
  if (csc$nrow != csc$ncol) {
    stop(sprintf(
      "sparse Cholesky input must be square, got %d x %d",
      csc$nrow, csc$ncol
    ), call. = FALSE)
  }
  .jabr_sparse_factor_from_csc(csc, "cholesky", 0L, check)
}

jabr_sparse_ldlt <- function(A) {
  csc <- .jabr_sparse_matrix_input(A)
  if (csc$nrow != csc$ncol) {
    stop(sprintf(
      "sparse LDLT input must be square, got %d x %d",
      csc$nrow, csc$ncol
    ), call. = FALSE)
  }
  .jabr_sparse_factor_from_csc(csc, "ldlt", 1L, FALSE)
}

jabr_sparse_lu <- function(A) {
  csc <- .jabr_sparse_matrix_input(A)
  if (csc$nrow != csc$ncol) {
    stop(sprintf(
      "sparse LU input must be square, got %d x %d",
      csc$nrow, csc$ncol
    ), call. = FALSE)
  }
  .jabr_sparse_factor_from_csc(csc, "lu", 2L, FALSE)
}

jabr_sparse_qr <- function(A) {
  csc <- .jabr_sparse_matrix_input(A)
  if (csc$nrow < csc$ncol) {
    stop(sprintf(
      "sparse QR requires rows >= cols, got %d x %d",
      csc$nrow, csc$ncol
    ), call. = FALSE)
  }
  .jabr_sparse_factor_from_csc(csc, "qr", 3L, FALSE)
}

solve.jabr_sparse_factor <- function(a, b, ...) {
  # The generic's `...` would swallow misspelled or unsupported arguments
  # (e.g. tol = , threads = ): refuse them instead of ignoring them.
  .jabr_no_dots("solve() with a Jabr sparse factor", ...)
  if (missing(b)) {
    stop("solve() with a Jabr sparse factor needs a right-hand side b", call. = FALSE)
  }
  .jabr_sparse_solve_parts(a$.ptr, a$type, a$rows, a$cols, b)
}

free <- function(x, ...) {
  UseMethod("free")
}

free.jabr_sparse_factor <- function(x, ...) {
  .jabr_no_dots("free()", ...)
  .jabr_call("c_jabr_sparse_factor_free", x$.ptr)
  invisible(x)
}

jabr_sparse_free <- function(F) {
  if (!inherits(F, "jabr_sparse_factor")) {
    stop("expected a Jabr sparse factor", call. = FALSE)
  }
  .jabr_call("c_jabr_sparse_factor_free", F$.ptr)
  invisible(F)
}
