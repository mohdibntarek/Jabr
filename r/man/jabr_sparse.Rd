\name{jabr_sparse}
\alias{jabr_sparse}
\alias{jabr_sparse_cholesky}
\alias{jabr_sparse_ldlt}
\alias{jabr_sparse_lu}
\alias{jabr_sparse_qr}
\alias{jabr_sparse_free}
\alias{jabr_sparse_canonicalize}
\alias{free}
\alias{free.jabr_sparse_factor}
\alias{solve.jabr_sparse_factor}
\title{Sparse direct factorizations}
\description{
Sparse Cholesky, LDLT, LU and QR factorizations of compressed sparse column
matrices, returning factor objects backed by opaque handles in the native
library.
}
\usage{
jabr_sparse_cholesky(A, check = TRUE)
jabr_sparse_ldlt(A)
jabr_sparse_lu(A)
jabr_sparse_qr(A)

jabr_sparse_free(F)
jabr_sparse_canonicalize(A)
free(x, ...)

\method{free}{jabr_sparse_factor}(x, ...)
\method{solve}{jabr_sparse_factor}(a, b, ...)
}
\arguments{
\item{A}{A sparse matrix in compressed sparse column format: either a
Matrix package \code{dgCMatrix} (\code{dgRMatrix} only for
\code{jabr_sparse_canonicalize}; convert it with
\code{as(A, "CsparseMatrix")} for the factorizations), or a list with components
\code{colptr}, \code{rowval}, \code{values}, \code{nrow} and \code{ncol}.
The \code{colptr} and \code{rowval} components may use 0-based or 1-based
indices; the base is taken from \code{colptr[1]} (0 or 1) and
\code{rowval} must use the same base. The factorizations require canonical
input (row indices strictly ascending within each column) and stop with an
error naming \code{jabr_sparse_canonicalize} otherwise; that function returns
a canonical 0-based CSC list with each column sorted and duplicate rows
summed. Values may be double or complex (logical values are rejected; convert
them with \code{as.double}). R has no \code{size_t} vectors, so the index
vectors are converted to the C ABI index type for each factorization call;
the values are passed as is.}
\item{check}{Logical scalar; if \code{TRUE} (the default), sparse Cholesky
reports non-positive pivots as an error. With \code{FALSE} the factorization
succeeds and \code{info} holds the 1-based column of the first non-positive
pivot (0 if none, then \code{issuccess} is \code{TRUE}); when it is nonzero
the factor does not represent \code{A} and its solves are meaningless.}
\item{F, x}{A sparse factor object returned by one of the constructors.}
\item{a}{A sparse factor object.}
\item{b}{Right-hand side: a vector of length \code{nrow(A)} or a matrix with
\code{nrow(A)} rows. For sparse QR with more rows than columns this computes
the least-squares solution.}
\item{...}{Unused.}
}
\value{
The constructors return objects of class \code{jabr_sparse_factor} with
components \code{kind}, \code{type}, \code{rows}, \code{cols}, \code{shape},
\code{info} and \code{issuccess}, plus \code{solve(b)} and \code{free()}
closures. For sparse Cholesky/LDLT/LU the input must be square; for sparse QR
it must have at least as many rows as columns. Cholesky and LDLT read
only the lower triangle (diagonal included) of a symmetric/Hermitian input;
strictly-upper entries are ignored, so either the full matrix or its lower
triangle may be passed (upper-triangle-only storage is rejected). LDLT is
unpivoted, so an indefinite matrix with a zero pivot fails as singular.

\code{solve(F, b)} (also available as \code{F$solve(b)} and via
\code{jabr_ldiv(F, b)}) returns the solution vector or matrix.
\code{free(F)} / \code{jabr_sparse_free(F)} / \code{F$free()} release the
native handle; a finalizer releases it automatically if the object is garbage
collected.
}
\examples{
A <- matrix(c(4, 1, 0, 1, 4, 1, 0, 1, 4), 3, 3)
csc <- list(
  colptr = c(0, 2, 5, 7),
  rowval = c(0, 1, 0, 1, 2, 1, 2),
  values = c(4, 1, 1, 4, 1, 1, 4),
  nrow = 3L, ncol = 3L
)
F <- jabr_sparse_cholesky(csc)
solve(F, c(1, 2, 3))
free(F)
}
\keyword{array}
\keyword{algebra}
