\name{jabr}
\alias{jabr-package}
\alias{jabr_mul}
\alias{jabr_transpose}
\alias{jabr_adjoint}
\alias{jabr_outer}
\alias{jabr_norm}
\alias{jabr_ldiv}
\alias{jabr_rdiv}
\alias{jabr_inv}
\alias{jabr_det}
\alias{jabr_logabsdet}
\alias{jabr_logdet}
\alias{jabr_cholesky}
\alias{jabr_cholesky_factor}
\alias{jabr_ldlt}
\alias{jabr_ldlt_factor}
\alias{jabr_bunchkaufman}
\alias{jabr_lu}
\alias{jabr_lu_factor}
\alias{jabr_qr}
\alias{jabr_qr_factor}
\alias{jabr_lq}
\alias{jabr_factorize}
\alias{jabr_issuccess}
\alias{jabr_reconstruct}
\alias{jabr_version}
\alias{jabr_has_type}
\alias{jabr_available_types}
\alias{jabr_workspace}
\alias{jabr_workspace_max_threads}
\alias{jabr_set_num_threads}
\alias{jabr_get_num_threads}
\title{Self-contained matrix algebra with the Zig Jabr kernels}
\description{
MIT-licensed R bindings to the Zig implementation of Jabr. The functional API
follows Julia's MIT-licensed \code{LinearAlgebra} conventions on plain R
double or complex matrices and vectors: \code{jabr_mul}, \code{jabr_ldiv},
\code{jabr_rdiv}, \code{jabr_cholesky}, \code{jabr_ldlt},
\code{jabr_bunchkaufman}, \code{jabr_lu}, \code{jabr_qr}, \code{jabr_lq},
\code{jabr_factorize}, \code{jabr_det}, \code{jabr_logabsdet},
\code{jabr_logdet}, \code{jabr_inv}, \code{jabr_norm}, and the
\code{jabr_*} BLAS calls. The API follows Julia LinearAlgebra syntax.
}
\details{
Matrices are plain R double or complex matrices. Pivots and permutations
returned by factor objects are 1-based, following R indexing conventions.
Factorization constructors (\code{jabr_cholesky}, \code{jabr_ldlt},
\code{jabr_lu}, \code{jabr_qr}, \code{jabr_lq}) return list-like factor
objects with \code{L}, \code{U}, \code{D}, \code{Q}, \code{R}, \code{p},
\code{info}, \code{factors} and related fields. Use \code{jabr_ldiv(F, b)} to
solve with a factor, \code{jabr_reconstruct(F)} to reconstruct the input,
\code{jabr_det(F)} for its determinant, and \code{jabr_issuccess(F)} to check
\code{info == 0}.

The Zig library \code{libjabr} is built automatically for the host
architecture during package installation using Zig 0.17+ (or a prebuilt
static archive may be supplied with the \code{JABR_LIB} environment
variable). \code{jabr_workspace(dtype, max_threads)} creates an explicit
workspace; \code{jabr_set_num_threads(n)} and \code{jabr_get_num_threads()}
control the default thread count. All operations support double and complex
(\code{f64}, \code{c64}) matrices. For NumPy-style names and matrix-returning
factorizations, see \code{\link{jabr_numpy}}.
}
\examples{
A <- matrix(c(1, 2, 3, 4, 5, 6), 2, byrow = TRUE)
B <- matrix(c(1, 0, 0, 1, 1, 1), 3, byrow = TRUE)
jabr_mul(A, B)

M <- matrix(c(4, 1, 1, 3), 2)
jabr_ldiv(M, c(1, 2))
jabr_det(M)
jabr_cholesky(M)$L
F <- jabr_lu(M)
jabr_reconstruct(F)
}
\keyword{array}
\keyword{algebra}
