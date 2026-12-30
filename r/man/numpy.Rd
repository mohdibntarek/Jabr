\name{jabr_numpy}
\alias{jabr_numpy}
\alias{jabr_matmul}
\alias{jabr_solve}
\alias{jabr_slogdet}
\alias{jabr_inner}
\alias{jabr_trace}
\alias{jabr_cross}
\alias{jabr_matrix_power}
\alias{jabr_multi_dot}
\alias{jabr_eye}
\alias{jabr_identity}
\alias{jabr_array}
\alias{jabr_asarray}
\title{NumPy-style compatibility API}
\description{
The \code{jabr_numpy} environment exposes NumPy-style linear algebra names
over the same Zig \code{libjabr} kernels, alongside the Julia
\code{LinearAlgebra}-style \code{jabr_*} API. Top-level aliases are provided
for names that do not conflict with the Julia-style constructors:
\code{jabr_matmul}, \code{jabr_solve}, \code{jabr_slogdet},
\code{jabr_inner}, \code{jabr_trace}, \code{jabr_cross},
\code{jabr_matrix_power}, \code{jabr_multi_dot}, \code{jabr_eye},
\code{jabr_identity}, \code{jabr_array} and \code{jabr_asarray}.
}
\details{
Access NumPy-style matrix-returning factorizations through
\code{jabr_numpy$cholesky}, \code{jabr_numpy$qr}, \code{jabr_numpy$lu},
\code{jabr_numpy$lq} and \code{jabr_numpy$ldlt}; these return plain R
matrices/lists rather than the factor objects returned by
\code{jabr_cholesky}, \code{jabr_qr}, \code{jabr_lu}, \code{jabr_lq} and
\code{jabr_ldlt}.
Supported \code{jabr_numpy} entries include \code{array}, \code{asarray},
\code{eye}, \code{identity}, \code{matmul}, \code{dot}, \code{vdot},
\code{inner}, \code{outer}, \code{trace}, \code{cross}, \code{norm},
\code{matrix_power}, \code{multi_dot}, \code{solve}, \code{inv},
\code{det}, \code{slogdet}, \code{cholesky}, \code{qr}, \code{lu},
\code{lq} and \code{ldlt}. \code{norm} accepts NumPy-style \code{ord},
\code{axis} and \code{keepdims} arguments (also accepted by
\code{jabr_norm}). Spectral/nuclear norms and SVD/eigen-dependent routines
are not available because Jabr does not implement an SVD.
}
\examples{
A <- matrix(c(1, 2, 3, 4, 5, 6), 2, byrow = TRUE)
B <- matrix(c(1, 0, 0, 1, 1, 1), 3, byrow = TRUE)
jabr_numpy$matmul(A, B)
jabr_matmul(A, B)
jabr_numpy$qr(A)
jabr_numpy$cholesky(matrix(c(4, 1, 1, 3), 2))
jabr_trace(matrix(c(4, 1, 1, 3), 2))
}
\keyword{array}
\keyword{algebra}
