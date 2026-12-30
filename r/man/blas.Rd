\name{jabr-blas}
\alias{jabr_dot}
\alias{jabr_dotu}
\alias{jabr_dotc}
\alias{jabr_vdot}
\alias{jabr_nrm2}
\alias{jabr_asum}
\alias{jabr_iamax}
\alias{jabr_axpy}
\alias{jabr_axpby}
\alias{jabr_scal}
\alias{jabr_copy}
\alias{jabr_swap}
\alias{jabr_rot}
\alias{jabr_rotg}
\alias{jabr_rotm}
\alias{jabr_rotmg}
\alias{jabr_gemv}
\alias{jabr_gbmv}
\alias{jabr_symv}
\alias{jabr_hemv}
\alias{jabr_sbmv}
\alias{jabr_spmv}
\alias{jabr_trmv}
\alias{jabr_trsv}
\alias{jabr_tbmv}
\alias{jabr_tbsv}
\alias{jabr_tpmv}
\alias{jabr_tpsv}
\alias{jabr_ger}
\alias{jabr_geru}
\alias{jabr_gerc}
\alias{jabr_syr}
\alias{jabr_her}
\alias{jabr_spr}
\alias{jabr_herp}
\alias{jabr_syr2}
\alias{jabr_her2}
\alias{jabr_spr2}
\alias{jabr_her2p}
\alias{jabr_spmm}
\alias{jabr_tpmm}
\alias{jabr_tpsm}
\alias{jabr_gemm}
\alias{jabr_gemmt}
\alias{jabr_syrk}
\alias{jabr_herk}
\alias{jabr_syr2k}
\alias{jabr_her2k}
\alias{jabr_symm}
\alias{jabr_hemm}
\alias{jabr_trmm}
\alias{jabr_trsm}
\title{BLAS levels 1-3 backed by the Zig Jabr kernels}
\description{
Functional R wrappers for the complete BLAS levels 1, 2 and 3 surface of
\code{libjabr}, including dense, band and packed storage. The functions
accept R vectors and matrices and return new R values; they do not modify their inputs. Options accept the usual BLAS
letters (\code{"N"}, \code{"T"}, \code{"C"}, \code{"J"}, \code{"U"},
\code{"L"}, \code{"L"}/\code{"R"}, \code{"N"}/\code{"U"}) or descriptive
strings. Indices are 1-based, as in R.
}
\details{
Level 3: \code{jabr_gemm}, \code{jabr_gemmt}, \code{jabr_syrk},
\code{jabr_herk}, \code{jabr_syr2k}, \code{jabr_her2k}, \code{jabr_symm},
\code{jabr_hemm}, \code{jabr_trmm} and \code{jabr_trsm} accept
\code{threads} and \code{workspace} arguments and an optional initial matrix
\code{C} for updates. Level 1 and 2 wrappers cover dot products, norms,
axpy/axpby, rotations, matrix-vector products, symmetric/Hermitian, band and
packed products, triangular products and solves, and rank updates.
\code{uplo} selects the triangle read or written by rank updates and
symmetric/Hermitian/triangular routines. Packed storage holds one triangle
column by column, \code{n(n+1)/2} elements, as in BLAS.
}
\examples{
A <- matrix(c(1, 2, 3, 4, 5, 6), 2, byrow = TRUE)
B <- matrix(c(1, 0, 0, 1, 1, 1), 3, byrow = TRUE)
jabr_gemm(A, B)
x <- c(1, 2, 3)
jabr_nrm2(x)
jabr_axpy(2, x, c(4, 5, 6))
}
\keyword{array}
\keyword{algebra}
