# BLAS calls

The `jabr_*` BLAS wrappers expose levels 1–3 of the Zig kernels, including
dense, band and packed storage. They are functional in R: outputs are newly
allocated R vectors or matrices, and inputs are never modified.
Options accept BLAS letters (`"N"`, `"T"`, `"C"`, `"J"`, `"U"`, `"L"`,
`"R"`) or descriptive strings such as `"transpose"`, `"upper"` and `"left"`.
Indices and `iamax` results are 1-based.

## Level 3

| Function | Operation |
|---|---|
| `jabr_gemm(A, B, alpha = 1, beta = 0, trans_a = "N", trans_b = "N", C = NULL)` | `C = α op(A) op(B) + β C` |
| `jabr_gemmt(...)` | one triangle of the GEMM result |
| `jabr_syrk(A, ...)`, `jabr_herk(A, ...)` | symmetric/Hermitian rank-k update |
| `jabr_syr2k(A, B, ...)`, `jabr_her2k(A, B, ...)` | rank-2k update |
| `jabr_symm(A, B, side = "L", ...)`, `jabr_hemm(...)` | `α S B + β C` or `α B S + β C` |
| `jabr_trmm(A, X, ...)`, `jabr_trsm(A, X, ...)` | triangular matrix product / solve |

These functions accept `threads = NULL` and `workspace = NULL` and promote
real operands to complex when `alpha`, `beta` or another array is complex.

## Level 1 and 2

| Level | Functions |
|---|---|
| 1 | `jabr_dot`/`jabr_dotu`, `jabr_dotc`/`jabr_vdot`, `jabr_nrm2`, `jabr_asum`, `jabr_iamax`, `jabr_axpy`, `jabr_axpby`, `jabr_scal`, `jabr_copy`, `jabr_swap`, `jabr_rot`, `jabr_rotg`, `jabr_rotm`, `jabr_rotmg` |
| 2, general | `jabr_gemv`, `jabr_gbmv` (band), `jabr_ger`/`jabr_geru`/`jabr_gerc` |
| 2, symmetric/Hermitian | `jabr_symv`, `jabr_hemv`, `jabr_sbmv`, `jabr_spmv`, `jabr_syr`, `jabr_her`, `jabr_spr`, `jabr_herp`, `jabr_syr2`, `jabr_her2`, `jabr_spr2`, `jabr_her2p` |
| 2, triangular | `jabr_trmv`, `jabr_trsv`, `jabr_tbmv`, `jabr_tbsv`, `jabr_tpmv`, `jabr_tpsv` |
| packed matrix-matrix | `jabr_spmm`, `jabr_tpmm`, `jabr_tpsm` |

Band storage follows BLAS: an `m × n` band matrix with `kl` sub- and `ku`
super-diagonals is a `(kl + ku + 1) × n` matrix `ab` with
`A(i, j) = ab(ku + i - j, j)`. Symmetric/Hermitian and triangular band
routines store `k` diagonals of the selected triangle in `(k + 1) × n` `ab`.
Packed storage holds one triangle column by column in `n(n+1)/2` elements:
upper `A(i, j) = ap[i + j(j+1)/2]` (`i <= j`) and lower
`A(i, j) = ap[i + (2n-j-1)j/2]` (`i >= j`), as in BLAS.

## Examples

```r
A <- matrix(c(1, 2, 3, 4, 5, 6), 2, byrow = TRUE)
B <- matrix(c(1, 0, 0, 1, 1, 1), 3, byrow = TRUE)

C <- jabr_gemm(A, B)                         # C = A B
C2 <- jabr_gemm(A, B, alpha = 2, beta = 3, C = C)
S <- jabr_syrk(A, uplo = "L")                # lower triangle of A Aᵀ

x <- c(1, 2, 3)
y <- c(4, 5, 6)
jabr_dot(x, y)
jabr_nrm2(x)
jabr_axpy(2, x, y)                           # returns 2*x + y

T <- matrix(c(2, 0, 0, 1, 1, 0, 0, 3, 4), 3, byrow = TRUE)
X <- matrix(c(1, 0, 0, 1, 1, 1), 3, byrow = TRUE)
Y <- jabr_trmm(T, X, uplo = "L")             # Y = T X
jabr_trsm(T, Y, uplo = "L")                  # recovers X
```

For in-place BLAS behaviour use the factor solves and the arguments of the
high-level functions; the R wrappers intentionally follow R's value semantics.
