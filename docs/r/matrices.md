# Matrices and vectors

The R package operates directly on base R matrices and vectors. There are no
wrapper classes, lazy views or custom matrix types: inputs are plain R
matrices and vectors, and results are new R matrices/vectors with ordinary R
copy-on-modify semantics.

## Representation and layout

- **Real matrices and vectors:** R `double` arrays, mapped to the Zig `f64`
  kernels.
- **Complex matrices and vectors:** R `complex` arrays, mapped to the Zig
  `c64` kernels.
- **Storage:** R matrices are column-major. The C bridge passes ordinary R
  matrices directly as column-major libjabr descriptors (`ld = nrow`), so no
  explicit layout wrapper is needed.
- **Coercion:** integer and logical inputs are converted to double; mixed real
  and complex inputs promote to complex when complex values or scalars are
  involved. Non-numeric inputs and complex values in real-only operations
  raise an R error.
- **Return values:** every `jabr_*` function returns a new R object. Factor
  constructors return list-like factor objects (see
  [Dense factorizations](factorizations.md)). Explicit output arguments such
  as `C` in `jabr_gemm` or `out` in `jabr_numpy$matmul` are still returned as
  new matrices/vectors.

Vectors are ordinary R atomic vectors of length `n`. A vector is treated as a
column vector where an operation expects a matrix, and functions never mutate
their inputs. Matrix dimensions follow ordinary R `nrow=`/`ncol=` conventions
and are **1-based** for R indexing.

```r
library(jabr)

A <- matrix(c(1, 2, 3, 4, 5, 6), nrow = 2, byrow = TRUE)  # 2 x 3
B <- matrix(c(1, 0, 0, 1, 1, 1), nrow = 3, byrow = TRUE)  # 3 x 2
C <- jabr_mul(A, B)                                       # 2 x 2
print(C)                                                  # [4 5; 10 11]

# Vectors are ordinary R vectors.
x <- c(1, 2, 3)
y <- jabr_mul(A, x)          # 2 x 1 matrix
dot <- jabr_dot(x, x)        # 14
print(dim(y)); print(dot)
```

Unlike the NumPy-style API (which follows NumPy's scalar/vector/matrix
shapes), `jabr_mul` returns a `1 x 1` matrix for vector-vector products and a
column or row matrix for vector-matrix products, matching R's matrix
conventions. Use `drop()` or `as.vector()` if a plain vector is desired.

## Constructors and interop

The package does not add a separate array constructor: use base R
`matrix()`, `c()`, `diag()`, `cbind()`/`rbind()`, or loop assignments. The
NumPy-style `jabr_numpy` namespace adds `array`, `asarray`, `eye` and
`identity` helpers; see the [NumPy-style API](numpy.md).

```r
A <- matrix(0, 2, 3)                     # zero matrix
I <- diag(3)                             # identity matrix
H <- matrix(c(2, 1 + 1i, 1 - 1i, 3), 2)  # complex Hermitian matrix
v <- c(1, 2, 3)                          # vector
```

Data frames are converted with `as.matrix()` where matrix input is accepted.
Dimnames are not required by the kernels; results are ordinary matrices
without special row/column names unless the operation preserves them.

## Transpose, adjoint and products

| Function | Result |
|---|---|
| `jabr_transpose(A)` | Transpose `A` as a new matrix. |
| `jabr_adjoint(A)` | Conjugate transpose as a new matrix. |
| `jabr_mul(A, B, alpha = 1)` | Scaled matrix/vector product; handles matrix-matrix, matrix-vector, vector-matrix and vector-vector forms. |
| `jabr_outer(a, b)` | Outer product `a b^T` via Zig GER. |
| `jabr_dot(x, y)`, `jabr_dotc(x, y)` | Unconjugated and conjugated vector dot products. |

```r
A <- matrix(c(1, 2, 3, 4, 5, 6), 2, byrow = TRUE)
At <- jabr_transpose(A)
stopifnot(identical(dim(At), c(3L, 2L)), At[2, 1] == 2)

H <- matrix(c(2, 1 + 1i, 1 - 1i, 3), 2)
Hh <- jabr_adjoint(H)
stopifnot(Hh[1, 2] == Conj(H[2, 1]))

stopifnot(jabr_dot(c(1, 2), c(3, 4)) == 11)
stopifnot(jabr_dotc(c(1i, 2), c(3, 4)) == 8 - 3i)
```

Solves, norms, determinants, inverses and factorization objects are covered
in [Operations and workspaces](operations.md) and
[Dense factorizations](factorizations.md). Explicit BLAS operations, including
band and packed storage, are covered in [BLAS calls](blas.md).

## Complex matrices

Complex matrices use the same functions as real matrices. Hermitian inputs
are automatically treated as Hermitian by Cholesky and LDLT when the input is
complex; real matrices are promoted to complex when an operand or scalar is
complex.

```r
Z <- matrix(c(2, 1 + 1i, 1 - 1i, 3), 2)
b <- c(1 + 0i, 0 + 1i)
z <- jabr_ldiv(Z, b)
stopifnot(max(Mod(jabr_mul(Z, z) - b)) < 1e-10)
```

Real-only operations such as `jabr_rotm` and `jabr_rotmg` reject complex
inputs with an R error. Spectral norms require an SVD and are not
implemented.

## Structured and packed storage

There are no `Symmetric`, `Hermitian` or triangular view classes in the R
wrapper. Symmetric/Hermitian and triangular structure is passed through the
`uplo`, `diag` and related arguments of the BLAS calls, and packed or band
matrices are supplied as flat R vectors or matrices using the BLAS storage
conventions documented in [BLAS calls](blas.md) and the
[C ABI conventions](../capi.md#conventions). For dense operations on ordinary
matrices, the structure flags tell the kernels which triangle to read.

## Scalar types and availability

| R type | C ABI tag | Notes |
|---|---|---|
| `double` | `f64` | Default real type; integer/logical inputs are coerced. |
| `complex` | `c64` | Complex matrices/vectors; real operands promote when needed. |

The package links `f64` and `c64` entry points by default. Additional scalar
tags can be compiled into `libjabr` with `JABR_R_TYPES`/`JABR_TYPES`, though the
R API itself exposes double and complex matrices. `jabr_version()` reports
the ABI version (`3`), `jabr_has_type(tag)` tests a tag such as `"f64"` or
`"c64"`, and `jabr_available_types()` lists compiled tags.
