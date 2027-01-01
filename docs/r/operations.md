# Operations and workspaces

The R package's `jabr_*` functions provide a Julia `LinearAlgebra`-style
functional API over the Zig `libjabr` kernels. Plain R matrices and vectors
are inputs and results; see [Matrices and vectors](matrices.md) for storage,
types and coercion rules. Explicit BLAS levels 1–3 are covered in
[BLAS calls](blas.md), factor objects in
[Factorizations](factorizations.md), and the NumPy-style compatibility
namespace in [NumPy-style API](numpy.md).

## Functional API

| Function | Meaning |
|---|---|
| `jabr_mul(A, B, alpha = 1)` | Scaled matrix/vector product, including matrix-matrix, matrix-vector, vector-matrix and vector-vector forms. |
| `jabr_transpose(A)`, `jabr_adjoint(A)` | Transpose / conjugate transpose copies. |
| `jabr_ldiv(A, B, assume_a = "gen", lower = FALSE, check = TRUE, threads = NULL, workspace = NULL)` | Solve `A X = B` (Julia `ldiv` style); accepts a matrix or factor; `assume_a = "pos"`/`"spd"` uses Cholesky, `"sym"` uses symmetric LDLT and `"her"` (or `"herm"`) Hermitian LDLT (they differ only for complex `A`). |
| `jabr_rdiv(B, A, check = TRUE, threads = NULL, workspace = NULL)` | Solve `X A = B` (Julia `rdiv` style); requires a matrix `B`. |
| `jabr_inv(A, assume_a = "gen", lower = FALSE, check = TRUE, threads = NULL, workspace = NULL)` | Inverse via solve. |
| `jabr_det(A, check = FALSE, threads = NULL, workspace = NULL)` | Determinant of a square matrix or factor. |
| `jabr_logabsdet(A, check = FALSE, threads = NULL, workspace = NULL)` | `list(logabsdet, sign)` for a square matrix or factor. |
| `jabr_logdet(A, check = FALSE, threads = NULL, workspace = NULL)` | Real log-determinant; errors when the sign is negative/complex (use `jabr_logabsdet`). |
| `jabr_norm(x, type = NULL, ord = NULL, axis = NULL, keepdims = FALSE)` | Frobenius (`"F"`), one-norm (`"O"`), infinity-norm (`"I"`), max (`"M"`), spectral (`"2"`, the largest singular value), or NumPy-style `ord`/`axis`/`keepdims`. |
| `jabr_outer(a, b)` | Outer product via Zig GER. |
| `jabr_dot(x, y)`, `jabr_dotc(x, y)` | Unconjugated and conjugated inner products (`jabr_vdot` aliases `jabr_dotc`). |
| `jabr_trsm(A, X, ...)`, `jabr_trmm(A, X, ...)` | Triangular solve/product via BLAS TRSM/TRMM. |

`jabr_mul` returns a `1 x 1` matrix for vector-vector products and column or
row matrices for vector-matrix products. `jabr_ldiv` accepts a factor object
directly and otherwise accepts a square coefficient matrix; `jabr_rdiv`
solves the transposed system via `jabr_ldiv` for a matrix right-hand side.
All functions return new R objects and do not mutate inputs.

```r
A <- matrix(c(1, 2, 3, 4, 5, 6), 2, byrow = TRUE)
B <- matrix(c(1, 0, 0, 1, 1, 1), 3, byrow = TRUE)
C <- jabr_mul(A, B)
stopifnot(isTRUE(all.equal(C, matrix(c(4, 5, 10, 11), 2, byrow = TRUE))))

M <- matrix(c(4, 1, 1, 3), 2)
b <- c(1, 2)
x <- jabr_ldiv(M, b)
stopifnot(max(abs(jabr_mul(M, x) - b)) < 1e-12)
stopifnot(abs(jabr_det(M) - 11) < 1e-12)
```

## Factor objects through the functional API

`jabr_ldiv` accepts the factor objects returned by `jabr_cholesky`,
`jabr_ldlt`, `jabr_bunchkaufman`, `jabr_lu`, `jabr_qr`, `jabr_lq` and
`jabr_factorize`; `jabr_det`, `jabr_logabsdet` and `jabr_logdet` also accept
factors. See [Factorizations](factorizations.md) for constructors,
fields, solves, reconstruction and error handling.

## Threads, workspaces and library information

Level-3 routines and factorizations accept `threads` and `workspace`
arguments. The default workspace is created lazily per scalar type with up to
16 threads; `jabr_workspace(dtype = c("double", "complex"), max_threads = 16)`
creates an explicit workspace for concurrent or configured use.
`jabr_set_num_threads(n)` and `jabr_get_num_threads()` set the default thread
count (default 1), and `jabr_workspace_max_threads(ws)` reports a workspace's
limit.

Level-1 and level-2 BLAS kernels are single-threaded and take no workspace;
their `workspace` argument is still checked (class and scalar type), and
`jabr_gemv` has no `threads` argument. Logical flags (`check`, `pivot`,
`hermitian`, `conj_a`, `lower`, `upper`, `keepdims`, ...) must be a single
`TRUE` or `FALSE`: anything else is an error rather than silently `FALSE`.
`solve()` on a sparse factor rejects extra arguments instead of ignoring them.

`jabr_version()` returns the C ABI version (4), `jabr_has_type(tag)` tests a
scalar type tag such as `"f64"` or `"c64"`, and `jabr_available_types()` lists
the compiled tags. The R package always links the `f64` and `c64` entry
points; extra types can be compiled with `JABR_R_TYPES` (or `JABR_TYPES`).

```r
ws <- jabr_workspace("double", max_threads = 4)
stopifnot(jabr_workspace_max_threads(ws) == 4L)
old <- jabr_get_num_threads()
jabr_set_num_threads(2)
stopifnot(jabr_get_num_threads() == 2)
jabr_set_num_threads(old)

C <- jabr_gemm(A, B, threads = 2, workspace = ws)
```

## Complex matrices

Complex matrices (`complex128`, matching Zig's `c64`) use the same API:
products, solves, Hermitian Cholesky/LDLT, unitary QR/LQ and all BLAS
wrappers dispatch to the `c64` kernels. Real matrices are promoted to complex
when an operand or scalar is complex.

```r
Z <- matrix(c(2, 1 + 1i, 1 - 1i, 3), 2)
b <- c(1 + 0i, 0 + 1i)
z <- jabr_ldiv(Z, b)
stopifnot(max(Mod(jabr_mul(Z, z) - b)) < 1e-10)
```

## Errors and library information

R errors are raised with `stop()` for dimension mismatches, invalid options,
missing/unsupported types, real-only operations on complex data, and checked
factorization failures. With `check = FALSE`, partial factors are returned
with `issuccess = FALSE` and the 1-based failing pivot in `info`. See
[Factorizations](factorizations.md#errors-and-partial-factors) for
examples and [BLAS calls](blas.md) for the explicit BLAS surface.

## Building the Zig library

Installation runs the bundled `configure` script, which executes
`zig build lib -Dtypes=all` (all scalar types) with the Zig named by `JABR_ZIG`
or `ZIG`, else the pinned Zig release (downloaded once; `zig` on `PATH` with
`JABR_ZIG_DOWNLOAD=0`), into its own `native/zig-out/r-<cpu>` prefix. The archive
is linked into the package, which may be installed on other machines, so it
targets Zig's portable baseline CPU (`-Dcpu=baseline`); set
`JABR_ZIG_CPU=native` for a faster build used only on this machine. A fresh
library in that prefix with a matching `libjabr.types` record is reused when
present; set `JABR_REBUILD=1` to force a rebuild. Zig's default target is
the host architecture/OS/ABI, so the build is local and architecture
independent; the static archive is linked into the R package. If `JABR_LIB`
points at a prebuilt `libjabr.a`, that archive is used instead. In a
repository checkout the build source is `native/` (used only when building
the checkout's own `r/` directory); otherwise, as in a standalone source
tarball, it is `tools/native/` inside the R package. See the
[R quick start](index.md#1-install) for build environment variables.
