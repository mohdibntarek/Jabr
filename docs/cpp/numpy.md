# NumPy-style API

The header also provides a NumPy-style free-function layer on the same kernels.
Top-level array creation and product functions live in namespace `jabr`, and
the array-returning `numpy.linalg`-style functions live in namespace
`jabr::linalg`. They use the per-thread default `Workspace<T>` and return
row-major `Matrix<T>`/`Vector<T>` values. Indices and permutations are
**0-based** throughout.

The Julia `LinearAlgebra`-style factor-returning helpers (`jabr::cholesky`, `lu`,
`qr`, `lq`, `ldlt`) stay at top level and return factor objects; the
`jabr::linalg` namespace provides the array/tuple-returning NumPy
counterparts.

## Array creation and products

| Function (namespace `jabr`) | Meaning |
|---|---|
| `zeros<T>(rows, cols)` | Zero matrix (`numpy.zeros`). |
| `ones<T>(rows, cols)` | Matrix of ones (`numpy.ones`). |
| `eye<T>(n)` | `n × n` identity (`numpy.eye`). |
| `array<T>(data, rows, cols)` | Copy `std::vector<T>` into a row-major matrix (`numpy.array`); throws `std::invalid_argument` on length mismatch. |
| `matmul(A, B)` | Matrix product `A * B` (`numpy.matmul` for matrices). |
| `matmul(A, x)` | Matrix-vector product `A * x`. |
| `dot(A, B)` | Alias for `matmul(A, B)` (`numpy.dot` 2-D case). |
| `dot(x, y)` | Unconjugated vector dot product via `Workspace::dot` (`numpy.dot` 1-D case). |
| `inner(x, y)` | Alias for `dot(x, y)`. |
| `vdot(x, y)` | Conjugated dot product (`numpy.vdot`). |
| `outer(x, y)` | Outer product `x * y^T` (`numpy.outer`). |
| `norm(x)` | Euclidean vector norm via `nrm2` (`numpy.linalg.norm` on a vector). |
| `norm(A)`, `frobenius_norm(A)` | Frobenius norm of a matrix. |
| `trace(A)` | Trace of a square matrix (`numpy.trace`); rectangular input throws `Error` with `DimensionMismatch`. |
| `slogdet(A)`, `logdet(A)` | `std::pair<T, Real>` containing `(sign, log|det|)` (`numpy.linalg.slogdet`); singular input returns `sign = 0`, `logabs = -Inf`. |

```cpp
auto A = jabr::array<double>({1, 2, 3, 4, 5, 6}, 2, 3);
auto B = jabr::array<double>({1, 0, 0, 1, 1, 1}, 3, 2);
auto C = jabr::matmul(A, B);
VectorF64 x = {1, 1, 1};
VectorF64 Ax = jabr::matmul(A, x);
double d = jabr::dot(x, x);
double n = jabr::norm(x);
std::cout << C(0, 0) << " " << Ax(0) << " " << d << " " << n << "\n"; // 4 6 3 1.732...
```

Matrix inputs to `matmul`/`dot` are `Matrix<T>`; vector inputs are
`Vector<T>`. The Julia `LinearAlgebra`-style `A * B` and `A * x` operators use the same
default workspace.

## Factorizations

| Function (namespace `jabr::linalg`) | Result |
|---|---|
| `solve(A, B)` / `solve(A, b)` | Solve `A * X = B` (matrix or vector RHS) via LU (`numpy.linalg.solve`); also available as `jabr::solve`. |
| `inv(A)` | Inverse of a square matrix via LU (`numpy.linalg.inv`); also `jabr::inv`. |
| `det(A)` | Determinant via LU (`numpy.linalg.det`); also `jabr::det`. |
| `slogdet(A)` | `(sign, log|det|)` pair; also `jabr::slogdet`/`jabr::logdet`. |
| `cholesky(A, lower = true)` | Lower Cholesky factor `L` (or upper `U = L^H` when `lower = false`), returned as a matrix. |
| `qr(A)` | `std::pair<Matrix<T>, Matrix<T>>` containing reduced `(Q, R)`. |
| `qr_pivoted(A)` | `std::tuple<Matrix<T>, Matrix<T>, std::vector<std::size_t>>` containing `(Q, R, p)` with 0-based `p`. |
| `lu(A)` | `std::tuple<Matrix<T>, Matrix<T>, Matrix<T>>` containing `(P, L, U)` with `P * L * U == A`; `P` is a dense permutation matrix. |
| `lq(A)` | `std::pair<Matrix<T>, Matrix<T>>` containing `(L, Q)` with `A == L * Q`. |
| `ldlt(A)` | `std::tuple<Matrix<T>, Matrix<T>, std::vector<std::size_t>>` containing `(L, D, p)` with `A[p, p] == L * D * L^H` and 0-based `p`. |
| `eig(A)` | `(w, v)` with complex `Vector<Complex>` eigenvalues and `Matrix<Complex>` unit-norm eigenvectors (`numpy.linalg.eig`). |
| `eigvals(A)` | Complex eigenvalues only; also `jabr::eigvals`. |
| `eigh(A, lower = true)` | `(w, v)` with real ascending `w` and orthonormal `v` from one triangle (`numpy.linalg.eigh`, default `UPLO="L"`). |
| `eigvalsh(A, lower = true)` | Real ascending eigenvalues only. |
| `svd(A, full_matrices = true)` | `std::tuple<Matrix<T>, Vector<Real>, Matrix<T>>` containing `(U, S, Vh)` with descending `S`. |
| `svdvals(A)` | Singular values only; also `jabr::svdvals`. |
| `cond(A)` | 2-norm condition number `S[0] / S[k-1]` (`+inf` when the smallest singular value is exactly zero). |
| `matrix_rank(A, tol = -1)` | Count of singular values above `tol`; a negative `tol` selects `S[0] * max(m, n) * eps`. |
| `pinv(A, rcond = -1)` | Moore–Penrose pseudo-inverse via the thin SVD; a negative `rcond` selects NumPy's default `1e-15`. |
| `solve_triangular(A, b, lower = false, Op op = Op::N, bool unit = false)` | Solve a triangular system for a `Vector<T>` RHS via TRSM. |
| `solve_triangular(A, B, lower = false, Op op = Op::N, bool unit = false)` | Solve a triangular system for a matrix RHS via TRSM. |

`solve_triangular` defaults to reading the upper triangle (`lower = false`)
with `Op::N` and a non-unit diagonal. The coefficient matrix must be square
and the RHS must have the matching length or row count. `cholesky` and `ldlt`
use the default checked behavior; use the factor constructors from the
[factorizations guide](factorizations.md) for options such as `check = false`,
pivoted QR, unpivoted LDLT or explicit workspaces/threads.

```cpp
auto A = jabr::array<double>({4, 1, 1, 3}, 2, 2);
VectorF64 b = {1, 2};
VectorF64 x = jabr::linalg::solve(A, b);
double det = jabr::linalg::det(A);
auto L = jabr::linalg::cholesky(A);
auto [Q, R] = jabr::linalg::qr(A);
auto [P, Llu, U] = jabr::linalg::lu(A);
auto [Ld, D, perm] = jabr::linalg::ldlt(A);
auto [sign, logabs] = jabr::linalg::slogdet(A);
std::cout << x(0) << " " << det << " " << L(0, 0) << "\n";

auto T = jabr::array<double>({2, 0, 1, 4}, 2, 2);
VectorF64 rhs = {2, 5};
VectorF64 sol = jabr::linalg::solve_triangular(T, rhs, /*lower=*/true);

auto [w, V] = jabr::linalg::eigh(A);            // real ascending eigenvalues
auto [lambda, X] = jabr::linalg::eig(A);        // complex eigenpairs
auto [U2, S, Vh] = jabr::linalg::svd(A, false); // thin SVD
double kappa = jabr::linalg::cond(A);
MatrixF64 Ap = jabr::linalg::pinv(A);
```

## Julia `LinearAlgebra`-style vs NumPy-style

| Operation | Top-level `jabr` Julia `LinearAlgebra`-style | NumPy-style (`jabr` / `jabr::linalg`) |
|---|---|---|
| Product | `A * B`, `A * x`, `ws.mul` | `jabr::matmul`, `jabr::dot` (matrix alias) |
| Solve | `A.solve(B)`, `jabr::solve(A, B)` | `jabr::linalg::solve(A, B)` (same result; also imported into `jabr`) |
| Cholesky | `jabr::cholesky(A)` returns `CholeskyFactor<T>` | `jabr::linalg::cholesky(A)` returns `L` as a matrix |
| LU | `jabr::lu(A)` returns `LUFactor<T>` | `jabr::linalg::lu(A)` returns `(P, L, U)` |
| QR | `jabr::qr(A, pivot)` returns `QRFactor<T>` | `jabr::linalg::qr(A)` returns `(Q, R)`; `qr_pivoted` returns `(Q, R, p)` |
| LDLT | `jabr::ldlt(A)` returns `LDLTFactor<T>` | `jabr::linalg::ldlt(A)` returns `(L, D, p)` |
| LQ | `jabr::lq(A)` returns `LQFactor<T>` | `jabr::linalg::lq(A)` returns `(L, Q)` |
| Eigen | `jabr::eigen(A)` / `jabr::eigen_sym(A)` return `EigenFactor<T>` / `SymEigenFactor<T>` | `jabr::linalg::eig(A)` / `eigh(A)` return `(w, v)` |
| SVD | `jabr::svd(A, full = false)` returns `SVDFactor<T>` (thin by default) | `jabr::linalg::svd(A, full_matrices = true)` returns `(U, S, Vh)` (full by default) |
| Dot | `A.dot(B)`, `x.dot(y)` conjugate first argument | `jabr::dot(x, y)` is unconjugated; `jabr::vdot(x, y)` conjugates |
| Norm | `A.norm()`, `x.norm()` | `jabr::norm(x)`, `jabr::norm(A)`, `jabr::frobenius_norm(A)` |

Careful with the two namespaces: `jabr::cholesky` and `jabr::linalg::cholesky`
have different return types, as do the LU, QR, LQ, LDLT, eigen and SVD
helpers. `jabr::eigen_sym` reads the upper triangle by default, while
`jabr::linalg::eigh` follows NumPy and reads the lower one.

## Scope and limits

Jabr implements dense linear algebra: matrices, BLAS levels 1–3, dense
Cholesky/LDLT/LU/QR/LQ, symmetric/Hermitian and general eigendecompositions,
the SVD, solves, norms and basic array creation. `jabr::norm(A)` on a matrix is
the Frobenius norm; use `jabr::linalg::svdvals(A)[0]` for the spectral norm.
There are no Schur, generalized eigenvalue or QR-rank kernels. Structured and
packed operands are available through the explicit BLAS flags and the C ABI,
not as separate C++ wrapper types.

## Errors

Kernel and factorization errors throw `jabr::Error` (derived from
`std::runtime_error`) with `op()`, `status()`, `info()` (1-based pivot),
`is_singular()`, `is_not_positive_definite()` and `is_no_convergence()`. Some local shape checks
(`array` length mismatch, `trace` on a non-square matrix via `Error`) throw
before or without calling libjabr. See
[Operations and BLAS](operations.md#errors-and-status-codes) for the status
table and examples.
