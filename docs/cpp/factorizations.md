# Dense and sparse factorizations

The C++ wrapper provides dense Cholesky, LDLT (Bunch–Kaufman pivoted or
unpivoted), LU (partial pivoting), QR (optional column pivoting) and LQ
factorizations, plus symmetric/Hermitian and general eigendecompositions and
the singular value decomposition, as RAII factor classes. Constructors validate input, copy the
factor data into row-major `Matrix<T>` results, and borrow either an explicit
`Workspace<T>` or the per-thread default workspace. All permutations and
pivots exposed to C++ are **0-based** `std::size_t` vectors.

## Entry points

| Factor class | Constructors | Defaults |
|---|---|---|
| `CholeskyFactor<T>` | `CholeskyFactor(A)`, `CholeskyFactor(A, ws, lower = false, check = true, threads = 1)` | Upper triangle read, checked, 1 thread. |
| `LDLTFactor<T>` | `LDLTFactor(A)`, `LDLTFactor(A, ws, lower = false, unpivoted = false, check = true, threads = 1)` | Upper, Bunch–Kaufman, checked, 1 thread. |
| `LUFactor<T>` | `LUFactor(A)`, `LUFactor(A, ws, check = true, threads = 1)` | Checked, 1 thread. |
| `QRFactor<T>` | `QRFactor(A)`, `QRFactor(A, ws, pivot = false, threads = 1)` | Unpivoted, 1 thread. |
| `LQFactor<T>` | `LQFactor(A)`, `LQFactor(A, ws, threads = 1)` | Computed via QR of `A^H`, 1 thread. |
| `SymEigenFactor<T>` | `SymEigenFactor(A)`, `SymEigenFactor(A, ws, lower = false, want_vectors = true, threads = 1)` | Upper triangle read, vectors, 1 thread. |
| `EigenFactor<T>` | `EigenFactor(A)`, `EigenFactor(A, ws, want_vectors = true, threads = 1)` | Complex values/vectors, 1 thread. |
| `SVDFactor<T>` | `SVDFactor(A)`, `SVDFactor(A, ws, full = false, want_vectors = true, threads = 1)` | Thin, vectors, 1 thread. |

Equivalent helpers are available as `Matrix` methods (`A.cholesky()`,
`A.cholesky(ws)`, `A.ldlt()`, `A.lu()`, `A.qr(pivot)`, `A.lq()`,
`A.eigen()`, `A.eigen_sym(lower)`, `A.svd(full)`) and free functions in
namespace `jabr`:

```cpp
CholeskyFactor<T> cholesky(const Matrix<T>& A);
CholeskyFactor<T> cholesky(const Matrix<T>& A, Workspace<T>& ws,
                           bool lower = false, bool check = true, std::size_t threads = 1);
LDLTFactor<T> ldlt(const Matrix<T>& A);
LDLTFactor<T> ldlt(const Matrix<T>& A, Workspace<T>& ws,
                   bool lower = false, bool unpivoted = false, bool check = true,
                   std::size_t threads = 1);
LUFactor<T> lu(const Matrix<T>& A);
LUFactor<T> lu(const Matrix<T>& A, Workspace<T>& ws, bool check = true, std::size_t threads = 1);
QRFactor<T> qr(const Matrix<T>& A, bool pivot = false);
QRFactor<T> qr(const Matrix<T>& A, Workspace<T>& ws, bool pivot = false,
               std::size_t threads = 1);
LQFactor<T> lq(const Matrix<T>& A);
LQFactor<T> lq(const Matrix<T>& A, Workspace<T>& ws, std::size_t threads = 1);
EigenFactor<T> eigen(const Matrix<T>& A);
EigenFactor<T> eigen(const Matrix<T>& A, Workspace<T>& ws, std::size_t threads = 1);
SymEigenFactor<T> eigen_sym(const Matrix<T>& A, bool lower = false);
SymEigenFactor<T> eigen_sym(const Matrix<T>& A, Workspace<T>& ws, bool lower = false,
                            std::size_t threads = 1);
Vector<Complex> eigvals(const Matrix<T>& A);
Vector<Real> eigvals_sym(const Matrix<T>& A, bool lower = false);
SVDFactor<T> svd(const Matrix<T>& A, bool full = false);
SVDFactor<T> svd(const Matrix<T>& A, Workspace<T>& ws, bool full = false,
                 std::size_t threads = 1);
Vector<Real> svdvals(const Matrix<T>& A);
```

Factor classes and their helpers operate on dense `Matrix<T>`. For
structured/packed inputs or custom layouts, the raw C ABI factorization
functions are available through `native/include/jabr.h`. Factor objects borrow
the workspace used to create them (or the per-thread default workspace), so
keep that workspace alive until the factor and all results derived from it are
no longer used. Cholesky and LDLT require square input; complex inputs
are Hermitian. `check = false` returns a partial factor with
`success() == false` and the 1-based failing pivot in `info()` instead of
throwing. With `check = true` (the default), a zero LU/LDLT pivot or a
non-positive Cholesky pivot throws `jabr::Error` with `Status::Singular` or
`Status::NotPositiveDefinite` and the failing pivot in `info()`.

```cpp
Workspace<double> ws(4);
MatrixF64 A = {{4, 1, 0}, {1, 4, 1}, {0, 1, 4}};
auto chol = A.cholesky(ws); // or jabr::cholesky(A, ws)
if (!chol.success())
    throw std::runtime_error("Cholesky failed");

auto qr = A.qr();
auto R = qr.R();
auto lu = A.lu();
auto ldlt = A.ldlt();
auto lq = A.lq();
```

## Accessors and factor methods

| Factor | Common methods | Factor-specific accessors |
|---|---|---|
| `CholeskyFactor<T>` | `success()`, `info()`, `rows()`, `cols()`, `solve(Matrix)`, `solve(Vector)`, `reconstruct()`, `det()` | `L()`, `U()`, `factors()`. |
| `LDLTFactor<T>` | `success`, `info`, `solve(Matrix)`, `solve(Vector)`, `reconstruct`, `det` | `L()` (unit lower), `D()`, `U()`, `P()`, `block2()`, `hermitian()`. |
| `LUFactor<T>` | `success`, `info`, `rows`, `cols`, `solve(Matrix)`, `solve(Vector)`, `inv()`, `reconstruct`, `det` | `L()`, `U()`, `P()`, `ipiv()`, `factors()`. |
| `QRFactor<T>` | `success`, `info`, `rows`, `cols`, `solve(Matrix)`, `solve(Vector)`, `reconstruct`, `det` | `Q()`, `QFull()`, `R()`, `P()`, `tau()`, `factors()`, `pivoted()`. |
| `LQFactor<T>` | `success`, `info`, `solve(Matrix)`, `solve(Vector)`, `reconstruct`, `det` | `L()`, `Q()`, `factors()`, `qr()`. |
| `SymEigenFactor<T>` | `reconstruct` | `values()` (`Vector<Real>`), `vectors()` (`Matrix<T>`), `hermitian()` (`true`). |
| `EigenFactor<T>` | `reconstruct` (returns `Matrix<Complex>`) | `values()` (`Vector<Complex>`), `vectors()` (`Matrix<Complex>`), `hermitian()` (`false`). |
| `SVDFactor<T>` | `reconstruct` | `U()`, `S()` (`Vector<Real>`), `Vt()`, `V()`, `full()`. |

- `L()`, `U()`, `D()`, `Q()`, `QFull()`, `R()`, `factors()` return
  row-major `Matrix<T>` copies with implicit unit diagonals, zeros and
  Householder transformations materialized.
- `Q()` is the reduced orthogonal factor (`m × min(m, n)`); `QFull()` is the
  full `m × m` orthogonal matrix.
- `P()` entries are **0-based**: for LU `A[p[i], :] ≈ L*U` (and `ipiv()` is the
  sequence of row swaps), for pivoted QR `A[:, p] ≈ Q*R`, and for LDLT
  `A[p, p] ≈ L*D*L^H`. `block2()` marks the start of each 2×2 Bunch–Kaufman
  pivot block.
- `LUFactor::inv()` solves for the identity and returns a dense inverse matrix.

## Solves

`solve` returns an allocated result and never mutates the factor or the
caller's right-hand side:

| Factor | `solve(Matrix)` RHS rows | `solve(Vector)` length | Notes |
|---|---|---|---|
| Cholesky | `n` | `n` | Solves `L*L^H X = B`. |
| LDLT | `n` | `n` | Handles 1×1 and 2×2 pivot blocks; applies the permutation. |
| LU | `n` | `n` | Requires a square factor; rectangular LU factors can be inspected/reconstructed but not solved. |
| QR | `m` | `m` | Requires `m >= n`; gives the least-squares solution for tall/square factors. |
| LQ | `m` | `m` | Requires `m <= n`; gives the minimum-norm solution for wide/square factors. |

```cpp
MatrixF64 SPD = {{4, 1, 0}, {1, 4, 1}, {0, 1, 4}};
VectorF64 rhs = {1, 2, 3};
auto chol = SPD.cholesky();
VectorF64 x = chol.solve(rhs);
MatrixF64 rec = chol.reconstruct();
double det = chol.det();
std::cout << x(0) << " " << rec(1, 1) << " " << det << "\n"; // 0.1785... 4 56
```

Wrong shapes throw `jabr::Error` with `Status::DimensionMismatch`. A
non-square factor throws `DimensionMismatch` from `det()`. QR/LQ solve on the
wrong side of square (`m < n` for QR, `m > n` for LQ) also throws
`DimensionMismatch`.

## Reconstruction and determinants

- `reconstruct()` materializes the original matrix, undoing permutations for
  LDLT, LU and pivoted QR.
- `det()` returns the determinant for square factors, accounting for pivot
  parity and Householder reflector signs. Cholesky's determinant squares the
  diagonal product of `L`. Rectangular factors throw `DimensionMismatch`.
- `success()` is `info() == 0`. With `check = false`, inspect `info()` and
  `success()` before using a partial factor for solves.

```cpp
auto qr = A.qr(true); // column-pivoted QR
MatrixF64 R = qr.R();
auto p = qr.P();       // 0-based column permutation
MatrixF64 original = qr.reconstruct();
double qrDet = qr.det(); // valid when A is square
```

## Eigen and singular value decompositions

`SymEigenFactor` reads one triangle of a real symmetric or complex Hermitian
matrix (the upper one unless `lower = true`) and returns real eigenvalues in
ascending order with orthonormal eigenvectors in the columns of `vectors()`,
so `A ≈ V * diag(values) * V^H`. `EigenFactor` handles any square matrix: its
values and vectors use `Complex = std::complex<Real>` even for real `T`, a real
input's conjugate pairs are adjacent with the positive imaginary part first,
and each eigenvector column has unit 2-norm. `EigenFactor::reconstruct()`
computes `V * diag(values) * inv(V)` in the complex type, so it requires the
complex scalar type to be compiled into libjabr.

`SVDFactor` computes `A = U * diag(S) * Vt` with descending, non-negative
singular values. With `k = min(m, n)`, the thin form (default) has `U` of size
`m × k` and `Vt` of size `k × n`; `full = true` makes `U` `m × m` and `Vt`
`n × n`. `Vt()` is the conjugate transpose of `V()`. Passing
`want_vectors = false` computes values only, and then `vectors()`, `U()` and
`Vt()` throw `Status::InvalidArgument`. `jabr::eigvals`, `eigvals_sym` and
`svdvals` use that values-only path. Non-square eigen input throws
`DimensionMismatch`. If an iteration fails to converge, the constructor throws
`Status::NoConvergence`.

```cpp
MatrixF64 S = {{2, 1, 0}, {1, 3, 1}, {0, 1, 4}};
auto es = S.eigen_sym();             // real ascending values
VectorF64 w = es.values();
MatrixF64 V = es.vectors();

auto eg = MatrixF64{{0, -1}, {1, 0}}.eigen();
VectorC64 lambda = eg.values();      // (0, 1), (0, -1)

MatrixF64 A = {{3, 2, 2}, {2, 3, -2}};
auto f = jabr::svd(A);               // thin: U 2x2, S {5, 3}, Vt 2x3
MatrixF64 rec = f.reconstruct();
auto s = jabr::svdvals(A);
```

## Errors

`jabr::Error` (derived from `std::runtime_error`) carries `op()`, `status()`,
`info()` (1-based pivot), `is_singular()`, `is_not_positive_definite()` and
`is_no_convergence()`. Checked factorization failures throw this error; dimensions are validated
before calling libjabr and throw `Error` with `Status::DimensionMismatch` or
`std::invalid_argument` for local constructor/operator checks.

```cpp
try {
    MatrixF64 bad = {{1, 2}, {2, 4}};
    auto f = bad.cholesky(); // not positive definite, checked by default
} catch (const Error& err) {
    std::cout << err.what() << " pivot=" << err.info() << "\n";
}
```

For array-returning NumPy-style variants (`jabr::linalg::cholesky`, `qr`,
`qr_pivoted`, `lu`, `lq`, `ldlt`, `eig`, `eigh`, `svd`, `solve_triangular`),
see the
[NumPy-style API](numpy.md#factorizations). Those functions use a fresh
per-thread default workspace and the default checked behavior.

## Choosing a factorization

| Need | Use |
|---|---|
| Symmetric/Hermitian positive-definite system | `cholesky` (fastest, requires positive definiteness). |
| General square system, determinant or inverse | `lu` (partial pivoting). |
| Symmetric indefinite system | `ldlt` (Bunch–Kaufman) or `ldlt(A, ws, false, /*unpivoted=*/true)`. |
| Tall/square least-squares or orthogonal factor | `qr` (optionally `pivot = true`). |
| Wide/square minimum-norm system | `lq`. |
| Eigenvalues of a symmetric/Hermitian matrix | `eigen_sym` (real, ascending). |
| Eigenvalues of a general square matrix | `eigen` (complex). |
| Singular values, rank, pseudo-inverse or 2-norm condition number | `svd`/`svdvals`, or `jabr::linalg::matrix_rank`/`pinv`/`cond`. |

## Sparse factorizations

`SparseCholeskyFactor<T>`, `SparseLDLTFactor<T>`, `SparseLUFactor<T>` and
`SparseQRFactor<T>` (from `<jabr/sparse.hpp>`, included by `<jabr/jabr.hpp>`)
factor a `SparseMatrix<T>` once into an opaque native handle and then solve any
number of right-hand sides. `T` is `float`, `double`, `std::complex<float>` or
`std::complex<double>` (aliases `SparseMatrixF32`, `SparseMatrixF64`,
`SparseMatrixC32`, `SparseMatrixC64`).

**Input.** `SparseMatrix<T>(rows, cols, colptr, rowval, nzval)` adopts 0-based
CSC vectors (`std::vector<std::size_t>` indices) by rvalue reference, so pass
temporaries or `std::move` them: the buffers are never copied, and an lvalue
argument does not compile (copy it explicitly if that is intended). `colptr`
has `cols + 1` entries starting at 0 and ending at `nzval.size()`, and every
row index is in `[0, rows)`. Row indices must be strictly ascending within each
column: unsorted or duplicate rows throw `Error` with
`Status::InvalidArgument` naming `SparseMatrix::canonicalize`.
`SparseMatrix<T>::canonicalize(rows, cols, colptr, rowval, nzval)` returns a
new canonical matrix (each column sorted, duplicate rows summed) without
modifying its inputs. `SparseMatrix<T>::from_triplets(rows, cols, entries)`
(tuples or separate row/column/value vectors) accepts entries in any order and
also sums duplicates; `from_dense(A)` keeps the nonzeros of a dense matrix.

| Class | Factorization | Input |
|---|---|---|
| `SparseCholeskyFactor<T>(A, check = true)` | `A = L L^H` | square Hermitian positive definite; reads only the lower triangle (diagonal included), so the full matrix or its lower triangle may be passed; upper-triangle-only storage throws `Status::InvalidArgument` |
| `SparseLDLTFactor<T>(A)` | `A = L D L^H`, unpivoted | square symmetric/Hermitian, lower triangle as for Cholesky; no 2x2 or symmetric pivoting, so a zero pivot throws `Status::Singular` even for a nonsingular indefinite matrix |
| `SparseLUFactor<T>(A)` | `A = P L U` | square, partial pivoting |
| `SparseQRFactor<T>(A)` | Householder QR | `rows >= cols`; tall systems are solved in the least-squares sense (not rank revealing) |

Factors are move-only RAII owners: the destructor frees the handle, `close()`
frees it early and `valid()` reports whether it is still open (solving a
closed factor throws). `solve(const Vector<T>&)` and `solve(const Matrix<T>&)`
(column by column) support repeated solves, plus `success()`, `info()`,
`rows()` and `cols()`. Failures throw `jabr::Error` with
`Status::NotPositiveDefinite`, `Status::Singular`, `Status::DimensionMismatch`
or `Status::InvalidArgument`; NaN or Inf values throw `Status::InvalidArgument`.
Solves on one factor may run concurrently, but `close()`, assignment and
destruction must not race with them. With `check = false`, Cholesky replaces
non-positive pivots instead of failing: `info()` is the 1-based column of the
first such pivot and `success()` is false; such a factor does not represent
`A` and its solves are meaningless.

```cpp
#include <jabr/jabr.hpp>
using namespace jabr;

// Lower triangle of [[4, 1, 0], [1, 4, 1], [0, 1, 4]], 0-based CSC.
SparseMatrixF64 A(3, 3, {0, 2, 4, 5}, {0, 1, 1, 2, 2}, {4, 1, 4, 1, 4});
SparseCholeskyFactor<double> chol(A);
VectorF64 x = chol.solve(VectorF64{1, 2, 3}); // [0.1786, 0.2857, 0.6786]

SparseMatrixF64 T(4, 2, {0, 4, 7}, {0, 1, 2, 3, 1, 2, 3}, {1, 1, 1, 1, 1, 2, 3});
SparseQRFactor<double> qr(T);
VectorF64 ls = qr.solve(VectorF64{1, 2, 2, 4}); // least squares: [0.9, 0.9]

SparseMatrixF64 D(2, 2, {0, 1, 2}, {0, 1}, {1, -1});
SparseCholeskyFactor<double> u(D, /*check=*/false);
// u.info() == 2, u.success() == false
```
