# Dense factorizations

The C++ wrapper provides dense Cholesky, LDLT (Bunch–Kaufman pivoted or
unpivoted), LU (partial pivoting), QR (optional column pivoting) and LQ
factorizations as RAII factor classes. Constructors validate input, copy the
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

Equivalent helpers are available as `Matrix` methods (`A.cholesky()`,
`A.cholesky(ws)`, `A.ldlt()`, `A.lu()`, `A.qr(pivot)`, `A.lq()`) and free
functions in namespace `jabr`:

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

## Errors

`jabr::Error` (derived from `std::runtime_error`) carries `op()`, `status()`,
`info()` (1-based pivot), `is_singular()` and `is_not_positive_definite()`.
Checked factorization failures throw this error; dimensions are validated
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
`qr_pivoted`, `lu`, `lq`, `ldlt`, `solve_triangular`), see the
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
