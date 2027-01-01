# Dense and sparse factorizations, eigen/SVD

The Rust wrapper exposes dense Cholesky, LDLT (Bunch–Kaufman pivoted or
unpivoted), LU (partial pivoting), QR (optional column pivoting) and LQ
factorizations, plus symmetric/Hermitian and general eigendecompositions and
singular value decompositions. Constructors are methods on `Workspace<T>` and return factor
objects that borrow the workspace (`'a` lifetime); the factor data itself is
owned by the factor. All returned factor matrices are row-major copies.

## Entry points

| Method | Factor | Options (defaults) |
|---|---|---|
| `ws.cholesky(a)` / `cholesky_with(a, opts)` | `CholeskyFactor<'_, T>`: `A = L * L^H` | `CholeskyOptions{lower, no_check, threads}`: upper triangle, checked, 1 thread. |
| `ws.ldlt(a)` / `ldlt_with(a, opts)` | `LDLTFactor<'_, T>`: `A = P^T * L * D * L^H * P` | `LDLTOptions{lower, unpivoted, no_check, threads}`: upper, Bunch–Kaufman, checked, 1 thread. |
| `ws.lu(a)` / `lu_with(a, opts)` | `LUFactor<'_, T>`: `P * L * U = A` or `A[p, :] = L * U` | `LUOptions{no_check, threads}`: checked, 1 thread. |
| `ws.qr(a)` / `qr_with(a, opts)` | `QRFactor<'_, T>`: `A = Q * R` or `A[:, p] = Q * R` | `QROptions{pivot, threads}`: unpivoted, 1 thread. |
| `ws.lq(a)` / `lq_with(a, opts)` | `LQFactor<'_, T>`: `A = L * Q` | `LQOptions{threads}`: 1 thread. |
| `ws.eigen_sym(a)` / `eigen_sym_with(a, opts)` | `SymEigenFactor<'_, T>`: `A * V = V * diag(values)` | `EigenOptions{lower, threads}`: upper triangle, 1 thread. |
| `ws.eigen(a)` / `eigen_with(a, opts)` | `EigenFactor<T>`: complex `A * V = V * diag(values)` | `EigenOptions{threads}` (`lower` is unused). |
| `ws.svd(a)` / `svd_with(a, opts)` | `SVDFactor<'_, T>`: `A = U * diag(S) * Vt` | `SVDOptions{full, threads}`: thin factors, 1 thread. |
| `ws.eigvals_sym(a)`, `ws.eigvals(a)`, `ws.svdvals(a)` (and `_with`) | values only | Same options. |

All constructors accept any `AsMatrixRef<T>` (owned matrices, `&Matrix`, or
`MatrixView`). Cholesky and LDLT require square input; complex inputs are
Hermitian. `NoCheck`/`no_check: true` returns a partial factor with
`success() == false` and the 1-based failing pivot in `info()` instead of an
error. With the default checked behavior, singular LU/LDLT pivots return
`Status::Singular` and non-positive Cholesky pivots return
`Status::NotPositiveDefinite`; both errors carry the pivot in `info`.

```rust
use jabr::Matrix;

let spd = Matrix::from_slice(&[4.0, 1.0, 0.0, 1.0, 4.0, 1.0, 0.0, 1.0, 4.0], 3, 3)?;
let chol = ws.cholesky(&spd)?;
println!("det = {}, L[0,0] = {}", chol.det()?, chol.l().at(0, 0)); // det = 56
let rhs = [1.0, 2.0, 3.0];
let x = chol.solve_vec(&rhs)?;
let rec = chol.reconstruct()?;
assert!((rec.at(1, 1) - 4.0).abs() < 1e-12);
```

## Factors and accessors

| Factor | Common methods | Factor-specific methods |
|---|---|---|
| `CholeskyFactor<'a, T>` | `success()`, `info()`, `shape()`, `solve`, `solve_vec`, `reconstruct`, `det` | `factors()`, `l()`, `u()` (`L^H`). |
| `LDLTFactor<'a, T>` | `success`, `info`, `shape`, `solve`, `solve_vec`, `reconstruct`, `det` | `l()` (unit lower), `d()`, `p()` (0-based permutation), `block2()`, `hermitian()`. |
| `LUFactor<'a, T>` | `success`, `info`, `shape`, `solve`, `solve_vec`, `reconstruct`, `det` | `factors()`, `l()`, `u()`, `p()` (0-based row permutation), `ipiv()` (0-based row swaps). |
| `QRFactor<'a, T>` | `success`, `info`, `shape`, `solve`, `solve_vec`, `reconstruct`, `det` | `factors()`, `q()`, `q_full()`, `r()`, `tau()`, `p()` (0-based column permutation), `pivoted()`. |
| `LQFactor<'a, T>` | `success`, `info`, `shape`, `solve`, `solve_vec`, `reconstruct`, `det` | `factors()`, `l()`, `q()`, `qr() -> &QRFactor<'a, T>`. |
| `SymEigenFactor<'a, T>` | `success`, `info`, `reconstruct` | `values() -> Vec<T::Real>` (ascending), `vectors() -> Matrix<T>` (orthonormal columns). |
| `EigenFactor<T>` | `success`, `info`, `reconstruct` (complex; needs libjabr built with `T::Complex`, e.g. `c64` for `f64`) | `values() -> Vec<T::Complex>`, `vectors() -> Matrix<T::Complex>`. |
| `SVDFactor<'a, T>` | `success`, `info`, `shape`, `reconstruct` | `u()`, `s() -> Vec<T::Real>` (descending), `vt()`, `v()`, `full()`. |

- `shape()` returns `(n, n)` for Cholesky and LDLT, `(m, n)` for LU, QR and LQ.
- `factors()` returns a copy of the compact factor buffer where available.
- `l()`, `u()`, `d()`, `q()`, `q_full()` and `r()` return row-major `Matrix<T>`
  copies with implicit structure materialized. `q()` is the reduced factor
  (`m × min(m, n)`) and `q_full()` is the full `m × m` orthogonal matrix.
- `p()` entries are **0-based**: for LU `A[p[i], :] ≈ L*U`, for LDLT
  `A[p, p] ≈ L*D*L^H` and for pivoted QR `A[:, p] ≈ Q*R`. `block2()` marks
  each 2×2 Bunch–Kaufman pivot block.

## Solves

`F.solve(&b)` accepts a `&Matrix<T>` right-hand side and returns an allocated
`Matrix<T>`; `F.solve_vec(&b)` accepts a slice and returns `Vec<T>`. They do not
modify the factor or the caller's right-hand side.

| Factor | Right-hand side shape | Notes |
|---|---|---|
| Cholesky | `n` rows / length `n` | Solves `L*L^H X = B`. |
| LDLT | `n` rows / length `n` | Handles 1×1 and 2×2 pivot blocks; solves the permuted system. |
| LU | `n` rows / length `n` | Requires a square factor; rectangular LU factors can be inspected or reconstructed. |
| QR | `m` rows / length `m` | Requires `m >= n`; gives the least-squares solution for tall/square factors. |
| LQ | `m` rows / length `m` | Requires `m <= n`; gives the minimum-norm solution for wide/square factors. |

```rust
let b = [1.0, 2.0, 3.0];
let x = chol.solve_vec(&b)?;
let matrix_rhs = Matrix::from_slice(&[1.0, 0.0, 0.0, 1.0, 0.0, 0.0], 3, 2)?;
let multi = chol.solve(&matrix_rhs)?; // two right-hand sides
assert_eq!(multi.shape(), (3, 2));
```

Dimension mismatches return `Error` with `Status::DimensionMismatch`; a
non-square factor returns that error for `det()` and `LUFactor::solve*()`.
QR/LQ solve on the wrong side of square (`m < n` for QR, `m > n` for LQ) also
returns `DimensionMismatch`.

## Reconstruction and determinants

- `reconstruct()` materializes the original matrix, undoing permutations for
  LDLT, LU and pivoted QR.
- `det()` returns the determinant for square factors, including pivot parity
  and Householder reflector signs for QR/LQ and the squared diagonal product
  for Cholesky. Rectangular factors return `Status::DimensionMismatch`.
- `success()` is `info() == 0`. With `no_check: true`, inspect `info()` and
  `success()` before using the partial factor for solves.

```rust
let rec = chol.reconstruct()?;
assert!((rec.at(1, 1) - 4.0).abs() < 1e-12);
assert!((chol.det()? - 56.0).abs() < 1e-10);
```

## Partial factors and errors

```rust
let singular = Matrix::from_slice(&[1.0, 2.0, 2.0, 4.0], 2, 2)?;
let err = ws.lu(&singular).unwrap_err();
assert!(err.is_singular());
assert_eq!(err.info, 2); // 1-based pivot

let partial = ws.lu_with(&singular, jabr::LUOptions { no_check: true, ..Default::default() })?;
assert!(!partial.success());
assert_eq!(partial.info(), 2);
```

`is_singular()` and `is_not_positive_definite()` classify checked errors; see
[Operations and BLAS](operations.md#errors-and-status-codes) for the full
status table. Factors borrow the workspace, so the workspace must outlive them
and they cannot be moved out of that scope while still borrowed.

## Choosing a factorization

| Need | Use |
|---|---|
| Symmetric/Hermitian positive-definite system | `cholesky` (fastest, requires positive definiteness). |
| General square system, determinant or inverse | `lu` (partial pivoting). |
| Symmetric indefinite system | `ldlt` (Bunch–Kaufman) or `ldlt_with(..., LDLTOptions { unpivoted: true, ..Default::default() })`. |
| Tall/square least-squares or orthogonal factor | `qr` (optionally `pivot: true`). |
| Wide/square minimum-norm system | `lq`. |

For array-returning counterparts that use a fresh default workspace and return
`(Q, R)`, `(P, L, U)`, etc., see the [NumPy-style API](numpy.md#factorizations).

## Eigenvalues and singular values

Rust matrices carry no symmetry, so the solver is chosen by the method:
`eigen_sym` reads one triangle (upper by default, `EigenOptions{lower: true}`
for the lower one) as a symmetric/Hermitian matrix and returns real ascending
eigenvalues with orthonormal eigenvectors; `eigen` is the general solver and
returns `T::Complex` eigenvalues and eigenvectors (`Complex64` for `f64`
input). `svd` returns thin factors unless `SVDOptions{full: true}`.

```rust
let s = Matrix::from_slice(&[2.0, 1.0, 1.0, 2.0], 2, 2)?;
let e = ws.eigen_sym(&s)?;
println!("{:?}", e.values()); // [1.0, 3.0]

let r = Matrix::from_slice(&[0.0, -1.0, 1.0, 0.0], 2, 2)?;
let g = ws.eigen(&r)?; // values ±1i as Complex64

let b = Matrix::from_slice(&[3.0, 0.0, 4.0, 5.0, 0.0, 0.0], 3, 2)?;
let f = ws.svd(&b)?;
println!("{:?}", f.s()); // [6.708..., 2.236...]
let back = f.reconstruct()?;
```

An iteration that does not converge returns `Status::NoConvergence`.

## Sparse factorizations

`ws.sparse_cholesky`, `ws.sparse_ldlt`, `ws.sparse_lu` and `ws.sparse_qr`
factor a `SparseMatrix<T>` (alias `SparseCsc<T>`) once into an opaque native
handle and then solve any number of right-hand sides. `T` is `f32`, `f64`,
`Complex32` or `Complex64`, as built into `libjabr`.

**Input.** `SparseMatrix::from_csc(rows, cols, colptr, rowval, values)` takes
ownership of 0-based CSC vectors without copying them (`from_csc_slices`
copies borrowed slices explicitly): `colptr` has `cols + 1` entries starting at
0 and ending at `values.len()`, and every row index is in `0..rows`. Row
indices must be strictly ascending within each column: unsorted or duplicate
rows return `Status::InvalidArgument` naming `SparseMatrix::canonicalize`.
`SparseMatrix::canonicalize(rows, cols, &colptr, &rowval, &values)` returns a
new canonical matrix (each column sorted, duplicate rows summed) from borrowed
arrays. `SparseMatrix::from_triplets(rows, cols, &[(row, col, value)])` accepts
entries in any order and also sums duplicates. The fields are private, so a
`SparseMatrix` is always valid.

| Method | Factorization | Input |
|---|---|---|
| `ws.sparse_cholesky(&a)` / `sparse_cholesky_with(&a, SparseCholeskyOptions { no_check })` | `A = L * L^H` | square Hermitian positive definite; reads only the lower triangle (diagonal included), so the full matrix or its lower triangle may be passed; upper-triangle-only storage returns `Status::InvalidArgument` |
| `ws.sparse_ldlt(&a)` | `A = L * D * L^H`, unpivoted | square symmetric/Hermitian, lower triangle as for Cholesky; no 2x2 or symmetric pivoting, so a zero pivot returns `Status::Singular` even for a nonsingular indefinite matrix |
| `ws.sparse_lu(&a)` | `A = P * L * U` | square, partial pivoting |
| `ws.sparse_qr(&a)` | Householder QR | `rows >= cols`; tall systems are solved in the least-squares sense (not rank revealing) |

Each factor owns its handle (dropping it frees the native factor) and has
`solve_vec(&[T])`, `solve(&Matrix<T>)` (column by column), `success()`,
`info()` and `shape()`. Failures return `Error` with `Status::NotPositiveDefinite`,
`Status::Singular`, `Status::DimensionMismatch` or `Status::InvalidArgument`;
NaN or Inf values return `Status::InvalidArgument`.
With `no_check: true`, Cholesky replaces non-positive pivots instead of
failing: `info()` is the 1-based column of the first such pivot and `success()`
is false; such a factor does not represent `A` and its solves are meaningless.

```rust
use jabr::{SparseCholeskyOptions, SparseMatrix, Workspace};

let ws = Workspace::<f64>::new(1)?;
// Lower triangle of [[4, 1, 0], [1, 4, 1], [0, 1, 4]], 0-based CSC.
let a = SparseMatrix::from_csc(
    3,
    3,
    vec![0, 2, 4, 5],
    vec![0, 1, 1, 2, 2],
    vec![4.0, 1.0, 4.0, 1.0, 4.0],
)?;
let x = ws.sparse_cholesky(&a)?.solve_vec(&[1.0, 2.0, 3.0])?; // [0.1786, 0.2857, 0.6786]

let t = SparseMatrix::from_triplets(
    4,
    2,
    &[(0, 0, 1.0), (1, 0, 1.0), (2, 0, 1.0), (3, 0, 1.0), (1, 1, 1.0), (2, 1, 2.0), (3, 1, 3.0)],
)?;
let ls = ws.sparse_qr(&t)?.solve_vec(&[1.0, 2.0, 2.0, 4.0])?; // least squares: [0.9, 0.9]

let d = SparseMatrix::from_csc(2, 2, vec![0, 1, 2], vec![0, 1], vec![1.0, -1.0])?;
let u = ws.sparse_cholesky_with(&d, SparseCholeskyOptions { no_check: true })?;
assert_eq!((u.info(), u.success()), (2, false));
```
