# NumPy-style API

Root-level free functions (also re-exported under `jabr::linalg`) provide a
NumPy-style counterpart to the `Workspace` methods and factor objects. They
call the same libjabr kernels and create a default `Workspace<T>` per call;
use an explicit `Workspace<T>` when calling repeatedly or when you want to
control thread counts and lifetime.

All functions are generic over `T: Scalar` (`f32`, `f64`, `Complex32`,
`Complex64`). Indices and permutations are **0-based**, matrix results are
row-major `Matrix<T>`, and vectors are `Vec<T>` / slices. Rust has no array
wrapper object: a matrix is always `Matrix<T>`.

## Array creation

| Function | Meaning |
|---|---|
| `zeros(rows, cols)` | Row-major zero matrix (`numpy.zeros`). |
| `ones(rows, cols)` | Row-major matrix of ones (`numpy.ones`). |
| `eye(n)` | `n × n` identity matrix (`numpy.eye`). |
| `array(data, rows, cols)` | Copy a slice into a row-major matrix (`numpy.array`); returns an error when `data.len() != rows * cols`. |

`Matrix::zeros`, `Matrix::from_vec`, `Matrix::from_slice` and
`Matrix::identity` from the [matrices guide](matrices.md) are also available.

## Products, inner products and reductions

| Function | Meaning |
|---|---|
| `matmul(a, b)` | Matrix product `a * b` (`numpy.matmul` for 2-D matrices). |
| `matmul_vec(a, x)` | Matrix-vector product `a * x`. |
| `matmul_row_vec(x, a)` | Row-vector times matrix `x * a`. |
| `dot(a, b)` | Alias for `matmul` for two matrices (`numpy.dot` 2-D case). |
| `dot_vec(x, y)` | Unconjugated vector dot product `sum(x[k]*y[k])` (`numpy.dot` 1-D case). |
| `inner(x, y)` | Alias for `dot_vec`. |
| `vdot(x, y)` | Conjugated dot product `sum(conj(x[k])*y[k])` (`numpy.vdot`). |
| `outer(x, y)` | Outer product `x * y^T` (`numpy.outer`), returned as a matrix. |
| `norm(x)` | Euclidean vector 2-norm via Zig `nrm2` (`numpy.linalg.norm` on a vector), returning `T::Real`. |
| `matrix_norm(a)` | Frobenius norm of a matrix; alias `frobenius_norm(a)`. |
| `trace(a)` | Sum of the diagonal of a square matrix (`numpy.trace`). |

`matrix_norm` uses the matrix's contiguous row-major storage, so padded views
are not involved; owned matrices are always tightly packed. `trace` returns
`Status::DimensionMismatch` for a rectangular matrix. `matmul_vec` requires
`a.cols() == x.len()`; `matmul_row_vec` requires `a.rows() == x.len()`.

```rust
let a = jabr::array(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)?;
let b = jabr::array(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3, 2)?;
let c = jabr::matmul(&a, &b)?;
let v = [1.0, 1.0, 1.0];
let av = jabr::matmul_vec(&a, &v)?;
let d = jabr::dot_vec(&v, &v)?;
let n = jabr::norm(&v)?;
assert_eq!((c.at(0, 0), av[0], d), (4.0, 6.0, 3.0));
assert!((n - 3.0_f64.sqrt()).abs() < 1e-12);
```

## Factorizations

| Function | Result |
|---|---|
| `solve(a, b)` | Solve `a * X = b` for a matrix right-hand side via LU (`numpy.linalg.solve`). |
| `solve_vec(a, b)` | Solve `a * x = b` for a vector right-hand side (`numpy.linalg.solve`). |
| `inv(a)` | Inverse of a square matrix via LU (`numpy.linalg.inv`). |
| `det(a)` | Determinant via LU (`numpy.linalg.det`). |
| `slogdet(a)` | `(sign, log|det|)` via LU (`numpy.linalg.slogdet`); a singular matrix returns `sign = 0`, `logabs = -Inf`. |
| `cholesky(a)` | Lower Cholesky factor `L` (`numpy.linalg.cholesky`), not a factor object. |
| `qr(a)` | Reduced `(Q, R)` (`numpy.linalg.qr`). |
| `qr_pivoted(a)` | `(Q, R, p)` with 0-based column permutation `p`. |
| `lu(a)` | `(P, L, U)` with `P * L * U == a` and `P` a dense permutation matrix. |
| `lq(a)` | `(L, Q)` with `a == L * Q`. |
| `ldlt(a)` | `(L, D, p)` with `a[p, p] == L * D * L^H` and 0-based `p`. |
| `eig(a)` / `eigvals(a)` | General eigenpairs `(w, v)` / eigenvalues, complex (`numpy.linalg.eig`). |
| `eigh(a)` / `eigvalsh(a)` | Symmetric/Hermitian eigenpairs / eigenvalues from the lower triangle: real ascending `w`, orthonormal `v` (`numpy.linalg.eigh`). |
| `svd(a)` / `svd_thin(a)` | `(U, S, Vh)`, full or thin (`numpy.linalg.svd` with `full_matrices=True`/`False`). |
| `svdvals(a)`, `spectral_norm(a)`, `cond(a)` | Descending singular values, largest singular value, and the 2-norm condition number (`+inf` when the smallest singular value is exactly zero). An empty matrix is an `InvalidArgument` error for `spectral_norm` and `cond`. |
| `matrix_rank(a, tol)`, `pinv(a, rcond)` | Numerical rank (singular values above `tol`; `None` uses NumPy's `S[0] * max(m, n) * eps`) and the Moore-Penrose pseudo-inverse from the thin SVD (`None` uses NumPy's `rcond = 1e-15`). |
| `solve_triangular(a, b, opts)` | Solve a triangular system for a vector right-hand side via TRSM. |
| `solve_triangular_mat(a, b, opts)` | Solve a triangular system for a matrix right-hand side via TRSM. |

`SolveTriangularOptions` has `lower: bool`, `op: Op`, `unit: bool` and
`threads: usize` fields and implements `Default`. The default reads the upper
triangle, applies `Op::N`, assumes a non-unit diagonal and uses one thread.
The coefficient matrix must be square and the right-hand side must have the
matching length or row count.

```rust
use jabr::{Op, SolveTriangularOptions};

let a = jabr::array(&[4.0, 1.0, 1.0, 3.0], 2, 2)?;
let b = [1.0, 2.0];
let x = jabr::solve_vec(&a, &b)?;
let det = jabr::det(&a)?;
let l = jabr::cholesky(&a)?;
let (q, r) = jabr::qr(&a)?;
let (p, llu, u) = jabr::lu(&a)?;
let (sign, logabs) = jabr::slogdet(&a)?;
let _ = (x, det, l, q, r, p, llu, u, sign, logabs);

let t = jabr::array(&[2.0, 0.0, 1.0, 4.0], 2, 2)?;
let rhs = [2.0, 5.0];
let sol = jabr::solve_triangular(
    &t,
    &rhs,
    SolveTriangularOptions { lower: true, ..Default::default() },
)?;
assert!((sol[0] - 1.0).abs() < 1e-12);
```

These convenience functions use a fresh default workspace per call and always
use the default checked behavior (LU returns an error on a singular matrix
rather than a partial factor). For options such as unpivoted LDLT, pivoted QR,
workspace/thread control or partial factors, call the corresponding
`Workspace` constructor from the [factorizations guide](factorizations.md).

## Julia `LinearAlgebra`-style vs NumPy-style

Both styles share the same `Matrix<T>` type and kernels:

| Operation | Workspace (Julia `LinearAlgebra`-style) | NumPy-style free function |
|---|---|---|
| Product | `ws.mul(a, b)` | `jabr::matmul(a, b)` (alias `dot` for matrices) |
| Matrix solve | `ws.solve(a, b)` | `jabr::solve(a, b)` |
| Vector solve | `ws.solve_vec(a, b)` | `jabr::solve_vec(a, b)` |
| Cholesky | `ws.cholesky(a)` returns `CholeskyFactor` | `jabr::cholesky(a)` returns `L` |
| LU | `ws.lu(a)` returns `LUFactor` | `jabr::lu(a)` returns `(P, L, U)` |
| QR | `ws.qr(a)` returns `QRFactor` | `jabr::qr(a)` returns `(Q, R)` |
| LDLT | `ws.ldlt(a)` returns `LDLTFactor` | `jabr::ldlt(a)` returns `(L, D, p)` |
| LQ | `ws.lq(a)` returns `LQFactor` | `jabr::lq(a)` returns `(L, Q)` |
| Eigen | `ws.eigen_sym(a)` / `ws.eigen(a)` return factors | `jabr::eigh(a)` / `jabr::eig(a)` return `(w, v)` |
| SVD | `ws.svd(a)` returns a thin `SVDFactor` | `jabr::svd(a)` returns full `(U, S, Vh)` |
| Dot | `ws.dotu(x, y)` (unconjugated), `ws.dotc(x, y)` (conjugated) | `jabr::dot_vec(x, y)` (unconjugated); `jabr::vdot(x, y)` conjugates |
| Norm | `ws.nrm2(x)`, `ws.norm(x)` | `jabr::norm(x)`, `jabr::matrix_norm(a)` |
| Threads/lifetime | Choose `Workspace<T>` and options | Fresh default workspace per call; use `Workspace` for control |

## Scope and limits

Jabr implements dense linear algebra: matrices, BLAS levels 1–3, dense
Cholesky/LDLT/LU/QR/LQ, eigen and SVD, solves, norms and basic array
creation. There are no Schur or generalized eigenvalue kernels. Structured
and packed inputs are available through the explicit BLAS methods and the C
ABI rather than through NumPy-style wrapper objects.

## Errors

All functions return `Result<_, Error>` with the same status codes as the
workspace API. Check `err.is_singular()`, `err.is_not_positive_definite()` and
`err.is_no_convergence()`,
and inspect `err.info` for the 1-based failing pivot. See
[Operations and BLAS](operations.md#errors-and-status-codes) for the complete
status table.
