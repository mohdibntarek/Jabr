# NumPy-style API

Package-level free functions provide a NumPy-style counterpart to the
`Workspace` methods and factor objects. They call the same libjabr kernels and
use a **shared default workspace per scalar type**; use an explicit
`Workspace[T]` when you need to control thread counts or lifetime. All
functions are generic over `T Scalar` (`float32`, `float64`, `complex64`,
`complex128`).

NumPy conventions follow the Go surface: indices and permutations are
**0-based**, array results are row-major `*Matrix[T]`, and vectors are slices
`[]T`. Because Go has no operator overloading, functions are named
explicitly (`MatMul`, `Solve`, ...). There is no `array` object wrapper: a
matrix is always `*Matrix[T]`, and a vector is a `[]T`.

## Array creation

| Function | Meaning |
|---|---|
| `Zeros[T](rows, cols)` | Row-major zero matrix (`numpy.zeros`). |
| `Ones[T](rows, cols)` | Row-major matrix of ones (`numpy.ones`). |
| `Eye[T](n)` | `n × n` identity matrix (`numpy.eye`). |
| `Array[T](data, rows, cols)` | Copy a flat slice into a row-major matrix (`numpy.array`); returns an error when `len(data) != rows*cols`. |

`NewMatrixFromSlice`, `RowMajor`, `ColMajor` and `IdentityMatrix` from the
[matrices guide](matrices.md) are also available.

## Products, inner products and reductions

| Function | Meaning |
|---|---|
| `MatMul(a, b)` | Matrix product `a * b` (`numpy.matmul` for 2-D matrices). |
| `MatMulVec(a, x)` | Matrix-vector product `a * x`. |
| `MatMulRowVec(x, a)` | Row-vector times matrix `x * a`. |
| `Dot(a, b)` | Alias for `MatMul` for two matrices (`numpy.dot` 2-D case). |
| `DotVec(x, y)` | Unconjugated vector dot product `sum(x[k]*y[k])` (`numpy.dot` 1-D case). |
| `Vdot(x, y)` | Conjugated dot product `sum(conj(x[k])*y[k])` (`numpy.vdot`). |
| `Outer(x, y)` | Outer product `x * y^T` (`numpy.outer`), returned as a matrix. |
| `Norm(x)` | Euclidean vector 2-norm via Zig `nrm2` (`numpy.linalg.norm` on a vector). |
| `MatrixNorm(a)` | Frobenius norm of a matrix. |
| `Trace(a)` | Sum of the diagonal of a square matrix (`numpy.trace`). |

`MatrixNorm` flattens the logical matrix in row-major order before computing
the norm, so padded leading dimensions and column-major storage are handled
correctly. `Trace` returns `StatusDimensionMismatch` for a rectangular matrix.
`MatMulVec` requires `a.Cols == len(x)`; `MatMulRowVec` requires
`a.Rows == len(x)`.

```go
A, _ := jabr.Array([]float64{1, 2, 3, 4, 5, 6}, 2, 3) // 2x3
B, _ := jabr.Array([]float64{1, 0, 0, 1, 1, 1}, 3, 2) // 3x2
C, _ := jabr.MatMul(A, B)
v := []float64{1, 1, 1}
Av, _ := jabr.MatMulVec(A, v)
dot, _ := jabr.DotVec(v, v)
nrm, _ := jabr.Norm(v)
fmt.Println(C.At(0, 0), Av[0], dot, nrm) // 4 6 3 1.732...
```

## Factorizations

| Function | Result |
|---|---|
| `Solve(a, b)` | Solve `a * X = b` for a matrix right-hand side via LU (`numpy.linalg.solve`). |
| `SolveVec(a, b)` | Solve `a * x = b` for a vector right-hand side (`numpy.linalg.solve`). |
| `Inv(a)` | Inverse of a square matrix via LU (`numpy.linalg.inv`). |
| `Det(a)` | Determinant via LU (`numpy.linalg.det`). |
| `SlogDet(a)` | `(sign, log|det|)` via LU (`numpy.linalg.slogdet`); a singular matrix returns `sign = 0`, `logabs = -Inf`. |
| `Cholesky(a)` | Lower Cholesky factor `L` (`numpy.linalg.cholesky`), not a factor object. |
| `QR(a)` | Reduced `(Q, R)` (`numpy.linalg.qr`). |
| `QRPivoted(a)` | `(Q, R, p)` with 0-based column permutation `p`. |
| `LU(a)` | `(P, L, U)` with `P * L * U == a` and `P` a dense permutation matrix. |
| `LQ(a)` | `(L, Q)` with `a == L * Q`. |
| `LDLT(a)` | `(L, D, p)` with `a[p, p] == L * D * L^H` and 0-based `p`. |
| `Eig(a)` | `(w, v)` with `[]complex128` eigenvalues and `*Matrix[complex128]` unit-norm eigenvectors (`numpy.linalg.eig`). |
| `Eigvals(a)` | Complex eigenvalues only. |
| `Eigh(a)` | `(w, v)` with real ascending `w` and orthonormal `v`, reading the lower triangle (`numpy.linalg.eigh`, `UPLO="L"`). |
| `Eigvalsh(a)` | Real ascending eigenvalues only (lower triangle). |
| `SVD(a, fullMatrices)` | `(U, S, Vt)` with descending `S` (`numpy.linalg.svd`); thin when `fullMatrices` is false. |
| `SVDVals(a)` | Singular values only. |
| `Cond(a)` | 2-norm condition number `S[0]/S[k-1]` (`+Inf` when the smallest singular value is exactly zero). |
| `MatrixRank(a, tol)` | Singular values above `tol`; a negative `tol` selects `S[0]*max(m, n)*eps`. |
| `Pinv(a, rcond)` | Moore–Penrose pseudo-inverse via the thin SVD; a negative `rcond` selects NumPy's default `1e-15`. |
| `SolveTriangular(a, b, opts)` | Solve a triangular system for a vector right-hand side via TRSM. |
| `SolveTriangularMat(a, b, opts)` | Solve a triangular system for a matrix right-hand side via TRSM. |

`SolveTriangularOptions` has `Lower`, `Op`, `Unit` and `Threads` fields. The
zero value reads the upper triangle as non-unit and uses one thread; `Lower`
selects the lower triangle. The coefficient matrix must be square and the
right-hand side must have matching length/rows.

```go
A, _ := jabr.Array([]float64{4, 1, 1, 3}, 2, 2)
b := []float64{1, 2}
x, _ := jabr.SolveVec(A, b)
det, _ := jabr.Det(A)
L, _ := jabr.Cholesky(A)
Q, R, _ := jabr.QR(A)
P, Llu, U, _ := jabr.LU(A)
sign, logabs, _ := jabr.SlogDet(A)
fmt.Println(x, det, L.At(0, 0), Q.At(0, 0), R.At(0, 0))
fmt.Println(P.At(0, 0), Llu.At(0, 0), U.At(0, 0), sign, logabs)

// Triangular solve: lower-triangular coefficient matrix, matrix RHS.
T, _ := jabr.Array([]float64{2, 0, 1, 4}, 2, 2)
B, _ := jabr.Array([]float64{2, 4, 5, 6}, 2, 2)
X, _ := jabr.SolveTriangularMat(T, B, &jabr.SolveTriangularOptions{Lower: true})
fmt.Println(X.At(0, 0)) // 1

w, V, _ := jabr.Eigh(A)               // real ascending eigenvalues
lambda, _ := jabr.Eigvals(A)          // complex eigenvalues
U2, S, Vt, _ := jabr.SVD(A, false)    // thin SVD
kappa, _ := jabr.Cond(A)
Ap, _ := jabr.Pinv(A, -1)
fmt.Println(w, V.Rows, lambda, U2.Rows, S, Vt.Cols, kappa, Ap.At(0, 0))
```

These convenience functions create or reuse the shared default workspace and
always use the default checked behavior (`LU` returns an error on a singular
matrix rather than a partial factor). For options such as unpivoted LDLT,
pivoted QR, workspace/thread control or partial factors, call the corresponding
`Workspace` constructor from the [factorizations guide](factorizations.md).

## Julia `LinearAlgebra`-style vs NumPy-style

Both styles share the same `Matrix[T]` type and kernels:

| Operation | Workspace (Julia `LinearAlgebra`-style) | NumPy-style free function |
|---|---|---|
| Product | `ws.Mul(a, b)` | `jabr.MatMul(a, b)` (alias `Dot` for matrices) |
| Matrix solve | `ws.Solve(a, b)` | `jabr.Solve(a, b)` |
| Vector solve | `ws.SolveVec(a, b)` | `jabr.SolveVec(a, b)` |
| Cholesky | `ws.Cholesky(a)` returns `*CholeskyFactor[T]` | `jabr.Cholesky(a)` returns `L` |
| LU | `ws.LU(a)` returns `*LUFactor[T]` | `jabr.LU(a)` returns `(P, L, U)` |
| QR | `ws.QR(a)` returns `*QRFactor[T]` | `jabr.QR(a)` returns `(Q, R)` |
| LDLT | `ws.LDLT(a)` returns `*LDLTFactor[T]` | `jabr.LDLT(a)` returns `(L, D, p)` |
| LQ | `ws.LQ(a)` returns `*LQFactor[T]` | `jabr.LQ(a)` returns `(L, Q)` |
| Eigen | `ws.Eigen(a)` / `ws.EigenSym(a)` return factor objects | `jabr.Eig(a)` / `jabr.Eigh(a)` return `(w, v)` |
| SVD | `ws.SVD(a)` returns a thin `*SVDFactor[T]` | `jabr.SVD(a, true)` returns full `(U, S, Vt)` |
| Dot | `ws.Dot(x, y)` (unconjugated) | `jabr.DotVec(x, y)` (unconjugated); `jabr.Vdot` conjugates |
| Norm | `ws.Nrm2(x)`, `ws.Norm(x)` | `jabr.Norm(x)`, `jabr.MatrixNorm(a)` |
| Threads/lifetime | Choose `Workspace[T]` and options | Shared per-type default workspace; use `Workspace` for control |

## Scope and limits

Jabr implements dense linear algebra: matrices, BLAS levels 1–3, dense
Cholesky/LDLT/LU/QR/LQ, symmetric/Hermitian and general eigendecompositions,
the SVD, solves, norms and basic array creation. `MatrixNorm` is the Frobenius
norm; the spectral norm is `SVDVals(a)[0]`. There are no Schur, generalized
eigenvalue or QR-rank kernels. Structured
and packed inputs are available through the explicit BLAS methods and the C
ABI rather than through NumPy-style wrapper objects.

## Errors

All functions return errors as `*jabr.Error` (or `error`) with the same status
codes as the workspace API. Check `jabr.IsSingular(err)` and
`jabr.IsNotPositiveDefinite(err)` or `jabr.IsNoConvergence(err)`, and inspect `err.Info` for the 1-based
failing pivot. See [Operations and BLAS](operations.md#errors-and-status-codes)
for the complete status table.
