# Dense and sparse factorizations

The Go wrapper exposes dense Cholesky, LDLT (Bunch–Kaufman pivoted or
unpivoted), LU (partial pivoting), QR (optional column pivoting) and LQ
factorizations, plus symmetric/Hermitian and general eigendecompositions and
the singular value decomposition. Constructors and factor methods follow the Julia
Julia `LinearAlgebra` model: factorization objects own or copy their factor data,
expose accessors, and provide allocating solves, reconstruction and
determinants. All returned factor matrices are row-major copies unless noted.

## Entry points

| Constructor | Factor | Options (defaults) |
|---|---|---|
| `ws.Cholesky(A)` / `CholeskyWith(A, opts)` | `CholeskyFactor[T]`: `A = L*L^H` | `CholeskyOptions{Lower, NoCheck, Threads}`: upper triangle, checked, 1 thread. |
| `ws.LDLT(A)` / `LDLTWith(A, opts)` | `LDLTFactor[T]`: `A = P^T*L*D*L^H*P` | `LDLTOptions{Lower, Unpivoted, NoCheck, Threads}`: upper, Bunch–Kaufman, checked, 1 thread. |
| `ws.LU(A)` / `LUWith(A, opts)` | `LUFactor[T]`: `P*L*U = A` or `A[p, :] = L*U` | `LUOptions{NoCheck, Threads}`: checked, 1 thread. |
| `ws.QR(A)` / `QRWith(A, opts)` | `QRFactor[T]`: `A = Q*R` or `A[:, p] = Q*R` | `QROptions{Pivot, Threads}`: unpivoted, 1 thread. |
| `ws.LQ(A)` / `LQWith(A, opts)` | `LQFactor[T]`: `A = L*Q` | `LQOptions{Threads}`: 1 thread. |
| `ws.EigenSym(A)` / `EigenSymWith(A, opts)` | `SymEigenFactor[T]`: `A = V*diag(w)*V^H` | `EigenOptions{Lower, Threads}`: upper triangle, 1 thread. |
| `ws.Eigen(A)` / `EigenWith(A, threads)` | `EigenFactor` (complex128): `A = V*diag(w)*inv(V)` | 1 thread. |
| `ws.SVD(A)` / `SVDWith(A, opts)` | `SVDFactor[T]`: `A = U*diag(S)*Vt` | `SVDOptions{Full, Threads}`: thin, 1 thread. |

`NoCheck: true` returns the partial factor with `Success() == false` and the
1-based failing pivot in `Info()` instead of returning an error. With the
default checked behavior, singular LU/LDLT pivots return `StatusSingular` and
non-positive Cholesky pivots return `StatusNotPositiveDefinite`; both errors
carry the 1-based pivot in `Info`.

Inputs must be square for Cholesky and LDLT. Complex Cholesky and LDLT are
always Hermitian. Triangular `A` is read from its upper triangle by default;
set `Lower: true` to read the lower triangle. The matrix is not modified.

```go
ws, _ := jabr.NewWorkspaceDefault[float64]()
defer ws.Close()

SPD, _ := jabr.NewMatrixFromSlice([]float64{
    4, 1, 0,
    1, 4, 1,
    0, 1, 4,
}, 3, 3)

F, err := ws.Cholesky(SPD)
if err != nil {
    panic(err)
}
det, err := F.Det()
if err != nil {
    panic(err)
}
fmt.Println("det:", det) // 56
fmt.Println("L[0,0]:", F.L().At(0, 0))
```

## Factors and accessors

| Factor | Common methods | Factor-specific methods |
|---|---|---|
| `CholeskyFactor[T]` | `Success() bool`, `Info() int`, `Shape() (int, int)`, `Solve`, `SolveVec`, `Reconstruct`, `Det` | `Factors() *Matrix[T]`, `L()`, `U()` (`L^H`). |
| `LDLTFactor[T]` | `Success`, `Info`, `Shape`, `Solve`, `SolveVec`, `Reconstruct`, `Det` | `L()` (unit lower), `D()`, `P()` (0-based permutation), `Block2() []bool`, `Hermitian() bool`. |
| `LUFactor[T]` | `Success`, `Info`, `Shape`, `Solve`, `SolveVec`, `Reconstruct`, `Det` | `Factors()`, `L()`, `U()`, `P()` (0-based row permutation), `IPiv()` (0-based row swaps). |
| `QRFactor[T]` | `Success`, `Info`, `Shape`, `Solve`, `SolveVec`, `Reconstruct`, `Det` | `Factors()`, `Q()`, `QFull()`, `R()`, `Tau()`, `P()` (0-based column permutation), `Pivoted() bool`. |
| `LQFactor[T]` | `Success`, `Info`, `Shape`, `Solve`, `SolveVec`, `Reconstruct`, `Det` | `Factors()`, `L()`, `Q()`, `QR() *QRFactor[T]`. |
| `SymEigenFactor[T]` | `Reconstruct` | `Values() []float64` (ascending), `Vectors() *Matrix[T]`, `Hermitian()` (`true`). |
| `EigenFactor` | `Reconstruct` (`*Matrix[complex128]`) | `Values() []complex128`, `Vectors() *Matrix[complex128]`, `Hermitian()` (`false`). |
| `SVDFactor[T]` | `Reconstruct` | `U()`, `S() []float64` (descending), `Vt()`, `V()`, `Full()`. |

- `Shape()` returns `(n, n)` for Cholesky and LDLT, `(m, n)` for LU, QR and
  LQ.
- `Factors()` returns a copy of the compact factor buffer where available.
- `L()` and `U()` return copies with the implicit unit diagonal and zeros
  filled in; `Q()`/`QFull()` apply the saved Householder reflectors. Use
  `Q()` for the reduced `Q` (`m × min(m, n)`) and `QFull()` for the full
  `m × m` orthogonal matrix.
- `P()` entries are **0-based**: for LU `A[p[i], :] ≈ L*U`, for LDLT
  `A[p, p] ≈ L*D*L^H`, and for pivoted QR `A[:, p] ≈ Q*R`. `Block2()` marks
  the start of each 2×2 Bunch–Kaufman pivot block.

## Solves

`Solve(b *Matrix[T])` accepts a matrix right-hand side and returns an
allocated solution matrix. `SolveVec(b []T)` accepts a vector and returns a
new slice. The factor and workspace are not mutated.

| Factor | Right-hand side shape | Notes |
|---|---|---|
| Cholesky | `n` rows / length `n` | Solves `L*L^H X = B`. |
| LDLT | `n` rows / length `n` | Handles 1×1 and 2×2 pivot blocks. |
| LU | `n` rows / length `n` | Requires a square factor; rectangular LU factors can still be inspected or reconstructed. |
| QR | `m` rows / length `m` | Requires `m >= n`; gives the least-squares solution for tall or square factors. |
| LQ | `m` rows / length `m` | Requires `m <= n`; gives the minimum-norm solution for wide or square factors. |

```go
rhs := []float64{1, 2, 3}
x, err := F.SolveVec(rhs)
if err != nil {
    panic(err)
}
fmt.Println(x) // A \ rhs

B, _ := jabr.NewMatrixFromSlice([]float64{1, 0, 0, 1, 0, 0}, 3, 2)
X, err := F.Solve(B) // two right-hand sides solved together
if err != nil {
    panic(err)
}
fmt.Println(X.Shape()) // 3, 2
```

Dimension mismatches return `*jabr.Error` with `StatusDimensionMismatch`; a
non-square factor returns that error for `Det()` and `LUFactor.Solve*()`.
Cholesky/LDLT/QR/LQ solves work on the factor copy and do not modify the
caller's right-hand side.

## Reconstruction and determinants

- `Reconstruct()` materializes the original matrix, undoing permutations for
  LDLT, LU and pivoted QR. It returns a row-major `Matrix[T]`.
- `Det()` returns the determinant for square factors. It accounts for
  pivoting parity (LU/LDLT/QR) and Householder reflector signs (QR/LQ).
  Rectangular factors return `StatusDimensionMismatch`.
- `Success()` is `Info() == 0`. With `NoCheck: true`, inspect `Info()` and
  `Success()` before using the partial factor for solves.

```go
rec, err := F.Reconstruct()
if err != nil {
    panic(err)
}
fmt.Println(rec.At(1, 1)) // 4

det, err := F.Det()
if err != nil {
    panic(err)
}
fmt.Println(det) // 56
```

## Eigen and singular value decompositions

Real-valued spectral results use `float64` and complex ones use `complex128`
for every `T`. Single-precision results are widened, which is lossless; this
matches `Nrm2` and the other real-valued reductions. Each `EigenFactor`
eigenvector column has unit 2-norm, and the conjugate pairs of a real input
are adjacent with the positive imaginary part first. `EigenFactor.Reconstruct`
solves with a `complex128` workspace, so libjabr must include `c64`. With
`k = min(m, n)`, the thin SVD has `U` of size `m × k` and `Vt` of size
`k × n`; `SVDOptions{Full: true}` makes them `m × m` and `n × n`.

The values-only `ws.EigvalsSym(A, opts)`, `ws.Eigvals(A)` and `ws.SVDVals(A)`
skip the vectors. Non-square eigen input returns `StatusDimensionMismatch`,
and an iteration that fails to converge returns `StatusNoConvergence`
(`jabr.IsNoConvergence(err)`).

```go
S, _ := jabr.NewMatrixFromSlice([]float64{2, 1, 0, 1, 3, 1, 0, 1, 4}, 3, 3)
eig, err := ws.EigenSym(S)
if err != nil {
    panic(err)
}
fmt.Println(eig.Values(), eig.Vectors().At(0, 0))

rot, _ := jabr.NewMatrixFromSlice([]float64{0, -1, 1, 0}, 2, 2)
gen, _ := ws.Eigen(rot)
fmt.Println(gen.Values()) // [(0+1i) (0-1i)]

A, _ := jabr.NewMatrixFromSlice([]float64{3, 2, 2, 2, 3, -2}, 2, 3)
svd, _ := ws.SVD(A)
fmt.Println(svd.S()) // [5 3]
```

## Partial factors and errors

```go
singular, _ := jabr.NewMatrixFromSlice([]float64{1, 2, 2, 4}, 2, 2)
bad, err := ws.LU(singular)
if err != nil {
    panic(err) // *jabr.Error with StatusSingular and Info = 2
}
_ = bad
```

With `LUOptions{NoCheck: true}` (or `NoCheck: true` for Cholesky/LDLT), the
factorization returns a factor with `Success() == false` and `Info()` set to
the 1-based bad pivot. `jabr.IsSingular(err)` and
`jabr.IsNotPositiveDefinite(err)` classify the checked errors; see
[Operations and BLAS](operations.md#errors-and-status-codes) for the full
status table.

## Choosing a factorization

| Need | Use |
|---|---|
| Symmetric/Hermitian positive-definite system | `Cholesky` (fastest, requires positive definiteness). |
| General square system or determinant/inverse | `LU` (partial pivoting). |
| Symmetric indefinite system | `LDLT` (Bunch–Kaufman) or `LDLTWith(..., LDLTOptions{Unpivoted: true})` without pivoting. |
| Tall/square least-squares or orthogonal factor | `QR` (optionally `Pivot: true`). |
| Wide/square minimum-norm system | `LQ`. |
| Eigenvalues of a symmetric/Hermitian matrix | `EigenSym` (real, ascending). |
| Eigenvalues of a general square matrix | `Eigen` (complex). |
| Singular values, rank, pseudo-inverse or condition number | `SVD`/`SVDVals`, or `jabr.MatrixRank`/`Pinv`/`Cond`. |

For the array-returning counterparts that build a temporary default workspace
and return `(Q, R)`, `(P, L, U)`, etc., see the
[NumPy-style API](numpy.md#factorizations).

## Sparse factorizations

`ws.SparseCholesky`, `ws.SparseLDLT`, `ws.SparseLU` and `ws.SparseQR` factor a
`*SparseCSC[T]` once into an opaque native handle and then solve any number of
right-hand sides. `T` is any `Scalar` built into `libjabr`.

**Input.** `NewSparseCSC(rows, cols, colPtr, rowVal, values)` validates
0-based CSC slices and wraps them without copying (Go's `int` has the size of
C's `size_t`, so libjabr reads the caller's slices directly; keep them
unmodified while the matrix is used): `colPtr` has `cols+1` entries starting
at 0 and ending at `len(values)`, and every row index is in `[0, rows)`. Row
indices must be strictly ascending within each column: unsorted or duplicate
rows return a `StatusInvalidArgument` error naming `CanonicalizeCSC`.
`CanonicalizeCSC(rows, cols, colPtr, rowVal, values)` returns a new canonical
`SparseCSC` (each column sorted, duplicate rows summed) and never modifies its
inputs. `NewSparseCSCFromTriplets(rows, cols, []SparseTriplet[T])` builds from
`(Row, Col, Value)` entries in any order and also sums duplicates. The factor
methods revalidate the struct, which has exported fields.

| Method | Factorization | Input |
|---|---|---|
| `ws.SparseCholesky(A)` / `SparseCholeskyWith(A, SparseCholeskyOptions{NoCheck})` | `A = L*L^H` | square Hermitian positive definite; reads only the lower triangle (diagonal included), so the full matrix or its lower triangle may be passed; upper-triangle-only storage returns `StatusInvalidArgument` |
| `ws.SparseLDLT(A)` | `A = L*D*L^H`, unpivoted | square symmetric/Hermitian, lower triangle as for Cholesky; no 2x2 or symmetric pivoting, so a zero pivot returns `StatusSingular` even for a nonsingular indefinite matrix |
| `ws.SparseLU(A)` | `A = P*L*U` | square, partial pivoting |
| `ws.SparseQR(A)` | Householder QR | `Rows >= Cols`; tall systems are solved in the least-squares sense (not rank revealing) |

Each factor has `SolveVec([]T)`, `Solve(*Matrix[T])` (column by column),
`Success()`, `Info()`, `Shape()` and `Close()` (alias `Free()`). There is no
finalizer: call `Close()` to release the native handle (closing twice is
harmless), and solving a closed factor returns `ClosedFactorError`. Failures return `*Error` values
(`IsNotPositiveDefinite`, `IsSingular`, `StatusDimensionMismatch`,
`StatusInvalidArgument`); NaN or Inf values return `StatusInvalidArgument`.
With `NoCheck: true`, Cholesky replaces non-positive
pivots instead of failing: `Info()` is the 1-based column of the first such
pivot and `Success()` is false; such a factor does not represent `A` and its
solves are meaningless.

```go
ws, _ := jabr.NewWorkspaceDefault[float64]()
defer ws.Close()

// Lower triangle of [[4, 1, 0], [1, 4, 1], [0, 1, 4]], 0-based CSC.
A, _ := jabr.NewSparseCSC(3, 3, []int{0, 2, 4, 5}, []int{0, 1, 1, 2, 2},
	[]float64{4, 1, 4, 1, 4})
chol, _ := ws.SparseCholesky(A)
x, _ := chol.SolveVec([]float64{1, 2, 3}) // [0.1786 0.2857 0.6786]
chol.Close()

T, _ := jabr.NewSparseCSC(4, 2, []int{0, 4, 7}, []int{0, 1, 2, 3, 1, 2, 3},
	[]float64{1, 1, 1, 1, 1, 2, 3})
qr, _ := ws.SparseQR(T)
ls, _ := qr.SolveVec([]float64{1, 2, 2, 4}) // least squares: [0.9 0.9]
qr.Close()

D, _ := jabr.NewSparseCSC(2, 2, []int{0, 1, 2}, []int{0, 1}, []float64{1, -1})
u, _ := ws.SparseCholeskyWith(D, jabr.SparseCholeskyOptions{NoCheck: true})
fmt.Println(x, ls, u.Info(), u.Success()) // ... 2 false
u.Close()
```
