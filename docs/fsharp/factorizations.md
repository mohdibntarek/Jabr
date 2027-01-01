# Dense and sparse factorizations (F#)

`Workspace` constructors return F# factor wrappers with Julia-style
accessors, solves, reconstruction and determinants. All pivots and
permutations are **0-based**.

## Entry points

- `ws.Cholesky(a)` / `LinearAlgebra.cholesky(a)` → `CholeskyFactor`.
- `ws.Lu(a)` / `LinearAlgebra.lu(a)` → `LUFactor` (partial pivoting).
- `ws.Qr(a, pivot)` / `LinearAlgebra.qr(a)` / `LinearAlgebra.qrPivoted(a)` →
  `QRFactor`; `pivot = true` enables column pivoting.
- `ws.Ldlt(a, unpivoted)` / `LinearAlgebra.ldlt(a)` or
  `LinearAlgebra.ldltUnpivoted(a)` → `LDLTFactor`.
- `ws.Lq(a)` / `LinearAlgebra.lq(a)` → `LQFactor`.
- `ws.EigenSym(a, lower)` / `LinearAlgebra.eigenSym(a)` (upper triangle) →
  `SymEigenFactor` with real ascending eigenvalues.
- `ws.Eigen(a)` / `LinearAlgebra.eigen(a)` → `EigenFactor` with
  `System.Numerics.Complex` eigenvalues and eigenvectors.
- `ws.Svd(a, full)` / `LinearAlgebra.svd(a)` (thin) or
  `LinearAlgebra.svdFull(a)` → `SVDFactor`.
- Values only: `ws.EigvalsSym(a, lower)` / `LinearAlgebra.eigvalsSym`,
  `ws.Eigvals(a)` / `LinearAlgebra.eigvals`, `ws.Svdvals(a)` /
  `LinearAlgebra.svdvals`.

## Factor objects

| Type | Accessors and methods |
|---|---|
| `CholeskyFactor` | `L()`, `U()`, `Factors()`, `Solve(Matrix)`, `Solve(double[])`, `Reconstruct()`, `Det()`, `Success`, `Info` |
| `LUFactor` | `L()`, `U()`, `P()`, `IPiv()`, `Factors()`, `Solve(...)`, `Reconstruct()`, `Det()`, `Success`, `Info` |
| `QRFactor` | `Q()`, `QFull()`, `R()`, `P()`, `Tau()`, `Factors()`, `Pivoted`, `Solve(...)`, `Reconstruct()`, `Det()` |
| `LDLTFactor` | `L()`, `D()`, `P()`, `Block2()`, `Hermitian`, `Solve(...)`, `Reconstruct()`, `Det()` |
| `LQFactor` | `L()`, `Q()`, `Factors()`, `Qr`, `Solve(...)`, `Reconstruct()`, `Det()` |
| `SymEigenFactor` | `Values()` (ascending `double[]`), `Vectors()` (orthonormal columns), `Hermitian`, `Reconstruct()` |
| `EigenFactor` | `Values()` (`Complex[]`), `Vectors()` (`Complex[,]`, unit-norm columns), `Hermitian`, `Reconstruct()` (`Complex[,]`) |
| `SVDFactor` | `U()`, `S()` (descending `double[]`), `Vt()`, `V()`, `Full`, `Reconstruct()` |

```fsharp
open Jabr.FSharp

let a = LinearAlgebra.array [| [| 1.0; 0.0 |]; [| 1.0; 1.0 |]; [| 1.0; 2.0 |]; [| 1.0; 3.0 |] |]
let spd = LinearAlgebra.array [| [| 4.0; 1.0; 0.0 |]; [| 1.0; 4.0; 1.0 |]; [| 0.0; 1.0; 4.0 |] |]
use ws = new Workspace(2)

let chol = ws.Cholesky(spd)
printfn "Cholesky success=%b det=%g" chol.Success (chol.Det())
let x = chol.Solve([| 1.0; 2.0; 3.0 |])
printfn "solve=%A, reconstruct=%O" x (chol.Reconstruct())

let qr = ws.Qr(a, true)
printfn "Q=%dx%d pivoted=%b" qr.Q().Rows (qr.Q().Cols) qr.Pivoted
let lu = ws.Lu(spd)
printfn "P=%A" (lu.P())
let ldlt = ws.Ldlt(spd, false)
printfn "LDLT detached=%b" (ldlt.Success)

let eig = ws.EigenSym(spd, false)
printfn "eigenvalues=%A" (eig.Values())
let svd = LinearAlgebra.svd a
printfn "singular values=%A, Vt=%dx%d" (svd.S()) (svd.Vt().Rows) (svd.Vt().Cols)
```

## Solving, reconstruction and determinants

`ws.Solve(a, b)` and `LinearAlgebra.solve` use LU with partial pivoting and
throw `JabrException` on dimension errors or singular matrices. Factor
`Solve` overloads accept a `Matrix` or `double[]` right-hand side.
`Reconstruct()` rebuilds the original matrix (respecting pivoting for `P`),
and `Det()` returns the determinant. Check `Success`/`Info` on factors when
you need to inspect a failed factorization instead of catching an exception.
Eigen input must be square (status 2), and a non-converging eigen or SVD
iteration throws with `IsNoConvergence` (status 7). Conjugate pairs of a real
input are adjacent with the positive imaginary part first. With
`k = min(m, n)`, the thin SVD has `U` of size `m × k` and `Vt` of size
`k × n`.

## Sparse factorizations

`LinearAlgebra.sparseCholesky`, `sparseCholeskyCheck`, `sparseLdlt`,
`sparseLu` and `sparseQr` (also `ws.SparseCholesky(a[, check])`,
`ws.SparseLdlt(a)`, `ws.SparseLu(a)`, `ws.SparseQr(a)`) factor a
double-precision `SparseMatrix` once into an opaque native handle and then
solve any number of right-hand sides.

**Input.** `SparseMatrix(rows, cols, colPtr, rowVal, nzVal)` wraps 0-based CSC
arrays without copying them: `unativeint[]` indices (`0un`, the C ABI's
`size_t`) and `double[]` values, kept unmodified while the matrix is used.
`colPtr` has `cols + 1` entries starting at 0 and ending at `nzVal.Length`,
and every row index is in `[0, rows)`. Row indices must be strictly ascending
within each column: unsorted or duplicate rows throw `JabrException`
(status 4) naming `SparseMatrix.Canonicalize`, which takes `int[]` indices and
returns a new canonical matrix (each column sorted, duplicate rows summed).
`SparseMatrix.FromTriplets(rows, cols, rowIdx, colIdx, values)` accepts entries
in any order and also sums duplicates; `SparseMatrix.FromDense(a)` keeps the
nonzeros of a `Matrix`.

| Call | Factorization | Input |
|---|---|---|
| `sparseCholesky a` / `sparseCholeskyCheck a check` | `A = L Lᵀ` | square symmetric positive definite; reads only the lower triangle (diagonal included), so the full matrix or its lower triangle may be passed; upper-triangle-only storage throws (status 4) |
| `sparseLdlt a` | `A = L D Lᵀ`, unpivoted | square symmetric, lower triangle as for Cholesky; no 2×2 or symmetric pivoting, so a zero pivot throws with `IsSingular` even for a nonsingular indefinite matrix |
| `sparseLu a` | `A = P L U` | square, partial pivoting |
| `sparseQr a` | Householder QR | `Rows >= Cols`; tall systems are solved in the least-squares sense (not rank revealing) |

Factors implement `IDisposable` (`use`, `Dispose()` or `Close()`; a finalizer
frees unclosed handles) and solving a disposed factor throws.
`Solve(double[])`, `Solve(Matrix)` and `Solve(double[,])` (column by column)
support repeated solves; `Success`, `Info`, `Rows` and `Cols` describe the
factor. Failures throw `Jabr.JabrException` (status 4 for invalid input,
including NaN or Inf values). Solves and `Dispose()` are serialized per factor.
With `check = false`, Cholesky
replaces non-positive pivots instead of failing: `Info` is the 1-based column
of the first such pivot and `Success` is `false`; such a factor does not
represent `A` and its solves are meaningless.

```fsharp
open Jabr.FSharp

// Lower triangle of [[4, 1, 0], [1, 4, 1], [0, 1, 4]], 0-based CSC.
let a = SparseMatrix(3, 3, [| 0un; 2un; 4un; 5un |], [| 0un; 1un; 1un; 2un; 2un |], [| 4.0; 1.0; 4.0; 1.0; 4.0 |])
use chol = LinearAlgebra.sparseCholesky a
printfn "%A" (chol.Solve([| 1.0; 2.0; 3.0 |])) // [|0.1786; 0.2857; 0.6786|]

let t = SparseMatrix(4, 2, [| 0un; 4un; 7un |], [| 0un; 1un; 2un; 3un; 1un; 2un; 3un |], [| 1.0; 1.0; 1.0; 1.0; 1.0; 2.0; 3.0 |])
use qr = LinearAlgebra.sparseQr t
printfn "%A" (qr.Solve([| 1.0; 2.0; 2.0; 4.0 |])) // least squares: [|0.9; 0.9|]

let d = SparseMatrix(2, 2, [| 0un; 1un; 2un |], [| 0un; 1un |], [| 1.0; -1.0 |])
use u = LinearAlgebra.sparseCholeskyCheck d false
printfn "%d %b" u.Info u.Success // 2 false
```

Next: [NumPy-style API](numpy.md).
