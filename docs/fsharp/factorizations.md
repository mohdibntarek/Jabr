# Dense factorizations (F#)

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

Next: [NumPy-style API](numpy.md).

Next: [Numpy](numpy.md).
