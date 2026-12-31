# NumPy-style API (F#)

Module `NumPy` provides NumPy-style free functions over the same C#/C ABI
kernels. Pivots and permutations are **0-based**.

## Creation

```fsharp
open Jabr.FSharp

let z = NumPy.zeros 2 3
let o = NumPy.ones 2 2
let id = NumPy.eye 3
let a = NumPy.array [| [| 1.0; 2.0; 3.0 |]; [| 4.0; 5.0; 6.0 |] |]
let b = NumPy.array2D (array2D [ [ 1.0; 2.0 ]; [ 3.0; 4.0 ] ])
```

## Products and reductions

- `NumPy.matmul a b` and `NumPy.matmulVec a x`
- `NumPy.dotMat a b`, `NumPy.dot x y` and `NumPy.vdot x y`
- `NumPy.outer x y`
- `NumPy.normVec x`, `NumPy.normMat a` and `NumPy.trace a`

## Linear algebra and factorizations

- `solve`, `solveVec`, `inv`, `det`, `slogdet` (returns a tuple
  `(sign, logabsdet)`)
- `cholesky`/`choleskyUpper`
- `qr` and `qrPivoted` (return tuples; the pivoted variant also returns the
  permutation)
- `lu` (returns `(P, L, U)`), `lq` (returns `(L, Q)`), `ldlt`
- `solveTriangular` and `solveTriangularVec` with an explicit `lower` flag
- `eig` (returns `(Complex[], Complex[,])`) and `eigvals`
- `eigh` (returns `(double[], Matrix)` with ascending eigenvalues from the
  lower triangle, like NumPy's `UPLO="L"`) and `eigvalsh`
- `svd` (returns full `(U, S, Vh)`), `svdThin` and `svdvals`
- `cond`, `matrixRank` and `pinv` (default NumPy tolerances)

```fsharp
let spd = NumPy.array [| [| 4.0; 1.0; 0.0 |]; [| 1.0; 4.0; 1.0 |]; [| 0.0; 1.0; 4.0 |] |]
let sign, logabs = NumPy.slogdet spd
let l = NumPy.cholesky spd
let q, r = NumPy.qr spd
let p, l2, u2 = NumPy.lu spd
let tri = NumPy.solveTriangularVec (NumPy.array [| [| 2.0; 0.0 |]; [| 1.0; 4.0 |] |]) [| 2.0; 5.0 |] true
printfn "slogdet=(%g, %g), L00=%g, tri=%A" sign logabs l.[0, 0] tri
let w, v = NumPy.eigh spd
let us, s, vh = NumPy.svdThin spd
printfn "w=%A, cond=%g, rank=%d" w (NumPy.cond spd) (NumPy.matrixRank spd)
```

## Library information

`JabrInfo` module: `load()`, `libraryPath()`, `version()`, `hasType(tag)`,
`availableTags()`, `scalarSize(tag)` and `scalarAlign(tag)`. The high-level
API is double precision; other scalar types are available through the C ABI.

Next: [Full example](examples.md).

Next: [Examples](examples.md).
