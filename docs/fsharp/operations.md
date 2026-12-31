# Operations and BLAS (F#)

## Workspace lifecycle

`Workspace` owns a libjabr workspace and implements `IDisposable`. Use
`use` to release native memory deterministically; `Workspace()` defaults to
one thread and `Workspace(maxThreads)` sets the limit. `MaxThreads` reports
it, and `Raw` exposes the complete C# workspace surface.

```fsharp
open Jabr
open Jabr.FSharp

use ws = new Workspace(2)
let a = LinearAlgebra.array [| [| 1.0; 2.0; 3.0 |]; [| 4.0; 5.0; 6.0 |] |]
let b = LinearAlgebra.array [| [| 1.0; 0.0 |]; [| 0.0; 1.0 |]; [| 1.0; 1.0 |] |]
let c = ws.Mul(a, b)
printfn "%O, threads = %d" c ws.MaxThreads
```

## LinearAlgebra-style helpers

Module `LinearAlgebra` provides free functions over a short-lived internal
workspace: `zeros`, `ones`, `eye`, `array`, `array2D`, `transpose`, `adjoint`,
`conjugate`, `mul`, `mulVec`, `solve`, `solveVec`, `inv`, `det`, `cholesky`,
`lu`, `qr`, `qrPivoted`, `ldlt`, `ldltUnpivoted`, `lq`, `solveTriangular`,
`solveTriangularVec`, `norm` and `trace`. Methods on `Workspace` mirror them:
`Mul`, `Solve`, `Inv`, `Det`, `Cholesky`, `Lu`, `Qr(a, pivot)`,
`Ldlt(a, unpivoted)`, `Lq` and `SolveTriangular`.

```fsharp
let spd = LinearAlgebra.array [| [| 4.0; 1.0; 0.0 |]; [| 1.0; 4.0; 1.0 |]; [| 0.0; 1.0; 4.0 |] |]
let x = LinearAlgebra.solveVec spd [| 1.0; 2.0; 3.0 |]
printfn "solve = %A, det = %g" x (LinearAlgebra.det spd)
```

## BLAS levels 1–3

`Workspace` exposes dense BLAS methods:

- **Level 3:** `Gemm`, `Gemmt`, `Rankk`, `Symm`, `Trmm`, `Trsm`.
- **Level 2:** `Gemv`, `Symv`, `Trmv`, `Trsv`, `Ger`, `Syr`, `Syr2`.
- **Level 1:** `Dot`, `Dotc`, `Nrm2`, `Asum`, `Iamax`, `Axpy`, `Axpby`, `Scal`,
  `Copy`, `Swap`, `Rot`, `Rotg`.

Options use `Jabr.Op.N`/`T`/`J`/`C`, boolean triangle/side/unit flags, and
explicit `threads` where applicable. `Workspace` is not thread-safe: use one
workspace per concurrent caller.

```fsharp
use ws = new Workspace(1)
let x = [| 1.0; 2.0; 3.0 |]
let y = [| 4.0; 5.0; 6.0 |]
let d = ws.Dot(x, y)
let n = ws.Nrm2(x)
let yy = Array.copy y
ws.Axpy(2.0, x, yy)
printfn "dot = %g, nrm2 = %g, axpy = %A" d n yy
```

## Errors

Dimension mismatches, invalid options and native status failures throw
`Jabr.JabrException` (or the underlying C# exception type) with `Status`,
`Info`, `IsSingular` and `IsNotPositiveDefinite`.

Next: [Dense factorizations](factorizations.md).

Next: [Factorizations](factorizations.md).
