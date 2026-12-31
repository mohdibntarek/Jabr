# Operations and BLAS (Swift)

## Workspace lifecycle

`Workspace` is a class released in `deinit`: `try Workspace(maxThreads: 2)`
creates one with a thread limit; `Workspace(maxThreads: 0)` (or the default)
uses active processors (at least 1). `maxThreads` reports the limit. A
workspace serves one call at a time; use one per thread for concurrent work.

```swift
import Jabr

let ws = try Workspace(maxThreads: 2)
let a = Matrix([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
let b = Matrix([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
let c = try ws.mul(a, b)
let x = try ws.solve(a.transpose, [1.0, 2.0, 3.0])
print(c, x, ws.maxThreads)
```

## LinearAlgebra-style helpers

`Workspace` provides `mul`, `solve(Matrix, Matrix)`, `solve(Matrix, [Double])`,
`inv`, `det`, `solveTriangular(..., lower:)`, and the factor constructors on
the next page. `solve` uses LU with partial pivoting. Throwing methods report
dimension and native errors as `JabrError`.

## Dense BLAS levels 1–3

- **Level 3:** `gemm`, `gemmt`, `rankk`, `symm`, `trmm`, `trsm`.
- **Level 2:** `gemv`, `symv`, `trmv`, `trsv`, `ger`, `syr`, `syr2`.
- **Level 1:** `dot`, `dotc`, `nrm2`, `asum`, `iamax`, `axpy`, `axpby`,
  `scal`, `copy`, `swap`, `rot`, `rotg`.

```swift
let x = [1.0, 2.0, 3.0]
let y = [4.0, 5.0, 6.0]
let d = try ws.dot(x, y)
let n = try ws.nrm2(x)
var yy = y
try ws.axpy(2.0, x, &yy)
print("dot=\(d) nrm2=\(n) axpy0=\(yy[0])")
```

Options are default-valued arguments: `alpha`, `beta`, `Op.N`/`T`/`J`/`C`,
triangle/side/unit flags and `threads`. The package uses the `CJabrShim` C
target to load `libjabr` with `dlopen` and expose Swift-friendly f64 wrappers.

## Errors

Invalid dimensions or native failures throw `JabrError`; inspect `status`,
`info`, `isSingular`, `isNotPositiveDefinite` and `isNoConvergence`.

Next: [Dense factorizations](factorizations.md).
