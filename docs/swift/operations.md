# Operations and BLAS (Swift)

- `Workspace` is a class released in `deinit`: `Workspace(maxThreads:)`
  defaults to active processors (at least 1); `maxThreads` reports the limit.
  A workspace serves one call at a time; use one per thread for concurrent
  work.
- Dense BLAS levels 1–3 are throwing methods:
  - Level 3: `gemm`, `gemmt`, `rankk`, `symm`, `trmm`, `trsm`.
  - Level 2: `gemv`, `symv`, `trmv`, `trsv`, `ger`, `syr`, `syr2`.
  - Level 1: `dot`, `dotc`, `nrm2`, `asum`, `iamax`, `axpy`, `axpby`, `scal`,
    `copy`, `swap`, `rot`, `rotg`.
- Options are default-valued arguments (`alpha`, `beta`, `Op.N/T/J/C`,
  triangle/side/unit flags, `threads`). LinearAlgebra-style helpers are `mul`,
  `solve`, `inv`, `det`, `solveTriangular` and the factorization constructors
  covered in the next page.
- The package uses the `CJabrShim` C target to load `libjabr` with `dlopen`
  and expose Swift-friendly f64 wrappers.

Next: [Dense factorizations](factorizations.md).
