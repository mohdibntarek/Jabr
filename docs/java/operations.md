# Operations and BLAS (Java / JVM)

- `Workspace` implements `AutoCloseable`: `new Workspace(maxThreads)` (0 or
  omitted uses available processors, clamped to at least 1), `maxThreads()`,
  `close()`.
- Dense BLAS levels 1–3 are exposed as methods:
  - Level 3: `gemm`, `gemmt`, `rankk`, `symm`, `trmm`, `trsm`.
  - Level 2: `gemv`, `symv`, `trmv`, `trsv`, `ger`, `syr`, `syr2`.
  - Level 1: `dot`, `dotc`, `nrm2`, `asum`, `iamax`, `axpy`, `axpby`, `scal`,
    `copy`, `swap`, `rot`, `rotg`.
- Options are default-valued parameters (`alpha`, `beta`, `Op.N/T/J/C`,
  triangle/side/unit flags, `threads`); `Op` is an enum. A workspace serves one
  call at a time; use one per thread for concurrent work.
- LinearAlgebra-style helpers live on `Workspace`: `mul`, `solve`, `inv`,
  `det`, `solveTriangular` and the factorization constructors covered in the
  next page.

Next: [Dense factorizations](factorizations.md).
