# Operations and BLAS (C# / .NET)

- `Workspace` owns a libjabr workspace and implements `IDisposable`:
  `new Workspace(maxThreads)` (default hardware concurrency, at least 1),
  `MaxThreads`, `Close()`/`Dispose()`.
- Dense BLAS levels 1–3 are exposed as methods:
  - Level 3: `Gemm`, `Gemmt`, `Rankk`, `Symm`, `Trmm`, `Trsm`.
  - Level 2: `Gemv`, `Symv`, `Trmv`, `Trsv`, `Ger`, `Syr`, `Syr2`.
  - Level 1: `Dot`, `Dotc`, `Nrm2`, `Asum`, `Iamax`, `Axpy`, `Axpby`,
    `Scal`, `Copy`, `Swap`, `Rot`, `Rotg`.
- Options are default-valued parameters: `alpha`, `beta`, `Op.N/T/J/C`,
  triangle/side/unit flags and `threads`. A workspace serves one call at a
  time; use one per thread for concurrent calls.
- LinearAlgebra-style helpers live on `Workspace`: `Mul`, `Solve`, `Inv`,
  `Det`, `SolveTriangular` and the factorization constructors covered in the
  next page.

Next: [Dense factorizations](factorizations.md).
