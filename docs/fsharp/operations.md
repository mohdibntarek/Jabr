# Operations and BLAS (F#)

- `Workspace` owns a libjabr workspace and implements `IDisposable`:
  `MaxThreads`, `Mul`, `Solve`, `Inv`, `Det`, `Cholesky`, `Lu`, `Qr`, `Ldlt`,
  `Lq`, `SolveTriangular` and BLAS methods (`Gemm`, `Gemv`, `Trmm`, `Trsm`,
  `Dot`, `Dotc`, `Nrm2`, `Asum`, `Iamax`, `Axpy`, `Axpby`, `Scal`, `Copy`,
  `Swap`, `Rot`, `Rotg`). `Raw` exposes the complete C# workspace surface.
- Module `LinearAlgebra` provides free functions `mul`, `solve`, `solveVec`,
  `inv`, `det`, `cholesky`, `lu`, `qr`, `qrPivoted`, `ldlt`, `ldltUnpivoted`,
  `lq`, `solveTriangular`, `solveTriangularVec`, `norm`, `trace`.
