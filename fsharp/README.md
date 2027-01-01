# Jabr F# bindings

Idiomatic F# bindings to **Jabr's Zig implementation** (`libjabr`) over the
.NET 8 C# wrapper. `Jabr.FSharp` provides a native F# `Matrix` type with Julia
`LinearAlgebra`-style operators (`+`, `-`, unary `-`, `*`, scalar `*`/`/`,
`.T`, `.H`), `Workspace` and factor wrappers, plus a module-level
`LinearAlgebra` API and a `NumPy` API for NumPy-style names.

The high-level F# API uses `double` (`f64`); other scalar types remain
available through the C# binding and the C ABI in `native/include/jabr.h`.

## Requirements and quick start

- **.NET SDK 8.0+** (includes F#)
- No Zig install needed: the first build downloads the pinned Zig release
  (once, into the user cache, SHA-256 checked); `JABR_ZIG` uses your own
  Zig 0.17+, and `JABR_ZIG_DOWNLOAD=0` the `zig` on `PATH`
- **Git 2.29+** to clone the repository (SHA-256 object format)

From the repository root:

```sh
dotnet build fsharp/Jabr.FSharp.fsproj
dotnet run --project fsharp/tests/Jabr.Tests.fsproj
dotnet run --project fsharp/examples/Jabr.Example.fsproj
```

`JABR_LIB=/path/to/libjabr.so` (or a directory containing it) selects a
prebuilt library. F# projects reference `fsharp/Jabr.FSharp.fsproj` (or the
`Jabr.FSharp` assembly produced by `dotnet pack`).

## Automatic Zig build and environment controls

The F# project references `csharp/Jabr.csproj`, so the C# `Loader` locates and
builds `libjabr` automatically: `JABR_LIB` first; otherwise
`native/zig-out/lib/libjabr.*` when current; otherwise
`zig build lib -Dtypes=<types>` with `JABR_ZIG`. `JABR_TYPES` defaults to
`all`.

Environment controls: `JABR_LIB`, `JABR_TYPES`, `JABR_ZIG`,
`JABR_NATIVE_DIR`, `JABR_AUTO_BUILD` and `JABR_REBUILD`. See the
[.NET binding README](../csharp/README.md) for details.

## API overview

- **`Matrix`**: wraps the dense row-major `Jabr.Matrix`; constructors
  `Matrix(rows, cols)`, `Matrix(rows: double[][])`, `Matrix(values: double[,])`,
  factories `Zeros`, `Ones`, `Eye`, `OfRows`, `OfArray2D`, `FromFlat`, indexer
  `m.[i, j]`, `Rows`, `Cols`, `Size`, `Flat`, `ToFlat`, `ToArray`, `ToRows`,
  `Clone`, `Transpose`, `Adjoint`, `Conjugate`, `T`, `H`, `Norm`, `Trace`,
  and operators `+`, `-`, unary `-`, `*` (matrix, vector, scalar), `/`.
- **`Workspace`**: owns a libjabr workspace and implements `IDisposable`:
  `MaxThreads`, `Mul`, `Solve`, `Inv`, `Det`, `Cholesky`, `Lu`, `Qr(a,
  pivot)`, `Ldlt(a, unpivoted)`, `Lq`, `EigenSym(a, lower)`, `Eigen`,
  `Svd(a, full)`, `EigvalsSym`, `Eigvals`, `Svdvals`, `SolveTriangular`, BLAS
  methods (`Gemm`,
  `Gemv`, `Trmm`, `Trsm`, level 1 `Dot`, `Dotc`, `Nrm2`, `Asum`, `Iamax`,
  `Axpy`, `Axpby`, `Scal`, `Copy`, `Swap`, `Rot`, `Rotg`), plus `Raw` for the
  complete C# workspace surface.
- **Factors** (`CholeskyFactor`, `LUFactor`, `QRFactor`, `LDLTFactor`,
  `LQFactor`): `L`, `U`, `Q`, `QFull`, `R`, `P`, `IPiv`, `Tau`, `D`, `Block2`,
  `Factors`, `Solve(Matrix)` / `Solve(double[])`, `Reconstruct`, `Det`,
  `Success`, `Info`. `SymEigenFactor` (`Values`, `Vectors`), `EigenFactor`
  (`System.Numerics.Complex` results) and `SVDFactor` (`U`, `S`, `Vt`, `V`)
  provide `Reconstruct`.
- **Sparse direct factorizations** (`double`, 0-based CSC): `SparseMatrix`
  wraps `Jabr.SparseMatrix` (`ColPtr()`, `RowVal()`, `NzVal()`, `FromTriplets`,
  `FromDense`, `ToDense`), and `SparseCholeskyFactor`, `SparseLDLTFactor`,
  `SparseLUFactor`, `SparseQRFactor` wrap the corresponding `IDisposable`
  .NET factors with repeated `Solve(Matrix)`, `Solve(double[])`,
  `Solve(double[,])`, `Success`, `Info`, `Dispose()` and `Close()`.
  `Workspace` provides `SparseCholesky`, `SparseLdlt`, `SparseLu` and
  `SparseQr`. Sparse Cholesky and LDLT read only the lower triangle
  (diagonal included); strictly-upper entries are ignored.
- **`LinearAlgebra` module**: free functions `zeros`, `ones`, `eye`, `array`,
  `array2D`, `transpose`, `adjoint`, `conjugate`, `mul`, `mulVec`, `solve`,
  `solveVec`, `inv`, `det`, `cholesky`, `lu`, `qr`, `qrPivoted`, `ldlt`,
  `ldltUnpivoted`, `lq`, `sparseCholesky`, `sparseCholeskyCheck`,
  `sparseLdlt`, `sparseLu`, `sparseQr`, `eigenSym`, `eigen`, `eigvals`,
  `eigvalsSym`, `svd`, `svdFull`, `svdvals`, `solveTriangular`,
  `solveTriangularVec`, `norm`, `trace`.
- **`NumPy` module**: `zeros`, `ones`, `eye`, `array`, `array2D`, `matmul`,
  `matmulVec`, `dotMat`, `dot`, `vdot`, `outer`, `normVec`, `normMat`, `trace`,
  `solve`, `solveVec`, `inv`, `det`, `slogdet`, `cholesky`, `choleskyUpper`,
  `qr`, `qrPivoted`, `lu`, `lq`, `ldlt`, `eig`, `eigvals`, `eigh`, `eigvalsh`,
  `svd`, `svdThin`, `svdvals`, `cond`, `matrixRank`, `pinv`,
  `solveTriangular`, `solveTriangularVec`.
- **`JabrInfo` module**: `load`, `libraryPath`, `version`, `hasType`,
  `availableTags`, `scalarSize`, `scalarAlign`.

Errors propagate as `Jabr.JabrException` (with `Status`, `Info`,
`IsSingular`, `IsNotPositiveDefinite`, `IsNoConvergence`).

## Full example

The complete example is `fsharp/examples/Program.fs`; see
`docs/fsharp/examples.md` for the embedded copy.

## License

This wrapper and Jabr are MIT-licensed (see [LICENSE](LICENSE)).
