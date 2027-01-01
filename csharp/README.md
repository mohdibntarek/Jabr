# Jabr C#/.NET bindings

Safe .NET bindings to **Jabr's Zig implementation** (`libjabr`), with both a
Julia `LinearAlgebra`-style workspace/factor API and a NumPy-style static API.
The package targets .NET 8 (`net8.0`), uses P/Invoke (`NativeLibrary`) to call
the f64 C ABI, and builds `libjabr` with Zig automatically when needed.

The high-level .NET API is double precision (`f64`); the full C ABI (all
scalar types) remains available directly through `native/include/jabr.h`.

## Requirements and quick start

- .NET SDK 8.0+
- No Zig install needed: the first build downloads the pinned Zig release
  (once, into the user cache, SHA-256 checked); `JABR_ZIG` uses your own
  Zig 0.17+, and `JABR_ZIG_DOWNLOAD=0` the `zig` on `PATH`
- Git 2.29+ to clone the repository (SHA-256 object format)

From the repository root:

```sh
# Build the library + tests; libjabr is located/built automatically with Zig
dotnet build csharp/tests/Jabr.Tests.csproj
dotnet run --project csharp/tests/Jabr.Tests.csproj --no-build

# Run the example
dotnet run --project csharp/examples/Jabr.Example.csproj
```

`JABR_LIB=/path/to/libjabr.so` (or a directory containing it) selects a
prebuilt library. The project also works with `dotnet pack csharp/Jabr.csproj`.

## Automatic Zig build and environment controls

`Loader.cs` resolves the library on first use, mirroring the other language
wrappers:

1. `JABR_LIB` selects an explicit shared library file or directory.
2. Otherwise `native/zig-out/lib/libjabr.{so,dylib}` (`native/zig-out/bin/jabr.dll` on Windows) is reused when it is
   at least as new as `native/build.zig`, `native/include/jabr.h` and
   `native/src/**/*.zig`; if `JABR_TYPES` is explicit, Zig's `libjabr.types`
   record must match.
3. Missing or stale libraries are built with
   `zig build lib -Dtypes=<types>` in `native/` using `JABR_ZIG` (default: the pinned Zig, downloaded once;
   `zig` on `PATH` with `JABR_ZIG_DOWNLOAD=0`). `JABR_TYPES` defaults to `all`, matching `native/build.zig`.

Environment controls: `JABR_LIB`, `JABR_TYPES`, `JABR_ZIG`,
`JABR_NATIVE_DIR`, `JABR_AUTO_BUILD` (`0`/`false` disables the automatic
build), and `JABR_REBUILD` (`1`/`true` forces a rebuild). Native builds work
on x86-64, aarch64 and other Zig targets; library filenames are selected for
Linux, macOS and Windows.

## API overview

- **`Matrix`** is a dense row-major `double` matrix: `new Matrix(rows, cols)`,
  `new Matrix(double[][])`, `new Matrix(double[,])`, `Matrix.Zeros/Ones/Eye/Array`,
  indexer `m[i, j]`, `Rows`, `Cols`, `Transpose()`, `Adjoint()`, `Conjugate()`,
  `Norm()`, `Trace()`.
- **`Workspace`** owns a libjabr workspace (`IDisposable`/`using`):
  `MaxThreads`, BLAS levels 1–3 (`Gemm`, `Gemmt`, `Rankk`, `Symm`, `Trmm`,
  `Trsm`, `Gemv`, `Symv`, `Trmv`, `Trsv`, `Ger`, `Syr`, `Syr2`, `Dot`, `Dotc`,
  `Nrm2`, `Asum`, `Iamax`, `Axpy`, `Axpby`, `Scal`, `Copy`, `Swap`, `Rot`,
  `Rotg`), and LinearAlgebra-style helpers `Mul`, `Cholesky`, `Lu`, `Qr`,
  `Ldlt`, `Lq`, `EigenSym`, `Eigen`, `Svd`, `EigvalsSym`, `Eigvals`,
  `Svdvals`, `Solve`, `Inv`, `Det`, `SolveTriangular`.
- **Factor objects** (`CholeskyFactor`, `LUFactor`, `QRFactor`, `LDLTFactor`,
  `LQFactor`) expose `L/U/Q/R/P/IPiv/Factors`, `Solve(Matrix)`/`Solve(double[])`,
  `Reconstruct()`, `Det()`, `Success`, `Info`. `qr(a, pivot: true)` and
  `ldlt(a, unpivoted: true)` select optional variants. `SymEigenFactor`
  (`Values`, `Vectors`), `EigenFactor` (`System.Numerics.Complex` results) and
  `SVDFactor` (`U/S/Vt/V`) provide `Reconstruct()`.
- **Sparse direct factorizations** (`f64`, 0-based CSC): `SparseMatrix`
  (`ColPtr()`, `RowVal()`, `NzVal()`, `FromTriplets`, `FromDense`, `ToDense`)
  and `IDisposable` factor classes `SparseCholeskyFactor`, `SparseLDLTFactor`,
  `SparseLUFactor`, `SparseQRFactor`. Each supports repeated `Solve(double[])`,
  `Solve(Matrix)` and `Solve(double[,])`, exposes `Success`, `Info`, `Rows`,
  `Cols`, and frees its native handle deterministically via `Dispose()`/`Close()`.
  `Workspace` also provides `SparseCholesky`, `SparseLdlt`, `SparseLu` and
  `SparseQr` convenience methods. Sparse Cholesky and LDLT read only the lower
  triangle (diagonal included); strictly-upper entries are ignored.
- **NumPy-style static API** (`NumPy`): `Zeros`, `Ones`, `Eye`, `Array`,
  `Matmul`, `Dot`, `Vdot`, `Outer`, `Norm`, `Trace`, `Solve`, `Inv`, `Det`,
  `Slogdet`, `Cholesky`, `Qr`, `QrPivoted`, `Lu`, `Lq`, `Ldlt`, `Eig`,
  `Eigvals`, `Eigh`, `Eigvalsh`, `Svd`, `Svdvals`, `Cond`, `MatrixRank`,
  `Pinv`, `SolveTriangular`.
- **Library information** (`JabrInfo`): `Load()`, `Version`, `HasType(tag)`,
  `AvailableTags()`, `ScalarSize(tag)`, `ScalarAlign(tag)`.

Errors throw `JabrException` with `Status`, `Info`, `IsSingular`,
`IsNotPositiveDefinite` and `IsNoConvergence`. The C ABI status codes run from
`0` (OK) through `7` (no convergence).

## Full example

The complete example is `csharp/examples/Program.cs`; see `docs/csharp.md` for
the embedded copy and API notes.

## License

This wrapper and Jabr are MIT-licensed (see [LICENSE](LICENSE)).
