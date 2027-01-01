# Jabr Swift bindings

Swift Package Manager bindings to **Jabr's Zig implementation** (`libjabr`),
with a Julia `LinearAlgebra`-style workspace/factor API and a NumPy-style
static API. A small C shim (`CJabrShim`) loads `libjabr` at runtime with
`dlopen` and exposes Swift-friendly f64 wrappers; the Swift loader builds the
native library with Zig automatically when needed.

The high-level Swift API is double precision (`f64`); all scalar types remain
available through the C ABI in `native/include/jabr.h`.

## Requirements and quick start

- Swift 5.9+ (SwiftPM; macOS 13+ platform declared in `Package.swift`)
- No Zig install needed: the first build downloads the pinned Zig release
  (once, into the user cache, SHA-256 checked); `JABR_ZIG` uses your own
  Zig 0.17+, and `JABR_ZIG_DOWNLOAD=0` the `zig` on `PATH`
- Git 2.29+ to clone the repository (SHA-256 object format)

From the repository root:

```sh
swift test --package-path swift
swift run --package-path swift JabrUsage
```

Use the package from another Swift package with
`.package(path: "/path/to/Jabr/swift")` and depend on product `"Jabr"`.
Set `JABR_LIB=/path/to/libjabr.dylib` (or a directory containing it) to use a
prebuilt library.

## Automatic Zig build and environment controls

`Sources/Jabr/Library.swift` locates `libjabr` on first use:

1. `JABR_LIB` selects an explicit shared library file or directory.
2. Otherwise `native/zig-out/lib/libjabr.{dylib,so,dll}` is reused when it is
   current relative to `native/build.zig`, `native/include/jabr.h` and
   `native/src/**/*.zig`; with explicit `JABR_TYPES`, Zig's `libjabr.types`
   record must match. The `native/` directory is `JABR_NATIVE_DIR` or the
   repository's `native/` next to `swift/Sources/Jabr` (from the source
   location); the current directory and other parents are never searched.
3. Missing or stale libraries are built with
   `zig build lib -Dtypes=<types>` in `native/` using `JABR_ZIG` (default: the pinned Zig, downloaded once;
   `zig` on `PATH` with `JABR_ZIG_DOWNLOAD=0`). `JABR_TYPES` defaults to `all`.

Environment controls: `JABR_LIB`, `JABR_TYPES`, `JABR_ZIG`,
`JABR_NATIVE_DIR`, `JABR_AUTO_BUILD` and `JABR_REBUILD`. Platform filenames
are handled for macOS, Linux and Windows; native builds work on x86-64,
aarch64 and other Zig targets.

## API overview

- **`Matrix`** is a value-type dense row-major `Double` matrix:
  `Matrix(rows:cols:)`, `Matrix(_ rows: [[Double]])`,
  `Matrix(rows:cols:values:)`, `Matrix.zeros/ones/eye/array`, subscript
  `m[i, j]`, `transpose`, `adjoint`, `conjugate`, `norm()`, `trace()`.
- **`Workspace`** is a class (released with `deinit`) with `maxThreads` and
  throwing methods: BLAS levels 1–3 (`gemm`, `gemmt`, `rankk`, `symm`, `trmm`,
  `trsm`, `gemv`, `symv`, `trmv`, `trsv`, `ger`, `syr`, `syr2`, `dot`, `dotc`,
  `nrm2`, `asum`, `iamax`, `axpy`, `axpby`, `scal`, `copy`, `swap`, `rot`,
  `rotg`), plus LinearAlgebra-style `mul`, `cholesky`, `lu`, `qr`, `ldlt`,
  `lq`, `eigenSym`, `eigen`, `svd`, `eigvalsSym`, `eigvals`, `svdvals`,
  `solve`, `inv`, `det`, `solveTriangular`.
- **Factor structs** (`CholeskyFactor`, `LUFactor`, `QRFactor`, `LDLTFactor`,
  `LQFactor`) expose `L/U/Q/R/P/IPiv/tau/factors`, `solve(Matrix)` /
  `solve([Double])`, `reconstruct()`, `det()`, `success`. `SymEigenFactor`
  (`values`, `vectors`), `EigenFactor` (complex results as
  `valuesRe/valuesIm/vectorsRe/vectorsIm`) and `SVDFactor` (`U/S/Vt/V`)
  provide `reconstruct()`.
- **NumPy-style static API** (`NumPy`): `zeros`, `ones`, `eye`, `array`,
  `matmul`, `dot`, `vdot`, `outer`, `norm`, `trace`, `solve`, `inv`, `det`,
  `slogdet`, `cholesky`, `qr`, `qrPivoted`, `lu`, `lq`, `ldlt`, `eig`,
  `eigvals`, `eigh`, `eigvalsh`, `svd`, `svdvals`, `cond`, `matrixRank`,
  `pinv`, `solveTriangular`.
- **Library information** (`JabrInfo`): `load()`, `version()`, `isLoaded`,
  `hasType(_:)`, `availableTags()`, `scalarSize(_:)`, `scalarAlign(_:)`.

Errors throw `JabrError` with `message`, `status`, `info`, `isSingular`,
`isNotPositiveDefinite` and `isNoConvergence`.

## Full example

The complete example is `swift/examples/Usage.swift`; see `docs/swift.md` for
the embedded copy and API notes.

## License

This wrapper and Jabr are MIT-licensed (see [LICENSE](LICENSE)).
