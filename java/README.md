# Jabr Java/JVM bindings

Bindings to **Jabr's Zig implementation** (`libjabr`) for Java 22+ and other
JVM languages such as Kotlin. The wrapper uses the finalized Foreign Function
& Memory API (`java.lang.foreign`) to call the f64 C ABI, with both a Julia
`LinearAlgebra`-style workspace/factor API and a NumPy-style static API.

The high-level JVM API is double precision (`f64`); all scalar types remain
available through the C ABI in `native/include/jabr.h`.

## Requirements and quick start

- JDK 22+ (tested with JDK 25; Kotlin/JVM works with any Kotlin version that
  targets a JDK with the FFM API)
- No Zig install needed: the first build downloads the pinned Zig release
  (once, into the user cache, SHA-256 checked); `JABR_ZIG` uses your own
  Zig 0.17+, and `JABR_ZIG_DOWNLOAD=0` the `zig` on `PATH`
- Git 2.29+ to clone the repository (SHA-256 object format)

From the repository root:

```sh
mkdir -p java-build
javac --release 22 -d java-build $(find java/src java/examples -name '*.java')
java --enable-native-access=ALL-UNNAMED -cp java-build jabr.TestJabr
java --enable-native-access=ALL-UNNAMED -cp java-build jabr.examples.Usage
```

`JABR_LIB=/path/to/libjabr.so` (or a directory containing it) selects a
prebuilt library. Maven metadata is in `java/pom.xml`.

Kotlin/JVM uses the same classes (`import jabr.*`), for example:

```kotlin
val ws = Workspace(2)
val a = Matrix.array(arrayOf(doubleArrayOf(1.0, 2.0, 3.0), doubleArrayOf(4.0, 5.0, 6.0)))
val c = ws.mul(a, a.transpose())
ws.close()
```

## Automatic Zig build and environment controls

`Loader.java` locates `libjabr` on first use:

1. `JABR_LIB` selects an explicit shared library file or directory.
2. Otherwise `native/zig-out/lib/libjabr.{so,dylib}` (`native/zig-out/bin/jabr.dll` on Windows) is reused when it is
   current relative to `native/build.zig`, `native/include/jabr.h` and
   `native/src/**/*.zig`; with explicit `JABR_TYPES`, Zig's `libjabr.types`
   record must match.
3. Missing or stale libraries are built with
   `zig build lib -Dtypes=<types>` in `native/` using `JABR_ZIG` (default: the pinned Zig, downloaded once;
   `zig` on `PATH` with `JABR_ZIG_DOWNLOAD=0`). `JABR_TYPES` defaults to `all`.

Environment controls: `JABR_LIB`, `JABR_TYPES`, `JABR_ZIG`,
`JABR_NATIVE_DIR`, `JABR_AUTO_BUILD` (`0`/`false` disables auto-building) and
`JABR_REBUILD` (`1`/`true` forces a rebuild). Platform library filenames are
handled for Linux, macOS and Windows; native builds work on x86-64, aarch64
and other Zig targets. FFM is a restricted API, so pass
`--enable-native-access=ALL-UNNAMED` when running (or name the module in a
`module-info.java`).

## API overview

- **`Matrix`** is a dense row-major `double` matrix backed by native memory:
  `new Matrix(rows, cols)`, `new Matrix(double[][])`,
  `Matrix.zeros/ones/eye/array/fromFlat`, `get/set`, `rows()`, `cols()`,
  `transpose()`, `adjoint()`, `conjugate()`, `toArray()`, `toFlat()`, `norm()`,
  `trace()`.
- **`Workspace`** implements `AutoCloseable`: `maxThreads()`, BLAS levels 1–3
  (`gemm`, `gemmt`, `rankk`, `symm`, `trmm`, `trsm`, `gemv`, `symv`, `trmv`,
  `trsv`, `ger`, `syr`, `syr2`, `dot`, `dotc`, `nrm2`, `asum`, `iamax`,
  `axpy`, `axpby`, `scal`, `copy`, `swap`, `rot`, `rotg`), and
  LinearAlgebra-style helpers `mul`, `cholesky`, `lu`, `qr`, `ldlt`, `lq`,
  `eigenSym`, `eigen`, `svd`, `eigvalsSym`, `eigvals`, `svdvals`, `solve`,
  `inv`, `det`, `solveTriangular`.
- **Factor objects** (`CholeskyFactor`, `LUFactor`, `QRFactor`, `LDLTFactor`,
  `LQFactor`) expose `L/U/Q/R/P/IPiv/factors`, `solve(Matrix)` /
  `solve(double[])`, `reconstruct()`, `det()`, `success()`, `info()`.
  `qr(a, true)` and `ldlt(a, true)` select pivoted/unpivoted variants.
  `SymEigenFactor` (`values`, `vectors`), `EigenFactor` (complex results as
  `valuesRe/valuesIm/vectorsRe/vectorsIm`) and `SVDFactor` (`U/S/Vt/V`) each
  provide `reconstruct()`.
- **NumPy-style static API** (`NumPy`): `zeros`, `ones`, `eye`, `array`,
  `matmul`, `dot`, `vdot`, `outer`, `norm`, `trace`, `solve`, `inv`, `det`,
  `slogdet`, `cholesky`, `qr`, `qrPivoted`, `lu`, `lq`, `ldlt`, `eig`,
  `eigvals`, `eigh`, `eigvalsh`, `svd`, `svdvals`, `cond`, `matrixRank`,
  `pinv`, `solveTriangular`.
- **Library information** (`Jabr`): `load()`, `version()`, `libraryPath()`,
  `hasType(tag)`, `availableTags()`, `scalarSize(tag)`, `scalarAlign(tag)`.

Errors throw `JabrException` with `status`, `info`, `isSingular()`,
`isNotPositiveDefinite()` and `isNoConvergence()`.

## Full example

The complete example is `java/examples/jabr/examples/Usage.java`; see
`docs/java.md` for the embedded copy and API notes.

## License

This wrapper and Jabr are MIT-licensed (see [LICENSE](LICENSE)).
