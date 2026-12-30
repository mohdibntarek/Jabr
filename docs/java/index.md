# Java / Kotlin / JVM bindings

Java / JVM bindings to **Jabr's Zig implementation** (`libjabr`) expose both a
Julia `LinearAlgebra`-style workspace/factor API and a NumPy-style API. The
high-level Java API uses double precision (`f64`); all scalar types remain
available through the C ABI in `native/include/jabr.h`.

## Requirements and installation

- **JDK 22+** (tested with JDK 25); FFM is a restricted API, so run with
  `--enable-native-access=ALL-UNNAMED` (or declare the module in
  `module-info.java`)
- **Zig 0.17+** for automatic native builds (or a prebuilt `libjabr`)
- **Git 2.29+** to clone the repository (SHA-256 object format)

From the repository root:

```sh
mkdir -p java-build
javac --release 22 -d java-build $(find java/src java/examples -name '*.java')
java --enable-native-access=ALL-UNNAMED -cp java-build jabr.TestJabr
java --enable-native-access=ALL-UNNAMED -cp java-build jabr.examples.Usage
```

`JABR_LIB=/path/to/libjabr.so` (or a directory containing it) selects a
prebuilt library.

## Automatic Zig build and environment controls

`Loader.java` resolves the native library on first use:

1. `JABR_LIB` selects an explicit shared library file or directory.
2. Otherwise `native/zig-out/lib/libjabr.{so,dylib,dll}` is reused when it
   is current relative to `native/build.zig`, `native/include/jabr.h` and
   `native/src/**/*.zig`; when `JABR_TYPES` is explicit, the `.jabr-types`
   marker must match.
3. Missing or stale libraries are built with
   `zig build lib -Dtypes=<types>` in `native/` using `JABR_ZIG` (default
   `zig`). `JABR_TYPES` defaults to `all`.

Environment controls: `JABR_LIB`, `JABR_TYPES`, `JABR_ZIG`,
`JABR_NATIVE_DIR`, `JABR_AUTO_BUILD` (`0`/`false` disables automatic
compilation), and `JABR_REBUILD` (`1`/`true` forces a rebuild). If a rebuild
fails while an older library exists, the older library is used. Platform
filenames and Zig's host/os selection handle x86-64, aarch64, RISC-V and other
architectures.

## Kotlin/JVM

Kotlin projects targeting a JDK with FFM use the same classes:

```kotlin
import jabr.Matrix
import jabr.Workspace

fun main() {
    val ws = Workspace(2)
    try {
        val a = Matrix.array(arrayOf(
            doubleArrayOf(1.0, 2.0, 3.0),
            doubleArrayOf(4.0, 5.0, 6.0)
        ))
        println(ws.mul(a, a.transpose()))
    } finally {
        ws.close()
    }
}
```
## Learn the API

- [Matrices and vectors](matrices.md): construction, indexing, conversions and
  basic matrix operations.
- [Operations and BLAS](operations.md): workspaces, BLAS levels 1–3, options,
  threads and errors.
- [Dense factorizations](factorizations.md): Cholesky, LDLT, LU, QR and LQ
  factor objects, solves, reconstruction and determinants.
- [NumPy-style API](numpy.md): array creation, products, norms, factorizations
  and triangular solves.
- [Full example](examples.md): one complete runnable program.

## License and API provenance

This wrapper is MIT-licensed (see `../../java/LICENSE`) and all implementation
code in `java/` was written from scratch for Jabr. Factor objects, accessors
and solve semantics follow Jabr's own MIT-licensed Julia/Zig API and Julia's
MIT-licensed `LinearAlgebra` conventions. NumPy-style function conventions
follow NumPy, which is permissively licensed (BSD-3-Clause, not copyleft) and
is an optional compatibility target only; no NumPy source is copied or linked.
No GPL or copyleft library was used as API inspiration or consulted for the
implementation.
