# Kotlin quick start

Kotlin/JVM projects use the Java FFM wrapper classes directly. The high-level
API uses double precision (`f64`); all scalar types remain available through
the C ABI in `native/include/jabr.h`.

## Requirements

- **JDK 22+** (tested with JDK 25); FFM is a restricted API, so run with
  `--enable-native-access=ALL-UNNAMED` (or declare the module in
  `module-info.java`)
- **Kotlin compiler 1.9+** (`kotlinc`)
- **Nothing else**: the first use builds `libjabr` with the Zig release Jabr
  pins (about 55 MB, or 100 MB on Windows; downloaded once into the user cache (or `JABR_CACHE_DIR`, a directory only you can write to) and checked against its
  SHA-256 in `native/tools/zig-pins.txt`); set `JABR_ZIG` to use your own Zig
  0.17+, or `JABR_ZIG_DOWNLOAD=0` to use the `zig` on `PATH`. A prebuilt library
  can be selected with `JABR_LIB`.
- **Git 2.29+** to clone the repository (SHA-256 object format)

## Build the Java wrapper classes

From the repository root:

```sh
mkdir -p java-build
javac --release 22 -d java-build $(find java/src -name '*.java')
```

The classes use the same automatic Zig build and environment controls as the
[Java bindings](../java/index.md): `JABR_LIB`, `JABR_TYPES` (default `all`),
`JABR_ZIG`, `JABR_NATIVE_DIR`, `JABR_AUTO_BUILD` and `JABR_REBUILD`.
`JABR_LIB=/path/to/libjabr.so` (or a directory containing it) selects a
prebuilt library.

## Use from Kotlin

Save this as `KotlinUsage.kt`:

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

Compile it against `java-build` and run with FFM native access enabled:

```sh
mkdir -p kotlin-build
kotlinc -cp java-build KotlinUsage.kt -include-runtime -d kotlin-build/usage.jar
java --enable-native-access=ALL-UNNAMED \
  -cp "java-build:kotlin-build/usage.jar" KotlinUsageKt
```

## Automatic Zig build and environment controls

The Java `Loader` resolves `libjabr` on first use: `JABR_LIB` first; otherwise
`native/zig-out/lib/libjabr.*` when current; otherwise `zig build lib
-Dtypes=<types>` with `JABR_ZIG`. `JABR_TYPES` defaults to `all`. The
`native/` directory is `JABR_NATIVE_DIR` or the repository's `native/` next
to `java-build/` (or Maven's `java/target`), which must be owned by you (or
root) and not writable by other users, nor may the directories above it.

| Variable | Meaning |
|---|---|
| `JABR_LIB` | Prebuilt shared library file or directory (disables auto-build). |
| `JABR_TYPES` | Scalar tags or `all` (default `all`). |
| `JABR_ZIG` | Zig executable (default: the pinned Zig, downloaded once; `zig` on `PATH` with `JABR_ZIG_DOWNLOAD=0`). |
| `JABR_NATIVE_DIR` | Override the repository's `native/` directory. |
| `JABR_AUTO_BUILD` | `0`/`false` disables automatic compilation. |
| `JABR_REBUILD` | `1`/`true` forces a rebuild. |

## Learn the API

- [Matrices and vectors](matrices.md): `Matrix` construction, indexing,
  conversions, transformations and errors.
- [Operations and BLAS](operations.md): `Workspace`, BLAS levels 1–3,
  options, threads and linear algebra helpers.
- [Dense and sparse factorizations](factorizations.md): Cholesky, LDLT, LU, QR, LQ,
  eigen and SVD factor classes, solves, reconstruction and determinants.
- [NumPy-style API](numpy.md): `NumPy.zeros`, `matmul`, `solve`, `qr`, `lu`,
  `eigh`, `svd` and friends.
- [Full example](examples.md): one complete runnable Kotlin program.

## License

This binding uses the Java wrapper and is MIT-licensed (see
[LICENSE](../../java/LICENSE)).
