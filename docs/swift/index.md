# Swift bindings

Swift bindings to **Jabr's Zig implementation** (`libjabr`) expose both a
Julia `LinearAlgebra`-style workspace/factor API and a NumPy-style API. The
high-level Swift API uses double precision (`f64`); all scalar types remain
available through the C ABI in `native/include/jabr.h`.

## Requirements and installation

- **Swift 5.9+** (SwiftPM; `Package.swift` declares macOS 13+)
- **Nothing else**: the first use builds `libjabr` with the Zig release Jabr
  pins (about 55 MB, or 100 MB on Windows; downloaded once into the user cache (or `JABR_CACHE_DIR`, a directory only you can write to) and checked against its
  SHA-256 in `native/tools/zig-pins.txt`); set `JABR_ZIG` to use your own Zig
  0.17+, or `JABR_ZIG_DOWNLOAD=0` to use the `zig` on `PATH`. A prebuilt library
  can be selected with `JABR_LIB`.
- **Git 2.29+** to clone the repository (SHA-256 object format)

From the repository root:

```sh
swift test --package-path swift
swift run --package-path swift JabrUsage
```

To depend on the package from another Swift package, add
`.package(path: "/path/to/Jabr/swift")` and depend on product `"Jabr"`.

`JABR_LIB=/path/to/libjabr.so` (or a directory containing it) selects a
prebuilt library.

## Automatic Zig build and environment controls

`Sources/Jabr/Library.swift` resolves the native library on first use:

1. `JABR_LIB` selects an explicit shared library file or directory.
2. Otherwise the repository's `native/` next to `swift/Sources/Jabr` (from
   the source file's compile-time path) or `JABR_NATIVE_DIR` is used; the
   working directory and other parent directories, where anyone could plant a
   `native/` tree, are never searched. That path is the build machine's, so a discovered tree, its parent and the
   directories above them must be owned by you (or root) and not writable by
   other users (on Windows: owned by you, Administrators, SYSTEM or TrustedInstaller, and
   not writable by anyone else under their access control lists, on a local
   drive rather than a network share), or loading fails with an error naming `JABR_NATIVE_DIR` and
   `JABR_LIB`. Its
   `native/zig-out/lib/libjabr.{so,dylib}` (`native/zig-out/bin/jabr.dll` on Windows) is reused when it
   is current relative to `native/build.zig`, `native/include/jabr.h` and
   `native/src/**/*.zig`; when `JABR_TYPES` is explicit, Zig's `libjabr.types`
   record must match.
3. Missing or stale libraries are built with
   `zig build lib -Dtypes=<types>` in `native/` using `JABR_ZIG` (default: the pinned Zig, downloaded once;
   `zig` on `PATH` with `JABR_ZIG_DOWNLOAD=0`). `JABR_TYPES` defaults to `all`.

Environment controls: `JABR_LIB`, `JABR_TYPES`, `JABR_ZIG`,
`JABR_NATIVE_DIR`, `JABR_AUTO_BUILD` (`0`/`false` disables automatic
compilation), and `JABR_REBUILD` (`1`/`true` forces a rebuild). If a needed rebuild fails (including when Zig is missing), loading stops with an error rather than using the existing, older library; with automatic builds disabled an existing library is used as is, unless it lacks a scalar type that an explicit `JABR_TYPES` requests. Platform
filenames and Zig's host/os selection handle x86-64, aarch64, RISC-V and other
architectures.

## Learn the API

- [Matrices and vectors](matrices.md): construction, indexing, conversions and
  basic matrix operations.
- [Operations and BLAS](operations.md): workspaces, BLAS levels 1–3, options,
  threads and errors.
- [Dense and sparse factorizations](factorizations.md): Cholesky, LDLT, LU, QR, LQ,
  eigen and SVD factor objects, solves, reconstruction and determinants.
- [NumPy-style API](numpy.md): array creation, products, norms, factorizations,
  `eig`/`eigh`/`svd`, `cond`/`matrixRank`/`pinv` and triangular solves.
- [Full example](examples.md): one complete runnable program.

## License

This wrapper and Jabr are MIT-licensed (see [LICENSE](../../swift/LICENSE)).
