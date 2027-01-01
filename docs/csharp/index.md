# C# / .NET bindings

C# / .NET bindings to **Jabr's Zig implementation** (`libjabr`) expose both a
Julia `LinearAlgebra`-style workspace/factor API and a NumPy-style API. The
high-level C# API uses double precision (`f64`); all scalar types remain
available through the C ABI in `native/include/jabr.h`.

## Requirements and installation

- **.NET SDK 8.0+**
- **Nothing else**: the first use builds `libjabr` with the Zig release Jabr
  pins (about 55 MB, or 100 MB on Windows; downloaded once into the user cache (or `JABR_CACHE_DIR`, a directory only you can write to) and checked against its
  SHA-256 in `native/tools/zig-pins.txt`); set `JABR_ZIG` to use your own Zig
  0.17+, or `JABR_ZIG_DOWNLOAD=0` to use the `zig` on `PATH`. A prebuilt library
  can be selected with `JABR_LIB`.
- **Git 2.29+** to clone the repository (it uses Git's SHA-256 object format)

From the repository root:

```sh
dotnet build csharp/tests/Jabr.Tests.csproj
dotnet run --project csharp/tests/Jabr.Tests.csproj --no-build
dotnet run --project csharp/examples/Jabr.Example.csproj
dotnet pack csharp/Jabr.csproj        # produce a NuGet package
```

`JABR_LIB=/path/to/libjabr.so` (or a directory containing it) selects a
prebuilt library.

### Packing for other machines

The loader finds `native/` from `Loader.cs`'s compile-time path
(`[CallerFilePath]`), which the compiler stores in `Jabr.dll`. A package packed
in `C:\src\Jabr` would check `C:\src\Jabr\native` on every machine it runs on,
where any signed-in user can create that folder. The loader refuses such a
tree unless only you (or an administrator) own it, but a package meant for other
machines should not carry the path at all. Map it away when packing:

```sh
dotnet pack csharp/Jabr.csproj -c Release -p:PathMap="$(pwd)=/_/"
```

(`-p:PathMap="$PWD=/_/"` in PowerShell.) The stored path becomes
`/_/csharp/src/Loader.cs`, which finds no `native/` tree (on Windows it is not
even an absolute path), so the package uses `JABR_LIB` or `JABR_NATIVE_DIR`.
`-p:ContinuousIntegrationBuild=true` maps paths the same way when the build has
source roots (for example from Source Link). This project turns source-control
queries off, so pass `PathMap` explicitly.

## Automatic Zig build and environment controls

`Loader.cs` resolves the native library on first use:

1. `JABR_LIB` selects an explicit shared library file or directory.
2. Otherwise the repository's `native/` next to `csharp/src` (from
   `Loader.cs`'s compile-time path) or `JABR_NATIVE_DIR` is used; the working
   directory and the application's parent directories, where anyone could
   plant a `native/` tree, are never searched. That path is the build machine's, so a discovered tree, its parent and the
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
  `Eig`/`Eigh`/`Svd`, `Cond`/`MatrixRank`/`Pinv` and triangular solves.
- [Full example](examples.md): one complete runnable program.

## License

This wrapper and Jabr are MIT-licensed (see [LICENSE](../../csharp/LICENSE)).
