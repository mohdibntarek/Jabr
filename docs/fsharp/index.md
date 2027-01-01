# F# bindings

Idiomatic F# bindings to **Jabr's Zig implementation** (`libjabr`) over the
.NET 8 C# wrapper. `Jabr.FSharp` provides a native F# `Matrix` type with Julia
`LinearAlgebra`-style operators (`+`, `-`, unary `-`, `*`, scalar `*`/`/`,
`.T`, `.H`), `Workspace` and factor wrappers, module-level `LinearAlgebra`
and `NumPy` APIs, and library information wrappers. The high-level API is
double precision (`f64`); other scalar types remain available through the C#
binding and the C ABI in `native/include/jabr.h`.

## Requirements and installation

- **.NET SDK 8.0+** (includes F#)
- **Nothing else**: the first use builds `libjabr` with the Zig release Jabr
  pins (about 55 MB, or 100 MB on Windows; downloaded once into the user cache (or `JABR_CACHE_DIR`, a directory only you can write to) and checked against its
  SHA-256 in `native/tools/zig-pins.txt`); set `JABR_ZIG` to use your own Zig
  0.17+, or `JABR_ZIG_DOWNLOAD=0` to use the `zig` on `PATH`. A prebuilt library
  can be selected with `JABR_LIB`.
- **Git 2.29+** to clone the repository (SHA-256 object format)

From the repository root:

```sh
dotnet build fsharp/Jabr.FSharp.fsproj
dotnet run --project fsharp/tests/Jabr.Tests.fsproj
dotnet run --project fsharp/examples/Jabr.Example.fsproj
```

Reference `fsharp/Jabr.FSharp.fsproj` from another project, or use the
`Jabr.FSharp` assembly produced by `dotnet pack`. A prebuilt library can be
selected with `JABR_LIB=/path/to/libjabr.so` (or a directory).

## Automatic Zig build and environment controls

The F# project references `csharp/Jabr.csproj`, so the C# `Loader` locates or
builds `libjabr` automatically:

1. `JABR_LIB` selects an explicit shared library file or directory.
2. Otherwise the repository's `native/` next to `csharp/src` (from the C#
   `Loader.cs`'s compile-time path) or `JABR_NATIVE_DIR` is used; the working
   directory and the application's parent directories are never searched.
   That path is the build machine's, so a discovered tree, its parent and the
   directories above them must be owned by you (or root) and not writable by
   other users (on Windows: owned by you, Administrators, SYSTEM or TrustedInstaller, and
   not writable by anyone else under their access control lists, on a local
   drive rather than a network share), or loading fails with an error naming `JABR_NATIVE_DIR` and
   `JABR_LIB`. Its `native/zig-out/lib/libjabr.{so,dylib}` (`native/zig-out/bin/jabr.dll` on Windows) is reused when fresh
   relative to `native/build.zig`, `native/include/jabr.h` and
   `native/src/**/*.zig`; an explicit `JABR_TYPES` must match `libjabr.types`.
3. Missing or stale libraries are built with `zig build lib -Dtypes=<types>`
   in `native/` using `JABR_ZIG` (default: the pinned Zig, downloaded once; `zig` on `PATH` with `JABR_ZIG_DOWNLOAD=0`). `JABR_TYPES` defaults to
   `all`.

Environment controls: `JABR_LIB`, `JABR_TYPES`, `JABR_ZIG`,
`JABR_NATIVE_DIR`, `JABR_AUTO_BUILD` (`0`/`false` disables automatic builds)
and `JABR_REBUILD` (`1`/`true` forces a rebuild). The same controls apply on
Linux, macOS and Windows and on x86-64, aarch64, RISC-V and other Zig targets.

## Quick start

```fsharp
open Jabr
open Jabr.FSharp

JabrInfo.load ()
use ws = new Workspace(2)
let a = LinearAlgebra.array [| [| 1.0; 2.0; 3.0 |]; [| 4.0; 5.0; 6.0 |] |]
let b = LinearAlgebra.array [| [| 1.0; 0.0 |]; [| 0.0; 1.0 |]; [| 1.0; 1.0 |] |]
let c = a * b
printfn "A * B = %O" c
```

## Learn the API

- [Matrices and vectors](matrices.md): constructors, indexing, conversions,
  transformations, operators and errors.
- [Operations and BLAS](operations.md): `Workspace`, BLAS levels 1–3,
  LinearAlgebra free functions, options and threads.
- [Dense and sparse factorizations](factorizations.md): Cholesky, LDLT, LU, QR, LQ,
  eigen and SVD factors, solves, reconstruction and determinants.
- [NumPy-style API](numpy.md): array creation, products, norms,
  factorizations, `eig`/`eigh`/`svd`, `cond`/`matrixRank`/`pinv` and
  triangular solves.
- [Full example](examples.md): one complete runnable program.

## License

This wrapper and Jabr are MIT-licensed (see [LICENSE](../../fsharp/LICENSE)).
