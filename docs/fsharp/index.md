# F# bindings

The F# binding exposes **Jabr's Zig implementation** (`libjabr`) with
both a Julia `LinearAlgebra`-style workspace/factor API and a NumPy-style API.
The high-level API is double precision (`Float64`/`f64`); all scalar types are
available through the C ABI in `native/include/jabr.h`. All language bindings
compile all scalar types by default (`zig build lib -Dtypes=all`).

## Quick start

```sh
dotnet build fsharp/Jabr.FSharp.fsproj
dotnet run --project fsharp/tests/Jabr.Tests.fsproj
dotnet run --project fsharp/examples/Jabr.Example.fsproj
```

`DOTNET`/`Mojo` toolchains:

- **F#**: .NET SDK 8.0+; the project references the C# wrapper and its
  automatic Zig loader (`JABR_LIB`, `JABR_TYPES` default `all`, `JABR_ZIG`,
  `JABR_NATIVE_DIR`, `JABR_AUTO_BUILD`, `JABR_REBUILD`).
- **Mojo**: Mojo 1.3+ (or set `JABR_MOJO`) and Zig 0.17+; `mojo/run.py`
  locates/builds `libjabr` with the same environment controls and
  `JABR_TYPES` defaulting to `all`.

## Learn the API

- [Matrices and vectors](matrices.md)
- [Operations and BLAS](operations.md)
- [Dense factorizations](factorizations.md)
- [NumPy-style API](numpy.md)
- [Full example](examples.md)

## License and API provenance

This wrapper is MIT-licensed (see `../../fsharp/LICENSE`) and written from
scratch for Jabr. Factor objects, accessors and solve semantics follow Jabr's
MIT-licensed Julia/Zig API and Julia's MIT-licensed `LinearAlgebra`
conventions. NumPy-style conventions follow permissively licensed NumPy
(BSD-3-Clause); no NumPy source is copied or linked. No GPL or copyleft
library was used as API inspiration or consulted.
