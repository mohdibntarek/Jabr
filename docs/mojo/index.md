# Mojo bindings

Mojo 1.3+ bindings to **Jabr's Zig implementation** (`libjabr`) with both a
Julia `LinearAlgebra`-style workspace/factor API and a NumPy-style
`jabr_numpy` module. Calls go through Mojo's C FFI (`std.ffi.external_call`)
and `libjabr` is linked at build/run time. The high-level API is double
precision (`Float64`/`f64`); other scalar types remain available through the
C ABI in `native/include/jabr.h`.

## Requirements and installation

- **Mojo 1.3+** (`mojo` in `PATH`, or set `JABR_MOJO`)
- **Nothing else**: `mojo/run.py` builds `libjabr` with the Zig release Jabr
  pins (about 55 MB, or 100 MB on Windows; downloaded once into the user cache (or `JABR_CACHE_DIR`, a directory only you can write to) and checked against its
  SHA-256 in `native/tools/zig-pins.txt`); set `JABR_ZIG` to use your own Zig
  0.17+, or `JABR_ZIG_DOWNLOAD=0` to use the `zig` on `PATH`. A prebuilt library
  can be selected with `JABR_LIB`.
- **Git 2.29+** to clone the repository (SHA-256 object format)

From the repository root:

```sh
python3 mojo/run.py mojo/tests/test_jabr.mojo
python3 mojo/run.py mojo/examples/usage.mojo
```

To run Mojo directly after building `libjabr` yourself:

```sh
cd native && zig build lib -Dtypes=all && cd ..
mojo run -I mojo/src \
  -Xlinker -Lnative/zig-out/lib -Xlinker -ljabr \
  -Xlinker -rpath -Xlinker native/zig-out/lib \
  mojo/examples/usage.mojo
```

## Automatic Zig build and environment controls

`mojo/run.py` resolves `libjabr` before invoking `mojo run`:

1. `JABR_LIB` selects an explicit shared library file or directory.
2. Otherwise `native/zig-out/lib/libjabr.{so,dylib}` (`native/zig-out/bin/jabr.dll` on Windows) is reused when
   current relative to `native/build.zig`, `native/include/jabr.h` and
   `native/src/**/*.zig`; an explicit `JABR_TYPES` must match `libjabr.types`.
3. Missing or stale libraries are built with
   `zig build lib -Dtypes=<types>` using `JABR_ZIG` (default: the pinned Zig, downloaded once; `zig` on `PATH` with `JABR_ZIG_DOWNLOAD=0`).
   `JABR_TYPES` defaults to `all`.

Environment controls: `JABR_LIB`, `JABR_TYPES`, `JABR_ZIG`,
`JABR_NATIVE_DIR`, `JABR_AUTO_BUILD`, `JABR_REBUILD` and `JABR_MOJO`. If a needed rebuild fails (including when Zig is missing), loading stops with an error rather than using the existing, older library; with automatic builds disabled an existing library is used as is, unless it lacks a scalar type that an explicit `JABR_TYPES` requests.

## Quick start

```mojo
from jabr import Workspace, array, jabr_has_type, load

def main() raises:
    load()
    var ws = Workspace(2)
    var a = array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    var b = array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    print(ws.mul(a, b))
    print("f64 available:", jabr_has_type("f64"))
```

## Learn the API

- [Matrices and vectors](matrices.md): `Matrix`, factories, indexing,
  conversions, transformations and library helpers.
- [Operations and BLAS](operations.md): `Workspace`, BLAS routines,
  LinearAlgebra-style helpers, threads and errors.
- [Dense and sparse factorizations](factorizations.md): Cholesky, LDLT, LU, QR, LQ,
  symmetric/general eigen and SVD factor structs, solves, reconstruction and
  determinants.
- [NumPy-style API](numpy.md): creation, products, norms, factorizations,
  eigen/SVD helpers and triangular solves in `jabr_numpy`.
- [Full example](examples.md): one complete runnable program.

## License

This wrapper and Jabr are MIT-licensed (see [LICENSE](../../mojo/LICENSE)).
