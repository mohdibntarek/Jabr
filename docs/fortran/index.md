# Fortran bindings

Fortran bindings to **Jabr's Zig implementation** (`libjabr`) expose both a
Julia `LinearAlgebra`-style workspace/factor API and a NumPy-style API. The
high-level Fortran API uses double precision (`f64`); all scalar types remain
available through the C ABI in `native/include/jabr.h`.

## Requirements and installation

- **Fortran 2008 compiler**: GNU Fortran 9+ or LFortran 0.71+ (tested with
  gfortran 16 and LFortran 0.71)
- **CMake 3.16+**
- **Nothing else**: the CMake configure step builds `libjabr` with the Zig
  release Jabr pins (about 55 MB, or 100 MB on Windows; downloaded once into the user cache (or `JABR_CACHE_DIR`, a directory only you can write to) and
  checked against its SHA-256 in `native/tools/zig-pins.txt`); set `JABR_ZIG` to
  use your own Zig 0.17+, or `JABR_ZIG_DOWNLOAD=0` to use the `zig` on `PATH`. A
  prebuilt library can be selected with `JABR_LIB`.
- **Git 2.29+** to clone the repository (SHA-256 object format)

From the repository root:

```sh
cmake -S fortran -B fortran-build
cmake --build fortran-build -j2
ctest --test-dir fortran-build --output-on-failure
./fortran-build/jabr_fortran_example
./fortran-build/jabr_fortran_numpy_example
```

For LFortran:

```sh
cmake -S fortran -B fortran-build-lf \
  -DCMAKE_Fortran_COMPILER="$(which lfortran)"
cmake --build fortran-build-lf -j2
ctest --test-dir fortran-build-lf --output-on-failure
```

The CMake target `jabr_fortran` (alias `jabr::fortran`) carries the module
directory and libjabr link dependency; module files and the archive can be
installed with `cmake --install`. When LFortran is detected, CMake propagates
`--realloc-lhs-arrays` to consumers of the target; pass it explicitly if
compiling the module files by hand.

`JABR_LIB=/path/to/libjabr.so` (or a directory containing it) selects a
prebuilt library.

## Automatic Zig build and environment controls

the CMake configure step (`CMakeLists.txt`) resolves the native library on first use:

1. `JABR_LIB` selects an explicit shared library file or directory.
2. Otherwise `native/zig-out/lib/libjabr.{so,dylib}` (`native/zig-out/bin/jabr.dll` on Windows) is reused when it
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

The default sibling `../native` tree is used (built or linked) only when no
other user could have planted or replaced it: the resolved tree, its parent
and every directory above them must be owned by you or root and not writable
by other users (a sticky directory such as `/tmp` above the parent is fine),
as in the other bindings; otherwise configuration stops. On Windows it is never
used automatically. Set `JABR_NATIVE_DIR` or `JABR_LIB` to choose a tree or
library explicitly.

## Learn the API

- [Matrices and vectors](matrices.md): construction, indexing, conversions and
  basic matrix operations.
- [Operations and BLAS](operations.md): workspaces, BLAS levels 1–3, options,
  threads and errors.
- [Dense and sparse factorizations](factorizations.md): Cholesky, LDLT, LU, QR, LQ,
  eigen and SVD factor objects, solves, reconstruction and determinants.
- [NumPy-style API](numpy.md): array creation, products, norms, factorizations,
  `eig`/`eigh`/`svd`, `cond`/`matrix_rank`/`pinv` and triangular solves.
- [Full example](examples.md): one complete runnable program.

## License

This wrapper and Jabr are MIT-licensed (see [LICENSE](../../fortran/LICENSE)).
