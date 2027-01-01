# C++ quick start

The header-only C++17 wrapper exposes **Jabr's Zig implementation** (`libjabr`)
with an API inspired by Julia's `LinearAlgebra`, using standard
C++ operator overloading: `Matrix<T>`/`Vector<T>` (with `MatrixF64`,
`MatrixF32`, `MatrixC64`, `MatrixC32` and matching `Vector*` aliases),
initializer-list construction, `*`, `transpose()`, `adjoint()`, `norm()`,
`solve()`, `det()`, `inv()`, and the factorization helpers `cholesky()`,
`ldlt()`, `lu()`, `qr()`, `lq()`, `eigen()`, `eigen_sym()` and `svd()`. It also provides a NumPy-style
free-function layer in namespace `jabr` and `jabr::linalg` over the same
kernels.

The header is `cpp/include/jabr/jabr.hpp`.

## Requirements

- **C++17** compiler (GCC, Clang or MSVC)
- **Nothing else**: the first use builds `libjabr` with the Zig release Jabr
  pins (about 55 MB, or 100 MB on Windows; downloaded once into the user cache (or `JABR_CACHE_DIR`, a directory only you can write to) and checked against its
  SHA-256 in `native/tools/zig-pins.txt`); set `JABR_ZIG` to use your own Zig
  0.17+, or `JABR_ZIG_DOWNLOAD=0` to use the `zig` on `PATH`. A prebuilt library
  can be selected with `JABR_LIB`.
- **Git 2.29+** to clone the repository (it uses Git's SHA-256 object format)

## Install and build

The wrapper is header-only. From the repository root:

```sh
g++ -std=c++17 -I"$PWD/cpp/include" cpp/examples/usage.cpp -o usage -ldl
./usage
```

On macOS omit `-ldl` (dynamic loading is in libSystem); on Windows the header
uses `LoadLibrary`/`GetProcAddress`. With CMake:

```sh
cmake -S cpp -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

The CMake target `jabr::jabr` is an INTERFACE library that carries the include
path, C++17 requirement and `dl` linkage on Linux/BSD. The tests and example
can be disabled with `-DJABR_BUILD_TESTS=OFF` / `-DJABR_BUILD_EXAMPLES=OFF`.
In your own CMake project, link `jabr::jabr` (or add `cpp/include` to the
include path and link `dl` on Linux/BSD).

## Automatic Zig build and cross-architecture support

The header dynamically loads `libjabr` (`dlopen`/`RTLD_NOW` on POSIX,
`LoadLibraryW` on Windows), so no architecture-specific library name or link
flag is baked in. On first use:

1. `JABR_LIB` (a shared library or a directory containing one) is used if set.
2. Otherwise the header uses the repository's `native/` directory next to
   `cpp/include/jabr/detail/abi.hpp`, from the header's compile-time path (or
   `JABR_NATIVE_DIR`). That path must be absolute, so include the headers
   through an absolute `-I` path. The header never searches the working
   directory or other parent directories, where anyone could plant a
   `native/` tree, and an installed copy of the header finds none. That path is the build machine's, so a discovered tree, its parent and the
   directories above them must be owned by you (or root) and not writable by
   other users (on Windows: owned by you, Administrators, SYSTEM or TrustedInstaller, and
   not writable by anyone else under their access control lists, on a local
   drive rather than a network share), or loading fails with an error naming `JABR_NATIVE_DIR` and
   `JABR_LIB`. It then
   checks `native/zig-out/lib/libjabr.*` and compares its mtime against
   `native/src/**/*.zig`, `build.zig` and `jabr.h`. An existing library is
   reused while it is not older than those sources and its types record
   (`native/zig-out/lib/libjabr.types`, written by `zig build lib`) lists
   every type in `JABR_TYPES`; otherwise it is rebuilt.
3. If missing or stale it runs `zig build lib -Dtypes=<types>` in `native/`
   with `JABR_ZIG` (default: the pinned Zig, downloaded once; `zig` on `PATH` with `JABR_ZIG_DOWNLOAD=0`) and `JABR_TYPES` (default `all`, matching
   the Zig C ABI), keeping every type the existing library had. Zig builds for the host OS/CPU, so
   the same header works on x86-64, aarch64, RISC-V and other Zig targets.

Environment controls parallel the Julia and Python wrappers:

| Variable | Meaning |
|---|---|
| `JABR_TYPES` | Comma-separated scalar tags or `all` (default `all`). |
| `JABR_LIB` | Explicit prebuilt shared library file or directory; disables auto-build. |
| `JABR_AUTO_BUILD` | `0`/`false` disables automatic compilation. |
| `JABR_REBUILD` | `1`/`true` forces a rebuild in a source checkout. |
| `JABR_ZIG` | Zig executable (default: the pinned Zig, downloaded once; `zig` on `PATH` with `JABR_ZIG_DOWNLOAD=0`). |
| `JABR_NATIVE_DIR` | Override the repository's `native/` directory. |

`zig build lib` records the compiled scalar types in
`native/zig-out/lib/libjabr.types`.
If a needed rebuild fails (including when Zig is missing), loading stops with an error rather than using the existing, older library; with automatic builds disabled an existing library is used as is, unless it lacks a scalar type that an explicit `JABR_TYPES` requests. Requesting a type that was not compiled into `libjabr` throws
`jabr::Error`; use `jabr::has_type(tag)` or `jabr::available_tags()` to inspect
the loaded library.

## Quick start

```cpp
#include <jabr/jabr.hpp>
#include <iostream>

using namespace jabr;

int main() {
    MatrixF64 A = {{1, 2, 3}, {4, 5, 6}};
    MatrixF64 B = {{1, 0}, {0, 1}, {1, 1}};
    MatrixF64 C = A * B;                // Julia LinearAlgebra-style operator
    MatrixF64 D = linalg::matmul(A, B); // NumPy-style function
    std::cout << C(0, 0) << " " << D(1, 1) << "\n"; // 4 11

    VectorF64 x = {1, 2, 3};
    VectorF64 Ax = A * x;               // overloaded matrix-vector product
    std::cout << Ax(0) << " " << Ax(1) << "\n"; // 14 32
    return 0;
}
```

## Scalar types and availability

| C++ type | Alias | C ABI tag | Notes |
|---|---|---|---|
| `float` | `MatrixF32`, `VectorF32` | `f32` | 4-byte real. |
| `double` | `MatrixF64`, `VectorF64` | `f64` | 8-byte real. |
| `std::complex<float>` | `MatrixC32`, `VectorC32` | `c32` | Static-asserted layout-compatible with the C ABI. |
| `std::complex<double>` | `MatrixC64`, `VectorC64` | `c64` | Static-asserted layout-compatible with the C ABI. |

Kernels and the wrapper are specialized for those four scalar families.
Requesting a type that was not compiled into `libjabr` throws `jabr::Error`.

`jabr::load()`, `jabr::library_path()`, `jabr::version()` (ABI `4`),
`jabr::has_type(tag)`, `jabr::available_tags()`, `jabr::scalar_size(tag)` and
`jabr::scalar_align(tag)` are free functions in namespace `jabr`:

```cpp
load();
std::cout << library_path() << " ABI " << version() << "\n";
auto tags = available_tags();
bool has_complex = has_type("c64");
```

## Next steps

1. [Matrices and vectors](matrices.md): `Matrix<T>`, `Vector<T>`,
   initializer lists, factories, element access, layout and operators.
2. [Operations and BLAS](operations.md): workspaces, BLAS levels 1–3,
   default workspaces, threads and errors.
3. [Dense and sparse factorizations](factorizations.md): Cholesky, LDLT, LU, QR, LQ,
   eigen and SVD factor classes, solves, reconstruction, determinants and
   inverse.
4. [NumPy-style API](numpy.md): `jabr::zeros`/`array`/`matmul`/`dot`, norms,
   `jabr::linalg` array-returning factorizations, `eig`/`eigh`/`svd`,
   `cond`/`matrix_rank`/`pinv` and triangular solves.
5. [Full C++ example](examples.md): one complete runnable program.

## License

This wrapper and Jabr are MIT-licensed (see [LICENSE](../../cpp/LICENSE)).
