# C++ bindings

The header-only C++17 wrapper exposes **Jabr's Zig implementation** (`libjabr`)
with an API inspired by Julia's MIT-licensed `LinearAlgebra`, using standard
C++ operator overloading:
`Matrix<T>`/`Vector<T>` (with `MatrixF64`, `MatrixF32`, `MatrixC64`,
`MatrixC32` and matching `Vector*` aliases), initializer-list construction
(`MatrixF64 A = {{1, 2}, {3, 4}};`), `*`, `transpose()`, `adjoint()`,
`norm()`, `solve()`, `det()`, `inv()`, and the factorization helpers
`cholesky()`, `ldlt()`, `lu()`, `qr()` and `lq()`.

The header is `cpp/include/jabr/jabr.hpp`.

## Requirements and installation

- **C++17** compiler (GCC, Clang or MSVC)
- **Zig 0.17+** for the automatic native build (or a prebuilt `libjabr`)
- **Git 2.29+** to clone the repository (it uses Git's SHA-256 object format)

The wrapper is header-only. From the repository root:

```sh
g++ -std=c++17 -Icpp/include cpp/examples/usage.cpp -o usage -ldl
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

## Automatic Zig build and cross-architecture support

The header dynamically loads `libjabr` (`dlopen`/`RTLD_NOW` on POSIX,
`LoadLibraryA` on Windows), so no architecture-specific library name or link
flag is baked in. On first use:

1. `JABR_LIB` (a shared library or directory) is used if set.
2. Otherwise the header finds the repository's `native/` directory from the
   header's compile-time path (or the working directory/`JABR_NATIVE_DIR`),
   checks `native/zig-out/lib/libjabr.*`, and compares its mtime against
   `native/src/**/*.zig`, `build.zig` and `jabr.h`. A fresh existing library is
   reused even if it was built manually without a marker; if `JABR_TYPES` is
   set explicitly, the marker must match.
3. If missing or stale it runs `zig build lib -Dtypes=<types>` in `native/`
   with `JABR_ZIG` (default `zig`) and `JABR_TYPES` (default `all`, matching
   the Zig C ABI; use `JABR_TYPES=f32,f64` to restrict it), then writes the
   marker. Zig builds for the host OS/CPU, so the same header works on x86-64,
   aarch64, RISC-V and other Zig targets.

Environment controls parallel the Julia and Python wrappers:
`JABR_AUTO_BUILD=0`/`false` disables automatic compilation,
`JABR_REBUILD=1`/`true` forces a rebuild in a source checkout, and `JABR_LIB`
selects an explicit prebuilt library (disabling auto-build). If automatic
rebuilding fails while an older library exists, the older library is used.

Supported scalar types in the C++ API are `float`, `double`,
`std::complex<float>` and `std::complex<double>` (mapped to C ABI `f32`,
`f64`, `c32`, `c64`). The complex types are static-asserted to match the C ABI
layout. Requesting a type that was not compiled into `libjabr` throws `Error`.

## API overview

### Library information

`jabr::load()`, `jabr::library_path()`, `jabr::version()` (ABI `3`),
`jabr::has_type(tag)`, `jabr::available_tags()`, `jabr::scalar_size(tag)` and
`jabr::scalar_align(tag)` are free functions in namespace `jabr`.

### Matrices and vectors

- `Matrix<T>` is a dynamic dense **row-major** matrix with nested
  initializer-list construction: `MatrixF64 A = {{1, 2}, {3, 4}};`; static
  factories `zeros`, `ones`, `constant`, `identity`; `rows`, `cols`, `size`,
  `data`, `operator()`, `resize`, `fill`, `fillZero`, `transpose`, `adjoint`,
  `conjugate`, `operator+`, `operator-`, `operator*` (matrix product), scalar
  `*`/`/`, `norm`, and `dot`.
- Typedefs: `MatrixF32`, `MatrixF64`, `MatrixC32`, `MatrixC64`.
- `Vector<T>` is a dynamic column vector with `Vector(n)`, initializer-list
  construction (`VectorF64 x = {1, 2, 3};`), `operator()`, `operator[]`,
  `norm`, `dot`, `normalize`, and arithmetic operators; typedefs `VectorF32`,
  `VectorF64`, `VectorC32`, `VectorC64` are provided. `Matrix * Vector`
  returns a `Vector`.
- Default operators (`A * B`, `A * x`, `A.norm()`, factorizations) use a
  per-thread default `Workspace<T>`. Create an explicit `Workspace<T>` for
  BLAS calls or to pass to a factor constructor.

### Workspace and BLAS

`Workspace<T>(max_threads)` creates a workspace (0 means hardware concurrency,
clamped to at least 1); `max_threads()` reports the limit and RAII releases it.
Dense BLAS methods: `gemm`, `gemmt`, `rankk`, `symm`, `trmm`, `trsm`, `gemv`,
`symv`, `trmv`, `trsv`, `ger`, `syr`, `syr2`, and level-1 `dot`, `dotc`,
`nrm2`, `asum`, `iamax`, `axpy`, `axpby`, `scal`, `copy`, `swap`, `rot`, `rotg`,
`rotm`, `rotmg`. Options are default-valued positional arguments (`alpha`,
`beta`, `Op::N`/`T`/`J`/`C`, triangle/side/unit flags, threads). For advanced C
ABI features (band/packed storage, strided vectors, f16/f80/f128), use the C
API directly via `native/include/jabr.h`.

### LinearAlgebra-style factorizations

- `cholesky(A)` / `A.cholesky()` returns `CholeskyFactor<T>` (also
  `CholeskyFactor<T>(A, ws, lower, check, threads)`): `success()`, `info()`,
  `L()`, `U()`, `factors()`, `solve(matrix)`, `solve(vector)`, `reconstruct()`,
  `det()`.
- `ldlt(A)` / `A.ldlt()` returns `LDLTFactor<T>` (options passed to the
  constructor: `lower`, `unpivoted`, `check`, `threads`): `L()`, `D()`, `U()`,
  `P()`, `block2()`, `hermitian()`, `solve(...)`, `reconstruct()`, `det()`.
- `lu(A)` / `A.lu()` returns `LUFactor<T>`: `L()`, `U()`, `P()`, `ipiv()`,
  `factors()`, `solve(...)`, `inv()`, `reconstruct()`, `det()`.
- `qr(A)` / `A.qr()` returns `QRFactor<T>`; `qr(A, true)` or `A.qr(true)` uses
  column pivoting: `Q()`, `QFull()`, `R()`, `P()`, `tau()`, `factors()`,
  `pivoted()`, `solve(...)`, `reconstruct()`, `det()`.
- `lq(A)` / `A.lq()` returns `LQFactor<T>`: `L()`, `Q()`, `factors()`, `qr()`,
  `solve(...)`, `reconstruct()`, `det()`.
- `Matrix` conveniences: `A.solve(b)`, `A.det()`, `A.inv()` use LU with
  partial pivoting; free functions `solve(A, b)`, `det(A)`, `inv(A)`,
  `cholesky(A)`, `ldlt(A)`, `lu(A)`, `qr(A)`, `lq(A)` are also available.
  Factor objects borrow the explicit `Workspace` passed to them (or the
  per-thread default workspace) and must be used while it is alive.

### NumPy-style API

The header also provides a NumPy-style free-function layer on the same
kernels:

- Array creation and products in namespace `jabr`: `zeros<T>`, `ones<T>`,
  `eye<T>`, `array<T>`, `matmul`, `dot`, `vdot`, `inner`, `outer`, `norm`,
  `frobenius_norm`, `trace`, `slogdet`.
- NumPy `numpy.linalg`-style array-returning functions in namespace
  `jabr::linalg`: `cholesky`, `qr`, `qr_pivoted`, `lu`, `lq`, `ldlt`,
  `solve_triangular`, plus `solve`, `inv`, `det`, `slogdet` and `norm`.
  The top-level `jabr::cholesky`, `jabr::lu`, `jabr::qr`, `jabr::lq` and
  `jabr::ldlt` remain the LinearAlgebra-style factor-returning helpers.

```cpp
auto A = jabr::array<double>({4, 1, 1, 3}, 2, 2);
auto x = jabr::linalg::solve(A, VectorF64{1, 2});
auto d = jabr::linalg::det(A);
auto L = jabr::linalg::cholesky(A);
auto [Q, R] = jabr::linalg::qr(A);
auto [P, Llu, U] = jabr::linalg::lu(A);
```

Errors throw `jabr::Error` (derived from `std::runtime_error`) with `op()`,
`status()`, `info()` and `is_singular()` / `is_not_positive_definite()`.
`Status` mirrors `jabr_status` (`Ok`, `OutOfMemory`, `DimensionMismatch`,
`InvalidThreadCount`, `InvalidArgument`, `Singular`, `NotPositiveDefinite`).

## Full example

The complete runnable example is `cpp/examples/usage.cpp` (see the compile
command above).

```cpp
// Jabr C++ usage example. From the repository root:
//
//   g++ -std=c++17 -Icpp/include cpp/examples/usage.cpp -o usage -ldl
//   ./usage
//
// The header builds and loads libjabr automatically when it is missing or
// stale; set JABR_LIB to use an existing shared library instead.

#include <jabr/jabr.hpp>

#include <cmath>
#include <iostream>

using namespace jabr;

static void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "check failed: " << message << "\n";
        std::exit(1);
    }
}

int main() {
    load();
    std::cout << "libjabr: " << library_path() << "\n";

    Workspace<double> ws;

    // Dynamic matrices, initializer lists and products.
    MatrixF64 A = {{1, 2, 3}, {4, 5, 6}};
    MatrixF64 B = {{1, 0}, {0, 1}, {1, 1}};
    MatrixF64 C = A * B;
    std::cout << "A * B = [" << C(0, 0) << " " << C(0, 1) << "; " << C(1, 0) << " "
              << C(1, 1) << "]\n";
    check(C(0, 0) == 4 && C(1, 1) == 11, "A*B");

    MatrixF64 G = A * A.transpose();
    check(G(0, 0) == 14 && G(0, 1) == 32 && G(1, 1) == 77, "A*A^T");
    std::cout << "A * A^T = [" << G(0, 0) << " " << G(0, 1) << "]\n";

    // Vectors, inner products and BLAS calls.
    VectorF64 x = {1, 2, 3};
    VectorF64 y = {4, 5, 6};
    double d = x.dot(y);
    std::cout << "dot = " << d << ", norm = " << x.norm() << "\n";
    check(d == 32.0, "dot");

    VectorF64 y2 = y;
    ws.axpy(2.0, x, y2);
    check(y2(0) == 6.0, "axpy");
    VectorF64 Atx = A * x;
    check(Atx(0) == 14.0 && Atx(1) == 32.0, "A*x");

    // Triangular solve with the raw BLAS surface.
    MatrixF64 L = {{2, 0}, {1, 4}};
    MatrixF64 X = {{2, 4}, {5, 6}};
    ws.trsm(L, X, 1.0, /*upper=*/false);
    check(std::abs(X(0, 0) - 1.0) < 1e-12 && std::abs(X(1, 1) - 1.0) < 1e-12, "trsm");
    std::cout << "L^-1 B = [" << X(0, 0) << " " << X(0, 1) << "; " << X(1, 0) << " "
              << X(1, 1) << "]\n";

    // LinearAlgebra-style dense factorizations.
    MatrixF64 SPD = {{4, 1, 0}, {1, 4, 1}, {0, 1, 4}};
    auto chol = SPD.cholesky();
    check(chol.success(), "cholesky success");
    check(std::abs(chol.det() - 56.0) < 1e-10, "cholesky determinant");
    VectorF64 rhs = {1, 2, 3};
    VectorF64 sol = chol.solve(rhs);
    check(std::abs(sol(0) - 0.17857142857142858) < 1e-12, "cholesky solve");
    MatrixF64 rec = chol.reconstruct();
    check(std::abs(rec(1, 1) - 4.0) < 1e-12, "cholesky reconstruct");
    std::cout << "Cholesky det = " << chol.det() << ", L(0,0) = "
              << chol.L()(0, 0) << "\n";

    VectorF64 lusol = SPD.lu().solve(rhs);
    MatrixF64 inv = SPD.inv();
    std::cout << "LU solve[0] = " << lusol(0) << ", det = " << SPD.det()
              << ", inv(0,0) = " << inv(0, 0) << "\n";
    check(std::abs(SPD.det() - 56.0) < 1e-10, "determinant");

    auto ldlt = SPD.ldlt();
    check(ldlt.success(), "ldlt");
    check(std::abs(ldlt.det() - 56.0) < 1e-10, "ldlt det");

    auto qr = A.qr();
    MatrixF64 R = qr.R();
    std::cout << "QR R(0,0) = " << R(0, 0) << "\n";
    MatrixF64 qrec = qr.reconstruct();
    check(std::abs(qrec(1, 2) - 6.0) < 1e-10, "qr reconstruct");

    auto cpqr = A.qr(true);
    auto perms = cpqr.P();
    std::cout << "col-piv QR permutation = [" << perms[0] << " " << perms[1] << " "
              << perms[2] << "]\n";
    MatrixF64 cprec = cpqr.reconstruct();
    check(std::abs(cprec(0, 2) - 3.0) < 1e-10, "col-piv qr reconstruct");
    auto lq = A.lq();
    MatrixF64 lqrec = lq.reconstruct();
    check(std::abs(lqrec(0, 2) - 3.0) < 1e-10, "lq reconstruct");

    std::cout << "All C++ examples passed.\n";
    return 0;
}
```

## License and provenance

The C++ wrapper is MIT-licensed. Its implementation was written from scratch
for Jabr; factor objects and solve semantics follow Jabr's own MIT-licensed
Julia/Zig API and Julia's MIT-licensed `LinearAlgebra` conventions. NumPy-style
function conventions are used for familiarity and interoperability; NumPy is
permissively licensed (BSD-3-Clause, not copyleft) and is an optional
compatibility target rather than a dependency, and no source code from it is
copied or linked into the wrapper. No GPL or copyleft library was used as API
inspiration or consulted.
