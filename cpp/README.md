# Jabr for C++

Header-only C++17 bindings to **Jabr**, the self-contained Zig matrix algebra
library (`libjabr`). The wrapper provides dynamic row-major `Matrix<T>` and
`Vector<T>` (with `MatrixF32`, `MatrixF64`, `MatrixC32`, `MatrixC64` and
matching `Vector*` aliases), BLAS levels 1–3, dense Cholesky/LDLT/LU/QR/LQ
factorizations, and two APIs:

- **Julia `LinearAlgebra`-style API:** `A.cholesky()`, `A.ldlt()`, `A.lu()`,
  `A.qr()`, `A.lq()`, factor objects (`L()`, `U()`, `D()`, `Q()`, `R()`, `P()`,
  `solve`, `reconstruct`, `det`), and `solve`, `det`, `inv`.
- **NumPy-style API:** top-level `jabr::matmul`, `dot`, `vdot`, `outer`,
  `norm`, `slogdet`, `zeros<T>`, `ones<T>`, `eye<T>`, `array<T>`, and the
  array-returning `jabr::linalg::cholesky`, `qr`, `lu`, `lq`, `ldlt`,
  `solve_triangular`, `solve`, `inv`, `det`.

## Install and build

The wrapper is header-only (`include/jabr/jabr.hpp`) and needs **C++17** and
**Zig 0.17+** for the automatic native build:

```sh
g++ -std=c++17 -Icpp/include cpp/examples/usage.cpp -o usage -ldl
./usage
```

On macOS omit `-ldl`; on Windows the header uses `LoadLibrary`/`GetProcAddress`.
With CMake:

```sh
cmake -S cpp -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

The CMake target `jabr::jabr` is an INTERFACE library carrying the include path,
C++17 requirement and `dl` linkage on Linux/BSD.

## Seamless Zig building

The header loads `libjabr` dynamically (`dlopen`/`LoadLibraryA`), so no
architecture-specific library name or link flag is needed. On first use it
finds the repository's `native/` directory, reuses a fresh
`native/zig-out/lib/libjabr.*`, or runs `zig build lib` automatically. The
default build uses all scalar types (`-Dtypes=all`); set `JABR_TYPES` to
restrict it. Environment controls:

- `JABR_TYPES`: scalar type tags or `all` (default `all`)
- `JABR_LIB`: explicit prebuilt shared library path (disables auto-build)
- `JABR_AUTO_BUILD`: `0`/`false` disables automatic compilation
- `JABR_REBUILD`: `1`/`true` forces a rebuild in a source checkout
- `JABR_ZIG`: Zig executable (default `zig`)
- `JABR_NATIVE_DIR`: override the `native/` directory location

## Quick start

```cpp
#include <jabr/jabr.hpp>
using namespace jabr;

int main() {
    MatrixF64 A = {{1, 2, 3}, {4, 5, 6}};
    MatrixF64 B = {{1, 0}, {0, 1}, {1, 1}};
    MatrixF64 C = A * B;                // Julia LinearAlgebra-style operators
    MatrixF64 D = linalg::matmul(A, B); // NumPy-style function
    return C(0, 0) == 4 && D(1, 1) == 11 ? 0 : 1;
}
```

See the C++ guide in the repository documentation (`docs/cpp/index.md`) for the full
API reference and runnable example.

## License and API provenance

This wrapper is MIT-licensed (see `LICENSE`) and all implementation code in
`cpp/` was written from scratch for Jabr. Factor objects, accessors and solve
semantics follow Jabr's own MIT-licensed Julia/Zig API and Julia's MIT-licensed
`LinearAlgebra` conventions. NumPy-style function conventions are used for
familiarity and interoperability; NumPy is permissively licensed
(BSD-3-Clause, not copyleft) and is an optional compatibility target rather
than a dependency, and no source code from it is copied or linked into the
wrapper. No GPL or copyleft library was used as API inspiration or consulted
for the implementation.
