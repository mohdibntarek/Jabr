# Jabr for C++

Header-only C++17 bindings to **Jabr**, the self-contained Zig matrix algebra
library (`libjabr`). The wrapper provides dynamic row-major `Matrix<T>` and
`Vector<T>` (with `MatrixF32`, `MatrixF64`, `MatrixC32`, `MatrixC64` and
matching `Vector*` aliases), BLAS levels 1–3, dense Cholesky/LDLT/LU/QR/LQ
factorizations, sparse direct factorizations (`SparseMatrix<T>` in 0-based CSC
format with `SparseCholeskyFactor<T>`, `SparseLDLTFactor<T>`, `SparseLUFactor<T>`
and `SparseQRFactor<T>`), eigen and singular value decompositions, and two APIs:

- **Julia `LinearAlgebra`-style API:** `A.cholesky()`, `A.ldlt()`, `A.lu()`,
  `A.qr()`, `A.lq()`, `A.eigen()`, `A.eigen_sym()`, `A.svd()`, factor objects
  (`L()`, `U()`, `D()`, `Q()`, `R()`, `P()`, `values()`, `vectors()`, `S()`,
  `Vt()`, `solve`, `reconstruct`, `det`), and `solve`, `det`, `inv`,
  `eigvals`, `svdvals`.
- **NumPy-style API:** top-level `jabr::matmul`, `dot`, `vdot`, `outer`,
  `norm`, `slogdet`, `zeros<T>`, `ones<T>`, `eye<T>`, `array<T>`, and the
  array-returning `jabr::linalg::cholesky`, `qr`, `lu`, `lq`, `ldlt`,
  `eig`, `eigh`, `eigvals`, `eigvalsh`, `svd`, `svdvals`, `cond`,
  `matrix_rank`, `pinv`, `solve_triangular`, `solve`, `inv`, `det`.

## Install and build

The wrapper is header-only (`include/jabr/jabr.hpp`) and needs only **C++17**:
the first use builds `libjabr` with the pinned Zig release, downloaded once
into the user cache (`JABR_ZIG` uses your own Zig):

```sh
g++ -std=c++17 -I"$PWD/cpp/include" cpp/examples/usage.cpp -o usage -ldl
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

The header loads `libjabr` dynamically (`dlopen`/`LoadLibraryW`), so no
architecture-specific library name or link flag is needed. On first use it
finds the repository's `native/` directory (next to `cpp/include`, from the
header's absolute compile-time path, or `JABR_NATIVE_DIR`), reuses a fresh
`native/zig-out/lib/libjabr.*`, or runs `zig build lib` automatically. The
default build uses all scalar types (`-Dtypes=all`); set `JABR_TYPES` to
restrict it. Environment controls:

- `JABR_TYPES`: scalar type tags or `all` (default `all`)
- `JABR_LIB`: explicit prebuilt shared library path (disables auto-build)
- `JABR_AUTO_BUILD`: `0`/`false` disables automatic compilation
- `JABR_REBUILD`: `1`/`true` forces a rebuild in a source checkout
- `JABR_ZIG`: Zig executable (default: the pinned Zig, downloaded once; `zig` on `PATH` with `JABR_ZIG_DOWNLOAD=0`)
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

### Sparse factorizations

`SparseMatrix<T>` stores a validated 0-based CSC matrix (`rows`, `cols`,
`colptr`, `rowval`, `nzval`, plus `from_triplets`/`from_dense` helpers).
`SparseCholeskyFactor<T>`, `SparseLDLTFactor<T>`, `SparseLUFactor<T>` and
`SparseQRFactor<T>` own opaque native handles with RAII (move-only, `close()`
releases early) and support repeated `solve(Vector<T>)` and `solve(Matrix<T>)`
(per-column) calls plus `success()`/`info()`. Sparse Cholesky and LDLT read only
the lower triangle (diagonal included); strictly-upper entries are ignored.

```cpp
SparseMatrixF64 S = SparseMatrixF64::from_dense(A);
SparseLUFactor<double> lu(S);
VectorF64 x = lu.solve(b);
```

See the C++ guide in the repository documentation (`docs/cpp/index.md`) for the full
API reference and runnable example.

## License

This wrapper and Jabr are MIT-licensed (see [LICENSE](LICENSE)).
