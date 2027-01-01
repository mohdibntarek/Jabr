# Jabr for Go

Bindings to **Jabr**, the self-contained Zig matrix algebra library (`libjabr`).
The package provides generic row- or column-major matrices and workspaces for
`float32`, `float64`, `complex64` and `complex128`, BLAS levels 1–3, dense
Cholesky/LDLT/LU/QR/LQ factorizations, eigen and singular value
decompositions, and two complementary APIs over the same kernels:

- **Julia `LinearAlgebra`-style API:** `Workspace[T]` methods and factor objects
  (`Cholesky`, `LDLT`, `LU`, `QR`, `LQ`, `EigenSym`, `Eigen`, `SVD`, `Mul`,
  `Solve`, `Inv`, `Det`, ...).
- **NumPy-style API:** package-level free functions (`MatMul`, `Dot`, `Vdot`,
  `Outer`, `Norm`, `Solve`, `Inv`, `Det`, `SlogDet`, `Cholesky`, `QR`, `LU`,
  `LQ`, `LDLT`, `Eig`, `Eigh`, `SVD`, `SVDVals`, `Cond`, `MatrixRank`, `Pinv`,
  `SolveTriangular`, ...).

## Install

From a checkout of this repository, the `go/` directory is a Go module
(`github.com/mohdibntarek/Jabr/go`) and needs only **Go 1.22+** with a C compiler
for cgo (or `export CC="$(sh native/tools/fetch-zig.sh) cc"` to use the pinned
Zig as one); the first `Load` builds `libjabr` with the pinned Zig release,
downloaded once into the user cache:

```sh
cd Jabr/go
go test ./...
go run ./examples/usage
```

To use it from another Go module, point a `replace` directive at the checkout's
`go/` directory:

```go
require github.com/mohdibntarek/Jabr/go v0.0.0
replace github.com/mohdibntarek/Jabr/go => ../Jabr/go
```

## Seamless Zig building

The package loads `libjabr` dynamically with `dlopen`/`LoadLibrary`, so it works
on any architecture Zig supports without architecture-specific link flags. On
first use it finds the repository's `native/` directory (next to `go/`, from the
source file's absolute compile-time path, or `JABR_NATIVE_DIR`), reuses a fresh
`native/zig-out/lib/libjabr.*`, or runs `zig build lib` automatically. The
default build uses all scalar types (`-Dtypes=all`); set `JABR_TYPES` to
restrict it (for example `JABR_TYPES=f32,f64`). Environment controls mirror
the Julia/Python wrappers:

- `JABR_TYPES`: scalar type tags or `all` (default `all`)
- `JABR_LIB`: explicit prebuilt shared library path (disables auto-build)
- `JABR_AUTO_BUILD`: `0`/`false` disables automatic compilation
- `JABR_REBUILD`: `1`/`true` forces a rebuild in a source checkout
- `JABR_ZIG`: Zig executable (default: the pinned Zig, downloaded once; `zig` on `PATH` with `JABR_ZIG_DOWNLOAD=0`)
- `JABR_NATIVE_DIR`: override the `native/` directory location

## Quick start

```go
package main

import (
    "fmt"

    jabr "github.com/mohdibntarek/Jabr/go"
)

func main() {
    ws, err := jabr.NewWorkspaceDefault[float64]()
    if err != nil {
        panic(err)
    }
    defer ws.Close()

    A, _ := jabr.NewMatrixFromSlice([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
    B, _ := jabr.NewMatrixFromSlice([]float64{1, 0, 0, 1, 1, 1}, 3, 2)
    C, err := ws.Mul(A, B) // Julia LinearAlgebra-style
    if err != nil {
        panic(err)
    }
    D, err := jabr.MatMul(A, B) // NumPy-style
    if err != nil {
        panic(err)
    }
    fmt.Println(C.At(0, 0), D.At(1, 1))
}
```

See the Go guide in the repository documentation (`docs/go/index.md`) for the full
API reference and runnable example.

## License

This wrapper and Jabr are MIT-licensed (see [LICENSE](LICENSE)).
