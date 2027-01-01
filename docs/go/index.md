# Go quick start

The Go package wraps **Jabr's Zig implementation** (`libjabr`) through its C
ABI. It provides generic dense matrices for `float32`, `float64`, `complex64`
and `complex128`, BLAS levels 1–3, dense Cholesky, LDLT, LU, QR and LQ
factorizations, eigen and singular value decompositions, a Julia `LinearAlgebra`-style workspace API, and a NumPy-style
free-function API over the same kernels. The API follows Julia's `LinearAlgebra` conventions where they fit Go's idioms.

The wrapper lives in `go/` and imports as
`github.com/mohdibntarek/Jabr/go`.

## Requirements

- **Go 1.22+** and a C compiler for cgo (on Linux its directives link `-ldl`).
  Without one, the pinned Zig doubles as the C compiler:
  `export CC="$(sh native/tools/fetch-zig.sh) cc"` (it downloads Zig on first
  use).
- **Nothing else for the library**: the first `Load` builds `libjabr` with the
  Zig release Jabr pins (about 55 MB, or 100 MB on Windows; downloaded once into the user cache (or `JABR_CACHE_DIR`, a directory only you can write to) and
  checked against its SHA-256 in `native/tools/zig-pins.txt`); set `JABR_ZIG` to
  use your own Zig 0.17+, or `JABR_ZIG_DOWNLOAD=0` to use the `zig` on `PATH`. A
  prebuilt library can be selected with `JABR_LIB`.
- **Git 2.29+** to clone the repository (it uses Git's SHA-256 object format)

## Install and build

From a checkout of the repository:

```sh
git clone https://github.com/mohdibntarek/Jabr.git
cd Jabr/go
go test ./...             # builds libjabr on first use, then runs the tests
go run ./examples/usage   # runs the complete example
```

To use it from another Go module, point a `require`/`replace` pair at the
checkout's `go/` directory:

```go
require github.com/mohdibntarek/Jabr/go v0.0.0
replace github.com/mohdibntarek/Jabr/go => ../Jabr/go
```

## Automatic Zig build and cross-architecture support

The package loads `libjabr` dynamically at runtime with `dlopen`
(`LoadLibrary` on Windows), so nothing assumes a particular OS, CPU
architecture or link-time library filename. On first use (or `jabr.Load()`):

1. If `JABR_LIB` points at a shared library (or a directory containing one),
   that library is used directly.
2. Otherwise the wrapper uses the repository's `native/` directory next to
   `go/` (from the Go source file's absolute compile-time path, so not with
   `-trimpath`), or `JABR_NATIVE_DIR`. It never searches the working
   directory, the executable's directory or other parent directories, where
   anyone could plant a `native/` tree. That path is the build machine's, so a discovered tree, its parent and the
   directories above them must be owned by you (or root) and not writable by
   other users (on Windows: owned by you, Administrators, SYSTEM or TrustedInstaller, and
   not writable by anyone else under their access control lists, on a local
   drive rather than a network share), or loading fails with an error naming `JABR_NATIVE_DIR` and
   `JABR_LIB`. It then checks
   `native/zig-out/lib/libjabr.*`, and compares its mtime against
   `native/src/**/*.zig`, `build.zig` and `jabr.h`. A fresh existing library is
   reused even if it was built manually without a marker; if `JABR_TYPES` is
   set explicitly, the marker must match.
3. If the library is missing or stale, it runs
   `zig build lib -Dtypes=<types>` in `native/`, using `JABR_ZIG` (default: the pinned Zig, downloaded once;
   `zig` on `PATH` with `JABR_ZIG_DOWNLOAD=0`) and `JABR_TYPES` (default `all`, matching the Zig C ABI). The native
   build uses Zig's host target, so it works on x86-64, aarch64, RISC-V and
   other Zig targets without wrapper changes.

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
`native/zig-out/lib/libjabr.types`. If a needed rebuild fails (including when Zig is missing), loading stops with an error rather than using the existing, older library; with automatic builds disabled an existing library is used as is, unless it lacks a scalar type that an explicit `JABR_TYPES` requests. Requesting a scalar
type that was not compiled into `libjabr` returns an error explaining how to
rebuild with `-Dtypes=all`.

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
    C, err := ws.Mul(A, B) // C = A * B
    if err != nil {
        panic(err)
    }
    fmt.Println(C.At(0, 0), C.At(1, 1)) // 4 11

    // The NumPy-style free-function API uses a shared default workspace.
    D, err := jabr.MatMul(A, B)
    if err != nil {
        panic(err)
    }
    fmt.Println(D.At(0, 1), D.At(1, 0)) // 5 10
}
```

## Scalar types and availability

`Scalar` is implemented for `float32` (`f32`), `float64` (`f64`), `complex64`
(`c32`) and `complex128` (`c64`). Complex matrices expose conjugate and
adjoint operations; real and complex types can be used through the same
generic `Matrix[T]`, `Workspace[T]` and factor APIs.

`jabr.Load()`, `jabr.LibPath()`, `jabr.Version()` (ABI version `4`),
`jabr.HasType(tag)`, `jabr.AvailableTags()`, `jabr.ScalarSize(tag)` and
`jabr.ScalarAlign(tag)` expose the C ABI metadata:

```go
if err := jabr.Load(); err != nil {
    panic(err)
}
fmt.Println(jabr.LibPath(), jabr.Version())
tags, _ := jabr.AvailableTags()
fmt.Println("compiled scalar types:", tags)
ok, _ := jabr.HasType("c64")
```

## Next steps

1. [Matrices, vectors and layouts](matrices.md): `Matrix[T]` fields,
   constructors, zero-copy wrapping, padded leading dimensions, transpose and
   conjugate operations, vectors and scalar types.
2. [Operations and BLAS](operations.md): workspaces, `Mul`/`Solve`/`Inv`,
   explicit BLAS levels 1–3, options, threads and errors.
3. [Dense and sparse factorizations](factorizations.md): Cholesky, LDLT, LU, QR, LQ,
   eigen and SVD factors, solves, reconstruction, determinants and status handling.
4. [NumPy-style API](numpy.md): package-level array, product, norm,
   factorization, `Eig`/`Eigh`/`SVD`, `Cond`/`MatrixRank`/`Pinv` and
   triangular-solve functions.
5. [Full Go example](examples.md): one complete runnable program.

## License

This wrapper and Jabr are MIT-licensed (see [LICENSE](../../go/LICENSE)).
