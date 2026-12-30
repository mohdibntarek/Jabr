# Go bindings

The Go package wraps **Jabr's Zig implementation** (`libjabr`) through its C
ABI. It provides generic dense matrices for `float32`, `float64`, `complex64`
and `complex128`, BLAS levels 1–3, dense Cholesky, LDLT, LU, QR and LQ
factorizations, and a LinearAlgebra-style surface (`Mul`, `Solve`, `Inv`,
`Det`, `Cholesky`, `QR`, ...). The API follows Julia's MIT-licensed
`LinearAlgebra` conventions where they fit Go's idioms.

The wrapper lives in `go/` and imports as `github.com/mohdibntarek/Jabr/go`.

## Requirements and installation

- **Go 1.22+**
- **Zig 0.17+** for the automatic native build (or a prebuilt `libjabr`)
- **Git 2.29+** to clone the repository (it uses Git's SHA-256 object format)

```sh
git clone https://github.com/mohdibntarek/Jabr.git
cd Jabr/go
go test ./...             # builds libjabr on first use, then runs the tests
go run ./examples/usage   # runs the complete example below
```

To use it from another Go module, add the `go/` directory of a checkout as a
module (for example with a `replace` directive) and import
`github.com/mohdibntarek/Jabr/go`. The package is cgo-based and needs a C
compiler; on Linux the package's cgo directives link `-ldl`.

## Automatic Zig build and cross-architecture support

The package loads `libjabr` dynamically at runtime with `dlopen`
(`LoadLibrary` on Windows), so nothing assumes a particular OS, CPU
architecture or link-time library filename. On first use (or `jabr.Load()`):

1. If `JABR_LIB` points at a shared library (or a directory containing one),
   that library is used directly.
2. Otherwise the wrapper locates the repository's `native/` directory (from
   the Go source file path, the working directory or `JABR_NATIVE_DIR`), checks
   `native/zig-out/lib/libjabr.*`, and compares its mtime against
   `native/src/**/*.zig`, `build.zig` and `jabr.h`. A fresh existing library is
   reused even if it was built manually without a marker; if `JABR_TYPES` is
   set explicitly, the marker must match.
3. If the library is missing or stale, it runs
   `zig build lib -Dtypes=<types>` in `native/`, using `JABR_ZIG` (default
   `zig`) and `JABR_TYPES` (default `all`, matching the Zig C ABI; set
   `JABR_TYPES=f32,f64` to restrict it). The native build uses Zig's host
   target, so it works on x86-64, aarch64, RISC-V and other Zig targets
   without wrapper changes.

Environment controls parallel the Julia and Python wrappers: `JABR_LIB`
(explicit prebuilt library, disables auto-build), `JABR_AUTO_BUILD=0`/`false`
(disable automatic compilation), `JABR_REBUILD=1`/`true` (force a rebuild in a
source checkout), `JABR_ZIG`, `JABR_TYPES` and `JABR_NATIVE_DIR`. If automatic
rebuilding fails while an existing library is present, the existing library is
used. Requesting a scalar type that was not compiled into `libjabr` returns an
error explaining how to rebuild with `-Dtypes=all`.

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
}
```

## API overview

### Library information

`jabr.Load()`, `jabr.LibPath()`, `jabr.Version()` (ABI version `3`),
`jabr.HasType(tag)`, `jabr.AvailableTags()`, `jabr.ScalarSize(tag)` and
`jabr.ScalarAlign(tag)` expose the C ABI metadata. Supported Go scalar types
are `float32` (`f32`), `float64` (`f64`), `complex64` (`c32`) and
`complex128` (`c64`).

### Matrices

`Matrix[T]` is a strided dense matrix with fields `Data []T`, `Rows`, `Cols`,
`Ld` and `Layout` (`RowMajorLayout` or `ColMajorLayout`). Element `(i, j)` is
`Data[i*Ld+j]` for row-major or `Data[j*Ld+i]` for column-major.

- Constructors: `NewMatrix`, `NewMatrixLayout`, `NewMatrixFromSlice`,
  `RowMajor`/`ColMajor` (zero-copy wrappers over a slice), `WrapMatrix` and
  `IdentityMatrix`.
- Methods: `At`, `Set`, `Shape`, `Clone`, `Transpose` (zero-copy view),
  `Conjugate` and `Adjoint`.
- Vectors are ordinary contiguous slices (`[]T`); the wrapper creates the C
  `jabr_vector` descriptors with stride 1. Use the raw C ABI for strided
  vectors, band storage and packed storage.

### Workspace and BLAS

`NewWorkspace` (generic over `T`, taking a `maxThreads` argument) creates a workspace (0 or negative is clamped to
1 by libjabr) and `NewWorkspaceDefault[T]()` sizes it from `GOMAXPROCS`.
`Close()` releases it; calls on a closed workspace return `ClosedError`. Calls
on one workspace are serialized with a mutex, so a `Workspace` is safe to share
between goroutines.

Methods follow the C ABI names (`Gemm`, `Gemmt`, `RankK`, `Symm`, `Trmm`,
`Trsm`, `Gemv`, `Gbmv`, `Symv`, `Sbmv`, `Spmv`, `Trmv`, `Trsv`, `Tbmv`,
`Tbsv`, `Tpmv`, `Tpsv`, `Ger`, `Syr`, `Spr`, `Syr2`, `Spr2`, `Spmm`, `Tpmm`,
`Tpsm` and the level-1 verbs `Dot`, `Dotc`, `Nrm2`, `Asum`, `Iamax`, `Axpy`,
`Axpby`, `Scal`, `Copy`, `Swap`, `Rot`, `Rotg`, `Rotm`, `Rotmg`). Options are
passed in small structs whose zero values are the standard defaults: upper
triangle, left side, checked factorizations, pivoted LDLT, one thread. See
`GemmOptions`, `GemmtOptions`, `RankKOptions`, `SymmOptions`,
`TriMatrixOptions`, `GemvOptions`, `SymvOptions`, `TriVecOptions`,
`SymOptions` and `SpmmOptions`.

### LinearAlgebra-style interface and factorizations

- `ws.Mul(A, B)`, `ws.Solve(A, B)`, `ws.SolveVec(A, b)`, `ws.Inv(A)`,
  `ws.Det(A)` and `ws.Norm(x)` are the standard dense conveniences.
- `ws.Cholesky(A)` / `ws.CholeskyWith(A, CholeskyOptions)`,
  `ws.LDLT(A)` / `ws.LDLTWith(A, LDLTOptions)`,
  `ws.LU(A)` / `ws.LUWith(A, LUOptions)`,
  `ws.QR(A)` / `ws.QRWith(A, QROptions)`, and
  `ws.LQ(A)` / `ws.LQWith(a, LQOptions)` return factor objects.
- Factors expose `Success`, `Info`, `Factors`, `Solve`, `SolveVec`,
  `Reconstruct`, `Det`, plus factor-specific accessors: `L`/`U` (Cholesky and
  LU), `L`/`D`/`P`/`Block2`/`Hermitian` (LDLT), `L`/`U`/`P`/`IPiv` (LU),
  `Q`/`QFull`/`R`/`Tau`/`P`/`Pivoted` (QR), and `L`/`Q`/`QR` (LQ).

### NumPy-style API

Package-level functions provide the NumPy-style counterpart on top of the same
kernels and a shared default workspace (use an explicit `Workspace` when you
want to control threads or lifetime):

- Array creation: `Zeros`, `Ones`, `Eye`, `Array`.
- Products and inner products: `MatMul`, `MatMulVec`, `MatMulRowVec`, `Dot`,
  `DotVec`, `Vdot`, `Outer`.
- Norms and reductions: `Norm`, `MatrixNorm`, `Trace`.
- Linear algebra: `Solve`, `SolveVec`, `Inv`, `Det`, `SlogDet`, `Cholesky`,
  `QR`, `QRPivoted`, `LU`, `LQ`, `LDLT`, `SolveTriangular` and
  `SolveTriangularMat`.

```go
A, _ := jabr.Array([]float64{4, 1, 1, 3}, 2, 2)
b := []float64{1, 2}
x, _ := jabr.SolveVec(A, b)
det, _ := jabr.Det(A)
L, _ := jabr.Cholesky(A)
Q, R, _ := jabr.QR(A)
P, Llu, U, _ := jabr.LU(A)
_ = x
_ = det
_ = L
_ = Q
_ = R
_ = P
_ = Llu
_ = U
```

Errors are returned as `*jabr.Error` with `Op`, `Status` and `Info` (the
1-based pivot position for `StatusSingular` or `StatusNotPositiveDefinite`).
Use `IsSingular(err)`, `IsNotPositiveDefinite(err)` or `errors.Is(err,
jabr.ClosedError)`.

## Full example

The complete runnable example is `go/examples/usage/main.go`. From `go/`, run
`go run ./examples/usage`.

```go
// Jabr Go usage example. From the repository root:
//
//	cd go && go run ./examples/usage
//
// The Zig library is built and loaded automatically if it is missing or stale.
package main

import (
	"fmt"
	"math"

	jabr "github.com/mohdibntarek/Jabr/go"
)

func must(err error) {
	if err != nil {
		panic(err)
	}
}

func main() {
	ws, err := jabr.NewWorkspaceDefault[float64]()
	must(err)
	defer ws.Close()

	fmt.Println("libjabr:", jabr.LibPath(), "max threads:", ws.MaxThreads())

	// Row-major 2x3 and 3x2 matrices; slices are wrapped zero-copy.
	aData := []float64{1, 2, 3, 4, 5, 6}
	bData := []float64{1, 0, 0, 1, 1, 1}
	A, err := jabr.RowMajor(aData, 2, 3, 3)
	must(err)
	B, err := jabr.RowMajor(bData, 3, 2, 2)
	must(err)

	// Matrix product, transpose view, and in-place GEMM options.
	C, err := ws.Mul(A, B)
	must(err)
	fmt.Printf("A * B = [%g %g; %g %g]\n", C.At(0, 0), C.At(0, 1), C.At(1, 0), C.At(1, 1))
	if C.At(0, 0) != 4 || C.At(1, 1) != 11 {
		panic("unexpected product")
	}
	G, err := ws.Mul(A, A.Transpose())
	must(err)
	fmt.Printf("A * A^T = [%g %g; %g %g]\n", G.At(0, 0), G.At(0, 1), G.At(1, 0), G.At(1, 1))

	// BLAS level 1 and triangular solve.
	x := []float64{1, 2, 3}
	y := []float64{4, 5, 6}
	dot, err := ws.Dot(x, y)
	must(err)
	fmt.Println("dot =", dot)
	nrm, err := ws.Nrm2(x)
	must(err)
	if math.Abs(nrm-3.7416573867739413) > 1e-12 {
		panic("unexpected norm")
	}
	Ldata := []float64{2, 0, 1, 4}
	Xdata := []float64{2, 4, 5, 6}
	L, err := jabr.RowMajor(Ldata, 2, 2, 2)
	must(err)
	X, err := jabr.RowMajor(Xdata, 2, 2, 2)
	must(err)
	// Solve L * X = B in place for lower-triangular L.
	must(ws.Trsm(L, X, 1, &jabr.TriMatrixOptions{Lower: true, Threads: 2}))
	fmt.Printf("L^-1 B = [%g %g; %g %g]\n", X.At(0, 0), X.At(0, 1), X.At(1, 0), X.At(1, 1))

	// Dense factorizations follow a LinearAlgebra-style interface.
	spdData := []float64{4, 1, 0, 1, 4, 1, 0, 1, 4}
	A3, err := jabr.RowMajor(spdData, 3, 3, 3)
	must(err)
	chol, err := ws.Cholesky(A3)
	must(err)
	det, err := chol.Det()
	must(err)
	fmt.Println("Cholesky det =", det, "L[0,0] =", chol.L().At(0, 0))
	rhs := []float64{1, 2, 3}
	sol, err := chol.SolveVec(rhs)
	must(err)
	fmt.Println("Cholesky solve =", sol)
	rec, err := chol.Reconstruct()
	must(err)
	if math.Abs(rec.At(1, 1)-4) > 1e-12 {
		panic("unexpected reconstruction")
	}

	// Generic LU solve, inverse and determinant.
	solved, err := ws.SolveVec(A3, rhs)
	must(err)
	fmt.Println("LU solve =", solved)
	inv, err := ws.Inv(A3)
	must(err)
	fmt.Println("inv[0,0] =", inv.At(0, 0))

	// QR, pivoted QR and LQ.
	Q, err := ws.QR(A)
	must(err)
	R := Q.R()
	fmt.Println("QR R[0,0] =", R.At(0, 0))
	piv, err := ws.QRWith(A, jabr.QROptions{Pivot: true})
	must(err)
	fmt.Println("QR pivoted permutation =", piv.P())
	lq, err := ws.LQ(A)
	must(err)
	lqRec, err := lq.Reconstruct()
	must(err)
	if math.Abs(lqRec.At(0, 2)-3) > 1e-12 {
		panic("unexpected LQ reconstruction")
	}

	fmt.Println("All Go examples passed.")
}
```

## License and provenance

The Go wrapper is MIT-licensed. Its implementation was written from scratch for
Jabr; factor objects and solve semantics follow Jabr's own MIT-licensed
Julia/Zig API and Julia's MIT-licensed `LinearAlgebra` conventions. NumPy-style
function conventions are used for familiarity and interoperability; NumPy is
permissively licensed (BSD-3-Clause, not copyleft) and is an optional
compatibility target rather than a dependency, and no source code from it is
copied or linked into the wrapper. No GPL or copyleft library was used as API
inspiration or consulted.
