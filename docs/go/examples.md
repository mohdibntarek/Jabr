# Full Go example

The complete runnable example is `go/examples/usage/main.go`. From `go/`, run `go run ./examples/usage`.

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

	// Dense factorizations follow a Julia LinearAlgebra-style interface.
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

	// Eigen and singular value decompositions.
	eig, err := ws.EigenSym(A3) // real ascending values, orthonormal vectors
	must(err)
	fmt.Println("eigenvalues =", eig.Values())
	svd, err := ws.SVD(A) // thin: U 2x2, S length 2, Vt 2x3
	must(err)
	svdRec, err := svd.Reconstruct()
	must(err)
	if math.Abs(svdRec.At(1, 2)-6) > 1e-12 {
		panic("unexpected SVD reconstruction")
	}
	rank, err := jabr.MatrixRank(A, -1)
	must(err)
	fmt.Println("singular values =", svd.S(), "rank =", rank)

	fmt.Println("All Go examples passed.")
}
```

See the [quick start](index.md), [matrices](matrices.md),
[operations and BLAS](operations.md), [dense factorizations](factorizations.md)
and [NumPy-style API](numpy.md) guides for walkthroughs of each section.
