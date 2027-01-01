package jabr

import (
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"math/rand"
	"strings"
	"testing"
)

func almostEq(a, b, tol float64) bool { return math.Abs(a-b) <= tol }
func cAlmostEq(a, b complex128, tol float64) bool {
	return cmplx.Abs(a-b) <= tol
}

func newWS(t *testing.T) *Workspace[float64] {
	t.Helper()
	ws, err := NewWorkspace[float64](2)
	if err != nil {
		t.Fatalf("NewWorkspace: %v", err)
	}
	t.Cleanup(ws.Close)
	return ws
}

func TestInfoAndTypes(t *testing.T) {
	if err := Load(); err != nil {
		t.Fatal(err)
	}
	v, err := Version()
	if err != nil || v != ABI {
		t.Fatalf("Version = %d, %v", v, err)
	}
	if Path := LibPath(); Path == "" {
		t.Fatal("empty LibPath")
	}
	ok, err := HasType("f64")
	if err != nil || !ok {
		t.Fatalf("HasType(f64) = %v, %v", ok, err)
	}
	tags, err := AvailableTags()
	if err != nil || len(tags) == 0 {
		t.Fatalf("AvailableTags = %v, %v", tags, err)
	}
	size, err := ScalarSize("f64")
	if err != nil || size != 8 {
		t.Fatalf("ScalarSize(f64) = %d, %v", size, err)
	}
	if _, err := ScalarSize("bogus"); err == nil {
		t.Fatal("expected unknown scalar error")
	}
}

func TestWorkspaceLifecycle(t *testing.T) {
	ws := newWS(t)
	if ws.MaxThreads() < 1 {
		t.Fatal("bad max threads")
	}
	ws.Close()
	if _, err := ws.Dot([]float64{1}, []float64{2}); !errors.Is(err, ClosedError) {
		t.Fatalf("expected ClosedError, got %v", err)
	}
	ws.Close() // idempotent
}

func TestGemmAndLayouts(t *testing.T) {
	ws := newWS(t)
	aData := []float64{1, 2, 3, 4, 5, 6}
	bData := []float64{1, 0, 0, 1, 1, 1}
	a, _ := RowMajor(aData, 2, 3, 3)
	b, _ := RowMajor(bData, 3, 2, 2)
	c, err := ws.Mul(a, b)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{4, 5, 10, 11}
	for i, v := range want {
		if c.Data[i] != v {
			t.Fatalf("C[%d] = %g, want %g", i, c.Data[i], v)
		}
	}
	// Zero-copy transpose.
	if a.Transpose().Rows != 3 || a.Transpose().Cols != 2 || a.Transpose().At(2, 1) != 6 {
		t.Fatal("transpose view mismatch")
	}
	// Column-major output with alpha/beta options.
	cData := []float64{0, 0, 0, 0}
	cm, _ := ColMajor(cData, 2, 2, 2)
	if err := ws.Gemm(cm, a, b, 2, 0, &GemmOptions{Threads: 2}); err != nil {
		t.Fatal(err)
	}
	if cm.At(0, 0) != 8 || cm.At(1, 0) != 20 || cm.At(0, 1) != 10 || cm.At(1, 1) != 22 {
		t.Fatalf("col-major gemm wrong: %v", cData)
	}
	// A*A^T.
	g, err := ws.Mul(a, a.Transpose())
	if err != nil {
		t.Fatal(err)
	}
	if g.At(0, 0) != 14 || g.At(0, 1) != 32 || g.At(1, 1) != 77 {
		t.Fatal("A*A^T mismatch")
	}
}

func TestLevel1(t *testing.T) {
	ws := newWS(t)
	x := []float64{1, 2, 3}
	y := []float64{4, 5, 6}
	d, err := ws.Dot(x, y)
	if err != nil || d != 32 {
		t.Fatalf("dot = %v, %v", d, err)
	}
	n, err := ws.Nrm2([]float64{3, 4})
	if err != nil || n != 5 {
		t.Fatalf("nrm2 = %v, %v", n, err)
	}
	sum, err := ws.Asum([]float64{-1, 2, -3})
	if err != nil || sum != 6 {
		t.Fatalf("asum = %v, %v", sum, err)
	}
	idx, err := ws.Iamax([]float64{1, -5, 3})
	if err != nil || idx != 2 {
		t.Fatalf("iamax = %v, %v", idx, err)
	}
	if err := ws.Axpy(2, x, y); err != nil {
		t.Fatal(err)
	}
	if y[0] != 6 || y[2] != 12 {
		t.Fatalf("axpy = %v", y)
	}
	if err := ws.Axpby(1, x, 0.5, y); err != nil {
		t.Fatal(err)
	}
	if y[0] != 4 {
		t.Fatalf("axpby = %v", y)
	}
	z := []float64{1, 1, 1}
	if err := ws.Copy(x, z); err != nil || z[2] != 3 {
		t.Fatalf("copy = %v, %v", z, err)
	}
	if err := ws.Swap(x, z); err != nil || x[0] != 1 || z[0] != 1 {
		t.Fatalf("swap = %v %v %v", x, z, err)
	}
	if err := ws.Scal(3, z); err != nil || z[1] != 6 {
		t.Fatalf("scal = %v, %v", z, err)
	}
	// rot/rotg.
	rx, ry := []float64{1}, []float64{0}
	if err := ws.Rot(rx, ry, 0.5, 0.5); err != nil {
		t.Fatal(err)
	}
	if !almostEq(rx[0], 0.5, 1e-12) || !almostEq(ry[0], -0.5, 1e-12) {
		t.Fatalf("rot = %v %v", rx, ry)
	}
	aOut, c, s, err := ws.Rotg(3.0, 4.0)
	if err != nil || !almostEq(c, 0.6, 1e-12) || !almostEq(s, 0.8, 1e-12) || !almostEq(aOut, 5, 1e-12) {
		t.Fatalf("rotg = %v %v %v %v", aOut, c, s, err)
	}
	// rotm/rotmg.
	param := [5]float64{0, 0.5, -0.5, 0.5, 0.5}
	mx, my := []float64{1, 2}, []float64{3, 4}
	if err := ws.Rotm(mx, my, param); err != nil {
		t.Fatal(err)
	}
	if !almostEq(mx[0], 2.5, 1e-12) || !almostEq(my[0], 2.5, 1e-12) {
		t.Fatalf("rotm = %v %v", mx, my)
	}
	d1, d2, x1, p, err := ws.Rotmg(1, 2, 3, 4)
	if err != nil || len(p) != 5 || d1 == 0 || d2 == 0 || x1 == 0 {
		t.Fatalf("rotmg = %v %v %v %v %v", d1, d2, x1, p, err)
	}
}

func TestLevel2And3(t *testing.T) {
	ws := newWS(t)
	aData := []float64{1, 2, 3, 4, 5, 6}
	a, _ := RowMajor(aData, 2, 3, 3)
	x := []float64{1, 1, 1}
	y := make([]float64, 2)
	if err := ws.Gemv(a, x, y, 1, 0, nil); err != nil {
		t.Fatal(err)
	}
	if y[0] != 6 || y[1] != 15 {
		t.Fatalf("gemv = %v", y)
	}
	// SYRK/GemmT/RankK on symmetric 2x2.
	cData := []float64{0, -1, 0, 0}
	c, _ := RowMajor(cData, 2, 2, 2)
	if err := ws.RankK(c, a, nil, 1, 0, &RankKOptions{Lower: true, Threads: 2}); err != nil {
		t.Fatal(err)
	}
	if c.At(0, 0) != 14 || c.At(1, 0) != 32 || c.At(1, 1) != 77 || c.At(0, 1) != -1 {
		t.Fatalf("rankk = %v", cData)
	}
	// Packed symmetric spmv: S=[1 2; 2 3], upper packed {1,2,3}.
	ap := []float64{1, 2, 3}
	px, py := []float64{1, 1}, make([]float64, 2)
	if err := ws.Spmv(ap, 2, px, py, 1, 0, nil); err != nil {
		t.Fatal(err)
	}
	if py[0] != 3 || py[1] != 5 {
		t.Fatalf("spmv = %v", py)
	}
	// Packed spr + symmetric sr2.
	if err := ws.Spr(ap, 2, []float64{1, 0}, 1, nil); err != nil {
		t.Fatal(err)
	}
	if ap[0] != 2 {
		t.Fatalf("spr = %v", ap)
	}
	// Triangular solve lower.
	lData := []float64{2, 0, 0, 1, 1, 0, 0, 3, 4}
	xData := []float64{1, 0, 0, 1, 1, 1}
	l, _ := RowMajor(lData, 3, 3, 3)
	xx, _ := RowMajor(xData, 3, 2, 2)
	if err := ws.Trsm(l, xx, 1, &TriMatrixOptions{Lower: true}); err != nil {
		t.Fatal(err)
	}
	want := []float64{0.5, 0, -0.5, 1, 0.625, -0.5}
	for i := range want {
		if !almostEq(xData[i], want[i], 1e-12) {
			t.Fatalf("trsm[%d] = %g, want %g", i, xData[i], want[i])
		}
	}
	// Symm and Trmm.
	symData := []float64{2, 1, 1, 3}
	sym, _ := RowMajor(symData, 2, 2, 2)
	bData := []float64{1, 2, 3, 4}
	b, _ := RowMajor(bData, 2, 2, 2)
	cout := make([]float64, 4)
	co, _ := RowMajor(cout, 2, 2, 2)
	if err := ws.Symm(co, sym, b, 1, 0, nil); err != nil {
		t.Fatal(err)
	}
	if co.At(0, 0) != 5 || co.At(1, 1) != 14 {
		t.Fatalf("symm = %v", cout)
	}
	if err := ws.Trmm(sym, b, 1, nil); err != nil {
		t.Fatal(err)
	}
	if b.At(0, 0) != 5 || b.At(1, 1) != 12 {
		t.Fatalf("trmm = %v", bData)
	}
	// Gemmt and Ger.
	gtData := make([]float64, 4)
	gtm, _ := RowMajor(gtData, 2, 2, 2)
	if err := ws.Gemmt(gtm, a, a.Transpose(), 1, 0, nil); err != nil {
		t.Fatal(err)
	}
	if gtm.At(0, 0) != 14 || gtm.At(0, 1) != 32 || gtm.At(1, 0) != 0 {
		t.Fatalf("gemmt = %v", gtData)
	}
	if err := ws.Ger(gtm, []float64{1, 2}, []float64{3, 4}, 1, false); err != nil {
		t.Fatal(err)
	}
	if gtm.At(0, 0) != 17 {
		t.Fatalf("ger = %v", gtData)
	}
}

func randomSPD(n int) *Matrix[float64] {
	// Simple deterministic SPD matrix: tridiagonal 4 on diag, 1 off.
	m := NewMatrix[float64](n, n)
	for i := 0; i < n; i++ {
		m.Set(i, i, 4)
		if i+1 < n {
			m.Set(i, i+1, 1)
			m.Set(i+1, i, 1)
		}
	}
	return m
}

func TestFactorizations(t *testing.T) {
	ws := newWS(t)
	a := randomSPD(4)
	b := []float64{1, 2, 3, 4}

	// Cholesky.
	ch, err := ws.Cholesky(a)
	if err != nil || !ch.Success() {
		t.Fatalf("cholesky: %v", err)
	}
	if d, _ := ch.Det(); !almostEq(d, 209, 1e-10) {
		t.Fatalf("chol det = %v", d)
	}
	sol, err := ch.SolveVec(b)
	if err != nil {
		t.Fatal(err)
	}
	check := NewMatrix[float64](4, 1)
	for i := range sol {
		check.Set(i, 0, sol[i])
	}
	r, _ := ws.Mul(a, check)
	for i := range b {
		if !almostEq(r.At(i, 0), b[i], 1e-10) {
			t.Fatalf("chol solve residual %d: %g", i, r.At(i, 0))
		}
	}
	rec, err := ch.Reconstruct()
	if err != nil || !almostEq(rec.At(0, 0), 4, 1e-10) {
		t.Fatalf("chol reconstruct: %v", err)
	}
	if !almostEq(ch.U().At(1, 0), ch.L().At(0, 1), 1e-12) {
		t.Fatal("U != L^T")
	}

	// LU.
	lu, err := ws.LU(a)
	if err != nil || !lu.Success() {
		t.Fatalf("lu: %v", err)
	}
	sol, err = lu.SolveVec(b)
	if err != nil || !almostEq(4*sol[0]+sol[1], b[0], 1e-10) {
		t.Fatalf("lu solve = %v, %v", sol, err)
	}
	rec, err = lu.Reconstruct()
	if err != nil || !almostEq(rec.At(2, 3), 1, 1e-10) || !almostEq(rec.At(2, 2), 4, 1e-10) {
		t.Fatalf("lu reconstruct = %v", err)
	}
	if d, _ := lu.Det(); !almostEq(d, 209, 1e-10) {
		t.Fatalf("lu det = %v", d)
	}
	// Non-square LU properties.
	rect, err := ws.LU(NewMatrixFromSliceMust([]float64{1, 2, 3, 4, 5, 6}, 2, 3))
	if err != nil {
		t.Fatal(err)
	}
	if l := rect.L(); l.Rows != 2 || l.Cols != 2 || l.At(0, 0) != 1 || !almostEq(l.At(1, 0), 0.25, 1e-12) {
		t.Fatal("rect LU L mismatch")
	}
	if u := rect.U(); u.Rows != 2 || u.Cols != 3 {
		t.Fatal("rect LU U mismatch")
	}

	// LDLT.
	ld, err := ws.LDLT(a)
	if err != nil || !ld.Success() {
		t.Fatalf("ldlt: %v", err)
	}
	sol, err = ld.SolveVec(b)
	if err != nil || !almostEq(4*sol[0]+sol[1], b[0], 1e-10) {
		t.Fatalf("ldlt solve = %v, %v", sol, err)
	}
	rec, err = ld.Reconstruct()
	if err != nil || !almostEq(rec.At(0, 0), 4, 1e-10) {
		t.Fatalf("ldlt reconstruct = %v", err)
	}
	if d, _ := ld.Det(); !almostEq(d, 209, 1e-10) {
		t.Fatalf("ldlt det = %v", d)
	}
	// Unpivoted LDLT.
	ldu, err := ws.LDLTWith(a, LDLTOptions{Unpivoted: true})
	if err != nil || !ldu.Success() {
		t.Fatalf("ldlt unpivoted: %v", err)
	}
	sol, err = ldu.SolveVec(b)
	if err != nil || !almostEq(4*sol[0]+sol[1], b[0], 1e-10) {
		t.Fatalf("ldlt unpivoted solve = %v, %v", sol, err)
	}

	// QR on 2x3 overdetermined? Use square SPD and a tall matrix.
	rectA := NewMatrixFromSliceMust([]float64{2, 1, 0, 1, 3, 1, 0, 1, 4}, 3, 3)
	qr, err := ws.QR(rectA)
	if err != nil || !qr.Success() {
		t.Fatalf("qr: %v", err)
	}
	if q := qr.Q(); q.Rows != 3 || q.Cols != 3 {
		t.Fatal("qr Q shape")
	}
	rec, err = qr.Reconstruct()
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			if !almostEq(rec.At(i, j), rectA.At(i, j), 1e-10) {
				t.Fatalf("qr reconstruct (%d,%d) = %g want %g", i, j, rec.At(i, j), rectA.At(i, j))
			}
		}
	}
	// Least-squares solve on tall 4x2 matrix.
	tall := NewMatrixFromSliceMust([]float64{1, 0, 1, 1, 1, 2, 1, 3}, 4, 2)
	qrTall, err := ws.QR(tall)
	if err != nil {
		t.Fatal(err)
	}
	rhs := []float64{1, 2, 3, 4}
	qsol, err := qrTall.SolveVec(rhs)
	if err != nil || len(qsol) != 2 {
		t.Fatalf("qr tall solve = %v, %v", qsol, err)
	}
	// Pivoted QR.
	qrp, err := ws.QRWith(rectA, QROptions{Pivot: true})
	if err != nil {
		t.Fatal(err)
	}
	pivRec, err := qrp.Reconstruct()
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			if !almostEq(pivRec.At(i, j), rectA.At(i, j), 1e-10) {
				t.Fatalf("pivoted qr reconstruct mismatch")
			}
		}
	}
	if d, err := qrp.Det(); err != nil || math.Abs(float64(d)) < 1e-12 {
		t.Fatalf("pivoted qr det = %v, %v", d, err)
	}

	// LQ.
	lq, err := ws.LQ(NewMatrixFromSliceMust([]float64{1, 2, 3, 4, 5, 6}, 2, 3))
	if err != nil || !lq.Success() {
		t.Fatalf("lq: %v", err)
	}
	a23 := NewMatrixFromSliceMust([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	lqRec, err := lq.Reconstruct()
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 2; i++ {
		for j := 0; j < 3; j++ {
			if !almostEq(lqRec.At(i, j), a23.At(i, j), 1e-10) {
				t.Fatalf("lq reconstruct mismatch")
			}
		}
	}
	lqSol, err := lq.SolveVec([]float64{1, 2})
	if err != nil || len(lqSol) != 3 {
		t.Fatalf("lq solve = %v, %v", lqSol, err)
	}
	// Square LQ determinant/reconstruct.
	lqs, err := ws.LQ(rectA)
	if err != nil {
		t.Fatal(err)
	}
	if d, err := lqs.Det(); err != nil || math.Abs(float64(d)) < 1e-12 {
		t.Fatalf("lq square det = %v, %v", d, err)
	}
}

func NewMatrixFromSliceMust(data []float64, rows, cols int) *Matrix[float64] {
	m, err := NewMatrixFromSlice(data, rows, cols)
	if err != nil {
		panic(err)
	}
	return m
}

func TestLinalgConvenience(t *testing.T) {
	ws := newWS(t)
	a := randomSPD(3)
	b := []float64{1, 2, 3}
	x, err := ws.SolveVec(a, b)
	if err != nil || !almostEq(4*x[0]+x[1], b[0], 1e-10) {
		t.Fatalf("SolveVec: %v, %v", x, err)
	}
	inv, err := ws.Inv(a)
	if err != nil {
		t.Fatal(err)
	}
	prod, err := ws.Mul(a, inv)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			want := 0.0
			if i == j {
				want = 1
			}
			if !almostEq(prod.At(i, j), want, 1e-10) {
				t.Fatalf("A*inv != I at (%d,%d): %g", i, j, prod.At(i, j))
			}
		}
	}
	if d, err := ws.Det(a); err != nil || !almostEq(d, 56, 1e-10) {
		t.Fatalf("det = %v, %v", d, err)
	}
	// Matrix solve with multiple RHS.
	rhs := NewMatrixFromSliceMust([]float64{1, 2, 3, 4, 5, 6}, 3, 2)
	sol, err := ws.Solve(a, rhs)
	if err != nil || sol.Rows != 3 || sol.Cols != 2 {
		t.Fatalf("solve matrix: %v", err)
	}
	// Singular error.
	bad := NewMatrixFromSliceMust([]float64{1, 2, 2, 4}, 2, 2)
	if _, err := ws.SolveVec(bad, []float64{1, 2}); !IsSingular(err) {
		t.Fatalf("expected singular error, got %v", err)
	}
}

func TestComplexIfAvailable(t *testing.T) {
	ok, err := HasType("c64")
	if err != nil {
		t.Fatal(err)
	}
	if !ok {
		t.Skip("libjabr was not compiled with c64")
	}
	ws, err := NewWorkspace[complex128](2)
	if err != nil {
		t.Fatal(err)
	}
	defer ws.Close()
	aData := []complex128{1 + 1i, 0 + 2i, 3 + 0i, 1 - 1i}
	a, _ := RowMajor(aData, 2, 2, 2)
	bData := []complex128{1, 0, 0, 1}
	b, _ := RowMajor(bData, 2, 2, 2)
	c, err := ws.Mul(a, b)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 2; i++ {
		for j := 0; j < 2; j++ {
			if !cAlmostEq(c.At(i, j), a.At(i, j), 1e-12) {
				t.Fatalf("complex mul mismatch")
			}
		}
	}
	d, err := ws.Dotc([]complex128{1 + 1i, 2}, []complex128{3, 4i})
	if err != nil || !cAlmostEq(d, complex(3, 5), 1e-12) {
		t.Fatalf("dotc = %v, %v", d, err)
	}
	// Hermitian positive-definite.
	hData := []complex128{2, 1 + 1i, 1 - 1i, 3}
	h, _ := RowMajor(hData, 2, 2, 2)
	chol, err := ws.Cholesky(h)
	if err != nil {
		t.Fatal(err)
	}
	rec, err := chol.Reconstruct()
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 2; i++ {
		for j := 0; j < 2; j++ {
			if !cAlmostEq(rec.At(i, j), h.At(i, j), 1e-10) {
				t.Fatalf("complex cholesky reconstruct mismatch")
			}
		}
	}
	rhs := []complex128{1 + 2i, 3 - 1i}
	x, err := ws.SolveVec(h, rhs)
	if err != nil {
		t.Fatal(err)
	}
	check := NewMatrix[complex128](2, 1)
	for i := range x {
		check.Set(i, 0, x[i])
	}
	r, err := ws.Mul(h, check)
	if err != nil {
		t.Fatal(err)
	}
	for i := range rhs {
		if !cAlmostEq(r.At(i, 0), rhs[i], 1e-10) {
			t.Fatalf("complex solve mismatch")
		}
	}
	// LDLT Hermitian.
	ld, err := ws.LDLT(h)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ld.SolveVec(rhs); err != nil {
		t.Fatal(err)
	}
	// Complex QR and LQ.
	qr, err := ws.QR(a)
	if err != nil {
		t.Fatal(err)
	}
	rec, err = qr.Reconstruct()
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 2; i++ {
		for j := 0; j < 2; j++ {
			if !cAlmostEq(rec.At(i, j), a.At(i, j), 1e-10) {
				t.Fatalf("complex qr reconstruct mismatch")
			}
		}
	}
	lq, err := ws.LQ(a)
	if err != nil {
		t.Fatal(err)
	}
	rec, err = lq.Reconstruct()
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 2; i++ {
		for j := 0; j < 2; j++ {
			if !cAlmostEq(rec.At(i, j), a.At(i, j), 1e-10) {
				t.Fatalf("complex lq reconstruct mismatch")
			}
		}
	}
	if L, err := Cholesky(h); err != nil {
		t.Fatal(err)
	} else if rec, err := MatMul(L, L.Adjoint()); err != nil {
		t.Fatal(err)
	} else if !cAlmostEq(rec.At(1, 1), h.At(1, 1), 1e-10) {
		t.Fatal("complex NumPy cholesky mismatch")
	}
	if _, _, err := SlogDet(h); err != nil {
		t.Fatal(err)
	}
}

func TestFloat32(t *testing.T) {
	ws, err := NewWorkspace[float32](1)
	if err != nil {
		t.Fatal(err)
	}
	defer ws.Close()
	a, _ := NewMatrixFromSlice([]float32{1, 2, 3, 4}, 2, 2)
	b, _ := NewMatrixFromSlice([]float32{5, 6}, 2, 1)
	c, err := ws.Mul(a, b)
	if err != nil {
		t.Fatal(err)
	}
	if c.At(0, 0) != 17 || c.At(1, 0) != 39 {
		t.Fatalf("float32 mul = %v %v", c.At(0, 0), c.At(1, 0))
	}
	d, err := ws.Dot([]float32{1, 2, 3}, []float32{4, 5, 6})
	if err != nil || d != 32 {
		t.Fatalf("float32 dot = %v, %v", d, err)
	}
}

func TestNumPyAPI(t *testing.T) {
	A := Zeros[float64](2, 2)
	copy(A.Data, []float64{1, 2, 3, 4})
	B := Eye[float64](2)
	C, err := MatMul(A, B)
	if err != nil {
		t.Fatal(err)
	}
	for i := range A.Data {
		if C.Data[i] != A.Data[i] {
			t.Fatalf("MatMul identity mismatch at %d", i)
		}
	}
	D, err := Dot(A, B)
	if err != nil || D.At(1, 1) != 4 {
		t.Fatalf("Dot = %v, %v", D, err)
	}
	if d, err := DotVec([]float64{1, 2, 3}, []float64{4, 5, 6}); err != nil || d != 32 {
		t.Fatalf("DotVec = %v, %v", d, err)
	}
	if d, err := Vdot([]float64{1, 2, 3}, []float64{4, 5, 6}); err != nil || d != 32 {
		t.Fatalf("Vdot = %v, %v", d, err)
	}
	O := Outer([]float64{1, 2}, []float64{3, 4})
	if O.At(0, 0) != 3 || O.At(1, 1) != 8 {
		t.Fatalf("Outer = %v", O.Data)
	}
	if n, err := Norm([]float64{3, 4}); err != nil || n != 5 {
		t.Fatalf("Norm = %v, %v", n, err)
	}
	if n, err := MatrixNorm(A); err != nil || !almostEq(n, math.Sqrt(30), 1e-12) {
		t.Fatalf("MatrixNorm = %v, %v", n, err)
	}
	if tr, err := Trace(A); err != nil || tr != 5 {
		t.Fatalf("Trace = %v, %v", tr, err)
	}
	ones := Ones[float64](2, 3)
	if ones.At(1, 2) != 1 || len(ones.Data) != 6 {
		t.Fatal("Ones")
	}
	if arr, err := Array([]float64{1, 2, 3, 4}, 2, 2); err != nil || arr.At(1, 0) != 3 {
		t.Fatalf("Array = %v, %v", arr, err)
	}
	if y, err := MatMulVec(A, []float64{1, 1}); err != nil || y[0] != 3 || y[1] != 7 {
		t.Fatalf("MatMulVec = %v, %v", y, err)
	}
	if y, err := MatMulRowVec([]float64{1, 1}, A); err != nil || y[0] != 4 || y[1] != 6 {
		t.Fatalf("MatMulRowVec = %v, %v", y, err)
	}

	SPD := NewMatrixFromSliceMust([]float64{4, 1, 0, 1, 4, 1, 0, 1, 4}, 3, 3)
	L, err := Cholesky(SPD)
	if err != nil {
		t.Fatal(err)
	}
	rec, err := MatMul(L, L.Transpose())
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			if !almostEq(rec.At(i, j), SPD.At(i, j), 1e-10) {
				t.Fatal("Cholesky reconstruct mismatch")
			}
		}
	}

	Tall := NewMatrixFromSliceMust([]float64{1, 0, 1, 1, 1, 2, 1, 3}, 4, 2)
	Q, R, err := QR(Tall)
	if err != nil {
		t.Fatal(err)
	}
	qrRec, err := MatMul(Q, R)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 4; i++ {
		for j := 0; j < 2; j++ {
			if !almostEq(qrRec.At(i, j), Tall.At(i, j), 1e-10) {
				t.Fatal("QR reconstruct mismatch")
			}
		}
	}
	if _, _, perm, err := QRPivoted(NewMatrixFromSliceMust([]float64{1, 2, 3, 4, 5, 6}, 2, 3)); err != nil || len(perm) != 3 {
		t.Fatalf("QRPivoted = %v, %v", perm, err)
	}

	P, Llu, U, err := LU(SPD)
	if err != nil {
		t.Fatal(err)
	}
	PL, err := MatMul(P, Llu)
	if err != nil {
		t.Fatal(err)
	}
	luRec, err := MatMul(PL, U)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			if !almostEq(luRec.At(i, j), SPD.At(i, j), 1e-10) {
				t.Fatal("LU reconstruct mismatch")
			}
		}
	}

	A23 := NewMatrixFromSliceMust([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	Llq, Qlq, err := LQ(A23)
	if err != nil {
		t.Fatal(err)
	}
	lqRec, err := MatMul(Llq, Qlq)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 2; i++ {
		for j := 0; j < 3; j++ {
			if !almostEq(lqRec.At(i, j), A23.At(i, j), 1e-10) {
				t.Fatal("LQ reconstruct mismatch")
			}
		}
	}

	Lld, Dld, perm, err := LDLT(SPD)
	if err != nil {
		t.Fatal(err)
	}
	LD, err := MatMul(Lld, Dld)
	if err != nil {
		t.Fatal(err)
	}
	ldRec, err := MatMul(LD, Lld.Transpose())
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			if !almostEq(ldRec.At(i, j), SPD.At(perm[i], perm[j]), 1e-10) {
				t.Fatal("LDLT reconstruct mismatch")
			}
		}
	}

	b := []float64{1, 2, 3}
	if x, err := SolveVec(SPD, b); err != nil || !almostEq(4*x[0]+x[1], 1, 1e-10) {
		t.Fatalf("SolveVec = %v, %v", x, err)
	}
	bm := NewMatrixFromSliceMust(b, 3, 1)
	xm, err := Solve(SPD, bm)
	if err != nil || !almostEq(4*xm.At(0, 0)+xm.At(1, 0), 1, 1e-10) {
		t.Fatal("Solve")
	}
	if inv, err := Inv(SPD); err != nil {
		t.Fatal(err)
	} else if prod, err := MatMul(SPD, inv); err != nil || !almostEq(prod.At(0, 0), 1, 1e-10) {
		t.Fatal("Inv")
	}
	if d, err := Det(SPD); err != nil || !almostEq(d, 56, 1e-10) {
		t.Fatalf("Det = %v, %v", d, err)
	}
	if sign, logabs, err := SlogDet(SPD); err != nil || !almostEq(sign, 1, 1e-10) || !almostEq(logabs, math.Log(56), 1e-10) {
		t.Fatalf("SlogDet = %v %v %v", sign, logabs, err)
	}
	// An infinite pivot keeps its sign (not Inf / Inf = NaN).
	ninf := NewMatrix[float64](2, 2)
	ninf.Set(0, 0, math.Inf(-1))
	ninf.Set(1, 1, 1)
	if sign, logabs, err := SlogDet(ninf); err != nil || sign != -1 || !math.IsInf(logabs, 1) {
		t.Fatalf("SlogDet(-Inf pivot) = %v %v %v", sign, logabs, err)
	}
	// A pivot with an infinite and a NaN part is a NaN pivot.
	infNaN := NewMatrix[complex128](2, 2)
	infNaN.Set(0, 0, complex(math.Inf(1), math.NaN()))
	if sign, logabs, err := SlogDet(infNaN); err != nil || !math.IsNaN(real(sign)) || !math.IsNaN(imag(sign)) || !math.IsNaN(logabs) {
		t.Fatalf("SlogDet(Inf+NaN i pivot) = %v %v %v", sign, logabs, err)
	}

	lower := NewMatrixFromSliceMust([]float64{2, 0, 1, 4}, 2, 2)
	sol, err := SolveTriangular(lower, []float64{2, 5}, &SolveTriangularOptions{Lower: true})
	if err != nil || !almostEq(sol[0], 1, 1e-12) || !almostEq(sol[1], 1, 1e-12) {
		t.Fatalf("SolveTriangular = %v, %v", sol, err)
	}
	solm, err := SolveTriangularMat(lower, NewMatrixFromSliceMust([]float64{2, 4, 5, 6}, 2, 2), &SolveTriangularOptions{Lower: true})
	if err != nil || !almostEq(solm.At(0, 0), 1, 1e-12) || !almostEq(solm.At(1, 1), 1, 1e-12) {
		t.Fatalf("SolveTriangularMat = %v, %v", solm, err)
	}
}

func TestValidationAndSingularDet(t *testing.T) {
	if _, err := NewWorkspace[float64](-1); err == nil {
		t.Fatal("NewWorkspace(-1) should fail")
	}
	ws, err := NewWorkspace[float64](1)
	if err != nil {
		t.Fatal(err)
	}
	defer ws.Close()
	// A singular matrix has determinant zero rather than an error.
	if d, err := Det(NewMatrixFromSliceMust([]float64{1, 2, 2, 4}, 2, 2)); err != nil || d != 0 {
		t.Fatalf("Det(singular) = %v, %v", d, err)
	}
	// Exported shape fields that overrun Data are rejected before any native call.
	short := &Matrix[float64]{Data: make([]float64, 3), Rows: 2, Cols: 2, Ld: 2, Layout: RowMajorLayout}
	c := NewMatrix[float64](2, 2)
	if err := ws.Gemm(c, short, IdentityMatrix[float64](2), 1, 0, nil); err == nil {
		t.Fatal("Gemm with a short Data slice should fail")
	}
	badLd := &Matrix[float64]{Data: make([]float64, 4), Rows: 2, Cols: 2, Ld: 1, Layout: RowMajorLayout}
	if err := ws.Gemm(c, badLd, IdentityMatrix[float64](2), 1, 0, nil); err == nil {
		t.Fatal("Gemm with Ld < cols should fail")
	}
	// Stack-allocatable operands stay valid across the call.
	x := []float64{1, 2, 3}
	if err := ws.Scal(2, x); err != nil || x[2] != 6 {
		t.Fatalf("Scal = %v, %v", x, err)
	}
	// A leading dimension whose span overflows int is rejected.
	huge := &Matrix[float64]{Data: make([]float64, 4), Rows: 3, Cols: 2, Ld: math.MaxInt / 2, Layout: RowMajorLayout}
	if err := ws.Gemm(NewMatrix[float64](3, 2), huge, IdentityMatrix[float64](2), 1, 0, nil); err == nil {
		t.Fatal("Gemm with an overflowing Ld should fail")
	}
	// The optional rank-2k operand is validated too.
	shortB := &Matrix[float64]{Data: make([]float64, 1), Rows: 2, Cols: 2, Ld: 2, Layout: RowMajorLayout}
	if err := ws.RankK(NewMatrix[float64](2, 2), IdentityMatrix[float64](2), shortB, 1, 0, nil); err == nil {
		t.Fatal("RankK with a short b should fail")
	}
	// Outputs may not alias inputs.
	sq := IdentityMatrix[float64](2)
	if err := ws.Gemm(sq, sq, IdentityMatrix[float64](2), 1, 0, nil); err == nil {
		t.Fatal("Gemm with C aliasing A should fail")
	}
	if err := ws.Axpy(1, x, x); err == nil {
		t.Fatal("Axpy with y aliasing x should fail")
	}
	// Disjoint column blocks of one buffer are not aliases.
	buf := make([]float64, 8)
	left, _ := ColMajor(buf, 2, 2, 2)
	right, _ := ColMajor(buf[4:], 2, 2, 2)
	right.Set(0, 0, 1)
	right.Set(1, 1, 1)
	if err := ws.Gemm(left, right, right, 1, 0, nil); err != nil || left.At(1, 1) != 1 {
		t.Fatalf("Gemm on disjoint blocks = %v", err)
	}
	// Interleaved but disjoint blocks (left/right halves of a row-major 4x4)
	// are not aliases; overlapping blocks are.
	buf4 := make([]float64, 16)
	lh, _ := RowMajor(buf4, 4, 2, 4)
	rh, _ := RowMajor(buf4[2:], 4, 2, 4)
	if err := ws.Gemm(rh, lh, IdentityMatrix[float64](2), 1, 0, nil); err != nil {
		t.Fatalf("Gemm on interleaved disjoint blocks = %v", err)
	}
	shifted, _ := RowMajor(buf4[1:], 4, 2, 4)
	if err := ws.Gemm(shifted, lh, IdentityMatrix[float64](2), 1, 0, nil); err == nil {
		t.Fatal("Gemm on overlapping blocks should fail")
	}
	// A row segment beside a block is not an alias of it.
	if err := ws.Gemv(lh, buf4[2:4], make([]float64, 4), 1, 0, nil); err != nil {
		t.Fatalf("Gemv with x beside A = %v", err)
	}
	if err := ws.Gemv(lh, make([]float64, 2), buf4[4:8], 1, 0, nil); err == nil {
		t.Fatal("Gemv with y overlapping A should fail")
	}
	if err := ws.Spmv(make([]float64, 10), math.MaxInt/2+1, x, x, 1, 0, nil); err == nil {
		t.Fatal("Spmv with an overflowing order should fail")
	}
	// Negative sizes and thread counts are errors.
	if err := ws.Gbmv(NewMatrix[float64](1, 3), 3, -1, 0, x, make([]float64, 3), 1, 0, nil); err == nil {
		t.Fatal("Gbmv with negative kl should fail")
	}
	if err := ws.Gemm(c, IdentityMatrix[float64](2), IdentityMatrix[float64](2), 1, 0, &GemmOptions{Threads: -4}); err == nil {
		t.Fatal("Gemm with negative threads should fail")
	}
}

// overlaps must agree with an element-by-element check on random sub-blocks
// of one buffer.
func TestOverlapsMatchesBruteForce(t *testing.T) {
	buf := make([]float64, 64)
	rng := rand.New(rand.NewSource(1))
	mk := func() (*Matrix[float64], map[int]bool) {
		layout := RowMajorLayout
		if rng.Intn(2) == 0 {
			layout = ColMajorLayout
		}
		rows, cols := 1+rng.Intn(4), 1+rng.Intn(4)
		inner, outer := cols, rows
		if layout == ColMajorLayout {
			inner, outer = rows, cols
		}
		ld := inner + rng.Intn(4)
		need := (outer-1)*ld + inner
		off := rng.Intn(len(buf) - need + 1)
		m, err := WrapMatrix(buf[off:], rows, cols, ld, layout)
		if err != nil {
			t.Fatal(err)
		}
		cells := map[int]bool{}
		for o := 0; o < outer; o++ {
			for i := 0; i < inner; i++ {
				cells[off+o*ld+i] = true
			}
		}
		return m, cells
	}
	for trial := 0; trial < 5000; trial++ {
		a, ca := mk()
		b, cb := mk()
		want := false
		for k := range ca {
			if cb[k] {
				want = true
				break
			}
		}
		if got := overlaps(matRegion(a), matRegion(b)); got != want {
			t.Fatalf("trial %d: overlaps = %v, want %v (%+v vs %+v)", trial, got, want, matRegion(a), matRegion(b))
		}
	}
}

func TestPackedOrderOverflowIsAnError(t *testing.T) {
	ws, err := NewWorkspace[float64](1)
	if err != nil {
		t.Fatal(err)
	}
	defer ws.Close()
	for _, n := range []int{math.MaxInt, math.MaxInt / 2} {
		if err := ws.Tpsv([]float64{1}, n, []float64{1}, nil); err == nil {
			t.Fatalf("Tpsv with order %d: expected an error", n)
		}
	}
}

func TestSlogDetZeroAndInfinitePivotIsNaN(t *testing.T) {
	a := NewMatrixFromSliceMust([]float64{math.Inf(1), 0, 0, 0}, 2, 2)
	sign, logabs, err := SlogDet(a)
	if err != nil || !math.IsNaN(sign) || !math.IsNaN(logabs) {
		t.Fatalf("SlogDet = %v, %v, %v; want NaN, NaN", sign, logabs, err)
	}
}

func TestSlogDetOverflowingComplexPivotKeepsDirection(t *testing.T) {
	if ok, err := HasType("c64"); err != nil || !ok {
		t.Skip("libjabr was not compiled with c64")
	}
	a, err := NewMatrixFromSlice([]complex128{complex(1.5e308, 1.5e308)}, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	sign, logabs, err := SlogDet(a)
	want := complex(1/math.Sqrt2, 1/math.Sqrt2)
	if err != nil || cmplx.Abs(sign-want) > 1e-12 || !math.IsInf(logabs, 1) {
		t.Fatalf("SlogDet = %v, %v, %v; want %v, +Inf", sign, logabs, err, want)
	}
}

func sparseTridiag(t *testing.T, n int) *SparseCSC[float64] {
	t.Helper()
	trips := make([]SparseTriplet[float64], 0, 3*n)
	for i := 0; i < n; i++ {
		trips = append(trips, SparseTriplet[float64]{Row: i, Col: i, Value: 4})
		if i+1 < n {
			trips = append(trips,
				SparseTriplet[float64]{Row: i, Col: i + 1, Value: 1},
				SparseTriplet[float64]{Row: i + 1, Col: i, Value: 1},
			)
		}
	}
	a, err := NewSparseCSCFromTriplets(n, n, trips)
	if err != nil {
		t.Fatalf("NewSparseCSCFromTriplets: %v", err)
	}
	return a
}

func checkSparseResidual(t *testing.T, a *SparseCSC[float64], x, b []float64) {
	t.Helper()
	ax, err := a.MulVec(x)
	if err != nil {
		t.Fatalf("SparseCSC.MulVec: %v", err)
	}
	if len(ax) != len(b) {
		t.Fatalf("residual length %d, want %d", len(ax), len(b))
	}
	for i := range b {
		if !almostEq(ax[i], b[i], 1e-9) {
			t.Fatalf("sparse residual row %d: got %g, want %g", i, ax[i], b[i])
		}
	}
}

func TestSparseCholeskyAndLDLT(t *testing.T) {
	ws := newWS(t)
	const n = 5
	a := sparseTridiag(t, n)
	if a.Rows != n || a.Cols != n || a.NNZ() != 3*n-2 {
		t.Fatalf("unexpected sparse shape/nnz: %dx%d nnz=%d", a.Rows, a.Cols, a.NNZ())
	}
	b := []float64{1, 2, 3, 4, 5}

	// Cholesky.
	chol, err := ws.SparseCholesky(a)
	if err != nil {
		t.Fatalf("SparseCholesky: %v", err)
	}
	defer chol.Close()
	if !chol.Success() || chol.Info() != 0 {
		t.Fatalf("cholesky success=%v info=%d", chol.Success(), chol.Info())
	}
	if r, c := chol.Shape(); r != n || c != n {
		t.Fatalf("cholesky shape = %dx%d", r, c)
	}
	x, err := chol.SolveVec(b)
	if err != nil {
		t.Fatalf("SparseCholesky.SolveVec: %v", err)
	}
	if len(x) != n {
		t.Fatalf("solution length %d, want %d", len(x), n)
	}
	checkSparseResidual(t, a, x, b)
	x2, err := chol.SolveVec(b)
	if err != nil {
		t.Fatalf("repeated SparseCholesky.SolveVec: %v", err)
	}
	for i := range x {
		if !almostEq(x[i], x2[i], 1e-12) {
			t.Fatalf("repeated solve mismatch at %d: %g vs %g", i, x[i], x2[i])
		}
	}
	// Matrix right-hand side with two columns.
	rhs := NewMatrix[float64](n, 2)
	for i := 0; i < n; i++ {
		rhs.Set(i, 0, b[i])
		rhs.Set(i, 1, 2*b[i])
	}
	sol, err := chol.Solve(rhs)
	if err != nil {
		t.Fatalf("SparseCholesky.Solve: %v", err)
	}
	if sol.Rows != n || sol.Cols != 2 {
		t.Fatalf("solve shape = %dx%d", sol.Rows, sol.Cols)
	}
	for i := 0; i < n; i++ {
		if !almostEq(sol.At(i, 0), x[i], 1e-9) {
			t.Fatalf("matrix solve col0 row %d = %g, want %g", i, sol.At(i, 0), x[i])
		}
		if !almostEq(sol.At(i, 1), 2*x[i], 1e-9) {
			t.Fatalf("matrix solve col1 row %d = %g, want %g", i, sol.At(i, 1), 2*x[i])
		}
	}

	// LDLT.
	ldlt, err := ws.SparseLDLT(a)
	if err != nil {
		t.Fatalf("SparseLDLT: %v", err)
	}
	if !ldlt.Success() || ldlt.Info() != 0 {
		t.Fatalf("ldlt success=%v info=%d", ldlt.Success(), ldlt.Info())
	}
	if r, c := ldlt.Shape(); r != n || c != n {
		t.Fatalf("ldlt shape = %dx%d", r, c)
	}
	lx, err := ldlt.SolveVec(b)
	if err != nil {
		t.Fatalf("SparseLDLT.SolveVec: %v", err)
	}
	checkSparseResidual(t, a, lx, b)
	lx2, err := ldlt.SolveVec(b)
	if err != nil {
		t.Fatalf("repeated SparseLDLT.SolveVec: %v", err)
	}
	for i := range lx {
		if !almostEq(lx[i], lx2[i], 1e-12) {
			t.Fatalf("repeated LDLT solve mismatch at %d: %g vs %g", i, lx[i], lx2[i])
		}
	}
	lsol, err := ldlt.Solve(rhs)
	if err != nil {
		t.Fatalf("SparseLDLT.Solve: %v", err)
	}
	if lsol.Rows != n || lsol.Cols != 2 {
		t.Fatalf("ldlt solve shape = %dx%d", lsol.Rows, lsol.Cols)
	}
	for i := 0; i < n; i++ {
		if !almostEq(lsol.At(i, 0), lx[i], 1e-9) || !almostEq(lsol.At(i, 1), 2*lx[i], 1e-9) {
			t.Fatalf("ldlt matrix solve mismatch at row %d", i)
		}
	}

	// Close guards double close and rejects further solves.
	if err := ldlt.Close(); err != nil {
		t.Fatalf("SparseLDLT.Close: %v", err)
	}
	if err := ldlt.Close(); err != nil {
		t.Fatalf("SparseLDLT double Close: %v", err)
	}
	if _, err := ldlt.SolveVec(b); !errors.Is(err, ClosedFactorError) {
		t.Fatalf("expected ClosedFactorError, got %v", err)
	}
	if err := chol.Free(); err != nil {
		t.Fatalf("SparseCholesky.Free: %v", err)
	}
	if err := chol.Close(); err != nil {
		t.Fatalf("SparseCholesky.Close after Free: %v", err)
	}
}

func TestSparseLUNonsymmetric(t *testing.T) {
	ws := newWS(t)
	trips := []SparseTriplet[float64]{
		{Row: 0, Col: 0, Value: 4}, {Row: 0, Col: 1, Value: 1},
		{Row: 1, Col: 0, Value: 2}, {Row: 1, Col: 1, Value: 5}, {Row: 1, Col: 2, Value: 1},
		{Row: 2, Col: 1, Value: -1}, {Row: 2, Col: 2, Value: 6}, {Row: 2, Col: 3, Value: 1},
		{Row: 3, Col: 2, Value: 2}, {Row: 3, Col: 3, Value: 7},
	}
	a, err := NewSparseCSCFromTriplets(4, 4, trips)
	if err != nil {
		t.Fatalf("NewSparseCSCFromTriplets: %v", err)
	}
	b := []float64{1, -2, 3, 4.5}
	lu, err := ws.SparseLU(a)
	if err != nil {
		t.Fatalf("SparseLU: %v", err)
	}
	defer lu.Close()
	if !lu.Success() || lu.Info() != 0 {
		t.Fatalf("LU success=%v info=%d", lu.Success(), lu.Info())
	}
	if r, c := lu.Shape(); r != 4 || c != 4 {
		t.Fatalf("LU shape = %dx%d", r, c)
	}
	x, err := lu.SolveVec(b)
	if err != nil {
		t.Fatalf("SparseLU.SolveVec: %v", err)
	}
	checkSparseResidual(t, a, x, b)
	x2, err := lu.SolveVec(b)
	if err != nil {
		t.Fatalf("repeated SparseLU.SolveVec: %v", err)
	}
	for i := range x {
		if !almostEq(x[i], x2[i], 1e-12) {
			t.Fatalf("repeated LU solve mismatch at %d: %g vs %g", i, x[i], x2[i])
		}
	}
	// Matrix RHS with two columns.
	rhs := NewMatrixFromSliceMust([]float64{1, 5, 2, 6, 3, 7, 4, 8}, 4, 2)
	sol, err := lu.Solve(rhs)
	if err != nil {
		t.Fatalf("SparseLU.Solve: %v", err)
	}
	if sol.Rows != 4 || sol.Cols != 2 {
		t.Fatalf("LU solve shape = %dx%d", sol.Rows, sol.Cols)
	}
	for col := 0; col < 2; col++ {
		bc := make([]float64, 4)
		xc := make([]float64, 4)
		for i := 0; i < 4; i++ {
			bc[i] = rhs.At(i, col)
			xc[i] = sol.At(i, col)
		}
		checkSparseResidual(t, a, xc, bc)
	}
}

func TestSparseQRTallLeastSquares(t *testing.T) {
	ws := newWS(t)
	trips := []SparseTriplet[float64]{
		{Row: 0, Col: 0, Value: 1}, {Row: 1, Col: 0, Value: 1},
		{Row: 2, Col: 0, Value: 1}, {Row: 3, Col: 0, Value: 1},
		{Row: 0, Col: 1, Value: 1}, {Row: 2, Col: 1, Value: 1},
		{Row: 4, Col: 1, Value: 1},
		{Row: 1, Col: 2, Value: 1}, {Row: 3, Col: 2, Value: 1},
		{Row: 5, Col: 2, Value: 1},
	}
	a, err := NewSparseCSCFromTriplets(6, 3, trips)
	if err != nil {
		t.Fatalf("NewSparseCSCFromTriplets: %v", err)
	}
	qr, err := ws.SparseQR(a)
	if err != nil {
		t.Fatalf("SparseQR: %v", err)
	}
	defer qr.Close()
	if !qr.Success() || qr.Info() != 0 {
		t.Fatalf("QR success=%v info=%d", qr.Success(), qr.Info())
	}
	if r, c := qr.Shape(); r != 6 || c != 3 {
		t.Fatalf("QR shape = %dx%d", r, c)
	}

	// Exact RHS in the column space recovers the known solution.
	x0 := []float64{1, 2, 3}
	b, err := a.MulVec(x0)
	if err != nil {
		t.Fatal(err)
	}
	x, err := qr.SolveVec(b)
	if err != nil {
		t.Fatalf("SparseQR.SolveVec: %v", err)
	}
	if len(x) != 3 {
		t.Fatalf("QR solution length %d, want 3", len(x))
	}
	for i := range x0 {
		if !almostEq(x[i], x0[i], 1e-9) {
			t.Fatalf("QR solution[%d] = %g, want %g", i, x[i], x0[i])
		}
	}
	checkSparseResidual(t, a, x, b)

	// Arbitrary RHS: least-squares solution satisfies A^T (A x - b) ~ 0.
	b2 := []float64{1, -1, 2, 0.5, 3, -2}
	x2, err := qr.SolveVec(b2)
	if err != nil {
		t.Fatalf("SparseQR.SolveVec arbitrary: %v", err)
	}
	ax2, err := a.MulVec(x2)
	if err != nil {
		t.Fatal(err)
	}
	rvec := make([]float64, len(b2))
	for i := range b2 {
		rvec[i] = ax2[i] - b2[i]
	}
	atr := make([]float64, 3)
	for j := 0; j < a.Cols; j++ {
		for p := a.ColPtr[j]; p < a.ColPtr[j+1]; p++ {
			atr[j] += a.Values[p] * rvec[a.RowVal[p]]
		}
	}
	for j := range atr {
		if math.Abs(atr[j]) > 1e-9 {
			t.Fatalf("normal equation residual[%d] = %g", j, atr[j])
		}
	}

	// Matrix RHS with two columns.
	rhs := NewMatrix[float64](6, 2)
	for i := 0; i < 6; i++ {
		rhs.Set(i, 0, b[i])
		rhs.Set(i, 1, b2[i])
	}
	sol, err := qr.Solve(rhs)
	if err != nil {
		t.Fatalf("SparseQR.Solve: %v", err)
	}
	if sol.Rows != 3 || sol.Cols != 2 {
		t.Fatalf("QR solve shape = %dx%d", sol.Rows, sol.Cols)
	}
	for i := 0; i < 3; i++ {
		if !almostEq(sol.At(i, 0), x[i], 1e-9) {
			t.Fatalf("QR matrix solve col0 row %d mismatch", i)
		}
		if !almostEq(sol.At(i, 1), x2[i], 1e-9) {
			t.Fatalf("QR matrix solve col1 row %d mismatch", i)
		}
	}
	// Repeated solve.
	x2rep, err := qr.SolveVec(b2)
	if err != nil {
		t.Fatal(err)
	}
	for i := range x2 {
		if !almostEq(x2[i], x2rep[i], 1e-9) {
			t.Fatalf("repeated QR solve mismatch at %d", i)
		}
	}
}

func TestSparseInvalidInput(t *testing.T) {
	ws := newWS(t)
	a, err := NewSparseCSC(2, 2, []int{0, 2, 4}, []int{0, 1, 0, 1}, []float64{4, 1, 1, 4})
	if err != nil {
		t.Fatalf("NewSparseCSC: %v", err)
	}
	if a.NNZ() != 4 {
		t.Fatalf("nnz = %d, want 4", a.NNZ())
	}

	// Malformed CSC inputs.
	if _, err := NewSparseCSC(2, 2, []int{0, 2}, []int{0, 1, 0, 1}, []float64{4, 1, 1, 4}); err == nil {
		t.Fatal("expected bad colptr length error")
	}
	if _, err := NewSparseCSC(2, 2, []int{1, 2, 4}, []int{0, 1, 0, 1}, []float64{4, 1, 1, 4}); err == nil {
		t.Fatal("expected bad colptr[0] error")
	}
	// Non-canonical input (unsorted or duplicate rows) is rejected with a
	// pointer to CanonicalizeCSC, which sorts and sums on new slices.
	for _, rows := range [][]int{{1, 0, 1, 0}, {0, 0, 0, 1}, {1, 0, 1, 1}} {
		cp := []int{0, 2, 4}
		if rows[2] == 0 {
			cp = []int{0, 3, 4}
		}
		_, err := NewSparseCSC(2, 2, cp, rows, []float64{4, 1, 1, 4})
		if err == nil || !strings.Contains(err.Error(), "CanonicalizeCSC") {
			t.Fatalf("expected non-canonical error naming CanonicalizeCSC for %v, got %v", rows, err)
		}
	}
	uRows, uVals := []int{1, 0, 0, 1, 0}, []float64{1, 3, 1, 3, 1}
	uns, err := CanonicalizeCSC(2, 2, []int{0, 3, 5}, uRows, uVals)
	if err != nil {
		t.Fatalf("CanonicalizeCSC: %v", err)
	}
	if uRows[0] != 1 || uVals[1] != 3 {
		t.Fatal("CanonicalizeCSC modified the caller's slices")
	}
	if fmt.Sprint(uns.ColPtr, uns.RowVal, uns.Values) != "[0 2 4] [0 1 0 1] [4 1 1 3]" {
		t.Fatalf("CanonicalizeCSC result: %v %v %v", uns.ColPtr, uns.RowVal, uns.Values)
	}
	ulu, err := ws.SparseLU(uns)
	if err != nil {
		t.Fatalf("SparseLU(canonicalized): %v", err)
	}
	ux, err := ulu.SolveVec([]float64{5, 4})
	if err != nil {
		t.Fatalf("SparseLU(canonicalized).SolveVec: %v", err)
	}
	checkSparseResidual(t, uns, ux, []float64{5, 4})
	ulu.Close()
	// NewSparseCSC shares (does not copy) the caller's slices.
	shared := []float64{4, 1, 1, 4}
	sm, _ := NewSparseCSC(2, 2, []int{0, 2, 4}, []int{0, 1, 0, 1}, shared)
	if &sm.Values[0] != &shared[0] {
		t.Fatal("NewSparseCSC copied the values")
	}
	// Lower-only input matches the full matrix; upper-only is rejected.
	lower, _ := NewSparseCSC(2, 2, []int{0, 2, 3}, []int{0, 1, 1}, []float64{4, 1, 3})
	full, _ := NewSparseCSC(2, 2, []int{0, 2, 4}, []int{0, 1, 0, 1}, []float64{4, 1, 1, 3})
	lch, err := ws.SparseCholesky(lower)
	if err != nil {
		t.Fatalf("SparseCholesky(lower): %v", err)
	}
	lx, err := lch.SolveVec([]float64{5, 4})
	if err != nil {
		t.Fatalf("SparseCholesky(lower).SolveVec: %v", err)
	}
	checkSparseResidual(t, full, lx, []float64{5, 4})
	lch.Close()
	upper, _ := NewSparseCSC(2, 2, []int{0, 1, 3}, []int{0, 0, 1}, []float64{4, 1, 3})
	var uerr *Error
	if _, err := ws.SparseCholesky(upper); !errors.As(err, &uerr) || uerr.Status != StatusInvalidArgument {
		t.Fatalf("expected invalid argument for upper-only input, got %v", err)
	}
	if _, err := NewSparseCSC(2, 2, []int{0, 2, 4}, []int{0, 2, 0, 1}, []float64{4, 1, 1, 4}); err == nil {
		t.Fatal("expected out-of-range row error")
	}
	if _, err := NewSparseCSC(2, 2, []int{0, 2, 4}, []int{0, 1, 0, 1}, []float64{4, 1, 1}); err == nil {
		t.Fatal("expected rowval/values mismatch error")
	}
	if _, err := NewSparseCSC(2, 2, []int{0, 2, 3}, []int{0, 1, 0, 1}, []float64{4, 1, 1, 4}); err == nil {
		t.Fatal("expected colptr end mismatch error")
	}

	// Triplet validation and duplicate summing.
	if _, err := NewSparseCSCFromTriplets(2, 2, []SparseTriplet[float64]{{Row: 2, Col: 0, Value: 1}}); err == nil {
		t.Fatal("expected triplet row out of range error")
	}
	if _, err := NewSparseCSCFromTriplets(2, 2, []SparseTriplet[float64]{{Row: 0, Col: 2, Value: 1}}); err == nil {
		t.Fatal("expected triplet col out of range error")
	}
	dup, err := NewSparseCSCFromTriplets(2, 2, []SparseTriplet[float64]{
		{Row: 0, Col: 0, Value: 1},
		{Row: 0, Col: 0, Value: 1},
		{Row: 1, Col: 1, Value: 3},
	})
	if err != nil {
		t.Fatalf("duplicate triplets: %v", err)
	}
	if dup.NNZ() != 2 || dup.Values[0] != 2 || dup.Values[1] != 3 {
		t.Fatalf("duplicate triplets not summed: %v", dup.Values)
	}

	// Manually built malformed CSC is rejected by factor constructors too.
	bad := &SparseCSC[float64]{
		Rows: 2, Cols: 2,
		ColPtr: []int{0, 2, 4},
		RowVal: []int{1, 0, 0, 1},
		Values: []float64{4, 1, 1, 4},
	}
	if _, err := ws.SparseCholesky(bad); err == nil {
		t.Fatal("expected invalid CSC factor error")
	}
	if _, err := ws.SparseCholesky(nil); err == nil {
		t.Fatal("expected nil CSC error")
	}

	// Non-SPD Cholesky.
	indef, err := NewSparseCSCFromTriplets(2, 2, []SparseTriplet[float64]{
		{Row: 0, Col: 0, Value: 1},
		{Row: 1, Col: 1, Value: -1},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ws.SparseCholesky(indef); !IsNotPositiveDefinite(err) {
		t.Fatalf("expected not positive definite error, got %v", err)
	}
	unchecked, err := ws.SparseCholeskyWith(indef, SparseCholeskyOptions{NoCheck: true})
	// The first non-positive pivot (1-based column 2) is reported in Info.
	if err != nil || unchecked.Success() || unchecked.Info() != 2 {
		t.Fatalf("no-check Cholesky: err=%v info=%d", err, unchecked.Info())
	}
	unchecked.Close()

	// Singular LDLT/LU.
	sing, err := NewSparseCSCFromTriplets(2, 2, []SparseTriplet[float64]{
		{Row: 0, Col: 0, Value: 1}, {Row: 0, Col: 1, Value: 1},
		{Row: 1, Col: 0, Value: 1}, {Row: 1, Col: 1, Value: 1},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ws.SparseLDLT(sing); !IsSingular(err) {
		t.Fatalf("expected singular LDLT error, got %v", err)
	}
	if _, err := ws.SparseLU(sing); !IsSingular(err) {
		t.Fatalf("expected singular LU error, got %v", err)
	}

	// Non-square / wide inputs.
	rect, err := NewSparseCSCFromTriplets(3, 2, []SparseTriplet[float64]{
		{Row: 0, Col: 0, Value: 1},
		{Row: 1, Col: 1, Value: 1},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ws.SparseCholesky(rect); err == nil {
		t.Fatal("expected non-square Cholesky error")
	}
	wide, err := NewSparseCSCFromTriplets(2, 3, []SparseTriplet[float64]{
		{Row: 0, Col: 0, Value: 1},
		{Row: 1, Col: 1, Value: 1},
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ws.SparseQR(wide); err == nil {
		t.Fatal("expected wide QR error")
	}

	// Wrong right-hand side dimensions / nil RHS.
	chol, err := ws.SparseCholesky(a)
	if err != nil {
		t.Fatal(err)
	}
	defer chol.Close()
	if _, err := chol.SolveVec([]float64{1}); err == nil {
		t.Fatal("expected RHS length error")
	}
	if _, err := chol.Solve(NewMatrixFromSliceMust([]float64{1, 2, 3}, 3, 1)); err == nil {
		t.Fatal("expected RHS rows error")
	}
	if _, err := chol.Solve(nil); err == nil {
		t.Fatal("expected nil RHS error")
	}

	// Closed workspace.
	ws2, err := NewWorkspace[float64](1)
	if err != nil {
		t.Fatal(err)
	}
	ws2.Close()
	if _, err := ws2.SparseLU(a); !errors.Is(err, ClosedError) {
		t.Fatalf("expected ClosedError, got %v", err)
	}
}

// A shape whose span or size overflows int is an error, not a wrapped
// length that passes the coverage check.
func TestMatrixSizeOverflow(t *testing.T) {
	rows := math.MaxInt/2 + 1
	if _, err := WrapMatrix[float64](nil, rows, 4, 4, RowMajorLayout); err == nil {
		t.Fatal("WrapMatrix accepted a span that overflows int")
	}
	if _, err := WrapMatrix[float64](nil, 4, rows, 4, ColMajorLayout); err == nil {
		t.Fatal("WrapMatrix accepted a column-major span that overflows int")
	}
	if _, err := NewMatrixFromSlice[float64](nil, rows, 4); err == nil {
		t.Fatal("NewMatrixFromSlice accepted dimensions that overflow int")
	}
}

// sparseLUOnStack factors a CSC whose slices are backed by stack arrays after
// recursing depth frames, so a descriptor built from unpinned addresses could
// go stale if the stack grew before the C call (issue #174).
func sparseLUOnStack(t *testing.T, ws *Workspace[float64], depth int) []float64 {
	if depth > 0 {
		var pad [64]byte
		pad[depth%64] = byte(depth)
		x := sparseLUOnStack(t, ws, depth-1)
		_ = pad
		return x
	}
	colptr := [3]int{0, 1, 2}
	rowval := [2]int{0, 1}
	values := [2]float64{2, 4}
	a := &SparseCSC[float64]{Rows: 2, Cols: 2, ColPtr: colptr[:], RowVal: rowval[:], Values: values[:]}
	lu, err := ws.SparseLU(a)
	if err != nil {
		t.Fatalf("SparseLU: %v", err)
	}
	defer lu.Close()
	x, err := lu.SolveVec([]float64{2, 8})
	if err != nil {
		t.Fatalf("SolveVec: %v", err)
	}
	return x
}

func TestSparseFactorsPinStackSlices(t *testing.T) {
	ws := newWS(t)
	for _, depth := range []int{0, 100, 2000} {
		x := sparseLUOnStack(t, ws, depth)
		if !almostEq(x[0], 1, 1e-12) || !almostEq(x[1], 2, 1e-12) {
			t.Fatalf("depth %d: x = %v, want [1 2]", depth, x)
		}
	}
	// Every sparse factor constructor pins its operand.
	colptr := [3]int{0, 1, 2}
	rowval := [2]int{0, 1}
	values := [2]float64{2, 4}
	a := &SparseCSC[float64]{Rows: 2, Cols: 2, ColPtr: colptr[:], RowVal: rowval[:], Values: values[:]}
	if f, err := ws.SparseCholesky(a); err != nil {
		t.Fatalf("SparseCholesky: %v", err)
	} else {
		f.Close()
	}
	if f, err := ws.SparseLDLT(a); err != nil {
		t.Fatalf("SparseLDLT: %v", err)
	} else {
		f.Close()
	}
	if f, err := ws.SparseQR(a); err != nil {
		t.Fatalf("SparseQR: %v", err)
	} else {
		f.Close()
	}
}
