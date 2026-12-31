package jabr

import (
	"math"
	"testing"
)

func mustMatrix(t *testing.T, data []float64, rows, cols int) *Matrix[float64] {
	t.Helper()
	m, err := NewMatrixFromSlice(data, rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func maxDiff[T Scalar](a, b *Matrix[T]) float64 {
	d := 0.0
	for i := 0; i < a.Rows; i++ {
		for j := 0; j < a.Cols; j++ {
			d = math.Max(d, absScalar(a.At(i, j)-b.At(i, j)))
		}
	}
	return d
}

func TestSpectral(t *testing.T) {
	ws := newWS(t)
	sym := mustMatrix(t, []float64{2, 1, 0, 1, 3, 1, 0, 1, 4}, 3, 3)
	es, err := ws.EigenSym(sym)
	if err != nil {
		t.Fatal(err)
	}
	w := es.Values()
	if !es.Hermitian() || !(w[0] <= w[1] && w[1] <= w[2]) {
		t.Fatalf("EigenSym values %v", w)
	}
	rec, err := es.Reconstruct()
	if err != nil || maxDiff(rec, sym) > 1e-10 {
		t.Fatalf("EigenSym reconstruct: %v", err)
	}
	wl, err := ws.EigvalsSym(sym, EigenOptions{Lower: true})
	if err != nil || !almostEq(wl[2], w[2], 1e-12) {
		t.Fatalf("EigvalsSym %v %v", wl, err)
	}

	rot := mustMatrix(t, []float64{0, -1, 1, 0}, 2, 2)
	eg, err := ws.Eigen(rot)
	if err != nil {
		t.Fatal(err)
	}
	vals := eg.Values()
	if eg.Hermitian() || !cAlmostEq(vals[0], complex(0, 1), 1e-12) || !cAlmostEq(vals[1], complex(0, -1), 1e-12) {
		t.Fatalf("Eigen values %v", vals)
	}
	if ok, _ := HasType("c64"); ok {
		crec, err := eg.Reconstruct()
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < 2; i++ {
			for j := 0; j < 2; j++ {
				if !cAlmostEq(crec.At(i, j), complex(rot.At(i, j), 0), 1e-10) {
					t.Fatalf("Eigen reconstruct %v", crec)
				}
			}
		}
	}
	if ev, err := ws.Eigvals(rot); err != nil || len(ev) != 2 {
		t.Fatalf("Eigvals %v %v", ev, err)
	}

	a := mustMatrix(t, []float64{3, 2, 2, 2, 3, -2}, 2, 3)
	sv, err := ws.SVD(a)
	if err != nil {
		t.Fatal(err)
	}
	if sv.Full() || sv.U().Cols != 2 || sv.Vt().Rows != 2 {
		t.Fatal("thin SVD shapes")
	}
	s := sv.S()
	if !almostEq(s[0], 5, 1e-12) || !almostEq(s[1], 3, 1e-12) {
		t.Fatalf("SVD values %v", s)
	}
	if rec, err := sv.Reconstruct(); err != nil || maxDiff(rec, a) > 1e-10 {
		t.Fatalf("SVD reconstruct %v", err)
	}
	full, err := ws.SVDWith(a, SVDOptions{Full: true})
	if err != nil || !full.Full() || full.Vt().Rows != 3 || full.V().Cols != 3 {
		t.Fatalf("full SVD %v", err)
	}
	if rec, err := full.Reconstruct(); err != nil || maxDiff(rec, a) > 1e-10 {
		t.Fatalf("full SVD reconstruct %v", err)
	}
	if sv2, err := ws.SVDVals(a); err != nil || !almostEq(sv2[0], 5, 1e-12) {
		t.Fatalf("SVDVals %v %v", sv2, err)
	}
	if _, err := ws.Eigen(a); err == nil || err.(*Error).Status != StatusDimensionMismatch {
		t.Fatalf("Eigen non-square error = %v", err)
	}
	vo, err := ws.eigenSym(sym, EigenOptions{}, false)
	if err != nil || vo.Vectors() != nil {
		t.Fatal("values-only EigenSym should have nil vectors")
	}
	if _, err := vo.Reconstruct(); err == nil {
		t.Fatal("values-only Reconstruct should fail")
	}

	// Single precision and complex inputs.
	ws32, err := NewWorkspace[float32](1)
	if err != nil {
		t.Fatal(err)
	}
	defer ws32.Close()
	a32, _ := NewMatrixFromSlice([]float32{3, 2, 2, 2, 3, -2}, 2, 3)
	if s32, err := ws32.SVDVals(a32); err != nil || !almostEq(s32[0], 5, 1e-5) {
		t.Fatalf("float32 SVDVals %v %v", s32, err)
	}
	if ok, _ := HasType("c64"); ok {
		wsc, err := NewWorkspace[complex128](1)
		if err != nil {
			t.Fatal(err)
		}
		defer wsc.Close()
		h, _ := NewMatrixFromSlice([]complex128{2, 1 + 1i, 1 - 1i, 3}, 2, 2)
		hf, err := wsc.EigenSym(h)
		if err != nil {
			t.Fatal(err)
		}
		if rec, err := hf.Reconstruct(); err != nil || maxDiff(rec, h) > 1e-10 {
			t.Fatalf("complex EigenSym reconstruct %v", err)
		}
		hs, err := wsc.SVD(h)
		if err != nil {
			t.Fatal(err)
		}
		if rec, err := hs.Reconstruct(); err != nil || maxDiff(rec, h) > 1e-10 {
			t.Fatalf("complex SVD reconstruct %v", err)
		}
	}
}

func TestSpectralNumPy(t *testing.T) {
	sym := mustMatrix(t, []float64{2, 1, 0, 1, 3, 1, 0, 1, 4}, 3, 3)
	w, v, err := Eigh(sym)
	if err != nil || len(w) != 3 || v.Rows != 3 {
		t.Fatalf("Eigh %v", err)
	}
	if wh, err := Eigvalsh(sym); err != nil || !almostEq(wh[0], w[0], 1e-12) {
		t.Fatalf("Eigvalsh %v", err)
	}
	rot := mustMatrix(t, []float64{0, -1, 1, 0}, 2, 2)
	ew, ev, err := Eig(rot)
	if err != nil || !cAlmostEq(ew[0], complex(0, 1), 1e-12) || ev.Rows != 2 {
		t.Fatalf("Eig %v %v", ew, err)
	}
	if ew2, err := Eigvals(rot); err != nil || len(ew2) != 2 {
		t.Fatalf("Eigvals %v", err)
	}
	a := mustMatrix(t, []float64{3, 2, 2, 2, 3, -2}, 2, 3)
	u, s, vt, err := SVD(a, true)
	if err != nil || u.Rows != 2 || len(s) != 2 || vt.Rows != 3 {
		t.Fatalf("SVD full %v", err)
	}
	if _, _, vt, err := SVD(a, false); err != nil || vt.Rows != 2 {
		t.Fatalf("SVD thin %v", err)
	}
	if sv, err := SVDVals(a); err != nil || !almostEq(sv[1], 3, 1e-12) {
		t.Fatalf("SVDVals %v", err)
	}
	if c, err := Cond(a); err != nil || !almostEq(c, 5.0/3.0, 1e-12) {
		t.Fatalf("Cond %v %v", c, err)
	}
	if r, err := MatrixRank(mustMatrix(t, []float64{1, 2, 2, 4}, 2, 2), -1); err != nil || r != 1 {
		t.Fatalf("MatrixRank %v %v", r, err)
	}
	ap, err := Pinv(a, -1)
	if err != nil {
		t.Fatal(err)
	}
	apa, _ := MatMul(a, ap)
	apa, _ = MatMul(apa, a)
	if maxDiff(apa, a) > 1e-10 {
		t.Fatal("Pinv")
	}
}

func TestHandBuiltMatrixSpanChecked(t *testing.T) {
	ws := newWS(t)
	short := &Matrix[float64]{Data: make([]float64, 4), Rows: 3, Cols: 3, Ld: 3}
	if _, err := ws.EigenSym(short); err == nil {
		t.Fatal("EigenSym accepted a matrix whose Data is shorter than its span")
	}
	neg := &Matrix[float64]{Data: make([]float64, 4), Rows: -1, Cols: 2, Ld: 2}
	if _, err := ws.SVD(neg); err == nil {
		t.Fatal("SVD accepted a negative row count")
	}
	if _, err := Cond(short); err == nil {
		t.Fatal("Cond accepted a matrix whose Data is shorter than its span")
	}
}

func TestReconstructAfterClose(t *testing.T) {
	ws, err := NewWorkspace[float64](1)
	if err != nil {
		t.Fatal(err)
	}
	a, _ := WrapMatrix([]float64{3, 2, 2, 2, 3, -2}, 2, 3, 3, RowMajorLayout)
	f, err := ws.SVD(a)
	if err != nil {
		t.Fatal(err)
	}
	ws.Close()
	rec, err := f.Reconstruct()
	if err != nil {
		t.Fatalf("Reconstruct after Close: %v", err)
	}
	if !almostEq(rec.At(1, 2), -2, 1e-10) {
		t.Fatalf("reconstruct mismatch: %v", rec.At(1, 2))
	}
	if _, err := MatrixRank(a, math.NaN()); err == nil {
		t.Fatal("MatrixRank accepted a NaN tol")
	}
	if _, err := Pinv(a, math.NaN()); err == nil {
		t.Fatal("Pinv accepted a NaN rcond")
	}
}
