package jabr

import (
	"runtime"
	"unsafe"
)

// EigenOptions configures EigenSymWith. The zero value reads the upper
// triangle and uses one thread. Complex inputs are Hermitian.
type EigenOptions struct {
	Lower   bool
	Threads int
}

// SVDOptions configures SVDWith. The zero value computes the thin SVD with
// one thread; Full makes U and Vt square.
type SVDOptions struct {
	Full    bool
	Threads int
}

// realBuffer allocates n real scalars matching T's precision (float32 for
// float32/complex64, float64 otherwise) and returns a widening reader.
func realBuffer(tag, n int) (unsafe.Pointer, func() []float64, any) {
	out := make([]float64, n)
	if tag == 0 || tag == 2 {
		buf := make([]float32, n)
		return slicePtr(buf), func() []float64 {
			for i, v := range buf {
				out[i] = float64(v)
			}
			return out
		}, buf
	}
	return slicePtr(out), func() []float64 { return out }, out
}

// complexBuffer allocates n complex scalars matching T's precision
// (complex64 for float32/complex64, complex128 otherwise) and returns a
// widening reader.
func complexBuffer(tag, n int) (unsafe.Pointer, func() []complex128, any) {
	out := make([]complex128, n)
	if tag == 0 || tag == 2 {
		buf := make([]complex64, n)
		return slicePtr(buf), func() []complex128 {
			for i, v := range buf {
				out[i] = complex128(v)
			}
			return out
		}, buf
	}
	return slicePtr(out), func() []complex128 { return out }, out
}

func slicePtr[E any](x []E) unsafe.Pointer {
	if len(x) == 0 {
		return nil
	}
	return unsafe.Pointer(&x[0])
}

// EigenSym computes the symmetric/Hermitian eigendecomposition reading the
// upper triangle.
func (ws *Workspace[T]) EigenSym(a *Matrix[T]) (*SymEigenFactor[T], error) {
	return ws.EigenSymWith(a, EigenOptions{})
}

// EigenSymWith computes A = V*diag(values)*V^H with real ascending values
// and orthonormal eigenvectors.
func (ws *Workspace[T]) EigenSymWith(a *Matrix[T], opts EigenOptions) (*SymEigenFactor[T], error) {
	return ws.eigenSym(a, opts, true)
}

// EigvalsSym returns the real ascending eigenvalues of a symmetric/Hermitian
// matrix without computing eigenvectors.
func (ws *Workspace[T]) EigvalsSym(a *Matrix[T], opts EigenOptions) ([]float64, error) {
	f, err := ws.eigenSym(a, opts, false)
	if err != nil {
		return nil, err
	}
	return f.Values(), nil
}

func (ws *Workspace[T]) eigenSym(a *Matrix[T], opts EigenOptions, vectors bool) (*SymEigenFactor[T], error) {
	if err := requireMatrix("Eigen", a); err != nil {
		return nil, err
	}
	if a.Rows != a.Cols {
		return nil, dimError("Eigen", "matrix must be square, got %dx%d", a.Rows, a.Cols)
	}
	n := a.Rows
	threads := ws.threadCount(opts.Threads)
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return nil, err
	}
	vptr, read, keep := realBuffer(ws.tag, n)
	ad := ws.mdesc(a)
	var raw *Matrix[T]
	var vd *matrixDesc
	if vectors {
		raw = NewMatrixLayout[T](n, n, ColMajorLayout)
		d := ws.mdesc(raw)
		vd = &d
	}
	status, info := cEigenSym(ws.tag, ws.ptr, &ad, vptr, vd, !opts.Lower, threads)
	runtime.KeepAlive(a)
	runtime.KeepAlive(raw)
	runtime.KeepAlive(keep)
	if err := statusError("Eigen", status, int(info)); err != nil {
		return nil, err
	}
	f := &SymEigenFactor[T]{values: read()}
	if vectors {
		f.vectors = rowMajorCopy(raw)
	}
	return f, nil
}

// SymEigenFactor holds A = V*diag(values)*V^H for a symmetric/Hermitian A.
type SymEigenFactor[T Scalar] struct {
	values  []float64
	vectors *Matrix[T]
}

// Values returns the real eigenvalues in ascending order.
func (f *SymEigenFactor[T]) Values() []float64 { return append([]float64(nil), f.values...) }

// Vectors returns the orthonormal eigenvectors; column j pairs with
// Values()[j]. It returns nil for a values-only result.
func (f *SymEigenFactor[T]) Vectors() *Matrix[T] {
	if f.vectors == nil {
		return nil
	}
	return f.vectors.Clone()
}

// Hermitian reports that the factor came from the symmetric/Hermitian solver.
func (f *SymEigenFactor[T]) Hermitian() bool { return true }

// Reconstruct returns V*diag(values)*V^H.
func (f *SymEigenFactor[T]) Reconstruct() (*Matrix[T], error) {
	if f.vectors == nil {
		return nil, &Error{Op: "Eigen.Reconstruct", Status: StatusInvalidArgument, Err: errNoVectors}
	}
	vd := f.vectors.Clone()
	for i := 0; i < vd.Rows; i++ {
		for j := 0; j < vd.Cols; j++ {
			vd.Set(i, j, vd.At(i, j)*scalarFromFloat[T](f.values[j]))
		}
	}
	// The factor holds plain data; rebuild on the default workspace so this
	// works after f's workspace is closed (as in C++, C# and Java).
	dws, err := defaultWorkspace[T]()
	if err != nil {
		return nil, err
	}
	return dws.Mul(vd, f.vectors.Adjoint())
}

// Eigen computes the general eigendecomposition A = V*diag(values)*inv(V).
// Values and vectors are complex even for real T.
func (ws *Workspace[T]) Eigen(a *Matrix[T]) (*EigenFactor, error) {
	return ws.EigenWith(a, 0)
}

// EigenWith is Eigen with an explicit thread count (0 selects one thread).
func (ws *Workspace[T]) EigenWith(a *Matrix[T], threads int) (*EigenFactor, error) {
	return ws.eigen(a, threads, true)
}

// Eigvals returns the complex eigenvalues of a general square matrix.
func (ws *Workspace[T]) Eigvals(a *Matrix[T]) ([]complex128, error) {
	f, err := ws.eigen(a, 0, false)
	if err != nil {
		return nil, err
	}
	return f.Values(), nil
}

func (ws *Workspace[T]) eigen(a *Matrix[T], threads int, vectors bool) (*EigenFactor, error) {
	if err := requireMatrix("Eigen", a); err != nil {
		return nil, err
	}
	if a.Rows != a.Cols {
		return nil, dimError("Eigen", "matrix must be square, got %dx%d", a.Rows, a.Cols)
	}
	n := a.Rows
	threads = ws.threadCount(threads)
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return nil, err
	}
	wptr, readW, keepW := complexBuffer(ws.tag, n)
	var vptr unsafe.Pointer
	var readV func() []complex128
	var keepV any
	var vd *matrixDesc
	if vectors {
		vptr, readV, keepV = complexBuffer(ws.tag, n*n)
		// The descriptor holds the address as a uintptr: pin it (see mdesc).
		if vptr != nil {
			ws.pin.Pin(vptr)
		}
		ld := n
		if ld < 1 {
			ld = 1
		}
		vd = &matrixDesc{data: uintptr(vptr), rows: uintptr(n), cols: uintptr(n), ld: uintptr(ld), layout: int32(ColMajorLayout)}
	}
	ad := ws.mdesc(a)
	status, info := cEigenGeneral(ws.tag, ws.ptr, &ad, wptr, vd, threads)
	runtime.KeepAlive(a)
	runtime.KeepAlive(keepW)
	runtime.KeepAlive(keepV)
	if err := statusError("Eigen", status, int(info)); err != nil {
		return nil, err
	}
	f := &EigenFactor{values: readW()}
	if vectors {
		v, err := ColMajor(readV(), n, n, max(n, 1))
		if err != nil {
			return nil, err
		}
		f.vectors = rowMajorCopy(v)
	}
	return f, nil
}

// EigenFactor holds a general eigendecomposition A = V*diag(values)*inv(V)
// in complex128. Conjugate pairs of a real input are adjacent with the
// positive imaginary part first; eigenvector columns have unit 2-norm.
type EigenFactor struct {
	values  []complex128
	vectors *Matrix[complex128]
}

// Values returns the complex eigenvalues.
func (f *EigenFactor) Values() []complex128 { return append([]complex128(nil), f.values...) }

// Vectors returns the complex eigenvectors (columns), or nil for a
// values-only result.
func (f *EigenFactor) Vectors() *Matrix[complex128] {
	if f.vectors == nil {
		return nil
	}
	return f.vectors.Clone()
}

// Hermitian reports that the factor came from the general solver.
func (f *EigenFactor) Hermitian() bool { return false }

// Reconstruct returns V*diag(values)*inv(V) using a complex128 LU solve
// (libjabr must include the c64 scalar type).
func (f *EigenFactor) Reconstruct() (*Matrix[complex128], error) {
	if f.vectors == nil {
		return nil, &Error{Op: "Eigen.Reconstruct", Status: StatusInvalidArgument, Err: errNoVectors}
	}
	ws, err := NewWorkspace[complex128](1)
	if err != nil {
		return nil, err
	}
	defer ws.Close()
	vd := f.vectors.Clone()
	for i := 0; i < vd.Rows; i++ {
		for j := 0; j < vd.Cols; j++ {
			vd.Set(i, j, vd.At(i, j)*f.values[j])
		}
	}
	// X*V = V*D  <=>  V^T * X^T = (V*D)^T.
	lu, err := ws.LU(f.vectors.Transpose())
	if err != nil {
		return nil, err
	}
	xt, err := lu.Solve(vd.Transpose())
	if err != nil {
		return nil, err
	}
	return xt.Transpose(), nil
}

// SVD computes the thin singular value decomposition A = U*diag(S)*Vt.
func (ws *Workspace[T]) SVD(a *Matrix[T]) (*SVDFactor[T], error) {
	return ws.SVDWith(a, SVDOptions{})
}

// SVDWith computes the SVD with explicit options.
func (ws *Workspace[T]) SVDWith(a *Matrix[T], opts SVDOptions) (*SVDFactor[T], error) {
	return ws.svd(a, opts, true)
}

// SVDVals returns the singular values in descending order without
// computing singular vectors.
func (ws *Workspace[T]) SVDVals(a *Matrix[T]) ([]float64, error) {
	f, err := ws.svd(a, SVDOptions{}, false)
	if err != nil {
		return nil, err
	}
	return f.S(), nil
}

func (ws *Workspace[T]) svd(a *Matrix[T], opts SVDOptions, vectors bool) (*SVDFactor[T], error) {
	if err := requireMatrix("SVD", a); err != nil {
		return nil, err
	}
	m, n := a.Rows, a.Cols
	k := min(m, n)
	ucols, vrows := k, k
	if opts.Full {
		ucols, vrows = m, n
	}
	threads := ws.threadCount(opts.Threads)
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return nil, err
	}
	sptr, readS, keepS := realBuffer(ws.tag, k)
	var u, vt *Matrix[T]
	var ud, vd *matrixDesc
	if vectors {
		u = NewMatrixLayout[T](m, ucols, ColMajorLayout)
		vt = NewMatrixLayout[T](vrows, n, ColMajorLayout)
		du, dv := ws.mdesc(u), ws.mdesc(vt)
		ud, vd = &du, &dv
	}
	ad := ws.mdesc(a)
	status, info := cSVDFactor(ws.tag, ws.ptr, &ad, ud, sptr, vd, opts.Full, threads)
	runtime.KeepAlive(a)
	runtime.KeepAlive(u)
	runtime.KeepAlive(vt)
	runtime.KeepAlive(keepS)
	if err := statusError("SVD", status, int(info)); err != nil {
		return nil, err
	}
	f := &SVDFactor[T]{s: readS(), full: opts.Full}
	if vectors {
		f.u = rowMajorCopy(u)
		f.vt = rowMajorCopy(vt)
	}
	return f, nil
}

// SVDFactor holds A = U*diag(S)*Vt with descending singular values. The thin
// form has k = min(m, n) columns in U and rows in Vt; the full form makes
// both square.
type SVDFactor[T Scalar] struct {
	u, vt *Matrix[T]
	s     []float64
	full  bool
}

// U returns the left singular vectors, or nil for a values-only result.
func (f *SVDFactor[T]) U() *Matrix[T] {
	if f.u == nil {
		return nil
	}
	return f.u.Clone()
}

// S returns the singular values in descending order.
func (f *SVDFactor[T]) S() []float64 { return append([]float64(nil), f.s...) }

// Vt returns the conjugate-transposed right singular vectors, or nil for a
// values-only result.
func (f *SVDFactor[T]) Vt() *Matrix[T] {
	if f.vt == nil {
		return nil
	}
	return f.vt.Clone()
}

// V returns the right singular vectors (Vt adjoint), or nil for a values-only
// result.
func (f *SVDFactor[T]) V() *Matrix[T] {
	if f.vt == nil {
		return nil
	}
	return f.vt.Adjoint()
}

// Full reports whether U and Vt are square.
func (f *SVDFactor[T]) Full() bool { return f.full }

// Reconstruct returns U[:, :k]*diag(S)*Vt[:k, :].
func (f *SVDFactor[T]) Reconstruct() (*Matrix[T], error) {
	if f.u == nil {
		return nil, &Error{Op: "SVD.Reconstruct", Status: StatusInvalidArgument, Err: errNoVectors}
	}
	k := len(f.s)
	us := NewMatrix[T](f.u.Rows, k)
	for i := 0; i < f.u.Rows; i++ {
		for j := 0; j < k; j++ {
			us.Set(i, j, f.u.At(i, j)*scalarFromFloat[T](f.s[j]))
		}
	}
	vk := NewMatrix[T](k, f.vt.Cols)
	for i := 0; i < k; i++ {
		for j := 0; j < f.vt.Cols; j++ {
			vk.Set(i, j, f.vt.At(i, j))
		}
	}
	dws, err := defaultWorkspace[T]()
	if err != nil {
		return nil, err
	}
	return dws.Mul(us, vk)
}
