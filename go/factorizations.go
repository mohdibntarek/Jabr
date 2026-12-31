package jabr

import (
	"fmt"
	"runtime"
	"unsafe"
)

// CholeskyOptions configures CholeskyWith. The zero value reads the upper
// triangle, checks for positive definiteness and uses one thread. Complex
// inputs are always Hermitian.
type CholeskyOptions struct {
	Lower   bool
	NoCheck bool
	Threads int
}

// LUOptions configures LUWith. The zero value checks for singular pivots and
// uses one thread.
type LUOptions struct {
	NoCheck bool
	Threads int
}

// QROptions configures QRWith. The zero value is unpivoted and uses one
// thread.
type QROptions struct {
	Pivot   bool
	Threads int
}

// LDLTOptions configures LDLTWith. The zero value reads the upper triangle,
// uses Bunch-Kaufman pivoting, checks pivots and uses one thread. Complex
// inputs are Hermitian.
type LDLTOptions struct {
	Lower     bool
	Unpivoted bool
	NoCheck   bool
	Threads   int
}

// LQOptions configures LQWith.
type LQOptions struct {
	Threads int
}

func dimError(op, format string, args ...any) error {
	return &Error{Op: op, Status: StatusDimensionMismatch, Err: fmt.Errorf(format, args...)}
}

func singularError(op string, info int) error {
	return &Error{Op: op, Status: StatusSingular, Info: info}
}

func (ws *Workspace[T]) trsmLocked(a, work *Matrix[T], alpha T, upper bool, op Op, unit bool, threads int) error {
	// Caller must hold ws.mu.
	ad, wd := ws.mdesc(a), ws.mdesc(work)
	status := cTrsm(ws.tag, ws.ptr, &ad, upper, int(op), unit, &wd, unsafe.Pointer(&alpha), true, ws.threadCount(threads))
	runtime.KeepAlive(a)
	runtime.KeepAlive(work)
	return statusError("Trsm", status, 0)
}

func (ws *Workspace[T]) trsmCall(a, work *Matrix[T], alpha T, upper bool, op Op, unit bool, threads int) error {
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	return ws.trsmLocked(a, work, alpha, upper, op, unit, threads)
}

// rowMajorCopy returns a row-major copy of m.
func rowMajorCopy[T Scalar](m *Matrix[T]) *Matrix[T] {
	return m.Clone()
}

// Cholesky computes the Cholesky factorization A = L*L^H with default options.
func (ws *Workspace[T]) Cholesky(a *Matrix[T]) (*CholeskyFactor[T], error) {
	return ws.CholeskyWith(a, CholeskyOptions{})
}

// CholeskyWith computes the Cholesky factorization with explicit options.
func (ws *Workspace[T]) CholeskyWith(a *Matrix[T], opts CholeskyOptions) (*CholeskyFactor[T], error) {
	if err := requireMatrix("Cholesky", a); err != nil {
		return nil, err
	}
	if a.Rows != a.Cols {
		return nil, dimError("Cholesky", "input must be square, got %dx%d", a.Rows, a.Cols)
	}
	n := a.Rows
	upper := !opts.Lower
	threads := ws.threadCount(opts.Threads)
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return nil, err
	}
	raw := NewMatrixLayout[T](n, n, ColMajorLayout)
	ad, ld := ws.mdesc(a), ws.mdesc(raw)
	status, info := cCholeskyFactor(ws.tag, ws.ptr, &ad, &ld, upper, true, !opts.NoCheck, threads)
	runtime.KeepAlive(a)
	runtime.KeepAlive(raw)
	if err := statusError("Cholesky", status, int(info)); err != nil {
		return nil, err
	}
	return &CholeskyFactor[T]{
		ws:      ws,
		data:    rowMajorCopy(raw),
		n:       n,
		info:    int(info),
		threads: threads,
	}, nil
}

// CholeskyFactor holds a Cholesky factorization A = L*L^H.
type CholeskyFactor[T Scalar] struct {
	ws      *Workspace[T]
	data    *Matrix[T]
	n       int
	info    int
	threads int
}

// Success reports whether the factorization succeeded (info == 0).
func (f *CholeskyFactor[T]) Success() bool { return f.info == 0 }

// Info returns the 1-based failing pivot, or 0 on success.
func (f *CholeskyFactor[T]) Info() int { return f.info }

// Shape returns the factor dimensions.
func (f *CholeskyFactor[T]) Shape() (int, int) { return f.n, f.n }

// Factors returns a copy of the compact Cholesky factor storage.
func (f *CholeskyFactor[T]) Factors() *Matrix[T] { return f.data.Clone() }

// L returns the lower-triangular Cholesky factor.
func (f *CholeskyFactor[T]) L() *Matrix[T] {
	out := NewMatrix[T](f.n, f.n)
	for i := 0; i < f.n; i++ {
		for j := 0; j <= i; j++ {
			out.Set(i, j, f.data.At(i, j))
		}
	}
	return out
}

// U returns the upper-triangular factor L^H.
func (f *CholeskyFactor[T]) U() *Matrix[T] { return f.L().Adjoint() }

func (f *CholeskyFactor[T]) solveWork(work *Matrix[T]) error {
	if err := f.ws.trsmCall(f.data, work, oneOf[T](), false, OpN, false, f.threads); err != nil {
		return err
	}
	op := OpC
	if !isComplex[T]() {
		op = OpT
	}
	return f.ws.trsmCall(f.data, work, oneOf[T](), false, op, false, f.threads)
}

func copyToRowMajor[T Scalar](m *Matrix[T]) *Matrix[T] {
	out := NewMatrix[T](m.Rows, m.Cols)
	for i := 0; i < m.Rows; i++ {
		for j := 0; j < m.Cols; j++ {
			out.Set(i, j, m.At(i, j))
		}
	}
	return out
}

// Solve solves A*X = b for a matrix right-hand side b.
func (f *CholeskyFactor[T]) Solve(b *Matrix[T]) (*Matrix[T], error) {
	if b == nil {
		return nil, &Error{Op: "Cholesky.Solve", Status: StatusInvalidArgument, Err: errNilMatrix}
	}
	if err := b.validate("Cholesky.Solve"); err != nil {
		return nil, err
	}
	if b.Rows != f.n {
		return nil, dimError("Cholesky.Solve", "right-hand side has %d rows, expected %d", b.Rows, f.n)
	}
	work := copyToRowMajor(b)
	if err := f.solveWork(work); err != nil {
		return nil, err
	}
	return work, nil
}

// SolveVec solves A*x = b for a vector right-hand side b.
func (f *CholeskyFactor[T]) SolveVec(b []T) ([]T, error) {
	if len(b) != f.n {
		return nil, dimError("Cholesky.SolveVec", "right-hand side has length %d, expected %d", len(b), f.n)
	}
	work := NewMatrix[T](f.n, 1)
	for i, v := range b {
		work.Set(i, 0, v)
	}
	if err := f.solveWork(work); err != nil {
		return nil, err
	}
	out := make([]T, f.n)
	for i := range out {
		out[i] = work.At(i, 0)
	}
	return out, nil
}

// Reconstruct returns L*L^H.
func (f *CholeskyFactor[T]) Reconstruct() (*Matrix[T], error) {
	l := f.L()
	return f.ws.Mul(l, l.Adjoint())
}

// Det returns the determinant of the factored matrix.
func (f *CholeskyFactor[T]) Det() (T, error) {
	d := oneOf[T]()
	for i := 0; i < f.n; i++ {
		d *= f.data.At(i, i)
	}
	return d * d, nil
}

// LDLT computes the Bunch-Kaufman LDL^T/LDL^H factorization with defaults.
func (ws *Workspace[T]) LDLT(a *Matrix[T]) (*LDLTFactor[T], error) {
	return ws.LDLTWith(a, LDLTOptions{})
}

// LDLTWith computes an LDL^T/LDL^H factorization with explicit options.
func (ws *Workspace[T]) LDLTWith(a *Matrix[T], opts LDLTOptions) (*LDLTFactor[T], error) {
	if err := requireMatrix("LDLT", a); err != nil {
		return nil, err
	}
	if a.Rows != a.Cols {
		return nil, dimError("LDLT", "input must be square, got %dx%d", a.Rows, a.Cols)
	}
	n := a.Rows
	upper := !opts.Lower
	herm := isComplex[T]()
	threads := ws.threadCount(opts.Threads)
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return nil, err
	}
	lraw := NewMatrixLayout[T](n, n, ColMajorLayout)
	dRaw := NewMatrixLayout[T](n, n, ColMajorLayout)
	permU := make([]uintptr, n)
	block2 := make([]uint8, n)
	ad, ld, dd := ws.mdesc(a), ws.mdesc(lraw), ws.mdesc(dRaw)
	status, info := cLDLTFactor(ws.tag, ws.ptr, &ad, &ld, &dd, permU, block2,
		upper, herm, !opts.Unpivoted, !opts.NoCheck, threads)
	runtime.KeepAlive(a)
	runtime.KeepAlive(lraw)
	runtime.KeepAlive(dRaw)
	runtime.KeepAlive(permU)
	runtime.KeepAlive(block2)
	if err := statusError("LDLT", status, int(info)); err != nil {
		return nil, err
	}
	perm := make([]int, n)
	for i, p := range permU {
		perm[i] = int(p)
	}
	b2 := make([]bool, n)
	for i, v := range block2 {
		b2[i] = v != 0
	}
	return &LDLTFactor[T]{
		ws:      ws,
		lraw:    rowMajorCopy(lraw),
		d:       rowMajorCopy(dRaw),
		perm:    perm,
		block2:  b2,
		herm:    herm,
		n:       n,
		info:    int(info),
		threads: threads,
	}, nil
}

// LDLTFactor holds a symmetric or Hermitian LDL^T factorization.
type LDLTFactor[T Scalar] struct {
	ws      *Workspace[T]
	lraw    *Matrix[T]
	d       *Matrix[T]
	perm    []int
	block2  []bool
	herm    bool
	n       int
	info    int
	threads int
}

// Success reports whether the factorization succeeded.
func (f *LDLTFactor[T]) Success() bool { return f.info == 0 }

// Info returns the 1-based failing pivot, or 0 on success.
func (f *LDLTFactor[T]) Info() int { return f.info }

// Shape returns the factor dimensions.
func (f *LDLTFactor[T]) Shape() (int, int) { return f.n, f.n }

// L returns the unit lower-triangular L factor.
func (f *LDLTFactor[T]) L() *Matrix[T] {
	out := NewMatrix[T](f.n, f.n)
	for i := 0; i < f.n; i++ {
		out.Set(i, i, oneOf[T]())
		for j := 0; j < i; j++ {
			out.Set(i, j, f.lraw.At(i, j))
		}
	}
	return out
}

// D returns a copy of the block-diagonal D factor.
func (f *LDLTFactor[T]) D() *Matrix[T] { return f.d.Clone() }

// P returns a copy of the 0-based permutation (A[p, p] = L*D*L^H).
func (f *LDLTFactor[T]) P() []int {
	out := make([]int, len(f.perm))
	copy(out, f.perm)
	return out
}

// Block2 reports which positions begin a 2x2 block in D.
func (f *LDLTFactor[T]) Block2() []bool {
	out := make([]bool, len(f.block2))
	copy(out, f.block2)
	return out
}

// Hermitian reports whether the factorization is Hermitian (true for complex
// scalar types).
func (f *LDLTFactor[T]) Hermitian() bool { return f.herm }

func (f *LDLTFactor[T]) permuted() bool {
	for i, p := range f.perm {
		if i != p {
			return true
		}
	}
	return false
}

func (f *LDLTFactor[T]) solveD(work *Matrix[T]) error {
	zero := zeroOf[T]()
	one := oneOf[T]()
	n := f.n
	k := 0
	for k < n {
		if f.block2[k] {
			a := f.d.At(k, k)
			c := f.d.At(k+1, k+1)
			b := f.d.At(k+1, k)
			if b == zero {
				if a == zero || c == zero {
					return singularError("LDLT.Solve", k+1)
				}
				for j := 0; j < work.Cols; j++ {
					work.Set(k, j, work.At(k, j)/a)
					work.Set(k+1, j, work.At(k+1, j)/c)
				}
			} else {
				bbar := b
				if f.herm {
					bbar = conjValue(b)
				}
				pp := a / b
				qq := c / bbar
				den := pp*qq - one
				if den == zero {
					return singularError("LDLT.Solve", k+1)
				}
				t := one / den
				for j := 0; j < work.Cols; j++ {
					y1 := work.At(k, j)
					y2 := work.At(k+1, j)
					work.Set(k, j, t*(qq*(y1/b)-y2/b))
					work.Set(k+1, j, t*(pp*(y2/bbar)-y1/bbar))
				}
			}
			k += 2
		} else {
			d := f.d.At(k, k)
			if d == zero {
				return singularError("LDLT.Solve", k+1)
			}
			for j := 0; j < work.Cols; j++ {
				work.Set(k, j, work.At(k, j)/d)
			}
			k++
		}
	}
	return nil
}

func (f *LDLTFactor[T]) solveWork(work *Matrix[T]) (*Matrix[T], error) {
	n := f.n
	permuted := f.permuted()
	w := work
	if permuted {
		pw := NewMatrix[T](n, work.Cols)
		for i := 0; i < n; i++ {
			for j := 0; j < work.Cols; j++ {
				pw.Set(i, j, work.At(f.perm[i], j))
			}
		}
		w = pw
	}
	if err := f.ws.trsmCall(f.lraw, w, oneOf[T](), false, OpN, true, f.threads); err != nil {
		return nil, err
	}
	if err := f.solveD(w); err != nil {
		return nil, err
	}
	op := OpT
	if f.herm {
		op = OpC
	}
	if err := f.ws.trsmCall(f.lraw, w, oneOf[T](), false, op, true, f.threads); err != nil {
		return nil, err
	}
	if permuted {
		out := NewMatrix[T](n, w.Cols)
		for i := 0; i < n; i++ {
			for j := 0; j < w.Cols; j++ {
				out.Set(f.perm[i], j, w.At(i, j))
			}
		}
		return out, nil
	}
	return w, nil
}

// Solve solves A*X = b for a matrix right-hand side.
func (f *LDLTFactor[T]) Solve(b *Matrix[T]) (*Matrix[T], error) {
	if b == nil {
		return nil, &Error{Op: "LDLT.Solve", Status: StatusInvalidArgument, Err: errNilMatrix}
	}
	if err := b.validate("LDLT.Solve"); err != nil {
		return nil, err
	}
	if b.Rows != f.n {
		return nil, dimError("LDLT.Solve", "right-hand side has %d rows, expected %d", b.Rows, f.n)
	}
	return f.solveWork(copyToRowMajor(b))
}

// SolveVec solves A*x = b for a vector right-hand side.
func (f *LDLTFactor[T]) SolveVec(b []T) ([]T, error) {
	if len(b) != f.n {
		return nil, dimError("LDLT.SolveVec", "right-hand side has length %d, expected %d", len(b), f.n)
	}
	work := NewMatrix[T](f.n, 1)
	for i, v := range b {
		work.Set(i, 0, v)
	}
	outM, err := f.solveWork(work)
	if err != nil {
		return nil, err
	}
	out := make([]T, f.n)
	for i := range out {
		out[i] = outM.At(i, 0)
	}
	return out, nil
}

// Reconstruct returns P^T * L * D * L^T * P (or the Hermitian variant).
func (f *LDLTFactor[T]) Reconstruct() (*Matrix[T], error) {
	l := f.L()
	ld, err := f.ws.Mul(l, f.d)
	if err != nil {
		return nil, err
	}
	rhs := l.Transpose()
	if f.herm {
		rhs = l.Adjoint()
	}
	a, err := f.ws.Mul(ld, rhs)
	if err != nil {
		return nil, err
	}
	out := NewMatrix[T](f.n, f.n)
	for i := 0; i < f.n; i++ {
		for j := 0; j < f.n; j++ {
			out.Set(f.perm[i], f.perm[j], a.At(i, j))
		}
	}
	return out, nil
}

// Det returns the determinant of the factored matrix.
func (f *LDLTFactor[T]) Det() (T, error) {
	d := oneOf[T]()
	k := 0
	for k < f.n {
		if f.block2[k] {
			a := f.d.At(k, k)
			c := f.d.At(k+1, k+1)
			b1 := f.d.At(k+1, k)
			b2 := f.d.At(k, k+1)
			d *= a*c - b1*b2
			k += 2
		} else {
			d *= f.d.At(k, k)
			k++
		}
	}
	return d, nil
}

// LU computes an LU factorization with partial pivoting using default options.
func (ws *Workspace[T]) LU(a *Matrix[T]) (*LUFactor[T], error) {
	return ws.LUWith(a, LUOptions{})
}

// LUWith computes an LU factorization with explicit options.
func (ws *Workspace[T]) LUWith(a *Matrix[T], opts LUOptions) (*LUFactor[T], error) {
	if err := requireMatrix("LU", a); err != nil {
		return nil, err
	}
	m, n := a.Rows, a.Cols
	k := m
	if n < k {
		k = n
	}
	threads := ws.threadCount(opts.Threads)
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return nil, err
	}
	raw := NewMatrixLayout[T](m, n, ColMajorLayout)
	pivU := make([]uintptr, k)
	ad, od := ws.mdesc(a), ws.mdesc(raw)
	status, info := cLUFactor(ws.tag, ws.ptr, &ad, &od, pivU, !opts.NoCheck, threads)
	runtime.KeepAlive(a)
	runtime.KeepAlive(raw)
	runtime.KeepAlive(pivU)
	if err := statusError("LU", status, int(info)); err != nil {
		return nil, err
	}
	piv := make([]int, k)
	for i, q := range pivU {
		piv[i] = int(q)
	}
	p := make([]int, m)
	for i := range p {
		p[i] = i
	}
	for i := 0; i < k; i++ {
		q := piv[i]
		if q < 0 || q >= m {
			return nil, &Error{Op: "LU", Status: StatusInvalidArgument, Err: fmt.Errorf("LU returned invalid pivot %d at step %d", q, i)}
		}
		p[i], p[q] = p[q], p[i]
	}
	return &LUFactor[T]{
		ws:      ws,
		data:    rowMajorCopy(raw),
		piv:     piv,
		p:       p,
		m:       m,
		n:       n,
		info:    int(info),
		threads: threads,
	}, nil
}

// LUFactor holds an LU factorization with partial pivoting (A[p, :] = L*U).
type LUFactor[T Scalar] struct {
	ws      *Workspace[T]
	data    *Matrix[T]
	piv     []int
	p       []int
	m, n    int
	info    int
	threads int
}

// Success reports whether the factorization succeeded.
func (f *LUFactor[T]) Success() bool { return f.info == 0 }

// Info returns the 1-based failing pivot, or 0 on success.
func (f *LUFactor[T]) Info() int { return f.info }

// Shape returns the factor dimensions.
func (f *LUFactor[T]) Shape() (int, int) { return f.m, f.n }

// Factors returns a copy of the compact L\U factor storage.
func (f *LUFactor[T]) Factors() *Matrix[T] { return f.data.Clone() }

// P returns a copy of the 0-based row permutation: A[p, :] = L*U.
func (f *LUFactor[T]) P() []int {
	out := make([]int, len(f.p))
	copy(out, f.p)
	return out
}

// IPiv returns the 0-based row swaps performed at each step.
func (f *LUFactor[T]) IPiv() []int {
	out := make([]int, len(f.piv))
	copy(out, f.piv)
	return out
}

// L returns the m x min(m,n) unit lower-triangular factor.
func (f *LUFactor[T]) L() *Matrix[T] {
	k := f.m
	if f.n < k {
		k = f.n
	}
	out := NewMatrix[T](f.m, k)
	for i := 0; i < f.m; i++ {
		for j := 0; j < k; j++ {
			if i == j {
				out.Set(i, j, oneOf[T]())
			} else if i > j {
				out.Set(i, j, f.data.At(i, j))
			}
		}
	}
	return out
}

// U returns the min(m,n) x n upper-triangular factor.
func (f *LUFactor[T]) U() *Matrix[T] {
	k := f.m
	if f.n < k {
		k = f.n
	}
	out := NewMatrix[T](k, f.n)
	for i := 0; i < k; i++ {
		for j := i; j < f.n; j++ {
			out.Set(i, j, f.data.At(i, j))
		}
	}
	return out
}

func (f *LUFactor[T]) solveWork(work *Matrix[T]) error {
	if f.m != f.n {
		return dimError("LU.Solve", "LU solve requires a square factor, got %dx%d", f.m, f.n)
	}
	n := f.n
	for i := 0; i < n; i++ {
		q := f.piv[i]
		if q != i {
			for j := 0; j < work.Cols; j++ {
				a := work.At(i, j)
				work.Set(i, j, work.At(q, j))
				work.Set(q, j, a)
			}
		}
	}
	if err := f.ws.trsmCall(f.data, work, oneOf[T](), false, OpN, true, f.threads); err != nil {
		return err
	}
	return f.ws.trsmCall(f.data, work, oneOf[T](), true, OpN, false, f.threads)
}

// Solve solves A*X = b for a square LU factor and a matrix right-hand side.
func (f *LUFactor[T]) Solve(b *Matrix[T]) (*Matrix[T], error) {
	if b == nil {
		return nil, &Error{Op: "LU.Solve", Status: StatusInvalidArgument, Err: errNilMatrix}
	}
	if err := b.validate("LU.Solve"); err != nil {
		return nil, err
	}
	if f.m != f.n {
		return nil, dimError("LU.Solve", "LU solve requires a square factor, got %dx%d", f.m, f.n)
	}
	if b.Rows != f.n {
		return nil, dimError("LU.Solve", "right-hand side has %d rows, expected %d", b.Rows, f.n)
	}
	work := copyToRowMajor(b)
	if err := f.solveWork(work); err != nil {
		return nil, err
	}
	return work, nil
}

// SolveVec solves A*x = b for a square LU factor and a vector right-hand side.
func (f *LUFactor[T]) SolveVec(b []T) ([]T, error) {
	if f.m != f.n {
		return nil, dimError("LU.SolveVec", "LU solve requires a square factor, got %dx%d", f.m, f.n)
	}
	if len(b) != f.n {
		return nil, dimError("LU.SolveVec", "right-hand side has length %d, expected %d", len(b), f.n)
	}
	work := NewMatrix[T](f.n, 1)
	for i, v := range b {
		work.Set(i, 0, v)
	}
	if err := f.solveWork(work); err != nil {
		return nil, err
	}
	out := make([]T, f.n)
	for i := range out {
		out[i] = work.At(i, 0)
	}
	return out, nil
}

// Reconstruct returns the original matrix from L, U and the row permutation.
func (f *LUFactor[T]) Reconstruct() (*Matrix[T], error) {
	lu, err := f.ws.Mul(f.L(), f.U())
	if err != nil {
		return nil, err
	}
	out := NewMatrix[T](f.m, f.n)
	for i := 0; i < f.m; i++ {
		for j := 0; j < f.n; j++ {
			out.Set(f.p[i], j, lu.At(i, j))
		}
	}
	return out, nil
}

// Det returns the determinant of a square LU factor.
func (f *LUFactor[T]) Det() (T, error) {
	if f.m != f.n {
		return zeroOf[T](), dimError("LU.Det", "LU determinant requires a square factor, got %dx%d", f.m, f.n)
	}
	d := oneOf[T]()
	for i := 0; i < f.n; i++ {
		d *= f.data.At(i, i)
	}
	parity := 0
	for i := 0; i < len(f.p); i++ {
		for j := i + 1; j < len(f.p); j++ {
			if f.p[i] > f.p[j] {
				parity ^= 1
			}
		}
	}
	if parity != 0 {
		d = -d
	}
	return d, nil
}

// QR computes a Householder QR factorization with default options.
func (ws *Workspace[T]) QR(a *Matrix[T]) (*QRFactor[T], error) {
	return ws.QRWith(a, QROptions{})
}

// QRWith computes a Householder QR factorization with explicit options.
func (ws *Workspace[T]) QRWith(a *Matrix[T], opts QROptions) (*QRFactor[T], error) {
	if err := requireMatrix("QR", a); err != nil {
		return nil, err
	}
	m, n := a.Rows, a.Cols
	k := m
	if n < k {
		k = n
	}
	threads := ws.threadCount(opts.Threads)
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return nil, err
	}
	raw := NewMatrixLayout[T](m, n, ColMajorLayout)
	tau := make([]T, k)
	pivU := make([]uintptr, n)
	ad, od := ws.mdesc(a), ws.mdesc(raw)
	var status int
	var info uintptr
	if k > 0 {
		status, info = cQRFactor(ws.tag, ws.ptr, &ad, &od, unsafe.Pointer(&tau[0]), pivU, opts.Pivot, threads)
	} else {
		status, info = cQRFactor(ws.tag, ws.ptr, &ad, &od, nil, pivU, opts.Pivot, threads)
	}
	runtime.KeepAlive(a)
	runtime.KeepAlive(raw)
	runtime.KeepAlive(tau)
	runtime.KeepAlive(pivU)
	if err := statusError("QR", status, int(info)); err != nil {
		return nil, err
	}
	piv := make([]int, n)
	for i, q := range pivU {
		piv[i] = int(q)
	}
	return &QRFactor[T]{
		ws:      ws,
		data:    rowMajorCopy(raw),
		tau:     tau,
		piv:     piv,
		m:       m,
		n:       n,
		pivoted: opts.Pivot,
		info:    int(info),
		threads: threads,
	}, nil
}

// QRFactor holds a Householder QR factorization A[:, p] = Q*R.
type QRFactor[T Scalar] struct {
	ws      *Workspace[T]
	data    *Matrix[T]
	tau     []T
	piv     []int
	m, n    int
	pivoted bool
	info    int
	threads int
}

// Success reports whether the factorization succeeded.
func (f *QRFactor[T]) Success() bool { return f.info == 0 }

// Info returns the 1-based failing pivot, or 0 on success.
func (f *QRFactor[T]) Info() int { return f.info }

// Shape returns the factor dimensions.
func (f *QRFactor[T]) Shape() (int, int) { return f.m, f.n }

// Factors returns a copy of the compact Householder reflector/R storage.
func (f *QRFactor[T]) Factors() *Matrix[T] { return f.data.Clone() }

// Tau returns a copy of the Householder scalars.
func (f *QRFactor[T]) Tau() []T {
	out := make([]T, len(f.tau))
	copy(out, f.tau)
	return out
}

// P returns a copy of the 0-based column permutation (identity when unpivoted).
func (f *QRFactor[T]) P() []int {
	out := make([]int, len(f.piv))
	copy(out, f.piv)
	return out
}

// Pivoted reports whether column pivoting was used.
func (f *QRFactor[T]) Pivoted() bool { return f.pivoted }

// R returns the min(m,n) x n upper-triangular R factor.
func (f *QRFactor[T]) R() *Matrix[T] {
	k := f.m
	if f.n < k {
		k = f.n
	}
	out := NewMatrix[T](k, f.n)
	for i := 0; i < k; i++ {
		for j := i; j < f.n; j++ {
			out.Set(i, j, f.data.At(i, j))
		}
	}
	return out
}

func applyQRReflector[T Scalar](y *Matrix[T], idx int, data *Matrix[T], tau []T) {
	t := tau[idx]
	if t == zeroOf[T]() {
		return
	}
	m := y.Rows
	nr := m - idx
	if nr <= 0 {
		return
	}
	one := oneOf[T]()
	v := make([]T, nr)
	v[0] = one
	for i := 1; i < nr; i++ {
		v[i] = data.At(idx+i, idx)
	}
	w := make([]T, y.Cols)
	for j := 0; j < y.Cols; j++ {
		sum := zeroOf[T]()
		for i := 0; i < nr; i++ {
			sum += conjValue(v[i]) * y.At(idx+i, j)
		}
		w[j] = t * sum
	}
	for i := 0; i < nr; i++ {
		for j := 0; j < y.Cols; j++ {
			y.Set(idx+i, j, y.At(idx+i, j)-v[i]*w[j])
		}
	}
}

func (f *QRFactor[T]) qCols(cols int) *Matrix[T] {
	q := NewMatrix[T](f.m, cols)
	for i := 0; i < cols && i < f.m; i++ {
		q.Set(i, i, oneOf[T]())
	}
	k := f.m
	if f.n < k {
		k = f.n
	}
	for idx := k - 1; idx >= 0; idx-- {
		applyQRReflector(q, idx, f.data, f.tau)
	}
	return q
}

// Q returns the thin m x min(m,n) orthogonal factor.
func (f *QRFactor[T]) Q() *Matrix[T] {
	k := f.m
	if f.n < k {
		k = f.n
	}
	return f.qCols(k)
}

// QFull returns the full m x m orthogonal factor.
func (f *QRFactor[T]) QFull() *Matrix[T] { return f.qCols(f.m) }

func (f *QRFactor[T]) solveWork(work *Matrix[T]) (*Matrix[T], error) {
	if f.m < f.n {
		return nil, dimError("QR.Solve", "QR solve requires rows >= cols, got %dx%d", f.m, f.n)
	}
	k := f.n // m >= n
	for idx := 0; idx < k; idx++ {
		applyQRReflector(work, idx, f.data, f.tau)
	}
	top := NewMatrix[T](f.n, work.Cols)
	for i := 0; i < f.n; i++ {
		for j := 0; j < work.Cols; j++ {
			top.Set(i, j, work.At(i, j))
		}
	}
	r := &Matrix[T]{Data: f.data.Data, Rows: f.n, Cols: f.n, Ld: f.data.Ld, Layout: RowMajorLayout}
	if err := f.ws.trsmCall(r, top, oneOf[T](), true, OpN, false, f.threads); err != nil {
		return nil, err
	}
	if f.pivoted {
		tmp := NewMatrix[T](f.n, work.Cols)
		for i := 0; i < f.n; i++ {
			p := f.piv[i]
			if p < 0 || p >= f.n {
				return nil, &Error{Op: "QR.Solve", Status: StatusInvalidArgument, Err: fmt.Errorf("invalid permutation entry %d", p)}
			}
			for j := 0; j < work.Cols; j++ {
				tmp.Set(p, j, top.At(i, j))
			}
		}
		top = tmp
	}
	return top, nil
}

// Solve solves A*X = b (rows >= cols) for a matrix right-hand side.
func (f *QRFactor[T]) Solve(b *Matrix[T]) (*Matrix[T], error) {
	if b == nil {
		return nil, &Error{Op: "QR.Solve", Status: StatusInvalidArgument, Err: errNilMatrix}
	}
	if err := b.validate("QR.Solve"); err != nil {
		return nil, err
	}
	if f.m < f.n {
		return nil, dimError("QR.Solve", "QR solve requires rows >= cols, got %dx%d", f.m, f.n)
	}
	if b.Rows != f.m {
		return nil, dimError("QR.Solve", "right-hand side has %d rows, expected %d", b.Rows, f.m)
	}
	return f.solveWork(copyToRowMajor(b))
}

// SolveVec solves A*x = b (rows >= cols) for a vector right-hand side.
func (f *QRFactor[T]) SolveVec(b []T) ([]T, error) {
	if f.m < f.n {
		return nil, dimError("QR.SolveVec", "QR solve requires rows >= cols, got %dx%d", f.m, f.n)
	}
	if len(b) != f.m {
		return nil, dimError("QR.SolveVec", "right-hand side has length %d, expected %d", len(b), f.m)
	}
	work := NewMatrix[T](f.m, 1)
	for i, v := range b {
		work.Set(i, 0, v)
	}
	outM, err := f.solveWork(work)
	if err != nil {
		return nil, err
	}
	out := make([]T, f.n)
	for i := range out {
		out[i] = outM.At(i, 0)
	}
	return out, nil
}

// Reconstruct returns the factored matrix (with column permutation applied).
func (f *QRFactor[T]) Reconstruct() (*Matrix[T], error) {
	k := f.m
	if f.n < k {
		k = f.n
	}
	q := NewMatrix[T](f.m, k)
	for i := 0; i < k; i++ {
		q.Set(i, i, oneOf[T]())
	}
	for idx := k - 1; idx >= 0; idx-- {
		applyQRReflector(q, idx, f.data, f.tau)
	}
	r := f.R()
	a, err := f.ws.Mul(q, r)
	if err != nil {
		return nil, err
	}
	if !f.pivoted {
		return a, nil
	}
	out := NewMatrix[T](f.m, f.n)
	for i := 0; i < f.m; i++ {
		for j := 0; j < f.n; j++ {
			p := f.piv[j]
			if p < 0 || p >= f.n {
				return nil, &Error{Op: "QR.Reconstruct", Status: StatusInvalidArgument, Err: fmt.Errorf("invalid permutation entry %d", p)}
			}
			out.Set(i, p, a.At(i, j))
		}
	}
	return out, nil
}

// Det returns the determinant of a square QR factor.
func (f *QRFactor[T]) Det() (T, error) {
	if f.m != f.n {
		return zeroOf[T](), dimError("QR.Det", "QR determinant requires a square factor, got %dx%d", f.m, f.n)
	}
	d := oneOf[T]()
	neg := false
	for i := 0; i < f.n; i++ {
		d *= f.data.At(i, i)
		if f.tau[i] != zeroOf[T]() {
			neg = !neg
		}
	}
	if f.pivoted {
		parity := 0
		for i := 0; i < len(f.piv); i++ {
			for j := i + 1; j < len(f.piv); j++ {
				if f.piv[i] > f.piv[j] {
					parity ^= 1
				}
			}
		}
		if parity != 0 {
			neg = !neg
		}
	}
	if neg {
		d = -d
	}
	return d, nil
}

// LQ computes an LQ factorization with default options.
func (ws *Workspace[T]) LQ(a *Matrix[T]) (*LQFactor[T], error) {
	return ws.LQWith(a, LQOptions{})
}

// LQWith computes an LQ factorization with explicit options.
func (ws *Workspace[T]) LQWith(a *Matrix[T], opts LQOptions) (*LQFactor[T], error) {
	if err := requireMatrix("LQ", a); err != nil {
		return nil, err
	}
	at := a.Adjoint()
	qr, err := ws.QRWith(at, QROptions{Pivot: false, Threads: opts.Threads})
	if err != nil {
		return nil, err
	}
	return &LQFactor[T]{
		ws:      ws,
		m:       a.Rows,
		n:       a.Cols,
		qr:      qr,
		info:    qr.info,
		threads: qr.threads,
	}, nil
}

// LQFactor holds an LQ factorization A = L*Q, computed from the QR
// factorization of A^H.
type LQFactor[T Scalar] struct {
	ws      *Workspace[T]
	m, n    int
	qr      *QRFactor[T]
	info    int
	threads int
}

// Success reports whether the factorization succeeded.
func (f *LQFactor[T]) Success() bool { return f.info == 0 }

// Info returns the 1-based failing pivot, or 0 on success.
func (f *LQFactor[T]) Info() int { return f.info }

// Shape returns the factor dimensions.
func (f *LQFactor[T]) Shape() (int, int) { return f.m, f.n }

// Factors returns a copy of the compact QR storage used to represent LQ.
func (f *LQFactor[T]) Factors() *Matrix[T] { return f.qr.Factors() }

// QR returns the underlying QR factor of A^H.
func (f *LQFactor[T]) QR() *QRFactor[T] { return f.qr }

// L returns the m x min(m,n) lower-triangular/trapezoidal L factor.
func (f *LQFactor[T]) L() *Matrix[T] {
	k := f.m
	if f.n < k {
		k = f.n
	}
	r := f.qr.R() // k x m? qr is n x m, so R is k x m
	out := NewMatrix[T](f.m, k)
	for i := 0; i < f.m; i++ {
		for j := 0; j < k; j++ {
			if i >= j {
				out.Set(i, j, conjValue(r.At(j, i)))
			}
		}
	}
	return out
}

// Q returns the min(m,n) x n orthogonal factor.
func (f *LQFactor[T]) Q() *Matrix[T] {
	k := f.m
	if f.n < k {
		k = f.n
	}
	qt := f.qr.QFull() // n x n
	out := NewMatrix[T](k, f.n)
	for i := 0; i < k; i++ {
		for j := 0; j < f.n; j++ {
			out.Set(i, j, conjValue(qt.At(j, i)))
		}
	}
	return out
}

func (f *LQFactor[T]) solveImpl(b *Matrix[T]) (*Matrix[T], error) {
	if f.m > f.n {
		return nil, dimError("LQ.Solve", "LQ solve requires rows <= cols, got %dx%d", f.m, f.n)
	}
	k := f.m
	nrhs := b.Cols
	work := NewMatrix[T](f.n, nrhs)
	for i := 0; i < f.m; i++ {
		for j := 0; j < nrhs; j++ {
			work.Set(i, j, b.At(i, j))
		}
	}
	// L is the m x m lower triangular factor when m <= n.
	rmat := f.qr.R()
	lmat := NewMatrix[T](k, k)
	for i := 0; i < k; i++ {
		for j := 0; j <= i; j++ {
			lmat.Set(i, j, conjValue(rmat.At(j, i)))
		}
	}
	top := NewMatrix[T](k, nrhs)
	for i := 0; i < k; i++ {
		for j := 0; j < nrhs; j++ {
			top.Set(i, j, work.At(i, j))
		}
	}
	if err := f.ws.trsmCall(lmat, top, oneOf[T](), false, OpN, false, f.threads); err != nil {
		return nil, err
	}
	for i := 0; i < k; i++ {
		for j := 0; j < nrhs; j++ {
			work.Set(i, j, top.At(i, j))
		}
	}
	for idx := k - 1; idx >= 0; idx-- {
		applyQRReflector(work, idx, f.qr.data, f.qr.tau)
	}
	return work, nil
}

// Solve solves A*X = b (rows <= cols) for a matrix right-hand side.
func (f *LQFactor[T]) Solve(b *Matrix[T]) (*Matrix[T], error) {
	if b == nil {
		return nil, &Error{Op: "LQ.Solve", Status: StatusInvalidArgument, Err: errNilMatrix}
	}
	if err := b.validate("LQ.Solve"); err != nil {
		return nil, err
	}
	if f.m > f.n {
		return nil, dimError("LQ.Solve", "LQ solve requires rows <= cols, got %dx%d", f.m, f.n)
	}
	if b.Rows != f.m {
		return nil, dimError("LQ.Solve", "right-hand side has %d rows, expected %d", b.Rows, f.m)
	}
	return f.solveImpl(copyToRowMajor(b))
}

// SolveVec solves A*x = b (rows <= cols) for a vector right-hand side.
func (f *LQFactor[T]) SolveVec(b []T) ([]T, error) {
	if f.m > f.n {
		return nil, dimError("LQ.SolveVec", "LQ solve requires rows <= cols, got %dx%d", f.m, f.n)
	}
	if len(b) != f.m {
		return nil, dimError("LQ.SolveVec", "right-hand side has length %d, expected %d", len(b), f.m)
	}
	bmat := NewMatrix[T](f.m, 1)
	for i, v := range b {
		bmat.Set(i, 0, v)
	}
	outM, err := f.solveImpl(bmat)
	if err != nil {
		return nil, err
	}
	out := make([]T, f.n)
	for i := range out {
		out[i] = outM.At(i, 0)
	}
	return out, nil
}

// Reconstruct returns L*Q.
func (f *LQFactor[T]) Reconstruct() (*Matrix[T], error) {
	return f.ws.Mul(f.L(), f.Q())
}

// Det returns the determinant of a square LQ factor.
func (f *LQFactor[T]) Det() (T, error) {
	if f.m != f.n {
		return zeroOf[T](), dimError("LQ.Det", "LQ determinant requires a square factor, got %dx%d", f.m, f.n)
	}
	l := f.L()
	d := oneOf[T]()
	neg := false
	for i := 0; i < f.n; i++ {
		d *= l.At(i, i)
		if f.qr.tau[i] != zeroOf[T]() {
			neg = !neg
		}
	}
	if neg {
		d = -d
	}
	return d, nil
}
