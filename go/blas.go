package jabr

import (
	"fmt"
	"math"
	"runtime"
	"unsafe"
)

// GemmOptions configures Gemm. The zero value selects OpN/OpN and one thread.
type GemmOptions struct {
	OpA, OpB Op
	Threads  int
}

// GemmtOptions configures Gemmt. The zero value uses the upper triangle and
// OpN/OpN on one thread.
type GemmtOptions struct {
	Lower    bool
	OpA, OpB Op
	Threads  int
}

// RankKOptions configures RankK. The zero value uses the upper triangle, a
// symmetric update (not Hermitian), OpN/OpN and one thread. A nil b selects the
// rank-k form.
type RankKOptions struct {
	Lower     bool
	Hermitian bool
	OpA, OpB  Op
	Threads   int
}

// SymmOptions configures Symm. The zero value reads the upper triangle, is
// symmetric (not Hermitian), does not conjugate A, uses OpN on B and left side.
type SymmOptions struct {
	Lower     bool
	Hermitian bool
	ConjA     bool
	OpB       Op
	SideRight bool
	Threads   int
}

// TriMatrixOptions configures Trmm and Trsm. The zero value reads the upper
// triangle, uses OpN, non-unit diagonal, left side and one thread.
type TriMatrixOptions struct {
	Lower     bool
	Op        Op
	Unit      bool
	SideRight bool
	Threads   int
}

// GemvOptions configures Gemv and Gbmv.
type GemvOptions struct {
	Op Op
}

// SymvOptions configures Symv, Sbmv and Spmv. The zero value reads the upper
// triangle of a symmetric matrix without conjugation.
type SymvOptions struct {
	Lower     bool
	Hermitian bool
	ConjA     bool
}

// TriVecOptions configures Trmv, Trsv, Tbmv, Tbsv, Tpmv and Tpsv.
type TriVecOptions struct {
	Lower bool
	Op    Op
	Unit  bool
}

// SymOptions configures Syr, Spr, Syr2 and Spr2.
type SymOptions struct {
	Lower     bool
	Hermitian bool
}

// SpmmOptions configures Spmm.
type SpmmOptions struct {
	Lower     bool
	Hermitian bool
	ConjA     bool
	SideRight bool
}

func requireMatrix[T Scalar](op string, ms ...*Matrix[T]) error {
	for _, m := range ms {
		if m == nil {
			return &Error{Op: op, Status: StatusInvalidArgument, Err: errNilMatrix}
		}
		// checkSpan first: it also rejects shapes whose span overflows int,
		// which validate's size arithmetic assumes cannot happen.
		if err := m.checkSpan(); err != nil {
			return &Error{Op: op, Status: StatusInvalidArgument, Err: err}
		}
		if err := m.validate(op); err != nil {
			return err
		}
	}
	return nil
}

func requireNonNegative(op string, sizes ...int) error {
	for _, n := range sizes {
		if n < 0 {
			return &Error{Op: op, Status: StatusInvalidArgument, Err: errNegativeSize}
		}
	}
	return nil
}

// region is the set of elements a strided operand addresses: `outer` runs of
// `inner` contiguous elements, `ld` elements apart, starting at `base`.
type region struct {
	base             uintptr
	size             uintptr
	outer, inner, ld int
}

func (r region) empty() bool { return r.outer == 0 || r.inner == 0 }

func vecRegion[T Scalar](x []T) region {
	if len(x) == 0 {
		return region{}
	}
	return region{base: uintptr(unsafe.Pointer(&x[0])), size: unsafe.Sizeof(x[0]), outer: 1, inner: len(x), ld: len(x)}
}

func packedRegion[T Scalar](ap []T, n int) region { return vecRegion(ap[:packedLen(n)]) }

// matRegion describes a validated matrix (nil for an absent operand).
func matRegion[T Scalar](m *Matrix[T]) region {
	if m == nil || m.Rows == 0 || m.Cols == 0 {
		return region{}
	}
	inner, outer := m.Cols, m.Rows
	if m.Layout == ColMajorLayout {
		inner, outer = m.Rows, m.Cols
	}
	return region{base: uintptr(unsafe.Pointer(&m.Data[0])), size: unsafe.Sizeof(m.Data[0]), outer: outer, inner: inner, ld: m.Ld}
}

func floorDiv(a, b int) int {
	q := a / b
	if (a%b != 0) && ((a < 0) != (b < 0)) {
		q--
	}
	return q
}

// overlaps reports whether two regions share an element. Disjoint sub-blocks
// of one buffer (whose address ranges interleave) do not overlap.
func overlaps(a, b region) bool {
	if a.empty() || b.empty() {
		return false
	}
	aEnd := a.base + uintptr((a.outer-1)*a.ld+a.inner)*a.size
	bEnd := b.base + uintptr((b.outer-1)*b.ld+b.inner)*b.size
	if a.base >= bEnd || b.base >= aEnd {
		return false
	}
	if a.outer > b.outer {
		a, b = b, a
	}
	// Element offsets relative to b's base; both regions hold the same type.
	off := int(a.base-b.base) / int(a.size)
	if a.base < b.base {
		off = -(int(b.base-a.base) / int(a.size))
	}
	for i := 0; i < a.outer; i++ {
		s := off + i*a.ld // run [s, s+a.inner) against b's runs [j*ld, j*ld+inner)
		lo := floorDiv(s-b.inner, b.ld) + 1
		hi := floorDiv(s+a.inner-1, b.ld)
		if lo < 0 {
			lo = 0
		}
		if hi > b.outer-1 {
			hi = b.outer - 1
		}
		if lo <= hi {
			return true
		}
	}
	return false
}

// requireDistinct rejects an output that shares elements with any input:
// libjabr requires outputs not to alias inputs, and aliasing silently
// corrupts the result.
func requireDistinct(op string, out region, ins ...region) error {
	for _, in := range ins {
		if overlaps(out, in) {
			return &Error{Op: op, Status: StatusInvalidArgument, Err: errAliased}
		}
	}
	return nil
}

func requirePacked[T Scalar](op string, ap []T, n int) error {
	if n < 0 {
		return &Error{Op: op, Status: StatusInvalidArgument, Err: errNegativeSize}
	}
	// n == math.MaxInt is tested first: n+1 would wrap negative.
	if n > 0 && (n == math.MaxInt || n+1 > math.MaxInt/n) {
		return &Error{Op: op, Status: StatusInvalidArgument, Err: fmt.Errorf("packed order %d overflows int", n)}
	}
	if len(ap) < packedLen(n) {
		return &Error{Op: op, Status: StatusInvalidArgument, Err: errPackedShort}
	}
	return nil
}

// Gemm computes C = alpha*op(A)*op(B) + beta*C.
func (ws *Workspace[T]) Gemm(c, a, b *Matrix[T], alpha, beta T, opts *GemmOptions) error {
	if err := requireMatrix("Gemm", c, a, b); err != nil {
		return err
	}
	if err := requireDistinct("Gemm", matRegion(c), matRegion(a), matRegion(b)); err != nil {
		return err
	}
	if opts == nil {
		opts = &GemmOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	cd, ad, bd := ws.mdesc(c), ws.mdesc(a), ws.mdesc(b)
	status := cGemm(ws.tag, ws.ptr, &cd, &ad, int(opts.OpA), &bd, int(opts.OpB),
		unsafe.Pointer(&alpha), unsafe.Pointer(&beta), ws.threadCount(opts.Threads))
	runtime.KeepAlive(c)
	runtime.KeepAlive(a)
	runtime.KeepAlive(b)
	return statusError("Gemm", status, 0)
}

// Gemmt computes one triangle of C = alpha*op(A)*op(B) + beta*C.
func (ws *Workspace[T]) Gemmt(c, a, b *Matrix[T], alpha, beta T, opts *GemmtOptions) error {
	if err := requireMatrix("Gemmt", c, a, b); err != nil {
		return err
	}
	if err := requireDistinct("Gemmt", matRegion(c), matRegion(a), matRegion(b)); err != nil {
		return err
	}
	if opts == nil {
		opts = &GemmtOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	cd, ad, bd := ws.mdesc(c), ws.mdesc(a), ws.mdesc(b)
	status := cGemmt(ws.tag, ws.ptr, &cd, !opts.Lower, &ad, int(opts.OpA), &bd, int(opts.OpB),
		unsafe.Pointer(&alpha), unsafe.Pointer(&beta), ws.threadCount(opts.Threads))
	runtime.KeepAlive(c)
	runtime.KeepAlive(a)
	runtime.KeepAlive(b)
	return statusError("Gemmt", status, 0)
}

// RankK updates one triangle of C with a rank-k or rank-2k product. A nil b
// selects the rank-k (SYRK/HERK) form; otherwise the rank-2k (SYR2K/HER2K)
// form is used.
func (ws *Workspace[T]) RankK(c, a, b *Matrix[T], alpha, beta T, opts *RankKOptions) error {
	if err := requireMatrix("RankK", c, a); err != nil {
		return err
	}
	if b != nil {
		if err := requireMatrix("RankK", b); err != nil {
			return err
		}
	}
	if err := requireDistinct("RankK", matRegion(c), matRegion(a), matRegion(b)); err != nil {
		return err
	}
	if opts == nil {
		opts = &RankKOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	cd, ad := ws.mdesc(c), ws.mdesc(a)
	var bd *matrixDesc
	if b != nil {
		d := ws.mdesc(b)
		bd = &d
	}
	status := cRankK(ws.tag, ws.ptr, &cd, !opts.Lower, opts.Hermitian, &ad, int(opts.OpA),
		bd, int(opts.OpB), unsafe.Pointer(&alpha), unsafe.Pointer(&beta), ws.threadCount(opts.Threads))
	runtime.KeepAlive(c)
	runtime.KeepAlive(a)
	runtime.KeepAlive(b)
	return statusError("RankK", status, 0)
}

// Symm computes C = alpha*S*op(B) + beta*C or alpha*op(B)*S + beta*C where S
// is symmetric or Hermitian.
func (ws *Workspace[T]) Symm(c, a, b *Matrix[T], alpha, beta T, opts *SymmOptions) error {
	if err := requireMatrix("Symm", c, a, b); err != nil {
		return err
	}
	if err := requireDistinct("Symm", matRegion(c), matRegion(a), matRegion(b)); err != nil {
		return err
	}
	if opts == nil {
		opts = &SymmOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	cd, ad, bd := ws.mdesc(c), ws.mdesc(a), ws.mdesc(b)
	status := cSymm(ws.tag, ws.ptr, &cd, &ad, !opts.Lower, opts.Hermitian, opts.ConjA,
		&bd, int(opts.OpB), unsafe.Pointer(&alpha), unsafe.Pointer(&beta), !opts.SideRight, ws.threadCount(opts.Threads))
	runtime.KeepAlive(c)
	runtime.KeepAlive(a)
	runtime.KeepAlive(b)
	return statusError("Symm", status, 0)
}

// Trmm computes X = alpha*op(A)*X or alpha*X*op(A) in place.
func (ws *Workspace[T]) Trmm(a, x *Matrix[T], alpha T, opts *TriMatrixOptions) error {
	if err := requireMatrix("Trmm", a, x); err != nil {
		return err
	}
	if err := requireDistinct("Trmm", matRegion(x), matRegion(a)); err != nil {
		return err
	}
	if opts == nil {
		opts = &TriMatrixOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	ad, xd := ws.mdesc(a), ws.mdesc(x)
	status := cTrmm(ws.tag, ws.ptr, &ad, !opts.Lower, int(opts.Op), opts.Unit, &xd,
		unsafe.Pointer(&alpha), !opts.SideRight, ws.threadCount(opts.Threads))
	runtime.KeepAlive(a)
	runtime.KeepAlive(x)
	return statusError("Trmm", status, 0)
}

// Trsm solves op(A)*Y = alpha*X or Y*op(A) = alpha*X in place.
func (ws *Workspace[T]) Trsm(a, x *Matrix[T], alpha T, opts *TriMatrixOptions) error {
	if err := requireMatrix("Trsm", a, x); err != nil {
		return err
	}
	if err := requireDistinct("Trsm", matRegion(x), matRegion(a)); err != nil {
		return err
	}
	if opts == nil {
		opts = &TriMatrixOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	ad, xd := ws.mdesc(a), ws.mdesc(x)
	status := cTrsm(ws.tag, ws.ptr, &ad, !opts.Lower, int(opts.Op), opts.Unit, &xd,
		unsafe.Pointer(&alpha), !opts.SideRight, ws.threadCount(opts.Threads))
	runtime.KeepAlive(a)
	runtime.KeepAlive(x)
	return statusError("Trsm", status, 0)
}

// Dot computes sum x[k]*y[k] (DOTU).
func (ws *Workspace[T]) Dot(x, y []T) (T, error) {
	var out T
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return out, err
	}
	xd, yd := ws.vdesc(x), ws.vdesc(y)
	status := cDotu(ws.tag, &xd, &yd, unsafe.Pointer(&out))
	runtime.KeepAlive(x)
	runtime.KeepAlive(y)
	return out, statusError("Dot", status, 0)
}

// Dotc computes sum conj(x[k])*y[k] (DOTC).
func (ws *Workspace[T]) Dotc(x, y []T) (T, error) {
	var out T
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return out, err
	}
	xd, yd := ws.vdesc(x), ws.vdesc(y)
	status := cDotc(ws.tag, &xd, &yd, unsafe.Pointer(&out))
	runtime.KeepAlive(x)
	runtime.KeepAlive(y)
	return out, statusError("Dotc", status, 0)
}

func (ws *Workspace[T]) nrm2Locked(xd *vectorDesc) (float64, int) {
	if ws.tag == 0 || ws.tag == 2 {
		var out float32
		status := cNrm2(ws.tag, xd, unsafe.Pointer(&out))
		return float64(out), status
	}
	var out float64
	status := cNrm2(ws.tag, xd, unsafe.Pointer(&out))
	return out, status
}

// Nrm2 returns the Euclidean norm of x.
func (ws *Workspace[T]) Nrm2(x []T) (float64, error) {
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return 0, err
	}
	xd := ws.vdesc(x)
	out, status := ws.nrm2Locked(&xd)
	runtime.KeepAlive(x)
	return out, statusError("Nrm2", status, 0)
}

// Asum returns sum(|re|+|im|) of x.
func (ws *Workspace[T]) Asum(x []T) (float64, error) {
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return 0, err
	}
	xd := ws.vdesc(x)
	var out float64
	var status int
	if ws.tag == 0 || ws.tag == 2 {
		var r float32
		status = cAsum(ws.tag, &xd, unsafe.Pointer(&r))
		out = float64(r)
	} else {
		status = cAsum(ws.tag, &xd, unsafe.Pointer(&out))
	}
	runtime.KeepAlive(x)
	return out, statusError("Asum", status, 0)
}

// Iamax returns the 1-based index of the element with maximum |re|+|im|, or 0
// for an empty vector.
func (ws *Workspace[T]) Iamax(x []T) (int, error) {
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return 0, err
	}
	xd := ws.vdesc(x)
	out, status := cIamax(ws.tag, &xd)
	runtime.KeepAlive(x)
	return out, statusError("Iamax", status, 0)
}

// Axpy computes y = alpha*x + y.
func (ws *Workspace[T]) Axpy(alpha T, x, y []T) error {
	if err := requireDistinct("Axpy", vecRegion(y), vecRegion(x)); err != nil {
		return err
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	xd, yd := ws.vdesc(x), ws.vdesc(y)
	status := cAxpy(ws.tag, unsafe.Pointer(&alpha), &xd, &yd)
	runtime.KeepAlive(x)
	runtime.KeepAlive(y)
	return statusError("Axpy", status, 0)
}

// Axpby computes y = alpha*x + beta*y.
func (ws *Workspace[T]) Axpby(alpha T, x []T, beta T, y []T) error {
	if err := requireDistinct("Axpby", vecRegion(y), vecRegion(x)); err != nil {
		return err
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	xd, yd := ws.vdesc(x), ws.vdesc(y)
	status := cAxpby(ws.tag, unsafe.Pointer(&alpha), &xd, unsafe.Pointer(&beta), &yd)
	runtime.KeepAlive(x)
	runtime.KeepAlive(y)
	return statusError("Axpby", status, 0)
}

// Scal scales x by alpha in place.
func (ws *Workspace[T]) Scal(alpha T, x []T) error {
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	xd := ws.vdesc(x)
	status := cScal(ws.tag, unsafe.Pointer(&alpha), &xd)
	runtime.KeepAlive(x)
	return statusError("Scal", status, 0)
}

// Copy copies x into y.
func (ws *Workspace[T]) Copy(x, y []T) error {
	if err := requireDistinct("Copy", vecRegion(y), vecRegion(x)); err != nil {
		return err
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	xd, yd := ws.vdesc(x), ws.vdesc(y)
	status := cCopy(ws.tag, &xd, &yd)
	runtime.KeepAlive(x)
	runtime.KeepAlive(y)
	return statusError("Copy", status, 0)
}

// Swap exchanges x and y.
func (ws *Workspace[T]) Swap(x, y []T) error {
	if err := requireDistinct("Swap", vecRegion(x), vecRegion(y)); err != nil {
		return err
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	xd, yd := ws.vdesc(x), ws.vdesc(y)
	status := cSwap(ws.tag, &xd, &yd)
	runtime.KeepAlive(x)
	runtime.KeepAlive(y)
	return statusError("Swap", status, 0)
}

// Rot applies a plane rotation to x and y: (x, y) <- (c*x + s*y, c*y - conj(s)*x).
func (ws *Workspace[T]) Rot(x, y []T, c float64, s T) error {
	if err := requireDistinct("Rot", vecRegion(x), vecRegion(y)); err != nil {
		return err
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	xd, yd := ws.vdesc(x), ws.vdesc(y)
	var status int
	if ws.tag == 0 || ws.tag == 2 {
		cr := float32(c)
		status = cRot(ws.tag, &xd, &yd, unsafe.Pointer(&cr), unsafe.Pointer(&s))
	} else {
		status = cRot(ws.tag, &xd, &yd, unsafe.Pointer(&c), unsafe.Pointer(&s))
	}
	runtime.KeepAlive(x)
	runtime.KeepAlive(y)
	return statusError("Rot", status, 0)
}

// Rotg constructs a Givens rotation for a and b. It returns the new a (r), c
// and s.
func (ws *Workspace[T]) Rotg(a, b T) (T, float64, T, error) {
	var cOut float64
	var sOut T
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return a, 0, sOut, err
	}
	var status int
	if ws.tag == 0 || ws.tag == 2 {
		var c float32
		status = cRotg(ws.tag, unsafe.Pointer(&a), unsafe.Pointer(&b), unsafe.Pointer(&c), unsafe.Pointer(&sOut))
		cOut = float64(c)
	} else {
		status = cRotg(ws.tag, unsafe.Pointer(&a), unsafe.Pointer(&b), unsafe.Pointer(&cOut), unsafe.Pointer(&sOut))
	}
	return a, cOut, sOut, statusError("Rotg", status, 0)
}

// Rotm applies a modified Givens rotation to real vectors x and y.
func (ws *Workspace[T]) Rotm(x, y []T, param [5]float64) error {
	if isComplex[T]() {
		return &Error{Op: "Rotm", Status: StatusInvalidArgument, Err: errRealOnly}
	}
	if err := requireDistinct("Rotm", vecRegion(x), vecRegion(y)); err != nil {
		return err
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	xd, yd := ws.vdesc(x), ws.vdesc(y)
	var status int
	if ws.tag == 0 {
		var p [5]float32
		for i := range p {
			p[i] = float32(param[i])
		}
		status = cRotm(ws.tag, &xd, &yd, unsafe.Pointer(&p[0]))
	} else {
		status = cRotm(ws.tag, &xd, &yd, unsafe.Pointer(&param[0]))
	}
	runtime.KeepAlive(x)
	runtime.KeepAlive(y)
	return statusError("Rotm", status, 0)
}

// Rotmg constructs a modified Givens rotation for real scalars.
func (ws *Workspace[T]) Rotmg(d1, d2, x1, y1 float64) (float64, float64, float64, [5]float64, error) {
	var param [5]float64
	if isComplex[T]() {
		return d1, d2, x1, param, &Error{Op: "Rotmg", Status: StatusInvalidArgument, Err: errRealOnly}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return d1, d2, x1, param, err
	}
	var status int
	if ws.tag == 0 {
		a, b, x, y := float32(d1), float32(d2), float32(x1), float32(y1)
		var p [5]float32
		status = cRotmg(ws.tag, unsafe.Pointer(&a), unsafe.Pointer(&b), unsafe.Pointer(&x), unsafe.Pointer(&y), unsafe.Pointer(&p[0]))
		for i := range param {
			param[i] = float64(p[i])
		}
		runtime.KeepAlive(&p)
		return float64(a), float64(b), float64(x), param, statusError("Rotmg", status, 0)
	}
	a, b, x, y := d1, d2, x1, y1
	status = cRotmg(ws.tag, unsafe.Pointer(&a), unsafe.Pointer(&b), unsafe.Pointer(&x), unsafe.Pointer(&y), unsafe.Pointer(&param[0]))
	return a, b, x, param, statusError("Rotmg", status, 0)
}

// Gemv computes y = alpha*op(A)*x + beta*y.
func (ws *Workspace[T]) Gemv(a *Matrix[T], x, y []T, alpha, beta T, opts *GemvOptions) error {
	if err := requireMatrix("Gemv", a); err != nil {
		return err
	}
	if err := requireDistinct("Gemv", vecRegion(y), matRegion(a), vecRegion(x)); err != nil {
		return err
	}
	if opts == nil {
		opts = &GemvOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	ad := ws.mdesc(a)
	xd, yd := ws.vdesc(x), ws.vdesc(y)
	status := cGemv(ws.tag, &ad, int(opts.Op), &xd, &yd, unsafe.Pointer(&alpha), unsafe.Pointer(&beta))
	runtime.KeepAlive(a)
	runtime.KeepAlive(x)
	runtime.KeepAlive(y)
	return statusError("Gemv", status, 0)
}

// Gbmv computes y = alpha*op(A)*x + beta*y for a banded matrix stored in ab.
func (ws *Workspace[T]) Gbmv(ab *Matrix[T], m, kl, ku int, x, y []T, alpha, beta T, opts *GemvOptions) error {
	if err := requireMatrix("Gbmv", ab); err != nil {
		return err
	}
	if err := requireNonNegative("Gbmv", m, kl, ku); err != nil {
		return err
	}
	if err := requireDistinct("Gbmv", vecRegion(y), matRegion(ab), vecRegion(x)); err != nil {
		return err
	}
	if opts == nil {
		opts = &GemvOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	abd := ws.mdesc(ab)
	xd, yd := ws.vdesc(x), ws.vdesc(y)
	status := cGbmv(ws.tag, &abd, m, kl, ku, int(opts.Op), &xd, &yd, unsafe.Pointer(&alpha), unsafe.Pointer(&beta))
	runtime.KeepAlive(ab)
	runtime.KeepAlive(x)
	runtime.KeepAlive(y)
	return statusError("Gbmv", status, 0)
}

// Symv computes y = alpha*S*x + beta*y for a symmetric or Hermitian S.
func (ws *Workspace[T]) Symv(a *Matrix[T], x, y []T, alpha, beta T, opts *SymvOptions) error {
	if err := requireMatrix("Symv", a); err != nil {
		return err
	}
	if err := requireDistinct("Symv", vecRegion(y), matRegion(a), vecRegion(x)); err != nil {
		return err
	}
	if opts == nil {
		opts = &SymvOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	ad := ws.mdesc(a)
	xd, yd := ws.vdesc(x), ws.vdesc(y)
	status := cSymv(ws.tag, &ad, !opts.Lower, opts.Hermitian, opts.ConjA, &xd, &yd, unsafe.Pointer(&alpha), unsafe.Pointer(&beta))
	runtime.KeepAlive(a)
	runtime.KeepAlive(x)
	runtime.KeepAlive(y)
	return statusError("Symv", status, 0)
}

// Sbmv computes y = alpha*S*x + beta*y for a symmetric or Hermitian banded S.
func (ws *Workspace[T]) Sbmv(ab *Matrix[T], k int, x, y []T, alpha, beta T, opts *SymvOptions) error {
	if err := requireMatrix("Sbmv", ab); err != nil {
		return err
	}
	if err := requireNonNegative("Sbmv", k); err != nil {
		return err
	}
	if err := requireDistinct("Sbmv", vecRegion(y), matRegion(ab), vecRegion(x)); err != nil {
		return err
	}
	if opts == nil {
		opts = &SymvOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	abd := ws.mdesc(ab)
	xd, yd := ws.vdesc(x), ws.vdesc(y)
	status := cSbmv(ws.tag, &abd, k, !opts.Lower, opts.Hermitian, opts.ConjA, &xd, &yd, unsafe.Pointer(&alpha), unsafe.Pointer(&beta))
	runtime.KeepAlive(ab)
	runtime.KeepAlive(x)
	runtime.KeepAlive(y)
	return statusError("Sbmv", status, 0)
}

// Spmv computes y = alpha*S*x + beta*y for a symmetric or Hermitian packed S.
func (ws *Workspace[T]) Spmv(ap []T, n int, x, y []T, alpha, beta T, opts *SymvOptions) error {
	if err := requirePacked("Spmv", ap, n); err != nil {
		return err
	}
	if err := requireDistinct("Spmv", vecRegion(y), packedRegion(ap, n), vecRegion(x)); err != nil {
		return err
	}
	if opts == nil {
		opts = &SymvOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	xd, yd := ws.vdesc(x), ws.vdesc(y)
	status := cSpmv(ws.tag, slicePointer(ap), n, !opts.Lower, opts.Hermitian, opts.ConjA, &xd, &yd, unsafe.Pointer(&alpha), unsafe.Pointer(&beta))
	runtime.KeepAlive(ap)
	runtime.KeepAlive(x)
	runtime.KeepAlive(y)
	return statusError("Spmv", status, 0)
}

// Trmv computes x = op(A)*x for a triangular A.
func (ws *Workspace[T]) Trmv(a *Matrix[T], x []T, opts *TriVecOptions) error {
	if err := requireMatrix("Trmv", a); err != nil {
		return err
	}
	if err := requireDistinct("Trmv", vecRegion(x), matRegion(a)); err != nil {
		return err
	}
	if opts == nil {
		opts = &TriVecOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	ad := ws.mdesc(a)
	xd := ws.vdesc(x)
	status := cTrmv(ws.tag, &ad, !opts.Lower, int(opts.Op), opts.Unit, &xd)
	runtime.KeepAlive(a)
	runtime.KeepAlive(x)
	return statusError("Trmv", status, 0)
}

// Trsv solves op(A)*x = b in place for a triangular A.
func (ws *Workspace[T]) Trsv(a *Matrix[T], x []T, opts *TriVecOptions) error {
	if err := requireMatrix("Trsv", a); err != nil {
		return err
	}
	if err := requireDistinct("Trsv", vecRegion(x), matRegion(a)); err != nil {
		return err
	}
	if opts == nil {
		opts = &TriVecOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	ad := ws.mdesc(a)
	xd := ws.vdesc(x)
	status := cTrsv(ws.tag, &ad, !opts.Lower, int(opts.Op), opts.Unit, &xd)
	runtime.KeepAlive(a)
	runtime.KeepAlive(x)
	return statusError("Trsv", status, 0)
}

// Tbmv computes x = op(A)*x for a triangular banded A.
func (ws *Workspace[T]) Tbmv(ab *Matrix[T], k int, x []T, opts *TriVecOptions) error {
	if err := requireMatrix("Tbmv", ab); err != nil {
		return err
	}
	if err := requireNonNegative("Tbmv", k); err != nil {
		return err
	}
	if err := requireDistinct("Tbmv", vecRegion(x), matRegion(ab)); err != nil {
		return err
	}
	if opts == nil {
		opts = &TriVecOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	abd := ws.mdesc(ab)
	xd := ws.vdesc(x)
	status := cTbmv(ws.tag, &abd, k, !opts.Lower, int(opts.Op), opts.Unit, &xd)
	runtime.KeepAlive(ab)
	runtime.KeepAlive(x)
	return statusError("Tbmv", status, 0)
}

// Tbsv solves op(A)*x = b in place for a triangular banded A.
func (ws *Workspace[T]) Tbsv(ab *Matrix[T], k int, x []T, opts *TriVecOptions) error {
	if err := requireMatrix("Tbsv", ab); err != nil {
		return err
	}
	if err := requireNonNegative("Tbsv", k); err != nil {
		return err
	}
	if err := requireDistinct("Tbsv", vecRegion(x), matRegion(ab)); err != nil {
		return err
	}
	if opts == nil {
		opts = &TriVecOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	abd := ws.mdesc(ab)
	xd := ws.vdesc(x)
	status := cTbsv(ws.tag, &abd, k, !opts.Lower, int(opts.Op), opts.Unit, &xd)
	runtime.KeepAlive(ab)
	runtime.KeepAlive(x)
	return statusError("Tbsv", status, 0)
}

// Tpmv computes x = op(A)*x for a triangular packed A.
func (ws *Workspace[T]) Tpmv(ap []T, n int, x []T, opts *TriVecOptions) error {
	if err := requirePacked("Tpmv", ap, n); err != nil {
		return err
	}
	if err := requireDistinct("Tpmv", vecRegion(x), packedRegion(ap, n)); err != nil {
		return err
	}
	if opts == nil {
		opts = &TriVecOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	xd := ws.vdesc(x)
	status := cTpmv(ws.tag, slicePointer(ap), n, !opts.Lower, int(opts.Op), opts.Unit, &xd)
	runtime.KeepAlive(ap)
	runtime.KeepAlive(x)
	return statusError("Tpmv", status, 0)
}

// Tpsv solves op(A)*x = b in place for a triangular packed A.
func (ws *Workspace[T]) Tpsv(ap []T, n int, x []T, opts *TriVecOptions) error {
	if err := requirePacked("Tpsv", ap, n); err != nil {
		return err
	}
	if err := requireDistinct("Tpsv", vecRegion(x), packedRegion(ap, n)); err != nil {
		return err
	}
	if opts == nil {
		opts = &TriVecOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	xd := ws.vdesc(x)
	status := cTpsv(ws.tag, slicePointer(ap), n, !opts.Lower, int(opts.Op), opts.Unit, &xd)
	runtime.KeepAlive(ap)
	runtime.KeepAlive(x)
	return statusError("Tpsv", status, 0)
}

// Ger computes A += alpha*x*y^T (or y^H when conjY is true).
func (ws *Workspace[T]) Ger(a *Matrix[T], x, y []T, alpha T, conjY bool) error {
	if err := requireMatrix("Ger", a); err != nil {
		return err
	}
	if err := requireDistinct("Ger", matRegion(a), vecRegion(x), vecRegion(y)); err != nil {
		return err
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	ad := ws.mdesc(a)
	xd, yd := ws.vdesc(x), ws.vdesc(y)
	status := cGer(ws.tag, &ad, &xd, &yd, unsafe.Pointer(&alpha), conjY)
	runtime.KeepAlive(a)
	runtime.KeepAlive(x)
	runtime.KeepAlive(y)
	return statusError("Ger", status, 0)
}

// Syr computes S += alpha*x*x^T (or x*x^H when Hermitian).
func (ws *Workspace[T]) Syr(a *Matrix[T], x []T, alpha T, opts *SymOptions) error {
	if err := requireMatrix("Syr", a); err != nil {
		return err
	}
	if err := requireDistinct("Syr", matRegion(a), vecRegion(x)); err != nil {
		return err
	}
	if opts == nil {
		opts = &SymOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	ad := ws.mdesc(a)
	xd := ws.vdesc(x)
	status := cSyr(ws.tag, &ad, !opts.Lower, opts.Hermitian, &xd, unsafe.Pointer(&alpha))
	runtime.KeepAlive(a)
	runtime.KeepAlive(x)
	return statusError("Syr", status, 0)
}

// Spr computes packed S += alpha*x*x^T (or x*x^H when Hermitian).
func (ws *Workspace[T]) Spr(ap []T, n int, x []T, alpha T, opts *SymOptions) error {
	if err := requirePacked("Spr", ap, n); err != nil {
		return err
	}
	if err := requireDistinct("Spr", packedRegion(ap, n), vecRegion(x)); err != nil {
		return err
	}
	if opts == nil {
		opts = &SymOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	xd := ws.vdesc(x)
	status := cSpr(ws.tag, slicePointer(ap), n, !opts.Lower, opts.Hermitian, &xd, unsafe.Pointer(&alpha))
	runtime.KeepAlive(ap)
	runtime.KeepAlive(x)
	return statusError("Spr", status, 0)
}

// Syr2 computes S += alpha*x*y^T + alpha*y*x^T (Hermitian variants use ^H and
// conj(alpha) appropriately).
func (ws *Workspace[T]) Syr2(a *Matrix[T], x, y []T, alpha T, opts *SymOptions) error {
	if err := requireMatrix("Syr2", a); err != nil {
		return err
	}
	if err := requireDistinct("Syr2", matRegion(a), vecRegion(x), vecRegion(y)); err != nil {
		return err
	}
	if opts == nil {
		opts = &SymOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	ad := ws.mdesc(a)
	xd, yd := ws.vdesc(x), ws.vdesc(y)
	status := cSyr2(ws.tag, &ad, !opts.Lower, opts.Hermitian, &xd, &yd, unsafe.Pointer(&alpha))
	runtime.KeepAlive(a)
	runtime.KeepAlive(x)
	runtime.KeepAlive(y)
	return statusError("Syr2", status, 0)
}

// Spr2 computes the packed symmetric/Hermitian rank-2 update.
func (ws *Workspace[T]) Spr2(ap []T, n int, x, y []T, alpha T, opts *SymOptions) error {
	if err := requirePacked("Spr2", ap, n); err != nil {
		return err
	}
	if err := requireDistinct("Spr2", packedRegion(ap, n), vecRegion(x), vecRegion(y)); err != nil {
		return err
	}
	if opts == nil {
		opts = &SymOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	xd, yd := ws.vdesc(x), ws.vdesc(y)
	status := cSpr2(ws.tag, slicePointer(ap), n, !opts.Lower, opts.Hermitian, &xd, &yd, unsafe.Pointer(&alpha))
	runtime.KeepAlive(ap)
	runtime.KeepAlive(x)
	runtime.KeepAlive(y)
	return statusError("Spr2", status, 0)
}

// Spmm computes C = alpha*S*B + beta*C or alpha*B*S + beta*C for packed S.
func (ws *Workspace[T]) Spmm(ap []T, n int, b, c *Matrix[T], alpha, beta T, opts *SpmmOptions) error {
	if err := requirePacked("Spmm", ap, n); err != nil {
		return err
	}
	if err := requireMatrix("Spmm", b, c); err != nil {
		return err
	}
	if err := requireDistinct("Spmm", matRegion(c), packedRegion(ap, n), matRegion(b)); err != nil {
		return err
	}
	if opts == nil {
		opts = &SpmmOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	bd, cd := ws.mdesc(b), ws.mdesc(c)
	status := cSpmm(ws.tag, slicePointer(ap), n, !opts.Lower, opts.Hermitian, opts.ConjA,
		&bd, &cd, unsafe.Pointer(&alpha), unsafe.Pointer(&beta), !opts.SideRight)
	runtime.KeepAlive(ap)
	runtime.KeepAlive(b)
	runtime.KeepAlive(c)
	return statusError("Spmm", status, 0)
}

// Tpmm computes X = alpha*op(A)*X or alpha*X*op(A) for packed triangular A.
func (ws *Workspace[T]) Tpmm(ap []T, n int, x *Matrix[T], alpha T, opts *TriMatrixOptions) error {
	if err := requirePacked("Tpmm", ap, n); err != nil {
		return err
	}
	if err := requireMatrix("Tpmm", x); err != nil {
		return err
	}
	if err := requireDistinct("Tpmm", matRegion(x), packedRegion(ap, n)); err != nil {
		return err
	}
	if opts == nil {
		opts = &TriMatrixOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	xd := ws.mdesc(x)
	status := cTpmm(ws.tag, slicePointer(ap), n, !opts.Lower, int(opts.Op), opts.Unit, &xd,
		unsafe.Pointer(&alpha), !opts.SideRight)
	runtime.KeepAlive(ap)
	runtime.KeepAlive(x)
	return statusError("Tpmm", status, 0)
}

// Tpsm solves op(A)*X = alpha*B or X*op(A) = alpha*B in place for packed
// triangular A.
func (ws *Workspace[T]) Tpsm(ap []T, n int, x *Matrix[T], alpha T, opts *TriMatrixOptions) error {
	if err := requirePacked("Tpsm", ap, n); err != nil {
		return err
	}
	if err := requireMatrix("Tpsm", x); err != nil {
		return err
	}
	if err := requireDistinct("Tpsm", matRegion(x), packedRegion(ap, n)); err != nil {
		return err
	}
	if opts == nil {
		opts = &TriMatrixOptions{}
	}
	ws.mu.Lock()
	defer ws.unlock()
	if err := ws.checkLocked(); err != nil {
		return err
	}
	xd := ws.mdesc(x)
	status := cTpsm(ws.tag, slicePointer(ap), n, !opts.Lower, int(opts.Op), opts.Unit, &xd,
		unsafe.Pointer(&alpha), !opts.SideRight)
	runtime.KeepAlive(ap)
	runtime.KeepAlive(x)
	return statusError("Tpsm", status, 0)
}
