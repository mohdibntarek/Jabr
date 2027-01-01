package jabr

import (
	"errors"
	"fmt"
	"runtime"
	"sort"
	"sync"
	"unsafe"
)

// SparseCSC is a validated 0-based compressed sparse column (CSC) matrix.
// Column j occupies ColPtr[j]:ColPtr[j+1] in RowVal and Values, with row
// indices strictly ascending inside each column (canonical form: sorted, no
// duplicates). The slices are used by libjabr directly (Go's int has the size
// of C's size_t), so they are shared with the caller, never copied.
type SparseCSC[T Scalar] struct {
	Rows   int
	Cols   int
	ColPtr []int
	RowVal []int
	Values []T
}

// SparseTriplet is a single (Row, Col, Value) entry used to build a SparseCSC.
// Row and Col are 0-based.
type SparseTriplet[T Scalar] struct {
	Row, Col int
	Value    T
}

// NewSparseCSC wraps the caller's CSC slices without copying them after
// validating that they are canonical: row indices strictly ascending inside
// each column. Unsorted or duplicate row indices are an error; convert such
// input with CanonicalizeCSC. The caller must keep the slices alive and
// unmodified while the matrix (or a factorization being computed from it) is
// in use.
func NewSparseCSC[T Scalar](rows, cols int, colPtr, rowVal []int, values []T) (*SparseCSC[T], error) {
	m := &SparseCSC[T]{Rows: rows, Cols: cols, ColPtr: colPtr, RowVal: rowVal, Values: values}
	if err := m.validate("NewSparseCSC"); err != nil {
		return nil, err
	}
	return m, nil
}

// CanonicalizeCSC returns a new canonical SparseCSC built from possibly
// non-canonical CSC arrays: each column's row indices are sorted (values
// permuted along) and duplicate row indices are summed. The caller's slices
// are never modified; the result owns freshly allocated slices.
func CanonicalizeCSC[T Scalar](rows, cols int, colPtr, rowVal []int, values []T) (*SparseCSC[T], error) {
	const op = "CanonicalizeCSC"
	in := &SparseCSC[T]{Rows: rows, Cols: cols, ColPtr: colPtr, RowVal: rowVal, Values: values}
	if err := in.validateStructure(op, false); err != nil {
		return nil, err
	}
	outPtr := make([]int, cols+1)
	outRow := make([]int, 0, len(rowVal))
	outVal := make([]T, 0, len(values))
	var perm []int
	for j := 0; j < cols; j++ {
		start, end := colPtr[j], colPtr[j+1]
		perm = perm[:0]
		for p := start; p < end; p++ {
			perm = append(perm, p)
		}
		sort.SliceStable(perm, func(a, b int) bool { return rowVal[perm[a]] < rowVal[perm[b]] })
		for k := 0; k < len(perm); {
			r, v := rowVal[perm[k]], values[perm[k]]
			for k++; k < len(perm) && rowVal[perm[k]] == r; k++ {
				v += values[perm[k]]
			}
			outRow = append(outRow, r)
			outVal = append(outVal, v)
		}
		outPtr[j+1] = len(outRow)
	}
	return &SparseCSC[T]{Rows: rows, Cols: cols, ColPtr: outPtr, RowVal: outRow, Values: outVal}, nil
}

// NewSparseCSCFromTriplets builds a validated CSC matrix from triplets.
// Triplets may be supplied in any order; duplicate entries are summed.
func NewSparseCSCFromTriplets[T Scalar](rows, cols int, triplets []SparseTriplet[T]) (*SparseCSC[T], error) {
	const op = "NewSparseCSCFromTriplets"
	if rows < 0 || cols < 0 {
		return nil, &Error{Op: op, Status: StatusInvalidArgument, Err: fmt.Errorf("negative matrix dimensions (%d, %d)", rows, cols)}
	}
	type entry struct {
		row, col int
		value    T
	}
	entries := make([]entry, 0, len(triplets))
	for _, t := range triplets {
		if t.Row < 0 || t.Row >= rows || t.Col < 0 || t.Col >= cols {
			return nil, &Error{Op: op, Status: StatusInvalidArgument, Err: fmt.Errorf("entry (%d, %d) is out of range for %dx%d", t.Row, t.Col, rows, cols)}
		}
		entries = append(entries, entry{row: t.Row, col: t.Col, value: t.Value})
	}
	sort.Slice(entries, func(i, j int) bool {
		if entries[i].col != entries[j].col {
			return entries[i].col < entries[j].col
		}
		return entries[i].row < entries[j].row
	})
	colPtr := make([]int, cols+1)
	rowVal := make([]int, 0, len(entries))
	values := make([]T, 0, len(entries))
	for i := 0; i < len(entries); {
		col := entries[i].col
		row := entries[i].row
		val := entries[i].value
		i++
		for i < len(entries) && entries[i].col == col && entries[i].row == row {
			val += entries[i].value
			i++
		}
		rowVal = append(rowVal, row)
		values = append(values, val)
		colPtr[col+1]++
	}
	for j := 0; j < cols; j++ {
		colPtr[j+1] += colPtr[j]
	}
	return NewSparseCSC(rows, cols, colPtr, rowVal, values)
}

// validate checks the 0-based CSC structure and canonical row order so
// malformed data can never make libjabr read outside the Go slices.
func (s *SparseCSC[T]) validate(op string) error { return s.validateStructure(op, true) }

// validateStructure checks the CSC structure; canonical additionally requires
// strictly ascending row indices inside each column.
func (s *SparseCSC[T]) validateStructure(op string, canonical bool) error {
	if s == nil {
		return &Error{Op: op, Status: StatusInvalidArgument, Err: errNilMatrix}
	}
	if s.Rows < 0 || s.Cols < 0 {
		return &Error{Op: op, Status: StatusInvalidArgument, Err: fmt.Errorf("negative matrix dimensions (%d, %d)", s.Rows, s.Cols)}
	}
	if len(s.ColPtr) != s.Cols+1 {
		return &Error{
			Op:     op,
			Status: StatusDimensionMismatch,
			Err:    fmt.Errorf("colptr has %d entries, expected %d", len(s.ColPtr), s.Cols+1),
		}
	}
	if len(s.RowVal) != len(s.Values) {
		return &Error{
			Op:     op,
			Status: StatusDimensionMismatch,
			Err:    fmt.Errorf("rowval length %d does not match values length %d", len(s.RowVal), len(s.Values)),
		}
	}
	if s.ColPtr[0] != 0 {
		return &Error{Op: op, Status: StatusInvalidArgument, Err: fmt.Errorf("colptr[0] must be 0, got %d", s.ColPtr[0])}
	}
	for j := 0; j < s.Cols; j++ {
		start, end := s.ColPtr[j], s.ColPtr[j+1]
		if start < 0 || end < start || end > len(s.RowVal) {
			return &Error{Op: op, Status: StatusInvalidArgument, Err: fmt.Errorf("invalid colptr range [%d,%d) at column %d", start, end, j)}
		}
		last := -1
		for p := start; p < end; p++ {
			r := s.RowVal[p]
			if r < 0 || r >= s.Rows {
				return &Error{Op: op, Status: StatusInvalidArgument, Err: fmt.Errorf("row index %d at position %d is out of range for %d rows", r, p, s.Rows)}
			}
			if canonical && p > start && r <= last {
				return &Error{
					Op:     op,
					Status: StatusInvalidArgument,
					Err: fmt.Errorf("row indices in column %d are not strictly ascending (got %d then %d: unsorted or duplicate); "+
						"convert the arrays with CanonicalizeCSC first", j, last, r),
				}
			}
			last = r
		}
	}
	if s.ColPtr[s.Cols] != len(s.RowVal) {
		return &Error{
			Op:     op,
			Status: StatusInvalidArgument,
			Err:    fmt.Errorf("colptr[cols] = %d does not match nnz %d", s.ColPtr[s.Cols], len(s.RowVal)),
		}
	}
	return nil
}

// Shape returns (Rows, Cols).
func (s *SparseCSC[T]) Shape() (int, int) {
	if s == nil {
		return 0, 0
	}
	return s.Rows, s.Cols
}

// NNZ returns the number of stored nonzero entries.
func (s *SparseCSC[T]) NNZ() int {
	if s == nil {
		return 0
	}
	return len(s.Values)
}

// MulVec computes the sparse matrix-vector product A*x.
func (s *SparseCSC[T]) MulVec(x []T) ([]T, error) {
	const op = "SparseCSC.MulVec"
	if err := s.validate(op); err != nil {
		return nil, err
	}
	if len(x) != s.Cols {
		return nil, dimError(op, "vector has length %d, expected %d", len(x), s.Cols)
	}
	y := make([]T, s.Rows)
	for j := 0; j < s.Cols; j++ {
		xj := x[j]
		for p := s.ColPtr[j]; p < s.ColPtr[j+1]; p++ {
			r := s.RowVal[p]
			y[r] += s.Values[p] * xj
		}
	}
	return y, nil
}

// pinnedDesc pins the non-empty ColPtr, RowVal and Values slices with pin
// and returns their C descriptor. The descriptor carries the addresses as
// uintptr, which does not follow its object: without pinning (which also
// moves a stack-allocated slice to the heap) stack growth between building
// the descriptor and the C call could leave libjabr with stale addresses.
// The caller must keep the pins until the C call returns, then pin.Unpin().
func (s *SparseCSC[T]) pinnedDesc(pin *runtime.Pinner) sparseCSCDesc {
	if len(s.Values) > 0 {
		pin.Pin(&s.Values[0])
	}
	if len(s.ColPtr) > 0 {
		pin.Pin(&s.ColPtr[0])
	}
	if len(s.RowVal) > 0 {
		pin.Pin(&s.RowVal[0])
	}
	return s.desc()
}

// desc builds the C descriptor without pinning; use pinnedDesc for C calls.
func (s *SparseCSC[T]) desc() sparseCSCDesc {
	var data, colptr, rowval uintptr
	if len(s.Values) > 0 {
		data = uintptr(unsafe.Pointer(&s.Values[0]))
	}
	if len(s.ColPtr) > 0 {
		colptr = uintptr(unsafe.Pointer(&s.ColPtr[0]))
	}
	if len(s.RowVal) > 0 {
		rowval = uintptr(unsafe.Pointer(&s.RowVal[0]))
	}
	return sparseCSCDesc{
		data:   data,
		colptr: colptr,
		rowval: rowval,
		rows:   uintptr(s.Rows),
		cols:   uintptr(s.Cols),
		nnz:    uintptr(len(s.Values)),
	}
}

var errSparseValues = errors.New("the values contain NaN or Inf, or a Cholesky/LDLT input stores only its strict upper triangle")

// SparseCholeskyOptions configures SparseCholeskyWith. The zero value checks
// for positive definiteness.
type SparseCholeskyOptions struct {
	NoCheck bool
}

// sparseFactorHandle owns an opaque native sparse factor handle.
type sparseFactorHandle[T Scalar] struct {
	mu     sync.Mutex
	tag    int
	handle unsafe.Pointer
	rows   int
	cols   int
	info   int
}

func sparseHandleFromResult[T Scalar](op string, tag int, handle unsafe.Pointer, info uintptr, rows, cols int, status int) (*sparseFactorHandle[T], error) {
	if err := statusError(op, status, int(info)); err != nil {
		// The C API clears *out on failure, but free defensively if a
		// non-null handle was returned together with an error status.
		if handle != nil {
			cSparseFactorFree(tag, handle)
		}
		if e, ok := err.(*Error); ok && e.Status == StatusInvalidArgument {
			// The CSC structure was validated in Go, so libjabr rejected the
			// values or (Cholesky/LDLT) upper-triangle-only storage.
			e.Err = errSparseValues
		}
		return nil, err
	}
	if handle == nil {
		return nil, &Error{Op: op, Status: StatusOutOfMemory, Err: errors.New("libjabr returned a null sparse factor handle")}
	}
	return &sparseFactorHandle[T]{
		tag:    tag,
		handle: handle,
		rows:   rows,
		cols:   cols,
		info:   int(info),
	}, nil
}

func (h *sparseFactorHandle[T]) solveVec(op string, b []T) ([]T, error) {
	if h == nil {
		return nil, ClosedFactorError
	}
	if len(b) != h.rows {
		return nil, dimError(op, "right-hand side has length %d, expected %d", len(b), h.rows)
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.handle == nil {
		return nil, ClosedFactorError
	}
	out := make([]T, h.cols)
	if h.cols == 0 {
		return out, nil
	}
	status := cSparseFactorSolve(h.tag, h.handle, slicePointer(b), slicePointer(out))
	runtime.KeepAlive(b)
	runtime.KeepAlive(out)
	runtime.KeepAlive(h)
	if err := statusError(op, status, 0); err != nil {
		return nil, err
	}
	return out, nil
}

func (h *sparseFactorHandle[T]) solveMatrix(op string, b *Matrix[T]) (*Matrix[T], error) {
	if h == nil {
		return nil, ClosedFactorError
	}
	if b == nil {
		return nil, &Error{Op: op, Status: StatusInvalidArgument, Err: errNilMatrix}
	}
	if err := b.validate(op); err != nil {
		return nil, err
	}
	if b.Rows != h.rows {
		return nil, dimError(op, "right-hand side has %d rows, expected %d", b.Rows, h.rows)
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.handle == nil {
		return nil, ClosedFactorError
	}
	out := NewMatrix[T](h.cols, b.Cols)
	if h.cols == 0 || b.Cols == 0 {
		return out, nil
	}
	in := make([]T, h.rows)
	colOut := make([]T, h.cols)
	for j := 0; j < b.Cols; j++ {
		for i := 0; i < h.rows; i++ {
			in[i] = b.At(i, j)
		}
		status := cSparseFactorSolve(h.tag, h.handle, slicePointer(in), slicePointer(colOut))
		runtime.KeepAlive(in)
		runtime.KeepAlive(colOut)
		runtime.KeepAlive(h)
		if err := statusError(op, status, 0); err != nil {
			return nil, err
		}
		for i := 0; i < h.cols; i++ {
			out.Set(i, j, colOut[i])
		}
	}
	runtime.KeepAlive(b)
	return out, nil
}

func (h *sparseFactorHandle[T]) close() error {
	if h == nil {
		return nil
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.handle == nil {
		return nil
	}
	cSparseFactorFree(h.tag, h.handle)
	h.handle = nil
	return nil
}

// SparseCholeskyFactor holds a sparse Cholesky factorization A = L*L^H.
// Only the lower triangle (diagonal included) of A is read; strictly-upper
// entries are ignored.
type SparseCholeskyFactor[T Scalar] struct {
	h *sparseFactorHandle[T]
}

// SparseLDLTFactor holds a sparse LDL^T/LDL^H factorization. Only the lower
// triangle (diagonal included) of A is read; strictly-upper entries are ignored.
type SparseLDLTFactor[T Scalar] struct {
	h *sparseFactorHandle[T]
}

// SparseLUFactor holds a sparse LU factorization with partial pivoting.
type SparseLUFactor[T Scalar] struct {
	h *sparseFactorHandle[T]
}

// SparseQRFactor holds a sparse Householder QR factorization.
type SparseQRFactor[T Scalar] struct {
	h *sparseFactorHandle[T]
}

func factorSuccess[T Scalar](h *sparseFactorHandle[T]) bool {
	return h != nil && h.info == 0
}

func factorInfo[T Scalar](h *sparseFactorHandle[T]) int {
	if h == nil {
		return 0
	}
	return h.info
}

func factorShape[T Scalar](h *sparseFactorHandle[T]) (int, int) {
	if h == nil {
		return 0, 0
	}
	return h.rows, h.cols
}

func factorSolve[T Scalar](h *sparseFactorHandle[T], op string, b *Matrix[T]) (*Matrix[T], error) {
	if h == nil {
		return nil, ClosedFactorError
	}
	return h.solveMatrix(op, b)
}

func factorSolveVec[T Scalar](h *sparseFactorHandle[T], op string, b []T) ([]T, error) {
	if h == nil {
		return nil, ClosedFactorError
	}
	return h.solveVec(op, b)
}

func factorClose[T Scalar](h *sparseFactorHandle[T]) error {
	if h == nil {
		return nil
	}
	return h.close()
}

// Success reports whether the factorization succeeded (Info() == 0).
func (f *SparseCholeskyFactor[T]) Success() bool {
	if f == nil {
		return false
	}
	return factorSuccess(f.h)
}

// Info returns the reported pivot info (0 on success).
func (f *SparseCholeskyFactor[T]) Info() int {
	if f == nil {
		return 0
	}
	return factorInfo(f.h)
}

// Shape returns the factor dimensions (rows, cols).
func (f *SparseCholeskyFactor[T]) Shape() (int, int) {
	if f == nil {
		return 0, 0
	}
	return factorShape(f.h)
}

// Solve solves A*X = b for a matrix right-hand side (one solve per column).
func (f *SparseCholeskyFactor[T]) Solve(b *Matrix[T]) (*Matrix[T], error) {
	if f == nil {
		return nil, ClosedFactorError
	}
	return factorSolve(f.h, "SparseCholesky.Solve", b)
}

// SolveVec solves A*x = b for a vector right-hand side.
func (f *SparseCholeskyFactor[T]) SolveVec(b []T) ([]T, error) {
	if f == nil {
		return nil, ClosedFactorError
	}
	return factorSolveVec(f.h, "SparseCholesky.SolveVec", b)
}

// Close releases the native factor handle. It is safe to call more than once.
func (f *SparseCholeskyFactor[T]) Close() error {
	if f == nil {
		return nil
	}
	return factorClose(f.h)
}

// Free releases the native factor handle (alias for Close).
func (f *SparseCholeskyFactor[T]) Free() error { return f.Close() }

// Success reports whether the factorization succeeded (Info() == 0).
func (f *SparseLDLTFactor[T]) Success() bool {
	if f == nil {
		return false
	}
	return factorSuccess(f.h)
}

// Info returns the reported pivot info (0 on success).
func (f *SparseLDLTFactor[T]) Info() int {
	if f == nil {
		return 0
	}
	return factorInfo(f.h)
}

// Shape returns the factor dimensions (rows, cols).
func (f *SparseLDLTFactor[T]) Shape() (int, int) {
	if f == nil {
		return 0, 0
	}
	return factorShape(f.h)
}

// Solve solves A*X = b for a matrix right-hand side (one solve per column).
func (f *SparseLDLTFactor[T]) Solve(b *Matrix[T]) (*Matrix[T], error) {
	if f == nil {
		return nil, ClosedFactorError
	}
	return factorSolve(f.h, "SparseLDLT.Solve", b)
}

// SolveVec solves A*x = b for a vector right-hand side.
func (f *SparseLDLTFactor[T]) SolveVec(b []T) ([]T, error) {
	if f == nil {
		return nil, ClosedFactorError
	}
	return factorSolveVec(f.h, "SparseLDLT.SolveVec", b)
}

// Close releases the native factor handle. It is safe to call more than once.
func (f *SparseLDLTFactor[T]) Close() error {
	if f == nil {
		return nil
	}
	return factorClose(f.h)
}

// Free releases the native factor handle (alias for Close).
func (f *SparseLDLTFactor[T]) Free() error { return f.Close() }

// Success reports whether the factorization succeeded (Info() == 0).
func (f *SparseLUFactor[T]) Success() bool {
	if f == nil {
		return false
	}
	return factorSuccess(f.h)
}

// Info returns the reported pivot info (0 on success).
func (f *SparseLUFactor[T]) Info() int {
	if f == nil {
		return 0
	}
	return factorInfo(f.h)
}

// Shape returns the factor dimensions (rows, cols).
func (f *SparseLUFactor[T]) Shape() (int, int) {
	if f == nil {
		return 0, 0
	}
	return factorShape(f.h)
}

// Solve solves A*X = b for a matrix right-hand side (one solve per column).
func (f *SparseLUFactor[T]) Solve(b *Matrix[T]) (*Matrix[T], error) {
	if f == nil {
		return nil, ClosedFactorError
	}
	return factorSolve(f.h, "SparseLU.Solve", b)
}

// SolveVec solves A*x = b for a vector right-hand side.
func (f *SparseLUFactor[T]) SolveVec(b []T) ([]T, error) {
	if f == nil {
		return nil, ClosedFactorError
	}
	return factorSolveVec(f.h, "SparseLU.SolveVec", b)
}

// Close releases the native factor handle. It is safe to call more than once.
func (f *SparseLUFactor[T]) Close() error {
	if f == nil {
		return nil
	}
	return factorClose(f.h)
}

// Free releases the native factor handle (alias for Close).
func (f *SparseLUFactor[T]) Free() error { return f.Close() }

// Success reports whether the factorization succeeded (Info() == 0).
func (f *SparseQRFactor[T]) Success() bool {
	if f == nil {
		return false
	}
	return factorSuccess(f.h)
}

// Info returns the reported pivot info (0 on success).
func (f *SparseQRFactor[T]) Info() int {
	if f == nil {
		return 0
	}
	return factorInfo(f.h)
}

// Shape returns the factor dimensions (rows, cols).
func (f *SparseQRFactor[T]) Shape() (int, int) {
	if f == nil {
		return 0, 0
	}
	return factorShape(f.h)
}

// Solve solves A*X = b for a matrix right-hand side (one solve per column).
func (f *SparseQRFactor[T]) Solve(b *Matrix[T]) (*Matrix[T], error) {
	if f == nil {
		return nil, ClosedFactorError
	}
	return factorSolve(f.h, "SparseQR.Solve", b)
}

// SolveVec solves A*x = b for a vector right-hand side. For tall QR factors
// len(b) is rows and the result has length cols (least squares when tall).
func (f *SparseQRFactor[T]) SolveVec(b []T) ([]T, error) {
	if f == nil {
		return nil, ClosedFactorError
	}
	return factorSolveVec(f.h, "SparseQR.SolveVec", b)
}

// Close releases the native factor handle. It is safe to call more than once.
func (f *SparseQRFactor[T]) Close() error {
	if f == nil {
		return nil
	}
	return factorClose(f.h)
}

// Free releases the native factor handle (alias for Close).
func (f *SparseQRFactor[T]) Free() error { return f.Close() }

func (ws *Workspace[T]) sparseCheck() error {
	if ws == nil {
		return ClosedError
	}
	ws.mu.Lock()
	defer ws.mu.Unlock()
	return ws.checkLocked()
}

func (ws *Workspace[T]) sparseInput(op string, a *SparseCSC[T]) (int, error) {
	if err := ws.sparseCheck(); err != nil {
		return 0, err
	}
	if err := a.validate(op); err != nil {
		return 0, err
	}
	tag, ok := tagOf[T]()
	if !ok {
		return 0, &Error{Op: op, Status: StatusInvalidArgument, Err: unknownTypeError(typeName[T]())}
	}
	return tag, nil
}

// SparseCholesky computes a sparse Cholesky factorization with default options.
func (ws *Workspace[T]) SparseCholesky(a *SparseCSC[T]) (*SparseCholeskyFactor[T], error) {
	return ws.SparseCholeskyWith(a, SparseCholeskyOptions{})
}

// SparseCholeskyWith computes a sparse Cholesky factorization with explicit
// options.
func (ws *Workspace[T]) SparseCholeskyWith(a *SparseCSC[T], opts SparseCholeskyOptions) (*SparseCholeskyFactor[T], error) {
	const op = "SparseCholesky"
	tag, err := ws.sparseInput(op, a)
	if err != nil {
		return nil, err
	}
	if a.Rows != a.Cols {
		return nil, dimError(op, "input must be square, got %dx%d", a.Rows, a.Cols)
	}
	var pin runtime.Pinner
	desc := a.pinnedDesc(&pin)
	status, out, info := cSparseCholeskyFactor(tag, &desc, !opts.NoCheck)
	pin.Unpin()
	runtime.KeepAlive(a)
	h, err := sparseHandleFromResult[T](op, tag, out, info, a.Rows, a.Cols, status)
	if err != nil {
		return nil, err
	}
	return &SparseCholeskyFactor[T]{h: h}, nil
}

// SparseLDLT computes a sparse symmetric/Hermitian LDL^T factorization.
func (ws *Workspace[T]) SparseLDLT(a *SparseCSC[T]) (*SparseLDLTFactor[T], error) {
	const op = "SparseLDLT"
	tag, err := ws.sparseInput(op, a)
	if err != nil {
		return nil, err
	}
	if a.Rows != a.Cols {
		return nil, dimError(op, "input must be square, got %dx%d", a.Rows, a.Cols)
	}
	var pin runtime.Pinner
	desc := a.pinnedDesc(&pin)
	status, out, info := cSparseLDLTFactor(tag, &desc)
	pin.Unpin()
	runtime.KeepAlive(a)
	h, err := sparseHandleFromResult[T](op, tag, out, info, a.Rows, a.Cols, status)
	if err != nil {
		return nil, err
	}
	return &SparseLDLTFactor[T]{h: h}, nil
}

// SparseLU computes a sparse LU factorization with partial pivoting.
func (ws *Workspace[T]) SparseLU(a *SparseCSC[T]) (*SparseLUFactor[T], error) {
	const op = "SparseLU"
	tag, err := ws.sparseInput(op, a)
	if err != nil {
		return nil, err
	}
	if a.Rows != a.Cols {
		return nil, dimError(op, "input must be square, got %dx%d", a.Rows, a.Cols)
	}
	var pin runtime.Pinner
	desc := a.pinnedDesc(&pin)
	status, out, info := cSparseLUFactor(tag, &desc)
	pin.Unpin()
	runtime.KeepAlive(a)
	h, err := sparseHandleFromResult[T](op, tag, out, info, a.Rows, a.Cols, status)
	if err != nil {
		return nil, err
	}
	return &SparseLUFactor[T]{h: h}, nil
}

// SparseQR computes a sparse Householder QR factorization (rows >= cols).
func (ws *Workspace[T]) SparseQR(a *SparseCSC[T]) (*SparseQRFactor[T], error) {
	const op = "SparseQR"
	tag, err := ws.sparseInput(op, a)
	if err != nil {
		return nil, err
	}
	if a.Rows < a.Cols {
		return nil, dimError(op, "QR requires rows >= cols, got %dx%d", a.Rows, a.Cols)
	}
	var pin runtime.Pinner
	desc := a.pinnedDesc(&pin)
	status, out, info := cSparseQRFactor(tag, &desc)
	pin.Unpin()
	runtime.KeepAlive(a)
	h, err := sparseHandleFromResult[T](op, tag, out, info, a.Rows, a.Cols, status)
	if err != nil {
		return nil, err
	}
	return &SparseQRFactor[T]{h: h}, nil
}
