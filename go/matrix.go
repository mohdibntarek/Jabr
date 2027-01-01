package jabr

import (
	"fmt"
	"math"
	"unsafe"
)

// Matrix is a dense strided matrix whose element (i, j) lives at
// Data[i*Ld+j] in RowMajor layout or Data[j*Ld+i] in ColMajor layout. Data is
// caller-owned; constructors that wrap a slice are zero-copy.
type Matrix[T Scalar] struct {
	Data   []T
	Rows   int
	Cols   int
	Ld     int
	Layout Layout
}

// NewMatrix allocates a zeroed rows x cols row-major matrix.
func NewMatrix[T Scalar](rows, cols int) *Matrix[T] {
	return NewMatrixLayout[T](rows, cols, RowMajorLayout)
}

// NewMatrixLayout allocates a zeroed rows x cols matrix with the given layout.
func NewMatrixLayout[T Scalar](rows, cols int, layout Layout) *Matrix[T] {
	if rows < 0 || cols < 0 {
		panic(fmt.Sprintf("jabr: negative matrix dimensions (%d, %d)", rows, cols))
	}
	if layout != RowMajorLayout && layout != ColMajorLayout {
		panic(fmt.Sprintf("jabr: invalid layout %d", layout))
	}
	ld := cols
	if layout == ColMajorLayout {
		ld = rows
	}
	if ld < 1 {
		ld = 1
	}
	// rows*cols must not wrap to a small length behind large dimensions.
	if rows > 0 && cols > math.MaxInt/rows {
		panic(fmt.Sprintf("jabr: matrix dimensions (%d, %d) overflow int", rows, cols))
	}
	return &Matrix[T]{
		Data:   make([]T, rows*cols),
		Rows:   rows,
		Cols:   cols,
		Ld:     ld,
		Layout: layout,
	}
}

// NewMatrixFromSlice copies a slice of length rows*cols into a row-major
// matrix.
func NewMatrixFromSlice[T Scalar](data []T, rows, cols int) (*Matrix[T], error) {
	if rows < 0 || cols < 0 || (rows > 0 && cols > math.MaxInt/rows) || len(data) != rows*cols {
		return nil, &Error{
			Op:     "NewMatrixFromSlice",
			Status: StatusInvalidArgument,
			Err:    fmt.Errorf("data length %d does not match %dx%d", len(data), rows, cols),
		}
	}
	m := NewMatrix[T](rows, cols)
	copy(m.Data, data)
	return m, nil
}

// WrapMatrix wraps a caller-owned slice as a strided matrix without copying.
func WrapMatrix[T Scalar](data []T, rows, cols, ld int, layout Layout) (*Matrix[T], error) {
	m := &Matrix[T]{Data: data, Rows: rows, Cols: cols, Ld: ld, Layout: layout}
	if err := m.validate("WrapMatrix"); err != nil {
		return nil, err
	}
	return m, nil
}

// validate checks that the shape, layout and leading dimension are consistent
// and that Data covers the whole span, so a hand-built Matrix can never make
// libjabr read or write past the Go slice.
func (m *Matrix[T]) validate(op string) error {
	rows, cols, ld, layout := m.Rows, m.Cols, m.Ld, m.Layout
	if rows < 0 || cols < 0 || (layout != RowMajorLayout && layout != ColMajorLayout) {
		return &Error{Op: op, Status: StatusInvalidArgument}
	}
	needLd := cols
	if layout == ColMajorLayout {
		needLd = rows
	}
	if ld < needLd || (rows > 0 && cols > 0 && ld < 1) {
		return &Error{
			Op:     op,
			Status: StatusInvalidArgument,
			Err:    fmt.Errorf("leading dimension %d is too small (need at least %d)", ld, needLd),
		}
	}
	var need int
	if rows > 0 && cols > 0 {
		inner, outer := cols, rows
		if layout == ColMajorLayout {
			inner, outer = rows, cols
		}
		// A span past math.MaxInt would wrap negative and pass the length
		// check below.
		if outer > 1 && ld > (math.MaxInt-inner)/(outer-1) {
			return &Error{
				Op:     op,
				Status: StatusInvalidArgument,
				Err:    fmt.Errorf("a %dx%d matrix with leading dimension %d overflows the address space", rows, cols, ld),
			}
		}
		need = (outer-1)*ld + inner
	}
	if len(m.Data) < need {
		return &Error{
			Op:     op,
			Status: StatusInvalidArgument,
			Err:    fmt.Errorf("data length %d is smaller than required span %d", len(m.Data), need),
		}
	}
	return nil
}

// RowMajor wraps a row-major slice without copying.
func RowMajor[T Scalar](data []T, rows, cols, ld int) (*Matrix[T], error) {
	return WrapMatrix(data, rows, cols, ld, RowMajorLayout)
}

// ColMajor wraps a column-major slice without copying.
func ColMajor[T Scalar](data []T, rows, cols, ld int) (*Matrix[T], error) {
	return WrapMatrix(data, rows, cols, ld, ColMajorLayout)
}

// IdentityMatrix returns the n x n row-major identity matrix.
func IdentityMatrix[T Scalar](n int) *Matrix[T] {
	m := NewMatrix[T](n, n)
	one := oneOf[T]()
	for i := 0; i < n; i++ {
		m.Set(i, i, one)
	}
	return m
}

// Shape returns (rows, cols).
func (m *Matrix[T]) Shape() (int, int) {
	if m == nil {
		return 0, 0
	}
	return m.Rows, m.Cols
}

// At returns element (i, j).
func (m *Matrix[T]) At(i, j int) T {
	if i < 0 || i >= m.Rows || j < 0 || j >= m.Cols {
		panic(fmt.Sprintf("jabr: matrix index (%d, %d) out of range for %dx%d", i, j, m.Rows, m.Cols))
	}
	if m.Layout == RowMajorLayout {
		return m.Data[i*m.Ld+j]
	}
	return m.Data[j*m.Ld+i]
}

// Set assigns element (i, j).
func (m *Matrix[T]) Set(i, j int, v T) {
	if i < 0 || i >= m.Rows || j < 0 || j >= m.Cols {
		panic(fmt.Sprintf("jabr: matrix index (%d, %d) out of range for %dx%d", i, j, m.Rows, m.Cols))
	}
	if m.Layout == RowMajorLayout {
		m.Data[i*m.Ld+j] = v
	} else {
		m.Data[j*m.Ld+i] = v
	}
}

// Clone returns a row-major copy of m.
func (m *Matrix[T]) Clone() *Matrix[T] {
	if m == nil {
		return nil
	}
	out := NewMatrix[T](m.Rows, m.Cols)
	for i := 0; i < m.Rows; i++ {
		for j := 0; j < m.Cols; j++ {
			out.Set(i, j, m.At(i, j))
		}
	}
	return out
}

// Transpose returns a zero-copy transposed view of m (the same storage with
// rows/cols and layout swapped).
func (m *Matrix[T]) Transpose() *Matrix[T] {
	if m == nil {
		return nil
	}
	layout := RowMajorLayout
	if m.Layout == RowMajorLayout {
		layout = ColMajorLayout
	}
	return &Matrix[T]{
		Data:   m.Data,
		Rows:   m.Cols,
		Cols:   m.Rows,
		Ld:     m.Ld,
		Layout: layout,
	}
}

// Conjugate returns a copy of m with every element conjugated (a copy of m for
// real scalar types).
func (m *Matrix[T]) Conjugate() *Matrix[T] {
	if m == nil {
		return nil
	}
	out := NewMatrix[T](m.Rows, m.Cols)
	for i := 0; i < m.Rows; i++ {
		for j := 0; j < m.Cols; j++ {
			out.Set(i, j, conjValue(m.At(i, j)))
		}
	}
	return out
}

// Adjoint returns the conjugate transpose of m as a new row-major matrix.
func (m *Matrix[T]) Adjoint() *Matrix[T] {
	if m == nil {
		return nil
	}
	out := NewMatrix[T](m.Cols, m.Rows)
	for i := 0; i < m.Rows; i++ {
		for j := 0; j < m.Cols; j++ {
			out.Set(j, i, conjValue(m.At(i, j)))
		}
	}
	return out
}

// checkSpan verifies that the exported shape fields describe memory inside
// m.Data: libjabr trusts the descriptor, so a short slice (or a negative or
// too-small Ld) would make it read or write out of bounds.
func (m *Matrix[T]) checkSpan() error {
	if m.Rows < 0 || m.Cols < 0 || m.Ld < 0 {
		return errNegativeSize
	}
	if m.Layout != RowMajorLayout && m.Layout != ColMajorLayout {
		return fmt.Errorf("invalid layout %d", m.Layout)
	}
	if m.Rows == 0 || m.Cols == 0 {
		return nil
	}
	inner, outer := m.Cols, m.Rows
	if m.Layout == ColMajorLayout {
		inner, outer = m.Rows, m.Cols
	}
	if m.Ld < inner {
		return fmt.Errorf("leading dimension %d is smaller than %d", m.Ld, inner)
	}
	if outer > 1 && m.Ld > (math.MaxInt-inner)/(outer-1) {
		return fmt.Errorf("a %dx%d matrix with leading dimension %d overflows the address space", m.Rows, m.Cols, m.Ld)
	}
	if need := (outer-1)*m.Ld + inner; len(m.Data) < need {
		return fmt.Errorf("data has %d elements; a %dx%d matrix with leading dimension %d needs %d", len(m.Data), m.Rows, m.Cols, m.Ld, need)
	}
	return nil
}

func (m *Matrix[T]) desc() matrixDesc {
	var data uintptr
	if len(m.Data) > 0 {
		data = uintptr(unsafe.Pointer(&m.Data[0]))
	}
	return matrixDesc{
		data:   data,
		rows:   uintptr(m.Rows),
		cols:   uintptr(m.Cols),
		ld:     uintptr(m.Ld),
		layout: int32(m.Layout),
	}
}

func vectorDescOf[T Scalar](x []T) vectorDesc {
	var data uintptr
	if len(x) > 0 {
		data = uintptr(unsafe.Pointer(&x[0]))
	}
	return vectorDesc{data: data, length: uintptr(len(x)), inc: 1}
}

func slicePointer[T Scalar](x []T) unsafe.Pointer {
	if len(x) == 0 {
		return nil
	}
	return unsafe.Pointer(&x[0])
}

// packedLen returns the number of elements in a packed triangle of order n.
func packedLen(n int) int { return n * (n + 1) / 2 }
