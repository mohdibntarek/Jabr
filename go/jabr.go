// Package jabr provides Go bindings to Jabr's native Zig matrix algebra
// library, libjabr. It exposes dense row- or column-major matrices, BLAS
// levels 1-3, dense Cholesky/LDLT/LU/QR/LQ factorizations, eigen and singular
// value decompositions, and a small LinearAlgebra-style surface (Mul, Solve,
// Inv, Det, Cholesky, QR, EigenSym, SVD, ...).
//
// The package loads libjabr dynamically at runtime. By default it builds the
// Zig project in the repository's native/ directory automatically with
// `zig build lib` (like Jabr's Julia backend), using the scalar types in
// JABR_TYPES (default all). Set JABR_LIB to an explicit libjabr path or
// JABR_ZIG/JABR_NATIVE_DIR to customize the build. Both float32/float64 and
// complex64/complex128 are supported.
package jabr

import (
	"runtime"
	"sync"
	"unsafe"
)

// ABI is the C ABI version expected from libjabr.
const ABI = 4

// Scalar is the set of element types supported by the Go bindings.
type Scalar interface {
	float32 | float64 | complex64 | complex128
}

// Layout selects row- or column-major matrix storage.
type Layout int32

const (
	RowMajorLayout Layout = 0
	ColMajorLayout Layout = 1
)

// Op selects a BLAS operation applied to an operand.
type Op int

const (
	OpN Op = 0 // no transpose
	OpT Op = 1 // transpose
	OpJ Op = 2 // conjugate
	OpC Op = 3 // conjugate transpose
)

// tagOf maps a supported Go scalar type to the C ABI tag. The second result
// reports whether T is supported.
func tagOf[T Scalar]() (int, bool) {
	var zero T
	switch any(zero).(type) {
	case float32:
		return 0, true
	case float64:
		return 1, true
	case complex64:
		return 2, true
	case complex128:
		return 3, true
	default:
		return -1, false
	}
}

func typeName[T Scalar]() string {
	tag, _ := tagOf[T]()
	switch tag {
	case 0:
		return "f32"
	case 1:
		return "f64"
	case 2:
		return "c32"
	case 3:
		return "c64"
	default:
		return "unknown"
	}
}

func isComplex[T Scalar]() bool {
	tag, _ := tagOf[T]()
	return tag == 2 || tag == 3
}

func scalarFromFloat[T Scalar](x float64) T {
	var z T
	switch p := any(&z).(type) {
	case *float32:
		*p = float32(x)
	case *float64:
		*p = x
	case *complex64:
		*p = complex(float32(x), 0)
	case *complex128:
		*p = complex(x, 0)
	}
	return z
}

func oneOf[T Scalar]() T { return scalarFromFloat[T](1) }

func zeroOf[T Scalar]() T {
	var z T
	return z
}

func conjValue[T Scalar](x T) T {
	var z T
	switch p := any(&z).(type) {
	case *complex64:
		v := any(x).(complex64)
		*p = complex(real(v), -imag(v))
	case *complex128:
		v := any(x).(complex128)
		*p = complex(real(v), -imag(v))
	default:
		return x
	}
	return z
}

// Workspace owns libjabr packing buffers and worker threads for one scalar
// type. A workspace serves one call at a time; the Go binding serializes calls
// with an internal mutex, so a Workspace is safe to share between goroutines.
type Workspace[T Scalar] struct {
	ptr  unsafe.Pointer
	tag  int
	mu   sync.Mutex
	dead bool
	// pin holds the operand buffers of the call in progress (guarded by mu).
	pin runtime.Pinner
}

// mdesc and vdesc build C descriptors for a call made under ws.mu, pinning
// the data until ws.unlock. Descriptors carry addresses as uintptr (cgo
// rejects Go pointers stored in memory passed to C), and a uintptr does not
// follow its object: without pinning, which also moves the buffer to the
// heap, a stack-allocated slice could be relocated by stack growth between
// building the descriptor and the C call.
func (ws *Workspace[T]) mdesc(m *Matrix[T]) matrixDesc {
	if len(m.Data) > 0 {
		ws.pin.Pin(&m.Data[0])
	}
	return m.desc()
}

func (ws *Workspace[T]) vdesc(x []T) vectorDesc {
	if len(x) > 0 {
		ws.pin.Pin(&x[0])
	}
	return vectorDescOf(x)
}

// unlock releases the call's pins and the workspace lock.
func (ws *Workspace[T]) unlock() {
	ws.pin.Unpin()
	ws.mu.Unlock()
}

// NewWorkspace creates a workspace for T with at most maxThreads workers
// (0 is clamped to 1 by libjabr; negative values are an error). It loads libjabr, building the
// Zig native library first when needed.
func NewWorkspace[T Scalar](maxThreads int) (*Workspace[T], error) {
	if maxThreads < 0 {
		// A negative count would wrap to a huge size_t.
		return nil, &Error{Op: "NewWorkspace", Status: StatusInvalidArgument, Err: errNegativeSize}
	}
	tag, ok := tagOf[T]()
	if !ok {
		return nil, &Error{Op: "NewWorkspace", Status: StatusInvalidArgument, Err: unknownTypeError(typeName[T]())}
	}
	if err := Load(); err != nil {
		return nil, err
	}
	if !cHasType(typeName[T]()) {
		return nil, &Error{
			Op:     "NewWorkspace",
			Status: StatusInvalidArgument,
			Err:    errUncompiledType(typeName[T]()),
		}
	}
	ptr, status := cWorkspaceCreate(tag, maxThreads)
	if err := statusError("NewWorkspace", status, 0); err != nil {
		return nil, err
	}
	return &Workspace[T]{ptr: ptr, tag: tag}, nil
}

// NewWorkspaceDefault creates a workspace sized from runtime.GOMAXPROCS(0).
func NewWorkspaceDefault[T Scalar]() (*Workspace[T], error) {
	n := runtime.GOMAXPROCS(0)
	if n < 1 {
		n = 1
	}
	return NewWorkspace[T](n)
}

// Close releases the workspace. It is safe to call Close more than once.
func (ws *Workspace[T]) Close() {
	if ws == nil {
		return
	}
	ws.mu.Lock()
	defer ws.unlock()
	if ws.dead {
		return
	}
	ws.dead = true
	cWorkspaceDestroy(ws.tag, ws.ptr)
	ws.ptr = nil
}

// MaxThreads returns the workspace's configured maximum thread count.
func (ws *Workspace[T]) MaxThreads() int {
	if ws == nil {
		return 0
	}
	ws.mu.Lock()
	defer ws.unlock()
	if ws.dead {
		return 0
	}
	return cWorkspaceMaxThreads(ws.tag, ws.ptr)
}

func (ws *Workspace[T]) checkLocked() error {
	if ws == nil || ws.dead || ws.ptr == nil {
		return ClosedError
	}
	return nil
}

func (ws *Workspace[T]) threadCount(threads int) int {
	if threads < 0 {
		// libjabr rejects a zero count with StatusInvalidThreadCount, so a
		// negative request surfaces as an error instead of running on 1 thread.
		return 0
	}
	if threads == 0 {
		return 1
	}
	return threads
}
