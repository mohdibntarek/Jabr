package jabr

import (
	"math"
	"math/cmplx"
	"sync"
)

// NumPy-style free functions built on the same libjabr kernels as the
// LinearAlgebra-style Workspace methods and factor objects. They use a shared
// default workspace per scalar type; use an explicit Workspace for control
// over thread counts and lifetime.

var (
	defaultWSMu sync.Mutex
	defaultWS   = make(map[int]any)
)

func defaultWorkspace[T Scalar]() (*Workspace[T], error) {
	tag, ok := tagOf[T]()
	if !ok {
		return nil, &Error{Op: "defaultWorkspace", Status: StatusInvalidArgument, Err: unknownTypeError(typeName[T]())}
	}
	defaultWSMu.Lock()
	defer defaultWSMu.Unlock()
	if existing, found := defaultWS[tag]; found {
		return existing.(*Workspace[T]), nil
	}
	ws, err := NewWorkspaceDefault[T]()
	if err != nil {
		return nil, err
	}
	defaultWS[tag] = ws
	return ws, nil
}

func absScalar[T Scalar](x T) float64 {
	tag, _ := tagOf[T]()
	switch tag {
	case 0:
		return math.Abs(float64(any(x).(float32)))
	case 1:
		return math.Abs(any(x).(float64))
	case 2:
		return cmplx.Abs(complex128(any(x).(complex64)))
	case 3:
		return cmplx.Abs(any(x).(complex128))
	default:
		return 0
	}
}

// Zeros returns a rows x cols row-major zero matrix (NumPy np.zeros).
func Zeros[T Scalar](rows, cols int) *Matrix[T] { return NewMatrix[T](rows, cols) }

// Ones returns a rows x cols row-major matrix of ones (NumPy np.ones).
func Ones[T Scalar](rows, cols int) *Matrix[T] {
	m := NewMatrix[T](rows, cols)
	one := oneOf[T]()
	for i := range m.Data {
		m.Data[i] = one
	}
	return m
}

// Eye returns the n x n identity matrix (NumPy np.eye).
func Eye[T Scalar](n int) *Matrix[T] { return IdentityMatrix[T](n) }

// Array copies a flat slice into a rows x cols row-major matrix (NumPy np.array).
func Array[T Scalar](data []T, rows, cols int) (*Matrix[T], error) {
	return NewMatrixFromSlice(data, rows, cols)
}

// MatMul returns the matrix product a*b (NumPy np.matmul for 2-D arrays).
func MatMul[T Scalar](a, b *Matrix[T]) (*Matrix[T], error) {
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return nil, err
	}
	return ws.Mul(a, b)
}

// MatMulVec returns a*x for a matrix a and vector x.
func MatMulVec[T Scalar](a *Matrix[T], x []T) ([]T, error) {
	if err := requireMatrix("MatMulVec", a); err != nil {
		return nil, err
	}
	if a.Cols != len(x) {
		return nil, dimError("MatMulVec", "matrix has %d columns, vector has length %d", a.Cols, len(x))
	}
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return nil, err
	}
	y := make([]T, a.Rows)
	if err := ws.Gemv(a, x, y, oneOf[T](), zeroOf[T](), nil); err != nil {
		return nil, err
	}
	return y, nil
}

// MatMulRowVec returns x*a for a vector x and matrix a.
func MatMulRowVec[T Scalar](x []T, a *Matrix[T]) ([]T, error) {
	if err := requireMatrix("MatMulRowVec", a); err != nil {
		return nil, err
	}
	if a.Rows != len(x) {
		return nil, dimError("MatMulRowVec", "matrix has %d rows, vector has length %d", a.Rows, len(x))
	}
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return nil, err
	}
	y := make([]T, a.Cols)
	if err := ws.Gemv(a, x, y, oneOf[T](), zeroOf[T](), &GemvOptions{Op: OpT}); err != nil {
		return nil, err
	}
	return y, nil
}

// Dot returns the matrix product for two matrices (NumPy np.dot 2-D case).
func Dot[T Scalar](a, b *Matrix[T]) (*Matrix[T], error) { return MatMul(a, b) }

// DotVec returns sum x[k]*y[k] (NumPy np.dot on 1-D arrays).
func DotVec[T Scalar](x, y []T) (T, error) {
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return zeroOf[T](), err
	}
	return ws.Dot(x, y)
}

// Vdot returns sum conj(x[k])*y[k] (NumPy np.vdot).
func Vdot[T Scalar](x, y []T) (T, error) {
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return zeroOf[T](), err
	}
	return ws.Dotc(x, y)
}

// Outer returns the outer product x*y^T (NumPy np.outer).
func Outer[T Scalar](x, y []T) *Matrix[T] {
	out := NewMatrix[T](len(x), len(y))
	for i, xi := range x {
		for j, yj := range y {
			out.Set(i, j, xi*yj)
		}
	}
	return out
}

// Norm returns the Euclidean norm of a vector (NumPy np.linalg.norm on 1-D).
func Norm[T Scalar](x []T) (float64, error) {
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return 0, err
	}
	return ws.Nrm2(x)
}

// MatrixNorm returns the Frobenius norm of a matrix.
func MatrixNorm[T Scalar](a *Matrix[T]) (float64, error) {
	if err := requireMatrix("MatrixNorm", a); err != nil {
		return 0, err
	}
	flat := make([]T, 0, a.Rows*a.Cols)
	for i := 0; i < a.Rows; i++ {
		for j := 0; j < a.Cols; j++ {
			flat = append(flat, a.At(i, j))
		}
	}
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return 0, err
	}
	return ws.Nrm2(flat)
}

// Trace returns the sum of the diagonal of a square matrix.
func Trace[T Scalar](a *Matrix[T]) (T, error) {
	if err := requireMatrix("Trace", a); err != nil {
		return zeroOf[T](), err
	}
	if a.Rows != a.Cols {
		return zeroOf[T](), dimError("Trace", "matrix must be square, got %dx%d", a.Rows, a.Cols)
	}
	sum := zeroOf[T]()
	for i := 0; i < a.Rows; i++ {
		sum += a.At(i, i)
	}
	return sum, nil
}

// Solve solves a*X = b using LU with partial pivoting (NumPy np.linalg.solve).
func Solve[T Scalar](a, b *Matrix[T]) (*Matrix[T], error) {
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return nil, err
	}
	return ws.Solve(a, b)
}

// SolveVec solves a*x = b for a vector right-hand side.
func SolveVec[T Scalar](a *Matrix[T], b []T) ([]T, error) {
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return nil, err
	}
	return ws.SolveVec(a, b)
}

// Inv returns the inverse of a square matrix (NumPy np.linalg.inv).
func Inv[T Scalar](a *Matrix[T]) (*Matrix[T], error) {
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return nil, err
	}
	return ws.Inv(a)
}

// Det returns the determinant of a square matrix (NumPy np.linalg.det).
func Det[T Scalar](a *Matrix[T]) (T, error) {
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return zeroOf[T](), err
	}
	return ws.Det(a)
}

// SlogDet returns (sign, log|det|) using LU (NumPy np.linalg.slogdet).
func SlogDet[T Scalar](a *Matrix[T]) (T, float64, error) {
	if err := requireMatrix("SlogDet", a); err != nil {
		return zeroOf[T](), 0, err
	}
	if a.Rows != a.Cols {
		return zeroOf[T](), 0, dimError("SlogDet", "matrix must be square, got %dx%d", a.Rows, a.Cols)
	}
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return zeroOf[T](), 0, err
	}
	f, err := ws.LUWith(a, LUOptions{NoCheck: true})
	if err != nil {
		return zeroOf[T](), 0, err
	}
	if f.info != 0 {
		return zeroOf[T](), math.Inf(-1), nil
	}
	sign := oneOf[T]()
	logabs := 0.0
	for i := 0; i < f.n; i++ {
		d := f.data.At(i, i)
		ad := absScalar(d)
		if ad == 0 {
			return zeroOf[T](), math.Inf(-1), nil
		}
		logabs += math.Log(ad)
		sign *= d / scalarFromFloat[T](ad)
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
		sign = -sign
	}
	return sign, logabs, nil
}

// Cholesky returns the lower Cholesky factor L (NumPy np.linalg.cholesky).
func Cholesky[T Scalar](a *Matrix[T]) (*Matrix[T], error) {
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return nil, err
	}
	f, err := ws.Cholesky(a)
	if err != nil {
		return nil, err
	}
	return f.L(), nil
}

// QR returns the reduced QR factors (Q, R) (NumPy np.linalg.qr).
func QR[T Scalar](a *Matrix[T]) (*Matrix[T], *Matrix[T], error) {
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return nil, nil, err
	}
	f, err := ws.QR(a)
	if err != nil {
		return nil, nil, err
	}
	return f.Q(), f.R(), nil
}

// QRPivoted returns (Q, R, p) with the 0-based column permutation p.
func QRPivoted[T Scalar](a *Matrix[T]) (*Matrix[T], *Matrix[T], []int, error) {
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return nil, nil, nil, err
	}
	f, err := ws.QRWith(a, QROptions{Pivot: true})
	if err != nil {
		return nil, nil, nil, err
	}
	return f.Q(), f.R(), f.P(), nil
}

// LU returns (P, L, U) with P*L*U == a (NumPy/SciPy-style lu).
func LU[T Scalar](a *Matrix[T]) (*Matrix[T], *Matrix[T], *Matrix[T], error) {
	if err := requireMatrix("LU", a); err != nil {
		return nil, nil, nil, err
	}
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return nil, nil, nil, err
	}
	f, err := ws.LU(a)
	if err != nil {
		return nil, nil, nil, err
	}
	p := f.P()
	P := NewMatrix[T](a.Rows, a.Rows)
	one := oneOf[T]()
	for i, pi := range p {
		P.Set(pi, i, one)
	}
	return P, f.L(), f.U(), nil
}

// LQ returns (L, Q) with a == L*Q (NumPy/SciPy-style lq).
func LQ[T Scalar](a *Matrix[T]) (*Matrix[T], *Matrix[T], error) {
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return nil, nil, err
	}
	f, err := ws.LQ(a)
	if err != nil {
		return nil, nil, err
	}
	return f.L(), f.Q(), nil
}

// LDLT returns (L, D, p) with a[p,p] == L*D*L^H.
func LDLT[T Scalar](a *Matrix[T]) (*Matrix[T], *Matrix[T], []int, error) {
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return nil, nil, nil, err
	}
	f, err := ws.LDLT(a)
	if err != nil {
		return nil, nil, nil, err
	}
	return f.L(), f.D(), f.P(), nil
}

// SolveTriangularOptions configures SolveTriangular and SolveTriangularMat.
type SolveTriangularOptions struct {
	Lower   bool
	Op      Op
	Unit    bool
	Threads int
}

func solveTriangularMatrix[T Scalar](a, b *Matrix[T], opts *SolveTriangularOptions) (*Matrix[T], error) {
	if err := requireMatrix("SolveTriangular", a, b); err != nil {
		return nil, err
	}
	if a.Rows != a.Cols {
		return nil, dimError("SolveTriangular", "coefficient matrix must be square, got %dx%d", a.Rows, a.Cols)
	}
	if b.Rows != a.Rows {
		return nil, dimError("SolveTriangular", "right-hand side has %d rows, expected %d", b.Rows, a.Rows)
	}
	o := SolveTriangularOptions{}
	if opts != nil {
		o = *opts
	}
	work := copyToRowMajor(b)
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return nil, err
	}
	err = ws.Trsm(a, work, oneOf[T](), &TriMatrixOptions{
		Lower:   o.Lower,
		Op:      o.Op,
		Unit:    o.Unit,
		Threads: o.Threads,
	})
	if err != nil {
		return nil, err
	}
	return work, nil
}

// SolveTriangular solves a triangular system with a matrix right-hand side.
func SolveTriangularMat[T Scalar](a, b *Matrix[T], opts *SolveTriangularOptions) (*Matrix[T], error) {
	return solveTriangularMatrix(a, b, opts)
}

// SolveTriangular solves a triangular system with a vector right-hand side.
func SolveTriangular[T Scalar](a *Matrix[T], b []T, opts *SolveTriangularOptions) ([]T, error) {
	if err := requireMatrix("SolveTriangular", a); err != nil {
		return nil, err
	}
	if a.Rows != a.Cols {
		return nil, dimError("SolveTriangular", "coefficient matrix must be square, got %dx%d", a.Rows, a.Cols)
	}
	if len(b) != a.Rows {
		return nil, dimError("SolveTriangular", "right-hand side has length %d, expected %d", len(b), a.Rows)
	}
	bm := NewMatrix[T](a.Rows, 1)
	for i, v := range b {
		bm.Set(i, 0, v)
	}
	out, err := solveTriangularMatrix(a, bm, opts)
	if err != nil {
		return nil, err
	}
	res := make([]T, a.Rows)
	for i := range res {
		res[i] = out.At(i, 0)
	}
	return res, nil
}
