package jabr

import (
	"errors"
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

// unitOf returns x/|x|, treating infinite components as ±1 (and finite
// components of an infinite value as 0) so an infinite pivot keeps its sign
// instead of producing Inf/Inf = NaN.
func unitOf[T Scalar](x T) T {
	var z complex128
	switch v := any(x).(type) {
	case float32:
		z = complex(float64(v), 0)
	case float64:
		z = complex(v, 0)
	case complex64:
		z = complex128(v)
	case complex128:
		z = v
	}
	re, im := real(z), imag(z)
	if math.IsInf(re, 0) || math.IsInf(im, 0) {
		re, im = infUnit(re), infUnit(im)
	}
	// Scale by the larger component first, so a finite value whose modulus
	// overflows (1.5e308+1.5e308i) still has a direction.
	if big := math.Max(math.Abs(re), math.Abs(im)); big > 0 && !math.IsInf(big, 0) {
		re, im = re/big, im/big
	}
	a := math.Hypot(re, im)
	u := complex(re/a, im/a)
	var out T
	switch p := any(&out).(type) {
	case *float32:
		*p = float32(real(u))
	case *float64:
		*p = real(u)
	case *complex64:
		*p = complex64(u)
	case *complex128:
		*p = u
	}
	return out
}

// nanOf returns NaN (NaN+NaN i for complex types).
func nanOf[T Scalar]() T {
	n := math.NaN()
	var out T
	switch p := any(&out).(type) {
	case *float32:
		*p = float32(n)
	case *float64:
		*p = n
	case *complex64:
		*p = complex(float32(n), float32(n))
	case *complex128:
		*p = complex(n, n)
	}
	return out
}

// infUnit maps ±Inf to ±1 and finite values to 0 (NaN stays NaN).
func infUnit(x float64) float64 {
	switch {
	case math.IsInf(x, 1):
		return 1
	case math.IsInf(x, -1):
		return -1
	case math.IsNaN(x):
		return x
	}
	return 0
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
	// The LU runs to completion past a zero pivot (NoCheck), so every pivot
	// is inspected: a NaN pivot makes the result NaN even when another pivot
	// is zero (as in Julia, where -Inf + NaN is NaN).
	sign := oneOf[T]()
	logabs := 0.0
	zero, nan := false, false
	for i := 0; i < f.n; i++ {
		d := f.data.At(i, i)
		// d != d when any component is NaN; |Inf+NaN i| is +Inf, so the NaN
		// would not reach logabs.
		if d != d {
			nan = true
		}
		ad := absScalar(d)
		if ad == 0 {
			zero = true
			continue
		}
		logabs += math.Log(ad)
		sign *= unitOf(d)
	}
	// A zero pivot with an infinite one is NaN too (-Inf + Inf, as in Julia).
	if nan || math.IsNaN(logabs) || (zero && math.IsInf(logabs, 1)) {
		return nanOf[T](), math.NaN(), nil
	}
	if zero {
		return zeroOf[T](), math.Inf(-1), nil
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

// Eig returns the complex eigenvalues and unit-norm eigenvectors (columns) of
// a general square matrix (NumPy np.linalg.eig).
func Eig[T Scalar](a *Matrix[T]) ([]complex128, *Matrix[complex128], error) {
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return nil, nil, err
	}
	f, err := ws.Eigen(a)
	if err != nil {
		return nil, nil, err
	}
	return f.Values(), f.Vectors(), nil
}

// Eigvals returns the complex eigenvalues of a general square matrix (NumPy
// np.linalg.eigvals).
func Eigvals[T Scalar](a *Matrix[T]) ([]complex128, error) {
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return nil, err
	}
	return ws.Eigvals(a)
}

// Eigh returns the real ascending eigenvalues and orthonormal eigenvectors of
// a symmetric/Hermitian matrix, reading the lower triangle (NumPy
// np.linalg.eigh with UPLO="L").
func Eigh[T Scalar](a *Matrix[T]) ([]float64, *Matrix[T], error) {
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return nil, nil, err
	}
	f, err := ws.EigenSymWith(a, EigenOptions{Lower: true})
	if err != nil {
		return nil, nil, err
	}
	return f.Values(), f.Vectors(), nil
}

// Eigvalsh returns the real ascending eigenvalues of a symmetric/Hermitian
// matrix, reading the lower triangle (NumPy np.linalg.eigvalsh).
func Eigvalsh[T Scalar](a *Matrix[T]) ([]float64, error) {
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return nil, err
	}
	return ws.EigvalsSym(a, EigenOptions{Lower: true})
}

// SVD returns (U, S, Vt) with descending S (NumPy np.linalg.svd). U and Vt
// are square when fullMatrices is true and thin otherwise.
func SVD[T Scalar](a *Matrix[T], fullMatrices bool) (*Matrix[T], []float64, *Matrix[T], error) {
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return nil, nil, nil, err
	}
	f, err := ws.SVDWith(a, SVDOptions{Full: fullMatrices})
	if err != nil {
		return nil, nil, nil, err
	}
	return f.U(), f.S(), f.Vt(), nil
}

// SVDVals returns the singular values in descending order (NumPy
// np.linalg.svdvals).
func SVDVals[T Scalar](a *Matrix[T]) ([]float64, error) {
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return nil, err
	}
	return ws.SVDVals(a)
}

// epsOf returns the machine epsilon of T's real precision.
func epsOf[T Scalar]() float64 {
	if tag, _ := tagOf[T](); tag == 0 || tag == 2 {
		return float64(math.Nextafter32(1, 2) - 1)
	}
	return math.Nextafter(1, 2) - 1
}

// Cond returns the 2-norm condition number S[0]/S[k-1] (NumPy
// np.linalg.cond); +Inf when S[k-1] is exactly zero.
func Cond[T Scalar](a *Matrix[T]) (float64, error) {
	s, err := SVDVals(a)
	if err != nil {
		return 0, err
	}
	if len(s) == 0 {
		return 0, &Error{Op: "Cond", Status: StatusInvalidArgument, Err: errors.New("empty matrix")}
	}
	if s[len(s)-1] == 0 {
		return math.Inf(1), nil
	}
	return s[0] / s[len(s)-1], nil
}

// MatrixRank returns the number of singular values above tol (NumPy
// np.linalg.matrix_rank). A negative tol selects S[0]*max(m, n)*eps.
func MatrixRank[T Scalar](a *Matrix[T], tol float64) (int, error) {
	if math.IsNaN(tol) {
		return 0, &Error{Op: "MatrixRank", Status: StatusInvalidArgument, Err: errors.New("tol is NaN")}
	}
	s, err := SVDVals(a)
	if err != nil {
		return 0, err
	}
	if len(s) == 0 {
		return 0, nil
	}
	if tol < 0 {
		tol = s[0] * float64(max(a.Rows, a.Cols)) * epsOf[T]()
	}
	r := 0
	for _, v := range s {
		if v > tol {
			r++
		}
	}
	return r, nil
}

// Pinv returns the Moore-Penrose pseudo-inverse via the thin SVD (NumPy
// np.linalg.pinv). Singular values at or below rcond*S[0] are dropped; a
// negative rcond selects NumPy's default 1e-15.
func Pinv[T Scalar](a *Matrix[T], rcond float64) (*Matrix[T], error) {
	if math.IsNaN(rcond) {
		return nil, &Error{Op: "Pinv", Status: StatusInvalidArgument, Err: errors.New("rcond is NaN")}
	}
	ws, err := defaultWorkspace[T]()
	if err != nil {
		return nil, err
	}
	f, err := ws.SVD(a)
	if err != nil {
		return nil, err
	}
	if rcond < 0 {
		rcond = 1e-15
	}
	s := f.S()
	cutoff := 0.0
	if len(s) > 0 {
		cutoff = rcond * s[0]
	}
	v := f.V()
	for j, sj := range s {
		scale := zeroOf[T]()
		if sj > cutoff {
			scale = scalarFromFloat[T](1 / sj)
		}
		for i := 0; i < v.Rows; i++ {
			v.Set(i, j, v.At(i, j)*scale)
		}
	}
	return ws.Mul(v, f.U().Adjoint())
}
