package jabr

// Mul returns the matrix product a*b as a new row-major matrix.
func (ws *Workspace[T]) Mul(a, b *Matrix[T]) (*Matrix[T], error) {
	if err := requireMatrix("Mul", a, b); err != nil {
		return nil, err
	}
	if a.Cols != b.Rows {
		return nil, dimError("Mul", "inner dimensions do not match: %dx%d * %dx%d", a.Rows, a.Cols, b.Rows, b.Cols)
	}
	out := NewMatrix[T](a.Rows, b.Cols)
	if err := ws.Gemm(out, a, b, oneOf[T](), zeroOf[T](), nil); err != nil {
		return nil, err
	}
	return out, nil
}

// Solve solves a*x = b using an LU factorization with partial pivoting.
func (ws *Workspace[T]) Solve(a, b *Matrix[T]) (*Matrix[T], error) {
	if err := requireMatrix("Solve", a, b); err != nil {
		return nil, err
	}
	if a.Rows != a.Cols {
		return nil, dimError("Solve", "coefficient matrix must be square, got %dx%d", a.Rows, a.Cols)
	}
	if b.Rows != a.Rows {
		return nil, dimError("Solve", "right-hand side has %d rows, expected %d", b.Rows, a.Rows)
	}
	f, err := ws.LU(a)
	if err != nil {
		return nil, err
	}
	return f.Solve(b)
}

// SolveVec solves a*x = b for a vector right-hand side using LU.
func (ws *Workspace[T]) SolveVec(a *Matrix[T], b []T) ([]T, error) {
	if err := requireMatrix("SolveVec", a); err != nil {
		return nil, err
	}
	if a.Rows != a.Cols {
		return nil, dimError("SolveVec", "coefficient matrix must be square, got %dx%d", a.Rows, a.Cols)
	}
	if len(b) != a.Rows {
		return nil, dimError("SolveVec", "right-hand side has length %d, expected %d", len(b), a.Rows)
	}
	f, err := ws.LU(a)
	if err != nil {
		return nil, err
	}
	return f.SolveVec(b)
}

// Inv returns the inverse of a square matrix using an LU factorization.
func (ws *Workspace[T]) Inv(a *Matrix[T]) (*Matrix[T], error) {
	if err := requireMatrix("Inv", a); err != nil {
		return nil, err
	}
	if a.Rows != a.Cols {
		return nil, dimError("Inv", "matrix must be square, got %dx%d", a.Rows, a.Cols)
	}
	f, err := ws.LU(a)
	if err != nil {
		return nil, err
	}
	return f.Solve(IdentityMatrix[T](a.Rows))
}

// Det returns the determinant of a square matrix using an LU factorization.
func (ws *Workspace[T]) Det(a *Matrix[T]) (T, error) {
	if err := requireMatrix("Det", a); err != nil {
		return zeroOf[T](), err
	}
	if a.Rows != a.Cols {
		return zeroOf[T](), dimError("Det", "matrix must be square, got %dx%d", a.Rows, a.Cols)
	}
	// A singular matrix has determinant zero (LinearAlgebra.det), so factor
	// without the singularity check.
	f, err := ws.LUWith(a, LUOptions{NoCheck: true})
	if err != nil {
		return zeroOf[T](), err
	}
	return f.Det()
}

// Norm returns the Euclidean norm of x.
func (ws *Workspace[T]) Norm(x []T) (float64, error) { return ws.Nrm2(x) }
