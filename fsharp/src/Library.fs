namespace Jabr.FSharp

open System
open Jabr

module internal Internal =
    let withWorkspace (f: Jabr.Workspace -> 'T) =
        let ws = new Jabr.Workspace(1)
        try
            f ws
        finally
            ws.Dispose()

    /// Factor objects keep using the workspace they were created on (for
    /// Solve/Reconstruct), so it must outlive the call. They use the calling
    /// thread's default workspace (its methods are synchronized, and it is never
    /// disposed) instead of each owning a native workspace that only the
    /// finalizer would free.
    let withFactorWorkspace (f: Jabr.Workspace -> 'T) = f Jabr.Workspace.DefaultWorkspace

/// Dense row-major double-precision matrix wrapping Jabr.Matrix.
type Matrix(inner: Jabr.Matrix) =
    new(rows: int, cols: int) = Matrix(new Jabr.Matrix(rows, cols))
    new(rows: double[][]) = Matrix(new Jabr.Matrix(rows))
    new(values: double[,]) = Matrix(new Jabr.Matrix(values))

    member _.Raw = inner
    member _.Rows = inner.Rows
    member _.Cols = inner.Cols
    member _.Size = inner.Rows * inner.Cols

    member _.Item
        with get (i: int, j: int) = inner.[i, j]
        and set (i: int, j: int) (value: double) = inner.[i, j] <- value

    member _.Flat(i: int) = inner.Flat(i)
    member _.ToFlat() =
        let out = Array.zeroCreate<double> (inner.Rows * inner.Cols)
        let mutable k = 0
        for i in 0 .. inner.Rows - 1 do
            for j in 0 .. inner.Cols - 1 do
                out.[k] <- inner.[i, j]
                k <- k + 1
        out

    member _.ToArray() = inner.ToArray()
    member _.ToRows() = inner.ToRows()
    member _.Clone() = Matrix(inner.CloneMatrix())
    member _.Transpose() = Matrix(inner.Transpose())
    member _.Adjoint() = Matrix(inner.Adjoint())
    member _.Conjugate() = Matrix(inner.Conjugate())
    member this.T = this.Transpose()
    member this.H = this.Adjoint()
    member _.Norm() = inner.Norm()
    member _.Trace() = inner.Trace()

    override _.ToString() = inner.ToString()

    static member Zeros(rows: int, cols: int) = Matrix(Jabr.Matrix.Zeros(rows, cols))
    static member Ones(rows: int, cols: int) = Matrix(Jabr.Matrix.Ones(rows, cols))
    static member Eye(n: int) = Matrix(Jabr.Matrix.Eye(n))
    static member OfRows(rows: double[][]) = Matrix(rows)
    static member OfArray2D(values: double[,]) = Matrix(values)

    static member FromFlat(values: double[], rows: int, cols: int) =
        Matrix(Jabr.Matrix.FromFlat(values, rows, cols))

    static member (~-) (a: Matrix) =
        let out = new Matrix(a.Rows, a.Cols)
        for i in 0 .. a.Rows - 1 do
            for j in 0 .. a.Cols - 1 do
                out.[i, j] <- -a.[i, j]
        out

    static member (+) (a: Matrix, b: Matrix) =
        if a.Rows <> b.Rows || a.Cols <> b.Cols then
            raise (Jabr.JabrException("Matrix addition: dimensions do not match", 2, 0L, null))
        let out = new Matrix(a.Rows, a.Cols)
        for i in 0 .. a.Rows - 1 do
            for j in 0 .. a.Cols - 1 do
                out.[i, j] <- a.[i, j] + b.[i, j]
        out

    static member (-) (a: Matrix, b: Matrix) = a + (-b)

    static member (*) (a: Matrix, b: Matrix) =
        Matrix(Internal.withWorkspace (fun ws -> ws.Mul(a.Raw, b.Raw)))

    static member (*) (a: Matrix, x: double[]) =
        if x.Length <> a.Cols then
            raise (Jabr.JabrException("Mul: vector length does not match matrix columns", 2, 0L, null))
        Internal.withWorkspace (fun ws ->
            let y = Array.zeroCreate<double> a.Rows
            ws.Gemv(a.Raw, x, y, 1.0, 0.0, Op.N)
            y)

    static member (*) (a: Matrix, s: double) =
        let out = new Matrix(a.Rows, a.Cols)
        for i in 0 .. a.Rows - 1 do
            for j in 0 .. a.Cols - 1 do
                out.[i, j] <- a.[i, j] * s
        out

    static member (*) (s: double, a: Matrix) = a * s

    static member (/) (a: Matrix, s: double) =
        if s = 0.0 then
            raise (Jabr.JabrException("Matrix division: division by zero", 4, 0L, null))
        a * (1.0 / s)

/// Compressed sparse column (CSC, 0-based) double-precision matrix. The
/// constructors reject non-canonical input (unsorted or duplicate row indices
/// within a column); convert it with SparseMatrix.Canonicalize, which sorts and
/// sums duplicates into new arrays. The constructor wraps unativeint (size_t)
/// index arrays and the values without copying; they must stay alive and
/// unmodified while the matrix is used. int index arrays need a copy: convert
/// them with SparseMatrix.Canonicalize.
type SparseMatrix(inner: Jabr.SparseMatrix) =
    new(rows: int, cols: int, colPtr: unativeint[], rowVal: unativeint[], nzVal: double[]) =
        SparseMatrix(new Jabr.SparseMatrix(rows, cols, colPtr, rowVal, nzVal))

    static member Canonicalize(rows: int, cols: int, colPtr: int[], rowVal: int[], nzVal: double[]) =
        SparseMatrix(Jabr.SparseMatrix.Canonicalize(rows, cols, colPtr, rowVal, nzVal))

    member _.Raw = inner
    member _.Rows = inner.Rows
    member _.Cols = inner.Cols
    member _.Nnz = inner.Nnz
    member _.ColPtr() = inner.ColPtr()
    member _.RowVal() = inner.RowVal()
    member _.NzVal() = inner.NzVal()
    member _.ToDense() = Matrix(inner.ToDense())

    static member Zeros(rows: int, cols: int) =
        SparseMatrix(Jabr.SparseMatrix.Zeros(rows, cols))

    static member FromTriplets(rows: int, cols: int, rowIdx: int[], colIdx: int[], values: double[]) =
        SparseMatrix(Jabr.SparseMatrix.FromTriplets(rows, cols, rowIdx, colIdx, values))

    static member FromDense(a: Matrix) =
        SparseMatrix(Jabr.SparseMatrix.FromDense(a.Raw))

    override _.ToString() = inner.ToString()

/// Cholesky factorization A = L*L^T.
type CholeskyFactor(inner: Jabr.CholeskyFactor) =
    member _.Raw = inner
    member _.Success = inner.Success
    member _.Info = inner.Info
    member _.Factors() = Matrix(inner.Factors())
    member _.L() = Matrix(inner.L())
    member _.U() = Matrix(inner.U())
    member _.Solve(b: Matrix) = Matrix(inner.Solve(b.Raw))
    member _.Solve(b: double[]) = inner.Solve(b)
    member _.Reconstruct() = Matrix(inner.Reconstruct())
    member _.Det() = inner.Det()

/// LU factorization with partial pivoting.
type LUFactor(inner: Jabr.LUFactor) =
    member _.Raw = inner
    member _.Success = inner.Success
    member _.Info = inner.Info
    member _.Factors() = Matrix(inner.Factors())
    member _.P() = inner.P()
    member _.IPiv() = inner.IPiv()
    member _.L() = Matrix(inner.L())
    member _.U() = Matrix(inner.U())
    member _.Solve(b: Matrix) = Matrix(inner.Solve(b.Raw))
    member _.Solve(b: double[]) = inner.Solve(b)
    member _.Reconstruct() = Matrix(inner.Reconstruct())
    member _.Det() = inner.Det()

/// Householder QR factorization.
type QRFactor(inner: Jabr.QRFactor) =
    member _.Raw = inner
    member _.Success = inner.Success
    member _.Info = inner.Info
    member _.Pivoted = inner.Pivoted
    member _.Factors() = Matrix(inner.Factors())
    member _.Tau() = inner.Tau()
    member _.P() = inner.P()
    member _.Q() = Matrix(inner.Q())
    member _.QFull() = Matrix(inner.QFull())
    member _.R() = Matrix(inner.R())
    member _.Solve(b: Matrix) = Matrix(inner.Solve(b.Raw))
    member _.Solve(b: double[]) = inner.Solve(b)
    member _.Reconstruct() = Matrix(inner.Reconstruct())
    member _.Det() = inner.Det()

/// Symmetric LDL^T factorization.
type LDLTFactor(inner: Jabr.LDLTFactor) =
    member _.Raw = inner
    member _.Success = inner.Success
    member _.Info = inner.Info
    member _.Hermitian = inner.Hermitian
    member _.L() = Matrix(inner.L())
    member _.D() = Matrix(inner.D())
    member _.P() = inner.P()
    member _.Block2() = inner.Block2()
    member _.Solve(b: Matrix) = Matrix(inner.Solve(b.Raw))
    member _.Solve(b: double[]) = inner.Solve(b)
    member _.Reconstruct() = Matrix(inner.Reconstruct())
    member _.Det() = inner.Det()

/// LQ factorization A = L*Q.
type LQFactor(inner: Jabr.LQFactor) =
    member _.Raw = inner
    member _.Success = inner.Success
    member _.Info = inner.Info
    member _.L() = Matrix(inner.L())
    member _.Q() = Matrix(inner.Q())
    member _.Factors() = Matrix(inner.Factors())
    member _.Qr = QRFactor(inner.Qr)
    member _.Solve(b: Matrix) = Matrix(inner.Solve(b.Raw))
    member _.Solve(b: double[]) = inner.Solve(b)
    member _.Reconstruct() = Matrix(inner.Reconstruct())
    member _.Det() = inner.Det()

/// Sparse Cholesky factorization A = L*L^T (reads only the lower triangle of A).
type SparseCholeskyFactor(inner: Jabr.SparseCholeskyFactor) =
    member _.Raw = inner
    member _.Success = inner.Success
    member _.Info = inner.Info
    member _.Rows = inner.Rows
    member _.Cols = inner.Cols
    member _.IsDisposed = inner.IsDisposed
    member _.Close() = inner.Close()
    member _.Dispose() = inner.Dispose()
    member _.Solve(b: Matrix) = Matrix(inner.Solve(b.Raw))
    member _.Solve(b: double[]) = inner.Solve(b)
    member _.Solve(b: double[,]) = inner.Solve(b)

    interface IDisposable with
        member _.Dispose() = inner.Dispose()

/// Sparse LDL^T factorization (reads only the lower triangle of A).
type SparseLDLTFactor(inner: Jabr.SparseLDLTFactor) =
    member _.Raw = inner
    member _.Success = inner.Success
    member _.Info = inner.Info
    member _.Rows = inner.Rows
    member _.Cols = inner.Cols
    member _.IsDisposed = inner.IsDisposed
    member _.Close() = inner.Close()
    member _.Dispose() = inner.Dispose()
    member _.Solve(b: Matrix) = Matrix(inner.Solve(b.Raw))
    member _.Solve(b: double[]) = inner.Solve(b)
    member _.Solve(b: double[,]) = inner.Solve(b)

    interface IDisposable with
        member _.Dispose() = inner.Dispose()

/// Sparse LU factorization with partial pivoting.
type SparseLUFactor(inner: Jabr.SparseLUFactor) =
    member _.Raw = inner
    member _.Success = inner.Success
    member _.Info = inner.Info
    member _.Rows = inner.Rows
    member _.Cols = inner.Cols
    member _.IsDisposed = inner.IsDisposed
    member _.Close() = inner.Close()
    member _.Dispose() = inner.Dispose()
    member _.Solve(b: Matrix) = Matrix(inner.Solve(b.Raw))
    member _.Solve(b: double[]) = inner.Solve(b)
    member _.Solve(b: double[,]) = inner.Solve(b)

    interface IDisposable with
        member _.Dispose() = inner.Dispose()

/// Sparse Householder QR factorization (requires rows >= cols).
type SparseQRFactor(inner: Jabr.SparseQRFactor) =
    member _.Raw = inner
    member _.Success = inner.Success
    member _.Info = inner.Info
    member _.Rows = inner.Rows
    member _.Cols = inner.Cols
    member _.IsDisposed = inner.IsDisposed
    member _.Close() = inner.Close()
    member _.Dispose() = inner.Dispose()
    member _.Solve(b: Matrix) = Matrix(inner.Solve(b.Raw))
    member _.Solve(b: double[]) = inner.Solve(b)
    member _.Solve(b: double[,]) = inner.Solve(b)

    interface IDisposable with
        member _.Dispose() = inner.Dispose()

/// Symmetric eigendecomposition A = V*diag(w)*V^T with real ascending eigenvalues.
type SymEigenFactor(inner: Jabr.SymEigenFactor) =
    member _.Raw = inner
    member _.Hermitian = inner.Hermitian
    member _.Values() = inner.Values()
    member _.Vectors() = Matrix(inner.Vectors())

    /// Rebuilds V*diag(w)*V^T with a temporary workspace, so the factor stays usable
    /// after the workspace that produced it is disposed.
    member _.Reconstruct() =
        let v = inner.Vectors()
        let w = inner.Values()
        let vd = v.CloneMatrix()
        for i in 0 .. vd.Rows - 1 do
            for j in 0 .. vd.Cols - 1 do
                vd.[i, j] <- vd.[i, j] * w.[j]
        Matrix(Internal.withWorkspace (fun ws -> ws.Mul(vd, v.Transpose())))

/// General eigendecomposition A = V*diag(w)*inv(V) with complex eigenvalues/eigenvectors.
type EigenFactor(inner: Jabr.EigenFactor) =
    member _.Raw = inner
    member _.Hermitian = inner.Hermitian
    member _.Values() = inner.Values()
    member _.Vectors() = inner.Vectors()
    member _.Reconstruct() = inner.Reconstruct()

/// Singular value decomposition A = U*diag(S)*Vt with descending singular values.
type SVDFactor(inner: Jabr.SVDFactor) =
    member _.Raw = inner
    member _.Full = inner.Full
    member _.U() = Matrix(inner.U())
    member _.S() = inner.S()
    member _.Vt() = Matrix(inner.Vt())
    member _.V() = Matrix(inner.V())

    /// Rebuilds U[:, :k]*diag(S)*Vt[:k, :] with a temporary workspace, so the factor
    /// stays usable after the workspace that produced it is disposed.
    member _.Reconstruct() =
        let u = inner.U()
        let s = inner.S()
        let vt = inner.Vt()
        let k = s.Length
        let us = Jabr.Matrix(u.Rows, k)
        for i in 0 .. u.Rows - 1 do
            for j in 0 .. k - 1 do
                us.[i, j] <- u.[i, j] * s.[j]
        let vk = Jabr.Matrix(k, vt.Cols)
        for i in 0 .. k - 1 do
            for j in 0 .. vt.Cols - 1 do
                vk.[i, j] <- vt.[i, j]
        Matrix(Internal.withWorkspace (fun ws -> ws.Mul(us, vk)))

/// A libjabr workspace for double-precision matrices.
type Workspace(maxThreads: int) =
    let inner = new Jabr.Workspace(maxThreads)

    new() = new Workspace(1)

    member _.Raw = inner
    member _.MaxThreads = inner.MaxThreads
    member _.Dispose() = inner.Dispose()

    interface IDisposable with
        member _.Dispose() = inner.Dispose()

    member _.Mul(a: Matrix, b: Matrix) = Matrix(inner.Mul(a.Raw, b.Raw))

    member _.Solve(a: Matrix, b: Matrix) = Matrix(inner.Solve(a.Raw, b.Raw))
    member _.Solve(a: Matrix, b: double[]) = inner.Solve(a.Raw, b)
    member _.Inv(a: Matrix) = Matrix(inner.Inv(a.Raw))
    member _.Det(a: Matrix) = inner.Det(a.Raw)
    member _.Cholesky(a: Matrix) = CholeskyFactor(inner.Cholesky(a.Raw))
    member _.Lu(a: Matrix) = LUFactor(inner.Lu(a.Raw))

    member _.Qr(a: Matrix, pivot: bool) =
        QRFactor(inner.Qr(a.Raw, pivot))

    member _.Ldlt(a: Matrix, unpivoted: bool) =
        LDLTFactor(inner.Ldlt(a.Raw, unpivoted))

    member _.Lq(a: Matrix) = LQFactor(inner.Lq(a.Raw))

    member _.SparseCholesky(a: SparseMatrix) =
        SparseCholeskyFactor(inner.SparseCholesky(a.Raw, true))

    member _.SparseCholesky(a: SparseMatrix, check: bool) =
        SparseCholeskyFactor(inner.SparseCholesky(a.Raw, check))

    member _.SparseLdlt(a: SparseMatrix) =
        SparseLDLTFactor(inner.SparseLdlt(a.Raw))

    member _.SparseLu(a: SparseMatrix) =
        SparseLUFactor(inner.SparseLu(a.Raw))

    member _.SparseQr(a: SparseMatrix) =
        SparseQRFactor(inner.SparseQr(a.Raw))

    member _.EigenSym(a: Matrix, lower: bool) = SymEigenFactor(inner.EigenSym(a.Raw, lower))
    member _.Eigen(a: Matrix) = EigenFactor(inner.Eigen(a.Raw))
    member _.Svd(a: Matrix, full: bool) = SVDFactor(inner.Svd(a.Raw, full))
    member _.EigvalsSym(a: Matrix, lower: bool) = inner.EigvalsSym(a.Raw, lower)
    member _.Eigvals(a: Matrix) = inner.Eigvals(a.Raw)
    member _.Svdvals(a: Matrix) = inner.Svdvals(a.Raw)

    member _.SolveTriangular(a: Matrix, b: Matrix, lower: bool) =
        let work = b.Clone()
        inner.SolveTriangular(a.Raw, work.Raw, lower, Op.N, false)
        work

    member _.SolveTriangular(a: Matrix, b: double[], lower: bool) =
        inner.SolveTriangular(a.Raw, b, lower, Op.N, false)

    member _.Gemm(c: Matrix, a: Matrix, b: Matrix, alpha: double, beta: double, opA: Op, opB: Op, threads: int) =
        inner.Gemm(c.Raw, a.Raw, b.Raw, alpha, beta, opA, opB, threads)

    member _.Gemv(a: Matrix, x: double[], y: double[], alpha: double, beta: double, opA: Op) =
        inner.Gemv(a.Raw, x, y, alpha, beta, opA)

    member _.Trsm(a: Matrix, x: Matrix, alpha: double, upper: bool, opA: Op, unit: bool, sideLeft: bool, threads: int) =
        inner.Trsm(a.Raw, x.Raw, alpha, upper, opA, unit, sideLeft, threads)

    member _.Trmm(a: Matrix, x: Matrix, alpha: double, upper: bool, opA: Op, unit: bool, sideLeft: bool, threads: int) =
        inner.Trmm(a.Raw, x.Raw, alpha, upper, opA, unit, sideLeft, threads)

    member _.Dot(x: double[], y: double[]) = inner.Dot(x, y)
    member _.Dotc(x: double[], y: double[]) = inner.Dotc(x, y)
    member _.Nrm2(x: double[]) = inner.Nrm2(x)
    member _.Asum(x: double[]) = inner.Asum(x)
    member _.Iamax(x: double[]) = inner.Iamax(x)
    member _.Axpy(alpha: double, x: double[], y: double[]) = inner.Axpy(alpha, x, y)
    member _.Axpby(alpha: double, x: double[], beta: double, y: double[]) = inner.Axpby(alpha, x, beta, y)
    member _.Scal(alpha: double, x: double[]) = inner.Scal(alpha, x)
    member _.Copy(x: double[], y: double[]) = inner.Copy(x, y)
    member _.Swap(x: double[], y: double[]) = inner.Swap(x, y)
    member _.Rot(x: double[], y: double[], c: double, s: double) = inner.Rot(x, y, c, s)
    member _.Rotg(a: double, b: double) = inner.Rotg(a, b)

/// Library information helpers.
module JabrInfo =
    let load () = Jabr.JabrInfo.Load()
    let libraryPath () = Jabr.JabrInfo.LibraryPath
    let version () = Jabr.JabrInfo.Version
    let hasType (tag: string) = Jabr.JabrInfo.HasType(tag)
    let availableTags () = Jabr.JabrInfo.AvailableTags() |> Seq.toArray
    let scalarSize (tag: string) = int (Jabr.JabrInfo.ScalarSize(tag))
    let scalarAlign (tag: string) = int (Jabr.JabrInfo.ScalarAlign(tag))

/// Julia LinearAlgebra-style free functions.
module LinearAlgebra =
    let zeros rows cols = Matrix.Zeros(rows, cols)
    let ones rows cols = Matrix.Ones(rows, cols)
    let eye n = Matrix.Eye(n)
    let array (rows: double[][]) = Matrix(rows)
    let array2D (values: double[,]) = Matrix(values)
    let transpose (a: Matrix) = a.Transpose()
    let adjoint (a: Matrix) = a.Adjoint()
    let conjugate (a: Matrix) = a.Conjugate()
    let mul (a: Matrix) (b: Matrix) = a * b
    let mulVec (a: Matrix) (x: double[]) = a * x
    let solve (a: Matrix) (b: Matrix) = Internal.withWorkspace (fun ws -> Matrix(ws.Solve(a.Raw, b.Raw)))
    let solveVec (a: Matrix) (b: double[]) = Internal.withWorkspace (fun ws -> ws.Solve(a.Raw, b))
    let inv (a: Matrix) = Internal.withWorkspace (fun ws -> Matrix(ws.Inv(a.Raw)))
    let det (a: Matrix) = Internal.withWorkspace (fun ws -> ws.Det(a.Raw))
    let cholesky (a: Matrix) = Internal.withFactorWorkspace (fun ws -> CholeskyFactor(ws.Cholesky(a.Raw)))
    let lu (a: Matrix) = Internal.withFactorWorkspace (fun ws -> LUFactor(ws.Lu(a.Raw)))

    let qr (a: Matrix) =
        Internal.withFactorWorkspace (fun ws -> QRFactor(ws.Qr(a.Raw, false)))

    let qrPivoted (a: Matrix) =
        Internal.withFactorWorkspace (fun ws -> QRFactor(ws.Qr(a.Raw, true)))

    let ldlt (a: Matrix) =
        Internal.withFactorWorkspace (fun ws -> LDLTFactor(ws.Ldlt(a.Raw, false)))

    let ldltUnpivoted (a: Matrix) =
        Internal.withFactorWorkspace (fun ws -> LDLTFactor(ws.Ldlt(a.Raw, true)))

    let lq (a: Matrix) = Internal.withFactorWorkspace (fun ws -> LQFactor(ws.Lq(a.Raw)))

    /// Sparse Cholesky factorization of a 0-based CSC matrix.
    let sparseCholesky (a: SparseMatrix) =
        SparseCholeskyFactor(new Jabr.SparseCholeskyFactor(a.Raw, true))

    /// Sparse Cholesky factorization with configurable pivot checking.
    let sparseCholeskyCheck (a: SparseMatrix) (check: bool) =
        SparseCholeskyFactor(new Jabr.SparseCholeskyFactor(a.Raw, check))

    /// Sparse LDL^T factorization of a symmetric 0-based CSC matrix.
    let sparseLdlt (a: SparseMatrix) =
        SparseLDLTFactor(new Jabr.SparseLDLTFactor(a.Raw))

    /// Sparse LU factorization with partial pivoting.
    let sparseLu (a: SparseMatrix) =
        SparseLUFactor(new Jabr.SparseLUFactor(a.Raw))

    /// Sparse Householder QR factorization (requires rows >= cols).
    let sparseQr (a: SparseMatrix) =
        SparseQRFactor(new Jabr.SparseQRFactor(a.Raw))

    /// Symmetric eigendecomposition reading the upper triangle.
    let eigenSym (a: Matrix) =
        Internal.withWorkspace (fun ws -> SymEigenFactor(ws.EigenSym(a.Raw, false)))

    /// General eigendecomposition with complex eigenvalues and eigenvectors.
    let eigen (a: Matrix) = Internal.withWorkspace (fun ws -> EigenFactor(ws.Eigen(a.Raw)))

    /// Complex eigenvalues of a general square matrix.
    let eigvals (a: Matrix) = Internal.withWorkspace (fun ws -> ws.Eigvals(a.Raw))

    /// Real ascending eigenvalues of a symmetric matrix (upper triangle).
    let eigvalsSym (a: Matrix) =
        Internal.withWorkspace (fun ws -> ws.EigvalsSym(a.Raw, false))

    /// Thin singular value decomposition.
    let svd (a: Matrix) = Internal.withWorkspace (fun ws -> SVDFactor(ws.Svd(a.Raw, false)))

    /// Full singular value decomposition (square U and Vt).
    let svdFull (a: Matrix) = Internal.withWorkspace (fun ws -> SVDFactor(ws.Svd(a.Raw, true)))

    /// Singular values in descending order.
    let svdvals (a: Matrix) = Internal.withWorkspace (fun ws -> ws.Svdvals(a.Raw))

    let solveTriangular (a: Matrix) (b: Matrix) (lower: bool) =
        Internal.withWorkspace (fun ws ->
            let work = b.Clone()
            ws.SolveTriangular(a.Raw, work.Raw, lower, Op.N, false)
            work)

    let solveTriangularVec (a: Matrix) (b: double[]) (lower: bool) =
        Internal.withWorkspace (fun ws -> ws.SolveTriangular(a.Raw, b, lower, Op.N, false))

    let norm (a: Matrix) = Internal.withWorkspace (fun ws -> ws.Nrm2(a.ToFlat()))
    let trace (a: Matrix) = a.Trace()

/// NumPy-style API.
module NumPy =
    let zeros rows cols = Matrix.Zeros(rows, cols)
    let ones rows cols = Matrix.Ones(rows, cols)
    let eye n = Matrix.Eye(n)
    let array (rows: double[][]) = Matrix(rows)
    let array2D (values: double[,]) = Matrix(values)
    let matmul (a: Matrix) (b: Matrix) = a * b
    let matmulVec (a: Matrix) (x: double[]) = a * x
    let dotMat (a: Matrix) (b: Matrix) = a * b
    let dot (x: double[]) (y: double[]) = Internal.withWorkspace (fun ws -> ws.Dot(x, y))
    let vdot (x: double[]) (y: double[]) = Internal.withWorkspace (fun ws -> ws.Dotc(x, y))
    let outer (x: double[]) (y: double[]) = Matrix(Jabr.NumPy.Outer(x, y))
    let normVec (x: double[]) = Internal.withWorkspace (fun ws -> ws.Nrm2(x))
    let normMat (a: Matrix) = Internal.withWorkspace (fun ws -> ws.Nrm2(a.ToFlat()))

    let trace (a: Matrix) =
        if a.Rows <> a.Cols then
            raise (Jabr.JabrException("Trace: matrix must be square", 2, 0L, null))
        let mutable s = 0.0
        for i in 0 .. a.Rows - 1 do
            s <- s + a.[i, i]
        s

    let solve (a: Matrix) (b: Matrix) = Internal.withWorkspace (fun ws -> Matrix(ws.Solve(a.Raw, b.Raw)))
    let solveVec (a: Matrix) (b: double[]) = Internal.withWorkspace (fun ws -> ws.Solve(a.Raw, b))
    let inv (a: Matrix) = Internal.withWorkspace (fun ws -> Matrix(ws.Inv(a.Raw)))
    let det (a: Matrix) = Internal.withWorkspace (fun ws -> ws.Det(a.Raw))

    let slogdet (a: Matrix) =
        let result = Jabr.NumPy.Slogdet(a.Raw)
        (result.[0], result.[1])

    let cholesky (a: Matrix) = Matrix(Jabr.NumPy.Cholesky(a.Raw))
    let choleskyUpper (a: Matrix) = Matrix(Jabr.NumPy.Cholesky(a.Raw, false))

    let qr (a: Matrix) =
        let struct (q, r) = Jabr.NumPy.Qr(a.Raw)
        (Matrix(q), Matrix(r))

    let qrPivoted (a: Matrix) =
        let struct (q, r, p) = Jabr.NumPy.QrPivoted(a.Raw)
        (Matrix(q), Matrix(r), p)

    let lu (a: Matrix) =
        let struct (p, l, u) = Jabr.NumPy.Lu(a.Raw)
        (Matrix(p), Matrix(l), Matrix(u))

    let lq (a: Matrix) =
        let struct (l, q) = Jabr.NumPy.Lq(a.Raw)
        (Matrix(l), Matrix(q))

    let ldlt (a: Matrix) = LDLTFactor(Jabr.NumPy.Ldlt(a.Raw))

    /// Complex eigenpairs (numpy.linalg.eig).
    let eig (a: Matrix) =
        let struct (w, v) = Jabr.NumPy.Eig(a.Raw)
        (w, v)

    /// Complex eigenvalues (numpy.linalg.eigvals).
    let eigvals (a: Matrix) = Jabr.NumPy.Eigvals(a.Raw)

    /// Symmetric eigenpairs reading the lower triangle (numpy.linalg.eigh, UPLO="L").
    let eigh (a: Matrix) =
        let struct (w, v) = Jabr.NumPy.Eigh(a.Raw, true)
        (w, Matrix(v))

    /// Real ascending eigenvalues reading the lower triangle (numpy.linalg.eigvalsh).
    let eigvalsh (a: Matrix) = Jabr.NumPy.Eigvalsh(a.Raw, true)

    /// SVD factors (U, S, Vh) with square U and Vh (numpy.linalg.svd).
    let svd (a: Matrix) =
        let struct (u, s, vh) = Jabr.NumPy.Svd(a.Raw, true)
        (Matrix(u), s, Matrix(vh))

    /// Thin SVD factors (numpy.linalg.svd with full_matrices=False).
    let svdThin (a: Matrix) =
        let struct (u, s, vh) = Jabr.NumPy.Svd(a.Raw, false)
        (Matrix(u), s, Matrix(vh))

    /// Singular values in descending order (numpy.linalg.svdvals).
    let svdvals (a: Matrix) = Jabr.NumPy.Svdvals(a.Raw)

    /// 2-norm condition number (numpy.linalg.cond).
    let cond (a: Matrix) = Jabr.NumPy.Cond(a.Raw)

    /// Rank with the default tolerance S[0]*max(m, n)*eps (numpy.linalg.matrix_rank).
    let matrixRank (a: Matrix) = Jabr.NumPy.MatrixRank(a.Raw, -1.0)

    /// Moore-Penrose pseudo-inverse with the default rcond (numpy.linalg.pinv).
    let pinv (a: Matrix) = Matrix(Jabr.NumPy.Pinv(a.Raw, -1.0))

    let solveTriangular (a: Matrix) (b: Matrix) (lower: bool) =
        Internal.withWorkspace (fun ws ->
            let work = b.Clone()
            ws.SolveTriangular(a.Raw, work.Raw, lower, Op.N, false)
            work)

    let solveTriangularVec (a: Matrix) (b: double[]) (lower: bool) =
        Internal.withWorkspace (fun ws -> ws.SolveTriangular(a.Raw, b, lower, Op.N, false))
