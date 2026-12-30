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
    let cholesky (a: Matrix) = Internal.withWorkspace (fun ws -> CholeskyFactor(ws.Cholesky(a.Raw)))
    let lu (a: Matrix) = Internal.withWorkspace (fun ws -> LUFactor(ws.Lu(a.Raw)))

    let qr (a: Matrix) =
        Internal.withWorkspace (fun ws -> QRFactor(ws.Qr(a.Raw, false)))

    let qrPivoted (a: Matrix) =
        Internal.withWorkspace (fun ws -> QRFactor(ws.Qr(a.Raw, true)))

    let ldlt (a: Matrix) =
        Internal.withWorkspace (fun ws -> LDLTFactor(ws.Ldlt(a.Raw, false)))

    let ldltUnpivoted (a: Matrix) =
        Internal.withWorkspace (fun ws -> LDLTFactor(ws.Ldlt(a.Raw, true)))

    let lq (a: Matrix) = Internal.withWorkspace (fun ws -> LQFactor(ws.Lq(a.Raw)))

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

    let solveTriangular (a: Matrix) (b: Matrix) (lower: bool) =
        Internal.withWorkspace (fun ws ->
            let work = b.Clone()
            ws.SolveTriangular(a.Raw, work.Raw, lower, Op.N, false)
            work)

    let solveTriangularVec (a: Matrix) (b: double[]) (lower: bool) =
        Internal.withWorkspace (fun ws -> ws.SolveTriangular(a.Raw, b, lower, Op.N, false))
