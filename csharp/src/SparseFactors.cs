namespace Jabr;

internal readonly struct SparseFactorResult
{
    public readonly IntPtr Handle;
    public readonly int Rows;
    public readonly int Cols;
    public readonly int Info;

    public SparseFactorResult(IntPtr handle, int rows, int cols, int info)
    {
        Handle = handle;
        Rows = rows;
        Cols = cols;
        Info = info;
    }
}

/// <summary>Base class for sparse direct factorization handles. Disposing or
/// closing a factor frees its native handle immediately; further solves throw.</summary>
public abstract class SparseFactor : IDisposable
{
    private IntPtr _handle;
    private readonly string _op;
    private bool _disposed;
    // Serializes solves with Close so an explicit Dispose on another thread
    // cannot free the handle while a native solve is using it.
    private readonly object _sync = new();

    public int Info { get; }
    public bool Success => Info == 0;
    public int Rows { get; }
    public int Cols { get; }
    public bool IsDisposed => _disposed;

    internal SparseFactor(string op, SparseFactorResult result)
    {
        _op = op;
        _handle = result.Handle;
        Rows = result.Rows;
        Cols = result.Cols;
        Info = result.Info;
    }

    private IntPtr GetHandle()
    {
        if (_disposed || _handle == IntPtr.Zero)
            throw new JabrException($"{_op}.Solve: factor has been disposed", 4, 0);
        return _handle;
    }

    ~SparseFactor() => Close();

    /// <summary>Releases the native factor handle immediately. Idempotent.</summary>
    public void Close()
    {
        lock (_sync)
        {
            if (_disposed) return;
            _disposed = true;
            IntPtr handle = _handle;
            _handle = IntPtr.Zero;
            if (handle != IntPtr.Zero) Native.SparseFree(handle);
        }
        GC.SuppressFinalize(this);
    }

    public void Dispose() => Close();

    // SparseMatrix validated the CSC structure, so status 4 means libjabr
    // rejected the values or (Cholesky/LDLT) upper-triangle-only storage.
    internal static void CheckFactorStatus(string op, int status, nuint info)
    {
        if (status == 4)
            throw new JabrException(
                $"jabr.{op}: status 4 (the values contain NaN or Inf, or a Cholesky/LDLT input stores only its strict upper triangle)",
                4, 0);
        Native.CheckStatus(op, status, info);
    }

    public double[] Solve(double[] b)
    {
        if (b is null)
            throw new JabrException($"{_op}.Solve: right-hand side must not be null", 4, 0);
        GetHandle();
        if (b.Length != Rows)
            throw new JabrException($"{_op}.Solve: wrong RHS length", 2, 0);
        var output = new double[Cols];
        int status;
        lock (_sync)
        {
            IntPtr handle = GetHandle();
            if (Cols == 0) return output;
            unsafe
            {
                fixed (double* bp = b)
                fixed (double* xp = output)
                {
                    status = Native.SparseSolve(handle, bp, xp);
                }
            }
            // Keep the factor (and so its finalizer) alive across the native call.
            GC.KeepAlive(this);
        }
        Native.CheckStatus($"{_op}.Solve", status, 0);
        return output;
    }

    public Matrix Solve(Matrix b)
    {
        if (b is null)
            throw new JabrException($"{_op}.Solve: right-hand side must not be null", 4, 0);
        GetHandle();
        if (b.Rows != Rows)
            throw new JabrException($"{_op}.Solve: wrong RHS rows", 2, 0);
        var output = new Matrix(Cols, b.Cols);
        if (Cols == 0 || b.Cols == 0) return output;
        var bcol = new double[Rows];
        for (int j = 0; j < b.Cols; ++j)
        {
            for (int i = 0; i < Rows; ++i) bcol[i] = b[i, j];
            var xcol = Solve(bcol);
            for (int i = 0; i < Cols; ++i) output[i, j] = xcol[i];
        }
        return output;
    }

    public double[,] Solve(double[,] b)
    {
        if (b is null)
            throw new JabrException($"{_op}.Solve: right-hand side must not be null", 4, 0);
        GetHandle();
        int rhs = b.GetLength(1);
        if (b.GetLength(0) != Rows)
            throw new JabrException($"{_op}.Solve: wrong RHS rows", 2, 0);
        var output = new double[Cols, rhs];
        if (Cols == 0 || rhs == 0) return output;
        var bcol = new double[Rows];
        for (int j = 0; j < rhs; ++j)
        {
            for (int i = 0; i < Rows; ++i) bcol[i] = b[i, j];
            var xcol = Solve(bcol);
            for (int i = 0; i < Cols; ++i) output[i, j] = xcol[i];
        }
        return output;
    }
}

/// <summary>Sparse Cholesky factorization A = L*L^T. Only the lower triangle (diagonal
/// included) of A is read; strictly-upper entries are ignored.</summary>
public sealed class SparseCholeskyFactor : SparseFactor
{
    public SparseCholeskyFactor(SparseMatrix a, bool check = true)
        : base("SparseCholesky", Create(a, check)) {}

    private static SparseFactorResult Create(SparseMatrix a, bool check)
    {
        if (a is null)
            throw new JabrException("SparseCholesky: input matrix must not be null", 4, 0);
        if (a.Rows != a.Cols)
            throw new JabrException("SparseCholesky: input must be square", 2, 0);
        nuint info = 0;
        IntPtr handle = IntPtr.Zero;
        int status;
        unsafe
        {
            fixed (nuint* cp = a.ColPtrNative)
            fixed (nuint* rv = a.RowValNative)
            fixed (double* nz = a.NzValNative)
            {
                var desc = new Native.JabrSparseCsc
                {
                    Data = (IntPtr)nz,
                    ColPtr = (IntPtr)cp,
                    RowVal = (IntPtr)rv,
                    Rows = (nuint)a.Rows,
                    Cols = (nuint)a.Cols,
                    Nnz = (nuint)a.Nnz,
                };
                status = Native.SparseCholesky(&desc, check ? 1 : 0, out handle, out info);
            }
        }
        SparseFactor.CheckFactorStatus("SparseCholesky", status, info);
        if (handle == IntPtr.Zero)
            throw new JabrException("SparseCholesky: libjabr returned a null factor handle", 1, 0);
        return new SparseFactorResult(handle, a.Rows, a.Cols, (int)info);
    }
}

/// <summary>Sparse LDL^T factorization of a symmetric matrix. Only the lower triangle
/// (diagonal included) of A is read; strictly-upper entries are ignored.</summary>
public sealed class SparseLDLTFactor : SparseFactor
{
    public SparseLDLTFactor(SparseMatrix a)
        : base("SparseLDLT", Create(a)) {}

    private static SparseFactorResult Create(SparseMatrix a)
    {
        if (a is null)
            throw new JabrException("SparseLDLT: input matrix must not be null", 4, 0);
        if (a.Rows != a.Cols)
            throw new JabrException("SparseLDLT: input must be square", 2, 0);
        nuint info = 0;
        IntPtr handle = IntPtr.Zero;
        int status;
        unsafe
        {
            fixed (nuint* cp = a.ColPtrNative)
            fixed (nuint* rv = a.RowValNative)
            fixed (double* nz = a.NzValNative)
            {
                var desc = new Native.JabrSparseCsc
                {
                    Data = (IntPtr)nz,
                    ColPtr = (IntPtr)cp,
                    RowVal = (IntPtr)rv,
                    Rows = (nuint)a.Rows,
                    Cols = (nuint)a.Cols,
                    Nnz = (nuint)a.Nnz,
                };
                status = Native.SparseLdlt(&desc, out handle, out info);
            }
        }
        SparseFactor.CheckFactorStatus("SparseLDLT", status, info);
        if (handle == IntPtr.Zero)
            throw new JabrException("SparseLDLT: libjabr returned a null factor handle", 1, 0);
        return new SparseFactorResult(handle, a.Rows, a.Cols, (int)info);
    }
}

/// <summary>Sparse LU factorization with partial pivoting.</summary>
public sealed class SparseLUFactor : SparseFactor
{
    public SparseLUFactor(SparseMatrix a)
        : base("SparseLU", Create(a)) {}

    private static SparseFactorResult Create(SparseMatrix a)
    {
        if (a is null)
            throw new JabrException("SparseLU: input matrix must not be null", 4, 0);
        if (a.Rows != a.Cols)
            throw new JabrException("SparseLU: input must be square", 2, 0);
        nuint info = 0;
        IntPtr handle = IntPtr.Zero;
        int status;
        unsafe
        {
            fixed (nuint* cp = a.ColPtrNative)
            fixed (nuint* rv = a.RowValNative)
            fixed (double* nz = a.NzValNative)
            {
                var desc = new Native.JabrSparseCsc
                {
                    Data = (IntPtr)nz,
                    ColPtr = (IntPtr)cp,
                    RowVal = (IntPtr)rv,
                    Rows = (nuint)a.Rows,
                    Cols = (nuint)a.Cols,
                    Nnz = (nuint)a.Nnz,
                };
                status = Native.SparseLu(&desc, out handle, out info);
            }
        }
        SparseFactor.CheckFactorStatus("SparseLU", status, info);
        if (handle == IntPtr.Zero)
            throw new JabrException("SparseLU: libjabr returned a null factor handle", 1, 0);
        return new SparseFactorResult(handle, a.Rows, a.Cols, (int)info);
    }
}

/// <summary>Sparse Householder QR factorization (requires rows >= cols).</summary>
public sealed class SparseQRFactor : SparseFactor
{
    public SparseQRFactor(SparseMatrix a)
        : base("SparseQR", Create(a)) {}

    private static SparseFactorResult Create(SparseMatrix a)
    {
        if (a is null)
            throw new JabrException("SparseQR: input matrix must not be null", 4, 0);
        if (a.Rows < a.Cols)
            throw new JabrException("SparseQR: input must have rows >= cols", 2, 0);
        nuint info = 0;
        IntPtr handle = IntPtr.Zero;
        int status;
        unsafe
        {
            fixed (nuint* cp = a.ColPtrNative)
            fixed (nuint* rv = a.RowValNative)
            fixed (double* nz = a.NzValNative)
            {
                var desc = new Native.JabrSparseCsc
                {
                    Data = (IntPtr)nz,
                    ColPtr = (IntPtr)cp,
                    RowVal = (IntPtr)rv,
                    Rows = (nuint)a.Rows,
                    Cols = (nuint)a.Cols,
                    Nnz = (nuint)a.Nnz,
                };
                status = Native.SparseQr(&desc, out handle, out info);
            }
        }
        SparseFactor.CheckFactorStatus("SparseQR", status, info);
        if (handle == IntPtr.Zero)
            throw new JabrException("SparseQR: libjabr returned a null factor handle", 1, 0);
        return new SparseFactorResult(handle, a.Rows, a.Cols, (int)info);
    }
}
