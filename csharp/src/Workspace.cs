using System.Numerics;
using System.Runtime.CompilerServices;

namespace Jabr;

public enum Op { N = 0, T = 1, J = 2, C = 3 }

/// <summary>
/// A libjabr workspace for double-precision matrices. Calls (and
/// <see cref="Close"/>) are serialized on the instance, so a workspace may be
/// shared between threads, although it runs one kernel at a time.
/// </summary>
public sealed unsafe class Workspace : IDisposable
{
    private static readonly ThreadLocal<Workspace> Default = new(() => new Workspace());
    internal IntPtr Ptr;
    private bool _closed;
    public int MaxThreadsConfigured { get; }

    public Workspace() : this(Math.Max(1, Environment.ProcessorCount)) {}
    public Workspace(int maxThreads)
    {
        if (maxThreads < 0) throw new ArgumentOutOfRangeException(nameof(maxThreads), "maxThreads must be non-negative");
        if (maxThreads == 0) maxThreads = 1;
        int status = Native.WsCreate((nuint)maxThreads, out IntPtr ptr);
        Native.CheckStatus("NewWorkspace", status, 0);
        if (ptr == IntPtr.Zero) throw new JabrException("libjabr returned a null workspace");
        Ptr = ptr;
        MaxThreadsConfigured = maxThreads;
    }

    internal static Workspace DefaultWorkspace => Default.Value!;

    public int MaxThreads
    {
        [MethodImpl(MethodImplOptions.Synchronized)]
        get
        {
            EnsureOpen();
            return (int)Native.WsMax(Ptr);
        }
    }

    internal void EnsureOpen()
    {
        if (_closed || Ptr == IntPtr.Zero) throw new JabrException("jabr: workspace is closed");
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public void Close()
    {
        if (_closed) return;
        _closed = true;
        // A constructor that threw (e.g. libjabr failed to load) leaves Ptr
        // null; never touch Native from the finalizer in that case.
        if (Ptr == IntPtr.Zero) return;
        Native.WsDestroy(Ptr);
        Ptr = IntPtr.Zero;
    }

    public void Dispose()
    {
        Close();
        GC.SuppressFinalize(this);
    }

    // Workspaces held only by factors (or by threads that have exited) are
    // released when they are collected.
    ~Workspace() => Close();

    // libjabr requires outputs not to overlap inputs; aliasing would silently
    // corrupt the result.
    private static void RequireDistinct(string op, object output, params object?[] inputs)
    {
        foreach (var input in inputs)
            if (ReferenceEquals(input, output))
                throw new ArgumentException($"{op}: output must not alias an input");
    }

    internal static Matrix FromColMajor(double[] buf, int rows, int cols, int ld)
    {
        var m = new Matrix(rows, cols);
        for (int j = 0; j < cols; ++j)
            for (int i = 0; i < rows; ++i) m[i, j] = buf[j * ld + i];
        return m;
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public void Gemm(Matrix c, Matrix a, Matrix b, double alpha = 1.0, double beta = 0.0,
        Op opA = Op.N, Op opB = Op.N, int threads = 1)
    {
        EnsureOpen();
        RequireDistinct("Gemm", c, a, b);
        fixed (double* cp = c.Data)
        fixed (double* ap = a.Data)
        fixed (double* bp = b.Data)
        {
            var cd = Native.MakeMatrix(cp, c.Rows, c.Cols, c.Cols, 0);
            var ad = Native.MakeMatrix(ap, a.Rows, a.Cols, a.Cols, 0);
            var bd = Native.MakeMatrix(bp, b.Rows, b.Cols, b.Cols, 0);
            double al = alpha, be = beta;
            int status = Native.Gemm(Ptr, &cd, &ad, (int)opA, &bd, (int)opB, &al, &be,
                (nuint)threads);
            Native.CheckStatus("Gemm", status, 0);
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public void Gemmt(Matrix c, Matrix a, Matrix b, double alpha, double beta, bool upper = true,
        Op opA = Op.N, Op opB = Op.N, int threads = 1)
    {
        EnsureOpen();
        RequireDistinct("Gemmt", c, a, b);
        fixed (double* cp = c.Data)
        fixed (double* ap = a.Data)
        fixed (double* bp = b.Data)
        {
            var cd = Native.MakeMatrix(cp, c.Rows, c.Cols, c.Cols, 0);
            var ad = Native.MakeMatrix(ap, a.Rows, a.Cols, a.Cols, 0);
            var bd = Native.MakeMatrix(bp, b.Rows, b.Cols, b.Cols, 0);
            double al = alpha, be = beta;
            int status = Native.Gemmt(Ptr, &cd, upper ? 1 : 0, &ad, (int)opA, &bd, (int)opB,
                &al, &be, (nuint)threads);
            Native.CheckStatus("Gemmt", status, 0);
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public void Rankk(Matrix c, Matrix a, Matrix? b, double alpha, double beta,
        bool upper = true, bool hermitian = false, Op opA = Op.N, Op opB = Op.N, int threads = 1)
    {
        EnsureOpen();
        RequireDistinct("Rankk", c, a, b);
        fixed (double* cp = c.Data)
        fixed (double* ap = a.Data)
        {
            double[]? bData = b?.Data;
            fixed (double* bp = bData)
            {
                var cd = Native.MakeMatrix(cp, c.Rows, c.Cols, c.Cols, 0);
                var ad = Native.MakeMatrix(ap, a.Rows, a.Cols, a.Cols, 0);
                var bd = b == null ? default : Native.MakeMatrix(bp, b.Rows, b.Cols, b.Cols, 0);
                Native.JabrMatrix* bptr = b == null ? null : &bd;
                double al = alpha, be = beta;
                int status = Native.Rankk(Ptr, &cd, upper ? 1 : 0, hermitian ? 1 : 0,
                    &ad, (int)opA, bptr, (int)opB, &al, &be, (nuint)threads);
                Native.CheckStatus("RankK", status, 0);
            }
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public void Symm(Matrix c, Matrix a, Matrix b, double alpha, double beta, bool upper = true,
        bool hermitian = false, bool conjA = false, Op opB = Op.N, bool sideLeft = true,
        int threads = 1)
    {
        EnsureOpen();
        RequireDistinct("Symm", c, a, b);
        fixed (double* cp = c.Data)
        fixed (double* ap = a.Data)
        fixed (double* bp = b.Data)
        {
            var cd = Native.MakeMatrix(cp, c.Rows, c.Cols, c.Cols, 0);
            var ad = Native.MakeMatrix(ap, a.Rows, a.Cols, a.Cols, 0);
            var bd = Native.MakeMatrix(bp, b.Rows, b.Cols, b.Cols, 0);
            double al = alpha, be = beta;
            int status = Native.Symm(Ptr, &cd, &ad, upper ? 1 : 0, hermitian ? 1 : 0,
                conjA ? 1 : 0, &bd, (int)opB, &al, &be, sideLeft ? 1 : 0, (nuint)threads);
            Native.CheckStatus("Symm", status, 0);
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public void Trmm(Matrix a, Matrix x, double alpha = 1.0, bool upper = true, Op opA = Op.N,
        bool unit = false, bool sideLeft = true, int threads = 1)
    {
        EnsureOpen();
        RequireDistinct("Trmm", x, a);
        fixed (double* ap = a.Data)
        fixed (double* xp = x.Data)
        {
            var ad = Native.MakeMatrix(ap, a.Rows, a.Cols, a.Cols, 0);
            var xd = Native.MakeMatrix(xp, x.Rows, x.Cols, x.Cols, 0);
            double al = alpha;
            int status = Native.Trmm(Ptr, &ad, upper ? 1 : 0, (int)opA, unit ? 1 : 0, &xd,
                &al, sideLeft ? 1 : 0, (nuint)threads);
            Native.CheckStatus("Trmm", status, 0);
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public void Trsm(Matrix a, Matrix x, double alpha = 1.0, bool upper = true, Op opA = Op.N,
        bool unit = false, bool sideLeft = true, int threads = 1)
    {
        EnsureOpen();
        RequireDistinct("Trsm", x, a);
        fixed (double* ap = a.Data)
        fixed (double* xp = x.Data)
        {
            var ad = Native.MakeMatrix(ap, a.Rows, a.Cols, a.Cols, 0);
            var xd = Native.MakeMatrix(xp, x.Rows, x.Cols, x.Cols, 0);
            double al = alpha;
            int status = Native.Trsm(Ptr, &ad, upper ? 1 : 0, (int)opA, unit ? 1 : 0, &xd,
                &al, sideLeft ? 1 : 0, (nuint)threads);
            Native.CheckStatus("Trsm", status, 0);
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public double Dot(double[] x, double[] y)
    {
        EnsureOpen();
        fixed (double* xp = x)
        fixed (double* yp = y)
        {
            var xd = Native.MakeVector(xp, x.Length);
            var yd = Native.MakeVector(yp, y.Length);
            double output = 0;
            int status = Native.Dotu(&xd, &yd, &output);
            Native.CheckStatus("Dot", status, 0);
            return output;
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public double Dotc(double[] x, double[] y)
    {
        EnsureOpen();
        fixed (double* xp = x)
        fixed (double* yp = y)
        {
            var xd = Native.MakeVector(xp, x.Length);
            var yd = Native.MakeVector(yp, y.Length);
            double output = 0;
            int status = Native.Dotc(&xd, &yd, &output);
            Native.CheckStatus("Dotc", status, 0);
            return output;
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public double Nrm2(double[] x)
    {
        EnsureOpen();
        fixed (double* xp = x)
        {
            var xd = Native.MakeVector(xp, x.Length);
            double output = 0;
            int status = Native.Nrm2(&xd, &output);
            Native.CheckStatus("Nrm2", status, 0);
            return output;
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public double Asum(double[] x)
    {
        EnsureOpen();
        fixed (double* xp = x)
        {
            var xd = Native.MakeVector(xp, x.Length);
            double output = 0;
            int status = Native.Asum(&xd, &output);
            Native.CheckStatus("Asum", status, 0);
            return output;
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public int Iamax(double[] x)
    {
        EnsureOpen();
        fixed (double* xp = x)
        {
            var xd = Native.MakeVector(xp, x.Length);
            nuint output = 0;
            int status = Native.Iamax(&xd, &output);
            Native.CheckStatus("Iamax", status, 0);
            return (int)output;
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public void Axpy(double alpha, double[] x, double[] y)
    {
        EnsureOpen();
        RequireDistinct("Axpy", y, x);
        fixed (double* xp = x)
        fixed (double* yp = y)
        {
            var xd = Native.MakeVector(xp, x.Length);
            var yd = Native.MakeVector(yp, y.Length);
            double al = alpha;
            int status = Native.Axpy(&al, &xd, &yd);
            Native.CheckStatus("Axpy", status, 0);
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public void Axpby(double alpha, double[] x, double beta, double[] y)
    {
        EnsureOpen();
        RequireDistinct("Axpby", y, x);
        fixed (double* xp = x)
        fixed (double* yp = y)
        {
            var xd = Native.MakeVector(xp, x.Length);
            var yd = Native.MakeVector(yp, y.Length);
            double al = alpha, be = beta;
            int status = Native.Axpby(&al, &xd, &be, &yd);
            Native.CheckStatus("Axpby", status, 0);
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public void Scal(double alpha, double[] x)
    {
        EnsureOpen();
        fixed (double* xp = x)
        {
            var xd = Native.MakeVector(xp, x.Length);
            double al = alpha;
            int status = Native.Scal(&al, &xd);
            Native.CheckStatus("Scal", status, 0);
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public void Copy(double[] x, double[] y)
    {
        EnsureOpen();
        RequireDistinct("Copy", y, x);
        fixed (double* xp = x)
        fixed (double* yp = y)
        {
            var xd = Native.MakeVector(xp, x.Length);
            var yd = Native.MakeVector(yp, y.Length);
            int status = Native.Copy(&xd, &yd);
            Native.CheckStatus("Copy", status, 0);
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public void Swap(double[] x, double[] y)
    {
        EnsureOpen();
        RequireDistinct("Swap", x, y);
        fixed (double* xp = x)
        fixed (double* yp = y)
        {
            var xd = Native.MakeVector(xp, x.Length);
            var yd = Native.MakeVector(yp, y.Length);
            int status = Native.Swap(&xd, &yd);
            Native.CheckStatus("Swap", status, 0);
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public void Rot(double[] x, double[] y, double c, double s)
    {
        EnsureOpen();
        RequireDistinct("Rot", x, y);
        fixed (double* xp = x)
        fixed (double* yp = y)
        {
            var xd = Native.MakeVector(xp, x.Length);
            var yd = Native.MakeVector(yp, y.Length);
            double cc = c, ss = s;
            int status = Native.Rot(&xd, &yd, &cc, &ss);
            Native.CheckStatus("Rot", status, 0);
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public (double r, double c, double s) Rotg(double a, double b)
    {
        EnsureOpen();
        double aa = a, bb = b, c = 0, s = 0;
        int status = Native.Rotg(&aa, &bb, &c, &s);
        Native.CheckStatus("Rotg", status, 0);
        return (aa, c, s);
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public void Gemv(Matrix a, double[] x, double[] y, double alpha = 1.0, double beta = 0.0,
        Op opA = Op.N)
    {
        EnsureOpen();
        RequireDistinct("Gemv", y, x);
        fixed (double* ap = a.Data)
        fixed (double* xp = x)
        fixed (double* yp = y)
        {
            var ad = Native.MakeMatrix(ap, a.Rows, a.Cols, a.Cols, 0);
            var xd = Native.MakeVector(xp, x.Length);
            var yd = Native.MakeVector(yp, y.Length);
            double al = alpha, be = beta;
            int status = Native.Gemv(&ad, (int)opA, &xd, &yd, &al, &be);
            Native.CheckStatus("Gemv", status, 0);
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public void Symv(Matrix a, double[] x, double[] y, double alpha = 1.0, double beta = 0.0,
        bool upper = true)
    {
        EnsureOpen();
        RequireDistinct("Symv", y, x);
        fixed (double* ap = a.Data)
        fixed (double* xp = x)
        fixed (double* yp = y)
        {
            var ad = Native.MakeMatrix(ap, a.Rows, a.Cols, a.Cols, 0);
            var xd = Native.MakeVector(xp, x.Length);
            var yd = Native.MakeVector(yp, y.Length);
            double al = alpha, be = beta;
            int status = Native.Symv(&ad, upper ? 1 : 0, 0, 0, &xd, &yd, &al, &be);
            Native.CheckStatus("Symv", status, 0);
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public void Trmv(Matrix a, double[] x, bool upper = true, Op opA = Op.N, bool unit = false)
    {
        EnsureOpen();
        fixed (double* ap = a.Data)
        fixed (double* xp = x)
        {
            var ad = Native.MakeMatrix(ap, a.Rows, a.Cols, a.Cols, 0);
            var xd = Native.MakeVector(xp, x.Length);
            int status = Native.Trmv(&ad, upper ? 1 : 0, (int)opA, unit ? 1 : 0, &xd);
            Native.CheckStatus("Trmv", status, 0);
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public void Trsv(Matrix a, double[] x, bool upper = true, Op opA = Op.N, bool unit = false)
    {
        EnsureOpen();
        fixed (double* ap = a.Data)
        fixed (double* xp = x)
        {
            var ad = Native.MakeMatrix(ap, a.Rows, a.Cols, a.Cols, 0);
            var xd = Native.MakeVector(xp, x.Length);
            int status = Native.Trsv(&ad, upper ? 1 : 0, (int)opA, unit ? 1 : 0, &xd);
            Native.CheckStatus("Trsv", status, 0);
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public void Ger(Matrix a, double[] x, double[] y, double alpha = 1.0, bool conjY = false)
    {
        EnsureOpen();
        fixed (double* ap = a.Data)
        fixed (double* xp = x)
        fixed (double* yp = y)
        {
            var ad = Native.MakeMatrix(ap, a.Rows, a.Cols, a.Cols, 0);
            var xd = Native.MakeVector(xp, x.Length);
            var yd = Native.MakeVector(yp, y.Length);
            double al = alpha;
            int status = Native.Ger(&ad, &xd, &yd, &al, conjY ? 1 : 0);
            Native.CheckStatus("Ger", status, 0);
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public void Syr(Matrix a, double[] x, double alpha = 1.0, bool upper = true)
    {
        EnsureOpen();
        fixed (double* ap = a.Data)
        fixed (double* xp = x)
        {
            var ad = Native.MakeMatrix(ap, a.Rows, a.Cols, a.Cols, 0);
            var xd = Native.MakeVector(xp, x.Length);
            double al = alpha;
            int status = Native.Syr(&ad, upper ? 1 : 0, 0, &xd, &al);
            Native.CheckStatus("Syr", status, 0);
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public void Syr2(Matrix a, double[] x, double[] y, double alpha = 1.0, bool upper = true)
    {
        EnsureOpen();
        fixed (double* ap = a.Data)
        fixed (double* xp = x)
        fixed (double* yp = y)
        {
            var ad = Native.MakeMatrix(ap, a.Rows, a.Cols, a.Cols, 0);
            var xd = Native.MakeVector(xp, x.Length);
            var yd = Native.MakeVector(yp, y.Length);
            double al = alpha;
            int status = Native.Syr2(&ad, upper ? 1 : 0, 0, &xd, &yd, &al);
            Native.CheckStatus("Syr2", status, 0);
        }
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public Matrix Mul(Matrix a, Matrix b)
    {
        if (a.Cols != b.Rows)
            throw new JabrException(
                $"Mul: inner dimensions do not match ({a.Rows}x{a.Cols} * {b.Rows}x{b.Cols})", 2, 0);
        var c = new Matrix(a.Rows, b.Cols);
        Gemm(c, a, b);
        return c;
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public CholeskyFactor Cholesky(Matrix a)
    {
        EnsureOpen();
        if (a.Rows != a.Cols) throw new JabrException("Cholesky: input must be square", 2, 0);
        int n = a.Rows;
        var raw = new double[n * n];
        nuint info = 0;
        int status;
        fixed (double* ap = a.Data)
        fixed (double* rp = raw)
        {
            var ad = Native.MakeMatrix(ap, n, n, n, 0);
            var ld = Native.MakeMatrix(rp, n, n, n, 1);
            status = Native.Cholesky(Ptr, &ad, &ld, 1, 1, 1, 1, &info);
        }
        Native.CheckStatus("Cholesky", status, info);
        return new CholeskyFactor(this, FromColMajor(raw, n, n, n), n, (int)info);
    }

    /// <summary>LU factorization; a singular matrix is an error.</summary>
    // A separate overload (not a default argument) keeps the original
    // Lu(Matrix) method in the compiled assembly for existing callers.
    public LUFactor Lu(Matrix a) => Lu(a, true);

    /// <summary>LU factorization; with <paramref name="check"/> false a singular matrix is not an error.</summary>
    [MethodImpl(MethodImplOptions.Synchronized)]
    public LUFactor Lu(Matrix a, bool check)
    {
        EnsureOpen();
        int m = a.Rows, n = a.Cols, k = Math.Min(m, n);
        var raw = new double[m * n];
        var piv = new nuint[k];
        nuint info = 0;
        int status;
        fixed (double* ap = a.Data)
        fixed (double* rp = raw)
        fixed (nuint* pp = piv)
        {
            var ad = Native.MakeMatrix(ap, m, n, n, 0);
            var od = Native.MakeMatrix(rp, m, n, m, 1);
            nuint* pivPtr = k == 0 ? null : pp;
            status = Native.Lu(Ptr, &ad, &od, pivPtr, check ? 1 : 0, 1, &info);
        }
        Native.CheckStatus("LU", status, info);
        var pivots = new int[k];
        for (int i = 0; i < k; ++i)
        {
            pivots[i] = (int)piv[i];
            if (pivots[i] < 0 || pivots[i] >= m)
                throw new JabrException("LU returned an invalid pivot");
        }
        var p = new int[m];
        for (int i = 0; i < m; ++i) p[i] = i;
        for (int i = 0; i < k; ++i)
        {
            int q = pivots[i];
            (p[i], p[q]) = (p[q], p[i]);
        }
        return new LUFactor(this, FromColMajor(raw, m, n, m), pivots, p, m, n, (int)info);
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public QRFactor Qr(Matrix a, bool pivot = false)
    {
        EnsureOpen();
        int m = a.Rows, n = a.Cols, k = Math.Min(m, n);
        var raw = new double[m * n];
        var tau = new double[k];
        var piv = new nuint[n];
        nuint info = 0;
        int status;
        fixed (double* ap = a.Data)
        fixed (double* rp = raw)
        fixed (double* tp = tau)
        fixed (nuint* pp = piv)
        {
            var ad = Native.MakeMatrix(ap, m, n, n, 0);
            var od = Native.MakeMatrix(rp, m, n, m, 1);
            double* tauPtr = k == 0 ? null : tp;
            nuint* pivPtr = n == 0 ? null : pp;
            status = Native.Qr(Ptr, &ad, &od, tauPtr, pivPtr, pivot ? 1 : 0, 1, &info);
        }
        Native.CheckStatus("QR", status, info);
        var p = new int[n];
        for (int i = 0; i < n; ++i) p[i] = (int)piv[i];
        return new QRFactor(this, FromColMajor(raw, m, n, m), tau, p, m, n, pivot, (int)info);
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public LDLTFactor Ldlt(Matrix a, bool unpivoted = false)
    {
        EnsureOpen();
        if (a.Rows != a.Cols) throw new JabrException("LDLT: input must be square", 2, 0);
        int n = a.Rows;
        var lraw = new double[n * n];
        var draw = new double[n * n];
        var perm = new nuint[n];
        var block2 = new byte[n];
        nuint info = 0;
        int status;
        fixed (double* ap = a.Data)
        fixed (double* lp = lraw)
        fixed (double* dp = draw)
        fixed (nuint* pp = perm)
        fixed (byte* bp = block2)
        {
            var ad = Native.MakeMatrix(ap, n, n, n, 0);
            var ld = Native.MakeMatrix(lp, n, n, n, 1);
            var dd = Native.MakeMatrix(dp, n, n, n, 1);
            nuint* permPtr = n == 0 ? null : pp;
            byte* blockPtr = n == 0 ? null : bp;
            var fn = unpivoted ? Native.LdltUnpivoted : Native.Ldlt;
            status = fn(Ptr, &ad, &ld, &dd, permPtr, blockPtr, 1, 0, 1, 1, &info);
        }
        Native.CheckStatus("LDLT", status, info);
        var p = new int[n];
        var b2 = new bool[n];
        for (int i = 0; i < n; ++i)
        {
            p[i] = (int)perm[i];
            b2[i] = block2[i] != 0;
        }
        return new LDLTFactor(this, FromColMajor(lraw, n, n, n), FromColMajor(draw, n, n, n),
            p, b2, n, (int)info);
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public LQFactor Lq(Matrix a)
    {
        var qr = Qr(a.Transpose(), false);
        return new LQFactor(this, a.Rows, a.Cols, qr);
    }

    // ------------------------------------------------------------------
    // Sparse direct factorizations
    // ------------------------------------------------------------------

    /// <summary>Sparse Cholesky factorization of a 0-based CSC matrix.</summary>
    [MethodImpl(MethodImplOptions.Synchronized)]
    public SparseCholeskyFactor SparseCholesky(SparseMatrix a, bool check = true)
    {
        EnsureOpen();
        return new SparseCholeskyFactor(a, check);
    }

    /// <summary>Sparse LDL^T factorization of a symmetric 0-based CSC matrix.</summary>
    [MethodImpl(MethodImplOptions.Synchronized)]
    public SparseLDLTFactor SparseLdlt(SparseMatrix a)
    {
        EnsureOpen();
        return new SparseLDLTFactor(a);
    }

    /// <summary>Sparse LU factorization with partial pivoting.</summary>
    [MethodImpl(MethodImplOptions.Synchronized)]
    public SparseLUFactor SparseLu(SparseMatrix a)
    {
        EnsureOpen();
        return new SparseLUFactor(a);
    }

    /// <summary>Sparse Householder QR factorization (requires rows >= cols).</summary>
    [MethodImpl(MethodImplOptions.Synchronized)]
    public SparseQRFactor SparseQr(SparseMatrix a)
    {
        EnsureOpen();
        return new SparseQRFactor(a);
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public Matrix Solve(Matrix a, Matrix b)
    {
        if (a.Rows != a.Cols) throw new JabrException("Solve: matrix must be square", 2, 0);
        return Lu(a).Solve(b);
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public double[] Solve(Matrix a, double[] b)
    {
        if (a.Rows != a.Cols) throw new JabrException("Solve: matrix must be square", 2, 0);
        return Lu(a).Solve(b);
    }

    // ------------------------------------------------------------------
    // Spectral decompositions
    // ------------------------------------------------------------------

    /// <summary>Symmetric eigendecomposition A = V*diag(w)*V^T with real ascending
    /// eigenvalues; reads the upper triangle unless <paramref name="lower"/>.</summary>
    public SymEigenFactor EigenSym(Matrix a, bool lower = false) => EigenSymImpl(a, lower, true);

    /// <summary>Real ascending eigenvalues of a symmetric matrix.</summary>
    public double[] EigvalsSym(Matrix a, bool lower = false) => EigenSymImpl(a, lower, false).Values();

    [MethodImpl(MethodImplOptions.Synchronized)]
    private SymEigenFactor EigenSymImpl(Matrix a, bool lower, bool vectors)
    {
        EnsureOpen();
        if (a.Rows != a.Cols) throw new JabrException("Eigen: input must be square", 2, 0);
        int n = a.Rows;
        var w = new double[n];
        var vraw = new double[vectors ? n * n : 0];
        nuint info = 0;
        int status;
        fixed (double* ap = a.Data)
        fixed (double* wp = w)
        fixed (double* vp = vraw)
        {
            var ad = Native.MakeMatrix(ap, n, n, n, 0);
            var vd = Native.MakeMatrix(vp, n, n, Math.Max(1, n), 1);
            status = Native.EigenSym(Ptr, &ad, n == 0 ? null : wp, vectors ? &vd : null,
                lower ? 0 : 1, 1, 1, &info);
        }
        Native.CheckStatus("Eigen", status, info);
        return new SymEigenFactor(this, w, vectors ? FromColMajor(vraw, n, n, n) : null);
    }

    /// <summary>General eigendecomposition A = V*diag(w)*inv(V) with complex eigenvalues
    /// and eigenvectors.</summary>
    public EigenFactor Eigen(Matrix a) => EigenImpl(a, true);

    /// <summary>Complex eigenvalues of a general square matrix.</summary>
    public Complex[] Eigvals(Matrix a) => EigenImpl(a, false).Values();

    [MethodImpl(MethodImplOptions.Synchronized)]
    private EigenFactor EigenImpl(Matrix a, bool vectors)
    {
        EnsureOpen();
        if (a.Rows != a.Cols) throw new JabrException("Eigen: input must be square", 2, 0);
        int n = a.Rows;
        var w = new double[2 * n];
        var vraw = new double[vectors ? 2 * n * n : 0];
        nuint info = 0;
        int status;
        fixed (double* ap = a.Data)
        fixed (double* wp = w)
        fixed (double* vp = vraw)
        {
            var ad = Native.MakeMatrix(ap, n, n, n, 0);
            var vd = Native.MakeMatrix(vp, n, n, Math.Max(1, n), 1);
            status = Native.EigenGeneral(Ptr, &ad, n == 0 ? null : wp, vectors ? &vd : null, 1,
                &info);
        }
        Native.CheckStatus("Eigen", status, info);
        var values = new Complex[n];
        for (int i = 0; i < n; ++i) values[i] = new Complex(w[2 * i], w[2 * i + 1]);
        Complex[,]? vecs = null;
        if (vectors)
        {
            vecs = new Complex[n, n];
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < n; ++i)
                    vecs[i, j] = new Complex(vraw[2 * (j * n + i)], vraw[2 * (j * n + i) + 1]);
        }
        return new EigenFactor(values, vecs);
    }

    /// <summary>Singular value decomposition A = U*diag(S)*Vt; thin unless
    /// <paramref name="full"/>.</summary>
    public SVDFactor Svd(Matrix a, bool full = false) => SvdImpl(a, full, true);

    /// <summary>Singular values in descending order.</summary>
    public double[] Svdvals(Matrix a) => SvdImpl(a, false, false).S();

    [MethodImpl(MethodImplOptions.Synchronized)]
    private SVDFactor SvdImpl(Matrix a, bool full, bool vectors)
    {
        EnsureOpen();
        int m = a.Rows, n = a.Cols, k = Math.Min(m, n);
        int ucols = full ? m : k, vrows = full ? n : k;
        var s = new double[k];
        var uraw = new double[vectors ? m * ucols : 0];
        var vraw = new double[vectors ? vrows * n : 0];
        nuint info = 0;
        int status;
        fixed (double* ap = a.Data)
        fixed (double* sp = s)
        fixed (double* up = uraw)
        fixed (double* vp = vraw)
        {
            var ad = Native.MakeMatrix(ap, m, n, n, 0);
            var ud = Native.MakeMatrix(up, m, ucols, Math.Max(1, m), 1);
            var vd = Native.MakeMatrix(vp, vrows, n, Math.Max(1, vrows), 1);
            status = Native.Svd(Ptr, &ad, vectors ? &ud : null, k == 0 ? null : sp,
                vectors ? &vd : null, full ? 1 : 0, 1, &info);
        }
        Native.CheckStatus("SVD", status, info);
        return new SVDFactor(this, vectors ? FromColMajor(uraw, m, ucols, m) : null, s,
            vectors ? FromColMajor(vraw, vrows, n, vrows) : null, full);
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public Matrix Inv(Matrix a)
    {
        if (a.Rows != a.Cols) throw new JabrException("Inv: matrix must be square", 2, 0);
        return Lu(a).Solve(Matrix.Eye(a.Rows));
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public double Det(Matrix a)
    {
        if (a.Rows != a.Cols) throw new JabrException("Det: matrix must be square", 2, 0);
        // A singular matrix has determinant zero (LinearAlgebra.det).
        return Lu(a, check: false).Det();
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public void SolveTriangular(Matrix a, Matrix b, bool lower = false, Op op = Op.N,
        bool unit = false)
    {
        Trsm(a, b, 1.0, !lower, op, unit, true, 1);
    }

    [MethodImpl(MethodImplOptions.Synchronized)]
    public double[] SolveTriangular(Matrix a, double[] b, bool lower = false, Op op = Op.N,
        bool unit = false)
    {
        if (a.Rows != a.Cols) throw new JabrException("solve_triangular: matrix must be square", 2, 0);
        if (b.Length != a.Rows) throw new JabrException("solve_triangular: wrong length", 2, 0);
        var work = new Matrix(a.Rows, 1);
        for (int i = 0; i < a.Rows; ++i) work[i, 0] = b[i];
        Trsm(a, work, 1.0, !lower, op, unit, true, 1);
        var output = new double[a.Rows];
        for (int i = 0; i < a.Rows; ++i) output[i] = work[i, 0];
        return output;
    }
}
