using System.Numerics;

namespace Jabr;

/// <summary>NumPy-style static API for double-precision matrices.</summary>
public static class NumPy
{
    public static Matrix Zeros(int rows, int cols) => Matrix.Zeros(rows, cols);
    public static Matrix Ones(int rows, int cols) => Matrix.Ones(rows, cols);
    public static Matrix Eye(int n) => Matrix.Eye(n);
    public static Matrix Array(double[][] values) => Matrix.Array(values);
    public static Matrix Array(double[,] values) => Matrix.Array(values);

    public static Matrix Matmul(Matrix a, Matrix b) => Workspace.DefaultWorkspace.Mul(a, b);

    public static double[] Matmul(Matrix a, double[] x)
    {
        var y = new double[a.Rows];
        Workspace.DefaultWorkspace.Gemv(a, x, y);
        return y;
    }

    public static Matrix Dot(Matrix a, Matrix b) => Matmul(a, b);
    public static double Dot(double[] x, double[] y) => Workspace.DefaultWorkspace.Dot(x, y);
    public static double Vdot(double[] x, double[] y) => Workspace.DefaultWorkspace.Dotc(x, y);

    public static Matrix Outer(double[] x, double[] y)
    {
        var m = new Matrix(x.Length, y.Length);
        for (int i = 0; i < x.Length; ++i)
            for (int j = 0; j < y.Length; ++j) m[i, j] = x[i] * y[j];
        return m;
    }

    public static double Norm(double[] x) => Workspace.DefaultWorkspace.Nrm2(x);

    public static double Norm(Matrix a) => Workspace.DefaultWorkspace.Nrm2(a.Data);

    public static double Trace(Matrix a)
    {
        if (a.Rows != a.Cols) throw new JabrException("Trace: matrix must be square", 2, 0);
        double s = 0.0;
        for (int i = 0; i < a.Rows; ++i) s += a[i, i];
        return s;
    }

    public static Matrix Solve(Matrix a, Matrix b) => Workspace.DefaultWorkspace.Solve(a, b);
    public static double[] Solve(Matrix a, double[] b) => Workspace.DefaultWorkspace.Solve(a, b);
    public static Matrix Inv(Matrix a) => Workspace.DefaultWorkspace.Inv(a);
    public static double Det(Matrix a) => Workspace.DefaultWorkspace.Det(a);

    public static double[] Slogdet(Matrix a)
    {
        if (a.Rows != a.Cols) throw new JabrException("slogdet: matrix must be square", 2, 0);
        var ws = Workspace.DefaultWorkspace;
        // No singularity check: the LU runs past a zero pivot, so every pivot
        // is inspected and a NaN pivot wins over a zero one (as in Julia).
        LUFactor f = ws.Lu(a, check: false);
        double sign = 1.0, logabs = 0.0;
        bool zero = false;
        var factors = f.Factors();
        for (int i = 0; i < a.Rows; ++i)
        {
            double d = factors[i, i];
            // A NaN pivot (NaN input) has an undefined sign and log-determinant.
            if (double.IsNaN(d)) return new[] { double.NaN, double.NaN };
            double ad = Math.Abs(d);
            if (ad == 0.0)
            {
                zero = true;
                continue;
            }
            logabs += Math.Log(ad);
            sign *= d >= 0 ? 1.0 : -1.0;
        }
        // A zero pivot with an infinite one is NaN too (-Inf + Inf, as in Julia).
        if (zero && double.IsPositiveInfinity(logabs)) return new[] { double.NaN, double.NaN };
        if (zero) return new[] { 0.0, double.NegativeInfinity };
        int parity = 0;
        var p = f.P();
        for (int i = 0; i < p.Length; ++i)
            for (int j = i + 1; j < p.Length; ++j)
                if (p[i] > p[j]) parity ^= 1;
        if (parity != 0) sign = -sign;
        return new[] { sign, logabs };
    }

    public static Matrix Cholesky(Matrix a) => Cholesky(a, true);

    public static Matrix Cholesky(Matrix a, bool lower)
    {
        var f = Workspace.DefaultWorkspace.Cholesky(a);
        return lower ? f.L() : f.U();
    }

    public static (Matrix Q, Matrix R) Qr(Matrix a)
    {
        var f = Workspace.DefaultWorkspace.Qr(a);
        return (f.Q(), f.R());
    }

    public static (Matrix Q, Matrix R, int[] P) QrPivoted(Matrix a)
    {
        var f = Workspace.DefaultWorkspace.Qr(a, true);
        return (f.Q(), f.R(), f.P());
    }

    public static (Matrix P, Matrix L, Matrix U) Lu(Matrix a)
    {
        var f = Workspace.DefaultWorkspace.Lu(a);
        var p = new Matrix(a.Rows, a.Rows);
        var perm = f.P();
        for (int i = 0; i < perm.Length; ++i) p[perm[i], i] = 1.0;
        return (p, f.L(), f.U());
    }

    public static (Matrix L, Matrix Q) Lq(Matrix a)
    {
        var f = Workspace.DefaultWorkspace.Lq(a);
        return (f.L(), f.Q());
    }

    public static LDLTFactor Ldlt(Matrix a) => Workspace.DefaultWorkspace.Ldlt(a);

    /// <summary>Complex eigenpairs (numpy.linalg.eig).</summary>
    public static (Complex[] W, Complex[,] V) Eig(Matrix a)
    {
        var f = Workspace.DefaultWorkspace.Eigen(a);
        return (f.Values(), f.Vectors());
    }

    /// <summary>Complex eigenvalues (numpy.linalg.eigvals).</summary>
    public static Complex[] Eigvals(Matrix a) => Workspace.DefaultWorkspace.Eigvals(a);

    /// <summary>Symmetric eigenpairs with real ascending W; reads the lower triangle by
    /// default (numpy.linalg.eigh, UPLO="L").</summary>
    public static (double[] W, Matrix V) Eigh(Matrix a, bool lower = true)
    {
        var f = Workspace.DefaultWorkspace.EigenSym(a, lower);
        return (f.Values(), f.Vectors());
    }

    /// <summary>Real ascending eigenvalues (numpy.linalg.eigvalsh, UPLO="L").</summary>
    public static double[] Eigvalsh(Matrix a, bool lower = true)
        => Workspace.DefaultWorkspace.EigvalsSym(a, lower);

    /// <summary>SVD factors with descending S (numpy.linalg.svd); square U and Vh unless
    /// <paramref name="fullMatrices"/> is false.</summary>
    public static (Matrix U, double[] S, Matrix Vh) Svd(Matrix a, bool fullMatrices = true)
    {
        var f = Workspace.DefaultWorkspace.Svd(a, fullMatrices);
        return (f.U(), f.S(), f.Vt());
    }

    /// <summary>Singular values in descending order (numpy.linalg.svdvals).</summary>
    public static double[] Svdvals(Matrix a) => Workspace.DefaultWorkspace.Svdvals(a);

    /// <summary>2-norm condition number S[0]/S[k-1]; +Inf when S[k-1] is exactly zero
    /// (numpy.linalg.cond).</summary>
    public static double Cond(Matrix a)
    {
        var s = Svdvals(a);
        if (s.Length == 0) throw new JabrException("cond: empty matrix");
        double smin = s[^1];
        return smin == 0.0 ? double.PositiveInfinity : s[0] / smin;
    }

    /// <summary>Number of singular values above <paramref name="tol"/>; a negative tol
    /// selects S[0]*max(m, n)*eps (numpy.linalg.matrix_rank).</summary>
    public static int MatrixRank(Matrix a, double tol = -1)
    {
        if (double.IsNaN(tol)) throw new ArgumentException("MatrixRank: tol is NaN", nameof(tol));
        var s = Svdvals(a);
        if (s.Length == 0) return 0;
        if (tol < 0) tol = s[0] * Math.Max(a.Rows, a.Cols) * Eps;
        int r = 0;
        foreach (var v in s) if (v > tol) ++r;
        return r;
    }

    private const double Eps = 2.220446049250313e-16;

    /// <summary>Moore-Penrose pseudo-inverse via the thin SVD; singular values at or below
    /// rcond*S[0] are dropped, and a negative rcond selects NumPy's default 1e-15
    /// (numpy.linalg.pinv).</summary>
    public static Matrix Pinv(Matrix a, double rcond = -1)
    {
        if (double.IsNaN(rcond)) throw new ArgumentException("Pinv: rcond is NaN", nameof(rcond));
        var ws = Workspace.DefaultWorkspace;
        var f = ws.Svd(a, false);
        var s = f.S();
        if (rcond < 0) rcond = 1e-15;
        double cutoff = s.Length == 0 ? 0.0 : rcond * s[0];
        var v = f.V();
        for (int j = 0; j < s.Length; ++j)
        {
            double scale = s[j] > cutoff ? 1.0 / s[j] : 0.0;
            for (int i = 0; i < v.Rows; ++i) v[i, j] *= scale;
        }
        return ws.Mul(v, f.U().Transpose());
    }

    public static double[] SolveTriangular(Matrix a, double[] b, bool lower = false)
        => Workspace.DefaultWorkspace.SolveTriangular(a, b, lower);

    public static Matrix SolveTriangular(Matrix a, Matrix b, bool lower = false)
    {
        var work = b.CloneMatrix();
        Workspace.DefaultWorkspace.SolveTriangular(a, work, lower);
        return work;
    }
}
