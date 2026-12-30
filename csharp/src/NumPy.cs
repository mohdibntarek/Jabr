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
        LUFactor f;
        try { f = ws.Lu(a); }
        catch (JabrException e) when (e.IsSingular)
        {
            return new[] { 0.0, double.NegativeInfinity };
        }
        double sign = 1.0, logabs = 0.0;
        for (int i = 0; i < a.Rows; ++i)
        {
            double d = f.Factors()[i, i];
            double ad = Math.Abs(d);
            if (ad == 0.0) return new[] { 0.0, double.NegativeInfinity };
            logabs += Math.Log(ad);
            sign *= d >= 0 ? 1.0 : -1.0;
        }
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

    public static double[] SolveTriangular(Matrix a, double[] b, bool lower = false)
        => Workspace.DefaultWorkspace.SolveTriangular(a, b, lower);

    public static Matrix SolveTriangular(Matrix a, Matrix b, bool lower = false)
    {
        var work = b.CloneMatrix();
        Workspace.DefaultWorkspace.SolveTriangular(a, work, lower);
        return work;
    }
}
