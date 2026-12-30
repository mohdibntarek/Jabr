namespace Jabr;

/// <summary>Householder QR factorization A[:,p] = Q*R.</summary>
public sealed class QRFactor
{
    private readonly Workspace _ws;
    internal readonly Matrix Data;
    private readonly double[] _tau;
    private readonly int[] _piv;
    private readonly int _m, _n;
    private readonly bool _pivoted;
    public int Info { get; }
    public bool Success => Info == 0;
    public bool Pivoted => _pivoted;

    internal QRFactor(Workspace ws, Matrix data, double[] tau, int[] piv, int m, int n,
        bool pivoted, int info)
    {
        _ws = ws; Data = data; _tau = tau; _piv = piv; _m = m; _n = n;
        _pivoted = pivoted; Info = info;
    }

    public Matrix Factors() => Data.CloneMatrix();
    public double[] Tau() => (double[])_tau.Clone();
    public int[] P() => (int[])_piv.Clone();

    public Matrix R()
    {
        int k = Math.Min(_m, _n);
        var m = new Matrix(k, _n);
        for (int i = 0; i < k; ++i)
            for (int j = i; j < _n; ++j) m[i, j] = Data[i, j];
        return m;
    }

    internal static void ApplyReflector(Matrix y, int idx, Matrix data, double[] tau)
    {
        double t = tau[idx];
        if (t == 0.0) return;
        int rows = y.Rows;
        int nr = rows - idx;
        if (nr <= 0) return;
        var v = new double[nr];
        v[0] = 1.0;
        for (int i = 1; i < nr; ++i) v[i] = data[idx + i, idx];
        var w = new double[y.Cols];
        for (int j = 0; j < y.Cols; ++j)
        {
            double sum = 0.0;
            for (int i = 0; i < nr; ++i) sum += v[i] * y[idx + i, j];
            w[j] = t * sum;
        }
        for (int i = 0; i < nr; ++i)
            for (int j = 0; j < y.Cols; ++j)
                y[idx + i, j] -= v[i] * w[j];
    }

    private Matrix QCols(int cols)
    {
        var q = new Matrix(_m, cols);
        for (int i = 0; i < Math.Min(cols, _m); ++i) q[i, i] = 1.0;
        int k = Math.Min(_m, _n);
        for (int idx = k - 1; idx >= 0; --idx) ApplyReflector(q, idx, Data, _tau);
        return q;
    }

    public Matrix Q() => QCols(Math.Min(_m, _n));
    public Matrix QFull() => QCols(_m);

    private Matrix SolveWork(Matrix work)
    {
        if (_m < _n) throw new JabrException("QR.Solve: requires rows >= cols", 2, 0);
        for (int idx = 0; idx < _n; ++idx) ApplyReflector(work, idx, Data, _tau);
        var top = new Matrix(_n, work.Cols);
        for (int i = 0; i < _n; ++i)
            for (int j = 0; j < work.Cols; ++j) top[i, j] = work[i, j];
        var r = new Matrix(_n, _n);
        for (int i = 0; i < _n; ++i)
            for (int j = 0; j < _n; ++j) r[i, j] = Data[i, j];
        _ws.Trsm(r, top, 1.0, true, Op.N, false, true, 1);
        if (_pivoted)
        {
            var tmp = new Matrix(_n, work.Cols);
            for (int i = 0; i < _n; ++i)
            {
                int p = _piv[i];
                if (p < 0 || p >= _n) throw new JabrException("QR.Solve: invalid permutation");
                for (int j = 0; j < work.Cols; ++j) tmp[p, j] = top[i, j];
            }
            return tmp;
        }
        return top;
    }

    public Matrix Solve(Matrix b)
    {
        if (b.Rows != _m) throw new JabrException("QR.Solve: wrong RHS rows", 2, 0);
        return SolveWork(b.CloneMatrix());
    }

    public double[] Solve(double[] b)
    {
        if (b.Length != _m) throw new JabrException("QR.Solve: wrong RHS length", 2, 0);
        var work = new Matrix(_m, 1);
        for (int i = 0; i < _m; ++i) work[i, 0] = b[i];
        var output = SolveWork(work);
        var res = new double[_n];
        for (int i = 0; i < _n; ++i) res[i] = output[i, 0];
        return res;
    }

    public Matrix Reconstruct()
    {
        int k = Math.Min(_m, _n);
        var q = QCols(k);
        var r = R();
        var a = _ws.Mul(q, r);
        if (!_pivoted) return a;
        var m = new Matrix(_m, _n);
        for (int i = 0; i < _m; ++i)
            for (int j = 0; j < _n; ++j) m[i, _piv[j]] = a[i, j];
        return m;
    }

    public double Det()
    {
        if (_m != _n) throw new JabrException("QR.Det: factor must be square", 2, 0);
        double d = 1.0;
        bool neg = false;
        for (int i = 0; i < _n; ++i)
        {
            d *= Data[i, i];
            if (_tau[i] != 0.0) neg = !neg;
        }
        if (_pivoted)
        {
            int parity = 0;
            for (int i = 0; i < _piv.Length; ++i)
                for (int j = i + 1; j < _piv.Length; ++j)
                    if (_piv[i] > _piv[j]) parity ^= 1;
            if (parity != 0) neg = !neg;
        }
        return neg ? -d : d;
    }
}
