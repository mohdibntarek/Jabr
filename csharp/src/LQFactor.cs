namespace Jabr;

/// <summary>LQ factorization A = L*Q, computed from the QR factorization of A^T.</summary>
public sealed class LQFactor
{
    private readonly Workspace _ws;
    private readonly int _m, _n;
    private readonly QRFactor _qr;
    public int Info { get; }
    public bool Success => Info == 0;
    public QRFactor Qr => _qr;

    internal LQFactor(Workspace ws, int m, int n, QRFactor qr)
    {
        _ws = ws; _m = m; _n = n; _qr = qr; Info = qr.Info;
    }

    public Matrix Factors() => _qr.Factors();

    public Matrix L()
    {
        int k = Math.Min(_m, _n);
        var r = _qr.R();
        var m = new Matrix(_m, k);
        for (int i = 0; i < _m; ++i)
            for (int j = 0; j < k; ++j)
                if (i >= j) m[i, j] = r[j, i];
        return m;
    }

    public Matrix Q()
    {
        int k = Math.Min(_m, _n);
        var qt = _qr.QFull();
        var m = new Matrix(k, _n);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < _n; ++j) m[i, j] = qt[j, i];
        return m;
    }

    private Matrix SolveImpl(Matrix b)
    {
        if (_m > _n) throw new JabrException("LQ.Solve: requires rows <= cols", 2, 0);
        int k = _m;
        var work = new Matrix(_n, b.Cols);
        for (int i = 0; i < _m; ++i)
            for (int j = 0; j < b.Cols; ++j) work[i, j] = b[i, j];
        var rmat = _qr.R();
        var lmat = new Matrix(k, k);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j <= i; ++j) lmat[i, j] = rmat[j, i];
        var top = new Matrix(k, b.Cols);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < b.Cols; ++j) top[i, j] = work[i, j];
        _ws.Trsm(lmat, top, 1.0, false, Op.N, false, true, 1);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < b.Cols; ++j) work[i, j] = top[i, j];
        for (int idx = k - 1; idx >= 0; --idx)
            QRFactor.ApplyReflector(work, idx, _qr.Data, _qr.Tau());
        return work;
    }

    public Matrix Solve(Matrix b)
    {
        if (b.Rows != _m) throw new JabrException("LQ.Solve: wrong RHS rows", 2, 0);
        return SolveImpl(b);
    }

    public double[] Solve(double[] b)
    {
        if (b.Length != _m) throw new JabrException("LQ.Solve: wrong RHS length", 2, 0);
        var bm = new Matrix(_m, 1);
        for (int i = 0; i < _m; ++i) bm[i, 0] = b[i];
        var output = SolveImpl(bm);
        var res = new double[_n];
        for (int i = 0; i < _n; ++i) res[i] = output[i, 0];
        return res;
    }

    public Matrix Reconstruct()
    {
        var l = L();
        return _ws.Mul(l, Q());
    }

    public double Det()
    {
        if (_m != _n) throw new JabrException("LQ.Det: factor must be square", 2, 0);
        var l = L();
        double d = 1.0;
        bool neg = false;
        for (int i = 0; i < _n; ++i)
        {
            d *= l[i, i];
            if (_qr.Tau()[i] != 0.0) neg = !neg;
        }
        return neg ? -d : d;
    }
}
