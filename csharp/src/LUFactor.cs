namespace Jabr;

/// <summary>LU factorization with partial pivoting: A[p,:] = L*U.</summary>
public sealed class LUFactor
{
    private readonly Workspace _ws;
    private readonly Matrix _data;
    private readonly int[] _piv;
    private readonly int[] _p;
    private readonly int _m, _n;
    public int Info { get; }
    public bool Success => Info == 0;

    internal LUFactor(Workspace ws, Matrix data, int[] piv, int[] p, int m, int n, int info)
    {
        _ws = ws; _data = data; _piv = piv; _p = p; _m = m; _n = n; Info = info;
    }

    public Matrix Factors() => _data.CloneMatrix();
    public int[] P() => (int[])_p.Clone();
    public int[] IPiv() => (int[])_piv.Clone();

    public Matrix L()
    {
        int k = Math.Min(_m, _n);
        var m = new Matrix(_m, k);
        for (int i = 0; i < _m; ++i)
            for (int j = 0; j < k; ++j)
            {
                if (i == j) m[i, j] = 1.0;
                else if (i > j) m[i, j] = _data[i, j];
            }
        return m;
    }

    public Matrix U()
    {
        int k = Math.Min(_m, _n);
        var m = new Matrix(k, _n);
        for (int i = 0; i < k; ++i)
            for (int j = i; j < _n; ++j) m[i, j] = _data[i, j];
        return m;
    }

    private void SolveWork(Matrix work)
    {
        if (_m != _n) throw new JabrException("LU.Solve: factor must be square", 2, 0);
        for (int i = 0; i < _n; ++i)
        {
            int q = _piv[i];
            if (q != i)
                for (int j = 0; j < work.Cols; ++j)
                {
                    double tmp = work[i, j];
                    work[i, j] = work[q, j];
                    work[q, j] = tmp;
                }
        }
        _ws.Trsm(_data, work, 1.0, false, Op.N, true, true, 1);
        _ws.Trsm(_data, work, 1.0, true, Op.N, false, true, 1);
    }

    public Matrix Solve(Matrix b)
    {
        if (_m != _n) throw new JabrException("LU.Solve: factor must be square", 2, 0);
        if (b.Rows != _n) throw new JabrException("LU.Solve: wrong RHS rows", 2, 0);
        var work = b.CloneMatrix();
        SolveWork(work);
        return work;
    }

    public double[] Solve(double[] b)
    {
        if (_m != _n) throw new JabrException("LU.Solve: factor must be square", 2, 0);
        if (b.Length != _n) throw new JabrException("LU.Solve: wrong RHS length", 2, 0);
        var work = new Matrix(_n, 1);
        for (int i = 0; i < _n; ++i) work[i, 0] = b[i];
        SolveWork(work);
        var output = new double[_n];
        for (int i = 0; i < _n; ++i) output[i] = work[i, 0];
        return output;
    }

    public Matrix Reconstruct()
    {
        var lu = _ws.Mul(L(), U());
        var m = new Matrix(_m, _n);
        for (int i = 0; i < _m; ++i)
            for (int j = 0; j < _n; ++j) m[_p[i], j] = lu[i, j];
        return m;
    }

    public double Det()
    {
        if (_m != _n) throw new JabrException("LU.Det: factor must be square", 2, 0);
        double d = 1.0;
        for (int i = 0; i < _n; ++i) d *= _data[i, i];
        int parity = 0;
        for (int i = 0; i < _p.Length; ++i)
            for (int j = i + 1; j < _p.Length; ++j)
                if (_p[i] > _p[j]) parity ^= 1;
        return parity != 0 ? -d : d;
    }
}
