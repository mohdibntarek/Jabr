namespace Jabr;

/// <summary>Symmetric LDL^T factorization with optional Bunch-Kaufman pivoting.</summary>
public sealed class LDLTFactor
{
    private readonly Workspace _ws;
    private readonly Matrix _lraw, _d;
    private readonly int[] _perm;
    private readonly bool[] _block2;
    private readonly int _n;
    public int Info { get; }
    public bool Success => Info == 0;
    public bool Hermitian => false;

    internal LDLTFactor(Workspace ws, Matrix lraw, Matrix d, int[] perm, bool[] block2,
        int n, int info)
    {
        _ws = ws; _lraw = lraw; _d = d; _perm = perm; _block2 = block2; _n = n; Info = info;
    }

    public Matrix D() => _d.CloneMatrix();
    public int[] P() => (int[])_perm.Clone();
    public bool[] Block2() => (bool[])_block2.Clone();

    public Matrix L()
    {
        var m = new Matrix(_n, _n);
        for (int i = 0; i < _n; ++i)
        {
            m[i, i] = 1.0;
            for (int j = 0; j < i; ++j) m[i, j] = _lraw[i, j];
        }
        return m;
    }

    private bool Permuted()
    {
        for (int i = 0; i < _n; ++i) if (_perm[i] != i) return true;
        return false;
    }

    private void SolveD(Matrix work)
    {
        int k = 0;
        while (k < _n)
        {
            if (_block2[k])
            {
                double a = _d[k, k], c = _d[k + 1, k + 1], b = _d[k + 1, k];
                if (b == 0.0)
                {
                    if (a == 0.0 || c == 0.0)
                        throw new JabrException("LDLT.Solve: singular 2x2 block", 5, k + 1);
                    for (int j = 0; j < work.Cols; ++j)
                    {
                        work[k, j] /= a;
                        work[k + 1, j] /= c;
                    }
                }
                else
                {
                    double pp = a / b, qq = c / b;
                    double den = pp * qq - 1.0;
                    if (den == 0.0)
                        throw new JabrException("LDLT.Solve: singular 2x2 block", 5, k + 1);
                    double t = 1.0 / den;
                    for (int j = 0; j < work.Cols; ++j)
                    {
                        double y1 = work[k, j], y2 = work[k + 1, j];
                        work[k, j] = t * (qq * (y1 / b) - y2 / b);
                        work[k + 1, j] = t * (pp * (y2 / b) - y1 / b);
                    }
                }
                k += 2;
            }
            else
            {
                double dv = _d[k, k];
                if (dv == 0.0) throw new JabrException("LDLT.Solve: singular pivot", 5, k + 1);
                for (int j = 0; j < work.Cols; ++j) work[k, j] /= dv;
                k += 1;
            }
        }
    }

    private Matrix SolveWork(Matrix input)
    {
        var work = input.CloneMatrix();
        bool permuted = Permuted();
        if (permuted)
        {
            var pw = new Matrix(_n, work.Cols);
            for (int i = 0; i < _n; ++i)
                for (int j = 0; j < work.Cols; ++j) pw[i, j] = work[_perm[i], j];
            work = pw;
        }
        _ws.Trsm(_lraw, work, 1.0, false, Op.N, true, true, 1);
        SolveD(work);
        _ws.Trsm(_lraw, work, 1.0, false, Op.T, true, true, 1);
        if (permuted)
        {
            var output = new Matrix(_n, work.Cols);
            for (int i = 0; i < _n; ++i)
                for (int j = 0; j < work.Cols; ++j) output[_perm[i], j] = work[i, j];
            return output;
        }
        return work;
    }

    public Matrix Solve(Matrix b)
    {
        if (b.Rows != _n) throw new JabrException("LDLT.Solve: wrong RHS rows", 2, 0);
        return SolveWork(b);
    }

    public double[] Solve(double[] b)
    {
        if (b.Length != _n) throw new JabrException("LDLT.Solve: wrong RHS length", 2, 0);
        var work = new Matrix(_n, 1);
        for (int i = 0; i < _n; ++i) work[i, 0] = b[i];
        var output = SolveWork(work);
        var res = new double[_n];
        for (int i = 0; i < _n; ++i) res[i] = output[i, 0];
        return res;
    }

    public Matrix Reconstruct()
    {
        var l = L();
        var ld = _ws.Mul(l, _d);
        var a = _ws.Mul(ld, l.Transpose());
        var m = new Matrix(_n, _n);
        for (int i = 0; i < _n; ++i)
            for (int j = 0; j < _n; ++j) m[_perm[i], _perm[j]] = a[i, j];
        return m;
    }

    public double Det()
    {
        double res = 1.0;
        int k = 0;
        while (k < _n)
        {
            if (_block2[k])
            {
                double a = _d[k, k], c = _d[k + 1, k + 1];
                double b1 = _d[k + 1, k], b2 = _d[k, k + 1];
                res *= a * c - b1 * b2;
                k += 2;
            }
            else
            {
                res *= _d[k, k];
                k += 1;
            }
        }
        return res;
    }
}
