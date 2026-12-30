namespace Jabr;

/// <summary>Cholesky factorization A = L*L^T.</summary>
public sealed class CholeskyFactor
{
    private readonly Workspace _ws;
    private readonly Matrix _data;
    private readonly int _n;
    public int Info { get; }
    public bool Success => Info == 0;

    internal CholeskyFactor(Workspace ws, Matrix data, int n, int info)
    {
        _ws = ws; _data = data; _n = n; Info = info;
    }

    public Matrix Factors() => _data.CloneMatrix();

    public Matrix L()
    {
        var m = new Matrix(_n, _n);
        for (int i = 0; i < _n; ++i)
            for (int j = 0; j <= i; ++j) m[i, j] = _data[i, j];
        return m;
    }

    public Matrix U() => L().Transpose();

    private void SolveWork(Matrix work)
    {
        _ws.Trsm(_data, work, 1.0, false, Op.N, false, true, 1);
        _ws.Trsm(_data, work, 1.0, false, Op.T, false, true, 1);
    }

    public Matrix Solve(Matrix b)
    {
        if (b.Rows != _n) throw new JabrException("Cholesky.Solve: wrong RHS rows", 2, 0);
        var work = b.CloneMatrix();
        SolveWork(work);
        return work;
    }

    public double[] Solve(double[] b)
    {
        if (b.Length != _n) throw new JabrException("Cholesky.Solve: wrong RHS length", 2, 0);
        var work = new Matrix(_n, 1);
        for (int i = 0; i < _n; ++i) work[i, 0] = b[i];
        SolveWork(work);
        var output = new double[_n];
        for (int i = 0; i < _n; ++i) output[i] = work[i, 0];
        return output;
    }

    public Matrix Reconstruct()
    {
        var l = L();
        return _ws.Mul(l, l.Transpose());
    }

    public double Det()
    {
        double d = 1.0;
        for (int i = 0; i < _n; ++i) d *= _data[i, i];
        return d * d;
    }
}
