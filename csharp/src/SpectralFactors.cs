using System.Numerics;

namespace Jabr;

/// <summary>Symmetric eigendecomposition A = V*diag(w)*V^T with real ascending
/// eigenvalues and orthonormal eigenvectors.</summary>
public sealed class SymEigenFactor
{
    private readonly double[] _values;
    private readonly Matrix? _vectors;

    internal SymEigenFactor(Workspace ws, double[] values, Matrix? vectors)
    {
        _values = values; _vectors = vectors;
    }

    public bool Hermitian => true;

    /// <summary>Real eigenvalues in ascending order.</summary>
    public double[] Values() => (double[])_values.Clone();

    /// <summary>Orthonormal eigenvectors; column j pairs with Values()[j].</summary>
    public Matrix Vectors() =>
        (_vectors ?? throw new JabrException("Eigen: eigenvectors were not computed")).CloneMatrix();

    /// <summary>Rebuilds V*diag(w)*V^T on the calling thread's default workspace
    /// (works after the producing workspace is disposed).</summary>
    public Matrix Reconstruct()
    {
        var v = Vectors();
        var vd = v.CloneMatrix();
        for (int i = 0; i < vd.Rows; ++i)
            for (int j = 0; j < vd.Cols; ++j) vd[i, j] *= _values[j];
        return Workspace.DefaultWorkspace.Mul(vd, v.Transpose());
    }
}

/// <summary>General eigendecomposition A = V*diag(w)*inv(V). Eigenvalues and eigenvectors
/// are complex; conjugate pairs of a real input are adjacent with the positive imaginary part
/// first, and eigenvector columns have unit 2-norm.</summary>
public sealed class EigenFactor
{
    private readonly Complex[] _values;
    private readonly Complex[,]? _vectors;

    internal EigenFactor(Complex[] values, Complex[,]? vectors)
    {
        _values = values; _vectors = vectors;
    }

    public bool Hermitian => false;

    public Complex[] Values() => (Complex[])_values.Clone();

    /// <summary>Complex eigenvectors as columns of an n x n array.</summary>
    public Complex[,] Vectors() =>
        (Complex[,])(_vectors ?? throw new JabrException("Eigen: eigenvectors were not computed"))
            .Clone();

    /// <summary>Rebuilds V*diag(w)*inv(V) in complex arithmetic (partially pivoted
    /// Gaussian elimination on V^T X^T = (V diag(w))^T).</summary>
    public Complex[,] Reconstruct()
    {
        var v = Vectors();
        int n = _values.Length;
        var m = new Complex[n, n];
        var b = new Complex[n, n];
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
            {
                m[i, j] = v[j, i];
                b[i, j] = v[j, i] * _values[i];
            }
        for (int c = 0; c < n; ++c)
        {
            int p = c;
            for (int r = c + 1; r < n; ++r)
                if (Complex.Abs(m[r, c]) > Complex.Abs(m[p, c])) p = r;
            if (m[p, c] == Complex.Zero)
                throw new JabrException("Eigen.Reconstruct: singular eigenvector matrix", 5, c + 1);
            if (p != c)
                for (int j = 0; j < n; ++j)
                {
                    (m[c, j], m[p, j]) = (m[p, j], m[c, j]);
                    (b[c, j], b[p, j]) = (b[p, j], b[c, j]);
                }
            for (int r = c + 1; r < n; ++r)
            {
                var f = m[r, c] / m[c, c];
                for (int j = c; j < n; ++j) m[r, j] -= f * m[c, j];
                for (int j = 0; j < n; ++j) b[r, j] -= f * b[c, j];
            }
        }
        for (int c = n - 1; c >= 0; --c)
            for (int j = 0; j < n; ++j)
            {
                var sum = b[c, j];
                for (int k = c + 1; k < n; ++k) sum -= m[c, k] * b[k, j];
                b[c, j] = sum / m[c, c];
            }
        var x = new Complex[n, n];
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) x[i, j] = b[j, i];
        return x;
    }
}

/// <summary>Singular value decomposition A = U*diag(S)*Vt with descending singular values.
/// The thin form has k = min(m, n) columns in U and rows in Vt; the full form makes both
/// square.</summary>
public sealed class SVDFactor
{
    private readonly Matrix? _u, _vt;
    private readonly double[] _s;

    internal SVDFactor(Workspace ws, Matrix? u, double[] s, Matrix? vt, bool full)
    {
        _u = u; _s = s; _vt = vt; Full = full;
    }

    public bool Full { get; }

    public Matrix U() => Require(_u).CloneMatrix();

    /// <summary>Singular values in descending order.</summary>
    public double[] S() => (double[])_s.Clone();

    public Matrix Vt() => Require(_vt).CloneMatrix();

    /// <summary>Right singular vectors (Vt transposed).</summary>
    public Matrix V() => Require(_vt).Transpose();

    private static Matrix Require(Matrix? m) =>
        m ?? throw new JabrException("SVD: singular vectors were not computed");

    /// <summary>Rebuilds U[:, :k]*diag(S)*Vt[:k, :] on the calling thread's default
    /// workspace.</summary>
    public Matrix Reconstruct()
    {
        var u = Require(_u);
        var vt = Require(_vt);
        int k = _s.Length;
        var us = new Matrix(u.Rows, k);
        for (int i = 0; i < u.Rows; ++i)
            for (int j = 0; j < k; ++j) us[i, j] = u[i, j] * _s[j];
        var vk = new Matrix(k, vt.Cols);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < vt.Cols; ++j) vk[i, j] = vt[i, j];
        return Workspace.DefaultWorkspace.Mul(us, vk);
    }
}
