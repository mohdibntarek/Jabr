namespace Jabr;

/// <summary>Compressed sparse column (CSC, 0-based) double-precision matrix.
/// Constructors validate that the input is canonical (row indices strictly
/// ascending within each column) and throw for unsorted or duplicate row
/// indices; convert such input with <see cref="Canonicalize(int, int, int[], int[], double[])"/>.
/// The constructor wraps the caller's <c>nuint[]</c> index arrays (<c>nuint</c>
/// is the C ABI's <c>size_t</c>) and <c>double[]</c> values without copying;
/// they must stay alive and unmodified while the matrix is used. <c>int[]</c>
/// index arrays need a copy: convert them with <c>Canonicalize</c> (which also
/// sorts and sums duplicates).</summary>
public sealed class SparseMatrix
{
    public readonly int Rows;
    public readonly int Cols;

    internal readonly nuint[] ColPtrNative;
    internal readonly nuint[] RowValNative;
    internal readonly double[] NzValNative;

    /// <summary>Wraps canonical CSC arrays in the C ABI index type without
    /// copying them.</summary>
    public SparseMatrix(int rows, int cols, nuint[] colPtr, nuint[] rowVal, double[] nzVal)
    {
        if (colPtr is null || rowVal is null || nzVal is null)
            throw new JabrException("SparseMatrix: CSC arrays must not be null", 4, 0);
        Check(rows, cols, colPtr.Length, rowVal.Length, nzVal.Length,
            j => colPtr[j], p => rowVal[p], true);
        Rows = rows;
        Cols = cols;
        ColPtrNative = colPtr;
        RowValNative = rowVal;
        NzValNative = nzVal;
    }

    // Internal builders (FromTriplets, FromDense, Zeros) produce fresh int
    // indices; widening them here is part of those explicit conversions.
    private SparseMatrix(int rows, int cols, int[] colPtr, int[] rowVal, double[] nzVal)
        : this(rows, cols, Widen(colPtr), Widen(rowVal), nzVal)
    {
    }

    private static nuint[] Widen(int[] idx)
    {
        if (idx is null)
            throw new JabrException("SparseMatrix: CSC arrays must not be null", 4, 0);
        var o = new nuint[idx.Length];
        for (int i = 0; i < idx.Length; ++i)
        {
            if (idx[i] < 0)
                throw new JabrException("SparseMatrix: negative CSC index", 4, 0);
            o[i] = (nuint)idx[i];
        }
        return o;
    }

    private static void Check(int rows, int cols, int cpLen, int nnz, int nvals,
        Func<int, nuint> cp, Func<int, nuint> rv, bool canonical)
    {
        if (rows < 0 || cols < 0)
            throw new JabrException("SparseMatrix: negative matrix dimensions", 4, 0);
        if (cpLen != cols + 1)
            throw new JabrException("SparseMatrix: colptr must have cols + 1 entries", 2, 0);
        if (nnz != nvals)
            throw new JabrException("SparseMatrix: rowval and nzval must have the same length", 2, 0);
        if (cp(0) != 0)
            throw new JabrException("SparseMatrix: colptr[0] must be 0", 4, 0);
        for (int j = 0; j < cols; ++j)
        {
            nuint cs = cp(j);
            nuint ce = cp(j + 1);
            if (ce < cs)
                throw new JabrException("SparseMatrix: column pointers must be nondecreasing", 4, 0);
            if (ce > (nuint)nnz)
                throw new JabrException("SparseMatrix: column pointer exceeds number of nonzeros", 4, 0);
            for (int p = (int)cs; p < (int)ce; ++p)
            {
                nuint r = rv(p);
                if (r >= (nuint)rows)
                    throw new JabrException("SparseMatrix: row index out of range", 4, 0);
                if (canonical && p > (int)cs && r <= rv(p - 1))
                    throw new JabrException(
                        $"SparseMatrix: row indices in column {j} are not strictly ascending (unsorted or duplicate); convert the input with SparseMatrix.Canonicalize first",
                        4, 0);
            }
        }
        if (cp(cols) != (nuint)nnz)
            throw new JabrException("SparseMatrix: colptr[cols] must equal the number of nonzeros", 4, 0);
    }

    /// <summary>Builds a canonical matrix from possibly non-canonical CSC
    /// arrays: each column's row indices are sorted (values permuted along) and
    /// duplicate row indices are summed. The inputs are not modified.</summary>
    public static SparseMatrix Canonicalize(int rows, int cols, int[] colPtr, int[] rowVal, double[] nzVal)
    {
        if (colPtr is null || rowVal is null || nzVal is null)
            throw new JabrException("SparseMatrix: CSC arrays must not be null", 4, 0);
        Check(rows, cols, colPtr.Length, rowVal.Length, nzVal.Length,
            j => colPtr[j] < 0 ? nuint.MaxValue : (nuint)colPtr[j],
            p => rowVal[p] < 0 ? nuint.MaxValue : (nuint)rowVal[p], false);
        var cp = new nuint[cols + 1];
        var rv = new List<nuint>(rowVal.Length);
        var vx = new List<double>(nzVal.Length);
        for (int j = 0; j < cols; ++j)
        {
            int cs = colPtr[j];
            int len = colPtr[j + 1] - cs;
            var keys = new int[len];
            var vals = new double[len];
            Array.Copy(rowVal, cs, keys, 0, len);
            Array.Copy(nzVal, cs, vals, 0, len);
            Array.Sort(keys, vals);
            for (int k = 0; k < len;)
            {
                int r = keys[k];
                double v = 0.0;
                for (; k < len && keys[k] == r; ++k)
                    v += vals[k];
                rv.Add((nuint)r);
                vx.Add(v);
            }
            cp[j + 1] = (nuint)rv.Count;
        }
        return new SparseMatrix(rows, cols, cp, rv.ToArray(), vx.ToArray());
    }

    public int Nnz => NzValNative.Length;

    public int[] ColPtr() => Array.ConvertAll(ColPtrNative, static x => (int)x);
    public int[] RowVal() => Array.ConvertAll(RowValNative, static x => (int)x);
    public double[] NzVal() => (double[])NzValNative.Clone();

    public static SparseMatrix Zeros(int rows, int cols)
    {
        if (rows < 0 || cols < 0)
            throw new JabrException("SparseMatrix: negative matrix dimensions", 4, 0);
        return new SparseMatrix(rows, cols, new int[cols + 1], Array.Empty<int>(), Array.Empty<double>());
    }

    /// <summary>Builds a sparse matrix from (row, column, value) triplets. Duplicate
    /// entries are summed and entries are sorted by column then row.</summary>
    public static SparseMatrix FromTriplets(int rows, int cols, int[] rowIdx, int[] colIdx,
        double[] values)
    {
        if (rows < 0 || cols < 0)
            throw new JabrException("SparseMatrix: negative matrix dimensions", 4, 0);
        if (rowIdx is null || colIdx is null || values is null)
            throw new JabrException("SparseMatrix.FromTriplets: triplet arrays must not be null", 4, 0);
        if (rowIdx.Length != colIdx.Length || rowIdx.Length != values.Length)
            throw new JabrException(
                "SparseMatrix.FromTriplets: row, column and value arrays must have the same length",
                4, 0);
        var entries = new List<(int Col, int Row, double Value)>(values.Length);
        for (int i = 0; i < values.Length; ++i)
        {
            int r = rowIdx[i];
            int c = colIdx[i];
            if (r < 0 || r >= rows)
                throw new JabrException("SparseMatrix.FromTriplets: row index out of range", 4, 0);
            if (c < 0 || c >= cols)
                throw new JabrException("SparseMatrix.FromTriplets: column index out of range", 4, 0);
            entries.Add((c, r, values[i]));
        }
        entries.Sort(static (a, b) =>
        {
            int cmp = a.Col.CompareTo(b.Col);
            return cmp != 0 ? cmp : a.Row.CompareTo(b.Row);
        });
        var colPtr = new int[cols + 1];
        var rowList = new List<int>(entries.Count);
        var valList = new List<double>(entries.Count);
        int pos = 0;
        for (int j = 0; j < cols; ++j)
        {
            colPtr[j] = rowList.Count;
            while (pos < entries.Count && entries[pos].Col == j)
            {
                int r = entries[pos].Row;
                double sum = 0.0;
                while (pos < entries.Count && entries[pos].Col == j && entries[pos].Row == r)
                {
                    sum += entries[pos].Value;
                    ++pos;
                }
                rowList.Add(r);
                valList.Add(sum);
            }
        }
        colPtr[cols] = rowList.Count;
        return new SparseMatrix(rows, cols, colPtr, rowList.ToArray(), valList.ToArray());
    }

    public static SparseMatrix FromTriplets(int rows, int cols,
        (int Row, int Col, double Value)[] entries)
    {
        if (entries is null)
            throw new JabrException("SparseMatrix.FromTriplets: entries must not be null", 4, 0);
        var rowIdx = new int[entries.Length];
        var colIdx = new int[entries.Length];
        var values = new double[entries.Length];
        for (int i = 0; i < entries.Length; ++i)
        {
            rowIdx[i] = entries[i].Row;
            colIdx[i] = entries[i].Col;
            values[i] = entries[i].Value;
        }
        return FromTriplets(rows, cols, rowIdx, colIdx, values);
    }

    /// <summary>Builds a sparse copy of a dense matrix, dropping exact zeros.</summary>
    public static SparseMatrix FromDense(Matrix a)
    {
        if (a is null)
            throw new JabrException("SparseMatrix.FromDense: input matrix must not be null", 4, 0);
        var colPtr = new int[a.Cols + 1];
        var rowList = new List<int>();
        var valList = new List<double>();
        for (int j = 0; j < a.Cols; ++j)
        {
            colPtr[j] = rowList.Count;
            for (int i = 0; i < a.Rows; ++i)
            {
                double v = a[i, j];
                if (v != 0.0)
                {
                    rowList.Add(i);
                    valList.Add(v);
                }
            }
        }
        colPtr[a.Cols] = rowList.Count;
        return new SparseMatrix(a.Rows, a.Cols, colPtr, rowList.ToArray(), valList.ToArray());
    }

    /// <summary>Converts to a dense row-major matrix.</summary>
    public Matrix ToDense()
    {
        var m = new Matrix(Rows, Cols);
        for (int j = 0; j < Cols; ++j)
            for (int p = (int)ColPtrNative[j]; p < (int)ColPtrNative[j + 1]; ++p)
                m[(int)RowValNative[p], j] = NzValNative[p];
        return m;
    }

    public override string ToString() => $"SparseMatrix{Rows}x{Cols}[nnz={Nnz}]";
}
