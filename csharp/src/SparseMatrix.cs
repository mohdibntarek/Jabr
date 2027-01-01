namespace Jabr;

/// <summary>Compressed sparse column (CSC, 0-based) double-precision matrix.
/// The constructor copies its arrays and sorts unsorted row indices within each
/// column (values permuted along); a duplicate row index within a column throws
/// (only <see cref="FromTriplets(int, int, int[], int[], double[])"/> sums duplicates).</summary>
public sealed class SparseMatrix
{
    public readonly int Rows;
    public readonly int Cols;

    private readonly int[] _colPtr;
    private readonly int[] _rowVal;
    private readonly double[] _nzVal;

    internal readonly nuint[] ColPtrNative;
    internal readonly nuint[] RowValNative;
    internal readonly double[] NzValNative;

    public SparseMatrix(int rows, int cols, int[] colPtr, int[] rowVal, double[] nzVal)
    {
        if (rows < 0 || cols < 0)
            throw new JabrException("SparseMatrix: negative matrix dimensions", 4, 0);
        if (colPtr is null || rowVal is null || nzVal is null)
            throw new JabrException("SparseMatrix: CSC arrays must not be null", 4, 0);
        if (colPtr.Length != cols + 1)
            throw new JabrException("SparseMatrix: colptr must have cols + 1 entries", 2, 0);
        if (rowVal.Length != nzVal.Length)
            throw new JabrException("SparseMatrix: rowval and nzval must have the same length", 2, 0);
        if (colPtr[0] != 0)
            throw new JabrException("SparseMatrix: colptr[0] must be 0", 4, 0);
        for (int j = 0; j < cols; ++j)
        {
            int cs = colPtr[j];
            int ce = colPtr[j + 1];
            if (cs < 0 || ce < cs)
                throw new JabrException("SparseMatrix: column pointers must be nondecreasing", 4, 0);
            if (ce > rowVal.Length)
                throw new JabrException("SparseMatrix: column pointer exceeds number of nonzeros", 4, 0);
            for (int p = cs; p < ce; ++p)
            {
                int r = rowVal[p];
                if (r < 0 || r >= rows)
                    throw new JabrException("SparseMatrix: row index out of range", 4, 0);
            }
        }
        if (colPtr[cols] != rowVal.Length)
            throw new JabrException("SparseMatrix: colptr[cols] must equal the number of nonzeros", 4, 0);

        Rows = rows;
        Cols = cols;
        _colPtr = (int[])colPtr.Clone();
        _rowVal = (int[])rowVal.Clone();
        _nzVal = (double[])nzVal.Clone();
        // Sort each column of the copies by row (values permuted along); the
        // caller's arrays are untouched. Duplicate rows are an error.
        for (int j = 0; j < cols; ++j)
        {
            int cs = _colPtr[j];
            int len = _colPtr[j + 1] - cs;
            Array.Sort(_rowVal, _nzVal, cs, len);
            for (int p = cs + 1; p < cs + len; ++p)
                if (_rowVal[p] == _rowVal[p - 1])
                    throw new JabrException(
                        $"SparseMatrix: duplicate row index {_rowVal[p]} in column {j} (duplicates are not summed)",
                        4, 0);
        }
        ColPtrNative = new nuint[_colPtr.Length];
        for (int i = 0; i < _colPtr.Length; ++i) ColPtrNative[i] = (nuint)_colPtr[i];
        RowValNative = new nuint[_rowVal.Length];
        for (int i = 0; i < _rowVal.Length; ++i) RowValNative[i] = (nuint)_rowVal[i];
        NzValNative = (double[])_nzVal.Clone();
    }

    public int Nnz => _nzVal.Length;

    public int[] ColPtr() => (int[])_colPtr.Clone();
    public int[] RowVal() => (int[])_rowVal.Clone();
    public double[] NzVal() => (double[])_nzVal.Clone();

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
            for (int p = _colPtr[j]; p < _colPtr[j + 1]; ++p)
                m[_rowVal[p], j] = _nzVal[p];
        return m;
    }

    public override string ToString() => $"SparseMatrix{Rows}x{Cols}[nnz={Nnz}]";
}
