namespace Jabr;

/// <summary>Dense row-major double-precision matrix.</summary>
public sealed class Matrix
{
    public readonly int Rows;
    public readonly int Cols;
    internal readonly double[] Data;

    public Matrix(int rows, int cols)
    {
        if (rows < 0 || cols < 0) throw new ArgumentException("negative matrix dimensions");
        Rows = rows;
        Cols = cols;
        Data = new double[checked(rows * cols)];
    }

    public Matrix(double[][] rows)
    {
        Rows = rows.Length;
        Cols = rows.Length == 0 ? 0 : rows[0].Length;
        if (rows.Any(r => r.Length != Cols)) throw new ArgumentException("ragged matrix");
        Data = new double[checked(Rows * Cols)];
        for (int i = 0; i < Rows; ++i)
            for (int j = 0; j < Cols; ++j) Data[i * Cols + j] = rows[i][j];
    }

    public Matrix(double[,] values)
    {
        Rows = values.GetLength(0);
        Cols = values.GetLength(1);
        Data = new double[checked(Rows * Cols)];
        for (int i = 0; i < Rows; ++i)
            for (int j = 0; j < Cols; ++j) Data[i * Cols + j] = values[i, j];
    }

    public static Matrix Zeros(int rows, int cols) => new(rows, cols);

    public static Matrix Ones(int rows, int cols)
    {
        var m = new Matrix(rows, cols);
        System.Array.Fill(m.Data, 1.0);
        return m;
    }

    public static Matrix Eye(int n)
    {
        var m = new Matrix(n, n);
        for (int i = 0; i < n; ++i) m[i, i] = 1.0;
        return m;
    }

    public static Matrix Array(double[][] values) => new(values);
    public static Matrix Array(double[,] values) => new(values);

    public static Matrix FromFlat(double[] values, int rows, int cols)
    {
        if (rows < 0 || cols < 0) throw new ArgumentException("dimensions must be non-negative");
        if ((long)values.Length != (long)rows * cols) throw new ArgumentException("data length mismatch");
        var m = new Matrix(rows, cols);
        System.Array.Copy(values, m.Data, values.Length);
        return m;
    }

    public double this[int i, int j]
    {
        get
        {
            if (i < 0 || i >= Rows || j < 0 || j >= Cols) throw new IndexOutOfRangeException();
            return Data[i * Cols + j];
        }
        set
        {
            if (i < 0 || i >= Rows || j < 0 || j >= Cols) throw new IndexOutOfRangeException();
            Data[i * Cols + j] = value;
        }
    }

    public double Flat(int i) => Data[i];

    public double[][] ToRows()
    {
        var outRows = new double[Rows][];
        for (int i = 0; i < Rows; ++i)
        {
            outRows[i] = new double[Cols];
            System.Array.Copy(Data, i * Cols, outRows[i], 0, Cols);
        }
        return outRows;
    }

    public double[,] ToArray()
    {
        var outArr = new double[Rows, Cols];
        for (int i = 0; i < Rows; ++i)
            for (int j = 0; j < Cols; ++j) outArr[i, j] = Data[i * Cols + j];
        return outArr;
    }

    public Matrix CloneMatrix()
    {
        var m = new Matrix(Rows, Cols);
        System.Array.Copy(Data, m.Data, Data.Length);
        return m;
    }

    public Matrix Transpose()
    {
        var m = new Matrix(Cols, Rows);
        for (int i = 0; i < Rows; ++i)
            for (int j = 0; j < Cols; ++j) m[j, i] = this[i, j];
        return m;
    }

    public Matrix Adjoint() => Transpose();
    public Matrix Conjugate() => CloneMatrix();
    public double Norm() => NumPy.Norm(this);
    public double Trace() => NumPy.Trace(this);

    public override string ToString()
    {
        var rows = new string[Rows];
        for (int i = 0; i < Rows; ++i)
        {
            var vals = new string[Cols];
            for (int j = 0; j < Cols; ++j) vals[j] = this[i, j].ToString();
            rows[i] = "[" + string.Join(", ", vals) + "]";
        }
        return $"Matrix{Rows}x{Cols}[" + string.Join(", ", rows) + "]";
    }
}
