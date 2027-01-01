package jabr;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Arrays;

/** Dense row-major double-precision matrix backed by native memory for FFM calls. */
public final class Matrix {
    static final ValueLayout.OfDouble DOUBLE = ValueLayout.JAVA_DOUBLE;
    final int rows;
    final int cols;
    final MemorySegment data;

    public Matrix(int rows, int cols) {
        long bytes = checkedBytes(rows, cols);
        this.rows = rows;
        this.cols = cols;
        this.data = bytes == 0 ? MemorySegment.NULL : Arena.ofAuto().allocate(bytes, 8);
    }

    /**
     * Element count of a {@code rows x cols} matrix, rejecting negative
     * dimensions and products that overflow an {@code int} (the largest
     * {@code double[]} that {@link #toFlat()} and {@link #size()} can describe),
     * so the native segment always holds exactly {@code rows * cols} doubles.
     */
    static int checkedSize(int rows, int cols) {
        if (rows < 0 || cols < 0)
            throw new IllegalArgumentException("negative matrix dimensions: " + rows + "x" + cols);
        long n = (long) rows * cols; // exact: |int * int| < 2^62
        if (n > Integer.MAX_VALUE)
            throw new IllegalArgumentException(
                    "matrix dimensions " + rows + "x" + cols + " overflow: " + n + " elements exceed " + Integer.MAX_VALUE);
        return (int) n;
    }

    /** Byte size of a {@code rows x cols} double buffer (see {@link #checkedSize}). */
    static long checkedBytes(int rows, int cols) {
        return (long) checkedSize(rows, cols) * 8L;
    }

    public Matrix(double[][] values) {
        this(values.length, values.length == 0 ? 0 : values[0].length);
        for (int i = 0; i < rows; ++i) {
            if (values[i].length != cols) throw new IllegalArgumentException("ragged matrix");
            for (int j = 0; j < cols; ++j) set(i, j, values[i][j]);
        }
    }

    public static Matrix zeros(int rows, int cols) { return new Matrix(rows, cols); }

    public static Matrix ones(int rows, int cols) {
        Matrix m = new Matrix(rows, cols);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j) m.set(i, j, 1.0);
        return m;
    }

    public static Matrix eye(int n) {
        Matrix m = new Matrix(n, n);
        for (int i = 0; i < n; ++i) m.set(i, i, 1.0);
        return m;
    }

    public static Matrix array(double[][] values) { return new Matrix(values); }

    public static Matrix fromFlat(double[] values, int rows, int cols) {
        if (values.length != (long) rows * cols) throw new IllegalArgumentException("data length mismatch");
        Matrix m = new Matrix(rows, cols);
        for (int i = 0; i < values.length; ++i) m.flatSet(i, values[i]);
        return m;
    }

    public int rows() { return rows; }
    public int cols() { return cols; }
    public int size() { return rows * cols; }

    private long index(int i, int j) {
        if (i < 0 || i >= rows || j < 0 || j >= cols) throw new IndexOutOfBoundsException("matrix index");
        return (long) i * cols + j;
    }

    public double get(int i, int j) { return data.get(DOUBLE, index(i, j) * 8L); }
    public void set(int i, int j, double value) { data.set(DOUBLE, index(i, j) * 8L, value); }

    private void flatSet(int i, double value) { data.set(DOUBLE, (long) i * 8L, value); }
    public double flatGet(int i) { return data.get(DOUBLE, (long) i * 8L); }

    public double[] toFlat() {
        double[] out = new double[rows * cols];
        for (int i = 0; i < out.length; ++i) out[i] = data.get(DOUBLE, (long) i * 8L);
        return out;
    }

    public double[][] toArray() {
        double[][] out = new double[rows][cols];
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j) out[i][j] = get(i, j);
        return out;
    }

    public Matrix cloneMatrix() {
        Matrix out = new Matrix(rows, cols);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j) out.set(i, j, get(i, j));
        return out;
    }

    public Matrix transpose() {
        Matrix out = new Matrix(cols, rows);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j) out.set(j, i, get(i, j));
        return out;
    }

    /** Conjugate transpose; for real matrices this is transpose(). */
    public Matrix adjoint() { return transpose(); }
    public Matrix conjugate() { return cloneMatrix(); }

    public double norm() { return NumPy.norm(this); }
    public double trace() { return NumPy.trace(this); }

    @Override
    public String toString() {
        return "Matrix" + rows + "x" + cols + Arrays.deepToString(toArray());
    }
}
