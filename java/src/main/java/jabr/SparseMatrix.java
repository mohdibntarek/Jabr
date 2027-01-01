package jabr;

import java.util.Arrays;

/** Double-precision sparse matrix in 0-based compressed sparse column (CSC) format. */
public final class SparseMatrix {
    final int rows;
    final int cols;
    final int[] colptr;
    final int[] rowval;
    final double[] values;

    /**
     * Creates a CSC matrix from validated 0-based arrays.
     * {@code colptr} has {@code cols + 1} entries and {@code rowval} and
     * {@code values} have equal length. The arrays are copied; row indices may
     * be unsorted within a column (the copy is sorted, values permuted along),
     * but a duplicate row index within a column throws
     * {@link IllegalArgumentException} (duplicates are never summed).
     */
    public SparseMatrix(int rows, int cols, int[] colptr, int[] rowval, double[] values) {
        if (rows < 0 || cols < 0) {
            throw new IllegalArgumentException("negative matrix dimensions");
        }
        if (colptr == null || rowval == null || values == null) {
            throw new IllegalArgumentException("null CSC array");
        }
        if (colptr.length != cols + 1) {
            throw new IllegalArgumentException("colptr length must be cols + 1");
        }
        if (rowval.length != values.length) {
            throw new IllegalArgumentException("rowval and values length mismatch");
        }
        if (colptr[0] != 0) {
            throw new IllegalArgumentException("colptr[0] must be 0");
        }
        if (colptr[cols] != rowval.length) {
            throw new IllegalArgumentException("colptr[cols] must equal nnz");
        }
        int prev = 0;
        for (int j = 0; j < cols; ++j) {
            int cs = colptr[j];
            int ce = colptr[j + 1];
            if (cs != prev || ce < cs || ce > rowval.length) {
                throw new IllegalArgumentException("colptr must be nondecreasing and bounded by nnz");
            }
            prev = ce;
            for (int p = cs; p < ce; ++p) {
                int r = rowval[p];
                if (r < 0 || r >= rows) {
                    throw new IllegalArgumentException("row index out of range");
                }
            }
        }
        this.rows = rows;
        this.cols = cols;
        this.colptr = colptr.clone();
        this.rowval = rowval.clone();
        this.values = values.clone();
        sortColumns(this.colptr, this.rowval, this.values, cols);
    }

    /**
     * Sorts each column of the (copied) arrays by row index, permuting the
     * values along, and rejects duplicate row indices within a column.
     */
    private static void sortColumns(int[] colptr, int[] rowval, double[] values, int cols) {
        for (int j = 0; j < cols; ++j) {
            int cs = colptr[j];
            int ce = colptr[j + 1];
            boolean sorted = true;
            for (int p = cs + 1; p < ce && sorted; ++p) {
                sorted = rowval[p - 1] < rowval[p];
            }
            if (sorted) continue;
            Integer[] order = new Integer[ce - cs];
            for (int k = 0; k < order.length; ++k) order[k] = cs + k;
            Arrays.sort(order, (a, b) -> Integer.compare(rowval[a], rowval[b]));
            int[] r = new int[order.length];
            double[] v = new double[order.length];
            for (int k = 0; k < order.length; ++k) {
                r[k] = rowval[order[k]];
                v[k] = values[order[k]];
            }
            for (int k = 1; k < r.length; ++k) {
                if (r[k] == r[k - 1]) {
                    throw new IllegalArgumentException("duplicate row index " + r[k]
                            + " in column " + j + " (duplicates are not summed)");
                }
            }
            System.arraycopy(r, 0, rowval, cs, r.length);
            System.arraycopy(v, 0, values, cs, v.length);
        }
    }

    /** Builds a sparse CSC matrix from a dense matrix, dropping explicit zeros. */
    public static SparseMatrix fromDense(Matrix a) {
        if (a == null) throw new IllegalArgumentException("null matrix");
        int rows = a.rows(), cols = a.cols();
        int[] colptr = new int[cols + 1];
        int[] rowval = new int[rows * cols];
        double[] values = new double[rows * cols];
        int nnz = 0;
        for (int j = 0; j < cols; ++j) {
            colptr[j] = nnz;
            for (int i = 0; i < rows; ++i) {
                double v = a.get(i, j);
                if (v != 0.0) {
                    rowval[nnz] = i;
                    values[nnz] = v;
                    ++nnz;
                }
            }
        }
        colptr[cols] = nnz;
        return new SparseMatrix(rows, cols, colptr,
                Arrays.copyOf(rowval, nnz), Arrays.copyOf(values, nnz));
    }

    /** Builds a sparse CSC matrix from a dense row-major array. */
    public static SparseMatrix fromDense(double[][] a) {
        return fromDense(new Matrix(a));
    }

    public int rows() { return rows; }
    public int cols() { return cols; }
    public int nnz() { return values.length; }
    public int[] colptr() { return colptr.clone(); }
    public int[] rowval() { return rowval.clone(); }
    public double[] values() { return values.clone(); }
    public double[] data() { return values.clone(); }

    /** Returns entry (i, j), or zero if it is not stored. */
    public double get(int i, int j) {
        if (i < 0 || i >= rows || j < 0 || j >= cols) {
            throw new IndexOutOfBoundsException("matrix index");
        }
        int lo = colptr[j];
        int hi = colptr[j + 1];
        while (lo < hi) {
            int mid = (lo + hi) >>> 1;
            int r = rowval[mid];
            if (r == i) return values[mid];
            if (r < i) lo = mid + 1;
            else hi = mid;
        }
        return 0.0;
    }

    public Matrix toDense() {
        Matrix out = new Matrix(rows, cols);
        for (int j = 0; j < cols; ++j) {
            for (int p = colptr[j]; p < colptr[j + 1]; ++p) {
                out.set(rowval[p], j, values[p]);
            }
        }
        return out;
    }

    public double[][] toArray() { return toDense().toArray(); }

    @Override
    public String toString() {
        return "SparseMatrix" + rows + "x" + cols + "(nnz=" + nnz() + ")";
    }
}
