package jabr;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Arrays;

/**
 * Double-precision sparse matrix in 0-based compressed sparse column (CSC) format.
 *
 * <p>The matrix wraps native {@link MemorySegment}s in the C ABI layout
 * ({@code size_t} indices, double values) that libjabr reads in place; the
 * constructor never copies or reorders them. It validates that the input is
 * canonical (row indices strictly ascending within each column) and throws
 * {@link IllegalArgumentException} for unsorted or duplicate row indices. Java
 * heap arrays cannot be handed to native code without a copy, so build a matrix
 * from {@code int[]}/{@code double[]} arrays with {@link #canonicalize} (which
 * copies them into native memory, sorting rows and summing duplicates) or
 * {@link #fromDense}. Wrapped segments must stay alive and unmodified while the
 * matrix is used.
 */
public final class SparseMatrix {
    final int rows;
    final int cols;
    final MemorySegment colptrSeg;
    final MemorySegment rowvalSeg;
    final MemorySegment valuesSeg;
    private final long nnz;

    /**
     * Wraps canonical CSC arrays that already live in native memory, in the C
     * ABI layout: {@code colptr} and {@code rowval} hold {@code size_t}
     * (64-bit) indices and {@code values} holds doubles. libjabr reads the
     * segments in place (zero copy); they must stay alive and unmodified while
     * the matrix is used. Unsorted or duplicate row indices throw
     * {@link IllegalArgumentException}; use {@link #canonicalize} instead.
     */
    public SparseMatrix(int rows, int cols, MemorySegment colptr, MemorySegment rowval, MemorySegment values) {
        if (colptr == null || rowval == null || values == null) {
            throw new IllegalArgumentException("null CSC segment");
        }
        if (colptr.byteSize() % 8 != 0 || rowval.byteSize() % 8 != 0 || values.byteSize() % 8 != 0) {
            throw new IllegalArgumentException("CSC segment sizes must be multiples of 8 bytes (size_t / double)");
        }
        if (!colptr.isNative() || !rowval.isNative() || !values.isNative()) {
            throw new IllegalArgumentException("CSC segments must be native (off-heap) memory");
        }
        long n = rowval.byteSize() / 8;
        if (values.byteSize() / 8 != n) {
            throw new IllegalArgumentException("rowval and values length mismatch");
        }
        if (n > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("nnz exceeds Java's int range");
        }
        check(rows, cols, colptr.byteSize() / 8, n,
                j -> colptr.getAtIndex(ValueLayout.JAVA_LONG, j),
                p -> rowval.getAtIndex(ValueLayout.JAVA_LONG, p), true);
        this.rows = rows;
        this.cols = cols;
        this.colptrSeg = colptr;
        this.rowvalSeg = rowval;
        this.valuesSeg = values;
        this.nnz = n;
    }

    /**
     * Builds a canonical matrix from possibly non-canonical CSC arrays: each
     * column's row indices are sorted (values permuted along) and duplicate
     * row indices are summed. The inputs are not modified; the result wraps
     * newly allocated native memory (freed by the garbage collector).
     */
    public static SparseMatrix canonicalize(int rows, int cols, int[] colptr, int[] rowval, double[] values) {
        if (colptr == null || rowval == null || values == null) {
            throw new IllegalArgumentException("null CSC array");
        }
        if (rowval.length != values.length) {
            throw new IllegalArgumentException("rowval and values length mismatch");
        }
        check(rows, cols, colptr.length, rowval.length, j -> colptr[j], p -> rowval[p], false);
        int[] cp = new int[cols + 1];
        int[] rv = new int[rowval.length];
        double[] vx = new double[values.length];
        int nz = 0;
        for (int j = 0; j < cols; ++j) {
            int cs = colptr[j];
            Integer[] order = new Integer[colptr[j + 1] - cs];
            for (int k = 0; k < order.length; ++k) order[k] = cs + k;
            Arrays.sort(order, (x, y) -> Integer.compare(rowval[x], rowval[y]));
            for (int k = 0; k < order.length; ) {
                int r = rowval[order[k]];
                double v = values[order[k]];
                for (++k; k < order.length && rowval[order[k]] == r; ++k) v += values[order[k]];
                rv[nz] = r;
                vx[nz] = v;
                ++nz;
            }
            cp[j + 1] = nz;
        }
        return ofArrays(rows, cols, cp, rv, vx, nz);
    }

    /** Copies canonical heap arrays (first {@code nz} entries) into native memory. */
    private static SparseMatrix ofArrays(int rows, int cols, int[] cp, int[] rv, double[] vx, int nz) {
        Arena arena = Arena.ofAuto();
        MemorySegment cps = arena.allocate(ValueLayout.JAVA_LONG, (long) cols + 1);
        MemorySegment rvs = arena.allocate(ValueLayout.JAVA_LONG, nz);
        MemorySegment vxs = arena.allocate(ValueLayout.JAVA_DOUBLE, nz);
        for (int j = 0; j <= cols; ++j) cps.setAtIndex(ValueLayout.JAVA_LONG, j, cp[j]);
        for (int p = 0; p < nz; ++p) {
            rvs.setAtIndex(ValueLayout.JAVA_LONG, p, rv[p]);
            vxs.setAtIndex(ValueLayout.JAVA_DOUBLE, p, vx[p]);
        }
        return new SparseMatrix(rows, cols, cps, rvs, vxs);
    }

    private static void check(int rows, int cols, long cpLen, long nnz,
            java.util.function.IntToLongFunction cp, java.util.function.IntToLongFunction rv,
            boolean canonical) {
        if (rows < 0 || cols < 0) {
            throw new IllegalArgumentException("negative matrix dimensions");
        }
        if (cpLen != (long) cols + 1) {
            throw new IllegalArgumentException("colptr length must be cols + 1");
        }
        if (cp.applyAsLong(0) != 0) {
            throw new IllegalArgumentException("colptr[0] must be 0");
        }
        if (cp.applyAsLong(cols) != nnz) {
            throw new IllegalArgumentException("colptr[cols] must equal nnz");
        }
        long prev = 0;
        for (int j = 0; j < cols; ++j) {
            long cs = cp.applyAsLong(j);
            long ce = cp.applyAsLong(j + 1);
            if (cs != prev || ce < cs || ce > nnz) {
                throw new IllegalArgumentException("colptr must be nondecreasing and bounded by nnz");
            }
            prev = ce;
            for (long p = cs; p < ce; ++p) {
                long r = rv.applyAsLong((int) p);
                if (r < 0 || r >= rows) {
                    throw new IllegalArgumentException("row index out of range");
                }
                if (canonical && p > cs && r <= rv.applyAsLong((int) p - 1)) {
                    throw new IllegalArgumentException("row indices in column " + j
                            + " are not strictly ascending (unsorted or duplicate); convert the"
                            + " input with SparseMatrix.canonicalize first");
                }
            }
        }
    }

    private long cp(int j) { return colptrSeg.getAtIndex(ValueLayout.JAVA_LONG, j); }
    private int rv(long p) { return (int) rowvalSeg.getAtIndex(ValueLayout.JAVA_LONG, p); }
    private double val(long p) { return valuesSeg.getAtIndex(ValueLayout.JAVA_DOUBLE, p); }

    /** Builds a sparse CSC matrix from a dense matrix, dropping explicit zeros. */
    public static SparseMatrix fromDense(Matrix a) {
        if (a == null) throw new IllegalArgumentException("null matrix");
        int rows = a.rows(), cols = a.cols();
        // Count first: rows * cols can overflow int, and the index arrays
        // only need the nonzeros.
        long count = 0;
        for (int j = 0; j < cols; ++j) {
            for (int i = 0; i < rows; ++i) {
                if (a.get(i, j) != 0.0) ++count;
            }
        }
        if (count > Integer.MAX_VALUE - 8) {
            throw new IllegalArgumentException("nnz exceeds Java's array range");
        }
        int[] colptr = new int[cols + 1];
        int[] rowval = new int[(int) count];
        double[] values = new double[(int) count];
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
        return ofArrays(rows, cols, colptr, rowval, values, nnz);
    }

    /** Builds a sparse CSC matrix from a dense row-major array. */
    public static SparseMatrix fromDense(double[][] a) {
        return fromDense(new Matrix(a));
    }

    public int rows() { return rows; }
    public int cols() { return cols; }
    public int nnz() { return (int) nnz; }
    /** Copy of the column pointers. */
    public int[] colptr() {
        int[] out = new int[cols + 1];
        for (int j = 0; j <= cols; ++j) out[j] = (int) cp(j);
        return out;
    }
    /** Copy of the row indices. */
    public int[] rowval() {
        int[] out = new int[(int) nnz];
        for (int p = 0; p < nnz; ++p) out[p] = rv(p);
        return out;
    }
    /** Copy of the stored values. */
    public double[] values() {
        double[] out = new double[(int) nnz];
        for (int p = 0; p < nnz; ++p) out[p] = val(p);
        return out;
    }
    public double[] data() { return values(); }

    /** Returns entry (i, j), or zero if it is not stored. */
    public double get(int i, int j) {
        if (i < 0 || i >= rows || j < 0 || j >= cols) {
            throw new IndexOutOfBoundsException("matrix index");
        }
        long lo = cp(j);
        long hi = cp(j + 1);
        while (lo < hi) {
            long mid = (lo + hi) >>> 1;
            int r = rv(mid);
            if (r == i) return val(mid);
            if (r < i) lo = mid + 1;
            else hi = mid;
        }
        return 0.0;
    }

    public Matrix toDense() {
        Matrix out = new Matrix(rows, cols);
        for (int j = 0; j < cols; ++j) {
            for (long p = cp(j); p < cp(j + 1); ++p) {
                out.set(rv(p), j, val(p));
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
