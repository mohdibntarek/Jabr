package jabr;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.ref.Cleaner;
import java.lang.ref.Reference;
import static java.lang.foreign.ValueLayout.*;

/** Base class for sparse direct factorizations backed by opaque native handles. */
public abstract class SparseFactor implements AutoCloseable {
    // Frees the native handle when the factor is collected without close().
    private static final Cleaner CLEANER = Cleaner.create();
    final int rows;
    final int cols;
    final int info;
    final String opName;
    private MemorySegment handle;
    private boolean closed;
    private final Cleaner.Cleanable cleanable;

    SparseFactor(MemorySegment handle, int rows, int cols, int info, String opName) {
        this.handle = handle;
        this.rows = rows;
        this.cols = cols;
        this.info = info;
        this.opName = opName;
        // The action must capture only the handle, never `this`.
        final MemorySegment h = handle;
        this.cleanable = CLEANER.register(this, () -> Native.callVoid(Native.lib().SPARSE_FREE, h));
    }

    // Calls sparse_factor_solve; the fence keeps `this` reachable until the
    // call returns, so the Cleaner cannot free the handle mid-solve.
    private int callSolve(MemorySegment bseg, MemorySegment xseg) {
        try {
            return Native.callInt(Native.lib().SPARSE_SOLVE, handle, bseg, xseg);
        } finally {
            Reference.reachabilityFence(this);
        }
    }

    // SparseMatrix validated the CSC structure, so status 4 means libjabr
    // rejected the values or (Cholesky/LDLT) upper-triangle-only storage.
    static void checkFactorStatus(String op, int status, long info) {
        if (status == 4) {
            throw new JabrException("jabr." + op + ": status 4 (the values contain NaN or Inf,"
                    + " or a Cholesky/LDLT input stores only its strict upper triangle)", 4, 0);
        }
        Native.checkStatus(op, status, info);
    }

    public boolean success() { return info == 0; }
    public int info() { return info; }

    /** Number of RHS rows accepted by {@link #solve}; equals the factor row count. */
    public int rows() { return rows; }

    /** Number of solution rows returned by {@link #solve}; equals the factor column count. */
    public int cols() { return cols; }

    public synchronized boolean isClosed() { return closed; }

    synchronized void ensureOpen() {
        if (closed || handle == null || handle.address() == 0) {
            throw new JabrException("jabr: sparse factor is closed");
        }
    }

    @Override
    public synchronized void close() {
        if (!closed) {
            closed = true;
            cleanable.clean();
            handle = MemorySegment.NULL;
        }
    }

    /** Alias for {@link #close()}. */
    public synchronized void destroy() { close(); }

    public synchronized double[] solve(double[] b) {
        ensureOpen();
        if (b.length != rows) {
            throw new JabrException(opName + ".Solve: wrong RHS length", 2, 0);
        }
        if (rows == 0 || cols == 0) return new double[cols];
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment bseg = Workspace.allocArray(arena, b);
            MemorySegment xseg = arena.allocate((long) cols * 8L, 8);
            int status = callSolve(bseg, xseg);
            Native.checkStatus(opName + ".Solve", status, 0);
            return Workspace.readArray(xseg, cols);
        }
    }

    /** Solves column-wise for all columns of {@code b}. */
    public synchronized Matrix solve(Matrix b) {
        ensureOpen();
        if (b.rows != rows) {
            throw new JabrException(opName + ".Solve: wrong RHS rows", 2, 0);
        }
        Matrix out = new Matrix(cols, b.cols);
        if (rows == 0 || cols == 0 || b.cols == 0) return out;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment bseg = arena.allocate((long) rows * 8L, 8);
            MemorySegment xseg = arena.allocate((long) cols * 8L, 8);
            for (int j = 0; j < b.cols; ++j) {
                for (int i = 0; i < rows; ++i) {
                    bseg.set(JAVA_DOUBLE, (long) i * 8L, b.get(i, j));
                }
                int status = callSolve(bseg, xseg);
                Native.checkStatus(opName + ".Solve", status, 0);
                for (int i = 0; i < cols; ++i) {
                    out.set(i, j, xseg.get(JAVA_DOUBLE, (long) i * 8L));
                }
            }
        }
        return out;
    }

    /** Solves column-wise for all columns of a row-major array. */
    public synchronized double[][] solve(double[][] b) {
        ensureOpen();
        if (b == null) throw new IllegalArgumentException("null RHS");
        if (b.length != rows) {
            throw new JabrException(opName + ".Solve: wrong RHS rows", 2, 0);
        }
        if (rows > 0 && b[0] == null) {
            throw new IllegalArgumentException("null RHS row");
        }
        int nrhs = rows == 0 ? 0 : b[0].length;
        for (int i = 0; i < rows; ++i) {
            if (b[i] == null || b[i].length != nrhs) {
                throw new IllegalArgumentException("ragged matrix");
            }
        }
        double[][] out = new double[cols][nrhs];
        if (rows == 0 || cols == 0 || nrhs == 0) return out;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment bseg = arena.allocate((long) rows * 8L, 8);
            MemorySegment xseg = arena.allocate((long) cols * 8L, 8);
            for (int j = 0; j < nrhs; ++j) {
                for (int i = 0; i < rows; ++i) {
                    bseg.set(JAVA_DOUBLE, (long) i * 8L, b[i][j]);
                }
                int status = callSolve(bseg, xseg);
                Native.checkStatus(opName + ".Solve", status, 0);
                for (int i = 0; i < cols; ++i) {
                    out[i][j] = xseg.get(JAVA_DOUBLE, (long) i * 8L);
                }
            }
        }
        return out;
    }
}
