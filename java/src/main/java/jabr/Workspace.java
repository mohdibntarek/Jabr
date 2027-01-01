package jabr;

import java.lang.foreign.Arena;
import java.lang.invoke.MethodHandle;
import java.lang.ref.Cleaner;
import java.lang.ref.Reference;
import java.lang.foreign.MemorySegment;
import static java.lang.foreign.ValueLayout.*;

/** A libjabr workspace for double-precision matrices. */
public final class Workspace implements AutoCloseable {
    private static final ThreadLocal<Workspace> DEFAULT = ThreadLocal.withInitial(Workspace::new);
    // Frees the native workspace when the object is collected without close()
    // (per-thread defaults, workspaces held only by factors).
    private static final Cleaner CLEANER = Cleaner.create();
    final MemorySegment ptr;
    private final Cleaner.Cleanable cleanable;
    private boolean closed;
    private final int maxThreads;

    public Workspace() { this(Math.max(1, Runtime.getRuntime().availableProcessors())); }

    public Workspace(int maxThreads) {
        if (maxThreads < 0) throw new IllegalArgumentException("maxThreads must be non-negative");
        if (maxThreads == 0) maxThreads = 1;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(Native.ADDR);
            int status = Native.callInt(Native.lib().WS_CREATE, (long) maxThreads, out);
            Native.checkStatus("NewWorkspace", status, 0);
            this.ptr = out.get(Native.ADDR, 0);
            if (this.ptr == null || this.ptr.address() == 0) {
                throw new JabrException("libjabr returned a null workspace");
            }
            this.maxThreads = maxThreads;
            // The action must capture only the pointer, never `this`.
            final MemorySegment handle = this.ptr;
            this.cleanable = CLEANER.register(this, () -> Native.callVoid(Native.lib().WS_DESTROY, handle));
        }
    }

    static Workspace defaultWorkspace() { return DEFAULT.get(); }

    // Calls a libjabr entry point that takes this workspace's handle. The
    // fence keeps `this` reachable until the call returns, so the Cleaner
    // cannot free the handle while libjabr is still using it.
    private int callWs(MethodHandle h, Object... args) {
        try {
            return Native.callInt(h, args);
        } finally {
            Reference.reachabilityFence(this);
        }
    }

    public synchronized int maxThreads() {
        ensureOpen();
        try {
            return (int) Native.callLong(Native.lib().WS_MAX_THREADS, ptr);
        } finally {
            Reference.reachabilityFence(this);
        }
    }

    synchronized void ensureOpen() {
        if (closed || ptr == null || ptr.address() == 0) {
            throw new JabrException("jabr: workspace is closed");
        }
    }

    @Override
    public synchronized void close() {
        if (!closed) {
            closed = true;
            cleanable.clean();
        }
    }

    static MemorySegment allocArray(Arena arena, double[] values) {
        if (values.length == 0) return MemorySegment.NULL;
        MemorySegment seg = arena.allocate((long) values.length * 8L, 8);
        for (int i = 0; i < values.length; ++i) seg.set(JAVA_DOUBLE, (long) i * 8L, values[i]);
        return seg;
    }

    static double[] readArray(MemorySegment seg, int len) {
        if (len == 0) return new double[0];
        double[] out = new double[len];
        for (int i = 0; i < len; ++i) out[i] = seg.get(JAVA_DOUBLE, (long) i * 8L);
        return out;
    }

    static Matrix colMajorMatrix(MemorySegment seg, int rows, int cols, int ld) {
        Matrix out = new Matrix(rows, cols);
        for (int j = 0; j < cols; ++j)
            for (int i = 0; i < rows; ++i)
                out.set(i, j, seg.get(JAVA_DOUBLE, ((long) j * ld + i) * 8L));
        return out;
    }

    private static MemorySegment colMajorBuffer(Arena arena, int rows, int cols) {
        long bytes = Matrix.checkedBytes(rows, cols);
        return bytes == 0 ? MemorySegment.NULL : arena.allocate(bytes, 8);
    }

    // libjabr requires outputs not to overlap inputs; aliasing would silently
    // corrupt the result.
    private static void requireDistinct(String op, Matrix out, Matrix... ins) {
        for (Matrix in : ins) {
            if (in == out) throw new IllegalArgumentException(op + ": output must not alias an input");
        }
    }

    // ------------------------------------------------------------------
    // BLAS calls
    // ------------------------------------------------------------------

    public synchronized void gemm(Matrix c, Matrix a, Matrix b, double alpha, double beta,
                                  Op opA, Op opB, int threads) {
        ensureOpen();
        requireDistinct("gemm", c, a, b);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cd = Native.matrixDesc(arena, c.data, c.rows, c.cols, c.cols, 0);
            MemorySegment ad = Native.matrixDesc(arena, a.data, a.rows, a.cols, a.cols, 0);
            MemorySegment bd = Native.matrixDesc(arena, b.data, b.rows, b.cols, b.cols, 0);
            int status = callWs(Native.lib().GEMM, ptr, cd, ad, opA.code, bd, opB.code,
                    Native.doublePtr(arena, alpha), Native.doublePtr(arena, beta), (long) threads);
            Native.checkStatus("Gemm", status, 0);
        }
    }

    public synchronized void gemm(Matrix c, Matrix a, Matrix b, double alpha, double beta) {
        gemm(c, a, b, alpha, beta, Op.N, Op.N, 1);
    }

    public synchronized void gemmt(Matrix c, Matrix a, Matrix b, double alpha, double beta,
                                   boolean upper, Op opA, Op opB, int threads) {
        ensureOpen();
        requireDistinct("gemmt", c, a, b);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cd = Native.matrixDesc(arena, c.data, c.rows, c.cols, c.cols, 0);
            MemorySegment ad = Native.matrixDesc(arena, a.data, a.rows, a.cols, a.cols, 0);
            MemorySegment bd = Native.matrixDesc(arena, b.data, b.rows, b.cols, b.cols, 0);
            int status = callWs(Native.lib().GEMMT, ptr, cd, upper ? 1 : 0, ad, opA.code,
                    bd, opB.code, Native.doublePtr(arena, alpha), Native.doublePtr(arena, beta),
                    (long) threads);
            Native.checkStatus("Gemmt", status, 0);
        }
    }

    public synchronized void rankk(Matrix c, Matrix a, Matrix b, double alpha, double beta,
                                   boolean upper, boolean hermitian, Op opA, Op opB,
                                   int threads) {
        ensureOpen();
        requireDistinct("rankk", c, a, b);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cd = Native.matrixDesc(arena, c.data, c.rows, c.cols, c.cols, 0);
            MemorySegment ad = Native.matrixDesc(arena, a.data, a.rows, a.cols, a.cols, 0);
            MemorySegment bd = b == null ? MemorySegment.NULL
                    : Native.matrixDesc(arena, b.data, b.rows, b.cols, b.cols, 0);
            int status = callWs(Native.lib().RANKK, ptr, cd, upper ? 1 : 0,
                    hermitian ? 1 : 0, ad, opA.code, bd, opB.code,
                    Native.doublePtr(arena, alpha), Native.doublePtr(arena, beta),
                    (long) threads);
            Native.checkStatus("RankK", status, 0);
        }
    }

    public synchronized void symm(Matrix c, Matrix a, Matrix b, double alpha, double beta,
                                  boolean upper, boolean hermitian, boolean conjA, Op opB,
                                  boolean sideLeft, int threads) {
        ensureOpen();
        requireDistinct("symm", c, a, b);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cd = Native.matrixDesc(arena, c.data, c.rows, c.cols, c.cols, 0);
            MemorySegment ad = Native.matrixDesc(arena, a.data, a.rows, a.cols, a.cols, 0);
            MemorySegment bd = Native.matrixDesc(arena, b.data, b.rows, b.cols, b.cols, 0);
            int status = callWs(Native.lib().SYMM, ptr, cd, ad, upper ? 1 : 0,
                    hermitian ? 1 : 0, conjA ? 1 : 0, bd, opB.code,
                    Native.doublePtr(arena, alpha), Native.doublePtr(arena, beta),
                    sideLeft ? 1 : 0, (long) threads);
            Native.checkStatus("Symm", status, 0);
        }
    }

    public synchronized void trmm(Matrix a, Matrix x, double alpha, boolean upper, Op opA,
                                  boolean unit, boolean sideLeft, int threads) {
        ensureOpen();
        requireDistinct("trmm", x, a);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment ad = Native.matrixDesc(arena, a.data, a.rows, a.cols, a.cols, 0);
            MemorySegment xd = Native.matrixDesc(arena, x.data, x.rows, x.cols, x.cols, 0);
            int status = callWs(Native.lib().TRMM, ptr, ad, upper ? 1 : 0, opA.code,
                    unit ? 1 : 0, xd, Native.doublePtr(arena, alpha), sideLeft ? 1 : 0,
                    (long) threads);
            Native.checkStatus("Trmm", status, 0);
        }
    }

    public synchronized void trsm(Matrix a, Matrix x, double alpha, boolean upper, Op opA,
                                  boolean unit, boolean sideLeft, int threads) {
        ensureOpen();
        requireDistinct("trsm", x, a);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment ad = Native.matrixDesc(arena, a.data, a.rows, a.cols, a.cols, 0);
            MemorySegment xd = Native.matrixDesc(arena, x.data, x.rows, x.cols, x.cols, 0);
            int status = callWs(Native.lib().TRSM, ptr, ad, upper ? 1 : 0, opA.code,
                    unit ? 1 : 0, xd, Native.doublePtr(arena, alpha), sideLeft ? 1 : 0,
                    (long) threads);
            Native.checkStatus("Trsm", status, 0);
        }
    }

    public synchronized double dot(double[] x, double[] y) {
        ensureOpen();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment xd = Native.vectorDesc(arena, allocArray(arena, x), x.length, 1);
            MemorySegment yd = Native.vectorDesc(arena, allocArray(arena, y), y.length, 1);
            MemorySegment out = arena.allocate(JAVA_DOUBLE);
            int status = Native.callInt(Native.lib().DOTU, xd, yd, out);
            Native.checkStatus("Dot", status, 0);
            return out.get(JAVA_DOUBLE, 0);
        }
    }

    public synchronized double dotc(double[] x, double[] y) {
        ensureOpen();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment xd = Native.vectorDesc(arena, allocArray(arena, x), x.length, 1);
            MemorySegment yd = Native.vectorDesc(arena, allocArray(arena, y), y.length, 1);
            MemorySegment out = arena.allocate(JAVA_DOUBLE);
            int status = Native.callInt(Native.lib().DOTC, xd, yd, out);
            Native.checkStatus("Dotc", status, 0);
            return out.get(JAVA_DOUBLE, 0);
        }
    }

    public synchronized double nrm2(double[] x) {
        ensureOpen();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment xd = Native.vectorDesc(arena, allocArray(arena, x), x.length, 1);
            MemorySegment out = arena.allocate(JAVA_DOUBLE);
            int status = Native.callInt(Native.lib().NRM2, xd, out);
            Native.checkStatus("Nrm2", status, 0);
            return out.get(JAVA_DOUBLE, 0);
        }
    }

    public synchronized double asum(double[] x) {
        ensureOpen();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment xd = Native.vectorDesc(arena, allocArray(arena, x), x.length, 1);
            MemorySegment out = arena.allocate(JAVA_DOUBLE);
            int status = Native.callInt(Native.lib().ASUM, xd, out);
            Native.checkStatus("Asum", status, 0);
            return out.get(JAVA_DOUBLE, 0);
        }
    }

    public synchronized int iamax(double[] x) {
        ensureOpen();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment xd = Native.vectorDesc(arena, allocArray(arena, x), x.length, 1);
            MemorySegment out = arena.allocate(JAVA_LONG);
            int status = Native.callInt(Native.lib().IAMAX, xd, out);
            Native.checkStatus("Iamax", status, 0);
            return (int) out.get(JAVA_LONG, 0);
        }
    }

    public synchronized void axpy(double alpha, double[] x, double[] y) {
        ensureOpen();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment xd = Native.vectorDesc(arena, allocArray(arena, x), x.length, 1);
            MemorySegment yseg = allocArray(arena, y);
            MemorySegment yd = Native.vectorDesc(arena, yseg, y.length, 1);
            int status = Native.callInt(Native.lib().AXPY, Native.doublePtr(arena, alpha), xd, yd);
            Native.checkStatus("Axpy", status, 0);
            double[] updated = readArray(yseg, y.length);
            System.arraycopy(updated, 0, y, 0, y.length);
        }
    }

    public synchronized void axpby(double alpha, double[] x, double beta, double[] y) {
        ensureOpen();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment xd = Native.vectorDesc(arena, allocArray(arena, x), x.length, 1);
            MemorySegment yseg = allocArray(arena, y);
            MemorySegment yd = Native.vectorDesc(arena, yseg, y.length, 1);
            int status = Native.callInt(Native.lib().AXPBY, Native.doublePtr(arena, alpha), xd,
                    Native.doublePtr(arena, beta), yd);
            Native.checkStatus("Axpby", status, 0);
            double[] updated = readArray(yseg, y.length);
            System.arraycopy(updated, 0, y, 0, y.length);
        }
    }

    public synchronized void scal(double alpha, double[] x) {
        ensureOpen();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment xseg = allocArray(arena, x);
            MemorySegment xd = Native.vectorDesc(arena, xseg, x.length, 1);
            int status = Native.callInt(Native.lib().SCAL, Native.doublePtr(arena, alpha), xd);
            Native.checkStatus("Scal", status, 0);
            double[] updated = readArray(xseg, x.length);
            System.arraycopy(updated, 0, x, 0, x.length);
        }
    }

    public synchronized void copy(double[] x, double[] y) {
        ensureOpen();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment xd = Native.vectorDesc(arena, allocArray(arena, x), x.length, 1);
            MemorySegment yseg = allocArray(arena, y);
            MemorySegment yd = Native.vectorDesc(arena, yseg, y.length, 1);
            int status = Native.callInt(Native.lib().COPY, xd, yd);
            Native.checkStatus("Copy", status, 0);
            System.arraycopy(readArray(yseg, y.length), 0, y, 0, y.length);
        }
    }

    public synchronized void swap(double[] x, double[] y) {
        ensureOpen();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment xseg = allocArray(arena, x);
            MemorySegment yseg = allocArray(arena, y);
            MemorySegment xd = Native.vectorDesc(arena, xseg, x.length, 1);
            MemorySegment yd = Native.vectorDesc(arena, yseg, y.length, 1);
            int status = Native.callInt(Native.lib().SWAP, xd, yd);
            Native.checkStatus("Swap", status, 0);
            System.arraycopy(readArray(xseg, x.length), 0, x, 0, x.length);
            System.arraycopy(readArray(yseg, y.length), 0, y, 0, y.length);
        }
    }

    public synchronized void rot(double[] x, double[] y, double c, double s) {
        ensureOpen();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment xseg = allocArray(arena, x);
            MemorySegment yseg = allocArray(arena, y);
            MemorySegment xd = Native.vectorDesc(arena, xseg, x.length, 1);
            MemorySegment yd = Native.vectorDesc(arena, yseg, y.length, 1);
            int status = Native.callInt(Native.lib().ROT, xd, yd,
                    Native.doublePtr(arena, c), Native.doublePtr(arena, s));
            Native.checkStatus("Rot", status, 0);
            System.arraycopy(readArray(xseg, x.length), 0, x, 0, x.length);
            System.arraycopy(readArray(yseg, y.length), 0, y, 0, y.length);
        }
    }

    public synchronized double[] rotg(double a, double b) {
        ensureOpen();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment ap = Native.doublePtr(arena, a);
            MemorySegment bp = Native.doublePtr(arena, b);
            MemorySegment cp = arena.allocate(JAVA_DOUBLE);
            MemorySegment sp = arena.allocate(JAVA_DOUBLE);
            int status = Native.callInt(Native.lib().ROTG, ap, bp, cp, sp);
            Native.checkStatus("Rotg", status, 0);
            return new double[] {ap.get(JAVA_DOUBLE, 0), cp.get(JAVA_DOUBLE, 0), sp.get(JAVA_DOUBLE, 0)};
        }
    }

    public synchronized void gemv(Matrix a, double[] x, double[] y, double alpha, double beta,
                                  Op opA) {
        ensureOpen();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment ad = Native.matrixDesc(arena, a.data, a.rows, a.cols, a.cols, 0);
            MemorySegment xd = Native.vectorDesc(arena, allocArray(arena, x), x.length, 1);
            MemorySegment yseg = allocArray(arena, y);
            MemorySegment yd = Native.vectorDesc(arena, yseg, y.length, 1);
            int status = Native.callInt(Native.lib().GEMV, ad, opA.code, xd, yd,
                    Native.doublePtr(arena, alpha), Native.doublePtr(arena, beta));
            Native.checkStatus("Gemv", status, 0);
            System.arraycopy(readArray(yseg, y.length), 0, y, 0, y.length);
        }
    }

    public synchronized void symv(Matrix a, double[] x, double[] y, double alpha, double beta,
                                  boolean upper) {
        ensureOpen();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment ad = Native.matrixDesc(arena, a.data, a.rows, a.cols, a.cols, 0);
            MemorySegment xd = Native.vectorDesc(arena, allocArray(arena, x), x.length, 1);
            MemorySegment yseg = allocArray(arena, y);
            MemorySegment yd = Native.vectorDesc(arena, yseg, y.length, 1);
            int status = Native.callInt(Native.lib().SYMV, ad, upper ? 1 : 0, 0, 0, xd, yd,
                    Native.doublePtr(arena, alpha), Native.doublePtr(arena, beta));
            Native.checkStatus("Symv", status, 0);
            System.arraycopy(readArray(yseg, y.length), 0, y, 0, y.length);
        }
    }

    public synchronized void trmv(Matrix a, double[] x, boolean upper, Op opA, boolean unit) {
        ensureOpen();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment ad = Native.matrixDesc(arena, a.data, a.rows, a.cols, a.cols, 0);
            MemorySegment xseg = allocArray(arena, x);
            MemorySegment xd = Native.vectorDesc(arena, xseg, x.length, 1);
            int status = Native.callInt(Native.lib().TRMV, ad, upper ? 1 : 0, opA.code,
                    unit ? 1 : 0, xd);
            Native.checkStatus("Trmv", status, 0);
            System.arraycopy(readArray(xseg, x.length), 0, x, 0, x.length);
        }
    }

    public synchronized void trsv(Matrix a, double[] x, boolean upper, Op opA, boolean unit) {
        ensureOpen();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment ad = Native.matrixDesc(arena, a.data, a.rows, a.cols, a.cols, 0);
            MemorySegment xseg = allocArray(arena, x);
            MemorySegment xd = Native.vectorDesc(arena, xseg, x.length, 1);
            int status = Native.callInt(Native.lib().TRSV, ad, upper ? 1 : 0, opA.code,
                    unit ? 1 : 0, xd);
            Native.checkStatus("Trsv", status, 0);
            System.arraycopy(readArray(xseg, x.length), 0, x, 0, x.length);
        }
    }

    public synchronized void ger(Matrix a, double[] x, double[] y, double alpha, boolean conjY) {
        ensureOpen();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment ad = Native.matrixDesc(arena, a.data, a.rows, a.cols, a.cols, 0);
            MemorySegment xd = Native.vectorDesc(arena, allocArray(arena, x), x.length, 1);
            MemorySegment yd = Native.vectorDesc(arena, allocArray(arena, y), y.length, 1);
            int status = Native.callInt(Native.lib().GER, ad, xd, yd,
                    Native.doublePtr(arena, alpha), conjY ? 1 : 0);
            Native.checkStatus("Ger", status, 0);
        }
    }

    public synchronized void syr(Matrix a, double[] x, double alpha, boolean upper) {
        ensureOpen();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment ad = Native.matrixDesc(arena, a.data, a.rows, a.cols, a.cols, 0);
            MemorySegment xd = Native.vectorDesc(arena, allocArray(arena, x), x.length, 1);
            int status = Native.callInt(Native.lib().SYR, ad, upper ? 1 : 0, 0, xd,
                    Native.doublePtr(arena, alpha));
            Native.checkStatus("Syr", status, 0);
        }
    }

    public synchronized void syr2(Matrix a, double[] x, double[] y, double alpha, boolean upper) {
        ensureOpen();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment ad = Native.matrixDesc(arena, a.data, a.rows, a.cols, a.cols, 0);
            MemorySegment xd = Native.vectorDesc(arena, allocArray(arena, x), x.length, 1);
            MemorySegment yd = Native.vectorDesc(arena, allocArray(arena, y), y.length, 1);
            int status = Native.callInt(Native.lib().SYR2, ad, upper ? 1 : 0, 0, xd, yd,
                    Native.doublePtr(arena, alpha));
            Native.checkStatus("Syr2", status, 0);
        }
    }

    // ------------------------------------------------------------------
    // Julia LinearAlgebra-style API and factorization constructors
    // ------------------------------------------------------------------

    public synchronized Matrix mul(Matrix a, Matrix b) {
        if (a.cols != b.rows) throw new JabrException(
                "Mul: inner dimensions do not match (" + a.rows + "x" + a.cols + " * "
                + b.rows + "x" + b.cols + ")", 2, 0);
        Matrix c = new Matrix(a.rows, b.cols);
        gemm(c, a, b, 1.0, 0.0, Op.N, Op.N, 1);
        return c;
    }

    public synchronized CholeskyFactor cholesky(Matrix a) {
        ensureOpen();
        if (a.rows != a.cols) throw new JabrException("Cholesky: input must be square", 2, 0);
        try (Arena arena = Arena.ofConfined()) {
            int n = a.rows;
            MemorySegment raw = colMajorBuffer(arena, n, n);
            MemorySegment ad = Native.matrixDesc(arena, a.data, a.rows, a.cols, a.cols, 0);
            MemorySegment ld = Native.matrixDesc(arena, raw, n, n, n, 1);
            MemorySegment info = Native.longPtr(arena, 0);
            int status = callWs(Native.lib().CHOLESKY, ptr, ad, ld, 1, 1, 1, 1L, info);
            long inf = info.get(JAVA_LONG, 0);
            Native.checkStatus("Cholesky", status, inf);
            return new CholeskyFactor(this, colMajorMatrix(raw, n, n, n), n, (int) inf);
        }
    }

    public synchronized LUFactor lu(Matrix a) { return lu(a, true); }

    /** LU factorization; with {@code check == false} a singular matrix is not an error. */
    public synchronized LUFactor lu(Matrix a, boolean check) {
        ensureOpen();
        try (Arena arena = Arena.ofConfined()) {
            int m = a.rows, n = a.cols, k = Math.min(m, n);
            MemorySegment raw = colMajorBuffer(arena, m, n);
            MemorySegment ad = Native.matrixDesc(arena, a.data, a.rows, a.cols, a.cols, 0);
            MemorySegment od = Native.matrixDesc(arena, raw, m, n, m, 1);
            MemorySegment piv = k == 0 ? MemorySegment.NULL : arena.allocate((long) k * 8L, 8);
            MemorySegment info = Native.longPtr(arena, 0);
            int status = callWs(Native.lib().LU, ptr, ad, od, piv, check ? 1 : 0, 1L, info);
            long inf = info.get(JAVA_LONG, 0);
            Native.checkStatus("LU", status, inf);
            int[] pivots = new int[k];
            for (int i = 0; i < k; ++i) {
                pivots[i] = (int) piv.get(JAVA_LONG, (long) i * 8L);
                if (pivots[i] < 0 || pivots[i] >= m) throw new JabrException("invalid LU pivot");
            }
            int[] p = new int[m];
            for (int i = 0; i < m; ++i) p[i] = i;
            for (int i = 0; i < k; ++i) {
                int q = pivots[i];
                int tmp = p[i]; p[i] = p[q]; p[q] = tmp;
            }
            return new LUFactor(this, colMajorMatrix(raw, m, n, m), pivots, p, m, n, (int) inf);
        }
    }

    public synchronized QRFactor qr(Matrix a) { return qr(a, false); }

    public synchronized QRFactor qr(Matrix a, boolean pivot) {
        ensureOpen();
        try (Arena arena = Arena.ofConfined()) {
            int m = a.rows, n = a.cols, k = Math.min(m, n);
            MemorySegment raw = colMajorBuffer(arena, m, n);
            MemorySegment ad = Native.matrixDesc(arena, a.data, a.rows, a.cols, a.cols, 0);
            MemorySegment od = Native.matrixDesc(arena, raw, m, n, m, 1);
            MemorySegment tau = k == 0 ? MemorySegment.NULL : arena.allocate((long) k * 8L, 8);
            MemorySegment piv = n == 0 ? MemorySegment.NULL : arena.allocate((long) n * 8L, 8);
            MemorySegment info = Native.longPtr(arena, 0);
            int status = callWs(Native.lib().QR, ptr, ad, od, tau, piv, pivot ? 1 : 0, 1L, info);
            long inf = info.get(JAVA_LONG, 0);
            Native.checkStatus("QR", status, inf);
            double[] tauArr = new double[k];
            for (int i = 0; i < k; ++i) tauArr[i] = tau.get(JAVA_DOUBLE, (long) i * 8L);
            int[] p = new int[n];
            for (int i = 0; i < n; ++i) p[i] = (int) piv.get(JAVA_LONG, (long) i * 8L);
            return new QRFactor(this, colMajorMatrix(raw, m, n, m), tauArr, p, m, n,
                    pivot, (int) inf);
        }
    }

    public synchronized LDLTFactor ldlt(Matrix a) { return ldlt(a, false); }

    public synchronized LDLTFactor ldlt(Matrix a, boolean unpivoted) {
        ensureOpen();
        if (a.rows != a.cols) throw new JabrException("LDLT: input must be square", 2, 0);
        try (Arena arena = Arena.ofConfined()) {
            int n = a.rows;
            MemorySegment lraw = colMajorBuffer(arena, n, n);
            MemorySegment draw = colMajorBuffer(arena, n, n);
            MemorySegment ad = Native.matrixDesc(arena, a.data, a.rows, a.cols, a.cols, 0);
            MemorySegment ld = Native.matrixDesc(arena, lraw, n, n, n, 1);
            MemorySegment dd = Native.matrixDesc(arena, draw, n, n, n, 1);
            MemorySegment perm = n == 0 ? MemorySegment.NULL : arena.allocate((long) n * 8L, 8);
            MemorySegment block2 = n == 0 ? MemorySegment.NULL : arena.allocate((long) n);
            MemorySegment info = Native.longPtr(arena, 0);
            int status = callWs(unpivoted ? Native.lib().LDLT_UNPIVOTED : Native.lib().LDLT,
                    ptr, ad, ld, dd, perm, block2, 1, 0, 1, 1L, info);
            long inf = info.get(JAVA_LONG, 0);
            Native.checkStatus("LDLT", status, inf);
            int[] p = new int[n];
            for (int i = 0; i < n; ++i) p[i] = (int) perm.get(JAVA_LONG, (long) i * 8L);
            boolean[] b2 = new boolean[n];
            for (int i = 0; i < n; ++i) b2[i] = block2.get(JAVA_BYTE, (long) i) != 0;
            return new LDLTFactor(this, colMajorMatrix(lraw, n, n, n),
                    colMajorMatrix(draw, n, n, n), p, b2, n, (int) inf);
        }
    }

    public synchronized LQFactor lq(Matrix a) {
        Matrix at = a.transpose();
        QRFactor qr = qr(at, false);
        return new LQFactor(this, a.rows, a.cols, qr);
    }

    // ------------------------------------------------------------------
    // Sparse direct factorizations
    // ------------------------------------------------------------------

    public synchronized SparseCholeskyFactor sparseCholesky(SparseMatrix a) {
        return sparseCholesky(a, true);
    }

    public synchronized SparseCholeskyFactor sparseCholesky(SparseMatrix a, boolean check) {
        ensureOpen();
        return new SparseCholeskyFactor(a, check);
    }

    public synchronized SparseLDLTFactor sparseLdlt(SparseMatrix a) {
        ensureOpen();
        return new SparseLDLTFactor(a);
    }

    public synchronized SparseLUFactor sparseLu(SparseMatrix a) {
        ensureOpen();
        return new SparseLUFactor(a);
    }

    public synchronized SparseQRFactor sparseQr(SparseMatrix a) {
        ensureOpen();
        return new SparseQRFactor(a);
    }

    // ------------------------------------------------------------------
    // Spectral decompositions
    // ------------------------------------------------------------------

    /** Symmetric eigendecomposition reading the upper triangle. */
    public synchronized SymEigenFactor eigenSym(Matrix a) { return eigenSym(a, false, true); }

    /** Symmetric eigendecomposition reading the lower triangle when {@code lower}. */
    public synchronized SymEigenFactor eigenSym(Matrix a, boolean lower) {
        return eigenSym(a, lower, true);
    }

    synchronized SymEigenFactor eigenSym(Matrix a, boolean lower, boolean vectors) {
        ensureOpen();
        if (a.rows != a.cols) throw new JabrException("Eigen: input must be square", 2, 0);
        try (Arena arena = Arena.ofConfined()) {
            int n = a.rows;
            MemorySegment ad = Native.matrixDesc(arena, a.data, a.rows, a.cols, a.cols, 0);
            MemorySegment w = n == 0 ? MemorySegment.NULL : arena.allocate((long) n * 8L, 8);
            MemorySegment vraw = vectors ? colMajorBuffer(arena, n, n) : MemorySegment.NULL;
            MemorySegment vd = vectors ? Native.matrixDesc(arena, vraw, n, n, n, 1)
                    : MemorySegment.NULL;
            MemorySegment info = Native.longPtr(arena, 0);
            int status = callWs(Native.lib().EIGEN_SYM, ptr, ad, w, vd, lower ? 0 : 1, 1, 1L,
                    info);
            Native.checkStatus("Eigen", status, info.get(JAVA_LONG, 0));
            return new SymEigenFactor(this, readArray(w, n),
                    vectors ? colMajorMatrix(vraw, n, n, n) : null);
        }
    }

    /** General eigendecomposition with complex eigenvalues and eigenvectors. */
    public synchronized EigenFactor eigen(Matrix a) { return eigen(a, true); }

    synchronized EigenFactor eigen(Matrix a, boolean vectors) {
        ensureOpen();
        if (a.rows != a.cols) throw new JabrException("Eigen: input must be square", 2, 0);
        try (Arena arena = Arena.ofConfined()) {
            int n = a.rows;
            MemorySegment ad = Native.matrixDesc(arena, a.data, a.rows, a.cols, a.cols, 0);
            // Complex (re, im) pairs.
            MemorySegment w = n == 0 ? MemorySegment.NULL : arena.allocate((long) n * 16L, 8);
            MemorySegment vraw = vectors && n > 0 ? arena.allocate((long) n * n * 16L, 8)
                    : MemorySegment.NULL;
            MemorySegment vd = vectors ? Native.matrixDesc(arena, vraw, n, n, n, 1)
                    : MemorySegment.NULL;
            MemorySegment info = Native.longPtr(arena, 0);
            int status = callWs(Native.lib().EIGEN_GENERAL, ptr, ad, w, vd, 1L, info);
            Native.checkStatus("Eigen", status, info.get(JAVA_LONG, 0));
            double[] wr = new double[n], wi = new double[n];
            for (int i = 0; i < n; ++i) {
                wr[i] = w.get(JAVA_DOUBLE, (long) i * 16L);
                wi[i] = w.get(JAVA_DOUBLE, (long) i * 16L + 8L);
            }
            Matrix vr = null, vi = null;
            if (vectors) {
                vr = new Matrix(n, n);
                vi = new Matrix(n, n);
                for (int j = 0; j < n; ++j)
                    for (int i = 0; i < n; ++i) {
                        long off = ((long) j * n + i) * 16L;
                        vr.set(i, j, vraw.get(JAVA_DOUBLE, off));
                        vi.set(i, j, vraw.get(JAVA_DOUBLE, off + 8L));
                    }
            }
            return new EigenFactor(wr, wi, vr, vi);
        }
    }

    /** Thin singular value decomposition. */
    public synchronized SVDFactor svd(Matrix a) { return svd(a, false, true); }

    /** Singular value decomposition; square U and Vt when {@code full}. */
    public synchronized SVDFactor svd(Matrix a, boolean full) { return svd(a, full, true); }

    synchronized SVDFactor svd(Matrix a, boolean full, boolean vectors) {
        ensureOpen();
        try (Arena arena = Arena.ofConfined()) {
            int m = a.rows, n = a.cols, k = Math.min(m, n);
            int ucols = full ? m : k, vrows = full ? n : k;
            MemorySegment ad = Native.matrixDesc(arena, a.data, a.rows, a.cols, a.cols, 0);
            MemorySegment s = k == 0 ? MemorySegment.NULL : arena.allocate((long) k * 8L, 8);
            MemorySegment uraw = vectors ? colMajorBuffer(arena, m, ucols) : MemorySegment.NULL;
            MemorySegment vraw = vectors ? colMajorBuffer(arena, vrows, n) : MemorySegment.NULL;
            MemorySegment ud = vectors ? Native.matrixDesc(arena, uraw, m, ucols, Math.max(1, m), 1)
                    : MemorySegment.NULL;
            MemorySegment vd = vectors
                    ? Native.matrixDesc(arena, vraw, vrows, n, Math.max(1, vrows), 1)
                    : MemorySegment.NULL;
            MemorySegment info = Native.longPtr(arena, 0);
            int status = callWs(Native.lib().SVD, ptr, ad, ud, s, vd, full ? 1 : 0, 1L, info);
            Native.checkStatus("SVD", status, info.get(JAVA_LONG, 0));
            return new SVDFactor(this, vectors ? colMajorMatrix(uraw, m, ucols, m) : null,
                    readArray(s, k), vectors ? colMajorMatrix(vraw, vrows, n, vrows) : null,
                    full);
        }
    }

    /** Real ascending eigenvalues of a symmetric matrix (upper triangle). */
    public synchronized double[] eigvalsSym(Matrix a) { return eigenSym(a, false, false).values(); }

    /** Real ascending eigenvalues of a symmetric matrix. */
    public synchronized double[] eigvalsSym(Matrix a, boolean lower) {
        return eigenSym(a, lower, false).values();
    }

    /** Complex eigenvalues as {@code {re, im}}. */
    public synchronized double[][] eigvals(Matrix a) {
        EigenFactor f = eigen(a, false);
        return new double[][] {f.valuesRe(), f.valuesIm()};
    }

    /** Singular values in descending order. */
    public synchronized double[] svdvals(Matrix a) { return svd(a, false, false).S(); }

    public synchronized Matrix solve(Matrix a, Matrix b) {
        if (a.rows != a.cols) throw new JabrException("Solve: matrix must be square", 2, 0);
        return lu(a).solve(b);
    }

    public synchronized double[] solve(Matrix a, double[] b) {
        if (a.rows != a.cols) throw new JabrException("Solve: matrix must be square", 2, 0);
        return lu(a).solve(b);
    }

    public synchronized Matrix inv(Matrix a) {
        if (a.rows != a.cols) throw new JabrException("Inv: matrix must be square", 2, 0);
        return lu(a).solve(Matrix.eye(a.rows));
    }

    public synchronized double det(Matrix a) {
        if (a.rows != a.cols) throw new JabrException("Det: matrix must be square", 2, 0);
        // A singular matrix has determinant zero (LinearAlgebra.det).
        return lu(a, false).det();
    }

    public synchronized void solveTriangular(Matrix a, Matrix b, boolean lower, Op op,
                                             boolean unit) {
        trsm(a, b, 1.0, !lower, op, unit, true, 1);
    }

    public synchronized double[] solveTriangular(Matrix a, double[] b, boolean lower, Op op,
                                                 boolean unit) {
        if (a.rows != a.cols) throw new JabrException("solveTriangular: matrix must be square", 2, 0);
        if (b.length != a.rows) throw new JabrException("solveTriangular: wrong length", 2, 0);
        Matrix work = new Matrix(a.rows, 1);
        for (int i = 0; i < a.rows; ++i) work.set(i, 0, b[i]);
        trsm(a, work, 1.0, !lower, op, unit, true, 1);
        double[] out = new double[a.rows];
        for (int i = 0; i < out.length; ++i) out[i] = work.get(i, 0);
        return out;
    }
}
