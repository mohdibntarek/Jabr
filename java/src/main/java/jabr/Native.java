package jabr;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.AddressLayout;
import java.lang.invoke.MethodHandle;
import java.lang.ref.Reference;
import java.nio.file.Path;
import static java.lang.foreign.ValueLayout.*;

/** FFM bindings to the f64 functions of libjabr's C ABI. */
final class Native {
    static final Linker LINKER = Linker.nativeLinker();
    static final AddressLayout ADDR = ADDRESS;
    /**
     * The loaded library and its function handles. Loaded lazily by
     * {@link #lib()}: a failure is a {@link JabrException} and the next call
     * tries again (e.g. after a rebuild), unlike a static initializer, whose
     * failure would turn every later use into NoClassDefFoundError.
     */
    static final class Lib {
        final String PATH;
        final SymbolLookup LOOKUP;
        final MethodHandle VERSION;
        final MethodHandle HAS_TYPE;
        final MethodHandle STATUS_STRING;
        final MethodHandle SCALAR_SIZE;
        final MethodHandle SCALAR_ALIGN;
        final MethodHandle WS_CREATE;
        final MethodHandle WS_DESTROY;
        final MethodHandle WS_MAX_THREADS;
        final MethodHandle GEMM;
        final MethodHandle RANKK;
        final MethodHandle SYMM;
        final MethodHandle TRMM;
        final MethodHandle TRSM;
        final MethodHandle GEMMT;
        final MethodHandle DOTU;
        final MethodHandle DOTC;
        final MethodHandle NRM2;
        final MethodHandle ASUM;
        final MethodHandle IAMAX;
        final MethodHandle AXPY;
        final MethodHandle AXPBY;
        final MethodHandle SCAL;
        final MethodHandle COPY;
        final MethodHandle SWAP;
        final MethodHandle ROT;
        final MethodHandle ROTG;
        final MethodHandle GEMV;
        final MethodHandle SYMV;
        final MethodHandle TRMV;
        final MethodHandle TRSV;
        final MethodHandle GER;
        final MethodHandle SYR;
        final MethodHandle SYR2;
        final MethodHandle CHOLESKY;
        final MethodHandle LU;
        final MethodHandle QR;
        final MethodHandle LDLT;
        final MethodHandle LDLT_UNPIVOTED;
        final MethodHandle EIGEN_SYM;
        final MethodHandle EIGEN_GENERAL;
        final MethodHandle SVD;
        final MethodHandle SPARSE_CHOLESKY;
        final MethodHandle SPARSE_LDLT;
        final MethodHandle SPARSE_LU;
        final MethodHandle SPARSE_QR;
        final MethodHandle SPARSE_SOLVE;
        final MethodHandle SPARSE_FREE;

        Lib() {
            String path;
            try {
                path = Loader.ensureLibrary();
            } catch (JabrException e) {
                throw e;
            } catch (RuntimeException e) {
                // e.g. an InvalidPathException from a malformed JABR_LIB.
                throw new JabrException("could not find or build libjabr: " + e.getMessage(), e);
            }
            PATH = path;
            // A shared arena, so a library that fails the checks below (wrong
            // ABI, missing symbols) is unloaded rather than kept for the
            // process lifetime; a loaded library keeps it open for good.
            Arena arena = Arena.ofShared();
            try {
                LOOKUP = SymbolLookup.libraryLookup(Path.of(PATH), arena);
                VERSION = bind("jabr_version", FunctionDescriptor.of(JAVA_INT));
                int v = (Integer) VERSION.invokeWithArguments();
                if (v != 4) {
                    throw new JabrException(PATH + " has ABI version " + v + "; expected 4");
                }
                HAS_TYPE = bind("jabr_has_type", FunctionDescriptor.of(JAVA_INT, ADDR));
                STATUS_STRING = bind("jabr_status_string", FunctionDescriptor.of(ADDR, JAVA_INT));
                SCALAR_SIZE = bind("jabr_scalar_size", FunctionDescriptor.of(JAVA_LONG, ADDR));
                SCALAR_ALIGN = bind("jabr_scalar_align", FunctionDescriptor.of(JAVA_LONG, ADDR));

                WS_CREATE = bind("jabr_f64_workspace_create",
                        FunctionDescriptor.of(JAVA_INT, JAVA_LONG, ADDR));
                WS_DESTROY = bind("jabr_f64_workspace_destroy",
                        FunctionDescriptor.ofVoid(ADDR));
                WS_MAX_THREADS = bind("jabr_f64_workspace_max_threads",
                        FunctionDescriptor.of(JAVA_LONG, ADDR));

                GEMM = bind("jabr_f64_gemm", FunctionDescriptor.of(JAVA_INT,
                        ADDR, ADDR, ADDR, JAVA_INT, ADDR, JAVA_INT, ADDR, ADDR, JAVA_LONG));
                RANKK = bind("jabr_f64_rankk", FunctionDescriptor.of(JAVA_INT,
                        ADDR, ADDR, JAVA_INT, JAVA_INT, ADDR, JAVA_INT, ADDR, JAVA_INT,
                        ADDR, ADDR, JAVA_LONG));
                SYMM = bind("jabr_f64_symm", FunctionDescriptor.of(JAVA_INT,
                        ADDR, ADDR, ADDR, JAVA_INT, JAVA_INT, JAVA_INT, ADDR, JAVA_INT,
                        ADDR, ADDR, JAVA_INT, JAVA_LONG));
                TRMM = bind("jabr_f64_trmm", FunctionDescriptor.of(JAVA_INT,
                        ADDR, ADDR, JAVA_INT, JAVA_INT, JAVA_INT, ADDR, ADDR, JAVA_INT,
                        JAVA_LONG));
                TRSM = bind("jabr_f64_trsm", FunctionDescriptor.of(JAVA_INT,
                        ADDR, ADDR, JAVA_INT, JAVA_INT, JAVA_INT, ADDR, ADDR, JAVA_INT,
                        JAVA_LONG));
                GEMMT = bind("jabr_f64_gemmt", FunctionDescriptor.of(JAVA_INT,
                        ADDR, ADDR, JAVA_INT, ADDR, JAVA_INT, ADDR, JAVA_INT, ADDR, ADDR,
                        JAVA_LONG));

                DOTU = bind("jabr_f64_dotu", FunctionDescriptor.of(JAVA_INT, ADDR, ADDR, ADDR));
                DOTC = bind("jabr_f64_dotc", FunctionDescriptor.of(JAVA_INT, ADDR, ADDR, ADDR));
                NRM2 = bind("jabr_f64_nrm2", FunctionDescriptor.of(JAVA_INT, ADDR, ADDR));
                ASUM = bind("jabr_f64_asum", FunctionDescriptor.of(JAVA_INT, ADDR, ADDR));
                IAMAX = bind("jabr_f64_iamax", FunctionDescriptor.of(JAVA_INT, ADDR, ADDR));
                AXPY = bind("jabr_f64_axpy", FunctionDescriptor.of(JAVA_INT, ADDR, ADDR, ADDR));
                AXPBY = bind("jabr_f64_axpby", FunctionDescriptor.of(JAVA_INT,
                        ADDR, ADDR, ADDR, ADDR));
                SCAL = bind("jabr_f64_scal", FunctionDescriptor.of(JAVA_INT, ADDR, ADDR));
                COPY = bind("jabr_f64_copy", FunctionDescriptor.of(JAVA_INT, ADDR, ADDR));
                SWAP = bind("jabr_f64_swap", FunctionDescriptor.of(JAVA_INT, ADDR, ADDR));
                ROT = bind("jabr_f64_rot", FunctionDescriptor.of(JAVA_INT,
                        ADDR, ADDR, ADDR, ADDR));
                ROTG = bind("jabr_f64_rotg", FunctionDescriptor.of(JAVA_INT,
                        ADDR, ADDR, ADDR, ADDR));

                GEMV = bind("jabr_f64_gemv", FunctionDescriptor.of(JAVA_INT,
                        ADDR, JAVA_INT, ADDR, ADDR, ADDR, ADDR));
                SYMV = bind("jabr_f64_symv", FunctionDescriptor.of(JAVA_INT,
                        ADDR, JAVA_INT, JAVA_INT, JAVA_INT, ADDR, ADDR, ADDR, ADDR));
                TRMV = bind("jabr_f64_trmv", FunctionDescriptor.of(JAVA_INT,
                        ADDR, JAVA_INT, JAVA_INT, JAVA_INT, ADDR));
                TRSV = bind("jabr_f64_trsv", FunctionDescriptor.of(JAVA_INT,
                        ADDR, JAVA_INT, JAVA_INT, JAVA_INT, ADDR));
                GER = bind("jabr_f64_ger", FunctionDescriptor.of(JAVA_INT,
                        ADDR, ADDR, ADDR, ADDR, JAVA_INT));
                SYR = bind("jabr_f64_syr", FunctionDescriptor.of(JAVA_INT,
                        ADDR, JAVA_INT, JAVA_INT, ADDR, ADDR));
                SYR2 = bind("jabr_f64_syr2", FunctionDescriptor.of(JAVA_INT,
                        ADDR, JAVA_INT, JAVA_INT, ADDR, ADDR, ADDR));

                CHOLESKY = bind("jabr_f64_cholesky_factor", FunctionDescriptor.of(JAVA_INT,
                        ADDR, ADDR, ADDR, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_LONG, ADDR));
                LU = bind("jabr_f64_lu_factor_0b", FunctionDescriptor.of(JAVA_INT,
                        ADDR, ADDR, ADDR, ADDR, JAVA_INT, JAVA_LONG, ADDR));
                QR = bind("jabr_f64_qr_factor_0b", FunctionDescriptor.of(JAVA_INT,
                        ADDR, ADDR, ADDR, ADDR, ADDR, JAVA_INT, JAVA_LONG, ADDR));
                LDLT = bind("jabr_f64_ldlt_factor_0b", FunctionDescriptor.of(JAVA_INT,
                        ADDR, ADDR, ADDR, ADDR, ADDR, ADDR, JAVA_INT, JAVA_INT, JAVA_INT,
                        JAVA_LONG, ADDR));
                LDLT_UNPIVOTED = bind("jabr_f64_ldlt_unpivoted_factor_0b",
                        FunctionDescriptor.of(JAVA_INT,
                        ADDR, ADDR, ADDR, ADDR, ADDR, ADDR, JAVA_INT, JAVA_INT, JAVA_INT,
                        JAVA_LONG, ADDR));
                EIGEN_SYM = bind("jabr_f64_eigen_sym", FunctionDescriptor.of(JAVA_INT,
                        ADDR, ADDR, ADDR, ADDR, JAVA_INT, JAVA_INT, JAVA_LONG, ADDR));
                EIGEN_GENERAL = bind("jabr_f64_eigen_general", FunctionDescriptor.of(JAVA_INT,
                        ADDR, ADDR, ADDR, ADDR, JAVA_LONG, ADDR));
                SVD = bind("jabr_f64_svd_factor", FunctionDescriptor.of(JAVA_INT,
                        ADDR, ADDR, ADDR, ADDR, ADDR, JAVA_INT, JAVA_LONG, ADDR));
                SPARSE_CHOLESKY = bind("jabr_f64_sparse_cholesky_factor",
                        FunctionDescriptor.of(JAVA_INT, ADDR, JAVA_INT, ADDR, ADDR));
                SPARSE_LDLT = bind("jabr_f64_sparse_ldlt_factor",
                        FunctionDescriptor.of(JAVA_INT, ADDR, ADDR, ADDR));
                SPARSE_LU = bind("jabr_f64_sparse_lu_factor",
                        FunctionDescriptor.of(JAVA_INT, ADDR, ADDR, ADDR));
                SPARSE_QR = bind("jabr_f64_sparse_qr_factor",
                        FunctionDescriptor.of(JAVA_INT, ADDR, ADDR, ADDR));
                SPARSE_SOLVE = bind("jabr_f64_sparse_factor_solve",
                        FunctionDescriptor.of(JAVA_INT, ADDR, ADDR, ADDR));
                SPARSE_FREE = bind("jabr_f64_sparse_factor_free",
                        FunctionDescriptor.ofVoid(ADDR));
            } catch (JabrException e) {
                arena.close();
                throw e;
            } catch (Throwable t) {
                arena.close();
                throw new JabrException("could not load libjabr from " + PATH + ": " + t, t);
            }
        }

        private MethodHandle bind(String name, FunctionDescriptor fd) {
            MemorySegment symbol = LOOKUP.find(name).orElseThrow(
                    () -> new JabrException("symbol " + name + " is missing from " + PATH));
            return LINKER.downcallHandle(symbol, fd);
        }
    }

    private static volatile Lib lib;

    /**
     * The loaded library, loading it on first use (retried after a failure). Only the first load
     * takes the lock, so concurrent calls do not contend afterwards.
     */
    static Lib lib() {
        Lib l = lib;
        if (l != null) return l;
        synchronized (Native.class) {
            if (lib == null) lib = new Lib();
            return lib;
        }
    }

    private Native() {}

    static Object call(MethodHandle h, Object... args) {
        try {
            return h.invokeWithArguments(args);
        } catch (JabrException e) {
            throw e;
        } catch (Throwable t) {
            throw new JabrException("native call failed: " + t, t);
        }
    }

    static int callInt(MethodHandle h, Object... args) {
        return (Integer) call(h, args);
    }

    static long callLong(MethodHandle h, Object... args) {
        return (Long) call(h, args);
    }

    static void callVoid(MethodHandle h, Object... args) {
        call(h, args);
    }

    static void checkStatus(String op, int status, long info) {
        if (status != 0) {
            // For JABR_NO_CONVERGENCE (7) info is not a pivot.
            String where = status == 7
                    ? (info != 0 ? " (no convergence, info " + info + ")" : " (no convergence)")
                    : (info != 0 ? " at pivot " + info : "");
            throw new JabrException("jabr." + op + ": status " + status + where, status, info);
        }
    }

    // A descriptor stores only the data's address, and the linker keeps alive
    // only segments passed directly as arguments. A matrix's data lives in an
    // automatic arena, so GC could free it mid-call once the Matrix is unused.
    // Tie the data to the call's arena: its cleanup action references the
    // segment, and the arena stays reachable until it is closed after the call.
    private static void keepAlive(Arena arena, MemorySegment data) {
        if (data != null && data.scope() != arena.scope()) {
            MemorySegment.NULL.reinterpret(arena, s -> Reference.reachabilityFence(data));
        }
    }

    static MemorySegment matrixDesc(Arena arena, MemorySegment data, int rows, int cols,
                                    int ld, int layout) {
        keepAlive(arena, data);
        MemorySegment desc = arena.allocate(40, 8);
        desc.set(ADDR, 0, data == null ? MemorySegment.NULL : data);
        desc.set(JAVA_LONG, 8, (long) rows);
        desc.set(JAVA_LONG, 16, (long) cols);
        desc.set(JAVA_LONG, 24, (long) ld);
        desc.set(JAVA_INT, 32, layout);
        return desc;
    }

    static MemorySegment vectorDesc(Arena arena, MemorySegment data, long len, long inc) {
        keepAlive(arena, data);
        MemorySegment desc = arena.allocate(24, 8);
        desc.set(ADDR, 0, data == null ? MemorySegment.NULL : data);
        desc.set(JAVA_LONG, 8, len);
        desc.set(JAVA_LONG, 16, inc);
        return desc;
    }

    static MemorySegment doublePtr(Arena arena, double v) {
        MemorySegment p = arena.allocate(JAVA_DOUBLE);
        p.set(JAVA_DOUBLE, 0, v);
        return p;
    }

    static MemorySegment longPtr(Arena arena, long v) {
        MemorySegment p = arena.allocate(JAVA_LONG);
        p.set(JAVA_LONG, 0, v);
        return p;
    }

    /** Builds a temporary 0-based CSC descriptor borrowing the matrix's native segments. */
    static MemorySegment sparseCsc(Arena arena, SparseMatrix a) {
        // The descriptor stores raw addresses, which bypass the FFM liveness
        // and thread checks: a segment whose arena was closed after the matrix
        // was built would be read after free, so check both explicitly.
        for (MemorySegment s : new MemorySegment[] {a.colptrSeg, a.rowvalSeg, a.valuesSeg}) {
            if (!s.scope().isAlive()) {
                throw new IllegalStateException(
                        "SparseMatrix segment's arena is closed; keep it open while the matrix is used");
            }
            if (!s.isAccessibleBy(Thread.currentThread())) {
                throw new WrongThreadException(
                        "SparseMatrix segment belongs to a confined arena of another thread");
            }
        }
        int nnz = a.nnz();
        MemorySegment data = MemorySegment.NULL;
        MemorySegment rowval = MemorySegment.NULL;
        // The matrix's native segments are read in place (zero copy).
        MemorySegment colptr = a.colptrSeg;
        if (nnz != 0) {
            data = a.valuesSeg;
            rowval = a.rowvalSeg;
        }
        keepAlive(arena, data);
        keepAlive(arena, colptr);
        keepAlive(arena, rowval);
        MemorySegment desc = arena.allocate(48, 8);
        desc.set(ADDR, 0, data);
        desc.set(ADDR, 8, colptr);
        desc.set(ADDR, 16, rowval);
        desc.set(JAVA_LONG, 24, (long) a.rows);
        desc.set(JAVA_LONG, 32, (long) a.cols);
        desc.set(JAVA_LONG, 40, (long) nnz);
        return desc;
    }
}
