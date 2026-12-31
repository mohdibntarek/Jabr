package jabr;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.AddressLayout;
import java.lang.invoke.MethodHandle;
import java.nio.file.Path;
import static java.lang.foreign.ValueLayout.*;

/** FFM bindings to the f64 functions of libjabr's C ABI. */
final class Native {
    static final Linker LINKER = Linker.nativeLinker();
    static final AddressLayout ADDR = ADDRESS;
    static final String PATH;
    static final SymbolLookup LOOKUP;

    static final MethodHandle VERSION;
    static final MethodHandle HAS_TYPE;
    static final MethodHandle STATUS_STRING;
    static final MethodHandle SCALAR_SIZE;
    static final MethodHandle SCALAR_ALIGN;
    static final MethodHandle WS_CREATE;
    static final MethodHandle WS_DESTROY;
    static final MethodHandle WS_MAX_THREADS;
    static final MethodHandle GEMM;
    static final MethodHandle RANKK;
    static final MethodHandle SYMM;
    static final MethodHandle TRMM;
    static final MethodHandle TRSM;
    static final MethodHandle GEMMT;
    static final MethodHandle DOTU;
    static final MethodHandle DOTC;
    static final MethodHandle NRM2;
    static final MethodHandle ASUM;
    static final MethodHandle IAMAX;
    static final MethodHandle AXPY;
    static final MethodHandle AXPBY;
    static final MethodHandle SCAL;
    static final MethodHandle COPY;
    static final MethodHandle SWAP;
    static final MethodHandle ROT;
    static final MethodHandle ROTG;
    static final MethodHandle GEMV;
    static final MethodHandle SYMV;
    static final MethodHandle TRMV;
    static final MethodHandle TRSV;
    static final MethodHandle GER;
    static final MethodHandle SYR;
    static final MethodHandle SYR2;
    static final MethodHandle CHOLESKY;
    static final MethodHandle LU;
    static final MethodHandle QR;
    static final MethodHandle EIGEN_SYM;
    static final MethodHandle EIGEN_GENERAL;
    static final MethodHandle SVD;
    static final MethodHandle LDLT;
    static final MethodHandle LDLT_UNPIVOTED;

    static {
        PATH = Loader.ensureLibrary();
        try {
            LOOKUP = SymbolLookup.libraryLookup(Path.of(PATH), Arena.global());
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
        } catch (JabrException e) {
            throw e;
        } catch (Throwable t) {
            throw new ExceptionInInitializerError(t);
        }
    }

    private Native() {}

    private static MethodHandle bind(String name, FunctionDescriptor fd) {
        MemorySegment symbol = LOOKUP.find(name).orElseThrow(
                () -> new JabrException("symbol " + name + " is missing from " + PATH));
        return LINKER.downcallHandle(symbol, fd);
    }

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

    static MemorySegment matrixDesc(Arena arena, MemorySegment data, int rows, int cols,
                                    int ld, int layout) {
        MemorySegment desc = arena.allocate(40, 8);
        desc.set(ADDR, 0, data == null ? MemorySegment.NULL : data);
        desc.set(JAVA_LONG, 8, (long) rows);
        desc.set(JAVA_LONG, 16, (long) cols);
        desc.set(JAVA_LONG, 24, (long) ld);
        desc.set(JAVA_INT, 32, layout);
        return desc;
    }

    static MemorySegment vectorDesc(Arena arena, MemorySegment data, long len, long inc) {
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
}
