package jabr;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import static java.lang.foreign.ValueLayout.*;

/**
 * Sparse Cholesky factorization of a symmetric positive definite CSC matrix. Only the lower
 * triangle (diagonal included) is read; strictly-upper entries are ignored.
 */
public final class SparseCholeskyFactor extends SparseFactor {
    private record Created(MemorySegment handle, int info) {}

    public SparseCholeskyFactor(SparseMatrix a) { this(a, true); }

    public SparseCholeskyFactor(SparseMatrix a, boolean check) {
        this(create(a, check), a);
    }

    private SparseCholeskyFactor(Created c, SparseMatrix a) {
        super(c.handle(), a.rows, a.cols, c.info(), "SparseCholesky");
    }

    private static Created create(SparseMatrix a, boolean check) {
        if (a == null) throw new IllegalArgumentException("null sparse matrix");
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment desc = Native.sparseCsc(arena, a);
            MemorySegment out = arena.allocate(Native.ADDR);
            MemorySegment info = Native.longPtr(arena, 0);
            int status = Native.callInt(Native.lib().SPARSE_CHOLESKY, desc, check ? 1 : 0, out, info);
            long inf = info.get(JAVA_LONG, 0);
            MemorySegment handle = out.get(Native.ADDR, 0);
            if (status != 0) {
                if (handle != null && handle.address() != 0) {
                    try { Native.callVoid(Native.lib().SPARSE_FREE, handle); } catch (RuntimeException ignored) {}
                }
                Native.checkStatus("SparseCholesky", status, inf);
            }
            if (handle == null || handle.address() == 0) {
                throw new JabrException("libjabr returned a null sparse Cholesky factor");
            }
            return new Created(handle, (int) inf);
        }
    }
}
