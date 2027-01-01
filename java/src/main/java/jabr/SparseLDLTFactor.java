package jabr;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import static java.lang.foreign.ValueLayout.*;

/**
 * Sparse LDL^T factorization of a symmetric CSC matrix. Only the lower triangle (diagonal
 * included) is read; strictly-upper entries are ignored.
 */
public final class SparseLDLTFactor extends SparseFactor {
    private record Created(MemorySegment handle, int info) {}

    public SparseLDLTFactor(SparseMatrix a) {
        this(create(a), a);
    }

    private SparseLDLTFactor(Created c, SparseMatrix a) {
        super(c.handle(), a.rows, a.cols, c.info(), "SparseLDLT");
    }

    private static Created create(SparseMatrix a) {
        if (a == null) throw new IllegalArgumentException("null sparse matrix");
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment desc = Native.sparseCsc(arena, a);
            MemorySegment out = arena.allocate(Native.ADDR);
            MemorySegment info = Native.longPtr(arena, 0);
            int status = Native.callInt(Native.lib().SPARSE_LDLT, desc, out, info);
            long inf = info.get(JAVA_LONG, 0);
            MemorySegment handle = out.get(Native.ADDR, 0);
            if (status != 0) {
                if (handle != null && handle.address() != 0) {
                    try { Native.callVoid(Native.lib().SPARSE_FREE, handle); } catch (RuntimeException ignored) {}
                }
                Native.checkStatus("SparseLDLT", status, inf);
            }
            if (handle == null || handle.address() == 0) {
                throw new JabrException("libjabr returned a null sparse LDLT factor");
            }
            return new Created(handle, (int) inf);
        }
    }
}
