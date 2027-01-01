package jabr;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import static java.lang.foreign.ValueLayout.*;

/** Sparse Householder QR factorization of a tall or square CSC matrix. */
public final class SparseQRFactor extends SparseFactor {
    private record Created(MemorySegment handle, int info) {}

    public SparseQRFactor(SparseMatrix a) {
        this(create(a), a);
    }

    private SparseQRFactor(Created c, SparseMatrix a) {
        super(c.handle(), a.rows, a.cols, c.info(), "SparseQR");
    }

    private static Created create(SparseMatrix a) {
        if (a == null) throw new IllegalArgumentException("null sparse matrix");
        if (a.rows < a.cols) {
            throw new JabrException("SparseQR: input must have rows >= cols", 2, 0);
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment desc = Native.sparseCsc(arena, a);
            MemorySegment out = arena.allocate(Native.ADDR);
            MemorySegment info = Native.longPtr(arena, 0);
            int status = Native.callInt(Native.lib().SPARSE_QR, desc, out, info);
            long inf = info.get(JAVA_LONG, 0);
            MemorySegment handle = out.get(Native.ADDR, 0);
            if (status != 0) {
                if (handle != null && handle.address() != 0) {
                    try { Native.callVoid(Native.lib().SPARSE_FREE, handle); } catch (RuntimeException ignored) {}
                }
                Native.checkStatus("SparseQR", status, inf);
            }
            if (handle == null || handle.address() == 0) {
                throw new JabrException("libjabr returned a null sparse QR factor");
            }
            return new Created(handle, (int) inf);
        }
    }
}
