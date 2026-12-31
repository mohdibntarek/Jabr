package jabr;

/**
 * Singular value decomposition A = U * diag(S) * Vt with descending singular values. The thin
 * form has k = min(m, n) columns in U and rows in Vt; the full form makes both square.
 */
public final class SVDFactor {
    final Workspace ws;
    final Matrix u, vt;
    final double[] s;
    final boolean full;

    SVDFactor(Workspace ws, Matrix u, double[] s, Matrix vt, boolean full) {
        this.ws = ws; this.u = u; this.s = s; this.vt = vt; this.full = full;
    }

    public Matrix U() { requireVectors(); return u.cloneMatrix(); }

    /** Singular values in descending order. */
    public double[] S() { return s.clone(); }

    public Matrix Vt() { requireVectors(); return vt.cloneMatrix(); }

    /** Right singular vectors (Vt transposed). */
    public Matrix V() { requireVectors(); return vt.transpose(); }

    public boolean full() { return full; }

    private void requireVectors() {
        if (u == null) throw new JabrException("SVD: singular vectors were not computed");
    }

    /** Rebuilds U[:, :k] * diag(S) * Vt[:k, :]. */
    public Matrix reconstruct() {
        requireVectors();
        int k = s.length;
        Matrix us = new Matrix(u.rows, k);
        for (int i = 0; i < u.rows; ++i)
            for (int j = 0; j < k; ++j) us.set(i, j, u.get(i, j) * s[j]);
        Matrix vk = new Matrix(k, vt.cols);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < vt.cols; ++j) vk.set(i, j, vt.get(i, j));
        return ws.openOrDefault().mul(us, vk);
    }
}
