package jabr;

/** Symmetric eigendecomposition A = V * diag(values) * V^T with ascending values. */
public final class SymEigenFactor {
    final Workspace ws;
    final double[] values;
    final Matrix vectors;

    SymEigenFactor(Workspace ws, double[] values, Matrix vectors) {
        this.ws = ws; this.values = values; this.vectors = vectors;
    }

    /** Real eigenvalues in ascending order. */
    public double[] values() { return values.clone(); }

    /** Orthonormal eigenvectors; column j pairs with values()[j]. */
    public Matrix vectors() {
        if (vectors == null) throw new JabrException("Eigen: eigenvectors were not computed");
        return vectors.cloneMatrix();
    }

    public boolean hermitian() { return true; }

    /** Rebuilds V * diag(values) * V^T. */
    public Matrix reconstruct() {
        Matrix v = vectors();
        Matrix vd = v.cloneMatrix();
        for (int i = 0; i < vd.rows; ++i)
            for (int j = 0; j < vd.cols; ++j) vd.set(i, j, vd.get(i, j) * values[j]);
        return ws.openOrDefault().mul(vd, v.transpose());
    }
}
