package jabr;

/** Symmetric eigendecomposition A = V * diag(values) * V^T with ascending values. */
public final class SymEigenFactor {
    final double[] values;
    final Matrix vectors;

    SymEigenFactor(Workspace ws, double[] values, Matrix vectors) {
        this.values = values; this.vectors = vectors;
    }

    /** Real eigenvalues in ascending order. */
    public double[] values() { return values.clone(); }

    /** Orthonormal eigenvectors; column j pairs with values()[j]. */
    public Matrix vectors() {
        if (vectors == null) throw new JabrException("Eigen: eigenvectors were not computed");
        return vectors.cloneMatrix();
    }

    public boolean hermitian() { return true; }

    /** Rebuilds V * diag(values) * V^T on the calling thread's default workspace (works after the producing workspace closed). */
    public Matrix reconstruct() {
        Matrix v = vectors();
        Matrix vd = v.cloneMatrix();
        for (int i = 0; i < vd.rows; ++i)
            for (int j = 0; j < vd.cols; ++j) vd.set(i, j, vd.get(i, j) * values[j]);
        return Workspace.defaultWorkspace().mul(vd, v.transpose());
    }
}
