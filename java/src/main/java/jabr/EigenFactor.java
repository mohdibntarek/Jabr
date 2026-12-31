package jabr;

/**
 * General eigendecomposition A = V * diag(w) * inv(V). Eigenvalues and eigenvectors are
 * complex and exposed as separate real and imaginary parts; conjugate pairs are adjacent with
 * the positive imaginary part first, and each eigenvector column has unit 2-norm.
 */
public final class EigenFactor {
    final double[] wr, wi;
    final Matrix vr, vi;

    EigenFactor(double[] wr, double[] wi, Matrix vr, Matrix vi) {
        this.wr = wr; this.wi = wi; this.vr = vr; this.vi = vi;
    }

    /** Real parts of the eigenvalues. */
    public double[] valuesRe() { return wr.clone(); }

    /** Imaginary parts of the eigenvalues. */
    public double[] valuesIm() { return wi.clone(); }

    /** Real parts of the eigenvectors (columns). */
    public Matrix vectorsRe() { requireVectors(); return vr.cloneMatrix(); }

    /** Imaginary parts of the eigenvectors (columns). */
    public Matrix vectorsIm() { requireVectors(); return vi.cloneMatrix(); }

    public boolean hermitian() { return false; }

    private void requireVectors() {
        if (vr == null) throw new JabrException("Eigen: eigenvectors were not computed");
    }

    /**
     * Rebuilds V * diag(w) * inv(V) in complex arithmetic and returns {@code {re, im}}. For a
     * real input the imaginary part is rounding error.
     */
    public Matrix[] reconstruct() {
        requireVectors();
        int n = wr.length;
        // Solve V^T X^T = (V diag(w))^T with partially pivoted Gaussian elimination.
        double[][] mr = new double[n][n], mi = new double[n][n];
        double[][] br = new double[n][n], bi = new double[n][n];
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                mr[i][j] = vr.get(j, i);
                mi[i][j] = vi.get(j, i);
                double ar = vr.get(j, i), ai = vi.get(j, i);
                br[i][j] = ar * wr[i] - ai * wi[i];
                bi[i][j] = ar * wi[i] + ai * wr[i];
            }
        for (int c = 0; c < n; ++c) {
            int p = c;
            for (int r = c + 1; r < n; ++r)
                if (Math.hypot(mr[r][c], mi[r][c]) > Math.hypot(mr[p][c], mi[p][c])) p = r;
            if (mr[p][c] == 0.0 && mi[p][c] == 0.0)
                throw new JabrException("Eigen.reconstruct: singular eigenvector matrix", 5, c + 1);
            double[] t;
            t = mr[c]; mr[c] = mr[p]; mr[p] = t;
            t = mi[c]; mi[c] = mi[p]; mi[p] = t;
            t = br[c]; br[c] = br[p]; br[p] = t;
            t = bi[c]; bi[c] = bi[p]; bi[p] = t;
            double den = mr[c][c] * mr[c][c] + mi[c][c] * mi[c][c];
            for (int r = c + 1; r < n; ++r) {
                double fr = (mr[r][c] * mr[c][c] + mi[r][c] * mi[c][c]) / den;
                double fi = (mi[r][c] * mr[c][c] - mr[r][c] * mi[c][c]) / den;
                for (int j = c; j < n; ++j) {
                    mr[r][j] -= fr * mr[c][j] - fi * mi[c][j];
                    mi[r][j] -= fr * mi[c][j] + fi * mr[c][j];
                }
                for (int j = 0; j < n; ++j) {
                    br[r][j] -= fr * br[c][j] - fi * bi[c][j];
                    bi[r][j] -= fr * bi[c][j] + fi * br[c][j];
                }
            }
        }
        for (int c = n - 1; c >= 0; --c) {
            for (int j = 0; j < n; ++j) {
                double sr = br[c][j], si = bi[c][j];
                for (int k = c + 1; k < n; ++k) {
                    sr -= mr[c][k] * br[k][j] - mi[c][k] * bi[k][j];
                    si -= mr[c][k] * bi[k][j] + mi[c][k] * br[k][j];
                }
                double den = mr[c][c] * mr[c][c] + mi[c][c] * mi[c][c];
                br[c][j] = (sr * mr[c][c] + si * mi[c][c]) / den;
                bi[c][j] = (si * mr[c][c] - sr * mi[c][c]) / den;
            }
        }
        Matrix xr = new Matrix(n, n), xi = new Matrix(n, n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                xr.set(i, j, br[j][i]);
                xi.set(i, j, bi[j][i]);
            }
        return new Matrix[] {xr, xi};
    }
}
