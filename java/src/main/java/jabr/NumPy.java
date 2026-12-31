package jabr;

/** NumPy-style static API for double-precision matrices. */
public final class NumPy {
    private NumPy() {}

    public static Matrix zeros(int rows, int cols) { return Matrix.zeros(rows, cols); }
    public static Matrix ones(int rows, int cols) { return Matrix.ones(rows, cols); }
    public static Matrix eye(int n) { return Matrix.eye(n); }
    public static Matrix array(double[][] values) { return Matrix.array(values); }

    public static Matrix matmul(Matrix a, Matrix b) { return Workspace.defaultWorkspace().mul(a, b); }

    public static double[] matmul(Matrix a, double[] x) {
        double[] y = new double[a.rows];
        Workspace.defaultWorkspace().gemv(a, x, y, 1.0, 0.0, Op.N);
        return y;
    }

    public static Matrix dot(Matrix a, Matrix b) { return matmul(a, b); }
    public static double dot(double[] x, double[] y) { return Workspace.defaultWorkspace().dot(x, y); }
    public static double vdot(double[] x, double[] y) { return Workspace.defaultWorkspace().dotc(x, y); }

    public static Matrix outer(double[] x, double[] y) {
        Matrix out = new Matrix(x.length, y.length);
        for (int i = 0; i < x.length; ++i)
            for (int j = 0; j < y.length; ++j) out.set(i, j, x[i] * y[j]);
        return out;
    }

    public static double norm(double[] x) { return Workspace.defaultWorkspace().nrm2(x); }

    public static double norm(Matrix a) {
        double[] flat = a.toFlat();
        return Workspace.defaultWorkspace().nrm2(flat);
    }

    public static double trace(Matrix a) {
        if (a.rows != a.cols) throw new JabrException("Trace: matrix must be square", 2, 0);
        double s = 0.0;
        for (int i = 0; i < a.rows; ++i) s += a.get(i, i);
        return s;
    }

    public static Matrix solve(Matrix a, Matrix b) { return Workspace.defaultWorkspace().solve(a, b); }
    public static double[] solve(Matrix a, double[] b) { return Workspace.defaultWorkspace().solve(a, b); }
    public static Matrix inv(Matrix a) { return Workspace.defaultWorkspace().inv(a); }
    public static double det(Matrix a) { return Workspace.defaultWorkspace().det(a); }

    public static double[] slogdet(Matrix a) {
        if (a.rows != a.cols) throw new JabrException("slogdet: matrix must be square", 2, 0);
        Workspace ws = Workspace.defaultWorkspace();
        // No singularity check: the LU runs past a zero pivot, so every pivot
        // is inspected and a NaN pivot wins over a zero one (as in Julia).
        LUFactor f = ws.lu(a, false);
        double sign = 1.0;
        double logabs = 0.0;
        boolean zero = false;
        for (int i = 0; i < a.rows; ++i) {
            double d = f.data.get(i, i);
            // A NaN pivot (NaN input) has an undefined sign and log-determinant.
            if (Double.isNaN(d)) return new double[] {Double.NaN, Double.NaN};
            double ad = Math.abs(d);
            if (ad == 0.0) {
                zero = true;
                continue;
            }
            logabs += Math.log(ad);
            sign *= d >= 0 ? 1.0 : -1.0;
        }
        // A zero pivot with an infinite one is NaN too (-Inf + Inf, as in Julia).
        if (zero && logabs == Double.POSITIVE_INFINITY) return new double[] {Double.NaN, Double.NaN};
        if (zero) return new double[] {0.0, Double.NEGATIVE_INFINITY};
        int parity = 0;
        int[] p = f.P();
        for (int i = 0; i < p.length; ++i)
            for (int j = i + 1; j < p.length; ++j) if (p[i] > p[j]) parity ^= 1;
        if (parity != 0) sign = -sign;
        return new double[] {sign, logabs};
    }

    public static Matrix cholesky(Matrix a) { return cholesky(a, true); }

    public static Matrix cholesky(Matrix a, boolean lower) {
        CholeskyFactor f = Workspace.defaultWorkspace().cholesky(a);
        return lower ? f.L() : f.U();
    }

    public static Matrix[] qr(Matrix a) {
        QRFactor f = Workspace.defaultWorkspace().qr(a);
        return new Matrix[] {f.Q(), f.R()};
    }

    public static Matrix[] qrPivoted(Matrix a) {
        QRFactor f = Workspace.defaultWorkspace().qr(a, true);
        return new Matrix[] {f.Q(), f.R()};
    }

    public static int[] qrPivotedPermutation(Matrix a) {
        return Workspace.defaultWorkspace().qr(a, true).P();
    }

    public static Matrix[] lu(Matrix a) {
        LUFactor f = Workspace.defaultWorkspace().lu(a);
        Matrix p = new Matrix(a.rows, a.rows);
        int[] perm = f.P();
        for (int i = 0; i < perm.length; ++i) p.set(perm[i], i, 1.0);
        return new Matrix[] {p, f.L(), f.U()};
    }

    public static Matrix[] lq(Matrix a) {
        LQFactor f = Workspace.defaultWorkspace().lq(a);
        return new Matrix[] {f.L(), f.Q()};
    }

    public static LDLTFactor ldlt(Matrix a) { return Workspace.defaultWorkspace().ldlt(a); }

    /** General eigenpairs (numpy.linalg.eig); complex parts via valuesRe/valuesIm etc. */
    public static EigenFactor eig(Matrix a) { return Workspace.defaultWorkspace().eigen(a); }

    /** Complex eigenvalues as {@code {re, im}} (numpy.linalg.eigvals). */
    public static double[][] eigvals(Matrix a) { return Workspace.defaultWorkspace().eigvals(a); }

    /** Symmetric eigenpairs reading the lower triangle (numpy.linalg.eigh, UPLO="L"). */
    public static SymEigenFactor eigh(Matrix a) { return eigh(a, true); }

    /** Symmetric eigenpairs reading the lower triangle when {@code lower}, else the upper. */
    public static SymEigenFactor eigh(Matrix a, boolean lower) {
        return Workspace.defaultWorkspace().eigenSym(a, lower);
    }

    /** Real ascending eigenvalues, lower triangle (numpy.linalg.eigvalsh). */
    public static double[] eigvalsh(Matrix a) { return eigvalsh(a, true); }

    public static double[] eigvalsh(Matrix a, boolean lower) {
        return Workspace.defaultWorkspace().eigvalsSym(a, lower);
    }

    /** Full SVD with square U and Vt (numpy.linalg.svd, full_matrices=True). */
    public static SVDFactor svd(Matrix a) { return svd(a, true); }

    /** SVD; thin when {@code fullMatrices} is false. */
    public static SVDFactor svd(Matrix a, boolean fullMatrices) {
        return Workspace.defaultWorkspace().svd(a, fullMatrices);
    }

    /** Singular values in descending order (numpy.linalg.svdvals). */
    public static double[] svdvals(Matrix a) { return Workspace.defaultWorkspace().svdvals(a); }

    /** 2-norm condition number S[0] / S[k-1]; +Inf when S[k-1] is exactly zero (numpy.linalg.cond). */
    public static double cond(Matrix a) {
        double[] s = svdvals(a);
        if (s.length == 0) throw new JabrException("cond: empty matrix");
        double smin = s[s.length - 1];
        return smin == 0.0 ? Double.POSITIVE_INFINITY : s[0] / smin;
    }

    /** Rank with tolerance S[0] * max(m, n) * eps (numpy.linalg.matrix_rank). */
    public static int matrixRank(Matrix a) {
        double[] s = svdvals(a);
        if (s.length == 0) return 0;
        return countAbove(s, s[0] * Math.max(a.rows, a.cols) * Math.ulp(1.0));
    }

    /** Number of singular values above {@code tol} (non-negative). */
    public static int matrixRank(Matrix a, double tol) {
        if (!(tol >= 0)) throw new IllegalArgumentException("matrixRank: tol must be non-negative, got " + tol);
        return countAbove(svdvals(a), tol);
    }

    private static int countAbove(double[] s, double tol) {
        int r = 0;
        for (double v : s) if (v > tol) ++r;
        return r;
    }

    /** Pseudo-inverse with NumPy's default rcond = 1e-15 (numpy.linalg.pinv). */
    public static Matrix pinv(Matrix a) { return pinv(a, 1e-15); }

    /** Pseudo-inverse dropping singular values at or below rcond * S[0] (rcond non-negative). */
    public static Matrix pinv(Matrix a, double rcond) {
        if (!(rcond >= 0)) throw new IllegalArgumentException("pinv: rcond must be non-negative, got " + rcond);
        Workspace ws = Workspace.defaultWorkspace();
        SVDFactor f = ws.svd(a, false);
        double[] s = f.S();
        double cutoff = s.length == 0 ? 0.0 : rcond * s[0];
        Matrix v = f.V();
        for (int j = 0; j < s.length; ++j) {
            double scale = s[j] > cutoff ? 1.0 / s[j] : 0.0;
            for (int i = 0; i < v.rows; ++i) v.set(i, j, v.get(i, j) * scale);
        }
        return ws.mul(v, f.U().transpose());
    }

    public static double[] solveTriangular(Matrix a, double[] b) {
        return solveTriangular(a, b, false);
    }

    public static double[] solveTriangular(Matrix a, double[] b, boolean lower) {
        return Workspace.defaultWorkspace().solveTriangular(a, b, lower, Op.N, false);
    }

    public static Matrix solveTriangular(Matrix a, Matrix b, boolean lower) {
        Matrix work = b.cloneMatrix();
        Workspace.defaultWorkspace().solveTriangular(a, work, lower, Op.N, false);
        return work;
    }
}
