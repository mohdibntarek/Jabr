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
        LUFactor f;
        try {
            f = ws.lu(a);
        } catch (JabrException e) {
            if (e.isSingular()) return new double[] {0.0, Double.NEGATIVE_INFINITY};
            throw e;
        }
        double sign = 1.0;
        double logabs = 0.0;
        for (int i = 0; i < a.rows; ++i) {
            double d = f.data.get(i, i);
            double ad = Math.abs(d);
            if (ad == 0.0) return new double[] {0.0, Double.NEGATIVE_INFINITY};
            logabs += Math.log(ad);
            sign *= d >= 0 ? 1.0 : -1.0;
        }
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
