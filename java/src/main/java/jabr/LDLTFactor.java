package jabr;

/** Symmetric LDL^T factorization with optional Bunch-Kaufman pivoting. */
public final class LDLTFactor {
    final Workspace ws;
    final Matrix lraw, d;
    final int[] perm;
    final boolean[] block2;
    final int n;
    final int info;

    LDLTFactor(Workspace ws, Matrix lraw, Matrix d, int[] perm, boolean[] block2,
               int n, int info) {
        this.ws = ws; this.lraw = lraw; this.d = d; this.perm = perm;
        this.block2 = block2; this.n = n; this.info = info;
    }

    public boolean success() { return info == 0; }
    public int info() { return info; }
    public Matrix D() { return d.cloneMatrix(); }
    public int[] P() { return perm.clone(); }
    public boolean[] block2() { return block2.clone(); }
    public boolean hermitian() { return false; }

    public Matrix L() {
        Matrix out = new Matrix(n, n);
        for (int i = 0; i < n; ++i) {
            out.set(i, i, 1.0);
            for (int j = 0; j < i; ++j) out.set(i, j, lraw.get(i, j));
        }
        return out;
    }

    private boolean permuted() {
        for (int i = 0; i < n; ++i) if (perm[i] != i) return true;
        return false;
    }

    private void solveD(Matrix work) {
        int k = 0;
        while (k < n) {
            if (block2[k]) {
                double a = d.get(k, k), c = d.get(k + 1, k + 1), b = d.get(k + 1, k);
                if (b == 0.0) {
                    if (a == 0.0 || c == 0.0) throw new JabrException("LDLT.Solve: singular 2x2 block", 5, k + 1);
                    for (int j = 0; j < work.cols; ++j) {
                        work.set(k, j, work.get(k, j) / a);
                        work.set(k + 1, j, work.get(k + 1, j) / c);
                    }
                } else {
                    double pp = a / b, qq = c / b;
                    double den = pp * qq - 1.0;
                    if (den == 0.0) throw new JabrException("LDLT.Solve: singular 2x2 block", 5, k + 1);
                    double t = 1.0 / den;
                    for (int j = 0; j < work.cols; ++j) {
                        double y1 = work.get(k, j), y2 = work.get(k + 1, j);
                        work.set(k, j, t * (qq * (y1 / b) - y2 / b));
                        work.set(k + 1, j, t * (pp * (y2 / b) - y1 / b));
                    }
                }
                k += 2;
            } else {
                double dv = d.get(k, k);
                if (dv == 0.0) throw new JabrException("LDLT.Solve: singular pivot", 5, k + 1);
                for (int j = 0; j < work.cols; ++j) work.set(k, j, work.get(k, j) / dv);
                k += 1;
            }
        }
    }

    private Matrix solveWork(Matrix input) {
        Matrix work = input.cloneMatrix();
        boolean permuted = permuted();
        if (permuted) {
            Matrix pw = new Matrix(n, work.cols);
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < work.cols; ++j) pw.set(i, j, work.get(perm[i], j));
            work = pw;
        }
        ws.trsm(lraw, work, 1.0, false, Op.N, true, true, 1);
        solveD(work);
        ws.trsm(lraw, work, 1.0, false, Op.T, true, true, 1);
        if (permuted) {
            Matrix out = new Matrix(n, work.cols);
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < work.cols; ++j) out.set(perm[i], j, work.get(i, j));
            return out;
        }
        return work;
    }

    public Matrix solve(Matrix b) {
        if (b.rows != n) throw new JabrException("LDLT.Solve: wrong RHS rows", 2, 0);
        return solveWork(b);
    }

    public double[] solve(double[] b) {
        if (b.length != n) throw new JabrException("LDLT.Solve: wrong RHS length", 2, 0);
        Matrix work = new Matrix(n, 1);
        for (int i = 0; i < n; ++i) work.set(i, 0, b[i]);
        Matrix out = solveWork(work);
        double[] res = new double[n];
        for (int i = 0; i < n; ++i) res[i] = out.get(i, 0);
        return res;
    }

    public Matrix reconstruct() {
        Matrix l = L();
        Matrix ld = ws.mul(l, d);
        Matrix a = ws.mul(ld, l.transpose());
        Matrix out = new Matrix(n, n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) out.set(perm[i], perm[j], a.get(i, j));
        return out;
    }

    public double det() {
        double res = 1.0;
        int k = 0;
        while (k < n) {
            if (block2[k]) {
                double a = d.get(k, k), c = d.get(k + 1, k + 1);
                double b1 = d.get(k + 1, k), b2 = d.get(k, k + 1);
                res *= a * c - b1 * b2;
                k += 2;
            } else {
                res *= d.get(k, k);
                k += 1;
            }
        }
        return res;
    }
}
