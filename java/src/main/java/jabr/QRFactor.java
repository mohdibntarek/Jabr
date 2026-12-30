package jabr;

/** Householder QR factorization A[:,p] = Q*R. */
public final class QRFactor {
    final Workspace ws;
    final Matrix data;
    final double[] tau;
    final int[] piv;
    final int m, n;
    final boolean pivoted;
    final int info;

    QRFactor(Workspace ws, Matrix data, double[] tau, int[] piv, int m, int n,
             boolean pivoted, int info) {
        this.ws = ws; this.data = data; this.tau = tau; this.piv = piv;
        this.m = m; this.n = n; this.pivoted = pivoted; this.info = info;
    }

    public boolean success() { return info == 0; }
    public int info() { return info; }
    public Matrix factors() { return data.cloneMatrix(); }
    public double[] tau() { return tau.clone(); }
    public int[] P() { return piv.clone(); }
    public boolean pivoted() { return pivoted; }

    public Matrix R() {
        int k = Math.min(m, n);
        Matrix out = new Matrix(k, n);
        for (int i = 0; i < k; ++i)
            for (int j = i; j < n; ++j) out.set(i, j, data.get(i, j));
        return out;
    }

    static void applyReflector(Matrix y, int idx, Matrix data, double[] tau) {
        double t = tau[idx];
        if (t == 0.0) return;
        int rows = y.rows;
        int nr = rows - idx;
        if (nr <= 0) return;
        double[] v = new double[nr];
        v[0] = 1.0;
        for (int i = 1; i < nr; ++i) v[i] = data.get(idx + i, idx);
        double[] w = new double[y.cols];
        for (int j = 0; j < y.cols; ++j) {
            double sum = 0.0;
            for (int i = 0; i < nr; ++i) sum += v[i] * y.get(idx + i, j);
            w[j] = t * sum;
        }
        for (int i = 0; i < nr; ++i)
            for (int j = 0; j < y.cols; ++j)
                y.set(idx + i, j, y.get(idx + i, j) - v[i] * w[j]);
    }

    private Matrix qCols(int cols) {
        Matrix q = new Matrix(m, cols);
        for (int i = 0; i < Math.min(cols, m); ++i) q.set(i, i, 1.0);
        int k = Math.min(m, n);
        for (int idx = k - 1; idx >= 0; --idx) applyReflector(q, idx, data, tau);
        return q;
    }

    public Matrix Q() { return qCols(Math.min(m, n)); }
    public Matrix QFull() { return qCols(m); }

    private Matrix solveWork(Matrix work) {
        if (m < n) throw new JabrException("QR.Solve: requires rows >= cols", 2, 0);
        for (int idx = 0; idx < n; ++idx) applyReflector(work, idx, data, tau);
        Matrix top = new Matrix(n, work.cols);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < work.cols; ++j) top.set(i, j, work.get(i, j));
        Matrix r = new Matrix(n, n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) r.set(i, j, data.get(i, j));
        ws.trsm(r, top, 1.0, true, Op.N, false, true, 1);
        if (pivoted) {
            Matrix tmp = new Matrix(n, work.cols);
            for (int i = 0; i < n; ++i) {
                int p = piv[i];
                if (p < 0 || p >= n) throw new JabrException("QR.Solve: invalid permutation");
                for (int j = 0; j < work.cols; ++j) tmp.set(p, j, top.get(i, j));
            }
            return tmp;
        }
        return top;
    }

    public Matrix solve(Matrix b) {
        if (b.rows != m) throw new JabrException("QR.Solve: wrong RHS rows", 2, 0);
        return solveWork(b.cloneMatrix());
    }

    public double[] solve(double[] b) {
        if (b.length != m) throw new JabrException("QR.Solve: wrong RHS length", 2, 0);
        Matrix work = new Matrix(m, 1);
        for (int i = 0; i < m; ++i) work.set(i, 0, b[i]);
        Matrix out = solveWork(work);
        double[] res = new double[n];
        for (int i = 0; i < n; ++i) res[i] = out.get(i, 0);
        return res;
    }

    public Matrix reconstruct() {
        int k = Math.min(m, n);
        Matrix q = qCols(k);
        Matrix r = R();
        Matrix a = ws.mul(q, r);
        if (!pivoted) return a;
        Matrix out = new Matrix(m, n);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) out.set(i, piv[j], a.get(i, j));
        return out;
    }

    public double det() {
        if (m != n) throw new JabrException("QR.Det: factor must be square", 2, 0);
        double d = 1.0;
        boolean neg = false;
        for (int i = 0; i < n; ++i) {
            d *= data.get(i, i);
            if (tau[i] != 0.0) neg = !neg;
        }
        if (pivoted) {
            int parity = 0;
            for (int i = 0; i < piv.length; ++i)
                for (int j = i + 1; j < piv.length; ++j) if (piv[i] > piv[j]) parity ^= 1;
            if (parity != 0) neg = !neg;
        }
        return neg ? -d : d;
    }
}
