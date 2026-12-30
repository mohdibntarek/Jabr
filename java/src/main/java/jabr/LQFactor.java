package jabr;

/** LQ factorization A = L*Q, computed from the QR factorization of A^T. */
public final class LQFactor {
    final Workspace ws;
    final int m, n;
    final QRFactor qr;
    final int info;

    LQFactor(Workspace ws, int m, int n, QRFactor qr) {
        this.ws = ws; this.m = m; this.n = n; this.qr = qr; this.info = qr.info;
    }

    public boolean success() { return info == 0; }
    public int info() { return info; }
    public Matrix factors() { return qr.factors(); }
    public QRFactor qr() { return qr; }

    public Matrix L() {
        int k = Math.min(m, n);
        Matrix r = qr.R();
        Matrix out = new Matrix(m, k);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < k; ++j) if (i >= j) out.set(i, j, r.get(j, i));
        return out;
    }

    public Matrix Q() {
        int k = Math.min(m, n);
        Matrix qt = qr.QFull();
        Matrix out = new Matrix(k, n);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < n; ++j) out.set(i, j, qt.get(j, i));
        return out;
    }

    private Matrix solveImpl(Matrix b) {
        if (m > n) throw new JabrException("LQ.Solve: requires rows <= cols", 2, 0);
        int k = m;
        Matrix work = new Matrix(n, b.cols);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < b.cols; ++j) work.set(i, j, b.get(i, j));
        Matrix rmat = qr.R();
        Matrix lmat = new Matrix(k, k);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j <= i; ++j) lmat.set(i, j, rmat.get(j, i));
        Matrix top = new Matrix(k, b.cols);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < b.cols; ++j) top.set(i, j, work.get(i, j));
        ws.trsm(lmat, top, 1.0, false, Op.N, false, true, 1);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < b.cols; ++j) work.set(i, j, top.get(i, j));
        for (int idx = k - 1; idx >= 0; --idx) QRFactor.applyReflector(work, idx, qr.data, qr.tau);
        return work;
    }

    public Matrix solve(Matrix b) {
        if (b.rows != m) throw new JabrException("LQ.Solve: wrong RHS rows", 2, 0);
        return solveImpl(b);
    }

    public double[] solve(double[] b) {
        if (b.length != m) throw new JabrException("LQ.Solve: wrong RHS length", 2, 0);
        Matrix bm = new Matrix(m, 1);
        for (int i = 0; i < m; ++i) bm.set(i, 0, b[i]);
        Matrix out = solveImpl(bm);
        double[] res = new double[n];
        for (int i = 0; i < n; ++i) res[i] = out.get(i, 0);
        return res;
    }

    public Matrix reconstruct() { return ws.mul(L(), Q()); }

    public double det() {
        if (m != n) throw new JabrException("LQ.Det: factor must be square", 2, 0);
        Matrix l = L();
        double d = 1.0;
        boolean neg = false;
        for (int i = 0; i < n; ++i) {
            d *= l.get(i, i);
            if (qr.tau[i] != 0.0) neg = !neg;
        }
        return neg ? -d : d;
    }
}
