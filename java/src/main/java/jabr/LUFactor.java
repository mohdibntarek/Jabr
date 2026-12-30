package jabr;

/** LU factorization with partial pivoting: A[p,:] = L*U. */
public final class LUFactor {
    final Workspace ws;
    final Matrix data;
    final int[] piv;
    final int[] p;
    final int m, n;
    final int info;

    LUFactor(Workspace ws, Matrix data, int[] piv, int[] p, int m, int n, int info) {
        this.ws = ws; this.data = data; this.piv = piv; this.p = p;
        this.m = m; this.n = n; this.info = info;
    }

    public boolean success() { return info == 0; }
    public int info() { return info; }
    public Matrix factors() { return data.cloneMatrix(); }
    public int[] P() { return p.clone(); }
    public int[] IPiv() { return piv.clone(); }

    public Matrix L() {
        int k = Math.min(m, n);
        Matrix out = new Matrix(m, k);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < k; ++j) {
                if (i == j) out.set(i, j, 1.0);
                else if (i > j) out.set(i, j, data.get(i, j));
            }
        return out;
    }

    public Matrix U() {
        int k = Math.min(m, n);
        Matrix out = new Matrix(k, n);
        for (int i = 0; i < k; ++i)
            for (int j = i; j < n; ++j) out.set(i, j, data.get(i, j));
        return out;
    }

    private void solveWork(Matrix work) {
        if (m != n) throw new JabrException("LU.Solve: factor must be square", 2, 0);
        for (int i = 0; i < n; ++i) {
            int q = piv[i];
            if (q != i) {
                for (int j = 0; j < work.cols; ++j) {
                    double tmp = work.get(i, j);
                    work.set(i, j, work.get(q, j));
                    work.set(q, j, tmp);
                }
            }
        }
        ws.trsm(data, work, 1.0, false, Op.N, true, true, 1);
        ws.trsm(data, work, 1.0, true, Op.N, false, true, 1);
    }

    public Matrix solve(Matrix b) {
        if (m != n) throw new JabrException("LU.Solve: factor must be square", 2, 0);
        if (b.rows != n) throw new JabrException("LU.Solve: wrong RHS rows", 2, 0);
        Matrix work = b.cloneMatrix();
        solveWork(work);
        return work;
    }

    public double[] solve(double[] b) {
        if (m != n) throw new JabrException("LU.Solve: factor must be square", 2, 0);
        if (b.length != n) throw new JabrException("LU.Solve: wrong RHS length", 2, 0);
        Matrix work = new Matrix(n, 1);
        for (int i = 0; i < n; ++i) work.set(i, 0, b[i]);
        solveWork(work);
        double[] out = new double[n];
        for (int i = 0; i < n; ++i) out[i] = work.get(i, 0);
        return out;
    }

    public Matrix reconstruct() {
        Matrix lu = ws.mul(L(), U());
        Matrix out = new Matrix(m, n);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) out.set(p[i], j, lu.get(i, j));
        return out;
    }

    public double det() {
        if (m != n) throw new JabrException("LU.Det: factor must be square", 2, 0);
        double d = 1.0;
        for (int i = 0; i < n; ++i) d *= data.get(i, i);
        int parity = 0;
        for (int i = 0; i < p.length; ++i)
            for (int j = i + 1; j < p.length; ++j) if (p[i] > p[j]) parity ^= 1;
        return parity != 0 ? -d : d;
    }
}
