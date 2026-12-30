package jabr;

/** Cholesky factorization A = L*L^T. */
public final class CholeskyFactor {
    final Workspace ws;
    final Matrix data;
    final int n;
    final int info;

    CholeskyFactor(Workspace ws, Matrix data, int n, int info) {
        this.ws = ws; this.data = data; this.n = n; this.info = info;
    }

    public boolean success() { return info == 0; }
    public int info() { return info; }
    public Matrix factors() { return data.cloneMatrix(); }

    public Matrix L() {
        Matrix out = new Matrix(n, n);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j <= i; ++j) out.set(i, j, data.get(i, j));
        return out;
    }

    public Matrix U() { return L().transpose(); }

    private void solveWork(Matrix work) {
        ws.trsm(data, work, 1.0, false, Op.N, false, true, 1);
        ws.trsm(data, work, 1.0, false, Op.T, false, true, 1);
    }

    public Matrix solve(Matrix b) {
        if (b.rows != n) throw new JabrException("Cholesky.Solve: wrong RHS rows", 2, 0);
        Matrix work = b.cloneMatrix();
        solveWork(work);
        return work;
    }

    public double[] solve(double[] b) {
        if (b.length != n) throw new JabrException("Cholesky.Solve: wrong RHS length", 2, 0);
        Matrix work = new Matrix(n, 1);
        for (int i = 0; i < n; ++i) work.set(i, 0, b[i]);
        solveWork(work);
        double[] out = new double[n];
        for (int i = 0; i < n; ++i) out[i] = work.get(i, 0);
        return out;
    }

    public Matrix reconstruct() { Matrix l = L(); return ws.mul(l, l.transpose()); }

    public double det() {
        double d = 1.0;
        for (int i = 0; i < n; ++i) d *= data.get(i, i);
        return d * d;
    }
}
