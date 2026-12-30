package jabr;

public final class TestJabr {
    private static void check(boolean ok, String msg) {
        if (!ok) throw new AssertionError(msg);
    }

    public static void main(String[] args) {
        Jabr.load();
        check(Jabr.version() == 3, "ABI version");
        check(Jabr.hasType("f64"), "f64 compiled");
        Workspace ws = new Workspace(2);
        try {
            Matrix a = Matrix.array(new double[][] {{1, 2, 3}, {4, 5, 6}});
            Matrix b = Matrix.array(new double[][] {{1, 0}, {0, 1}, {1, 1}});
            Matrix c = ws.mul(a, b);
            check(c.get(0, 0) == 4 && c.get(0, 1) == 5 && c.get(1, 0) == 10 && c.get(1, 1) == 11, "mul");
            Matrix g = ws.mul(a, a.transpose());
            check(g.get(0, 0) == 14 && g.get(0, 1) == 32 && g.get(1, 1) == 77, "gram");
            double[] x = {1, 2, 3}, y = {4, 5, 6};
            check(ws.dot(x, y) == 32, "dot");
            check(ws.nrm2(x) > 3.741657 && ws.nrm2(x) < 3.741658, "nrm2");
            double[] yy = {4, 5, 6};
            ws.axpy(2.0, x, yy);
            check(yy[0] == 6 && yy[2] == 12, "axpy");

            Matrix spd = Matrix.array(new double[][] {{4, 1, 0}, {1, 4, 1}, {0, 1, 4}});
            CholeskyFactor chol = ws.cholesky(spd);
            check(chol.success(), "cholesky");
            check(Math.abs(chol.det() - 56.0) < 1e-10, "chol det");
            double[] rhs = {1, 2, 3};
            double[] sol = chol.solve(rhs);
            check(Math.abs(4 * sol[0] + sol[1] - 1) < 1e-10, "chol solve");
            Matrix rec = chol.reconstruct();
            check(Math.abs(rec.get(1, 1) - 4) < 1e-10, "chol reconstruct");

            LUFactor lu = ws.lu(spd);
            check(Math.abs(lu.det() - 56) < 1e-10, "lu det");
            double[] lusol = lu.solve(rhs);
            check(Math.abs(4 * lusol[0] + lusol[1] - 1) < 1e-10, "lu solve");
            Matrix lrec = lu.reconstruct();
            check(Math.abs(lrec.get(2, 2) - 4) < 1e-10, "lu rec");

            LDLTFactor ldlt = ws.ldlt(spd);
            double[] ldsol = ldlt.solve(rhs);
            check(Math.abs(4 * ldsol[0] + ldsol[1] - 1) < 1e-10, "ldlt solve");
            check(Math.abs(ldlt.det() - 56) < 1e-10, "ldlt det");

            Matrix tall = Matrix.array(new double[][] {{1, 0}, {1, 1}, {1, 2}, {1, 3}});
            QRFactor qr = ws.qr(tall);
            check(qr.Q().rows() == 4 && qr.Q().cols() == 2, "qr Q shape");
            Matrix qrec = qr.reconstruct();
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 2; ++j)
                    check(Math.abs(qrec.get(i, j) - tall.get(i, j)) < 1e-10, "qr rec");
            Matrix a23 = Matrix.array(new double[][] {{1, 2, 3}, {4, 5, 6}});
            QRPivotedCheck: {
                QRFactor qrp = ws.qr(a23, true);
                check(qrp.P().length == 3, "qr piv");
                Matrix pr = qrp.reconstruct();
                for (int i = 0; i < 2; ++i)
                    for (int j = 0; j < 3; ++j)
                        check(Math.abs(pr.get(i, j) - a23.get(i, j)) < 1e-10, "qr piv rec");
            }
            LQFactor lq = ws.lq(a23);
            Matrix lqrec = lq.reconstruct();
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 3; ++j)
                    check(Math.abs(lqrec.get(i, j) - a23.get(i, j)) < 1e-10, "lq rec");

            check(NumPy.matmul(a, b).get(1, 1) == 11, "numpy matmul");
            check(NumPy.dot(x, y) == 32, "numpy dot");
            check(NumPy.outer(x, y).get(1, 2) == 12, "numpy outer");
            check(Math.abs(NumPy.norm(a) - Math.sqrt(91.0)) < 1e-10, "numpy norm");
            check(NumPy.trace(spd) == 12, "trace");
            Matrix[] qrPair = NumPy.qr(tall);
            check(qrPair[0].rows() == 4 && qrPair[1].cols() == 2, "numpy qr");
            Matrix[] luPair = NumPy.lu(spd);
            Matrix luRec = NumPy.matmul(NumPy.matmul(luPair[0], luPair[1]), luPair[2]);
            check(Math.abs(luRec.get(1, 1) - 4) < 1e-10, "numpy lu");
            double[] slog = NumPy.slogdet(spd);
            check(Math.abs(slog[0] - 1) < 1e-10 && Math.abs(slog[1] - Math.log(56)) < 1e-10, "slogdet");
            Matrix inv = NumPy.inv(spd);
            check(Math.abs(NumPy.matmul(spd, inv).get(0, 0) - 1) < 1e-10, "inv");
            double[] lowerSolve = NumPy.solveTriangular(Matrix.array(new double[][] {{2, 0}, {1, 4}}),
                    new double[] {2, 5}, true);
            check(Math.abs(lowerSolve[0] - 1) < 1e-12 && Math.abs(lowerSolve[1] - 1) < 1e-12, "solve_triangular");
            System.out.println("All Java tests passed.");
        } finally {
            ws.close();
        }
    }
}
