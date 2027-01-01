package jabr;

public final class TestJabr {
    /** Copies CSC heap arrays into native segments and wraps them (tests only). */
    static SparseMatrix csc(int rows, int cols, int[] cp, int[] rv, double[] vx) {
        java.lang.foreign.Arena a = java.lang.foreign.Arena.ofAuto();
        var l = java.lang.foreign.ValueLayout.JAVA_LONG;
        var cps = a.allocate(l, Math.max(cp.length, 1));
        var rvs = a.allocate(l, rv.length);
        var vxs = a.allocate(java.lang.foreign.ValueLayout.JAVA_DOUBLE, vx.length);
        for (int k = 0; k < cp.length; ++k) cps.setAtIndex(l, k, cp[k]);
        for (int k = 0; k < rv.length; ++k) rvs.setAtIndex(l, k, rv[k]);
        for (int k = 0; k < vx.length; ++k) vxs.setAtIndex(java.lang.foreign.ValueLayout.JAVA_DOUBLE, k, vx[k]);
        return new SparseMatrix(rows, cols, cps.asSlice(0, cp.length * 8L), rvs, vxs);
    }

    private static void check(boolean ok, String msg) {
        if (!ok) throw new AssertionError(msg);
    }

    public static void main(String[] args) {
        Jabr.load();
        check(Jabr.version() == 4, "ABI version");
        check(Jabr.hasType("f64"), "f64 compiled");
        // A discovered native/ tree that other users can replace is refused.
        if (java.nio.file.FileSystems.getDefault().supportedFileAttributeViews().contains("posix")) {
            try {
                var root = java.nio.file.Files.createTempDirectory("jabr-trust");
                var nativeDir = root.resolve("native");
                java.nio.file.Files.createDirectories(nativeDir);
                Loader.requireTrusted(nativeDir);
                // The resolved tree is returned, never a link that could be
                // repointed after the check.
                var link = java.nio.file.Files.createSymbolicLink(root.resolve("link"), nativeDir);
                check(Loader.requireTrusted(link).equals(nativeDir.toRealPath()),
                        "the trusted native/ tree is returned resolved");
                java.nio.file.Files.delete(link);
                // Group-writable is fine only for this user's private group.
                java.nio.file.Files.setPosixFilePermissions(root,
                        java.nio.file.attribute.PosixFilePermissions.fromString("rwxrwxr-x"));
                boolean privateGroup = java.nio.file.Files.readAttributes(root,
                        java.nio.file.attribute.PosixFileAttributes.class).group().getName()
                        .equals(System.getProperty("user.name"));
                try {
                    Loader.requireTrusted(nativeDir);
                    check(privateGroup, "a native/ parent writable by a shared group should be refused");
                } catch (JabrException e) {
                    check(!privateGroup && e.getMessage().contains("its group can write"),
                            "group-writable native/ parent: " + e.getMessage());
                }
                java.nio.file.Files.setPosixFilePermissions(root,
                        java.nio.file.attribute.PosixFilePermissions.fromString("rwxrwxrwx"));
                try {
                    Loader.requireTrusted(nativeDir);
                    check(false, "a world-writable native/ parent should be refused");
                } catch (JabrException e) {
                    check(e.getMessage().contains("other users can write"), "untrusted native/ message");
                }
                // Above the parent, a sticky directory (such as /tmp) is fine.
                var deep = root.resolve("p").resolve("native");
                java.nio.file.Files.createDirectories(deep);
                java.nio.file.Files.setAttribute(root, "unix:mode", 01777);
                Loader.requireTrusted(deep);
                java.nio.file.Files.setAttribute(root, "unix:mode", 0755);
                java.nio.file.Files.delete(deep);
                java.nio.file.Files.delete(deep.getParent());
                java.nio.file.Files.delete(nativeDir);
                java.nio.file.Files.delete(root);
            } catch (java.io.IOException e) {
                throw new java.io.UncheckedIOException(e);
            }
        }
        // Shapes whose element or byte count overflows are rejected before
        // allocating (issue #177): 1517889155 * 1519111591 * 8 wraps to 13224.
        for (int[] shape : new int[][] {{1517889155, 1519111591}, {65536, 65536}, {-1, 2}, {2, -1}}) {
            try {
                new Matrix(shape[0], shape[1]);
                check(false, "oversized/negative Matrix shape accepted: " + shape[0] + "x" + shape[1]);
            } catch (IllegalArgumentException e) {
                check(e.getMessage().contains(shape[0] + "x" + shape[1]), "shape overflow message");
            }
        }
        check(Matrix.zeros(0, 1 << 30).size() == 0, "empty matrix with a huge dimension");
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

            // Eigen and singular value decompositions.
            Matrix sym = Matrix.array(new double[][] {{2, 1, 0}, {1, 3, 1}, {0, 1, 4}});
            SymEigenFactor es = ws.eigenSym(sym);
            double[] w = es.values();
            check(es.hermitian() && w[0] <= w[1] && w[1] <= w[2], "eigenSym ascending");
            Matrix esRec = es.reconstruct();
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    check(Math.abs(esRec.get(i, j) - sym.get(i, j)) < 1e-10, "eigenSym rec");
            check(Math.abs(ws.eigvalsSym(sym, true)[2] - w[2]) < 1e-12, "eigvalsSym");
            Matrix rot = Matrix.array(new double[][] {{0, -1}, {1, 0}});
            EigenFactor eg = ws.eigen(rot);
            check(!eg.hermitian(), "eigen hermitian flag");
            check(Math.abs(eg.valuesIm()[0] - 1) < 1e-12 && Math.abs(eg.valuesIm()[1] + 1) < 1e-12
                    && Math.abs(eg.valuesRe()[0]) < 1e-12, "eigen conjugate pair order");
            Matrix[] egRec = eg.reconstruct();
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    check(Math.abs(egRec[0].get(i, j) - rot.get(i, j)) < 1e-10
                            && Math.abs(egRec[1].get(i, j)) < 1e-10, "eigen rec");
            check(ws.eigvals(rot)[1].length == 2, "eigvals");
            Matrix sa = Matrix.array(new double[][] {{3, 2, 2}, {2, 3, -2}});
            SVDFactor sv = ws.svd(sa);
            check(!sv.full() && sv.U().cols() == 2 && sv.Vt().rows() == 2, "thin svd shapes");
            check(Math.abs(sv.S()[0] - 5) < 1e-12 && Math.abs(sv.S()[1] - 3) < 1e-12, "svd values");
            Matrix svRec = sv.reconstruct();
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 3; ++j)
                    check(Math.abs(svRec.get(i, j) - sa.get(i, j)) < 1e-10, "svd rec");
            SVDFactor svFull = ws.svd(sa, true);
            check(svFull.full() && svFull.Vt().rows() == 3 && svFull.V().cols() == 3, "full svd");
            check(Math.abs(ws.svdvals(sa)[0] - 5) < 1e-12, "svdvals");
            try {
                ws.eigen(sa);
                check(false, "eigen non-square should throw");
            } catch (JabrException e) {
                check(e.status == 2, "eigen non-square status");
            }
            check(NumPy.eigh(sym).values()[0] == NumPy.eigvalsh(sym)[0], "numpy eigh/eigvalsh");
            check(Math.abs(NumPy.eig(rot).valuesIm()[0] - 1) < 1e-12, "numpy eig");
            check(NumPy.eigvals(rot)[0].length == 2, "numpy eigvals");
            check(NumPy.svd(sa).U().rows() == 2 && NumPy.svd(sa).Vt().rows() == 3, "numpy svd full");
            check(NumPy.svd(sa, false).Vt().rows() == 2, "numpy svd thin");
            check(Math.abs(NumPy.svdvals(sa)[1] - 3) < 1e-12, "numpy svdvals");
            check(Math.abs(NumPy.cond(sa) - 5.0 / 3.0) < 1e-12, "numpy cond");
            check(NumPy.matrixRank(Matrix.array(new double[][] {{1, 2}, {2, 4}})) == 1, "matrixRank");
            Matrix apa = NumPy.matmul(NumPy.matmul(sa, NumPy.pinv(sa)), sa);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 3; ++j)
                    check(Math.abs(apa.get(i, j) - sa.get(i, j)) < 1e-10, "numpy pinv");
            try {
                NumPy.pinv(sa, -1);
                check(false, "pinv negative rcond should throw");
            } catch (IllegalArgumentException e) {
                check(e.getMessage().contains("rcond"), "pinv negative rcond message");
            }
            try {
                NumPy.matrixRank(sa, -1);
                check(false, "matrixRank negative tol should throw");
            } catch (IllegalArgumentException e) {
                check(e.getMessage().contains("tol"), "matrixRank negative tol message");
            }
            SVDFactor detached;
            SymEigenFactor detachedEig;
            try (Workspace tmp = new Workspace()) {
                detached = tmp.svd(sa);
                detachedEig = tmp.eigenSym(sym);
            }
            Matrix detRec = detached.reconstruct();
            check(Math.abs(detRec.get(1, 2) - sa.get(1, 2)) < 1e-10, "svd reconstruct after close");
            check(Math.abs(detachedEig.reconstruct().get(0, 1) - sym.get(0, 1)) < 1e-10,
                    "eigen reconstruct after close");
            // A singular matrix has determinant zero rather than an error.
            Matrix singular = Matrix.array(new double[][] {{1, 2}, {2, 4}});
            check(ws.det(singular) == 0.0 && NumPy.det(singular) == 0.0, "singular det");
            check(!ws.lu(singular, false).success(), "lu(check=false) reports failure");
            boolean aliasRejected = false;
            try {
                ws.gemm(singular, singular, singular, 1.0, 0.0);
            } catch (IllegalArgumentException e) {
                aliasRejected = true;
            }
            check(aliasRejected, "gemm rejects an output aliasing an input");
            // Sparse direct factorizations.
            SparseMatrix spdS = csc(3, 3,
                    new int[] {0, 2, 5, 7},
                    new int[] {0, 1, 0, 1, 2, 1, 2},
                    new double[] {4, 1, 1, 4, 1, 1, 4});
            check(spdS.rows() == 3 && spdS.cols() == 3 && spdS.nnz() == 7, "sparse shape");
            check(spdS.get(1, 2) == 1.0 && spdS.get(2, 0) == 0.0, "sparse get");
            Matrix spdSD = spdS.toDense();
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    check(spdSD.get(i, j) == spd.get(i, j), "sparse toDense");
            check(SparseMatrix.fromDense(spd).nnz() == 7, "sparse fromDense");
            check(SparseMatrix.fromDense(spd).toDense().get(0, 0) == 4.0, "sparse fromDense value");
            try {
                csc(3, 3, new int[] {1, 2, 5, 7},
                        new int[] {0, 1, 0, 1, 2, 1, 2},
                        new double[] {4, 1, 1, 4, 1, 1, 4});
                check(false, "sparse bad colptr[0] should throw");
            } catch (IllegalArgumentException e) {
                check(e.getMessage().contains("colptr"), "sparse bad colptr message");
            }
            // Non-canonical input is rejected naming canonicalize, which sorts
            // and sums duplicates into new arrays.
            int[][] badRows = {{1, 0, 2, 1, 0, 1, 2}, {0, 0, 2, 1, 0, 1, 2}};
            for (int[] br : badRows) {
                try {
                    csc(3, 3, new int[] {0, 2, 5, 7}, br, new double[] {1, 4, 1, 4, 1, 1, 4});
                    check(false, "sparse non-canonical rowval should throw");
                } catch (IllegalArgumentException e) {
                    check(e.getMessage().contains("SparseMatrix.canonicalize"), "sparse non-canonical message");
                }
            }
            int[] unsortedRows = {1, 0, 0, 2, 1, 0, 1, 2};
            SparseMatrix unsortedS = SparseMatrix.canonicalize(3, 3, new int[] {0, 3, 6, 8},
                    unsortedRows, new double[] {1, 3, 1, 1, 4, 1, 1, 4});
            check(unsortedRows[0] == 1 && unsortedS.nnz() == 7 && unsortedS.rowval()[0] == 0
                    && unsortedS.values()[0] == 4.0 && unsortedS.get(1, 1) == 4.0,
                    "sparse canonicalize sorts and sums");
            try (SparseLUFactor ulu = new SparseLUFactor(unsortedS)) {
                double[] ux = ulu.solve(new double[] {1, 2, 3});
                Matrix ud = unsortedS.toDense();
                for (int i = 0; i < 3; ++i) {
                    double r = -(i + 1);
                    for (int j = 0; j < 3; ++j) r += ud.get(i, j) * ux[j];
                    check(Math.abs(r) < 1e-12, "sparse canonicalized solve");
                }
            }
            // Native segments are read in place.
            try (java.lang.foreign.Arena ar = java.lang.foreign.Arena.ofConfined()) {
                var cp = ar.allocateFrom(java.lang.foreign.ValueLayout.JAVA_LONG, 0, 2, 4);
                var rv = ar.allocateFrom(java.lang.foreign.ValueLayout.JAVA_LONG, 0, 1, 0, 1);
                var vx = ar.allocateFrom(java.lang.foreign.ValueLayout.JAVA_DOUBLE, 4, 1, 1, 3);
                try (SparseLUFactor sl = new SparseLUFactor(new SparseMatrix(2, 2, cp, rv, vx))) {
                    double[] sx = sl.solve(new double[] {5, 4});
                    check(Math.abs(4 * sx[0] + sx[1] - 5) < 1e-12
                            && Math.abs(sx[0] + 3 * sx[1] - 4) < 1e-12, "sparse segment solve");
                }
            }
            // A matrix whose arena was closed after construction throws instead
            // of passing dangling addresses to libjabr.
            {
                SparseMatrix dangling;
                try (java.lang.foreign.Arena ar = java.lang.foreign.Arena.ofConfined()) {
                    dangling = new SparseMatrix(1, 1,
                            ar.allocateFrom(java.lang.foreign.ValueLayout.JAVA_LONG, 0, 1),
                            ar.allocateFrom(java.lang.foreign.ValueLayout.JAVA_LONG, 0),
                            ar.allocateFrom(java.lang.foreign.ValueLayout.JAVA_DOUBLE, 2));
                }
                try {
                    new SparseLUFactor(dangling);
                    check(false, "sparse factor of a closed arena should throw");
                } catch (IllegalStateException e) {
                    check(true, "sparse closed arena");
                }
            }
            // Lower-only equals the full matrix; upper-only is rejected.
            try (SparseCholeskyFactor lc = new SparseCholeskyFactor(csc(2, 2,
                    new int[] {0, 2, 3}, new int[] {0, 1, 1}, new double[] {4, 1, 3}))) {
                double[] lx = lc.solve(new double[] {5, 4});
                check(Math.abs(4 * lx[0] + lx[1] - 5) < 1e-12
                        && Math.abs(lx[0] + 3 * lx[1] - 4) < 1e-12, "sparse cholesky lower-only");
            }
            try {
                new SparseCholeskyFactor(csc(2, 2, new int[] {0, 1, 3},
                        new int[] {0, 0, 1}, new double[] {4, 1, 3}));
                check(false, "sparse cholesky upper-only should throw");
            } catch (JabrException e) {
                check(e.status == 4, "sparse cholesky upper-only status");
            }
            try {
                csc(3, 3, new int[] {0, 2, 5, 5},
                        new int[] {0, 1, 0, 1, 2, 1},
                        new double[] {4, 1, 1, 4, 1, 1});
                check(false, "sparse bad nnz should throw");
            } catch (IllegalArgumentException e) {
                check(e.getMessage().contains("nnz"), "sparse bad nnz message");
            }

            Matrix rhsMulti = Matrix.array(new double[][] {{1, 2}, {2, 4}, {3, 6}});
            double[] cholSolRef;
            try (SparseCholeskyFactor sc = new SparseCholeskyFactor(spdS)) {
                check(sc.success() && sc.info() == 0, "sparse cholesky info");
                check(sc.rows() == 3 && sc.cols() == 3, "sparse cholesky shape");
                double[] scSol = sc.solve(rhs);
                cholSolRef = scSol;
                check(Math.abs(4 * scSol[0] + scSol[1] - 1) < 1e-10
                        && Math.abs(scSol[0] + 4 * scSol[1] + scSol[2] - 2) < 1e-10
                        && Math.abs(scSol[1] + 4 * scSol[2] - 3) < 1e-10, "sparse cholesky solve");
                Matrix scM = sc.solve(rhsMulti);
                check(scM.rows() == 3 && scM.cols() == 2, "sparse cholesky matrix shape");
                for (int i = 0; i < 3; ++i) {
                    check(Math.abs(scM.get(i, 0) - scSol[i]) < 1e-10, "sparse cholesky matrix col 0");
                    check(Math.abs(scM.get(i, 1) - 2 * scSol[i]) < 1e-10, "sparse cholesky matrix col 1");
                }
                double[][] scArr = sc.solve(new double[][] {{1, 2}, {2, 4}, {3, 6}});
                check(scArr.length == 3 && scArr[0].length == 2, "sparse cholesky array shape");
                check(Math.abs(scArr[1][1] - 2 * scSol[1]) < 1e-10, "sparse cholesky array value");
            }
            SparseCholeskyFactor closedFactor = new SparseCholeskyFactor(spdS);
            closedFactor.close();
            closedFactor.close();
            closedFactor.destroy();
            try {
                closedFactor.solve(rhs);
                check(false, "sparse factor after close should throw");
            } catch (JabrException e) {
                check(e.getMessage().contains("closed"), "sparse closed message");
            }

            try (SparseLDLTFactor sl = new SparseLDLTFactor(spdS)) {
                check(sl.success() && sl.info() == 0, "sparse ldlt info");
                double[] s = sl.solve(rhs);
                for (int i = 0; i < 3; ++i)
                    check(Math.abs(s[i] - cholSolRef[i]) < 1e-10, "sparse ldlt solve");
                Matrix sm = sl.solve(rhsMulti);
                for (int i = 0; i < 3; ++i)
                    check(Math.abs(sm.get(i, 1) - 2 * s[i]) < 1e-10, "sparse ldlt matrix solve");
            }
            try (SparseLUFactor su = new SparseLUFactor(spdS)) {
                check(su.success() && su.info() == 0, "sparse lu info");
                double[] s = su.solve(rhs);
                for (int i = 0; i < 3; ++i)
                    check(Math.abs(s[i] - cholSolRef[i]) < 1e-10, "sparse lu solve");
                Matrix sm = su.solve(rhsMulti);
                double[][] luArray = su.solve(rhsMulti.toArray());
                for (int i = 0; i < 3; ++i) {
                    check(Math.abs(sm.get(i, 0) - s[i]) < 1e-10, "sparse lu matrix solve");
                    check(Math.abs(luArray[i][1] - 2 * s[i]) < 1e-10, "sparse lu array solve");
                }
            }

            SparseMatrix tallS = csc(4, 2,
                    new int[] {0, 4, 7},
                    new int[] {0, 1, 2, 3, 1, 2, 3},
                    new double[] {1, 1, 1, 1, 1, 2, 3});
            try (SparseQRFactor sq = new SparseQRFactor(tallS)) {
                check(sq.success() && sq.info() == 0, "sparse qr info");
                check(sq.rows() == 4 && sq.cols() == 2, "sparse qr shape");
                double[] s = sq.solve(new double[] {1, 2, 3, 4});
                check(Math.abs(s[0] - 1) < 1e-10 && Math.abs(s[1] - 1) < 1e-10, "sparse qr solve");
                Matrix qb = Matrix.array(new double[][] {{1, 2}, {2, 4}, {3, 6}, {4, 8}});
                Matrix qm = sq.solve(qb);
                check(qm.rows() == 2 && qm.cols() == 2, "sparse qr matrix shape");
                check(Math.abs(qm.get(0, 1) - 2) < 1e-10 && Math.abs(qm.get(1, 1) - 2) < 1e-10,
                        "sparse qr matrix solve");
                double[][] qa = sq.solve(qb.toArray());
                check(qa.length == 2 && qa[1].length == 2, "sparse qr array shape");
                check(Math.abs(qa[0][1] - 2) < 1e-10, "sparse qr array solve");
            }

            try (Workspace sws = new Workspace(1);
                 SparseCholeskyFactor swc = sws.sparseCholesky(spdS);
                 SparseLDLTFactor swl = sws.sparseLdlt(spdS);
                 SparseLUFactor swu = sws.sparseLu(spdS);
                 SparseQRFactor swq = sws.sparseQr(tallS)) {
                check(Math.abs(swc.solve(rhs)[0] - cholSolRef[0]) < 1e-10, "ws sparse cholesky");
                check(Math.abs(swl.solve(rhs)[1] - cholSolRef[1]) < 1e-10, "ws sparse ldlt");
                check(Math.abs(swu.solve(rhs)[2] - cholSolRef[2]) < 1e-10, "ws sparse lu");
                check(Math.abs(swq.solve(new double[] {1, 2, 3, 4})[0] - 1) < 1e-10,
                        "ws sparse qr");
            }

            SparseMatrix indefinite = csc(2, 2,
                    new int[] {0, 2, 4},
                    new int[] {0, 1, 0, 1},
                    new double[] {1, 2, 2, 1});
            try {
                new SparseCholeskyFactor(indefinite);
                check(false, "sparse cholesky non-PD should throw");
            } catch (JabrException e) {
                check(e.status == 6 && e.isNotPositiveDefinite(), "sparse cholesky non-PD status");
            }
            try (SparseCholeskyFactor uc = new SparseCholeskyFactor(indefinite, false)) {
                check(!uc.success() && uc.info() == 2, "sparse unchecked cholesky info");
            }
            SparseMatrix rect = csc(2, 3, new int[] {0, 1, 2, 3},
                    new int[] {0, 1, 0}, new double[] {1, 1, 1});
            try {
                new SparseLUFactor(rect);
                check(false, "sparse LU non-square should throw");
            } catch (JabrException e) {
                check(e.status == 2, "sparse LU non-square status");
            }
            System.out.println("All Java tests passed.");
        } finally {
            ws.close();
        }
    }
}
