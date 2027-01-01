import XCTest
import Jabr

final class JabrTests: XCTestCase {
    func testLinearAlgebra() throws {
        try JabrInfo.load()
        XCTAssertEqual(try JabrInfo.version(), 4)
        XCTAssertTrue(try JabrInfo.hasType("f64"))
        XCTAssertEqual(try JabrInfo.scalarSize("f64"), 8)

        let ws = try Workspace(maxThreads: 2)
        XCTAssertEqual(ws.maxThreads, 2)

        let a = Matrix([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        let b = Matrix([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        let c = try ws.mul(a, b)
        XCTAssertEqual(c[0, 0], 4.0)
        XCTAssertEqual(c[0, 1], 5.0)
        XCTAssertEqual(c[1, 0], 10.0)
        XCTAssertEqual(c[1, 1], 11.0)

        let gram = try ws.mul(a, a.transpose)
        XCTAssertEqual(gram[0, 0], 14.0)
        XCTAssertEqual(gram[0, 1], 32.0)
        XCTAssertEqual(gram[1, 1], 77.0)

        let x = [1.0, 2.0, 3.0]
        let y = [4.0, 5.0, 6.0]
        XCTAssertEqual(try ws.dot(x, y), 32.0)
        XCTAssertEqual(try ws.dotc(x, y), 32.0)
        XCTAssertEqual(try ws.nrm2(x), sqrt(14.0), accuracy: 1e-12)
        XCTAssertEqual(try ws.asum(x), 6.0)
        XCTAssertEqual(try ws.iamax([1.0, -5.0, 3.0]), 2)
        var yy = y
        try ws.axpy(2.0, x, &yy)
        XCTAssertEqual(yy[0], 6.0)
        XCTAssertEqual(yy[2], 12.0)
        try ws.axpby(2.0, x, 0.5, &yy)
        XCTAssertEqual(yy[0], 5.0, accuracy: 1e-12)
        var vx = [1.0, 2.0]
        var vy = [3.0, 4.0]
        try ws.scal(2.0, &vx)
        XCTAssertEqual(vx[0], 2.0)
        try ws.copy(vx, &vy)
        XCTAssertEqual(vy[0], 2.0)
        try ws.swap(&vx, &vy)
        XCTAssertEqual(vx[0], 2.0)
        try ws.rot(&vx, &vy, 0.6, 0.8)
        XCTAssertEqual(vx[0], 2.8, accuracy: 1e-12)
        let rotg = try ws.rotg(3.0, 4.0)
        XCTAssertEqual(rotg.r, 5.0, accuracy: 1e-12)
        XCTAssertEqual(rotg.c, 0.6, accuracy: 1e-12)
        XCTAssertEqual(rotg.s, 0.8, accuracy: 1e-12)

        var mv = [0.0, 0.0]
        try ws.gemv(a, x, &mv)
        XCTAssertEqual(mv[0], 14.0, accuracy: 1e-12)
        var g = gram.clone()
        try ws.ger(&g, [1.0, 2.0], [1.0, 2.0], alpha: 0.0)
        XCTAssertEqual(g[0, 0], 14.0, accuracy: 1e-12)
        var xv = [2.0, 5.0]
        try ws.trsv(Matrix([[2.0, 0.0], [1.0, 4.0]]), &xv, upper: false)
        XCTAssertEqual(xv[0], 1.0, accuracy: 1e-12)
        XCTAssertEqual(xv[1], 1.0, accuracy: 1e-12)

        let spd = Matrix([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]])
        let chol = try ws.cholesky(spd)
        XCTAssertTrue(chol.success)
        XCTAssertEqual(chol.det(), 56.0, accuracy: 1e-10)
        let cholSol = try chol.solve([1.0, 2.0, 3.0])
        XCTAssertEqual(4.0 * cholSol[0] + cholSol[1], 1.0, accuracy: 1e-10)
        let cholRec = try chol.reconstruct()
        XCTAssertEqual(cholRec[1, 1], 4.0, accuracy: 1e-10)
        XCTAssertEqual(chol.L()[0, 0], 2.0, accuracy: 1e-10)
        XCTAssertEqual(chol.U()[0, 0], 2.0, accuracy: 1e-10)

        let lu = try ws.lu(spd)
        XCTAssertTrue(lu.success)
        XCTAssertEqual(try lu.det(), 56.0, accuracy: 1e-10)
        let luSol = try lu.solve([1.0, 2.0, 3.0])
        XCTAssertEqual(4.0 * luSol[0] + luSol[1], 1.0, accuracy: 1e-10)
        let luRec = try lu.reconstruct()
        XCTAssertEqual(luRec[2, 2], 4.0, accuracy: 1e-10)

        let ldlt = try ws.ldlt(spd)
        XCTAssertTrue(ldlt.success)
        let ldSol = try ldlt.solve([1.0, 2.0, 3.0])
        XCTAssertEqual(4.0 * ldSol[0] + ldSol[1], 1.0, accuracy: 1e-10)
        XCTAssertEqual(ldlt.det(), 56.0, accuracy: 1e-10)
        XCTAssertEqual(try ldlt.reconstruct()[2, 2], 4.0, accuracy: 1e-10)

        let tall = Matrix([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
        let qr = try ws.qr(tall)
        XCTAssertEqual(qr.Q().rows, 4)
        XCTAssertEqual(qr.Q().cols, 2)
        let qrRec = try qr.reconstruct()
        for i in 0..<4 {
            for j in 0..<2 {
                XCTAssertEqual(qrRec[i, j], tall[i, j], accuracy: 1e-10)
            }
        }
        let qrSol = try qr.solve([1.0, 2.0, 3.0, 4.0])
        XCTAssertEqual(qrSol[0], 1.0, accuracy: 1e-10)
        XCTAssertEqual(qrSol[1], 1.0, accuracy: 1e-10)

        let wide = Matrix([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        let qrp = try ws.qr(wide, pivot: true)
        XCTAssertEqual(qrp.P().count, 3)
        let qrpRec = try qrp.reconstruct()
        for i in 0..<2 {
            for j in 0..<3 {
                XCTAssertEqual(qrpRec[i, j], wide[i, j], accuracy: 1e-10)
            }
        }
        let lq = try ws.lq(wide)
        XCTAssertTrue(lq.success)
        let lqRec = try lq.reconstruct()
        for i in 0..<2 {
            for j in 0..<3 {
                XCTAssertEqual(lqRec[i, j], wide[i, j], accuracy: 1e-10)
            }
        }
        let lqSol = try lq.solve([1.0, 2.0])
        XCTAssertEqual(lqSol.count, 3)

        let solveMat = try ws.solve(spd, Matrix(rows: 3, cols: 1, values: [1.0, 2.0, 3.0]))
        XCTAssertEqual(solveMat[0, 0], cholSol[0], accuracy: 1e-10)
        let inv = try ws.inv(spd)
        let ident = try ws.mul(spd, inv)
        XCTAssertEqual(ident[0, 0], 1.0, accuracy: 1e-10)
        XCTAssertEqual(try ws.det(spd), 56.0, accuracy: 1e-10)
        let tri = try ws.solveTriangular(Matrix([[2.0, 0.0], [1.0, 4.0]]),
                                         [2.0, 5.0], lower: true)
        XCTAssertEqual(tri[0], 1.0, accuracy: 1e-12)
        XCTAssertEqual(tri[1], 1.0, accuracy: 1e-12)
    }

    func testNumPy() throws {
        let a = NumPy.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        let b = NumPy.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        let c = try NumPy.matmul(a, b)
        XCTAssertEqual(c[0, 0], 4.0)
        XCTAssertEqual(c[1, 1], 11.0)
        let x = [1.0, 2.0, 3.0]
        let yb = Matrix([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        XCTAssertEqual(try NumPy.matmul(yb, [1.0, 2.0]), [1.0, 2.0, 3.0])
        XCTAssertEqual(try NumPy.dot(x, [4.0, 5.0, 6.0]), 32.0)
        XCTAssertEqual(try NumPy.dot(a, b)[1, 1], 11.0)
        XCTAssertEqual(try NumPy.vdot(x, x), 14.0)
        XCTAssertEqual(NumPy.outer(x, [4.0, 5.0, 6.0])[1, 2], 12.0)
        XCTAssertEqual(try NumPy.norm(x), sqrt(14.0), accuracy: 1e-12)
        XCTAssertEqual(try NumPy.norm(a), sqrt(91.0), accuracy: 1e-12)
        let spd = NumPy.array([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]])
        XCTAssertEqual(try NumPy.trace(spd), 12.0)
        XCTAssertEqual(NumPy.eye(2)[1, 1], 1.0)
        XCTAssertEqual(NumPy.ones(2, 2)[1, 1], 1.0)
        XCTAssertEqual(NumPy.zeros(2, 2)[1, 1], 0.0)
        XCTAssertEqual(NumPy.array(flat: [1.0, 4.0, 2.0, 5.0, 3.0, 6.0], rows: 2, cols: 3)[1, 2], 6.0)
        let sol = try NumPy.solve(spd, [1.0, 2.0, 3.0])
        XCTAssertEqual(4.0 * sol[0] + sol[1], 1.0, accuracy: 1e-10)
        let inv = try NumPy.inv(spd)
        XCTAssertEqual(try NumPy.matmul(spd, inv)[0, 0], 1.0, accuracy: 1e-10)
        XCTAssertEqual(try NumPy.det(spd), 56.0, accuracy: 1e-10)
        let slog = try NumPy.slogdet(spd)
        XCTAssertEqual(slog.sign, 1.0, accuracy: 1e-10)
        XCTAssertEqual(slog.logabsdet, log(56.0), accuracy: 1e-10)
        XCTAssertEqual(try NumPy.cholesky(spd)[0, 0], 2.0, accuracy: 1e-10)
        let qr = try NumPy.qr(a)
        XCTAssertEqual(qr.q.rows, 2)
        XCTAssertEqual(qr.r.cols, 3)
        let qrRec = try NumPy.matmul(qr.q, qr.r)
        XCTAssertEqual(qrRec[1, 2], 6.0, accuracy: 1e-10)
        let qrp = try NumPy.qrPivoted(a)
        XCTAssertEqual(qrp.p.count, 3)
        let lu = try NumPy.lu(spd)
        let pl = try NumPy.matmul(lu.p, lu.l)
        let luRec = try NumPy.matmul(pl, lu.u)
        XCTAssertEqual(luRec[1, 1], 4.0, accuracy: 1e-10)
        let lq = try NumPy.lq(a)
        XCTAssertEqual(try NumPy.matmul(lq.l, lq.q)[1, 2], 6.0, accuracy: 1e-10)
        let ldlt = try NumPy.ldlt(spd)
        XCTAssertTrue(ldlt.success)
        let tri = try NumPy.solveTriangular(NumPy.array([[2.0, 0.0], [1.0, 4.0]]),
                                            [2.0, 5.0], lower: true)
        XCTAssertEqual(tri[0], 1.0, accuracy: 1e-12)
        XCTAssertEqual(tri[1], 1.0, accuracy: 1e-12)
    }

    func testSpectral() throws {
        let ws = try Workspace(maxThreads: 1)
        let sym = Matrix([[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]])
        let es = try ws.eigenSym(sym)
        let w = es.values()
        XCTAssertTrue(es.hermitian && w[0] <= w[1] && w[1] <= w[2])
        let esRec = try es.reconstruct()
        for i in 0..<3 {
            for j in 0..<3 {
                XCTAssertEqual(esRec[i, j], sym[i, j], accuracy: 1e-10)
            }
        }
        XCTAssertEqual(try ws.eigvalsSym(sym, lower: true)[2], w[2], accuracy: 1e-12)

        let rot = Matrix([[0.0, -1.0], [1.0, 0.0]])
        let eg = try ws.eigen(rot)
        XCTAssertFalse(eg.hermitian)
        XCTAssertEqual(eg.valuesIm()[0], 1.0, accuracy: 1e-12)
        XCTAssertEqual(eg.valuesIm()[1], -1.0, accuracy: 1e-12)
        let egRec = try eg.reconstruct()
        for i in 0..<2 {
            for j in 0..<2 {
                XCTAssertEqual(egRec.re[i, j], rot[i, j], accuracy: 1e-10)
                XCTAssertEqual(egRec.im[i, j], 0.0, accuracy: 1e-10)
            }
        }
        XCTAssertEqual(try ws.eigvals(rot).re.count, 2)

        let a = Matrix([[3.0, 2.0, 2.0], [2.0, 3.0, -2.0]])
        let sv = try ws.svd(a)
        XCTAssertFalse(sv.full)
        XCTAssertEqual(try sv.U().cols, 2)
        XCTAssertEqual(try sv.Vt().rows, 2)
        XCTAssertEqual(sv.S()[0], 5.0, accuracy: 1e-12)
        XCTAssertEqual(sv.S()[1], 3.0, accuracy: 1e-12)
        let svRec = try sv.reconstruct()
        for i in 0..<2 {
            for j in 0..<3 {
                XCTAssertEqual(svRec[i, j], a[i, j], accuracy: 1e-10)
            }
        }
        let svFull = try ws.svd(a, full: true)
        XCTAssertEqual(try svFull.Vt().rows, 3)
        XCTAssertEqual(try svFull.V().cols, 3)
        XCTAssertEqual(try ws.svdvals(a)[0], 5.0, accuracy: 1e-12)
        XCTAssertThrowsError(try ws.eigen(a)) { error in
            XCTAssertEqual((error as? JabrError)?.status, 2)
        }

        let (hw, hv) = try NumPy.eigh(sym)
        XCTAssertEqual(hw[0], try NumPy.eigvalsh(sym)[0])
        XCTAssertEqual(hv.rows, 3)
        XCTAssertEqual(try NumPy.eig(rot).valuesIm()[0], 1.0, accuracy: 1e-12)
        XCTAssertEqual(try NumPy.eigvals(rot).im.count, 2)
        let full = try NumPy.svd(a)
        XCTAssertEqual(full.u.rows, 2)
        XCTAssertEqual(full.vh.rows, 3)
        XCTAssertEqual(try NumPy.svd(a, fullMatrices: false).vh.rows, 2)
        XCTAssertEqual(try NumPy.svdvals(a)[1], 3.0, accuracy: 1e-12)
        XCTAssertEqual(try NumPy.cond(a), 5.0 / 3.0, accuracy: 1e-12)
        XCTAssertEqual(try NumPy.matrixRank(Matrix([[1.0, 2.0], [2.0, 4.0]])), 1)
        let apa = try NumPy.matmul(try NumPy.matmul(a, try NumPy.pinv(a)), a)
        for i in 0..<2 {
            for j in 0..<3 {
                XCTAssertEqual(apa[i, j], a[i, j], accuracy: 1e-10)
            }
        }
    }

    func testSparse() throws {
        try JabrInfo.load()
        let spd = SparseMatrix(rows: 3, cols: 3,
                               colptr: [0, 2, 5, 7],
                               rowval: [0, 1, 0, 1, 2, 1, 2],
                               values: [4.0, 1.0, 1.0, 4.0, 1.0, 1.0, 4.0])
        XCTAssertEqual(spd.rows, 3)
        XCTAssertEqual(spd.cols, 3)
        XCTAssertEqual(spd.nnz, 7)
        XCTAssertEqual(spd[1, 2], 1.0)
        XCTAssertEqual(spd[2, 0], 0.0)
        let dense = spd.toDense()
        XCTAssertEqual(dense[0, 0], 4.0)
        XCTAssertEqual(dense[1, 1], 4.0)
        XCTAssertEqual(SparseMatrix.fromDense(dense).nnz, 7)

        let rhs = [1.0, 2.0, 3.0]
        let rhsMulti = Matrix([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
        let chol = try SparseCholeskyFactor(spd)
        XCTAssertTrue(chol.success)
        XCTAssertEqual(chol.info, 0)
        let cholSol = try chol.solve(rhs)
        XCTAssertEqual(cholSol.count, 3)
        XCTAssertEqual(4.0 * cholSol[0] + cholSol[1], 1.0, accuracy: 1e-10)
        XCTAssertEqual(cholSol[0] + 4.0 * cholSol[1] + cholSol[2], 2.0, accuracy: 1e-10)
        XCTAssertEqual(cholSol[1] + 4.0 * cholSol[2], 3.0, accuracy: 1e-10)
        let cholMat = try chol.solve(rhsMulti)
        XCTAssertEqual(cholMat.rows, 3)
        XCTAssertEqual(cholMat.cols, 2)
        for i in 0..<3 {
            XCTAssertEqual(cholMat[i, 0], cholSol[i], accuracy: 1e-10)
            XCTAssertEqual(cholMat[i, 1], 2.0 * cholSol[i], accuracy: 1e-10)
        }
        let cholArr = try chol.solve([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
        XCTAssertEqual(cholArr.count, 3)
        XCTAssertEqual(cholArr[0].count, 2)
        XCTAssertEqual(cholArr[1][1], 2.0 * cholSol[1], accuracy: 1e-10)

        let ldlt = try SparseLDLTFactor(spd)
        XCTAssertTrue(ldlt.success)
        XCTAssertEqual(ldlt.info, 0)
        let ldltSol = try ldlt.solve(rhs)
        for i in 0..<3 {
            XCTAssertEqual(ldltSol[i], cholSol[i], accuracy: 1e-10)
        }
        let ldltMat = try ldlt.solve(rhsMulti)
        for i in 0..<3 {
            XCTAssertEqual(ldltMat[i, 1], 2.0 * ldltSol[i], accuracy: 1e-10)
        }

        let lu = try SparseLUFactor(spd)
        XCTAssertTrue(lu.success)
        XCTAssertEqual(lu.info, 0)
        let luSol = try lu.solve(rhs)
        for i in 0..<3 {
            XCTAssertEqual(luSol[i], cholSol[i], accuracy: 1e-10)
        }
        let luMat = try lu.solve(rhsMulti)
        for i in 0..<3 {
            XCTAssertEqual(luMat[i, 0], luSol[i], accuracy: 1e-10)
        }

        let tall = SparseMatrix(rows: 4, cols: 2,
                                colptr: [0, 4, 7],
                                rowval: [0, 1, 2, 3, 1, 2, 3],
                                values: [1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0])
        let qr = try SparseQRFactor(tall)
        XCTAssertTrue(qr.success)
        XCTAssertEqual(qr.rows, 4)
        XCTAssertEqual(qr.cols, 2)
        let qrSol = try qr.solve([1.0, 2.0, 3.0, 4.0])
        XCTAssertEqual(qrSol.count, 2)
        XCTAssertEqual(qrSol[0], 1.0, accuracy: 1e-10)
        XCTAssertEqual(qrSol[1], 1.0, accuracy: 1e-10)
        let qrMat = try qr.solve(Matrix([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]]))
        XCTAssertEqual(qrMat.rows, 2)
        XCTAssertEqual(qrMat.cols, 2)
        XCTAssertEqual(qrMat[0, 1], 2.0, accuracy: 1e-10)
        XCTAssertEqual(qrMat[1, 1], 2.0, accuracy: 1e-10)

        let ws = try Workspace(maxThreads: 1)
        let wsChol = try ws.sparseCholesky(spd)
        XCTAssertEqual(try wsChol.solve(rhs)[0], cholSol[0], accuracy: 1e-10)
        let wsLdlt = try ws.sparseLdlt(spd)
        XCTAssertEqual(try wsLdlt.solve(rhs)[1], cholSol[1], accuracy: 1e-10)
        let wsLu = try ws.sparseLu(spd)
        XCTAssertEqual(try wsLu.solve(rhs)[2], cholSol[2], accuracy: 1e-10)
        let wsQr = try ws.sparseQr(tall)
        XCTAssertEqual(try wsQr.solve([1.0, 2.0, 3.0, 4.0])[0], 1.0, accuracy: 1e-10)

        let indefinite = SparseMatrix(rows: 2, cols: 2,
                                      colptr: [0, 2, 4],
                                      rowval: [0, 1, 0, 1],
                                      values: [1.0, 2.0, 2.0, 1.0])
        XCTAssertThrowsError(try SparseCholeskyFactor(indefinite)) { error in
            XCTAssertEqual((error as? JabrError)?.status, 6)
        }
        let wide = SparseMatrix(rows: 2, cols: 3,
                                colptr: [0, 1, 2, 3],
                                rowval: [0, 1, 0],
                                values: [1.0, 1.0, 1.0])
        XCTAssertThrowsError(try SparseQRFactor(wide)) { error in
            XCTAssertEqual((error as? JabrError)?.status, 2)
        }

        // Non-canonical input is a precondition failure (not exercised);
        // canonicalize sorts each column and sums duplicates into new arrays.
        let unsortedRows = [1, 0, 0, 1, 0]
        let unsorted = SparseMatrix.canonicalize(rows: 2, cols: 2,
                                                 colptr: [0, 3, 5],
                                                 rowval: unsortedRows,
                                                 values: [1.0, 3.0, 1.0, 3.0, 1.0])
        XCTAssertEqual(unsortedRows, [1, 0, 0, 1, 0])
        XCTAssertEqual(unsorted.colptr, [0, 2, 4])
        XCTAssertEqual(unsorted.rowval, [0, 1, 0, 1])
        XCTAssertEqual(unsorted.values, [4.0, 1.0, 1.0, 3.0])
        let ux = try SparseLUFactor(unsorted).solve([5.0, 4.0])
        XCTAssertEqual(4.0 * ux[0] + ux[1], 5.0, accuracy: 1e-12)
        XCTAssertEqual(ux[0] + 3.0 * ux[1], 4.0, accuracy: 1e-12)
        // Lower-only input equals the full matrix; upper-only is rejected.
        let lower = SparseMatrix(rows: 2, cols: 2, colptr: [0, 2, 3],
                                 rowval: [0, 1, 1], values: [4.0, 1.0, 3.0])
        let lx = try SparseCholeskyFactor(lower).solve([5.0, 4.0])
        XCTAssertEqual(4.0 * lx[0] + lx[1], 5.0, accuracy: 1e-12)
        XCTAssertEqual(lx[0] + 3.0 * lx[1], 4.0, accuracy: 1e-12)
        let upper = SparseMatrix(rows: 2, cols: 2, colptr: [0, 1, 3],
                                 rowval: [0, 0, 1], values: [4.0, 1.0, 3.0])
        XCTAssertThrowsError(try SparseCholeskyFactor(upper)) { error in
            XCTAssertEqual((error as? JabrError)?.status, 4)
        }
        // Unchecked Cholesky of an indefinite matrix reports the bad column.
        let unchecked = try SparseCholeskyFactor(indefinite, check: false)
        XCTAssertFalse(unchecked.success)
        XCTAssertEqual(unchecked.info, 2)

        chol.destroy()
        XCTAssertThrowsError(try chol.solve(rhs))
        ldlt.destroy()
        lu.destroy()
        qr.destroy()
        wsChol.destroy()
        wsLdlt.destroy()
        wsLu.destroy()
        wsQr.destroy()
    }
}
