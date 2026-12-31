import XCTest
import Jabr

final class JabrTests: XCTestCase {
    func testLinearAlgebra() throws {
        try JabrInfo.load()
        XCTAssertEqual(try JabrInfo.version(), 3)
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
}
