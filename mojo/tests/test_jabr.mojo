from jabr import (
    Matrix,
    SparseCSC,
    SparseFactor,
    Workspace,
    array,
    eye,
    from_flat,
    jabr_has_type,
    jabr_scalar_size,
    jabr_version,
    is_no_convergence,
    JABR_NO_CONVERGENCE,
    _check,
    load,
    ones,
    sparse_cholesky,
    sparse_from_dense,
    sparse_ldlt,
    sparse_lu,
    sparse_qr,
    sparse_canonicalize,
    zeros,
)
from jabr_numpy import (
    cholesky,
    cond,
    det,
    dot,
    dot_mat,
    eig,
    eigh,
    eigvals,
    eigvalsh,
    inv,
    ldlt,
    lq,
    lu,
    matmul,
    matmul_vec,
    matrix_rank,
    norm,
    norm_mat,
    outer,
    pinv,
    qr,
    slogdet,
    solve,
    solve_triangular_vec,
    solve_vec,
    svd,
    svdvals,
    trace,
    vdot,
)


def check(ok: Bool, msg: String) raises:
    if not ok:
        raise Error("assertion failed: ", msg)


def near(a: Float64, b: Float64, tol: Float64 = 1.0e-10) -> Bool:
    var d = a - b
    if d < 0.0:
        d = -d
    return d <= tol


def main() raises:
    load()
    check(jabr_version() == 4, "ABI version")
    check(jabr_has_type("f64"), "f64 compiled")
    check(jabr_scalar_size("f64") == 8, "scalar size")

    var ws = Workspace(2)
    check(ws.max_threads() == 2, "max threads")

    var a = array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    var b = array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    var c = ws.mul(a, b)
    check(c[0, 0] == 4.0 and c[0, 1] == 5.0 and c[1, 0] == 10.0 and c[1, 1] == 11.0, "mul")
    var gram = ws.mul(a, a.transpose())
    check(gram[0, 0] == 14.0 and gram[0, 1] == 32.0 and gram[1, 1] == 77.0, "gram")

    var x = List[Float64]([1.0, 2.0, 3.0])
    var y = List[Float64]([4.0, 5.0, 6.0])
    check(ws.dot(x, y) == 32.0, "dot")
    check(ws.dotc(x, y) == 32.0, "dotc")
    check(near(ws.nrm2(x), 3.741657386773941), "nrm2")
    check(ws.asum(x) == 6.0, "asum")
    check(ws.iamax(List[Float64]([1.0, -5.0, 3.0])) == 2, "iamax")
    var yy = ws.axpy(2.0, x, y)
    check(yy[0] == 6.0 and yy[2] == 12.0, "axpy")
    var scaled = ws.scal(2.0, x)
    check(scaled[0] == 2.0 and scaled[2] == 6.0, "scal")
    var rotated = ws.rotg(3.0, 4.0)
    check(near(rotated[0], 5.0) and near(rotated[1], 0.6) and near(rotated[2], 0.8), "rotg")

    var spd = array([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]])
    var chol = ws.cholesky(spd)
    check(chol.success(), "cholesky")
    check(near(chol.det(), 56.0), "chol det")
    var sol = chol.solve_vec(List[Float64]([1.0, 2.0, 3.0]))
    check(near(4.0 * sol[0] + sol[1], 1.0), "chol solve")
    check(near(chol.reconstruct()[1, 1], 4.0), "chol reconstruct")
    check(near(chol.l()[0, 0], 2.0), "chol L")
    check(near(chol.u()[0, 0], 2.0), "chol U")

    var lu_f = ws.lu(spd)
    check(near(lu_f.det(), 56.0), "lu det")
    var lu_sol = ws.solve_vec(spd, List[Float64]([1.0, 2.0, 3.0]))
    check(near(4.0 * lu_sol[0] + lu_sol[1], 1.0), "solve vec")
    check(near(ws.solve(spd, eye(3))[0, 0], chol.solve_mat(eye(3))[0, 0]), "solve mat")
    var rec = ws.mul(spd, ws.inv(spd))
    check(near(rec[0, 0], 1.0), "inv")
    check(near(ws.det(spd), 56.0), "det")
    check(near(lu_f.reconstruct()[2, 2], 4.0), "lu reconstruct")

    var ldlt_f = ws.ldlt(spd)
    check(ldlt_f.success(), "ldlt")
    var ld_sol = ldlt_f.solve_vec(List[Float64]([1.0, 2.0, 3.0]))
    check(near(4.0 * ld_sol[0] + ld_sol[1], 1.0), "ldlt solve")
    check(near(ldlt_f.det(), 56.0), "ldlt det")
    check(near(ldlt_f.reconstruct()[1, 1], 4.0), "ldlt reconstruct")

    var tall = array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
    var qr_f = ws.qr(tall, False)
    check(qr_f.q().rows == 4 and qr_f.q().cols == 2, "qr shape")
    var qr_sol = qr_f.solve_vec(List[Float64]([1.0, 2.0, 3.0, 4.0]))
    check(near(qr_sol[0], 1.0) and near(qr_sol[1], 1.0), "qr solve")
    var qr_rec = qr_f.reconstruct()
    check(near(qr_rec[2, 1], 2.0), "qr reconstruct")

    var wide = array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    var qrp = ws.qr(wide, True)
    check(len(qrp.p()) == 3, "qr pivots")
    check(near(qrp.reconstruct()[1, 2], 6.0), "qr pivoted reconstruct")
    var lq_f = ws.lq(wide)
    check(near(lq_f.reconstruct()[1, 2], 6.0), "lq reconstruct")
    var lq_sol = lq_f.solve_vec(List[Float64]([1.0, 2.0]))
    var res = matmul(wide, Matrix(3, 1, lq_sol))
    check(near(res[0, 0], 1.0) and near(res[1, 0], 2.0), "lq solve")

    var tri = ws.solve_triangular_vec(
        array([[2.0, 0.0], [1.0, 4.0]]), List[Float64]([2.0, 5.0]), True
    )
    check(near(tri[0], 1.0, 1.0e-12) and near(tri[1], 1.0, 1.0e-12), "solve_triangular vec")

    # NumPy-style API.
    var npa = array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    var npb = array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    var npc = matmul(npa, npb)
    check(npc[0, 0] == 4.0 and npc[1, 1] == 11.0, "numpy matmul")
    check(matmul_vec(npb, List[Float64]([1.0, 2.0]))[2] == 3.0, "numpy matmul vec")
    check(dot(x, y) == 32.0, "numpy dot")
    check(dot_mat(npa, npb)[1, 0] == 10.0, "numpy dot mat")
    check(vdot(x, x) == 14.0, "numpy vdot")
    check(outer(x, y)[1, 2] == 12.0, "numpy outer")
    check(near(norm(x), 3.741657386773941), "numpy norm vec")
    check(near(norm_mat(npa), 9.539392014169456), "numpy norm mat")
    check(trace(spd) == 12.0, "numpy trace")
    check(zeros(2, 2)[1, 1] == 0.0, "zeros")
    check(ones(2, 2)[1, 1] == 1.0, "ones")
    check(eye(2)[1, 1] == 1.0, "eye")
    # An overflowing rows * cols (2^32 * 2^32 wraps to 0) is rejected before
    # allocating (issue #180).
    var huge = 4294967296
    var zeros_msg = String("")
    try:
        _ = zeros(huge, huge)
    except e:
        zeros_msg = String(e)
    check("overflows" in zeros_msg, "zeros rejects an overflowing shape")
    var ones_msg = String("")
    try:
        _ = ones(huge, huge)
    except e:
        ones_msg = String(e)
    check("overflows" in ones_msg, "ones rejects an overflowing shape")
    var eye_msg = String("")
    try:
        _ = eye(huge)
    except e:
        eye_msg = String(e)
    check("overflows" in eye_msg, "eye rejects an overflowing shape")
    check(zeros(0, huge).size() == 0, "empty matrix with a huge dimension")
    check(from_flat(List[Float64]([1.0, 4.0, 2.0, 5.0, 3.0, 6.0]), 2, 3)[1, 2] == 6.0, "from_flat")
    check(near(solve_vec(spd, List[Float64]([1.0, 2.0, 3.0]))[0], sol[0]), "numpy solve")
    check(near(det(spd), 56.0), "numpy det")
    check(near(inv(spd)[0, 0], ws.inv(spd)[0, 0]), "numpy inv")
    var slog = slogdet(spd)
    check(near(slog[0], 1.0) and near(slog[1], 4.02535169073515), "numpy slogdet")
    check(near(cholesky(spd)[0, 0], 2.0), "numpy cholesky")
    var np_qr = qr(npa)
    check(np_qr[0].rows == 2 and np_qr[1].cols == 3, "numpy qr")
    var np_lu = lu(spd)
    var np_rec = matmul(matmul(np_lu[0], np_lu[1]), np_lu[2])
    check(near(np_rec[1, 1], 4.0), "numpy lu")
    var np_lq = lq(npa)
    check(near(matmul(np_lq[0], np_lq[1])[1, 2], 6.0), "numpy lq")
    check(ldlt(spd).success(), "numpy ldlt")
    var np_tri = solve_triangular_vec(
        array([[2.0, 0.0], [1.0, 4.0]]), List[Float64]([2.0, 5.0]), True
    )
    check(near(np_tri[0], 1.0, 1.0e-12) and near(np_tri[1], 1.0, 1.0e-12), "numpy solve_triangular")

    test_spectral()
    test_sparse()

    print("All Mojo tests passed.")


def _uints(values: List[Int]) -> List[UInt]:
    var out = List[UInt]()
    for v in values:
        out.append(UInt(v))
    return out^


def test_sparse() raises:
    var spd = array([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]])
    var csc: SparseCSC = sparse_from_dense(spd)
    check(csc.rows == 3 and csc.cols == 3 and csc.nnz == 7, "sparse CSC conversion")
    check(
        len(csc.colptr) == 4 and csc.colptr[0] == UInt(0) and csc.colptr[3] == UInt(7) and len(csc.rowval) == 7,
        "sparse CSC layout",
    )
    var rhs = List[Float64]([1.0, 2.0, 3.0])
    var rhs2 = List[Float64]([2.0, -1.0, 4.0])

    var f_chol: SparseFactor = sparse_cholesky(csc)
    check(f_chol.success() and f_chol.info() == 0, "sparse cholesky")
    var sol = f_chol.solve_vec(rhs)
    var res = matmul(spd, Matrix(3, 1, sol))
    for i in range(3):
        check(near(res[i, 0], rhs[i]), "sparse cholesky residual")
    var sol2 = f_chol.solve_vec(rhs2)
    var res2 = matmul(spd, Matrix(3, 1, sol2))
    for i in range(3):
        check(near(res2[i, 0], rhs2[i]), "sparse cholesky repeated solve")
    var bm = Matrix(3, 2)
    for i in range(3):
        bm[i, 0] = rhs[i]
        bm[i, 1] = rhs2[i]
    var xm = f_chol.solve_mat(bm)
    var rxm = matmul(spd, xm)
    for i in range(3):
        check(near(rxm[i, 0], bm[i, 0]) and near(rxm[i, 1], bm[i, 1]), "sparse cholesky matrix solve")
    f_chol.free()
    check(not f_chol.success(), "sparse cholesky freed")
    f_chol.free()

    var f_ldlt = sparse_ldlt(csc)
    check(f_ldlt.success(), "sparse ldlt")
    var ld_sol = f_ldlt.solve_vec(rhs)
    var ld_res = matmul(spd, Matrix(3, 1, ld_sol))
    for i in range(3):
        check(near(ld_res[i, 0], rhs[i]), "sparse ldlt residual")
    var ld_sol2 = f_ldlt.solve_vec(rhs2)
    var ld_res2 = matmul(spd, Matrix(3, 1, ld_sol2))
    for i in range(3):
        check(near(ld_res2[i, 0], rhs2[i]), "sparse ldlt repeated solve")
    var ld_xm = f_ldlt.solve_mat(bm)
    var ld_rxm = matmul(spd, ld_xm)
    for i in range(3):
        check(near(ld_rxm[i, 0], bm[i, 0]) and near(ld_rxm[i, 1], bm[i, 1]), "sparse ldlt matrix solve")
    f_ldlt.free()
    check(not f_ldlt.success(), "sparse ldlt freed")

    var ws = Workspace(1)
    var f_lu = ws.sparse_lu(csc)
    check(f_lu.success(), "sparse lu")
    check(f_lu.rows() == 3 and f_lu.cols() == 3, "sparse lu shape")
    var lu_sol = f_lu.solve_vec(rhs)
    var lu_res = matmul(spd, Matrix(3, 1, lu_sol))
    for i in range(3):
        check(near(lu_res[i, 0], rhs[i]), "sparse lu residual")
    var lu_sol2 = f_lu.solve_vec(rhs2)
    var lu_res2 = matmul(spd, Matrix(3, 1, lu_sol2))
    for i in range(3):
        check(near(lu_res2[i, 0], rhs2[i]), "sparse lu repeated solve")
    f_lu.free()
    check(not f_lu.success(), "sparse lu freed")

    var f_qr = sparse_qr(csc)
    check(f_qr.success(), "sparse qr")
    var qr_sol = f_qr.solve_vec(rhs)
    var qr_res = matmul(spd, Matrix(3, 1, qr_sol))
    for i in range(3):
        check(near(qr_res[i, 0], rhs[i]), "sparse qr residual")
    f_qr.free()
    check(not f_qr.success(), "sparse qr freed")

    var tall = array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
    var tall_csc = sparse_from_dense(tall)
    check(tall_csc.rows == 4 and tall_csc.cols == 2 and tall_csc.nnz == 7, "sparse tall CSC")
    var f_qr_tall = sparse_qr(tall_csc)
    check(f_qr_tall.success(), "sparse tall qr")
    var qr_x = f_qr_tall.solve_vec(List[Float64]([1.0, 2.0, 3.0, 4.0]))
    check(len(qr_x) == 2 and near(qr_x[0], 1.0) and near(qr_x[1], 1.0), "sparse tall qr solve")
    var qr_x2 = f_qr_tall.solve_vec(List[Float64]([2.0, 3.0, 4.0, 5.0]))
    check(near(qr_x2[0], 2.0) and near(qr_x2[1], 1.0), "sparse tall qr repeated solve")
    var qr_tall_res = matmul(tall, Matrix(2, 1, qr_x))
    var expected = List[Float64]([1.0, 2.0, 3.0, 4.0])
    for i in range(4):
        check(near(qr_tall_res[i, 0], expected[i]), "sparse tall qr residual")
    f_qr_tall.free()
    check(not f_qr_tall.success(), "sparse tall qr freed")

    # Non-canonical rows are rejected naming sparse_canonicalize, which sorts
    # and sums into a copy that factors.
    var uns = SparseCSC(
        2,
        2,
        _uints(List[Int]([0, 2, 4])),
        _uints(List[Int]([1, 0, 1, 0])),
        List[Float64]([1.0, 4.0, 3.0, 1.0]),
    )
    var uns_msg = String("")
    try:
        _ = sparse_lu(uns)
    except e:
        uns_msg = String(e)
    check("sparse_canonicalize" in uns_msg, "sparse unsorted rows rejected")
    var dup = SparseCSC(
        2,
        2,
        _uints(List[Int]([0, 2, 4])),
        _uints(List[Int]([1, 1, 1, 0])),
        List[Float64]([1.0, 4.0, 3.0, 1.0]),
    )
    var dup_raised = False
    try:
        _ = sparse_lu(dup)
    except:
        dup_raised = True
    check(dup_raised, "sparse duplicate rows rejected")
    var raw = SparseCSC(
        2,
        2,
        _uints(List[Int]([0, 3, 5])),
        _uints(List[Int]([1, 0, 0, 1, 0])),
        List[Float64]([1.0, 3.0, 1.0, 3.0, 1.0]),
    )
    var canon = sparse_canonicalize(raw)
    check(
        canon.nnz == 4
        and canon.rowval[0] == UInt(0)
        and canon.data[0] == 4.0
        and canon.data[3] == 3.0
        and raw.rowval[0] == UInt(1),
        "sparse canonicalize sorts and sums",
    )
    var ux = sparse_lu(canon).solve_vec(List[Float64]([5.0, 4.0]))
    check(
        near(4.0 * ux[0] + ux[1], 5.0) and near(ux[0] + 3.0 * ux[1], 4.0),
        "sparse canonicalized solve",
    )
    # Lower-only input equals the full matrix; upper-only is rejected.
    var lower = SparseCSC(
        2, 2, _uints(List[Int]([0, 2, 3])), _uints(List[Int]([0, 1, 1])), List[Float64]([4.0, 1.0, 3.0])
    )
    var lx = sparse_cholesky(lower).solve_vec(List[Float64]([5.0, 4.0]))
    check(
        near(4.0 * lx[0] + lx[1], 5.0) and near(lx[0] + 3.0 * lx[1], 4.0),
        "sparse lower-only cholesky",
    )
    var upper = SparseCSC(
        2, 2, _uints(List[Int]([0, 1, 3])), _uints(List[Int]([0, 0, 1])), List[Float64]([4.0, 1.0, 3.0])
    )
    var upper_raised = False
    try:
        _ = sparse_cholesky(upper)
    except:
        upper_raised = True
    check(upper_raised, "sparse upper-only rejected")
    # Unchecked Cholesky of an indefinite matrix reports the bad column.
    var indef = SparseCSC(
        2, 2, _uints(List[Int]([0, 1, 2])), _uints(List[Int]([0, 1])), List[Float64]([1.0, -1.0])
    )
    var f_unc = sparse_cholesky(indef, check=False)
    check(not f_unc.success() and f_unc.info() == 2, "sparse unchecked cholesky info")


def test_spectral() raises:
    var ws = Workspace(1)
    var sym = array([[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]])
    var se = ws.eigen_sym(sym)
    check(se.success() and se.hermitian(), "eigen_sym success")
    var w = se.values()
    check(w[0] <= w[1] and w[1] <= w[2], "eigen_sym ascending")
    check(near(w[0] + w[1] + w[2], 9.0), "eigen_sym trace")
    var srec = se.reconstruct()
    for i in range(3):
        for j in range(3):
            check(near(srec[i, j], sym[i, j], 1.0e-12), "eigen_sym reconstruct")
    var wv = ws.eigvals_sym(sym)
    check(near(wv[2], w[2], 1.0e-12), "eigvals_sym")
    # Upper vs lower triangle selection.
    var tri = array([[1.0, 5.0], [0.0, 1.0]])
    var wu = ws.eigvals_sym(tri)
    check(near(wu[0], -4.0) and near(wu[1], 6.0), "eigen_sym upper")
    var wl = ws.eigvals_sym(tri, True)
    check(near(wl[0], 1.0) and near(wl[1], 1.0), "eigen_sym lower")
    var values_only = ws._eigen_sym(sym, False, False)
    var raised = False
    try:
        _ = values_only.vectors()
    except:
        raised = True
    check(raised, "eigen_sym values-only vectors raise")

    var rot = array([[0.0, -1.0], [1.0, 0.0]])
    var ge = ws.eigen(rot)
    check(ge.success() and not ge.hermitian(), "eigen success")
    var gre = ge.values_re()
    var gim = ge.values_im()
    check(near(gre[0], 0.0) and near(gre[1], 0.0), "eigen real parts")
    check(near(gim[0] * gim[1], -1.0) and near(gim[0] + gim[1], 0.0), "eigen imag parts")
    var grec = ge.reconstruct()
    for i in range(2):
        for j in range(2):
            check(near(grec[0][i, j], rot[i, j], 1.0e-12), "eigen reconstruct re")
            check(near(grec[1][i, j], 0.0, 1.0e-12), "eigen reconstruct im")
    var gen = array([[4.0, 1.0, 2.0], [0.5, 3.0, 1.0], [1.0, 2.0, 5.0]])
    var grec2 = ws.eigen(gen).reconstruct()
    for i in range(3):
        for j in range(3):
            check(near(grec2[0][i, j], gen[i, j], 1.0e-10), "eigen general reconstruct")
    var ev = ws.eigvals(rot)
    check(near(ev[1][0] * ev[1][1], -1.0), "eigvals")

    var a = array([[3.0, 2.0, 2.0], [2.0, 3.0, -2.0]])
    var f = ws.svd(a)
    check(f.success() and not f.full(), "svd success")
    var s = f.s()
    check(near(s[0], 5.0) and near(s[1], 3.0), "svd values")
    check(f.u().rows == 2 and f.u().cols == 2 and f.vt().rows == 2 and f.vt().cols == 3, "svd thin shapes")
    check(f.v().rows == 3 and f.v().cols == 2, "svd v")
    var rec = f.reconstruct()
    for i in range(2):
        for j in range(3):
            check(near(rec[i, j], a[i, j], 1.0e-12), "svd reconstruct")
    var ff = ws.svd(a, True)
    check(ff.full() and ff.vt().rows == 3 and ff.vt().cols == 3, "svd full shapes")
    check(near(ff.reconstruct()[1, 2], -2.0, 1.0e-12), "svd full reconstruct")
    var sv = ws.svdvals(a)
    check(len(sv) == 2 and near(sv[0], 5.0), "svdvals")

    # NumPy-style API.
    var np_e = eig(rot)
    check(near(np_e.values_im()[0] * np_e.values_im()[1], -1.0), "numpy eig")
    check(near(eigvals(rot)[0][0], 0.0), "numpy eigvals")
    var np_h = eigh(tri)
    check(near(np_h[0][0], 1.0) and np_h[1].rows == 2, "numpy eigh lower default")
    check(near(eigvalsh(tri, False)[1], 6.0), "numpy eigvalsh upper")
    var np_s = svd(a)
    check(np_s[0].rows == 2 and np_s[2].rows == 3 and near(np_s[1][1], 3.0), "numpy svd full")
    var np_thin = svd(a, False)
    check(np_thin[2].rows == 2, "numpy svd thin")
    check(near(svdvals(a)[0], 5.0), "numpy svdvals")
    check(near(cond(a), 5.0 / 3.0), "numpy cond")
    var sing = array([[1.0, 2.0], [2.0, 4.0]])
    check(cond(sing) > 1.0e15, "numpy cond singular")
    check(matrix_rank(sing) == 1 and matrix_rank(a) == 2, "numpy matrix_rank")
    check(matrix_rank(a, 4.0) == 1, "numpy matrix_rank tol")
    var pa = pinv(a)
    var ident = matmul(a, pa)
    check(pa.rows == 3 and pa.cols == 2, "numpy pinv shape")
    check(near(ident[0, 0], 1.0, 1.0e-12) and near(ident[0, 1], 0.0, 1.0e-12), "numpy pinv")
    check(not is_no_convergence(Error("jabr.svd: status 3 (info 0)")), "is_no_convergence")
    check(not is_no_convergence(Error("user: no convergence")), "is_no_convergence wording")
    try:
        _check("svd", JABR_NO_CONVERGENCE, 2)
        check(False, "_check status 7 raises")
    except e:
        check(is_no_convergence(e), "is_no_convergence status 7")
