#include <jabr/jabr.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

using namespace jabr;

static int failures = 0;

static void check(bool condition, const char* message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << "\n";
    }
}

static bool approx(double a, double b, double tol = 1e-10) {
    return std::abs(a - b) <= tol;
}

static MatrixF64 tridiag(int n) {
    MatrixF64 m = MatrixF64::zeros(n, n);
    for (int i = 0; i < n; ++i) {
        m(i, i) = 4.0;
        if (i + 1 < n) {
            m(i, i + 1) = 1.0;
            m(i + 1, i) = 1.0;
        }
    }
    return m;
}

// A native/ tree found from the header's compile-time path that other users
// could replace is refused (POSIX permissions; Windows checks owners only).
static void testTrust() {
#ifndef _WIN32
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path root = fs::temp_directory_path() / ("jabr-trust-" + std::to_string(::getpid()));
    const fs::path native = root / "mid" / "native";
    fs::create_directories(native);
    fs::permissions(root, fs::perms::owner_all | fs::perms::group_read | fs::perms::group_exec |
                              fs::perms::others_read | fs::perms::others_exec);
    fs::permissions(root / "mid", fs::perms::owner_all | fs::perms::group_read |
                                      fs::perms::group_exec | fs::perms::others_read |
                                      fs::perms::others_exec);
    auto refused = [&](const char* what) {
        try {
            detail::require_trusted(native);
            return std::string();
        } catch (const Error& e) {
            return std::string(e.what()) + " (" + what + ")";
        }
    };
    check(refused("private tree").empty(), "a private native/ tree is trusted");
    // The resolved tree is what gets used, never a link that could be
    // repointed after the check.
    fs::create_directory_symlink(native, root / "link");
    check(detail::require_trusted(root / "link") == fs::canonical(native),
          "the trusted tree is returned resolved");
    fs::permissions(root, fs::perms::others_write, fs::perm_options::add);
    check(refused("world-writable ancestor").find("other users can write") != std::string::npos,
          "a world-writable ancestor is refused");
    fs::permissions(root, fs::perms::sticky_bit, fs::perm_options::add);
    check(refused("sticky ancestor").empty(), "a sticky ancestor (like /tmp) is trusted");
    fs::permissions(root / "mid", fs::perms::others_write | fs::perms::sticky_bit,
                    fs::perm_options::add);
    check(refused("sticky parent").find("other users can write") != std::string::npos,
          "a world-writable parent is refused even when sticky");
    fs::remove_all(root, ec);
#endif
}

static void testInfo() {
    load();
    check(version() == 4, "ABI version");
    check(!library_path().empty(), "library path");
    check(has_type("f64"), "f64 compiled");
    check(!available_tags().empty(), "available tags");
    check(scalar_size("f64") == 8, "f64 size");
    bool threw = false;
    try {
        (void)scalar_size("bogus");
    } catch (const Error&) {
        threw = true;
    }
    check(threw, "unknown scalar type error");
}

static void testMatrixAndBlas() {
    Workspace<double> ws;
    MatrixF64 A = {{1, 2, 3}, {4, 5, 6}};
    MatrixF64 B = {{1, 0}, {0, 1}, {1, 1}};
    MatrixF64 C = A * B;
    check(C.rows() == 2 && C.cols() == 2, "mul shape");
    check(C(0, 0) == 4 && C(0, 1) == 5 && C(1, 0) == 10 && C(1, 1) == 11, "mul values");
    MatrixF64 G = A * A.transpose();
    check(G(0, 0) == 14 && G(0, 1) == 32 && G(1, 1) == 77, "A*A^T");
    MatrixF64 E = MatrixF64::identity(3);
    check(E(0, 0) == 1 && E(0, 1) == 0, "identity");

    MatrixF64 C2 = MatrixF64::zeros(2, 2);
    ws.gemm(C2, A, B, 2.0, 0.0, Op::N, Op::N, 2);
    check(C2(0, 0) == 8 && C2(1, 1) == 22, "gemm alpha/threads");

    VectorF64 x = {1, 2, 3};
    VectorF64 y = {4, 5, 6};
    check(ws.dot(x, y) == 32, "dot");
    check(ws.nrm2(x) > 3.741657 && ws.nrm2(x) < 3.741658, "nrm2");
    check(ws.asum(VectorF64{1, -2, 3}) == 6, "asum");
    check(ws.iamax(VectorF64{1, -5, 3}) == 2, "iamax");
    VectorF64 yy = y;
    ws.axpy(2.0, x, yy);
    check(yy(0) == 6 && yy(2) == 12, "axpy");
    ws.axpby(1.0, x, 0.5, yy);
    check(yy(0) == 4 && approx(yy(1), 6.5) && yy(2) == 9, "axpby");
    VectorF64 z = x;
    ws.scal(3.0, z);
    check(z(1) == 6, "scal");
    VectorF64 copied(3);
    ws.copy(y, copied);
    check(copied(2) == 6, "copy");
    ws.swap(x, copied);
    check(x(0) == 4 && copied(0) == 1, "swap");

    VectorF64 rx = {1}, ry = {0};
    ws.rot(rx, ry, 0.5, 0.5);
    check(approx(rx(0), 0.5) && approx(ry(0), -0.5), "rot");
    double a = 3.0, b = 4.0, c = 0.0, s = 0.0;
    ws.rotg(a, b, c, s);
    check(approx(a, 5.0) && approx(c, 0.6) && approx(s, 0.8), "rotg");
    VectorF64 normed = VectorF64{3.0, 4.0}.normalize();
    check(approx(normed(0), 0.6) && approx(normed(1), 0.8), "normalize");
    std::array<double, 5> param = {0.0, 0.0, -0.5, 0.5, 1.0};
    VectorF64 mx = {1.0, 2.0}, my = {3.0, 4.0};
    ws.rotm(mx, my, param);
    check(approx(mx(0), 2.5) && approx(my(0), 2.5), "rotm");
    double d1 = 1.0, d2 = 2.0, x1 = 3.0;
    auto p = ws.rotmg(d1, d2, x1, 4.0);
    check(d1 != 0 && d2 != 0 && x1 != 0 && p.size() == 5, "rotmg");

    VectorF64 yv(2);
    ws.gemv(yv, A, VectorF64{1.0, 1.0, 1.0});
    check(yv(0) == 6 && yv(1) == 15, "gemv");
    MatrixF64 sym = {{1, 2}, {2, 3}};
    VectorF64 sv(2);
    ws.symv(sv, sym, VectorF64{1.0, 1.0});
    check(sv(0) == 3 && sv(1) == 5, "symv");
    VectorF64 tx = {1.0, 1.0};
    ws.trmv(sym, tx, true);
    check(tx(0) == 3 && tx(1) == 3, "trmv");
    MatrixF64 syrM = MatrixF64::zeros(2, 2);
    ws.syr(syrM, VectorF64{1.0, 2.0}, 2.0, true, false);
    check(syrM(0, 0) == 2 && syrM(0, 1) == 4 && syrM(1, 1) == 8, "syr");
    MatrixF64 gerM = MatrixF64::zeros(2, 2);
    ws.ger(gerM, VectorF64{1.0, 2.0}, VectorF64{3.0, 4.0});
    check(gerM(0, 0) == 3 && gerM(1, 1) == 8, "ger");

    // Symm, trmm, trsm, gemmt/rankk.
    MatrixF64 S = {{2, 1}, {1, 3}};
    MatrixF64 M = {{1, 2}, {3, 4}};
    MatrixF64 O = MatrixF64::zeros(2, 2);
    ws.symm(O, S, M);
    check(O(0, 0) == 5 && O(1, 1) == 14, "symm");
    MatrixF64 MT = M;
    ws.trmm(S, MT);
    check(MT(0, 0) == 5 && MT(1, 1) == 12, "trmm");
    MatrixF64 gtm = MatrixF64::zeros(2, 2);
    ws.gemmt(gtm, A, A.transpose());
    check(gtm(0, 0) == 14 && gtm(0, 1) == 32 && gtm(1, 0) == 0, "gemmt");
    MatrixF64 rk = MatrixF64::zeros(2, 2);
    ws.rankk(rk, A, nullptr, 1.0, 0.0, false);
    check(rk(0, 0) == 14 && rk(1, 0) == 32 && rk(1, 1) == 77, "rankk");

    MatrixF64 L = {{2, 0}, {1, 4}};
    MatrixF64 X = {{2, 4}, {5, 6}};
    ws.trsm(L, X, 1.0, false);
    check(approx(X(0, 0), 1.0) && approx(X(1, 1), 1.0), "trsm");
}

static void testFactorizations() {
    MatrixF64 a = tridiag(4);
    VectorF64 b = {1, 2, 3, 4};

    auto chol = a.cholesky();
    check(chol.success(), "cholesky success");
    check(approx(chol.det(), 209.0), "cholesky det");
    VectorF64 sol = chol.solve(b);
    check(approx(4 * sol(0) + sol(1), b(0)), "cholesky solve");
    MatrixF64 rec = chol.reconstruct();
    check(approx(rec(0, 0), 4.0), "cholesky reconstruct");
    check(approx(chol.U()(1, 0), chol.L()(0, 1)), "cholesky U");

    auto lu = a.lu();
    check(lu.success(), "lu success");
    sol = lu.solve(b);
    check(approx(4 * sol(0) + sol(1), b(0)), "lu solve");
    rec = lu.reconstruct();
    check(approx(rec(2, 3), 1.0), "lu reconstruct");
    check(approx(lu.det(), 209.0), "lu det");
    MatrixF64 inv = lu.inv();
    MatrixF64 prod = a * inv;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            check(approx(prod(i, j), i == j ? 1.0 : 0.0), "lu inverse");

    MatrixF64 rect = {{1, 2, 3}, {4, 5, 6}};
    auto lr = rect.lu();
    check(lr.L().rows() == 2 && lr.L().cols() == 2, "rect LU L shape");
    check(approx(lr.L()(1, 0), 0.25), "rect LU L value");
    check(lr.U().rows() == 2 && lr.U().cols() == 3, "rect LU U shape");

    auto ldlt = a.ldlt();
    check(ldlt.success(), "ldlt success");
    sol = ldlt.solve(b);
    check(approx(4 * sol(0) + sol(1), b(0)), "ldlt solve");
    rec = ldlt.reconstruct();
    check(approx(rec(0, 0), 4.0), "ldlt reconstruct");
    check(approx(ldlt.det(), 209.0), "ldlt det");
    auto ldltu = LDLTFactor<double>(a, default_workspace<double>(), false, true);
    check(ldltu.success(), "ldlt unpivoted");
    sol = ldltu.solve(b);
    check(approx(4 * sol(0) + sol(1), b(0)), "ldlt unpivoted solve");

    MatrixF64 qrm = {{2, 1, 0}, {1, 3, 1}, {0, 1, 4}};
    auto qr = qrm.qr();
    check(qr.success(), "qr success");
    check(qr.Q().rows() == 3 && qr.Q().cols() == 3, "qr Q shape");
    rec = qr.reconstruct();
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            check(approx(rec(i, j), qrm(i, j)), "qr reconstruct");
    MatrixF64 tall = {{1, 0}, {1, 1}, {1, 2}, {1, 3}};
    auto qrt = tall.qr();
    VectorF64 least = {1, 2, 3, 4};
    VectorF64 lsol = qrt.solve(least);
    check(lsol.size() == 2, "qr least squares");
    auto qrp = qrm.qr(true);
    auto perm = qrp.P();
    check(perm.size() == 3, "col-piv qr permutation");
    rec = qrp.reconstruct();
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            check(approx(rec(i, j), qrm(i, j)), "col-piv qr reconstruct");
    check(std::abs(qrp.det()) > 1e-12, "col-piv qr det");

    MatrixF64 a23 = {{1, 2, 3}, {4, 5, 6}};
    auto lq = a23.lq();
    check(lq.success(), "lq success");
    rec = lq.reconstruct();
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 3; ++j)
            check(approx(rec(i, j), a23(i, j)), "lq reconstruct");
    VectorF64 lqrhs = {1, 2};
    check(lq.solve(lqrhs).size() == 3, "lq solve");
    auto lqs = qrm.lq();
    check(std::abs(lqs.det()) > 1e-12, "lq square det");

    // Free-function LinearAlgebra-style helpers.
    check(approx(cholesky(a).det(), 209.0), "free cholesky");
    check(approx(jabr::ldlt(a).det(), 209.0), "free ldlt");
    check(approx(jabr::lu(a).det(), 209.0), "free lu");
    check(jabr::qr(a).R().rows() == 4, "free qr");
    check(jabr::qr(a, true).pivoted(), "free pivoted qr");
    check(jabr::lq(a23).L().rows() == 2, "free lq");
    check(approx(jabr::det(a), 209.0), "free det");
    check(approx(jabr::inv(a)(0, 0), a.inv()(0, 0)), "free inv");
    check(approx(jabr::solve(a, b)(0), a.solve(b)(0)), "free solve vector");

    // Matrix convenience methods.
    VectorF64 x = a.solve(b);
    check(approx(4 * x(0) + x(1), b(0)), "Matrix::solve");
    MatrixF64 ai = a.inv();
    MatrixF64 prod2 = a * ai;
    check(approx(prod2(0, 0), 1.0), "Matrix::inv");
    check(approx(a.det(), 209.0), "Matrix::det");
    MatrixF64 rhs = MatrixF64::zeros(3, 2);
    rhs = {{1, 2}, {3, 4}, {5, 6}};
    MatrixF64 msol = tridiag(3).solve(rhs);
    check(msol.rows() == 3 && msol.cols() == 2, "Matrix::solve matrix");

    MatrixF64 bad = {{1, 2}, {2, 4}};
    bool singular = false;
    try {
        (void)bad.lu();
    } catch (const Error& e) {
        singular = e.is_singular();
    }
    check(singular, "singular LU error");
}

static double max_residual(const MatrixF64& a, const VectorF64& x, const VectorF64& b) {
    double worst = 0.0;
    for (MatrixF64::Index i = 0; i < a.rows(); ++i) {
        double sum = 0.0;
        for (MatrixF64::Index j = 0; j < a.cols(); ++j)
            sum += a(i, j) * x(j);
        worst = std::max(worst, std::abs(sum - b(i)));
    }
    return worst;
}

static void testSparse() {
    using Triplet = std::tuple<std::size_t, std::size_t, double>;
    SparseMatrixF64 A = SparseMatrixF64::from_triplets(4, 4,
                                                       std::vector<Triplet>{{0, 0, 4.0},
                                                                            {1, 0, 1.0},
                                                                            {0, 1, 1.0},
                                                                            {1, 1, 4.0},
                                                                            {2, 1, 1.0},
                                                                            {1, 2, 1.0},
                                                                            {2, 2, 4.0},
                                                                            {3, 2, 1.0},
                                                                            {2, 3, 1.0},
                                                                            {3, 3, 4.0}});
    check(A.rows() == 4 && A.cols() == 4, "sparse shape");
    check(A.nnz() == 10, "sparse nnz");
    check(A.colptr() == (std::vector<std::size_t>{0, 2, 5, 8, 10}), "sparse colptr");
    check(A.rowval() == (std::vector<std::size_t>{0, 1, 0, 1, 2, 1, 2, 3, 2, 3}), "sparse rowval");
    MatrixF64 dense = A.to_dense();
    check(approx(dense(1, 2), 1.0) && approx(dense(3, 3), 4.0), "sparse to dense");

    SparseMatrixF64 dup = SparseMatrixF64::from_triplets(2, 2, std::vector<std::size_t>{0, 0, 1},
                                                         std::vector<std::size_t>{0, 0, 1},
                                                         std::vector<double>{1.0, 2.0, 3.0});
    check(dup.nnz() == 2 && approx(dup.nzval()[0], 3.0), "sparse duplicate triplets");
    SparseMatrixF64 fromDense = SparseMatrixF64::from_dense(tridiag(4));
    check(fromDense.nnz() == 10 && approx(fromDense.to_dense()(2, 1), 1.0), "sparse from dense");

    auto expect_error = [](auto&& fn, Status status, const char* message) {
        bool threw = false;
        try {
            fn();
        } catch (const Error& e) {
            threw = e.status() == status;
        }
        check(threw, message);
    };

    expect_error(
        [&] {
            (void)SparseMatrixF64::from_triplets(2, 2, std::vector<std::size_t>{2},
                                                 std::vector<std::size_t>{0},
                                                 std::vector<double>{1.0});
        },
        Status::InvalidArgument, "sparse triplet row out of range");
    {
        // Non-canonical input is rejected with a pointer to canonicalize,
        // which sorts and sums duplicates into new arrays.
        const std::vector<std::size_t> ucp = {0, 3, 5};
        const std::vector<std::size_t> urows = {1, 0, 0, 1, 0};
        const std::vector<double> uvals = {1.0, 3.0, 1.0, 3.0, 1.0};
        bool named = false;
        try {
            SparseMatrixF64 bad(2, 2, std::vector<std::size_t>(ucp),
                                std::vector<std::size_t>(urows), std::vector<double>(uvals));
        } catch (const Error& e) {
            named = e.status() == Status::InvalidArgument &&
                    std::string(e.what()).find("canonicalize") != std::string::npos;
        }
        check(named, "sparse non-canonical rejected naming canonicalize");
        SparseMatrixF64 uns = SparseMatrixF64::canonicalize(2, 2, ucp, urows, uvals);
        check(uns.colptr() == (std::vector<std::size_t>{0, 2, 4}) &&
                  uns.rowval() == (std::vector<std::size_t>{0, 1, 0, 1}) &&
                  uns.nzval() == (std::vector<double>{4.0, 1.0, 1.0, 3.0}) && urows[0] == 1,
              "sparse canonicalize sorts and sums");
        SparseLUFactor<double> ulu(uns);
        VectorF64 ux = ulu.solve(VectorF64{5, 4});
        check(max_residual(uns.to_dense(), ux, VectorF64{5, 4}) < 1e-12,
              "sparse canonicalized solve");
        // Moving the vectors in adopts their buffers without copying.
        std::vector<double> mv = {4.0, 1.0, 1.0, 3.0};
        const double* mvp = mv.data();
        SparseMatrixF64 moved(2, 2, std::vector<std::size_t>{0, 2, 4},
                              std::vector<std::size_t>{0, 1, 0, 1}, std::move(mv));
        check(moved.nzval().data() == mvp, "sparse ctor adopts moved buffers");
    }
    {
        // Lower-only input equals the full matrix; upper-only is rejected;
        // unchecked Cholesky of an indefinite matrix reports info.
        SparseMatrixF64 lower(2, 2, std::vector<std::size_t>{0, 2, 3},
                              std::vector<std::size_t>{0, 1, 1}, std::vector<double>{4, 1, 3});
        SparseCholeskyFactor<double> lch(lower);
        VectorF64 lx = lch.solve(VectorF64{5, 4});
        check(max_residual(MatrixF64{{4, 1}, {1, 3}}, lx, VectorF64{5, 4}) < 1e-12,
              "sparse cholesky lower-only");
        SparseMatrixF64 upper(2, 2, std::vector<std::size_t>{0, 1, 3},
                              std::vector<std::size_t>{0, 0, 1}, std::vector<double>{4, 1, 3});
        expect_error([&] { (void)SparseCholeskyFactor<double>(upper); }, Status::InvalidArgument,
                     "sparse cholesky upper-only rejected");
        SparseMatrixF64 indef(2, 2, std::vector<std::size_t>{0, 1, 2},
                              std::vector<std::size_t>{0, 1}, std::vector<double>{1, -1});
        SparseCholeskyFactor<double> unchecked(indef, false);
        check(!unchecked.success() && unchecked.info() == 2, "sparse unchecked cholesky info");
    }
    expect_error(
        [&] {
            (void)SparseMatrixF64(2, 2, std::vector<std::size_t>{0, 1}, std::vector<std::size_t>{0},
                                  std::vector<double>{1.0});
        },
        Status::DimensionMismatch, "sparse colptr length");
    expect_error(
        [&] {
            (void)SparseMatrixF64(1, 1, std::vector<std::size_t>{0, 1}, std::vector<std::size_t>{1},
                                  std::vector<double>{1.0});
        },
        Status::InvalidArgument, "sparse row out of range");
    expect_error(
        [&] {
            (void)SparseMatrixF64(2, 2, std::vector<std::size_t>{0, 2, 1},
                                  std::vector<std::size_t>{0, 1}, std::vector<double>{1.0, 1.0});
        },
        Status::InvalidArgument, "sparse nonmonotonic colptr");
    expect_error(
        [&] {
            (void)SparseMatrixF64(2, 1, std::vector<std::size_t>{0, 1}, std::vector<std::size_t>{},
                                  std::vector<double>{1.0});
        },
        Status::DimensionMismatch, "sparse rowval/nzval length");

    VectorF64 b = {1, 2, 3, 4};
    VectorF64 b2 = {4, 3, 2, 1};
    MatrixF64 rhs = {{1, 4}, {2, 3}, {3, 2}, {4, 1}};

    {
        SparseCholeskyFactor<double> chol(A);
        check(chol.success() && chol.info() == 0, "sparse cholesky metadata");
        check(chol.rows() == 4 && chol.cols() == 4 && chol.valid(), "sparse cholesky dims");
        VectorF64 x = chol.solve(b);
        check(x.size() == 4 && max_residual(dense, x, b) < 1e-10, "sparse cholesky solve");
        VectorF64 x2 = chol.solve(b2);
        check(max_residual(dense, x2, b2) < 1e-10, "sparse cholesky repeated solve");
        check(max_residual(dense, x, b) < 1e-10, "sparse cholesky solve unchanged");
        MatrixF64 msol = chol.solve(rhs);
        check(msol.rows() == 4 && msol.cols() == 2, "sparse cholesky matrix rhs shape");
        VectorF64 col0 = {msol(0, 0), msol(1, 0), msol(2, 0), msol(3, 0)};
        VectorF64 col1 = {msol(0, 1), msol(1, 1), msol(2, 1), msol(3, 1)};
        check(max_residual(dense, col0, b) < 1e-10, "sparse cholesky matrix rhs col0");
        check(max_residual(dense, col1, b2) < 1e-10, "sparse cholesky matrix rhs col1");
        expect_error([&] { (void)chol.solve(VectorF64{1, 2, 3}); }, Status::DimensionMismatch,
                     "sparse cholesky wrong rhs length");
        expect_error([&] { (void)chol.solve(MatrixF64::zeros(3, 1)); }, Status::DimensionMismatch,
                     "sparse cholesky wrong rhs rows");
        chol.close();
        check(!chol.valid(), "sparse cholesky closed");
        expect_error([&] { (void)chol.solve(b); }, Status::InvalidArgument,
                     "sparse cholesky solve after close");
    }

    {
        SparseLDLTFactor<double> ldlt(A);
        check(ldlt.success() && ldlt.info() == 0, "sparse ldlt metadata");
        VectorF64 x = ldlt.solve(b);
        check(max_residual(dense, x, b) < 1e-10, "sparse ldlt solve");
        VectorF64 x2 = ldlt.solve(b2);
        check(max_residual(dense, x2, b2) < 1e-10, "sparse ldlt repeated solve");
        MatrixF64 msol = ldlt.solve(rhs);
        check(msol.rows() == 4 && msol.cols() == 2, "sparse ldlt matrix rhs shape");
        VectorF64 col1 = {msol(0, 1), msol(1, 1), msol(2, 1), msol(3, 1)};
        check(max_residual(dense, col1, b2) < 1e-10, "sparse ldlt matrix rhs");
    }

    {
        SparseLUFactor<double> lu(A);
        check(lu.success() && lu.info() == 0, "sparse lu metadata");
        VectorF64 x = lu.solve(b);
        check(max_residual(dense, x, b) < 1e-10, "sparse lu solve");
        VectorF64 x2 = lu.solve(b2);
        check(max_residual(dense, x2, b2) < 1e-10, "sparse lu repeated solve");
        MatrixF64 msol = lu.solve(rhs);
        check(msol.rows() == 4 && msol.cols() == 2 && approx(msol(0, 1), x2(0)),
              "sparse lu matrix rhs");
    }

    {
        SparseLUFactor<double> lu(A);
        SparseLUFactor<double> moved(std::move(lu));
        check(!lu.valid() && moved.valid(), "sparse factor move constructor");
        VectorF64 x = moved.solve(b);
        check(max_residual(dense, x, b) < 1e-10, "sparse factor moved solve");
        expect_error([&] { (void)lu.solve(b); }, Status::InvalidArgument,
                     "sparse moved-from solve");
        SparseLUFactor<double> assigned(A);
        assigned = std::move(moved);
        check(!moved.valid() && assigned.valid(), "sparse factor move assignment");
        VectorF64 x2 = assigned.solve(b2);
        check(max_residual(dense, x2, b2) < 1e-10, "sparse factor move assigned solve");
    }

    {
        MatrixF64 tall = {{1, 0}, {1, 1}, {1, 2}, {1, 3}};
        SparseMatrixF64 st = SparseMatrixF64::from_dense(tall);
        SparseQRFactor<double> qr(st);
        check(qr.success() && qr.info() == 0 && qr.rows() == 4 && qr.cols() == 2,
              "sparse qr metadata");
        VectorF64 qb = {1, 2, 3, 4};
        VectorF64 qx = qr.solve(qb);
        check(qx.size() == 2 && approx(qx(0), 1.0) && approx(qx(1), 1.0),
              "sparse qr least squares");
        VectorF64 qb2 = {1, 1, 1, 1};
        VectorF64 qx2 = qr.solve(qb2);
        check(approx(qx2(0), 1.0) && approx(qx2(1), 0.0), "sparse qr repeated solve");
        MatrixF64 qrhs = {{1}, {2}, {3}, {4}};
        MatrixF64 qm = qr.solve(qrhs);
        check(qm.rows() == 2 && qm.cols() == 1 && approx(qm(0, 0), 1.0) && approx(qm(1, 0), 1.0),
              "sparse qr matrix rhs");
        expect_error([&] { (void)qr.solve(VectorF64{1, 2, 3}); }, Status::DimensionMismatch,
                     "sparse qr wrong rhs length");
    }

    SparseMatrixF64 nonSpd = SparseMatrixF64::from_dense(MatrixF64{{1, 2}, {2, 1}});
    expect_error([&] { (void)SparseCholeskyFactor<double>(nonSpd); }, Status::NotPositiveDefinite,
                 "sparse cholesky not positive definite");
    SparseMatrixF64 singular = SparseMatrixF64::from_dense(MatrixF64{{1, 2}, {2, 4}});
    expect_error([&] { (void)SparseLDLTFactor<double>(singular); }, Status::Singular,
                 "sparse ldlt singular");
    expect_error([&] { (void)SparseLUFactor<double>(singular); }, Status::Singular,
                 "sparse lu singular");
    SparseMatrixF64 wide = SparseMatrixF64::from_dense(MatrixF64{{1, 2, 3}, {4, 5, 6}});
    expect_error([&] { (void)SparseQRFactor<double>(wide); }, Status::DimensionMismatch,
                 "sparse qr wide rejected");
    expect_error([&] { (void)SparseLUFactor<double>(wide); }, Status::DimensionMismatch,
                 "sparse lu non-square rejected");

    if (has_type("c64")) {
        using C = std::complex<double>;
        Matrix<C> hdense = {{C(4, 0), C(1, 1)}, {C(1, -1), C(4, 0)}};
        SparseMatrix<C> h = SparseMatrix<C>::from_dense(hdense);
        Vector<C> cb = {C(1, 2), C(3, -1)};
        {
            SparseCholeskyFactor<C> chol(h);
            Vector<C> x = chol.solve(cb);
            Vector<C> r = hdense * x;
            for (int i = 0; i < 2; ++i)
                check(std::abs(r(i) - cb(i)) < 1e-10, "complex sparse cholesky");
        }
        {
            SparseLDLTFactor<C> ldlt(h);
            Vector<C> x = ldlt.solve(cb);
            Vector<C> r = hdense * x;
            for (int i = 0; i < 2; ++i)
                check(std::abs(r(i) - cb(i)) < 1e-10, "complex sparse ldlt");
        }
        {
            SparseLUFactor<C> lu(h);
            Vector<C> x = lu.solve(cb);
            Vector<C> r = hdense * x;
            for (int i = 0; i < 2; ++i)
                check(std::abs(r(i) - cb(i)) < 1e-10, "complex sparse lu");
        }
        {
            SparseQRFactor<C> qr(h);
            Vector<C> x = qr.solve(cb);
            Vector<C> r = hdense * x;
            for (int i = 0; i < 2; ++i)
                check(std::abs(r(i) - cb(i)) < 1e-10, "complex sparse qr");
        }
    }
}

static void testComplex() {
    if (!has_type("c64")) {
        std::cout << "c64 not compiled; skipping complex tests\n";
        return;
    }
    using C = std::complex<double>;
    Workspace<C> ws;
    Matrix<C> a = {{C(1, 1), C(0, 2)}, {C(3, 0), C(1, -1)}};
    Matrix<C> b = Matrix<C>::identity(2);
    Matrix<C> c = ws.mul(a, b);
    check(c(0, 0) == a(0, 0) && c(1, 1) == a(1, 1), "complex mul");
    Vector<C> x = {C(1, 1), C(2, 0)};
    Vector<C> y = {C(3, 0), C(0, 4)};
    check(ws.dotc(x, y) == C(3, 5), "complex dotc");
    Matrix<C> h = {{C(2, 0), C(1, 1)}, {C(1, -1), C(3, 0)}};
    auto chol = h.cholesky();
    Matrix<C> rec = chol.reconstruct();
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            check(std::abs(rec(i, j) - h(i, j)) < 1e-10, "complex cholesky reconstruct");
    Vector<C> rhs = {C(1, 2), C(3, -1)};
    Vector<C> sol = h.solve(rhs);
    Vector<C> r = h * sol;
    for (int i = 0; i < 2; ++i)
        check(std::abs(r(i) - rhs(i)) < 1e-10, "complex solve");
    auto ldlt = h.ldlt();
    check(ldlt.hermitian(), "complex ldlt hermitian");
    auto qr = a.qr();
    rec = qr.reconstruct();
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            check(std::abs(rec(i, j) - a(i, j)) < 1e-10, "complex qr reconstruct");
    auto lq = a.lq();
    rec = lq.reconstruct();
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            check(std::abs(rec(i, j) - a(i, j)) < 1e-10, "complex lq reconstruct");
    Matrix<C> Lc = jabr::linalg::cholesky(h);
    rec = jabr::matmul(Lc, Lc.adjoint());
    check(std::abs(rec(1, 1) - h(1, 1)) < 1e-10, "complex numpy cholesky");
    auto [sgn, lg] = jabr::slogdet(h);
    check(std::abs(sgn) > 0 && lg > -100, "complex numpy slogdet");
}

static void testNumpyApi() {
    MatrixF64 A = {{1, 2}, {3, 4}};
    MatrixF64 I = jabr::eye<double>(2);
    MatrixF64 C = jabr::matmul(A, I);
    check(C(0, 0) == 1 && C(1, 1) == 4, "numpy matmul");
    MatrixF64 D = jabr::dot(A, I);
    check(D(0, 1) == 2 && D(1, 0) == 3, "numpy dot matrix");
    VectorF64 x = {1, 2, 3}, y = {4, 5, 6};
    check(jabr::dot(x, y) == 32, "numpy dot vector");
    check(jabr::inner(x, y) == 32, "numpy inner");
    check(jabr::vdot(x, y) == 32, "numpy vdot");
    MatrixF64 O = jabr::outer(VectorF64{1, 2}, VectorF64{3, 4});
    check(O(0, 0) == 3 && O(1, 1) == 8, "numpy outer");
    check(approx(jabr::norm(VectorF64{3, 4}), 5.0), "numpy norm vector");
    check(approx(jabr::norm(A), std::sqrt(30.0)), "numpy norm matrix");
    check(approx(jabr::frobenius_norm(A), std::sqrt(30.0)), "frobenius norm");
    check(jabr::trace(A) == 5, "trace");
    MatrixF64 Z = jabr::zeros<double>(2, 3);
    check(Z.rows() == 2 && Z.cols() == 3 && Z(0, 0) == 0, "zeros");
    MatrixF64 ON = jabr::ones<double>(2, 3);
    check(ON(1, 2) == 1, "ones");
    VectorF64 av = jabr::matmul(A, VectorF64{1, 1});
    check(av(0) == 3 && av(1) == 7, "matmul vector");
    auto arr = jabr::array<double>({1, 2, 3, 4}, 2, 2);
    check(arr(1, 0) == 3, "array");
    // An overflowing shape is rejected before rows * cols is evaluated
    // (issue #181; 2^32 * 2^32 overflows a 64-bit ptrdiff_t).
    {
        const std::ptrdiff_t big = std::ptrdiff_t{1} << 32;
        bool threw = false;
        try {
            (void)jabr::array<double>(std::vector<double>{}, big, big);
        } catch (const std::length_error&) {
            threw = true;
        }
        check(threw, "array rejects an overflowing shape");
        threw = false;
        try {
            (void)jabr::array<double>(std::vector<double>{}, -1, 0);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "array rejects a negative dimension");
        threw = false;
        try {
            (void)jabr::array<double>({1, 2, 3}, 2, 2);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "array rejects a short data vector");
    }

    MatrixF64 SPD = {{4, 1, 0}, {1, 4, 1}, {0, 1, 4}};
    MatrixF64 L = jabr::linalg::cholesky(SPD);
    MatrixF64 rec = jabr::matmul(L, L.transpose());
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            check(approx(rec(i, j), SPD(i, j)), "numpy cholesky reconstruct");

    MatrixF64 Tall = {{1, 0}, {1, 1}, {1, 2}, {1, 3}};
    auto [Q, R] = jabr::linalg::qr(Tall);
    rec = jabr::matmul(Q, R);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j)
            check(approx(rec(i, j), Tall(i, j)), "numpy qr reconstruct");
    MatrixF64 A23 = {{1, 2, 3}, {4, 5, 6}};
    auto [QP, RP, perm] = jabr::linalg::qr_pivoted(A23);
    check(perm.size() == 3 && QP.rows() == 2 && RP.cols() == 3, "numpy qr_pivoted");

    auto [P, Llu, U] = jabr::linalg::lu(SPD);
    rec = jabr::matmul(jabr::matmul(P, Llu), U);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            check(approx(rec(i, j), SPD(i, j)), "numpy lu reconstruct");

    auto [Llq, Qlq] = jabr::linalg::lq(A23);
    rec = jabr::matmul(Llq, Qlq);
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 3; ++j)
            check(approx(rec(i, j), A23(i, j)), "numpy lq reconstruct");

    auto [Lld, Dld, pld] = jabr::linalg::ldlt(SPD);
    MatrixF64 LD = jabr::matmul(Lld, Dld);
    rec = jabr::matmul(LD, Lld.transpose());
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            check(approx(rec(i, j), SPD(pld[i], pld[j])), "numpy ldlt reconstruct");

    VectorF64 b = {1, 2, 3};
    VectorF64 sol = jabr::linalg::solve(SPD, b);
    check(approx(4 * sol(0) + sol(1), 1.0), "numpy solve");
    MatrixF64 inv = jabr::linalg::inv(SPD);
    MatrixF64 prod = jabr::matmul(SPD, inv);
    check(approx(prod(0, 0), 1.0), "numpy inv");
    check(approx(jabr::linalg::det(SPD), 56.0), "numpy det");
    auto [sign, logabs] = jabr::linalg::slogdet(SPD);
    check(approx(sign, 1.0) && approx(logabs, std::log(56.0)), "numpy slogdet");

    MatrixF64 lower = {{2, 0}, {1, 4}};
    VectorF64 tsol = jabr::linalg::solve_triangular(lower, VectorF64{2, 5}, true);
    check(approx(tsol(0), 1.0) && approx(tsol(1), 1.0), "numpy solve_triangular vector");
    MatrixF64 tmat = jabr::linalg::solve_triangular(lower, MatrixF64{{2, 4}, {5, 6}}, true);
    check(approx(tmat(0, 0), 1.0) && approx(tmat(1, 1), 1.0), "numpy solve_triangular matrix");
}

static void testSpectral() {
    // Symmetric eigendecomposition: real ascending values, orthonormal vectors.
    MatrixF64 S = {{2, 1, 0}, {1, 3, 1}, {0, 1, 4}};
    auto es = S.eigen_sym();
    check(es.values().size() == 3, "eigen_sym size");
    check(es.values()[0] <= es.values()[1] && es.values()[1] <= es.values()[2],
          "eigen_sym ascending");
    MatrixF64 rec = es.reconstruct();
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            check(approx(rec(i, j), S(i, j), 1e-10), "eigen_sym reconstruct");
    auto evs = jabr::eigvals_sym(S);
    check(approx(evs[0], es.values()[0], 1e-12), "eigvals_sym");
    bool threw = false;
    try {
        (void)jabr::SymEigenFactor<double>(S, default_workspace<double>(), false, false).vectors();
    } catch (const Error&) {
        threw = true;
    }
    check(threw, "eigen_sym values-only vectors error");

    // General eigendecomposition of a rotation: values +-i.
    using C = std::complex<double>;
    MatrixF64 Rot = {{0, -1}, {1, 0}};
    auto eg = jabr::eigen(Rot);
    check(!eg.hermitian(), "eigen hermitian flag");
    check(std::abs(eg.values()[0] - C(0, 1)) < 1e-12 && std::abs(eg.values()[1] - C(0, -1)) < 1e-12,
          "eigen conjugate pair order");
    auto w = jabr::eigvals(MatrixF64{{2, 0}, {0, 5}});
    check(std::abs(w[0] - C(2, 0)) + std::abs(w[1] - C(5, 0)) < 1e-12, "eigvals diagonal");
    if (has_type("c64")) {
        Matrix<C> rc = eg.reconstruct();
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                check(std::abs(rc(i, j) - C(Rot(i, j), 0)) < 1e-10, "eigen reconstruct");
    }

    // Thin and full SVD.
    MatrixF64 A = {{3, 2, 2}, {2, 3, -2}};
    auto f = A.svd();
    check(f.U().rows() == 2 && f.U().cols() == 2 && f.Vt().rows() == 2 && f.Vt().cols() == 3,
          "thin svd shapes");
    check(approx(f.S()[0], 5.0, 1e-12) && approx(f.S()[1], 3.0, 1e-12), "svd values");
    rec = f.reconstruct();
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 3; ++j)
            check(approx(rec(i, j), A(i, j), 1e-10), "svd reconstruct");
    auto ff = jabr::svd(A, true);
    check(ff.full() && ff.Vt().rows() == 3, "full svd shape");
    rec = ff.reconstruct();
    check(approx(rec(1, 2), -2.0, 1e-10), "full svd reconstruct");
    {
        // Factors hold plain data: reconstruct after the workspace is gone
        // and from another thread.
        std::optional<SVDFactor<double>> detached;
        {
            Workspace<double> tmp;
            detached.emplace(A, tmp);
        }
        MatrixF64 drec;
        std::thread([&] { drec = detached->reconstruct(); }).join();
        check(approx(drec(1, 2), -2.0, 1e-10), "svd reconstruct after workspace destroyed");
    }
    auto sv = jabr::svdvals(A);
    check(approx(sv[0], 5.0, 1e-12), "svdvals");

    // NumPy-style spectral functions.
    auto [hw, hv] = jabr::linalg::eigh(S);
    check(approx(hw[2], es.values()[2], 1e-12) && hv.rows() == 3, "numpy eigh");
    auto hwv = jabr::linalg::eigvalsh(S);
    check(approx(hwv[1], es.values()[1], 1e-12), "numpy eigvalsh");
    auto [ew, ev] = jabr::linalg::eig(Rot);
    check(ev.rows() == 2 && std::abs(ew[0] - C(0, 1)) < 1e-12, "numpy eig");
    check(jabr::linalg::eigvals(Rot).size() == 2, "numpy eigvals");
    auto [U, sig, Vh] = jabr::linalg::svd(A);
    check(U.rows() == 2 && sig.size() == 2 && Vh.rows() == 3, "numpy svd full_matrices");
    auto [Ut, sigt, Vht] = jabr::linalg::svd(A, false);
    check(Ut.cols() == 2 && sigt.size() == 2 && Vht.rows() == 2, "numpy thin svd");
    check(approx(jabr::linalg::svdvals(A)[1], 3.0, 1e-12), "numpy svdvals");
    check(approx(jabr::linalg::cond(A), 5.0 / 3.0, 1e-12), "numpy cond");
    check(jabr::linalg::matrix_rank(MatrixF64{{1, 2}, {2, 4}}) == 1, "numpy matrix_rank");
    MatrixF64 Ap = jabr::linalg::pinv(A);
    MatrixF64 apa = jabr::matmul(jabr::matmul(A, Ap), A);
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 3; ++j)
            check(approx(apa(i, j), A(i, j), 1e-10), "numpy pinv");

    threw = false;
    try {
        (void)A.eigen();
    } catch (const Error& e) {
        threw = e.status() == Status::DimensionMismatch;
    }
    check(threw, "eigen non-square error");

    if (has_type("c64")) {
        Matrix<C> H = {{C(2, 0), C(1, 1)}, {C(1, -1), C(3, 0)}};
        auto he = H.eigen_sym();
        Matrix<C> hr = he.reconstruct();
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                check(std::abs(hr(i, j) - H(i, j)) < 1e-10, "complex eigen_sym reconstruct");
        auto hs = H.svd();
        hr = hs.reconstruct();
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                check(std::abs(hr(i, j) - H(i, j)) < 1e-10, "complex svd reconstruct");
    }
}

// A factor built on a thread's default workspace must not keep using that
// thread_local workspace after the thread exits (including LQ's inner QR).
static void testFactorOutlivesThread() {
    MatrixF64 A = {{4, 1, 0}, {1, 3, 1}};
    jabr::LQFactor<double>* f = nullptr;
    std::thread t([&] { f = new jabr::LQFactor<double>(A.lq()); });
    t.join();
    MatrixF64 b = {{1}, {2}, {3}};
    MatrixF64 x = f->qr().solve(b);
    check(x.rows() == 2 && x.cols() == 1, "LQ factor's QR usable after its thread exits");
    delete f;
}

int main() {
    try {
        testFactorOutlivesThread();
        {
            jabr::Workspace<double> ws(1);
            MatrixF64 C = {{1, 2}, {3, 4}};
            bool threw = false;
            try {
                ws.gemm(C, C, MatrixF64{{1, 0}, {0, 1}});
            } catch (const jabr::Error&) {
                threw = true;
            }
            check(threw, "gemm rejects an output aliasing an input");
        }
        testInfo();
        testTrust();
        testMatrixAndBlas();
        testFactorizations();
        testSparse();
        testNumpyApi();
        testSpectral();
        testComplex();
    } catch (const std::exception& e) {
        std::cerr << "unexpected exception: " << e.what() << "\n";
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " test(s) failed\n";
        return 1;
    }
    std::cout << "All C++ tests passed.\n";
    return 0;
}
