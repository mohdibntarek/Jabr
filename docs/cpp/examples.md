# Full C++ example

The complete runnable example is `cpp/examples/usage.cpp`. From the repository root, compile and run as shown in the quick start.

```cpp
// Jabr C++ usage example. From the repository root:
//
//   g++ -std=c++17 -I"$PWD/cpp/include" cpp/examples/usage.cpp -o usage -ldl
//   ./usage
//
// The header builds and loads libjabr automatically when it is missing or
// stale; set JABR_LIB to use an existing shared library instead.

#include <jabr/jabr.hpp>

#include <cmath>
#include <iostream>

using namespace jabr;

static void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "check failed: " << message << "\n";
        std::exit(1);
    }
}

int main() {
    load();
    std::cout << "libjabr: " << library_path() << "\n";

    Workspace<double> ws;

    // Dynamic matrices, initializer lists and products.
    MatrixF64 A = {{1, 2, 3}, {4, 5, 6}};
    MatrixF64 B = {{1, 0}, {0, 1}, {1, 1}};
    MatrixF64 C = A * B;
    std::cout << "A * B = [" << C(0, 0) << " " << C(0, 1) << "; " << C(1, 0) << " " << C(1, 1)
              << "]\n";
    check(C(0, 0) == 4 && C(1, 1) == 11, "A*B");

    MatrixF64 G = A * A.transpose();
    check(G(0, 0) == 14 && G(0, 1) == 32 && G(1, 1) == 77, "A*A^T");
    std::cout << "A * A^T = [" << G(0, 0) << " " << G(0, 1) << "]\n";

    // Vectors, inner products and BLAS calls.
    VectorF64 x = {1, 2, 3};
    VectorF64 y = {4, 5, 6};
    double d = x.dot(y);
    std::cout << "dot = " << d << ", norm = " << x.norm() << "\n";
    check(d == 32.0, "dot");

    VectorF64 y2 = y;
    ws.axpy(2.0, x, y2);
    check(y2(0) == 6.0, "axpy");
    VectorF64 Atx = A * x;
    check(Atx(0) == 14.0 && Atx(1) == 32.0, "A*x");

    // Triangular solve with the raw BLAS surface.
    MatrixF64 L = {{2, 0}, {1, 4}};
    MatrixF64 X = {{2, 4}, {5, 6}};
    ws.trsm(L, X, 1.0, /*upper=*/false);
    check(std::abs(X(0, 0) - 1.0) < 1e-12 && std::abs(X(1, 1) - 1.0) < 1e-12, "trsm");
    std::cout << "L^-1 B = [" << X(0, 0) << " " << X(0, 1) << "; " << X(1, 0) << " " << X(1, 1)
              << "]\n";

    // Julia LinearAlgebra-style dense factorizations.
    MatrixF64 SPD = {{4, 1, 0}, {1, 4, 1}, {0, 1, 4}};
    auto chol = SPD.cholesky();
    check(chol.success(), "cholesky success");
    check(std::abs(chol.det() - 56.0) < 1e-10, "cholesky determinant");
    VectorF64 rhs = {1, 2, 3};
    VectorF64 sol = chol.solve(rhs);
    check(std::abs(sol(0) - 0.17857142857142858) < 1e-12, "cholesky solve");
    MatrixF64 rec = chol.reconstruct();
    check(std::abs(rec(1, 1) - 4.0) < 1e-12, "cholesky reconstruct");
    std::cout << "Cholesky det = " << chol.det() << ", L(0,0) = " << chol.L()(0, 0) << "\n";

    VectorF64 lusol = SPD.lu().solve(rhs);
    MatrixF64 inv = SPD.inv();
    std::cout << "LU solve[0] = " << lusol(0) << ", det = " << SPD.det()
              << ", inv(0,0) = " << inv(0, 0) << "\n";
    check(std::abs(SPD.det() - 56.0) < 1e-10, "determinant");

    auto ldlt = SPD.ldlt();
    check(ldlt.success(), "ldlt");
    check(std::abs(ldlt.det() - 56.0) < 1e-10, "ldlt det");

    auto qr = A.qr();
    MatrixF64 R = qr.R();
    std::cout << "QR R(0,0) = " << R(0, 0) << "\n";
    MatrixF64 qrec = qr.reconstruct();
    check(std::abs(qrec(1, 2) - 6.0) < 1e-10, "qr reconstruct");

    auto cpqr = A.qr(true);
    auto perms = cpqr.P();
    std::cout << "col-piv QR permutation = [" << perms[0] << " " << perms[1] << " " << perms[2]
              << "]\n";
    MatrixF64 cprec = cpqr.reconstruct();
    check(std::abs(cprec(0, 2) - 3.0) < 1e-10, "col-piv qr reconstruct");
    auto lq = A.lq();
    MatrixF64 lqrec = lq.reconstruct();
    check(std::abs(lqrec(0, 2) - 3.0) < 1e-10, "lq reconstruct");

    // Eigen and singular value decompositions.
    auto es = SPD.eigen_sym(); // real ascending values, orthonormal vectors
    check(std::abs(es.reconstruct()(0, 1) - SPD(0, 1)) < 1e-10, "eigen_sym reconstruct");
    auto eg = MatrixF64{{0, -1}, {1, 0}}.eigen(); // complex values +i, -i
    check(std::abs(eg.values()[0].imag() - 1.0) < 1e-12, "general eigen");
    auto svd = A.svd(); // thin: U is 2x2, S has 2 values, Vt is 2x3
    check(std::abs(svd.reconstruct()(1, 2) - 6.0) < 1e-10, "svd reconstruct");
    check(svd.S()[0] >= svd.S()[1], "singular values descending");
    auto [w, V] = linalg::eigh(SPD);
    auto [U, S, Vh] = linalg::svd(A, /*full_matrices=*/false);
    check(V.rows() == 3 && U.cols() == 2 && Vh.rows() == 2 && w[0] < w[2] && S[1] > 0,
          "numpy-style eigh/svd");

    std::cout << "All C++ examples passed.\n";
    return 0;
}
```

See the [quick start](index.md), [matrices](matrices.md),
[operations and BLAS](operations.md), [factorizations](factorizations.md)
and [NumPy-style API](numpy.md) guides for walkthroughs of each section.
