#ifndef JABR_CPP_NUMPY_HPP
#define JABR_CPP_NUMPY_HPP

// NumPy-style free-function API built on Jabr's libjabr kernels. The
// LinearAlgebra-style API (Matrix/Vector methods and factorization objects)
// remains available alongside these functions.

#include "factorizations.hpp"
#include "matrix.hpp"

#include <cmath>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

namespace jabr {

/// A rows x cols zero matrix (`numpy.zeros`).
template <typename T>
inline Matrix<T> zeros(typename Matrix<T>::Index rows, typename Matrix<T>::Index cols) {
    return Matrix<T>::zeros(rows, cols);
}

/// A rows x cols matrix of ones (numpy.ones).
template <typename T>
inline Matrix<T> ones(typename Matrix<T>::Index rows, typename Matrix<T>::Index cols) {
    return Matrix<T>::ones(rows, cols);
}

/// The n x n identity matrix (numpy.eye).
template <typename T>
inline Matrix<T> eye(typename Matrix<T>::Index n) {
    return Matrix<T>::identity(n);
}

/// Copies a flat vector into a rows x cols row-major matrix (numpy.array).
template <typename T>
inline Matrix<T> array(const std::vector<T>& data, typename Matrix<T>::Index rows,
                       typename Matrix<T>::Index cols) {
    if (static_cast<typename Matrix<T>::Index>(data.size()) != rows * cols) {
        throw std::invalid_argument("jabr: data length does not match matrix shape");
    }
    Matrix<T> out(rows, cols);
    for (typename Matrix<T>::Index i = 0; i < rows * cols; ++i) {
        out.data()[i] = data[static_cast<std::size_t>(i)];
    }
    return out;
}

/// Matrix product (numpy.matmul).
template <typename T>
inline Matrix<T> matmul(const Matrix<T>& A, const Matrix<T>& B) {
    return default_workspace<T>().mul(A, B);
}

/// Matrix-vector product (numpy.matmul).
template <typename T>
inline Vector<T> matmul(const Matrix<T>& A, const Vector<T>& x) {
    return default_workspace<T>().mul(A, x);
}

/// Vector dot product without conjugation (numpy.dot on 1-D arrays).
template <typename T>
inline T dot(const Vector<T>& x, const Vector<T>& y) {
    return default_workspace<T>().dot(x, y);
}

/// Matrix product for two 2-D matrices (numpy.dot 2-D case).
template <typename T>
inline Matrix<T> dot(const Matrix<T>& A, const Matrix<T>& B) {
    return matmul(A, B);
}

/// Conjugated dot product (numpy.vdot).
template <typename T>
inline T vdot(const Vector<T>& x, const Vector<T>& y) {
    return default_workspace<T>().dotc(x, y);
}

/// Inner product alias for dot on 1-D vectors.
template <typename T>
inline T inner(const Vector<T>& x, const Vector<T>& y) {
    return dot(x, y);
}

/// Outer product x * y^T (numpy.outer).
template <typename T>
inline Matrix<T> outer(const Vector<T>& x, const Vector<T>& y) {
    Matrix<T> out(x.size(), y.size());
    for (typename Matrix<T>::Index i = 0; i < x.size(); ++i)
        for (typename Matrix<T>::Index j = 0; j < y.size(); ++j)
            out(i, j) = x(i) * y(j);
    return out;
}

/// Euclidean norm of a vector (numpy.linalg.norm on 1-D input).
template <typename T>
inline typename Vector<T>::Real norm(const Vector<T>& x) {
    return default_workspace<T>().nrm2(x);
}

/// Frobenius norm of a matrix.
template <typename T>
inline typename Matrix<T>::Real norm(const Matrix<T>& A) {
    Vector<T> flat(A.size());
    for (typename Matrix<T>::Index i = 0; i < A.size(); ++i)
        flat(i) = A.data()[static_cast<std::size_t>(i)];
    return default_workspace<T>().nrm2(flat);
}

/// Frobenius norm alias.
template <typename T>
inline typename Matrix<T>::Real frobenius_norm(const Matrix<T>& A) {
    return norm(A);
}

/// Trace of a square matrix (numpy.trace).
template <typename T>
inline T trace(const Matrix<T>& A) {
    if (A.rows() != A.cols()) {
        throw Error("trace", Status::DimensionMismatch, 0, "matrix must be square");
    }
    T sum{};
    for (typename Matrix<T>::Index i = 0; i < A.rows(); ++i) sum += A(i, i);
    return sum;
}

/// Returns (sign, log|det|) (numpy.linalg.slogdet).
template <typename T>
inline std::pair<T, typename Matrix<T>::Real> slogdet(const Matrix<T>& A) {
    using Real = typename Matrix<T>::Real;
    using Index = typename Matrix<T>::Index;
    if (A.rows() != A.cols()) {
        throw Error("slogdet", Status::DimensionMismatch, 0, "matrix must be square");
    }
    LUFactor<T> f(A, default_workspace<T>(), /*check=*/false, 1);
    const Real neg_inf = -std::numeric_limits<Real>::infinity();
    if (f.info() != 0) return {T{}, neg_inf};
    Matrix<T> factors = f.factors();
    T sign(1);
    Real logabs(0);
    for (Index i = 0; i < A.rows(); ++i) {
        T d = factors(i, i);
        Real ad = std::abs(d);
        if (ad == Real(0)) return {T{}, neg_inf};
        logabs += std::log(ad);
        sign *= d / static_cast<T>(ad);
    }
    std::vector<std::size_t> p = f.P();
    std::size_t parity = 0;
    for (std::size_t i = 0; i < p.size(); ++i)
        for (std::size_t j = i + 1; j < p.size(); ++j)
            if (p[i] > p[j]) parity ^= 1;
    if (parity) sign = -sign;
    return {sign, logabs};
}

/// Alias for slogdet (kept at top level for symmetry with det/inv/solve).
template <typename T>
inline std::pair<T, typename Matrix<T>::Real> logdet(const Matrix<T>& A) {
    return slogdet(A);
}

/// NumPy `numpy.linalg`-style namespace. Uses array return values and tuples,
/// while `jabr::cholesky`, `jabr::lu`, `jabr::qr`, etc. return LinearAlgebra
/// factor objects.
namespace linalg {

using jabr::dot;
using jabr::inner;
using jabr::matmul;
using jabr::norm;
using jabr::outer;
using jabr::slogdet;
using jabr::solve;
using jabr::trace;
using jabr::vdot;
using jabr::det;
using jabr::inv;

/// Lower Cholesky factor L (or U when lower == false).
template <typename T>
inline Matrix<T> cholesky(const Matrix<T>& A, bool lower = true) {
    auto f = A.cholesky();
    return lower ? f.L() : f.U();
}

/// Reduced QR factors (Q, R).
template <typename T>
inline std::pair<Matrix<T>, Matrix<T>> qr(const Matrix<T>& A) {
    auto f = A.qr();
    return {f.Q(), f.R()};
}

/// Pivoted QR factors (Q, R, p) with 0-based column permutation p.
template <typename T>
inline std::tuple<Matrix<T>, Matrix<T>, std::vector<std::size_t>> qr_pivoted(
    const Matrix<T>& A) {
    auto f = A.qr(true);
    return {f.Q(), f.R(), f.P()};
}

/// LU factors (P, L, U) with P * L * U == A.
template <typename T>
inline std::tuple<Matrix<T>, Matrix<T>, Matrix<T>> lu(const Matrix<T>& A) {
    auto f = A.lu();
    const auto p = f.P();
    Matrix<T> P = Matrix<T>::zeros(A.rows(), A.rows());
    for (std::size_t i = 0; i < p.size(); ++i)
        P(static_cast<typename Matrix<T>::Index>(p[i]),
          static_cast<typename Matrix<T>::Index>(i)) = T(1);
    return {P, f.L(), f.U()};
}

/// LQ factors (L, Q) with A == L * Q.
template <typename T>
inline std::pair<Matrix<T>, Matrix<T>> lq(const Matrix<T>& A) {
    auto f = A.lq();
    return {f.L(), f.Q()};
}

/// LDLT factors (L, D, p) with A[p, p] == L * D * L^H.
template <typename T>
inline std::tuple<Matrix<T>, Matrix<T>, std::vector<std::size_t>> ldlt(
    const Matrix<T>& A) {
    auto f = A.ldlt();
    return {f.L(), f.D(), f.P()};
}

/// Solves a triangular system with a vector right-hand side.
template <typename T>
inline Vector<T> solve_triangular(const Matrix<T>& A, const Vector<T>& b,
                                  bool lower = false, Op op = Op::N,
                                  bool unit = false) {
    if (A.rows() != A.cols()) {
        throw Error("solve_triangular", Status::DimensionMismatch, 0,
                    "coefficient matrix must be square");
    }
    if (b.size() != A.rows()) {
        throw Error("solve_triangular", Status::DimensionMismatch, 0,
                    "right-hand side has wrong length");
    }
    Matrix<T> work(A.rows(), 1);
    for (typename Matrix<T>::Index i = 0; i < A.rows(); ++i)
        work(i, 0) = b(i);
    default_workspace<T>().trsm(A, work, T(1), !lower, op, unit, true, 1);
    Vector<T> out(A.rows());
    for (typename Matrix<T>::Index i = 0; i < A.rows(); ++i)
        out(i) = work(i, 0);
    return out;
}

/// Solves a triangular system with a matrix right-hand side.
template <typename T>
inline Matrix<T> solve_triangular(const Matrix<T>& A, const Matrix<T>& B,
                                  bool lower = false, Op op = Op::N,
                                  bool unit = false) {
    if (A.rows() != A.cols()) {
        throw Error("solve_triangular", Status::DimensionMismatch, 0,
                    "coefficient matrix must be square");
    }
    if (B.rows() != A.rows()) {
        throw Error("solve_triangular", Status::DimensionMismatch, 0,
                    "right-hand side has wrong number of rows");
    }
    Matrix<T> work = B;
    default_workspace<T>().trsm(A, work, T(1), !lower, op, unit, true, 1);
    return work;
}

}  // namespace linalg

}  // namespace jabr

#endif  // JABR_CPP_NUMPY_HPP
