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
#include <type_traits>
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
template <typename T> inline Matrix<T> eye(typename Matrix<T>::Index n) {
    return Matrix<T>::identity(n);
}

/// Copies a flat vector into a rows x cols row-major matrix (numpy.array).
template <typename T>
inline Matrix<T> array(const std::vector<T>& data, typename Matrix<T>::Index rows,
                       typename Matrix<T>::Index cols) {
    // The constructor validates the shape (negative dimensions, overflowing
    // rows * cols) before anything multiplies rows by cols.
    Matrix<T> out(rows, cols);
    if (data.size() != static_cast<std::size_t>(out.size())) {
        throw std::invalid_argument("jabr: data length does not match matrix shape");
    }
    std::copy(data.begin(), data.end(), out.data());
    return out;
}

/// Matrix product (numpy.matmul).
template <typename T> inline Matrix<T> matmul(const Matrix<T>& A, const Matrix<T>& B) {
    return default_workspace<T>().mul(A, B);
}

/// Matrix-vector product (numpy.matmul).
template <typename T> inline Vector<T> matmul(const Matrix<T>& A, const Vector<T>& x) {
    return default_workspace<T>().mul(A, x);
}

/// Vector dot product without conjugation (numpy.dot on 1-D arrays).
template <typename T> inline T dot(const Vector<T>& x, const Vector<T>& y) {
    return default_workspace<T>().dot(x, y);
}

/// Matrix product for two 2-D matrices (numpy.dot 2-D case).
template <typename T> inline Matrix<T> dot(const Matrix<T>& A, const Matrix<T>& B) {
    return matmul(A, B);
}

/// Conjugated dot product (numpy.vdot).
template <typename T> inline T vdot(const Vector<T>& x, const Vector<T>& y) {
    return default_workspace<T>().dotc(x, y);
}

/// Inner product alias for dot on 1-D vectors.
template <typename T> inline T inner(const Vector<T>& x, const Vector<T>& y) {
    return dot(x, y);
}

/// Outer product x * y^T (numpy.outer).
template <typename T> inline Matrix<T> outer(const Vector<T>& x, const Vector<T>& y) {
    Matrix<T> out(x.size(), y.size());
    for (typename Matrix<T>::Index i = 0; i < x.size(); ++i)
        for (typename Matrix<T>::Index j = 0; j < y.size(); ++j)
            out(i, j) = x(i) * y(j);
    return out;
}

/// Euclidean norm of a vector (numpy.linalg.norm on 1-D input).
template <typename T> inline typename Vector<T>::Real norm(const Vector<T>& x) {
    return default_workspace<T>().nrm2(x);
}

/// Frobenius norm of a matrix.
template <typename T> inline typename Matrix<T>::Real norm(const Matrix<T>& A) {
    Vector<T> flat(A.size());
    for (typename Matrix<T>::Index i = 0; i < A.size(); ++i)
        flat(i) = A.data()[static_cast<std::size_t>(i)];
    return default_workspace<T>().nrm2(flat);
}

/// Frobenius norm alias.
template <typename T> inline typename Matrix<T>::Real frobenius_norm(const Matrix<T>& A) {
    return norm(A);
}

/// Trace of a square matrix (numpy.trace).
template <typename T> inline T trace(const Matrix<T>& A) {
    if (A.rows() != A.cols()) {
        throw Error("trace", Status::DimensionMismatch, 0, "matrix must be square");
    }
    T sum{};
    for (typename Matrix<T>::Index i = 0; i < A.rows(); ++i)
        sum += A(i, i);
    return sum;
}

namespace detail {
/// d / |d|, with infinite components treated as +-1 (and the finite components
/// of an infinite value as 0), so an infinite pivot keeps its sign instead of
/// giving Inf / Inf = NaN.
template <typename R> inline R inf_unit(R x) {
    if (std::isinf(x))
        return std::copysign(R(1), x);
    return std::isnan(x) ? x : R(0);
}
/// At least double precision, so a float complex modulus cannot overflow.
template <typename R> using wide_t = std::conditional_t<(sizeof(R) < sizeof(double)), double, R>;
/// |d| in wide_t precision.
template <typename T> inline auto modulus(T d) {
    if constexpr (ScalarTraits<T>::is_complex) {
        using W = wide_t<typename T::value_type>;
        return std::hypot(W(d.real()), W(d.imag()));
    } else {
        return std::abs(wide_t<T>(d));
    }
}
template <typename T> inline T unit_of(T d) {
    if constexpr (ScalarTraits<T>::is_complex) {
        using R = typename T::value_type;
        using W = wide_t<R>;
        W re = d.real(), im = d.imag();
        if (std::isinf(re) || std::isinf(im)) {
            re = inf_unit(re);
            im = inf_unit(im);
        }
        // Scale by the larger component first, so a finite value whose
        // modulus overflows (1.5e308+1.5e308i) still has a direction.
        const W big = std::max(std::abs(re), std::abs(im));
        if (big > W(0) && std::isfinite(big)) {
            re /= big;
            im /= big;
        }
        const W a = std::hypot(re, im);
        return T(R(re / a), R(im / a));
    } else {
        return std::isnan(d) ? d : std::copysign(T(1), d);
    }
}
} // namespace detail

/// Returns (sign, log|det|) (numpy.linalg.slogdet).
template <typename T> inline std::pair<T, typename Matrix<T>::Real> slogdet(const Matrix<T>& A) {
    using Real = typename Matrix<T>::Real;
    using Index = typename Matrix<T>::Index;
    if (A.rows() != A.cols()) {
        throw Error("slogdet", Status::DimensionMismatch, 0, "matrix must be square");
    }
    LUFactor<T> f(A, default_workspace<T>(), /*check=*/false, 1);
    const Real neg_inf = -std::numeric_limits<Real>::infinity();
    // The LU runs to completion past a zero pivot (no check), so every pivot
    // is inspected: a NaN pivot makes the result NaN even when another pivot
    // is zero (as in Julia, where -Inf + NaN is NaN).
    Matrix<T> factors = f.factors();
    T sign(1);
    Real logabs(0);
    bool zero = false, nan = false;
    for (Index i = 0; i < A.rows(); ++i) {
        T d = factors(i, i);
        // d != d when any component is NaN; |Inf+NaN i| is +Inf, so the NaN
        // would not reach logabs.
        if (d != d)
            nan = true;
        const auto ad = detail::modulus(d);
        if (ad == 0) {
            zero = true;
            continue;
        }
        logabs += static_cast<Real>(std::log(ad));
        sign *= detail::unit_of(d);
    }
    // A zero pivot with an infinite one is NaN too (-Inf + Inf, as in Julia).
    if (nan || std::isnan(logabs) || (zero && logabs == std::numeric_limits<Real>::infinity())) {
        const Real qnan = std::numeric_limits<Real>::quiet_NaN();
        if constexpr (detail::ScalarTraits<T>::is_complex)
            return {T(qnan, qnan), qnan};
        else
            return {T(qnan), qnan};
    }
    if (zero)
        return {T{}, neg_inf};
    std::vector<std::size_t> p = f.P();
    std::size_t parity = 0;
    for (std::size_t i = 0; i < p.size(); ++i)
        for (std::size_t j = i + 1; j < p.size(); ++j)
            if (p[i] > p[j])
                parity ^= 1;
    if (parity)
        sign = -sign;
    return {sign, logabs};
}

/// Alias for slogdet (kept at top level for symmetry with det/inv/solve).
template <typename T> inline std::pair<T, typename Matrix<T>::Real> logdet(const Matrix<T>& A) {
    return slogdet(A);
}

/// NumPy `numpy.linalg`-style namespace. Uses array return values and tuples,
/// while `jabr::cholesky`, `jabr::lu`, `jabr::qr`, etc. return LinearAlgebra
/// factor objects.
namespace linalg {

using jabr::det;
using jabr::dot;
using jabr::eigvals;
using jabr::inner;
using jabr::inv;
using jabr::matmul;
using jabr::norm;
using jabr::outer;
using jabr::slogdet;
using jabr::solve;
using jabr::svdvals;
using jabr::trace;
using jabr::vdot;

/// Lower Cholesky factor L (or U when lower == false).
template <typename T> inline Matrix<T> cholesky(const Matrix<T>& A, bool lower = true) {
    auto f = A.cholesky();
    return lower ? f.L() : f.U();
}

/// Reduced QR factors (Q, R).
template <typename T> inline std::pair<Matrix<T>, Matrix<T>> qr(const Matrix<T>& A) {
    auto f = A.qr();
    return {f.Q(), f.R()};
}

/// Pivoted QR factors (Q, R, p) with 0-based column permutation p.
template <typename T>
inline std::tuple<Matrix<T>, Matrix<T>, std::vector<std::size_t>> qr_pivoted(const Matrix<T>& A) {
    auto f = A.qr(true);
    return {f.Q(), f.R(), f.P()};
}

/// LU factors (P, L, U) with P * L * U == A.
template <typename T> inline std::tuple<Matrix<T>, Matrix<T>, Matrix<T>> lu(const Matrix<T>& A) {
    auto f = A.lu();
    const auto p = f.P();
    Matrix<T> P = Matrix<T>::zeros(A.rows(), A.rows());
    for (std::size_t i = 0; i < p.size(); ++i)
        P(static_cast<typename Matrix<T>::Index>(p[i]), static_cast<typename Matrix<T>::Index>(i)) =
            T(1);
    return {P, f.L(), f.U()};
}

/// LQ factors (L, Q) with A == L * Q.
template <typename T> inline std::pair<Matrix<T>, Matrix<T>> lq(const Matrix<T>& A) {
    auto f = A.lq();
    return {f.L(), f.Q()};
}

/// LDLT factors (L, D, p) with A[p, p] == L * D * L^H.
template <typename T>
inline std::tuple<Matrix<T>, Matrix<T>, std::vector<std::size_t>> ldlt(const Matrix<T>& A) {
    auto f = A.ldlt();
    return {f.L(), f.D(), f.P()};
}

/// Solves a triangular system with a vector right-hand side.
template <typename T>
inline Vector<T> solve_triangular(const Matrix<T>& A, const Vector<T>& b, bool lower = false,
                                  Op op = Op::N, bool unit = false) {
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
inline Matrix<T> solve_triangular(const Matrix<T>& A, const Matrix<T>& B, bool lower = false,
                                  Op op = Op::N, bool unit = false) {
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

/// General eigenpairs (w, v) with complex values and unit-norm complex
/// eigenvectors in the columns of v (numpy.linalg.eig).
template <typename T>
inline std::pair<Vector<typename detail::ScalarTraits<T>::Complex>,
                 Matrix<typename detail::ScalarTraits<T>::Complex>>
eig(const Matrix<T>& A) {
    auto f = A.eigen();
    return {f.values(), f.vectors()};
}

/// Symmetric/Hermitian eigenpairs (w, v) with real ascending w; reads the
/// lower triangle unless `lower == false` (numpy.linalg.eigh, UPLO="L").
template <typename T>
inline std::pair<Vector<typename Matrix<T>::Real>, Matrix<T>> eigh(const Matrix<T>& A,
                                                                   bool lower = true) {
    auto f = A.eigen_sym(lower);
    return {f.values(), f.vectors()};
}

/// Real ascending eigenvalues of a symmetric/Hermitian matrix
/// (numpy.linalg.eigvalsh, UPLO="L").
template <typename T>
inline Vector<typename Matrix<T>::Real> eigvalsh(const Matrix<T>& A, bool lower = true) {
    return jabr::eigvals_sym(A, lower);
}

/// SVD factors (U, S, Vh) with A == U[:, :k] * diag(S) * Vh[:k, :]; square U
/// and Vh unless `full_matrices == false` (numpy.linalg.svd).
template <typename T>
inline std::tuple<Matrix<T>, Vector<typename Matrix<T>::Real>, Matrix<T>>
svd(const Matrix<T>& A, bool full_matrices = true) {
    auto f = A.svd(full_matrices);
    return {f.U(), f.S(), f.Vt()};
}

/// 2-norm condition number sigma_max / sigma_min (numpy.linalg.cond); +inf
/// when sigma_min is exactly zero.
template <typename T> inline typename Matrix<T>::Real cond(const Matrix<T>& A) {
    using Real = typename Matrix<T>::Real;
    const auto s = jabr::svdvals(A);
    if (s.size() == 0)
        throw Error("cond", Status::InvalidArgument, 0, "cond of an empty matrix");
    const Real smin = s[s.size() - 1];
    return smin == Real(0) ? std::numeric_limits<Real>::infinity() : s[0] / smin;
}

/// Number of singular values above `tol` (numpy.linalg.matrix_rank). A
/// negative `tol` selects S.max() * max(m, n) * eps.
template <typename T>
inline std::size_t matrix_rank(const Matrix<T>& A, typename Matrix<T>::Real tol = -1) {
    using Real = typename Matrix<T>::Real;
    if (std::isnan(static_cast<double>(tol)))
        throw Error("matrix_rank", Status::InvalidArgument, 0, "tol is NaN");
    const auto s = jabr::svdvals(A);
    if (s.size() == 0)
        return 0;
    if (tol < Real(0))
        tol = s[0] * static_cast<Real>(std::max(A.rows(), A.cols())) *
              std::numeric_limits<Real>::epsilon();
    std::size_t r = 0;
    for (typename Matrix<T>::Index i = 0; i < s.size(); ++i)
        if (s[i] > tol)
            ++r;
    return r;
}

/// Moore-Penrose pseudo-inverse via the thin SVD; singular values at or below
/// rcond * S.max() are treated as zero; a negative rcond selects NumPy's default
/// 1e-15 (numpy.linalg.pinv).
template <typename T>
inline Matrix<T> pinv(const Matrix<T>& A, typename Matrix<T>::Real rcond = -1) {
    if (std::isnan(static_cast<double>(rcond)))
        throw Error("pinv", Status::InvalidArgument, 0, "rcond is NaN");
    using Real = typename Matrix<T>::Real;
    using Index = typename Matrix<T>::Index;
    auto f = A.svd(false);
    const auto& s = f.S();
    if (rcond < Real(0))
        rcond = static_cast<Real>(1e-15);
    const Real cutoff = s.size() == 0 ? Real(0) : rcond * s[0];
    // pinv(A) = V * diag(1/S) * U^H
    Matrix<T> v = f.V();
    for (Index j = 0; j < s.size(); ++j) {
        const T scale = s[j] > cutoff ? T(Real(1) / s[j]) : T{};
        for (Index i = 0; i < v.rows(); ++i)
            v(i, j) *= scale;
    }
    return default_workspace<T>().mul(v, f.U().adjoint());
}

} // namespace linalg

} // namespace jabr

#endif // JABR_CPP_NUMPY_HPP
