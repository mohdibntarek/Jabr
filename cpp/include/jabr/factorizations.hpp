#ifndef JABR_CPP_FACTORIZATIONS_HPP
#define JABR_CPP_FACTORIZATIONS_HPP

// Dense Cholesky, LDLT, LU, QR and LQ factorizations plus eigen and singular
// value decompositions, with a LinearAlgebra-inspired API.

#include "matrix.hpp"

#include <algorithm>
#include <complex>
#include <limits>
#include <utility>

namespace jabr {
namespace detail {

template <typename T>
inline Matrix<T> from_col_major_buf(const std::vector<T>& buf, std::size_t rows, std::size_t cols) {
    Matrix<T> out(static_cast<typename Matrix<T>::Index>(rows),
                  static_cast<typename Matrix<T>::Index>(cols));
    const std::size_t ld = rows == 0 ? 1 : rows;
    for (std::size_t j = 0; j < cols; ++j)
        for (std::size_t i = 0; i < rows; ++i)
            out(static_cast<typename Matrix<T>::Index>(i),
                static_cast<typename Matrix<T>::Index>(j)) = buf[j * ld + i];
    return out;
}

template <typename T>
inline RawMatrix col_major_desc(std::vector<T>& buf, std::size_t rows, std::size_t cols) {
    return {buf.empty() ? nullptr : static_cast<void*>(buf.data()), rows, cols,
            rows == 0 ? 1 : rows, COL_MAJOR};
}

template <typename T>
inline void trsm_desc(const Workspace<T>& ws, const RawMatrix& A, Matrix<T>& work, T alpha,
                      bool upper, Op op, bool unit, std::size_t threads) {
    RawMatrix w = Workspace<T>::matrix_desc(work);
    int status = ws.api().trsm(ws.handle(), &A, upper ? 1 : 0, op_code(op), unit ? 1 : 0, &w,
                               &alpha, 1, threads == 0 ? 1 : threads);
    check_status(status, "Trsm");
}

template <typename T>
inline void trmm_desc(const Workspace<T>& ws, const RawMatrix& A, Matrix<T>& work, T alpha,
                      bool upper, Op op, bool unit, std::size_t threads) {
    RawMatrix w = Workspace<T>::matrix_desc(work);
    int status = ws.api().trmm(ws.handle(), &A, upper ? 1 : 0, op_code(op), unit ? 1 : 0, &w,
                               &alpha, 1, threads == 0 ? 1 : threads);
    check_status(status, "Trmm");
}

template <typename T>
inline void apply_qr_reflector(Matrix<T>& y, std::size_t idx, const Matrix<T>& data,
                               const std::vector<T>& tau) {
    using Index = typename Matrix<T>::Index;
    const T t = tau[idx];
    if (t == T{})
        return;
    const std::size_t m = static_cast<std::size_t>(y.rows());
    if (idx >= m)
        return;
    const std::size_t nr = m - idx;
    std::vector<T> v(nr, T{});
    v[0] = T(1);
    for (std::size_t i = 1; i < nr; ++i)
        v[i] = data(static_cast<Index>(idx + i), static_cast<Index>(idx));
    const std::size_t ncols = static_cast<std::size_t>(y.cols());
    std::vector<T> w(ncols, T{});
    for (std::size_t j = 0; j < ncols; ++j) {
        T sum{};
        for (std::size_t i = 0; i < nr; ++i) {
            sum += conj_value(v[i]) * y(static_cast<Index>(idx + i), static_cast<Index>(j));
        }
        w[j] = t * sum;
    }
    for (std::size_t i = 0; i < nr; ++i)
        for (std::size_t j = 0; j < ncols; ++j) {
            auto& cell = y(static_cast<Index>(idx + i), static_cast<Index>(j));
            cell -= v[i] * w[j];
        }
}

template <typename T> inline Matrix<T> make_row_major_copy(const Matrix<T>& m) {
    return m;
}

} // namespace detail

// ===========================================================================
// Cholesky factorization
// ===========================================================================

template <typename T> class CholeskyFactor {
  public:
    using Real = typename detail::ScalarTraits<T>::Real;
    using Index = typename Matrix<T>::Index;

    /// Factors on the calling thread's default workspace; later solves use the
    /// default workspace of whichever thread calls them.
    explicit CholeskyFactor(const Matrix<T>& A) : CholeskyFactor(A, default_workspace<T>()) {
        ws_ = nullptr;
    }
    CholeskyFactor(const Matrix<T>& A, Workspace<T>& ws, bool lower = false, bool check = true,
                   std::size_t threads = 1)
        : ws_(&ws), n_(static_cast<std::size_t>(A.rows())), threads_(threads == 0 ? 1 : threads) {
        if (A.rows() != A.cols()) {
            throw Error("Cholesky", Status::DimensionMismatch, 0, "input must be square");
        }
        const std::size_t n = n_;
        std::vector<T> raw(n * n, T{});
        detail::RawMatrix ad = Workspace<T>::matrix_desc(A);
        detail::RawMatrix ld = detail::col_major_desc(raw, n, n);
        std::size_t info = 0;
        int status = wsref().api().cholesky_factor(wsref().handle(), &ad, &ld, lower ? 0 : 1, 1,
                                                   check ? 1 : 0, threads_, &info);
        detail::check_status(status, "Cholesky", info);
        data_ = detail::from_col_major_buf(raw, n, n);
        info_ = info;
    }

    bool success() const { return info_ == 0; }
    std::size_t info() const { return info_; }
    Index rows() const { return data_.rows(); }
    Index cols() const { return data_.cols(); }
    Matrix<T> factors() const { return data_; }

    Matrix<T> L() const {
        Matrix<T> out(static_cast<Index>(n_), static_cast<Index>(n_));
        for (std::size_t i = 0; i < n_; ++i)
            for (std::size_t j = 0; j <= i; ++j)
                out(static_cast<Index>(i), static_cast<Index>(j)) =
                    data_(static_cast<Index>(i), static_cast<Index>(j));
        return out;
    }

    Matrix<T> U() const { return L().adjoint(); }

    Matrix<T> solve(const Matrix<T>& b) const {
        if (static_cast<std::size_t>(b.rows()) != n_) {
            throw Error("Cholesky.Solve", Status::DimensionMismatch, 0,
                        "right-hand side has wrong number of rows");
        }
        Matrix<T> work = b;
        solveWork(work);
        return work;
    }

    Vector<T> solve(const Vector<T>& b) const {
        if (static_cast<std::size_t>(b.size()) != n_) {
            throw Error("Cholesky.Solve", Status::DimensionMismatch, 0,
                        "right-hand side has wrong length");
        }
        Matrix<T> work(static_cast<Index>(n_), 1);
        for (std::size_t i = 0; i < n_; ++i)
            work(static_cast<Index>(i), 0) = b(static_cast<Index>(i));
        solveWork(work);
        Vector<T> out(static_cast<Index>(n_));
        for (std::size_t i = 0; i < n_; ++i)
            out(static_cast<Index>(i)) = work(static_cast<Index>(i), 0);
        return out;
    }

    Matrix<T> reconstruct() const {
        Matrix<T> l = L();
        return wsref().mul(l, l.adjoint());
    }

    T det() const {
        T d(1);
        for (std::size_t i = 0; i < n_; ++i)
            d *= data_(static_cast<Index>(i), static_cast<Index>(i));
        return d * d;
    }

  private:
    void solveWork(Matrix<T>& work) const {
        const detail::RawMatrix ad = Workspace<T>::matrix_desc(data_);
        detail::trsm_desc(wsref(), ad, work, T(1), false, Op::N, false, threads_);
        constexpr Op op = detail::ScalarTraits<T>::is_complex ? Op::C : Op::T;
        detail::trsm_desc(wsref(), ad, work, T(1), false, op, false, threads_);
    }

    // Null when created on a default workspace: never keep another thread's
    // thread_local workspace (it is not thread-safe and dies with its thread).
    Workspace<T>& wsref() const { return ws_ ? *ws_ : default_workspace<T>(); }
    Workspace<T>* ws_;
    std::size_t n_;
    std::size_t info_ = 0;
    std::size_t threads_;
    Matrix<T> data_;
};

// ===========================================================================
// LDLT
// ===========================================================================

template <typename T> class LDLTFactor {
  public:
    using Index = typename Matrix<T>::Index;

    /// Factors on the calling thread's default workspace; later solves use the
    /// default workspace of whichever thread calls them.
    explicit LDLTFactor(const Matrix<T>& A) : LDLTFactor(A, default_workspace<T>()) {
        ws_ = nullptr;
    }
    LDLTFactor(const Matrix<T>& A, Workspace<T>& ws, bool lower = false, bool unpivoted = false,
               bool check = true, std::size_t threads = 1)
        : ws_(&ws), n_(static_cast<std::size_t>(A.rows())), threads_(threads == 0 ? 1 : threads) {
        if (A.rows() != A.cols()) {
            throw Error("LDLT", Status::DimensionMismatch, 0, "input must be square");
        }
        const std::size_t n = n_;
        herm_ = detail::ScalarTraits<T>::is_complex;
        std::vector<T> lraw(n * n, T{});
        std::vector<T> draw(n * n, T{});
        detail::RawMatrix ad = Workspace<T>::matrix_desc(A);
        detail::RawMatrix ld = detail::col_major_desc(lraw, n, n);
        detail::RawMatrix dd = detail::col_major_desc(draw, n, n);
        std::vector<std::size_t> perm(n, 0);
        perm_.resize(n);
        for (std::size_t i = 0; i < n; ++i)
            perm_[i] = i;
        std::vector<unsigned char> block2(n, 0);
        std::size_t info = 0;
        int status;
        if (unpivoted) {
            status = wsref().api().ldlt_unpivoted_factor_0b(
                wsref().handle(), &ad, &ld, &dd, perm.data(), block2.data(), lower ? 0 : 1,
                herm_ ? 1 : 0, check ? 1 : 0, threads_, &info);
        } else {
            status = wsref().api().ldlt_factor_0b(wsref().handle(), &ad, &ld, &dd, perm.data(),
                                                  block2.data(), lower ? 0 : 1, herm_ ? 1 : 0,
                                                  check ? 1 : 0, threads_, &info);
        }
        detail::check_status(status, "LDLT", info);
        lraw_ = detail::from_col_major_buf(lraw, n, n);
        d_ = detail::from_col_major_buf(draw, n, n);
        for (std::size_t i = 0; i < n; ++i)
            perm_[i] = perm[i];
        block2_.resize(n);
        for (std::size_t i = 0; i < n; ++i)
            block2_[i] = block2[i] != 0;
        info_ = info;
    }

    bool success() const { return info_ == 0; }
    std::size_t info() const { return info_; }
    bool hermitian() const { return herm_; }
    Matrix<T> D() const { return d_; }
    std::vector<std::size_t> P() const { return perm_; }
    std::vector<bool> block2() const { return block2_; }

    Matrix<T> L() const {
        Matrix<T> out(static_cast<Index>(n_), static_cast<Index>(n_));
        for (std::size_t i = 0; i < n_; ++i) {
            out(static_cast<Index>(i), static_cast<Index>(i)) = T(1);
            for (std::size_t j = 0; j < i; ++j)
                out(static_cast<Index>(i), static_cast<Index>(j)) =
                    lraw_(static_cast<Index>(i), static_cast<Index>(j));
        }
        return out;
    }
    Matrix<T> U() const { return L().adjoint(); }

    Matrix<T> solve(const Matrix<T>& b) const {
        if (static_cast<std::size_t>(b.rows()) != n_)
            throw Error("LDLT.Solve", Status::DimensionMismatch, 0, "wrong RHS rows");
        return solveWork(b);
    }
    Vector<T> solve(const Vector<T>& b) const {
        if (static_cast<std::size_t>(b.size()) != n_)
            throw Error("LDLT.Solve", Status::DimensionMismatch, 0, "wrong RHS length");
        Matrix<T> work(static_cast<Index>(n_), 1);
        for (std::size_t i = 0; i < n_; ++i)
            work(static_cast<Index>(i), 0) = b(static_cast<Index>(i));
        Matrix<T> out = solveWork(work);
        Vector<T> v(static_cast<Index>(n_));
        for (std::size_t i = 0; i < n_; ++i)
            v(static_cast<Index>(i)) = out(static_cast<Index>(i), 0);
        return v;
    }

    Matrix<T> reconstruct() const {
        Matrix<T> l = L();
        Matrix<T> ld = wsref().mul(l, d_);
        Matrix<T> rhs = herm_ ? l.adjoint() : l.transpose();
        Matrix<T> a = wsref().mul(ld, rhs);
        Matrix<T> out(static_cast<Index>(n_), static_cast<Index>(n_));
        for (std::size_t i = 0; i < n_; ++i)
            for (std::size_t j = 0; j < n_; ++j)
                out(static_cast<Index>(perm_[i]), static_cast<Index>(perm_[j])) =
                    a(static_cast<Index>(i), static_cast<Index>(j));
        return out;
    }

    T det() const {
        T d(1);
        std::size_t k = 0;
        while (k < n_) {
            if (block2_[k]) {
                T a = d_(static_cast<Index>(k), static_cast<Index>(k));
                T c = d_(static_cast<Index>(k + 1), static_cast<Index>(k + 1));
                T b1 = d_(static_cast<Index>(k + 1), static_cast<Index>(k));
                T b2 = d_(static_cast<Index>(k), static_cast<Index>(k + 1));
                d *= (a * c - b1 * b2);
                k += 2;
            } else {
                d *= d_(static_cast<Index>(k), static_cast<Index>(k));
                k += 1;
            }
        }
        return d;
    }

  private:
    void solveD(Matrix<T>& work) const {
        std::size_t k = 0;
        while (k < n_) {
            if (block2_[k]) {
                T a = d_(static_cast<Index>(k), static_cast<Index>(k));
                T c = d_(static_cast<Index>(k + 1), static_cast<Index>(k + 1));
                T b = d_(static_cast<Index>(k + 1), static_cast<Index>(k));
                if (b == T{}) {
                    if (a == T{} || c == T{})
                        throw Error("LDLT.Solve", Status::Singular, k + 1, "singular 2x2 block");
                    for (Index j = 0; j < work.cols(); ++j) {
                        work(static_cast<Index>(k), j) /= a;
                        work(static_cast<Index>(k + 1), j) /= c;
                    }
                } else {
                    T bbar = herm_ ? detail::conj_value(b) : b;
                    T pp = a / b;
                    T qq = c / bbar;
                    T den = pp * qq - T(1);
                    if (den == T{})
                        throw Error("LDLT.Solve", Status::Singular, k + 1, "singular 2x2 block");
                    T t = T(1) / den;
                    for (Index j = 0; j < work.cols(); ++j) {
                        T y1 = work(static_cast<Index>(k), j);
                        T y2 = work(static_cast<Index>(k + 1), j);
                        work(static_cast<Index>(k), j) = t * (qq * (y1 / b) - y2 / b);
                        work(static_cast<Index>(k + 1), j) = t * (pp * (y2 / bbar) - y1 / bbar);
                    }
                }
                k += 2;
            } else {
                T d = d_(static_cast<Index>(k), static_cast<Index>(k));
                if (d == T{})
                    throw Error("LDLT.Solve", Status::Singular, k + 1, "singular pivot");
                for (Index j = 0; j < work.cols(); ++j)
                    work(static_cast<Index>(k), j) /= d;
                k += 1;
            }
        }
    }

    Matrix<T> solveWork(const Matrix<T>& input) const {
        Matrix<T> work = input;
        bool permuted = false;
        for (std::size_t i = 0; i < n_; ++i)
            if (perm_[i] != i)
                permuted = true;
        if (permuted) {
            Matrix<T> pw(static_cast<Index>(n_), work.cols());
            for (std::size_t i = 0; i < n_; ++i)
                for (Index j = 0; j < work.cols(); ++j)
                    pw(static_cast<Index>(i), j) = work(static_cast<Index>(perm_[i]), j);
            work = pw;
        }
        const detail::RawMatrix ldesc = Workspace<T>::matrix_desc(lraw_);
        detail::trsm_desc(wsref(), ldesc, work, T(1), false, Op::N, true, threads_);
        solveD(work);
        detail::trsm_desc(wsref(), ldesc, work, T(1), false, herm_ ? Op::C : Op::T, true, threads_);
        if (permuted) {
            Matrix<T> out(static_cast<Index>(n_), work.cols());
            for (std::size_t i = 0; i < n_; ++i)
                for (Index j = 0; j < work.cols(); ++j)
                    out(static_cast<Index>(perm_[i]), j) = work(static_cast<Index>(i), j);
            return out;
        }
        return work;
    }

    // Null when created on a default workspace: never keep another thread's
    // thread_local workspace (it is not thread-safe and dies with its thread).
    Workspace<T>& wsref() const { return ws_ ? *ws_ : default_workspace<T>(); }
    Workspace<T>* ws_;
    std::size_t n_;
    bool herm_ = false;
    std::size_t info_ = 0;
    std::size_t threads_;
    std::vector<std::size_t> perm_;
    std::vector<bool> block2_;
    Matrix<T> lraw_;
    Matrix<T> d_;
};

// ===========================================================================
// LU
// ===========================================================================

template <typename T> class LUFactor {
  public:
    using Index = typename Matrix<T>::Index;

    /// Factors on the calling thread's default workspace; later solves use the
    /// default workspace of whichever thread calls them.
    explicit LUFactor(const Matrix<T>& A) : LUFactor(A, default_workspace<T>()) { ws_ = nullptr; }
    LUFactor(const Matrix<T>& A, Workspace<T>& ws, bool check = true, std::size_t threads = 1)
        : ws_(&ws), m_(static_cast<std::size_t>(A.rows())), n_(static_cast<std::size_t>(A.cols())),
          threads_(threads == 0 ? 1 : threads) {
        const std::size_t m = m_, n = n_, k = std::min(m, n);
        std::vector<T> raw(m * n, T{});
        detail::RawMatrix ad = Workspace<T>::matrix_desc(A);
        detail::RawMatrix od = detail::col_major_desc(raw, m, n);
        std::vector<std::size_t> piv(k, 0);
        std::size_t info = 0;
        int status = wsref().api().lu_factor_0b(wsref().handle(), &ad, &od, piv.data(),
                                                check ? 1 : 0, threads_, &info);
        detail::check_status(status, "LU", info);
        data_ = detail::from_col_major_buf(raw, m, n);
        piv_ = piv;
        p_.resize(m);
        for (std::size_t i = 0; i < m; ++i)
            p_[i] = i;
        for (std::size_t i = 0; i < k; ++i) {
            if (piv_[i] >= m)
                throw Error("LU", Status::InvalidArgument, 0, "invalid pivot");
            std::swap(p_[i], p_[piv_[i]]);
        }
        info_ = info;
    }

    bool success() const { return info_ == 0; }
    std::size_t info() const { return info_; }
    Index rows() const { return data_.rows(); }
    Index cols() const { return data_.cols(); }
    std::vector<std::size_t> P() const { return p_; }
    std::vector<std::size_t> ipiv() const { return piv_; }
    Matrix<T> factors() const { return data_; }

    Matrix<T> L() const {
        const std::size_t k = std::min(m_, n_);
        Matrix<T> out(static_cast<Index>(m_), static_cast<Index>(k));
        for (std::size_t i = 0; i < m_; ++i)
            for (std::size_t j = 0; j < k; ++j) {
                if (i == j)
                    out(static_cast<Index>(i), static_cast<Index>(j)) = T(1);
                else if (i > j)
                    out(static_cast<Index>(i), static_cast<Index>(j)) =
                        data_(static_cast<Index>(i), static_cast<Index>(j));
            }
        return out;
    }

    Matrix<T> U() const {
        const std::size_t k = std::min(m_, n_);
        Matrix<T> out(static_cast<Index>(k), static_cast<Index>(n_));
        for (std::size_t i = 0; i < k; ++i)
            for (std::size_t j = i; j < n_; ++j)
                out(static_cast<Index>(i), static_cast<Index>(j)) =
                    data_(static_cast<Index>(i), static_cast<Index>(j));
        return out;
    }

    Matrix<T> solve(const Matrix<T>& b) const {
        if (m_ != n_)
            throw Error("LU.Solve", Status::DimensionMismatch, 0, "LU factor is not square");
        if (static_cast<std::size_t>(b.rows()) != n_)
            throw Error("LU.Solve", Status::DimensionMismatch, 0, "wrong RHS rows");
        Matrix<T> work = b;
        solveWork(work);
        return work;
    }

    Vector<T> solve(const Vector<T>& b) const {
        if (m_ != n_)
            throw Error("LU.Solve", Status::DimensionMismatch, 0, "LU factor is not square");
        if (static_cast<std::size_t>(b.size()) != n_)
            throw Error("LU.Solve", Status::DimensionMismatch, 0, "wrong RHS length");
        Matrix<T> work(static_cast<Index>(n_), 1);
        for (std::size_t i = 0; i < n_; ++i)
            work(static_cast<Index>(i), 0) = b(static_cast<Index>(i));
        solveWork(work);
        Vector<T> out(static_cast<Index>(n_));
        for (std::size_t i = 0; i < n_; ++i)
            out(static_cast<Index>(i)) = work(static_cast<Index>(i), 0);
        return out;
    }

    Matrix<T> inv() const { return solve(Matrix<T>::identity(static_cast<Index>(n_))); }

    Matrix<T> reconstruct() const {
        Matrix<T> lu = wsref().mul(L(), U());
        Matrix<T> out(static_cast<Index>(m_), static_cast<Index>(n_));
        for (std::size_t i = 0; i < m_; ++i)
            for (std::size_t j = 0; j < n_; ++j)
                out(static_cast<Index>(p_[i]), static_cast<Index>(j)) =
                    lu(static_cast<Index>(i), static_cast<Index>(j));
        return out;
    }

    T det() const {
        if (m_ != n_)
            throw Error("LU.Det", Status::DimensionMismatch, 0, "LU factor is not square");
        T d(1);
        for (std::size_t i = 0; i < n_; ++i)
            d *= data_(static_cast<Index>(i), static_cast<Index>(i));
        std::size_t parity = 0;
        for (std::size_t i = 0; i < p_.size(); ++i)
            for (std::size_t j = i + 1; j < p_.size(); ++j)
                if (p_[i] > p_[j])
                    parity ^= 1;
        if (parity)
            d = -d;
        return d;
    }

  private:
    void solveWork(Matrix<T>& work) const {
        for (std::size_t i = 0; i < n_; ++i) {
            std::size_t q = piv_[i];
            if (q != i) {
                for (Index j = 0; j < work.cols(); ++j) {
                    T tmp = work(static_cast<Index>(i), j);
                    work(static_cast<Index>(i), j) = work(static_cast<Index>(q), j);
                    work(static_cast<Index>(q), j) = tmp;
                }
            }
        }
        const detail::RawMatrix ad = Workspace<T>::matrix_desc(data_);
        detail::trsm_desc(wsref(), ad, work, T(1), false, Op::N, true, threads_);
        detail::trsm_desc(wsref(), ad, work, T(1), true, Op::N, false, threads_);
    }

    // Null when created on a default workspace: never keep another thread's
    // thread_local workspace (it is not thread-safe and dies with its thread).
    Workspace<T>& wsref() const { return ws_ ? *ws_ : default_workspace<T>(); }
    Workspace<T>* ws_;
    std::size_t m_;
    std::size_t n_;
    std::size_t info_ = 0;
    std::size_t threads_;
    std::vector<std::size_t> piv_;
    std::vector<std::size_t> p_;
    Matrix<T> data_;
};

// ===========================================================================
// QR
// ===========================================================================

template <typename T> class QRFactor {
  public:
    using Index = typename Matrix<T>::Index;

    /// Factors on the calling thread's default workspace; later solves use the
    /// default workspace of whichever thread calls them.
    explicit QRFactor(const Matrix<T>& A, bool pivot = false)
        : QRFactor(A, default_workspace<T>(), pivot, 1) {
        ws_ = nullptr;
    }
    QRFactor(const Matrix<T>& A, Workspace<T>& ws, bool pivot = false, std::size_t threads = 1)
        : ws_(&ws), m_(static_cast<std::size_t>(A.rows())), n_(static_cast<std::size_t>(A.cols())),
          pivoted_(pivot), threads_(threads == 0 ? 1 : threads) {
        const std::size_t m = m_, n = n_, k = std::min(m, n);
        std::vector<T> raw(m * n, T{});
        detail::RawMatrix ad = Workspace<T>::matrix_desc(A);
        detail::RawMatrix od = detail::col_major_desc(raw, m, n);
        tau_.assign(k, T{});
        piv_.assign(n, 0);
        std::size_t info = 0;
        int status = wsref().api().qr_factor_0b(wsref().handle(), &ad, &od, tau_.data(),
                                                piv_.data(), pivot ? 1 : 0, threads_, &info);
        detail::check_status(status, "QR", info);
        data_ = detail::from_col_major_buf(raw, m, n);
        info_ = info;
    }

    bool success() const { return info_ == 0; }
    std::size_t info() const { return info_; }
    Index rows() const { return static_cast<Index>(m_); }
    Index cols() const { return static_cast<Index>(n_); }
    bool pivoted() const { return pivoted_; }
    std::vector<std::size_t> P() const { return piv_; }
    Matrix<T> factors() const { return data_; }
    std::vector<T> tau() const { return tau_; }

    Matrix<T> R() const {
        const std::size_t k = std::min(m_, n_);
        Matrix<T> out(static_cast<Index>(k), static_cast<Index>(n_));
        for (std::size_t i = 0; i < k; ++i)
            for (std::size_t j = i; j < n_; ++j)
                out(static_cast<Index>(i), static_cast<Index>(j)) =
                    data_(static_cast<Index>(i), static_cast<Index>(j));
        return out;
    }

    Matrix<T> Q() const {
        const std::size_t k = std::min(m_, n_);
        return qCols(k);
    }
    Matrix<T> QFull() const { return qCols(m_); }

    Matrix<T> solve(const Matrix<T>& b) const {
        if (m_ < n_)
            throw Error("QR.Solve", Status::DimensionMismatch, 0, "QR solve requires rows >= cols");
        if (static_cast<std::size_t>(b.rows()) != m_)
            throw Error("QR.Solve", Status::DimensionMismatch, 0, "wrong RHS rows");
        Matrix<T> work = b;
        return solveWork(work);
    }

    Vector<T> solve(const Vector<T>& b) const {
        if (m_ < n_)
            throw Error("QR.Solve", Status::DimensionMismatch, 0, "QR solve requires rows >= cols");
        if (static_cast<std::size_t>(b.size()) != m_)
            throw Error("QR.Solve", Status::DimensionMismatch, 0, "wrong RHS length");
        Matrix<T> work(static_cast<Index>(m_), 1);
        for (std::size_t i = 0; i < m_; ++i)
            work(static_cast<Index>(i), 0) = b(static_cast<Index>(i));
        Matrix<T> out = solveWork(work);
        Vector<T> v(static_cast<Index>(n_));
        for (std::size_t i = 0; i < n_; ++i)
            v(static_cast<Index>(i)) = out(static_cast<Index>(i), 0);
        return v;
    }

    Matrix<T> reconstruct() const {
        const std::size_t k = std::min(m_, n_);
        Matrix<T> q = qCols(k);
        Matrix<T> r = R();
        Matrix<T> a = wsref().mul(q, r);
        if (!pivoted_)
            return a;
        Matrix<T> out(static_cast<Index>(m_), static_cast<Index>(n_));
        for (std::size_t i = 0; i < m_; ++i)
            for (std::size_t j = 0; j < n_; ++j) {
                if (piv_[j] >= n_)
                    throw Error("QR", Status::InvalidArgument, 0, "invalid permutation");
                out(static_cast<Index>(i), static_cast<Index>(piv_[j])) =
                    a(static_cast<Index>(i), static_cast<Index>(j));
            }
        return out;
    }

    T det() const {
        if (m_ != n_)
            throw Error("QR.Det", Status::DimensionMismatch, 0, "QR factor is not square");
        T d(1);
        bool neg = false;
        for (std::size_t i = 0; i < n_; ++i) {
            d *= data_(static_cast<Index>(i), static_cast<Index>(i));
            if (tau_[i] != T{})
                neg = !neg;
        }
        if (pivoted_) {
            std::size_t parity = 0;
            for (std::size_t i = 0; i < piv_.size(); ++i)
                for (std::size_t j = i + 1; j < piv_.size(); ++j)
                    if (piv_[i] > piv_[j])
                        parity ^= 1;
            if (parity)
                neg = !neg;
        }
        if (neg)
            d = -d;
        return d;
    }

  protected:
    Matrix<T> qCols(std::size_t cols) const {
        Matrix<T> q(static_cast<Index>(m_), static_cast<Index>(cols));
        for (std::size_t i = 0; i < cols && i < m_; ++i)
            q(static_cast<Index>(i), static_cast<Index>(i)) = T(1);
        const std::size_t k = std::min(m_, n_);
        for (std::size_t r = k; r-- > 0;)
            detail::apply_qr_reflector(q, r, data_, tau_);
        return q;
    }

    Matrix<T> solveWork(const Matrix<T>& input) const {
        Matrix<T> work = input;
        const std::size_t k = n_;
        for (std::size_t idx = 0; idx < k; ++idx)
            detail::apply_qr_reflector(work, idx, data_, tau_);
        Matrix<T> top(static_cast<Index>(n_), work.cols());
        for (std::size_t i = 0; i < n_; ++i)
            for (Index j = 0; j < work.cols(); ++j)
                top(static_cast<Index>(i), j) = work(static_cast<Index>(i), j);
        // R is the n x n top-left corner of data_.
        Matrix<T> r(static_cast<Index>(n_), static_cast<Index>(n_));
        for (std::size_t i = 0; i < n_; ++i)
            for (std::size_t j = 0; j < n_; ++j)
                r(static_cast<Index>(i), static_cast<Index>(j)) =
                    data_(static_cast<Index>(i), static_cast<Index>(j));
        const detail::RawMatrix rdesc = Workspace<T>::matrix_desc(r);
        detail::trsm_desc(wsref(), rdesc, top, T(1), true, Op::N, false, threads_);
        if (pivoted_) {
            Matrix<T> tmp(static_cast<Index>(n_), work.cols());
            for (std::size_t i = 0; i < n_; ++i) {
                if (piv_[i] >= n_)
                    throw Error("QR.Solve", Status::InvalidArgument, 0, "invalid permutation");
                for (Index j = 0; j < work.cols(); ++j)
                    tmp(static_cast<Index>(piv_[i]), j) = top(static_cast<Index>(i), j);
            }
            return tmp;
        }
        return top;
    }

    friend class LQFactor<T>;
    // Null when created on a default workspace: never keep another thread's
    // thread_local workspace (it is not thread-safe and dies with its thread).
    Workspace<T>& wsref() const { return ws_ ? *ws_ : default_workspace<T>(); }
    Workspace<T>* ws_;
    std::size_t m_;
    std::size_t n_;
    bool pivoted_ = false;
    std::size_t info_ = 0;
    std::size_t threads_;
    Matrix<T> data_;
    std::vector<T> tau_;
    std::vector<std::size_t> piv_;
};

// ===========================================================================
// LQ
// ===========================================================================

template <typename T> class LQFactor {
  public:
    using Index = typename Matrix<T>::Index;

    /// Factors on the calling thread's default workspace; later solves use the
    /// default workspace of whichever thread calls them.
    explicit LQFactor(const Matrix<T>& A) : LQFactor(A, default_workspace<T>()) {
        ws_ = nullptr;
        qr_.ws_ = nullptr;
    }
    LQFactor(const Matrix<T>& A, Workspace<T>& ws, std::size_t threads = 1)
        : ws_(&ws), m_(static_cast<std::size_t>(A.rows())), n_(static_cast<std::size_t>(A.cols())),
          threads_(threads == 0 ? 1 : threads), qr_(A.adjoint(), ws, false, threads_) {
        info_ = qr_.info_;
    }

    bool success() const { return info_ == 0; }
    std::size_t info() const { return info_; }
    Matrix<T> factors() const { return qr_.factors(); }
    const QRFactor<T>& qr() const { return qr_; }

    Matrix<T> L() const {
        const std::size_t k = std::min(m_, n_);
        Matrix<T> r = qr_.R();
        Matrix<T> out(static_cast<Index>(m_), static_cast<Index>(k));
        for (std::size_t i = 0; i < m_; ++i)
            for (std::size_t j = 0; j < k; ++j)
                if (i >= j)
                    out(static_cast<Index>(i), static_cast<Index>(j)) =
                        detail::conj_value(r(static_cast<Index>(j), static_cast<Index>(i)));
        return out;
    }

    Matrix<T> Q() const {
        const std::size_t k = std::min(m_, n_);
        Matrix<T> qt = qr_.QFull();
        Matrix<T> out(static_cast<Index>(k), static_cast<Index>(n_));
        for (std::size_t i = 0; i < k; ++i)
            for (std::size_t j = 0; j < n_; ++j)
                out(static_cast<Index>(i), static_cast<Index>(j)) =
                    detail::conj_value(qt(static_cast<Index>(j), static_cast<Index>(i)));
        return out;
    }

    Matrix<T> solve(const Matrix<T>& b) const {
        if (m_ > n_)
            throw Error("LQ.Solve", Status::DimensionMismatch, 0, "LQ solve requires rows <= cols");
        if (static_cast<std::size_t>(b.rows()) != m_)
            throw Error("LQ.Solve", Status::DimensionMismatch, 0, "wrong RHS rows");
        return solveImpl(b);
    }

    Vector<T> solve(const Vector<T>& b) const {
        if (m_ > n_)
            throw Error("LQ.Solve", Status::DimensionMismatch, 0, "LQ solve requires rows <= cols");
        if (static_cast<std::size_t>(b.size()) != m_)
            throw Error("LQ.Solve", Status::DimensionMismatch, 0, "wrong RHS length");
        Matrix<T> bm(static_cast<Index>(m_), 1);
        for (std::size_t i = 0; i < m_; ++i)
            bm(static_cast<Index>(i), 0) = b(static_cast<Index>(i));
        Matrix<T> out = solveImpl(bm);
        Vector<T> v(static_cast<Index>(n_));
        for (std::size_t i = 0; i < n_; ++i)
            v(static_cast<Index>(i)) = out(static_cast<Index>(i), 0);
        return v;
    }

    Matrix<T> reconstruct() const { return wsref().mul(L(), Q()); }

    T det() const {
        if (m_ != n_)
            throw Error("LQ.Det", Status::DimensionMismatch, 0, "LQ factor is not square");
        Matrix<T> l = L();
        T d(1);
        bool neg = false;
        for (std::size_t i = 0; i < n_; ++i) {
            d *= l(static_cast<Index>(i), static_cast<Index>(i));
            if (qr_.tau_[i] != T{})
                neg = !neg;
        }
        if (neg)
            d = -d;
        return d;
    }

  private:
    Matrix<T> solveImpl(const Matrix<T>& b) const {
        const std::size_t k = m_;
        const Index nrhs = b.cols();
        Matrix<T> work(static_cast<Index>(n_), nrhs);
        for (std::size_t i = 0; i < m_; ++i)
            for (Index j = 0; j < nrhs; ++j)
                work(static_cast<Index>(i), j) = b(static_cast<Index>(i), j);
        Matrix<T> rmat = qr_.R();
        Matrix<T> lmat(static_cast<Index>(k), static_cast<Index>(k));
        for (std::size_t i = 0; i < k; ++i)
            for (std::size_t j = 0; j <= i; ++j)
                lmat(static_cast<Index>(i), static_cast<Index>(j)) =
                    detail::conj_value(rmat(static_cast<Index>(j), static_cast<Index>(i)));
        const detail::RawMatrix ldesc = Workspace<T>::matrix_desc(lmat);
        Matrix<T> top(static_cast<Index>(k), nrhs);
        for (std::size_t i = 0; i < k; ++i)
            for (Index j = 0; j < nrhs; ++j)
                top(static_cast<Index>(i), j) = work(static_cast<Index>(i), j);
        detail::trsm_desc(wsref(), ldesc, top, T(1), false, Op::N, false, threads_);
        for (std::size_t i = 0; i < k; ++i)
            for (Index j = 0; j < nrhs; ++j)
                work(static_cast<Index>(i), j) = top(static_cast<Index>(i), j);
        for (std::size_t r = k; r-- > 0;)
            detail::apply_qr_reflector(work, r, qr_.data_, qr_.tau_);
        return work;
    }

    // Null when created on a default workspace: never keep another thread's
    // thread_local workspace (it is not thread-safe and dies with its thread).
    Workspace<T>& wsref() const { return ws_ ? *ws_ : default_workspace<T>(); }
    Workspace<T>* ws_;
    std::size_t m_;
    std::size_t n_;
    std::size_t info_ = 0;
    std::size_t threads_;
    QRFactor<T> qr_;
};

// ---------------------------------------------------------------------------
// Spectral decompositions
// ---------------------------------------------------------------------------

/// Symmetric/Hermitian eigendecomposition `A = V * diag(values) * V^H` with
/// real ascending eigenvalues and orthonormal eigenvectors. Only the `lower`
/// (or upper) triangle of `A` is referenced.
template <typename T> class SymEigenFactor {
  public:
    using Index = typename Matrix<T>::Index;
    using Real = typename detail::ScalarTraits<T>::Real;

    explicit SymEigenFactor(const Matrix<T>& A)
        : SymEigenFactor(A, default_workspace<T>(), false, true, 1) {}
    SymEigenFactor(const Matrix<T>& A, Workspace<T>& ws, bool lower = false,
                   bool want_vectors = true, std::size_t threads = 1)
        : has_vectors_(want_vectors) {
        if (A.rows() != A.cols()) {
            throw Error("Eigen", Status::DimensionMismatch, 0, "matrix must be square");
        }
        const std::size_t n = static_cast<std::size_t>(A.rows());
        values_ = Vector<Real>(static_cast<Index>(n));
        std::vector<T> raw(want_vectors ? n * n : 0, T{});
        detail::RawMatrix ad = Workspace<T>::matrix_desc(A);
        detail::RawMatrix vd = detail::col_major_desc(raw, n, n);
        std::size_t info = 0;
        int status =
            ws.api().eigen_sym(ws.handle(), &ad, values_.data(), want_vectors ? &vd : nullptr,
                               lower ? 0 : 1, 1, threads == 0 ? 1 : threads, &info);
        detail::check_status(status, "Eigen", info);
        if (want_vectors)
            vectors_ = detail::from_col_major_buf(raw, n, n);
    }

    /// Eigenvalues in ascending order.
    const Vector<Real>& values() const { return values_; }
    /// Orthonormal eigenvectors (column j pairs with values()[j]).
    const Matrix<T>& vectors() const {
        if (!has_vectors_)
            throw Error("Eigen", Status::InvalidArgument, 0, "eigenvectors were not computed");
        return vectors_;
    }
    bool hermitian() const { return true; }

    /// Rebuilds `V * diag(values) * V^H` (on the calling thread's default
    /// workspace: the factor holds plain data, so it outlives the workspace
    /// that computed it and may be used from any thread).
    Matrix<T> reconstruct() const {
        const Matrix<T>& v = vectors();
        Matrix<T> vd = v;
        for (Index i = 0; i < vd.rows(); ++i)
            for (Index j = 0; j < vd.cols(); ++j)
                vd(i, j) *= T(values_[j]);
        return default_workspace<T>().mul(vd, v.adjoint());
    }

  private:
    bool has_vectors_;
    Vector<Real> values_;
    Matrix<T> vectors_;
};

/// General (nonsymmetric) eigendecomposition `A = V * diag(values) * inv(V)`.
/// Values and vectors are complex even for real `T`; conjugate pairs of a real
/// input are adjacent with the positive imaginary part first.
template <typename T> class EigenFactor {
  public:
    using Index = typename Matrix<T>::Index;
    using Complex = typename detail::ScalarTraits<T>::Complex;

    explicit EigenFactor(const Matrix<T>& A) : EigenFactor(A, default_workspace<T>(), true, 1) {}
    EigenFactor(const Matrix<T>& A, Workspace<T>& ws, bool want_vectors = true,
                std::size_t threads = 1)
        : has_vectors_(want_vectors) {
        if (A.rows() != A.cols()) {
            throw Error("Eigen", Status::DimensionMismatch, 0, "matrix must be square");
        }
        const std::size_t n = static_cast<std::size_t>(A.rows());
        values_ = Vector<Complex>(static_cast<Index>(n));
        std::vector<Complex> raw(want_vectors ? n * n : 0, Complex{});
        detail::RawMatrix ad = Workspace<T>::matrix_desc(A);
        detail::RawMatrix vd = detail::col_major_desc(raw, n, n);
        std::size_t info = 0;
        int status =
            ws.api().eigen_general(ws.handle(), &ad, static_cast<void*>(values_.data()),
                                   want_vectors ? &vd : nullptr, threads == 0 ? 1 : threads, &info);
        detail::check_status(status, "Eigen", info);
        if (want_vectors)
            vectors_ = detail::from_col_major_buf(raw, n, n);
    }

    /// Complex eigenvalues.
    const Vector<Complex>& values() const { return values_; }
    /// Complex eigenvectors with unit 2-norm columns.
    const Matrix<Complex>& vectors() const {
        if (!has_vectors_)
            throw Error("Eigen", Status::InvalidArgument, 0, "eigenvectors were not computed");
        return vectors_;
    }
    bool hermitian() const { return false; }

    /// Rebuilds `V * diag(values) * inv(V)` in the complex type (requires the
    /// complex scalar type to be compiled into libjabr).
    Matrix<Complex> reconstruct() const {
        const Matrix<Complex>& v = vectors();
        Matrix<Complex> vd = v;
        for (Index i = 0; i < vd.rows(); ++i)
            for (Index j = 0; j < vd.cols(); ++j)
                vd(i, j) *= values_[j];
        // X * V = V * D  <=>  V^T * X^T = (V * D)^T, solved with one LU.
        Matrix<Complex> xt = LUFactor<Complex>(v.transpose()).solve(vd.transpose());
        return xt.transpose();
    }

  private:
    bool has_vectors_;
    Vector<Complex> values_;
    Matrix<Complex> vectors_;
};

/// Singular value decomposition `A = U * diag(S) * Vt` with descending
/// singular values. The thin form (default) has `k = min(m, n)` columns in
/// `U` and rows in `Vt`; the full form makes both square.
template <typename T> class SVDFactor {
  public:
    using Index = typename Matrix<T>::Index;
    using Real = typename detail::ScalarTraits<T>::Real;

    explicit SVDFactor(const Matrix<T>& A) : SVDFactor(A, default_workspace<T>(), false, true, 1) {}
    SVDFactor(const Matrix<T>& A, Workspace<T>& ws, bool full = false, bool want_vectors = true,
              std::size_t threads = 1)
        : full_(full), has_vectors_(want_vectors) {
        const std::size_t m = static_cast<std::size_t>(A.rows());
        const std::size_t n = static_cast<std::size_t>(A.cols());
        const std::size_t k = std::min(m, n);
        const std::size_t ucols = full ? m : k;
        const std::size_t vrows = full ? n : k;
        s_ = Vector<Real>(static_cast<Index>(k));
        std::vector<T> uraw(want_vectors ? m * ucols : 0, T{});
        std::vector<T> vraw(want_vectors ? vrows * n : 0, T{});
        detail::RawMatrix ad = Workspace<T>::matrix_desc(A);
        detail::RawMatrix ud = detail::col_major_desc(uraw, m, ucols);
        detail::RawMatrix vd = detail::col_major_desc(vraw, vrows, n);
        std::size_t info = 0;
        int status = ws.api().svd_factor(ws.handle(), &ad, want_vectors ? &ud : nullptr, s_.data(),
                                         want_vectors ? &vd : nullptr, full ? 1 : 0,
                                         threads == 0 ? 1 : threads, &info);
        detail::check_status(status, "SVD", info);
        if (want_vectors) {
            u_ = detail::from_col_major_buf(uraw, m, ucols);
            vt_ = detail::from_col_major_buf(vraw, vrows, n);
        }
    }

    /// Left singular vectors.
    const Matrix<T>& U() const {
        require_vectors();
        return u_;
    }
    /// Singular values in descending order.
    const Vector<Real>& S() const { return s_; }
    /// Conjugate-transposed right singular vectors.
    const Matrix<T>& Vt() const {
        require_vectors();
        return vt_;
    }
    /// Right singular vectors (`Vt()` adjoint).
    Matrix<T> V() const { return Vt().adjoint(); }
    bool full() const { return full_; }

    /// Rebuilds `U[:, :k] * diag(S) * Vt[:k, :]` (on the calling thread's
    /// default workspace, like SymEigenFactor::reconstruct).
    Matrix<T> reconstruct() const {
        require_vectors();
        const Index k = s_.size();
        Matrix<T> us(u_.rows(), k);
        for (Index i = 0; i < u_.rows(); ++i)
            for (Index j = 0; j < k; ++j)
                us(i, j) = u_(i, j) * T(s_[j]);
        Matrix<T> vk(k, vt_.cols());
        for (Index i = 0; i < k; ++i)
            for (Index j = 0; j < vt_.cols(); ++j)
                vk(i, j) = vt_(i, j);
        return default_workspace<T>().mul(us, vk);
    }

  private:
    void require_vectors() const {
        if (!has_vectors_)
            throw Error("SVD", Status::InvalidArgument, 0, "singular vectors were not computed");
    }

    bool full_;
    bool has_vectors_;
    Vector<Real> s_;
    Matrix<T> u_;
    Matrix<T> vt_;
};

// ---------------------------------------------------------------------------
// Matrix member definitions
// ---------------------------------------------------------------------------

template <typename T> inline CholeskyFactor<T> Matrix<T>::cholesky() const {
    return CholeskyFactor<T>(*this);
}
template <typename T> inline CholeskyFactor<T> Matrix<T>::cholesky(Workspace<T>& ws) const {
    return CholeskyFactor<T>(*this, ws);
}
template <typename T> inline LDLTFactor<T> Matrix<T>::ldlt() const {
    return LDLTFactor<T>(*this);
}
template <typename T> inline LDLTFactor<T> Matrix<T>::ldlt(Workspace<T>& ws) const {
    return LDLTFactor<T>(*this, ws);
}
template <typename T> inline LUFactor<T> Matrix<T>::lu() const {
    return LUFactor<T>(*this);
}
template <typename T> inline LUFactor<T> Matrix<T>::lu(Workspace<T>& ws) const {
    return LUFactor<T>(*this, ws);
}
template <typename T> inline QRFactor<T> Matrix<T>::qr(bool pivot) const {
    return QRFactor<T>(*this, pivot);
}
template <typename T> inline QRFactor<T> Matrix<T>::qr(Workspace<T>& ws, bool pivot) const {
    return QRFactor<T>(*this, ws, pivot, 1);
}
template <typename T> inline LQFactor<T> Matrix<T>::lq() const {
    return LQFactor<T>(*this);
}
template <typename T> inline LQFactor<T> Matrix<T>::lq(Workspace<T>& ws) const {
    return LQFactor<T>(*this, ws);
}

template <typename T> inline EigenFactor<T> Matrix<T>::eigen() const {
    return EigenFactor<T>(*this);
}
template <typename T> inline EigenFactor<T> Matrix<T>::eigen(Workspace<T>& ws) const {
    return EigenFactor<T>(*this, ws);
}
template <typename T> inline SymEigenFactor<T> Matrix<T>::eigen_sym(bool lower) const {
    return SymEigenFactor<T>(*this, default_workspace<T>(), lower);
}
template <typename T>
inline SymEigenFactor<T> Matrix<T>::eigen_sym(Workspace<T>& ws, bool lower) const {
    return SymEigenFactor<T>(*this, ws, lower);
}
template <typename T> inline SVDFactor<T> Matrix<T>::svd(bool full) const {
    return SVDFactor<T>(*this, default_workspace<T>(), full);
}
template <typename T> inline SVDFactor<T> Matrix<T>::svd(Workspace<T>& ws, bool full) const {
    return SVDFactor<T>(*this, ws, full);
}

template <typename T> inline Matrix<T> Matrix<T>::solve(const Matrix& b) const {
    return lu().solve(b);
}
template <typename T> inline Vector<T> Matrix<T>::solve(const Vector<T>& b) const {
    return lu().solve(b);
}
template <typename T> inline T Matrix<T>::det() const {
    // A singular matrix has determinant zero (LinearAlgebra.det), so factor
    // without the singularity check.
    return LUFactor<T>(*this, default_workspace<T>(), /*check=*/false, 1).det();
}
template <typename T> inline Matrix<T> Matrix<T>::inv() const {
    return lu().inv();
}

// LinearAlgebra-style free functions (cholesky, ldlt, lu, qr, lq, eigen, svd,
// det, inv).

template <typename T> inline CholeskyFactor<T> cholesky(const Matrix<T>& A) {
    return A.cholesky();
}
template <typename T>
inline CholeskyFactor<T> cholesky(const Matrix<T>& A, Workspace<T>& ws, bool lower = false,
                                  bool check = true, std::size_t threads = 1) {
    return CholeskyFactor<T>(A, ws, lower, check, threads);
}

template <typename T> inline LDLTFactor<T> ldlt(const Matrix<T>& A) {
    return A.ldlt();
}
template <typename T>
inline LDLTFactor<T> ldlt(const Matrix<T>& A, Workspace<T>& ws, bool lower = false,
                          bool unpivoted = false, bool check = true, std::size_t threads = 1) {
    return LDLTFactor<T>(A, ws, lower, unpivoted, check, threads);
}

template <typename T> inline LUFactor<T> lu(const Matrix<T>& A) {
    return A.lu();
}
template <typename T>
inline LUFactor<T> lu(const Matrix<T>& A, Workspace<T>& ws, bool check = true,
                      std::size_t threads = 1) {
    return LUFactor<T>(A, ws, check, threads);
}

template <typename T> inline QRFactor<T> qr(const Matrix<T>& A, bool pivot = false) {
    return QRFactor<T>(A, pivot);
}
template <typename T>
inline QRFactor<T> qr(const Matrix<T>& A, Workspace<T>& ws, bool pivot = false,
                      std::size_t threads = 1) {
    return QRFactor<T>(A, ws, pivot, threads);
}

template <typename T> inline LQFactor<T> lq(const Matrix<T>& A) {
    return A.lq();
}
template <typename T>
inline LQFactor<T> lq(const Matrix<T>& A, Workspace<T>& ws, std::size_t threads = 1) {
    return LQFactor<T>(A, ws, threads);
}

/// General eigendecomposition with complex values and vectors.
template <typename T> inline EigenFactor<T> eigen(const Matrix<T>& A) {
    return A.eigen();
}
template <typename T>
inline EigenFactor<T> eigen(const Matrix<T>& A, Workspace<T>& ws, std::size_t threads = 1) {
    return EigenFactor<T>(A, ws, true, threads);
}

/// Symmetric/Hermitian eigendecomposition with real ascending values.
template <typename T> inline SymEigenFactor<T> eigen_sym(const Matrix<T>& A, bool lower = false) {
    return A.eigen_sym(lower);
}
template <typename T>
inline SymEigenFactor<T> eigen_sym(const Matrix<T>& A, Workspace<T>& ws, bool lower = false,
                                   std::size_t threads = 1) {
    return SymEigenFactor<T>(A, ws, lower, true, threads);
}

/// Complex eigenvalues of a general square matrix.
template <typename T>
inline Vector<typename detail::ScalarTraits<T>::Complex> eigvals(const Matrix<T>& A) {
    return EigenFactor<T>(A, default_workspace<T>(), false).values();
}
/// Real ascending eigenvalues of a symmetric/Hermitian matrix.
template <typename T>
inline Vector<typename detail::ScalarTraits<T>::Real> eigvals_sym(const Matrix<T>& A,
                                                                  bool lower = false) {
    return SymEigenFactor<T>(A, default_workspace<T>(), lower, false).values();
}

/// Singular value decomposition (thin unless `full`).
template <typename T> inline SVDFactor<T> svd(const Matrix<T>& A, bool full = false) {
    return A.svd(full);
}
template <typename T>
inline SVDFactor<T> svd(const Matrix<T>& A, Workspace<T>& ws, bool full = false,
                        std::size_t threads = 1) {
    return SVDFactor<T>(A, ws, full, true, threads);
}

/// Singular values in descending order.
template <typename T>
inline Vector<typename detail::ScalarTraits<T>::Real> svdvals(const Matrix<T>& A) {
    return SVDFactor<T>(A, default_workspace<T>(), false, false).S();
}

template <typename T> inline T det(const Matrix<T>& A) {
    return A.det();
}
template <typename T> inline Matrix<T> inv(const Matrix<T>& A) {
    return A.inv();
}
template <typename T> inline Matrix<T> solve(const Matrix<T>& A, const Matrix<T>& B) {
    return A.solve(B);
}
template <typename T> inline Vector<T> solve(const Matrix<T>& A, const Vector<T>& b) {
    return A.solve(b);
}

} // namespace jabr

#endif // JABR_CPP_FACTORIZATIONS_HPP
