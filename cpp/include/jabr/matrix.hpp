#ifndef JABR_CPP_MATRIX_HPP
#define JABR_CPP_MATRIX_HPP

#include "detail/abi.hpp"

#include <cassert>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace jabr {

template <typename T> class Matrix;
template <typename T> class Vector;
template <typename T> class Workspace;
template <typename T> class CholeskyFactor;
template <typename T> class LDLTFactor;
template <typename T> class LUFactor;
template <typename T> class QRFactor;
template <typename T> class LQFactor;
template <typename T> class EigenFactor;
template <typename T> class SymEigenFactor;
template <typename T> class SVDFactor;

enum class Op : int { N = 0, T = 1, J = 2, C = 3 };

inline int op_code(Op op) {
    return static_cast<int>(op);
}

/// A dynamic dense row-major matrix.
template <typename T> class Matrix {
  public:
    using Scalar = T;
    using Real = typename detail::ScalarTraits<T>::Real;
    using Index = std::ptrdiff_t;

    Matrix() = default;
    Matrix(Index rows, Index cols)
        : rows_(rows), cols_(cols), data_(checked_size(rows, cols), T{}) {}

    Matrix(std::initializer_list<std::initializer_list<T>> rows) {
        if (rows.size() == 0)
            return;
        cols_ = static_cast<Index>(rows.begin()->size());
        rows_ = static_cast<Index>(rows.size());
        data_.reserve(static_cast<std::size_t>(rows_ * cols_));
        for (const auto& row : rows) {
            if (static_cast<Index>(row.size()) != cols_) {
                throw std::invalid_argument("jabr: ragged matrix initializer list");
            }
            for (const auto& value : row)
                data_.push_back(value);
        }
    }

    template <typename U>
    explicit Matrix(const Matrix<U>& other)
        : rows_(other.rows()), cols_(other.cols()), data_(static_cast<std::size_t>(other.size())) {
        for (Index i = 0; i < size(); ++i)
            data_[static_cast<std::size_t>(i)] = static_cast<T>(other.data()[i]);
    }

    static Matrix zeros(Index rows, Index cols) { return Matrix(rows, cols); }

    static Matrix ones(Index rows, Index cols) {
        Matrix m(rows, cols);
        for (auto& x : m.data_)
            x = T(1);
        return m;
    }

    static Matrix constant(Index rows, Index cols, T value) {
        Matrix m(rows, cols);
        for (auto& x : m.data_)
            x = value;
        return m;
    }

    static Matrix identity(Index n) {
        Matrix m(n, n);
        for (Index i = 0; i < n; ++i)
            m(i, i) = T(1);
        return m;
    }

    Index rows() const { return rows_; }
    Index cols() const { return cols_; }
    Index size() const { return rows_ * cols_; }
    bool empty() const { return size() == 0; }

    T* data() { return data_.data(); }
    const T* data() const { return data_.data(); }

    T& operator()(Index i, Index j) {
        assert(i >= 0 && i < rows_ && j >= 0 && j < cols_);
        return data_[static_cast<std::size_t>(i * cols_ + j)];
    }
    const T& operator()(Index i, Index j) const {
        assert(i >= 0 && i < rows_ && j >= 0 && j < cols_);
        return data_[static_cast<std::size_t>(i * cols_ + j)];
    }

    void resize(Index rows, Index cols) {
        data_.assign(checked_size(rows, cols), T{});
        rows_ = rows;
        cols_ = cols;
    }
    void fill(T value) { std::fill(data_.begin(), data_.end(), value); }
    void fillZero() { fill(T{}); }

    Matrix transpose() const {
        Matrix out(cols_, rows_);
        for (Index i = 0; i < rows_; ++i)
            for (Index j = 0; j < cols_; ++j)
                out(j, i) = (*this)(i, j);
        return out;
    }
    Matrix adjoint() const {
        Matrix out(cols_, rows_);
        for (Index i = 0; i < rows_; ++i)
            for (Index j = 0; j < cols_; ++j)
                out(j, i) = detail::conj_value((*this)(i, j));
        return out;
    }
    Matrix conjugate() const {
        Matrix out(rows_, cols_);
        for (Index i = 0; i < rows_; ++i)
            for (Index j = 0; j < cols_; ++j)
                out(i, j) = detail::conj_value((*this)(i, j));
        return out;
    }

    Matrix& operator+=(const Matrix& other) {
        if (rows_ != other.rows_ || cols_ != other.cols_) {
            throw std::invalid_argument("jabr: matrix addition dimension mismatch");
        }
        for (std::size_t i = 0; i < data_.size(); ++i)
            data_[i] += other.data_[i];
        return *this;
    }
    Matrix& operator-=(const Matrix& other) {
        if (rows_ != other.rows_ || cols_ != other.cols_) {
            throw std::invalid_argument("jabr: matrix subtraction dimension mismatch");
        }
        for (std::size_t i = 0; i < data_.size(); ++i)
            data_[i] -= other.data_[i];
        return *this;
    }
    Matrix& operator*=(T scalar) {
        for (auto& x : data_)
            x *= scalar;
        return *this;
    }
    Matrix& operator/=(T scalar) {
        for (auto& x : data_)
            x /= scalar;
        return *this;
    }

    Real norm() const;
    T dot(const Matrix& other) const;
    Matrix& transposeInPlace();

    // LinearAlgebra-style factorization helpers (cholesky, ldlt, lu, qr, lq).
    CholeskyFactor<T> cholesky() const;
    CholeskyFactor<T> cholesky(Workspace<T>& ws) const;
    LDLTFactor<T> ldlt() const;
    LDLTFactor<T> ldlt(Workspace<T>& ws) const;
    LUFactor<T> lu() const;
    LUFactor<T> lu(Workspace<T>& ws) const;
    QRFactor<T> qr(bool pivot = false) const;
    QRFactor<T> qr(Workspace<T>& ws, bool pivot = false) const;
    LQFactor<T> lq() const;
    LQFactor<T> lq(Workspace<T>& ws) const;
    // Spectral decompositions (eigen, eigen_sym, svd).
    EigenFactor<T> eigen() const;
    EigenFactor<T> eigen(Workspace<T>& ws) const;
    SymEigenFactor<T> eigen_sym(bool lower = false) const;
    SymEigenFactor<T> eigen_sym(Workspace<T>& ws, bool lower = false) const;
    SVDFactor<T> svd(bool full = false) const;
    SVDFactor<T> svd(Workspace<T>& ws, bool full = false) const;

    Matrix solve(const Matrix& b) const;
    Vector<T> solve(const Vector<T>& b) const;
    T det() const;
    Matrix inv() const;

  private:
    // Validates dimensions before any allocation (a negative or overflowing
    // product would otherwise turn into a huge size_t).
    static std::size_t checked_size(Index rows, Index cols) {
        if (rows < 0 || cols < 0)
            throw std::invalid_argument("jabr: negative matrix dimensions");
        if (cols != 0 && rows > std::numeric_limits<Index>::max() / cols)
            throw std::length_error("jabr: matrix dimensions overflow");
        return static_cast<std::size_t>(rows * cols);
    }

    Index rows_ = 0;
    Index cols_ = 0;
    std::vector<T> data_;
};

/// A dynamic dense column vector.
template <typename T> class Vector {
  public:
    using Scalar = T;
    using Real = typename detail::ScalarTraits<T>::Real;
    using Index = std::ptrdiff_t;

    Vector() = default;
    explicit Vector(Index n) : data_(checked_size(n), T{}) {}
    Vector(std::initializer_list<T> values) : data_(values) {}
    explicit Vector(const std::vector<T>& values) : data_(values) {}
    Vector(const Matrix<T>& m) {
        if (m.cols() != 1)
            throw std::invalid_argument("jabr: matrix is not a column vector");
        data_.resize(static_cast<std::size_t>(m.rows()));
        for (Index i = 0; i < m.rows(); ++i)
            data_[static_cast<std::size_t>(i)] = m(i, 0);
    }

    Index size() const { return static_cast<Index>(data_.size()); }
    bool empty() const { return data_.empty(); }
    T* data() { return data_.data(); }
    const T* data() const { return data_.data(); }

    T& operator()(Index i) {
        assert(i >= 0 && i < size());
        return data_[static_cast<std::size_t>(i)];
    }
    const T& operator()(Index i) const {
        assert(i >= 0 && i < size());
        return data_[static_cast<std::size_t>(i)];
    }
    T& operator[](Index i) { return (*this)(i); }
    const T& operator[](Index i) const { return (*this)(i); }

    void resize(Index n) {
        if (n < 0)
            throw std::invalid_argument("jabr: negative vector size");
        data_.resize(static_cast<std::size_t>(n), T{});
    }
    void fill(T value) { std::fill(data_.begin(), data_.end(), value); }
    void fillZero() { fill(T{}); }

    Real norm() const;
    T dot(const Vector& other) const;
    Vector normalize() const {
        Real n = norm();
        Vector out = *this;
        for (Index i = 0; i < out.size(); ++i)
            out(i) = out(i) / n;
        return out;
    }

    Vector& operator+=(const Vector& other) {
        if (size() != other.size())
            throw std::invalid_argument("jabr: vector addition dimension mismatch");
        for (std::size_t i = 0; i < data_.size(); ++i)
            data_[i] += other.data_[i];
        return *this;
    }
    Vector& operator-=(const Vector& other) {
        if (size() != other.size())
            throw std::invalid_argument("jabr: vector subtraction dimension mismatch");
        for (std::size_t i = 0; i < data_.size(); ++i)
            data_[i] -= other.data_[i];
        return *this;
    }
    Vector& operator*=(T scalar) {
        for (auto& x : data_)
            x *= scalar;
        return *this;
    }
    Vector& operator/=(T scalar) {
        for (auto& x : data_)
            x /= scalar;
        return *this;
    }

  private:
    static std::size_t checked_size(Index n) {
        if (n < 0)
            throw std::invalid_argument("jabr: negative vector size");
        return static_cast<std::size_t>(n);
    }

    std::vector<T> data_;
};

template <typename T> inline Matrix<T> operator+(Matrix<T> a, const Matrix<T>& b) {
    return a += b;
}
template <typename T> inline Matrix<T> operator-(Matrix<T> a, const Matrix<T>& b) {
    return a -= b;
}
template <typename T> inline Matrix<T> operator-(const Matrix<T>& a) {
    Matrix<T> out = a;
    out *= T(-1);
    return out;
}
template <typename T> inline Matrix<T> operator*(Matrix<T> a, T s) {
    return a *= s;
}
template <typename T> inline Matrix<T> operator*(T s, Matrix<T> a) {
    return a *= s;
}
template <typename T> inline Matrix<T> operator/(Matrix<T> a, T s) {
    return a /= s;
}

template <typename T> inline Vector<T> operator+(Vector<T> a, const Vector<T>& b) {
    return a += b;
}
template <typename T> inline Vector<T> operator-(Vector<T> a, const Vector<T>& b) {
    return a -= b;
}
template <typename T> inline Vector<T> operator-(const Vector<T>& a) {
    Vector<T> out = a;
    out *= T(-1);
    return out;
}
template <typename T> inline Vector<T> operator*(Vector<T> a, T s) {
    return a *= s;
}
template <typename T> inline Vector<T> operator*(T s, Vector<T> a) {
    return a *= s;
}
template <typename T> inline Vector<T> operator/(Vector<T> a, T s) {
    return a /= s;
}

/// Workspace owning libjabr packing buffers and worker threads for one scalar type.
template <typename T> class Workspace {
  public:
    using Real = typename detail::ScalarTraits<T>::Real;
    using Api = detail::Api<T>;

    explicit Workspace(std::size_t max_threads = 0) {
        if (max_threads == 0) {
            unsigned hc = std::thread::hardware_concurrency();
            max_threads = hc == 0 ? 1 : static_cast<std::size_t>(hc);
        }
        const Api& a = detail::api<T>();
        void* p = nullptr;
        int status = a.workspace_create(max_threads, &p);
        detail::check_status(status, "NewWorkspace");
        if (!p)
            detail::check_status(1, "NewWorkspace");
        api_ = &a;
        ptr_ = p;
    }

    ~Workspace() {
        if (ptr_ && api_)
            api_->workspace_destroy(ptr_);
    }

    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    Workspace(Workspace&& other) noexcept : ptr_(other.ptr_), api_(other.api_) {
        other.ptr_ = nullptr;
        other.api_ = nullptr;
    }
    Workspace& operator=(Workspace&& other) noexcept {
        if (this != &other) {
            if (ptr_ && api_)
                api_->workspace_destroy(ptr_);
            ptr_ = other.ptr_;
            api_ = other.api_;
            other.ptr_ = nullptr;
            other.api_ = nullptr;
        }
        return *this;
    }

    std::size_t max_threads() const { return api_->workspace_max_threads(ptr_); }

    void* handle() const noexcept { return ptr_; }
    const Api& api() const noexcept { return *api_; }

    // ------------------------------------------------------------------
    // Raw-ish BLAS calls on Matrix/Vector
    // ------------------------------------------------------------------

    // libjabr requires outputs not to alias inputs (aliasing silently corrupts
    // the result). Matrix and Vector own their storage, so aliasing means
    // passing the same object twice.
    static void require_distinct(const char* op, const void* out,
                                 std::initializer_list<const void*> ins) {
        for (const void* in : ins)
            if (in == out)
                throw Error(op, Status::InvalidArgument, 0, "output must not alias an input");
    }

    void gemm(Matrix<T>& C, const Matrix<T>& A, const Matrix<T>& B, T alpha = T(1), T beta = T(0),
              Op opA = Op::N, Op opB = Op::N, std::size_t threads = 1) const {
        require_distinct("Gemm", &C, {&A, &B});
        detail::RawMatrix c = matrix_desc(C);
        const detail::RawMatrix a = matrix_desc(A);
        const detail::RawMatrix b = matrix_desc(B);
        int status = api().gemm(ptr_, &c, &a, op_code(opA), &b, op_code(opB), &alpha, &beta,
                                thread_count(threads));
        detail::check_status(status, "Gemm");
    }

    void gemmt(Matrix<T>& C, const Matrix<T>& A, const Matrix<T>& B, T alpha = T(1), T beta = T(0),
               bool upper = true, Op opA = Op::N, Op opB = Op::N, std::size_t threads = 1) const {
        require_distinct("Gemmt", &C, {&A, &B});
        detail::RawMatrix c = matrix_desc(C);
        const detail::RawMatrix a = matrix_desc(A);
        const detail::RawMatrix b = matrix_desc(B);
        int status = api().gemmt(ptr_, &c, upper ? 1 : 0, &a, op_code(opA), &b, op_code(opB),
                                 &alpha, &beta, thread_count(threads));
        detail::check_status(status, "Gemmt");
    }

    void rankk(Matrix<T>& C, const Matrix<T>& A, const Matrix<T>* B = nullptr, T alpha = T(1),
               T beta = T(0), bool upper = true, bool hermitian = false, Op opA = Op::N,
               Op opB = Op::N, std::size_t threads = 1) const {
        require_distinct("RankK", &C, {&A, B});
        detail::RawMatrix c = matrix_desc(C);
        const detail::RawMatrix a = matrix_desc(A);
        detail::RawMatrix b{};
        const detail::RawMatrix* bp = nullptr;
        if (B) {
            b = matrix_desc(*B);
            bp = &b;
        }
        int status = api().rankk(ptr_, &c, upper ? 1 : 0, hermitian ? 1 : 0, &a, op_code(opA), bp,
                                 op_code(opB), &alpha, &beta, thread_count(threads));
        detail::check_status(status, "RankK");
    }

    void symm(Matrix<T>& C, const Matrix<T>& A, const Matrix<T>& B, T alpha = T(1), T beta = T(0),
              bool upper = true, bool hermitian = false, bool conjA = false, Op opB = Op::N,
              bool sideLeft = true, std::size_t threads = 1) const {
        require_distinct("Symm", &C, {&A, &B});
        detail::RawMatrix c = matrix_desc(C);
        const detail::RawMatrix a = matrix_desc(A);
        const detail::RawMatrix b = matrix_desc(B);
        int status =
            api().symm(ptr_, &c, &a, upper ? 1 : 0, hermitian ? 1 : 0, conjA ? 1 : 0, &b,
                       op_code(opB), &alpha, &beta, sideLeft ? 1 : 0, thread_count(threads));
        detail::check_status(status, "Symm");
    }

    void trmm(const Matrix<T>& A, Matrix<T>& X, T alpha = T(1), bool upper = true, Op opA = Op::N,
              bool unit = false, bool sideLeft = true, std::size_t threads = 1) const {
        require_distinct("Trmm", &X, {&A});
        const detail::RawMatrix a = matrix_desc(A);
        detail::RawMatrix x = matrix_desc(X);
        int status = api().trmm(ptr_, &a, upper ? 1 : 0, op_code(opA), unit ? 1 : 0, &x, &alpha,
                                sideLeft ? 1 : 0, thread_count(threads));
        detail::check_status(status, "Trmm");
    }

    void trsm(const Matrix<T>& A, Matrix<T>& X, T alpha = T(1), bool upper = true, Op opA = Op::N,
              bool unit = false, bool sideLeft = true, std::size_t threads = 1) const {
        require_distinct("Trsm", &X, {&A});
        const detail::RawMatrix a = matrix_desc(A);
        detail::RawMatrix x = matrix_desc(X);
        int status = api().trsm(ptr_, &a, upper ? 1 : 0, op_code(opA), unit ? 1 : 0, &x, &alpha,
                                sideLeft ? 1 : 0, thread_count(threads));
        detail::check_status(status, "Trsm");
    }

    T dot(const Vector<T>& x, const Vector<T>& y) const {
        detail::RawVector xd = vector_desc(x);
        detail::RawVector yd = vector_desc(y);
        T out{};
        int status = api().dotu(&xd, &yd, &out);
        detail::check_status(status, "Dot");
        return out;
    }
    T dotc(const Vector<T>& x, const Vector<T>& y) const {
        detail::RawVector xd = vector_desc(x);
        detail::RawVector yd = vector_desc(y);
        T out{};
        int status = api().dotc(&xd, &yd, &out);
        detail::check_status(status, "Dotc");
        return out;
    }
    Real nrm2(const Vector<T>& x) const {
        detail::RawVector xd = vector_desc(x);
        Real out{};
        int status = api().nrm2(&xd, &out);
        detail::check_status(status, "Nrm2");
        return out;
    }
    Real asum(const Vector<T>& x) const {
        detail::RawVector xd = vector_desc(x);
        Real out{};
        int status = api().asum(&xd, &out);
        detail::check_status(status, "Asum");
        return out;
    }
    std::size_t iamax(const Vector<T>& x) const {
        detail::RawVector xd = vector_desc(x);
        std::size_t out = 0;
        int status = api().iamax(&xd, &out);
        detail::check_status(status, "Iamax");
        return out;
    }
    void axpy(T alpha, const Vector<T>& x, Vector<T>& y) const {
        require_distinct("Axpy", &y, {&x});
        detail::RawVector xd = vector_desc(x);
        detail::RawVector yd = vector_desc(y);
        int status = api().axpy(&alpha, &xd, &yd);
        detail::check_status(status, "Axpy");
    }
    void axpby(T alpha, const Vector<T>& x, T beta, Vector<T>& y) const {
        require_distinct("Axpby", &y, {&x});
        detail::RawVector xd = vector_desc(x);
        detail::RawVector yd = vector_desc(y);
        int status = api().axpby(&alpha, &xd, &beta, &yd);
        detail::check_status(status, "Axpby");
    }
    void scal(T alpha, Vector<T>& x) const {
        detail::RawVector xd = vector_desc(x);
        int status = api().scal(&alpha, &xd);
        detail::check_status(status, "Scal");
    }
    void copy(const Vector<T>& x, Vector<T>& y) const {
        require_distinct("Copy", &y, {&x});
        detail::RawVector xd = vector_desc(x);
        detail::RawVector yd = vector_desc(y);
        int status = api().copy(&xd, &yd);
        detail::check_status(status, "Copy");
    }
    void swap(Vector<T>& x, Vector<T>& y) const {
        require_distinct("Swap", &x, {&y});
        detail::RawVector xd = vector_desc(x);
        detail::RawVector yd = vector_desc(y);
        int status = api().swap(&xd, &yd);
        detail::check_status(status, "Swap");
    }
    void rot(Vector<T>& x, Vector<T>& y, Real c, T s) const {
        require_distinct("Rot", &x, {&y});
        detail::RawVector xd = vector_desc(x);
        detail::RawVector yd = vector_desc(y);
        int status = api().rot(&xd, &yd, &c, &s);
        detail::check_status(status, "Rot");
    }
    void rotg(T& a, T b, Real& c, T& s) const {
        int status = api().rotg(&a, &b, &c, &s);
        detail::check_status(status, "Rotg");
    }
    void rotm(Vector<T>& x, Vector<T>& y, const std::array<Real, 5>& param) const {
        require_distinct("Rotm", &x, {&y});
        if constexpr (detail::ScalarTraits<T>::is_complex) {
            throw Error("Rotm", Status::InvalidArgument, 0,
                        "operation is only defined for real scalar types");
        } else {
            detail::RawVector xd = vector_desc(x);
            detail::RawVector yd = vector_desc(y);
            int status = api().rotm(&xd, &yd, param.data());
            detail::check_status(status, "Rotm");
        }
    }
    std::array<Real, 5> rotmg(Real& d1, Real& d2, Real& x1, Real y1) const {
        if constexpr (detail::ScalarTraits<T>::is_complex) {
            throw Error("Rotmg", Status::InvalidArgument, 0,
                        "operation is only defined for real scalar types");
        } else {
            std::array<Real, 5> param{};
            int status = api().rotmg(&d1, &d2, &x1, &y1, param.data());
            detail::check_status(status, "Rotmg");
            return param;
        }
    }

    void gemv(Vector<T>& y, const Matrix<T>& A, const Vector<T>& x, T alpha = T(1), T beta = T(0),
              Op opA = Op::N) const {
        require_distinct("Gemv", &y, {&x});
        const detail::RawMatrix a = matrix_desc(A);
        detail::RawVector xd = vector_desc(x);
        detail::RawVector yd = vector_desc(y);
        int status = api().gemv(&a, op_code(opA), &xd, &yd, &alpha, &beta);
        detail::check_status(status, "Gemv");
    }

    void symv(Vector<T>& y, const Matrix<T>& A, const Vector<T>& x, T alpha = T(1), T beta = T(0),
              bool upper = true, bool hermitian = false, bool conjA = false) const {
        require_distinct("Symv", &y, {&x});
        const detail::RawMatrix a = matrix_desc(A);
        detail::RawVector xd = vector_desc(x);
        detail::RawVector yd = vector_desc(y);
        int status = api().symv(&a, upper ? 1 : 0, hermitian ? 1 : 0, conjA ? 1 : 0, &xd, &yd,
                                &alpha, &beta);
        detail::check_status(status, "Symv");
    }

    void trmv(Matrix<T>& A, Vector<T>& x, bool upper = true, Op opA = Op::N,
              bool unit = false) const {
        const detail::RawMatrix a = matrix_desc(A);
        detail::RawVector xd = vector_desc(x);
        int status = api().trmv(&a, upper ? 1 : 0, op_code(opA), unit ? 1 : 0, &xd);
        detail::check_status(status, "Trmv");
    }
    void trsv(Matrix<T>& A, Vector<T>& x, bool upper = true, Op opA = Op::N,
              bool unit = false) const {
        const detail::RawMatrix a = matrix_desc(A);
        detail::RawVector xd = vector_desc(x);
        int status = api().trsv(&a, upper ? 1 : 0, op_code(opA), unit ? 1 : 0, &xd);
        detail::check_status(status, "Trsv");
    }
    void ger(Matrix<T>& A, const Vector<T>& x, const Vector<T>& y, T alpha = T(1),
             bool conjY = false) const {
        detail::RawMatrix a = matrix_desc(A);
        detail::RawVector xd = vector_desc(x);
        detail::RawVector yd = vector_desc(y);
        int status = api().ger(&a, &xd, &yd, &alpha, conjY ? 1 : 0);
        detail::check_status(status, "Ger");
    }
    void syr(Matrix<T>& A, const Vector<T>& x, T alpha = T(1), bool upper = true,
             bool hermitian = false) const {
        detail::RawMatrix a = matrix_desc(A);
        detail::RawVector xd = vector_desc(x);
        int status = api().syr(&a, upper ? 1 : 0, hermitian ? 1 : 0, &xd, &alpha);
        detail::check_status(status, "Syr");
    }
    void syr2(Matrix<T>& A, const Vector<T>& x, const Vector<T>& y, T alpha = T(1),
              bool upper = true, bool hermitian = false) const {
        detail::RawMatrix a = matrix_desc(A);
        detail::RawVector xd = vector_desc(x);
        detail::RawVector yd = vector_desc(y);
        int status = api().syr2(&a, upper ? 1 : 0, hermitian ? 1 : 0, &xd, &yd, &alpha);
        detail::check_status(status, "Syr2");
    }

    // ------------------------------------------------------------------
    // LinearAlgebra-style products
    // ------------------------------------------------------------------

    Matrix<T> mul(const Matrix<T>& A, const Matrix<T>& B) const {
        if (A.cols() != B.rows()) {
            throw Error("Mul", Status::DimensionMismatch, 0, "inner dimensions do not match");
        }
        Matrix<T> C(A.rows(), B.cols());
        gemm(C, A, B);
        return C;
    }

    Vector<T> mul(const Matrix<T>& A, const Vector<T>& x) const {
        if (A.cols() != x.size()) {
            throw Error("Mul", Status::DimensionMismatch, 0,
                        "matrix and vector dimensions do not match");
        }
        Vector<T> y(A.rows());
        gemv(y, A, x);
        return y;
    }

    static detail::RawMatrix matrix_desc(Matrix<T>& m) {
        return {static_cast<void*>(m.data()), static_cast<std::size_t>(m.rows()),
                static_cast<std::size_t>(m.cols()), static_cast<std::size_t>(m.cols()),
                detail::ROW_MAJOR};
    }
    static detail::RawMatrix matrix_desc(const Matrix<T>& m) {
        return {const_cast<void*>(static_cast<const void*>(m.data())),
                static_cast<std::size_t>(m.rows()), static_cast<std::size_t>(m.cols()),
                static_cast<std::size_t>(m.cols()), detail::ROW_MAJOR};
    }
    static detail::RawVector vector_desc(Vector<T>& v) {
        return {static_cast<void*>(v.data()), static_cast<std::size_t>(v.size()), 1};
    }
    static detail::RawVector vector_desc(const Vector<T>& v) {
        return {const_cast<void*>(static_cast<const void*>(v.data())),
                static_cast<std::size_t>(v.size()), 1};
    }

  private:
    static std::size_t thread_count(std::size_t t) { return t == 0 ? 1 : t; }
    void* ptr_ = nullptr;
    const Api* api_ = nullptr;
};

template <typename T> inline Workspace<T>& default_workspace() {
    thread_local Workspace<T> ws;
    return ws;
}

template <typename T> inline Matrix<T> operator*(const Matrix<T>& A, const Matrix<T>& B) {
    return default_workspace<T>().mul(A, B);
}

template <typename T> inline Vector<T> operator*(const Matrix<T>& A, const Vector<T>& x) {
    return default_workspace<T>().mul(A, x);
}

template <typename T> inline typename Matrix<T>::Real Matrix<T>::norm() const {
    detail::RawVector v{const_cast<void*>(static_cast<const void*>(data())),
                        static_cast<std::size_t>(size()), 1};
    Real out{};
    const auto& api = detail::api<T>();
    int status = api.nrm2(&v, &out);
    detail::check_status(status, "Norm");
    return out;
}

template <typename T> inline T Matrix<T>::dot(const Matrix& other) const {
    if (rows_ != other.rows_ || cols_ != other.cols_) {
        throw std::invalid_argument("jabr: matrix dot dimension mismatch");
    }
    detail::RawVector x{const_cast<void*>(static_cast<const void*>(data())),
                        static_cast<std::size_t>(size()), 1};
    detail::RawVector y{const_cast<void*>(static_cast<const void*>(other.data())),
                        static_cast<std::size_t>(other.size()), 1};
    T out{};
    const auto& api = detail::api<T>();
    int status = api.dotc(&x, &y, &out);
    detail::check_status(status, "Dot");
    return out;
}

template <typename T> inline Matrix<T>& Matrix<T>::transposeInPlace() {
    *this = transpose();
    return *this;
}

template <typename T> inline typename Vector<T>::Real Vector<T>::norm() const {
    detail::RawVector v{const_cast<void*>(static_cast<const void*>(data())),
                        static_cast<std::size_t>(size()), 1};
    Real out{};
    const auto& api = detail::api<T>();
    int status = api.nrm2(&v, &out);
    detail::check_status(status, "Norm");
    return out;
}

template <typename T> inline T Vector<T>::dot(const Vector& other) const {
    if (size() != other.size()) {
        throw std::invalid_argument("jabr: vector dot dimension mismatch");
    }
    return default_workspace<T>().dotc(*this, other);
}

using MatrixF32 = Matrix<float>;
using MatrixF64 = Matrix<double>;
using MatrixC32 = Matrix<std::complex<float>>;
using MatrixC64 = Matrix<std::complex<double>>;
using VectorF32 = Vector<float>;
using VectorF64 = Vector<double>;
using VectorC32 = Vector<std::complex<float>>;
using VectorC64 = Vector<std::complex<double>>;

} // namespace jabr

#endif // JABR_CPP_MATRIX_HPP
