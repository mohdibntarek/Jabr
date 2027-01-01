#ifndef JABR_CPP_SPARSE_HPP
#define JABR_CPP_SPARSE_HPP

// Sparse direct factorizations (0-based compressed sparse columns) backed by
// libjabr's opaque sparse factor handles. Factor objects own their handle with
// RAII, are move-only, and support repeated solves.

#include "matrix.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace jabr {

/// A double-precision (or generic scalar) sparse matrix in 0-based CSC
/// format: `rowval`/`nzval` hold `nnz` entries, sorted by strictly ascending
/// row index within each column, and `colptr` has `cols + 1` entries starting
/// at 0 and ending at `nnz`. The CSC constructor adopts its vectors by rvalue
/// reference (pass temporaries or `std::move`), so the buffers are never copied;
/// passing an lvalue does not compile (copy it explicitly if that is intended).
/// It rejects non-canonical input (unsorted or duplicate row indices within a
/// column) with `InvalidArgument`; convert such input with `canonicalize`,
/// which sorts and sums duplicates into new arrays (`from_triplets` also sums
/// duplicates).
template <typename T> class SparseMatrix {
  public:
    using Scalar = T;
    using Index = typename Matrix<T>::Index;

    SparseMatrix() : colptr_(1, 0) {}

    SparseMatrix(Index rows, Index cols, std::vector<std::size_t>&& colptr,
                 std::vector<std::size_t>&& rowval, std::vector<T>&& nzval)
        : rows_(rows), cols_(cols), colptr_(std::move(colptr)), rowval_(std::move(rowval)),
          nzval_(std::move(nzval)) {
        validate();
    }

    /// Builds a canonical matrix from possibly non-canonical CSC arrays: each
    /// column's row indices are sorted (values permuted along) and duplicate
    /// row indices are summed. The inputs are not modified.
    static SparseMatrix canonicalize(Index rows, Index cols, const std::vector<std::size_t>& colptr,
                                     const std::vector<std::size_t>& rowval,
                                     const std::vector<T>& nzval) {
        check(rows, cols, colptr, rowval, nzval.size(), false);
        std::vector<std::tuple<std::size_t, std::size_t, T>> entries;
        entries.reserve(rowval.size());
        for (std::size_t j = 0; j + 1 < colptr.size(); ++j)
            for (std::size_t p = colptr[j]; p < colptr[j + 1]; ++p)
                entries.emplace_back(rowval[p], j, nzval[p]);
        return from_triplets(rows, cols, entries);
    }

    /// Builds a sparse matrix from (row, column, value) triplets. Duplicate
    /// entries are summed and entries are sorted by column then row.
    static SparseMatrix
    from_triplets(Index rows, Index cols,
                  const std::vector<std::tuple<std::size_t, std::size_t, T>>& entries) {
        if (rows < 0 || cols < 0)
            throw Error("SparseMatrix", Status::InvalidArgument, 0, "negative matrix dimensions");
        const std::size_t nr = static_cast<std::size_t>(rows);
        const std::size_t nc = static_cast<std::size_t>(cols);
        struct Entry {
            std::size_t row;
            std::size_t col;
            T val;
        };
        std::vector<Entry> items;
        items.reserve(entries.size());
        for (const auto& e : entries) {
            const std::size_t r = std::get<0>(e);
            const std::size_t c = std::get<1>(e);
            if (r >= nr)
                throw Error("SparseMatrix", Status::InvalidArgument, 0,
                            "triplet row index out of range");
            if (c >= nc)
                throw Error("SparseMatrix", Status::InvalidArgument, 0,
                            "triplet column index out of range");
            items.push_back({r, c, std::get<2>(e)});
        }
        std::sort(items.begin(), items.end(), [](const Entry& a, const Entry& b) {
            if (a.col != b.col)
                return a.col < b.col;
            return a.row < b.row;
        });
        std::vector<std::size_t> colptr(nc + 1, 0);
        std::vector<std::size_t> rowval;
        std::vector<T> nzval;
        rowval.reserve(items.size());
        nzval.reserve(items.size());
        std::size_t pos = 0;
        for (std::size_t j = 0; j < nc; ++j) {
            colptr[j] = rowval.size();
            while (pos < items.size() && items[pos].col == j) {
                const std::size_t r = items[pos].row;
                T sum{};
                while (pos < items.size() && items[pos].col == j && items[pos].row == r) {
                    sum += items[pos].val;
                    ++pos;
                }
                rowval.push_back(r);
                nzval.push_back(sum);
            }
        }
        colptr[nc] = rowval.size();
        return SparseMatrix(rows, cols, std::move(colptr), std::move(rowval), std::move(nzval));
    }

    /// Convenience overload taking separate row, column and value arrays.
    static SparseMatrix from_triplets(Index rows, Index cols,
                                      const std::vector<std::size_t>& row_idx,
                                      const std::vector<std::size_t>& col_idx,
                                      const std::vector<T>& values) {
        if (row_idx.size() != col_idx.size() || row_idx.size() != values.size())
            throw Error("SparseMatrix", Status::InvalidArgument, 0,
                        "triplet arrays must have the same length");
        std::vector<std::tuple<std::size_t, std::size_t, T>> entries;
        entries.reserve(values.size());
        for (std::size_t i = 0; i < values.size(); ++i)
            entries.emplace_back(row_idx[i], col_idx[i], values[i]);
        return from_triplets(rows, cols, entries);
    }

    /// Builds a sparse copy of a dense matrix, dropping exact zeros.
    static SparseMatrix from_dense(const Matrix<T>& a) {
        const Index m = a.rows();
        const Index n = a.cols();
        const std::size_t nc = static_cast<std::size_t>(n);
        std::vector<std::size_t> colptr(nc + 1, 0);
        std::vector<std::size_t> rowval;
        std::vector<T> nzval;
        for (std::size_t j = 0; j < nc; ++j) {
            colptr[j] = rowval.size();
            for (Index i = 0; i < m; ++i) {
                const T v = a(i, static_cast<Index>(j));
                if (v != T{}) {
                    rowval.push_back(static_cast<std::size_t>(i));
                    nzval.push_back(v);
                }
            }
        }
        colptr[nc] = rowval.size();
        return SparseMatrix(m, n, std::move(colptr), std::move(rowval), std::move(nzval));
    }

    Index rows() const noexcept { return rows_; }
    Index cols() const noexcept { return cols_; }
    std::size_t nnz() const noexcept { return nzval_.size(); }
    bool empty() const noexcept { return rows_ == 0 || cols_ == 0; }

    const std::vector<std::size_t>& colptr() const noexcept { return colptr_; }
    const std::vector<std::size_t>& rowval() const noexcept { return rowval_; }
    const std::vector<T>& nzval() const noexcept { return nzval_; }
    const std::vector<T>& values() const noexcept { return nzval_; }

    /// Converts to a dense row-major matrix.
    Matrix<T> to_dense() const {
        Matrix<T> out(rows_, cols_);
        for (std::size_t j = 0; j < static_cast<std::size_t>(cols_); ++j)
            for (std::size_t p = colptr_[j]; p < colptr_[j + 1]; ++p)
                out(static_cast<Index>(rowval_[p]), static_cast<Index>(j)) = nzval_[p];
        return out;
    }

    detail::RawSparseCsc descriptor() const noexcept {
        return {nzval_.empty() ? nullptr : static_cast<const void*>(nzval_.data()),
                colptr_.data(),
                rowval_.empty() ? nullptr : rowval_.data(),
                static_cast<std::size_t>(rows_),
                static_cast<std::size_t>(cols_),
                nzval_.size()};
    }

  private:
    void validate() const { check(rows_, cols_, colptr_, rowval_, nzval_.size(), true); }

    static void check(Index rows_, Index cols_, const std::vector<std::size_t>& colptr_,
                      const std::vector<std::size_t>& rowval_, std::size_t nnz_values,
                      bool canonical) {
        if (rows_ < 0 || cols_ < 0)
            throw Error("SparseMatrix", Status::InvalidArgument, 0, "negative matrix dimensions");
        const std::size_t nc = static_cast<std::size_t>(cols_);
        if (colptr_.size() != nc + 1)
            throw Error("SparseMatrix", Status::DimensionMismatch, 0,
                        "colptr must have cols + 1 entries");
        if (rowval_.size() != nnz_values)
            throw Error("SparseMatrix", Status::DimensionMismatch, 0,
                        "rowval and nzval must have the same length");
        if (colptr_[0] != 0)
            throw Error("SparseMatrix", Status::InvalidArgument, 0, "colptr[0] must be 0");
        for (std::size_t j = 0; j < nc; ++j) {
            const std::size_t cs = colptr_[j];
            const std::size_t ce = colptr_[j + 1];
            if (ce < cs)
                throw Error("SparseMatrix", Status::InvalidArgument, 0,
                            "column pointers must be nondecreasing");
            if (ce > rowval_.size())
                throw Error("SparseMatrix", Status::InvalidArgument, 0,
                            "column pointer exceeds number of nonzeros");
            bool first = true;
            std::size_t last_row = 0;
            for (std::size_t p = cs; p < ce; ++p) {
                const std::size_t r = rowval_[p];
                if (r >= static_cast<std::size_t>(rows_))
                    throw Error("SparseMatrix", Status::InvalidArgument, 0,
                                "row index out of range");
                if (canonical && !first && r <= last_row)
                    throw Error("SparseMatrix", Status::InvalidArgument, 0,
                                "row indices within a column are not strictly ascending (unsorted "
                                "or duplicate); convert the input with SparseMatrix::canonicalize");
                last_row = r;
                first = false;
            }
        }
        if (colptr_[nc] != rowval_.size())
            throw Error("SparseMatrix", Status::InvalidArgument, 0,
                        "colptr[cols] must equal the number of nonzeros");
    }

    Index rows_ = 0;
    Index cols_ = 0;
    std::vector<std::size_t> colptr_;
    std::vector<std::size_t> rowval_;
    std::vector<T> nzval_;
};

using SparseMatrixF32 = SparseMatrix<float>;
using SparseMatrixF64 = SparseMatrix<double>;
using SparseMatrixC32 = SparseMatrix<std::complex<float>>;
using SparseMatrixC64 = SparseMatrix<std::complex<double>>;

namespace detail {

/// Status check for the sparse factor constructors. SparseMatrix validated the
/// CSC structure, so INVALID_ARGUMENT means libjabr rejected the values or
/// (Cholesky/LDLT) upper-triangle-only storage.
inline void check_sparse_factor_status(int status, const char* op, std::size_t info) {
    if (status == static_cast<int>(Status::InvalidArgument))
        throw Error(op, Status::InvalidArgument, 0,
                    "the values contain NaN or Inf, or a Cholesky/LDLT input stores only its "
                    "strict upper triangle");
    check_status(status, op, info);
}

/// Shared RAII ownership and repeated-solve plumbing for sparse factors.
template <typename T> class SparseFactorBase {
  public:
    using Index = typename Matrix<T>::Index;
    using Api = detail::Api<T>;

    SparseFactorBase(const SparseFactorBase&) = delete;
    SparseFactorBase& operator=(const SparseFactorBase&) = delete;

    SparseFactorBase(SparseFactorBase&& other) noexcept
        : op_(other.op_), solve_op_(other.solve_op_), rows_(other.rows_), cols_(other.cols_),
          info_(other.info_), handle_(other.handle_), api_(other.api_) {
        other.handle_ = nullptr;
        other.api_ = nullptr;
    }

    SparseFactorBase& operator=(SparseFactorBase&& other) noexcept {
        if (this != &other) {
            close();
            op_ = other.op_;
            solve_op_ = other.solve_op_;
            rows_ = other.rows_;
            cols_ = other.cols_;
            info_ = other.info_;
            handle_ = other.handle_;
            api_ = other.api_;
            other.handle_ = nullptr;
            other.api_ = nullptr;
        }
        return *this;
    }

    ~SparseFactorBase() { close(); }

    bool success() const noexcept { return info_ == 0; }
    std::size_t info() const noexcept { return info_; }
    Index rows() const noexcept { return static_cast<Index>(rows_); }
    Index cols() const noexcept { return static_cast<Index>(cols_); }
    bool valid() const noexcept { return handle_ != nullptr; }

    /// Releases the native factor handle immediately. Idempotent.
    void close() noexcept {
        if (handle_ && api_)
            api_->sparse_factor_free(handle_);
        handle_ = nullptr;
        api_ = nullptr;
    }

    Vector<T> solve(const Vector<T>& b) const {
        ensure_valid();
        if (static_cast<std::size_t>(b.size()) != rows_)
            throw Error(solve_op_, Status::DimensionMismatch, 0,
                        "right-hand side has wrong length");
        Vector<T> x(cols());
        if (cols_ == 0)
            return x;
        int status = api_->sparse_factor_solve(handle_, b.data(), x.data());
        check_status(status, solve_op_);
        return x;
    }

    Matrix<T> solve(const Matrix<T>& b) const {
        ensure_valid();
        if (static_cast<std::size_t>(b.rows()) != rows_)
            throw Error(solve_op_, Status::DimensionMismatch, 0,
                        "right-hand side has wrong number of rows");
        Matrix<T> out(cols(), b.cols());
        if (cols_ == 0 || b.cols() == 0)
            return out;
        std::vector<T> bcol(rows_);
        std::vector<T> xcol(cols_);
        for (Index j = 0; j < b.cols(); ++j) {
            for (std::size_t i = 0; i < rows_; ++i)
                bcol[i] = b(static_cast<Index>(i), j);
            int status = api_->sparse_factor_solve(handle_, bcol.data(), xcol.data());
            check_status(status, solve_op_);
            for (std::size_t i = 0; i < cols_; ++i)
                out(static_cast<Index>(i), j) = xcol[i];
        }
        return out;
    }

  protected:
    SparseFactorBase(const char* op, const char* solve_op) : op_(op), solve_op_(solve_op) {}

    void adopt(const Api* api, void* handle, std::size_t rows, std::size_t cols,
               std::size_t info) noexcept {
        api_ = api;
        handle_ = handle;
        rows_ = rows;
        cols_ = cols;
        info_ = info;
    }

  private:
    void ensure_valid() const {
        if (!handle_ || !api_)
            throw Error(op_, Status::InvalidArgument, 0, "sparse factor handle has been released");
    }

    const char* op_ = nullptr;
    const char* solve_op_ = nullptr;
    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::size_t info_ = 0;
    void* handle_ = nullptr;
    const Api* api_ = nullptr;
};

} // namespace detail

/// Sparse Cholesky factorization A = L*L^H (lower factor, no pivoting). Only the
/// lower triangle (diagonal included) of A is read; strictly-upper entries are ignored.
template <typename T> class SparseCholeskyFactor : public detail::SparseFactorBase<T> {
    using Base = detail::SparseFactorBase<T>;

  public:
    explicit SparseCholeskyFactor(const SparseMatrix<T>& A, bool check = true)
        : Base("SparseCholesky", "SparseCholesky.Solve") {
        if (A.rows() != A.cols())
            throw Error("SparseCholesky", Status::DimensionMismatch, 0, "input must be square");
        const auto& api = detail::api<T>();
        const detail::RawSparseCsc desc = A.descriptor();
        void* handle = nullptr;
        std::size_t info = 0;
        int status = api.sparse_cholesky_factor(&desc, check ? 1 : 0, &handle, &info);
        detail::check_sparse_factor_status(status, "SparseCholesky", info);
        if (!handle)
            throw Error("SparseCholesky", Status::OutOfMemory, 0,
                        "libjabr returned a null factor handle");
        this->adopt(&api, handle, static_cast<std::size_t>(A.rows()),
                    static_cast<std::size_t>(A.cols()), info);
    }
};

/// Sparse LDL^T factorization of a symmetric/Hermitian matrix. Only the lower
/// triangle (diagonal included) of A is read; strictly-upper entries are ignored.
template <typename T> class SparseLDLTFactor : public detail::SparseFactorBase<T> {
    using Base = detail::SparseFactorBase<T>;

  public:
    explicit SparseLDLTFactor(const SparseMatrix<T>& A) : Base("SparseLDLT", "SparseLDLT.Solve") {
        if (A.rows() != A.cols())
            throw Error("SparseLDLT", Status::DimensionMismatch, 0, "input must be square");
        const auto& api = detail::api<T>();
        const detail::RawSparseCsc desc = A.descriptor();
        void* handle = nullptr;
        std::size_t info = 0;
        int status = api.sparse_ldlt_factor(&desc, &handle, &info);
        detail::check_sparse_factor_status(status, "SparseLDLT", info);
        if (!handle)
            throw Error("SparseLDLT", Status::OutOfMemory, 0,
                        "libjabr returned a null factor handle");
        this->adopt(&api, handle, static_cast<std::size_t>(A.rows()),
                    static_cast<std::size_t>(A.cols()), info);
    }
};

/// Sparse LU factorization with partial pivoting.
template <typename T> class SparseLUFactor : public detail::SparseFactorBase<T> {
    using Base = detail::SparseFactorBase<T>;

  public:
    explicit SparseLUFactor(const SparseMatrix<T>& A) : Base("SparseLU", "SparseLU.Solve") {
        if (A.rows() != A.cols())
            throw Error("SparseLU", Status::DimensionMismatch, 0, "input must be square");
        const auto& api = detail::api<T>();
        const detail::RawSparseCsc desc = A.descriptor();
        void* handle = nullptr;
        std::size_t info = 0;
        int status = api.sparse_lu_factor(&desc, &handle, &info);
        detail::check_sparse_factor_status(status, "SparseLU", info);
        if (!handle)
            throw Error("SparseLU", Status::OutOfMemory, 0,
                        "libjabr returned a null factor handle");
        this->adopt(&api, handle, static_cast<std::size_t>(A.rows()),
                    static_cast<std::size_t>(A.cols()), info);
    }
};

/// Sparse Householder QR factorization (requires rows >= cols).
template <typename T> class SparseQRFactor : public detail::SparseFactorBase<T> {
    using Base = detail::SparseFactorBase<T>;

  public:
    explicit SparseQRFactor(const SparseMatrix<T>& A) : Base("SparseQR", "SparseQR.Solve") {
        if (A.rows() < A.cols())
            throw Error("SparseQR", Status::DimensionMismatch, 0, "input must have rows >= cols");
        const auto& api = detail::api<T>();
        const detail::RawSparseCsc desc = A.descriptor();
        void* handle = nullptr;
        std::size_t info = 0;
        int status = api.sparse_qr_factor(&desc, &handle, &info);
        detail::check_sparse_factor_status(status, "SparseQR", info);
        if (!handle)
            throw Error("SparseQR", Status::OutOfMemory, 0,
                        "libjabr returned a null factor handle");
        this->adopt(&api, handle, static_cast<std::size_t>(A.rows()),
                    static_cast<std::size_t>(A.cols()), info);
    }
};

} // namespace jabr

#endif // JABR_CPP_SPARSE_HPP
