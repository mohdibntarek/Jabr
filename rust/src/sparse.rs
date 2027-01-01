use crate::error::{check_status, Error, Status};
use crate::matrix::Matrix;
use crate::scalar::{Api, Scalar};
use crate::sys;
use crate::workspace::{b2i, Workspace};
use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::Mutex;

/// Options for sparse Cholesky. By default Cholesky checks that pivots are
/// positive definite; set `no_check` to skip that check.
#[derive(Debug, Clone, Copy, Default)]
pub struct SparseCholeskyOptions {
    pub no_check: bool,
}

fn dim_error(op: &'static str, msg: impl Into<String>) -> Error {
    Error {
        op,
        status: Status::DimensionMismatch,
        info: 0,
        message: Some(msg.into()),
    }
}

/// A validated 0-based compressed sparse column (CSC) matrix.
///
/// Column `j` occupies `colptr[j]..colptr[j+1]` in `rowval` and `values`, and
/// row indices are strictly ascending inside every column (canonical form:
/// sorted, no duplicates). Constructors reject non-canonical input; convert it
/// with [`SparseMatrix::canonicalize`].
#[derive(Clone, Debug, PartialEq)]
pub struct SparseMatrix<T: Scalar> {
    rows: usize,
    cols: usize,
    colptr: Vec<usize>,
    rowval: Vec<usize>,
    values: Vec<T>,
}

impl<T: Scalar> SparseMatrix<T> {
    /// Builds a validated CSC matrix from its arrays, taking ownership of the
    /// vectors (no copy). Row indices must be strictly ascending inside each
    /// column: unsorted or duplicate row indices are rejected with
    /// `InvalidArgument` (convert such input with
    /// [`SparseMatrix::canonicalize`]).
    pub fn from_csc(
        rows: usize,
        cols: usize,
        colptr: Vec<usize>,
        rowval: Vec<usize>,
        values: Vec<T>,
    ) -> Result<Self, Error> {
        let mat = Self {
            rows,
            cols,
            colptr,
            rowval,
            values,
        };
        mat.validate("SparseMatrix::from_csc")?;
        Ok(mat)
    }

    /// Builds a canonical CSC matrix from possibly non-canonical borrowed
    /// arrays: each column's row indices are sorted (values permuted along)
    /// and duplicate row indices are summed. The inputs are not modified; the
    /// result owns newly allocated arrays.
    pub fn canonicalize(
        rows: usize,
        cols: usize,
        colptr: &[usize],
        rowval: &[usize],
        values: &[T],
    ) -> Result<Self, Error> {
        const OP: &str = "SparseMatrix::canonicalize";
        Self::check_csc(OP, (rows, cols), colptr, rowval, values.len(), false)?;
        let mut out_ptr = Vec::with_capacity(cols + 1);
        let mut out_row = Vec::with_capacity(rowval.len());
        let mut out_val: Vec<T> = Vec::with_capacity(values.len());
        out_ptr.push(0);
        let mut perm: Vec<usize> = Vec::new();
        for j in 0..cols {
            perm.clear();
            perm.extend(colptr[j]..colptr[j + 1]);
            perm.sort_by_key(|&p| rowval[p]);
            let mut k = 0;
            while k < perm.len() {
                let r = rowval[perm[k]];
                let mut v = values[perm[k]];
                k += 1;
                while k < perm.len() && rowval[perm[k]] == r {
                    v = v + values[perm[k]];
                    k += 1;
                }
                out_row.push(r);
                out_val.push(v);
            }
            out_ptr.push(out_row.len());
        }
        Self::from_csc(rows, cols, out_ptr, out_row, out_val)
    }

    /// Alias for [`SparseMatrix::from_csc`].
    pub fn new(
        rows: usize,
        cols: usize,
        colptr: Vec<usize>,
        rowval: Vec<usize>,
        values: Vec<T>,
    ) -> Result<Self, Error> {
        Self::from_csc(rows, cols, colptr, rowval, values)
    }

    /// Builds a validated CSC matrix by copying borrowed slices.
    pub fn from_csc_slices(
        rows: usize,
        cols: usize,
        colptr: &[usize],
        rowval: &[usize],
        values: &[T],
    ) -> Result<Self, Error> {
        Self::from_csc(
            rows,
            cols,
            colptr.to_vec(),
            rowval.to_vec(),
            values.to_vec(),
        )
    }

    /// Builds a validated CSC matrix from `(row, col, value)` triplets.
    /// Duplicate entries are summed; entries may be supplied in any order.
    pub fn from_triplets(
        rows: usize,
        cols: usize,
        triplets: &[(usize, usize, T)],
    ) -> Result<Self, Error> {
        const OP: &str = "SparseMatrix::from_triplets";
        let mut entries: Vec<(usize, usize, T)> = Vec::with_capacity(triplets.len());
        for &(row, col, value) in triplets {
            if row >= rows || col >= cols {
                return Err(Error::new(
                    OP,
                    Status::InvalidArgument,
                    format!("entry ({row}, {col}) is out of range for {rows}x{cols}"),
                ));
            }
            entries.push((col, row, value));
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut colptr = vec![0usize; cols + 1];
        let mut rowval = Vec::with_capacity(entries.len());
        let mut values = Vec::with_capacity(entries.len());
        let mut i = 0;
        while i < entries.len() {
            let col = entries[i].0;
            let row = entries[i].1;
            let mut value = entries[i].2;
            i += 1;
            while i < entries.len() && entries[i].0 == col && entries[i].1 == row {
                value = value + entries[i].2;
                i += 1;
            }
            rowval.push(row);
            values.push(value);
            colptr[col + 1] += 1;
        }
        for j in 0..cols {
            colptr[j + 1] += colptr[j];
        }
        Self::from_csc(rows, cols, colptr, rowval, values)
    }

    /// Validates the CSC structure and returns a descriptive error when it is
    /// malformed.
    pub fn validate(&self, op: &'static str) -> Result<(), Error> {
        Self::check_csc(
            op,
            (self.rows, self.cols),
            &self.colptr,
            &self.rowval,
            self.values.len(),
            true,
        )
    }

    fn check_csc(
        op: &'static str,
        (rows, cols): (usize, usize),
        colptr: &[usize],
        rowval: &[usize],
        nvalues: usize,
        canonical: bool,
    ) -> Result<(), Error> {
        if cols == usize::MAX || colptr.len() != cols + 1 {
            return Err(Error::new(
                op,
                Status::DimensionMismatch,
                format!(
                    "colptr has {} entries, expected {}",
                    colptr.len(),
                    cols.saturating_add(1)
                ),
            ));
        }
        if rowval.len() != nvalues {
            return Err(Error::new(
                op,
                Status::DimensionMismatch,
                format!(
                    "rowval length {} does not match values length {}",
                    rowval.len(),
                    nvalues
                ),
            ));
        }
        if colptr[0] != 0 {
            return Err(Error::new(
                op,
                Status::InvalidArgument,
                format!("colptr[0] must be 0, got {}", colptr[0]),
            ));
        }
        for j in 0..cols {
            let start = colptr[j];
            let end = colptr[j + 1];
            if end < start || end > rowval.len() {
                return Err(Error::new(
                    op,
                    Status::InvalidArgument,
                    format!("invalid colptr range {start}..{end} at column {j}"),
                ));
            }
            let mut last = 0usize;
            let mut first = true;
            for p in start..end {
                let r = rowval[p];
                if r >= rows {
                    return Err(Error::new(
                        op,
                        Status::InvalidArgument,
                        format!(
                            "row index {r} at position {p} is out of range for {} rows",
                            rows
                        ),
                    ));
                }
                if canonical && !first && r <= last {
                    return Err(Error::new(
                        op,
                        Status::InvalidArgument,
                        format!(
                            "row indices in column {j} are not strictly ascending (got {last} then {r}: unsorted or duplicate); convert the arrays with SparseMatrix::canonicalize first"
                        ),
                    ));
                }
                last = r;
                first = false;
            }
        }
        if colptr[cols] != rowval.len() {
            return Err(Error::new(
                op,
                Status::InvalidArgument,
                format!(
                    "colptr[cols] = {} does not match nnz {}",
                    colptr[cols],
                    rowval.len()
                ),
            ));
        }
        Ok(())
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    pub fn colptr(&self) -> &[usize] {
        &self.colptr
    }

    pub fn rowval(&self) -> &[usize] {
        &self.rowval
    }

    pub fn values(&self) -> &[T] {
        &self.values
    }

    /// Computes the sparse matrix-vector product `A * x`.
    pub fn mul_vec(&self, x: &[T]) -> Result<Vec<T>, Error> {
        const OP: &str = "SparseMatrix::mul_vec";
        if x.len() != self.cols {
            return Err(dim_error(
                OP,
                format!("vector has length {}, expected {}", x.len(), self.cols),
            ));
        }
        let mut y = vec![T::zero(); self.rows];
        for j in 0..self.cols {
            let xj = x[j];
            for p in self.colptr[j]..self.colptr[j + 1] {
                let r = self.rowval[p];
                y[r] = y[r] + self.values[p] * xj;
            }
        }
        Ok(y)
    }

    fn csc_desc(&self) -> sys::jabr_sparse_csc {
        sys::jabr_sparse_csc {
            data: if self.values.is_empty() {
                ptr::null()
            } else {
                self.values.as_ptr() as *const c_void
            },
            colptr: self.colptr.as_ptr(),
            rowval: if self.rowval.is_empty() {
                ptr::null()
            } else {
                self.rowval.as_ptr()
            },
            rows: self.rows,
            cols: self.cols,
            nnz: self.values.len(),
        }
    }
}

/// Alias for [`SparseMatrix`] emphasizing the CSC storage format.
pub type SparseCsc<T> = SparseMatrix<T>;

const SPARSE_VALUES_HINT: &str =
    "the values contain NaN or Inf, or a Cholesky/LDLT input stores only its strict upper triangle";

struct SparseHandle<T: Scalar> {
    api: &'static Api<T>,
    handle: *mut c_void,
    rows: usize,
    cols: usize,
    info: usize,
    lock: Mutex<()>,
}

// The factor handle is immutable during solves, solves are serialized by
// `lock`, and the C allocator is thread-safe, so an owned handle can be moved
// or shared between threads safely.
unsafe impl<T: Scalar> Send for SparseHandle<T> {}
unsafe impl<T: Scalar> Sync for SparseHandle<T> {}

impl<T: Scalar> Drop for SparseHandle<T> {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.api.sparse_factor_free)(self.handle) };
            self.handle = ptr::null_mut();
        }
    }
}

impl<T: Scalar> SparseHandle<T> {
    fn from_raw(
        op: &'static str,
        api: &'static Api<T>,
        status: c_int,
        handle: *mut c_void,
        info: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self, Error> {
        if let Err(err) = check_status(op, status, info) {
            // The C API clears *out on failure, but free defensively if a
            // non-null handle was returned alongside an error status.
            if !handle.is_null() {
                unsafe { (api.sparse_factor_free)(handle) };
            }
            if err.status == Status::InvalidArgument {
                // The CSC structure was validated on construction, so libjabr
                // rejected the values or (Cholesky/LDLT) upper-triangle-only
                // storage.
                return Err(Error::new(op, Status::InvalidArgument, SPARSE_VALUES_HINT));
            }
            return Err(err);
        }
        if handle.is_null() {
            return Err(Error::new(
                op,
                Status::OutOfMemory,
                "libjabr returned a null sparse factor handle",
            ));
        }
        Ok(Self {
            api,
            handle,
            rows,
            cols,
            info,
            lock: Mutex::new(()),
        })
    }

    fn success(&self) -> bool {
        self.info == 0
    }

    fn info(&self) -> usize {
        self.info
    }

    fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    fn solve_unlocked(&self, op: &'static str, b: &[T], x: &mut [T]) -> Result<(), Error> {
        let status = unsafe {
            (self.api.sparse_factor_solve)(self.handle as *const c_void, b.as_ptr(), x.as_mut_ptr())
        };
        check_status(op, status, 0)
    }

    fn solve_vec(&self, op: &'static str, b: &[T]) -> Result<Vec<T>, Error> {
        if b.len() != self.rows {
            return Err(dim_error(
                op,
                format!(
                    "right-hand side has length {}, expected {}",
                    b.len(),
                    self.rows
                ),
            ));
        }
        let mut x = vec![T::zero(); self.cols];
        if self.cols == 0 {
            return Ok(x);
        }
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.solve_unlocked(op, b, &mut x)?;
        Ok(x)
    }

    fn solve_matrix(&self, op: &'static str, b: &Matrix<T>) -> Result<Matrix<T>, Error> {
        if b.rows() != self.rows {
            return Err(dim_error(
                op,
                format!(
                    "right-hand side has {} rows, expected {}",
                    b.rows(),
                    self.rows
                ),
            ));
        }
        let nrhs = b.cols();
        let mut out = Matrix::zeros(self.cols, nrhs);
        if self.cols == 0 || nrhs == 0 {
            return Ok(out);
        }
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut col_in = vec![T::zero(); self.rows];
        let mut col_out = vec![T::zero(); self.cols];
        for j in 0..nrhs {
            for i in 0..self.rows {
                col_in[i] = b.at(i, j);
            }
            self.solve_unlocked(op, &col_in, &mut col_out)?;
            for i in 0..self.cols {
                out.set(i, j, col_out[i]);
            }
        }
        Ok(out)
    }
}

macro_rules! define_sparse_factor {
    ($name:ident, $op:literal) => {
        /// Owned sparse direct factorization handle. Dropping it releases the
        /// native factor.
        pub struct $name<T: Scalar> {
            handle: SparseHandle<T>,
        }

        impl<T: Scalar> $name<T> {
            /// Reports whether the factorization succeeded (`info == 0`).
            pub fn success(&self) -> bool {
                self.handle.success()
            }

            /// Returns the reported pivot info (0 on success).
            pub fn info(&self) -> usize {
                self.handle.info()
            }

            /// Returns the factor dimensions `(rows, cols)`.
            pub fn shape(&self) -> (usize, usize) {
                self.handle.shape()
            }

            /// Solves `A * X = B` for a matrix right-hand side (one solve per
            /// column of `B`).
            pub fn solve(&self, b: &Matrix<T>) -> Result<Matrix<T>, Error> {
                self.handle.solve_matrix(concat!($op, ".Solve"), b)
            }

            /// Solves `A * x = b` for a vector right-hand side.
            pub fn solve_vec(&self, b: &[T]) -> Result<Vec<T>, Error> {
                self.handle.solve_vec(concat!($op, ".SolveVec"), b)
            }
        }

        impl<T: Scalar> std::fmt::Debug for $name<T> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct(stringify!($name))
                    .field("rows", &self.handle.rows)
                    .field("cols", &self.handle.cols)
                    .field("info", &self.handle.info)
                    .finish()
            }
        }
    };
}

define_sparse_factor!(SparseCholeskyFactor, "SparseCholesky");
define_sparse_factor!(SparseLDLTFactor, "SparseLDLT");
define_sparse_factor!(SparseLUFactor, "SparseLU");
define_sparse_factor!(SparseQRFactor, "SparseQR");

impl<T: Scalar> Workspace<T> {
    /// Sparse Cholesky factorization `A = L * L^H` with default options.
    /// Only the lower triangle (diagonal included) of `a` is read;
    /// strictly-upper entries are ignored.
    pub fn sparse_cholesky(&self, a: &SparseMatrix<T>) -> Result<SparseCholeskyFactor<T>, Error> {
        self.sparse_cholesky_with(a, SparseCholeskyOptions::default())
    }

    /// Sparse Cholesky factorization with explicit options.
    pub fn sparse_cholesky_with(
        &self,
        a: &SparseMatrix<T>,
        opts: SparseCholeskyOptions,
    ) -> Result<SparseCholeskyFactor<T>, Error> {
        if a.rows() != a.cols() {
            return Err(dim_error(
                "SparseCholesky",
                format!("input must be square, got {}x{}", a.rows(), a.cols()),
            ));
        }
        let api = T::api()?;
        let desc = a.csc_desc();
        let mut out: *mut c_void = ptr::null_mut();
        let mut info = 0usize;
        let status = unsafe {
            (api.sparse_cholesky_factor)(&desc, b2i(!opts.no_check), &mut out, &mut info)
        };
        let handle =
            SparseHandle::from_raw("SparseCholesky", api, status, out, info, a.rows(), a.cols())?;
        Ok(SparseCholeskyFactor { handle })
    }

    /// Sparse symmetric/Hermitian LDL^T factorization. Only the lower
    /// triangle (diagonal included) of `a` is read; strictly-upper entries
    /// are ignored.
    pub fn sparse_ldlt(&self, a: &SparseMatrix<T>) -> Result<SparseLDLTFactor<T>, Error> {
        if a.rows() != a.cols() {
            return Err(dim_error(
                "SparseLDLT",
                format!("input must be square, got {}x{}", a.rows(), a.cols()),
            ));
        }
        let api = T::api()?;
        let desc = a.csc_desc();
        let mut out: *mut c_void = ptr::null_mut();
        let mut info = 0usize;
        let status = unsafe { (api.sparse_ldlt_factor)(&desc, &mut out, &mut info) };
        let handle =
            SparseHandle::from_raw("SparseLDLT", api, status, out, info, a.rows(), a.cols())?;
        Ok(SparseLDLTFactor { handle })
    }

    /// Sparse LU factorization with partial pivoting.
    pub fn sparse_lu(&self, a: &SparseMatrix<T>) -> Result<SparseLUFactor<T>, Error> {
        if a.rows() != a.cols() {
            return Err(dim_error(
                "SparseLU",
                format!("input must be square, got {}x{}", a.rows(), a.cols()),
            ));
        }
        let api = T::api()?;
        let desc = a.csc_desc();
        let mut out: *mut c_void = ptr::null_mut();
        let mut info = 0usize;
        let status = unsafe { (api.sparse_lu_factor)(&desc, &mut out, &mut info) };
        let handle =
            SparseHandle::from_raw("SparseLU", api, status, out, info, a.rows(), a.cols())?;
        Ok(SparseLUFactor { handle })
    }

    /// Sparse Householder QR factorization (requires `rows >= cols`).
    pub fn sparse_qr(&self, a: &SparseMatrix<T>) -> Result<SparseQRFactor<T>, Error> {
        if a.rows() < a.cols() {
            return Err(dim_error(
                "SparseQR",
                format!("QR requires rows >= cols, got {}x{}", a.rows(), a.cols()),
            ));
        }
        let api = T::api()?;
        let desc = a.csc_desc();
        let mut out: *mut c_void = ptr::null_mut();
        let mut info = 0usize;
        let status = unsafe { (api.sparse_qr_factor)(&desc, &mut out, &mut info) };
        let handle =
            SparseHandle::from_raw("SparseQR", api, status, out, info, a.rows(), a.cols())?;
        Ok(SparseQRFactor { handle })
    }
}
