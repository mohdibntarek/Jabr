use crate::error::{check_status, Error, Status};
use crate::matrix::{AsMatrixMut, AsMatrixRef, Layout, Matrix, MatrixView, Op};
use crate::scalar::{RealScalar, Scalar};
use crate::sys;
use crate::workspace::{b2i, thread_count, Workspace};
use std::ffi::c_void;

/// Options for CholeskyWith. The default reads the upper triangle, checks
/// positive definiteness and uses one thread. Complex inputs are Hermitian.
#[derive(Debug, Clone, Copy, Default)]
pub struct CholeskyOptions {
    pub lower: bool,
    pub no_check: bool,
    pub threads: usize,
}

/// Options for LUWith.
#[derive(Debug, Clone, Copy, Default)]
pub struct LUOptions {
    pub no_check: bool,
    pub threads: usize,
}

/// Options for QRWith.
#[derive(Debug, Clone, Copy, Default)]
pub struct QROptions {
    pub pivot: bool,
    pub threads: usize,
}

/// Options for LDLTWith. Complex inputs are Hermitian.
#[derive(Debug, Clone, Copy, Default)]
pub struct LDLTOptions {
    pub lower: bool,
    pub unpivoted: bool,
    pub no_check: bool,
    pub threads: usize,
}

/// Options for LQWith.
#[derive(Debug, Clone, Copy, Default)]
pub struct LQOptions {
    pub threads: usize,
}

/// Options for the eigen calls. `lower` selects the triangle read by
/// `eigen_sym_with`/`eigvals_sym_with` (upper by default). SVD options live in
/// [`SVDOptions`].
#[derive(Debug, Clone, Copy, Default)]
pub struct EigenOptions {
    pub lower: bool,
    pub threads: usize,
}

/// Options for SVDWith (thin factors by default).
#[derive(Debug, Clone, Copy, Default)]
pub struct SVDOptions {
    pub full: bool,
    pub threads: usize,
}

fn col_major_desc<T: Scalar>(buf: &mut [T], rows: usize, cols: usize) -> sys::jabr_matrix {
    let ld = rows.max(1);
    let data = if buf.is_empty() {
        std::ptr::null_mut()
    } else {
        buf.as_mut_ptr() as *mut c_void
    };
    sys::jabr_matrix {
        data,
        rows,
        cols,
        ld,
        layout: sys::JABR_COL_MAJOR,
    }
}

/// Row-major `Matrix` from a column-major buffer with `ld = max(rows, 1)`,
/// transposed in cache-sized tiles.
fn from_col_major_buf<T: Scalar>(buf: &[T], rows: usize, cols: usize) -> Matrix<T> {
    const TILE: usize = 32;
    let ld = rows.max(1);
    let mut out = vec![T::zero(); rows * cols];
    for j0 in (0..cols).step_by(TILE) {
        let j1 = (j0 + TILE).min(cols);
        for i0 in (0..rows).step_by(TILE) {
            let i1 = (i0 + TILE).min(rows);
            for j in j0..j1 {
                let col = &buf[j * ld..];
                for i in i0..i1 {
                    out[i * cols + j] = col[i];
                }
            }
        }
    }
    Matrix::from_vec(out, rows, cols).expect("buffer length matches rows * cols")
}

/// Column-major factor storage, exactly as libjabr writes it
/// (`ld = max(rows, 1)`). Factorizations keep this buffer instead of
/// transposing it into a row-major `Matrix`; solves pass it to libjabr as a
/// column-major descriptor and only the accessors (`factors()`, `l()`, ...)
/// materialize row-major copies.
#[derive(Clone)]
struct ColMat<T: Scalar> {
    buf: Vec<T>,
    rows: usize,
    cols: usize,
}

impl<T: Scalar> ColMat<T> {
    fn new(buf: Vec<T>, rows: usize, cols: usize) -> Self {
        debug_assert_eq!(buf.len(), rows * cols);
        Self { buf, rows, cols }
    }

    #[inline]
    fn ld(&self) -> usize {
        self.rows.max(1)
    }

    #[inline]
    fn at(&self, i: usize, j: usize) -> T {
        self.buf[j * self.ld() + i]
    }

    /// Leading `rows x cols` block as a column-major view.
    fn block(&self, rows: usize, cols: usize) -> MatrixView<'_, T> {
        MatrixView::new(&self.buf, rows, cols, self.ld(), Layout::ColMajor)
            .expect("factor block lies inside the factor buffer")
    }

    fn as_view(&self) -> MatrixView<'_, T> {
        self.block(self.rows, self.cols)
    }

    fn to_matrix(&self) -> Matrix<T> {
        from_col_major_buf(&self.buf, self.rows, self.cols)
    }
}

fn desc_at<T: Scalar>(d: &sys::jabr_matrix, i: usize, j: usize) -> T {
    let idx = if d.layout == sys::JABR_ROW_MAJOR {
        i * d.ld + j
    } else {
        j * d.ld + i
    };
    unsafe { *(d.data as *const T).add(idx) }
}

fn trsm_desc_matrix<T: Scalar>(
    ws: &Workspace<T>,
    a: &sys::jabr_matrix,
    work: &mut Matrix<T>,
    alpha: T,
    upper: bool,
    op: Op,
    unit: bool,
    threads: usize,
) -> Result<(), Error> {
    let wd = work.as_view_mut().matrix_desc_mut();
    ws.trsm_desc(a, &wd, alpha, upper, op, unit, threads)
}

fn singular_error(op: &'static str, info: usize) -> Error {
    Error {
        op,
        status: Status::Singular,
        info,
        message: None,
    }
}

fn dim_error(op: &'static str, msg: impl Into<String>) -> Error {
    Error {
        op,
        status: Status::DimensionMismatch,
        info: 0,
        message: Some(msg.into()),
    }
}

// ===========================================================================
// Cholesky
// ===========================================================================

impl<T: Scalar> Workspace<T> {
    pub fn cholesky<A: AsMatrixRef<T>>(&self, a: A) -> Result<CholeskyFactor<'_, T>, Error> {
        self.cholesky_with(a, CholeskyOptions::default())
    }

    pub fn cholesky_with<A: AsMatrixRef<T>>(
        &self,
        a: A,
        opts: CholeskyOptions,
    ) -> Result<CholeskyFactor<'_, T>, Error> {
        let ad = a.matrix_desc();
        if ad.rows != ad.cols {
            return Err(dim_error(
                "Cholesky",
                format!("input must be square, got {}x{}", ad.rows, ad.cols),
            ));
        }
        let n = ad.rows;
        let threads = thread_count(opts.threads);
        let mut raw = vec![T::zero(); n * n];
        let ld = col_major_desc(&mut raw, n, n);
        let mut info = 0usize;
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let status = unsafe {
            (self.api.cholesky_factor)(
                self.ptr,
                &ad,
                &ld,
                b2i(!opts.lower),
                1,
                b2i(!opts.no_check),
                threads,
                &mut info,
            )
        };
        drop(_g);
        check_status("Cholesky", status, info)?;
        Ok(CholeskyFactor {
            ws: self,
            data: ColMat::new(raw, n, n),
            n,
            info,
            threads,
        })
    }
}

/// Cholesky factorization `A = L * L^H`.
pub struct CholeskyFactor<'a, T: Scalar> {
    ws: &'a Workspace<T>,
    data: ColMat<T>,
    n: usize,
    info: usize,
    threads: usize,
}

impl<'a, T: Scalar> CholeskyFactor<'a, T> {
    pub fn success(&self) -> bool {
        self.info == 0
    }

    pub fn info(&self) -> usize {
        self.info
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.n, self.n)
    }

    pub fn factors(&self) -> Matrix<T> {
        self.data.to_matrix()
    }

    pub fn l(&self) -> Matrix<T> {
        let mut out = Matrix::zeros(self.n, self.n);
        for i in 0..self.n {
            for j in 0..=i {
                out.set(i, j, self.data.at(i, j));
            }
        }
        out
    }

    pub fn u(&self) -> Matrix<T> {
        self.l().adjoint()
    }

    fn solve_work(&self, work: &mut Matrix<T>) -> Result<(), Error> {
        let ad = self.data.as_view().matrix_desc();
        trsm_desc_matrix(
            self.ws,
            &ad,
            work,
            T::one(),
            false,
            Op::N,
            false,
            self.threads,
        )?;
        let op = if T::IS_COMPLEX { Op::C } else { Op::T };
        trsm_desc_matrix(self.ws, &ad, work, T::one(), false, op, false, self.threads)
    }

    pub fn solve(&self, b: &Matrix<T>) -> Result<Matrix<T>, Error> {
        if b.rows() != self.n {
            return Err(dim_error(
                "Cholesky.Solve",
                format!("right-hand side has {} rows, expected {}", b.rows(), self.n),
            ));
        }
        let mut work = b.clone();
        self.solve_work(&mut work)?;
        Ok(work)
    }

    pub fn solve_vec(&self, b: &[T]) -> Result<Vec<T>, Error> {
        if b.len() != self.n {
            return Err(dim_error(
                "Cholesky.SolveVec",
                format!(
                    "right-hand side has length {}, expected {}",
                    b.len(),
                    self.n
                ),
            ));
        }
        let mut work = Matrix::zeros(self.n, 1);
        for i in 0..self.n {
            work.set(i, 0, b[i]);
        }
        self.solve_work(&mut work)?;
        Ok((0..self.n).map(|i| work.at(i, 0)).collect())
    }

    pub fn reconstruct(&self) -> Result<Matrix<T>, Error> {
        let l = self.l();
        let u = l.adjoint();
        self.ws.mul(l.as_view(), u.as_view())
    }

    pub fn det(&self) -> Result<T, Error> {
        let mut d = T::one();
        for i in 0..self.n {
            d = d * self.data.at(i, i);
        }
        Ok(d * d)
    }
}

// ===========================================================================
// LDLT
// ===========================================================================

impl<T: Scalar> Workspace<T> {
    pub fn ldlt<A: AsMatrixRef<T>>(&self, a: A) -> Result<LDLTFactor<'_, T>, Error> {
        self.ldlt_with(a, LDLTOptions::default())
    }

    pub fn ldlt_with<A: AsMatrixRef<T>>(
        &self,
        a: A,
        opts: LDLTOptions,
    ) -> Result<LDLTFactor<'_, T>, Error> {
        let ad = a.matrix_desc();
        if ad.rows != ad.cols {
            return Err(dim_error(
                "LDLT",
                format!("input must be square, got {}x{}", ad.rows, ad.cols),
            ));
        }
        let n = ad.rows;
        let threads = thread_count(opts.threads);
        let herm = T::IS_COMPLEX;
        let mut lraw = vec![T::zero(); n * n];
        let ldesc = col_major_desc(&mut lraw, n, n);
        let mut perm = vec![0usize; n];
        let mut block2 = vec![0u8; n];
        // D is block diagonal: keep its diagonal and the lower entry of each
        // 2x2 block instead of a dense n x n matrix.
        let mut ddiag = vec![T::zero(); n];
        let mut dsub = vec![T::zero(); n];
        let mut info = 0usize;
        let status = if opts.unpivoted {
            // The unpivoted kernel has no compact form; D is diagonal.
            let mut draw = vec![T::zero(); n * n];
            let ddesc = col_major_desc(&mut draw, n, n);
            let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            let st = unsafe {
                (self.api.ldlt_unpivoted_factor_0b)(
                    self.ptr,
                    &ad,
                    &ldesc,
                    &ddesc,
                    perm.as_mut_ptr(),
                    block2.as_mut_ptr(),
                    b2i(!opts.lower),
                    b2i(herm),
                    b2i(!opts.no_check),
                    threads,
                    &mut info,
                )
            };
            drop(_g);
            for k in 0..n {
                ddiag[k] = draw[k * n + k];
            }
            st
        } else {
            let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                (self.api.ldlt_factor_compact_0b)(
                    self.ptr,
                    &ad,
                    &ldesc,
                    ddiag.as_mut_ptr(),
                    dsub.as_mut_ptr(),
                    perm.as_mut_ptr(),
                    block2.as_mut_ptr(),
                    b2i(!opts.lower),
                    b2i(herm),
                    b2i(!opts.no_check),
                    threads,
                    &mut info,
                )
            }
        };
        check_status("LDLT", status, info)?;
        Ok(LDLTFactor {
            ws: self,
            lraw: ColMat::new(lraw, n, n),
            ddiag,
            dsub,
            perm,
            block2: block2.into_iter().map(|v| v != 0).collect(),
            herm,
            n,
            info,
            threads,
        })
    }
}

/// Symmetric or Hermitian `L D L^T` / `L D L^H` factorization.
pub struct LDLTFactor<'a, T: Scalar> {
    ws: &'a Workspace<T>,
    lraw: ColMat<T>,
    /// Diagonal of D.
    ddiag: Vec<T>,
    /// `dsub[k] = D(k+1, k)` for the first index `k` of each 2x2 block, zero
    /// elsewhere; `D(k, k+1)` is `dsub[k]` (conjugated when Hermitian).
    dsub: Vec<T>,
    perm: Vec<usize>,
    block2: Vec<bool>,
    herm: bool,
    n: usize,
    info: usize,
    threads: usize,
}

impl<'a, T: Scalar> LDLTFactor<'a, T> {
    pub fn success(&self) -> bool {
        self.info == 0
    }

    pub fn info(&self) -> usize {
        self.info
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.n, self.n)
    }

    pub fn l(&self) -> Matrix<T> {
        let mut out = Matrix::zeros(self.n, self.n);
        for i in 0..self.n {
            out.set(i, i, T::one());
            for j in 0..i {
                out.set(i, j, self.lraw.at(i, j));
            }
        }
        out
    }

    pub fn d(&self) -> Matrix<T> {
        let n = self.n;
        let mut out = Matrix::zeros(n, n);
        for k in 0..n {
            out.set(k, k, self.ddiag[k]);
        }
        let mut k = 0usize;
        while k + 1 < n {
            if self.block2[k] {
                let b = self.dsub[k];
                out.set(k + 1, k, b);
                out.set(k, k + 1, if self.herm { b.conj() } else { b });
                k += 2;
            } else {
                k += 1;
            }
        }
        out
    }

    pub fn p(&self) -> Vec<usize> {
        self.perm.clone()
    }

    pub fn block2(&self) -> Vec<bool> {
        self.block2.clone()
    }

    pub fn hermitian(&self) -> bool {
        self.herm
    }

    fn is_permuted(&self) -> bool {
        self.perm.iter().enumerate().any(|(i, &p)| i != p)
    }

    fn solve_d(&self, work: &mut Matrix<T>) -> Result<(), Error> {
        let zero = T::zero();
        let one = T::one();
        let n = self.n;
        let mut k = 0usize;
        while k < n {
            if self.block2[k] {
                let a = self.ddiag[k];
                let c = self.ddiag[k + 1];
                let b = self.dsub[k];
                if b == zero {
                    if a == zero || c == zero {
                        return Err(singular_error("LDLT.Solve", k + 1));
                    }
                    for j in 0..work.cols() {
                        work.set(k, j, work.at(k, j) / a);
                        work.set(k + 1, j, work.at(k + 1, j) / c);
                    }
                } else {
                    let bbar = if self.herm { b.conj() } else { b };
                    let pp = a / b;
                    let qq = c / bbar;
                    let den = pp * qq - one;
                    if den == zero {
                        return Err(singular_error("LDLT.Solve", k + 1));
                    }
                    let t = one / den;
                    for j in 0..work.cols() {
                        let y1 = work.at(k, j);
                        let y2 = work.at(k + 1, j);
                        work.set(k, j, t * (qq * (y1 / b) - y2 / b));
                        work.set(k + 1, j, t * (pp * (y2 / bbar) - y1 / bbar));
                    }
                }
                k += 2;
            } else {
                let d = self.ddiag[k];
                if d == zero {
                    return Err(singular_error("LDLT.Solve", k + 1));
                }
                for j in 0..work.cols() {
                    work.set(k, j, work.at(k, j) / d);
                }
                k += 1;
            }
        }
        Ok(())
    }

    fn solve_work(&self, work: Matrix<T>) -> Result<Matrix<T>, Error> {
        let n = self.n;
        let nrhs = work.cols();
        let permuted = self.is_permuted();
        let mut w = work;
        if permuted {
            let mut pw = Matrix::zeros(n, nrhs);
            for i in 0..n {
                for j in 0..nrhs {
                    pw.set(i, j, w.at(self.perm[i], j));
                }
            }
            w = pw;
        }
        let ldesc = self.lraw.as_view().matrix_desc();
        trsm_desc_matrix(
            self.ws,
            &ldesc,
            &mut w,
            T::one(),
            false,
            Op::N,
            true,
            self.threads,
        )?;
        self.solve_d(&mut w)?;
        let op = if self.herm { Op::C } else { Op::T };
        trsm_desc_matrix(
            self.ws,
            &ldesc,
            &mut w,
            T::one(),
            false,
            op,
            true,
            self.threads,
        )?;
        if permuted {
            let mut out = Matrix::zeros(n, nrhs);
            for i in 0..n {
                for j in 0..nrhs {
                    out.set(self.perm[i], j, w.at(i, j));
                }
            }
            Ok(out)
        } else {
            Ok(w)
        }
    }

    pub fn solve(&self, b: &Matrix<T>) -> Result<Matrix<T>, Error> {
        if b.rows() != self.n {
            return Err(dim_error(
                "LDLT.Solve",
                format!("right-hand side has {} rows, expected {}", b.rows(), self.n),
            ));
        }
        self.solve_work(b.clone())
    }

    pub fn solve_vec(&self, b: &[T]) -> Result<Vec<T>, Error> {
        if b.len() != self.n {
            return Err(dim_error(
                "LDLT.SolveVec",
                format!(
                    "right-hand side has length {}, expected {}",
                    b.len(),
                    self.n
                ),
            ));
        }
        let mut work = Matrix::zeros(self.n, 1);
        for i in 0..self.n {
            work.set(i, 0, b[i]);
        }
        let out = self.solve_work(work)?;
        Ok((0..self.n).map(|i| out.at(i, 0)).collect())
    }

    pub fn reconstruct(&self) -> Result<Matrix<T>, Error> {
        let l = self.l();
        let dm = self.d();
        let ld = self.ws.mul(l.as_view(), dm.as_view())?;
        let rhs = if self.herm {
            l.adjoint()
        } else {
            l.transpose()
        };
        let a = self.ws.mul(ld.as_view(), rhs.as_view())?;
        let mut out = Matrix::zeros(self.n, self.n);
        for i in 0..self.n {
            for j in 0..self.n {
                out.set(self.perm[i], self.perm[j], a.at(i, j));
            }
        }
        Ok(out)
    }

    pub fn det(&self) -> Result<T, Error> {
        let mut d = T::one();
        let mut k = 0usize;
        while k < self.n {
            if self.block2[k] {
                let a = self.ddiag[k];
                let c = self.ddiag[k + 1];
                let b1 = self.dsub[k];
                let b2 = if self.herm { b1.conj() } else { b1 };
                d = d * (a * c - b1 * b2);
                k += 2;
            } else {
                d = d * self.ddiag[k];
                k += 1;
            }
        }
        Ok(d)
    }
}

// ===========================================================================
// LU
// ===========================================================================

impl<T: Scalar> Workspace<T> {
    pub fn lu<A: AsMatrixRef<T>>(&self, a: A) -> Result<LUFactor<'_, T>, Error> {
        self.lu_with(a, LUOptions::default())
    }

    pub fn lu_with<A: AsMatrixRef<T>>(
        &self,
        a: A,
        opts: LUOptions,
    ) -> Result<LUFactor<'_, T>, Error> {
        let ad = a.matrix_desc();
        let (m, n) = (ad.rows, ad.cols);
        let k = m.min(n);
        let threads = thread_count(opts.threads);
        let mut raw = vec![T::zero(); m * n];
        let od = col_major_desc(&mut raw, m, n);
        let mut piv = vec![0usize; k];
        let mut info = 0usize;
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let status = unsafe {
            (self.api.lu_factor_0b)(
                self.ptr,
                &ad,
                &od,
                piv.as_mut_ptr(),
                b2i(!opts.no_check),
                threads,
                &mut info,
            )
        };
        drop(_g);
        check_status("LU", status, info)?;
        let p = {
            let mut p: Vec<usize> = (0..m).collect();
            for i in 0..k {
                let q = piv[i];
                if q >= m {
                    return Err(Error::new(
                        "LU",
                        Status::InvalidArgument,
                        format!("LU returned invalid pivot {q} at step {i}"),
                    ));
                }
                p.swap(i, q);
            }
            p
        };
        Ok(LUFactor {
            ws: self,
            data: ColMat::new(raw, m, n),
            piv,
            p,
            m,
            n,
            info,
            threads,
        })
    }
}

/// LU factorization with partial pivoting (`A[p, :] = L * U`).
pub struct LUFactor<'a, T: Scalar> {
    ws: &'a Workspace<T>,
    data: ColMat<T>,
    piv: Vec<usize>,
    p: Vec<usize>,
    m: usize,
    n: usize,
    info: usize,
    threads: usize,
}

impl<'a, T: Scalar> LUFactor<'a, T> {
    pub fn success(&self) -> bool {
        self.info == 0
    }

    pub fn info(&self) -> usize {
        self.info
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.m, self.n)
    }

    pub fn factors(&self) -> Matrix<T> {
        self.data.to_matrix()
    }

    pub fn p(&self) -> Vec<usize> {
        self.p.clone()
    }

    pub fn ipiv(&self) -> Vec<usize> {
        self.piv.clone()
    }

    pub fn l(&self) -> Matrix<T> {
        let k = self.m.min(self.n);
        let mut out = Matrix::zeros(self.m, k);
        for i in 0..self.m {
            for j in 0..k {
                if i == j {
                    out.set(i, j, T::one());
                } else if i > j {
                    out.set(i, j, self.data.at(i, j));
                }
            }
        }
        out
    }

    pub fn u(&self) -> Matrix<T> {
        let k = self.m.min(self.n);
        let mut out = Matrix::zeros(k, self.n);
        for i in 0..k {
            for j in i..self.n {
                out.set(i, j, self.data.at(i, j));
            }
        }
        out
    }

    fn solve_work(&self, work: &mut Matrix<T>) -> Result<(), Error> {
        if self.m != self.n {
            return Err(dim_error(
                "LU.Solve",
                format!(
                    "LU solve requires a square factor, got {}x{}",
                    self.m, self.n
                ),
            ));
        }
        for i in 0..self.n {
            let q = self.piv[i];
            if q != i {
                for j in 0..work.cols() {
                    let a = work.at(i, j);
                    work.set(i, j, work.at(q, j));
                    work.set(q, j, a);
                }
            }
        }
        let ad = self.data.as_view().matrix_desc();
        trsm_desc_matrix(
            self.ws,
            &ad,
            work,
            T::one(),
            false,
            Op::N,
            true,
            self.threads,
        )?;
        trsm_desc_matrix(
            self.ws,
            &ad,
            work,
            T::one(),
            true,
            Op::N,
            false,
            self.threads,
        )
    }

    pub fn solve(&self, b: &Matrix<T>) -> Result<Matrix<T>, Error> {
        if self.m != self.n {
            return Err(dim_error(
                "LU.Solve",
                format!(
                    "LU solve requires a square factor, got {}x{}",
                    self.m, self.n
                ),
            ));
        }
        if b.rows() != self.n {
            return Err(dim_error(
                "LU.Solve",
                format!("right-hand side has {} rows, expected {}", b.rows(), self.n),
            ));
        }
        let mut work = b.clone();
        self.solve_work(&mut work)?;
        Ok(work)
    }

    pub fn solve_vec(&self, b: &[T]) -> Result<Vec<T>, Error> {
        if self.m != self.n {
            return Err(dim_error(
                "LU.SolveVec",
                format!(
                    "LU solve requires a square factor, got {}x{}",
                    self.m, self.n
                ),
            ));
        }
        if b.len() != self.n {
            return Err(dim_error(
                "LU.SolveVec",
                format!(
                    "right-hand side has length {}, expected {}",
                    b.len(),
                    self.n
                ),
            ));
        }
        let mut work = Matrix::zeros(self.n, 1);
        for i in 0..self.n {
            work.set(i, 0, b[i]);
        }
        self.solve_work(&mut work)?;
        Ok((0..self.n).map(|i| work.at(i, 0)).collect())
    }

    pub fn reconstruct(&self) -> Result<Matrix<T>, Error> {
        let lu = self.ws.mul(self.l().as_view(), self.u().as_view())?;
        let mut out = Matrix::zeros(self.m, self.n);
        for i in 0..self.m {
            for j in 0..self.n {
                out.set(self.p[i], j, lu.at(i, j));
            }
        }
        Ok(out)
    }

    pub fn det(&self) -> Result<T, Error> {
        if self.m != self.n {
            return Err(dim_error(
                "LU.Det",
                format!(
                    "LU determinant requires a square factor, got {}x{}",
                    self.m, self.n
                ),
            ));
        }
        let mut d = T::one();
        for i in 0..self.n {
            d = d * self.data.at(i, i);
        }
        let mut parity = 0usize;
        for i in 0..self.p.len() {
            for j in (i + 1)..self.p.len() {
                if self.p[i] > self.p[j] {
                    parity ^= 1;
                }
            }
        }
        if parity != 0 {
            d = -d;
        }
        Ok(d)
    }
}

// ===========================================================================
// QR
// ===========================================================================

impl<T: Scalar> Workspace<T> {
    pub fn qr<A: AsMatrixRef<T>>(&self, a: A) -> Result<QRFactor<'_, T>, Error> {
        self.qr_with(a, QROptions::default())
    }

    pub fn qr_with<A: AsMatrixRef<T>>(
        &self,
        a: A,
        opts: QROptions,
    ) -> Result<QRFactor<'_, T>, Error> {
        let ad = a.matrix_desc();
        let (m, n) = (ad.rows, ad.cols);
        let k = m.min(n);
        let threads = thread_count(opts.threads);
        let mut raw = vec![T::zero(); m * n];
        let od = col_major_desc(&mut raw, m, n);
        let mut tau = vec![T::zero(); k];
        let mut piv = vec![0usize; n];
        let mut info = 0usize;
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let status = unsafe {
            (self.api.qr_factor_0b)(
                self.ptr,
                &ad,
                &od,
                tau.as_mut_ptr(),
                piv.as_mut_ptr(),
                b2i(opts.pivot),
                threads,
                &mut info,
            )
        };
        drop(_g);
        check_status("QR", status, info)?;
        Ok(QRFactor {
            ws: self,
            data: ColMat::new(raw, m, n),
            tau,
            piv,
            m,
            n,
            pivoted: opts.pivot,
            info,
            threads,
        })
    }
}

/// Householder QR factorization (`A[:, p] = Q * R`).
pub struct QRFactor<'a, T: Scalar> {
    ws: &'a Workspace<T>,
    data: ColMat<T>,
    tau: Vec<T>,
    piv: Vec<usize>,
    m: usize,
    n: usize,
    pivoted: bool,
    info: usize,
    threads: usize,
}

fn apply_qr_reflector<T: Scalar>(y: &mut Matrix<T>, idx: usize, data: &ColMat<T>, tau: &[T]) {
    let t = tau[idx];
    if t == T::zero() {
        return;
    }
    let m = y.rows();
    if idx >= m {
        return;
    }
    let nr = m - idx;
    let mut v = vec![T::zero(); nr];
    v[0] = T::one();
    for i in 1..nr {
        v[i] = data.at(idx + i, idx);
    }
    let ncols = y.cols();
    let mut w = vec![T::zero(); ncols];
    for j in 0..ncols {
        let mut sum = T::zero();
        for i in 0..nr {
            sum = sum + v[i].conj() * y.at(idx + i, j);
        }
        w[j] = t * sum;
    }
    for i in 0..nr {
        for j in 0..ncols {
            y.set(idx + i, j, y.at(idx + i, j) - v[i] * w[j]);
        }
    }
}

impl<'a, T: Scalar> QRFactor<'a, T> {
    pub fn success(&self) -> bool {
        self.info == 0
    }

    pub fn info(&self) -> usize {
        self.info
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.m, self.n)
    }

    pub fn factors(&self) -> Matrix<T> {
        self.data.to_matrix()
    }

    pub fn tau(&self) -> Vec<T> {
        self.tau.clone()
    }

    pub fn p(&self) -> Vec<usize> {
        self.piv.clone()
    }

    pub fn pivoted(&self) -> bool {
        self.pivoted
    }

    pub fn r(&self) -> Matrix<T> {
        let k = self.m.min(self.n);
        let mut out = Matrix::zeros(k, self.n);
        for i in 0..k {
            for j in i..self.n {
                out.set(i, j, self.data.at(i, j));
            }
        }
        out
    }

    fn q_cols(&self, cols: usize) -> Matrix<T> {
        let mut q = Matrix::zeros(self.m, cols);
        for i in 0..cols.min(self.m) {
            q.set(i, i, T::one());
        }
        let k = self.m.min(self.n);
        for idx in (0..k).rev() {
            apply_qr_reflector(&mut q, idx, &self.data, &self.tau);
        }
        q
    }

    pub fn q(&self) -> Matrix<T> {
        let k = self.m.min(self.n);
        self.q_cols(k)
    }

    pub fn q_full(&self) -> Matrix<T> {
        self.q_cols(self.m)
    }

    fn solve_work(&self, work: &mut Matrix<T>) -> Result<Matrix<T>, Error> {
        if self.m < self.n {
            return Err(dim_error(
                "QR.Solve",
                format!("QR solve requires rows >= cols, got {}x{}", self.m, self.n),
            ));
        }
        let k = self.n;
        for idx in 0..k {
            apply_qr_reflector(work, idx, &self.data, &self.tau);
        }
        let mut top = Matrix::zeros(self.n, work.cols());
        for i in 0..self.n {
            for j in 0..work.cols() {
                top.set(i, j, work.at(i, j));
            }
        }
        let rdesc = self.data.block(self.n, self.n).matrix_desc();
        trsm_desc_matrix(
            self.ws,
            &rdesc,
            &mut top,
            T::one(),
            true,
            Op::N,
            false,
            self.threads,
        )?;
        if self.pivoted {
            let mut tmp = Matrix::zeros(self.n, work.cols());
            for i in 0..self.n {
                let p = self.piv[i];
                if p >= self.n {
                    return Err(Error::new(
                        "QR.Solve",
                        Status::InvalidArgument,
                        format!("invalid permutation entry {p}"),
                    ));
                }
                for j in 0..work.cols() {
                    tmp.set(p, j, top.at(i, j));
                }
            }
            top = tmp;
        }
        Ok(top)
    }

    pub fn solve(&self, b: &Matrix<T>) -> Result<Matrix<T>, Error> {
        if self.m < self.n {
            return Err(dim_error(
                "QR.Solve",
                format!("QR solve requires rows >= cols, got {}x{}", self.m, self.n),
            ));
        }
        if b.rows() != self.m {
            return Err(dim_error(
                "QR.Solve",
                format!("right-hand side has {} rows, expected {}", b.rows(), self.m),
            ));
        }
        let mut work = b.clone();
        self.solve_work(&mut work)
    }

    pub fn solve_vec(&self, b: &[T]) -> Result<Vec<T>, Error> {
        if self.m < self.n {
            return Err(dim_error(
                "QR.SolveVec",
                format!("QR solve requires rows >= cols, got {}x{}", self.m, self.n),
            ));
        }
        if b.len() != self.m {
            return Err(dim_error(
                "QR.SolveVec",
                format!(
                    "right-hand side has length {}, expected {}",
                    b.len(),
                    self.m
                ),
            ));
        }
        let mut work = Matrix::zeros(self.m, 1);
        for i in 0..self.m {
            work.set(i, 0, b[i]);
        }
        let out = self.solve_work(&mut work)?;
        Ok((0..self.n).map(|i| out.at(i, 0)).collect())
    }

    pub fn reconstruct(&self) -> Result<Matrix<T>, Error> {
        let k = self.m.min(self.n);
        let q = self.q_cols(k);
        let r = self.r();
        let a = self.ws.mul(q.as_view(), r.as_view())?;
        if !self.pivoted {
            return Ok(a);
        }
        let mut out = Matrix::zeros(self.m, self.n);
        for i in 0..self.m {
            for j in 0..self.n {
                let p = self.piv[j];
                if p >= self.n {
                    return Err(Error::new(
                        "QR.Reconstruct",
                        Status::InvalidArgument,
                        format!("invalid permutation entry {p}"),
                    ));
                }
                out.set(i, p, a.at(i, j));
            }
        }
        Ok(out)
    }

    pub fn det(&self) -> Result<T, Error> {
        if self.m != self.n {
            return Err(dim_error(
                "QR.Det",
                format!(
                    "QR determinant requires a square factor, got {}x{}",
                    self.m, self.n
                ),
            ));
        }
        let mut d = T::one();
        let mut neg = false;
        for i in 0..self.n {
            d = d * self.data.at(i, i);
            if self.tau[i] != T::zero() {
                neg = !neg;
            }
        }
        if self.pivoted {
            let mut parity = 0usize;
            for i in 0..self.piv.len() {
                for j in (i + 1)..self.piv.len() {
                    if self.piv[i] > self.piv[j] {
                        parity ^= 1;
                    }
                }
            }
            if parity != 0 {
                neg = !neg;
            }
        }
        if neg {
            d = -d;
        }
        Ok(d)
    }
}

// ===========================================================================
// LQ
// ===========================================================================

impl<T: Scalar> Workspace<T> {
    pub fn lq<A: AsMatrixRef<T>>(&self, a: A) -> Result<LQFactor<'_, T>, Error> {
        self.lq_with(a, LQOptions::default())
    }

    pub fn lq_with<A: AsMatrixRef<T>>(
        &self,
        a: A,
        opts: LQOptions,
    ) -> Result<LQFactor<'_, T>, Error> {
        let ad = a.matrix_desc();
        let mut at = Matrix::zeros(ad.cols, ad.rows);
        if ad.rows > 0 && ad.cols > 0 && ad.data.is_null() {
            return Err(Error::new(
                "LQ",
                Status::InvalidArgument,
                "null matrix data pointer",
            ));
        }
        for i in 0..ad.rows {
            for j in 0..ad.cols {
                at.set(j, i, desc_at::<T>(&ad, i, j).conj());
            }
        }
        let qr = self.qr_with(
            at.as_view(),
            QROptions {
                pivot: false,
                threads: opts.threads,
            },
        )?;
        let info = qr.info;
        let threads = qr.threads;
        Ok(LQFactor {
            ws: self,
            m: ad.rows,
            n: ad.cols,
            qr,
            info,
            threads,
        })
    }
}

/// LQ factorization `A = L * Q`, computed from the QR factorization of `A^H`.
pub struct LQFactor<'a, T: Scalar> {
    ws: &'a Workspace<T>,
    m: usize,
    n: usize,
    qr: QRFactor<'a, T>,
    info: usize,
    threads: usize,
}

impl<'a, T: Scalar> LQFactor<'a, T> {
    pub fn success(&self) -> bool {
        self.info == 0
    }

    pub fn info(&self) -> usize {
        self.info
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.m, self.n)
    }

    pub fn factors(&self) -> Matrix<T> {
        self.qr.factors()
    }

    pub fn qr(&self) -> &QRFactor<'a, T> {
        &self.qr
    }

    pub fn l(&self) -> Matrix<T> {
        let k = self.m.min(self.n);
        let r = self.qr.r();
        let mut out = Matrix::zeros(self.m, k);
        for i in 0..self.m {
            for j in 0..k {
                if i >= j {
                    out.set(i, j, r.at(j, i).conj());
                }
            }
        }
        out
    }

    pub fn q(&self) -> Matrix<T> {
        let k = self.m.min(self.n);
        let qt = self.qr.q_full();
        let mut out = Matrix::zeros(k, self.n);
        for i in 0..k {
            for j in 0..self.n {
                out.set(i, j, qt.at(j, i).conj());
            }
        }
        out
    }

    fn solve_impl(&self, b: &Matrix<T>) -> Result<Matrix<T>, Error> {
        if self.m > self.n {
            return Err(dim_error(
                "LQ.Solve",
                format!("LQ solve requires rows <= cols, got {}x{}", self.m, self.n),
            ));
        }
        let k = self.m;
        let nrhs = b.cols();
        let mut work = Matrix::zeros(self.n, nrhs);
        for i in 0..self.m {
            for j in 0..nrhs {
                work.set(i, j, b.at(i, j));
            }
        }
        let rmat = self.qr.r();
        let mut lmat = Matrix::zeros(k, k);
        for i in 0..k {
            for j in 0..=i {
                lmat.set(i, j, rmat.at(j, i).conj());
            }
        }
        let ldesc = lmat.as_view().matrix_desc();
        let mut top = Matrix::zeros(k, nrhs);
        for i in 0..k {
            for j in 0..nrhs {
                top.set(i, j, work.at(i, j));
            }
        }
        trsm_desc_matrix(
            self.ws,
            &ldesc,
            &mut top,
            T::one(),
            false,
            Op::N,
            false,
            self.threads,
        )?;
        for i in 0..k {
            for j in 0..nrhs {
                work.set(i, j, top.at(i, j));
            }
        }
        for idx in (0..k).rev() {
            apply_qr_reflector(&mut work, idx, &self.qr.data, &self.qr.tau);
        }
        Ok(work)
    }

    pub fn solve(&self, b: &Matrix<T>) -> Result<Matrix<T>, Error> {
        if self.m > self.n {
            return Err(dim_error(
                "LQ.Solve",
                format!("LQ solve requires rows <= cols, got {}x{}", self.m, self.n),
            ));
        }
        if b.rows() != self.m {
            return Err(dim_error(
                "LQ.Solve",
                format!("right-hand side has {} rows, expected {}", b.rows(), self.m),
            ));
        }
        self.solve_impl(b)
    }

    pub fn solve_vec(&self, b: &[T]) -> Result<Vec<T>, Error> {
        if self.m > self.n {
            return Err(dim_error(
                "LQ.SolveVec",
                format!("LQ solve requires rows <= cols, got {}x{}", self.m, self.n),
            ));
        }
        if b.len() != self.m {
            return Err(dim_error(
                "LQ.SolveVec",
                format!(
                    "right-hand side has length {}, expected {}",
                    b.len(),
                    self.m
                ),
            ));
        }
        let mut bm = Matrix::zeros(self.m, 1);
        for i in 0..self.m {
            bm.set(i, 0, b[i]);
        }
        let out = self.solve_impl(&bm)?;
        Ok((0..self.n).map(|i| out.at(i, 0)).collect())
    }

    pub fn reconstruct(&self) -> Result<Matrix<T>, Error> {
        self.ws.mul(self.l().as_view(), self.q().as_view())
    }

    pub fn det(&self) -> Result<T, Error> {
        if self.m != self.n {
            return Err(dim_error(
                "LQ.Det",
                format!(
                    "LQ determinant requires a square factor, got {}x{}",
                    self.m, self.n
                ),
            ));
        }
        let l = self.l();
        let mut d = T::one();
        let mut neg = false;
        for i in 0..self.n {
            d = d * l.at(i, i);
            if self.qr.tau[i] != T::zero() {
                neg = !neg;
            }
        }
        if neg {
            d = -d;
        }
        Ok(d)
    }
}

// ===========================================================================
// Eigen / SVD
// ===========================================================================

fn scale_real<T: Scalar>(x: T, r: T::Real) -> T {
    x * T::from_f64(r.to_f64())
}

impl<T: Scalar> Workspace<T> {
    fn eigen_sym_impl(
        &self,
        ad: &sys::jabr_matrix,
        opts: EigenOptions,
        vectors: bool,
    ) -> Result<(Vec<T::Real>, Option<Matrix<T>>, usize, usize), Error> {
        let n = ad.rows;
        if ad.cols != n {
            return Err(Error::new(
                "Eigen",
                Status::DimensionMismatch,
                format!(
                    "eigen requires a square matrix, got {}x{}",
                    ad.rows, ad.cols
                ),
            ));
        }
        let threads = thread_count(opts.threads);
        let mut values = vec![<T::Real as RealScalar>::zero(); n];
        let mut raw = vec![T::zero(); if vectors { n * n } else { 0 }];
        let vd = col_major_desc(&mut raw, n, n);
        let mut info = 0usize;
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let status = unsafe {
            (self.api.eigen_sym)(
                self.ptr,
                ad,
                values.as_mut_ptr(),
                if vectors { &vd } else { std::ptr::null() },
                b2i(!opts.lower),
                1,
                threads,
                &mut info,
            )
        };
        drop(_g);
        check_status("Eigen", status, info)?;
        let v = if vectors {
            Some(from_col_major_buf(&raw, n, n))
        } else {
            None
        };
        Ok((values, v, info, threads))
    }

    fn eigen_general_impl(
        &self,
        ad: &sys::jabr_matrix,
        opts: EigenOptions,
        vectors: bool,
    ) -> Result<(Vec<T::Complex>, Option<Matrix<T::Complex>>, usize), Error> {
        let n = ad.rows;
        if ad.cols != n {
            return Err(Error::new(
                "Eigen",
                Status::DimensionMismatch,
                format!(
                    "eigen requires a square matrix, got {}x{}",
                    ad.rows, ad.cols
                ),
            ));
        }
        let threads = thread_count(opts.threads);
        let mut values = vec![<T::Complex as Scalar>::zero(); n];
        let mut raw = vec![<T::Complex as Scalar>::zero(); if vectors { n * n } else { 0 }];
        let vd = col_major_desc(&mut raw, n, n);
        let mut info = 0usize;
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let status = unsafe {
            (self.api.eigen_general)(
                self.ptr,
                ad,
                values.as_mut_ptr() as *mut c_void,
                if vectors { &vd } else { std::ptr::null() },
                threads,
                &mut info,
            )
        };
        drop(_g);
        check_status("Eigen", status, info)?;
        let v = if vectors {
            Some(from_col_major_buf(&raw, n, n))
        } else {
            None
        };
        Ok((values, v, info))
    }

    /// Symmetric/Hermitian eigendecomposition of the upper triangle: real
    /// ascending eigenvalues and orthonormal eigenvectors.
    pub fn eigen_sym<A: AsMatrixRef<T>>(&self, a: A) -> Result<SymEigenFactor<'_, T>, Error> {
        self.eigen_sym_with(a, EigenOptions::default())
    }

    pub fn eigen_sym_with<A: AsMatrixRef<T>>(
        &self,
        a: A,
        opts: EigenOptions,
    ) -> Result<SymEigenFactor<'_, T>, Error> {
        let ad = a.matrix_desc();
        let (values, vectors, info, _) = self.eigen_sym_impl(&ad, opts, true)?;
        Ok(SymEigenFactor {
            ws: self,
            values,
            vectors: vectors.unwrap_or_else(|| Matrix::zeros(0, 0)),
            info,
        })
    }

    /// Real ascending eigenvalues of a symmetric/Hermitian matrix.
    pub fn eigvals_sym<A: AsMatrixRef<T>>(&self, a: A) -> Result<Vec<T::Real>, Error> {
        self.eigvals_sym_with(a, EigenOptions::default())
    }

    pub fn eigvals_sym_with<A: AsMatrixRef<T>>(
        &self,
        a: A,
        opts: EigenOptions,
    ) -> Result<Vec<T::Real>, Error> {
        let ad = a.matrix_desc();
        Ok(self.eigen_sym_impl(&ad, opts, false)?.0)
    }

    /// General eigendecomposition: complex eigenvalues and eigenvectors
    /// (`T::Complex`, also for real `T`).
    pub fn eigen<A: AsMatrixRef<T>>(&self, a: A) -> Result<EigenFactor<T>, Error> {
        self.eigen_with(a, EigenOptions::default())
    }

    pub fn eigen_with<A: AsMatrixRef<T>>(
        &self,
        a: A,
        opts: EigenOptions,
    ) -> Result<EigenFactor<T>, Error> {
        let ad = a.matrix_desc();
        let (values, vectors, info) = self.eigen_general_impl(&ad, opts, true)?;
        Ok(EigenFactor {
            values,
            vectors: vectors.unwrap_or_else(|| Matrix::zeros(0, 0)),
            info,
        })
    }

    /// Complex eigenvalues of a general matrix.
    pub fn eigvals<A: AsMatrixRef<T>>(&self, a: A) -> Result<Vec<T::Complex>, Error> {
        self.eigvals_with(a, EigenOptions::default())
    }

    pub fn eigvals_with<A: AsMatrixRef<T>>(
        &self,
        a: A,
        opts: EigenOptions,
    ) -> Result<Vec<T::Complex>, Error> {
        let ad = a.matrix_desc();
        Ok(self.eigen_general_impl(&ad, opts, false)?.0)
    }

    fn svd_impl(
        &self,
        ad: &sys::jabr_matrix,
        opts: SVDOptions,
        vectors: bool,
    ) -> Result<(Option<Matrix<T>>, Vec<T::Real>, Option<Matrix<T>>, usize), Error> {
        let (m, n) = (ad.rows, ad.cols);
        let k = m.min(n);
        let threads = thread_count(opts.threads);
        let ucols = if opts.full { m } else { k };
        let vrows = if opts.full { n } else { k };
        let mut s = vec![<T::Real as RealScalar>::zero(); k];
        let mut uraw = vec![T::zero(); if vectors { m * ucols } else { 0 }];
        let mut vraw = vec![T::zero(); if vectors { vrows * n } else { 0 }];
        let ud = col_major_desc(&mut uraw, m, ucols);
        let vd = col_major_desc(&mut vraw, vrows, n);
        let mut info = 0usize;
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let status = unsafe {
            (self.api.svd_factor)(
                self.ptr,
                ad,
                if vectors { &ud } else { std::ptr::null() },
                s.as_mut_ptr(),
                if vectors { &vd } else { std::ptr::null() },
                b2i(opts.full),
                threads,
                &mut info,
            )
        };
        drop(_g);
        check_status("SVD", status, info)?;
        if !vectors {
            return Ok((None, s, None, info));
        }
        Ok((
            Some(from_col_major_buf(&uraw, m, ucols)),
            s,
            Some(from_col_major_buf(&vraw, vrows, n)),
            info,
        ))
    }

    /// Thin singular value decomposition `A = U * diag(S) * Vt`.
    pub fn svd<A: AsMatrixRef<T>>(&self, a: A) -> Result<SVDFactor<'_, T>, Error> {
        self.svd_with(a, SVDOptions::default())
    }

    pub fn svd_with<A: AsMatrixRef<T>>(
        &self,
        a: A,
        opts: SVDOptions,
    ) -> Result<SVDFactor<'_, T>, Error> {
        let ad = a.matrix_desc();
        let (u, s, vt, info) = self.svd_impl(&ad, opts, true)?;
        Ok(SVDFactor {
            ws: self,
            u: u.unwrap_or_else(|| Matrix::zeros(0, 0)),
            s,
            vt: vt.unwrap_or_else(|| Matrix::zeros(0, 0)),
            m: ad.rows,
            n: ad.cols,
            full: opts.full,
            info,
        })
    }

    /// Singular values, descending.
    pub fn svdvals<A: AsMatrixRef<T>>(&self, a: A) -> Result<Vec<T::Real>, Error> {
        self.svdvals_with(a, SVDOptions::default())
    }

    pub fn svdvals_with<A: AsMatrixRef<T>>(
        &self,
        a: A,
        opts: SVDOptions,
    ) -> Result<Vec<T::Real>, Error> {
        let ad = a.matrix_desc();
        Ok(self.svd_impl(&ad, opts, false)?.1)
    }
}

/// Symmetric/Hermitian eigendecomposition `A * V = V * diag(values)` with real
/// ascending `values` and orthonormal eigenvector columns `V`.
pub struct SymEigenFactor<'a, T: Scalar> {
    ws: &'a Workspace<T>,
    values: Vec<T::Real>,
    vectors: Matrix<T>,
    info: usize,
}

impl<T: Scalar> SymEigenFactor<'_, T> {
    pub fn success(&self) -> bool {
        self.info == 0
    }

    pub fn info(&self) -> usize {
        self.info
    }

    /// Real eigenvalues, ascending.
    pub fn values(&self) -> Vec<T::Real> {
        self.values.clone()
    }

    /// Orthonormal eigenvectors as columns.
    pub fn vectors(&self) -> Matrix<T> {
        self.vectors.clone()
    }

    /// `V * diag(values) * V^H`.
    pub fn reconstruct(&self) -> Result<Matrix<T>, Error> {
        let n = self.values.len();
        let mut vd = self.vectors.clone();
        for j in 0..n {
            for i in 0..n {
                vd.set(i, j, scale_real(self.vectors.at(i, j), self.values[j]));
            }
        }
        let vh = self.vectors.adjoint();
        self.ws.mul(vd.as_view(), vh.as_view())
    }
}

/// General eigendecomposition `A * V = V * diag(values)` with complex
/// eigenvalues and eigenvectors (`T::Complex`, also for real `T`).
pub struct EigenFactor<T: Scalar> {
    values: Vec<T::Complex>,
    vectors: Matrix<T::Complex>,
    info: usize,
}

impl<T: Scalar> EigenFactor<T> {
    pub fn success(&self) -> bool {
        self.info == 0
    }

    pub fn info(&self) -> usize {
        self.info
    }

    /// Complex eigenvalues.
    pub fn values(&self) -> Vec<T::Complex> {
        self.values.clone()
    }

    /// Complex eigenvectors as columns.
    pub fn vectors(&self) -> Matrix<T::Complex> {
        self.vectors.clone()
    }

    /// `V * diag(values) * V^-1` (complex).
    pub fn reconstruct(&self) -> Result<Matrix<T::Complex>, Error> {
        let n = self.values.len();
        let v = &self.vectors;
        let mut vd = v.clone();
        for j in 0..n {
            for i in 0..n {
                vd.set(i, j, v.at(i, j) * self.values[j]);
            }
        }
        // A = V D V^-1, so A^T solves V^T X = (V D)^T.
        let w = Workspace::<T::Complex>::new(1)?;
        let f = w.lu(v.transpose().as_view())?;
        Ok(f.solve(&vd.transpose())?.transpose())
    }
}

/// Singular value decomposition `A = U * diag(S) * Vt` with `S` descending;
/// thin (`U` m x k, `Vt` k x n) unless created with `full`.
pub struct SVDFactor<'a, T: Scalar> {
    ws: &'a Workspace<T>,
    u: Matrix<T>,
    s: Vec<T::Real>,
    vt: Matrix<T>,
    m: usize,
    n: usize,
    full: bool,
    info: usize,
}

impl<T: Scalar> SVDFactor<'_, T> {
    pub fn success(&self) -> bool {
        self.info == 0
    }

    pub fn info(&self) -> usize {
        self.info
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.m, self.n)
    }

    pub fn full(&self) -> bool {
        self.full
    }

    /// Left singular vectors.
    pub fn u(&self) -> Matrix<T> {
        self.u.clone()
    }

    /// Singular values, descending.
    pub fn s(&self) -> Vec<T::Real> {
        self.s.clone()
    }

    /// Adjoint of the right singular vectors.
    pub fn vt(&self) -> Matrix<T> {
        self.vt.clone()
    }

    /// Right singular vectors (`vt` adjoint).
    pub fn v(&self) -> Matrix<T> {
        self.vt.adjoint()
    }

    /// `U[:, :k] * diag(S) * Vt[:k, :]`.
    pub fn reconstruct(&self) -> Result<Matrix<T>, Error> {
        let k = self.s.len();
        let mut us = Matrix::zeros(self.m, k);
        let mut vk = Matrix::zeros(k, self.n);
        for j in 0..k {
            for i in 0..self.m {
                us.set(i, j, scale_real(self.u.at(i, j), self.s[j]));
            }
            for c in 0..self.n {
                vk.set(j, c, self.vt.at(j, c));
            }
        }
        self.ws.mul(us.as_view(), vk.as_view())
    }
}
