use crate::error::{check_status, Error, Status};
use crate::matrix::{AsMatrixMut, AsMatrixRef, Layout, Matrix, MatrixView, Op};
use crate::scalar::Scalar;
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

fn from_col_major_buf<T: Scalar>(buf: &[T], rows: usize, cols: usize) -> Matrix<T> {
    let ld = rows.max(1);
    let mut out = Matrix::zeros(rows, cols);
    for j in 0..cols {
        for i in 0..rows {
            out.set(i, j, buf[j * ld + i]);
        }
    }
    out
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
            data: from_col_major_buf(&raw, n, n),
            n,
            info,
            threads,
        })
    }
}

/// Cholesky factorization `A = L * L^H`.
pub struct CholeskyFactor<'a, T: Scalar> {
    ws: &'a Workspace<T>,
    data: Matrix<T>,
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
        self.data.clone()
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
        let mut draw = vec![T::zero(); n * n];
        let ldesc = col_major_desc(&mut lraw, n, n);
        let ddesc = col_major_desc(&mut draw, n, n);
        let mut perm = vec![0usize; n];
        let mut block2 = vec![0u8; n];
        let mut info = 0usize;
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let status = unsafe {
            if opts.unpivoted {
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
            } else {
                (self.api.ldlt_factor_0b)(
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
            }
        };
        drop(_g);
        check_status("LDLT", status, info)?;
        Ok(LDLTFactor {
            ws: self,
            lraw: from_col_major_buf(&lraw, n, n),
            d: from_col_major_buf(&draw, n, n),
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
    lraw: Matrix<T>,
    d: Matrix<T>,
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
        self.d.clone()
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
                let a = self.d.at(k, k);
                let c = self.d.at(k + 1, k + 1);
                let b = self.d.at(k + 1, k);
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
                let d = self.d.at(k, k);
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
        let ld = self.ws.mul(l.as_view(), self.d.as_view())?;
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
                let a = self.d.at(k, k);
                let c = self.d.at(k + 1, k + 1);
                let b1 = self.d.at(k + 1, k);
                let b2 = self.d.at(k, k + 1);
                d = d * (a * c - b1 * b2);
                k += 2;
            } else {
                d = d * self.d.at(k, k);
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
            data: from_col_major_buf(&raw, m, n),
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
    data: Matrix<T>,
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
        self.data.clone()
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
            data: from_col_major_buf(&raw, m, n),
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
    data: Matrix<T>,
    tau: Vec<T>,
    piv: Vec<usize>,
    m: usize,
    n: usize,
    pivoted: bool,
    info: usize,
    threads: usize,
}

fn apply_qr_reflector<T: Scalar>(y: &mut Matrix<T>, idx: usize, data: &Matrix<T>, tau: &[T]) {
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
        self.data.clone()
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
        let rv = MatrixView::new(
            self.data.as_slice(),
            self.n,
            self.n,
            self.n.max(1),
            Layout::RowMajor,
        )?;
        let rdesc = rv.matrix_desc();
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
