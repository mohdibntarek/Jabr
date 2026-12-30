use crate::error::{check_status, Error, Status};
use crate::matrix::{
    check_packed, read_vec, slice_ptr, slice_ptr_const, write_vec, AsMatrixMut, AsMatrixRef, Matrix, Op,
};
use crate::scalar::{Api, RealScalar, Scalar};
use crate::sys;
use std::ffi::{c_int, c_void};
use std::marker::PhantomData;
use std::ptr;
use std::sync::Mutex;

pub(crate) fn b2i(b: bool) -> c_int {
    if b {
        1
    } else {
        0
    }
}

pub(crate) fn thread_count(threads: usize) -> usize {
    if threads == 0 {
        1
    } else {
        threads
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GemmOptions {
    pub op_a: Op,
    pub op_b: Op,
    pub threads: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GemmtOptions {
    pub lower: bool,
    pub op_a: Op,
    pub op_b: Op,
    pub threads: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RankKOptions {
    pub lower: bool,
    pub hermitian: bool,
    pub op_a: Op,
    pub op_b: Op,
    pub threads: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SymmOptions {
    pub lower: bool,
    pub hermitian: bool,
    pub conj_a: bool,
    pub op_b: Op,
    pub side_right: bool,
    pub threads: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TriMatrixOptions {
    pub lower: bool,
    pub op: Op,
    pub unit: bool,
    pub side_right: bool,
    pub threads: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GemvOptions {
    pub op: Op,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SymvOptions {
    pub lower: bool,
    pub hermitian: bool,
    pub conj_a: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TriVecOptions {
    pub lower: bool,
    pub op: Op,
    pub unit: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SymOptions {
    pub lower: bool,
    pub hermitian: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SpmmOptions {
    pub lower: bool,
    pub hermitian: bool,
    pub conj_a: bool,
    pub side_right: bool,
}

/// A libjabr workspace for one scalar type. It owns packing buffers and the
/// worker pool. Calls are serialized by an internal mutex, so it is safe to
/// share between threads (although a single workspace cannot run two kernels
/// concurrently).
pub struct Workspace<T: Scalar> {
    pub(crate) ptr: *mut c_void,
    pub(crate) api: &'static Api<T>,
    pub(crate) lock: Mutex<()>,
    marker: PhantomData<T>,
}

unsafe impl<T: Scalar> Send for Workspace<T> {}
unsafe impl<T: Scalar> Sync for Workspace<T> {}

impl<T: Scalar> Drop for Workspace<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.api.workspace_destroy)(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

impl<T: Scalar> Workspace<T> {
    /// Creates a workspace with at most `max_threads` workers (0 is clamped to 1).
    pub fn new(max_threads: usize) -> Result<Self, Error> {
        let api = T::api()?;
        let mut out: *mut c_void = ptr::null_mut();
        let status = unsafe { (api.workspace_create)(max_threads, &mut out) };
        check_status("NewWorkspace", status, 0)?;
        if out.is_null() {
            return Err(Error::new(
                "NewWorkspace",
                Status::OutOfMemory,
                "libjabr returned a null workspace",
            ));
        }
        Ok(Self {
            ptr: out,
            api,
            lock: Mutex::new(()),
            marker: PhantomData,
        })
    }

    /// Creates a workspace sized from the number of available CPUs.
    pub fn new_default() -> Result<Self, Error> {
        let n = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Self::new(n.max(1))
    }

    pub fn max_threads(&self) -> usize {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { (self.api.workspace_max_threads)(self.ptr) }
    }

    fn guard(&self) -> std::sync::MutexGuard<'_, ()> {
        self.lock.lock().unwrap_or_else(|e| e.into_inner())
    }

    // ------------------------------------------------------------------
    // BLAS level 3
    // ------------------------------------------------------------------

    pub fn gemm<C, A, B>(
        &self,
        mut c: C,
        a: A,
        b: B,
        alpha: T,
        beta: T,
        opts: GemmOptions,
    ) -> Result<(), Error>
    where
        C: AsMatrixMut<T>,
        A: AsMatrixRef<T>,
        B: AsMatrixRef<T>,
    {
        let cd = c.matrix_desc_mut();
        let ad = a.matrix_desc();
        let bd = b.matrix_desc();
        let _g = self.guard();
        let status = unsafe {
            (self.api.gemm)(
                self.ptr,
                &cd,
                &ad,
                opts.op_a.code(),
                &bd,
                opts.op_b.code(),
                &alpha,
                &beta,
                thread_count(opts.threads),
            )
        };
        check_status("Gemm", status, 0)
    }

    pub fn gemmt<C, A, B>(
        &self,
        mut c: C,
        a: A,
        b: B,
        alpha: T,
        beta: T,
        opts: GemmtOptions,
    ) -> Result<(), Error>
    where
        C: AsMatrixMut<T>,
        A: AsMatrixRef<T>,
        B: AsMatrixRef<T>,
    {
        let cd = c.matrix_desc_mut();
        let ad = a.matrix_desc();
        let bd = b.matrix_desc();
        let _g = self.guard();
        let status = unsafe {
            (self.api.gemmt)(
                self.ptr,
                &cd,
                b2i(!opts.lower),
                &ad,
                opts.op_a.code(),
                &bd,
                opts.op_b.code(),
                &alpha,
                &beta,
                thread_count(opts.threads),
            )
        };
        check_status("Gemmt", status, 0)
    }

    pub fn rankk<C, A>(
        &self,
        mut c: C,
        a: A,
        alpha: T,
        beta: T,
        opts: RankKOptions,
    ) -> Result<(), Error>
    where
        C: AsMatrixMut<T>,
        A: AsMatrixRef<T>,
    {
        let cd = c.matrix_desc_mut();
        let ad = a.matrix_desc();
        let _g = self.guard();
        let status = unsafe {
            (self.api.rankk)(
                self.ptr,
                &cd,
                b2i(!opts.lower),
                b2i(opts.hermitian),
                &ad,
                opts.op_a.code(),
                ptr::null(),
                opts.op_b.code(),
                &alpha,
                &beta,
                thread_count(opts.threads),
            )
        };
        check_status("RankK", status, 0)
    }

    pub fn rank2k<C, A, B>(
        &self,
        mut c: C,
        a: A,
        b: B,
        alpha: T,
        beta: T,
        opts: RankKOptions,
    ) -> Result<(), Error>
    where
        C: AsMatrixMut<T>,
        A: AsMatrixRef<T>,
        B: AsMatrixRef<T>,
    {
        let cd = c.matrix_desc_mut();
        let ad = a.matrix_desc();
        let bd = b.matrix_desc();
        let _g = self.guard();
        let status = unsafe {
            (self.api.rankk)(
                self.ptr,
                &cd,
                b2i(!opts.lower),
                b2i(opts.hermitian),
                &ad,
                opts.op_a.code(),
                &bd,
                opts.op_b.code(),
                &alpha,
                &beta,
                thread_count(opts.threads),
            )
        };
        check_status("Rank2K", status, 0)
    }

    pub fn symm<C, A, B>(
        &self,
        mut c: C,
        a: A,
        b: B,
        alpha: T,
        beta: T,
        opts: SymmOptions,
    ) -> Result<(), Error>
    where
        C: AsMatrixMut<T>,
        A: AsMatrixRef<T>,
        B: AsMatrixRef<T>,
    {
        let cd = c.matrix_desc_mut();
        let ad = a.matrix_desc();
        let bd = b.matrix_desc();
        let _g = self.guard();
        let status = unsafe {
            (self.api.symm)(
                self.ptr,
                &cd,
                &ad,
                b2i(!opts.lower),
                b2i(opts.hermitian),
                b2i(opts.conj_a),
                &bd,
                opts.op_b.code(),
                &alpha,
                &beta,
                b2i(!opts.side_right),
                thread_count(opts.threads),
            )
        };
        check_status("Symm", status, 0)
    }

    pub fn trmm<A, X>(
        &self,
        a: A,
        mut x: X,
        alpha: T,
        opts: TriMatrixOptions,
    ) -> Result<(), Error>
    where
        A: AsMatrixRef<T>,
        X: AsMatrixMut<T>,
    {
        let ad = a.matrix_desc();
        let xd = x.matrix_desc_mut();
        let _g = self.guard();
        let status = unsafe {
            (self.api.trmm)(
                self.ptr,
                &ad,
                b2i(!opts.lower),
                opts.op.code(),
                b2i(opts.unit),
                &xd,
                &alpha,
                b2i(!opts.side_right),
                thread_count(opts.threads),
            )
        };
        check_status("Trmm", status, 0)
    }

    pub fn trsm<A, X>(
        &self,
        a: A,
        mut x: X,
        alpha: T,
        opts: TriMatrixOptions,
    ) -> Result<(), Error>
    where
        A: AsMatrixRef<T>,
        X: AsMatrixMut<T>,
    {
        let ad = a.matrix_desc();
        let xd = x.matrix_desc_mut();
        let _g = self.guard();
        let status = unsafe {
            (self.api.trsm)(
                self.ptr,
                &ad,
                b2i(!opts.lower),
                opts.op.code(),
                b2i(opts.unit),
                &xd,
                &alpha,
                b2i(!opts.side_right),
                thread_count(opts.threads),
            )
        };
        check_status("Trsm", status, 0)
    }

    pub(crate) fn trsm_desc(
        &self,
        a: &sys::jabr_matrix,
        x: &sys::jabr_matrix,
        alpha: T,
        upper: bool,
        op: Op,
        unit: bool,
        threads: usize,
    ) -> Result<(), Error> {
        let _g = self.guard();
        let status = unsafe {
            (self.api.trsm)(
                self.ptr,
                a,
                b2i(upper),
                op.code(),
                b2i(unit),
                x,
                &alpha,
                b2i(true),
                thread_count(threads),
            )
        };
        check_status("Trsm", status, 0)
    }

    // ------------------------------------------------------------------
    // Level 1
    // ------------------------------------------------------------------

    pub fn dotu(&self, x: &[T], y: &[T]) -> Result<T, Error> {
        let xd = read_vec(x);
        let yd = read_vec(y);
        let mut out = T::zero();
        let _g = self.guard();
        let status = unsafe { (self.api.dotu)(&xd, &yd, &mut out) };
        check_status("Dot", status, 0)?;
        Ok(out)
    }

    pub fn dotc(&self, x: &[T], y: &[T]) -> Result<T, Error> {
        let xd = read_vec(x);
        let yd = read_vec(y);
        let mut out = T::zero();
        let _g = self.guard();
        let status = unsafe { (self.api.dotc)(&xd, &yd, &mut out) };
        check_status("Dotc", status, 0)?;
        Ok(out)
    }

    pub fn nrm2(&self, x: &[T]) -> Result<T::Real, Error> {
        let xd = read_vec(x);
        let mut out = T::Real::zero();
        let _g = self.guard();
        let status = unsafe { (self.api.nrm2)(&xd, &mut out) };
        check_status("Nrm2", status, 0)?;
        Ok(out)
    }

    pub fn asum(&self, x: &[T]) -> Result<T::Real, Error> {
        let xd = read_vec(x);
        let mut out = T::Real::zero();
        let _g = self.guard();
        let status = unsafe { (self.api.asum)(&xd, &mut out) };
        check_status("Asum", status, 0)?;
        Ok(out)
    }

    pub fn iamax(&self, x: &[T]) -> Result<usize, Error> {
        let xd = read_vec(x);
        let mut out = 0usize;
        let _g = self.guard();
        let status = unsafe { (self.api.iamax)(&xd, &mut out) };
        check_status("Iamax", status, 0)?;
        Ok(out)
    }

    pub fn axpy(&self, alpha: T, x: &[T], y: &mut [T]) -> Result<(), Error> {
        let xd = read_vec(x);
        let yd = write_vec(y);
        let _g = self.guard();
        let status = unsafe { (self.api.axpy)(&alpha, &xd, &yd) };
        check_status("Axpy", status, 0)
    }

    pub fn axpby(&self, alpha: T, x: &[T], beta: T, y: &mut [T]) -> Result<(), Error> {
        let xd = read_vec(x);
        let yd = write_vec(y);
        let _g = self.guard();
        let status = unsafe { (self.api.axpby)(&alpha, &xd, &beta, &yd) };
        check_status("Axpby", status, 0)
    }

    pub fn scal(&self, alpha: T, x: &mut [T]) -> Result<(), Error> {
        let xd = write_vec(x);
        let _g = self.guard();
        let status = unsafe { (self.api.scal)(&alpha, &xd) };
        check_status("Scal", status, 0)
    }

    pub fn copy(&self, x: &[T], y: &mut [T]) -> Result<(), Error> {
        let xd = read_vec(x);
        let yd = write_vec(y);
        let _g = self.guard();
        let status = unsafe { (self.api.copy)(&xd, &yd) };
        check_status("Copy", status, 0)
    }

    pub fn swap(&self, x: &mut [T], y: &mut [T]) -> Result<(), Error> {
        let xd = write_vec(x);
        let yd = write_vec(y);
        let _g = self.guard();
        let status = unsafe { (self.api.swap)(&xd, &yd) };
        check_status("Swap", status, 0)
    }

    pub fn rot(&self, x: &mut [T], y: &mut [T], c: T::Real, s: T) -> Result<(), Error> {
        let xd = write_vec(x);
        let yd = write_vec(y);
        let _g = self.guard();
        let status = unsafe { (self.api.rot)(&xd, &yd, &c, &s) };
        check_status("Rot", status, 0)
    }

    pub fn rotg(&self, a: T, b: T) -> Result<(T, T::Real, T), Error> {
        let mut a_out = a;
        let mut c = T::Real::zero();
        let mut s = T::zero();
        let _g = self.guard();
        let status = unsafe { (self.api.rotg)(&mut a_out, &b, &mut c, &mut s) };
        check_status("Rotg", status, 0)?;
        Ok((a_out, c, s))
    }

    pub fn rotm(
        &self,
        x: &mut [T],
        y: &mut [T],
        param: &[T::Real; 5],
    ) -> Result<(), Error> {
        if T::IS_COMPLEX {
            return Err(Error::new(
                "Rotm",
                Status::InvalidArgument,
                "operation is only defined for real scalar types",
            ));
        }
        let f = self.api.rotm.ok_or_else(|| {
            Error::new(
                "Rotm",
                Status::InvalidArgument,
                "operation is only defined for real scalar types",
            )
        })?;
        let xd = write_vec(x);
        let yd = write_vec(y);
        let _g = self.guard();
        let status = unsafe { f(&xd, &yd, param.as_ptr()) };
        check_status("Rotm", status, 0)
    }

    pub fn rotmg(
        &self,
        d1: T::Real,
        d2: T::Real,
        x1: T::Real,
        y1: T::Real,
    ) -> Result<(T::Real, T::Real, T::Real, [T::Real; 5]), Error> {
        if T::IS_COMPLEX {
            return Err(Error::new(
                "Rotmg",
                Status::InvalidArgument,
                "operation is only defined for real scalar types",
            ));
        }
        let f = self.api.rotmg.ok_or_else(|| {
            Error::new(
                "Rotmg",
                Status::InvalidArgument,
                "operation is only defined for real scalar types",
            )
        })?;
        let mut d1 = d1;
        let mut d2 = d2;
        let mut x1 = x1;
        let mut param = [T::Real::zero(); 5];
        let _g = self.guard();
        let status = unsafe { f(&mut d1, &mut d2, &mut x1, &y1, param.as_mut_ptr()) };
        check_status("Rotmg", status, 0)?;
        Ok((d1, d2, x1, param))
    }

    // ------------------------------------------------------------------
    // Level 2
    // ------------------------------------------------------------------

    pub fn gemv<A>(
        &self,
        a: A,
        x: &[T],
        y: &mut [T],
        alpha: T,
        beta: T,
        opts: GemvOptions,
    ) -> Result<(), Error>
    where
        A: AsMatrixRef<T>,
    {
        let ad = a.matrix_desc();
        let xd = read_vec(x);
        let yd = write_vec(y);
        let _g = self.guard();
        let status = unsafe { (self.api.gemv)(&ad, opts.op.code(), &xd, &yd, &alpha, &beta) };
        check_status("Gemv", status, 0)
    }

    pub fn gbmv<A>(
        &self,
        ab: A,
        m: usize,
        kl: usize,
        ku: usize,
        x: &[T],
        y: &mut [T],
        alpha: T,
        beta: T,
        opts: GemvOptions,
    ) -> Result<(), Error>
    where
        A: AsMatrixRef<T>,
    {
        let abd = ab.matrix_desc();
        let xd = read_vec(x);
        let yd = write_vec(y);
        let _g = self.guard();
        let status = unsafe {
            (self.api.gbmv)(&abd, m, kl, ku, opts.op.code(), &xd, &yd, &alpha, &beta)
        };
        check_status("Gbmv", status, 0)
    }

    pub fn symv<A>(
        &self,
        a: A,
        x: &[T],
        y: &mut [T],
        alpha: T,
        beta: T,
        opts: SymvOptions,
    ) -> Result<(), Error>
    where
        A: AsMatrixRef<T>,
    {
        let ad = a.matrix_desc();
        let xd = read_vec(x);
        let yd = write_vec(y);
        let _g = self.guard();
        let status = unsafe {
            (self.api.symv)(
                &ad,
                b2i(!opts.lower),
                b2i(opts.hermitian),
                b2i(opts.conj_a),
                &xd,
                &yd,
                &alpha,
                &beta,
            )
        };
        check_status("Symv", status, 0)
    }

    pub fn sbmv<A>(
        &self,
        ab: A,
        k: usize,
        x: &[T],
        y: &mut [T],
        alpha: T,
        beta: T,
        opts: SymvOptions,
    ) -> Result<(), Error>
    where
        A: AsMatrixRef<T>,
    {
        let abd = ab.matrix_desc();
        let xd = read_vec(x);
        let yd = write_vec(y);
        let _g = self.guard();
        let status = unsafe {
            (self.api.sbmv)(
                &abd,
                k,
                b2i(!opts.lower),
                b2i(opts.hermitian),
                b2i(opts.conj_a),
                &xd,
                &yd,
                &alpha,
                &beta,
            )
        };
        check_status("Sbmv", status, 0)
    }

    pub fn spmv(
        &self,
        ap: &[T],
        n: usize,
        x: &[T],
        y: &mut [T],
        alpha: T,
        beta: T,
        opts: SymvOptions,
    ) -> Result<(), Error> {
        check_packed("Spmv", ap, n)?;
        let xd = read_vec(x);
        let yd = write_vec(y);
        let _g = self.guard();
        let status = unsafe {
            (self.api.spmv)(
                slice_ptr_const(ap),
                n,
                b2i(!opts.lower),
                b2i(opts.hermitian),
                b2i(opts.conj_a),
                &xd,
                &yd,
                &alpha,
                &beta,
            )
        };
        check_status("Spmv", status, 0)
    }

    pub fn trmv<A>(&self, a: A, x: &mut [T], opts: TriVecOptions) -> Result<(), Error>
    where
        A: AsMatrixRef<T>,
    {
        let ad = a.matrix_desc();
        let xd = write_vec(x);
        let _g = self.guard();
        let status = unsafe {
            (self.api.trmv)(&ad, b2i(!opts.lower), opts.op.code(), b2i(opts.unit), &xd)
        };
        check_status("Trmv", status, 0)
    }

    pub fn trsv<A>(&self, a: A, x: &mut [T], opts: TriVecOptions) -> Result<(), Error>
    where
        A: AsMatrixRef<T>,
    {
        let ad = a.matrix_desc();
        let xd = write_vec(x);
        let _g = self.guard();
        let status = unsafe {
            (self.api.trsv)(&ad, b2i(!opts.lower), opts.op.code(), b2i(opts.unit), &xd)
        };
        check_status("Trsv", status, 0)
    }

    pub fn tbmv<A>(&self, ab: A, k: usize, x: &mut [T], opts: TriVecOptions) -> Result<(), Error>
    where
        A: AsMatrixRef<T>,
    {
        let abd = ab.matrix_desc();
        let xd = write_vec(x);
        let _g = self.guard();
        let status = unsafe {
            (self.api.tbmv)(
                &abd,
                k,
                b2i(!opts.lower),
                opts.op.code(),
                b2i(opts.unit),
                &xd,
            )
        };
        check_status("Tbmv", status, 0)
    }

    pub fn tbsv<A>(&self, ab: A, k: usize, x: &mut [T], opts: TriVecOptions) -> Result<(), Error>
    where
        A: AsMatrixRef<T>,
    {
        let abd = ab.matrix_desc();
        let xd = write_vec(x);
        let _g = self.guard();
        let status = unsafe {
            (self.api.tbsv)(
                &abd,
                k,
                b2i(!opts.lower),
                opts.op.code(),
                b2i(opts.unit),
                &xd,
            )
        };
        check_status("Tbsv", status, 0)
    }

    pub fn tpmv(
        &self,
        ap: &[T],
        n: usize,
        x: &mut [T],
        opts: TriVecOptions,
    ) -> Result<(), Error> {
        check_packed("Tpmv", ap, n)?;
        let xd = write_vec(x);
        let _g = self.guard();
        let status = unsafe {
            (self.api.tpmv)(
                slice_ptr_const(ap),
                n,
                b2i(!opts.lower),
                opts.op.code(),
                b2i(opts.unit),
                &xd,
            )
        };
        check_status("Tpmv", status, 0)
    }

    pub fn tpsv(
        &self,
        ap: &[T],
        n: usize,
        x: &mut [T],
        opts: TriVecOptions,
    ) -> Result<(), Error> {
        check_packed("Tpsv", ap, n)?;
        let xd = write_vec(x);
        let _g = self.guard();
        let status = unsafe {
            (self.api.tpsv)(
                slice_ptr_const(ap),
                n,
                b2i(!opts.lower),
                opts.op.code(),
                b2i(opts.unit),
                &xd,
            )
        };
        check_status("Tpsv", status, 0)
    }

    pub fn ger<A>(
        &self,
        mut a: A,
        x: &[T],
        y: &[T],
        alpha: T,
        conj_y: bool,
    ) -> Result<(), Error>
    where
        A: AsMatrixMut<T>,
    {
        let ad = a.matrix_desc_mut();
        let xd = read_vec(x);
        let yd = read_vec(y);
        let _g = self.guard();
        let status = unsafe { (self.api.ger)(&ad, &xd, &yd, &alpha, b2i(conj_y)) };
        check_status("Ger", status, 0)
    }

    pub fn syr<A>(&self, mut a: A, x: &[T], alpha: T, opts: SymOptions) -> Result<(), Error>
    where
        A: AsMatrixMut<T>,
    {
        let ad = a.matrix_desc_mut();
        let xd = read_vec(x);
        let _g = self.guard();
        let status =
            unsafe { (self.api.syr)(&ad, b2i(!opts.lower), b2i(opts.hermitian), &xd, &alpha) };
        check_status("Syr", status, 0)
    }

    pub fn spr(
        &self,
        ap: &mut [T],
        n: usize,
        x: &[T],
        alpha: T,
        opts: SymOptions,
    ) -> Result<(), Error> {
        check_packed("Spr", ap, n)?;
        let xd = read_vec(x);
        let _g = self.guard();
        let status = unsafe {
            (self.api.spr)(
                slice_ptr(ap),
                n,
                b2i(!opts.lower),
                b2i(opts.hermitian),
                &xd,
                &alpha,
            )
        };
        check_status("Spr", status, 0)
    }

    pub fn syr2<A>(
        &self,
        mut a: A,
        x: &[T],
        y: &[T],
        alpha: T,
        opts: SymOptions,
    ) -> Result<(), Error>
    where
        A: AsMatrixMut<T>,
    {
        let ad = a.matrix_desc_mut();
        let xd = read_vec(x);
        let yd = read_vec(y);
        let _g = self.guard();
        let status = unsafe {
            (self.api.syr2)(
                &ad,
                b2i(!opts.lower),
                b2i(opts.hermitian),
                &xd,
                &yd,
                &alpha,
            )
        };
        check_status("Syr2", status, 0)
    }

    pub fn spr2(
        &self,
        ap: &mut [T],
        n: usize,
        x: &[T],
        y: &[T],
        alpha: T,
        opts: SymOptions,
    ) -> Result<(), Error> {
        check_packed("Spr2", ap, n)?;
        let xd = read_vec(x);
        let yd = read_vec(y);
        let _g = self.guard();
        let status = unsafe {
            (self.api.spr2)(
                slice_ptr(ap),
                n,
                b2i(!opts.lower),
                b2i(opts.hermitian),
                &xd,
                &yd,
                &alpha,
            )
        };
        check_status("Spr2", status, 0)
    }

    pub fn spmm<B, C>(
        &self,
        ap: &[T],
        n: usize,
        b: B,
        mut c: C,
        alpha: T,
        beta: T,
        opts: SpmmOptions,
    ) -> Result<(), Error>
    where
        B: AsMatrixRef<T>,
        C: AsMatrixMut<T>,
    {
        check_packed("Spmm", ap, n)?;
        let bd = b.matrix_desc();
        let cd = c.matrix_desc_mut();
        let _g = self.guard();
        let status = unsafe {
            (self.api.spmm)(
                slice_ptr_const(ap),
                n,
                b2i(!opts.lower),
                b2i(opts.hermitian),
                b2i(opts.conj_a),
                &bd,
                &cd,
                &alpha,
                &beta,
                b2i(!opts.side_right),
            )
        };
        check_status("Spmm", status, 0)
    }

    pub fn tpmm<X>(
        &self,
        ap: &[T],
        n: usize,
        mut x: X,
        alpha: T,
        opts: TriMatrixOptions,
    ) -> Result<(), Error>
    where
        X: AsMatrixMut<T>,
    {
        check_packed("Tpmm", ap, n)?;
        let xd = x.matrix_desc_mut();
        let _g = self.guard();
        let status = unsafe {
            (self.api.tpmm)(
                slice_ptr_const(ap),
                n,
                b2i(!opts.lower),
                opts.op.code(),
                b2i(opts.unit),
                &xd,
                &alpha,
                b2i(!opts.side_right),
            )
        };
        check_status("Tpmm", status, 0)
    }

    pub fn tpsm<X>(
        &self,
        ap: &[T],
        n: usize,
        mut x: X,
        alpha: T,
        opts: TriMatrixOptions,
    ) -> Result<(), Error>
    where
        X: AsMatrixMut<T>,
    {
        check_packed("Tpsm", ap, n)?;
        let xd = x.matrix_desc_mut();
        let _g = self.guard();
        let status = unsafe {
            (self.api.tpsm)(
                slice_ptr_const(ap),
                n,
                b2i(!opts.lower),
                opts.op.code(),
                b2i(opts.unit),
                &xd,
                &alpha,
                b2i(!opts.side_right),
            )
        };
        check_status("Tpsm", status, 0)
    }

    // ------------------------------------------------------------------
    // LinearAlgebra-style convenience methods
    // ------------------------------------------------------------------

    pub fn mul<A, B>(&self, a: A, b: B) -> Result<Matrix<T>, Error>
    where
        A: AsMatrixRef<T>,
        B: AsMatrixRef<T>,
    {
        let ad = a.matrix_desc();
        let bd = b.matrix_desc();
        if ad.cols != bd.rows {
            return Err(Error::new(
                "Mul",
                Status::DimensionMismatch,
                format!(
                    "inner dimensions do not match: {}x{} * {}x{}",
                    ad.rows, ad.cols, bd.rows, bd.cols
                ),
            ));
        }
        let mut out = Matrix::zeros(ad.rows, bd.cols);
        {
            let cd = out.matrix_desc_mut();
            let _g = self.guard();
            let alpha = T::one();
            let beta = T::zero();
            let status = unsafe {
                (self.api.gemm)(
                    self.ptr,
                    &cd,
                    &ad,
                    sys::JABR_OP_N,
                    &bd,
                    sys::JABR_OP_N,
                    &alpha,
                    &beta,
                    1,
                )
            };
            check_status("Mul", status, 0)?;
        }
        Ok(out)
    }

    pub fn solve(&self, a: &Matrix<T>, b: &Matrix<T>) -> Result<Matrix<T>, Error> {
        let f = self.lu(a.as_view())?;
        f.solve(b)
    }

    pub fn solve_vec(&self, a: &Matrix<T>, b: &[T]) -> Result<Vec<T>, Error> {
        let f = self.lu(a.as_view())?;
        f.solve_vec(b)
    }

    pub fn inv(&self, a: &Matrix<T>) -> Result<Matrix<T>, Error> {
        if a.rows() != a.cols() {
            return Err(Error::new(
                "Inv",
                Status::DimensionMismatch,
                format!("matrix must be square, got {}x{}", a.rows(), a.cols()),
            ));
        }
        let f = self.lu(a.as_view())?;
        let identity = Matrix::identity(a.rows());
        f.solve(&identity)
    }

    pub fn det(&self, a: &Matrix<T>) -> Result<T, Error> {
        if a.rows() != a.cols() {
            return Err(Error::new(
                "Det",
                Status::DimensionMismatch,
                format!("matrix must be square, got {}x{}", a.rows(), a.cols()),
            ));
        }
        let f = self.lu(a.as_view())?;
        f.det()
    }

    pub fn norm(&self, x: &[T]) -> Result<T::Real, Error> {
        self.nrm2(x)
    }


}
