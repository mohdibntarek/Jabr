//! NumPy-style free-function API built on the same `libjabr` kernels as the
//! `Workspace` methods and factor objects.
//!
//! The free functions create a default [`Workspace`] for each call; use an
//! explicit [`Workspace`] when calling repeatedly or when you want to control
//! the thread count and lifetime.

use crate::error::{Error, Status};
use crate::factorizations::{EigenOptions, LUOptions, QROptions, SVDOptions};
use crate::matrix::{Matrix, Op};
use crate::scalar::{RealScalar, Scalar};
use crate::workspace::{GemvOptions, TriMatrixOptions, Workspace};

fn ws<T: Scalar>() -> Result<Workspace<T>, Error> {
    Workspace::new_default()
}

fn dim<T>(op: &'static str, msg: impl Into<String>) -> Result<T, Error> {
    Err(Error::new(op, Status::DimensionMismatch, msg))
}

fn invalid<T>(op: &'static str, msg: impl Into<String>) -> Result<T, Error> {
    Err(Error::new(op, Status::InvalidArgument, msg))
}

/// Machine epsilon of a real scalar type (f32 or f64).
fn eps_of<R: RealScalar>() -> f64 {
    if std::mem::size_of::<R>() == 4 {
        f32::EPSILON as f64
    } else {
        f64::EPSILON
    }
}

/// A rows x cols zero matrix (`numpy.zeros`).
pub fn zeros<T: Scalar>(rows: usize, cols: usize) -> Matrix<T> {
    Matrix::zeros(rows, cols)
}

/// A rows x cols matrix of ones (`numpy.ones`).
pub fn ones<T: Scalar>(rows: usize, cols: usize) -> Matrix<T> {
    let mut m = Matrix::zeros(rows, cols);
    m.data_mut().fill(T::one());
    m
}

/// The n x n identity matrix (`numpy.eye`).
pub fn eye<T: Scalar>(n: usize) -> Matrix<T> {
    Matrix::identity(n)
}

/// Copies a flat slice into a rows x cols row-major matrix (`numpy.array`).
pub fn array<T: Scalar>(data: &[T], rows: usize, cols: usize) -> Result<Matrix<T>, Error> {
    Matrix::from_slice(data, rows, cols)
}

/// Matrix product `a * b` (`numpy.matmul` for 2-D arrays).
pub fn matmul<T: Scalar>(a: &Matrix<T>, b: &Matrix<T>) -> Result<Matrix<T>, Error> {
    let w = ws::<T>()?;
    w.mul(a, b)
}

/// Matrix-vector product `a * x`.
pub fn matmul_vec<T: Scalar>(a: &Matrix<T>, x: &[T]) -> Result<Vec<T>, Error> {
    if a.cols() != x.len() {
        return dim(
            "MatMulVec",
            format!(
                "matrix has {} columns, vector has length {}",
                a.cols(),
                x.len()
            ),
        );
    }
    let w = ws::<T>()?;
    let mut y = vec![T::zero(); a.rows()];
    w.gemv(a, x, &mut y, T::one(), T::zero(), GemvOptions::default())?;
    Ok(y)
}

/// Row-vector times matrix `x * a`.
pub fn matmul_row_vec<T: Scalar>(x: &[T], a: &Matrix<T>) -> Result<Vec<T>, Error> {
    if a.rows() != x.len() {
        return dim(
            "MatMulRowVec",
            format!(
                "matrix has {} rows, vector has length {}",
                a.rows(),
                x.len()
            ),
        );
    }
    let w = ws::<T>()?;
    let mut y = vec![T::zero(); a.cols()];
    w.gemv(a, x, &mut y, T::one(), T::zero(), GemvOptions { op: Op::T })?;
    Ok(y)
}

/// Matrix product for two 2-D matrices (`numpy.dot` 2-D case).
pub fn dot<T: Scalar>(a: &Matrix<T>, b: &Matrix<T>) -> Result<Matrix<T>, Error> {
    matmul(a, b)
}

/// Vector dot product `sum x[k] * y[k]` (`numpy.dot` 1-D case).
pub fn dot_vec<T: Scalar>(x: &[T], y: &[T]) -> Result<T, Error> {
    let w = ws::<T>()?;
    w.dotu(x, y)
}

/// Alias for [`dot_vec`].
pub fn inner<T: Scalar>(x: &[T], y: &[T]) -> Result<T, Error> {
    dot_vec(x, y)
}

/// Conjugated dot product `sum conj(x[k]) * y[k]` (`numpy.vdot`).
pub fn vdot<T: Scalar>(x: &[T], y: &[T]) -> Result<T, Error> {
    let w = ws::<T>()?;
    w.dotc(x, y)
}

/// Outer product `x * y^T` (`numpy.outer`).
pub fn outer<T: Scalar>(x: &[T], y: &[T]) -> Matrix<T> {
    let mut out = Matrix::zeros(x.len(), y.len());
    for (i, &xi) in x.iter().enumerate() {
        for (j, &yj) in y.iter().enumerate() {
            out.set(i, j, xi * yj);
        }
    }
    out
}

/// Euclidean norm of a vector (`numpy.linalg.norm` on 1-D input).
pub fn norm<T: Scalar>(x: &[T]) -> Result<T::Real, Error> {
    let w = ws::<T>()?;
    w.nrm2(x)
}

/// Frobenius norm of a matrix.
pub fn matrix_norm<T: Scalar>(a: &Matrix<T>) -> Result<T::Real, Error> {
    // The matrix storage is one contiguous slice: read it in place.
    let w = ws::<T>()?;
    w.nrm2(a.data())
}

/// Alias for [`matrix_norm`].
pub fn frobenius_norm<T: Scalar>(a: &Matrix<T>) -> Result<T::Real, Error> {
    matrix_norm(a)
}

/// Sum of the diagonal of a square matrix (`numpy.trace`).
pub fn trace<T: Scalar>(a: &Matrix<T>) -> Result<T, Error> {
    if a.rows() != a.cols() {
        return dim(
            "Trace",
            format!("matrix must be square, got {}x{}", a.rows(), a.cols()),
        );
    }
    let mut sum = T::zero();
    for i in 0..a.rows() {
        sum = sum + a.at(i, i);
    }
    Ok(sum)
}

/// Solves `a * x = b` using LU with partial pivoting (`numpy.linalg.solve`).
pub fn solve<T: Scalar>(a: &Matrix<T>, b: &Matrix<T>) -> Result<Matrix<T>, Error> {
    let w = ws::<T>()?;
    w.solve(a, b)
}

/// Solves `a * x = b` for a vector right-hand side.
pub fn solve_vec<T: Scalar>(a: &Matrix<T>, b: &[T]) -> Result<Vec<T>, Error> {
    let w = ws::<T>()?;
    w.solve_vec(a, b)
}

/// Inverse of a square matrix (`numpy.linalg.inv`).
pub fn inv<T: Scalar>(a: &Matrix<T>) -> Result<Matrix<T>, Error> {
    let w = ws::<T>()?;
    w.inv(a)
}

/// Determinant of a square matrix (`numpy.linalg.det`).
pub fn det<T: Scalar>(a: &Matrix<T>) -> Result<T, Error> {
    let w = ws::<T>()?;
    w.det(a)
}

/// Returns `(sign, log|det|)` (`numpy.linalg.slogdet`).
pub fn slogdet<T: Scalar>(a: &Matrix<T>) -> Result<(T, T::Real), Error> {
    if a.rows() != a.cols() {
        return dim(
            "SlogDet",
            format!("matrix must be square, got {}x{}", a.rows(), a.cols()),
        );
    }
    let w = ws::<T>()?;
    let f = w.lu_with(
        a.as_view(),
        LUOptions {
            no_check: true,
            threads: 0,
        },
    )?;
    // The LU runs to completion past a zero pivot (no check), so every pivot
    // is inspected: a NaN pivot makes the result NaN even when another pivot
    // is zero (as in Julia, where -Inf + NaN is NaN).
    let factors = f.factors();
    let mut sign = T::one();
    let mut logabs = 0.0f64;
    let mut zero = false;
    let mut nan = false;
    for i in 0..a.rows() {
        let d = factors.at(i, i);
        // d != d when any component is NaN; |Inf+NaN i| is +Inf, so the NaN
        // would not reach logabs.
        #[allow(clippy::eq_op)]
        if d != d {
            nan = true;
        }
        let adf = d.abs_f64();
        if adf == 0.0 {
            zero = true;
            continue;
        }
        logabs += adf.ln();
        sign = sign * d.unit();
    }
    // A zero pivot with an infinite one is NaN too (-Inf + Inf, as in Julia).
    if nan || logabs.is_nan() || (zero && logabs == f64::INFINITY) {
        return Ok((T::from_f64(f64::NAN).unit(), T::Real::from_f64(f64::NAN)));
    }
    if zero {
        return Ok((T::zero(), T::Real::from_f64(f64::NEG_INFINITY)));
    }
    let p = f.p();
    let mut parity = 0usize;
    for i in 0..p.len() {
        for j in (i + 1)..p.len() {
            if p[i] > p[j] {
                parity ^= 1;
            }
        }
    }
    if parity != 0 {
        sign = -sign;
    }
    Ok((sign, T::Real::from_f64(logabs)))
}

/// Lower Cholesky factor L (`numpy.linalg.cholesky`).
pub fn cholesky<T: Scalar>(a: &Matrix<T>) -> Result<Matrix<T>, Error> {
    let w = ws::<T>()?;
    let f = w.cholesky(a.as_view())?;
    Ok(f.l())
}

/// Reduced QR factors `(Q, R)` (`numpy.linalg.qr`).
pub fn qr<T: Scalar>(a: &Matrix<T>) -> Result<(Matrix<T>, Matrix<T>), Error> {
    let w = ws::<T>()?;
    let f = w.qr(a.as_view())?;
    Ok((f.q(), f.r()))
}

/// Pivoted QR factors `(Q, R, p)` with 0-based column permutation `p`.
pub fn qr_pivoted<T: Scalar>(a: &Matrix<T>) -> Result<(Matrix<T>, Matrix<T>, Vec<usize>), Error> {
    let w = ws::<T>()?;
    let f = w.qr_with(
        a.as_view(),
        QROptions {
            pivot: true,
            threads: 0,
        },
    )?;
    Ok((f.q(), f.r(), f.p()))
}

/// LU factors `(P, L, U)` with `P * L * U == a`.
pub fn lu<T: Scalar>(a: &Matrix<T>) -> Result<(Matrix<T>, Matrix<T>, Matrix<T>), Error> {
    let w = ws::<T>()?;
    let f = w.lu(a.as_view())?;
    let m = a.rows();
    let mut pmat = Matrix::zeros(m, m);
    for (i, &pi) in f.p().iter().enumerate() {
        pmat.set(pi, i, T::one());
    }
    Ok((pmat, f.l(), f.u()))
}

/// LQ factors `(L, Q)` with `a == L * Q`.
pub fn lq<T: Scalar>(a: &Matrix<T>) -> Result<(Matrix<T>, Matrix<T>), Error> {
    let w = ws::<T>()?;
    let f = w.lq(a.as_view())?;
    Ok((f.l(), f.q()))
}

/// LDLT factors `(L, D, p)` with `a[p, p] == L * D * L^H`.
pub fn ldlt<T: Scalar>(a: &Matrix<T>) -> Result<(Matrix<T>, Matrix<T>, Vec<usize>), Error> {
    let w = ws::<T>()?;
    let f = w.ldlt(a.as_view())?;
    Ok((f.l(), f.d(), f.p()))
}

/// Options for [`solve_triangular`] and [`solve_triangular_mat`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SolveTriangularOptions {
    pub lower: bool,
    pub op: Op,
    pub unit: bool,
    pub threads: usize,
}

fn trsm_options(opts: SolveTriangularOptions) -> TriMatrixOptions {
    TriMatrixOptions {
        lower: opts.lower,
        op: opts.op,
        unit: opts.unit,
        side_right: false,
        threads: opts.threads,
    }
}

/// Solves a triangular system with a vector right-hand side.
pub fn solve_triangular<T: Scalar>(
    a: &Matrix<T>,
    b: &[T],
    opts: SolveTriangularOptions,
) -> Result<Vec<T>, Error> {
    if a.rows() != a.cols() {
        return dim(
            "SolveTriangular",
            format!(
                "coefficient matrix must be square, got {}x{}",
                a.rows(),
                a.cols()
            ),
        );
    }
    if b.len() != a.rows() {
        return dim(
            "SolveTriangular",
            format!(
                "right-hand side has length {}, expected {}",
                b.len(),
                a.rows()
            ),
        );
    }
    let w = ws::<T>()?;
    let mut bm = Matrix::zeros(a.rows(), 1);
    for i in 0..a.rows() {
        bm.set(i, 0, b[i]);
    }
    w.trsm(a.as_view(), &mut bm, T::one(), trsm_options(opts))?;
    Ok((0..a.rows()).map(|i| bm.at(i, 0)).collect())
}

/// Solves a triangular system with a matrix right-hand side.
pub fn solve_triangular_mat<T: Scalar>(
    a: &Matrix<T>,
    b: &Matrix<T>,
    opts: SolveTriangularOptions,
) -> Result<Matrix<T>, Error> {
    if a.rows() != a.cols() {
        return dim(
            "SolveTriangular",
            format!(
                "coefficient matrix must be square, got {}x{}",
                a.rows(),
                a.cols()
            ),
        );
    }
    if b.rows() != a.rows() {
        return dim(
            "SolveTriangular",
            format!(
                "right-hand side has {} rows, expected {}",
                b.rows(),
                a.rows()
            ),
        );
    }
    let w = ws::<T>()?;
    let mut work = b.clone();
    w.trsm(a.as_view(), &mut work, T::one(), trsm_options(opts))?;
    Ok(work)
}

/// General eigenpairs `(w, v)` with complex eigenvalues and eigenvector
/// columns (`numpy.linalg.eig`).
pub fn eig<T: Scalar>(a: &Matrix<T>) -> Result<(Vec<T::Complex>, Matrix<T::Complex>), Error> {
    let w = ws::<T>()?;
    let f = w.eigen(a.as_view())?;
    Ok((f.values(), f.vectors()))
}

/// Complex eigenvalues of a general matrix (`numpy.linalg.eigvals`).
pub fn eigvals<T: Scalar>(a: &Matrix<T>) -> Result<Vec<T::Complex>, Error> {
    ws::<T>()?.eigvals(a.as_view())
}

/// Symmetric/Hermitian eigenpairs from the lower triangle (`numpy.linalg.eigh`):
/// real ascending eigenvalues and orthonormal eigenvector columns.
pub fn eigh<T: Scalar>(a: &Matrix<T>) -> Result<(Vec<T::Real>, Matrix<T>), Error> {
    let w = ws::<T>()?;
    let f = w.eigen_sym_with(
        a.as_view(),
        EigenOptions {
            lower: true,
            ..Default::default()
        },
    )?;
    Ok((f.values(), f.vectors()))
}

/// Real ascending eigenvalues from the lower triangle (`numpy.linalg.eigvalsh`).
pub fn eigvalsh<T: Scalar>(a: &Matrix<T>) -> Result<Vec<T::Real>, Error> {
    let w = ws::<T>()?;
    w.eigvals_sym_with(
        a.as_view(),
        EigenOptions {
            lower: true,
            ..Default::default()
        },
    )
}

/// Full singular value decomposition `(U, S, Vh)` (`numpy.linalg.svd`);
/// `a == U[:, :k] * diag(S) * Vh[:k, :]` with `S` descending.
pub fn svd<T: Scalar>(a: &Matrix<T>) -> Result<(Matrix<T>, Vec<T::Real>, Matrix<T>), Error> {
    let w = ws::<T>()?;
    let f = w.svd_with(
        a.as_view(),
        SVDOptions {
            full: true,
            ..Default::default()
        },
    )?;
    Ok((f.u(), f.s(), f.vt()))
}

/// Thin singular value decomposition (`numpy.linalg.svd(full_matrices=False)`).
pub fn svd_thin<T: Scalar>(a: &Matrix<T>) -> Result<(Matrix<T>, Vec<T::Real>, Matrix<T>), Error> {
    let w = ws::<T>()?;
    let f = w.svd(a.as_view())?;
    Ok((f.u(), f.s(), f.vt()))
}

/// Singular values, descending (`numpy.linalg.svdvals`).
pub fn svdvals<T: Scalar>(a: &Matrix<T>) -> Result<Vec<T::Real>, Error> {
    ws::<T>()?.svdvals(a.as_view())
}

/// Spectral norm: the largest singular value (`numpy.linalg.norm(a, 2)`).
/// An empty matrix has no singular values and is an `InvalidArgument` error,
/// as in NumPy.
pub fn spectral_norm<T: Scalar>(a: &Matrix<T>) -> Result<T::Real, Error> {
    match svdvals(a)?.first().copied() {
        Some(top) => Ok(top),
        None => invalid("SpectralNorm", "spectral norm of an empty matrix"),
    }
}

/// 2-norm condition number `S[0] / S[k-1]` (`numpy.linalg.cond`); an exactly
/// zero smallest singular value, including the 0/0 of an all-zero matrix,
/// gives `+inf`. An empty matrix is an `InvalidArgument` error.
pub fn cond<T: Scalar>(a: &Matrix<T>) -> Result<f64, Error> {
    let s = svdvals(a)?;
    match (s.first(), s.last()) {
        (Some(hi), Some(lo)) => {
            let (hi, lo) = (hi.to_f64(), lo.to_f64());
            Ok(if lo == 0.0 && !hi.is_nan() {
                f64::INFINITY
            } else {
                hi / lo
            })
        }
        _ => invalid("Cond", "cond of an empty matrix"),
    }
}

/// Numerical rank: the number of singular values above `tol`
/// (`numpy.linalg.matrix_rank`). `None` uses NumPy's default
/// `S[0] * max(m, n) * eps`; a negative or NaN `tol` is `InvalidArgument`.
pub fn matrix_rank<T: Scalar>(a: &Matrix<T>, tol: Option<f64>) -> Result<usize, Error> {
    if let Some(t) = tol {
        if !(t >= 0.0) {
            return invalid("MatrixRank", format!("tol must be non-negative, got {t}"));
        }
    }
    let s = svdvals(a)?;
    let Some(top) = s.first() else {
        return Ok(0);
    };
    let tol =
        tol.unwrap_or_else(|| top.to_f64() * a.rows().max(a.cols()) as f64 * eps_of::<T::Real>());
    Ok(s.iter().filter(|v| v.to_f64() > tol).count())
}

/// Moore-Penrose pseudo-inverse from the thin SVD (`numpy.linalg.pinv`).
/// Singular values at or below `rcond * S[0]` are treated as zero; `None`
/// uses NumPy's default `rcond = 1e-15`; a negative or NaN `rcond` is
/// `InvalidArgument`.
pub fn pinv<T: Scalar>(a: &Matrix<T>, rcond: Option<f64>) -> Result<Matrix<T>, Error> {
    if let Some(r) = rcond {
        if !(r >= 0.0) {
            return invalid("Pinv", format!("rcond must be non-negative, got {r}"));
        }
    }
    let w = ws::<T>()?;
    let f = w.svd(a.as_view())?;
    let s = f.s();
    if s.is_empty() {
        return Ok(Matrix::zeros(a.cols(), a.rows()));
    }
    let cutoff = rcond.unwrap_or(1e-15) * s[0].to_f64();
    let mut v = f.v();
    for (j, sj) in s.iter().enumerate() {
        let sj = sj.to_f64();
        let scale = T::from_f64(if sj > cutoff { 1.0 / sj } else { 0.0 });
        for i in 0..v.rows() {
            v[(i, j)] = v[(i, j)] * scale;
        }
    }
    w.mul(&v, &f.u().adjoint())
}
