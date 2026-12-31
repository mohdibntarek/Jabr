//! Safe Rust bindings to Jabr's native Zig matrix algebra library, libjabr.
//!
//! The crate supports owned row-major matrices ([`Matrix`]), zero-copy strided
//! views ([`MatrixView`], [`MatrixViewMut`]), BLAS levels 1-3, dense
//! Cholesky/LDLT/LU/QR/LQ factorizations, and a LinearAlgebra-style surface
//! (`mul`, `solve`, `solve_vec`, `inv`, `det`, `cholesky`, `qr`, ...).
//!
//! The library is built automatically by `build.rs` using Zig (like Jabr's
//! Julia backend) and loaded dynamically at runtime. Supported scalar types
//! are `f32`, `f64`, [`Complex32`], and [`Complex64`].
//!
//! # Quick start
//!
//! ```no_run
//! use jabr::{Matrix, Workspace};
//!
//! # fn main() -> Result<(), jabr::Error> {
//! let ws = Workspace::<f64>::new_default()?;
//! let a = Matrix::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)?;
//! let b = Matrix::from_slice(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3, 2)?;
//! let c = ws.mul(a.as_view(), b.as_view())?;
//! assert!((c.at(0, 0) - 4.0).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```

mod complex;
mod error;
mod factorizations;
pub mod linalg;
mod matrix;
mod scalar;
mod sparse;
mod sys;
mod workspace;

pub use complex::{Complex32, Complex64};
pub use error::{Error, Status};
pub use factorizations::{
    CholeskyFactor, CholeskyOptions, EigenFactor, EigenOptions, LDLTFactor, LDLTOptions, LQFactor,
    LQOptions, LUFactor, LUOptions, QRFactor, QROptions, SVDFactor, SVDOptions, SymEigenFactor,
};
pub use matrix::{AsMatrixMut, AsMatrixRef, Layout, Matrix, MatrixView, MatrixViewMut, Op};
pub use scalar::{RealScalar, Scalar};
pub use sparse::{
    SparseCholeskyFactor, SparseCholeskyOptions, SparseCsc, SparseLDLTFactor, SparseLUFactor,
    SparseMatrix, SparseQRFactor,
};
pub use workspace::{
    GemmOptions, GemmtOptions, GemvOptions, RankKOptions, SpmmOptions, SymOptions, SymmOptions,
    SymvOptions, TriMatrixOptions, TriVecOptions, Workspace,
};

// NumPy-style free-function API (also available under `jabr::linalg`).
pub use linalg::{
    array, cholesky, cond, det, dot, dot_vec, eig, eigh, eigvals, eigvalsh, eye, frobenius_norm,
    inner, inv, ldlt, lq, lu, matmul, matmul_row_vec, matmul_vec, matrix_norm, matrix_rank, norm,
    ones, outer, pinv, qr, qr_pivoted, slogdet, solve, solve_triangular, solve_triangular_mat,
    solve_vec, spectral_norm, svd, svd_thin, svdvals, trace, vdot, zeros, SolveTriangularOptions,
};

/// C ABI version expected from libjabr.
pub const ABI_VERSION: i32 = 4;

const ALL_TAGS: [&str; 10] = [
    "f16", "f32", "f64", "f80", "f128", "c16", "c32", "c64", "c80", "c128",
];

/// Loads libjabr and verifies its ABI version.
pub fn load() -> Result<(), Error> {
    sys::library().map(|_| ())
}

/// Path of the libjabr shared library loaded by the crate.
pub fn library_path() -> Result<String, Error> {
    Ok(sys::library()?.path.clone())
}

/// C ABI version reported by libjabr.
pub fn version() -> Result<i32, Error> {
    let lib = sys::library()?;
    Ok(unsafe { (lib.version)() })
}

/// Reports whether libjabr was compiled with kernels for the scalar tag.
pub fn has_type(tag: &str) -> Result<bool, Error> {
    sys::library()?.has_type_name(tag)
}

/// Lists the scalar type tags compiled into libjabr.
pub fn available_tags() -> Result<Vec<&'static str>, Error> {
    let lib = sys::library()?;
    let mut out = Vec::new();
    for t in ALL_TAGS {
        if lib.has_type_name(t)? {
            out.push(t);
        }
    }
    Ok(out)
}

/// Size in bytes of a scalar type tag.
pub fn scalar_size(tag: &str) -> Result<usize, Error> {
    sys::library()?.scalar_size_of(tag)
}

/// Alignment of a scalar type tag.
pub fn scalar_align(tag: &str) -> Result<usize, Error> {
    sys::library()?.scalar_align_of(tag)
}

/// Status description from libjabr (e.g. for a raw status code).
pub fn status_string(code: i32) -> String {
    sys::status_string(code)
}
