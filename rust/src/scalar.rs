use crate::complex::{Complex32, Complex64};
use crate::error::Error;
use crate::sys::{self, jabr_matrix, jabr_sparse_csc, jabr_vector};
use std::ffi::{c_int, c_void};
use std::fmt::Debug;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::sync::OnceLock;

pub trait RealScalar:
    Copy + 'static + PartialEq + PartialOrd + Debug + std::fmt::Display + Sized
{
    fn zero() -> Self;
    fn one() -> Self;
    fn from_f64(x: f64) -> Self;
    fn to_f64(self) -> f64;
}

impl RealScalar for f32 {
    fn zero() -> Self {
        0.0
    }
    fn one() -> Self {
        1.0
    }
    fn from_f64(x: f64) -> Self {
        x as f32
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
}

impl RealScalar for f64 {
    fn zero() -> Self {
        0.0
    }
    fn one() -> Self {
        1.0
    }
    fn from_f64(x: f64) -> Self {
        x
    }
    fn to_f64(self) -> f64 {
        self
    }
}

/// Function table for one scalar type, loaded once from libjabr.
#[doc(hidden)]
pub struct Api<T: Scalar> {
    pub workspace_create: unsafe extern "C" fn(usize, *mut *mut c_void) -> c_int,
    pub workspace_destroy: unsafe extern "C" fn(*mut c_void),
    pub workspace_max_threads: unsafe extern "C" fn(*mut c_void) -> usize,

    pub gemm: unsafe extern "C" fn(
        *mut c_void,
        *const jabr_matrix,
        *const jabr_matrix,
        c_int,
        *const jabr_matrix,
        c_int,
        *const T,
        *const T,
        usize,
    ) -> c_int,
    pub rankk: unsafe extern "C" fn(
        *mut c_void,
        *const jabr_matrix,
        c_int,
        c_int,
        *const jabr_matrix,
        c_int,
        *const jabr_matrix,
        c_int,
        *const T,
        *const T,
        usize,
    ) -> c_int,
    pub symm: unsafe extern "C" fn(
        *mut c_void,
        *const jabr_matrix,
        *const jabr_matrix,
        c_int,
        c_int,
        c_int,
        *const jabr_matrix,
        c_int,
        *const T,
        *const T,
        c_int,
        usize,
    ) -> c_int,
    pub trmm: unsafe extern "C" fn(
        *mut c_void,
        *const jabr_matrix,
        c_int,
        c_int,
        c_int,
        *const jabr_matrix,
        *const T,
        c_int,
        usize,
    ) -> c_int,
    pub trsm: unsafe extern "C" fn(
        *mut c_void,
        *const jabr_matrix,
        c_int,
        c_int,
        c_int,
        *const jabr_matrix,
        *const T,
        c_int,
        usize,
    ) -> c_int,
    pub gemmt: unsafe extern "C" fn(
        *mut c_void,
        *const jabr_matrix,
        c_int,
        *const jabr_matrix,
        c_int,
        *const jabr_matrix,
        c_int,
        *const T,
        *const T,
        usize,
    ) -> c_int,

    pub dotu: unsafe extern "C" fn(*const jabr_vector, *const jabr_vector, *mut T) -> c_int,
    pub dotc: unsafe extern "C" fn(*const jabr_vector, *const jabr_vector, *mut T) -> c_int,
    pub nrm2: unsafe extern "C" fn(*const jabr_vector, *mut T::Real) -> c_int,
    pub asum: unsafe extern "C" fn(*const jabr_vector, *mut T::Real) -> c_int,
    pub iamax: unsafe extern "C" fn(*const jabr_vector, *mut usize) -> c_int,
    pub axpy: unsafe extern "C" fn(*const T, *const jabr_vector, *const jabr_vector) -> c_int,
    pub axpby:
        unsafe extern "C" fn(*const T, *const jabr_vector, *const T, *const jabr_vector) -> c_int,
    pub scal: unsafe extern "C" fn(*const T, *const jabr_vector) -> c_int,
    pub copy: unsafe extern "C" fn(*const jabr_vector, *const jabr_vector) -> c_int,
    pub swap: unsafe extern "C" fn(*const jabr_vector, *const jabr_vector) -> c_int,
    pub rot: unsafe extern "C" fn(
        *const jabr_vector,
        *const jabr_vector,
        *const T::Real,
        *const T,
    ) -> c_int,
    pub rotg: unsafe extern "C" fn(*mut T, *const T, *mut T::Real, *mut T) -> c_int,
    pub rotm: Option<
        unsafe extern "C" fn(*const jabr_vector, *const jabr_vector, *const T::Real) -> c_int,
    >,
    pub rotmg: Option<
        unsafe extern "C" fn(
            *mut T::Real,
            *mut T::Real,
            *mut T::Real,
            *const T::Real,
            *mut T::Real,
        ) -> c_int,
    >,

    pub gemv: unsafe extern "C" fn(
        *const jabr_matrix,
        c_int,
        *const jabr_vector,
        *const jabr_vector,
        *const T,
        *const T,
    ) -> c_int,
    pub gbmv: unsafe extern "C" fn(
        *const jabr_matrix,
        usize,
        usize,
        usize,
        c_int,
        *const jabr_vector,
        *const jabr_vector,
        *const T,
        *const T,
    ) -> c_int,
    pub symv: unsafe extern "C" fn(
        *const jabr_matrix,
        c_int,
        c_int,
        c_int,
        *const jabr_vector,
        *const jabr_vector,
        *const T,
        *const T,
    ) -> c_int,
    pub sbmv: unsafe extern "C" fn(
        *const jabr_matrix,
        usize,
        c_int,
        c_int,
        c_int,
        *const jabr_vector,
        *const jabr_vector,
        *const T,
        *const T,
    ) -> c_int,
    pub spmv: unsafe extern "C" fn(
        *mut c_void,
        usize,
        c_int,
        c_int,
        c_int,
        *const jabr_vector,
        *const jabr_vector,
        *const T,
        *const T,
    ) -> c_int,
    pub trmv:
        unsafe extern "C" fn(*const jabr_matrix, c_int, c_int, c_int, *const jabr_vector) -> c_int,
    pub trsv:
        unsafe extern "C" fn(*const jabr_matrix, c_int, c_int, c_int, *const jabr_vector) -> c_int,
    pub tbmv: unsafe extern "C" fn(
        *const jabr_matrix,
        usize,
        c_int,
        c_int,
        c_int,
        *const jabr_vector,
    ) -> c_int,
    pub tbsv: unsafe extern "C" fn(
        *const jabr_matrix,
        usize,
        c_int,
        c_int,
        c_int,
        *const jabr_vector,
    ) -> c_int,
    pub tpmv:
        unsafe extern "C" fn(*mut c_void, usize, c_int, c_int, c_int, *const jabr_vector) -> c_int,
    pub tpsv:
        unsafe extern "C" fn(*mut c_void, usize, c_int, c_int, c_int, *const jabr_vector) -> c_int,
    pub ger: unsafe extern "C" fn(
        *const jabr_matrix,
        *const jabr_vector,
        *const jabr_vector,
        *const T,
        c_int,
    ) -> c_int,
    pub syr: unsafe extern "C" fn(
        *const jabr_matrix,
        c_int,
        c_int,
        *const jabr_vector,
        *const T,
    ) -> c_int,
    pub spr: unsafe extern "C" fn(
        *mut c_void,
        usize,
        c_int,
        c_int,
        *const jabr_vector,
        *const T,
    ) -> c_int,
    pub syr2: unsafe extern "C" fn(
        *const jabr_matrix,
        c_int,
        c_int,
        *const jabr_vector,
        *const jabr_vector,
        *const T,
    ) -> c_int,
    pub spr2: unsafe extern "C" fn(
        *mut c_void,
        usize,
        c_int,
        c_int,
        *const jabr_vector,
        *const jabr_vector,
        *const T,
    ) -> c_int,
    pub spmm: unsafe extern "C" fn(
        *mut c_void,
        usize,
        c_int,
        c_int,
        c_int,
        *const jabr_matrix,
        *const jabr_matrix,
        *const T,
        *const T,
        c_int,
    ) -> c_int,
    pub tpmm: unsafe extern "C" fn(
        *mut c_void,
        usize,
        c_int,
        c_int,
        c_int,
        *const jabr_matrix,
        *const T,
        c_int,
    ) -> c_int,
    pub tpsm: unsafe extern "C" fn(
        *mut c_void,
        usize,
        c_int,
        c_int,
        c_int,
        *const jabr_matrix,
        *const T,
        c_int,
    ) -> c_int,

    pub cholesky_factor: unsafe extern "C" fn(
        *mut c_void,
        *const jabr_matrix,
        *const jabr_matrix,
        c_int,
        c_int,
        c_int,
        usize,
        *mut usize,
    ) -> c_int,
    pub lu_factor_0b: unsafe extern "C" fn(
        *mut c_void,
        *const jabr_matrix,
        *const jabr_matrix,
        *mut usize,
        c_int,
        usize,
        *mut usize,
    ) -> c_int,
    pub qr_factor_0b: unsafe extern "C" fn(
        *mut c_void,
        *const jabr_matrix,
        *const jabr_matrix,
        *mut T,
        *mut usize,
        c_int,
        usize,
        *mut usize,
    ) -> c_int,
    pub ldlt_factor_0b: unsafe extern "C" fn(
        *mut c_void,
        *const jabr_matrix,
        *const jabr_matrix,
        *const jabr_matrix,
        *mut usize,
        *mut u8,
        c_int,
        c_int,
        c_int,
        usize,
        *mut usize,
    ) -> c_int,
    pub ldlt_factor_compact_0b: unsafe extern "C" fn(
        *mut c_void,
        *const jabr_matrix,
        *const jabr_matrix,
        *mut T,
        *mut T,
        *mut usize,
        *mut u8,
        c_int,
        c_int,
        c_int,
        usize,
        *mut usize,
    ) -> c_int,
    pub ldlt_unpivoted_factor_0b: unsafe extern "C" fn(
        *mut c_void,
        *const jabr_matrix,
        *const jabr_matrix,
        *const jabr_matrix,
        *mut usize,
        *mut u8,
        c_int,
        c_int,
        c_int,
        usize,
        *mut usize,
    ) -> c_int,
    pub eigen_sym: unsafe extern "C" fn(
        *mut c_void,
        *const jabr_matrix,
        *mut T::Real,
        *const jabr_matrix,
        c_int,
        c_int,
        usize,
        *mut usize,
    ) -> c_int,
    /// Writes complex values/vectors (`T::Complex`), also for real `T`.
    pub eigen_general: unsafe extern "C" fn(
        *mut c_void,
        *const jabr_matrix,
        *mut c_void,
        *const jabr_matrix,
        usize,
        *mut usize,
    ) -> c_int,
    pub svd_factor: unsafe extern "C" fn(
        *mut c_void,
        *const jabr_matrix,
        *const jabr_matrix,
        *mut T::Real,
        *const jabr_matrix,
        c_int,
        usize,
        *mut usize,
    ) -> c_int,
    pub sparse_cholesky_factor:
        unsafe extern "C" fn(*const jabr_sparse_csc, c_int, *mut *mut c_void, *mut usize) -> c_int,
    pub sparse_ldlt_factor:
        unsafe extern "C" fn(*const jabr_sparse_csc, *mut *mut c_void, *mut usize) -> c_int,
    pub sparse_lu_factor:
        unsafe extern "C" fn(*const jabr_sparse_csc, *mut *mut c_void, *mut usize) -> c_int,
    pub sparse_qr_factor:
        unsafe extern "C" fn(*const jabr_sparse_csc, *mut *mut c_void, *mut usize) -> c_int,
    pub sparse_factor_solve: unsafe extern "C" fn(*const c_void, *const T, *mut T) -> c_int,
    pub sparse_factor_free: unsafe extern "C" fn(*mut c_void),
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for crate::complex::Complex32 {}
    impl Sealed for crate::complex::Complex64 {}
}

/// Scalar element types supported by the Rust bindings.
pub trait Scalar:
    sealed::Sealed
    + Copy
    + 'static
    + PartialEq
    + Debug
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + Sized
{
    type Real: RealScalar;
    /// Complex scalar with the same real type (eigenpairs of general matrices).
    type Complex: Scalar<Real = Self::Real>;
    const TAG: &'static str;
    const IS_COMPLEX: bool;
    fn zero() -> Self;
    fn one() -> Self;
    fn from_f64(x: f64) -> Self;
    fn conj(self) -> Self;
    fn abs_val(self) -> Self::Real;
    /// `self / |self|`, with infinite components treated as ±1 (and the
    /// finite components of an infinite value as 0), so an infinite value
    /// keeps its direction instead of giving `Inf / Inf = NaN`.
    #[doc(hidden)]
    fn unit(self) -> Self;
    /// `|self|` in f64, so a `Complex32` modulus above `f32::MAX` stays finite.
    #[doc(hidden)]
    fn abs_f64(self) -> f64;
    #[doc(hidden)]
    fn api() -> Result<&'static Api<Self>, Error>;
}

macro_rules! impl_scalar {
    ($ty:ty, $real:ty, $cplx:ty, $tag:literal, $is_complex:expr, $zero:expr, $one:expr, $from_f64:expr, $conj:expr, $abs:expr, $unit:expr, $abs_f64:expr) => {
        impl Scalar for $ty {
            type Real = $real;
            type Complex = $cplx;
            const TAG: &'static str = $tag;
            const IS_COMPLEX: bool = $is_complex;

            fn zero() -> Self {
                $zero
            }
            fn one() -> Self {
                $one
            }
            fn from_f64(x: f64) -> Self {
                $from_f64(x)
            }
            fn conj(self) -> Self {
                $conj(self)
            }
            fn abs_val(self) -> Self::Real {
                $abs(self)
            }
            fn unit(self) -> Self {
                $unit(self)
            }
            fn abs_f64(self) -> f64 {
                $abs_f64(self)
            }

            fn api() -> Result<&'static Api<Self>, Error> {
                static CELL: OnceLock<Api<$ty>> = OnceLock::new();
                static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
                // Retrying matters when loading the library itself failed; a
                // type missing from a loaded library stays missing, since the
                // process keeps that library.
                sys::get_or_try_init(&CELL, &LOCK, || {
                    let lib = sys::library()?;
                    if !lib.has_type_name(Self::TAG)? {
                        return Err(Error::new(
                            "NewWorkspace",
                            crate::error::Status::InvalidArgument,
                            format!(
                                "scalar type {:?} is not compiled into libjabr (rebuild with `zig build lib -Dtypes=all` or set JABR_TYPES=all)",
                                Self::TAG
                            ),
                        ));
                    }
                    let api = unsafe {
                        Api::<$ty> {
                            workspace_create: lib.load(concat!("jabr_", $tag, "_workspace_create"))?,
                            workspace_destroy: lib.load(concat!("jabr_", $tag, "_workspace_destroy"))?,
                            workspace_max_threads: lib.load(concat!("jabr_", $tag, "_workspace_max_threads"))?,
                            gemm: lib.load(concat!("jabr_", $tag, "_gemm"))?,
                            rankk: lib.load(concat!("jabr_", $tag, "_rankk"))?,
                            symm: lib.load(concat!("jabr_", $tag, "_symm"))?,
                            trmm: lib.load(concat!("jabr_", $tag, "_trmm"))?,
                            trsm: lib.load(concat!("jabr_", $tag, "_trsm"))?,
                            gemmt: lib.load(concat!("jabr_", $tag, "_gemmt"))?,
                            dotu: lib.load(concat!("jabr_", $tag, "_dotu"))?,
                            dotc: lib.load(concat!("jabr_", $tag, "_dotc"))?,
                            nrm2: lib.load(concat!("jabr_", $tag, "_nrm2"))?,
                            asum: lib.load(concat!("jabr_", $tag, "_asum"))?,
                            iamax: lib.load(concat!("jabr_", $tag, "_iamax"))?,
                            axpy: lib.load(concat!("jabr_", $tag, "_axpy"))?,
                            axpby: lib.load(concat!("jabr_", $tag, "_axpby"))?,
                            scal: lib.load(concat!("jabr_", $tag, "_scal"))?,
                            copy: lib.load(concat!("jabr_", $tag, "_copy"))?,
                            swap: lib.load(concat!("jabr_", $tag, "_swap"))?,
                            rot: lib.load(concat!("jabr_", $tag, "_rot"))?,
                            rotg: lib.load(concat!("jabr_", $tag, "_rotg"))?,
                            rotm: if $is_complex {
                                None
                            } else {
                                Some(lib.load(concat!("jabr_", $tag, "_rotm"))?)
                            },
                            rotmg: if $is_complex {
                                None
                            } else {
                                Some(lib.load(concat!("jabr_", $tag, "_rotmg"))?)
                            },
                            gemv: lib.load(concat!("jabr_", $tag, "_gemv"))?,
                            gbmv: lib.load(concat!("jabr_", $tag, "_gbmv"))?,
                            symv: lib.load(concat!("jabr_", $tag, "_symv"))?,
                            sbmv: lib.load(concat!("jabr_", $tag, "_sbmv"))?,
                            spmv: lib.load(concat!("jabr_", $tag, "_spmv"))?,
                            trmv: lib.load(concat!("jabr_", $tag, "_trmv"))?,
                            trsv: lib.load(concat!("jabr_", $tag, "_trsv"))?,
                            tbmv: lib.load(concat!("jabr_", $tag, "_tbmv"))?,
                            tbsv: lib.load(concat!("jabr_", $tag, "_tbsv"))?,
                            tpmv: lib.load(concat!("jabr_", $tag, "_tpmv"))?,
                            tpsv: lib.load(concat!("jabr_", $tag, "_tpsv"))?,
                            ger: lib.load(concat!("jabr_", $tag, "_ger"))?,
                            syr: lib.load(concat!("jabr_", $tag, "_syr"))?,
                            spr: lib.load(concat!("jabr_", $tag, "_spr"))?,
                            syr2: lib.load(concat!("jabr_", $tag, "_syr2"))?,
                            spr2: lib.load(concat!("jabr_", $tag, "_spr2"))?,
                            spmm: lib.load(concat!("jabr_", $tag, "_spmm"))?,
                            tpmm: lib.load(concat!("jabr_", $tag, "_tpmm"))?,
                            tpsm: lib.load(concat!("jabr_", $tag, "_tpsm"))?,
                            cholesky_factor: lib.load(concat!("jabr_", $tag, "_cholesky_factor"))?,
                            lu_factor_0b: lib.load(concat!("jabr_", $tag, "_lu_factor_0b"))?,
                            qr_factor_0b: lib.load(concat!("jabr_", $tag, "_qr_factor_0b"))?,
                            ldlt_factor_0b: lib.load(concat!("jabr_", $tag, "_ldlt_factor_0b"))?,
                            ldlt_factor_compact_0b: lib.load(concat!("jabr_", $tag, "_ldlt_factor_compact_0b"))?,
                            ldlt_unpivoted_factor_0b: lib.load(concat!("jabr_", $tag, "_ldlt_unpivoted_factor_0b"))?,
                            eigen_sym: lib.load(concat!("jabr_", $tag, "_eigen_sym"))?,
                            eigen_general: lib.load(concat!("jabr_", $tag, "_eigen_general"))?,
                            svd_factor: lib.load(concat!("jabr_", $tag, "_svd_factor"))?,
                            sparse_cholesky_factor: lib
                                .load(concat!("jabr_", $tag, "_sparse_cholesky_factor"))?,
                            sparse_ldlt_factor: lib
                                .load(concat!("jabr_", $tag, "_sparse_ldlt_factor"))?,
                            sparse_lu_factor: lib
                                .load(concat!("jabr_", $tag, "_sparse_lu_factor"))?,
                            sparse_qr_factor: lib
                                .load(concat!("jabr_", $tag, "_sparse_qr_factor"))?,
                            sparse_factor_solve: lib
                                .load(concat!("jabr_", $tag, "_sparse_factor_solve"))?,
                            sparse_factor_free: lib
                                .load(concat!("jabr_", $tag, "_sparse_factor_free"))?,
                        }
                    };
                    Ok(api)
                })
            }
        }
    };
}

/// Unit-modulus direction of `re + im*i` (see [`Scalar::unit`]).
fn complex_unit(re: f64, im: f64) -> (f64, f64) {
    let inf_unit = |x: f64| {
        if x.is_infinite() {
            x.signum()
        } else if x.is_nan() {
            x
        } else {
            0.0
        }
    };
    let (mut re, mut im) = if re.is_infinite() || im.is_infinite() {
        (inf_unit(re), inf_unit(im))
    } else {
        (re, im)
    };
    // Scale by the larger component first, so a finite value whose modulus
    // overflows (1.5e308+1.5e308i) still has a direction.
    let big = re.abs().max(im.abs());
    if big > 0.0 && big.is_finite() {
        re /= big;
        im /= big;
    }
    let a = re.hypot(im);
    (re / a, im / a)
}

impl_scalar!(
    f32,
    f32,
    Complex32,
    "f32",
    false,
    0.0f32,
    1.0f32,
    |x| x as f32,
    |x| x,
    |x: f32| x.abs(),
    |x: f32| x.signum(),
    |x: f32| (x as f64).abs()
);
impl_scalar!(
    f64,
    f64,
    Complex64,
    "f64",
    false,
    0.0f64,
    1.0f64,
    |x| x,
    |x| x,
    |x: f64| x.abs(),
    |x: f64| x.signum(),
    |x: f64| x.abs()
);
impl_scalar!(
    Complex32,
    f32,
    Complex32,
    "c32",
    true,
    Complex32::new(0.0, 0.0),
    Complex32::new(1.0, 0.0),
    |x| Complex32::new(x as f32, 0.0),
    |z: Complex32| z.conj(),
    |z: Complex32| z.norm(),
    |z: Complex32| {
        let (re, im) = complex_unit(z.re as f64, z.im as f64);
        Complex32::new(re as f32, im as f32)
    },
    |z: Complex32| (z.re as f64).hypot(z.im as f64)
);
impl_scalar!(
    Complex64,
    f64,
    Complex64,
    "c64",
    true,
    Complex64::new(0.0, 0.0),
    Complex64::new(1.0, 0.0),
    |x| Complex64::new(x, 0.0),
    |z: Complex64| z.conj(),
    |z: Complex64| z.norm(),
    |z: Complex64| {
        let (re, im) = complex_unit(z.re, z.im);
        Complex64::new(re, im)
    },
    |z: Complex64| z.re.hypot(z.im)
);
