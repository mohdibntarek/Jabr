use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// A C-ABI-compatible complex `f32` scalar: two adjacent `f32` fields.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Complex32 {
    pub re: f32,
    pub im: f32,
}

/// A C-ABI-compatible complex `f64` scalar: two adjacent `f64` fields.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}

macro_rules! impl_complex {
    ($name:ident, $real:ty) => {
        impl $name {
            pub const fn new(re: $real, im: $real) -> Self {
                Self { re, im }
            }

            pub fn conj(self) -> Self {
                Self {
                    re: self.re,
                    im: -self.im,
                }
            }

            pub fn norm_sqr(self) -> $real {
                self.re * self.re + self.im * self.im
            }

            /// The modulus, computed without intermediate overflow or
            /// underflow (unlike `norm_sqr().sqrt()`).
            pub fn norm(self) -> $real {
                (self.re as f64).hypot(self.im as f64) as $real
            }
        }

        impl From<$real> for $name {
            fn from(x: $real) -> Self {
                Self { re: x, im: 0.0 }
            }
        }

        impl Add for $name {
            type Output = Self;
            fn add(self, rhs: Self) -> Self {
                Self::new(self.re + rhs.re, self.im + rhs.im)
            }
        }

        impl Sub for $name {
            type Output = Self;
            fn sub(self, rhs: Self) -> Self {
                Self::new(self.re - rhs.re, self.im - rhs.im)
            }
        }

        impl Mul for $name {
            type Output = Self;
            fn mul(self, rhs: Self) -> Self {
                Self::new(
                    self.re * rhs.re - self.im * rhs.im,
                    self.re * rhs.im + self.im * rhs.re,
                )
            }
        }

        impl Div for $name {
            type Output = Self;
            fn div(self, rhs: Self) -> Self {
                let den = rhs.norm_sqr();
                Self::new(
                    (self.re * rhs.re + self.im * rhs.im) / den,
                    (self.im * rhs.re - self.re * rhs.im) / den,
                )
            }
        }

        impl Neg for $name {
            type Output = Self;
            fn neg(self) -> Self {
                Self::new(-self.re, -self.im)
            }
        }

        impl AddAssign for $name {
            fn add_assign(&mut self, rhs: Self) {
                *self = *self + rhs;
            }
        }

        impl SubAssign for $name {
            fn sub_assign(&mut self, rhs: Self) {
                *self = *self - rhs;
            }
        }

        impl MulAssign for $name {
            fn mul_assign(&mut self, rhs: Self) {
                *self = *self * rhs;
            }
        }

        impl DivAssign for $name {
            fn div_assign(&mut self, rhs: Self) {
                *self = *self / rhs;
            }
        }
    };
}

impl_complex!(Complex32, f32);
impl_complex!(Complex64, f64);
