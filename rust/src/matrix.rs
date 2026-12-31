use crate::error::{Error, Status};
use crate::scalar::Scalar;
use crate::sys;
use std::ffi::{c_int, c_void};
use std::ops::{Index, IndexMut};

/// Matrix storage layout.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    RowMajor = 0,
    ColMajor = 1,
}

/// BLAS operation applied to an operand.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Op {
    #[default]
    N = 0,
    T = 1,
    J = 2,
    C = 3,
}

impl Op {
    pub(crate) fn code(self) -> c_int {
        self as c_int
    }
}

/// An owned, contiguous row-major dense matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix<T: Scalar> {
    data: Vec<T>,
    rows: usize,
    cols: usize,
}

impl<T: Scalar> Matrix<T> {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            data: vec![T::zero(); checked_len(rows, cols)],
            rows,
            cols,
        }
    }

    pub fn from_vec(data: Vec<T>, rows: usize, cols: usize) -> Result<Self, Error> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(Error::new(
                "Matrix::from_vec",
                Status::InvalidArgument,
                format!("data length {} does not match {rows}x{cols}", data.len()),
            ));
        }
        Ok(Self { data, rows, cols })
    }

    pub fn from_slice(data: &[T], rows: usize, cols: usize) -> Result<Self, Error> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(Error::new(
                "Matrix::from_slice",
                Status::InvalidArgument,
                format!("data length {} does not match {rows}x{cols}", data.len()),
            ));
        }
        Ok(Self {
            data: data.to_vec(),
            rows,
            cols,
        })
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        let one = T::one();
        for i in 0..n {
            m.set(i, i, one);
        }
        m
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

    pub fn data(&self) -> &[T] {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut [T] {
        &mut self.data
    }

    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    pub fn get(&self, i: usize, j: usize) -> Option<T> {
        if i < self.rows && j < self.cols {
            Some(self.data[i * self.cols + j])
        } else {
            None
        }
    }

    /// Returns element `(i, j)`, panicking if out of bounds.
    pub fn at(&self, i: usize, j: usize) -> T {
        self.get(i, j).unwrap_or_else(|| {
            panic!(
                "jabr: matrix index ({i}, {j}) out of range for {}x{}",
                self.rows, self.cols
            )
        })
    }

    /// Assigns element `(i, j)`, panicking if out of bounds.
    pub fn set(&mut self, i: usize, j: usize, value: T) {
        if i >= self.rows || j >= self.cols {
            panic!(
                "jabr: matrix index ({i}, {j}) out of range for {}x{}",
                self.rows, self.cols
            );
        }
        self.data[i * self.cols + j] = value;
    }

    pub fn as_view(&self) -> MatrixView<'_, T> {
        MatrixView {
            data: &self.data,
            rows: self.rows,
            cols: self.cols,
            ld: self.cols,
            layout: Layout::RowMajor,
        }
    }

    pub fn as_view_mut(&mut self) -> MatrixViewMut<'_, T> {
        let ld = self.cols;
        MatrixViewMut {
            data: &mut self.data,
            rows: self.rows,
            cols: self.cols,
            ld,
            layout: Layout::RowMajor,
        }
    }

    /// Returns a row-major copy of the transpose.
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.set(j, i, self.at(i, j));
            }
        }
        out
    }

    /// Returns a row-major copy with every element conjugated.
    pub fn conjugate(&self) -> Self {
        let mut out = Self::zeros(self.rows, self.cols);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.set(i, j, self.at(i, j).conj());
            }
        }
        out
    }

    /// Returns a row-major copy of the conjugate transpose.
    pub fn adjoint(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.set(j, i, self.at(i, j).conj());
            }
        }
        out
    }
}

impl<T: Scalar> Index<(usize, usize)> for Matrix<T> {
    type Output = T;
    fn index(&self, (i, j): (usize, usize)) -> &T {
        // Without this check a column index past `cols` would silently
        // address the next row.
        assert!(
            i < self.rows && j < self.cols,
            "matrix index ({i}, {j}) out of bounds for {}x{}",
            self.rows,
            self.cols
        );
        &self.data[i * self.cols + j]
    }
}

impl<T: Scalar> IndexMut<(usize, usize)> for Matrix<T> {
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut T {
        assert!(
            i < self.rows && j < self.cols,
            "matrix index ({i}, {j}) out of bounds for {}x{}",
            self.rows,
            self.cols
        );
        &mut self.data[i * self.cols + j]
    }
}

/// Element count of a `rows x cols` matrix; panics (like `Vec` capacity
/// overflow) instead of wrapping to a buffer smaller than the shape.
fn checked_len(rows: usize, cols: usize) -> usize {
    rows.checked_mul(cols)
        .unwrap_or_else(|| panic!("matrix size {rows}x{cols} overflows usize"))
}

/// Elements spanned by a strided matrix, or `None` if that overflows.
fn span_len(rows: usize, cols: usize, ld: usize, layout: Layout) -> Option<usize> {
    if rows == 0 || cols == 0 {
        Some(0)
    } else {
        let (outer, inner) = match layout {
            Layout::RowMajor => (rows, cols),
            Layout::ColMajor => (cols, rows),
        };
        (outer - 1).checked_mul(ld)?.checked_add(inner)
    }
}

fn validate_view(
    len: usize,
    rows: usize,
    cols: usize,
    ld: usize,
    layout: Layout,
    op: &'static str,
) -> Result<(), Error> {
    let need_ld = match layout {
        Layout::RowMajor => cols,
        Layout::ColMajor => rows,
    };
    if ld < need_ld || (rows > 0 && cols > 0 && ld == 0) {
        return Err(Error::new(
            op,
            Status::InvalidArgument,
            format!("leading dimension {ld} is too small (need at least {need_ld})"),
        ));
    }
    let Some(need) = span_len(rows, cols, ld, layout) else {
        return Err(Error::new(
            op,
            Status::InvalidArgument,
            format!("a {rows}x{cols} matrix with leading dimension {ld} overflows usize"),
        ));
    };
    if len < need {
        return Err(Error::new(
            op,
            Status::InvalidArgument,
            format!("data length {len} is smaller than required span {need}"),
        ));
    }
    Ok(())
}

/// A borrowed, possibly strided row- or column-major matrix view.
#[derive(Debug, Clone, Copy)]
pub struct MatrixView<'a, T: Scalar> {
    data: &'a [T],
    rows: usize,
    cols: usize,
    ld: usize,
    layout: Layout,
}

impl<'a, T: Scalar> MatrixView<'a, T> {
    pub fn new(
        data: &'a [T],
        rows: usize,
        cols: usize,
        ld: usize,
        layout: Layout,
    ) -> Result<Self, Error> {
        validate_view(data.len(), rows, cols, ld, layout, "MatrixView::new")?;
        Ok(Self {
            data,
            rows,
            cols,
            ld,
            layout,
        })
    }

    pub fn from_row_major(data: &'a [T], rows: usize, cols: usize) -> Result<Self, Error> {
        let ld = cols.max(1);
        Self::new(data, rows, cols, ld, Layout::RowMajor)
    }

    pub fn from_col_major(data: &'a [T], rows: usize, cols: usize) -> Result<Self, Error> {
        let ld = rows.max(1);
        Self::new(data, rows, cols, ld, Layout::ColMajor)
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }
}

/// A mutable borrowed, possibly strided row- or column-major matrix view.
#[derive(Debug)]
pub struct MatrixViewMut<'a, T: Scalar> {
    data: &'a mut [T],
    rows: usize,
    cols: usize,
    ld: usize,
    layout: Layout,
}

impl<'a, T: Scalar> MatrixViewMut<'a, T> {
    pub fn new(
        data: &'a mut [T],
        rows: usize,
        cols: usize,
        ld: usize,
        layout: Layout,
    ) -> Result<Self, Error> {
        validate_view(data.len(), rows, cols, ld, layout, "MatrixViewMut::new")?;
        Ok(Self {
            data,
            rows,
            cols,
            ld,
            layout,
        })
    }

    pub fn from_row_major(data: &'a mut [T], rows: usize, cols: usize) -> Result<Self, Error> {
        let ld = cols.max(1);
        Self::new(data, rows, cols, ld, Layout::RowMajor)
    }

    pub fn from_col_major(data: &'a mut [T], rows: usize, cols: usize) -> Result<Self, Error> {
        let ld = rows.max(1);
        Self::new(data, rows, cols, ld, Layout::ColMajor)
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }
}

/// Types accepted as matrix inputs by workspace operations.
pub trait AsMatrixRef<T: Scalar> {
    #[doc(hidden)]
    fn matrix_desc(&self) -> sys::jabr_matrix;
}

/// Types accepted as matrix outputs by workspace operations.
pub trait AsMatrixMut<T: Scalar> {
    #[doc(hidden)]
    fn matrix_desc_mut(&mut self) -> sys::jabr_matrix;
}

fn make_desc(
    data: *mut c_void,
    rows: usize,
    cols: usize,
    ld: usize,
    layout: Layout,
) -> sys::jabr_matrix {
    sys::jabr_matrix {
        data,
        rows,
        cols,
        ld,
        layout: layout as c_int,
    }
}

impl<T: Scalar> AsMatrixRef<T> for Matrix<T> {
    fn matrix_desc(&self) -> sys::jabr_matrix {
        let ptr = if self.data.is_empty() {
            std::ptr::null_mut()
        } else {
            self.data.as_ptr() as *mut c_void
        };
        make_desc(ptr, self.rows, self.cols, self.cols, Layout::RowMajor)
    }
}

impl<T: Scalar> AsMatrixRef<T> for &Matrix<T> {
    fn matrix_desc(&self) -> sys::jabr_matrix {
        (*self).matrix_desc()
    }
}

impl<'a, T: Scalar> AsMatrixRef<T> for MatrixView<'a, T> {
    fn matrix_desc(&self) -> sys::jabr_matrix {
        let ptr = if self.data.is_empty() {
            std::ptr::null_mut()
        } else {
            self.data.as_ptr() as *mut c_void
        };
        make_desc(ptr, self.rows, self.cols, self.ld, self.layout)
    }
}

impl<'a, T: Scalar> AsMatrixRef<T> for &MatrixView<'a, T> {
    fn matrix_desc(&self) -> sys::jabr_matrix {
        (*self).matrix_desc()
    }
}

impl<T: Scalar> AsMatrixMut<T> for Matrix<T> {
    fn matrix_desc_mut(&mut self) -> sys::jabr_matrix {
        let ptr = if self.data.is_empty() {
            std::ptr::null_mut()
        } else {
            self.data.as_mut_ptr() as *mut c_void
        };
        make_desc(ptr, self.rows, self.cols, self.cols, Layout::RowMajor)
    }
}

impl<T: Scalar> AsMatrixMut<T> for &mut Matrix<T> {
    fn matrix_desc_mut(&mut self) -> sys::jabr_matrix {
        let ptr = if self.data.is_empty() {
            std::ptr::null_mut()
        } else {
            self.data.as_mut_ptr() as *mut c_void
        };
        make_desc(ptr, self.rows, self.cols, self.cols, Layout::RowMajor)
    }
}

impl<'a, T: Scalar> AsMatrixMut<T> for MatrixViewMut<'a, T> {
    fn matrix_desc_mut(&mut self) -> sys::jabr_matrix {
        let ptr = if self.data.is_empty() {
            std::ptr::null_mut()
        } else {
            self.data.as_mut_ptr() as *mut c_void
        };
        make_desc(ptr, self.rows, self.cols, self.ld, self.layout)
    }
}

pub(crate) fn read_vec<T: Scalar>(x: &[T]) -> sys::jabr_vector {
    sys::jabr_vector {
        data: if x.is_empty() {
            std::ptr::null_mut()
        } else {
            x.as_ptr() as *mut c_void
        },
        len: x.len(),
        inc: 1,
    }
}

pub(crate) fn write_vec<T: Scalar>(x: &mut [T]) -> sys::jabr_vector {
    sys::jabr_vector {
        data: if x.is_empty() {
            std::ptr::null_mut()
        } else {
            x.as_mut_ptr() as *mut c_void
        },
        len: x.len(),
        inc: 1,
    }
}

/// `n * (n + 1) / 2`, or `None` if it overflows `usize` (32-bit targets).
pub(crate) fn packed_len(n: usize) -> Option<usize> {
    if n % 2 == 0 {
        (n / 2).checked_mul(n + 1)
    } else {
        n.checked_mul(n / 2 + 1)
    }
}

pub(crate) fn check_packed<T: Scalar>(op: &'static str, ap: &[T], n: usize) -> Result<(), Error> {
    let Some(need) = packed_len(n) else {
        return Err(Error::new(
            op,
            Status::InvalidArgument,
            format!("packed storage size overflows for order {n}"),
        ));
    };
    if ap.len() < need {
        return Err(Error::new(
            op,
            Status::InvalidArgument,
            format!(
                "packed storage needs {need} elements for order {n}, got {}",
                ap.len()
            ),
        ));
    }
    Ok(())
}

pub(crate) fn slice_ptr<T: Scalar>(x: &mut [T]) -> *mut c_void {
    if x.is_empty() {
        std::ptr::null_mut()
    } else {
        x.as_mut_ptr() as *mut c_void
    }
}

pub(crate) fn slice_ptr_const<T: Scalar>(x: &[T]) -> *mut c_void {
    if x.is_empty() {
        std::ptr::null_mut()
    } else {
        x.as_ptr() as *mut c_void
    }
}
