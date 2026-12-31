use std::fmt;

/// A jabr_status code from the C ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Ok,
    OutOfMemory,
    DimensionMismatch,
    InvalidThreadCount,
    InvalidArgument,
    Singular,
    NotPositiveDefinite,
    /// An eigenvalue or SVD iteration did not converge.
    NoConvergence,
    Unknown(i32),
}

impl Status {
    pub(crate) fn from_code(code: i32) -> Self {
        match code {
            0 => Status::Ok,
            1 => Status::OutOfMemory,
            2 => Status::DimensionMismatch,
            3 => Status::InvalidThreadCount,
            4 => Status::InvalidArgument,
            5 => Status::Singular,
            6 => Status::NotPositiveDefinite,
            7 => Status::NoConvergence,
            other => Status::Unknown(other),
        }
    }
}

impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Status::Ok => "ok",
            Status::OutOfMemory => "out of memory",
            Status::DimensionMismatch => "dimension mismatch",
            Status::InvalidThreadCount => "invalid thread count",
            Status::InvalidArgument => "invalid argument",
            Status::Singular => "singular matrix",
            Status::NotPositiveDefinite => "matrix is not positive definite",
            Status::NoConvergence => "iteration did not converge",
            Status::Unknown(code) => return write!(f, "unknown status {code}"),
        };
        f.write_str(s)
    }
}

/// Error returned by the Rust wrapper or libjabr.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    pub op: &'static str,
    pub status: Status,
    pub info: usize,
    pub message: Option<String>,
}

impl Error {
    pub(crate) fn new(op: &'static str, status: Status, message: impl Into<String>) -> Self {
        Self {
            op,
            status,
            info: 0,
            message: Some(message.into()),
        }
    }

    pub(crate) fn from_status(op: &'static str, code: i32, info: usize) -> Self {
        Self {
            op,
            status: Status::from_code(code),
            info,
            message: None,
        }
    }

    pub fn is_singular(&self) -> bool {
        self.status == Status::Singular
    }

    pub fn is_not_positive_definite(&self) -> bool {
        self.status == Status::NotPositiveDefinite
    }

    /// An eigenvalue or SVD iteration did not converge.
    pub fn is_no_convergence(&self) -> bool {
        self.status == Status::NoConvergence
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "jabr.{}: {}", self.op, self.status)?;
        if self.info != 0 {
            // For NoConvergence the info value is not a pivot.
            if self.status == Status::NoConvergence {
                write!(f, " (info {})", self.info)?;
            } else {
                write!(f, " at pivot {}", self.info)?;
            }
        }
        if let Some(msg) = &self.message {
            write!(f, ": {msg}")?;
        }
        Ok(())
    }
}

impl std::error::Error for Error {}

pub(crate) fn check_status(op: &'static str, code: i32, info: usize) -> Result<(), Error> {
    if code == 0 {
        Ok(())
    } else {
        Err(Error::from_status(op, code, info))
    }
}
