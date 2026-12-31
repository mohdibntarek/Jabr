#![allow(dead_code)]

//! Raw C ABI types and runtime dynamic loading of libjabr.

use crate::error::Error;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// C `jabr_matrix`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct jabr_matrix {
    pub data: *mut c_void,
    pub rows: usize,
    pub cols: usize,
    pub ld: usize,
    pub layout: c_int,
}

/// C `jabr_vector`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct jabr_vector {
    pub data: *mut c_void,
    pub len: usize,
    pub inc: isize,
}

pub const JABR_OK: c_int = 0;
pub const JABR_OUT_OF_MEMORY: c_int = 1;
pub const JABR_DIMENSION_MISMATCH: c_int = 2;
pub const JABR_INVALID_THREAD_COUNT: c_int = 3;
pub const JABR_INVALID_ARGUMENT: c_int = 4;
pub const JABR_SINGULAR: c_int = 5;
pub const JABR_NOT_POSITIVE_DEFINITE: c_int = 6;

pub const JABR_ROW_MAJOR: c_int = 0;
pub const JABR_COL_MAJOR: c_int = 1;

pub const JABR_OP_N: c_int = 0;
pub const JABR_OP_T: c_int = 1;
pub const JABR_OP_J: c_int = 2;
pub const JABR_OP_C: c_int = 3;

#[cfg(unix)]
mod platform {
    use super::*;
    use std::ffi::CStr;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlerror() -> *const c_char;
    }

    pub fn open(path: &Path) -> Result<*mut c_void, String> {
        let s = path
            .to_str()
            .ok_or_else(|| format!("non-UTF-8 library path: {}", path.display()))?;
        let c = CString::new(s).map_err(|_| "library path contains NUL".to_string())?;
        let handle = unsafe { dlopen(c.as_ptr(), 2) }; // RTLD_NOW
        if handle.is_null() {
            let e = unsafe { dlerror() };
            let msg = if e.is_null() {
                "unknown dynamic loader error".to_string()
            } else {
                unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned()
            };
            return Err(msg);
        }
        Ok(handle)
    }

    pub unsafe fn symbol(handle: *mut c_void, name: &str) -> Option<*mut c_void> {
        let c = CString::new(name).ok()?;
        let p = dlsym(handle, c.as_ptr());
        if p.is_null() {
            None
        } else {
            Some(p)
        }
    }
}

#[cfg(windows)]
mod platform {
    use super::*;

    extern "system" {
        fn LoadLibraryA(filename: *const c_char) -> *mut c_void;
        fn GetProcAddress(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        fn GetLastError() -> u32;
    }

    pub fn open(path: &Path) -> Result<*mut c_void, String> {
        let s = path
            .to_str()
            .ok_or_else(|| format!("non-UTF-8 library path: {}", path.display()))?;
        let c = CString::new(s).map_err(|_| "library path contains NUL".to_string())?;
        let handle = unsafe { LoadLibraryA(c.as_ptr()) };
        if handle.is_null() {
            return Err(format!("LoadLibraryA failed (Windows error {})", unsafe {
                GetLastError()
            }));
        }
        Ok(handle)
    }

    pub unsafe fn symbol(handle: *mut c_void, name: &str) -> Option<*mut c_void> {
        let c = CString::new(name).ok()?;
        let p = GetProcAddress(handle, c.as_ptr());
        if p.is_null() {
            None
        } else {
            Some(p)
        }
    }
}

#[cfg(not(any(unix, windows)))]
mod platform {
    use super::*;

    pub fn open(_path: &Path) -> Result<*mut c_void, String> {
        Err("dynamic library loading is not implemented on this platform".to_string())
    }

    pub unsafe fn symbol(_handle: *mut c_void, _name: &str) -> Option<*mut c_void> {
        None
    }
}

unsafe fn transmute_sym<F: Copy>(ptr: *mut c_void) -> F {
    debug_assert_eq!(std::mem::size_of::<F>(), std::mem::size_of::<*mut c_void>());
    std::mem::transmute_copy(&ptr)
}

/// A loaded libjabr dynamic library and its global ABI entry points.
pub struct Library {
    pub path: String,
    handle: *mut c_void,
    pub version: unsafe extern "C" fn() -> c_int,
    pub status_string: unsafe extern "C" fn(c_int) -> *const c_char,
    pub has_type: unsafe extern "C" fn(*const c_char) -> c_int,
    pub scalar_size: unsafe extern "C" fn(*const c_char) -> usize,
    pub scalar_align: unsafe extern "C" fn(*const c_char) -> usize,
}

// The handle is valid for the process lifetime; symbol lookups are thread-safe,
// and kernel functions themselves are called only through a Workspace lock.
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

impl Library {
    pub(crate) unsafe fn load<F: Copy>(&self, name: &str) -> Result<F, Error> {
        match platform::symbol(self.handle, name) {
            Some(ptr) => Ok(transmute_sym::<F>(ptr)),
            None => Err(Error::new(
                "load",
                crate::error::Status::InvalidArgument,
                format!("symbol {name} is missing from {}", self.path),
            )),
        }
    }

    pub fn has_type_name(&self, name: &str) -> Result<bool, Error> {
        let c = CString::new(name).map_err(|_| {
            Error::new(
                "has_type",
                crate::error::Status::InvalidArgument,
                "type name contains NUL",
            )
        })?;
        Ok(unsafe { (self.has_type)(c.as_ptr()) } != 0)
    }

    pub fn scalar_size_of(&self, name: &str) -> Result<usize, Error> {
        let c = CString::new(name).map_err(|_| {
            Error::new(
                "scalar_size",
                crate::error::Status::InvalidArgument,
                "type name contains NUL",
            )
        })?;
        let n = unsafe { (self.scalar_size)(c.as_ptr()) };
        if n == 0 {
            Err(Error::new(
                "scalar_size",
                crate::error::Status::InvalidArgument,
                format!("unknown scalar type {name:?}"),
            ))
        } else {
            Ok(n)
        }
    }

    pub fn scalar_align_of(&self, name: &str) -> Result<usize, Error> {
        let c = CString::new(name).map_err(|_| {
            Error::new(
                "scalar_align",
                crate::error::Status::InvalidArgument,
                "type name contains NUL",
            )
        })?;
        let n = unsafe { (self.scalar_align)(c.as_ptr()) };
        if n == 0 {
            Err(Error::new(
                "scalar_align",
                crate::error::Status::InvalidArgument,
                format!("unknown scalar type {name:?}"),
            ))
        } else {
            Ok(n)
        }
    }
}

fn lib_names() -> &'static [&'static str] {
    if cfg!(target_os = "windows") {
        &["jabr.dll", "libjabr.dll"]
    } else if cfg!(target_os = "macos") || cfg!(target_os = "ios") {
        &["libjabr.dylib", "libjabr.so"]
    } else {
        &["libjabr.so"]
    }
}

fn find_lib_in(dir: &Path) -> Option<PathBuf> {
    for name in lib_names() {
        let p = dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn resolve_path() -> Result<PathBuf, Error> {
    if let Ok(explicit) = std::env::var("JABR_LIB") {
        if !explicit.trim().is_empty() {
            let p = PathBuf::from(explicit);
            if p.is_dir() {
                return find_lib_in(&p).ok_or_else(|| {
                    Error::new(
                        "load",
                        crate::error::Status::InvalidArgument,
                        format!("JABR_LIB={} does not contain libjabr", p.display()),
                    )
                });
            }
            if p.is_file() {
                return Ok(p);
            }
            return Err(Error::new(
                "load",
                crate::error::Status::InvalidArgument,
                format!("JABR_LIB={} does not exist", p.display()),
            ));
        }
    }
    let default = PathBuf::from(env!("JABR_DEFAULT_LIB"));
    if default.is_file() {
        return Ok(default);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            if let Some(p) = find_lib_in(&dir.join("lib")) {
                return Ok(p);
            }
            if let Some(p) = find_lib_in(dir) {
                return Ok(p);
            }
        }
    }
    let native = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("native")
        .join("zig-out")
        .join("lib");
    if let Some(p) = find_lib_in(&native) {
        return Ok(p);
    }
    Err(Error::new(
        "load",
        crate::error::Status::InvalidArgument,
        format!(
            "could not find libjabr (expected {}{}; build `zig build lib` in native/ or set JABR_LIB)",
            native.display(),
            if native.as_os_str().is_empty() { "" } else { "/" }
        ),
    ))
}

fn load_library() -> Result<Library, Error> {
    let path = resolve_path()?;
    let handle = platform::open(&path).map_err(|e| {
        Error::new(
            "load",
            crate::error::Status::InvalidArgument,
            format!("{}: {e}", path.display()),
        )
    })?;
    unsafe {
        let load_err = |e: Error| e;
        let version: unsafe extern "C" fn() -> c_int =
            transmute_sym(platform::symbol(handle, "jabr_version").ok_or_else(|| {
                load_err(Error::new(
                    "load",
                    crate::error::Status::InvalidArgument,
                    format!("{} does not export jabr_version", path.display()),
                ))
            })?);
        let v = version();
        if v != crate::ABI_VERSION {
            return Err(Error::new(
                "load",
                crate::error::Status::InvalidArgument,
                format!(
                    "{} has ABI version {v}; expected {} (rebuild with `zig build lib`)",
                    path.display(),
                    crate::ABI_VERSION
                ),
            ));
        }
        let sym_required = |name: &str| -> Result<*mut c_void, Error> {
            platform::symbol(handle, name).ok_or_else(|| {
                Error::new(
                    "load",
                    crate::error::Status::InvalidArgument,
                    format!("{} does not export {name}", path.display()),
                )
            })
        };
        let status_string: unsafe extern "C" fn(c_int) -> *const c_char =
            transmute_sym(sym_required("jabr_status_string")?);
        let has_type: unsafe extern "C" fn(*const c_char) -> c_int =
            transmute_sym(sym_required("jabr_has_type")?);
        let scalar_size: unsafe extern "C" fn(*const c_char) -> usize =
            transmute_sym(sym_required("jabr_scalar_size")?);
        let scalar_align: unsafe extern "C" fn(*const c_char) -> usize =
            transmute_sym(sym_required("jabr_scalar_align")?);
        Ok(Library {
            path: path.display().to_string(),
            handle,
            version,
            status_string,
            has_type,
            scalar_size,
            scalar_align,
        })
    }
}

static LIBRARY: OnceLock<Result<Library, Error>> = OnceLock::new();

/// Loads libjabr once and returns the process-wide library handle.
pub fn library() -> Result<&'static Library, Error> {
    let res = LIBRARY.get_or_init(load_library);
    match res {
        Ok(lib) => Ok(lib),
        Err(e) => Err(e.clone()),
    }
}

/// Returns the status string reported by libjabr for a status code.
pub fn status_string(code: c_int) -> String {
    if let Ok(lib) = library() {
        let ptr = unsafe { (lib.status_string)(code) };
        if !ptr.is_null() {
            return unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned();
        }
    }
    crate::error::Status::from_code(code).to_string()
}
