#![allow(dead_code)]

//! Raw C ABI types and runtime dynamic loading of libjabr.

use crate::error::Error;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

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

/// C `jabr_sparse_csc` (0-based compressed sparse columns).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct jabr_sparse_csc {
    pub data: *const c_void,
    pub colptr: *const usize,
    pub rowval: *const usize,
    pub rows: usize,
    pub cols: usize,
    pub nnz: usize,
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
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    pub unsafe fn close(handle: *mut c_void) {
        dlclose(handle);
    }

    pub fn open(path: &Path) -> Result<*mut c_void, String> {
        use std::os::unix::ffi::OsStrExt;
        // The path's raw bytes, so a non-UTF-8 path loads too.
        let c = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| "library path contains NUL".to_string())?;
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
        fn LoadLibraryW(filename: *const u16) -> *mut c_void;
        fn GetProcAddress(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        fn GetLastError() -> u32;
        fn FreeLibrary(handle: *mut c_void) -> c_int;
    }

    pub unsafe fn close(handle: *mut c_void) {
        FreeLibrary(handle);
    }

    pub fn open(path: &Path) -> Result<*mut c_void, String> {
        use std::os::windows::ffi::OsStrExt;
        // UTF-16, so paths outside the ANSI code page load too.
        let wide: Vec<u16> = path.as_os_str().encode_wide().collect();
        if wide.contains(&0) {
            return Err("library path contains NUL".to_string());
        }
        let wide: Vec<u16> = wide.into_iter().chain(std::iter::once(0)).collect();
        let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
        if handle.is_null() {
            return Err(format!("LoadLibraryW failed (Windows error {})", unsafe {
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

    pub unsafe fn close(_handle: *mut c_void) {}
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

/// `p` made absolute: the system loader searches its own paths for a bare
/// name such as "libjabr.so" instead of using the file found here.
fn absolute(p: PathBuf) -> PathBuf {
    if p.is_relative() {
        if let Ok(cwd) = std::env::current_dir() {
            return cwd.join(p);
        }
    }
    p
}

/// Whether the library this crate recorded at build time (`JABR_DEFAULT_LIB`)
/// may be loaded. That path is the build machine's: a program built in
/// `C:\src\Jabr` or under `/tmp` checks the same path on every machine it
/// runs on, where another user could plant a library. As in the other
/// loaders and native/tools/fetch-zig.sh, the library, its directory and
/// every directory above them must be owned by this user or root and not
/// writable by other users or by a group other than this user's private one;
/// above the library's directory, a sticky directory owned by root or this
/// user (such as `/tmp`) is fine, and inside a user namespace so is the
/// overflow user (nobody) that unmapped owners show as. On Windows, as in
/// native/tools/fetch-zig.ps1, each must be owned, by SID, by this user,
/// Administrators, SYSTEM or TrustedInstaller (above the library's directory
/// also LOCAL or NETWORK SERVICE), and no allow entry in its DACL may give
/// anyone else write, delete or ACL rights (above the library's directory,
/// rename rights in entries that apply to it).
/// `None` when trusted, otherwise why not.
mod trust {
    use std::path::Path;

    /// `check(path, ancestor)` on the path, its parent and each directory
    /// above them (`ancestor` from the parent's parent on).
    fn walk(real: &Path, mut check: impl FnMut(&Path, bool) -> Option<String>) -> Option<String> {
        real.ancestors()
            .enumerate()
            .find_map(|(depth, p)| check(p, depth >= 2))
    }

    #[cfg(unix)]
    pub fn untrusted(real: &Path) -> Option<String> {
        use std::ffi::{c_char, c_int, CStr};
        use std::os::unix::fs::MetadataExt;

        extern "C" {
            fn geteuid() -> u32;
            fn getpwuid_r(
                uid: u32,
                pwd: *mut u8,
                buf: *mut c_char,
                len: usize,
                result: *mut *mut u8,
            ) -> c_int;
            fn getgrgid_r(
                gid: u32,
                grp: *mut u8,
                buf: *mut c_char,
                len: usize,
                result: *mut *mut u8,
            ) -> c_int;
        }

        // The name (the first field of struct passwd and struct group on
        // every POSIX libc) of a uid or gid, or None.
        fn name(id: u32, group: bool) -> Option<String> {
            let mut entry = [0u64; 16]; // room for either struct
            let mut size = 16384;
            while size <= 1 << 20 {
                let mut buf = vec![0 as c_char; size];
                let mut result: *mut u8 = std::ptr::null_mut();
                let entry_ptr = entry.as_mut_ptr().cast::<u8>();
                let rc = unsafe {
                    if group {
                        getgrgid_r(id, entry_ptr, buf.as_mut_ptr(), size, &mut result)
                    } else {
                        getpwuid_r(id, entry_ptr, buf.as_mut_ptr(), size, &mut result)
                    }
                };
                if rc == 0 {
                    if result.is_null() {
                        return None;
                    }
                    let first = unsafe { *result.cast::<*const c_char>() };
                    return Some(
                        unsafe { CStr::from_ptr(first) }
                            .to_string_lossy()
                            .into_owned(),
                    );
                }
                if rc != 34 {
                    // not ERANGE (34 on Linux, macOS and the BSDs)
                    return None;
                }
                size *= 2;
            }
            None
        }

        // The overflow uid inside a user namespace (anything but the
        // identity map), or None outside one.
        fn overflow_uid() -> Option<u32> {
            let map = std::fs::read_to_string("/proc/self/uid_map").ok()?;
            let lines: Vec<&str> = map.lines().collect();
            if lines.len() == 1
                && lines[0].split_whitespace().collect::<Vec<_>>() == ["0", "0", "4294967295"]
            {
                return None;
            }
            Some(
                std::fs::read_to_string("/proc/sys/kernel/overflowuid")
                    .ok()
                    .and_then(|s| s.trim().parse().ok())
                    .unwrap_or(65534),
            )
        }

        let me = unsafe { geteuid() };
        let overflow = overflow_uid();
        walk(real, |p, ancestor| {
            let m = match std::fs::metadata(p) {
                Ok(m) => m,
                Err(e) => return Some(format!("{} could not be checked ({e})", p.display())),
            };
            let owner_ok = m.uid() == me || m.uid() == 0 || (ancestor && overflow == Some(m.uid()));
            if !owner_ok {
                return Some(format!(
                    "{} is owned by another user (uid {})",
                    p.display(),
                    m.uid()
                ));
            }
            if ancestor && m.mode() & 0o1000 != 0 {
                return None; // sticky
            }
            if m.mode() & 0o002 != 0 {
                return Some(format!("other users can write to {}", p.display()));
            }
            // Group-writable is fine for this user's private group (named
            // after it), which a umask of 002 (the default for such groups on
            // Debian and Ubuntu) gives every checkout.
            if m.mode() & 0o020 != 0 {
                let private =
                    matches!((name(m.gid(), true), name(me, false)), (Some(g), Some(u)) if g == u);
                if !private {
                    return Some(format!("its group can write to {}", p.display()));
                }
            }
            None
        })
    }

    #[cfg(windows)]
    pub fn untrusted(real: &Path) -> Option<String> {
        use std::ffi::c_void;
        use std::os::windows::ffi::OsStrExt;
        use std::path::{Component, Prefix};

        // A local drive only (canonicalize gives \\?\C:\...): the owners and
        // ACLs a share reports, also through a mapped network drive (which
        // resolves to \\?\UNC\...), are the server's, decided by whoever
        // answers for its name.
        if !matches!(
            real.components().next(),
            Some(Component::Prefix(p)) if matches!(p.kind(), Prefix::VerbatimDisk(_) | Prefix::Disk(_))
        ) {
            return Some(format!("{} is not on a local drive", real.display()));
        }

        #[link(name = "advapi32")]
        extern "system" {
            fn GetNamedSecurityInfoW(
                name: *const u16,
                object_type: i32,
                info: u32,
                owner: *mut *mut c_void,
                group: *mut *mut c_void,
                dacl: *mut *mut c_void,
                sacl: *mut *mut c_void,
                sd: *mut *mut c_void,
            ) -> u32;
            fn ConvertSidToStringSidW(sid: *mut c_void, text: *mut *mut u16) -> i32;
            fn OpenProcessToken(process: *mut c_void, access: u32, token: *mut *mut c_void) -> i32;
            fn GetTokenInformation(
                token: *mut c_void,
                class: i32,
                info: *mut c_void,
                len: u32,
                returned: *mut u32,
            ) -> i32;
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut c_void;
            fn CloseHandle(handle: *mut c_void) -> i32;
            fn LocalFree(memory: *mut c_void) -> *mut c_void;
        }
        const SE_FILE_OBJECT: i32 = 1;
        const OWNER_SECURITY_INFORMATION: u32 = 1;
        const DACL_SECURITY_INFORMATION: u32 = 4;
        // fetch-zig.ps1's $writeMask and $renameMask.
        const WRITE_MASK: u32 = 0x500D_0156;
        const RENAME_MASK: u32 = 0x500D_0040;
        const TOKEN_QUERY: u32 = 8;
        const TOKEN_USER: i32 = 1;
        // SYSTEM, Administrators and TrustedInstaller (their names are
        // localized).
        const TRUSTED: [&str; 3] = [
            "S-1-5-18",
            "S-1-5-32-544",
            "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464",
        ];
        // Those, this user and, above the library's directory, LOCAL SERVICE
        // and NETWORK SERVICE.
        let trusted = |sid: &str, ancestor: bool, me: &str| {
            TRUSTED.contains(&sid)
                || (ancestor && (sid == "S-1-5-19" || sid == "S-1-5-20"))
                || (!sid.is_empty() && sid == me)
        };

        unsafe fn sid_string(sid: *mut c_void) -> Option<String> {
            let mut text: *mut u16 = std::ptr::null_mut();
            if sid.is_null() || ConvertSidToStringSidW(sid, &mut text) == 0 {
                return None;
            }
            let len = (0..).take_while(|&i| *text.add(i) != 0).count();
            let s = String::from_utf16_lossy(std::slice::from_raw_parts(text, len));
            LocalFree(text.cast());
            Some(s)
        }

        let me = unsafe {
            let mut token: *mut c_void = std::ptr::null_mut();
            if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) == 0 {
                return Some("this process's user could not be read".to_string());
            }
            // TOKEN_USER (a SID pointer and attributes) and the SID it points into.
            let mut info = [0u64; 32];
            let mut returned = 0u32;
            let ok = GetTokenInformation(
                token,
                TOKEN_USER,
                info.as_mut_ptr().cast(),
                std::mem::size_of_val(&info) as u32,
                &mut returned,
            );
            CloseHandle(token);
            let sid = if ok != 0 {
                sid_string(info[0] as usize as *mut c_void)
            } else {
                None
            };
            match sid {
                Some(s) => s,
                None => return Some("this process's user could not be read".to_string()),
            }
        };
        // Why the owner or DACL at (owner, dacl) is not trusted, or None.
        let check_acl = |p: &Path, ancestor: bool, owner: *mut c_void, dacl: *const u8| {
            let sid = match unsafe { sid_string(owner) } {
                Some(s) => s,
                None => return Some(format!("the owner of {} could not be read", p.display())),
            };
            if !trusted(&sid, ancestor, &me) {
                return Some(format!(
                    "{} is owned by another account ({sid})",
                    p.display()
                ));
            }
            if dacl.is_null() {
                return Some(format!(
                    "{} has no access control list, so everyone can write to it",
                    p.display()
                ));
            }
            // ACL: revision, padding, AclSize, AceCount, padding. Each ACE:
            // AceType, AceFlags, AceSize, Mask, SID.
            let u16_at =
                |off: usize| unsafe { dacl.add(off).cast::<u16>().read_unaligned() } as usize;
            let (size, count) = (u16_at(2), u16_at(4));
            let mask = if ancestor { RENAME_MASK } else { WRITE_MASK };
            let malformed = || {
                Some(format!(
                    "the access control list of {} is malformed",
                    p.display()
                ))
            };
            let mut off = 8;
            for _ in 0..count {
                if off + 4 > size {
                    return malformed();
                }
                let (kind, flags, ace_size) = (
                    unsafe { *dacl.add(off) },
                    unsafe { *dacl.add(off + 1) },
                    u16_at(off + 2),
                );
                if ace_size < 4 || off + ace_size > size {
                    return malformed();
                }
                let ace = off;
                off += ace_size;
                match kind {
                    0x1 | 0xA => continue, // ACCESS_DENIED(_CALLBACK)
                    0x0 | 0x9 => {}        // ACCESS_ALLOWED(_CALLBACK)
                    _ => {
                        return Some(format!(
                            "{} has an access control entry of unsupported type {kind}",
                            p.display()
                        ))
                    }
                }
                // Inherit-only entries apply to what is inside, not to an
                // ancestor.
                if ancestor && flags & 0x8 != 0 {
                    continue;
                }
                if ace_size < 16 {
                    return malformed();
                }
                let rights = unsafe { dacl.add(ace + 4).cast::<u32>().read_unaligned() };
                if rights & mask == 0 {
                    continue;
                }
                let who = unsafe { sid_string(dacl.add(ace + 8) as *mut c_void) }
                    .unwrap_or_else(|| "an unreadable account".to_string());
                if who != "S-1-3-0" && !trusted(&who, ancestor, &me) {
                    let verb = if ancestor {
                        "can rename or replace"
                    } else {
                        "can write to"
                    };
                    return Some(format!("{who} {verb} {}", p.display()));
                }
            }
            None
        };
        walk(real, |p, ancestor| {
            let wide: Vec<u16> = p
                .as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            let mut owner: *mut c_void = std::ptr::null_mut();
            let mut dacl: *mut c_void = std::ptr::null_mut();
            let mut sd: *mut c_void = std::ptr::null_mut();
            let rc = unsafe {
                GetNamedSecurityInfoW(
                    wide.as_ptr(),
                    SE_FILE_OBJECT,
                    OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
                    &mut owner,
                    std::ptr::null_mut(),
                    &mut dacl,
                    std::ptr::null_mut(),
                    &mut sd,
                )
            };
            if rc != 0 {
                return Some(format!(
                    "the owner and permissions of {} could not be read (error {rc})",
                    p.display()
                ));
            }
            let why = check_acl(p, ancestor, owner, dacl as *const u8);
            unsafe { LocalFree(sd) };
            why
        })
    }

    #[cfg(not(any(unix, windows)))]
    pub fn untrusted(_real: &Path) -> Option<String> {
        None
    }
}

fn find_lib_in(dir: &Path) -> Option<PathBuf> {
    for name in lib_names() {
        let p = dir.join(name);
        if p.is_file() {
            return Some(absolute(p));
        }
    }
    None
}

/// A path from the environment: surrounding whitespace is dropped (for a
/// UTF-8 value) and a blank value counts as unset. A non-UTF-8 value is used
/// as given, so any valid path works.
fn env_path(name: &str) -> Option<PathBuf> {
    let raw = std::env::var_os(name)?;
    match raw.to_str() {
        Some(s) => {
            let t = s.trim();
            if t.is_empty() {
                None
            } else {
                Some(PathBuf::from(t))
            }
        }
        None => Some(PathBuf::from(raw)),
    }
}

fn resolve_path() -> Result<PathBuf, Error> {
    if let Some(p) = env_path("JABR_LIB") {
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
            return Ok(absolute(p));
        }
        return Err(Error::new(
            "load",
            crate::error::Status::InvalidArgument,
            format!("JABR_LIB={} does not exist", p.display()),
        ));
    }
    let default = PathBuf::from(env!("JABR_DEFAULT_LIB"));
    if default.is_file() {
        // The build machine's path: used only if no other user can have put
        // a library there (see `trust`); an error otherwise, never a silent
        // fallback to another library.
        // The resolved path is what gets loaded: the path as given may pass
        // through links, in directories that are not checked, which could be
        // repointed after the check.
        let (real, why) = match default.canonicalize() {
            Ok(real) => {
                let why = trust::untrusted(&real);
                (real, why)
            }
            Err(e) => (
                default.clone(),
                Some(format!("it could not be resolved ({e})")),
            ),
        };
        if let Some(why) = why {
            return Err(Error::new(
                "load",
                crate::error::Status::InvalidArgument,
                format!(
                    "not loading {} (the libjabr path recorded when this crate was built): {why}, \
                     so someone else could have put a different library there; set JABR_LIB to \
                     a libjabr only you can write to",
                    default.display()
                ),
            ));
        }
        return Ok(real);
    }
    // A deployed program may ship libjabr next to itself (or in lib/ there).
    // No other tree is searched: another checkout's library may have other
    // types or an older ABI than the one this crate was built against.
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
    Err(Error::new(
        "load",
        crate::error::Status::InvalidArgument,
        format!(
            "could not find libjabr: {} (found when this crate was built) no longer exists \
             and none ships next to the executable; rebuild the crate, or set JABR_LIB",
            default.display()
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
    // A library that fails the checks below (wrong ABI, missing symbols) is
    // unloaded rather than leaked.
    let bound = unsafe { bind_library(handle, &path) };
    if bound.is_err() {
        unsafe { platform::close(handle) };
    }
    bound
}

unsafe fn bind_library(handle: *mut c_void, path: &Path) -> Result<Library, Error> {
    {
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

/// The value in `cell`, initialized by `init` on first use. Only a success is
/// cached: after a failure the next call tries again (e.g. once a stale or
/// wrong-ABI library has been rebuilt), as the other bindings do. `lock`
/// keeps concurrent first calls from initializing twice.
pub(crate) fn get_or_try_init<T>(
    cell: &'static OnceLock<T>,
    lock: &Mutex<()>,
    init: impl FnOnce() -> Result<T, Error>,
) -> Result<&'static T, Error> {
    if let Some(v) = cell.get() {
        return Ok(v);
    }
    let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(v) = cell.get() {
        return Ok(v);
    }
    let v = init()?;
    Ok(cell.get_or_init(|| v))
}

static LIBRARY: OnceLock<Library> = OnceLock::new();
static LIBRARY_LOCK: Mutex<()> = Mutex::new(());

/// Loads libjabr on first use and returns the process-wide library handle.
/// A failed load is not cached; the next call tries again.
pub fn library() -> Result<&'static Library, Error> {
    get_or_try_init(&LIBRARY, &LIBRARY_LOCK, load_library)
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
