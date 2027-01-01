//! Build script for the Rust wrapper.
//!
//! Like Jabr's Julia backend, this locates (or automatically builds with Zig)
//! `libjabr` from the repository's `native/` directory. The library is loaded
//! dynamically at runtime, so no link-time dependency on a particular scalar
//! type set or platform library filename is baked into the Rust binary.

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

const ALL_TAGS: [&str; 10] = [
    "f16", "f32", "f64", "f80", "f128", "c16", "c32", "c64", "c80", "c128",
];

fn normalize_types(raw: &str) -> Result<String, String> {
    if raw.trim().is_empty() {
        return normalize_types("all");
    }
    let mut out: Vec<&str> = Vec::new();
    // Tags are separated by commas or whitespace, as in the types record.
    for part in raw.split(|c: char| c == ',' || c.is_whitespace()) {
        let s = part.trim().to_ascii_lowercase();
        if s.is_empty() {
            continue;
        }
        if s == "all" || s == "*" {
            for t in ALL_TAGS {
                if !out.contains(&t) {
                    out.push(t);
                }
            }
            continue;
        }
        match ALL_TAGS.iter().find(|t| **t == s) {
            Some(t) => {
                if !out.contains(t) {
                    out.push(t);
                }
            }
            None => return Err(format!("unknown scalar type {s:?} in JABR_TYPES")),
        }
    }
    if out.is_empty() {
        return Err("JABR_TYPES must list at least one scalar type".to_string());
    }
    Ok(out.join(","))
}

/// Whether the normalized list `built` has every tag in `want`.
/// A library with extra types is still fresh: only a missing type forces a
/// rebuild, so bindings that request different sets (f64-only ones add f64)
/// never rebuild in turn.
fn covers_types(built: &str, want: &str) -> bool {
    let have: Vec<&str> = built.split(',').collect();
    want.split(',').all(|t| have.contains(&t))
}

fn lib_names_for_os(os: &str) -> Vec<String> {
    match os {
        "windows" => vec!["jabr.dll".into(), "libjabr.dll".into()],
        "macos" | "ios" => vec!["libjabr.dylib".into(), "libjabr.so".into()],
        _ => vec!["libjabr.so".into()],
    }
}

fn find_lib_in_dir(dir: &Path, os: &str) -> Option<PathBuf> {
    for name in lib_names_for_os(os) {
        let p = dir.join(&name);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn newest_source_mtime(native: &Path) -> SystemTime {
    let mut newest = SystemTime::UNIX_EPOCH;
    let mut consider = |p: &Path| {
        if let Ok(meta) = fs::metadata(p) {
            if let Ok(t) = meta.modified() {
                if t > newest {
                    newest = t;
                }
            }
        }
    };
    consider(&native.join("build.zig"));
    consider(&native.join("include").join("jabr.h"));
    fn walk(dir: &Path, newest: &mut SystemTime) {
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    walk(&p, newest);
                } else if p.extension() == Some(OsStr::new("zig")) {
                    if let Ok(meta) = fs::metadata(&p) {
                        if let Ok(t) = meta.modified() {
                            if t > *newest {
                                *newest = t;
                            }
                        }
                    }
                }
            }
        }
    }
    walk(&native.join("src"), &mut newest);
    newest
}

/// A path from the environment, read with var_os so a non-UTF-8 path is used
/// rather than mistaken for "unset". Surrounding whitespace is dropped (for a
/// UTF-8 value) and a blank value counts as unset.
fn env_path(name: &str) -> Option<PathBuf> {
    let raw = env::var_os(name)?;
    match raw.to_str() {
        Some(s) if s.trim().is_empty() => None,
        Some(s) => Some(PathBuf::from(s.trim())),
        None => Some(PathBuf::from(raw)),
    }
}

/// A text setting (trimmed; blank counts as unset). A non-UTF-8 value is an
/// error, never silently replaced by the default.
fn env_string(name: &str) -> Option<String> {
    match env::var(name) {
        Ok(s) if s.trim().is_empty() => None,
        Ok(s) => Some(s.trim().to_string()),
        Err(env::VarError::NotPresent) => None,
        Err(env::VarError::NotUnicode(v)) => panic!("{name}={v:?} is not valid UTF-8"),
    }
}

fn env_flag(name: &str, default: bool) -> bool {
    if let Err(env::VarError::NotUnicode(v)) = env::var(name) {
        panic!("{name}={v:?} is not valid UTF-8");
    }
    match env::var(name) {
        Ok(raw) => {
            let v = raw.trim().to_ascii_lowercase();
            if v.is_empty() {
                default
            } else if matches!(v.as_str(), "1" | "true" | "yes" | "on") {
                true
            } else if matches!(v.as_str(), "0" | "false" | "no" | "off") {
                false
            } else {
                // A typo such as "flase" is an error rather than silently ignored.
                panic!("{name}={raw:?} is not a boolean (use 1/true/yes/on or 0/false/no/off)")
            }
        }
        Err(_) => default,
    }
}

/// Zig's types record (the raw -Dtypes string), normalized the way capi.zig
/// reads it: tags separated by commas, spaces or tabs, and an empty record
/// meaning every type. `None` when it is unreadable or invalid.
fn built_types(marker: &Path) -> Option<String> {
    fs::read_to_string(marker)
        .ok()
        .and_then(|s| built_types_from(&s))
}

fn built_types_from(record: &str) -> Option<String> {
    let tags: Vec<&str> = record
        .split(|c: char| c == ',' || c.is_ascii_whitespace())
        .filter(|t| !t.is_empty())
        .collect();
    normalize_types(&tags.join(",")).ok()
}

/// Panics when an existing library that cannot be rebuilt lacks a type that
/// JABR_TYPES explicitly requests: it would only fail later, far from the
/// cause.
fn require_types(lib: &Path, marker: &Path, spec: &str, explicit_types: bool, why: &str) {
    if !explicit_types {
        return;
    }
    let built = built_types(marker);
    let has_all = built.is_some_and(|b| {
        let have: Vec<&str> = b.split(',').collect();
        spec.split(',').all(|t| have.contains(&t))
    });
    if !has_all {
        panic!(
            "{} was not built for JABR_TYPES={spec} and cannot be rebuilt: {why}",
            lib.display()
        );
    }
}

/// Whether `dir` is Jabr's Zig source tree (not merely some Zig project).
fn is_native_dir(dir: &Path) -> bool {
    [
        "build.zig",
        "include/jabr.h",
        "src/capi.zig",
        "src/jabr.zig",
    ]
    .iter()
    .all(|rel| dir.join(rel).is_file())
}

fn lib_usable(native: &Path, lib: &Path, marker: &Path, spec: &str) -> bool {
    let meta = match fs::metadata(lib) {
        Ok(m) => m,
        Err(_) => return false,
    };
    // Always checked, also with JABR_TYPES unset (spec is then every type): another
    // binding may have built a library without types this one uses, and such a
    // library is then rebuilt.
    let covered = fs::read_to_string(marker)
        .ok()
        .and_then(|s| built_types_from(&s))
        .is_some_and(|built| covers_types(&built, spec));
    if !covered {
        return false;
    }
    // The stamp written after this script's own builds also counts: Zig keeps
    // a cached library's old mtime when sources were touched but not changed.
    let stamp = fs::metadata(build_stamp(marker))
        .and_then(|m| m.modified())
        .ok();
    match meta.modified() {
        Ok(t) => t.max(stamp.unwrap_or(t)) >= newest_source_mtime(native),
        Err(_) => false,
    }
}

/// Written after a successful build (next to the types record).
fn build_stamp(marker: &Path) -> PathBuf {
    marker.with_file_name("libjabr.rust-stamp")
}

/// The Zig target and default CPU for a Rust target triple, or None when no
/// mapping is known (the caller then asks for JABR_ZIG_TARGET).
fn zig_target(target: &str) -> Option<(String, Option<&'static str>)> {
    // Rust triples are arch-vendor-os[-env], except Android's arch-linux-env.
    // WASM targets never get here (main rejects them: no dynamic loading).
    let parts: Vec<&str> = target.split('-').collect();
    let (arch, os, env_part) = match parts.as_slice() {
        [arch, "linux", env @ ("android" | "androideabi")] => (*arch, "linux", Some(*env)),
        [arch, _vendor, os] => (*arch, *os, None),
        [arch, _vendor, os, env] => (*arch, *os, Some(*env)),
        _ => return None,
    };
    // FreeBSD's ARM targets (armv6/armv7-unknown-freebsd) name no ABI but
    // are hard-float, as is Zig's default ABI for arm-freebsd.
    let hard_float = matches!(env_part, Some("gnueabihf" | "musleabihf"))
        || (env_part.is_none() && os == "freebsd");
    // Rust's arm-linux-androideabi is ARMv5TE (Android armeabi).
    let android_armeabi = env_part == Some("androideabi");
    // An unknown arch, OS or ABI gives None, so the caller asks for
    // JABR_ZIG_TARGET instead of passing Zig a name it rejects (or dropping
    // an ABI and building for the wrong one). Zig's default CPU for 32-bit
    // x86 is pentium4 and for arm ARMv7-A, so older sub-architectures name
    // the CPU Rust targets; otherwise the library would use instructions
    // those CPUs lack.
    let (zig_arch, cpu) = match arch {
        "x86_64" => ("x86_64", None),
        "aarch64" => ("aarch64", None),
        "arm" if android_armeabi => ("arm", Some("arm926ej_s")),
        "arm" | "armv6" => (
            "arm",
            Some(if hard_float {
                "arm1176jzf_s"
            } else {
                "arm1176jz_s"
            }),
        ),
        "armv5te" => ("arm", Some("arm926ej_s")),
        "armv4t" => ("arm", Some("arm7tdmi")),
        a if a.starts_with("armv7") => ("arm", None),
        a if a.starts_with("thumbv7") => ("thumb", None),
        "riscv64gc" | "riscv64" => ("riscv64", None),
        "i686" => ("x86", None),
        "i586" => ("x86", Some("pentium")),
        "powerpc64le" => ("powerpc64le", None),
        "s390x" => ("s390x", None),
        "loongarch64" => ("loongarch64", None),
        _ => return None,
    };
    let os_part = match os {
        "linux" => "linux",
        "darwin" => "macos",
        "windows" => "windows",
        "freebsd" => "freebsd",
        "netbsd" => "netbsd",
        "openbsd" => "openbsd",
        _ => return None,
    };
    let abi = match env_part {
        None => "",
        Some(
            e @ ("gnu" | "musl" | "msvc" | "gnueabi" | "gnueabihf" | "musleabi" | "musleabihf"
            | "android" | "androideabi"),
        ) => e,
        Some(_) => return None,
    };
    let triple = if abi.is_empty() {
        format!("{zig_arch}-{os_part}")
    } else {
        format!("{zig_arch}-{os_part}-{abi}")
    };
    Some((triple, cpu))
}

/// The `-Dtarget`/`-Dcpu` passed to Zig. JABR_ZIG_TARGET and JABR_ZIG_CPU
/// win (also for a host build); a cross build without them maps the Rust
/// target, and an unmapped one is an error when a build is needed.
struct ZigTarget {
    target: Option<String>,
    cpu: Option<String>,
    unmapped: bool,
    explicit: bool,
}

fn zig_target_args(target: &str, host: &str) -> ZigTarget {
    let explicit_target = env_string("JABR_ZIG_TARGET").filter(|t| !t.trim().is_empty());
    let explicit_cpu = env_string("JABR_ZIG_CPU").filter(|c| !c.trim().is_empty());
    let explicit = explicit_target.is_some() || explicit_cpu.is_some();
    let cross = target != host;
    let mapped = if cross && explicit_target.is_none() {
        zig_target(target)
    } else {
        None
    };
    let unmapped = cross && explicit_target.is_none() && mapped.is_none();
    let target_arg = explicit_target
        .map(|t| t.trim().to_string())
        .or_else(|| mapped.as_ref().map(|(t, _)| t.clone()));
    // A CPU chosen for the mapped target does not apply to an explicit one.
    let cpu = explicit_cpu
        .map(|c| c.trim().to_string())
        .or_else(|| mapped.and_then(|(_, c)| c.map(str::to_string)));
    ZigTarget {
        target: target_arg,
        cpu,
        unmapped,
        explicit,
    }
}

/// `path` without Windows' verbatim prefix: \\?\C:\x becomes C:\x and
/// \\?\UNC\server\share becomes \\server\share.
fn without_verbatim_prefix(path: &Path) -> PathBuf {
    if let Some(s) = path.to_str() {
        if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    path.to_path_buf()
}

/// The Zig release pinned in native/tools/zig-pins.txt: fetch-zig.sh
/// (fetch-zig.ps1 on Windows) reuses the per-user cached copy or downloads
/// it, verified against the pinned SHA-256, and prints its path. `Ok(None)`
/// when JABR_ZIG_DOWNLOAD=0 turns downloading off (`zig` on PATH is used
/// instead). The script's messages go to stderr, which cargo shows when the
/// build fails.
fn pinned_zig(native: &Path) -> Result<Option<PathBuf>, String> {
    let tools = native.join("tools");
    let (script, mut cmd) = if cfg!(windows) {
        let script = tools.join("fetch-zig.ps1");
        // By its full path: a bare `powershell` is also looked up in the
        // current directory, which may hold a planted one.
        let root = env::var_os("SystemRoot")
            .or_else(|| env::var_os("windir"))
            .ok_or("SystemRoot is not set, so PowerShell (which runs fetch-zig.ps1) cannot be found; set JABR_ZIG to a Zig 0.17+ binary")?;
        let mut cmd = Command::new(
            PathBuf::from(root).join(r"System32\WindowsPowerShell\v1.0\powershell.exe"),
        );
        cmd.args([
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
        ]);
        // native/ is canonicalized, which on Windows gives a verbatim
        // \\?\C:\... path that Windows PowerShell 5.1 may not accept for -File.
        cmd.arg(without_verbatim_prefix(&script));
        (script, cmd)
    } else {
        let script = tools.join("fetch-zig.sh");
        // /bin/sh, not `sh` looked up on a PATH that may hold "." or an
        // empty entry.
        let mut cmd = Command::new("/bin/sh");
        cmd.arg(&script);
        (script, cmd)
    };
    if !script.is_file() {
        return Err(format!(
            "{}, which provides the pinned Zig, is missing; set JABR_ZIG to a Zig 0.17+ binary",
            script.display()
        ));
    }
    cmd.stderr(std::process::Stdio::inherit());
    let out = cmd
        .output()
        .map_err(|e| format!("could not run {}: {e}", script.display()))?;
    if out.status.code() == Some(3) {
        return Ok(None);
    }
    // The last nonblank line, as raw bytes on Unix: a path need not be UTF-8.
    let line = out
        .stdout
        .split(|b| *b == b'\n')
        .map(|l| {
            // trim_ascii is newer than the crate's rust-version.
            let start = l.iter().position(|b| !b.is_ascii_whitespace());
            let end = l.iter().rposition(|b| !b.is_ascii_whitespace());
            match (start, end) {
                (Some(a), Some(b)) => &l[a..=b],
                _ => &l[..0],
            }
        })
        .rfind(|l| !l.is_empty())
        .unwrap_or(&[]);
    if !out.status.success() || line.is_empty() {
        return Err(
            "getting the pinned Zig failed (see the fetch-zig messages above); set JABR_ZIG to an installed Zig 0.17+, or JABR_ZIG_DOWNLOAD=0 to use `zig` on PATH"
                .to_string(),
        );
    }
    #[cfg(unix)]
    let path = PathBuf::from(<OsStr as std::os::unix::ffi::OsStrExt>::from_bytes(line));
    #[cfg(not(unix))]
    let path = PathBuf::from(String::from_utf8_lossy(line).into_owned());
    // fetch-zig always prints an absolute path to a file; anything else is
    // not run (Zig runs inside native/, where a relative path names another
    // file).
    if !path.is_absolute() || !path.is_file() {
        return Err(format!(
            "{} printed {:?}, which is not an absolute path to a file",
            script.display(),
            path
        ));
    }
    Ok(Some(path))
}

/// A bare command name looked up in the absolute PATH entries only (on
/// Windows with .exe/.com appended unless it already has a runnable
/// extension). Command::new
/// would also take an empty or relative entry relative to the current
/// directory, and on Windows search the build script's own directory and the
/// system directories.
fn path_lookup(name: &OsStr) -> Option<PathBuf> {
    let path = env::var_os("PATH")?;
    // On Windows a versioned name such as zig-0.17 still means
    // zig-0.17.exe: only a runnable extension is taken as given.
    let runnable = Path::new(name)
        .extension()
        .and_then(OsStr::to_str)
        .is_some_and(|e| ["exe", "com", "bat", "cmd"].contains(&e.to_ascii_lowercase().as_str()));
    let exts: &[&str] = if cfg!(windows) && !runnable {
        &[".exe", ".com"]
    } else {
        &[""]
    };
    // split_paths drops the quotes around an entry such as
    // "C:\Program Files\zig".
    for dir in env::split_paths(&path) {
        if !dir.is_absolute() {
            continue;
        }
        for ext in exts {
            let mut file = name.to_os_string();
            file.push(ext);
            let p = dir.join(&file);
            if p.is_file() && is_executable(&p) {
                return Some(p);
            }
        }
    }
    None
}

#[cfg(unix)]
fn is_executable(p: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    fs::metadata(p)
        .map(|m| m.permissions().mode() & 0o111 != 0)
        .unwrap_or(false)
}

#[cfg(not(unix))]
fn is_executable(_: &Path) -> bool {
    true
}

/// Jabr's cross-process build lock for a Zig install prefix, held (until
/// dropped) around the freshness check and the build. Every binding takes the
/// same lock: an exclusive lock on byte 0 of `<prefix>/.jabr-build.lock`, a
/// POSIX record lock (lockf, i.e. fcntl; never flock, which Linux keeps apart
/// from the fcntl locks Java can take) or LockFileEx on Windows. The file is
/// never deleted, and the OS releases the lock when its holder exits.
struct BuildLock(#[allow(dead_code)] fs::File);

impl BuildLock {
    fn acquire(prefix: &Path) -> BuildLock {
        let path = prefix.join(".jabr-build.lock");
        let file = fs::create_dir_all(prefix)
            .and_then(|()| {
                let mut options = fs::OpenOptions::new();
                options.read(true).write(true).create(true).truncate(false);
                // Never readable by other users: a read-only descriptor is
                // enough to hold an fcntl read lock, and so to stall every
                // build here forever.
                #[cfg(unix)]
                std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o660);
                options.open(&path)
            })
            .unwrap_or_else(|e| panic!("cannot open the build lock {}: {e}", path.display()));
        let locked = lock_first_byte(&file, false).and_then(|got| {
            if got {
                return Ok(());
            }
            // Cargo shows a build script's stderr only when it fails; the
            // wait also shows as "Building" with this crate pending.
            eprintln!("jabr: waiting for another build in {}", prefix.display());
            lock_first_byte(&file, true).map(|_| ())
        });
        if let Err(e) = locked {
            panic!("cannot lock {}: {e}", path.display());
        }
        BuildLock(file)
    }
}

// off_t: 32 bits on 32-bit glibc and bionic (without _FILE_OFFSET_BITS=64;
// not x32), 64 bits on musl, macOS, the BSDs and every 64-bit platform.
#[cfg(all(
    unix,
    any(target_os = "linux", target_os = "android"),
    target_pointer_width = "32",
    not(target_arch = "x86_64"),
    not(target_env = "musl")
))]
type OffT = i32;
#[cfg(all(
    unix,
    not(all(
        any(target_os = "linux", target_os = "android"),
        target_pointer_width = "32",
        not(target_arch = "x86_64"),
        not(target_env = "musl")
    ))
))]
type OffT = i64;

#[cfg(unix)]
extern "C" {
    fn lockf(fd: std::os::raw::c_int, cmd: std::os::raw::c_int, len: OffT) -> std::os::raw::c_int;
}

/// Locks byte 0 of `file` (the offset of a fresh descriptor) exclusively.
/// Returns false when `wait` is off and another process holds it.
#[cfg(unix)]
fn lock_first_byte(file: &fs::File, wait: bool) -> std::io::Result<bool> {
    use std::os::fd::AsRawFd;
    const F_LOCK: std::os::raw::c_int = 1;
    const F_TLOCK: std::os::raw::c_int = 2;
    loop {
        // SAFETY: a valid descriptor; lockf only locks a byte range of it.
        if unsafe { lockf(file.as_raw_fd(), if wait { F_LOCK } else { F_TLOCK }, 1) } == 0 {
            return Ok(true);
        }
        let err = std::io::Error::last_os_error();
        match err.kind() {
            std::io::ErrorKind::Interrupted => continue,
            // EAGAIN or EACCES: another process holds the lock.
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::PermissionDenied if !wait => {
                return Ok(false)
            }
            _ => return Err(err),
        }
    }
}

#[cfg(windows)]
#[repr(C)]
struct Overlapped {
    internal: usize,
    internal_high: usize,
    offset: u32,
    offset_high: u32,
    event: *mut std::ffi::c_void,
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LockFileEx(
        file: *mut std::ffi::c_void,
        flags: u32,
        reserved: u32,
        bytes_low: u32,
        bytes_high: u32,
        overlapped: *mut Overlapped,
    ) -> i32;
}

/// Locks byte 0 of `file` exclusively with LockFileEx. Returns false when
/// `wait` is off and another process holds it.
#[cfg(windows)]
fn lock_first_byte(file: &fs::File, wait: bool) -> std::io::Result<bool> {
    use std::os::windows::io::AsRawHandle;
    const LOCKFILE_FAIL_IMMEDIATELY: u32 = 0x1;
    const LOCKFILE_EXCLUSIVE_LOCK: u32 = 0x2;
    const ERROR_LOCK_VIOLATION: i32 = 33;
    let flags = LOCKFILE_EXCLUSIVE_LOCK | if wait { 0 } else { LOCKFILE_FAIL_IMMEDIATELY };
    let mut ol = Overlapped {
        internal: 0,
        internal_high: 0,
        offset: 0,
        offset_high: 0,
        event: std::ptr::null_mut(),
    };
    // SAFETY: a valid synchronous handle, so the call completes before `ol`
    // goes out of scope.
    if unsafe { LockFileEx(file.as_raw_handle() as _, flags, 0, 1, 0, &mut ol) } != 0 {
        return Ok(true);
    }
    let err = std::io::Error::last_os_error();
    if !wait && err.raw_os_error() == Some(ERROR_LOCK_VIOLATION) {
        return Ok(false);
    }
    Err(err)
}

fn build_lib(
    native: &Path,
    prefix: &Path,
    spec: &str,
    target: &str,
    zig_target: &ZigTarget,
) -> Result<(), String> {
    // Without -Dtarget a cross build would put a host library in the cross
    // prefix, which then fails to link far from the cause. Checked before a
    // Zig is downloaded for a build that cannot run.
    if zig_target.unmapped {
        return Err(format!(
            "no Zig target is known for the Rust target {target}; set JABR_ZIG_TARGET to the Zig target triple (and JABR_ZIG_CPU if needed), or JABR_LIB to a libjabr built for {target}"
        ));
    }
    let requested = env_path("JABR_ZIG");
    // By default the pinned Zig release, so the build uses the Zig version
    // Jabr is tested with; JABR_ZIG_DOWNLOAD=0 uses `zig` on PATH.
    let zig_path = match requested.clone() {
        Some(p) => p,
        None => pinned_zig(native)?.unwrap_or_else(|| PathBuf::from("zig")),
    };
    // Zig runs inside native/, and a build script cannot know the directory
    // cargo was started in (it runs in the crate directory, which for a
    // registry dependency is somewhere in cargo's cache), so a relative path
    // (one with a separator; a bare name is looked up on PATH) cannot be
    // resolved as meant. Checked only here, when Zig is about to run.
    // Problems with an explicit JABR_ZIG panic rather than return Err, so
    // they are never downgraded to "using the existing library".
    if zig_path.is_relative() && zig_path.components().count() > 1 {
        panic!(
            "JABR_ZIG={} is a relative path; give an absolute path or a command name on PATH (cargo runs build scripts in the crate directory, not where it was started)",
            zig_path.display()
        );
    }
    // A bare name is looked up in the absolute PATH entries only (see
    // path_lookup), as in the other bindings.
    let zig_path = if zig_path.components().count() == 1 && !zig_path.is_absolute() {
        match path_lookup(zig_path.as_os_str()) {
            Some(p) => p,
            None if requested.is_some() => panic!(
                "the requested Zig {} (JABR_ZIG) was not found on PATH",
                zig_path.display()
            ),
            None => {
                return Err(format!(
                    "{} was not found on PATH (JABR_ZIG_DOWNLOAD=0 turns off the pinned Zig download); install Zig 0.17+ or set JABR_ZIG, or set JABR_LIB to an existing libjabr library",
                    zig_path.display()
                ))
            }
        }
    } else {
        zig_path
    };
    let zig = zig_path.display().to_string();
    let mut cmd = Command::new(&zig_path);
    cmd.current_dir(native);
    cmd.arg("build").arg("lib").arg(format!("-Dtypes={spec}"));
    cmd.arg("--prefix").arg(prefix);
    if let Some(zt) = zig_target.target.as_ref() {
        cmd.arg(format!("-Dtarget={zt}"));
    }
    if let Some(cpu) = zig_target.cpu.as_ref() {
        cmd.arg(format!("-Dcpu={cpu}"));
    }
    let output = match cmd.output() {
        Ok(o) => o,
        Err(e) if requested.is_some() => {
            panic!("could not run the requested Zig {zig} (JABR_ZIG): {e}")
        }
        Err(e) => {
            return Err(format!(
                "could not run `{zig} build lib -Dtypes={spec}` in {}: {e}. Install Zig 0.17+ or set JABR_ZIG (JABR_ZIG_DOWNLOAD=0 turns off the pinned Zig download), or set JABR_LIB to an existing libjabr library.",
                native.display()
            ))
        }
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let detail = if stderr.trim().is_empty() {
            stdout.trim()
        } else {
            stderr.trim()
        };
        return Err(format!(
            "`{zig} build lib -Dtypes={spec}` failed in {}{}",
            native.display(),
            if detail.is_empty() {
                String::new()
            } else {
                format!(":\n{detail}")
            }
        ));
    }
    Ok(())
}

fn main() {
    for var in [
        "JABR_LIB",
        "JABR_TYPES",
        "JABR_ZIG",
        "JABR_ZIG_DOWNLOAD",
        "JABR_CACHE_DIR",
        "JABR_NATIVE_DIR",
        "JABR_ZIG_TARGET",
        "JABR_ZIG_CPU",
        "JABR_AUTO_BUILD",
        "JABR_REBUILD",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    // Surrounding whitespace is dropped and a blank value counts as unset.
    let native_override = env_path("JABR_NATIVE_DIR");
    let native = native_override
        .clone()
        .unwrap_or_else(|| manifest_dir.join("..").join("native"));
    let native = native.canonicalize().unwrap_or(native);
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_else(|_| enum_os());
    // The crate loads libjabr with dlopen/LoadLibrary at runtime, which WASM
    // targets lack (and Zig builds only a static libjabr for them).
    if env::var("CARGO_CFG_TARGET_FAMILY")
        .map(|f| f.split(',').any(|x| x == "wasm"))
        .unwrap_or(false)
    {
        panic!(
            "the jabr crate loads libjabr dynamically at runtime, which WASM targets do not support; use the TypeScript package's jabr.wasm for WebAssembly"
        );
    }
    let target = env::var("TARGET").unwrap_or_default();
    let host = env::var("HOST").unwrap_or_default();

    // A cross build gets its own install prefix so it never replaces (or is
    // mistaken for) the host library in the shared native/zig-out. An explicit
    // JABR_ZIG_TARGET/JABR_ZIG_CPU is part of the prefix, so changing either
    // builds a new library instead of reusing one built for another target.
    let zig_args = zig_target_args(&target, &host);
    let mut prefix_name = String::new();
    if !target.is_empty() && target != host {
        prefix_name = format!("rust-{target}");
    }
    if zig_args.explicit {
        let spec = format!(
            "{}+{}",
            zig_args.target.as_deref().unwrap_or("native"),
            zig_args.cpu.as_deref().unwrap_or("default")
        );
        let clean: String = spec
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || "-_.+".contains(c) {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        if prefix_name.is_empty() {
            prefix_name = format!("rust-{host}");
        }
        prefix_name = format!("{prefix_name}-zig-{clean}");
    }
    let prefix = if prefix_name.is_empty() {
        native.join("zig-out")
    } else {
        native.join("zig-out").join(prefix_name)
    };
    // Zig installs Windows DLLs in bin/ (import libraries stay in lib/).
    let lib_dir = prefix.join(if target_os == "windows" { "bin" } else { "lib" });
    // Zig records the -Dtypes selection in lib/ on every platform.
    let types_record = prefix.join("lib").join("libjabr.types");

    let explicit = env_path("JABR_LIB");
    let uses_native_tree = explicit.is_none();
    let explicit_types_raw = env_string("JABR_TYPES").unwrap_or_default();
    let explicit_types = !explicit_types_raw.trim().is_empty();
    let requested = normalize_types(explicit_types_raw.trim()).expect("invalid JABR_TYPES");
    if explicit.is_none() {
        // The native sources matter only when the native tree is used; an
        // explicit JABR_LIB is tracked below instead.
        for rel in ["build.zig", "include/jabr.h", "src"] {
            let p = native.join(rel);
            if p.exists() {
                println!("cargo:rerun-if-changed={}", p.display());
            }
        }
    }
    let lib = if let Some(explicit) = explicit {
        let p = explicit.clone();
        // Rerun when the given library (or directory) is replaced.
        println!("cargo:rerun-if-changed={}", p.display());
        if p.is_dir() {
            find_lib_in_dir(&p, &target_os).unwrap_or_else(|| {
                panic!("JABR_LIB={explicit:?} does not contain libjabr for {target_os}")
            })
        } else if p.is_file() {
            p
        } else {
            panic!("JABR_LIB={explicit:?} does not exist")
        }
    } else {
        // Read only here: an explicit JABR_LIB is used as is, so the build
        // settings (and typos in them) do not apply to it.
        let auto_build = env_flag("JABR_AUTO_BUILD", true);
        let force_rebuild = env_flag("JABR_REBUILD", false);
        // An explicit override is never silently replaced by an existing library.
        if let Some(dir) = native_override.as_ref() {
            if !is_native_dir(&native) {
                panic!(
                    "JABR_NATIVE_DIR={dir:?} is not Jabr's native/ directory (it needs build.zig, include/jabr.h, src/capi.zig and src/jabr.zig)"
                );
            }
        }
        let built = find_lib_in_dir(&lib_dir, &target_os);
        let mut needs_build = built.is_none();
        if auto_build && !needs_build {
            let existing = built.as_ref().unwrap();
            if force_rebuild || !lib_usable(&native, existing, &types_record, &requested) {
                needs_build = true;
            }
        }
        if auto_build && needs_build {
            if !is_native_dir(&native) {
                // A needed rebuild that cannot run is an error, never a reason
                // to link the existing, older library; JABR_AUTO_BUILD=0 uses
                // it as is.
                if let Some(existing) = built.as_ref() {
                    panic!(
                        "{} needs rebuilding, but {} is not Jabr's native/ directory (set JABR_AUTO_BUILD=0 to use the existing library as is)",
                        existing.display(),
                        native.display()
                    );
                } else {
                    panic!(
                        "could not find libjabr or {}/build.zig; build `zig build lib` in Jabr's native/ directory and set JABR_LIB, or set JABR_NATIVE_DIR",
                        native.display()
                    )
                }
            } else {
                // Another process may be building into this prefix now: wait
                // for it, then decide again with the library and types record
                // as they are now (it may have built what is needed).
                let _lock = BuildLock::acquire(&prefix);
                let built = find_lib_in_dir(&lib_dir, &target_os);
                if let Some(existing) = built
                    .as_ref()
                    .filter(|l| !force_rebuild && lib_usable(&native, l, &types_record, &requested))
                {
                    existing.clone()
                } else {
                    // Written now and renamed over the stamp only after a
                    // successful build, so the stamp is dated to the build start
                    // (a source saved during the build still triggers the next
                    // one). The contents change every time, so the mtime does too.
                    let stamp_tmp = build_stamp(&types_record).with_extension("rust-stamp.tmp");
                    let _ = fs::create_dir_all(prefix.join("lib"));
                    let started = SystemTime::now()
                        .duration_since(SystemTime::UNIX_EPOCH)
                        .map(|d| d.as_nanos())
                        .unwrap_or(0);
                    let _ = fs::write(&stamp_tmp, started.to_string());
                    // Keep every type the existing library exports, so a rebuild
                    // never drops types another binding sharing native/ relies on.
                    let build_spec = built
                        .as_ref()
                        .and(built_types(&types_record))
                        .and_then(|b| normalize_types(&format!("{b},{requested}")).ok())
                        .unwrap_or_else(|| requested.clone());
                    match build_lib(&native, &prefix, &build_spec, &target, &zig_args) {
                        Ok(()) => {
                            let lib = find_lib_in_dir(&lib_dir, &target_os).unwrap_or_else(|| {
                                panic!(
                                    "zig build lib succeeded but did not produce libjabr in {}",
                                    lib_dir.display()
                                )
                            });
                            // Zig keeps a cached library's old mtime when sources
                            // were touched but not changed; record the build (see
                            // lib_usable).
                            let _ = fs::rename(&stamp_tmp, build_stamp(&types_record));
                            lib
                        }
                        Err(e) => {
                            let _ = fs::remove_file(&stamp_tmp);
                            // A needed rebuild that fails is an error, never a
                            // reason to link the existing, older library.
                            if let Some(existing) = built.as_ref() {
                                panic!(
                                "rebuilding {} failed (set JABR_AUTO_BUILD=0 to use the existing library as is): {e}",
                                existing.display()
                            );
                            } else {
                                panic!("{e}");
                            }
                        }
                    }
                }
            }
        } else if let Some(existing) = built {
            // Also when automatic builds are off: a library lacking a type
            // that JABR_TYPES explicitly requests is reported at build time.
            require_types(
                &existing,
                &types_record,
                &requested,
                explicit_types,
                if auto_build {
                    "the existing library is up to date, so it was not rebuilt"
                } else {
                    "automatic builds are disabled (JABR_AUTO_BUILD=0)"
                },
            );
            existing
        } else {
            panic!(
                "libjabr was not found in {}; build `zig build lib` in Jabr's native/ directory, set JABR_LIB, or enable JABR_AUTO_BUILD",
                lib_dir.display()
            );
        }
    };
    // A manual `zig build lib` changes the record (and the library). Watch it
    // once it exists, including when this script's own build just wrote it,
    // and only when it is used: Cargo treats a missing path as changed.
    if uses_native_tree && types_record.is_file() {
        println!("cargo:rerun-if-changed={}", types_record.display());
    }
    let lib = lib.canonicalize().unwrap_or(lib);
    // cargo:rustc-env carries UTF-8 only: a lossy path would make the runtime
    // look for a file that does not exist.
    let lib_str = lib.to_str().unwrap_or_else(|| {
        panic!(
            "the libjabr path {lib:?} is not valid UTF-8, so it cannot be recorded for the \
             runtime; move the library (or native/ tree) to a UTF-8 path"
        )
    });
    println!("cargo:rustc-env=JABR_DEFAULT_LIB={lib_str}");
    match target_os.as_str() {
        // OpenBSD, NetBSD and DragonFly have dlopen in libc and no libdl.
        "linux" | "freebsd" | "android" => {
            println!("cargo:rustc-link-lib=dylib=dl");
        }
        "windows" => {
            println!("cargo:rustc-link-lib=dylib=kernel32");
        }
        _ => {}
    }
}

fn enum_os() -> String {
    if cfg!(target_os = "windows") {
        "windows".into()
    } else if cfg!(target_os = "macos") {
        "macos".into()
    } else {
        "linux".into()
    }
}
