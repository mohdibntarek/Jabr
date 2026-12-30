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
    for part in raw.split(',') {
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

fn env_flag(name: &str, default: bool) -> bool {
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
                default
            }
        }
        Err(_) => default,
    }
}

fn lib_usable(native: &Path, lib: &Path, spec: &str, explicit_types: bool) -> bool {
    let meta = match fs::metadata(lib) {
        Ok(m) => m,
        Err(_) => return false,
    };
    if explicit_types {
        let marker = lib.with_file_name(".jabr-types");
        match fs::read_to_string(&marker) {
            Ok(s) if s.trim() == spec => {}
            _ => return false,
        }
    }
    match meta.modified() {
        Ok(t) => t >= newest_source_mtime(native),
        Err(_) => false,
    }
}

fn zig_target(target: &str) -> Option<String> {
    if let Ok(t) = env::var("JABR_ZIG_TARGET") {
        if !t.trim().is_empty() {
            return Some(t.trim().to_string());
        }
    }
    let mut parts = target.split('-');
    let arch = parts.next()?;
    let _vendor = parts.next()?;
    let os = parts.next()?;
    let env_part = parts.next();
    let zig_arch = match arch {
        "x86_64" => "x86_64",
        "aarch64" => "aarch64",
        "arm" => "arm",
        "riscv64gc" | "riscv64" => "riscv64",
        "wasm32" => "wasm32",
        "i686" => "x86",
        other => other,
    };
    let os_part = match os {
        "linux" => "linux",
        "darwin" => "macos",
        "windows" => "windows",
        "freebsd" => "freebsd",
        other => other,
    };
    let abi = match env_part {
        Some("gnu") => "gnu",
        Some("musl") => "musl",
        Some("msvc") => "msvc",
        Some("gnueabihf") => "gnueabihf",
        _ => "",
    };
    if abi.is_empty() {
        Some(format!("{zig_arch}-{os_part}"))
    } else {
        Some(format!("{zig_arch}-{os_part}-{abi}"))
    }
}

fn build_lib(native: &Path, spec: &str, target: &str, host: &str) -> Result<(), String> {
    let zig = env::var("JABR_ZIG").unwrap_or_else(|_| "zig".to_string());
    let mut cmd = Command::new(&zig);
    cmd.current_dir(native);
    cmd.arg("build").arg("lib").arg(format!("-Dtypes={spec}"));
    if target != host {
        if let Some(zt) = zig_target(target) {
            cmd.arg(format!("-Dtarget={zt}"));
        }
    }
    let output = match cmd.output() {
        Ok(o) => o,
        Err(e) => {
            return Err(format!(
                "could not run `{zig} build lib -Dtypes={spec}` in {}: {e}. Install Zig 0.17+ or set JABR_ZIG, or set JABR_LIB to an existing libjabr library.",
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
        "JABR_NATIVE_DIR",
        "JABR_ZIG_TARGET",
        "JABR_AUTO_BUILD",
        "JABR_REBUILD",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let native = env::var("JABR_NATIVE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| manifest_dir.join("..").join("native"));
    let native = native.canonicalize().unwrap_or(native);
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_else(|_| enum_os());
    let target = env::var("TARGET").unwrap_or_default();
    let host = env::var("HOST").unwrap_or_default();

    for rel in ["build.zig", "include/jabr.h", "src"] {
        let p = native.join(rel);
        if p.exists() {
            println!("cargo:rerun-if-changed={}", p.display());
        }
    }

    let explicit = env::var("JABR_LIB").ok().filter(|s| !s.trim().is_empty());
    let explicit_set = explicit.is_some();
    let explicit_types_raw = env::var("JABR_TYPES").unwrap_or_default();
    let explicit_types = !explicit_types_raw.trim().is_empty();
    let requested = normalize_types(explicit_types_raw.trim())
        .expect("invalid JABR_TYPES");
    let auto_build = env_flag("JABR_AUTO_BUILD", true);
    let force_rebuild = env_flag("JABR_REBUILD", false);
    let mut ran_build = false;
    let lib = if let Some(explicit) = explicit {
        let p = PathBuf::from(&explicit);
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
        let built = find_lib_in_dir(&native.join("zig-out").join("lib"), &target_os);
        let mut needs_build = built.is_none();
        if auto_build && !needs_build {
            let existing = built.as_ref().unwrap();
            if force_rebuild || !lib_usable(&native, existing, &requested, explicit_types) {
                needs_build = true;
            }
        }
        if auto_build && needs_build {
            if !native.join("build.zig").is_file() {
                if let Some(existing) = built.as_ref() {
                    println!("cargo:warning=Jabr: cannot rebuild libjabr: {}/build.zig is missing; using existing library", native.display());
                    existing.clone()
                } else {
                    panic!(
                        "could not find libjabr or {}/build.zig; build `zig build lib` in Jabr's native/ directory and set JABR_LIB, or set JABR_NATIVE_DIR",
                        native.display()
                    )
                }
            } else {
                match build_lib(&native, &requested, &target, &host) {
                    Ok(()) => {
                        ran_build = true;
                        find_lib_in_dir(&native.join("zig-out").join("lib"), &target_os)
                            .unwrap_or_else(|| {
                                panic!(
                                    "zig build lib succeeded but did not produce libjabr in {}/zig-out/lib",
                                    native.display()
                                )
                            })
                    }
                    Err(e) => {
                        if let Some(existing) = built.as_ref() {
                            println!("cargo:warning=Jabr: using existing libjabr without rebuilding ({e})");
                            existing.clone()
                        } else {
                            panic!("{e}");
                        }
                    }
                }
            }
        } else if let Some(existing) = built {
            existing
        } else {
            panic!(
                "libjabr was not found in {}/zig-out/lib; build `zig build lib` in Jabr's native/ directory, set JABR_LIB, or enable JABR_AUTO_BUILD",
                native.display()
            );
        }
    };
    let lib = lib.canonicalize().unwrap_or(lib);
    if ran_build && !explicit_set {
        let marker = lib.with_file_name(".jabr-types");
        let _ = fs::write(marker, &requested);
    }
    println!("cargo:rustc-env=JABR_DEFAULT_LIB={}", lib.display());
    match target_os.as_str() {
        "linux" | "freebsd" | "openbsd" | "netbsd" | "dragonfly" | "android" => {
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
