#!/usr/bin/env python3
"""Locate/build libjabr with Zig and run a Mojo file against it."""

import contextlib
import errno
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ALL_TAGS = ["f16", "f32", "f64", "f80", "f128", "c16", "c32", "c64", "c80", "c128"]
ROOT = Path(__file__).resolve().parents[1]


def normalize_types(raw):
    raw = (raw or "all").strip()
    if not raw:
        raw = "all"
    out = []
    # Tags are separated by commas or whitespace, as in the types record.
    for part in re.split(r"[,\s]+", raw):
        s = part.strip().lower()
        if not s:
            continue
        if s in ("all", "*"):
            for t in ALL_TAGS:
                if t not in out:
                    out.append(t)
        elif s not in ALL_TAGS:
            raise SystemExit(f"unknown scalar type {s!r} in JABR_TYPES")
        elif s not in out:
            out.append(s)
    if not out:
        raise SystemExit("JABR_TYPES must list at least one scalar type")
    return ",".join(out)


def flag(name, default):
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    # A typo such as "flase" is an error rather than silently ignored.
    raise SystemExit(
        f"{name}={raw!r} is not a boolean (use 1/true/yes/on or 0/false/no/off)"
    )


def lib_names():
    if sys.platform == "darwin":
        # Mojo links with -ljabr, which ld64 resolves to .dylib, never .so.
        return ["libjabr.dylib"]
    if os.name == "nt":
        return ["jabr.dll", "libjabr.dll"]
    return ["libjabr.so"]


def find_lib(directory):
    for name in lib_names():
        p = directory / name
        if p.is_file():
            return p
    return None


def powershell():
    """Windows PowerShell by its full path: a bare ``powershell`` would also
    be looked up in the current directory, which may hold a planted one."""
    root = os.environ.get("SystemRoot") or os.environ.get("windir")
    if not root:
        raise SystemExit(
            "SystemRoot is not set, so PowerShell (which runs fetch-zig.ps1) "
            "cannot be found; set JABR_ZIG to a Zig 0.17+ binary"
        )
    return os.path.join(root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe")


def pinned_zig(native):
    """The Zig release pinned in native/tools/zig-pins.txt: fetch-zig.sh
    (fetch-zig.ps1 on Windows) reuses the per-user cached copy or downloads
    it, verified against the pinned SHA-256. None when JABR_ZIG_DOWNLOAD=0
    turns downloading off (zig on PATH is used instead). The script's
    messages go straight to stderr."""
    tools = Path(native) / "tools"
    if sys.platform.startswith("win"):
        script = tools / "fetch-zig.ps1"
        cmd = [powershell(), "-NoProfile", "-NonInteractive"]
        cmd += ["-ExecutionPolicy", "Bypass", "-File", str(script)]
    else:
        script = tools / "fetch-zig.sh"
        # /bin/sh, not `sh` looked up on a PATH that may hold "." or an
        # empty entry (the current directory).
        cmd = ["/bin/sh", str(script)]
    if not script.is_file():
        raise SystemExit(
            f"{script}, which provides the pinned Zig, is missing; set JABR_ZIG "
            "to a Zig 0.17+ binary"
        )
    try:
        # No stdin: Windows PowerShell can wait forever on an inherited one
        # that stays open (a pipe from the parent process).
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    except OSError as exc:
        raise SystemExit(f"could not run {script}: {exc}")
    if proc.returncode == 3:
        return None
    # fetch-zig.ps1 writes UTF-8; fetch-zig.sh prints the path's raw bytes,
    # which os.fsdecode maps back to the same path even if not valid UTF-8.
    out = proc.stdout
    out = out.decode("utf-8") if sys.platform.startswith("win") else os.fsdecode(out)
    lines = out.strip().splitlines()
    if proc.returncode != 0 or not lines:
        raise SystemExit(
            "getting the pinned Zig failed (see the fetch-zig messages above); "
            "set JABR_ZIG to an installed Zig 0.17+, or JABR_ZIG_DOWNLOAD=0 to "
            "use zig on PATH"
        )
    path = lines[-1].strip()
    # fetch-zig always prints an absolute path; anything else is not run
    # (from inside native/).
    if not os.path.isabs(path):
        raise SystemExit(f"{script} printed {path!r}, not an absolute Zig path")
    return path


def path_lookup(name):
    """A bare command name looked up in the absolute PATH entries only: never
    the current directory (which Windows searches first) or a relative PATH
    entry, where a planted zig could hide. On Windows a name without a
    runnable extension also finds .exe/.com."""
    win = sys.platform.startswith("win")
    # A versioned name such as zig-0.17 still means zig-0.17.exe: only a
    # runnable extension is taken as given.
    runnable = os.path.splitext(name)[1].lower() in (".exe", ".com", ".bat", ".cmd")
    exts = (".exe", ".com") if win and not runnable else ("",)
    for entry in (os.environ.get("PATH") or "").split(os.pathsep):
        entry = entry.strip('"') if win else entry
        if not entry or not os.path.isabs(entry):
            continue
        for ext in exts:
            p = os.path.join(entry, name + ext)
            if os.path.isfile(p) and os.access(p, os.X_OK):
                return p
    return None


def try_lock(fd, blocking):
    """Lock byte 0 of fd exclusively; False if it is busy (non-blocking)."""
    if sys.platform.startswith("win"):
        import msvcrt

        # LockFileEx on byte 0. msvcrt.locking cannot wait forever, so a
        # blocking lock retries a non-blocking one.
        while True:
            os.lseek(fd, 0, os.SEEK_SET)
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                return True
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EDEADLK):
                    raise
            if not blocking:
                return False
            time.sleep(0.1)
    import fcntl

    # A POSIX record lock (fcntl F_SETLK/F_SETLKW) on byte 0, never flock():
    # Java can take only fcntl locks, and Linux keeps the two kinds apart.
    try:
        fcntl.lockf(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB), 1, 0)
        return True
    except OSError as exc:
        if blocking or exc.errno not in (errno.EACCES, errno.EAGAIN):
            raise
        return False


@contextlib.contextmanager
def build_lock(prefix):
    """Jabr's cross-process build lock for the Zig install prefix, which every
    binding takes around its freshness check and build (see the Python
    package's jabr/_build.py): byte 0 of <prefix>/.jabr-build.lock. The file
    is never deleted; the OS releases the lock when its holder exits."""
    path = prefix / ".jabr-build.lock"
    try:
        prefix.mkdir(parents=True, exist_ok=True)
        # Never readable by other users: a read-only descriptor is enough to
        # hold an fcntl read lock, and so to stall every build here forever.
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o660)
    except OSError as exc:
        raise SystemExit(f"cannot open the build lock {path}: {exc}")
    try:
        try:
            if not try_lock(fd, blocking=False):
                print(f"jabr: waiting for another build in {prefix}", file=sys.stderr)
                try_lock(fd, blocking=True)
        except OSError as exc:
            raise SystemExit(f"cannot lock {path}: {exc}")
        yield
    finally:
        os.close(fd)


def resolve_library():
    explicit = os.environ.get("JABR_LIB", "").strip()
    if explicit:
        # Not resolved: a symlink named libjabr.so must stay that name, since
        # Mojo links -L<its dir> -ljabr.
        p = Path(explicit).expanduser().absolute()
        if p.is_dir():
            found = find_lib(p)
            if found is None:
                raise SystemExit(f"JABR_LIB={explicit} does not contain libjabr")
            return found
        if p.is_file():
            # Mojo links with -L<dir> -ljabr, which picks the file by its
            # standard name; any other name would link a different library.
            if p.name not in lib_names():
                raise SystemExit(
                    f"JABR_LIB={explicit} must be named {' or '.join(lib_names())} "
                    "(Mojo links libjabr by name); point JABR_LIB at its directory "
                    "or rename it"
                )
            return p
        raise SystemExit(f"JABR_LIB={explicit} does not exist")

    native = (
        # A blank JABR_NATIVE_DIR counts as unset, as in the other loaders.
        Path(os.environ.get("JABR_NATIVE_DIR", "").strip() or ROOT / "native")
        .expanduser()
        .resolve()
    )
    if not all(
        (native / rel).is_file()
        for rel in ("build.zig", "include/jabr.h", "src/capi.zig", "src/jabr.zig")
    ):
        raise SystemExit(
            "could not locate Jabr's native/ directory; set JABR_NATIVE_DIR, "
            "set JABR_LIB, or run from a Jabr checkout"
        )
    # Zig installs Windows DLLs in zig-out/bin (import libraries stay in lib).
    libdir = native / "zig-out" / ("bin" if sys.platform.startswith("win") else "lib")
    existing = find_lib(libdir)
    raw_types = os.environ.get("JABR_TYPES", "").strip()
    explicit_types = bool(raw_types)
    spec = normalize_types(raw_types)
    # The Mojo bindings call only jabr_f64_*, so f64 is always built (as R adds f64 and c64).
    if "f64" not in spec.split(","):
        spec += ",f64"
    # The types the existing library must export: the explicit request, or
    # f64 alone (another binding may have built it without f64).
    required = spec if explicit_types else "f64"
    need = (
        f"JABR_TYPES={spec}"
        if explicit_types
        else "f64 (the only type the Mojo bindings use)"
    )
    auto_build = flag("JABR_AUTO_BUILD", True)
    force = flag("JABR_REBUILD", False)

    def newest_source():
        paths = [native / "build.zig", native / "include" / "jabr.h"]
        src = native / "src"
        if src.is_dir():
            paths.extend(src.rglob("*.zig"))
        return max((p.stat().st_mtime for p in paths if p.is_file()), default=0.0)

    def built_types():
        # Zig's types record (always in zig-out/lib; the raw -Dtypes string),
        # read like capi.zig: tags separated by commas or whitespace, and an
        # empty record meaning every type. Unreadable or invalid: no types.
        try:
            text = (native / "zig-out" / "lib" / "libjabr.types").read_text()
            tags = ",".join(re.split(r"[,\s]+", text.strip()))
            return set(normalize_types(tags).split(","))
        except (OSError, SystemExit, ValueError):
            return set()

    def missing_types():
        return sorted(set(required.split(",")) - built_types())

    def usable(lib):
        if lib is None:
            return False
        if force:
            return False
        # Extra types are fine: only a missing one forces a rebuild, so
        # bindings that request different sets never rebuild in turn.
        if missing_types():
            return False
        return lib.stat().st_mtime >= newest_source()

    def rebuild_failed(why):
        # A needed rebuild that fails is an error, never a reason to run the
        # existing, older library; JABR_AUTO_BUILD=0 uses it as is.
        raise SystemExit(
            f"rebuilding {existing} failed (set JABR_AUTO_BUILD=0 to use the "
            f"existing library as is): {why}"
        )

    def build(existing):
        # Builds under the lock; returns the new library.
        requested_zig = os.environ.get("JABR_ZIG", "").strip()
        if requested_zig:
            zig = requested_zig
        else:
            # The pinned Zig release, so the build uses the Zig version Jabr
            # is tested with; JABR_ZIG_DOWNLOAD=0 uses zig on PATH.
            zig = pinned_zig(native) or "zig"
        if os.sep in zig or (os.altsep and os.altsep in zig):
            # Zig runs inside native/, so a relative path is made absolute
            # here first.
            zig = os.path.abspath(zig)
        else:
            found = path_lookup(zig)
            if found is None:
                if requested_zig:
                    raise SystemExit(
                        f"the requested Zig {zig} (JABR_ZIG) was not found on PATH"
                    )
                why = (
                    "JABR_ZIG_DOWNLOAD=0 turns off downloading Zig, and no zig "
                    "is on PATH; install Zig 0.17+ or set JABR_ZIG"
                )
                if existing is not None:
                    rebuild_failed(why)
                raise SystemExit(f"cannot build libjabr: {why}")
            zig = found
        # Keep every type the existing library exports, so a rebuild never
        # drops types another binding sharing native/ relies on.
        built = built_types() if existing is not None else set()
        build_spec = (
            normalize_types(",".join(sorted(built | set(spec.split(",")))))
            if built
            else spec
        )
        start = time.time()
        try:
            proc = subprocess.run(
                [zig, "build", "lib", f"-Dtypes={build_spec}"],
                cwd=native,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        except OSError as exc:
            if requested_zig:
                # The JABR_ZIG setting is what needs fixing.
                raise SystemExit(
                    f"could not run the requested Zig {zig} (JABR_ZIG): {exc}"
                )
            if existing is not None:
                rebuild_failed(f"could not run Zig ({zig}): {exc}")
            raise SystemExit(f"could not run Zig ({zig}): {exc}")
        if proc.returncode != 0:
            if existing is not None:
                rebuild_failed(
                    f"`{zig} build lib -Dtypes={build_spec}` failed (exit {proc.returncode}):\n"
                    f"{proc.stdout.strip()}"
                )
            raise SystemExit(
                f"`{zig} build lib -Dtypes={build_spec}` failed in {native} "
                f"(exit {proc.returncode}):\n{proc.stdout.strip()}"
            )
        existing = find_lib(libdir)
        if existing is None:
            raise SystemExit(f"Zig build did not produce libjabr in {libdir}")
        # Zig keeps a cached library's old mtime when sources were touched but
        # not changed; date the library to the build start (not now), so a source
        # saved during the build still looks newer and triggers the next rebuild.
        try:
            os.utime(existing, (start, start))
        except OSError:
            pass
        return existing

    if auto_build and not usable(existing):
        # Another process may be building into zig-out now: wait for it, then
        # decide again with the library and types record as they are now.
        with build_lock(native / "zig-out"):
            existing = find_lib(libdir)
            if usable(existing):
                return existing
            return build(existing)
    if existing is not None:
        # Also when automatic builds are off: a library lacking a required
        # type is reported before running Mojo. A library with no types
        # record and no JABR_TYPES request is used as is (as in the C++, Go
        # and Rust loaders).
        record = native / "zig-out" / "lib" / "libjabr.types"
        missing = missing_types() if explicit_types or record.is_file() else []
        if missing:
            raise SystemExit(
                f"{existing} was not built for {need} (missing "
                f"{','.join(missing)}); rebuild it with `zig build lib -Dtypes={spec}` "
                "in native/ or enable JABR_AUTO_BUILD"
            )
        return existing
    raise SystemExit(
        f"libjabr was not found in {libdir}; build `zig build lib` in native/, "
        "set JABR_LIB, or enable JABR_AUTO_BUILD"
    )


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python3 mojo/run.py <file.mojo> [args...]")
    script = Path(sys.argv[1]).resolve()
    if not script.is_file():
        raise SystemExit(f"Mojo file not found: {script}")
    lib = resolve_library()
    # Absolute PATH entries only, as for zig: never a "." or empty entry
    # (the current directory), where a planted mojo could hide.
    mojo = os.environ.get("JABR_MOJO") or path_lookup("mojo")
    if not mojo:
        raise SystemExit(
            "Mojo compiler not found in PATH; set JABR_MOJO or install Mojo 1.3+"
        )
    link_name = "jabr"
    cmd = [
        mojo,
        "run",
        "-I",
        str(ROOT / "mojo" / "src"),
        "-Xlinker",
        f"-L{lib.parent}",
        "-Xlinker",
        f"-l{link_name}",
        "-Xlinker",
        "-rpath",
        "-Xlinker",
        str(lib.parent),
        str(script),
        *sys.argv[2:],
    ]
    raise SystemExit(subprocess.call(cmd, env=os.environ.copy()))


if __name__ == "__main__":
    main()
