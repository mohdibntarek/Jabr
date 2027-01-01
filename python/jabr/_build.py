"""Seamless native library building for the Jabr Python package.

Mirrors the Julia package's automatic Zig build workflow: when importing a
source checkout without a prebuilt ``libjabr``, or when explicitly requested,
this module runs ``zig build lib -Dtypes=...`` in the repository's ``native/``
directory.  Zig records the compiled scalar types next to the library in
``zig-out/lib/libjabr.types`` (the record Julia reads too), which decides
whether an existing build matches ``JABR_TYPES``.

Environment variables
---------------------
``JABR_ZIG``       Zig executable (default: the Zig release pinned in
                   ``native/tools/zig-pins.txt``, downloaded once into the
                   user cache and verified against its SHA-256).
``JABR_ZIG_DOWNLOAD`` Set to ``0`` to use ``zig`` on PATH instead of the
                   pinned download.
``JABR_TYPES``     Comma-separated scalar tags or ``all`` (default: ``all``,
                   every scalar type exported by the Zig C ABI).
``JABR_LIB``       Explicit prebuilt shared library path (disables auto-build).
``JABR_AUTO_BUILD`` Set to ``0``/``false`` to disable automatic compilation.
``JABR_REBUILD``   Set to ``1``/``true`` to force a rebuild when importing from
                   a source checkout.
``JABR_NATIVE_DIR`` Override the ``native/`` directory location (used as
                   given; the automatically found tree must pass
                   :func:`require_trusted`).
"""

from __future__ import annotations

import contextlib
import errno
import os
import re
import stat
import subprocess
import threading
import time
import sys
from pathlib import Path

TYPE_TAGS = (
    "f16",
    "f32",
    "f64",
    "f80",
    "f128",
    "c16",
    "c32",
    "c64",
    "c80",
    "c128",
)
DEFAULT_TYPES = "all"


def lib_filenames():
    """Candidate shared-library filenames for this platform."""
    if sys.platform.startswith("win"):
        return ("jabr.dll", "libjabr.dll")
    if sys.platform == "darwin":
        return ("libjabr.dylib", "libjabr.so")
    return ("libjabr.so",)


def normalize_types(types=None):
    """Validate and join a scalar type selection (tags or ``'all'``)."""
    if types is None:
        types = (os.environ.get("JABR_TYPES") or "").strip() or DEFAULT_TYPES
    if isinstance(types, str):
        # Tags are separated by commas or whitespace, as in the types record.
        raw = re.split(r"[,\s]+", types)
    else:
        raw = list(types)
    out = []
    for item in raw:
        s = str(item).strip().lower()
        if not s:
            continue
        if s in ("all", "*"):
            for tag in TYPE_TAGS:
                if tag not in out:
                    out.append(tag)
            continue
        if s not in TYPE_TAGS:
            raise ValueError(
                f"unknown scalar type {s!r}; valid tags are "
                f"{', '.join(TYPE_TAGS)} or 'all'"
            )
        if s not in out:
            out.append(s)
    if not out:
        raise ValueError(
            f"at least one scalar type is required ({', '.join(TYPE_TAGS)} or 'all')"
        )
    return ",".join(out)


def is_native_dir(path):
    """Whether ``path`` is Jabr's Zig source directory (not just any Zig project).

    Automatic builds run ``zig build`` there, which executes ``build.zig``, so
    an unrelated ``native/build.zig`` must never be picked up.
    """
    p = Path(path)
    return all(
        (p / rel).is_file()
        for rel in ("build.zig", "include/jabr.h", "src/capi.zig", "src/jabr.zig")
    )


def find_native_dir():
    """Locate the repository's ``native/`` directory, if available."""
    # A blank value counts as unset, as in the other loaders.
    env = (os.environ.get("JABR_NATIVE_DIR") or "").strip()
    if env:
        p = Path(env).expanduser()
        if is_native_dir(p):
            return p
        # An explicit override is never silently replaced by another tree.
        raise RuntimeError(
            f"JABR_NATIVE_DIR={env!r} is not Jabr's native/ directory "
            "(it needs build.zig, include/jabr.h, src/capi.zig and src/jabr.zig)"
        )
    # Source checkout: exactly python/jabr/_build.py -> repo/native. Neither
    # the working directory nor an arbitrary ancestor (an install under /tmp
    # would find /tmp/native): whoever controls them could plant a native/
    # tree whose library would be loaded, or whose build.zig `zig build` runs.
    # An installed copy (site-packages/jabr) does not qualify.
    here = Path(__file__).resolve()
    if here.parents[0].name != "jabr" or here.parents[1].name != "python":
        return None
    p = here.parents[2] / "native"
    # A directory's name alone proves nothing: /tmp/x/python/jabr next to a
    # planted /tmp/x/native must not run that tree's build.zig or load its
    # library. Never another tree instead: an untrusted one is an error.
    return require_trusted(p) if is_native_dir(p) else None


def _overflow_uid():
    """The overflow uid inside a user namespace (anything but the identity
    map), which owners outside it show as; None outside one."""
    try:
        lines = Path("/proc/self/uid_map").read_text().splitlines()
    except OSError:
        return None
    if len(lines) == 1 and lines[0].split()[:3] == ["0", "0", "4294967295"]:
        return None
    try:
        uid = int(Path("/proc/sys/kernel/overflowuid").read_text().strip())
    except (OSError, ValueError):
        return 65534
    return uid if uid >= 0 else 65534


def _private_group(gid):
    """Whether ``gid`` is this user's private group (named after the user),
    which a umask of 002 (the default for such groups on Debian and Ubuntu)
    makes group-writable."""
    import grp
    import pwd

    try:
        return grp.getgrgid(gid).gr_name == pwd.getpwuid(os.geteuid()).pw_name
    except (KeyError, OSError):
        return False


def _untrusted_dir(path, ancestor, overflow):
    """Why ``path`` is not trusted, or None (the rules of the other bindings:
    cpp/include/jabr/detail/abi.hpp untrusted_path, native/tools/fetch-zig.sh).

    Owned by this user or root and not writable by other users or by a group
    other than this user's private one; a directory above the tree's parent
    may also be sticky (such as /tmp), or owned by the overflow uid.
    """
    try:
        st = os.stat(path)
    except OSError as exc:
        return f"{path} could not be checked ({exc.strerror or exc})"
    if not stat.S_ISDIR(st.st_mode):
        return f"{path} is not a directory"
    owner_ok = st.st_uid in (os.geteuid(), 0) or (
        ancestor and overflow is not None and st.st_uid == overflow
    )
    if not owner_ok:
        return f"{path} is owned by another user (uid {st.st_uid})"
    if ancestor and st.st_mode & stat.S_ISVTX:
        return None
    if st.st_mode & stat.S_IWOTH:
        return f"other users can write to {path}"
    if st.st_mode & stat.S_IWGRP and not _private_group(st.st_gid):
        return f"its group can write to {path}"
    return None


def require_trusted(native, advice=None):
    """The automatically found ``native`` tree, resolved, if only this user
    (or root) can change it and every directory above it; otherwise raise.

    Callers use the returned path from then on: the path as given may pass
    through links in unchecked directories, which could be repointed after
    the check. An explicit ``JABR_NATIVE_DIR`` is not checked. ``advice``
    replaces the default hint (set JABR_NATIVE_DIR or JABR_LIB) in errors.
    """
    if advice is None:
        advice = (
            "set JABR_NATIVE_DIR to a Jabr native/ directory only you can "
            "write to, or JABR_LIB to a libjabr shared library"
        )
    if sys.platform.startswith("win"):
        # The other bindings check the owner SID and access control list;
        # Python has no such check, so it never trusts a tree on its own.
        raise RuntimeError(
            f"not using the native/ directory {native} automatically: its "
            f"owner and access control list are not checked on Windows; {advice}"
        )
    try:
        real = Path(native).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(
            f"not using the native/ directory {native}: it could not be "
            f"resolved ({exc}); {advice}"
        ) from exc
    overflow = _overflow_uid()
    why = _untrusted_dir(real, False, overflow) or _untrusted_dir(
        real.parent, False, overflow
    )
    for above in list(real.parents)[1:]:
        if why:
            break
        why = _untrusted_dir(above, True, overflow)
    if why:
        raise RuntimeError(
            f"not using the native/ directory {real}: {why}, so someone else "
            f"could replace libjabr or build.zig there; {advice}"
        )
    return real


def native_lib_path(native_dir=None):
    native = Path(native_dir) if native_dir is not None else find_native_dir()
    if native is None:
        return None
    # Zig installs Windows DLLs in zig-out/bin (import libraries stay in lib).
    subdir = "bin" if sys.platform.startswith("win") else "lib"
    return native / "zig-out" / subdir / lib_filenames()[0]


def marker_path(native_dir=None):
    native = Path(native_dir) if native_dir is not None else find_native_dir()
    if native is None:
        return None
    return native / "zig-out" / "lib" / "libjabr.types"


def _build_sources(native_dir):
    paths = [native_dir / "build.zig", native_dir / "include" / "jabr.h"]
    src = native_dir / "src"
    if src.is_dir():
        paths.extend(src.rglob("*.zig"))
    return [p for p in paths if p.is_file()]


def record_types(marker):
    """Scalar types listed in Zig's ``libjabr.types`` record, as a set.

    The record is the raw ``-Dtypes`` string, read the way capi.zig reads it:
    tags separated by commas or whitespace, and an empty record meaning every
    type. Raises OSError/ValueError for an unreadable or invalid record.
    """
    tags = [t for t in re.split(r"[,\s]+", Path(marker).read_text()) if t]
    return set(normalize_types(tags).split(",")) if tags else set(TYPE_TAGS)


def library_is_fresh(types=None, native_dir=None, exact=False):
    """Whether the source-checkout library has ``types`` and is current.

    A library with extra types counts as fresh unless ``exact`` is true.
    """
    native = Path(native_dir) if native_dir is not None else find_native_dir()
    if native is None:
        return False
    lib = native_lib_path(native)
    marker = marker_path(native)
    if lib is None or not lib.is_file():
        return False
    if marker is None or not marker.is_file():
        return False
    try:
        spec = normalize_types(types)
        try:
            built = record_types(marker)
        except ValueError:
            return False
        # Extra types are fine: only a missing type forces a rebuild, so
        # bindings that request different sets never rebuild in turn.
        wanted = set(spec.split(","))
        if (built != wanted) if exact else not wanted <= built:
            return False
        lib_mtime = lib.stat().st_mtime
        return all(p.stat().st_mtime <= lib_mtime for p in _build_sources(native))
    except OSError:
        return False


def missing_types(types, native_dir=None):
    """Requested scalar types that Zig's ``libjabr.types`` record lacks.

    An unreadable or invalid record lacks every requested type.
    """
    wanted = normalize_types(types).split(",")
    native = Path(native_dir) if native_dir is not None else find_native_dir()
    marker = marker_path(native) if native is not None else None
    try:
        built = record_types(marker)
    except (TypeError, OSError, ValueError):
        built = set()
    return [t for t in wanted if t not in built]


# fcntl record locks belong to the process (and closing any descriptor of the
# file drops them), so threads of this process are serialized here first.
# This lock is per interpreter, so subinterpreters (e.g. mod_wsgi apps) are
# also kept apart by a flock on a separate file in build_lock.
_THREAD_LOCK = threading.Lock()


def _try_flock(fd, blocking):
    """flock ``fd`` exclusively (held per open file, so it also excludes other
    interpreters of this process); False if it is busy (non-blocking)."""
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        return True
    except OSError as exc:
        if blocking or exc.errno not in (errno.EACCES, errno.EAGAIN):
            raise
        return False


def _try_lock(fd, blocking):
    """Lock byte 0 of ``fd`` exclusively; False if it is busy (non-blocking)."""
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
    """Hold Jabr's cross-process build lock for the Zig install ``prefix``.

    Every binding that builds libjabr into a prefix takes this same lock (byte
    0 of ``<prefix>/.jabr-build.lock``) around its freshness check and build,
    so concurrent builds with different types never mix their library and
    types record. The file is never deleted; the OS releases the lock when
    its holder exits.
    """
    prefix = Path(prefix)
    path = prefix / ".jabr-build.lock"
    # The record lock is held by the whole process, so subinterpreters (each
    # with its own _THREAD_LOCK) would all "hold" it, and the first to close
    # its descriptor would release it for the others. A flock on a separate
    # file, held per open file, excludes them first. (A separate file: on
    # macOS and the BSDs, flock and record locks on one file conflict even
    # within a process.) Windows locks are per handle already.
    posix = not sys.platform.startswith("win")
    # Locks taken in order: (file, function that tries to lock it).
    steps = [(prefix / ".jabr-build-threads.lock", _try_flock)] if posix else []
    steps.append((path, _try_lock))
    with _THREAD_LOCK:
        fds = []
        try:
            announced = False
            for lock_path, try_lock in steps:
                try:
                    prefix.mkdir(parents=True, exist_ok=True)
                    # Never readable by other users: a read-only descriptor
                    # is enough to hold a flock or an fcntl read lock, and so
                    # to stall every build here forever.
                    fds.append(os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o660))
                except OSError as exc:
                    raise RuntimeError(
                        f"cannot open the build lock {lock_path}: {exc}"
                    ) from exc
                try:
                    if not try_lock(fds[-1], blocking=False):
                        if not announced:
                            print(
                                f"jabr: waiting for another build in {prefix}",
                                file=sys.stderr,
                            )
                        announced = True
                        try_lock(fds[-1], blocking=True)
                except OSError as exc:
                    raise RuntimeError(f"cannot lock {lock_path}: {exc}") from exc
            yield
        finally:
            # The record lock first.
            for fd in reversed(fds):
                os.close(fd)


class RequestedZigError(RuntimeError):
    """An explicitly requested Zig (``zig=`` or ``JABR_ZIG``) that cannot be
    found or started. Unlike other build failures, the loader never turns it
    into "using the existing library": the user asked for that Zig."""


def path_lookup(name):
    """A bare command name looked up in the absolute PATH entries only.

    Never the current directory (which Windows, and shutil.which there,
    search first) or a relative PATH entry, where a planted ``zig`` could
    hide. On Windows a name without a runnable extension also finds
    ``.exe``/``.com``.
    """
    win = sys.platform.startswith("win")
    # A versioned name such as zig-0.17 still means zig-0.17.exe: only a
    # runnable extension is taken as given.
    runnable = os.path.splitext(name)[1].lower() in (".exe", ".com", ".bat", ".cmd")
    exts = (".exe", ".com") if win and not runnable else ("",)
    for entry in (os.environ.get("PATH") or "").split(os.pathsep):
        # Windows allows quotes around an entry such as "C:\Program Files\zig".
        entry = entry.strip('"') if win else entry
        if not entry or not os.path.isabs(entry):
            continue
        for ext in exts:
            p = os.path.join(entry, name + ext)
            if os.path.isfile(p) and os.access(p, os.X_OK):
                return p
    return None


def find_zig(zig=None):
    exe = zig or (os.environ.get("JABR_ZIG") or "").strip() or "zig"
    if os.sep not in exe and not (os.altsep and os.altsep in exe):
        return path_lookup(exe)
    # Zig runs from inside native/, so the result is absolute (a relative
    # path is resolved against the caller's directory here). On Windows a
    # path without .exe also finds zig.exe, as a shell would.
    names = [exe]
    if sys.platform.startswith("win") and not exe.lower().endswith(".exe"):
        names.append(exe + ".exe")
    for name in names:
        if os.path.isfile(name) and os.access(name, os.X_OK):
            return os.path.abspath(name)
    return None


def _powershell():
    """Windows PowerShell by its full path: a bare ``powershell`` would also
    be looked up in the current directory, which may hold a planted one."""
    root = os.environ.get("SystemRoot") or os.environ.get("windir")
    if not root:
        raise RuntimeError(
            "SystemRoot is not set, so PowerShell (which runs fetch-zig.ps1) "
            "cannot be found; set JABR_ZIG to a Zig 0.17+ binary"
        )
    return os.path.join(root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe")


def _decode_path_output(data):
    """The fetch script's stdout as text: fetch-zig.ps1 writes UTF-8, while
    fetch-zig.sh prints the path's raw bytes, which os.fsdecode maps back to
    the same path even when they are not valid UTF-8."""
    if sys.platform.startswith("win"):
        return data.decode("utf-8")
    return os.fsdecode(data)


def fetch_zig(native, verbose=True):
    """The Zig release pinned in ``native/tools/zig-pins.txt``.

    Runs ``native/tools/fetch-zig.sh`` (``fetch-zig.ps1`` on Windows), which
    reuses the per-user cached copy or downloads the archive, verifies it
    against the pinned SHA-256, and prints the Zig path. Returns None when
    ``JABR_ZIG_DOWNLOAD=0`` turns downloading off (the caller then uses
    ``zig`` on PATH); any other failure is an error. With ``verbose`` the
    script's progress messages go straight to stderr; otherwise they are
    shown only in the error when fetching fails.
    """
    tools = Path(native) / "tools"
    if sys.platform.startswith("win"):
        script = tools / "fetch-zig.ps1"
        cmd = [_powershell(), "-NoProfile", "-NonInteractive"]
        cmd += ["-ExecutionPolicy", "Bypass", "-File", str(script)]
    else:
        script = tools / "fetch-zig.sh"
        # /bin/sh, not `sh` looked up on a PATH that may hold "." or an
        # empty entry (the current directory).
        cmd = ["/bin/sh", str(script)]
    if not script.is_file():
        raise RuntimeError(
            f"cannot build libjabr: {script}, which provides the pinned Zig, is "
            "missing; set JABR_ZIG to a Zig 0.17+ binary"
        )
    try:
        proc = subprocess.run(
            cmd,
            # No stdin: Windows PowerShell can wait forever on an inherited
            # one that stays open (e.g. a Jupyter kernel's stdin pipe).
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=None if verbose else subprocess.PIPE,
        )
    except OSError as exc:
        raise RuntimeError(
            f"cannot build libjabr: could not run {script}: {exc}"
        ) from exc
    if proc.returncode == 3:
        return None
    lines = _decode_path_output(proc.stdout).strip().splitlines()
    if proc.returncode != 0 or not lines:
        if verbose:
            detail = " (see the fetch-zig messages above)"
        else:
            detail = ": " + (proc.stderr or b"").decode("utf-8", "replace").strip()
        raise RuntimeError(
            f"cannot build libjabr: getting the pinned Zig failed{detail}; set "
            "JABR_ZIG to an installed Zig 0.17+, or JABR_ZIG_DOWNLOAD=0 to use "
            "`zig` on PATH"
        )
    path = lines[-1].strip()
    # fetch-zig always prints an absolute path; anything else is not run
    # (from inside native/).
    if not os.path.isabs(path):
        raise RuntimeError(
            f"cannot build libjabr: {script} printed {path!r}, not an absolute Zig path"
        )
    return path


def build_library(types=None, zig=None, force=True, verbose=True, keep=None):
    """Build ``libjabr`` in ``native/`` with Zig and return its path.

    Without ``force``, the types the existing library records are kept as
    well, so building a narrower set never drops types other bindings sharing
    ``native/`` rely on (a library that already has them all is reused). With
    ``force``, the build has exactly ``types`` (unless ``keep``).

    The check and the build run under :func:`build_lock`, the lock every
    binding takes, so another process building at the same time cannot leave
    a library without these types.

    Parameters
    ----------
    types:
        Scalar type tags (``"all"`` or e.g. ``"f32,f64,c32,c64"``).  Defaults
        to ``JABR_TYPES`` or ``all``.
    zig:
        Zig executable path/name.  Defaults to ``JABR_ZIG``, else the pinned
        Zig release (downloaded once; ``zig`` on PATH with
        ``JABR_ZIG_DOWNLOAD=0``).
    force:
        Rebuild even when the marker/sources look fresh, with exactly
        ``types`` (dropping any other recorded types).
    verbose:
        Print a short progress line.
    keep:
        Also build the types the existing library records (default: ``not
        force``), read under the lock.
    """
    native = find_native_dir()
    if native is None:
        raise RuntimeError(
            "cannot build libjabr: Jabr's native/ directory (build.zig, "
            "include/jabr.h, src/) was not found. Install from a source checkout or point JABR_LIB at an "
            "existing libjabr shared library."
        )
    wanted = normalize_types(types)
    if keep is None:
        keep = not force

    def target_spec():
        # The -Dtypes to build: with keep, also every type the existing
        # library records.
        lib = native_lib_path(native)
        if not keep or lib is None or not lib.is_file():
            return wanted
        try:
            have = record_types(marker_path(native))
        except (OSError, ValueError):
            have = set()
        return normalize_types(",".join(sorted(have | set(wanted.split(",")))))

    if not force and library_is_fresh(target_spec(), native, exact=True):
        return native_lib_path(native)
    # Parsed like every boolean setting: a typo is an error, not ignored.
    raw_verbose = os.environ.get("JABR_VERBOSE") or ""
    flag = raw_verbose.strip().lower()
    if flag in ("0", "false", "no", "off"):
        verbose = False
    elif flag not in ("", "1", "true", "yes", "on"):
        raise ValueError(
            f"JABR_VERBOSE={raw_verbose!r} is not a boolean "
            "(use 1/true/yes/on or 0/false/no/off)"
        )
    # Another process may be building into zig-out now: wait for it, then
    # decide again with the library and types record as they are now.
    with build_lock(native / "zig-out"):
        spec = target_spec()
        if not force and library_is_fresh(spec, native, exact=True):
            return native_lib_path(native)
        requested = zig or (os.environ.get("JABR_ZIG") or "").strip() or None
        if requested:
            zig_exe = find_zig(zig)
        else:
            # The pinned Zig release (downloaded once), so every build uses the
            # Zig version Jabr is tested with; JABR_ZIG_DOWNLOAD=0 uses `zig` on
            # PATH instead.
            zig_exe = fetch_zig(native, verbose=verbose)
            if zig_exe is None:
                zig_exe = find_zig("zig")
        if zig_exe is None:
            if requested:
                raise RequestedZigError(
                    f"cannot build libjabr: the requested Zig {requested!r} "
                    "(zig= or JABR_ZIG) was not found or is not executable"
                )
            raise RuntimeError(
                "cannot build libjabr: JABR_ZIG_DOWNLOAD=0 turns off downloading "
                "Zig, and no `zig` is on PATH. Install Zig 0.17+ (or set JABR_ZIG), "
                "or set JABR_LIB to an existing libjabr shared library."
            )
        if verbose:
            print(f"Jabr: building libjabr ({spec}) in {native}", file=sys.stderr)
        start = time.time()
        try:
            proc = subprocess.run(
                [zig_exe, "build", "lib", f"-Dtypes={spec}"],
                cwd=str(native),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        except OSError as exc:
            # Zig did not start at all (as opposed to a failed build).
            error = RequestedZigError if requested else RuntimeError
            raise error(
                f"could not run `{zig_exe} build lib -Dtypes={spec}` in {native}: {exc}"
            ) from exc
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(
                f"`{zig_exe} build lib -Dtypes={spec}` failed with exit code "
                f"{proc.returncode}." + (f"\n{detail}" if detail else "")
            )
        lib = native_lib_path(native)
        if lib is None or not lib.is_file():
            raise RuntimeError(
                f"`{zig_exe} build lib` succeeded but did not produce {lib}"
            )
        # Zig keeps a cached library's old mtime when sources were touched but
        # not changed; date the library to the build start (not now), so a source
        # saved during the build still looks newer and triggers the next rebuild.
        try:
            os.utime(lib, (start, start))
        except OSError:
            pass
        return lib


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(
        prog="jabr-build",
        description="Build the Zig libjabr shared library for the Jabr Python package",
    )
    parser.add_argument(
        "--types",
        default=None,
        help="comma-separated scalar tags or 'all' (default: JABR_TYPES or all)",
    )
    parser.add_argument(
        "--zig",
        default=None,
        help="Zig executable (default: JABR_ZIG, else the pinned Zig release, "
        "downloaded once; zig on PATH with JABR_ZIG_DOWNLOAD=0)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="rebuild even if the library looks fresh, with exactly --types "
        "(otherwise the library's recorded types are kept too)",
    )
    args = parser.parse_args(argv)
    path = build_library(types=args.types, zig=args.zig, force=args.force)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
