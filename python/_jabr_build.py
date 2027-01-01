"""Setuptools build helpers for the Jabr Python package.

The Python wrapper talks to the shared ``libjabr`` library through ctypes.
This module finds an existing build (or builds one with Zig when available)
and bundles it into the wheel as ``jabr/_lib/libjabr.<ext>`` so installed
packages work without any extra environment variables.
"""

from __future__ import annotations

import contextlib
import errno
import os
import re
import shutil
import subprocess
import time
import sys
from pathlib import Path

from setuptools.command.build_py import build_py as _build_py
from setuptools.command.sdist import sdist as _sdist

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # older setuptools
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel


def _lib_names():
    if sys.platform.startswith("win"):
        return ("jabr.dll", "libjabr.dll")
    if sys.platform == "darwin":
        return ("libjabr.dylib", "libjabr.so")
    return ("libjabr.so",)


def _repo_root(project_dir: Path) -> Path:
    if project_dir.name == "python" and (project_dir.parent / "native").is_dir():
        return project_dir.parent
    return project_dir


def _native_dir(project_dir: Path):
    root = _repo_root(project_dir)
    if root == project_dir:
        # The tree inside the project being built (the repository root or an
        # unpacked sdist).
        return root / "native"
    # A wheel built from python/ uses the sibling native/ tree, which must
    # pass the runtime loader's trust check (jabr/_build.py): a directory's
    # name alone proves nothing, and `zig build` runs its build.zig.
    return _trust_module().require_trusted(
        root / "native",
        advice="build the wheel from a checkout only you can write to, or set "
        "JABR_LIB to a prebuilt libjabr to bundle",
    )


def _trust_module():
    # jabr/_build.py next to this file, loaded by path: importing the jabr
    # package would need NumPy, and its trust check is stdlib only.
    import importlib.util

    path = Path(__file__).resolve().parent / "jabr" / "_build.py"
    spec = importlib.util.spec_from_file_location("_jabr_build_trust", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _wheel_types() -> str:
    # A blank JABR_TYPES means unset (every type), as in the runtime loader.
    return (os.environ.get("JABR_TYPES") or "").strip() or "all"


def _wheel_cpu() -> str:
    # A wheel is installed on other machines, so its library targets Zig's
    # portable baseline CPU unless JABR_ZIG_CPU asks for another (e.g.
    # "native" for a wheel used only on the build machine).
    cpu = (os.environ.get("JABR_ZIG_CPU") or "").strip() or "baseline"
    if not re.fullmatch(r"[A-Za-z0-9_+.-]+", cpu):
        raise RuntimeError(f"JABR_ZIG_CPU={cpu!r} is not a Zig CPU name")
    return cpu


def _zig_out(native: Path, types: str) -> Path:
    # Wheels are built under their own prefix, keyed by CPU and types, never
    # in the shared native/zig-out: that library targets the host CPU, and
    # building a narrower one there would drop types other bindings rely on.
    wanted = _type_set(types)
    tags = (
        "all"
        if wanted >= set(_ALL_TYPES)
        else "-".join(t for t in _ALL_TYPES if t in wanted)
    )
    return native / "zig-out" / f"wheel-{_wheel_cpu()}-{tags}"


def _record_for(lib: Path) -> Path:
    # The types record of the build that produced `lib`: Zig writes it to
    # zig-out/lib, also for Windows DLLs installed in zig-out/bin.
    if lib.parent.name == "bin":
        return lib.parent.parent / "lib" / "libjabr.types"
    return lib.parent / "libjabr.types"


_ALL_TYPES = ("f16", "f32", "f64", "f80", "f128", "c16", "c32", "c64", "c80", "c128")


def _type_set(spec: str):
    # Read like capi.zig reads -Dtypes: tags separated by commas or
    # whitespace, and an empty list meaning every type.
    tags = {t.lower() for t in re.split(r"[,\s]+", spec) if t}
    if not tags or tags & {"all", "*"}:
        tags = (tags - {"all", "*"}) | set(_ALL_TYPES)
    return tags


def _find_lib(project_dir: Path, types: str = None):
    env = (os.environ.get("JABR_LIB") or "").strip()
    if env:
        p = Path(env)
        # Build frontends may run this hook in a temporary directory (e.g. a
        # wheel built from an unpacked sdist), where a relative path would
        # name something else.
        if not p.is_absolute():
            raise RuntimeError(
                f"JABR_LIB={env} must be an absolute path when building the Jabr "
                "package (the build may run in a temporary directory)"
            )
        if p.is_dir():
            # A directory holding libjabr, as in the runtime loaders.
            for name in _lib_names():
                if (p / name).is_file():
                    return p / name
            raise RuntimeError(f"JABR_LIB={env} does not contain libjabr")
        if p.is_file():
            return p
        raise RuntimeError(f"JABR_LIB points to {env}, which does not exist.")
    native = _native_dir(project_dir)
    # Zig installs Windows DLLs in zig-out/bin (import libraries stay in lib).
    subdir = "bin" if sys.platform.startswith("win") else "lib"
    # Only the wheel's own prefix: the shared native/zig-out library is built
    # for the host CPU and may crash elsewhere (JABR_LIB can still name it).
    # Nor is a copy in python/jabr/_lib, whose CPU is unknown: JABR_LIB names
    # a prebuilt library explicitly.
    candidates = [_zig_out(native, types or _wheel_types()) / subdir]
    for directory in candidates:
        for name in _lib_names():
            p = directory / name
            if p.is_file():
                return p
    return None


def _is_native_dir(native: Path) -> bool:
    # `zig build` executes build.zig, so only Jabr's own Zig tree qualifies.
    return all(
        (native / rel).is_file()
        for rel in ("build.zig", "include/jabr.h", "src/capi.zig", "src/jabr.zig")
    )


def _path_lookup(name: str):
    """A bare command name looked up in the absolute PATH entries only: never
    the current directory (which Windows, and shutil.which there, search
    first) or a relative PATH entry, where a planted zig could hide. On
    Windows a name without a runnable extension also finds .exe/.com."""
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


def _resolve_zig(zig: str):
    """The absolute path of the Zig executable, or None. A bare name is looked
    up on PATH (absolute entries only). Zig runs from inside native/, so a
    relative path is resolved here, against the caller's directory. On
    Windows a path without .exe also finds zig.exe, as a shell would."""
    if os.sep not in zig and not (os.altsep and os.altsep in zig):
        return _path_lookup(zig)
    names = [zig]
    if sys.platform.startswith("win") and not zig.lower().endswith(".exe"):
        names.append(zig + ".exe")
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


def _fetch_zig(native: Path):
    """The Zig release pinned in native/tools/zig-pins.txt: fetch-zig.sh (or
    fetch-zig.ps1) reuses the per-user cached copy or downloads it, verified
    against the pinned SHA-256. None when JABR_ZIG_DOWNLOAD=0 turns
    downloading off; other failures are errors. The script's messages go
    straight to stderr."""
    tools = native / "tools"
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
        raise RuntimeError(f"{script}, which provides the pinned Zig, is missing")
    # No stdin: Windows PowerShell can wait forever on an inherited one that
    # stays open (a pipe from the parent process).
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    if proc.returncode == 3:
        return None
    # fetch-zig.ps1 writes UTF-8; fetch-zig.sh prints the path's raw bytes,
    # which os.fsdecode maps back to the same path even if not valid UTF-8.
    out = proc.stdout
    out = out.decode("utf-8") if sys.platform.startswith("win") else os.fsdecode(out)
    lines = out.strip().splitlines()
    if proc.returncode != 0 or not lines:
        raise RuntimeError(
            "getting the pinned Zig failed (see the fetch-zig messages above); "
            "set JABR_ZIG to an installed Zig 0.17+, or JABR_ZIG_DOWNLOAD=0 to "
            "use `zig` on PATH"
        )
    path = lines[-1].strip()
    # fetch-zig always prints an absolute path; anything else is not run
    # (from inside native/).
    if not os.path.isabs(path):
        raise RuntimeError(f"{script} printed {path!r}, not an absolute Zig path")
    return path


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
def _build_lock(prefix: Path):
    """Jabr's cross-process build lock for the Zig install ``prefix`` (as in
    jabr/_build.py's build_lock, which every binding matches): byte 0 of
    ``<prefix>/.jabr-build.lock``, held around the freshness check and the
    build. The file is never deleted; the OS releases the lock when its
    holder exits. (Setuptools builds from one thread, so no thread lock.)"""
    path = prefix / ".jabr-build.lock"
    try:
        prefix.mkdir(parents=True, exist_ok=True)
        # Never readable by other users (see jabr/_build.py's build_lock).
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o660)
    except OSError as exc:
        raise RuntimeError(f"cannot open the build lock {path}: {exc}") from exc
    try:
        try:
            if not _try_lock(fd, blocking=False):
                print(f"jabr: waiting for another build in {prefix}", file=sys.stderr)
                _try_lock(fd, blocking=True)
        except OSError as exc:
            raise RuntimeError(f"cannot lock {path}: {exc}") from exc
        yield
    finally:
        os.close(fd)


def _build_lib(project_dir: Path, types: str):
    native = _native_dir(project_dir)
    if not _is_native_dir(native):
        return None
    unknown = _type_set(types) - set(_ALL_TYPES)
    if unknown:
        raise RuntimeError(
            f"unknown scalar type(s) {', '.join(sorted(unknown))} in JABR_TYPES; "
            f"valid tags are {', '.join(_ALL_TYPES)} or 'all'"
        )
    # Another build may be writing this prefix now: wait for it, then check
    # again, since it may have built exactly this library.
    with _build_lock(_zig_out(native, types)):
        lib = _fresh_lib(project_dir, types)
        if lib is not None:
            return lib
        requested = (os.environ.get("JABR_ZIG") or "").strip()
        if requested:
            # An explicitly requested Zig is used or reported, never treated as
            # "Zig not installed" (which would bundle an existing library).
            zig = _resolve_zig(requested)
            if zig is None:
                raise RuntimeError(
                    f"the requested Zig {requested!r} (JABR_ZIG) was not found or is "
                    "not executable"
                )
        else:
            # The pinned Zig release (downloaded once), so the build uses the Zig
            # version Jabr is tested with; JABR_ZIG_DOWNLOAD=0 uses `zig` on PATH.
            zig = _fetch_zig(native) or _resolve_zig("zig")
            if zig is None:
                return None
        start = time.time()
        subprocess.run(
            # capi.zig accepts only exact lowercase tags: pass the normalized list.
            [
                zig,
                "build",
                "lib",
                f"-Dtypes={','.join(t for t in _ALL_TYPES if t in _type_set(types))}",
                f"-Dcpu={_wheel_cpu()}",
                "--prefix",
                str(_zig_out(native, types)),
            ],
            cwd=str(native),
            check=True,
        )
        lib = _find_lib(project_dir, types)
        # Zig keeps a cached library's old mtime when sources were touched but
        # not changed; date the library to the build start (not now), so a source
        # saved during the build still looks newer and triggers the next rebuild.
        if lib is not None:
            try:
                os.utime(lib, (start, start))
            except OSError:
                pass
        return lib


def _sources_newer(native: Path, lib: Path) -> bool:
    """Whether any Zig source or the C header is newer than ``lib``."""
    try:
        built = lib.stat().st_mtime
    except OSError:
        return True
    sources = [native / "build.zig", native / "include" / "jabr.h"]
    src = native / "src"
    if src.is_dir():
        sources.extend(src.rglob("*.zig"))
    for path in sources:
        try:
            if path.stat().st_mtime > built:
                return True
        except OSError:
            continue
    return False


def _fresh_lib(project_dir: Path, types: str):
    """The wheel prefix's library if it was built for exactly ``types`` and is
    not older than the Zig sources, else None."""
    lib = _find_lib(project_dir, types)
    if lib is None:
        return None
    # The record of the wheel prefix's library.
    marker = _record_for(lib)
    try:
        # Unlike the runtime loaders (which accept extra types), a wheel
        # bundles exactly the requested types (every type by default), so
        # the match is exact.
        matches = marker.is_file() and _type_set(marker.read_text()) == _type_set(types)
    except OSError:
        matches = False
    if matches and not _sources_newer(_native_dir(project_dir), lib):
        return lib
    return None


def _ensure_lib(project_dir: Path, required: bool = True):
    # A blank JABR_TYPES means unset, as in the runtime loader.
    env_types = (os.environ.get("JABR_TYPES") or "").strip() or None
    # Default to every scalar type exported by the Zig C ABI; JABR_TYPES can
    # restrict the build, e.g. JABR_TYPES=f32,f64 or f32,f64,c32,c64.
    types = env_types if env_types is not None else "all"
    lib = _find_lib(project_dir, types)
    if lib is not None:
        # An explicit JABR_LIB is bundled as given; JABR_TYPES only selects
        # what a Zig build in native/ produces.
        if (os.environ.get("JABR_LIB") or "").strip():
            return lib
        if _fresh_lib(project_dir, types) is not None:
            return lib
        # The library is older than the Zig sources, or its recorded types
        # differ from the wheel's: rebuild. A rebuild that cannot run or fails
        # is an error, never a reason to bundle the existing, older library.
        try:
            built = _build_lib(project_dir, types)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(f"rebuilding {lib} for the wheel failed: {exc}") from exc
        if built is None:
            raise RuntimeError(
                f"{lib} is out of date and cannot be rebuilt: Zig or Jabr's "
                "native/ sources are not available (set JABR_LIB to bundle a "
                "prebuilt library as is)"
            )
        return built
    try:
        lib = _build_lib(project_dir, types)
    except (OSError, subprocess.CalledProcessError) as exc:
        if required:
            raise RuntimeError(
                "Could not build libjabr for the Jabr Python package under "
                f"{_zig_out(_native_dir(project_dir), types)}. Set JABR_LIB to "
                f"an existing shared library to bundle it instead. Underlying "
                f"error: {exc}"
            ) from exc
        return None
    if lib is None and required:
        raise RuntimeError(
            "libjabr was not found for the wheel. The build needs Jabr's "
            "native/ sources and Zig (the pinned release is downloaded unless "
            "JABR_ZIG_DOWNLOAD=0; then Zig 0.17+ on PATH or JABR_ZIG) to build a "
            f"portable library under {_zig_out(_native_dir(project_dir), types)}, "
            "or set JABR_LIB to an existing libjabr shared library. A library in "
            "native/zig-out/lib is built for the host CPU, so it is bundled only "
            "when JABR_LIB names it."
        )
    return lib


def make_cmdclasses(project_dir: Path):
    project_dir = Path(project_dir).resolve()

    class build_py(_build_py):
        def run(self):
            super().run()
            if getattr(self, "editable_mode", False):
                # An editable install imports the source checkout, whose
                # loader finds (or builds) native/zig-out itself; a bundled
                # wheel library would never be used.
                return
            lib = _ensure_lib(project_dir)
            dest_dir = Path(self.build_lib) / "jabr" / "_lib"
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / _lib_names()[0]
            shutil.copy2(lib, dest)
            # Make sure wheel/sdist metadata sees the newly added data file.
            self._outputs = list(getattr(self, "_outputs", [])) + [str(dest)]
            self._jabr_bundled = str(dest)

        def get_outputs(self, include_bytecode=True):
            outputs = list(super().get_outputs(include_bytecode=include_bytecode))
            if getattr(self, "editable_mode", False):
                return outputs  # run() bundles no library for editable installs
            # Only what run() actually copied: looking the library up again
            # here could fail (or build) inside a metadata query.
            bundled = getattr(self, "_jabr_bundled", None)
            if bundled is not None and bundled not in outputs:
                outputs.append(bundled)
            return outputs

    class bdist_wheel(_bdist_wheel):
        def finalize_options(self):
            super().finalize_options()
            self.root_is_pure = False

        def get_tag(self):
            python, abi, plat = super().get_tag()
            # A wheel bundling a native shared library is platform-specific,
            # but the Python code itself uses ctypes (not a CPython ABI).
            return "py3", "none", plat

    class sdist(_sdist):
        def run(self):
            # An sdist can only contain files under its project, so one made
            # in python/ would lack native/ and could not build a wheel.
            # (JABR_LIB does not help: it is read when the wheel is built,
            # possibly elsewhere, and its library is not packed.)
            if _repo_root(project_dir) != project_dir:
                raise RuntimeError(
                    "build the Jabr sdist from the repository root (its "
                    "pyproject.toml includes the Zig sources in native/), not "
                    "from python/ (a wheel alone can still be built there: "
                    "python -m build --wheel python/)"
                )
            super().run()

    return {"build_py": build_py, "bdist_wheel": bdist_wheel, "sdist": sdist}
