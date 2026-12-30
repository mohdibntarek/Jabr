"""Seamless native library building for the Jabr Python package.

Mirrors the Julia package's automatic Zig build workflow: when importing a
source checkout without a prebuilt ``libjabr``, or when explicitly requested,
this module runs ``zig build lib -Dtypes=...`` in the repository's ``native/``
directory and records the compiled scalar types in the same
``zig-out/lib/.jabr-types`` marker Julia uses.

Environment variables
---------------------
``JABR_ZIG``       Zig executable (default: ``zig`` on PATH).
``JABR_TYPES``     Comma-separated scalar tags or ``all`` (default: ``f32,f64``,
                   matching the Julia preference default).
``JABR_LIB``       Explicit prebuilt shared library path (disables auto-build).
``JABR_AUTO_BUILD`` Set to ``0``/``false`` to disable automatic compilation.
``JABR_REBUILD``   Set to ``1``/``true`` to force a rebuild when importing from
                   a source checkout.
``JABR_NATIVE_DIR`` Override the ``native/`` directory location.
"""

from __future__ import annotations

import os
import shutil
import subprocess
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
DEFAULT_TYPES = "f32,f64"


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
        types = os.environ.get("JABR_TYPES") or DEFAULT_TYPES
    if isinstance(types, str):
        raw = types.split(",")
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


def find_native_dir():
    """Locate the repository's ``native/`` directory, if available."""
    env = os.environ.get("JABR_NATIVE_DIR")
    if env:
        p = Path(env)
        if (p / "build.zig").is_file():
            return p
    here = Path(__file__).resolve()
    candidates = []
    # Source checkout: python/jabr/_build.py -> repo/native
    for parent in here.parents:
        candidates.append(parent / "native")
    candidates.append(Path.cwd() / "native")
    for p in candidates:
        if (p / "build.zig").is_file():
            return p
    return None


def native_lib_path(native_dir=None):
    native = Path(native_dir) if native_dir is not None else find_native_dir()
    if native is None:
        return None
    return native / "zig-out" / "lib" / lib_filenames()[0]


def marker_path(native_dir=None):
    native = Path(native_dir) if native_dir is not None else find_native_dir()
    if native is None:
        return None
    return native / "zig-out" / "lib" / ".jabr-types"


def _build_sources(native_dir):
    paths = [native_dir / "build.zig", native_dir / "include" / "jabr.h"]
    src = native_dir / "src"
    if src.is_dir():
        paths.extend(src.rglob("*.zig"))
    return [p for p in paths if p.is_file()]


def library_is_fresh(types=None, native_dir=None):
    """Whether the source-checkout library matches ``types`` and is current."""
    native = Path(native_dir) if native_dir is not None else find_native_dir()
    if native is None:
        return False
    lib = native_lib_path(native)
    marker = marker_path(native)
    if lib is None or not lib.is_file() or marker is None or not marker.is_file():
        return False
    try:
        spec = normalize_types(types)
        marker_text = marker.read_text().strip()
        if marker_text != spec:
            try:
                if normalize_types(marker_text) != spec:
                    return False
            except ValueError:
                return False
        lib_mtime = lib.stat().st_mtime
        return all(p.stat().st_mtime <= lib_mtime for p in _build_sources(native))
    except OSError:
        return False


def find_zig(zig=None):
    exe = zig or os.environ.get("JABR_ZIG") or "zig"
    if os.sep in exe or (os.altsep and os.altsep in exe):
        p = Path(exe)
        return str(p) if p.is_file() else None
    return shutil.which(exe)


def build_library(types=None, zig=None, force=True, verbose=True):
    """Build ``libjabr`` in ``native/`` with Zig and return its path.

    Parameters
    ----------
    types:
        Scalar type tags (``"all"`` or e.g. ``"f32,f64,c32,c64"``).  Defaults
        to ``JABR_TYPES`` or ``f32,f64``.
    zig:
        Zig executable path/name.  Defaults to ``JABR_ZIG`` or ``zig``.
    force:
        Rebuild even when the marker/sources look fresh.
    verbose:
        Print a short progress line.
    """
    native = find_native_dir()
    if native is None:
        raise RuntimeError(
            "cannot build libjabr: no native/ directory with build.zig was "
            "found. Install from a source checkout or point JABR_LIB at an "
            "existing libjabr shared library."
        )
    spec = normalize_types(types)
    if not force and library_is_fresh(spec, native):
        return native_lib_path(native)
    zig_exe = find_zig(zig)
    if zig_exe is None:
        raise RuntimeError(
            "cannot build libjabr: Zig (0.17+) was not found. Install Zig and "
            "make sure `zig` is on PATH (or set JABR_ZIG), or set JABR_LIB to "
            "an existing libjabr shared library."
        )
    if os.environ.get("JABR_VERBOSE", "").strip().lower() in ("0", "false", "no"):
        verbose = False
    if verbose:
        print(f"Jabr: building libjabr ({spec}) in {native}", file=sys.stderr)
    try:
        proc = subprocess.run(
            [zig_exe, "build", "lib", f"-Dtypes={spec}"],
            cwd=str(native),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except OSError as exc:
        raise RuntimeError(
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
        raise RuntimeError(f"`{zig_exe} build lib` succeeded but did not produce {lib}")
    marker = marker_path(native)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(spec)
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
        help="comma-separated scalar tags or 'all' (default: JABR_TYPES or f32,f64)",
    )
    parser.add_argument(
        "--zig", default=None, help="Zig executable (default: JABR_ZIG or zig)"
    )
    parser.add_argument(
        "--force", action="store_true", help="rebuild even if the library looks fresh"
    )
    args = parser.parse_args(argv)
    path = build_library(types=args.types, zig=args.zig, force=args.force)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
