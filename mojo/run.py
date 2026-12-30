#!/usr/bin/env python3
"""Locate/build libjabr with Zig and run a Mojo file against it."""

import os
import shutil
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
    for part in raw.split(","):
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
    return raw.strip().lower() in ("1", "true", "yes", "on")


def lib_names():
    if sys.platform == "darwin":
        return ["libjabr.dylib", "libjabr.so"]
    if os.name == "nt":
        return ["jabr.dll", "libjabr.dll"]
    return ["libjabr.so"]


def find_lib(directory):
    for name in lib_names():
        p = directory / name
        if p.is_file():
            return p
    return None


def resolve_library():
    explicit = os.environ.get("JABR_LIB", "").strip()
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if p.is_dir():
            found = find_lib(p)
            if found is None:
                raise SystemExit(f"JABR_LIB={explicit} does not contain libjabr")
            return found
        if p.is_file():
            return p
        raise SystemExit(f"JABR_LIB={explicit} does not exist")

    native = Path(os.environ.get("JABR_NATIVE_DIR", ROOT / "native")).expanduser().resolve()
    if not (native / "build.zig").is_file():
        raise SystemExit(
            "could not locate Jabr's native/ directory; set JABR_NATIVE_DIR, "
            "set JABR_LIB, or run from a Jabr checkout"
        )
    libdir = native / "zig-out" / "lib"
    existing = find_lib(libdir)
    raw_types = os.environ.get("JABR_TYPES", "").strip()
    explicit_types = bool(raw_types)
    spec = normalize_types(raw_types)
    auto_build = flag("JABR_AUTO_BUILD", True)
    force = flag("JABR_REBUILD", False)

    def newest_source():
        paths = [native / "build.zig", native / "include" / "jabr.h"]
        src = native / "src"
        if src.is_dir():
            paths.extend(src.rglob("*.zig"))
        return max((p.stat().st_mtime for p in paths if p.is_file()), default=0.0)

    def usable(lib):
        if lib is None:
            return False
        if force:
            return False
        if explicit_types:
            marker = lib.parent / ".jabr-types"
            if not marker.is_file() or marker.read_text().strip() != spec:
                return False
        return lib.stat().st_mtime >= newest_source()

    if auto_build and not usable(existing):
        zig = os.environ.get("JABR_ZIG", "zig")
        try:
            proc = subprocess.run(
                [zig, "build", "lib", f"-Dtypes={spec}"],
                cwd=native,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        except OSError as exc:
            if existing is not None:
                return existing
            raise SystemExit(f"could not run Zig ({zig}): {exc}")
        if proc.returncode != 0:
            if existing is not None:
                return existing
            raise SystemExit(
                f"`{zig} build lib -Dtypes={spec}` failed in {native} "
                f"(exit {proc.returncode}):\n{proc.stdout.strip()}"
            )
        existing = find_lib(libdir)
        if existing is None:
            raise SystemExit(f"Zig build did not produce libjabr in {libdir}")
        (libdir / ".jabr-types").write_text(spec + "\n")
        return existing
    if existing is not None:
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
    mojo = os.environ.get("JABR_MOJO") or shutil.which("mojo")
    if not mojo:
        raise SystemExit("Mojo compiler not found in PATH; set JABR_MOJO or install Mojo 1.3+")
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
