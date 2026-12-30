"""Setuptools build helpers for the Jabr Python package.

The Python wrapper talks to the shared ``libjabr`` library through ctypes.
This module finds an existing build (or builds one with Zig when available)
and bundles it into the wheel as ``jabr/_lib/libjabr.<ext>`` so installed
packages work without any extra environment variables.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools.command.build_py import build_py as _build_py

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
    return _repo_root(project_dir) / "native"


def _marker(native: Path):
    return native / "zig-out" / "lib" / ".jabr-types"


def _find_lib(project_dir: Path):
    env = os.environ.get("JABR_LIB")
    if env:
        p = Path(env)
        if p.is_file():
            return p
        raise RuntimeError(
            f"JABR_LIB points to {env}, which does not exist or is not a file."
        )
    native = _native_dir(project_dir)
    candidates = [
        native / "zig-out" / "lib",
        project_dir / "jabr" / "_lib",
        project_dir / "native" / "zig-out" / "lib",
    ]
    for directory in candidates:
        for name in _lib_names():
            p = directory / name
            if p.is_file():
                return p
    return None


def _build_lib(project_dir: Path, types: str):
    native = _native_dir(project_dir)
    if not (native / "build.zig").is_file():
        return None
    zig = os.environ.get("JABR_ZIG", "zig")
    if shutil.which(zig) is None and not Path(zig).is_file():
        return None
    subprocess.run(
        [zig, "build", "lib", f"-Dtypes={types}"],
        cwd=str(native),
        check=True,
    )
    lib = _find_lib(project_dir)
    if lib is not None:
        marker = _marker(native)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(types)
    return lib


def _ensure_lib(project_dir: Path, required: bool = True):
    env_types = os.environ.get("JABR_TYPES")
    # Default to every scalar type exported by the Zig C ABI; JABR_TYPES can
    # restrict the build, e.g. JABR_TYPES=f32,f64 or f32,f64,c32,c64.
    types = env_types if env_types is not None else "all"
    lib = _find_lib(project_dir)
    if lib is not None:
        if env_types is None:
            return lib
        native = _native_dir(project_dir)
        marker = _marker(native)
        try:
            matches = marker.is_file() and marker.read_text().strip() == types
        except OSError:
            matches = False
        if matches:
            return lib
        # Explicit JABR_TYPES differs from the cached library: try a rebuild.
        try:
            built = _build_lib(project_dir, types)
            if built is not None:
                return built
        except (OSError, subprocess.CalledProcessError) as exc:
            print(
                f"Jabr: could not rebuild libjabr for JABR_TYPES={types}: {exc}; "
                "using the existing library.",
                file=sys.stderr,
            )
        return lib
    try:
        lib = _build_lib(project_dir, types)
    except (OSError, subprocess.CalledProcessError) as exc:
        if required:
            raise RuntimeError(
                "Could not build libjabr for the Jabr Python package. "
                "Install Zig 0.17+ and run `zig build lib -Dtypes=all` in the "
                "repository's native/ directory (or set JABR_LIB to an "
                f"existing shared library). Underlying error: {exc}"
            ) from exc
        return None
    if lib is None and required:
        raise RuntimeError(
            f"libjabr was not found. Build it with `zig build lib -Dtypes={types}` "
            "in the repository's native/ directory (requires Zig 0.17+), or "
            "set JABR_LIB to an existing libjabr shared library."
        )
    return lib


def make_cmdclasses(project_dir: Path):
    project_dir = Path(project_dir).resolve()

    class build_py(_build_py):
        def run(self):
            super().run()
            editable = bool(getattr(self, "editable_mode", False))
            lib = _ensure_lib(project_dir, required=not editable)
            if lib is None:
                print(
                    "Jabr: libjabr not found during editable install; build it "
                    "or set JABR_LIB before importing jabr.",
                    file=sys.stderr,
                )
                return
            dest_dir = Path(self.build_lib) / "jabr" / "_lib"
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / _lib_names()[0]
            shutil.copy2(lib, dest)
            # Make sure wheel/sdist metadata sees the newly added data file.
            self._outputs = list(getattr(self, "_outputs", [])) + [str(dest)]

        def get_outputs(self, include_bytecode=True):
            outputs = list(super().get_outputs(include_bytecode=include_bytecode))
            lib = _find_lib(project_dir)
            if lib is not None and hasattr(self, "build_lib"):
                outputs.append(
                    str(Path(self.build_lib) / "jabr" / "_lib" / _lib_names()[0])
                )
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

    return {"build_py": build_py, "bdist_wheel": bdist_wheel}
