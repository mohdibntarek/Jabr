"""ctypes bindings to the Zig ``libjabr`` C ABI (version 4).

The module locates ``libjabr`` (``JABR_LIB``, an installed package copy, the
repository's ``native/zig-out/lib`` directory, or the system loader), loads the
shared library, and defines the descriptor/scalar types and per-element-type
function tables used by the rest of the wrapper.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import threading
from pathlib import Path

import numpy as np

from . import _build
from ._errors import (
    ClosedWorkspaceError,
    ConvergenceError,
    DimensionMismatch,
    InvalidArgument,
    InvalidThreadCount,
    JabrError,
    LinAlgError,
    PosDefError,
    SingularError,
)

ABI_VERSION = 4

# jabr_layout
ROW_MAJOR = 0
COL_MAJOR = 1

# op_* flags
OP_N = 0
OP_T = 1
OP_J = 2
OP_C = 3

# jabr_status
STATUS_OK = 0
STATUS_OUT_OF_MEMORY = 1
STATUS_DIMENSION_MISMATCH = 2
STATUS_INVALID_THREAD_COUNT = 3
STATUS_INVALID_ARGUMENT = 4
STATUS_SINGULAR = 5
STATUS_NOT_POSITIVE_DEFINITE = 6
STATUS_NO_CONVERGENCE = 7


class CMatrix(ctypes.Structure):
    """C ``jabr_matrix`` descriptor."""

    _fields_ = [
        ("data", ctypes.c_void_p),
        ("rows", ctypes.c_size_t),
        ("cols", ctypes.c_size_t),
        ("ld", ctypes.c_size_t),
        ("layout", ctypes.c_int),
    ]


class CVector(ctypes.Structure):
    """C ``jabr_vector`` descriptor."""

    _fields_ = [
        ("data", ctypes.c_void_p),
        ("len", ctypes.c_size_t),
        ("inc", ctypes.c_ssize_t),
    ]


class CSparseCSC(ctypes.Structure):
    """C ``jabr_sparse_csc`` descriptor (0-based compressed sparse columns)."""

    _fields_ = [
        ("data", ctypes.c_void_p),
        ("colptr", ctypes.POINTER(ctypes.c_size_t)),
        ("rowval", ctypes.POINTER(ctypes.c_size_t)),
        ("rows", ctypes.c_size_t),
        ("cols", ctypes.c_size_t),
        ("nnz", ctypes.c_size_t),
    ]


# Common C ABI naming alias.
jabr_sparse_csc = CSparseCSC


class CComplexF32(ctypes.Structure):
    _fields_ = [("re", ctypes.c_float), ("im", ctypes.c_float)]


class CComplexF64(ctypes.Structure):
    _fields_ = [("re", ctypes.c_double), ("im", ctypes.c_double)]


class CComplexF80(ctypes.Structure):
    _fields_ = [("re", ctypes.c_ubyte * 16), ("im", ctypes.c_ubyte * 16)]


class CComplexF128(ctypes.Structure):
    _fields_ = [("re", ctypes.c_ubyte * 16), ("im", ctypes.c_ubyte * 16)]


class CComplexLongDouble(ctypes.Structure):
    _fields_ = [("re", ctypes.c_longdouble), ("im", ctypes.c_longdouble)]


class C80(ctypes.Structure):
    _fields_ = [("bytes", ctypes.c_ubyte * 16)]


class TypeInfo:
    """Description of one scalar type exposed by the C ABI."""

    def __init__(
        self,
        tag,
        dtype,
        real_dtype,
        ctype,
        real_ctype,
        is_complex=False,
        is_f16=False,
        is_wide=False,
    ):
        self.tag = tag
        self.dtype = np.dtype(dtype)
        self.real_dtype = np.dtype(real_dtype)
        self.ctype = ctype
        self.real_ctype = real_ctype
        self.is_complex = is_complex
        self.is_f16 = is_f16
        self.is_wide = is_wide

    def scalar(self, value):
        """Return a ctypes scalar object holding ``value`` as this type."""
        if self.is_f16:
            bits = int(np.asarray(value, dtype=np.float16).view(np.uint16))
            return ctypes.c_uint16(bits)
        if self.is_wide:
            arr = np.asarray(value, dtype=self.dtype)
            obj = self.ctype()
            ctypes.memmove(ctypes.addressof(obj), arr.ctypes.data, arr.dtype.itemsize)
            return obj
        if self.is_complex:
            z = complex(value)
            return self.ctype(z.real, z.imag)
        return self.ctype(value)

    def real_scalar(self, value):
        """Return a ctypes scalar object holding a real value (R of T)."""
        if self.real_dtype == np.dtype(np.float16):
            bits = int(np.asarray(value, dtype=np.float16).view(np.uint16))
            return ctypes.c_uint16(bits)
        if self.real_dtype.itemsize > 8:
            arr = np.asarray(value, dtype=self.real_dtype)
            obj = self.real_ctype()
            ctypes.memmove(ctypes.addressof(obj), arr.ctypes.data, arr.dtype.itemsize)
            return obj
        return self.real_ctype(value)

    def read_scalar(self, obj):
        """Convert a ctypes scalar object back to a NumPy scalar."""
        if self.is_f16:
            return np.asarray(obj.value, dtype=np.uint16).view(np.float16)[()]
        if self.is_wide:
            raw = ctypes.string_at(ctypes.addressof(obj), self.dtype.itemsize)
            return np.frombuffer(raw, dtype=self.dtype)[0]
        if self.is_complex:
            return self.dtype.type(complex(obj.re, obj.im))
        return self.dtype.type(obj.value)

    def read_real_scalar(self, obj):
        """Convert a ctypes real scalar object back to a NumPy scalar."""
        if self.real_dtype == np.dtype(np.float16):
            return np.asarray(obj.value, dtype=np.uint16).view(np.float16)[()]
        if self.real_dtype.itemsize > 8:
            raw = ctypes.string_at(ctypes.addressof(obj), self.real_dtype.itemsize)
            return np.frombuffer(raw, dtype=self.real_dtype)[0]
        return self.real_dtype.type(obj.value)


class _LibType:
    """Scalar type whose kernels are compiled into ``libjabr``."""

    def __init__(self, tag):
        self.tag = tag
        self.info = _TYPE_INFO[tag]
        self.api = _TypeAPI(self.info)


class _TypeAPI:
    """Bound C functions for one scalar type."""

    def __init__(self, info: TypeInfo):
        self.info = info
        self.tag = info.tag
        lib = _load_library()
        T = info.ctype
        R = info.real_ctype
        PT = ctypes.POINTER(T)
        PR = ctypes.POINTER(R)
        PM = ctypes.POINTER(CMatrix)
        PV = ctypes.POINTER(CVector)
        PZ = ctypes.POINTER(ctypes.c_size_t)
        PU8 = ctypes.POINTER(ctypes.c_ubyte)
        PVoid = ctypes.c_void_p
        SZ = ctypes.c_size_t
        I = ctypes.c_int
        RNone = None

        def bind(name, restype, argtypes):
            return lib.bind(info.tag, name, restype, argtypes)

        self.workspace_create = bind("workspace_create", I, [SZ, ctypes.POINTER(PVoid)])
        self.workspace_destroy = bind("workspace_destroy", RNone, [PVoid])
        self.workspace_max_threads = bind("workspace_max_threads", SZ, [PVoid])

        self.gemm = bind(
            "gemm",
            I,
            [PVoid, PM, PM, I, PM, I, PT, PT, SZ],
        )
        self.rankk = bind(
            "rankk",
            I,
            [PVoid, PM, I, I, PM, I, PM, I, PT, PT, SZ],
        )
        self.symm = bind(
            "symm",
            I,
            [PVoid, PM, PM, I, I, I, PM, I, PT, PT, I, SZ],
        )
        self.trmm = bind(
            "trmm",
            I,
            [PVoid, PM, I, I, I, PM, PT, I, SZ],
        )
        self.trsm = bind(
            "trsm",
            I,
            [PVoid, PM, I, I, I, PM, PT, I, SZ],
        )
        self.gemmt = bind(
            "gemmt",
            I,
            [PVoid, PM, I, PM, I, PM, I, PT, PT, SZ],
        )

        # Level 1
        self.dotu = bind("dotu", I, [PV, PV, PT])
        self.dotc = bind("dotc", I, [PV, PV, PT])
        self.nrm2 = bind("nrm2", I, [PV, PR])
        self.asum = bind("asum", I, [PV, PR])
        self.iamax = bind("iamax", I, [PV, PZ])
        self.axpy = bind("axpy", I, [PT, PV, PV])
        self.axpby = bind("axpby", I, [PT, PV, PT, PV])
        self.scal = bind("scal", I, [PT, PV])
        self.copy = bind("copy", I, [PV, PV])
        self.swap = bind("swap", I, [PV, PV])
        self.rot = bind("rot", I, [PV, PV, PR, PT])
        self.rotg = bind("rotg", I, [PT, PT, PR, PT])
        if not info.is_complex:
            self.rotm = bind("rotm", I, [PV, PV, PR])
            self.rotmg = bind("rotmg", I, [PR, PR, PR, PR, PR])
        else:
            self.rotm = None
            self.rotmg = None

        # Level 2
        self.gemv = bind(
            "gemv",
            I,
            [PM, I, PV, PV, PT, PT],
        )
        self.gbmv = bind(
            "gbmv",
            I,
            [PM, SZ, SZ, SZ, I, PV, PV, PT, PT],
        )
        self.symv = bind(
            "symv",
            I,
            [PM, I, I, I, PV, PV, PT, PT],
        )
        self.sbmv = bind(
            "sbmv",
            I,
            [PM, SZ, I, I, I, PV, PV, PT, PT],
        )
        self.spmv = bind(
            "spmv",
            I,
            [PVoid, SZ, I, I, I, PV, PV, PT, PT],
        )
        self.trmv = bind("trmv", I, [PM, I, I, I, PV])
        self.trsv = bind("trsv", I, [PM, I, I, I, PV])
        self.tbmv = bind("tbmv", I, [PM, SZ, I, I, I, PV])
        self.tbsv = bind("tbsv", I, [PM, SZ, I, I, I, PV])
        self.tpmv = bind("tpmv", I, [PVoid, SZ, I, I, I, PV])
        self.tpsv = bind("tpsv", I, [PVoid, SZ, I, I, I, PV])
        self.ger = bind("ger", I, [PM, PV, PV, PT, I])
        self.syr = bind("syr", I, [PM, I, I, PV, PT])
        self.spr = bind("spr", I, [PVoid, SZ, I, I, PV, PT])
        self.syr2 = bind("syr2", I, [PM, I, I, PV, PV, PT])
        self.spr2 = bind("spr2", I, [PVoid, SZ, I, I, PV, PV, PT])

        # Packed matrix-matrix
        self.spmm = bind(
            "spmm",
            I,
            [PVoid, SZ, I, I, I, PM, PM, PT, PT, I],
        )
        self.tpmm = bind(
            "tpmm",
            I,
            [PVoid, SZ, I, I, I, PM, PT, I],
        )
        self.tpsm = bind(
            "tpsm",
            I,
            [PVoid, SZ, I, I, I, PM, PT, I],
        )

        # Dense factorizations (0-based pivot entry points).
        self.cholesky_factor = bind(
            "cholesky_factor",
            I,
            [PVoid, PM, PM, I, I, I, SZ, PZ],
        )
        lu_args = [PVoid, PM, PM, PZ, I, SZ, PZ]
        self.lu_factor_0b = bind("lu_factor_0b", I, lu_args)
        self.lu_factor_1b = bind("lu_factor_1b", I, lu_args)
        qr_args = [PVoid, PM, PM, PT, PZ, I, SZ, PZ]
        self.qr_factor_0b = bind("qr_factor_0b", I, qr_args)
        self.qr_factor_1b = bind("qr_factor_1b", I, qr_args)
        ldlt_args = [PVoid, PM, PM, PM, PZ, PU8, I, I, I, SZ, PZ]
        self.ldlt_factor_0b = bind("ldlt_factor_0b", I, ldlt_args)
        self.ldlt_factor_1b = bind("ldlt_factor_1b", I, ldlt_args)
        self.ldlt_unpivoted_factor_0b = bind("ldlt_unpivoted_factor_0b", I, ldlt_args)
        self.ldlt_unpivoted_factor_1b = bind("ldlt_unpivoted_factor_1b", I, ldlt_args)

        # Sparse direct factorizations (0-based CSC input, opaque handles).
        PS = ctypes.POINTER(CSparseCSC)
        PO = ctypes.POINTER(PVoid)
        self.sparse_cholesky_factor = bind("sparse_cholesky_factor", I, [PS, I, PO, PZ])
        self.sparse_ldlt_factor = bind("sparse_ldlt_factor", I, [PS, PO, PZ])
        self.sparse_lu_factor = bind("sparse_lu_factor", I, [PS, PO, PZ])
        self.sparse_qr_factor = bind("sparse_qr_factor", I, [PS, PO, PZ])
        self.sparse_factor_solve = bind("sparse_factor_solve", I, [PVoid, PT, PT])
        self.sparse_factor_free = bind("sparse_factor_free", RNone, [PVoid])

        # Dense spectral decompositions.  ``values``/``s`` are real (R) for
        # eigen_sym and svd_factor; eigen_general writes complex values, and
        # is exported only for complex types and real f32/f64.
        self.eigen_sym = bind("eigen_sym", I, [PVoid, PM, PR, PM, I, I, SZ, PZ])
        self.svd_factor = bind("svd_factor", I, [PVoid, PM, PM, PR, PM, I, SZ, PZ])
        if info.is_complex or info.tag in ("f32", "f64"):
            self.eigen_general = bind(
                "eigen_general", I, [PVoid, PM, PVoid, PM, SZ, PZ]
            )
        else:
            self.eigen_general = None


_TYPE_INFO = {
    "f16": TypeInfo(
        "f16", np.float16, np.float16, ctypes.c_uint16, ctypes.c_uint16, is_f16=True
    ),
    "f32": TypeInfo("f32", np.float32, np.float32, ctypes.c_float, ctypes.c_float),
    "f64": TypeInfo("f64", np.float64, np.float64, ctypes.c_double, ctypes.c_double),
    "c32": TypeInfo(
        "c32",
        np.complex64,
        np.float32,
        CComplexF32,
        ctypes.c_float,
        is_complex=True,
    ),
    "c64": TypeInfo(
        "c64",
        np.complex128,
        np.float64,
        CComplexF64,
        ctypes.c_double,
        is_complex=True,
    ),
}


def _add_wide_types():
    """Map NumPy longdouble/clongdouble to f80/f128/c80/c128 when layouts match."""
    dt = np.dtype(np.longdouble)
    if dt == np.dtype(np.float64) or dt.itemsize != 16:
        return
    try:
        fi = np.finfo(dt)
    except (ValueError, TypeError):
        return
    if fi.nmant == 63 and fi.maxexp == 16384:
        tag, ctag = "f80", "c80"
    elif fi.nmant == 112 and fi.maxexp == 16384:
        tag, ctag = "f128", "c128"
    else:
        return
    _TYPE_INFO[tag] = TypeInfo(
        tag,
        dt,
        dt,
        ctypes.c_longdouble,
        ctypes.c_longdouble,
        is_wide=True,
    )
    cdt = np.dtype(np.clongdouble)
    if cdt == np.dtype(np.complex128) or cdt == np.dtype(np.complex64):
        return
    if cdt.itemsize != 2 * dt.itemsize:
        return
    _TYPE_INFO[ctag] = TypeInfo(
        ctag,
        cdt,
        dt,
        CComplexLongDouble,
        ctypes.c_longdouble,
        is_complex=True,
        is_wide=True,
    )


_add_wide_types()

# NumPy dtypes supported by the wrapper.  Order matters for promotion.
SUPPORTED_DTYPES = tuple(info.dtype for info in _TYPE_INFO.values())

_DTYPE_TO_TAG = {info.dtype: tag for tag, info in _TYPE_INFO.items()}

_DEFAULT_LIB_NAMES = (
    "libjabr.so",
    "libjabr.dylib",
    "jabr.dll",
    "libjabr.dll",
)


def normalize_dtype(dtype):
    """Normalize a NumPy dtype or scalar type to a supported dtype."""
    if isinstance(dtype, str):
        # Allow the C ABI scalar tags as convenient aliases.
        if dtype in _TYPE_INFO:
            return _TYPE_INFO[dtype].dtype
    dt = np.dtype(dtype)
    if dt not in _DTYPE_TO_TAG:
        names = ", ".join(sorted(info.dtype.name for info in _TYPE_INFO.values()))
        raise TypeError(f"unsupported dtype {dt!r}; supported dtypes are {names}")
    return dt


def promote_dtype(arrays, dtype=None):
    """Choose a supported working dtype for a group of array-like inputs."""
    if dtype is not None:
        return normalize_dtype(dtype)
    dtypes = []
    for arr in arrays:
        d = np.asarray(arr).dtype
        dtypes.append(d)
    if not dtypes:
        return np.dtype(np.float64)
    rt = np.result_type(*dtypes)
    if rt in _DTYPE_TO_TAG:
        return rt
    if rt.kind == "c":
        if rt.itemsize <= 8:
            return np.dtype(np.complex64)
        raise TypeError(
            f"complex dtype {rt!r} is not supported; cast to complex128/complex64 "
            "or enable the matching libjabr complex type"
        )
    if rt.kind == "f":
        if rt in (np.dtype(np.float16), np.dtype(np.float32), np.dtype(np.float64)):
            return rt
        raise TypeError(
            f"dtype {rt!r} is not supported; cast to float64/float32 or enable "
            "the matching libjabr wide type"
        )
    # Integers, bools and other non-floating inputs are computed in float64.
    return np.dtype(np.float64)


def promote_complex_scalar(dtype, value):
    """Promote ``dtype`` when a complex scalar is used with a real array."""
    if not isinstance(value, complex) and not np.iscomplexobj(value):
        return dtype
    if dtype.kind == "c":
        return dtype
    if dtype in (np.dtype(np.float16), np.dtype(np.float32)):
        return np.dtype(np.complex64)
    if dtype == np.dtype(np.float64):
        return np.dtype(np.complex128)
    cdt = np.dtype(np.clongdouble)
    if dtype == np.dtype(np.longdouble) and cdt in _DTYPE_TO_TAG:
        return cdt
    # Never drop to complex128 silently: that would lose the array's precision.
    raise TypeError(
        f"a complex scalar needs the complex counterpart of {dtype}, which this "
        "libjabr does not provide; convert the array explicitly"
    )


def _env_flag(name, default=False):
    # Unset or blank means the default; an unrecognized value (a typo such as
    # "flase") is an error rather than silently ignored, as in every binding.
    raw = os.environ.get(name) or ""
    value = raw.strip().lower()
    if not value:
        return default
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    # OSError, like the loader's other configuration failures.
    raise OSError(
        f"{name}={raw!r} is not a boolean (use 1/true/yes/on or 0/false/no/off)"
    )


def _find_and_load_shared(env_path=None):
    """Load ``libjabr``, auto-building a source checkout when needed."""
    errors = []
    build_error = None

    def try_load(path, label=None):
        nonlocal errors
        path_s = str(path)
        try:
            cdll = ctypes.CDLL(path_s)
            return cdll, path_s
        except OSError as exc:
            errors.append(f"{label or path_s}: {exc}")
            return None, None

    if env_path:
        p = Path(env_path)
        if (
            not p.exists()
            and os.sep not in env_path
            and (os.altsep is None or os.altsep not in env_path)
        ):
            # A bare soname passed through JABR_LIB: let the dynamic loader
            # search its standard paths.
            cdll, loaded = try_load(env_path)
            if cdll is not None:
                return cdll, loaded
            raise OSError(
                f"cannot load libjabr from JABR_LIB={env_path!r}: "
                + (errors[-1] if errors else "unknown error")
            )
        if p.is_dir():
            # A directory holding libjabr, as in the other loaders.
            found = next(
                (p / n for n in _build.lib_filenames() if (p / n).is_file()), None
            )
            if found is None:
                raise OSError(f"JABR_LIB={env_path!r} does not contain libjabr")
            p = found
        if not p.is_file():
            raise OSError(f"JABR_LIB points to {env_path!r}, which does not exist")
        # An absolute path: dlopen would search the system library paths for
        # a bare name such as "libjabr.so" instead of using this file.
        cdll, loaded = try_load(p.absolute())
        if cdll is None:
            raise OSError(
                f"cannot load libjabr from JABR_LIB={env_path!r}: {errors[-1]}"
            )
        return cdll, loaded

    # A bundled copy inside an installed wheel takes precedence, unless
    # JABR_NATIVE_DIR names the tree to use (find_native_dir validates it).
    pkg_dir = Path(__file__).resolve().parent
    bundled = pkg_dir / "_lib"
    names = (
        () if (os.environ.get("JABR_NATIVE_DIR") or "").strip() else _DEFAULT_LIB_NAMES
    )
    for name in names:
        p = bundled / name
        if p.is_file():
            cdll, loaded = try_load(p)
            if cdll is not None:
                return cdll, loaded
            # The wheel's own library is the one to use: never silently fall
            # back to an unrelated system libjabr when it cannot load.
            raise OSError(f"cannot load the bundled libjabr: {errors[-1]}")

    # Source checkout: python/jabr/_lib.py -> repo/native/zig-out/lib.
    try:
        native = _build.find_native_dir()
    except RuntimeError as exc:
        # Reported like the loader's other failures (OSError).
        raise OSError(str(exc)) from exc
    if native is not None:
        lib = _build.native_lib_path(native)
        auto_build = _env_flag("JABR_AUTO_BUILD", True)
        force_rebuild = _env_flag("JABR_REBUILD", False)
        # A blank JABR_TYPES counts as unset (all types), as in the other bindings.
        explicit_types = (os.environ.get("JABR_TYPES") or "").strip() or None
        needs_build = not lib.is_file()
        if auto_build and force_rebuild:
            needs_build = True
        if auto_build and not needs_build:
            # Rebuild when the Zig sources are newer or the recorded types lack
            # a requested one (every type when JABR_TYPES is unset: another
            # binding may have built a library without types this one uses).
            try:
                needs_build = not _build.library_is_fresh(explicit_types, native)
            except ValueError as exc:
                raise OSError(str(exc)) from exc
        if auto_build and needs_build:
            # Keep every type the existing library exports, so a rebuild never
            # drops types another binding sharing native/ relies on.
            build_types = explicit_types
            if explicit_types and lib.is_file():
                try:
                    have = _build.record_types(_build.marker_path(native))
                    want = set(_build.normalize_types(explicit_types).split(","))
                    build_types = _build.normalize_types(",".join(sorted(have | want)))
                except (OSError, ValueError):
                    build_types = explicit_types
            try:
                built = _build.build_library(
                    types=build_types,
                    force=force_rebuild or not lib.is_file(),
                )
                lib = Path(built)
            except _build.RequestedZigError as exc:
                raise OSError(str(exc)) from exc
            except Exception as exc:
                build_error = exc
                # A needed rebuild that fails is an error, never a reason to
                # run the existing, older library; JABR_AUTO_BUILD=0 uses it
                # as is.
                if lib.is_file():
                    raise OSError(
                        f"rebuilding {lib} failed (set JABR_AUTO_BUILD=0 to use "
                        f"the existing library as is): {exc}"
                    ) from exc
        if lib.is_file():
            # Also when automatic builds are off: a library lacking a type that
            # JABR_TYPES explicitly requests is reported at load time.
            if explicit_types and build_error is None:
                try:
                    missing = _build.missing_types(explicit_types, native)
                except ValueError as exc:
                    raise OSError(str(exc)) from exc
                if missing:
                    raise OSError(
                        f"{lib} was not built for JABR_TYPES={explicit_types} "
                        f"(missing {','.join(missing)}); rebuild it with "
                        f"`jabr-build --types {explicit_types}` or enable "
                        "JABR_AUTO_BUILD"
                    )
            cdll, loaded = try_load(lib)
            if cdll is not None:
                return cdll, loaded
            # Do not silently fall back to an unrelated system libjabr.
            detail = (
                f"\nAutomatic Zig build failed: {build_error}" if build_error else ""
            )
            raise OSError(
                f"could not load {lib}:\n  " + "\n  ".join(errors) + detail
            ) from build_error
        elif build_error is not None:
            # Do not silently fall back to an unrelated system libjabr.
            raise OSError(
                f"automatic Zig build of libjabr failed: {build_error}\nFix the Zig "
                "installation (0.17+), build manually, or set JABR_LIB."
            ) from build_error
        else:
            # Jabr's native/ tree is here but not built (automatic builds are
            # off): never silently load an unrelated system libjabr instead.
            raise OSError(
                f"libjabr has not been built in {native}; run `zig build lib` there, "
                "enable JABR_AUTO_BUILD, or set JABR_LIB"
            )

    # System loader (e.g. libjabr installed in /usr/local/lib).
    found = ctypes.util.find_library("jabr")
    if found:
        cdll, loaded = try_load(found, label=found)
        if cdll is not None:
            return cdll, loaded
        # find_library may return a bare name; also try CDLL(found) directly.
        try:
            return ctypes.CDLL(found), found
        except OSError as exc:
            errors.append(f"{found}: {exc}")

    detail = ""
    if build_error is not None:
        detail += (
            "\nAutomatic Zig build failed: "
            f"{build_error}\nFix the Zig installation (0.17+) or build manually."
        )
    if errors:
        detail += "\nTried:\n  " + "\n  ".join(errors)
    raise OSError(
        "could not load libjabr. Build the Zig library automatically with "
        "`jabr-build --types all` (or `zig build lib` in the repository's "
        "native/ directory, requires Zig 0.17+), or point the JABR_LIB "
        "environment variable at an existing shared library." + detail
    )


def _close_library(cdll) -> None:
    handle = getattr(cdll, "_handle", None)
    if not handle:
        return
    try:
        if os.name == "nt":
            ctypes.windll.kernel32.FreeLibrary(ctypes.c_void_p(handle))
        else:
            import _ctypes

            _ctypes.dlclose(handle)
    except (AttributeError, OSError):
        pass


class Library:
    """Loaded ``libjabr`` shared library."""

    def __init__(self):
        # A blank JABR_LIB counts as unset; surrounding whitespace is dropped.
        self.cdll, self.path = _find_and_load_shared(
            (os.environ.get("JABR_LIB") or "").strip() or None
        )
        try:
            self._init_loaded()
        except BaseException:
            # Unload it on any failure (a missing symbol, a wrong ABI), so a
            # later attempt (after a rebuild) loads the new library rather
            # than this cached image.
            if self.cdll is not None:
                _close_library(self.cdll)
                self.cdll = None
            raise

    def _init_loaded(self):
        self.cdll.jabr_version.argtypes = []
        self.cdll.jabr_version.restype = ctypes.c_int
        version = int(self.cdll.jabr_version())
        if version != ABI_VERSION:
            raise RuntimeError(
                f"libjabr at {self.path} has ABI version {version}; "
                f"Jabr's Python wrapper expects version {ABI_VERSION}. "
                "Rebuild it with `jabr-build --force` (or `zig build lib` in "
                "native/)."
            )
        self.cdll.jabr_has_type.argtypes = [ctypes.c_char_p]
        self.cdll.jabr_has_type.restype = ctypes.c_int
        self.cdll.jabr_status_string.argtypes = [ctypes.c_int]
        self.cdll.jabr_status_string.restype = ctypes.c_char_p
        self._functions = {}
        self._types = {}
        self._types_lock = threading.Lock()
        self._has_type_cache = {}

    def has_type(self, tag):
        """Whether the given C ABI scalar tag (``f64``, ``c64``, ...)."""
        if tag in self._has_type_cache:
            return self._has_type_cache[tag]
        result = bool(self.cdll.jabr_has_type(tag.encode("ascii")))
        self._has_type_cache[tag] = result
        return result

    def available_tags(self):
        return [tag for tag in _TYPE_INFO if self.has_type(tag)]

    def status_string(self, status):
        text = self.cdll.jabr_status_string(int(status))
        return text.decode("utf-8", "replace") if text is not None else "unknown"

    def bind(self, tag, name, restype, argtypes):
        key = (tag, name)
        fn = self._functions.get(key)
        if fn is not None:
            return fn
        symbol = f"jabr_{tag}_{name}"
        try:
            fn = getattr(self.cdll, symbol)
        except AttributeError:
            raise AttributeError(
                f"libjabr at {self.path} does not export {symbol}; "
                "the library may be out of date (rebuild with `zig build lib`)."
            ) from None
        fn.argtypes = argtypes
        fn.restype = restype
        self._functions[key] = fn
        return fn

    def type_info(self, dtype):
        dt = normalize_dtype(dtype)
        return _TYPE_INFO[_DTYPE_TO_TAG[dt]]

    def get_type(self, dtype):
        info = self.type_info(dtype)
        tag = info.tag
        with self._types_lock:
            typ = self._types.get(tag)
            if typ is None:
                if not self.has_type(tag):
                    raise RuntimeError(
                        f"libjabr at {self.path} was built without {tag} kernels. "
                        "Rebuild with `zig build lib -Dtypes=all` (or include "
                        f"{tag} in -Dtypes=...)."
                    )
                typ = _LibType(tag)
                self._types[tag] = typ
            return typ


_library = None
_library_lock = threading.Lock()


def _load_library():
    global _library
    lib = _library
    if lib is not None:
        return lib
    with _library_lock:
        if _library is None:
            _library = Library()
        return _library


def loaded_library():
    """Return the cached :class:`Library`, loading it if necessary."""
    return _load_library()


def libpath():
    """Filesystem path of the loaded ``libjabr`` shared library."""
    return loaded_library().path


def has_type(dtype_or_tag):
    """Whether the loaded library contains kernels for a dtype or tag."""
    lib = loaded_library()
    if isinstance(dtype_or_tag, str):
        if dtype_or_tag in _TYPE_INFO:
            return lib.has_type(dtype_or_tag)
        if dtype_or_tag in ("f80", "f128", "c16", "c80", "c128"):
            # C ABI tags with no Python/NumPy dtype mapping on this platform.
            return lib.has_type(dtype_or_tag)
        return False
    try:
        info = lib.type_info(dtype_or_tag)
    except TypeError:
        return False
    return lib.has_type(info.tag)


def available_dtypes():
    """NumPy dtypes whose kernels are compiled into the loaded library."""
    lib = loaded_library()
    return tuple(_TYPE_INFO[tag].dtype for tag in _TYPE_INFO if lib.has_type(tag))


def available_tags():
    """C ABI scalar type tags compiled into the loaded library."""
    return tuple(loaded_library().available_tags())


def raise_status(status, what="jabr", info=0):
    """Raise the Python exception matching a ``jabr_status`` code."""
    status = int(status)
    if status == STATUS_OK:
        return
    lib = loaded_library()
    message = lib.status_string(status)
    if status == STATUS_OUT_OF_MEMORY:
        raise MemoryError(f"{what}: {message}")
    if status == STATUS_DIMENSION_MISMATCH:
        raise DimensionMismatch(f"{what}: {message}")
    if status == STATUS_INVALID_THREAD_COUNT:
        raise InvalidThreadCount(f"{what}: {message}")
    if status == STATUS_INVALID_ARGUMENT:
        raise InvalidArgument(f"{what}: {message}")
    if status == STATUS_SINGULAR:
        raise SingularError(f"{what}: {message}", info=info)
    if status == STATUS_NOT_POSITIVE_DEFINITE:
        raise PosDefError(f"{what}: {message}", info=info)
    if status == STATUS_NO_CONVERGENCE:
        raise ConvergenceError(f"{what}: {message}", info=info)
    raise JabrError(f"{what}: unknown status {status} ({message})")


def check_threads(threads):
    if threads is None:
        return 1
    if isinstance(threads, bool) or not isinstance(threads, (int, np.integer)):
        raise TypeError("threads must be a positive integer")
    threads = int(threads)
    if threads < 1:
        raise ValueError("threads must be >= 1")
    return threads


class Workspace:
    """Packing buffers and worker pool for one scalar type.

    A workspace serves one call at a time; calls through the same object are
    serialized with a lock.  Use one workspace per concurrent thread for
    parallel calls from multiple Python threads.  ``max_threads`` bounds the
    ``threads`` argument of level-3 kernels and factorizations.
    """

    def __init__(self, dtype=np.float64, max_threads=None):
        lib = loaded_library()
        self._lib = lib
        self.dtype = normalize_dtype(dtype)
        self._type = lib.get_type(self.dtype)
        self._info = self._type.info
        if max_threads is None:
            max_threads = max(1, min(os.cpu_count() or 1, 16))
        if isinstance(max_threads, bool) or not isinstance(
            max_threads, (int, np.integer)
        ):
            raise TypeError("max_threads must be a positive integer")
        max_threads = int(max_threads)
        if max_threads < 1:
            raise InvalidArgument("max_threads must be >= 1")
        out = ctypes.c_void_p()
        status = self._type.api.workspace_create(
            ctypes.c_size_t(max_threads), ctypes.byref(out)
        )
        raise_status(status, "workspace_create")
        if not out.value:
            raise JabrError("workspace_create returned a null workspace")
        self._ptr = out.value
        self._max_threads = max_threads
        self._lock = threading.RLock()
        self._closed = False

    @property
    def max_threads(self):
        return self._max_threads

    @property
    def closed(self):
        return self._closed

    @property
    def _api(self):
        return self._type.api

    def _check_open(self):
        if self._closed or not self._ptr:
            raise ClosedWorkspaceError("the Jabr workspace is closed")

    def close(self):
        with self._lock:
            if self._closed:
                return
            ptr = self._ptr
            self._ptr = 0
            self._closed = True
        if ptr:
            self._type.api.workspace_destroy(ctypes.c_void_p(ptr))

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        try:
            ptr = getattr(self, "_ptr", 0)
            closed = getattr(self, "_closed", True)
            if ptr and not closed:
                self.close()
        except Exception:
            pass

    def __repr__(self):
        state = "closed" if self._closed else f"max_threads={self._max_threads}"
        return f"Workspace(dtype={self.dtype.name}, {state})"


_default_workspaces = {}
_default_workspaces_lock = threading.Lock()


def default_workspace(dtype):
    """Return a shared per-dtype workspace used when none is supplied."""
    dt = normalize_dtype(dtype)
    with _default_workspaces_lock:
        ws = _default_workspaces.get(dt)
        if ws is None or ws.closed:
            ws = Workspace(dt)
            _default_workspaces[dt] = ws
        return ws


def resolve_workspace(workspace, dtype):
    """Use ``workspace`` if given (checking dtype), else the default one."""
    dt = normalize_dtype(dtype)
    if workspace is None:
        return default_workspace(dt)
    if not isinstance(workspace, Workspace):
        raise TypeError("workspace must be a jabr.Workspace or None")
    workspace._check_open()
    if workspace.dtype != dt:
        raise ValueError(
            f"workspace dtype {workspace.dtype.name} does not match "
            f"the operation dtype {dt.name}; create a matching Workspace"
        )
    return workspace
