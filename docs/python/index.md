# Python quick start

The Python package (`jabr`) wraps the Zig `libjabr` library through its C ABI
with a NumPy-style API: NumPy arrays and other common Python array objects are
accepted directly, results are row-major NumPy arrays, and pivots/permutations
are 0-based.

## Requirements

- **Python 3.9+**
- **NumPy** (the only runtime dependency; SciPy and PyTorch are optional)
- **Nothing else**: `pip install` builds `libjabr` with the Zig release Jabr
  pins (about 55 MB, or 100 MB on Windows; downloaded once into the user cache (or `JABR_CACHE_DIR`, a directory only you can write to) and checked against its
  SHA-256 in `native/tools/zig-pins.txt`); set `JABR_ZIG` to use your own Zig
  0.17+, or `JABR_ZIG_DOWNLOAD=0` to use the `zig` on `PATH`. A prebuilt library
  can be selected with `JABR_LIB`.

Any PEP 517 Python package manager works (pip, uv, Poetry 2, PDM, ...). From
the repository root:

```sh
python -m pip install .
# or from the python/ directory
python -m pip install ./python
# editable development install
python -m pip install -e .
# examples with other package managers
uv pip install .
pdm install
```

The install hook bundles `libjabr` into the wheel for the local platform, so
any architecture Zig 0.17 supports (x86-64, aarch64, ...) on Linux, macOS or
Windows works without extra setup. The hook runs
`zig build lib -Dtypes=... -Dcpu=baseline` in `native/` using the pinned Zig
(or `JABR_ZIG`; `zig` on `PATH` with `JABR_ZIG_DOWNLOAD=0`), into its own `native/zig-out/wheel-<cpu>-<types>`
prefix. A wheel can be installed on other machines, so the library targets
Zig's portable baseline CPU; set `JABR_ZIG_CPU=native` for a faster wheel
used only on the build machine. The host-CPU library in `native/zig-out/lib`
is bundled only when `JABR_LIB` names it; for package builds `JABR_LIB` must
be an absolute path, since the build may run in a temporary directory. Build
an sdist from the repository root, not from `python/`, so it includes the Zig
sources (`python -m build --wheel python/` still builds a wheel there). The default is `all` — every scalar type exported by the Zig C
ABI (`f16`, `f32`, `f64`, `f80`, `f128`, `c16`, `c32`, `c64`, `c80`, `c128`).
Set `JABR_TYPES` to restrict the build when a smaller wheel is desired:

```sh
JABR_TYPES=f32,f64 python -m pip install .
# or build/rebuild in an existing checkout:
jabr-build --types all --force
```

`JABR_LIB` can point at an existing shared library instead. Zig records the
compiled types in `native/zig-out/lib/libjabr.types`, the same record the Julia
package reads. Importing a source checkout with no library at all also builds
it automatically when Zig is available (`JABR_AUTO_BUILD=0` disables this,
`JABR_REBUILD=1` forces a rebuild on import). `jabr.libpath()`,
`jabr.available_tags()`, `jabr.has_type(...)` and `jabr.available_dtypes()`
report what was loaded.

## Try your first matrix product

```python
import numpy as np
import jabr

A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])   # 2x3, row-major
B = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])   # 3x2, row-major
C = jabr.matmul(A, B)
print(C)                                            # [[ 4.  5.] [10. 11.]]

# jabr.array returns a numpy.ndarray subclass whose @ uses Zig GEMM.
print(jabr.array(A) @ B)

# Dense factorization objects use the Zig factorization kernels.
F = jabr.CholeskyFactor(A @ A.T + np.eye(2))
print(F.L, F.det(), F.solve(C[:, 0]))
```

The rest of the guide covers:

1. [Arrays, interop and workspaces](arrays.md): `jabr.array`/`asarray`,
   structured/packed views, NumPy/SciPy/PyTorch/... inputs, dtypes, layouts,
   the Zig build controls.
2. [Operations and BLAS](operations.md): NumPy-style functions and operators,
   in-place `mul`/`ldiv`/`rdiv`, more norm variants, explicit BLAS levels 1–3,
   band and packed routines.
3. [Dense and sparse factorizations](factorizations.md): `CholeskyFactor`, `LDLTFactor`,
   `LUFactor`, `QRFactor`, `LQFactor`, `TriangularFactor`, transposed solves,
   `bunchkaufman`/`factorize`/`logdet`/`logabsdet`, eigen/SVD decompositions
   (`EigenFactor`, `SVDFactor`, `eig`/`eigh`/`svd`, ...), and NumPy/SciPy
   helpers.
4. [Julia `LinearAlgebra`-inspired API](linearalgebra.md): `jabr.LinearAlgebra`,
   `Matrix`, Julia-style factor constructors and the Julia-to-Python mapping.
5. [Full Python example](examples.md): one complete runnable program.

## License

This wrapper and Jabr are MIT-licensed (see [LICENSE](../../python/LICENSE)).
