# Python quick start

The Python package (`jabr`) wraps the Zig `libjabr` library through its C ABI
with a NumPy-style API: NumPy arrays and other common Python array objects are
accepted directly, results are row-major NumPy arrays, and pivots/permutations
are 0-based.

## Requirements

- **Python 3.9+**
- **NumPy** (the only runtime dependency; SciPy and PyTorch are optional)
- **Zig 0.17+** to build `libjabr` from source (the package builds it
  automatically when a prebuilt library is not present)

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
Windows works without extra setup. If no prebuilt
`native/zig-out/lib/libjabr.*` exists, the hook runs
`zig build lib -Dtypes=...` in `native/` using `zig` from `PATH` (or
`JABR_ZIG`). The default is `all` — every scalar type exported by the Zig C
ABI (`f16`, `f32`, `f64`, `f80`, `f128`, `c16`, `c32`, `c64`, `c80`, `c128`).
Set `JABR_TYPES` to restrict the build when a smaller wheel is desired:

```sh
JABR_TYPES=f32,f64 python -m pip install .
# or build/rebuild in an existing checkout:
jabr-build --types all --force
```

`JABR_LIB` can point at an existing shared library instead. The same
`native/zig-out/lib/.jabr-types` marker as the Julia package records the
compiled types. Importing a source checkout with no library at all also builds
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
3. [Dense factorizations](factorizations.md): `CholeskyFactor`, `LDLTFactor`,
   `LUFactor`, `QRFactor`, `LQFactor`, `TriangularFactor`, transposed solves,
   `bunchkaufman`/`factorize`/`logdet`/`logabsdet`, and NumPy/SciPy helpers.
4. [Julia `LinearAlgebra`-inspired API](linearalgebra.md): `jabr.LinearAlgebra`,
   `Matrix`, Julia-style factor constructors and the Julia-to-Python mapping.
5. [Full Python example](examples.md): one complete runnable program.

## License and provenance

The Python package is MIT-licensed. Its implementation was written from
scratch; factor objects and solve semantics follow Jabr's own MIT-licensed
Julia/Zig API (matching Julia's MIT-licensed `LinearAlgebra` conventions), and
NumPy-style function conventions are used for array interoperability. NumPy
and SciPy are permissively licensed (BSD-3-Clause, not copyleft) and are
optional interop/compatibility targets, not dependencies; no GPL or copyleft
library was used as inspiration or consulted.
