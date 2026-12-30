# Jabr for Python

NumPy-friendly Python bindings to **Jabr**, the self-contained Zig matrix
algebra library (`libjabr`).  It provides BLAS levels 1–3, dense Cholesky,
LDLᵀ, LU, QR and LQ factorizations, structured/packed views, NumPy/SciPy-style
linear algebra functions, and a Julia `LinearAlgebra`-inspired API layer
(`jabr.LinearAlgebra`) — all backed by Zig kernels without calling a host BLAS
or LAPACK.

## Install

Any standard Python package manager works (pip, uv, Poetry 2, PDM, ...):

```sh
# from the repository root (packs Python + native/build.zig sources)
pip install .

# or from the python/ directory
pip install ./python

# editable development install
pip install -e .

# examples with other package managers (all read the same PEP 621 pyproject)
uv pip install .
pdm install
poetry install            # Poetry 2+ (PEP 621)
```

Building from source needs **Zig 0.17+** unless a prebuilt
`native/zig-out/lib/libjabr.*` already exists; the build hook bundles the
shared library into the wheel for the local platform, so any architecture Zig
supports works.  You can also point `JABR_LIB` at an existing `libjabr` shared
library.  `JABR_TYPES` selects the scalar types passed to
`zig build lib -Dtypes=...`; the default is `all`, matching every scalar type
exported by the Zig C ABI (use e.g. `JABR_TYPES=f32,f64,c32,c64` to restrict
the build).

The only runtime dependency is NumPy (`scipy` and `torch` are optional and are
detected at runtime when their arrays are passed in).  The package installs a
`jabr-build` command (`jabr-build --types all --force`, also
`python -m jabr.build`) to rebuild the native library later; environment
variables mirror the Julia workflow (`JABR_TYPES`, `JABR_ZIG`, `JABR_LIB`,
`JABR_AUTO_BUILD`, `JABR_REBUILD`).

## Quick start

```python
import numpy as np
import jabr

A = np.array([[4.0, 1.0], [1.0, 3.0]])
b = np.array([1.0, 2.0])

x = jabr.solve(A, b)              # NumPy-style function
F = jabr.CholeskyFactor(A)        # Zig factor object
print(F.L, F.det(), F.solve(b))

# jabr.array returns a numpy.ndarray subclass whose @ uses Zig GEMM.
B = jabr.array(A)
print(B @ B)
```

See the Python guide in the repository documentation (`docs/python/`) for
arrays and interop, operations/BLAS, factorizations, and a complete example.

## License and API provenance

This package is MIT-licensed (see `LICENSE`) and all implementation code in
`python/jabr/` was written from scratch for Jabr. Factor objects, accessors and
solve semantics follow Jabr's own Julia/Zig API in this MIT repository (which
in turn follows Julia's MIT-licensed `LinearAlgebra` conventions). The
array-function style is NumPy-style for user familiarity and array
interoperability; NumPy and SciPy are permissively licensed (BSD-3-Clause, not
copyleft) and are optional interoperability/format targets rather than
dependencies, and no source code from them is copied or linked into `jabr`.
No GPL or copyleft library was used as API inspiration or consulted for the
implementation.
