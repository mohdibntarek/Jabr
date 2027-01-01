# Arrays, interop and workspaces

The Python layer is a thin ctypes wrapper over the C ABI of the Zig library;
it follows Zig's 0-based indexing and row-major convention. NumPy arrays are
the native currency, and `jabr.array` / `jabr.asarray` return
`jabr.ndarray`, a subclass of `numpy.ndarray` whose `@` operator dispatches
to the Zig GEMM/GEMV kernels.

```python
import numpy as np
import jabr

A = jabr.array([[1.0, 2.0], [3.0, 4.0]])   # NumPy array() semantics (copies)
B = jabr.asarray(A)                         # shares A's memory
C = B @ A                                   # Zig GEMM, returns jabr.ndarray
print(C.H)                                  # conjugate transpose (row-major)
```

## NumPy-style arrays

| Helper | Behavior |
|---|---|
| `jabr.array(obj, dtype=None, copy=True, order="K")` | Like `numpy.array`, returning `jabr.ndarray` (a `numpy.ndarray` subclass). |
| `jabr.asarray(obj, dtype=None, order=None, copy=None)` | Like `numpy.asarray`, zero-copy when possible; supports NumPy 2's `copy=` keyword (`copy=False` also refuses to densify a structured view or SciPy sparse matrix). |
| `arr.to_numpy(copy=False)` | Return a plain `numpy.ndarray` (shares memory when possible). |
| `arr.H` | Conjugate transpose as a row-major `jabr.ndarray`. |
| `arr.T` | NumPy transpose view (still a `jabr.ndarray`). |

`jabr.ndarray` is a real NumPy array, so it works with indexing, slicing,
broadcasting and NumPy reductions. Elementwise `*` keeps NumPy semantics;
`@` calls `jabr.matmul`. `jabr.matmul(A, B)` accepts plain NumPy arrays too
and returns a `jabr.ndarray` (still `isinstance(..., numpy.ndarray)`).

## Supported scalar types

`libjabr` exports per-type kernels selected at build time. Python maps the
NumPy dtypes:

| NumPy dtype | C ABI tag | Notes |
|---|---|---|
| `float16` | `f16` | only if built with `f16` |
| `float32` | `f32` | included in the default build (`-Dtypes=all`) |
| `float64` | `f64` | included in the default build |
| `complex64` | `c32` | included in the default build (`-Dtypes=all`); can be restricted with `JABR_TYPES` |
| `complex128` | `c64` | included in the default build (`-Dtypes=all`); can be restricted with `JABR_TYPES` |
| `longdouble` | `f80` or `f128` | optional, when NumPy's `longdouble` layout matches the C ABI type (e.g. x87 `f80` on x86-64) and it is compiled |
| `clongdouble` | `c80` or `c128` | optional companion of `longdouble` when its layout matches and it is compiled |

The default Python packaging build compiles **all** scalar types supported
by Zig (`-Dtypes=all`). Use `JABR_TYPES` (for example
`JABR_TYPES=f32,f64,c32,c64`) to restrict the build, or
`jabr-build --types all --force` to rebuild in a source checkout.
`jabr.has_type(np.complex128)` (or a tag such as `"c64"`) checks a build,
`jabr.available_tags()` lists mapped tags, and
`jabr.available_dtypes()` lists NumPy dtypes. Missing kernels raise a clear
error when an operation needs them. An explicit real `dtype=` for complex data
raises `TypeError` everywhere (NumPy would only warn and drop the imaginary
parts); pass a complex dtype or take `x.real` yourself. Arrays with
integer/bool dtypes are promoted to `float64`; mixed dtypes follow NumPy promotion. On platforms where
`longdouble` is just `float64` it maps to `f64`; unsupported wide layouts are
rejected explicitly.

## Interoperability with other libraries

Operations accept anything that can be converted to a NumPy array:

- **NumPy ndarrays** (including `np.matrix` and views) — always passed to
  libjabr zero-copy; Jabr never copies a caller array behind your back.
  A matrix needs unit stride along one axis and a positive whole-element
  stride along the other that is at least that axis' length (row-major or
  column-major with a leading dimension): C/F-contiguous arrays, transposes
  (`A.T`) and slices such as `A[::2, :3]` or `A[:, 1:3]` qualify. A vector
  may have any nonzero whole-element stride, including negative ones
  (`x[::-2]`). Layouts the C ABI cannot describe raise `jabr.InvalidArgument`
  naming the explicit fix: doubly-strided (`A[::2, ::2]`), negative-stride or
  broadcast matrices and zero-stride vectors (`np.ascontiguousarray(x)`),
  non-native byte order (`x.astype(x.dtype.newbyteorder('='))`) and
  misaligned or packed-record fields (`np.ascontiguousarray(x)`). For an
  operand updated in place, work on the converted array and copy the result
  back yourself.
- **PyTorch CPU tensors** (`torch.Tensor`) — viewed through `Tensor.numpy()`
  without copying (tensors that require grad are detached, which shares
  storage), so in-place updates reach the tensor. CUDA/other-device tensors
  raise (`t.cpu()` explicitly), as do lazy conjugate and negative views
  (`t.resolve_conj()` / `t.resolve_neg()`), since materializing them would
  copy and silently lose an update. Results are NumPy arrays; use
  `torch.from_numpy(result)` (zero-copy) to return to PyTorch.
- **SciPy sparse matrices/arrays** — densified with `toarray()` when passed to
  a dense operation; dense results plug straight into `scipy.linalg` and the
  SciPy BLAS wrappers.
- **CuPy arrays** — rejected (device memory); call `.get()` explicitly.
- **JAX arrays, Python lists/tuples, `memoryview`, `array.array`, `bytes`** —
  converted with `numpy.asarray`.

```python
import numpy as np
import jabr

# Fortran-order, transposed and leading-dimension views are fed to Zig without
# copies; layouts the C ABI cannot describe raise jabr.InvalidArgument.
F = np.asfortranarray(np.array([[1.0, 2.0], [3.0, 4.0]]))
assert np.allclose(jabr.matmul(F, F.T), F @ F.T)

# Strided vectors (including negative strides) keep BLAS semantics.
x = np.arange(5.0)[::-1]
assert np.isclose(jabr.dot(x, x), x @ x)

# out= is written directly: it must have exactly the result dtype (no
# same_kind casting) and a describable layout such as Fortran order.
out = np.zeros((2, 2), order="F")
jabr.matmul(F, F, out=out)
```

The output arrays are row-major (C-contiguous) by default, matching the
row-major API convention. Pivots, permutations and index results such as
`jabr.iamax` are 0-based.

## Structured views and packed storage

Structured views carry structure metadata into the Zig kernels without
copying the underlying dense buffer (`.data`):

```python
import numpy as np
import jabr

A = np.array([[4.0, 1.0], [1.0, 3.0]])
S = jabr.Symmetric(A, uplo="U")           # reads only the upper triangle
Hdata = np.array([[2.0, 1.0 + 1.0j], [1.0 - 1.0j, 3.0]])
H = jabr.Hermitian(Hdata, uplo="L")       # complex Hermitian
T = jabr.UpperTriangular(np.triu(A))      # .T / .H / .conj() are views
U = jabr.UnitLowerTriangular(A)           # implicit unit diagonal
P = jabr.PackedSymmetric(A, uplo="U")     # BLAS column-packed triangle
PH = jabr.PackedHermitian(Hdata, uplo="U")
PT = jabr.PackedTriangular(np.triu(A), n=2, uplo="U")
```

- `Symmetric`/`Hermitian` dispatch to SYMM/HEMM, SYMV/HEMV and accept
  `CholeskyFactor`/`LDLTFactor`/`jabr.solve` (LDLT) or `CholeskyFactor`.
- Triangular views dispatch to TRMM/TRSM and TRMV/TRSV with `.T`/`.H`/`.conj`
  and unit-diagonal support; `jabr.solve` and `jabr.solve_triangular` solve
  them with TRSM.
- Packed views dispatch to SPMM/SPMV, TPMM/TPSM and TPMV/TPMV; constructors
  accept a dense square matrix (packing the selected triangle) or a flat
  column-packed array plus `n`.
- `.to_numpy()` returns a materialized dense copy; `np.asarray(view)` uses the
  same path. `matmul`/`@` accept structured operands on either side, including
  mixed structured/dense products, `alpha`/`beta` and `out=`.

## Workspaces and threads

Level-3 kernels and dense factorizations use a `Workspace`, which owns the
Zig packing buffers and worker pool for one scalar type.

```python
with jabr.Workspace(np.float64, max_threads=4) as ws:
    C = jabr.matmul(A, A, workspace=ws, threads=4)
    F = jabr.CholeskyFactor(A @ A.T + np.eye(2), workspace=ws, threads=2)
```

- `jabr.Workspace(dtype=float64, max_threads=None)` creates a workspace;
  `max_threads` defaults to `min(os.cpu_count(), 16)`. Use it as a context
  manager or call `ws.close()`.
- Level-3 functions accept `workspace=` and `threads=` (default `1`; must be
  between `1` and `ws.max_threads`, otherwise `InvalidThreadCount`).
- If `workspace` is omitted, a shared per-dtype default workspace is used
  (`jabr.default_workspace(dtype)`). Calls on one workspace are serialized by
  a lock; a workspace serves one call at a time, so use separate workspaces
  for concurrent calls from multiple Python threads.

## Building `libjabr` seamlessly

The package installation hook already builds or bundles `libjabr`, mirroring
the Julia package's automatic Zig build workflow:

- `jabr-build --types all --force` (also `python -m jabr._build`) builds in
  `native/`, where Zig records the types in `native/zig-out/lib/libjabr.types`.
- Environment variables: `JABR_TYPES` (comma-separated tags or `all`, default
  `all`), `JABR_ZIG` (Zig executable), `JABR_LIB` (explicit shared
  library), `JABR_AUTO_BUILD=0` (disable source-checkout auto-building),
  `JABR_REBUILD=1` (force rebuild on import), `JABR_NATIVE_DIR` (override the
  `native/` directory). Without it, a source checkout uses exactly the
  `native/` next to `python/jabr`; the working directory and other parent
  directories, where anyone could plant a `native/` tree, are never searched.
  That tree is used only if it passes the same trust check as the other
  bindings' loaders: after resolving symlinks, it and its parent must be owned
  by you or root and not writable by other users or by a group other than your
  private one, and so must every directory above them (except sticky ones such
  as `/tmp`). Otherwise importing raises an error rather than using another tree,
  and you set `JABR_NATIVE_DIR` or `JABR_LIB` instead; on Windows, where Python
  does not check owners and access control lists, a source checkout always
  needs one of them. An explicit `JABR_NATIVE_DIR` is used as given. A wheel
  built from `python/` applies the same check to `../native`.
- Source checkouts with no library at all build automatically on first import
  with the pinned Zig (downloaded once; `zig` on `PATH` with
  `JABR_ZIG_DOWNLOAD=0`); installed wheels carry their platform's shared
  library in `jabr/_lib/`.
