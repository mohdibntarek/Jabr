# Jabr Fortran bindings

Fortran 2008 bindings to **Jabr's Zig implementation** (`libjabr`) for both
GNU Fortran (`gfortran`) and LFortran. The wrapper uses `iso_c_binding` to call
the f64 C ABI, with a Julia `LinearAlgebra`-style `workspace`/factor API in
module `jabr` and a NumPy-style free-function API in module `jabr_numpy`.

The high-level Fortran API is double precision (`c_double`, f64); all scalar
types remain available through the C ABI in `native/include/jabr.h`.

## Requirements and quick start

- A Fortran 2008 compiler: GNU Fortran 9+ or LFortran 0.71+ (tested with
  gfortran 16 and LFortran 0.71)
- CMake 3.16+
- No Zig install needed: the first build downloads the pinned Zig release
  (once, into the user cache, SHA-256 checked); `JABR_ZIG` uses your own
  Zig 0.17+, and `JABR_ZIG_DOWNLOAD=0` the `zig` on `PATH`
- Git 2.29+ to clone the repository (SHA-256 object format)

From the repository root:

```sh
cmake -S fortran -B fortran-build
cmake --build fortran-build -j2
ctest --test-dir fortran-build --output-on-failure
./fortran-build/jabr_fortran_example
./fortran-build/jabr_fortran_numpy_example
```

`cmake -S fortran -B fortran-build -DCMAKE_Fortran_COMPILER=$(which lfortran)`
builds and tests with LFortran; CMake adds LFortran's `--realloc-lhs-arrays`
flag to the wrapper target automatically (or compile with that flag when
building the module files manually).

`JABR_LIB=/path/to/libjabr.so` (or a directory containing it) selects a
prebuilt library for CMake.

## Automatic Zig build and environment controls

The CMake configure step locates and, when needed, builds `libjabr`, honouring
the same environment variables (or `-D` cache variables) as the other Jabr
wrappers:

1. `JABR_LIB` selects an explicit shared library file or directory.
2. Otherwise `native/zig-out/lib/libjabr.{so,dylib}` (`native/zig-out/bin/jabr.dll` on Windows) is reused when it is
   current relative to `native/build.zig`, `native/include/jabr.h` and
   `native/src/**/*.zig`; with explicit `JABR_TYPES`, Zig's `libjabr.types`
   record must match.
3. Missing or stale libraries are built with
   `zig build lib -Dtypes=<types>` in `native/` using `JABR_ZIG` (default: the pinned Zig, downloaded once;
   `zig` on `PATH` with `JABR_ZIG_DOWNLOAD=0`). `JABR_TYPES` defaults to `all`.

Environment controls: `JABR_LIB`, `JABR_TYPES`, `JABR_ZIG`,
`JABR_NATIVE_DIR`, `JABR_AUTO_BUILD` (`0`/`false` disables auto-building) and
`JABR_REBUILD` (`1`/`true` forces a rebuild). Native builds work on x86-64,
aarch64 and other Zig targets.

The default sibling `../native` tree is used (built or linked) only when no
other user could have planted or replaced it: the resolved tree, its parent
and every directory above them must be owned by you or root and not writable
by other users (a sticky directory such as `/tmp` above the parent is fine),
as in the other bindings; otherwise configuration stops. On Windows it is never
used automatically. Set `JABR_NATIVE_DIR` or `JABR_LIB` to choose a tree or
library explicitly.

The CMake target is `jabr_fortran` (alias `jabr::fortran`); it carries the
module directory and libjabr link dependency, and can be installed with the
module files (`*.mod`) and static archive.

## API overview

Fortran arrays are column-major; `real(c_double)` matrices/vectors are passed
by assumed-shape arrays and handed to libjabr without copies: column blocks
use the parent's leading dimension, vector sections (even reversed) a signed
stride, and sections the C ABI cannot describe (strided in both dimensions)
stop with an explicit message instead of being copied.

- **`jabr` module (LinearAlgebra style)**: `workspace` with `init([max_threads])`,
  `destroy()`, `is_initialized()`, `max_threads()`, BLAS levels 1–3
  (`gemm`, `gemmt`, `rankk`, `symm`, `trmm`, `trsm`, `gemv`, `symv`, `trmv`,
  `trsv`, `ger`, `syr`, `syr2`, `dot`, `dotc`, `nrm2`, `asum`, `iamax`,
  `axpy`, `axpby`, `scal`, `copy`, `swap`, `rot`, `rotg`) and helpers `mul`,
  `cholesky`, `lu`, `qr`, `ldlt`, `lq`, `eigen`, `eigen_sym`, `svd`,
  `eigvals`, `eigvals_sym`, `svdvals`, `solve`, `inv`, `det`,
  `solve_triangular`.
- **Factor derived types** (`cholesky_factor`, `lu_factor`, `qr_factor`,
  `ldlt_factor`, `lq_factor`) with `l/u/q/r/p/ipiv/factors`, generic `solve`
  for vectors or matrices, `reconstruct`, `det`, `success`, `info`, `status`.
  The spectral types are `sym_eigen_factor` (real `values`/`vectors`),
  `eigen_factor` (complex `values`/`vectors`) and `svd_factor`
  (`u`/`s`/`vt`/`v`), each with `reconstruct`, `success`, `info` and `status`.
  Factoring a singular or non-positive-definite matrix returns a factor with
  `success() == .false.` instead of stopping; solving with a failed factor
  reports an error. `ws%qr(a, .true.)` and `ws%ldlt(a, .true.)` select
  pivoted/unpivoted variants.
- **`jabr_numpy` module (NumPy style)**: `zeros`, `ones`, `eye`, `array`
  (column-major flat data), generic `matmul`, `dot`, `norm`,
  `solve`, `solve_triangular`, `vdot`, `outer`, `trace`, `inv`, `det`,
  `slogdet(a, sign, logabsdet)` (subroutine), `cholesky`, `qr(a, q, r)`,
  `qr_pivoted(a, q, r, p)`, `lu(a, p, l, u)`, `lq(a, l, q)`, `ldlt(a)`,
  `eig(a, w, v)`, `eigvals`, `eigh(a, w, v)`, `eigvalsh`,
  `svd(a, u, s, vh)`, `svdvals`, `cond`, `matrix_rank`, `pinv`.
- **Library information**: `jabr_version()`, `jabr_has_type(tag)`,
  `jabr_scalar_size(tag)`, `jabr_scalar_align(tag)`,
  `jabr_status_string(status)` and the status/op/layout constants
  `JABR_OK` ... `JABR_NO_CONVERGENCE`, `JABR_OP_N/T/J/C`,
  `JABR_ROW_MAJOR/COL_MAJOR`.

Native runtime errors (invalid dimensions, failed workspace calls) print the
status and stop the program via `error stop`; check `factor%success()` after a
factorization if you want to handle indefiniteness yourself.

## Full example

The complete example is `fortran/examples/usage.f90`; see `docs/fortran.md`
for the embedded copy and a NumPy-style snippet.

## License

This wrapper and Jabr are MIT-licensed (see [LICENSE](LICENSE)).
