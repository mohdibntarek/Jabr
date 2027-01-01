# Jabr Mojo bindings

Mojo 1.3+ bindings to **Jabr's Zig implementation** (`libjabr`) with both a
Julia `LinearAlgebra`-style workspace/factor API and a NumPy-style
`jabr_numpy` module. Calls go through Mojo's C FFI (`std.ffi.external_call`)
and `libjabr` is linked at build/run time.

The high-level Mojo API is double precision (`Float64`, f64); all scalar types
remain available through the C ABI in `native/include/jabr.h`.

## Requirements and quick start

- **Mojo 1.3+** (`mojo` in `PATH`, or set `JABR_MOJO`)
- No Zig install needed: the first build downloads the pinned Zig release
  (once, into the user cache, SHA-256 checked); `JABR_ZIG` uses your own
  Zig 0.17+, and `JABR_ZIG_DOWNLOAD=0` the `zig` on `PATH`
- **Git 2.29+** to clone the repository (SHA-256 object format)

From the repository root:

```sh
python3 mojo/run.py mojo/tests/test_jabr.mojo
python3 mojo/run.py mojo/examples/usage.mojo
```

Direct invocation after building `libjabr` yourself:

```sh
cd native && zig build lib -Dtypes=all && cd ..
mojo run -I mojo/src \
  -Xlinker -Lnative/zig-out/lib -Xlinker -ljabr \
  -Xlinker -rpath -Xlinker native/zig-out/lib \
  mojo/examples/usage.mojo
```

## Automatic Zig build and environment controls

`mojo/run.py` resolves `libjabr` before invoking `mojo run`:

1. `JABR_LIB` selects an explicit shared library file or directory.
2. Otherwise `native/zig-out/lib/libjabr.{so,dylib}` (`native/zig-out/bin/jabr.dll` on Windows) is reused when it is
   current relative to `native/build.zig`, `native/include/jabr.h` and
   `native/src/**/*.zig`; when `JABR_TYPES` is explicit, Zig's `libjabr.types`
   record must match.
3. Missing or stale libraries are built with
   `zig build lib -Dtypes=<types>` using `JABR_ZIG` (default: the pinned Zig, downloaded once; `zig` on `PATH` with `JABR_ZIG_DOWNLOAD=0`).
   `JABR_TYPES` defaults to `all` for the Mojo binding.

Environment controls: `JABR_LIB`, `JABR_TYPES`, `JABR_ZIG`,
`JABR_NATIVE_DIR`, `JABR_AUTO_BUILD`, `JABR_REBUILD` and `JABR_MOJO`.
If a needed rebuild fails (including when Zig is missing), loading stops with an error rather than using the existing, older library; with automatic builds disabled an existing library is used as is, unless it lacks a scalar type that an explicit `JABR_TYPES` requests.

## API overview

- **`jabr` module**: `Matrix` (dense row-major `Float64` matrix with
  `rows`/`cols`/`data`, `get`/`set`, indexing `m[i, j]`, `transpose`,
  `adjoint`, `conjugate`, `copy`, `norm`, `trace`), `zeros`, `ones`, `eye`,
  `array` (nested row lists), `from_flat`, `load`, `jabr_version`,
  `jabr_has_type`, `jabr_scalar_size` and `jabr_scalar_align`.
- **`Workspace`**: owns a libjabr workspace (`max_threads`, `gemm`/`mul`,
  `gemv`, `trsm`, `trmm`, `dot`, `dotc`, `nrm2`, `asum`, `iamax`, `axpy`,
  `axpby`, `scal`, `rotg`, `solve`, `solve_vec`, `inv`, `det`,
  `cholesky`, `lu`, `qr`, `ldlt`, `lq`, `eigen_sym`, `eigvals_sym`, `eigen`,
  `eigvals`, `svd`, `svdvals`, `solve_triangular`).
- **Factor structs** (`CholeskyFactor`, `LUFactor`, `QRFactor`, `LDLTFactor`,
  `LQFactor`) with `l`/`u`/`q`/`r`/`p`/`factors`, matrix/vector `solve`,
  `reconstruct` and `det`; spectral factors `SymEigenFactor`
  (`values`/`vectors`), `EigenFactor` (complex results as real/imaginary
  parts) and `SVDFactor` (`u`/`s`/`vt`/`v`), each with `reconstruct`.
- **`jabr_numpy` module**: `zeros`, `ones`, `eye`, `array`, `array_flat`,
  `matmul`, `matmul_vec`, `dot`, `dot_mat`, `vdot`, `outer`, `norm`,
  `norm_mat`, `trace`, `solve`, `solve_vec`, `inv`, `det`, `slogdet`,
  `cholesky`, `qr`, `qr_pivoted`, `lu`, `lq`, `ldlt`, `eig`, `eigvals`,
  `eigh`, `eigvalsh`, `svd`, `svdvals`, `cond`, `matrix_rank`, `pinv`,
  `solve_triangular`, `solve_triangular_vec`.

Errors raise Mojo `Error`. The Mojo package currently exposes the common
dense f64 API; use the C ABI or another binding for structured/band/packed
kernels and non-f64 scalar types.

## Full example

The complete example is `mojo/examples/usage.mojo`; see `docs/mojo/examples.md`
for the embedded copy.

## License

This wrapper and Jabr are MIT-licensed (see [LICENSE](LICENSE)).
