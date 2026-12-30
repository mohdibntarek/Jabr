# Jabr Mojo bindings

Mojo 1.3+ bindings to **Jabr's Zig implementation** (`libjabr`) with both a
Julia `LinearAlgebra`-style workspace/factor API and a NumPy-style
`jabr_numpy` module. Calls go through Mojo's C FFI (`std.ffi.external_call`)
and `libjabr` is linked at build/run time.

The high-level Mojo API is double precision (`Float64`, f64); all scalar types
remain available through the C ABI in `native/include/jabr.h`.

## Requirements and quick start

- **Mojo 1.3+** (`mojo` in `PATH`, or set `JABR_MOJO`)
- **Zig 0.17+** for automatic native builds (or a prebuilt `libjabr`)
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
2. Otherwise `native/zig-out/lib/libjabr.{so,dylib,dll}` is reused when it is
   current relative to `native/build.zig`, `native/include/jabr.h` and
   `native/src/**/*.zig`; when `JABR_TYPES` is explicit, the `.jabr-types`
   marker must match.
3. Missing or stale libraries are built with
   `zig build lib -Dtypes=<types>` using `JABR_ZIG` (default `zig`).
   `JABR_TYPES` defaults to `all` for the Mojo binding.

Environment controls: `JABR_LIB`, `JABR_TYPES`, `JABR_ZIG`,
`JABR_NATIVE_DIR`, `JABR_AUTO_BUILD`, `JABR_REBUILD` and `JABR_MOJO`.
If a rebuild fails while an older library exists, the older library is used.

## API overview

- **`jabr` module**: `Matrix` (dense row-major `Float64` matrix with
  `rows`/`cols`/`data`, `get`/`set`, indexing `m[i, j]`, `transpose`,
  `adjoint`, `conjugate`, `copy`, `norm`, `trace`), `zeros`, `ones`, `eye`,
  `array` (nested row lists), `from_flat`, `load`, `jabr_version`,
  `jabr_has_type`, `jabr_scalar_size` and `jabr_scalar_align`.
- **`Workspace`**: owns a libjabr workspace (`max_threads`, `gemm`/`mul`,
  `gemv`, `trsm`, `trmm`, `dot`, `dotc`, `nrm2`, `asum`, `iamax`, `axpy`,
  `axpby`, `scal`, `rotg`, `solve`, `solve_vec`, `inv`, `det`,
  `cholesky`, `lu`, `qr`, `ldlt`, `lq`, `solve_triangular`).
- **Factor structs** (`CholeskyFactor`, `LUFactor`, `QRFactor`, `LDLTFactor`,
  `LQFactor`) with `l`/`u`/`q`/`r`/`p`/`factors`, matrix/vector `solve`,
  `reconstruct` and `det`.
- **`jabr_numpy` module**: `zeros`, `ones`, `eye`, `array`, `array_flat`,
  `matmul`, `matmul_vec`, `dot`, `dot_mat`, `vdot`, `outer`, `norm`,
  `norm_mat`, `trace`, `solve`, `solve_vec`, `inv`, `det`, `slogdet`,
  `cholesky`, `qr`, `qr_pivoted`, `lu`, `lq`, `ldlt`,
  `solve_triangular`, `solve_triangular_vec`.

Errors raise Mojo `Error`. The Mojo package currently exposes the common
dense f64 API; use the C ABI or another binding for structured/band/packed
kernels and non-f64 scalar types.

## Full example

The complete example is `mojo/examples/usage.mojo`; see `docs/mojo/examples.md`
for the embedded copy.

## License and API provenance

This wrapper is MIT-licensed (see `LICENSE`) and all implementation code in
`mojo/` was written from scratch for Jabr. Factor objects, accessors and solve
semantics follow Jabr's own MIT-licensed Julia/Zig API and Julia's MIT-licensed
`LinearAlgebra` conventions. NumPy-style function conventions follow NumPy,
which is permissively licensed (BSD-3-Clause, not copyleft) and is an optional
compatibility target only; no NumPy source is copied or linked. No GPL or
copyleft library was used as API inspiration or consulted for the
implementation.
