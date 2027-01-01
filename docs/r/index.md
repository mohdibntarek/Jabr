# R quick start

The R package (`jabr`) wraps the Zig `libjabr` kernels through a small C
bridge and offers two syntax styles over the same kernels:

- **Julia `LinearAlgebra` syntax:** `jabr_mul(A, B)`,
  `jabr_ldiv(A, B)`, `jabr_rdiv(B, A)`, `jabr_transpose`, `jabr_adjoint`,
  `jabr_cholesky`, `jabr_ldlt`, `jabr_bunchkaufman`, `jabr_lu`, `jabr_qr`,
  `jabr_lq`, `jabr_eigen`, `jabr_eigvals`, `jabr_svd`, `jabr_svdvals`,
  `jabr_factorize`, `jabr_det`, `jabr_logabsdet`, `jabr_logdet`,
  `jabr_inv`, `jabr_norm`, and the full `jabr_*` BLAS levels 1–3 surface.
  Constructors return list-like `jabr_factor` objects with
  `L`/`U`/`D`/`Q`/`R`/`p` fields, `info`, `issuccess`, and
  `jabr_reconstruct()`.
- **NumPy-style API:** the exported `jabr_numpy` environment provides
  `matmul`, `dot`, `vdot`, `inner`, `outer`, `trace`, `cross`, `norm`,
  `matrix_power`, `multi_dot`, `solve`, `inv`, `det`, `slogdet`, `cholesky`,
  `qr`, `lu`, `lq`, `ldlt`, `eig`, `eigh`, `eigvals`, `eigvalsh`, `svd`,
  `svdvals`, `cond`, `matrix_rank`, `pinv`, `array`, `asarray`, `eye` and
  `identity` with
  matrix-returning results; top-level aliases include `jabr_matmul`,
  `jabr_solve`, `jabr_slogdet`, `jabr_inner`, `jabr_trace` and
  `jabr_multi_dot`.

Inputs and results are plain double or complex R matrices/vectors. The
primary API syntax follows Julia `LinearAlgebra`, with the NumPy-style
compatibility namespace on top of the same kernels.

## Requirements

- **R 4.1+** with a C compiler (Rtools on Windows)
- **Nothing else**: installing the package builds `libjabr` with the Zig release
  Jabr pins (about 55 MB, or 100 MB on Windows; downloaded once into the user cache (or `JABR_CACHE_DIR`, a directory only you can write to) and checked
  against its SHA-256 in `native/tools/zig-pins.txt`); set `JABR_ZIG` to use
  your own Zig 0.17+, or `JABR_ZIG_DOWNLOAD=0` to use the `zig` on `PATH`. A
  prebuilt library can be selected with `JABR_LIB`.
- On a source checkout the package uses `native/`; release tarballs carry a
  synced copy under `r/tools/native/`, so they install standalone.

## 1. Install

The package is a standard R source package, so every R package manager can
install it. From the repository root:

```sh
R CMD INSTALL r
```

Or build a tarball first and install that:

```sh
R CMD build r
R CMD INSTALL jabr_0.1.0.tar.gz
```

The same package installs through common R package managers:

```r
# install.packages("jabr_0.1.0.tar.gz", repos = NULL, type = "source")

# remotes / devtools / pak (from a local checkout)
remotes::install_local("r")
devtools::install("r")
pak::local_install("r")
```

`configure` builds `libjabr` for the host architecture automatically with
`zig build lib -Dtypes=all` (all scalar types; `f64` and `c64` are always
included), just like the Julia package's `compile_zig = true` preference. The build uses Zig's native target, so the
same source package works on x86-64, aarch64 and other Zig-supported
architectures and operating systems. The resulting static library is linked
into the R package shared object; there is no runtime library path to manage.

Build controls:

| Environment variable | Meaning |
|---|---|
| `JABR_ZIG` | Path to the `zig` binary (default: the Zig release Jabr pins, downloaded once) |
| `JABR_ZIG_DOWNLOAD` | Set to `0` to use the `zig` on `PATH` instead of downloading the pinned release |
| `JABR_CACHE_DIR` | Where the pinned Zig is kept (default: the user cache directory); it must be a directory only you can write to |
| `JABR_LIB` | Use a prebuilt static `libjabr.a` instead of compiling |
| `JABR_R_TYPES` / `JABR_TYPES` | Scalar types to compile (default `all`; `f64` and `c64` are always included in custom lists) |
| `JABR_NATIVE_DIR` | Use a different Jabr `native/` source directory |
| `JABR_REBUILD` | Set to `1` to force `zig build lib` even if a fresh `libjabr.a` exists |

If the pinned Zig cannot be downloaded, or the Zig in use is missing or older
than 0.17, `configure` stops with a message explaining how to set `JABR_ZIG` or
`JABR_LIB`. `jabr_version()`,
`jabr_available_types()` and `jabr_has_type("f64")` report the loaded library.

## 2. Try your first matrix product

```r
library(jabr)

A <- matrix(c(1, 2, 3, 4, 5, 6), nrow = 2, byrow = TRUE)  # 2 x 3
B <- matrix(c(1, 0, 0, 1, 1, 1), nrow = 3, byrow = TRUE)  # 3 x 2
C <- jabr_mul(A, B)
print(C)                                                  # [4 5; 10 11]

M <- matrix(c(4, 1, 1, 3), nrow = 2, byrow = TRUE)
x <- jabr_ldiv(M, c(1, 2))                                # Zig LU solve
print(x)
print(jabr_det(M))                                        # 11
F <- jabr_cholesky(M)
print(F$L)                                                # lower factor
print(jabr_ldiv(F, c(1, 2)))

# NumPy-style API over the same kernels.
print(jabr_numpy$matmul(A, B))
print(jabr_numpy$solve(M, c(1, 2)))
print(jabr_numpy$qr(M)$R)
```

All `jabr_*` functions accept plain R matrices and vectors and return new
values rather than mutating their inputs. Complex matrices use the same
functions.

## 3. Run the tests and example

```sh
# from the repository root, after installing the package
Rscript r/examples/usage.R
```

The package's own test suite uses no external packages (no testthat
dependency) and is run by `R CMD check`:

```sh
R CMD check --no-manual r
```

## Next steps

1. [Matrices and vectors](matrices.md): base R double/complex matrices and
   vectors, column-major storage, coercion, complex promotion and
   structured/packed storage conventions.
2. [Operations and workspaces](operations.md): the Julia `LinearAlgebra`-style
   functional API, solves, norms, threads, workspaces and library information.
3. [Dense and sparse factorizations](factorizations.md): Cholesky, LDLT, LU, QR and LQ
   factor objects, eigen/SVD decompositions, solves, reconstruction,
   determinants and errors.
4. [BLAS calls](blas.md): explicit levels 1–3, band and packed routines.
5. [NumPy-style API](numpy.md): the `jabr_numpy` compatibility namespace,
   top-level aliases and Julia-vs-NumPy differences.
6. [Full R example](examples.md): one complete runnable program.

## License

This wrapper and Jabr are MIT-licensed (see [LICENSE](../../r/LICENSE)).
