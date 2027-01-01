# Jabr for R

R bindings to **Jabr**, the self-contained Zig matrix algebra library
(`libjabr`). The package provides BLAS levels 1–3, dense Cholesky, LDLᵀ, LU,
QR and LQ factorizations, and two API styles over the same Zig kernels:

- Julia `LinearAlgebra` syntax (`jabr_mul`, `jabr_ldiv`, `jabr_rdiv`,
  `jabr_cholesky`, `jabr_lu`, `jabr_qr`, factor objects, ...).
- NumPy-style compatibility API (`jabr_numpy$matmul`, `solve`, `qr`,
  `cholesky`, `slogdet`, ...) plus top-level aliases such as `jabr_matmul`,
  `jabr_solve` and `jabr_slogdet`.

Inputs and outputs are plain R double or complex matrices/vectors; no host
BLAS or LAPACK library is called.

## Install

Any standard R package manager works:

```sh
# from the repository root (including the synced native/ Zig source copy)
R CMD INSTALL r

# or from the r/ directory
R CMD INSTALL .

# build a source tarball and install it
R CMD build r
R CMD INSTALL jabr_0.1.0.tar.gz
```

```r
install.packages("jabr_0.1.0.tar.gz", repos = NULL, type = "source")
remotes::install_local("r")
devtools::install("r")
pak::local_install("r")
```

Building from source needs only R's toolchain (Rtools provides the C compiler
on Windows): `configure` downloads the pinned Zig release once into the user
cache (`JABR_ZIG` uses your own Zig). `configure` runs `zig build lib -Dtypes=...` for the native target,
so any architecture Zig supports works. All scalar types are compiled by
default (`-Dtypes=all`), including the types corresponding to R double and
complex (`f64` and `c64`); set `JABR_R_TYPES` or `JABR_TYPES` to restrict the
build. `JABR_ZIG` selects a specific
`zig` binary, `JABR_LIB` points to a prebuilt static `libjabr.a`, and
`JABR_REBUILD=1` forces a rebuild. The archive targets Zig's portable
baseline CPU (`JABR_ZIG_CPU=native` builds for this machine only) and is built
in `native/zig-out/r-<cpu>`; a fresh one there with a matching
`libjabr.types` record is reused.

## Quick start

```r
library(jabr)

A <- matrix(c(1, 2, 3, 4, 5, 6), nrow = 2, byrow = TRUE)  # 2 x 3
B <- matrix(c(1, 0, 0, 1, 1, 1), nrow = 3, byrow = TRUE)  # 3 x 2

# Julia LinearAlgebra-style API
C <- jabr_mul(A, B)
M <- matrix(c(4, 1, 1, 3), 2)
x <- jabr_ldiv(M, c(1, 2))
F <- jabr_cholesky(M)
print(F$L)

# NumPy-style API
print(jabr_numpy$matmul(A, B))
print(jabr_numpy$qr(A)$R)
```

See the R guide in the repository documentation (`docs/r/`) for operations
and factorizations, BLAS calls, and a complete example.

## License

This wrapper and Jabr are MIT-licensed (see [LICENSE](LICENSE)).
