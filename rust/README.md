# Jabr for Rust

Safe Rust bindings to **Jabr**, the self-contained Zig matrix algebra library
(`libjabr`). The crate provides owned `Matrix<T>` and zero-copy strided views,
BLAS levels 1–3, dense Cholesky/LDLT/LU/QR/LQ factorizations, eigen and SVD
decompositions, and two APIs:

- **Julia `LinearAlgebra`-style API:** `Workspace<T>` methods and factor objects
  (`cholesky`, `ldlt`, `lu`, `qr`, `lq`, `eigen_sym`, `eigen`, `svd`, `mul`,
  `solve`, `solve_vec`, `inv`, `det`, ...).
- **NumPy-style API:** root-level free functions and `jabr::linalg` (`matmul`,
  `dot`, `vdot`, `outer`, `norm`, `solve`, `inv`, `det`, `slogdet`,
  `cholesky`, `qr`, `lu`, `lq`, `ldlt`, `eig`, `eigh`, `svd`, `svdvals`,
  `solve_triangular`, ...).

## Install

The crate lives in `rust/` and needs only **Rust 1.70+**: `cargo build` builds
`libjabr` with the pinned Zig release, downloaded once into the user cache
(`JABR_ZIG` uses your own Zig):

```sh
cd Jabr/rust
cargo test
cargo run --example usage
```

Use it from another Cargo project with a path dependency:

```toml
[dependencies]
jabr = { path = "../Jabr/rust" }
```

## Seamless Zig building

`build.rs` locates `libjabr` and builds it automatically with Zig using the
host target, so it works across architectures supported by Zig. The crate loads
the shared library dynamically at runtime (`dlopen`/`LoadLibrary`) and does not
bake in architecture-specific library names. The default build uses all scalar
types (`-Dtypes=all`); set `JABR_TYPES` to restrict it. Environment controls:

- `JABR_TYPES`: scalar type tags or `all` (default `all`)
- `JABR_LIB`: explicit prebuilt shared library path (disables auto-build)
- `JABR_AUTO_BUILD`: `0`/`false` disables automatic compilation
- `JABR_REBUILD`: `1`/`true` forces a rebuild in a source checkout
- `JABR_ZIG`: Zig executable (default: the pinned Zig, downloaded once; `zig` on `PATH` with `JABR_ZIG_DOWNLOAD=0`)
- `JABR_ZIG_TARGET`: override the Zig target (`-Dtarget`) used to build libjabr
- `JABR_ZIG_CPU`: override the Zig CPU (`-Dcpu`) used to build libjabr
- `JABR_NATIVE_DIR`: override the `native/` directory location

## Quick start

```rust
use jabr::{Matrix, Workspace};

fn main() -> Result<(), jabr::Error> {
    let ws = Workspace::<f64>::new_default()?;
    let a = Matrix::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)?;
    let b = Matrix::from_slice(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3, 2)?;
    let c = ws.mul(&a, &b)?;        // Julia LinearAlgebra-style
    let d = jabr::matmul(&a, &b)?;  // NumPy-style
    assert_eq!((c.at(0, 0), d.at(1, 1)), (4.0, 11.0));
    Ok(())
}
```

See the Rust guide in the repository documentation (`docs/rust/index.md`) for the
full API reference and runnable example.

## License

This wrapper and Jabr are MIT-licensed (see [LICENSE](LICENSE)).
