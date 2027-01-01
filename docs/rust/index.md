# Rust quick start

The `jabr` Rust crate wraps **Jabr's Zig implementation** (`libjabr`) through
its C ABI with a safe, idiomatic API. It provides owned row-major matrices,
zero-copy strided views, BLAS levels 1–3, dense Cholesky, LDLT, LU, QR and LQ
factorizations, eigen and SVD decompositions, a Julia `LinearAlgebra`-style workspace API, and a NumPy-style
free-function API over the same kernels. The API follows Julia's `LinearAlgebra` conventions where they fit Rust's idioms.

The crate lives in `rust/`.

## Requirements

- **Rust 1.70+** (edition 2021)
- **Nothing else**: `cargo build` builds `libjabr` with the Zig release Jabr
  pins (about 55 MB, or 100 MB on Windows; downloaded once into the user cache (or `JABR_CACHE_DIR`, a directory only you can write to) and checked against its
  SHA-256 in `native/tools/zig-pins.txt`); set `JABR_ZIG` to use your own Zig
  0.17+, or `JABR_ZIG_DOWNLOAD=0` to use the `zig` on `PATH`. A prebuilt library
  can be selected with `JABR_LIB`.
- **Git 2.29+** to clone the repository (it uses Git's SHA-256 object format)

## Install and build

From a checkout of the repository:

```sh
git clone https://github.com/mohdibntarek/Jabr.git
cd Jabr/rust
cargo test               # builds libjabr via build.rs, then runs the tests
cargo run --example usage # runs the complete example
```

Use it from another Cargo project with a path dependency:

```toml
[dependencies]
jabr = { path = "../Jabr/rust" }
```

## Automatic Zig build and cross-architecture support

`rust/build.rs` locates `libjabr` before compiling and builds it automatically
with Zig, mirroring Jabr's Julia backend:

1. `JABR_LIB` (a file or a directory containing `libjabr`) takes precedence.
2. Otherwise `build.rs` looks in the repository's `native/zig-out/lib` and
   compares the library mtime against `native/build.zig`, `native/include/jabr.h`
   and `native/src/**/*.zig`. A fresh existing library is reused even if it was
   built manually without a marker; if `JABR_TYPES` is set explicitly, the
   marker must match.
3. If missing or stale it runs `zig build lib -Dtypes=<types>` in `native/`
   using `JABR_ZIG` (default: the pinned Zig, downloaded once; `zig` on `PATH` with `JABR_ZIG_DOWNLOAD=0`) and `JABR_TYPES` (default `all`, matching
   the Zig C ABI). `JABR_NATIVE_DIR` overrides the native directory. For
   cross-compilation the Rust target triple is mapped to a Zig `-Dtarget=`
   value, plus a `-Dcpu=` for older 32-bit CPUs (i586, ARMv4T to ARMv6).
   Override them with `JABR_ZIG_TARGET` and `JABR_ZIG_CPU`; a target with no
   known mapping needs `JABR_ZIG_TARGET`. Each cross target, and each explicit
   Zig target or CPU, gets its own prefix under `native/zig-out`. WASM
   targets are not supported, because the crate loads libjabr dynamically;
   use the TypeScript package's `jabr.wasm` there.

Environment controls parallel the Julia and Python wrappers. Cargo runs
`build.rs` in the crate directory (`rust/`), so a relative `JABR_LIB` or
`JABR_NATIVE_DIR` is relative to it at build time:

| Variable | Meaning |
|---|---|
| `JABR_TYPES` | Comma-separated scalar tags or `all` (default `all`). |
| `JABR_LIB` | Explicit prebuilt shared library file or directory; disables auto-build. |
| `JABR_AUTO_BUILD` | `0`/`false` disables automatic compilation. |
| `JABR_REBUILD` | `1`/`true` forces a rebuild in a source checkout. |
| `JABR_ZIG` | Zig executable: an absolute path or a name on `PATH` (default: the pinned Zig, downloaded once; `zig` on `PATH` with `JABR_ZIG_DOWNLOAD=0`). A relative path is an error when Zig needs to run, since the build script cannot know where cargo was started. |
| `JABR_ZIG_TARGET` | Override the Zig target (`-Dtarget`) used to build libjabr. |
| `JABR_ZIG_CPU` | Override the Zig CPU (`-Dcpu`) used to build libjabr. |
| `JABR_NATIVE_DIR` | Override the repository's `native/` directory. |

`zig build lib` records the compiled scalar types in
`native/zig-out/lib/libjabr.types`.
The crate loads the shared library dynamically at runtime (`dlopen` on Unix,
`LoadLibrary` on Windows), so it does not bake in a platform library name or
assume an architecture. At runtime it uses `JABR_LIB` if set, else the library
`build.rs` found, else a `libjabr` next to the executable (or in `lib/` there);
otherwise loading is an error. The library `build.rs` found is recorded as a
build-machine path, which a program shipped elsewhere checks on every machine
it runs on, so it is loaded only if it, its directory and the directories above
them are owned by you (or root) and not writable by other users (on Windows:
owned by you, Administrators, SYSTEM or TrustedInstaller, and not writable by
anyone else under their access control lists, on a local drive rather than a
network share); otherwise loading fails
with an error (set `JABR_LIB`) rather than falling back to another library. Only `dl`/`kernel32` are linked. Requesting an
uncompiled scalar type returns a clear error when constructing a workspace.

## Quick start

```rust
use jabr::{Matrix, Workspace};

fn main() -> Result<(), jabr::Error> {
    let ws = Workspace::<f64>::new_default()?;
    let a = Matrix::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)?;
    let b = Matrix::from_slice(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3, 2)?;
    let c = ws.mul(&a, &b)?;       // Julia LinearAlgebra-style
    let d = jabr::matmul(&a, &b)?; // NumPy-style
    assert_eq!((c.at(0, 0), c.at(1, 1)), (4.0, 11.0));
    assert_eq!((d.at(0, 0), d.at(1, 1)), (4.0, 11.0));
    Ok(())
}
```

## Scalar types and availability

`Scalar` is implemented for `f32` (`f32`), `f64` (`f64`), `Complex32` (`c32`)
and `Complex64` (`c64`). `Complex32`/`Complex64` are C-ABI-compatible structs
with public `re`/`im` fields, `new`, `conj`, `norm`, arithmetic operators and
conversions from the corresponding real type. `RealScalar` exposes the real
companion type (`T::Real`) used by norms and determinants.

`jabr::load()`, `jabr::library_path()`, `jabr::version()` (ABI version `4`),
`jabr::has_type(tag)`, `jabr::available_tags()`, `jabr::scalar_size(tag)`,
`jabr::scalar_align(tag)` and `jabr::status_string(code)` expose the C ABI
metadata:

```rust
jabr::load()?;
println!("{} {}", jabr::library_path()?, jabr::version()?);
println!("compiled scalar types: {:?}", jabr::available_tags()?);
assert!(jabr::has_type("f64")?);
```

## Next steps

1. [Matrices, views and vectors](matrices.md): owned `Matrix<T>`,
   zero-copy strided `MatrixView`/`MatrixViewMut`, layouts, complex scalars and
   indexing.
2. [Operations and BLAS](operations.md): workspaces, `mul`/`solve`/`inv`,
   explicit BLAS levels 1–3, option structs, threads and errors.
3. [Dense and sparse factorizations](factorizations.md): Cholesky, LDLT, LU, QR and LQ
   factor objects, eigen/SVD, solves, reconstruction and determinants.
4. [NumPy-style API](numpy.md): root-level and `jabr::linalg` array, product,
   norm, factorization and triangular-solve functions.
5. [Full Rust example](examples.md): one complete runnable program.

## License

This wrapper and Jabr are MIT-licensed (see [LICENSE](../../rust/LICENSE)).
