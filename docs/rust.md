# Rust bindings

The `jabr` Rust crate wraps **Jabr's Zig implementation** (`libjabr`) through
its C ABI with a safe, idiomatic API. It supports owned row-major matrices,
zero-copy strided views, BLAS levels 1–3, dense Cholesky, LDLT, LU, QR and LQ
factorizations, and LinearAlgebra-style methods (`mul`, `solve`, `solve_vec`,
`inv`, `det`, `cholesky`, `qr`, ...). The API follows Julia's MIT-licensed
`LinearAlgebra` conventions where they fit Rust's idioms.

The crate lives in `rust/`.

## Requirements and installation

- **Rust 1.70+** (edition 2021)
- **Zig 0.17+** for the automatic native build (or a prebuilt `libjabr`)
- **Git 2.29+** to clone the repository (it uses Git's SHA-256 object format)

```sh
git clone https://github.com/mohdibntarek/Jabr.git
cd Jabr/rust
cargo test               # builds libjabr via build.rs, then runs the tests
cargo run --example usage # runs the complete example below
```

Use it from another Cargo project with a path dependency:

```toml
[dependencies]
jabr = { path = "../Jabr/rust" }
```

## Automatic Zig build and cross-architecture support

`rust/build.rs` locates `libjabr` before compiling and builds it automatically
with Zig, mirroring Jabr's Julia backend:

1. `JABR_LIB` (a file or directory) takes precedence.
2. Otherwise `build.rs` looks in the repository's `native/zig-out/lib` and
   compares the library mtime against `native/build.zig`, `native/include/jabr.h`
   and `native/src/**/*.zig`. A fresh existing library is reused even if it was
   built manually without a marker; if `JABR_TYPES` is set explicitly, the
   marker must match.
3. If missing or stale it runs `zig build lib -Dtypes=<types>` in `native/`
   using `JABR_ZIG` (default `zig`) and `JABR_TYPES` (default `all`, matching
   the Zig C ABI; use `JABR_TYPES=f32,f64` to restrict it). `JABR_NATIVE_DIR`
   overrides the native directory. For cross-compilation the Rust target triple
   is mapped to a Zig `-Dtarget=` value (override with `JABR_ZIG_TARGET`).

Environment controls parallel the Julia and Python wrappers:
`JABR_AUTO_BUILD=0`/`false` disables automatic compilation,
`JABR_REBUILD=1`/`true` forces a rebuild in a source checkout, and `JABR_LIB`
selects an explicit prebuilt library (disabling auto-build).

The crate loads the shared library dynamically at runtime (`dlopen` on Unix,
`LoadLibrary` on Windows), so it does not bake in a platform library name or
assume an architecture. Only `dl`/`kernel32` are linked. Supported scalar
types are `f32`, `f64`, `Complex32` and `Complex64`; an uncompiled type returns
a clear error at workspace creation.

## Quick start

```rust
use jabr::{Matrix, Workspace};

fn main() -> Result<(), jabr::Error> {
    let ws = Workspace::<f64>::new_default()?;
    let a = Matrix::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)?;
    let b = Matrix::from_slice(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3, 2)?;
    let c = ws.mul(&a, &b)?;
    assert_eq!((c.at(0, 0), c.at(1, 1)), (4.0, 11.0));
    Ok(())
}
```

## API overview

### Library information

`jabr::load()`, `jabr::library_path()`, `jabr::version()` (ABI version `3`),
`jabr::has_type(tag)`, `jabr::available_tags()`, `jabr::scalar_size(tag)`,
`jabr::scalar_align(tag)` and `jabr::status_string(code)` expose the C ABI
metadata.

### Matrices, views and vectors

- `Matrix<T>` owns contiguous row-major storage: `zeros`, `from_vec`,
  `from_slice`, `identity`, `rows`, `cols`, `shape`, `data`, `get`/`at`/`set`,
  `transpose`, `conjugate`, `adjoint`, and indexing with `m[(i, j)]`.
- `MatrixView<'a, T>` and `MatrixViewMut<'a, T>` are zero-copy strided views
  in row- or column-major layout (`new`, `from_row_major`, `from_col_major`).
  They implement `AsMatrixRef<T>`/`AsMatrixMut<T>`, as do `&Matrix<T>` and
  `&mut Matrix<T>`, so workspace methods accept any of them.
- Vectors are slices (`&[T]`, `&mut [T]`) for the high-level methods.
- `Complex32` and `Complex64` are C-ABI-compatible complex structs with
  arithmetic operators and `.conj()`; `Scalar` is implemented for `f32`, `f64`,
  `Complex32` and `Complex64`.

### Workspace and BLAS

`Workspace<T>::new(max_threads)` and `new_default()` create a workspace;
dropping it releases libjabr's buffers and threads. Calls are serialized with a
mutex and the workspace is `Send + Sync`.

BLAS methods use snake_case matching the C ABI: `gemm`, `gemmt`, `rankk`,
`rank2k`, `symm`, `trmm`, `trsm`, `dotu`, `dotc`, `nrm2`, `asum`, `iamax`,
`axpy`, `axpby`, `scal`, `copy`, `swap`, `rot`, `rotg`, `rotm`, `rotmg`, `gemv`,
`gbmv`, `symv`, `sbmv`, `spmv`, `trmv`, `trsv`, `tbmv`, `tbsv`, `tpmv`,
`tpsv`, `ger`, `syr`, `spr`, `syr2`, `spr2`, `spmm`, `tpmm` and `tpsm`.
Options structs (`GemmOptions`, `RankKOptions`, `SymmOptions`,
`TriMatrixOptions`, `SymvOptions`, `TriVecOptions`, `SymOptions`,
`SpmmOptions`, ...) implement `Default`; the default is upper triangle, left
side, non-unit diagonal, symmetric (not Hermitian) and one thread (`threads:
0` also means one).

### LinearAlgebra-style methods and factorizations

Workspace helpers: `mul`, `solve`, `solve_vec`, `inv`, `det` and `norm`.
Factorization constructors return factor objects borrowing the workspace
(`'a` lifetime): `cholesky`/`cholesky_with`, `ldlt`/`ldlt_with`,
`lu`/`lu_with`, `qr`/`qr_with`, `lq`/`lq_with`.

Factors expose `success`, `info`, `shape`, `factors`, `solve`, `solve_vec`,
`reconstruct` and `det`, plus factor-specific accessors: `l`/`u` (Cholesky),
`l`/`d`/`p`/`block2`/`hermitian` (LDLT), `l`/`u`/`p`/`ipiv` (LU),
`q`/`q_full`/`r`/`tau`/`p`/`pivoted` (QR), and `l`/`q`/`qr` (LQ).

### NumPy-style API

Root-level free functions (also available under `jabr::linalg`) provide the
NumPy-style API and create a default workspace per call:

- Array creation: `zeros`, `ones`, `eye`, `array`.
- Products and inner products: `matmul`, `matmul_vec`, `matmul_row_vec`, `dot`,
  `dot_vec`, `inner`, `vdot`, `outer`.
- Norms and reductions: `norm`, `matrix_norm` (`frobenius_norm`), `trace`.
- Linear algebra: `solve`, `solve_vec`, `inv`, `det`, `slogdet`, `cholesky`,
  `qr`, `qr_pivoted`, `lu`, `lq`, `ldlt`, `solve_triangular` and
  `solve_triangular_mat`.

```rust
let a = jabr::array(&[4.0, 1.0, 1.0, 3.0], 2, 2)?;
let x = jabr::solve_vec(&a, &[1.0, 2.0])?;
let det = jabr::det(&a)?;
let l = jabr::cholesky(&a)?;
let (q, r) = jabr::qr(&a)?;
let (p, llu, u) = jabr::lu(&a)?;
```

Errors are returned as `Result<_, Error>`; `Error` has `op`, `status`, `info`
(1-based pivot for singular/not-positive-definite failures) and
`is_singular()` / `is_not_positive_definite()` helpers.

## Full example

The complete runnable example is `rust/examples/usage.rs`. From `rust/`, run
`cargo run --example usage`.

```rust
//! Jabr Rust usage example. From the repository root:
//!
//! ```sh
//! cd rust && cargo run --example usage
//! ```
//!
//! The build script builds and locates libjabr automatically.

use jabr::{GemmOptions, Matrix, QROptions, TriMatrixOptions, Workspace};

fn main() -> Result<(), jabr::Error> {
    let ws = Workspace::<f64>::new_default()?;
    println!(
        "libjabr: {} (max threads: {})",
        jabr::library_path()?,
        ws.max_threads()
    );

    // Owned row-major matrices and zero-copy views.
    let a = Matrix::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)?;
    let b = Matrix::from_slice(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3, 2)?;
    let c = ws.mul(&a, &b)?;
    println!(
        "A * B = [{} {}; {} {}]",
        c.at(0, 0),
        c.at(0, 1),
        c.at(1, 0),
        c.at(1, 1)
    );
    assert_eq!((c.at(0, 0), c.at(1, 1)), (4.0, 11.0));

    // Explicit GEMM with alpha/beta and threads; transposed views are copies
    // in Matrix::transpose() (the C ABI also accepts Op::T directly).
    let mut out = Matrix::zeros(2, 2);
    ws.gemm(
        &mut out,
        &a,
        &b,
        2.0,
        0.0,
        GemmOptions {
            threads: 2,
            ..Default::default()
        },
    )?;
    assert_eq!(out.at(0, 0), 8.0);
    let g = ws.mul(&a, &a.transpose())?;
    println!("A * A^T = [{} {}]", g.at(0, 0), g.at(0, 1));

    // BLAS level 1 and a triangular solve.
    let x = [1.0, 2.0, 3.0];
    let mut y = [4.0, 5.0, 6.0];
    println!("dot = {}", ws.dotu(&x, &y)?);
    println!("nrm2 = {}", ws.nrm2(&x)?);
    ws.axpy(2.0, &x, &mut y)?;
    println!("axpy = {y:?}");

    let l_data = [2.0, 0.0, 1.0, 4.0];
    let mut xmat = Matrix::from_slice(&[2.0, 4.0, 5.0, 6.0], 2, 2)?;
    let l = Matrix::from_slice(&l_data, 2, 2)?;
    ws.trsm(
        &l,
        &mut xmat,
        1.0,
        TriMatrixOptions {
            lower: true,
            threads: 2,
            ..Default::default()
        },
    )?;
    println!(
        "L^-1 B = [{} {}; {} {}]",
        xmat.at(0, 0),
        xmat.at(0, 1),
        xmat.at(1, 0),
        xmat.at(1, 1)
    );

    // LinearAlgebra-style dense factorizations.
    let spd = Matrix::from_slice(&[4.0, 1.0, 0.0, 1.0, 4.0, 1.0, 0.0, 1.0, 4.0], 3, 3)?;
    let chol = ws.cholesky(&spd)?;
    println!(
        "Cholesky det = {}, L[0,0] = {}",
        chol.det()?,
        chol.l().at(0, 0)
    );
    let rhs = [1.0, 2.0, 3.0];
    let sol = chol.solve_vec(&rhs)?;
    println!("Cholesky solve = {sol:?}");
    let rec = chol.reconstruct()?;
    assert!((rec.at(1, 1) - 4.0).abs() < 1e-12);

    let solved = ws.solve_vec(&spd, &rhs)?;
    println!("LU solve = {solved:?}");
    let inv = ws.inv(&spd)?;
    println!("inv[0,0] = {}", inv.at(0, 0));
    println!("det = {}", ws.det(&spd)?);

    let qr = ws.qr(&a)?;
    let r = qr.r();
    println!("QR R[0,0] = {}", r.at(0, 0));
    let piv = ws.qr_with(
        &a,
        QROptions {
            pivot: true,
            ..Default::default()
        },
    )?;
    println!("QR pivoted permutation = {:?}", piv.p());
    let lq = ws.lq(&a)?;
    let lq_rec = lq.reconstruct()?;
    assert!((lq_rec.at(0, 2) - 3.0).abs() < 1e-12);

    println!("All Rust examples passed.");
    Ok(())
}
```

## License and provenance

The Rust crate is MIT-licensed. Its implementation was written from scratch for
Jabr; factor objects and solve semantics follow Jabr's own MIT-licensed
Julia/Zig API and Julia's MIT-licensed `LinearAlgebra` conventions. NumPy-style
function conventions are used for familiarity and interoperability; NumPy is
permissively licensed (BSD-3-Clause, not copyleft) and is an optional
compatibility target rather than a dependency, and no source code from it is
copied or linked into the crate. No GPL or copyleft library was used as API
inspiration or consulted.
