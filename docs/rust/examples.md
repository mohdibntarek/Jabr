# Full Rust example

The complete runnable example is `rust/examples/usage.rs`. From `rust/`, run `cargo run --example usage`.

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

    // Julia LinearAlgebra-style dense factorizations.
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

    // Eigenvalues and singular values.
    let sym = Matrix::from_slice(&[2.0, 1.0, 1.0, 2.0], 2, 2)?;
    let eig = ws.eigen_sym(&sym)?;
    println!("eigenvalues = {:?}", eig.values()); // [1, 3]
    assert!((eig.reconstruct()?.at(0, 1) - 1.0).abs() < 1e-12);
    let svd = ws.svd(&a)?;
    println!("singular values = {:?}", svd.s());
    assert!((svd.reconstruct()?.at(0, 2) - 3.0).abs() < 1e-12);

    println!("All Rust examples passed.");
    Ok(())
}
```

See the [quick start](index.md), [matrices](matrices.md),
[operations and BLAS](operations.md), [dense factorizations](factorizations.md)
and [NumPy-style API](numpy.md) guides for walkthroughs of each section.
