use jabr::{
    Complex64, EigenOptions, Error, GemmOptions, GemmtOptions, LDLTOptions, Matrix, QROptions,
    RankKOptions, SVDOptions, SparseCholeskyOptions, SparseMatrix, SpmmOptions, SymOptions,
    SymmOptions, SymvOptions, TriMatrixOptions, TriVecOptions, Workspace,
};

fn approx(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

fn ws64() -> Workspace<f64> {
    Workspace::<f64>::new(2).unwrap()
}

#[test]
fn info_and_types() {
    jabr::load().unwrap();
    assert_eq!(jabr::version().unwrap(), 4);
    assert!(!jabr::library_path().unwrap().is_empty());
    assert!(jabr::has_type("f64").unwrap());
    assert!(!jabr::available_tags().unwrap().is_empty());
    assert_eq!(jabr::scalar_size("f64").unwrap(), 8);
    assert!(jabr::scalar_size("bogus").is_err());
}

#[test]
fn gemm_and_layouts() {
    let ws = ws64();
    let a = Matrix::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3).unwrap();
    let b = Matrix::from_slice(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3, 2).unwrap();
    let c = ws.mul(&a, &b).unwrap();
    assert_eq!(c.data(), &[4.0, 5.0, 10.0, 11.0]);
    assert_eq!(a.transpose().shape(), (3, 2));
    // Column-major wrapped output.
    let mut col_data = vec![0.0; 4];
    let cview = MatrixViewMutExt::col(&mut col_data, 2, 2);
    ws.gemm(cview, &a, &b, 2.0, 0.0, GemmOptions::default())
        .unwrap();
    // col-major (0,0)=8, (1,0)=20, (0,1)=10, (1,1)=22
    assert_eq!(col_data, vec![8.0, 20.0, 10.0, 22.0]);
    let g = ws.mul(&a, &a.transpose()).unwrap();
    assert_eq!(g.at(0, 0), 14.0);
    assert_eq!(g.at(0, 1), 32.0);
    assert_eq!(g.at(1, 1), 77.0);
}

struct MatrixViewMutExt;
impl MatrixViewMutExt {
    fn col(data: &mut [f64], rows: usize, cols: usize) -> jabr::MatrixViewMut<'_, f64> {
        jabr::MatrixViewMut::from_col_major(data, rows, cols).unwrap()
    }
}

#[test]
fn level1_and_2_and_3() {
    let ws = ws64();
    assert_eq!(ws.dotu(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap(), 32.0);
    assert_eq!(ws.nrm2(&[3.0, 4.0]).unwrap(), 5.0);
    assert_eq!(ws.asum(&[-1.0, 2.0, -3.0]).unwrap(), 6.0);
    assert_eq!(ws.iamax(&[1.0, -5.0, 3.0]).unwrap(), 2);
    let mut y = vec![4.0, 5.0, 6.0];
    ws.axpy(2.0, &[1.0, 2.0, 3.0], &mut y).unwrap();
    assert_eq!(y, vec![6.0, 9.0, 12.0]);
    ws.axpby(1.0, &[1.0, 2.0, 3.0], 0.5, &mut y).unwrap();
    assert_eq!(y, vec![4.0, 6.5, 9.0]);
    let mut z = vec![0.0, 0.0, 0.0];
    ws.copy(&y, &mut z).unwrap();
    assert_eq!(z, y);
    ws.scal(3.0, &mut z).unwrap();
    assert_eq!(z[0], 12.0);
    ws.swap(&mut y, &mut z).unwrap();
    assert_eq!(y[0], 12.0);
    let mut rx = [1.0];
    let mut ry = [0.0];
    ws.rot(&mut rx, &mut ry, 0.5, 0.5).unwrap();
    assert!(approx(rx[0], 0.5, 1e-12));
    assert!(approx(ry[0], -0.5, 1e-12));
    let (r, c, s) = ws.rotg(3.0, 4.0).unwrap();
    assert!(approx(r, 5.0, 1e-12) && approx(c, 0.6, 1e-12) && approx(s, 0.8, 1e-12));
    let param = [0.0, 0.0, -0.5, 0.5, 1.0];
    let mut mx = [1.0, 2.0];
    let mut my = [3.0, 4.0];
    ws.rotm(&mut mx, &mut my, &param).unwrap();
    assert!(approx(mx[0], 2.5, 1e-12) && approx(my[0], 2.5, 1e-12));
    let (d1, d2, x1, p) = ws.rotmg(1.0, 2.0, 3.0, 4.0).unwrap();
    assert!(d1 != 0.0 && d2 != 0.0 && x1 != 0.0 && p.len() == 5);

    let a = Matrix::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3).unwrap();
    let mut yv = vec![0.0, 0.0];
    ws.gemv(&a, &[1.0, 1.0, 1.0], &mut yv, 1.0, 0.0, Default::default())
        .unwrap();
    assert_eq!(yv, vec![6.0, 15.0]);
    let mut c = Matrix::from_slice(&[0.0, -1.0, 0.0, 0.0], 2, 2).unwrap();
    ws.rankk(
        &mut c,
        &a,
        1.0,
        0.0,
        RankKOptions {
            lower: true,
            threads: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        (c.at(0, 0), c.at(1, 0), c.at(1, 1), c.at(0, 1)),
        (14.0, 32.0, 77.0, -1.0)
    );

    // Packed spmv/spr and triangular solve.
    let mut ap = vec![1.0, 2.0, 3.0];
    let mut py = vec![0.0, 0.0];
    ws.spmv(&ap, 2, &[1.0, 1.0], &mut py, 1.0, 0.0, Default::default())
        .unwrap();
    assert_eq!(py, vec![3.0, 5.0]);
    ws.spr(&mut ap, 2, &[1.0, 0.0], 1.0, Default::default())
        .unwrap();
    assert_eq!(ap[0], 2.0);
    let l = Matrix::from_slice(&[2.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 3.0, 4.0], 3, 3).unwrap();
    let mut x = Matrix::from_slice(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3, 2).unwrap();
    ws.trsm(
        &l,
        &mut x,
        1.0,
        TriMatrixOptions {
            lower: true,
            ..Default::default()
        },
    )
    .unwrap();
    let want = [0.5, 0.0, -0.5, 1.0, 0.625, -0.5];
    for (i, w) in want.iter().enumerate() {
        assert!(
            approx(x.data()[i], *w, 1e-12),
            "{i}: {} vs {w}",
            x.data()[i]
        );
    }

    // Symm, Trmm, Gemmt, Ger, Syr2, Smm.
    let sym = Matrix::from_slice(&[2.0, 1.0, 1.0, 3.0], 2, 2).unwrap();
    let mut b = Matrix::from_slice(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
    let mut co = Matrix::zeros(2, 2);
    ws.symm(&mut co, &sym, &b, 1.0, 0.0, SymmOptions::default())
        .unwrap();
    assert_eq!(co.data(), &[5.0, 8.0, 10.0, 14.0]);
    ws.trmm(&sym, &mut b, 1.0, TriMatrixOptions::default())
        .unwrap();
    assert_eq!(b.data(), &[5.0, 8.0, 9.0, 12.0]);
    let mut gtm = Matrix::zeros(2, 2);
    ws.gemmt(
        &mut gtm,
        &a,
        &a.transpose(),
        1.0,
        0.0,
        GemmtOptions::default(),
    )
    .unwrap();
    assert_eq!((gtm.at(0, 0), gtm.at(0, 1)), (14.0, 32.0));
    ws.ger(&mut gtm, &[1.0, 2.0], &[3.0, 4.0], 1.0, false)
        .unwrap();
    assert_eq!(gtm.at(0, 0), 17.0);
    let mut sy = Matrix::zeros(2, 2);
    ws.syr2(
        &mut sy,
        &[1.0, 0.0],
        &[0.0, 1.0],
        1.0,
        SymOptions::default(),
    )
    .unwrap();
    assert_eq!(sy.at(0, 1), 1.0);
    let mut sp_vec = vec![0.0, 0.0];
    ws.symv(
        &sym,
        &[1.0, 1.0],
        &mut sp_vec,
        1.0,
        0.0,
        SymvOptions::default(),
    )
    .unwrap();
    assert_eq!(sp_vec, vec![3.0, 4.0]);
    let mut px = [1.0, 2.0];
    ws.trmv(&sym, &mut px, TriVecOptions::default()).unwrap();
    assert_eq!(px, [4.0, 6.0]);
    // Spmm on packed upper sym [[1,2],[2,3]].
    let ap2 = [1.0, 2.0, 3.0];
    let mut sm = Matrix::zeros(2, 2);
    ws.spmm(&ap2, 2, &b, &mut sm, 1.0, 0.0, SpmmOptions::default())
        .unwrap();
    assert_eq!(sm.at(0, 0), 23.0);
}

fn tridiag4(n: usize) -> Matrix<f64> {
    let mut m = Matrix::zeros(n, n);
    for i in 0..n {
        m.set(i, i, 4.0);
        if i + 1 < n {
            m.set(i, i + 1, 1.0);
            m.set(i + 1, i, 1.0);
        }
    }
    m
}

#[test]
fn factorizations() {
    let ws = ws64();
    let a = tridiag4(4);
    let b = [1.0, 2.0, 3.0, 4.0];

    let chol = ws.cholesky(&a).unwrap();
    assert!(chol.success());
    assert!(approx(chol.det().unwrap(), 209.0, 1e-10));
    let sol = chol.solve_vec(&b).unwrap();
    assert!(approx(4.0 * sol[0] + sol[1], b[0], 1e-10));
    let rec = chol.reconstruct().unwrap();
    assert!(approx(rec.at(0, 0), 4.0, 1e-10));
    assert!(approx(chol.u().at(1, 0), chol.l().at(0, 1), 1e-12));
    let sol_m = chol.solve(&Matrix::from_slice(&b, 4, 1).unwrap()).unwrap();
    assert!(approx(sol_m.at(0, 0), sol[0], 1e-12));

    let lu = ws.lu(&a).unwrap();
    assert!(lu.success());
    let sol = lu.solve_vec(&b).unwrap();
    assert!(approx(4.0 * sol[0] + sol[1], b[0], 1e-10));
    let rec = lu.reconstruct().unwrap();
    assert!(approx(rec.at(2, 3), 1.0, 1e-10));
    assert!(approx(lu.det().unwrap(), 209.0, 1e-10));
    let rect = Matrix::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3).unwrap();
    let lu_rect = ws.lu(&rect).unwrap();
    assert_eq!(lu_rect.l().shape(), (2, 2));
    assert!(approx(lu_rect.l().at(1, 0), 0.25, 1e-12));
    assert_eq!(lu_rect.u().shape(), (2, 3));

    let ld = ws.ldlt(&a).unwrap();
    assert!(ld.success());
    let sol = ld.solve_vec(&b).unwrap();
    assert!(approx(4.0 * sol[0] + sol[1], b[0], 1e-10));
    let rec = ld.reconstruct().unwrap();
    assert!(approx(rec.at(0, 0), 4.0, 1e-10));
    assert!(approx(ld.det().unwrap(), 209.0, 1e-10));
    let ldu = ws
        .ldlt_with(
            &a,
            LDLTOptions {
                unpivoted: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(ldu.success());
    let sol = ldu.solve_vec(&b).unwrap();
    assert!(approx(4.0 * sol[0] + sol[1], b[0], 1e-10));

    let qrmat = Matrix::from_slice(&[2.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 4.0], 3, 3).unwrap();
    let qr = ws.qr(&qrmat).unwrap();
    assert!(qr.success());
    assert_eq!(qr.q().shape(), (3, 3));
    let rec = qr.reconstruct().unwrap();
    for i in 0..3 {
        for j in 0..3 {
            assert!(approx(rec.at(i, j), qrmat.at(i, j), 1e-10));
        }
    }
    let tall = Matrix::from_slice(&[1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0], 4, 2).unwrap();
    let qrt = ws.qr(&tall).unwrap();
    let sol = qrt.solve_vec(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    assert_eq!(sol.len(), 2);
    let qrp = ws
        .qr_with(
            &qrmat,
            QROptions {
                pivot: true,
                ..Default::default()
            },
        )
        .unwrap();
    let prec = qrp.reconstruct().unwrap();
    for i in 0..3 {
        for j in 0..3 {
            assert!(approx(prec.at(i, j), qrmat.at(i, j), 1e-10));
        }
    }
    assert!(qrp.det().unwrap().abs() > 1e-12);

    let lq = ws
        .lq(&Matrix::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3).unwrap())
        .unwrap();
    assert!(lq.success());
    let a23 = Matrix::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3).unwrap();
    let lqrec = lq.reconstruct().unwrap();
    for i in 0..2 {
        for j in 0..3 {
            assert!(approx(lqrec.at(i, j), a23.at(i, j), 1e-10));
        }
    }
    assert_eq!(lq.solve_vec(&[1.0, 2.0]).unwrap().len(), 3);
    let lqs = ws.lq(&qrmat).unwrap();
    assert!(lqs.det().unwrap().abs() > 1e-12);
}

#[test]
fn linalg_convenience() {
    let ws = ws64();
    let a = tridiag4(3);
    let b = [1.0, 2.0, 3.0];
    let x = ws.solve_vec(&a, &b).unwrap();
    assert!(approx(4.0 * x[0] + x[1], b[0], 1e-10));
    let inv = ws.inv(&a).unwrap();
    let prod = ws.mul(&a, &inv).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let want = if i == j { 1.0 } else { 0.0 };
            assert!(approx(prod.at(i, j), want, 1e-10));
        }
    }
    assert!(approx(ws.det(&a).unwrap(), 56.0, 1e-10));
    let rhs = Matrix::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 2).unwrap();
    let sol = ws.solve(&a, &rhs).unwrap();
    assert_eq!(sol.shape(), (3, 2));
    let bad = Matrix::from_slice(&[1.0, 2.0, 2.0, 4.0], 2, 2).unwrap();
    let err: Error = ws.solve_vec(&bad, &[1.0, 2.0]).unwrap_err();
    assert!(err.is_singular());
}

#[test]
fn complex_if_available() {
    if !jabr::has_type("c64").unwrap() {
        return;
    }
    let ws = Workspace::<Complex64>::new(2).unwrap();
    let a = Matrix::from_slice(
        &[
            Complex64::new(1.0, 1.0),
            Complex64::new(0.0, 2.0),
            Complex64::new(3.0, 0.0),
            Complex64::new(1.0, -1.0),
        ],
        2,
        2,
    )
    .unwrap();
    let b = Matrix::from_slice(
        &[
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(1.0, 0.0),
        ],
        2,
        2,
    )
    .unwrap();
    let c = ws.mul(&a, &b).unwrap();
    for i in 0..2 {
        for j in 0..2 {
            assert_eq!(c.at(i, j), a.at(i, j));
        }
    }
    let d = ws
        .dotc(
            &[Complex64::new(1.0, 1.0), Complex64::new(2.0, 0.0)],
            &[Complex64::new(3.0, 0.0), Complex64::new(0.0, 4.0)],
        )
        .unwrap();
    assert_eq!(d, Complex64::new(3.0, 5.0));

    let h = Matrix::from_slice(
        &[
            Complex64::new(2.0, 0.0),
            Complex64::new(1.0, 1.0),
            Complex64::new(1.0, -1.0),
            Complex64::new(3.0, 0.0),
        ],
        2,
        2,
    )
    .unwrap();
    let chol = ws.cholesky(&h).unwrap();
    let rec = chol.reconstruct().unwrap();
    for i in 0..2 {
        for j in 0..2 {
            assert!((rec.at(i, j) - h.at(i, j)).norm() < 1e-10);
        }
    }
    let rhs = [Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)];
    let x = ws.solve_vec(&h, &rhs).unwrap();
    let xm = Matrix::from_slice(&x, 2, 1).unwrap();
    let r = ws.mul(&h, &xm).unwrap();
    for i in 0..2 {
        assert!((r.at(i, 0) - rhs[i]).norm() < 1e-10);
    }
    let ld = ws.ldlt(&h).unwrap();
    assert!(ld.hermitian());
    assert!(ld.solve_vec(&rhs).is_ok());
    let qr = ws.qr(&a).unwrap();
    let rec = qr.reconstruct().unwrap();
    for i in 0..2 {
        for j in 0..2 {
            assert!((rec.at(i, j) - a.at(i, j)).norm() < 1e-10);
        }
    }
    let lq = ws.lq(&a).unwrap();
    let rec = lq.reconstruct().unwrap();
    for i in 0..2 {
        for j in 0..2 {
            assert!((rec.at(i, j) - a.at(i, j)).norm() < 1e-10);
        }
    }
    let lc = jabr::cholesky(&h).unwrap();
    let rec_c = jabr::matmul(&lc, &lc.adjoint()).unwrap();
    assert!((rec_c.at(1, 1) - h.at(1, 1)).norm() < 1e-10);
    let (_, _) = jabr::slogdet(&h).unwrap();
}

#[test]
fn float32() {
    let ws = Workspace::<f32>::new(1).unwrap();
    let a = Matrix::from_slice(&[1.0f32, 2.0, 3.0, 4.0], 2, 2).unwrap();
    let b = Matrix::from_slice(&[5.0f32, 6.0], 2, 1).unwrap();
    let c = ws.mul(&a, &b).unwrap();
    assert_eq!(c.at(0, 0), 17.0);
    assert_eq!(
        ws.dotu(&[1.0f32, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap(),
        32.0
    );
}

#[test]
fn numpy_api() {
    let a = jabr::array(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
    let b = jabr::eye::<f64>(2);
    let c = jabr::matmul(&a, &b).unwrap();
    assert_eq!(c.data(), a.data());
    let d = jabr::dot(&a, &b).unwrap();
    assert_eq!(d.at(1, 1), 4.0);
    assert_eq!(
        jabr::dot_vec(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap(),
        32.0
    );
    assert_eq!(
        jabr::inner(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap(),
        32.0
    );
    assert_eq!(
        jabr::vdot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap(),
        32.0
    );
    let o = jabr::outer(&[1.0, 2.0], &[3.0, 4.0]);
    assert_eq!((o.at(0, 0), o.at(1, 1)), (3.0, 8.0));
    assert_eq!(jabr::norm(&[3.0, 4.0]).unwrap(), 5.0);
    assert!(approx(
        jabr::matrix_norm(&a).unwrap(),
        30.0f64.sqrt(),
        1e-12
    ));
    assert!(approx(
        jabr::frobenius_norm(&a).unwrap(),
        30.0f64.sqrt(),
        1e-12
    ));
    assert_eq!(jabr::trace(&a).unwrap(), 5.0);
    assert_eq!(jabr::zeros::<f64>(2, 3).shape(), (2, 3));
    assert_eq!(jabr::ones::<f64>(2, 3).at(1, 2), 1.0);
    let y = jabr::matmul_vec(&a, &[1.0, 1.0]).unwrap();
    assert_eq!(y, vec![3.0, 7.0]);
    let row = jabr::matmul_row_vec(&[1.0, 1.0], &a).unwrap();
    assert_eq!(row, vec![4.0, 6.0]);

    let spd = Matrix::from_slice(&[4.0, 1.0, 0.0, 1.0, 4.0, 1.0, 0.0, 1.0, 4.0], 3, 3).unwrap();
    let l = jabr::cholesky(&spd).unwrap();
    let rec = jabr::matmul(&l, &l.transpose()).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            assert!(approx(rec.at(i, j), spd.at(i, j), 1e-10));
        }
    }

    let tall = Matrix::from_slice(&[1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0], 4, 2).unwrap();
    let (q, r) = jabr::qr(&tall).unwrap();
    let qr_rec = jabr::matmul(&q, &r).unwrap();
    for i in 0..4 {
        for j in 0..2 {
            assert!(approx(qr_rec.at(i, j), tall.at(i, j), 1e-10));
        }
    }
    let a23 = Matrix::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3).unwrap();
    let (qp, rp, perm) = jabr::qr_pivoted(&a23).unwrap();
    assert_eq!(perm.len(), 3);
    assert_eq!(qp.shape(), (2, 2));
    assert_eq!(rp.shape(), (2, 3));

    let (p, llu, u) = jabr::lu(&spd).unwrap();
    let pl = jabr::matmul(&p, &llu).unwrap();
    let lu_rec = jabr::matmul(&pl, &u).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            assert!(approx(lu_rec.at(i, j), spd.at(i, j), 1e-10));
        }
    }

    let (llq, qlq) = jabr::lq(&a23).unwrap();
    let lq_rec = jabr::matmul(&llq, &qlq).unwrap();
    for i in 0..2 {
        for j in 0..3 {
            assert!(approx(lq_rec.at(i, j), a23.at(i, j), 1e-10));
        }
    }

    let (lld, dld, pld) = jabr::ldlt(&spd).unwrap();
    let ld = jabr::matmul(&lld, &dld).unwrap();
    let ld_rec = jabr::matmul(&ld, &lld.transpose()).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            assert!(approx(ld_rec.at(i, j), spd.at(pld[i], pld[j]), 1e-10));
        }
    }

    let rhs = [1.0, 2.0, 3.0];
    let sol = jabr::solve_vec(&spd, &rhs).unwrap();
    assert!(approx(4.0 * sol[0] + sol[1], 1.0, 1e-10));
    let bm = Matrix::from_slice(&rhs, 3, 1).unwrap();
    let sm = jabr::solve(&spd, &bm).unwrap();
    assert!(approx(4.0 * sm.at(0, 0) + sm.at(1, 0), 1.0, 1e-10));
    let inv = jabr::inv(&spd).unwrap();
    let prod = jabr::matmul(&spd, &inv).unwrap();
    assert!(approx(prod.at(0, 0), 1.0, 1e-10));
    assert!(approx(jabr::det(&spd).unwrap(), 56.0, 1e-10));
    let (sign, logabs) = jabr::slogdet(&spd).unwrap();
    assert!(approx(sign, 1.0, 1e-10));
    assert!(approx(logabs, 56.0f64.ln(), 1e-10));
    // An infinite pivot keeps its sign (not Inf / Inf = NaN).
    let ninf = Matrix::from_slice(&[f64::NEG_INFINITY, 0.0, 0.0, 1.0], 2, 2).unwrap();
    let (sign, logabs) = jabr::slogdet(&ninf).unwrap();
    assert_eq!(sign, -1.0);
    assert_eq!(logabs, f64::INFINITY);
    // A NaN pivot wins over a zero pivot (as in Julia).
    let zn = Matrix::from_slice(&[0.0, 0.0, 1.0, f64::NAN], 2, 2).unwrap();
    let (sign, logabs) = jabr::slogdet(&zn).unwrap();
    assert!(sign.is_nan() && logabs.is_nan());
    // A zero pivot with an infinite one is NaN (-Inf + Inf, as in Julia).
    let zi = Matrix::from_slice(&[f64::INFINITY, 0.0, 0.0, 0.0], 2, 2).unwrap();
    let (sign, logabs) = jabr::slogdet(&zi).unwrap();
    assert!(sign.is_nan() && logabs.is_nan());
    // Complex moduli neither overflow nor underflow.
    let big = Matrix::from_slice(&[jabr::Complex64::new(1e200, 0.0)], 1, 1).unwrap();
    assert!(approx(
        jabr::slogdet(&big).unwrap().1,
        200.0 * 10f64.ln(),
        1e-9
    ));
    let tiny = Matrix::from_slice(&[jabr::Complex64::new(1e-200, 0.0)], 1, 1).unwrap();
    assert!(approx(
        jabr::slogdet(&tiny).unwrap().1,
        -200.0 * 10f64.ln(),
        1e-9
    ));

    let lower = Matrix::from_slice(&[2.0, 0.0, 1.0, 4.0], 2, 2).unwrap();
    let x = jabr::solve_triangular(
        &lower,
        &[2.0, 5.0],
        jabr::SolveTriangularOptions {
            lower: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(approx(x[0], 1.0, 1e-12) && approx(x[1], 1.0, 1e-12));
    let bmat = Matrix::from_slice(&[2.0, 4.0, 5.0, 6.0], 2, 2).unwrap();
    let xm = jabr::solve_triangular_mat(
        &lower,
        &bmat,
        jabr::SolveTriangularOptions {
            lower: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(approx(xm.at(0, 0), 1.0, 1e-12) && approx(xm.at(1, 1), 1.0, 1e-12));
}

fn max_diff(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    let mut d: f64 = 0.0;
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            d = d.max((a.at(i, j) - b.at(i, j)).abs());
        }
    }
    d
}

#[test]
fn eigen_and_svd() {
    let ws = ws64();
    let s = Matrix::from_slice(&[4.0, 1.0, 2.0, 1.0, 3.0, 0.0, 2.0, 0.0, 5.0], 3, 3).unwrap();
    let f = ws.eigen_sym(s.as_view()).unwrap();
    let w = f.values();
    assert!(w[0] < w[1] && w[1] < w[2]);
    assert!(max_diff(&f.reconstruct().unwrap(), &s) < 1e-12);
    let wl = ws
        .eigvals_sym_with(
            s.as_view(),
            EigenOptions {
                lower: true,
                ..Default::default()
            },
        )
        .unwrap();
    for i in 0..3 {
        assert!(approx(wl[i], w[i], 1e-12));
    }
    // General solver: complex eigenpairs for a real rotation.
    let r = Matrix::from_slice(&[0.0, -1.0, 1.0, 0.0], 2, 2).unwrap();
    let g = ws.eigen(r.as_view()).unwrap();
    assert!(approx(g.values()[0].im.abs(), 1.0, 1e-12));
    let back = g.reconstruct().unwrap();
    for i in 0..2 {
        for j in 0..2 {
            assert!(approx(back.at(i, j).re, r.at(i, j), 1e-12));
            assert!(back.at(i, j).im.abs() < 1e-12);
        }
    }
    assert_eq!(ws.eigvals(r.as_view()).unwrap().len(), 2);
    // SVD, thin and full.
    let b = Matrix::from_slice(&[3.0, 0.0, 4.0, 5.0, 0.0, 0.0], 3, 2).unwrap();
    let f = ws.svd(b.as_view()).unwrap();
    assert_eq!((f.u().rows(), f.u().cols()), (3, 2));
    assert!(approx(f.s()[0], 45f64.sqrt(), 1e-12));
    assert!(approx(f.s()[1], 5f64.sqrt(), 1e-12));
    assert!(max_diff(&f.reconstruct().unwrap(), &b) < 1e-12);
    assert!(max_diff(&f.v(), &f.vt().transpose()) < 1e-15);
    let ff = ws
        .svd_with(
            b.as_view(),
            SVDOptions {
                full: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(ff.u().cols(), 3);
    assert!(max_diff(&ff.reconstruct().unwrap(), &b) < 1e-12);
    assert_eq!(ws.svdvals(b.as_view()).unwrap(), f.s());
    // Errors and empty inputs.
    assert!(ws.eigen(b.as_view()).is_err());
    let e = Matrix::<f64>::zeros(0, 0);
    assert!(ws.eigvals_sym(e.as_view()).unwrap().is_empty());
    let wide = Matrix::<f64>::zeros(0, 3);
    assert!(ws.svdvals(wide.as_view()).unwrap().is_empty());
}

#[test]
fn eigen_and_svd_numpy_style() {
    let a = Matrix::from_slice(&[2.0, 1.0, 1.0, 2.0], 2, 2).unwrap();
    let (w, v) = jabr::eigh(&a).unwrap();
    assert!(approx(w[0], 1.0, 1e-12) && approx(w[1], 3.0, 1e-12));
    assert_eq!(v.rows(), 2);
    assert_eq!(jabr::eigvalsh(&a).unwrap().len(), 2);
    let (wc, vc) = jabr::eig(&a).unwrap();
    assert_eq!((wc.len(), vc.rows()), (2, 2));
    assert_eq!(jabr::eigvals(&a).unwrap().len(), 2);
    let b = Matrix::from_slice(&[3.0, 0.0, 4.0, 5.0, 0.0, 0.0], 3, 2).unwrap();
    let (u, s, vh) = jabr::svd(&b).unwrap();
    assert_eq!((u.rows(), u.cols(), vh.rows()), (3, 3, 2));
    let (ut, st, _) = jabr::svd_thin(&b).unwrap();
    assert_eq!(ut.cols(), 2);
    assert_eq!(s, st);
    assert_eq!(jabr::svdvals(&b).unwrap(), s);
    assert!(approx(
        jabr::spectral_norm(&b).unwrap(),
        45f64.sqrt(),
        1e-12
    ));
    assert!(approx(jabr::cond(&a).unwrap(), 3.0, 1e-12));
    let z = Matrix::from_slice(&[0.0, 0.0, 0.0, 0.0], 2, 2).unwrap();
    assert_eq!(jabr::cond(&z).unwrap(), f64::INFINITY);
    let empty = Matrix::<f64>::zeros(0, 3);
    assert_eq!(
        jabr::cond(&empty).unwrap_err().status,
        jabr::Status::InvalidArgument
    );
    assert!(jabr::spectral_norm(&empty).is_err());
    // Rank-1 matrix: default tolerance drops the zero singular value.
    let r1 = Matrix::from_slice(&[1.0, 2.0, 2.0, 4.0], 2, 2).unwrap();
    assert_eq!(jabr::matrix_rank(&r1, None).unwrap(), 1);
    assert_eq!(jabr::matrix_rank(&a, None).unwrap(), 2);
    assert_eq!(jabr::matrix_rank(&a, Some(2.0)).unwrap(), 1);
    assert_eq!(jabr::matrix_rank(&empty, None).unwrap(), 0);
    // pinv(B) * B == I for full-column-rank B; pinv of a rank-1 matrix is finite.
    let pb = jabr::pinv(&b, None).unwrap();
    assert_eq!((pb.rows(), pb.cols()), (2, 3));
    let pbb = jabr::matmul(&pb, &b).unwrap();
    for i in 0..2 {
        for j in 0..2 {
            let want = if i == j { 1.0 } else { 0.0 };
            assert!(approx(pbb[(i, j)], want, 1e-12));
        }
    }
    let pr1 = jabr::pinv(&r1, None).unwrap();
    assert!(approx(pr1[(0, 0)], 1.0 / 25.0, 1e-12));
    assert!(jabr::pinv(&r1, Some(f64::NAN)).is_err());
    assert!(jabr::matrix_rank(&r1, Some(-1.0)).is_err());
    let pe = jabr::pinv(&empty, None).unwrap();
    assert_eq!((pe.rows(), pe.cols()), (3, 0));
}

#[test]
fn eigen_and_svd_complex_and_f32() {
    let a32 = Matrix::from_slice(&[2.0f32, 1.0, 1.0, 2.0], 2, 2).unwrap();
    let w = jabr::eigvalsh(&a32).unwrap();
    assert!((w[0] - 1.0).abs() < 1e-5 && (w[1] - 3.0).abs() < 1e-5);
    assert_eq!(jabr::eigvals(&a32).unwrap().len(), 2);
    if !jabr::has_type("c64").unwrap() {
        return;
    }
    let h = Matrix::from_slice(
        &[
            Complex64::new(2.0, 0.0),
            Complex64::new(1.0, 1.0),
            Complex64::new(1.0, -1.0),
            Complex64::new(3.0, 0.0),
        ],
        2,
        2,
    )
    .unwrap();
    let w = jabr::eigvalsh(&h).unwrap();
    assert!(approx(w[0], 1.0, 1e-12) && approx(w[1], 4.0, 1e-12));
    let s = jabr::svdvals(&h).unwrap();
    assert!(approx(s[0], 4.0, 1e-12) && approx(s[1], 1.0, 1e-12));
}

#[test]
fn singular_det_is_zero() {
    let s = Matrix::from_slice(&[1.0, 2.0, 2.0, 4.0], 2, 2).unwrap();
    assert_eq!(jabr::det(&s).unwrap(), 0.0);
    assert_eq!(ws64().det(&s).unwrap(), 0.0);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn index_past_last_column_panics() {
    let m = Matrix::<f64>::zeros(3, 3);
    let _ = m[(0, 4)];
}

#[test]
fn overflowing_shapes_are_rejected() {
    // rows * cols wraps to 2 in release builds; it must not be accepted.
    assert!(jabr::Matrix::<f64>::from_vec(vec![0.0; 2], (usize::MAX / 2) + 2, 2).is_err());
    assert!(jabr::Matrix::<f64>::from_slice(&[0.0; 2], (usize::MAX / 2) + 2, 2).is_err());
}

#[test]
fn slogdet_overflowing_complex_pivot_keeps_direction() {
    if !jabr::has_type("c64").unwrap() {
        return;
    }
    // |1.5e308 + 1.5e308i| overflows, but the sign is still (1+i)/sqrt(2).
    let a = Matrix::from_slice(&[Complex64::new(1.5e308, 1.5e308)], 1, 1).unwrap();
    let (sign, logabs) = jabr::slogdet(&a).unwrap();
    let h = std::f64::consts::FRAC_1_SQRT_2;
    assert!((sign - Complex64::new(h, h)).norm() < 1e-12, "{sign:?}");
    assert!(logabs.is_infinite() && logabs > 0.0);
}

fn sparse_tridiag(n: usize) -> SparseMatrix<f64> {
    let mut triplets = Vec::new();
    for i in 0..n {
        triplets.push((i, i, 4.0));
        if i + 1 < n {
            triplets.push((i, i + 1, 1.0));
            triplets.push((i + 1, i, 1.0));
        }
    }
    SparseMatrix::from_triplets(n, n, &triplets).unwrap()
}

fn check_sparse_residual(a: &SparseMatrix<f64>, x: &[f64], b: &[f64]) {
    let ax = a.mul_vec(x).unwrap();
    assert_eq!(ax.len(), b.len());
    for (i, (&got, &want)) in ax.iter().zip(b.iter()).enumerate() {
        assert!(
            approx(got, want, 1e-9),
            "sparse residual row {i}: got {got}, want {want}"
        );
    }
}

#[test]
fn sparse_cholesky_and_ldlt() {
    let ws = ws64();
    let n = 5usize;
    let a = sparse_tridiag(n);
    assert_eq!(a.shape(), (n, n));
    assert_eq!(a.nnz(), 3 * n - 2);
    let b: Vec<f64> = (1..=n).map(|i| i as f64).collect();

    // Cholesky.
    let chol = ws.sparse_cholesky(&a).unwrap();
    assert!(chol.success());
    assert_eq!(chol.info(), 0);
    assert_eq!(chol.shape(), (n, n));
    let x = chol.solve_vec(&b).unwrap();
    assert_eq!(x.len(), n);
    check_sparse_residual(&a, &x, &b);
    // Repeated solve on the same factor.
    let x_rep = chol.solve_vec(&b).unwrap();
    for i in 0..n {
        assert!(approx(x[i], x_rep[i], 1e-12));
    }
    // Matrix right-hand side with two columns.
    let mut rhs_data = Vec::with_capacity(2 * n);
    for &bi in &b {
        rhs_data.push(bi);
        rhs_data.push(2.0 * bi);
    }
    let rhs = Matrix::from_slice(&rhs_data, n, 2).unwrap();
    let sol = chol.solve(&rhs).unwrap();
    assert_eq!(sol.shape(), (n, 2));
    for i in 0..n {
        assert!(approx(sol.at(i, 0), x[i], 1e-9));
        assert!(approx(sol.at(i, 1), 2.0 * x[i], 1e-9));
    }

    // LDLT.
    let ldlt = ws.sparse_ldlt(&a).unwrap();
    assert!(ldlt.success());
    assert_eq!(ldlt.info(), 0);
    assert_eq!(ldlt.shape(), (n, n));
    let lx = ldlt.solve_vec(&b).unwrap();
    check_sparse_residual(&a, &lx, &b);
    let lx_rep = ldlt.solve_vec(&b).unwrap();
    for i in 0..n {
        assert!(approx(lx[i], lx_rep[i], 1e-12));
    }
    let lsol = ldlt.solve(&rhs).unwrap();
    assert_eq!(lsol.shape(), (n, 2));
    for i in 0..n {
        assert!(approx(lsol.at(i, 0), lx[i], 1e-9));
        assert!(approx(lsol.at(i, 1), 2.0 * lx[i], 1e-9));
    }

    // Non-SPD input is rejected by Cholesky when checking is enabled; with
    // no_check the native factorization proceeds.
    let indef = SparseMatrix::from_triplets(2, 2, &[(0, 0, 1.0), (1, 1, -1.0)]).unwrap();
    let err = ws.sparse_cholesky(&indef).unwrap_err();
    assert!(err.is_not_positive_definite());
    let unchecked = ws
        .sparse_cholesky_with(&indef, SparseCholeskyOptions { no_check: true })
        .unwrap();
    // The first non-positive pivot (1-based column 2) is reported in info.
    assert!(!unchecked.success());
    assert_eq!(unchecked.info(), 2);
}

#[test]
fn sparse_lu_nonsymmetric() {
    let ws = ws64();
    let triplets = [
        (0, 0, 4.0),
        (0, 1, 1.0),
        (1, 0, 2.0),
        (1, 1, 5.0),
        (1, 2, 1.0),
        (2, 1, -1.0),
        (2, 2, 6.0),
        (2, 3, 1.0),
        (3, 2, 2.0),
        (3, 3, 7.0),
    ];
    let a = SparseMatrix::from_triplets(4, 4, &triplets).unwrap();
    let b = [1.0, -2.0, 3.0, 4.5];
    let lu = ws.sparse_lu(&a).unwrap();
    assert!(lu.success());
    assert_eq!(lu.info(), 0);
    assert_eq!(lu.shape(), (4, 4));
    let x = lu.solve_vec(&b).unwrap();
    check_sparse_residual(&a, &x, &b);
    let x_rep = lu.solve_vec(&b).unwrap();
    for i in 0..4 {
        assert!(approx(x[i], x_rep[i], 1e-12));
    }
    // Matrix RHS with two columns.
    let rhs_data = [1.0, 5.0, 2.0, 6.0, 3.0, 7.0, 4.0, 8.0];
    let rhs = Matrix::from_slice(&rhs_data, 4, 2).unwrap();
    let sol = lu.solve(&rhs).unwrap();
    assert_eq!(sol.shape(), (4, 2));
    for col in 0..2 {
        let bc: Vec<f64> = (0..4).map(|i| rhs.at(i, col)).collect();
        let xc: Vec<f64> = (0..4).map(|i| sol.at(i, col)).collect();
        check_sparse_residual(&a, &xc, &bc);
    }
}

#[test]
fn sparse_qr_tall_least_squares() {
    let ws = ws64();
    let triplets = [
        (0, 0, 1.0),
        (1, 0, 1.0),
        (2, 0, 1.0),
        (3, 0, 1.0),
        (0, 1, 1.0),
        (2, 1, 1.0),
        (4, 1, 1.0),
        (1, 2, 1.0),
        (3, 2, 1.0),
        (5, 2, 1.0),
    ];
    let a = SparseMatrix::from_triplets(6, 3, &triplets).unwrap();
    let qr = ws.sparse_qr(&a).unwrap();
    assert!(qr.success());
    assert_eq!(qr.info(), 0);
    assert_eq!(qr.shape(), (6, 3));

    // Exact RHS lying in the column space recovers the known solution.
    let x0 = [1.0, 2.0, 3.0];
    let b = a.mul_vec(&x0).unwrap();
    let x = qr.solve_vec(&b).unwrap();
    assert_eq!(x.len(), 3);
    for i in 0..3 {
        assert!(
            approx(x[i], x0[i], 1e-9),
            "QR solution[{i}] = {} want {}",
            x[i],
            x0[i]
        );
    }
    check_sparse_residual(&a, &x, &b);

    // Arbitrary RHS: the least-squares solution satisfies A^T (A x - b) ~ 0.
    let b2 = [1.0, -1.0, 2.0, 0.5, 3.0, -2.0];
    let x2 = qr.solve_vec(&b2).unwrap();
    let ax2 = a.mul_vec(&x2).unwrap();
    let rvec: Vec<f64> = (0..6).map(|i| ax2[i] - b2[i]).collect();
    let mut atr = [0.0f64; 3];
    for j in 0..3 {
        for p in a.colptr()[j]..a.colptr()[j + 1] {
            atr[j] += a.values()[p] * rvec[a.rowval()[p]];
        }
    }
    for (j, v) in atr.iter().enumerate() {
        assert!(v.abs() < 1e-9, "normal equation residual[{j}] = {v}");
    }

    // Matrix RHS with two columns.
    let mut rhs_data = Vec::with_capacity(12);
    for i in 0..6 {
        rhs_data.push(b[i]);
        rhs_data.push(b2[i]);
    }
    let rhs = Matrix::from_slice(&rhs_data, 6, 2).unwrap();
    let sol = qr.solve(&rhs).unwrap();
    assert_eq!(sol.shape(), (3, 2));
    for i in 0..3 {
        assert!(approx(sol.at(i, 0), x[i], 1e-9));
        assert!(approx(sol.at(i, 1), x2[i], 1e-9));
    }

    // Repeated solve.
    let x2_rep = qr.solve_vec(&b2).unwrap();
    for i in 0..3 {
        assert!(approx(x2[i], x2_rep[i], 1e-9));
    }
}

#[test]
fn sparse_invalid_inputs_and_errors() {
    let ws = ws64();
    let a = SparseMatrix::from_csc(
        2,
        2,
        vec![0, 2, 4],
        vec![0, 1, 0, 1],
        vec![4.0, 1.0, 1.0, 4.0],
    )
    .unwrap();
    assert_eq!(a.nnz(), 4);

    // Malformed CSC inputs.
    assert!(
        SparseMatrix::from_csc(2, 2, vec![0, 2], vec![0, 1, 0, 1], vec![4.0, 1.0, 1.0, 4.0])
            .is_err()
    );
    assert!(SparseMatrix::from_csc(
        2,
        2,
        vec![1, 2, 4],
        vec![0, 1, 0, 1],
        vec![4.0, 1.0, 1.0, 4.0]
    )
    .is_err());
    // Non-canonical input (unsorted or duplicate rows) is rejected with a
    // pointer to `canonicalize`, which sorts and sums duplicates on new arrays.
    for (colptr, rows) in [
        (vec![0, 2, 4], vec![1, 0, 1, 0]),
        (vec![0, 3, 4], vec![0, 0, 0, 1]),
        (vec![0, 3, 4], vec![1, 0, 1, 1]),
    ] {
        let err = SparseMatrix::from_csc(2, 2, colptr, rows, vec![4.0, 1.0, 1.0, 4.0]).unwrap_err();
        assert_eq!(err.status, jabr::Status::InvalidArgument);
        assert!(
            err.to_string().contains("SparseMatrix::canonicalize"),
            "{err}"
        );
    }
    let (ucp, urv, uvx) = (
        vec![0, 3, 5],
        vec![1, 0, 0, 1, 0],
        vec![1.0, 3.0, 1.0, 3.0, 1.0],
    );
    let uns = SparseMatrix::canonicalize(2, 2, &ucp, &urv, &uvx).unwrap();
    assert_eq!(uns.colptr(), &[0, 2, 4]);
    assert_eq!(uns.rowval(), &[0, 1, 0, 1]);
    assert_eq!(uns.values(), &[4.0, 1.0, 1.0, 3.0]);
    assert_eq!(urv, [1, 0, 0, 1, 0]);
    let x = ws.sparse_lu(&uns).unwrap().solve_vec(&[5.0, 4.0]).unwrap();
    check_sparse_residual(&uns, &x, &[5.0, 4.0]);
    // Lower-only input matches the full matrix; upper-only is rejected.
    let lower =
        SparseMatrix::from_triplets(2, 2, &[(0, 0, 4.0), (1, 0, 1.0), (1, 1, 3.0)]).unwrap();
    let full =
        SparseMatrix::from_triplets(2, 2, &[(0, 0, 4.0), (1, 0, 1.0), (0, 1, 1.0), (1, 1, 3.0)])
            .unwrap();
    let xl = ws
        .sparse_cholesky(&lower)
        .unwrap()
        .solve_vec(&[5.0, 4.0])
        .unwrap();
    check_sparse_residual(&full, &xl, &[5.0, 4.0]);
    let upper =
        SparseMatrix::from_triplets(2, 2, &[(0, 0, 4.0), (0, 1, 1.0), (1, 1, 3.0)]).unwrap();
    assert_eq!(
        ws.sparse_cholesky(&upper).unwrap_err().status,
        jabr::Status::InvalidArgument
    );
    // Row index out of range.
    assert!(SparseMatrix::from_csc(
        2,
        2,
        vec![0, 2, 4],
        vec![0, 2, 0, 1],
        vec![4.0, 1.0, 1.0, 4.0]
    )
    .is_err());
    // rowval/values length mismatch.
    assert!(
        SparseMatrix::from_csc(2, 2, vec![0, 2, 4], vec![0, 1, 0, 1], vec![4.0, 1.0, 1.0]).is_err()
    );
    // colptr[cols] does not cover nnz.
    assert!(SparseMatrix::from_csc(
        2,
        2,
        vec![0, 2, 3],
        vec![0, 1, 0, 1],
        vec![4.0, 1.0, 1.0, 4.0]
    )
    .is_err());

    // Triplet validation and duplicate summing.
    assert!(SparseMatrix::from_triplets(2, 2, &[(2, 0, 1.0)]).is_err());
    assert!(SparseMatrix::from_triplets(2, 2, &[(0, 2, 1.0)]).is_err());
    let dup = SparseMatrix::from_triplets(2, 2, &[(0, 0, 1.0), (0, 0, 1.0), (1, 1, 3.0)]).unwrap();
    assert_eq!(dup.nnz(), 2);
    assert_eq!(dup.values(), &[2.0, 3.0]);

    // Singular LDLT/LU.
    let sing =
        SparseMatrix::from_triplets(2, 2, &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.0)])
            .unwrap();
    assert!(ws.sparse_ldlt(&sing).unwrap_err().is_singular());
    assert!(ws.sparse_lu(&sing).unwrap_err().is_singular());

    // Non-square / wide inputs.
    let rect = SparseMatrix::from_triplets(3, 2, &[(0, 0, 1.0), (1, 1, 1.0)]).unwrap();
    assert_eq!(
        ws.sparse_cholesky(&rect).unwrap_err().status,
        jabr::Status::DimensionMismatch
    );
    let wide = SparseMatrix::from_triplets(2, 3, &[(0, 0, 1.0), (1, 1, 1.0)]).unwrap();
    assert_eq!(
        ws.sparse_qr(&wide).unwrap_err().status,
        jabr::Status::DimensionMismatch
    );

    // Wrong right-hand side dimensions.
    let chol = ws.sparse_cholesky(&a).unwrap();
    assert_eq!(
        chol.solve_vec(&[1.0]).unwrap_err().status,
        jabr::Status::DimensionMismatch
    );
    let bad_rhs = Matrix::from_slice(&[1.0, 2.0, 3.0], 3, 1).unwrap();
    assert_eq!(
        chol.solve(&bad_rhs).unwrap_err().status,
        jabr::Status::DimensionMismatch
    );
    // Tall QR expects a RHS of length rows (4), not cols (2).
    let tall =
        SparseMatrix::from_triplets(4, 2, &[(0, 0, 1.0), (1, 0, 1.0), (2, 0, 1.0), (3, 1, 1.0)])
            .unwrap();
    let qr = ws.sparse_qr(&tall).unwrap();
    assert_eq!(
        qr.solve_vec(&[1.0, 2.0]).unwrap_err().status,
        jabr::Status::DimensionMismatch
    );
    assert!(qr.solve_vec(&[1.0, 2.0, 3.0, 4.0]).is_ok());
}

#[test]
fn sparse_f32_if_available() {
    if !jabr::has_type("f32").unwrap() {
        return;
    }
    let ws = Workspace::<f32>::new(1).unwrap();
    let a = SparseMatrix::from_triplets(2, 2, &[(0, 0, 4.0f32), (1, 1, 4.0f32)]).unwrap();
    let f = ws.sparse_cholesky(&a).unwrap();
    let x = f.solve_vec(&[2.0f32, 8.0]).unwrap();
    assert!(approx(x[0] as f64, 0.5, 1e-5));
    assert!(approx(x[1] as f64, 2.0, 1e-5));
}
