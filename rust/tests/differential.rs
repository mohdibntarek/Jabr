//! Differential tests against naive reference loops: every op combination of
//! GEMM/TRMM/TRSM/SYRK/HERK on padded row- and column-major views, and the
//! complex factorizations' solves and determinants (reflector sign
//! conventions, Hermitian 2x2 LDLT blocks, pivoted QR, LQ).

use jabr::*;

type C = Complex64;

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
    fn c(&mut self) -> C {
        C::new(self.f(), self.f())
    }
}

fn cm(r: &mut Rng, m: usize, n: usize) -> Vec<Vec<C>> {
    (0..m).map(|_| (0..n).map(|_| r.c()).collect()).collect()
}
fn to_mat(a: &Vec<Vec<C>>, n: usize) -> Matrix<C> {
    let m = a.len();
    let mut out = Matrix::zeros(m, n);
    for i in 0..m {
        for j in 0..n {
            out.set(i, j, a[i][j]);
        }
    }
    out
}
fn opx(a: &Vec<Vec<C>>, rows: usize, cols: usize, op: Op) -> Vec<Vec<C>> {
    // returns op(A) as dense
    match op {
        Op::N => a.clone(),
        Op::J => a
            .iter()
            .map(|r| r.iter().map(|x| x.conj()).collect())
            .collect(),
        Op::T => (0..cols)
            .map(|j| (0..rows).map(|i| a[i][j]).collect())
            .collect(),
        Op::C => (0..cols)
            .map(|j| (0..rows).map(|i| a[i][j].conj()).collect())
            .collect(),
    }
}
fn mm(a: &Vec<Vec<C>>, b: &Vec<Vec<C>>, m: usize, k: usize, n: usize) -> Vec<Vec<C>> {
    let mut c = vec![vec![C::new(0.0, 0.0); n]; m];
    for i in 0..m {
        for j in 0..n {
            let mut s = C::new(0.0, 0.0);
            for p in 0..k {
                s = s + a[i][p] * b[p][j];
            }
            c[i][j] = s;
        }
    }
    c
}
fn close(m: &Matrix<C>, r: &Vec<Vec<C>>, tol: f64, what: &str) {
    for i in 0..m.rows() {
        for j in 0..m.cols() {
            let d = m.at(i, j) - r[i][j];
            assert!(
                d.norm() <= tol,
                "{what}: ({i},{j}) got {:?} want {:?}",
                m.at(i, j),
                r[i][j]
            );
        }
    }
}
const OPS: [Op; 4] = [Op::N, Op::T, Op::J, Op::C];

#[test]
fn gemm_all_ops_views() {
    let ws = Workspace::<C>::new(2).unwrap();
    let mut r = Rng(1);
    let (m, k, n) = (5, 3, 4);
    for &oa in &OPS {
        for &ob in &OPS {
            let (ar, ac) = if matches!(oa, Op::N | Op::J) {
                (m, k)
            } else {
                (k, m)
            };
            let (br, bc) = if matches!(ob, Op::N | Op::J) {
                (k, n)
            } else {
                (n, k)
            };
            let a = cm(&mut r, ar, ac);
            let b = cm(&mut r, br, bc);
            let c0 = cm(&mut r, m, n);
            let alpha = C::new(0.5, -1.25);
            let beta = C::new(-0.75, 0.3);
            let want = {
                let p = mm(&opx(&a, ar, ac, oa), &opx(&b, br, bc, ob), m, k, n);
                (0..m)
                    .map(|i| (0..n).map(|j| alpha * p[i][j] + beta * c0[i][j]).collect())
                    .collect::<Vec<Vec<C>>>()
            };
            // A as col-major view with ld padding, B row-major with ld padding, C col-major padded.
            let lda = ar + 2;
            let mut abuf = vec![C::new(9.0, 9.0); lda * ac];
            for i in 0..ar {
                for j in 0..ac {
                    abuf[j * lda + i] = a[i][j];
                }
            }
            let ldb = bc + 3;
            let mut bbuf = vec![C::new(9.0, 9.0); ldb * br];
            for i in 0..br {
                for j in 0..bc {
                    bbuf[i * ldb + j] = b[i][j];
                }
            }
            let ldc = m + 1;
            let mut cbuf = vec![C::new(7.0, 7.0); ldc * n];
            for i in 0..m {
                for j in 0..n {
                    cbuf[j * ldc + i] = c0[i][j];
                }
            }
            {
                let av = MatrixView::new(&abuf, ar, ac, lda, Layout::ColMajor).unwrap();
                let bv = MatrixView::new(&bbuf, br, bc, ldb, Layout::RowMajor).unwrap();
                let cv = MatrixViewMut::new(&mut cbuf, m, n, ldc, Layout::ColMajor).unwrap();
                ws.gemm(
                    cv,
                    av,
                    bv,
                    alpha,
                    beta,
                    GemmOptions {
                        op_a: oa,
                        op_b: ob,
                        threads: 1,
                    },
                )
                .unwrap();
            }
            let mut got = Matrix::zeros(m, n);
            for i in 0..m {
                for j in 0..n {
                    got.set(i, j, cbuf[j * ldc + i]);
                }
            }
            close(&got, &want, 1e-12, &format!("gemm {:?} {:?}", oa, ob));
            assert_eq!(cbuf[m], C::new(7.0, 7.0), "padding overwritten");
        }
    }
}

fn tri(a: &Vec<Vec<C>>, n: usize, upper: bool, unit: bool) -> Vec<Vec<C>> {
    let mut t = vec![vec![C::new(0.0, 0.0); n]; n];
    for i in 0..n {
        for j in 0..n {
            if (upper && j > i) || (!upper && i > j) {
                t[i][j] = a[i][j];
            }
            if i == j {
                t[i][j] = if unit {
                    C::new(1.0, 0.0)
                } else {
                    a[i][j] + C::new(4.0, 0.0)
                };
            }
        }
    }
    t
}

#[test]
fn trmm_trsm_all() {
    let ws = Workspace::<C>::new(2).unwrap();
    let mut r = Rng(2);
    let (m, n) = (4, 3);
    for side_right in [false, true] {
        for lower in [false, true] {
            for &op in &OPS {
                for unit in [false, true] {
                    let na = if side_right { n } else { m };
                    let mut a = cm(&mut r, na, na);
                    for i in 0..na {
                        a[i][i] = a[i][i] + C::new(4.0, 0.0);
                    }
                    let t = tri(&a, na, !lower, unit);
                    let x = cm(&mut r, m, n);
                    let alpha = C::new(1.5, 0.5);
                    let opt = opx(&t, na, na, op);
                    let prod = if side_right {
                        mm(&x, &opt, m, n, n)
                    } else {
                        mm(&opt, &x, m, m, n)
                    };
                    let want: Vec<Vec<C>> = prod
                        .iter()
                        .map(|r| r.iter().map(|v| alpha * *v).collect())
                        .collect();
                    let am = to_mat(&a, na);
                    let opts = TriMatrixOptions {
                        lower,
                        op,
                        unit,
                        side_right,
                        threads: 1,
                    };
                    // a's diagonal is raw a (unshifted) where unit: tri uses a+4 diag for non-unit
                    let mut am2 = am.clone();
                    if !unit {
                        for i in 0..na {
                            am2.set(i, i, t[i][i]);
                        }
                    }
                    let mut xm = to_mat(&x, n);
                    ws.trmm(&am2, &mut xm, alpha, opts).unwrap();
                    close(
                        &xm,
                        &want,
                        1e-11,
                        &format!("trmm r{side_right} l{lower} {op:?} u{unit}"),
                    );
                    // trsm back
                    let mut ym = to_mat(&want, n);
                    ws.trsm(&am2, &mut ym, C::new(1.0, 0.0) / alpha, opts)
                        .unwrap();
                    close(
                        &ym,
                        &x,
                        1e-10,
                        &format!("trsm r{side_right} l{lower} {op:?} u{unit}"),
                    );
                }
            }
        }
    }
}

#[test]
fn herk_syrk() {
    let ws = Workspace::<C>::new(2).unwrap();
    let mut r = Rng(3);
    let (n, k) = (4, 3);
    for herm in [false, true] {
        for lower in [false, true] {
            for &op in &[Op::N, Op::T, Op::C, Op::J] {
                let (ar, ac) = if matches!(op, Op::N | Op::J) {
                    (n, k)
                } else {
                    (k, n)
                };
                let a = cm(&mut r, ar, ac);
                let l = opx(&a, ar, ac, op);
                let lt: Vec<Vec<C>> = (0..k)
                    .map(|j| {
                        (0..n)
                            .map(|i| if herm { l[i][j].conj() } else { l[i][j] })
                            .collect()
                    })
                    .collect();
                let p = mm(&l, &lt, n, k, n);
                let alpha = if herm {
                    C::new(0.7, 0.0)
                } else {
                    C::new(0.7, 0.2)
                };
                let beta = C::new(0.5, 0.0);
                let mut c0 = cm(&mut r, n, n);
                if herm {
                    for i in 0..n {
                        c0[i][i].im = 0.0;
                    }
                }
                let mut cm_ = to_mat(&c0, n);
                ws.rankk(
                    &mut cm_,
                    to_mat(&a, ac),
                    alpha,
                    beta,
                    RankKOptions {
                        lower,
                        hermitian: herm,
                        op_a: op,
                        op_b: Op::N,
                        threads: 1,
                    },
                )
                .unwrap();
                for i in 0..n {
                    for j in 0..n {
                        if (lower && i >= j) || (!lower && i <= j) {
                            let w = alpha * p[i][j] + beta * c0[i][j];
                            assert!(
                                (cm_.at(i, j) - w).norm() < 1e-12,
                                "rankk herm{herm} l{lower} {op:?} ({i},{j})"
                            );
                        } else {
                            assert_eq!(cm_.at(i, j), c0[i][j]);
                        }
                    }
                }
            }
        }
    }
}

fn cdet(a: &Vec<Vec<C>>) -> C {
    let n = a.len();
    let mut m = a.clone();
    let mut d = C::new(1.0, 0.0);
    for k in 0..n {
        let mut p = k;
        for i in k..n {
            if m[i][k].norm() > m[p][k].norm() {
                p = i;
            }
        }
        if m[p][k].norm() == 0.0 {
            return C::new(0.0, 0.0);
        }
        if p != k {
            m.swap(p, k);
            d = -d;
        }
        d = d * m[k][k];
        for i in k + 1..n {
            let f = m[i][k] / m[k][k];
            for j in k..n {
                let t = m[k][j];
                m[i][j] = m[i][j] - f * t;
            }
        }
    }
    d
}

#[test]
fn factorizations_complex() {
    let ws = Workspace::<C>::new(2).unwrap();
    let mut r = Rng(4);
    let n = 5;
    let a = cm(&mut r, n, n);
    let am = to_mat(&a, n);
    let b = cm(&mut r, n, 2);
    let bm = to_mat(&b, 2);
    let dref = cdet(&a);
    // LU
    let lu = ws.lu(&am).unwrap();
    let x = lu.solve(&bm).unwrap();
    close(&ws.mul(&am, &x).unwrap(), &b, 1e-10, "lu solve");
    assert!((lu.det().unwrap() - dref).norm() < 1e-10, "lu det");
    assert!((ws.det(&am).unwrap() - dref).norm() < 1e-10);
    let (s, la) = slogdet(&am).unwrap();
    let rec = s * C::new(la.exp(), 0.0);
    assert!(
        (rec - dref).norm() < 1e-10,
        "slogdet {s:?} {la} vs {dref:?}"
    );
    // QR
    let qr = ws.qr(&am).unwrap();
    close(&qr.reconstruct().unwrap(), &a, 1e-10, "qr recon");
    let x = qr.solve(&bm).unwrap();
    close(&ws.mul(&am, &x).unwrap(), &b, 1e-10, "qr solve");
    assert!((qr.det().unwrap() - dref).norm() < 1e-10, "qr det");
    let qrp = ws
        .qr_with(
            &am,
            QROptions {
                pivot: true,
                threads: 0,
            },
        )
        .unwrap();
    close(&qrp.reconstruct().unwrap(), &a, 1e-10, "qrp recon");
    let x = qrp.solve(&bm).unwrap();
    close(&ws.mul(&am, &x).unwrap(), &b, 1e-10, "qrp solve");
    assert!((qrp.det().unwrap() - dref).norm() < 1e-10, "qrp det");
    // LQ
    let lq = ws.lq(&am).unwrap();
    close(&lq.reconstruct().unwrap(), &a, 1e-10, "lq recon");
    let x = lq.solve(&bm).unwrap();
    close(&ws.mul(&am, &x).unwrap(), &b, 1e-10, "lq solve");
    assert!((lq.det().unwrap() - dref).norm() < 1e-10, "lq det");
    // tall QR least squares / wide LQ min norm
    let at = cm(&mut r, 6, 3);
    let atm = to_mat(&at, 3);
    let bt = cm(&mut r, 6, 1);
    let qr = ws.qr(&atm).unwrap();
    let x = qr.solve(&to_mat(&bt, 1)).unwrap();
    // normal equations residual A^H (A x - b) = 0
    let ax = ws.mul(&atm, &x).unwrap();
    for j in 0..3 {
        let mut s = C::new(0.0, 0.0);
        for i in 0..6 {
            s = s + at[i][j].conj() * (ax.at(i, 0) - bt[i][0]);
        }
        assert!(s.norm() < 1e-10, "ls normal eq {s:?}");
    }
    let aw = cm(&mut r, 3, 6);
    let awm = to_mat(&aw, 6);
    let bw = cm(&mut r, 3, 1);
    let lq = ws.lq(&awm).unwrap();
    let x = lq.solve(&to_mat(&bw, 1)).unwrap();
    close(&ws.mul(&awm, &x).unwrap(), &bw, 1e-10, "lq minnorm");
    // HPD
    let mut h = mm(&a, &opx(&a, n, n, Op::C), n, n, n);
    for i in 0..n {
        h[i][i] = h[i][i] + C::new(1.0, 0.0);
    }
    let hm = to_mat(&h, n);
    let hd = cdet(&h);
    for lower in [false, true] {
        let ch = ws
            .cholesky_with(
                &hm,
                CholeskyOptions {
                    lower,
                    ..Default::default()
                },
            )
            .unwrap();
        close(&ch.reconstruct().unwrap(), &h, 1e-10, "chol recon");
        let x = ch.solve(&bm).unwrap();
        close(&ws.mul(&hm, &x).unwrap(), &b, 1e-10, "chol solve");
        assert!(
            (ch.det().unwrap() - hd).norm() < 1e-8 * hd.norm(),
            "chol det"
        );
    }
    // Hermitian indefinite LDLT
    let mut hi = h.clone();
    for i in 0..n {
        hi[i][i] = hi[i][i] - C::new(6.0, 0.0);
    }
    let him = to_mat(&hi, n);
    let hid = cdet(&hi);
    for lower in [false, true] {
        let f = ws
            .ldlt_with(
                &him,
                LDLTOptions {
                    lower,
                    ..Default::default()
                },
            )
            .unwrap();
        close(&f.reconstruct().unwrap(), &hi, 1e-10, "ldlt recon");
        let x = f.solve(&bm).unwrap();
        close(&ws.mul(&him, &x).unwrap(), &b, 1e-9, "ldlt solve");
        assert!(
            (f.det().unwrap() - hid).norm() < 1e-8 * hid.norm().max(1.0),
            "ldlt det"
        );
    }
    // Errors
    let sing = to_mat(
        &vec![
            vec![C::new(1.0, 0.0), C::new(2.0, 0.0)],
            vec![C::new(2.0, 0.0), C::new(4.0, 0.0)],
        ],
        2,
    );
    let e = ws.lu(&sing).err().expect("singular lu");
    assert_eq!(e.status, Status::Singular);
    assert_eq!(ws.det(&sing).unwrap().norm(), 0.0);
    let (s, l) = slogdet(&sing).unwrap();
    assert_eq!(s.norm(), 0.0);
    assert!(l == f64::NEG_INFINITY);
    let np = to_mat(
        &vec![
            vec![C::new(1.0, 0.0), C::new(2.0, 0.0)],
            vec![C::new(2.0, 0.0), C::new(1.0, 0.0)],
        ],
        2,
    );
    let e = ws.cholesky(&np).err().expect("npd");
    assert_eq!(e.status, Status::NotPositiveDefinite);
    // zero-size
    let z = Matrix::<C>::zeros(0, 0);
    assert_eq!(ws.det(&z).unwrap(), C::new(1.0, 0.0));
    let zl = ws.lu(&z).unwrap();
    assert_eq!(zl.solve(&Matrix::zeros(0, 3)).unwrap().shape(), (0, 3));
    let zc = ws.cholesky(&z).unwrap();
    assert_eq!(zc.solve(&Matrix::zeros(0, 2)).unwrap().shape(), (0, 2));
    let zq = ws.qr(&Matrix::<C>::zeros(3, 0)).unwrap();
    assert_eq!(zq.solve(&Matrix::zeros(3, 2)).unwrap().shape(), (0, 2));
    let e = ws
        .mul(&Matrix::<C>::zeros(2, 0), &Matrix::<C>::zeros(0, 3))
        .unwrap();
    assert_eq!(e.shape(), (2, 3));
}

#[test]
fn real_factorizations() {
    let ws = Workspace::<f64>::new(2).unwrap();
    let n = 6;
    let mut r = Rng(9);
    let a: Vec<f64> = (0..n * n).map(|_| r.f()).collect();
    let am = Matrix::from_vec(a.clone(), n, n).unwrap();
    let ac: Vec<Vec<C>> = (0..n)
        .map(|i| (0..n).map(|j| C::new(a[i * n + j], 0.0)).collect())
        .collect();
    let d = cdet(&ac).re;
    assert!((ws.det(&am).unwrap() - d).abs() < 1e-12);
    assert!((ws.qr(&am).unwrap().det().unwrap() - d).abs() < 1e-12);
    assert!(
        (ws.qr_with(
            &am,
            QROptions {
                pivot: true,
                threads: 0
            }
        )
        .unwrap()
        .det()
        .unwrap()
            - d)
            .abs()
            < 1e-12
    );
    assert!((ws.lq(&am).unwrap().det().unwrap() - d).abs() < 1e-12);
    let (s, l) = slogdet(&am).unwrap();
    assert!((s * l.exp() - d).abs() < 1e-12);
    // symmetric indefinite with forced 2x2 pivots
    let s = Matrix::from_vec(vec![0.0, 1.0, 2.0, 1.0, 0.0, 3.0, 2.0, 3.0, 0.0], 3, 3).unwrap();
    let sc: Vec<Vec<C>> = (0..3)
        .map(|i| (0..3).map(|j| C::new(s.at(i, j), 0.0)).collect())
        .collect();
    for lower in [false, true] {
        let f = ws
            .ldlt_with(
                &s,
                LDLTOptions {
                    lower,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!((f.det().unwrap() - cdet(&sc).re).abs() < 1e-12);
        let b = Matrix::from_vec(vec![1.0, 2.0, 3.0], 3, 1).unwrap();
        let x = f.solve(&b).unwrap();
        let ax = ws.mul(&s, &x).unwrap();
        for i in 0..3 {
            assert!((ax.at(i, 0) - b.at(i, 0)).abs() < 1e-12);
        }
    }
    // a strided sub-view factorization
    let big: Vec<f64> = (0..8 * 8).map(|_| r.f()).collect();
    let v = MatrixView::new(&big[9..], 5, 5, 8, Layout::RowMajor).unwrap();
    let f = ws.lu(v).unwrap();
    let sub: Vec<f64> = (0..5)
        .flat_map(|i| (0..5).map(move |j| (i, j)))
        .map(|(i, j)| big[9 + i * 8 + j])
        .collect();
    let subm = Matrix::from_vec(sub, 5, 5).unwrap();
    let rec = f.reconstruct().unwrap();
    for i in 0..5 {
        for j in 0..5 {
            assert!((rec.at(i, j) - subm.at(i, j)).abs() < 1e-12);
        }
    }
    let vc = MatrixView::new(&big[9..], 5, 5, 8, Layout::ColMajor).unwrap();
    let f = ws.lq(vc).unwrap();
    let rec = f.reconstruct().unwrap();
    for i in 0..5 {
        for j in 0..5 {
            assert!((rec.at(i, j) - big[9 + j * 8 + i]).abs() < 1e-12);
        }
    }
}

#[test]
fn sparse_complex() {
    let ws = Workspace::<C>::new(1).unwrap();
    // Hermitian PD tridiagonal, lower triangle stored
    let n = 5;
    let mut trip = Vec::new();
    let mut dense = vec![vec![C::new(0.0, 0.0); n]; n];
    for i in 0..n {
        trip.push((i, i, C::new(4.0, 0.0)));
        dense[i][i] = C::new(4.0, 0.0);
        if i + 1 < n {
            let v = C::new(1.0, 0.5 * i as f64);
            trip.push((i + 1, i, v));
            dense[i + 1][i] = v;
            dense[i][i + 1] = v.conj();
        }
    }
    let s = SparseMatrix::from_triplets(n, n, &trip).unwrap();
    let mut r = Rng(5);
    let b: Vec<C> = (0..n).map(|_| r.c()).collect();
    let check = |x: &[C], name: &str| {
        for i in 0..n {
            let mut s = C::new(0.0, 0.0);
            for j in 0..n {
                s = s + dense[i][j] * x[j];
            }
            assert!((s - b[i]).norm() < 1e-10, "{name} row {i}");
        }
    };
    check(
        &ws.sparse_cholesky(&s).unwrap().solve_vec(&b).unwrap(),
        "chol",
    );
    check(&ws.sparse_ldlt(&s).unwrap().solve_vec(&b).unwrap(), "ldlt");
    // full storage for LU/QR
    let mut full = Vec::new();
    for i in 0..n {
        for j in 0..n {
            if dense[i][j].norm() > 0.0 {
                full.push((i, j, dense[i][j]));
            }
        }
    }
    let sf = SparseMatrix::from_triplets(n, n, &full).unwrap();
    check(&ws.sparse_lu(&sf).unwrap().solve_vec(&b).unwrap(), "lu");
    check(&ws.sparse_qr(&sf).unwrap().solve_vec(&b).unwrap(), "qr");
    let bm = Matrix::from_vec(b.iter().flat_map(|&v| [v, v]).collect(), n, 2).unwrap();
    let xm = ws.sparse_lu(&sf).unwrap().solve(&bm).unwrap();
    check(&(0..n).map(|i| xm.at(i, 1)).collect::<Vec<_>>(), "lu mat");
    // non-PD
    let np = SparseMatrix::from_triplets(
        2,
        2,
        &[
            (0, 0, C::new(1.0, 0.0)),
            (1, 0, C::new(2.0, 0.0)),
            (1, 1, C::new(1.0, 0.0)),
        ],
    )
    .unwrap();
    assert_eq!(
        ws.sparse_cholesky(&np).err().unwrap().status,
        Status::NotPositiveDefinite
    );
    let sg = SparseMatrix::from_triplets(
        2,
        2,
        &[
            (0, 0, C::new(1.0, 0.0)),
            (0, 1, C::new(1.0, 0.0)),
            (1, 0, C::new(1.0, 0.0)),
            (1, 1, C::new(1.0, 0.0)),
        ],
    )
    .unwrap();
    assert_eq!(ws.sparse_lu(&sg).err().unwrap().status, Status::Singular);
    let z = SparseMatrix::<C>::from_csc(0, 0, vec![0], vec![], vec![]).unwrap();
    assert_eq!(ws.sparse_lu(&z).unwrap().solve_vec(&[]).unwrap().len(), 0);
}
