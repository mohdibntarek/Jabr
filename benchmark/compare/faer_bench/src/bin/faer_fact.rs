//! faer dense-factorization runner for benchmark/bench_dense_factorizations.jl.
//!
//! Usage: faer_fact --threads=1,4 --types=Float64,ComplexF64 --sizes=64,128 --reps=3
//!
//! Same protocol as the Julia workers of that script: per (threads, type,
//! size, op) one warm-up call, then the fastest of `reps` timed calls. Each
//! call factorizes a fresh copy of the input through faer's high-level API
//! (which allocates its output, like LinearAlgebra's `cholesky`/`lu`/`qr`).
//! Output lines: `ROW <threads> <type> <op> <n> <ms>` (tab separated).
//!
//! ops: cholesky (llt), ldlt (lblt, Bunch–Kaufman), lu (partial pivoting),
//! qr, qr_pivot (column pivoting). faer has no LQ, so `lq` is not reported.

use faer::{c32, c64, Mat, Par, Side};
use std::time::Instant;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / 9007199254740992.0 - 0.5
    }
}

fn arg_list(name: &str, default: &str) -> Vec<String> {
    let prefix = format!("--{name}=");
    let v = std::env::args()
        .find_map(|a| a.strip_prefix(&prefix).map(str::to_owned))
        .unwrap_or_else(|| default.to_owned());
    v.split(',').map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()).collect()
}

fn best_ms<F: FnMut()>(reps: usize, mut f: F) -> f64 {
    f(); // warm-up
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    1e3 * best
}

// Scalar construction from a real and an imaginary part (imaginary ignored for
// real types), and the Hermitian conjugate of a value.
trait Scalar: faer::traits::ComplexField + Copy {
    fn mk(re: f64, im: f64) -> Self;
    fn cj(self) -> Self;
}
impl Scalar for f64 {
    fn mk(re: f64, _: f64) -> Self { re }
    fn cj(self) -> Self { self }
}
impl Scalar for f32 {
    fn mk(re: f64, _: f64) -> Self { re as f32 }
    fn cj(self) -> Self { self }
}
impl Scalar for c64 {
    fn mk(re: f64, im: f64) -> Self { c64::new(re, im) }
    fn cj(self) -> Self { c64::new(self.re, -self.im) }
}
impl Scalar for c32 {
    fn mk(re: f64, im: f64) -> Self { c32::new(re as f32, im as f32) }
    fn cj(self) -> Self { c32::new(self.re, -self.im) }
}

/// Hermitian matrix with random off-diagonal entries and real diagonal `d`.
fn hermitian<T: Scalar>(n: usize, d: f64, seed: u64) -> Mat<T> {
    let mut rng = Lcg(seed);
    let mut a = Mat::<T>::from_fn(n, n, |_, _| T::mk(0.0, 0.0));
    for j in 0..n {
        a[(j, j)] = T::mk(d, 0.0);
        for i in (j + 1)..n {
            let v = T::mk(rng.next(), rng.next());
            a[(i, j)] = v;
            a[(j, i)] = v.cj();
        }
    }
    a
}

fn general<T: Scalar>(n: usize, diag: f64, seed: u64) -> Mat<T> {
    let mut rng = Lcg(seed);
    Mat::<T>::from_fn(n, n, |i, j| {
        let s = if i == j { diag } else { 0.0 };
        T::mk(rng.next() + s, rng.next())
    })
}

fn run<T: Scalar>(tname: &str, th: usize, n: usize, reps: usize) {
    // SPD by diagonal dominance; indefinite Hermitian (forces 1x1/2x2 pivots);
    // diagonally shifted general; plain random for QR.
    let spd = hermitian::<T>(n, n as f64, 1);
    let herm = hermitian::<T>(n, 0.5, 6);
    let gen = general::<T>(n, 5.0, 2);
    let qr = general::<T>(n, 0.0, 3);
    let row = |op: &str, ms: f64| println!("ROW\t{th}\t{tname}\t{op}\t{n}\t{ms:.6}");
    row("cholesky", best_ms(reps, || {
        std::hint::black_box(spd.llt(Side::Lower).expect("SPD input"));
    }));
    row("ldlt", best_ms(reps, || {
        std::hint::black_box(herm.lblt(Side::Lower));
    }));
    row("lu", best_ms(reps, || {
        std::hint::black_box(gen.partial_piv_lu());
    }));
    row("qr", best_ms(reps, || {
        std::hint::black_box(qr.qr());
    }));
    row("qr_pivot", best_ms(reps, || {
        std::hint::black_box(qr.col_piv_qr());
    }));
}

fn main() {
    let threads: Vec<usize> = arg_list("threads", "1").iter().map(|s| s.parse().unwrap()).collect();
    let types = arg_list("types", "Float64");
    let sizes: Vec<usize> = arg_list("sizes", "64,128,256").iter().map(|s| s.parse().unwrap()).collect();
    let reps: usize = arg_list("reps", "3")[0].parse().unwrap();
    for &th in &threads {
        faer::set_global_parallelism(if th == 1 { Par::Seq } else { Par::rayon(th) });
        for t in &types {
            for &n in &sizes {
                match t.as_str() {
                    "Float64" => run::<f64>(t, th, n, reps),
                    "Float32" => run::<f32>(t, th, n, reps),
                    "ComplexF64" => run::<c64>(t, th, n, reps),
                    "ComplexF32" => run::<c32>(t, th, n, reps),
                    other => panic!("unknown type {other}"),
                }
            }
        }
    }
}
