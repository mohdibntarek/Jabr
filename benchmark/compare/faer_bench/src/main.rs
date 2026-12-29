//! faer benchmark runner for benchmark/compare/compare.jl.
//!
//! Usage: faer_bench [--min-ms=N] [--rounds=N] op:type:threads:m:n:k ...
//!
//! Same cases, protocol (doubling calibration) and TSV output as native/bench/bench_cases.zig
//! (`op type threads m n k reps min_ms median_ms max_rel_err`), but faer
//! matrices are column-major, its native layout. alpha = 1, beta = 0.
//!   gemm_nn:T:t:m:n:k     C = A·B
//!   gemm_nt:T:t:m:n:k     C = A·Bᵀ (B stored n×k)
//!   syrk_lower:T:t:n:n:k  lower(C) = A·Aᵀ (faer triangular matmul)
//!   trsm_lower:T:t:n:r:0  X = L⁻¹·B in place
//!   trsm_upper:T:t:n:r:0  X = U⁻¹·B in place

use faer::linalg::matmul::triangular::BlockStructure;
use faer::linalg::{matmul, triangular_solve};
use faer::{Accum, Mat, Par};
use std::time::Instant;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / 9007199254740992.0
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.next() * n as f64) as usize).min(n - 1)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Op {
    GemmNn,
    GemmNt,
    SyrkLower,
    TrsmLower,
    TrsmUpper,
}

impl Op {
    fn parse(s: &str) -> Option<Op> {
        Some(match s {
            "gemm_nn" => Op::GemmNn,
            "gemm_nt" => Op::GemmNt,
            "syrk_lower" => Op::SyrkLower,
            "trsm_lower" => Op::TrsmLower,
            "trsm_upper" => Op::TrsmUpper,
            _ => return None,
        })
    }
    fn name(self) -> &'static str {
        match self {
            Op::GemmNn => "gemm_nn",
            Op::GemmNt => "gemm_nt",
            Op::SyrkLower => "syrk_lower",
            Op::TrsmLower => "trsm_lower",
            Op::TrsmUpper => "trsm_upper",
        }
    }
}

macro_rules! run_case {
    ($T:ty, $tag:expr, $op:expr, $t:expr, $m:expr, $n:expr, $k:expr, $min_ms:expr, $rounds:expr) => {{
        let (op, t, m, n, k): (Op, usize, usize, usize, usize) = ($op, $t, $m, $n, $k);
        let par = if t == 1 { Par::Seq } else { Par::rayon(t) };
        let mut rng = Lcg(1);
        let mut rnd = |rows: usize, cols: usize| -> Mat<$T> {
            Mat::from_fn(rows, cols, |_, _| (rng.next() - 0.5) as $T)
        };
        // Operands (unused ones stay empty).
        let (a, b, x0): (Mat<$T>, Mat<$T>, Mat<$T>) = match op {
            Op::GemmNn => (rnd(m, k), rnd(k, n), Mat::new()),
            Op::GemmNt => (rnd(m, k), rnd(n, k), Mat::new()),
            Op::SyrkLower => (rnd(n, k), Mat::new(), Mat::new()),
            Op::TrsmLower | Op::TrsmUpper => {
                let lower = op == Op::TrsmLower;
                let mut r = Lcg(4);
                let mf = m as f64;
                let tri = Mat::from_fn(m, m, |i, j| {
                    let keep = if lower { j <= i } else { j >= i };
                    if i == j {
                        (1.0 + r.next()) as $T
                    } else if keep {
                        ((r.next() - 0.5) / mf) as $T
                    } else {
                        0.0
                    }
                });
                (tri, Mat::new(), rnd(m, n))
            }
        };
        let (crows, ccols) = match op {
            Op::SyrkLower => (n, n),
            Op::TrsmLower | Op::TrsmUpper => (m, n),
            _ => (m, n),
        };
        let mut c: Mat<$T> = if x0.nrows() > 0 { x0.clone() } else { Mat::zeros(crows, ccols) };

        let call = |c: &mut Mat<$T>| match op {
            Op::GemmNn => matmul::matmul(c.as_mut(), Accum::Replace, a.as_ref(), b.as_ref(), 1.0 as $T, par),
            Op::GemmNt => matmul::matmul(c.as_mut(), Accum::Replace, a.as_ref(), b.transpose(), 1.0 as $T, par),
            Op::SyrkLower => matmul::triangular::matmul(
                c.as_mut(),
                BlockStructure::TriangularLower,
                Accum::Replace,
                a.as_ref(),
                BlockStructure::Rectangular,
                a.transpose(),
                BlockStructure::Rectangular,
                1.0 as $T,
                par,
            ),
            Op::TrsmLower => triangular_solve::solve_lower_triangular_in_place(a.as_ref(), c.as_mut(), par),
            Op::TrsmUpper => triangular_solve::solve_upper_triangular_in_place(a.as_ref(), c.as_mut(), par),
        };
        let restore = |c: &mut Mat<$T>| {
            if x0.nrows() > 0 {
                c.copy_from(&x0);
            }
        };

        // Warm-up on fresh inputs, then a sampled accuracy check (in f64).
        call(&mut c);
        let mut r = Lcg(99);
        let mut worst = 0.0f64;
        for _ in 0..64 {
            let (mut got, mut refv, mut scale) = (0.0f64, 0.0f64, 0.0f64);
            match op {
                Op::GemmNn | Op::GemmNt => {
                    let (i, j) = (r.below(m), r.below(n));
                    for p in 0..k {
                        let bv = if op == Op::GemmNn { b[(p, j)] } else { b[(j, p)] } as f64;
                        let prod = a[(i, p)] as f64 * bv;
                        refv += prod;
                        scale += prod.abs();
                    }
                    got = c[(i, j)] as f64;
                }
                Op::SyrkLower => {
                    let i = r.below(n);
                    let j = r.below(i + 1);
                    for p in 0..k {
                        let prod = a[(i, p)] as f64 * a[(j, p)] as f64;
                        refv += prod;
                        scale += prod.abs();
                    }
                    got = c[(i, j)] as f64;
                }
                Op::TrsmLower | Op::TrsmUpper => {
                    let (i, col) = (r.below(m), r.below(n));
                    let (lo, hi) = if op == Op::TrsmLower { (0, i + 1) } else { (i, m) };
                    for j in lo..hi {
                        let prod = a[(i, j)] as f64 * c[(j, col)] as f64;
                        got += prod;
                        scale += prod.abs();
                    }
                    refv = x0[(i, col)] as f64;
                    scale += refv.abs();
                }
            }
            let err = (got - refv).abs() / scale.max(f64::MIN_POSITIVE);
            worst = worst.max(if err.is_nan() { f64::INFINITY } else { err });
        }

        // Mean ms per call over `reps` calls, restoring in-place inputs first.
        let sample = |c: &mut Mat<$T>, reps: usize| -> f64 {
            restore(c);
            let s0 = Instant::now();
            for _ in 0..reps {
                call(c);
            }
            s0.elapsed().as_secs_f64() * 1e3 / reps as f64
        };
        // Calibration: double reps until a sample takes at least min_ms/2.
        let cap: usize = if matches!(op, Op::TrsmLower | Op::TrsmUpper) { 64 } else { 1_000_000 };
        let mut reps = 1usize;
        let mut one = sample(&mut c, reps);
        while one * (reps as f64) < $min_ms / 2.0 && reps < cap {
            reps = (2 * reps).min(cap);
            one = sample(&mut c, reps);
        }
        reps = (($min_ms / one.max(1e-9)).ceil().max(1.0) as usize).min(cap);
        let samples_v: Vec<f64> = (0..$rounds).map(|_| sample(&mut c, reps)).collect();
        let mut samples = samples_v;
        samples.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let rr = samples.len();
        let median = if rr % 2 == 1 { samples[rr / 2] } else { 0.5 * (samples[rr / 2 - 1] + samples[rr / 2]) };
        println!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{:.3e}",
            op.name(), $tag, t, m, n, k, reps, samples[0], median, worst
        );
    }};
}

fn die(msg: String) -> ! {
    eprintln!("faer_bench: {msg}");
    std::process::exit(2);
}

fn main() {
    let mut min_ms = 50.0f64;
    let mut rounds = 5usize;
    let mut header = false;
    for arg in std::env::args().skip(1) {
        if let Some(v) = arg.strip_prefix("--min-ms=") {
            min_ms = v.parse().ok().filter(|x: &f64| *x > 0.0).unwrap_or_else(|| die(format!("invalid --min-ms '{v}'")));
            continue;
        }
        if let Some(v) = arg.strip_prefix("--rounds=") {
            rounds = v.parse().ok().filter(|x| (1..=64).contains(x)).unwrap_or_else(|| die(format!("--rounds must be in 1..64, got '{v}'")));
            continue;
        }
        let f: Vec<&str> = arg.split(':').collect();
        if f.len() != 6 {
            die(format!("expected op:type:threads:m:n:k, got '{arg}'"));
        }
        let op = Op::parse(f[0]).unwrap_or_else(|| die(format!("unknown op '{}'", f[0])));
        let num = |s: &str| s.parse::<usize>().unwrap_or_else(|_| die(format!("invalid number '{s}' in '{arg}'")));
        let (t, m, n, k) = (num(f[2]), num(f[3]), num(f[4]), num(f[5]));
        let is_trsm = matches!(op, Op::TrsmLower | Op::TrsmUpper);
        if t == 0 || m == 0 || n == 0 || (k == 0 && !is_trsm) {
            die(format!("threads and dimensions must be positive in '{arg}'"));
        }
        if !header {
            println!("op\ttype\tthreads\tm\tn\tk\treps\tmin_ms\tmedian_ms\tmax_rel_err");
            header = true;
        }
        match f[1] {
            "f64" => run_case!(f64, "f64", op, t, m, n, k, min_ms, rounds),
            "f32" => run_case!(f32, "f32", op, t, m, n, k, min_ms, rounds),
            other => die(format!("unknown type '{other}' (expected f64 or f32)")),
        }
    }
}
