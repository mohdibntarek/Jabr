# Sparse direct factorization benchmarks

Reproducible single- and multi-thread comparison of Jabr's Julia and native Zig
sparse factorizations (`Float64` CSC inputs) with SuiteSparse (CHOLMOD/UMFPACK/SPQR),
MUMPS, Eigen, faer and SMF.

## Protocol

- Matrices are deterministic; `matrices.jl` builds the exact same
  `SparseArrays.SparseMatrixCSC` for every engine.
- `cases.tsv` has 41 case/factor rows spanning Cholesky, LDLT, LU and QR on
  elliptic grids, 3-D Laplacians, coupled elastic blocks, random matrices,
  KKT systems, dense SPD matrices and tall/wide least-squares problems.
- `cases_symmetric.tsv` has 25 symmetric Cholesky/LDLT rows (including a dense
  indefinite matrix) for the SMF comparison.
- Every engine runs at each requested thread count in its own worker process
  with `JULIA_NUM_THREADS=OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=RAYON_NUM_THREADS=<threads>`.
  Pin single-thread runs to one CPU (`taskset -c 0`) and multi-thread runs to
  distinct physical cores (for example `taskset -c 0,2,4,6` for 4 threads).
  Engines with only a single-threaded path are recorded at 1 thread.
- One factorization is verified by solving a right-hand side and checking
  `||A x - b|| / ||b||` (least-squares residual for tall QR). Then 2 untimed
  warmups and 5 timed fresh factorizations are run; the median and minimum are
  reported. Timed factorizations exclude factor release/destruction and GC.
- `conv2d` is a non-symmetric convection-diffusion matrix; symmetric-only
  factorizations use one triangle and therefore have a residual near 0.92.
  Those rows are excluded from the head-to-head ratio statistics.

## Running

All commands are from the repository root; build `libjabr` first with
`zig build lib -Dtypes=all` in `native/`.

```sh
# Jabr pure-Julia sparse factorizations at 1 and 4 threads
taskset -c 0,2,4,6 julia +1.12.6 --startup-file=no --project=. \
  benchmark/sparse_factorizations/bench.jl --engine=jabr --threads=1,4 \
  --cases=benchmark/sparse_factorizations/cases.tsv \
  --out=benchmark/sparse_factorizations/results/<machine>/julia_auto.tsv

# Native libjabr C ABI sparse factorizations (single-threaded)
taskset -c 0 env JABR_LIB=$PWD/native/zig-out/lib/libjabr.so \
  julia +1.12.6 --startup-file=no --project=. \
  benchmark/sparse_factorizations/bench.jl --engine=zig --threads=1 \
  --cases=benchmark/sparse_factorizations/cases.tsv \
  --out=benchmark/sparse_factorizations/results/<machine>/zig_auto.tsv

# SuiteSparse via Julia SparseArrays (CHOLMOD/UMFPACK/SPQR) at 1 and 4 threads
taskset -c 0,2,4,6 julia +1.12.6 --startup-file=no --project=. \
  benchmark/sparse_factorizations/bench.jl --engine=suitesparse --threads=1,4 \
  --cases=benchmark/sparse_factorizations/cases.tsv \
  --out=benchmark/sparse_factorizations/results/<machine>/suitesparse.tsv
```

On Windows use `native/zig-out/bin/jabr.dll` for `JABR_LIB` (the Julia loader
also knows the platform library name).

### SMF

`smf_wrap.c` is a small shim over the SMF C API
(`smf/smf_c.h`). Compile it against the SMF headers and library, then run:

```sh
SMF_WRAP=/path/to/libsmf_wrap.so taskset -c 0,2,4,6 \
  julia +1.12.6 --startup-file=no --project=. \
  benchmark/sparse_factorizations/bench_smf.jl --threads=1,4 \
  --cases=benchmark/sparse_factorizations/cases_symmetric.tsv \
  --out=benchmark/sparse_factorizations/results/<machine>/smf_symmetric.tsv
```

For example on Linux:

```sh
cc -O2 -fPIC -shared -I"$SMF_INCLUDE" \
  benchmark/sparse_factorizations/smf_wrap.c \
  -L"$SMF_LIB" -lsmf_c -Wl,-rpath,"$SMF_LIB" -o /tmp/libsmf_wrap.so
```

### faer and Eigen

```sh
FAER_BENCH=/path/to/faer-bench python3 benchmark/sparse_factorizations/external_bench.py \
  --engine=faer --threads=1,4 --cases=benchmark/sparse_factorizations/cases.tsv \
  --out=benchmark/sparse_factorizations/results/<machine>/faer.tsv

EIGEN_BENCH=/path/to/eigen-bench python3 benchmark/sparse_factorizations/external_bench.py \
  --engine=eigen --threads=1 --cases=benchmark/sparse_factorizations/cases.tsv \
  --out=benchmark/sparse_factorizations/results/<machine>/eigen.tsv
```

The binaries are black-box drivers built against the public faer 0.24.4 and
Eigen 3.4 sparse APIs; they accept `--family`, `--N`, `--factor`, `--threads`,
`--reps` and `--samples` and report the median factorization time. If
`--threads` requests a count a driver does not support, unsupported rows are
recorded with a `status` explaining why.

### MUMPS

`results/intel-core-i9-12900k/mumps.tsv` was recorded on the same host and case list with the
sequential MUMPS 5.9.2 backend from MUMPS.jl (`MUMPS.Sequential()`, ordering
chosen by MUMPS, fresh analyze+factor per sample). MUMPS does not provide sparse
QR, so those rows are unsupported.

### Summarize

```sh
python3 benchmark/sparse_factorizations/summarize.py \
  benchmark/sparse_factorizations/results/<machine>
```

Results are kept per machine in `results/<machine>/`, next to a `run.toml`
that names the machine (as in `benchmark/compare/results`) and the Jabr
commit. This writes `results/<machine>/summary.md` with absolute medians, wins, and residuals.

## Recorded results

Host: 12th Gen Intel Core i9-12900K, WSL2 Linux, Julia 1.12.6, Zig 0.17,
`Float64` CSC. External versions: SuiteSparse from Julia 1.12 SparseArrays
(CHOLMOD/UMFPACK/SPQR), MUMPS 5.9.2, Eigen 3.4.0, faer 0.24.4, SMF 0.3.4.
The 1- and 4-thread results were recorded on the same host at commit b8da427
with distinct physical-core pinning for the 4-thread runs; engines with only a
single-threaded path are recorded at 1 thread. Sequential MUMPS timings are
retained from the earlier same-host run (#97); all other engines were refreshed
at b8da427. SuiteSparse's dense kernels call the BLAS bundled with Julia
(through libblastrampoline) at the requested thread count. See
`results/intel-core-i9-12900k/summary.md` for the full tables and
`results/intel-core-i9-12900k/*.tsv` for raw timings and residuals.

Headline single-thread result on the 39 valid non-symmetric-factorization rows:
Jabr Zig is faster than the best external engine on 37/39 rows (median 0.53x of
the best external time), and Jabr Julia on 35/39 rows (median 0.57x). At 4
threads on the same 39 rows, Jabr Julia is faster than the best external engine
on 30/39 rows (median 0.52x).
