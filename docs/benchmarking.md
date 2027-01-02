# Benchmarking

## Summary

Speed of Jabr and every compared library relative to a reference on the same
case: OpenBLAS for the BLAS-3 kernels (`gemm`, `syrk`, `trsm`), and LAPACK
(Julia `LinearAlgebra`'s default, the one bundled with OpenBLAS) for the dense
factorizations (Cholesky, LDLᵀ, LU, QR, pivoted QR, LQ). The **Sparse
factorizations** suite compares `Float64` sparse Cholesky, LDLᵀ, LU and QR
against SuiteSparse (CHOLMOD, UMFPACK and SPQR) on the same matrices at each
recorded thread count, alongside MUMPS, Eigen, faer and SMF; see
[`benchmark/sparse_factorizations/`](https://github.com/mohdibntarek/Jabr/tree/main/benchmark/sparse_factorizations)
for the protocol and per-matrix tables. Bars to the right of 1× are faster than
the reference. Pick the suite, thread count, element type
and kernel above the chart (GEMM is selected by default; kernel variants such
as GEMM NN/NT or SYRK lower/upper are combined by geometric mean). Hover a bar
or cell for the per-case numbers.

[[benchmark-widget]]

Each machine that has recorded a run can be picked from the **Machine** menu;
the most recent run is shown by default. Under the controls are the machine
(CPU, cores, caches, SIMD extensions, memory, OS and architecture) and the Jabr
commit the run measured, with that commit's date. Every run's raw TSVs and full
per-case tables (`tables.md`) are in
[`benchmark/compare/results/`](https://github.com/mohdibntarek/Jabr/tree/main/benchmark/compare/results).
These are timings from a single run per configuration, so treat differences
under about 10% as ties.

## Contributing benchmark results

Results from more machines make the comparison more useful, and anyone can add
theirs. A contribution is one new directory under
`benchmark/compare/results/<machine>/` plus the regenerated summary files,
submitted as a pull request.

### Prerequisites

- Julia 1.12+ and git (as for Jabr itself).
- Zig 0.17, for the Jabr (Zig) results. Point `JABR_ZIG` at the `zig` binary
  if it is not the `zig` on your `PATH`.
- A Rust toolchain (`cargo`) for faer. Its runners are built on first use from
  `benchmark/compare/faer_bench`. Without Rust, leave `faer` out of
  `--candidates`.
- Optional: `JABR_LIBXSMM` pointing at a `libxsmm.so` to include libxsmm.
  MKL is installed automatically but only runs on x86-64.

### Steps

1. Start from an up-to-date, clean checkout of `main`. The run records the
   commit and flags uncommitted changes outside `benchmark/compare/results/`.
2. Build `libjabr` with every element type and install both environments:

   ```sh
   export JABR_ZIG=/path/to/zig-0.17
   cd native && $JABR_ZIG build lib -Doptimize=ReleaseFast -Dtypes=f32,f64,c32,c64 && cd ..
   julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
   julia --startup-file=no --project=benchmark/compare -e 'using Pkg; Pkg.instantiate()'
   ```

3. Optionally smoke-test the setup in a few minutes (quick runs are listed in
   `index.json` but never shown; delete the directory afterwards):

   ```sh
   julia --startup-file=no benchmark/compare/record.jl --quick --machine=smoke-test
   ```

4. Record the run (about 20 minutes on a 4-core laptop):

   ```sh
   julia --startup-file=no benchmark/compare/record.jl --label="AMD Ryzen 9 7950X"
   ```

   This runs both comparisons, writes
   `results/<machine>/<run date>-<commit>/`, and regenerates the summary files.
5. Check the result. Open `run.toml` and `tables.md` in the new directory, and
   optionally build the docs (`julia --startup-file=no scripts/build_docs.jl`)
   to see your machine in the chart.
6. Commit the new run directory together with `results/index.json`,
   `results/summary.json`, `results/summary-*.svg`, `results/cholesky-*.svg` and `results/sparse-cholesky-*.svg`, and open a pull request.
   Mention anything unusual about the machine (e.g. a laptop on battery, or a
   cloud VM).

### Options

| Option | Meaning |
|---|---|
| `--label="..."` | Name shown in the Machine menu (default: the CPU model). Describe the hardware; don't put names in it. |
| `--machine=<id>` | Directory name (default: a slug of the CPU model such as `intel-core-i5-1135g7`). Pass a distinct one when two machines share a CPU. |
| `--threads=1,4` | Thread counts to measure. Keep `1` and the default `4` so the README panels are filled; add more (e.g. `1,4,16`) on bigger machines. |
| `--candidates=...` | Factorization competitors (default `julia,zig,lapack,mkl,recfact,faer`). |
| `--no-blas`, `--no-fact` | Skip one of the two suites. |
| `--quick` | Tiny sizes; a smoke test that is never summarized. |

### Getting reliable numbers

- Use an otherwise idle machine: close browsers and IDEs, and pause
  indexing, backups and updates.
- Keep laptops on AC power with a performance power profile.
- Don't run anything else CPU-heavy while recording. One run per
  configuration is recorded, so background load shows up directly in the
  numbers.
- Run on the machine itself, not under emulation (e.g. Rosetta) or inside a
  heavily shared VM.

### What a run records

| File | Contents |
|---|---|
| `run.toml` | machine (CPU, LLVM target, physical cores, hardware threads, sockets, clock, caches, SIMD extensions, memory, OS name and version, kernel, architecture), Jabr commit and commit date, whether the tree had local changes, Julia/Zig/Rust versions, settings |
| `blas.tsv` | BLAS-3 results (`compare.jl --out`) |
| `factorizations.tsv` | factorization results (`bench_dense_factorizations.jl --out`) |
| `tables.md` | both harnesses' Markdown tables |

Nothing personally identifying is recorded: only hardware and OS facts, the
commit and toolchain versions; no host name, user name or paths. `record.jl`
scrubs the home directory and user name from the harness output it saves, and
rejects the run if either remains or the host name appears.

`summarize.jl` then regenerates three things from every recorded run:
`results/index.json` (every run on every machine, with its files),
`results/summary.json` (this page's chart: the latest full run of each machine)
and the README figures, one per operation (`Float64` only), each showing the
latest runs of the two most recently recorded machines side by side on a shared
log scale: `summary-*.svg` for GEMM against OpenBLAS and `cholesky-*.svg` for
dense Cholesky against LAPACK (both at 4 threads), and `sparse-cholesky-*.svg`
for sparse Cholesky against SuiteSparse (at 1 thread, for the two most recently
recorded machines with sparse results; multi-thread results are available in
the chart's thread selector). Sparse results live in
`benchmark/sparse_factorizations/results/<machine>/`, one directory per machine,
and are folded in as the sparse suite of the machine named in that directory's
`run.toml` (which also gives the Jabr `commit` of the sparse timings). Re-running on a machine at a
newer commit adds a new run directory; the chart shows that machine's latest
run, and older runs stay listed in `index.json`. Don't edit or remove other
people's runs. To regenerate the summary files at any time, run
`julia --startup-file=no benchmark/compare/summarize.jl`.

### Coverage notes

faer has no LQ, and RecursiveFactorization only provides LU on real types.
In the chart those libraries are averaged over the kernels they have and
marked with †.

## Running

Build the native Zig benchmark binary, then run the combined Julia/Zig/OpenBLAS
comparison:

```sh
cd native && zig build bench -Doptimize=ReleaseFast && cd ..
julia --startup-file=no --project=. benchmark/bench_blas3.jl --pin
julia --startup-file=no --project=. benchmark/bench_blas3.jl --full --pin
julia --startup-file=no --project=. benchmark/bench_dense_factorizations.jl --threads=1,4
julia --startup-file=no --project=. benchmark/bench_spectral.jl --threads=1,4
```

For an optional comparison against Intel MKL and BLIS, point `JABR_MKL_LIB`
and `JABR_BLIS_LIB` at the shared libraries (or let the script find an
`mkl_rt` artifact under `~/.julia/artifacts`, and set `JABR_BLIS_DIR` or
`JABR_BLIS_LIB` for BLIS), then run:

```sh
julia --startup-file=no --project=. benchmark/bench_external.jl --pin --threads=4,8 --rounds=2
```

The main benchmark script:

1. parses `--threads=1,4,8` (default **1, 4, and 8 threads**), `--rounds=N`
   (default 2 paired rounds), and `--pin` (or `JABR_BENCH_PIN=1`) to pin to
   performance cores by selecting **one logical CPU per physical P-core**:
   Windows uses `GetLogicalProcessorInformationEx` to detect the highest
   efficiency class (e.g. mask `0x5555` on the 8-P-core/8-E-core i9-12900K),
   and Linux reads `thread_siblings_list` and max frequency; the fallback is
   logical CPUs 0–15. Worker processes inherit the parent's affinity;
2. runs every candidate in its **own worker process for each thread count** —
   the pure-Julia kernels (`Jabr.JuliaBlas3`, launched with
   `JULIA_NUM_THREADS=th` and `JULIA_THREAD_SLEEP_THRESHOLD=1000`), the native
   Zig benchmark binary (`native/zig-out/bin/bench_blas3`, or
   `JABR_ZIG_BENCH=<path>` with `--raw --threads=th`), and OpenBLAS
   (`LinearAlgebra.BLAS`, standard library only, in a single-threaded Julia
   worker with `BLAS.set_num_threads(th)`) — so one library's spinning thread
   pool cannot steal cores from another candidate;
3. pairs the candidates in each round and **alternates their execution order**
   across rounds (Julia, Zig, OpenBLAS, then OpenBLAS, Zig, Julia), and
   alternates ascending/descending thread-count order across rounds;
4. warms up each row and records 5/9/15 per-repetition samples depending on
   operation size, resetting TRSM/TRMM inputs before each timed repetition;
   the worker collects garbage and disables GC during timed repetitions so
   collector pauses do not contaminate individual samples. The parent pools
   samples across paired rounds and reports the **minimum** milliseconds,
   GFLOP/s, and time ratios to OpenBLAS, plus a `Timing dispersion` table with
   min / median / CV% for representative kernels;
5. benchmarks low-level equivalent calls against the sugar API (GEMM NN/NT,
   SYRK lower/upper normal/transposed, and TRSM left/right, transposed/unit)
   and prints a `Sugar API overhead` table with the ratio for Julia and Zig.

The benchmark covers the real and complex kernel families: GEMM NN/NT/TN/TT
(and NC for complex), SYRK lower/upper and transposed, SYR2K lower/upper,
complex HERK/HER2K, SYMM/HEMM left/right, TRMM left, and TRSM left/right with
transposed and unit-diagonal variants. Both native implementations run
single-threaded or with up to 8 threads via their workspace/threads arguments;
small problems or short trailing updates may use fewer workers than requested.
OpenBLAS is used only as a benchmark reference through Julia's standard
library; it is not a package dependency of Jabr.

The optional `benchmark/bench_external.jl` uses the same isolated-worker,
topology-aware pinning, paired/alternating-round, GC-isolated methodology and
loads MKL/BLIS CBLAS symbols directly through `Libdl` (no extra Julia package
dependencies). It benchmarks a representative subset (GEMM NN/NT/TN/TT and NC,
SYRK lower/upper, SYR2K/HER2K lower/upper, HERK, SYMM/HEMM left lower, TRMM
left lower, TRSM left lower/transposed/unit and right upper for all four
scalar types) and prints per-kernel tables plus a geometric-mean time-ratio
summary against OpenBLAS, MKL, and BLIS.

The HTML documentation embeds this page with interactive selectors for
**kernel**, **threads**, **number type** (Float64/Float32/ComplexF64/ComplexF32),
and **language** (Julia/Zig/OpenBLAS/All). The main per-thread tables below are
the full recorded output rendered into those selectors; the sugar-overhead,
timing-dispersion, and external-backend tables are static. Run the harness on an
idle machine; despite isolated workers, GC isolation, and alternating paired
rounds, background Windows processes, CPU frequency, and thermal drift still
affect absolute timings, so compare rows within one recorded snapshot and check
the dispersion table for variance.



## Dense factorization benchmark

`benchmark/bench_dense_factorizations.jl` compares `Jabr.Julia` and `Jabr.Zig`
dense factorizations against LAPACK (Julia `LinearAlgebra`'s `cholesky`,
`bunchkaufman`, `lu`, `qr`, `qr(A, ColumnNorm())` and `lq`) at one and multiple
threads. Each candidate runs in its own worker process: the Julia worker uses
`JULIA_NUM_THREADS=th`, the Zig worker sizes its workspace/thread argument to
`th`, and the LAPACK worker uses `LinearAlgebra.BLAS.set_num_threads(th)`.
Candidates run in alternating order over paired rounds (`--rounds=N`, default
2) so transient host load affects each candidate comparably. Each row warms
up once and reports the minimum time across repetitions and rounds. GC is
disabled only inside each timed call; between repetitions the previous result
is dropped and collected (untimed), so every Julia-hosted candidate reuses
warm output memory, as faer does through Rust's drop and malloc reuse, rather
than paying first-touch page faults on a fresh output array each repetition.
Each timed call directly follows an untimed call, so caches and thread pools
are warm after the collection. Every worker, faer included, runs with
`GLIBC_TUNABLES` raising glibc's mmap threshold to 32 MiB and disabling heap
trimming; with the defaults glibc returns freed large blocks to the kernel and
every repetition's output page-faults in again (1.5 ms or more for a Float64
n = 1024 factor), whatever the collection does. Pass `--threads=1,4,8`, `--sizes=...`,
`--types=...`, `--reps=N`, `--rounds=N` or `--full` as needed.

Recorded snapshot (Linux, Intel Core i5-1135G7, Julia 1.12.6, Zig 0.17.0;
`--threads=1,4 --types=Float64,Float32,ComplexF64,ComplexF32
--sizes=128,256,512 --reps=2 --rounds=2`). Geometric-mean time ratios over all
four types and six kernels are **0.91x** (Julia) and **0.91x** (Zig) to
LAPACK at 1 thread, and **0.92x** / **0.89x** at 4 threads. LAPACK
(OpenBLAS) is used only as the benchmark reference, never by Jabr.

| Type | Kernel | Size | Julia 1t ms | Zig 1t ms | LAPACK 1t ms | Julia 4t ms | Zig 4t ms | LAPACK 4t ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Float64 | cholesky | 128 | 0.064 | 0.064 | 0.088 | 0.073 | 0.085 | 0.117 |
| Float64 | cholesky | 256 | 0.419 | 0.336 | 0.431 | 0.644 | 0.344 | 0.365 |
| Float64 | cholesky | 512 | 2.529 | 2.086 | 2.479 | 1.623 | 1.427 | 1.570 |
| Float64 | ldlt | 128 | 0.150 | 0.138 | 0.117 | 0.147 | 0.147 | 0.126 |
| Float64 | ldlt | 256 | 0.705 | 0.629 | 0.576 | 0.949 | 0.637 | 0.588 |
| Float64 | ldlt | 512 | 3.638 | 3.136 | 2.799 | 3.059 | 2.828 | 3.189 |
| Float64 | lu | 128 | 0.111 | 0.102 | 0.137 | 0.113 | 0.128 | 0.149 |
| Float64 | lu | 256 | 0.664 | 0.565 | 0.700 | 0.720 | 0.570 | 0.639 |
| Float64 | lu | 512 | 4.774 | 3.740 | 4.477 | 3.660 | 2.980 | 2.679 |
| Float64 | qr | 128 | 0.202 | 0.224 | 0.307 | 0.182 | 0.217 | 0.371 |
| Float64 | qr | 256 | 1.049 | 1.154 | 1.157 | 0.919 | 1.150 | 1.183 |
| Float64 | qr | 512 | 7.647 | 8.438 | 6.874 | 5.106 | 6.373 | 5.041 |
| Float64 | qr_pivot | 128 | 0.450 | 0.378 | 0.399 | 0.400 | 0.364 | 0.646 |
| Float64 | qr_pivot | 256 | 2.309 | 1.993 | 1.919 | 2.217 | 2.017 | 2.300 |
| Float64 | qr_pivot | 512 | 19.831 | 18.065 | 14.913 | 16.613 | 15.922 | 16.138 |
| Float64 | lq | 128 | 0.214 | 0.217 | 0.350 | 0.189 | 0.219 | 0.557 |
| Float64 | lq | 256 | 1.110 | 1.181 | 1.465 | 0.856 | 1.174 | 1.815 |
| Float64 | lq | 512 | 7.835 | 10.121 | 10.147 | 5.013 | 6.863 | 8.207 |
| Float32 | cholesky | 128 | 0.056 | 0.044 | 0.074 | 0.072 | 0.066 | 0.083 |
| Float32 | cholesky | 256 | 0.330 | 0.218 | 0.348 | 0.283 | 0.243 | 0.385 |
| Float32 | cholesky | 512 | 1.228 | 1.156 | 1.628 | 1.137 | 1.030 | 1.106 |
| Float32 | ldlt | 128 | 0.102 | 0.107 | 0.094 | 0.120 | 0.110 | 0.089 |
| Float32 | ldlt | 256 | 0.426 | 0.428 | 0.391 | 0.485 | 0.417 | 0.384 |
| Float32 | ldlt | 512 | 1.995 | 2.029 | 1.968 | 1.856 | 1.835 | 2.071 |
| Float32 | lu | 128 | 0.089 | 0.081 | 0.140 | 0.080 | 0.094 | 0.114 |
| Float32 | lu | 256 | 0.382 | 0.398 | 0.502 | 0.420 | 0.393 | 0.503 |
| Float32 | lu | 512 | 2.359 | 2.386 | 2.653 | 2.094 | 2.062 | 1.750 |
| Float32 | qr | 128 | 0.130 | 0.182 | 0.229 | 0.145 | 0.180 | 0.402 |
| Float32 | qr | 256 | 0.604 | 0.855 | 0.817 | 0.586 | 0.860 | 0.950 |
| Float32 | qr | 512 | 3.622 | 4.971 | 4.290 | 2.788 | 4.297 | 3.928 |
| Float32 | qr_pivot | 128 | 0.316 | 0.351 | 0.281 | 0.336 | 0.345 | 0.426 |
| Float32 | qr_pivot | 256 | 1.541 | 1.945 | 1.255 | 1.565 | 1.502 | 1.596 |
| Float32 | qr_pivot | 512 | 8.563 | 9.070 | 6.989 | 8.971 | 8.406 | 8.083 |
| Float32 | lq | 128 | 0.134 | 0.225 | 0.255 | 0.143 | 0.182 | 0.395 |
| Float32 | lq | 256 | 0.615 | 0.892 | 1.172 | 0.713 | 0.910 | 1.401 |
| Float32 | lq | 512 | 3.666 | 4.807 | 6.515 | 3.063 | 4.300 | 6.224 |
| ComplexF64 | cholesky | 128 | 0.233 | 0.206 | 0.158 | 0.244 | 0.195 | 0.171 |
| ComplexF64 | cholesky | 256 | 1.013 | 0.922 | 0.867 | 0.843 | 0.753 | 0.712 |
| ComplexF64 | cholesky | 512 | 6.282 | 5.611 | 6.439 | 4.598 | 3.675 | 2.513 |
| ComplexF64 | ldlt | 128 | 0.314 | 0.272 | 0.296 | 0.350 | 0.282 | 0.315 |
| ComplexF64 | ldlt | 256 | 1.357 | 1.462 | 1.506 | 1.628 | 1.389 | 1.827 |
| ComplexF64 | ldlt | 512 | 7.548 | 7.734 | 8.015 | 7.150 | 6.324 | 6.032 |
| ComplexF64 | lu | 128 | 0.465 | 0.265 | 0.306 | 0.364 | 0.260 | 0.332 |
| ComplexF64 | lu | 256 | 2.334 | 1.649 | 1.689 | 1.843 | 1.225 | 1.638 |
| ComplexF64 | lu | 512 | 11.547 | 10.829 | 11.849 | 9.800 | 7.487 | 4.531 |
| ComplexF64 | qr | 128 | 0.666 | 0.621 | 0.789 | 0.824 | 0.662 | 0.885 |
| ComplexF64 | qr | 256 | 3.350 | 3.776 | 4.017 | 4.920 | 3.763 | 4.024 |
| ComplexF64 | qr | 512 | 22.808 | 24.661 | 24.947 | 24.687 | 12.872 | 12.389 |
| ComplexF64 | qr_pivot | 128 | 0.668 | 0.816 | 0.855 | 0.911 | 0.784 | 1.019 |
| ComplexF64 | qr_pivot | 256 | 4.130 | 4.515 | 5.012 | 4.920 | 4.710 | 5.494 |
| ComplexF64 | qr_pivot | 512 | 32.978 | 37.103 | 39.969 | 35.453 | 33.042 | 22.840 |
| ComplexF64 | lq | 128 | 0.678 | 0.653 | 0.717 | 0.824 | 0.630 | 1.254 |
| ComplexF64 | lq | 256 | 3.390 | 3.805 | 4.375 | 4.958 | 3.818 | 5.196 |
| ComplexF64 | lq | 512 | 23.340 | 25.645 | 28.839 | 27.743 | 14.377 | 19.036 |
| ComplexF32 | cholesky | 128 | 0.139 | 0.104 | 0.137 | 0.169 | 0.127 | 0.107 |
| ComplexF32 | cholesky | 256 | 0.803 | 0.536 | 0.569 | 0.625 | 0.659 | 0.444 |
| ComplexF32 | cholesky | 512 | 4.171 | 3.333 | 3.648 | 2.824 | 2.735 | 1.919 |
| ComplexF32 | ldlt | 128 | 0.246 | 0.259 | 0.225 | 0.264 | 0.226 | 0.235 |
| ComplexF32 | ldlt | 256 | 1.147 | 0.933 | 0.972 | 1.086 | 1.001 | 1.142 |
| ComplexF32 | ldlt | 512 | 5.515 | 5.042 | 5.068 | 5.070 | 4.219 | 5.110 |
| ComplexF32 | lu | 128 | 0.196 | 0.175 | 0.208 | 0.254 | 0.290 | 0.247 |
| ComplexF32 | lu | 256 | 1.071 | 0.946 | 1.097 | 0.966 | 0.906 | 1.063 |
| ComplexF32 | lu | 512 | 6.772 | 5.939 | 6.894 | 4.470 | 4.486 | 3.656 |
| ComplexF32 | qr | 128 | 0.388 | 0.493 | 0.626 | 0.473 | 0.460 | 0.623 |
| ComplexF32 | qr | 256 | 2.070 | 2.300 | 2.591 | 1.591 | 2.291 | 2.728 |
| ComplexF32 | qr | 512 | 14.065 | 14.294 | 14.601 | 7.400 | 12.126 | 9.626 |
| ComplexF32 | qr_pivot | 128 | 0.642 | 0.651 | 0.848 | 0.835 | 0.852 | 0.850 |
| ComplexF32 | qr_pivot | 256 | 3.041 | 3.173 | 3.921 | 3.114 | 3.222 | 3.862 |
| ComplexF32 | qr_pivot | 512 | 20.959 | 20.736 | 24.034 | 19.726 | 19.845 | 17.622 |
| ComplexF32 | lq | 128 | 0.393 | 0.465 | 0.593 | 0.529 | 0.480 | 0.804 |
| ComplexF32 | lq | 256 | 2.096 | 2.859 | 3.292 | 1.613 | 2.298 | 3.001 |
| ComplexF32 | lq | 512 | 14.322 | 16.457 | 19.503 | 7.806 | 12.522 | 13.654 |

## Spectral decomposition benchmark

`benchmark/bench_spectral.jl` uses the same isolated-worker, alternating-round
and GC-isolated timing methodology for `eigen`, `eigvals`, `svd` and `svdvals`
on symmetric/Hermitian and general dense matrices, comparing `Jabr.Julia`,
`Jabr.Zig` and LAPACK (`LinearAlgebra`) for `--types`, `--sizes`, `--threads`
and `--rounds`/`--reps` selections.

## Recorded full snapshot

Environment: Intel Core i9-12900K (8 P-cores pinned, one logical CPU per
physical P-core), Windows, Julia 1.12.6, Zig 0.17.0. Run with
`--threads=1,4,8 --rounds=2 --pin`; each cell is the minimum milliseconds over
the samples pooled across both alternating-order paired rounds.

The GF/s columns in this snapshot were recorded before the harness counted a
complex multiply-add as 4 real flops and SYR2K/HER2K as two rank-k products,
so complex rows understate GF/s by 4x and SYR2K/HER2K rows by a further 2x.
Milliseconds and time ratios are unaffected.

### 1 thread Float64

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | Julia GF/s | Zig GF/s | OpenBLAS GF/s | Julia/OpenBLAS | Zig/OpenBLAS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemm_nn | 128³ | 0.059 | 0.060 | 0.062 | 70.6 | 69.4 | 67.5 | 0.96x | 0.97x |
| gemm_nn | 256³ | 0.479 | 0.480 | 0.467 | 70.1 | 69.9 | 71.9 | 1.03x | 1.03x |
| gemm_nn | 512³ | 3.706 | 3.641 | 3.640 | 72.4 | 73.7 | 73.7 | 1.02x | 1.00x |
| gemm_nt | 512³ | 3.793 | 3.665 | 3.685 | 70.8 | 73.2 | 72.8 | 1.03x | 0.99x |
| gemm_tn | 512³ | 3.838 | 3.679 | 3.653 | 69.9 | 73.0 | 73.5 | 1.05x | 1.01x |
| gemm_tt | 512³ | 3.842 | 3.673 | 3.672 | 69.9 | 73.1 | 73.1 | 1.05x | 1.00x |
| symm_left_lower | 512³ | 3.779 | 3.702 | 3.660 | 71.0 | 72.5 | 73.3 | 1.03x | 1.01x |
| symm_right_upper | 512³ | 3.786 | 3.684 | 3.651 | 70.9 | 72.9 | 73.5 | 1.04x | 1.01x |
| syr2k_lower | 256×128 | 0.262 | 0.265 | 0.294 | 32.1 | 31.6 | 28.6 | 0.89x | 0.90x |
| syr2k_lower | 512×256 | 2.010 | 1.950 | 2.216 | 33.4 | 34.4 | 30.3 | 0.91x | 0.88x |
| syr2k_upper | 256×128 | 0.271 | 0.272 | 0.293 | 31.0 | 30.8 | 28.7 | 0.93x | 0.93x |
| syr2k_upper | 512×256 | 2.009 | 1.933 | 2.207 | 33.4 | 34.7 | 30.4 | 0.91x | 0.88x |
| syrk_lower | 256×128 | 0.132 | 0.132 | 0.155 | 63.7 | 63.5 | 54.2 | 0.85x | 0.85x |
| syrk_lower | 512×256 | 1.013 | 0.985 | 1.112 | 66.2 | 68.1 | 60.4 | 0.91x | 0.89x |
| syrk_lower_t | 256×128 | 0.131 | 0.131 | 0.142 | 63.9 | 63.8 | 59.0 | 0.92x | 0.92x |
| syrk_lower_t | 512×256 | 1.028 | 0.986 | 1.117 | 65.3 | 68.1 | 60.1 | 0.92x | 0.88x |
| syrk_upper | 256×128 | 0.134 | 0.136 | 0.153 | 62.6 | 61.6 | 54.9 | 0.88x | 0.89x |
| syrk_upper | 512×256 | 1.013 | 0.979 | 1.130 | 66.3 | 68.5 | 59.4 | 0.90x | 0.87x |
| syrk_upper_t | 256×128 | 0.135 | 0.136 | 0.142 | 62.4 | 61.8 | 59.1 | 0.95x | 0.96x |
| syrk_upper_t | 512×256 | 1.033 | 1.009 | 1.092 | 65.0 | 66.5 | 61.5 | 0.95x | 0.92x |
| trmm_left_lower | 512×64 | 0.271 | 0.262 | 0.282 | 62.0 | 64.2 | 59.5 | 0.96x | 0.93x |
| trmm_left_upper | 512×64 | 0.276 | 0.263 | 0.279 | 60.7 | 63.7 | 60.0 | 0.99x | 0.94x |
| trsm_lower | 512×64 | 0.273 | 0.280 | 0.312 | 61.5 | 59.9 | 53.8 | 0.88x | 0.90x |
| trsm_lower_t | 512×64 | 0.296 | 0.289 | 0.313 | 56.7 | 58.1 | 53.7 | 0.95x | 0.92x |
| trsm_lower_unit | 512×64 | 0.264 | 0.273 | 0.311 | 63.6 | 61.4 | 54.0 | 0.85x | 0.88x |
| trsm_right_lower | 512×64 | 0.046 | 0.046 | 0.104 | 46.0 | 46.0 | 20.2 | 0.44x | 0.44x |
| trsm_right_upper | 512×64 | 0.043 | 0.045 | 0.047 | 49.0 | 46.9 | 44.6 | 0.91x | 0.95x |
| trsm_upper | 512×64 | 0.269 | 0.280 | 0.313 | 62.3 | 59.8 | 53.6 | 0.86x | 0.90x |

### 1 thread Float32

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | Julia GF/s | Zig GF/s | OpenBLAS GF/s | Julia/OpenBLAS | Zig/OpenBLAS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemm_nn | 128³ | 0.031 | 0.030 | 0.033 | 134.0 | 137.5 | 125.6 | 0.94x | 0.91x |
| gemm_nn | 256³ | 0.232 | 0.229 | 0.236 | 144.8 | 146.7 | 141.9 | 0.98x | 0.97x |
| gemm_nn | 512³ | 1.872 | 1.829 | 1.823 | 143.4 | 146.8 | 147.2 | 1.03x | 1.00x |
| gemm_nt | 512³ | 1.870 | 1.792 | 1.870 | 143.6 | 149.8 | 143.5 | 1.00x | 0.96x |
| gemm_tn | 512³ | 1.887 | 1.808 | 1.806 | 142.2 | 148.5 | 148.6 | 1.04x | 1.00x |
| gemm_tt | 512³ | 1.873 | 1.799 | 1.873 | 143.3 | 149.2 | 143.4 | 1.00x | 0.96x |
| symm_left_lower | 512³ | 1.877 | 1.864 | 1.809 | 143.0 | 144.0 | 148.4 | 1.04x | 1.03x |
| symm_right_upper | 512³ | 1.917 | 1.854 | 1.835 | 140.1 | 144.8 | 146.3 | 1.04x | 1.01x |
| syr2k_lower | 256×128 | 0.136 | 0.140 | 0.156 | 61.7 | 60.0 | 53.7 | 0.87x | 0.89x |
| syr2k_lower | 512×256 | 1.022 | 1.004 | 1.071 | 65.7 | 66.8 | 62.7 | 0.95x | 0.94x |
| syr2k_upper | 256×128 | 0.132 | 0.138 | 0.156 | 63.6 | 60.9 | 53.8 | 0.85x | 0.88x |
| syr2k_upper | 512×256 | 1.005 | 0.980 | 1.167 | 66.8 | 68.5 | 57.5 | 0.86x | 0.84x |
| syrk_lower | 256×128 | 0.069 | 0.070 | 0.081 | 122.3 | 119.0 | 104.2 | 0.85x | 0.88x |
| syrk_lower | 512×256 | 0.503 | 0.504 | 0.540 | 133.5 | 133.1 | 124.3 | 0.93x | 0.93x |
| syrk_lower_t | 256×128 | 0.070 | 0.073 | 0.081 | 119.2 | 114.4 | 103.6 | 0.87x | 0.90x |
| syrk_lower_t | 512×256 | 0.518 | 0.521 | 0.527 | 129.5 | 128.9 | 127.4 | 0.98x | 0.99x |
| syrk_upper | 256×128 | 0.067 | 0.070 | 0.084 | 124.8 | 119.8 | 100.0 | 0.80x | 0.83x |
| syrk_upper | 512×256 | 0.504 | 0.503 | 0.587 | 133.2 | 133.4 | 114.2 | 0.86x | 0.86x |
| syrk_upper_t | 256×128 | 0.067 | 0.073 | 0.080 | 125.8 | 115.4 | 104.7 | 0.83x | 0.91x |
| syrk_upper_t | 512×256 | 0.509 | 0.513 | 0.576 | 131.7 | 130.9 | 116.6 | 0.89x | 0.89x |
| trmm_left_lower | 512×64 | 0.128 | 0.126 | 0.157 | 130.9 | 133.0 | 107.1 | 0.82x | 0.81x |
| trmm_left_upper | 512×64 | 0.126 | 0.125 | 0.154 | 132.9 | 134.3 | 108.9 | 0.82x | 0.81x |
| trsm_lower | 512×64 | 0.139 | 0.137 | 0.155 | 120.4 | 122.1 | 108.1 | 0.90x | 0.89x |
| trsm_lower_t | 512×64 | 0.151 | 0.135 | 0.155 | 111.3 | 124.6 | 108.0 | 0.97x | 0.87x |
| trsm_lower_unit | 512×64 | 0.140 | 0.136 | 0.155 | 119.8 | 123.8 | 107.9 | 0.90x | 0.87x |
| trsm_right_lower | 512×64 | 0.024 | 0.025 | 0.028 | 88.1 | 82.2 | 73.8 | 0.84x | 0.90x |
| trsm_right_upper | 512×64 | 0.021 | 0.025 | 0.027 | 97.5 | 83.6 | 77.4 | 0.79x | 0.93x |
| trsm_upper | 512×64 | 0.142 | 0.138 | 0.155 | 118.2 | 121.7 | 108.3 | 0.92x | 0.89x |

### 1 thread ComplexF64

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | Julia GF/s | Zig GF/s | OpenBLAS GF/s | Julia/OpenBLAS | Zig/OpenBLAS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemm_nc | 512³ | 14.471 | 14.290 | 14.359 | 18.6 | 18.8 | 18.7 | 1.01x | 1.00x |
| gemm_nn | 128³ | 0.232 | 0.234 | 0.235 | 18.1 | 17.9 | 17.8 | 0.99x | 0.99x |
| gemm_nn | 256³ | 1.855 | 1.853 | 1.825 | 18.1 | 18.1 | 18.4 | 1.02x | 1.02x |
| gemm_nn | 512³ | 14.478 | 14.420 | 14.145 | 18.5 | 18.6 | 19.0 | 1.02x | 1.02x |
| gemm_nt | 512³ | 14.521 | 14.306 | 14.335 | 18.5 | 18.8 | 18.7 | 1.01x | 1.00x |
| gemm_tn | 512³ | 15.070 | 14.614 | 14.061 | 17.8 | 18.4 | 19.1 | 1.07x | 1.04x |
| gemm_tt | 512³ | 14.809 | 14.481 | 14.256 | 18.1 | 18.5 | 18.8 | 1.04x | 1.02x |
| hemm_left_lower | 512³ | 14.803 | 14.468 | 14.249 | 18.1 | 18.6 | 18.8 | 1.04x | 1.02x |
| hemm_right_upper | 512³ | 14.757 | 14.417 | 14.156 | 18.2 | 18.6 | 19.0 | 1.04x | 1.02x |
| her2k_lower | 256×128 | 1.007 | 0.983 | 1.026 | 8.3 | 8.5 | 8.2 | 0.98x | 0.96x |
| her2k_lower | 512×256 | 7.349 | 7.377 | 7.612 | 9.1 | 9.1 | 8.8 | 0.97x | 0.97x |
| her2k_upper | 256×128 | 1.011 | 1.002 | 1.104 | 8.3 | 8.4 | 7.6 | 0.92x | 0.91x |
| her2k_upper | 512×256 | 7.614 | 7.475 | 8.139 | 8.8 | 9.0 | 8.2 | 0.94x | 0.92x |
| herk_lower | 256×128 | 0.499 | 0.500 | 0.531 | 16.8 | 16.8 | 15.8 | 0.94x | 0.94x |
| herk_lower | 512×256 | 3.664 | 3.686 | 3.844 | 18.3 | 18.2 | 17.5 | 0.95x | 0.96x |
| herk_lower_c | 256×128 | 0.502 | 0.491 | 0.520 | 16.7 | 17.1 | 16.1 | 0.97x | 0.94x |
| herk_lower_c | 512×256 | 3.764 | 3.728 | 3.863 | 17.8 | 18.0 | 17.4 | 0.97x | 0.97x |
| herk_upper | 256×128 | 0.509 | 0.501 | 0.560 | 16.5 | 16.7 | 15.0 | 0.91x | 0.90x |
| herk_upper | 512×256 | 3.757 | 3.715 | 4.091 | 17.9 | 18.1 | 16.4 | 0.92x | 0.91x |
| symm_left_lower | 512³ | 14.852 | 14.406 | 14.244 | 18.1 | 18.6 | 18.8 | 1.04x | 1.01x |
| symm_right_upper | 512³ | 14.805 | 14.264 | 14.224 | 18.1 | 18.8 | 18.9 | 1.04x | 1.00x |
| syr2k_lower | 256×128 | 0.994 | 0.986 | 1.021 | 8.4 | 8.5 | 8.2 | 0.97x | 0.97x |
| syr2k_lower | 512×256 | 7.431 | 7.337 | 7.598 | 9.0 | 9.1 | 8.8 | 0.98x | 0.97x |
| syr2k_upper | 256×128 | 1.016 | 1.015 | 1.088 | 8.3 | 8.3 | 7.7 | 0.93x | 0.93x |
| syr2k_upper | 512×256 | 7.434 | 7.390 | 8.177 | 9.0 | 9.1 | 8.2 | 0.91x | 0.90x |
| syrk_lower | 256×128 | 0.509 | 0.499 | 0.532 | 16.5 | 16.8 | 15.8 | 0.96x | 0.94x |
| syrk_lower | 512×256 | 3.667 | 3.679 | 3.865 | 18.3 | 18.2 | 17.4 | 0.95x | 0.95x |
| syrk_lower_t | 256×128 | 0.494 | 0.491 | 0.512 | 17.0 | 17.1 | 16.4 | 0.96x | 0.96x |
| syrk_lower_t | 512×256 | 3.794 | 3.708 | 3.871 | 17.7 | 18.1 | 17.3 | 0.98x | 0.96x |
| syrk_upper | 256×128 | 0.501 | 0.502 | 0.561 | 16.7 | 16.7 | 14.9 | 0.89x | 0.89x |
| syrk_upper | 512×256 | 3.760 | 3.719 | 4.168 | 17.8 | 18.0 | 16.1 | 0.90x | 0.89x |
| syrk_upper_t | 256×128 | 0.499 | 0.502 | 0.555 | 16.8 | 16.7 | 15.1 | 0.90x | 0.90x |
| syrk_upper_t | 512×256 | 3.814 | 3.730 | 4.133 | 17.6 | 18.0 | 16.2 | 0.92x | 0.90x |
| trmm_left_lower | 512×64 | 1.020 | 1.015 | 1.049 | 16.4 | 16.5 | 16.0 | 0.97x | 0.97x |
| trmm_left_upper | 512×64 | 1.002 | 1.010 | 1.026 | 16.7 | 16.6 | 16.3 | 0.98x | 0.98x |
| trsm_lower | 512×64 | 0.999 | 1.000 | 1.137 | 16.8 | 16.8 | 14.8 | 0.88x | 0.88x |
| trsm_lower_t | 512×64 | 1.020 | 1.026 | 1.157 | 16.5 | 16.3 | 14.5 | 0.88x | 0.89x |
| trsm_lower_unit | 512×64 | 0.987 | 1.014 | 1.135 | 17.0 | 16.5 | 14.8 | 0.87x | 0.89x |
| trsm_right_lower | 512×64 | 0.192 | 0.179 | 0.225 | 10.9 | 11.7 | 9.3 | 0.85x | 0.80x |
| trsm_right_upper | 512×64 | 0.167 | 0.156 | 0.217 | 12.5 | 13.5 | 9.7 | 0.77x | 0.72x |
| trsm_upper | 512×64 | 0.983 | 1.000 | 1.159 | 17.1 | 16.8 | 14.5 | 0.85x | 0.86x |

### 1 thread ComplexF32

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | Julia GF/s | Zig GF/s | OpenBLAS GF/s | Julia/OpenBLAS | Zig/OpenBLAS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemm_nc | 512³ | 7.438 | 7.083 | 7.246 | 36.1 | 37.9 | 37.0 | 1.03x | 0.98x |
| gemm_nn | 128³ | 0.116 | 0.122 | 0.123 | 36.3 | 34.3 | 34.2 | 0.94x | 1.00x |
| gemm_nn | 256³ | 0.900 | 0.901 | 0.901 | 37.3 | 37.2 | 37.2 | 1.00x | 1.00x |
| gemm_nn | 512³ | 7.145 | 7.210 | 7.140 | 37.6 | 37.2 | 37.6 | 1.00x | 1.01x |
| gemm_nt | 512³ | 7.089 | 7.098 | 7.222 | 37.9 | 37.8 | 37.2 | 0.98x | 0.98x |
| gemm_tn | 512³ | 7.446 | 7.173 | 7.090 | 36.1 | 37.4 | 37.9 | 1.05x | 1.01x |
| gemm_tt | 512³ | 7.257 | 7.200 | 7.138 | 37.0 | 37.3 | 37.6 | 1.02x | 1.01x |
| hemm_left_lower | 512³ | 7.445 | 7.182 | 7.112 | 36.1 | 37.4 | 37.7 | 1.05x | 1.01x |
| hemm_right_upper | 512³ | 7.366 | 7.284 | 7.171 | 36.4 | 36.9 | 37.4 | 1.03x | 1.02x |
| her2k_lower | 256×128 | 0.507 | 0.508 | 0.506 | 16.6 | 16.5 | 16.6 | 1.00x | 1.00x |
| her2k_lower | 512×256 | 3.799 | 3.752 | 3.808 | 17.7 | 17.9 | 17.6 | 1.00x | 0.99x |
| her2k_upper | 256×128 | 0.508 | 0.532 | 0.515 | 16.5 | 15.8 | 16.3 | 0.99x | 1.03x |
| her2k_upper | 512×256 | 3.735 | 3.850 | 3.882 | 18.0 | 17.4 | 17.3 | 0.96x | 0.99x |
| herk_lower | 256×128 | 0.250 | 0.257 | 0.272 | 33.5 | 32.7 | 30.9 | 0.92x | 0.94x |
| herk_lower | 512×256 | 1.867 | 1.896 | 1.971 | 35.9 | 35.4 | 34.1 | 0.95x | 0.96x |
| herk_lower_c | 256×128 | 0.254 | 0.258 | 0.250 | 33.1 | 32.5 | 33.5 | 1.01x | 1.03x |
| herk_lower_c | 512×256 | 1.888 | 1.897 | 1.887 | 35.6 | 35.4 | 35.6 | 1.00x | 1.01x |
| herk_upper | 256×128 | 0.249 | 0.266 | 0.264 | 33.7 | 31.5 | 31.8 | 0.94x | 1.01x |
| herk_upper | 512×256 | 1.872 | 1.933 | 1.953 | 35.9 | 34.7 | 34.4 | 0.96x | 0.99x |
| symm_left_lower | 512³ | 7.161 | 7.241 | 7.112 | 37.5 | 37.1 | 37.7 | 1.01x | 1.02x |
| symm_right_upper | 512³ | 7.250 | 7.278 | 7.097 | 37.0 | 36.9 | 37.8 | 1.02x | 1.03x |
| syr2k_lower | 256×128 | 0.497 | 0.512 | 0.514 | 16.9 | 16.4 | 16.3 | 0.97x | 1.00x |
| syr2k_lower | 512×256 | 3.741 | 3.745 | 3.803 | 17.9 | 17.9 | 17.6 | 0.98x | 0.98x |
| syr2k_upper | 256×128 | 0.502 | 0.531 | 0.516 | 16.7 | 15.8 | 16.2 | 0.97x | 1.03x |
| syr2k_upper | 512×256 | 3.744 | 3.876 | 3.935 | 17.9 | 17.3 | 17.1 | 0.95x | 0.98x |
| syrk_lower | 256×128 | 0.255 | 0.256 | 0.272 | 32.9 | 32.7 | 30.8 | 0.94x | 0.94x |
| syrk_lower | 512×256 | 1.901 | 1.882 | 1.934 | 35.3 | 35.7 | 34.7 | 0.98x | 0.97x |
| syrk_lower_t | 256×128 | 0.258 | 0.257 | 0.256 | 32.5 | 32.6 | 32.8 | 1.01x | 1.01x |
| syrk_lower_t | 512×256 | 1.889 | 1.914 | 1.857 | 35.5 | 35.1 | 36.1 | 1.02x | 1.03x |
| syrk_upper | 256×128 | 0.250 | 0.266 | 0.265 | 33.5 | 31.5 | 31.7 | 0.95x | 1.01x |
| syrk_upper | 512×256 | 1.882 | 1.933 | 1.992 | 35.7 | 34.7 | 33.7 | 0.94x | 0.97x |
| syrk_upper_t | 256×128 | 0.259 | 0.266 | 0.245 | 32.4 | 31.6 | 34.2 | 1.06x | 1.08x |
| syrk_upper_t | 512×256 | 1.932 | 1.985 | 1.896 | 34.7 | 33.8 | 35.4 | 1.02x | 1.05x |
| trmm_left_lower | 512×64 | 0.509 | 0.524 | 0.546 | 32.9 | 32.0 | 30.7 | 0.93x | 0.96x |
| trmm_left_upper | 512×64 | 0.505 | 0.518 | 0.545 | 33.2 | 32.4 | 30.8 | 0.93x | 0.95x |
| trsm_lower | 512×64 | 0.500 | 0.522 | 0.659 | 33.5 | 32.1 | 25.5 | 0.76x | 0.79x |
| trsm_lower_t | 512×64 | 0.524 | 0.515 | 0.645 | 32.0 | 32.6 | 26.0 | 0.81x | 0.80x |
| trsm_lower_unit | 512×64 | 0.501 | 0.510 | 0.649 | 33.5 | 32.9 | 25.9 | 0.77x | 0.79x |
| trsm_right_lower | 512×64 | 0.118 | 0.111 | 0.126 | 17.8 | 18.9 | 16.6 | 0.93x | 0.88x |
| trsm_right_upper | 512×64 | 0.100 | 0.099 | 0.126 | 21.0 | 21.2 | 16.7 | 0.79x | 0.79x |
| trsm_upper | 512×64 | 0.509 | 0.521 | 0.673 | 32.9 | 32.2 | 24.9 | 0.76x | 0.77x |

### 4 thread Float64

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | Julia GF/s | Zig GF/s | OpenBLAS GF/s | Julia/OpenBLAS | Zig/OpenBLAS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemm_nn | 128³ | 0.042 | 0.041 | 0.053 | 100.1 | 103.3 | 79.4 | 0.79x | 0.77x |
| gemm_nn | 256³ | 0.165 | 0.164 | 0.170 | 203.2 | 204.4 | 197.4 | 0.97x | 0.97x |
| gemm_nn | 512³ | 1.139 | 1.040 | 1.087 | 235.6 | 258.0 | 247.0 | 1.05x | 0.96x |
| gemm_nt | 512³ | 1.122 | 1.049 | 1.097 | 239.2 | 255.8 | 244.7 | 1.02x | 0.96x |
| gemm_tn | 512³ | 1.109 | 1.115 | 1.054 | 242.1 | 240.8 | 254.7 | 1.05x | 1.06x |
| gemm_tt | 512³ | 1.151 | 1.133 | 1.045 | 233.2 | 237.0 | 256.8 | 1.10x | 1.08x |
| symm_left_lower | 512³ | 1.118 | 1.050 | 1.054 | 240.1 | 255.6 | 254.7 | 1.06x | 1.00x |
| symm_right_upper | 512³ | 1.182 | 1.045 | 1.041 | 227.1 | 256.9 | 257.8 | 1.14x | 1.00x |
| syr2k_lower | 256×128 | 0.103 | 0.096 | 0.117 | 81.4 | 87.0 | 71.9 | 0.88x | 0.83x |
| syr2k_lower | 512×256 | 0.584 | 0.579 | 0.711 | 114.9 | 115.9 | 94.5 | 0.82x | 0.82x |
| syr2k_upper | 256×128 | 0.100 | 0.100 | 0.102 | 83.8 | 84.2 | 82.6 | 0.99x | 0.98x |
| syr2k_upper | 512×256 | 0.629 | 0.615 | 0.636 | 106.7 | 109.2 | 105.5 | 0.99x | 0.97x |
| syrk_lower | 256×128 | 0.067 | 0.065 | 0.090 | 126.0 | 129.5 | 93.0 | 0.74x | 0.72x |
| syrk_lower | 512×256 | 0.305 | 0.316 | 0.413 | 220.0 | 212.5 | 162.3 | 0.74x | 0.76x |
| syrk_lower_t | 256×128 | 0.068 | 0.065 | 0.079 | 122.6 | 129.5 | 106.7 | 0.87x | 0.82x |
| syrk_lower_t | 512×256 | 0.314 | 0.301 | 0.397 | 213.5 | 222.6 | 169.2 | 0.79x | 0.76x |
| syrk_upper | 256×128 | 0.068 | 0.064 | 0.094 | 122.8 | 130.3 | 89.3 | 0.73x | 0.69x |
| syrk_upper | 512×256 | 0.333 | 0.325 | 0.420 | 201.5 | 206.6 | 159.7 | 0.79x | 0.77x |
| syrk_upper_t | 256×128 | 0.068 | 0.067 | 0.091 | 122.6 | 125.0 | 92.1 | 0.75x | 0.74x |
| syrk_upper_t | 512×256 | 0.337 | 0.328 | 0.411 | 199.4 | 204.4 | 163.2 | 0.82x | 0.80x |
| trmm_left_lower | 512×64 | 0.129 | 0.124 | 0.127 | 129.9 | 135.7 | 131.9 | 1.02x | 0.97x |
| trmm_left_upper | 512×64 | 0.134 | 0.121 | 0.125 | 125.2 | 138.7 | 134.2 | 1.07x | 0.97x |
| trsm_lower | 512×64 | 0.126 | 0.128 | 0.132 | 133.6 | 131.3 | 127.5 | 0.95x | 0.97x |
| trsm_lower_t | 512×64 | 0.137 | 0.135 | 0.124 | 122.4 | 124.6 | 135.6 | 1.11x | 1.09x |
| trsm_lower_unit | 512×64 | 0.128 | 0.128 | 0.145 | 131.5 | 130.9 | 115.9 | 0.88x | 0.89x |
| trsm_right_lower | 512×64 | 0.033 | 0.021 | 0.058 | 63.6 | 98.5 | 36.0 | 0.57x | 0.37x |
| trsm_right_upper | 512×64 | 0.035 | 0.024 | 0.033 | 60.6 | 86.3 | 64.1 | 1.06x | 0.74x |
| trsm_upper | 512×64 | 0.134 | 0.129 | 0.136 | 125.6 | 129.9 | 123.5 | 0.98x | 0.95x |

### 4 thread Float32

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | Julia GF/s | Zig GF/s | OpenBLAS GF/s | Julia/OpenBLAS | Zig/OpenBLAS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemm_nn | 128³ | 0.024 | 0.030 | 0.043 | 173.3 | 141.2 | 98.0 | 0.57x | 0.69x |
| gemm_nn | 256³ | 0.087 | 0.087 | 0.102 | 383.5 | 386.1 | 329.9 | 0.86x | 0.85x |
| gemm_nn | 512³ | 0.566 | 0.525 | 0.578 | 473.9 | 510.9 | 464.7 | 0.98x | 0.91x |
| gemm_nt | 512³ | 0.558 | 0.525 | 0.543 | 481.3 | 511.3 | 494.4 | 1.03x | 0.97x |
| gemm_tn | 512³ | 0.567 | 0.523 | 0.534 | 473.3 | 513.5 | 502.7 | 1.06x | 0.98x |
| gemm_tt | 512³ | 0.580 | 0.521 | 0.540 | 463.2 | 514.9 | 497.4 | 1.07x | 0.97x |
| symm_left_lower | 512³ | 0.567 | 0.541 | 0.536 | 473.8 | 496.1 | 500.6 | 1.06x | 1.01x |
| symm_right_upper | 512³ | 0.569 | 0.541 | 0.592 | 471.9 | 496.1 | 453.7 | 0.96x | 0.91x |
| syr2k_lower | 256×128 | 0.063 | 0.054 | 0.067 | 133.6 | 155.9 | 125.0 | 0.94x | 0.80x |
| syr2k_lower | 512×256 | 0.312 | 0.314 | 0.344 | 215.0 | 213.9 | 195.1 | 0.91x | 0.91x |
| syr2k_upper | 256×128 | 0.059 | 0.056 | 0.066 | 142.7 | 150.1 | 127.7 | 0.89x | 0.85x |
| syr2k_upper | 512×256 | 0.311 | 0.296 | 0.348 | 215.6 | 226.6 | 192.7 | 0.89x | 0.85x |
| syrk_lower | 256×128 | 0.044 | 0.043 | 0.053 | 192.0 | 193.3 | 157.1 | 0.82x | 0.81x |
| syrk_lower | 512×256 | 0.167 | 0.158 | 0.246 | 402.6 | 426.1 | 272.2 | 0.68x | 0.64x |
| syrk_lower_t | 256×128 | 0.048 | 0.045 | 0.054 | 176.6 | 186.8 | 155.9 | 0.88x | 0.83x |
| syrk_lower_t | 512×256 | 0.175 | 0.157 | 0.242 | 383.9 | 426.9 | 276.9 | 0.72x | 0.65x |
| syrk_upper | 256×128 | 0.041 | 0.042 | 0.070 | 206.6 | 201.6 | 120.5 | 0.58x | 0.60x |
| syrk_upper | 512×256 | 0.164 | 0.157 | 0.260 | 409.5 | 428.0 | 258.1 | 0.63x | 0.60x |
| syrk_upper_t | 256×128 | 0.042 | 0.042 | 0.065 | 200.7 | 197.8 | 128.3 | 0.64x | 0.65x |
| syrk_upper_t | 512×256 | 0.170 | 0.154 | 0.259 | 393.8 | 434.4 | 259.5 | 0.66x | 0.60x |
| trmm_left_lower | 512×64 | 0.068 | 0.062 | 0.099 | 248.6 | 268.4 | 169.5 | 0.68x | 0.63x |
| trmm_left_upper | 512×64 | 0.079 | 0.063 | 0.100 | 213.7 | 266.7 | 167.6 | 0.78x | 0.63x |
| trsm_lower | 512×64 | 0.093 | 0.076 | 0.134 | 180.4 | 219.3 | 125.4 | 0.70x | 0.57x |
| trsm_lower_t | 512×64 | 0.095 | 0.081 | 0.093 | 177.2 | 206.9 | 179.8 | 1.02x | 0.87x |
| trsm_lower_unit | 512×64 | 0.085 | 0.076 | 0.098 | 198.5 | 221.9 | 171.0 | 0.86x | 0.77x |
| trsm_right_lower | 512×64 | 0.021 | 0.019 | 0.024 | 97.5 | 112.1 | 87.0 | 0.89x | 0.78x |
| trsm_right_upper | 512×64 | 0.018 | 0.019 | 0.023 | 119.8 | 110.4 | 92.0 | 0.77x | 0.83x |
| trsm_upper | 512×64 | 0.093 | 0.083 | 0.096 | 179.8 | 202.6 | 174.8 | 0.97x | 0.86x |

### 4 thread ComplexF64

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | Julia GF/s | Zig GF/s | OpenBLAS GF/s | Julia/OpenBLAS | Zig/OpenBLAS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemm_nc | 512³ | 4.097 | 4.101 | 3.825 | 65.5 | 65.5 | 70.2 | 1.07x | 1.07x |
| gemm_nn | 128³ | 0.095 | 0.092 | 0.107 | 44.2 | 45.5 | 39.3 | 0.89x | 0.86x |
| gemm_nn | 256³ | 0.559 | 0.546 | 0.523 | 60.0 | 61.5 | 64.2 | 1.07x | 1.04x |
| gemm_nn | 512³ | 3.969 | 4.012 | 3.864 | 67.6 | 66.9 | 69.5 | 1.03x | 1.04x |
| gemm_nt | 512³ | 4.046 | 4.038 | 3.842 | 66.4 | 66.5 | 69.9 | 1.05x | 1.05x |
| gemm_tn | 512³ | 4.085 | 3.961 | 3.890 | 65.7 | 67.8 | 69.0 | 1.05x | 1.02x |
| gemm_tt | 512³ | 4.168 | 4.138 | 3.880 | 64.4 | 64.9 | 69.2 | 1.07x | 1.07x |
| hemm_left_lower | 512³ | 4.100 | 3.970 | 3.873 | 65.5 | 67.6 | 69.3 | 1.06x | 1.02x |
| hemm_right_upper | 512³ | 4.123 | 3.869 | 3.853 | 65.1 | 69.4 | 69.7 | 1.07x | 1.00x |
| her2k_lower | 256×128 | 0.326 | 0.310 | 0.322 | 25.7 | 27.0 | 26.1 | 1.01x | 0.96x |
| her2k_lower | 512×256 | 2.102 | 2.091 | 2.127 | 31.9 | 32.1 | 31.5 | 0.99x | 0.98x |
| her2k_upper | 256×128 | 0.321 | 0.318 | 0.338 | 26.1 | 26.4 | 24.8 | 0.95x | 0.94x |
| her2k_upper | 512×256 | 2.192 | 2.184 | 2.263 | 30.6 | 30.7 | 29.7 | 0.97x | 0.96x |
| herk_lower | 256×128 | 0.176 | 0.171 | 0.241 | 47.8 | 49.1 | 34.8 | 0.73x | 0.71x |
| herk_lower | 512×256 | 1.092 | 1.106 | 1.141 | 61.5 | 60.7 | 58.8 | 0.96x | 0.97x |
| herk_lower_c | 256×128 | 0.183 | 0.174 | 0.231 | 45.7 | 48.3 | 36.3 | 0.79x | 0.75x |
| herk_lower_c | 512×256 | 1.078 | 1.089 | 1.134 | 62.3 | 61.6 | 59.2 | 0.95x | 0.96x |
| herk_upper | 256×128 | 0.185 | 0.175 | 0.247 | 45.3 | 48.0 | 34.0 | 0.75x | 0.71x |
| herk_upper | 512×256 | 1.064 | 1.128 | 1.263 | 63.1 | 59.5 | 53.1 | 0.84x | 0.89x |
| symm_left_lower | 512³ | 4.169 | 3.988 | 3.864 | 64.4 | 67.3 | 69.5 | 1.08x | 1.03x |
| symm_right_upper | 512³ | 4.075 | 4.049 | 3.848 | 65.9 | 66.3 | 69.8 | 1.06x | 1.05x |
| syr2k_lower | 256×128 | 0.315 | 0.309 | 0.325 | 26.7 | 27.2 | 25.8 | 0.97x | 0.95x |
| syr2k_lower | 512×256 | 2.066 | 2.086 | 2.121 | 32.5 | 32.2 | 31.6 | 0.97x | 0.98x |
| syr2k_upper | 256×128 | 0.316 | 0.318 | 0.333 | 26.5 | 26.4 | 25.2 | 0.95x | 0.95x |
| syr2k_upper | 512×256 | 2.143 | 2.145 | 2.287 | 31.3 | 31.3 | 29.3 | 0.94x | 0.94x |
| syrk_lower | 256×128 | 0.173 | 0.171 | 0.238 | 48.5 | 49.1 | 35.2 | 0.73x | 0.72x |
| syrk_lower | 512×256 | 1.054 | 1.089 | 1.139 | 63.7 | 61.6 | 58.9 | 0.93x | 0.96x |
| syrk_lower_t | 256×128 | 0.175 | 0.174 | 0.240 | 47.9 | 48.3 | 34.9 | 0.73x | 0.72x |
| syrk_lower_t | 512×256 | 1.082 | 1.040 | 1.147 | 62.0 | 64.5 | 58.5 | 0.94x | 0.91x |
| syrk_upper | 256×128 | 0.182 | 0.173 | 0.245 | 46.0 | 48.4 | 34.3 | 0.75x | 0.71x |
| syrk_upper | 512×256 | 1.038 | 1.135 | 1.232 | 64.6 | 59.1 | 54.5 | 0.84x | 0.92x |
| syrk_upper_t | 256×128 | 0.181 | 0.174 | 0.239 | 46.4 | 48.1 | 35.1 | 0.76x | 0.73x |
| syrk_upper_t | 512×256 | 1.095 | 1.173 | 1.240 | 61.3 | 57.2 | 54.1 | 0.88x | 0.95x |
| trmm_left_lower | 512×64 | 0.387 | 0.374 | 0.379 | 43.3 | 44.9 | 44.2 | 1.02x | 0.99x |
| trmm_left_upper | 512×64 | 0.356 | 0.372 | 0.401 | 47.1 | 45.1 | 41.8 | 0.89x | 0.93x |
| trsm_lower | 512×64 | 0.345 | 0.379 | 0.410 | 48.7 | 44.2 | 40.9 | 0.84x | 0.93x |
| trsm_lower_t | 512×64 | 0.375 | 0.374 | 0.439 | 44.7 | 44.8 | 38.2 | 0.85x | 0.85x |
| trsm_lower_unit | 512×64 | 0.342 | 0.362 | 0.424 | 49.0 | 46.3 | 39.6 | 0.81x | 0.85x |
| trsm_right_lower | 512×64 | 0.071 | 0.060 | 0.085 | 29.5 | 34.7 | 24.7 | 0.84x | 0.71x |
| trsm_right_upper | 512×64 | 0.064 | 0.053 | 0.077 | 32.9 | 39.7 | 27.3 | 0.83x | 0.69x |
| trsm_upper | 512×64 | 0.350 | 0.361 | 0.429 | 48.0 | 46.5 | 39.1 | 0.82x | 0.84x |

### 4 thread ComplexF32

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | Julia GF/s | Zig GF/s | OpenBLAS GF/s | Julia/OpenBLAS | Zig/OpenBLAS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemm_nc | 512³ | 2.130 | 2.145 | 2.082 | 126.0 | 125.2 | 128.9 | 1.02x | 1.03x |
| gemm_nn | 128³ | 0.057 | 0.064 | 0.069 | 74.0 | 65.8 | 60.4 | 0.82x | 0.92x |
| gemm_nn | 256³ | 0.290 | 0.289 | 0.274 | 115.8 | 116.0 | 122.3 | 1.06x | 1.05x |
| gemm_nn | 512³ | 2.052 | 2.102 | 1.958 | 130.8 | 127.7 | 137.1 | 1.05x | 1.07x |
| gemm_nt | 512³ | 2.060 | 2.120 | 1.916 | 130.3 | 126.6 | 140.1 | 1.08x | 1.11x |
| gemm_tn | 512³ | 2.072 | 2.077 | 1.932 | 129.5 | 129.3 | 138.9 | 1.07x | 1.07x |
| gemm_tt | 512³ | 2.029 | 2.094 | 1.994 | 132.3 | 128.2 | 134.7 | 1.02x | 1.05x |
| hemm_left_lower | 512³ | 2.135 | 2.113 | 1.880 | 125.7 | 127.1 | 142.8 | 1.14x | 1.12x |
| hemm_right_upper | 512³ | 2.048 | 2.126 | 1.969 | 131.0 | 126.3 | 136.4 | 1.04x | 1.08x |
| her2k_lower | 256×128 | 0.173 | 0.183 | 0.199 | 48.5 | 45.8 | 42.2 | 0.87x | 0.92x |
| her2k_lower | 512×256 | 1.046 | 1.154 | 1.149 | 64.2 | 58.1 | 58.4 | 0.91x | 1.00x |
| her2k_upper | 256×128 | 0.171 | 0.192 | 0.172 | 48.9 | 43.8 | 48.7 | 0.99x | 1.11x |
| her2k_upper | 512×256 | 1.097 | 1.199 | 1.106 | 61.2 | 56.0 | 60.7 | 0.99x | 1.08x |
| herk_lower | 256×128 | 0.105 | 0.105 | 0.125 | 79.5 | 79.9 | 66.9 | 0.84x | 0.84x |
| herk_lower | 512×256 | 0.556 | 0.593 | 0.821 | 120.8 | 113.1 | 81.7 | 0.68x | 0.72x |
| herk_lower_c | 256×128 | 0.103 | 0.105 | 0.127 | 81.1 | 80.1 | 66.3 | 0.82x | 0.83x |
| herk_lower_c | 512×256 | 0.560 | 0.593 | 0.782 | 119.8 | 113.1 | 85.8 | 0.72x | 0.76x |
| herk_upper | 256×128 | 0.104 | 0.111 | 0.141 | 80.8 | 75.8 | 59.6 | 0.74x | 0.79x |
| herk_upper | 512×256 | 0.549 | 0.622 | 0.804 | 122.2 | 107.9 | 83.5 | 0.68x | 0.77x |
| symm_left_lower | 512³ | 2.101 | 2.183 | 1.896 | 127.7 | 123.0 | 141.6 | 1.11x | 1.15x |
| symm_right_upper | 512³ | 2.054 | 2.128 | 1.976 | 130.7 | 126.1 | 135.9 | 1.04x | 1.08x |
| syr2k_lower | 256×128 | 0.181 | 0.182 | 0.204 | 46.3 | 46.1 | 41.1 | 0.89x | 0.89x |
| syr2k_lower | 512×256 | 1.089 | 1.155 | 1.140 | 61.6 | 58.1 | 58.9 | 0.96x | 1.01x |
| syr2k_upper | 256×128 | 0.173 | 0.191 | 0.164 | 48.5 | 43.8 | 51.0 | 1.05x | 1.16x |
| syr2k_upper | 512×256 | 1.084 | 1.195 | 1.121 | 61.9 | 56.1 | 59.9 | 0.97x | 1.07x |
| syrk_lower | 256×128 | 0.103 | 0.102 | 0.126 | 81.4 | 81.9 | 66.6 | 0.82x | 0.81x |
| syrk_lower | 512×256 | 0.547 | 0.588 | 0.815 | 122.7 | 114.1 | 82.3 | 0.67x | 0.72x |
| syrk_lower_t | 256×128 | 0.113 | 0.102 | 0.121 | 74.2 | 82.2 | 69.2 | 0.93x | 0.84x |
| syrk_lower_t | 512×256 | 0.555 | 0.590 | 0.788 | 120.9 | 113.8 | 85.2 | 0.70x | 0.75x |
| syrk_upper | 256×128 | 0.106 | 0.110 | 0.146 | 79.1 | 76.5 | 57.6 | 0.73x | 0.75x |
| syrk_upper | 512×256 | 0.552 | 0.620 | 0.792 | 121.6 | 108.3 | 84.8 | 0.70x | 0.78x |
| syrk_upper_t | 256×128 | 0.105 | 0.110 | 0.131 | 79.8 | 76.3 | 63.9 | 0.80x | 0.84x |
| syrk_upper_t | 512×256 | 0.565 | 0.615 | 0.767 | 118.9 | 109.2 | 87.5 | 0.74x | 0.80x |
| trmm_left_lower | 512×64 | 0.217 | 0.218 | 0.221 | 77.2 | 76.9 | 75.8 | 0.98x | 0.99x |
| trmm_left_upper | 512×64 | 0.213 | 0.215 | 0.276 | 78.6 | 78.0 | 60.8 | 0.77x | 0.78x |
| trsm_lower | 512×64 | 0.217 | 0.219 | 0.244 | 77.3 | 76.5 | 68.6 | 0.89x | 0.90x |
| trsm_lower_t | 512×64 | 0.249 | 0.223 | 0.223 | 67.5 | 75.3 | 75.2 | 1.11x | 1.00x |
| trsm_lower_unit | 512×64 | 0.216 | 0.219 | 0.239 | 77.6 | 76.6 | 70.2 | 0.90x | 0.92x |
| trsm_right_lower | 512×64 | 0.048 | 0.042 | 0.054 | 44.1 | 50.3 | 38.7 | 0.88x | 0.77x |
| trsm_right_upper | 512×64 | 0.044 | 0.038 | 0.064 | 47.2 | 54.5 | 32.9 | 0.70x | 0.60x |
| trsm_upper | 512×64 | 0.218 | 0.222 | 0.368 | 77.0 | 75.7 | 45.6 | 0.59x | 0.60x |

### 8 thread Float64

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | Julia GF/s | Zig GF/s | OpenBLAS GF/s | Julia/OpenBLAS | Zig/OpenBLAS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemm_nn | 128³ | 0.051 | 0.065 | 0.079 | 81.4 | 64.8 | 52.9 | 0.65x | 0.82x |
| gemm_nn | 256³ | 0.130 | 0.143 | 0.196 | 258.9 | 234.0 | 170.9 | 0.66x | 0.73x |
| gemm_nn | 512³ | 0.649 | 0.667 | 0.838 | 413.4 | 402.7 | 320.2 | 0.77x | 0.80x |
| gemm_nt | 512³ | 0.697 | 0.673 | 0.669 | 385.1 | 399.0 | 401.3 | 1.04x | 1.01x |
| gemm_tn | 512³ | 0.654 | 0.672 | 0.648 | 410.6 | 399.2 | 414.1 | 1.01x | 1.04x |
| gemm_tt | 512³ | 0.677 | 0.667 | 0.745 | 396.4 | 402.3 | 360.3 | 0.91x | 0.90x |
| symm_left_lower | 512³ | 0.676 | 0.676 | 0.873 | 397.3 | 397.0 | 307.6 | 0.77x | 0.77x |
| symm_right_upper | 512³ | 0.647 | 0.697 | 0.814 | 415.0 | 385.0 | 329.7 | 0.79x | 0.86x |
| syr2k_lower | 256×128 | 0.087 | 0.078 | 0.149 | 96.4 | 107.5 | 56.5 | 0.59x | 0.52x |
| syr2k_lower | 512×256 | 0.394 | 0.384 | 0.483 | 170.4 | 174.7 | 139.0 | 0.82x | 0.80x |
| syr2k_upper | 256×128 | 0.085 | 0.081 | 0.128 | 99.0 | 103.4 | 65.6 | 0.66x | 0.63x |
| syr2k_upper | 512×256 | 0.413 | 0.383 | 0.728 | 162.4 | 175.4 | 92.1 | 0.57x | 0.53x |
| syrk_lower | 256×128 | 0.067 | 0.079 | 0.102 | 124.6 | 106.9 | 82.3 | 0.66x | 0.77x |
| syrk_lower | 512×256 | 0.210 | 0.223 | 0.303 | 319.9 | 301.2 | 221.6 | 0.69x | 0.74x |
| syrk_lower_t | 256×128 | 0.062 | 0.078 | 0.083 | 134.6 | 107.0 | 100.8 | 0.75x | 0.94x |
| syrk_lower_t | 512×256 | 0.206 | 0.228 | 0.258 | 325.9 | 294.6 | 259.8 | 0.80x | 0.88x |
| syrk_upper | 256×128 | 0.061 | 0.079 | 0.095 | 136.4 | 105.9 | 88.3 | 0.65x | 0.83x |
| syrk_upper | 512×256 | 0.221 | 0.226 | 0.299 | 303.7 | 296.8 | 224.5 | 0.74x | 0.76x |
| syrk_upper_t | 256×128 | 0.064 | 0.076 | 0.095 | 131.5 | 110.4 | 88.6 | 0.67x | 0.80x |
| syrk_upper_t | 512×256 | 0.220 | 0.230 | 0.261 | 305.6 | 291.3 | 256.7 | 0.84x | 0.88x |
| trmm_left_lower | 512×64 | 0.157 | 0.104 | 0.179 | 106.8 | 161.2 | 93.5 | 0.88x | 0.58x |
| trmm_left_upper | 512×64 | 0.104 | 0.095 | 0.170 | 161.5 | 175.9 | 98.5 | 0.61x | 0.56x |
| trsm_lower | 512×64 | 0.112 | 0.112 | 0.177 | 149.9 | 150.3 | 94.6 | 0.63x | 0.63x |
| trsm_lower_t | 512×64 | 0.118 | 0.115 | 0.159 | 142.5 | 146.4 | 105.7 | 0.74x | 0.72x |
| trsm_lower_unit | 512×64 | 0.110 | 0.108 | 0.174 | 152.4 | 155.8 | 96.5 | 0.63x | 0.62x |
| trsm_right_lower | 512×64 | 0.025 | 0.030 | 0.055 | 85.3 | 69.9 | 38.1 | 0.45x | 0.54x |
| trsm_right_upper | 512×64 | 0.024 | 0.033 | 0.043 | 87.4 | 63.7 | 48.9 | 0.56x | 0.77x |
| trsm_upper | 512×64 | 0.116 | 0.118 | 0.174 | 145.1 | 141.8 | 96.4 | 0.66x | 0.68x |

### 8 thread Float32

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | Julia GF/s | Zig GF/s | OpenBLAS GF/s | Julia/OpenBLAS | Zig/OpenBLAS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemm_nn | 128³ | 0.021 | 0.054 | 0.068 | 197.8 | 78.3 | 62.0 | 0.31x | 0.79x |
| gemm_nn | 256³ | 0.102 | 0.096 | 0.125 | 328.3 | 348.4 | 268.9 | 0.82x | 0.77x |
| gemm_nn | 512³ | 0.395 | 0.378 | 0.478 | 680.1 | 709.6 | 561.9 | 0.83x | 0.79x |
| gemm_nt | 512³ | 0.349 | 0.366 | 0.506 | 768.5 | 734.0 | 530.2 | 0.69x | 0.72x |
| gemm_tn | 512³ | 0.352 | 0.372 | 0.500 | 761.5 | 721.6 | 537.3 | 0.71x | 0.74x |
| gemm_tt | 512³ | 0.348 | 0.378 | 0.512 | 771.6 | 710.3 | 524.7 | 0.68x | 0.74x |
| symm_left_lower | 512³ | 0.374 | 0.390 | 0.491 | 718.5 | 688.1 | 546.7 | 0.76x | 0.79x |
| symm_right_upper | 512³ | 0.394 | 0.384 | 0.484 | 681.7 | 699.1 | 554.7 | 0.81x | 0.79x |
| syr2k_lower | 256×128 | 0.061 | 0.049 | 0.089 | 137.7 | 170.8 | 93.9 | 0.68x | 0.55x |
| syr2k_lower | 512×256 | 0.221 | 0.217 | 0.411 | 303.9 | 308.5 | 163.4 | 0.54x | 0.53x |
| syr2k_upper | 256×128 | 0.056 | 0.048 | 0.086 | 150.6 | 174.8 | 97.8 | 0.65x | 0.56x |
| syr2k_upper | 512×256 | 0.218 | 0.189 | 0.422 | 308.1 | 354.7 | 158.8 | 0.52x | 0.45x |
| syrk_lower | 256×128 | 0.042 | 0.062 | 0.071 | 200.7 | 134.2 | 117.8 | 0.59x | 0.88x |
| syrk_lower | 512×256 | 0.115 | 0.134 | 0.179 | 585.6 | 500.1 | 374.5 | 0.64x | 0.75x |
| syrk_lower_t | 256×128 | 0.045 | 0.065 | 0.075 | 187.7 | 128.7 | 111.3 | 0.59x | 0.86x |
| syrk_lower_t | 512×256 | 0.117 | 0.128 | 0.205 | 574.1 | 523.5 | 327.7 | 0.57x | 0.63x |
| syrk_upper | 256×128 | 0.046 | 0.065 | 0.080 | 180.4 | 129.3 | 104.6 | 0.58x | 0.81x |
| syrk_upper | 512×256 | 0.120 | 0.132 | 0.193 | 557.8 | 506.9 | 347.2 | 0.62x | 0.68x |
| syrk_upper_t | 256×128 | 0.043 | 0.060 | 0.073 | 194.2 | 139.1 | 114.1 | 0.59x | 0.82x |
| syrk_upper_t | 512×256 | 0.118 | 0.133 | 0.195 | 566.8 | 503.1 | 345.0 | 0.61x | 0.69x |
| trmm_left_lower | 512×64 | 0.077 | 0.074 | 0.163 | 216.5 | 226.1 | 103.1 | 0.48x | 0.46x |
| trmm_left_upper | 512×64 | 0.078 | 0.080 | 0.148 | 215.6 | 210.2 | 113.6 | 0.53x | 0.54x |
| trsm_lower | 512×64 | 0.086 | 0.090 | 0.157 | 194.6 | 187.0 | 106.7 | 0.55x | 0.57x |
| trsm_lower_t | 512×64 | 0.104 | 0.101 | 0.155 | 160.5 | 166.3 | 108.5 | 0.68x | 0.65x |
| trsm_lower_unit | 512×64 | 0.089 | 0.092 | 0.154 | 188.3 | 181.8 | 108.9 | 0.58x | 0.60x |
| trsm_right_lower | 512×64 | 0.017 | 0.029 | 0.029 | 123.4 | 71.8 | 72.6 | 0.59x | 1.01x |
| trsm_right_upper | 512×64 | 0.016 | 0.031 | 0.034 | 132.7 | 68.3 | 62.0 | 0.47x | 0.91x |
| trsm_upper | 512×64 | 0.098 | 0.106 | 0.154 | 171.9 | 158.7 | 109.1 | 0.63x | 0.69x |

### 8 thread ComplexF64

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | Julia GF/s | Zig GF/s | OpenBLAS GF/s | Julia/OpenBLAS | Zig/OpenBLAS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemm_nc | 512³ | 2.241 | 2.236 | 2.144 | 119.8 | 120.0 | 125.2 | 1.05x | 1.04x |
| gemm_nn | 128³ | 0.096 | 0.100 | 0.107 | 43.7 | 42.2 | 39.1 | 0.89x | 0.93x |
| gemm_nn | 256³ | 0.321 | 0.337 | 0.392 | 104.4 | 99.7 | 85.6 | 0.82x | 0.86x |
| gemm_nn | 512³ | 2.247 | 2.179 | 2.153 | 119.5 | 123.2 | 124.7 | 1.04x | 1.01x |
| gemm_nt | 512³ | 2.170 | 2.130 | 2.113 | 123.7 | 126.0 | 127.1 | 1.03x | 1.01x |
| gemm_tn | 512³ | 2.222 | 2.155 | 2.050 | 120.8 | 124.6 | 130.9 | 1.08x | 1.05x |
| gemm_tt | 512³ | 2.208 | 2.167 | 2.203 | 121.6 | 123.9 | 121.9 | 1.00x | 0.98x |
| hemm_left_lower | 512³ | 2.237 | 2.191 | 2.127 | 120.0 | 122.5 | 126.2 | 1.05x | 1.03x |
| hemm_right_upper | 512³ | 2.311 | 2.152 | 2.287 | 116.1 | 124.8 | 117.4 | 1.01x | 0.94x |
| her2k_lower | 256×128 | 0.225 | 0.218 | 0.372 | 37.2 | 38.5 | 22.5 | 0.61x | 0.59x |
| her2k_lower | 512×256 | 1.121 | 1.317 | 1.318 | 59.9 | 50.9 | 50.9 | 0.85x | 1.00x |
| her2k_upper | 256×128 | 0.215 | 0.204 | 0.388 | 39.0 | 41.1 | 21.6 | 0.55x | 0.53x |
| her2k_upper | 512×256 | 1.122 | 1.315 | 1.403 | 59.8 | 51.0 | 47.8 | 0.80x | 0.94x |
| herk_lower | 256×128 | 0.119 | 0.133 | 0.190 | 70.7 | 63.2 | 44.2 | 0.63x | 0.70x |
| herk_lower | 512×256 | 0.585 | 0.703 | 0.783 | 114.7 | 95.5 | 85.8 | 0.75x | 0.90x |
| herk_lower_c | 256×128 | 0.124 | 0.136 | 0.182 | 67.4 | 61.7 | 46.2 | 0.68x | 0.75x |
| herk_lower_c | 512×256 | 0.602 | 0.711 | 0.793 | 111.5 | 94.4 | 84.7 | 0.76x | 0.90x |
| herk_upper | 256×128 | 0.141 | 0.140 | 0.181 | 59.4 | 60.0 | 46.4 | 0.78x | 0.77x |
| herk_upper | 512×256 | 0.582 | 0.726 | 0.924 | 115.4 | 92.4 | 72.6 | 0.63x | 0.79x |
| symm_left_lower | 512³ | 2.151 | 2.169 | 2.166 | 124.8 | 123.8 | 123.9 | 0.99x | 1.00x |
| symm_right_upper | 512³ | 2.220 | 2.158 | 2.145 | 120.9 | 124.4 | 125.2 | 1.03x | 1.01x |
| syr2k_lower | 256×128 | 0.214 | 0.217 | 0.375 | 39.3 | 38.7 | 22.4 | 0.57x | 0.58x |
| syr2k_lower | 512×256 | 1.123 | 1.298 | 1.266 | 59.8 | 51.7 | 53.0 | 0.89x | 1.02x |
| syr2k_upper | 256×128 | 0.215 | 0.204 | 0.378 | 39.1 | 41.2 | 22.2 | 0.57x | 0.54x |
| syr2k_upper | 512×256 | 1.117 | 1.323 | 1.447 | 60.1 | 50.7 | 46.4 | 0.77x | 0.91x |
| syrk_lower | 256×128 | 0.127 | 0.141 | 0.152 | 66.3 | 59.5 | 55.2 | 0.83x | 0.93x |
| syrk_lower | 512×256 | 0.579 | 0.690 | 0.806 | 115.9 | 97.3 | 83.3 | 0.72x | 0.86x |
| syrk_lower_t | 256×128 | 0.121 | 0.133 | 0.185 | 69.4 | 63.1 | 45.4 | 0.65x | 0.72x |
| syrk_lower_t | 512×256 | 0.604 | 0.694 | 0.775 | 111.2 | 96.7 | 86.6 | 0.78x | 0.90x |
| syrk_upper | 256×128 | 0.122 | 0.129 | 0.195 | 68.8 | 64.8 | 43.0 | 0.62x | 0.66x |
| syrk_upper | 512×256 | 0.580 | 0.737 | 0.883 | 115.7 | 91.0 | 76.0 | 0.66x | 0.83x |
| syrk_upper_t | 256×128 | 0.121 | 0.130 | 0.188 | 69.3 | 64.8 | 44.7 | 0.65x | 0.69x |
| syrk_upper_t | 512×256 | 0.600 | 0.743 | 0.901 | 111.8 | 90.3 | 74.4 | 0.67x | 0.82x |
| trmm_left_lower | 512×64 | 0.275 | 0.263 | 0.482 | 61.0 | 63.9 | 34.8 | 0.57x | 0.54x |
| trmm_left_upper | 512×64 | 0.269 | 0.259 | 0.519 | 62.5 | 64.9 | 32.3 | 0.52x | 0.50x |
| trsm_lower | 512×64 | 0.236 | 0.259 | 0.521 | 71.0 | 64.8 | 32.2 | 0.45x | 0.50x |
| trsm_lower_t | 512×64 | 0.288 | 0.273 | 0.512 | 58.2 | 61.5 | 32.7 | 0.56x | 0.53x |
| trsm_lower_unit | 512×64 | 0.234 | 0.258 | 0.511 | 71.6 | 65.1 | 32.8 | 0.46x | 0.50x |
| trsm_right_lower | 512×64 | 0.055 | 0.053 | 0.089 | 38.3 | 39.6 | 23.7 | 0.62x | 0.60x |
| trsm_right_upper | 512×64 | 0.054 | 0.046 | 0.089 | 39.1 | 45.9 | 23.6 | 0.60x | 0.51x |
| trsm_upper | 512×64 | 0.263 | 0.258 | 0.488 | 63.8 | 65.1 | 34.3 | 0.54x | 0.53x |

### 8 thread ComplexF32

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | Julia GF/s | Zig GF/s | OpenBLAS GF/s | Julia/OpenBLAS | Zig/OpenBLAS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemm_nc | 512³ | 1.134 | 1.155 | 1.324 | 236.7 | 232.5 | 202.7 | 0.86x | 0.87x |
| gemm_nn | 128³ | 0.059 | 0.073 | 0.117 | 70.6 | 57.8 | 35.8 | 0.51x | 0.62x |
| gemm_nn | 256³ | 0.177 | 0.213 | 0.274 | 189.5 | 157.8 | 122.3 | 0.65x | 0.78x |
| gemm_nn | 512³ | 1.218 | 1.151 | 1.327 | 220.4 | 233.2 | 202.3 | 0.92x | 0.87x |
| gemm_nt | 512³ | 1.157 | 1.137 | 1.156 | 232.0 | 236.2 | 232.3 | 1.00x | 0.98x |
| gemm_tn | 512³ | 1.129 | 1.163 | 1.432 | 237.7 | 230.8 | 187.5 | 0.79x | 0.81x |
| gemm_tt | 512³ | 1.146 | 1.157 | 1.259 | 234.3 | 232.1 | 213.2 | 0.91x | 0.92x |
| hemm_left_lower | 512³ | 1.170 | 1.161 | 1.304 | 229.4 | 231.2 | 205.8 | 0.90x | 0.89x |
| hemm_right_upper | 512³ | 1.133 | 1.156 | 1.511 | 237.0 | 232.2 | 177.7 | 0.75x | 0.77x |
| her2k_lower | 256×128 | 0.122 | 0.114 | 0.239 | 68.9 | 73.8 | 35.0 | 0.51x | 0.47x |
| her2k_lower | 512×256 | 0.611 | 0.767 | 0.782 | 109.9 | 87.4 | 85.8 | 0.78x | 0.98x |
| her2k_upper | 256×128 | 0.127 | 0.123 | 0.216 | 66.3 | 68.1 | 38.8 | 0.59x | 0.57x |
| her2k_upper | 512×256 | 0.618 | 0.692 | 1.009 | 108.5 | 96.9 | 66.5 | 0.61x | 0.69x |
| herk_lower | 256×128 | 0.085 | 0.098 | 0.128 | 98.7 | 85.5 | 65.4 | 0.66x | 0.77x |
| herk_lower | 512×256 | 0.325 | 0.399 | 0.480 | 206.2 | 168.2 | 139.8 | 0.68x | 0.83x |
| herk_lower_c | 256×128 | 0.082 | 0.100 | 0.128 | 102.4 | 83.6 | 65.4 | 0.64x | 0.78x |
| herk_lower_c | 512×256 | 0.330 | 0.393 | 0.463 | 203.4 | 171.0 | 144.8 | 0.71x | 0.85x |
| herk_upper | 256×128 | 0.080 | 0.099 | 0.128 | 104.5 | 84.4 | 65.5 | 0.63x | 0.78x |
| herk_upper | 512×256 | 0.329 | 0.371 | 0.638 | 204.0 | 180.8 | 105.2 | 0.52x | 0.58x |
| symm_left_lower | 512³ | 1.207 | 1.159 | 1.231 | 222.4 | 231.6 | 218.1 | 0.98x | 0.94x |
| symm_right_upper | 512³ | 1.153 | 1.162 | 1.292 | 232.8 | 231.1 | 207.8 | 0.89x | 0.90x |
| syr2k_lower | 256×128 | 0.126 | 0.112 | 0.242 | 66.7 | 74.7 | 34.6 | 0.52x | 0.46x |
| syr2k_lower | 512×256 | 0.626 | 0.763 | 0.885 | 107.2 | 87.9 | 75.8 | 0.71x | 0.86x |
| syr2k_upper | 256×128 | 0.117 | 0.122 | 0.216 | 71.4 | 68.6 | 38.8 | 0.54x | 0.57x |
| syr2k_upper | 512×256 | 0.613 | 0.699 | 1.112 | 109.5 | 96.1 | 60.3 | 0.55x | 0.63x |
| syrk_lower | 256×128 | 0.080 | 0.095 | 0.117 | 104.7 | 88.3 | 71.9 | 0.69x | 0.81x |
| syrk_lower | 512×256 | 0.339 | 0.391 | 0.518 | 198.2 | 171.6 | 129.4 | 0.65x | 0.75x |
| syrk_lower_t | 256×128 | 0.084 | 0.095 | 0.111 | 100.1 | 88.6 | 75.5 | 0.75x | 0.85x |
| syrk_lower_t | 512×256 | 0.328 | 0.398 | 0.450 | 204.9 | 168.8 | 149.1 | 0.73x | 0.88x |
| syrk_upper | 256×128 | 0.085 | 0.100 | 0.126 | 98.2 | 84.3 | 66.6 | 0.68x | 0.79x |
| syrk_upper | 512×256 | 0.319 | 0.370 | 0.559 | 210.5 | 181.5 | 120.1 | 0.57x | 0.66x |
| syrk_upper_t | 256×128 | 0.082 | 0.097 | 0.135 | 102.8 | 86.2 | 62.0 | 0.60x | 0.72x |
| syrk_upper_t | 512×256 | 0.318 | 0.371 | 0.583 | 210.9 | 180.8 | 115.1 | 0.55x | 0.64x |
| trmm_left_lower | 512×64 | 0.164 | 0.190 | 0.262 | 102.6 | 88.3 | 64.0 | 0.62x | 0.72x |
| trmm_left_upper | 512×64 | 0.162 | 0.185 | 0.282 | 103.6 | 90.6 | 59.4 | 0.57x | 0.66x |
| trsm_lower | 512×64 | 0.159 | 0.195 | 0.330 | 105.3 | 86.2 | 50.8 | 0.48x | 0.59x |
| trsm_lower_t | 512×64 | 0.183 | 0.207 | 0.268 | 91.7 | 80.9 | 62.7 | 0.68x | 0.78x |
| trsm_lower_unit | 512×64 | 0.150 | 0.193 | 0.311 | 111.8 | 86.9 | 53.9 | 0.48x | 0.62x |
| trsm_right_lower | 512×64 | 0.048 | 0.041 | 0.065 | 44.0 | 51.5 | 32.5 | 0.74x | 0.63x |
| trsm_right_upper | 512×64 | 0.051 | 0.042 | 0.066 | 41.2 | 50.1 | 31.9 | 0.77x | 0.64x |
| trsm_upper | 512×64 | 0.156 | 0.202 | 0.321 | 107.7 | 83.1 | 52.2 | 0.49x | 0.63x |

### Sugar API overhead

Low-level equivalent vs sugar API at the benchmarked sizes (ratio is sugar/low-level; values near 1.00x mean no measurable overhead).

| Kernel | Size | Type | Threads | Julia low ms | Julia sugar ms | Julia ratio | Zig low ms | Zig sugar ms | Zig ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemm_nn | 128³ | Float64 | 1 | 0.061 | 0.061 | 0.99x | 0.060 | 0.060 | 1.00x |
| gemm_nn | 256³ | Float64 | 1 | 0.476 | 0.485 | 1.02x | 0.480 | 0.477 | 0.99x |
| gemm_nn | 512³ | Float64 | 1 | 3.644 | 3.725 | 1.02x | 3.641 | 3.602 | 0.99x |
| gemm_nt | 512³ | Float64 | 1 | 3.742 | 3.719 | 0.99x | 3.665 | 3.655 | 1.00x |
| syrk_lower | 256×128 | Float64 | 1 | 0.135 | 0.132 | 0.98x | 0.132 | 0.132 | 1.00x |
| syrk_lower | 512×256 | Float64 | 1 | 1.028 | 1.030 | 1.00x | 0.985 | 0.980 | 0.99x |
| syrk_lower_t | 256×128 | Float64 | 1 | 0.135 | 0.132 | 0.98x | 0.131 | 0.131 | 1.00x |
| syrk_lower_t | 512×256 | Float64 | 1 | 1.017 | 1.005 | 0.99x | 0.986 | 0.983 | 1.00x |
| syrk_upper | 256×128 | Float64 | 1 | 0.129 | 0.129 | 1.00x | 0.136 | 0.137 | 1.00x |
| syrk_upper | 512×256 | Float64 | 1 | 1.025 | 1.029 | 1.00x | 0.979 | 0.976 | 1.00x |
| syrk_upper_t | 256×128 | Float64 | 1 | 0.131 | 0.129 | 0.98x | 0.136 | 0.136 | 1.00x |
| syrk_upper_t | 512×256 | Float64 | 1 | 1.013 | 0.996 | 0.98x | 1.009 | 1.014 | 1.01x |
| trsm_lower | 512×64 | Float64 | 1 | 0.273 | 0.277 | 1.01x | 0.280 | 0.280 | 1.00x |
| trsm_lower_t | 512×64 | Float64 | 1 | 0.334 | 0.340 | 1.02x | 0.289 | 0.289 | 1.00x |
| trsm_lower_unit | 512×64 | Float64 | 1 | 0.279 | 0.280 | 1.00x | 0.273 | 0.274 | 1.00x |
| trsm_right_lower | 512×64 | Float64 | 1 | 0.056 | 0.056 | 1.00x | 0.046 | 0.046 | 1.00x |
| trsm_right_upper | 512×64 | Float64 | 1 | 0.057 | 0.057 | 1.01x | 0.045 | 0.045 | 1.00x |
| trsm_upper | 512×64 | Float64 | 1 | 0.285 | 0.290 | 1.02x | 0.280 | 0.281 | 1.00x |
| gemm_nn | 128³ | Float32 | 1 | 0.031 | 0.030 | 0.99x | 0.030 | 0.031 | 1.01x |
| gemm_nn | 256³ | Float32 | 1 | 0.228 | 0.230 | 1.01x | 0.229 | 0.229 | 1.00x |
| gemm_nn | 512³ | Float32 | 1 | 1.873 | 1.839 | 0.98x | 1.829 | 1.831 | 1.00x |
| gemm_nt | 512³ | Float32 | 1 | 1.853 | 1.857 | 1.00x | 1.792 | 1.784 | 1.00x |
| syrk_lower | 256×128 | Float32 | 1 | 0.069 | 0.068 | 0.99x | 0.070 | 0.071 | 1.01x |
| syrk_lower | 512×256 | Float32 | 1 | 0.502 | 0.503 | 1.00x | 0.504 | 0.504 | 1.00x |
| syrk_lower_t | 256×128 | Float32 | 1 | 0.067 | 0.067 | 0.99x | 0.073 | 0.073 | 1.00x |
| syrk_lower_t | 512×256 | Float32 | 1 | 0.493 | 0.496 | 1.01x | 0.521 | 0.520 | 1.00x |
| syrk_upper | 256×128 | Float32 | 1 | 0.069 | 0.069 | 1.00x | 0.070 | 0.070 | 1.00x |
| syrk_upper | 512×256 | Float32 | 1 | 0.506 | 0.518 | 1.02x | 0.503 | 0.503 | 1.00x |
| syrk_upper_t | 256×128 | Float32 | 1 | 0.068 | 0.068 | 0.99x | 0.073 | 0.073 | 1.00x |
| syrk_upper_t | 512×256 | Float32 | 1 | 0.502 | 0.503 | 1.00x | 0.513 | 0.513 | 1.00x |
| trsm_lower | 512×64 | Float32 | 1 | 0.139 | 0.144 | 1.04x | 0.137 | 0.137 | 1.00x |
| trsm_lower_t | 512×64 | Float32 | 1 | 0.157 | 0.160 | 1.02x | 0.135 | 0.135 | 1.00x |
| trsm_lower_unit | 512×64 | Float32 | 1 | 0.156 | 0.160 | 1.03x | 0.136 | 0.135 | 1.00x |
| trsm_right_lower | 512×64 | Float32 | 1 | 0.027 | 0.030 | 1.10x | 0.025 | 0.025 | 1.00x |
| trsm_right_upper | 512×64 | Float32 | 1 | 0.026 | 0.026 | 1.00x | 0.025 | 0.025 | 1.00x |
| trsm_upper | 512×64 | Float32 | 1 | 0.142 | 0.143 | 1.01x | 0.138 | 0.137 | 1.00x |
| gemm_nn | 128³ | ComplexF64 | 1 | 0.238 | 0.243 | 1.02x | 0.234 | 0.233 | 1.00x |
| gemm_nn | 256³ | ComplexF64 | 1 | 1.822 | 1.788 | 0.98x | 1.853 | 1.845 | 1.00x |
| gemm_nn | 512³ | ComplexF64 | 1 | 14.652 | 14.518 | 0.99x | 14.420 | 14.374 | 1.00x |
| gemm_nt | 512³ | ComplexF64 | 1 | 14.886 | 14.677 | 0.99x | 14.306 | 14.274 | 1.00x |
| syrk_lower | 256×128 | ComplexF64 | 1 | 0.515 | 0.513 | 1.00x | 0.499 | 0.489 | 0.98x |
| syrk_lower | 512×256 | ComplexF64 | 1 | 3.760 | 3.781 | 1.01x | 3.679 | 3.678 | 1.00x |
| syrk_lower_t | 256×128 | ComplexF64 | 1 | 0.493 | 0.510 | 1.03x | 0.491 | 0.490 | 1.00x |
| syrk_lower_t | 512×256 | ComplexF64 | 1 | 3.767 | 3.710 | 0.98x | 3.708 | 3.700 | 1.00x |
| syrk_upper | 256×128 | ComplexF64 | 1 | 0.503 | 0.501 | 1.00x | 0.502 | 0.502 | 1.00x |
| syrk_upper | 512×256 | ComplexF64 | 1 | 3.745 | 3.711 | 0.99x | 3.719 | 3.711 | 1.00x |
| syrk_upper_t | 256×128 | ComplexF64 | 1 | 0.510 | 0.500 | 0.98x | 0.502 | 0.501 | 1.00x |
| syrk_upper_t | 512×256 | ComplexF64 | 1 | 3.778 | 3.592 | 0.95x | 3.730 | 3.734 | 1.00x |
| trsm_lower | 512×64 | ComplexF64 | 1 | 1.065 | 1.047 | 0.98x | 1.000 | 0.998 | 1.00x |
| trsm_lower_t | 512×64 | ComplexF64 | 1 | 1.100 | 1.087 | 0.99x | 1.026 | 1.027 | 1.00x |
| trsm_lower_unit | 512×64 | ComplexF64 | 1 | 1.049 | 1.041 | 0.99x | 1.014 | 1.013 | 1.00x |
| trsm_right_lower | 512×64 | ComplexF64 | 1 | 0.157 | 0.155 | 0.98x | 0.179 | 0.179 | 1.00x |
| trsm_right_upper | 512×64 | ComplexF64 | 1 | 0.144 | 0.145 | 1.01x | 0.156 | 0.155 | 1.00x |
| trsm_upper | 512×64 | ComplexF64 | 1 | 1.069 | 1.092 | 1.02x | 1.000 | 1.002 | 1.00x |
| gemm_nn | 128³ | ComplexF32 | 1 | 0.115 | 0.119 | 1.04x | 0.122 | 0.122 | 1.00x |
| gemm_nn | 256³ | ComplexF32 | 1 | 0.884 | 0.901 | 1.02x | 0.901 | 0.900 | 1.00x |
| gemm_nn | 512³ | ComplexF32 | 1 | 6.989 | 7.019 | 1.00x | 7.210 | 7.083 | 0.98x |
| gemm_nt | 512³ | ComplexF32 | 1 | 7.055 | 7.147 | 1.01x | 7.098 | 7.080 | 1.00x |
| syrk_lower | 256×128 | ComplexF32 | 1 | 0.259 | 0.259 | 1.00x | 0.256 | 0.257 | 1.00x |
| syrk_lower | 512×256 | ComplexF32 | 1 | 1.895 | 1.930 | 1.02x | 1.882 | 1.877 | 1.00x |
| syrk_lower_t | 256×128 | ComplexF32 | 1 | 0.255 | 0.255 | 1.00x | 0.257 | 0.257 | 1.00x |
| syrk_lower_t | 512×256 | ComplexF32 | 1 | 1.873 | 1.856 | 0.99x | 1.914 | 1.928 | 1.01x |
| syrk_upper | 256×128 | ComplexF32 | 1 | 0.252 | 0.259 | 1.03x | 0.266 | 0.266 | 1.00x |
| syrk_upper | 512×256 | ComplexF32 | 1 | 1.892 | 1.927 | 1.02x | 1.933 | 1.934 | 1.00x |
| syrk_upper_t | 256×128 | ComplexF32 | 1 | 0.254 | 0.255 | 1.01x | 0.266 | 0.266 | 1.00x |
| syrk_upper_t | 512×256 | ComplexF32 | 1 | 1.891 | 1.872 | 0.99x | 1.985 | 1.947 | 0.98x |
| trsm_lower | 512×64 | ComplexF32 | 1 | 0.563 | 0.563 | 1.00x | 0.522 | 0.511 | 0.98x |
| trsm_lower_t | 512×64 | ComplexF32 | 1 | 0.587 | 0.602 | 1.03x | 0.515 | 0.515 | 1.00x |
| trsm_lower_unit | 512×64 | ComplexF32 | 1 | 0.593 | 0.584 | 0.98x | 0.510 | 0.511 | 1.00x |
| trsm_right_lower | 512×64 | ComplexF32 | 1 | 0.074 | 0.076 | 1.03x | 0.111 | 0.111 | 1.00x |
| trsm_right_upper | 512×64 | ComplexF32 | 1 | 0.072 | 0.072 | 0.99x | 0.099 | 0.099 | 1.00x |
| trsm_upper | 512×64 | ComplexF32 | 1 | 0.585 | 0.575 | 0.98x | 0.521 | 0.522 | 1.00x |
| gemm_nn | 128³ | Float64 | 4 | 0.036 | 0.042 | 1.15x | 0.041 | 0.041 | 1.00x |
| gemm_nn | 256³ | Float64 | 4 | 0.164 | 0.164 | 1.00x | 0.164 | 0.162 | 0.98x |
| gemm_nn | 512³ | Float64 | 4 | 1.070 | 1.102 | 1.03x | 1.040 | 1.040 | 1.00x |
| gemm_nt | 512³ | Float64 | 4 | 1.112 | 1.105 | 0.99x | 1.049 | 1.078 | 1.03x |
| syrk_lower | 256×128 | Float64 | 4 | 0.066 | 0.066 | 1.00x | 0.065 | 0.065 | 1.00x |
| syrk_lower | 512×256 | Float64 | 4 | 0.334 | 0.342 | 1.02x | 0.316 | 0.296 | 0.94x |
| syrk_lower_t | 256×128 | Float64 | 4 | 0.063 | 0.063 | 1.00x | 0.065 | 0.066 | 1.02x |
| syrk_lower_t | 512×256 | Float64 | 4 | 0.334 | 0.332 | 0.99x | 0.301 | 0.297 | 0.98x |
| syrk_upper | 256×128 | Float64 | 4 | 0.063 | 0.065 | 1.03x | 0.064 | 0.066 | 1.02x |
| syrk_upper | 512×256 | Float64 | 4 | 0.308 | 0.311 | 1.01x | 0.325 | 0.324 | 1.00x |
| syrk_upper_t | 256×128 | Float64 | 4 | 0.061 | 0.065 | 1.08x | 0.067 | 0.064 | 0.96x |
| syrk_upper_t | 512×256 | Float64 | 4 | 0.305 | 0.306 | 1.00x | 0.328 | 0.327 | 1.00x |
| trsm_lower | 512×64 | Float64 | 4 | 0.109 | 0.110 | 1.01x | 0.128 | 0.128 | 1.00x |
| trsm_lower_t | 512×64 | Float64 | 4 | 0.127 | 0.128 | 1.01x | 0.135 | 0.137 | 1.01x |
| trsm_lower_unit | 512×64 | Float64 | 4 | 0.102 | 0.104 | 1.02x | 0.128 | 0.130 | 1.02x |
| trsm_right_lower | 512×64 | Float64 | 4 | 0.031 | 0.031 | 0.99x | 0.021 | 0.024 | 1.15x |
| trsm_right_upper | 512×64 | Float64 | 4 | 0.031 | 0.032 | 1.03x | 0.024 | 0.024 | 0.99x |
| trsm_upper | 512×64 | Float64 | 4 | 0.109 | 0.110 | 1.01x | 0.129 | 0.130 | 1.00x |
| gemm_nn | 128³ | Float32 | 4 | 0.022 | 0.028 | 1.27x | 0.030 | 0.029 | 0.97x |
| gemm_nn | 256³ | Float32 | 4 | 0.089 | 0.090 | 1.01x | 0.087 | 0.086 | 0.99x |
| gemm_nn | 512³ | Float32 | 4 | 0.561 | 0.569 | 1.01x | 0.525 | 0.523 | 1.00x |
| gemm_nt | 512³ | Float32 | 4 | 0.568 | 0.570 | 1.00x | 0.525 | 0.513 | 0.98x |
| syrk_lower | 256×128 | Float32 | 4 | 0.046 | 0.044 | 0.95x | 0.043 | 0.044 | 1.01x |
| syrk_lower | 512×256 | Float32 | 4 | 0.167 | 0.169 | 1.02x | 0.158 | 0.159 | 1.01x |
| syrk_lower_t | 256×128 | Float32 | 4 | 0.040 | 0.045 | 1.12x | 0.045 | 0.043 | 0.96x |
| syrk_lower_t | 512×256 | Float32 | 4 | 0.165 | 0.168 | 1.02x | 0.157 | 0.157 | 1.00x |
| syrk_upper | 256×128 | Float32 | 4 | 0.041 | 0.046 | 1.10x | 0.042 | 0.043 | 1.03x |
| syrk_upper | 512×256 | Float32 | 4 | 0.168 | 0.171 | 1.02x | 0.157 | 0.155 | 0.99x |
| syrk_upper_t | 256×128 | Float32 | 4 | 0.042 | 0.042 | 1.01x | 0.042 | 0.042 | 0.99x |
| syrk_upper_t | 512×256 | Float32 | 4 | 0.165 | 0.166 | 1.01x | 0.154 | 0.156 | 1.01x |
| trsm_lower | 512×64 | Float32 | 4 | 0.065 | 0.064 | 0.99x | 0.076 | 0.076 | 0.99x |
| trsm_lower_t | 512×64 | Float32 | 4 | 0.081 | 0.078 | 0.97x | 0.081 | 0.081 | 1.00x |
| trsm_lower_unit | 512×64 | Float32 | 4 | 0.066 | 0.067 | 1.02x | 0.076 | 0.075 | 1.00x |
| trsm_right_lower | 512×64 | Float32 | 4 | 0.020 | 0.020 | 1.03x | 0.019 | 0.019 | 0.99x |
| trsm_right_upper | 512×64 | Float32 | 4 | 0.014 | 0.015 | 1.12x | 0.019 | 0.019 | 0.99x |
| trsm_upper | 512×64 | Float32 | 4 | 0.068 | 0.069 | 1.02x | 0.083 | 0.083 | 1.00x |
| gemm_nn | 128³ | ComplexF64 | 4 | 0.094 | 0.097 | 1.03x | 0.092 | 0.089 | 0.96x |
| gemm_nn | 256³ | ComplexF64 | 4 | 0.562 | 0.543 | 0.97x | 0.546 | 0.542 | 0.99x |
| gemm_nn | 512³ | ComplexF64 | 4 | 3.987 | 4.077 | 1.02x | 4.012 | 4.031 | 1.00x |
| gemm_nt | 512³ | ComplexF64 | 4 | 4.087 | 4.159 | 1.02x | 4.038 | 4.056 | 1.00x |
| syrk_lower | 256×128 | ComplexF64 | 4 | 0.173 | 0.179 | 1.04x | 0.171 | 0.171 | 1.00x |
| syrk_lower | 512×256 | ComplexF64 | 4 | 1.074 | 1.071 | 1.00x | 1.089 | 1.046 | 0.96x |
| syrk_lower_t | 256×128 | ComplexF64 | 4 | 0.170 | 0.174 | 1.02x | 0.174 | 0.173 | 0.99x |
| syrk_lower_t | 512×256 | ComplexF64 | 4 | 1.056 | 1.055 | 1.00x | 1.040 | 1.080 | 1.04x |
| syrk_upper | 256×128 | ComplexF64 | 4 | 0.179 | 0.178 | 0.99x | 0.173 | 0.171 | 0.99x |
| syrk_upper | 512×256 | ComplexF64 | 4 | 1.067 | 1.087 | 1.02x | 1.135 | 1.133 | 1.00x |
| syrk_upper_t | 256×128 | ComplexF64 | 4 | 0.173 | 0.175 | 1.01x | 0.174 | 0.175 | 1.01x |
| syrk_upper_t | 512×256 | ComplexF64 | 4 | 1.064 | 1.071 | 1.01x | 1.173 | 1.150 | 0.98x |
| trsm_lower | 512×64 | ComplexF64 | 4 | 0.409 | 0.408 | 1.00x | 0.379 | 0.358 | 0.94x |
| trsm_lower_t | 512×64 | ComplexF64 | 4 | 0.390 | 0.394 | 1.01x | 0.374 | 0.374 | 1.00x |
| trsm_lower_unit | 512×64 | ComplexF64 | 4 | 0.408 | 0.411 | 1.01x | 0.362 | 0.357 | 0.99x |
| trsm_right_lower | 512×64 | ComplexF64 | 4 | 0.057 | 0.058 | 1.02x | 0.060 | 0.059 | 0.98x |
| trsm_right_upper | 512×64 | ComplexF64 | 4 | 0.054 | 0.056 | 1.04x | 0.053 | 0.053 | 1.00x |
| trsm_upper | 512×64 | ComplexF64 | 4 | 0.413 | 0.392 | 0.95x | 0.361 | 0.361 | 1.00x |
| gemm_nn | 128³ | ComplexF32 | 4 | 0.057 | 0.057 | 0.99x | 0.064 | 0.062 | 0.97x |
| gemm_nn | 256³ | ComplexF32 | 4 | 0.282 | 0.280 | 0.99x | 0.289 | 0.290 | 1.00x |
| gemm_nn | 512³ | ComplexF32 | 4 | 2.072 | 2.026 | 0.98x | 2.102 | 2.076 | 0.99x |
| gemm_nt | 512³ | ComplexF32 | 4 | 2.015 | 2.003 | 0.99x | 2.120 | 2.110 | 0.99x |
| syrk_lower | 256×128 | ComplexF32 | 4 | 0.100 | 0.102 | 1.02x | 0.102 | 0.103 | 1.01x |
| syrk_lower | 512×256 | ComplexF32 | 4 | 0.556 | 0.558 | 1.01x | 0.588 | 0.590 | 1.00x |
| syrk_lower_t | 256×128 | ComplexF32 | 4 | 0.099 | 0.098 | 0.99x | 0.102 | 0.102 | 1.00x |
| syrk_lower_t | 512×256 | ComplexF32 | 4 | 0.547 | 0.545 | 1.00x | 0.590 | 0.586 | 0.99x |
| syrk_upper | 256×128 | ComplexF32 | 4 | 0.101 | 0.102 | 1.01x | 0.110 | 0.109 | 1.00x |
| syrk_upper | 512×256 | ComplexF32 | 4 | 0.554 | 0.557 | 1.01x | 0.620 | 0.605 | 0.98x |
| syrk_upper_t | 256×128 | ComplexF32 | 4 | 0.097 | 0.100 | 1.04x | 0.110 | 0.111 | 1.01x |
| syrk_upper_t | 512×256 | ComplexF32 | 4 | 0.538 | 0.549 | 1.02x | 0.615 | 0.611 | 0.99x |
| trsm_lower | 512×64 | ComplexF32 | 4 | 0.243 | 0.246 | 1.01x | 0.219 | 0.218 | 0.99x |
| trsm_lower_t | 512×64 | ComplexF32 | 4 | 0.242 | 0.253 | 1.04x | 0.223 | 0.226 | 1.01x |
| trsm_lower_unit | 512×64 | ComplexF32 | 4 | 0.232 | 0.243 | 1.05x | 0.219 | 0.219 | 1.00x |
| trsm_right_lower | 512×64 | ComplexF32 | 4 | 0.034 | 0.036 | 1.05x | 0.042 | 0.042 | 1.00x |
| trsm_right_upper | 512×64 | ComplexF32 | 4 | 0.034 | 0.034 | 1.02x | 0.038 | 0.039 | 1.02x |
| trsm_upper | 512×64 | ComplexF32 | 4 | 0.244 | 0.252 | 1.03x | 0.222 | 0.224 | 1.01x |
| gemm_nn | 128³ | Float64 | 8 | 0.043 | 0.044 | 1.03x | 0.065 | 0.067 | 1.04x |
| gemm_nn | 256³ | Float64 | 8 | 0.116 | 0.118 | 1.02x | 0.143 | 0.141 | 0.99x |
| gemm_nn | 512³ | Float64 | 8 | 0.634 | 0.638 | 1.01x | 0.667 | 0.661 | 0.99x |
| gemm_nt | 512³ | Float64 | 8 | 0.656 | 0.651 | 0.99x | 0.673 | 0.661 | 0.98x |
| syrk_lower | 256×128 | Float64 | 8 | 0.065 | 0.069 | 1.07x | 0.079 | 0.072 | 0.92x |
| syrk_lower | 512×256 | Float64 | 8 | 0.221 | 0.219 | 0.99x | 0.223 | 0.218 | 0.98x |
| syrk_lower_t | 256×128 | Float64 | 8 | 0.059 | 0.062 | 1.05x | 0.078 | 0.072 | 0.92x |
| syrk_lower_t | 512×256 | Float64 | 8 | 0.221 | 0.223 | 1.01x | 0.228 | 0.226 | 0.99x |
| syrk_upper | 256×128 | Float64 | 8 | 0.065 | 0.061 | 0.95x | 0.079 | 0.078 | 0.98x |
| syrk_upper | 512×256 | Float64 | 8 | 0.215 | 0.219 | 1.02x | 0.226 | 0.223 | 0.99x |
| syrk_upper_t | 256×128 | Float64 | 8 | 0.058 | 0.066 | 1.13x | 0.076 | 0.079 | 1.04x |
| syrk_upper_t | 512×256 | Float64 | 8 | 0.209 | 0.209 | 1.00x | 0.230 | 0.232 | 1.01x |
| trsm_lower | 512×64 | Float64 | 8 | 0.115 | 0.106 | 0.92x | 0.112 | 0.110 | 0.98x |
| trsm_lower_t | 512×64 | Float64 | 8 | 0.130 | 0.133 | 1.02x | 0.115 | 0.118 | 1.03x |
| trsm_lower_unit | 512×64 | Float64 | 8 | 0.104 | 0.108 | 1.04x | 0.108 | 0.109 | 1.01x |
| trsm_right_lower | 512×64 | Float64 | 8 | 0.029 | 0.027 | 0.96x | 0.030 | 0.032 | 1.06x |
| trsm_right_upper | 512×64 | Float64 | 8 | 0.026 | 0.029 | 1.10x | 0.033 | 0.033 | 1.01x |
| trsm_upper | 512×64 | Float64 | 8 | 0.107 | 0.110 | 1.02x | 0.118 | 0.117 | 0.99x |
| gemm_nn | 128³ | Float32 | 8 | 0.021 | 0.024 | 1.15x | 0.054 | 0.052 | 0.96x |
| gemm_nn | 256³ | Float32 | 8 | 0.072 | 0.073 | 1.02x | 0.096 | 0.095 | 0.99x |
| gemm_nn | 512³ | Float32 | 8 | 0.341 | 0.340 | 1.00x | 0.378 | 0.391 | 1.03x |
| gemm_nt | 512³ | Float32 | 8 | 0.345 | 0.351 | 1.02x | 0.366 | 0.368 | 1.01x |
| syrk_lower | 256×128 | Float32 | 8 | 0.050 | 0.052 | 1.05x | 0.062 | 0.059 | 0.95x |
| syrk_lower | 512×256 | Float32 | 8 | 0.116 | 0.117 | 1.01x | 0.134 | 0.119 | 0.89x |
| syrk_lower_t | 256×128 | Float32 | 8 | 0.041 | 0.036 | 0.90x | 0.065 | 0.063 | 0.97x |
| syrk_lower_t | 512×256 | Float32 | 8 | 0.115 | 0.117 | 1.01x | 0.128 | 0.130 | 1.01x |
| syrk_upper | 256×128 | Float32 | 8 | 0.041 | 0.047 | 1.17x | 0.065 | 0.062 | 0.96x |
| syrk_upper | 512×256 | Float32 | 8 | 0.116 | 0.117 | 1.01x | 0.132 | 0.133 | 1.00x |
| syrk_upper_t | 256×128 | Float32 | 8 | 0.043 | 0.045 | 1.06x | 0.060 | 0.065 | 1.08x |
| syrk_upper_t | 512×256 | Float32 | 8 | 0.115 | 0.116 | 1.01x | 0.133 | 0.133 | 1.00x |
| trsm_lower | 512×64 | Float32 | 8 | 0.070 | 0.067 | 0.95x | 0.090 | 0.093 | 1.04x |
| trsm_lower_t | 512×64 | Float32 | 8 | 0.082 | 0.086 | 1.06x | 0.101 | 0.099 | 0.98x |
| trsm_lower_unit | 512×64 | Float32 | 8 | 0.070 | 0.072 | 1.03x | 0.092 | 0.097 | 1.05x |
| trsm_right_lower | 512×64 | Float32 | 8 | 0.015 | 0.019 | 1.27x | 0.029 | 0.027 | 0.91x |
| trsm_right_upper | 512×64 | Float32 | 8 | 0.013 | 0.017 | 1.28x | 0.031 | 0.026 | 0.86x |
| trsm_upper | 512×64 | Float32 | 8 | 0.067 | 0.071 | 1.06x | 0.106 | 0.106 | 1.01x |
| gemm_nn | 128³ | ComplexF64 | 8 | 0.078 | 0.080 | 1.03x | 0.100 | 0.095 | 0.96x |
| gemm_nn | 256³ | ComplexF64 | 8 | 0.317 | 0.322 | 1.01x | 0.337 | 0.326 | 0.97x |
| gemm_nn | 512³ | ComplexF64 | 8 | 2.114 | 2.089 | 0.99x | 2.179 | 2.216 | 1.02x |
| gemm_nt | 512³ | ComplexF64 | 8 | 2.124 | 2.199 | 1.04x | 2.130 | 2.235 | 1.05x |
| syrk_lower | 256×128 | ComplexF64 | 8 | 0.119 | 0.120 | 1.01x | 0.141 | 0.127 | 0.90x |
| syrk_lower | 512×256 | ComplexF64 | 8 | 0.597 | 0.600 | 1.00x | 0.690 | 0.670 | 0.97x |
| syrk_lower_t | 256×128 | ComplexF64 | 8 | 0.118 | 0.119 | 1.01x | 0.133 | 0.130 | 0.98x |
| syrk_lower_t | 512×256 | ComplexF64 | 8 | 0.580 | 0.581 | 1.00x | 0.694 | 0.690 | 0.99x |
| syrk_upper | 256×128 | ComplexF64 | 8 | 0.121 | 0.120 | 1.00x | 0.129 | 0.134 | 1.03x |
| syrk_upper | 512×256 | ComplexF64 | 8 | 0.602 | 0.605 | 1.00x | 0.737 | 0.727 | 0.99x |
| syrk_upper_t | 256×128 | ComplexF64 | 8 | 0.116 | 0.117 | 1.02x | 0.130 | 0.133 | 1.03x |
| syrk_upper_t | 512×256 | ComplexF64 | 8 | 0.579 | 0.583 | 1.01x | 0.743 | 0.742 | 1.00x |
| trsm_lower | 512×64 | ComplexF64 | 8 | 0.416 | 0.416 | 1.00x | 0.259 | 0.260 | 1.01x |
| trsm_lower_t | 512×64 | ComplexF64 | 8 | 0.405 | 0.401 | 0.99x | 0.273 | 0.270 | 0.99x |
| trsm_lower_unit | 512×64 | ComplexF64 | 8 | 0.391 | 0.416 | 1.06x | 0.258 | 0.256 | 1.00x |
| trsm_right_lower | 512×64 | ComplexF64 | 8 | 0.057 | 0.057 | 1.01x | 0.053 | 0.049 | 0.92x |
| trsm_right_upper | 512×64 | ComplexF64 | 8 | 0.057 | 0.058 | 1.00x | 0.046 | 0.047 | 1.03x |
| trsm_upper | 512×64 | ComplexF64 | 8 | 0.420 | 0.427 | 1.02x | 0.258 | 0.259 | 1.01x |
| gemm_nn | 128³ | ComplexF32 | 8 | 0.052 | 0.057 | 1.09x | 0.073 | 0.078 | 1.07x |
| gemm_nn | 256³ | ComplexF32 | 8 | 0.177 | 0.174 | 0.98x | 0.213 | 0.217 | 1.02x |
| gemm_nn | 512³ | ComplexF32 | 8 | 1.111 | 1.094 | 0.98x | 1.151 | 1.150 | 1.00x |
| gemm_nt | 512³ | ComplexF32 | 8 | 1.087 | 1.109 | 1.02x | 1.137 | 1.156 | 1.02x |
| syrk_lower | 256×128 | ComplexF32 | 8 | 0.081 | 0.080 | 0.98x | 0.095 | 0.089 | 0.94x |
| syrk_lower | 512×256 | ComplexF32 | 8 | 0.317 | 0.317 | 1.00x | 0.391 | 0.395 | 1.01x |
| syrk_lower_t | 256×128 | ComplexF32 | 8 | 0.075 | 0.076 | 1.02x | 0.095 | 0.096 | 1.01x |
| syrk_lower_t | 512×256 | ComplexF32 | 8 | 0.313 | 0.311 | 0.99x | 0.398 | 0.395 | 0.99x |
| syrk_upper | 256×128 | ComplexF32 | 8 | 0.080 | 0.078 | 0.98x | 0.100 | 0.099 | 1.00x |
| syrk_upper | 512×256 | ComplexF32 | 8 | 0.318 | 0.316 | 0.99x | 0.370 | 0.367 | 0.99x |
| syrk_upper_t | 256×128 | ComplexF32 | 8 | 0.075 | 0.076 | 1.01x | 0.097 | 0.101 | 1.03x |
| syrk_upper_t | 512×256 | ComplexF32 | 8 | 0.324 | 0.323 | 1.00x | 0.371 | 0.372 | 1.00x |
| trsm_lower | 512×64 | ComplexF32 | 8 | 0.245 | 0.244 | 1.00x | 0.195 | 0.197 | 1.01x |
| trsm_lower_t | 512×64 | ComplexF32 | 8 | 0.246 | 0.249 | 1.01x | 0.207 | 0.208 | 1.00x |
| trsm_lower_unit | 512×64 | ComplexF32 | 8 | 0.245 | 0.245 | 1.00x | 0.193 | 0.195 | 1.01x |
| trsm_right_lower | 512×64 | ComplexF32 | 8 | 0.035 | 0.035 | 1.02x | 0.041 | 0.039 | 0.96x |
| trsm_right_upper | 512×64 | ComplexF32 | 8 | 0.033 | 0.034 | 1.05x | 0.042 | 0.038 | 0.91x |
| trsm_upper | 512×64 | ComplexF32 | 8 | 0.248 | 0.249 | 1.00x | 0.202 | 0.205 | 1.01x |

### Timing dispersion

Representative kernels: samples pooled across alternating-order paired rounds; each entry is `min / median / CV%` (CV is standard deviation / mean of the per-repetition samples).

| Threads | Type | Kernel | Size | Julia min / med / CV% | Zig min / med / CV% | OpenBLAS min / med / CV% |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | f64 | gemm_nn | 512x512 | 3.7060 / 3.8062 / 8.1% | 3.6409 / 3.7404 / 3.6% | 3.6405 / 3.7608 / 3.1% |
| 1 | f64 | syrk_lower | 512x256 | 1.0132 / 1.0221 / 10.3% | 0.9854 / 0.9928 / 10.3% | 1.1118 / 1.1568 / 5.9% |
| 1 | f64 | trsm_lower | 512x64 | 0.2730 / 0.2827 / 15.0% | 0.2803 / 0.2852 / 9.3% | 0.3118 / 0.3180 / 14.4% |
| 1 | f64 | trsm_right_upper | 512x64 | 0.0428 / 0.0498 / 19.3% | 0.0447 / 0.0450 / 4.1% | 0.0470 / 0.0473 / 15.6% |
| 1 | f32 | gemm_nn | 512x512 | 1.8718 / 1.8828 / 7.0% | 1.8291 / 1.8562 / 3.4% | 1.8235 / 1.8454 / 4.2% |
| 1 | f32 | syrk_lower | 512x256 | 0.5027 / 0.5150 / 11.1% | 0.5042 / 0.5097 / 12.1% | 0.5400 / 0.5612 / 7.1% |
| 1 | f32 | trsm_lower | 512x64 | 0.1394 / 0.1432 / 16.3% | 0.1374 / 0.1386 / 0.9% | 0.1552 / 0.1630 / 16.7% |
| 1 | f32 | trsm_right_upper | 512x64 | 0.0215 / 0.0219 / 21.4% | 0.0251 / 0.0256 / 1.6% | 0.0271 / 0.0278 / 17.2% |
| 1 | c64 | gemm_nn | 512x512 | 14.4777 / 15.2146 / 5.3% | 14.4197 / 14.6386 / 1.0% | 14.1448 / 14.4911 / 1.8% |
| 1 | c64 | syrk_lower | 512x256 | 3.6670 / 3.8030 / 7.7% | 3.6792 / 3.7403 / 2.3% | 3.8649 / 4.0187 / 4.3% |
| 1 | c64 | trsm_lower | 512x64 | 0.9989 / 1.0185 / 5.7% | 1.0000 / 1.0185 / 1.4% | 1.1374 / 1.1440 / 3.7% |
| 1 | c64 | trsm_right_upper | 512x64 | 0.1674 / 0.1686 / 8.9% | 0.1559 / 0.1592 / 2.4% | 0.2172 / 0.2460 / 28.6% |
| 1 | c32 | gemm_nn | 512x512 | 7.1447 / 7.3659 / 5.9% | 7.2096 / 7.3400 / 2.7% | 7.1398 / 7.2633 / 2.8% |
| 1 | c32 | syrk_lower | 512x256 | 1.9006 / 1.9187 / 6.5% | 1.8817 / 1.9309 / 4.3% | 1.9343 / 1.9871 / 4.3% |
| 1 | c32 | trsm_lower | 512x64 | 0.5002 / 0.5081 / 8.0% | 0.5221 / 0.5343 / 10.9% | 0.6592 / 0.6663 / 10.9% |
| 1 | c32 | trsm_right_upper | 512x64 | 0.0998 / 0.1023 / 15.5% | 0.0988 / 0.1021 / 5.4% | 0.1257 / 0.1264 / 18.9% |
| 4 | f64 | gemm_nn | 512x512 | 1.1392 / 1.2228 / 19.4% | 1.0404 / 1.0945 / 10.9% | 1.0866 / 1.2093 / 20.3% |
| 4 | f64 | syrk_lower | 512x256 | 0.3051 / 0.3258 / 42.0% | 0.3158 / 0.3435 / 9.8% | 0.4135 / 0.5392 / 21.9% |
| 4 | f64 | trsm_lower | 512x64 | 0.1256 / 0.1658 / 49.4% | 0.1278 / 0.1346 / 16.5% | 0.1316 / 0.2254 / 49.4% |
| 4 | f64 | trsm_right_upper | 512x64 | 0.0346 / 0.0522 / 53.6% | 0.0243 / 0.0253 / 2.8% | 0.0327 / 0.0473 / 80.9% |
| 4 | f32 | gemm_nn | 512x512 | 0.5664 / 0.6818 / 30.9% | 0.5254 / 0.5398 / 7.4% | 0.5776 / 0.6531 / 17.0% |
| 4 | f32 | syrk_lower | 512x256 | 0.1667 / 0.1928 / 28.3% | 0.1575 / 0.1631 / 11.7% | 0.2465 / 0.2580 / 20.7% |
| 4 | f32 | trsm_lower | 512x64 | 0.0930 / 0.1216 / 41.9% | 0.0765 / 0.0826 / 28.0% | 0.1338 / 0.1780 / 31.9% |
| 4 | f32 | trsm_right_upper | 512x64 | 0.0175 / 0.0246 / 81.9% | 0.0190 / 0.0200 / 27.8% | 0.0228 / 0.0398 / 77.5% |
| 4 | c64 | gemm_nn | 512x512 | 3.9690 / 4.2206 / 9.6% | 4.0118 / 4.2133 / 4.0% | 3.8635 / 4.1580 / 4.5% |
| 4 | c64 | syrk_lower | 512x256 | 1.0537 / 1.1318 / 18.0% | 1.0888 / 1.1421 / 5.3% | 1.1389 / 1.2088 / 19.2% |
| 4 | c64 | trsm_lower | 512x64 | 0.3447 / 0.3799 / 23.3% | 0.3793 / 0.3930 / 6.3% | 0.4100 / 0.5052 / 23.0% |
| 4 | c64 | trsm_right_upper | 512x64 | 0.0638 / 0.0873 / 51.6% | 0.0528 / 0.0588 / 30.1% | 0.0768 / 0.1456 / 38.0% |
| 4 | c32 | gemm_nn | 512x512 | 2.0524 / 2.2014 / 9.8% | 2.1023 / 2.1669 / 8.8% | 1.9575 / 2.1381 / 14.0% |
| 4 | c32 | syrk_lower | 512x256 | 0.5471 / 0.5939 / 14.8% | 0.5880 / 0.6237 / 5.0% | 0.8150 / 0.8416 / 7.7% |
| 4 | c32 | trsm_lower | 512x64 | 0.2170 / 0.2440 / 30.3% | 0.2192 / 0.2400 / 16.5% | 0.2444 / 0.3239 / 29.1% |
| 4 | c32 | trsm_right_upper | 512x64 | 0.0444 / 0.0515 / 41.3% | 0.0385 / 0.0412 / 19.9% | 0.0637 / 0.0955 / 41.1% |
| 8 | f64 | gemm_nn | 512x512 | 0.6493 / 0.9330 / 25.0% | 0.6666 / 0.9386 / 24.1% | 0.8383 / 1.0010 / 11.0% |
| 8 | f64 | syrk_lower | 512x256 | 0.2098 / 0.2648 / 33.9% | 0.2228 / 0.2469 / 13.5% | 0.3029 / 0.3806 / 35.7% |
| 8 | f64 | trsm_lower | 512x64 | 0.1119 / 0.1805 / 32.8% | 0.1116 / 0.1241 / 11.7% | 0.1773 / 0.1927 / 49.2% |
| 8 | f64 | trsm_right_upper | 512x64 | 0.0240 / 0.0308 / 100.6% | 0.0329 / 0.0404 / 11.1% | 0.0429 / 0.0802 / 52.5% |
| 8 | f32 | gemm_nn | 512x512 | 0.3947 / 0.5460 / 28.6% | 0.3783 / 0.4008 / 16.2% | 0.4777 / 0.5994 / 28.5% |
| 8 | f32 | syrk_lower | 512x256 | 0.1146 / 0.1771 / 42.6% | 0.1342 / 0.1452 / 12.7% | 0.1792 / 0.2354 / 32.4% |
| 8 | f32 | trsm_lower | 512x64 | 0.0862 / 0.1741 / 29.4% | 0.0897 / 0.1009 / 5.2% | 0.1573 / 0.2077 / 35.8% |
| 8 | f32 | trsm_right_upper | 512x64 | 0.0158 / 0.0224 / 108.0% | 0.0307 / 0.0370 / 15.9% | 0.0338 / 0.0561 / 68.8% |
| 8 | c64 | gemm_nn | 512x512 | 2.2469 / 2.5815 / 16.2% | 2.1792 / 2.5084 / 17.0% | 2.1532 / 2.6640 / 21.3% |
| 8 | c64 | syrk_lower | 512x256 | 0.5790 / 0.7768 / 26.6% | 0.6897 / 0.7569 / 16.2% | 0.8059 / 0.9252 / 12.8% |
| 8 | c64 | trsm_lower | 512x64 | 0.2362 / 0.3388 / 22.1% | 0.2589 / 0.2651 / 20.9% | 0.5212 / 0.5990 / 13.8% |
| 8 | c64 | trsm_right_upper | 512x64 | 0.0536 / 0.0840 / 50.5% | 0.0457 / 0.0542 / 4.3% | 0.0888 / 0.1351 / 45.7% |
| 8 | c32 | gemm_nn | 512x512 | 1.2178 / 1.3311 / 21.4% | 1.1509 / 1.2109 / 12.4% | 1.3267 / 1.8917 / 15.2% |
| 8 | c32 | syrk_lower | 512x256 | 0.3386 / 0.4034 / 27.5% | 0.3910 / 0.4014 / 7.7% | 0.5185 / 0.6493 / 17.2% |
| 8 | c32 | trsm_lower | 512x64 | 0.1594 / 0.2587 / 22.1% | 0.1947 / 0.2054 / 17.1% | 0.3300 / 0.3807 / 35.9% |
| 8 | c32 | trsm_right_upper | 512x64 | 0.0509 / 0.0680 / 45.0% | 0.0419 / 0.0460 / 32.0% | 0.0657 / 0.1202 / 44.4% |

## External BLAS backend comparison

Environment: same Windows host and pinning as above; Intel oneAPI Math Kernel Library 2024.0 (`mkl_rt.2.dll` from a local MKL artifact) and BLIS 2.1 (conda-forge win-64 OpenMP build with `libomp.dll`), benchmarked through `benchmark/bench_external.jl --threads=4,8 --rounds=2 --pin`. Times are minimum milliseconds pooled across both paired rounds; the summary reports geometric-mean time ratios over all 60 common rows per thread count (below 1.00x is faster than that reference). MKL and BLIS are optional benchmark references only and are not package dependencies.

Times are minimum milliseconds over pooled paired rounds; the summary below reports geometric-mean time ratios (below 1.00x is faster than the reference library).

### External comparison: 4 threads Float64

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | MKL ms | BLIS ms |
| --- | --- | --- | --- | --- | --- | --- |
| gemm_nn | 512³ | 1.1480 | 1.0190 | 1.0862 | 0.9942 | 0.9910 |
| gemm_nt | 512³ | 1.1005 | 1.0339 | 1.0410 | 0.9563 | 0.9816 |
| gemm_tn | 512³ | 1.1551 | 1.0924 | 1.0946 | 0.9618 | 1.0033 |
| gemm_tt | 512³ | 1.1579 | 1.0478 | 1.0994 | 0.9394 | 0.9889 |
| symm_left_lower | 512³ | 1.1320 | 1.0728 | 1.0389 | 0.9666 | 0.9721 |
| syr2k_lower | 512×256 | 0.5983 | 0.5801 | 0.6712 | 0.5274 | 0.5669 |
| syr2k_upper | 512×256 | 0.6490 | 0.6122 | 0.6462 | 0.5577 | 0.5546 |
| syrk_lower | 512×256 | 0.3129 | 0.2935 | 0.4126 | 0.2624 | 0.2941 |
| syrk_upper | 512×256 | 0.3331 | 0.3274 | 0.4077 | 0.2788 | 0.2822 |
| trmm_left_lower | 512×64 | 0.1250 | 0.1234 | 0.1283 | 0.1333 | 0.0946 |
| trsm_lower | 512×64 | 0.1268 | 0.1288 | 0.1288 | 0.1325 | 0.1233 |
| trsm_lower_t | 512×64 | 0.1386 | 0.1364 | 0.1267 | 0.1412 | 0.1165 |
| trsm_right_upper | 512×64 | 0.0295 | 0.0244 | 0.0342 | 0.0244 | 0.0289 |

### External comparison: 4 threads Float32

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | MKL ms | BLIS ms |
| --- | --- | --- | --- | --- | --- | --- |
| gemm_nn | 512³ | 0.5800 | 0.5188 | 0.5299 | 0.4695 | 0.4901 |
| gemm_nt | 512³ | 0.5526 | 0.5214 | 0.5939 | 0.4801 | 0.5038 |
| gemm_tn | 512³ | 0.6159 | 0.5160 | 0.5907 | 0.4699 | 0.4954 |
| gemm_tt | 512³ | 0.5730 | 0.5183 | 0.6469 | 0.5282 | 0.4978 |
| symm_left_lower | 512³ | 0.5907 | 0.5332 | 0.5482 | 0.4950 | 0.5034 |
| syr2k_lower | 512×256 | 0.3149 | 0.3161 | 0.3430 | 0.2744 | 0.3339 |
| syr2k_upper | 512×256 | 0.3124 | 0.2971 | 0.3724 | 0.3278 | 0.3328 |
| syrk_lower | 512×256 | 0.1683 | 0.1581 | 0.2512 | 0.1900 | 0.1728 |
| syrk_upper | 512×256 | 0.1768 | 0.1529 | 0.2644 | 0.1649 | 0.1624 |
| trmm_left_lower | 512×64 | 0.0667 | 0.0629 | 0.0987 | 0.1082 | 0.0600 |
| trsm_lower | 512×64 | 0.0855 | 0.0771 | 0.0951 | 0.1052 | 0.0788 |
| trsm_lower_t | 512×64 | 0.0921 | 0.0808 | 0.0961 | 0.1155 | 0.0697 |
| trsm_right_upper | 512×64 | 0.0170 | 0.0184 | 0.0261 | 0.0233 | 0.0230 |

### External comparison: 4 threads ComplexF64

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | MKL ms | BLIS ms |
| --- | --- | --- | --- | --- | --- | --- |
| gemm_nc | 512³ | 4.2188 | 3.9280 | 3.8285 | 3.7091 | 3.8412 |
| gemm_nn | 512³ | 4.0720 | 3.9165 | 3.9365 | 3.7483 | 3.9165 |
| gemm_nt | 512³ | 4.1168 | 4.0728 | 3.9357 | 3.6725 | 3.7952 |
| gemm_tn | 512³ | 4.1780 | 4.0994 | 3.9216 | 3.8266 | 3.8295 |
| gemm_tt | 512³ | 4.1021 | 4.0042 | 3.9392 | 3.8331 | 3.8026 |
| hemm_left_lower | 512³ | 4.0961 | 4.0127 | 3.8424 | 3.7477 | 3.9288 |
| her2k_upper | 512×256 | 2.0859 | 2.1845 | 2.2190 | 1.9004 | 2.0313 |
| herk_lower | 512×256 | 1.0621 | 1.0551 | 1.1599 | 0.9513 | 0.9643 |
| symm_left_lower | 512³ | 4.0108 | 4.1121 | 3.8651 | 3.7663 | 3.8201 |
| syr2k_lower | 512×256 | 2.0488 | 2.0974 | 2.0935 | 1.9040 | 1.9603 |
| syr2k_upper | 512×256 | 2.0751 | 2.1845 | 2.2906 | 1.9264 | 1.9961 |
| syrk_lower | 512×256 | 1.0788 | 1.0466 | 1.1280 | 0.9368 | 0.9562 |
| syrk_upper | 512×256 | 1.0625 | 1.1351 | 1.2379 | 0.9435 | 0.9829 |
| trmm_left_lower | 512×64 | 0.3685 | 0.3817 | 0.3792 | 0.3761 | 0.2823 |
| trsm_lower | 512×64 | 0.3541 | 0.3598 | 0.3931 | 0.3788 | 0.3536 |
| trsm_lower_t | 512×64 | 0.3719 | 0.3766 | 0.4337 | 0.4235 | 0.4115 |
| trsm_right_upper | 512×64 | 0.0652 | 0.0554 | 0.0794 | 0.0525 | 0.1057 |

### External comparison: 4 threads ComplexF32

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | MKL ms | BLIS ms |
| --- | --- | --- | --- | --- | --- | --- |
| gemm_nc | 512³ | 2.1122 | 2.0294 | 1.9963 | 1.8698 | 1.8981 |
| gemm_nn | 512³ | 2.0324 | 2.1275 | 1.9772 | 1.8746 | 1.9240 |
| gemm_nt | 512³ | 2.0864 | 2.0549 | 2.0257 | 1.8998 | 1.8683 |
| gemm_tn | 512³ | 2.0545 | 2.1147 | 1.9592 | 1.8652 | 1.8714 |
| gemm_tt | 512³ | 2.0637 | 2.1268 | 2.0050 | 1.8657 | 1.9017 |
| hemm_left_lower | 512³ | 2.1049 | 2.0497 | 1.9613 | 1.9014 | 1.9293 |
| her2k_upper | 512×256 | 1.1298 | 1.1974 | 1.1667 | 1.0281 | 1.0681 |
| herk_lower | 512×256 | 0.5599 | 0.5898 | 0.8092 | 0.4787 | 0.5382 |
| symm_left_lower | 512³ | 2.0740 | 2.1156 | 1.9376 | 1.8436 | 1.9205 |
| syr2k_lower | 512×256 | 1.0867 | 1.1538 | 1.1831 | 0.9617 | 1.0553 |
| syr2k_upper | 512×256 | 1.0962 | 1.1946 | 1.1206 | 1.0611 | 1.0460 |
| syrk_lower | 512×256 | 0.5507 | 0.5902 | 0.8109 | 0.4789 | 0.5075 |
| syrk_upper | 512×256 | 0.5478 | 0.6127 | 0.8869 | 0.5050 | 0.5191 |
| trmm_left_lower | 512×64 | 0.2149 | 0.2178 | 0.2255 | 0.4622 | 0.1555 |
| trsm_lower | 512×64 | 0.2166 | 0.2185 | 0.2585 | 0.2248 | 0.2253 |
| trsm_lower_t | 512×64 | 0.2532 | 0.2219 | 0.2206 | 0.2537 | 0.2228 |
| trsm_right_upper | 512×64 | 0.0457 | 0.0385 | 0.0549 | 0.0418 | 0.0734 |

### External comparison: 8 threads Float64

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | MKL ms | BLIS ms |
| --- | --- | --- | --- | --- | --- | --- |
| gemm_nn | 512³ | 0.6397 | 0.6685 | 0.8297 | 0.5947 | 0.5488 |
| gemm_nt | 512³ | 0.6631 | 0.6706 | 0.7972 | 0.7184 | 0.6388 |
| gemm_tn | 512³ | 0.6710 | 0.6694 | 0.7017 | 0.6188 | 0.5523 |
| gemm_tt | 512³ | 0.6695 | 0.6775 | 0.8412 | 0.6106 | 0.5476 |
| symm_left_lower | 512³ | 0.6814 | 0.6646 | 0.7669 | 0.7347 | 0.5434 |
| syr2k_lower | 512×256 | 0.4014 | 0.3813 | 0.4829 | 0.5090 | 0.4368 |
| syr2k_upper | 512×256 | 0.4157 | 0.3864 | 0.7334 | 0.3140 | 0.3664 |
| syrk_lower | 512×256 | 0.2110 | 0.2252 | 0.3973 | 0.1756 | 0.1932 |
| syrk_upper | 512×256 | 0.2272 | 0.2289 | 0.3668 | 0.1654 | 0.1773 |
| trmm_left_lower | 512×64 | 0.1018 | 0.0978 | 0.1657 | 0.1081 | 0.0814 |
| trsm_lower | 512×64 | 0.1090 | 0.1140 | 0.1802 | 0.1034 | 0.2384 |
| trsm_lower_t | 512×64 | 0.1162 | 0.1142 | 0.1599 | 0.1116 | 0.1090 |
| trsm_right_upper | 512×64 | 0.0251 | 0.0337 | 0.0420 | 0.0296 | 0.0422 |

### External comparison: 8 threads Float32

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | MKL ms | BLIS ms |
| --- | --- | --- | --- | --- | --- | --- |
| gemm_nn | 512³ | 0.4134 | 0.3735 | 0.4792 | 0.4966 | 0.4034 |
| gemm_nt | 512³ | 0.3943 | 0.3698 | 0.4959 | 0.3606 | 0.2869 |
| gemm_tn | 512³ | 0.3631 | 0.3674 | 0.5577 | 0.3505 | 0.2914 |
| gemm_tt | 512³ | 0.3478 | 0.3703 | 0.5794 | 0.5135 | 0.2902 |
| symm_left_lower | 512³ | 0.3733 | 0.3853 | 0.4596 | 0.5464 | 0.2978 |
| syr2k_lower | 512×256 | 0.2378 | 0.2179 | 0.3299 | 0.1952 | 0.2317 |
| syr2k_upper | 512×256 | 0.2316 | 0.1922 | 0.4250 | 0.1760 | 0.2477 |
| syrk_lower | 512×256 | 0.1236 | 0.1248 | 0.1930 | 0.0974 | 0.1185 |
| syrk_upper | 512×256 | 0.1239 | 0.1246 | 0.2203 | 0.1533 | 0.1284 |
| trmm_left_lower | 512×64 | 0.0784 | 0.0736 | 0.1611 | 0.1115 | 0.1463 |
| trsm_lower | 512×64 | 0.0896 | 0.0880 | 0.1530 | 0.1088 | 0.0897 |
| trsm_lower_t | 512×64 | 0.1029 | 0.0990 | 0.1493 | 0.1191 | 0.0717 |
| trsm_right_upper | 512×64 | 0.0151 | 0.0272 | 0.0301 | 0.0256 | 0.0509 |

### External comparison: 8 threads ComplexF64

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | MKL ms | BLIS ms |
| --- | --- | --- | --- | --- | --- | --- |
| gemm_nc | 512³ | 2.2355 | 2.1609 | 2.2430 | 1.9752 | 2.0042 |
| gemm_nn | 512³ | 2.1955 | 2.1757 | 2.2386 | 2.0980 | 2.0307 |
| gemm_nt | 512³ | 2.2139 | 2.1570 | 2.3147 | 1.9547 | 1.9757 |
| gemm_tn | 512³ | 2.2413 | 2.2524 | 2.2447 | 2.0828 | 2.0726 |
| gemm_tt | 512³ | 2.2802 | 2.1642 | 2.2536 | 1.9893 | 2.1062 |
| hemm_left_lower | 512³ | 2.3486 | 2.2025 | 2.2979 | 2.1201 | 2.1037 |
| her2k_upper | 512×256 | 1.1364 | 1.3223 | 1.5449 | 1.0103 | 1.1780 |
| herk_lower | 512×256 | 0.5841 | 0.6946 | 0.8413 | 0.6052 | 0.5484 |
| symm_left_lower | 512³ | 2.2445 | 2.1728 | 2.1556 | 2.1033 | 2.1050 |
| syr2k_lower | 512×256 | 1.1301 | 1.3015 | 1.4113 | 1.0230 | 1.0894 |
| syr2k_upper | 512×256 | 1.1197 | 1.3120 | 1.3395 | 1.0078 | 1.0850 |
| syrk_lower | 512×256 | 0.6103 | 0.6832 | 0.7759 | 0.5992 | 0.5448 |
| syrk_upper | 512×256 | 0.5909 | 0.7304 | 0.8956 | 0.5800 | 0.5444 |
| trmm_left_lower | 512×64 | 0.2640 | 0.2619 | 0.4837 | 0.3001 | 0.2911 |
| trsm_lower | 512×64 | 0.2530 | 0.2603 | 0.3068 | 0.2949 | 0.3043 |
| trsm_lower_t | 512×64 | 0.3670 | 0.2729 | 0.5021 | 0.3432 | 0.2339 |
| trsm_right_upper | 512×64 | 0.0482 | 0.0502 | 0.0864 | 0.0509 | 0.0763 |

### External comparison: 8 threads ComplexF32

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | MKL ms | BLIS ms |
| --- | --- | --- | --- | --- | --- | --- |
| gemm_nc | 512³ | 1.1392 | 1.1480 | 1.2960 | 1.0199 | 1.0047 |
| gemm_nn | 512³ | 1.1609 | 1.1479 | 1.2651 | 1.0170 | 1.0062 |
| gemm_nt | 512³ | 1.1695 | 1.1526 | 1.1993 | 1.0297 | 0.9808 |
| gemm_tn | 512³ | 1.1338 | 1.1573 | 1.3493 | 1.0324 | 1.0058 |
| gemm_tt | 512³ | 1.1499 | 1.1606 | 1.3300 | 1.0284 | 1.0002 |
| hemm_left_lower | 512³ | 1.1302 | 1.1588 | 1.3661 | 1.1325 | 0.9999 |
| her2k_upper | 512×256 | 0.6142 | 0.6951 | 0.9733 | 0.6952 | 0.6382 |
| herk_lower | 512×256 | 0.3340 | 0.3942 | 0.5586 | 0.2810 | 0.3090 |
| symm_left_lower | 512³ | 1.1576 | 1.1591 | 1.2411 | 1.2924 | 0.9899 |
| syr2k_lower | 512×256 | 0.6282 | 0.7644 | 0.7983 | 0.5407 | 0.6193 |
| syr2k_upper | 512×256 | 0.6108 | 0.6937 | 0.9728 | 0.5322 | 0.6172 |
| syrk_lower | 512×256 | 0.3405 | 0.3945 | 0.4747 | 0.2693 | 0.3098 |
| syrk_upper | 512×256 | 0.3337 | 0.3664 | 0.6068 | 0.2687 | 0.3092 |
| trmm_left_lower | 512×64 | 0.1654 | 0.1891 | 0.2910 | 0.4628 | 0.1146 |
| trsm_lower | 512×64 | 0.1550 | 0.1947 | 0.3458 | 0.1611 | 0.3168 |
| trsm_lower_t | 512×64 | 0.2458 | 0.2039 | 0.2812 | 0.1861 | 0.1497 |
| trsm_right_upper | 512×64 | 0.0469 | 0.0389 | 0.0611 | 0.0481 | 0.1638 |

### External comparison summary (geometric mean time ratio over all rows)

| Threads | Candidate | vs OpenBLAS | vs MKL | vs BLIS | Rows |
| --- | --- | --- | --- | --- | --- |
| 4 | julia | 0.93x | 1.05x | 1.07x | 60 |
| 4 | zig | 0.91x | 1.02x | 1.04x | 60 |
| 4 | openblas | 1.00x | 1.13x | 1.15x | 60 |
| 4 | mkl | 0.88x | 1.00x | 1.01x | 60 |
| 4 | blis | 0.87x | 0.99x | 1.00x | 60 |
| 8 | julia | 0.73x | 1.00x | 1.01x | 60 |
| 8 | zig | 0.75x | 1.03x | 1.04x | 60 |
| 8 | openblas | 1.00x | 1.37x | 1.38x | 60 |
| 8 | mkl | 0.73x | 1.00x | 1.00x | 60 |
| 8 | blis | 0.73x | 1.00x | 1.00x | 60 |
