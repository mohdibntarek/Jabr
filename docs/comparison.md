# Comparison with other libraries

This page compares Jabr's BLAS-3 kernels, in both Julia (`Jabr.JuliaBlas3`) and Zig (`jabr.Blas3`), with permissively licensed matmul and BLAS-3 libraries. Every library is measured under the same protocol on the same machine.

These libraries are **benchmark references only**. None of them is a dependency of Jabr. They live in a separate, pinned environment (`benchmark/compare/`), and the comparison is run by hand, never in CI. Performance work on Jabr itself is tracked in [issue #3](https://github.com/mohdibntarek/Jabr/issues/3); this comparison is [issue #5](https://github.com/mohdibntarek/Jabr/issues/5).

## Libraries

| Library | License | Version | How it is called |
|---|---|---|---|
| Jabr (Julia) | MIT | this repository | `gemm_nn!`, `gemm_nt!`, `syrk_lower!`, `trsm_lower!`, `trsm_upper!` (row-major) |
| Jabr (Zig) | MIT | this repository | `native/bench/bench_cases.zig` (row-major) |
| OpenBLAS | BSD-3-Clause | 0.3.29 (Julia's bundled build) | `LinearAlgebra.BLAS` (column-major) |
| BLIS | BSD-3-Clause | 2.0.0 (`blis_jll`) | BLAS interface `dgemm_64_` etc. (column-major) |
| BLASFEO | BSD-2-Clause | 0.1.4 (`blasfeo_jll`, high-performance, panel-major) | native `blasfeo_[ds]gemm_nn/nt`, `syrk_ln`, `trsm_rltn/rutn` |
| Octavian.jl | MIT | 0.3.29 | `matmul!` / `matmul_serial!` |
| Tullio.jl + LoopVectorization.jl | MIT | 0.3.10 + 0.12.178 | `@tullio` with and without `threads=false` |
| StaticArrays.jl | MIT | 1.9.27 | `SMatrix` products (sizes ≤ 32) |
| oneDNN | Apache-2.0 | 3.5.3 (`oneDNN_jll`) | `dnnl_sgemm` (row-major, Float32) |
| XNNPACK | BSD-3-Clause | 2021-06-22 (`XNNPACK_jll`) | fully-connected operator (row-major, Float32) |
| faer | MIT | 0.22.6 (Rust, rayon) | `matmul`, triangular `matmul` (SYRK), `solve_*_triangular_in_place` |
| libxsmm | BSD-3-Clause | 1.17 (`617beb4`, built from source) | JIT kernels from `libxsmm_[ds]mmdispatch` (column-major) |

## Method

`benchmark/compare/compare.jl` drives everything. The in-process adapters live in that file; Jabr's Zig kernels and faer run through small case-driven programs (`native/bench/bench_cases.zig`, `benchmark/compare/faer_bench`) that follow the same protocol:

1. **Warm-up.** One call on fresh inputs.
2. **Accuracy check.** 64 sampled entries are recomputed in Float64 and compared using a scaled error (the difference divided by the sum of the absolute products). The limit is 1e-10 for Float64 and 1e-4 for Float32. For TRSM the check uses the residual of `T·X = B`. Every entry on this page passed, typically at about 1e-16 (Float64) or 1e-7 (Float32).
3. **Calibration.** `reps` is doubled until one sample takes at least `min-ms/2`, then sized so a sample takes about `min-ms` (100 ms here). TRSM is capped at 64 reps because its in-place right-hand side is restored before each sample, outside the timer.
4. **Timing.** 7 samples of `reps` back-to-back calls. The tables show GFLOP/s from the **fastest** sample; the medians are in the raw TSV.
5. **Ordering.** Libraries run one after another, with a 50 ms pause between them so idle worker threads stop spinning.

Problem shapes and FLOP counts match `benchmark/bench_blas3.jl`:

| Kernel | Shape | FLOPs |
|---|---|---|
| GEMM | `m³` | `2·m·n·k` |
| SYRK | `n×k` | `n²·k` |
| TRSM | `n×nrhs` | `n²·nrhs` |

All runs use α = 1 and β = 0. Each library uses its native layout (row-major, column-major or panel-major), so the work done is the same.

### Fairness notes

- **Setup outside the timer.** BLASFEO operands are packed to panel-major once, before timing, which is how BLASFEO is meant to be used. XNNPACK packs its weights (the B matrix) when the operator is created. libxsmm JIT-compiles a kernel per shape, once. All other libraries pack inside every call, as Jabr does.
- **BLASFEO TRSM.** `T·X = B` is solved as `Xᵀ·Tᵀ = Bᵀ` using BLASFEO's right-side kernels. The lower variant (`rltn`) is optimized. The upper variant (`rutn`) and the left-side variants (`llnn`/`lunn`) run at about 6–8 GF/s in this build, as does Float32 SYRK (`ssyrk_ln`); BLASFEO optimizes the variants its factorizations use.
- **Threads.** 4-thread rows use 4 threads in every library. Octavian and Tullio use all Julia threads, so the harness runs Julia with `-t4`. BLASFEO, libxsmm and StaticArrays are single-threaded.
- **Supported cases only.** oneDNN and XNNPACK are Float32 GEMM only here. Octavian, Tullio, StaticArrays and libxsmm are GEMM only. A dash (—) in the tables means "not supported or not applicable".
- **faer's instruction set.** faer is built on stable Rust with `-C target-cpu=native`, which gives its AVX2+FMA kernels. Its AVX-512 kernels need the `nightly` feature.
- **libxsmm size range.** libxsmm targets small matrices. It is built without a BLAS fallback (`BLAS=0`), so its large-size numbers come from its JIT kernels and are not representative of how it is normally used.
- **Noise.** This is a 4-core laptop with frequency scaling, and the snapshot is a single run. Two 4-thread rows were clearly perturbed in this run, with both the fastest and the median sample slow. An earlier full run measured 143 GF/s for OpenBLAS Float64 `gemm_nt` 1024³ (74.7 here) and 233 GF/s for Jabr (Zig) Float32 `gemm_nn` 1024³ (151 here).

## Running

```sh
julia --project=benchmark/compare -e 'using Pkg; Pkg.instantiate()'
# optional: libxsmm 1.17 built from source (GCC 15+ needs -std=gnu17)
#   make STATIC=0 BLAS=0 ECFLAGS=-std=gnu17 && export JABR_LIBXSMM=$PWD/lib/libxsmm.so
JABR_ZIG=zig julia -t4 --project=benchmark/compare benchmark/compare/compare.jl \
    --suite=default --min-ms=100 --rounds=7 --out=results.tsv
julia -t4 --project=benchmark/compare benchmark/compare/compare.jl --suite=small --threads=1
```

`--suite=full` adds 2048-sized cases. `--libs=`, `--types=` and `--threads=` restrict a run. Zig 0.17+ and Cargo are needed for the Zig and faer runners; if either is missing, that library is skipped with a warning.

## Results (2026-12-29)

The machine is an Intel Core i5-1135G7 (Tiger Lake, 4 cores / 8 threads, AVX-512) running Julia 1.12.6 with 4 threads; settings `--min-ms=100 --rounds=7`. Numbers are GFLOP/s (higher is better), and the fastest library in each row is in bold. Raw data: `benchmark/compare/results/2026-12-29-default.tsv` and `2026-12-29-small.tsv`.

### Default suite (128³–1024³)

#### 1 thread Float64 (GFLOP/s, higher is better)

| Kernel | Size | Jabr (Julia) | OpenBLAS | BLIS | BLASFEO | Octavian | Tullio | libxsmm | Jabr (Zig) | faer |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gemm_nn | 128³ | 39.0 | 52.4 | 47.4 | 58.2 | 58.5 | 58.8 | **59.4** | 51.2 | 57.8 |
| gemm_nn | 256³ | 44.7 | 53.6 | 51.6 | 57.8 | 58.0 | 58.1 | **58.6** | 54.4 | 57.4 |
| gemm_nn | 512³ | 46.8 | 53.5 | 52.9 | **57.4** | 55.2 | 56.2 | 49.0 | 52.6 | 55.0 |
| gemm_nn | 1024³ | 48.1 | **55.3** | 53.9 | 43.9 | 54.1 | 33.3 | 21.1 | 53.1 | 53.8 |
| gemm_nt | 128³ | 49.1 | 51.2 | 47.4 | 57.7 | 57.8 | 57.1 | **58.4** | 49.2 | 57.4 |
| gemm_nt | 256³ | 50.1 | 52.6 | 52.0 | 57.5 | 57.1 | 57.0 | **57.5** | 55.3 | 56.9 |
| gemm_nt | 512³ | 48.9 | 52.2 | 51.9 | **56.8** | 53.3 | 44.5 | 37.0 | 53.2 | 49.1 |
| gemm_nt | 1024³ | 48.7 | **53.9** | 52.6 | 51.7 | 52.3 | 26.2 | 16.9 | 53.0 | 45.3 |
| syrk_lower | 256×128 | 33.5 | 45.7 | 47.7 | **58.1** | — | — | — | 36.2 | 47.6 |
| syrk_lower | 512×256 | 42.4 | 49.8 | 51.5 | **58.7** | — | — | — | 43.2 | 50.4 |
| syrk_lower | 1024×512 | 42.9 | 51.4 | 52.1 | **57.4** | — | — | — | 44.2 | 44.7 |
| trsm_lower | 512×64 | 37.0 | 26.7 | 29.9 | **60.2** | — | — | — | 24.5 | 46.1 |
| trsm_lower | 1024×128 | 39.9 | 35.5 | 37.2 | **56.1** | — | — | — | 32.9 | 47.9 |
| trsm_upper | 512×64 | 35.6 | 26.8 | 30.1 | 8.0 | — | — | — | 26.3 | **46.4** |
| trsm_upper | 1024×128 | 37.3 | 33.0 | 34.9 | 7.4 | — | — | — | 32.2 | **47.5** |

#### 1 thread Float32 (GFLOP/s, higher is better)

| Kernel | Size | Jabr (Julia) | OpenBLAS | BLIS | BLASFEO | Octavian | Tullio | oneDNN | XNNPACK | libxsmm | Jabr (Zig) | faer |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gemm_nn | 128³ | 92.9 | 98.4 | 90.0 | 114.2 | 116.0 | 116.4 | 122.4 | 114.7 | **122.5** | 97.6 | 117.4 |
| gemm_nn | 256³ | 104.9 | 110.1 | 107.8 | 119.8 | 121.7 | 121.5 | 121.1 | 118.1 | **122.6** | 108.1 | 118.8 |
| gemm_nn | 512³ | 104.5 | 112.6 | 111.8 | 120.0 | **121.7** | 121.0 | 119.7 | 116.3 | 120.1 | 111.5 | 117.4 |
| gemm_nn | 1024³ | 101.6 | 109.9 | 108.9 | **113.4** | 112.9 | 102.6 | 113.3 | 110.7 | 84.8 | 105.2 | 111.3 |
| gemm_nt | 128³ | 77.7 | 96.2 | 95.2 | 117.1 | 120.0 | 120.2 | 111.4 | 112.5 | **123.1** | 93.9 | 116.0 |
| gemm_nt | 256³ | 91.2 | 106.8 | 108.7 | 119.9 | 119.4 | 119.0 | 115.3 | 117.6 | **120.9** | 106.7 | 117.9 |
| gemm_nt | 512³ | 98.0 | 110.4 | 111.8 | 119.0 | 114.4 | 118.4 | 115.4 | 116.1 | **119.4** | 111.1 | 113.1 |
| gemm_nt | 1024³ | 99.7 | 108.6 | 111.4 | 113.0 | 113.0 | 77.8 | **115.0** | 109.5 | 61.1 | 106.2 | 97.6 |
| syrk_lower | 256×128 | 56.7 | 86.1 | 85.4 | 8.0 | — | — | — | — | — | 64.5 | **86.2** |
| syrk_lower | 512×256 | 74.6 | 98.2 | **100.9** | 8.0 | — | — | — | — | — | 81.7 | 98.0 |
| syrk_lower | 1024×512 | 82.8 | 104.3 | **105.2** | 7.5 | — | — | — | — | — | 88.2 | 95.0 |
| trsm_lower | 512×64 | 71.8 | 50.6 | 31.2 | 8.2 | — | — | — | — | — | 34.5 | **90.7** |
| trsm_lower | 1024×128 | 86.9 | 69.6 | 52.1 | 8.0 | — | — | — | — | — | 51.8 | **94.3** |
| trsm_upper | 512×64 | 72.9 | 55.4 | 31.1 | 8.2 | — | — | — | — | — | 34.6 | **90.2** |
| trsm_upper | 1024×128 | 85.8 | 71.7 | 51.5 | 8.0 | — | — | — | — | — | 51.9 | **93.2** |

#### 4 threads Float64 (GFLOP/s, higher is better)

| Kernel | Size | Jabr (Julia) | OpenBLAS | BLIS | Octavian | Tullio | Jabr (Zig) | faer |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| gemm_nn | 128³ | 39.8 | 113.1 | 92.0 | **170.3** | 85.5 | 57.7 | 64.5 |
| gemm_nn | 256³ | 83.9 | 141.1 | 124.4 | **157.4** | 87.6 | 96.9 | 96.3 |
| gemm_nn | 512³ | 92.7 | 140.9 | 134.0 | **155.3** | 109.5 | 94.2 | 106.3 |
| gemm_nn | 1024³ | 100.1 | 144.9 | 142.9 | **146.2** | 108.6 | 109.1 | 119.3 |
| gemm_nt | 128³ | 42.2 | 79.3 | 91.4 | **170.9** | 93.1 | 55.9 | 63.0 |
| gemm_nt | 256³ | 90.1 | 132.3 | 118.2 | **152.0** | 83.1 | 98.5 | 92.0 |
| gemm_nt | 512³ | 79.8 | 124.3 | 139.5 | **145.7** | 101.5 | 92.4 | 90.1 |
| gemm_nt | 1024³ | 105.9 | 74.7 | 129.9 | **144.6** | 106.9 | 104.9 | 104.8 |
| syrk_lower | 256×128 | 35.3 | 77.5 | **102.9** | — | — | 52.0 | 71.5 |
| syrk_lower | 512×256 | 47.3 | 111.6 | **112.2** | — | — | 75.0 | 91.0 |
| syrk_lower | 1024×512 | 92.4 | 113.4 | **133.8** | — | — | 95.9 | 86.7 |
| trsm_lower | 512×64 | 29.7 | **70.0** | 54.8 | — | — | 26.4 | 19.0 |
| trsm_lower | 1024×128 | 49.9 | 75.3 | **85.5** | — | — | 42.4 | 53.4 |
| trsm_upper | 512×64 | 28.9 | **70.4** | 54.0 | — | — | 29.5 | 18.4 |
| trsm_upper | 1024×128 | 48.4 | 75.9 | **86.5** | — | — | 40.6 | 51.0 |

#### 4 threads Float32 (GFLOP/s, higher is better)

| Kernel | Size | Jabr (Julia) | OpenBLAS | BLIS | Octavian | Tullio | oneDNN | XNNPACK | Jabr (Zig) | faer |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gemm_nn | 128³ | 69.1 | 142.8 | 139.2 | **320.2** | 172.2 | 288.3 | 282.5 | 101.8 | 98.6 |
| gemm_nn | 256³ | 153.1 | 262.4 | 271.0 | **330.0** | 203.0 | 327.5 | 300.8 | 188.0 | 181.9 |
| gemm_nn | 512³ | 196.3 | 283.0 | 281.9 | **317.4** | 260.2 | 315.7 | 293.2 | 158.2 | 206.6 |
| gemm_nn | 1024³ | 225.1 | 304.0 | 289.7 | **314.7** | 237.2 | 307.4 | 210.7 | 151.0 | 269.5 |
| gemm_nt | 128³ | 48.7 | 130.3 | 138.2 | **329.8** | 151.8 | 185.6 | 275.3 | 93.5 | 89.7 |
| gemm_nt | 256³ | 108.9 | 223.6 | 251.6 | **326.2** | 181.9 | 262.1 | 293.6 | 176.2 | 183.7 |
| gemm_nt | 512³ | 153.7 | 292.5 | 274.2 | **326.8** | 243.4 | 294.3 | 281.8 | 177.2 | 207.5 |
| gemm_nt | 1024³ | 223.1 | **294.8** | 289.5 | 290.3 | 216.8 | 284.9 | 207.4 | 223.5 | 197.3 |
| syrk_lower | 256×128 | 43.2 | 130.4 | **149.9** | — | — | — | — | 78.6 | 114.7 |
| syrk_lower | 512×256 | 79.0 | 159.3 | **248.0** | — | — | — | — | 110.7 | 180.5 |
| syrk_lower | 1024×512 | 119.3 | **264.1** | 251.4 | — | — | — | — | 155.2 | 184.4 |
| trsm_lower | 512×64 | 54.1 | **121.4** | 65.4 | — | — | — | — | 31.5 | 22.4 |
| trsm_lower | 1024×128 | 96.9 | **127.6** | 116.1 | — | — | — | — | 58.2 | 83.5 |
| trsm_upper | 512×64 | 51.1 | **98.8** | 59.5 | — | — | — | — | 35.8 | 22.1 |
| trsm_upper | 1024×128 | 96.2 | **137.5** | 122.1 | — | — | — | — | 59.9 | 82.2 |

### Small matrices (8³–64³, 1 thread)

#### 1 thread Float64 (GFLOP/s, higher is better)

| Kernel | Size | Jabr (Julia) | OpenBLAS | BLIS | BLASFEO | Octavian | Tullio | StaticArrays | libxsmm | Jabr (Zig) | faer |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gemm_nn | 8³ | 2.6 | 15.7 | 0.3 | 2.8 | 41.4 | 41.2 | 30.5 | **51.4** | 9.6 | 23.3 |
| gemm_nn | 16³ | 8.5 | 42.7 | 2.3 | 16.4 | 53.1 | 50.7 | 38.5 | **55.2** | 22.4 | 39.2 |
| gemm_nn | 32³ | 18.4 | 52.6 | 12.4 | 42.4 | 53.9 | 54.5 | 44.5 | **57.1** | 33.9 | 54.0 |
| gemm_nn | 64³ | 28.4 | 53.8 | 34.8 | 55.8 | 58.7 | 58.6 | — | **60.1** | 42.2 | 56.9 |
| gemm_nt | 8³ | 2.7 | 20.6 | 0.3 | 2.9 | 42.8 | 47.8 | 19.8 | **52.6** | 9.1 | 22.8 |
| gemm_nt | 16³ | 14.2 | 47.3 | 2.4 | 17.0 | **58.3** | 51.2 | 30.7 | 56.7 | 21.5 | 38.6 |
| gemm_nt | 32³ | 31.2 | 54.0 | 12.6 | 42.6 | 56.1 | 55.6 | 34.3 | **57.7** | 33.5 | 53.2 |
| gemm_nt | 64³ | 42.7 | 55.6 | 34.3 | 53.4 | 56.0 | 55.5 | — | **57.4** | 41.6 | 55.9 |

#### 1 thread Float32 (GFLOP/s, higher is better)

| Kernel | Size | Jabr (Julia) | OpenBLAS | BLIS | BLASFEO | Octavian | Tullio | StaticArrays | oneDNN | XNNPACK | libxsmm | Jabr (Zig) | faer |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gemm_nn | 8³ | 2.2 | 17.3 | 0.3 | 2.7 | 38.8 | 41.6 | **65.7** | 2.5 | 19.8 | 57.5 | 5.9 | 26.9 |
| gemm_nn | 16³ | 16.4 | 75.9 | 2.1 | 20.4 | 107.9 | 98.9 | 73.5 | 17.2 | 73.6 | **121.2** | 33.7 | 71.9 |
| gemm_nn | 32³ | 51.6 | 111.1 | 14.9 | 74.4 | 114.4 | 112.6 | 85.8 | 72.0 | 100.2 | **120.3** | 56.2 | 92.6 |
| gemm_nn | 64³ | 82.8 | 117.2 | 54.7 | 108.0 | 118.0 | 117.3 | — | 108.1 | 103.3 | **121.3** | 76.7 | 108.9 |
| gemm_nt | 8³ | 2.0 | 11.8 | 0.3 | 2.9 | 46.0 | 47.9 | 38.1 | 4.9 | 21.5 | **51.9** | 5.1 | 26.9 |
| gemm_nt | 16³ | 11.8 | 79.9 | 2.1 | 20.2 | 103.0 | 110.3 | 30.8 | 12.2 | 73.0 | **120.3** | 28.8 | 71.9 |
| gemm_nt | 32³ | 34.0 | 111.7 | 15.3 | 74.7 | 115.2 | 114.0 | 68.6 | 39.0 | 101.1 | **120.9** | 50.8 | 92.8 |
| gemm_nt | 64³ | 58.5 | 118.3 | 57.2 | 109.0 | 119.2 | 118.9 | — | 66.5 | 103.9 | **121.5** | 73.1 | 108.9 |

## Takeaways for Jabr

- **Medium and large GEMM on 1 thread is competitive.** In Float64, Jabr (Zig) reaches 49–55 GF/s and Jabr (Julia) 39–50 GF/s, against 54–59 for the best libraries. In Float32, Jabr trails the best by 7–24% (Zig) and 10–37% (Julia).
- **Jabr (Julia)'s 1-thread TRSM beats OpenBLAS and BLIS.** It reaches 36–40 GF/s in Float64 and 72–87 in Float32, but faer (46–48 / 90–94) and BLASFEO's lower solve (56–60) are faster. Jabr (Zig) TRSM trails Jabr (Julia) by 18–52%.
- **SYRK trails the fastest library by 16–42%.** BLASFEO leads in Float64; BLIS, OpenBLAS and faer lead in Float32.
- **Scaling to 4 threads is the largest gap.** On Float64 GEMM at 4 threads, Jabr reaches 40–110 GF/s against 145–171 for Octavian and about 140 for OpenBLAS and BLIS at 512³–1024³. Jabr's 4-thread TRSM runs at 40–65% of OpenBLAS's speed.
- **Small matrices are a weak spot.** At 8³ Jabr (Julia) runs at 2–3 GF/s and Jabr (Zig) at 5–10, against 39–58 for libxsmm, Octavian and Tullio. Jabr packs operands on every call, and at these sizes packing dominates the run time. A small-matrix path that skips packing is the obvious next step.
