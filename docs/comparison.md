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
3. **Calibration.** `reps` is doubled until one sample takes at least `min-ms/2`, then sized so a sample takes about `min-ms` (100 ms in the command below). TRSM is capped at 64 reps because its in-place right-hand side is restored before each sample, outside the timer.
4. **Timing.** 7 samples of `reps` back-to-back calls. The report shows GFLOP/s from the **fastest** sample; the medians are in the raw TSV.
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
- **Supported cases only.** oneDNN and XNNPACK are Float32 GEMM only here. Octavian, Tullio, StaticArrays and libxsmm are GEMM only. A dash (—) in the report means "not supported or not applicable".
- **faer's instruction set.** faer is built on stable Rust with `-C target-cpu=native`, which gives its AVX2+FMA kernels. Its AVX-512 kernels need the `nightly` feature.
- **libxsmm size range.** libxsmm targets small matrices. It is built without a BLAS fallback (`BLAS=0`), so its large-size numbers come from its JIT kernels and are not representative of how it is normally used.
- **Noise.** On a 4-core laptop with frequency scaling, 4-thread rows can vary a lot between runs. Compare several runs before drawing conclusions.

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
