# Benchmarking

## Running

Build the native Zig benchmark binary, then run the combined Julia/Zig/OpenBLAS
comparison:

```sh
cd native && zig build bench -Doptimize=ReleaseFast && cd ..
JULIA_NUM_THREADS=4 julia --startup-file=no --project=. benchmark/bench_blas3.jl
JULIA_NUM_THREADS=4 julia --startup-file=no --project=. benchmark/bench_blas3.jl --full
```

The script:

1. auto-relaunches with `JULIA_NUM_THREADS=4` if needed;
2. runs the native Zig benchmark binary (`native/zig-out/bin/bench_blas3`, or
   `JABR_ZIG_BENCH=<path>`) and parses its TSV output;
3. runs the pure-Julia kernels (`Jabr.JuliaBlas3`) and OpenBLAS
   (`LinearAlgebra.BLAS`, standard library only) at **1 and 4 threads**;
4. records the minimum of 3/7/15 repetitions depending on operation size and
   reports milliseconds, GFLOP/s, and time ratios to OpenBLAS.

Both native implementations run single-threaded or with up to 4 threads via
their workspace/threads arguments. The thread count in each section heading (and the Threads selector) is the
requested count:
the kernels never use more workers than they have row blocks (96 rows for
GEMM/SYRK), so small problems and TRSM's short trailing updates may run on
fewer. OpenBLAS is used only as a benchmark
reference through Julia's standard library; it is not a package dependency of
Jabr.

## Recorded full snapshot

Environment: Intel Core i5-1135G7 (4 cores / 8 threads, AVX2/AVX-512),
Julia 1.12.6, Zig 0.17.0, Linux x86-64.

Use the selectors to switch the thread count, number type, and language.

### 1 thread Float64

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | Julia GF/s | Zig GF/s | OpenBLAS GF/s | Julia/OpenBLAS | Zig/OpenBLAS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemm_nn | 128³ | 0.100 | 0.076 | 0.075 | 41.8 | 54.8 | 55.6 | 1.33x | 1.01x |
| gemm_nn | 256³ | 0.676 | 0.570 | 0.578 | 49.6 | 58.9 | 58.0 | 1.17x | 0.98x |
| gemm_nn | 512³ | 5.145 | 4.712 | 4.695 | 52.2 | 57.0 | 57.2 | 1.10x | 1.00x |
| gemm_nn | 1024³ | 41.603 | 37.708 | 37.469 | 51.6 | 57.0 | 57.3 | 1.11x | 1.01x |
| gemm_nn | 2048³ | 334.917 | 329.893 | 295.674 | 51.3 | 52.1 | 58.1 | 1.13x | 1.12x |
| syrk_lower | 256×128 | 0.216 | 0.217 | 0.181 | 38.8 | 38.7 | 46.3 | 1.19x | 1.19x |
| syrk_lower | 512×256 | 1.451 | 1.446 | 1.305 | 46.3 | 46.4 | 51.4 | 1.11x | 1.11x |
| trsm_lower | 512×64 | 0.456 | 0.640 | 0.630 | 36.8 | 26.2 | 26.6 | 0.72x | 1.02x |
| trsm_upper | 512×64 | 0.464 | 0.687 | 0.616 | 36.1 | 24.4 | 27.2 | 0.75x | 1.12x |

### 1 thread Float32

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | Julia GF/s | Zig GF/s | OpenBLAS GF/s | Julia/OpenBLAS | Zig/OpenBLAS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemm_nn | 128³ | 0.040 | 0.045 | 0.040 | 106.1 | 92.3 | 105.9 | 1.00x | 1.15x |
| gemm_nn | 256³ | 0.295 | 0.320 | 0.291 | 113.6 | 105.0 | 115.2 | 1.01x | 1.10x |
| gemm_nn | 512³ | 2.429 | 2.295 | 2.449 | 110.5 | 117.0 | 109.6 | 0.99x | 0.94x |
| gemm_nn | 1024³ | 21.578 | 19.909 | 19.906 | 99.5 | 107.9 | 107.9 | 1.08x | 1.00x |
| gemm_nn | 2048³ | 173.556 | 158.953 | 154.377 | 99.0 | 108.1 | 111.3 | 1.12x | 1.03x |
| syrk_lower | 256×128 | 0.140 | 0.127 | 0.095 | 60.1 | 66.0 | 88.3 | 1.47x | 1.34x |
| syrk_lower | 512×256 | 0.840 | 0.786 | 0.654 | 79.9 | 85.4 | 102.6 | 1.28x | 1.20x |
| trsm_lower | 512×64 | 0.222 | 0.522 | 0.327 | 75.7 | 32.1 | 51.3 | 0.68x | 1.60x |
| trsm_upper | 512×64 | 0.223 | 0.524 | 0.302 | 75.2 | 32.0 | 55.6 | 0.74x | 1.74x |

### 4 thread Float64

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | Julia GF/s | Zig GF/s | OpenBLAS GF/s | Julia/OpenBLAS | Zig/OpenBLAS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemm_nn | 128³ | 0.129 | 0.065 | 0.057 | 32.5 | 64.6 | 73.3 | 2.26x | 1.13x |
| gemm_nn | 256³ | 0.578 | 0.390 | 0.335 | 58.1 | 86.1 | 100.0 | 1.72x | 1.16x |
| gemm_nn | 512³ | 4.124 | 2.936 | 2.437 | 65.1 | 91.4 | 110.1 | 1.69x | 1.20x |
| gemm_nn | 1024³ | 15.692 | 13.528 | 10.351 | 136.9 | 158.7 | 207.5 | 1.52x | 1.31x |
| gemm_nn | 2048³ | 120.689 | 104.040 | 87.319 | 142.3 | 165.1 | 196.7 | 1.38x | 1.19x |
| syrk_lower | 256×128 | 0.208 | 0.134 | 0.090 | 40.4 | 62.7 | 93.7 | 2.32x | 1.49x |
| syrk_lower | 512×256 | 1.165 | 0.661 | 0.548 | 57.6 | 101.5 | 122.4 | 2.13x | 1.21x |
| trsm_lower | 512×64 | 0.506 | 0.522 | 0.222 | 33.2 | 32.1 | 75.7 | 2.28x | 2.36x |
| trsm_upper | 512×64 | 0.513 | 0.581 | 0.215 | 32.7 | 28.9 | 78.0 | 2.39x | 2.70x |

### 4 thread Float32

| Kernel | Size | Julia ms | Zig ms | OpenBLAS ms | Julia GF/s | Zig GF/s | OpenBLAS GF/s | Julia/OpenBLAS | Zig/OpenBLAS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemm_nn | 128³ | 0.039 | 0.036 | 0.036 | 107.0 | 115.2 | 115.3 | 1.08x | 1.00x |
| gemm_nn | 256³ | 0.224 | 0.140 | 0.176 | 149.9 | 238.9 | 190.6 | 1.27x | 0.80x |
| gemm_nn | 512³ | 1.531 | 1.158 | 1.235 | 175.3 | 231.8 | 217.4 | 1.24x | 0.94x |
| gemm_nn | 1024³ | 11.208 | 10.790 | 5.080 | 191.6 | 199.0 | 422.7 | 2.21x | 2.12x |
| gemm_nn | 2048³ | 56.934 | 52.733 | 43.188 | 301.7 | 325.8 | 397.8 | 1.32x | 1.22x |
| syrk_lower | 256×128 | 0.158 | 0.086 | 0.054 | 53.0 | 97.8 | 154.9 | 2.92x | 1.58x |
| syrk_lower | 512×256 | 0.730 | 0.383 | 0.302 | 91.9 | 175.2 | 222.3 | 2.42x | 1.27x |
| trsm_lower | 512×64 | 0.279 | 0.472 | 0.128 | 60.1 | 35.6 | 131.2 | 2.18x | 3.69x |
| trsm_upper | 512×64 | 0.280 | 0.448 | 0.122 | 60.0 | 37.5 | 137.8 | 2.30x | 3.68x |
