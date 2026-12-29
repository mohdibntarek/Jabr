# Jabr documentation

> **This repository is fully vibe coded.** All implementations were written from scratch using only permissively licensed sources and academic literature; no copyleft or non-permissively licensed software was consulted or copied.

Jabr is a dependency-free matrix algebra library in Julia and Zig. It contains independent native BLAS-3 implementations in both languages (GEMM,
SYRK, TRSM), their tests, benchmarks against OpenBLAS and each other at 1 and 4
threads, and dependency-free docs/CI. Source code: https://github.com/mohdibntarek/Jabr

## Guides

- [Architecture](architecture.md) — repository layout, Julia/Zig modules,
  workspaces, threading, and the generic scalar protocol.
- [BLAS-3 kernels](blas3.md) — operation contracts, row-major layout, SIMD and
  generic scalar paths, threading, and current limits.
- [Benchmarking](benchmarking.md) — methodology and the full 1/4-thread
  Julia/Zig/OpenBLAS results table.

## Quick start

```sh
JULIA_NUM_THREADS=4 julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'
cd native && zig build test && zig build bench -Doptimize=ReleaseFast && cd ..
JULIA_NUM_THREADS=4 julia --startup-file=no --project=. benchmark/bench_blas3.jl
julia --startup-file=no scripts/check_docs.jl
```

No runtime packages are required: `Project.toml` has an empty `[deps]` section.
