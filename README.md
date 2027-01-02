# Jabr

[![Docs](https://img.shields.io/badge/docs-online-blue)](https://mohdibntarek.github.io/Jabr/)
[![CI](https://github.com/mohdibntarek/Jabr/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mohdibntarek/Jabr/actions/workflows/ci.yml)

---

[![Julia 1.12+](https://img.shields.io/badge/Julia-1.12%2B-9558B2?logo=julia&logoColor=white)](docs/julia/index.md) ![|](docs/assets/badge-separator.svg) [![Zig 0.17+](https://img.shields.io/badge/Zig-0.17%2B-F7A41D?logo=zig&logoColor=white)](docs/zig/index.md) ![|](docs/assets/badge-separator.svg) [![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](docs/python/index.md) ![|](docs/assets/badge-separator.svg) [![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white)](docs/typescript/index.md) ![|](docs/assets/badge-separator.svg) [![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=black)](docs/javascript/index.md) ![|](docs/assets/badge-separator.svg) [![WebAssembly](https://img.shields.io/badge/WebAssembly-654FF0?logo=webassembly&logoColor=white)](docs/webassembly/index.md) ![|](docs/assets/badge-separator.svg) [![R 4.1+](https://img.shields.io/badge/R-4.1%2B-276DC3?logo=r&logoColor=white)](docs/r/index.md) ![|](docs/assets/badge-separator.svg) [![Go 1.22+](https://img.shields.io/badge/Go-1.22%2B-00ADD8?logo=go&logoColor=white)](docs/go/index.md) ![|](docs/assets/badge-separator.svg) [![Rust 1.70+](https://img.shields.io/badge/Rust-1.70%2B-000000?logo=rust&logoColor=white)](docs/rust/index.md) ![|](docs/assets/badge-separator.svg) [![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](docs/cpp/index.md) ![|](docs/assets/badge-separator.svg) [![C# / .NET 8+](https://img.shields.io/badge/C%23%20%2F%20.NET-8%2B-512BD4?logo=dotnet&logoColor=white)](docs/csharp/index.md) ![|](docs/assets/badge-separator.svg) [![Java 22+](https://img.shields.io/badge/Java-22%2B-ED8B00?logo=openjdk&logoColor=white)](docs/java/index.md) ![|](docs/assets/badge-separator.svg) [![Kotlin 1.9+](https://img.shields.io/badge/Kotlin-1.9%2B-7F52FF?logo=kotlin&logoColor=white)](docs/kotlin/index.md) ![|](docs/assets/badge-separator.svg) [![Swift 5.9+](https://img.shields.io/badge/Swift-5.9%2B-F05138?logo=swift&logoColor=white)](docs/swift/index.md) ![|](docs/assets/badge-separator.svg) [![Fortran 2008 / LFortran](https://img.shields.io/badge/Fortran-2008%20%2F%20LFortran-734F96)](docs/fortran/index.md) ![|](docs/assets/badge-separator.svg) [![F#](https://img.shields.io/badge/F%23-.NET-378BBA?logo=fsharp&logoColor=white)](docs/fsharp/index.md) ![|](docs/assets/badge-separator.svg) [![Mojo 1.3+](https://img.shields.io/badge/Mojo-1.3%2B-FF4C1F)](docs/mojo/index.md)

**Jabr** is a self-contained, high-performance matrix algebra library
implemented independently in Julia and Zig, with Python, R, TypeScript,
JavaScript, WebAssembly, Go, Rust, C++, C#/.NET, Java, Kotlin/JVM, Swift,
Fortran, F#, and Mojo bindings to the Zig implementation. BLAS levels 1–3,
dense and sparse factorizations, and eigen/SVD decompositions are implemented
from scratch; no host BLAS or LAPACK library is called.

For background on Jabr, read the [blog post](https://mohdibntarek.github.io/quarto_blog/posts/jabr/index.html).

## Documentation

Full installation instructions, quick-start guides, API references, BLAS and
factorization coverage, and complete runnable examples live in the
[documentation](docs/index.md).

Language guides:
[Julia](docs/julia/index.md) ·
[Zig](docs/zig/index.md) ·
[Python](docs/python/index.md) ·
[TypeScript](docs/typescript/index.md) ·
[JavaScript](docs/javascript/index.md) ·
[WebAssembly](docs/webassembly/index.md) ·
[R](docs/r/index.md) ·
[Go](docs/go/index.md) ·
[Rust](docs/rust/index.md) ·
[C++](docs/cpp/index.md) ·
[C#/.NET](docs/csharp/index.md) ·
[Java](docs/java/index.md) ·
[Kotlin](docs/kotlin/index.md) ·
[Swift](docs/swift/index.md) ·
[Fortran](docs/fortran/index.md) ·
[F#](docs/fsharp/index.md) ·
[Mojo](docs/mojo/index.md)

Reference:
[C ABI](docs/capi.md) ·
[Architecture](docs/architecture.md) ·
[Kernel design](docs/kernel-design.md) ·
[Benchmarking](docs/benchmarking.md) ·
[Project notes](docs/index.md#project-notes)

## Repository structure

```text
Project.toml, src/, test/, ext/   Julia package
native/                           Zig library, C ABI, header and build.zig
pyproject.toml, setup.py, python/ Python package and build hook
package.json, typescript/         TypeScript/JavaScript package and jabr.wasm
r/                                R source package
go/, rust/, cpp/                  Go, Rust and header-only C++ wrappers
csharp/, fsharp/                  .NET and F# projects
java/                             Java/Kotlin JVM wrapper (Maven)
swift/                            SwiftPM package
fortran/, mojo/                   Fortran CMake package and Mojo bindings
docs/, scripts/, examples/        Markdown sources, docs tooling and examples
benchmark/                        Benchmark harnesses, comparison runs and results
```

The root layout keeps the Julia, Python and npm entry points in place while
each other language owns its package directory. See
[Repository architecture](docs/architecture.md) for the full module map.

## Performance

<a href="https://mohdibntarek.github.io/Jabr/julia/benchmarking.html#summary">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmark/compare/results/summary-dark.svg">
  <img alt="Geometric-mean Float64 GEMM speed of Jabr and other libraries relative to OpenBLAS at 4 threads, on the two most recently benchmarked machines side by side" src="benchmark/compare/results/summary-light.svg">
</picture>
</a>

<a href="https://mohdibntarek.github.io/Jabr/julia/benchmarking.html#summary">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmark/compare/results/cholesky-dark.svg">
  <img alt="Geometric-mean Float64 dense Cholesky speed of Jabr and other libraries relative to LAPACK at 4 threads, on the two most recently benchmarked machines side by side" src="benchmark/compare/results/cholesky-light.svg">
</picture>
</a>

<a href="https://mohdibntarek.github.io/Jabr/julia/benchmarking.html#summary">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmark/compare/results/sparse-cholesky-dark.svg">
  <img alt="Geometric-mean Float64 sparse Cholesky speed of Jabr and other libraries relative to SuiteSparse CHOLMOD at 1 thread, on the two most recently benchmarked machines side by side" src="benchmark/compare/results/sparse-cholesky-light.svg">
</picture>
</a>

One figure per operation: `Float64` GEMM relative to OpenBLAS and dense
Cholesky relative to LAPACK (both at 4 threads), shown for the latest runs of
the two most recently benchmarked machines side by side on a shared scale, and
sparse Cholesky relative to SuiteSparse's CHOLMOD (at 1 thread, with multi-thread
results available in the interactive chart) for the two most recently benchmarked
machines with sparse results. Each panel names
the machine and the Jabr commit. Click any figure for the interactive
per-kernel breakdown (including SYRK, TRSM, dense factorizations and sparse
Cholesky, LDLᵀ, LU and QR) with every recorded machine, or see
[Benchmarking](docs/benchmarking.md) for the methodology.

### Contributing benchmark results

Results from other machines are welcome. From a clean checkout of `main` on an
otherwise idle machine, run:

```sh
export JABR_ZIG=/path/to/zig-0.17
cd native && $JABR_ZIG build lib -Doptimize=ReleaseFast -Dtypes=f32,f64,c32,c64 && cd ..
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=benchmark/compare -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no benchmark/compare/record.jl --label="<CPU>"
```

Then open a pull request with the new `benchmark/compare/results/<machine>/`
run directory and the regenerated `results/index.json`, `summary.json`,
`summary-*.svg`, `cholesky-*.svg` and `sparse-cholesky-*.svg`. The run records hardware, OS and the Jabr commit, and nothing
personally identifying. See
[Contributing benchmark results](docs/benchmarking.md#contributing-benchmark-results)
for prerequisites (Zig 0.17, optionally Rust for faer), options and tips for
reliable numbers.

## License

MIT — see [`LICENSE`](LICENSE). Copyright © 2026 Mohamed Tarek.
