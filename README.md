# Jabr

[![Docs](https://img.shields.io/badge/docs-online-blue)](https://mohdibntarek.github.io/Jabr/)
[![CI](https://github.com/mohdibntarek/Jabr/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mohdibntarek/Jabr/actions/workflows/ci.yml)

---

[![Julia 1.12+](https://img.shields.io/badge/Julia-1.12%2B-9558B2?logo=julia&logoColor=white)](docs/julia/index.md) ![|](docs/assets/badge-separator.svg) [![Zig 0.17+](https://img.shields.io/badge/Zig-0.17%2B-F7A41D?logo=zig&logoColor=white)](docs/zig/index.md) ![|](docs/assets/badge-separator.svg) [![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](docs/python/index.md) ![|](docs/assets/badge-separator.svg) [![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white)](docs/typescript/index.md) ![|](docs/assets/badge-separator.svg) [![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=black)](docs/javascript/index.md) ![|](docs/assets/badge-separator.svg) [![WebAssembly](https://img.shields.io/badge/WebAssembly-654FF0?logo=webassembly&logoColor=white)](docs/webassembly/index.md) ![|](docs/assets/badge-separator.svg) [![R 4.1+](https://img.shields.io/badge/R-4.1%2B-276DC3?logo=r&logoColor=white)](docs/r/index.md) ![|](docs/assets/badge-separator.svg) [![Go 1.22+](https://img.shields.io/badge/Go-1.22%2B-00ADD8?logo=go&logoColor=white)](docs/go/index.md) ![|](docs/assets/badge-separator.svg) [![Rust 1.70+](https://img.shields.io/badge/Rust-1.70%2B-000000?logo=rust&logoColor=white)](docs/rust/index.md) ![|](docs/assets/badge-separator.svg) [![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](docs/cpp/index.md) ![|](docs/assets/badge-separator.svg) [![C# / .NET 8+](https://img.shields.io/badge/C%23%20%2F%20.NET-8%2B-512BD4?logo=dotnet&logoColor=white)](docs/csharp/index.md) ![|](docs/assets/badge-separator.svg) [![Java 22+](https://img.shields.io/badge/Java-22%2B-ED8B00?logo=openjdk&logoColor=white)](docs/java/index.md) ![|](docs/assets/badge-separator.svg) [![Kotlin 1.9+](https://img.shields.io/badge/Kotlin-1.9%2B-7F52FF?logo=kotlin&logoColor=white)](docs/kotlin/index.md) ![|](docs/assets/badge-separator.svg) [![Swift 5.9+](https://img.shields.io/badge/Swift-5.9%2B-F05138?logo=swift&logoColor=white)](docs/swift/index.md) ![|](docs/assets/badge-separator.svg) [![Fortran 2008 / LFortran](https://img.shields.io/badge/Fortran-2008%20%2F%20LFortran-734F96)](docs/fortran/index.md) ![|](docs/assets/badge-separator.svg) [![F#](https://img.shields.io/badge/F%23-.NET-378BBA?logo=fsharp&logoColor=white)](docs/fsharp/index.md) ![|](docs/assets/badge-separator.svg) [![Mojo 1.3+](https://img.shields.io/badge/Mojo-1.3%2B-FF4C1F)](docs/mojo/index.md)

**Jabr** is a self-contained matrix algebra library for Julia and Zig, with
Python, R, TypeScript, JavaScript, WebAssembly, Go, Rust, C++, C#/.NET, Java,
Kotlin/JVM, Swift, Fortran, F# and Mojo bindings to the Zig implementation. It implements BLAS
levels 1–3 and dense matrix factorizations from scratch in both languages, so
it never calls a host BLAS or LAPACK library.

- **Julia:** matrix types with row- or column-major storage, `*`, `\`, `/`,
  dense factorizations, `Jabr.BLAS`, and optional Julia `LinearAlgebra`
  integration.
- **Zig:** native matrices, vectors, views, packed matrices, workspace
  methods and top-level `jabr.api` calls, dense factorization objects, and
  low-level flat-buffer kernels, with a Julia `LinearAlgebra`-style API.
- **Python:** NumPy-style bindings over the Zig kernels (`jabr.array`,
  `@`/`matmul`, `solve`, `cholesky`, factor objects) that interoperate with
  NumPy, SciPy and other common Python linear algebra libraries.
- **TypeScript, JavaScript and WebAssembly:** one high-level API with both
  Julia `LinearAlgebra`-style and NumPy-style interfaces, over two backends
  chosen when loading: the standalone WASI-compiled `jabr.wasm` module
  (WebAssembly frontend) for browsers and any JavaScript runtime, or native
  `libjabr` through its C ABI for backend code. Ships ESM/CJS bundles and
  TypeScript declarations.
- **R:** Julia `LinearAlgebra`-style functional bindings (`jabr_mul`,
  `jabr_ldiv`, `jabr_rdiv`, factor objects, norms and determinants) and a
  NumPy-style API (`jabr_numpy$matmul`, `solve`, `qr`, `cholesky`, ...) over
  the Zig kernels on plain R matrices, plus complete BLAS levels 1–3.
- **C and other languages:** `libjabr` and `jabr.h` expose the Zig
  implementation through a C ABI. Go, Rust, header-only C++17, C#/.NET,
  Java, Kotlin/JVM, Swift, Fortran (GNU Fortran and LFortran), F# and Mojo
  wrappers build on it with both Julia `LinearAlgebra`-style and NumPy-style
  APIs and automatic Zig builds on any architecture.

📖 **Documentation:** https://mohdibntarek.github.io/Jabr/

## Repository layout

Jabr keeps the root-hosted packages at the repository root and gives every
other language its own self-contained package root:

```text
Project.toml              # Julia package root (required by Pkg.jl)
src/, test/, ext/         # Julia entry point, tests and extensions
native/                   # Shared Zig library and C ABI (build.zig, include/jabr.h)
pyproject.toml, setup.py  # Python root install entry point
package.json              # npm/TypeScript root install entry point
python/                   # Python package and build hook
r/                        # R package root (DESCRIPTION, NAMESPACE, R/, src/)
typescript/               # TypeScript/JavaScript package, bundles and jabr.wasm
go/                       # Go module (go.mod)
rust/                     # Rust crate (Cargo.toml)
cpp/                      # C++ CMake package
csharp/, fsharp/          # .NET projects
java/                     # Maven project (pom.xml); also used from Kotlin/JVM
swift/                    # SwiftPM package (Package.swift)
fortran/                  # Fortran CMake package
mojo/                     # Mojo package and automatic Zig runner
docs/, scripts/, examples/
```

The root files are intentional: Julia's `Pkg` expects `Project.toml`,
`src/`, and `test/` at the package root, `pip install .` uses the root
Python metadata, and `npm install .` uses the root `package.json`. R's
`R CMD build`/`INSTALL` expects `DESCRIPTION` and friends at the root of
`r/`, while Go, Rust, C++, .NET, Java, Swift, Fortran, and Mojo each keep
their native package manifest in their own directory. Every wrapper locates
or builds the shared `native/` library with Zig (all scalar types by default
for language bindings, while the bare Zig build defaults to `f32,f64`).

## Performance

<a href="https://mohdibntarek.github.io/Jabr/julia/benchmarking.html#summary">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmark/compare/results/summary-dark.svg">
  <img alt="Geometric-mean GEMM speed of Jabr and other libraries relative to OpenBLAS at 1 and 4 threads" src="benchmark/compare/results/summary-light.svg">
</picture>
</a>

GEMM speed relative to OpenBLAS for the most recently recorded run; the figure
names the machine and the Jabr commit. Click it for the interactive per-kernel
breakdown (including SYRK, TRSM and dense factorizations) with every recorded
machine, or see [Benchmarking](docs/benchmarking.md) for the methodology.

### Contributing benchmark results

Results from other machines are welcome. From a clean checkout of `main` on an
otherwise idle machine, run:

```sh
export JABR_ZIG=/path/to/zig-0.17
cd native && $JABR_ZIG build lib -Doptimize=ReleaseFast -Dtypes=f32,f64,c32,c64 && cd ..
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=benchmark/compare -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no benchmark/compare/record.jl --label="<CPU> (<desktop/laptop/server>)"
```

Then open a pull request with the new `benchmark/compare/results/<machine>/`
run directory and the regenerated `results/index.json`, `summary.json` and
`summary-*.svg`. The run records hardware, OS and the Jabr commit, and nothing
personally identifying. See
[Contributing benchmark results](docs/benchmarking.md#contributing-benchmark-results)
for prerequisites (Zig 0.17, optionally Rust for faer), options and tips for
reliable numbers.

## Quick start: Julia

Requires **Julia 1.12+** and **git 2.29+**.

```sh
git clone https://github.com/mohdibntarek/Jabr.git
cd Jabr
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
```

```julia
using Jabr

A = ColMajorMatrix([1.0 2.0 3.0; 4.0 5.0 6.0])   # 2×3
B = RowMajorMatrix([1.0 0.0; 0.0 1.0; 1.0 1.0])   # 3×2
C = A * B
println(Matrix(C))                                # [4.0 5.0; 10.0 11.0]
```

From another Julia project, install the clone by path instead:

```julia
using Pkg
Pkg.develop(path="/path/to/Jabr")
using Jabr
```

The pure-Julia kernels work out of the box. To enable the `Jabr.Zig` matrix
family with **Zig 0.17+**, write your active project's
`LocalPreferences.toml` **before loading `Jabr`** (see
[`examples/LocalPreferences.toml`](examples/LocalPreferences.toml) for a
commented, copyable example):

```toml
[Jabr]
compile_zig = true
zig_types = ["f32", "f64"]
```

Preferences are compile-time settings read when `Jabr` is precompiled, so edit
the file before `using Jabr` / `Pkg.precompile()`; changes made after `Jabr` is
loaded require restarting Julia. With `compile_zig = true`, loading or
precompiling `Jabr` runs `zig build lib -Dtypes=<zig_types>` in `native/` when
the library is missing, stale, or built for different types; each type set
gets its own build under `native/zig-out/prefs/`. A failed build is reported
as an error but does not stop `Jabr` from loading. `zig_types`
accepts `f16`, `f32`, `f64`, `f80`, `f128`, `c16`, `c32`, `c64`, `c80`, `c128`,
or `"all"` (default `["f32", "f64"]`). `Jabr.Zig.isavailable()` reports whether
`libjabr` can be loaded, `Jabr.Zig.isavailable(T)` whether it was built for
element type `T`, and `Jabr.Zig.compiled_types()` lists the compiled tags.
`ENV["JABR_LIB"]` can still point at an explicit library path. If the library
or a requested element type was not compiled, Zig operations throw an error
explaining how to enable it.

> The repository uses Git's SHA-256 object format, so clone it with the `git`
> CLI rather than `Pkg.add(url=...)`.

See the [Julia quick start](docs/julia/index.md) for the next steps.

## Quick start: Zig

Requires **Zig 0.17+** and **git 2.29+**.

```sh
git clone https://github.com/mohdibntarek/Jabr.git
cd Jabr/native
zig build lib          # Zig default: f32 + f64 + zig-out/include/jabr.h
zig build lib -Dtypes=all   # all scalar types (or a comma-separated tag list)
zig build test         # runs the Zig unit tests
zig build example      # runs native/examples/usage.zig
```

See the [Zig quick start](docs/zig/index.md) for a first program and how to
import Jabr into another Zig project.

## Quick start: Python

Requires **Python 3.9+** and **NumPy**; building `libjabr` needs **Zig 0.17+**
(the package builds it automatically when missing).

```sh
# Any PEP 517 package manager works (pip, uv, Poetry 2, PDM, ...).
cd Jabr
python -m pip install .          # or: pip install ./python
# JABR_TYPES=f32,f64 python -m pip install .   # restrict scalar types (default: all)
```

```python
import numpy as np
import jabr

A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])   # 2×3, row-major
B = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])   # 3×2
C = jabr.matmul(A, B)
print(C)                                            # [[ 4.  5.] [10. 11.]]

# jabr.array is a numpy.ndarray subclass whose @ uses Zig GEMM.
print(jabr.array(A) @ B)

# Dense factorizations: NumPy/SciPy-style functions and Zig factor objects.
F = jabr.CholeskyFactor(A @ A.T + np.eye(2))
print(F.L, F.det(), F.solve(C[:, 0]))
```

The Python package accepts NumPy arrays (zero-copy for representable
row/column-major layouts and strided vectors), PyTorch CPU tensors, SciPy
sparse matrices and other array-like inputs, and returns row-major NumPy
arrays with 0-based pivots/permutations. The install hook bundles `libjabr`
for the local platform or runs `zig build lib` in `native/`; `jabr-build
--types all --force` rebuilds it later, and `JABR_LIB` can point at an
existing library. See the [Python quick start](docs/python/index.md).

## Quick start: TypeScript and JavaScript

Requires **Node.js 18+** (or any WebAssembly runtime for the frontend); the
native backend builds `libjabr` with **Zig 0.17+** automatically like Julia.
The package ships the standalone WASI `jabr.wasm`, so frontend mode needs no
Zig and works on any architecture.

```sh
# Any JavaScript package manager works; from the repository root:
npm install .            # or: pnpm add ., yarn add ., bun add .
# or: npm pack && npm install ./jabr-0.1.0.tgz
npm run build            # optionally rebuild WASM + native lib + bundles (uses Zig if present)
jabr-build --types all --force   # rebuild only Zig artifacts (installed CLI)
```

```js
import { loadJabr } from "jabr"; // or: const { loadJabr } = require("jabr");

// Choose the backend when loading: WASI WebAssembly for frontends/any JS
// runtime, or the native C ABI for Node.js backend code.
const jabr = await loadJabr({ target: "frontend" }); // "backend" or "auto" also work

const A = jabr.rowMajor([[1, 2, 3], [4, 5, 6]]);   // 2×3
const B = jabr.rowMajor([[1, 0], [0, 1], [1, 1]]); // 3×2
console.log(A.mul(B).toArray());                  // [[4, 5], [10, 11]]

const F = jabr.cholesky(jabr.rowMajor([[4, 1], [1, 3]]));
console.log(F.L.toArray(), F.det());              // [[2, 0], [0.5, 1.658...]], 11

// Both APIs are available on the same instance:
// Julia LinearAlgebra style: jabr.mul, jabr.inv, jabr.norm, jabr.BLAS, factors
// NumPy style (jabr.numpy / jabr.np): array, matmul, dot, numpy.linalg
const np = jabr.numpy;
const N = np.array([[4, 1], [1, 3]]);
console.log(np.linalg.det(N), np.linalg.solve(N, [1, 2]).toArray());
```

`loadJabr({ target: "frontend" })` loads the bundled import-free
single-threaded `wasm32-wasi` module; `loadJabr({ target: "backend" })` loads
the regular native `libjabr.so`/`.dylib`/`.dll` build (not WASI: libc/pthreads
with a real OS worker pool for multiple threads) through Koffi and auto-runs
`zig build lib` when it is missing (disable with `autoBuild: false` or
`JABR_AUTO_BUILD=0`, point at a library with `library`/`JABR_LIB`, or choose
scalar types with `types`/`JABR_TYPES`). `target: "auto"` uses WASI in
browsers/workers and prefers native on servers. In bundler-based frontends,
pass the WASM asset (`import wasmUrl from "jabr/wasm?url"` in Vite, or pass
bytes/URL via `{ wasm }`). Environment
variables mirror the other wrappers: `JABR_TYPES`, `JABR_ZIG`, `JABR_LIB`,
`JABR_AUTO_BUILD`, `JABR_REBUILD`, `JABR_NATIVE_DIR`. See the
[TypeScript quick start](docs/typescript/index.md), the
[JavaScript quick start](docs/javascript/index.md), or the
[WebAssembly quick start](docs/webassembly/index.md) for the standalone
`jabr.wasm` frontend.

## Quick start: R

Requires **R 4.1+** with a C compiler and **Zig 0.17+** (the package builds
`libjabr` automatically for the host architecture during installation).

```sh
# Any R package manager works; from the repository root:
R CMD INSTALL r
# or build a source tarball and install it:
R CMD build r
R CMD INSTALL jabr_0.1.0.tar.gz
```

```r
library(jabr)

A <- matrix(c(1, 2, 3, 4, 5, 6), nrow = 2, byrow = TRUE)  # 2 x 3
B <- matrix(c(1, 0, 0, 1, 1, 1), nrow = 3, byrow = TRUE)  # 3 x 2
print(jabr_mul(A, B))                                      # [4 5; 10 11]

M <- matrix(c(4, 1, 1, 3), nrow = 2, byrow = TRUE)
print(jabr_ldiv(M, c(1, 2)))
print(jabr_det(M))                                         # 11
F <- jabr_cholesky(M)
print(F$L)

# NumPy-style API over the same kernels:
print(jabr_numpy$matmul(A, B))
print(jabr_numpy$solve(M, c(1, 2)))
```

The functional R API follows Julia's `LinearAlgebra` syntax
(`jabr_mul`, `jabr_ldiv`, `jabr_rdiv`, `jabr_transpose`, `jabr_adjoint`,
`jabr_cholesky`, `jabr_lu`, `jabr_qr`, ...) and also provides a NumPy-style
compatibility namespace `jabr_numpy` (`matmul`, `dot`, `vdot`, `inner`,
`outer`, `trace`, `cross`, `norm`, `solve`, `inv`, `det`, `slogdet`,
`cholesky`, `qr`, `lu`, `lq`, `ldlt`, `matrix_power`, `multi_dot`, ...) plus
top-level aliases such as `jabr_matmul`, `jabr_solve` and `jabr_slogdet`.
`configure` runs `zig build lib -Dtypes=all` for the native target (or uses
`JABR_LIB` if set), so the same source package works on any architecture
supported by Zig 0.17+. `JABR_ZIG` selects a specific Zig binary and
`JABR_R_TYPES` / `JABR_TYPES` adds extra scalar types. See the
[R quick start](docs/r/index.md).

## Documentation

- **[Documentation home](docs/index.md)** — choose a language guide and browse
  the reference pages.
- **Julia guide:** [quick start](docs/julia/index.md),
  [matrices and views](docs/julia/matrices.md),
  [operations](docs/julia/operations.md),
  [dense factorizations](docs/julia/factorizations.md),
  [explicit BLAS calls](docs/julia/sugar.md),
  [`Jabr.BLAS`](docs/julia/blas.md),
  [low-level kernels](docs/julia/low-level.md), and the
  [full example](docs/julia/examples.md).
- **Zig guide:** [quick start](docs/zig/index.md),
  [matrices, vectors and views](docs/zig/matrices.md),
  [operations](docs/zig/operations.md),
  [dense factorizations](docs/zig/factorizations.md),
  [explicit BLAS calls](docs/zig/sugar.md),
  [low-level kernels](docs/zig/low-level.md), and the
  [full example](docs/zig/examples.md).
- **Python guide:** [quick start](docs/python/index.md),
  [arrays, interop and workspaces](docs/python/arrays.md),
  [operations and BLAS](docs/python/operations.md),
  [dense factorizations](docs/python/factorizations.md),
  [Julia `LinearAlgebra`-inspired API](docs/python/linearalgebra.md), and the
  [full example](docs/python/examples.md).
- **TypeScript guide:** [quick start](docs/typescript/index.md),
  [matrices and views](docs/typescript/matrices.md),
  [operations](docs/typescript/operations.md),
  [NumPy-style API](docs/typescript/numpy.md),
  [`Jabr.BLAS`](docs/typescript/blas.md),
  [dense factorizations](docs/typescript/factorizations.md), and the
  [full example](docs/typescript/examples.md).
- **JavaScript guide:** [quick start](docs/javascript/index.md),
  [matrices and views](docs/javascript/matrices.md),
  [operations](docs/javascript/operations.md),
  [NumPy-style API](docs/javascript/numpy.md),
  [`Jabr.BLAS`](docs/javascript/blas.md),
  [dense factorizations](docs/javascript/factorizations.md), and the
  [full example](docs/javascript/examples.md).
- **WebAssembly guide:** [quick start](docs/webassembly/index.md),
  [matrices and views](docs/webassembly/matrices.md),
  [operations](docs/webassembly/operations.md),
  [NumPy-style API](docs/webassembly/numpy.md),
  [`Jabr.BLAS`](docs/webassembly/blas.md),
  [dense factorizations](docs/webassembly/factorizations.md), and the
  [full example](docs/webassembly/examples.md).
- **R guide:** [quick start](docs/r/index.md),
  [matrices and vectors](docs/r/matrices.md),
  [operations and workspaces](docs/r/operations.md),
  [dense factorizations](docs/r/factorizations.md),
  [BLAS calls](docs/r/blas.md),
  [NumPy-style API](docs/r/numpy.md), and the
  [full example](docs/r/examples.md).
- **Other language bindings:** [Go](docs/go/index.md),
  [Rust](docs/rust/index.md), [C++](docs/cpp/index.md),
  [C#/.NET](docs/csharp/index.md), [Java](docs/java/index.md),
  [Kotlin](docs/kotlin/index.md), [Swift](docs/swift/index.md),
  [Fortran / LFortran](docs/fortran/index.md),
  [F#](docs/fsharp/index.md), and [Mojo](docs/mojo/index.md).
- **Reference:** [C ABI](docs/capi.md),
  [repository architecture](docs/architecture.md),
  [kernel design](docs/kernel-design.md), and
  [benchmarks](docs/benchmarking.md).

The rendered docs are published at **https://mohdibntarek.github.io/Jabr/**
and every pull request gets a preview under `/preview/PR<n>/`. To render them
locally, run `julia --startup-file=no scripts/build_docs.jl` and open
`docs/site/index.html`.

## Testing and benchmarks

```sh
# Julia tests (use 4 threads to exercise the parallel kernels; Zig tests are
# skipped when libjabr is not built)
JULIA_NUM_THREADS=4 julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'

# Compare Julia, Zig and OpenBLAS at 1, 4 and 8 threads
julia --startup-file=no --project=. benchmark/bench_blas3.jl --pin
julia --startup-file=no --project=. benchmark/bench_blas3.jl --full --pin
julia --startup-file=no --project=. benchmark/bench_dense_factorizations.jl --threads=1,4

# Python tests and example (after `python -m pip install -e .`)
python -m pytest python/tests
python python/examples/usage.py

# TypeScript/JavaScript tests and example (after `npm install && npm run build`)
npm test
node typescript/examples/usage.mjs
JABR_TARGET=backend node typescript/examples/usage.mjs

# R tests and example (after `R CMD INSTALL r`)
R CMD check --no-manual r
Rscript r/examples/usage.R

# Go bindings (the Zig native library is built automatically on first use)
(cd go && go test ./... && go run ./examples/usage)

# Rust bindings (build.rs builds libjabr with Zig automatically)
(cd rust && cargo test && cargo run --example usage)

# C++ bindings (header-only; auto-builds libjabr, or uses JABR_LIB)
g++ -std=c++17 -Icpp/include cpp/tests/test_jabr.cpp -o jabr_cpp_test -ldl
./jabr_cpp_test

# C#/.NET bindings (auto-builds libjabr with Zig)
dotnet run --project csharp/tests/Jabr.Tests.csproj
dotnet run --project csharp/examples/Jabr.Example.csproj

# Java bindings (FFM; auto-builds libjabr with Zig); Kotlin/JVM uses the same classes
mkdir -p java-build
javac --release 22 -d java-build $(find java/src java/examples -name '*.java')
java --enable-native-access=ALL-UNNAMED -cp java-build jabr.TestJabr
java --enable-native-access=ALL-UNNAMED -cp java-build jabr.examples.Usage

# Swift bindings (SwiftPM; auto-builds libjabr with Zig)
swift test --package-path swift
swift run --package-path swift JabrUsage

# Fortran bindings (GNU Fortran or LFortran; auto-builds libjabr via CMake)
cmake -S fortran -B fortran-build
cmake --build fortran-build -j2
ctest --test-dir fortran-build --output-on-failure

# F# bindings (over the .NET wrapper; auto-builds libjabr with Zig)
dotnet run --project fsharp/tests/Jabr.Tests.fsproj
dotnet run --project fsharp/examples/Jabr.Example.fsproj

# Mojo bindings (Mojo 1.3+; auto-builds libjabr with Zig)
python3 mojo/run.py mojo/tests/test_jabr.mojo
python3 mojo/run.py mojo/examples/usage.mojo
```

See [Benchmarking](docs/benchmarking.md) for methodology and results.

## Full runnable examples

<details>
<summary><b>Julia example</b> (<code>examples/usage.jl</code>)</summary>

Run from the repository root with `julia --project=. -t4 examples/usage.jl`.

```julia
# Jabr usage example (Julia). From the repository root:
#   julia --project=. -t4 examples/usage.jl
# The Zig-backed sections run when libjabr is enabled via `compile_zig = true`
# in Jabr's preferences and compiled for the element types used there. No
# No Julia LinearAlgebra needed: Jabr defines its own `mul!`, `ldiv!`, ... and the
# `Jabr.BLAS` module.
using Jabr

# ---------------------------------------------------------------------------
# Matrix types. Julia.* run the pure-Julia kernels, Zig.* the Zig kernels;
# both store their elements in a Julia `Memory`, so converting between the
# families (and to/from the matching layout of `Matrix`) is zero-copy.
# ---------------------------------------------------------------------------
A = ColMajorMatrix([1.0 2.0 3.0; 4.0 5.0 6.0])        # Jabr.Julia.ColMajorMatrix, 2×3
B = RowMajorMatrix([1.0 0.0; 0.0 1.0; 1.0 1.0])       # Jabr.Julia.RowMajorMatrix, 3×2

C = A * B                     # GEMM on the Julia kernels; mixed layouts are fine
@assert C == [4.0 5.0; 10.0 11.0]
println("A * B = ", Matrix(C))

# mul!(C, A, B, α, β): C = α A B + β C in place, with the usual Julia LinearAlgebra
# semantics (strong zero for β = 0, aliasing checks, DimensionMismatch).
Jabr.mul!(C, A, B, 2.0, 1.0)
@assert C == 3 .* [4.0 5.0; 10.0 11.0]

# transpose/adjoint/conjview are zero-copy operands.
G = A * transpose(A)
@assert G == [14.0 32.0; 32.0 77.0]

# Generic element types run on the Julia kernels (here exact rationals).
Q = ColMajorMatrix(Rational{Int}[1 2; 3 4])
@assert Q * Q == Rational{Int}[7 10; 15 22]

# ---------------------------------------------------------------------------
# Structured operands: views over dense matrices, and packed storage.
# ---------------------------------------------------------------------------
L = ColMajorMatrix([2.0 0.0 0.0; 1.0 1.0 0.0; 0.0 3.0 4.0])
X = lower(L) \ B              # triangular solve (TRSM); the upper part of L is never read
@assert Matrix(L * X) ≈ Matrix(B)
S = symmetric(ColMajorMatrix([2.0 1.0; 99.0 3.0]), :U)    # only the upper triangle is read
@assert Matrix(S * ColMajorMatrix([1.0 0.0; 0.0 1.0])) == [2.0 1.0; 1.0 3.0]

# Packed matrices store one triangle (n(n+1)/2 elements).
P = PackedSymmetric([4.0 1.0; 1.0 3.0]; uplo=:L)
@assert length(storage(P)) == packedlength(2) == 3
@assert P * [1.0, 1.0] == [5.0, 4.0]
rankupdate!(P, [1.0, 2.0], 1.0)                           # P += x xᵀ (SPR)
@assert Matrix(P) == [5.0 3.0; 3.0 7.0]
T = PackedTriangular([1.0 2.0; 0.0 3.0]; uplo=:U)
@assert T \ [3.0, 3.0] == [1.0, 1.0]

# ---------------------------------------------------------------------------
# Jabr.BLAS mirrors LinearAlgebra.BLAS (levels 1, 2 and 3) on Jabr's kernels.
# ---------------------------------------------------------------------------
x = [1.0, 2.0, 3.0];
y = [1.0, 1.0, 1.0]
@assert Jabr.BLAS.dot(x, y) == 6.0
Jabr.BLAS.axpy!(2.0, x, y)                                # y = 2x + y
@assert y == [3.0, 5.0, 7.0]
@assert Jabr.BLAS.nrm2([3.0, 4.0]) == 5.0
z = Jabr.BLAS.gemv('N', 1.0, Matrix(A), [1.0, 1.0, 1.0])
@assert z == [6.0, 15.0]

# The BLAS-3 sugar takes any operands, with keyword options.
Cs = fill(NaN, 2, 2)
syrk!(Cs, Matrix(A); uplo=:L)                             # only the lower triangle is written
@assert Cs[1, 1] == 14 && Cs[2, 1] == 32 && Cs[2, 2] == 77 && isnan(Cs[1, 2])

# Flat buffers and Julia matrices are wrapped without copies.
rowdata = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
rm = rowmajor(rowdata, 2, 3)
@assert rm[2, 1] == 4.0 && pointer(rm) == pointer(rowdata)
M = [1.0 2.0; 3.0 4.0]
@assert pointer(unbox(colmajor(M))) == pointer(M)

# ---------------------------------------------------------------------------
# Zig kernels: same API, Zig.* types (and every Zig float type, including
# Float80/Float128 and their complex counterparts, when compiled in).
# ---------------------------------------------------------------------------
if Jabr.Zig.isavailable(Float64)
    Az = ZigColMajorMatrix(A)                 # zero-copy: shares A's memory
    @assert storage(Az) === storage(A)
    Bz = ZigRowMajorMatrix(B)                 # Zig takes only Zig arrays
    @assert Az * Bz == A * B                  # runs on the Zig kernels
    xz = ZigVector(x)                         # zero-copy Zig vector
    @assert Jabr.BLAS.dot(xz, xz) == 14.0     # Jabr.BLAS on the Zig kernels
    if Jabr.Zig.isavailable(Float80)
        F = ZigRowMajorMatrix(Float80.([1.0 2.0; 3.0 4.0]))
        @assert Float64.(Matrix(F * F)) == [7.0 10.0; 15.0 22.0]
    end
    if Jabr.Zig.isavailable(ComplexF64)
        Pz = ZigPackedHermitian(ComplexF64[2 1 + im; 1 - im 3]; uplo=:U)
        @assert Pz * ZigVector(ComplexF64[1, 0]) == ComplexF64[2, 1 - im]
    end
    println("Zig examples passed.")
end

println("All Julia examples passed.")
```

</details>

<details>
<summary><b>Zig example</b> (<code>native/examples/usage.zig</code>)</summary>

Run from `native/` with `zig build example`.

```zig
//! Jabr usage example (Zig). From `native/`:
//!   zig build example

const std = @import("std");
const jabr = @import("jabr");

pub fn main(init: std.process.Init) !void {
    const al = init.gpa;

    // One workspace owns the packing buffers and worker pool. Its methods
    // read like the Julia API: ws.mul, ws.ldiv, ws.cholesky, ws.lu, ...
    var ws = try jabr.api.Workspace(f64).initDefault(al, init.io);
    defer ws.deinit();
    const threads = @min(@as(usize, 4), ws.max_threads);

    // Zero-copy matrix views infer the element type and layout.
    const a_data = [_]f64{ 1, 2, 3, 4, 5, 6 }; // 2x3 row-major
    const b_data = [_]f64{ 1, 0, 0, 1, 1, 1 }; // 3x2 row-major
    var c_data = [_]f64{ 0, 0, 0, 0 }; // 2x2 row-major
    const a = try jabr.rowMajor(&a_data, 2, 3);
    const b = try jabr.rowMajor(&b_data, 3, 2);
    const c = try jabr.rowMajor(&c_data, 2, 2);

    // C = alpha * A * B + beta * C. Options have defaults, so `.{}` is the
    // plain single-threaded case.
    try ws.mul(c, a, b, .{ .threads = threads });
    try std.testing.expectEqualSlices(f64, &.{ 4, 5, 10, 11 }, &c_data);
    std.debug.print("A * B = {any}\n", .{c_data});

    // Views are zero-copy: transpose, adjoint/conj, lower/upper,
    // symmetric/hermitian.
    try ws.mul(c, a, a.transpose(), .{});
    try std.testing.expectEqualSlices(f64, &.{ 14, 32, 32, 77 }, &c_data);

    // Triangular solve in place: lower(L) * X = B (TRSM).
    const l_data = [_]f64{ 2, 0, 0, 1, 1, 0, 0, 3, 4 }; // 3x3 lower row-major
    var x_data = [_]f64{ 1, 0, 0, 1, 1, 1 }; // 3x2 row-major
    const L = try jabr.rowMajor(&l_data, 3, 3);
    const X = try jabr.rowMajor(&x_data, 3, 2);
    try ws.ldiv(L.lower(), X, .{ .threads = threads });
    try std.testing.expectEqualSlices(f64, &.{ 0.5, 0, -0.5, 1, 0.625, -0.5 }, &x_data);

    // The same operations are also available top-level as jabr.api.<name>.
    var s_data = [_]f64{ 0, -1, 0, 0 };
    const s = try jabr.rowMajor(&s_data, 2, 2);
    try jabr.api.syrk(&ws, s, a, .{ .uplo = .lower });
    try std.testing.expectEqualSlices(f64, &.{ 14, -1, 32, 77 }, &s_data);

    // -----------------------------------------------------------------------
    // Dense factorizations: factor objects with zero-copy accessors, solves,
    // reconstruction and determinants. The allocator is explicit.
    // -----------------------------------------------------------------------
    const spd_data = [_]f64{ 4, 1, 0, 1, 4, 1, 0, 1, 4 }; // 3x3 SPD, row-major
    const A = try jabr.rowMajor(&spd_data, 3, 3);

    const F = try ws.cholesky(al, A, .{});
    defer F.free(al);
    try std.testing.expect(F.issuccess());
    try std.testing.expectApproxEqAbs(@as(f64, 2), F.L().get(0, 0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 56), try F.det(), 1e-10);

    // Allocating solve: F \ b as a Vector (or ColMajorMatrix for a matrix b).
    var rhs_data = [_]f64{ 1, 2, 3 };
    const x = try F.solve(&ws, al, jabr.vector(&rhs_data), .{ .threads = threads });
    defer x.free(al);
    var r_data = [_]f64{ 0, 0, 0 };
    try ws.mul(try jabr.colMajor(&r_data, 3, 1), A, (try jabr.colMajor(x.data, 3, 1)).asConst(), .{});
    for (r_data, rhs_data) |got, want| try std.testing.expectApproxEqAbs(want, got, 1e-10);

    // In-place solve: X <- A \ X (needs no extra allocator for this factor).
    var y_data = [_]f64{ 1, 2, 3 };
    try F.ldiv(&ws, jabr.vector(&y_data), .{ .threads = threads });
    try std.testing.expectApproxEqAbs(x.get(1), y_data[1], 1e-12);

    const Ar = try F.reconstruct(al);
    defer Ar.free(al);

    // LU, LDLT (Bunch-Kaufman by default), QR (optionally pivoted), and LQ.
    const Flu = try ws.lu(al, A, .{ .threads = threads });
    defer Flu.free(al);
    const Fldlt = try ws.ldlt(al, A, .{ .threads = threads });
    defer Fldlt.free(al);
    const Fqr = try ws.qr(al, A, .{ .pivot = true, .threads = threads });
    defer Fqr.free(al);
    const Q = try Fqr.Q(al);
    defer Q.free(al);
    const Flq = try ws.lq(al, A, .{ .threads = threads });
    defer Flq.free(al);
    try std.testing.expectApproxEqAbs(@as(f64, 56), try Flu.det(), 1e-10);
    try std.testing.expectApproxEqAbs(@as(f64, 56), try Fqr.det(), 1e-10);

    // -----------------------------------------------------------------------
    // Vectors, views and packed storage.
    // -----------------------------------------------------------------------
    const v = try jabr.Vector(f64).zeros(al, 3);
    defer v.free(al);
    const ones = jabr.ConstVector(f64).init(&[_]f64{ 1, 1, 1 });
    try ws.mulVec(v, A.symmetric(.lower), ones, .{}); // SYMV: v = A * 1
    try std.testing.expectEqualSlices(f64, &.{ 5, 6, 5 }, v.data);
    try std.testing.expectApproxEqAbs(@as(f64, 16), try jabr.api.dot(v.asConst(), ones), 1e-12);

    var sp = try jabr.PackedSymmetric(f64, .col_major).zeros(al, 3, .upper);
    defer sp.free(al);
    try sp.packFrom(A.symmetric(.lower));
    try jabr.api.rankUpdate(sp, ones, .{ .alpha = 1 }); // sp += 1 1^T (SPR)
    try ws.mulVec(v, sp.asConst(), ones, .{}); // SPMV
    try std.testing.expectEqualSlices(f64, &.{ 8, 9, 8 }, v.data);

    // The low-level row-major kernels (gemmRaw, syrkRaw, trsmRaw, ...) and
    // strided descriptors remain available; see the Zig docs.

    std.debug.print("All Zig examples passed.\n", .{});
}
```

</details>

<details>
<summary><b>Python example</b> (<code>python/examples/usage.py</code>)</summary>

Run after installing the package (`python -m pip install .`) with
`python python/examples/usage.py`.

```python
# Jabr Python usage example. From the repository root:
#   python python/examples/usage.py       (after `pip install .`)
# The Zig-backed complex sections run when libjabr was built with c64
# (`zig build lib -Dtypes=all`); the Python package defaults to all types.
import numpy as np

import jabr

print("libjabr:", jabr.libpath(), "types:", ", ".join(jabr.available_tags()))

# ---------------------------------------------------------------------------
# NumPy-style arrays and operators. jabr.array returns a numpy.ndarray
# subclass whose @ uses Zig GEMM; all results are row-major arrays.
# ---------------------------------------------------------------------------
A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
B = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
C = jabr.matmul(A, B)
assert np.allclose(C, A @ B)
assert (jabr.array(A) @ B).flags.c_contiguous
print("A * B =", C)

# In-place updates with NumPy-style out= and alpha/beta options.
jabr.matmul(A, B, out=C, alpha=2.0, beta=1.0)
assert np.allclose(C, 3.0 * (A @ B))

# Zero-copy interop with NumPy layouts: transposes, Fortran arrays and strided
# views are fed straight to the Zig kernels; other layouts are copied.
G = A.T @ A
assert np.allclose(jabr.matmul(A.T, A), G)

# dot/vdot/norm and BLAS verbs accept array-like inputs.
x = np.array([1.0, 2.0, 3.0])
y = np.array([4.0, 5.0, 6.0])
assert np.isclose(jabr.dot(x, y), 32.0)
assert np.isclose(jabr.norm(x), np.linalg.norm(x))
assert np.isclose(jabr.vdot(x, y), np.vdot(x, y))

# ---------------------------------------------------------------------------
# Dense factorizations. Factor objects expose accessors, solves, reconstruction
# and determinants; pivots/permutations are 0-based and row-major like NumPy.
# ---------------------------------------------------------------------------
SPD = np.array([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]])
F = jabr.CholeskyFactor(SPD)
assert F.issuccess()
print("L =", F.L)
assert np.allclose(F.L @ F.L.T, SPD)
assert np.isclose(F.det(), 56.0)
rhs = np.array([1.0, 2.0, 3.0])
sol = F.solve(rhs)
assert np.allclose(SPD @ sol, rhs)
assert np.allclose(F.reconstruct(), SPD)

# NumPy/SciPy-style convenience functions.
assert np.allclose(jabr.solve(SPD, rhs), sol)
assert np.isclose(jabr.det(SPD), 56.0)
assert np.allclose(jabr.cholesky(SPD), F.L)
Q, R = jabr.qr(A)
assert np.allclose(Q @ R, A)
P, L, U = jabr.lu(SPD)
assert np.allclose(P @ L @ U, SPD)
assert np.allclose(jabr.solve_triangular(F.L, F.L @ rhs, lower=True), rhs, atol=1e-12)

# Unpivoted / Bunch-Kaufman LDLT (first/solve) and LQ (minimum norm).
Ld, Dd, perm = jabr.ldlt(SPD)
assert np.allclose(Ld @ Dd @ Ld.T, SPD[np.ix_(perm, perm)])
Lq, Qq = jabr.lq(A)
assert np.allclose(Lq @ Qq, A)

# ---------------------------------------------------------------------------
# BLAS levels 1-3 (explicit calls, row-major Python API).
# ---------------------------------------------------------------------------
assert np.isclose(jabr.blas.nrm2(x), np.sqrt(14.0))
z = np.zeros(3)
jabr.blas.axpy(2.0, x, z)
assert np.allclose(z, 2.0 * x)
assert np.allclose(jabr.gemv(A, B[:, 0]), A @ B[:, 0])
c = jabr.syrk(A)
assert np.allclose(np.triu(c), np.triu(A @ A.T))
T = np.array([[2.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 3.0, 4.0]])
X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
assert np.allclose(jabr.trsm(T, T @ X, uplo="L"), X, atol=1e-12)

# ---------------------------------------------------------------------------
# Optional complex support (compiled into libjabr with -Dtypes=all).
# ---------------------------------------------------------------------------
if jabr.has_type(np.complex128):
    H = np.array([[2.0, 1.0 + 1.0j], [1.0 - 1.0j, 3.0]], dtype=np.complex128)
    FH = jabr.CholeskyFactor(H)
    assert np.allclose(FH.reconstruct(), H)
    b = np.array([1.0 + 2.0j, 3.0 - 1.0j], dtype=np.complex128)
    assert np.allclose(H @ FH.solve(b), b)
    print("Complex example passed.")

print("All Python examples passed.")
```

</details>

<details>
<summary><b>R example</b> (<code>r/examples/usage.R</code>)</summary>

Run after installing the package (`R CMD INSTALL r`) with
`Rscript r/examples/usage.R`.

```r
# Copyright (c) 2026 Mohamed Tarek. MIT License (see LICENSE).
# Jabr R usage example. After installing the package (see docs/r/index.md):
#   Rscript r/examples/usage.R
# The default installation compiles the f64 and c64 kernels automatically.

library(jabr)

cat(
  "Jabr libjabr ABI", jabr_version(), "; available types:",
  paste(jabr_available_types(), collapse = ", "), "\n"
)

# Two API styles share the same Zig kernels:
#   * Julia LinearAlgebra-style jabr_* functions (factor objects, ldiv/rdiv)
#   * NumPy-style jabr_numpy$... environment (matrix-returning linalg helpers)
#     plus top-level aliases such as jabr_matmul, jabr_solve, jabr_slogdet

# ---------------------------------------------------------------------------
# Julia LinearAlgebra-style API on plain R matrices. The functional API is
# original MIT code over the Zig kernels; it returns/accepts plain R matrices
# and vectors directly.
# ---------------------------------------------------------------------------
A <- matrix(c(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), nrow = 2, byrow = TRUE)
B <- matrix(c(1.0, 0.0, 0.0, 1.0, 1.0, 1.0), nrow = 3, byrow = TRUE)
C <- jabr_mul(A, B)
stopifnot(isTRUE(all.equal(C, matrix(c(4.0, 5.0, 10.0, 11.0),
  nrow = 2, byrow = TRUE
))))
print(C)

# Functional BLAS-3 wrappers with Julia LinearAlgebra/BLAS-style options.
stopifnot(isTRUE(all.equal(jabr_gemm(A, B, alpha = 2.0), 2.0 * C)))
G <- jabr_syrk(A, uplo = "L")
print(G)

# ---------------------------------------------------------------------------
# Dense factorizations and solves.
# ---------------------------------------------------------------------------
SPD <- matrix(c(
  4.0, 1.0, 0.0,
  1.0, 4.0, 1.0,
  0.0, 1.0, 4.0
), nrow = 3, byrow = TRUE)
rhs <- c(1.0, 2.0, 3.0)
x <- jabr_ldiv(SPD, rhs)
stopifnot(max(abs(jabr_mul(SPD, x) - rhs)) < 1e-10)
stopifnot(isTRUE(all.equal(jabr_det(SPD), 56.0)))
stopifnot(isTRUE(all.equal(jabr_logdet(jabr_cholesky(SPD)), log(56.0))))

Fc <- jabr_cholesky(SPD) # factor object
stopifnot(jabr_issuccess(Fc))
stopifnot(isTRUE(all.equal(jabr_reconstruct(Fc), SPD)))
stopifnot(max(abs(jabr_mul(Fc$L, jabr_transpose(Fc$L)) - SPD)) < 1e-10)
stopifnot(isTRUE(all.equal(jabr_ldiv(Fc, rhs), x)))
stopifnot(isTRUE(all.equal(jabr_det(Fc), 56.0)))

Fq <- jabr_qr(SPD, pivot = TRUE)
stopifnot(isTRUE(all.equal(jabr_reconstruct(Fq), SPD)))
stopifnot(isTRUE(all.equal(jabr_mul(Fq$Q, Fq$R), SPD[, Fq$p, drop = FALSE])))

Fl <- jabr_lq(A)
stopifnot(isTRUE(all.equal(jabr_reconstruct(Fl), A)))
stopifnot(isTRUE(all.equal(jabr_mul(Fl$L, Fl$Q), A)))

H <- matrix(c(
  0.0, 1.0, 0.0,
  1.0, 0.0, 0.0,
  0.0, 0.0, 1.0
), nrow = 3, byrow = TRUE)
Fd <- jabr_ldlt(H, pivot = TRUE)
stopifnot(any(Fd$block2))
stopifnot(isTRUE(all.equal(jabr_reconstruct(Fd), H)))
stopifnot(isTRUE(all.equal(
  jabr_mul(jabr_mul(Fd$L, Fd$D), jabr_transpose(Fd$L)),
  H[Fd$p, Fd$p, drop = FALSE]
)))

# ---------------------------------------------------------------------------
# Norms, products and triangular solves.
# ---------------------------------------------------------------------------
stopifnot(isTRUE(all.equal(jabr_dot(rhs, rhs), sum(rhs^2))))
stopifnot(isTRUE(all.equal(jabr_norm(rhs), sqrt(sum(rhs^2)))))

L <- matrix(c(
  2.0, 0.0, 0.0,
  1.0, 1.0, 0.0,
  0.0, 3.0, 4.0
), nrow = 3, byrow = TRUE)
Y <- jabr_mul(L, SPD)
X <- jabr_trsm(L, Y, uplo = "L")
stopifnot(isTRUE(all.equal(X, SPD, tolerance = 1e-12)))
stopifnot(isTRUE(all.equal(
  as.numeric(jabr_trsv(L, rhs, uplo = "L")),
  as.numeric(jabr_ldiv(L, rhs)),
  tolerance = 1e-12
)))

# ---------------------------------------------------------------------------
# BLAS levels 1-2 and explicit options.
# ---------------------------------------------------------------------------
v <- c(1.0, 2.0, 3.0)
w <- c(4.0, 5.0, 6.0)
stopifnot(isTRUE(all.equal(jabr_dot(v, w), 32.0)))
stopifnot(isTRUE(all.equal(jabr_nrm2(v), sqrt(14.0))))
stopifnot(isTRUE(all.equal(jabr_asum(c(-1.0, 2.0)), 3.0)))
stopifnot(jabr_iamax(c(1.0, -5.0, 3.0)) == 2L)
stopifnot(isTRUE(all.equal(jabr_axpy(2.0, v, w), 2.0 * v + w)))
stopifnot(isTRUE(all.equal(jabr_scal(2.0, v), 2.0 * v)))
stopifnot(isTRUE(all.equal(
  as.numeric(jabr_gemv(A, rhs)),
  as.numeric(jabr_mul(A, rhs))
)))
stopifnot(isTRUE(all.equal(
  jabr_ger(matrix(0.0, 2, 2), c(1.0, 2.0), c(3.0, 4.0)),
  matrix(c(3.0, 6.0, 4.0, 8.0), 2, 2)
)))

# Explicit workspaces and thread count (the default workspace supports up to
# 16 threads; the worker pool starts threads lazily).
ws <- jabr_workspace("double", max_threads = 4L)
stopifnot(jabr_workspace_max_threads(ws) == 4L)
stopifnot(isTRUE(all.equal(jabr_gemm(A, B, workspace = ws), C)))
jabr_set_num_threads(2L)
stopifnot(jabr_get_num_threads() == 2L)
jabr_set_num_threads(1L)

# ---------------------------------------------------------------------------
# NumPy-style API: matrix-returning linalg helpers under jabr_numpy and
# top-level aliases.
# ---------------------------------------------------------------------------
stopifnot(isTRUE(all.equal(jabr_numpy$matmul(A, B), C)))
stopifnot(isTRUE(all.equal(jabr_numpy$dot(A, B), C)))
stopifnot(isTRUE(all.equal(jabr_matmul(A, B), C)))
stopifnot(isTRUE(all.equal(jabr_numpy$norm(rhs), sqrt(sum(rhs^2)))))
stopifnot(isTRUE(all.equal(jabr_numpy$norm(SPD, ord = 1), 6.0)))
Qp <- jabr_numpy$qr(A)
stopifnot(isTRUE(all.equal(jabr_mul(Qp$Q, Qp$R), A)))
stopifnot(isTRUE(all.equal(jabr_numpy$cholesky(SPD), Fc$L)))
stopifnot(isTRUE(all.equal(
  jabr_numpy$solve(SPD, rhs),
  jabr_solve(SPD, rhs)
)))
stopifnot(isTRUE(all.equal(jabr_numpy$det(SPD), 56.0)))
stopifnot(isTRUE(all.equal(jabr_slogdet(SPD)$logabsdet, log(56.0))))
LU <- jabr_numpy$lu(SPD)
stopifnot(isTRUE(all.equal(jabr_mul(jabr_mul(LU$P, LU$L), LU$U), SPD)))
stopifnot(isTRUE(all.equal(jabr_trace(SPD), 12.0)))
I3 <- jabr_eye(3)
stopifnot(isTRUE(all.equal(jabr_numpy$matrix_power(I3, 2L), I3)))

# ---------------------------------------------------------------------------
# Complex Hermitian matrices.
# ---------------------------------------------------------------------------
Z <- matrix(c(2, 1 + 1i, 1 - 1i, 3), nrow = 2)
b <- c(1 + 0i, 0 + 1i)
z <- jabr_ldiv(Z, b)
stopifnot(max(Mod(jabr_mul(Z, z) - b)) < 1e-10)
Fz <- jabr_cholesky(Z)
stopifnot(isTRUE(all.equal(jabr_mul(Fz$L, jabr_adjoint(Fz$L)), Z)))
stopifnot(isTRUE(all.equal(jabr_ldiv(Fz, b), z)))
print(jabr_available_types())

cat("All R examples passed.\n")
```

</details>

All four embedded examples and every language's runnable example run in CI;
`scripts/check_docs.jl` verifies that the copies shown in the docs match the
source files. The other languages' full examples are on their guide pages
(`docs/<language>/examples.md`).

## Project notes

- **No numerical dependencies:** Julia's `Preferences` package and the
  `FileWatching` and `CRC32c` standard libraries are the only runtime
  dependencies (all for the optional Zig build settings); `LinearAlgebra`
  is a weak dependency that activates the integration extension. Zig uses only
  `std`. The Python wrapper's only runtime dependency is NumPy (SciPy and
  PyTorch arrays are accepted when those packages are installed). The R
  package has no external R package dependencies; its C bridge links the
  automatically built static `libjabr`. The TypeScript/JavaScript package has
  no required runtime dependencies beyond its bundled `jabr.wasm` and the
  optional Koffi native-backend bridge; the WebAssembly module has no host
  imports. The benchmark and docs scripts use only Julia `Base` and the
  standard library.
- **Vibe coded:** all implementations were written from scratch using
  independent references and academic literature. The Julia, Zig, Python, R,
  TypeScript, JavaScript, WebAssembly, Go, Rust, C++, C#/.NET, Java,
  Kotlin/JVM, Swift, Fortran, F# and Mojo wrappers are MIT-licensed. The
  Fortran wrapper is tested with GNU Fortran and LFortran.
- **About the name:** *Jabr* comes from *al-jabr* (الجبر, "restoration" or
  "reunion of broken parts"), from the title of Muḥammad ibn Mūsā
  al-Khwārizmī's 9th-century treatise *al-Kitāb al-Mukhtaṣar fī Ḥisāb al-Jabr
  wa-l-Muqābala*. Through the book's Latin translations the word became
  **algebra**.
- **License:** MIT — see [`LICENSE`](LICENSE). Copyright © 2026 Mohamed Tarek.
