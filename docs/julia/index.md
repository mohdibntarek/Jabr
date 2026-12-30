# Julia quick start

Jabr's Julia package gives you row- and column-major matrix types, structured
views, packed matrices, `*`/`\`/`/`, a `Jabr.BLAS` drop-in, and access to both
the pure-Julia kernels (`Jabr.Julia.*`) and the Zig kernels (`Jabr.Zig.*`).

## Requirements

- **Julia 1.12+**
- **Git 2.29+** to clone the repository (it uses Git's SHA-256 object format)
- **Optional: Zig 0.17+** only if you want to build `libjabr` and use the
  `Jabr.Zig` matrix family or `Float80`/`Float128` arithmetic

## Installation

Clone the repository once:

```sh
git clone https://github.com/mohdibntarek/Jabr.git
```

Add the clone to your Julia environment by path:

```julia
using Pkg
Pkg.develop(path="/path/to/Jabr")
using Jabr
```

Or run directly against the repository's project:

```sh
cd Jabr
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate(); using Jabr'
```

> The repository uses Git's SHA-256 object format, so clone it with the `git`
> CLI rather than `Pkg.add(url=...)`, whose libgit2 backend does not support
> SHA-256 repositories.

To enable the optional `Jabr.Zig` matrix family, build the native library from
`native/`:

```sh
cd native
zig build lib          # creates zig-out/lib/libjabr.* and zig-out/include/jabr.h
cd ..
```

`Jabr.Zig.isavailable()` reports whether `libjabr` was found. It can also be
pointed at an explicit path with the `JABR_LIB` environment variable.

## First program

```julia
using Jabr

A = ColMajorMatrix([1.0 2.0 3.0; 4.0 5.0 6.0])   # 2×3, column-major
B = RowMajorMatrix([1.0 0.0; 0.0 1.0; 1.0 1.0])   # 3×2, row-major
C = A * B
@assert Matrix(C) == [4.0 5.0; 10.0 11.0]

L = ColMajorMatrix([2.0 0.0; 1.0 3.0])
X = lower(L) \ [4.0, 5.0]                         # triangular solve L * X = rhs
@assert Matrix(L) * X ≈ [4.0, 5.0]

println("A * B = ", Matrix(C))
```

From the repository root, run the complete example with:

```sh
julia --project=. -t4 examples/usage.jl
```

## What to read next

1. [Matrices and views](matrices.md): learn the two matrix families, zero-copy
   conversions, structured views, and packed matrices.
2. [Operations and LinearAlgebra](operations.md): understand `*`, `\`, `/`,
   in-place functions, and how `LinearAlgebra` wrappers are handled.
3. [Dense factorizations](factorizations.md): Cholesky, LDLᵀ, LU, QR and LQ
   factors, pivoting, solves, reconstruction and determinants.
4. [Explicit BLAS calls](sugar.md): call `gemm!`, `syrk!`, `trsm!`, and other
   routines directly.
5. [`Jabr.BLAS` reference](blas.md): use BLAS levels 1–3 with
   `LinearAlgebra.BLAS`-compatible signatures.
6. [Low-level kernels](low-level.md): work directly with
   `Jabr.JuliaBlas3`, `Jabr.JuliaBlas12`, and flat buffers.
7. [Full Julia example](examples.md): see every feature in one runnable file.

## Run the tests

```sh
JULIA_NUM_THREADS=4 julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'
```

`Pkg.test()` exercises the Julia kernels, the Julia-facing API, and the
`Jabr.Zig` family when `libjabr` is available.
