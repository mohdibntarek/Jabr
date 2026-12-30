# Julia quick start

Jabr's Julia package gives you row- and column-major matrix types, structured
views, packed matrices, `*`/`\`/`/`, dense factorizations, and a `Jabr.BLAS`
drop-in. The pure-Julia kernels work on their own; the optional `Jabr.Zig`
matrix family runs the native Zig kernels.

## Requirements

- **Julia 1.12+**
- **Git 2.29+** to clone the repository (it uses Git's SHA-256 object format)
- **Optional: Zig 0.17+** only if you want to build `libjabr` and use
  `Jabr.Zig` or `Float80`/`Float128` arithmetic

## 1. Install

Clone the repository once:

```sh
git clone https://github.com/mohdibntarek/Jabr.git
```

Then either run against the repository's project:

```sh
cd Jabr
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate(); using Jabr'
```

or add the clone to another Julia environment by path:

```julia
using Pkg
Pkg.develop(path="/path/to/Jabr")
using Jabr
```

> The repository uses Git's SHA-256 object format, so clone it with the `git`
> CLI rather than `Pkg.add(url=...)`, whose libgit2 backend does not support
> SHA-256 repositories.

## 2. Try your first matrix product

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

### Optional: enable the Zig kernels

The pure-Julia kernels need no native build. To enable the `Jabr.Zig` matrix
family, either build the native library from `native/`:

```sh
cd native
zig build lib                    # f32 and f64 by default
zig build lib -Dtypes=all        # all scalar types, or a comma-separated list
cd ..
```

or let Jabr build it automatically at precompile/module-load time with
Preferences.jl. Add a `[Jabr]` section to your active project's
`LocalPreferences.toml` (next to its `Project.toml`; see
[`examples/LocalPreferences.toml`](../../examples/LocalPreferences.toml) for a
copyable, commented example):

```toml
[Jabr]
# Build libjabr automatically when Jabr is precompiled/loaded.
compile_zig = true

# Scalar types to compile: f16, f32, f64, f80, f128, c16, c32, c64, c80,
# c128, or ["all"]. Default: ["f32", "f64"].
zig_types = ["f32", "f64"]
```

Alternatively, call `Jabr.Zig.configure(; compile_zig=true, types=["f32", "f64"])`
from Julia; it writes the same `[Jabr]` section to the active project's
`LocalPreferences.toml`.

| Preference | Type | Default | Meaning |
|---|---|---|---|
| `compile_zig` | `Bool` | `false` | Run `zig build lib -Dtypes=<zig_types>` in `native/` automatically when `libjabr` is missing, stale, or built for a different type list. |
| `zig_types` | array of strings | `["f32", "f64"]` | Scalar types compiled into `libjabr`: `f16`, `f32`, `f64`, `f80`, `f128`, `c16`, `c32`, `c64`, `c80`, `c128`, or `"all"`. |

Preferences are read when `Jabr` is precompiled, so a change invalidates the
precompile cache and applies on the next load; restart Julia or run
`Pkg.precompile()` after editing the file. When `compile_zig = true`, the build
uses `zig` from `PATH` (or `ENV["JABR_ZIG"]`). `ENV["JABR_LIB"]` takes
precedence and points at an explicit existing library instead.

`Jabr.Zig.isavailable()` reports whether `libjabr` was found,
`Jabr.Zig.isavailable(T)` whether it was compiled for element type `T`, and
`Jabr.Zig.compiled_types()` lists the compiled tags. If the library is not
built or a requested element type was not compiled, constructing or using Zig
matrices throws an error explaining how to enable it; the Julia kernels are
unaffected.

## 3. Run the tests

```sh
JULIA_NUM_THREADS=4 julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'
```

`Pkg.test()` exercises the Julia kernels, the Julia-facing API, and the
`Jabr.Zig` family when `libjabr` is available.

## Next steps

Start with the three core guides:

1. [Matrices and views](matrices.md): learn the matrix families, zero-copy
   conversions, structured views, and packed matrices.
2. [Operations and LinearAlgebra](operations.md): understand `*`, `\`, `/`,
   in-place functions, and how `LinearAlgebra` wrappers are handled.
3. [Dense factorizations](factorizations.md): Cholesky, LDLᵀ, LU, QR and LQ
   factors, solves, and reconstruction.

When you need lower-level control:

- [Explicit BLAS calls](sugar.md): call `gemm!`, `syrk!`, `trsm!`, and other
  routines directly.
- [`Jabr.BLAS`](blas.md): use BLAS levels 1–3 with
  `LinearAlgebra.BLAS`-compatible signatures.
- [Low-level kernels](low-level.md): work directly with `Jabr.JuliaBlas3`,
  `Jabr.JuliaBlas12`, and flat buffers.
- [Full Julia example](examples.md): see every feature in one runnable file.
