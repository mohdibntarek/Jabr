# Julia quick start

Jabr's Julia package gives you row- and column-major matrix types, structured
views, packed matrices, `*`/`\`/`/`, dense and sparse factorizations, eigen/SVD
decompositions, and a `Jabr.BLAS` drop-in. The pure-Julia kernels work on their own; the optional `Jabr.Zig`
matrix family runs the native Zig kernels.

## Requirements

- **Julia 1.12+**
- **Git 2.29+** to clone the repository (it uses Git's SHA-256 object format)
- **Nothing else**: `Jabr.Zig` and `Float80`/`Float128` arithmetic build
  `libjabr` with the Zig release Jabr pins (about 55 MB, or 100 MB on Windows; downloaded once into
  the user cache (or `ENV["JABR_CACHE_DIR"]`, a directory only you can write to) and checked against its SHA-256 in
  `native/tools/zig-pins.txt`); set `ENV["JABR_ZIG"]` to use your own Zig 0.17+,
  or `ENV["JABR_ZIG_DOWNLOAD"] = "0"` to use the `zig` on `PATH`. A prebuilt
  library can be selected with `JABR_LIB`.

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
family, let Jabr build `libjabr` automatically at precompile/module-load time
with Preferences.jl. Write the preference **before loading `Jabr`**: add a
`[Jabr]` section to your active project's `LocalPreferences.toml` (next to its
`Project.toml`; see
[`examples/LocalPreferences.toml`](https://github.com/mohdibntarek/Jabr/blob/main/examples/LocalPreferences.toml)
for a copyable, commented example):

```toml
[Jabr]
# Build libjabr automatically when Jabr is precompiled/loaded.
compile_zig = true

# Scalar types to compile: f16, f32, f64, f80, f128, c16, c32, c64, c80,
# c128, or ["all"]. Default: ["f32", "f64"].
zig_types = ["f32", "f64"]
```

| Preference | Type | Default | Meaning |
|---|---|---|---|
| `compile_zig` | `Bool` | `false` | Run `zig build lib -Dtypes=<zig_types>` in `native/` automatically when `libjabr` is missing, stale, or built for a different type list. Each type set is built into its own directory, `native/zig-out/prefs/<types>/`. |
| `zig_types` | array of strings | `["f32", "f64"]` | Scalar types compiled into `libjabr`: `f16`, `f32`, `f64`, `f80`, `f128`, `c16`, `c32`, `c64`, `c80`, `c128`, or `"all"`. |
| `precompile_workload` | `Bool` | `true` | Compile the Float32/Float64 GEMM kernels while `Jabr` precompiles (about a minute longer precompile and a larger package image), so the first GEMM does not spend 10-40 s compiling them. Set `false` for faster precompiles while developing Jabr. |

Preferences are compile-time settings read when `Jabr` is precompiled, so
write the file before `using Jabr` / `Pkg.precompile()`. Changing them after
`Jabr` is loaded does not affect the current session; restart Julia (and
optionally run `Pkg.precompile()`) to apply the new values. When
`compile_zig = true`, the build uses the pinned Zig (or `ENV["JABR_ZIG"]`;
`zig` on `PATH` with `ENV["JABR_ZIG_DOWNLOAD"] = "0"`).
`ENV["JABR_LIB"]` takes precedence and points at an explicit existing library
instead. If the automatic build fails (no `zig`, a failed Zig download, the wrong Zig version, a
compile error), loading `Jabr` logs the error and continues without the Zig
backend. In a read-only install (`Pkg.add`), the build goes to a scratch
directory in your depot instead of `native/zig-out/prefs/`; set
`ENV["JABR_ZIG_BUILD_DIR"]` to choose the location (builds go in a
subdirectory per Jabr version and source tree there). A build is reused while
the native sources and `zig_types` are unchanged; after upgrading Zig or
changing build flags, delete that type set's directory to force a rebuild. A
compile error is not retried for an hour unless the sources, `zig_types` or
`zig` change; neither is a failed download of the pinned Zig, unless the
sources, `zig_types` or the download settings (`JABR_ZIG_DOWNLOAD`,
`JABR_CACHE_DIR`, the pin) change.

`Jabr.Zig.configure(; compile_zig=true, types=["f32", "f64"])` writes the same
preferences to the active project's `LocalPreferences.toml` from Julia; restart
Julia afterwards for them to take effect.

`Jabr.Zig.isavailable()` reports whether `libjabr` was found,
`Jabr.Zig.isavailable(T)` whether it was compiled for element type `T`, and
`Jabr.Zig.compiled_types()` lists the compiled tags. If the library is not
built, Zig kernel calls throw an error explaining how to build it; if a
requested element type was not compiled, constructing Zig matrices or vectors
of it throws an `ArgumentError`. The Julia kernels are unaffected.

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
2. [Operations and Julia `LinearAlgebra`](operations.md): understand `*`, `\`, `/`,
   in-place functions, and how Julia `LinearAlgebra` wrappers are handled.
3. [Dense and sparse factorizations](factorizations.md): Cholesky, LDLᵀ, LU,
   QR and LQ factors, sparse CSC inputs, solves, and reconstruction.

When you need lower-level control:

- [Explicit BLAS calls](sugar.md): call `gemm!`, `syrk!`, `trsm!`, and other
  routines directly.
- [`Jabr.BLAS`](blas.md): use BLAS levels 1–3 with
  `LinearAlgebra.BLAS`-compatible signatures.
- [Low-level kernels](low-level.md): work directly with `Jabr.JuliaBlas3`,
  `Jabr.JuliaBlas12`, and flat buffers.
- [Full Julia example](examples.md): see every feature in one runnable file.

## License

Jabr is MIT-licensed (see [LICENSE](../../LICENSE)).
