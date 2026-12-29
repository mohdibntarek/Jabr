# `Jabr.BLAS`

`Jabr.BLAS` provides BLAS levels 1, 2 and 3 with the calling conventions of
`LinearAlgebra.BLAS`, computed by Jabr's own kernels instead of an external
BLAS. Code written against `LinearAlgebra.BLAS` usually ports by changing the
module name:

```julia
using Jabr
const B = Jabr.BLAS

x = rand(10); y = rand(10); A = rand(10, 10)
B.dot(x, y)
B.axpy!(2.0, x, y)                     # y = 2x + y
B.gemv!('T', 1.0, A, x, 0.0, y)        # y = Aᵀ x
B.trsv!('L', 'N', 'U', A, x)           # unit lower triangular solve
B.syr!('U', 0.5, x, A)                 # A += 0.5 x xᵀ (upper triangle)
B.gemm('N', 'C', A, A)                 # A Aᴴ
```

Options are characters as in LinearAlgebra (`'N'`/`'T'`/`'C'`, `'U'`/`'L'`,
`'L'`/`'R'` for the side, `'N'`/`'U'` for the diagonal). Invalid options throw
`ArgumentError`, and size mismatches throw `DimensionMismatch`.

## Functions

| Level | Functions |
|---|---|
| 1 | `dot`, `dotu`, `dotc`, `nrm2`, `asum`, `iamax`, `axpy!`, `axpby!`, `scal!`/`scal`, `blascopy!`, `rot!`, `swap!`, `rotg`, `rotm!`, `rotmg`, and the unexported `Jabr.BLAS.copyto!(dest, rdest, src, rsrc)` |
| 2, general | `gemv!`/`gemv`, `gbmv!`/`gbmv` (band), `ger!`/`geru!`/`gerc!` |
| 2, symmetric/Hermitian | `symv!`/`symv`, `hemv!`/`hemv`, `sbmv!`/`sbmv`, `hbmv!`/`hbmv` (band), `spmv!`, `hpmv!` (packed), `syr!`, `her!`, `syr2!`, `her2!`, `spr!`, `hpr!`, `spr2!`, `hpr2!` |
| 2, triangular | `trmv!`/`trmv`, `trsv!`/`trsv`, `tbmv!`/`tbsv!` (band), `tpmv!`/`tpsv!` (packed) |
| 3 | `gemm!`/`gemm`, `gemmt!`/`gemmt`, `symm!`/`symm`, `hemm!`/`hemm`, `syrk!`/`syrk`, `herk!`/`herk`, `syr2k!`/`syr2k`, `her2k!`/`her2k`, `trmm!`/`trmm`, `trsm!`/`trsm` |

`LinearAlgebra.BLAS` does not wrap `swap!`, `rotg`, `rotm!`, `rotmg`, `gerc!`,
`syr2!`, `her2!`, `hpr!`, `spr2!`, `hpr2!`, `hbmv!`, `tbmv!`, `tbsv!`,
`tpmv!` or `tpsv!`; `Jabr.BLAS` provides them with the reference BLAS argument
order.

Level-1 routines accept any `AbstractVector`, including strided and reversed
views, and the `(n, x, incx)` strided forms (`dot(n, x, incx, y, incy)`,
`axpy!(n, a, x, incx, y, incy)`, `scal!(n, a, x, incx)`, ...). Band storage
follows BLAS: `A[i, j] = AB[ku + 1 + i - j, j]`. Packed storage is a vector
holding one triangle column by column. `iamax` returns the 1-based logical
index (0 for an empty vector).

## Backends

The Zig kernels run when any matrix or vector argument is a
`Jabr.Zig.LayoutMatrix`, or inside `with_backend(:zig)`. Otherwise the
pure-Julia kernels run:

```julia
Jabr.BLAS.with_backend(:zig) do
    Jabr.BLAS.gemv('N', A, x)          # Zig GEMV on a plain Matrix
end
Jabr.BLAS.gemv('N', ZigColMajorMatrix(A), x)   # Zig because of the argument
```

`Jabr.BLAS.BACKEND` is the `ScopedValue` that `with_backend` sets, so the
choice is task-local and nests. An argument the selected backend cannot
handle always falls back to the Julia kernels. Examples are an element type
outside Zig's set (`BigFloat`, `Rational`, integers) and an array that is not
strided. Matrices may be `Matrix`, strided views (including padded ones),
`transpose`/`adjoint` wrappers, or layout matrices of either family in either
layout.

## Threads

`Jabr.BLAS.set_num_threads(n)` sets the default worker count, and
`Jabr.BLAS.get_num_threads()` reads it. As in `LinearAlgebra.BLAS`, the
setting is global. It applies to the Level-3 functions here and to every
other Jabr call that does not pass `threads` explicitly: the BLAS-3 sugar,
`*`, `\`, `/`, `Jabr.mul!` and the rest. The default is 1. Levels 1 and 2
always run single-threaded.

## Differences from `LinearAlgebra.BLAS`

`test/linalg/blas.jl` ports LinearAlgebra's BLAS tests and runs them on both
backends. Jabr is more permissive in a few places, each marked `# Jabr:` in the
port:

- `asum`, `nrm2` and the other level-1 reductions accept non-vector-like views
  and read them elementwise instead of throwing.
- `iamax` on a negatively strided vector returns the logical index.
- Packed routines accept packed vectors with non-unit stride.
- Matrices with a non-unit row stride run on the generic kernels instead of
  throwing.
- Zero-stride inputs (`incx = 0`) are read as BLAS defines them; a zero-stride
  destination throws `ArgumentError`.
