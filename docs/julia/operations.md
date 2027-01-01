# Operations and Julia `LinearAlgebra`

This page explains the operations on dense, structured, and packed operands:
`*`, `\`, `/`, in-place updates, backend and thread selection, and optional
Julia `LinearAlgebra` integration. For direct BLAS calls, see
[Explicit BLAS calls](sugar.md).

## Operations

`*`, `\` and `/` are extended for Jabr's types. The in-place functions are
`Jabr`'s own, follow Julia `LinearAlgebra`'s signatures, and are not exported (so they
never clash with Julia `LinearAlgebra`'s):

| Call | Meaning |
|---|---|
| `A * B`, `A * x` | product; the result has the family and layout of the first Jabr factor |
| `Jabr.mul!(C, A, B, α=true, β=false)` | `C = α A B + β C` |
| `Jabr.lmul!(A, B)`, `Jabr.rmul!(B, A)` | `B = A B`, `B = B A` in place |
| `A \ B`, `Jabr.ldiv!(A, B)`, `Jabr.ldiv!(Y, A, B)` | triangular solve (TRSM); general dense matrices solve by factorization |
| `B / A`, `Jabr.rdiv!(B, A)` | triangular solve `X A = B` |
| `gemmt!(C, A, B, α=true, β=false; uplo=:U)` | one triangle of `α A B + β C` (GEMMT) |
| `rankupdate!(P, x[, y], α)` | packed rank-1/2 update |

Each call inspects the structure of its operands and issues one kernel call:

| Operands | Kernel |
|---|---|
| dense × dense | GEMM |
| symmetric/Hermitian (view, wrapper or packed) × dense, either side | SYMM/HEMM, or SPMV per column for packed |
| triangular (view, wrapper or packed) × dense, either side | TRMM (TPMV per column for packed) |
| triangular `\` dense, dense `/` triangular | TRSM (TPSV per column for packed) |
| structured × structured | one factor is materialized, then the rules above |
| matrix × vector | GEMV, SYMV/HEMV, TRMV, SPMV/TPMV |

`transpose`, `adjoint` and `conjview` are absorbed into the kernel flags with no
copies, including nested combinations such as the adjoint of a conjugated
Hermitian view. Mixed layouts are fine; Zig matrices and vectors combine only
with each other (convert other arrays explicitly), as described in
[Matrices and views](matrices.md).

The semantics follow Julia `LinearAlgebra`:

- **Strong zero**: with `β == 0`, `C` is overwritten, so `NaN`s in `C` do not
  propagate. With `α == 0`, `C` is only scaled by `β`.
- **Aliasing**: `mul!` throws `ArgumentError` when `C` shares memory with `A`
  or `B`.
- **Dimensions**: mismatches throw `DimensionMismatch` with Julia `LinearAlgebra`'s
  messages.
- **Element types**: mixed element types are promoted. A real triangular
  factor can divide a complex right-hand side, for example. In-place
  operations keep the destination's type. Zig arrays are the exception: they
  combine only with Zig arrays of the same element type, and anything else
  throws `ArgumentError` (convert explicitly, e.g.
  `ZigColMajorMatrix{ComplexF64}(A)`). Scalars (`alpha`, `beta`) are converted
  to the Zig arrays' element type.
- **Broadcasting**: `A .+ 1`, `A + B` and the like on Zig arrays give Zig
  arrays; element types Zig cannot hold (`A .> 0` gives `Bool`) give plain
  arrays.
- **Solves**: triangular `\`, `/`, `ldiv!` and `rdiv!` use TRSM directly.
  For dense square matrices, `\` and `ldiv!` factorize internally (pivoted
  LDLᵀ for symmetric/Hermitian views, LU otherwise). With LinearAlgebra
  loaded, `/` does the same as `(Aᵀ \ Bᵀ)ᵀ`, with the result in `B`'s family
  and layout; `rdiv!` remains triangular. Explicit factorization objects and their solves are documented
  in [Dense factorizations](factorizations.md).

The worker count is `Jabr.BLAS.get_num_threads()`, which defaults to 1; change
it with `Jabr.BLAS.set_num_threads(n)`. The backend follows the output: a `Jabr.Zig` output runs the Zig kernels with
a cached Zig workspace. Any other output (a Julia-family matrix, `Matrix`, a
view) runs the Julia kernels. Products and solves with a packed matrix run on
the packed matrix's family instead. The workspace is cached per task and element
type (see [BLAS-3 sugar](sugar.md#default-workspace-and-growth-policy)). `*`,
`\` and `/` run on the family of their result, which is the family of the
first Jabr factor.

## Julia `LinearAlgebra` integration

When `LinearAlgebra` is loaded, the `JabrLinearAlgebraExt` extension adds:

- `LinearAlgebra.mul!`, `lmul!`, `rmul!`, `ldiv!` and `rdiv!` call the Jabr
  versions for Jabr operands. These are layout matrices, views and packed
  matrices, plus Julia `LinearAlgebra` wrappers around layout matrices. The extension
  does not take over plain `Matrix` arithmetic, which would be type piracy.
- Julia `LinearAlgebra`'s wrappers are understood as operands, nested in any order:
  `Transpose`, `Adjoint`, `LowerTriangular`, `UpperTriangular`,
  `UnitLowerTriangular`, `UnitUpperTriangular`, `Symmetric` and `Hermitian`.
  For example, `Symmetric(adjoint(A), :L)`, `transpose(LowerTriangular(A))`,
  `Hermitian(transpose(A))` and `Adjoint(PackedHermitian(...))` all map onto
  the same kernel calls as Jabr's own views. A nesting no kernel takes, such
  as `LowerTriangular(Symmetric(A))`, runs the generic Julia loops for Julia
  matrices and throws an `ArgumentError` for Zig matrices. A triangular
  wrapper around the opposite triangle, such as
  `UpperTriangular(LowerTriangular(A))` (a diagonal matrix), throws in Jabr's
  own functions. `\` and `/` with a `Symmetric` or `Hermitian` wrapper of a
  `Jabr.Julia` layout matrix (`B / Symmetric(J)`) use Jabr's dense solve.
- **On Zig data, LinearAlgebra's wrapper constructors give Jabr's views**:
  `UpperTriangular(Z)` is `upper(Z)`, `Symmetric(Z, :L)` is `symmetric(Z, :L)`, `Transpose(Z)`
  and `Adjoint(Z)` are `transpose(Z)` and `adjoint(Z)`, and so on, at any
  nesting depth (`LowerTriangular(Symmetric(Z))` is
  `lower(symmetric(Z))`). This covers Zig matrices, Zig packed matrices,
  views of Zig matrices (`view(Z, [2, 1], :)`, whose transpose is a view of
  `transpose(Z)`) and Jabr views of these. `*`, `\` and `/` then run on the
  Zig kernels or throw an `ArgumentError`. Note that
  `UpperTriangular(Z) isa UpperTriangular` is `false`. As in LinearAlgebra,
  wrapping a view in its own kind returns it (`Symmetric(symmetric(Z))`).
  This applies to the one-argument (and `uplo`) constructors; other
  LinearAlgebra wrappers, such as `UpperHessenberg(Z)` or the parametric
  constructors (`Symmetric{T,typeof(Z)}(Z, 'U')`), are not converted, and
  neither are wrappers of reshapes of Zig matrices (`reshape(Z, 4, 4)`).
- **LinearAlgebra's factorizations and matrix functions throw on Jabr
  matrices**: Zig and `Jabr.Julia` layout matrices, packed matrices, and Jabr
  views of any data (`upper(P)`, `symmetric(J)`, ...), and LinearAlgebra's
  `Symmetric`/`Hermitian`/triangular wrappers of these up to two deep
  (`Symmetric(J)`, `LowerTriangular(Symmetric(J))`). `cholesky`, `lu`,
  `qr`, `bunchkaufman`, `factorize`, `eigen`, `svd`, `inv`, `det`, `exp`,
  `sqrt`, `log`, `A^p` for a non-integer `p`, and so on would run Julia's
  generic code. Use Jabr's own factorizations and decompositions
  (`Jabr.cholesky`, `Jabr.lu`, `Jabr.qr`, `Jabr.eigen`, `Jabr.svd`, ...), or
  convert with `Matrix(A)`. Integer powers `A^n` with
  `n ≥ 0` (and integer-valued `A^2.0`) are products (Jabr's `*`); a
  negative power needs `inv` and throws. Plain matrices and LinearAlgebra's
  wrappers of them keep LinearAlgebra's methods. Solving Zig data with a LinearAlgebra
  factorization (`lu(P) \ Z`, `Z / qr(P)`) throws too; the in-place
  `ldiv!(F, Z)` and `rdiv!(Z, F)` with a LinearAlgebra factorization `F` are
  not intercepted, and neither is `mul!` into a view of a Zig matrix
  (`mul!(view(C, p, :), A, B)`).
- Zig data (a Zig matrix or vector, a view of one, or Jabr views of these
  nested up to three deep) as the right-hand side of `\` or the numerator of `/` with another
  divisor (`P \ Z`, `Z / P`, including LinearAlgebra's structured matrices
  and SparseArrays' sparse matrices) also runs on Jabr; it throws unless `P`
  is on Zig too. `x \ A` with a vector `x` is LinearAlgebra's
  least-squares solve, which runs through Jabr's products; `A / x` (and
  `x' \ A`) would run LinearAlgebra's generic QR, so it throws for Zig `A`.
  `x / A` gives a vector, as in LinearAlgebra.
  A package with its own `\(::TheirMatrix, ::AbstractMatrix)` needs a
  tie-breaker for Zig data on the right, as `JabrSparseArraysExt` has for
  SparseArrays.

```julia
using Jabr, LinearAlgebra
A = ZigColMajorMatrix(rand(100, 100)); B = ZigRowMajorMatrix(rand(100, 100))
C = similar(A)
mul!(C, Symmetric(A, :L), B)            # Zig SYMM
X = UpperTriangular(A)' \ B             # Zig TRSM
mul!(C, transpose(LowerTriangular(A)), B, 2.0, 1.0)
```

The test suite ports the BLAS-level parts of Julia `LinearAlgebra`'s own tests
(`blas.jl`, `matmul.jl`, `testtriag.jl`/`triangular.jl` and `symmetric.jl`) and
runs them for both families and layouts. Each deliberate difference is marked
`# Jabr:`.
