# Julia matrix API

This page covers Jabr's high-level Julia API: the matrix types, structured
views and packed matrices, and the LinearAlgebra-style operations on them.
[`Jabr.BLAS`](blas.md) mirrors `LinearAlgebra.BLAS` function by function.
[BLAS-3 sugar](api.md) documents the `gemm!`/`syrk!`/`trsm!`-style calls. The
[low-level kernels](blas12.md) are documented last.

Jabr depends on no packages, not even `LinearAlgebra`. Its operations are its
own functions (`Jabr.mul!`, `Jabr.ldiv!`, ...). When `LinearAlgebra` is
loaded, a package extension routes LinearAlgebra's functions and wrapper
types to them as well (see [LinearAlgebra integration](#linearalgebra-integration)).

## Matrix types

Every Jabr matrix stores a logical `rows × cols` matrix in a Julia
`Memory{T}`. The storage starts at a 0-based `offset`, has a leading dimension
`ld`, and uses one of two layouts:

| Layout | Element `(i, j)` lives at | Constraint |
|---|---|---|
| `RowMajor` | `mem[offset + (i-1)*ld + j]` | `ld ≥ cols` |
| `ColMajor` | `mem[offset + (j-1)*ld + i]` | `ld ≥ rows` |

Two families have the same representation. They differ only in the kernels
they dispatch to:

| Type | Alias | Kernels |
|---|---|---|
| `Jabr.Julia.RowMajorMatrix{T}` | `RowMajorMatrix` | pure Julia |
| `Jabr.Julia.ColMajorMatrix{T}` | `ColMajorMatrix` | pure Julia |
| `Jabr.Zig.RowMajorMatrix{T}` | `ZigRowMajorMatrix` | Zig (`libjabr`) |
| `Jabr.Zig.ColMajorMatrix{T}` | `ZigColMajorMatrix` | Zig (`libjabr`) |

`Jabr.Julia.LayoutMatrix{T,L}` and `Jabr.Zig.LayoutMatrix{T,L}` are the
underlying parametric types. Both subtype `AbstractLayoutMatrix{T,L}`, which
subtypes `AbstractMatrix{T}`. The layout is a type parameter, so each kernel
call resolves the storage orientation at compile time. A column-major operand
is the row-major storage of its transpose, so every mix of layouts maps onto a
single kernel call with no copies.

### Construction

```julia
using Jabr

A = ColMajorMatrix([1.0 2.0; 3.0 4.0])      # shares the Matrix's memory
R = RowMajorMatrix([1.0 2.0; 3.0 4.0])      # copies (the Matrix is column-major)
F = RowMajorMatrix(buf, 2, 3; ld=4)         # wraps a flat buffer, no copy
U = ZigColMajorMatrix{Float32}(undef, 3, 3) # uninitialized
S = similar(A, ComplexF64, (4, 4))          # same family and layout
```

- `fam.ColMajorMatrix(X)` and `fam.RowMajorMatrix(X)` share `X`'s memory when
  it is already stored in the requested layout: a `Matrix`, a contiguous or
  padded unit-stride view, a layout matrix of either family, or the
  `transpose` of the opposite layout. Otherwise they copy.
- `fam.RowMajorMatrix(data, rows, cols; ld=cols)` and
  `fam.ColMajorMatrix(data, rows, cols; ld=rows)` wrap a `Vector`, a `Memory`
  or a contiguous view of one. Bad sizes or leading dimensions throw
  `DimensionMismatch`.
- `rowmajor(...)`, `colmajor(...)` and `unbox(A)` are the zero-copy helpers of
  the [BLAS-3 sugar](api.md#zero-copy-matrix-wrappers). `unbox` returns the
  `Matrix` (or its `transpose`) over the same memory when `A` is unpadded.
- `storage(A)` returns the stored elements as a view of the `Memory`, and
  `layout(A)` returns `RowMajor()` or `ColMajor()`.

### Zero-copy operations

| Operation | Result |
|---|---|
| `transpose(A)`, real `adjoint(A)` | same buffer, opposite layout |
| `view(A, i:j, k:l)` | sub-matrix of the same family, same `ld` |
| `Zig.ColMajorMatrix(J)` for a `Julia.ColMajorMatrix` `J` (and the reverse) | same buffer, other backend |
| `unbox(A)` | `Matrix` or `transpose(Matrix)` over the same memory |
| `conjview(A)` | lazy elementwise conjugate (`ConjView`) |

Switching backends costs nothing:

```julia
J = ColMajorMatrix(rand(1000, 1000))
Z = ZigColMajorMatrix(J)            # same memory, Zig kernels
storage(Z) === storage(J)           # true
Z * J                               # Zig GEMM (the first Jabr factor's family)
```

### Element types

| Family | Element types |
|---|---|
| `Jabr.Julia` | any `Number`. `Float32`/`Float64` and their complex types use the SIMD-packed path; everything else (`Float16`, `BigFloat`, `Rational`, `Float80`, ...) uses the generic path. |
| `Jabr.Zig` | the C ABI types only: `Float16`, `Float32`, `Float64`, `Float80`, `Float128` and `Complex` of each. Constructing a Zig matrix with any other element type throws `ArgumentError`. |

`Float80` and `Float128` (exported) mirror Zig's `f80` (x87 80-bit extended
precision, stored in 16 bytes) and `f128` (IEEE binary128) bit for bit.
Arithmetic, comparison, rounding, parsing and printing call the Zig library,
so results match Zig exactly. They convert to and from `Float64`, integers,
`BigFloat` and strings:

```julia
x = Float80(1) / Float80(3)
Float64(x), BigFloat(x), string(x)
C = ZigRowMajorMatrix(Float128.(rand(4, 4))) * ZigColMajorMatrix(Float128.(rand(4, 4)))
```

`Jabr.Zig.isavailable()` reports whether `libjabr` can be loaded. The library
is `native/zig-out/lib/libjabr.<ext>` (build it with `zig build lib` in
`native/`) or the path in `ENV["JABR_LIB"]`. `Float80`/`Float128` arithmetic
also needs the library.

## Structured views

Views reinterpret a dense matrix and never copy. Pass them anywhere a matrix is
accepted:

| View | Value | Reads |
|---|---|---|
| `lower(A)`, `upper(A)` | lower/upper triangular part of `A` | one triangle |
| `unitlower(A)`, `unitupper(A)` | same, with an implicit unit diagonal | strict triangle |
| `symmetric(A, uplo=:U)` | symmetric matrix from triangle `uplo` | one triangle |
| `hermitian(A, uplo=:U)` | Hermitian matrix from triangle `uplo` (real diagonal) | one triangle |
| `conjview(A)` | `conj.(A)` | all |

`transpose` and `adjoint` of a view return a view (for example, the transpose of
`lower(A)` is `upper(transpose(A))`). `TriangularView`, `SymmetricView`,
`HermitianView` and `ConjView` are the view types. Views of plain `Matrix`
values and strided views work too.

## Packed matrices

Packed matrices store one triangle of an `n × n` matrix contiguously:
`packedlength(n) = n(n+1)/2` elements instead of `n²`. Like the dense types,
they come in two families with identical storage:

| Julia kernels | Zig kernels | Value |
|---|---|---|
| `PackedSymmetric{T}` (`Jabr.Julia.PackedSymmetric`) | `ZigPackedSymmetric` (`Jabr.Zig.PackedSymmetric`) | `S = Sᵀ` |
| `PackedHermitian{T}` | `ZigPackedHermitian` | `H = Hᴴ` (real diagonal) |
| `PackedTriangular{T}` | `ZigPackedTriangular` | upper or lower triangular, optionally unit diagonal |

The layout parameter selects the packing order. `ColMajor` (the default) packs
column by column, as BLAS/LAPACK `xSPMV` do; `RowMajor` packs row by row. A
row-packed triangle is exactly the column-packed opposite triangle of the
transpose, so `transpose(P)` is zero-copy and one set of kernels serves both
orders.

```julia
P = PackedSymmetric(A; uplo=:L)                     # pack the lower triangle of A (copies)
H = ZigPackedHermitian(A; uplo=:U, layout=RowMajor)
T = PackedTriangular(A; uplo=:U, unit=true)
V = PackedSymmetric(v, n; uplo=:U)                  # wrap existing packed data, no copy
W = PackedHermitian{ComplexF64}(undef, n; uplo=:L)
Z = ZigPackedSymmetric(P)                           # same memory, Zig kernels
```

- `P[i, j]` reads any element. The other triangle is mirrored (conjugated for
  Hermitian matrices); a triangular matrix reads zero there. Writing outside
  the stored triangle throws `ArgumentError`, as does writing the diagonal of
  a unit triangular matrix.
- `storage(P)` returns the packed elements, `copy`, `Matrix` and `==` behave
  as expected. `transpose` and `adjoint` are zero-copy. For complex symmetric
  or triangular matrices, `adjoint` is a lazy `conjview` of the transpose.
- `rankupdate!(P, x, α=1)` computes `P += α x xᵀ` (symmetric) or
  `P += α x xᴴ` (Hermitian). `rankupdate!(P, x, y, α)` performs the rank-2
  update `P += α x yᵀ + α y xᵀ` (Hermitian: `α x yᴴ + conj(α) y xᴴ`). Both
  touch only the stored triangle (SPR/SPR2, HPR/HPR2).

Every operation in the next section accepts packed matrices on either side.

## Operations

`*`, `\` and `/` are extended for Jabr's types. The in-place functions are
`Jabr`'s own, follow LinearAlgebra's signatures, and are not exported (so they
never clash with LinearAlgebra's):

| Call | Meaning |
|---|---|
| `A * B`, `A * x` | product; the result has the family and layout of the first Jabr factor |
| `Jabr.mul!(C, A, B, α=true, β=false)` | `C = α A B + β C` |
| `Jabr.lmul!(A, B)`, `Jabr.rmul!(B, A)` | `B = A B`, `B = B A` in place |
| `A \ B`, `Jabr.ldiv!(A, B)`, `Jabr.ldiv!(Y, A, B)` | triangular solve `A X = B` |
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
Hermitian view. Mixed layouts and mixed families are fine.

The semantics follow LinearAlgebra:

- **Strong zero**: with `β == 0`, `C` is overwritten, so `NaN`s in `C` do not
  propagate. With `α == 0`, `C` is only scaled by `β`.
- **Aliasing**: `mul!` throws `ArgumentError` when `C` shares memory with `A`
  or `B`.
- **Dimensions**: mismatches throw `DimensionMismatch` with LinearAlgebra's
  messages.
- **Element types**: mixed element types are promoted. A real triangular
  factor can divide a complex right-hand side, for example. In-place
  operations keep the destination's type.
- **Solves**: `\`, `/`, `ldiv!` and `rdiv!` need a triangular factor. General
  matrices throw `ArgumentError`, because factorizations (LU, Cholesky, ...)
  are out of Jabr's BLAS-level scope.

The worker count is `Jabr.BLAS.get_num_threads()`, which defaults to 1; change
it with `Jabr.BLAS.set_num_threads(n)`. The backend follows the output: a `Jabr.Zig` output runs the Zig kernels with
a cached Zig workspace. Any other output (a Julia-family matrix, `Matrix`, a
view) runs the Julia kernels. Products and solves with a packed matrix run on
the packed matrix's family instead. The workspace is cached per task and element
type (see [BLAS-3 sugar](api.md#default-workspace-and-growth-policy)). `*`,
`\` and `/` run on the family of their result, which is the family of the
first Jabr factor.

## LinearAlgebra integration

When `LinearAlgebra` is loaded, the `JabrLinearAlgebraExt` extension adds two
things:

- `LinearAlgebra.mul!`, `lmul!`, `rmul!`, `ldiv!` and `rdiv!` call the Jabr
  versions for Jabr operands. These are layout matrices, views and packed
  matrices, plus LinearAlgebra wrappers around layout matrices. The extension
  does not take over plain `Matrix` arithmetic, which would be type piracy.
- LinearAlgebra's wrappers are understood as operands, nested in any order:
  `Transpose`, `Adjoint`, `LowerTriangular`, `UpperTriangular`,
  `UnitLowerTriangular`, `UnitUpperTriangular`, `Symmetric` and `Hermitian`.
  For example, `Symmetric(adjoint(A), :L)`, `transpose(LowerTriangular(A))`,
  `LowerTriangular(Symmetric(A))` (the lower triangle of the symmetric
  matrix), `Hermitian(transpose(A))` and `Adjoint(PackedHermitian(...))` all
  map onto the same kernel calls as Jabr's own views.

```julia
using Jabr, LinearAlgebra
A = ZigColMajorMatrix(rand(100, 100)); B = ZigRowMajorMatrix(rand(100, 100))
C = similar(A)
mul!(C, Symmetric(A, :L), B)            # Zig SYMM
X = UpperTriangular(A)' \ B             # Zig TRSM
mul!(C, transpose(LowerTriangular(A)), B, 2.0, 1.0)
```

The test suite ports the BLAS-level parts of LinearAlgebra's own tests
(`blas.jl`, `matmul.jl`, `testtriag.jl`/`triangular.jl` and `symmetric.jl`) and
runs them for both families and layouts. Each deliberate difference is marked
`# Jabr:`.
