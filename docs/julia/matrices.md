# Matrices and views

This page covers Jabr's Julia-facing matrix types, structured views, packed
matrices, and element types. For operations on them, see
[Operations and LinearAlgebra](operations.md).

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
  the [BLAS-3 sugar](sugar.md#zero-copy-matrix-wrappers). `unbox` returns the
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
| `Jabr.Zig` | the compiled C ABI types: `Float16`, `Float32`, `Float64`, `Float80`, `Float128` and `Complex` of each. Constructing a Zig matrix with any other element type, or one not compiled into the loaded `libjabr` (see the `zig_types` preference), throws `ArgumentError`. |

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

`Jabr.Zig.isavailable()` reports whether `libjabr` can be loaded,
`Jabr.Zig.isavailable(T)` whether it was compiled for element type `T`, and
`Jabr.Zig.compiled_types()` lists the compiled tags. The library is
`native/zig-out/lib/libjabr.<ext>` (build it manually with `zig build lib` in
`native/`, default types `f32` and `f64`, or enable the `compile_zig` /
`zig_types` preferences — see [the Julia quick start](index.md#optional-enable-the-zig-kernels)
and [`examples/LocalPreferences.toml`](../../examples/LocalPreferences.toml))
or the path in `ENV["JABR_LIB"]`. `Float80`/`Float128` arithmetic also needs
the library (their `f80`/`f128` helpers are included when the real or matching
complex type is compiled).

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
