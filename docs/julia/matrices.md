# Matrices and views

This page covers Jabr's Julia-facing matrix types, structured views, packed
matrices, and element types. For operations on them, see
[Operations and Julia `LinearAlgebra`](operations.md).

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

### Leading dimensions and padded storage (`ld`)

The logical size of a matrix is `rows × cols`, but its **leading dimension**
`ld` is the physical stride between consecutive rows (for `RowMajor`) or
consecutive columns (for `ColMajor`). It matters when the rows or columns do
not sit next to each other in memory — for example when a buffer is padded so
each row starts on an aligned boundary, or when a matrix is a slice of a
larger buffer.

With 1-based matrix indices `(i, j)`, element `(i, j)` lives at

- `RowMajor`: `mem[offset + (i-1)*ld + j]`, with `ld ≥ cols`;
- `ColMajor`: `mem[offset + (j-1)*ld + i]`, with `ld ≥ rows`.

When `ld == cols` (row-major) or `ld == rows` (column-major), the matrix is
tightly packed (no padding). When `ld` is larger, the extra slots between
rows/columns are **padding**: they lie inside the buffer but outside the
logical matrix. Kernels step by `ld` to reach the next row/column and never
read or write the padding slots as matrix entries.

The number of elements the buffer must provide from the start of the matrix
is:

```text
RowMajor:  (rows - 1) * ld + cols
ColMajor:  (cols - 1) * ld + rows
```

(For an empty matrix with `rows == 0` or `cols == 0`, the required span is
`0`.) `ld` must satisfy `ld >= cols` for row-major or `ld >= rows` for
column-major; otherwise construction throws `DimensionMismatch`. A buffer that
is shorter than the span above also throws `DimensionMismatch`.

```julia
# Row-major 2x3 matrix with row stride ld=4: one padding slot per row.
# Logical rows are [1 2 3] and [4 5 6]; the 0s are padding slots.
buf = [1.0, 2.0, 3.0, 0.0,    # row 1: entries 1..3, padding at slot 4
       4.0, 5.0, 6.0]         # row 2: entries 5..7 (no trailing padding needed)
P = RowMajorMatrix(buf, 2, 3; ld=4)
@assert P.ld == 4
@assert strides(P) == (4, 1)      # row stride 4, column stride 1
@assert P[2, 1] == 4.0
@assert length(storage(P)) == 7   # (2-1)*4 + 3

# Column-major 2x3 matrix with column stride ld=3: one padding slot per column.
# Columns are [1, 4], [2, 5], [3, 6]; the 0s are padding.
cbuf = [1.0, 4.0, 0.0,             # column 1, padding at slot 3
        2.0, 5.0, 0.0,             # column 2, padding at slot 6
        3.0, 6.0]                  # column 3
C = ColMajorMatrix(cbuf, 2, 3; ld=3)
@assert C.ld == 3
@assert strides(C) == (1, 3)      # row stride 1, column stride 3
@assert C[2, 3] == 6.0
```

The `ld` keyword is available on both families (`RowMajorMatrix` /
`ColMajorMatrix` and their `Zig` counterparts). For flat row-major buffers,
`rowmajor(data, rows, cols; ld=ld)` is a shorthand for
`RowMajorMatrix(data, rows, cols; ld=ld)`; use
`ColMajorMatrix(data, rows, cols; ld=ld)` for padded column-major buffers.
Related zero-copy operations keep or adjust `ld` consistently:

- `view(A, i:j, k:l)` keeps the parent's `ld` and adjusts `offset`; it does
  not re-pack the submatrix.
- `transpose(A)` swaps the layout and keeps the same `ld`, so a row-major
  `ld` becomes a column-major `ld` (and vice versa).
- `storage(A)` returns the flat `Memory` span including padding slots between
  rows/columns; `length(storage(A))` is the span formula above.
- `unbox(A)` only succeeds when `ld` matches the tight layout (no padding);
  a padded matrix throws an `ArgumentError` because it cannot be reshaped
  without a copy.

Ordinary Julia `Matrix` values are always tightly packed column-major
(`stride(A, 1) == 1`, `stride(A, 2) == size(A, 1)`); wrap them with
`ColMajorMatrix` (zero-copy) or `RowMajorMatrix` (copies) when you need a
specific layout. To wrap already-padded storage without copying, construct a
layout matrix with the explicit `ld` as shown above.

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
Z * Z                               # Zig GEMM
Z * J                               # ArgumentError: Zig combines only with Zig
```

### Element types

| Family | Element types |
|---|---|
| `Jabr.Julia` | any `Number`. `Float32`/`Float64` and their complex types use the SIMD-packed path; everything else (`Float16`, `BigFloat`, `Rational`, `Float80`, ...) uses the generic path. |
| `Jabr.Zig` | the compiled C ABI types: `Float16`, `Float32`, `Float64`, `Float80`, `Float128` and `Complex` of each. Constructing a Zig matrix with any other element type, or one not compiled into the loaded `libjabr` (see the `zig_types` preference), throws `ArgumentError`. Results keep the family: a result whose Zig element type the loaded `libjabr` lacks (for example `similar(A, ComplexF64)`, or a product with a complex Zig matrix when only `f32`/`f64` are compiled) throws at construction; results of non-Zig element types (`map(x -> x > 0, A)`, `similar(A, Int)`) are plain arrays. Zig matrices and vectors (`ZigVector`) combine only with each other; convert other arrays explicitly. Without a loadable `libjabr`, Zig matrices can still be constructed (wrapping is zero-copy); their kernel calls throw an error explaining how to build it. |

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
`Jabr.Zig.compiled_types()` lists the compiled tags, and `Jabr.Zig.libpath()`
the library loaded (on Windows, `bin/jabr.dll` rather than
`lib/libjabr.dll`). The library is built
automatically by the `compile_zig` / `zig_types` preferences — see
[the Julia quick start](index.md#optional-enable-the-zig-kernels) and
[`examples/LocalPreferences.toml`](https://github.com/mohdibntarek/Jabr/blob/main/examples/LocalPreferences.toml)
— or can be pointed to with `ENV["JABR_LIB"]`. `Float80`/`Float128` arithmetic also
needs the library (their `f80`/`f128` helpers are included when the real or
matching complex type is compiled).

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
