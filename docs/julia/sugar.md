# Explicit BLAS calls

The BLAS-3 sugar provides one function per BLAS-3 operation (`gemm!`, `syrk!`,
`trsm!`, ...) with keyword options. It accepts any `AbstractMatrix` in Julia.
The structure-aware API (`*`, `mul!`, `ldiv!`, views and packed matrices) is
described in [Matrices and views](matrices.md) and
[Operations and Julia `LinearAlgebra`](operations.md); it is built on these functions.
For direct control of flat buffers and leading dimensions, see
[Low-level kernels](low-level.md).

The sugar adds no copies for supported Julia layouts. LAPACK is never called;
dense factorizations live in the dedicated factorization guide.

`using Jabr` exports the matrix API. The low-level row-major kernels remain
available under `Jabr.JuliaBlas3`.

## Mutating functions

```julia
gemm!(C, A, B; alpha=one(eltype(C)), beta=zero(eltype(C)), threads=BLAS.get_num_threads(), ws=nothing)
gemm!(C, A, B, alpha, beta; threads=BLAS.get_num_threads(), ws=nothing)
syrk!(C, A; uplo=:L, trans=:N, alpha=one(eltype(C)), beta=zero(eltype(C)), threads=BLAS.get_num_threads(), ws=nothing)
syrk!(C, A, alpha, beta; uplo=:L, trans=:N, threads=BLAS.get_num_threads(), ws=nothing)
syr2k!(C, A, B; uplo=:L, trans=:N, alpha=one(eltype(C)), beta=zero(eltype(C)), threads=BLAS.get_num_threads(), ws=nothing)
herk!(C, A; uplo=:L, trans=:N, alpha=one(real(eltype(C))), beta=zero(real(eltype(C))), threads=BLAS.get_num_threads(), ws=nothing)
her2k!(C, A, B; uplo=:L, trans=:N, alpha=one(eltype(C)), beta=zero(real(eltype(C))), threads=BLAS.get_num_threads(), ws=nothing)
symm!(C, A, B; side=:L, uplo=:L, alpha=one(eltype(C)), beta=zero(eltype(C)), threads=BLAS.get_num_threads(), ws=nothing)
hemm!(C, A, B; side=:L, uplo=:L, alpha=one(eltype(C)), beta=zero(eltype(C)), threads=BLAS.get_num_threads(), ws=nothing)
trmm!(A, B; side=:L, uplo=:L, transa=:N, diag=:N, alpha=one(eltype(B)), threads=BLAS.get_num_threads(), ws=nothing)
trsm!(A, B; side=:L, uplo=:L, transa=:N, diag=:N, alpha=one(eltype(B)), threads=BLAS.get_num_threads(), ws=nothing)
gemmt!(C, A, B, alpha=true, beta=false; uplo=:U, threads=BLAS.get_num_threads(), ws=nothing)
```

`threads` defaults to `Jabr.BLAS.get_num_threads()`, which is 1 unless changed
with `Jabr.BLAS.set_num_threads(n)`. Each mutating function also accepts `alpha` (and `beta` where applicable) as
positional arguments. Options are parsed from symbols, characters, or strings
(`:L`/`'L'`/`"L"`, `:N`/`'N'`, `:U`, and so on). `transa` and `trans` accept
`N`/`T`/`C`; `syrk!`/`syr2k!` accept `N`/`T` and `herk!`/`her2k!` accept
`N`/`C` (with `T` accepted as conjugate transpose for Hermitian variants).

`gemmt!` updates one triangle (`uplo`) of `C = alpha * A * B + beta * C` and
leaves the other untouched (GEMMT).

## Non-mutating convenience wrappers

`gemm`, `syrk`, `herk`, `syr2k`, `her2k`, `symm`, `hemm`, `trmm`, and `trsm`
allocate the result and call the corresponding mutating function. The rank-k
non-mutating wrappers return a full symmetric/Hermitian matrix by mirroring the
computed triangle.

## Column-major mapping

A column-major `m x n` matrix is a row-major `n x m` matrix (its transpose), so
plain Julia matrices map onto the row-major kernels with a zero-copy layout
swap:

- `gemm!(C, A, B)` on column-major `C` solves `C^T = alpha * B^T * A^T + beta * C^T`
  by swapping the operands and using transposed/descriptor flags.
- `syrk!`, `herk!`, `syr2k!`, and `her2k!` swap the requested triangle
  (`:L <-> :U`) and select the matching low-level orientation. Complex
  conjugate-transpose variants are mapped with conjugation flags where the
  layout permits it.
- `symm!`/`hemm!` swap `side` and triangle and multiply on the transposed
  equation.
- `trmm!`/`trsm!` swap `side`, flip the stored triangle, and keep the
  effective `transa`/`diag` on the transposed equation.

Supported zero-copy operands and results are dense `Matrix` values, unit-stride
`SubArray` views (including padded leading dimensions `stride(X, 2) > size(X, 1)`),
`RowMajorMatrix`/`ColMajorMatrix` wrappers, and `Transpose` wrappers (and real
`Adjoint` wrappers, where conjugation is the identity). A few orientations that
cannot be represented by an `N`/`T`/`C` flag (for example a complex `Adjoint`
of a column-major matrix in a rank-k call) are materialized internally. Other
`AbstractMatrix` types fall back to generic scalar loops without copying; their
`getindex`/`setindex!` methods must be defined. Zig matrices never take that
fallback: an operand the Zig kernels cannot describe throws.

Dimensions are validated through `size` before any call, and failures throw
`DimensionMismatch` naming the operands (for example `gemm!: C is ... A is ...
B is ...`). Element types of the operands must match, and `threads >= 1` is
required.

## Default workspace and growth policy

When `ws === nothing`, the sugar API uses a workspace cached in
`task_local_storage()`, keyed by backend and element type:
`(:jabr_workspace, T)` for the Julia kernels and `(:jabr_zig_workspace, T)`
for the Zig kernels. A `Jabr.Zig` output selects the Zig backend; any other
output selects the Julia one. Each Julia task gets its own workspaces, so
concurrent `Threads.@spawn` tasks never share packing buffers.

The cached workspace grows monotonically: a call with `threads = t` replaces
the task's cache when its current `max_threads < t`, allocating
`JuliaBlas3.Workspace(T, t)`. Calls with smaller thread counts reuse the larger
workspace without shrinking it. Passing an explicit `ws` bypasses the cache
and selects the backend by its type. It must be a `JuliaBlas3.Workspace{T}`
or a `Jabr.Zig.Workspace{T}` (`Jabr.Zig.Workspace{T}(max_threads)`) with
`ws.max_threads >= threads`.

## Zero-copy matrix wrappers

The [layout matrices](matrices.md#matrix-types) (`RowMajorMatrix`,
`ColMajorMatrix` and their Zig counterparts) are first-class operands and
outputs, and a Zig output runs the Zig kernels. These helpers wrap existing
storage without copying:

```julia
data = vec(permutedims(A))
rm = rowmajor(data, size(A)...)      # A as a row-major matrix; shares data
cm = colmajor(A)                     # column-major layout matrix sharing A's memory
unbox(cm)                            # the Matrix over the same memory
unbox(rm)                            # transpose(Matrix) over the same memory
```

`colmajor` accepts column-major strided matrices and views, layout matrices,
and `transpose` of a row-major layout matrix. `rowmajor` accepts row-major
storage, layout matrices, and `transpose` or real `adjoint` of column-major
storage. It also wraps a flat vector, with `rowmajor(data, rows, cols; ld)`.
Both throw `ArgumentError` when a copy would be needed. `unbox` throws for
padded matrices, which cannot be reshaped zero-copy; use `Matrix(A)` to copy.

`trsm!`/`trmm!` also accept Jabr's triangular views and Julia `LinearAlgebra`'s
triangular wrappers. The wrapper selects the stored triangle, and `side`,
`transa` and `diag` compose with it.

## Example

```julia
using Jabr

A = [1.0 2.0 3.0; 4.0 5.0 6.0]
B = [1.0 0.0; 0.0 1.0; 1.0 1.0]
C = zeros(2, 2)

gemm!(C, A, B)                         # C = A * B
gemm!(C, A, transpose(A))              # transposed wrapper, no copy
gemm!(C, A, B, 2.0, -1.0; threads=4)   # alpha/beta and thread count
S = fill(NaN, 2, 2)
syrk!(S, A; uplo=:L)                   # lower triangle only
X = copy(B); L = [2.0 0.0 0.0; 1.0 1.0 0.0; 0.0 3.0 4.0]
trsm!(L, X; side=:L, uplo=:L)          # solve L * X = B in place
```
