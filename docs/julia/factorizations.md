# Dense and sparse factorizations

Jabr provides dense and sparse **Cholesky**, **LDLᵀ** (unpivoted and
Bunch–Kaufman), **LU/KLU** (partial pivoting), **QR** (blocked, column-pivoted
and sparse rank-revealing), and **LQ** factorizations. Dense factors work on
both matrix families:

- `Jabr.Julia` matrices run the pure-Julia algorithms on the Julia BLAS-3
  kernels.
- `Jabr.Zig` matrices run the native Zig algorithms through the C ABI on the
  Zig BLAS-3 kernels.

Neither path calls a host BLAS or LAPACK routine. The algorithms use only the
Jabr BLAS-3 kernels for their trailing updates and triangular solves, and
support generic scalar types (the Julia family accepts any scalar type, while
the Zig family accepts the built-in real/complex types and the Zig scalar
protocol; see the Zig guide).

## Entry points

The constructors are qualified as `Jabr.<name>` (not exported, so they never
clash with `LinearAlgebra`):

| Function | Result | Notes |
|---|---|---|
| `Jabr.cholesky(A; uplo=:U, check=true, threads=1, ws=nothing)` | `CholeskyFactor` | `A ≈ L*L'` (Hermitian), lower factor stored |
| `Jabr.ldlt(A; uplo=:U, pivot=true, check=true, threads=1, ws=nothing)` | `LDLTFactor` | `A[p,p] ≈ L*D*L'` (`L*D*transpose(L)` for complex symmetric); default Bunch–Kaufman 1×1/2×2 pivots |
| `Jabr.bunchkaufman(A; ...)` | `LDLTFactor` | alias for `ldlt(...; pivot=true)` |
| `Jabr.lu(A; check=true, threads=1, ws=nothing)` | `LUFactor` | partial pivoting, `A[p,:] ≈ L*U` |
| `Jabr.qr(A; full=false, pivot=false, threads=1, ws=nothing)` | `QRFactor` | `A[:,p] ≈ Q*R`; `pivot=true` uses column pivoting |
| `Jabr.lq(A; threads=1, ws=nothing)` | `LQFactor` | `A ≈ L*Q` |
| `Jabr.factorize(A; kwargs...)` | `LUFactor` | shorthand for `Jabr.lu(A; kwargs...)` |

In-place variants `Jabr.cholesky!`, `Jabr.ldlt!`, `Jabr.lu!`, `Jabr.qr!` and
`Jabr.lq!` write the compact factor back into the input matrix and return the
factorization. `uplo` selects the triangle read from a dense matrix
(`:U` default, or `:L`); wrapping `A` in `Jabr.symmetric`, `Jabr.hermitian`,
or their `LinearAlgebra` counterparts (or using a packed symmetric/Hermitian
matrix) uses the wrapper's triangle and symmetry. A plain dense matrix is read
as Hermitian. Cholesky needs a Hermitian matrix: a complex *symmetric*
wrapper throws `ArgumentError` (use `Jabr.ldlt` instead).

The `threads` keyword controls the trailing BLAS-3 updates and solves. Passing
a `Jabr.JuliaBlas3.Workspace` or `Jabr.Zig.Workspace` via `ws` reuses an
existing workspace; otherwise a cached task-local workspace is used. The
backend is chosen by the matrix family (a `Jabr.Zig` matrix uses the Zig
backend), and column- or row-major inputs are both accepted.

## Solves and reconstruction

Every factor supports `F \ B` for a vector or matrix right-hand side, and
in-place/output-first variants through `Jabr.ldiv!` and `Jabr.solve!`:

```julia
using Jabr

A = [4.0 1.0 0.0; 1.0 4.0 1.0; 0.0 1.0 4.0]
F = Jabr.cholesky(colmajor(A))
b = [1.0, 2.0, 3.0]
x = F \ b
@assert A * x ≈ b
@assert Matrix(F) ≈ A
@assert Matrix(F.L) * Matrix(F.L)' ≈ A

Y = Jabr.ldiv!(copy(b), F, b)       # output-first
Z = copy(b); Jabr.ldiv!(F, Z)       # in-place on the RHS
@assert Y ≈ x && Z ≈ x
```

`Matrix(F)` reconstructs the original matrix (unpermuting pivoted factors),
and the factor matrices are available as layout matrices. The `L`, `U`, `D`
and `Q` accessors return matrices or lazy triangular views; `Matrix(F.L)` and
friends materialize ordinary `Matrix` values.

```julia
X = [2.0 1.0 0.0; 0.0 3.0 1.0; 1.0 0.0 -4.0]

Fq = Jabr.qr(colmajor(X); pivot=true)
@assert Matrix(Fq) ≈ X
@assert Matrix(Fq.Q) * Matrix(Fq.R) ≈ X[:, Fq.p]
@assert Fq.p isa Vector{Int} && Fq.tau isa Vector{Float64}

Fl = Jabr.lq(colmajor(X))
@assert Matrix(Fl.L) * Matrix(Fl.Q) ≈ X

H = [0.0 1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 1.0]
Fd = Jabr.ldlt(colmajor(H); pivot=true)
@assert any(Fd.block2)
@assert Matrix(Fd) ≈ H
@assert Matrix(Fd.L) * Matrix(Fd.D) * Matrix(Fd.L)' ≈ H[Fd.p, Fd.p]
```

### Accessors

| Factor | Accessors |
|---|---|
| `CholeskyFactor` | `L`, `U`, `factors`, `uplo`, `info` |
| `LDLTFactor` | `L`, `D`, `p`, `block2`, `herm`, `uplo`, `info` |
| `LUFactor` | `L`, `U`, `p`, `ipiv`, `factors`, `info` |
| `QRFactor` | `Q`, `R`, `p`/`perm`, `tau`, `factors`, `full`, `pivoted`, `info` |
| `LQFactor` | `L`, `Q`, `p`/`perm`, `tau`, `qr`, `info` |

For QR, `full=false` (default) gives a thin `Q` (`m×min(m,n)`) and `R`
(`min(m,n)×n`); `full=true` gives an `m×m` `Q` and `m×n` `R`, matching the
standard thin/full conventions. For LQ, `L` is `m×m` when `m <= n` and
`m×n` otherwise, while `Q` has `min(m,n)` orthonormal rows.

Pivoted factors also expose the 1-based pivot/permutation arrays (`p`/`ipiv`)
and Bunch–Kaufman's `block2` vector marking the first row of each 2×2 block.
The triangular factor `L` is unit lower; `D` stores the 1×1/2×2 block diagonal
(including the conjugate upper entry of a Hermitian 2×2 block).

### Determinants and status

`Jabr.det(F)` and `Jabr.logabsdet(F)` are defined for every factor;
`Jabr.logdet(F)` is the real Cholesky log-determinant. Determinants include
the row/column permutation sign and the sign of each nontrivial Householder
reflection. `logabsdet`/`logdet` sum the logarithms of the pivot terms, so
they stay finite when the determinant itself over- or underflows.

With `check=true` (the default), a non-positive (or NaN) Cholesky pivot
throws `Jabr.PosDefException(info)`, and a zero LU pivot or a zero/NaN LDLT
pivot throws `Jabr.SingularException(info)`. These exception types are not
exported (they would clash with `LinearAlgebra`'s), so refer to them
qualified. With `check=false` the factorization returns
the partial factor and records the first bad 1-based pivot in `F.info`;
`Jabr.issuccess(F)` is `info == 0`.

## Solving dense matrices with `\`

The LinearAlgebra-style `\` and `Jabr.ldiv!` also work on dense Jabr layout
matrices: triangular views keep the direct TRSM path, symmetric/Hermitian
views use pivoted LDLᵀ, and other dense (and packed) matrices use LU. The result inherits
the usual family/layout rules, and mixed element types are promoted to an
ordinary `Matrix`/`Vector`. Zig factorizations and matrices take only Zig
right-hand sides of their element type (`ZigVector(b)`,
`ZigColMajorMatrix(B)`) and return Zig results; anything else throws.

```julia
A = [3.0 1.0; 1.0 2.0]
x = colmajor(A) \ [1.0, 4.0]
@assert A * x ≈ [1.0, 4.0]
```

## Algorithms and generic scalars

- **Cholesky**: recursive lower factorization; diagonal blocks of up to 32
  columns use pointer/SIMD leaf kernels, and the off-diagonal blocks are
  updated with TRSM and SYRK/HERK (run serially when the update is too small
  to repay waking worker threads). Generic scalars use the portable scalar
  paths.
- **LDLᵀ**: blocked unpivoted with TRMM/GEMM updates; pivoted Bunch–Kaufman
  uses a blocked partial-factorization panel with 1×1/2×2 pivots and a
  triangular-level-3 trailing `gemmt` update, followed by explicit dense
  `L`/`D`/`p` extraction.
- **LU**: partial pivoting with recursive right-looking panels (TRSM/GEMM
  inside the panel), row interchanges, and GEMM trailing updates.
- **QR**: blocked compact-WY Householder with GEMM trailing updates; column
  pivoting uses a blocked Businger–Golub panel (downdated norms plus a
  compact trailing GEMM update), matching the pivoted-product surface.
- **LQ**: QR of the adjoint, with `L = R'` and `Q = Q'`; the adjoint copy is
  cache-tiled and the factorization runs in place on that copy.
- **Kernels and portability**: factorization panels use architecture-specific
  SIMD widths (AVX-512 / AVX2 / NEON lane widths) for real and complex axpy,
  scale, dot-product and reflector work, including fused multi-vector pair
  updates and component-wise norm reductions, with portable scalar fallbacks;
  the large updates use the same Julia BLAS-3 kernels as the rest of the
  package.

The Julia implementations work with generic real/complex number types such as
`Float32`, `BigFloat` or a custom `Number` implementing the usual arithmetic
operations. The Zig backend uses built-in floats/complex types directly and
supports the Zig factorization scalar protocol for other scalar types.


## Sparse factorizations

`Jabr.SparseMatrixCSC` is a self-contained compressed-sparse-column matrix type
(no `SparseArrays` dependency). Sparse direct factorizations reuse the same
entry points as dense factorizations (`Jabr.cholesky`, `Jabr.ldlt`, `Jabr.lu`,
`Jabr.klu`/`:klu`, `Jabr.qr`, `Jabr.lq`) on sparse inputs and keep the same
pivot/permutation conventions and `\`, `Jabr.ldiv!`, `Jabr.solve!` solve API.

```julia
using Jabr
A = Jabr.SparseMatrixCSC([4.0 1.0 0.0; 1.0 4.0 1.0; 0.0 1.0 4.0])
F = Jabr.cholesky(A; ordering = :amd)        # or method=:simplicial/:supernodal...
x = F \ [1.0, 2.0, 3.0]
# Symbolic reuse and refactorization
an = Jabr.analyze(A; ordering = :amd)
F2 = Jabr.factorize(an, A)
R = Jabr.Refactorization(A; method = :lu)
```

Sparse Cholesky, LDLᵀ (simplicial, Bunch–Kaufman, supernodal), LU/KLU
(Gilbert–Peierls, right-looking, supernodal, multifrontal, dense), QR
(simplicial, supernodal, multifrontal, dense, rank-revealing pivoting) and LQ
(including wide matrices) are implemented purely on Jabr's Julia kernels and
dense factorization primitives — no host BLAS/LAPACK calls are made. Orderings
include `:natural`, AMD, COLAMD, nested dissection, geometric nested dissection
and explicit permutations (`perm = p`, `p[new] = old`). All scalar types
supported by the Julia kernels (`Float32`, `Float64`, complex types,
`BigFloat`, `Float16`, custom scalars) work on sparse inputs. Scratch blocks
reuse a task-local arena so repeated supernodal/multifrontal factorizations do
not pay repeated allocation costs. The `LinearAlgebra` extension forwards
`cholesky`, `ldlt`, `lu`, `qr`, `lq`, `mul!`, `rank`, `det`, `logabsdet`, and
symmetric/Hermitian wrappers to the sparse implementations.
