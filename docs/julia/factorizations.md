# Dense and sparse factorizations and spectral decompositions

Jabr provides dense **Cholesky**, **LDLᵀ** (unpivoted and Bunch–Kaufman),
**LU** (partial pivoting), **QR** (unpivoted blocked and column-pivoted),
**LQ**, **symmetric/Hermitian and general eigenvalue decompositions**, and
**singular value decompositions** (SVD). They return dense factor objects with
Julia `LinearAlgebra`-like accessors; the factorizations other than
eigen/SVD also provide solves. All work on both matrix families:

- `Jabr.Julia` matrices run the pure-Julia algorithms on the Julia BLAS-3
  kernels.
- `Jabr.Zig` matrices run the native Zig algorithms through the C ABI on the
  Zig BLAS-3 kernels.

Neither path calls a host BLAS or LAPACK routine. The algorithms use only the
Jabr BLAS-3 kernels for their trailing updates and triangular solves. The
factorization constructors support generic scalar types (the Julia family
accepts any scalar type, while the Zig family accepts the built-in real/complex
types and the Zig scalar protocol; see the Zig guide); the eigenvalue and SVD
entry points target bitstype floating/complex scalars (see below).

## Entry points

The constructors are qualified as `Jabr.<name>` (not exported, so they never
clash with Julia `LinearAlgebra`):

| Function | Result | Notes |
|---|---|---|
| `Jabr.cholesky(A; uplo=:U, check=true, threads=1, ws=nothing)` | `CholeskyFactor` | `A ≈ L*L'` (Hermitian), lower factor stored |
| `Jabr.ldlt(A; uplo=:U, pivot=true, check=true, threads=1, ws=nothing)` | `LDLTFactor` | `A[p,p] ≈ L*D*L'` (`L*D*transpose(L)` for complex symmetric); default Bunch–Kaufman 1×1/2×2 pivots |
| `Jabr.bunchkaufman(A; ...)` | `LDLTFactor` | alias for `ldlt(...; pivot=true)` |
| `Jabr.lu(A; check=true, threads=1, ws=nothing)` | `LUFactor` | partial pivoting, `A[p,:] ≈ L*U` |
| `Jabr.qr(A; full=false, pivot=false, threads=1, ws=nothing)` | `QRFactor` | `A[:,p] ≈ Q*R`; `pivot=true` uses column pivoting (other `pivot` values throw). `F \ B` is the least-squares solution: a pivoted factor treats pivots at most `min(m, n)·eps·\|R[1,1]\|` as zero and gives the minimum-norm solution; an exactly zero unpivoted pivot throws `SingularException` |
| `Jabr.lq(A; threads=1, ws=nothing)` | `LQFactor` | `A ≈ L*Q` |
| `Jabr.factorize(A; kwargs...)` | `LUFactor` | shorthand for `Jabr.lu(A; kwargs...)` |
| `Jabr.eigen(A; uplo=:U, hermitian=nothing, threads=1, ws=nothing)` | `EigenFactor` | `values`/`vectors`; symmetric/Hermitian inputs give real ascending eigenvalues and orthonormal vectors (`uplo` picks the triangle of a plain matrix; `Jabr.symmetric`/`hermitian` wrappers use their own triangle); general inputs give complex eigenpairs |
| `Jabr.eigvals(A; uplo=:U, hermitian=nothing, threads=1, ws=nothing)` | `Vector` | eigenvalues only (skips eigenvector accumulation) |
| `Jabr.svd(A; full=false, threads=1, ws=nothing)` | `SVDFactor` | `A ≈ U*Diagonal(S)*Vt`; thin factors by default, full orthogonal factors with `full=true` |
| `Jabr.svdvals(A; threads=1, ws=nothing)` | `Vector` | singular values only, descending |

`threads=1` above is the default thread count, `Jabr.BLAS.get_num_threads()`:
1 unless changed with `Jabr.BLAS.set_num_threads`.

In-place variants `Jabr.cholesky!`, `Jabr.ldlt!`, `Jabr.lu!`, `Jabr.qr!` and
`Jabr.lq!` write the compact factor back into the input matrix and return the
factorization. Wrapping `A` in `Jabr.symmetric`, `Jabr.hermitian`, or their
Julia `LinearAlgebra` counterparts (or using a packed symmetric/Hermitian
matrix) uses the wrapper's triangle and symmetry; a triangular view
(`Jabr.upper`/`lower`, `UpperTriangular`, ...) uses its stored triangle (read
as Hermitian; `ldlt` of a complex triangular view throws, since a triangle
does not say whether it is symmetric or Hermitian). A plain dense matrix is
never reinterpreted from one triangle: `cholesky` requires it to be Hermitian
(real symmetric) by value, and `ldlt`/`bunchkaufman` Hermitian or complex
symmetric by value (as `LinearAlgebra.bunchkaufman`), otherwise they throw an
`ArgumentError` suggesting a `hermitian`/`symmetric` wrapper (`uplo` then has
no effect, since both triangles agree). Cholesky needs a Hermitian matrix: a
complex *symmetric* wrapper throws `ArgumentError` (use `Jabr.ldlt` instead).
For `eigen`/`eigvals` a plain matrix uses the general (non-Hermitian) solver
unless `hermitian=true` is passed (then `uplo` picks the triangle read) or it
is wrapped in `symmetric`/`hermitian`. General eigenvalues come in the order
the Schur form produces them (LinearAlgebra sorts them; sort explicitly if
needed). A NaN or Inf entry makes every eigenvalue/singular value and every
vector entry NaN (LinearAlgebra throws an `ArgumentError` instead): the
iterations cannot converge on non-finite input.

The dense factorizations divide by pivots, so an integer (or `Bool`) element
type throws an `ArgumentError`: convert explicitly (`float.(A)`); rational and
other field types are factored exactly. (`A \ b` and triangular solves on
integer matrices compute in the division type, `Float64`, as in
`LinearAlgebra`.)

The `threads` keyword controls the trailing BLAS-3 updates and solves. Passing
a `Jabr.JuliaBlas3.Workspace` or `Jabr.Zig.Workspace` via `ws` reuses an
existing workspace; otherwise a cached task-local workspace is used. The
backend is chosen by the matrix family (a `Jabr.Zig` matrix uses the Zig
backend), and column- or row-major inputs are both accepted.

## Solves and reconstruction

Every solving factorization (`CholeskyFactor`, `LDLTFactor`, `LUFactor`,
`QRFactor`, `LQFactor`) supports `F \ B` for a vector or matrix right-hand
side, and in-place/output-first variants through `Jabr.ldiv!` and
`Jabr.solve!`; `Matrix(F)` reconstructs the original matrix for all factor
types including `EigenFactor` and `SVDFactor`:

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
| `EigenFactor` | `values`, `vectors`, `hermitian` (and the function `size(F)`) |
| `SVDFactor` | `U`, `S`, `Vt`, `V` (`adjoint(Vt)`), `full` |

For QR, `full=false` (default) gives a thin `Q` (`m×min(m,n)`) and `R`
(`min(m,n)×n`); `full=true` gives an `m×m` `Q` and `m×n` `R`, matching the
standard thin/full conventions. For LQ, `L` is `m×m` when `m <= n` and
`m×n` otherwise, while `Q` has `min(m,n)` orthonormal rows.

Pivoted factors also expose the 1-based pivot/permutation arrays (`p`/`ipiv`)
and Bunch–Kaufman's `block2` vector marking the first row of each 2×2 block.
The triangular factor `L` is unit lower; `D` stores the 1×1/2×2 block diagonal
(including the conjugate upper entry of a Hermitian 2×2 block).

Factors built in fresh storage (by `cholesky`, `ldlt`, `lu`, `qr`, `lq` and
the `lu!`/`qr!`/`ldlt!`/`lq!` variants), eigenvectors and singular vectors
are tight column-major matrices (`ld == rows`), so `unbox` returns them
without a copy. `cholesky!(A)` on a layout matrix copies the factor back
into `A` and returns a factor over `A`, so it keeps `A`'s layout and
leading dimension.

### Determinants and status

`Jabr.det(F)` and `Jabr.logabsdet(F)` are defined for every factor;
`Jabr.logdet(F)` is the real Cholesky log-determinant. Determinants include
the row/column permutation sign and the sign of each nontrivial Householder
reflection. `logabsdet`/`logdet` sum the logarithms of the pivot terms, so
they stay finite when the determinant itself over- or underflows.

With `check=true` (the default), a non-positive, NaN or infinite Cholesky
pivot throws `Jabr.PosDefException(info)`, and a zero LU pivot or a zero/NaN LDLT
pivot throws `Jabr.SingularException(info)`. These exception types are not
exported (they would clash with Julia `LinearAlgebra`'s), so refer to them
qualified. With `check=false` the factorization returns
the partial factor and records the first bad 1-based pivot in `F.info`;
`Jabr.issuccess(F)` is `info == 0`. Solving with such a failed factor
(`F \ b`, `Jabr.ldiv!`, `Jabr.solve!`) throws the same exception instead of
returning a meaningless solution. `det`/`logabsdet`/`logdet` of a failed
Cholesky factor throw `PosDefException`, and of a failed unpivoted LDLᵀ factor
an `ArgumentError` (their pivots are those of a partial factorization of a
possibly nonsingular matrix); a failed LU or Bunch–Kaufman factor has an
exactly zero pivot column, so its determinant is available and zero.

## Solving dense matrices with `\`

The Julia `LinearAlgebra`-style `\` and `Jabr.ldiv!` also work on dense Jabr layout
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
  triangular-level-3 trailing `gemmt` update, followed by explicit `L`/`p`
  extraction; `Float32`/`Float64`/`ComplexF32`/`ComplexF64` extract the
  1×1/2×2 `D` blocks directly (no dense n×n `D`), other scalars through a
  dense scratch `D`.
- **LU**: partial pivoting. For `Float32`/`Float64`/`ComplexF32`/
  `ComplexF64`, a fully recursive column split (TRSM/GEMM updates, threaded
  row interchanges) over the whole matrix; a wide matrix factors its leading
  square block that way and solves the remaining columns against its unit
  lower factor. Generic-scalar inputs use blocked right-looking panels with
  GEMM trailing updates.
- **QR**: blocked compact-WY Householder with GEMM trailing updates; column
  pivoting uses a blocked Businger–Golub panel (downdated norms plus a
  compact trailing GEMM update), matching the pivoted-product surface.
- **LQ**: QR of the adjoint, with `L = R'` and `Q = Q'`; the adjoint copy is
  cache-tiled and the factorization runs in place on that copy.
- **Hermitian eigen**: blocked Householder tridiagonalization with explicit
  compact low-rank panel updates and HER2K/SYR2K trailing updates, followed by
  a Cuppen divide-and-conquer real tridiagonal eigensolver (safeguarded
  Newton secular roots and compact-WY cluster deflation); eigenvalues-only
  runs propagate just the boundary rows of each recursive block. Small blocks
  use implicit shifted QR with Wilkinson shifts. Blocked compact-WY reflects
  the Householder eigenvectors back.
- **General eigen**: Householder Hessenberg reduction. Real inputs use a
  cache-tiled real Francis double-shift QR iteration to quasi-triangular Schur
  form, with 2x2 diagonal blocks converted to triangular complex Schur form;
  complex inputs use shifted Hessenberg QR with exceptional shifts. Both
  share triangular eigenvector back-substitution and compact-WY
  back-transformation of the Schur vectors.
- **SVD**: Householder bidiagonalization with a fused rank-2 trailing update
  (and complex conjugation-aware right reflectors). For `Float16`/`Float32`
  (real or complex), a well-conditioned bidiagonal factor is solved through
  the eigenvalues/eigenvectors of the tridiagonal `B'B`, computed in
  `Float64` by the divide-and-conquer solver, with `U = B V / σ` (values-only
  uses the eigenvalues directly). Forming `B'B` squares the condition number,
  so every other type, and ill-conditioned factors, use real Golub-Kahan
  implicit QR on the bidiagonal. Compact-WY accumulates the
  left/right singular-vector transforms. `full`
  selects full or thin `U`/`Vt` dimensions.
- **Kernels and portability**: factorization panels use architecture-specific
  SIMD widths (AVX-512 / AVX2 / NEON lane widths) for real and complex axpy,
  scale, dot-product and reflector work, including fused multi-vector pair
  updates and component-wise norm reductions, with portable scalar fallbacks;
  the large updates use the same Julia BLAS-3 kernels as the rest of the
  package.

The Julia factorization implementations work with generic real/complex number
types such as `Float32`, `BigFloat` or a custom `Number` implementing the
usual arithmetic operations. The eigenvalue and SVD entry points target
bitstype real/complex floating-point scalars (`Float16`/`Float32`/`Float64`
and their complex counterparts, plus bitstype custom floats); non-bitstype
scalars such as `BigFloat` raise an `ArgumentError`. The Zig backend uses
built-in floats/complex types directly and supports the Zig factorization
scalar protocol for other scalar types.

## Sparse factorizations

`Jabr.SparseMatrixCSC` is a self-contained compressed-sparse-column matrix type
(no `SparseArrays` dependency). Sparse direct factorizations reuse the same
entry points as dense factorizations (`Jabr.cholesky`, `Jabr.ldlt`, `Jabr.lu`
(KLU with `method = :klu`, or `Jabr.klu_analyze`/`Jabr.klu_factorize`), `Jabr.qr`, `Jabr.lq`) on sparse inputs and keep the same
pivot/permutation conventions and `\`, `Jabr.ldiv!`, `Jabr.solve!` solve API.

```julia
using Jabr
A = Jabr.SparseMatrixCSC([4.0 1.0 0.0; 1.0 4.0 1.0; 0.0 1.0 4.0])
F = Jabr.cholesky(A; ordering = :amd)        # default :auto; or method=:simplicial/...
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
`cholesky`, `ldlt`, `lu`, `qr`, `lq`, `mul!`, `rank`, and symmetric/Hermitian
wrappers to the sparse implementations, and `det`/`logdet`/`logabsdet` for the
square (LU, KLU, Cholesky, LDLᵀ and triangular) factors.

Every sparse factorization validates its input at factor time: an `Inf` or
`NaN` entry throws `ArgumentError("matrix contains Infs or NaNs")`, and an
integer or rational (real or complex) element type throws an `ArgumentError`
instead of failing mid-factorization; unlike `LinearAlgebra`, such a matrix is
not promoted implicitly, so convert it with `float.(A)`. A finite matrix whose
factorization still overflows (entries near `floatmax`, or an unpivoted
LDLᵀ/subnormal pivot or Bunch–Kaufman 2×2 block whose multipliers overflow)
throws an `OverflowError` rather than returning a factor that solves to
`NaN`. The Bunch–Kaufman 2×2
pivot blocks are scaled before their determinant is formed (as LAPACK's
`sytf2`), so a well-conditioned indefinite matrix with entries of any finite
magnitude factors correctly. The `shift` keyword must be finite and
nonnegative on every path, and it is converted to the matrix's element type:
a `Float32` matrix keeps a `Float32` factor.

`Jabr.issuccess(F)` (and `LinearAlgebra.issuccess`) is `true` for every
returned sparse factor except a Bunch–Kaufman LDLᵀ factor of an exactly
singular matrix (see below), for which it is `false`, as for
`LinearAlgebra.BunchKaufman`. As in `LinearAlgebra`, sparse `cholesky`, `ldlt`, `lu`,
`factorize(analysis, A)`, `ldlt(analysis, A)`, `lu_factorize`, `klu_factorize`
and the `Refactorization` plans built on them take `check = true`: a failure
throws `Jabr.PosDefException` (Cholesky) or `Jabr.SingularException` (LDLᵀ,
LU, including `method = :dense`).
With `check = false` a failure instead returns a `Jabr.FailedSparseFactor`:
`issuccess(F)` is `false`, `F.info` is the failing pivot, and every other use
(`F \ b`, `Jabr.ldiv!`, `det`, `Matrix(F)`, `F.L`, ...) throws the recorded
exception. The Bunch–Kaufman LDLᵀ backends (also the fallback of
`ldlt(A; method = :auto)`) instead factor an exactly singular matrix, so that
`Jabr.inertia(F)` and `Jabr.rank(F)` count its zero pivots; `issuccess(F)`
is `false` and `F \ b` throws `Jabr.SingularException`.

```julia
using Jabr
A = Jabr.SparseMatrixCSC([4.0 1 0; 1 -3 1; 0 1 2])
F = Jabr.cholesky(A; check = false)
@assert !Jabr.issuccess(F) && F.info == 2
```

`Jabr.factorize` of a triangular (or diagonal) sparse matrix returns a
`Jabr.SparseTriangular`; `det`/`logabsdet` are the product of its diagonal
(a missing diagonal entry is a zero), and `F' \ b` and `transpose(F) \ b`
solve with the stored triangle. A singular one is returned as is; solving
with it throws `Jabr.SingularException` before an in-place right-hand side is
modified. A dense-backed sparse matrix (such as `F.L` of
a `method = :dense` Cholesky) works in the triangular solves and orderings
like a sparse one.

`Jabr.amd(A)` orders the symmetric structure `A + Aᵀ` (as SuiteSparse's
`amd_order`), so a matrix storing one triangle, or an unsymmetric pattern, is
ordered as the symmetric graph it represents. The default `ordering = :auto`
of `cholesky`/`ldlt`/`analyze` is a heuristic: the natural order for a banded
pattern, geometric nested dissection on a detected 2-D scalar grid (cheaper,
with a better assembly tree, although its fill can exceed AMD's) and on a
vector-valued grid when that has lower fill, the KKT pairing for `ldlt`, and
AMD otherwise. An explicit `ordering = :amd` always uses AMD (with
`method = :blocked`, AMD of the node graph).

A `Refactorization` plan throws `ArgumentError` when a new matrix does not have
the analyzed sparsity pattern: `:lu`, `:klu` and `:qr` plans require the
identical stored pattern (or a dense operand of the same size for a dense
analyzed matrix), and `:cholesky`/`:ldlt` plans a pattern covered by the
analyzed symbolic factor.

The triplet constructor `Jabr.SparseMatrixCSC(I, J, V, m, n)` sums duplicate
entries. The raw CSC constructor `Jabr.SparseMatrixCSC(m, n, colptr, rowval,
nzval)` is zero-copy: it validates the arrays and stores them as-is (the
matrix aliases the caller's `colptr`/`rowval`/`nzval`; nothing is converted,
sorted or summed). Non-canonical input — unsorted or duplicate row indices
within a column, or out-of-range indices — throws an `ArgumentError`.
`Jabr.canonicalize(m, n, colptr, rowval, nzval)` is the explicit repair: it
sorts the rows of each column and sums duplicates (like SciPy's
`sum_duplicates`) into new arrays, leaving the inputs untouched; it accepts
any integer index vectors, and summed entries that cancel to zero stay stored.
The raw constructor wraps only `Int` sizes and `Vector{Int}`/`Vector{Int}`/
`Vector{T}` arrays; other argument types (such as `Int32` indices) throw an
`ArgumentError` rather than being converted.

With `SparseArrays` loaded, `Jabr.SparseMatrixCSC(S)` converts a
`SparseArrays.SparseMatrixCSC` (any index type) in `O(nnz)`, copying and, like
the dense-matrix constructor, dropping stored zeros. Jabr's factorizations
(`Jabr.cholesky`, `ldlt`, `bunchkaufman`, `lu`, `qr`, `lq`, `factorize`) throw
an `ArgumentError` on a SparseArrays matrix instead of silently running the
dense factorization: convert it first, or pass `Matrix(S)` for the dense one.
The same holds for a `Jabr.symmetric`/`Jabr.hermitian` view of a SparseArrays
matrix.

With `LinearAlgebra` loaded, `A + λ*I`, `λ*I + A`, `A - λ*I` and `λ*I - A`
on a `Jabr.SparseMatrixCSC` return a `Jabr.SparseMatrixCSC` (a shifted matrix
keeps the sparse factorizations), adding `λ` to the `min(m, n)` diagonal
entries.

`Matrix(F)` reconstructs the factored matrix `A` for every sparse factor (as
for the dense factors), undoing the permutations and scalings; the factors
themselves are properties. Factor properties follow the standard library: QR
has `F.Q`, `F.R`, `F.p` = `F.pcol` (column permutation, also `F.q`) and
`F.prow`, with `F.Q * [F.R; 0] ≈ A[F.prow, F.pcol]` (`F.Q * F.R` itself for a
square matrix or `full = true`). `F.Q` (and `F.Q'`) multiply vectors and
matrices with `m` rows from the left (`B * F.Q` needs `m` columns; a vector is
an `m×1` matrix, so use `transpose(v) * F.Q`); other sizes throw a
`DimensionMismatch`. The allocating products return the promoted element type
(a complex `Q` times a real vector is complex), while `lmul!`/`rmul!` keep
`B`'s type. LQ has `F.L`, `F.Q` (the `n×n` operator whose
first `m` rows are the orthonormal factor) and `F.p`; sparse LU has `F.L`,
`F.U`, `F.p` (rows), `F.q` (columns) and `F.Rs` (row scaling, as `UmfpackLU`)
with `(F.Rs .* A .* F.C')[F.p, F.q] ≈ F.L * F.U` (a KLU factor stores
per-block LU factors instead of global `F.L`/`F.U`); every sparse Cholesky
factor has `F.L`, `F.U` and `F.p` with `A[F.p, F.p] ≈ F.L * F.U`; every sparse
LDLᵀ factor has the unit-lower `F.L`, the diagonal (Bunch–Kaufman:
block-diagonal) `F.D` as a `Jabr.SparseMatrixCSC`, and `F.p`, with
`A[F.p, F.p] ≈ F.L * F.D * F.L'`. The properties of the supernodal factors are
assembled on access. `Jabr.q(F)` is the column permutation for every factor.

Sparse `logdet(F)` is `log(det(F))` as in `LinearAlgebra`: a negative real
determinant throws `DomainError` (use `logabsdet`), and complex factors return
a complex logarithm. Rank-revealing QR (`qr(A; pivot = :rank_revealing)`)
defaults to the `LinearAlgebra.rank`-style tolerance
`rtol = min(m, n)·eps(real(T))` relative to `|R[1,1]|`; pass `rtol = 0` for
exact detection. Any deficient pivot makes `F \ b` the minimum-norm
least-squares solution.

The `parallel` keyword accepts `:auto`, `:none`/`false` and `true`. An explicit
`parallel = true` on an explicitly requested path without a threaded
implementation (for example KLU, `:gilbert_peierls`/`:right_looking` LU,
simplicial/`:blocked`/`:dense` Cholesky, the simplicial Bunch–Kaufman LDLᵀ
methods, simplicial/dense/rank-revealing QR, single right-hand-side solves,
matrix-vector products and orderings) throws an `ArgumentError` instead of
silently running serially. `method = :auto` never throws: the selector may
still pick a serial backend. Multi-column solves (`F \ B`, `Jabr.ldiv!(F, B)`)
of the square factors and of tall QR thread over the columns; LQ and wide-QR
solves are serial.

As for the dense factors, `Jabr.ldiv!(F, B)` (and `LinearAlgebra.ldiv!`)
overwrites `B` with the solution for every sparse factor: a tall QR's
least-squares solution fills the leading rows of `B`, and a wide system (LQ,
wide QR), whose minimum-norm solution is longer than `B`, throws a
`DimensionMismatch` (use `F \ B` or `Jabr.solve!(X, F, B)`).

Adjoint and transpose solves work as in `LinearAlgebra`: `F' \ b` solves
`Aᴴ x = b` and `transpose(F) \ b` solves `Aᵀ x = b` (also through
`Jabr.ldiv!`/`LinearAlgebra.ldiv!` and `Jabr.solve!(x, F', b)`). For sparse LU (every method, including
KLU) they reuse the stored factors, permutations and scalings. A sparse
Cholesky or LDLᵀ factor is of a Hermitian matrix, so `F'` is `F`, as is
`transpose(F)` for a real factor; a complex factor's transpose solves
`x = conj(F \ conj(b))`. For LQ, `F' \ b` and `transpose(F) \ b` are the
least-squares solves with `Aᴴ` and `Aᵀ` (also through `Jabr.solve!(x, F', b)`
with an `m`-row `x`); the sparse QR factors have no adjoint solve.
`Jabr.det`/`logabsdet`/`logdet` of `F'` and `transpose(F)` are those of `F`
(conjugated for `F'`). Transposing or adjointing twice gives `F` back:
`transpose(transpose(F))`, `(F')'` and, for a real factor, `transpose(F')` and
`transpose(F)'`. For a complex factor, `transpose(F')` would be the conjugated
factor `conj(F)`, which is not supported, so it throws an `ArgumentError`.

`Jabr.factorize(A)` on a sparse matrix selects a
triangular solve, Bunch–Kaufman `ldlt` (Hermitian), `lu` (square) or `qr`
(rectangular) and forwards keyword arguments to the selected factorization;
a `Jabr.symmetric`/`Jabr.hermitian` view of a sparse matrix selects the same
way on the matrix it represents.
With `parallel = true` and no explicit `method` it selects the threaded
pivoted `:bunch_kaufman_supernodal` LDLᵀ instead; the LU uses the `:auto`
method either way.

Every sparse factorization (`cholesky`, `ldlt`, `lu`/`lu_factorize`, `qr`,
`lq`, and `factorize(analysis, A)`) defaults to `method = :auto`, a
benchmark-informed selection. For `lu` it picks `:gilbert_peierls` for small
or low-fill matrices (and whenever a diagonal entry is zero or missing), the
frontal `:multifrontal`/`:supernodal` backends for matrices dense enough for
BLAS-3, and `:dense` for a dense-backed operand; a real symmetric matrix with
a positive diagonal is first tried with a Cholesky split into `L·U` (then
`F.p == F.q`). Pass `method = :gilbert_peierls` for plain left-looking partial
pivoting.

A plain matrix given to `cholesky`/`ldlt` (and `factorize(analysis, A)`,
`ldlt(analysis, A)`) must be Hermitian (real symmetric) by value, as in
`LinearAlgebra`: an unsymmetric matrix, or one storing only one triangle (such
as `[2 1; 0 2]`), throws an `ArgumentError` instead of being read from one
triangle, and so does a complex matrix with a non-real diagonal entry. The
check is O(nnz). To factor from one triangle, wrap the matrix with
`Jabr.hermitian(A, uplo)`/`Jabr.symmetric(A, uplo)`; the view uses only that
triangle. Complex symmetric (non-Hermitian) views are rejected with an
`ArgumentError`.

`ldlt(A; method = :auto)` first runs an unpivoted backend and replays the
factorization with the pivoted `:bunch_kaufman_supernodal` backend when a
pivot is zero, when the pivots are non-finite, or when the matrix is indefinite
and either a pivot is tiny (`|d| ≤ √eps·max|A|`) or the element growth
`max_k |d_k|·max_i |L_ik|²` exceeds `1000·max|A|` (the backward error of the
unpivoted factor grows with it). Definite matrices skip these scans. The
pivoted backend uses a relaxed threshold (0.01, as in MA57) to limit delayed
pivots, so on hard indefinite matrices its backward error can still be 10–100×
that of LAPACK's dense Bunch–Kaufman; `method = :bunch_kaufman` (simplicial)
is the most accurate sparse choice.
