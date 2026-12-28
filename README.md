# AlJabr

**AlJabr is the clean staged release of dense and sparse matrix factorizations
and direct solvers.** The source material is the private Oasis repository; this
repository is being populated one reviewable, tested slice at a time instead of
importing the full monolith at once.

Scope of the eventual package:

- dense and sparse matrix factorizations (Cholesky/LDLᵀ, LU/KLU, QR/LQ,
  SVD/eigen, and related direct decompositions),
- direct solvers, triangular solves, refactorization/plans, orderings and
  symbolic analysis,
- dense/sparse kernels and direct-solver backends.

## Status of this first slice

This initial PR establishes the package and ports the **core sparse direct
solver foundation** from Oasis `main` (`2228835`):

- `AlJabr.SparseMatrixCSC`: self-contained 1-based CSC matrix type with
  conversions, indexing, transpose/adjoint, triangles, SpMV, norms and basic
  arithmetic (`src/sparse.jl`).
- Elimination tree, postordering, symbolic factorization with supernode
  detection, and exact fill counts (`src/symbolic/`).
- Approximate minimum degree ordering (`src/ordering/`): faithful, classic and
  hybrid AMD variants, dense-row handling, and the shared custom-permutation
  convention (`p[new] = old`, explicit `perm` always overrides automatic
  orderings).
- **Simplicial Cholesky** (`method = :simplicial` / `:auto`): type-generic,
  supports `check`, incomplete threshold `tol`, diagonal `shift`, multiple RHS,
  and exact/scalar types such as `Float32`, `Float64`, `ComplexF64`, `BigFloat`
  and `Rational` (for LDLᵀ).
- **Simplicial unpivoted LDLᵀ**: `A[p, p] ≈ L D L'` for symmetric/quasidefinite
  matrices with nonzero pivots, with the same ordering/permutation support.
- Symbolic reuse through `analyze` + `factorize` / `ldlt(analysis, A)` and the
  `Refactorization` wrapper.
- Optional `SparseArrays` extension: O(nnz) conversion and zero-copy wrapping of
  canonical `SparseArrays.SparseMatrixCSC` inputs (`ext/AlJabrSparseArraysExt.jl`).
- Factor inspection: `perm`, `colperm`, `Matrix`, `size`, `eltype`,
  `factor_nnz`, `rank`, `condition`, `det`, `logdet`, `logabsdet`.

The slice is Julia-only and intentionally small. It contains no Zig/C ABI, no
preferences/autotuner, no supernodal/multifrontal backends, no dense BLAS-3
engine, no LU/KLU, no QR/LQ, no pivoted Bunch–Kaufman LDLᵀ, no AD or ecosystem
extensions, and no docs site. Those remain in Oasis and will be ported in
follow-up PRs once each is cleaned and tested.

## Quick start

```julia
using AlJabr, LinearAlgebra, SparseArrays

A = AlJabr.SparseMatrixCSC(sparse(A_dense))   # or AlJabr.SparseMatrixCSC(A_dense)

F = AlJabr.cholesky(A; method = :simplicial, ordering = :amd)
x = F \ b
ldiv!(F, copy(b))

L = AlJabr.ldlt(A)                             # symmetric/unpivoted LDLᵀ
x2 = L \ b

an = AlJabr.analyze(A; ordering = :amd)        # reuse across same pattern
F2 = AlJabr.factorize(an, A_new)
L2 = AlJabr.ldlt(an, A_new)
R = AlJabr.Refactorization(A; method = :cholesky)
F3 = R(A_new)

p = randperm(size(A, 1))                       # explicit 1-based p[new] = old
Fp = AlJabr.cholesky(A; perm = p)
@assert AlJabr.perm(Fp) == p
```

`LinearAlgebra.cholesky` and `LinearAlgebra.ldlt` are extended for
`AlJabr.SparseMatrixCSC` (and its `Symmetric`/`Hermitian` wrappers).

## API conventions

- **Permutations are 1-based Julia permutations** `p[new] = old`. Explicit
  `perm` (or `ordering = p`, or `ordering = :user/:custom/:perm` with `perm`)
  always overrides automatic ordering symbols and is validated (`ArgumentError`
  for wrong length, duplicates, out-of-range or non-integer entries). The same
  convention is used by `analyze`, `factorize`, `ldlt(analysis, A)` and
  `Refactorization`.
- **No silent scalar conversion.** The factorization arithmetic is generic;
  element types are preserved (`Float32`, `Float64`, `ComplexF64`, `BigFloat`,
  `Rational{BigInt}`, etc.).
- **Ordering symbols in this slice:** `:amd` (default; falls back to natural
  order for banded/well-ordered patterns), `:natural`, `:auto`. Nested
  dissection, geometric ordering and KKT pairing are not ported yet and are
  rejected with `ArgumentError` unless an explicit permutation is supplied.
- **Sparse-first:** dense `AbstractMatrix` inputs are accepted and converted to
  the sparse path; there is no dense BLAS/LAPACK fast path in this slice.
- **LDLᵀ is unpivoted** (`:simplicial` only): a zero pivot throws
  `SingularException`. General indefinite systems that need 1×1/2×2 pivoting
  will be supported when the Bunch–Kaufman backend is ported.

## Testing

```julia
using Pkg
Pkg.test()
```

The test suite covers the CSC type, symbolic analysis, AMD and custom
permutations, Cholesky/LDLᵀ correctness and edge cases (positive-definiteness,
shift, incomplete Cholesky, zero pivots, 0×0/diagonal matrices, mixed eltypes),
analysis/reuse/`Refactorization`, SparseArrays interop, and linear-algebra
extensions.

## License

Proprietary — see [`LICENSE`](LICENSE). Copyright © 2026 Mohamed Tarek. All
rights reserved.
