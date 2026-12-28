# AlJabr direct sparse factorization core (first slice: simplicial Cholesky and
# LDLᵀ). Entry points are `AlJabr.cholesky`, `AlJabr.ldlt`, `AlJabr.analyze`,
# `AlJabr.factorize` and `AlJabr.Refactorization`; `LinearAlgebra.cholesky` and
# `LinearAlgebra.ldlt` are extended for `AlJabr.SparseMatrixCSC`.

using LinearAlgebra

import LinearAlgebra:
    Symmetric,
    Hermitian,
    LowerTriangular,
    PosDefException,
    cholesky!,
    norm,
    mul!,
    ldiv!,
    rdiv!,
    UniformScaling,
    factorize,
    Diagonal,
    SingularException

include("symbolic/elimination_tree.jl")
include("symbolic/fill.jl")
include("common/types.jl")
include("common/solve.jl")
include("cholesky/simplicial.jl")
include("ldlt/simplicial.jl")
include("ordering/amd.jl")
include("ordering/amd_faithful.jl")
include("ordering.jl")
include("utils.jl")

# ---------------------------------------------------------------------------
# Input normalization
# ---------------------------------------------------------------------------

function _normalize(A::AbstractMatrix)
    size(A, 1) == size(A, 2) || throw(DimensionMismatch("matrix must be square"))
    S = A isa SparseMatrixCSC ? A : SparseMatrixCSC(A)
    if S.dense
        S = SparseMatrixCSC(Matrix(S))
    end
    return _symmetricize(S)
end

function _normalize(A::Symmetric)
    size(A, 1) == size(A, 2) || throw(DimensionMismatch("matrix must be square"))
    S = A.data isa SparseMatrixCSC ? A.data : SparseMatrixCSC(A.data)
    S.dense && (S = SparseMatrixCSC(Matrix(S)))
    return _symmetricize(A.uplo == 'L' ? S : transpose(S))
end

function _normalize(A::Hermitian)
    size(A, 1) == size(A, 2) || throw(DimensionMismatch("matrix must be square"))
    S = A.data isa SparseMatrixCSC ? A.data : SparseMatrixCSC(A.data)
    S.dense && (S = SparseMatrixCSC(Matrix(S)))
    return _symmetricize(A.uplo == 'L' ? S : adjoint(S))
end

# Cheap check that `S` already stores the complete Hermitian matrix (both
# triangles, conjugate values). Avoiding the rebuild saves an O(nnz) copy.
function _is_hermitian_full(S::SparseMatrixCSC)
    S.dense && return false
    n = S.n
    cp = S.colptr
    rv = S.rowval
    nzv = S.nzval
    lower = 0
    diag = 0
    @inbounds for j in 1:n
        for p in cp[j]:(cp[j + 1] - 1)
            i = rv[p]
            i == j && (diag += 1; continue)
            i < j && continue
            lower += 1
            lo = cp[i]
            hi = cp[i + 1] - 1
            found = 0
            while lo <= hi
                mid = (lo + hi) >>> 1
                ri = rv[mid]
                if ri == j
                    found = mid
                    break
                elseif ri < j
                    lo = mid + 1
                else
                    hi = mid - 1
                end
            end
            found == 0 && return false
            nzv[found] == conj(nzv[p]) || return false
        end
    end
    return 2 * lower + diag == length(nzv)
end

# Mirror an upper-triangle-only Hermitian matrix into the full storage.
function _symmetricize_upper(S::SparseMatrixCSC)
    n = S.n
    cp = S.colptr
    rv = S.rowval
    nzv = S.nzval
    T = eltype(S)
    down = zeros(Int, n)
    @inbounds for r in 1:n
        for p in cp[r]:(cp[r + 1] - 1)
            i = rv[p]
            i < r && (down[i] += 1)
        end
    end
    fcp = zeros(Int, n + 1)
    fcp[1] = 1
    @inbounds for c in 1:n
        upper = 0
        hasdiag = false
        for p in cp[c]:(cp[c + 1] - 1)
            i = rv[p]
            i < c && (upper += 1)
            i == c && (hasdiag = true)
        end
        fcp[c + 1] = fcp[c] + upper + (hasdiag ? 1 : 0) + down[c]
    end
    k = fcp[n + 1] - 1
    frow = Vector{Int}(undef, k)
    fval = Vector{T}(undef, k)
    fp = copy(fcp)
    @inbounds for c in 1:n
        pos = fcp[c]
        for p in cp[c]:(cp[c + 1] - 1)
            i = rv[p]
            i <= c || continue
            frow[pos] = i
            fval[pos] = nzv[p]
            pos += 1
        end
        fp[c] = pos
    end
    @inbounds for r in 1:n
        for p in cp[r]:(cp[r + 1] - 1)
            i = rv[p]
            i < r || continue
            idx = fp[i]
            frow[idx] = r
            fval[idx] = conj(nzv[p])
            fp[i] += 1
        end
    end
    return SparseMatrixCSC(n, n, fcp, frow, fval)
end

# Build a full symmetric (Hermitian for complex) matrix from the stored lower
# triangle. Direct O(nnz) CSC construction (no COO round-trip, no per-column
# sort): column c of the result is the mirrored rows (ascending), the diagonal,
# and the stored lower entries (already ascending). If the input already stores
# the full triangle, the upper entries are skipped and regenerated from the
# lower triangle; an upper-triangle-only input is also supported and mirrored.
function _symmetricize(S::SparseMatrixCSC)
    S.dense && return _symmetricize(SparseMatrixCSC(Matrix(S)))
    _is_hermitian_full(S) && return S
    n = S.n
    colptr = S.colptr
    rowval = S.rowval
    nzval = S.nzval
    T = eltype(S)

    has_lower = false
    has_upper = false
    updeg = fill!(Vector{Int}(undef, n), zero(Int))
    @inbounds for r in 1:n
        for p in colptr[r]:(colptr[r + 1] - 1)
            i = rowval[p]
            if i > r
                has_lower = true
                updeg[i] += 1
            elseif i < r
                has_upper = true
            end
        end
    end
    if !has_lower && has_upper
        return _symmetricize_upper(S)
    end

    # Column pointers: column c = updeg[c] mirrors ++ [diagonal] ++ lower entries.
    fcp = fill!(Vector{Int}(undef, n + 1), zero(Int))
    fcp[1] = 1
    @inbounds for c in 1:n
        lo = 0
        hasdiag = false
        for p in colptr[c]:(colptr[c + 1] - 1)
            i = rowval[p]
            i > c && (lo += 1)
            i == c && (hasdiag = true)
        end
        fcp[c + 1] = fcp[c] + updeg[c] + (hasdiag ? 1 : 0) + lo
    end

    k = fcp[n + 1] - 1
    frow = fill!(Vector{Int}(undef, k), zero(Int))
    fval = fill!(Vector{T}(undef, k), zero(T))

    # Fill mirrors: for each lower entry (i, r) (i > r), place the mirror (r, i)
    # into column i at row r. Iterating r ascending keeps each column sorted.
    fp = copy(fcp)
    @inbounds for r in 1:n
        for p in colptr[r]:(colptr[r + 1] - 1)
            i = rowval[p]
            i > r || continue
            idx = fp[i]
            frow[idx] = r
            fval[idx] = conj(nzval[p])
            fp[i] += 1
        end
    end

    # Fill diagonal + stored lower entries (already ascending, rows >= c).
    @inbounds for c in 1:n
        pos = fcp[c] + updeg[c]
        for p in colptr[c]:(colptr[c + 1] - 1)
            i = rowval[p]
            i < c && continue
            frow[pos] = i
            fval[pos] = nzval[p]
            pos += 1
        end
    end

    return SparseMatrixCSC(n, n, fcp, frow, fval)
end

# Return a copy of `S` with `ε` added to every diagonal entry (inserting a
# diagonal entry where one is structurally absent). Used to factor the
# regularized matrix `A + ε*I` without materializing `I`.
function _shift_diag(S::SparseMatrixCSC, ε::Real)
    ε >= 0 || throw(ArgumentError("shift must be nonnegative"))
    iszero(ε) && return S
    S.dense && return _shift_diag(SparseMatrixCSC(Matrix(S)), ε)
    n = S.n
    Tv = promote_type(eltype(S), typeof(ε))
    # Direct CSC copy that updates existing diagonal slots and inserts missing
    # ones in O(nnz + n) without a COO round-trip/sort.
    cp = S.colptr
    rv = S.rowval
    nzv = S.nzval
    outcp = Vector{Int}(undef, n + 1)
    outcp[1] = 1
    @inbounds for j in 1:n
        hasdiag = false
        for p in cp[j]:(cp[j + 1] - 1)
            rv[p] == j && (hasdiag = true; break)
        end
        outcp[j + 1] = outcp[j] + (cp[j + 1] - cp[j]) + (hasdiag ? 0 : 1)
    end
    nnzout = outcp[n + 1] - 1
    orow = Vector{Int}(undef, nnzout)
    oval = Vector{Tv}(undef, nnzout)
    @inbounds for j in 1:n
        pos = outcp[j]
        inserted = false
        for p in cp[j]:(cp[j + 1] - 1)
            r = rv[p]
            if !inserted && r > j
                orow[pos] = j
                oval[pos] = Tv(ε)
                pos += 1
                inserted = true
            end
            orow[pos] = r
            if r == j
                oval[pos] = Tv(nzv[p]) + Tv(ε)
                inserted = true
            else
                oval[pos] = Tv(nzv[p])
            end
            pos += 1
        end
        if !inserted
            orow[pos] = j
            oval[pos] = Tv(ε)
        end
    end
    return SparseMatrixCSC(n, n, outcp, orow, oval)
end

# Cheap subset check for an analysis/factorization reuse: every stored lower
# (or diagonal) entry of the new permuted matrix must be present in the
# symbolic factor pattern; otherwise extra entries would be ignored by the
# symbolic-driven numeric kernels.
function _validate_analysis_pattern(sym::SymbolicFactor, Ap::SparseMatrixCSC)
    n = sym.n
    cp = Ap.colptr
    rv = Ap.rowval
    Lp = sym.Lp
    Li = sym.Li
    @inbounds for j in 1:n
        q = Lp[j]
        qend = Lp[j + 1] - 1
        for p in cp[j]:(cp[j + 1] - 1)
            r = rv[p]
            r < j && continue
            while q <= qend && Li[q] < r
                q += 1
            end
            (q <= qend && Li[q] == r) || throw(
                ArgumentError(
                    "analysis symbolic pattern does not cover new entry ($r, $j); " *
                    "re-analyze after changing the sparsity pattern"
                ),
            )
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

struct CholeskyAnalysis
    sym::SymbolicFactor
    p::Vector{Int}
    ip::Vector{Int}
    relax::Bool
    relax_fill::Float64
    supernode_min::Int
end

perm(an::CholeskyAnalysis) = an.p
colperm(an::CholeskyAnalysis) = an.p

const _CHOLESKY_METHODS = (:auto, :simplicial)
const _LDLT_METHODS = (:auto, :simplicial)

function _validate_symmetric_ordering(ordering, perm, n::Int)
    _validate_ordering(
        ordering,
        perm,
        n,
        _SYMMETRIC_ORDERINGS,
        "unknown ordering; use :natural, :amd, :auto, or pass `perm`",
    )
    return nothing
end

"""
    cholesky(A; check = true, method = :auto, ordering = :amd, perm = nothing,
             supernode_min = 16, parallel = :auto, tol = 0.0, shift = 0.0,
             relax = false, relax_fill = 0.3) -> SimplicialFactor

Sparse Cholesky factorization of a symmetric positive-definite matrix `A`.
The factor satisfies `A[perm(F), perm(F)] ≈ L * L'`; `perm(F)` is the 1-based
permutation `p[new] = old` actually used.

Supported methods: `:simplicial` (column-by-column left-looking) and `:auto`
(selects `:simplicial` in this slice). `check = true` throws
`PosDefException` on a non-positive pivot; `check = false` completes using
`sqrt(abs(·))`. `tol > 0` drops off-diagonal entries of `L` below `tol`
(incomplete threshold Cholesky, `:simplicial` only). `shift = ε` factors
`A + εI`.

`ordering` supports `:amd` (default), `:natural`, `:auto` (alias for `:amd`),
or an explicit 1-based permutation via `perm = p` / `ordering = p` /
`ordering = :user` with `perm = p`.
"""
function cholesky(
    A::AbstractMatrix;
    check::Bool=true,
    method::Symbol=:auto,
    ordering=:amd,
    perm=nothing,
    supernode_min::Int=16,
    parallel=:auto,
    tol::Real=0.0,
    shift::Real=0.0,
    relax::Bool=false,
    relax_fill::Real=0.3,
)
    method in _CHOLESKY_METHODS || throw(
        ArgumentError(
            "unknown Cholesky method :$method (supported: :simplicial, :auto)"
        ),
    )
    tol < 0 && throw(ArgumentError("tol must be nonnegative"))
    tol > 0 && method == :auto && (method = :simplicial)
    _validate_symmetric_ordering(ordering, perm, size(A, 1))
    _resolve_parallel(parallel)
    S = _normalize(A)
    S = _shift_diag(S, shift)
    p = _resolve_perm(S, ordering, perm)
    ip = invperm(p)
    Ap = _permute_sym(S, p, ip)
    sym = symbolic(Ap; supernode_min=supernode_min, relax=relax, relax_fill=relax_fill)
    return simplicial_cholesky(Ap, sym, p, check, tol)
end

"""
    analyze(A; ordering = :amd, perm = nothing, supernode_min = 16,
            relax = false, relax_fill = 0.3) -> CholeskyAnalysis

Perform the symbolic phase (ordering, permutation, elimination tree, symbolic
factorization, supernode detection) once for reuse across numeric
factorizations with the same sparsity pattern. The resolved permutation is
stored in `an.p` and returned by `perm(an)` / `colperm(an)`.
"""
function analyze(
    A::AbstractMatrix;
    ordering=:amd,
    perm=nothing,
    supernode_min::Int=16,
    relax::Bool=false,
    relax_fill::Real=0.3,
)
    _validate_symmetric_ordering(ordering, perm, size(A, 1))
    S = _normalize(A)
    p = _resolve_perm(S, ordering, perm)
    ip = invperm(p)
    Ap = _permute_sym(S, p, ip)
    sym = symbolic(Ap; supernode_min=supernode_min, relax=relax, relax_fill=relax_fill)
    return CholeskyAnalysis(sym, p, ip, relax, Float64(relax_fill), supernode_min)
end

"""
    factorize(analysis::CholeskyAnalysis, A; check = true, method = :auto,
              parallel = :auto, tol = 0.0, shift = 0.0) -> SimplicialFactor

Numeric Cholesky factorization reusing a precomputed `CholeskyAnalysis`.
The matrix must have the same dimensions and a sparsity pattern covered by the
analyzed symbolic factor; only the values may change.
"""
function factorize(
    an::CholeskyAnalysis,
    A::AbstractMatrix;
    check::Bool=true,
    method::Symbol=:auto,
    parallel=:auto,
    tol::Real=0.0,
    shift::Real=0.0,
)
    method in _CHOLESKY_METHODS || throw(
        ArgumentError(
            "unknown Cholesky method :$method (supported: :simplicial, :auto)"
        ),
    )
    tol < 0 && throw(ArgumentError("tol must be nonnegative"))
    _resolve_parallel(parallel)
    S = _normalize(A)
    S = _shift_diag(S, shift)
    Ap = _permute_sym(S, an.p, an.ip)
    _validate_analysis_pattern(an.sym, Ap)
    return simplicial_cholesky(Ap, an.sym, an.p, check, tol)
end

"""
    ldlt(A; method = :auto, ordering = :amd, perm = nothing,
         supernode_min = 16, parallel = :auto, shift = 0.0,
         relax = false, relax_fill = 0.3) -> LdltSimplicialFactor

Sparse unpivoted LDLᵀ factorization `A ≈ L * D * L'` of a symmetric (possibly
indefinite or quasidefinite) matrix, with `L` unit lower-triangular and `D` a
diagonal 1×1 block vector. The factor satisfies
`A[perm(F), perm(F)] ≈ L * D * L'`.

Supported methods: `:simplicial` and `:auto` (selects `:simplicial` in this
slice). A zero pivot throws `SingularException`; use a pivoted LDLᵀ backend
(Bunch–Kaufman) once it is ported for general indefinite matrices.
"""
function ldlt(
    A::AbstractMatrix;
    method::Symbol=:auto,
    ordering=:amd,
    perm=nothing,
    supernode_min::Int=16,
    parallel=:auto,
    shift::Real=0.0,
    relax::Bool=false,
    relax_fill::Real=0.3,
)
    method in _LDLT_METHODS || throw(
        ArgumentError(
            "unknown LDLᵀ method :$method (supported: :simplicial, :auto)"
        ),
    )
    _validate_symmetric_ordering(ordering, perm, size(A, 1))
    _resolve_parallel(parallel)
    S = _normalize(A)
    S = _shift_diag(S, shift)
    p = _resolve_perm(S, ordering, perm)
    ip = invperm(p)
    Ap = _permute_sym(S, p, ip)
    sym = symbolic(Ap; supernode_min=supernode_min, relax=relax, relax_fill=relax_fill)
    return simplicial_ldlt(Ap, sym, p)
end

"""
    ldlt(analysis::CholeskyAnalysis, A; method = :auto, parallel = :auto,
         shift = 0.0) -> LdltSimplicialFactor

Numeric LDLᵀ factorization reusing a precomputed `CholeskyAnalysis`.
"""
function ldlt(
    an::CholeskyAnalysis,
    A::AbstractMatrix;
    method::Symbol=:auto,
    parallel=:auto,
    shift::Real=0.0,
)
    method in _LDLT_METHODS || throw(
        ArgumentError(
            "unknown LDLᵀ method :$method (supported: :simplicial, :auto)"
        ),
    )
    _resolve_parallel(parallel)
    S = _normalize(A)
    S = _shift_diag(S, shift)
    Ap = _permute_sym(S, an.p, an.ip)
    _validate_analysis_pattern(an.sym, Ap)
    return simplicial_ldlt(Ap, an.sym, an.p)
end

# ---------------------------------------------------------------------------
# Refactorization: reuse the symbolic analysis across re-factorizations
# ---------------------------------------------------------------------------

"""
    Refactorization(A; method = :cholesky, ...) -> R

Cache the symbolic analysis (ordering + symbolic factor pattern) of the sparse
matrix `A` once, so matrices sharing `A`'s sparsity pattern can be
re-factorized paying only the numeric phase:

    R = Refactorization(A; method = :cholesky) # or :ldlt
    F = R(A_new)                                # numeric factorization
    x = F \\ b                                   # solve

Keyword arguments passed on construction (`ordering`, `perm`, `supernode_min`,
`relax`, `relax_fill`, ...) are forwarded to `analyze`; keyword arguments
passed on each call (`check`, `tol`, `shift`, `parallel`, ...) are forwarded to
the numeric phase. An explicit custom permutation is validated and stored in
the analysis and reused unchanged on every refactorization.
"""
struct Refactorization{A}
    method::Symbol
    analysis::A
end

function Refactorization(A::AbstractMatrix; method::Symbol=:cholesky, kwargs...)
    if method === :cholesky || method === :direct
        return Refactorization(:cholesky, analyze(A; kwargs...))
    elseif method === :ldlt
        return Refactorization(:ldlt, analyze(A; kwargs...))
    else
        throw(
            ArgumentError(
                "Refactorization: unknown method :$method (use :cholesky or :ldlt in this slice)",
            ),
        )
    end
end

function (R::Refactorization{<:CholeskyAnalysis})(A::AbstractMatrix; kwargs...)
    return if R.method === :ldlt
        ldlt(R.analysis, A; kwargs...)
    else
        factorize(R.analysis, A; kwargs...)
    end
end

# ---------------------------------------------------------------------------
# LinearAlgebra extensions
# ---------------------------------------------------------------------------

function LinearAlgebra.cholesky(
    A::SparseMatrixCSC;
    check::Bool=true,
    method::Symbol=:auto,
    ordering=:amd,
    perm=nothing,
    supernode_min::Int=16,
    parallel=:auto,
    tol::Real=0.0,
    shift::Real=0.0,
    relax::Bool=false,
    relax_fill::Real=0.3,
)
    return cholesky(
        A;
        check=check,
        method=method,
        ordering=ordering,
        perm=perm,
        supernode_min=supernode_min,
        parallel=parallel,
        tol=tol,
        shift=shift,
        relax=relax,
        relax_fill=relax_fill,
    )
end

function LinearAlgebra.cholesky(
    A::Symmetric{<:Any,<:SparseMatrixCSC};
    check::Bool=true,
    method::Symbol=:auto,
    ordering=:amd,
    perm=nothing,
    supernode_min::Int=16,
    parallel=:auto,
    tol::Real=0.0,
    shift::Real=0.0,
    relax::Bool=false,
    relax_fill::Real=0.3,
)
    return cholesky(
        A;
        check=check,
        method=method,
        ordering=ordering,
        perm=perm,
        supernode_min=supernode_min,
        parallel=parallel,
        tol=tol,
        shift=shift,
        relax=relax,
        relax_fill=relax_fill,
    )
end

function LinearAlgebra.cholesky(
    A::Hermitian{<:Any,<:SparseMatrixCSC};
    check::Bool=true,
    method::Symbol=:auto,
    ordering=:amd,
    perm=nothing,
    supernode_min::Int=16,
    parallel=:auto,
    tol::Real=0.0,
    shift::Real=0.0,
    relax::Bool=false,
    relax_fill::Real=0.3,
)
    return cholesky(
        A;
        check=check,
        method=method,
        ordering=ordering,
        perm=perm,
        supernode_min=supernode_min,
        parallel=parallel,
        tol=tol,
        shift=shift,
        relax=relax,
        relax_fill=relax_fill,
    )
end

function LinearAlgebra.ldlt(
    A::SparseMatrixCSC;
    method::Symbol=:auto,
    ordering=:amd,
    perm=nothing,
    supernode_min::Int=16,
    parallel=:auto,
    shift::Real=0.0,
    relax::Bool=false,
    relax_fill::Real=0.3,
)
    return ldlt(
        A;
        method=method,
        ordering=ordering,
        perm=perm,
        supernode_min=supernode_min,
        parallel=parallel,
        shift=shift,
        relax=relax,
        relax_fill=relax_fill,
    )
end

function LinearAlgebra.ldlt(
    A::Symmetric{<:Any,<:SparseMatrixCSC};
    method::Symbol=:auto,
    ordering=:amd,
    perm=nothing,
    supernode_min::Int=16,
    parallel=:auto,
    shift::Real=0.0,
    relax::Bool=false,
    relax_fill::Real=0.3,
)
    return ldlt(
        A;
        method=method,
        ordering=ordering,
        perm=perm,
        supernode_min=supernode_min,
        parallel=parallel,
        shift=shift,
        relax=relax,
        relax_fill=relax_fill,
    )
end

function LinearAlgebra.ldlt(
    A::Hermitian{<:Any,<:SparseMatrixCSC};
    method::Symbol=:auto,
    ordering=:amd,
    perm=nothing,
    supernode_min::Int=16,
    parallel=:auto,
    shift::Real=0.0,
    relax::Bool=false,
    relax_fill::Real=0.3,
)
    return ldlt(
        A;
        method=method,
        ordering=ordering,
        perm=perm,
        supernode_min=supernode_min,
        parallel=parallel,
        shift=shift,
        relax=relax,
        relax_fill=relax_fill,
    )
end
