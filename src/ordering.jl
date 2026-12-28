# Ordering resolution. AMD is implemented natively in `src/ordering/`.
#
# ## Custom-ordering convention
#
# Every symmetric factorization accepts an explicit user ordering through either
# `perm = p` or `ordering = p` (where `p::AbstractVector{<:Integer}` is an alias
# for `perm`), or through `ordering = :user` / `:custom` / `:perm` together with
# `perm = p`. `p` is a **1-based Julia permutation of length n** following
# `p[new] = old`: row/column `p[new]` of the original matrix becomes index `new`
# in the permuted matrix, i.e. `A[p, p]`. `invperm(p)` is the inverse.
#
# An explicit `perm` always takes precedence over an automatic ordering symbol.
# Invalid permutations throw `ArgumentError` before any factorization starts.
# `ordering = :user` / `:custom` / `:perm` without `perm` is also an error.

const _CUSTOM_ORDERING_KINDS = (:user, :custom, :perm)

"""
    _validate_perm(p, n, what = "perm") -> Vector{Int} or nothing

Validate an explicit 1-based Julia permutation `p[new] = old` of length `n`
and return a fresh `Vector{Int}` (or `nothing` when `p === nothing`). Throws
`ArgumentError` for wrong length, non-integer entries, out-of-range indices,
or duplicate/missing indices.
"""
function _validate_perm(p, n::Int, what::AbstractString="perm")
    p === nothing && return nothing
    p isa AbstractVector ||
        throw(ArgumentError("$what must be an integer vector; got $(typeof(p))"))
    eltype(p) <: Integer ||
        throw(ArgumentError("$what must contain integers; got element type $(eltype(p))"))
    length(p) == n ||
        throw(ArgumentError("$what must be a permutation of 1:$n; got length $(length(p))"))
    q = Vector{Int}(undef, n)
    seen = falses(n)
    @inbounds for k in 1:n
        v = p[k]
        (1 <= v <= n) || throw(
            ArgumentError(
                "$what must be a permutation of 1:$n (1-based p[new] = old); entry $k is $v"
            ),
        )
        iv = Int(v)
        seen[iv] &&
            throw(ArgumentError("$what must be a permutation of 1:$n; duplicate value $iv"))
        seen[iv] = true
        q[k] = iv
    end
    return q
end

"""
    _normalize_order(ordering, perm, n) -> (symbol::Symbol, perm::Union{Vector{Int},Nothing})

Normalize the `ordering`/`perm` keyword pair shared by all factorizations:
- `ordering` may be a `Symbol` or an integer permutation vector (alias for
  `perm`); an explicit permutation validates and overrides any ordering symbol.
- `perm` may be `nothing` or an integer vector (1-based `p[new] = old`).
- `ordering = :user` / `:custom` / `:perm` requires `perm !== nothing`.
- Supplying both an `ordering` vector and a different `perm` is an error.
"""
function _normalize_order(ordering, perm, n::Int)
    if ordering isa AbstractVector
        p = _validate_perm(ordering, n, "ordering")
        if perm !== nothing
            pp = _validate_perm(perm, n, "perm")
            p == pp || throw(
                ArgumentError(
                    "pass a custom permutation either as `ordering = p` or `perm = p`, not two different permutations"
                ),
            )
        end
        return (:user, p)
    elseif ordering isa Symbol
        if perm !== nothing
            return (ordering, _validate_perm(perm, n, "perm"))
        elseif ordering in _CUSTOM_ORDERING_KINDS
            throw(
                ArgumentError(
                    "ordering = :$ordering requires an explicit permutation; pass `perm = p` (length $n, 1-based p[new] = old) or `ordering = p`"
                ),
            )
        end
        return (ordering, nothing)
    end
    throw(
        ArgumentError(
            "ordering must be a Symbol or an integer permutation vector; got $(typeof(ordering))"
        ),
    )
end

_has_explicit_perm(ordering, perm) = perm !== nothing || ordering isa AbstractVector

const _SYMMETRIC_ORDERINGS = (:natural, :amd, :auto)

function _resolve_perm(S::SparseMatrixCSC, ordering, perm)
    n = size(S, 1)
    ord, p = _normalize_order(ordering, perm, n)
    p !== nothing && return p
    if ord === :natural
        return collect(1:n)
    elseif ord === :amd || ord === :auto
        return _sym_amd_or_natural(S)
    else
        throw(
            ArgumentError(
                "unknown ordering :$ord; use :natural, :amd, :auto, or pass `perm`"
            ),
        )
    end
end

# Entry-point validation for the `ordering`/`perm` keyword pair, without
# computing the permutation. Mirrors `_resolve_perm`'s precedence: an explicit
# `perm` (or ordering vector) overrides `ordering`; `allowed` is the entry
# point's ordering whitelist.
function _validate_ordering(ordering, perm, n::Int, allowed, msg::AbstractString)
    ord, p = _normalize_order(ordering, perm, n)
    if p === nothing && !(ord in allowed)
        throw(ArgumentError(msg))
    end
    return nothing
end

# Fill-reducing ordering for the symmetric factorizations (Cholesky/LDLᵀ): AMD
# on the symmetric pattern, skipped when the natural order is already good
# (banded / well-ordered). The "good" test is the cheap O(nnz) envelope
# (skyline) of the natural order — the total distance of each row's leftmost
# nonzero — which is ≈ nnz for banded matrices (fill ≈ nnz) but O(n^{1.5}) for
# grids, so a full symbolic fill estimate is avoided.
function _sym_amd_or_natural(S::SparseMatrixCSC)
    n = S.n
    n == 0 && return Int[]
    _is_banded(S) && return collect(1:n)
    return amd(S)
end

# Banded/well-ordered detection: the natural order's envelope (skyline) is small
# relative to the nonzeros — the fill is ≈ nnz, so AMD has nothing to gain.
# Cheap O(nnz).
function _is_banded(S::SparseMatrixCSC)
    return _natural_envelope(S) <= 2 * nnz(S) + S.n
end

# Σᵢ (i − leftmost_nonzero_column(i) + 1) over the rows of `S` — the envelope
# (skyline) size of the natural order, an O(nnz) proxy for its fill.
function _natural_envelope(S::SparseMatrixCSC)
    n = S.n
    leftmost = fill(n + 1, n)
    @inbounds for j in 1:n
        for p in S.colptr[j]:(S.colptr[j + 1] - 1)
            i = S.rowval[p]
            j < leftmost[i] && (leftmost[i] = j)
        end
    end
    env = 0
    @inbounds for i in 1:n
        leftmost[i] <= n && (env += i - leftmost[i] + 1)
    end
    return env
end
