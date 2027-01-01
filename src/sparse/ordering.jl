# Ordering resolution. AMD, COLAMD, and nested dissection are implemented
# natively in src/ordering/ (no external ordering package is required).
#
# ## Custom-ordering convention
#
# Every factorization accepts an explicit user ordering through either
# `perm = p` or `ordering = p` (where `p::AbstractVector{<:Integer}` is an
# alias for `perm`), or through `ordering = :user` / `:custom` / `:perm`
# together with `perm = p`.  `p` is a **1-based Julia permutation of length n**
# following `p[new] = old`: row/column `p[new]` of the original matrix becomes
# index `new` in the permuted matrix, i.e. `A[p, p]` (symmetric factorizations)
# or `A[:, p]` (LU/QR/LQ/KLU column ordering).  `invperm(p)` is the inverse.
#
# An explicit `perm` always takes precedence over an automatic ordering symbol
# (`:amd`, `:colamd`, `:nd`, `:geo`, `:auto`, ...): the backend heuristics must
# never replace or silently ignore it.  Invalid permutations (wrong length,
# out-of-range entries, duplicates, non-integers) throw `ArgumentError` before
# any backend is launched.  `ordering = :user` / `:custom` / `:perm` without
# `perm` is also an `ArgumentError`.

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
                "$what must be a permutation of 1:$n (1-based p[new] = old); entry $k is $v",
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
                    "pass a custom permutation either as `ordering = p` or `perm = p`, not two different permutations",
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
                    "ordering = :$ordering requires an explicit permutation; pass `perm = p` (length $n, 1-based p[new] = old) or `ordering = p`",
                ),
            )
        end
        return (ordering, nothing)
    end
    return throw(
        ArgumentError(
            "ordering must be a Symbol or an integer permutation vector; got $(typeof(ordering))",
        ),
    )
end

_has_explicit_perm(ordering, perm) = perm !== nothing || ordering isa AbstractVector

function _normalized_perm_vec(ordering, perm, n::Int)
    _, p = _normalize_order(ordering, perm, n)
    return (p === nothing ? collect(1:n) : p)::Vector{Int}
end

function _resolve_perm(
    S::SparseMatrixCSC, ordering, perm; grid=nothing, grid_checked::Bool=false
)
    n = size(S, 1)
    ord, p = _normalize_order(ordering, perm, n)
    p !== nothing && return p
    if ord == :natural
        return collect(1:n)
    elseif ord == :amd ||
        ord == :auto ||
        ord == :nd ||
        ord == :nested_dissection ||
        ord == :geo ||
        ord == :geometric_nested_dissection
        tag = (:resolve_perm, ord)
        hit = _cache_get(_ORDER_CACHE, S, tag)
        hit !== nothing && return copy(hit::Vector{Int})
        val = _resolve_perm_uncached(S, ord, grid, grid_checked)
        _cache_put!(_ORDER_CACHE, S, tag, val)
        return val
    else
        throw(
            ArgumentError(
                "unknown ordering :$ord; use :natural, :amd, :nd, :geo, or pass `perm`"
            ),
        )
    end
end

function _resolve_perm_uncached(S::SparseMatrixCSC, ord::Symbol, grid, grid_checked::Bool)
    if ord == :auto
        return _sym_amd_or_natural(S, grid, grid_checked)
    elseif ord == :amd
        # An explicit `:amd` is AMD: the banded/grid shortcuts are `:auto`'s.
        return amd(S)
    elseif ord == :nd || ord == :nested_dissection
        return nested_dissection(S)
    elseif ord == :geo || ord == :geometric_nested_dissection
        return geometric_nested_dissection(S)
    end
    return throw(
        ArgumentError(
            "unknown ordering :$ord; use :natural, :amd, :nd, :geo, or pass `perm`"
        ),
    )
end

# Entry-point validation for the `ordering`/`perm` keyword pair, without
# computing the permutation. Entry points whose fast paths return before
# `_resolve_perm` (the dense/blocked Cholesky and dense QR paths) call this
# first, so an invalid keyword always throws regardless of the backend taken.
# Mirrors `_resolve_perm`'s precedence: an explicit `perm` (or ordering vector)
# overrides `ordering`; `allowed` is the entry point's ordering whitelist.
function _validate_ordering(ordering, perm, n::Int, allowed, msg::AbstractString)
    ord, p = _normalize_order(ordering, perm, n)
    if p === nothing && !(ord in allowed)
        throw(ArgumentError(msg))
    end
    return nothing
end

# The `ordering = :auto` fill-reducing ordering for the symmetric
# factorizations (Cholesky/LDLᵀ; an explicit `:amd` is plain `amd`): AMD
# on the symmetric pattern, skipped when the natural order is already good
# (banded / well-ordered). The "good" test is the cheap O(nnz) *envelope*
# (skyline) of the natural order — the total distance of each row's leftmost
# nonzero — which is ≈ nnz for banded matrices (fill ≈ nnz) but O(n^{1.5}) for
# grids, so a full symbolic fill estimate is avoided (cf. the LU path's `_lu_order`,
# which does pay the symbolic estimate).
#
# For a structurally detected regular grid (see `_detect_grid`) geometric
# nested dissection is a candidate: it is essentially free and optimal on
# tensor-product meshes, but can trail AMD on thin/low-dimensional grids (e.g.
# a 3D Laplacian). It is chosen only when its exact symbolic fill is at most
# `_GEO_FILL_MARGIN` (98 %) of the AMD fill, so a near-tie or a grid where it
# loses keeps AMD; non-grid patterns are untouched.
const _GEO_FILL_MARGIN_PCT = 98

# Paired ordering for balanced KKT / saddle-point patterns with a structurally
# zero constraint diagonal: when the constraint rows have no constraint-
# constraint entries and can be matched one-to-one with the nonzero-diagonal
# ("variable") rows, condense each matched (variable, constraint) pair into a
# single graph vertex, order the condensed graph with AMD, and expand each pair
# back with the variable first. Putting each constraint next to a variable
# neighbour keeps the zero diagonal adjacent to a fill-producing pivot, which
# avoids delayed pivots / fill growth in the pivoted LDLᵀ backend. Returns
# `nothing` for any pattern that does not satisfy the balanced-pair structure
# (the normal AMD path is then used unchanged).
function _kkt_paired_perm(S::SparseMatrixCSC)
    tag = (:kkt_paired, :kkt)
    hit = _cache_get(_ORDER_CACHE, S, tag)
    hit !== nothing && return copy(hit::Vector{Int})
    val = _kkt_paired_perm_uncached(S)
    if val !== nothing
        _cache_put!(_ORDER_CACHE, S, tag, val)
        return copy(val)
    end
    return nothing
end

function _kkt_paired_perm_uncached(S::SparseMatrixCSC)
    n = S.n
    (n >= 2 && iseven(n)) || return nothing
    cp = S.colptr
    rv = S.rowval
    nzv = S.nzval
    iscons = falses(n)
    ncons = 0
    @inbounds for j in 1:n
        diagzero = true
        for p in cp[j]:(cp[j + 1] - 1)
            i = rv[p]
            if i == j
                diagzero = iszero(nzv[p])
                break
            elseif i > j
                break
            end
        end
        if diagzero
            iscons[j] = true
            ncons += 1
        end
    end
    ncons == (n >>> 1) || return nothing
    nv = n - ncons
    nv == ncons || return nothing

    vars = Vector{Int}(undef, nv)
    gid = zeros(Int, n)
    k = 0
    @inbounds for v in 1:n
        if !iscons[v]
            k += 1
            vars[k] = v
            gid[v] = k
        end
    end
    pairc = zeros(Int, nv)
    used = falses(nv)
    @inbounds for c in 1:n
        iscons[c] || continue
        chosen = 0
        for p in cp[c]:(cp[c + 1] - 1)
            i = rv[p]
            i == c && continue
            iscons[i] && return nothing
            g = gid[i]
            if chosen == 0 && !used[g]
                chosen = g
            end
        end
        chosen == 0 && return nothing
        used[chosen] = true
        pairc[chosen] = c
        gid[c] = chosen
    end
    @inbounds for g in 1:nv
        pairc[g] != 0 || return nothing
    end

    degcol = zeros(Int, nv)
    @inbounds for j in 1:n
        gj = gid[j]
        for p in cp[j]:(cp[j + 1] - 1)
            i = rv[p]
            i < j || continue
            gi = gid[i]
            gi == gj && continue
            degcol[gj] += 1
            degcol[gi] += 1
        end
    end
    gptr = Vector{Int}(undef, nv + 1)
    gptr[1] = 1
    @inbounds for g in 1:nv
        gptr[g + 1] = gptr[g] + degcol[g]
    end
    nnzg = gptr[nv + 1] - 1
    grow = Vector{Int}(undef, nnzg)
    fillp = copy(gptr)
    @inbounds for j in 1:n
        gj = gid[j]
        for p in cp[j]:(cp[j + 1] - 1)
            i = rv[p]
            i < j || continue
            gi = gid[i]
            gi == gj && continue
            grow[fillp[gj]] = gi
            fillp[gj] += 1
            grow[fillp[gi]] = gj
            fillp[gi] += 1
        end
    end
    # Parallel original edges may map to the same group pair: deduplicate.
    G = _csc_pattern_dedup(nv, nv, gptr, grow)
    pg = amd(G)
    perm = Vector{Int}(undef, n)
    pos = 0
    @inbounds for g in pg
        pos += 1
        perm[pos] = vars[g]
        pos += 1
        perm[pos] = pairc[g]
    end
    return perm
end

function _ldlt_perm(S::SparseMatrixCSC, ordering, perm)
    if perm === nothing && ordering === :auto && _has_zero_or_missing_diag(S)
        q = _kkt_paired_perm(S)
        q === nothing || return q
    end
    return _resolve_perm(S, ordering, perm)
end

function _sym_amd_or_natural(S::SparseMatrixCSC, grid=nothing, grid_checked::Bool=false)
    n = S.n
    n == 0 && return Int[]
    if _is_banded(S)
        return collect(1:n)
    end
    g = grid_checked ? grid : _detect_grid(S)
    if g !== nothing
        # 2-D scalar-node grids: geometric ND is O(n) to compute (versus AMD's
        # O(nnz) ordering cost) and gives a better frontal assembly tree; it
        # consistently wins end-to-end even with modestly higher symbolic fill.
        if g.dof == 1 && g.nz == 1
            return geometric_nested_dissection(g)
        end
        # Vector-valued grids (dof > 1, e.g. elasticity) compare both orderings
        # by exact fill and keep geometric ND only when it is clearly better.
        # 3-D scalar grids keep AMD, whose lower fill outweighs its ordering
        # cost once the grid is large.
        if g.dof > 1
            pgeo = geometric_nested_dissection(g)
            pamd = amd(S)
            fgeo = _fill_of(n, S.colptr, S.rowval, pgeo)
            famd = _fill_of(n, S.colptr, S.rowval, pamd)
            return 100 * fgeo <= _GEO_FILL_MARGIN_PCT * famd ? pgeo : pamd
        end
    end
    return amd(S)
end

# Banded/well-ordered detection: the natural order's envelope (skyline) is small
# relative to the nonzeros — the fill is ≈ nnz, so AMD (and the blocked backend)
# have nothing to gain. Cheap O(nnz); used by `_sym_amd_or_natural` and by the
# `:auto` block-detection gate.
function _is_banded(S::SparseMatrixCSC)
    hit = _cache_get(_BANDED_CACHE, S, :banded)
    hit !== nothing && return hit::Bool
    val = _is_banded_uncached(S)
    _cache_put!(_BANDED_CACHE, S, :banded, val)
    return val
end

function _is_banded_uncached(S::SparseMatrixCSC)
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

# Fill-reducing column ordering for nonsymmetric LU: approximate minimum degree
# on the pattern of `A ∪ A'` (the Cholesky fill of which bounds the LU fill under
# partial pivoting), skipped when the natural order is already good — banded /
# well-ordered matrices — so the ordering never *hurts*. This is the cheap
# equivalent of what `:klu` does inside each BTF block, without the O(n²)
# column-intersection-graph construction of `colamd`.
# Natural-fill count: nnz of the Cholesky factor of `A ∪ A'`, a cheap proxy for
# how dense the LU factors will be. Used both by `_lu_order`'s natural-order
# heuristic and by `_auto_lu_method` to decide whether the dense (LAPACK) backend
# will beat the sparse ones. Dense matrices short-circuit to n² without running
# the symbolic factorization.
function _lu_natfill(S::SparseMatrixCSC)
    n = S.n
    n == 0 && return 0
    nnz(S) >= (n * n) ÷ 2 && return n * n
    Gd = _sympattern_dirty(S)
    return _sym_fill_count(Gd)
end

# Combined default LU analysis: build the symmetric structural pattern once,
# use it both for the natural-fill estimate and the AMD fill-reducing ordering,
# and skip the fill comparison when the natural order is already good. Avoids
# the separate dirty pattern + structural pattern constructions of
# `_lu_natfill`/`_lu_order`.
function _lu_order_and_natfill(S::SparseMatrixCSC)
    n = S.n
    n == 0 && return Int[], 0
    nat = collect(1:n)
    nnz(S) >= (n * n) ÷ 2 && return nat, n * n
    G, deg = _structural_sym_deg(S)
    nfill = _sym_fill_count(G)
    nfill <= 2 * nnz(S) + n && return nat, nfill
    p = amd(G; degrees=deg)
    q = _fill_of(n, G.colptr, G.rowval, p) < nfill ? p : nat
    return q, nfill
end

function _lu_order(S::SparseMatrixCSC, nfill::Int=_lu_natfill(S))
    n = S.n
    n == 0 && return Int[]
    nat = collect(1:n)
    # Dense: the LU fills to ~100% regardless of ordering, so the natural order is
    # already optimal; skip the expensive symbolic/AMD pass entirely.
    nnz(S) >= (n * n) ÷ 2 && return nat
    # Natural-fill heuristic: for already-well-ordered matrices (banded, grids) the
    # natural order introduces little fill, so skip the AMD/`_structural_sym` pass.
    nfill <= 2 * nnz(S) + n && return nat
    G = _structural_sym(S)
    p = amd(G)
    return _fill_of(n, G.colptr, G.rowval, p) < nfill ? p : nat
end

# Pattern of `A ∪ A'` as a CSC (O(nnz): mirrored entries are deduplicated with
# a stamp array, since a CSC never stores duplicate rows).
function _sympattern_dirty(A::SparseMatrixCSC)
    n = A.n
    rowcnt = zeros(Int, n)
    @inbounds for j in 1:n
        for p in A.colptr[j]:(A.colptr[j + 1] - 1)
            rowcnt[A.rowval[p]] += 1
        end
    end
    colptr = zeros(Int, n + 1)
    colptr[1] = 1
    @inbounds for j in 1:n
        colptr[j + 1] = colptr[j] + (A.colptr[j + 1] - A.colptr[j]) + rowcnt[j]
    end
    rowval = zeros(Int, colptr[n + 1] - 1)
    fillptr = copy(colptr)
    @inbounds for j in 1:n
        for p in A.colptr[j]:(A.colptr[j + 1] - 1)
            rowval[fillptr[j]] = A.rowval[p]
            fillptr[j] += 1
        end
    end
    @inbounds for j in 1:n
        for p in A.colptr[j]:(A.colptr[j + 1] - 1)
            i = A.rowval[p]
            rowval[fillptr[i]] = j
            fillptr[i] += 1
        end
    end
    return _csc_pattern_dedup(n, n, colptr, rowval)
end
