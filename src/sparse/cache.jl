# Bounded pattern-keyed caches for symbolic/order analysis.
#
# Zig's C-ABI paths cache ordering, symbolic structures, BTF/KLU analysis and
# blocked analysis by sparsity pattern (validated against the current colptr /
# rowval, refreshed for new values).  The pure-Julia Direct path now mirrors
# that: caches store copies of the key pattern and an immutable analysis
# result; lookups compare the current pattern exactly so a pattern change is
# never silently reused.  Entries are bounded (LRU-ish FIFO eviction) and all
# access is lock-protected so concurrent tasks are safe.
#
# Correctness notes:
# * values are never part of the cache key; every cached result is pattern-only
#   (orderings, symbolic factors, supernode geometry, BTF/block orderings);
# * callers return copies of user-visible permutations so mutating a factor or
#   analysis plan cannot corrupt a cache entry;
# * `JABR_NO_DIRECT_CACHE=1` disables the caches (useful for cold timing/tests).

const _DIRECT_CACHE_MAX_NNZ = 4_000_000

struct _PatternCacheEntry{TT}
    m::Int
    n::Int
    tag::TT
    colptr::Vector{Int}
    rowval::Vector{Int}
    value::Any
end

mutable struct _PatternCache{TT}
    lock::ReentrantLock
    entries::Vector{_PatternCacheEntry{TT}}
    max_entries::Int
end

function _PatternCache{TT}(max_entries::Int) where {TT}
    return _PatternCache{TT}(ReentrantLock(), _PatternCacheEntry{TT}[], max_entries)
end

@inline function _direct_cache_enabled()
    v = get(ENV, "JABR_NO_DIRECT_CACHE", "0")
    return !(v == "1" || v == "true" || v == "yes")
end

# Fast exact-equality validation for cache patterns and value snapshots. For
# bitstype scalar vectors a raw memcmp is much faster than the generic array
# `==` loop; other element types fall back to `==`.
@inline function _cache_vec_equal(a::Vector{T}, b::Vector{T}) where {T}
    length(a) == length(b) || return false
    if T === Int || T === Float64 || T === Float32 || T === ComplexF64 || T === ComplexF32
        isempty(a) && return true
        GC.@preserve a b begin
            return ccall(
                :memcmp,
                Cint,
                (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t),
                pointer(a),
                pointer(b),
                Csize_t(sizeof(T) * length(a)),
            ) == 0
        end
    end
    return a == b
end

struct _PermTag
    tag::Symbol
    p::Vector{Int}
end
Base.isequal(a::_PermTag, b::_PermTag) = a.tag === b.tag && _cache_vec_equal(a.p, b.p)
Base.:(==)(a::_PermTag, b::_PermTag) = isequal(a, b)

# The tag type is a concrete type parameter so tag comparison is a direct
# concrete `isequal` (no `Any`-field runtime dispatch in hot lookups).
function _cache_get(cache::_PatternCache{TT}, A::SparseMatrixCSC, tag::TT) where {TT}
    _direct_cache_enabled() || return nothing
    cp = A.colptr
    rv = A.rowval
    (cp isa Vector{Int} && rv isa Vector{Int}) || return nothing
    lock(cache.lock)
    try
        entries = cache.entries
        for i in eachindex(entries)
            e = entries[i]
            if e.m == A.m &&
                e.n == A.n &&
                isequal(e.tag, tag) &&
                _cache_vec_equal(e.colptr, cp) &&
                _cache_vec_equal(e.rowval, rv)
                if i != length(entries)
                    deleteat!(entries, i)
                    push!(entries, e)
                end
                return e.value
            end
        end
    finally
        unlock(cache.lock)
    end
    return nothing
end

function _cache_put!(
    cache::_PatternCache{TT}, A::SparseMatrixCSC, tag::TT, value
) where {TT}
    _direct_cache_enabled() || return value
    cp = A.colptr
    rv = A.rowval
    (cp isa Vector{Int} && rv isa Vector{Int}) || return value
    length(rv) <= _DIRECT_CACHE_MAX_NNZ || return value
    lock(cache.lock)
    try
        entries = cache.entries
        # drop any existing entry for the same key
        for i in eachindex(entries)
            e = entries[i]
            if e.m == A.m &&
                e.n == A.n &&
                isequal(e.tag, tag) &&
                _cache_vec_equal(e.colptr, cp) &&
                _cache_vec_equal(e.rowval, rv)
                deleteat!(entries, i)
                break
            end
        end
        while length(entries) >= cache.max_entries
            popfirst!(entries)
        end
        push!(entries, _PatternCacheEntry{TT}(A.m, A.n, tag, copy(cp), copy(rv), value))
    finally
        unlock(cache.lock)
    end
    return value
end

# Global bounded caches (pattern-keyed; values never cached here). The tag
# type is part of each cache's type so lookups stay type-stable (JET-clean).
const _SYMBOLIC_CACHE = _PatternCache{Tuple{Int,Bool,Float64}}(6)
const _ORDER_CACHE = _PatternCache{Tuple{Symbol,Symbol}}(8)
const _AMD_CACHE = _PatternCache{Tuple{Symbol,Float64,Bool,Symbol}}(8)
const _COLAMD_CACHE = _PatternCache{Tuple{Symbol,Float64}}(8)
const _LU_ANALYSIS_CACHE = _PatternCache{Tuple{Symbol,Symbol}}(8)
const _KLU_ANALYSIS_CACHE = _PatternCache{Tuple{Symbol,Symbol}}(4)
const _BLOCKED_ANALYSIS_CACHE = _PatternCache{Tuple{Symbol,Int,Symbol}}(4)
const _QR_SYMBOLIC_CACHE = _PatternCache{Tuple{Symbol,Bool}}(6)
const _QR_GEOM_CACHE = _PatternCache{Tuple{Symbol,Int}}(4)
const _QR_SIM_CACHE = _PatternCache{Tuple{Symbol}}(6)
const _SELECTOR_CACHE = _PatternCache{Tuple{Symbol,Bool,Int,Symbol,Int}}(8)
const _PERM_SYM_CACHE = _PatternCache{_PermTag}(8)
const _PERM_COL_CACHE = _PatternCache{_PermTag}(8)
const _SCALE_PERM_COL_CACHE = _PatternCache{_PermTag}(8)
const _GRID_CACHE = _PatternCache{Symbol}(8)
const _BANDED_CACHE = _PatternCache{Symbol}(8)
const _BLOCK_SIZE_CACHE = _PatternCache{Tuple{Symbol,Int}}(8)
const _GRID_BLOCK_CACHE = _PatternCache{Tuple{Symbol,Int}}(8)
const _BLOCK_AVG_CACHE = _PatternCache{Tuple{Symbol,Int}}(16)
const _HERM_FULL_CACHE = _PatternCache{Tuple{Symbol,DataType}}(8)
const _SYM_ROUNDOFF_CACHE = _PatternCache{Tuple{Symbol,DataType}}(8)
const _LU_SUPER_CACHE = _PatternCache{Tuple{Symbol,Int,Int}}(8)
const _TRANSPOSE_CACHE = _PatternCache{Symbol}(8)
const _AUTO_CHOL_CACHE = _PatternCache{
    Tuple{Symbol,Symbol,Int,Float64,Bool,Bool,Bool,Bool,UInt}
}(
    8
)

# ---------------------------------------------------------------------------
# Cached symmetric / column permutation patterns with value refresh
# ---------------------------------------------------------------------------
# The permuted CSC pattern + source-index map are cached by the input pattern
# and permutation; a value refresh is a single O(nnz) gather, avoiding the
# per-call pattern copy/column sort. Builders are separate functions (no
# closures) to keep the cached-tuple return types fully inferable.

function _build_perm_sym(A::SparseMatrixCSC{T}, p::Vector{Int}, ip::Vector{Int}) where {T}
    n = A.n
    colptr = Vector{Int}(undef, n + 1)
    colptr[1] = 1
    @inbounds for jj in 1:n
        c = p[jj]
        colptr[jj + 1] = colptr[jj] + (A.colptr[c + 1] - A.colptr[c])
    end
    nnzA = colptr[n + 1] - 1
    rowval = Vector{Int}(undef, nnzA)
    src = Vector{Int}(undef, nnzA)
    pos = 1
    @inbounds for jj in 1:n
        c = p[jj]
        c0 = A.colptr[c]
        c1 = A.colptr[c + 1] - 1
        len = c1 - c0 + 1
        if len == 1
            rowval[pos] = ip[A.rowval[c0]]
            src[pos] = c0
            pos += 1
        elseif len > 1
            idx = Vector{Int}(undef, len)
            for t in 1:len
                idx[t] = c0 + t - 1
            end
            sort!(idx; by=k -> ip[A.rowval[k]])
            for t in 1:len
                k = idx[t]
                rowval[pos] = ip[A.rowval[k]]
                src[pos] = k
                pos += 1
            end
        end
    end
    return (colptr, rowval, src)
end

function _cached_perm_sym(A::SparseMatrixCSC{T}, p::Vector{Int}, ip::Vector{Int}) where {T}
    tag = _PermTag(:perm_sym, p)
    hit = _cache_get(_PERM_SYM_CACHE, A, tag)
    if hit === nothing
        val = _build_perm_sym(A, p, ip)
        _cache_put!(_PERM_SYM_CACHE, A, _PermTag(:perm_sym, copy(p)), val)
        return val
    end
    return hit::Tuple{Vector{Int},Vector{Int},Vector{Int}}
end

function _permute_sym_cached(
    A::SparseMatrixCSC{T}, p::Vector{Int}, ip::Vector{Int}
) where {T}
    n = A.n
    # The gather below runs `@inbounds`: a permutation from an analysis of a
    # different-size matrix must throw, not read out of bounds.
    (A.m == n && length(p) == n && length(ip) == n) || throw(
        DimensionMismatch(
            "symmetric permutation of length $(length(p)) does not match the $(A.m)×$n matrix; re-analyze for the new matrix",
        ),
    )
    ident = true
    @inbounds for j in 1:n
        if p[j] != j
            ident = false
            break
        end
    end
    ident && return A
    A.dense && return SparseMatrixCSC(Matrix(A)[p, p])
    cp, rv, src = _cached_perm_sym(A, p, ip)
    nzval = Vector{T}(undef, length(src))
    nzv = A.nzval
    @inbounds for t in 1:length(src)
        nzval[t] = nzv[src[t]]
    end
    return _csc_sorted(n, n, cp, rv, nzval)
end

function _build_perm_columns(S::SparseMatrixCSC{T}, q::Vector{Int}) where {T}
    m, n = size(S)
    colptr = Vector{Int}(undef, n + 1)
    colptr[1] = 1
    @inbounds for k in 1:n
        c = q[k]
        colptr[k + 1] = colptr[k] + (S.colptr[c + 1] - S.colptr[c])
    end
    nnzA = colptr[n + 1] - 1
    rowval = Vector{Int}(undef, nnzA)
    src = Vector{Int}(undef, nnzA)
    @inbounds for k in 1:n
        c = q[k]
        c0 = S.colptr[c]
        len = S.colptr[c + 1] - c0
        base = colptr[k] - 1
        for t in 1:len
            p = c0 + t - 1
            rowval[base + t] = S.rowval[p]
            src[base + t] = p
        end
    end
    return (colptr, rowval, src)
end

function _cached_perm_columns(S::SparseMatrixCSC{T}, q::Vector{Int}) where {T}
    tag = _PermTag(:perm_cols, q)
    hit = _cache_get(_PERM_COL_CACHE, S, tag)
    if hit === nothing
        val = _build_perm_columns(S, q)
        _cache_put!(_PERM_COL_CACHE, S, _PermTag(:perm_cols, copy(q)), val)
        return val
    end
    return hit::Tuple{Vector{Int},Vector{Int},Vector{Int}}
end

function _permute_columns_cached(S::SparseMatrixCSC{T}, q::Vector{Int}) where {T}
    m, n = size(S)
    ident = true
    @inbounds for k in 1:n
        if q[k] != k
            ident = false
            break
        end
    end
    ident && return S
    S.dense && return _permute_columns(S, q)
    cp, rv, src = _cached_perm_columns(S, q)
    nzval = Vector{T}(undef, length(src))
    snzv = S.nzval
    @inbounds for t in 1:length(src)
        nzval[t] = snzv[src[t]]
    end
    return _csc_sorted(m, n, cp, rv, nzval)
end

function _cached_scale_perm_columns(S::SparseMatrixCSC{T}, q::Vector{Int}) where {T}
    tag = _PermTag(:scale_perm_cols, q)
    hit = _cache_get(_SCALE_PERM_COL_CACHE, S, tag)
    if hit === nothing
        val = _build_perm_columns(S, q)
        _cache_put!(_SCALE_PERM_COL_CACHE, S, _PermTag(:scale_perm_cols, copy(q)), val)
        return val
    end
    return hit::Tuple{Vector{Int},Vector{Int},Vector{Int}}
end

function _scale_permute_columns_cached(
    S::SparseMatrixCSC{T}, R, Cs, q::Vector{Int}
) where {T}
    m, n = size(S)
    ident = true
    @inbounds for k in 1:n
        if q[k] != k
            ident = false
            break
        end
    end
    ident && return _scale_matrix(S, R, Cs)
    S.dense && return _scale_permute_columns(S, R, Cs, q)
    cp, rv, src = _cached_scale_perm_columns(S, q)
    nzval = Vector{T}(undef, length(src))
    snzv = S.nzval
    @inbounds for k in 1:n
        cj = Cs[q[k]]
        p0 = cp[k]
        p1 = cp[k + 1] - 1
        for p in p0:p1
            r = rv[p]
            nzval[p] = snzv[src[p]] * R[r] * cj
        end
    end
    return _csc_sorted(m, n, cp, rv, nzval)
end

# ---------------------------------------------------------------------------
# Cached transpose pattern with value refresh
# ---------------------------------------------------------------------------
function _build_transpose_pattern(A::SparseMatrixCSC)
    n = A.n
    m = A.m
    k = length(A.rowval)
    bp = zeros(Int, m + 1)
    @inbounds for p in 1:k
        bp[A.rowval[p] + 1] += 1
    end
    bp[1] = 1
    @inbounds for i in 1:m
        bp[i + 1] += bp[i]
    end
    br = Vector{Int}(undef, k)
    src = Vector{Int}(undef, k)
    cur = copy(bp)
    @inbounds for j in 1:n
        for p in A.colptr[j]:(A.colptr[j + 1] - 1)
            i = A.rowval[p]
            dst = cur[i]
            br[dst] = j
            src[dst] = p
            cur[i] = dst + 1
        end
    end
    return (bp, br, src)
end

function _cached_transpose_pattern(A::SparseMatrixCSC)
    tag = :transpose
    hit = _cache_get(_TRANSPOSE_CACHE, A, tag)
    if hit === nothing
        val = _build_transpose_pattern(A)
        _cache_put!(_TRANSPOSE_CACHE, A, tag, val)
        return val
    end
    return hit::Tuple{Vector{Int},Vector{Int},Vector{Int}}
end

function _transpose_cached(A::SparseMatrixCSC{T}) where {T}
    A.dense && return transpose(A)
    bp, br, src = _cached_transpose_pattern(A)
    bv = Vector{T}(undef, length(src))
    nzv = A.nzval
    @inbounds for t in 1:length(src)
        bv[t] = nzv[src[t]]
    end
    return _csc_sorted(A.n, A.m, bp, br, bv)
end

# ---------------------------------------------------------------------------
# Process-wide reusable scratch buffers (pattern-independent, task-safe)
# ---------------------------------------------------------------------------
# Factorizations acquire scratch vectors under a short lock, use them without
# sharing, and return them for reuse. This mirrors the native scratch/arena
# pools and removes repeated large-vector allocation + GC on warm calls.
const _SCRATCH_POOL_LOCK = ReentrantLock()
const _SCRATCH_POOLS = Dict{Tuple{DataType,Symbol},Vector{Any}}()
const _SCRATCH_POOL_MAX_PER_KIND = 8

function _acquire_scratch(::Type{T}, kind::Symbol, minlen::Int) where {T}
    key = (T, kind)
    buf = lock(_SCRATCH_POOL_LOCK) do
        pool = get(_SCRATCH_POOLS, key, nothing)
        if pool !== nothing && !isempty(pool)
            pop!(pool)::Vector{T}
        else
            Vector{T}(undef, 0)
        end
    end
    if length(buf) < minlen
        resize!(buf, minlen)
    end
    return buf
end

function _release_scratch!(::Type{T}, kind::Symbol, buf::Vector{T}) where {T}
    lock(_SCRATCH_POOL_LOCK) do
        pool = get!(_SCRATCH_POOLS, (T, kind)) do
            return Any[]
        end
        if length(pool) < _SCRATCH_POOL_MAX_PER_KIND
            push!(pool, buf)
        end
    end
    return nothing
end

function _clear_direct_caches!()
    for c in (
        _SYMBOLIC_CACHE,
        _ORDER_CACHE,
        _AMD_CACHE,
        _COLAMD_CACHE,
        _LU_ANALYSIS_CACHE,
        _KLU_ANALYSIS_CACHE,
        _BLOCKED_ANALYSIS_CACHE,
        _QR_SYMBOLIC_CACHE,
        _QR_GEOM_CACHE,
        _QR_SIM_CACHE,
        _SELECTOR_CACHE,
        _PERM_SYM_CACHE,
        _PERM_COL_CACHE,
        _SCALE_PERM_COL_CACHE,
        _GRID_CACHE,
        _BANDED_CACHE,
        _BLOCK_SIZE_CACHE,
        _GRID_BLOCK_CACHE,
        _BLOCK_AVG_CACHE,
        _HERM_FULL_CACHE,
        _SYM_ROUNDOFF_CACHE,
        _LU_SUPER_CACHE,
        _TRANSPOSE_CACHE,
        _AUTO_CHOL_CACHE,
    )
        lock(c.lock)
        try
            empty!(c.entries)
        finally
            unlock(c.lock)
        end
    end
    return nothing
end
