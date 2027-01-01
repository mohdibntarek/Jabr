# Pattern-keyed caches for the Julia sparse direct paths.
#
# Repeated one-shot factorizations (time stepping, nonlinear iterations,
# optimization loops) typically see the same sparsity pattern while only the
# numerical values change. Without a cache the ordering heuristic and symbolic
# factorization are recomputed on every call; on 3-D grids those structural
# phases dominate the factorization time. These bounded caches mirror the
# pattern-keyed caches in the Zig backend and are keyed by an exact copy of the
# input CSC pattern (values and element type never enter the key). Entries are
# immutable from the caller's perspective; permutations are copied on return
# and symbolic factors expose their derived setup caches through the existing
# synchronized Ref slots.

const _PATTERN_CACHE_MIN_N = 64
const _PATTERN_CACHE_MIN_NNZ = 256
const _PATTERN_PERM_SLOTS = 8
const _PATTERN_PERM_MAX_ENTRY_BYTES = 8 * 1024 * 1024
const _PATTERN_SYM_SLOTS = 8
const _PATTERN_SYM_MAX_BYTES = 64 * 1024 * 1024
const _PATTERN_SYM_MAX_ENTRY_BYTES = 32 * 1024 * 1024

const _PATTERN_CACHE_LOCK = ReentrantLock()

struct _PermCacheEntry
    n::Int
    hash::UInt64
    ordering::Symbol
    grid_checked::Bool
    grid::Union{Nothing,GeometricGrid}
    colptr::Vector{Int}
    rowval::Vector{Int}
    p::Vector{Int}
    bytes::Int
end

struct _SymCacheEntry
    n::Int
    hash::UInt64
    supernode_min::Int
    relax::Bool
    relax_fill::Float64
    colptr::Vector{Int}
    rowval::Vector{Int}
    sym::SymbolicFactor
    bytes::Int
end

struct _LuCacheEntry
    n::Int
    hash::UInt64
    ordering::Symbol
    colptr::Vector{Int}
    rowval::Vector{Int}
    q::Vector{Int}
    nfill::Int
    bytes::Int
end

struct _QrOrderCacheEntry
    n::Int
    hash::UInt64
    ordering::Symbol
    colptr::Vector{Int}
    rowval::Vector{Int}
    q::Vector{Int}
    bytes::Int
end

struct _QrSymCacheEntry
    m::Int
    n::Int
    hash::UInt64
    counts_only::Bool
    colptr::Vector{Int}
    rowval::Vector{Int}
    sym::SymbolicQr
    bytes::Int
end

const _PERM_CACHE = Vector{Union{Nothing,_PermCacheEntry}}(nothing, _PATTERN_PERM_SLOTS)
const _PERM_CACHE_NEXT = Ref(0)
const _LU_CACHE = Vector{Union{Nothing,_LuCacheEntry}}(nothing, _PATTERN_PERM_SLOTS)
const _LU_CACHE_NEXT = Ref(0)
const _QR_ORDER_CACHE = Vector{Union{Nothing,_QrOrderCacheEntry}}(
    nothing, _PATTERN_PERM_SLOTS
)
const _QR_ORDER_CACHE_NEXT = Ref(0)
const _QR_SYM_CACHE = Vector{Union{Nothing,_QrSymCacheEntry}}(nothing, _PATTERN_SYM_SLOTS)
const _QR_SYM_CACHE_NEXT = Ref(0)
const _QR_SYM_CACHE_BYTES = Ref(0)
const _SYM_CACHE = Vector{Union{Nothing,_SymCacheEntry}}(nothing, _PATTERN_SYM_SLOTS)
const _SYM_CACHE_NEXT = Ref(0)
const _SYM_CACHE_BYTES = Ref(0)

@inline function _pattern_hash(n::Int, colptr::Vector{Int}, rowval::Vector{Int})
    h = UInt64(0x9e3779b97f4a7c15) ⊻ UInt64(n)
    @inbounds for i in eachindex(colptr)
        h = (h ⊻ UInt64(colptr[i])) * UInt64(0x100000001b3)
        h = xor(h, h >> 29)
    end
    @inbounds for i in eachindex(rowval)
        h = (h ⊻ UInt64(rowval[i])) * UInt64(0x100000001b3)
        h = xor(h, h >> 29)
    end
    return h
end

@inline function _same_pattern(entry, A::SparseMatrixCSC, hash::UInt64)
    entry.hash == hash || return false
    entry.n == A.n || return false
    length(entry.colptr) == length(A.colptr) || return false
    length(entry.rowval) == length(A.rowval) || return false
    # `==` on two dense Vector{Int}s is a short-circuiting elementwise compare;
    # the hash already filters virtually all mismatches.
    return entry.colptr == A.colptr && entry.rowval == A.rowval
end

"""
    _cached_sym_perm(S, ordering, perm; grid=nothing, grid_checked=false)

Pattern-cached wrapper around `_resolve_perm` for the pattern-only automatic
orderings (`:amd` / `:auto`). Explicit permutations and other ordering symbols
go straight to `_resolve_perm`. Returns a fresh permutation vector so callers
may own/mutate it freely.
"""
function _cached_sym_perm(
    S::SparseMatrixCSC, ordering, perm; grid=nothing, grid_checked::Bool=false
)
    n = S.n
    if perm === nothing &&
        ordering isa Symbol &&
        (ordering === :amd || ordering === :auto) &&
        !S.dense &&
        n >= _PATTERN_CACHE_MIN_N &&
        length(S.rowval) >= _PATTERN_CACHE_MIN_NNZ
        hash = _pattern_hash(n, S.colptr, S.rowval)
        lock(_PATTERN_CACHE_LOCK)
        try
            for entry in _PERM_CACHE
                entry === nothing && continue
                if entry.ordering === ordering &&
                    entry.grid_checked === grid_checked &&
                    entry.grid == grid &&
                    _same_pattern(entry, S, hash)
                    return copy(entry.p)
                end
            end
        finally
            unlock(_PATTERN_CACHE_LOCK)
        end
        p = _resolve_perm(S, ordering, perm; grid=grid, grid_checked=grid_checked)
        bytes =
            sizeof(_PermCacheEntry) +
            (3 * length(S.colptr) + 2 * length(S.rowval) + length(p)) * sizeof(Int)
        if bytes <= _PATTERN_PERM_MAX_ENTRY_BYTES
            entry = _PermCacheEntry(
                n,
                hash,
                ordering,
                grid_checked,
                grid,
                copy(S.colptr),
                copy(S.rowval),
                copy(p),
                bytes,
            )
            lock(_PATTERN_CACHE_LOCK)
            try
                slot = _PERM_CACHE_NEXT[] + 1
                _PERM_CACHE_NEXT[] = slot % _PATTERN_PERM_SLOTS
                _PERM_CACHE[slot] = entry
            finally
                unlock(_PATTERN_CACHE_LOCK)
            end
        end
        return p
    end
    return _resolve_perm(S, ordering, perm; grid=grid, grid_checked=grid_checked)
end

"""
    _cached_symbolic(A; supernode_min=16, relax=false, relax_fill=0.5)

Pattern-cached symbolic factorization. The returned `SymbolicFactor` and its
read-only structure arrays are shared between calls with the same pattern and
parameters; its derived setup/transpose caches are synchronized and reused.
Small matrices bypass the cache.
"""
function _cached_symbolic(
    A::SparseMatrixCSC; supernode_min::Int=16, relax::Bool=false, relax_fill::Real=0.5
)
    n = A.n
    rf = Float64(relax_fill)
    if A.dense ||
        size(A, 2) != n ||
        n < _PATTERN_CACHE_MIN_N ||
        length(A.rowval) < _PATTERN_CACHE_MIN_NNZ
        return symbolic(A; supernode_min=supernode_min, relax=relax, relax_fill=relax_fill)
    end
    hash =
        _pattern_hash(n, A.colptr, A.rowval) ⊻
        (UInt64(supernode_min) * UInt64(0x9e3779b97f4a7c15)) ⊻
        (UInt64(relax) * UInt64(0xbf58476d1ce4e5b9)) ⊻
        (reinterpret(UInt64, rf) * UInt64(0x94d049bb133111eb))
    lock(_PATTERN_CACHE_LOCK)
    try
        for entry in _SYM_CACHE
            entry === nothing && continue
            if entry.supernode_min == supernode_min &&
                entry.relax == relax &&
                entry.relax_fill == rf &&
                _same_pattern(entry, A, hash)
                return entry.sym
            end
        end
    finally
        unlock(_PATTERN_CACHE_LOCK)
    end
    sym = symbolic(A; supernode_min=supernode_min, relax=relax, relax_fill=relax_fill)
    pat_bytes = (length(A.colptr) + length(A.rowval)) * sizeof(Int)
    sym_bytes = Base.summarysize(sym)
    bytes = sizeof(_SymCacheEntry) + pat_bytes + sym_bytes
    if bytes <= _PATTERN_SYM_MAX_ENTRY_BYTES
        entry = _SymCacheEntry(
            n, hash, supernode_min, relax, rf, copy(A.colptr), copy(A.rowval), sym, bytes
        )
        lock(_PATTERN_CACHE_LOCK)
        try
            slot = _SYM_CACHE_NEXT[] + 1
            _SYM_CACHE_NEXT[] = slot % _PATTERN_SYM_SLOTS
            old = _SYM_CACHE[slot]
            if old !== nothing
                _SYM_CACHE_BYTES[] -= old.bytes
                _SYM_CACHE[slot] = nothing
            end
            probe = 0
            while _SYM_CACHE_BYTES[] + bytes > _PATTERN_SYM_MAX_BYTES &&
                  probe < _PATTERN_SYM_SLOTS
                probe += 1
                s = ((_SYM_CACHE_NEXT[] + probe - 1) % _PATTERN_SYM_SLOTS) + 1
                old = _SYM_CACHE[s]
                if old !== nothing
                    _SYM_CACHE_BYTES[] -= old.bytes
                    _SYM_CACHE[s] = nothing
                end
            end
            if _SYM_CACHE_BYTES[] + bytes <= _PATTERN_SYM_MAX_BYTES
                _SYM_CACHE[slot] = entry
                _SYM_CACHE_BYTES[] += bytes
            end
        finally
            unlock(_PATTERN_CACHE_LOCK)
        end
    end
    return sym
end

"""
    _cached_lu_order(S::SparseMatrixCSC, ordering::Symbol) -> (q, nfill)

Pattern-cached LU column analysis for the pattern-only orderings (`:amd`,
`:auto`, `:colamd`, `:natural`) without an explicit permutation. Returns a
fresh copy of the column permutation.
"""
function _cached_lu_order(S::SparseMatrixCSC, ordering::Symbol)
    n = S.n
    if S.dense ||
        size(S, 2) != n ||
        n < _PATTERN_CACHE_MIN_N ||
        length(S.rowval) < _PATTERN_CACHE_MIN_NNZ
        if ordering === :amd
            return _lu_order_and_natfill(S)
        end
        nfill = _lu_natfill(S)
        return _resolve_lu_perm(S, n, ordering, nothing, nfill), nfill
    end
    phash =
        _pattern_hash(n, S.colptr, S.rowval) ⊻
        UInt64(Base.hash(ordering)) * UInt64(0x9e3779b97f4a7c15)
    lock(_PATTERN_CACHE_LOCK)
    try
        for entry in _LU_CACHE
            entry === nothing && continue
            if entry.ordering === ordering && _same_pattern(entry, S, phash)
                return copy(entry.q), entry.nfill
            end
        end
    finally
        unlock(_PATTERN_CACHE_LOCK)
    end
    local q::Vector{Int}
    local nfill::Int
    if ordering === :amd
        q, nfill = _lu_order_and_natfill(S)
    else
        nfill = _lu_natfill(S)
        q = _resolve_lu_perm(S, n, ordering, nothing, nfill)
    end
    bytes =
        sizeof(_LuCacheEntry) +
        (length(S.colptr) + 2 * length(S.rowval) + 2 * n) * sizeof(Int)
    if bytes <= _PATTERN_PERM_MAX_ENTRY_BYTES
        entry = _LuCacheEntry(
            n, phash, ordering, copy(S.colptr), copy(S.rowval), copy(q), nfill, bytes
        )
        lock(_PATTERN_CACHE_LOCK)
        try
            slot = _LU_CACHE_NEXT[] + 1
            _LU_CACHE_NEXT[] = slot % _PATTERN_PERM_SLOTS
            _LU_CACHE[slot] = entry
        finally
            unlock(_PATTERN_CACHE_LOCK)
        end
    end
    return q, nfill
end

"""
    _cached_qr_perm(S::SparseMatrixCSC, ordering::Symbol) -> Vector{Int}

Pattern-cached QR column ordering (`:colamd` / `:auto`) for repeated
one-shot factorizations of the same sparsity pattern.
"""
function _cached_qr_perm(S::SparseMatrixCSC, ordering::Symbol)
    n = S.n
    if S.dense ||
        size(S, 2) != n ||
        n < _PATTERN_CACHE_MIN_N ||
        length(S.rowval) < _PATTERN_CACHE_MIN_NNZ
        return colamd(S)
    end
    phash =
        _pattern_hash(n, S.colptr, S.rowval) ⊻
        UInt64(Base.hash(ordering)) * UInt64(0x9e3779b97f4a7c15)
    lock(_PATTERN_CACHE_LOCK)
    try
        for entry in _QR_ORDER_CACHE
            entry === nothing && continue
            if entry.ordering === ordering && _same_pattern(entry, S, phash)
                return copy(entry.q)
            end
        end
    finally
        unlock(_PATTERN_CACHE_LOCK)
    end
    q = colamd(S)
    bytes =
        sizeof(_QrOrderCacheEntry) +
        (2 * length(S.colptr) + 2 * length(S.rowval) + n) * sizeof(Int)
    if bytes <= _PATTERN_PERM_MAX_ENTRY_BYTES
        entry = _QrOrderCacheEntry(
            n, phash, ordering, copy(S.colptr), copy(S.rowval), copy(q), bytes
        )
        lock(_PATTERN_CACHE_LOCK)
        try
            slot = _QR_ORDER_CACHE_NEXT[] + 1
            _QR_ORDER_CACHE_NEXT[] = slot % _PATTERN_PERM_SLOTS
            _QR_ORDER_CACHE[slot] = entry
        finally
            unlock(_PATTERN_CACHE_LOCK)
        end
    end
    return q
end

"""
    _cached_qr_symbolic(A::SparseMatrixCSC; counts_only=false) -> SymbolicQr

Pattern-cached QR symbolic factorization (`qr_symbolic`). Small inputs bypass
the cache; cached symbolic factors are read-only after construction.
"""
function _cached_qr_symbolic(A::SparseMatrixCSC; counts_only::Bool=false)
    m, n = A.m, A.n
    if A.dense || n < _PATTERN_CACHE_MIN_N || length(A.rowval) < _PATTERN_CACHE_MIN_NNZ
        return qr_symbolic(A; counts_only=counts_only)
    end
    phash =
        _pattern_hash(n, A.colptr, A.rowval) ⊻ (UInt64(m) * UInt64(0x9e3779b97f4a7c15)) ⊻
        (UInt64(counts_only) * UInt64(0xbf58476d1ce4e5b9))
    lock(_PATTERN_CACHE_LOCK)
    try
        for entry in _QR_SYM_CACHE
            entry === nothing && continue
            if entry.m == m &&
                entry.counts_only == counts_only &&
                entry.n == n &&
                entry.colptr == A.colptr &&
                entry.rowval == A.rowval &&
                entry.hash == phash
                return entry.sym
            end
        end
    finally
        unlock(_PATTERN_CACHE_LOCK)
    end
    sym = qr_symbolic(A; counts_only=counts_only)
    bytes =
        sizeof(_QrSymCacheEntry) +
        (length(A.colptr) + length(A.rowval)) * sizeof(Int) +
        Base.summarysize(sym)
    if bytes <= _PATTERN_SYM_MAX_ENTRY_BYTES
        entry = _QrSymCacheEntry(
            m, n, phash, counts_only, copy(A.colptr), copy(A.rowval), sym, bytes
        )
        lock(_PATTERN_CACHE_LOCK)
        try
            slot = _QR_SYM_CACHE_NEXT[] + 1
            _QR_SYM_CACHE_NEXT[] = slot % _PATTERN_SYM_SLOTS
            old = _QR_SYM_CACHE[slot]
            old !== nothing && (_QR_SYM_CACHE_BYTES[] -= old.bytes)
            _QR_SYM_CACHE[slot] = nothing
            probe = 0
            while _QR_SYM_CACHE_BYTES[] + bytes > _PATTERN_SYM_MAX_BYTES &&
                  probe < _PATTERN_SYM_SLOTS
                probe += 1
                s = ((_QR_SYM_CACHE_NEXT[] + probe - 1) % _PATTERN_SYM_SLOTS) + 1
                old = _QR_SYM_CACHE[s]
                if old !== nothing
                    _QR_SYM_CACHE_BYTES[] -= old.bytes
                    _QR_SYM_CACHE[s] = nothing
                end
            end
            if _QR_SYM_CACHE_BYTES[] + bytes <= _PATTERN_SYM_MAX_BYTES
                _QR_SYM_CACHE[slot] = entry
                _QR_SYM_CACHE_BYTES[] += bytes
            end
        finally
            unlock(_PATTERN_CACHE_LOCK)
        end
    end
    return sym
end

# Diagnostic helper (not exported): clears the pattern caches and returns the
# number of entries dropped. Useful in tests/benchmarks that measure cold paths.
function _clear_pattern_caches!()
    lock(_PATTERN_CACHE_LOCK)
    try
        n = 0
        for i in eachindex(_PERM_CACHE)
            if _PERM_CACHE[i] !== nothing
                n += 1
                _PERM_CACHE[i] = nothing
            end
        end
        for i in eachindex(_LU_CACHE)
            if _LU_CACHE[i] !== nothing
                n += 1
                _LU_CACHE[i] = nothing
            end
        end
        for i in eachindex(_QR_ORDER_CACHE)
            if _QR_ORDER_CACHE[i] !== nothing
                n += 1
                _QR_ORDER_CACHE[i] = nothing
            end
        end
        for i in eachindex(_QR_SYM_CACHE)
            if _QR_SYM_CACHE[i] !== nothing
                n += 1
                _QR_SYM_CACHE[i] = nothing
            end
        end
        for i in eachindex(_SYM_CACHE)
            if _SYM_CACHE[i] !== nothing
                n += 1
                _SYM_CACHE[i] = nothing
            end
        end
        _QR_SYM_CACHE_BYTES[] = 0
        _SYM_CACHE_BYTES[] = 0
        _PERM_CACHE_NEXT[] = 0
        _LU_CACHE_NEXT[] = 0
        _QR_ORDER_CACHE_NEXT[] = 0
        _QR_SYM_CACHE_NEXT[] = 0
        _SYM_CACHE_NEXT[] = 0
        return n
    finally
        unlock(_PATTERN_CACHE_LOCK)
    end
end
