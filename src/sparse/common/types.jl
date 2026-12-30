# Common factor types and supernodal setup shared by all backends.

abstract type AbstractNativeLinearAlgebra{T} end
abstract type AbstractSupernodal{T} <: AbstractNativeLinearAlgebra{T} end

# Factorization "style" traits parameterizing the shared supernodal backends
# (baspacho / ngpeyton / mtl5) over their Cholesky vs LDLᵀ numeric kernels and
# factor type, so each backend pair shares one implementation.
abstract type AbstractFactorStyle end
struct CholStyle <: AbstractFactorStyle end
struct LdltStyle <: AbstractFactorStyle end

# ---------------------------------------------------------------------------
# Flat, contiguous storage for a set of variable-length `Int` rows (row-compressed style).
#
# `PackedRows` replaces `Vector{Vector{Int}}` for the supernode external-row and
# child lists. `rows[j]` returns a zero-copy view of row `j`, so all existing
# consumers (`E = extrows[j]`, `E[t]`, `length(E)`, `eachindex(E)`) keep working
# unchanged. `data` may live on the heap (`Vector{Int}`, for rows stored on a
# factor) or in a bump allocator (the scratch arena, for transient
# scratch), which is what `_pack_rows` is for: it builds the offset table and
# then fills the rows from a generator, replacing `ns` small `Vector{Int}`
# allocations with a single contiguous buffer.
# ---------------------------------------------------------------------------
struct PackedRows{T<:AbstractVector{Int}}
    data::T
    ptr::Vector{Int}
end

Base.length(r::PackedRows) = length(r.ptr) - 1
Base.getindex(r::PackedRows, j::Int) = view(r.data, r.ptr[j]:(r.ptr[j + 1] - 1))

# Build a `PackedRows` from an iterator of row-lengths, filling `data` with the
# contents produced by `emit!(data, off, j)` for each row (which must write the
# row's elements at 1-based offsets `off:off+len-1`). Two passes: the first
# computes the offsets, the second fills the single flat buffer.
function _pack_rows(ns::Int, rowlen::Function, emit!::Function, data::AbstractVector{Int})
    ptr = zeros(Int, ns + 1)
    ptr[1] = 1
    @inbounds for j in 1:ns
        ptr[j + 1] = ptr[j] + rowlen(j)
    end
    resize!(data, ptr[ns + 1] - 1)
    @inbounds for j in 1:ns
        emit!(data, ptr[j], j)
    end
    return PackedRows(data, ptr)
end

# Convenience: pack a `Vector{Vector{Int}}` (already built) into a flat form.
function _pack_rows(rows::Vector{Vector{Int}})
    ns = length(rows)
    return _pack_rows(
        ns,
        j -> length(rows[j]),
        (d, off, j) -> copyto!(d, off, rows[j], 1, length(rows[j])),
        Int[],
    )
end

# An all-empty `PackedRows` of `ns` rows.
_pack_empty(ns::Int) = PackedRows(Int[], fill(1, ns + 1))

struct SimplicialFactor{T} <: AbstractNativeLinearAlgebra{T}
    L::SparseMatrixCSC{T}
    p::Vector{Int}
    ip::Vector{Int}
    colcount::Vector{Int}
end

# ---------------------------------------------------------------------------
# Packed supernodal storage (contiguous memory layout)
#
# The dense diagonal and off-diagonal blocks of all supernodes are stored in two
# flat, column-major `Vector{T}` buffers (`diag`, `offdiag`) rather than one
# separately allocated `Matrix` per supernode. `diagptr`/`offptr` are `ns+1`
# arrays (like CSC `colptr`): block `j` occupies `diag[diagptr[j]:diagptr[j+1]-1]`
# (a `w×w` block) and `offdiag[offptr[j]:offptr[j+1]-1]` (an `m×w` block). This
# single-allocation layout improves cache locality (consecutive supernodes are
# adjacent in memory) and removes `2·ns` small heap allocations.
# ---------------------------------------------------------------------------

struct NgPeytonFactor{T} <: AbstractSupernodal{T}
    n::Int
    firstcol::Vector{Int}
    lastcol::Vector{Int}
    extrows::PackedRows
    diag::Vector{T}
    offdiag::Vector{T}
    diagptr::Vector{Int}
    offptr::Vector{Int}
    p::Vector{Int}
    ip::Vector{Int}
end

struct BaspachoFactor{T} <: AbstractSupernodal{T}
    n::Int
    firstcol::Vector{Int}
    lastcol::Vector{Int}
    extrows::PackedRows
    diag::Vector{T}
    offdiag::Vector{T}
    diagptr::Vector{Int}
    offptr::Vector{Int}
    p::Vector{Int}
    ip::Vector{Int}
end

struct Mtl5Factor{T} <: AbstractSupernodal{T}
    n::Int
    firstcol::Vector{Int}
    lastcol::Vector{Int}
    extrows::PackedRows
    diag::Vector{T}
    offdiag::Vector{T}
    diagptr::Vector{Int}
    offptr::Vector{Int}
    p::Vector{Int}
    ip::Vector{Int}
end

# --- LU factor type ---

struct LuFactor{T}
    L::SparseMatrixCSC{T}
    U::SparseMatrixCSC{T}
    p::Vector{Int}
    ip::Vector{Int}
    q::Vector{Int}     # column permutation: A[p, q] ≈ L·U
    iq::Vector{Int}
    R::Vector{T}       # row-scaling diagonal (real values): Â = R·A·C, b ← R·b
    C::Vector{T}       # column-scaling diagonal (real values): x ← C·x after solve
end

# Convenience constructor for the low-level backends, which factor the matrix in
# the order they are handed (identity column permutation, no scaling).
function LuFactor(
    L::SparseMatrixCSC{T},
    U::SparseMatrixCSC{T},
    p::Vector{Int},
    ip::Vector{Int},
    q::Vector{Int},
    iq::Vector{Int},
) where {T}
    return LuFactor{T}(L, U, p, ip, q, iq, ones(T, length(p)), ones(T, length(p)))
end

# KLU-style block-triangular-form LU. `A[p, q]` is block upper-triangular; each
# diagonal block is factored (Gilbert-Peierls) and `offB` stores the strictly
# upper-block coupling used by the block back-substitution. `R`/`C` are the
# (global) row/column scaling diagonals of `Â = R·A·C`.
struct KluFactor{T}
    n::Int
    blocks::Vector{LuFactor{T}}
    p::Vector{Int}
    q::Vector{Int}
    iq::Vector{Int}
    blkrows::Vector{UnitRange{Int}}
    offB::SparseMatrixCSC{T}
    blkiq::Vector{Vector{Int}}   # inverse AMD column permutation per block
    R::Vector{T}
    C::Vector{T}
end

# Symbolic (pattern-only) KLU analysis: the block-triangular-form decomposition
# and per-block AMD orderings, reusable across numeric factorizations.
struct KluAnalysis
    p::Vector{Int} # COV_EXCL_LINE
    q::Vector{Int}
    blkrows::Vector{UnitRange{Int}}
    blkiq::Vector{Vector{Int}}   # inverse AMD column permutation per block
    colptr::Vector{Int}          # analyzed CSC pattern (for refactor validation)
    rowval::Vector{Int}
end

# --- QR factor type ---
#
# A[:,q] = Q R (economy size) with Q = H_1 H_2 ... H_n, H_k = I - τ_k v_k v_kᴴ.
# `V` stores the Householder vectors (V[k,k] = 1, V[k+1:m,k] = v_k) and `R` is
# the n×n upper-triangular factor. `q` is the column permutation.

struct QrFactor{T}
    V::SparseMatrixCSC{T}
    R::SparseMatrixCSC{T}
    tau::Vector{T}
    q::Vector{Int}
    iq::Vector{Int}
    iprow::Vector{Int}    # inverse row permutation: V is in the iprow-permuted row space
    m::Int
    n::Int
    rtol::Float64         # rank-revealing relative tolerance (0 = exact rank)
    full::Bool            # full (m×n) R vs thin (n×n) R
    rank_revealing::Bool  # column-pivoted (Businger–Golub), so |diag(R)| is sorted
end

# --- LDLᵀ factor types (L unit-lower, D diagonal 1×1) ---

abstract type AbstractLdlt{T} <: AbstractNativeLinearAlgebra{T} end

struct LdltSimplicialFactor{T} <: AbstractLdlt{T}
    L::SparseMatrixCSC{T}
    D::Vector{T}
    p::Vector{Int}
    ip::Vector{Int}
end

# Bunch–Kaufman LDLᵀ with 1×1 and 2×2 pivots (symmetric/Hermitian indefinite).
# `Ddiag`/`Dsub` describe the block-diagonal D: a 1×1 block at `k` contributes
# Ddiag[k]; a 2×2 block at `(k, k+1)` contributes [[a, b̄], [b, c]] with
# a = Ddiag[k], c = Ddiag[k+1], b = Dsub[k] (the lower entry), and
# `block2[k] == true`.
struct LdltBunchKaufmanFactor{T} <: AbstractLdlt{T}
    L::SparseMatrixCSC{T}
    Ddiag::Vector{T}
    Dsub::Vector{T}
    block2::BitVector
    p::Vector{Int}
    ip::Vector{Int}
    inertia::NTuple{3,Int}
end

struct LdltFactor{T} <: AbstractLdlt{T}
    n::Int
    firstcol::Vector{Int}
    lastcol::Vector{Int}
    extrows::PackedRows
    diag::Vector{T}     # unit-lower Ld blocks with D on the diagonal (packed)
    offdiag::Vector{T}  # Loff blocks (packed)
    diagptr::Vector{Int}
    offptr::Vector{Int}
    p::Vector{Int}
    ip::Vector{Int}
end

# Field accessors (the supernodal factor types share an identical layout).
"""
    Jabr.perm(F) -> Vector{Int}
    Jabr.colperm(F) -> Vector{Int}
    Jabr.perm(plan) -> Vector{Int}
    Jabr.colperm(plan) -> Vector{Int}

1-based Julia permutations `p[new] = old` actually used by a factorization or
analysis plan. `perm(F)` is the factorization's ordering permutation:

- symmetric Cholesky/LDLᵀ factors: the fill-reducing/custom permutation `p`
  with `A[p, p] ≈ L L'` (or `L D L'`/pivoted `L D L'`; numerical pivoting may
  add swaps to the requested order);
- LU/KLU factors: the row pivot permutation `p` (`Jabr.q(F)` or
  `Jabr.colperm(F)` gives the column permutation `q`; for KLU `q` is the BTF
  column permutation and `F.blkiq` holds the per-block inverse orders);
- QR/LQ/wide-QR factors: the column permutation `q` (`A[:, q] = Q R` or the
  wide LQ column order).

`colperm(F)` is the column permutation for every factor kind (equal to `perm`
for symmetric factorizations; `q` for LU/KLU/QR/LQ). For analysis plans
(`CholeskyAnalysis`, `LuAnalysis`, `KluAnalysis`, `QrAnalysis`), `perm`/
`colperm` return the stored permutation reused across refactorizations.
"""
perm(F::SimplicialFactor) = F.p
perm(F::AbstractSupernodal) = _p(F)
"""
    colperm(F) -> Vector{Int}

Column permutation of a factor or analysis plan (1-based `p[new] = old`). See
[`perm`](@ref) for the full conventions per factorization kind.
"""
colperm(F::AbstractNativeLinearAlgebra) = perm(F)
firstcol(F::AbstractSupernodal) = getfield(F, :firstcol)
lastcol(F::AbstractSupernodal) = getfield(F, :lastcol)

_firstcol(F::AbstractSupernodal) = getfield(F, :firstcol)::Vector{Int}
_lastcol(F::AbstractSupernodal) = getfield(F, :lastcol)::Vector{Int}
_extrows(F::AbstractSupernodal) = getfield(F, :extrows)::PackedRows{Vector{Int}}
_p(F::AbstractSupernodal) = getfield(F, :p)::Vector{Int}
_ip(F::AbstractSupernodal) = getfield(F, :ip)::Vector{Int}

Base.eltype(::AbstractNativeLinearAlgebra{T}) where {T} = T
Base.eltype(::Type{<:AbstractNativeLinearAlgebra{T}}) where {T} = T
Base.eltype(::LuFactor{T}) where {T} = T
Base.eltype(::KluFactor{T}) where {T} = T
Base.eltype(::QrFactor{T}) where {T} = T

# --- Packed-storage block accessors -----------------------------------------
#
# The four packed supernodal factor types (NgPeyton, Baspacho, Mtl5, Ldlt)
# share this contiguous layout; the accessors return zero-copy `reshape`d views
# into the flat buffers.

@inline _diagptr(F) = getfield(F, :diagptr)::Vector{Int}
@inline _offptr(F) = getfield(F, :offptr)::Vector{Int}

@inline function _diag_block(F, j::Int)
    w = getfield(F, :lastcol)[j] - getfield(F, :firstcol)[j] + 1
    ptr = getfield(F, :diagptr)
    return reshape(view(getfield(F, :diag), ptr[j]:(ptr[j + 1] - 1)), w, w)
end

@inline function _offdiag_block(F, j::Int)
    f = getfield(F, :firstcol)[j]
    l = getfield(F, :lastcol)[j]
    w = l - f + 1
    m = length(getfield(F, :extrows)[j])
    ptr = getfield(F, :offptr)
    return reshape(view(getfield(F, :offdiag), ptr[j]:(ptr[j + 1] - 1)), m, w)
end

# ---------------------------------------------------------------------------
# Shared supernodal setup
# ---------------------------------------------------------------------------

"""
    SupernodalSetup(firstcol, lastcol, extrows, parentsuper, childrensuper,
                    descendants, level_buckets)

Precomputed supernode geometry for the supernodal backends, including the
supernodal assembly-tree metadata needed for level-scheduled parallelism.
"""
struct SupernodalSetup
    firstcol::Vector{Int}
    lastcol::Vector{Int}
    extrows::PackedRows
    parentsuper::Vector{Int}
    childrensuper::PackedRows
    descendants::PackedRows
    level_buckets::PackedRows
end

# Level buckets (leaves = 1) from the direct-children lists only — O(ns), no
# transitive closure.
function _children_levels(ns::Int, childrensuper::PackedRows)
    level = ones(Int, ns)
    cptr = childrensuper.ptr
    cdata = childrensuper.data
    @inbounds for j in 1:ns
        lj = 1
        for q in cptr[j]:(cptr[j + 1] - 1)
            c = cdata[q]
            v = level[c] + 1
            v > lj && (lj = v)
        end
        level[j] = lj
    end
    maxlevel = ns == 0 ? 0 : maximum(level)
    level_buckets = [Int[] for _ in 1:maxlevel]
    @inbounds for j in 1:ns
        push!(level_buckets[level[j]], j)
    end
    return _pack_rows(level_buckets)
end

function _children_levels(ns::Int, childrensuper::AbstractVector{<:AbstractVector{Int}})
    level = ones(Int, ns)
    @inbounds for j in 1:ns
        lj = 1
        for c in childrensuper[j]
            v = level[c] + 1
            v > lj && (lj = v)
        end
        level[j] = lj
    end
    maxlevel = ns == 0 ? 0 : maximum(level)
    level_buckets = [Int[] for _ in 1:maxlevel]
    @inbounds for j in 1:ns
        push!(level_buckets[level[j]], j)
    end
    return _pack_rows(level_buckets)
end

# Sorted external rows (rows > `last`) of the supernode `first:last`, written
# into the reused scratch buffer (no per-supernode allocation).
function _external_rows_into!(
    scratch::Vector{Int}, Lp::Vector{Int}, Li::Vector{Int}, first::Int, last::Int
)
    empty!(scratch)
    @inbounds for c in first:last
        for q in Lp[c]:(Lp[c + 1] - 1)
            i = Li[q]
            i > last && push!(scratch, i)
        end
    end
    sort!(scratch)
    unique!(scratch)
    return scratch
end

# Flattened external rows for all supernodes, in a single contiguous buffer.
function _extrows_packed(sym::SymbolicFactor, firstcol::Vector{Int}, lastcol::Vector{Int})
    ns = length(firstcol)
    Lp = sym.Lp
    Li = sym.Li
    seen = zeros(Int, sym.n)
    stamp = 0
    scratch = Int[]
    sizehint!(scratch, 64)
    data = Int[]
    sizehint!(data, max(sym.n, min(length(Li), 8 * sym.n)))
    ptr = Vector{Int}(undef, ns + 1)
    ptr[1] = 1
    @inbounds for j in 1:ns
        stamp += 1
        empty!(scratch)
        last = lastcol[j]
        for c in firstcol[j]:last
            for q in Lp[c]:(Lp[c + 1] - 1)
                i = Li[q]
                if i > last && seen[i] != stamp
                    seen[i] = stamp
                    push!(scratch, i)
                end
            end
        end
        sort!(scratch)
        append!(data, scratch)
        ptr[j + 1] = length(data) + 1
    end
    return PackedRows(data, ptr)
end

# Common supernodal geometry: firstcol/lastcol, external rows, and the direct
# child/parent lists (all O(ns)). The (potentially huge) transitive descendant
# closure is built separately by `supernodal_setup` only for the backends that
# need it. The multifrontal backends pass the *fundamental* supernode boundaries
# (amalgamation is only valid for the left-/right-looking backends).
function children_setup(
    sym::SymbolicFactor,
    firstcol::Vector{Int}=sym.super_first,
    lastcol::Vector{Int}=sym.super_last,
    col2super::Vector{Int}=sym.col2super,
)
    use_super =
        firstcol === sym.super_first &&
        lastcol === sym.super_last &&
        col2super === sym.col2super
    use_fund =
        firstcol === sym.fund_first &&
        lastcol === sym.fund_last &&
        col2super === sym.fund_col2super
    if use_super || use_fund
        lock(sym.cache_lock)
        cached = use_super ? sym.setup_cache[] : sym.fund_setup_cache[]
        unlock(sym.cache_lock)
        cached === nothing || return cached::SupernodalSetup
    end
    ns = length(firstcol)
    extrows = _extrows_packed(sym, firstcol, lastcol)

    parentsuper = zeros(Int, ns)
    childcount = zeros(Int, ns)
    @inbounds for j in 1:ns
        pcol = sym.parent[lastcol[j]]
        if pcol != 0
            psup = col2super[pcol]
            parentsuper[j] = psup
            childcount[psup] += 1
        end
    end
    cptr = Vector{Int}(undef, ns + 1)
    cptr[1] = 1
    @inbounds for j in 1:ns
        cptr[j + 1] = cptr[j] + childcount[j]
    end
    cdata = Vector{Int}(undef, cptr[ns + 1] - 1)
    fillp = copy(cptr)
    @inbounds for j in 1:ns
        psup = parentsuper[j]
        if psup != 0
            cdata[fillp[psup]] = j
            fillp[psup] += 1
        end
    end
    childrensuper = PackedRows(cdata, cptr)
    level_buckets = _children_levels(ns, childrensuper)
    setup = SupernodalSetup(
        firstcol,
        lastcol,
        extrows,
        parentsuper,
        childrensuper,
        _pack_empty(ns),
        level_buckets,
    )
    if use_super || use_fund
        lock(sym.cache_lock)
        if use_super
            existing = sym.setup_cache[]
            if existing === nothing
                sym.setup_cache[] = setup
            else
                setup = existing::SupernodalSetup
            end
        else
            existing = sym.fund_setup_cache[]
            if existing === nothing
                sym.fund_setup_cache[] = setup
            else
                setup = existing::SupernodalSetup
            end
        end
        unlock(sym.cache_lock)
    end
    return setup
end

# Per-child extend-add index maps for the multifrontal backends.
#
# A child supernode's contribution block is indexed by the child's (sorted)
# external rows. In the extend-add these map into the parent's blocks: the
# leading rows (which the parent's column range owns) map directly to the
# parent's internal columns, and the trailing rows map to the parent's external
# rows. `cextpos[c]` holds, for each trailing row of child `c`, its 1-based
# position in the parent's extrows list — computed once by a single merge, so
# the extend-add needs no per-entry binary search (Davis, §4.9 "relative
# indices").
function _baspacho_extpos(setup::SupernodalSetup)
    ns = length(setup.firstcol)
    extrows = setup.extrows
    lastcol = setup.lastcol
    childrensuper = setup.childrensuper
    cextpos = [Int[] for _ in 1:ns]
    @inbounds for j in 1:ns
        E = extrows[j]
        isempty(E) && continue
        lj = lastcol[j]
        for c in childrensuper[j]
            Ec = extrows[c]
            mc = length(Ec)
            b = searchsortedlast(Ec, lj)
            b == mc && continue
            ext = Vector{Int}(undef, mc - b)
            idx = 1
            for ii in (b + 1):mc
                r = Ec[ii]
                while E[idx] != r
                    idx += 1
                end
                ext[ii - b] = idx
            end
            cextpos[c] = ext
        end
    end
    return _pack_rows(cextpos)
end

# Contributing-descendant setup for the left-looking supernodal backends.
#
# The left-looking update for supernode j only needs the descendant supernodes
# whose off-diagonal block actually overlaps j's columns — O(nnz(L)) of them in
# total — not the full transitive descendant closure (O(Σ|descendants|)). For
# each supernode d, its external rows are grouped by the ancestor supernode that
# owns them; `contrib[j]` holds the (d, a, b) triples such that
# `extrows[d][a:b]` are exactly the rows of d lying in j's column range.
const ContributingSetup = NamedTuple{
    (:firstcol, :lastcol, :extrows, :contrib, :level_buckets),
    Tuple{
        Vector{Int},
        Vector{Int},
        PackedRows{Vector{Int}},
        PackedRows{Vector{Int}},
        PackedRows{Vector{Int}},
    },
}

function contributing_setup(
    sym::SymbolicFactor,
    firstcol::Vector{Int}=sym.super_first,
    lastcol::Vector{Int}=sym.super_last,
    col2super::Vector{Int}=sym.col2super,
)
    use_super =
        firstcol === sym.super_first &&
        lastcol === sym.super_last &&
        col2super === sym.col2super
    use_fund =
        firstcol === sym.fund_first &&
        lastcol === sym.fund_last &&
        col2super === sym.fund_col2super
    if use_super || use_fund
        lock(sym.cache_lock)
        cached = use_super ? sym.contrib_cache[] : sym.fund_contrib_cache[]
        unlock(sym.cache_lock)
        cached === nothing || return cached::ContributingSetup
    end
    ns = length(firstcol)
    extrows = _extrows_packed(sym, firstcol, lastcol)

    # Flat (d, a, b) triplets stored as plain Ints (no boxed tuples): contrib[j]
    # holds `[d1, a1, b1, d2, a2, b2, ...]` for the descendants of supernode j.
    contrib = [Int[] for _ in 1:ns]
    @inbounds for d in 1:ns
        E = extrows[d]
        nE = length(E)
        nE == 0 && continue
        i = 1
        while i <= nE
            j = col2super[E[i]]
            i2 = i
            while i2 < nE && col2super[E[i2 + 1]] == j
                i2 += 1
            end
            push!(contrib[j], d, i, i2)
            i = i2 + 1
        end
    end
    contrib = _pack_rows(contrib)

    childrensuper = [Int[] for _ in 1:ns]
    for j in 1:ns
        pcol = sym.parent[lastcol[j]]
        if pcol != 0
            psup = col2super[pcol]
            push!(childrensuper[psup], j)
        end
    end
    level_buckets = _children_levels(ns, _pack_rows(childrensuper))
    setup = (
        firstcol=firstcol,
        lastcol=lastcol,
        extrows=extrows,
        contrib=contrib,
        level_buckets=level_buckets,
    )::ContributingSetup
    if use_super || use_fund
        lock(sym.cache_lock)
        if use_super
            existing = sym.contrib_cache[]
            if existing === nothing
                sym.contrib_cache[] = setup
            else
                setup = existing::ContributingSetup
            end
        else
            existing = sym.fund_contrib_cache[]
            if existing === nothing
                sym.fund_contrib_cache[] = setup
            else
                setup = existing::ContributingSetup
            end
        end
        unlock(sym.cache_lock)
    end
    return setup
end

# ---------------------------------------------------------------------------
# Packed supernodal buffers (allocation-free factorization)
# ---------------------------------------------------------------------------
#
# The backends preallocate the two flat buffers and write each supernode's dense
# blocks directly into zero-copy `reshape`d views, so there are no per-supernode
# heap allocations and no final packing pass (`build_factor`-style copy).

# Element type of the per-supernode contribution-block storage. For isbits `T`
# (all `BlasFloat`, `Dual`, …) the blocks are bump-allocated from the scratch arena’s
# task-local buffer (`UnsafeArray`), or a plain `Matrix` when the Mooncake
# registration (`src/mooncake.jl`) routes the traced path through the
# no-buffer fallback; for non-isbits `T` (e.g. `Rational{BigInt}`) scratch arena
# cannot be used and the blocks are always regular `Matrix`s.
_contrib_eltype(::Type{T}) where {T} = Union{Nothing,Matrix{T}}

# Concrete type of a scratch dense block (no `Nothing`; for use where a block is
# always present, e.g. QR contribution blocks).
_bump_matrix_type(::Type{T}) where {T} = Matrix{T}

# Allocate a zeroed `m×n` scratch block. A `buf` takes the scratch-arena fast path
# (isbits `T` only); `buf === nothing` selects the plain-`Matrix` fallback,
# which the Mooncake registration (`src/mooncake.jl`) uses to give the traced
# path traceable scratch (Mooncake cannot carry tangents through the scratch arena’s
# pointer-backed `UnsafeArray`).
mutable struct _SparseScratchArena
    slabs::Vector{Vector{UInt8}}
    active::Int
    offset::Int
end
const _SPARSE_SCRATCH_KEY = :jabr_sparse_scratch
function _sparse_scratch_arena()
    tls = task_local_storage()
    a = get(tls, _SPARSE_SCRATCH_KEY, nothing)
    if a === nothing
        a = _SparseScratchArena(Vector{Vector{UInt8}}(), 0, 0)
        tls[_SPARSE_SCRATCH_KEY] = a
    end
    return a::_SparseScratchArena
end
function _alloc_scratch!(
    arena::_SparseScratchArena, ::Type{T}, dims::Tuple{Vararg{Int}}
) where {T}
    len = prod(dims)
    len == 0 && return Array{T}(undef, dims)
    bytes = Base.checked_mul(len, sizeof(T))
    align = max(Base.datatype_alignment(T), 16)
    need = bytes + align
    if arena.active == 0 || arena.offset + need > length(arena.slabs[arena.active])
        cap = max(
            need,
            if length(arena.slabs) == 0
                max(65536, need)
            else
                min(max(length(arena.slabs[arena.active]) * 2, need), 64 * 1024 * 1024)
            end,
        )
        push!(arena.slabs, Vector{UInt8}(undef, cap))
        arena.active = length(arena.slabs)
        arena.offset = 0
    end
    base = UInt(pointer(arena.slabs[arena.active]))
    addr = base + UInt(arena.offset)
    aligned = (addr + UInt(align - 1)) & ~UInt(align - 1)
    arena.offset = Int(aligned - base) + bytes
    return unsafe_wrap(Array, Ptr{T}(aligned), dims)
end
@inline function _bump_matrix!(buf, ::Type{T}, m::Int, n::Int) where {T}
    if isbitstype(T) && buf isa _SparseScratchArena
        return fill!(_alloc_scratch!(buf, T, (m, n)), zero(T))
    end
    return fill!(Matrix{T}(undef, m, n), zero(T))
end
@inline function _wrap_bump_matrix(F, ::Type{T}, m::Int, n::Int) where {T}
    return F isa Matrix ? F : unsafe_wrap(Array, pointer(F), (m, n))::Matrix{T}
end
@inline function _bump_matrix_strided!(::Type{T}, m::Int, n::Int) where {T}
    F = _alloc_scratch!(_sparse_scratch_arena(), T, (m, n))
    return fill!(F, zero(T))
end
@inline function _bump_matrix_raw_strided!(::Type{T}, m::Int, n::Int) where {T}
    return _alloc_scratch!(_sparse_scratch_arena(), T, (m, n))
end
@inline function _bump_vector_raw_strided!(::Type{T}, len::Int) where {T}
    return _alloc_scratch!(_sparse_scratch_arena(), T, (len,))
end
@inline function _bump_matrix_raw!(buf, ::Type{T}, m::Int, n::Int) where {T}
    if isbitstype(T) && buf isa _SparseScratchArena
        return _alloc_scratch!(buf, T, (m, n))
    end
    return Matrix{T}(undef, m, n)
end
@inline function _scratch_buffer(use_bumper::Bool)
    return use_bumper ? _sparse_scratch_arena() : nothing
end
@inline _bump_matrix!(::Type{T}, m::Int, n::Int) where {T} =
    _bump_matrix!(_scratch_buffer(isbitstype(T)), T, m, n)
@inline _bump_matrix_raw!(::Type{T}, m::Int, n::Int) where {T} =
    _bump_matrix_raw!(_scratch_buffer(isbitstype(T)), T, m, n)
@inline function _release_bump_buffer!()
    arena = _sparse_scratch_arena()
    if !isempty(arena.slabs)
        best = arena.slabs[1]
        for s in arena.slabs
            length(s) > length(best) && (best = s)
        end
        arena.slabs = [best]
    end
    arena.active = isempty(arena.slabs) ? 0 : 1
    arena.offset = 0
    return nothing
end

function _supernodal_buffers(firstcol, lastcol, extrows, ::Type{T}) where {T}
    ns = length(firstcol)
    diagptr = zeros(Int, ns + 1)
    offptr = zeros(Int, ns + 1)
    diagptr[1] = 1
    offptr[1] = 1
    @inbounds for j in 1:ns
        w = lastcol[j] - firstcol[j] + 1
        diagptr[j + 1] = diagptr[j] + w * w
        offptr[j + 1] = offptr[j] + length(extrows[j]) * w
    end
    dbuf = fill!(Vector{T}(undef, diagptr[end] - 1), zero(T))
    obuf = fill!(Vector{T}(undef, offptr[end] - 1), zero(T))
    return dbuf, obuf, diagptr, offptr
end

@inline function _diag_view(dbuf, diagptr, firstcol, lastcol, j::Int)
    w = lastcol[j] - firstcol[j] + 1
    return reshape(view(dbuf, diagptr[j]:(diagptr[j + 1] - 1)), w, w)
end

@inline function _off_view(obuf, offptr, extrows, firstcol, lastcol, j::Int)
    m = length(extrows[j])
    w = lastcol[j] - firstcol[j] + 1
    return reshape(view(obuf, offptr[j]:(offptr[j + 1] - 1)), m, w)
end

# ---------------------------------------------------------------------------
# Dense block assembly from the (symmetric) sparse matrix (in place)
# ---------------------------------------------------------------------------

# Lower triangle (incl. diagonal) of the block A[f:l, f:l] written into `D`.
# `add = false` assigns (D assumed zeroed); `add = true` accumulates (D already
# holds prior contributions, e.g. the right-looking scatter). Each column is
# scanned once (rows sorted); only i >= c is touched.
function _diag_lower!(
    D::AbstractMatrix, Ap::SparseMatrixCSC, f::Int, l::Int, add::Bool=false
)
    w = l - f + 1
    @inbounds for jj in 1:w
        c = f + jj - 1
        for p in Ap.colptr[c]:(Ap.colptr[c + 1] - 1)
            i = Ap.rowval[p]
            i < c && continue
            i > l && break
            D[i - f + 1, jj] = add ? D[i - f + 1, jj] + Ap.nzval[p] : Ap.nzval[p]
        end
    end
    return D
end

# Off-diagonal block A[E, f:l] (rows E sorted, E > l) written into `D`, with the
# same assign/accumulate semantics as `_diag_lower!`.
function _offdiag_block!(
    D::AbstractMatrix,
    Ap::SparseMatrixCSC,
    E::AbstractVector{Int},
    f::Int,
    l::Int,
    add::Bool=false,
)
    w = l - f + 1
    m = length(E)
    m == 0 && return D
    @inbounds for jj in 1:w
        c = f + jj - 1
        idx = 1
        for p in Ap.colptr[c]:(Ap.colptr[c + 1] - 1)
            i = Ap.rowval[p]
            i <= l && continue
            i > E[m] && break
            while idx <= m && E[idx] < i
                idx += 1
            end
            if idx <= m && E[idx] == i
                v = Ap.nzval[p]
                D[idx, jj] = add ? D[idx, jj] + v : v
            end
        end
    end
    return D
end
