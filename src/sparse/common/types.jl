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
Base.eltype(::Type{<:LuFactor{T}}) where {T} = T
Base.eltype(::Type{<:KluFactor{T}}) where {T} = T
Base.eltype(::Type{<:QrFactor{T}}) where {T} = T

"""
    Jabr.FailedSparseFactor{T}

What a sparse `cholesky`, `ldlt` or `lu` returns with `check = false` when the
factorization fails (as `LinearAlgebra`'s factors with `issuccess(F) == false`).
`Jabr.issuccess(F)` is `false` and `F.info` is the failing pivot; every other
use (`F \\ b`, `Jabr.ldiv!`, `det`, `Matrix(F)`, the factor properties, ...)
throws the recorded `Jabr.PosDefException`/`Jabr.SingularException`.
"""
struct FailedSparseFactor{T}
    n::Int
    exception::Union{PosDefException,SingularException}
end

# Lazy adjoint / transpose of a factor: `F'` and `transpose(F)`. `F \ b` with
# these wrappers solves `Aᴴ x = b` / `Aᵀ x = b` from the stored factors of `A`
# (sparse LU and KLU; the LQ adjoint is a least-squares solve, see `lq`).
struct SparseAdjointFactor{T,F}
    parent::F
end
struct SparseTransposeFactor{T,F}
    parent::F
end
SparseAdjointFactor(F) = SparseAdjointFactor{eltype(F),typeof(F)}(F)
SparseTransposeFactor(F) = SparseTransposeFactor{eltype(F),typeof(F)}(F)
const _SparseAdjOrTrans{T,F} = Union{SparseAdjointFactor{T,F},SparseTransposeFactor{T,F}}
Base.parent(A::_SparseAdjOrTrans) = A.parent
Base.eltype(::Type{<:_SparseAdjOrTrans{T}}) where {T} = T
Base.size(A::_SparseAdjOrTrans) = reverse(size(A.parent))
function Base.size(A::_SparseAdjOrTrans, d::Integer)
    return d <= 2 ? size(A.parent, 3 - d) : 1
end
Base.adjoint(A::SparseAdjointFactor) = A.parent
Base.transpose(A::SparseTransposeFactor) = A.parent
# Mixed compositions: for a real factor conjugation is the identity, so
# `transpose(F')` and `(transpose(F))'` are `F`. A complex one would be the
# conjugated factor `conj(F)`, which has no representation: throw, pointing to
# the equivalent solve.
Base.transpose(A::SparseAdjointFactor{<:Real}) = A.parent
Base.adjoint(A::SparseTransposeFactor{<:Real}) = A.parent
function Base.transpose(A::SparseAdjointFactor)
    return _throw_conj_factor("transpose(F')")
end
function Base.adjoint(A::SparseTransposeFactor)
    return _throw_conj_factor("transpose(F)'")
end
function _throw_conj_factor(what::String)
    return throw(
        ArgumentError(
            "$what of a complex factor is the conjugated factor conj(F), which is not " *
            "supported; solve conj(A) x = b as conj.(F \\ conj.(b)) instead",
        ),
    )
end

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

struct SupernodalSetup
    firstcol::Vector{Int}
    lastcol::Vector{Int}
    extrows::PackedRows{Vector{Int}}
    parentsuper::Vector{Int}
    childrensuper::PackedRows{Vector{Int}}
    descendants::PackedRows{Vector{Int}}
    level_buckets::PackedRows{Vector{Int}}
    widest_level::Int
    max_front_work::Float64
end

# Gate metrics cached once per symbolic setup: widest level bucket and the
# largest single-front work `w^3 + m·w^2 + m^2·w` (same proxy as the native
# multifrontal ThreadGate).
function _supernodal_parallel_metrics(firstcol, lastcol, extrows, level_buckets)
    ns = length(firstcol)
    maxfw = 0.0
    @inbounds for j in 1:ns
        w = lastcol[j] - firstcol[j] + 1
        m = length(extrows[j])
        wf = Float64(w)
        mf = Float64(m)
        fw = wf * wf * wf + mf * wf * wf + mf * mf * wf
        fw > maxfw && (maxfw = fw)
    end
    widest = 0
    maxlev = length(level_buckets)
    @inbounds for lev in 1:maxlev
        l = length(level_buckets[lev])
        l > widest && (widest = l)
    end
    return widest, maxfw
end

# Thread gate for the multifrontal / blocked supernodal backends, mirroring
# the native `ThreadGate` defaults: enough concurrent fronts and per-front
# work; Cholesky keeps very large supernode trees serial because the shared
# front workspace serializes them. Disabled below the gate so small/medium
# factorizations execute the untouched serial path.
const _MF_MIN_LEVEL_WIDTH = 100
const _MF_MIN_FRONT_WORK = 4_000_000.0
const _MF_MAX_CHOL_SUPERNODES = 16_384

@inline function _mf_thread_gate(setup::SupernodalSetup, enabled::Bool, is_chol::Bool)
    enabled || return false
    Threads.nthreads() > 1 || return false
    setup.widest_level >= _MF_MIN_LEVEL_WIDTH || return false
    setup.max_front_work >= _MF_MIN_FRONT_WORK || return false
    if is_chol && length(setup.firstcol) > _MF_MAX_CHOL_SUPERNODES
        return false
    end
    return true
end

# Level buckets (leaves = 1) from the direct-children lists only — O(ns), no
# transitive closure.
function _children_levels(ns::Int, childrensuper::PackedRows{Vector{Int}})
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
    use_cache =
        firstcol === sym.super_first &&
        lastcol === sym.super_last &&
        col2super === sym.col2super
    use_fund_cache =
        firstcol === sym.fund_first &&
        lastcol === sym.fund_last &&
        col2super === sym.fund_col2super
    if use_cache
        cached = sym.setup_cache[]
        cached === nothing || return cached::SupernodalSetup
    elseif use_fund_cache
        cached = sym.fund_setup_cache[]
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
    widest_level, max_front_work = _supernodal_parallel_metrics(
        firstcol, lastcol, extrows, level_buckets
    )
    setup = SupernodalSetup(
        firstcol,
        lastcol,
        extrows,
        parentsuper,
        childrensuper,
        _pack_empty(ns),
        level_buckets,
        widest_level,
        max_front_work,
    )
    use_cache && (sym.setup_cache[] = setup)
    use_fund_cache && (sym.fund_setup_cache[] = setup)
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
function _baspacho_extpos_cached(setup::SupernodalSetup, sym::SymbolicFactor)
    cached = sym.extpos_cache[]
    if cached !== nothing
        csetup, cval = cached
        csetup === setup && return cval::PackedRows{Vector{Int}}
    end
    val = _baspacho_extpos(setup)::PackedRows{Vector{Int}}
    sym.extpos_cache[] = (setup, val)
    return val
end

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
struct ContributingSetup
    firstcol::Vector{Int}
    lastcol::Vector{Int}
    extrows::PackedRows{Vector{Int}}
    contrib::PackedRows{Vector{Int}}
    plan::PackedRows{Vector{Int}}
    level_buckets::PackedRows{Vector{Int}}
    # Cached parallel work gate metrics: estimated multiply-adds per level
    # (same supernodeWork proxy as the native level-scheduled backend) and the
    # sum over multi-panel levels (the only levels threading can split).
    level_work::Vector{Float64}
    parallel_work::Float64
end

function contributing_setup(
    sym::SymbolicFactor,
    firstcol::Vector{Int}=sym.super_first,
    lastcol::Vector{Int}=sym.super_last,
    col2super::Vector{Int}=sym.col2super,
)
    cached = sym.contributing_cache[]
    if cached !== nothing
        cfirst, clast, ccol2super, cresult = cached
        if cfirst === firstcol && clast === lastcol && ccol2super === col2super
            return cresult::ContributingSetup
        end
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

    # Precompute per-triple geometry used by the left-looking updates:
    #   [d, a, b, pos_first, len, p_off, p_end, flags]
    # flags bit0 = cols_contig, bit1 = rows_contig; p_off == 0 means no
    # off-diagonal part (b == length(extrows[d])).
    plan_rows = [Int[] for _ in 1:ns]
    @inbounds for j in 1:ns
        cj = contrib[j]
        isempty(cj) && continue
        f = firstcol[j]
        E = extrows[j]
        m = length(E)
        pj = plan_rows[j]
        sizehint!(pj, (length(cj) ÷ 3) * 8)
        for q in 1:3:length(cj)
            d = cj[q]
            a = cj[q + 1]
            b = cj[q + 2]
            Ed = extrows[d]
            len = b - a + 1
            pos_first = Ed[a] - f + 1
            pos_last = Ed[b] - f + 1
            cols_contig = (len == pos_last - pos_first + 1) ? 1 : 0
            p_off = 0
            p_end = 0
            rows_contig = 0
            if b < length(Ed)
                p_off = searchsortedfirst(E, Ed[b + 1])
                p_end = searchsortedfirst(E, Ed[length(Ed)])
                if p_off <= m &&
                    E[p_off] == Ed[b + 1] &&
                    p_end <= m &&
                    E[p_end] == Ed[length(Ed)] &&
                    p_end - p_off + 1 == length(Ed) - b
                    rows_contig = 1
                end
            end
            push!(
                pj, d, a, b, pos_first, len, p_off, p_end, cols_contig | (rows_contig << 1)
            )
        end
    end
    plan = _pack_rows(plan_rows)

    childrensuper = [Int[] for _ in 1:ns]
    for j in 1:ns
        pcol = sym.parent[lastcol[j]]
        if pcol != 0
            psup = col2super[pcol]
            push!(childrensuper[psup], j)
        end
    end
    level_buckets = _children_levels(ns, _pack_rows(childrensuper))

    # Level-parallel work gate metadata (computed once per symbolic setup).
    super_work = Vector{Float64}(undef, ns)
    @inbounds for j in 1:ns
        f = firstcol[j]
        l = lastcol[j]
        w = l - f + 1
        m = length(extrows[j])
        wf = Float64(w)
        wk = wf * wf * wf / 6.0 + Float64(m) * wf * wf / 2.0
        pj = plan_rows[j]
        q = 1
        while q <= length(pj)
            d = pj[q]
            a = pj[q + 1]
            b = pj[q + 2]
            len = Float64(pj[q + 4])
            md = length(extrows[d])
            wd = Float64(lastcol[d] - firstcol[d] + 1)
            wk += len * len * wd
            b < md && (wk += Float64(md - b) * len * wd)
            q += 8
        end
        super_work[j] = wk
    end
    level_work = zeros(Float64, length(level_buckets))
    parallel_work = 0.0
    @inbounds for lev in 1:length(level_buckets)
        buckets = level_buckets[lev]
        if length(buckets) >= 2
            acc = 0.0
            for j in buckets
                acc += super_work[j]
            end
            level_work[lev] = acc
            parallel_work += acc
        end
    end
    result = ContributingSetup(
        firstcol, lastcol, extrows, contrib, plan, level_buckets, level_work, parallel_work
    )
    sym.contributing_cache[] = (firstcol, lastcol, col2super, result)
    return result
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
    arena::_SparseScratchArena, ::Type{T}, dims::NTuple{N,Int}
) where {T,N}
    len = prod(dims)
    # The arena is raw bytes the GC does not scan: boxed (non-isbits) scalars
    # such as `BigFloat` stored there would be collected while still in use
    # (use-after-free), so they always get a regular, GC-tracked array.
    (len == 0 || !isbitstype(T)) && return Array{T}(undef, dims)::Array{T,N}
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
    return unsafe_wrap(Array, Ptr{T}(aligned), dims)::Array{T,N}
end
@inline function _bump_matrix!(buf, ::Type{T}, m::Int, n::Int) where {T}
    if isbitstype(T) && buf isa _SparseScratchArena
        return fill!(_alloc_scratch!(buf, T, (m, n)), zero(T))::Matrix{T}
    end
    return fill!(Matrix{T}(undef, m, n), zero(T))
end
@inline function _wrap_bump_matrix(F, ::Type{T}, m::Int, n::Int) where {T}
    return F isa Matrix ? F : unsafe_wrap(Array, pointer(F), (m, n))::Matrix{T}
end
@inline function _bump_matrix_strided!(::Type{T}, m::Int, n::Int) where {T}
    F = _alloc_scratch!(_sparse_scratch_arena(), T, (m, n))
    return fill!(F, zero(T))::Matrix{T}
end
@inline function _bump_matrix_strided!(
    buf::_SparseScratchArena, ::Type{T}, m::Int, n::Int
) where {T}
    return fill!(_alloc_scratch!(buf, T, (m, n)), zero(T))::Matrix{T}
end
@inline function _bump_matrix_raw_strided!(::Type{T}, m::Int, n::Int) where {T}
    return _alloc_scratch!(_sparse_scratch_arena(), T, (m, n))::Matrix{T}
end
@inline function _bump_vector_raw_strided!(::Type{T}, len::Int) where {T}
    return _alloc_scratch!(_sparse_scratch_arena(), T, (len,))::Vector{T}
end
@inline function _bump_matrix_raw!(buf, ::Type{T}, m::Int, n::Int) where {T}
    if isbitstype(T) && buf isa _SparseScratchArena
        return _alloc_scratch!(buf, T, (m, n))::Matrix{T}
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
