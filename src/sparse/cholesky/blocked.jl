# Blocked (FEM-aware) supernodal Cholesky.
#
# Sparse matrices arising from vector-valued finite-element problems (2D/3D
# linear elasticity, with 2/3 DOFs per node) are dense b×b-block structured:
# each node–node coupling is a full b×b block. The scalar backends ignore this
# structure, so their AMD ordering scatters the b DOFs of a node apart, the
# symbolic fill runs on b× the unknowns, and the fundamental supernodes come out
# width 1–2 (never aligned to b). This backend instead:
#
#   1. detects the block size b (block-completeness of the natural ordering),
#   2. compresses to the n/b × n/b node graph, runs AMD on it, and expands back,
#   3. runs the symbolic phase on the compressed graph (≈ b²× cheaper),
#   4. factors block-aligned supernodes (widths are multiples of b and fully
#      dense, so the BLAS-3 kernels amortize) with the multifrontal machinery.
#
# The multifrontal numeric phase is shared with `baspacho` (`_baspacho_supernode!`),
# which already uses a BLAS-3 gemm for the Schur complement and precomputed
# extend-add positions (no per-entry binary search), so the only new code here is
# the block detection / compression / supernode expansion.

struct BlockedFactor{T} <: AbstractSupernodal{T}
    n::Int
    firstcol::Vector{Int}
    lastcol::Vector{Int}
    extrows::PackedRows{Vector{Int}}
    diag::Vector{T}
    offdiag::Vector{T}
    diagptr::Vector{Int}
    offptr::Vector{Int}
    p::Vector{Int}
    ip::Vector{Int}
end

# ---------------------------------------------------------------------------
# Block-size detection
# ---------------------------------------------------------------------------

# Largest b ≤ maxb (dividing n) with dense diagonal b×b blocks *and* "atomic"
# off-diagonal blocks — the signature of a genuine vector-valued FEM problem with
# b DOFs per node (each node's self-stiffness block is dense, and nodes couple as
# whole blocks). The off-diagonal-density test rejects band/scalar matrices whose
# diagonal k×k sub-blocks are accidentally dense (a scalar grid's 2×2 "blocks"
# fill only ¼, vs 1.0 for 2D elasticity). `b = 1` means no block structure.
const _OFFDIAG_FILL_MIN = 0.5

function _detect_block_size(S::SparseMatrixCSC; maxb::Int=8)
    tag = (:blocksize, Int(maxb))
    hit = _cache_get(_BLOCK_SIZE_CACHE, S, tag)
    hit !== nothing && return hit::Int
    val = _detect_block_size_uncached(S; maxb=maxb)
    _cache_put!(_BLOCK_SIZE_CACHE, S, tag, val)
    return val
end

function _detect_block_size_uncached(S::SparseMatrixCSC; maxb::Int=8)
    n = S.n
    n == 0 && return 1
    for b in min(maxb, n):-1:2
        n % b == 0 || continue
        _diag_blocks_dense(S, b) || continue
        _offdiag_block_fill(S, b) >= _OFFDIAG_FILL_MIN || continue
        return b
    end
    return 1
end

# Every b×b diagonal block must contain all b² entries (dense self-coupling).
function _diag_blocks_dense(S::SparseMatrixCSC, b::Int)
    n = S.n
    nb = n ÷ b
    colptr = S.colptr
    rowval = S.rowval
    @inbounds for u in 1:nb
        r0 = (u - 1) * b + 1
        r1 = r0 + b - 1
        for j in r0:r1
            cnt = 0
            for p in colptr[j]:(colptr[j + 1] - 1)
                i = rowval[p]
                (r0 <= i <= r1) && (cnt += 1)
            end
            cnt == b || return false
        end
    end
    return true
end

# Block size for the `:blocked` path. The structural detector is authoritative
# for a detected regular vector grid: use exactly `dof` DOFs per node so the
# blocks are node-aligned and `_blocked_analyze` can apply the geometric
# nested-dissection node ordering. Without a grid this is the unconstrained
# `_detect_block_size` (largest dense-block multiple).
function _grid_block_size(S::SparseMatrixCSC; maxb::Int=8)
    tag = (:gridblocksize, Int(maxb))
    hit = _cache_get(_GRID_BLOCK_CACHE, S, tag)
    hit !== nothing && return hit::Int
    val = _grid_block_size_uncached(S; maxb=maxb)
    _cache_put!(_GRID_BLOCK_CACHE, S, tag, val)
    return val
end

function _grid_block_size_uncached(S::SparseMatrixCSC; maxb::Int=8)
    g = _detect_grid(S)
    (g !== nothing && g.dof > 1) && return g.dof
    return _detect_block_size(S; maxb=maxb)
end

# Block size for the `:auto` path: grid-aligned as above, but a banded matrix
# never uses the blocked backend.
function _auto_block_size(S::SparseMatrixCSC; maxb::Int=8)
    _is_banded(S) && return 1
    return _grid_block_size(S; maxb=maxb)
end

# Average fill fraction of the *present* off-diagonal b×b blocks (entries ÷ b²,
# averaged over blocks that have at least one stored entry). O(nnz), no
# allocation: a stamp array replaces the per-block Dict.
function _offdiag_block_fill(S::SparseMatrixCSC, b::Int)
    n = S.n
    nb = n ÷ b
    colptr = S.colptr
    rowval = S.rowval
    entries = 0
    capacity = 0
    cnt = zeros(Int, nb)
    stamp = zeros(Int, nb)
    touched = Int[]
    @inbounds for bj in 1:nb
        stampval = bj
        empty!(touched)
        for c in ((bj - 1) * b + 1):(bj * b)
            for p in colptr[c]:(colptr[c + 1] - 1)
                i = rowval[p]
                bi = (i - 1) ÷ b + 1
                bi == bj && continue
                if stamp[bi] != stampval
                    stamp[bi] = stampval
                    cnt[bi] = 0
                    push!(touched, bi)
                end
                cnt[bi] += 1
            end
        end
        for bi in touched
            entries += cnt[bi]
            capacity += b * b
        end
    end
    return capacity == 0 ? 0.0 : entries / capacity
end

# Average out-degree of the compressed node graph (number of neighbouring nodes
# per node). O(nnz), no allocation beyond the stamp array. Used as a cheap
# pre-filter: 3D meshes have node degree ≳ 11 (tet ~14, hex ~26), while 2D
# meshes (~6) and banded matrices (≲8) stay below the threshold, so the expensive
# node-level symbolic (the `_blocked_worthwhile` width check) is skipped for them.
const _BLOCK_MIN_AVG_DEGREE = 9.0

function _block_avg_degree(S::SparseMatrixCSC, b::Int)
    tag = (:blockavgdeg, Int(b))
    hit = _cache_get(_BLOCK_AVG_CACHE, S, tag)
    hit !== nothing && return hit::Float64
    val = _block_avg_degree_uncached(S, b)
    _cache_put!(_BLOCK_AVG_CACHE, S, tag, val)
    return val
end

function _block_avg_degree_uncached(S::SparseMatrixCSC, b::Int) # COV_EXCL_LINE
    n = S.n # COV_EXCL_LINE
    nb = n ÷ b # COV_EXCL_LINE
    colptr = S.colptr # COV_EXCL_LINE
    rowval = S.rowval # COV_EXCL_LINE
    seen = zeros(Int, nb) # COV_EXCL_LINE
    total = 0 # COV_EXCL_LINE
    stamp = 0 # COV_EXCL_LINE
    @inbounds for bj in 1:nb # COV_EXCL_LINE
        stamp += 1 # COV_EXCL_LINE
        for c in ((bj - 1) * b + 1):(bj * b) # COV_EXCL_LINE
            for p in colptr[c]:(colptr[c + 1] - 1) # COV_EXCL_LINE
                bi = (rowval[p] - 1) ÷ b + 1 # COV_EXCL_LINE
                bi == bj && continue # COV_EXCL_LINE
                seen[bi] == stamp && continue # COV_EXCL_LINE
                seen[bi] = stamp # COV_EXCL_LINE
                total += 1 # COV_EXCL_LINE
            end # COV_EXCL_LINE
        end # COV_EXCL_LINE
    end # COV_EXCL_LINE
    return total / nb # COV_EXCL_LINE
end

# ---------------------------------------------------------------------------
# Compression / ordering
# ---------------------------------------------------------------------------

# Full symmetric node-graph pattern: node (bi, bj) is present iff the b×b block
# of `S` is nonzero. `symbolic`/`etree` read the strictly-upper triangle, so the
# graph must store both triangles (the caller `S` is already full symmetric).
function _block_pattern(S::SparseMatrixCSC, b::Int)
    n = S.n
    nb = n ÷ b
    colptr = S.colptr
    rowval = S.rowval
    I = Int[]
    J = Int[]
    seen = zeros(Int, nb)
    touched = Int[]
    @inbounds for j in 1:nb
        empty!(touched)
        for c in ((j - 1) * b + 1):(j * b)
            for p in colptr[c]:(colptr[c + 1] - 1)
                i = rowval[p]
                bi = (i - 1) ÷ b + 1
                if seen[bi] != j
                    seen[bi] = j
                    push!(touched, bi)
                end
            end
        end
        for bi in touched
            push!(I, bi)
            push!(J, j)
        end
    end
    return SparseMatrixCSC(I, J, ones(length(I)), nb, nb)
end

# Expand a node permutation `pbn` (pbn[k] = node at position k) to a DOF
# permutation (p[(k-1)b+t] = (pbn[k]-1)b + t).
function _expand_block_perm(pbn::Vector{Int}, b::Int)
    nb = length(pbn)
    p = zeros(Int, nb * b)
    @inbounds for k in 1:nb
        u = pbn[k]
        base = (k - 1) * b
        for s in 1:b
            p[base + s] = (u - 1) * b + s
        end
    end
    return p
end

# Extract the node-level permutation from a block-aligned DOF permutation
# `p[new] = old` (length n): each block of `b` consecutive DOFs must map to a
# whole node block preserving the intra-block DOF order. Throws a clear
# `ArgumentError` when the custom ordering mixes DOFs across blocks, since the
# blocked FEM backend can only factor block-aligned supernodes.
function _block_node_perm(p_dof::Vector{Int}, b::Int)
    n = length(p_dof)
    n % b == 0 || throw(
        ArgumentError(
            "method = :blocked requires n to be divisible by the block size b=$b"
        ),
    )
    nb = n ÷ b
    pbn = Vector{Int}(undef, nb)
    seen = falses(nb)
    @inbounds for k in 1:nb
        old0 = p_dof[(k - 1) * b + 1]
        ((old0 - 1) % b == 0) || throw(
            ArgumentError(
                "method = :blocked requires a block-aligned permutation: entry $((k - 1) * b + 1) = $old0 is not the first DOF of a b=$b block",
            ),
        )
        u = (old0 - 1) ÷ b + 1
        (1 <= u <= nb && !seen[u]) || throw(
            ArgumentError(
                "method = :blocked requires a block-aligned permutation of the $nb node blocks",
            ),
        )
        seen[u] = true
        for t in 1:b
            p_dof[(k - 1) * b + t] == (u - 1) * b + t || throw(
                ArgumentError(
                    "method = :blocked requires each node's $b DOFs to stay contiguous and in increasing order; block $k is not block-aligned",
                ),
            )
        end
        pbn[k] = u
    end
    return pbn
end

# DOF-level external rows of each fundamental node supernode (each external node
# expands to b consecutive DOF rows).
function _blocked_extrows_packed(symn::SymbolicFactor, b::Int)
    ns = length(symn.fund_first)
    Lp = symn.Lp
    Li = symn.Li
    scratch = Int[]
    lens = zeros(Int, ns)
    @inbounds for j in 1:ns
        _external_rows_into!(scratch, Lp, Li, symn.fund_first[j], symn.fund_last[j])
        lens[j] = length(scratch) * b
    end
    ptr = zeros(Int, ns + 1)
    ptr[1] = 1
    @inbounds for j in 1:ns
        ptr[j + 1] = ptr[j] + lens[j]
    end
    data = Vector{Int}(undef, ptr[ns + 1] - 1)
    @inbounds for j in 1:ns
        _external_rows_into!(scratch, Lp, Li, symn.fund_first[j], symn.fund_last[j])
        off = ptr[j]
        for (t, e) in enumerate(scratch)
            for s in 1:b
                data[off + (t - 1) * b + s - 1] = (e - 1) * b + s
            end
        end
    end
    return PackedRows(data, ptr)
end

# DOF-level supernodal setup from the node-level symbolic factor: block-aligned
# first/last columns (fundamental node supernodes expanded by b), DOF external
# rows, and the (identical) supernodal assembly tree.
function _blocked_setup(symn::SymbolicFactor, b::Int)
    cached = symn.blocked_setup_cache[]
    if cached !== nothing
        cb, csetup = cached
        cb == b && return csetup::SupernodalSetup
    end
    ns = length(symn.fund_first)
    firstcol = [(symn.fund_first[k] - 1) * b + 1 for k in 1:ns]
    lastcol = [symn.fund_last[k] * b for k in 1:ns]
    extrows = _blocked_extrows_packed(symn, b)

    col2super = symn.fund_col2super
    parentsuper = zeros(Int, ns)
    childrensuper = [Int[] for _ in 1:ns]
    @inbounds for k in 1:ns
        pnode = symn.parent[symn.fund_last[k]]
        if pnode != 0
            psup = col2super[pnode]
            parentsuper[k] = psup
            push!(childrensuper[psup], k)
        end
    end
    childrensuper = _pack_rows(childrensuper)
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
    symn.blocked_setup_cache[] = (b, setup)
    return setup
end

# ---------------------------------------------------------------------------
# Numeric factorization
# ---------------------------------------------------------------------------

# Precomputed block analysis: the block-ordered matrix `Ap`, the node-level
# symbolic factor `symn`, and the DOF permutation `p` (Ap ≈ A[p, p]).
struct BlockedAnalysis{T}
    Ap::SparseMatrixCSC{T}
    symn::SymbolicFactor
    p::Vector{Int}
    b::Int
end

function _blocked_analyze(S::SparseMatrixCSC, b::Int; perm=nothing, ordering::Symbol=:auto)
    if perm === nothing
        tag = (:blocked_analyze, b, ordering)
        hit = _cache_get(_BLOCKED_ANALYSIS_CACHE, S, tag)
        if hit !== nothing
            cached = hit::Tuple{Vector{Int},SymbolicFactor}
            p = cached[1]
            ip = invperm(p)
            Ap = _permute_sym_cached(S, p, ip)
            return BlockedAnalysis(Ap, cached[2], p, b)
        end
        an = _blocked_analyze_uncached(S, b; ordering=ordering)
        _cache_put!(_BLOCKED_ANALYSIS_CACHE, S, tag, (an.p, an.symn))
        return an
    end
    return _blocked_analyze_uncached(S, b; perm=perm)
end

function _blocked_analyze_uncached(
    S::SparseMatrixCSC, b::Int; perm=nothing, ordering::Symbol=:auto
)
    G = _block_pattern(S, b)
    if perm !== nothing
        # Explicit custom ordering: honor it exactly when it is block-aligned
        # (one whole node block per b DOFs, intra-block DOF order preserved).
        p = _validate_perm(perm, size(S, 1), "perm")::Vector{Int}
        pbn = _block_node_perm(p, b)::Vector{Int}
    else
        pbn = _blocked_node_order(S, G, b, ordering)
        p = _expand_block_perm(pbn, b)
    end
    Ap = _permute_sym_cached(S, p, invperm(p))
    Gp = _permute_sym_cached(G, pbn, invperm(pbn))
    # Relaxed supernode amalgamation (Ashcraft & Grimes 1989): merge dense
    # etree-chain blocks once the block fill fraction is >= 0.5. This gives the
    # blocked backend wide BLAS-3 fronts on FEM node graphs while keeping the
    # symbolic expansion on the compressed (n/b) graph.
    symn = symbolic(Gp; supernode_min=32, relax=true, relax_fill=0.5)
    return BlockedAnalysis(Ap, symn, p, b)
end

# Ordering of the node graph `G` (`b` DOFs per node) for the `ordering` symbol
# of `cholesky`. Under `:auto`, vector-valued grids (3D elasticity, …) get the
# geometric nested-dissection ordering of the *node* graph when the pattern is
# a detected regular grid with exactly `b` DOFs per node; it is O(nodes) and
# gives markedly less fill than node-level AMD on 3D elasticity. Non-grid block
# patterns, and an explicit `:amd`, use AMD.
function _blocked_node_order(
    S::SparseMatrixCSC, G::SparseMatrixCSC, b::Int, ordering::Symbol
)
    ordering === :natural && return collect(1:(G.n))
    ordering === :amd && return amd(G)
    (ordering === :nd || ordering === :nested_dissection) && return nested_dissection(G)
    g = _detect_grid(S)
    grid = g !== nothing && g.dof == b
    if ordering === :geo || ordering === :geometric_nested_dissection
        grid || throw(
            ArgumentError(
                "ordering = :$ordering with method = :blocked requires a detected " *
                "regular grid with $b unknowns per node",
            ),
        )
        return geometric_nested_dissection(g.nx, g.ny, g.nz, 1)
    end
    ordering === :auto ||
        throw(ArgumentError("unknown ordering :$ordering for method = :blocked"))
    return grid ? geometric_nested_dissection(g.nx, g.ny, g.nz, 1) : amd(G)
end

# Is the blocked backend worthwhile? The block-aligned dense supernodes only
# amortize their BLAS-3 kernels when the factor has wide supernodes (3D-like
# fill). Mirrors the scalar `_auto_method` width heuristic, applied at the node
# level: 3D elasticity supernodes span ≳ n_nodes/8 at small size, but the
# fraction shrinks with n (the front grows as O(n²) vs O(n³) nodes), so an
# absolute-width fallback (≥200 nodes) keeps large 3D elasticity on the blocked
# backend while 2D elasticity (≤~190 nodes) stays narrow.
function _blocked_worthwhile(symn::SymbolicFactor) # COV_EXCL_LINE
    nn = symn.n # COV_EXCL_LINE
    nn == 0 && return false # COV_EXCL_LINE
    w = symn.fund_last .- symn.fund_first .+ 1 # COV_EXCL_LINE
    maxsup = maximum(w) # COV_EXCL_LINE
    return maxsup * 8 >= nn || maxsup >= 200 # COV_EXCL_LINE
end

function blocked_cholesky(
    S::SparseMatrixCSC,
    b::Int;
    check::Bool=true,
    enabled::Bool=false,
    blas::Symbol=:auto,
    perm=nothing,
    ordering::Symbol=:auto,
)
    return blocked_cholesky(
        _blocked_analyze(S, b; perm=perm, ordering=ordering);
        check=check,
        enabled=enabled,
        blas=blas,
    )
end

function blocked_cholesky(
    an::BlockedAnalysis; check::Bool=true, enabled::Bool=false, blas::Symbol=:auto
)
    Ap = an.Ap
    b = an.b
    n = Ap.n
    T = eltype(Ap)
    symn = an.symn

    setup = _blocked_setup(symn, b)
    firstcol = setup.firstcol
    lastcol = setup.lastcol
    extrows = setup.extrows
    childrensuper = setup.childrensuper
    level_buckets = setup.level_buckets
    cextpos = _baspacho_extpos_cached(setup, symn)
    ns = length(firstcol)

    dbuf, obuf, diagptr, offptr = _supernodal_buffers(firstcol, lastcol, extrows, T)
    contrib = Vector{_contrib_eltype(T)}(nothing, ns)

    # The native blocked entry point keeps its inner kernels serial from the
    # C API (`min_elems = maxInt`): level dispatch overhead dominates here, so
    # use the serial fast path regardless of `parallel`.
    use_threads = false

    # No `try/finally` (it would block Mooncake from compiling a rule through the
    # factorization, see `_with_single_blas`): the Bumper scratch is released on
    # the normal path. An unexpected exception leaves the task-local buffer
    # un-reset; the next factorization call reuses and resets it.
    _with_blas(_super_blas_single(blas)) do
        for lev in 1:length(level_buckets)
            _parfor(level_buckets[lev], use_threads) do j
                return _baspacho_supernode!(
                    CholStyle(),
                    j,
                    Ap,
                    firstcol,
                    lastcol,
                    extrows,
                    childrensuper,
                    cextpos,
                    dbuf,
                    obuf,
                    diagptr,
                    offptr,
                    contrib,
                    check,
                    true,
                )
            end
        end
    end
    _release_bump_buffer!()

    pp = Vector{Int}(an.p)
    return BlockedFactor{T}(
        n,
        Vector{Int}(firstcol),
        Vector{Int}(lastcol),
        extrows,
        dbuf,
        obuf,
        diagptr,
        offptr,
        pp,
        invperm(pp),
    )
end
