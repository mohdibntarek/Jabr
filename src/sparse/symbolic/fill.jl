# Total number of structural nonzeros in the Cholesky factor L of a symmetric
# pattern (including the diagonal), computed without materializing the filled
# pattern: the row-wise elimination-tree reach traversal of George & Heath
# (1980) / Davis (2006, §4.6). Each nonzero (k,j), j<k, of the symmetric matrix
# contributes the etree path from j up to k to row k of L; stamping makes each
# column counted once per row. O(nnz(A) + nnz(L)), no sorting or per-column
# allocations. Used by the fill-estimation/ordering heuristics that only need
# the total fill rather than the full symbolic structure.
function _sym_fill_count(A::SparseMatrixCSC)
    return _sym_fill_count_parent(A, etree(A))
end

function _sym_fill_count_parent(A::SparseMatrixCSC, parent::Vector{Int})
    n = A.n
    cp = A.colptr
    rv = A.rowval
    mark = zeros(Int, n)
    total = n
    @inbounds for k in 1:n
        for p in cp[k]:(cp[k + 1] - 1)
            j = rv[p]
            j < k || continue
            while j != 0 && j < k && mark[j] != k
                mark[j] = k
                total += 1
                j = parent[j]
            end
        end
    end
    return total
end

# Symbolic factorization, column counts, and supernode detection.

"""
    SymbolicFactor

Result of the symbolic phase.

Fields:
- `n`: order of the matrix.
- `parent`: elimination-tree parent array (0 = root).
- `post`: postordering of the elimination tree.
- `colcount`: number of nonzeros in each column of `L`.
- `Lp`, `Li`: CSC structure of `L` (lower triangle incl. diagonal, sorted rows).
- `super_first`, `super_last`: first/last column of each supernode.
- `col2super`: supernode index for each column.
"""
struct SymbolicFactor
    n::Int
    parent::Vector{Int}
    post::Vector{Int}
    colcount::Vector{Int}
    Lp::Vector{Int}
    Li::Vector{Int}
    super_first::Vector{Int}
    super_last::Vector{Int}
    col2super::Vector{Int}
    fund_first::Vector{Int}
    fund_last::Vector{Int}
    fund_col2super::Vector{Int}
    setup_cache::Base.RefValue{Any}
    fund_setup_cache::Base.RefValue{Any}
    simplicial_cache::Base.RefValue{Any}
    contrib_cache::Base.RefValue{Any}
    fund_contrib_cache::Base.RefValue{Any}
    contributing_cache::Base.RefValue{Any}
    blocked_setup_cache::Base.RefValue{Any}
    extpos_cache::Base.RefValue{Any}
    cache_lock::Base.Threads.SpinLock
end

"""
    symbolic(A; supernode_min = 16, relax = false, relax_fill = 0.5) -> SymbolicFactor

Symbolic phase: elimination tree, postordering, left-looking symbolic
factorization (giving the filled structure and column counts of `L`), and
supernode detection (Liu, Ng & Peyton, 1993).

`supernode_min > 0` amalgamates adjacent fundamental supernodes into blocks of
at least that width so the dense (BLAS-3) kernels amortize. Amalgamated
supernodes are treated as dense blocks (with explicit zero padding): this is
numerically identical but does extra FLOPs on the padding, so it is only
worthwhile for matrices whose fill is genuinely block-dense (e.g. FEM).

`relax = true` uses *relaxed* supernode detection (etree chains `parent[k] == k+1`
only, without the equal-column-count condition of the fundamental definition),
guarded by `relax_fill`: the chain is only extended while the merged block's
nonzeros stay ≥ `relax_fill` of its dense size. This can produce the larger dense
blocks that FEM/block matrices need, while `:auto` still selects the simplicial
backend for grids/bands (whose relaxed blocks fall below the fill threshold).
"""
function symbolic(
    A::SparseMatrixCSC; supernode_min::Int=16, relax::Bool=false, relax_fill::Real=0.5
)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("symbolic requires a square matrix"))
    A = _csc_form(A)
    tag = (supernode_min, relax, Float64(relax_fill))
    hit = _cache_get(_SYMBOLIC_CACHE, A, tag)
    hit !== nothing && return hit::SymbolicFactor
    val = _symbolic_uncached(
        A; supernode_min=supernode_min, relax=relax, relax_fill=relax_fill
    )
    _cache_put!(_SYMBOLIC_CACHE, A, tag, val)
    return val
end

function _symbolic_uncached(
    A::SparseMatrixCSC; supernode_min::Int=16, relax::Bool=false, relax_fill::Real=0.5
)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("symbolic requires a square matrix"))

    parent = etree(A)
    post = postorder(parent)

    # Linked child lists (head[node] / nextsib[child]), built in reverse column
    # order to preserve ascending child traversal without n per-node vectors.
    head = zeros(Int, n)
    nextsib = zeros(Int, n)
    @inbounds for c in n:-1:1
        p = parent[c]
        p == 0 && continue
        nextsib[c] = head[p]
        head[p] = c
    end

    Lp = zeros(Int, n + 1)
    Lp[1] = 1
    Li = Int[]
    # A small initial hint avoids the extra full fill-count pass. Capacity is
    # grown with a tracked schedule via `sizehint!`: extrapolate the final fill
    # from the average so far (with 1.5x headroom), but always grow by at least
    # 2x and cap each jump at 8x so a heavy early column cannot over-reserve.
    # This avoids the repeated full-buffer copies/GC of plain `resize!` growth
    # on high-fill patterns while staying close to the final factor size on
    # low-fill patterns.
    tri = (n * (n + 1)) ÷ 2
    lcap = max(n, min(2 * length(A.rowval), tri))
    sizehint!(Li, lcap)

    marked = zeros(Int, n)
    stack = Int[]
    bits = zeros(UInt64, (n + 63) >>> 6)
    nwords = length(bits)

    colptr = A.colptr
    rowval = A.rowval

    @inbounds for k in 1:n
        empty!(stack)
        marked[k] = k
        push!(stack, k)

        for p in colptr[k]:(colptr[k + 1] - 1)
            i = rowval[p]
            if i > k && marked[i] != k
                marked[i] = k
                push!(stack, i)
            end
        end

        c = head[k]
        while c != 0
            for q in Lp[c]:(Lp[c + 1] - 1)
                i = Li[q]
                if i > k && marked[i] != k
                    marked[i] = k
                    push!(stack, i)
                end
            end
            c = nextsib[c]
        end

        m = length(stack)
        old = length(Li)
        need = old + m
        if need > lcap
            est = ceil(Int, 1.5 * need * (n / k))
            lcap = min(tri, max(2 * lcap, need, min(est, 8 * lcap)))
            sizehint!(Li, lcap)
        end
        resize!(Li, need)
        if m <= 16
            sort!(stack)
            copyto!(Li, old + 1, stack, 1, m)
        else
            fill!(bits, zero(UInt64))
            for v in stack
                idx = v - 1
                bits[(idx >>> 6) + 1] |= (one(UInt64) << (idx & 63))
            end
            out = old
            for w in 1:nwords
                word = bits[w]
                while word != 0
                    tz = trailing_zeros(word)
                    r = ((w - 1) << 6) + tz + 1
                    if r <= n
                        out += 1
                        Li[out] = r
                    end
                    word &= word - 1
                end
            end
        end
        Lp[k + 1] = old + m + 1
    end

    colcount = [Lp[k + 1] - Lp[k] for k in 1:n]

    # Supernode detection: fundamental (Liu, Ng & Peyton, 1993) or relaxed
    # (etree chains only, guarded by the block's fill fraction).
    fund_first = Int[]
    fund_last = Int[]
    k = 1
    while k <= n
        push!(fund_first, k)
        l = k
        if relax
            blocksum = colcount[k]
            while l < n && parent[l] == l + 1
                blocksum += colcount[l + 1]
                w = l + 1 - k + 1
                blocksum >= relax_fill * w * (w + 1) / 2 || break
                l += 1
            end
        else
            while l < n && parent[l] == l + 1 && colcount[l] == colcount[l + 1] + 1
                l += 1
            end
        end
        push!(fund_last, l)
        k = l + 1
    end

    # Amalgamate adjacent fundamental supernodes to a minimum width. Only
    # merge when the next fundamental block is the etree parent of the current
    # one (Ashcraft & Grimes 1989; Liu, Ng & Peyton 1993): merging arbitrary
    # consecutive columns turns structurally unrelated blocks into dense
    # zero-padded supernodes (e.g. a diagonal matrix would get width-16 blocks).
    super_first = Int[]
    super_last = Int[]
    k = 1
    while k <= length(fund_first)
        push!(super_first, fund_first[k])
        l = fund_last[k]
        while l - super_first[end] + 1 < supernode_min &&
              k < length(fund_first) &&
              parent[l] == fund_first[k + 1]
            k += 1
            l = fund_last[k]
        end
        push!(super_last, l)
        k += 1
    end

    col2super = zeros(Int, n)
    for s in 1:length(super_first)
        for j in super_first[s]:super_last[s]
            col2super[j] = s
        end
    end

    fund_col2super = zeros(Int, n)
    for s in 1:length(fund_first)
        for j in fund_first[s]:fund_last[s]
            fund_col2super[j] = s
        end
    end

    return SymbolicFactor(
        n,
        parent,
        post,
        colcount,
        Lp,
        Li,
        super_first,
        super_last,
        col2super,
        fund_first,
        fund_last,
        fund_col2super,
        Ref{Any}(nothing),
        Ref{Any}(nothing),
        Ref{Any}(nothing),
        Ref{Any}(nothing),
        Ref{Any}(nothing),
        Ref{Any}(nothing),
        Ref{Any}(nothing),
        Ref{Any}(nothing),
        Base.Threads.SpinLock(),
    )
end
