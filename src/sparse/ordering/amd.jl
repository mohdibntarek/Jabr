# Approximate Minimum Degree (AMD) ordering.
#
# Clean-room implementation of the algorithm of Amestoy, Davis & Duff (1996),
# "An Approximate Minimum Degree Ordering Algorithm". No SuiteSparse/AMD.jl
# source is used; the implementation follows the published quotient-graph
# algorithm (also described in Davis, "Direct Methods for Sparse Linear
# Systems", Ch. 7) with element absorption, mass elimination, and approximate
# degree computation.
#
# Quotient graph (all "vertices" share index space 1..n):
#   elen[v] > 0   v is an element with elen[v] external nodes.
#   elen[v] == 0  v is a live supernode.
#   elen[v] < 0   v was absorbed into element pe[v].
#   pe[v]         start of v's adjacency list in `iw` (supernode/element), or
#                 the absorbing element (absorbed vertex).
#
# Supernodes may represent several original variables (via mass
# elimination); the original variables of each supernode are kept in a linked
# list (vhead/vnext) so the final permutation can be expanded.

"""
    amd(A; dense = 10.0, aggressive = true, variant = :faithful) -> perm

Compute a fill-reducing ordering of the symmetric structure of the square
matrix `A`: the pattern of `A + Aᵀ` (as SuiteSparse's `amd_order`), so a
matrix storing one triangle, or an unsymmetric pattern, is ordered as the
symmetric graph it represents.

# Keyword arguments
- `dense`: dense-row threshold. Rows with more than `max(dense·√n, 16)`
  off-diagonal entries are removed and placed last (set `dense < 0` to only
  remove completely dense rows).
- `aggressive`: enable aggressive absorption (element absorption and
  supervariable amalgamation) in the `:faithful` variant.
- `variant`: `:faithful` (port of the SuiteSparse AMD algorithm, the default),
  `:classic` (native quotient-graph minimum degree), or `:hybrid` (run both,
  plus the non-aggressive faithful variant, and return the ordering with the
  smallest estimated fill — ~3× more expensive than a single variant).
"""
function amd(
    A::SparseMatrixCSC;
    dense::Real=10.0,
    aggressive::Bool=true,
    variant::Symbol=:faithful,
    parallel=:none,
    degrees::Union{Nothing,Vector{Int}}=nothing,
)
    _resolve_serial(parallel, "the AMD ordering")
    # As `colamd`: a NaN threshold would silently disable dense-row removal.
    isnan(dense) && throw(ArgumentError("amd: dense must not be NaN"))
    size(A, 1) == size(A, 2) ||
        throw(DimensionMismatch("amd requires a square matrix; got $(size(A))"))
    A = _csc_form(A)
    # The quotient-graph elimination needs a symmetric adjacency structure.
    degrees === nothing && !_pattern_symmetric(A) && (A = _structural_sym(A))
    if degrees === nothing && variant in (:faithful, :classic, :hybrid)
        tag = (:amd, Float64(dense), aggressive, variant)
        hit = _cache_get(_AMD_CACHE, A, tag)
        hit !== nothing && return copy(hit::Vector{Int})
        val = _amd_uncached(
            A;
            dense=dense,
            aggressive=aggressive,
            variant=variant,
            parallel=parallel,
            degrees=degrees,
        )
        _cache_put!(_AMD_CACHE, A, tag, val)
        return val
    end
    return _amd_uncached(
        A;
        dense=dense,
        aggressive=aggressive,
        variant=variant,
        parallel=parallel,
        degrees=degrees,
    )
end

# Whether the (canonical, sorted-row) CSC pattern of the square `A` is
# structurally symmetric, in O(nnz): scanning the columns in order visits the
# transposed entries of each row in increasing column order, which must match
# that column's sorted rows one by one.
function _pattern_symmetric(A::SparseMatrixCSC)
    n = A.n
    cp = A.colptr
    rv = A.rowval
    nxt = cp[1:n]
    @inbounds for j in 1:n, p in cp[j]:(cp[j + 1] - 1)
        i = rv[p]
        q = nxt[i]
        (q < cp[i + 1] && rv[q] == j) || return false
        nxt[i] = q + 1
    end
    @inbounds for i in 1:n
        nxt[i] == cp[i + 1] || return false
    end
    return true
end

function _amd_uncached(
    A::SparseMatrixCSC;
    dense::Real=10.0,
    aggressive::Bool=true,
    variant::Symbol=:faithful,
    parallel=:none,
    degrees::Union{Nothing,Vector{Int}}=nothing,
)
    n = size(A, 1)
    colptr = A.colptr
    rowval = A.rowval

    alpha = Float64(dense)
    dthresh = alpha < 0 ? Float64(n - 2) : max(16.0, min(Float64(n), alpha * sqrt(n)))
    degcount = if degrees === nothing
        d = zeros(Int, n)
        marked0 = zeros(Int, n)
        @inbounds for i in 1:n
            cnt = 0
            for c in colptr[i]:(colptr[i + 1] - 1)
                j = rowval[c]
                if j != i && marked0[j] != i
                    marked0[j] = i
                    cnt += 1
                end
            end
            d[i] = cnt
        end
        d
    else
        length(degrees) == n || throw(DimensionMismatch("degrees must have length $n"))
        degrees
    end

    ndense = count(d -> d > dthresh, degcount)
    mapnew = Int[]
    if ndense == 0
        # Common case (no dense rows): order the original pattern directly and
        # return the core permutation without expansion/reindexing.
        m = n
        rcolptr = colptr
        rrowval = rowval
    else
        m, rcolptr, rrowval, mapnew = _amd_reduce(
            n, colptr, rowval, degcount, dthresh, ndense
        )
    end

    # ---- generate candidate permutations on the reduced matrix ----
    # Reduced off-diagonal degree (reused across all candidates): when no dense
    # rows were removed it equals `degcount`, avoiding a redundant O(nnz) pass.
    degred = ndense == 0 ? degcount : [countoff(m, rcolptr, rrowval, i) for i in 1:m]
    variant in (:faithful, :classic, :hybrid) ||
        throw(ArgumentError("unknown amd variant :$variant"))

    if variant == :hybrid
        # Three independent candidates (aggressive faithful, non-aggressive
        # faithful, classic); generate each and evaluate its fill (serially:
        # `_parfor` runs its body in order).
        enabled = false
        specs = ((:faithful, true), (:faithful, false), (:classic, aggressive))
        results = Vector{Tuple{Vector{Int},Int}}(undef, 3)
        mm = m
        rc = rcolptr
        rv = rrowval
        dg = degred
        dt = dthresh
        _parfor(1:3, enabled) do k
            kind, agg = specs[k]
            pc = if kind == :classic
                _amd_core(mm, rc, rv, agg)
            else
                _amd_faithful(mm, rc, rv, dg, dt, agg)
            end
            return results[k] = (pc, _fill_of(mm, rc, rv, pc))
        end
        p = results[1][1]
        bestfill = results[1][2]
        for k in 2:3
            if results[k][2] < bestfill
                bestfill = results[k][2]
                p = results[k][1]
            end
        end
    elseif variant == :faithful
        p = _amd_faithful(m, rcolptr, rrowval, degred, dthresh, aggressive)
    else  # :classic
        p = _amd_core(m, rcolptr, rrowval, aggressive)
    end

    ndense == 0 && return p

    # ---- expand to the full permutation (dense rows last) ----
    perm = Vector{Int}(undef, n)
    @inbounds for i in 1:m
        perm[i] = mapnew[p[i]]
    end
    dorder = sortperm(degcount; rev=true)
    pos = m + 1
    @inbounds for i in 1:n
        if degcount[dorder[i]] > dthresh
            perm[pos] = dorder[i]
            pos += 1
        end
    end
    return perm
end

# Remove dense rows (degree > dthresh) and return the reduced (m, colptr, rowval)
# plus the permutation `mapnew` that maps reduced indices back to originals. When
# there are no dense rows the originals are returned unchanged. Kept in a helper
# so `m`/`rcolptr`/`rrowval`/`mapnew` are bound once in `amd` (a second assignment
# would box them and turn every downstream index expression into runtime dispatch).
function _amd_reduce(n::Int, colptr, rowval, degcount, dthresh::Float64, ndense::Int)
    ndense == 0 && return (n, colptr, rowval, collect(1:n))
    mapnew = Vector{Int}(undef, n - ndense)
    mapold = zeros(Int, n)
    kk = 0
    @inbounds for i in 1:n
        if degcount[i] <= dthresh
            kk += 1
            mapnew[kk] = i
            mapold[i] = kk
        end
    end
    m = n - ndense
    I = Int[]
    J = Int[]
    V = Float64[]
    @inbounds for j in 1:n
        mapold[j] == 0 && continue
        for c in colptr[j]:(colptr[j + 1] - 1)
            i = rowval[c]
            mapold[i] == 0 && continue
            push!(I, mapold[i])
            push!(J, mapold[j])
            push!(V, 1.0)
        end
    end
    red = _csc_from_coo(m, m, I, J, V)
    return (m, red.colptr, red.rowval, mapnew)
end

function countoff(m::Int, colptr, rowval, i::Int)
    d = 0
    @inbounds for c in colptr[i]:(colptr[i + 1] - 1)
        j = rowval[c]
        j != i && (d += 1)
    end
    return d
end

function _fill_of(m::Int, colptr, rowval, p)
    ip = invperm(Vector{Int}(p))
    # Elimination tree of the permuted structure B = A[p,p], computed directly
    # from A's pattern without materializing/sorting B.
    parent = zeros(Int, m)
    ancestor = zeros(Int, m)
    colbuf = Int[]
    @inbounds for k in 1:m
        c = p[k]
        empty!(colbuf)
        for idx in colptr[c]:(colptr[c + 1] - 1)
            r = ip[rowval[idx]]
            r < k && push!(colbuf, r)
        end
        sort!(colbuf)
        for r in colbuf
            inext = r
            while ancestor[inext] != 0
                inext2 = ancestor[inext]
                ancestor[inext] = k
                inext = inext2
            end
            if inext != k
                parent[inext] = k
                ancestor[inext] = k
            end
        end
    end
    # Total fill = sum over rows k of the elimination-tree reach below k (the
    # same count as `_sym_fill_count`, iterating the unsorted permuted columns).
    mark = zeros(Int, m)
    total = m
    @inbounds for k in 1:m
        c = p[k]
        for idx in colptr[c]:(colptr[c + 1] - 1)
            j = ip[rowval[idx]]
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

function _amd_core(n::Int, colptr, rowval, aggressive::Bool)
    elen = zeros(Int, n)
    len = zeros(Int, n)
    degree = zeros(Int, n)
    pe = zeros(Int, n)
    mark = zeros(Int, n)
    mark3 = zeros(Int, n)
    reach = Vector{Int}(undef, n)
    stack = Int[]

    # variable lists for permutation expansion
    vhead = collect(1:n)
    vnext = zeros(Int, n)
    nv = ones(Int, n)

    head = zeros(Int, n + 1)
    next = zeros(Int, n)
    last = zeros(Int, n)

    iw = Int[]
    sizehint!(iw, 2 * (length(rowval) + n))

    # ---------------- initialization ----------------
    marked = zeros(Int, n)
    @inbounds for i in 1:n
        d = 0
        pe[i] = length(iw) + 1
        for c in colptr[i]:(colptr[i + 1] - 1)
            j = rowval[c]
            if j != i && marked[j] != i
                marked[j] = i
                d += 1
                push!(iw, j)
            end
        end
        len[i] = d
        degree[i] = d
        next[i] = head[d + 1]
        if head[d + 1] != 0
            last[head[d + 1]] = i
        end
        head[d + 1] = i
        last[i] = 0
    end

    perm = zeros(Int, n)
    k = 0
    nel = 0
    mindeg = 0
    stamp = 0
    stamp3 = 0

    # ---------------- main loop ----------------
    while nel < n
        # ---- select pivot p of minimum approximate degree ----
        # Degree lists are maintained exactly: every node in bucket `deg` has
        # `degree == deg` (each is unlinked before its degree changes and
        # re-inserted into its new bucket), so the first non-empty bucket at or
        # above `mindeg` holds the pivot.
        p = 0
        for deg in mindeg:n
            p = head[deg + 1]
            p == 0 || break
        end
        @assert p != 0 "amd: no pivot selected"
        mindeg = degree[p]
        _unlink_degree!(head, next, last, p, mindeg)
        nel += nv[p]

        # ---- compute the reach of p (worklist traversal with absorption) ----
        stamp += 1
        nreached = 0
        empty!(stack)
        pme = pe[p]
        plen = elen[p] > 0 ? elen[p] : len[p]
        @inbounds for idx in pme:(pme + plen - 1)
            e = iw[idx]
            while elen[e] < 0
                e = pe[e]
            end
            if e != 0 && e != p
                push!(stack, e)
            end
        end
        while !isempty(stack)
            e = pop!(stack)
            if elen[e] < 0
                continue
            elseif elen[e] > 0
                # element adjacent to p: absorb it and expand its members
                epe = pe[e]
                el = elen[e]
                elen[e] = -el
                pe[e] = p
                @inbounds for idx2 in epe:(epe + el - 1)
                    j = iw[idx2]
                    while elen[j] < 0
                        j = pe[j]
                    end
                    if j != 0 && j != p
                        push!(stack, j)
                    end
                end
            else
                # live supernode
                if e != p && mark[e] != stamp
                    mark[e] = stamp
                    nreached += 1
                    reach[nreached] = e
                end
            end
        end

        # ---- unlink reached nodes from their old buckets ----
        @inbounds for ir in 1:nreached
            q = reach[ir]
            _unlink_degree!(head, next, last, q, degree[q])
        end

        # ---- degree update, mass elimination ----
        degme = 0
        @inbounds for ir in 1:nreached
            degme += nv[reach[ir]]
        end
        @inbounds for ir in 1:nreached
            q = reach[ir]
            stamp3 += 1
            d = 0
            empty!(stack)
            qme = pe[q]
            qlen = len[q]
            @inbounds for idx in qme:(qme + qlen - 1)
                r = iw[idx]
                while elen[r] < 0
                    r = pe[r]
                end
                if r != 0 && r != p
                    push!(stack, r)
                end
            end
            while !isempty(stack)
                r = pop!(stack)
                if elen[r] > 0
                    # expand element r (recursively, via the worklist)
                    for idx2 in pe[r]:(pe[r] + elen[r] - 1)
                        j = iw[idx2]
                        while elen[j] < 0
                            j = pe[j]
                        end
                        if j != 0 && j != p
                            push!(stack, j)
                        end
                    end
                elseif mark[r] != stamp && mark3[r] != stamp3
                    mark3[r] = stamp3
                    d += 1
                end
            end
            # external degree upper bound (monotonically non-increasing)
            degree[q] = min(degree[q], d)
            if d == 0
                # mass elimination: absorb q into p
                nvi = nv[q]
                nv[p] += nvi
                _merge_vars!(vhead, vnext, p, q)
                degme -= nvi
                nel += nvi
                elen[q] = -1
                pe[q] = p
            end
        end

        # ---- restore: place in degree buckets with the final degree ----
        nleft = n - nel
        newmindeg = n
        @inbounds for ir in 1:nreached
            q = reach[ir]
            elen[q] == 0 || continue
            dg = degree[q] + degme - nv[q]
            dg = min(dg, nleft - nv[q])
            degree[q] = dg
            _insert_degree!(head, next, last, q, dg)
            newmindeg = min(newmindeg, dg)
        end
        mindeg = min(mindeg, newmindeg)

        # ---- emit p's variables as the next permutation entries ----
        # (after mass elimination, so p's variable list is complete)
        @inbounds for v in _vars(vhead, vnext, p)
            k += 1
            perm[k] = v
        end

        # ---- form the new element at p (external supernodes only) ----
        pe[p] = length(iw) + 1
        ne = 0
        @inbounds for ir in 1:nreached
            q = reach[ir]
            if elen[q] == 0
                push!(iw, q)
                ne += 1
            end
        end
        if ne == 0
            elen[p] = -1
            pe[p] = 0
        else
            elen[p] = ne
        end
    end

    return perm
end

# Iterate the original variables of supernode v (linked list).
function _vars(vhead, vnext, v)
    vs = Int[]
    x = vhead[v]
    while x != 0
        push!(vs, x)
        x = vnext[x]
    end
    return vs
end

# Merge the variable list of q into p.
function _merge_vars!(vhead, vnext, p, q)
    if vhead[q] == 0
        return nothing
    end
    if vhead[p] == 0
        vhead[p] = vhead[q]
    else
        x = vhead[p]
        while vnext[x] != 0
            x = vnext[x]
        end
        vnext[x] = vhead[q]
    end
    vhead[q] = 0
    return nothing
end

function _unlink_degree!(head, next, last, p, deg)
    l = last[p]
    nx = next[p]
    if nx != 0
        last[nx] = l
    end
    if l != 0
        next[l] = nx
    else
        head[deg + 1] = nx
    end
    return nothing
end

function _insert_degree!(head, next, last, q, deg)
    next[q] = head[deg + 1]
    if head[deg + 1] != 0
        last[head[deg + 1]] = q
    end
    head[deg + 1] = q
    last[q] = 0
    return nothing
end
