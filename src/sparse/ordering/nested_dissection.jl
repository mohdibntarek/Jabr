# Nested dissection ordering.
#
# Recursive graph bisection: a vertex separator is found with a BFS level
# structure from a pseudo-peripheral vertex, the two sides are ordered first
# (recursively), and the separator is placed last. This is the classical
# geometric-nested-dissection heuristic (George, 1973; Lipton, Rose & Tarjan,
# 1979) adapted to an arbitrary graph via level-structure separators. On 2D/3D
# meshes it asymptotically minimizes fill.

const ND_MIN = 32   # below this size, order a component directly

# Reusable scratch for recursive BFS/separator construction (avoids allocating
# global-size masks/Dicts per recursion level).
mutable struct _NDWorkspace
    inmark::Vector{Int}
    dmark::Vector{Int}
    dist::Vector{Int}
    queue::Vector{Int}
    cmark::Vector{Int}
    stamp::Int
end

function _NDWorkspace(n::Int)
    return _NDWorkspace(
        zeros(Int, n), zeros(Int, n), zeros(Int, n), Int[], zeros(Int, n), 0
    )
end

# Breadth-first levels (0-based) of the subgraph induced by `verts`, from `src`.
# Returns a vector of vectors (level -> vertices).
function _bfs_levels!(
    adj::Vector{Vector{Int}}, verts::Vector{Int}, src::Int, ws::_NDWorkspace
)
    n = length(adj)
    ws.stamp += 1
    st = ws.stamp
    @inbounds for v in verts
        ws.inmark[v] = st
    end
    queue = ws.queue
    empty!(queue)
    push!(queue, src)
    ws.dmark[src] = st
    ws.dist[src] = 0
    levels = Vector{Vector{Int}}()
    i = 1
    @inbounds while i <= length(queue)
        level_end = length(queue)
        level = Int[]
        sizehint!(level, level_end - i + 1)
        while i <= level_end
            u = queue[i]
            i += 1
            push!(level, u)
            du = ws.dist[u] + 1
            for w in adj[u]
                if ws.inmark[w] == st && ws.dmark[w] != st
                    ws.dmark[w] = st
                    ws.dist[w] = du
                    push!(queue, w)
                end
            end
        end
        push!(levels, level)
    end
    return levels
end

function _bfs_levels(adj::Vector{Vector{Int}}, verts::Vector{Int}, src::Int)
    return _bfs_levels!(adj, verts, src, _NDWorkspace(length(adj)))
end

# Pseudo-peripheral vertex of the induced subgraph (a vertex of large
# eccentricity, found by two BFS sweeps).
function _peripheral(adj::Vector{Vector{Int}}, verts::Vector{Int}, ws::_NDWorkspace)
    src = verts[1]
    for _ in 1:2
        levels = _bfs_levels!(adj, verts, src, ws)
        src = levels[end][1]
    end
    return src
end

# Recursively order `verts` (which may be disconnected) into `perm[pos...]`.
function _nd_recurse!(
    perm::Vector{Int},
    pos::Base.RefValue{Int},
    adj::Vector{Vector{Int}},
    verts::Vector{Int},
    ws::_NDWorkspace,
)
    nv = length(verts)
    if nv == 0
        return nothing
    elseif nv <= ND_MIN
        for v in sort(verts; by=v -> length(adj[v]))
            perm[pos[]] = v
            pos[] += 1
        end
        return nothing
    end

    src = _peripheral(adj, verts, ws)
    levels = _bfs_levels!(adj, verts, src, ws)

    total = 0
    sep = length(levels)
    target = nv ÷ 2
    for (li, lvl) in enumerate(levels)
        total += length(lvl)
        if total >= target
            sep = li
            break
        end
    end

    left = Int[]
    separator = Int[]
    right = Int[]
    ws.stamp += 1
    cst = ws.stamp
    for (li, lvl) in enumerate(levels)
        if li < sep
            append!(left, lvl)
        elseif li == sep
            append!(separator, lvl)
        else
            append!(right, lvl)
        end
        for v in lvl
            ws.cmark[v] = cst
        end
    end

    rest = Int[]
    for v in verts
        ws.cmark[v] == cst || push!(rest, v)
    end

    _nd_recurse!(perm, pos, adj, left, ws)
    _nd_recurse!(perm, pos, adj, right, ws)
    _nd_recurse!(perm, pos, adj, rest, ws)
    for v in separator
        perm[pos[]] = v
        pos[] += 1
    end
    return nothing
end

"""
    nested_dissection(A; min_size = 32) -> perm

Nested-dissection fill-reducing ordering for the symmetric structure of `A`
(via the recursive level-structure separator of George & Liu). Places a vertex
separator last at each recursion level.

When `A` has a structurally detected regular tensor-grid pattern
(`_detect_grid`), the geometric variant (`geometric_nested_dissection`) is used
instead: its coordinate bisection is both cheaper and lower-fill than the
level-structure separator on grids (which is not planar for a 27-point
stencil).
"""
function nested_dissection(A::SparseMatrixCSC; min_size::Int=ND_MIN)
    A = _csc_form(A)
    n = A.n
    g = _detect_grid(A)
    g === nothing || return geometric_nested_dissection(g; min_size=min_size)
    # adjacency lists of the symmetric structure (A ∪ A')
    adj = [Int[] for _ in 1:n]
    @inbounds for j in 1:n
        for p in A.colptr[j]:(A.colptr[j + 1] - 1)
            i = A.rowval[p]
            i == j && continue
            push!(adj[i], j)
        end
    end
    for v in 1:n
        sort!(unique!(adj[v]))
    end

    perm = zeros(Int, n)
    pos = Ref(1)
    ws = _NDWorkspace(n)

    # order each connected component separately
    seen = falses(n)
    for start in 1:n
        seen[start] && continue
        # collect the component via BFS (index-head queue: O(|comp|), not O(|comp|²)
        # from repeated popfirst! shifting)
        comp = Int[]
        q = Int[start]
        head = 1
        seen[start] = true
        while head <= length(q)
            u = q[head]
            head += 1
            push!(comp, u)
            for w in adj[u]
                if !seen[w]
                    seen[w] = true
                    push!(q, w)
                end
            end
        end
        sort!(comp)
        _nd_recurse!(perm, pos, adj, comp, ws)
    end
    return perm
end
