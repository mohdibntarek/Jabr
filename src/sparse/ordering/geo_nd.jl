# Geometric nested dissection (GND) for regular tensor grids.
#
# A regular tensor grid is bisected by a coordinate plane: the plane layer is a
# vertex separator, the two halves are ordered recursively first, and the
# separator is ordered last (recursively too, so an `L1 x L2` separator plane is
# itself nested-dissected). Every grid node owns `dof` consecutive DOFs, which
# are emitted together and in ascending order. On a compact tensor-product
# stencil a single node layer separates the two halves, so this is the classical
# near-optimal fill ordering for regular meshes, and it costs `O(nodes)` with no
# graph traversal (unlike the level-structure `nested_dissection` above).
#
# Published references behind this construction (academic, clean-room):
#   * George, *Nested Dissection of a Regular Finite Element Mesh*, SIAM J.
#     Numer. Anal. 10(2), 1973 — nested dissection and its near-optimal fill on
#     regular meshes.
#   * Lipton, Rose & Tarjan, *Generalized Nested Dissection*, SIAM J. Numer.
#     Anal. 16(2), 1979 — separator theory.
#   * George & Liu, *Computer Solution of Large Sparse Positive Definite
#     Systems*, Prentice-Hall, 1981, Ch. 8 — recursive bisection.
#   * Karypis & Kumar, *A Zig and High Quality Multilevel Scheme for
#     Partitioning Irregular Graphs*, SIAM J. Sci. Comput. 20(1), 1998 —
#     multilevel/coordinate bisection context (METIS).

"""
    GeometricGrid(nx, ny, nz, dof)

A detected regular tensor grid: `nx*ny*nz` grid nodes with `dof` consecutive
DOFs each. Node `(x, y, z)` (0-based, `0 ≤ x < nx`, …) owns the 1-based DOFs
`(z*ny + y)*nx + x + 1` through `+ dof`.
"""
struct GeometricGrid
    nx::Int
    ny::Int
    nz::Int
    dof::Int
end

function Base.:(==)(a::GeometricGrid, b::GeometricGrid)
    return a.nx == b.nx && a.ny == b.ny && a.nz == b.nz && a.dof == b.dof
end
Base.hash(g::GeometricGrid, h::UInt) = hash((g.nx, g.ny, g.nz, g.dof), h)

# ---------------------------------------------------------------------------
# Structural grid detection
# ---------------------------------------------------------------------------
#
# Julia JABR only sees the pattern, so unlike a name-gated detector the grid
# shape is inferred structurally: the candidate families below are solved for
# their dimension `N` from the DOF count, then the *exact* stencil pattern is
# verified column by column (neighbour bounds + degree), which pins both the
# shape and the natural lexicographic node numbering. A pattern that merely has
# the right `n`/degree but a different numbering (or a non-grid irregular
# matrix) fails the verification and is left to AMD.

# Candidate layouts in priority order:
#   (nx, ny, nz, dof, chebyshev_full_stencil)
# elast3d_N  -> N×N×(N-1), dof 3, 27-point hex stencil
# elast2d_N  -> (N-1)×N×1, dof 2,  9-point quad stencil
# lap3d_N    -> N×N×N,     dof 1,  7-point axis stencil
# lap2d9_N   -> N×N×1,     dof 1,  9-point stencil
# lap2d_N    -> N×N×1,     dof 1,  5-point axis stencil
function _detect_grid(S::SparseMatrixCSC)
    hit = _cache_get(_GRID_CACHE, S, :grid)
    hit !== nothing && return hit
    val = _detect_grid_uncached(S)
    _cache_put!(_GRID_CACHE, S, :grid, val)
    return val
end

function _detect_grid_uncached(S::SparseMatrixCSC)
    n = S.n
    size(S, 2) == n || return nothing
    n <= 0 && return nothing
    for (nx, ny, nz, dof, full) in _geo_candidate_shapes(n)
        _geo_validate_grid(S, nx, ny, nz, dof, full) || continue
        return GeometricGrid(nx, ny, nz, dof)
    end
    return nothing
end

# Integer `k`-th root of `x`, or `nothing` if `x` is not a perfect `k`-th power.
function _geo_int_root(x::Int, k::Int)
    x < 1 && return nothing
    r = Int(round(x^(1 / k)))
    lo = max(1, r - 3)
    for c in lo:(r + 3)
        p = c^k
        p == x && return c
        p > x && break
    end
    return nothing
end

# Solve `N^2*(N-1) == nodes` (the 3D elasticity reduced-grid node count).
function _geo_solve_hex(nodes::Int)
    nodes < 4 && return nothing
    r = max(2, Int(floor(nodes^(1 / 3))))
    for N in max(2, r - 2):(r + 2)
        v = N * N * (N - 1)
        v == nodes && return N
    end
    return nothing
end

# Solve `N*(N-1) == nodes` (the 2D elasticity reduced-grid node count).
function _geo_solve_consecutive(nodes::Int)
    d = 1 + 4 * nodes
    s = isqrt(d)
    for t in max(0, s - 2):(s + 2)
        t * t == d || continue
        (1 + t) % 2 == 0 || continue
        N = (1 + t) ÷ 2
        (N - 1) * N == nodes && return N
    end
    return nothing
end

# Candidate `(nx, ny, nz, dof, full)` shapes for an order-`n` pattern.
function _geo_candidate_shapes(n::Int)
    out = Tuple{Int,Int,Int,Int,Bool}[]
    # elast3d_N: n = 3*N^2*(N-1).
    if n % 3 == 0
        N = _geo_solve_hex(n ÷ 3)
        N === nothing || push!(out, (N, N, N - 1, 3, true))
    end
    # elast2d_N: n = 2*(N-1)*N.
    if n % 2 == 0
        nodes = n ÷ 2
        N = _geo_solve_consecutive(nodes)
        if N !== nothing && N >= 2 && (N - 1) * N == nodes
            push!(out, (N - 1, N, 1, 2, true))
        end
    end
    # lap3d_N: n = N^3.
    N3 = _geo_int_root(n, 3)
    N3 === nothing || push!(out, (N3, N3, N3, 1, false))
    # lap2d9_N / lap2d_N: n = N^2 (same lattice, 9- vs 5-point stencil).
    N2 = _geo_int_root(n, 2)
    if N2 !== nothing && N2 >= 2
        push!(out, (N2, N2, 1, 1, true))
        push!(out, (N2, N2, 1, 1, false))
    end
    return out
end

# Membership predicate: is an offset `(dx, dy, dz)` a stencil neighbour?
# `full` selects the Chebyshev-1 (9/27-point) stencil; otherwise only the same
# node and the six/four axis neighbours (5/7-point). Both include the node
# itself at `(0, 0, 0)`.
@inline function _geo_neighbor_ok(full::Bool, dx::Int, dy::Int, dz::Int)
    if full
        return abs(dx) <= 1 && abs(dy) <= 1 && abs(dz) <= 1
    else
        return abs(dx) + abs(dy) + abs(dz) <= 1
    end
end

@inline function _geo_node_coords(node::Int, nx::Int, ny::Int)
    nxy = nx * ny
    z = node ÷ nxy
    rem = node % nxy
    return (rem % nx, rem ÷ nx, z)
end

# Expected number of stored DOFs in a column at node `(x, y, z)`: every in-bounds
# stencil neighbour node, times `dof`.
function _geo_expected_colcount(
    full::Bool, nx::Int, ny::Int, nz::Int, x::Int, y::Int, z::Int, dof::Int
)
    cnt = 0
    for dz in -1:1, dy in -1:1, dx in -1:1
        _geo_neighbor_ok(full, dx, dy, dz) || continue
        (0 <= x + dx < nx) || continue
        (0 <= y + dy < ny) || continue
        (0 <= z + dz < nz) || continue
        cnt += 1
    end
    return cnt * dof
end

# Exact structural verification of the candidate shape: for every column, its
# stored rows must be *exactly* the DOFs of the in-bounds stencil neighbours
# under the natural lexicographic node numbering. This rejects wrong shapes,
# renamed/reordered grids, and irregular patterns.
function _geo_validate_grid(
    S::SparseMatrixCSC, nx::Int, ny::Int, nz::Int, dof::Int, full::Bool
)
    n = S.n
    nodes = nx * ny * nz
    n == nodes * dof || return false
    colptr = S.colptr
    rowval = S.rowval
    @inbounds for node in 0:(nodes - 1)
        x, y, z = _geo_node_coords(node, nx, ny)
        for c in 0:(dof - 1)
            col = node * dof + c + 1
            cnt = 0
            for p in colptr[col]:(colptr[col + 1] - 1)
                i0 = rowval[p] - 1
                q = i0 ÷ dof
                qx, qy, qz = _geo_node_coords(q, nx, ny)
                _geo_neighbor_ok(full, qx - x, qy - y, qz - z) || return false
                cnt += 1
            end
            cnt == _geo_expected_colcount(full, nx, ny, nz, x, y, z, dof) || return false
        end
    end
    return true
end

# ---------------------------------------------------------------------------
# Geometric nested dissection permutation
# ---------------------------------------------------------------------------

@inline function _geo_longest_axis(ext::NTuple{3,Int})
    a = 1
    ext[2] > ext[a] && (a = 2)
    ext[3] > ext[a] && (a = 3)
    return a
end

@inline function _geo_emit_node!(perm::Vector{Int}, pos::Int, node::Int, dof::Int)
    base = node * dof
    @inbounds for c in 0:(dof - 1)
        perm[pos + c + 1] = base + c + 1
    end
    return pos + dof
end

# Emit a box `[lo, hi)` (half-open, per axis) in nested-dissection order.
# Recursion is `O(nodes)` time and `O(log nodes)` deep.
function _geo_emit_box!(
    perm::Vector{Int},
    pos::Int,
    nx::Int,
    ny::Int,
    dof::Int,
    lo::NTuple{3,Int},
    hi::NTuple{3,Int},
    min_size::Int,
)
    ext = (hi[1] - lo[1], hi[2] - lo[2], hi[3] - lo[3])
    count = ext[1] * ext[2] * ext[3]
    count == 0 && return pos
    if count <= min_size
        @inbounds for z in lo[3]:(hi[3] - 1), y in lo[2]:(hi[2] - 1), x in lo[1]:(hi[1] - 1)
            pos = _geo_emit_node!(perm, pos, (z * ny + y) * nx + x, dof)
        end
        return pos
    end

    a = _geo_longest_axis(ext)
    mid = lo[a] + ext[a] ÷ 2

    hi_left = if a == 1
        (mid, hi[2], hi[3])
    elseif a == 2
        (hi[1], mid, hi[3])
    else
        (hi[1], hi[2], mid)
    end
    pos = _geo_emit_box!(perm, pos, nx, ny, dof, lo, hi_left, min_size)

    lo_right = if a == 1
        (mid + 1, lo[2], lo[3])
    elseif a == 2
        (lo[1], mid + 1, lo[3])
    else
        (lo[1], lo[2], mid + 1)
    end
    pos = _geo_emit_box!(perm, pos, nx, ny, dof, lo_right, hi, min_size)

    lo_sep = if a == 1
        (mid, lo[2], lo[3])
    elseif a == 2
        (lo[1], mid, lo[3])
    else
        (lo[1], lo[2], mid)
    end
    hi_sep = if a == 1
        (mid + 1, hi[2], hi[3])
    elseif a == 2
        (hi[1], mid + 1, hi[3])
    else
        (hi[1], hi[2], mid + 1)
    end
    return _geo_emit_box!(perm, pos, nx, ny, dof, lo_sep, hi_sep, min_size)
end

"""
    geometric_nested_dissection(nx, ny, nz, dof = 3; min_size = 1) -> perm

Geometric nested dissection of an `nx × ny × nz` node grid with `dof` DOFs per
node: recursively bisect the longest axis at its midpoint, order the two halves
first, then the separator layer. Returns the 1-based permutation
`perm[new] = old` (compatible with `_resolve_perm`).

`min_size` stops the recursion and emits boxes of at most that many nodes
lexicographically; full recursion (`min_size = 1`) gives the least fill.
"""
function geometric_nested_dissection(
    nx::Integer, ny::Integer, nz::Integer, dof::Integer=3; min_size::Integer=1
)
    nx ≥ 1 && ny ≥ 1 && nz ≥ 1 || throw(ArgumentError("grid dimensions must be positive"))
    dof ≥ 1 || throw(ArgumentError("dof must be positive"))
    min_size ≥ 1 || throw(ArgumentError("min_size must be positive"))
    NX, NY, NZ, DOF, MS = Int(nx), Int(ny), Int(nz), Int(dof), Int(min_size)
    n = NX * NY * NZ * DOF
    perm = Vector{Int}(undef, n)
    pos = _geo_emit_box!(perm, 0, NX, NY, DOF, (0, 0, 0), (NX, NY, NZ), MS)
    pos == n || error("internal geometric-ND count mismatch: got $pos, expected $n")
    return perm
end

function geometric_nested_dissection(g::GeometricGrid; min_size::Integer=1)
    return geometric_nested_dissection(g.nx, g.ny, g.nz, g.dof; min_size=min_size)
end

# Resolve the grid for `geometric_nested_dissection(A; grid=...)`: an explicit
# `GeometricGrid` or `(nx, ny, nz, dof)` tuple overrides detection.
function _geo_resolve_grid(A::SparseMatrixCSC, grid)
    grid === nothing && return _detect_grid(A)
    grid isa GeometricGrid && return grid
    if grid isa Tuple && length(grid) in (3, 4) && all(x -> x isa Integer, grid)
        nx, ny, nz = grid[1], grid[2], grid[3]
        dof = length(grid) == 4 ? grid[4] : 1
        return GeometricGrid(Int(nx), Int(ny), Int(nz), Int(dof))
    end
    return throw(
        ArgumentError("grid must be a GeometricGrid or an (nx, ny, nz[, dof]) tuple")
    )
end

"""
    geometric_nested_dissection(A::SparseMatrixCSC; grid = nothing, min_size = 1) -> perm

Geometric nested dissection of the regular grid detected in the pattern of `A`
(see `_detect_grid`), or of the explicit `grid` — a [`GeometricGrid`](@ref) or an
`(nx, ny, nz[, dof])` tuple — when given. Throws `ArgumentError` if no regular
grid structure is detected. The returned 1-based permutation is compatible with
`_resolve_perm`.
"""
function geometric_nested_dissection(A::SparseMatrixCSC; grid=nothing, min_size::Integer=1)
    A = _csc_form(A)
    g = _geo_resolve_grid(A, grid)
    g === nothing && throw(
        ArgumentError(
            "geometric_nested_dissection: no regular grid structure detected; " *
            "use `ordering = :amd`/`:natural`, or pass an explicit `grid = " *
            "(nx, ny, nz, dof)`/`GeometricGrid`",
        ),
    )
    return geometric_nested_dissection(g; min_size=min_size)
end
