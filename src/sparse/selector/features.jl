# Frozen feature contract for the learned sparse-Cholesky method selector.
#
# Every feature is a ratio or a logarithm: the tree must interpolate across matrix
# sizes and extrapolate to larger matrices without keying on absolute training
# sizes. The extraction is a single O(nnz + nnz(L)) pass over the matrix and its
# symbolic factor (plus O(n log n) for two small quantile sorts).

const SELECTOR_FEATURE_NAMES = (
    :log10_n,
    :log10_nnz_per_col,
    :log10_lower_density,
    :envelope_ratio,
    :bandwidth_ratio,
    :mean_degree,
    :max_degree_ratio,
    :degree_cv,
    :degree_p90_ratio,
    :is_banded,
    :grid_dof,
    :grid_dim,
    :block_size,
    :block_offdiag_fill,
    :block_avg_degree_ratio,
    :fill_ratio,
    :log10_fill_per_col,
    :supernode_count_ratio,
    :maxsup_ratio,
    :log10_maxsup,
    :mean_sup_width_ratio,
    :sup_width_p90_ratio,
    :sup_width_p99_ratio,
    :frac_sup_ge_32,
    :frac_sup_ge_64,
    :frac_sup_ge_256,
    :supernodal_fill,
    :dense_area_ratio,
    :etree_depth_ratio,
    :leaf_ratio,
    :flop_ratio_super_simp,
    :log10_flops_per_nnz,
    :relaxed,
    :log2_nthreads,
    :heur_simplicial,
    :heur_ngpeyton,
    :heur_baspacho,
    :heur_mtl5,
)

# Zig path: pattern metrics only. A prefix of the full scalar contract, so the
# Zig selector never needs a Julia symbolic factorization.
const ZIG_FEATURE_NAMES = (
    SELECTOR_FEATURE_NAMES[1:10]...,
    SELECTOR_FEATURE_NAMES[13:15]...,
    :component_ratio,
    :frac_deg2,
    :frac_deg3,
    :frac_deg4,
    :frac_deg5,
    :frac_deg6,
    :frac_deg7,
    :frac_deg8plus,
    :degree_entropy,
    :comp_max_ratio,
    :comp_second_ratio,
    :comp_cv,
    :bw_p50_ratio,
    :bw_p90_ratio,
    :bw_p99_ratio,
    :bw_sq_mean_ratio,
    :envelope_sq_ratio,
    :max_row_nnz_ratio,
    :dense_rows_frac,
    :top1pct_nnz_frac,
    :diag_fill_b2,
    :diag_fill_b3,
    :diag_fill_b4,
    :diag_fill_b8,
    :equal_degree_edge_frac,
    :diag_dominance_ratio,
)

const BLOCKED_FEATURE_NAMES = (
    :log10_nb,
    :log10_node_degree,
    :block_avg_degree_ratio,
    :block_offdiag_fill,
    :block_size_over_8,
    :block_size_over_n,
    :node_fill_ratio,
    :log10_node_fill_per_col,
    :node_maxsup_ratio,
    :log10_node_maxsup,
    :node_supernodal_fill,
    :node_dense_area_ratio,
    :node_flop_ratio,
    :node_frac_sup_ge_8,
    :node_etree_depth_ratio,
    :is_grid,
    :grid_dof_over_8,
    :log2_nthreads,
)

@inline _safe_log10(x::Real) = log10(max(Float64(x), 1.0e-12))
@inline _safe_ratio(a::Real, b::Real) = Float64(b) > 0 ? Float64(a) / Float64(b) : 0.0

# Quantile of an already-sorted vector (linear interpolation).
@inline function _sorted_quantile(v::AbstractVector, q::Real)
    isempty(v) && return 0.0
    length(v) == 1 && return Float64(v[1])
    pos = 1 + (length(v) - 1) * clamp(Float64(q), 0.0, 1.0)
    lo = floor(Int, pos)
    hi = min(lo + 1, length(v))
    t = pos - lo
    return (1 - t) * Float64(v[lo]) + t * Float64(v[hi])
end

# Depth of every elimination-tree node, computed in reverse index order (the
# etree parent is always a higher column index). O(n).
function _etree_depth(sym)
    n = sym.n
    n == 0 && return (0, 0)
    parent = sym.parent
    depth = Vector{Int}(undef, n)
    maxd = 0
    @inbounds for i in n:-1:1
        p = parent[i]
        d = p == 0 ? 1 : depth[p] + 1
        depth[i] = d
        d > maxd && (maxd = d)
    end
    nchild = zeros(Int, n)
    @inbounds for i in 1:n
        p = parent[i]
        p == 0 || (nchild[p] += 1)
    end
    leaves = 0
    @inbounds for i in 1:n
        nchild[i] == 0 && (leaves += 1)
    end
    return (maxd, leaves)
end

# Fill/supernode statistics shared by the scalar and blocked feature vectors.
function _symbolic_stats(sym)
    n = sym.n
    n == 0 && return (
        fill_ratio=0.0,
        fill_per_col=0.0,
        nsuper_ratio=0.0,
        maxsup=1,
        maxsup_ratio=0.0,
        mean_w_ratio=0.0,
        p90_w_ratio=0.0,
        p99_w_ratio=0.0,
        frac32=0.0,
        frac64=0.0,
        frac256=0.0,
        super_fill=0.0,
        dense_area=0.0,
        depth_ratio=0.0,
        leaf_ratio=0.0,
        flop_ratio=0.0,
        flops_per_nnz=0.0,
    )

    colcount = sym.colcount
    nnzL = sum(colcount)
    tri = n * (n + 1) / 2
    w = sym.super_last .- sym.super_first .+ 1
    nsuper = length(w)
    maxsup = isempty(w) ? 1 : maximum(w)
    sorted_w = sort!(copy(w))

    frac(k) = begin
        s = 0
        @inbounds for ww in w
            ww >= k && (s += ww)
        end
        s / n
    end

    dense_area = 0.0
    super_ops = 0.0
    @inbounds for s in 1:nsuper
        ww = w[s]
        dense_area += ww * (ww + 1) / 2
        f = sym.super_first[s]
        l = sym.super_last[s]
        ext = 0
        for j in f:l
            for q in sym.Lp[j]:(sym.Lp[j + 1] - 1)
                sym.Li[q] > l && (ext += 1)
            end
        end
        super_ops += Float64(ww)^2 * (ww + ext)
    end
    simp_ops = 0.0
    @inbounds for c in colcount
        simp_ops += Float64(c)^2
    end
    maxd, leaves = _etree_depth(sym)

    return (
        fill_ratio=_safe_ratio(nnzL, tri),
        fill_per_col=_safe_ratio(nnzL, n),
        nsuper_ratio=_safe_ratio(nsuper, n),
        maxsup=maxsup,
        maxsup_ratio=_safe_ratio(maxsup, n),
        mean_w_ratio=_safe_ratio(sum(w), n),
        p90_w_ratio=_safe_ratio(_sorted_quantile(sorted_w, 0.90), n),
        p99_w_ratio=_safe_ratio(_sorted_quantile(sorted_w, 0.99), n),
        frac32=frac(32),
        frac64=frac(64),
        frac256=frac(256),
        super_fill=_supernodal_fill(sym),
        dense_area=_safe_ratio(dense_area, tri),
        depth_ratio=_safe_ratio(maxd, n),
        leaf_ratio=_safe_ratio(leaves, n),
        flop_ratio=_safe_log10(_safe_ratio(super_ops + 1, simp_ops + 1)),
        flops_per_nnz=_safe_log10(_safe_ratio(super_ops + 1, max(nnzL, 1))),
    )
end

# Structural statistics from the (unpermuted, full symmetric) matrix. Uses
# existing structural detectors so the selector sees exactly the structure the
# ordering/blocked paths use.
function _matrix_stats(S::SparseMatrixCSC)
    n = S.n
    n == 0 && return (
        nnz_per_col=0.0,
        lower_density=0.0,
        envelope_ratio=0.0,
        bandwidth_ratio=0.0,
        mean_degree=0.0,
        max_degree_ratio=0.0,
        degree_cv=0.0,
        degree_p90_ratio=0.0,
        is_banded=0.0,
        grid_dof=0.0,
        grid_dim=0.0,
        block_size=0.0,
        block_offdiag_fill=0.0,
        block_avg_degree_ratio=0.0,
    )

    nnzS = nnz(S)
    lower = 0
    bw = 0
    degrees = Vector{Int}(undef, n)
    @inbounds for j in 1:n
        c0 = S.colptr[j]
        c1 = S.colptr[j + 1] - 1
        degrees[j] = c1 - c0 + 1
        for p in c0:c1
            i = S.rowval[p]
            i >= j && (lower += 1)
            d = abs(i - j)
            d > bw && (bw = d)
        end
    end
    mean_d = sum(degrees) / n
    var_d = 0.0
    max_d = 0
    @inbounds for d in degrees
        var_d += (d - mean_d)^2
        d > max_d && (max_d = d)
    end
    cv = mean_d > 0 ? sqrt(var_d / n) / mean_d : 0.0
    sorted_d = sort!(copy(degrees))
    p90 = _sorted_quantile(sorted_d, 0.90)

    env = _natural_envelope(S)
    banded = _is_banded(S)
    g = _detect_grid(S)
    b = banded ? 1 : _auto_block_size(S)
    offdiag = 0.0
    avgdeg = 0.0
    deg_ratio = 0.0
    if b > 1
        offdiag = _offdiag_block_fill(S, b)
        avgdeg = _block_avg_degree(S, b)
        nb = n ÷ b
        deg_ratio = _safe_ratio(avgdeg, nb)
    end

    return (
        nnz_per_col=_safe_ratio(nnzS, n),
        lower_density=_safe_ratio(lower, n * (n + 1) / 2),
        envelope_ratio=_safe_ratio(env, 2 * nnzS + n),
        bandwidth_ratio=_safe_ratio(bw, n),
        mean_degree=_safe_ratio(mean_d - 1, n),
        max_degree_ratio=_safe_ratio(max_d, n),
        degree_cv=cv,
        degree_p90_ratio=_safe_ratio(p90, n),
        is_banded=banded ? 1.0 : 0.0,
        grid_dof=g === nothing ? 0.0 : Float64(g.dof),
        grid_dim=g === nothing ? 0.0 : Float64((g.nx > 1) + (g.ny > 1) + (g.nz > 1)),
        block_size=Float64(b > 1 ? b : 0),
        block_offdiag_fill=offdiag,
        block_avg_degree_ratio=deg_ratio,
    )
end

# Pattern-only features used by the Zig auto tree. Every term is O(n) or
# O(nnz): no symbolic factorization, no fill computation, no n×n allocation.
# `selector_matrix_features` and `native/src/auto_tree.zig` implement the same
# formulas; keep the order identical to `ZIG_FEATURE_NAMES`.
function _zig_extra_features(S::SparseMatrixCSC)
    n = S.n
    n == 0 && return zeros(Float64, 25)
    colptr, rowval, nzval = S.colptr, S.rowval, S.nzval
    deg = Vector{Int}(undef, n)
    rowdeg = zeros(Int, n)
    bwcount = zeros(Int, n)
    leftmost = fill(n + 1, n)
    lower = 0
    maxbw = 0
    d2sum = 0.0
    edges = 0
    eqedges = 0
    fillb = zeros(Int, 4)              # b = 2,3,4,8
    bvals = (2, 3, 4, 8)
    @inbounds for j in 1:n
        c0 = colptr[j]
        c1 = colptr[j + 1] - 1
        deg[j] = c1 - c0 + 1
        for p in c0:c1
            i = rowval[p]
            rowdeg[i] += 1
            if i >= j
                lower += 1
            end
            d = abs(i - j)
            d > maxbw && (maxbw = d)
            bwcount[d + 1] += 1
            d2sum += Float64(d)^2
            j < leftmost[i] && (leftmost[i] = j)
            @inbounds for (q, b) in enumerate(bvals)
                ((i - 1) ÷ b) == ((j - 1) ÷ b) && (fillb[q] += 1)
            end
        end
    end
    # Connected components and their size distribution.
    parent = collect(1:n)
    @inline function findroot(i)
        while parent[i] != i
            parent[i] = parent[parent[i]]
            i = parent[i]
        end
        return i
    end
    @inbounds for j in 1:n
        for p in colptr[j]:(colptr[j + 1] - 1)
            i = rowval[p]
            i > j || continue
            ri = findroot(i)
            rj = findroot(j)
            ri != rj && (parent[ri] = rj)
        end
    end
    csize = zeros(Int, n)
    @inbounds for i in 1:n
        csize[findroot(i)] += 1
    end
    comp_sizes = sort!(filter(>(0), csize); rev=true)
    ncomp = length(comp_sizes)
    cmean = ncomp == 0 ? 0.0 : sum(comp_sizes) / ncomp
    cvar = ncomp == 0 ? 0.0 : sum((c - cmean)^2 for c in comp_sizes) / ncomp
    comp_ratio = ncomp / n
    comp_max = ncomp == 0 ? 0.0 : comp_sizes[1] / n
    comp_second = ncomp < 2 ? 0.0 : comp_sizes[2] / n
    comp_cv = cmean > 0 ? sqrt(cvar) / cmean : 0.0

    # Degree histogram, entropy, and dense-row statistics.
    dcount = zeros(Int, n + 1)
    rcount = zeros(Int, n + 1)
    @inbounds for d in deg
        dcount[min(d, n) + 1] += 1
    end
    @inbounds for d in rowdeg
        rcount[min(d, n) + 1] += 1
    end
    total = Float64(n)
    entropy = 0.0
    @inbounds for d in 0:n
        c = dcount[d + 1]
        c == 0 && continue
        p = c / total
        entropy -= p * log(p)
    end
    frac(dlo, dhi) = sum(dcount[d + 1] for d in dlo:min(dhi, n)) / total
    frac2 = frac(2, 2)
    frac3 = frac(3, 3)
    frac4 = frac(4, 4)
    frac5 = frac(5, 5)
    frac6 = frac(6, 6)
    frac7 = frac(7, 7)
    frac8 = sum(dcount[d + 1] for d in 8:n) / total
    maxrow = rowdeg[argmax(rowdeg)] / n
    dense_thr = 2 * sqrt(n)
    dense_rows = count(>(dense_thr), rowdeg) / total
    ktop = max(1, round(Int, 0.01 * n))
    top_nnz = 0
    seen = 0
    @inbounds for d in n:-1:0
        c = rcount[d + 1]
        c == 0 && continue
        take = min(c, ktop - seen)
        top_nnz += take * d
        seen += take
        seen >= ktop && break
    end
    top_frac = n == 0 ? 0.0 : top_nnz / sum(rowdeg)

    # Bandwidth quantiles from the counting histogram (O(nnz + n)).
    qratio(q) = begin
        target = ceil(Int, q * sum(bwcount))
        target <= 0 && return 0.0
        acc = 0
        for d in 0:(n - 1)
            acc += bwcount[d + 1]
            acc >= target && return d / n
        end
        return (n - 1) / n
    end
    bw_p50 = qratio(0.50)
    bw_p90 = qratio(0.90)
    bw_p99 = qratio(0.99)
    bw_sq = sum(bwcount) == 0 ? 0.0 : d2sum / (sum(bwcount) * n * n)

    # Envelope second moment.
    env = 0
    env2 = 0.0
    @inbounds for i in 1:n
        leftmost[i] <= n || continue
        sky = i - leftmost[i] + 1
        env += sky
        env2 += Float64(sky)^2
    end
    env_ratio2 = env > 0 ? env2 / (Float64(env)^2) : 0.0

    # Diagonal-block occupancy for small b.
    fillvals = [sum(fillb[q]) / (n * b) for (q, b) in enumerate(bvals)]

    # Equal-degree edge fraction needs all degrees first.
    @inbounds for j in 1:n
        for p in colptr[j]:(colptr[j + 1] - 1)
            i = rowval[p]
            i > j || continue
            edges += 1
            deg[i] == deg[j] && (eqedges += 1)
        end
    end

    # Value-based diagonal dominance: min(diag - Σ|offdiag|) / max(diag).
    diag = zeros(Float64, n)
    absrow = zeros(Float64, n)
    @inbounds for j in 1:n
        for p in colptr[j]:(colptr[j + 1] - 1)
            i = rowval[p]
            v = abs(nzval[p])
            if i == j
                diag[j] = abs(nzval[p])
            else
                absrow[i] += v
            end
        end
    end
    maxdiag = maximum(diag)
    margin = Inf
    @inbounds for i in 1:n
        margin = min(margin, diag[i] - absrow[i])
    end
    dom = maxdiag > 0 ? margin / maxdiag : 0.0

    return Float64[
        frac2,
        frac3,
        frac4,
        frac5,
        frac6,
        frac7,
        frac8,
        entropy,
        comp_max,
        comp_second,
        comp_cv,
        bw_p50,
        bw_p90,
        bw_p99,
        bw_sq,
        env_ratio2,
        maxrow,
        dense_rows,
        top_frac,
        fillvals[1],
        fillvals[2],
        fillvals[3],
        fillvals[4],
        edges == 0 ? 0.0 : eqedges / edges,
        dom,
    ]
end

function _component_ratio(S::SparseMatrixCSC)
    n = S.n
    n == 0 && return 0.0
    parent = collect(1:n)
    @inline function findroot(i)
        while parent[i] != i
            parent[i] = parent[parent[i]]
            i = parent[i]
        end
        return i
    end
    @inbounds for j in 1:n
        for p in S.colptr[j]:(S.colptr[j + 1] - 1)
            i = S.rowval[p]
            i > j || continue
            ri = findroot(i)
            rj = findroot(j)
            ri != rj && (parent[ri] = rj)
        end
    end
    roots = 0
    @inbounds for i in 1:n
        roots += findroot(i) == i
    end
    return roots / n
end

"""
    selector_matrix_features(S) -> Vector{Float64}

Pattern-only feature vector for the Zig path (`ZIG_FEATURE_NAMES`). No symbolic
factor is required.
"""
function selector_matrix_features(S::SparseMatrixCSC)
    m = _matrix_stats(S)
    b = m.is_banded > 0 ? 1 : _detect_block_size(S; maxb=8)
    offdiag = b > 1 ? _offdiag_block_fill(S, b) : 0.0
    avgdeg = b > 1 ? _block_avg_degree(S, b) : 0.0
    nb = b > 1 ? S.n ÷ b : 1
    deg_ratio = b > 1 ? _safe_ratio(avgdeg, nb) : 0.0
    return Float64[
        _safe_log10(max(S.n, 1)),
        _safe_log10(m.nnz_per_col),
        _safe_log10(m.lower_density),
        m.envelope_ratio,
        m.bandwidth_ratio,
        m.mean_degree,
        m.max_degree_ratio,
        m.degree_cv,
        m.degree_p90_ratio,
        m.is_banded,
        b > 1 ? Float64(b) : 0.0,
        offdiag,
        deg_ratio,
        _component_ratio(S),
        _zig_extra_features(S)...,
    ]
end

"""
    selector_features(S, sym; relaxed=false, nthreads=Threads.nthreads()) -> Vector{Float64}

Feature vector consumed by the learned Cholesky selector. `S` is the normalized
(full symmetric) matrix and `sym` its symbolic factor, in the same ordering the
chosen backend will factor.
"""
function selector_features(
    S::SparseMatrixCSC,
    sym::SymbolicFactor;
    relaxed::Bool=false,
    nthreads::Integer=Threads.nthreads(),
    heuristic::Symbol=:simplicial,
)
    tag = (:selector_scalar, relaxed, Int(nthreads), heuristic, 0)
    hit = _cache_get(_SELECTOR_CACHE, S, tag)
    hit !== nothing && return copy(hit::Vector{Float64})
    val = _selector_features_uncached(
        S, sym; relaxed=relaxed, nthreads=nthreads, heuristic=heuristic
    )
    _cache_put!(_SELECTOR_CACHE, S, tag, val)
    return val
end

function _selector_features_uncached(
    S::SparseMatrixCSC,
    sym::SymbolicFactor;
    relaxed::Bool=false,
    nthreads::Integer=Threads.nthreads(),
    heuristic::Symbol=:simplicial,
)
    m = _matrix_stats(S)
    s = _symbolic_stats(sym)
    n = max(S.n, 1)
    return Float64[
        _safe_log10(n),
        _safe_log10(m.nnz_per_col),
        _safe_log10(m.lower_density),
        m.envelope_ratio,
        m.bandwidth_ratio,
        m.mean_degree,
        m.max_degree_ratio,
        m.degree_cv,
        m.degree_p90_ratio,
        m.is_banded,
        m.grid_dof,
        m.grid_dim,
        m.block_size,
        m.block_offdiag_fill,
        m.block_avg_degree_ratio,
        s.fill_ratio,
        _safe_log10(s.fill_per_col),
        s.nsuper_ratio,
        s.maxsup_ratio,
        _safe_log10(s.maxsup),
        s.mean_w_ratio,
        s.p90_w_ratio,
        s.p99_w_ratio,
        s.frac32,
        s.frac64,
        s.frac256,
        s.super_fill,
        s.dense_area,
        s.depth_ratio,
        s.leaf_ratio,
        s.flop_ratio,
        s.flops_per_nnz,
        relaxed ? 1.0 : 0.0,
        log2(Float64(max(nthreads, 1))),
        heuristic == :simplicial ? 1.0 : 0.0,
        heuristic == :ngpeyton ? 1.0 : 0.0,
        heuristic == :baspacho ? 1.0 : 0.0,
        heuristic == :mtl5 ? 1.0 : 0.0,
    ]
end

"""
    selector_blocked_features(S, symn, b; nthreads=Threads.nthreads()) -> Vector{Float64}

Node-level feature vector for the binary `:blocked` head. `symn` is the symbolic
factor of the compressed `n/b` node graph.
"""
function selector_blocked_features(
    S::SparseMatrixCSC,
    symn::SymbolicFactor,
    b::Integer;
    nthreads::Integer=Threads.nthreads(),
)
    tag = (:selector_blocked, false, Int(b), :blocked, Int(nthreads))
    hit = _cache_get(_SELECTOR_CACHE, S, tag)
    hit !== nothing && return copy(hit::Vector{Float64})
    val = _selector_blocked_features_uncached(S, symn, b; nthreads=nthreads)
    _cache_put!(_SELECTOR_CACHE, S, tag, val)
    return val
end

function _selector_blocked_features_uncached(
    S::SparseMatrixCSC,
    symn::SymbolicFactor,
    b::Integer;
    nthreads::Integer=Threads.nthreads(),
)
    n = max(S.n, 1)
    nb = max(n ÷ max(Int(b), 1), 1)
    s = _symbolic_stats(symn)
    g = _detect_grid(S)
    avgdeg = _block_avg_degree(S, Int(b))
    offdiag = _offdiag_block_fill(S, Int(b))
    return Float64[
        _safe_log10(nb),
        _safe_log10(avgdeg),
        _safe_ratio(avgdeg, nb),
        offdiag,
        _safe_ratio(b, 8),
        _safe_ratio(b, n),
        s.fill_ratio,
        _safe_log10(s.fill_per_col),
        s.maxsup_ratio,
        _safe_log10(s.maxsup),
        s.super_fill,
        s.dense_area,
        s.flop_ratio,
        s.frac32,
        s.depth_ratio,
        g === nothing ? 0.0 : 1.0,
        _safe_ratio(g === nothing ? 0 : g.dof, 8),
        log2(Float64(max(nthreads, 1))),
    ]
end
