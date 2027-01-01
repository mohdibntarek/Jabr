# Sparse QR: dense Householder kernel, column elimination tree, and symbolic
# analysis (structure of the R factor).
#
# All algorithms here are original Julia implementations of the published
# sparse-QR literature: the column elimination tree (Liu 1990), the left-looking
# symbolic factorization of AᴴA (George & Liu 1981; Davis 2006), and the
# left-looking Householder method (George & Heath 1980).

# ---------------------------------------------------------------------------
# Dense Householder reflection (generic over the element type)
# ---------------------------------------------------------------------------

# Overflow/underflow-safe Euclidean norm (two-pass max scaling; Blue's
# algorithm, as used by LAPACK's `dnrm2`/`dlarfg` descriptions).
function _scaled_norm_range(x::AbstractVector, a::Int, b::Int)
    RT = typeof(real(zero(eltype(x))))
    scale = zero(RT)
    @inbounds for i in a:b
        t = abs(x[i])
        isnan(t) && return t
        t > scale && (scale = t)
    end
    iszero(scale) && return scale
    isfinite(scale) || return scale
    invs = inv(scale)
    s = zero(RT)
    if !isfinite(invs)
        @inbounds for i in a:b
            y = x[i] / scale
            s += abs2(y)
        end
    else
        @inbounds @simd for i in a:b
            y = x[i] * invs
            s += abs2(y)
        end
    end
    return scale * sqrt(s)
end

function _scaled_norm_support(x::AbstractVector, sup::Vector{Int})
    RT = typeof(real(zero(eltype(x))))
    scale = zero(RT)
    @inbounds for r in sup
        t = abs(x[r])
        isnan(t) && return t
        t > scale && (scale = t)
    end
    iszero(scale) && return scale
    isfinite(scale) || return scale
    invs = inv(scale)
    use_div = !isfinite(invs)
    s = zero(RT)
    @inbounds for r in sup
        y = use_div ? x[r] / scale : x[r] * invs
        s += abs2(y)
    end
    return scale * sqrt(s)
end

"""
    householder!(x, a, b) -> (σ, τ)

Compute the Householder reflection `H = I - τ v vᴴ` (with `v[a] = 1`) such that
`H * x[a:b] = σ e₁`. `x[a:b]` is overwritten with `v`; `σ` is the returned
diagonal entry of `R` and `τ` the reflection scalar.
"""
function householder!(x::AbstractVector, a::Int, b::Int)
    T = eltype(x)
    nrm = _scaled_norm_range(x, a, b)
    if iszero(nrm)
        x[a] = one(T)
        return zero(T), zero(T)
    end
    α = x[a]
    σ = iszero(α) ? T(nrm) : -(α / abs(α)) * nrm
    β = α - σ
    x[a] = one(T)
    @inbounds @simd for i in (a + 1):b
        x[i] /= β
    end
    vv = one(T)
    @inbounds @simd for i in (a + 1):b
        vv += abs2(x[i])
    end
    τ = 2 / vv
    return σ, τ
end

"""
    householder_support!(x, k, sup) -> (σ, τ)

Support-aware Householder reflection, numerically identical to
`householder!(x, k, m)` but iterating only over the structural support `sup`
(the sorted rows ≥ k of column k of `V`, including the diagonal). Every entry of
`x[k:m]` outside `sup` is structurally zero, so restricting the norm, the
normalization, and the `vv` accumulation to `sup` changes nothing numerically
while avoiding an O(m) scan per column.
"""
function householder_support!(x::AbstractVector, k::Int, sup::Vector{Int})
    T = eltype(x)
    nrm = _scaled_norm_support(x, sup)
    if iszero(nrm)
        x[k] = one(T)
        return zero(T), zero(T)
    end
    α = x[k]
    σ = iszero(α) ? T(nrm) : -(α / abs(α)) * nrm
    β = α - σ
    x[k] = one(T)
    @inbounds for r in sup
        r > k && (x[r] /= β)
    end
    vv = one(T)
    @inbounds for r in sup
        r > k && (vv += abs2(x[r]))
    end
    τ = 2 / vv
    return σ, τ
end

# Apply H = I - τ v vᴴ to x, where v is stored in column j of a CSC structure.
@inline function _happly!(colptr, rowval, nzval, j, τ, x::AbstractVector)
    iszero(τ) && return x
    p0 = Int(colptr[j])
    p1 = Int(colptr[j + 1]) - 1
    p0 > p1 && return x
    len = p1 - p0 + 1
    rfirst = Int(rowval[p0])
    # Dense/contiguous row support: vectorize the dot and AXPY passes (mirrors
    # the native sparseApply fast path; sorted unique rows make the endpoint
    # span check sufficient).
    if Int(rowval[p1]) - rfirst == len - 1
        r0 = rfirst - 1
        s = zero(eltype(x))
        @inbounds @simd for t in 1:len
            s += conj(nzval[p0 + t - 1]) * x[r0 + t]
        end
        s *= τ
        if !iszero(s)
            @inbounds @simd for t in 1:len
                x[r0 + t] -= nzval[p0 + t - 1] * s
            end
        end
        return x
    end
    if len == 1
        @inbounds begin
            s = conj(nzval[p0]) * x[rfirst] * τ
            iszero(s) || (x[rfirst] -= nzval[p0] * s)
        end
        return x
    end
    if len <= 4
        s = zero(eltype(x))
        @inbounds for p in p0:p1
            s += conj(nzval[p]) * x[rowval[p]]
        end
        s *= τ
        if !iszero(s)
            @inbounds for p in p0:p1
                x[rowval[p]] -= nzval[p] * s
            end
        end
        return x
    end
    T = eltype(x)
    @inbounds begin
        s0 = zero(T)
        s1 = zero(T)
        s2 = zero(T)
        s3 = zero(T)
        p = p0
        while p + 3 <= p1
            s0 = muladd(conj(nzval[p]), x[rowval[p]], s0)
            s1 = muladd(conj(nzval[p + 1]), x[rowval[p + 1]], s1)
            s2 = muladd(conj(nzval[p + 2]), x[rowval[p + 2]], s2)
            s3 = muladd(conj(nzval[p + 3]), x[rowval[p + 3]], s3)
            p += 4
        end
        while p <= p1
            s0 = muladd(conj(nzval[p]), x[rowval[p]], s0)
            p += 1
        end
        s = ((s0 + s1) + (s2 + s3)) * τ
        if !iszero(s)
            p = p0
            while p + 3 <= p1
                r0 = rowval[p]
                r1 = rowval[p + 1]
                r2 = rowval[p + 2]
                r3 = rowval[p + 3]
                x[r0] = muladd(-nzval[p], s, x[r0])
                x[r1] = muladd(-nzval[p + 1], s, x[r1])
                x[r2] = muladd(-nzval[p + 2], s, x[r2])
                x[r3] = muladd(-nzval[p + 3], s, x[r3])
                p += 4
            end
            while p <= p1
                r0 = rowval[p]
                x[r0] = muladd(-nzval[p], s, x[r0])
                p += 1
            end
        end
    end
    return x
end

function apply_householder!(V::SparseMatrixCSC, j, τ, x)
    return _happly!(V.colptr, V.rowval, V.nzval, j, τ, x)
end

# ---------------------------------------------------------------------------
# Column elimination tree of AᴴA (without forming AᴴA)
# ---------------------------------------------------------------------------

"""
    etree_ata(A) -> parent

Column elimination tree of `AᴴA`, computed directly from `A` (no `AᴴA` formed)
via the path-compression algorithm of Liu (1990). `parent[k]` is the first
off-diagonal nonzero of column `k` of the Cholesky factor of `AᴴA` (0 for a
root).
"""
function etree_ata(A::SparseMatrixCSC)
    A = _csc_form(A)
    n = A.n
    parent = zeros(Int, n)
    ancestor = zeros(Int, n)
    prev = zeros(Int, A.m)          # prev[r] = previous column with a nonzero in row r
    @inbounds for k in 1:n
        for p in A.colptr[k]:(A.colptr[k + 1] - 1)
            r = A.rowval[p]
            i = prev[r]
            while i != 0 && i < k
                inext = ancestor[i]
                ancestor[i] = k
                if inext == 0
                    parent[i] = k
                end
                i = inext
            end
            prev[r] = k
        end
    end
    return parent
end

# ---------------------------------------------------------------------------
# Fast elimination-tree symbolic reach of AᴴA (George & Heath 1980; Davis 2006)
# ---------------------------------------------------------------------------

"""
    qr_etree_reach(C) -> (reach, colcount, parent)

Symbolic reach of the left-looking Householder QR of the column-ordered matrix
`C`, using the column elimination tree of `CᴴC` without forming `CᴴC`:

- `parent = etree_ata(C)` (standard column etree, Liu 1990).
- `firstcol[r]` is the first column containing row `r` of `C`.
- For each column `k`, `reach[k]` is the ascending list of earlier Householder
  columns whose reflection reaches column `k` (the structural nonzeros of row
  `k` of the upper factor `R` below the diagonal).  It is the union, over the
  rows `r` of column `k`, of the etree parent paths from `firstcol[r]` up to the
  child of `k`.  Stamping each visited column once makes the total work
  `O(nnz(C) + nnz(R))` rather than the old `O(n²)` column scan.
- `colcount[k] = 1 + length(reach[k])` is the number of structural entries in
  column `k` of `R`.
"""
function qr_etree_reach(C::SparseMatrixCSC)
    m, n = C.m, C.n
    parent = etree_ata(C)
    firstcol = zeros(Int, m)
    colptr = C.colptr
    rowval = C.rowval
    @inbounds for k in 1:n
        for p in colptr[k]:(colptr[k + 1] - 1)
            r = rowval[p]
            firstcol[r] == 0 && (firstcol[r] = k)
        end
    end
    reach = [Int[] for _ in 1:n]
    colcount = zeros(Int, n)
    mark = zeros(Int, n)
    @inbounds for k in 1:n
        rk = reach[k]
        for p in colptr[k]:(colptr[k + 1] - 1)
            r = rowval[p]
            j = firstcol[r]
            while j != 0 && j < k && mark[j] != k
                mark[j] = k
                push!(rk, j)
                j = parent[j]
            end
        end
        length(rk) > 1 && sort!(rk)
        colcount[k] = 1 + length(rk)
    end
    return reach, colcount, parent
end

# Column counts of the lower Cholesky factor of CᴴC from the QR reach lists:
# L[i,j] is structurally nonzero for j < i iff j ∈ reach[i].
function _qr_lower_colcounts(n::Int, reach::Vector{Vector{Int}})
    cc = ones(Int, n)
    @inbounds for k in 1:n
        for j in reach[k]
            cc[j] += 1
        end
    end
    return cc
end

# Permute the rows of C: result[perm[i], j] = C[i, j].
function _permute_rows(C::SparseMatrixCSC, perm::Vector{Int})
    I = Int[]
    J = Int[]
    V = eltype(C)[]
    @inbounds for j in 1:C.n, p in C.colptr[j]:(C.colptr[j + 1] - 1)
        push!(I, perm[C.rowval[p]])
        push!(J, j)
        push!(V, C.nzval[p])
    end
    return _csc_from_coo(C.m, C.n, I, J, V)
end

# ---------------------------------------------------------------------------
# Symbolic QR analysis
# ---------------------------------------------------------------------------

"""
    SymbolicQr

Result of the symbolic QR phase.

Fields:
- `m`, `n`: dimensions of the matrix `A`.
- `parent`: column elimination tree of `AᴴA` (0 = root).
- `post`: postordering of the elimination tree.
- `reach`: per-column ascending lists of earlier Householder columns that
  structurally reach that column (the etree symbolic reach of `AᴴA`).
- `colcount`: number of structural entries in each column of `R`.
"""
struct SymbolicQr
    m::Int
    n::Int
    parent::Vector{Int}
    post::Vector{Int}
    reach::Vector{Vector{Int}}
    colcount::Vector{Int}
    ccL::Vector{Int}   # lower-Cholesky column counts of CᴴC (= R row counts)
end

"""
    qr_symbolic(A) -> SymbolicQr

Compute the symbolic phase of the QR factorization of `A`: the column
elimination tree of `AᴴA` (via `etree_ata`, without forming `AᴴA`) and its
postordering. The structure of `R` is discovered during the numeric phase
rather than precomputed, so this is exact for rank-deficient matrices too.
"""
function qr_symbolic(A::SparseMatrixCSC; counts_only::Bool=false)
    m, n = size(A)
    m >= n || throw(DimensionMismatch("QR requires at least as many rows as columns"))
    tag = (:qr_symbolic, counts_only)
    hit = _cache_get(_QR_SYMBOLIC_CACHE, A, tag)
    hit !== nothing && return hit::SymbolicQr
    val = _qr_symbolic_uncached(A; counts_only=counts_only)
    _cache_put!(_QR_SYMBOLIC_CACHE, A, tag, val)
    return val
end

function _qr_symbolic_uncached(A::SparseMatrixCSC; counts_only::Bool=false)
    m, n = size(A)
    m >= n || throw(DimensionMismatch("QR requires at least as many rows as columns"))
    if counts_only
        parent, colcount, ccL = qr_etree_counts(A)
        post = postorder(parent)
        return SymbolicQr(m, n, parent, post, Vector{Vector{Int}}(), colcount, ccL)
    end
    reach, colcount, parent = qr_etree_reach(A)
    ccL = _qr_lower_colcounts(n, reach)
    post = postorder(parent)
    return SymbolicQr(m, n, parent, post, reach, colcount, ccL)
end

# Count-only symbolic phase: parent, R column counts (colcount) and lower
# Cholesky column counts (ccL) of CᴴC, without allocating/sorting the per-column
# reach lists (the supernodal and multifrontal backends do not need them).
function qr_etree_counts(C::SparseMatrixCSC)
    m, n = C.m, C.n
    parent = etree_ata(C)
    cp = C.colptr
    rv = C.rowval
    firstcol = zeros(Int, m)
    @inbounds for k in 1:n
        for p in cp[k]:(cp[k + 1] - 1)
            r = rv[p]
            firstcol[r] == 0 && (firstcol[r] = k)
        end
    end
    colcount = ones(Int, n)
    ccL = ones(Int, n)
    mark = zeros(Int, n)
    @inbounds for k in 1:n
        cnt = 0
        for p in cp[k]:(cp[k + 1] - 1)
            j = firstcol[rv[p]]
            while j != 0 && j < k && mark[j] != k
                mark[j] = k
                cnt += 1
                ccL[j] += 1
                j = parent[j]
            end
        end
        colcount[k] += cnt
    end
    return parent, colcount, ccL
end

# Column elimination tree of A[:, perm]ᴴ A[:, perm] without materializing
# the permuted matrix (1-based permutation; `nothing` = natural order).
function _etree_ata_perm(C::SparseMatrixCSC, perm)
    n = C.n
    parent = zeros(Int, n)
    ancestor = zeros(Int, n)
    prev = zeros(Int, C.m)
    colptr = C.colptr
    rowval = C.rowval
    @inbounds for k in 1:n
        src = perm === nothing ? k : perm[k]
        for p in colptr[src]:(colptr[src + 1] - 1)
            r = rowval[p]
            i = prev[r]
            while i != 0 && i < k
                inext = ancestor[i]
                ancestor[i] = k
                if inext == 0
                    parent[i] = k
                end
                i = inext
            end
            prev[r] = k
        end
    end
    return parent
end

# Exact total fill of the R factor (sum of etree reach column counts) without
# materializing the per-column reach lists — used by the COLAMD fill guard so
# it does no O(nnz(R)) allocations.  `perm` is the column ordering (1-based;
# `nothing` = natural order).
function _qr_natural_fill_perm(C::SparseMatrixCSC, perm)
    m, n = C.m, C.n
    parent = zeros(Int, n)
    ancestor = zeros(Int, n)
    prev = zeros(Int, m)
    firstcol = zeros(Int, m)
    colptr = C.colptr
    rowval = C.rowval

    @inbounds for k in 1:n
        src = perm === nothing ? k : perm[k]
        for p in colptr[src]:(colptr[src + 1] - 1)
            r = rowval[p]
            firstcol[r] == 0 && (firstcol[r] = k)
            i = prev[r]
            while i != 0 && i < k
                inext = ancestor[i]
                ancestor[i] = k
                if inext == 0
                    parent[i] = k
                end
                i = inext
            end
            prev[r] = k
        end
    end

    mark = zeros(Int, n)
    total = n
    @inbounds for k in 1:n
        src = perm === nothing ? k : perm[k]
        for p in colptr[src]:(colptr[src + 1] - 1)
            r = rowval[p]
            j = firstcol[r]
            while j != 0 && j < k && mark[j] != k
                mark[j] = k
                total += 1
                j = parent[j]
            end
        end
    end
    return total
end

_qr_natural_fill(C::SparseMatrixCSC) = _qr_natural_fill_perm(C, nothing)

# ---------------------------------------------------------------------------
# Row permutation for the multifrontal QR (Davis 2011)
# ---------------------------------------------------------------------------

"""
    qr_pinv(leftmost, parent) -> (pinv, nassigned)

Compute a row permutation `pinv` (V-space row position of each row of `A`) so
that, in the permuted order, every row's leftmost column lies in its own
subtree: the rows are queued at their `leftmost` column and flow up the
elimination tree. Each column pops the front of its queue as its pivot, then
prepends the remaining (still sorted) rows to the parent's queue — so a child's
rows always precede the parent's own rows. `nassigned` counts the rows that
received a position ≤ n; rows beyond that are "extra" rows (or fictitious, for
rank-deficient columns).
"""
function qr_pinv(leftmost::Vector{Int}, parent::Vector{Int})
    m = length(leftmost)
    n = length(parent)
    pinv = zeros(Int, m)
    # Each node's queue is a singly linked list of row ids (`nextrow`). This
    # makes pop-first and child-before-parent concatenation O(1); the previous
    # `prepend!(queues[pa], queues[k])` shifted the whole destination vector at
    # every tree edge (quadratic on deep trees).
    head = zeros(Int, n)
    tail = zeros(Int, n)
    nextrow = zeros(Int, m)
    for i in 1:m
        k = leftmost[i]
        if 1 <= k <= n
            if head[k] == 0
                head[k] = i
                tail[k] = i
            else
                nextrow[tail[k]] = i
                tail[k] = i
            end
        end
    end
    nassigned = 0
    for k in 1:n
        isempty = head[k] == 0
        isempty && continue
        i = head[k]
        head[k] = nextrow[i]
        head[k] == 0 && (tail[k] = 0)
        pinv[i] = k
        nassigned += 1
        pa = parent[k]
        if pa != 0 && head[k] != 0
            # prepend the remaining child rows before the parent's own rows
            nextrow[tail[k]] = head[pa]
            head[pa] = head[k]
            tail[pa] == 0 && (tail[pa] = tail[k])
            head[k] = 0
            tail[k] = 0
        end
    end
    # fill any unassigned positions 1..n (rank-deficient columns) and then the
    # extra rows n+1..m, so that pinv is a permutation of 1..m
    unassigned = [i for i in 1:m if pinv[i] == 0]
    used_pos = falses(n)
    @inbounds for i in 1:m
        p = pinv[i]
        p != 0 && p <= n && (used_pos[p] = true)
    end
    free_pos = [k for k in 1:n if !used_pos[k]]
    idx = 1
    for p in free_pos
        idx <= length(unassigned) && (pinv[unassigned[idx]]=p; idx += 1)
    end
    nextpos = n + 1
    for i in idx:length(unassigned)
        pinv[unassigned[i]] = nextpos
        nextpos += 1
    end
    return pinv, nassigned
end
