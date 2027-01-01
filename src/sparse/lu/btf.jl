# KLU-style block-triangular-form (BTF) sparse LU.
#
# Clean-room implementation of the algorithm described in
# T. A. Davis & E. Palamadai Natarajan, "Algorithm 907: KLU, A Direct Sparse
# Solver for Circuit Simulation Problems" and in Davis, "Direct Methods for
# Sparse Linear Systems" (Ch. 6-7). No CSparse/SuiteSparse/KLU source is read.
#
# The matrix is first decomposed into block upper-triangular form (BTF) via a
# Dulmage-Mendelsohn decomposition (maximum transversal followed by strongly
# connected components); each diagonal block is then ordered with AMD and
# factored by the left-looking Gilbert-Peierls algorithm (partial pivoting).
# The solve is a block back-substitution over the upper-triangular blocks.

# --- Maximum transversal (perfect matching) -----------------------------------

# Kuhn's augmenting-path bipartite matching. Returns (imatch, jmatch) with
# imatch[i] = column matched to row i (0 = unmatched) and jmatch[j] = row
# matched to column j.
# DFS augmenting-path step. Top-level (not a nested closure) so the recursion
# is not boxed: a self-referential inner function forces a `Core.Box`, which
# turns every call into runtime dispatch under JET.
function _try!(rowlist, jmatch, imatch, u, visited)
    for v in rowlist[u]
        if !visited[v]
            visited[v] = true
            if jmatch[v] == 0 || _try!(rowlist, jmatch, imatch, jmatch[v], visited)
                jmatch[v] = u
                imatch[u] = v
                return true
            end
        end
    end
    return false
end

# Iterative augmenting-path DFS (same traversal/marking order as the recursive
# Kuhn step, without deep recursion on large grid graphs).
function _try_iter!(rowlist, jmatch, imatch, start::Int, visited)
    ustack = Int[start]
    istack = Int[1]
    p_row = Int[]
    p_col = Int[]
    while !isempty(ustack)
        u = ustack[end]
        i = istack[end]
        if i <= length(rowlist[u])
            v = rowlist[u][i]
            istack[end] = i + 1
            visited[v] && continue
            visited[v] = true
            push!(p_row, u)
            push!(p_col, v)
            nu = jmatch[v]
            if nu == 0
                for t in 1:length(p_row)
                    jmatch[p_col[t]] = p_row[t]
                    imatch[p_row[t]] = p_col[t]
                end
                return true
            else
                push!(ustack, nu)
                push!(istack, 1)
            end
        else
            pop!(ustack)
            pop!(istack)
            if !isempty(p_col) && length(p_col) >= length(ustack)
                pop!(p_row)
                pop!(p_col)
            end
        end
    end
    return false
end

function _max_matching(S::SparseMatrixCSC)
    n = size(S, 1)
    m = size(S, 2)
    rowlist = [Int[] for _ in 1:n]
    @inbounds for j in 1:m
        for t in S.colptr[j]:(S.colptr[j + 1] - 1)
            push!(rowlist[S.rowval[t]], j)
        end
    end
    jmatch = fill!(Vector{Int}(undef, m), zero(Int))
    imatch = fill!(Vector{Int}(undef, n), zero(Int))
    # cheap greedy initialization
    for i in 1:n
        for j in rowlist[i]
            if jmatch[j] == 0
                jmatch[j] = i
                imatch[i] = j
                break
            end
        end
    end
    # DFS augmenting paths
    for i in 1:n
        if imatch[i] == 0
            visited = falses(m)
            _try_iter!(rowlist, jmatch, imatch, i, visited)
        end
    end
    return imatch, jmatch
end

# --- Strongly connected components (Tarjan) -----------------------------------

# Returns the SCCs in *reverse* topological order (sinks first).
# Tarjan DFS step. Top-level (not a nested closure) so the self-recursion is not
# boxed; the shared visit counter is a `Ref` so it is mutated, not reassigned
# (a reassigned captured `Int` would also become a `Core.Box`).
function _visit!(index, lowlink, onstack, stack, comps, counter::Base.RefValue{Int}, adj, v)
    index[v] = lowlink[v] = counter[]
    counter[] += 1
    push!(stack, v)
    onstack[v] = true
    for w in adj[v]
        if index[w] == 0
            _visit!(index, lowlink, onstack, stack, comps, counter, adj, w)
            lowlink[v] = min(lowlink[v], lowlink[w])
        elseif onstack[w]
            lowlink[v] = min(lowlink[v], index[w])
        end
    end
    if lowlink[v] == index[v]
        comp = Int[]
        while true
            w = pop!(stack)
            onstack[w] = false
            push!(comp, w)
            w == v && break
        end
        push!(comps, comp)
    end
end

function _visit_iter!(
    index, lowlink, onstack, stack, comps, counter::Base.RefValue{Int}, adj, v0::Int
)
    frame_v = Int[v0]
    frame_i = Int[0]
    index[v0] = counter[]
    lowlink[v0] = counter[]
    counter[] += 1
    push!(stack, v0)
    onstack[v0] = true
    while !isempty(frame_v)
        v = frame_v[end]
        i = frame_i[end]
        nbrs = adj[v]
        if i < length(nbrs)
            w = nbrs[i + 1]
            frame_i[end] = i + 1
            if index[w] == 0
                index[w] = counter[]
                lowlink[w] = counter[]
                counter[] += 1
                push!(stack, w)
                onstack[w] = true
                push!(frame_v, w)
                push!(frame_i, 0)
            elseif onstack[w] && index[w] < lowlink[v]
                lowlink[v] = index[w]
            end
        else
            pop!(frame_v)
            pop!(frame_i)
            if lowlink[v] == index[v]
                comp = Int[]
                while true
                    w = pop!(stack)
                    onstack[w] = false
                    push!(comp, w)
                    w == v && break
                end
                push!(comps, comp)
            end
            if !isempty(frame_v)
                p = frame_v[end]
                if lowlink[v] < lowlink[p]
                    lowlink[p] = lowlink[v]
                end
            end
        end
    end
    return nothing
end

function _strong_components(n::Int, adj::Vector{Vector{Int}})
    index = fill!(Vector{Int}(undef, n), zero(Int))
    lowlink = fill!(Vector{Int}(undef, n), zero(Int))
    onstack = falses(n)
    stack = Int[]
    comps = Vector{Vector{Int}}()
    counter = Ref(1)
    for v in 1:n
        index[v] == 0 &&
            _visit_iter!(index, lowlink, onstack, stack, comps, counter, adj, v)
    end
    return comps
end

# --- Dulmage-Mendelsohn block-triangular form ---------------------------------

# Returns (p, q, blkrows) such that A[p, q] is block upper-triangular with
# square diagonal blocks. Throws if A is structurally singular.
function _btf(A::SparseMatrixCSC)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("BTF requires a square matrix"))
    imatch, jmatch = _max_matching(A)
    # structurally singular: the factorization fails at pivot `sprank + 1`
    all(i -> i != 0, imatch) || throw(SingularException(count(!=(0), imatch) + 1))

    # directed graph on columns: edge mc -> c for each nonzero A[i, c] where
    # mc = imatch[i] (the matched column of row i).
    adj = [Int[] for _ in 1:n]
    @inbounds for c in 1:n
        for t in A.colptr[c]:(A.colptr[c + 1] - 1)
            push!(adj[imatch[A.rowval[t]]], c)
        end
    end
    comps = _strong_components(n, adj)
    reverse!(comps)   # topological order (sources first)

    q = Int[]
    blkrows = UnitRange{Int}[]
    start = 1
    for comp in comps
        append!(q, comp)
        push!(blkrows, start:(start + length(comp) - 1))
        start += length(comp)
    end
    p = [jmatch[q[i]] for i in 1:n]
    return p, q, blkrows
end

# --- Row+column permutation helper --------------------------------------------

# B = A[p, q]: B[i, j] = A[p[i], q[j]].
function _permute_rows_cols(A::SparseMatrixCSC, p::Vector{Int}, q::Vector{Int})
    n = A.n
    ip = invperm(p)
    colptr = zeros(Int, n + 1)
    @inbounds for j in 1:n
        c = q[j]
        colptr[j + 1] = colptr[j] + (A.colptr[c + 1] - A.colptr[c])
    end
    rowval = Vector{Int}(undef, colptr[n + 1])
    nzval = Vector{eltype(A)}(undef, colptr[n + 1])
    @inbounds for j in 1:n
        c = q[j]
        for t in A.colptr[c]:(A.colptr[c + 1] - 1)
            idx = colptr[j] + (t - A.colptr[c]) + 1
            rowval[idx] = ip[A.rowval[t]]
            nzval[idx] = A.nzval[t]
        end
    end
    colptr .+= 1
    # sort each column in place, reusing two scratch buffers (no per-column
    # sortperm/copy allocation).
    ord = Vector{Int}(undef, n)
    ord2 = Vector{Int}(undef, n)
    @inbounds for j in 1:n
        c0 = colptr[j]
        c1 = colptr[j + 1] - 1
        len = c1 - c0 + 1
        len <= 1 && continue
        sortperm!(view(ord, 1:len), view(rowval, c0:c1))
        copyto!(view(ord2, 1:len), view(ord, 1:len))
        Base.permute!(view(rowval, c0:c1), view(ord, 1:len))
        Base.permute!(view(nzval, c0:c1), view(ord2, 1:len))
    end
    return _csc_sort_rows!(n, n, colptr, rowval, nzval)
end

# --- Block-local submatrix ----------------------------------------------------

# Diagonal block B[r, r] re-indexed to 1:length(r); for the full-matrix block
# (single SCC) this is just B itself (no copy).
function _block_submatrix(B::SparseMatrixCSC, r::UnitRange{Int})
    first(r) == 1 && last(r) == size(B, 1) && return B
    w = length(r)
    f = first(r)
    l = last(r)
    I = Int[]
    J = Int[]
    V = eltype(B)[]
    @inbounds for j in r
        jj = j - f + 1
        for t in B.colptr[j]:(B.colptr[j + 1] - 1)
            i = B.rowval[t]
            if f <= i <= l
                push!(I, i - f + 1)
                push!(J, jj)
                push!(V, B.nzval[t])
            end
        end
    end
    return _csc_from_coo(w, w, I, J, V)
end

# Symmetric pattern A ∪ A' with unit values (for AMD, which only reads structure).
# Built directly as sorted CSC: transpose the pattern in O(nnz), then merge each
# column with its transpose column (deduplicating) in linear time — no COO
# sorting pass or per-entry pushes.
function _structural_sym(A::SparseMatrixCSC)
    G, _ = _structural_sym_deg(A)
    return G
end

# Same as `_structural_sym`, additionally returning each column's off-diagonal
# degree (the symmetric graph degree) so AMD can skip its own deduplicating
# degree-count pass on the freshly built pattern.
function _structural_sym_deg(A::SparseMatrixCSC)
    n = A.n
    cp = A.colptr
    rv = A.rowval
    nzA = length(rv)
    # Transpose pattern At: scan columns j ascending so each column of At is
    # already sorted by row j.
    rcnt = fill!(Vector{Int}(undef, n), 0)
    @inbounds for p in 1:nzA
        rcnt[rv[p]] += 1
    end
    atp = Vector{Int}(undef, n + 1)
    atp[1] = 1
    @inbounds for i in 1:n
        atp[i + 1] = atp[i] + rcnt[i]
    end
    ati = Vector{Int}(undef, atp[n + 1] - 1)
    cur = copy(atp)
    @inbounds for j in 1:n
        for p in cp[j]:(cp[j + 1] - 1)
            r = rv[p]
            ati[cur[r]] = j
            cur[r] += 1
        end
    end
    # Merge A[:, j] and At[:, j] (both sorted) into G[:, j], deduplicating.
    gp = Vector{Int}(undef, n + 1)
    gp[1] = 1
    grow = Vector{Int}(undef, 2 * nzA)
    deg = Vector{Int}(undef, n)
    w = 0
    @inbounds for j in 1:n
        pa = cp[j]
        pae = cp[j + 1] - 1
        pb = atp[j]
        pbe = atp[j + 1] - 1
        last = 0
        dj = 0
        while pa <= pae || pb <= pbe
            if pb > pbe || (pa <= pae && rv[pa] < ati[pb])
                r = rv[pa]
                pa += 1
            elseif pa > pae || ati[pb] < rv[pa]
                r = ati[pb]
                pb += 1
            else
                r = rv[pa]
                pa += 1
                pb += 1
            end
            if r != last
                w += 1
                grow[w] = r
                last = r
                r != j && (dj += 1)
            end
        end
        deg[j] = dj
        gp[j + 1] = w + 1
    end
    resize!(grow, w)
    return _csc_sort_rows!(n, n, gp, grow, ones(Float64, w)), deg
end

# --- Scaling -----------------------------------------------------------------
#
# Sum scaling (KLU's default, and the classic equilibration of Curtis & Reid
# (1972) described in Davis (2006) §7.9): compute diagonals R and C so that each
# row and column of `Â = R·A·C` has sum of absolute values ~1 (R[i] = 1/row-sum,
# C[j] = 1/column-sum; empty/zero-sum rows and columns are left unscaled).
# Scaling the matrix before partial pivoting is what makes the pivot choice
# numerically reliable — Davis & Natarajan (2010) call it essential.
#
# The column sums are those of the row-scaled `R·A`, so `Â` has O(1) entries
# whatever the magnitude of `A` (scaling both sides by the sums of `A` itself
# gives `Â ~ 1/|A|`, which underflows to subnormals/zero for entries near
# `floatmax` and overflows for subnormal entries: a false `SingularException`
# or a NaN solve). For floating-point types the factors are the powers of two
# nearest below the reciprocal sums (as LAPACK's `geequb`), so the scaling is
# exact: it introduces no rounding (an exactly singular matrix stays exactly
# singular) and cannot overflow.
function _lu_scale(A::SparseMatrixCSC)
    n = A.n
    T = eltype(A)
    TR = real(T)
    R = fill!(Vector{T}(undef, n), one(T))
    C = fill!(Vector{T}(undef, n), one(T))
    rowsum = _lu_rowsums(A)
    @inbounds for i in 1:n
        iszero(rowsum[i]) || (R[i] = _inv_scale(rowsum[i]))
    end
    @inbounds for j in 1:n
        s = zero(TR)
        for p in A.colptr[j]:(A.colptr[j + 1] - 1)
            s += abs(A.nzval[p]) * real(R[A.rowval[p]])
        end
        iszero(s) || (C[j] = _inv_scale(s))
    end
    return R, C
end

# Symmetric scaling `Â = D·A·D` of the real symmetric `lu` fast path, with
# `D ≈ 1/√rowsum` (O(1) entries and exact, as `_lu_scale`).
function _lu_scale_symmetric(A::SparseMatrixCSC)
    T = eltype(A)
    D = fill!(Vector{T}(undef, A.n), one(T))
    rowsum = _lu_rowsums(A)
    @inbounds for i in 1:(A.n)
        iszero(rowsum[i]) || (D[i] = _inv_sqrt_scale(rowsum[i]))
    end
    return D
end

function _lu_rowsums(A::SparseMatrixCSC)
    rowsum = fill!(Vector{real(eltype(A))}(undef, A.n), zero(real(eltype(A))))
    @inbounds for j in 1:(A.n)
        for p in A.colptr[j]:(A.colptr[j + 1] - 1)
            rowsum[A.rowval[p]] += abs(A.nzval[p])
        end
    end
    return rowsum
end

# Scale factor for a positive sum `s`: the power of two `2^-e` with
# `s·2^-e ∈ [1, 2)`, its exponent clamped to the finite range (a sum that
# overflowed, from entries near `floatmax`, or a subnormal sum still gives a
# finite, nonzero, exact factor). Other scalar types use `1/s`.
function _inv_scale(s::AbstractFloat)
    emax = exponent(floatmax(s))
    isinf(s) && return ldexp(one(s), -emax)
    return ldexp(one(s), clamp(-exponent(s), -emax, emax))
end
_inv_scale(s::Real) = inv(s)
# `≈ 1/√s` as a power of two (`s·d² ∈ [1, 4)`).
function _inv_sqrt_scale(s::AbstractFloat)
    emax = exponent(floatmax(s))
    isinf(s) && return ldexp(one(s), -cld(emax, 2))
    return ldexp(one(s), clamp(-fld(exponent(s), 2), -emax, emax))
end
_inv_sqrt_scale(s::Real) = inv(sqrt(s))

# Â = R·A·C (only the values change; the pattern is untouched).
function _scale_matrix(A::SparseMatrixCSC, R, C)
    nzval = similar(A.nzval)
    @inbounds for j in 1:A.n
        cj = C[j]
        for p in A.colptr[j]:(A.colptr[j + 1] - 1)
            nzval[p] = A.nzval[p] * R[A.rowval[p]] * cj
        end
    end
    return _csc_sorted(A.m, A.n, copy(A.colptr), copy(A.rowval), nzval)
end

# Fused Â[:, q] = (R·A·C)[:, q] in one pass (values + column permutation),
# avoiding the two separate matrix copies of `_scale_matrix` followed by
# `_permute_columns` in fresh LU factorizations.
function _scale_permute_columns(A::SparseMatrixCSC, R, C, q::Vector{Int})
    n = A.n
    ident = true
    @inbounds for k in 1:n
        if q[k] != k
            ident = false
            break
        end
    end
    if ident
        return _scale_matrix(A, R, C)
    end
    colptr = Vector{Int}(undef, n + 1)
    colptr[1] = 1
    @inbounds for k in 1:n
        c = q[k]
        colptr[k + 1] = colptr[k] + (A.colptr[c + 1] - A.colptr[c])
    end
    nnzA = colptr[n + 1] - 1
    rowval = Vector{Int}(undef, nnzA)
    nzval = Vector{eltype(A)}(undef, nnzA)
    @inbounds for k in 1:n
        c = q[k]
        cj = C[c]
        dst = colptr[k]
        p0 = A.colptr[c]
        for p in p0:(A.colptr[c + 1] - 1)
            r = A.rowval[p]
            rowval[dst] = r
            nzval[dst] = A.nzval[p] * R[r] * cj
            dst += 1
        end
    end
    return _csc_sorted(A.m, n, colptr, rowval, nzval)
end

# --- KLU factorization --------------------------------------------------------

# Large BTF diagonal blocks are factored with the dense-frontal multifrontal
# kernel (BLAS-3) rather than Gilbert–Peierls — but *only* when the block's factor
# is dense (ill-structured). Multifrontal's BLAS-3 frontals only amortize when the
# fill is dense; on sparse-fill (structured) blocks — 2D/3D grids, banded — the
# left-looking Gilbert–Peierls kernel is ~100× faster. Small blocks (and incomplete
# LU, `tol > 0`) keep the reference Gilbert–Peierls kernel.
const _KLU_BLOCK_FRONTAL_MIN = 64

# Small dense BTF blocks (e.g. circuit/FEM node blocks) are factored with the
# native dense partial-pivoting kernel directly, skipping symbolic/ordering and
# sparse-factor conversion overhead. Columns are taken in `qb` order, matching
# `Bk[:, qb]`; the returned factor has identity q/iq like the sparse block path.
function _klu_dense_block_lu(Bk::SparseMatrixCSC{T}, qb::Vector{Int}) where {T}
    n = size(Bk, 1)
    M = fill!(Matrix{T}(undef, n, n), zero(T))
    @inbounds for j in 1:n
        src = qb[j]
        for p in Bk.colptr[src]:(Bk.colptr[src + 1] - 1)
            M[Bk.rowval[p], j] = Bk.nzval[p]
        end
    end
    rows = collect(1:n)
    _tall_lu!(M, rows, n, true)
    ntri = n * (n + 1) ÷ 2
    Lnz = Vector{T}(undef, ntri)
    Unz = Vector{T}(undef, ntri)
    kL = 0
    kU = 0
    @inbounds for j in 1:n
        Lnz[kL + 1] = one(T)
        kL += 1
        for i in (j + 1):n
            Lnz[kL + 1] = M[i, j]
            kL += 1
        end
        for i in 1:j
            Unz[kU + 1] = M[i, j]
            kU += 1
        end
    end
    L = SparseMatrixCSC{T}(:lower, n, n, Lnz)
    U = SparseMatrixCSC{T}(:upper, n, n, Unz)
    id = collect(1:n)
    return LuFactor(L, U, rows, invperm(rows), id, id)
end

function _klu_block_lu(
    Bkp::SparseMatrixCSC{T},
    tol::Real,
    Bk::Union{Nothing,SparseMatrixCSC}=nothing,
    qb::Union{Nothing,Vector{Int}}=nothing,
) where {T}
    n = size(Bkp, 1)
    if tol <= 0 &&
        Bk !== nothing &&
        qb !== nothing &&
        (T === Float64 || T === Float32) &&
        size(Bk, 1) == n &&
        _is_symmetric_roundoff(Bk)
        # Symmetric positive-definite block: try the sparse Cholesky supernodal
        # backend with the block's column ordering, then split Lc·Lcᵀ into LU
        # factors of the already-column-permuted block `Bkp = Bk[:, qb]`.
        try
            ipb = invperm(qb)
            Bq = _permute_sym_cached(Bk, qb, ipb)
            symb = symbolic(Bq; supernode_min=16, relax=true, relax_fill=0.5)
            Fc = baspacho_cholesky(Bq, symb, qb, false, true, :auto)
            Lf = _chol_supernodal_to_lu(Fc, n)
            id = collect(1:n)
            return LuFactor(Lf.L, Lf.U, Lf.p, Lf.ip, id, id)
        catch err
            err isa PosDefException || rethrow()
        end
    end
    if tol <= 0 && n >= _KLU_BLOCK_FRONTAL_MIN
        # Route to the dense-frontal multifrontal kernel only when the block's
        # factor will be dense. A full symbolic factorization (the previous
        # `sum(symbolic(Bkp).colcount)`) is wasteful — it is O(nnz) work thrown
        # away before the real factorization — so use the initial density, which
        # predicts the fill well enough (cf. `_auto_lu_method`).
        nnz(Bkp) * 8 >= n * (n + 1) && return multifrontal_lu(Bkp, tol, :full)
    end
    return gilbert_peierls_lu(Bkp, tol)
end

"""
    klu_factor(A, tol = 0.0, enabled = false, R = ..., C = ...; ordering = :amd, perm = nothing) -> KluFactor

Sparse LU factorization of the square matrix `A` in block-triangular form
(KLU-style): `A[p, q]` is block upper-triangular, and each diagonal block is
factored as `L * U` with an ordering applied within each block to reduce fill.
Entries of `L` smaller than `tol` in magnitude are dropped.

# Custom ordering (`ordering` / `perm`)
KLU's outer block-triangular decomposition `A[p, q]` (BTF) is determined by the
structure. Within each BTF diagonal block:
- `ordering = :amd` (default) / `:auto` / `:colamd` uses the per-block
  fill-reducing AMD ordering (the KLU default);
- `ordering = :natural` keeps the natural block-local column order;
- an explicit `perm = p` (1-based `p[new] = old`, length `n`; also
  `ordering = p` or `ordering = :user` / `:custom` / `:perm` with `perm`)
  orders each block's columns by their rank in `p` (ascending position of the
  corresponding original column in `p`), overriding block AMD. The returned
  factor stores the resulting inverse per-block orders in `F.blkiq`; `F.q`
  remains the BTF column permutation. Use a non-KLU LU method when an exact
  global `F.q == p` is required.
"""
function klu_factor(
    A::SparseMatrixCSC, tol::Real, enabled::Bool, R, C; ordering=:amd, perm=nothing
)
    A.dense && (A = SparseMatrixCSC(Matrix(A)))
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("LU requires a square matrix"))
    if perm === nothing && ordering isa Symbol
        an = _klu_analyze_cached(A; ordering=ordering, perm=nothing)
        B = _permute_rows_cols(A, an.p, an.q)
        blkiq = Vector{Vector{Int}}(undef, length(an.blkiq))
        @inbounds for k in eachindex(an.blkiq)
            blkiq[k] = copy(an.blkiq[k])
        end
        return _klu_factorize(
            B, copy(an.p), copy(an.q), an.blkrows, blkiq, tol, enabled, R, C
        )
    end
    p, q, blkrows = _btf(A)
    B = _permute_rows_cols(A, p, q)   # permuted once, shared by the two phases
    blkiq = _klu_block_orders(B, blkrows, q, ordering, perm)
    return _klu_factorize(B, p, q, blkrows, blkiq, tol, enabled, R, C)
end

# Internal pattern-keyed cached KLU analysis (read-only cached vectors; callers
# that expose them in a factor must copy first).
function _klu_analyze_cached(A::SparseMatrixCSC; ordering=:amd, perm=nothing)
    if perm === nothing && ordering isa Symbol
        tag = (:klu_analyze, ordering)
        hit = _cache_get(_KLU_ANALYSIS_CACHE, A, tag)
        hit !== nothing && return hit::KluAnalysis
        an = klu_analyze(A; ordering=ordering, perm=perm)
        _cache_put!(_KLU_ANALYSIS_CACHE, A, tag, an)
        return an
    end
    return klu_analyze(A; ordering=ordering, perm=perm)
end

# Per-block AMD orderings of the BTF (pattern-only, reusable across values).
# `B = A[p, q]` is the already-permuted block-triangular matrix.
function _klu_block_amd(B::SparseMatrixCSC, blkrows)
    blkiq = Vector{Vector{Int}}(undef, length(blkrows))
    for (k, r) in enumerate(blkrows)
        Bk = _block_submatrix(B, r)
        # `_lu_order` applies the natural-fill heuristic: for already-well-ordered
        # blocks (banded, near-diagonal) it returns the natural order, skipping the
        # AMD cost entirely; otherwise it returns the AMD permutation.
        blkiq[k] = invperm(_lu_order(Bk))
    end
    return blkiq
end

# Per-block orderings honoring a custom global column preference `perm`
# (1-based `p[new] = old` on A's columns; `q` is the BTF column permutation so
# B column `j` is original column `q[j]`). Returns `blkiq[k] = invperm(qb)`
# where `qb` sequences block k's local columns by ascending position in `perm`.
function _klu_block_custom(B::SparseMatrixCSC, blkrows, q::Vector{Int}, perm::Vector{Int})
    n = size(B, 1)
    rank = invperm(perm) # rank[old_col] = position (1-based) in the user order
    blkiq = Vector{Vector{Int}}(undef, length(blkrows))
    for (k, r) in enumerate(blkrows)
        w = length(r)
        # B local column jj (1..w) is original A column q[r[1] + jj - 1].
        keys = Vector{Int}(undef, w)
        @inbounds for jj in 1:w
            keys[jj] = rank[q[r[1] + jj - 1]]
        end
        qb = sortperm(keys)          # qb[new] = old local column
        blkiq[k] = invperm(qb)
    end
    return blkiq
end

function _klu_block_orders(B::SparseMatrixCSC, blkrows, q::Vector{Int}, ordering, perm)
    n = size(B, 1)
    ord, p = _normalize_order(ordering, perm, n)
    p !== nothing && return _klu_block_custom(B, blkrows, q, p)
    if ord === :amd || ord === :auto || ord === :colamd
        return _klu_block_amd(B, blkrows)
    elseif ord === :natural
        return [collect(1:length(r)) for r in blkrows]
    else
        throw(
            ArgumentError(
                "unknown KLU column ordering :$ord; use :amd, :auto, :colamd, :natural, :user/:custom with perm, or pass `perm`",
            ),
        )
    end
end

# Core KLU numeric phase given the (reusable) BTF and per-block orderings.
# `B = A[p, q]` is the already-permuted block-triangular matrix.
function _klu_factorize(B::SparseMatrixCSC, p, q, blkrows, blkiq, tol, enabled, R, C)
    n = size(B, 1)
    T = eltype(B)

    blkind = fill!(Vector{Int}(undef, n), zero(Int))
    for (k, r) in enumerate(blkrows)
        blkind[r] .= k
    end

    # strictly upper-block coupling (block(row) < block(col))
    oI = Int[]
    oJ = Int[]
    oV = T[]
    @inbounds for j in 1:n
        kj = blkind[j]
        for t in B.colptr[j]:(B.colptr[j + 1] - 1)
            i = B.rowval[t]
            if blkind[i] < kj
                push!(oI, i)
                push!(oJ, j)
                push!(oV, B.nzval[t])
            end
        end
    end
    offB = _csc_from_coo(n, n, oI, oJ, oV)

    # The BTF diagonal blocks are mutually independent; factor them in parallel
    # only when there is enough multi-block work to amortize dispatch (matches
    # Zig's KLU block-work gate; tiny block-diagonal matrices stay serial).
    blocks = Vector{LuFactor{T}}(undef, length(blkrows))
    nb = length(blkrows)
    use_parallel = false
    if enabled && nb > 1
        total_work = 0
        max_work = 0
        @inbounds for k in 1:nb
            r = blkrows[k]
            w = length(r)
            f = first(r)
            l = last(r)
            nnzd = 0
            for j in r
                for t in B.colptr[j]:(B.colptr[j + 1] - 1)
                    i = B.rowval[t]
                    (f <= i <= l) && (nnzd += 1)
                end
            end
            wk = w * nnzd
            total_work += wk
            wk > max_work && (max_work = wk)
        end
        use_parallel = total_work >= 131072 && max_work >= 32768
    end
    if use_parallel
        _parfor(1:nb, true) do k
            r = blkrows[k]
            Bk = _block_submatrix(B, r)
            qb = invperm(blkiq[k])
            if tol <= 0 && length(r) <= 32 && nnz(Bk) == length(r) * length(r)
                blocks[k] = _klu_dense_block_lu(Bk, qb)
            else
                Bkp = _permute_columns_cached(Bk, qb)
                blocks[k] = _klu_block_lu(Bkp, tol, Bk, qb)
            end
        end
    else
        for k in 1:nb
            r = blkrows[k]
            Bk = _block_submatrix(B, r)
            qb = invperm(blkiq[k])
            if tol <= 0 && length(r) <= 32 && nnz(Bk) == length(r) * length(r)
                blocks[k] = _klu_dense_block_lu(Bk, qb)
            else
                Bkp = _permute_columns_cached(Bk, qb)
                blocks[k] = _klu_block_lu(Bkp, tol, Bk, qb)
            end
        end
    end

    return KluFactor{T}(n, blocks, p, q, invperm(q), blkrows, offB, blkiq, R, C)
end

"""
    klu_analyze(A; ordering = :amd, perm = nothing) -> KluAnalysis

Precompute the block-triangular-form (BTF) decomposition and the per-block
orderings — the pattern-only symbolic phase of the KLU factorization — for
reuse across numeric `klu_factorize` calls with the same sparsity pattern
(e.g. a Newton/time-stepping loop).

`ordering`/`perm` have the same KLU semantics as in `lu(...; method=:klu)`:
`:amd`/`:auto`/`:colamd` use per-block AMD, `:natural` keeps block-local
natural order, and an explicit `perm = p` (1-based `p[new] = old` over the
columns of `A`, or `ordering = p` / `:user` + `perm`) sequences each BTF
diagonal block by ascending rank in `p`. The resolved per-block inverse orders
are stored in the returned analysis (`an.blkiq`) and reused unchanged by every
`klu_factorize(an, A)` call and `Refactorization(...; method=:klu)` plan.
"""
function klu_analyze(A::AbstractMatrix; ordering=:amd, perm=nothing)
    S = A isa SparseMatrixCSC ? A : SparseMatrixCSC(A) # COV_EXCL_LINE
    S.dense && (S = SparseMatrixCSC(Matrix(S)))
    size(S, 1) == size(S, 2) || throw(DimensionMismatch("KLU requires a square matrix")) # COV_EXCL_LINE
    p, q, blkrows = _btf(S) # COV_EXCL_LINE
    blkiq = _klu_block_orders(_permute_rows_cols(S, p, q), blkrows, q, ordering, perm) # COV_EXCL_LINE
    return KluAnalysis(p, q, blkrows, blkiq, copy(S.colptr), copy(S.rowval)) # COV_EXCL_LINE
end

function _klu_validate_pattern(an::KluAnalysis, S::SparseMatrixCSC)
    size(S, 1) == size(S, 2) || throw(DimensionMismatch("KLU requires a square matrix"))
    n = length(an.p)
    size(S, 1) == n || throw(
        DimensionMismatch(
            "KLU analysis is for a $n×$n matrix; got $(size(S, 1))×$(size(S, 2))"
        ),
    )
    (
        length(S.colptr) == length(an.colptr) &&
        S.colptr == an.colptr &&
        S.rowval == an.rowval
    ) || throw(
        ArgumentError(
            "KLU analysis pattern does not match the new matrix; call klu_analyze again after changing the sparsity pattern",
        ),
    )
    return nothing
end

"""
    klu_factorize(an::KluAnalysis, A; check = true, tol = 0.0, parallel = :auto, scale = true)

Numeric KLU factorization reusing the BTF + per-block orderings precomputed by
`klu_analyze`. `check` (`false` returns a `FailedSparseFactor` for a singular
matrix), `scale` (KLU's default sum scaling) and `tol` mirror `lu`.
"""
function klu_factorize(
    an::KluAnalysis,
    A::AbstractMatrix;
    check::Bool=true,
    tol::Real=0.0,
    parallel=:auto,
    scale::Bool=true,
)
    check || return _unchecked(SingularException, size(A, 1), eltype(A)) do
        return klu_factorize(an, A; tol=tol, parallel=parallel, scale=scale)
    end
    _resolve_serial(parallel, "KLU")
    S = A isa SparseMatrixCSC ? A : SparseMatrixCSC(A)
    S.dense && (S = SparseMatrixCSC(Matrix(S)))
    _check_entries(S)
    _klu_validate_pattern(an, S)
    T = eltype(S)
    if scale
        R, C = _lu_scale(S)
        S = _scale_matrix(S, R, C)
    else
        R = C = ones(T, size(S, 1))
    end
    return _klu_factorize(
        _permute_rows_cols(S, an.p, an.q),
        an.p,
        an.q,
        an.blkrows,
        an.blkiq,
        tol,
        _resolve_parallel(parallel),
        R,
        C,
    )
end

# --- KLU solves ---------------------------------------------------------------

# In-place block solve for a KLU diagonal block (a LuFactor over `len` columns):
# `rhs[1:len]` enters as the right-hand side and leaves as the block solution.
# Mirrors `ldiv!(::LuFactor, ...)` without per-block vector allocations.
function _klu_block_solve_inplace!(rhs, work, blk::LuFactor, len::Int)
    T = eltype(rhs)
    R = blk.R
    C = blk.C
    @inbounds for i in 1:len
        rhs[i] *= R[i]
    end
    p = blk.p
    @inbounds for i in 1:len
        work[i] = rhs[p[i]]
    end
    L = blk.L
    U = blk.U
    if L.dense
        if L.triangular === :lower && U.triangular === :upper && L.m == len && U.m == len
            Lz = L.nzval
            Uz = U.nzval
            @inbounds for j in 1:len
                yj = work[j]
                jb = ((j - 1) * (2len - j + 2)) >> 1
                lr = len - j
                @simd for t in 1:lr
                    i = j + t
                    work[i] = muladd(-Lz[jb + t + 1], yj, work[i])
                end
            end
            @inbounds for j in len:-1:1
                jb = ((j - 1) * j) >> 1
                diag = Uz[jb + j]
                iszero(diag) && throw(SingularException(j))
                xj = work[j] / diag
                work[j] = xj
                lr = j - 1
                @simd for i in 1:lr
                    work[i] = muladd(-Uz[jb + i], xj, work[i])
                end
            end
        else
            ML = Matrix(L)
            MU = Matrix(U)
            ldiv!(lower(ML), view(work, 1:len))
            ldiv!(upper(MU), view(work, 1:len))
        end
    else
        Lp = L.colptr
        Li = L.rowval
        Lx = L.nzval
        Up = U.colptr
        Ui = U.rowval
        Ux = U.nzval
        @inbounds for j in 1:len
            yj = work[j]
            q = Lp[j] + 1
            q1 = Lp[j + 1] - 1
            while q + 3 <= q1
                r0 = Li[q]
                r1 = Li[q + 1]
                r2 = Li[q + 2]
                r3 = Li[q + 3]
                work[r0] = muladd(-Lx[q], yj, work[r0])
                work[r1] = muladd(-Lx[q + 1], yj, work[r1])
                work[r2] = muladd(-Lx[q + 2], yj, work[r2])
                work[r3] = muladd(-Lx[q + 3], yj, work[r3])
                q += 4
            end
            while q <= q1
                work[Li[q]] = muladd(-Lx[q], yj, work[Li[q]])
                q += 1
            end
        end
        @inbounds for j in len:-1:1
            qlast = Up[j + 1] - 1
            xj = work[j] / Ux[qlast]
            work[j] = xj
            q = Up[j]
            q1 = qlast - 1
            while q + 3 <= q1
                r0 = Ui[q]
                r1 = Ui[q + 1]
                r2 = Ui[q + 2]
                r3 = Ui[q + 3]
                work[r0] = muladd(-Ux[q], xj, work[r0])
                work[r1] = muladd(-Ux[q + 1], xj, work[r1])
                work[r2] = muladd(-Ux[q + 2], xj, work[r2])
                work[r3] = muladd(-Ux[q + 3], xj, work[r3])
                q += 4
            end
            while q <= q1
                work[Ui[q]] = muladd(-Ux[q], xj, work[Ui[q]])
                q += 1
            end
        end
    end
    qp = blk.q
    @inbounds for k in 1:len
        rhs[qp[k]] = work[k]
    end
    @inbounds for i in 1:len
        rhs[i] *= C[i]
    end
    return nothing
end

function ldiv!(F::KluFactor, b::AbstractVector; parallel=:auto)
    _resolve_serial(parallel, "the sparse solve")
    n = F.n
    _check_rhs_rows(n, b)
    T = eltype(b)
    R = F.R
    C = F.C
    maxblk = 1
    for r in F.blkrows
        length(r) > maxblk && (maxblk = length(r))
    end
    sbuf = _acquire_scratch(T, :klu_solve, 3 * n + 2 * maxblk)
    bp = view(sbuf, 1:n)
    z = view(sbuf, (n + 1):(2n))
    w = view(sbuf, (2n + 1):(3n))
    tmp = view(sbuf, (3n + 1):(3n + maxblk))
    work = view(sbuf, (3n + maxblk + 1):(3n + 2maxblk))
    @inbounds for i in 1:n
        w[i] = zero(T)
    end
    p = F.p
    # Fuse row scaling into the permutation gather: bp[i] = R[p[i]]·b[p[i]].
    @inbounds for i in 1:n
        row = p[i]
        bp[i] = b[row] * R[row]
    end
    offp = F.offB.colptr
    offi = F.offB.rowval
    offv = F.offB.nzval
    @inbounds for k in length(F.blkrows):-1:1
        r = F.blkrows[k]
        r0 = first(r)
        len = length(r)
        @simd for i in 1:len
            pos = r0 + i - 1
            tmp[i] = bp[pos] - w[pos]
        end
        _klu_block_solve_inplace!(tmp, work, F.blocks[k], len)
        iq = F.blkiq[k]
        for jj in 1:len
            z[r0 + jj - 1] = tmp[iq[jj]]
        end
        # propagate this block's solution into the coupling of earlier blocks
        for j in r
            zj = z[j]
            iszero(zj) && continue
            t = offp[j]
            t1 = offp[j + 1] - 1
            while t + 3 <= t1
                o0 = offi[t]
                o1 = offi[t + 1]
                o2 = offi[t + 2]
                o3 = offi[t + 3]
                w[o0] = muladd(offv[t], zj, w[o0])
                w[o1] = muladd(offv[t + 1], zj, w[o1])
                w[o2] = muladd(offv[t + 2], zj, w[o2])
                w[o3] = muladd(offv[t + 3], zj, w[o3])
                t += 4
            end
            while t <= t1
                o0 = offi[t]
                w[o0] = muladd(offv[t], zj, w[o0])
                t += 1
            end
        end
    end
    iqperm = F.iq
    @inbounds for i in 1:n
        b[i] = z[iqperm[i]] * C[i]
    end
    _release_scratch!(T, :klu_solve, sbuf)
    return b
end

function ldiv!(F::KluFactor, B::AbstractMatrix; parallel=:auto)
    enabled = _resolve_parallel(parallel)
    _parfor(1:size(B, 2), enabled) do c
        return ldiv!(F, view(B, :, c))
    end
    return B
end

function Base.:\(F::KluFactor, b::AbstractVecOrMat; parallel=:auto)
    return ldiv!(F, _promote_rhs(F, b); parallel=parallel)
end

perm(F::KluFactor) = F.p
q(F::KluFactor) = F.q
colperm(F::KluFactor) = F.q
colperm(an::KluAnalysis) = an.q
# `F.Rs` is the row scaling (the Jabr field `F.R`), as SparseArrays' `UmfpackLU`.
function Base.getproperty(F::KluFactor, s::Symbol)
    s === :Rs && return getfield(F, :R)
    return getfield(F, s)
end

Base.size(F::KluFactor) = (F.n, F.n)
Base.size(F::KluFactor, d::Integer) = d == 1 || d == 2 ? F.n : 1

# `Matrix(F)` is the factored matrix `A`. `M = (R .* A .* C')[p, q]` is block
# upper-triangular: diagonal block `k` is the block LU's matrix with its columns
# gathered by `blkiq[k]`, and `offB` holds the strictly upper blocks.
function Base.Matrix(F::KluFactor)
    M = Matrix(F.offB)
    for (k, r) in enumerate(F.blkrows)
        M[r, r] .+= Matrix(F.blocks[k])[:, F.blkiq[k]]
    end
    return _lu_unscale(M, F.R, F.C, invperm(F.p), F.iq)
end

# `Aᴴ x = b` (or `Aᵀ`) in place for a `KluFactor` (see `_lu_adj_ldiv!`). `M` is
# block upper-triangular with diagonal blocks `Dₖ = Bₖ·Gₖᵀ` (`Bₖ` the block's
# LU, `Gₖ` the gather by `blkiq[k]`) and strictly upper blocks `offB`, so `Mᴴ`
# is solved block-forward: `yₖ = Bₖ⁻ᴴ·Gₖᵀ·(cₖ - offBᴴ·y)`.
function _klu_adj_ldiv!(F::KluFactor, b::AbstractVector, cj::Bool)
    n = F.n
    _check_rhs_rows(n, b)
    T = eltype(b)
    R = F.R
    C = F.C
    q = F.q
    p = F.p
    c = Vector{T}(undef, n)
    @inbounds for k in 1:n
        col = q[k]
        c[k] = b[col] * _cj(C[col], cj)
    end
    y = zeros(T, n)
    maxblk = maximum(length, F.blkrows; init=0)
    tmp = Vector{T}(undef, maxblk)
    offp = F.offB.colptr
    offi = F.offB.rowval
    offv = F.offB.nzval
    @inbounds for k in eachindex(F.blkrows)
        r = F.blkrows[k]
        r0 = first(r)
        len = length(r)
        iq = F.blkiq[k]
        for jj in 1:len
            j = r0 + jj - 1
            s = c[j]
            for t in offp[j]:(offp[j + 1] - 1)
                s -= _cj(offv[t], cj) * y[offi[t]]
            end
            tmp[iq[jj]] = s
        end
        blk = view(tmp, 1:len)
        _lu_adj_ldiv!(F.blocks[k], blk, cj)
        for i in 1:len
            y[r0 + i - 1] = blk[i]
        end
    end
    @inbounds for k in 1:n
        row = p[k]
        b[row] = y[k] * _cj(R[row], cj)
    end
    return b
end

Base.adjoint(F::KluFactor) = SparseAdjointFactor(F)
Base.transpose(F::KluFactor) = SparseTransposeFactor(F)

# `ldiv!`/`\` of the adjoint/transpose wrappers of the LU factors.
for (W, cj) in ((:SparseAdjointFactor, true), (:SparseTransposeFactor, false))
    @eval begin
        function ldiv!(
            A::$W{<:Any,<:Union{LuFactor,KluFactor}}, b::AbstractVector; parallel=:auto
        )
            _resolve_serial(parallel, "the sparse solve")
            F = A.parent
            return if F isa KluFactor
                _klu_adj_ldiv!(F, b, $cj)
            else
                _lu_adj_ldiv!(F, b, $cj)
            end
        end
        function ldiv!(
            A::$W{<:Any,<:Union{LuFactor,KluFactor}}, B::AbstractMatrix; parallel=:auto
        )
            _check_rhs_rows(size(A, 1), B)
            _parfor(1:size(B, 2), _resolve_parallel(parallel)) do c
                return ldiv!(A, view(B, :, c))
            end
            return B
        end
        function Base.:\(
            A::$W{<:Any,<:Union{LuFactor,KluFactor}}, b::AbstractVecOrMat; parallel=:auto
        )
            return ldiv!(A, _promote_rhs(A.parent, b); parallel=parallel)
        end
    end
end

function factor_nnz(F::KluFactor)
    s = nnz(F.offB)
    for blk in F.blocks
        s += nnz(blk.L) + nnz(blk.U)
    end
    return s
end
