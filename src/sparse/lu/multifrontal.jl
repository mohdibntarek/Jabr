# Multifrontal sparse LU with partial pivoting.
#
# The column elimination tree of AᴴA is partitioned into supernodes (maximal
# chains parent[k] == k+1). Each supernode owns a dense frontal matrix: its
# leading block is the supernode's diagonal block (columns f..l) plus the
# "external" rows below it, and its trailing columns are the ancestor columns
# reachable from those rows. A dense LU with partial pivoting (a "tall" LU over
# the leading columns, all arithmetic BLAS-3) produces one block of L and one of
# U, and the trailing Schur complement (contribution block) is extended-added
# into the parent supernode.

# Dense tall LU with partial pivoting over the leading `npiv` columns of the
# `nr × nc` matrix `F`, updating all `nr` rows. With `full == true` (dynamic
# pivoting, SuperLU-style) each pivot is the largest |entry| among rows `k..nr`,
# so a pivot may come from the external/displaced rows; with `full == false`
# pivoting is confined to the leading `npiv × npiv` diagonal block. `rows` is the
# global row list, permuted in place so the first `npiv` entries are the pivot
# rows.
function _tall_lu!(F::AbstractMatrix{T}, rows::Vector{Int}, npiv::Int, full::Bool) where {T}
    nr = size(F, 1)
    nc = size(F, 2)
    nr < npiv && throw(SingularException(npiv))
    hi = full ? nr : npiv
    @inbounds for k in 1:npiv
        piv = k
        amax = abs(F[k, k])
        for i in (k + 1):hi
            t = abs(F[i, k])
            t > amax && (amax=t; piv=i)
        end
        (isfinite(amax) && !iszero(amax)) || throw(SingularException(k))
        if piv != k
            @inbounds for j in 1:nc
                F[k, j], F[piv, j] = F[piv, j], F[k, j]
            end
            rows[k], rows[piv] = rows[piv], rows[k]
        end
        if T <: Real
            pivk = F[k, k]
            for i in (k + 1):nr
                lik = F[i, k] / pivk
                F[i, k] = lik
                for j in (k + 1):nc
                    F[i, j] = muladd(-lik, F[k, j], F[i, j])
                end
            end
        else
            for i in (k + 1):nr
                F[i, k] /= F[k, k]
                for j in (k + 1):nc
                    F[i, j] -= F[i, k] * F[k, j]
                end
            end
        end
    end
    return rows
end

# BLAS-3 version for the standard floating-point types: the native blocked LU on
# the leading block, BLAS trsm for the U top, and BLAS gemm for the trailing
# Schur complement. With `full == true` the native LU runs on the full tall
# `nr × npiv` block (partial pivoting over all `nr` rows, matching the generic
# loop) and the external/displaced rows' L entries are produced directly by it.
# With `full == false` it runs on the `npiv × npiv` diagonal block and the
# external rows are solved with a separate BLAS trsm (`rdiv!`).
function _tall_lu!(
    F::StridedMatrix{T}, rows::Vector{Int}, npiv::Int, full::Bool
) where {T<:BlasFloat}
    nr, nc = size(F)
    npiv == 0 && return rows
    nr < npiv && throw(SingularException(npiv))
    # Native blocked LU on the tall leading block (no host LAPACK calls).
    npivblock = full ? nr : npiv
    Mfront = view(F, 1:npivblock, 1:npiv)
    ipiv = Vector{Int}(undef, npiv)
    _blocked_lu!(Mfront, ipiv, min(128, max(1, npiv)))
    @inbounds for k in 1:npiv
        (isfinite(F[k, k]) && !iszero(F[k, k])) || throw(SingularException(k))
    end
    @inbounds for k in 1:npiv
        p = Int(ipiv[k])
        if p != k
            for j in (npiv + 1):nc
                F[k, j], F[p, j] = F[p, j], F[k, j]
            end
            rows[k], rows[p] = rows[p], rows[k]
        end
    end
    if nc > npiv
        ldiv!(unitlower(view(F, 1:npiv, 1:npiv)), view(F, 1:npiv, (npiv + 1):nc))
    end
    if nr > npiv
        if !full
            _rdiv_upper!(view(F, (npiv + 1):nr, 1:npiv), view(F, 1:npiv, 1:npiv))
        end
        if nc > npiv
            _smul!(
                view(F, (npiv + 1):nr, (npiv + 1):nc),
                view(F, (npiv + 1):nr, 1:npiv),
                view(F, 1:npiv, (npiv + 1):nc),
                -one(T),
                one(T),
            )
        end
    end
    return rows
    # Native column-oriented SIMD panel LU for small fronts.
    @inbounds for k in 1:npiv
        piv = k
        amax = abs(F[k, k])
        for i in (k + 1):hi
            t = abs(F[i, k])
            t > amax && (amax=t; piv=i)
        end
        (isfinite(amax) && !iszero(amax)) || throw(SingularException(k))
        if piv != k
            for j in 1:nc
                F[k, j], F[piv, j] = F[piv, j], F[k, j]
            end
            rows[k], rows[piv] = rows[piv], rows[k]
        end
        pivk = F[k, k]
        invp = inv(pivk)
        # A subnormal pivot has no finite reciprocal (as LAPACK's `getf2`,
        # divide instead; the multipliers are bounded by 1).
        if T <: Real && isfinite(invp)
            @simd for i in (k + 1):nr
                F[i, k] *= invp
            end
            for j in (k + 1):nc
                u = F[k, j]
                iszero(u) && continue
                @simd for i in (k + 1):nr
                    F[i, j] = muladd(-F[i, k], u, F[i, j])
                end
            end
        else
            for i in (k + 1):nr
                F[i, k] /= pivk
            end
            for j in (k + 1):nc
                u = F[k, j]
                iszero(u) && continue
                @simd for i in (k + 1):nr
                    F[i, j] -= F[i, k] * u
                end
            end
        end
    end
    return rows
end

# --- elimination-tree postorder for O(1) ancestor tests (Liu 1990; Davis 2006 §4.4) ---

# `pos[j]` is the postorder position of column j; the subtree of j occupies the
# contiguous interval [pos[j]-subsize[j]+1, pos[j]] (children precede parents).
function _etree_pos(parent::Vector{Int})
    n = length(parent)
    post = postorder(parent)
    pos = zeros(Int, n)
    @inbounds for k in 1:n
        pos[post[k]] = k
    end
    subsize = ones(Int, n)
    @inbounds for k in 1:n
        j = post[k]
        p = parent[j]
        p != 0 && (subsize[p] += subsize[j])
    end
    return pos, subsize
end

# `true` if `a` is a strict ancestor of `x` in the elimination tree — O(1)
# postorder interval containment, replacing the O(depth) parent-chain walk.
@inline function _is_ancestor(pos::Vector{Int}, subsize::Vector{Int}, a::Int, x::Int)
    px = pos[x]
    return px < pos[a] && px >= pos[a] - subsize[a] + 1
end

# Append the strict ancestors of column `x` (path to the root) to `C`.
@inline function _append_ancestors!(C::Vector{Int}, parent::Vector{Int}, x::Int)
    y = parent[x]
    @inbounds while y != 0
        push!(C, y)
        y = parent[y]
    end
    return C
end

# Column counts of the LU factor predicted from the column elimination tree of
# AᴴA (Liu 1990; Gilbert & Ng 1993): `colcount[j] = 1 + Σ_{c: parent[c]==j} colcount[c]`,
# an upper bound on the number of nonzeros in column j of L.
function _lu_colcounts(parent::Vector{Int})
    n = length(parent)
    children = etree_children(parent)
    colcount = ones(Int, n)
    post = postorder(parent)
    @inbounds for k in 1:n          # postorder: children precede parents
        j = post[k]
        for c in children[j]
            colcount[j] += colcount[c]
        end
    end
    return colcount
end

# Supernodes for LU: maximal chains parent[k]==k+1 of the column etree,
# amalgamated to a minimum width (Demmel, Eisenstat, Gilbert, Li & Liu 1999)
# so the dense frontal kernels amortize. Amalgamation is only valid across an
# *internal* etree break — the parent of a chain's last column must stay within
# the amalgamated range (parent[cl[i]] <= cl[i+1]) — otherwise the dynamic
# frontal assembly would miss the break column's entries.
# Zig `supernodeCap(n) = n >= 1024 ? 48 : 0`: long etree chains on 2D/3D grids
# otherwise become one 100-400-column dense supernode whose padded frontal /
# dense update blocks dominate the factorization.
_lu_supernode_cap(n::Int) = n >= 1024 ? 48 : 0

function _lu_supernodes(
    parent::Vector{Int},
    supernode_min::Int;
    max_width::Int=_lu_supernode_cap(length(parent)),
)
    n = length(parent)
    colcount = _lu_colcounts(parent)
    # Fundamental supernode rule (faer/Zig): a chain continues only while the
    # parent is the next column, the parent has a single child, and the exact
    # AᴴA column count decreases by exactly one. Without the column-count test
    # every etree chain (length 300+ on 2D grids) becomes one dense supernode.
    childcount = zeros(Int, n)
    @inbounds for j in 1:n
        p = parent[j]
        p != 0 && (childcount[p] += 1)
    end
    cf = Int[]
    cl = Int[]
    k = 1
    while k <= n
        push!(cf, k)
        l = k
        while l < n &&
              parent[l] == l + 1 &&
              childcount[l + 1] == 1 &&
              colcount[l + 1] == colcount[l] + 1 &&
              (max_width <= 0 || l + 1 - k < max_width)
            l += 1
        end
        push!(cl, l)
        k = l + 1
    end
    nc = length(cf)
    sup_first = Int[]
    sup_last = Int[]
    i = 1
    while i <= nc
        push!(sup_first, cf[i])
        l = cl[i]
        while i < nc &&
              l - sup_first[end] + 1 < supernode_min &&
              (max_width <= 0 || cl[i + 1] - sup_first[end] + 1 <= max_width) &&
              parent[cl[i]] != 0 &&
              parent[cl[i]] <= cl[i + 1] &&
              colcount[cl[i]] <= colcount[cl[i + 1]]
            i += 1
            l = cl[i]
        end
        push!(sup_last, l)
        i += 1
    end
    ns = length(sup_first)
    col2sup = zeros(Int, n)
    @inbounds for s in 1:ns
        for j in sup_first[s]:sup_last[s]
            col2sup[j] = s
        end
    end
    return sup_first, sup_last, col2sup
end

# Process one supernode: assemble the frontal, extend-add child contributions,
# factor the diagonal block, record L/U triplets into the caller's buffers, and
# pass the contribution block to the parent. Per-chunk dense stamp/position
# scratch arrays make this safe to run on independent supernodes of one level.
function _mf_lu_supernode!(
    s::Int,
    A::SparseMatrixCSC{T},
    At,
    parent::Vector{Int},
    pos::Vector{Int},
    subsize::Vector{Int},
    leftmost::Vector{Int},
    rows_by_pos,
    sup_first::Vector{Int},
    sup_last::Vector{Int},
    childrensup,
    contrib,
    extrows,
    ccols,
    p::Vector{Int},
    pinv::Vector{Int},
    piv_rows::Vector{Int},
    piv_cols::Vector{Int},
    cpos::Vector{Int},
    rpos::Vector{Int},
    cmark::Vector{Int},
    rmark::Vector{Int},
    Lr::Vector{Int},
    Lc::Vector{Int},
    Lv::Vector{T},
    Ur::Vector{Int},
    Uc::Vector{Int},
    Uv::Vector{T},
    full::Bool,
    tol::Real,
    use_bumper::Bool,
) where {T}
    f, l = sup_first[s], sup_last[s]
    w = l - f + 1
    @inbounds begin
        diagrows = [r for r in f:l if pinv[r] == 0]
        E = Int[]
        lo_pos = pos[l] - subsize[l] + 1
        hi_pos = pos[l]
        for pp in lo_pos:hi_pos
            for r in rows_by_pos[pp]
                (f <= r <= l) && continue
                pinv[r] == 0 || continue
                push!(E, r)
            end
        end
        sort!(E)
        rows = vcat(diagrows, E)
        nr = length(rows)

        C = Int[]
        _append_ancestors!(C, parent, l)
        for r in rows
            for p in At.colptr[r]:(At.colptr[r + 1] - 1)
                j = At.rowval[p]
                j > l && push!(C, j)
            end
        end
        sort!(unique!(C))
        ccols[s] = C
        cols = vcat(collect(f:l), C)
        nc = w + length(C)

        F = if use_bumper
            _bump_matrix_strided!(T, nr, nc)
        else
            fill!(Matrix{T}(undef, nr, nc), zero(T))
        end
        for (i, r) in enumerate(rows)
            rpos[r] = i
            rmark[r] = s
        end
        for (j, cj) in enumerate(cols)
            cpos[cj] = j
            cmark[cj] = s
        end

        for (ri, r) in enumerate(rows)
            (f <= leftmost[r] <= l) || continue
            for p in At.colptr[r]:(At.colptr[r + 1] - 1)
                j = At.rowval[p]
                cmark[j] == s && (F[ri, cpos[j]] = At.nzval[p])
            end
        end
        for cs in childrensup[s]
            Cm = contrib[cs]
            Cm === nothing && continue
            Ec = extrows[cs]
            Cc = ccols[cs]
            for (ci, j) in enumerate(Cc)
                cmark[j] == s || continue
                jpos = cpos[j]
                for (ri, r) in enumerate(Ec)
                    rmark[r] == s || continue
                    F[rpos[r], jpos] += Cm[ri, ci]
                end
            end
            contrib[cs] = nothing
        end

        _tall_lu!(F, rows, w, full)

        for kk in 1:w
            k = f + kk - 1
            push!(Lr, rows[kk])
            push!(Lc, k)
            push!(Lv, one(T))
            for i in (kk + 1):nr
                lv = F[i, kk]
                if !iszero(lv) && (tol <= 0 || abs(lv) > tol)
                    push!(Lr, rows[i])
                    push!(Lc, k)
                    push!(Lv, lv)
                end
            end
            for jj in kk:nc
                uv = F[kk, jj]
                if !iszero(uv)
                    push!(Ur, rows[kk])
                    push!(Uc, cols[jj])
                    push!(Uv, uv)
                end
            end
            p[k] = rows[kk]
            push!(piv_rows, rows[kk])
            push!(piv_cols, k)
        end

        extrows[s] = rows[(w + 1):nr]
        if nr > w && length(C) > 0
            Cm = if use_bumper
                _bump_matrix_raw_strided!(T, nr - w, nc - w)
            else
                Matrix{T}(undef, nr - w, nc - w)
            end
            copyto!(Cm, view(F, (w + 1):nr, (w + 1):nc))
            contrib[s] = Cm
        else
            contrib[s] = nothing
        end
    end
    return nothing
end

"""
    multifrontal_lu(A, tol = 0.0, pivot = :full) -> LuFactor

Multifrontal sparse LU with partial pivoting. Produces `A[p,:] ≈ L·U` with `L`
unit lower-triangular, `U` upper-triangular, and `p` the row permutation.

`pivot = :full` (default) does dynamic partial pivoting over all rows of each
frontal matrix (SuperLU-style); `pivot = :within` confines pivoting to each
supernode's diagonal block.
"""
function multifrontal_lu(
    A::SparseMatrixCSC,
    tol::Real=0.0,
    pivot::Symbol=:full,
    q::Vector{Int}=collect(1:size(A, 2));
    supernode_min::Int=16,
    parallel=false,
    max_width::Int=_lu_supernode_cap(size(A, 1)),
)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("LU requires a square matrix"))
    T = eltype(A)
    full = pivot === :full
    full ||
        pivot === :within ||
        throw(ArgumentError("unknown pivoting strategy :$pivot (use :full or :within)"))
    # Full-pivot multifrontal shares the compressed supernodal engine (as in
    # Zig): the legacy dense-front multifrontal materialized full rectangular
    # fronts and their transitive contributions. `:within` keeps the legacy
    # within-block dense-front kernel.
    full && return _supernodal_lu_faer(
        A,
        tol,
        q;
        supernode_min=supernode_min,
        max_width=max_width,
        enabled=_resolve_parallel(parallel),
    )
    # Row-permute so the diagonal blocks hold the diagonal of `A₀[:, q]`
    # (see `_within_rowperm_lu`).
    return _within_rowperm_lu(A, q) do Ar
        return _multifrontal_lu_within(
            Ar, tol, q; supernode_min=supernode_min, parallel=parallel, max_width=max_width
        )
    end
end

# Legacy dense-front multifrontal LU with pivoting confined to each supernode's
# diagonal block (`pivot = :within`).
function _multifrontal_lu_within(
    A::SparseMatrixCSC,
    tol::Real,
    q::Vector{Int};
    supernode_min::Int=16,
    parallel=false,
    max_width::Int=_lu_supernode_cap(size(A, 1)),
)
    n = size(A, 1)
    T = eltype(A)
    full = false

    parent = etree_ata(A)          # column etree of AᴴA
    pos, subsize = _etree_pos(parent)

    sup_first, sup_last, col2sup = _lu_supernodes(
        parent, supernode_min; max_width=max_width
    )
    ns = length(sup_first)

    # supernodal assembly tree (children have smaller first columns)
    childrensup = [Int[] for _ in 1:ns]
    for s in 1:ns
        pc = parent[sup_last[s]]
        if pc != 0
            ps = col2sup[pc]
            push!(childrensup[ps], s)
        end
    end

    At = transpose(A)

    # leftmost[r] = first nonzero column of row r (for the symbolic L pattern)
    leftmost = fill(n + 1, n)
    @inbounds for c in 1:n
        for p in A.colptr[c]:(A.colptr[c + 1] - 1)
            r = A.rowval[p]
            c < leftmost[r] && (leftmost[r] = c)
        end
    end

    # Bucket rows by the postorder position of their leftmost column; the
    # external rows of supernode s are exactly the active rows whose leftmost
    # column lies in the subtree of l = sup_last[s]. Iterating only that
    # subtree interval avoids the former O(n) row scan per supernode.
    rows_by_pos = [Int[] for _ in 1:n]
    @inbounds for r in 1:n
        lm = leftmost[r]
        if 1 <= lm <= n
            push!(rows_by_pos[pos[lm]], r)
        end
    end

    contrib = Vector{_contrib_eltype(T)}(nothing, ns)
    extrows = [Int[] for _ in 1:ns]   # active (unpivoted) external rows per supernode
    ccols = [Int[] for _ in 1:ns]     # contributing columns per supernode
    Lr = Int[]
    Lc = Int[]
    Lv = T[]
    Ur = Int[]
    Uc = Int[]
    Uv = T[]
    nz = length(A.nzval)
    sizehint!(Lr, nz)
    sizehint!(Lc, nz)
    sizehint!(Lv, nz)
    sizehint!(Ur, nz)
    sizehint!(Uc, nz)
    sizehint!(Uv, nz)
    p = zeros(Int, n)
    pinv = zeros(Int, n)

    # Dense stamp arrays (no per-frontal `Dict`): `cpos[j]`/`rpos[r]` give the
    # dense position of column j / row r in the current frontal, and the stamp
    # arrays (`cmark`/`rmark`, stamped with the supernode index `s`) distinguish
    # "present" from "absent" in O(1).
    cpos = zeros(Int, n)
    rpos = zeros(Int, n)
    cmark = zeros(Int, n)
    rmark = zeros(Int, n)

    # Level-scheduled multithreaded factorization (Duff & Reid 1983 assembly
    # tree; Amestoy, Duff, Koster & L'Excellent 2001 dynamic scheduling idea,
    # clean-room Julia-thread implementation only): supernodes on the same
    # assembly-tree level are independent, so each level is processed in
    # parallel while parents still see all child contributions. Per-chunk
    # scratch buffers keep the dense stamp arrays private; factor triplets are
    # merged in deterministic chunk order so the result is bitwise identical
    # to the serial path.
    level_buckets = _children_levels(ns, childrensup)
    maxwidth = 0
    for lev in 1:length(level_buckets)
        maxwidth = max(maxwidth, length(level_buckets[lev]))
    end
    enabled =
        _resolve_parallel(parallel) && Threads.nthreads() > 1 && maxwidth > 1 && n >= 2048
    ntmax = enabled ? min(Threads.nthreads(), maxwidth) : 1
    cpos_s = [zeros(Int, n) for _ in 1:ntmax]
    rpos_s = [zeros(Int, n) for _ in 1:ntmax]
    cmark_s = [zeros(Int, n) for _ in 1:ntmax]
    rmark_s = [zeros(Int, n) for _ in 1:ntmax]
    Lrb = [Int[] for _ in 1:ntmax]
    Lcb = [Int[] for _ in 1:ntmax]
    Lvb = [T[] for _ in 1:ntmax]
    Urb = [Int[] for _ in 1:ntmax]
    Ucb = [Int[] for _ in 1:ntmax]
    Uvb = [T[] for _ in 1:ntmax]
    pivrb = [Int[] for _ in 1:ntmax]
    pivcb = [Int[] for _ in 1:ntmax]
    piv_rows = Int[]
    piv_cols = Int[]
    for lev in 1:length(level_buckets)
        level = level_buckets[lev]
        nlev = length(level)
        nlev == 0 && continue
        if !enabled
            for idx in 1:nlev
                s = level[idx]
                empty!(piv_rows)
                empty!(piv_cols)
                _mf_lu_supernode!(
                    s,
                    A,
                    At,
                    parent,
                    pos,
                    subsize,
                    leftmost,
                    rows_by_pos,
                    sup_first,
                    sup_last,
                    childrensup,
                    contrib,
                    extrows,
                    ccols,
                    p,
                    pinv,
                    piv_rows,
                    piv_cols,
                    cpos_s[1],
                    rpos_s[1],
                    cmark_s[1],
                    rmark_s[1],
                    Lr,
                    Lc,
                    Lv,
                    Ur,
                    Uc,
                    Uv,
                    full,
                    tol,
                    true,
                )
                @inbounds for q in eachindex(piv_rows)
                    pinv[piv_rows[q]] = piv_cols[q]
                end
            end
        else
            lwork = 0
            @inbounds for idx in 1:nlev
                s = level[idx]
                ws = sup_last[s] - sup_first[s] + 1
                lwork += ws * ws * ws
            end
            nt = lwork >= (1 << 18) ? min(Threads.nthreads(), nlev) : 1
            # Too little work to thread: run *every* supernode of the level
            # serially (processing only `level[1]` silently dropped the rest).
            if nt <= 1
                for s in level
                    empty!(piv_rows)
                    empty!(piv_cols)
                    _mf_lu_supernode!(
                        s,
                        A,
                        At,
                        parent,
                        pos,
                        subsize,
                        leftmost,
                        rows_by_pos,
                        sup_first,
                        sup_last,
                        childrensup,
                        contrib,
                        extrows,
                        ccols,
                        p,
                        pinv,
                        piv_rows,
                        piv_cols,
                        cpos_s[1],
                        rpos_s[1],
                        cmark_s[1],
                        rmark_s[1],
                        Lr,
                        Lc,
                        Lv,
                        Ur,
                        Uc,
                        Uv,
                        full,
                        tol,
                        true,
                    )
                    @inbounds for q in eachindex(piv_rows)
                        pinv[piv_rows[q]] = piv_cols[q]
                    end
                end
            else
                pinv_read = copy(pinv)
                for t in 1:nt
                    empty!(Lrb[t])
                    empty!(Lcb[t])
                    empty!(Lvb[t])
                    empty!(Urb[t])
                    empty!(Ucb[t])
                    empty!(Uvb[t])
                    empty!(pivrb[t])
                    empty!(pivcb[t])
                end
                _parfor_chunks(nlev, true) do t, lo, hi
                    for idx in lo:hi
                        snode = level[idx]
                        _mf_lu_supernode!(
                            snode,
                            A,
                            At,
                            parent,
                            pos,
                            subsize,
                            leftmost,
                            rows_by_pos,
                            sup_first,
                            sup_last,
                            childrensup,
                            contrib,
                            extrows,
                            ccols,
                            p,
                            pinv_read,
                            pivrb[t],
                            pivcb[t],
                            cpos_s[t],
                            rpos_s[t],
                            cmark_s[t],
                            rmark_s[t],
                            Lrb[t],
                            Lcb[t],
                            Lvb[t],
                            Urb[t],
                            Ucb[t],
                            Uvb[t],
                            full,
                            tol,
                            false,
                        )
                    end
                    return nothing
                end
                for t in 1:nt
                    append!(Lr, Lrb[t])
                    append!(Lc, Lcb[t])
                    append!(Lv, Lvb[t])
                    append!(Ur, Urb[t])
                    append!(Uc, Ucb[t])
                    append!(Uv, Uvb[t])
                    @inbounds for q in eachindex(pivrb[t])
                        pinv[pivrb[t][q]] = pivcb[t][q]
                    end
                end
            end
        end
    end
    _release_bump_buffer!()

    # convert L/U row indices to pivot order
    @inbounds for q in 1:length(Lr)
        Lr[q] = pinv[Lr[q]]
    end
    @inbounds for q in 1:length(Ur)
        Ur[q] = pinv[Ur[q]]
    end

    L = _csc_from_coo_nodup(n, n, Lr, Lc, Lv)
    U = _csc_from_coo_nodup(n, n, Ur, Uc, Uv)
    return LuFactor(L, U, p, invperm(p), q, invperm(q))
end

# Symmetry test (pattern + values up to floating roundoff) for the SPD LU fast
# path. Columns are searched with a binary search over sorted row indices.
function _is_symmetric_roundoff(A::SparseMatrixCSC{T}) where {T}
    m, n = size(A)
    m == n || return false
    tag = (:sym_roundoff, T)
    nz = A.nzval
    hit = _cache_get(_SYM_ROUNDOFF_CACHE, A, tag)
    if hit !== nothing
        rec = hit::Tuple{Bool,Vector}
        _cache_vec_equal(rec[2]::Vector{eltype(nz)}, nz) && return rec[1]
    end
    val = _is_symmetric_roundoff_uncached(A)
    _cache_put!(_SYM_ROUNDOFF_CACHE, A, tag, (val, copy(nz)))
    return val
end

function _is_symmetric_roundoff_uncached(A::SparseMatrixCSC{T}) where {T}
    m, n = size(A)
    m == n || return false
    cp = A.colptr
    rv = A.rowval
    nz = A.nzval
    @inbounds for j in 1:n
        for p in cp[j]:(cp[j + 1] - 1)
            i = rv[p]
            lo = cp[i]
            hi = cp[i + 1] - 1
            found = 0
            while lo <= hi
                mid = (lo + hi) >>> 1
                r = rv[mid]
                if r == j
                    found = mid
                    break
                elseif r < j
                    lo = mid + 1
                else
                    hi = mid - 1
                end
            end
            found != 0 || return false
            a = nz[p]
            b = nz[found]
            if a != b
                ab = max(abs(a), abs(b))
                abs(a - b) <= 64 * eps(T) * ab || return false
            end
        end
    end
    return true
end

# Symmetric scaling R·A·R preserving exact equality of mirrored entries.
function _scale_matrix_symmetric(A::SparseMatrixCSC, R)
    nzval = similar(A.nzval)
    @inbounds for j in 1:(A.n)
        rj = R[j]
        for p in A.colptr[j]:(A.colptr[j + 1] - 1)
            nzval[p] = A.nzval[p] * (R[A.rowval[p]] * rj)
        end
    end
    return _csc_sorted(A.m, A.n, A.colptr, A.rowval, nzval)
end

# Convert a packed supernodal Cholesky factor Lc (lower) into an inner
# unit-lower/upper LuFactor: L = Lc·D⁻¹, U = D·Lcᵀ, so L·U = Lc·Lcᵀ.
function _chol_supernodal_to_lu(Fc::AbstractSupernodal{T}, n::Int) where {T}
    firstcol = getfield(Fc, :firstcol)::Vector{Int}
    lastcol = getfield(Fc, :lastcol)::Vector{Int}
    diag = getfield(Fc, :diag)::Vector{T}
    off = getfield(Fc, :offdiag)::Vector{T}
    diagptr = getfield(Fc, :diagptr)::Vector{Int}
    offptr = getfield(Fc, :offptr)::Vector{Int}
    er = getfield(Fc, :extrows)::PackedRows{Vector{Int}}
    edata = er.data
    eptr = er.ptr
    ns = length(firstcol)
    # Fully dense single-supernode factor (the common dense SPD auto path):
    # fill packed triangular L/U arrays directly in one pass instead of the
    # generic count + scatter pass.
    if ns == 1 && n > 0 && firstcol[1] == 1 && lastcol[1] == n && eptr[2] == eptr[1]
        ntri = n * (n + 1) ÷ 2
        Lp = Vector{Int}(undef, n + 1)
        Up = Vector{Int}(undef, n + 1)
        Li = Vector{Int}(undef, ntri)
        Ui = Vector{Int}(undef, ntri)
        Lx = Vector{T}(undef, ntri)
        Ux = Vector{T}(undef, ntri)
        dbase = diagptr[1] - 1
        @inbounds for j in 1:n
            lp = ((j - 1) * (2n - j + 2)) >> 1
            up = ((j - 1) * j) >> 1
            Lp[j] = lp + 1
            Up[j] = up + 1
            cb = dbase + (j - 1) * n
            dj = diag[cb + j]
            invd = one(T) / dj
            Li[lp + 1] = j
            Lx[lp + 1] = one(T)
            for i in (j + 1):n
                v = diag[cb + i]
                k = lp + (i - j) + 1
                Li[k] = i
                Lx[k] = v * invd
                upi = ((i - 1) * i) >> 1
                Ui[upi + j] = j
                Ux[upi + j] = dj * v
            end
            Ui[up + j] = j
            Ux[up + j] = dj * dj
        end
        Lp[n + 1] = ntri + 1
        Up[n + 1] = ntri + 1
        L = _csc_sorted(n, n, Lp, Li, Lx)
        U = _csc_sorted(n, n, Up, Ui, Ux)
        p = Fc.p
        ip = Fc.ip
        q = copy(p)
        iq = invperm(q)
        return LuFactor(L, U, p, ip, q, iq)
    end
    lcnt = zeros(Int, n)
    ucnt = zeros(Int, n)
    @inbounds for j in 1:ns
        f = firstcol[j]
        l = lastcol[j]
        w = l - f + 1
        doff = diagptr[j] - 1
        oo = offptr[j]
        e0 = eptr[j]
        m = eptr[j + 1] - e0
        for jj in 1:w
            col = f + jj - 1
            dbase = doff + (jj - 1) * w
            lcnt[col] += 1
            ucnt[col] += 1
            for ii in (jj + 1):w
                if !iszero(diag[dbase + ii])
                    row = f + ii - 1
                    lcnt[col] += 1
                    ucnt[row] += 1
                end
            end
            if m > 0
                obase = oo + (jj - 1) * m
                for t in 0:(m - 1)
                    if !iszero(off[obase + t])
                        row = edata[e0 + t]
                        lcnt[col] += 1
                        ucnt[row] += 1
                    end
                end
            end
        end
    end
    lp = Vector{Int}(undef, n + 1)
    up = Vector{Int}(undef, n + 1)
    lp[1] = 1
    up[1] = 1
    @inbounds for j in 1:n
        lp[j + 1] = lp[j] + lcnt[j]
        up[j + 1] = up[j] + ucnt[j]
    end
    nnzL = lp[n + 1] - 1
    li = Vector{Int}(undef, nnzL)
    lx = Vector{T}(undef, nnzL)
    ui = Vector{Int}(undef, nnzL)
    ux = Vector{T}(undef, nnzL)
    ucur = copy(up)
    @inbounds for j in 1:ns
        f = firstcol[j]
        l = lastcol[j]
        w = l - f + 1
        doff = diagptr[j] - 1
        oo = offptr[j]
        e0 = eptr[j]
        m = eptr[j + 1] - e0
        for jj in 1:w
            col = f + jj - 1
            dbase = doff + (jj - 1) * w
            diagv = diag[dbase + jj]
            invd = one(T) / diagv
            pos = lp[col]
            li[pos] = col
            lx[pos] = one(T)
            upos = ucur[col]
            ui[upos] = col
            ux[upos] = diagv * diagv
            ucur[col] = upos + 1
            pos += 1
            for ii in (jj + 1):w
                v = diag[dbase + ii]
                if !iszero(v)
                    row = f + ii - 1
                    li[pos] = row
                    lx[pos] = v * invd
                    pos += 1
                    upos = ucur[row]
                    ui[upos] = col
                    ux[upos] = diagv * v
                    ucur[row] = upos + 1
                end
            end
            if m > 0
                obase = oo + (jj - 1) * m
                for t in 0:(m - 1)
                    v = off[obase + t]
                    if !iszero(v)
                        row = edata[e0 + t]
                        li[pos] = row
                        lx[pos] = v * invd
                        pos += 1
                        upos = ucur[row]
                        ui[upos] = col
                        ux[upos] = diagv * v
                        ucur[row] = upos + 1
                    end
                end
            end
        end
    end
    L = _csc_sort_rows!(n, n, lp, li, lx)
    U = _csc_sort_rows!(n, n, up, ui, ux)
    p = Fc.p
    ip = Fc.ip
    q = copy(p)
    iq = invperm(q)
    return LuFactor(L, U, p, ip, q, iq)
end
