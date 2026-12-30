# Minimum amalgamated supernode width for the QR frontals (merging adjacent
# fundamental blocks along direct etree parent links).
const _QR_SUPERNODE_MIN_WIDTH = 48

# Supernodal multifrontal Householder QR (Davis 2011; George & Heath 1980).
#
# Columns are grouped into fundamental supernodes of the column elimination
# tree (Liu, Ng & Peyton 1993): a supernode is a maximal chain parent[k] ==
# k+1 whose Cholesky column counts decrease by exactly one along the chain.
# Each supernode owns one dense frontal matrix whose leading `w` columns are
# the supernode's columns and whose trailing columns are the ancestor columns
# it couples to. The leading block is factored with Householder reflections;
# panels are applied to the trailing columns through their compact WY
# representation (Schreiber & Van Loan 1989; Bischof & Van Loan 1987), using
# BLAS-3 GEMM for `BlasFloat` element types. The trailing Schur complement is
# extended-added into the parent supernode.
#
# A row permutation `pinv` (Davis 2011, §6) matches every column with a pivot
# row in its subtree, so the frontal structure is the exact sparse structure
# of the factor and matrices are not densified by unmatched pivot rows.

@inline function _qr_put_r_safe!(
    rr::Vector{Int},
    rv::Vector{T},
    cur::Vector{Int},
    lim::Vector{Int},
    orow::Vector{Int},
    ocol::Vector{Int},
    oval::Vector{T},
    row::Int,
    col::Int,
    val::T,
) where {T}
    pos = cur[col]
    if pos < lim[col + 1]
        rr[pos] = row
        rv[pos] = val
        cur[col] = pos + 1
    else
        push!(orow, row)
        push!(ocol, col)
        push!(oval, val)
    end
    return nothing
end

"""
    supernodal_qr(C, sym, q) -> QrFactor

Supernodal multifrontal Householder QR of the column-permuted matrix
`C = A[:,q]`. Produces the same `Q` (Householder) and `R` factors as
`simplicial_qr`, using dense supernodal fronts and compact-WY BLAS-3 updates.
"""
function supernodal_qr(
    C::SparseMatrixCSC, sym::SymbolicQr, q::Vector{Int}; rtol::Real=0.0, full::Bool=false
)
    m = sym.m
    n = sym.n
    T = eltype(C)
    parent_col = sym.parent

    ccL = sym.ccL

    # --- fundamental supernodes: parent[k]==k+1 and colcount[k]==colcount[k+1]+1 ---
    # Amalgamate adjacent fundamental blocks along direct parent links to a
    # minimum width (Demmel, Eisenstat, Gilbert, Li & Liu 1999). The wider
    # dense fronts amortize the LAPACK/BLAS calls and drastically reduce the
    # number of small supernode updates on 3D/grid patterns.
    fund_first = Int[]
    fund_last = Int[]
    k = 1
    while k <= n
        f = k
        l = k
        while l < n && parent_col[l] == l + 1 && ccL[l] == ccL[l + 1] + 1
            l += 1
        end
        push!(fund_first, f)
        push!(fund_last, l)
        k = l + 1
    end
    sup_first = Int[]
    sup_last = Int[]
    i = 1
    while i <= length(fund_first)
        push!(sup_first, fund_first[i])
        l = fund_last[i]
        while l - sup_first[end] + 1 < _QR_SUPERNODE_MIN_WIDTH &&
              i < length(fund_first) &&
              parent_col[l] == fund_first[i + 1]
            i += 1
            l = fund_last[i]
        end
        push!(sup_last, l)
        i += 1
    end
    ns = length(sup_first)
    col2sup = zeros(Int, n)
    for s in 1:ns
        for j in sup_first[s]:sup_last[s]
            col2sup[j] = s
        end
    end
    tree_parent = zeros(Int, ns)
    for s in 1:ns
        pa = parent_col[sup_last[s]]
        tree_parent[s] = pa == 0 ? 0 : col2sup[pa]
    end
    sup_children = etree_children(tree_parent)

    # --- row permutation (same construction as multifrontal QR) ---
    leftmost = fill(n + 1, m)
    @inbounds for j in 1:n, p in C.colptr[j]:(C.colptr[j + 1] - 1)
        r = C.rowval[p]
        j < leftmost[r] && (leftmost[r] = j)
    end
    pinv, _ = qr_pinv(leftmost, parent_col)
    iprow = invperm(pinv)

    # Build At = transpose(row-permuted C) directly. Since C is scanned in
    # ascending column order, each At column (a V-space row) receives its
    # column-position entries already sorted, with no intermediate Cp copy or
    # per-column sort in `_permute_rows`.
    at_counts = zeros(Int, m)
    leftmost = fill(n + 1, m)
    @inbounds for j in 1:n
        for p in C.colptr[j]:(C.colptr[j + 1] - 1)
            r = pinv[C.rowval[p]]
            at_counts[r] += 1
            leftmost[r] == n + 1 && (leftmost[r] = j)
        end
    end
    at_ptr = Vector{Int}(undef, m + 1)
    at_ptr[1] = 1
    @inbounds for r in 1:m
        at_ptr[r + 1] = at_ptr[r] + at_counts[r]
    end
    at_row = Vector{Int}(undef, length(C.nzval))
    at_val = Vector{T}(undef, length(C.nzval))
    cur = copy(at_ptr)
    @inbounds for j in 1:n
        for p in C.colptr[j]:(C.colptr[j + 1] - 1)
            r = pinv[C.rowval[p]]
            pos = cur[r]
            at_row[pos] = j
            at_val[pos] = C.nzval[p]
            cur[r] = pos + 1
        end
    end

    # Rows whose leftmost column lies in each supernode.
    ownall = [Int[] for _ in 1:ns]
    @inbounds for r in 1:m
        j = leftmost[r]
        if 1 <= j <= n
            push!(ownall[col2sup[j]], r)
        end
    end

    rows = Vector{Vector{Int}}(undef, ns)
    cols = Vector{Vector{Int}}(undef, ns)
    Cblocks = Vector{Matrix{T}}(undef, ns)

    # V is emitted directly in ascending column order (supernodes and their
    # columns are visited in ascending order), so its CSC can be streamed with
    # no COO copy or sorting. R columns are interleaved with ancestor trailing
    # columns and still use COO assembly.
    fill_est = sum(sym.colcount)
    est = max(length(C.nzval), fill_est, n)
    # V is written directly into preallocated CSC arrays in column order;
    # capacity grows only if a wide/tall front produces more fill than the
    # R-based estimate.
    Vp = Vector{Int}(undef, n + 1)
    Vp[1] = 1
    Vi = Vector{Int}(undef, est)
    Vx = Vector{T}(undef, est)
    nv = 0
    Rptr = Vector{Int}(undef, n + 1)
    Rptr[1] = 1
    @inbounds for j in 1:n
        Rptr[j + 1] = Rptr[j] + sym.colcount[j]
    end
    Rcap = Rptr[n + 1] - 1
    Rrow = Vector{Int}(undef, Rcap)
    Rval = Vector{T}(undef, Rcap)
    Rcur = copy(Rptr)
    orow = Int[]
    ocol = Int[]
    oval = T[]
    tau = fill!(Vector{T}(undef, n), zero(T))

    cpos = zeros(Int, n)
    rpos = zeros(Int, m)
    cmark = zeros(Int, n)
    rmark = zeros(Int, m)

    is_blas = T <: BlasFloat
    nb_panel = 16
    qr_work = Vector{T}(undef, 0)
    qr_tau = Vector{T}(undef, 0)
    rmap = Int[]
    cmap = Int[]

    # No `try/finally` (it would block Mooncake from compiling a rule through
    # the factorization, see `_with_single_blas`): the scratch arena is
    # released on the normal path.
    # Supernode indices follow ascending columns, so every parent supernode has
    # a larger index than its children: 1:ns is a valid topological order and
    # keeps V/R rows naturally sorted (avoiding per-column CSC sorting).
    @inbounds for s in 1:ns
        f = sup_first[s]
        l = sup_last[s]
        w = l - f + 1

        # --- columns: leading f..l first, then trailing columns ---
        cset = Vector{Int}(undef, 0)
        sizehint!(cset, w + 16)
        for j in f:l
            cmark[j] = s
            push!(cset, j)
        end

        # Pivot rows of the supernode scatter directly when their leftmost
        # column is not in a descendant subtree (rank-deficient columns leave
        # some pivot positions with leftmost > their column/supernode), and
        # trailing rows whose leftmost column is in this supernode scatter
        # directly as well.
        for r in f:l
            if leftmost[r] >= f
                for p in at_ptr[r]:(at_ptr[r + 1] - 1)
                    j = at_row[p]
                    if cmark[j] != s
                        cmark[j] = s
                        push!(cset, j)
                    end
                end
            end
        end
        for r in ownall[s]
            r > l || continue
            for p in at_ptr[r]:(at_ptr[r + 1] - 1)
                j = at_row[p]
                if cmark[j] != s
                    cmark[j] = s
                    push!(cset, j)
                end
            end
        end
        for c in sup_children[s]
            wc = sup_last[c] - sup_first[c] + 1
            ccols = cols[c]
            for ci in (wc + 1):length(ccols)
                j = ccols[ci]
                if cmark[j] != s
                    cmark[j] = s
                    push!(cset, j)
                end
            end
        end
        cols[s] = cset
        nc = length(cset)
        for (idx, j) in enumerate(cset)
            cpos[j] = idx
        end

        # --- rows: pivot rows f..l first (in order), then trailing rows ---
        rset = Vector{Int}(undef, 0)
        sizehint!(rset, w + 16)
        for j in f:l
            rmark[j] = s
            push!(rset, j)
        end
        for r in ownall[s]
            if rmark[r] != s
                rmark[r] = s
                push!(rset, r)
            end
        end
        for c in sup_children[s]
            wc = sup_last[c] - sup_first[c] + 1
            crows = rows[c]
            for ri in (wc + 1):length(crows)
                r = crows[ri]
                if rmark[r] != s
                    rmark[r] = s
                    push!(rset, r)
                end
            end
        end
        # Sort the trailing rows once per supernode. The leading pivot rows
        # f..l must stay in place, but every V column is then emitted in
        # ascending row order (the tail rows are all outside the leading
        # block), avoiding most per-column sorting in the final CSC assembly.
        nr = length(rset)
        if nr > w
            sort!(view(rset, (w + 1):nr))
        end
        rows[s] = rset
        for (idx, r) in enumerate(rset)
            rpos[r] = idx
        end

        # --- assemble dense frontal ---
        F = _bump_matrix_strided!(T, nr, nc)
        for r in f:l
            if leftmost[r] >= f
                ridx = rpos[r]
                for p in at_ptr[r]:(at_ptr[r + 1] - 1)
                    j = at_row[p]
                    if cmark[j] == s
                        F[ridx, cpos[j]] = at_val[p]
                    end
                end
            end
        end
        for r in ownall[s]
            r > l || continue
            ridx = rpos[r]
            for p in at_ptr[r]:(at_ptr[r + 1] - 1)
                j = at_row[p]
                if cmark[j] == s
                    F[ridx, cpos[j]] = at_val[p]
                end
            end
        end
        for c in sup_children[s]
            Cf = Cblocks[c]
            wc = sup_last[c] - sup_first[c] + 1
            crows = rows[c]
            ccols = cols[c]
            nr_c = length(crows)
            nc_c = length(ccols)
            ntr = nr_c - wc
            ntc = nc_c - wc
            (ntr <= 0 || ntc <= 0) && continue
            empty!(rmap)
            sizehint!(rmap, ntr)
            for ri in (wc + 1):nr_c
                push!(rmap, rpos[crows[ri]])
            end
            empty!(cmap)
            sizehint!(cmap, ntc)
            for ci in (wc + 1):nc_c
                push!(cmap, cpos[ccols[ci]])
            end
            for ci in 1:ntc
                jpos = cmap[ci]
                ccol = wc + ci
                for ri in 1:ntr
                    F[rmap[ri], jpos] += Cf[wc + ri, ccol]
                end
            end
        end

        # --- Householder factorization of the leading w columns ---
        # For BlasFloat fronts, call LAPACK's blocked Householder QR on the
        # dense leading block and apply Q^H to the trailing columns with
        # `ormqr!`/`unmqr!` (BLAS-3). Generic/dual element types keep the
        # compact-WY Julia panel implementation.
        use_lapack = T <: BlasFloat && nr >= w
        if use_lapack
            tauloc = qr_tau
            resize!(tauloc, w)
            ncols_work = max(w, nc - w)
            need = max(1, 32 * ncols_work)
            length(qr_work) < need && resize!(qr_work, need)
            A = view(F, 1:nr, 1:w)
            _qr_lapack_geqrf!(A, tauloc, qr_work)
            if w < nc
                Ctr = view(F, 1:nr, (w + 1):nc)
                _qr_lapack_ormqr!(A, tauloc, Ctr, qr_work)
            end
            # LAPACK's dlarfg returns tau = 0 (identity) when the subdiagonal
            # tail is zero, even for a nonzero diagonal alpha. The rest of the
            # code (and the AD pullback) uses the `householder!` sign
            # convention: a nonzero diagonal with zero tail still reflects with
            # sigma = -alpha, tau = 2. Convert the zero-tail columns by flipping
            # their pivot row (diagonal and entries to the right).
            for col in 1:w
                if iszero(tauloc[col]) && !iszero(F[col, col])
                    tauloc[col] = T(2)
                    for cc in col:nc
                        F[col, cc] = -F[col, cc]
                    end
                end
            end
            for col in 1:w
                grow = f + col - 1
                tau[grow] = tauloc[col]
                need = nv + (nr - col + 1)
                if need > length(Vi)
                    newcap = max(need, 2 * length(Vi))
                    resize!(Vi, newcap)
                    resize!(Vx, newcap)
                end
                # V column: unit diagonal + LAPACK's below-diagonal reflector.
                nv += 1
                Vi[nv] = grow
                Vx[nv] = one(T)
                for ridx in (col + 1):nr
                    v = F[ridx, col]
                    if !iszero(v)
                        nv += 1
                        Vi[nv] = rset[ridx]
                        Vx[nv] = v
                    end
                end
                Vp[grow + 1] = nv + 1
                # R entries in this supernode's leading rows, column `grow`.
                for r in 1:col
                    v = F[r, col]
                    if !iszero(v)
                        _qr_put_r_safe!(
                            Rrow, Rval, Rcur, Rptr, orow, ocol, oval, f + r - 1, grow, v
                        )
                    end
                end
            end
            # Trailing-column R entries, traversed column-major over the
            # frontal block (contiguous F columns) rather than row-wise across
            # widely strided columns.
            for ci in (w + 1):nc
                ccol = cset[ci]
                for col in 1:w
                    v = F[col, ci]
                    if !iszero(v)
                        _qr_put_r_safe!(
                            Rrow, Rval, Rcur, Rptr, orow, ocol, oval, f + col - 1, ccol, v
                        )
                    end
                end
            end
        else
            bmax = is_blas ? min(nb_panel, w) : 1
            use_wy = is_blas && w >= 2 && nc > 1
            if use_wy
                Wbuf = _bump_matrix_raw_strided!(T, bmax, nc)
                Zbuf = _bump_matrix_raw_strided!(T, bmax, nc)
                Tbuf = _bump_matrix_raw_strided!(T, bmax, bmax)
                gbuf = Vector{T}(undef, bmax)
            else
                empty_mat = Matrix{T}(undef, 0, 0)
                Wbuf = empty_mat
                Zbuf = empty_mat
                Tbuf = empty_mat
                gbuf = T[]
            end

            kk = 1
            while kk <= w
                rem = w - kk + 1
                b = (is_blas && rem >= 2) ? min(nb_panel, rem) : 1
                pen = kk + b - 1

                # Factor the b panel columns sequentially; within the panel each
                # Householder is applied to the remaining panel columns only.
                for j in 1:b
                    col = kk + j - 1
                    grow = f + col - 1
                    for r in 1:(col - 1)
                        v = F[r, col]
                        if !iszero(v)
                            _qr_put_r_safe!(
                                Rrow, Rval, Rcur, Rptr, orow, ocol, oval, f + r - 1, grow, v
                            )
                        end
                    end
                    for r in kk:(col - 1)
                        F[r, col] = zero(T)
                    end
                    σ, τk = householder!(view(F, col:nr, col), 1, nr - col + 1)
                    tau[grow] = τk
                    !iszero(σ) && _qr_put_r_safe!(
                        Rrow, Rval, Rcur, Rptr, orow, ocol, oval, grow, grow, σ
                    )

                    if j < b
                        for cc in (col + 1):pen
                            ss = zero(T)
                            for rr in col:nr
                                ss += conj(F[rr, col]) * F[rr, cc]
                            end
                            ss *= τk
                            if !iszero(ss)
                                for rr in col:nr
                                    F[rr, cc] -= F[rr, col] * ss
                                end
                            end
                        end
                    end
                end

                if b == 1
                    col = kk
                    if col < nc
                        τk = tau[f + col - 1]
                        if !iszero(τk)
                            for cc in (col + 1):nc
                                ss = zero(T)
                                for rr in col:nr
                                    ss += conj(F[rr, col]) * F[rr, cc]
                                end
                                ss *= τk
                                if !iszero(ss)
                                    for rr in col:nr
                                        F[rr, cc] -= F[rr, col] * ss
                                    end
                                end
                            end
                        end
                    end
                else
                    Tsub = view(Tbuf, 1:b, 1:b)
                    fill!(Tsub, zero(T))
                    for j in 1:b
                        τj = tau[f + kk + j - 2]
                        Tsub[j, j] = τj
                        if j > 1
                            for i in 1:(j - 1)
                                gi = zero(T)
                                for rr in kk:nr
                                    gi += conj(F[rr, kk + i - 1]) * F[rr, kk + j - 1]
                                end
                                gbuf[i] = gi
                            end
                            for i in 1:(j - 1)
                                hi = zero(T)
                                for q in 1:(j - 1)
                                    Tsub[i, q] != zero(T) && (hi += Tsub[i, q] * gbuf[q])
                                end
                                Tsub[i, j] = -τj * hi
                            end
                        end
                    end

                    if pen < nc
                        ncols = nc - pen
                        V = view(F, kk:nr, kk:pen)
                        Csub = view(F, kk:nr, (pen + 1):nc)
                        W = view(Wbuf, 1:b, 1:ncols)
                        Z = view(Zbuf, 1:b, 1:ncols)
                        _smul!(W, adjoint(V), Csub)
                        _smul!(Z, adjoint(Tsub), W)
                        _smul!(Csub, V, Z, -one(T), one(T))
                    end
                end
                kk += b
            end

            # --- store V (columns of the supernode) ---
            for col in 1:w
                grow = f + col - 1
                need = nv + (nr - col + 1)
                if need > length(Vi)
                    newcap = max(need, 2 * length(Vi))
                    resize!(Vi, newcap)
                    resize!(Vx, newcap)
                end
                nv += 1
                Vi[nv] = grow
                Vx[nv] = one(T)
                for ridx in (col + 1):nr
                    v = F[ridx, col]
                    if !iszero(v)
                        nv += 1
                        Vi[nv] = rset[ridx]
                        Vx[nv] = v
                    end
                end
                Vp[grow + 1] = nv + 1
            end

            # --- store R entries in the supernode's rows for trailing columns ---
            for ci in (w + 1):nc
                ccol = cset[ci]
                for rloc in 1:w
                    v = F[rloc, ci]
                    if !iszero(v)
                        _qr_put_r_safe!(
                            Rrow, Rval, Rcur, Rptr, orow, ocol, oval, f + rloc - 1, ccol, v
                        )
                    end
                end
            end
        end

        Cblocks[s] = F
    end
    _release_bump_buffer!()
    resize!(Vi, nv)
    resize!(Vx, nv)
    V = SparseMatrixCSC(m, n, Vp, Vi, Vx)
    if isempty(orow)
        shrink = false
        @inbounds for j in 1:n
            if Rcur[j] != Rptr[j + 1]
                shrink = true
                break
            end
        end
        if shrink
            # Compact the per-column R segments in place: destination offsets
            # are always <= source offsets, so forward memmove-style copies are
            # safe and no second R(row|val) allocation is needed.
            Rptr2 = Vector{Int}(undef, n + 1)
            Rptr2[1] = 1
            write_pos = 1
            @inbounds for j in 1:n
                Rptr2[j] = write_pos
                src = Rptr[j]
                len = Rcur[j] - src
                if len > 0
                    if write_pos != src
                        copyto!(Rrow, write_pos, Rrow, src, len)
                        copyto!(Rval, write_pos, Rval, src, len)
                    end
                    write_pos += len
                end
            end
            Rptr2[n + 1] = write_pos
            resize!(Rrow, write_pos - 1)
            resize!(Rval, write_pos - 1)
            Rptr = Rptr2
        end
        R = SparseMatrixCSC(full ? m : n, n, Rptr, Rrow, Rval)
    else
        # Rare rank-deficient overflow: rebuild from the filled segments plus
        # overflow entries through the general sorted COO path.
        cr = Int[]
        cc = Int[]
        cv = T[]
        for j in 1:n
            for p in Rptr[j]:(Rcur[j] - 1)
                push!(cr, Rrow[p])
                push!(cc, j)
                push!(cv, Rval[p])
            end
        end
        append!(cr, orow)
        append!(cc, ocol)
        append!(cv, oval)
        R = _csc_from_coo_nodup(full ? m : n, n, cr, cc, cv)
    end
    return QrFactor(V, R, tau, q, invperm(q), iprow, m, n, Float64(rtol), full, false)
end
