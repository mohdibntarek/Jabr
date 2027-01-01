# Minimum amalgamated supernode width for the QR frontals (merging adjacent
# fundamental blocks along direct etree parent links).
const _QR_SUPERNODE_MIN_WIDTH = 8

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
    @inbounds begin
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
    end
    return nothing
end

struct _QrSuperGeom
    sup_first::Vector{Int}
    sup_last::Vector{Int}
    col2sup::Vector{Int}
    tree_parent::Vector{Int}
    sup_children::PackedRows{Vector{Int}}
    pinv::Vector{Int}
    iprow::Vector{Int}
    at_ptr::Vector{Int}
    at_row::Vector{Int}
    at_src::Vector{Int}
    leftmost::Vector{Int}
    ownall::PackedRows{Vector{Int}}
    rows_s::PackedRows{Vector{Int}}
    cols_s::PackedRows{Vector{Int}}
    fill_est::Int
    front_off::Vector{Int}
    front_total::Int
end

function _build_qr_super_geom(C::SparseMatrixCSC, parent_col::Vector{Int}, ccL::Vector{Int})
    m, n = size(C)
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
    sup_children = _pack_rows(etree_children(tree_parent))

    leftmost0 = fill(n + 1, m)
    @inbounds for j in 1:n, p in C.colptr[j]:(C.colptr[j + 1] - 1)
        r = C.rowval[p]
        j < leftmost0[r] && (leftmost0[r] = j)
    end
    pinv, _ = qr_pinv(leftmost0, parent_col)
    iprow = invperm(pinv)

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
    nnzC = length(C.nzval)
    at_row = Vector{Int}(undef, nnzC)
    at_src = Vector{Int}(undef, nnzC)
    cur = copy(at_ptr)
    @inbounds for j in 1:n
        for p in C.colptr[j]:(C.colptr[j + 1] - 1)
            r = pinv[C.rowval[p]]
            pos = cur[r]
            at_row[pos] = j
            at_src[pos] = p
            cur[r] = pos + 1
        end
    end

    ownall_vec = [Int[] for _ in 1:ns]
    @inbounds for r in 1:m
        j = leftmost[r]
        if 1 <= j <= n
            push!(ownall_vec[col2sup[j]], r)
        end
    end
    ownall = _pack_rows(ownall_vec)

    cols_vec = Vector{Vector{Int}}(undef, ns)
    rows_vec = Vector{Vector{Int}}(undef, ns)
    cmark = zeros(Int, n)
    rmark = zeros(Int, m)
    @inbounds for s in 1:ns
        f = sup_first[s]
        l = sup_last[s]
        w = l - f + 1
        cset = Vector{Int}(undef, 0)
        sizehint!(cset, w + 16)
        for j in f:l
            cmark[j] = s
            push!(cset, j)
        end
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
            cols_c = cols_vec[c]
            wc = sup_last[c] - sup_first[c] + 1
            for ci in (wc + 1):length(cols_c)
                j = cols_c[ci]
                if cmark[j] != s
                    cmark[j] = s
                    push!(cset, j)
                end
            end
        end
        cols_vec[s] = cset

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
            rows_c = rows_vec[c]
            wc = sup_last[c] - sup_first[c] + 1
            for ri in (wc + 1):length(rows_c)
                r = rows_c[ri]
                if rmark[r] != s
                    rmark[r] = s
                    push!(rset, r)
                end
            end
        end
        nr = length(rset)
        nr > w && sort!(view(rset, (w + 1):nr))
        rows_vec[s] = rset
    end
    rows_s = _pack_rows(rows_vec)
    cols_s = _pack_rows(cols_vec)
    fill_est = sum(ccL)
    front_off = Vector{Int}(undef, ns)
    off = 0
    @inbounds for s in 1:ns
        front_off[s] = off
        off += length(rows_vec[s]) * length(cols_vec[s])
    end
    return _QrSuperGeom(
        sup_first,
        sup_last,
        col2sup,
        tree_parent,
        sup_children,
        pinv,
        iprow,
        at_ptr,
        at_row,
        at_src,
        leftmost,
        ownall,
        rows_s,
        cols_s,
        fill_est,
        front_off,
        off,
    )
end

function _qr_super_geom(C::SparseMatrixCSC, sym::SymbolicQr)
    tag = (:qr_super_geom, _QR_SUPERNODE_MIN_WIDTH)
    hit = _cache_get(_QR_GEOM_CACHE, C, tag)
    hit !== nothing && return hit::_QrSuperGeom
    geom = _build_qr_super_geom(C, sym.parent, sym.ccL)
    _cache_put!(_QR_GEOM_CACHE, C, tag, geom)
    return geom
end

function _qr_wy_manual_cols!(
    F::Matrix{T}, Tsub, kk::Int, nr::Int, pen::Int, nc::Int, b::Int, cfirst::Int, clast::Int
) where {T}
    gbuf = Vector{T}(undef, b)
    zbuf = Vector{T}(undef, b)
    @inbounds for cc in cfirst:clast
        for i in 1:b
            ss = zero(T)
            vcol = kk + i - 1
            @simd for rr in kk:nr
                ss += conj(F[rr, vcol]) * F[rr, cc]
            end
            gbuf[i] = ss
        end
        for i in 1:b
            zi = zero(T)
            for q in 1:i
                tt = Tsub[q, i]
                iszero(tt) || (zi += conj(tt) * gbuf[q])
            end
            zbuf[i] = zi
        end
        for i in 1:b
            zi = zbuf[i]
            iszero(zi) && continue
            vcol = kk + i - 1
            @simd for rr in kk:nr
                F[rr, cc] -= F[rr, vcol] * zi
            end
        end
    end
    return nothing
end

function _qr_zero_front_par!(frontbuf::Vector{T}, foff::Int, nelem::Int) where {T}
    _parfor_chunks(nelem, true; min_elems=16384) do t, lo, hi
        @inbounds for idx in lo:hi
            frontbuf[foff + idx] = zero(T)
        end
    end
    return nothing
end

function _qr_child_add_contig_par!(
    F::Matrix{T}, Cf::Matrix{T}, ccols, cpos, wc::Int, ntc::Int, ntr::Int, base::Int
) where {T}
    _parfor_chunks(ntc, true; min_elems=4) do t, lo, hi
        local jpos, ccol
        @inbounds for ci in lo:hi
            jpos = cpos[ccols[wc + ci]]
            ccol = wc + ci
            @simd for ri in 1:ntr
                F[base + ri - 1, jpos] += Cf[wc + ri, ccol]
            end
        end
    end
    return nothing
end

function _qr_child_add_noncontig_par!(
    F::Matrix{T}, Cf::Matrix{T}, ccols, cpos, rmap::Vector{Int}, wc::Int, ntc::Int, ntr::Int
) where {T}
    _parfor_chunks(ntc, true; min_elems=4) do t, lo, hi
        local jpos, ccol
        @inbounds for ci in lo:hi
            jpos = cpos[ccols[wc + ci]]
            ccol = wc + ci
            for ri in 1:ntr
                F[rmap[ri], jpos] += Cf[wc + ri, ccol]
            end
        end
    end
    return nothing
end

function _qr_apply_b1_par!(F::Matrix{T}, col::Int, nr::Int, nc::Int, τk) where {T}
    ncol_out = nc - col
    _parfor_chunks(ncol_out, true; min_elems=4) do t, lo, hi
        local cc, ss
        @inbounds for off in lo:hi
            cc = col + off
            ss = zero(T)
            @simd for rr in col:nr
                ss += conj(F[rr, col]) * F[rr, cc]
            end
            ss *= τk
            if !iszero(ss)
                @simd for rr in col:nr
                    F[rr, cc] -= F[rr, col] * ss
                end
            end
        end
    end
    return nothing
end

function _qr_wy_parallel!(
    F::Matrix{T}, Tsub, kk::Int, nr::Int, pen::Int, nc::Int, b::Int
) where {T}
    ncols = nc - pen
    _parfor_chunks(ncols, true; min_elems=4) do t, lo, hi
        return _qr_wy_manual_cols!(F, Tsub, kk, nr, pen, nc, b, pen + lo, pen + hi)
    end
    return nothing
end

function _qr_emit_r_parallel!(
    Rrow::Vector{Int},
    Rval::Vector{T},
    Rcur::Vector{Int},
    cset,
    F::Matrix{T},
    w::Int,
    nc::Int,
    f::Int,
) where {T}
    rem_cols = nc - w
    _parfor_chunks(rem_cols, true; min_elems=4) do t, lo, hi
        local ci, ccol, pos, v
        @inbounds for off in lo:hi
            ci = w + off
            ccol = cset[ci]
            pos = Rcur[ccol]
            for rloc in 1:w
                v = F[rloc, ci]
                if !iszero(v)
                    Rrow[pos] = f + rloc - 1
                    Rval[pos] = v
                    pos += 1
                end
            end
            Rcur[ccol] = pos
        end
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
    C::SparseMatrixCSC,
    sym::SymbolicQr,
    q::Vector{Int};
    rtol::Real=0.0,
    full::Bool=false,
    enabled::Bool=false,
)
    m = sym.m
    n = sym.n
    T = eltype(C)
    geom = _qr_super_geom(C, sym)
    sup_first = geom.sup_first
    sup_last = geom.sup_last
    col2sup = geom.col2sup
    sup_children = geom.sup_children
    pinv = geom.pinv
    iprow = geom.iprow
    at_ptr = geom.at_ptr
    at_row = geom.at_row
    at_src = geom.at_src
    leftmost = geom.leftmost
    ownall = geom.ownall
    rows_cache = geom.rows_s
    cols_cache = geom.cols_s
    ns = length(sup_first)
    at_val = _acquire_scratch(T, :qr_at, length(at_src))
    @inbounds for t in 1:length(at_src)
        at_val[t] = C.nzval[at_src[t]]
    end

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
    Vi = _acquire_scratch(Int, :qr_vi, est)
    Vx = _acquire_scratch(T, :qr_vx, est)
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
    nb_panel = 8
    qr_work = Vector{T}(undef, 0)
    qr_tau = Vector{T}(undef, 0)
    rmap = Vector{Int}(undef, m)
    front_off = geom.front_off
    frontbuf = _acquire_scratch(T, :qr_fronts, geom.front_total)
    # Reusable compact-WY workspace for all supernodes (fixed width cap x max
    # front columns) instead of per-panel bump allocations in the hot loop.
    maxw_all = 0
    maxnc_all = 0
    @inbounds for s in 1:ns
        w_s = sup_last[s] - sup_first[s] + 1
        w_s > maxw_all && (maxw_all = w_s)
        nc_s = length(cols_cache[s])
        nc_s > maxnc_all && (maxnc_all = nc_s)
    end
    bmax_all = min(nb_panel, maxw_all)
    Wmat = if (is_blas && maxw_all >= 2 && maxnc_all > 1)
        Matrix{T}(undef, bmax_all, maxnc_all)
    else
        Matrix{T}(undef, 0, 0)
    end
    Zmat =
        size(Wmat, 1) > 0 ? Matrix{T}(undef, bmax_all, maxnc_all) : Matrix{T}(undef, 0, 0)
    Tmat = size(Wmat, 1) > 0 ? Matrix{T}(undef, bmax_all, bmax_all) : Matrix{T}(undef, 0, 0)
    gbuf = size(Wmat, 1) > 0 ? Vector{T}(undef, bmax_all) : T[]
    zbuf = size(Wmat, 1) > 0 ? Vector{T}(undef, bmax_all) : T[]

    # No `try/finally` (it would block Mooncake from compiling a rule through
    # the factorization, see `_with_single_blas`): the scratch buffers are
    # released on the normal path.
    # Supernode indices follow ascending columns, so every parent supernode has
    # a larger index than its children: 1:ns is a valid topological order and
    # keeps V/R rows naturally sorted (avoiding per-column CSC sorting).
    GC.@preserve frontbuf begin
        @inbounds for s in 1:ns
            f = sup_first[s]
            l = sup_last[s]
            w = l - f + 1

            cset = cols_cache[s]
            nc = length(cset)
            for idx in 1:nc
                j = cset[idx]
                cpos[j] = idx
                cmark[j] = s
            end
            rset = rows_cache[s]
            nr = length(rset)
            for idx in 1:nr
                rpos[rset[idx]] = idx
            end

            # --- assemble dense frontal ---
            # Boxed (non-isbits) scalars such as `BigFloat` must not be aliased
            # through `unsafe_wrap`: element pointers are not `sizeof(T)` apart
            # and stores would bypass the GC write barrier of `frontbuf`.
            F = if isbitstype(T)
                unsafe_wrap(Array, pointer(frontbuf) + front_off[s] * sizeof(T), (nr, nc))
            else
                Matrix{T}(undef, nr, nc)
            end
            if !isbitstype(T)
                fill!(F, zero(T))
            elseif enabled && Threads.nthreads() > 1 && nr * nc >= (1 << 20)
                _qr_zero_front_par!(frontbuf, front_off[s], nr * nc)
            elseif T === Float64 || T === Float32 || T === ComplexF64 || T === ComplexF32
                ccall(
                    :memset,
                    Ptr{Cvoid},
                    (Ptr{Cvoid}, Cint, Csize_t),
                    pointer(F),
                    0,
                    Csize_t(nr * nc * sizeof(T)),
                )
            else
                fill!(F, zero(T))
            end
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
                crows = rows_cache[c]
                ccols = cols_cache[c]
                nr_c = length(crows)
                nc_c = length(ccols)
                ntr = nr_c - wc
                ntc = nc_c - wc
                (ntr <= 0 || ntc <= 0) && continue
                base = rpos[crows[wc + 1]]
                contiguous = true
                for ri in 1:ntr
                    pos = rpos[crows[wc + ri]]
                    rmap[ri] = pos
                    if pos != base + ri - 1
                        contiguous = false
                    end
                end
                if contiguous
                    if enabled &&
                        Threads.nthreads() > 1 &&
                        ntc >= 8 &&
                        ntr * ntc >= (1 << 18)
                        _qr_child_add_contig_par!(F, Cf, ccols, cpos, wc, ntc, ntr, base)
                    else
                        for ci in 1:ntc
                            jpos = cpos[ccols[wc + ci]]
                            ccol = wc + ci
                            @simd for ri in 1:ntr
                                F[base + ri - 1, jpos] += Cf[wc + ri, ccol]
                            end
                        end
                    end
                else
                    if enabled &&
                        Threads.nthreads() > 1 &&
                        ntc >= 8 &&
                        ntr * ntc >= (1 << 18)
                        _qr_child_add_noncontig_par!(F, Cf, ccols, cpos, rmap, wc, ntc, ntr)
                    else
                        for ci in 1:ntc
                            jpos = cpos[ccols[wc + ci]]
                            ccol = wc + ci
                            for ri in 1:ntr
                                F[rmap[ri], jpos] += Cf[wc + ri, ccol]
                            end
                        end
                    end
                end
            end

            # --- Householder factorization of the leading w columns ---
            # For BlasFloat fronts, call LAPACK's blocked Householder QR on the
            # dense leading block and apply Q^H to the trailing columns with
            # `ormqr!`/`unmqr!` (BLAS-3). Generic/dual element types keep the
            # compact-WY Julia panel implementation.
            # Dense leading blocks use the compact-WY panel path below; Jabr's own
            # dense QR kernels are not needed on the sparse fronts.
            use_lapack = false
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
                    if need > length(Vi) || need > length(Vx)
                        newcap = max(need, 2 * max(length(Vi), length(Vx)))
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
                    pos = Rcur[grow]
                    lim = Rptr[grow + 1]
                    for r in 1:col
                        v = F[r, col]
                        if !iszero(v)
                            if pos < lim
                                Rrow[pos] = f + r - 1
                                Rval[pos] = v
                                pos += 1
                            else
                                push!(orow, f + r - 1)
                                push!(ocol, grow)
                                push!(oval, v)
                            end
                        end
                    end
                    Rcur[grow] = pos
                end
                # Trailing-column R entries, traversed column-major over the
                # frontal block (contiguous F columns) rather than row-wise across
                # widely strided columns.
                for ci in (w + 1):nc
                    ccol = cset[ci]
                    pos = Rcur[ccol]
                    lim = Rptr[ccol + 1]
                    for col in 1:w
                        v = F[col, ci]
                        if !iszero(v)
                            if pos < lim
                                Rrow[pos] = f + col - 1
                                Rval[pos] = v
                                pos += 1
                            else
                                push!(orow, f + col - 1)
                                push!(ocol, ccol)
                                push!(oval, v)
                            end
                        end
                    end
                    Rcur[ccol] = pos
                end
            else
                use_wy = is_blas && w >= 2 && nc > 1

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
                                    Rrow,
                                    Rval,
                                    Rcur,
                                    Rptr,
                                    orow,
                                    ocol,
                                    oval,
                                    f + r - 1,
                                    grow,
                                    v,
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
                                @simd for rr in col:nr
                                    ss += conj(F[rr, col]) * F[rr, cc]
                                end
                                ss *= τk
                                if !iszero(ss)
                                    @simd for rr in col:nr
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
                                ncol_out = nc - col
                                if enabled &&
                                    Threads.nthreads() > 1 &&
                                    ncol_out >= 8 &&
                                    ncol_out * (nr - col) >= (1 << 18)
                                    _qr_apply_b1_par!(F, col, nr, nc, τk)
                                else
                                    for cc in (col + 1):nc
                                        ss = zero(T)
                                        @simd for rr in col:nr
                                            ss += conj(F[rr, col]) * F[rr, cc]
                                        end
                                        ss *= τk
                                        if !iszero(ss)
                                            @simd for rr in col:nr
                                                F[rr, cc] -= F[rr, col] * ss
                                            end
                                        end
                                    end
                                end
                            end
                        end
                    else
                        Tsub = view(Tmat, 1:b, 1:b)
                        fill!(Tsub, zero(T))
                        for j in 1:b
                            τj = tau[f + kk + j - 2]
                            Tsub[j, j] = τj
                            if j > 1
                                for i in 1:(j - 1)
                                    gi = zero(T)
                                    @simd for rr in kk:nr
                                        gi += conj(F[rr, kk + i - 1]) * F[rr, kk + j - 1]
                                    end
                                    gbuf[i] = gi
                                end
                                for i in 1:(j - 1)
                                    hi = zero(T)
                                    for q in 1:(j - 1)
                                        Tsub[i, q] != zero(T) &&
                                            (hi += Tsub[i, q] * gbuf[q])
                                    end
                                    Tsub[i, j] = -τj * hi
                                end
                            end
                        end

                        if pen < nc
                            ncols = nc - pen
                            mwork = nr - kk + 1
                            work_est = ncols * mwork * b
                            if is_blas && b >= 4 && work_est >= 4096
                                V = view(F, kk:nr, kk:pen)
                                Csub = view(F, kk:nr, (pen + 1):nc)
                                W = view(Wmat, 1:b, 1:ncols)
                                Z = view(Zmat, 1:b, 1:ncols)
                                _smul!(W, adjoint(V), Csub, one(T), zero(T))
                                _smul!(Z, adjoint(Tsub), W, one(T), zero(T))
                                _smul!(Csub, V, Z, -one(T), one(T))
                            else
                                if enabled &&
                                    Threads.nthreads() > 1 &&
                                    ncols >= 8 &&
                                    work_est >= (1 << 19)
                                    _qr_wy_parallel!(F, Tsub, kk, nr, pen, nc, b)
                                else
                                    _qr_wy_manual_cols!(
                                        F, Tsub, kk, nr, pen, nc, b, pen + 1, nc
                                    )
                                end
                            end
                        end
                    end
                    kk += b
                end

                # --- store V (columns of the supernode) ---
                for col in 1:w
                    grow = f + col - 1
                    need = nv + (nr - col + 1)
                    if need > length(Vi) || need > length(Vx)
                        newcap = max(need, 2 * max(length(Vi), length(Vx)))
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
                rem_cols = nc - w
                parallel_remit = false
                if enabled &&
                    Threads.nthreads() > 1 &&
                    rem_cols >= 8 &&
                    rem_cols * w >= (1 << 18)
                    all_fit = true
                    for ci in (w + 1):nc
                        ccol = cset[ci]
                        if Rcur[ccol] + w > Rptr[ccol + 1]
                            all_fit = false
                            break
                        end
                    end
                    parallel_remit = all_fit
                end
                if parallel_remit
                    _qr_emit_r_parallel!(Rrow, Rval, Rcur, cset, F, w, nc, f)
                else
                    for ci in (w + 1):nc
                        ccol = cset[ci]
                        pos = Rcur[ccol]
                        lim = Rptr[ccol + 1]
                        for rloc in 1:w
                            v = F[rloc, ci]
                            if !iszero(v)
                                if pos < lim
                                    Rrow[pos] = f + rloc - 1
                                    Rval[pos] = v
                                    pos += 1
                                else
                                    push!(orow, f + rloc - 1)
                                    push!(ocol, ccol)
                                    push!(oval, v)
                                end
                            end
                        end
                        Rcur[ccol] = pos
                    end
                end
            end

            Cblocks[s] = F
        end
    end # GC.@preserve frontbuf
    _release_bump_buffer!()
    _release_scratch!(T, :qr_at, at_val)
    _release_scratch!(T, :qr_fronts, frontbuf)
    Vi_out = Vector{Int}(undef, nv)
    Vx_out = Vector{T}(undef, nv)
    @inbounds if nv > 0
        copyto!(Vi_out, 1, Vi, 1, nv)
        copyto!(Vx_out, 1, Vx, 1, nv)
    end
    _release_scratch!(Int, :qr_vi, Vi)
    _release_scratch!(T, :qr_vx, Vx)
    V = _csc_sorted(m, n, Vp, Vi_out, Vx_out)
    if isempty(orow)
        shrink = false
        @inbounds for j in 1:n
            if Rcur[j] != Rptr[j + 1]
                shrink = true
                break
            end
        end
        if shrink
            Rptr2 = Vector{Int}(undef, n + 1)
            Rptr2[1] = 1
            dst = 1
            @inbounds for j in 1:n
                src = Rptr[j]
                len = Rcur[j] - src
                if len > 0 && dst != src
                    copyto!(Rrow, dst, Rrow, src, len)
                    copyto!(Rval, dst, Rval, src, len)
                end
                dst += len
                Rptr2[j + 1] = dst
            end
            resize!(Rrow, dst - 1)
            resize!(Rval, dst - 1)
            Rptr = Rptr2
        end
        R = _csc_sorted(full ? m : n, n, Rptr, Rrow, Rval)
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
