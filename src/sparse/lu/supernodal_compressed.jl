# Compressed supernodal sparse LU with dynamic partial pivoting.
#
# Clean-room Julia implementation following the compressed-panel formulation
# used by Jabr's native `supernodalLuFaer` engine:
#   * supernodes come from the column elimination tree of AᴴA (fundamental
#     supernodes amalgamated to `supernode_min`, with a width cap);
#   * each supernode assembles only its L panel (active rows × w) from A and
#     the overlapping compressed contribution blocks of earlier supernodes;
#   * a dense tall LU factors the panel; the U panel over the affected trailing
#     columns is solved with the unit-lower diagonal block and emitted directly;
#   * the Schur contribution block stores only the affected trailing columns
#     (scaled columns list) and consolidates overlapping leftover contributions.
#
# Reused panel buffers and one contribution-value arena keep steady-state
# allocations to the emitted factors and the O(#supernodes) metadata.

mutable struct _FaerContrib
    row_off::Int           # 0-based offset into the pooled row-id buffer
    row_len::Int
    col_off::Int           # 0-based offset into the pooled column-id buffer
    col_len::Int
    act_off::Int           # 0-based offset into the pooled active-count buffer
    off::Int               # 0-based offset into the contribution value pool
    active_count::Int
    empty::Bool
end

@inline function _lu_pool_reserve!(buf::Vector{T}, need::Int) where {T}
    if need > length(buf)
        resize!(buf, max(need, max(1024, 2 * length(buf))))
    end
    return nothing
end

@inline function _lu_lower_bound(a::Vector{Int}, off::Int, len::Int, key::Int)
    lo = 1
    hi = len + 1
    @inbounds while lo < hi
        mid = (lo + hi) >>> 1
        if a[off + mid] < key
            lo = mid + 1
        else
            hi = mid
        end
    end
    return lo
end

# Exact structural column counts of the Cholesky factor of AᴴA (same recurrence
# as `qr_etree_counts`, without materializing AᴴA). Returns (R column counts,
# L column counts = `ccL`).
function _lu_column_counts_ata(A::SparseMatrixCSC, parent::Vector{Int})
    m, n = size(A)
    cp = A.colptr
    rv = A.rowval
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
    return colcount, ccL
end

# faer-style supernode partition for supernodal LU: fundamental supernodes
# from exact AᴴA column counts, relaxed child/parent merges gated by zero-fill
# fraction cutoffs (4,100%), (16,80%), (48,10%), (>48,5%), then amalgamation
# to `supernode_min` along compatible parent chains.
function _lu_supernodes_faer(
    A::SparseMatrixCSC, parent::Vector{Int}; supernode_min::Int=16, max_width::Int=0
)
    n = size(A, 1)
    n == 0 && return Int[], Int[], Int[]
    colcount, ccL = _lu_column_counts_ata(A, parent)
    childcount = zeros(Int, n)
    @inbounds for j in 1:n
        p = parent[j]
        p != 0 && (childcount[p] += 1)
    end
    starts = Int[1]
    @inbounds for l in 1:(n - 1)
        same = parent[l] == l + 1 && childcount[l + 1] == 1 && ccL[l] == ccL[l + 1] + 1
        same || push!(starts, l + 1)
    end
    push!(starts, n + 1)
    nf = length(starts) - 1

    # Relaxed merging of adjacent fundamental supernodes (child + 1 == parent).
    if nf > 1
        col2fund = zeros(Int, n)
        @inbounds for s in 1:nf
            for c in starts[s]:(starts[s + 1] - 1)
                col2fund[c] = s
            end
        end
        super_etree = zeros(Int, nf)
        @inbounds for s in 1:nf
            lastc = starts[s + 1] - 1
            p = parent[lastc]
            super_etree[s] = p == 0 ? 0 : col2fund[p]
        end
        sizes = Vector{Int}(undef, nf)
        gstart = Vector{Int}(undef, nf)
        degrees = Vector{Int}(undef, nf)
        @inbounds for s in 1:nf
            sizes[s] = starts[s + 1] - starts[s]
            gstart[s] = starts[s]
            degrees[s] = ccL[starts[s + 1] - 1] - 1
        end
        child_head = zeros(Int, nf)
        child_next = zeros(Int, nf)
        @inbounds for s in nf:-1:1
            p = super_etree[s]
            if p != 0
                child_next[s] = child_head[p]
                child_head[p] = s
            end
        end
        num_zeros = zeros(Int, nf)
        merged_flag = falses(nf)
        cutoff_size = (4, 16, 48, typemax(Int))
        cutoff_zero = (1.0, 0.8, 0.1, 0.05)
        @inbounds for par in 1:nf
            while true
                merging_child = 0
                best_new_zeros = typemax(Int)
                best_merged_zeros = 0
                largest = 0
                ch = child_head[par]
                while ch != 0
                    next_ch = child_next[ch]
                    if ch + 1 == par && !merged_flag[ch]
                        par_size = sizes[par]
                        ch_size = sizes[ch]
                        if ch_size != 0 && ch_size >= largest
                            pdeg = degrees[par]
                            cdeg = degrees[ch]
                            pz = num_zeros[par]
                            cz = num_zeros[ch]
                            raw_new = (par_size + pdeg - cdeg) * ch_size
                            if raw_new >= 0
                                new_zeros = raw_new
                                merged = -1
                                if new_zeros == 0
                                    merged = pz + cz
                                else
                                    total_zeros = new_zeros + pz + cz
                                    combined = ch_size + par_size
                                    expanded =
                                        (combined * (combined + 1)) ÷ 2 + pdeg * combined
                                    for t in 1:4
                                        if cutoff_size[t] >= combined &&
                                            expanded * cutoff_zero[t] >= total_zeros
                                            merged = total_zeros
                                            break
                                        end
                                    end
                                end
                                if merged >= 0
                                    proposed = merged - (pz + cz)
                                    if ch_size > largest || proposed < best_new_zeros
                                        merging_child = ch
                                        best_new_zeros = proposed
                                        best_merged_zeros = merged
                                        largest = ch_size
                                    end
                                end
                            end
                        end
                    end
                    ch = next_ch
                end
                if merging_child != 0
                    ch = merging_child
                    sizes[par] += sizes[ch]
                    gstart[par] = gstart[ch]
                    sizes[ch] = 0
                    num_zeros[par] = best_merged_zeros
                    merged_flag[ch] = true
                else
                    break
                end
            end
        end
        # Compress relaxed partition back to contiguous starts.
        starts = Int[]
        sizehint!(starts, nf + 1)
        @inbounds for s in 1:nf
            sizes[s] == 0 && continue
            push!(starts, gstart[s])
        end
        push!(starts, n + 1)
    end

    nc = length(starts) - 1
    # Amalgamate adjacent parent-chain groups to `supernode_min`, optionally
    # splitting wide groups (`max_width > 0`) in the same pass.
    out_start = Int[]
    i = 1
    while i <= nc
        push!(out_start, starts[i])
        l = starts[i + 1] - 1
        while i < nc &&
              l - out_start[end] + 1 < supernode_min &&
              parent[l] != 0 &&
              parent[l] <= starts[i + 2] - 1 &&
              ccL[l] >= ccL[starts[i + 1]]
            i += 1
            l = starts[i + 1] - 1
        end
        i += 1
    end
    push!(out_start, n + 1)
    if max_width > 0
        split_start = Int[out_start[1]]
        for t in 1:(length(out_start) - 1)
            a = out_start[t]
            b = out_start[t + 1] - 1
            if b - a + 1 > max_width
                c = a
                while c <= b
                    e = min(c + max_width - 1, b)
                    push!(split_start, e + 1)
                    c = e + 1
                end
            else
                push!(split_start, b + 1)
            end
        end
        out_start = split_start
    end
    ns = length(out_start) - 1
    sup_first = Vector{Int}(undef, ns)
    sup_last = Vector{Int}(undef, ns)
    col2sup = zeros(Int, n)
    @inbounds for s in 1:ns
        f = out_start[s]
        l = out_start[s + 1] - 1
        sup_first[s] = f
        sup_last[s] = l
        for c in f:l
            col2sup[c] = s
        end
    end
    return sup_first, sup_last, col2sup
end

@inline function _lu_ll_append!(
    head::Vector{Int},
    tail::Vector{Int},
    nxt::Vector{Int},
    val::Vector{Int},
    used::Int,
    key::Int,
    v::Int,
)
    if used == length(nxt)
        cap = max(used + 1, max(64, 2 * used))
        resize!(nxt, cap)
        resize!(val, cap)
    end
    used += 1
    val[used] = v
    nxt[used] = 0
    t = tail[key]
    if t == 0
        head[key] = used
    else
        nxt[t] = used
    end
    tail[key] = used
    return used
end

@inline function _bit_set!(bits::Vector{UInt64}, idx::Int)
    i0 = idx - 1
    @inbounds bits[(i0 >>> 6) + 1] |= (one(UInt64) << (i0 & 63))
    return nothing
end

@inline function _bit_test(bits::Vector{UInt64}, idx::Int)
    i0 = idx - 1
    @inbounds return (bits[(i0 >>> 6) + 1] & (one(UInt64) << (i0 & 63))) != 0
end

function _lu_compressed_structure(A::SparseMatrixCSC, supernode_min::Int, max_width::Int)
    tag = (:lu_super, Int(supernode_min), Int(max_width))
    hit = _cache_get(_LU_SUPER_CACHE, A, tag)
    if hit !== nothing
        return hit::Tuple{Vector{Int},Vector{Int},Vector{Int}}
    end
    parent = etree_ata(A)
    sup_first, sup_last, col2sup = _lu_supernodes_faer(
        A, parent; supernode_min=supernode_min, max_width=max_width
    )
    val = (sup_first, sup_last, col2sup)
    _cache_put!(_LU_SUPER_CACHE, A, tag, val)
    return val
end

function _lu_solve_u_cols_range!(
    subuf::Vector{T}, f::Matrix{T}, w::Int, ncols::Int, jlo::Int, jhi::Int
) where {T}
    @inbounds for l in 1:(w - 1)
        lrow = (l - 1) * ncols
        for k in (l + 1):w
            a = f[k, l]
            iszero(a) && continue
            krow = (k - 1) * ncols
            @simd for j in jlo:jhi
                subuf[krow + j] = muladd(-a, subuf[lrow + j], subuf[krow + j])
            end
        end
    end
    return nothing
end

function _lu_contrib_cols_range!(
    valpool::Vector{T},
    subuf::Vector{T},
    f::Matrix{T},
    ncols::Int,
    w::Int,
    nract::Int,
    coff::Int,
    cactive::Vector{Int},
    act_off::Int,
    jlo::Int,
    jhi::Int,
) where {T}
    @inbounds for j in jlo:jhi
        jb = coff + (j - 1) * nract
        if w <= 8
            # Accumulate a narrow panel column in registers (4 rows at a time),
            # mirroring the native `panelGemmCols` small-k kernel.
            i = 1
            while i + 3 <= nract
                a0 = zero(T)
                a1 = zero(T)
                a2 = zero(T)
                a3 = zero(T)
                for k in 1:w
                    b = subuf[(k - 1) * ncols + j]
                    a0 = muladd(f[w + i, k], b, a0)
                    a1 = muladd(f[w + i + 1, k], b, a1)
                    a2 = muladd(f[w + i + 2, k], b, a2)
                    a3 = muladd(f[w + i + 3, k], b, a3)
                end
                valpool[jb + i] = a0
                valpool[jb + i + 1] = a1
                valpool[jb + i + 2] = a2
                valpool[jb + i + 3] = a3
                i += 4
            end
            while i <= nract
                acc = zero(T)
                for k in 1:w
                    b = subuf[(k - 1) * ncols + j]
                    acc = muladd(f[w + i, k], b, acc)
                end
                valpool[jb + i] = acc
                i += 1
            end
        else
            @simd for i in 1:nract
                valpool[jb + i] = zero(T)
            end
            for k in 1:w
                b = subuf[(k - 1) * ncols + j]
                iszero(b) && continue
                @simd for i in 1:nract
                    valpool[jb + i] = muladd(f[w + i, k], b, valpool[jb + i])
                end
            end
        end
        cnt = 0
        for i in 1:nract
            !iszero(valpool[jb + i]) && (cnt += 1)
        end
        cactive[act_off + j] = cnt
    end
    return nothing
end

# Small top-level wrappers keep the chunk-runner closures out of the large
# factorization function so its serial path stays fully type-inferred.
function _lu_solve_u_parallel!(subuf::Vector{T}, f::Matrix{T}, w::Int, ncols::Int) where {T}
    _parfor_chunks(ncols, true; min_elems=4) do t, lo, hi
        return _lu_solve_u_cols_range!(subuf, f, w, ncols, lo, hi)
    end
    return nothing
end

function _lu_contrib_parallel!(
    valpool::Vector{T},
    subuf::Vector{T},
    f::Matrix{T},
    ncols::Int,
    w::Int,
    nract::Int,
    coff::Int,
    cactive::Vector{Int},
    act_off::Int,
) where {T}
    _parfor_chunks(ncols, true; min_elems=4) do t, lo, hi
        return _lu_contrib_cols_range!(
            valpool, subuf, f, ncols, w, nract, coff, cactive, act_off, lo, hi
        )
    end
    return nothing
end

function _supernodal_lu_faer(
    A::SparseMatrixCSC{T},
    tol::Real,
    q::Vector{Int};
    supernode_min::Int=16,
    max_width::Int=_lu_supernode_cap(size(A, 1)),
    enabled::Bool=false,
) where {T}
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("LU requires a square matrix"))
    sup_first, sup_last, col2sup = _lu_compressed_structure(A, supernode_min, max_width)
    ns = length(sup_first)
    if n == 0
        return LuFactor(
            SparseMatrixCSC(n, n, ones(Int, 1), Int[], T[]),
            SparseMatrixCSC(n, n, ones(Int, 1), Int[], T[]),
            Int[],
            Int[],
            copy(q),
            invperm(q),
        )
    end
    maxw = 0
    @inbounds for s in 1:ns
        w = sup_last[s] - sup_first[s] + 1
        w > maxw && (maxw = w)
    end

    # Row-wise pattern of A (At column r = entries of row r of A); values are
    # gathered from A.nzval through the cached source-index map.
    atp, ati, atsrc = _cached_transpose_pattern(A)
    atnz = A.nzval

    row_perm = collect(1:n)
    row_perm_inv = collect(1:n)
    row_local = zeros(Int, n)
    col_local = zeros(Int, n)
    row_bits = zeros(UInt64, (n + 63) >>> 6)
    col_bits = zeros(UInt64, (n + 63) >>> 6)
    visited = zeros(Int, ns)

    # Flat intrusive linked lists for the compressed up/down dependencies:
    # supernode j's list of earlier contribs (u_*) and row r's list of
    # supernodes that contribute to it (l_*). This avoids n + ns heap arrays
    # per factorization and mirrors the native arena-backed lists.
    u_head = zeros(Int, ns)
    u_tail = zeros(Int, ns)
    l_head = zeros(Int, n)
    l_tail = zeros(Int, n)
    u_next = _acquire_scratch(Int, :lu_unext, 0)
    u_val = _acquire_scratch(Int, :lu_uval, 0)
    l_next = _acquire_scratch(Int, :lu_lnext, 0)
    l_val = _acquire_scratch(Int, :lu_lval, 0)
    crow_pool = _acquire_scratch(Int, :lu_crow, 0)
    ccol_pool = _acquire_scratch(Int, :lu_ccol, 0)
    cact_pool = _acquire_scratch(Int, :lu_cact, 0)
    crow_len = 0
    ccol_len = 0
    cact_len = 0
    ulen = 0
    llen = 0
    contrib = Vector{Union{Nothing,_FaerContrib}}(nothing, ns)

    rows = Vector{Int}(undef, n)
    scols = Vector{Int}(undef, n)
    dlist = Vector{Int}(undef, ns)
    match_di = Vector{Int}(undef, n)
    match_pos = Vector{Int}(undef, n)

    # Reused dense panel scratch buffers (nr ≤ n, w ≤ maxw, ncols ≤ n).
    fbuf = _acquire_scratch(T, :lu_f, n * maxw)
    subuf = _acquire_scratch(T, :lu_su, maxw * n)

    # Flat growable emission buffers (pooled across calls; length is capacity,
    # *_len tracks the live prefix).
    Lrbuf = _acquire_scratch(Int, :lu_lr, 0)
    Lvbuf = _acquire_scratch(T, :lu_lv, 0)
    Urbuf = _acquire_scratch(Int, :lu_ur, 0)
    Ucbuf = _acquire_scratch(Int, :lu_uc, 0)
    Uvbuf = _acquire_scratch(T, :lu_uv, 0)
    Lp = Vector{Int}(undef, n + 1)
    Llen = 0
    Ulen = 0

    valpool = _acquire_scratch(T, :lu_vals, 0)
    pool_cap = length(valpool)
    pool_len = 0

    GC.@preserve fbuf subuf begin
        @inbounds for s in 1:ns
            sb = sup_first[s]
            se = sup_last[s]
            w = se - sb + 1
            w <= 0 && continue
            stamp = s

            # 1. Active row set: entries of A in the supernode columns plus rows of
            #    overlapping previous contribution blocks.
            fill!(row_bits, zero(UInt64))
            nr = 0
            for j0 in sb:se
                for p in A.colptr[j0]:(A.colptr[j0 + 1] - 1)
                    orig = A.rowval[p]
                    row_perm_inv[orig] < sb && continue
                    if !_bit_test(row_bits, orig)
                        _bit_set!(row_bits, orig)
                        nr += 1
                    end
                end
            end
            e = u_head[s]
            while e != 0
                d = u_val[e]
                e = u_next[e]
                c = contrib[d]
                c isa _FaerContrib || continue
                c.empty && continue
                nc_d = c.col_len
                co_d = c.col_off
                st = _lu_lower_bound(ccol_pool, co_d, nc_d, sb)
                (st <= nc_d && ccol_pool[co_d + st] <= se) || continue
                ro_d = c.row_off
                for ri_d in 1:c.row_len
                    orig = crow_pool[ro_d + ri_d]
                    row_perm_inv[orig] < sb && continue
                    if !_bit_test(row_bits, orig)
                        _bit_set!(row_bits, orig)
                        nr += 1
                    end
                end
            end
            nr < w && throw(SingularException(sb))
            nr == 0 && continue
            nrows = 0
            for wi in eachindex(row_bits)
                word = row_bits[wi]
                base = (wi - 1) << 6
                while word != 0
                    tz = trailing_zeros(word)
                    r = base + Int(tz) + 1
                    if r <= n
                        nrows += 1
                        rows[nrows] = r
                    end
                    word &= word - 1
                end
            end
            nr = nrows
            for i in 1:nr
                row_local[rows[i]] = i
            end

            # 2. Assemble L panel f (nr × w) from A.
            # Non-isbits scalars (e.g. `BigFloat`) cannot be aliased through
            # `unsafe_wrap` (stores would bypass the GC write barrier).
            f = if isbitstype(T)
                unsafe_wrap(Array, pointer(fbuf), (nr, w))
            else
                Matrix{T}(undef, nr, w)
            end
            for jc in 1:w
                @simd for i in 1:nr
                    f[i, jc] = zero(T)
                end
            end
            for j0 in sb:se
                jc = j0 - sb + 1
                for p in A.colptr[j0]:(A.colptr[j0 + 1] - 1)
                    orig = A.rowval[p]
                    row_perm_inv[orig] < sb && continue
                    ri = row_local[orig]
                    ri == 0 && continue
                    f[ri, jc] += A.nzval[p]
                end
            end

            # 3. Subtract overlapping contributions of earlier supernodes into f.
            e = u_head[s]
            while e != 0
                d = u_val[e]
                e = u_next[e]
                c = contrib[d]
                c isa _FaerContrib || continue
                c.empty && continue
                nc_d = c.col_len
                co_d = c.col_off
                ao_d = c.act_off
                st = _lu_lower_bound(ccol_pool, co_d, nc_d, sb)
                mid = _lu_lower_bound(ccol_pool, co_d, nc_d, se + 1)
                st >= mid && continue
                nrd = c.row_len
                ro_d = c.row_off
                nm = 0
                for di in 1:nrd
                    orig = crow_pool[ro_d + di]
                    row_perm_inv[orig] < sb && continue
                    rl = row_local[orig]
                    rl == 0 && continue
                    nm += 1
                    match_di[nm] = di
                    match_pos[nm] = rl
                end
                nm == 0 && continue
                coff = c.off
                for dj in st:(mid - 1)
                    cact_pool[ao_d + dj] <= 0 && continue
                    col = ccol_pool[co_d + dj]
                    sj = col - sb + 1
                    cbase = coff + (dj - 1) * nrd
                    taken = 0
                    for m in 1:nm
                        idx = cbase + match_di[m] - 1
                        v = valpool[idx + 1]
                        iszero(v) && continue
                        valpool[idx + 1] = zero(T)
                        f[match_pos[m], sj] -= v
                        taken += 1
                    end
                    cact_pool[ao_d + dj] -= taken
                    if cact_pool[ao_d + dj] == 0
                        c.active_count -= 1
                    end
                end
                if c.active_count == 0
                    c.empty = true
                end
            end

            # 4. Dense tall LU of the panel with partial pivoting.
            _tall_lu!(f, rows, w, true)
            # Dense pivoting reorders `rows`; refresh the local row mapping so the
            # U-panel and contribution stages address the new order.
            for i in 1:nr
                row_local[rows[i]] = i
            end

            # 5. Update the global row permutation: first w rows are pivots.
            for k in 1:w
                orig = rows[k]
                kk = row_perm_inv[orig]
                target = sb + k - 1
                if kk != target
                    other = row_perm[target]
                    row_perm[target] = orig
                    row_perm_inv[orig] = target
                    row_perm[kk] = other
                    row_perm_inv[other] = kk
                end
            end

            # 6. Emit internal U entries and unit-diagonal/subdiagonal L entries.
            needL = Llen + w * nr
            if needL > length(Lrbuf) || needL > length(Lvbuf)
                newcap = max(needL, max(1024, 2 * max(length(Lrbuf), length(Lvbuf))))
                needL > length(Lrbuf) && resize!(Lrbuf, newcap)
                needL > length(Lvbuf) && resize!(Lvbuf, newcap)
            end
            internal_ucap = (w * (w + 1)) ÷ 2
            needU = Ulen + internal_ucap
            if needU > length(Urbuf) || needU > length(Ucbuf) || needU > length(Uvbuf)
                newcap = max(
                    needU, max(1024, 2 * max(length(Urbuf), length(Ucbuf), length(Uvbuf)))
                )
                needU > length(Urbuf) && resize!(Urbuf, newcap)
                needU > length(Ucbuf) && resize!(Ucbuf, newcap)
                needU > length(Uvbuf) && resize!(Uvbuf, newcap)
            end
            for k in 1:w
                col = sb + k - 1
                Lp[col] = Llen + 1
                Llen += 1
                Lrbuf[Llen] = rows[k]
                Lvbuf[Llen] = one(T)
                for i in (k + 1):nr
                    v = f[i, k]
                    if !iszero(v) && (tol <= 0 || abs(v) > tol)
                        Llen += 1
                        Lrbuf[Llen] = rows[i]
                        Lvbuf[Llen] = v
                    end
                end
                for j in 1:k
                    v = f[j, k]
                    if !iszero(v)
                        Ulen += 1
                        Urbuf[Ulen] = sb + j - 1
                        Ucbuf[Ulen] = col
                        Uvbuf[Ulen] = v
                    end
                end
            end

            # 7. Determine trailing columns affected by this supernode's pivot rows.
            fill!(col_bits, zero(UInt64))
            ndlist = 0
            for k in 1:w
                pivot_orig = rows[k]
                for p in atp[pivot_orig]:(atp[pivot_orig + 1] - 1)
                    col = ati[p]
                    col <= se && continue
                    _bit_set!(col_bits, col)
                end
                e = l_head[pivot_orig]
                while e != 0
                    d = l_val[e]
                    e = l_next[e]
                    visited[d] == stamp && continue
                    visited[d] = stamp
                    c = contrib[d]
                    c isa _FaerContrib || continue
                    c.empty && continue
                    ndlist += 1
                    dlist[ndlist] = d
                    nc_d = c.col_len
                    co_d = c.col_off
                    st = _lu_lower_bound(ccol_pool, co_d, nc_d, se + 1)
                    for dj in st:nc_d
                        _bit_set!(col_bits, ccol_pool[co_d + dj])
                    end
                end
            end
            ncols = 0
            for wi in eachindex(col_bits)
                word = col_bits[wi]
                base = (wi - 1) << 6
                while word != 0
                    tz = trailing_zeros(word)
                    col = base + Int(tz) + 1
                    if col <= n
                        ncols += 1
                        scols[ncols] = col
                    end
                    word &= word - 1
                end
            end
            for idx in 1:ncols
                col = scols[idx]
                col_local[col] = idx
                j_node = col2sup[col]
                if j_node > s
                    t = u_tail[j_node]
                    if t == 0 || u_val[t] != s
                        ulen = _lu_ll_append!(
                            u_head, u_tail, u_next, u_val, ulen, j_node, s
                        )
                    end
                end
            end

            # U panel is stored row-major in the flat scratch buffer: logical
            # (w × ncols), element (k, j) at subuf[(k-1)*ncols + j].
            if ncols > 0
                @simd for t in 1:(w * ncols)
                    subuf[t] = zero(T)
                end
                # Assemble A for pivot rows in the trailing columns.
                for k in 1:w
                    pivot_orig = rows[k]
                    kbase = (k - 1) * ncols
                    for p in atp[pivot_orig]:(atp[pivot_orig + 1] - 1)
                        col = ati[p]
                        col <= se && continue
                        idx = col_local[col]
                        idx == 0 && continue
                        subuf[kbase + idx] += atnz[atsrc[p]]
                    end
                end
                # Apply updates from prior contributions to the pivot rows.
                for dl in 1:ndlist
                    d = dlist[dl]
                    c = contrib[d]
                    c isa _FaerContrib || continue
                    c.empty && continue
                    nc_d = c.col_len
                    co_d = c.col_off
                    ao_d = c.act_off
                    st = _lu_lower_bound(ccol_pool, co_d, nc_d, se + 1)
                    st > nc_d && continue
                    nrd = c.row_len
                    ro_d = c.row_off
                    nm = 0
                    for di in 1:nrd
                        orig = crow_pool[ro_d + di]
                        pi = row_perm_inv[orig]
                        (sb <= pi <= se) || continue
                        si = row_local[orig]
                        (1 <= si <= w) || continue
                        nm += 1
                        match_di[nm] = di
                        match_pos[nm] = si
                    end
                    nm == 0 && continue
                    coff = c.off
                    for dj in st:nc_d
                        cact_pool[ao_d + dj] <= 0 && continue
                        col = ccol_pool[co_d + dj]
                        sj = col_local[col]
                        sj == 0 && continue
                        cbase = coff + (dj - 1) * nrd
                        taken = 0
                        for m in 1:nm
                            idx = cbase + match_di[m] - 1
                            v = valpool[idx + 1]
                            iszero(v) && continue
                            valpool[idx + 1] = zero(T)
                            subuf[(match_pos[m] - 1) * ncols + sj] -= v
                            taken += 1
                        end
                        cact_pool[ao_d + dj] -= taken
                        if cact_pool[ao_d + dj] == 0
                            c.active_count -= 1
                        end
                    end
                    if c.active_count == 0
                        c.empty = true
                    end
                end
                # Solve U panel = L11^{-1} * sU (unit lower L11 in f). Rows of sU
                # are contiguous (row-major), so each elimination is a SIMD axpy;
                # columns are independent, so large panels split across threads.
                if enabled &&
                    Threads.nthreads() > 1 &&
                    ncols >= 8 &&
                    w * w * ncols >= (1 << 21)
                    _lu_solve_u_parallel!(subuf, f, w, ncols)
                else
                    _lu_solve_u_cols_range!(subuf, f, w, ncols, 1, ncols)
                end
                # Emit U entries for trailing columns.
                needUe = Ulen + w * ncols
                if needUe > length(Urbuf) ||
                    needUe > length(Ucbuf) ||
                    needUe > length(Uvbuf)
                    newcap = max(
                        needUe,
                        max(1024, 2 * max(length(Urbuf), length(Ucbuf), length(Uvbuf))),
                    )
                    needUe > length(Urbuf) && resize!(Urbuf, newcap)
                    needUe > length(Ucbuf) && resize!(Ucbuf, newcap)
                    needUe > length(Uvbuf) && resize!(Uvbuf, newcap)
                end
                for k in 1:w
                    rglob = sb + k - 1
                    kbase = (k - 1) * ncols
                    for idx in 1:ncols
                        v = subuf[kbase + idx]
                        iszero(v) && continue
                        Ulen += 1
                        Urbuf[Ulen] = rglob
                        Ucbuf[Ulen] = scols[idx]
                        Uvbuf[Ulen] = v
                    end
                end
            end

            # 8. Build contribution block and consolidate leftover overlapping
            #    contributions, then register active rows/columns.
            nract = nr - w
            if nract > 0 && ncols > 0
                ro_off = crow_len
                crow_len += nract
                _lu_pool_reserve!(crow_pool, crow_len)
                for i in 1:nract
                    crow_pool[ro_off + i] = rows[w + i]
                end
                co_off = ccol_len
                ccol_len += ncols
                _lu_pool_reserve!(ccol_pool, ccol_len)
                for j in 1:ncols
                    ccol_pool[co_off + j] = scols[j]
                end
                ao_off = cact_len
                cact_len += ncols
                _lu_pool_reserve!(cact_pool, cact_len)
                for j in 1:ncols
                    cact_pool[ao_off + j] = 0
                end
                need = nract * ncols
                if pool_len + need > length(valpool)
                    resize!(valpool, max(2 * length(valpool), pool_len + need + 1024))
                    pool_cap = length(valpool)
                end
                coff = pool_len
                pool_len += need
                if enabled &&
                    Threads.nthreads() > 1 &&
                    ncols >= 8 &&
                    ncols * nract * w >= (1 << 21)
                    _lu_contrib_parallel!(
                        valpool, subuf, f, ncols, w, nract, coff, cact_pool, ao_off
                    )
                else
                    _lu_contrib_cols_range!(
                        valpool,
                        subuf,
                        f,
                        ncols,
                        w,
                        nract,
                        coff,
                        cact_pool,
                        ao_off,
                        1,
                        ncols,
                    )
                end
                c = _FaerContrib(ro_off, nract, co_off, ncols, ao_off, coff, 0, false)
                active_count = 0
                for j in 1:ncols
                    cact_pool[ao_off + j] > 0 && (active_count += 1)
                end
                c.active_count = active_count
                active_count == 0 && (c.empty = true)

                # Merge leftovers from earlier contributions that overlap c's rows
                # and have columns beyond this supernode's columns.
                e = u_head[s]
                while e != 0
                    d = u_val[e]
                    e = u_next[e]
                    cd = contrib[d]
                    cd isa _FaerContrib || continue
                    cd.empty && continue
                    nc_d = cd.col_len
                    co_d = cd.col_off
                    ao_d = cd.act_off
                    st = _lu_lower_bound(ccol_pool, co_d, nc_d, se + 1)
                    st > nc_d && continue
                    nrd = cd.row_len
                    ro_d = cd.row_off
                    nm = 0
                    for di in 1:nrd
                        orig = crow_pool[ro_d + di]
                        rl = row_local[orig]
                        (rl <= w) && continue
                        nm += 1
                        match_di[nm] = di
                        match_pos[nm] = rl - w
                    end
                    nm == 0 && continue
                    doff = cd.off
                    for dj in st:nc_d
                        cact_pool[ao_d + dj] <= 0 && continue
                        col = ccol_pool[co_d + dj]
                        sj = col_local[col]
                        sj == 0 && continue
                        dbase = doff + (dj - 1) * nrd
                        cbase = coff + (sj - 1) * nract
                        taken = 0
                        delta = 0
                        for m in 1:nm
                            didx = dbase + match_di[m]
                            v = valpool[didx]
                            iszero(v) && continue
                            valpool[didx] = zero(T)
                            taken += 1
                            cidx = cbase + match_pos[m]
                            old = valpool[cidx]
                            nv = old + v
                            valpool[cidx] = nv
                            if iszero(old) && !iszero(nv)
                                delta += 1
                            elseif !iszero(old) && iszero(nv)
                                delta -= 1
                            end
                        end
                        if taken != 0
                            cact_pool[ao_off + sj] += delta
                            cact_pool[ao_d + dj] -= taken
                            if cact_pool[ao_d + dj] == 0
                                cd.active_count -= 1
                            end
                        end
                    end
                    if cd.active_count == 0
                        cd.empty = true
                    end
                end
                ac = 0
                for j in 1:ncols
                    cact_pool[ao_off + j] > 0 && (ac += 1)
                end
                c.active_count = ac
                c.empty = ac == 0
                contrib[s] = c
                for i in (w + 1):nr
                    orig = rows[i]
                    if row_perm_inv[orig] > se
                        llen = _lu_ll_append!(l_head, l_tail, l_next, l_val, llen, orig, s)
                    end
                end
            else
                if nract > 0
                    for i in (w + 1):nr
                        orig = rows[i]
                        if row_perm_inv[orig] > se
                            llen = _lu_ll_append!(
                                l_head, l_tail, l_next, l_val, llen, orig, s
                            )
                        end
                    end
                end
            end

            # 9. Reset per-supernode local index maps.
            for i in 1:nr
                row_local[rows[i]] = 0
            end
            for idx in 1:ncols
                col_local[scols[idx]] = 0
            end
        end
    end # GC.@preserve

    _release_scratch!(T, :lu_f, fbuf)
    _release_scratch!(T, :lu_su, subuf)
    _release_scratch!(T, :lu_vals, valpool)
    _release_scratch!(Int, :lu_unext, u_next)
    _release_scratch!(Int, :lu_uval, u_val)
    _release_scratch!(Int, :lu_lnext, l_next)
    _release_scratch!(Int, :lu_lval, l_val)
    _release_scratch!(Int, :lu_crow, crow_pool)
    _release_scratch!(Int, :lu_ccol, ccol_pool)
    _release_scratch!(Int, :lu_cact, cact_pool)

    # Final L assembly. For narrow patterns use Zig's row-bucket pass: bucket
    # the emitted entries by original row, then stream rows in final pivot order
    # into each column's reserved slots so every column lands already sorted
    # (no per-column comparison sort, O(nnz(L))). Dense patterns keep the
    # direct compare pass below.
    Lp[n + 1] = Llen + 1
    Lnorm = Llen
    Li = Vector{Int}(undef, Llen)
    Lx = Vector{T}(undef, Llen)
    dense_pattern = 2 * length(A.rowval) >= n * n
    if Llen > 0 && !dense_pattern
        rowptr = Vector{Int}(undef, n + 1)
        rowcnt = zeros(Int, n)
        @inbounds for t in 1:Llen
            rowcnt[Lrbuf[t]] += 1
        end
        rowptr[1] = 1
        @inbounds for r in 1:n
            rowptr[r + 1] = rowptr[r] + rowcnt[r]
        end
        row_col = _acquire_scratch(Int, :lu_rowc, Llen)
        row_val = _acquire_scratch(T, :lu_rowv, Llen)
        rfill = copy(rowptr)
        @inbounds for col in 1:n
            c0 = Lp[col]
            c1 = Lp[col + 1] - 1
            for p in c0:c1
                r = Lrbuf[p]
                dst = rfill[r]
                row_col[dst] = col
                row_val[dst] = Lvbuf[p]
                rfill[r] = dst + 1
            end
        end
        cur = copy(Lp)
        @inbounds for pivpos in 1:n
            orig = row_perm[pivpos]
            q0 = rowptr[orig]
            q1 = rowptr[orig + 1] - 1
            for q in q0:q1
                col = row_col[q]
                dst = cur[col]
                Li[dst] = pivpos
                Lx[dst] = row_val[q]
                cur[col] = dst + 1
            end
        end
        _release_scratch!(Int, :lu_rowc, row_col)
        _release_scratch!(T, :lu_rowv, row_val)
    else
        @inbounds for t in 1:Llen
            Lrbuf[t] = row_perm_inv[Lrbuf[t]]
        end
        @inbounds for j in 1:n
            c0 = Lp[j]
            c1 = Lp[j + 1] - 1
            m = c1 - c0 + 1
            if m > 1
                sorted = true
                prev = Lrbuf[c0]
                for t in (c0 + 1):c1
                    r = Lrbuf[t]
                    if r < prev
                        sorted = false
                        break
                    end
                    prev = r
                end
                if !sorted
                    if m <= 64
                        for i in (c0 + 1):c1
                            r = Lrbuf[i]
                            v = Lvbuf[i]
                            k = i - 1
                            while k >= c0 && Lrbuf[k] > r
                                Lrbuf[k + 1] = Lrbuf[k]
                                Lvbuf[k + 1] = Lvbuf[k]
                                k -= 1
                            end
                            Lrbuf[k + 1] = r
                            Lvbuf[k + 1] = v
                        end
                    else
                        seg_r = Lrbuf[c0:c1]
                        seg_v = Lvbuf[c0:c1]
                        perm = sortperm(seg_r)
                        @inbounds for t in 1:m
                            Lrbuf[c0 + t - 1] = seg_r[perm[t]]
                            Lvbuf[c0 + t - 1] = seg_v[perm[t]]
                        end
                    end
                end
            end
            @inbounds for t in c0:c1
                Li[t] = Lrbuf[t]
                Lx[t] = Lvbuf[t]
            end
        end
    end
    L = _csc_sorted(n, n, Lp, Li, Lx)

    # Final U assembly by stable counting sort on the column id (rows within
    # each column were emitted in ascending pivot-position order).
    Ucnt = zeros(Int, n)
    @inbounds for t in 1:Ulen
        Ucnt[Ucbuf[t]] += 1
    end
    Up = Vector{Int}(undef, n + 1)
    Up[1] = 1
    @inbounds for j in 1:n
        Up[j + 1] = Up[j] + Ucnt[j]
    end
    Ui = Vector{Int}(undef, Ulen)
    Ux = Vector{T}(undef, Ulen)
    Ufill = copy(Up)
    @inbounds for t in 1:Ulen
        col = Ucbuf[t]
        p = Ufill[col]
        Ui[p] = Urbuf[t]
        Ux[p] = Uvbuf[t]
        Ufill[col] = p + 1
    end
    U = _csc_sorted(n, n, Up, Ui, Ux)

    _release_scratch!(Int, :lu_lr, Lrbuf)
    _release_scratch!(T, :lu_lv, Lvbuf)
    _release_scratch!(Int, :lu_ur, Urbuf)
    _release_scratch!(Int, :lu_uc, Ucbuf)
    _release_scratch!(T, :lu_uv, Uvbuf)

    p = copy(row_perm)
    return LuFactor(L, U, p, invperm(p), copy(q), invperm(q))
end
