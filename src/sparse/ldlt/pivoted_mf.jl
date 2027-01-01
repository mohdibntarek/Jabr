# Multifrontal supernodal LDLᵀ with 1×1/2×2 Bunch–Kaufman pivoting and
# delayed pivots.
#
# Clean-room implementation from the published algorithms:
#   * J. R. Bunch & L. Kaufman, "Some stable methods for calculating inertia
#     and solving symmetric linear systems", Math. Comp. 31 (1977) 163–179.
#   * I. S. Duff & J. K. Reid, "The multifrontal solution of indefinite sparse
#     symmetric linear systems", ACM TOMS 9 (1983) 302–325.
#   * G. H. Golub & C. F. Van Loan, Matrix Computations (4th ed.), §4.4.
#   * Blocked panel/pivot layout follows the permissively licensed LAPACK
#     sytrf/lasyf algorithm description (modified BSD-3-Clause); see
#     THIRD_PARTY_NOTICES.md.
#
# Each supernode of the symbolic assembly tree is a dense frontal matrix. A
# panel of fully-summed columns is factored with Bunch–Kaufman pivoting; the
# trailing update is a single BLAS-3 matrix product per panel, and 2×2 swaps /
# delayed columns are carried through the frontal row permutations. Columns
# that would require pivoting with a non-fully-summed external row are delayed
# to the parent front, preserving the sparse multifrontal structure.

struct _PivotedContrib{T}
    vars::Vector{Int}
    C::Vector{T}
    delayed::Vector{Int}
end

function _pivoted_swap_sym!(F, a::Int, b::Int, lo::Int, P::Int)
    a == b && return nothing
    a > b && ((a, b) = (b, a))
    @inbounds begin
        F[a, a], F[b, b] = F[b, b], F[a, a]
        for k in lo:(a - 1)
            F[a, k], F[b, k] = F[b, k], F[a, k]
        end
        for k in (a + 1):(b - 1)
            x = F[k, a]
            y = F[b, k]
            F[k, a] = conj(y)
            F[b, k] = conj(x)
        end
        F[b, a] = conj(F[b, a])
        for k in (b + 1):P
            F[k, a], F[k, b] = F[k, b], F[k, a]
        end
        F[a, a] = real(F[a, a])
        F[b, b] = real(F[b, b])
    end
    return nothing
end

@inline function _pivoted_reserve_l!(Li::Vector{Int}, Lx::Vector{T}, need::Int) where {T}
    if need > length(Li)
        newcap = max(2 * length(Li), need + 1024)
        resize!(Li, newcap)
        resize!(Lx, newcap)
    end
    return nothing
end

@inline function _pivoted_push_l!(
    Li::Vector{Int}, Lx::Vector{T}, idx::Int, row::Int, val::T
) where {T}
    if idx > length(Li)
        newcap = max(2 * length(Li), idx + 1024)
        resize!(Li, newcap)
        resize!(Lx, newcap)
    end
    @inbounds Li[idx] = row
    @inbounds Lx[idx] = val
    return idx + 1
end

function _pivoted_sort_columns!(
    rows::Vector{Int}, vals::Vector{T}, Lp::Vector{Int}, n::Int
) where {T}
    bits = zeros(UInt64, (n + 63) >>> 6)
    dense = Vector{T}(undef, n + 1)
    nwords = length(bits)
    @inbounds for pos in 1:n
        c0 = Lp[pos]
        c1 = Lp[pos + 1] - 1
        k = c1 - c0 + 1
        k <= 1 && continue
        if k <= 8
            for i in (c0 + 1):c1
                r = rows[i]
                v = vals[i]
                j = i - 1
                while j >= c0 && rows[j] > r
                    rows[j + 1] = rows[j]
                    vals[j + 1] = vals[j]
                    j -= 1
                end
                rows[j + 1] = r
                vals[j + 1] = v
            end
            continue
        end
        sorted = true
        prev = rows[c0]
        for q in (c0 + 1):c1
            r = rows[q]
            if r < prev
                sorted = false
                break
            end
            prev = r
        end
        sorted && continue
        fill!(bits, zero(UInt64))
        for q in c0:c1
            r = rows[q]
            dense[r] = vals[q]
            idx = r - 1
            bits[(idx >>> 6) + 1] |= (one(UInt64) << (idx & 63))
        end
        out = c0
        for w in 1:nwords
            word = bits[w]
            while word != 0
                tz = trailing_zeros(word)
                r = ((w - 1) << 6) + tz + 1
                if r <= n
                    rows[out] = r
                    vals[out] = dense[r]
                    out += 1
                end
                word &= word - 1
            end
        end
    end
    return nothing
end

# Updated column `col` of the front after the already-eliminated panel columns
# 1:tcols: F[:, col] - Wp[:, 1:tcols] * conj(Lp[col, 1:tcols]).
function _pivoted_updated_col!(
    out, F, col::Int, rows_lo::Int, P::Int, Wp, Lp, tcols::Int, lrow
)
    T = eltype(F)
    if tcols == 0
        @inbounds @simd for i in rows_lo:P
            out[i] = F[i, col]
        end
        return out
    end
    if tcols <= 16
        @inbounds @simd for i in rows_lo:P
            out[i] = F[i, col]
        end
        @inbounds for t in 1:tcols
            c = conj(Lp[col, t])
            iszero(c) && continue
            @simd for i in rows_lo:P
                out[i] -= Wp[i, t] * c
            end
        end
        return out
    end
    outview = view(out, rows_lo:P)
    copyto!(outview, view(F, rows_lo:P, col))
    @inbounds for t in 1:tcols
        lrow[t] = conj(Lp[col, t])
    end
    _smul!(outview, view(Wp, rows_lo:P, 1:tcols), view(lrow, 1:tcols), -one(T), one(T))
    return out
end

# Cheap diagonal check used by `ldlt(...; method = :auto)` to route structurally
# zero-diagonal systems (e.g. unregularized KKT blocks) directly to the pivoted
# backend. Columns of `A` are sorted by row index.
function _has_zero_or_missing_diag(A::SparseMatrixCSC)
    n = A.n
    @inbounds for j in 1:n
        found = false
        for q in A.colptr[j]:(A.colptr[j + 1] - 1)
            r = A.rowval[q]
            if r == j
                iszero(A.nzval[q]) && return true
                found = true
                break
            elseif r > j
                break
            end
        end
        found || return true
    end
    return false
end

function _pivoted_tri_block!(F, Wp, Lp, P::Int, bi::Int, k::Int, bs::Int, tcols::Int)
    T = eltype(F)
    c = k + (bi - 1) * bs
    c1 = min(c + bs - 1, P)
    _smul!(
        view(F, c:c1, c:c1),
        view(Wp, c:c1, 1:tcols),
        adjoint(view(Lp, c:c1, 1:tcols)),
        -one(T),
        one(T),
    )
    if c1 < P
        _smul!(
            view(F, (c1 + 1):P, c:c1),
            view(Wp, (c1 + 1):P, 1:tcols),
            adjoint(view(Lp, c:c1, 1:tcols)),
            -one(T),
            one(T),
        )
    end
    return nothing
end

function _pivoted_tri_update!(F, Wp, Lp, k::Int, P::Int, tcols::Int, enabled::Bool=false)
    len = P - k + 1
    bs = 128
    nblk = (len + bs - 1) ÷ bs
    if enabled && nblk > 1 && len >= 256
        _parfor(1:nblk, true; min_elems=2) do bi
            return _pivoted_tri_block!(F, Wp, Lp, P, bi, k, bs, tcols)
        end
    else
        @inbounds for bi in 1:nblk
            _pivoted_tri_block!(F, Wp, Lp, P, bi, k, bs, tcols)
        end
    end
    T = eltype(F)
    @inbounds for i in k:P
        F[i, i] = real(F[i, i])
    end
    return nothing
end

function _pivoted_extend!(F, C::Vector{T}, cmap::Vector{Int}, mc::Int) where {T}
    monotone = true
    @inbounds for t in 2:mc
        if cmap[t] < cmap[t - 1]
            monotone = false
            break
        end
    end
    off = 0
    if monotone
        @inbounds for jj in 1:mc
            pj = cmap[jj]
            base = off
            for ii in jj:mc
                v = C[base + ii - jj + 1]
                iszero(v) && continue
                F[cmap[ii], pj] += v
            end
            off = base + mc - jj + 1
        end
    else
        @inbounds for jj in 1:mc
            pj = cmap[jj]
            base = off
            for ii in jj:mc
                v = C[base + ii - jj + 1]
                iszero(v) && continue
                pi = cmap[ii]
                if pi >= pj
                    F[pi, pj] += v
                else
                    F[pj, pi] += conj(v)
                end
            end
            off = base + mc - jj + 1
        end
    end
    return nothing
end

const _PIVOTED_MF_NB = 32
const _PIVOTED_PIVOT_THRESHOLD = 0.01

function _pivoted_mf_core!(
    Ap::SparseMatrixCSC{T},
    sym::SymbolicFactor,
    setup::SupernodalSetup,
    nb::Int,
    enabled::Bool,
    order_pos::Vector{Int},
    permAp::Vector{Int},
    Ddiag::Vector{T},
    Dsub::Vector{T},
    block2::BitVector,
    Lp_raw::Vector{Int},
    Li_raw::Vector{Int},
    Lx_raw::Vector{T},
    contrib::Vector{Union{Nothing,_PivotedContrib{T}}},
    posmap::Vector{Int},
    ucol::Vector{T},
    ycol::Vector{T},
    lrow::Vector{T},
    lrow2::Vector{T},
    cmapbuf::Vector{Int},
    Fbuf::Matrix{T},
    Wbuf::Matrix{T},
    Lbuf::Matrix{T},
) where {T}
    n = sym.n
    RT = typeof(real(zero(T)))
    α = convert(RT, (1 + sqrt(17.0)) / 8)
    nzv = Ap.nzval
    cp = Ap.colptr
    rv = Ap.rowval
    firstcol = setup.firstcol::Vector{Int}
    lastcol = setup.lastcol::Vector{Int}
    extrows = setup.extrows::PackedRows{Vector{Int}}
    childrensuper = setup.childrensuper::PackedRows{Vector{Int}}
    level_buckets = setup.level_buckets::PackedRows{Vector{Int}}
    next_pos = 1
    lnnz = 1
    lbptr = level_buckets.ptr
    lbdata = level_buckets.data
    csptr = childrensuper.ptr
    csdata = childrensuper.data
    erptr = extrows.ptr
    erdata = extrows.data
    # Reuse the front work buffers across every supernode so the core loop
    # does not grow Julia arrays (and trigger GC) once per front.
    maxchildren = 0
    @inbounds for j in 1:(length(csptr) - 1)
        nc = csptr[j + 1] - csptr[j]
        nc > maxchildren && (maxchildren = nc)
    end
    work_child_blocks = _PivotedContrib{T}[]
    sizehint!(work_child_blocks, maxchildren)
    work_delayed = Vector{Int}(undef, n)
    work_ext = Vector{Int}(undef, n)
    work_vars = Vector{Int}(undef, n)
    work_fullsum = falses(n)
    empty_delayed = Int[]
    @inbounds for lev in 1:length(level_buckets)
        @inbounds for jj in lbptr[lev]:(lbptr[lev + 1] - 1)
            j = lbdata[jj]
            f = firstcol[j]
            l = lastcol[j]
            child_blocks = work_child_blocks
            empty!(child_blocks)
            delayed = work_delayed
            empty!(delayed)
            for cq in csptr[j]:(csptr[j + 1] - 1)
                c = csdata[cq]
                blk = contrib[c]
                blk === nothing && continue
                push!(child_blocks, blk)
                append!(delayed, blk.delayed)
                contrib[c] = nothing
            end
            sort!(delayed)
            if length(delayed) > 1
                m = 1
                prev = delayed[1]
                @inbounds for t in 2:length(delayed)
                    v = delayed[t]
                    if v != prev
                        m += 1
                        delayed[m] = v
                        prev = v
                    end
                end
                resize!(delayed, m)
            end
            nint = l - f + 1
            nfull = nint + length(delayed)
            vars = work_vars
            resize!(vars, nfull)
            @inbounds for t in 1:nint
                vars[t] = f + t - 1
            end
            @inbounds for t in 1:length(delayed)
                vars[nint + t] = delayed[t]
            end
            ext = work_ext
            empty!(ext)
            @inbounds for v in vars
                posmap[v] = -2
            end
            @inbounds for rq in erptr[j]:(erptr[j + 1] - 1)
                r = erdata[rq]
                if posmap[r] == 0
                    posmap[r] = -1
                    push!(ext, r)
                end
            end
            for blk in child_blocks
                @inbounds for v in blk.vars
                    if posmap[v] == 0
                        posmap[v] = -1
                        push!(ext, v)
                    end
                end
            end
            sort!(ext)
            P = nfull + length(ext)
            resize!(vars, P)
            @inbounds for t in 1:length(ext)
                vars[nfull + t] = ext[t]
            end
            @inbounds for t in 1:P
                posmap[vars[t]] = t
            end

            if size(Fbuf, 1) < P
                sz = max(P, 2 * size(Fbuf, 1), 64)
                Fbuf = _bump_matrix_raw_strided!(T, sz, sz)
            end
            if size(Wbuf, 1) < P
                sz = max(P, 2 * size(Wbuf, 1), 64)
                Wbuf = _bump_matrix_raw_strided!(T, sz, nb + 2)
                Lbuf = _bump_matrix_raw_strided!(T, sz, nb + 2)
            end
            # Use Fbuf directly (Matrix) with explicit P bounds in helpers:
            # avoids a nested SubArray layer on every scalar front access while
            # preserving the strided leading dimension (`size(Fbuf, 1)`).
            F = Fbuf
            # Only the lower triangle is meaningful, but the blocked trailing
            # update (`_pivoted_tri_block!`) multiplies into full square
            # diagonal blocks, reading their upper triangle: for non-isbits
            # scalars (e.g. `BigFloat`) an unset entry is an undefined
            # reference (segfault under `@inbounds`), so zero the whole front.
            full_front = !isbitstype(T)
            @inbounds for jj in 1:P
                @simd for ii in (full_front ? 1 : jj):P
                    F[ii, jj] = zero(T)
                end
            end

            # Assemble the original matrix entries owned by this front's
            # internal (fully-summed) columns, lower triangle once.
            @inbounds for col in f:l
                pj = posmap[col]
                @inbounds for q in cp[col]:(cp[col + 1] - 1)
                    r = rv[q]
                    r < col && continue
                    pr = posmap[r]
                    pr == 0 && error("pivoted LDLᵀ: row $r missing from front")
                    v = nzv[q]
                    if pr >= pj
                        F[pr, pj] += v
                    else
                        F[pj, pr] += conj(v)
                    end
                end
                F[pj, pj] = real(F[pj, pj])
            end

            # Extend-add child contribution blocks.
            for blk in child_blocks
                cvars = blk.vars
                C = blk.C
                mc = length(cvars)
                @inbounds for t in 1:mc
                    cmapbuf[t] = posmap[cvars[t]]
                end
                _pivoted_extend!(F, C, cmapbuf, mc)
            end

            fullsum = work_fullsum
            @inbounds for t in 1:P
                fullsum[t] = false
            end
            @inbounds for t in 1:nfull
                fullsum[t] = true
            end
            cand_hi = nfull
            k = 1
            tcols = 0
            Wp = view(Wbuf, 1:P, 1:(nb + 2))
            Lp = view(Lbuf, 1:P, 1:(nb + 2))

            while k <= cand_hi
                _pivoted_updated_col!(ucol, F, k, k, P, Wp, Lp, tcols, lrow)
                a = ucol[k]
                rmax = zero(RT)
                @inbounds @simd for i in (k + 1):P
                    t = abs(ucol[i])
                    rmax = ifelse(t > rmax, t, rmax)
                end
                thr = convert(RT, _PIVOTED_PIVOT_THRESHOLD)
                # A zero pivot only for a zero column: `thr·rmax` underflows to
                # zero for a tiny (subnormal) `rmax`.
                one_by_one = abs(a) >= thr * rmax && (!iszero(a) || iszero(rmax))
                r = 0
                if !one_by_one
                    @inbounds for i in (k + 1):P
                        if abs(ucol[i]) == rmax
                            r = i
                            break
                        end
                    end
                    # No partner found: the column holds a NaN (a finite input
                    # overflowed, e.g. `inv` of a subnormal pivot). Throw
                    # rather than index with `r = 0` under `@inbounds`.
                    r == 0 && _throw_nonfinite_factor()
                    if r <= cand_hi
                        # Candidate 2×2 pivot on k and r (swap partner into k+1).
                        if r != k + 1
                            _pivoted_swap_sym!(F, k + 1, r, k, P)
                            vars[k + 1], vars[r] = vars[r], vars[k + 1]
                            fullsum[k + 1], fullsum[r] = fullsum[r], fullsum[k + 1]
                            if tcols > 0
                                @inbounds for t in 1:tcols
                                    Lp[k + 1, t], Lp[r, t] = Lp[r, t], Lp[k + 1, t]
                                    Wp[k + 1, t], Wp[r, t] = Wp[r, t], Wp[k + 1, t]
                                end
                            end
                        end
                        _pivoted_updated_col!(ucol, F, k, k, P, Wp, Lp, tcols, lrow)
                        _pivoted_updated_col!(
                            ycol, F, k + 1, k + 1, P, Wp, Lp, tcols, lrow2
                        )
                        # Bunch–Kaufman tests (with the threshold in place of α):
                        # σ is the largest off-diagonal magnitude of the partner
                        # column. Without them the 2×2 block can be (nearly)
                        # singular even though a stable 1×1 pivot exists.
                        σ = rmax
                        @inbounds for i in (k + 2):P
                            t = abs(ycol[i])
                            t > σ && (σ = t)
                        end
                        # `!iszero`: `thr·rmax²/σ` can underflow to zero.
                        if !iszero(ucol[k]) && abs(ucol[k]) >= thr * rmax * (rmax / σ)
                            one_by_one = true
                        elseif abs(ycol[k + 1]) >= thr * σ
                            # 1×1 pivot on the partner: move it to position k.
                            _pivoted_swap_sym!(F, k, k + 1, k, P)
                            vars[k], vars[k + 1] = vars[k + 1], vars[k]
                            fullsum[k], fullsum[k + 1] = fullsum[k + 1], fullsum[k]
                            if tcols > 0
                                @inbounds for t in 1:tcols
                                    Lp[k, t], Lp[k + 1, t] = Lp[k + 1, t], Lp[k, t]
                                    Wp[k, t], Wp[k + 1, t] = Wp[k + 1, t], Wp[k, t]
                                end
                            end
                            _pivoted_updated_col!(ucol, F, k, k, P, Wp, Lp, tcols, lrow)
                            one_by_one = true
                        end
                    end
                end
                if one_by_one
                    # 1×1 pivot. A Hermitian pivot is real: the right-looking
                    # update `W Lᴴ = u uᴴ / conj(a)` is exact only for a real
                    # `a`, and a rounding-level imaginary part compounds from
                    # pivot to pivot (so the 2×2 block diagonal is real too).
                    a = T(real(ucol[k]))
                    pos = next_pos
                    next_pos += 1
                    pv = vars[k]
                    order_pos[pv] = pos
                    permAp[pos] = pv
                    Ddiag[pos] = a
                    block2[pos] = false
                    Lp_raw[pos] = lnnz
                    _pivoted_reserve_l!(Li_raw, Lx_raw, lnnz + (P - k + 1))
                    Li_raw[lnnz] = pv
                    Lx_raw[lnnz] = one(T)
                    lnnz += 1
                    tnew = tcols + 1
                    Lp[k, tnew] = one(T)
                    Wp[k, tnew] = a
                    if !iszero(a)
                        dinv = inv(a)
                        # A subnormal pivot has no finite reciprocal: divide
                        # (the pivoted multipliers are bounded).
                        divide = !isfinite(dinv)
                        @inbounds for i in (k + 1):P
                            u = ucol[i]
                            lv = divide ? u / a : u * dinv
                            Lp[i, tnew] = lv
                            Wp[i, tnew] = u
                            if !iszero(lv)
                                Li_raw[lnnz] = vars[i]
                                Lx_raw[lnnz] = lv
                                lnnz += 1
                            end
                        end
                    else
                        @inbounds for i in (k + 1):P
                            Lp[i, tnew] = zero(T)
                            Wp[i, tnew] = zero(T)
                        end
                    end
                    tcols += 1
                    k += 1
                else
                    if r <= cand_hi
                        # 2×2 pivot on k and the partner (already at k+1, with
                        # ucol/ycol holding the updated columns)
                        a = T(real(ucol[k]))
                        b = ucol[k + 1]
                        c = T(real(ycol[k + 1]))
                        # Scaled, overflow-safe block inverse (`_bk2_scaled`).
                        s2, a_s, b_s, c_s, dets = _bk2_scaled(a, b, c)
                        iszero(dets) && throw(SingularException(next_pos))
                        w2 = _bk2_detinv(s2, dets)
                        pos = next_pos
                        next_pos += 2
                        v1 = vars[k]
                        v2 = vars[k + 1]
                        order_pos[v1] = pos
                        order_pos[v2] = pos + 1
                        permAp[pos] = v1
                        permAp[pos + 1] = v2
                        Ddiag[pos] = a
                        Ddiag[pos + 1] = c
                        Dsub[pos] = b
                        block2[pos] = true
                        t1 = tcols + 1
                        t2 = tcols + 2
                        Lp[k, t1] = one(T)
                        Lp[k + 1, t1] = zero(T)
                        Lp[k, t2] = zero(T)
                        Lp[k + 1, t2] = one(T)
                        Wp[k, t1] = a
                        Wp[k, t2] = conj(b)
                        Wp[k + 1, t1] = b
                        Wp[k + 1, t2] = c
                        @inbounds for i in (k + 2):P
                            xi = ucol[i]
                            yi = ycol[i]
                            l1, l2 = _bk2_mult(xi, yi, s2, a_s, b_s, c_s, dets, w2)
                            Lp[i, t1] = l1
                            Lp[i, t2] = l2
                            Wp[i, t1] = l1 * a + l2 * b
                            Wp[i, t2] = l1 * conj(b) + l2 * c
                        end
                        Lp_raw[pos] = lnnz
                        _pivoted_reserve_l!(Li_raw, Lx_raw, lnnz + 2 * (P - k))
                        Li_raw[lnnz] = v1
                        Lx_raw[lnnz] = one(T)
                        lnnz += 1
                        @inbounds for i in (k + 2):P
                            l1 = Lp[i, t1]
                            if !iszero(l1)
                                Li_raw[lnnz] = vars[i]
                                Lx_raw[lnnz] = l1
                                lnnz += 1
                            end
                        end
                        Lp_raw[pos + 1] = lnnz
                        Li_raw[lnnz] = v2
                        Lx_raw[lnnz] = one(T)
                        lnnz += 1
                        @inbounds for i in (k + 2):P
                            l2 = Lp[i, t2]
                            if !iszero(l2)
                                Li_raw[lnnz] = vars[i]
                                Lx_raw[lnnz] = l2
                                lnnz += 1
                            end
                        end
                        tcols += 2
                        k += 2
                    else
                        # Partner is not fully summed: delay this column.
                        if k < cand_hi
                            _pivoted_swap_sym!(F, k, cand_hi, k, P)
                            vars[k], vars[cand_hi] = vars[cand_hi], vars[k]
                            fullsum[k], fullsum[cand_hi] = fullsum[cand_hi], fullsum[k]
                            if tcols > 0
                                @inbounds for t in 1:tcols
                                    Lp[k, t], Lp[cand_hi, t] = Lp[cand_hi, t], Lp[k, t]
                                    Wp[k, t], Wp[cand_hi, t] = Wp[cand_hi, t], Wp[k, t]
                                end
                            end
                        end
                        cand_hi -= 1
                        continue
                    end
                end

                if tcols >= nb || k > cand_hi
                    if tcols > 0 && k <= P
                        _pivoted_tri_update!(F, Wp, Lp, k, P, tcols, enabled)
                    end
                    tcols = 0
                end
            end
            if tcols > 0 && k <= P
                _pivoted_tri_update!(F, Wp, Lp, k, P, tcols, enabled)
            end

            if k <= P
                mC = P - k + 1
                active = _bump_vector_raw_strided!(Int, mC)
                @inbounds for t in 1:mC
                    active[t] = vars[k + t - 1]
                end
                C = _bump_vector_raw_strided!(T, (mC * (mC + 1)) ÷ 2)
                out = 0
                @inbounds for jj in 1:mC
                    base = out
                    @simd for ii in jj:mC
                        C[base + ii - jj + 1] = F[k + ii - 1, k + jj - 1]
                    end
                    out = base + mC - jj + 1
                end
                ndelayed = 0
                @inbounds for t in k:P
                    fullsum[t] && (ndelayed += 1)
                end
                if ndelayed == 0
                    delayed_out = empty_delayed
                else
                    delayed_out = _bump_vector_raw_strided!(Int, ndelayed)
                    dout = 0
                    @inbounds for t in k:P
                        if fullsum[t]
                            dout += 1
                            delayed_out[dout] = vars[t]
                        end
                    end
                end
                contrib[j] = _PivotedContrib{T}(active, C, delayed_out)
            else
                contrib[j] = nothing
            end
            @inbounds for v in vars
                posmap[v] = 0
            end
        end
    end
    resize!(Li_raw, lnnz - 1)
    resize!(Lx_raw, lnnz - 1)
    Lp_raw[n + 1] = lnnz
    return next_pos
end

function bunch_kaufman_supernodal_ldlt(
    Ap::SparseMatrixCSC{T},
    sym::SymbolicFactor,
    p::Vector{Int},
    blas::Symbol=:auto;
    parallel::Bool=false,
) where {T}
    n = sym.n
    nb = _PIVOTED_MF_NB
    setup = children_setup(sym)
    ns = length(setup.firstcol)

    order_pos = zeros(Int, n)
    permAp = zeros(Int, n)
    Ddiag = zeros(T, n)
    Dsub = zeros(T, n)
    block2 = falses(n)
    Lp_raw = Vector{Int}(undef, n + 1)
    # Initial L-buffer capacity: 1.75× the unpivoted symbolic fill leaves room
    # for pivoting fill growth while avoiding the large retained capacity of a
    # 2.5× reservation; _pivoted_push_l! still grows geometrically if needed.
    lcap = max(8n, 8length(Ap.nzval), (7 * length(sym.Li)) ÷ 4)
    Li_raw = Vector{Int}(undef, lcap)
    Lx_raw = Vector{T}(undef, lcap)
    contrib = Vector{Union{Nothing,_PivotedContrib{T}}}(nothing, ns)
    posmap = zeros(Int, n)
    ucol = Vector{T}(undef, n)
    ycol = Vector{T}(undef, n)
    lrow = Vector{T}(undef, nb + 2)
    lrow2 = Vector{T}(undef, nb + 2)
    cmapbuf = Vector{Int}(undef, n)
    Fbuf = Matrix{T}(undef, 0, 0)
    Wbuf = Matrix{T}(undef, 0, nb + 2)
    Lbuf = Matrix{T}(undef, 0, nb + 2)

    next_pos = _with_blas(
        () -> _pivoted_mf_core!(
            Ap,
            sym,
            setup,
            nb,
            parallel,
            order_pos,
            permAp,
            Ddiag,
            Dsub,
            block2,
            Lp_raw,
            Li_raw,
            Lx_raw,
            contrib,
            posmap,
            ucol,
            ycol,
            lrow,
            lrow2,
            cmapbuf,
            Fbuf,
            Wbuf,
            Lbuf,
        ),
        _super_blas_single(blas),
    )

    _release_bump_buffer!()
    @assert next_pos == n + 1 "pivoted LDLᵀ: eliminated $(next_pos - 1) of $n columns"
    @inbounds for pos in 1:n
        c0 = Lp_raw[pos]
        c1 = Lp_raw[pos + 1] - 1
        for q in c0:c1
            Li_raw[q] = order_pos[Li_raw[q]]
        end
    end
    _pivoted_sort_columns!(Li_raw, Lx_raw, Lp_raw, n)
    L = _csc_sort_rows!(n, n, Lp_raw, Li_raw, Lx_raw)
    full_p = p[permAp]
    ip = invperm(full_p)
    inert = _bk_inertia(Ddiag, Dsub, block2, n)
    return LdltBunchKaufmanFactor{T}(L, Ddiag, Dsub, block2, full_p, ip, inert)
end
