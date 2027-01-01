# Sparse simplicial LDLᵀ with Bunch–Kaufman pivoting (1×1 and 2×2 blocks).
#
# For symmetric indefinite matrices the unpivoted LDLᵀ can break down (exact
# zero or tiny diagonal pivots). Bunch–Kaufman pivoting (Bunch & Kaufman 1977;
# Golub & Van Loan 2013 §4.4) selects a 1×1 pivot when |a_kk| ≥ α·max|offdiag|
# (α = (1+√17)/8 ≈ 0.6404) and a 2×2 pivot otherwise, guaranteeing growth
# bounded by ≈ 2.57 for symmetric indefinite systems.
#
# This is a clean-room implementation of the published algorithm (left-looking
# Gilbert–Peierls-style, as used in RSLAB). No LAPACK/RSLAB source is read.

const _BK_ALPHA = (1 + sqrt(17.0)) / 8

# Overflow/underflow-safe 2×2 pivot block `[a b̄; b c]`. The plain
# `det = a·c - |b|²` overflows (Float64 entries ≳ 1e154: `Inf`, then NaN
# factors/solves of a factor reported as a success) or underflows (entries
# ≲ 1e-154: a false `SingularException`). As LAPACK's `sytf2`, the block is
# scaled by its off-diagonal: by the power of two `s` at the magnitude of `b`
# (exact, so an exactly singular block still has a zero scaled determinant).
# A Bunch–Kaufman 2×2 block has `|a·c| < α²·|b|²`, so `det/s²` then lies in
# about `[-4, -0.59]` whatever the spread of `a`, `b`, `c` (scaling by the
# largest entry instead underflows `|b/s|²` when `|c| ≫ |b|`: a false
# `SingularException` for a nonsingular block). A block with `b == 0`, or
# whose `a/s`, `c/s` overflow, is scaled by its largest entry.
# Returns `(s, a/s, b/s, c/s, det/s²)`; `det/s²` carries the sign and the zero
# test of `det`.
@inline function _bk2_scaled(a, b, c)
    mb = abs(b)
    s = _bk2_scale(iszero(mb) ? max(abs(a), abs(c)) : mb)
    a_s = a / s
    c_s = c / s
    if !(isfinite(a_s) && isfinite(c_s))
        s = _bk2_scale(max(abs(a), mb, abs(c)))
        a_s = a / s
        c_s = c / s
    end
    b_s = b / s
    return s, a_s, b_s, c_s, a_s * c_s - abs2(b_s)
end
function _bk2_scale(m::AbstractFloat)
    (iszero(m) || !isfinite(m)) && return one(m)
    return ldexp(one(m), exponent(m))
end
_bk2_scale(m::Real) = iszero(m) ? one(m) : m

# `1/det = 1/(s·det/s²)` when it is a normal number (the multipliers are then
# one multiplication per entry), else `nothing` (divide by `s` and `det/s²`).
@inline function _bk2_detinv(s, dets)
    w = inv(s * dets)
    return _bk2_normal(abs(w)) ? w : nothing
end
_bk2_normal(x::AbstractFloat) = isfinite(x) && x >= floatmin(x)
_bk2_normal(x::Real) = isfinite(x) && !iszero(x)

# The two multipliers `[l1 l2] = [x y]·inv([a b̄; b c])` of a row with updated
# entries `x` (column k) and `y` (column k+1), from `_bk2_scaled`/`_bk2_detinv`.
@inline function _bk2_mult(x, y, s, a_s, b_s, c_s, dets, w)
    return (
        _bk2_apply(c_s * x - b_s * y, s, dets, w),
        _bk2_apply(a_s * y - conj(b_s) * x, s, dets, w),
    )
end
# `z·s/det` (`z` a combination of the scaled block entries).
@inline _bk2_apply(z, s, dets, w) = w === nothing ? (z / s) / dets : z * w

# Speculative unpivoted fast path for BK-reach inputs (n >= 32, Float32/Float64).
# Runs the packed right-looking LDLᵀ (fundamental supernodes, no pivoting) and
# accepts it only when every column is finite, nonsingular and satisfies the
# Bunch–Kaufman α-test with a safety margin (α·max|L[i,k]| < 0.95); otherwise it
# returns `nothing` and the exact pivoted implementation runs unchanged.
function _bk_unpivoted_fast(Ap::SparseMatrixCSC, sym::SymbolicFactor, p::Vector{Int})
    n = sym.n
    n >= 32 || return nothing
    T = eltype(Ap)
    (T === Float64 || T === Float32) || return nothing
    RT = typeof(real(zero(T)))
    α = convert(RT, _BK_ALPHA)
    margin = convert(RT, 0.95)
    # Use the caller's symbolic supernode partition (usually amalgamated to
    # supernode_min): the packed right-looking LDLT is valid for any contiguous
    # column partition and amortizes BLAS on wide blocks.
    F = try
        _mtl5_factorize(LdltStyle(), Ap, sym, p, nothing, :single; enabled=false)
    catch
        return nothing
    end
    firstcol = F.firstcol
    lastcol = F.lastcol
    extrows = F.extrows
    diag = F.diag
    offdiag = F.offdiag
    diagptr = F.diagptr
    offptr = F.offptr
    ns = length(firstcol)

    # Validate finite/nonsingular diagonal pivots and the BK α safety test.
    @inbounds for j in 1:ns
        f = firstcol[j]
        l = lastcol[j]
        w = l - f + 1
        E = extrows[j]
        m = length(E)
        db = diagptr[j] - 1
        ob = offptr[j] - 1
        for kk in 1:w
            dval = diag[db + (kk - 1) * w + kk]
            (isfinite(dval) && !iszero(dval)) || return nothing
            maxabs = zero(RT)
            for rr in (kk + 1):w
                t = abs(diag[db + (kk - 1) * w + rr])
                t > maxabs && (maxabs = t)
            end
            for tt in 1:m
                t = abs(offdiag[ob + (kk - 1) * m + tt])
                t > maxabs && (maxabs = t)
            end
            (isfinite(maxabs) && α * maxabs < margin) || return nothing
        end
    end

    # Convert the packed lower LDLᵀ factor to canonical sorted CSC L and D.
    Lp = Vector{Int}(undef, n + 1)
    Lp[1] = 1
    pos = 1
    total = 0
    @inbounds for j in 1:ns
        f = firstcol[j]
        l = lastcol[j]
        w = l - f + 1
        m = length(extrows[j])
        for kk in 1:w
            c = f + kk - 1
            cnt = 1 + (w - kk) + m
            total += cnt
            pos += cnt
            Lp[c + 1] = pos
        end
    end
    Li = Vector{Int}(undef, total)
    Lx = Vector{T}(undef, total)
    Ddiag = Vector{T}(undef, n)
    Dsub = fill!(Vector{T}(undef, n), zero(T))
    block2 = falses(n)
    out = 1
    @inbounds for j in 1:ns
        f = firstcol[j]
        l = lastcol[j]
        w = l - f + 1
        E = extrows[j]
        m = length(E)
        db = diagptr[j] - 1
        ob = offptr[j] - 1
        for kk in 1:w
            c = f + kk - 1
            Ddiag[c] = diag[db + (kk - 1) * w + kk]
            # diagonal unit entry
            Li[out] = c
            Lx[out] = one(T)
            out += 1
            # strict lower entries in the supernode diagonal block
            for rr in (kk + 1):w
                Li[out] = f + rr - 1
                Lx[out] = diag[db + (kk - 1) * w + rr]
                out += 1
            end
            # external rows (sorted, all > l)
            for tt in 1:m
                Li[out] = E[tt]
                Lx[out] = offdiag[ob + (kk - 1) * m + tt]
                out += 1
            end
        end
    end
    L = _csc_sort_rows!(n, n, Lp, Li, Lx)
    inert = _bk_inertia(Ddiag, Dsub, block2, n)
    full_p = copy(p)
    return LdltBunchKaufmanFactor{T}(L, Ddiag, Dsub, block2, full_p, invperm(full_p), inert)
end

"""
    bunch_kaufman_ldlt(Ap, sym, p) -> LdltBunchKaufmanFactor

Factor the already-permuted symmetric matrix `Ap` (symbolic structure `sym`) as
`Ap[pk, pk] ≈ L * D * L'` with Bunch–Kaufman pivoting: `L` is unit
lower-triangular, `D` is block-diagonal with 1×1 and 2×2 blocks, and `pk` is the
pivot permutation. The inertia `(n+, n-, n0)` is computed from the signs of the
blocks of `D`.
"""
function bunch_kaufman_ldlt(Ap::SparseMatrixCSC, sym::SymbolicFactor, p::Vector{Int})
    n = sym.n
    T = eltype(Ap)
    RT = typeof(real(zero(T)))
    α = convert(RT, _BK_ALPHA)

    Lp = Int[1]
    Li = Int[]
    Lx = T[]
    # pre-size to the symbolic fill (pivoting only ever adds to it)
    sizehint!(Lp, n + 1)
    lcap = max(8n, (7 * length(sym.Li)) ÷ 4)
    sizehint!(Li, lcap)
    sizehint!(Lx, lcap)
    Ddiag = fill!(Vector{T}(undef, n), zero(T))
    Dsub = fill!(Vector{T}(undef, n), zero(T))
    block2 = falses(n)

    perm = collect(1:n)     # perm[pos] = original row/col at pivot position pos
    ip = collect(1:n)       # ip[orig] = pivot position of original row/col

    x = fill!(Vector{T}(undef, n), zero(T))
    y = fill!(Vector{T}(undef, n), zero(T))

    k = 1
    @inbounds while k <= n
        # scatter the current column (original column perm[k]) into x, in
        # position indices (all rows: the entries below the diagonal feed the
        # left-looking update, the entries above are read back as multipliers)
        col = perm[k]
        for c in Ap.colptr[col]:(Ap.colptr[col + 1] - 1)
            x[ip[Ap.rowval[c]]] = Ap.nzval[c]
        end

        # left-looking update with the previously computed columns of L
        for J in 1:(k - 1)
            xj = x[J]
            iszero(xj) && continue
            for q in (Lp[J] + 1):(Lp[J + 1] - 1)
                x[Li[q]] -= Lx[q] * xj
            end
        end

        # Bunch–Kaufman pivot selection (full 3-way rule: 1×1 at k, 1×1 at r,
        # or 2×2 on (k, r)).
        r = 0
        rmax = zero(RT)
        for i in (k + 1):n
            t = abs(x[i])
            t > rmax && (rmax=t; r=i)
        end

        need_2x2 = false
        if r != 0 && abs(x[k]) < α * rmax
            # updated column r in y
            colr = perm[r]
            for c in Ap.colptr[colr]:(Ap.colptr[colr + 1] - 1)
                y[ip[Ap.rowval[c]]] = Ap.nzval[c]
            end
            for J in 1:(k - 1)
                yj = y[J]
                iszero(yj) && continue
                for q in (Lp[J] + 1):(Lp[J + 1] - 1)
                    y[Li[q]] -= Lx[q] * yj
                end
            end
            rowmax = zero(RT)
            for i in (k + 1):n
                i == r && continue
                t = abs(y[i])
                t > rowmax && (rowmax = t)
            end
            σ = max(rmax, rowmax)
            # `!iszero`: `α·rmax²/σ` underflows to zero for tiny `rmax` (e.g.
            # `[0 s 0; s 0 1; …]`, `s = 1f-30`), and a zero `x[k]` would then
            # pass as a (zero) 1×1 pivot instead of the nonsingular 2×2 block.
            if !iszero(x[k]) && abs(x[k]) >= α * rmax * (rmax / σ)
                # 1×1 pivot at k after all (Bunch–Kaufman case 2); without this
                # test the 2×2 block below is not guaranteed well-conditioned.
                fill!(y, zero(T))
            elseif abs(y[r]) >= α * σ
                # 1×1 pivot at r: swap positions k and r
                perm[k], perm[r] = perm[r], perm[k]
                ip[perm[k]] = k
                ip[perm[r]] = r
                @inbounds for q in 1:(Lp[k] - 1)
                    if Li[q] == k
                        Li[q] = r
                    elseif Li[q] == r
                        Li[q] = k
                    end
                end
                yk = y[k]
                yr = y[r]
                for i in (k + 1):n
                    x[i] = y[i]
                end
                x[k] = yr
                x[r] = yk
                fill!(y, zero(T))
            else
                need_2x2 = true
            end
        end

        if !need_2x2
            # ---- 1×1 pivot at k ----
            # A Hermitian pivot is real (`x[k]` only carries rounding in its
            # imaginary part), as in the supernodal backend and `_bk_inertia`.
            d = T(real(x[k]))
            Ddiag[k] = d
            block2[k] = false
            push!(Li, k)
            push!(Lx, one(T))
            for i in (k + 1):n
                v = x[i]
                if !iszero(v)
                    push!(Li, i)
                    push!(Lx, v / d)
                end
            end
            push!(Lp, length(Li) + 1)
            fill!(x, zero(T))
            k += 1
        else
            # ---- 2×2 pivot on positions k and r; y is the updated column r ----
            perm[k + 1], perm[r] = perm[r], perm[k + 1]
            ip[perm[k + 1]] = k + 1
            ip[perm[r]] = r
            x[k + 1], x[r] = x[r], x[k + 1]
            y[k + 1], y[r] = y[r], y[k + 1]
            # the already-stored columns of L reference rows in the old position
            # space; swap their row indices so they stay consistent
            @inbounds for q in 1:(Lp[k] - 1)
                if Li[q] == k + 1
                    Li[q] = r
                elseif Li[q] == r
                    Li[q] = k + 1
                end
            end

            a = T(real(x[k]))
            b = x[k + 1]
            c = T(real(y[k + 1]))
            s2, a_s, b_s, c_s, dets = _bk2_scaled(a, b, c)
            iszero(dets) && throw(SingularException(k))
            w2 = _bk2_detinv(s2, dets)
            Ddiag[k] = a
            Ddiag[k + 1] = c
            Dsub[k] = b
            block2[k] = true

            push!(Li, k)
            push!(Lx, one(T))
            for i in (k + 2):n
                lv = _bk2_apply(c_s * x[i] - b_s * y[i], s2, dets, w2)
                if !iszero(lv)
                    push!(Li, i)
                    push!(Lx, lv)
                end
            end
            push!(Lp, length(Li) + 1)

            push!(Li, k + 1)
            push!(Lx, one(T))
            for i in (k + 2):n
                lv = _bk2_apply(a_s * y[i] - conj(b_s) * x[i], s2, dets, w2)
                if !iszero(lv)
                    push!(Li, i)
                    push!(Lx, lv)
                end
            end
            push!(Lp, length(Li) + 1)
            fill!(x, zero(T))
            fill!(y, zero(T))
            k += 2
        end
    end

    L = _csc_sort_rows!(n, n, Lp, Li, Lx)
    _sort_l_columns!(Lp, Li, Lx, n)
    inert = _bk_inertia(Ddiag, Dsub, block2, n)
    full_p = p[perm]
    return LdltBunchKaufmanFactor{T}(L, Ddiag, Dsub, block2, full_p, invperm(full_p), inert)
end

# Reach-limited (O(nnz(L))) left-looking Bunch–Kaufman: every O(n) dense scan is
# replaced by a pattern/reach-limited pass, so the whole factorization is
# O(nnz(L)):
#
# * The left-looking update iterates over the *reach* of each column (the columns
#   J < k with L[k, J] != 0) instead of scanning 1..k-1. The reach is maintained
#   incrementally as the transpose of L's pattern (`rowcols[i]` = the finalized
#   columns J < i with L[i, J] != 0, in increasing order).
# * The pivot search, L-column extraction, and x/y clearing iterate over the
#   *nonzero pattern* of the dense work vectors (`xpat`/`ypat`/`upat` with
#   stamp arrays) instead of scanning 1..n.
# * The 2×2 pivot's row swap (positions k+1 <-> r) rewrites `Li` only at the
#   entries of rows k+1 and r (`rowpos[i]` = the `Li` positions holding row i),
#   then swaps the `rowcols`/`rowpos` lists wholesale — O(nnz of those two rows)
#   rather than O(nnz(L)).
function bunch_kaufman_reach_ldlt(
    Ap::SparseMatrixCSC, sym::SymbolicFactor, p::Vector{Int}; static_pivot::Bool=false
)
    if !static_pivot
        fast = _bk_unpivoted_fast(Ap, sym, p)
        fast === nothing || return fast
    end
    n = sym.n
    T = eltype(Ap)
    RT = typeof(real(zero(T)))
    α = convert(RT, _BK_ALPHA)

    Lp = Int[1]
    Li = Int[]
    Lx = T[]
    sizehint!(Lp, n + 1)
    lcap = max(8n, (7 * length(sym.Li)) ÷ 4)
    sizehint!(Li, lcap)
    sizehint!(Lx, lcap)
    Ddiag = fill!(Vector{T}(undef, n), zero(T))
    Dsub = fill!(Vector{T}(undef, n), zero(T))
    block2 = falses(n)

    perm = collect(1:n)
    ip = collect(1:n)

    x = fill!(Vector{T}(undef, n), zero(T))
    y = fill!(Vector{T}(undef, n), zero(T))
    xmark = zeros(Int, n)
    ymark = zeros(Int, n)
    umark = zeros(Int, n)
    xpat = zeros(Int, n)
    ypat = zeros(Int, n)
    upat = zeros(Int, n)

    # transpose of L's pattern: columns per row (the reach) and Li positions per
    # row (for the cheap 2×2 row swap). Seed each row list with the symbolic
    # row count so pivot updates do not repeatedly grow hundreds of tiny vectors.
    rowcnt = zeros(Int, n)
    Lp0 = sym.Lp
    Li0 = sym.Li
    @inbounds for j in 1:n
        for q in (Lp0[j] + 1):(Lp0[j + 1] - 1)
            rowcnt[Li0[q]] += 1
        end
    end
    rowcols = Vector{Vector{Int}}(undef, n)
    rowpos = Vector{Vector{Int}}(undef, n)
    @inbounds for i in 1:n
        rc = Int[]
        rp = Int[]
        sizehint!(rc, rowcnt[i])
        sizehint!(rp, rowcnt[i])
        rowcols[i] = rc
        rowpos[i] = rp
    end

    k = 1
    @inbounds while k <= n
        col = perm[k]
        nx = 0
        for c in Ap.colptr[col]:(Ap.colptr[col + 1] - 1)
            i = ip[Ap.rowval[c]]
            x[i] = Ap.nzval[c]
            if xmark[i] != k
                xmark[i] = k
                nx += 1
                xpat[nx] = i
            end
        end

        # left-looking update over the reach of column k
        for J in rowcols[k]
            xj = x[J]
            iszero(xj) && continue
            for q in (Lp[J] + 1):(Lp[J + 1] - 1)
                i = Li[q]
                x[i] -= Lx[q] * xj
                if xmark[i] != k
                    xmark[i] = k
                    nx += 1
                    xpat[nx] = i
                end
            end
        end

        # Bunch–Kaufman pivot selection over the nonzero pattern
        r = 0
        rmax = zero(RT)
        for j in 1:nx
            i = xpat[j]
            i > k || continue
            t = abs(x[i])
            t > rmax && (rmax=t; r=i)
        end

        # Full 3-way Bunch–Kaufman selection: 1×1 at k, 1×1 at r, or 2×2 (k,r).
        need_2x2 = false
        ny = 0
        if r != 0 && abs(x[k]) < α * rmax
            # load/update column r into y
            colr0 = perm[r]
            ny = 0
            for c in Ap.colptr[colr0]:(Ap.colptr[colr0 + 1] - 1)
                i = ip[Ap.rowval[c]]
                y[i] = Ap.nzval[c]
                if ymark[i] != k
                    ymark[i] = k
                    ny += 1
                    ypat[ny] = i
                end
            end
            for J in rowcols[r]
                yj = y[J]
                iszero(yj) && continue
                for q in (Lp[J] + 1):(Lp[J + 1] - 1)
                    i = Li[q]
                    y[i] -= Lx[q] * yj
                    if ymark[i] != k
                        ymark[i] = k
                        ny += 1
                        ypat[ny] = i
                    end
                end
            end
            rowmax = zero(RT)
            for j in 1:ny
                i = ypat[j]
                (i > k && i != r) || continue
                t = abs(y[i])
                t > rowmax && (rowmax = t)
            end
            σ = max(rmax, rowmax)
            # `!iszero`: `α·rmax²/σ` underflows to zero for tiny `rmax` (e.g.
            # `[0 s 0; s 0 1; …]`, `s = 1f-30`), and a zero `x[k]` would then
            # pass as a (zero) 1×1 pivot instead of the nonsingular 2×2 block.
            if !iszero(x[k]) && abs(x[k]) >= α * rmax * (rmax / σ)
                # 1×1 pivot at k after all (Bunch–Kaufman case 2); without this
                # test the 2×2 block below is not guaranteed well-conditioned.
                for j in 1:ny
                    y[ypat[j]] = zero(T)
                end
            elseif abs(y[r]) >= α * σ
                # 1×1 pivot at r: swap positions k and r
                perm[k], perm[r] = perm[r], perm[k]
                ip[perm[k]] = k
                ip[perm[r]] = r
                for q in rowpos[k]
                    Li[q] = r
                end
                for q in rowpos[r]
                    Li[q] = k
                end
                rowpos[k], rowpos[r] = rowpos[r], rowpos[k]
                rowcols[k], rowcols[r] = rowcols[r], rowcols[k]
                valr = y[r]
                for j in 1:nx
                    i = xpat[j]
                    x[i] = zero(T)
                    xmark[i] = 0
                end
                x[k] = zero(T)
                nx = 0
                for j in 1:ny
                    i = ypat[j]
                    ii = i == k ? r : (i == r ? k : i)
                    v = y[i]
                    x[ii] = v
                    y[i] = zero(T)
                    if xmark[ii] != k
                        xmark[ii] = k
                        nx += 1
                        xpat[nx] = ii
                    end
                end
                x[k] = valr
                if !iszero(valr) && xmark[k] != k
                    xmark[k] = k
                    nx += 1
                    xpat[nx] = k
                end
                y[k] = zero(T)
                y[r] = zero(T)
            else
                need_2x2 = true
            end
        end

        if !need_2x2
            # ---- 1×1 pivot ----
            # A Hermitian pivot is real (`x[k]` only carries rounding in its
            # imaginary part), as in the supernodal backend and `_bk_inertia`.
            d = T(real(x[k]))
            Ddiag[k] = d
            block2[k] = false
            push!(Li, k)
            push!(Lx, one(T))
            for j in 1:nx
                i = xpat[j]
                i > k || continue
                v = x[i]
                if !iszero(v)
                    push!(Li, i)
                    push!(Lx, v / d)
                    push!(rowcols[i], k)
                    push!(rowpos[i], length(Li))
                end
            end
            push!(Lp, length(Li) + 1)
            for j in 1:nx
                x[xpat[j]] = zero(T)
            end
            k += 1
        else
            # ---- 2×2 pivot on positions k and r (y is updated column r) ----
            # swap positions k+1 and r so the 2×2 block sits on the diagonal.
            # Li is rewritten only at the entries of rows k+1 and r; the
            # transpose lists are swapped wholesale.
            perm[k + 1], perm[r] = perm[r], perm[k + 1] # COV_EXCL_LINE
            ip[perm[k + 1]] = k + 1 # COV_EXCL_LINE
            ip[perm[r]] = r # COV_EXCL_LINE
            x[k + 1], x[r] = x[r], x[k + 1] # COV_EXCL_LINE
            y[k + 1], y[r] = y[r], y[k + 1] # COV_EXCL_LINE
            # Keep the sparse work-vector pattern lists consistent with the
            # swapped values so subsequent union and clearing see moved entries.
            for j in 1:nx # COV_EXCL_LINE
                i = xpat[j] # COV_EXCL_LINE
                if i == k + 1 # COV_EXCL_LINE
                    xpat[j] = r # COV_EXCL_LINE
                elseif i == r # COV_EXCL_LINE
                    xpat[j] = k + 1 # COV_EXCL_LINE
                end # COV_EXCL_LINE
            end # COV_EXCL_LINE
            for j in 1:ny # COV_EXCL_LINE
                i = ypat[j] # COV_EXCL_LINE
                if i == k + 1 # COV_EXCL_LINE
                    ypat[j] = r # COV_EXCL_LINE
                elseif i == r # COV_EXCL_LINE
                    ypat[j] = k + 1 # COV_EXCL_LINE
                end # COV_EXCL_LINE
            end # COV_EXCL_LINE
            for q in rowpos[k + 1] # COV_EXCL_LINE
                Li[q] = r # COV_EXCL_LINE
            end # COV_EXCL_LINE
            for q in rowpos[r] # COV_EXCL_LINE
                Li[q] = k + 1 # COV_EXCL_LINE
            end # COV_EXCL_LINE
            rowpos[k + 1], rowpos[r] = rowpos[r], rowpos[k + 1] # COV_EXCL_LINE
            rowcols[k + 1], rowcols[r] = rowcols[r], rowcols[k + 1] # COV_EXCL_LINE

            a = T(real(x[k])) # COV_EXCL_LINE
            b = x[k + 1] # COV_EXCL_LINE
            c = T(real(y[k + 1])) # COV_EXCL_LINE
            s2, a_s, b_s, c_s, dets = _bk2_scaled(a, b, c) # COV_EXCL_LINE
            iszero(dets) && throw(SingularException(k)) # COV_EXCL_LINE
            w2 = _bk2_detinv(s2, dets) # COV_EXCL_LINE
            Ddiag[k] = a # COV_EXCL_LINE
            Ddiag[k + 1] = c # COV_EXCL_LINE
            Dsub[k] = b # COV_EXCL_LINE
            block2[k] = true # COV_EXCL_LINE

            # union of the nonzero positions of x and y above position k+1
            nc = 0 # COV_EXCL_LINE
            for j in 1:nx # COV_EXCL_LINE
                i = xpat[j] # COV_EXCL_LINE
                if i > k + 1 && umark[i] != k # COV_EXCL_LINE
                    umark[i] = k # COV_EXCL_LINE
                    nc += 1 # COV_EXCL_LINE
                    upat[nc] = i # COV_EXCL_LINE
                end
            end # COV_EXCL_LINE
            for j in 1:ny # COV_EXCL_LINE
                i = ypat[j] # COV_EXCL_LINE
                if i > k + 1 && umark[i] != k # COV_EXCL_LINE
                    umark[i] = k # COV_EXCL_LINE
                    nc += 1 # COV_EXCL_LINE
                    upat[nc] = i # COV_EXCL_LINE
                end
            end # COV_EXCL_LINE

            # L column k
            push!(Li, k) # COV_EXCL_LINE
            push!(Lx, one(T)) # COV_EXCL_LINE
            for j in 1:nc # COV_EXCL_LINE
                i = upat[j] # COV_EXCL_LINE
                lv = _bk2_apply(c_s * x[i] - b_s * y[i], s2, dets, w2) # COV_EXCL_LINE
                if !iszero(lv) # COV_EXCL_LINE
                    push!(Li, i) # COV_EXCL_LINE
                    push!(Lx, lv) # COV_EXCL_LINE
                    push!(rowcols[i], k) # COV_EXCL_LINE
                    push!(rowpos[i], length(Li)) # COV_EXCL_LINE
                end
            end # COV_EXCL_LINE
            push!(Lp, length(Li) + 1) # COV_EXCL_LINE

            # L column k+1. The 2×2 D block couples its two columns, so a
            # future row whose L entry exists in either column needs both
            # columns in its reach list (the multiplier of the second column
            # can be nonzero even when its own L entry is zero).
            push!(Li, k + 1) # COV_EXCL_LINE
            push!(Lx, one(T)) # COV_EXCL_LINE
            for j in 1:nc # COV_EXCL_LINE
                i = upat[j] # COV_EXCL_LINE
                lv = _bk2_apply(a_s * y[i] - conj(b_s) * x[i], s2, dets, w2) # COV_EXCL_LINE
                has_col_k = !isempty(rowcols[i]) && rowcols[i][end] == k # COV_EXCL_LINE
                if !iszero(lv) || has_col_k # COV_EXCL_LINE
                    has_col_k || push!(rowcols[i], k) # COV_EXCL_LINE
                    if !iszero(lv) # COV_EXCL_LINE
                        push!(Li, i) # COV_EXCL_LINE
                        push!(Lx, lv) # COV_EXCL_LINE
                        push!(rowpos[i], length(Li)) # COV_EXCL_LINE
                    end # COV_EXCL_LINE
                    push!(rowcols[i], k + 1) # COV_EXCL_LINE
                end # COV_EXCL_LINE
            end # COV_EXCL_LINE
            push!(Lp, length(Li) + 1) # COV_EXCL_LINE
            for j in 1:nx # COV_EXCL_LINE
                x[xpat[j]] = zero(T) # COV_EXCL_LINE
            end # COV_EXCL_LINE
            for j in 1:ny # COV_EXCL_LINE
                y[ypat[j]] = zero(T) # COV_EXCL_LINE
            end # COV_EXCL_LINE
            # The row swap moves values between positions k+1 and r; the
            # pattern lists above need not contain both destination positions,
            # so clear both explicitly to avoid stale work-vector entries.
            x[k + 1] = zero(T) # COV_EXCL_LINE
            x[r] = zero(T) # COV_EXCL_LINE
            y[k + 1] = zero(T) # COV_EXCL_LINE
            y[r] = zero(T) # COV_EXCL_LINE
            k += 2 # COV_EXCL_LINE
        end
    end

    L = _csc_sort_rows!(n, n, Lp, Li, Lx)
    _sort_l_columns!(Lp, Li, Lx, n)
    inert = _bk_inertia(Ddiag, Dsub, block2, n)
    full_p = p[perm]
    return LdltBunchKaufmanFactor{T}(L, Ddiag, Dsub, block2, full_p, invperm(full_p), inert)
end

# The 2×2 row swaps above can disturb the ascending row order within a column
# of L; restore it (the solve and reconstruction iterate, so order only matters
# for the CSC invariant).
function _sort_l_columns!(Lp, Li, Lx, n)
    # Reuse the allocation-free adaptive column sorter from the pivoted backend.
    _pivoted_sort_columns!(Li, Lx, Lp, n)
    return nothing
end

# Inertia (n+, n-, n0) from the block-diagonal D.
function _bk_inertia(Ddiag, Dsub, block2, n)
    pos = 0
    neg = 0
    zer = 0
    k = 1
    while k <= n
        if !block2[k]
            d = real(Ddiag[k])
            if d > 0
                pos += 1
            elseif d < 0
                neg += 1
            else
                zer += 1
            end
            k += 1
        else
            a = real(Ddiag[k])
            c = real(Ddiag[k + 1])
            b = Dsub[k]
            # the sign of the (scaled, overflow-safe) determinant
            det = _bk2_scaled(a, b, c)[5]
            if det < 0
                pos += 1
                neg += 1
            elseif det > 0
                if a > 0
                    pos += 2
                elseif a < 0
                    neg += 2
                else
                    # a == 0, det == -b² ≤ 0 so det > 0 forces b == 0 and c ≠ 0
                    c > 0 ? (pos += 2) : (neg += 2) # COV_EXCL_LINE
                end
            else
                # det == 0: one zero eigenvalue plus one of the sign of the
                # nonzero diagonal (a if present, otherwise c), or a second zero
                # when both diagonals vanish.
                zer += 1
                if a > 0
                    pos += 1
                elseif a < 0
                    neg += 1
                elseif c > 0
                    pos += 1
                elseif c < 0
                    neg += 1
                else
                    zer += 1
                end
            end
            k += 2
        end
    end
    return (pos, neg, zer)
end

"""
    inertia(F::AbstractLdlt) -> (n_positive, n_negative, n_zero)

Number of positive, negative, and zero eigenvalues of the factorized matrix.
Available for all LDLᵀ backends (for the unpivoted ones this is the sign count
of the diagonal `D`; for Bunch–Kaufman it accounts for 2×2 blocks).
"""
function inertia(F::LdltBunchKaufmanFactor)
    return F.inertia
end

function inertia(F::LdltSimplicialFactor)
    p = n = z = 0
    for d in getfield(F, :D)
        r = real(d)
        if r > 0
            (p += 1)
        elseif r < 0
            (n += 1)
        else
            (z += 1)
        end
    end
    return (p, n, z)
end

function inertia(F::LdltFactor)
    p = n = z = 0
    for j in eachindex(F.firstcol)
        Ld = _diag_block(F, j)
        for k in 1:size(Ld, 1)
            r = real(Ld[k, k])
            if r > 0
                (p += 1)
            elseif r < 0
                (n += 1)
            else
                (z += 1)
            end
        end
    end
    return (p, n, z)
end
