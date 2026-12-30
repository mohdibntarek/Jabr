# Right-looking supernodal Cholesky / LDLᵀ factorization (MTL5-inspired).
#
# Each supernode assembles its diagonal/off-diagonal A blocks plus the updates
# scattered by its descendants, factors them, and immediately scatters its own
# Schur complement (outer product) to the ancestor supernodes that own each
# entry.
#
# The descendant updates are scattered *directly* into the flat diag/offdiag
# buffers (the right-looking scatter adds into the block that the ancestor later
# factors), so there are no separate accumulation buffers and no second copy.
# `S` is a single reused workspace for the Schur complement.
#
# The Cholesky and LDLᵀ variants share one implementation parameterized by
# `AbstractFactorStyle`; only the diagonal-block kernel, the off-diagonal solve,
# the rank-k update, and the returned factor type differ.

# Right-looking mtl5 has no task-parallel loop around its dense BLAS-3 kernels;
# when the caller requests parallel execution, let those kernels use the
# ambient BLAS thread count instead of forcing BLAS to one thread. (The scatter
# phase is pure Julia memory updates and does not overlap calls into BLAS.)
@inline function _mtl5_blas_single(blas::Symbol, enabled::Bool)
    blas === :single && return true
    blas === :multi && return false
    return !(enabled && Threads.nthreads() > 1)
end

function mtl5_cholesky(
    Ap::SparseMatrixCSC,
    sym::SymbolicFactor,
    p::Vector{Int},
    check::Bool=true,
    blas::Symbol=:auto;
    enabled::Bool=false,
)
    return _mtl5_factorize(CholStyle(), Ap, sym, p, check, blas; enabled=enabled)
end

# Fused Schur-complement scatter for narrow supernodes (`w <= 8`).
#
# The generic path forms the dense lower-triangle Schur complement `S = U U'`
# (or `U diag(D) U'` for LDLᵀ) with a rank-k update, then walks `S` again to
# scatter each column into the ancestor blocks. For the many narrow supernodes
# of a 3-D grid that materialization and the separate scatter pass dominate.
# The fused loop below groups the external rows by target supernode (rows of a
# target form one contiguous run because supernodes own contiguous columns) and
# accumulates each target block directly from the narrow columns of `U`,
# mirroring the right-looking kernel in `native/src/chol_rightlooking.zig`.
const _MTL5_FUSED_MAX_WIDTH = 6

function _mtl5_fused_scatter_core!(
    style::Style,
    dbuf::Vector{T},
    obuf::Vector{T},
    diagptr::Vector{Int},
    offptr::Vector{Int},
    firstcol::Vector{Int},
    lastcol::Vector{Int},
    extrows,
    col2super::Vector{Int},
    E::AbstractVector{Int},
    m::Int,
    optr::Int,
    dvec::Vector{T},
    ucwork::Vector{T},
    msrc::Vector{Int},
    mdst::Vector{Int},
    ::Val{W},
) where {Style<:AbstractFactorStyle,T,W}
    @inbounds begin
        p0 = 1
        while p0 <= m
            rfirst = E[p0]
            K = col2super[rfirst]
            fK = firstcol[K]
            lK = lastcol[K]
            wK = lK - fK + 1
            p1 = p0 + 1
            while p1 <= m && E[p1] <= lK
                p1 += 1
            end
            p1m1 = p1 - 1
            EK = extrows[K]
            mK = length(EK)
            diag_base = diagptr[K]
            off_base = offptr[K]
            g = p1 - p0
            diag_contig = (E[p1m1] - rfirst + 1 == g)

            kp0 = mK + 1
            if p1 <= m && mK > 0
                r_off = E[p1]
                lo = 1
                hi = mK
                while lo < hi
                    mid = (lo + hi) >>> 1
                    if EK[mid] < r_off
                        lo = mid + 1
                    else
                        hi = mid
                    end
                end
                EK[lo] >= r_off && (kp0 = lo)
            end
            has_off = p1 <= m && kp0 <= mK

            h = 0
            if has_off && g > 1
                kp = kp0
                ii = p1
                while ii <= m && kp <= mK
                    ek = EK[kp]
                    r1 = E[ii]
                    if ek == r1
                        h += 1
                        msrc[h] = ii
                        mdst[h] = kp
                        ii += 1
                        kp += 1
                    elseif ek < r1
                        kp += 1
                    else
                        ii += 1
                    end
                end
            end

            c = p0
            while c <= p1m1
                r2 = E[c]
                c2 = r2 - fK + 1
                dcol = diag_base + (c2 - 1) * wK
                if style isa LdltStyle
                    for kk in 1:W
                        ucwork[kk] = obuf[optr + (kk - 1) * m + (c - 1)] * dvec[kk]
                    end
                else
                    for kk in 1:W
                        ucwork[kk] = obuf[optr + (kk - 1) * m + (c - 1)]
                    end
                end
                if diag_contig
                    dstart = dcol + (r2 - fK)
                    for kk in 1:W
                        alpha = ucwork[kk]
                        if !iszero(alpha)
                            ubase = optr + (kk - 1) * m - 1
                            @simd for ii in c:p1m1
                                dbuf[dstart + (ii - c)] -= obuf[ubase + ii] * alpha
                            end
                        end
                    end
                else
                    for ii in c:p1m1
                        s = zero(T)
                        for kk in 1:W
                            s += obuf[optr + (kk - 1) * m + (ii - 1)] * ucwork[kk]
                        end
                        dbuf[dcol + (E[ii] - fK)] -= s
                    end
                end

                if has_off
                    ocol = off_base + (c2 - 1) * mK
                    if g > 1
                        for t in 1:h
                            si = msrc[t]
                            kp = mdst[t]
                            s = zero(T)
                            for kk in 1:W
                                s += obuf[optr + (kk - 1) * m + (si - 1)] * ucwork[kk]
                            end
                            obuf[ocol + kp - 1] -= s
                        end
                    else
                        kp = kp0
                        ii = p1
                        while ii <= m && kp <= mK
                            ek = EK[kp]
                            r1 = E[ii]
                            if ek == r1
                                s = zero(T)
                                for kk in 1:W
                                    s += obuf[optr + (kk - 1) * m + (ii - 1)] * ucwork[kk]
                                end
                                obuf[ocol + kp - 1] -= s
                                ii += 1
                                kp += 1
                            elseif ek < r1
                                kp += 1
                            else
                                ii += 1
                            end
                        end
                    end
                end
                c += 1
            end
            p0 = p1
        end
    end
    return nothing
end

@inline function _mtl5_fused_scatter!(
    style::AbstractFactorStyle,
    dbuf::Vector{T},
    obuf::Vector{T},
    diagptr::Vector{Int},
    offptr::Vector{Int},
    firstcol::Vector{Int},
    lastcol::Vector{Int},
    extrows,
    col2super::Vector{Int},
    E::AbstractVector{Int},
    m::Int,
    optr::Int,
    dvec::Vector{T},
    ucwork::Vector{T},
    msrc::Vector{Int},
    mdst::Vector{Int},
    vw::Val{W},
) where {T,W}
    _mtl5_fused_scatter_core!(
        style,
        dbuf,
        obuf,
        diagptr,
        offptr,
        firstcol,
        lastcol,
        extrows,
        col2super,
        E,
        m,
        optr,
        dvec,
        ucwork,
        msrc,
        mdst,
        vw,
    )
    return nothing
end

@inline function _mtl5_fused_scatter_small!(
    style::AbstractFactorStyle,
    dbuf::Vector{T},
    obuf::Vector{T},
    diagptr::Vector{Int},
    offptr::Vector{Int},
    firstcol::Vector{Int},
    lastcol::Vector{Int},
    extrows,
    col2super::Vector{Int},
    E::AbstractVector{Int},
    m::Int,
    optr::Int,
    w::Int,
    dvec::Vector{T},
    ucwork::Vector{T},
    msrc::Vector{Int},
    mdst::Vector{Int},
) where {T}
    if w == 1
        _mtl5_fused_scatter!(
            style,
            dbuf,
            obuf,
            diagptr,
            offptr,
            firstcol,
            lastcol,
            extrows,
            col2super,
            E,
            m,
            optr,
            dvec,
            ucwork,
            msrc,
            mdst,
            Val(1),
        )
    elseif w == 2
        _mtl5_fused_scatter!(
            style,
            dbuf,
            obuf,
            diagptr,
            offptr,
            firstcol,
            lastcol,
            extrows,
            col2super,
            E,
            m,
            optr,
            dvec,
            ucwork,
            msrc,
            mdst,
            Val(2),
        )
    elseif w == 3
        _mtl5_fused_scatter!(
            style,
            dbuf,
            obuf,
            diagptr,
            offptr,
            firstcol,
            lastcol,
            extrows,
            col2super,
            E,
            m,
            optr,
            dvec,
            ucwork,
            msrc,
            mdst,
            Val(3),
        )
    elseif w == 4
        _mtl5_fused_scatter!(
            style,
            dbuf,
            obuf,
            diagptr,
            offptr,
            firstcol,
            lastcol,
            extrows,
            col2super,
            E,
            m,
            optr,
            dvec,
            ucwork,
            msrc,
            mdst,
            Val(4),
        )
    elseif w == 5
        _mtl5_fused_scatter!(
            style,
            dbuf,
            obuf,
            diagptr,
            offptr,
            firstcol,
            lastcol,
            extrows,
            col2super,
            E,
            m,
            optr,
            dvec,
            ucwork,
            msrc,
            mdst,
            Val(5),
        )
    elseif w == 6
        _mtl5_fused_scatter!(
            style,
            dbuf,
            obuf,
            diagptr,
            offptr,
            firstcol,
            lastcol,
            extrows,
            col2super,
            E,
            m,
            optr,
            dvec,
            ucwork,
            msrc,
            mdst,
            Val(6),
        )
    elseif w == 7
        _mtl5_fused_scatter!(
            style,
            dbuf,
            obuf,
            diagptr,
            offptr,
            firstcol,
            lastcol,
            extrows,
            col2super,
            E,
            m,
            optr,
            dvec,
            ucwork,
            msrc,
            mdst,
            Val(7),
        )
    else
        _mtl5_fused_scatter!(
            style,
            dbuf,
            obuf,
            diagptr,
            offptr,
            firstcol,
            lastcol,
            extrows,
            col2super,
            E,
            m,
            optr,
            dvec,
            ucwork,
            msrc,
            mdst,
            Val(8),
        )
    end
    return nothing
end

# Scatter the lower triangle of the dense Schur complement `S` for wide
# supernodes. Grouping the external rows by target supernode resolves each
# target's block bases, diagonal row runs and off-diagonal row map once per
# group (instead of binary-searching inside every column), mirroring the
# right-looking scatter in `native/src/chol_rightlooking.zig`.
function _mtl5_scatter_wide!(
    dbuf::Vector{T},
    obuf::Vector{T},
    diagptr::Vector{Int},
    offptr::Vector{Int},
    firstcol::Vector{Int},
    lastcol::Vector{Int},
    extrows,
    col2super::Vector{Int},
    E::AbstractVector{Int},
    m::Int,
    S::AbstractMatrix{T},
    msrc::Vector{Int},
    mdst::Vector{Int},
    drs::Vector{Int},
    dre::Vector{Int},
) where {T}
    @inbounds begin
        p0 = 1
        while p0 <= m
            rfirst = E[p0]
            K = col2super[rfirst]
            fK = firstcol[K]
            lK = lastcol[K]
            wK = lK - fK + 1
            p1 = p0 + 1
            while p1 <= m && E[p1] <= lK
                p1 += 1
            end
            p1m1 = p1 - 1
            g = p1 - p0
            EK = extrows[K]
            mK = length(EK)
            diag_base = diagptr[K]
            off_base = offptr[K]
            diag_contig = (E[p1m1] - rfirst + 1 == g)

            kp0 = mK + 1
            if p1 <= m && mK > 0
                r_off = E[p1]
                lo = 1
                hi = mK
                while lo < hi
                    mid = (lo + hi) >>> 1
                    if EK[mid] < r_off
                        lo = mid + 1
                    else
                        hi = mid
                    end
                end
                EK[lo] >= r_off && (kp0 = lo)
            end
            has_off = p1 <= m && kp0 <= mK

            h = 0
            if has_off
                kp = kp0
                ii = p1
                while ii <= m && kp <= mK
                    ek = EK[kp]
                    r1 = E[ii]
                    if ek == r1
                        h += 1
                        msrc[h] = ii
                        mdst[h] = kp
                        ii += 1
                        kp += 1
                    elseif ek < r1
                        kp += 1
                    else
                        ii += 1
                    end
                end
            end

            dnr = 0
            if !diag_contig
                ii = p0
                while ii < p1
                    jj = ii + 1
                    while jj < p1 && E[jj] == E[jj - 1] + 1
                        jj += 1
                    end
                    dnr += 1
                    drs[dnr] = ii
                    dre[dnr] = jj
                    ii = jj
                end
            end

            c = p0
            while c <= p1m1
                r2 = E[c]
                c2 = r2 - fK + 1
                dcol = diag_base + (c2 - 1) * wK
                if diag_contig
                    dstart = dcol + (r2 - fK)
                    @simd for ii in c:p1m1
                        dbuf[dstart + (ii - c)] -= S[ii, c]
                    end
                else
                    for rr in 1:dnr
                        st = drs[rr]
                        st < c && (st = c)
                        en = dre[rr] - 1
                        st <= en || continue
                        dst = dcol + (E[st] - fK)
                        if en - st + 1 >= 4
                            @simd for ii in st:en
                                dbuf[dst + (ii - st)] -= S[ii, c]
                            end
                        else
                            for ii in st:en
                                dbuf[dst + (ii - st)] -= S[ii, c]
                            end
                        end
                    end
                end
                if has_off
                    ocol = off_base + (c2 - 1) * mK
                    for t in 1:h
                        si = msrc[t]
                        obuf[ocol + mdst[t] - 1] -= S[si, c]
                    end
                end
                c += 1
            end
            p0 = p1
        end
    end
    return nothing
end

function _mtl5_factorize(
    style::AbstractFactorStyle,
    Ap::SparseMatrixCSC,
    sym::SymbolicFactor,
    p::Vector{Int},
    check,
    blas::Symbol=:auto;
    enabled::Bool=false,
)
    n = sym.n
    T = eltype(Ap)

    setup = children_setup(sym)
    firstcol = setup.firstcol
    lastcol = setup.lastcol
    extrows = setup.extrows
    ns = length(firstcol)
    col2super = sym.col2super

    dbuf, obuf, diagptr, offptr = _supernodal_buffers(firstcol, lastcol, extrows, T)
    maxm = 0
    maxw = 0
    for j in 1:ns
        length(extrows[j]) > maxm && (maxm = length(extrows[j]))
        wj = lastcol[j] - firstcol[j] + 1
        wj > maxw && (maxw = wj)
    end
    dwork = style isa LdltStyle ? Vector{T}(undef, maxw) : T[]
    # Reused Schur-complement workspace: only the lower triangle (or the full
    # tile for the LDLᵀ gemm) is written before being read, so no zero-fill is
    # needed and the scratch arena buffer can be reused across factorizations.
    S = maxm > 0 ? _bump_matrix_raw_strided!(T, maxm, maxm) : Matrix{T}(undef, 0, 0)
    ldl_backup = if style isa LdltStyle
        _bump_matrix_raw_strided!(T, maxw, maxw)
    else
        Matrix{T}(undef, 0, 0)
    end
    msrc = Vector{Int}(undef, maxm)
    mdst = Vector{Int}(undef, maxm)
    drs = Vector{Int}(undef, maxm)
    dre = Vector{Int}(undef, maxm)
    ucwork = Vector{T}(undef, 8)

    _with_blas(_mtl5_blas_single(blas, enabled)) do
        @inbounds for j in 1:ns
            f = firstcol[j]
            l = lastcol[j]
            E = extrows[j]
            m = length(E)
            wj = l - f + 1

            Dd = _diag_view(dbuf, diagptr, firstcol, lastcol, j)
            Doff = _off_view(obuf, offptr, extrows, firstcol, lastcol, j)
            _diag_lower!(Dd, Ap, f, l, true)          # A + accumulated scatter
            _offdiag_block!(Doff, Ap, E, f, l, true)

            _mtl5_diag_factor!(style, Dd, check, ldl_backup)

            if m > 0
                _mtl5_offdiag_solve!(style, Doff, Dd)
                if style isa LdltStyle
                    @inbounds for k in 1:wj
                        dwork[k] = Dd[k, k]
                    end
                end
                if wj <= _MTL5_FUSED_MAX_WIDTH
                    _mtl5_fused_scatter_small!(
                        style,
                        dbuf,
                        obuf,
                        diagptr,
                        offptr,
                        firstcol,
                        lastcol,
                        extrows,
                        col2super,
                        E,
                        m,
                        offptr[j],
                        wj,
                        dwork,
                        ucwork,
                        msrc,
                        mdst,
                    )
                else
                    Sv = view(S, 1:m, 1:m)
                    if style isa LdltStyle
                        rankk_d_update!(Sv, Doff, view(dwork, 1:wj), one(T), zero(T))
                    else
                        symm_rankk_update!(Sv, Doff, one(T), zero(T))
                    end

                    _mtl5_scatter_wide!(
                        dbuf,
                        obuf,
                        diagptr,
                        offptr,
                        firstcol,
                        lastcol,
                        extrows,
                        col2super,
                        E,
                        m,
                        S,
                        msrc,
                        mdst,
                        drs,
                        dre,
                    )
                end
            end
        end
    end

    _release_bump_buffer!()
    pp = Vector{Int}(p)
    FT = _mtl5_factor_type(style)
    return FT{T}(
        n,
        Vector{Int}(firstcol),
        Vector{Int}(lastcol),
        extrows,
        dbuf,
        obuf,
        diagptr,
        offptr,
        pp,
        invperm(pp),
    )
end

_mtl5_diag_factor!(::CholStyle, Dd, check, ::AbstractMatrix) = chol_lower!(Dd; check=check)

# For sizable positive-diagonal diagonal blocks, factor through the optimized
# Cholesky kernel (host LAPACK / native blocked for BlasFloat) and convert
# `Lc` to the unit-lower/D form (`D_j = Lc_jj^2`, `L[:,j] = Lc[:,j]/Lc_jj`).
# Non-positive-definite blocks restore the backup and use the exact unpivoted
# LDLᵀ kernel, so indefinite/quasidefinite matrices remain supported.
function _mtl5_diag_factor!(::LdltStyle, Dd, check, backup::AbstractMatrix)
    n = size(Dd, 1)
    if n > 8
        pos = true
        @inbounds for j in 1:n
            dj = Dd[j, j]
            if !(dj > 0) || !isfinite(dj)
                pos = false
                break
            end
        end
        if pos
            @inbounds for j in 1:n
                for i in j:n
                    backup[i, j] = Dd[i, j]
                end
            end
            ok = true
            try
                chol_lower!(Dd; check=true)
            catch err
                err isa PosDefException || rethrow()
                ok = false
            end
            if ok
                @inbounds for j in 1:n
                    dj = Dd[j, j]
                    Dd[j, j] = dj * dj
                    invd = inv(dj)
                    for i in (j + 1):n
                        Dd[i, j] *= invd
                    end
                end
                return nothing
            end
            @inbounds for j in 1:n
                for i in j:n
                    Dd[i, j] = backup[i, j]
                end
            end
        end
    end
    return ldl_lower!(Dd)
end

_mtl5_offdiag_solve!(::CholStyle, Doff, Dd) = offdiag_solve!(Doff, Dd)
_mtl5_offdiag_solve!(::LdltStyle, Doff, Dd) = offdiag_solve_ldl!(Doff, Dd)

_mtl5_factor_type(::CholStyle) = Mtl5Factor
_mtl5_factor_type(::LdltStyle) = LdltFactor
