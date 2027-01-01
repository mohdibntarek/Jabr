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
# `S` is a single reused flat workspace for the Schur complement.
#
# The Cholesky and LDLᵀ variants share one implementation parameterized by
# `AbstractFactorStyle`; only the diagonal-block kernel, the off-diagonal solve,
# the rank-k update, and the returned factor type differ.
#
# The hot path uses flat buffer indexing (matching the packed factor layout and
# Zig's chol_rightlooking engine): small/medium panels run the column-oriented
# SIMD kernels directly on `dbuf`/`obuf`, the Schur complement lives in a tight
# m×m flat workspace, and the scatter walks one target supernode at a time with
# a precomputed row map and contiguous SIMD updates. Host LAPACK/BLAS is still
# used for large fronts (the same width/work gates as the shared dense kernels).

# Right-looking mtl5's chunked task-parallel kernels (large generic rank-k
# panels and scatter runs) can overlap calls into the dense kernels, so keep
# host BLAS single-threaded unless the caller explicitly requests `:multi`
# (the documented `:auto` default for supernodal backends).
@inline function _mtl5_blas_single(blas::Symbol, enabled::Bool)
    blas === :multi && return false
    return true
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

# ---------------------------------------------------------------------------
# Flat block kernels (offsets are 1-based starts of packed blocks)
# ---------------------------------------------------------------------------

function _mtl5_buffers(firstcol, lastcol, extrows, ::Type{T}) where {T}
    ns = length(firstcol)
    diagptr = Vector{Int}(undef, ns + 1)
    offptr = Vector{Int}(undef, ns + 1)
    diagptr[1] = 1
    offptr[1] = 1
    @inbounds for j in 1:ns
        w = lastcol[j] - firstcol[j] + 1
        diagptr[j + 1] = diagptr[j] + w * w
        offptr[j + 1] = offptr[j] + length(extrows[j]) * w
    end
    dbuf = Vector{T}(undef, diagptr[ns + 1] - 1)
    obuf = Vector{T}(undef, offptr[ns + 1] - 1)
    return dbuf, obuf, diagptr, offptr
end

@inline function _mtl5_zero_range!(buf::Vector{T}, a::Int, b::Int) where {T}
    @inbounds for t in a:b
        buf[t] = zero(T)
    end
    return nothing
end

# Lower triangle (incl. diagonal) of A[f:l, f:l] accumulated into the flat
# w×w block starting at `off`.
function _mtl5_diag_lower_flat!(
    buf::Vector{T}, off::Int, Ap::SparseMatrixCSC{T}, f::Int, l::Int, w::Int
) where {T}
    cp = Ap.colptr
    rv = Ap.rowval
    nz = Ap.nzval
    @inbounds for jj in 1:w
        c = f + jj - 1
        c0 = cp[c]
        c1 = cp[c + 1] - 1
        base = off + (jj - 1) * w - f
        for p in c0:c1
            i = rv[p]
            i < c && continue
            i > l && break
            buf[base + i] += nz[p]
        end
    end
    return nothing
end

# A[E, f:l] accumulated into the flat m×w block starting at `off`.
function _mtl5_offdiag_block_flat!(
    buf::Vector{T}, off::Int, Ap::SparseMatrixCSC{T}, E, f::Int, l::Int, m::Int, w::Int
) where {T}
    m == 0 && return nothing
    cp = Ap.colptr
    rv = Ap.rowval
    nz = Ap.nzval
    elast = E[m]
    @inbounds for jj in 1:w
        c = f + jj - 1
        idx = 1
        base = off + (jj - 1) * m - 1
        for p in cp[c]:(cp[c + 1] - 1)
            i = rv[p]
            i <= l && continue
            i > elast && break
            while idx <= m && E[idx] < i
                idx += 1
            end
            if idx <= m && E[idx] == i
                buf[base + idx] += nz[p]
            end
        end
    end
    return nothing
end

# In-place dense Cholesky of a flat w×w lower-triangular block.
function _mtl5_chol_lower_flat!(buf::Vector{T}, off::Int, w::Int, check::Bool) where {T}
    @inbounds for j in 1:w
        cj = off + (j - 1) * w
        if j > 1
            for k in 1:(j - 1)
                ljk = conj(buf[off + (k - 1) * w + (j - 1)])
                iszero(ljk) && continue
                ck = off + (k - 1) * w
                @simd for i in j:w
                    buf[cj + i - 1] -= buf[ck + i - 1] * ljk
                end
            end
        end
        d = real(buf[cj + j - 1])
        if d > 0
            d = sqrt(d)
        elseif check
            throw(PosDefException(j))
        else
            d = sqrt(abs(d))
        end
        buf[cj + j - 1] = d
        dinv = inv(d)
        @simd for i in (j + 1):w
            buf[cj + i - 1] *= dinv
        end
    end
    return nothing
end

# In-place unpivoted LDLᵀ of a flat w×w lower-triangular block (D on diagonal).
function _mtl5_ldl_lower_flat!(buf::Vector{T}, off::Int, w::Int) where {T}
    @inbounds for j in 1:w
        cj = off + (j - 1) * w
        if j > 1
            for k in 1:(j - 1)
                ck = off + (k - 1) * w
                dk = real(buf[ck + k - 1])
                ljk = conj(buf[ck + j - 1])
                coeff = dk * ljk
                iszero(coeff) && continue
                @simd for i in j:w
                    buf[cj + i - 1] -= buf[ck + i - 1] * coeff
                end
            end
        end
        d = real(buf[cj + j - 1])
        buf[cj + j - 1] = d
        iszero(d) && throw(SingularException(j))
        dinv = inv(d)
        @simd for i in (j + 1):w
            buf[cj + i - 1] *= dinv
        end
    end
    return nothing
end

# X <- X / Ldᴴ, X is flat m×w at `ooff`, Ld flat w×w at `doff`.
function _mtl5_offdiag_solve_flat!(
    xbuf::Vector{T}, ooff::Int, dbuf::Vector{T}, doff::Int, m::Int, w::Int
) where {T}
    @inbounds for j in 1:w
        xj = ooff + (j - 1) * m
        for k in 1:(j - 1)
            ljk = conj(dbuf[doff + (k - 1) * w + (j - 1)])
            iszero(ljk) && continue
            xk = ooff + (k - 1) * m
            @simd for i in 1:m
                xbuf[xj + i - 1] -= xbuf[xk + i - 1] * ljk
            end
        end
        dinv = inv(conj(dbuf[doff + (j - 1) * w + (j - 1)]))
        @simd for i in 1:m
            xbuf[xj + i - 1] *= dinv
        end
    end
    return nothing
end

# X <- X / (D Ldᴴ), unit-lower Ld with D on its diagonal.
function _mtl5_offdiag_solve_ldl_flat!(
    xbuf::Vector{T}, ooff::Int, dbuf::Vector{T}, doff::Int, m::Int, w::Int
) where {T}
    @inbounds for j in 1:w
        xj = ooff + (j - 1) * m
        for k in 1:(j - 1)
            ljk = conj(dbuf[doff + (k - 1) * w + (j - 1)])
            iszero(ljk) && continue
            xk = ooff + (k - 1) * m
            @simd for i in 1:m
                xbuf[xj + i - 1] -= xbuf[xk + i - 1] * ljk
            end
        end
    end
    @inbounds for j in 1:w
        xj = ooff + (j - 1) * m
        dinv = inv(dbuf[doff + (j - 1) * w + (j - 1)])
        @simd for i in 1:m
            xbuf[xj + i - 1] *= dinv
        end
    end
    return nothing
end

# Tight flat lower-triangle Schur complement `S <- A Aᴴ` (A flat m×w at `aoff`,
# S flat m×m with column stride m). Specialized for small widths so the dot
# product over w columns stays in registers.
function _mtl5_rankk_lower_flat!(
    S::Vector{T}, abuf::Vector{T}, aoff::Int, m::Int, w::Int
) where {T}
    b1 = aoff - 1
    if w == 1
        @inbounds for j in 1:m
            c1 = conj(abuf[b1 + j])
            s0 = (j - 1) * m
            @simd for i in j:m
                S[s0 + i] = abuf[b1 + i] * c1
            end
        end
    elseif w == 2
        b2 = b1 + m
        @inbounds for j in 1:m
            c1 = conj(abuf[b1 + j])
            c2 = conj(abuf[b2 + j])
            s0 = (j - 1) * m
            @simd for i in j:m
                v = abuf[b1 + i] * c1
                S[s0 + i] = muladd(abuf[b2 + i], c2, v)
            end
        end
    elseif w == 3
        b2 = b1 + m
        b3 = b2 + m
        @inbounds for j in 1:m
            c1 = conj(abuf[b1 + j])
            c2 = conj(abuf[b2 + j])
            c3 = conj(abuf[b3 + j])
            s0 = (j - 1) * m
            @simd for i in j:m
                v = abuf[b1 + i] * c1
                v = muladd(abuf[b2 + i], c2, v)
                S[s0 + i] = muladd(abuf[b3 + i], c3, v)
            end
        end
    elseif w == 4
        b2 = b1 + m
        b3 = b2 + m
        b4 = b3 + m
        @inbounds for j in 1:m
            c1 = conj(abuf[b1 + j])
            c2 = conj(abuf[b2 + j])
            c3 = conj(abuf[b3 + j])
            c4 = conj(abuf[b4 + j])
            s0 = (j - 1) * m
            @simd for i in j:m
                v = abuf[b1 + i] * c1
                v = muladd(abuf[b2 + i], c2, v)
                v = muladd(abuf[b3 + i], c3, v)
                S[s0 + i] = muladd(abuf[b4 + i], c4, v)
            end
        end
    else
        @inbounds for j in 1:m
            s0 = (j - 1) * m
            c1 = conj(abuf[b1 + j])
            @simd for i in j:m
                S[s0 + i] = abuf[b1 + i] * c1
            end
            for l in 2:w
                bl = b1 + (l - 1) * m
                cl = conj(abuf[bl + j])
                @simd for i in j:m
                    S[s0 + i] = muladd(abuf[bl + i], cl, S[s0 + i])
                end
            end
        end
    end
    return nothing
end

# Weighted variant `S <- A diag(D) Aᴴ` reading D from the diagonal of the flat
# w×w LDLᵀ block at `doff`.
function _mtl5_rankk_d_lower_flat!(
    S::Vector{T}, abuf::Vector{T}, aoff::Int, m::Int, w::Int, dbuf::Vector{T}, doff::Int
) where {T}
    b1 = aoff - 1
    if w == 1
        d1 = real(dbuf[doff])
        @inbounds for j in 1:m
            c1 = conj(abuf[b1 + j])
            s0 = (j - 1) * m
            @simd for i in j:m
                S[s0 + i] = abuf[b1 + i] * (c1 * d1)
            end
        end
    elseif w == 2
        b2 = b1 + m
        d1 = real(dbuf[doff])
        d2 = real(dbuf[doff + 3])
        @inbounds for j in 1:m
            c1 = conj(abuf[b1 + j])
            c2 = conj(abuf[b2 + j])
            s0 = (j - 1) * m
            @simd for i in j:m
                v = abuf[b1 + i] * (c1 * d1)
                S[s0 + i] = muladd(abuf[b2 + i], c2 * d2, v)
            end
        end
    elseif w == 3
        b2 = b1 + m
        b3 = b2 + m
        d1 = real(dbuf[doff])
        d2 = real(dbuf[doff + 4])
        d3 = real(dbuf[doff + 8])
        @inbounds for j in 1:m
            c1 = conj(abuf[b1 + j])
            c2 = conj(abuf[b2 + j])
            c3 = conj(abuf[b3 + j])
            s0 = (j - 1) * m
            @simd for i in j:m
                v = abuf[b1 + i] * (c1 * d1)
                v = muladd(abuf[b2 + i], c2 * d2, v)
                S[s0 + i] = muladd(abuf[b3 + i], c3 * d3, v)
            end
        end
    elseif w == 4
        b2 = b1 + m
        b3 = b2 + m
        b4 = b3 + m
        d1 = real(dbuf[doff])
        d2 = real(dbuf[doff + 5])
        d3 = real(dbuf[doff + 10])
        d4 = real(dbuf[doff + 15])
        @inbounds for j in 1:m
            c1 = conj(abuf[b1 + j])
            c2 = conj(abuf[b2 + j])
            c3 = conj(abuf[b3 + j])
            c4 = conj(abuf[b4 + j])
            s0 = (j - 1) * m
            @simd for i in j:m
                v = abuf[b1 + i] * (c1 * d1)
                v = muladd(abuf[b2 + i], c2 * d2, v)
                v = muladd(abuf[b3 + i], c3 * d3, v)
                S[s0 + i] = muladd(abuf[b4 + i], c4 * d4, v)
            end
        end
    else
        @inbounds for j in 1:m
            s0 = (j - 1) * m
            d1 = real(dbuf[doff])
            c1 = conj(abuf[b1 + j])
            @simd for i in j:m
                S[s0 + i] = abuf[b1 + i] * (c1 * d1)
            end
            for l in 2:w
                bl = b1 + (l - 1) * m
                dl = real(dbuf[doff + (l - 1) * (w + 1)])
                cl = conj(abuf[bl + j])
                @simd for i in j:m
                    S[s0 + i] = muladd(abuf[bl + i], cl * dl, S[s0 + i])
                end
            end
        end
    end
    return nothing
end

# Fused Schur update + scatter for narrow panels (w <= 4): compute each lower
# Schur entry as the dot product over the w off-diagonal columns and subtract
# it directly into the ancestor block, avoiding the separate m×m S pass.
function _mtl5_scatter_fused_small!(
    dbuf::Vector{T},
    obuf::Vector{T},
    diagptr::Vector{Int},
    offptr::Vector{Int},
    firstcol::Vector{Int},
    lastcol::Vector{Int},
    col2super::Vector{Int},
    extrows,
    touched::BitVector,
    E,
    m::Int,
    w::Int,
    ooff::Int,
    doff::Int,
    ldl::Bool,
    map_src::Vector{Int},
    map_dst::Vector{Int},
) where {T}
    m == 0 && return nothing
    b1 = ooff - 1
    b2 = b1 + m
    b3 = b2 + m
    b4 = b3 + m
    # LDLᵀ weights D[k,k]; Cholesky uses unit weights.
    d1 = ldl ? real(dbuf[doff]) : one(T)
    d2 = (ldl && w >= 2) ? real(dbuf[doff + (w + 1)]) : one(T)
    d3 = (ldl && w >= 3) ? real(dbuf[doff + 2 * (w + 1)]) : one(T)
    d4 = (ldl && w >= 4) ? real(dbuf[doff + 3 * (w + 1)]) : one(T)
    p0 = 1
    @inbounds while p0 <= m
        K = col2super[E[p0]]
        fK = firstcol[K]
        lK = lastcol[K]
        wK = lK - fK + 1
        p1 = p0 + 1
        while p1 <= m && E[p1] <= lK
            p1 += 1
        end
        EK = extrows[K]
        mK = length(EK)
        kp0 = mK + 1
        if p1 <= m && mK > 0
            target = E[p1]
            lo = 1
            hi = mK + 1
            while lo < hi
                mid = (lo + hi) >>> 1
                if EK[mid] < target
                    lo = mid + 1
                else
                    hi = mid
                end
            end
            kp0 = lo
        end
        has_off = p1 <= m && mK > 0 && kp0 <= mK
        g = p1 - p0
        efirst = E[p0]
        elast = E[p1 - 1]
        contig = (elast - efirst + 1 == g)

        h = 0
        if has_off && g > 1
            kp = kp0
            ii = p1
            while ii <= m && kp <= mK
                r1 = E[ii]
                ek = EK[kp]
                if ek == r1
                    h += 1
                    map_src[h] = ii
                    map_dst[h] = kp
                    ii += 1
                    kp += 1
                elseif ek < r1
                    kp += 1
                else
                    ii += 1
                end
            end
        end

        if !touched[K]
            _mtl5_zero_range!(dbuf, diagptr[K], diagptr[K + 1] - 1)
            _mtl5_zero_range!(obuf, offptr[K], offptr[K + 1] - 1)
            touched[K] = true
        end
        d0 = diagptr[K]
        o0 = offptr[K]

        for c in p0:(p1 - 1)
            r2 = E[c]
            c2 = r2 - fK + 1
            dcol = d0 + (c2 - 1) * wK
            len = p1 - c
            r0 = r2 - fK
            ocol = o0 + (c2 - 1) * mK - 1
            if w == 1
                c1 = conj(obuf[b1 + c]) * d1
                if contig
                    @simd for t in 0:(len - 1)
                        dbuf[dcol + r0 + t] -= obuf[b1 + c + t] * c1
                    end
                else
                    for ii in c:(p1 - 1)
                        dbuf[dcol + (E[ii] - fK)] -= obuf[b1 + ii] * c1
                    end
                end
                if has_off
                    if g > 1
                        @simd for t in 1:h
                            obuf[ocol + map_dst[t]] -= obuf[b1 + map_src[t]] * c1
                        end
                    else
                        kp = kp0
                        ii = p1
                        while ii <= m && kp <= mK
                            r1 = E[ii]
                            ek = EK[kp]
                            if ek == r1
                                obuf[ocol + kp] -= obuf[b1 + ii] * c1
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
            elseif w == 2
                c1 = conj(obuf[b1 + c]) * d1
                c2v = conj(obuf[b2 + c]) * d2
                if contig
                    @simd for t in 0:(len - 1)
                        ii = c + t
                        v = obuf[b1 + ii] * c1
                        v = muladd(obuf[b2 + ii], c2v, v)
                        dbuf[dcol + r0 + t] -= v
                    end
                else
                    for ii in c:(p1 - 1)
                        v = obuf[b1 + ii] * c1
                        v = muladd(obuf[b2 + ii], c2v, v)
                        dbuf[dcol + (E[ii] - fK)] -= v
                    end
                end
                if has_off
                    if g > 1
                        for t in 1:h
                            ii = map_src[t]
                            v = obuf[b1 + ii] * c1
                            v = muladd(obuf[b2 + ii], c2v, v)
                            obuf[ocol + map_dst[t]] -= v
                        end
                    else
                        kp = kp0
                        ii = p1
                        while ii <= m && kp <= mK
                            r1 = E[ii]
                            ek = EK[kp]
                            if ek == r1
                                v = obuf[b1 + ii] * c1
                                v = muladd(obuf[b2 + ii], c2v, v)
                                obuf[ocol + kp] -= v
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
            elseif w == 3
                c1 = conj(obuf[b1 + c]) * d1
                c2v = conj(obuf[b2 + c]) * d2
                c3 = conj(obuf[b3 + c]) * d3
                if contig
                    @simd for t in 0:(len - 1)
                        ii = c + t
                        v = obuf[b1 + ii] * c1
                        v = muladd(obuf[b2 + ii], c2v, v)
                        v = muladd(obuf[b3 + ii], c3, v)
                        dbuf[dcol + r0 + t] -= v
                    end
                else
                    for ii in c:(p1 - 1)
                        v = obuf[b1 + ii] * c1
                        v = muladd(obuf[b2 + ii], c2v, v)
                        v = muladd(obuf[b3 + ii], c3, v)
                        dbuf[dcol + (E[ii] - fK)] -= v
                    end
                end
                if has_off
                    if g > 1
                        for t in 1:h
                            ii = map_src[t]
                            v = obuf[b1 + ii] * c1
                            v = muladd(obuf[b2 + ii], c2v, v)
                            v = muladd(obuf[b3 + ii], c3, v)
                            obuf[ocol + map_dst[t]] -= v
                        end
                    else
                        kp = kp0
                        ii = p1
                        while ii <= m && kp <= mK
                            r1 = E[ii]
                            ek = EK[kp]
                            if ek == r1
                                v = obuf[b1 + ii] * c1
                                v = muladd(obuf[b2 + ii], c2v, v)
                                v = muladd(obuf[b3 + ii], c3, v)
                                obuf[ocol + kp] -= v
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
            else # w == 4
                c1 = conj(obuf[b1 + c]) * d1
                c2v = conj(obuf[b2 + c]) * d2
                c3 = conj(obuf[b3 + c]) * d3
                c4 = conj(obuf[b4 + c]) * d4
                if contig
                    @simd for t in 0:(len - 1)
                        ii = c + t
                        v = obuf[b1 + ii] * c1
                        v = muladd(obuf[b2 + ii], c2v, v)
                        v = muladd(obuf[b3 + ii], c3, v)
                        v = muladd(obuf[b4 + ii], c4, v)
                        dbuf[dcol + r0 + t] -= v
                    end
                else
                    for ii in c:(p1 - 1)
                        v = obuf[b1 + ii] * c1
                        v = muladd(obuf[b2 + ii], c2v, v)
                        v = muladd(obuf[b3 + ii], c3, v)
                        v = muladd(obuf[b4 + ii], c4, v)
                        dbuf[dcol + (E[ii] - fK)] -= v
                    end
                end
                if has_off
                    if g > 1
                        for t in 1:h
                            ii = map_src[t]
                            v = obuf[b1 + ii] * c1
                            v = muladd(obuf[b2 + ii], c2v, v)
                            v = muladd(obuf[b3 + ii], c3, v)
                            v = muladd(obuf[b4 + ii], c4, v)
                            obuf[ocol + map_dst[t]] -= v
                        end
                    else
                        kp = kp0
                        ii = p1
                        while ii <= m && kp <= mK
                            r1 = E[ii]
                            ek = EK[kp]
                            if ek == r1
                                v = obuf[b1 + ii] * c1
                                v = muladd(obuf[b2 + ii], c2v, v)
                                v = muladd(obuf[b3 + ii], c3, v)
                                v = muladd(obuf[b4 + ii], c4, v)
                                obuf[ocol + kp] -= v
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
            end
        end
        p0 = p1
    end
    return nothing
end

# Fused Schur scatter for medium narrow panels (5 <= w <= 8): mirrors the
# native `scatterFusedW` path, computing each column of the Schur complement on
# the fly and subtracting it directly into the ancestor blocks without a
# separate m×m S pass.
function _mtl5_scatter_fused_w!(
    dbuf::Vector{T},
    obuf::Vector{T},
    diagptr::Vector{Int},
    offptr::Vector{Int},
    firstcol::Vector{Int},
    lastcol::Vector{Int},
    col2super::Vector{Int},
    extrows,
    touched::BitVector,
    E,
    m::Int,
    w::Int,
    ooff::Int,
    doff::Int,
    ldl::Bool,
    map_src::Vector{Int},
    map_dst::Vector{Int},
) where {T}
    m == 0 && return nothing
    p0 = 1
    @inbounds while p0 <= m
        K = col2super[E[p0]]
        fK = firstcol[K]
        lK = lastcol[K]
        wK = lK - fK + 1
        p1 = p0 + 1
        while p1 <= m && E[p1] <= lK
            p1 += 1
        end
        EK = extrows[K]
        mK = length(EK)
        kp0 = mK + 1
        if p1 <= m && mK > 0
            target = E[p1]
            lo = 1
            hi = mK + 1
            while lo < hi
                mid = (lo + hi) >>> 1
                if EK[mid] < target
                    lo = mid + 1
                else
                    hi = mid
                end
            end
            kp0 = lo
        end
        has_off = p1 <= m && mK > 0 && kp0 <= mK
        g = p1 - p0
        efirst = E[p0]
        elast = E[p1 - 1]
        contig = (elast - efirst + 1 == g)
        h = 0
        if has_off && g > 1
            kp = kp0
            ii = p1
            while ii <= m && kp <= mK
                r1 = E[ii]
                ek = EK[kp]
                if ek == r1
                    h += 1
                    map_src[h] = ii
                    map_dst[h] = kp
                    ii += 1
                    kp += 1
                elseif ek < r1
                    kp += 1
                else
                    ii += 1
                end
            end
        end
        if !touched[K]
            _mtl5_zero_range!(dbuf, diagptr[K], diagptr[K + 1] - 1)
            _mtl5_zero_range!(obuf, offptr[K], offptr[K + 1] - 1)
            touched[K] = true
        end
        d0 = diagptr[K]
        o0 = offptr[K]
        for c in p0:(p1 - 1)
            r2 = E[c]
            c2 = r2 - fK + 1
            dcol = d0 + (c2 - 1) * wK
            r0 = r2 - fK
            len = p1 - c
            if contig
                for kk in 1:w
                    ub = ooff + (kk - 1) * m - 1
                    dk = ldl ? real(dbuf[doff + (kk - 1) * (w + 1)]) : one(T)
                    ck = conj(obuf[ub + c]) * dk
                    @simd for t in 0:(len - 1)
                        dbuf[dcol + r0 + t] = muladd(
                            -obuf[ub + c + t], ck, dbuf[dcol + r0 + t]
                        )
                    end
                end
            else
                for ii in c:(p1 - 1)
                    v = zero(T)
                    for kk in 1:w
                        ub = ooff + (kk - 1) * m
                        dk = ldl ? real(dbuf[doff + (kk - 1) * (w + 1)]) : one(T)
                        v = muladd(obuf[ub + ii - 1], conj(obuf[ub + c - 1]) * dk, v)
                    end
                    dbuf[dcol + (E[ii] - fK)] -= v
                end
            end
            if has_off
                ocol = o0 + (c2 - 1) * mK - 1
                if g > 1
                    for t in 1:h
                        si = map_src[t]
                        v = zero(T)
                        for kk in 1:w
                            ub = ooff + (kk - 1) * m
                            dk = ldl ? real(dbuf[doff + (kk - 1) * (w + 1)]) : one(T)
                            v = muladd(obuf[ub + si - 1], conj(obuf[ub + c - 1]) * dk, v)
                        end
                        obuf[ocol + map_dst[t]] -= v
                    end
                else
                    kp = kp0
                    ii = p1
                    while ii <= m && kp <= mK
                        r1 = E[ii]
                        ek = EK[kp]
                        if ek == r1
                            v = zero(T)
                            for kk in 1:w
                                ub = ooff + (kk - 1) * m
                                dk = ldl ? real(dbuf[doff + (kk - 1) * (w + 1)]) : one(T)
                                v = muladd(
                                    obuf[ub + ii - 1], conj(obuf[ub + c - 1]) * dk, v
                                )
                            end
                            obuf[ocol + kp] -= v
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
        end
        p0 = p1
    end
    return nothing
end

# Fused Schur update + scatter for medium panels (5 <= w <= 64). Ports the
# native fused Schur path: for each target ancestor supernode run, compute the
# required lower-triangle entries column by column (four row accumulators at a
# time) and subtract them directly into the packed ancestor blocks, avoiding the
# separate m×m Schur workspace write/read pass.
function _mtl5_fused_micro!(
    dbuf::Vector{T},
    obuf::Vector{T},
    diagptr::Vector{Int},
    offptr::Vector{Int},
    firstcol::Vector{Int},
    lastcol::Vector{Int},
    col2super::Vector{Int},
    extrows,
    touched::BitVector,
    E,
    m::Int,
    w::Int,
    ooff::Int,
    dwork::Vector{T},
    ldl::Bool,
    cposbuf::Vector{Int},
    dstbuf::Vector{Int},
    coefbuf::Vector{T},
) where {T}
    m == 0 && return nothing
    p0 = 1
    @inbounds while p0 <= m
        K = col2super[E[p0]]
        fK = firstcol[K]
        lK = lastcol[K]
        wK = lK - fK + 1
        p1 = p0 + 1
        while p1 <= m && E[p1] <= lK
            p1 += 1
        end
        EK = extrows[K]
        mK = length(EK)
        g = p1 - p0
        h = m - p1 + 1
        for ci in 1:g
            cposbuf[ci] = E[p0 + ci - 1] - fK + 1
        end
        if h > 0 && mK > 0
            kp = searchsortedfirst(EK, E[p1])
            for t in 1:h
                r = E[p1 + t - 1]
                while kp <= mK && EK[kp] < r
                    kp += 1
                end
                if kp <= mK && EK[kp] == r
                    dstbuf[t] = kp
                    kp += 1
                else
                    dstbuf[t] = 0
                end
            end
        else
            for t in 1:h
                dstbuf[t] = 0
            end
        end
        if !touched[K]
            _mtl5_zero_range!(dbuf, diagptr[K], diagptr[K + 1] - 1)
            _mtl5_zero_range!(obuf, offptr[K], offptr[K + 1] - 1)
            touched[K] = true
        end
        d0 = diagptr[K]
        o0 = offptr[K]
        for ci in 1:g
            colsrc = p0 + ci - 1
            pcol = cposbuf[ci]
            for k in 1:w
                cv = conj(obuf[ooff + (k - 1) * m + colsrc - 1])
                coefbuf[k] = ldl ? cv * dwork[k] : cv
            end
            dbase = d0 - 1 + (pcol - 1) * wK
            # diagonal block lower triangle: rows local ci..g
            rloc = ci
            while rloc + 3 <= g
                rstart = p0 + rloc - 1
                a0 = zero(T)
                a1 = zero(T)
                a2 = zero(T)
                a3 = zero(T)
                for k in 1:w
                    c = coefbuf[k]
                    ub = ooff - 1 + (k - 1) * m
                    a0 = muladd(obuf[ub + rstart], c, a0)
                    a1 = muladd(obuf[ub + rstart + 1], c, a1)
                    a2 = muladd(obuf[ub + rstart + 2], c, a2)
                    a3 = muladd(obuf[ub + rstart + 3], c, a3)
                end
                dbuf[dbase + cposbuf[rloc]] -= a0
                dbuf[dbase + cposbuf[rloc + 1]] -= a1
                dbuf[dbase + cposbuf[rloc + 2]] -= a2
                dbuf[dbase + cposbuf[rloc + 3]] -= a3
                rloc += 4
            end
            while rloc <= g
                rstart = p0 + rloc - 1
                acc = zero(T)
                for k in 1:w
                    acc = muladd(obuf[ooff - 1 + (k - 1) * m + rstart], coefbuf[k], acc)
                end
                dbuf[dbase + cposbuf[rloc]] -= acc
                rloc += 1
            end
            # off-diagonal block: rows after the run mapped into parent ext rows
            if h > 0 && mK > 0
                obase = o0 - 1 + (pcol - 1) * mK
                t = 1
                while t + 3 <= h
                    d0v = dstbuf[t]
                    d1v = dstbuf[t + 1]
                    d2v = dstbuf[t + 2]
                    d3v = dstbuf[t + 3]
                    if (d0v | d1v | d2v | d3v) != 0
                        rstart = p1 + t - 1
                        a0 = zero(T)
                        a1 = zero(T)
                        a2 = zero(T)
                        a3 = zero(T)
                        for k in 1:w
                            c = coefbuf[k]
                            ub = ooff - 1 + (k - 1) * m
                            a0 = muladd(obuf[ub + rstart], c, a0)
                            a1 = muladd(obuf[ub + rstart + 1], c, a1)
                            a2 = muladd(obuf[ub + rstart + 2], c, a2)
                            a3 = muladd(obuf[ub + rstart + 3], c, a3)
                        end
                        d0v != 0 && (obuf[obase + d0v] -= a0)
                        d1v != 0 && (obuf[obase + d1v] -= a1)
                        d2v != 0 && (obuf[obase + d2v] -= a2)
                        d3v != 0 && (obuf[obase + d3v] -= a3)
                    end
                    t += 4
                end
                while t <= h
                    d = dstbuf[t]
                    if d != 0
                        rstart = p1 + t - 1
                        acc = zero(T)
                        for k in 1:w
                            acc = muladd(
                                obuf[ooff - 1 + (k - 1) * m + rstart], coefbuf[k], acc
                            )
                        end
                        obuf[obase + d] -= acc
                    end
                    t += 1
                end
            end
        end
        p0 = p1
    end
    return nothing
end

# Register-blocked lower-triangle rank-k for wider panels (w > 4): compute each
# S[i,j] once as a dot product over the w off-diagonal columns (four rows at a
# time, matching Zig's micro kernel) instead of re-reading/re-writing S for
# every column. `ldl` includes the D[k,k] weights.
function _mtl5_rankk_generic_range!(
    S::Vector{T},
    abuf::Vector{T},
    aoff::Int,
    m::Int,
    w::Int,
    ldl::Bool,
    dbuf::Vector{T},
    doff::Int,
    coeff::Vector{T},
    jlo::Int,
    jhi::Int,
) where {T}
    b0 = aoff - 1
    @inbounds for j in jlo:jhi
        # coefficients for column j, including LDLᵀ weights
        if ldl
            for l in 1:w
                base = b0 + (l - 1) * m
                dl = real(dbuf[doff + (l - 1) * (w + 1)])
                coeff[l] = conj(abuf[base + j]) * dl
            end
        else
            for l in 1:w
                base = b0 + (l - 1) * m
                coeff[l] = conj(abuf[base + j])
            end
        end
        s0 = (j - 1) * m
        i = j
        while i + 3 <= m
            a0 = zero(T)
            a1 = zero(T)
            a2 = zero(T)
            a3 = zero(T)
            for l in 1:w
                base = b0 + (l - 1) * m
                c = coeff[l]
                a0 = muladd(abuf[base + i], c, a0)
                a1 = muladd(abuf[base + i + 1], c, a1)
                a2 = muladd(abuf[base + i + 2], c, a2)
                a3 = muladd(abuf[base + i + 3], c, a3)
            end
            S[s0 + i] = a0
            S[s0 + i + 1] = a1
            S[s0 + i + 2] = a2
            S[s0 + i + 3] = a3
            i += 4
        end
        while i <= m
            v = zero(T)
            for l in 1:w
                base = b0 + (l - 1) * m
                v = muladd(abuf[base + i], coeff[l], v)
            end
            S[s0 + i] = v
            i += 1
        end
    end
    return nothing
end

function _mtl5_rankk_generic_parallel!(
    S::Vector{T},
    abuf::Vector{T},
    aoff::Int,
    m::Int,
    w::Int,
    ldl::Bool,
    dbuf::Vector{T},
    doff::Int,
) where {T}
    _parfor_chunks(m, true; min_elems=8) do t, lo, hi
        local c
        c = Vector{T}(undef, w)
        return _mtl5_rankk_generic_range!(S, abuf, aoff, m, w, ldl, dbuf, doff, c, lo, hi)
    end
    return nothing
end

function _mtl5_rankk_generic!(
    S::Vector{T},
    abuf::Vector{T},
    aoff::Int,
    m::Int,
    w::Int,
    ldl::Bool,
    dbuf::Vector{T},
    doff::Int,
    coeff::Vector{T};
    enabled::Bool=false,
) where {T}
    if enabled && Threads.nthreads() > 1 && m >= 128 && m * w >= (1 << 18)
        _mtl5_rankk_generic_parallel!(S, abuf, aoff, m, w, ldl, dbuf, doff)
    else
        _mtl5_rankk_generic_range!(S, abuf, aoff, m, w, ldl, dbuf, doff, coeff, 1, m)
    end
    return nothing
end

function _mtl5_scatter_cols_range!(
    dbuf::Vector{T},
    obuf::Vector{T},
    S::Vector{T},
    E,
    EK,
    map_src::Vector{Int},
    map_dst::Vector{Int},
    p0::Int,
    p1::Int,
    h::Int,
    g::Int,
    kp0::Int,
    has_off::Bool,
    contig::Bool,
    d0::Int,
    o0::Int,
    fK::Int,
    wK::Int,
    mK::Int,
    m::Int,
    cfirst::Int,
    clast::Int,
) where {T}
    @inbounds for c in cfirst:clast
        r2 = E[c]
        c2 = r2 - fK + 1
        dcol = d0 + (c2 - 1) * wK
        scol = (c - 1) * m
        if contig
            len = p1 - c
            r0 = r2 - fK
            @simd for t in 0:(len - 1)
                dbuf[dcol + r0 + t] -= S[scol + c + t]
            end
        else
            for ii in c:(p1 - 1)
                dbuf[dcol + (E[ii] - fK)] -= S[scol + ii]
            end
        end
        if has_off
            ocol = o0 + (c2 - 1) * mK - 1
            if g > 1
                for t in 1:h
                    obuf[ocol + map_dst[t]] -= S[scol + map_src[t]]
                end
            else
                kp = kp0
                ii = p1
                while ii <= m && kp <= mK
                    r1 = E[ii]
                    ek = EK[kp]
                    if ek == r1
                        obuf[ocol + kp] -= S[scol + ii]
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
    end
    return nothing
end

function _mtl5_scatter_parallel!(
    dbuf::Vector{T},
    obuf::Vector{T},
    S::Vector{T},
    E,
    EK,
    map_src::Vector{Int},
    map_dst::Vector{Int},
    p0::Int,
    p1::Int,
    h::Int,
    g::Int,
    kp0::Int,
    has_off::Bool,
    contig::Bool,
    d0::Int,
    o0::Int,
    fK::Int,
    wK::Int,
    mK::Int,
    m::Int,
) where {T}
    _parfor_chunks(g, true; min_elems=4) do t, lo, hi
        return _mtl5_scatter_cols_range!(
            dbuf,
            obuf,
            S,
            E,
            EK,
            map_src,
            map_dst,
            p0,
            p1,
            h,
            g,
            kp0,
            has_off,
            contig,
            d0,
            o0,
            fK,
            wK,
            mK,
            m,
            p0 + lo - 1,
            p0 + hi - 1,
        )
    end
    return nothing
end

# Scatter the lower triangle of the tight flat m×m Schur complement S into the
# packed diag/offdiag ancestor blocks. Process one target supernode run at a
# time; resolve its block bases and off-diagonal row map once per run.
function _mtl5_scatter!(
    dbuf::Vector{T},
    obuf::Vector{T},
    diagptr::Vector{Int},
    offptr::Vector{Int},
    firstcol::Vector{Int},
    lastcol::Vector{Int},
    col2super::Vector{Int},
    extrows,
    touched::BitVector,
    E,
    m::Int,
    S::Vector{T},
    map_src::Vector{Int},
    map_dst::Vector{Int};
    enabled::Bool=false,
) where {T}
    m == 0 && return nothing
    p0 = 1
    @inbounds while p0 <= m
        K = col2super[E[p0]]
        fK = firstcol[K]
        lK = lastcol[K]
        wK = lK - fK + 1
        p1 = p0 + 1
        while p1 <= m && E[p1] <= lK
            p1 += 1
        end
        EK = extrows[K]
        mK = length(EK)
        kp0 = mK + 1
        if p1 <= m && mK > 0
            target = E[p1]
            lo = 1
            hi = mK + 1
            while lo < hi
                mid = (lo + hi) >>> 1
                if EK[mid] < target
                    lo = mid + 1
                else
                    hi = mid
                end
            end
            kp0 = lo
        end
        has_off = p1 <= m && mK > 0 && kp0 <= mK
        g = p1 - p0
        efirst = E[p0]
        elast = E[p1 - 1]
        contig = (elast - efirst + 1 == g)

        # Build the off-diagonal row map once for the whole run (the strict
        # upper rows p1:m are identical for every column in this run).
        h = 0
        if has_off && g > 1
            kp = kp0
            ii = p1
            while ii <= m && kp <= mK
                r1 = E[ii]
                ek = EK[kp]
                if ek == r1
                    h += 1
                    map_src[h] = ii
                    map_dst[h] = kp
                    ii += 1
                    kp += 1
                elseif ek < r1
                    kp += 1
                else
                    ii += 1
                end
            end
        end

        if !touched[K]
            _mtl5_zero_range!(dbuf, diagptr[K], diagptr[K + 1] - 1)
            _mtl5_zero_range!(obuf, offptr[K], offptr[K + 1] - 1)
            touched[K] = true
        end
        d0 = diagptr[K]
        o0 = offptr[K]
        if enabled && Threads.nthreads() > 1 && g >= 128 && g * g >= 262_144
            _mtl5_scatter_parallel!(
                dbuf,
                obuf,
                S,
                E,
                EK,
                map_src,
                map_dst,
                p0,
                p1,
                h,
                g,
                kp0,
                has_off,
                contig,
                d0,
                o0,
                fK,
                wK,
                mK,
                m,
            )
        else
            _mtl5_scatter_cols_range!(
                dbuf,
                obuf,
                S,
                E,
                EK,
                map_src,
                map_dst,
                p0,
                p1,
                h,
                g,
                kp0,
                has_off,
                contig,
                d0,
                o0,
                fK,
                wK,
                mK,
                m,
                p0,
                p1 - 1,
            )
        end
        p0 = p1
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Main factorization
# ---------------------------------------------------------------------------

function _mtl5_factorize(
    style::AbstractFactorStyle,
    Ap::SparseMatrixCSC{T},
    sym::SymbolicFactor,
    p::Vector{Int},
    check,
    blas::Symbol=:auto;
    enabled::Bool=false,
) where {T}
    n = sym.n

    setup = children_setup(sym)
    firstcol = setup.firstcol
    lastcol = setup.lastcol
    extrows = setup.extrows
    ns = length(firstcol)
    col2super = sym.col2super

    dbuf, obuf, diagptr, offptr = _mtl5_buffers(firstcol, lastcol, extrows, T)
    touched = falses(ns)
    maxm = 0
    maxw = 0
    for j in 1:ns
        length(extrows[j]) > maxm && (maxm = length(extrows[j]))
        wj = lastcol[j] - firstcol[j] + 1
        wj > maxw && (maxw = wj)
    end
    isldl = style isa LdltStyle
    ldl_convert = isldl && maxw > 8 && (T === Float64 || T === Float32)
    ldl_backup = ldl_convert ? _bump_matrix_raw_strided!(T, maxw, maxw) : nothing
    dwork = isldl ? Vector{T}(undef, maxw) : T[]
    workbuf = isldl ? _acquire_scratch(T, :chol_work, maxm * maxw) : T[]
    work = if (isldl && maxm > 0 && maxw > 0)
        # Alias pooled scratch only for isbits scalars; boxed ones (BigFloat)
        # would bypass the GC write barrier.
        if isbitstype(T)
            unsafe_wrap(Array, pointer(workbuf), (maxm, maxw))
        else
            Matrix{T}(undef, maxm, maxw)
        end
    else
        Matrix{T}(undef, 0, 0)
    end
    # Tight flat Schur-complement workspace (m×m per panel, stride m); only the
    # lower triangle is written before being read, so no zero-fill is needed.
    S = maxm > 0 ? _bump_vector_raw_strided!(T, maxm * maxm) : T[]
    map_src = Vector{Int}(undef, maxm + 1)
    map_dst = Vector{Int}(undef, maxm + 1)
    cposbuf = Vector{Int}(undef, maxm + 1)
    dstbuf = Vector{Int}(undef, maxm + 1)
    coeff = Vector{T}(undef, maxw + 1)

    GC.@preserve workbuf begin
        _with_blas(_mtl5_blas_single(blas, enabled)) do
            for j in 1:ns
                f = firstcol[j]
                l = lastcol[j]
                E = extrows[j]
                m = length(E)
                w = l - f + 1
                doff = diagptr[j]
                ooff = offptr[j]

                if !touched[j]
                    _mtl5_zero_range!(dbuf, doff, diagptr[j + 1] - 1)
                    _mtl5_zero_range!(obuf, ooff, offptr[j + 1] - 1)
                    touched[j] = true
                end
                _mtl5_diag_lower_flat!(dbuf, doff, Ap, f, l, w)
                _mtl5_offdiag_block_flat!(obuf, ooff, Ap, E, f, l, m, w)

                # Diagonal block factorization.
                if style isa CholStyle
                    if _use_host_blas(T) && w >= _CHOL_HOST_MIN
                        Dd = unsafe_wrap(Array, pointer(dbuf, doff), (w, w))
                        GC.@preserve dbuf begin
                            chol_lower!(Dd; check=check)
                        end
                    else
                        _mtl5_chol_lower_flat!(dbuf, doff, w, check)
                    end
                else
                    if ldl_backup === nothing
                        _mtl5_ldlt_diag_factor!(dbuf, doff, w)
                    else
                        _mtl5_ldlt_diag_convert!(dbuf, doff, w, ldl_backup::Matrix{T})
                    end
                end

                if m > 0
                    # Off-diagonal solve.
                    if _offdiag_host_gate(T, m, w)
                        Dd = unsafe_wrap(Array, pointer(dbuf, doff), (w, w))
                        Doff = unsafe_wrap(Array, pointer(obuf, ooff), (m, w))
                        GC.@preserve dbuf obuf begin
                            if style isa CholStyle
                                offdiag_solve!(Doff, Dd)
                            else
                                offdiag_solve_ldl!(Doff, Dd)
                            end
                        end
                    elseif style isa CholStyle
                        _mtl5_offdiag_solve_flat!(obuf, ooff, dbuf, doff, m, w)
                    else
                        _mtl5_offdiag_solve_ldl_flat!(obuf, ooff, dbuf, doff, m, w)
                    end

                    # Schur complement (lower triangle) + scatter.
                    if w <= 4
                        _mtl5_scatter_fused_small!(
                            dbuf,
                            obuf,
                            diagptr,
                            offptr,
                            firstcol,
                            lastcol,
                            col2super,
                            extrows,
                            touched,
                            E,
                            m,
                            w,
                            ooff,
                            doff,
                            isldl,
                            map_src,
                            map_dst,
                        )
                    elseif w <= 64
                        if isldl
                            for k in 1:w
                                dwork[k] = real(dbuf[doff + (k - 1) * (w + 1)])
                            end
                        end
                        _mtl5_fused_micro!(
                            dbuf,
                            obuf,
                            diagptr,
                            offptr,
                            firstcol,
                            lastcol,
                            col2super,
                            extrows,
                            touched,
                            E,
                            m,
                            w,
                            ooff,
                            dwork,
                            isldl,
                            cposbuf,
                            dstbuf,
                            coeff,
                        )
                    else
                        if style isa CholStyle
                            if _use_host_blas(T) &&
                                m > _BLAS_MIN &&
                                m * m * w >= _RANKK_HOST_MIN_WORK
                                Sv = unsafe_wrap(Array, pointer(S), (m, m))
                                Doff = unsafe_wrap(Array, pointer(obuf, ooff), (m, w))
                                GC.@preserve S obuf Sv Doff begin
                                    symm_rankk_update!(Sv, Doff, one(T), zero(T))
                                end
                            else
                                _mtl5_rankk_generic!(
                                    S,
                                    obuf,
                                    ooff,
                                    m,
                                    w,
                                    false,
                                    dbuf,
                                    doff,
                                    coeff;
                                    enabled=enabled,
                                )
                            end
                        else
                            if _use_host_blas(T) && m > _BLAS_MIN && m * w >= 1024
                                for k in 1:w
                                    dwork[k] = dbuf[doff + (k - 1) * (w + 1)]
                                end
                                Sv = unsafe_wrap(Array, pointer(S), (m, m))
                                Doff = unsafe_wrap(Array, pointer(obuf, ooff), (m, w))
                                dvec = view(dwork, 1:w)
                                GC.@preserve S obuf dwork work Sv Doff dvec begin
                                    rankk_d_update!(
                                        Sv, Doff, dvec, one(T), zero(T); work=work
                                    )
                                end
                            else
                                _mtl5_rankk_generic!(
                                    S,
                                    obuf,
                                    ooff,
                                    m,
                                    w,
                                    true,
                                    dbuf,
                                    doff,
                                    coeff;
                                    enabled=enabled,
                                )
                            end
                        end
                        _mtl5_scatter!(
                            dbuf,
                            obuf,
                            diagptr,
                            offptr,
                            firstcol,
                            lastcol,
                            col2super,
                            extrows,
                            touched,
                            E,
                            m,
                            S,
                            map_src,
                            map_dst;
                            enabled=enabled,
                        )
                    end
                end
            end
        end
    end # GC.@preserve workbuf

    _release_bump_buffer!()
    isldl && _release_scratch!(T, :chol_work, workbuf)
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

function _mtl5_ldlt_diag_factor!(dbuf::Vector{T}, doff::Int, w::Int) where {T}
    if _use_host_blas(T) && w >= _CHOL_HOST_MIN
        Dd = unsafe_wrap(Array, pointer(dbuf, doff), (w, w))
        GC.@preserve dbuf begin
            ldl_lower!(Dd)
        end
    else
        _mtl5_ldl_lower_flat!(dbuf, doff, w)
    end
    return nothing
end

function _mtl5_ldlt_diag_convert!(
    dbuf::Vector{T}, doff::Int, w::Int, backup::Matrix{T}
) where {T}
    if w > 8
        Dd = unsafe_wrap(Array, pointer(dbuf, doff), (w, w))
        pos = true
        @inbounds for j in 1:w
            dj = Dd[j, j]
            if !(dj > 0) || !isfinite(dj)
                pos = false
                break
            end
        end
        if pos
            @inbounds for j in 1:w
                for i in j:w
                    backup[i, j] = Dd[i, j]
                end
            end
            ok = true
            GC.@preserve dbuf begin
                try
                    chol_lower!(Dd; check=true)
                catch err
                    err isa PosDefException || rethrow()
                    ok = false
                end
            end
            if ok
                @inbounds for j in 1:w
                    dj = Dd[j, j]
                    Dd[j, j] = dj * dj
                    invd = inv(dj)
                    for i in (j + 1):w
                        Dd[i, j] *= invd
                    end
                end
                return nothing
            end
            @inbounds for j in 1:w
                for i in j:w
                    Dd[i, j] = backup[i, j]
                end
            end
        end
    end
    return _mtl5_ldlt_diag_factor!(dbuf, doff, w)
end

_mtl5_diag_factor!(::CholStyle, Dd, check) = chol_lower!(Dd; check=check)
_mtl5_diag_factor!(::LdltStyle, Dd, check) = ldl_lower!(Dd)

_mtl5_offdiag_solve!(::CholStyle, Doff, Dd) = offdiag_solve!(Doff, Dd)
_mtl5_offdiag_solve!(::LdltStyle, Doff, Dd) = offdiag_solve_ldl!(Doff, Dd)

_mtl5_factor_type(::CholStyle) = Mtl5Factor
_mtl5_factor_type(::LdltStyle) = LdltFactor
