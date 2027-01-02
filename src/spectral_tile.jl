# Cache-tiled real Schur QR.  The Francis 3x3 bulge-chasing update alternates
# row and column sweeps across the Hessenberg matrix; storing H in 8x8
# row-major tiles keeps both sweeps resident in cache with contiguous row
# segments and short-stride column walks.

@inline _t8_idx(nt::Int, i::Int, j::Int) =
    ((i >> 3) * nt + (j >> 3)) * 64 + ((i & 7) << 3) + (j & 7) + 1

@inline function _t8_get(D::Vector{R}, nt::Int, i::Int, j::Int) where {R<:Real}
    @inbounds return D[_t8_idx(nt, i, j)]
end
@inline function _t8_set!(D::Vector{R}, nt::Int, i::Int, j::Int, v::R) where {R<:Real}
    @inbounds D[_t8_idx(nt, i, j)] = v
    return nothing
end

function _t8_from_matrix(H::Matrix{R}) where {R<:Real}
    n = size(H, 1)
    nt = (n + 7) >> 3
    D = zeros(R, nt * nt * 64)
    @inbounds for j in 1:n, i in 1:n
        D[_t8_idx(nt, i - 1, j - 1)] = H[i, j]
    end
    return D, nt
end

function _t8_to_matrix!(H::Matrix{R}, D::Vector{R}, nt::Int) where {R<:Real}
    n = size(H, 1)
    @inbounds for j in 1:n, i in 1:n
        H[i, j] = D[_t8_idx(nt, i - 1, j - 1)]
    end
    return nothing
end

# rows r0,r0+1,(r0+2) across columns cs:ce-1
function _t8_rows3!(
    D::Vector{R}, nt::Int, r0::Int, v2::R, v3::R, t1::R, t2::R, t3::R, cs::Int, ce::Int
) where {R<:Real}
    cs >= ce && return nothing
    r1 = r0 + 1
    r2 = r0 + 2
    @inbounds for bj in (cs >> 3):((ce - 1) >> 3)
        j0 = max(cs, bj << 3)
        j1 = min(ce, (bj + 1) << 3)
        len = j1 - j0
        co = j0 & 7
        p0 = (((r0 >> 3) * nt + bj) << 6) + ((r0 & 7) << 3) + co + 1
        p1 = (((r1 >> 3) * nt + bj) << 6) + ((r1 & 7) << 3) + co + 1
        p2 = (((r2 >> 3) * nt + bj) << 6) + ((r2 & 7) << 3) + co + 1
        @simd for q in 0:(len - 1)
            s = D[p0 + q] + v2 * D[p1 + q] + v3 * D[p2 + q]
            D[p0 + q] -= s * t1
            D[p1 + q] -= s * t2
            D[p2 + q] -= s * t3
        end
    end
    return nothing
end

function _t8_rows2!(
    D::Vector{R}, nt::Int, r0::Int, v2::R, t1::R, t2::R, cs::Int, ce::Int
) where {R<:Real}
    cs >= ce && return nothing
    r1 = r0 + 1
    @inbounds for bj in (cs >> 3):((ce - 1) >> 3)
        j0 = max(cs, bj << 3)
        j1 = min(ce, (bj + 1) << 3)
        len = j1 - j0
        co = j0 & 7
        p0 = (((r0 >> 3) * nt + bj) << 6) + ((r0 & 7) << 3) + co + 1
        p1 = (((r1 >> 3) * nt + bj) << 6) + ((r1 & 7) << 3) + co + 1
        @simd for q in 0:(len - 1)
            s = D[p0 + q] + v2 * D[p1 + q]
            D[p0 + q] -= s * t1
            D[p1 + q] -= s * t2
        end
    end
    return nothing
end

# Contiguous N-lane load of D[p:p+N-1] (caller preserves D).  The column
# kernels below read each row's 2-3 adjacent entries through one such load:
# a loop body holding vector-typed values is never re-vectorized across the
# stride-8 row walk, which LLVM otherwise turns into AVX-512 gathers and
# scatters several times slower than the scalar walk (the native kernels'
# plain loops stay scalar).  The arithmetic is unchanged, element by element.
@inline _t8_vload(::Val{N}, D::Vector{R}, p::Int) where {N,R} =
    unsafe_load(Ptr{NTuple{N,VecElement{R}}}(pointer(D, p)))

# columns c0,c0+1,(c0+2) across rows rs:re-1
function _t8_cols3!(
    D::Vector{R}, nt::Int, c0::Int, v2::R, v3::R, t1::R, t2::R, t3::R, rs::Int, re::Int
) where {R<:Real}
    rs >= re && return nothing
    co = c0 & 7
    GC.@preserve D if co <= 5
        tc = c0 >> 3
        # A 4-lane window inside the tile row: lanes sh..sh+2 hold c0..c0+2.
        sh = co <= 4 ? 0 : 1
        @inbounds for bi in (rs >> 3):((re - 1) >> 3)
            rr0 = max(rs, bi << 3)
            rr1 = min(re, (bi + 1) << 3)
            len = rr1 - rr0
            p0 = ((bi * nt + tc) << 6) + ((rr0 & 7) << 3) + co + 1
            for q in 0:(len - 1)
                p = p0 + q * 8
                w = _t8_vload(Val(4), D, p - sh)
                x0 = w[sh + 1].value
                x1 = w[sh + 2].value
                x2 = w[sh + 3].value
                s = x0 + v2 * x1 + v3 * x2
                D[p] = x0 - s * t1
                D[p + 1] = x1 - s * t2
                D[p + 2] = x2 - s * t3
            end
        end
    elseif co == 6
        # c0, c0+1 end this tile row; c0+2 starts the next tile's row.
        @inbounds for r in rs:(re - 1)
            p0 = _t8_idx(nt, r, c0)
            p2 = _t8_idx(nt, r, c0 + 2)
            w = _t8_vload(Val(2), D, p0)
            x0 = w[1].value
            x1 = w[2].value
            x2 = D[p2]
            s = x0 + v2 * x1 + v3 * x2
            D[p0] = x0 - s * t1
            D[p0 + 1] = x1 - s * t2
            D[p2] = x2 - s * t3
        end
    else
        @inbounds for r in rs:(re - 1)
            p0 = _t8_idx(nt, r, c0)
            p1 = _t8_idx(nt, r, c0 + 1)
            w = _t8_vload(Val(2), D, p1)
            x0 = D[p0]
            x1 = w[1].value
            x2 = w[2].value
            s = x0 + v2 * x1 + v3 * x2
            D[p0] = x0 - s * t1
            D[p1] = x1 - s * t2
            D[p1 + 1] = x2 - s * t3
        end
    end
    return nothing
end

function _t8_cols2!(
    D::Vector{R}, nt::Int, c0::Int, v2::R, t1::R, t2::R, rs::Int, re::Int
) where {R<:Real}
    rs >= re && return nothing
    GC.@preserve D if (c0 & 7) <= 6
        tc = c0 >> 3
        co = c0 & 7
        @inbounds for bi in (rs >> 3):((re - 1) >> 3)
            rr0 = max(rs, bi << 3)
            rr1 = min(re, (bi + 1) << 3)
            len = rr1 - rr0
            p0 = ((bi * nt + tc) << 6) + ((rr0 & 7) << 3) + co + 1
            for q in 0:(len - 1)
                p = p0 + q * 8
                w = _t8_vload(Val(2), D, p)
                x0 = w[1].value
                x1 = w[2].value
                s = x0 + v2 * x1
                D[p] = x0 - s * t1
                D[p + 1] = x1 - s * t2
            end
        end
    else
        @inbounds for r in rs:(re - 1)
            p0 = _t8_idx(nt, r, c0)
            p1 = _t8_idx(nt, r, c0 + 1)
            x0 = D[p0]
            x1 = D[p1]
            s = x0 + v2 * x1
            D[p0] = x0 - s * t1
            D[p1] = x1 - s * t2
        end
    end
    return nothing
end

# Pair of rows (r0,r0+1), columns cs:ce-1: [x;y] -> [c*x+s*y; c*y-s*x].
function _t8_pair_rows!(
    D::Vector{R}, nt::Int, r0::Int, cs::Int, ce::Int, c::R, s::R
) where {R<:Real}
    cs >= ce && return nothing
    r1 = r0 + 1
    @inbounds for bj in (cs >> 3):((ce - 1) >> 3)
        j0 = max(cs, bj << 3)
        j1 = min(ce, (bj + 1) << 3)
        len = j1 - j0
        co = j0 & 7
        p0 = (((r0 >> 3) * nt + bj) << 6) + ((r0 & 7) << 3) + co + 1
        p1 = (((r1 >> 3) * nt + bj) << 6) + ((r1 & 7) << 3) + co + 1
        @simd for q in 0:(len - 1)
            a = D[p0 + q]
            b = D[p1 + q]
            D[p0 + q] = c * a + s * b
            D[p1 + q] = c * b - s * a
        end
    end
    return nothing
end

function _t8_pair_cols!(
    D::Vector{R}, nt::Int, c0::Int, rs::Int, re::Int, c::R, s::R
) where {R<:Real}
    rs >= re && return nothing
    GC.@preserve D if (c0 & 7) <= 6
        tc = c0 >> 3
        co = c0 & 7
        @inbounds for bi in (rs >> 3):((re - 1) >> 3)
            rr0 = max(rs, bi << 3)
            rr1 = min(re, (bi + 1) << 3)
            len = rr1 - rr0
            p0 = ((bi * nt + tc) << 6) + ((rr0 & 7) << 3) + co + 1
            for q in 0:(len - 1)
                p = p0 + q * 8
                w = _t8_vload(Val(2), D, p)
                a = w[1].value
                b = w[2].value
                D[p] = c * a + s * b
                D[p + 1] = c * b - s * a
            end
        end
    else
        @inbounds for r in rs:(re - 1)
            p0 = _t8_idx(nt, r, c0)
            p1 = _t8_idx(nt, r, c0 + 1)
            a = D[p0]
            b = D[p1]
            D[p0] = c * a + s * b
            D[p1] = c * b - s * a
        end
    end
    return nothing
end

@inline function _s_real_shiftcolumn_tiled!(
    D::Vector{R}, nt::Int, i0::Int, nr::Int, v::Vector{R}, s1r::R, s1i::R, s2r::R, s2i::R
) where {R<:Real}
    @inbounds if nr == 2
        h00 = _t8_get(D, nt, i0, i0)
        h01 = _t8_get(D, nt, i0, i0 + 1)
        h10 = _t8_get(D, nt, i0 + 1, i0)
        h11 = _t8_get(D, nt, i0 + 1, i0 + 1)
        s = abs(h00 - s2r) + abs(s2i) + abs(h10)
        if iszero(s)
            v[1] = zero(R)
            v[2] = zero(R)
        else
            h10s = h10 / s
            v[1] = h10s * h01 + (h00 - s1r) * ((h00 - s2r) / s) - s1i * (s2i / s)
            v[2] = h10s * (h00 + h11 - s1r - s2r)
        end
    else
        h00 = _t8_get(D, nt, i0, i0)
        h01 = _t8_get(D, nt, i0, i0 + 1)
        h02 = _t8_get(D, nt, i0, i0 + 2)
        h10 = _t8_get(D, nt, i0 + 1, i0)
        h11 = _t8_get(D, nt, i0 + 1, i0 + 1)
        h12 = _t8_get(D, nt, i0 + 1, i0 + 2)
        h20 = _t8_get(D, nt, i0 + 2, i0)
        h21 = _t8_get(D, nt, i0 + 2, i0 + 1)
        h22 = _t8_get(D, nt, i0 + 2, i0 + 2)
        s = abs(h00 - s2r) + abs(s2i) + abs(h10) + abs(h20)
        if iszero(s)
            v[1] = zero(R)
            v[2] = zero(R)
            v[3] = zero(R)
        else
            h10s = h10 / s
            h20s = h20 / s
            v[1] =
                (h00 - s1r) * ((h00 - s2r) / s) - s1i * (s2i / s) + h01 * h10s + h02 * h20s
            v[2] = h10s * (h00 + h11 - s1r - s2r) + h12 * h20s
            v[3] = h20s * (h00 + h22 - s1r - s2r) + h21 * h10s
        end
    end
    return nothing
end

function _s_real_schur_qr_tiled!(H::Matrix{R}, Z::Union{Nothing,Matrix{R}}) where {R<:Real}
    ftz = _s_ftz_enter(H, 1)
    try
        return _s_real_schur_qr_tiled_sweep!(H, Z)
    finally
        _s_ftz_leave(ftz)
    end
end

function _s_real_schur_qr_tiled_sweep!(
    H::Matrix{R}, Z::Union{Nothing,Matrix{R}}
) where {R<:Real}
    n = size(H, 1)
    want_z = Z !== nothing
    if want_z
        fill!(Z, zero(R))
        @inbounds for i in 1:n
            Z[i, i] = one(R)
        end
    end
    n <= 1 && return nothing
    D, nt = _t8_from_matrix(H)
    epsR = eps(R)
    small_num = floatmin(R) / epsR
    dat1 = convert(R, 0.75)
    dat2 = convert(R, -0.4375)
    maxit = 30 * max(10, n)
    k_defl = 0
    istop = n
    istart = 0
    v = Vector{R}(undef, 3)
    # As in LAPACK's dlahqr, `maxit` bounds the iterations spent on each
    # deflation (reset when a 1x1 or 2x2 block splits off); running out is an
    # error rather than an unconverged Schur form.
    its = 0
    converged = false
    @inbounds while true
        if istart + 1 >= istop
            converged = true
            break
        end
        for i in (istop - 1):-1:(istart + 1)
            a_sub = _t8_get(D, nt, i, i - 1)
            if abs(a_sub) < small_num
                _t8_set!(D, nt, i, i - 1, zero(R))
                istart = i
                break
            end
            tst = abs(_t8_get(D, nt, i - 1, i - 1)) + abs(_t8_get(D, nt, i, i))
            if iszero(tst)
                if i >= 2
                    tst += abs(_t8_get(D, nt, i - 1, i - 2))
                end
                if i + 2 <= n
                    tst += abs(_t8_get(D, nt, i + 1, i))
                end
            end
            if abs(a_sub) <= epsR * tst
                ab = max(abs(a_sub), abs(_t8_get(D, nt, i - 1, i)))
                ba = min(abs(a_sub), abs(_t8_get(D, nt, i - 1, i)))
                dd = _t8_get(D, nt, i, i) - _t8_get(D, nt, i - 1, i - 1)
                di = _t8_get(D, nt, i, i)
                aa = max(abs(di), abs(dd))
                bb = min(abs(di), abs(dd))
                s = aa + ab
                if ba * (ab / s) <= max(small_num, epsR * (bb * (aa / s)))
                    _t8_set!(D, nt, i, i - 1, zero(R))
                    istart = i
                    break
                end
            end
        end
        if istart + 2 >= istop
            if istart + 1 == istop
                k_defl = 0
                its = 0
                istop = istart
                istart = 0
                continue
            elseif istart + 2 == istop
                i = istart + 1
                a = _t8_get(D, nt, i - 1, i - 1)
                b = _t8_get(D, nt, i - 1, i)
                cc = _t8_get(D, nt, i, i - 1)
                d = _t8_get(D, nt, i, i)
                a, b, cc, d, s1r, s1i, s2r, s2i, cs, sn = _s_real_schur22(a, b, cc, d)
                _t8_set!(D, nt, i - 1, i - 1, a)
                _t8_set!(D, nt, i - 1, i, b)
                _t8_set!(D, nt, i, i - 1, cc)
                _t8_set!(D, nt, i, i, d)
                if want_z
                    if i + 2 <= n
                        _t8_pair_rows!(D, nt, i - 1, i + 1, n, cs, sn)
                    end
                    if i > 1
                        _t8_pair_cols!(D, nt, i - 1, 0, i - 1, cs, sn)
                    end
                end
                if want_z
                    _s_real_rot_right!(Z, 1, n, i, i + 1, cs, sn)
                end
                k_defl = 0
                its = 0
                istop = istart
                istart = 0
                continue
            end
        end
        # Budget check only before a sweep, so a deflation found after the
        # last allowed sweep still counts as convergence.
        its >= maxit && break
        its += 1
        k_defl += 1
        a00, a01, a10, a11 = if k_defl % 10 == 0
            s = abs(_t8_get(D, nt, istop - 1, istop - 2))
            if istop > 2
                s += abs(_t8_get(D, nt, istop - 2, istop - 3))
            end
            vv = dat1 * s + _t8_get(D, nt, istop - 1, istop - 1)
            (vv, dat2 * s, s, vv)
        else
            (
                _t8_get(D, nt, istop - 2, istop - 2),
                _t8_get(D, nt, istop - 2, istop - 1),
                _t8_get(D, nt, istop - 1, istop - 2),
                _t8_get(D, nt, istop - 1, istop - 1),
            )
        end
        s1, s2 = _s_real_eig22(a00, a01, a10, a11)
        if iszero(s1[2]) && iszero(s2[2])
            if abs(s1[1] - _t8_get(D, nt, istop - 1, istop - 1)) <=
                abs(s2[1] - _t8_get(D, nt, istop - 1, istop - 1))
                s2 = s1
            else
                s1 = s2
            end
        end
        istart2 = istart
        if istart + 3 < istop
            for i in (istop - 3):-1:(istart + 1)
                _s_real_shiftcolumn_tiled!(D, nt, i, 3, v, s1[1], s1[2], s2[1], s2[2])
                beta, t1 = _s_larfg!(pointer(v), 3)
                refsum = t1 * _t8_get(D, nt, i, i - 1) + v[2] * _t8_get(D, nt, i + 1, i - 1)
                if abs(_t8_get(D, nt, i + 1, i - 1) - refsum * v[2]) + abs(refsum * v[3]) <=
                    epsR * (
                    abs(_t8_get(D, nt, i, i - 1)) +
                    abs(_t8_get(D, nt, i, i + 1)) +
                    abs(_t8_get(D, nt, i + 1, i + 2))
                )
                    istart2 = i
                    break
                end
            end
        end
        # Without Z only the eigenvalues are wanted: as LAPACK dlahqr with
        # wantt = false, the sweep touches only the active window
        # [istart, istop).  Entries coupling it to the rest of H never affect
        # the eigenvalues of the block-triangular matrix.
        row_end = want_z ? n : istop
        col_start = want_z ? 0 : istart
        i = istart2
        while i <= istop - 2
            nr = min(3, istop - i)
            if i == istart2
                _s_real_shiftcolumn_tiled!(D, nt, i, nr, v, s1[1], s1[2], s2[1], s2[2])
                beta, t1 = _s_larfg!(pointer(v), nr)
                if i > istart
                    _t8_set!(D, nt, i, i - 1, _t8_get(D, nt, i, i - 1) * (one(R) - t1))
                end
            else
                v[1] = _t8_get(D, nt, i, i - 1)
                v[2] = _t8_get(D, nt, i + 1, i - 1)
                if nr == 3
                    v[3] = _t8_get(D, nt, i + 2, i - 1)
                end
                beta, t1 = _s_larfg!(pointer(v), nr)
                _t8_set!(D, nt, i, i - 1, beta)
                _t8_set!(D, nt, i + 1, i - 1, zero(R))
                if nr == 3
                    _t8_set!(D, nt, i + 2, i - 1, zero(R))
                end
            end
            v2 = v[2]
            t2 = t1 * v2
            v3 = nr == 3 ? v[3] : zero(R)
            t3 = t1 * v3
            if nr == 3
                _t8_rows3!(D, nt, i, v2, v3, t1, t2, t3, i, row_end)
                _t8_cols3!(D, nt, i, v2, v3, t1, t2, t3, col_start, min(i + 4, istop))
            else
                _t8_rows2!(D, nt, i, v2, t1, t2, i, row_end)
                _t8_cols2!(D, nt, i, v2, t1, t2, col_start, min(i + 3, istop))
            end
            if want_z
                if nr == 3
                    @simd for j in 1:n
                        s = Z[j, i + 1] + v2 * Z[j, i + 2] + v3 * Z[j, i + 3]
                        Z[j, i + 1] -= s * t1
                        Z[j, i + 2] -= s * t2
                        Z[j, i + 3] -= s * t3
                    end
                else
                    @simd for j in 1:n
                        s = Z[j, i + 1] + v2 * Z[j, i + 2]
                        Z[j, i + 1] -= s * t1
                        Z[j, i + 2] -= s * t2
                    end
                end
            end
            i += 1
        end
    end
    converged || error("eigen: real Schur QR did not converge")
    _t8_to_matrix!(H, D, nt)
    return nothing
end
