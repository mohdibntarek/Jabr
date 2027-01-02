# Real general eigenvalue support: real Hessenberg reduction followed by the
# Francis double-shift QR iteration (real Schur form), then conversion of the
# 2x2 diagonal blocks to complex Schur form for the shared triangular
# eigenvector back-substitution.  The Francis QR step follows the LAPACK
# xLAHQR / faer-rs real_schur formulation (3x3 Householder bulge chasing).

@inline function _s_real_eig22(a00::R, a01::R, a10::R, a11::R) where {R<:Real}
    s = abs(a00) + abs(a01) + abs(a10) + abs(a11)
    iszero(s) && return (zero(R), zero(R)), (zero(R), zero(R))
    a00 /= s
    a01 /= s
    a10 /= s
    a11 /= s
    tr = (a00 + a11) * convert(R, 0.5)
    det = abs2(a00 - tr) + a01 * a10
    if det >= zero(R)
        rtdisc = sqrt(det)
        return (s * (tr + rtdisc), zero(R)), (s * (tr - rtdisc), zero(R))
    else
        rtdisc = sqrt(-det)
        re = s * tr
        im = s * rtdisc
        return (re, im), (re, -im)
    end
end

function _s_real_schur22(a0::R, b0::R, c0::R, d0::R) where {R<:Real}
    half = convert(R, 0.5)
    epsR = eps(R)
    safmin = floatmin(R)
    safmn2 = sqrt(safmin / epsR)
    safmx2 = inv(safmn2)
    a, b, c, d = a0, b0, c0, d0
    if iszero(c)
        cs = one(R)
        sn = zero(R)
    elseif iszero(b)
        cs = zero(R)
        sn = one(R)
        a, d = d, a
        b = -c
        c = zero(R)
    elseif a == d && ((b > zero(R)) != (c > zero(R)))
        cs = one(R)
        sn = zero(R)
    else
        temp = a - d
        p = temp * half
        bcmax = max(abs(b), abs(c))
        bcmin = min(abs(b), abs(c))
        if (b > zero(R)) != (c > zero(R))
            bcmin = -bcmin
        end
        scale = max(abs(p), bcmax)
        z = ((p / scale) * p) + ((bcmax / scale) * bcmin)
        if z >= convert(R, 4) * epsR
            tmp = sqrt(scale) * sqrt(z)
            p < zero(R) && (tmp = -tmp)
            z = p + tmp
            a = d + z
            d = d - ((bcmax / z) * bcmin)
            tau = hypot(c, z)
            cs = z / tau
            sn = c / tau
            b = b - c
            c = zero(R)
        else
            sigma = b + c
            for _ in 1:20
                scale = max(abs(temp), abs(sigma))
                if scale >= safmx2
                    sigma *= safmn2
                    temp *= safmn2
                elseif scale <= safmn2
                    sigma *= safmx2
                    temp *= safmx2
                else
                    break
                end
            end
            p = temp * half
            tau = hypot(sigma, temp)
            cs = sqrt((one(R) + abs(sigma) / tau) * half)
            sn = -p / (tau * cs)
            sigma < zero(R) && (sn = -sn)
            aa = a * cs + b * sn
            bb = -a * sn + b * cs
            cc = c * cs + d * sn
            dd = -c * sn + d * cs
            a = aa * cs + cc * sn
            b = bb * cs + dd * sn
            c = -aa * sn + cc * cs
            d = -bb * sn + dd * cs
            temp = (a + d) * half
            a = temp
            d = temp
            if !iszero(c) && !iszero(b) && ((b > zero(R)) == (c > zero(R)))
                sab = sqrt(abs(b))
                sac = sqrt(abs(c))
                p = c > zero(R) ? sab * sac : -sab * sac
                tau = inv(sqrt(abs(b + c)))
                a = temp + p
                d = temp - p
                b = b - c
                c = zero(R)
                cs1 = sab * tau
                sn1 = sac * tau
                temp = cs * cs1 - sn * sn1
                sn = cs * sn1 + sn * cs1
                cs = temp
            end
        end
    end
    if !iszero(c)
        temp = sqrt(abs(b)) * sqrt(abs(c))
        s1 = (a, temp)
        s2 = (d, -temp)
    else
        s1 = (a, zero(R))
        s2 = (d, zero(R))
    end
    return a, b, c, d, s1[1], s1[2], s2[1], s2[2], cs, sn
end

@inline function _s_real_shiftcolumn!(
    H::Matrix{R}, i0::Int, nr::Int, v::Vector{R}, s1r::R, s1i::R, s2r::R, s2i::R
) where {R<:Real}
    @inbounds if nr == 2
        h00 = H[i0, i0]
        h01 = H[i0, i0 + 1]
        h10 = H[i0 + 1, i0]
        h11 = H[i0 + 1, i0 + 1]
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
        h00 = H[i0, i0]
        h01 = H[i0, i0 + 1]
        h02 = H[i0, i0 + 2]
        h10 = H[i0 + 1, i0]
        h11 = H[i0 + 1, i0 + 1]
        h12 = H[i0 + 1, i0 + 2]
        h20 = H[i0 + 2, i0]
        h21 = H[i0 + 2, i0 + 1]
        h22 = H[i0 + 2, i0 + 2]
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

@inline function _s_real_rot_right!(
    M::Matrix{R}, r0::Int, r1::Int, c1::Int, c2::Int, c::R, s::R
) where {R<:Real}
    @inbounds for i in r0:r1
        a = M[i, c1]
        b = M[i, c2]
        M[i, c1] = c * a + s * b
        M[i, c2] = c * b - s * a
    end
    return nothing
end

@inline function _s_real_rows_pair!(
    M::Matrix{R}, r1::Int, r2::Int, c0::Int, c1::Int, c::R, s::R
) where {R<:Real}
    # Apply the right-rotation pair transform to (M[r1,j], M[r2,j]).
    @inbounds for j in c0:c1
        a = M[r1, j]
        b = M[r2, j]
        M[r1, j] = c * a + s * b
        M[r2, j] = c * b - s * a
    end
    return nothing
end

function _s_real_schur_qr!(H::Matrix{R}, Z::Union{Nothing,Matrix{R}}) where {R<:Real}
    ftz = _s_ftz_enter(H, 1)
    try
        return _s_real_schur_qr_sweep!(H, Z)
    finally
        _s_ftz_leave(ftz)
    end
end

function _s_real_schur_qr_sweep!(H::Matrix{R}, Z::Union{Nothing,Matrix{R}}) where {R<:Real}
    n = size(H, 1)
    want_z = Z !== nothing
    if want_z
        fill!(Z, zero(R))
        @inbounds for i in 1:n
            Z[i, i] = one(R)
        end
    end
    n <= 1 && return nothing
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
    while true
        if istart + 1 >= istop
            converged = true
            break
        end
        # Deflation scan from the bottom.
        for i in (istop - 1):-1:(istart + 1)
            @inbounds if abs(H[i + 1, i]) < small_num
                H[i + 1, i] = zero(R)
                istart = i
                break
            end
            @inbounds begin
                tst = abs(H[i, i]) + abs(H[i + 1, i + 1])
                if iszero(tst)
                    if i >= 2
                        tst += abs(H[i, i - 1])
                    end
                    if i + 2 <= n
                        tst += abs(H[i + 2, i + 1])
                    end
                end
                if abs(H[i + 1, i]) <= epsR * tst
                    ab = max(abs(H[i + 1, i]), abs(H[i, i + 1]))
                    ba = min(abs(H[i + 1, i]), abs(H[i, i + 1]))
                    aa = max(abs(H[i + 1, i + 1]), abs(H[i + 1, i + 1] - H[i, i]))
                    bb = min(abs(H[i + 1, i + 1]), abs(H[i + 1, i + 1] - H[i, i]))
                    s = aa + ab
                    if ba * (ab / s) <= max(small_num, epsR * (bb * (aa / s)))
                        H[i + 1, i] = zero(R)
                        istart = i
                        break
                    end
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
                @inbounds begin
                    a = H[i, i]
                    b = H[i, i + 1]
                    c = H[i + 1, i]
                    d = H[i + 1, i + 1]
                    a, b, c, d, s1r, s1i, s2r, s2i, cs, sn = _s_real_schur22(a, b, c, d)
                    H[i, i] = a
                    H[i, i + 1] = b
                    H[i + 1, i] = c
                    H[i + 1, i + 1] = d
                end
                if want_z
                    if i + 2 <= n
                        _s_real_rows_pair!(H, i, i + 1, i + 2, n, cs, sn)
                    end
                    if i > 1
                        _s_real_rot_right!(H, 1, i - 1, i, i + 1, cs, sn)
                    end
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
            s = abs(H[istop, istop - 1])
            if istop > 2
                s += abs(H[istop - 1, istop - 2])
            end
            vv = dat1 * s + H[istop, istop]
            (vv, dat2 * s, s, vv)
        else
            (H[istop - 1, istop - 1], H[istop - 1, istop], H[istop, istop - 1], H[istop, istop])
        end
        s1, s2 = _s_real_eig22(a00, a01, a10, a11)
        if iszero(s1[2]) && iszero(s2[2])
            if abs(s1[1] - H[istop, istop]) <= abs(s2[1] - H[istop, istop])
                s2 = s1
            else
                s1 = s2
            end
        end
        istart2 = istart
        if istart + 3 < istop
            for i in (istop - 3):-1:(istart + 1)
                @inbounds begin
                    _s_real_shiftcolumn!(H, i + 1, 3, v, s1[1], s1[2], s2[1], s2[2])
                    beta, t1 = _s_larfg!(pointer(v), 3)
                    # v now holds [1, tail...] and t1 is LAPACK's tau.
                    refsum = t1 * H[i + 1, i] + v[2] * H[i + 2, i]
                    if abs(H[i + 2, i] - refsum * v[2]) + abs(refsum * v[3]) <=
                        epsR *
                       (abs(H[i + 1, i]) + abs(H[i + 1, i + 2]) + abs(H[i + 2, i + 3]))
                        istart2 = i
                        break
                    end
                end
            end
        end
        # Eigenvalues only (no Z): as dlahqr with wantt = false, keep the
        # sweep inside the active window [istart, istop).
        row_end = want_z ? n : istop
        col_start = want_z ? 1 : istart + 1
        i = istart2
        while i <= istop - 2
            @inbounds nr = min(3, istop - i)
            @inbounds if i == istart2
                _s_real_shiftcolumn!(H, i + 1, nr, v, s1[1], s1[2], s2[1], s2[2])
                beta, t1 = _s_larfg!(pointer(v), nr)
                if i > istart
                    H[i + 1, i] *= (one(R) - t1)
                end
            else
                v[1] = H[i + 1, i]
                v[2] = H[i + 2, i]
                if nr == 3
                    v[3] = H[i + 3, i]
                end
                beta, t1 = _s_larfg!(pointer(v), nr)
                H[i + 1, i] = beta
                H[i + 2, i] = zero(R)
                if nr == 3
                    H[i + 3, i] = zero(R)
                end
            end
            @inbounds begin
                v2 = v[2]
                t2 = t1 * v2
                if nr == 3
                    v3 = v[3]
                    t3 = t1 * v3
                    for j in (i + 1):row_end
                        sum = H[i + 1, j] + v2 * H[i + 2, j] + v3 * H[i + 3, j]
                        H[i + 1, j] -= sum * t1
                        H[i + 2, j] -= sum * t2
                        H[i + 3, j] -= sum * t3
                    end
                    jend = min(i + 4, istop)
                    @simd for j in col_start:jend
                        sum = H[j, i + 1] + v2 * H[j, i + 2] + v3 * H[j, i + 3]
                        H[j, i + 1] -= sum * t1
                        H[j, i + 2] -= sum * t2
                        H[j, i + 3] -= sum * t3
                    end
                    if want_z
                        @simd for j in 1:n
                            sum = Z[j, i + 1] + v2 * Z[j, i + 2] + v3 * Z[j, i + 3]
                            Z[j, i + 1] -= sum * t1
                            Z[j, i + 2] -= sum * t2
                            Z[j, i + 3] -= sum * t3
                        end
                    end
                else
                    for j in (i + 1):row_end
                        sum = H[i + 1, j] + v2 * H[i + 2, j]
                        H[i + 1, j] -= sum * t1
                        H[i + 2, j] -= sum * t2
                    end
                    jend = min(i + 3, istop)
                    @simd for j in col_start:jend
                        sum = H[j, i + 1] + v2 * H[j, i + 2]
                        H[j, i + 1] -= sum * t1
                        H[j, i + 2] -= sum * t2
                    end
                    if want_z
                        @simd for j in 1:n
                            sum = Z[j, i + 1] + v2 * Z[j, i + 2]
                            Z[j, i + 1] -= sum * t1
                            Z[j, i + 2] -= sum * t2
                        end
                    end
                end
            end
            i += 1
        end
    end
    converged || error("eigen: real Schur QR did not converge")
    return nothing
end

# Convert a real quasi-upper-triangular Schur form (with orthogonal Z) to a
# complex upper-triangular Schur form (T, Zc).
# Imaginary part of a 2x2 real Schur block's eigenvalue pair. A standardized
# block has diff = 0 and b*c < 0; there sqrt(|b|)*sqrt(|c|) keeps the pair
# complex even when the product b*c underflows to zero (as in LAPACK dlanv2
# and schurBlockIm in the Zig kernels).
@inline function _s_schur_block_im(diff::R, b::R, c::R) where {R}
    if iszero(diff)
        opposite = (b < zero(R) && c > zero(R)) || (b > zero(R) && c < zero(R))
        return opposite ? sqrt(abs(b)) * sqrt(abs(c)) : zero(R)
    end
    disc = diff * diff + b * c
    return disc < zero(R) ? sqrt(-disc) : zero(R)
end

function _s_real_to_complex_schur(H::Matrix{R}, Z::Matrix{R}) where {R<:Real}
    n = size(H, 1)
    C = Complex{R}
    T = Matrix{C}(undef, n, n)
    Zc = Matrix{C}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        T[i, j] = Complex(H[i, j], zero(R))
        Zc[i, j] = Complex(Z[i, j], zero(R))
    end
    i = 1
    @inbounds while i <= n
        if i < n && !iszero(H[i + 1, i])
            a = H[i, i]
            b = H[i, i + 1]
            cc = H[i + 1, i]
            d = H[i + 1, i + 1]
            tr = (a + d) * convert(R, 0.5)
            im = _s_schur_block_im(a - tr, b, cc)
            lam = Complex(tr, im)
            # Eigenvector of [[a,b],[c,d]] for lam.
            v0 = Complex(-b, zero(R))
            v1 = Complex(a, zero(R)) - lam
            nrm = hypot(abs(v0), abs(v1))
            if iszero(nrm)
                v0 = Complex(d, zero(R)) - lam
                v1 = Complex(-cc, zero(R))
                nrm = hypot(abs(v0), abs(v1))
            end
            if !iszero(nrm)
                invn = inv(nrm)
                v0 *= invn
                v1 *= invn
            else
                v0 = one(C)
                v1 = zero(C)
            end
            cv0 = conj(v0)
            cv1 = conj(v1)
            # Left multiply rows i,i+1 by Q^H.
            for j in i:n
                x = T[i, j]
                y = T[i + 1, j]
                T[i, j] = cv0 * x + cv1 * y
                T[i + 1, j] = -v1 * x + v0 * y
            end
            # Right multiply columns i,i+1 by Q.
            for r in 1:(i + 1)
                x = T[r, i]
                y = T[r, i + 1]
                T[r, i] = x * v0 + y * v1
                T[r, i + 1] = -x * cv1 + y * cv0
            end
            T[i + 1, i] = zero(C)
            # In exact arithmetic the rotation leaves lam and conj(lam) on the
            # diagonal; store them exactly so the pair is conjugate to the bit
            # and matches the values-only path (_s_real_schur_values).
            T[i, i] = lam
            T[i + 1, i + 1] = conj(lam)
            for r in 1:n
                x = Zc[r, i]
                y = Zc[r, i + 1]
                Zc[r, i] = x * v0 + y * v1
                Zc[r, i + 1] = -x * cv1 + y * cv0
            end
            i += 2
        else
            i += 1
        end
    end
    return T, Zc
end

function _s_real_schur_values(H::Matrix{R}) where {R<:Real}
    n = size(H, 1)
    C = Complex{R}
    vals = Vector{C}(undef, n)
    i = 1
    @inbounds while i <= n
        if i < n && !iszero(H[i + 1, i])
            a = H[i, i]
            b = H[i, i + 1]
            cc = H[i + 1, i]
            d = H[i + 1, i + 1]
            tr = (a + d) * convert(R, 0.5)
            im = _s_schur_block_im(a - tr, b, cc)
            vals[i] = Complex(tr, im)
            vals[i + 1] = Complex(tr, -im)
            i += 2
        else
            vals[i] = Complex(H[i, i], zero(R))
            i += 1
        end
    end
    return vals
end

# Eigenvectors of an upper triangular complex Schur factor (normalized columns).
# As in LAPACK ztrevc, small diagonal shifts are floored at smin and columns
# are rescaled if a near-defective block would overflow the substitution.
# Back-substitution components decay geometrically; against unit-norm
# columns their subnormal parts are irrelevant but slow (see `_s_ftz_enter`).
function _s_schur_eigenvectors(T::Matrix{C}) where {C<:Complex}
    ftz = _s_ftz_enter(T, 0)
    try
        return _s_schur_eigenvectors_kernel(T)
    finally
        _s_ftz_leave(ftz)
    end
end

function _s_schur_eigenvectors_kernel(T::Matrix{C}) where {C<:Complex}
    R = real(C)
    n = size(T, 1)
    Y = zeros(C, n, n)
    epsR = eps(R)
    sml = floatmin(R)
    big = sqrt(floatmax(R))
    @inbounds for j in 1:n
        lam = T[j, j]
        smin = max(epsR * (abs(lam) + abs(real(lam))), sml)
        Y[j, j] = one(C)
        for i in (j - 1):-1:1
            s = zero(C)
            for k in (i + 1):j
                s += T[i, k] * Y[k, j]
            end
            den = T[i, i] - lam
            if abs(den) < smin
                den = _f_to_T(C, smin)
            end
            # rescale the column before dividing when |s / den| would exceed
            # big, so the division cannot overflow (as in LAPACK xLATRS).
            as = abs(s)
            if as > abs(den) * big
                invs = inv(as)
                for r in (i + 1):j
                    Y[r, j] *= invs
                end
                s *= invs
            end
            yi = -s / den
            Y[i, j] = yi
            if abs(yi) > big
                mx = zero(R)
                for r in i:j
                    a = abs(Y[r, j])
                    a > mx && (mx = a)
                end
                if mx > zero(R)
                    invm = inv(mx)
                    for r in i:j
                        Y[r, j] *= invm
                    end
                end
            end
        end
        # normalize after scaling by the largest entry so the sum of squares
        # cannot overflow; rows below j are zero.
        mx = zero(R)
        for i in 1:j
            mx = max(mx, abs(Y[i, j]))
        end
        if mx > zero(R) && isfinite(mx)
            nrm = zero(R)
            for i in 1:j
                Y[i, j] /= mx
                nrm += abs2(Y[i, j])
            end
            invn = inv(sqrt(nrm))
            for i in 1:j
                Y[i, j] *= invn
            end
        end
    end
    return Y
end

# Float16 back-substitution sums overflow near n * sqrt(floatmax) = 256n;
# solve in Float32 and round the unit columns back.
function _s_schur_eigenvectors(T::Matrix{ComplexF16})
    return ComplexF16.(_s_schur_eigenvectors(ComplexF32.(T)))
end

function _s_general_eigen_real(
    A::AbstractMatrix{T}; threads::Integer=1, ws=nothing
) where {T<:Real}
    n = size(A, 1)
    R = T
    C = Complex{R}
    wC = _dense_factor_workspace(A, C, nothing, threads)
    if n == 0
        return EigenFactor(C[], _tight_alloc_like(A, C, 0, 0), false, 0)
    end
    scale = zero(R)
    @inbounds for j in 1:n, i in 1:n
        a = abs(A[i, j])
        scale = _s_maxabs_step(scale, a)
    end
    if isnan(scale)
        return EigenFactor(fill(_s_nan(C), n), _s_nan_like(A, C, n, n), false, n)
    end
    if iszero(scale)
        vals = zeros(C, n)
        vecs = _tight_alloc_like(A, C, n, n)
        @inbounds for j in 1:n, i in 1:n
            vecs[i, j] = i == j ? one(C) : zero(C)
        end
        return EigenFactor(vals, vecs, false, n)
    end
    scale = _s_pow2floor(scale)
    invs = inv(scale)
    tiny = scale < floatmin(R)
    H = Matrix{R}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        H[i, j] = _s_unscale(A[i, j], scale, invs, tiny)
    end
    refl = Matrix{R}(undef, n, n)
    tau = Vector{R}(undef, max(n - 2, 0))
    _s_hessenberg!(H, refl, tau)
    Z = Matrix{R}(undef, n, n)
    if n >= 64
        _s_real_schur_qr_tiled!(H, Z)
    else
        _s_real_schur_qr!(H, Z)
    end
    Tmat, Zc = _s_real_to_complex_schur(H, Z)
    Y = _s_schur_eigenvectors(Tmat)
    W = Matrix{C}(undef, n, n)
    gemm!(W, Zc, Y, one(C), zero(C); threads=threads, ws=wC)
    if n > 2
        reflC = Matrix{C}(undef, n, n)
        tauC = Vector{C}(undef, max(n - 2, 0))
        @inbounds for j in 1:n, i in 1:n
            reflC[i, j] = Complex(refl[i, j], zero(R))
        end
        @inbounds for i in 1:(n - 2)
            tauC[i] = Complex(tau[i], zero(R))
        end
        _s_apply_embedded_reflectors!(W, reflC, tauC, n, n - 2, 1, threads, wC)
    end
    @inbounds for i in 1:n
        Tmat[i, i] = Tmat[i, i] * scale
    end
    vals = Vector{C}(undef, n)
    @inbounds for i in 1:n
        vals[i] = Tmat[i, i]
    end
    return EigenFactor(vals, _s_copy_layout(W, A), false, n)
end

function _s_general_eigvals_real(
    A::AbstractMatrix{T}; threads::Integer=1, ws=nothing
) where {T<:Real}
    n = size(A, 1)
    R = T
    C = Complex{R}
    n == 0 && return C[]
    scale = zero(R)
    @inbounds for j in 1:n, i in 1:n
        a = abs(A[i, j])
        scale = _s_maxabs_step(scale, a)
    end
    isnan(scale) && return fill(_s_nan(C), n)
    iszero(scale) && return zeros(C, n)
    scale = _s_pow2floor(scale)
    invs = inv(scale)
    tiny = scale < floatmin(R)
    H = Matrix{R}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        H[i, j] = _s_unscale(A[i, j], scale, invs, tiny)
    end
    refl = Matrix{R}(undef, n, n)
    tau = Vector{R}(undef, max(n - 2, 0))
    _s_hessenberg!(H, refl, tau)
    if n >= 64
        _s_real_schur_qr_tiled!(H, nothing)
    else
        _s_real_schur_qr!(H, nothing)
    end
    vals = _s_real_schur_values(H)
    @inbounds for i in 1:n
        vals[i] *= scale
    end
    return vals
end
