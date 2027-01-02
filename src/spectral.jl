# Dense symmetric/Hermitian and general eigenvalue decompositions and singular
# value decompositions on the Jabr matrix families.  The pure-Julia kernels
# below use only the package's own BLAS-3 kernels for trailing updates; the
# native Zig implementations are reached through the C ABI for Zig matrices.
#
# Algorithms:
#   * Hermitian eigen: scaled Householder tridiagonalization (real tridiagonal
#     via LAPACK-style reflectors), Cuppen divide-and-conquer on the real
#     tridiagonal factor (implicit QR for small leaves; boundary-row D&C for
#     eigenvalues only), and blocked compact-WY accumulation of the Householder
#     vectors.
#   * General eigen: Hessenberg reduction; real inputs use Francis double-shift
#     QR in a cache-tiled real Schur step followed by 2x2 complex Schur
#     conversion, while complex inputs use shifted Hessenberg QR; triangular
#     eigenvectors are shared.
#   * SVD: Householder bidiagonalization with a fused rank-2 trailing update;
#     well-conditioned factors use the symmetric tridiagonal B'B through the
#     divide-and-conquer solver (with U = B V / sigma), with Golub-Kahan QR as
#     the ill-conditioned fallback, and blocked reflector accumulation.

export EigenFactor, SVDFactor

# Flush-to-zero for converging QR sweeps (the same guard as the Zig kernels'
# `FlushSubnormals`).  Entries that decay into the subnormal range lie far
# below every deflation threshold, yet x86 computes with them about 100x
# slower, and converging Schur sweeps spend much of their time on such
# operands.  Flushing is only safe when no input entry is itself that small:
# DAZ would read a genuine tiny entry as zero and lose an exact eigenvalue, so
# the mode stays off when any nonzero entry lies below floatmin/eps.  Callers
# leave before the final rescaling, so outputs are never flushed.  The mode is
# per thread: only serial kernels with no yield points may use it.
@inline function _s_has_tiny(x::R, thr::R) where {R<:Real}
    return !iszero(x) && abs(x) < thr
end
@inline _s_has_tiny(x::Complex{R}, thr::R) where {R<:Real} =
    _s_has_tiny(real(x), thr) || _s_has_tiny(imag(x), thr)

# Enter FTZ/DAZ unless a nonzero entry of column-major M (only rows
# i <= j + band of column j) is below floatmin/eps.  Returns the previous mode
# for `_s_ftz_leave`, or `nothing` when the mode was not changed.
function _s_ftz_enter(M::Matrix{T}, band::Int) where {T}
    R = real(T)
    (R === Float32 || R === Float64) || return nothing
    thr = floatmin(R) / eps(R)
    n, m = size(M)
    @inbounds for j in 1:m, i in 1:min(n, j + band)
        _s_has_tiny(M[i, j], thr) && return nothing
    end
    prev = get_zero_subnormals()
    set_zero_subnormals(true)
    return prev
end
_s_ftz_leave(prev::Nothing) = nothing
_s_ftz_leave(prev::Bool) = (set_zero_subnormals(prev); nothing)

struct EigenFactor{T,R,M<:AbstractLayoutMatrix{T}} <: AbstractFactorization{T}
    values::Vector{R}
    vectors::M
    hermitian::Bool
    n::Int
end

Base.size(F::EigenFactor) = (F.n, F.n)
Base.size(F::EigenFactor, d::Integer) = d == 1 || d == 2 ? F.n : 1
Base.eltype(::EigenFactor{T}) where {T} = T
Base.eltype(::Type{<:EigenFactor{T}}) where {T} = T
Base.getproperty(F::EigenFactor, s::Symbol) =
    if s === :values
        getfield(F, :values)
    elseif s === :vectors
        getfield(F, :vectors)
    else
        getfield(F, s)
    end
function Base.propertynames(::EigenFactor, private::Bool=false)
    return private ? (:values, :vectors, :hermitian, :n) : (:values, :vectors)
end

struct SVDFactor{T,R,M<:AbstractLayoutMatrix{T}} <: AbstractFactorization{T}
    U::M
    S::Vector{R}
    Vt::M
    full::Bool
    m::Int
    n::Int
end

Base.size(F::SVDFactor) = (F.m, F.n)
Base.size(F::SVDFactor, d::Integer) =
    if d == 1
        F.m
    elseif d == 2
        F.n
    else
        1
    end
Base.eltype(::SVDFactor{T}) where {T} = T
Base.eltype(::Type{<:SVDFactor{T}}) where {T} = T
Base.getproperty(F::SVDFactor, s::Symbol) =
    if s === :U
        getfield(F, :U)
    elseif s === :S
        getfield(F, :S)
    elseif s === :Vt
        getfield(F, :Vt)
    elseif s === :V
        adjoint(getfield(F, :Vt))
    else
        getfield(F, s)
    end
function Base.propertynames(::SVDFactor, private::Bool=false)
    return private ? (:U, :S, :Vt, :full, :m, :n) : (:U, :S, :Vt, :V, :full)
end

issuccess(::EigenFactor) = true
issuccess(::SVDFactor) = true

@inline function _s_check_scalar(::Type{T}) where {T<:Number}
    R = _real_type(T)
    (isbitstype(T) && R <: AbstractFloat) || throw(
        ArgumentError(
            "eigen/SVD needs a bitstype real/complex floating-point element type, got $T",
        ),
    )
    return nothing
end

# ---------------------------------------------------------------------------
# Scalar helpers
# ---------------------------------------------------------------------------

# Running max of |entries| for the scaling scans. A non-finite entry (NaN or
# Inf) turns the result into a sticky NaN: scaling by Inf would itself create
# NaN, and the iterations never converge on NaN, so callers take their NaN
# shortcut instead (also keeps an all-NaN matrix off the all-zero shortcut).
@inline _s_maxabs_step(scale, a) =
    isnan(scale) ? scale : (!isfinite(a) ? a - a : (a > scale ? a : scale))

# NaN of a real or complex floating-point type, and an m x n family matrix of
# NaN (results for NaN input: the iterations would never converge on NaN).
_s_nan(::Type{T}) where {T<:Number} = T <: Complex ? T(NaN, NaN) : T(NaN)
function _s_nan_like(A::AbstractMatrix, ::Type{T}, m::Int, n::Int) where {T<:Number}
    M = _tight_alloc_like(A, T, m, n)
    @inbounds for j in 1:n, i in 1:m
        M[i, j] = _s_nan(T)
    end
    return M
end

# Largest power of two not above a finite positive scale. Scaling by it (and
# by its reciprocal) is exact, so normalising a matrix and multiplying results
# back adds no rounding error (as pow2Floor in the Zig kernels).
@inline _s_pow2floor(s::AbstractFloat) =
    isfinite(s) && s > zero(s) ? ldexp(one(s), exponent(s)) : s
@inline _s_pow2floor(s) = s

# x / scale for the scaling passes: multiply by a precomputed inverse unless
# scale is subnormal (inv(scale) would overflow to Inf).
@inline _s_unscale(x, scale, invs, tiny::Bool) = tiny ? x / scale : x * invs

@inline _s_absmax_real(x::Float64) = abs(x)
@inline _s_absmax_real(x::Float32) = abs(x)

# Component-wise max of |re|/|im| over a contiguous vector (complex values
# are scanned as interleaved real components).
function _s_maxabs_parts(p::Ptr{R}, count::Int) where {R<:Real}
    scale = zero(R)
    @inbounds @simd for i in 0:(count - 1)
        a = abs(unsafe_load(p, i + 1))
        scale = ifelse(a > scale, a, scale)
    end
    return scale
end

function _s_scaled_sumsq_parts(p::Ptr{R}, count::Int, scale::R) where {R<:AbstractFloat}
    ss = zero(R)
    if scale < floatmin(R)
        @inbounds for i in 0:(count - 1)
            v = unsafe_load(p, i + 1) / scale
            ss += v * v
        end
    else
        invs = inv(scale)
        @inbounds @simd for i in 0:(count - 1)
            v = unsafe_load(p, i + 1) * invs
            ss += v * v
        end
    end
    return ss
end

@inline function _s_maxabs_vec(x::Ptr{T}, len::Int) where {T<:Number}
    R = _real_type(T)
    isc = T <: Complex
    rp = reinterpret(Ptr{R}, x)
    return _s_maxabs_parts(rp, isc ? 2 * len : len)
end

@inline function _s_norm_vec(x::Ptr{T}, len::Int, scale::R) where {T,R}
    isc = T <: Complex
    rp = reinterpret(Ptr{R}, x)
    ss = _s_scaled_sumsq_parts(rp, isc ? 2 * len : len, scale)
    return scale * sqrt(ss)
end

# Scale d and e by 1/maxv rounded down to a power of two (exact, as pow2Floor
# in the Zig kernels); returns that power of two, which callers multiply the
# results back by. A subnormal maxv has no finite inverse, so divide.
function _s_rescale_tridiag!(d::Vector{R}, e::Vector{R}, maxv::R) where {R<:AbstractFloat}
    maxv = _s_pow2floor(maxv)
    if maxv < floatmin(R)
        @inbounds for i in eachindex(d)
            d[i] /= maxv
        end
        @inbounds for i in eachindex(e)
            e[i] /= maxv
        end
    else
        invm = inv(maxv)
        @inbounds for i in eachindex(d)
            d[i] *= invm
        end
        @inbounds for i in eachindex(e)
            e[i] *= invm
        end
    end
    return maxv
end

# Real-beta Householder reflector (LAPACK xLARFG form): H = I - tau*v*v^H
# satisfies H^H*x = beta*e1 with beta real.  On entry x is the vector; on
# exit x holds v (v[0] = 1, tail written) and (beta, tau) are returned.
function _s_larfg!(x::Ptr{T}, len::Int) where {T<:Number}
    R = _real_type(T)
    R == T || T <: Complex || error("larfg: expected real or complex scalar")
    scale = _s_maxabs_vec(x, len)
    if iszero(scale)
        return zero(R), zero(T)
    end
    isc = T <: Complex
    rp = reinterpret(Ptr{R}, x)
    cnt = isc ? 2 * len : len
    scale = _s_pow2floor(scale)
    invs = inv(scale)
    # inv(scale) overflows for a subnormal scale; divide instead.
    tiny = scale < floatmin(R)
    alpha = unsafe_load(x, 1)
    alpha_n = if tiny
        isc ? Complex(real(alpha) / scale, imag(alpha) / scale) : T(alpha / scale)
    elseif isc
        Complex(real(alpha) * invs, imag(alpha) * invs)
    else
        T(alpha * invs)
    end
    # norm of the normalized vector
    ss = zero(R)
    if tiny
        for i in 0:(cnt - 1)
            v = unsafe_load(rp, i + 1) / scale
            ss += v * v
        end
    else
        @inbounds @simd for i in 0:(cnt - 1)
            v = unsafe_load(rp, i + 1) * invs
            ss += v * v
        end
    end
    nrm_n = sqrt(ss)
    beta_n = real(alpha_n) < zero(R) ? nrm_n : -nrm_n
    beta = scale * beta_n
    betaT = _f_to_T(T, beta_n)
    tau = (betaT - alpha_n) / betaT
    d = alpha_n - betaT
    d_inv = inv(d)
    unsafe_store!(x, one(T), 1)
    if len > 1
        # v_tail = (x_tail / scale) / d
        for i in 1:(len - 1)
            xi = unsafe_load(x, i + 1)
            xi_n = if tiny
                if isc
                    Complex(real(xi) / scale, imag(xi) / scale)
                else
                    xi / scale
                end
            else
                _f_to_T(T, xi * invs)
            end
            unsafe_store!(x, xi_n * d_inv, i + 1)
        end
    end
    return beta, tau
end

# ---------------------------------------------------------------------------
# Compact-WY application of embedded reflectors
# ---------------------------------------------------------------------------

# Apply Q = H_1 H_2 ... H_m from the left to X (rows x q), where reflector
# kv acts on rows (kv+off)..rows with unit vector component there and is
# stored in column kv of `refl`, with H_kv = I - tau[kv] v v^H.  Blocks are
# applied from the last reflector backwards so the product is H_j0..H_j1.
function _s_apply_embedded_reflectors!(
    X::Matrix{T},
    refl::Matrix{T},
    tau::Vector{T},
    rows::Int,
    m::Int,
    off::Int,
    threads::Integer,
    ws,
) where {T<:Number}
    m <= 0 && return nothing
    q = size(X, 2)
    nb = min(T <: Complex ? 32 : 64, m)
    Vmax = Matrix{T}(undef, rows, nb)
    Tmat = Matrix{T}(undef, nb, nb)
    Wmax = Matrix{T}(undef, nb, q)
    Zmax = Matrix{T}(undef, nb, q)
    d = Vector{T}(undef, max(nb - 1, 0))
    j1 = m
    GC.@preserve Vmax Tmat Wmax Zmax d begin
        while j1 >= 1
            j0 = max(1, j1 - nb + 1)
            b = j1 - j0 + 1
            @inbounds for c in 1:b
                kv = j0 + c - 1
                urow = kv + off
                col = view(Vmax, :, c)
                for r in 1:(urow - 1)
                    col[r] = zero(T)
                end
                col[urow] = one(T)
                for r in (urow + 1):rows
                    col[r] = refl[r, kv]
                end
            end
            @inbounds for c in 1:b, r in 1:b
                Tmat[r, c] = zero(T)
            end
            @inbounds for i in 1:b
                kv = j0 + i - 1
                ti = tau[kv]
                Tmat[i, i] = ti
                if i > 1
                    start = kv + off
                    for qq in 1:(i - 1)
                        s = zero(T)
                        @simd for r in start:rows
                            s += conj(Vmax[r, qq]) * Vmax[r, i]
                        end
                        d[qq] = s
                    end
                    for r in 1:(i - 1)
                        acc = zero(T)
                        for qq in r:(i - 1)
                            acc += Tmat[r, qq] * d[qq]
                        end
                        Tmat[r, i] = -ti * acc
                    end
                end
            end
            r0 = j0 + off
            V = view(Vmax, r0:rows, 1:b)
            Tm = view(Tmat, 1:b, 1:b)
            Xr = view(X, r0:rows, 1:q)
            W = view(Wmax, 1:b, 1:q)
            Z = view(Zmax, 1:b, 1:q)
            gemm!(W, adjoint(V), Xr, one(T), zero(T); threads=threads, ws=ws)
            gemm!(Z, Tm, W, one(T), zero(T); threads=threads, ws=ws)
            gemm!(Xr, V, Z, -one(T), one(T); threads=threads, ws=ws)
            j1 = j0 - 1
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Symmetric / Hermitian tridiagonalization
# ---------------------------------------------------------------------------

# y = H * v for the Hermitian matrix H whose lower triangle is stored in
# A[base+1:base+len, base+1:base+len] (0-based base).  Uses only the lower
# triangle so the upper storage is free for Householder vectors.
function _s_hemv_lower!(
    y::Ptr{T}, A::Ptr{T}, ld::Int, base::Int, len::Int, v::Ptr{T}
) where {T<:Number}
    @inbounds for i in 0:(len - 1)
        _fs!(y, i, zero(T))
    end
    for j in 0:(len - 1)
        col = _fpadd(A, base + (base + j) * ld)
        vj = _fg(v, j)
        # Diagonal (real for Hermitian) plus the conjugate upper contribution.
        yj = _fg(y, j) + _f_to_T(T, real(_fg(col, j))) * vj
        if j < len - 1
            rem = len - j - 1
            yj += _f_vdot_conj(_fpadd(col, j + 1), _fpadd(v, j + 1), rem)
        end
        _fs!(y, j, yj)
        if j < len - 1
            _f_axpy!(_fpadd(y, j + 1), _fpadd(col, j + 1), vj, len - j - 1)
        end
    end
    return nothing
end

function _s_sym_tridiag!(
    A::Matrix{T}, d::Vector{R}, e::Vector{R}, tau::Vector{T}; threads::Integer=1, ws=nothing
) where {T,R}
    n = size(A, 1)
    n == 0 && return nothing
    pA = pointer(A)
    ld = n
    nb = min(32, n)
    W = Matrix{T}(undef, n, nb)
    pW = pointer(W)
    ldW = n
    xtmp = Vector{T}(undef, max(n, 1))
    ptmp = Vector{T}(undef, max(n, 1))
    xp = pointer(xtmp)
    pp = pointer(ptmp)
    GC.@preserve A W xtmp ptmp begin
        i0 = 0
        while i0 < n
            b = min(nb, n - i0)
            t = 0
            while t < b
                k = i0 + t
                # Current diagonal after the previous reflectors of this panel.
                racc = zero(R)
                for ml in 0:(t - 1)
                    mg = i0 + ml
                    vk = _fg(_fpadd(pA, k + mg * ld), 0)
                    wk = _fg(_fpadd(pW, k + ml * ldW), 0)
                    racc += real(vk * conj(wk))
                end
                akk = _fg(_fpadd(pA, k + k * ld), 0)
                d[k + 1] = real(akk) - convert(R, 2) * racc
                if k < n - 1
                    s = k + 1
                    m = n - s
                    colk = _fpadd(pA, k * ld)
                    src = _fpadd(colk, s)
                    for i in 0:(m - 1)
                        _fs!(xp, i, _fg(src, i))
                    end
                    # x = T_k[s:n-1, k] (undo the previous panel columns).
                    for ml in 0:(t - 1)
                        mg = i0 + ml
                        vcol = _fpadd(pA, mg * ld)
                        vptr = _fpadd(vcol, s)
                        wcol = _fpadd(pW, ml * ldW)
                        wptr = _fpadd(wcol, s)
                        wk = _fg(_fpadd(wcol, k), 0)
                        vk = _fg(_fpadd(vcol, k), 0)
                        _f_axpy!(xp, vptr, -conj(wk), m)
                        _f_axpy!(xp, wptr, -conj(vk), m)
                    end
                    beta, tk = _s_larfg!(xp, m)
                    e[k + 1] = beta
                    tau[k + 1] = tk
                    # Store the unit reflector in the lower part of column k.
                    for i in 0:(m - 1)
                        _fs!(src, i, _fg(xp, i))
                    end
                    # p = T_k[s:n-1, s:n-1] * v.
                    _s_hemv_lower!(pp, pA, ld, s, m, src)
                    for ml in 0:(t - 1)
                        mg = i0 + ml
                        vptr = _fpadd(_fpadd(pA, mg * ld), s)
                        wptr = _fpadd(_fpadd(pW, ml * ldW), s)
                        aw = _f_vdot_conj(wptr, src, m)
                        av = _f_vdot_conj(vptr, src, m)
                        _f_axpy!(pp, vptr, -aw, m)
                        _f_axpy!(pp, wptr, -av, m)
                    end
                    alpha = _f_vdot_conj(src, pp, m)
                    ar = real(alpha)
                    c = convert(R, 0.5) * abs2(tk) * ar
                    cT = _f_to_T(T, c)
                    wptr = _fpadd(_fpadd(pW, t * ldW), s)
                    for i in 0:(m - 1)
                        qv = tk * _fg(pp, i) - cT * _fg(src, i)
                        _fs!(wptr, i, qv)
                    end
                end
                t += 1
            end
            nt = i0 + b
            if nt < n
                C = view(A, (nt + 1):n, (nt + 1):n)
                V = view(A, (nt + 1):n, (i0 + 1):(i0 + b))
                Wv = view(W, (nt + 1):n, 1:b)
                if T <: Complex
                    her2k!(
                        C, V, Wv, -one(T), one(R); uplo=:L, trans=:N, threads=threads, ws=ws
                    )
                else
                    syr2k!(
                        C, V, Wv, -one(T), one(T); uplo=:L, trans=:N, threads=threads, ws=ws
                    )
                end
            end
            i0 = nt
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Real symmetric tridiagonal eigensolver (implicit shifted QR)
# ---------------------------------------------------------------------------

@inline function _s_givens(p::R, q::R) where {R<:AbstractFloat}
    if q == zero(R)
        c = p < zero(R) ? -one(R) : one(R)
        return c, zero(R)
    elseif p == zero(R)
        return zero(R), q < zero(R) ? one(R) : -one(R)
    elseif abs(p) > abs(q)
        t = q / p
        u = hypot(one(R), t)
        p < zero(R) && (u = -u)
        c = inv(u)
        return c, -t * c
    else
        t = p / q
        u = hypot(one(R), t)
        q < zero(R) && (u = -u)
        s = -inv(u)
        return -t * s, s
    end
end

@inline function _s_rot_cols!(
    U::Matrix{R}, ld::Int, c1::Int, c2::Int, n::Int, c::R, s::R
) where {R<:Real}
    p1 = _fpadd(pointer(U), (c1 - 1) * ld)
    p2 = _fpadd(pointer(U), (c2 - 1) * ld)
    if iszero(s)
        if c == one(R)
            return nothing
        end
        @inbounds @simd for i in 0:(n - 1)
            unsafe_store!(p1, c * unsafe_load(p1, i + 1), i + 1)
            unsafe_store!(p2, c * unsafe_load(p2, i + 1), i + 1)
        end
        return nothing
    end
    @inbounds @simd for i in 0:(n - 1)
        a = unsafe_load(p1, i + 1)
        b = unsafe_load(p2, i + 1)
        unsafe_store!(p1, c * a - s * b, i + 1)
        unsafe_store!(p2, s * a + c * b, i + 1)
    end
    return nothing
end

function _s_tridiag_qr!(
    d::Vector{R}, e::Vector{R}, U::Union{Nothing,Matrix{R}}
) where {R<:AbstractFloat}
    n = length(d)
    want_u = U !== nothing
    if want_u
        fill!(U, zero(R))
        for i in 1:n
            U[i, i] = one(R)
        end
    end
    n <= 1 && return nothing
    maxv = zero(R)
    @inbounds for i in 1:n
        maxv = max(maxv, abs(d[i]))
        maxv = max(maxv, abs(e[i]))
    end
    maxv == zero(R) && return nothing
    maxv = _s_rescale_tridiag!(d, e, maxv)
    epsR = eps(R)
    sml = floatmin(R)
    # Generous per-eigenvalue sweep budget (LAPACK's dsteqr allows 30 per
    # eigenvalue), as in the Zig kernels.
    max_iters = max(60, 30 * sizeof(R)) * max(n, 10)
    end1 = n
    start1 = 1
    converged = false
    # max_iters sweeps, plus one final convergence test after the last one.
    for iter in 1:(max_iters + 1)
        @inbounds for i in start1:(end1 - 1)
            if abs(e[i]) < sml || abs(e[i]) < epsR * hypot(d[i], d[i + 1])
                e[i] = zero(R)
            end
        end
        while end1 > 1 && e[end1 - 1] == zero(R)
            end1 -= 1
        end
        if end1 == 1
            converged = true
            break
        end
        iter > max_iters && break
        start1 = end1 - 1
        while start1 > 1 && e[start1 - 1] != zero(R)
            start1 -= 1
        end
        # Wilkinson shift from the trailing 2x2 block
        td = (d[end1 - 1] - d[end1]) * convert(R, 0.5)
        ee = e[end1 - 1]
        mu = d[end1]
        if td == zero(R)
            mu -= abs(ee)
        elseif ee != zero(R)
            e2 = abs2(ee)
            h = hypot(td, ee)
            td < zero(R) && (h = -h)
            if e2 == zero(R)
                mu -= ee / ((td + h) / ee)
            else
                mu -= e2 / (td + h)
            end
        end
        x = d[start1] - mu
        z = e[start1]
        k = start1
        while k < end1 && z != zero(R)
            c, s = _s_givens(x, z)
            @inbounds begin
                sdk = s * d[k] + c * e[k]
                dkp1 = s * e[k] + c * d[k + 1]
                dk = d[k]
                dk1 = d[k + 1]
                ek = e[k]
                d[k] = c * (c * dk - s * ek) - s * (c * ek - s * dk1)
                d[k + 1] = s * sdk + c * dkp1
                e[k] = c * sdk - s * dkp1
                if k > start1
                    e[k - 1] = c * e[k - 1] - s * z
                end
                x = e[k]
                if k < end1 - 1
                    z = -s * e[k + 1]
                    e[k + 1] = c * e[k + 1]
                end
            end
            want_u && _s_rot_cols!(U, n, k, k + 1, n, c, s)
            k += 1
        end
    end
    converged || error("eigen: tridiagonal QR did not converge")
    # ascending eigenvalues
    @inbounds for i in 1:(n - 1)
        mi = i
        mv = d[i]
        for k in (i + 1):n
            if d[k] < mv
                mi = k
                mv = d[k]
            end
        end
        if mi != i
            d[i], d[mi] = d[mi], d[i]
            if want_u
                p1 = _fpadd(pointer(U), (i - 1) * n)
                p2 = _fpadd(pointer(U), (mi - 1) * n)
                @inbounds @simd for r in 0:(n - 1)
                    a = unsafe_load(p1, r + 1)
                    unsafe_store!(p1, unsafe_load(p2, r + 1), r + 1)
                    unsafe_store!(p2, a, r + 1)
                end
            end
        end
    end
    @inbounds for i in 1:n
        d[i] *= maxv
        e[i] *= maxv
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Public Hermitian eigen entry
# ---------------------------------------------------------------------------

function _s_hermitian_eigen(
    A::AbstractMatrix{T}; uplo=:U, threads::Integer=1, ws=nothing
) where {T<:Number}
    size(A, 1) == size(A, 2) ||
        throw(DimensionMismatch("eigen requires a square matrix, got $(size(A))"))
    n = size(A, 1)
    R = _real_type(T)
    if n == 0
        vals = R[]
        vecs = _tight_alloc_like(A, T, 0, 0)
        return vals, vecs
    end
    P, upper, herm = _sym_source(A, uplo)
    (T <: Real || herm) || throw(ArgumentError("Hermitian eigen needs a Hermitian matrix"))
    # max abs for scaling
    scale = zero(R)
    @inbounds for j in 1:n
        for i in (upper ? (1:j) : (j:n))
            v = _sym_read(P, i, j, upper, true)
            a = abs(v)
            scale = _s_maxabs_step(scale, a)
        end
    end
    isnan(scale) && return fill(_s_nan(R), n), _s_nan_like(A, T, n, n)
    vecs = _tight_alloc_like(A, T, n, n)
    if iszero(scale)
        @inbounds for j in 1:n, i in 1:n
            vecs[i, j] = i == j ? one(T) : zero(T)
        end
        return zeros(R, n), vecs
    end
    Awork = Matrix{T}(undef, n, n)
    scale = _s_pow2floor(scale)
    if scale < floatmin(R)
        @inbounds for j in 1:n
            for i in 1:j
                v = convert(T, _sym_read(P, i, j, upper, true) / scale)
                if i == j
                    v = _f_to_T(T, real(v))
                end
                Awork[i, j] = v
                Awork[j, i] = conj(v)
            end
        end
    else
        invs = inv(scale)
        @inbounds for j in 1:n
            for i in 1:j
                v = convert(T, _sym_read(P, i, j, upper, true) * invs)
                if i == j
                    v = _f_to_T(T, real(v))
                end
                Awork[i, j] = v
                Awork[j, i] = conj(v)
            end
        end
    end
    d = Vector{R}(undef, n)
    e = zeros(R, n)
    tau = Vector{T}(undef, max(n - 1, 0))
    _s_sym_tridiag!(Awork, d, e, tau; threads=threads, ws=ws)
    Ur = Matrix{R}(undef, n, n)
    wsdc = T <: Real ? ws : _dense_factor_workspace(A, R, nothing, threads)
    _s_tridiag_dc!(d, e, Ur; threads=threads, ws=wsdc)
    X = if T <: Complex
        Xc = Matrix{T}(undef, n, n)
        @inbounds for j in 1:n, i in 1:n
            Xc[i, j] = _f_to_T(T, Ur[i, j])
        end
        Xc
    else
        Ur
    end
    _s_apply_embedded_reflectors!(X, Awork, tau, n, max(n - 1, 0), 1, threads, ws)
    @inbounds for i in 1:n
        d[i] *= scale
    end
    # copy to family layout result
    @inbounds for j in 1:n, i in 1:n
        vecs[i, j] = X[i, j]
    end
    return d, vecs
end

function _s_copy_into(::Type{L}, M::Matrix{T}) where {L,T<:Number}
    out = L{T}(undef, size(M)...)
    @inbounds for j in axes(M, 2), i in axes(M, 1)
        out[i, j] = M[i, j]
    end
    return out
end

# U and Vt of an SVDFactor share one family (the family of A); branch once so
# both copies get the same concrete layout type.
function _s_svd_factor(
    A::AbstractMatrix, U::Matrix{T}, S, Vt::Matrix{T}, full::Bool, m::Int, n::Int
) where {T<:Number}
    return if _is_zig_dense(A)
        SVDFactor(
            _s_copy_into(Zig.ColMajorMatrix, U),
            S,
            _s_copy_into(Zig.ColMajorMatrix, Vt),
            full,
            m,
            n,
        )
    else
        SVDFactor(
            _s_copy_into(Julia.ColMajorMatrix, U),
            S,
            _s_copy_into(Julia.ColMajorMatrix, Vt),
            full,
            m,
            n,
        )
    end
end

function _s_copy_layout(M::Matrix{T}, A::AbstractMatrix) where {T<:Number}
    n, m = size(M)
    out = _tight_alloc_like(A, T, n, m)
    @inbounds for j in 1:m, i in 1:n
        out[i, j] = M[i, j]
    end
    return out
end

const _S_WS_DOC = """
`ws` must be a workspace of the matrix's family and element type; any other
workspace throws `ArgumentError`. Some general (non-Hermitian) paths only check
it: general real input on the Julia family is reduced to real Schur form and
its eigenvectors are finished in complex arithmetic with an internal cached
complex workspace; on the Zig family, real types other than `Float32`/`Float64`
run entirely in complex arithmetic with an internal cached complex workspace;
and Julia-family general `eigvals` needs no workspace at all."""

# Spectral entry points accept Julia- and Zig-family matrices. A reshaped Zig
# vector has Zig memory but no Zig matrix descriptor; refuse it rather than
# silently run the generic Julia kernels on Zig data.
function _s_check_family(A)
    _family_src(A) isa Zig.LayoutVector && throw(
        ArgumentError(
            "eigen/SVD of a reshaped Zig vector is not supported; copy it into a " *
            "Zig matrix (e.g. Zig.ColMajorMatrix) first",
        ),
    )
    return nothing
end

"""
    Jabr.eigen(A; uplo=:U, hermitian=nothing, threads=..., ws=nothing) -> EigenFactor

Dense eigenvalue decomposition.  Symmetric/Hermitian inputs (wrapped with
`Jabr.symmetric`/`Jabr.hermitian` or when `hermitian=true`) return real
eigenvalues and orthonormal eigenvectors; general matrices return complex
eigenpairs.  Eigenvalues are sorted ascending for Hermitian inputs.

$(_S_WS_DOC)
"""
function eigen(
    A::AbstractMatrix;
    uplo=:U,
    hermitian::Union{Nothing,Bool}=nothing,
    threads::Integer=_default_threads(),
    ws=nothing,
)
    size(A, 1) == size(A, 2) ||
        throw(DimensionMismatch("eigen requires a square matrix, got $(size(A))"))
    # Validate uplo up front: the general path never reads it, so a typo
    # would otherwise pass silently.
    _parse_uplo(uplo)
    T = eltype(A)
    _s_check_scalar(T)
    _s_check_family(A)
    n = size(A, 1)
    k = _kind(A)
    is_sym_wrapper = k === :sym || k === :psym
    herm_input = if hermitian === nothing
        is_sym_wrapper && (T <: Real || _sym_source(A, uplo)[3])
    else
        hermitian
    end
    if herm_input
        if _is_zig_dense(A)
            return _zig_eigen_sym(A; uplo=uplo, threads=threads, ws=ws)
        end
        w = _dense_factor_workspace(A, T, ws, threads)
        vals, vecs = _s_hermitian_eigen(A; uplo=uplo, threads=threads, ws=w)
        return EigenFactor(vals, vecs, true, n)
    end
    if _is_zig_dense(A)
        return _zig_eigen_general(A; threads=threads, ws=ws)
    end
    w = _dense_factor_workspace(A, T, ws, threads)
    return _jl_eigen_general(A; threads=threads, ws=w)
end

function _s_swap_cols!(M::Matrix{R}, n::Int, c1::Int, c2::Int) where {R<:Real}
    c1 == c2 && return nothing
    p1 = _fpadd(pointer(M), (c1 - 1) * n)
    p2 = _fpadd(pointer(M), (c2 - 1) * n)
    @inbounds @simd for i in 0:(n - 1)
        a = unsafe_load(p1, i + 1)
        unsafe_store!(p1, unsafe_load(p2, i + 1), i + 1)
        unsafe_store!(p2, a, i + 1)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Bidiagonalization (m >= n) and real bidiagonal SVD QR
# ---------------------------------------------------------------------------

function _s_bidiag!(
    A::Matrix{T},
    d::Vector{R},
    e::Vector{R},
    Lstore::Matrix{T},
    Rstore::Matrix{T},
    tauL::Vector{T},
    tauR::Vector{T};
    want_store::Bool=true,
) where {T,R}
    m, n = size(A)
    pA = pointer(A)
    ld = m
    vtmp = Vector{T}(undef, max(m, n))
    ytmp = Vector{T}(undef, m)
    qbuf = Vector{T}(undef, max(n, 1))
    wbuf = Vector{T}(undef, max(m, 1))
    vp = pointer(vtmp)
    yp = pointer(ytmp)
    qp = pointer(qbuf)
    wp = pointer(wbuf)
    GC.@preserve A Lstore Rstore vtmp ytmp qbuf wbuf begin
        for k in 0:(n - 1)
            # left reflector on column k rows k..m-1
            lm = m - k
            x = _fpadd(pA, k * ld + k)
            betaL, tL = _s_larfg!(x, lm)
            d[k + 1] = betaL
            tauL[k + 1] = tL
            if want_store
                @inbounds for r in 1:k
                    Lstore[r, k + 1] = zero(T)
                end
                Lstore[k + 1, k + 1] = one(T)
                @inbounds for r in (k + 2):m
                    Lstore[r, k + 1] = _fg(x, r - k - 1)
                end
            end
            lr = n - k - 1
            rows = m - k - 1
            if lr > 0
                alpha = conj(tL)
                v1 = _fpadd(x, 1)
                # Form the left update's row vector q and the updated row k
                # without touching the trailing submatrix yet.
                @inbounds for j in 0:(lr - 1)
                    jj = k + 1 + j
                    oldrk = _fg(_fpadd(pA, jj * ld + k), 0)
                    dot = _f_vdot_conj(v1, _fpadd(pA, jj * ld + (k + 1)), rows)
                    qj = oldrk + dot
                    _fs!(qp, j, qj)
                    rknew = oldrk - alpha * qj
                    _fs!(_fpadd(pA, jj * ld + k), 0, rknew)
                    _fs!(vp, j, conj(rknew))
                end
                betaR, tR = _s_larfg!(vp, lr)
                e[k + 1] = betaR
                tauR[k + 1] = tR
                if want_store
                    @inbounds for r in 1:(k + 1)
                        Rstore[r, k + 1] = zero(T)
                    end
                    Rstore[k + 2, k + 1] = one(T)
                    @inbounds for j in 1:(lr - 1)
                        Rstore[k + 2 + j, k + 1] = _fg(vp, j)
                    end
                end
                if rows > 0
                    # p = A22 * u.
                    @inbounds for i in 0:(rows - 1)
                        _fs!(yp, i, zero(T))
                    end
                    @inbounds for j in 0:(lr - 1)
                        uj = _fg(vp, j)
                        iszero(uj) && continue
                        _f_axpy!(yp, _fpadd(pA, (k + 1 + j) * ld + (k + 1)), uj, rows)
                    end
                    # s = q^T u (no conjugation: q^T is the row-vector part of
                    # the left update).
                    s = zero(T)
                    @inbounds for j in 0:(lr - 1)
                        s += _fg(qp, j) * _fg(vp, j)
                    end
                    as = alpha * s
                    @inbounds for i in 0:(rows - 1)
                        w = tR * (_fg(yp, i) - as * _fg(v1, i))
                        _fs!(wp, i, w)
                    end
                    # A22 <- (I - alpha v1 v1^H) A22 (I - tR u u^H).
                    @inbounds for j in 0:(lr - 1)
                        col = _fpadd(pA, (k + 1 + j) * ld + (k + 1))
                        c1 = -alpha * _fg(qp, j)
                        iszero(c1) || _f_axpy!(col, v1, c1, rows)
                        c2 = -conj(_fg(vp, j))
                        iszero(c2) || _f_axpy!(col, wp, c2, rows)
                    end
                end
            end
        end
    end
    return nothing
end

# Low-precision QR sweeps lose about n eps; iterate Float16 in Float32 and
# Float32 in Float64 (as the values-only B'B path does), then round back.
for (R, W) in ((Float16, Float32), (Float32, Float64))
    @eval function _s_bidiag_qr!(
        d::Vector{$R},
        e::Vector{$R},
        Ub::Union{Nothing,Matrix{$R}},
        Vb::Union{Nothing,Matrix{$R}},
    )
        dw = Vector{$W}(d)
        ew = Vector{$W}(e)
        Uw = Ub === nothing ? nothing : Matrix{$W}(undef, size(Ub)...)
        Vw = Vb === nothing ? nothing : Matrix{$W}(undef, size(Vb)...)
        _s_bidiag_qr!(dw, ew, Uw, Vw)
        copyto!(d, dw)
        copyto!(e, ew)
        Ub === nothing || copyto!(Ub, Uw)
        Vb === nothing || copyto!(Vb, Vw)
        return nothing
    end
end

function _s_bidiag_qr!(
    d::Vector{R}, e::Vector{R}, Ub::Union{Nothing,Matrix{R}}, Vb::Union{Nothing,Matrix{R}}
) where {R<:AbstractFloat}
    n = length(d)
    want_ub = Ub !== nothing
    want_vb = Vb !== nothing
    if want_ub
        fill!(Ub, zero(R))
        for i in 1:n
            Ub[i, i] = one(R)
        end
    end
    if want_vb
        fill!(Vb, zero(R))
        for i in 1:n
            Vb[i, i] = one(R)
        end
    end
    n == 0 && return nothing
    maxv = zero(R)
    @inbounds for i in 1:n
        maxv = max(maxv, abs(d[i]))
        maxv = max(maxv, abs(e[i]))
    end
    maxv == zero(R) && return nothing
    maxv = _s_rescale_tridiag!(d, e, maxv)
    epsR = eps(R)
    eps2 = epsR * epsR
    sml = floatmin(R)
    # Generous per-eigenvalue sweep budget (LAPACK's dsteqr allows 30 per
    # eigenvalue), as in the Zig kernels.
    max_iters = max(60, 30 * sizeof(R)) * max(n, 10)
    converged = false
    # max_iters sweeps, plus one final convergence test after the last one.
    for iter in 1:(max_iters + 1)
        @inbounds for i in 1:(n - 1)
            if abs2(e[i]) <= eps2 * abs(d[i] * d[i + 1]) + sml
                e[i] = zero(R)
            end
        end
        endc = n
        while endc >= 2 && abs2(e[endc - 1]) <= sml
            endc -= 1
        end
        if endc == 1
            converged = true
            break
        end
        iter > max_iters && break
        start1 = endc
        while start1 > 1 && e[start1 - 1] != zero(R)
            start1 -= 1
        end
        found_zero = false
        @inbounds for i in start1:(endc - 1)
            if abs(d[i]) <= epsR
                found_zero = true
                val = e[i]
                e[i] = zero(R)
                for j in (i + 1):endc
                    c, s = _s_givens(d[j], val)
                    d[j] = c * d[j] - s * val
                    if j < endc
                        val = s * e[j]
                        e[j] = c * e[j]
                    end
                    # rot.transpose() right-applied to columns (j, i)
                    want_vb && _s_rot_cols!(Vb, n, j, i, n, c, s)
                end
            end
        end
        if found_zero
            continue
        end
        # shift from trailing 2x2 of B^T B
        end2 = endc - 1
        end1 = endc
        t00 = abs2(d[end2])
        if endc - start1 + 1 > 2
            t00 += abs2(e[endc - 2])
        end
        t11 = abs2(d[end1]) + abs2(e[end2])
        t01 = d[end2] * e[end2]
        t01_2 = abs2(t01)
        mu = if t01_2 > sml
            dd = (t00 - t11) * convert(R, 0.5)
            delta = sqrt(abs2(dd) + t01_2)
            dd < zero(R) && (delta = -delta)
            t11 - t01_2 / (dd + delta)
        else
            t11
        end
        y = abs2(d[start1]) - mu
        z = d[start1] * e[start1]
        for k in start1:(endc - 1)
            c, s = _s_givens(y, z)
            if k > start1
                @inbounds e[k - 1] = abs(c * y - s * z)
            end
            k1 = k + 1
            @inbounds begin
                dk = d[k]
                tmp0 = c * dk - s * e[k]
                tmp1 = s * dk + c * e[k]
                d[k] = tmp0
                e[k] = tmp1
                y = tmp0
                z = -s * d[k1]
                d[k1] = c * d[k1]
            end
            want_ub && _s_rot_cols!(Ub, n, k, k1, n, c, s)
            c2, s2 = _s_givens(y, z)
            c, s = c2, s2
            @inbounds begin
                d[k] = c * y - s * z
                tmp0 = c * e[k] - s * d[k1]
                tmp1 = s * e[k] + c * d[k1]
                e[k] = tmp0
                d[k1] = tmp1
                if k < endc - 1
                    y = e[k]
                    z = -s * e[k1]
                    e[k1] = c * e[k1]
                end
            end
            want_vb && _s_rot_cols!(Vb, n, k, k1, n, c, s)
        end
    end
    converged || error("svd: bidiagonal QR did not converge")
    # positive diagonal, flipping V columns
    @inbounds for j in 1:n
        if d[j] < zero(R)
            d[j] = -d[j]
            if want_vb
                p = _fpadd(pointer(Vb), (j - 1) * n)
                for i in 0:(n - 1)
                    unsafe_store!(p, -unsafe_load(p, i + 1), i + 1)
                end
            end
        end
    end
    # descending singular values
    @inbounds for k in 1:n
        mv = d[k]
        idx = k
        for kk in (k + 1):n
            if d[kk] > mv
                mv = d[kk]
                idx = kk
            end
        end
        if idx != k
            d[k], d[idx] = d[idx], d[k]
            want_ub && _s_swap_cols!(Ub, n, k, idx)
            want_vb && _s_swap_cols!(Vb, n, k, idx)
        end
    end
    @inbounds for i in 1:n
        d[i] *= maxv
        e[i] *= maxv
    end
    return nothing
end

# Fast path for SVD of a real upper-bidiagonal matrix: form the symmetric
# tridiagonal B'B and solve it with the divide-and-conquer tridiagonal
# eigensolver, then recover U = B V / sigma.  This is the normal-equations
# shortcut and is only used when the bidiagonal is well conditioned; the
# caller falls back to the Golub-Kahan QR solver otherwise.
# The fast bidiagonal SVD goes through the eigenvalues of B'B, which squares
# the condition number: its error is about eps(Rw) * cond(B)^2. It is only
# accurate when run in a much wider type, so Float16/Float32 use it in Float64
# (with cond(B) < 2000 that error stays below eps(Float32)); every other type
# always takes Golub-Kahan QR.
function _s_svd_fast_type(::Type{R}) where {R<:Real}
    return (R === Float16 || R === Float32) ? Float64 : nothing
end

function _s_bidiag_svd_fast(
    d::Vector{R}, e::Vector{R}, threads::Integer, ws, A
) where {R<:Real}
    n = length(d)
    n == 0 && return false
    Rw = _s_svd_fast_type(R)
    Rw === nothing && return false
    dw = Vector{Rw}(undef, n)
    ew = Vector{Rw}(undef, n)
    @inbounds for i in 1:n
        dw[i] = Rw(d[i])
        ew[i] = Rw(e[i])
    end
    dq = Vector{Rw}(undef, n)
    sq = Vector{Rw}(undef, n)
    @inbounds for i in 1:n
        dq[i] = dw[i] * dw[i] + (i > 1 ? ew[i - 1] * ew[i - 1] : zero(Rw))
        sq[i] = i < n ? dw[i] * ew[i] : zero(Rw)
    end
    qvec = Matrix{Rw}(undef, n, n)
    wsR = _dense_factor_workspace(A, Rw, nothing, threads)
    _s_tridiag_dc!(dq, sq, qvec; threads=threads, ws=wsR)
    dq[1] <= zero(Rw) && return false
    smax = sqrt(max(dq[n], zero(Rw)))
    smin = sqrt(max(dq[1], zero(Rw)))
    # Squaring the condition number in B'B loses accuracy; only use this
    # path when the condition number is modest.
    (smax <= zero(Rw) || smin <= smax * convert(Rw, 5e-4)) && return false
    Ub = Matrix{R}(undef, n, n)
    Vb = Matrix{R}(undef, n, n)
    @inbounds for j in 1:n
        src = n + 1 - j
        sj = sqrt(max(dq[src], zero(Rw)))
        for i in 1:n
            Vb[i, j] = R(qvec[i, src])
        end
        for i in 1:n
            bv = dw[i] * qvec[i, src]
            if i < n
                bv += ew[i] * qvec[i + 1, src]
            end
            Ub[i, j] = R(bv / sj)
        end
        d[j] = R(sj)
    end
    fill!(e, zero(R))
    return Ub, Vb
end

function _s_svd_tall(
    A::Matrix{T}, full::Bool; threads::Integer=1, ws=nothing
) where {T<:Number}
    m, n = size(A)
    R = _real_type(T)
    d = zeros(R, n)
    e = zeros(R, n)
    Lstore = Matrix{T}(undef, m, n)
    Rstore = Matrix{T}(undef, n, max(n - 1, 0))
    tauL = Vector{T}(undef, n)
    tauR = Vector{T}(undef, max(n - 1, 0))
    _s_bidiag!(A, d, e, Lstore, Rstore, tauL, tauR)
    dkeep = copy(d)
    ekeep = copy(e)
    fast = _s_bidiag_svd_fast(d, e, threads, ws, A)
    if fast === false
        copyto!(d, dkeep)
        copyto!(e, ekeep)
        Ub = Matrix{R}(undef, n, n)
        Vb = Matrix{R}(undef, n, n)
        _s_bidiag_qr!(d, e, Ub, Vb)
        # The bidiagonal QR routine solves the lower-bidiagonal factor while the
        # bidiagonalization produces an upper-bidiagonal one; transpose swaps the
        # singular vector factors.
        Ub, Vb = Vb, Ub
    else
        Ub, Vb = fast
    end
    q = full ? m : n
    XU = zeros(T, m, q)
    @inbounds for j in 1:n, i in 1:n
        XU[i, j] = _f_to_T(T, Ub[i, j])
    end
    if full
        @inbounds for j in (n + 1):m
            XU[j, j] = one(T)
        end
    end
    _s_apply_embedded_reflectors!(XU, Lstore, tauL, m, n, 0, threads, ws)
    XV = Matrix{T}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        XV[i, j] = _f_to_T(T, Vb[i, j])
    end
    max(n - 1, 0) > 0 &&
        _s_apply_embedded_reflectors!(XV, Rstore, tauR, n, n - 1, 1, threads, ws)
    return XU, d, XV
end

function _s_svd(
    A::AbstractMatrix{T}; full::Bool=false, threads::Integer=1, ws=nothing
) where {T<:Number}
    m, n = size(A)
    At, scale, iswide = _s_copy_scaled_svd(A)
    if isnan(scale)
        R = _real_type(T)
        k = min(m, n)
        U = fill(_s_nan(T), m, full ? m : k)
        Vt = fill(_s_nan(T), full ? n : k, n)
        return _s_svd_factor(A, U, fill(_s_nan(R), k), Vt, full, m, n)
    end
    U, S, V = _s_svd_tall(At, full; threads=threads, ws=ws)
    if !iszero(scale)
        @inbounds for i in eachindex(S)
            S[i] *= scale
        end
    end
    if !iswide
        # U is m x q, V is n x n; Vt = V^H
        Vt = Matrix{T}(undef, n, n)
        @inbounds for j in 1:n, i in 1:n
            Vt[i, j] = conj(V[j, i])
        end
        return _s_svd_factor(A, U, S, Vt, full, m, n)
    else
        # At = U At_S V^H => A = V * S * U^H
        # U_A = V (m x m), Vt_A = U^H (size(U,2) x size(U,1))
        nr = size(U, 2)
        nc = size(U, 1)
        Vt = Matrix{T}(undef, nr, nc)
        @inbounds for j in 1:nc, i in 1:nr
            Vt[i, j] = conj(U[j, i])
        end
        return _s_svd_factor(A, V, S, Vt, full, m, n)
    end
end

"""
    Jabr.svd(A; full=false, threads=..., ws=nothing) -> SVDFactor

Dense singular value decomposition of a rectangular matrix.  Returns
`U`, descending real singular values `S`, and `Vt = V'` (also available as
`F.V`).  With `full=false` (default) `U` is `m×min(m,n)` and `Vt` is
`min(m,n)×n`; with `full=true` both factors are square orthogonal/unitary
matrices.
"""
function svd(
    A::AbstractMatrix; full::Bool=false, threads::Integer=_default_threads(), ws=nothing
)
    T = eltype(A)
    _s_check_scalar(T)
    _s_check_family(A)
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    if _is_zig_dense(A)
        return _zig_svd(A; full=full, threads=threads, ws=ws)
    end
    w = _dense_factor_workspace(A, T, ws, threads)
    return _s_svd(A; full=full, threads=threads, ws=w)
end

function _s_copy_scaled_svd(A::AbstractMatrix{T}) where {T<:Number}
    m, n = size(A)
    iswide = m < n
    R = _real_type(T)
    At = iswide ? Matrix{T}(undef, n, m) : Matrix{T}(undef, m, n)
    if iswide
        @inbounds for j in 1:m, i in 1:n
            At[i, j] = conj(A[j, i])
        end
    else
        @inbounds for j in 1:n, i in 1:m
            At[i, j] = A[i, j]
        end
    end
    scale = zero(R)
    @inbounds for v in At
        a = abs(v)
        scale = _s_maxabs_step(scale, a)
    end
    if !iszero(scale)
        scale = _s_pow2floor(scale)
        if scale < floatmin(R)
            @inbounds for j in 1:size(At, 2), i in 1:size(At, 1)
                At[i, j] /= scale
            end
        else
            invs = inv(scale)
            @inbounds for j in 1:size(At, 2), i in 1:size(At, 1)
                At[i, j] *= invs
            end
        end
    end
    return At, scale, iswide
end

function _s_svdvals(A::AbstractMatrix{T}; threads::Integer=1, ws=nothing) where {T<:Number}
    At, scale, _ = _s_copy_scaled_svd(A)
    m2, n2 = size(At)
    R = _real_type(T)
    isnan(scale) && return fill(_s_nan(R), min(m2, n2))
    d = zeros(R, min(m2, n2))
    e = zeros(R, min(m2, n2))
    emptyT = Matrix{T}(undef, 0, 0)
    tauL = Vector{T}(undef, n2)
    tauR = Vector{T}(undef, max(n2 - 1, 0))
    _s_bidiag!(At, d, e, emptyT, emptyT, tauL, tauR; want_store=false)
    # Fast singular-value path through the eigenvalues of B'B (fall back to
    # Golub-Kahan QR if the bidiagonal is ill conditioned).
    used_fast = false
    Rw = _s_svd_fast_type(R)
    if Rw !== nothing && m2 >= n2 && n2 > 0
        dw = Vector{Rw}(undef, n2)
        ew = Vector{Rw}(undef, n2)
        @inbounds for i in 1:n2
            dw[i] = Rw(d[i])
            ew[i] = Rw(e[i])
        end
        dq = Vector{Rw}(undef, n2)
        sq = Vector{Rw}(undef, n2)
        @inbounds for i in 1:n2
            dq[i] = dw[i] * dw[i] + (i > 1 ? ew[i - 1] * ew[i - 1] : zero(Rw))
            sq[i] = i < n2 ? dw[i] * ew[i] : zero(Rw)
        end
        _s_tridiag_dc_values!(dq, sq)
        if dq[1] > zero(Rw)
            smax = sqrt(max(dq[n2], zero(Rw)))
            smin = sqrt(dq[1])
            if smax > zero(Rw) && smin > smax * convert(Rw, 5e-4)
                @inbounds for j in 1:n2
                    d[j] = R(sqrt(max(dq[n2 + 1 - j], zero(Rw))))
                end
                used_fast = true
            end
        end
    end
    used_fast || _s_bidiag_qr!(d, e, nothing, nothing)
    if !iszero(scale)
        @inbounds for i in eachindex(d)
            d[i] *= scale
        end
    end
    return d
end

"""
    Jabr.svdvals(A; threads=..., ws=nothing) -> Vector

Return the descending singular values of `A` without accumulating singular
vectors.
"""
function svdvals(A::AbstractMatrix; threads::Integer=_default_threads(), ws=nothing)
    T = eltype(A)
    _s_check_scalar(T)
    _s_check_family(A)
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    if _is_zig_dense(A)
        return _zig_svdvals(A; threads=threads, ws=ws)
    end
    w = _dense_factor_workspace(A, T, ws, threads)
    return _s_svdvals(A; threads=threads, ws=w)
end

# ---------------------------------------------------------------------------
# General eigenvalue decomposition (Hessenberg reduction + complex Schur QR)
# ---------------------------------------------------------------------------

@inline function _s_givens_c(a::C, b::C) where {C<:Complex}
    R = real(C)
    if iszero(b)
        return one(R), zero(C)
    end
    r = hypot(abs(a), abs(b))
    if iszero(a)
        return zero(R), conj(b) / abs(b)
    end
    aa = abs(a)
    c = aa / r
    s = a * conj(b) / (r * aa)
    return c, s
end

@inline function _s_left_rot!(
    M::Matrix{Complex{R}}, ld::Int, k::Int, k1::Int, j0::Int, j1::Int, c::R, s::Complex{R}
) where {R<:Real}
    C = Complex{R}
    p = pointer(M)
    sr = R(real(s))
    si = R(imag(s))
    nsr = -sr
    nsi = si
    @inbounds for j in j0:j1
        off = (j - 1) * ld
        p1 = _fpadd(p, off + (k - 1))
        p2 = _fpadd(p, off + (k1 - 1))
        a = unsafe_load(p1)
        b = unsafe_load(p2)
        ar = R(real(a))
        ai = R(imag(a))
        br = R(real(b))
        bi = R(imag(b))
        unsafe_store!(p1, C(c * ar + sr * br - si * bi, c * ai + sr * bi + si * br))
        unsafe_store!(p2, C(nsr * ar - nsi * ai + c * br, nsr * ai + nsi * ar + c * bi))
    end
    return nothing
end

@inline function _s_cmul8(z::NTuple{8,Float64}, mr::Float64, mi::Float64)
    av = JuliaBlas3._v8f64splat(mr)
    sw = (z[2], z[1], z[4], z[3], z[6], z[5], z[8], z[7])
    cv = (-mi, mi, -mi, mi, -mi, mi, -mi, mi)
    return JuliaBlas3._v8f64fmadd(av, z, JuliaBlas3._v8f64mul(sw, cv))
end

@inline function _s_cmul4(z::NTuple{4,Float64}, mr::Float64, mi::Float64)
    av = JuliaBlas3._v4splat(mr)
    sw = (z[2], z[1], z[4], z[3])
    cv = (-mi, mi, -mi, mi)
    return JuliaBlas3._v4fmadd(av, z, JuliaBlas3._v4mul(sw, cv))
end

@inline function _s_cmul16(z::NTuple{16,Float32}, mr::Float32, mi::Float32)
    av = JuliaBlas3._v16f32splat(mr)
    sw = (
        z[2],
        z[1],
        z[4],
        z[3],
        z[6],
        z[5],
        z[8],
        z[7],
        z[10],
        z[9],
        z[12],
        z[11],
        z[14],
        z[13],
        z[16],
        z[15],
    )
    cv = (-mi, mi, -mi, mi, -mi, mi, -mi, mi, -mi, mi, -mi, mi, -mi, mi, -mi, mi)
    return JuliaBlas3._v16f32fmadd(av, z, JuliaBlas3._v16f32mul(sw, cv))
end

@inline function _s_cmul8f(z::NTuple{8,Float32}, mr::Float32, mi::Float32)
    av = JuliaBlas3._v8splat(mr)
    sw = (z[2], z[1], z[4], z[3], z[6], z[5], z[8], z[7])
    cv = (-mi, mi, -mi, mi, -mi, mi, -mi, mi)
    return JuliaBlas3._v8fmadd(av, z, JuliaBlas3._v8mul(sw, cv))
end

@inline function _s_rot_cols_simd!(
    p1::Ptr{ComplexF64}, p2::Ptr{ComplexF64}, nr::Int, c::Float64, s::ComplexF64
)
    r1 = reinterpret(Ptr{Float64}, p1)
    r2 = reinterpret(Ptr{Float64}, p2)
    sr = real(s)
    si = imag(s)
    # first output uses conj(s), second uses -s
    csr = sr
    csi = -si
    nsr = -sr
    nsi = -si
    i = 0
    if JuliaBlas3._HAS_AVX512[]
        cv = JuliaBlas3._v8f64splat(c)
        cs_r = JuliaBlas3._v8f64splat(csr)
        cs_i = (-csi, csi, -csi, csi, -csi, csi, -csi, csi)
        ns_r = JuliaBlas3._v8f64splat(nsr)
        ns_i = (-nsi, nsi, -nsi, nsi, -nsi, nsi, -nsi, nsi)
        @inbounds while i + 4 <= nr
            off = 2i
            av = JuliaBlas3._v8f64load(_fpadd(r1, off))
            bv = JuliaBlas3._v8f64load(_fpadd(r2, off))
            swa = (av[2], av[1], av[4], av[3], av[6], av[5], av[8], av[7])
            swb = (bv[2], bv[1], bv[4], bv[3], bv[6], bv[5], bv[8], bv[7])
            na = JuliaBlas3._v8f64add(
                JuliaBlas3._v8f64mul(cv, av),
                JuliaBlas3._v8f64fmadd(cs_r, bv, JuliaBlas3._v8f64mul(swb, cs_i)),
            )
            nb = JuliaBlas3._v8f64add(
                JuliaBlas3._v8f64fmadd(ns_r, av, JuliaBlas3._v8f64mul(swa, ns_i)),
                JuliaBlas3._v8f64mul(cv, bv),
            )
            JuliaBlas3._v8f64store!(_fpadd(r1, off), na)
            JuliaBlas3._v8f64store!(_fpadd(r2, off), nb)
            i += 4
        end
    else
        cv = JuliaBlas3._v4splat(c)
        cs_r = JuliaBlas3._v4splat(csr)
        cs_i = (-csi, csi, -csi, csi)
        ns_r = JuliaBlas3._v4splat(nsr)
        ns_i = (-nsi, nsi, -nsi, nsi)
        @inbounds while i + 4 <= nr
            off = 2i
            av0 = JuliaBlas3._v4load(_fpadd(r1, off))
            bv0 = JuliaBlas3._v4load(_fpadd(r2, off))
            av1 = JuliaBlas3._v4load(_fpadd(r1, off + 4))
            bv1 = JuliaBlas3._v4load(_fpadd(r2, off + 4))
            swa0 = (av0[2], av0[1], av0[4], av0[3])
            swb0 = (bv0[2], bv0[1], bv0[4], bv0[3])
            swa1 = (av1[2], av1[1], av1[4], av1[3])
            swb1 = (bv1[2], bv1[1], bv1[4], bv1[3])
            na0 = JuliaBlas3._v4add(
                JuliaBlas3._v4mul(cv, av0),
                JuliaBlas3._v4fmadd(cs_r, bv0, JuliaBlas3._v4mul(swb0, cs_i)),
            )
            nb0 = JuliaBlas3._v4add(
                JuliaBlas3._v4fmadd(ns_r, av0, JuliaBlas3._v4mul(swa0, ns_i)),
                JuliaBlas3._v4mul(cv, bv0),
            )
            na1 = JuliaBlas3._v4add(
                JuliaBlas3._v4mul(cv, av1),
                JuliaBlas3._v4fmadd(cs_r, bv1, JuliaBlas3._v4mul(swb1, cs_i)),
            )
            nb1 = JuliaBlas3._v4add(
                JuliaBlas3._v4fmadd(ns_r, av1, JuliaBlas3._v4mul(swa1, ns_i)),
                JuliaBlas3._v4mul(cv, bv1),
            )
            JuliaBlas3._v4store!(_fpadd(r1, off), na0)
            JuliaBlas3._v4store!(_fpadd(r2, off), nb0)
            JuliaBlas3._v4store!(_fpadd(r1, off + 4), na1)
            JuliaBlas3._v4store!(_fpadd(r2, off + 4), nb1)
            i += 4
        end
        @inbounds while i + 2 <= nr
            off = 2i
            av = JuliaBlas3._v4load(_fpadd(r1, off))
            bv = JuliaBlas3._v4load(_fpadd(r2, off))
            swa = (av[2], av[1], av[4], av[3])
            swb = (bv[2], bv[1], bv[4], bv[3])
            na = JuliaBlas3._v4add(
                JuliaBlas3._v4mul(cv, av),
                JuliaBlas3._v4fmadd(cs_r, bv, JuliaBlas3._v4mul(swb, cs_i)),
            )
            nb = JuliaBlas3._v4add(
                JuliaBlas3._v4fmadd(ns_r, av, JuliaBlas3._v4mul(swa, ns_i)),
                JuliaBlas3._v4mul(cv, bv),
            )
            JuliaBlas3._v4store!(_fpadd(r1, off), na)
            JuliaBlas3._v4store!(_fpadd(r2, off), nb)
            i += 2
        end
    end
    @inbounds while i < nr
        idx = 2i + 1
        ar = unsafe_load(r1, idx)
        ai = unsafe_load(r1, idx + 1)
        br = unsafe_load(r2, idx)
        bi = unsafe_load(r2, idx + 1)
        unsafe_store!(r1, c * ar + csr * br - csi * bi, idx)
        unsafe_store!(r1, c * ai + csr * bi + csi * br, idx + 1)
        unsafe_store!(r2, nsr * ar - nsi * ai + c * br, idx)
        unsafe_store!(r2, nsr * ai + nsi * ar + c * bi, idx + 1)
        i += 1
    end
    return nothing
end

@inline function _s_rot_cols_simd!(
    p1::Ptr{ComplexF32}, p2::Ptr{ComplexF32}, nr::Int, c::Float32, s::ComplexF32
)
    r1 = reinterpret(Ptr{Float32}, p1)
    r2 = reinterpret(Ptr{Float32}, p2)
    sr = real(s)
    si = imag(s)
    csr = sr
    csi = -si
    nsr = -sr
    nsi = -si
    i = 0
    if JuliaBlas3._HAS_AVX512[]
        cv = JuliaBlas3._v16f32splat(c)
        cs_r = JuliaBlas3._v16f32splat(csr)
        cs_i = (
            -csi,
            csi,
            -csi,
            csi,
            -csi,
            csi,
            -csi,
            csi,
            -csi,
            csi,
            -csi,
            csi,
            -csi,
            csi,
            -csi,
            csi,
        )
        ns_r = JuliaBlas3._v16f32splat(nsr)
        ns_i = (
            -nsi,
            nsi,
            -nsi,
            nsi,
            -nsi,
            nsi,
            -nsi,
            nsi,
            -nsi,
            nsi,
            -nsi,
            nsi,
            -nsi,
            nsi,
            -nsi,
            nsi,
        )
        @inbounds while i + 8 <= nr
            off = 2i
            av = JuliaBlas3._v16f32load(_fpadd(r1, off))
            bv = JuliaBlas3._v16f32load(_fpadd(r2, off))
            swa = (
                av[2],
                av[1],
                av[4],
                av[3],
                av[6],
                av[5],
                av[8],
                av[7],
                av[10],
                av[9],
                av[12],
                av[11],
                av[14],
                av[13],
                av[16],
                av[15],
            )
            swb = (
                bv[2],
                bv[1],
                bv[4],
                bv[3],
                bv[6],
                bv[5],
                bv[8],
                bv[7],
                bv[10],
                bv[9],
                bv[12],
                bv[11],
                bv[14],
                bv[13],
                bv[16],
                bv[15],
            )
            na = JuliaBlas3._v16f32add(
                JuliaBlas3._v16f32mul(cv, av),
                JuliaBlas3._v16f32fmadd(cs_r, bv, JuliaBlas3._v16f32mul(swb, cs_i)),
            )
            nb = JuliaBlas3._v16f32add(
                JuliaBlas3._v16f32fmadd(ns_r, av, JuliaBlas3._v16f32mul(swa, ns_i)),
                JuliaBlas3._v16f32mul(cv, bv),
            )
            JuliaBlas3._v16f32store!(_fpadd(r1, off), na)
            JuliaBlas3._v16f32store!(_fpadd(r2, off), nb)
            i += 8
        end
    else
        cv = JuliaBlas3._v8splat(c)
        cs_r = JuliaBlas3._v8splat(csr)
        cs_i = (-csi, csi, -csi, csi, -csi, csi, -csi, csi)
        ns_r = JuliaBlas3._v8splat(nsr)
        ns_i = (-nsi, nsi, -nsi, nsi, -nsi, nsi, -nsi, nsi)
        @inbounds while i + 8 <= nr
            off = 2i
            av0 = JuliaBlas3._v8load(_fpadd(r1, off))
            bv0 = JuliaBlas3._v8load(_fpadd(r2, off))
            av1 = JuliaBlas3._v8load(_fpadd(r1, off + 8))
            bv1 = JuliaBlas3._v8load(_fpadd(r2, off + 8))
            swa0 = (av0[2], av0[1], av0[4], av0[3], av0[6], av0[5], av0[8], av0[7])
            swb0 = (bv0[2], bv0[1], bv0[4], bv0[3], bv0[6], bv0[5], bv0[8], bv0[7])
            swa1 = (av1[2], av1[1], av1[4], av1[3], av1[6], av1[5], av1[8], av1[7])
            swb1 = (bv1[2], bv1[1], bv1[4], bv1[3], bv1[6], bv1[5], bv1[8], bv1[7])
            na0 = JuliaBlas3._v8add(
                JuliaBlas3._v8mul(cv, av0),
                JuliaBlas3._v8fmadd(cs_r, bv0, JuliaBlas3._v8mul(swb0, cs_i)),
            )
            nb0 = JuliaBlas3._v8add(
                JuliaBlas3._v8fmadd(ns_r, av0, JuliaBlas3._v8mul(swa0, ns_i)),
                JuliaBlas3._v8mul(cv, bv0),
            )
            na1 = JuliaBlas3._v8add(
                JuliaBlas3._v8mul(cv, av1),
                JuliaBlas3._v8fmadd(cs_r, bv1, JuliaBlas3._v8mul(swb1, cs_i)),
            )
            nb1 = JuliaBlas3._v8add(
                JuliaBlas3._v8fmadd(ns_r, av1, JuliaBlas3._v8mul(swa1, ns_i)),
                JuliaBlas3._v8mul(cv, bv1),
            )
            JuliaBlas3._v8store!(_fpadd(r1, off), na0)
            JuliaBlas3._v8store!(_fpadd(r2, off), nb0)
            JuliaBlas3._v8store!(_fpadd(r1, off + 8), na1)
            JuliaBlas3._v8store!(_fpadd(r2, off + 8), nb1)
            i += 8
        end
        @inbounds while i + 4 <= nr
            off = 2i
            av = JuliaBlas3._v8load(_fpadd(r1, off))
            bv = JuliaBlas3._v8load(_fpadd(r2, off))
            swa = (av[2], av[1], av[4], av[3], av[6], av[5], av[8], av[7])
            swb = (bv[2], bv[1], bv[4], bv[3], bv[6], bv[5], bv[8], bv[7])
            na = JuliaBlas3._v8add(
                JuliaBlas3._v8mul(cv, av),
                JuliaBlas3._v8fmadd(cs_r, bv, JuliaBlas3._v8mul(swb, cs_i)),
            )
            nb = JuliaBlas3._v8add(
                JuliaBlas3._v8fmadd(ns_r, av, JuliaBlas3._v8mul(swa, ns_i)),
                JuliaBlas3._v8mul(cv, bv),
            )
            JuliaBlas3._v8store!(_fpadd(r1, off), na)
            JuliaBlas3._v8store!(_fpadd(r2, off), nb)
            i += 4
        end
    end
    @inbounds while i < nr
        idx = 2i + 1
        ar = unsafe_load(r1, idx)
        ai = unsafe_load(r1, idx + 1)
        br = unsafe_load(r2, idx)
        bi = unsafe_load(r2, idx + 1)
        unsafe_store!(r1, c * ar + csr * br - csi * bi, idx)
        unsafe_store!(r1, c * ai + csr * bi + csi * br, idx + 1)
        unsafe_store!(r2, nsr * ar - nsi * ai + c * br, idx)
        unsafe_store!(r2, nsr * ai + nsi * ar + c * bi, idx + 1)
        i += 1
    end
    return nothing
end

@inline function _s_rot_cols_left!(
    p1::Ptr{ComplexF64}, p2::Ptr{ComplexF64}, nr::Int, c::Float64, s::ComplexF64
)
    _s_rot_cols_simd!(p1, p2, nr, c, conj(s))
    return nothing
end

@inline function _s_rot_cols_left!(
    p1::Ptr{ComplexF32}, p2::Ptr{ComplexF32}, nr::Int, c::Float32, s::ComplexF32
)
    _s_rot_cols_simd!(p1, p2, nr, c, conj(s))
    return nothing
end

@inline function _s_rot_cols_left!(
    p1::Ptr{Complex{R}}, p2::Ptr{Complex{R}}, nr::Int, c::R, s::Complex{R}
) where {R<:Real}
    r1 = reinterpret(Ptr{R}, p1)
    r2 = reinterpret(Ptr{R}, p2)
    sr = R(real(s))
    si = R(imag(s))
    # first output uses s, second uses conj(s)
    @inbounds @simd for i in 0:(nr - 1)
        idx = 2i + 1
        ar = unsafe_load(r1, idx)
        ai = unsafe_load(r1, idx + 1)
        br = unsafe_load(r2, idx)
        bi = unsafe_load(r2, idx + 1)
        unsafe_store!(r1, c * ar + sr * br - si * bi, idx)
        unsafe_store!(r1, c * ai + sr * bi + si * br, idx + 1)
        unsafe_store!(r2, -sr * ar - si * ai + c * br, idx)
        unsafe_store!(r2, -sr * ai + si * ar + c * bi, idx + 1)
    end
    return nothing
end

@inline function _s_right_rotH!(
    M::Matrix{ComplexF64},
    ld::Int,
    k::Int,
    k1::Int,
    r0::Int,
    r1::Int,
    c::Float64,
    s::ComplexF64,
)
    p = pointer(M)
    p1 = _fpadd(p, (k - 1) * ld + (r0 - 1))
    p2 = _fpadd(p, (k1 - 1) * ld + (r0 - 1))
    _s_rot_cols_simd!(p1, p2, r1 - r0 + 1, c, s)
    return nothing
end

@inline function _s_right_rotH!(
    M::Matrix{ComplexF32},
    ld::Int,
    k::Int,
    k1::Int,
    r0::Int,
    r1::Int,
    c::Float32,
    s::ComplexF32,
)
    p = pointer(M)
    p1 = _fpadd(p, (k - 1) * ld + (r0 - 1))
    p2 = _fpadd(p, (k1 - 1) * ld + (r0 - 1))
    _s_rot_cols_simd!(p1, p2, r1 - r0 + 1, c, s)
    return nothing
end

@inline function _s_right_rotH!(
    M::Matrix{Complex{R}}, ld::Int, k::Int, k1::Int, r0::Int, r1::Int, c::R, s::Complex{R}
) where {R<:Real}
    p = pointer(M)
    sr = R(real(s))
    si = R(imag(s))
    csr = sr
    csi = -si
    nsr = -sr
    nsi = -si
    p1 = _fpadd(p, (k - 1) * ld + (r0 - 1))
    p2 = _fpadd(p, (k1 - 1) * ld + (r0 - 1))
    rp1 = reinterpret(Ptr{R}, p1)
    rp2 = reinterpret(Ptr{R}, p2)
    nr = r1 - r0 + 1
    @inbounds @simd for i in 0:(nr - 1)
        idx = 2i + 1
        ar = unsafe_load(rp1, idx)
        ai = unsafe_load(rp1, idx + 1)
        br = unsafe_load(rp2, idx)
        bi = unsafe_load(rp2, idx + 1)
        unsafe_store!(rp1, c * ar + csr * br - csi * bi, idx)
        unsafe_store!(rp1, c * ai + csr * bi + csi * br, idx + 1)
        unsafe_store!(rp2, nsr * ar - nsi * ai + c * br, idx)
        unsafe_store!(rp2, nsr * ai + nsi * ar + c * bi, idx + 1)
    end
    return nothing
end

function _s_hessenberg!(H::Matrix{C}, refl::Matrix{C}, tau::Vector{C}) where {C}
    n = size(H, 1)
    n <= 2 && return nothing
    pH = pointer(H)
    ld = n
    pR = pointer(refl)
    ytmp = Vector{C}(undef, n)
    yp = pointer(ytmp)
    GC.@preserve H refl ytmp begin
        for k in 0:(n - 3)
            s = k + 1
            m = n - s
            x = _fpadd(pH, k * ld + s)
            beta, tk = _s_larfg!(x, m)
            tau[k + 1] = tk
            kv = k + 1
            # store reflector v in refl column kv (off = 1 layout)
            @inbounds for r in 1:kv
                refl[r, kv] = zero(C)
            end
            refl[kv + 1, kv] = one(C)
            @inbounds for j in 1:(m - 1)
                refl[kv + 1 + j, kv] = _fg(x, j)
            end
            vptr = _fpadd(pR, (kv - 1) * n + kv)
            # column k becomes beta e1 below the diagonal
            _fs!(_fpadd(pH, k * ld + s), 0, _f_to_T(C, beta))
            for j in 1:(m - 1)
                _fs!(_fpadd(pH, k * ld + s), j, zero(C))
            end
            ct = conj(tk)
            # left multiply H^H on columns k+1..n-1
            for j in (k + 1):(n - 1)
                col = _fpadd(pH, j * ld + s)
                dot = _f_vdot_conj(vptr, col, m)
                iszero(dot) && continue
                _f_axpy!(col, vptr, -ct * dot, m)
            end
            # right multiply H on columns k+1..n-1 across all rows
            for i in 0:(n - 1)
                _fs!(yp, i, zero(C))
            end
            for j in 0:(m - 1)
                vj = _fg(vptr, j)
                iszero(vj) && continue
                col = _fpadd(pH, (s + j) * ld)
                _f_axpy!(yp, col, vj, n)
            end
            for j in 0:(m - 1)
                vj = _fg(vptr, j)
                cc = tk * conj(vj)
                iszero(cc) && continue
                col = _fpadd(pH, (s + j) * ld)
                _f_axpy!(col, yp, -cc, n)
            end
        end
    end
    return nothing
end

# Ahues-Tisseur deflation test (LAPACK zlahqr) for the subdiagonal H[i, i-1]
# of the transposed Hessenberg matrix HT (HT[c, r] = H[r, c]). Relative to the
# neighbouring entries, so small eigenvalues are not lost to an absolute
# max|H| tolerance.
@inline function _s_cdeflatable(HT::Matrix{C}, i::Int, n::Int, ulp, smlnum) where {C}
    @inbounds begin
        s21 = abs(HT[i - 1, i])
        s21 <= smlnum && return true
        a = HT[i - 1, i - 1]
        b = HT[i, i]
        tst = abs(a) + abs(b)
        if iszero(tst)
            i > 2 && (tst += abs(HT[i - 2, i - 1]))
            i < n && (tst += abs(HT[i, i + 1]))
        end
        s21 <= ulp * tst || return false
        s12 = abs(HT[i, i - 1])
        ab = max(s21, s12)
        ba = min(s21, s12)
        aa = max(abs(b), abs(a - b))
        bb = min(abs(b), abs(a - b))
        sc = aa + ab
        return ba * (ab / sc) <= max(smlnum, ulp * (bb * (aa / sc)))
    end
end

# Float16 has too little exponent range below the matrix scale for the
# relative deflation test (its products underflow); iterate in ComplexF32.
function _s_schur_qr!(H::Matrix{ComplexF16}, Z::Union{Nothing,Matrix{ComplexF16}})
    Hw = Matrix{ComplexF32}(H)
    Zw = Z === nothing ? nothing : Matrix{ComplexF32}(undef, size(Z)...)
    _s_schur_qr!(Hw, Zw)
    copyto!(H, Hw)
    Z === nothing || copyto!(Z, Zw)
    return nothing
end

function _s_schur_qr!(H::Matrix{C}, Z::Union{Nothing,Matrix{C}}) where {C}
    ftz = _s_ftz_enter(H, 1)
    try
        return _s_schur_qr_sweep!(H, Z)
    finally
        _s_ftz_leave(ftz)
    end
end

function _s_schur_qr_sweep!(H::Matrix{C}, Z::Union{Nothing,Matrix{C}}) where {C}
    R = real(C)
    n = size(H, 1)
    want_z = Z !== nothing
    if want_z
        fill!(Z, zero(C))
        for i in 1:n
            Z[i, i] = one(C)
        end
    end
    n <= 1 && return nothing
    epsR = eps(R)
    maxv = zero(R)
    @inbounds for v in H
        a = abs(v)
        a > maxv && (maxv = a)
    end
    maxv == zero(R) && return nothing
    # Underflow floor of the deflation test, as in the real path (ComplexF16
    # runs in ComplexF32, where floatmin/eps is far below any matrix scale).
    smlnum = floatmin(R) / epsR
    # Run the sweep on the transposed matrix HT (HT[j,i] = H[i,j]).  A left
    # rotation of H then updates two contiguous columns of HT, while the
    # shorter right rotation stays strided.  This makes the dominant rank-2
    # update vectorizable on column-major storage.
    HT = Matrix{C}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        HT[j, i] = H[i, j]
    end
    pHT = pointer(HT)
    GC.@preserve HT begin
        m = n
        iter = 0
        kdefl = 0
        # As in LAPACK's zlahqr (and the Zig kernel), bound the iterations
        # spent on each deflation.
        max_iters = 30 * max(10, n)
        while m > 1
            # deflate converged small subdiagonals from the bottom
            while m > 1
                i = m
                if _s_cdeflatable(HT, i, n, epsR, smlnum)
                    HT[i - 1, i] = zero(C)
                    m -= 1
                    kdefl = 0
                    iter = 0
                else
                    break
                end
            end
            m <= 1 && break
            l = m
            while l > 1
                if _s_cdeflatable(HT, l, n, epsR, smlnum)
                    HT[l - 1, l] = zero(C)
                    break
                end
                l -= 1
            end
            # Wilkinson shift of the trailing 2x2 block of the active block,
            # with periodic exceptional shifts to break unitary/symmetric cycles.
            kdefl += 1
            a = HT[m - 1, m - 1]
            b = HT[m, m - 1]
            cc = HT[m - 1, m]
            d = HT[m, m]
            delta = (a - d) * convert(C, 0.5)
            disc = sqrt(delta * delta + b * cc)
            l1 = d + delta + disc
            l2 = d + delta - disc
            mu = abs(l1 - d) <= abs(l2 - d) ? l1 : l2
            if kdefl % 20 == 0
                mu = HT[m, m] + convert(C, 0.75) * abs(real(HT[m - 1, m]))
            elseif kdefl % 10 == 0
                mu = HT[l, l] + convert(C, 0.75) * abs(real(HT[l, l + 1]))
            end
            iter += 1
            if iter > max_iters
                error("eigen: Schur QR did not converge")
            end
            # Implicit shifted QR step by chasing the bulge with Givens
            # rotations (the complex analogue of the classic Hessenberg sweep).
            @inbounds for k in l:(m - 1)
                x, y = if k == l
                    (HT[k, k] - mu, HT[k, k + 1])
                else
                    (HT[k - 1, k], HT[k - 1, k + 1])
                end
                c, s = _s_givens_c(x, y)
                c0 = max(1, k - 1)
                # Eigenvalues only (no Z): as zlahqr with wantt = false, keep
                # the rotations inside the active window [l, m).
                c_end = want_z ? n : m
                r0 = want_z ? 1 : l
                # conceptual left rotation of H rows k,k+1, columns c0..c_end
                p1 = _fpadd(pHT, (k - 1) * n + (c0 - 1))
                p2 = _fpadd(pHT, k * n + (c0 - 1))
                _s_rot_cols_left!(p1, p2, c_end - c0 + 1, c, s)
                # conceptual right rotation of H columns k,k+1, rows r0..r1
                r1 = min(k + 2, m)
                _s_left_rot!(HT, n, k, k + 1, r0, r1, c, conj(s))
                if Z !== nothing
                    _s_right_rotH!(Z, n, k, k + 1, 1, n, c, s)
                end
            end
        end
    end
    @inbounds for j in 1:n, i in 1:n
        H[i, j] = HT[j, i]
    end
    return nothing
end

# Copy and scale a general matrix into a complex work matrix.
function _s_to_complex_scaled(A::AbstractMatrix, ::Type{C}, n::Int) where {C<:Complex}
    R = real(C)
    scale = zero(R)
    @inbounds for j in 1:n, i in 1:n
        a = abs(A[i, j])
        scale = _s_maxabs_step(scale, a)
    end
    H = Matrix{C}(undef, n, n)
    if iszero(scale) || isnan(scale)
        fill!(H, zero(C))
        return H, scale
    end
    scale = _s_pow2floor(scale)
    invs = inv(scale)
    tiny = scale < floatmin(R)
    @inbounds for j in 1:n, i in 1:n
        H[i, j] = convert(C, _s_unscale(A[i, j], scale, invs, tiny))
    end
    return H, scale
end

function _s_general_eigen(
    A::AbstractMatrix{T}; threads::Integer=1, ws=nothing
) where {T<:Number}
    n = size(A, 1)
    R = _real_type(T)
    T <: Real && return _s_general_eigen_real(A; threads=threads, ws=ws)
    C = T <: Complex ? T : Complex{R}
    # Complex input: the caller's (already validated) workspace has type C.
    wC = ws === nothing ? _dense_factor_workspace(A, C, nothing, threads) : ws
    if n == 0
        vals = C[]
        vecs = _tight_alloc_like(A, C, 0, 0)
        return EigenFactor(vals, vecs, false, 0)
    end
    H, scale = _s_to_complex_scaled(A, C, n)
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
    refl = Matrix{C}(undef, n, n)
    tau = Vector{C}(undef, max(n - 2, 0))
    _s_hessenberg!(H, refl, tau)
    Z = Matrix{C}(undef, n, n)
    _s_schur_qr!(H, Z)
    Y = _s_schur_eigenvectors(H)
    W = Matrix{C}(undef, n, n)
    gemm!(W, Z, Y, one(C), zero(C); threads=threads, ws=wC)
    max(n - 2, 0) > 0 &&
        _s_apply_embedded_reflectors!(W, refl, tau, n, n - 2, 1, threads, wC)
    vals = Vector{C}(undef, n)
    @inbounds for i in 1:n
        vals[i] = H[i, i] * scale
    end
    vecs = _s_copy_layout(W, A)
    return EigenFactor(vals, vecs, false, n)
end

function _jl_eigen_general(A::AbstractMatrix; threads::Integer=1, ws=nothing)
    return _s_general_eigen(A; threads=threads, ws=ws)
end

function _s_general_eigvals(A::AbstractMatrix; threads::Integer=1, ws=nothing)
    n = size(A, 1)
    T = eltype(A)
    R = _real_type(T)
    T <: Real && return _s_general_eigvals_real(A; threads=threads, ws=ws)
    C = T <: Complex ? T : Complex{R}
    # No gemm on this path: the (already validated) workspace is not needed.
    if n == 0
        return C[]
    end
    H, scale = _s_to_complex_scaled(A, C, n)
    isnan(scale) && return fill(_s_nan(C), n)
    if iszero(scale)
        return zeros(C, n)
    end
    refl = Matrix{C}(undef, n, n)
    tau = Vector{C}(undef, max(n - 2, 0))
    _s_hessenberg!(H, refl, tau)
    _s_schur_qr!(H, nothing)
    vals = Vector{C}(undef, n)
    @inbounds for i in 1:n
        vals[i] = H[i, i] * scale
    end
    return vals
end

function _jl_eigvals_general(A::AbstractMatrix; threads::Integer=1, ws=nothing)
    return _s_general_eigvals(A; threads=threads, ws=ws)
end

function _s_hermitian_eigvals(
    A::AbstractMatrix{T}; uplo=:U, threads::Integer=1, ws=nothing
) where {T<:Number}
    size(A, 1) == size(A, 2) ||
        throw(DimensionMismatch("eigvals requires a square matrix, got $(size(A))"))
    n = size(A, 1)
    R = _real_type(T)
    n == 0 && return R[]
    P, upper, herm = _sym_source(A, uplo)
    (T <: Real || herm) ||
        throw(ArgumentError("Hermitian eigvals needs a Hermitian matrix"))
    scale = zero(R)
    @inbounds for j in 1:n
        for i in (upper ? (1:j) : (j:n))
            v = _sym_read(P, i, j, upper, true)
            a = abs(v)
            scale = _s_maxabs_step(scale, a)
        end
    end
    isnan(scale) && return fill(_s_nan(R), n)
    scale == zero(R) && return zeros(R, n)
    Awork = Matrix{T}(undef, n, n)
    scale = _s_pow2floor(scale)
    if scale < floatmin(R)
        @inbounds for j in 1:n
            for i in 1:j
                v = convert(T, _sym_read(P, i, j, upper, true) / scale)
                if i == j
                    v = _f_to_T(T, real(v))
                end
                Awork[i, j] = v
                Awork[j, i] = conj(v)
            end
        end
    else
        invs = inv(scale)
        @inbounds for j in 1:n
            for i in 1:j
                v = convert(T, _sym_read(P, i, j, upper, true) * invs)
                if i == j
                    v = _f_to_T(T, real(v))
                end
                Awork[i, j] = v
                Awork[j, i] = conj(v)
            end
        end
    end
    d = Vector{R}(undef, n)
    e = zeros(R, n)
    tau = Vector{T}(undef, max(n - 1, 0))
    _s_sym_tridiag!(Awork, d, e, tau; threads=threads, ws=ws)
    _s_tridiag_dc_values!(d, e)
    @inbounds for i in 1:n
        d[i] *= scale
    end
    return d
end

function _s_inv_dense(V::Matrix{T}) where {T<:Number}
    n = size(V, 1)
    A = copy(V)
    invA = zeros(T, n, n)
    for i in 1:n
        invA[i, i] = one(T)
    end
    @inbounds for k in 1:n
        piv = k
        best = abs(A[k, k])
        for i in (k + 1):n
            a = abs(A[i, k])
            if a > best
                best = a
                piv = i
            end
        end
        if piv != k
            for j in 1:n
                t = A[k, j]
                A[k, j] = A[piv, j]
                A[piv, j] = t
                t = invA[k, j]
                invA[k, j] = invA[piv, j]
                invA[piv, j] = t
            end
        end
        d = A[k, k]
        iszero(d) && throw(SingularException(k))
        invd = inv(d)
        for j in 1:n
            A[k, j] *= invd
            invA[k, j] *= invd
        end
        for i in 1:n
            i == k && continue
            f = A[i, k]
            iszero(f) && continue
            for j in 1:n
                A[i, j] -= f * A[k, j]
                invA[i, j] -= f * invA[k, j]
            end
        end
    end
    # V singular to working precision: cond1(V) * eps not clearly below 1
    # (NaN included) means V * D * inv(V) carries no correct digits.
    c = _s_norm1(V) * _s_norm1(invA) * eps(real(T))
    c < 1 || throw(SingularException(n))
    return invA
end

# Defective input (a Jordan block [λ c; 0 λ]) yields eigenvector columns whose
# angle satisfies sin θ ≈ 2 eps |λ| / |c|. Columns closer than 8 eps in sin θ
# (measured in Float64 for Float16/Float32) are treated as parallel, so V is
# singular to working precision. A defective block with |c| much smaller than
# |λ| cannot be told apart from an ill-conditioned diagonalizable one; there
# the reconstruction has an error of about |c|, as with LAPACK eigenvectors.
function _s_check_independent(V::Matrix{T}) where {T<:Number}
    n = size(V, 2)
    R = real(T)
    W = R <: Union{Float16,Float32} ? Float64 : R
    C = T <: Complex ? Complex{W} : W
    Vw = Matrix{C}(undef, size(V)...)
    @inbounds for j in 1:n
        # scale by the largest entry first so tiny or huge columns neither
        # underflow nor overflow the sum of squares.
        mx = zero(W)
        for i in axes(V, 1)
            mx = max(mx, abs(C(V[i, j])))
        end
        (iszero(mx) || !isfinite(mx)) && throw(SingularException(j))
        s = zero(W)
        for i in axes(V, 1)
            Vw[i, j] = C(V[i, j]) / mx
            s += abs2(Vw[i, j])
        end
        invn = inv(sqrt(s))
        for i in axes(V, 1)
            Vw[i, j] *= invn
        end
    end
    tol = 8 * W(eps(R))
    @inbounds for j in 2:n, k in 1:(j - 1)
        s = zero(C)
        for i in axes(Vw, 1)
            s += conj(Vw[i, k]) * Vw[i, j]
        end
        r = zero(W)
        for i in axes(Vw, 1)
            r += abs2(Vw[i, j] - s * Vw[i, k])
        end
        sqrt(r) <= tol && throw(SingularException(j))
    end
    return nothing
end

function _s_norm1(M::Matrix)
    nrm = zero(real(eltype(M)))
    @inbounds for j in axes(M, 2)
        s = zero(nrm)
        for i in axes(M, 1)
            s += abs(M[i, j])
        end
        nrm = max(nrm, s)
    end
    return nrm
end

# Reconstruct V * Diagonal(values) * inv(V) (V * Diagonal * V' when Hermitian).
# A general factorization whose eigenvector matrix is singular to working
# precision (a defective matrix, such as a Jordan block) throws
# `Jabr.SingularException`.
function Base.Matrix(F::EigenFactor{T}) where {T}
    n = F.n
    V = Matrix(F.vectors)
    out = Matrix{T}(undef, n, n)
    vals = F.values
    if F.hermitian
        @inbounds for j in 1:n, i in 1:n
            s = zero(T)
            for k in 1:n
                s += V[i, k] * _f_to_T(T, vals[k]) * conj(V[j, k])
            end
            out[i, j] = s
        end
    else
        _s_check_independent(V)
        invV = _s_inv_dense(V)
        @inbounds for j in 1:n, i in 1:n
            s = zero(T)
            for k in 1:n
                s += V[i, k] * vals[k] * invV[k, j]
            end
            out[i, j] = s
        end
    end
    return out
end

function Base.Matrix(F::SVDFactor{T}) where {T}
    m, n = F.m, F.n
    U = F.U
    Vt = F.Vt
    S = F.S
    r = min(m, n)
    out = zeros(T, m, n)
    @inbounds for k in 1:r
        sk = S[k]
        iszero(sk) && continue
        for j in 1:n
            v = Vt[k, j] * sk
            iszero(v) && continue
            for i in 1:m
                out[i, j] += U[i, k] * v
            end
        end
    end
    return out
end

"""
    Jabr.eigvals(A; uplo=:U, hermitian=nothing, threads=..., ws=nothing) -> Vector

Return eigenvalues of a square matrix without accumulating eigenvectors.
Hermitian/symmetric inputs give real ascending eigenvalues; general inputs
give complex eigenvalues.

$(_S_WS_DOC)
"""
function eigvals(
    A::AbstractMatrix;
    uplo=:U,
    hermitian::Union{Nothing,Bool}=nothing,
    threads::Integer=_default_threads(),
    ws=nothing,
)
    size(A, 1) == size(A, 2) ||
        throw(DimensionMismatch("eigvals requires a square matrix, got $(size(A))"))
    # Validate uplo up front: the general path never reads it, so a typo
    # would otherwise pass silently.
    _parse_uplo(uplo)
    threads >= 1 || throw(ArgumentError("threads must be >= 1"))
    T = eltype(A)
    _s_check_scalar(T)
    _s_check_family(A)
    k = _kind(A)
    is_sym_wrapper = k === :sym || k === :psym
    herm_input = if hermitian === nothing
        is_sym_wrapper && (T <: Real || _sym_source(A, uplo)[3])
    else
        hermitian
    end
    if herm_input
        if _is_zig_dense(A)
            return _zig_eigvals_sym(A; uplo=uplo, threads=threads, ws=ws)
        end
        w = _dense_factor_workspace(A, T, ws, threads)
        return _s_hermitian_eigvals(A; uplo=uplo, threads=threads, ws=w)
    end
    if _is_zig_dense(A)
        return _zig_eigvals_general(A; threads=threads, ws=ws)
    end
    # Julia-family general eigenvalues run no gemm: check a caller's
    # workspace, but do not create (and cache) one.
    ws === nothing || _dense_factor_workspace(A, T, ws, threads)
    return _jl_eigvals_general(A; threads=threads, ws=nothing)
end

# ---------------------------------------------------------------------------
# Zig-family dispatch through the C ABI
# ---------------------------------------------------------------------------

function _zig_spectral_input(P::AbstractMatrix, ::Type{T}) where {T<:Number}
    P isa Zig.LayoutMatrix{T} && return P
    S = Zig.ColMajorMatrix{T}(undef, size(P)...)
    _copy_matrix!(S, P)
    return S
end

function _zig_eigen_sym_values(
    A, ::Val{want_vectors}; uplo=:U, threads::Integer=1, ws=nothing
) where {want_vectors}
    size(A, 1) == size(A, 2) ||
        throw(DimensionMismatch("eigen requires a square matrix, got $(size(A))"))
    T = eltype(A)
    R = _real_type(T)
    n = size(A, 1)
    P, upper, herm = _sym_source(A, uplo)
    (T <: Real || herm) || throw(ArgumentError("Hermitian eigen needs a Hermitian matrix"))
    w = _dense_factor_workspace(A, T, ws, threads)
    Pin = _zig_spectral_input(P, T)
    tag = _ZIG_FACTOR_TAGS[T]
    fp = _zig_factor_sym(T, Symbol("jabr_", tag, "_eigen_sym"))
    values = Vector{R}(undef, n)
    vecs = want_vectors ? Zig.ColMajorMatrix{T}(undef, n, n) : nothing
    info = Ref{Csize_t}(0)
    st = GC.@preserve w Pin values vecs info begin
        da = Ref(_zig_desc(Pin))
        dv = vecs === nothing ? Ptr{Zig._Mat}(0) : Ref(_zig_desc(vecs))
        @ccall gc_safe = true $fp(
            w.ptr::Ptr{Cvoid},
            da::Ptr{Zig._Mat},
            pointer(values)::Ptr{Cvoid},
            dv::Ptr{Zig._Mat},
            Cint(upper)::Cint,
            Cint(herm)::Cint,
            Csize_t(threads)::Csize_t,
            info::Ref{Csize_t},
        )::Cint
    end
    _factor_status!(st, "eigen_sym", info[])
    return values, vecs
end

function _zig_eigen_sym(A; uplo=:U, threads::Integer=1, ws=nothing)
    values, vecs = _zig_eigen_sym_values(A, Val(true); uplo=uplo, threads=threads, ws=ws)
    return EigenFactor(values, vecs, true, size(A, 1))
end

function _zig_eigvals_sym(A; uplo=:U, threads::Integer=1, ws=nothing)
    values, _ = _zig_eigen_sym_values(A, Val(false); uplo=uplo, threads=threads, ws=ws)
    return values
end

function _zig_eigen_general_values(
    A, ::Val{want_vectors}; threads::Integer=1, ws=nothing
) where {want_vectors}
    size(A, 1) == size(A, 2) ||
        throw(DimensionMismatch("eigen requires a square matrix, got $(size(A))"))
    n = size(A, 1)
    T = eltype(A)
    R = _real_type(T)
    C = T <: Complex ? T : Complex{R}
    # Float32/Float64 inputs use the native real Schur path with complex
    # outputs; complex inputs call the complex Schur path directly. Other real
    # types (Float16, Float80, Float128) have no native real path, so they are
    # widened to complex and take the complex path (outputs are complex anyway).
    S = (T <: Real && !(T === Float32 || T === Float64)) ? C : T
    Pin = if A isa Zig.LayoutMatrix{S}
        A
    else
        P = Zig.ColMajorMatrix{S}(undef, n, n)
        @inbounds for j in 1:n, i in 1:n
            P[i, j] = convert(S, A[i, j])
        end
        P
    end
    # A caller's workspace must match the input type. The widened types run
    # entirely in complex arithmetic, so there the caller's workspace is only
    # checked and the native call uses a cached complex one.
    w = if S === T
        _dense_factor_workspace(A, T, ws, threads)
    else
        ws === nothing || _dense_factor_workspace(A, T, ws, threads)
        Zig.isavailable(S) || throw(
            ArgumentError(
                "Zig general eigen of a $T matrix runs in $S arithmetic, which " *
                "this libjabr build does not include; add the " *
                "\"$(_ZIG_FACTOR_TAGS[S])\" type to the Zig type preference",
            ),
        )
        _dense_factor_workspace(A, S, nothing, threads)
    end
    tag = _ZIG_FACTOR_TAGS[S]
    fp = _zig_factor_sym(S, Symbol("jabr_", tag, "_eigen_general"))
    values = Vector{C}(undef, n)
    vecs = want_vectors ? Zig.ColMajorMatrix{C}(undef, n, n) : nothing
    info = Ref{Csize_t}(0)
    st = GC.@preserve w Pin values vecs info begin
        da = Ref(_zig_desc(Pin))
        dv = vecs === nothing ? Ptr{Zig._Mat}(0) : Ref(_zig_desc(vecs))
        @ccall gc_safe = true $fp(
            w.ptr::Ptr{Cvoid},
            da::Ptr{Zig._Mat},
            pointer(values)::Ptr{Cvoid},
            dv::Ptr{Zig._Mat},
            Csize_t(threads)::Csize_t,
            info::Ref{Csize_t},
        )::Cint
    end
    _factor_status!(st, "eigen_general", info[])
    return values, vecs
end

function _zig_eigen_general(A; threads::Integer=1, ws=nothing)
    values, vecs = _zig_eigen_general_values(A, Val(true); threads=threads, ws=ws)
    return EigenFactor(values, vecs, false, size(A, 1))
end

function _zig_eigvals_general(A; threads::Integer=1, ws=nothing)
    values, _ = _zig_eigen_general_values(A, Val(false); threads=threads, ws=ws)
    return values
end

function _zig_svd_impl(
    A, ::Val{want_vectors}; full::Bool=false, threads::Integer=1, ws=nothing
) where {want_vectors}
    T = eltype(A)
    R = _real_type(T)
    m, n = size(A)
    w = _dense_factor_workspace(A, T, ws, threads)
    Pin = _zig_spectral_input(A, T)
    tag = _ZIG_FACTOR_TAGS[T]
    fp = _zig_factor_sym(T, Symbol("jabr_", tag, "_svd_factor"))
    S = Vector{R}(undef, min(m, n))
    if want_vectors
        qu = full ? m : min(m, n)
        qvt = full ? n : min(m, n)
        U = Zig.ColMajorMatrix{T}(undef, m, qu)
        Vt = Zig.ColMajorMatrix{T}(undef, qvt, n)
    else
        U = nothing
        Vt = nothing
    end
    info = Ref{Csize_t}(0)
    st = GC.@preserve w Pin S U Vt info begin
        da = Ref(_zig_desc(Pin))
        du = U === nothing ? Ptr{Zig._Mat}(0) : Ref(_zig_desc(U))
        dvt = Vt === nothing ? Ptr{Zig._Mat}(0) : Ref(_zig_desc(Vt))
        @ccall gc_safe = true $fp(
            w.ptr::Ptr{Cvoid},
            da::Ptr{Zig._Mat},
            du::Ptr{Zig._Mat},
            pointer(S)::Ptr{Cvoid},
            dvt::Ptr{Zig._Mat},
            Cint(full)::Cint,
            Csize_t(threads)::Csize_t,
            info::Ref{Csize_t},
        )::Cint
    end
    _factor_status!(st, "svd_factor", info[])
    return U, S, Vt
end

function _zig_svd(A; full::Bool=false, threads::Integer=1, ws=nothing)
    U, S, Vt = _zig_svd_impl(A, Val(true); full=full, threads=threads, ws=ws)
    return SVDFactor(U, S, Vt, full, size(A, 1), size(A, 2))
end

function _zig_svdvals(A; threads::Integer=1, ws=nothing)
    _, S, _ = _zig_svd_impl(A, Val(false); full=false, threads=threads, ws=ws)
    return S
end
