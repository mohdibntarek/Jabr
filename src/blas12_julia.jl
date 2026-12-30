# Pure-Julia BLAS level-1 and level-2 kernels.
#
# These operate on logical vectors (any `AbstractVector`, including strided
# and reversed views) and on three matrix storage schemes:
#   * `_Dense(A)`: any `AbstractMatrix` (layout matrices, `Matrix`, views);
#   * `_Band(AB, kl, ku)`: BLAS band storage, `A[i, j] = AB[ku + 1 + i - j, j]`;
#   * `_Packed(AP, n, upper)`: BLAS packed triangle (column-major order).
# Symmetric/Hermitian/triangular operations read one stored triangle; the
# loops only touch stored entries (O(n·k) for band, O(n²/2) for packed).
# Level-1/2 work is memory bound, so the kernels are straightforward loops;
# dense matrix-vector products pick the loop order that streams contiguous
# memory for the operand's layout.
module JuliaBlas12

# ---------------------------------------------------------------------------
# Storage accessors
# ---------------------------------------------------------------------------

struct _Dense{M<:AbstractMatrix}
    A::M
end
struct _Band{M<:AbstractMatrix}
    AB::M
    kl::Int
    ku::Int
end
struct _Packed{V<:AbstractVector}
    AP::V
    n::Int
    upper::Bool
end

@inline _get(S::_Dense, i::Int, j::Int) = @inbounds S.A[i, j]
@inline _get(S::_Band, i::Int, j::Int) = @inbounds S.AB[S.ku + 1 + i - j, j]
@inline _pidx(S::_Packed, i::Int, j::Int) =
    S.upper ? i + ((j * (j - 1)) >> 1) : i + (((j - 1) * (2 * S.n - j)) >> 1)
@inline _get(S::_Packed, i::Int, j::Int) = @inbounds S.AP[_pidx(S, i, j)]
@inline _set!(S::_Dense, v, i::Int, j::Int) = (@inbounds S.A[i, j] = v; nothing)
@inline _set!(S::_Band, v, i::Int, j::Int) =
    (@inbounds S.AB[S.ku + 1 + i - j, j] = v; nothing)
@inline _set!(S::_Packed, v, i::Int, j::Int) = (@inbounds S.AP[_pidx(S, i, j)] = v; nothing)

# Stored row range of column `j` (`tri` = 0 full, 1 upper, 2 lower), m rows.
@inline function _rng(S::_Dense, j::Int, m::Int, tri::Int)
    tri == 0 && return 1:m
    return tri == 1 ? (1:min(j, m)) : (j:m)
end
@inline function _rng(S::_Band, j::Int, m::Int, tri::Int)
    lo = max(1, j - S.ku)
    hi = min(m, j + S.kl)
    tri == 1 && (hi = min(hi, j))
    tri == 2 && (lo = max(lo, j))
    return lo:hi
end
@inline _rng(S::_Packed, j::Int, m::Int, tri::Int) = S.upper ? (1:j) : (j:S.n)

@inline _cj(x, c::Bool) = c ? conj(x) : x
@inline _realpart(x::Real) = x
@inline _realpart(x::Complex) = complex(real(x), zero(real(x)))
@inline _realpart(x) = x

# Row-major dense operands stream rows; everything else streams columns.
_rowfirst(A::AbstractMatrix) = _rowfirst_strides(A)
function _rowfirst_strides(A::AbstractMatrix)
    try
        s = strides(A)
        return s[2] == 1 && s[1] != 1
    catch
        return false
    end
end

# ---------------------------------------------------------------------------
# Level 1
# ---------------------------------------------------------------------------

"""
    dotu(x, y) = Σ x[i] * y[i]
"""
function dotu(x::AbstractVector, y::AbstractVector)
    n = length(x)
    length(y) == n ||
        throw(DimensionMismatch("dot: x has length $n, y has length $(length(y))"))
    s = zero(promote_type(eltype(x), eltype(y)))
    @inbounds @simd for i in 1:n
        s = muladd(x[i], y[i], s)
    end
    return s
end

"""
    dotc(x, y) = Σ conj(x[i]) * y[i]
"""
function dotc(x::AbstractVector, y::AbstractVector)
    n = length(x)
    length(y) == n ||
        throw(DimensionMismatch("dot: x has length $n, y has length $(length(y))"))
    s = zero(promote_type(eltype(x), eltype(y)))
    @inbounds @simd for i in 1:n
        s = muladd(conj(x[i]), y[i], s)
    end
    return s
end

# Scaled sum of squares (no intermediate overflow/underflow).
@inline function _ssq_add(scale, ssq, a)
    iszero(a) && return (scale, ssq)
    if scale < a
        return (a, one(ssq) + ssq * (scale / a) * (scale / a))
    else
        # `a == scale` adds exactly 1, also for a second infinity.
        r = a == scale ? one(a) : a / scale
        return (scale, ssq + r * r)
    end
end

"""
    nrm2(x) = sqrt(Σ |x[i]|²), computed with scaling (no spurious overflow).
"""
function nrm2(x::AbstractVector{T}) where {T}
    R = real(float(T))
    scale = zero(R)
    ssq = one(R)
    @inbounds for i in eachindex(x)
        v = x[i]
        if v isa Complex
            scale, ssq = _ssq_add(scale, ssq, R(abs(real(v))))
            scale, ssq = _ssq_add(scale, ssq, R(abs(imag(v))))
        else
            scale, ssq = _ssq_add(scale, ssq, R(abs(v)))
        end
    end
    return scale * sqrt(ssq)
end

@inline _abs1(v::Complex) = abs(real(v)) + abs(imag(v))
@inline _abs1(v) = abs(v)

"""
    asum(x) = Σ |real(x[i])| + |imag(x[i])|
"""
function asum(x::AbstractVector{T}) where {T}
    s = zero(real(T))
    @inbounds @simd for i in eachindex(x)
        s += _abs1(x[i])
    end
    return s
end

"""
    iamax(x) -> Int

First index of the maximum `|real(x[i])| + |imag(x[i])|` (0 for empty `x`;
NaNs are skipped as in reference BLAS).
"""
function iamax(x::AbstractVector)
    n = length(x)
    n == 0 && return 0
    best = 1
    m = _abs1(@inbounds x[firstindex(x)])
    @inbounds for i in 2:n
        v = _abs1(x[firstindex(x) + i - 1])
        if v > m
            m = v
            best = i
        end
    end
    return best
end

"""
    axpy!(a, x, y): y = a * x + y
"""
function axpy!(a, x::AbstractVector, y::AbstractVector)
    n = length(x)
    length(y) == n ||
        throw(DimensionMismatch("axpy!: x has length $n, y has length $(length(y))"))
    iszero(a) && return y
    @inbounds @simd for i in 1:n
        y[i] = muladd(a, x[i], y[i])
    end
    return y
end

"""
    axpby!(a, x, b, y): y = a * x + b * y
"""
function axpby!(a, x::AbstractVector, b, y::AbstractVector)
    n = length(x)
    length(y) == n ||
        throw(DimensionMismatch("axpby!: x has length $n, y has length $(length(y))"))
    if iszero(b)
        @inbounds for i in 1:n
            y[i] = a * x[i]
        end
    else
        @inbounds @simd for i in 1:n
            y[i] = muladd(a, x[i], b * y[i])
        end
    end
    return y
end

"""
    scal!(a, x): x = a * x
"""
function scal!(a, x::AbstractVector)
    @inbounds @simd for i in eachindex(x)
        x[i] = a * x[i]
    end
    return x
end

"""
    copy!(y, x): y = x
"""
function copy!(y::AbstractVector, x::AbstractVector)
    length(y) == length(x) || throw(DimensionMismatch("copy!: lengths differ"))
    @inbounds for i in 1:length(x)
        y[i] = x[i]
    end
    return y
end

"""
    swap!(x, y): exchange x and y
"""
function swap!(x::AbstractVector, y::AbstractVector)
    length(y) == length(x) || throw(DimensionMismatch("swap!: lengths differ"))
    @inbounds for i in 1:length(x)
        x[i], y[i] = y[i], x[i]
    end
    return x, y
end

"""
    rot!(x, y, c, s): (x, y) = (c*x + s*y, -conj(s)*x + c*y) with real `c`.
"""
function rot!(x::AbstractVector, y::AbstractVector, c, s)
    length(y) == length(x) || throw(DimensionMismatch("rot!: lengths differ"))
    @inbounds for i in 1:length(x)
        xi, yi = x[i], y[i]
        x[i] = c * xi + s * yi
        y[i] = c * yi - conj(s) * xi
    end
    return x, y
end

"""
    rotg(a, b) -> (c, s, r)

Plane rotation with `[c s; -conj(s) c] * [a; b] = [r; 0]` (real `c`), as in
reference BLAS `xROTG`.
"""
function rotg(a::T, b::T) where {T<:Real}
    R = float(T)
    a, b = R(a), R(b)
    roe = abs(a) > abs(b) ? a : b
    scale = abs(a) + abs(b)
    iszero(scale) && return (one(R), zero(R), zero(R))
    r = scale * sqrt((a / scale)^2 + (b / scale)^2)
    r = copysign(one(R), roe) * r
    return (a / r, b / r, r)
end
function rotg(a::T, b::T) where {T<:Complex}
    R = real(float(T))
    a, b = complex(float(a)), complex(float(b))
    aa = abs(a)
    iszero(aa) && return (zero(R), one(typeof(a)), b)
    scale = aa + abs(b)
    nrm = scale * sqrt(abs(a / scale)^2 + abs(b / scale)^2)
    alpha = a / aa
    return (aa / nrm, alpha * conj(b) / nrm, alpha * nrm)
end
rotg(a, b) = rotg(promote(a, b)...)

"""
    rotm!(x, y, param)

Apply the modified Givens rotation `H` encoded in `param` (as produced by
[`rotmg`](@ref)): `[x y] = [x y] * Hᵀ` elementwise, real vectors only.
"""
function rotm!(
    x::AbstractVector{T}, y::AbstractVector{T}, param::AbstractVector
) where {T<:Real}
    length(y) == length(x) || throw(DimensionMismatch("rotm!: lengths differ"))
    flag = param[1]
    flag == -2 && return x, y
    if flag < 0
        h11, h21, h12, h22 = param[2], param[3], param[4], param[5]
    elseif flag == 0
        h11, h21, h12, h22 = one(T), param[3], param[4], one(T)
    else
        h11, h21, h12, h22 = param[2], -one(T), one(T), param[5]
    end
    @inbounds for i in 1:length(x)
        w, z = x[i], y[i]
        x[i] = w * h11 + z * h12
        y[i] = w * h21 + z * h22
    end
    return x, y
end

"""
    rotmg(d1, d2, x1, y1) -> (d1, d2, x1, param)

Construct the modified Givens rotation that zeros the second component of
`[sqrt(d1)*x1; sqrt(d2)*y1]` (reference BLAS `xROTMG`).
"""
function rotmg(d1::T, d2::T, x1::T, y1::T) where {T<:AbstractFloat}
    gam = T(4096)
    gamsq = gam * gam
    rgamsq = one(T) / gamsq
    param = zeros(T, 5)
    h11 = h12 = h21 = h22 = zero(T)
    flag = zero(T)
    if d1 < 0
        flag = -one(T)
        d1 = d2 = x1 = zero(T)
    else
        p2 = d2 * y1
        if iszero(p2)
            param[1] = -2one(T)
            return (d1, d2, x1, param)
        end
        p1 = d1 * x1
        q2 = p2 * y1
        q1 = p1 * x1
        if abs(q1) > abs(q2)
            h21 = -y1 / x1
            h12 = p2 / p1
            u = one(T) - h12 * h21
            if u > 0
                flag = zero(T)
                d1 /= u
                d2 /= u
                x1 *= u
            else
                flag = -one(T)
                h11 = h12 = h21 = h22 = zero(T)
                d1 = d2 = x1 = zero(T)
            end
        else
            if q2 < 0
                flag = -one(T)
                h11 = h12 = h21 = h22 = zero(T)
                d1 = d2 = x1 = zero(T)
            else
                flag = one(T)
                h11 = p1 / p2
                h22 = x1 / y1
                u = one(T) + h11 * h22
                temp = d2 / u
                d2 = d1 / u
                d1 = temp
                x1 = y1 * u
            end
        end
        if !iszero(d1)
            while d1 <= rgamsq || d1 >= gamsq
                if flag == 0
                    h11 = one(T)
                    h22 = one(T)
                    flag = -one(T)
                else
                    h21 = -one(T)
                    h12 = one(T)
                    flag = -one(T)
                end
                if d1 <= rgamsq
                    d1 *= gam^2
                    x1 /= gam
                    h11 /= gam
                    h12 /= gam
                else
                    d1 /= gam^2
                    x1 *= gam
                    h11 *= gam
                    h12 *= gam
                end
            end
        end
        if !iszero(d2)
            while abs(d2) <= rgamsq || abs(d2) >= gamsq
                if flag == 0
                    h11 = one(T)
                    h22 = one(T)
                    flag = -one(T)
                else
                    h21 = -one(T)
                    h12 = one(T)
                    flag = -one(T)
                end
                if abs(d2) <= rgamsq
                    d2 *= gam^2
                    h21 /= gam
                    h22 /= gam
                else
                    d2 /= gam^2
                    h21 *= gam
                    h22 *= gam
                end
            end
        end
    end
    if flag < 0
        param[2] = h11
        param[3] = h21
        param[4] = h12
        param[5] = h22
    elseif flag == 0
        param[3] = h21
        param[4] = h12
    else
        param[2] = h11
        param[5] = h22
    end
    param[1] = flag
    return (d1, d2, x1, param)
end

# ---------------------------------------------------------------------------
# Level 2: general
# ---------------------------------------------------------------------------

@inline function _scale_y!(y::AbstractVector, b)
    if iszero(b)
        fill!(y, zero(eltype(y)))
    elseif !isone(b)
        @inbounds for i in eachindex(y)
            y[i] = b * y[i]
        end
    end
    return y
end

"""
    gemv!(y, S, m, n, x, a, b, tr, cj)

`y = a * op(A) * x + b * y` for the `m × n` matrix in storage `S` (dense or
band), with op = transpose (`tr`) and/or conjugate (`cj`).
"""
function gemv!(
    y::AbstractVector, S, m::Int, n::Int, x::AbstractVector, a, b, tr::Bool, cj::Bool
)
    length(y) == (tr ? n : m) && length(x) == (tr ? m : n) || throw(
        DimensionMismatch(
            "gemv!: op(A) is $(tr ? (n, m) : (m, n)), x has length $(length(x)), y has length $(length(y))",
        ),
    )
    _scale_y!(y, b)
    (m == 0 || n == 0 || iszero(a)) && return y
    if S isa _Dense && _rowfirst(S.A)
        A = S.A
        if !tr
            @inbounds for i in 1:m
                s = zero(eltype(y))
                @simd for j in 1:n
                    s = muladd(_cj(A[i, j], cj), x[j], s)
                end
                y[i] += a * s
            end
        else
            @inbounds for i in 1:m
                t = a * x[i]
                @simd for j in 1:n
                    y[j] = muladd(_cj(A[i, j], cj), t, y[j])
                end
            end
        end
        return y
    end
    @inbounds for j in 1:n
        r = _rng(S, j, m, 0)
        if !tr
            t = a * x[j]
            @simd for i in r
                y[i] = muladd(_cj(_get(S, i, j), cj), t, y[i])
            end
        else
            s = zero(eltype(y))
            @simd for i in r
                s = muladd(_cj(_get(S, i, j), cj), x[i], s)
            end
            y[j] += a * s
        end
    end
    return y
end

"""
    ger!(S, m, n, x, y, a, cjy): A = a * x * op(y)ᵀ + A (op = conj when `cjy`).
"""
function ger!(S, m::Int, n::Int, x::AbstractVector, y::AbstractVector, a, cjy::Bool)
    length(x) == m && length(y) == n || throw(
        DimensionMismatch(
            "ger!: A is $(m)×$(n), x has length $(length(x)), y has length $(length(y))"
        ),
    )
    iszero(a) && return S
    if S isa _Dense && _rowfirst(S.A)
        A = S.A
        @inbounds for i in 1:m
            t = a * x[i]
            @simd for j in 1:n
                A[i, j] = muladd(t, _cj(y[j], cjy), A[i, j])
            end
        end
        return S
    end
    @inbounds for j in 1:n
        t = a * _cj(y[j], cjy)
        @simd for i in 1:m
            _set!(S, muladd(x[i], t, _get(S, i, j)), i, j)
        end
    end
    return S
end

# ---------------------------------------------------------------------------
# Level 2: symmetric / Hermitian
# ---------------------------------------------------------------------------

"""
    symv!(y, S, n, upper, herm, x, a, b)

`y = a * A * x + b * y` with `A` symmetric (`herm = false`) or Hermitian read
from the stored triangle (`upper`) of storage `S` (dense, band or packed),
conjugated when `cja`.
"""
function symv!(
    y::AbstractVector,
    S,
    n::Int,
    upper::Bool,
    herm::Bool,
    x::AbstractVector,
    a,
    b,
    cja::Bool=false,
)
    length(y) == n && length(x) == n || throw(
        DimensionMismatch(
            "symv!: A is $(n)×$(n), x has length $(length(x)), y has length $(length(y))",
        ),
    )
    _scale_y!(y, b)
    (n == 0 || iszero(a)) && return y
    tri = upper ? 1 : 2
    @inbounds for j in 1:n
        t1 = a * x[j]
        t2 = zero(eltype(y))
        for i in _rng(S, j, n, tri)
            v = _cj(_get(S, i, j), cja)
            if i == j
                y[j] += (herm ? _realpart(v) : v) * t1
            else
                y[i] = muladd(v, t1, y[i])
                t2 = muladd(herm ? conj(v) : v, x[i], t2)
            end
        end
        y[j] += a * t2
    end
    return y
end

"""
    syr!(S, n, upper, herm, x, a): A = a*x*xᵀ + A (herm: a*x*xᴴ + A, real `a`)
on the stored triangle; Hermitian updates leave a real diagonal.
"""
function syr!(S, n::Int, upper::Bool, herm::Bool, x::AbstractVector, a, cv::Bool=false)
    length(x) == n ||
        throw(DimensionMismatch("syr!: A is $(n)×$(n), x has length $(length(x))"))
    tri = upper ? 1 : 2
    @inbounds for j in 1:n
        t = a * _cj(_cj(x[j], cv), herm)
        for i in _rng(S, j, n, tri)
            v = muladd(_cj(x[i], cv), t, _get(S, i, j))
            _set!(S, (herm && i == j) ? _realpart(v) : v, i, j)
        end
    end
    return S
end

"""
    syr2!(S, n, upper, herm, x, y, a)

A = a*x*yᵀ + a*y*xᵀ + A, or (herm) a*x*yᴴ + conj(a)*y*xᴴ + A, on the stored triangle.
"""
function syr2!(
    S,
    n::Int,
    upper::Bool,
    herm::Bool,
    x::AbstractVector,
    y::AbstractVector,
    a,
    cv::Bool=false,
)
    length(x) == n && length(y) == n || throw(
        DimensionMismatch(
            "syr2!: A is $(n)×$(n), x has length $(length(x)), y has length $(length(y))",
        ),
    )
    tri = upper ? 1 : 2
    ac = herm ? conj(a) : a
    @inbounds for j in 1:n
        t1 = a * _cj(_cj(y[j], cv), herm)
        t2 = ac * _cj(_cj(x[j], cv), herm)
        for i in _rng(S, j, n, tri)
            v = muladd(_cj(x[i], cv), t1, muladd(_cj(y[i], cv), t2, _get(S, i, j)))
            _set!(S, (herm && i == j) ? _realpart(v) : v, i, j)
        end
    end
    return S
end

# ---------------------------------------------------------------------------
# Level 2: triangular
# ---------------------------------------------------------------------------

"""
    trmv!(S, n, upper, tr, cj, unit, x): x = op(A) * x, A triangular from the
stored triangle of storage `S`.
"""
function trmv!(S, n::Int, upper::Bool, tr::Bool, cj::Bool, unit::Bool, x::AbstractVector)
    length(x) == n ||
        throw(DimensionMismatch("trmv!: A is $(n)×$(n), x has length $(length(x))"))
    tri = upper ? 1 : 2
    @inbounds if !tr
        js = upper ? (1:n) : (n:-1:1)
        for j in js
            t = x[j]
            iszero(t) && continue
            for i in _rng(S, j, n, tri)
                i == j && continue
                x[i] = muladd(_cj(_get(S, i, j), cj), t, x[i])
            end
            x[j] = unit ? t : _cj(_get(S, j, j), cj) * t
        end
    else
        js = upper ? (n:-1:1) : (1:n)
        for j in js
            s = unit ? x[j] : _cj(_get(S, j, j), cj) * x[j]
            for i in _rng(S, j, n, tri)
                i == j && continue
                s = muladd(_cj(_get(S, i, j), cj), x[i], s)
            end
            x[j] = s
        end
    end
    return x
end

"""
    trsv!(S, n, upper, tr, cj, unit, x): solve op(A) * x = b in place.
"""
function trsv!(S, n::Int, upper::Bool, tr::Bool, cj::Bool, unit::Bool, x::AbstractVector)
    length(x) == n ||
        throw(DimensionMismatch("trsv!: A is $(n)×$(n), x has length $(length(x))"))
    tri = upper ? 1 : 2
    @inbounds if !tr
        js = upper ? (n:-1:1) : (1:n)
        for j in js
            unit || (x[j] = x[j] / _cj(_get(S, j, j), cj))
            t = x[j]
            iszero(t) && continue
            for i in _rng(S, j, n, tri)
                i == j && continue
                x[i] -= _cj(_get(S, i, j), cj) * t
            end
        end
    else
        js = upper ? (1:n) : (n:-1:1)
        for j in js
            s = x[j]
            for i in _rng(S, j, n, tri)
                i == j && continue
                s -= _cj(_get(S, i, j), cj) * x[i]
            end
            x[j] = unit ? s : s / _cj(_get(S, j, j), cj)
        end
    end
    return x
end

end # module JuliaBlas12
