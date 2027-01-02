# Fast low-level kernels used by the dense factorizations in
# `src/factorizations.jl`.
#
# The factorization factor data are dense column-major layout matrices.  The
# blocked drivers call these pointer-level helpers for panels and recursive
# sub-blocks so the panel arithmetic stays cache-resident and vectorizes,
# while the large trailing updates use the workspace BLAS-3 kernels.

@inline _fpadd(p::Ptr{T}, n::Integer) where {T} = p + n * sizeof(T)
@inline _fg(p::Ptr{T}, i::Int) where {T} = unsafe_load(p, i + 1)
@inline _fs!(p::Ptr{T}, i::Int, v) where {T} = unsafe_store!(p, v, i + 1)

@inline _f_wide() = JuliaBlas3._HAS_AVX512[]
@inline _f_absmax(x::Real) = abs(x)
@inline _f_absmax(x::Complex) = max(abs(real(x)), abs(imag(x)))
@inline _f_absmax(x) = abs(x)
@inline _f_abs1(x::Real) = abs(x)
@inline _f_abs1(x::Complex) = abs(real(x)) + abs(imag(x))
@inline _f_abs1(x) = abs(x)
@inline _f_abs2(x::Real) = x * x
@inline _f_abs2(x::Complex) = real(x) * real(x) + imag(x) * imag(x)
@inline _f_abs2(x) = real(x * conj(x))

@inline function _f_sum4(t::NTuple{4,T}) where {T}
    return (t[1] + t[2]) + (t[3] + t[4])
end
@inline function _f_sum8(t::NTuple{8,T}) where {T}
    return (((t[1] + t[2]) + (t[3] + t[4])) + ((t[5] + t[6]) + (t[7] + t[8])))
end
@inline function _f_sum16(t::NTuple{16,T}) where {T}
    return _f_sum8((
        t[1] + t[9],
        t[2] + t[10],
        t[3] + t[11],
        t[4] + t[12],
        t[5] + t[13],
        t[6] + t[14],
        t[7] + t[15],
        t[8] + t[16],
    ))
end

# Width-generic real SIMD helpers for the complex factorization panels. The
# narrow (AVX2/NEON-width) and wide (AVX-512-width) paths share the same fused
# algorithms instead of the narrow path splitting into one pass per column.
@inline _f_vload(::Val{4}, p::Ptr{Float64}) = JuliaBlas3._v4load(p)
@inline _f_vload(::Val{8}, p::Ptr{Float64}) = JuliaBlas3._v8f64load(p)
@inline _f_vload(::Val{8}, p::Ptr{Float32}) = JuliaBlas3._v8load(p)
@inline _f_vload(::Val{16}, p::Ptr{Float32}) = JuliaBlas3._v16f32load(p)
@inline _f_vstore!(::Val{4}, p::Ptr{Float64}, v::NTuple{4,Float64}) =
    JuliaBlas3._v4store!(p, v)
@inline _f_vstore!(::Val{8}, p::Ptr{Float64}, v::NTuple{8,Float64}) =
    JuliaBlas3._v8f64store!(p, v)
@inline _f_vstore!(::Val{8}, p::Ptr{Float32}, v::NTuple{8,Float32}) =
    JuliaBlas3._v8store!(p, v)
@inline _f_vstore!(::Val{16}, p::Ptr{Float32}, v::NTuple{16,Float32}) =
    JuliaBlas3._v16f32store!(p, v)
@inline _f_vfmadd(
    ::Val{4}, a::NTuple{4,Float64}, b::NTuple{4,Float64}, c::NTuple{4,Float64}
) = JuliaBlas3._v4fmadd(a, b, c)
@inline _f_vfmadd(
    ::Val{8}, a::NTuple{8,Float64}, b::NTuple{8,Float64}, c::NTuple{8,Float64}
) = JuliaBlas3._v8f64fmadd(a, b, c)
@inline _f_vfmadd(
    ::Val{8}, a::NTuple{8,Float32}, b::NTuple{8,Float32}, c::NTuple{8,Float32}
) = JuliaBlas3._v8fmadd(a, b, c)
@inline _f_vfmadd(
    ::Val{16}, a::NTuple{16,Float32}, b::NTuple{16,Float32}, c::NTuple{16,Float32}
) = JuliaBlas3._v16f32fmadd(a, b, c)
@inline _f_vmul(::Val{4}, a::NTuple{4,Float64}, b::NTuple{4,Float64}) =
    JuliaBlas3._v4mul(a, b)
@inline _f_vmul(::Val{8}, a::NTuple{8,Float64}, b::NTuple{8,Float64}) =
    JuliaBlas3._v8f64mul(a, b)
@inline _f_vmul(::Val{8}, a::NTuple{8,Float32}, b::NTuple{8,Float32}) =
    JuliaBlas3._v8mul(a, b)
@inline _f_vmul(::Val{16}, a::NTuple{16,Float32}, b::NTuple{16,Float32}) =
    JuliaBlas3._v16f32mul(a, b)
@inline _f_vadd(::Val{4}, a::NTuple{4,Float64}, b::NTuple{4,Float64}) =
    JuliaBlas3._v4add(a, b)
@inline _f_vadd(::Val{8}, a::NTuple{8,Float64}, b::NTuple{8,Float64}) =
    JuliaBlas3._v8f64add(a, b)
@inline _f_vadd(::Val{8}, a::NTuple{8,Float32}, b::NTuple{8,Float32}) =
    JuliaBlas3._v8add(a, b)
@inline _f_vadd(::Val{16}, a::NTuple{16,Float32}, b::NTuple{16,Float32}) =
    JuliaBlas3._v16f32add(a, b)
@inline _f_vsplat(::Val{4}, x::Float64) = JuliaBlas3._v4splat(x)
@inline _f_vsplat(::Val{8}, x::Float64) = JuliaBlas3._v8f64splat(x)
@inline _f_vsplat(::Val{8}, x::Float32) = JuliaBlas3._v8splat(x)
@inline _f_vsplat(::Val{16}, x::Float32) = JuliaBlas3._v16f32splat(x)
@inline _f_vswap(::Val{W}, v::NTuple{W,Any}) where {W} =
    ntuple(i -> v[isodd(i) ? i + 1 : i - 1], Val(W))
@inline _f_vsign(::Val{W}, ::Type{R}) where {W,R} =
    ntuple(i -> isodd(i) ? one(R) : -one(R), Val(W))

@inline function _f_axpy!(y::Ptr{Float64}, x::Ptr{Float64}, a::Float64, n::Int)
    if _f_wide()
        av = JuliaBlas3._v8f64splat(a)
        i = 0
        @inbounds while i + 8 <= n
            xv = JuliaBlas3._v8f64load(_fpadd(x, i))
            yv = JuliaBlas3._v8f64load(_fpadd(y, i))
            JuliaBlas3._v8f64store!(_fpadd(y, i), JuliaBlas3._v8f64fmadd(av, xv, yv))
            i += 8
        end
        @inbounds while i < n
            unsafe_store!(y, muladd(a, unsafe_load(x, i + 1), unsafe_load(y, i + 1)), i + 1)
            i += 1
        end
    else
        av = _f_vsplat(Val(4), a)
        i = 0
        @inbounds while i + 4 <= n
            xv = _f_vload(Val(4), _fpadd(x, i))
            yv = _f_vload(Val(4), _fpadd(y, i))
            _f_vstore!(Val(4), _fpadd(y, i), _f_vfmadd(Val(4), av, xv, yv))
            i += 4
        end
        @inbounds while i < n
            unsafe_store!(y, muladd(a, unsafe_load(x, i + 1), unsafe_load(y, i + 1)), i + 1)
            i += 1
        end
    end
    return nothing
end

@inline function _f_axpy!(y::Ptr{Float32}, x::Ptr{Float32}, a::Float32, n::Int)
    if _f_wide()
        av = JuliaBlas3._v16f32splat(a)
        i = 0
        @inbounds while i + 16 <= n
            xv = JuliaBlas3._v16f32load(_fpadd(x, i))
            yv = JuliaBlas3._v16f32load(_fpadd(y, i))
            JuliaBlas3._v16f32store!(_fpadd(y, i), JuliaBlas3._v16f32fmadd(av, xv, yv))
            i += 16
        end
        @inbounds while i < n
            unsafe_store!(y, muladd(a, unsafe_load(x, i + 1), unsafe_load(y, i + 1)), i + 1)
            i += 1
        end
    else
        av = _f_vsplat(Val(8), a)
        i = 0
        @inbounds while i + 8 <= n
            xv = _f_vload(Val(8), _fpadd(x, i))
            yv = _f_vload(Val(8), _fpadd(y, i))
            _f_vstore!(Val(8), _fpadd(y, i), _f_vfmadd(Val(8), av, xv, yv))
            i += 8
        end
        @inbounds while i < n
            unsafe_store!(y, muladd(a, unsafe_load(x, i + 1), unsafe_load(y, i + 1)), i + 1)
            i += 1
        end
    end
    return nothing
end

@inline function _f_scale!(y::Ptr{Float64}, a::Float64, n::Int)
    if _f_wide()
        av = JuliaBlas3._v8f64splat(a)
        i = 0
        @inbounds while i + 8 <= n
            yv = JuliaBlas3._v8f64load(_fpadd(y, i))
            JuliaBlas3._v8f64store!(_fpadd(y, i), JuliaBlas3._v8f64mul(av, yv))
            i += 8
        end
        @inbounds while i < n
            unsafe_store!(y, a * unsafe_load(y, i + 1), i + 1)
            i += 1
        end
    else
        av = _f_vsplat(Val(4), a)
        i = 0
        @inbounds while i + 4 <= n
            yv = _f_vload(Val(4), _fpadd(y, i))
            _f_vstore!(Val(4), _fpadd(y, i), _f_vmul(Val(4), av, yv))
            i += 4
        end
        @inbounds while i < n
            unsafe_store!(y, a * unsafe_load(y, i + 1), i + 1)
            i += 1
        end
    end
    return nothing
end

@inline function _f_scale!(y::Ptr{Float32}, a::Float32, n::Int)
    if _f_wide()
        av = JuliaBlas3._v16f32splat(a)
        i = 0
        @inbounds while i + 16 <= n
            yv = JuliaBlas3._v16f32load(_fpadd(y, i))
            JuliaBlas3._v16f32store!(_fpadd(y, i), JuliaBlas3._v16f32mul(av, yv))
            i += 16
        end
        @inbounds while i < n
            unsafe_store!(y, a * unsafe_load(y, i + 1), i + 1)
            i += 1
        end
    else
        av = _f_vsplat(Val(8), a)
        i = 0
        @inbounds while i + 8 <= n
            yv = _f_vload(Val(8), _fpadd(y, i))
            _f_vstore!(Val(8), _fpadd(y, i), _f_vmul(Val(8), av, yv))
            i += 8
        end
        @inbounds while i < n
            unsafe_store!(y, a * unsafe_load(y, i + 1), i + 1)
            i += 1
        end
    end
    return nothing
end

@inline function _f_vdot_conj(v::Ptr{Float64}, y::Ptr{Float64}, len::Int)
    if _f_wide()
        z = JuliaBlas3._v8f64splat(0.0)
        acc0 = z
        acc1 = z
        acc2 = z
        acc3 = z
        i = 0
        @inbounds while i + 32 <= len
            acc0 = JuliaBlas3._v8f64fmadd(
                JuliaBlas3._v8f64load(_fpadd(v, i)),
                JuliaBlas3._v8f64load(_fpadd(y, i)),
                acc0,
            )
            acc1 = JuliaBlas3._v8f64fmadd(
                JuliaBlas3._v8f64load(_fpadd(v, i + 8)),
                JuliaBlas3._v8f64load(_fpadd(y, i + 8)),
                acc1,
            )
            acc2 = JuliaBlas3._v8f64fmadd(
                JuliaBlas3._v8f64load(_fpadd(v, i + 16)),
                JuliaBlas3._v8f64load(_fpadd(y, i + 16)),
                acc2,
            )
            acc3 = JuliaBlas3._v8f64fmadd(
                JuliaBlas3._v8f64load(_fpadd(v, i + 24)),
                JuliaBlas3._v8f64load(_fpadd(y, i + 24)),
                acc3,
            )
            i += 32
        end
        @inbounds while i + 8 <= len
            acc0 = JuliaBlas3._v8f64fmadd(
                JuliaBlas3._v8f64load(_fpadd(v, i)),
                JuliaBlas3._v8f64load(_fpadd(y, i)),
                acc0,
            )
            i += 8
        end
        acc = JuliaBlas3._v8f64add(
            JuliaBlas3._v8f64add(acc0, acc1), JuliaBlas3._v8f64add(acc2, acc3)
        )
        s = _f_sum8(acc)
        @inbounds while i < len
            s = muladd(unsafe_load(v, i + 1), unsafe_load(y, i + 1), s)
            i += 1
        end
        return s
    else
        s = zero(Float64)
        @inbounds @simd for i in 0:(len - 1)
            s = muladd(unsafe_load(v, i + 1), unsafe_load(y, i + 1), s)
        end
        return s
    end
end

@inline function _f_vdot_conj(v::Ptr{Float32}, y::Ptr{Float32}, len::Int)
    if _f_wide()
        z = JuliaBlas3._v16f32splat(0.0f0)
        acc0 = z
        acc1 = z
        acc2 = z
        acc3 = z
        i = 0
        @inbounds while i + 64 <= len
            acc0 = JuliaBlas3._v16f32fmadd(
                JuliaBlas3._v16f32load(_fpadd(v, i)),
                JuliaBlas3._v16f32load(_fpadd(y, i)),
                acc0,
            )
            acc1 = JuliaBlas3._v16f32fmadd(
                JuliaBlas3._v16f32load(_fpadd(v, i + 16)),
                JuliaBlas3._v16f32load(_fpadd(y, i + 16)),
                acc1,
            )
            acc2 = JuliaBlas3._v16f32fmadd(
                JuliaBlas3._v16f32load(_fpadd(v, i + 32)),
                JuliaBlas3._v16f32load(_fpadd(y, i + 32)),
                acc2,
            )
            acc3 = JuliaBlas3._v16f32fmadd(
                JuliaBlas3._v16f32load(_fpadd(v, i + 48)),
                JuliaBlas3._v16f32load(_fpadd(y, i + 48)),
                acc3,
            )
            i += 64
        end
        @inbounds while i + 16 <= len
            acc0 = JuliaBlas3._v16f32fmadd(
                JuliaBlas3._v16f32load(_fpadd(v, i)),
                JuliaBlas3._v16f32load(_fpadd(y, i)),
                acc0,
            )
            i += 16
        end
        acc = JuliaBlas3._v16f32add(
            JuliaBlas3._v16f32add(acc0, acc1), JuliaBlas3._v16f32add(acc2, acc3)
        )
        s = _f_sum16(acc)
        @inbounds while i < len
            s = muladd(unsafe_load(v, i + 1), unsafe_load(y, i + 1), s)
            i += 1
        end
        return s
    else
        s = zero(Float32)
        @inbounds @simd for i in 0:(len - 1)
            s = muladd(unsafe_load(v, i + 1), unsafe_load(y, i + 1), s)
        end
        return s
    end
end

@inline function _f_vdot_conj4_f64(
    v::Ptr{Float64},
    y0::Ptr{Float64},
    y1::Ptr{Float64},
    y2::Ptr{Float64},
    y3::Ptr{Float64},
    len::Int,
)
    z = JuliaBlas3._v8f64splat(0.0)
    r0 = z
    r1 = z
    r2 = z
    r3 = z
    q = 0
    @inbounds while q + 8 <= len
        xv = JuliaBlas3._v8f64load(_fpadd(v, q))
        r0 = JuliaBlas3._v8f64fmadd(xv, JuliaBlas3._v8f64load(_fpadd(y0, q)), r0)
        r1 = JuliaBlas3._v8f64fmadd(xv, JuliaBlas3._v8f64load(_fpadd(y1, q)), r1)
        r2 = JuliaBlas3._v8f64fmadd(xv, JuliaBlas3._v8f64load(_fpadd(y2, q)), r2)
        r3 = JuliaBlas3._v8f64fmadd(xv, JuliaBlas3._v8f64load(_fpadd(y3, q)), r3)
        q += 8
    end
    s0 = _f_sum8(r0)
    s1 = _f_sum8(r1)
    s2 = _f_sum8(r2)
    s3 = _f_sum8(r3)
    @inbounds while q < len
        xv = unsafe_load(v, q + 1)
        s0 = muladd(xv, unsafe_load(y0, q + 1), s0)
        s1 = muladd(xv, unsafe_load(y1, q + 1), s1)
        s2 = muladd(xv, unsafe_load(y2, q + 1), s2)
        s3 = muladd(xv, unsafe_load(y3, q + 1), s3)
        q += 1
    end
    return (s0, s1, s2, s3)
end

@inline function _f_vdot_conj4_f32(
    v::Ptr{Float32},
    y0::Ptr{Float32},
    y1::Ptr{Float32},
    y2::Ptr{Float32},
    y3::Ptr{Float32},
    len::Int,
)
    z = JuliaBlas3._v16f32splat(0.0f0)
    r0 = z
    r1 = z
    r2 = z
    r3 = z
    q = 0
    @inbounds while q + 16 <= len
        xv = JuliaBlas3._v16f32load(_fpadd(v, q))
        r0 = JuliaBlas3._v16f32fmadd(xv, JuliaBlas3._v16f32load(_fpadd(y0, q)), r0)
        r1 = JuliaBlas3._v16f32fmadd(xv, JuliaBlas3._v16f32load(_fpadd(y1, q)), r1)
        r2 = JuliaBlas3._v16f32fmadd(xv, JuliaBlas3._v16f32load(_fpadd(y2, q)), r2)
        r3 = JuliaBlas3._v16f32fmadd(xv, JuliaBlas3._v16f32load(_fpadd(y3, q)), r3)
        q += 16
    end
    s0 = _f_sum16(r0)
    s1 = _f_sum16(r1)
    s2 = _f_sum16(r2)
    s3 = _f_sum16(r3)
    @inbounds while q < len
        xv = unsafe_load(v, q + 1)
        s0 = muladd(xv, unsafe_load(y0, q + 1), s0)
        s1 = muladd(xv, unsafe_load(y1, q + 1), s1)
        s2 = muladd(xv, unsafe_load(y2, q + 1), s2)
        s3 = muladd(xv, unsafe_load(y3, q + 1), s3)
        q += 1
    end
    return (s0, s1, s2, s3)
end

@inline function _f_vdot_conj4_f64_narrow(
    v::Ptr{Float64},
    y0::Ptr{Float64},
    y1::Ptr{Float64},
    y2::Ptr{Float64},
    y3::Ptr{Float64},
    len::Int,
)
    z = JuliaBlas3._v4splat(0.0)
    r0 = z
    r1 = z
    r2 = z
    r3 = z
    q = 0
    @inbounds while q + 4 <= len
        xv = JuliaBlas3._v4load(_fpadd(v, q))
        r0 = JuliaBlas3._v4fmadd(xv, JuliaBlas3._v4load(_fpadd(y0, q)), r0)
        r1 = JuliaBlas3._v4fmadd(xv, JuliaBlas3._v4load(_fpadd(y1, q)), r1)
        r2 = JuliaBlas3._v4fmadd(xv, JuliaBlas3._v4load(_fpadd(y2, q)), r2)
        r3 = JuliaBlas3._v4fmadd(xv, JuliaBlas3._v4load(_fpadd(y3, q)), r3)
        q += 4
    end
    s0 = _f_sum4(r0)
    s1 = _f_sum4(r1)
    s2 = _f_sum4(r2)
    s3 = _f_sum4(r3)
    @inbounds while q < len
        xv = unsafe_load(v, q + 1)
        s0 = muladd(xv, unsafe_load(y0, q + 1), s0)
        s1 = muladd(xv, unsafe_load(y1, q + 1), s1)
        s2 = muladd(xv, unsafe_load(y2, q + 1), s2)
        s3 = muladd(xv, unsafe_load(y3, q + 1), s3)
        q += 1
    end
    return (s0, s1, s2, s3)
end

@inline function _f_vdot_conj4_f32_narrow(
    v::Ptr{Float32},
    y0::Ptr{Float32},
    y1::Ptr{Float32},
    y2::Ptr{Float32},
    y3::Ptr{Float32},
    len::Int,
)
    z = JuliaBlas3._v8splat(0.0f0)
    r0 = z
    r1 = z
    r2 = z
    r3 = z
    q = 0
    @inbounds while q + 8 <= len
        xv = JuliaBlas3._v8load(_fpadd(v, q))
        r0 = JuliaBlas3._v8fmadd(xv, JuliaBlas3._v8load(_fpadd(y0, q)), r0)
        r1 = JuliaBlas3._v8fmadd(xv, JuliaBlas3._v8load(_fpadd(y1, q)), r1)
        r2 = JuliaBlas3._v8fmadd(xv, JuliaBlas3._v8load(_fpadd(y2, q)), r2)
        r3 = JuliaBlas3._v8fmadd(xv, JuliaBlas3._v8load(_fpadd(y3, q)), r3)
        q += 8
    end
    s0 = _f_sum8(r0)
    s1 = _f_sum8(r1)
    s2 = _f_sum8(r2)
    s3 = _f_sum8(r3)
    @inbounds while q < len
        xv = unsafe_load(v, q + 1)
        s0 = muladd(xv, unsafe_load(y0, q + 1), s0)
        s1 = muladd(xv, unsafe_load(y1, q + 1), s1)
        s2 = muladd(xv, unsafe_load(y2, q + 1), s2)
        s3 = muladd(xv, unsafe_load(y3, q + 1), s3)
        q += 1
    end
    return (s0, s1, s2, s3)
end

@inline function _f_vdot_conj4_c64_narrow(
    v::Ptr{ComplexF64},
    y0::Ptr{ComplexF64},
    y1::Ptr{ComplexF64},
    y2::Ptr{ComplexF64},
    y3::Ptr{ComplexF64},
    len::Int,
)
    vp = reinterpret(Ptr{Float64}, v)
    y0p = reinterpret(Ptr{Float64}, y0)
    y1p = reinterpret(Ptr{Float64}, y1)
    y2p = reinterpret(Ptr{Float64}, y2)
    y3p = reinterpret(Ptr{Float64}, y3)
    z = JuliaBlas3._v4splat(0.0)
    r0 = z
    i0 = z
    r1 = z
    i1 = z
    r2 = z
    i2 = z
    r3 = z
    i3 = z
    sign = (1.0, -1.0, 1.0, -1.0)
    q = 0
    @inbounds while q + 2 <= len
        off = 2q
        vv = JuliaBlas3._v4load(_fpadd(vp, off))
        vs = JuliaBlas3._v4mul(vv, sign)
        yy = JuliaBlas3._v4load(_fpadd(y0p, off))
        sw = (yy[2], yy[1], yy[4], yy[3])
        r0 = JuliaBlas3._v4fmadd(vv, yy, r0)
        i0 = JuliaBlas3._v4fmadd(vs, sw, i0)
        yy = JuliaBlas3._v4load(_fpadd(y1p, off))
        sw = (yy[2], yy[1], yy[4], yy[3])
        r1 = JuliaBlas3._v4fmadd(vv, yy, r1)
        i1 = JuliaBlas3._v4fmadd(vs, sw, i1)
        yy = JuliaBlas3._v4load(_fpadd(y2p, off))
        sw = (yy[2], yy[1], yy[4], yy[3])
        r2 = JuliaBlas3._v4fmadd(vv, yy, r2)
        i2 = JuliaBlas3._v4fmadd(vs, sw, i2)
        yy = JuliaBlas3._v4load(_fpadd(y3p, off))
        sw = (yy[2], yy[1], yy[4], yy[3])
        r3 = JuliaBlas3._v4fmadd(vv, yy, r3)
        i3 = JuliaBlas3._v4fmadd(vs, sw, i3)
        q += 2
    end
    sr0 = _f_sum4(r0)
    si0 = _f_sum4(i0)
    sr1 = _f_sum4(r1)
    si1 = _f_sum4(i1)
    sr2 = _f_sum4(r2)
    si2 = _f_sum4(i2)
    sr3 = _f_sum4(r3)
    si3 = _f_sum4(i3)
    @inbounds while q < len
        vr = unsafe_load(vp, 2q + 1)
        vi = unsafe_load(vp, 2q + 2)
        yr = unsafe_load(y0p, 2q + 1)
        yi = unsafe_load(y0p, 2q + 2)
        sr0 += vr * yr + vi * yi
        si0 += vr * yi - vi * yr
        yr = unsafe_load(y1p, 2q + 1)
        yi = unsafe_load(y1p, 2q + 2)
        sr1 += vr * yr + vi * yi
        si1 += vr * yi - vi * yr
        yr = unsafe_load(y2p, 2q + 1)
        yi = unsafe_load(y2p, 2q + 2)
        sr2 += vr * yr + vi * yi
        si2 += vr * yi - vi * yr
        yr = unsafe_load(y3p, 2q + 1)
        yi = unsafe_load(y3p, 2q + 2)
        sr3 += vr * yr + vi * yi
        si3 += vr * yi - vi * yr
        q += 1
    end
    return (Complex(sr0, si0), Complex(sr1, si1), Complex(sr2, si2), Complex(sr3, si3))
end

@inline function _f_vdot_conj4_c32_narrow(
    v::Ptr{ComplexF32},
    y0::Ptr{ComplexF32},
    y1::Ptr{ComplexF32},
    y2::Ptr{ComplexF32},
    y3::Ptr{ComplexF32},
    len::Int,
)
    vp = reinterpret(Ptr{Float32}, v)
    y0p = reinterpret(Ptr{Float32}, y0)
    y1p = reinterpret(Ptr{Float32}, y1)
    y2p = reinterpret(Ptr{Float32}, y2)
    y3p = reinterpret(Ptr{Float32}, y3)
    z = JuliaBlas3._v8splat(0.0f0)
    r0 = z
    i0 = z
    r1 = z
    i1 = z
    r2 = z
    i2 = z
    r3 = z
    i3 = z
    sign = (1.0f0, -1.0f0, 1.0f0, -1.0f0, 1.0f0, -1.0f0, 1.0f0, -1.0f0)
    q = 0
    @inbounds while q + 4 <= len
        off = 2q
        vv = JuliaBlas3._v8load(_fpadd(vp, off))
        vs = JuliaBlas3._v8mul(vv, sign)
        yy = JuliaBlas3._v8load(_fpadd(y0p, off))
        sw = (yy[2], yy[1], yy[4], yy[3], yy[6], yy[5], yy[8], yy[7])
        r0 = JuliaBlas3._v8fmadd(vv, yy, r0)
        i0 = JuliaBlas3._v8fmadd(vs, sw, i0)
        yy = JuliaBlas3._v8load(_fpadd(y1p, off))
        sw = (yy[2], yy[1], yy[4], yy[3], yy[6], yy[5], yy[8], yy[7])
        r1 = JuliaBlas3._v8fmadd(vv, yy, r1)
        i1 = JuliaBlas3._v8fmadd(vs, sw, i1)
        yy = JuliaBlas3._v8load(_fpadd(y2p, off))
        sw = (yy[2], yy[1], yy[4], yy[3], yy[6], yy[5], yy[8], yy[7])
        r2 = JuliaBlas3._v8fmadd(vv, yy, r2)
        i2 = JuliaBlas3._v8fmadd(vs, sw, i2)
        yy = JuliaBlas3._v8load(_fpadd(y3p, off))
        sw = (yy[2], yy[1], yy[4], yy[3], yy[6], yy[5], yy[8], yy[7])
        r3 = JuliaBlas3._v8fmadd(vv, yy, r3)
        i3 = JuliaBlas3._v8fmadd(vs, sw, i3)
        q += 4
    end
    sr0 = _f_sum8(r0)
    si0 = _f_sum8(i0)
    sr1 = _f_sum8(r1)
    si1 = _f_sum8(i1)
    sr2 = _f_sum8(r2)
    si2 = _f_sum8(i2)
    sr3 = _f_sum8(r3)
    si3 = _f_sum8(i3)
    @inbounds while q < len
        vr = unsafe_load(vp, 2q + 1)
        vi = unsafe_load(vp, 2q + 2)
        yr = unsafe_load(y0p, 2q + 1)
        yi = unsafe_load(y0p, 2q + 2)
        sr0 += vr * yr + vi * yi
        si0 += vr * yi - vi * yr
        yr = unsafe_load(y1p, 2q + 1)
        yi = unsafe_load(y1p, 2q + 2)
        sr1 += vr * yr + vi * yi
        si1 += vr * yi - vi * yr
        yr = unsafe_load(y2p, 2q + 1)
        yi = unsafe_load(y2p, 2q + 2)
        sr2 += vr * yr + vi * yi
        si2 += vr * yi - vi * yr
        yr = unsafe_load(y3p, 2q + 1)
        yi = unsafe_load(y3p, 2q + 2)
        sr3 += vr * yr + vi * yi
        si3 += vr * yi - vi * yr
        q += 1
    end
    return (Complex(sr0, si0), Complex(sr1, si1), Complex(sr2, si2), Complex(sr3, si3))
end

@inline function _f_vdot_conj4(
    ::Type{T}, v::Ptr{T}, y0::Ptr{T}, y1::Ptr{T}, y2::Ptr{T}, y3::Ptr{T}, len::Int
) where {T}
    if _f_wide()
        if T === Float64
            return _f_vdot_conj4_f64(v, y0, y1, y2, y3, len)
        elseif T === Float32
            return _f_vdot_conj4_f32(v, y0, y1, y2, y3, len)
        elseif T === ComplexF64
            return _f_vdot_conj4_c64(v, y0, y1, y2, y3, len)
        elseif T === ComplexF32
            return _f_vdot_conj4_c32(v, y0, y1, y2, y3, len)
        end
    elseif T === Float64
        return _f_vdot_conj4_f64_narrow(v, y0, y1, y2, y3, len)
    elseif T === Float32
        return _f_vdot_conj4_f32_narrow(v, y0, y1, y2, y3, len)
    elseif T === ComplexF64
        return _f_vdot_conj4_c64_narrow(v, y0, y1, y2, y3, len)
    elseif T === ComplexF32
        return _f_vdot_conj4_c32_narrow(v, y0, y1, y2, y3, len)
    end
    return (
        _f_vdot_conj(v, y0, len),
        _f_vdot_conj(v, y1, len),
        _f_vdot_conj(v, y2, len),
        _f_vdot_conj(v, y3, len),
    )
end

@inline function _f_axpy!(y::Ptr{T}, x::Ptr{T}, a::T, n::Int) where {T}
    if T === Float64 || T === Float32 || T === ComplexF64 || T === ComplexF32
        @inbounds @simd for i in 0:(n - 1)
            unsafe_store!(y, muladd(a, unsafe_load(x, i + 1), unsafe_load(y, i + 1)), i + 1)
        end
    else
        @inbounds for i in 0:(n - 1)
            unsafe_store!(y, muladd(a, unsafe_load(x, i + 1), unsafe_load(y, i + 1)), i + 1)
        end
    end
    return nothing
end

@inline function _f_scale!(y::Ptr{T}, a::T, n::Int) where {T}
    if T === Float64 || T === Float32 || T === ComplexF64 || T === ComplexF32
        @inbounds @simd for i in 0:(n - 1)
            unsafe_store!(y, a * unsafe_load(y, i + 1), i + 1)
        end
    else
        @inbounds for i in 0:(n - 1)
            unsafe_store!(y, a * unsafe_load(y, i + 1), i + 1)
        end
    end
    return nothing
end

@inline function _f_axpy4!(
    y0::Ptr{T},
    y1::Ptr{T},
    y2::Ptr{T},
    y3::Ptr{T},
    x::Ptr{T},
    a0::T,
    a1::T,
    a2::T,
    a3::T,
    n::Int,
) where {T}
    if T === ComplexF64 || T === ComplexF32
        if _f_wide()
            if T === ComplexF64
                xp = reinterpret(Ptr{Float64}, x)
                y0p = reinterpret(Ptr{Float64}, y0)
                y1p = reinterpret(Ptr{Float64}, y1)
                y2p = reinterpret(Ptr{Float64}, y2)
                y3p = reinterpret(Ptr{Float64}, y3)
                av0 = JuliaBlas3._v8f64splat(real(a0))
                cv0 = (
                    -imag(a0),
                    imag(a0),
                    -imag(a0),
                    imag(a0),
                    -imag(a0),
                    imag(a0),
                    -imag(a0),
                    imag(a0),
                )
                av1 = JuliaBlas3._v8f64splat(real(a1))
                cv1 = (
                    -imag(a1),
                    imag(a1),
                    -imag(a1),
                    imag(a1),
                    -imag(a1),
                    imag(a1),
                    -imag(a1),
                    imag(a1),
                )
                av2 = JuliaBlas3._v8f64splat(real(a2))
                cv2 = (
                    -imag(a2),
                    imag(a2),
                    -imag(a2),
                    imag(a2),
                    -imag(a2),
                    imag(a2),
                    -imag(a2),
                    imag(a2),
                )
                av3 = JuliaBlas3._v8f64splat(real(a3))
                cv3 = (
                    -imag(a3),
                    imag(a3),
                    -imag(a3),
                    imag(a3),
                    -imag(a3),
                    imag(a3),
                    -imag(a3),
                    imag(a3),
                )
                i = 0
                @inbounds while i + 4 <= n
                    xv = JuliaBlas3._v8f64load(_fpadd(xp, 2i))
                    sw = (xv[2], xv[1], xv[4], xv[3], xv[6], xv[5], xv[8], xv[7])
                    JuliaBlas3._v8f64store!(
                        _fpadd(y0p, 2i),
                        JuliaBlas3._v8f64add(
                            JuliaBlas3._v8f64load(_fpadd(y0p, 2i)),
                            JuliaBlas3._v8f64fmadd(av0, xv, JuliaBlas3._v8f64mul(sw, cv0)),
                        ),
                    )
                    JuliaBlas3._v8f64store!(
                        _fpadd(y1p, 2i),
                        JuliaBlas3._v8f64add(
                            JuliaBlas3._v8f64load(_fpadd(y1p, 2i)),
                            JuliaBlas3._v8f64fmadd(av1, xv, JuliaBlas3._v8f64mul(sw, cv1)),
                        ),
                    )
                    JuliaBlas3._v8f64store!(
                        _fpadd(y2p, 2i),
                        JuliaBlas3._v8f64add(
                            JuliaBlas3._v8f64load(_fpadd(y2p, 2i)),
                            JuliaBlas3._v8f64fmadd(av2, xv, JuliaBlas3._v8f64mul(sw, cv2)),
                        ),
                    )
                    JuliaBlas3._v8f64store!(
                        _fpadd(y3p, 2i),
                        JuliaBlas3._v8f64add(
                            JuliaBlas3._v8f64load(_fpadd(y3p, 2i)),
                            JuliaBlas3._v8f64fmadd(av3, xv, JuliaBlas3._v8f64mul(sw, cv3)),
                        ),
                    )
                    i += 4
                end
                @inbounds while i < n
                    xr = unsafe_load(xp, 2i + 1)
                    xi = unsafe_load(xp, 2i + 2)
                    for (yp, a) in ((y0p, a0), (y1p, a1), (y2p, a2), (y3p, a3))
                        yr = unsafe_load(yp, 2i + 1)
                        yi = unsafe_load(yp, 2i + 2)
                        unsafe_store!(
                            yp, muladd(real(a), xr, muladd(-imag(a), xi, yr)), 2i + 1
                        )
                        unsafe_store!(
                            yp, muladd(real(a), xi, muladd(imag(a), xr, yi)), 2i + 2
                        )
                    end
                    i += 1
                end
            else
                xp = reinterpret(Ptr{Float32}, x)
                y0p = reinterpret(Ptr{Float32}, y0)
                y1p = reinterpret(Ptr{Float32}, y1)
                y2p = reinterpret(Ptr{Float32}, y2)
                y3p = reinterpret(Ptr{Float32}, y3)
                av0 = JuliaBlas3._v16f32splat(real(a0))
                cv0 = (
                    -imag(a0),
                    imag(a0),
                    -imag(a0),
                    imag(a0),
                    -imag(a0),
                    imag(a0),
                    -imag(a0),
                    imag(a0),
                    -imag(a0),
                    imag(a0),
                    -imag(a0),
                    imag(a0),
                    -imag(a0),
                    imag(a0),
                    -imag(a0),
                    imag(a0),
                )
                av1 = JuliaBlas3._v16f32splat(real(a1))
                cv1 = (
                    -imag(a1),
                    imag(a1),
                    -imag(a1),
                    imag(a1),
                    -imag(a1),
                    imag(a1),
                    -imag(a1),
                    imag(a1),
                    -imag(a1),
                    imag(a1),
                    -imag(a1),
                    imag(a1),
                    -imag(a1),
                    imag(a1),
                    -imag(a1),
                    imag(a1),
                )
                av2 = JuliaBlas3._v16f32splat(real(a2))
                cv2 = (
                    -imag(a2),
                    imag(a2),
                    -imag(a2),
                    imag(a2),
                    -imag(a2),
                    imag(a2),
                    -imag(a2),
                    imag(a2),
                    -imag(a2),
                    imag(a2),
                    -imag(a2),
                    imag(a2),
                    -imag(a2),
                    imag(a2),
                    -imag(a2),
                    imag(a2),
                )
                av3 = JuliaBlas3._v16f32splat(real(a3))
                cv3 = (
                    -imag(a3),
                    imag(a3),
                    -imag(a3),
                    imag(a3),
                    -imag(a3),
                    imag(a3),
                    -imag(a3),
                    imag(a3),
                    -imag(a3),
                    imag(a3),
                    -imag(a3),
                    imag(a3),
                    -imag(a3),
                    imag(a3),
                    -imag(a3),
                    imag(a3),
                )
                i = 0
                @inbounds while i + 8 <= n
                    xv = JuliaBlas3._v16f32load(_fpadd(xp, 2i))
                    sw = (
                        xv[2],
                        xv[1],
                        xv[4],
                        xv[3],
                        xv[6],
                        xv[5],
                        xv[8],
                        xv[7],
                        xv[10],
                        xv[9],
                        xv[12],
                        xv[11],
                        xv[14],
                        xv[13],
                        xv[16],
                        xv[15],
                    )
                    JuliaBlas3._v16f32store!(
                        _fpadd(y0p, 2i),
                        JuliaBlas3._v16f32add(
                            JuliaBlas3._v16f32load(_fpadd(y0p, 2i)),
                            JuliaBlas3._v16f32fmadd(
                                av0, xv, JuliaBlas3._v16f32mul(sw, cv0)
                            ),
                        ),
                    )
                    JuliaBlas3._v16f32store!(
                        _fpadd(y1p, 2i),
                        JuliaBlas3._v16f32add(
                            JuliaBlas3._v16f32load(_fpadd(y1p, 2i)),
                            JuliaBlas3._v16f32fmadd(
                                av1, xv, JuliaBlas3._v16f32mul(sw, cv1)
                            ),
                        ),
                    )
                    JuliaBlas3._v16f32store!(
                        _fpadd(y2p, 2i),
                        JuliaBlas3._v16f32add(
                            JuliaBlas3._v16f32load(_fpadd(y2p, 2i)),
                            JuliaBlas3._v16f32fmadd(
                                av2, xv, JuliaBlas3._v16f32mul(sw, cv2)
                            ),
                        ),
                    )
                    JuliaBlas3._v16f32store!(
                        _fpadd(y3p, 2i),
                        JuliaBlas3._v16f32add(
                            JuliaBlas3._v16f32load(_fpadd(y3p, 2i)),
                            JuliaBlas3._v16f32fmadd(
                                av3, xv, JuliaBlas3._v16f32mul(sw, cv3)
                            ),
                        ),
                    )
                    i += 8
                end
                @inbounds while i < n
                    xr = unsafe_load(xp, 2i + 1)
                    xi = unsafe_load(xp, 2i + 2)
                    for (yp, a) in ((y0p, a0), (y1p, a1), (y2p, a2), (y3p, a3))
                        yr = unsafe_load(yp, 2i + 1)
                        yi = unsafe_load(yp, 2i + 2)
                        unsafe_store!(
                            yp, muladd(real(a), xr, muladd(-imag(a), xi, yr)), 2i + 1
                        )
                        unsafe_store!(
                            yp, muladd(real(a), xi, muladd(imag(a), xr, yi)), 2i + 2
                        )
                    end
                    i += 1
                end
            end
        else
            if T === ComplexF64
                _f_axpy4_c_width!(Val(4), y0, y1, y2, y3, x, a0, a1, a2, a3, n)
            else
                _f_axpy4_c_width!(Val(8), y0, y1, y2, y3, x, a0, a1, a2, a3, n)
            end
        end
    elseif T === Float64 || T === Float32
        if _f_wide()
            if T === Float64
                a0v = JuliaBlas3._v8f64splat(a0)
                a1v = JuliaBlas3._v8f64splat(a1)
                a2v = JuliaBlas3._v8f64splat(a2)
                a3v = JuliaBlas3._v8f64splat(a3)
                i = 0
                @inbounds while i + 8 <= n
                    xv = JuliaBlas3._v8f64load(_fpadd(x, i))
                    JuliaBlas3._v8f64store!(
                        _fpadd(y0, i),
                        JuliaBlas3._v8f64fmadd(
                            a0v, xv, JuliaBlas3._v8f64load(_fpadd(y0, i))
                        ),
                    )
                    JuliaBlas3._v8f64store!(
                        _fpadd(y1, i),
                        JuliaBlas3._v8f64fmadd(
                            a1v, xv, JuliaBlas3._v8f64load(_fpadd(y1, i))
                        ),
                    )
                    JuliaBlas3._v8f64store!(
                        _fpadd(y2, i),
                        JuliaBlas3._v8f64fmadd(
                            a2v, xv, JuliaBlas3._v8f64load(_fpadd(y2, i))
                        ),
                    )
                    JuliaBlas3._v8f64store!(
                        _fpadd(y3, i),
                        JuliaBlas3._v8f64fmadd(
                            a3v, xv, JuliaBlas3._v8f64load(_fpadd(y3, i))
                        ),
                    )
                    i += 8
                end
                @inbounds while i < n
                    v = unsafe_load(x, i + 1)
                    unsafe_store!(y0, muladd(a0, v, unsafe_load(y0, i + 1)), i + 1)
                    unsafe_store!(y1, muladd(a1, v, unsafe_load(y1, i + 1)), i + 1)
                    unsafe_store!(y2, muladd(a2, v, unsafe_load(y2, i + 1)), i + 1)
                    unsafe_store!(y3, muladd(a3, v, unsafe_load(y3, i + 1)), i + 1)
                    i += 1
                end
            else
                a0v = JuliaBlas3._v16f32splat(a0)
                a1v = JuliaBlas3._v16f32splat(a1)
                a2v = JuliaBlas3._v16f32splat(a2)
                a3v = JuliaBlas3._v16f32splat(a3)
                i = 0
                @inbounds while i + 16 <= n
                    xv = JuliaBlas3._v16f32load(_fpadd(x, i))
                    JuliaBlas3._v16f32store!(
                        _fpadd(y0, i),
                        JuliaBlas3._v16f32fmadd(
                            a0v, xv, JuliaBlas3._v16f32load(_fpadd(y0, i))
                        ),
                    )
                    JuliaBlas3._v16f32store!(
                        _fpadd(y1, i),
                        JuliaBlas3._v16f32fmadd(
                            a1v, xv, JuliaBlas3._v16f32load(_fpadd(y1, i))
                        ),
                    )
                    JuliaBlas3._v16f32store!(
                        _fpadd(y2, i),
                        JuliaBlas3._v16f32fmadd(
                            a2v, xv, JuliaBlas3._v16f32load(_fpadd(y2, i))
                        ),
                    )
                    JuliaBlas3._v16f32store!(
                        _fpadd(y3, i),
                        JuliaBlas3._v16f32fmadd(
                            a3v, xv, JuliaBlas3._v16f32load(_fpadd(y3, i))
                        ),
                    )
                    i += 16
                end
                @inbounds while i < n
                    v = unsafe_load(x, i + 1)
                    unsafe_store!(y0, muladd(a0, v, unsafe_load(y0, i + 1)), i + 1)
                    unsafe_store!(y1, muladd(a1, v, unsafe_load(y1, i + 1)), i + 1)
                    unsafe_store!(y2, muladd(a2, v, unsafe_load(y2, i + 1)), i + 1)
                    unsafe_store!(y3, muladd(a3, v, unsafe_load(y3, i + 1)), i + 1)
                    i += 1
                end
            end
        else
            if T === Float64
                _f_axpy4_r_width!(Val(4), y0, y1, y2, y3, x, a0, a1, a2, a3, n)
            else
                _f_axpy4_r_width!(Val(8), y0, y1, y2, y3, x, a0, a1, a2, a3, n)
            end
        end
    else
        @inbounds for i in 0:(n - 1)
            v = unsafe_load(x, i + 1)
            unsafe_store!(y0, muladd(a0, v, unsafe_load(y0, i + 1)), i + 1)
            unsafe_store!(y1, muladd(a1, v, unsafe_load(y1, i + 1)), i + 1)
            unsafe_store!(y2, muladd(a2, v, unsafe_load(y2, i + 1)), i + 1)
            unsafe_store!(y3, muladd(a3, v, unsafe_load(y3, i + 1)), i + 1)
        end
    end
    return nothing
end

@inline function _f_vdot_conj(v::Ptr{ComplexF64}, y::Ptr{ComplexF64}, len::Int)
    vp = reinterpret(Ptr{Float64}, v)
    yp = reinterpret(Ptr{Float64}, y)
    if _f_wide()
        z = JuliaBlas3._v8f64splat(0.0)
        accR0 = z
        accI0 = z
        accR1 = z
        accI1 = z
        sign = (1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0)
        i = 0
        @inbounds while i + 8 <= len
            vv = JuliaBlas3._v8f64load(_fpadd(vp, 2i))
            yy = JuliaBlas3._v8f64load(_fpadd(yp, 2i))
            swy = (yy[2], yy[1], yy[4], yy[3], yy[6], yy[5], yy[8], yy[7])
            accR0 = JuliaBlas3._v8f64fmadd(vv, yy, accR0)
            accI0 = JuliaBlas3._v8f64fmadd(JuliaBlas3._v8f64mul(vv, sign), swy, accI0)
            vv = JuliaBlas3._v8f64load(_fpadd(vp, 2i + 8))
            yy = JuliaBlas3._v8f64load(_fpadd(yp, 2i + 8))
            swy = (yy[2], yy[1], yy[4], yy[3], yy[6], yy[5], yy[8], yy[7])
            accR1 = JuliaBlas3._v8f64fmadd(vv, yy, accR1)
            accI1 = JuliaBlas3._v8f64fmadd(JuliaBlas3._v8f64mul(vv, sign), swy, accI1)
            i += 8
        end
        @inbounds while i + 4 <= len
            vv = JuliaBlas3._v8f64load(_fpadd(vp, 2i))
            yy = JuliaBlas3._v8f64load(_fpadd(yp, 2i))
            swy = (yy[2], yy[1], yy[4], yy[3], yy[6], yy[5], yy[8], yy[7])
            accR0 = JuliaBlas3._v8f64fmadd(vv, yy, accR0)
            accI0 = JuliaBlas3._v8f64fmadd(JuliaBlas3._v8f64mul(vv, sign), swy, accI0)
            i += 4
        end
        sr = _f_sum8(JuliaBlas3._v8f64add(accR0, accR1))
        si = _f_sum8(JuliaBlas3._v8f64add(accI0, accI1))
        @inbounds while i < len
            vr = unsafe_load(vp, 2i + 1)
            vi = unsafe_load(vp, 2i + 2)
            yr = unsafe_load(yp, 2i + 1)
            yi = unsafe_load(yp, 2i + 2)
            sr += vr * yr + vi * yi
            si += vr * yi - vi * yr
            i += 1
        end
        return Complex(sr, si)
    end
    z = JuliaBlas3._v4splat(0.0)
    accR = z
    accI = z
    sign = (1.0, -1.0, 1.0, -1.0)
    i = 0
    @inbounds while i + 2 <= len
        vv = JuliaBlas3._v4load(_fpadd(vp, 2i))
        yy = JuliaBlas3._v4load(_fpadd(yp, 2i))
        swy = (yy[2], yy[1], yy[4], yy[3])
        accR = JuliaBlas3._v4fmadd(vv, yy, accR)
        accI = JuliaBlas3._v4fmadd(JuliaBlas3._v4mul(vv, sign), swy, accI)
        i += 2
    end
    sr = accR[1] + accR[2] + accR[3] + accR[4]
    si = accI[1] + accI[2] + accI[3] + accI[4]
    @inbounds while i < len
        vr = unsafe_load(vp, 2i + 1)
        vi = unsafe_load(vp, 2i + 2)
        yr = unsafe_load(yp, 2i + 1)
        yi = unsafe_load(yp, 2i + 2)
        sr += vr * yr + vi * yi
        si += vr * yi - vi * yr
        i += 1
    end
    return Complex(sr, si)
end

@inline function _f_vdot_conj(v::Ptr{ComplexF32}, y::Ptr{ComplexF32}, len::Int)
    vp = reinterpret(Ptr{Float32}, v)
    yp = reinterpret(Ptr{Float32}, y)
    if _f_wide()
        z = JuliaBlas3._v16f32splat(0.0f0)
        accR0 = z
        accI0 = z
        accR1 = z
        accI1 = z
        sign = (
            1.0f0,
            -1.0f0,
            1.0f0,
            -1.0f0,
            1.0f0,
            -1.0f0,
            1.0f0,
            -1.0f0,
            1.0f0,
            -1.0f0,
            1.0f0,
            -1.0f0,
            1.0f0,
            -1.0f0,
            1.0f0,
            -1.0f0,
        )
        i = 0
        @inbounds while i + 16 <= len
            vv = JuliaBlas3._v16f32load(_fpadd(vp, 2i))
            yy = JuliaBlas3._v16f32load(_fpadd(yp, 2i))
            swy = (
                yy[2],
                yy[1],
                yy[4],
                yy[3],
                yy[6],
                yy[5],
                yy[8],
                yy[7],
                yy[10],
                yy[9],
                yy[12],
                yy[11],
                yy[14],
                yy[13],
                yy[16],
                yy[15],
            )
            accR0 = JuliaBlas3._v16f32fmadd(vv, yy, accR0)
            accI0 = JuliaBlas3._v16f32fmadd(JuliaBlas3._v16f32mul(vv, sign), swy, accI0)
            vv = JuliaBlas3._v16f32load(_fpadd(vp, 2i + 16))
            yy = JuliaBlas3._v16f32load(_fpadd(yp, 2i + 16))
            swy = (
                yy[2],
                yy[1],
                yy[4],
                yy[3],
                yy[6],
                yy[5],
                yy[8],
                yy[7],
                yy[10],
                yy[9],
                yy[12],
                yy[11],
                yy[14],
                yy[13],
                yy[16],
                yy[15],
            )
            accR1 = JuliaBlas3._v16f32fmadd(vv, yy, accR1)
            accI1 = JuliaBlas3._v16f32fmadd(JuliaBlas3._v16f32mul(vv, sign), swy, accI1)
            i += 16
        end
        @inbounds while i + 8 <= len
            vv = JuliaBlas3._v16f32load(_fpadd(vp, 2i))
            yy = JuliaBlas3._v16f32load(_fpadd(yp, 2i))
            swy = (
                yy[2],
                yy[1],
                yy[4],
                yy[3],
                yy[6],
                yy[5],
                yy[8],
                yy[7],
                yy[10],
                yy[9],
                yy[12],
                yy[11],
                yy[14],
                yy[13],
                yy[16],
                yy[15],
            )
            accR0 = JuliaBlas3._v16f32fmadd(vv, yy, accR0)
            accI0 = JuliaBlas3._v16f32fmadd(JuliaBlas3._v16f32mul(vv, sign), swy, accI0)
            i += 8
        end
        sr = _f_sum16(JuliaBlas3._v16f32add(accR0, accR1))
        si = _f_sum16(JuliaBlas3._v16f32add(accI0, accI1))
        @inbounds while i < len
            vr = unsafe_load(vp, 2i + 1)
            vi = unsafe_load(vp, 2i + 2)
            yr = unsafe_load(yp, 2i + 1)
            yi = unsafe_load(yp, 2i + 2)
            sr += vr * yr + vi * yi
            si += vr * yi - vi * yr
            i += 1
        end
        return Complex(sr, si)
    end
    z = JuliaBlas3._v8splat(0.0f0)
    accR = z
    accI = z
    sign = (1.0f0, -1.0f0, 1.0f0, -1.0f0, 1.0f0, -1.0f0, 1.0f0, -1.0f0)
    i = 0
    @inbounds while i + 4 <= len
        vv = JuliaBlas3._v8load(_fpadd(vp, 2i))
        yy = JuliaBlas3._v8load(_fpadd(yp, 2i))
        swy = (yy[2], yy[1], yy[4], yy[3], yy[6], yy[5], yy[8], yy[7])
        accR = JuliaBlas3._v8fmadd(vv, yy, accR)
        accI = JuliaBlas3._v8fmadd(JuliaBlas3._v8mul(vv, sign), swy, accI)
        i += 4
    end
    sr = accR[1] + accR[2] + accR[3] + accR[4] + accR[5] + accR[6] + accR[7] + accR[8]
    si = accI[1] + accI[2] + accI[3] + accI[4] + accI[5] + accI[6] + accI[7] + accI[8]
    @inbounds while i < len
        vr = unsafe_load(vp, 2i + 1)
        vi = unsafe_load(vp, 2i + 2)
        yr = unsafe_load(yp, 2i + 1)
        yi = unsafe_load(yp, 2i + 2)
        sr += vr * yr + vi * yi
        si += vr * yi - vi * yr
        i += 1
    end
    return Complex(sr, si)
end

@inline function _f_vdot_conj4_c64(
    v::Ptr{ComplexF64},
    y0::Ptr{ComplexF64},
    y1::Ptr{ComplexF64},
    y2::Ptr{ComplexF64},
    y3::Ptr{ComplexF64},
    len::Int,
)
    vp = reinterpret(Ptr{Float64}, v)
    y0p = reinterpret(Ptr{Float64}, y0)
    y1p = reinterpret(Ptr{Float64}, y1)
    y2p = reinterpret(Ptr{Float64}, y2)
    y3p = reinterpret(Ptr{Float64}, y3)
    z = JuliaBlas3._v8f64splat(0.0)
    r0 = z
    i0 = z
    r1 = z
    i1 = z
    r2 = z
    i2 = z
    r3 = z
    i3 = z
    sign = (1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0)
    q = 0
    @inbounds while q + 4 <= len
        off = 2q
        vv = JuliaBlas3._v8f64load(_fpadd(vp, off))
        vs = JuliaBlas3._v8f64mul(vv, sign)
        yy = JuliaBlas3._v8f64load(_fpadd(y0p, off))
        sw = (yy[2], yy[1], yy[4], yy[3], yy[6], yy[5], yy[8], yy[7])
        r0 = JuliaBlas3._v8f64fmadd(vv, yy, r0)
        i0 = JuliaBlas3._v8f64fmadd(vs, sw, i0)
        yy = JuliaBlas3._v8f64load(_fpadd(y1p, off))
        sw = (yy[2], yy[1], yy[4], yy[3], yy[6], yy[5], yy[8], yy[7])
        r1 = JuliaBlas3._v8f64fmadd(vv, yy, r1)
        i1 = JuliaBlas3._v8f64fmadd(vs, sw, i1)
        yy = JuliaBlas3._v8f64load(_fpadd(y2p, off))
        sw = (yy[2], yy[1], yy[4], yy[3], yy[6], yy[5], yy[8], yy[7])
        r2 = JuliaBlas3._v8f64fmadd(vv, yy, r2)
        i2 = JuliaBlas3._v8f64fmadd(vs, sw, i2)
        yy = JuliaBlas3._v8f64load(_fpadd(y3p, off))
        sw = (yy[2], yy[1], yy[4], yy[3], yy[6], yy[5], yy[8], yy[7])
        r3 = JuliaBlas3._v8f64fmadd(vv, yy, r3)
        i3 = JuliaBlas3._v8f64fmadd(vs, sw, i3)
        q += 4
    end
    sr0 = _f_sum8(r0)
    si0 = _f_sum8(i0)
    sr1 = _f_sum8(r1)
    si1 = _f_sum8(i1)
    sr2 = _f_sum8(r2)
    si2 = _f_sum8(i2)
    sr3 = _f_sum8(r3)
    si3 = _f_sum8(i3)
    @inbounds while q < len
        vr = unsafe_load(vp, 2q + 1)
        vi = unsafe_load(vp, 2q + 2)
        yr = unsafe_load(y0p, 2q + 1)
        yi = unsafe_load(y0p, 2q + 2)
        sr0 += vr * yr + vi * yi
        si0 += vr * yi - vi * yr
        yr = unsafe_load(y1p, 2q + 1)
        yi = unsafe_load(y1p, 2q + 2)
        sr1 += vr * yr + vi * yi
        si1 += vr * yi - vi * yr
        yr = unsafe_load(y2p, 2q + 1)
        yi = unsafe_load(y2p, 2q + 2)
        sr2 += vr * yr + vi * yi
        si2 += vr * yi - vi * yr
        yr = unsafe_load(y3p, 2q + 1)
        yi = unsafe_load(y3p, 2q + 2)
        sr3 += vr * yr + vi * yi
        si3 += vr * yi - vi * yr
        q += 1
    end
    return (Complex(sr0, si0), Complex(sr1, si1), Complex(sr2, si2), Complex(sr3, si3))
end

@inline function _f_vdot_conj4_c32(
    v::Ptr{ComplexF32},
    y0::Ptr{ComplexF32},
    y1::Ptr{ComplexF32},
    y2::Ptr{ComplexF32},
    y3::Ptr{ComplexF32},
    len::Int,
)
    vp = reinterpret(Ptr{Float32}, v)
    y0p = reinterpret(Ptr{Float32}, y0)
    y1p = reinterpret(Ptr{Float32}, y1)
    y2p = reinterpret(Ptr{Float32}, y2)
    y3p = reinterpret(Ptr{Float32}, y3)
    z = JuliaBlas3._v16f32splat(0.0f0)
    r0 = z
    i0 = z
    r1 = z
    i1 = z
    r2 = z
    i2 = z
    r3 = z
    i3 = z
    sign = (
        1.0f0,
        -1.0f0,
        1.0f0,
        -1.0f0,
        1.0f0,
        -1.0f0,
        1.0f0,
        -1.0f0,
        1.0f0,
        -1.0f0,
        1.0f0,
        -1.0f0,
        1.0f0,
        -1.0f0,
        1.0f0,
        -1.0f0,
    )
    q = 0
    @inbounds while q + 8 <= len
        off = 2q
        vv = JuliaBlas3._v16f32load(_fpadd(vp, off))
        vs = JuliaBlas3._v16f32mul(vv, sign)
        yy = JuliaBlas3._v16f32load(_fpadd(y0p, off))
        sw = (
            yy[2],
            yy[1],
            yy[4],
            yy[3],
            yy[6],
            yy[5],
            yy[8],
            yy[7],
            yy[10],
            yy[9],
            yy[12],
            yy[11],
            yy[14],
            yy[13],
            yy[16],
            yy[15],
        )
        r0 = JuliaBlas3._v16f32fmadd(vv, yy, r0)
        i0 = JuliaBlas3._v16f32fmadd(vs, sw, i0)
        yy = JuliaBlas3._v16f32load(_fpadd(y1p, off))
        sw = (
            yy[2],
            yy[1],
            yy[4],
            yy[3],
            yy[6],
            yy[5],
            yy[8],
            yy[7],
            yy[10],
            yy[9],
            yy[12],
            yy[11],
            yy[14],
            yy[13],
            yy[16],
            yy[15],
        )
        r1 = JuliaBlas3._v16f32fmadd(vv, yy, r1)
        i1 = JuliaBlas3._v16f32fmadd(vs, sw, i1)
        yy = JuliaBlas3._v16f32load(_fpadd(y2p, off))
        sw = (
            yy[2],
            yy[1],
            yy[4],
            yy[3],
            yy[6],
            yy[5],
            yy[8],
            yy[7],
            yy[10],
            yy[9],
            yy[12],
            yy[11],
            yy[14],
            yy[13],
            yy[16],
            yy[15],
        )
        r2 = JuliaBlas3._v16f32fmadd(vv, yy, r2)
        i2 = JuliaBlas3._v16f32fmadd(vs, sw, i2)
        yy = JuliaBlas3._v16f32load(_fpadd(y3p, off))
        sw = (
            yy[2],
            yy[1],
            yy[4],
            yy[3],
            yy[6],
            yy[5],
            yy[8],
            yy[7],
            yy[10],
            yy[9],
            yy[12],
            yy[11],
            yy[14],
            yy[13],
            yy[16],
            yy[15],
        )
        r3 = JuliaBlas3._v16f32fmadd(vv, yy, r3)
        i3 = JuliaBlas3._v16f32fmadd(vs, sw, i3)
        q += 8
    end
    sr0 = _f_sum16(r0)
    si0 = _f_sum16(i0)
    sr1 = _f_sum16(r1)
    si1 = _f_sum16(i1)
    sr2 = _f_sum16(r2)
    si2 = _f_sum16(i2)
    sr3 = _f_sum16(r3)
    si3 = _f_sum16(i3)
    @inbounds while q < len
        vr = unsafe_load(vp, 2q + 1)
        vi = unsafe_load(vp, 2q + 2)
        yr = unsafe_load(y0p, 2q + 1)
        yi = unsafe_load(y0p, 2q + 2)
        sr0 += vr * yr + vi * yi
        si0 += vr * yi - vi * yr
        yr = unsafe_load(y1p, 2q + 1)
        yi = unsafe_load(y1p, 2q + 2)
        sr1 += vr * yr + vi * yi
        si1 += vr * yi - vi * yr
        yr = unsafe_load(y2p, 2q + 1)
        yi = unsafe_load(y2p, 2q + 2)
        sr2 += vr * yr + vi * yi
        si2 += vr * yi - vi * yr
        yr = unsafe_load(y3p, 2q + 1)
        yi = unsafe_load(y3p, 2q + 2)
        sr3 += vr * yr + vi * yi
        si3 += vr * yi - vi * yr
        q += 1
    end
    return (Complex(sr0, si0), Complex(sr1, si1), Complex(sr2, si2), Complex(sr3, si3))
end

# Fused complex axpy kernels parameterized by real vector width. `W` real
# lanes hold `W/2` complex numbers; both the AVX2/NEON and AVX-512 widths use
# the same loop, sharing each loaded vector across the columns it updates.
# Each source contributes two `fmuladd`s (real term, then cross term). Zig's
# `factCAxpy4SrcImpl` keeps `res + mulAdd(a, x, swap(x) * c)`, so complex
# Julia/Zig factorizations agree to rounding, not bitwise.
@inline function _f_axpy4src_c_width!(
    ::Val{W},
    y::Ptr{T},
    x0::Ptr{T},
    x1::Ptr{T},
    x2::Ptr{T},
    x3::Ptr{T},
    a0::T,
    a1::T,
    a2::T,
    a3::T,
    n::Int,
) where {W,T}
    R = _real_type(T)
    C = W >> 1
    yp = reinterpret(Ptr{R}, y)
    x0p = reinterpret(Ptr{R}, x0)
    x1p = reinterpret(Ptr{R}, x1)
    x2p = reinterpret(Ptr{R}, x2)
    x3p = reinterpret(Ptr{R}, x3)
    sign = _f_vsign(Val(W), R)
    ar0 = _f_vsplat(Val(W), real(a0))
    cv0 = _f_vmul(Val(W), _f_vsplat(Val(W), -imag(a0)), sign)
    ar1 = _f_vsplat(Val(W), real(a1))
    cv1 = _f_vmul(Val(W), _f_vsplat(Val(W), -imag(a1)), sign)
    ar2 = _f_vsplat(Val(W), real(a2))
    cv2 = _f_vmul(Val(W), _f_vsplat(Val(W), -imag(a2)), sign)
    ar3 = _f_vsplat(Val(W), real(a3))
    cv3 = _f_vmul(Val(W), _f_vsplat(Val(W), -imag(a3)), sign)
    i = 0
    @inbounds while i + C <= n
        off = 2i
        res = _f_vload(Val(W), _fpadd(yp, off))
        xv = _f_vload(Val(W), _fpadd(x0p, off))
        res = _f_vfmadd(Val(W), ar0, xv, res)
        res = _f_vfmadd(Val(W), cv0, _f_vswap(Val(W), xv), res)
        xv = _f_vload(Val(W), _fpadd(x1p, off))
        res = _f_vfmadd(Val(W), ar1, xv, res)
        res = _f_vfmadd(Val(W), cv1, _f_vswap(Val(W), xv), res)
        xv = _f_vload(Val(W), _fpadd(x2p, off))
        res = _f_vfmadd(Val(W), ar2, xv, res)
        res = _f_vfmadd(Val(W), cv2, _f_vswap(Val(W), xv), res)
        xv = _f_vload(Val(W), _fpadd(x3p, off))
        res = _f_vfmadd(Val(W), ar3, xv, res)
        res = _f_vfmadd(Val(W), cv3, _f_vswap(Val(W), xv), res)
        _f_vstore!(Val(W), _fpadd(yp, off), res)
        i += C
    end
    @inbounds while i < n
        r0 = unsafe_load(x0p, 2i + 1)
        i0 = unsafe_load(x0p, 2i + 2)
        r1 = unsafe_load(x1p, 2i + 1)
        i1 = unsafe_load(x1p, 2i + 2)
        r2 = unsafe_load(x2p, 2i + 1)
        i2 = unsafe_load(x2p, 2i + 2)
        r3 = unsafe_load(x3p, 2i + 1)
        i3 = unsafe_load(x3p, 2i + 2)
        yr = unsafe_load(yp, 2i + 1)
        yi = unsafe_load(yp, 2i + 2)
        # Same operation order as the vector body (real term, then cross
        # term, source by source), and `muladd` lowers to the same
        # `llvm.fmuladd` as `_f_vfmadd`, so tail elements round like body
        # elements.
        yr = muladd(real(a0), r0, yr)
        yr = muladd(-imag(a0), i0, yr)
        yr = muladd(real(a1), r1, yr)
        yr = muladd(-imag(a1), i1, yr)
        yr = muladd(real(a2), r2, yr)
        yr = muladd(-imag(a2), i2, yr)
        yr = muladd(real(a3), r3, yr)
        yr = muladd(-imag(a3), i3, yr)
        yi = muladd(real(a0), i0, yi)
        yi = muladd(imag(a0), r0, yi)
        yi = muladd(real(a1), i1, yi)
        yi = muladd(imag(a1), r1, yi)
        yi = muladd(real(a2), i2, yi)
        yi = muladd(imag(a2), r2, yi)
        yi = muladd(real(a3), i3, yi)
        yi = muladd(imag(a3), r3, yi)
        unsafe_store!(yp, yr, 2i + 1)
        unsafe_store!(yp, yi, 2i + 2)
        i += 1
    end
    return nothing
end

@inline function _f_axpy4_c_width!(
    ::Val{W},
    y0::Ptr{T},
    y1::Ptr{T},
    y2::Ptr{T},
    y3::Ptr{T},
    x::Ptr{T},
    a0::T,
    a1::T,
    a2::T,
    a3::T,
    n::Int,
) where {W,T}
    R = _real_type(T)
    C = W >> 1
    xp = reinterpret(Ptr{R}, x)
    y0p = reinterpret(Ptr{R}, y0)
    y1p = reinterpret(Ptr{R}, y1)
    y2p = reinterpret(Ptr{R}, y2)
    y3p = reinterpret(Ptr{R}, y3)
    sign = _f_vsign(Val(W), R)
    ar0 = _f_vsplat(Val(W), real(a0))
    cv0 = _f_vmul(Val(W), _f_vsplat(Val(W), -imag(a0)), sign)
    ar1 = _f_vsplat(Val(W), real(a1))
    cv1 = _f_vmul(Val(W), _f_vsplat(Val(W), -imag(a1)), sign)
    ar2 = _f_vsplat(Val(W), real(a2))
    cv2 = _f_vmul(Val(W), _f_vsplat(Val(W), -imag(a2)), sign)
    ar3 = _f_vsplat(Val(W), real(a3))
    cv3 = _f_vmul(Val(W), _f_vsplat(Val(W), -imag(a3)), sign)
    i = 0
    @inbounds while i + C <= n
        off = 2i
        xv = _f_vload(Val(W), _fpadd(xp, off))
        sw = _f_vswap(Val(W), xv)
        yv = _f_vload(Val(W), _fpadd(y0p, off))
        yv = _f_vfmadd(Val(W), ar0, xv, yv)
        yv = _f_vfmadd(Val(W), cv0, sw, yv)
        _f_vstore!(Val(W), _fpadd(y0p, off), yv)
        yv = _f_vload(Val(W), _fpadd(y1p, off))
        yv = _f_vfmadd(Val(W), ar1, xv, yv)
        yv = _f_vfmadd(Val(W), cv1, sw, yv)
        _f_vstore!(Val(W), _fpadd(y1p, off), yv)
        yv = _f_vload(Val(W), _fpadd(y2p, off))
        yv = _f_vfmadd(Val(W), ar2, xv, yv)
        yv = _f_vfmadd(Val(W), cv2, sw, yv)
        _f_vstore!(Val(W), _fpadd(y2p, off), yv)
        yv = _f_vload(Val(W), _fpadd(y3p, off))
        yv = _f_vfmadd(Val(W), ar3, xv, yv)
        yv = _f_vfmadd(Val(W), cv3, sw, yv)
        _f_vstore!(Val(W), _fpadd(y3p, off), yv)
        i += C
    end
    @inbounds while i < n
        xr = unsafe_load(xp, 2i + 1)
        xi = unsafe_load(xp, 2i + 2)
        for (yp, a) in ((y0p, a0), (y1p, a1), (y2p, a2), (y3p, a3))
            yr = unsafe_load(yp, 2i + 1)
            yi = unsafe_load(yp, 2i + 2)
            # Vector-body order (real term, then cross term) with the same
            # `llvm.fmuladd` lowering as `_f_vfmadd`.
            unsafe_store!(yp, muladd(-imag(a), xi, muladd(real(a), xr, yr)), 2i + 1)
            unsafe_store!(yp, muladd(imag(a), xr, muladd(real(a), xi, yi)), 2i + 2)
        end
        i += 1
    end
    return nothing
end

# Fused real axpy kernels parameterized by vector width (narrow AVX2/NEON
# path uses the same shared-source loads as the wide AVX-512 path).
@inline function _f_axpy4src_r_width!(
    ::Val{W},
    y::Ptr{T},
    x0::Ptr{T},
    x1::Ptr{T},
    x2::Ptr{T},
    x3::Ptr{T},
    a0::T,
    a1::T,
    a2::T,
    a3::T,
    n::Int,
) where {W,T}
    a0v = _f_vsplat(Val(W), a0)
    a1v = _f_vsplat(Val(W), a1)
    a2v = _f_vsplat(Val(W), a2)
    a3v = _f_vsplat(Val(W), a3)
    i = 0
    @inbounds while i + W <= n
        res = _f_vload(Val(W), _fpadd(y, i))
        res = _f_vfmadd(Val(W), a0v, _f_vload(Val(W), _fpadd(x0, i)), res)
        res = _f_vfmadd(Val(W), a1v, _f_vload(Val(W), _fpadd(x1, i)), res)
        res = _f_vfmadd(Val(W), a2v, _f_vload(Val(W), _fpadd(x2, i)), res)
        res = _f_vfmadd(Val(W), a3v, _f_vload(Val(W), _fpadd(x3, i)), res)
        _f_vstore!(Val(W), _fpadd(y, i), res)
        i += W
    end
    @inbounds while i < n
        v0 = unsafe_load(x0, i + 1)
        v1 = unsafe_load(x1, i + 1)
        v2 = unsafe_load(x2, i + 1)
        v3 = unsafe_load(x3, i + 1)
        acc = muladd(
            a0, v0, muladd(a1, v1, muladd(a2, v2, muladd(a3, v3, unsafe_load(y, i + 1))))
        )
        unsafe_store!(y, acc, i + 1)
        i += 1
    end
    return nothing
end

@inline function _f_axpy4_r_width!(
    ::Val{W},
    y0::Ptr{T},
    y1::Ptr{T},
    y2::Ptr{T},
    y3::Ptr{T},
    x::Ptr{T},
    a0::T,
    a1::T,
    a2::T,
    a3::T,
    n::Int,
) where {W,T}
    a0v = _f_vsplat(Val(W), a0)
    a1v = _f_vsplat(Val(W), a1)
    a2v = _f_vsplat(Val(W), a2)
    a3v = _f_vsplat(Val(W), a3)
    i = 0
    @inbounds while i + W <= n
        xv = _f_vload(Val(W), _fpadd(x, i))
        _f_vstore!(
            Val(W),
            _fpadd(y0, i),
            _f_vfmadd(Val(W), a0v, xv, _f_vload(Val(W), _fpadd(y0, i))),
        )
        _f_vstore!(
            Val(W),
            _fpadd(y1, i),
            _f_vfmadd(Val(W), a1v, xv, _f_vload(Val(W), _fpadd(y1, i))),
        )
        _f_vstore!(
            Val(W),
            _fpadd(y2, i),
            _f_vfmadd(Val(W), a2v, xv, _f_vload(Val(W), _fpadd(y2, i))),
        )
        _f_vstore!(
            Val(W),
            _fpadd(y3, i),
            _f_vfmadd(Val(W), a3v, xv, _f_vload(Val(W), _fpadd(y3, i))),
        )
        i += W
    end
    @inbounds while i < n
        v = unsafe_load(x, i + 1)
        unsafe_store!(y0, muladd(a0, v, unsafe_load(y0, i + 1)), i + 1)
        unsafe_store!(y1, muladd(a1, v, unsafe_load(y1, i + 1)), i + 1)
        unsafe_store!(y2, muladd(a2, v, unsafe_load(y2, i + 1)), i + 1)
        unsafe_store!(y3, muladd(a3, v, unsafe_load(y3, i + 1)), i + 1)
        i += 1
    end
    return nothing
end

@inline function _f_axpy4src!(
    y::Ptr{T},
    x0::Ptr{T},
    x1::Ptr{T},
    x2::Ptr{T},
    x3::Ptr{T},
    a0::T,
    a1::T,
    a2::T,
    a3::T,
    n::Int,
) where {T}
    if T === ComplexF64 && _f_wide()
        yp = reinterpret(Ptr{Float64}, y)
        x0p = reinterpret(Ptr{Float64}, x0)
        x1p = reinterpret(Ptr{Float64}, x1)
        x2p = reinterpret(Ptr{Float64}, x2)
        x3p = reinterpret(Ptr{Float64}, x3)
        av0 = JuliaBlas3._v8f64splat(real(a0))
        cv0 = (
            -imag(a0),
            imag(a0),
            -imag(a0),
            imag(a0),
            -imag(a0),
            imag(a0),
            -imag(a0),
            imag(a0),
        )
        av1 = JuliaBlas3._v8f64splat(real(a1))
        cv1 = (
            -imag(a1),
            imag(a1),
            -imag(a1),
            imag(a1),
            -imag(a1),
            imag(a1),
            -imag(a1),
            imag(a1),
        )
        av2 = JuliaBlas3._v8f64splat(real(a2))
        cv2 = (
            -imag(a2),
            imag(a2),
            -imag(a2),
            imag(a2),
            -imag(a2),
            imag(a2),
            -imag(a2),
            imag(a2),
        )
        av3 = JuliaBlas3._v8f64splat(real(a3))
        cv3 = (
            -imag(a3),
            imag(a3),
            -imag(a3),
            imag(a3),
            -imag(a3),
            imag(a3),
            -imag(a3),
            imag(a3),
        )
        i = 0
        @inbounds while i + 4 <= n
            res = JuliaBlas3._v8f64load(_fpadd(yp, 2i))
            xv = JuliaBlas3._v8f64load(_fpadd(x0p, 2i))
            sw = (xv[2], xv[1], xv[4], xv[3], xv[6], xv[5], xv[8], xv[7])
            res = JuliaBlas3._v8f64add(
                res, JuliaBlas3._v8f64fmadd(av0, xv, JuliaBlas3._v8f64mul(sw, cv0))
            )
            xv = JuliaBlas3._v8f64load(_fpadd(x1p, 2i))
            sw = (xv[2], xv[1], xv[4], xv[3], xv[6], xv[5], xv[8], xv[7])
            res = JuliaBlas3._v8f64add(
                res, JuliaBlas3._v8f64fmadd(av1, xv, JuliaBlas3._v8f64mul(sw, cv1))
            )
            xv = JuliaBlas3._v8f64load(_fpadd(x2p, 2i))
            sw = (xv[2], xv[1], xv[4], xv[3], xv[6], xv[5], xv[8], xv[7])
            res = JuliaBlas3._v8f64add(
                res, JuliaBlas3._v8f64fmadd(av2, xv, JuliaBlas3._v8f64mul(sw, cv2))
            )
            xv = JuliaBlas3._v8f64load(_fpadd(x3p, 2i))
            sw = (xv[2], xv[1], xv[4], xv[3], xv[6], xv[5], xv[8], xv[7])
            res = JuliaBlas3._v8f64add(
                res, JuliaBlas3._v8f64fmadd(av3, xv, JuliaBlas3._v8f64mul(sw, cv3))
            )
            JuliaBlas3._v8f64store!(_fpadd(yp, 2i), res)
            i += 4
        end
        @inbounds while i < n
            r0 = unsafe_load(x0p, 2i + 1)
            i0 = unsafe_load(x0p, 2i + 2)
            r1 = unsafe_load(x1p, 2i + 1)
            i1 = unsafe_load(x1p, 2i + 2)
            r2 = unsafe_load(x2p, 2i + 1)
            i2 = unsafe_load(x2p, 2i + 2)
            r3 = unsafe_load(x3p, 2i + 1)
            i3 = unsafe_load(x3p, 2i + 2)
            yr = unsafe_load(yp, 2i + 1)
            yi = unsafe_load(yp, 2i + 2)
            unsafe_store!(
                yp,
                muladd(
                    real(a0),
                    r0,
                    muladd(
                        -imag(a0),
                        i0,
                        muladd(
                            real(a1),
                            r1,
                            muladd(
                                -imag(a1),
                                i1,
                                muladd(
                                    real(a2),
                                    r2,
                                    muladd(
                                        -imag(a2),
                                        i2,
                                        muladd(real(a3), r3, muladd(-imag(a3), i3, yr)),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
                2i + 1,
            )
            unsafe_store!(
                yp,
                muladd(
                    real(a0),
                    i0,
                    muladd(
                        imag(a0),
                        r0,
                        muladd(
                            real(a1),
                            i1,
                            muladd(
                                imag(a1),
                                r1,
                                muladd(
                                    real(a2),
                                    i2,
                                    muladd(
                                        imag(a2),
                                        r2,
                                        muladd(real(a3), i3, muladd(imag(a3), r3, yi)),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
                2i + 2,
            )
            i += 1
        end
    elseif T === ComplexF32 && _f_wide()
        yp = reinterpret(Ptr{Float32}, y)
        x0p = reinterpret(Ptr{Float32}, x0)
        x1p = reinterpret(Ptr{Float32}, x1)
        x2p = reinterpret(Ptr{Float32}, x2)
        x3p = reinterpret(Ptr{Float32}, x3)
        av0 = JuliaBlas3._v16f32splat(real(a0))
        cv0 = (
            -imag(a0),
            imag(a0),
            -imag(a0),
            imag(a0),
            -imag(a0),
            imag(a0),
            -imag(a0),
            imag(a0),
            -imag(a0),
            imag(a0),
            -imag(a0),
            imag(a0),
            -imag(a0),
            imag(a0),
            -imag(a0),
            imag(a0),
        )
        av1 = JuliaBlas3._v16f32splat(real(a1))
        cv1 = (
            -imag(a1),
            imag(a1),
            -imag(a1),
            imag(a1),
            -imag(a1),
            imag(a1),
            -imag(a1),
            imag(a1),
            -imag(a1),
            imag(a1),
            -imag(a1),
            imag(a1),
            -imag(a1),
            imag(a1),
            -imag(a1),
            imag(a1),
        )
        av2 = JuliaBlas3._v16f32splat(real(a2))
        cv2 = (
            -imag(a2),
            imag(a2),
            -imag(a2),
            imag(a2),
            -imag(a2),
            imag(a2),
            -imag(a2),
            imag(a2),
            -imag(a2),
            imag(a2),
            -imag(a2),
            imag(a2),
            -imag(a2),
            imag(a2),
            -imag(a2),
            imag(a2),
        )
        av3 = JuliaBlas3._v16f32splat(real(a3))
        cv3 = (
            -imag(a3),
            imag(a3),
            -imag(a3),
            imag(a3),
            -imag(a3),
            imag(a3),
            -imag(a3),
            imag(a3),
            -imag(a3),
            imag(a3),
            -imag(a3),
            imag(a3),
            -imag(a3),
            imag(a3),
            -imag(a3),
            imag(a3),
        )
        i = 0
        @inbounds while i + 8 <= n
            res = JuliaBlas3._v16f32load(_fpadd(yp, 2i))
            xv = JuliaBlas3._v16f32load(_fpadd(x0p, 2i))
            sw = (
                xv[2],
                xv[1],
                xv[4],
                xv[3],
                xv[6],
                xv[5],
                xv[8],
                xv[7],
                xv[10],
                xv[9],
                xv[12],
                xv[11],
                xv[14],
                xv[13],
                xv[16],
                xv[15],
            )
            res = JuliaBlas3._v16f32add(
                res, JuliaBlas3._v16f32fmadd(av0, xv, JuliaBlas3._v16f32mul(sw, cv0))
            )
            xv = JuliaBlas3._v16f32load(_fpadd(x1p, 2i))
            sw = (
                xv[2],
                xv[1],
                xv[4],
                xv[3],
                xv[6],
                xv[5],
                xv[8],
                xv[7],
                xv[10],
                xv[9],
                xv[12],
                xv[11],
                xv[14],
                xv[13],
                xv[16],
                xv[15],
            )
            res = JuliaBlas3._v16f32add(
                res, JuliaBlas3._v16f32fmadd(av1, xv, JuliaBlas3._v16f32mul(sw, cv1))
            )
            xv = JuliaBlas3._v16f32load(_fpadd(x2p, 2i))
            sw = (
                xv[2],
                xv[1],
                xv[4],
                xv[3],
                xv[6],
                xv[5],
                xv[8],
                xv[7],
                xv[10],
                xv[9],
                xv[12],
                xv[11],
                xv[14],
                xv[13],
                xv[16],
                xv[15],
            )
            res = JuliaBlas3._v16f32add(
                res, JuliaBlas3._v16f32fmadd(av2, xv, JuliaBlas3._v16f32mul(sw, cv2))
            )
            xv = JuliaBlas3._v16f32load(_fpadd(x3p, 2i))
            sw = (
                xv[2],
                xv[1],
                xv[4],
                xv[3],
                xv[6],
                xv[5],
                xv[8],
                xv[7],
                xv[10],
                xv[9],
                xv[12],
                xv[11],
                xv[14],
                xv[13],
                xv[16],
                xv[15],
            )
            res = JuliaBlas3._v16f32add(
                res, JuliaBlas3._v16f32fmadd(av3, xv, JuliaBlas3._v16f32mul(sw, cv3))
            )
            JuliaBlas3._v16f32store!(_fpadd(yp, 2i), res)
            i += 8
        end
        @inbounds while i < n
            r0 = unsafe_load(x0p, 2i + 1)
            i0 = unsafe_load(x0p, 2i + 2)
            r1 = unsafe_load(x1p, 2i + 1)
            i1 = unsafe_load(x1p, 2i + 2)
            r2 = unsafe_load(x2p, 2i + 1)
            i2 = unsafe_load(x2p, 2i + 2)
            r3 = unsafe_load(x3p, 2i + 1)
            i3 = unsafe_load(x3p, 2i + 2)
            yr = unsafe_load(yp, 2i + 1)
            yi = unsafe_load(yp, 2i + 2)
            unsafe_store!(
                yp,
                muladd(
                    real(a0),
                    r0,
                    muladd(
                        -imag(a0),
                        i0,
                        muladd(
                            real(a1),
                            r1,
                            muladd(
                                -imag(a1),
                                i1,
                                muladd(
                                    real(a2),
                                    r2,
                                    muladd(
                                        -imag(a2),
                                        i2,
                                        muladd(real(a3), r3, muladd(-imag(a3), i3, yr)),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
                2i + 1,
            )
            unsafe_store!(
                yp,
                muladd(
                    real(a0),
                    i0,
                    muladd(
                        imag(a0),
                        r0,
                        muladd(
                            real(a1),
                            i1,
                            muladd(
                                imag(a1),
                                r1,
                                muladd(
                                    real(a2),
                                    i2,
                                    muladd(
                                        imag(a2),
                                        r2,
                                        muladd(real(a3), i3, muladd(imag(a3), r3, yi)),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
                2i + 2,
            )
            i += 1
        end
    elseif T === ComplexF64 || T === ComplexF32
        if T === ComplexF64
            _f_axpy4src_c_width!(Val(4), y, x0, x1, x2, x3, a0, a1, a2, a3, n)
        else
            _f_axpy4src_c_width!(Val(8), y, x0, x1, x2, x3, a0, a1, a2, a3, n)
        end
    elseif T === Float64 || T === Float32
        if _f_wide()
            if T === Float64
                a0v = JuliaBlas3._v8f64splat(a0)
                a1v = JuliaBlas3._v8f64splat(a1)
                a2v = JuliaBlas3._v8f64splat(a2)
                a3v = JuliaBlas3._v8f64splat(a3)
                i = 0
                @inbounds while i + 8 <= n
                    acc = JuliaBlas3._v8f64load(_fpadd(y, i))
                    acc = JuliaBlas3._v8f64fmadd(
                        a0v, JuliaBlas3._v8f64load(_fpadd(x0, i)), acc
                    )
                    acc = JuliaBlas3._v8f64fmadd(
                        a1v, JuliaBlas3._v8f64load(_fpadd(x1, i)), acc
                    )
                    acc = JuliaBlas3._v8f64fmadd(
                        a2v, JuliaBlas3._v8f64load(_fpadd(x2, i)), acc
                    )
                    acc = JuliaBlas3._v8f64fmadd(
                        a3v, JuliaBlas3._v8f64load(_fpadd(x3, i)), acc
                    )
                    JuliaBlas3._v8f64store!(_fpadd(y, i), acc)
                    i += 8
                end
                @inbounds while i < n
                    acc = muladd(
                        a0,
                        unsafe_load(x0, i + 1),
                        muladd(
                            a1,
                            unsafe_load(x1, i + 1),
                            muladd(
                                a2,
                                unsafe_load(x2, i + 1),
                                muladd(a3, unsafe_load(x3, i + 1), unsafe_load(y, i + 1)),
                            ),
                        ),
                    )
                    unsafe_store!(y, acc, i + 1)
                    i += 1
                end
            else
                a0v = JuliaBlas3._v16f32splat(a0)
                a1v = JuliaBlas3._v16f32splat(a1)
                a2v = JuliaBlas3._v16f32splat(a2)
                a3v = JuliaBlas3._v16f32splat(a3)
                i = 0
                @inbounds while i + 16 <= n
                    acc = JuliaBlas3._v16f32load(_fpadd(y, i))
                    acc = JuliaBlas3._v16f32fmadd(
                        a0v, JuliaBlas3._v16f32load(_fpadd(x0, i)), acc
                    )
                    acc = JuliaBlas3._v16f32fmadd(
                        a1v, JuliaBlas3._v16f32load(_fpadd(x1, i)), acc
                    )
                    acc = JuliaBlas3._v16f32fmadd(
                        a2v, JuliaBlas3._v16f32load(_fpadd(x2, i)), acc
                    )
                    acc = JuliaBlas3._v16f32fmadd(
                        a3v, JuliaBlas3._v16f32load(_fpadd(x3, i)), acc
                    )
                    JuliaBlas3._v16f32store!(_fpadd(y, i), acc)
                    i += 16
                end
                @inbounds while i < n
                    acc = muladd(
                        a0,
                        unsafe_load(x0, i + 1),
                        muladd(
                            a1,
                            unsafe_load(x1, i + 1),
                            muladd(
                                a2,
                                unsafe_load(x2, i + 1),
                                muladd(a3, unsafe_load(x3, i + 1), unsafe_load(y, i + 1)),
                            ),
                        ),
                    )
                    unsafe_store!(y, acc, i + 1)
                    i += 1
                end
            end
        else
            if T === Float64
                _f_axpy4src_r_width!(Val(4), y, x0, x1, x2, x3, a0, a1, a2, a3, n)
            else
                _f_axpy4src_r_width!(Val(8), y, x0, x1, x2, x3, a0, a1, a2, a3, n)
            end
        end
    else
        @inbounds for i in 0:(n - 1)
            v0 = unsafe_load(x0, i + 1)
            v1 = unsafe_load(x1, i + 1)
            v2 = unsafe_load(x2, i + 1)
            v3 = unsafe_load(x3, i + 1)
            acc = muladd(
                a0,
                v0,
                muladd(a1, v1, muladd(a2, v2, muladd(a3, v3, unsafe_load(y, i + 1)))),
            )
            unsafe_store!(y, acc, i + 1)
        end
    end
    return nothing
end

@inline function _f_panel_wupdate!(
    wdst::Ptr{T},
    asrc0::Ptr{T},
    ld::Int,
    w::Ptr{T},
    wrow::Int,
    ldw::Int,
    ncols::Int,
    len::Int,
) where {T}
    j = 0
    while j + 4 <= ncols
        c0 = -_fg(w, wrow + j * ldw)
        c1 = -_fg(w, wrow + (j + 1) * ldw)
        c2 = -_fg(w, wrow + (j + 2) * ldw)
        c3 = -_fg(w, wrow + (j + 3) * ldw)
        iszero(c0) && iszero(c1) && iszero(c2) && iszero(c3) && (j += 4; continue)
        _f_axpy4src!(
            wdst,
            _fpadd(asrc0, j * ld),
            _fpadd(asrc0, (j + 1) * ld),
            _fpadd(asrc0, (j + 2) * ld),
            _fpadd(asrc0, (j + 3) * ld),
            c0,
            c1,
            c2,
            c3,
            len,
        )
        j += 4
    end
    while j < ncols
        c = -_fg(w, wrow + j * ldw)
        if !iszero(c)
            _f_axpy!(wdst, _fpadd(asrc0, j * ld), c, len)
        end
        j += 1
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Dense block sizes tuned by scalar type / problem size
# ---------------------------------------------------------------------------

@inline function _f_nb_qr(::Type{T}, m::Int, n::Int) where {T}
    k = min(m, n)
    k == 0 && (k = max(m, n))
    if T === Float64
        return k <= 384 ? 16 : (k <= 768 ? 24 : 32)
    elseif T === Float32
        return k <= 768 ? 16 : 32
    elseif T === ComplexF64
        return k <= 256 ? 16 : (k <= 768 ? 24 : 32)
    end
    return k <= 768 ? 16 : 24
end

# Cholesky base-case width: the row-batch leaf (`_f_chol_leaf!`) keeps a
# 64x64 block cache resident (faer uses the same recursion threshold).
@inline _f_chol_leaf_fast(::Type{T}) where {T} = 64
# Leaf block width for the recursive LU: small matrices pay more for extra
# recursion levels than a wider unblocked leaf, while larger matrices favour
# the cache-resident 8-column leaf.
# One-pass vector maximum/index update for LU pivot search.  Lanes that do
# not strictly improve keep their previous value and row, matching the scalar
# first-maximum tie rule and ignoring NaNs.
for (T, W, llty) in (
    (Float64, 4, "double"),
    (Float64, 8, "double"),
    (Float32, 8, "float"),
    (Float32, 16, "float"),
)
    arr_ty = "[$W x $llty]"
    vec_ty = "<$W x $llty>"
    iarr_ty = "[$W x i64]"
    ivec_ty = "<$W x i64>"
    lanes_vec = "<" * join(("i64 $i" for i in 0:(W - 1)), ", ") * ">"
    fabs_intrinsic = "llvm.fabs.v$(W)" * (T === Float64 ? "f64" : "f32")
    llvmsrc = """
    define { $arr_ty, $iarr_ty } @entry($arr_ty %bv, $iarr_ty %bi, ptr %p, i64 %base) alwaysinline {
    top:
        %v = load $vec_ty, ptr %p, align 1
        %av = call $vec_ty @$fabs_intrinsic($vec_ty %v)
        %bt = alloca $arr_ty, align 32
        store $arr_ty %bv, ptr %bt, align 32
        %b = load $vec_ty, ptr %bt, align 32
        %m = fcmp ogt $vec_ty %av, %b
        %r = select <$W x i1> %m, $vec_ty %av, $vec_ty %b
        %it = alloca $iarr_ty, align 32
        store $iarr_ty %bi, ptr %it, align 32
        %ii = load $ivec_ty, ptr %it, align 32
        %b0 = insertelement $ivec_ty poison, i64 %base, i32 0
        %basev = shufflevector $ivec_ty %b0, $ivec_ty poison, <$W x i32> zeroinitializer
        %lane = add $ivec_ty %basev, $lanes_vec
        %ri = select <$W x i1> %m, $ivec_ty %lane, $ivec_ty %ii
        %out0 = alloca { $arr_ty, $iarr_ty }, align 32
        %p0 = getelementptr inbounds { $arr_ty, $iarr_ty }, ptr %out0, i32 0, i32 0
        %p1 = getelementptr inbounds { $arr_ty, $iarr_ty }, ptr %out0, i32 0, i32 1
        store $vec_ty %r, ptr %bt, align 32
        %ro = load $arr_ty, ptr %bt, align 32
        store $arr_ty %ro, ptr %p0, align 32
        store $ivec_ty %ri, ptr %it, align 32
        %rio = load $iarr_ty, ptr %it, align 32
        store $iarr_ty %rio, ptr %p1, align 32
        %out = load { $arr_ty, $iarr_ty }, ptr %out0, align 32
        ret { $arr_ty, $iarr_ty } %out
    }
    """
    @eval @inline function _f_lu_pivot_step(
        ::Val{$W}, bv::NTuple{$W,$T}, bi::NTuple{$W,Int}, p::Ptr{$T}, base::Int
    )
        return Base.llvmcall(
            ($llvmsrc, "entry"),
            Tuple{NTuple{$W,$T},NTuple{$W,Int}},
            Tuple{NTuple{$W,$T},NTuple{$W,Int},Ptr{$T},Int},
            bv,
            bi,
            p,
            base,
        )
    end
end

@inline function _f_lu_pivot_col!(::Val{W}, colj::Ptr{T}, row0::Int, last::Int) where {W,T}
    pv_abs = abs(_fg(colj, row0 - 1))
    pv_abs != pv_abs && return row0
    bv = _f_vsplat(Val(W), pv_abs)
    bi = ntuple(_ -> row0, Val(W))
    i = row0
    @inbounds while i + W - 1 <= last
        bv, bi = _f_lu_pivot_step(Val(W), bv, bi, _fpadd(colj, i - 1), i)
        i += W
    end
    best_val = bv[1]
    best_idx = bi[1]
    for l in 2:W
        v = bv[l]
        idx = bi[l]
        if v > best_val || (v == best_val && idx < best_idx)
            best_val = v
            best_idx = idx
        end
    end
    @inbounds while i <= last
        v = abs(_fg(colj, i - 1))
        if v > best_val
            best_val = v
            best_idx = i
        end
        i += 1
    end
    return best_idx
end

@inline _f_lu_blocksize(m::Int, n::Int) = widemul(m, n) >= 40_000 ? 8 : 16
# Below this size the unblocked permutation kernel is faster than recursion.
@inline _f_lu_threshold() = _f_wide() ? 48 : 32
# Keep recursive splits on whole vector-width panels so the triangular solve
# and trailing product see aligned block edges instead of odd column counts.
@inline function _f_lu_nsplit(::Type{T}, n::Int) where {T}
    k = max(2, 128 ÷ (isbitstype(T) ? sizeof(T) : 8))
    k2 = k >> 1
    return n >= k ? div(n + k2, k) * k2 : n >> 1
end

@inline _f_adj(x::Complex, herm::Bool) = herm ? conj(x) : x
@inline _f_adj(x, herm::Bool) = x
@inline _f_realscalar(x::Complex) = complex(real(x))
@inline _f_realscalar(x) = x
@inline _f_to_T(::Type{T}, x) where {T} = convert(T, x)
@inline _f_to_T(::Type{T}, x::Real) where {T<:Real} = convert(T, x)
@inline _f_to_T(::Type{Complex{T}}, x::Real) where {T<:Real} =
    Complex{T}(convert(T, x), zero(T))

# ---------------------------------------------------------------------------
# Cholesky recursive panel / leaf (lower, Hermitian or symmetric)
# ---------------------------------------------------------------------------

# Cholesky base case: left-looking "row batch" kernel after faer's
# `simd_cholesky` (faer-rs, MIT licence, `linalg/cholesky/ldlt/factor.rs`).
# The rows are processed in batches of four SIMD vectors. For each batch and
# every column j left of (and inside) its diagonal block, the batch segment
# of column j is loaded once into registers, receives all of its updates
# `-= L[batch, k] * L[j, k]'` (k < j) there, is scaled by `1/L[j, j]` and
# stored. Compared with right-looking column axpys this reads each updated
# element once per batch instead of once per k, and it keeps the
# off-diagonal (TRSM) part of the small block in the same loop. Every entry
# gets its updates in ascending k with fused multiply-adds, then one scale by
# the pivot's reciprocal (for real types the same per-element arithmetic as
# the axpy leaf `_f_chol_leaf_axpy!`).
# Returns the first failed pivot (1-based) or 0.
function _f_chol_leaf!(p::Ptr{T}, ld::Int, w::Int, check::Bool, herm::Bool) where {T}
    if T === Float64 || T === ComplexF64
        return if _f_wide()
            _f_chol_rb!(Val(8), p, ld, w, check, herm)
        else
            _f_chol_rb!(Val(4), p, ld, w, check, herm)
        end
    elseif T === Float32 || T === ComplexF32
        return if _f_wide()
            _f_chol_rb!(Val(16), p, ld, w, check, herm)
        else
            _f_chol_rb!(Val(8), p, ld, w, check, herm)
        end
    end
    return _f_chol_leaf_axpy!(p, ld, w, check, herm)
end

# `W` real lanes per vector; complex entries are interleaved (re, im) pairs,
# so a vector holds W/2 of them. A batch is four vectors.
function _f_chol_rb!(
    ::Val{W}, p::Ptr{T}, ld::Int, n::Int, check::Bool, herm::Bool
) where {W,T}
    c = T <: Complex ? 2 : 1
    br = (4 * W) ÷ c
    info = 0
    s = 0
    while s < n
        len = min(br, n - s)
        nv = (c * len) ÷ W
        part = (c * len) % W != 0
        r = if nv == 4
            _f_chol_rb_batch!(Val(W), Val(4), Val(false), p, ld, n, s, len, check, herm)
        elseif nv == 3
            if part
                _f_chol_rb_batch!(Val(W), Val(3), Val(true), p, ld, n, s, len, check, herm)
            else
                _f_chol_rb_batch!(Val(W), Val(3), Val(false), p, ld, n, s, len, check, herm)
            end
        elseif nv == 2
            if part
                _f_chol_rb_batch!(Val(W), Val(2), Val(true), p, ld, n, s, len, check, herm)
            else
                _f_chol_rb_batch!(Val(W), Val(2), Val(false), p, ld, n, s, len, check, herm)
            end
        elseif nv == 1
            if part
                _f_chol_rb_batch!(Val(W), Val(1), Val(true), p, ld, n, s, len, check, herm)
            else
                _f_chol_rb_batch!(Val(W), Val(1), Val(false), p, ld, n, s, len, check, herm)
            end
        else
            _f_chol_rb_batch!(Val(W), Val(0), Val(true), p, ld, n, s, len, check, herm)
        end
        if r != 0
            info == 0 && (info = r)
            check && return info
        end
        s += len
    end
    return info
end

# Partial vectors: lanes `lo+1:hi` of `q` (1-based), by the LLVM masked
# load/store intrinsics, so nothing outside those lanes is read or written
# (the last column of the matrix may end inside the vector, and the upper
# triangle must stay untouched). Masked-off lanes load as zero.
for (R, lt) in ((Float64, "double"), (Float32, "float")), W in (4, 8, 16)
    vt = "<$W x $lt>"
    at = "[$W x $lt]"
    it = "<$W x i64>"
    lanes = "<" * join(("i64 $l" for l in 0:(W - 1)), ", ") * ">"
    sfx = "v$(W)" * (R === Float64 ? "f64" : "f32")
    mask = """
        %lo0 = insertelement $it poison, i64 %lo, i32 0
        %los = shufflevector $it %lo0, $it poison, <$W x i32> zeroinitializer
        %hi0 = insertelement $it poison, i64 %hi, i32 0
        %his = shufflevector $it %hi0, $it poison, <$W x i32> zeroinitializer
        %m1 = icmp sge $it $lanes, %los
        %m2 = icmp slt $it $lanes, %his
        %m = and <$W x i1> %m1, %m2
    """
    ld = """
    declare $vt @llvm.masked.load.$sfx.p0(ptr, i32, <$W x i1>, $vt)
    define $at @entry(ptr %p, i64 %lo, i64 %hi) alwaysinline {
    top:
    $mask
        %v = call $vt @llvm.masked.load.$sfx.p0(ptr %p, i32 1, <$W x i1> %m, $vt zeroinitializer)
        %a = alloca $at, align 64
        store $vt %v, ptr %a, align 64
        %out = load $at, ptr %a, align 64
        ret $at %out
    }
    """
    st = """
    declare void @llvm.masked.store.$sfx.p0($vt, ptr, i32, <$W x i1>)
    define void @entry(ptr %p, $at %x, i64 %lo, i64 %hi) alwaysinline {
    top:
    $mask
        %a = alloca $at, align 64
        store $at %x, ptr %a, align 64
        %v = load $vt, ptr %a, align 64
        call void @llvm.masked.store.$sfx.p0($vt %v, ptr %p, i32 1, <$W x i1> %m)
        ret void
    }
    """
    @eval @inline _f_rb_mload(::Val{$W}, q::Ptr{$R}, cnt::Int) =
        Base.llvmcall(($ld, "entry"), NTuple{$W,$R}, Tuple{Ptr{$R},Int,Int}, q, 0, cnt)
    @eval @inline _f_rb_mstore!(q::Ptr{$R}, v::NTuple{$W,$R}, lo::Int, hi::Int) =
        Base.llvmcall(
            ($st, "entry"), Cvoid, Tuple{Ptr{$R},NTuple{$W,$R},Int,Int}, q, v, lo, hi
        )
end

# acc[v] += a1 * x[v] (real) / a1 * x[v] + a2 * swap(x[v]) (interleaved
# complex) for the NV full vectors x at `q`.
@inline _f_rb_rupd(::Val{W}, acc::NTuple{NV,Any}, a1, q::Ptr) where {W,NV} = ntuple(
    v -> _f_vfmadd(Val(W), a1, _f_vload(Val(W), _fpadd(q, (v - 1) * W)), acc[v]),
    Val(NV),
)
@inline function _f_rb_cupd(::Val{W}, acc::NTuple{NV,Any}, a1, a2, q::Ptr) where {W,NV}
    return ntuple(Val(NV)) do v
        x = _f_vload(Val(W), _fpadd(q, (v - 1) * W))
        _f_vfmadd(Val(W), a2, _f_vswap(Val(W), x), _f_vfmadd(Val(W), a1, x, acc[v]))
    end
end
@inline _f_rb_load(::Val{W}, ::Val{NV}, q::Ptr) where {W,NV} =
    ntuple(v -> _f_vload(Val(W), _fpadd(q, (v - 1) * W)), Val(NV))

# One batch of rows `s:s+len-1` (0-based): NV full vectors plus, with PART, a
# partial one. Columns j < s are off-diagonal (TRSM) columns of the batch;
# s <= j < s + len are in its diagonal block, where only rows > j are stored
# (the upper triangle of the block is never written).
@inline function _f_chol_rb_batch!(
    ::Val{W},
    ::Val{NV},
    ::Val{PART},
    p::Ptr{T},
    ld::Int,
    n::Int,
    s::Int,
    len::Int,
    check::Bool,
    herm::Bool,
) where {W,NV,PART,T}
    R = _real_type(T)
    c = T <: Complex ? 2 : 1
    pr = Ptr{R}(p)
    rem = c * len - NV * W
    info = 0
    sgn = _f_vsign(Val(W), R)
    @inbounds for j in 0:(s + len - 1)
        colj = _fpadd(pr, c * (j * ld + s))
        acc = _f_rb_load(Val(W), Val(NV), colj)
        accp = if PART
            _f_rb_mload(Val(W), _fpadd(colj, NV * W), rem)
        else
            _f_vsplat(Val(W), zero(R))
        end
        for k in 0:(j - 1)
            colk = _fpadd(pr, c * (k * ld + s))
            ljk = _fg(p, j + k * ld)
            if T <: Complex
                # acc -= b * x with b = L[j,k]' (Hermitian) or L[j,k]:
                # b*x = re(b)*x + im(b)*(-x_im, x_re).
                bre = real(ljk)
                bim = herm ? -imag(ljk) : imag(ljk)
                a1 = _f_vsplat(Val(W), -bre)
                a2 = _f_vmul(Val(W), _f_vsplat(Val(W), bim), sgn)
                acc = _f_rb_cupd(Val(W), acc, a1, a2, colk)
                if PART
                    x = _f_rb_mload(Val(W), _fpadd(colk, NV * W), rem)
                    accp = _f_vfmadd(
                        Val(W), a2, _f_vswap(Val(W), x), _f_vfmadd(Val(W), a1, x, accp)
                    )
                end
            else
                a1 = _f_vsplat(Val(W), -ljk)
                acc = _f_rb_rupd(Val(W), acc, a1, colk)
                if PART
                    accp = _f_vfmadd(
                        Val(W), a1, _f_rb_mload(Val(W), _fpadd(colk, NV * W), rem), accp
                    )
                end
            end
        end
        if j < s
            invd = inv(real(_fg(p, j + j * ld)))
            iv = _f_vsplat(Val(W), invd)
            for v in 1:NV
                _f_vstore!(Val(W), _fpadd(colj, (v - 1) * W), _f_vmul(Val(W), acc[v], iv))
            end
            PART && _f_rb_mstore!(_fpadd(colj, NV * W), _f_vmul(Val(W), accp, iv), 0, rem)
        else
            dj = j - s
            q = c * dj  # real lane of the diagonal entry
            vq = q ÷ W
            d = vq < NV ? acc[vq + 1][q % W + 1] : accp[q % W + 1]
            if !(d > zero(R))  # also flags NaN, like the Zig family
                info == 0 && (info = j + 1)
                check && return info
                d = abs(d)
            end
            ljj = sqrt(d)
            iv = _f_vsplat(Val(W), inv(ljj))
            # Lanes of rows > j: from real lane q + c on.
            lo = q + c
            for v in 1:NV
                v0 = (v - 1) * W
                v0 + W <= lo && continue
                sv = _f_vmul(Val(W), acc[v], iv)
                if v0 >= lo
                    _f_vstore!(Val(W), _fpadd(colj, v0), sv)
                else
                    _f_rb_mstore!(_fpadd(colj, v0), sv, lo - v0, W)
                end
            end
            if PART
                v0 = NV * W
                if v0 + rem > lo
                    _f_rb_mstore!(
                        _fpadd(colj, v0), _f_vmul(Val(W), accp, iv), max(0, lo - v0), rem
                    )
                end
            end
            _fs!(p, j + j * ld, _f_to_T(T, ljj))
        end
    end
    return info
end

# Right-looking column-axpy leaf for other element types.
function _f_chol_leaf_axpy!(p::Ptr{T}, ld::Int, w::Int, check::Bool, herm::Bool) where {T}
    info = 0
    R = _real_type(T)
    @inbounds for j in 0:(w - 1)
        colj = _fpadd(p, j * ld)
        d = real(_fg(colj, j))
        if !(d > zero(R))  # also flags NaN, like the Zig family
            info == 0 && (info = j + 1)
            if check
                return info
            end
            d = abs(d)
        end
        ljj = sqrt(d)
        _fs!(colj, j, _f_to_T(T, ljj))
        invd = _f_to_T(T, inv(ljj))
        rem = w - (j + 1)
        if rem > 0
            _f_scale!(_fpadd(colj, j + 1), invd, rem)
            for k in (j + 1):(w - 1)
                lkj = _fg(colj, k)
                iszero(lkj) && continue
                beta = herm ? conj(lkj) : lkj
                colk = _fpadd(p, k * ld)
                _f_axpy!(_fpadd(colk, k), _fpadd(colj, k), -beta, w - k)
            end
        end
    end
    return info
end

# ---------------------------------------------------------------------------
# Tiled multithreaded Cholesky (lower, column-major)
# ---------------------------------------------------------------------------
# The matrix is split into nb x nb tiles and factored as a task graph of
# tile kernels (POTRF on a diagonal tile, TRSM of a tile below it, SYRK/HERK
# and GEMM updates of the trailing tiles), following
#
#   A. Buttari, J. Langou, J. Kurzak, J. Dongarra, "A class of parallel tiled
#   linear algebra algorithms for multicore architectures", Parallel
#   Computing 35(1), 2009 (the tile algorithm of PLASMA, BSD licence), and
#   J. Kurzak, J. Dongarra, "Implementing linear algebra routines on
#   multi-core processors with pipelining and a look ahead", PARA 2006,
#   LNCS 4699 (static schedule with a look ahead).
#
# Tasks are listed in a topological order that puts the factorization of the
# next block column (its POTRF and TRSMs) right after the updates it depends
# on, ahead of the rest of the current trailing update (look ahead of depth
# one). Workers claim tasks in list order from a shared counter and spin
# until the task's inputs are ready, so the earliest unfinished task can
# always run and the schedule cannot deadlock, whichever workers (or just
# the caller) run. Every tile receives its updates in step order, each from
# one serial kernel, so the factor does not depend on the thread count or on
# which worker ran a task.
#
# Tile state `st[i, j]` (0-based tiles, i >= j) counts the step-k updates
# applied to tile (i, j) (k = 0 .. j-1); it becomes j + 1 once the tile is
# final (POTRF for i == j, TRSM below the diagonal).

const _F_TCHOL_POTRF = 0
const _F_TCHOL_TRSM = 1
const _F_TCHOL_SYRK = 2
const _F_TCHOL_GEMM = 3

@inline _f_tchol_task(kind::Int, i::Int, j::Int, k::Int) =
    kind | (i << 2) | (j << 22) | (k << 42)

function _f_tchol_tasks(p::Int)
    tasks = Int[]
    upd_col!(k, j) = begin
        push!(tasks, _f_tchol_task(_F_TCHOL_SYRK, j, j, k))
        for i in (j + 1):(p - 1)
            push!(tasks, _f_tchol_task(_F_TCHOL_GEMM, i, j, k))
        end
    end
    fact_col!(k) = begin
        push!(tasks, _f_tchol_task(_F_TCHOL_POTRF, k, k, k))
        for i in (k + 1):(p - 1)
            push!(tasks, _f_tchol_task(_F_TCHOL_TRSM, i, k, k))
        end
    end
    fact_col!(0)
    for k in 0:(p - 2)
        upd_col!(k, k + 1)
        fact_col!(k + 1)
        for j in (k + 2):(p - 1)
            upd_col!(k, j)
        end
    end
    return tasks
end

@inline _f_atomic_load(p::Ptr{Int}) = Core.Intrinsics.atomic_pointerref(p, :acquire)
@inline _f_atomic_store!(p::Ptr{Int}, v::Int) =
    (Core.Intrinsics.atomic_pointerset(p, v, :release); nothing)
@inline _f_atomic_fetch_add!(p::Ptr{Int}, v::Int) =
    Core.Intrinsics.atomic_pointermodify(p, +, v, :sequentially_consistent)[1]

# Serial tile kernels on a column-major buffer, through the pointer-level
# BLAS-3 cores with explicit packing buffers (`ap`, `bp` holding `bcols`
# packed columns), so several run concurrently on disjoint buffers. The
# operand flags are those the layout wrappers (`_lgemm!`, `_lrankk!`,
# `_ltri!`) derive for column-major operands: the row-major cores see the
# transposed matrices.

# C (m x w) -= A (m x k) * B (w x k)^H.
@inline function _f_tile_gemm!(
    ::Type{T}, c::Ptr{T}, a::Ptr{T}, b::Ptr{T}, ld::Int, m, w, k, ap, bp, bcols
) where {T}
    JuliaBlas3._gemm_update!(
        T,
        c,
        ld,
        b,
        ld,
        true,
        T <: Complex,
        a,
        ld,
        false,
        false,
        w,
        m,
        k,
        -one(T),
        ap,
        bp,
        1,
        bcols,
    )
    return nothing
end

# Lower triangle of C (w x w) -= A (w x k) * A^H (HERK for complex).
@inline function _f_tile_syrk!(
    ::Type{T}, c::Ptr{T}, a::Ptr{T}, ld::Int, w, k, ap, bp
) where {T}
    herm = T <: Complex
    ctx = JuliaBlas3._GemmCtx{T}(
        c,
        ld,
        a,
        ld,
        true,
        herm,
        false,
        false,
        a,
        ld,
        false,
        false,
        false,
        false,
        w,
        w,
        k,
        -one(T),
        2,
        true,
        ap,
        bp,
    )
    JuliaBlas3._gemm_packed_core!(ctx, 1)
    herm && JuliaBlas3._project_hermitian_diag!(T, c, ld, w)
    return nothing
end

# X (m x w) := X * L^{-H} with L (w x w) lower. Tile solves on the diagonal
# panels prefer a smaller blocked step than the general recursive TRSM.
@inline function _f_tile_trsm_nb(::Type{T}, w::Int) where {T}
    w >= 96 && return T === ComplexF32 ? 24 : 32
    w >= 64 && return 32
    return JuliaBlas3.NB_TRSM
end

@inline function _f_tile_trsm!(
    ::Type{T}, l::Ptr{T}, x::Ptr{T}, ld::Int, m, w, ap, bp, bcols
) where {T}
    JuliaBlas3._trsm_left_blocked!(
        T,
        l,
        ld,
        x,
        ld,
        w,
        m,
        true,
        T <: Complex,
        false,
        false,
        ap,
        bp,
        bcols,
        1,
        _f_tile_trsm_nb(T, w),
    )
    return nothing
end

# Cholesky of a diagonal tile (recursive, as `_jl_chol_rec!`); returns the
# first failed pivot (tile-local, 1-based) or 0. Failed pivots continue with
# |d| like the leaf kernel.
function _f_tile_potrf!(::Type{T}, p::Ptr{T}, ld::Int, n::Int, ap, bp, bcols) where {T}
    herm = T <: Complex
    if n <= _f_chol_leaf_fast(T)
        return _f_chol_leaf!(p, ld, n, false, herm)
    end
    h = n >> 1
    info = _f_tile_potrf!(T, p, ld, h, ap, bp, bcols)
    a21 = _fpadd(p, h)
    _f_tile_trsm!(T, p, a21, ld, n - h, h, ap, bp, bcols)
    a22 = _fpadd(p, h + h * ld)
    _f_tile_syrk!(T, a22, a21, ld, n - h, h, ap, bp)
    i2 = _f_tile_potrf!(T, a22, ld, n - h, ap, bp, bcols)
    return info != 0 ? info : (i2 != 0 ? h + i2 : 0)
end

# Spins until `st[idx] >= want` (or an abort), with GC safepoints and
# occasional yields (a spawned fallback share may share a thread).
@inline function _f_tchol_wait(stp::Ptr{Int}, idx::Int, want::Int, abortp::Ptr{Int})
    spins = 0
    while _f_atomic_load(_fpadd(stp, idx)) < want
        _f_atomic_load(abortp) != 0 && return false
        ccall(:jl_cpu_pause, Cvoid, ())
        spins += 1
        if spins & 255 == 0
            GC.safepoint()
            spins & 65535 == 0 && yield()
        end
    end
    return true
end

function _f_tchol_worker!(
    ::Type{T},
    t::Int,
    base::Ptr{T},
    ld::Int,
    n::Int,
    nb::Int,
    p::Int,
    tasks::Vector{Int},
    state::Vector{Int},
    ws,
    bcols::Int,
) where {T}
    ap = _fpadd(pointer(ws.a), t * ws.a_per_thread)
    bp = _fpadd(pointer(ws.b), t * JuliaBlas3._kcp(T) * bcols)
    # state layout: [next task, abort flag, first failed pivot (or typemax), st...]
    sp = pointer(state)
    nextp = sp
    abortp = _fpadd(sp, 1)
    infop = _fpadd(sp, 2)
    stp = _fpadd(sp, 3)
    ntask = length(tasks)
    tile(i, j) = _fpadd(base, i * nb + j * nb * ld)
    tw(i) = min(nb, n - i * nb)
    try
        while true
            q = _f_atomic_fetch_add!(nextp, 1)
            q >= ntask && break
            code = @inbounds tasks[q + 1]
            kind = code & 3
            i = (code >> 2) & 0xfffff
            j = (code >> 22) & 0xfffff
            k = code >> 42
            sij = i + j * p
            if kind == _F_TCHOL_GEMM
                (
                    _f_tchol_wait(stp, sij, k, abortp) &&
                    _f_tchol_wait(stp, i + k * p, k + 1, abortp) &&
                    _f_tchol_wait(stp, j + k * p, k + 1, abortp)
                ) || break
                _f_tile_gemm!(
                    T,
                    tile(i, j),
                    tile(i, k),
                    tile(j, k),
                    ld,
                    tw(i),
                    tw(j),
                    nb,
                    ap,
                    bp,
                    bcols,
                )
            elseif kind == _F_TCHOL_SYRK
                (
                    _f_tchol_wait(stp, sij, k, abortp) &&
                    _f_tchol_wait(stp, j + k * p, k + 1, abortp)
                ) || break
                _f_tile_syrk!(T, tile(j, j), tile(j, k), ld, tw(j), nb, ap, bp)
            elseif kind == _F_TCHOL_POTRF
                _f_tchol_wait(stp, sij, k, abortp) || break
                info = _f_tile_potrf!(T, tile(k, k), ld, tw(k), ap, bp, bcols)
                if info != 0
                    g = k * nb + info
                    while true
                        cur = _f_atomic_load(infop)
                        g >= cur && break
                        Core.Intrinsics.atomic_pointerreplace(
                            infop,
                            cur,
                            g,
                            :sequentially_consistent,
                            :sequentially_consistent,
                        )[2] && break
                    end
                end
            else # TRSM
                (
                    _f_tchol_wait(stp, sij, k, abortp) &&
                    _f_tchol_wait(stp, k + k * p, k + 1, abortp)
                ) || break
                _f_tile_trsm!(T, tile(k, k), tile(i, k), ld, tw(i), nb, ap, bp, bcols)
            end
            _f_atomic_store!(_fpadd(stp, sij), k + 1)
        end
    catch
        _f_atomic_store!(abortp, 1)
        rethrow()
    end
    return nothing
end

# Tile size of the tiled Cholesky. The serial chain POTRF -> TRSM -> SYRK
# of consecutive block columns bounds the schedule, so smaller matrices
# take smaller tiles (more steps in flight); larger tiles run the tile
# kernels closer to the GEMM rate. Measured on 4 threads (AVX-512 laptop).
@inline _f_tchol_nb(::Type{T}, n::Int, nw::Int) where {T} = n < 768 ? 64 : 96

# Whether the tiled path runs for an n x n factorization on `nt` threads.
# From n = 1536 the top-level TRSM/SYRK of the recursive algorithm already
# run at nearly the threaded GEMM rate, and the tiled schedule gave no gain.
# Float32 tiles also win serially on the 512..1024 sizes.
@inline _f_tchol_use(::Type{T}, n::Int, nt::Int) where {T} =
    (nt > 1 || (T === Float32 && nt == 1)) && 512 <= n < 1536

# Lower Cholesky of the n x n column-major buffer at `base` (leading dimension
# ld) with `nw` workers; returns the first failed pivot (1-based) or 0.
function _f_cholesky_tiled!(::Type{T}, base::Ptr{T}, ld::Int, n::Int, nw::Int, ws) where {T}
    nb = _f_tchol_nb(T, n, nw)
    p = cld(n, nb)
    tasks = _f_tchol_tasks(p)
    state = zeros(Int, 3 + p * p)
    state[3] = typemax(Int)
    # Per-worker packed-B slots of the shared B buffer (multiples of the
    # update panel width, as `_tri_threaded!`).
    KCPT = JuliaBlas3._kcp(T)
    NRv = JuliaBlas3._upd_nr(T)
    bcols = ((length(ws.b) ÷ nw) ÷ KCPT ÷ NRv) * NRv
    bcols >= JuliaBlas3._align_up(nb, NRv) ||
        throw(ArgumentError("workspace too small for the tiled Cholesky"))
    GC.@preserve ws tasks state begin
        JuliaBlas3._run_parallel_workers(
            nw, t -> _f_tchol_worker!(T, t, base, ld, n, nb, p, tasks, state, ws, bcols)
        )
    end
    return state[3] == typemax(Int) ? 0 : state[3]
end

# ---------------------------------------------------------------------------
# LU recursive panel and row interchanges
# ---------------------------------------------------------------------------

function _f_laswp_cols_range!(
    p::Ptr{T}, ld::Int, ipiv::Vector{Int}, c1::Int, c2::Int, k1::Int, k2::Int
) where {T}
    c1 > c2 && return nothing
    @inbounds begin
        c = c1
        if T === Float64 || T === Float32 || T === ComplexF64 || T === ComplexF32
            while c + 7 <= c2
                col0 = _fpadd(p, (c - 1) * ld)
                col1 = _fpadd(p, c * ld)
                col2 = _fpadd(p, (c + 1) * ld)
                col3 = _fpadd(p, (c + 2) * ld)
                col4 = _fpadd(p, (c + 3) * ld)
                col5 = _fpadd(p, (c + 4) * ld)
                col6 = _fpadd(p, (c + 5) * ld)
                col7 = _fpadd(p, (c + 6) * ld)
                for i in k1:k2
                    q = ipiv[i]
                    if q != i
                        a1 = i - 1
                        b1 = q - 1
                        t0 = unsafe_load(col0, a1 + 1)
                        s0 = unsafe_load(col0, b1 + 1)
                        t1 = unsafe_load(col1, a1 + 1)
                        s1 = unsafe_load(col1, b1 + 1)
                        t2 = unsafe_load(col2, a1 + 1)
                        s2 = unsafe_load(col2, b1 + 1)
                        t3 = unsafe_load(col3, a1 + 1)
                        s3 = unsafe_load(col3, b1 + 1)
                        t4 = unsafe_load(col4, a1 + 1)
                        s4 = unsafe_load(col4, b1 + 1)
                        t5 = unsafe_load(col5, a1 + 1)
                        s5 = unsafe_load(col5, b1 + 1)
                        t6 = unsafe_load(col6, a1 + 1)
                        s6 = unsafe_load(col6, b1 + 1)
                        t7 = unsafe_load(col7, a1 + 1)
                        s7 = unsafe_load(col7, b1 + 1)
                        unsafe_store!(col0, s0, a1 + 1)
                        unsafe_store!(col0, t0, b1 + 1)
                        unsafe_store!(col1, s1, a1 + 1)
                        unsafe_store!(col1, t1, b1 + 1)
                        unsafe_store!(col2, s2, a1 + 1)
                        unsafe_store!(col2, t2, b1 + 1)
                        unsafe_store!(col3, s3, a1 + 1)
                        unsafe_store!(col3, t3, b1 + 1)
                        unsafe_store!(col4, s4, a1 + 1)
                        unsafe_store!(col4, t4, b1 + 1)
                        unsafe_store!(col5, s5, a1 + 1)
                        unsafe_store!(col5, t5, b1 + 1)
                        unsafe_store!(col6, s6, a1 + 1)
                        unsafe_store!(col6, t6, b1 + 1)
                        unsafe_store!(col7, s7, a1 + 1)
                        unsafe_store!(col7, t7, b1 + 1)
                    end
                end
                c += 8
            end
            while c + 3 <= c2
                col0 = _fpadd(p, (c - 1) * ld)
                col1 = _fpadd(p, c * ld)
                col2 = _fpadd(p, (c + 1) * ld)
                col3 = _fpadd(p, (c + 2) * ld)
                for i in k1:k2
                    q = ipiv[i]
                    if q != i
                        a1 = i - 1
                        b1 = q - 1
                        t0 = unsafe_load(col0, a1 + 1)
                        s0 = unsafe_load(col0, b1 + 1)
                        t1 = unsafe_load(col1, a1 + 1)
                        s1 = unsafe_load(col1, b1 + 1)
                        t2 = unsafe_load(col2, a1 + 1)
                        s2 = unsafe_load(col2, b1 + 1)
                        t3 = unsafe_load(col3, a1 + 1)
                        s3 = unsafe_load(col3, b1 + 1)
                        unsafe_store!(col0, s0, a1 + 1)
                        unsafe_store!(col0, t0, b1 + 1)
                        unsafe_store!(col1, s1, a1 + 1)
                        unsafe_store!(col1, t1, b1 + 1)
                        unsafe_store!(col2, s2, a1 + 1)
                        unsafe_store!(col2, t2, b1 + 1)
                        unsafe_store!(col3, s3, a1 + 1)
                        unsafe_store!(col3, t3, b1 + 1)
                    end
                end
                c += 4
            end
        end
        while c <= c2
            col = _fpadd(p, (c - 1) * ld)
            for i in k1:k2
                q = ipiv[i]
                if q != i
                    a1 = i - 1
                    b1 = q - 1
                    t = unsafe_load(col, a1 + 1)
                    unsafe_store!(col, unsafe_load(col, b1 + 1), a1 + 1)
                    unsafe_store!(col, t, b1 + 1)
                end
            end
            c += 1
        end
    end
    return nothing
end

const _F_LASWP_THREAD_WORK = 1 << 12

function _f_laswp_cols!(
    p::Ptr{T},
    ld::Int,
    ipiv::Vector{Int},
    c1::Int,
    c2::Int,
    k1::Int,
    k2::Int,
    threads::Integer=1,
) where {T}
    c1 > c2 && return nothing
    ncols = c2 - c1 + 1
    npiv = max(0, k2 - k1 + 1)
    # `threads` was validated against the workspace at the entry point
    # (`_dense_factor_workspace` throws when it exceeds `max_threads`).
    nt = Int(threads)
    # Each (column, pivot) swap touches two elements; only split columns
    # across workers once the serial pass is long enough to pay for a wakeup.
    work = widemul(ncols, npiv)
    if nt > 1 && work >= _F_LASWP_THREAD_WORK && ncols >= 8
        nblk = cld(ncols, 8)
        nw = min(nt, nblk)
        if nw > 1
            JuliaBlas3._run_parallel_workers(
                nw, t -> begin
                    # Worker ranges start on 8-column blocks, so each keeps the
                    # serial kernel's 8-column batches; workers own disjoint
                    # columns and swaps are exact, so the result does not
                    # depend on the thread count.
                    lo = c1 + 8 * div(nblk * t, nw)
                    hi = min(c2, c1 + 8 * div(nblk * (t + 1), nw) - 1)
                    _f_laswp_cols_range!(p, ld, ipiv, lo, hi, k1, k2)
                end
            )
            return nothing
        end
    end
    _f_laswp_cols_range!(p, ld, ipiv, c1, c2, k1, k2)
    return nothing
end

function _f_lu_base!(
    p::Ptr{T},
    ld::Int,
    ipiv::Vector{Int},
    r0::Int,
    c0::Int,
    m::Int,
    n::Int,
    check::Bool,
    info::Ref{Int},
) where {T}
    mn = min(m, n)
    @inbounds for j in 0:(mn - 1)
        gj = c0 + j
        colj = _fpadd(p, (gj - 1) * ld)
        row0 = r0 + j
        last = r0 + m - 1
        if T === Float64
            pvt = if _f_wide()
                _f_lu_pivot_col!(Val(8), colj, row0, last)
            else
                _f_lu_pivot_col!(Val(4), colj, row0, last)
            end
        elseif T === Float32
            pvt = if _f_wide()
                _f_lu_pivot_col!(Val(16), colj, row0, last)
            else
                _f_lu_pivot_col!(Val(8), colj, row0, last)
            end
        else
            pvt = row0
            amax = _f_abs1(_fg(colj, row0 - 1))
            i = row0 + 1
            # Vectorizable block maximum first; only blocks that improve the
            # running maximum are rescanned to recover the first maximal row.
            while i <= last
                i2 = min(i + 15, last)
                bmax = amax
                @simd for ii in i:i2
                    a = _f_abs1(_fg(colj, ii - 1))
                    bmax = ifelse(a > bmax, a, bmax)
                end
                if bmax > amax
                    ii = i
                    while ii <= i2
                        a = _f_abs1(_fg(colj, ii - 1))
                        if a > amax
                            amax = a
                            pvt = ii
                        end
                        ii += 1
                    end
                end
                i = i2 + 1
            end
        end
        ipiv[gj] = pvt
        pv = _fg(colj, pvt - 1)
        if iszero(pv)
            if check
                throw(SingularException(gj))
            end
            # LAPACK getf2: record the zero pivot, leave the column below
            # unscaled, and still run the trailing update so NaNs propagate.
            info[] == 0 && (info[] = gj)
        end
        if pvt != row0
            ra = row0 - 1
            rb = pvt - 1
            c = 0
            while c + 3 < n
                col0 = _fpadd(p, (c0 + c - 1) * ld)
                col1 = _fpadd(p, (c0 + c) * ld)
                col2 = _fpadd(p, (c0 + c + 1) * ld)
                col3 = _fpadd(p, (c0 + c + 2) * ld)
                t0 = unsafe_load(col0, ra + 1)
                s0 = unsafe_load(col0, rb + 1)
                t1 = unsafe_load(col1, ra + 1)
                s1 = unsafe_load(col1, rb + 1)
                t2 = unsafe_load(col2, ra + 1)
                s2 = unsafe_load(col2, rb + 1)
                t3 = unsafe_load(col3, ra + 1)
                s3 = unsafe_load(col3, rb + 1)
                unsafe_store!(col0, s0, ra + 1)
                unsafe_store!(col0, t0, rb + 1)
                unsafe_store!(col1, s1, ra + 1)
                unsafe_store!(col1, t1, rb + 1)
                unsafe_store!(col2, s2, ra + 1)
                unsafe_store!(col2, t2, rb + 1)
                unsafe_store!(col3, s3, ra + 1)
                unsafe_store!(col3, t3, rb + 1)
                c += 4
            end
            while c < n
                colc = _fpadd(p, (c0 + c - 1) * ld)
                ta = unsafe_load(colc, ra + 1)
                unsafe_store!(colc, unsafe_load(colc, rb + 1), ra + 1)
                unsafe_store!(colc, ta, rb + 1)
                c += 1
            end
        end
        len = m - j - 1
        if len > 0
            below = _fpadd(colj, row0)
            iszero(pv) || _f_scale_by_inv!(below, _fg(colj, row0 - 1), len)
            if j + 1 < n
                c = j + 1
                while c + 3 <= n - 1
                    col0 = _fpadd(p, (c0 + c - 1) * ld)
                    col1 = _fpadd(p, (c0 + c) * ld)
                    col2 = _fpadd(p, (c0 + c + 1) * ld)
                    col3 = _fpadd(p, (c0 + c + 2) * ld)
                    u0 = _fg(col0, row0 - 1)
                    u1 = _fg(col1, row0 - 1)
                    u2 = _fg(col2, row0 - 1)
                    u3 = _fg(col3, row0 - 1)
                    if !iszero(u0) && !iszero(u1) && !iszero(u2) && !iszero(u3)
                        _f_axpy4!(
                            _fpadd(col0, row0),
                            _fpadd(col1, row0),
                            _fpadd(col2, row0),
                            _fpadd(col3, row0),
                            below,
                            -u0,
                            -u1,
                            -u2,
                            -u3,
                            len,
                        )
                    else
                        iszero(u0) || _f_axpy!(_fpadd(col0, row0), below, -u0, len)
                        iszero(u1) || _f_axpy!(_fpadd(col1, row0), below, -u1, len)
                        iszero(u2) || _f_axpy!(_fpadd(col2, row0), below, -u2, len)
                        iszero(u3) || _f_axpy!(_fpadd(col3, row0), below, -u3, len)
                    end
                    c += 4
                end
                while c <= n - 1
                    colc = _fpadd(p, (c0 + c - 1) * ld)
                    uk = _fg(colc, row0 - 1)
                    iszero(uk) || _f_axpy!(_fpadd(colc, row0), below, -uk, len)
                    c += 1
                end
            end
        end
    end
    return nothing
end

function _f_lu_rec!(
    F::AbstractMatrix{T},
    p::Ptr{T},
    ld::Int,
    ipiv::Vector{Int},
    r0::Int,
    c0::Int,
    m::Int,
    n::Int,
    cutoff::Int,
    check::Bool,
    info::Ref{Int},
    threads::Integer,
    ws,
) where {T}
    if n <= cutoff
        _f_lu_base!(p, ld, ipiv, r0, c0, m, n, check, info)
        return nothing
    end
    if m < n
        # Wide matrix: factor the left square, apply its interchanges to the
        # remaining columns and solve them against the unit lower factor.
        _f_lu_rec!(F, p, ld, ipiv, r0, c0, m, m, cutoff, check, info, threads, ws)
        _f_laswp_cols!(p, ld, ipiv, c0 + m, c0 + n - 1, c0, c0 + m - 1, threads)
        L11 = view(F, r0:(r0 + m - 1), c0:(c0 + m - 1))
        U12 = view(F, r0:(r0 + m - 1), (c0 + m):(c0 + n - 1))
        trsm!(L11, U12; side=:L, uplo=:L, transa=:N, diag=:U, threads=threads, ws=ws)
        return nothing
    end
    n1 = _f_lu_nsplit(T, n)
    n2 = n - n1
    _f_lu_rec!(F, p, ld, ipiv, r0, c0, m, n1, cutoff, check, info, threads, ws)
    _f_laswp_cols!(p, ld, ipiv, c0 + n1, c0 + n - 1, c0, c0 + n1 - 1, threads)
    L11 = view(F, r0:(r0 + n1 - 1), c0:(c0 + n1 - 1))
    U12 = view(F, r0:(r0 + n1 - 1), (c0 + n1):(c0 + n - 1))
    trsm!(L11, U12; side=:L, uplo=:L, transa=:N, diag=:U, threads=threads, ws=ws)
    if m > n1
        L21 = view(F, (r0 + n1):(r0 + m - 1), c0:(c0 + n1 - 1))
        A22 = view(F, (r0 + n1):(r0 + m - 1), (c0 + n1):(c0 + n - 1))
        gemm!(A22, L21, U12, -one(T), one(T); threads=threads, ws=ws)
    end
    _f_lu_rec!(
        F, p, ld, ipiv, r0 + n1, c0 + n1, m - n1, n2, cutoff, check, info, threads, ws
    )
    _f_laswp_cols!(p, ld, ipiv, c0, c0 + n1 - 1, c0 + n1, c0 + n - 1, threads)
    return nothing
end

# ---------------------------------------------------------------------------
# QR householder reflectors and blocked panel
# ---------------------------------------------------------------------------

# Whether `inv(x)` would overflow (|x| below the smallest normal), so scaling
# must divide instead of multiplying by the reciprocal (LAPACK's sfmin guard).
@inline _f_tiny(ax::R) where {R<:AbstractFloat} = ax < floatmin(R)
@inline _f_tiny(ax) = false

# Component-wise SIMD helpers over contiguous real parts (complex values are
# read as 2*len interleaved reals, which keeps the loops vectorizable on every
# architecture instead of relying on complex-number lowering).
@inline function _f_maxabs_real_parts(p::Ptr{R}, count::Int) where {R}
    scale = zero(R)
    @inbounds @simd for i in 0:(count - 1)
        a = abs(unsafe_load(p, i + 1))
        scale = ifelse(a > scale, a, scale)
    end
    return scale
end

@inline function _f_scaled_sumsq_real_parts(
    p::Ptr{R}, count::Int, scale::R
) where {R<:AbstractFloat}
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

@inline function _f_sum_abs2_real_parts(p::Ptr{R}, count::Int) where {R}
    ss = zero(R)
    @inbounds @simd for i in 0:(count - 1)
        v = unsafe_load(p, i + 1)
        ss += v * v
    end
    return ss
end

# x[0:len-1] ./= d, multiplying by inv(d) unless that would overflow.
@inline function _f_scale_by_inv!(x::Ptr{T}, d::T, len::Int) where {T}
    if _f_tiny(_f_absmax(d))
        @inbounds for i in 0:(len - 1)
            _fs!(x, i, _fg(x, i) / d)
        end
    else
        _f_scale!(x, inv(d), len)
    end
    return nothing
end

# The fast QR kernels below (`_f_householder_col!`, `_f_col_norm`) are only
# called for BLAS float types (`_FastFactorFloat`); generic scalars use
# `_householder_col!`/`_column_norm`.  Complex values are read as interleaved
# real parts so the reductions vectorize.
@inline _f_real_ptr(x::Ptr{T}, len::Int) where {T} =
    reinterpret(Ptr{_real_type(T)}, x), (T <: Complex ? 2 * len : len)

function _f_any_nan(x::Ptr{T}, len::Int) where {T}
    @inbounds for i in 0:(len - 1)
        v = unsafe_load(x, i + 1)
        v != v && return true
    end
    return false
end

function _f_householder_col!(x::Ptr{T}, len::Int) where {T}
    R = _real_type(T)
    xp, cnt = _f_real_ptr(x, len)
    scale = _f_maxabs_real_parts(xp, cnt)
    if iszero(scale)
        # No reflection (tau = 0). NaN never raises `scale`, so a column of
        # zeros and NaNs lands here: report NaN on the diagonal rather than
        # treating it as a zero column.
        _f_any_nan(x, len) && return _f_to_T(T, R(NaN)), zero(T)
        return _fg(x, 0), zero(T)
    end
    # An Inf entry makes the norm NaN (Inf/Inf in the scaled sum), so the
    # reflector and R propagate NaN as LAPACK xLARFG does.
    nrm = scale * sqrt(_f_scaled_sumsq_real_parts(xp, cnt, scale))
    alpha = _fg(x, 0)
    aabs = abs(alpha)
    nrmT = _f_to_T(T, nrm)
    sigma = iszero(aabs) ? -nrmT : -(alpha / aabs) * nrmT
    beta = alpha - sigma
    _fs!(x, 0, one(T))
    vv = one(R)
    if len > 1
        _f_scale_by_inv!(_fpadd(x, 1), beta, len - 1)
        tp, tcnt = _f_real_ptr(_fpadd(x, 1), len - 1)
        vv += _f_sum_abs2_real_parts(tp, tcnt)
    end
    return sigma, _f_to_T(T, 2 / vv)
end

function _f_apply_reflector_cols!(
    base::Ptr{T}, ld::Int, row::Int, len::Int, vcol::Int, c1::Int, c2::Int, tau::T
) where {T}
    (iszero(tau) || c1 > c2 || len <= 0) && return nothing
    v = _fpadd(base, (vcol - 1) * ld + (row - 1))
    roff = row - 1
    fast = T === Float64 || T === Float32
    @inbounds begin
        c = c1
        if fast
            while c + 3 <= c2
                y0 = _fpadd(base, (c - 1) * ld + roff)
                y1 = _fpadd(base, c * ld + roff)
                y2 = _fpadd(base, (c + 1) * ld + roff)
                y3 = _fpadd(base, (c + 2) * ld + roff)
                s0 = zero(T)
                s1 = zero(T)
                s2 = zero(T)
                s3 = zero(T)
                @simd for i in 0:(len - 1)
                    vr = unsafe_load(v, i + 1)
                    s0 = muladd(vr, unsafe_load(y0, i + 1), s0)
                    s1 = muladd(vr, unsafe_load(y1, i + 1), s1)
                    s2 = muladd(vr, unsafe_load(y2, i + 1), s2)
                    s3 = muladd(vr, unsafe_load(y3, i + 1), s3)
                end
                w0 = tau * s0
                w1 = tau * s1
                w2 = tau * s2
                w3 = tau * s3
                _f_axpy4!(y0, y1, y2, y3, v, -w0, -w1, -w2, -w3, len)
                c += 4
            end
            while c <= c2
                y = _fpadd(base, (c - 1) * ld + roff)
                s = zero(T)
                @simd for i in 0:(len - 1)
                    s = muladd(unsafe_load(v, i + 1), unsafe_load(y, i + 1), s)
                end
                w = tau * s
                _f_axpy!(y, v, -w, len)
                c += 1
            end
        else
            while c + 3 <= c2
                y0 = _fpadd(base, (c - 1) * ld + roff)
                y1 = _fpadd(base, c * ld + roff)
                y2 = _fpadd(base, (c + 1) * ld + roff)
                y3 = _fpadd(base, (c + 2) * ld + roff)
                d0, d1, d2, d3 = _f_vdot_conj4(T, v, y0, y1, y2, y3, len)
                w0 = tau * d0
                w1 = tau * d1
                w2 = tau * d2
                w3 = tau * d3
                _f_axpy4!(y0, y1, y2, y3, v, -w0, -w1, -w2, -w3, len)
                c += 4
            end
            while c <= c2
                y = _fpadd(base, (c - 1) * ld + roff)
                w = tau * _f_vdot_conj(v, y, len)
                _f_axpy!(y, v, -w, len)
                c += 1
            end
        end
    end
    return nothing
end

function _f_qr_panel!(
    base::Ptr{T}, ld::Int, row0::Int, col0::Int, mrows::Int, ncols::Int, tau::Vector{T}
) where {T}
    @inbounds begin
        for t in 0:(min(mrows, ncols) - 1)
            row = row0 + t
            col = col0 + t
            len = row0 + mrows - row
            x = _fpadd(base, (col - 1) * ld + (row - 1))
            sigma, tk = _f_householder_col!(x, len)
            tau[col] = tk
            if !iszero(tk) && col < col0 + ncols - 1
                _f_apply_reflector_cols!(
                    base, ld, row, len, col, col + 1, col0 + ncols - 1, tk
                )
            end
            _fs!(x, 0, sigma)
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Column-pivoted QR with downdated squared column norms
# ---------------------------------------------------------------------------

# Scaled 2-norm of a column segment.  The unsquared norm is kept (as in
# LAPACK xGEQP3/xLAQPS): squaring would overflow/underflow far earlier.
function _f_col_norm(
    ::Type{T}, p::Ptr{T}, ld::Int, row::Int, nrows::Int, col::Int
) where {T}
    R = _real_type(T)
    ptr = _fpadd(p, (col - 1) * ld + (row - 1))
    rp, cnt = _f_real_ptr(ptr, nrows)
    scale = _f_maxabs_real_parts(rp, cnt)
    # NaN never raises `scale`: a column of zeros and NaNs has a NaN norm.
    iszero(scale) && return _f_any_nan(ptr, nrows) ? R(NaN) : zero(R)
    # Inf/Inf would make the norm NaN; a NaN entry (which never raises
    # `scale`) still does, as in `_f_householder_col!`.
    isinf(scale) && return _f_any_nan(ptr, nrows) ? R(NaN) : scale
    return scale * sqrt(_f_scaled_sumsq_real_parts(rp, cnt, scale))
end

function _f_swap_real_cols!(a::Ptr{R}, b::Ptr{R}, count::Int) where {R}
    i = 0
    if R === Float64
        if _f_wide()
            @inbounds while i + 8 <= count
                av = JuliaBlas3._v8f64load(_fpadd(a, i))
                bv = JuliaBlas3._v8f64load(_fpadd(b, i))
                JuliaBlas3._v8f64store!(_fpadd(a, i), bv)
                JuliaBlas3._v8f64store!(_fpadd(b, i), av)
                i += 8
            end
        else
            @inbounds while i + 4 <= count
                av = JuliaBlas3._v4load(_fpadd(a, i))
                bv = JuliaBlas3._v4load(_fpadd(b, i))
                JuliaBlas3._v4store!(_fpadd(a, i), bv)
                JuliaBlas3._v4store!(_fpadd(b, i), av)
                i += 4
            end
        end
    elseif R === Float32
        if _f_wide()
            @inbounds while i + 16 <= count
                av = JuliaBlas3._v16f32load(_fpadd(a, i))
                bv = JuliaBlas3._v16f32load(_fpadd(b, i))
                JuliaBlas3._v16f32store!(_fpadd(a, i), bv)
                JuliaBlas3._v16f32store!(_fpadd(b, i), av)
                i += 16
            end
        else
            @inbounds while i + 8 <= count
                av = JuliaBlas3._v8load(_fpadd(a, i))
                bv = JuliaBlas3._v8load(_fpadd(b, i))
                JuliaBlas3._v8store!(_fpadd(a, i), bv)
                JuliaBlas3._v8store!(_fpadd(b, i), av)
                i += 8
            end
        end
    end
    @inbounds while i < count
        ta = unsafe_load(a, i + 1)
        unsafe_store!(a, unsafe_load(b, i + 1), i + 1)
        unsafe_store!(b, ta, i + 1)
        i += 1
    end
    return nothing
end

function _f_swap_cols!(p::Ptr{T}, ld::Int, m::Int, c1::Int, c2::Int) where {T}
    c1 == c2 && return nothing
    a = _fpadd(p, (c1 - 1) * ld)
    b = _fpadd(p, (c2 - 1) * ld)
    if T === Float64 || T === Float32
        _f_swap_real_cols!(a, b, m)
    elseif T === ComplexF64
        _f_swap_real_cols!(
            reinterpret(Ptr{Float64}, a), reinterpret(Ptr{Float64}, b), 2 * m
        )
    elseif T === ComplexF32
        _f_swap_real_cols!(
            reinterpret(Ptr{Float32}, a), reinterpret(Ptr{Float32}, b), 2 * m
        )
    else
        @inbounds for i in 0:(m - 1)
            ta = unsafe_load(a, i + 1)
            unsafe_store!(a, unsafe_load(b, i + 1), i + 1)
            unsafe_store!(b, ta, i + 1)
        end
    end
    return nothing
end

@inline function _f_vdot_conj(v::Ptr{T}, y::Ptr{T}, len::Int) where {T}
    s = zero(T)
    if T === Float64 || T === Float32
        @inbounds @simd for i in 0:(len - 1)
            s = muladd(unsafe_load(v, i + 1), unsafe_load(y, i + 1), s)
        end
    elseif T === ComplexF64 || T === ComplexF32
        @inbounds @simd for i in 0:(len - 1)
            s = muladd(conj(unsafe_load(v, i + 1)), unsafe_load(y, i + 1), s)
        end
    else
        @inbounds for i in 0:(len - 1)
            s = muladd(conj(unsafe_load(v, i + 1)), unsafe_load(y, i + 1), s)
        end
    end
    return s
end

# Eight real columns sharing each load of the reflector vector. Eight
# independent streaming accumulators keep the memory pipeline full (~2x the
# bandwidth of the four-column kernel on AVX2 hosts).
@inline function _f_vdot_conj8_f64(v::Ptr{Float64}, y::Ptr{Float64}, ldy::Int, len::Int)
    if _f_wide()
        z = JuliaBlas3._v8f64splat(0.0)
        r0 = z
        r1 = z
        r2 = z
        r3 = z
        r4 = z
        r5 = z
        r6 = z
        r7 = z
        q = 0
        @inbounds while q + 8 <= len
            xv = JuliaBlas3._v8f64load(_fpadd(v, q))
            yp = _fpadd(y, q)
            r0 = JuliaBlas3._v8f64fmadd(xv, JuliaBlas3._v8f64load(yp), r0)
            yp = _fpadd(yp, ldy)
            r1 = JuliaBlas3._v8f64fmadd(xv, JuliaBlas3._v8f64load(yp), r1)
            yp = _fpadd(yp, ldy)
            r2 = JuliaBlas3._v8f64fmadd(xv, JuliaBlas3._v8f64load(yp), r2)
            yp = _fpadd(yp, ldy)
            r3 = JuliaBlas3._v8f64fmadd(xv, JuliaBlas3._v8f64load(yp), r3)
            yp = _fpadd(yp, ldy)
            r4 = JuliaBlas3._v8f64fmadd(xv, JuliaBlas3._v8f64load(yp), r4)
            yp = _fpadd(yp, ldy)
            r5 = JuliaBlas3._v8f64fmadd(xv, JuliaBlas3._v8f64load(yp), r5)
            yp = _fpadd(yp, ldy)
            r6 = JuliaBlas3._v8f64fmadd(xv, JuliaBlas3._v8f64load(yp), r6)
            yp = _fpadd(yp, ldy)
            r7 = JuliaBlas3._v8f64fmadd(xv, JuliaBlas3._v8f64load(yp), r7)
            q += 8
        end
        s0 = _f_sum8(r0)
        s1 = _f_sum8(r1)
        s2 = _f_sum8(r2)
        s3 = _f_sum8(r3)
        s4 = _f_sum8(r4)
        s5 = _f_sum8(r5)
        s6 = _f_sum8(r6)
        s7 = _f_sum8(r7)
        @inbounds while q < len
            xv = unsafe_load(v, q + 1)
            yp = _fpadd(y, q)
            s0 = muladd(xv, unsafe_load(yp, 1), s0)
            yp = _fpadd(yp, ldy)
            s1 = muladd(xv, unsafe_load(yp, 1), s1)
            yp = _fpadd(yp, ldy)
            s2 = muladd(xv, unsafe_load(yp, 1), s2)
            yp = _fpadd(yp, ldy)
            s3 = muladd(xv, unsafe_load(yp, 1), s3)
            yp = _fpadd(yp, ldy)
            s4 = muladd(xv, unsafe_load(yp, 1), s4)
            yp = _fpadd(yp, ldy)
            s5 = muladd(xv, unsafe_load(yp, 1), s5)
            yp = _fpadd(yp, ldy)
            s6 = muladd(xv, unsafe_load(yp, 1), s6)
            yp = _fpadd(yp, ldy)
            s7 = muladd(xv, unsafe_load(yp, 1), s7)
            q += 1
        end
        return (s0, s1, s2, s3, s4, s5, s6, s7)
    end
    z = JuliaBlas3._v4splat(0.0)
    r0 = z
    r1 = z
    r2 = z
    r3 = z
    r4 = z
    r5 = z
    r6 = z
    r7 = z
    q = 0
    @inbounds while q + 4 <= len
        xv = JuliaBlas3._v4load(_fpadd(v, q))
        yp = _fpadd(y, q)
        r0 = JuliaBlas3._v4fmadd(xv, JuliaBlas3._v4load(yp), r0)
        yp = _fpadd(yp, ldy)
        r1 = JuliaBlas3._v4fmadd(xv, JuliaBlas3._v4load(yp), r1)
        yp = _fpadd(yp, ldy)
        r2 = JuliaBlas3._v4fmadd(xv, JuliaBlas3._v4load(yp), r2)
        yp = _fpadd(yp, ldy)
        r3 = JuliaBlas3._v4fmadd(xv, JuliaBlas3._v4load(yp), r3)
        yp = _fpadd(yp, ldy)
        r4 = JuliaBlas3._v4fmadd(xv, JuliaBlas3._v4load(yp), r4)
        yp = _fpadd(yp, ldy)
        r5 = JuliaBlas3._v4fmadd(xv, JuliaBlas3._v4load(yp), r5)
        yp = _fpadd(yp, ldy)
        r6 = JuliaBlas3._v4fmadd(xv, JuliaBlas3._v4load(yp), r6)
        yp = _fpadd(yp, ldy)
        r7 = JuliaBlas3._v4fmadd(xv, JuliaBlas3._v4load(yp), r7)
        q += 4
    end
    s0 = _f_sum4(r0)
    s1 = _f_sum4(r1)
    s2 = _f_sum4(r2)
    s3 = _f_sum4(r3)
    s4 = _f_sum4(r4)
    s5 = _f_sum4(r5)
    s6 = _f_sum4(r6)
    s7 = _f_sum4(r7)
    @inbounds while q < len
        xv = unsafe_load(v, q + 1)
        yp = _fpadd(y, q)
        s0 = muladd(xv, unsafe_load(yp, 1), s0)
        yp = _fpadd(yp, ldy)
        s1 = muladd(xv, unsafe_load(yp, 1), s1)
        yp = _fpadd(yp, ldy)
        s2 = muladd(xv, unsafe_load(yp, 1), s2)
        yp = _fpadd(yp, ldy)
        s3 = muladd(xv, unsafe_load(yp, 1), s3)
        yp = _fpadd(yp, ldy)
        s4 = muladd(xv, unsafe_load(yp, 1), s4)
        yp = _fpadd(yp, ldy)
        s5 = muladd(xv, unsafe_load(yp, 1), s5)
        yp = _fpadd(yp, ldy)
        s6 = muladd(xv, unsafe_load(yp, 1), s6)
        yp = _fpadd(yp, ldy)
        s7 = muladd(xv, unsafe_load(yp, 1), s7)
        q += 1
    end
    return (s0, s1, s2, s3, s4, s5, s6, s7)
end

@inline function _f_vdot_conj8_f32(v::Ptr{Float32}, y::Ptr{Float32}, ldy::Int, len::Int)
    if _f_wide()
        z = JuliaBlas3._v16f32splat(0.0f0)
        r0 = z
        r1 = z
        r2 = z
        r3 = z
        r4 = z
        r5 = z
        r6 = z
        r7 = z
        q = 0
        @inbounds while q + 16 <= len
            xv = JuliaBlas3._v16f32load(_fpadd(v, q))
            yp = _fpadd(y, q)
            r0 = JuliaBlas3._v16f32fmadd(xv, JuliaBlas3._v16f32load(yp), r0)
            yp = _fpadd(yp, ldy)
            r1 = JuliaBlas3._v16f32fmadd(xv, JuliaBlas3._v16f32load(yp), r1)
            yp = _fpadd(yp, ldy)
            r2 = JuliaBlas3._v16f32fmadd(xv, JuliaBlas3._v16f32load(yp), r2)
            yp = _fpadd(yp, ldy)
            r3 = JuliaBlas3._v16f32fmadd(xv, JuliaBlas3._v16f32load(yp), r3)
            yp = _fpadd(yp, ldy)
            r4 = JuliaBlas3._v16f32fmadd(xv, JuliaBlas3._v16f32load(yp), r4)
            yp = _fpadd(yp, ldy)
            r5 = JuliaBlas3._v16f32fmadd(xv, JuliaBlas3._v16f32load(yp), r5)
            yp = _fpadd(yp, ldy)
            r6 = JuliaBlas3._v16f32fmadd(xv, JuliaBlas3._v16f32load(yp), r6)
            yp = _fpadd(yp, ldy)
            r7 = JuliaBlas3._v16f32fmadd(xv, JuliaBlas3._v16f32load(yp), r7)
            q += 16
        end
        s0 = _f_sum16(r0)
        s1 = _f_sum16(r1)
        s2 = _f_sum16(r2)
        s3 = _f_sum16(r3)
        s4 = _f_sum16(r4)
        s5 = _f_sum16(r5)
        s6 = _f_sum16(r6)
        s7 = _f_sum16(r7)
        @inbounds while q < len
            xv = unsafe_load(v, q + 1)
            yp = _fpadd(y, q)
            s0 = muladd(xv, unsafe_load(yp, 1), s0)
            yp = _fpadd(yp, ldy)
            s1 = muladd(xv, unsafe_load(yp, 1), s1)
            yp = _fpadd(yp, ldy)
            s2 = muladd(xv, unsafe_load(yp, 1), s2)
            yp = _fpadd(yp, ldy)
            s3 = muladd(xv, unsafe_load(yp, 1), s3)
            yp = _fpadd(yp, ldy)
            s4 = muladd(xv, unsafe_load(yp, 1), s4)
            yp = _fpadd(yp, ldy)
            s5 = muladd(xv, unsafe_load(yp, 1), s5)
            yp = _fpadd(yp, ldy)
            s6 = muladd(xv, unsafe_load(yp, 1), s6)
            yp = _fpadd(yp, ldy)
            s7 = muladd(xv, unsafe_load(yp, 1), s7)
            q += 1
        end
        return (s0, s1, s2, s3, s4, s5, s6, s7)
    end
    z = JuliaBlas3._v8splat(0.0f0)
    r0 = z
    r1 = z
    r2 = z
    r3 = z
    r4 = z
    r5 = z
    r6 = z
    r7 = z
    q = 0
    @inbounds while q + 8 <= len
        xv = JuliaBlas3._v8load(_fpadd(v, q))
        yp = _fpadd(y, q)
        r0 = JuliaBlas3._v8fmadd(xv, JuliaBlas3._v8load(yp), r0)
        yp = _fpadd(yp, ldy)
        r1 = JuliaBlas3._v8fmadd(xv, JuliaBlas3._v8load(yp), r1)
        yp = _fpadd(yp, ldy)
        r2 = JuliaBlas3._v8fmadd(xv, JuliaBlas3._v8load(yp), r2)
        yp = _fpadd(yp, ldy)
        r3 = JuliaBlas3._v8fmadd(xv, JuliaBlas3._v8load(yp), r3)
        yp = _fpadd(yp, ldy)
        r4 = JuliaBlas3._v8fmadd(xv, JuliaBlas3._v8load(yp), r4)
        yp = _fpadd(yp, ldy)
        r5 = JuliaBlas3._v8fmadd(xv, JuliaBlas3._v8load(yp), r5)
        yp = _fpadd(yp, ldy)
        r6 = JuliaBlas3._v8fmadd(xv, JuliaBlas3._v8load(yp), r6)
        yp = _fpadd(yp, ldy)
        r7 = JuliaBlas3._v8fmadd(xv, JuliaBlas3._v8load(yp), r7)
        q += 8
    end
    s0 = _f_sum8(r0)
    s1 = _f_sum8(r1)
    s2 = _f_sum8(r2)
    s3 = _f_sum8(r3)
    s4 = _f_sum8(r4)
    s5 = _f_sum8(r5)
    s6 = _f_sum8(r6)
    s7 = _f_sum8(r7)
    @inbounds while q < len
        xv = unsafe_load(v, q + 1)
        yp = _fpadd(y, q)
        s0 = muladd(xv, unsafe_load(yp, 1), s0)
        yp = _fpadd(yp, ldy)
        s1 = muladd(xv, unsafe_load(yp, 1), s1)
        yp = _fpadd(yp, ldy)
        s2 = muladd(xv, unsafe_load(yp, 1), s2)
        yp = _fpadd(yp, ldy)
        s3 = muladd(xv, unsafe_load(yp, 1), s3)
        yp = _fpadd(yp, ldy)
        s4 = muladd(xv, unsafe_load(yp, 1), s4)
        yp = _fpadd(yp, ldy)
        s5 = muladd(xv, unsafe_load(yp, 1), s5)
        yp = _fpadd(yp, ldy)
        s6 = muladd(xv, unsafe_load(yp, 1), s6)
        yp = _fpadd(yp, ldy)
        s7 = muladd(xv, unsafe_load(yp, 1), s7)
        q += 1
    end
    return (s0, s1, s2, s3, s4, s5, s6, s7)
end

# Columns li0:(li1-1) of one panel projection column
#   F(li, k) = tau * v^H * A(g:m, offset + li)
# Each column is independent, so a column range can run on a worker and the
# result is independent of the thread partition.
@inline function _f_qr_fcol_range!(
    ::Type{T},
    base::Ptr{T},
    ld::Int,
    offset::Int,
    g::Int,
    li0::Int,
    li1::Int,
    fcol::Ptr{T},
    x::Ptr{T},
    len::Int,
    tk::T,
) where {T}
    li = li0
    if !iszero(tk)
        if T === Float64
            while li + 7 < li1
                y = _fpadd(base, g + (offset + li) * ld)
                d = _f_vdot_conj8_f64(x, y, ld, len)
                _fs!(fcol, li, tk * d[1])
                _fs!(fcol, li + 1, tk * d[2])
                _fs!(fcol, li + 2, tk * d[3])
                _fs!(fcol, li + 3, tk * d[4])
                _fs!(fcol, li + 4, tk * d[5])
                _fs!(fcol, li + 5, tk * d[6])
                _fs!(fcol, li + 6, tk * d[7])
                _fs!(fcol, li + 7, tk * d[8])
                li += 8
            end
        elseif T === Float32
            while li + 7 < li1
                y = _fpadd(base, g + (offset + li) * ld)
                d = _f_vdot_conj8_f32(x, y, ld, len)
                _fs!(fcol, li, tk * d[1])
                _fs!(fcol, li + 1, tk * d[2])
                _fs!(fcol, li + 2, tk * d[3])
                _fs!(fcol, li + 3, tk * d[4])
                _fs!(fcol, li + 4, tk * d[5])
                _fs!(fcol, li + 5, tk * d[6])
                _fs!(fcol, li + 6, tk * d[7])
                _fs!(fcol, li + 7, tk * d[8])
                li += 8
            end
        end
        while li + 3 < li1
            cg = offset + li
            y0 = _fpadd(base, g + cg * ld)
            y1 = _fpadd(base, g + (cg + 1) * ld)
            y2 = _fpadd(base, g + (cg + 2) * ld)
            y3 = _fpadd(base, g + (cg + 3) * ld)
            d0, d1, d2, d3 = _f_vdot_conj4(T, x, y0, y1, y2, y3, len)
            _fs!(fcol, li, tk * d0)
            _fs!(fcol, li + 1, tk * d1)
            _fs!(fcol, li + 2, tk * d2)
            _fs!(fcol, li + 3, tk * d3)
            li += 4
        end
        while li < li1
            cg = offset + li
            y = _fpadd(base, g + cg * ld)
            _fs!(fcol, li, tk * _f_vdot_conj(x, y, len))
            li += 1
        end
    else
        while li < li1
            _fs!(fcol, li, zero(T))
            li += 1
        end
    end
    return nothing
end

# Each reflector column is its own parallel region (the next pivot depends on
# the norms this column updates, so columns cannot share one region). Below
# about 2^16 multiply-adds a column is cheaper than the wake/join: at 2^15,
# n = 256 pivoted QR with 4 threads ran ~12% slower than at 2^16 on both the
# pinned pool and the `Threads.@spawn` fallback (i5-1135G7); larger n unchanged.
const _F_QR_THREAD_WORK = 1 << 16

function _f_qr_fcol_compute!(
    ::Type{T},
    base::Ptr{T},
    ld::Int,
    offset::Int,
    g::Int,
    N::Int,
    k::Int,
    fcol::Ptr{T},
    x::Ptr{T},
    len::Int,
    tk::T,
    threads::Integer,
) where {T}
    li0 = k + 1
    nf = N - li0
    nf > 0 || return nothing
    # `threads` was validated against the workspace at the entry point
    # (`_dense_factor_workspace` throws when it exceeds `max_threads`).
    nt = Int(threads)
    work = widemul(len, nf)
    if nt > 1 && work >= _F_QR_THREAD_WORK && nf >= 8
        # Split whole dot-block column ranges; the last worker gets the tail,
        # so every column uses the same kernel as a serial run (bitwise
        # identical across thread counts).
        bw = (T === Float64 || T === Float32) ? 8 : 4
        blocks = cld(nf, bw)
        nw = min(nt, blocks)
        let li0 = li0, blocks = blocks, nw = nw, bw = bw
            JuliaBlas3._run_parallel_workers(
                nw,
                t -> begin
                    b0 = div(blocks * t, nw)
                    b1 = div(blocks * (t + 1), nw)
                    l0 = li0 + bw * b0
                    l1 = min(N, li0 + bw * b1)
                    l0 < l1 && _f_qr_fcol_range!(
                        T, base, ld, offset, g, l0, l1, fcol, x, len, tk
                    )
                end,
            )
        end
    else
        _f_qr_fcol_range!(T, base, ld, offset, g, li0, N, fcol, x, len, tk)
    end
    return nothing
end

function _f_qr_pivoted_blocked!(
    F::AbstractMatrix{T}, tau::Vector{T}, perm::Vector{Int}, threads::Integer, ws=nothing
) where {T}
    m, n = size(F)
    kdim = min(m, n)
    R = _real_type(T)
    base = pointer(F)
    ld = F isa AbstractLayoutMatrix ? F.ld : stride(F, 2)
    nbmax = min(
        n,
        if T === Float64
            16
        elseif T === Float32
            16
        else
            16
        end,
    )
    nbmax = max(nbmax, 1)
    Fmat = _factor_alloc_like(F, T, n, nbmax)
    fbase = pointer(Fmat)
    ldF = Fmat isa AbstractLayoutMatrix ? Fmat.ld : stride(Fmat, 2)
    norms = Vector{R}(undef, n)
    orig2 = Vector{R}(undef, n)
    lost_link = zeros(Int, n)
    auxv = Vector{T}(undef, nbmax)
    rowvals = Vector{T}(undef, nbmax + 1)
    rowacc = Vector{T}(undef, n)
    tol = sqrt(eps(R))
    @inbounds for c in 1:n
        v = _f_col_norm(T, base, ld, 1, m, c)
        norms[c] = v
        orig2[c] = v * v
        perm[c] = c
    end
    GC.@preserve F Fmat norms orig2 lost_link auxv rowvals rowacc begin
        offset = 0
        while offset < kdim
            N = n - offset
            lost_head = 0
            k = 0
            while k < nbmax && lost_head == 0 && offset + k < kdim
                g = offset + k
                # pivot search among local columns k..N-1
                best = k
                bn = norms[offset + k + 1]
                # A NaN norm never wins a comparison: seed below every real
                # norm so a NaN column in slot k does not keep the pivot.
                isnan(bn) && (bn = R(-Inf))
                @inbounds for li in (k + 1):(N - 1)
                    ci = offset + li + 1
                    if norms[ci] > bn
                        bn = norms[ci]
                        best = li
                    end
                end
                if best != k
                    _f_swap_cols!(base, ld, m, offset + k + 1, offset + best + 1)
                    c1 = offset + k + 1
                    c2 = offset + best + 1
                    perm[c1], perm[c2] = perm[c2], perm[c1]
                    norms[c1], norms[c2] = norms[c2], norms[c1]
                    orig2[c1], orig2[c2] = orig2[c2], orig2[c1]
                    for jj in 0:(k - 1)
                        pa = _fpadd(fbase, jj * ldF)
                        v1 = _fg(pa, best)
                        v2 = _fg(pa, k)
                        _fs!(pa, best, v2)
                        _fs!(pa, k, v1)
                    end
                end
                g = offset + k
                len = m - g
                # apply previous panel reflectors to current column rows g:m
                if k > 0
                    y = _fpadd(base, g + g * ld)
                    j = 0
                    while j + 4 <= k
                        c0 = -_fg(fbase, j * ldF + k)
                        c1 = -_fg(fbase, (j + 1) * ldF + k)
                        c2 = -_fg(fbase, (j + 2) * ldF + k)
                        c3 = -_fg(fbase, (j + 3) * ldF + k)
                        _f_axpy4src!(
                            y,
                            _fpadd(base, g + (offset + j) * ld),
                            _fpadd(base, g + (offset + j + 1) * ld),
                            _fpadd(base, g + (offset + j + 2) * ld),
                            _fpadd(base, g + (offset + j + 3) * ld),
                            c0,
                            c1,
                            c2,
                            c3,
                            len,
                        )
                        j += 4
                    end
                    while j < k
                        c = -_fg(fbase, j * ldF + k)
                        if !iszero(c)
                            _f_axpy!(y, _fpadd(base, g + (offset + j) * ld), c, len)
                        end
                        j += 1
                    end
                end
                # generate the panel Householder reflector
                x = _fpadd(base, g + g * ld)
                sigma, tk = _f_householder_col!(x, len)
                tau[g + 1] = tk
                _fs!(x, 0, one(T))
                fcol = _fpadd(fbase, k * ldF)
                # F(k+1:N,k) = tau * v^H * A(g:m, g+1:n)
                _f_qr_fcol_compute!(T, base, ld, offset, g, N, k, fcol, x, len, tk, threads)
                for li in 0:k
                    _fs!(fcol, li, zero(T))
                end
                # incremental update of column k of F
                if k > 0
                    if iszero(tk)
                        for j in 0:(k - 1)
                            auxv[j + 1] = zero(T)
                        end
                    else
                        j = 0
                        while j + 3 <= k - 1
                            cg = offset + j
                            a0 = _fpadd(base, g + cg * ld)
                            a1 = _fpadd(base, g + (cg + 1) * ld)
                            a2 = _fpadd(base, g + (cg + 2) * ld)
                            a3 = _fpadd(base, g + (cg + 3) * ld)
                            d0, d1, d2, d3 = _f_vdot_conj4(T, x, a0, a1, a2, a3, len)
                            auxv[j + 1] = -tk * d0
                            auxv[j + 2] = -tk * d1
                            auxv[j + 3] = -tk * d2
                            auxv[j + 4] = -tk * d3
                            j += 4
                        end
                        while j < k
                            a = _fpadd(base, g + (offset + j) * ld)
                            auxv[j + 1] = -tk * _f_vdot_conj(x, a, len)
                            j += 1
                        end
                    end
                    for j in 0:(k - 1)
                        c = auxv[j + 1]
                        if !iszero(c)
                            _f_axpy!(fcol, _fpadd(fbase, j * ldF), c, N)
                        end
                    end
                end
                # Update the current row of A: gather the row segment once,
                # then apply the strided F columns as contiguous axpys.
                for j in 0:k
                    rowvals[j + 1] = _fg(_fpadd(base, (offset + j) * ld), g)
                end
                lenr = N - k - 1
                if lenr > 0
                    @inbounds for li in (k + 1):(N - 1)
                        cg = offset + li
                        rowacc[li - k] = _fg(_fpadd(base, g + cg * ld), 0)
                    end
                    rp = pointer(rowacc)
                    j = 0
                    while j + 3 <= k
                        c0 = rowvals[j + 1]
                        c1 = rowvals[j + 2]
                        c2 = rowvals[j + 3]
                        c3 = rowvals[j + 4]
                        if !(iszero(c0) && iszero(c1) && iszero(c2) && iszero(c3))
                            x0 = _fpadd(fbase, j * ldF + k + 1)
                            x1 = _fpadd(fbase, (j + 1) * ldF + k + 1)
                            x2 = _fpadd(fbase, (j + 2) * ldF + k + 1)
                            x3 = _fpadd(fbase, (j + 3) * ldF + k + 1)
                            _f_axpy4src!(rp, x0, x1, x2, x3, -c0, -c1, -c2, -c3, lenr)
                        end
                        j += 4
                    end
                    while j <= k
                        c = rowvals[j + 1]
                        if !iszero(c)
                            _f_axpy!(rp, _fpadd(fbase, j * ldF + k + 1), -c, lenr)
                        end
                        j += 1
                    end
                    @inbounds for li in (k + 1):(N - 1)
                        cg = offset + li
                        aptr = _fpadd(base, g + cg * ld)
                        acc = unsafe_load(rp, li - k)
                        _fs!(aptr, 0, acc)
                        ci = cg + 1
                        if !iszero(norms[ci])
                            # LAPACK xLAQPS downdate on unsquared norms: the
                            # column is "lost" (recomputed) once cancellation
                            # leaves less than sqrt(eps) of its last computed
                            # norm squared.
                            vn1 = norms[ci]
                            r = abs(acc) / vn1
                            temp = max(zero(R), (one(R) + r) * (one(R) - r))
                            if temp * (vn1 * vn1) <= tol * orig2[ci]
                                lost_link[ci] = lost_head
                                lost_head = ci
                            else
                                norms[ci] = vn1 * sqrt(temp)
                            end
                        end
                    end
                end
                _fs!(x, 0, sigma)
                k += 1
            end
            kb = k
            kend = offset + kb
            if kb > 0 && kend < m && kend < n
                C = view(F, (kend + 1):m, (kend + 1):n)
                Apanel = view(F, (kend + 1):m, (offset + 1):kend)
                Fsub = view(Fmat, (kb + 1):N, 1:kb)
                gemm!(C, Apanel, transpose(Fsub), -one(T), one(T); threads=threads, ws=ws)
            end
            while lost_head != 0
                ci = lost_head
                lost_head = lost_link[ci]
                v = _f_col_norm(T, base, ld, kend + 1, m - kend, ci)
                norms[ci] = v
                orig2[ci] = v * v
            end
            offset = kend
            kb == 0 && break
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Symmetric/Hermitian lower-triangular storage helpers and LSDLT updates
# ---------------------------------------------------------------------------

@inline function _f_symget(p::Ptr{T}, ld::Int, i::Int, j::Int, herm::Bool) where {T}
    if i >= j
        return _fg(_fpadd(p, (j - 1) * ld), i - 1)
    else
        v = _fg(_fpadd(p, (i - 1) * ld), j - 1)
        return herm ? conj(v) : v
    end
end

@inline function _f_symset!(p::Ptr{T}, ld::Int, i::Int, j::Int, v::T, herm::Bool) where {T}
    if i >= j
        _fs!(_fpadd(p, (j - 1) * ld), i - 1, v)
    else
        _fs!(_fpadd(p, (i - 1) * ld), j - 1, herm ? conj(v) : v)
    end
    return nothing
end

function _f_sym_swap!(
    p::Ptr{T}, ld::Int, pos1::Int, pos2::Int, k::Int, n::Int, herm::Bool
) where {T}
    pos1 == pos2 && return nothing
    @inbounds begin
        for j in k:n
            (j == pos1 || j == pos2) && continue
            a = _f_symget(p, ld, pos1, j, herm)
            b = _f_symget(p, ld, pos2, j, herm)
            _f_symset!(p, ld, pos1, j, b, herm)
            _f_symset!(p, ld, pos2, j, a, herm)
        end
        col1 = _fpadd(p, (pos1 - 1) * ld)
        col2 = _fpadd(p, (pos2 - 1) * ld)
        d1 = _fg(col1, pos1 - 1)
        d2 = _fg(col2, pos2 - 1)
        _fs!(col1, pos1 - 1, d2)
        _fs!(col2, pos2 - 1, d1)
        lo = min(pos1, pos2)
        hi = max(pos1, pos2)
        col = _fpadd(p, (lo - 1) * ld)
        v = _fg(col, hi - 1)
        _fs!(col, hi - 1, herm ? conj(v) : v)
    end
    return nothing
end

@inline function _f_axpy2src!(
    y::Ptr{T}, x1::Ptr{T}, x2::Ptr{T}, a1::T, a2::T, n::Int
) where {T}
    if T === Float64 || T === Float32 || T === ComplexF64 || T === ComplexF32
        @inbounds @simd for i in 0:(n - 1)
            unsafe_store!(
                y,
                muladd(
                    a1,
                    unsafe_load(x1, i + 1),
                    muladd(a2, unsafe_load(x2, i + 1), unsafe_load(y, i + 1)),
                ),
                i + 1,
            )
        end
    else
        @inbounds for i in 0:(n - 1)
            unsafe_store!(
                y,
                muladd(
                    a1,
                    unsafe_load(x1, i + 1),
                    muladd(a2, unsafe_load(x2, i + 1), unsafe_load(y, i + 1)),
                ),
                i + 1,
            )
        end
    end
    return nothing
end

# Vectorized complex axpy/scale on contiguous interleaved storage (used for the
# real/complex fast factorization panels).
@inline function _f_axpy!(y::Ptr{ComplexF64}, x::Ptr{ComplexF64}, a::ComplexF64, n::Int)
    ar = real(a)
    ai = imag(a)
    yp = reinterpret(Ptr{Float64}, y)
    xp = reinterpret(Ptr{Float64}, x)
    i = 0
    if _f_wide()
        cvec = (-ai, ai, -ai, ai, -ai, ai, -ai, ai)
        av = JuliaBlas3._v8f64splat(ar)
        @inbounds while i + 4 <= n
            xv = JuliaBlas3._v8f64load(_fpadd(xp, 2i))
            sw = (xv[2], xv[1], xv[4], xv[3], xv[6], xv[5], xv[8], xv[7])
            ax = JuliaBlas3._v8f64fmadd(av, xv, JuliaBlas3._v8f64mul(sw, cvec))
            yv = JuliaBlas3._v8f64load(_fpadd(yp, 2i))
            JuliaBlas3._v8f64store!(_fpadd(yp, 2i), JuliaBlas3._v8f64add(yv, ax))
            i += 4
        end
    else
        cvec = (-ai, ai, -ai, ai)
        av = JuliaBlas3._v4splat(ar)
        @inbounds while i + 2 <= n
            xv = JuliaBlas3._v4load(_fpadd(xp, 2i))
            sw = (xv[2], xv[1], xv[4], xv[3])
            ax = JuliaBlas3._v4fmadd(av, xv, JuliaBlas3._v4mul(sw, cvec))
            yv = JuliaBlas3._v4load(_fpadd(yp, 2i))
            JuliaBlas3._v4store!(_fpadd(yp, 2i), JuliaBlas3._v4add(yv, ax))
            i += 2
        end
    end
    @inbounds while i < n
        xr = unsafe_load(xp, 2i + 1)
        xi = unsafe_load(xp, 2i + 2)
        yr = unsafe_load(yp, 2i + 1)
        yi = unsafe_load(yp, 2i + 2)
        unsafe_store!(yp, muladd(ar, xr, muladd(-ai, xi, yr)), 2i + 1)
        unsafe_store!(yp, muladd(ar, xi, muladd(ai, xr, yi)), 2i + 2)
        i += 1
    end
    return nothing
end

@inline function _f_axpy!(y::Ptr{ComplexF32}, x::Ptr{ComplexF32}, a::ComplexF32, n::Int)
    ar = real(a)
    ai = imag(a)
    yp = reinterpret(Ptr{Float32}, y)
    xp = reinterpret(Ptr{Float32}, x)
    i = 0
    if _f_wide()
        cvec = (-ai, ai, -ai, ai, -ai, ai, -ai, ai, -ai, ai, -ai, ai, -ai, ai, -ai, ai)
        av = JuliaBlas3._v16f32splat(ar)
        @inbounds while i + 8 <= n
            xv = JuliaBlas3._v16f32load(_fpadd(xp, 2i))
            sw = (
                xv[2],
                xv[1],
                xv[4],
                xv[3],
                xv[6],
                xv[5],
                xv[8],
                xv[7],
                xv[10],
                xv[9],
                xv[12],
                xv[11],
                xv[14],
                xv[13],
                xv[16],
                xv[15],
            )
            ax = JuliaBlas3._v16f32fmadd(av, xv, JuliaBlas3._v16f32mul(sw, cvec))
            yv = JuliaBlas3._v16f32load(_fpadd(yp, 2i))
            JuliaBlas3._v16f32store!(_fpadd(yp, 2i), JuliaBlas3._v16f32add(yv, ax))
            i += 8
        end
    else
        cvec = (-ai, ai, -ai, ai, -ai, ai, -ai, ai)
        av = JuliaBlas3._v8splat(ar)
        @inbounds while i + 4 <= n
            xv = JuliaBlas3._v8load(_fpadd(xp, 2i))
            sw = (xv[2], xv[1], xv[4], xv[3], xv[6], xv[5], xv[8], xv[7])
            ax = JuliaBlas3._v8fmadd(av, xv, JuliaBlas3._v8mul(sw, cvec))
            yv = JuliaBlas3._v8load(_fpadd(yp, 2i))
            JuliaBlas3._v8store!(_fpadd(yp, 2i), JuliaBlas3._v8add(yv, ax))
            i += 4
        end
    end
    @inbounds while i < n
        xr = unsafe_load(xp, 2i + 1)
        xi = unsafe_load(xp, 2i + 2)
        yr = unsafe_load(yp, 2i + 1)
        yi = unsafe_load(yp, 2i + 2)
        unsafe_store!(yp, muladd(ar, xr, muladd(-ai, xi, yr)), 2i + 1)
        unsafe_store!(yp, muladd(ar, xi, muladd(ai, xr, yi)), 2i + 2)
        i += 1
    end
    return nothing
end

@inline function _f_scale!(y::Ptr{ComplexF64}, a::ComplexF64, n::Int)
    ar = real(a)
    ai = imag(a)
    yp = reinterpret(Ptr{Float64}, y)
    i = 0
    if _f_wide()
        cvec = (-ai, ai, -ai, ai, -ai, ai, -ai, ai)
        av = JuliaBlas3._v8f64splat(ar)
        @inbounds while i + 4 <= n
            xv = JuliaBlas3._v8f64load(_fpadd(yp, 2i))
            sw = (xv[2], xv[1], xv[4], xv[3], xv[6], xv[5], xv[8], xv[7])
            r = JuliaBlas3._v8f64fmadd(av, xv, JuliaBlas3._v8f64mul(sw, cvec))
            JuliaBlas3._v8f64store!(_fpadd(yp, 2i), r)
            i += 4
        end
    else
        cvec = (-ai, ai, -ai, ai)
        av = JuliaBlas3._v4splat(ar)
        @inbounds while i + 2 <= n
            xv = JuliaBlas3._v4load(_fpadd(yp, 2i))
            sw = (xv[2], xv[1], xv[4], xv[3])
            r = JuliaBlas3._v4fmadd(av, xv, JuliaBlas3._v4mul(sw, cvec))
            JuliaBlas3._v4store!(_fpadd(yp, 2i), r)
            i += 2
        end
    end
    @inbounds while i < n
        xr = unsafe_load(yp, 2i + 1)
        xi = unsafe_load(yp, 2i + 2)
        unsafe_store!(yp, ar * xr - ai * xi, 2i + 1)
        unsafe_store!(yp, ar * xi + ai * xr, 2i + 2)
        i += 1
    end
    return nothing
end

@inline function _f_scale!(y::Ptr{ComplexF32}, a::ComplexF32, n::Int)
    ar = real(a)
    ai = imag(a)
    yp = reinterpret(Ptr{Float32}, y)
    i = 0
    if _f_wide()
        cvec = (-ai, ai, -ai, ai, -ai, ai, -ai, ai, -ai, ai, -ai, ai, -ai, ai, -ai, ai)
        av = JuliaBlas3._v16f32splat(ar)
        @inbounds while i + 8 <= n
            xv = JuliaBlas3._v16f32load(_fpadd(yp, 2i))
            sw = (
                xv[2],
                xv[1],
                xv[4],
                xv[3],
                xv[6],
                xv[5],
                xv[8],
                xv[7],
                xv[10],
                xv[9],
                xv[12],
                xv[11],
                xv[14],
                xv[13],
                xv[16],
                xv[15],
            )
            r = JuliaBlas3._v16f32fmadd(av, xv, JuliaBlas3._v16f32mul(sw, cvec))
            JuliaBlas3._v16f32store!(_fpadd(yp, 2i), r)
            i += 8
        end
    else
        cvec = (-ai, ai, -ai, ai, -ai, ai, -ai, ai)
        av = JuliaBlas3._v8splat(ar)
        @inbounds while i + 4 <= n
            xv = JuliaBlas3._v8load(_fpadd(yp, 2i))
            sw = (xv[2], xv[1], xv[4], xv[3], xv[6], xv[5], xv[8], xv[7])
            r = JuliaBlas3._v8fmadd(av, xv, JuliaBlas3._v8mul(sw, cvec))
            JuliaBlas3._v8store!(_fpadd(yp, 2i), r)
            i += 4
        end
    end
    @inbounds while i < n
        xr = unsafe_load(yp, 2i + 1)
        xi = unsafe_load(yp, 2i + 2)
        unsafe_store!(yp, ar * xr - ai * xi, 2i + 1)
        unsafe_store!(yp, ar * xi + ai * xr, 2i + 2)
        i += 1
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Blocked real Bunch-Kaufman LDLT (partial panel factorization + Level-3
# trailing update), followed by extraction into the explicit L/D/p form.
# ---------------------------------------------------------------------------

@inline function _f_lower_get(p::Ptr{T}, ld::Int, i::Int, j::Int) where {T}
    return _fg(_fpadd(p, (i - 1) + (j - 1) * ld), 0)
end

@inline function _f_lower_set!(p::Ptr{T}, ld::Int, i::Int, j::Int, v::T) where {T}
    _fs!(_fpadd(p, (i - 1) + (j - 1) * ld), 0, v)
    return nothing
end

function _f_ldasyf_lower!(
    F::AbstractMatrix{T},
    k0::Int,
    n::Int,
    nb::Int,
    w::Ptr{T},
    ldw::Int,
    ipiv::Vector{Int},
    info_out::Ref{Int},
    herm::Bool,
) where {T}
    ld = F isa AbstractLayoutMatrix ? F.ld : stride(F, 2)
    p = pointer(F)
    nsub = n - k0
    asub = _fpadd(p, k0 + k0 * ld)
    R = _real_type(T)
    alpha = convert(R, (1 + sqrt(17.0)) / 8)
    info = 0
    k = 0
    while k < nsub && !(k >= nb - 1 && nb < nsub)
        # column k of W = updated column k of the Schur complement
        wcolk = _fpadd(w, k * ldw)
        wcol1 = _fpadd(w, (k + 1) * ldw)
        acolk = _fpadd(asub, k * ld)
        vdiag = unsafe_load(acolk, k + 1)
        if herm
            vdiag = _f_realscalar(vdiag)
        end
        unsafe_store!(wcolk, vdiag, k + 1)
        for i in (k + 1):(nsub - 1)
            unsafe_store!(wcolk, unsafe_load(acolk, i + 1), i + 1)
        end
        if k > 0
            _f_panel_wupdate!(_fpadd(wcolk, k), _fpadd(asub, k), ld, w, k, ldw, k, nsub - k)
        end
        if herm
            unsafe_store!(wcolk, _f_realscalar(unsafe_load(wcolk, k + 1)), k + 1)
        end
        kstep = 1
        absakk = _f_abs1(unsafe_load(wcolk, k + 1))
        imax = k
        colmax = zero(R)
        @inbounds for i in (k + 1):(nsub - 1)
            t = _f_abs1(unsafe_load(wcolk, i + 1))
            if t > colmax
                colmax = t
                imax = i
            end
        end
        kp = k
        nonzero = true
        # As LAPACK xLASYF: a zero column or a NaN diagonal is a singular
        # pivot.  (A NaN would otherwise fail every test below and fall
        # through to a 2x2 pivot, even past the last column.)
        if (iszero(absakk) && iszero(colmax)) || isnan(absakk)
            nonzero = false
            info == 0 && (info = k + 1)
            for i in k:(nsub - 1)
                _f_lower_set!(asub, ld, i + 1, k + 1, unsafe_load(wcolk, i + 1))
            end
        elseif (!iszero(absakk) && absakk >= alpha * colmax) || imax == k
            kp = k
        else
            # copy column imax into W(:, k+1)
            for i in k:(imax - 1)
                # A(imax, i) is a lower entry (row imax > col i)
                v = _f_lower_get(asub, ld, imax + 1, i + 1)
                herm && (v = conj(v))
                unsafe_store!(wcol1, v, i + 1)
            end
            vdiag = _f_lower_get(asub, ld, imax + 1, imax + 1)
            if herm
                vdiag = _f_realscalar(vdiag)
            end
            unsafe_store!(wcol1, vdiag, imax + 1)
            for i in (imax + 1):(nsub - 1)
                v = _f_lower_get(asub, ld, i + 1, imax + 1)
                unsafe_store!(wcol1, v, i + 1)
            end
            if k > 0
                _f_panel_wupdate!(
                    _fpadd(wcol1, k), _fpadd(asub, k), ld, w, imax, ldw, k, nsub - k
                )
            end
            if herm
                unsafe_store!(wcol1, _f_realscalar(unsafe_load(wcol1, imax + 1)), imax + 1)
            end
            rowmax = zero(R)
            @inbounds for i in k:(nsub - 1)
                i == imax && continue
                t = _f_abs1(unsafe_load(wcol1, i + 1))
                t > rowmax && (rowmax = t)
            end
            # A zero diagonal with a nonzero column is never a 1x1 pivot,
            # even when the right-hand side underflows to 0.
            if !iszero(absakk) && absakk >= alpha * colmax * (colmax / rowmax)
                kp = k
            elseif _f_abs1(unsafe_load(wcol1, imax + 1)) >= alpha * rowmax
                kp = imax
                for i in k:(nsub - 1)
                    unsafe_store!(wcolk, unsafe_load(wcol1, i + 1), i + 1)
                end
            else
                kp = imax
                kstep = 2
            end
        end
        kk = k + kstep - 1
        if nonzero && kp != kk
            # symmetric interchange of KP and KK in the partial factor
            dv = _f_lower_get(asub, ld, kk + 1, kk + 1)
            herm && (dv = _f_realscalar(dv))
            _f_lower_set!(asub, ld, kp + 1, kp + 1, dv)
            for i in (kk + 1):(kp - 1)
                v = _f_lower_get(asub, ld, i + 1, kk + 1)
                herm && (v = conj(v))
                _f_lower_set!(asub, ld, kp + 1, i + 1, v)
            end
            for i in (kp + 1):(nsub - 1)
                v = _f_lower_get(asub, ld, i + 1, kk + 1)
                _f_lower_set!(asub, ld, i + 1, kp + 1, v)
            end
            for j in 0:(k - 1)
                a = _f_lower_get(asub, ld, kk + 1, j + 1)
                b = _f_lower_get(asub, ld, kp + 1, j + 1)
                _f_lower_set!(asub, ld, kk + 1, j + 1, b)
                _f_lower_set!(asub, ld, kp + 1, j + 1, a)
            end
            for j in 0:kk
                a = unsafe_load(w, kk + 1 + j * ldw)
                b = unsafe_load(w, kp + 1 + j * ldw)
                unsafe_store!(w, b, kk + 1 + j * ldw)
                unsafe_store!(w, a, kp + 1 + j * ldw)
            end
        end
        if nonzero
            if kstep == 1
                vk = unsafe_load(wcolk, k + 1)
                if herm
                    vk = _f_realscalar(vk)
                end
                _f_lower_set!(asub, ld, k + 1, k + 1, vk)
                for i in (k + 1):(nsub - 1)
                    _f_lower_set!(asub, ld, i + 1, k + 1, unsafe_load(wcolk, i + 1))
                end
                if k < nsub - 1
                    d = _f_lower_get(asub, ld, k + 1, k + 1)
                    herm && (d = _f_realscalar(d))
                    if iszero(d)
                        info == 0 && (info = k + 1)  # never silently keep a zero pivot
                    elseif _f_tiny(_f_absmax(d))
                        # inv(d) would overflow for a subnormal pivot: divide.
                        for i in (k + 1):(nsub - 1)
                            v = _f_lower_get(asub, ld, i + 1, k + 1)
                            _f_lower_set!(asub, ld, i + 1, k + 1, v / d)
                        end
                    else
                        invd = inv(d)
                        for i in (k + 1):(nsub - 1)
                            v = _f_lower_get(asub, ld, i + 1, k + 1)
                            _f_lower_set!(asub, ld, i + 1, k + 1, v * invd)
                        end
                    end
                    if herm
                        for i in (k + 1):(nsub - 1)
                            unsafe_store!(wcolk, conj(unsafe_load(wcolk, i + 1)), i + 1)
                        end
                    end
                end
            else
                if k + 2 < nsub && _f_tiny(_f_absmax(unsafe_load(wcolk, k + 2)))
                    # inv(d21) would overflow for a subnormal d21: use the
                    # division form (no reciprocal).
                    d21 = unsafe_load(wcolk, k + 2)
                    cd21 = herm ? conj(d21) : d21
                    d11 = unsafe_load(wcol1, k + 2) / d21
                    d22 = unsafe_load(wcolk, k + 1) / cd21
                    t = if herm
                        inv(_f_to_T(T, real(d11 * d22) - one(R)))
                    else
                        inv(d11 * d22 - one(T))
                    end
                    for j in (k + 2):(nsub - 1)
                        w1 = unsafe_load(wcolk, j + 1)
                        w2 = unsafe_load(wcol1, j + 1)
                        _f_lower_set!(asub, ld, j + 1, k + 1, t * ((d11 * w1 - w2) / cd21))
                        _f_lower_set!(asub, ld, j + 1, k + 2, t * ((d22 * w2 - w1) / d21))
                    end
                elseif k + 2 < nsub
                    d21 = unsafe_load(wcolk, k + 2)
                    invd21 = inv(d21)
                    if herm
                        invcd21 = conj(invd21)
                        d11 = unsafe_load(wcol1, k + 2) * invd21
                        d22 = unsafe_load(wcolk, k + 1) * invcd21
                        t = inv(_f_to_T(T, real(d11 * d22) - one(R)))
                        a1 = t * invcd21
                        a2 = t * invd21
                        for j in (k + 2):(nsub - 1)
                            w1 = unsafe_load(wcolk, j + 1)
                            w2 = unsafe_load(wcol1, j + 1)
                            _f_lower_set!(asub, ld, j + 1, k + 1, a1 * (d11 * w1 - w2))
                            _f_lower_set!(asub, ld, j + 1, k + 2, a2 * (d22 * w2 - w1))
                        end
                    else
                        d11 = unsafe_load(wcol1, k + 2) * invd21
                        d22 = unsafe_load(wcolk, k + 1) * invd21
                        t = inv(d11 * d22 - one(T))
                        a1 = t * invd21
                        for j in (k + 2):(nsub - 1)
                            w1 = unsafe_load(wcolk, j + 1)
                            w2 = unsafe_load(wcol1, j + 1)
                            v1 = a1 * (d11 * w1 - w2)
                            v2 = a1 * (d22 * w2 - w1)
                            _f_lower_set!(asub, ld, j + 1, k + 1, v1)
                            _f_lower_set!(asub, ld, j + 1, k + 2, v2)
                        end
                    end
                end
                vkk = unsafe_load(wcolk, k + 1)
                vkk1 = unsafe_load(wcol1, k + 2)
                herm && (vkk=_f_realscalar(vkk); vkk1=_f_realscalar(vkk1))
                # A NaN in a 2x2 pivot block is singular, as for 1x1 pivots.
                if isnan(vkk) || isnan(vkk1) || isnan(unsafe_load(wcolk, k + 2))
                    info == 0 && (info = k + 1)
                end
                _f_lower_set!(asub, ld, k + 1, k + 1, vkk)
                _f_lower_set!(asub, ld, k + 2, k + 1, unsafe_load(wcolk, k + 2))
                _f_lower_set!(asub, ld, k + 2, k + 2, vkk1)
                if herm
                    for i in (k + 1):(nsub - 1)
                        unsafe_store!(wcolk, conj(unsafe_load(wcolk, i + 1)), i + 1)
                    end
                    for i in (k + 2):(nsub - 1)
                        unsafe_store!(wcol1, conj(unsafe_load(wcol1, i + 1)), i + 1)
                    end
                end
            end
        end
        if kstep == 1
            ipiv[k0 + k + 1] = (kp + 1) + k0
        else
            g = -((kp + 1) + k0)
            ipiv[k0 + k + 1] = g
            ipiv[k0 + k + 2] = g
        end
        k += kstep
    end
    info_out[] = info
    return k
end

# Undo the temporary row interchanges applied inside a lower Bunch-Kaufman
# panel so that each stored L column is left in its raw (creation-order)
# form; the global extraction pass then applies the full interchange
# sequence once.
function _f_ldasyf_undo!(
    F::AbstractMatrix{T}, k0::Int, kb::Int, ipiv::Vector{Int}
) where {T}
    ld = F isa AbstractLayoutMatrix ? F.ld : stride(F, 2)
    p = pointer(F)
    j = kb
    while j >= 1
        jj = j
        jp = ipiv[k0 + j]
        if jp < 0
            jp = -jp
            j -= 1
        end
        j -= 1
        if jp != k0 + jj && j >= 1
            row_a = _fpadd(p, (jp - 1))
            row_b = _fpadd(p, (k0 + jj - 1))
            for col in (k0 + 1):(k0 + j)
                off = (col - 1) * ld
                pa = _fpadd(row_a, off)
                pb = _fpadd(row_b, off)
                a = _fg(pa, 0)
                _fs!(pa, 0, _fg(pb, 0))
                _fs!(pb, 0, a)
            end
        end
        j > 1 || break
    end
    return nothing
end

@inline function _f_zero_matrix!(A::AbstractMatrix{T}) where {T}
    p = pointer(A)
    ld = A isa AbstractLayoutMatrix ? A.ld : stride(A, 2)
    m, n = size(A)
    @inbounds for j in 0:(n - 1)
        colp = _fpadd(p, j * ld)
        @simd for i in 0:(m - 1)
            unsafe_store!(colp, zero(T), i + 1)
        end
    end
    return nothing
end

# Zero only the strict upper triangle (i < j) of a square matrix, leaving the
# lower triangle untouched.  Combined with a lower-triangle copy this writes
# each element at most once instead of zeroing the whole matrix first.
@inline function _f_zero_upper_triangle!(A::AbstractMatrix{T}) where {T}
    n = size(A, 1)
    if isbitstype(T)
        p = pointer(A)
        ld = A isa AbstractLayoutMatrix ? A.ld : stride(A, 2)
        GC.@preserve A begin
            @inbounds for j in 1:n
                j > 1 || continue
                colp = _fpadd(p, (j - 1) * ld)
                @simd for i in 0:(j - 2)
                    unsafe_store!(colp, zero(T), i + 1)
                end
            end
        end
    else
        @inbounds for j in 1:n, i in 1:(j - 1)
            A[i, j] = zero(T)
        end
    end
    return nothing
end

@inline function _f_sym_copy_fallback!(
    F::AbstractMatrix{T}, P::AbstractMatrix{T}, upper::Bool, herm::Bool
) where {T}
    n = size(F, 1)
    # Fill the lower triangle (i >= j), which the factorization kernels read.
    @inbounds for j in 1:n
        for i in j:n
            F[i, j] = _sym_read(P, i, j, upper, herm)
        end
    end
    return nothing
end

function _f_sym_copy_lower!(
    F::AbstractMatrix{T}, P::AbstractLayoutMatrix{T,RowMajor}, herm::Bool
) where {T}
    # upper=false, row-major source: P[b,a] with row b varying has stride ldP.
    _f_sym_copy_strided_lower!(F, P, P.ld, herm)
    return nothing
end

function _f_sym_copy_strided_lower!(
    F::AbstractMatrix{T}, P::AbstractMatrix{T}, ldP::Int, herm::Bool
) where {T}
    n = size(F, 1)
    ldF = F isa AbstractLayoutMatrix ? F.ld : stride(F, 2)
    pF = pointer(F)
    pP = pointer(P)
    B = 32
    GC.@preserve F P begin
        @inbounds for a0 in 1:B:n
            a1 = min(n, a0 + B - 1)
            for b0 in a0:B:n
                b1 = min(n, b0 + B - 1)
                for a in a0:a1
                    bs = max(b0, a)
                    bs <= b1 || continue
                    src = _fpadd(pP, (bs - 1) * ldP + (a - 1))
                    dst = _fpadd(pF, (bs - 1) + (a - 1) * ldF)
                    if herm && bs == a
                        unsafe_store!(dst, _f_realscalar(unsafe_load(src, 1)), 1)
                        idx = 1
                        while idx < b1 - bs + 1
                            unsafe_store!(
                                dst, unsafe_load(_fpadd(src, idx * ldP), 1), idx + 1
                            )
                            idx += 1
                        end
                    else
                        idx = 0
                        while idx < b1 - bs + 1
                            unsafe_store!(
                                dst, unsafe_load(_fpadd(src, idx * ldP), 1), idx + 1
                            )
                            idx += 1
                        end
                    end
                end
            end
        end
    end
    return nothing
end

function _f_sym_copy_upper!(
    F::AbstractMatrix{T}, P::AbstractLayoutMatrix{T,RowMajor}, herm::Bool
) where {T}
    n = size(F, 1)
    ldF = F isa AbstractLayoutMatrix ? F.ld : stride(F, 2)
    pF = pointer(F)
    pP = pointer(P)
    ldP = P.ld
    GC.@preserve F P begin
        for a in 1:n
            colp = _fpadd(pF, (a - 1) * ldF)
            src = _fpadd(pP, (a - 1) * ldP + (a - 1))
            dst = _fpadd(colp, a - 1)
            len = n - a + 1
            if herm
                unsafe_store!(dst, _f_realscalar(unsafe_load(src, 1)), 1)
                @inbounds @simd for idx in 1:(len - 1)
                    unsafe_store!(dst, conj(unsafe_load(src, idx + 1)), idx + 1)
                end
            else
                unsafe_store!(dst, unsafe_load(src, 1), 1)
                @inbounds @simd for idx in 1:(len - 1)
                    unsafe_store!(dst, unsafe_load(src, idx + 1), idx + 1)
                end
            end
        end
    end
    return nothing
end

function _f_sym_copy_upper_col_fast!(
    F::AbstractMatrix{T}, P::AbstractMatrix{T}, ldP::Int, herm::Bool, B::Int
) where {T}
    n = size(F, 1)
    ldF = F isa AbstractLayoutMatrix ? F.ld : stride(F, 2)
    pF = pointer(F)
    pP = pointer(P)
    tmp = Vector{T}(undef, B * B)
    ptmp = pointer(tmp)
    GC.@preserve F P tmp begin
        @inbounds for a0 in 1:B:n
            a1 = min(n, a0 + B - 1)
            for b0 in a0:B:n
                b1 = min(n, b0 + B - 1)
                for b in b0:b1
                    lb = b - b0
                    src = _fpadd(pP, (b - 1) * ldP)
                    aend = min(a1, b)
                    for a in a0:aend
                        v = unsafe_load(src, a)
                        if herm
                            v = (a == b) ? T(real(v)) : conj(v)
                        end
                        unsafe_store!(ptmp, v, lb + (a - a0) * B + 1)
                    end
                end
                for a in a0:a1
                    bs = max(b0, a)
                    bs <= b1 || continue
                    len = b1 - bs + 1
                    src = _fpadd(ptmp, (bs - b0) + (a - a0) * B)
                    dst = _fpadd(pF, (a - 1) * ldF + (bs - 1))
                    @simd for idx in 0:(len - 1)
                        unsafe_store!(dst, unsafe_load(src, idx + 1), idx + 1)
                    end
                end
            end
        end
    end
    return nothing
end

function _f_sym_copy_upper_col_generic!(
    F::AbstractMatrix{T}, P::AbstractMatrix{T}, ldP::Int, herm::Bool
) where {T}
    n = size(F, 1)
    ldF = F isa AbstractLayoutMatrix ? F.ld : stride(F, 2)
    pF = pointer(F)
    pP = pointer(P)
    B = 32
    GC.@preserve F P begin
        @inbounds for a0 in 1:B:n
            a1 = min(n, a0 + B - 1)
            for b0 in a0:B:n
                b1 = min(n, b0 + B - 1)
                for a in a0:a1
                    bs = max(b0, a)
                    bs <= b1 || continue
                    src = _fpadd(pP, (a - 1) + (bs - 1) * ldP)
                    dst = _fpadd(pF, (bs - 1) + (a - 1) * ldF)
                    if herm && bs == a
                        v = unsafe_load(src, 1)
                        unsafe_store!(dst, _f_realscalar(v), 1)
                        idx = 1
                        while idx < b1 - bs + 1
                            w = unsafe_load(_fpadd(src, idx * ldP), 1)
                            unsafe_store!(dst, conj(w), idx + 1)
                            idx += 1
                        end
                    else
                        idx = 0
                        while idx < b1 - bs + 1
                            w = unsafe_load(_fpadd(src, idx * ldP), 1)
                            herm && (w = conj(w))
                            unsafe_store!(dst, w, idx + 1)
                            idx += 1
                        end
                    end
                end
            end
        end
    end
    return nothing
end

function _f_sym_copy_col_lower!(
    F::AbstractMatrix{T}, P::AbstractMatrix{T}, ldP::Int, herm::Bool
) where {T}
    n = size(F, 1)
    ldF = F isa AbstractLayoutMatrix ? F.ld : stride(F, 2)
    pF = pointer(F)
    pP = pointer(P)
    GC.@preserve F P begin
        for a in 1:n
            colp = _fpadd(pF, (a - 1) * ldF)
            src = _fpadd(pP, (a - 1) * ldP + (a - 1))
            dst = _fpadd(colp, a - 1)
            len = n - a + 1
            if herm
                unsafe_store!(dst, _f_realscalar(unsafe_load(src, 1)), 1)
            else
                unsafe_store!(dst, unsafe_load(src, 1), 1)
            end
            @inbounds @simd for idx in 1:(len - 1)
                unsafe_store!(dst, unsafe_load(src, idx + 1), idx + 1)
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Fused symmetry check and lower-triangle copy of a plain square matrix
# ---------------------------------------------------------------------------
# `cholesky`/`ldlt` of a plain matrix verify that it is Hermitian (or complex
# symmetric) by value and then copy one triangle into the factor storage;
# one pass does both, so A is read once. The pass runs over strips of
# `_F_SYMCC_R` factor rows I. A strip compares A[I, j] with A[j, I] in
# blocks of `_F_SYMCC_JB` columns, gathering A[j, I] from eight columns at a
# time, so only eight lines of the strided operand are live at once (with a
# power-of-two leading dimension every column of A maps to the same L1 set,
# and wider tiles thrash). Workers claim strips dynamically, so the fresh
# factor storage also takes its first-touch page faults on several threads.

const _F_SYMCC_R = 64
const _F_SYMCC_JB = 64
const _F_CHOLSYM_B = 32

# Fast symmetry check + lower-triangle copy for the dense Cholesky front end:
# checks Hermitian symmetry by value and writes the lower triangle of A into
# the lower triangle of F, leaving the upper triangle of F untouched (the
# factorization and all solves read only the lower triangle).
@inline function _f_cholsym_tile!(
    ::Type{T},
    pF::Ptr{T},
    ldF::Int,
    pA::Ptr{T},
    ldA::Int,
    i0::Int,
    i1::Int,
    j0::Int,
    j1::Int,
    herm::Bool,
    cp::Bool,
) where {T}
    cplx = T <: Complex
    ok = true
    @inbounds for ic in i0:8:i1
        ie = min(ic + 8, i1)
        for j in j0:(j1 - 1)
            is = max(ic, j)
            is < ie || continue
            lcol = _fpadd(pA, j * ldA)
            fcol = _fpadd(pF, j * ldF)
            i = is
            if i == j
                d = unsafe_load(lcol, i + 1)
                if cplx && herm
                    ok &= (isreal(d) | isnan(d))
                    cp && unsafe_store!(fcol, real(d), i + 1)
                elseif cp
                    unsafe_store!(fcol, d, i + 1)
                end
                i += 1
            end
            while i < ie
                l = unsafe_load(lcol, i + 1)
                u = unsafe_load(pA, j + i * ldA + 1)
                r = (cplx && herm) ? conj(u) : u
                ok &= (l == r) | (isnan(l) & isnan(r))
                cp && unsafe_store!(fcol, l, i + 1)
                i += 1
            end
        end
    end
    return ok
end

function _f_chol_symcheck_copy_serial!(F, A::AbstractMatrix{T}, herm::Bool) where {T}
    n = size(A, 1)
    ldA = A isa AbstractLayoutMatrix ? A.ld : stride(A, 2)
    ldF = F isa AbstractLayoutMatrix ? F.ld : stride(F, 2)
    pA = pointer(A)
    pF = pointer(F)
    B = _F_CHOLSYM_B
    nblk = cld(n, B)
    ok = true
    GC.@preserve A F begin
        @inbounds for jb in 0:(nblk - 1)
            j0 = jb * B
            j1 = min(n, j0 + B)
            for ib in jb:(nblk - 1)
                i0 = ib * B
                i1 = min(n, i0 + B)
                ok &= _f_cholsym_tile!(T, pF, ldF, pA, ldA, i0, i1, j0, j1, herm, true)
            end
        end
    end
    return ok
end

function _f_chol_symcheck_copy!(
    F, A::AbstractMatrix{T}, herm::Bool, threads::Integer
) where {T}
    n = size(A, 1)
    n == 0 && return true
    B = _F_CHOLSYM_B
    nblk = cld(n, B)
    nw = n >= 256 ? clamp(min(Int(threads), Threads.nthreads()), 1, nblk) : 1
    nw <= 1 && return _f_chol_symcheck_copy_serial!(F, A, herm)
    ldA = A isa AbstractLayoutMatrix ? A.ld : stride(A, 2)
    ldF = F isa AbstractLayoutMatrix ? F.ld : stride(F, 2)
    pA = pointer(A)
    pF = pointer(F)
    flags = ones(Int, nw)
    next = Threads.Atomic{Int}(0)
    GC.@preserve A F begin
        JuliaBlas3._run_parallel_workers(
            nw,
            t -> begin
                ok = true
                while true
                    q = Threads.atomic_add!(next, 1)
                    q >= nblk && break
                    jb = isodd(q) ? (nblk - 1 - q ÷ 2) : q ÷ 2
                    j0 = jb * B
                    j1 = min(n, j0 + B)
                    ib = jb
                    while ib < nblk
                        i0 = ib * B
                        i1 = min(n, i0 + B)
                        ok &= _f_cholsym_tile!(
                            T, pF, ldF, pA, ldA, i0, i1, j0, j1, herm, true
                        )
                        ib += 1
                    end
                end
                @inbounds flags[t + 1] = ok ? 1 : 0
            end,
        )
    end
    return all(!=(0), flags)
end

# Whether `A` takes the fused path: a plain column-major BLAS-float matrix.
@inline function _f_symcc_ok(A::AbstractMatrix{T}) where {T}
    (T === Float64 || T === Float32 || T === ComplexF64 || T === ComplexF32) || return false
    return A isa Matrix{T} || A isa AbstractLayoutMatrix{T,ColMajor}
end

# Factor rows [i0, i1) (0-based): returns whether A[i, j] == conj(A[j, i])
# (`herm`, with a real diagonal) or A[i, j] == A[j, i] (two NaNs count as
# equal, as `_sym_eq`) for j <= i in those rows, and (when `pF` is not null)
# stores the lower triangle read from the upper (`upper`) or lower triangle
# with Hermitian conventions (conjugated transpose, real diagonal), zeroing
# the strict upper part when `zu`. Stops early once the check fails.
#
# Whole 8x8 tiles strictly below the diagonal, with a copy, take a vector
# path (`_f_symcc_tile!`): the mirrored upper tile is transposed straight
# into F's lower tile, then compared column by column with A's lower tile.
function _f_symcc_strip!(
    pF::Ptr{T},
    ldF::Int,
    pA::Ptr{T},
    ldA::Int,
    n::Int,
    i0::Int,
    i1::Int,
    upper::Bool,
    herm::Bool,
    zu::Bool,
) where {T}
    ok = true
    cplx = T <: Complex
    cp = pF != C_NULL
    tiles = cp && (T === Float64 || T === Float32 || T === ComplexF32)
    @inbounds for jb in 0:_F_SYMCC_JB:(i1 - 1)
        ok || break
        je = min(jb + _F_SYMCC_JB, i1)
        ic = i0
        while ic < i1
            ie = min(ic + 8, i1)
            if tiles && ie - ic == 8
                # Full 8x8 tiles (ic, jt) with jt + 8 <= ic, then the rest.
                jt = jb
                while jt + 8 <= min(je, ic)
                    ok &= _f_symcc_tile!(pF, ldF, pA, ldA, ic, jt, upper, herm)
                    jt += 8
                end
            else
                jt = jb
            end
            for j in jt:(je - 1)
                is = max(ic, j)
                is < ie || continue
                lcol = _fpadd(pA, j * ldA)
                fcol = _fpadd(pF, j * ldF)
                i = is
                if i == j
                    d = _fg(lcol, i)
                    cplx && herm && (ok &= isreal(d) | isnan(d))
                    cp && _fs!(fcol, i, cplx ? _proj_real(d) : d)
                    i += 1
                end
                while i < ie
                    l = _fg(lcol, i)
                    u = _fg(pA, j + i * ldA)
                    uc = conj(u)
                    r = herm ? uc : u
                    ok &= (l == r) | (isnan(l) & isnan(r))
                    cp && _fs!(fcol, i, upper ? uc : l)
                    i += 1
                end
            end
            ic = ie
        end
    end
    if cp && zu
        @inbounds for j in (i0 + 1):(n - 1)
            fcol = _fpadd(pF, j * ldF)
            cnt = min(i1, j) - i0
            if isbitstype(T)
                # All-zero bits are +0 for the BLAS floats (the only fused types).
                ccall(
                    :memset,
                    Ptr{Cvoid},
                    (Ptr{T}, Cint, Csize_t),
                    _fpadd(fcol, i0),
                    0,
                    cnt * sizeof(T),
                )
            else
                for i in i0:(i0 + cnt - 1)
                    _fs!(fcol, i, zero(T))
                end
            end
        end
    end
    return ok
end

# 8x8 tile at rows i:i+7, columns j:j+7 (0-based, j + 8 <= i): transposes
# A[j:j+7, i:i+7] into F's tile, then compares it with A's lower tile (as
# `_f_symcc_strip!`: l == conj(u) for `herm`, else l == u, two NaNs equal)
# and stores conj(u) (`upper`) or l. ComplexF32 entries move as 8-byte units.
@inline function _f_symcc_tile!(
    pF::Ptr{T}, ldF::Int, pA::Ptr{T}, ldA::Int, i::Int, j::Int, upper::Bool, herm::Bool
) where {T}
    R = _real_type(T)
    c = T <: Complex ? 2 : 1
    N = 8 * c
    ftile = _fpadd(pF, i + j * ldF)
    utile = _fpadd(pA, j + i * ldA)
    if T === Float32
        JuliaBlas3._transpose8x8_f32!(utile, ldA * 4, ftile, ldF * 4)
    else
        JuliaBlas3._transpose8x8_f64!(
            Ptr{Float64}(utile), ldA * sizeof(T), Ptr{Float64}(ftile), ldF * sizeof(T)
        )
    end
    ok = true
    for r in 0:7
        fp = Ptr{R}(_fpadd(ftile, r * ldF))
        lp = Ptr{R}(_fpadd(pA, i + (j + r) * ldA))
        u = JuliaBlas3._vload(Val(N), fp)
        l = JuliaBlas3._vload(Val(N), lp)
        uc = c == 2 ? ntuple(q -> iseven(q) ? -u[q] : u[q], Val(N)) : u
        rr = herm ? uc : u
        ok &= _f_symcc_alleq(l, rr)
        if upper
            c == 2 && JuliaBlas3._vstore!(Val(N), fp, uc)
        else
            JuliaBlas3._vstore!(Val(N), fp, l)
        end
    end
    return ok
end
@inline _f_symcc_alleq(a::NTuple{N,Any}, b::NTuple{N,Any}) where {N} =
    reduce(&, ntuple(q -> (a[q] == b[q]) | (isnan(a[q]) & isnan(b[q])), Val(N)))

# Checks whether the n x n matrix A (`_f_symcc_ok`) is Hermitian (`herm`) or
# symmetric by value (as `_dense_is_herm`/`_dense_is_sym`) and, when F is
# given, copies its lower triangle as `_copy_lower_sym!(F, A, upper, true)`
# in the same pass (zeroing F's strict upper part when `zu`). Uses up to
# `threads` workers. On a failed check F is left partially written.
function _f_sym_check_copy!(
    F, A::AbstractMatrix{T}, upper::Bool, herm::Bool, threads::Integer, zu::Bool
) where {T}
    n = size(A, 1)
    n == 0 && return true
    ldA = A isa AbstractLayoutMatrix ? A.ld : stride(A, 2)
    ldF = F === nothing ? 0 : (F isa AbstractLayoutMatrix ? F.ld : stride(F, 2))
    nstrips = cld(n, _F_SYMCC_R)
    nw = n >= 256 ? clamp(min(Int(threads), Threads.nthreads()), 1, nstrips) : 1
    # A serial check without a copy is faster with the square-tile sweep.
    F === nothing && nw == 1 && return _dense_sym_check(A, herm)
    flags = ones(Int, nw)
    next = Threads.Atomic{Int}(0)
    GC.@preserve A F begin
        pA = pointer(A)
        pF = F === nothing ? Ptr{T}(C_NULL) : pointer(F)
        JuliaBlas3._run_parallel_workers(
            nw,
            t -> begin
                ok = true
                while true
                    q = Threads.atomic_add!(next, 1)
                    q >= nstrips && break
                    # Bottom strips first: they hold the most lower-triangle work.
                    i0 = (nstrips - 1 - q) * _F_SYMCC_R
                    ok &= _f_symcc_strip!(
                        pF,
                        ldF,
                        pA,
                        ldA,
                        n,
                        i0,
                        min(n, i0 + _F_SYMCC_R),
                        upper,
                        herm,
                        zu,
                    )
                end
                @inbounds flags[t + 1] = ok
            end,
        )
    end
    return all(!=(0), flags)
end

function _f_copy_sym_lower!(
    F::AbstractMatrix{T}, P::AbstractMatrix{T}, upper::Bool, herm::Bool
) where {T}
    return _f_copy_sym_lower!(F, P, upper, herm, Val(true))
end

function _f_copy_sym_lower!(
    F::AbstractMatrix{T}, P::AbstractMatrix{T}, upper::Bool, herm::Bool, ::Val{Z}
) where {T,Z}
    if P isa AbstractLayoutMatrix{T,RowMajor}
        if upper
            _f_sym_copy_upper!(F, P, herm)
        else
            _f_sym_copy_lower!(F, P, herm)
        end
    elseif P isa AbstractLayoutMatrix{T,ColMajor}
        if upper
            if T === Float64 || T === Float32 || T === ComplexF64 || T === ComplexF32
                _f_sym_copy_upper_col_fast!(
                    F, P, P.ld, herm, (T === ComplexF64 || T === ComplexF32) ? 16 : 32
                )
            else
                _f_sym_copy_upper_col_generic!(F, P, P.ld, herm)
            end
        else
            _f_sym_copy_col_lower!(F, P, P.ld, herm)
        end
    elseif P isa Matrix{T}
        if upper
            if T === Float64 || T === Float32 || T === ComplexF64 || T === ComplexF32
                _f_sym_copy_upper_col_fast!(
                    F, P, size(P, 1), herm, (T === ComplexF64 || T === ComplexF32) ? 16 : 32
                )
            else
                _f_sym_copy_upper_col_generic!(F, P, size(P, 1), herm)
            end
        else
            _f_sym_copy_col_lower!(F, P, size(P, 1), herm)
        end
    else
        _f_sym_copy_fallback!(F, P, upper, herm)
    end
    Z && _f_zero_upper_triangle!(F)
    return nothing
end

function _f_ldlt_bk_blocked_compact!(
    F::AbstractMatrix{T},
    Ddiag::Vector{T},
    Dsub::Vector{T},
    perm::Vector{Int},
    block2::Vector{Bool},
    P::AbstractMatrix,
    upper::Bool,
    herm::Bool,
    check::Bool,
    threads::Integer,
    ws=nothing,
) where {T}
    n = size(F, 1)
    info = 0
    p = pointer(F)
    ld = F isa AbstractLayoutMatrix ? F.ld : stride(F, 2)
    # `ldlt` may already have copied the lower triangle into F (P === F).
    P === F || _f_copy_sym_lower!(F, P, upper, herm, Val(false))
    fill!(block2, false)
    ipiv = zeros(Int, n)
    nb = min(n, 32)
    # nb+1 columns: _f_ldasyf_lower! can touch W column k+1 for k up to the
    # panel width (e.g. a NaN diagonal in the last column of a panel).
    wmat = _factor_alloc_like(F, T, n, nb + 1)
    wp = pointer(wmat)
    ldw = wmat isa AbstractLayoutMatrix ? wmat.ld : stride(wmat, 2)
    GC.@preserve F wmat ipiv begin
        k0 = 1
        while k0 <= n
            loc_info = Ref(0)
            kb = _f_ldasyf_lower!(F, k0 - 1, n, nb, wp, ldw, ipiv, loc_info, herm)
            if info == 0 && loc_info[] != 0
                info = (k0 - 1) + loc_info[]
            end
            kend = k0 + kb - 1
            if kend < n
                A22 = view(F, (kend + 1):n, (kend + 1):n)
                L21 = view(F, (kend + 1):n, k0:kend)
                W21 = view(wmat, (kb + 1):(n - k0 + 1), 1:kb)
                gemmt!(
                    A22,
                    L21,
                    transpose(W21),
                    -one(T),
                    one(T);
                    uplo=:L,
                    threads=threads,
                    ws=ws,
                )
            end
            _f_ldasyf_undo!(F, k0 - 1, kb, ipiv)
            k0 += kb
        end
        # Extract D from raw diagonal/subdiagonal blocks, then convert the
        # partial storage into an explicit unit-lower L and the permutation.
        i = 1
        while i <= n
            if ipiv[i] < 0
                block2[i] = true
                a = _f_lower_get(p, ld, i, i)
                c = _f_lower_get(p, ld, i + 1, i + 1)
                e = _f_lower_get(p, ld, i + 1, i)
                if herm
                    a = _f_realscalar(a)
                    c = _f_realscalar(c)
                end
                Ddiag[i] = a
                Ddiag[i + 1] = c
                Dsub[i] = e
                Dsub[i + 1] = zero(T)
                block2[i + 1] = false
                _f_lower_set!(p, ld, i + 1, i, zero(T))
                i += 2
            else
                v = _f_lower_get(p, ld, i, i)
                herm && (v = _f_realscalar(v))
                Ddiag[i] = v
                Dsub[i] = zero(T)
                block2[i] = false
                i += 1
            end
        end
        # Collect the effective row interchanges once, then finish each raw
        # column as explicit unit-lower L.  Interchanges with pivot column
        # after `col` only touch rows strictly below the diagonal, so the
        # swaps can run in place on the cache-resident column and the upper
        # zero fill / diagonal write never conflict with them.
        sw1 = Vector{Int}(undef, n)
        sw2 = Vector{Int}(undef, n)
        sws = Vector{Int}(undef, n)
        ns = 0
        step = 1
        while step <= n
            ip = ipiv[step]
            if ip > 0
                if ip != step
                    ns += 1
                    sw1[ns] = step
                    sw2[ns] = ip
                    sws[ns] = step
                end
                step += 1
            else
                ix = step + 1
                kp = -ipiv[ix]
                if kp != ix
                    ns += 1
                    sw1[ns] = ix
                    sw2[ns] = kp
                    sws[ns] = step
                end
                step += 2
            end
        end
        start_idx = 1
        for col in 1:n
            while start_idx <= ns && sws[start_idx] <= col
                start_idx += 1
            end
            colp = _fpadd(p, (col - 1) * ld)
            @inbounds @simd for r in 0:(col - 2)
                unsafe_store!(colp, zero(T), r + 1)
            end
            _fs!(colp, col - 1, one(T))
            if start_idx <= ns
                for t in start_idx:ns
                    r1 = sw1[t] - 1
                    r2 = sw2[t] - 1
                    a = _fg(colp, r1)
                    _fs!(colp, r1, _fg(colp, r2))
                    _fs!(colp, r2, a)
                end
            end
        end
    end
    perm .= 1:n
    i = 1
    @inbounds while i <= n
        v = ipiv[i]
        if v > 0
            perm[i], perm[v] = perm[v], perm[i]
            i += 1
        else
            kp = -v
            perm[i + 1], perm[kp] = perm[kp], perm[i + 1]
            i += 2
        end
    end
    if check && info != 0
        throw(SingularException(info))
    end
    return info
end

function _f_ldlt_fill_dense_D!(
    D::AbstractMatrix{T},
    Ddiag::Vector{T},
    Dsub::Vector{T},
    block2::Vector{Bool},
    herm::Bool,
) where {T}
    # Raw-pointer zeroing is only valid for isbits scalars (BigFloat etc.
    # need GC write barriers).
    isbitstype(T) ? _f_zero_matrix!(D) : fill!(D, zero(T))
    n = length(Ddiag)
    i = 1
    @inbounds while i <= n
        if i < n && block2[i]
            D[i, i] = Ddiag[i]
            D[i + 1, i + 1] = Ddiag[i + 1]
            b = Dsub[i]
            D[i + 1, i] = b
            D[i, i + 1] = herm ? conj(b) : b
            i += 2
        else
            D[i, i] = Ddiag[i]
            i += 1
        end
    end
    return nothing
end

function _f_ldlt_bk_blocked!(
    F::AbstractMatrix{T},
    D::AbstractMatrix{T},
    perm::Vector{Int},
    block2::Vector{Bool},
    P::AbstractMatrix,
    upper::Bool,
    herm::Bool,
    check::Bool,
    threads::Integer,
    ws=nothing,
) where {T}
    n = size(F, 1)
    Ddiag = Vector{T}(undef, n)
    Dsub = Vector{T}(undef, n)
    info = _f_ldlt_bk_blocked_compact!(
        F, Ddiag, Dsub, perm, block2, P, upper, herm, check, threads, ws
    )
    _f_ldlt_fill_dense_D!(D, Ddiag, Dsub, block2, herm)
    return info
end
